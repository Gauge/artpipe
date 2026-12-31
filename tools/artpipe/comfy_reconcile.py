"""Finish a stranded checkpoint using only its exact completed prompt outputs."""

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import tempfile
from urllib.parse import quote

import comfy_server as server
import acceptance
import artifacts
import contract
import depth_map
import step_cache
from render_lock import render_lock
from runs import Run, inventory, runner_exited, sha


RETRY_KINDS = frozenset({"layerise", "layerfill"})
REPLAY_PLUGINS = frozenset({"cutout", "videofill"})


def _owner_exited(record):
    owner = record.state.get("owner")
    if owner:
        if owner["host"] != socket.gethostname():
            raise ValueError("Cannot verify the runner on another host")
        if not runner_exited(owner):
            raise ValueError("The owning runner is still active")
        return "owner exited"
    # Older CLI manifests predate PID recording. Rule out every possible local
    # Artpipe runner launched before the last checkpoint, even for an inline job.
    import psutil
    stamp = (record.folder / "manifest.json").stat().st_mtime
    for proc in psutil.process_iter(["pid", "create_time", "cmdline"]):
        if proc.pid == os.getpid() or (proc.info["create_time"] or 0) > stamp + 1:
            continue
        argv = proc.info["cmdline"] or []
        if any(p.replace("\\", "/").endswith("tools/artpipe/main.py") for p in argv) and (
                {"run", "make", "retry"} & set(argv)):
            raise ValueError("Legacy manifest has a possible live Artpipe runner")
    return "legacy manifest, no live pre-checkpoint Artpipe CLI"


def _collect(record, entry, index, tmp, batch):
    name = record.current["id"]
    key = entry["prompt_id"]
    stem = f"pass-{index:02d}"
    saved = record.folder / name / (stem + ".api.json")
    if saved.resolve() != saved or entry["graph"] != saved.name:
        raise ValueError("Invalid saved graph path")
    graph = json.loads(saved.read_text())
    history = server.api("/history/" + quote(key, safe="")).get(key, {})
    status = history.get("status", {})
    prompt = history.get("prompt", [])
    run_id = entry.get("output_run", record.folder.name)
    if (status.get("status_str") != "success" or status.get("completed") is not True
            or len(prompt) < 4 or prompt[1] != key or prompt[2] != graph
            or prompt[3].get("client_id") != run_id or not re.fullmatch(r"[\w-]+", run_id)):
        raise ValueError(f"Missing, incomplete or mismatched prompt history for {key}")
    folder = Path("artpipe") / run_id / name
    server.mirror_outputs(key, folder)   # copies from a server that does not share comfyui/output; else no-op
    outputs = []
    for node_id, node in graph.items():
        if node["inputs"].get("filename_prefix") != (folder / stem).as_posix():
            continue
        for values in history.get("outputs", {}).get(node_id, {}).values():
            for row in values if isinstance(values, list) else ():
                if not isinstance(row, dict) or row.get("type") != "output":
                    continue
                filename = row["filename"]
                if (Path(row["subfolder"]) != folder or
                        not re.fullmatch(stem + r"_\d+_?\.(png|exr|glb|flac|wav)", filename)):
                    raise ValueError("Unexpected ComfyUI output path")
                path = server.ROOT / "comfyui/output" / folder / filename
                if path.resolve() != path or not path.is_file():
                    raise ValueError(f"Missing or unsafe prompt output {path}")
                outputs.append(path)
    if len(set(outputs)) != batch or len(outputs) != batch:
        raise ValueError(f"Expected {batch} outputs for prompt {key}, got {len(outputs)}")
    leaf = stem + outputs[0].suffix
    for source, target in zip(outputs, contract.batch_dirs(tmp, batch)):
        target.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, target / leaf)
    entry.pop("waiting", None)
    entry["reconciled"] = True
    return tmp / leaf


def _mesh(step, record, tmp, files, upgrades):
    """Collect completed reductions only. Unfinished ones need normal retry admission."""
    import spatial
    dest = record.folder / record.current["id"]
    retry = f"Mesh finishing is incomplete. Run ./art retry {shlex.quote(record.manifest)}"
    batch = step.get("batch_size", 1)
    offset = int(bool(files) and files[0].suffix == ".png")  # optional cutout
    for folder in contract.batch_dirs(tmp, batch):
        saved = dest / folder.relative_to(tmp)
        folder.mkdir(parents=True, exist_ok=True)

        def source(name):
            path = saved / name
            if path.resolve() != path or not path.is_file():
                raise ValueError(retry)
            return path

        report = source("mesh.json")
        original = report.read_bytes()
        metrics = json.loads(original)
        tries = metrics.get("tries", [])
        kept = metrics.get("kept_try", 0)
        if not metrics.get("ok") or not 1 <= kept <= len(tries) or offset + len(tries) > len(files):
            raise ValueError(retry)
        if sha(source("decoded.glb")) != sha(files[offset + kept - 1]):
            raise ValueError("Saved decode differs from the completed prompt")
        offset += len(tries)
        clay = step.get("material", "pbr") == "clay"
        surface = source("pass-01.glb" if clay and (saved / "pass-01.glb").exists() else "surface.glb")
        shutil.copyfile(surface, folder / "surface.glb")
        shutil.copyfile(source("stages.json"), folder / "stages.json")
        extra = {k: metrics[k] for k in ("subject", "kept_try", "tries", "outline", "warnings") if k in metrics}

        def paint(path):
            if offset >= len(files):
                raise ValueError(retry)
            # _collect matched this graph to its exact server history.
            graph = json.loads((dest / f"pass-{offset + 1:02d}.api.json").read_text())
            models = [n["inputs"].get("model_file") for n in graph.values() if n["class_type"] == "Load3DAdvanced"]
            run = record.current["graphs"][offset].get("output_run", record.folder.name)
            leaf = f"{sha(path)}.glb"
            if models not in ([f"3d/artpipe/{leaf}"], [f"3d/artpipe/{run}-{leaf}"]):
                raise ValueError("Saved surface differs from the material prompt")
            if metrics == json.loads((folder / "mesh.json").read_text()):
                # Only an exact clay checkpoint may advance to a material report.
                upgrades[report] = original
            return files[offset]

        path = spatial.check_surface(step, folder, extra, paint)
        spatial._maybe_glbpack(step, path, folder)
        offset += int(not clay)
    if offset != len(files):
        raise ValueError("Unexpected additional mesh prompts")
    return tmp / "pass-01.glb"


def _finish(step, record, tmp, files, *, upgrades=None):
    """Replay local postprocessing only. The callback cannot submit another prompt."""
    if (step["kind"] in contract.DRAW + ["pose", "edit", "depth"] and
            not {"mask", "protect", "optical_sizes", "ktx2", "image_formats", "tileable"} & step.keys()
            and not (step["kind"] == "depth" and depth_map.chosen(step))):
        if len(files) != 1 or files[0].suffix != ".png":
            raise ValueError("Expected a single image pass")
        return files[0]
    from importlib import import_module

    def resolve(value):
        item = record.current["inputs"][str(value)]
        path = record.store.local(item["path"])
        if path.resolve() != path or (
                item.get("sha256") and step_cache.content(path) != item["sha256"]):
            raise ValueError(f"Missing or changed input {value}")
        return path

    if step["kind"] == "mesh":
        for key in ("input", "front", "left", "back", "right"):
            if step.get(key):
                resolve(step[key])
        return _mesh(step, record, tmp, files, {} if upgrades is None else upgrades)

    pending = iter(files)

    def collect(_graph):
        path = next(pending, None)
        if path is None:
            raise ValueError("The runner exited before submitting all required prompts")
        return path

    route = {"audio": "sound", "music": "sound", "sfx": "sound",
             "vid2sheet": "sprites", "video": "sprites"}.get(step["kind"], "visual")
    if step["kind"] == "cutout" and not step.get("matting"):
        step = {"engine": "birefnet", **step}       # its files came from ComfyUI, where only birefnet runs
    if step["kind"] in REPLAY_PLUGINS:
        from registry import normalize
        worker = import_module(f"capabilities.{step['kind']}.run").run
        path = worker(normalize(step), tmp, resolve, collect)
    else:
        path = getattr(import_module(route), route)(dict(step), tmp, resolve, collect)
    if next(pending, None) is not None:
        raise ValueError("Unexpected additional prompt outputs")
    return path


def interrupted(root, manifest, queue_id, reason):
    """A runner lost before submission or after a server error has no outputs to collect."""
    from main import write
    record = Run(root, manifest)
    with render_lock(record.folder / ".reconcile.guard"):
        record = Run(root, manifest)
        graphs = (record.current or {}).get("graphs", [])
        if (record.state["state"] not in ("running", "waiting") or not graphs
                or graphs[-1].get("queue_id") != queue_id):
            return
        _owner_exited(record)
        record.current.update(state="failed")
        record.state.update(state="interrupted", error=reason)
        write(record.folder / "manifest.json", record.state)


def reconcile(root, manifest, *, prompt_id=None):
    from main import write
    record = Run(root, manifest)
    with render_lock(record.folder / ".reconcile.guard"):
        record = Run(root, manifest)
        row = record.current
        if prompt_id:
            # Manual collection may have won the same guard before a broker
            # refresh. Verify the published file instead of replaying the step.
            for name, done in record.done.items():
                if any(g.get("prompt_id") == prompt_id for g in done.get("graphs", [])):
                    path = record.verified(name)
                    return {"ok": True, "state": record.state["state"], "manifest": record.manifest,
                            "result": record.store.relative(path), "already_collected": True}
            graphs = (row or {}).get("graphs", [])
            if not graphs or graphs[-1].get("prompt_id") != prompt_id:
                raise ValueError("Manifest does not match the broker prompt")
        if record.state["state"] not in ("running", "waiting", "interrupted") or not row or not row.get("graphs"):
            raise ValueError("Expected a stranded run with recorded prompts")
        owner_check = _owner_exited(record)
        step = record.step(row["id"])
        if step["kind"] in RETRY_KINDS:
            raise ValueError(f"{step['kind']} needs more work after its prompts. Run ./art retry {record.manifest}")
        if step["kind"] != "mesh" and any(server.queue().values()):
            raise ValueError("ComfyUI queue is busy")
        dest = record.folder / row["id"]
        batch = step.get("batch_size", 1)
        for name in record.done:
            record.verified(name)
        with tempfile.TemporaryDirectory(dir=record.folder) as staging:
            tmp = Path(staging)
            upgrades = {}
            if step["kind"] == "mesh":
                # Mesh batches submit separate single-member prompts per surface.
                with tempfile.TemporaryDirectory(dir=record.folder) as raw:
                    files = [_collect(record, g, i, Path(raw), 1) for i, g in enumerate(row["graphs"], 1)]
                    result = _finish(step, record, tmp, files, upgrades=upgrades)
            else:
                files = [_collect(record, g, i, tmp, batch) for i, g in enumerate(row["graphs"], 1)]
                result = _finish(step, record, tmp, files)
            members = [acceptance.Gates(step, row).inspect(
                folder / result.name, leaf=(folder / result.name).relative_to(tmp).as_posix())
                for folder in contract.batch_dirs(tmp, batch)]
            pairs = [(p, dest / p.relative_to(tmp)) for p in tmp.rglob("*") if p.is_file()]
            for source, target in pairs:
                if target.resolve() == target:
                    if not target.exists() or sha(target) == sha(source):
                        continue
                    if target in upgrades and target.read_bytes() == upgrades[target]:
                        continue
                raise ValueError(f"Refusing to replace a changed output {target}")
            for source, target in pairs:
                if target in upgrades or not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source.replace(target)
            for member, folder in zip(members, contract.batch_dirs(dest, batch)):
                member["path"] = record.store.relative(folder / result.name)
        if batch > 1:
            row["batch"] = members
        row.update(state="ok", result=members[0], files=inventory(dest, members[0]))
        row["outputs"] = artifacts.recorded(step, row, contract.outputs(step, {}))
        status = "ok" if len(record.done) + 1 == len(record.steps) else "interrupted"
        record.state.pop("error", None)
        record.state.update(state=status, reconciled={"owner_check": owner_check, "step": row["id"]})
        write(record.folder / "manifest.json", record.state)
    return {"ok": True, "state": status, "manifest": record.manifest, "result": members[0]["path"],
            "remaining": len(record.steps) - len(record.done) - 1, "owner_check": owner_check}

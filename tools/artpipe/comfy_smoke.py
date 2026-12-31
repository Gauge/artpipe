"""Run Artpipe's actual graph builders and probes against a disposable ComfyUI."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time


def _build(job, sample):
    import model_profiles as profiles
    import sound
    import spatial
    import visual

    kind = job["kind"]
    if kind == "multiview":
        return None  # The isolated MV-Adapter worker owns the model.
    if kind in profiles.AUDIO:
        import acestep
        if profiles.resolved_audio_engine(job) in profiles.ACE_ENGINES and acestep.edit_mode(job) != "generate":
            return None  # Editing uses a separate worker, not the ComfyUI graph.
        if hasattr(sound, "audio_graph"):
            return sound.audio_graph(job)[0]
        return sound._graph(job, job.get("seconds", 2))
    if kind == "mesh":
        return spatial.trellis(job, sample)
    if kind == "video":
        import video
        return video.graph(job, lambda _: sample)
    if kind == "vid2sheet" and job.get("alpha") == "matte":
        job = {"kind": "cutout", "engine": "birefnet", "input": sample.name}
    elif kind not in profiles.FAMILIES or not profiles._families(job):
        return None
    if kind == "pose":
        job = dict(job, control=sample.name)
    # Stop at the render callback, before any postprocessing or live staging.
    class Captured(Exception):
        pass

    def capture(graph):
        raise Captured(graph)

    try:
        visual.visual(job, sample.parent, lambda _: sample, capture)
    except Captured as exc:
        return exc.args[0]
    raise ValueError(f"No graph produced for {kind}")


EXTRA = {
    "sdxl-control": dict(kind="pose", prompt="A standing figure with raised arms, studio photograph",
                         steps=1, width=192, height=192),
    "animagine": dict(kind="prop", engine="sdxl", model="animagine", steps=1, width=192, height=192,
                      prompt="A red paper lantern, anime illustration"),
}


def _backends(profiles):
    # ControlNet weights attach to image workflows and have no standalone graph. comfy_canary.WITHOUT_PROBE names them.
    return [name for name, slots in profiles.BASE.items() if set(slots) != {"controlnet"}]


# A probe's seed and input follow from its number, and a golden holds for one seed. So a family that joins later is
# numbered after EXTRA, and the others keep theirs.
LATER = ("ming-layer",)


def _split(source, seed):
    """The layer splitter has no kind of its own: two layers at its smallest size, in few steps."""
    import layer_splitter
    prompt, _ = layer_splitter.build_prompt([("patch", "The coloured shape"), ("ground", "The plain ground behind it")])
    graph = layer_splitter.ming_graph(source.name, prompt, 2, 256, 256, seed)
    for node in graph.values():
        if node["class_type"] == "BasicScheduler":
            node["inputs"]["steps"] = 4
    return graph


def _song(graph, seconds, family, *, codes=True):
    """The ACE-Step graph at another length, with or without its drawn audio codes."""
    graph = json.loads(json.dumps(graph))
    for node in graph.values():
        fields = node["inputs"]
        for name, value in (("duration", seconds), ("seconds", seconds), ("generate_audio_codes", codes),
                            ("filename_prefix", "probe-" + family)):
            if name in fields:
                fields[name] = value
    return graph


def _graphs(folder):
    """Runs in the candidate venv. No user inputs, outputs or models are copied."""
    from PIL import Image, ImageDraw
    import comfy_canary
    import main
    import model_profiles as profiles

    folder.mkdir(exist_ok=True)
    def fixture(index):
        path = folder / ("probe-" + secrets.token_hex(6) + ".png")
        w, h = 128 + 32 * (index % 3), 128 + 32 * ((index + 1) % 3)
        image = Image.new("RGBA", (w, h))
        draw = ImageDraw.Draw(image)
        shape = (draw.ellipse, draw.rectangle, draw.rounded_rectangle)[index % 3]
        shape((12, 12, w - 12, h - 12), fill=("#30649a", "#9b4a27", "#317544")[index % 3])
        draw.ellipse((w // 4, h // 5, 3 * w // 4, 3 * h // 5), fill="#e5c684")
        if index % 2:
            draw.polygon(((w // 2, 0), (w, h // 2), (w // 2, h)), fill="#65498f")
        image.save(path)
        return path

    sample = fixture(0)
    # Recipes such as grain repair need opaque pixels. Probes keep the alpha fixture.
    opaque = folder / ("probe-" + secrets.token_hex(6) + ".png")
    with Image.open(sample) as image:
        Image.alpha_composite(Image.new("RGBA", image.size, "#c8c2b4"), image).convert("RGB").save(opaque)
    graphs, probes, skipped = {}, {}, {}
    for path in main.examples():
        doc = json.loads(path.read_text())
        if isinstance(doc, dict) and doc and all(
                isinstance(v, dict) and "class_type" in v for v in doc.values()):
            graphs[path.stem] = doc
            continue
        for job in main.validate(doc, slots={})["steps"]:
            try:
                graph = _build(job, opaque)
            except Exception as exc:  # noqa: BLE001 - a synthetic fixture cannot satisfy every recipe
                skipped[path.stem + "/" + job["id"]] = f"{type(exc).__name__}: {exc}"[:200]
                continue
            if graph:
                graphs[path.stem + "/" + job["id"]] = graph
    prompts = {"anime": "A red fox under a tree, ink sketch",
               "klein": "A white sailboat, cut paper",
               "sdxl": "A stone lighthouse in mist, photograph",
               "sfx": "A wooden block tapped once, short decay",
               "music": "A low plucked bass pulse and brushed drums",
               "acestep": "A bright arpeggiated synth and a soft kick drum",
               "wan": "A leaf drifts across the water"}
    jobs, base = [], _backends(profiles)
    first = [family for family in base if family not in LATER]
    numbers = [*enumerate(first, 1), *enumerate((f for f in base if f in LATER), len(first) + len(EXTRA) + 1)]
    for index, family in numbers:
        source = fixture(index)
        job = dict(kind=family, input=source.name, seed=17 + index * 29,
                   prompt=prompts.get(family, "A small painted toy"), steps=1,
                   seconds=2, resolution=140)
        if family in profiles.FAMILIES["prop"]:
            del job["input"]
            job.update(kind="prop", engine=family, width=192 if family == "sdxl" else 128,
                       height=192 if family == "klein" else 128)
        elif family == "mesh":
            job.update(matte="alpha", material="clay", resolution=512, faces=1000)
        elif family == "wan":
            job.update(kind="video", width=128, height=128, frames=5, work_pixels=0)
        elif family == "acestep":
            job.update(kind="music", engine="acestep")
        elif family == "music":
            job["engine"] = "stable_audio"
        elif family == "qwenedit":
            job.update(kind="edit", engine="qwenedit")  # an image-edit family: one input image, no kind of its own
        elif family in ("cutout", "depth"):
            job["engine"] = {"cutout": "birefnet", "depth": "da3"}[family]  # the defaults run outside ComfyUI
        elif family == "upscale":
            job["method"] = "esrgan"  # the default resolves to a CPU engine without a ComfyUI graph
        jobs.append((family, job, source))
    # ControlNet and checkpoint variants have no standalone family entry. Cover the ones in use.
    for index, (family, job) in enumerate(EXTRA.items(), len(first) + 1):
        jobs.append((family, dict(job, seed=17 + index * 29), fixture(index)))
    without = dict(comfy_canary.WITHOUT_PROBE)
    for family, job, source in jobs:
        graph = _split(source, job["seed"]) if family == "ming-layer" else _build(job, source)
        if not graph:       # named in the report; a family that the gate requires then counts as not run
            without[family] = "no probe is written for it yet"
            continue
        for node in graph.values():
            op, fields = node["class_type"], node["inputs"]
            if op in ("LoadImage", "LoadImageMask"):
                fields["image"] = source.name
            if op == "RemoveBackground":
                fields["resolution"] = 256
            if op == "KSampler" and family == "mesh":
                fields["steps"] = 6 if fields["steps"] == 12 else 2
            if "filename_prefix" in fields:
                fields["filename_prefix"] = "probe-" + family
        probes[family] = graph
        if family == "acestep":
            # The model draws the song's codes at random, and in 3 s silence is a normal draw. So one probe without the
            # draw, compared strictly, and one full song with it, compared loosely (comfy_canary.FAMILY_TOLERANCES).
            probes["acestep-codes"] = _song(graph, 30.0, "acestep-codes")
            probes[family] = _song(graph, 10.0, family, codes=False)
    for graph in graphs.values():
        for node in graph.values():
            if node["class_type"] in ("LoadImage", "LoadImageMask"):
                node["inputs"]["image"] = sample.name
    return {"recipes": graphs, "probes": probes, "skipped_recipes": skipped, "without_probe": without}


def _validate(graph, catalog):
    """Check required fields, active dynamic branches, inputs that grow in number, options and typed links."""
    from comfy_graphs import _fields
    for node in graph.values():
        op, values = node["class_type"], node["inputs"]
        if op not in catalog:
            raise ValueError(f"Missing {op}")
        pending = [("", catalog[op]["input"])]
        known = set()
        while pending:
            prefix, schema = pending.pop()
            required = schema.get("required", {})
            for field, spec in {**required, **schema.get("optional", {})}.items():
                key = prefix + field
                if spec[0] == "COMFY_AUTOGROW_V3":
                    grown = {"required": {}, "optional": {}}
                    for name, child, needed in _fields({"required" if field in required else "optional": {field: spec}}, values):
                        grown["required" if needed else "optional"][name] = child
                    if field not in {**grown["required"], **grown["optional"]}:
                        pending.append((prefix, grown))
                        continue
                known.add(key)
                if key not in values:
                    if field in required:
                        raise ValueError(f"Missing {op}.{key}")
                    continue
                value, kind = values[key], spec[0]
                opts = spec[1] if len(spec) > 1 else {}
                if isinstance(value, list):
                    src, index = value
                    outputs = catalog[graph[src]["class_type"]]["output"]
                    if type(index) is not int or not 0 <= index < len(outputs):
                        raise ValueError(f"Invalid link {value} to {op}.{key}")
                    actual = outputs[index]
                    if isinstance(kind, str) and isinstance(actual, str):
                        have, need = set(actual.split(",")), set(kind.split(","))
                        if "*" not in have | need and have.isdisjoint(need):
                            raise ValueError(f"{op}.{key} expects {kind}, got {actual}")
                    continue
                choices = kind if isinstance(kind, list) else opts.get("options")
                if choices and isinstance(choices[0], dict):
                    branches = {c["key"]: c["inputs"] for c in choices}
                    if value in branches:
                        pending.append((key + ".", branches[value]))
                    choices = branches
                if choices is not None and value not in choices:
                    raise ValueError(f"Unknown option {value!r} for {op}.{key}")
                if kind in ("INT", "FLOAT") and not opts.get("min", value) <= value <= opts.get("max", value):
                    raise ValueError(f"Out of range {op}.{key}")
        if values.keys() - known:
            raise ValueError(f"Unknown {op} inputs: {sorted(values.keys() - known)}")


def prepare(stage, python, env, log, *, families=None):
    """Import checks and probe graphs, built by Artpipe's own builders inside the candidate venv."""
    # Import the core path and CLI modules separately. Check Torch inside
    # the actual server, avoiding a second cold load of the entire stack.
    subprocess.run([python, "-B", "-s", "-c", "import comfy.cli_args, folder_paths"], cwd=stage, env=env,
                   stdout=log, stderr=log, timeout=1200, check=True)
    subprocess.run([python, "-B", "-s", __file__, stage], cwd=stage, env=env,
                   stdout=log, stderr=log, timeout=1200, check=True)
    graphs = json.loads((stage / "graphs.json").read_text())
    if families:
        if unknown := set(families) - graphs["probes"].keys():
            raise ValueError(f"No canary probe for {', '.join(sorted(unknown))}. There are {', '.join(sorted(graphs['probes']))}")
        graphs["probes"] = {k: v for k, v in graphs["probes"].items() if k in families}
    return graphs


WEIGHTS = (".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".bin", ".onnx")


def _absent(root, graph):
    """Weights a graph names that this machine never downloaded. A file that is there but not offered is an error."""
    folders = [d for base in (root / "models", root / "comfyui/models") if base.is_dir() for d in base.iterdir() if d.is_dir()]
    names = {v for node in graph.values() for v in node["inputs"].values() if isinstance(v, str) and v.lower().endswith(WEIGHTS)}
    return sorted(name for name in names if not any((d / name).is_file() for d in folders))


def _catalog(server, log, result, graphs, root=None):
    catalog = server.api("/object_info")
    result["nodes"] = len(catalog)
    lines = log.read_text(errors="replace").splitlines()
    failed = [s[-300:] for s in lines if "IMPORT FAILED" in s and "custom_nodes" in s]
    if failed:
        raise ValueError(f"Custom node import failed: {failed[:5]}")
    # The frozen install can be missing bundled extras. Report them even
    # when none of our workflows uses the missing nodes.
    warnings = [s.split("IMPORT FAILED: ", 1)[1][:200] for s in lines if "IMPORT FAILED: " in s]
    if warnings:
        result["import_warnings"] = warnings
    errors = {}
    for name, graph in [*graphs["recipes"].items(), *graphs["probes"].items()]:
        try:
            _validate(graph, catalog)
        except Exception as exc:
            absent = _absent(root, graph) if root else []
            if absent:  # Not a fault of the candidate. The canary reports the family as not run.
                result.setdefault("not_installed", {})[name] = absent
                graphs["probes"].pop(name, None)
            else:
                errors[name] = str(exc)
    result["workflow_graphs"] = len(graphs["recipes"])
    result["probe_graphs"] = len(graphs["probes"])
    if graphs.get("skipped_recipes"):
        result["skipped_recipes"] = graphs["skipped_recipes"]
    if graphs.get("without_probe"):
        result["without_probe"] = graphs["without_probe"]
    if errors:
        result["graph_errors"] = errors
    return not errors


def _outputs(stage, prefix):
    return sorted(f for f in (stage / "output").rglob(prefix + "*") if f.is_file() and f.stat().st_size)


def probe(stage, python, env, log, result, graphs, lane):
    """Render each probe in the sandbox lane. Leases end before the budget; a probe cut off by the
    budget is retried once in a fresh lease. Fingerprints feed the golden canary comparison."""
    import comfy_canary
    import comfy_sandbox

    pending = list(graphs["probes"].items())
    retried, renders, validated = set(), result.setdefault("renders", {}), False
    run = secrets.token_hex(4)
    idle = 0
    while pending:
        before = len(pending)
        with lane.lease("canary") as deadline, lane.server(stage, python, env, log) as server:
            result.update(imports=True, pytorch_version=server.stats["pytorch_version"])
            if not validated:
                if not _catalog(server, Path(log.name), result, graphs, getattr(lane, "root", None)):
                    return
                validated = True
                pending = [row for row in pending if row[0] in graphs["probes"]]
            while pending:
                family, graph = pending[0]
                remaining = deadline - time.monotonic()
                if remaining < 90 and family not in retried:
                    break
                pending.pop(0)
                graph = json.loads(json.dumps(graph))
                prefix = f"probe-{family}-{run}"
                for node in graph.values():
                    if "filename_prefix" in node["inputs"]:
                        node["inputs"]["filename_prefix"] = prefix
                print(json.dumps({"comfy": "probe", "family": family}), file=sys.stderr, flush=True)
                try:
                    row = comfy_sandbox.render(server, graph, timeout=max(60, remaining - 20))
                except TimeoutError as exc:
                    if family in retried:
                        renders[family] = {"error": str(exc)}
                    else:
                        retried.add(family)
                        pending.insert(0, (family, graphs["probes"][family]))
                    break  # leaving the lease stops the server and its unfinished prompt
                row.pop("outputs", None)
                if server.alive():
                    server.api("/free", {"unload_models": True, "free_memory": True})
                if "error" not in row:
                    files = _outputs(stage, prefix)
                    if files:
                        row.update(bytes=files[0].stat().st_size, output=files[0].name,
                                   graph_sha256=comfy_canary.graph_sha(graph))
                        try:
                            row["fingerprint"] = comfy_canary.fingerprint(files[0])
                        except Exception as exc:  # noqa: BLE001 - an unreadable output fails this probe only
                            row["error"] = f"Unreadable output: {exc}"[:300]
                    else:
                        row["error"] = "No non-empty render output"
                renders[family] = row
                print(json.dumps({"comfy": "probe", "family": family,
                                  **{k: v for k, v in row.items() if k != "fingerprint"}}), file=sys.stderr, flush=True)
        idle = idle + 1 if len(pending) >= before else 0
        if idle >= 2:
            raise RuntimeError("Two leases ended without finishing a probe")
    result["ok"] = bool(renders) and all("error" not in row for row in renders.values())


def run(stage, python, env, *, lane=None, families=None, lock_path=None):
    """lock_path is accepted for older callers. The broker lease replaces the bare render lock."""
    import comfy_sandbox
    home = stage.parent / "home"
    home.mkdir(exist_ok=True)
    env = dict(env, HOME=str(home), USERPROFILE=str(home), VIRTUAL_ENV=str(stage / ".venv"),
               PATH=str(python.parent) + os.pathsep + env["PATH"], UV_OFFLINE="1",
               CUDA_CACHE_PATH=str(home / "cuda"), TRITON_CACHE_DIR=str(home / "triton"),
               TORCHINDUCTOR_CACHE_DIR=str(home / "inductor"), XDG_CONFIG_HOME=str(home / "config"),
               XDG_DATA_HOME=str(home / "data"))
    log = stage.parent / "smoke.log"
    result = {"ok": False}
    try:
        with log.open("wb") as output:
            graphs = prepare(stage, python, env, output, families=families)
            probe(stage, python, env, output, result, graphs, lane or comfy_sandbox.Lane())
    except Exception as exc:
        result["error"] = str(exc)
        result["log_tail"] = log.read_text(errors="replace")[-1400:]
    if lane is not None:
        result["lane"] = lane.events[-40:]
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1])
    (path / "graphs.json").write_text(json.dumps(_graphs(path / "input")))

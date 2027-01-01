"""Inspect, recover or stage an Artpipe run. These operations never submit jobs."""

import contextlib
import copy
import json
import os
import re
import secrets
import shlex
import shutil
import socket
from pathlib import Path

import artifacts
import asset25d
import contract
import depth_map
import health
import registry
import srcreview
from paths import Store, contained, resolve_runtime_home, root_alias
from render_lock import file_lock
from step_cache import companions, content, digest, linked_names, sha


STATUS_BYTES = 2048
BUNDLE_STAGING = ("Bundle stages files under output/review in the runtime home. Use ./art bundle RUN STEP_IDS "
                  "and copy the reviewed files from the folder containing the returned review.json.")
NO_DELIVERY = {"qacheck", "glbcheck", "wavcheck", "audioqa", "dircheck", "animqa", "layers"}
COMPANIONS = {
    **{tag: ["atlas.json"] for tag in contract.SHEETS},
    "voice": ["audio.json", "cues.json"], "audio": ["audio.json"], "sfx": ["audio.json"], "music": ["audio.json"],
    "audioloop": ["audio.json"],
    "normalmap": ["normalmap.json"], "parallax": ["scene.json"], "pixelize": ["pixelize.json"],
    "autotile": ["autotile.json"],
    "voxstack": ["stack.json"],
}


def status_command(manifest, *, wait=True):
    """Use the run ID so the command works from another checkout of this runtime."""
    return shlex.join(["./art", "status", Path(manifest).parent.name, *(["--wait"] if wait else [])])


def deliverable(step):
    return step["kind"] not in NO_DELIVERY or (step["kind"] == "layers" and "indexed" in step)


def bundle_files(steps, local=None, *, used=None):
    """Preview Run.delivery without decoding inputs. Globs stand for dynamic leaves."""
    bundle = {}
    for step in steps:
        if deliverable(step):
            preview_step = step
            if (step["kind"] == "segment" and used
                    and "tracks.json" in used.get(step["id"], {}).get("outputs", {})):
                preview_step = {**step, "track": True}
            leaves = _bundle_leaves(preview_step, bundle, local)
            if leaves:
                if step["kind"] not in registry.PLUGINS and {"texturepacker", "ktx2", "image_formats", "glbpack"} & step.keys():
                    for leaf, role in contract.outputs(step, {}).items():
                        if role not in ("texturepacker", "ktx2") and not leaf.endswith((".avif", ".webp", ".packed.glb")):
                            continue
                        if leaf == "preview.webp":
                            continue
                        if step["kind"] == "atlaspack":
                            leaf = "atlas.tp*.json" if role == "texturepacker" else "atlas*" + Path(leaf).suffix
                        if leaf not in leaves:
                            leaves.append(leaf)
                import edit_drafts
                if step.get("batch_size", 1) > 1 and not edit_drafts.draws(step):
                    leaves.extend(f"batch/{index:04d}/{contract.batch_leaf(step)}"
                                  for index in range(2, step["batch_size"] + 1))
                    if step["kind"] in contract.DRAW and "optical_sizes" in step:
                        leaves.extend(f"batch/{index:04d}/optical" for index in range(2, step["batch_size"] + 1))
                    if step["kind"] == "mesh" and "glbpack" in step:
                        leaves.extend(f"batch/{index:04d}/pass-01.packed.glb"
                                      for index in range(2, step["batch_size"] + 1))
                bundle[step["id"]] = leaves
    return bundle


def _bundle_leaves(step, previous, local):
    kind = step["kind"]
    if kind == "layers" and "indexed" in step:
        return ["cels"]
    if kind == "sfxvar":
        from sfxvar import variation_files
        from transients import files
        return ["variations.json", *variation_files(step), *files(step.get("layers"))]
    if kind == "uisound":
        from uisound import cue_files
        return ["uisound.json", *cue_files(step)]
    if kind == "audiopack":
        from audiopack import files
        return ["audiopack.json", *files(step).values()]
    if kind in registry.PLUGINS:
        def resolve(value):
            return local(value) if local is not None and not value.startswith("@") else None

        return [p for p, spec in registry.outputs(step, resolve=resolve).items() if spec["deliver"]]
    if kind in ("flipbook", "litsprite"):
        ref = step["input"]
        if isinstance(ref, list):
            ref = "frames"
        upstream_files = []
        if ref.startswith("@"):
            key, _, leaf = ref[1:].partition("/")
            upstream_files = previous.get(key, [])
            ref = leaf or (upstream_files[0] if upstream_files else "*.png")
        if kind == "flipbook":
            image = next((p for p in upstream_files if p in ("atlas.png", "atlas*.png")), "*.png")
            return ["flipbook.json", image]
        import litsprite
        sequence = ref.lower().endswith(".json") or ref == "frames" or ref.endswith("/frames")
        if local and isinstance(step["input"], str) and not step["input"].startswith(("@", "$")):
            sequence = sequence or local(ref).is_dir()
        leaves = ["litsprite.json"] + [role + ("/*.png" if sequence else ".png") for role in litsprite.MAPS]
        if step.get("method") == "photometric":
            leaves.extend(litsprite.FIT_FILES)
        if step.get("preview"):
            leaves.extend(["light-left.png", "light-right.png"])
        return leaves
    if kind in ("vid2sheet", "interpolate", "video", "multiview"):
        leaves = (["video.mp4"] if kind == "video" else []) + ["frames.json", "frames/*.png"]
        if kind == "multiview" and contract.multiview.emits_views_sheet(step):
            leaves.extend(["views.json", "sheet.png", *(f"{v}.png" for v in contract.multiview.view_names(step))])
        return leaves
    if kind in (*contract.DRAW, "pose") and ("views" in step or "base" in step):
        files = contract.outputs(step, previous, local)
        leaves = [p for p in files if p]
        if "base" in step and len(leaves) <= 2:
            leaves.append("*.png")
        return leaves
    if kind == "vfx3d" and step.get("motion_vectors"):
        return ["atlas.png", "atlas.json", "motion_vectors.png"]
    if kind == "atlaspack":
        return ["atlas.json", "atlas*.png"]
    if kind == "subtitles":
        from subtitles import files
        return files(step)
    if kind == "animexport":
        return ["animexport.json", "sheet.png"]
    if kind in ("audio", "music", "sfx"):
        return [kind + ".wav", *COMPANIONS[kind], *(f"stem_{name}.wav" for name in step.get("stems", []))]
    if contract.pixel_edits.selected(step) and not step.get("keep_unchanged"):
        return [contract.batch_leaf(step)] + _changes(step)
    if kind == "edit" and "cleanup" in step:
        return ["edited.png"]
    if kind in ("repair", "img2img", "inpaint", "outpaint"):
        return ["retouched.png"]
    if kind == "depth" and ("mask" in step or depth_map.chosen(step)):
        return ["depth.png"]
    if kind == "upscale":
        return ["upscaled.png"]
    if kind == "voxstack":
        return ["strip.png", *COMPANIONS[kind]] + (["model.vox"] if step.get("export_vox") else [])

    # The first named alias identifies the primary for the remaining legacy steps.
    files = contract.outputs(step, {})
    if kind in ("impostor", "tile3d", "shadowproxy", "rig", "retarget", "audioloop"):
        return [p for p in files if p]
    if kind == "tile" and "field" in step:
        return ["albedo.png", "field.json"]
    if kind == "meshprep" and "low" in step:
        return ["prop.glb", "projection.json", *(m + ".png" for m in step.get("bake_maps", []))]
    if kind == "dirsprite":
        return [p for p in files if p and "/" not in p and p != "preview.webp"] + ["clips/**"]
    if kind == "diorama":
        leaves = [p for p, media in files.items() if p and "/" not in p and media in ("glb", "scene", "image")]
        return [*leaves, "layers/*.png"]
    leaves = [next(p for p in files if p), *COMPANIONS.get(kind, [])]
    if kind in contract.DRAW and "optical_sizes" in step:
        leaves.append("optical")
    if kind == "pixelize" and "indexed" in step:
        leaves.append("cels")
    return leaves


def _changes(step):
    return [("" if i == 1 else f"batch/{i:04d}/") + leaf
            for i in range(1, step.get("batch_size", 1) + 1) for leaf in contract.pixel_edits.EVIDENCE]


def input_digest(path, home):
    """Use the weight cache when a saved or supplied model is an input."""
    if path.suffix.lower() == ".safetensors" and path.is_file():
        from weight_pins import file_digest

        return file_digest(home, path)[0]
    return content(path)


def source_digest(path, home=None):
    """Bind a pending source to the same bytes on recovery, including 2.5D packages."""
    if path.name != "25d.json":
        return input_digest(path, home or resolve_runtime_home())
    record = json.loads(path.read_text(encoding="utf-8"))
    leaves = asset25d.validate(record, path.parent)
    return digest({leaf: sha(path.parent / leaf) for leaf in leaves | {path.name}})


def upstream(path, relative):
    """Read lineage only from the run that owns and attests to these bytes."""
    parts = Path(relative).parts
    if len(parts) < 5 or parts[:2] != ("output", "artpipe"):
        return None
    root = path.parents[len(parts) - 1]
    manifest = root.joinpath(*parts[:3], "manifest.json")
    if not manifest.is_file():
        return None
    run = Run(root, manifest, root)
    name = parts[3]
    if name in run.done and "provenance" in run.done[name]:
        run.verified(name, "/".join(parts[4:]))
        return run.done[name]["provenance"]


class Bindings:
    """Per-invocation manifest snapshots. Never consult a mutable 'latest' run."""

    def __init__(self, root, home):
        self.root, self.home = root, home
        self.runs = {}
        self.used = {}

    def run(self, key):
        if not isinstance(key, str) or not artifacts.RUN_ID.fullmatch(key):
            raise ValueError("Expected a run ID")
        if key not in self.runs:
            self.runs[key] = Run(self.root, key, self.home)
        return self.runs[key]

    def bind(self, value, step=None):
        pair = artifacts.external(value)
        if not pair:
            return
        run_id, name = pair
        key = f"{run_id}:{name}"
        if key not in self.used:
            run = self.run(run_id)
            if name in run.carried:
                run = self.origin(name, run.carried[name])
            if name not in run.done:
                raise ValueError(f"@{key} is not a completed step")
            self.used[key] = run.binding(name)
        source = self.used[key]
        leaf, _ = contract.reference(value, self.used)
        if step is not None:
            source["resolved"][value] = source["run"].verified_input(name, leaf, step)
        elif value not in source["resolved"]:
            source["resolved"][value] = source["run"].verified(name, leaf)
        return source["resolved"][value]

    def rejoin_evidence(self, value):
        """Turn an unanswered edit's report into the local path printed by the run."""
        if not (pair := artifacts.external(value)) or value.partition("/")[2] != "changes.json":
            return None
        run_id, name = pair
        run = self.run(run_id)
        row = run.unanswered.get(name, {})
        if (row.get("state") == "failed" and "changes.json" in row.get("evidence", {})
                and run.step(name)["kind"] == "edit"):
            path = contained(run.folder, f"{name}/changes.json")
            if path.is_file():
                return path
        return None

    def origin(self, name, pin):
        if not isinstance(pin, dict):
            raise ValueError("Expected a pinned recovered step")
        run = self.run(pin.get("run"))
        if name not in run.done or run.pin(name) != pin:
            raise ValueError(f"Missing or changed recovered step: {name}")
        return run


def inventory(dest, primary, primary_path=None):
    """Record companion hashes, including numbered frames for safe reuse."""
    files = {}
    primary_path = primary_path or dest / Path(primary["path"]).name
    for p in dest.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"Unexpected symlink in step output: {p}")
        if p.is_file() and p.suffix not in (".blend1",".log"):
            leaf = p.relative_to(dest).as_posix()
            files[leaf] = primary["sha256"] if p == primary_path else sha(p)
    return files


def runner_exited(owner):
    """Require positive evidence of a dead local PID or a different process."""
    if (not owner or owner.get("host") != socket.gethostname()
            or type(owner.get("pid")) is not int or owner["pid"] <= 0):
        return False
    from broker import owner_exited
    if owner_exited(owner):
        return True
    if owner.get("birth") or not owner.get("started"):
        return False
    # Older manifests and systems without /proc have only the run start time.
    try:
        import psutil
    except ImportError:
        return False
    try:
        proc = psutil.Process(owner["pid"])
        return proc.create_time() > owner["started"] + 1 or proc.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True
    except psutil.AccessDenied:
        return False


def recent(store, job=None):
    """The runs on record, newest first: {"run", "job", "state"}. `job` keeps those of one saved job. Reads only the head of each manifest."""
    folders = {path.name: path for base in {store.home, store.root} if (base / "output/artpipe").is_dir()
               for path in (base / "output/artpipe").iterdir()}
    for name in sorted(folders, reverse=True):
        try:
            with open(folders[name] / "manifest.json", encoding="utf-8") as stream:
                head = stream.read(8192)
        except OSError:
            continue
        found = {key: match[1] if (match := re.search(rf'"{key}": ?"([^"]*)"', head)) else None for key in ("job_name", "state")}
        if job is None or found["job_name"] == job:
            yield {"run": name, "job": found["job_name"], "state": found["state"]}


class Run:
    def __init__(self, root, arg, home=None):
        self.store = Store(root, home or resolve_runtime_home(root))
        root = self.store.root
        if len(Path(arg).parts) == 1 and not any((base / "output/artpipe" / arg).exists() for base in (root, self.store.home)):
            arg = next((row["run"] for row in recent(self.store, str(arg))), arg)      # the name of a saved job: its newest run
        arg = Path(arg)
        path = self.store.local(Path("output/artpipe") / arg if len(arg.parts) == 1 else arg)
        if path.is_dir():
            path = path / "manifest.json"
        path = path.resolve()
        if path.name != "manifest.json" or path.parent.parent not in (
                root / "output/artpipe", self.store.home / "output/artpipe"):
            raise ValueError("Use the run ID or manifest path from ./art run, for example "
                             "output/artpipe/RUN/manifest.json. For a saved plan, use ./art doctor --job JOB.")
        self.root = path.parents[3]
        self.folder = path.parent
        self.manifest = path.relative_to(self.root).as_posix()

        def read_checkpoint():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except ValueError as exc:
                raise ValueError(f"Cannot read {self.manifest}: {exc}. Keep the run folder and restore "
                                 "its manifest from backup, or rerun the original job as a new run.") from exc

        state = read_checkpoint()
        # An owner can finish between the read and the PID probe. Use its last
        # atomic checkpoint, keeping the on-disk state for broker reconciliation.
        owner = state.get("owner")
        self.orphaned = False
        if state["state"] == "running" and runner_exited(owner):
            state = read_checkpoint()
            self.orphaned = state["state"] == "running" and state.get("owner") == owner
        self.state = state
        if self.folder.name != state["id"] or self.manifest != state["manifest"]:
            raise ValueError("Manifest does not match this run")
        self.steps = state["job"]["steps"]
        self.carried = state["job"].get("carried", {})
        self.done = {}
        self.unanswered = {}
        self.current = None
        for i, row in enumerate(state["steps"]):
            name = row["id"]
            if (not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,62}", name) or
                name in self.done or name != self.steps[i]["id"] or self.current):
                raise ValueError("Inconsistent step history")
            if row["state"] == "skipped" or (row["state"] == "failed" and "evidence" in row):
                self.unanswered[name] = row
            elif row["state"] != "ok":
                self.current = row
            else:
                self.done[name] = row
        # A step may finish before an earlier one fails, or after it when it does not need it.
        for row in state.get("unpublished", []):
            if row["state"] == "ok":
                name = row["id"]
                if (not artifacts.STEP_ID.fullmatch(name) or name in self.done or
                        name not in {s["id"] for s in self.steps[len(state["steps"]):]}):
                    raise ValueError("Inconsistent background step")
                self.done[name] = row
            elif row["state"] == "failed" and "evidence" in row:
                self.unanswered[row["id"]] = row
        # A refused workbench action has evidence to inspect but cannot supply a completed step.
        self.refused = {name: row for name, row in self.unanswered.items() if "answer" in row.get("result", {})}
        loose = [row for row in state.get("unpublished", []) if row["state"] != "ok"]
        # Every step that was begun and has no result. `current` is the one the run works on or stopped at, which after a
        # failure can be a later one that does not need the failed step.
        self.unfinished = [*([self.current] if self.current else []), *loose]
        if self.current and self.current["state"] == "failed":
            self.current = next((row for row in reversed(loose) if row["state"] in ("waiting", "interrupted") or row["state"] == "running"
                                 and (state["state"] == "running" or row.get("graphs") or row.get("inner_run"))), self.current)
        if state["state"] == "ok" and len(self.done) != len(self.steps):
            raise ValueError("Incomplete manifest")
        if not isinstance(self.carried, dict) or self.carried.keys() & {s["id"] for s in self.steps}:
            raise ValueError("Inconsistent carried steps")

    def step(self, name):
        return next(s for s in self.steps if s["id"] == name)

    def pin(self, name):
        # Pin the step, not a transient running/failed state of its owner.
        return {"run": self.folder.name, "sha256": digest([self.step(name), self.done[name]])}

    def outputs(self, name):
        row = self.done[name]
        if "outputs" in row:
            return row["outputs"]
        # Older manifests have a primary and a file inventory, but no names.
        step = self.step(name)
        if step["kind"] == "litsprite":
            seq = any(p.startswith("normal/") for p in row.get("files", {}))
            step = dict(step, input="frames.json" if seq else "source.png")
        if step["kind"] == "layers" and "input" in step:
            step = dict(step, input="layers.ora" if "roundtrip.json" in row.get("files", {}) else "layout.json")
        declared = contract.outputs(step, {})
        if not row.get("files") and not row["result"].get("sha256"):
            # Old checkpoints may only describe the primary. They can still
            # be inspected, but verified() will refuse to reuse their bytes.
            return artifacts.manifest({"": declared[""]})
        return artifacts.recorded(step, row, declared)

    def binding(self, name):
        names = self.outputs(name)
        step = self.step(name)
        leaves = {v["path"]: v["type"] for v in names.values()}
        leaves[""] = names["primary"]["type"]
        return dict(kind=step["kind"], step=step, named=names, outputs=leaves,
                    count=None, run=self, resolved={})

    def finished(self):
        bindings = Bindings(self.store.root, self.store.home)
        owners = {name: bindings.origin(name, pin) for name, pin in self.carried.items()}
        owners.update({s["id"]: self for s in self.steps if s["id"] in self.done})
        return owners

    def observed(self):
        if self.state["state"] == "ok" or self.orphaned and len(self.done) == len(self.steps):
            if name := next((key for key in self.done if self.awaiting_review(key)), None):
                return {**self.state, "state": "needs_review", "review_step": name}
            if name := next((key for key in self.done if self.unchanged(key)), None):
                return {**self.state, "state": "unchanged", "review_step": name}
        if self.orphaned:
            if self.steps and len(self.done) == len(self.steps):
                return {**self.state, "state": "ok"}
            return {**self.state, "state": "interrupted", "error": "Owning runner exited before completion"}
        return self.state

    def awaiting_review(self, name):
        if self.step(name)["kind"] != "layerise":
            return False
        result = self.done[name].get("result") or {}
        if "review_pending" in result:
            return result["review_pending"]
        from layer_stops import pending

        return bool(pending(self.folder / name))

    def unchanged(self, name):
        result = self.done[name].get("result") or {}
        comparison = result.get("comparison") or {}
        if "changed_pixels" in comparison:
            return comparison["changed_pixels"] == 0
        return any(line.startswith("Nothing changed: this picture equals ") for line in result.get("warnings", ()))

    def runner(self):
        """Avoid treating a remote owner or a recycled PID as a live runner."""
        from broker import _stamp
        owner = self.state.get("owner") or {}
        pid = owner.get("pid")
        alive = None
        if self.orphaned:
            alive = False
        elif owner.get("host") == socket.gethostname() and type(pid) is int and pid > 0:
            if runner_exited(owner):
                alive = False
            elif owner.get("birth") and _stamp(pid) == owner["birth"]:
                alive = True
        return {"pid": pid, "alive": alive}

    def queue_id(self):
        graphs = (self.current or {}).get("graphs", [])
        if graphs:
            return graphs[-1].get("queue_id")

    def queue_scope(self):
        if step := (self.current or {}).get("id"):
            return f"{self.state['id']}/{step}"

    def inner_run_id(self):
        return (self.current or {}).get("inner_run")

    def card(self):
        import gpu_cards
        raw = self.state.get("card")
        return raw if gpu_cards.index(raw) is not None else None

    def warnings(self, owners=None):
        owners = self.finished() if owners is None else owners
        return {name: run.done[name]["result"]["warnings"] for name, run in owners.items()
                if run.done[name]["result"].get("warnings")}

    def answers(self, owners=None):
        owners = self.finished() if owners is None else owners
        rows = {name: run.done[name] for name, run in owners.items()}
        return {name: row["result"]["answer"] for name, row in (rows | self.refused).items()
                if "answer" in row["result"]}

    def bundle_ids(self, owners=None):
        # Honor recorded plugin decisions even when a plugin has changed.
        owners = self.finished() if owners is None else owners
        return [name for name, run in owners.items() if deliverable(run.step(name))
                and run.done[name].get("delivery", True) and not run.awaiting_review(name) and not run.unchanged(name)]

    def summary(self, max_bytes=STATUS_BYTES, *, status=None, extra=None):
        """Bound compact CLI JSON, including UTF-8 encoding, escaping and newline."""
        if max_bytes < 256:
            raise ValueError("--max-bytes must be at least 256")
        observed = self.observed()
        status = status or observed["state"]
        owners = self.finished()
        info = {"ok": status not in ("failed", "interrupted"), "done": len(owners),
                "total": len(self.steps) + len(self.carried), "truncated": True}

        # Reserve room for the truncation flag. Oversized fields should not
        # crowd out smaller, unrelated ones (e.g. one long warning vs paths).
        omitted = False

        def include(key, value):
            nonlocal omitted
            doc = json.dumps({**info, key: value}, ensure_ascii=False, separators=(",", ":"))
            if len(doc.encode()) + 1 <= max_bytes:
                info[key] = value
            else:
                omitted = True

        include("state", status)
        extra = extra or {}
        if "next" in extra:
            include("next", extra["next"])
        include("manifest", self.store.openable(self.root / self.manifest))
        if card := self.card():
            include("card", card)
        for key, value in extra.items():
            if key != "next":
                include(key, value)
        if self.current:
            include("step", self.current["id"])
        if answers := self.answers(owners):
            include("answers", answers)
            if "answers" not in info:
                name = next(reversed(answers))
                include("answers", {name: {"status": answers[name]["status"]}})
        if self.unanswered:
            include("unanswered", {name: {k: row[k] for k in ("state", "error", "evidence") if k in row}
                                   for name, row in self.unanswered.items()})
        if status in ("failed", "interrupted"):
            if (self.folder / "error.log").is_file():
                include("log", self.store.openable(self.folder / "error.log"))
            if observed.get("cancelled"):
                include("cancelled", True)
            if error := observed.get("error"):
                include("error", error)
                if "error" not in info:
                    include("error", error[:120])
        if cut := {name: str(run.done[name]["cancelled"])[:200] for name, run in owners.items() if run.done[name].get("cancelled")}:
            include("cancelled_drawings", cut)      # these steps are done with what was drawn before
        warnings = self.warnings(owners)
        if warnings:
            include("warning_steps", len(warnings))
        if owners:
            include("bundle", self.bundle_ids(owners))
        if self.carried:
            include("carried", list(self.carried))
        checks = [c for name, run in owners.items() for c in run.done[name].get("checks", [])]
        checks.extend((self.current or {}).get("checks", []))
        if checks:
            skipped = sum(bool(c.get("skipped")) for c in checks)
            failed = sum(not c["ok"] for c in checks)
            include("checks", {"passed": len(checks) - skipped - failed, "failed": failed, "skipped": skipped})
        if sources := srcreview.consumed(self):
            include("source_review", sources)
        if self.current:
            include("prompts", [p["prompt_id"] for p in self.current["graphs"] if "prompt_id" in p])
        if owners:
            include("results", {name: r.store.openable(r.root / r.done[name]["result"]["path"]) for name, r in owners.items()})
        rows = [run.done[name] for name, run in owners.items()]
        ranges = {r["id"]: r["result"]["sample_ranges"] for r in rows if r["result"].get("sample_ranges")}
        if ranges:
            include("sample_ranges", ranges)
        if self.current:
            rows.append(self.current)
        if brief := health.brief(rows):
            include("health", brief)
            if "health" not in info:
                latest = next(reversed(brief))
                include("health", {latest: brief[latest]})
        if warnings:
            include("warnings", warnings)
            if "warnings" not in info:      # the first of each step says more than none
                include("warnings", {name: rows[:1] for name, rows in warnings.items()})
        if not omitted:
            del info["truncated"]
        return info

    def output_path(self, name, suffix=""):
        """Resolve the recorded output without requiring a checksum on old manifests."""
        base = self.folder / name
        primary = self.root / root_alias(self.root, self.done[name]["result"]["path"])
        path = base / suffix if suffix else primary
        if not path.is_relative_to(base) or path.resolve() != path or not path.exists():
            raise ValueError(f"Missing or invalid output for {name}: {path}")
        return path

    def verified(self, name, suffix=""):
        """Reject changed results, including missing or added files in reused directories."""
        row = self.done[name]
        base = self.folder / name
        primary = self.root / root_alias(self.root, row["result"]["path"])
        path = self.output_path(name, suffix)
        expected = row.get("files", {})
        if path.is_dir():
            present = {f.relative_to(base).as_posix() for f in path.rglob("*") if f.is_file()}
            recorded = {f for f in expected if (base/f).is_relative_to(path)}
            if not present or present != recorded:
                raise ValueError(f"Directory inventory mismatch for {path}")
            for file in present:
                self.verified(name, file)
        else:
            digest = row["result"].get("sha256") if path == primary else expected.get(path.relative_to(base).as_posix())
            if digest and path.suffix.lower() == ".safetensors":
                actual = input_digest(path, self.store.home)
            else:
                actual = sha(path) if digest else None
            if not digest or actual != digest:
                raise ValueError(f"Missing digest or changed output: {path}")
        return path

    def verified_input(self, key, suffix, step):
        """Verify implicit sibling inputs as well as the selected artifact."""
        path = self.verified(key, suffix)
        kind = step["kind"]
        sheet = path
        atlas_reader = kind in ("animexport", "animmeta", "flipbook", "animqa", "dircheck", "sockettrack")
        if atlas_reader and path.name == "dirsprite.json":
            sheet = self.verified(key, "atlas.json")
        if path.name == "25d.json":
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            for leaf in asset25d.validate(data, path.parent):
                self.verified(key, (path.parent / leaf).relative_to(self.folder / key))
        elif sheet.suffix.lower() in (".json", ".gltf", ".glb") and not (atlas_reader and "image" in step):
            for leaf in linked_names(sheet):
                # Not every reader opens the picture of a sheet, and an exported sheet can come without it.
                if atlas_reader or (sheet.parent / leaf).exists():
                    self.verified(key, (sheet.parent / leaf).relative_to(self.folder / key))
        if (kind == "audiopack" and "loop_samples" not in step
                and ("audio.json" in self.done[key].get("files", {}) or path.with_name("audio.json").exists())):
            self.verified(key, "audio.json")
        if kind == "interpolate" and path.name == "frames" and path.is_dir():
            metadata = path.with_name("frames.json")
            leaf = metadata.relative_to(self.folder / key).as_posix()
            if leaf in self.done[key].get("files", {}) or metadata.exists():
                self.verified(key, leaf)
        if kind == "layers" and path.name == "layout.json":
            self.verified(key, "layers")
        return path

    def _replan(self, finished, again, notes):
        """Carry forward only steps whose linked inputs and predecessors still match."""
        steps = [finished[name].step(name) for name in self.carried] + self.steps
        pending, redo, changed, kept, unknown, checked = [], set(), set(), set(), set(), {}
        for step in copy.deepcopy(steps):
            name = step["id"]
            run = finished.get(name, self)
            sources = run.state.get("sources", {})
            recorded = run.state.get("source_companions")
            for owner, field in contract.paths(step):
                ref = owner[field]
                # Earlier recovery can have materialised an @step as a file.
                # Reconnect it if that producer is now being repeated.
                parts = Path(ref).parts
                if len(parts) >= 5 and parts[:2] == ("output", "artpipe") and parts[3] in redo:
                    key = parts[3]
                    producer = finished.get(key)
                    if producer and producer.folder.name == parts[2]:
                        leaf = "/".join(parts[4:])
                        primary = producer.outputs(key)["primary"]["path"]
                        owner[field] = ref = f"@{key}" + ("" if leaf == primary else "/" + leaf)
                if ref.startswith("@"):
                    key, slash, leaf = ref[1:].partition("/")
                    origin, _, key = key.rpartition(":")
                    if key in redo and (not origin or key in finished and finished[key].folder.name == origin):
                        owner[field] = "@" + key + slash + leaf
                        redo.add(name)
                    continue
                if ref not in sources:
                    continue
                if ref not in checked:
                    try:
                        path = self.store.local(ref)
                    except ValueError:          # it belongs to another checkout
                        path = None
                    checked[ref] = path, companions(path, self.store.local) if path and path.exists() else {}
                path, current = checked[ref]
                if recorded is None and current:
                    if parts[:2] != ("output", "artpipe"):      # results are verified by their own run
                        unknown.add(ref)
                elif recorded is not None and current != (before := recorded.get(ref, {})):
                    same = path and path.exists() and source_digest(path, self.store.home) == sources[ref]
                    if same and (name not in finished or before.keys() <= current.keys()):
                        changed.add(ref)
                        redo.add(name)
                    elif name in finished:      # nothing left to repeat it from
                        kept.add(ref)
            if name == again:
                redo.add(name)
            if name not in finished or name in redo:
                pending.append(step)
        if changed and notes is not None:
            notes.append("Files used by " + ", ".join(sorted(changed)) +
                         " changed. Repeating affected steps and their dependents.")
        if unknown and notes is not None:
            notes.append(f"This older run did not record files used by {', '.join(sorted(unknown))}. "
                         "If they changed, rerun the job from the original inputs.")
        if kept and notes is not None:
            notes.append(", ".join(sorted(kept)) + " or files that it names were edited or are gone since a finished step used them. "
                         "Its result is kept. To use the new files, rerun the original job.")
        return pending, {key: run for key, run in finished.items() if key not in redo}, changed

    def _changed_sources(self, step, finished):
        expected = finished.get(step["id"], self).state.get("sources", {})
        for owner, field in contract.paths(step):
            ref = owner[field]
            if (not ref.startswith("@") and expected.get(ref)
                    and source_digest(self.store.local(ref), self.store.home) != expected[ref]):
                yield ref

    def changed_recovery_source(self):
        """Find a changed direct input that would prevent recovery, without querying prompts."""
        if not self.state.get("sources") and not self.carried:
            return None
        try:
            finished = self.finished()
            pending, _, _ = self._replan(finished, None, None)
            return next((ref for step in pending for ref in self._changed_sources(step, finished)), None)
        except (OSError, ValueError):
            return None  # Missing or unreadable inputs can still be restored before recovery.

    @contextlib.contextmanager
    def sole_retry(self):
        """Hold the run while its missing steps are made. A second retry ends and names the first. Yields a function that notes the new run."""
        note, lock = self.folder / "retry.json", contextlib.ExitStack()
        try:
            lock.enter_context(file_lock(self.folder / "retry.lock", blocking=False, track=False))
        except BlockingIOError:
            try:
                first = json.loads(note.read_text())
            except (OSError, ValueError):
                first = {}
            new = first.get("run")
            who = f"as run {new}" if new else f"by process {first['pid']}, which is still starting" if first.get("pid") else "by a process that is still starting"
            busy = ValueError(f"Another ./art retry is already making the missing steps of {self.folder.name}, {who}")
            busy.next = f"./art status {new} --wait" if new else f"./art status {self.folder.name}"
            raise busy from None

        def begun(manifest=None):
            row = {"pid": os.getpid(), **({"run": Path(manifest).parent.name} if manifest else {})}
            draft = note.with_suffix(f".{os.getpid()}.tmp")
            draft.write_text(json.dumps(row) + "\n")
            draft.replace(note)

        with lock:
            try:
                begun()
                yield begun
            finally:
                note.unlink(missing_ok=True)

    def remaining(self, *, retry=False, interrupted=False, prompt_state=None, again=None, seed=None, notes=None):
        if (self.observed()["state"] not in ("failed", "waiting", "interrupted")
                and not (interrupted and self.state["state"] == "running")):
            raise ValueError("Recovery requires a failed, waiting or interrupted run")
        if prompt_state is None:
            from comfy_server import prompt_state
        for graph in (graph for row in self.unfinished for graph in row.get("graphs", [])):
            key = graph.get("prompt_id")
            if not key:
                continue
            if graph.get("sandbox_completed"):
                state, history = "success", None
            elif graph.get("endpoint") == "sandbox":
                # An interrupted private prompt cannot be queried on the main server.
                from broker import positions
                queue_id = graph.get("queue_id")
                queued = positions(self.root, [queue_id]).get(queue_id, {}) if queue_id else {}
                if queued.get("state") in ("failed", "cancelled"):
                    continue
                raise ValueError(f"Check sandbox prompt {key} and its lease before retrying")
            else:
                state, history = prompt_state(key)
            # A restart can erase both queue and history. Only a plan may
            # replay that step, never an automatic queue recovery or retry.
            if state == "unknown" and history is None and not (retry or interrupted):
                continue
            if state not in ("error", "success"):
                raise ValueError(f"Prompt {key} is {state}. Check ./art status {self.manifest} before retrying")
            if state == "success" and not retry:
                raise ValueError(f"Prompt {key} succeeded. Use ./art retry {self.manifest} to reuse its outputs")
        if again is not None and again not in {s["id"] for s in self.steps}:
            raise ValueError(f"No step {again} in this run. Steps: {', '.join(s['id'] for s in self.steps)}")
        finished = self.finished()
        pending, done, changed = self._replan(finished, again, notes)
        if changed and (retry or interrupted):
            raise ValueError("Linked inputs changed. Use ./art recover " + self.manifest + " to replan.")
        for step in pending:
            if step["id"] == again and seed is not None:
                step["seed"] = seed
        if not pending:
            raise ValueError("No remaining steps")
        if notes is not None:
            notes += [f"{name} waits for an answer, and this plan draws it again with the same seed. To keep its drawing: {row['error']}"
                      for name, row in self.unanswered.items() if row["state"] == "failed" and name not in self.refused
                      and any(step["id"] == name for step in pending)]
        bindings = Bindings(self.store.root, self.store.home)
        for j in pending:
            if changed_source := next(self._changed_sources(j, finished), None):
                raise ValueError(f"Changed source for recovery: {changed_source}. Use ./art plan with the original brief or job to start a new run.")
            for owner, field in contract.paths(j):
                ref = owner[field]
                if not ref.startswith("@"):
                    continue
                if artifacts.external(ref):
                    bindings.bind(ref, j)
                    continue
                key, _, suffix = ref[1:].partition("/")
                if key in done:
                    producer = done[key]
                    if suffix and suffix not in producer.done[key].get("files", {}):
                        suffix, _ = contract.reference(ref, {key: producer.binding(key)})
                    path = producer.verified_input(key, suffix, j)
                    # A relative adapter name means a file in the model store.
                    if path.suffix == ".safetensors" and producer.step(key)["kind"] == "loratrain":
                        owner[field] = f"@{producer.folder.name}:{ref[1:]}"
                    else:
                        owner[field] = str(path.relative_to(producer.root))
        job = {"description":"Recovered from " + self.manifest, "steps":pending}
        if done:
            job["carried"] = {name: run.pin(name) for name, run in done.items()}
        briefs = self.state["job"].get("briefs")
        if briefs:
            job["briefs"] = {s["id"]: briefs[s["id"]] for s in pending if s["id"] in briefs}
        return job

    def delivery(self, step):
        k, name = step["kind"], step["id"]
        if k == "layers" and "indexed" in step:
            yield from self.verified(name, "cels").glob("*")
            return
        if not deliverable(step):
            raise ValueError(f"{name} is a report or editing source. Select the step that produced the deliverable")
        if "delivery" in self.done[name]:
            if not self.done[name]["delivery"]:
                raise ValueError(f"{name} has no deliverable files")
            for leaf in self.done[name]["delivery"]:
                if not registry.safe_leaf(leaf):
                    raise ValueError("Invalid delivery path")
                path = self.verified(name, leaf)
                if path.is_dir():
                    yield from (p for p in path.rglob("*") if p.is_file())
                else:
                    yield path
            return
        primary = self.verified(name)
        if not primary.is_file() or primary.suffix.lower() not in {".png",".glb",".wav",".vtt",".srt",".ttml",".json",".mp4"}:
            raise ValueError(f"Unsupported delivery file for {name}")
        yield primary
        if k == "subtitles":
            from subtitles import files
            for leaf in files(step)[1:]:
                yield self.verified(name, leaf)
        if k == "pixelize" and "indexed" in step:
            yield from self.verified(name, "cels").glob("*")
        if k in contract.DRAW and "optical_sizes" in step:
            yield from self.verified(name, "optical").glob("*")
        if contract.pixel_edits.selected(step) and not step.get("keep_unchanged") and "changes.json" in self.done[name]["files"]:
            for leaf in _changes(step):
                yield self.verified(name, leaf)
        for index in range(2, step.get("batch_size", 1) + 1):
            folder = f"batch/{index:04d}/"
            yield self.verified(name, folder + contract.batch_leaf(step))
            if k in contract.DRAW and "optical_sizes" in step:
                yield from self.verified(name, folder + "optical").glob("*")
            if k == "mesh" and "glbpack" in step:
                yield self.verified(name, folder + "pass-01.packed.glb")
        if k == "animexport":
            for leaf in json.loads(primary.read_text(encoding="utf-8"))["files"]:
                yield self.verified(name, leaf)
        if k in ("vid2sheet", "interpolate", "video", "multiview"):
            yield from self.verified(name, "frames").glob("*.png")
            if k == "multiview" and (primary.parent / "views.json").is_file():
                yield self.verified(name, "views.json")
                if (primary.parent / "sheet.png").is_file():
                    yield self.verified(name, "sheet.png")
                vdoc = json.loads((primary.parent / "views.json").read_text(encoding="utf-8"))
                for v in vdoc.get("views", ()):
                    yield self.verified(name, v["file"])
        if k in (*contract.DRAW, "pose") and primary.name == "views.json":
            if (primary.parent / "sheet.png").is_file():
                yield self.verified(name, "sheet.png")
            vdoc = json.loads(primary.read_text(encoding="utf-8"))
            for v in vdoc.get("views", ()):
                yield self.verified(name, v["file"])
        if k == "audioloop" and step.get("split"):
            from audioloop import part_files
            for leaf in part_files(len(step.get("stems", []))):
                yield self.verified(name, leaf)
        if k == "sfxvar":
            yield from sorted(self.verified(name, "variations").glob("*.wav"))
            from transients import files
            for leaf in files(step.get("layers")):
                yield self.verified(name, leaf)
        if k == "uisound":
            yield from sorted(self.verified(name, "cues").glob("*.wav"))
        if k == "audiopack":
            from audiopack import files
            for leaf in files(step).values():
                yield self.verified(name, leaf)
        if k == "atlaspack":
            pages = json.loads(primary.read_text()).get("meta", {}).get("pages", [])
            for page in pages:
                yield self.verified(name, page["image"])
                if "ktx2" in step:
                    yield self.verified(name, Path(page["image"]).with_suffix(".ktx2").name)
                for fmt in step.get("image_formats", ()):
                    yield self.verified(name, Path(page["image"]).with_suffix("." + fmt).name)
            if "texturepacker" in step:
                recorded = self.done[name].get("files", {})
                for leaf in sorted(recorded):
                    if leaf.startswith("atlas.tp") and leaf.endswith(".json"):
                        yield self.verified(name, leaf)
        if k == "dirsprite":
            for leaf in contract.outputs(step, {}):
                if "/" not in leaf and leaf not in ("", "atlas.png", "preview.webp"):
                    yield self.verified(name, leaf)
            yield from (p for p in self.verified(name, "clips").rglob("*") if p.is_file())
        if k == "diorama":
            yield from self.verified(name, "layers").glob("*.png")
            for leaf, kind in contract.outputs(step, {}).items():
                if leaf and "/" not in leaf and kind in ("scene", "image"):
                    yield self.verified(name, leaf)
        if k == "litsprite":
            import litsprite
            if step.get("method") == "photometric":
                for leaf in litsprite.FIT_FILES:
                    yield self.verified(name, leaf)
            for role in litsprite.MAPS:
                if (primary.parent / role).is_dir():
                    yield from self.verified(name, role).glob("*.png")
                    if (primary.parent / role / "playback.json").exists():
                        yield self.verified(name, f"{role}/playback.json")
                else:
                    yield self.verified(name, role + ".png")
            if step.get("preview"):
                yield self.verified(name, "light-left.png")
                yield self.verified(name, "light-right.png")
        if k == "impostor":
            from impostor import companions as impostor_files
            for leaf in impostor_files(step):
                yield self.verified(name, leaf)
        if k in ("tile3d", "rig", "retarget"):
            for leaf in contract.outputs(step, {}):
                if leaf and leaf != primary.name:
                    yield self.verified(name, leaf)
        if k == "video":
            yield self.verified(name, "frames.json")
        for leaf in COMPANIONS.get(k, []):
            yield self.verified(name, leaf)
        if k == "shadowproxy":
            recorded = self.done[name].get("files", {})
            for leaf in ("contact_shadow.png", "shadowproxy.json", "card.glb", "diorama_lit.glb"):
                if leaf in recorded:
                    yield self.verified(name, leaf)
        if k == "voxstack" and step.get("export_vox"):
            yield self.verified(name, "model.vox")
        if k in ("music", "audio"):
            for track in step.get("stems", []):
                yield self.verified(name, f"stem_{track}.wav")
            for index in range(1, step.get("batch_size", 1) + 1):
                leaf = ("" if index == 1 else f"batch/{index:04d}/") + "unshifted.wav"
                if leaf in self.done[name].get("files", {}):
                    yield self.verified(name, leaf)
        tp_stem = (
            "atlas" if k in contract.SHEETS else
            "flipbook" if k == "flipbook" else
            "animexport" if k == "animexport" else None
        )
        if tp_stem and "texturepacker" in step:
            yield self.verified(name, f"{tp_stem}.tp.json")
            if step["texturepacker"] == "both":
                yield self.verified(name, f"{tp_stem}.tp-array.json")
        img_stem = (
            "atlas" if k in contract.SHEETS else
            "albedo" if k == "tile" else
            "normal" if k == "normalmap" else
            "pass-01" if k in contract.DRAW else None
        )
        if img_stem:
            if "ktx2" in step:
                yield self.verified(name, f"{img_stem}.ktx2")
            for fmt in step.get("image_formats", ()):
                yield self.verified(name, f"{img_stem}.{fmt}")
        if k == "tile" and "field" in step:
            yield self.verified(name, "field.json")
        if k == "meshprep" and "low" in step:
            yield self.verified(name, "projection.json")
            for m in step.get("bake_maps", []):
                yield self.verified(name, m + ".png")
        if k in ("mesh", "meshprep", "parallax") and "glbpack" in step:
            glb_stem = {"mesh": "pass-01", "parallax": "scene"}.get(k, "prop")
            yield self.verified(name, f"{glb_stem}.packed.glb")
        if k == "vfx3d" and step.get("motion_vectors"):
            yield self.verified(name, "motion_vectors.png")
        if k == "flipbook":
            meta = json.loads(primary.read_text())
            if isinstance(meta.get("pages"), list):
                images = [page["image"] for page in meta["pages"]]
            else:
                images = [meta["image"]]
            for image in images:
                candidates = [item for item in self.done[name]["inputs"].values() if Path(item["path"]).name==image]
                if len(candidates)!=1 or Path(image).suffix.lower()!= ".png":
                    raise ValueError(f"Expected recorded {image} input")
                entry = candidates[0]
                p = self.store.local(entry["path"])
                if sha(p)!=entry["sha256"]:
                    raise ValueError(f"Changed source for {name}")
                yield p

    def delivery_files(self, step):
        """Use identical paths when staging and checking a review bundle."""
        base = self.folder / step["id"]
        for path in self.delivery(step):
            # Keep frame subdirectories, but copy another step's source beside its metadata.
            leaf = path.relative_to(base).as_posix() if path.is_relative_to(base) else path.name
            yield leaf, path

    def bundle(self, names):
        owners = self.finished()
        eligible = self.bundle_ids(owners)
        if not names or set(names) - set(eligible) or len(set(names))!=len(names):
            message = "Select unique step IDs from bundle. Reports stay with the run unless declared as delivery files."
            if any("/" in name or "\\" in name for name in names):
                message += " " + BUNDLE_STAGING
            error = ValueError(message)
            error.code, error.field, error.valid = "invalid_bundle", "steps", eligible
            selected = [name for name in eligible if name in names]
            if not selected and len(eligible) == 1:
                selected = eligible
            if selected:
                error.fix_cmd = shlex.join(["./art", "bundle", self.manifest, *selected])
            raise error
        review = {"state":"pending","manifest":self.manifest,
                  "manifest_sha256":sha(self.root/self.manifest),
                  "warnings":self.warnings(owners), "assets":[]}
        # Keep staging separate from step locations and the game project.
        parent = contained(self.store.home, "output/review")
        parent.mkdir(exist_ok=True, parents=True)
        dest = parent / (self.folder.name+"-"+secrets.token_hex(4))
        temp = parent / ("."+dest.name)
        temp.mkdir()
        try:
            for name, run in owners.items():
                if name not in names:
                    continue
                j = run.step(name)
                row = {key:j[key] for key in ("id","kind","seed","batch_size") if key in j}
                if run is not self:
                    row.update(manifest=run.manifest, manifest_sha256=sha(run.root / run.manifest))
                for key in ("look_hash", "look_overrides"):
                    if key in run.done[name]:
                        row[key] = run.done[name][key]
                row.update(files={}, manual_edits="", rights="", defects="", reviewed=False)
                for field in ("checks", "provenance"):
                    if field in run.done[name]:
                        row[field] = run.done[name][field]
                origins = {ref: item["origin"] for ref, item in run.done[name].get("inputs", {}).items()
                           if "origin" in item}
                if origins:
                    row["origins"] = origins
                folder = temp / name
                folder.mkdir()
                for leaf, p in run.delivery_files(j):
                    target = folder / leaf
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(p,target)
                    row["files"][leaf] = sha(target)
                review["assets"].append(row)
            (temp/"review.json").write_text(json.dumps(review, indent=2, ensure_ascii=False)+"\n")
            temp.rename(dest)
        except BaseException:
            shutil.rmtree(temp)
            raise
        return {"ok":True, "review":self.store.openable(dest/"review.json"), "assets":names}

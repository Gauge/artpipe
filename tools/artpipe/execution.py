"""Single-step dispatch, validation, provenance and optional cache reuse."""
import copy
from functools import lru_cache
import importlib
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
import time

import acceptance
import asset25d
import capacity
import model_registry
from paths import contained, find_command
import registry
import step_cache


def fingerprint(tools, root, *, workbench=False):
    sources = [*tools.glob("*.py"), *tools.glob("*.ocio"),
               root / "art.py", root / "comfyui.lock.json",
               root / "workflows/artpipe/model-terms.lock.json"]
    for pattern in ("*.py", "manifest.json"):
        sources.extend((tools / "capabilities").rglob(pattern))
    if workbench:
        sources.extend((tools / "workbench").rglob("*.py"))
    return {p.relative_to(root).as_posix(): step_cache.sha(p) for p in sorted(sources) if p.is_file()}


class CacheBypass(RuntimeError):
    """A runtime dependency cannot be named in the cache key."""


@lru_cache(maxsize=1)
def _package_distributions():
    return metadata.packages_distributions()


def _backend(step, needs):
    """Only probe runtime versions on an explicit request for reuse."""
    result = {"python": sys.version, "group": needs["group"]}
    packages = {}
    for package in needs.get("packages", []):
        providers = sorted(set(_package_distributions().get(package, ())))
        if not providers:
            raise CacheBypass(f"No installed distribution metadata for import {package}.")
        versions = {}
        for name in providers:
            found = sorted({dist.version for dist in metadata.distributions(name=name) if dist.version})
            if not found:
                raise CacheBypass(f"Cannot read the version of {name}, which provides {package}.")
            versions[name] = found
        packages[package] = versions
    if packages:
        result["packages"] = packages
    for name in needs.get("commands", []):
        executable = find_command(name)
        if not executable:
            raise CacheBypass(f"Cannot fingerprint command {name}: it was not found.")
        result[name] = step_cache.sha(Path(executable))
    if "blender" in registry.PLUGINS[step["kind"]]["backend"].split("+"):
        result["blender"] = subprocess.check_output(
            capacity.blender_command() + ["--version"], stderr=subprocess.STDOUT, timeout=30
        ).decode(errors="replace")
    return result


def _cache_bypass(kind, job, spec, needs):
    if spec is None:
        return "Built-in steps do not use this cache."
    if not spec["cacheable"] or not needs.get("cacheable", True):
        return "This variant is not cacheable."
    hook = registry.hook(kind, "cache_bypass")
    return hook(job) if hook else None


def lineage(components, parents):
    models = {}
    for parent in parents:
        for model in parent.get("models", []):
            models[model["id"], model["sha256"]] = model
    for item in components:
        models[item["id"], item["sha256"]] = item
    return list(models.values())


def _bindings(step, resolve, report):
    """Hash ordered roles, including all referenced files of an asset package."""
    known, inputs, parents = {}, [], []
    if step["kind"] in registry.PLUGINS:
        for owner, field, role in registry.inputs(step):
            value = owner[field]
            path = resolve(value)
            known[value] = path
            inputs.append({"role": role, "sha256": report["inputs"][value]["sha256"]})
            if path.name == "25d.json":
                record = json.loads(path.read_text(encoding="utf-8-sig"))
                leaves = asset25d.validate(record, path.parent)
                parents.append(record["provenance"])
                for leaf in sorted(leaves):
                    child = resolve(path.parent / leaf)
                    known[str(child)] = child
                    inputs.append({"role": role + "/" + leaf, "sha256": step_cache.sha(child)})
    return known, inputs, parents


# Kinds of file that cannot name another file. Everything else keeps its step out of the cache:
# a layer set, an atlas, a glTF, an SVG or a GLB can point to a picture that changes on its own.
SELF_CONTAINED = frozenset(
    ".png .jpg .jpeg .webp .gif .bmp .tif .tiff .avif .exr .hdr .tga "
    ".wav .flac .ogg .opus .mp3 .m4a .mp4 .webm .mkv".split())
MAX_BESIDE = 50


def _beside(step, known):
    """What the cache key needs of each input besides its bytes: its name, which a block may write into its report,
    and the JSON files beside it, which a block may read (audio.json, frames.json). Never a path, step ID or run ID.
    None when an input can depend on files the key does not name."""
    rows, folders = [], {}
    for owner, field, role in registry.inputs(step):
        path = known[owner[field]]
        inside = [p for p in path.rglob("*") if not p.is_dir()] if path.is_dir() else [path]
        if path.name != "25d.json" and any(p.suffix.lower() not in SELF_CONTAINED for p in inside):
            return None     # 25d.json is an exception: _bindings has hashed all its files
        if path.parent not in folders:
            found = sorted(p for p in path.parent.iterdir() if p.suffix.lower() == ".json" and p.is_file())
            if len(found) > MAX_BESIDE:
                return None
            folders[path.parent] = [(p.name, step_cache.sha(p)) for p in found]
        rows += [{"role": f"{role}/name", "name": path.name},
                 *({"role": f"{role}/beside/{name}", "sha256": digest} for name, digest in folders[path.parent])]
    return rows


def dispatch(step, dest, resolve, render, route, report, state, weights, cache, write, verifier, checkpoint,
             *, timeout=None, priority=0):
    """Produce one primary. A caller may mark a step complete only after this returns."""
    kind = step["kind"]
    spec = registry.PLUGINS.get(kind)
    job = registry.normalize(step) if spec else dict(step)
    job.pop("integrity", None)
    job.pop("health", None)
    known, inputs, parents = _bindings(step, resolve, report)
    if spec:
        module = registry.run_module(kind)
        worker = module.run
        primary_leaf = registry.primary(step)
        declared = registry.outputs(step, resolve=known.get)
        report.update(plugin=spec["version"], delivery=[p for p, r in declared.items() if r["deliver"]])
        needs = registry.needs(step)
    else:
        primary_leaf = None
        worker = getattr(importlib.import_module(route), route)
        needs = {}

    selected = []
    provenance = report["provenance"] = {
        "kind": kind, "seed": step["seed"], "code_sha256": state["code_sha256"], "inputs": inputs}

    def snapshot():
        # Retain every resolved input even if a backend rejects the output before returning.
        inherited = parents.copy()
        for entry in report["inputs"].values():
            if "models" in entry:
                inherited.append(entry)
            for previous in state["steps"][:-1]:
                prefix = Path(state["manifest"]).parent / previous["id"]
                if Path(entry["path"]).is_relative_to(prefix):
                    inherited.append(previous["provenance"])
        if not spec:
            provenance["inputs"] = [{"role": str(i), "sha256": item["sha256"]}
                                    for i, item in enumerate(report["inputs"].values())]
        provenance["models"] = lineage(selected, inherited)
        state["provenance"]["models"] = lineage(provenance["models"], [state["provenance"]])

    def select(rows):
        nonlocal selected
        started = time.monotonic()
        try:
            direct, selected = verifier.verify(rows)
        finally:
            if rows:
                elapsed = time.monotonic() - started
                report["model_verification_seconds"] = round(report.get("model_verification_seconds", 0) + elapsed, 3)
            snapshot()
        report["selections"] = [c["id"] for c in direct]
        if direct:
            checkpoint()

    dynamic_mesh, mesh_used = not spec and kind == "mesh" and job.get("loading") != "lean", {}

    def submit(graph):
        if dynamic_mesh:
            # The cutout and the shape are separate passes. Keep the models of both.
            for row in model_registry.mesh_rows(graph, weights):
                mesh_used[row["path"]] = row
            select(list(mesh_used.values()))
        return render(graph)
    submit.card_seconds = getattr(render, "card_seconds", None)
    submit.priority = priority

    if not dynamic_mesh:
        select(weights)
    key = source = beside = None
    if cache:
        bypass = _cache_bypass(kind, job, spec, needs)
        if bypass is None:
            try:
                beside = _beside(step, known)
                if beside is None:
                    raise CacheBypass("An input can point to other files, or more than "
                                      f"{MAX_BESIDE} JSON files lie beside it.")
                backend = _backend(step, needs)
            except CacheBypass as exc:
                bypass = str(exc)
            except (OSError, subprocess.SubprocessError) as exc:
                bypass = str(exc)[:320] or type(exc).__name__
                report["cache_warning"] = bypass
            else:
                # Never include absolute input paths, step IDs or run IDs in the key.
                options = {k: v for k, v in job.items() if k != "id" and k not in spec["inputs"]}
                options["integrity"] = step.get("integrity", {})
                key = step_cache.key(options, inputs + beside, selected, state["code_sha256"], backend)
                source = cache.restore(key, dest, primary_leaf)
        report["cache"] = {"state": "bypass", "reason": bypass} if key is None else {
            "key": key, "state": "hit" if source else "miss", "source": source}

    input_path = None

    def checked(value):
        nonlocal input_path
        if str(value) in known:
            return known[str(value)]
        if key:
            raise ValueError(f"Undeclared input to cached step {kind}: {value}")
        path = resolve(value)
        if value == step.get("input"):
            input_path = path
        return path

    try:
        options = {"timeout": timeout, "priority": priority} if kind == "voice" and (timeout is not None or priority) else {}
        path = dest / primary_leaf if source else Path(worker(copy.deepcopy(job), dest, checked, submit, **options))
    finally:
        snapshot()
    if path.resolve() != path or not path.is_relative_to(dest):
        raise ValueError(f"Wrong asset location {path}")
    if spec and path != dest / primary_leaf:
        raise ValueError(f"Expected {primary_leaf} for {kind}")

    gates = acceptance.Gates(step, report, input_path=input_path)
    primary = gates.inspect(path, solid=needs.get("solid", kind == "meshprep"),
                            leaf=path.relative_to(dest).as_posix())
    if not spec and (audio_meta := dest / "audio.json").is_file():
        meta_info = gates.inspect(audio_meta, leaf="audio.json", primary=False)
        if meta_info.get("warnings"):
            primary.setdefault("warnings", []).extend(meta_info["warnings"])
    if not spec and (unshifted_wav := dest / "unshifted.wav").is_file():
        gates.inspect(unshifted_wav, leaf="unshifted.wav", primary=False)
    if kind == "animexport":
        import animexport
        primary.setdefault("warnings", []).append(animexport.HAND_OVER)
    if kind == "flipbook":
        doc = json.loads(path.read_text(encoding="utf-8"))
        images = [page["image"] for page in doc.get("pages") or [doc] if "image" in page]
        companions = sorted(p.name for p in dest.glob("flipbook.tp*.json"))
        delivery = report.setdefault("delivery", [path.name])
        for leaf in dict.fromkeys(images + companions):
            if leaf not in delivery:
                delivery.append(leaf)
            gates.inspect(contained(dest, leaf), leaf=leaf, primary=False)
    if spec:
        gates.measure(spec, module, path)
        summarize = getattr(module, "answer", None)
        if summarize:
            primary["answer"] = summarize(dest)
        noted = getattr(module, "warnings", None)
        if callable(noted) and (notes := noted(job, dest)):  # not the standard module of that name
            primary.setdefault("warnings", []).extend(notes)
        if "25d.json" in declared:
            record = module.asset(job, path, provenance)
            asset25d.validate(record, dest)
            write(dest / "25d.json", record)
            if kind == "animmeta":
                # Packed page counts depend on the input, only known at runtime.
                report["delivery"].extend(
                    p["image"] for p in record["pages"][1:] if p["image"] not in report["delivery"]
                )
        if kind == "tpjson":
            # Multi-page counts for @step inputs are only known at runtime.
            for leaf in module.extra_outputs(job, path):
                if leaf not in report["delivery"]:
                    report["delivery"].append(leaf)
                if leaf not in declared:
                    output = contained(dest, leaf)
                    if not output.is_file():
                        raise ValueError(f"Missing output {leaf}")
                    gates.inspect(output, solid=needs.get("solid", False), leaf=leaf, primary=False)
        # A refused Workbench order already explains missing products in its answer.
        # Continue inspecting the companions it actually made.
        refused = summarize and registry.hook(kind, "workbench") and primary["answer"].get("done") is False
        for leaf, rule in declared.items():
            output = contained(dest, leaf)
            if refused and (not output.is_file() or not output.stat().st_size):
                report["delivery"] = [p for p in report["delivery"] if p != leaf]
                continue
            if rule.get("optional") and (not output.exists() or
                    summarize and output.is_dir() and not any(p.is_file() for p in output.rglob("*"))):
                report["delivery"] = [p for p in report["delivery"] if p != leaf]
                continue
            if rule["type"] == "directory":
                if not output.is_dir():
                    raise ValueError(f"Missing output directory {leaf}")
                if output != path and not (summarize and rule.get("optional")):
                    gates.inspect(output, solid=needs.get("solid", False), leaf=leaf, primary=False,
                                  allow_empty=bool(rule.get("optional") or not rule.get("deliver", True) or (kind == "layerise" and leaf in ("steps", "work"))))
            elif not output.is_file():
                raise ValueError(f"Missing output {leaf}")
            elif output != path:
                gates.inspect(output, solid=needs.get("solid", False), leaf=leaf, primary=False)
    if key and not source:
        for value, bound in known.items():
            if step_cache.content(bound) != report["inputs"][value]["sha256"]:
                raise ValueError("Input changed during render: " + value)
        if _beside(step, known) == beside:
            try:
                cache.publish(key, dest, primary_leaf, state["id"] + "/" + step["id"])
            except OSError as exc:
                # copytree can also report a full disk as an aggregated shutil.Error.
                warning = f"Result saved, but could not store the optional cache entry: {exc}"
                report["cache_warning"] = warning
                primary.setdefault("warnings", []).append(warning)
    return path, primary

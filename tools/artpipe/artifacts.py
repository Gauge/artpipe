"""Step-relative output contracts, shared by plan, dispatch and recorded runs."""
from pathlib import Path
import re

import registry


RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
STEP_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,62}")


def external(value):
    """Return (run, step) only for a run-qualified path, never parse arbitrary text."""
    if isinstance(value, str) and value.startswith("@"):
        run, sep, name = value[1:].partition("/")[0].partition(":")
        if sep:
            if not RUN_ID.fullmatch(run) or not STEP_ID.fullmatch(name):
                message = f"Expected @RUN:STEP or @RUN:STEP/OUTPUT, got {value}."
                step = value.partition("/")[2].partition("/")[0]
                if run == "RUN" and RUN_ID.fullmatch(name) and STEP_ID.fullmatch(step):
                    fix = f"./art status {name} --outputs"
                    error = ValueError(f"{message} Use @{name}:{step} and select its output with {fix}.")
                    error.fix_cmd = fix
                    raise error
                raise ValueError(message + " Use ./art status RUN --outputs to list completed steps and outputs.")
            return run, name


def manifest(files, primary=""):
    """Names are independent of order. Paths are relative to the producer step.

    The empty planning path denotes the backend-selected primary. Exact leaf
    selectors always win, including directories such as frames beside frames.json.
    """
    result = {"primary": {"type": files[""], "path": primary}}
    # Prefer the canonical sheet, metadata and primary over optional encodings.
    # e.g. atlas.avif must never claim the name of atlas.json.
    reserved = {"atlas.json", "atlas.png", primary}
    for leaf in sorted(files, key=lambda p: (p not in reserved, not p.endswith((".png", ".wav", ".glb")), p)):
        media = files[leaf]
        if not leaf:
            continue
        if not registry.safe_leaf(leaf):
            raise ValueError(f"Unsafe output path: {leaf}")
        name = Path(leaf).with_suffix("").as_posix()
        if leaf == "atlas.png":
            name = "sheet"
        elif leaf == "atlas.json":
            name = "atlas"
        elif media == "glb" and leaf == primary:
            name = "mesh"
        if name in result or name in files and name != leaf:
            name = leaf
        result[name] = {"type": media, "path": leaf}
    return result


def recorded(step, row, declared):
    """Expose only produced files and nonempty output directories. Keep the
    full digest inventory separate, including internal files like API graphs.
    """
    base = Path(step["id"])
    primary = Path(row["result"]["path"])
    if primary.is_absolute() or len(primary.parts) < 5 or primary.parts[3] != base.name:
        raise ValueError("Invalid recorded primary output")
    leaf = Path(*primary.parts[4:]).as_posix()
    files = row.get("files", {})
    available = {p: media for p, media in declared.items()
                 if not p or p in files or media == "directory" and any(
                     child.startswith(p + "/") for child in files)}
    # Dynamic leaves (pages, frame samples, batch members) are addressable
    # after completion even when their count could not be predicted.
    formats = {".png": "image", ".webp": "image", ".avif": "image", ".jpg": "image",
               ".glb": "glb", ".wav": "audio", ".mp4": "video", ".exr": "exr",
               ".json": "metadata", ".ora": "ora", ".ogg": "ogg", ".ktx2": "ktx2"}
    if registry.hook(step["kind"], "workbench"):
        formats.update({".3mf": "three_mf", ".stl": "stl", ".obj": "obj", ".npz": "npz",
                        ".step": "step", ".stp": "step", ".dxf": "dxf", ".svg": "svg", ".pdf": "pdf"})
    for path in files:
        if step["kind"] == "separate3d" and path.startswith("data/views/"):
            continue
        media = formats.get(Path(path).suffix.lower())
        if media and not path.endswith(".api.json"):
            available.setdefault(path, media)
    available[leaf] = declared[""]
    return manifest(available, leaf)


def select(ref, source):
    """Resolve named and typed selectors without guessing between companions."""
    tail = ref.partition("/")[2]
    options = source["outputs"]
    if tail in options:
        return tail, options[tail]
    if tail == "primary":
        return "", options[""]
    names = source.get("named") or manifest(options)
    if tail in names:
        item = names[tail]
        return item["path"], item["type"]
    if tail.startswith("="):
        media = tail[1:]
        if options[""] == media:
            return "", media
        paths = {v["path"] for v in names.values() if v["type"] == media}
        if len(paths) == 1:
            return paths.pop(), media
        if paths:
            raise ValueError(f"{ref} is ambiguous. Choose a name from {sorted(paths)}")
    return None

"""Find model outputs and recorded reference pictures for a viewer selection."""

from contextlib import suppress
import json
from pathlib import Path
import shlex

from paths import root_alias


MODEL_TYPES = {".glb", ".obj", ".stl", ".ply"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}


def primary_leaf(record, step):
    """The recorded primary's full path relative to its step directory."""
    if raw := (record.done[step].get("result") or {}).get("path"):
        path = record.root / root_alias(record.root, raw)
        base = record.folder / step
        if path.is_relative_to(base):
            return path.relative_to(base)
    return None


def model_leaves(record, step):
    row = record.done[step]
    primary = primary_leaf(record, step)
    names = [primary] if primary is not None else []
    names.extend(Path(item["path"]) for item in row.get("outputs", {}).values())
    names.extend(Path(name) for name in row.get("files", {}))
    return [leaf.as_posix() for leaf in dict.fromkeys(names)
            if leaf.suffix.lower() in MODEL_TYPES and not leaf.is_absolute() and ".." not in leaf.parts]


def next_command(record, step):
    if model_leaves(record, step):
        return shlex.join(["./art", "view3d", f"{record.folder.name}/{step}"])
    return None


def checked_edges(record, step, leaf):
    result = record.done[step].get("result") or {}
    if Path(leaf) != primary_leaf(record, step):
        return None
    health = (result.get("health") or {}).get("metrics") or {}
    value = health.get("open_edges")
    return value if type(value) is int and value >= 0 else None


def sheet_references(path):
    """Read only pictures explicitly named by a supplied or recorded camera sheet."""
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("The camera sheet is too large.")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("views"), list):
        raise ValueError("Expected a camera sheet with a views array.")
    found = []
    for row in doc["views"]:
        if not isinstance(row, dict) or not row.get("reference", True) or not isinstance(row.get("image"), str):
            continue
        image = (path.parent / row["image"]).resolve()
        if not image.is_relative_to(path.parent) or image.suffix.lower() not in IMAGE_TYPES or not image.is_file():
            continue
        item = {"path": str(image), "name": str(row.get("name") or image.name)}
        if all(key in row for key in ("scale", "size", "yaw", "pitch")):
            with suppress(ValueError, KeyError, TypeError, OverflowError):
                from workbench.sight import Sight, to_glb

                camera = Sight.read(row)
                data = {**camera.told(), **{
                    key: (to_glb(getattr(camera, key)) * 1000).tolist() for key in ("right", "up", "back")
                }}
                json.dumps(data, allow_nan=False)
                item["camera"] = data
        found.append(item)
    return found


def references(record, step):
    found = {}
    todo = [(record, step)]
    visited = set()
    while todo and len(visited) < 64:
        owner, name = todo.pop()
        key = owner.folder, name
        if key in visited or name not in owner.done:
            continue
        visited.add(key)
        for value, row in owner.done[name].get("inputs", {}).items():
            with suppress(ValueError, OSError):
                path = owner.store.local(row["path"])
                if path.suffix.lower() in IMAGE_TYPES and path.is_file():
                    found.setdefault(str(path), {"path": str(path), "name": path.name})
                elif path.name in {"views.json", "cameras.json"} and path.is_file():
                    found.update((item["path"], item) for item in sheet_references(path))
                elif path.suffix.lower() in MODEL_TYPES:
                    from runs import Run

                    if origin := row.get("origin"):
                        todo.append((Run(owner.store.root, origin["run"], owner.store.home), origin["step"]))
                    elif value.startswith("@"):
                        todo.append((owner, value[1:].partition("/")[0]))
    return list(found.values())


def from_run(text, root, home):
    from flow import place
    from runs import Run

    run, step = place(text)
    if not run or not step:
        raise ValueError("Supply a finished RUN/STEP or a GLB, OBJ, STL or PLY file.")
    record = Run(root, run, home)
    owner = record.finished().get(step)
    if not owner:
        raise ValueError(f"{run}/{step} is not a finished step.")
    if not (leaves := model_leaves(owner, step)):
        raise ValueError(f"{run}/{step} has no recorded 3D models.")
    models, missing = [], []
    for leaf in leaves:
        try:
            path = owner.output_path(step, leaf)
            if path.is_file():
                models.append({"path": str(path), "openEdges": checked_edges(owner, step, leaf)})
                continue
        except (OSError, ValueError, RuntimeError):
            pass
        missing.append(f"{run}/{step}/{leaf}")
    return models, references(owner, step) if models else [], missing

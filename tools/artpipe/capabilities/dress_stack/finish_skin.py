"""Subdivide only the visible skin of a completed stack."""
import json
import struct
from pathlib import Path


def check_scene(doc, removed):
    from capabilities.objectfit.stack import COVERED_MATERIAL

    scene = doc["scenes"][doc.get("scene", 0)]
    if scene.get("name") != "Dressed":
        raise ValueError("Skin refinement requires the finished Dressed scene")
    pending = list(scene["nodes"])
    visited = set()
    while pending:
        index = pending.pop()
        if index in visited:
            continue
        visited.add(index)
        pending.extend(doc["nodes"][index].get("children", []))
    active = {doc["nodes"][i]["mesh"] for i in visited if "mesh" in doc["nodes"][i]}
    meshes = doc["meshes"]
    visible = [m for i,m in enumerate(meshes) if i in active and m.get("name") == "skin"]
    full = [m for m in meshes if m.get("name") == "Full skin"]
    if len(visible) != 1 or (removed and len(full) != 1):
        raise ValueError("Missing dressed skin or its uncut reference")
    for i in active:
        for part in meshes[i]["primitives"]:
            if "material" in part and doc["materials"][part["material"]].get("name","").startswith(COVERED_MATERIAL):
                raise ValueError("Covered faces remain in the Dressed scene")

    def count(mesh):
        return sum(doc["accessors"][p["indices"]]["count"] for p in mesh["primitives"]) // 3

    before = count(visible[0])
    if (count(full[0]) if full else before) - before != removed:
        raise ValueError("Dressed skin does not match the covered face count")
    return before


def finish(stack, target, model):
    import inspect
    import finer_skin
    stack = Path(stack)
    source = stack / "fitted.glb"
    if not (stack / "done").is_file() or Path(target).resolve() == source.resolve():
        raise ValueError("Wait for a completed assembly and write the refined skin separately")
    removed = json.loads((stack/"body-cover-count.json").read_text())
    with source.open("rb") as f:
        f.seek(12)
        length, kind = struct.unpack("<II", f.read(8))
        if kind != 0x4E4F534A:
            raise ValueError("Missing GLB scene description")
        check_scene(json.loads(f.read(length)), removed)
    options = {"corner": 6} if "corner" in inspect.signature(finer_skin.finer).parameters else {}
    return finer_skin.finer(source, Path(target), model=Path(model), **options)

import json
import math

import glbcheck
import spatial


def obj_faults(path):
    """What an OBJ file names but does not have: material files, points. Blender leaves such parts out without a word."""
    points, broken, gone, faces = 0, 0, [], []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            continue
        key, rest = fields
        if key == "v":
            points += 1
            try:
                broken += not all(map(math.isfinite, map(float, rest.split()[:3])))
            except ValueError:
                broken += 1
        elif key == "f":
            faces.append((points, [corner.split("/")[0] for corner in rest.split()]))
        elif key == "mtllib" and not (path.parent / rest.strip()).is_file() and not all((path.parent / name).is_file() for name in rest.split()):
            gone.append(rest.strip())
    astray = 0
    for before, corners in faces:  # a negative number counts back from the points read so far
        try:
            astray += not all(1 <= n <= points if n > 0 else 1 <= -n <= before for n in map(int, corners))
        except ValueError:
            astray += 1
    notes = [f"The material file {name} is not beside the model, so its colours are missing" for name in gone]
    if broken:
        notes.append(f"{broken} points of the file are no numbers. Look at the shape there")
    if astray:
        notes.append(f"{astray} faces name points that the file does not have and were left out")
    return notes


def warnings(step, dest):
    return json.loads((dest / "import.json").read_text(encoding="utf-8"))["warnings"]


def run(step, dest, resolve, render):
    source = resolve(step["input"])
    spatial.write_json(dest / "request.json", dict(step, input=str(source)))
    spatial.run_blender(dest, "capabilities/meshimport/scene.py")
    out = dest / "model.glb"
    report, errors = glbcheck._inspect(out, allow_open=True, check_quality=False)
    if errors:
        raise ValueError("; ".join(errors))
    lost = json.loads((dest / "gone.json").read_text(encoding="utf-8"))
    (dest / "gone.json").unlink()
    notes = [f"The texture {name} is not beside the model" for name in lost]
    if source.suffix.lower() == ".obj":
        notes += obj_faults(source)
    names = [m.get("name") for m in spatial.glb_info(out).get("materials", [])]
    spatial.plain_surface_file(out)
    geo, action = report["geometry"], report["action_readiness"]
    spatial.write_json(dest / "import.json", {
        "format": source.suffix.lower()[1:], "triangles": geo["triangles"], "size_m": report["bounds"]["size"],
        "materials": names,
        "images": len(report["images"]["items"]), "has_uv": "TEXCOORD_0" in geo["attributes"],
        "skins": action["skin_count"], "clips": action["animation_count"],
        "open_edges": geo["topology"]["open_edges"], "parts": geo["topology"]["components"], "warnings": notes})
    return out

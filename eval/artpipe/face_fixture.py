"""Original block head with named morphs for the faceanim example."""
import json
from pathlib import Path
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from spatial import GLBuffer


def face(path, width=.36):
    buf = GLBuffer()
    accessors = []

    def vec(rows):
        flat = [v for row in rows for v in row]
        view = buf.append(struct.pack(f"<{len(flat)}f", *flat))
        accessors.append(dict(bufferView=view, count=len(rows), type="VEC3", componentType=5126,
                              min=list(map(min, zip(*rows))), max=list(map(max, zip(*rows)))))
        return len(accessors) - 1

    def box(x, y, z, w, h, d, part):
        points = [(x + a*w, y + b*h, z + c*d)
                  for c in (-1, 1) for b in (-1, 1) for a in (-1, 1)]
        ids = [0,2,1,1,2,3,4,5,6,5,7,6,0,4,2,2,4,6,1,3,5,5,3,7,2,6,3,3,6,7,0,1,4,1,5,4]
        verts = [points[i] for i in ids]
        targets = []
        for kind in ("Jaw", "Blink", "Smile"):
            offsets = []
            for px, py, _ in verts:
                dx = dy = 0
                if part == "mouth" and kind == "Jaw" and py < y:
                    dy = -.145
                if part == "eye" and kind == "Blink":
                    dy = (y - py) * .9
                if part == "mouth" and kind == "Smile":
                    dx, dy = px * .45, .04
                offsets.append((dx, dy, 0))
            targets.append({"POSITION": vec(offsets)})
        return {"attributes": {"POSITION": vec(verts)}, "material": int(part != "head"), "targets": targets}

    parts = [box(0, .50, 0, width, .41, .27, "head"), box(0, .39, .278, .12, .014, .02, "mouth")]
    parts.extend(box(x, .62, .278, .04, .075, .02, "eye") for x in (-.14, .14))
    mats = [{"pbrMetallicRoughness": {"baseColorFactor": color, "metallicFactor": 0}}
            for color in ([.44, .81, .69, 1], [.008, .025, .04, 1])]
    mesh = {"primitives": parts, "weights": [0, 0, 0], "extras": {"targetNames": ["Jaw", "Blink", "Smile"]}}
    buf.write(path, {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
                     "nodes": [{"name": "Head", "mesh": 0}], "meshes": [mesh],
                     "materials": mats, "accessors": accessors})


def example():
    directory = ROOT / "tmp"
    directory.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(dir=directory, prefix="face-"))
    face(dest / "head.glb")
    return {"face": str((dest / "head.glb").relative_to(ROOT))}


if __name__ == "__main__":
    print(json.dumps(example(), separators=(",", ":")))

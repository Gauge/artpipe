"""Export of a `turn3d.Scene`: textured part meshes with yaw and pitch sliders, as GLB (morph targets) and JSON (3 x 3 keyforms).

The movement is z * sin(angle) for every point, so a slider at sin(angle) / sin(range) is exact for one axis alone.
Turning both at once adds a small product term, given as a third slider `yaw_pitch` (the product of the other two).
"""

from __future__ import annotations

import json
from pathlib import Path
import struct

import cv2
import numpy as np

import turn3d
from paths import entry_name

SCHEMA = "artpipe.turnmesh/1"
UNIT = 0.01        # GLB units per canvas pixel
SLIDERS = ("yaw", "pitch", "yaw_pitch")


def slider_values(yaw, pitch, yaw_range, pitch_range):
    """Slider positions for angles in degrees."""
    a = np.sin(np.radians(yaw)) / np.sin(np.radians(yaw_range)) if yaw_range else 0.0
    b = np.sin(np.radians(pitch)) / np.sin(np.radians(pitch_range)) if pitch_range else 0.0
    return float(a), float(b), float(a * b)


def part_mesh(scene, name, yaw, pitch, grid=turn3d.MESH_GRID):
    """Points, triangles (far to near) and moved points of one part. Keyforms are rows of pitch by columns of yaw."""
    row = scene.rows[name]
    ys, xs = np.nonzero(row["ext"])
    x0, y0 = max(int(xs.min()) - 2, 0), max(int(ys.min()) - 2, 0)
    x1, y1 = min(int(xs.max()) + 3, scene.W), min(int(ys.max()) + 3, scene.H)
    line = lambda a, b: np.unique(np.r_[np.arange(a, b, grid), b]).astype(np.float32)
    gx, gy = np.meshgrid(line(x0, x1), line(y0, y1))
    r, c = gx.shape
    used = np.zeros((r - 1, c - 1), bool)
    total = cv2.integral(row["ext"].astype(np.uint8))
    yy, xx = gy[:, 0].astype(int), gx[0].astype(int)
    for i in range(r - 1):
        used[i] = (total[yy[i + 1], xx[1:]] - total[yy[i], xx[1:]] - total[yy[i + 1], xx[:-1]] + total[yy[i], xx[:-1]]) > 0
    a = np.arange(r * c).reshape(r, c)
    A, B, C, D = a[:-1, :-1][used], a[:-1, 1:][used], a[1:, :-1][used], a[1:, 1:][used]
    tri = np.r_[np.c_[A, B, C], np.c_[B, D, C]]
    keep, tri = np.unique(tri, return_inverse=True)
    tri = tri.reshape(-1, 3)
    x, y = gx.ravel()[keep], gy.ravel()[keep]
    z = row["z"][np.clip(y.astype(int), 0, scene.H - 1), np.clip(x.astype(int), 0, scene.W - 1)]
    tri = tri[np.argsort(z[tri].mean(1), kind="stable")]

    def moved(a_, b_):
        X, Y, _, _ = scene.place(name, x, y, z, (a_, b_, 0, 0))
        return np.stack([X - x, Y - y], 1).astype(np.float32)

    keys = np.array([[moved(a_, b_) for a_ in (-yaw, 0, yaw)] for b_ in (-pitch, 0, pitch)])
    return {"name": name, "box": (x0, y0, x1, y1), "xy": np.stack([x, y], 1), "z": z, "tri": tri, "keys": keys, "moved": moved}


def sliders(mesh):
    """Offsets of the three sliders at 1, and rest offsets are zero."""
    k = mesh["keys"]
    a, b = (k[1, 2] - k[1, 0]) / 2, (k[2, 1] - k[0, 1]) / 2
    ab = (k[2, 2] - k[2, 0] - k[0, 2] + k[0, 0]) / 4
    return np.stack([a, b, ab])


def slider_error(meshes, yaw, pitch):
    """Largest distance in px between the true turn and the sliders over the whole range, with two and with three."""
    worst = {"two_sliders": 0.0, "three_sliders": 0.0}
    for m in meshes:
        s = sliders(m)
        for u in (-1, -0.5, 0.5, 1):
            for v in (-1, -0.5, 0, 0.5, 1):
                a, b, ab = slider_values(u * yaw, v * pitch, yaw, pitch)
                true = m["moved"](u * yaw, v * pitch)
                for key, est in (("two_sliders", a * s[0] + b * s[1]), ("three_sliders", a * s[0] + b * s[1] + ab * s[2])):
                    worst[key] = max(worst[key], float(np.linalg.norm(true - est, axis=1).max()))
    return {k: round(v, 2) for k, v in worst.items()}


def _texture(rgba, box):
    """Premultiplied float BGRA to a straight-alpha crop, with colour bled under the transparent edge."""
    x0, y0, x1, y1 = box
    t = rgba[y0:y1, x0:x1]
    a = np.clip(t[..., 3:], 0, 1)
    colour = np.clip(t[..., :3] / np.maximum(a, 1e-4), 0, 255)
    solid = a[..., 0] > 0.02
    if solid.any() and not solid.all():
        colour = np.where(solid[..., None], colour, turn3d.nearest(colour, solid))
    return np.clip(np.rint(np.dstack([colour, a * 255])), 0, 255).astype(np.uint8)


def export(scene, dest, yaw, pitch):
    """Write mesh/turn.glb, mesh/mesh.json, mesh/backdrop.png, mesh/textures and mesh/normals. Returns the facts for the report."""
    dest = Path(dest)
    for name in scene.order:
        entry_name(name, "mesh part")
    (dest / "textures").mkdir(parents=True, exist_ok=True)
    (dest / "normals").mkdir(exist_ok=True)
    meshes = [part_mesh(scene, n, yaw, pitch) for n in scene.order]
    sheets = []
    for level, key in enumerate(("band", "under", "shown")):  # the rim, then everything hidden, then the visible paint
        for i, m in enumerate(meshes):
            name = m["name"] + {"band": "_rim", "under": "_under", "shown": ""}[key]
            tex = _texture(scene.rows[m["name"]][key], m["box"])
            cv2.imwrite(str(dest / "textures" / f"{name}.png"), tex)
            sheets.append({"name": name, "part": m["name"], "kind": {"band": "rim", "under": "hidden", "shown": "visible"}[key],
                           "draw_order": level * len(meshes) + i, "mesh": m, "tex": tex})
    for m in meshes:
        x0, y0, x1, y1 = m["box"]
        n = np.clip(np.rint((scene.rows[m["name"]]["n"][y0:y1, x0:x1] * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)
        cv2.imwrite(str(dest / "normals" / f"{m['name']}.png"), n[..., ::-1])
    r1 = lambda v: np.round(np.asarray(v, float), 2).tolist()
    doc = {"schema": SCHEMA, "canvas": {"width": scene.W, "height": scene.H},
           "conventions": "canvas px, top-left origin, y down; yaw > 0 turns towards the viewer's right, pitch > 0 looks down; "
                          "keyforms[pitch][yaw] are point offsets; between them use sin(angle) / sin(range); "
                          "triangles are listed far to near and drawn in that order; textures are cropped to box; sheets of kind rim "
                          "carry the glow and fine hairs around the figure with some backdrop paint: leave them out on another backdrop",
           "yaw": [-yaw, 0, yaw], "pitch": [-pitch, 0, pitch],
           "parts": [{"name": m["name"], "parent": scene.rows[m["name"]]["parent"], "joint": scene.rows[m["name"]]["joint"],
                      "box": list(m["box"]), "points": r1(m["xy"]), "depth": r1(m["z"]), "triangles": m["tri"].tolist(),
                      "normals": f"normals/{m['name']}.png", "keyforms": [[r1(k) for k in row] for row in m["keys"]]} for m in meshes],
           "sheets": [{"name": s["name"], "part": s["part"], "kind": s["kind"], "draw_order": s["draw_order"],
                       "texture": f"textures/{s['name']}.png"} for s in sheets]}
    cv2.imwrite(str(dest / "backdrop.png"), np.clip(np.rint(scene.back), 0, 255).astype(np.uint8))
    (dest / "mesh.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
    write_glb(dest / "turn.glb", sheets, scene.W, scene.H, yaw, pitch)
    return {"parts": len(meshes), "points": int(sum(len(m["xy"]) for m in meshes)),
            "triangles": int(sum(len(m["tri"]) for m in meshes)), "error_px": slider_error(meshes, yaw, pitch)}


def write_glb(path, sheets, W, H, yaw, pitch):
    """One unlit, double-sided mesh node per sheet; morph targets yaw, pitch, yaw_pitch; y up, canvas centre at the origin."""
    blob, views, accessors = bytearray(), [], []

    def view(data, target=None):
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), **({"target": target} if target else {})})
        blob.extend(data)
        return len(views) - 1

    def accessor(arr, kind, component, target, bounds=False):
        row = {"bufferView": view(arr.tobytes(), target), "componentType": component, "count": len(arr) if kind != "SCALAR" else arr.size,
               "type": kind}
        if bounds:
            row.update(min=arr.min(0).astype(float).tolist(), max=arr.max(0).astype(float).tolist())
        accessors.append(row)
        return len(accessors) - 1

    doc = {"asset": {"version": "2.0", "generator": "artpipe turn3d"}, "extensionsUsed": ["KHR_materials_unlit"], "scene": 0,
           "scenes": [{"nodes": list(range(len(sheets)))}], "nodes": [], "meshes": [], "materials": [], "textures": [], "images": [],
           "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]}
    for i, s in enumerate(sheets):
        m = s["mesh"]
        x0, y0, x1, y1 = m["box"]
        flat = lambda xy: np.stack([xy[:, 0] * UNIT, -xy[:, 1] * UNIT, np.zeros(len(xy))], 1).astype("<f4")
        position = flat(m["xy"] - np.array([W / 2, H / 2]))
        position[:, 2] = s["draw_order"] * UNIT
        uv = ((m["xy"] - np.array([x0, y0])) / np.array([x1 - x0, y1 - y0])).astype("<f4")
        png = cv2.imencode(".png", s["tex"])[1].tobytes()
        doc["images"].append({"bufferView": view(png), "mimeType": "image/png", "name": s["name"]})
        doc["textures"].append({"sampler": 0, "source": i})
        doc["materials"].append({"name": s["name"], "alphaMode": "BLEND", "doubleSided": True, "extensions": {"KHR_materials_unlit": {}},
                                 "pbrMetallicRoughness": {"baseColorTexture": {"index": i}, "metallicFactor": 0}})
        tri = m["tri"][:, ::-1]                                # y was flipped, so the winding is too
        doc["meshes"].append({"name": s["name"], "weights": [0, 0, 0], "extras": {"targetNames": list(SLIDERS)}, "primitives": [{
            "attributes": {"POSITION": accessor(position, "VEC3", 5126, 34962, True), "TEXCOORD_0": accessor(uv, "VEC2", 5126, 34962)},
            "indices": accessor(tri.astype("<u4").ravel(), "SCALAR", 5125, 34963), "material": i,
            "targets": [{"POSITION": accessor(flat(d), "VEC3", 5126, 34962, True)} for d in sliders(m)]}]})
        doc["nodes"].append({"name": s["name"], "mesh": i, "extras": {"draw_order": s["draw_order"], "part": s["part"], "kind": s["kind"]}})
    doc["extras"] = {"yaw_range": yaw, "pitch_range": pitch, "pixels_per_unit": 1 / UNIT, "canvas": [W, H],
                     "sliders": "yaw = sin(angle) / sin(yaw_range), pitch likewise, yaw_pitch = yaw * pitch"}
    while len(blob) % 4:
        blob.append(0)
    doc.update(bufferViews=views, accessors=accessors, buffers=[{"byteLength": len(blob)}])
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<I4s", len(text), b"JSON")
                           + text + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))


def draw_glb(path, yaw, pitch, *, product=True, fine=1):
    """Load a turn.glb back and draw it flat, as a game engine would. BGRA uint8. For checking the export."""
    raw = Path(path).read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc, blob = json.loads(raw[20:20 + size]), raw[28 + size:]
    W, H = doc["extras"]["canvas"]

    def data(view_index):
        v = doc["bufferViews"][view_index]
        return blob[v["byteOffset"]:v["byteOffset"] + v["byteLength"]]

    def read(index):
        a = doc["accessors"][index]
        arr = np.frombuffer(data(a["bufferView"]), "<f4" if a["componentType"] == 5126 else "<u4")
        return arr.reshape(a["count"], -1)

    weights = slider_values(yaw, pitch, doc["extras"]["yaw_range"], doc["extras"]["pitch_range"])
    out, q = np.zeros((H, W, 4), np.float32), (fine - 1) / 2
    for node in sorted(doc["nodes"], key=lambda n: n["extras"]["draw_order"]):
        prim = doc["meshes"][node["mesh"]]["primitives"][0]
        xyz = read(prim["attributes"]["POSITION"]).copy()
        for k, w in enumerate(weights[:3 if product else 2]):
            xyz += w * read(prim["targets"][k]["POSITION"])
        uv = read(prim["attributes"]["TEXCOORD_0"])
        tex = cv2.imdecode(np.frombuffer(data(doc["images"][prim["material"]]["bufferView"]), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
        tex[..., 3] /= 255
        tex[..., :3] *= tex[..., 3:]
        tri = read(prim["indices"]).reshape(-1, 3)
        x, y = xyz[:, 0] / UNIT + W / 2, -xyz[:, 1] / UNIT + H / 2
        h, w = tex.shape[:2]
        at = turn3d.draw_triangles((x * fine + q)[tri], (y * fine + q)[tri], (uv[:, 0] * w)[tri], (uv[:, 1] * h)[tri], W * fine, H * fine)
        t = cv2.remap(tex, at[..., 0], at[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
        t = cv2.resize(t, (W, H), interpolation=cv2.INTER_AREA) if fine > 1 else t
        t[..., 3] = np.clip(t[..., 3], 0, 1)
        t[..., :3] = np.clip(t[..., :3], 0, 255 * t[..., 3:])
        out = out * (1 - t[..., 3:]) + t
    a = np.clip(out[..., 3:], 0, 1)
    return np.clip(np.rint(np.dstack([out[..., :3] / np.maximum(a, 1e-4), a * 255])), 0, 255).astype(np.uint8)

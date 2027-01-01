"""Measured marks for step 6: is every piece of the list on the dressed figure, is the head's paint still there, does a band stand off, do hair ends dissolve.

Reads the finished dressed glb, the layer list with its marks and the head of step 5. It marks places to look at and never passes, refuses or stops anything."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import io
import json
import sys

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
from scipy import ndimage as nd

import glbcheck
import six_steps as six
from capabilities.retexture import raster

SHOWN = 300               # pixels of a mark that make a piece worth looking for in a view
FOUND = .05               # less of its mark than this: the piece is not there
OFF = 12.                 # millimetres a band may reach beyond the outline of what lies under it: strap, its own thickness and the outline's step
DOTS = .15                # share of the last quarter of a strand that may be single dots
CLOSER = 3                # the head is compared this much larger than the sheet
PAINT = 9                 # grey levels a line must stand out from the skin around it to be a mark
LOST = 150                # so many pixels of the enlarged head in one spot, a finger long line, are a lost mark
OPEN = np.ones((3, 3), bool)


def meshes(path, only=None):
    """{node: (points, faces, uv, texture)} of the scene; a bound figure stands in its rest pose. Full copies that no scene shows are left out."""
    doc, blob, _ = glbcheck._parse_glb_container(Path(path))
    data, nodes, out = [blob or b""], doc.get("nodes", []), {}
    read = lambda i: np.asarray(glbcheck._read_accessor_array(i, doc["accessors"], doc["bufferViews"], data))
    stack, seen = [(i, np.eye(4)) for i in doc["scenes"][doc.get("scene", 0)]["nodes"]], set()
    while stack:
        i, parent = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        node = nodes[i]
        world = parent @ glbcheck._node_local_matrix(node, i, [])
        stack += [(c, world) for c in node.get("children", [])]
        name = node.get("name", f"node {i}")
        if "mesh" not in node or name.startswith("Full ") or only and not name.startswith(only):
            continue
        place = np.eye(4) if "skin" in node else world       # a bound mesh ignores the place of its node
        points, faces, uvs, base, colour = [], [], [], 0, None
        for q in doc["meshes"][node["mesh"]]["primitives"]:
            p = read(q["attributes"]["POSITION"]).astype(float)
            f = read(q["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in q else np.arange(len(p)).reshape(-1, 3)
            points.append(p @ place[:3, :3].T + place[:3, 3])
            faces.append(f + base)
            uvs.append(read(q["attributes"]["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in q["attributes"] else np.zeros((len(p), 2)))
            base += len(p)
            look = doc["materials"][q["material"]].get("pbrMetallicRoughness", {}).get("baseColorTexture") if only and "material" in q else None
            if look:
                v = doc["bufferViews"][doc["images"][doc["textures"][look["index"]]["source"]]["bufferView"]]
                at = v.get("byteOffset", 0)
                colour = np.asarray(Image.open(io.BytesIO(bytes(blob[at:at + v["byteLength"]]))).convert("L"), np.float32)
        out[name] = np.concatenate(points), np.concatenate(faces), np.concatenate(uvs), colour
    return out


def owner(node, ids):
    """the layer a node of the glb belongs to: its own name, or its name and a part behind it"""
    return next((i for i in sorted(ids, key=len, reverse=True) if node == i or node.startswith((i + ".", i + " ", i + "_"))), None)


def closer(camera, angle, middle, zoom=CLOSER, side=600):
    """the same camera with a longer lens, looking at one point"""
    v = camera["views"][str(int(angle))]
    x, y = six.project(camera, angle, middle)
    return {**camera, "views": {str(int(angle)): {**v, "focal_pixels": v["focal_pixels"] * zoom, "axis_column": side / 2 - (x - v["axis_column"]) * zoom,
                                                "middle_row": side / 2 - (y - v["middle_row"]) * zoom}}}, (side, side), (float(x), float(y))


def drawn(camera, angle, mesh, size=six.SIZE):
    """face, place in it and distance of every pixel of one mesh"""
    points, faces = mesh[:2]
    a = np.radians(camera["views"][str(int(angle))]["turn"])
    far = -(points[:, 0] * np.sin(a) + points[:, 2] * np.cos(a))
    face, bary, _, near = raster.fill(np.stack(six.project(camera, angle, points), -1)[faces], size, far[faces])
    return face, bary, near


def alpha(path):
    if not path.is_file():
        return None
    with Image.open(path) as im:
        m = np.asarray(im.getchannel("A") if im.mode in ("RGBA", "LA") else im.convert("L")) > 127
    return m if m.shape == six.SIZE[::-1] and m.mean() < .9 else None


def sheet_mark(root, name, angle):
    """(where the drawing shows the piece, is that sure). Sure only where both kinds of mark agree: one alone may be a neighbour's, or a part that was drawn on under other pieces."""
    whole, seen = (alpha(root / "2-layers" / name / f"{kind}_{angle}.png") for kind in ("object", "seen"))
    if whole is None or seen is None:
        return whole if seen is None else seen, False
    return whole & nd.binary_dilation(seen, OPEN, 2), True


def view(root, camera, angle, nodes, ids, bands):
    """what one view says: seen pixels per piece, how far bands stand off, how much of a strand's end is dots"""
    deep = {n: drawn(camera, angle, m)[2] for n, m in nodes.items()}
    front = np.minimum.reduce(list(deep.values()))
    shown = {n: np.isfinite(z) & (z <= front + 1e-6) for n, z in deep.items()}
    whose = {n: owner(n, ids) for n in nodes}
    empty = np.zeros(front.shape, bool)
    millimetre = camera["distance_m"] * 1000 / camera["views"][str(int(angle))]["focal_pixels"]
    out = {"seen": {}, "drawn": {}, "sure": set(), "off": {}, "dots": {}, "skin": np.any([shown[n] for n in nodes if n.startswith("skin")] or [empty], 0)}
    for k, i in enumerate(ids):
        mine = np.any([shown[n] for n in nodes if whose[n] == i] or [empty], 0)
        mark, sure = sheet_mark(root, i, angle)
        out["seen"][i], out["drawn"][i] = int(mine.sum()), 0 if mark is None else int(mark.sum())
        if sure:
            out["sure"].add(i)
        if i in bands and mine.any():
            under = np.any([np.isfinite(deep[n]) for n in nodes if whose[n] is None or ids.index(whose[n]) > k] or [empty], 0)
            beyond = nd.distance_transform_edt(~under)[mine & ~under]
            if len(beyond) >= 40:
                out["off"][i] = float(np.percentile(beyond, 95)) * millimetre
    hair = [n for n in nodes if whose[n] == "hair" or whose[n] and whose[n].startswith("hair")]
    for n in hair:
        rows = np.flatnonzero(shown[n].any(1))
        if shown[n].sum() < SHOWN or not len(rows):
            continue
        end = shown[n].copy()
        end[:int(rows[0] + .75 * (rows[-1] - rows[0]))] = False
        if end.sum() >= 150:
            out["dots"][n] = float(1 - nd.binary_opening(end, OPEN).sum() / end.sum())
    return out


def lines_on(grey, where):
    """how much darker or lighter every pixel is than the skin around it"""
    w = where.astype(np.float32)
    around = nd.gaussian_filter(grey * w, 7) / np.maximum(nd.gaussian_filter(w, 7), 1e-3)
    return np.where(where, grey - around, 0)


def paint(camera, angle, bare, dressed, skin):
    """(pixels of marks on the bare head that stay in sight, the pixels of every spot where they are gone) in one view, both heads sampled per pixel from their own texture"""
    points = bare[0]
    top = points[:, 1].max()
    middle = np.array([0, top - .14, np.median(points[points[:, 1] > top - .28, 2])])
    near, size, (x, y) = closer(camera, angle, middle)
    grey, on = [], []
    for mesh in (bare, dressed):
        keep = mesh[1][(mesh[0][mesh[1], 1] > top - .3).any(1)]
        face, bary, _ = drawn(near, angle, (mesh[0], keep), size)
        hit, uv, tex = face >= 0, np.zeros((*face.shape, 2)), mesh[3]
        uv[hit] = (mesh[2][keep[face[hit]]] * bary[hit][..., None]).sum(1)
        grey.append(nd.map_coordinates(tex, [uv[..., 1] * tex.shape[0] - .5, uv[..., 0] * tex.shape[1] - .5], order=1, mode="nearest"))
        on.append(hit)
    rows, cols = (np.arange(size[1]) + .5 - size[1] / 2) / CLOSER + y, (np.arange(size[0]) + .5 - size[0] / 2) / CLOSER + x
    inside = skin[np.clip(rows.astype(int), 0, skin.shape[0] - 1)][:, np.clip(cols.astype(int), 0, skin.shape[1] - 1)]
    both = nd.binary_erosion(on[0] & on[1] & inside, OPEN, 3)
    was, now = (lines_on(g, both) for g in grey)
    marks = nd.binary_erosion(both, OPEN, 3) & (np.abs(was) > PAINT)
    gone = marks & (now * np.sign(was) < .4 * np.abs(was))
    spot, _ = nd.label(nd.binary_closing(gone, OPEN, 2), OPEN)
    return int(marks.sum()), [int(n) for n in np.bincount(spot[gone], minlength=1)[1:] if n >= LOST]


def reasons(glb):
    """what the fitting itself wrote about pieces it could not place"""
    path = Path(glb).with_name("fit.json")
    rows = six.read(path).get("objects", {}) if path.is_file() else {}
    return {i: str(r.get("reason")) for i, r in rows.items() if isinstance(r, dict) and r.get("reason") and r.get("status") != "placed"}


def look(root, glb=None, left_out=None):
    """the marks for the step's report, each with its numbers; `lines` says them in plain words, a missing piece first"""
    root = Path(root)
    glb = Path(glb) if glb else root / six.STEPS[-1] / "dressed.glb"
    rows = {r["id"]: r for r in six.read(root / "2-layers/step.json")["layers"]}
    ids = list(rows)
    camera, nodes, why, left_out = six.camera(six.last_camera(root)), meshes(glb), reasons(glb), left_out or {}
    bands = {i for i in ids if rows[i].get("form") == "band"}
    with ThreadPoolExecutor(3) as pool:
        views = dict(zip(six.ANGLES, pool.map(lambda a: view(root, camera, a, nodes, ids, bands), six.ANGLES)))
    record = {"missing": [], "part_missing": [], "stands_off": [], "dissolves": [], "paint": {}}
    for i in ids:
        shown = {a: (v["seen"][i], v["drawn"][i]) for a, v in views.items()}
        want, got = sum(d for _, d in shown.values()), sum(s for s, _ in shown.values())
        there = any(owner(n, ids) == i for n in nodes)
        hidden = any(d >= SHOWN for _, d in shown.values()) and got <= FOUND * want      # a piece no view of the sheet shows may lie wholly under others
        if i not in left_out and (hidden or not there):
            record["missing"].append({"piece": i, "seen": got, "drawn": want, "views": [a for a, (_, d) in shown.items() if d >= SHOWN], **({"why": why[i]} if i in why else {})})
        elif i not in left_out:
            gone = [a for a, (s, d) in shown.items() if i in views[a]["sure"] and d >= SHOWN and s <= FOUND * d]
            if gone:
                record["part_missing"].append({"piece": i, "views": gone})
        record["stands_off"] += [{"piece": i, "view": a, "mm": round(v["off"][i], 1)} for a, v in views.items() if v["off"].get(i, 0) > OFF]
    record["dissolves"] = [{"piece": n, "view": a, "share": round(s, 2)} for a, v in views.items() for n, s in v["dots"].items() if s > DOTS]
    bare = next(iter(meshes(root / "5-rig/rig.glb", "skin").values()), None)
    worn = next(iter(meshes(glb, "skin").values()), None)
    if bare is None or worn is None or bare[3] is None or worn[3] is None:
        record["paint"] = {"why": "no painted skin in one of the two files"}
    else:
        for a in ("000", "090", "270"):
            marks, gone = paint(camera, a, bare, worn, views[a]["skin"])
            record["paint"][a] = {"marks": marks, "gone": gone}
    return {**record, "glb": six.digest(glb), "lines": lines(record, rows)}


def lines(record, rows):
    name = lambda i: f"{i} ({rows[i]['name']})" if i in rows else i
    out = [f"MISSING: {name(r['piece'])} is on the list and drawn at {', '.join(r['views']) or 'no straight view'}, but not on the dressed figure." + (f" The fitting says: {r['why']}." if r.get("why") else "") for r in record["missing"]]
    out += [f"{name(r['piece'])} is drawn at {', '.join(r['views'])}, but nothing of it is seen there." for r in record["part_missing"]]
    lost = [f"{len(r['gone'])} at {a}" for a, r in record["paint"].items() if isinstance(r, dict) and r["gone"]]
    if lost:
        out.append(f"Paint of the bare head is gone after dressing (scar, brow, line). Spots: {', '.join(lost)}.")
    out += [f"{name(r['piece'])} stands off at {r['view']}: it reaches {r['mm']:.0f} mm beyond what lies under it." for r in record["stands_off"]]
    return out + [f"{r['piece']} dissolves at its end at {r['view']}: {r['share']:.0%} of it are single dots." for r in record["dissolves"]]


def fits(root, found, glb=None):
    """do the marks belong to the figure that lies there now?"""
    glb = Path(glb) if glb else Path(root) / six.STEPS[-1] / "dressed.glb"
    return bool(found) and glb.is_file() and six.digest(glb) == found.get("glb")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", help="the character's folder")
    p.add_argument("--glb", help="the dressed figure, when it does not lie in 6-objects yet")
    p.add_argument("--report", help="the json the marks go into; without it 6-objects/step.json when it is there")
    a = p.parse_args(argv)
    own = Path(a.report) if a.report else Path(a.folder) / six.STEPS[-1] / "step.json"
    had = six.read(own) if own.is_file() else {}
    try:
        found = look(a.folder, a.glb, had.get("without"))
    except (OSError, ValueError, KeyError, IndexError, TypeError, six.Fault) as e:      # a mark that cannot be measured stops nobody
        print(json.dumps({"ok": True, "marks": None, "why": f"{type(e).__name__}: {e}"}, ensure_ascii=False))
        return
    if a.report or own.is_file() and not a.glb:
        six.write(own, {**had, "marks": found})
    print(json.dumps({"ok": True, "marks": found}, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())

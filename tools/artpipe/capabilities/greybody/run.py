"""The grey body of a dressed figure: drawn in a tight plain suit, fitted with the shared body, judged, written for step 2."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

import peel_body
import six_steps
import spatial
from paths import code_root

from ..undress.run import unpinned
from . import shape
from .plan import ANGLES, figure, validate


def solid(path, size):
    from capabilities.basemesh.run import read
    return read(path, size)


def draw_suits(told, work, seeds):
    """what bodysuit.py says about its four drawings; stops only without a front"""
    spatial.write_json(work / "figure.json", told)
    done = subprocess.run([sys.executable, "-B", str(code_root / "tools/artpipe/bodysuit.py"), str(work / "figure.json"), "--seeds", str(seeds)],
                          cwd=code_root, capture_output=True, text=True, env=unpinned())
    print(done.stdout[-4000:], done.stderr[-4000:], sep="\n")
    said = (done.stdout.strip().splitlines() or [""])[-1] if not done.returncode else (done.stderr.strip().splitlines() or [""])[-1]
    try:
        said = json.loads(said)
    except ValueError:
        said = {"why": said or f"bodysuit.py ended with {done.returncode}"}
    if done.returncode or said.get("why"):
        raise RuntimeError(f"No drawing in the plain suit: {said.get('why')}")
    return said["open"]


def run(step, dest, resolve, render):
    from owned_paths import managed_work
    validate(step)
    character = json.loads(Path(resolve(step["character"])).read_text(encoding="utf-8"))
    sheet = Path(resolve(step["sheet"]))
    missing = [p.name for a in ANGLES for p in (sheet / f"view_{a}.png", sheet / f"cut_{a}.png") if not p.is_file()]
    missing += [] if (sheet / "camera.json").is_file() else ["camera.json"]
    if missing:
        raise ValueError(f"Missing in the sheet folder: {', '.join(missing)}")
    data = json.loads((sheet / "camera.json").read_text(encoding="utf-8"))
    known = hashlib.sha256(b"".join((sheet / f"view_{a}.png").read_bytes() for a in ANGLES)).hexdigest()[:12]
    with managed_work(code_root, Path(step["work"]) / known, "greybody", [sheet, resolve(step["character"])]) as work:
        return _build(step, dest, character, sheet, data, work)


def _build(step, dest, character, sheet, data, work):
    told, notes = figure(character, sheet, work), []
    pictures, dressed = {}, {}
    for a in ANGLES:
        pictures[int(a)], dressed[int(a)] = solid(sheet / f"cut_{a}.png", data["picture_size"])
    if character.get("trunk", "own") == "block":                     # never drawn without clothes, the dressed outline is the limit
        made = blocked(data, pictures, dressed, told, dest)
        drawn = {}
    else:
        notes += draw_suits(told, work, step.get("seeds", 2))
        made, drawn = suited(data, dressed, told, work, dest, notes)
    points, faces, weights, names, joints, camera, extra = made
    rows = shape.judge(points, faces, camera, drawn, dressed)
    least = min((r["overlap"] for r in rows.values() if "overlap" in r), default=1.)
    out = max(r["outside_share"] for r in rows.values())
    if least < shape.LEAST or out > 1 - shape.LEAST:
        raise RuntimeError(f"No body fits this figure: it fills {least:.0%} of the drawn outline and {out:.0%} of it stand out of the clothes. "
                           "Draw the sheet again with arms clear of the body, or set trunk to block for a short or big-headed figure")
    notes += shape.open_points(rows)
    np.savez_compressed(dest / "body.npz", points=points.astype("f4"), faces=faces.astype("i4"), weights=weights.astype("f4"),
                        joints=np.array(names, dtype="U"), joint_places=joints.astype("f4"), **extra)
    spatial.write_json(dest / "camera.json", camera)
    depth = dest / "depth.json"
    inside = {"inside_mm": json.loads(depth.read_text())} if depth.is_file() else {}
    depth.unlink(missing_ok=True)
    spatial.write_json(dest / "greybody.json", {"schema": "artpipe.greybody/1", "trunk": character.get("trunk", "own"), "views": rows,
                                              **inside, "open": notes})
    peel_body.write(dest / "body.npz", dest / "camera.json", dest, dressed[0])
    picture(dest, sheet, work, drawn, data["picture_size"])
    return dest / "sheet.png"


def finder(work):
    from capabilities.basemesh.run import Finder
    return Finder(work / "points")


def suited(data, dressed, told, work, dest, notes):
    from capabilities.basemesh.common import common as shared
    from scipy import ndimage as nd
    seen, drawn = {}, {}
    for a in ANGLES:
        p, y = work / "body" / f"suit_{a}.png", int(a)
        if p.is_file():
            seen[y], mask = solid(p, data["picture_size"])
            mask &= nd.distance_transform_edt(~dressed[y]) <= shape.OUTSIDE         # the clothes are the upper limit
            label, n = nd.label(mask)
            drawn[y] = label == 1 + np.argmax(nd.sum(mask, label, range(1, n + 1)))
    if not {90, 270} & set(drawn):
        raise RuntimeError("No side of the figure could be drawn in the plain suit, so nobody knows how deep the body is. Run again with another seed in character.json")
    found = finder(work)(seen)
    if "face" not in found[0] or "body" not in found[0]:
        raise RuntimeError("No human face or body was found in the front drawing. Set trunk to block for a short or big-headed figure")
    drawn, signs, levels, sides, views = deeper(data, drawn, dressed, found[0]["body"], work)
    points, joints, camera, left = shape.fitted(data, drawn, found, told["who"], told["age"])
    notes += [f"{y:03d} counted only for {'the depth' if y in signs else 'nothing'} of the body, {why}" for y, why in left.items()]
    common, high = shared(), 0.
    if levels:
        sides = shape.above_legs(sides, views, left, levels)
        points, joints, _ = shape.deepened(points, joints, common.weights, list(common.base.joint_names), sides, levels, data["distance_m"])
        high = levels[1] / (points[:, 1].max() - points[:, 1].min())
    for y in {*left, *(set(dressed) - set(drawn)), *(signs if levels else ())}:      # its picture still shows where the body has to stand
        camera = shape.stood(camera, y, points, common.quads, drawn.get(y, dressed[y]), high if y % 180 else 0.)
    points, joints, _ = shape.footed(points, joints, common.weights, list(common.base.joint_names), common.quads, camera, dressed)
    inside, said = shape.gaps(points, shape.trunk_faces(common.quads, common.weights, list(common.base.joint_names)), camera, dressed, signs, levels)
    notes += said
    spatial.write_json(dest / "depth.json", inside)
    return (points, common.quads, common.weights, list(common.base.joint_names), joints, camera, {}), {y: m for y, m in drawn.items() if y not in left}


def deeper(data, drawn, dressed, marks, work):
    """the drawn sides as deep as the clothes ask for: (outlines, signs of the clothes, heights of shoulder, hip and knee, depth of each side, their views)"""
    from capabilities.basemesh.view import Camera
    front, there = Camera(data, 0), {y: work / "body" / f"clothes_{y:03d}.png" for y in {90, 270} & set(drawn)}
    there = {y: p for y, p in there.items() if p.is_file()}
    if not there:
        return drawn, {}, None, [], []
    levels = [float(np.mean([front.height_at(marks[k][1]) for k in pair])) for pair in ((11, 12), (23, 24), (25, 26))]
    signs, out, sides, views, wide = {}, dict(drawn), [], [], shape.widths(drawn.get(0, dressed[0]), front)
    ends = lambda m: np.flatnonzero(m.any(1))[[0, -1]]
    tall = np.ptp([front.height_at(r) for r in ends(dressed[0])])
    for y, p in there.items():
        signs[y] = list(np.moveaxis(np.asarray(Image.open(p).convert("RGB").resize(data["picture_size"], Image.NEAREST)) > 127, -1, 0))
        camera, (top, ground) = Camera(data, y), ends(dressed[y])
        camera.focal = camera.distance * (ground - top) / tall       # this drawing in its own size, its soles on the ground
        camera.middle += ground - camera(np.array([[0, 0., 0]]))[0][0, 1]
        told = drawn[y], dressed[y], signs[y], camera, levels, wide
        out[y] = shape.deep(*told)
        rows, at = shape.wanted(*told)
        metres = lambda v: (v - at.mean()) / (camera.focal / camera.distance) * (-1 if y == 90 else 1)
        crown = ends(drawn[y])[0]
        head = np.arange(int(crown + .02 * (ground - top)), int(crown + .09 * (ground - top)), 3)
        across = np.array([np.flatnonzero(drawn[y][r])[[0, -1]] for r in head], float)
        high = np.array([camera.height_at(r) for r in rows])
        if len(rows):
            views.append(y)
            deep = metres(at)
            if six_steps.stride(dressed[y]):                         # two legs one before the other look like one deep thigh
                deep[high < levels[1]] = np.nan
            sides.append((high[::-1], deep[::-1], [camera.height_at(crown) - camera.height_at(r) for r in head], metres(across)))
    walks = {y for y in there if six_steps.stride(dressed[y])}
    if {90, 270} & set(out) - walks:                                 # one straight side is enough for the fit
        out = {y: m for y, m in out.items() if y not in walks}
    return out, signs, levels, sides, views


def blocked(data, pictures, dressed, told, dest):
    from capabilities.basemesh.common import common as shared
    found = finder(dest / "points")(pictures)
    points, joints, _, _ = shape.fitted(data, dressed, found, told["who"], told["age"])
    common = shared()
    names = list(common.base.joint_names)
    points, joints, _ = shape.footed(points, joints, common.weights, names, common.quads, data, dressed)
    points = shape.calm(shape.slimmer(points, joints, common.weights, names, .25), common.weights, names, common.mean)
    points, faces, weights, first = shape.block(points, common.tris, common.weights, names, joints)
    return points, faces, weights, names, joints, data, {"block_from": np.array(first)}


def picture(dest, sheet, work, drawn, size):
    """dressed, in the suit, the body, and the body in the dressed picture"""
    small, rows = (size[0] // 2, size[1] // 2), [[], [], []]
    for a in ANGLES:
        view = Image.open(sheet / f"view_{a}.png").convert("RGB")
        body, plain = Image.open(dest / f"body_{a}.png"), Image.new("RGB", size, (235, 235, 235))
        suit = work / "body" / f"whole_{a}.png"
        over = Image.blend(view, Image.composite(body.convert("RGB"), view, body.getchannel("A")), .6)
        rows[0].append(over)
        rows[1].append(Image.open(suit).convert("RGB") if int(a) in drawn and suit.is_file() else plain)
        rows[2].append(Image.composite(body.convert("RGB"), plain, body.getchannel("A")))
    Image.fromarray(np.concatenate([np.concatenate([np.asarray(p.resize(small, Image.LANCZOS)) for p in row], 1) for row in rows])).save(dest / "sheet.png")

"""Compare a model with its pictures from every direction. No direction counts more than another, the worst one decides.

    python match.py MODEL.glb VIEWS.json [--parts PARTS.json] [--motion MOTION.json]

Pictures stand on transparency. VIEWS.json tells for each the camera it was taken with (see `cameras`). The model's own
place counts: standing on Y = 0 as the pictures do. A model that only stands somewhere else is measured both ways.
"""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from capabilities.retexture.raster import Camera, nearest_faces
import workbench.moves as moves
from workbench.posed import Model
from workbench.sight import Sight, from_glb, named_views, to_glb

LIMITS = json.loads((Path(__file__).parent / "limits.json").read_text())
LACKS, TOO_MUCH = "the model lacks something here", "the model has too much here"
SLIT = .5           # percent of the height: narrower gaps in an outline are not measured, a pixel decides them


def reference_views(sheet):
    return {**sheet, "views": [entry for entry in sheet["views"] if entry.get("reference", True)]}


def cameras(views):
    """{name: Camera}. A view has yaw and pitch in degrees (0 front, 90 own left side, pitch 90 from above), `scale`
    in pixels per metre and `centre`, the middle of the picture in metres along the camera's right and up."""
    out = {}
    for v in views["views"]:
        cam = Camera(v["yaw"], v["pitch"], np.zeros((1, 3)), v["size"])
        cam.scale, cam.centre = float(v["scale"]), np.array(v["centre"], float)
        out[v["name"]] = cam
    return out


class RegisteredCamera:
    """The sheet camera adapted to comparison inputs and scales in glTF metres."""

    def __init__(self, entry, size):
        self.sight = Sight.read(entry, size)
        self.size = size
        self.scale = self.sight.scale * 1000
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("a registered camera needs a positive pixel scale")

    def project(self, points):
        points = from_glb(points)
        camera = self.sight
        if camera.distance and ((points - camera.at) @ camera.back >= camera.distance).any():
            raise ValueError("some model vertices lie behind the registered camera")
        xy, depth = camera.project(points)
        return xy[:, 0], xy[:, 1], depth


class OrthographicCamera(RegisteredCamera):
    """The registered orthographic image plane in glTF metres."""

    def __init__(self, entry, size):
        super().__init__(entry, size)
        camera = self.sight
        if camera.distance:
            raise ValueError(f"{entry.get('name', 'view')}: this check needs a registered orthographic camera")
        self.right, self.up, self.back = to_glb([camera.right, camera.up, camera.back]) * 1000
        self.centre = to_glb(camera.at) @ np.stack((self.right, self.up)).T
        self.centre += (np.asarray(self.size) / 2 - camera.pixel) * [1, -1] / self.scale


def drawn(path):
    from PIL import Image
    with Image.open(path) as im:
        if im.mode != "RGBA":
            raise ValueError(f"{path} needs a transparent background")
        return np.asarray(im)[..., 3] > 127


def render(points, faces, cam):
    """(mask, triangle at each pixel)"""
    x, y, z = cam.project(points)
    size = (cam.size, cam.size) if np.isscalar(cam.size) else cam.size
    face = nearest_faces(np.column_stack((x, y)), faces, z, size)
    return face >= 0, face


def rim(mask):
    return mask & ~ndimage.binary_erosion(mask, np.ones((3, 3)), border_value=0)


def closed(mask, radius):
    if radius < 1:
        return mask
    wide = np.pad(mask, radius + 1)
    grown = ndimage.distance_transform_edt(~wide) <= radius
    return (ndimage.distance_transform_edt(grown) > radius)[radius + 1:-radius - 1, radius + 1:-radius - 1]


def outline_error(want, got, slit):
    """[(distance in pixels, x, y, what)] of every rim pixel, both ways. Openings of an outline count as rims too."""
    rows = []
    for one, other, out, within in ((want, got, LACKS, TOO_MUCH), (got, want, TOO_MUCH, LACKS)):
        own, mates = np.argwhere(rim(closed(one, slit))), np.argwhere(rim(other) | rim(closed(other, slit)))
        if not len(own) or not len(mates):
            return None
        far = cKDTree(mates).query(own)[0]
        inside = other[own[:, 0], own[:, 1]]
        rows.append((far, own[:, 1], own[:, 0], np.where(inside, within, out)))
    return [np.concatenate(c) for c in zip(*rows)]


def worst(errors, name, cam, height, face, owner, box, count=3):
    """The largest errors of one view, one per place, said in words an agent can use."""
    far, x, y, what = errors
    left, out = np.ones(len(far), bool), []
    while left.any() and len(out) < count:
        i = np.flatnonzero(left)[far[left].argmax()]
        size = 100 * far[i] / cam.scale / height
        if out and size < .4 * LIMITS["outline_pct"]:
            break
        near = np.argwhere(face >= 0)
        spot = near[((near - (y[i], x[i])) ** 2).sum(1).argmin()]
        low, high = box
        out.append({"off_pct": round(float(size), 2), "up_pct": round(100 * (high[1] - y[i]) / max(high[1] - low[1], 1)), "across_pct": round(100 * (x[i] - low[0]) / max(high[0] - low[0], 1)),
                    "what": str(what[i]), "nearest_part": owner[face[spot[0], spot[1]]]})
        left &= (x - x[i]) ** 2 + (y - y[i]) ** 2 > (.08 * height * cam.scale) ** 2
    return out


def object_height(model, views):
    height = views.get("height")
    if height is None:
        heights = [points[:, 1] for points, _ in model.parts.values()]
        height = max(h.max() for h in heights) - min(h.min() for h in heights)
    if not np.isfinite(height) or height <= 0:
        raise ValueError("give a positive object height in metres")
    return float(height)


def outlines(model, views, folder, details=True):
    views = reference_views(views)
    entries = named_views(views["views"])
    if not entries:
        raise ValueError("give at least one reference picture")
    height = object_height(model, views)
    names = list(model.parts)
    points = np.concatenate([model.parts[n][0] for n in names])
    sizes = np.cumsum([0, *(len(model.parts[n][0]) for n in names)])
    faces = np.concatenate([model.parts[n][1] + s for n, s in zip(names, sizes)])
    owner = [n for n in names for _ in model.parts[n][1]]
    masks = {name: drawn(Path(folder) / entry["image"]) for name, entry in entries.items()}
    cams = {name: RegisteredCamera(entry, masks[name].shape[::-1]) for name, entry in entries.items()}

    def measure(at, tell):
        rows = []
        for name, cam in cams.items():
            mask, face = render(at, faces, cam)
            errors = outline_error(masks[name], mask, round(SLIT * height * cam.scale / 100))
            if errors is None:
                rows.append({"view": name, "off_pct": 100., "where": [{"what": "the model is not in this picture"}]})
                continue
            row = {"view": name, "off_pct": round(100 * float(errors[0].max()) / cam.scale / height, 2)}
            if tell:
                ys, xs = np.nonzero(masks[name])
                row["where"] = worst(errors, name, cam, height, face, owner, ((xs.min(), ys.min()), (xs.max(), ys.max())))
            rows.append(row)
        return rows
    low, high = points.min(0), points.max(0)
    size = {"height_pct": round(100 * float(high[1] - low[1]) / height, 1)}
    if not .2 < (high[1] - low[1]) / height < 5:
        return {"worst_pct": 100., "views": [], **size, "hint": f"The model is {high[1] - low[1]:.4g} high and the object {height:.4g}. Both count in metres"}
    rows, shift = measure(points, details), np.zeros(3)
    goal = np.array(views.get("low", low)), np.array(views.get("high", high))
    move = np.array([(goal[0][0] + goal[1][0] - low[0] - high[0]) / 2, goal[0][1] - low[1], (goal[0][2] + goal[1][2] - low[2] - high[2]) / 2])
    if np.abs(move).max() > .002 * height:      # only standing elsewhere is no wrong outline
        again = measure(points + move, details)
        if max(r["off_pct"] for r in again) < max(r["off_pct"] for r in rows):
            rows, shift = again, move
    out = {"worst_pct": max(r["off_pct"] for r in rows), "worst_view": max(rows, key=lambda r: r["off_pct"])["view"], **size, "views": rows}
    if shift.any():
        out["moved_first"] = np.round(shift, 5).tolist()
    return out


def listed(model, wanted):
    """Missing, extra and empty parts by name. Two parts in one mesh leave one name without a mesh of its own."""
    have = set(model.parts)
    return {"missing": sorted(set(wanted) - have), "extra": sorted(have - set(wanted)), "found": len(set(wanted) & have), "wanted": len(wanted)}


def paired(made, true):
    """{true name: made name}. Alike parts that differ only in their number are taken by their place: which screw is the first is nobody's fault."""
    rows, out = {}, {n: n for n in true if n in made}
    for name, (points, _) in true.items():
        stem = re.fullmatch(r"(.+?)_?\d+", name)
        if stem and name in made:
            size = np.ptp(points, axis=0)
            rows.setdefault((stem[1], *np.round(size / size.max(), 2)), []).append(name)
    for names in rows.values():
        a, b = (np.array([(p[n][0].min(0) + p[n][0].max(0)) / 2 for n in names]) for p in (true, made))
        first, second = linear_sum_assignment(np.linalg.norm(a[:, None] - b, axis=2))
        out.update({names[i]: names[j] for i, j in zip(first, second)})
    return out


def against(model, truth, height, step=.004):
    """Each part against the true one: is it there, is its size right, how far lie the surfaces apart."""
    rows = {}
    skins = {n: moves.sample(*p, step * height) for n, p in truth.parts.items()}
    names = {b: a for a, b in paired(model.parts, truth.parts).items()}
    made = {names.get(n, n): moves.sample(*p, step * height) for n, p in model.parts.items()}
    trees = {n: cKDTree(s) for n, s in made.items()}
    for name, skin in skins.items():
        if name not in made:
            holder = [n for n, t in trees.items() if n not in skins or np.mean(t.query(skins[n])[0] < .02 * height) > .5]
            share = {n: float(np.mean(trees[n].query(skin)[0] < .01 * height)) for n in holder}
            inside = max(share, key=share.get) if share and max(share.values()) > .6 else None
            rows[name] = {"there": False, **({"merged_into": inside} if inside else {})}
            continue
        there, back = trees[name].query(skin)[0], cKDTree(skin).query(made[name])[0]
        a, b = np.ptp(skin, axis=0), np.ptp(made[name], axis=0)
        off = 100 * float((b - a)[np.abs(b - a).argmax()]) / float(a.max())
        rows[name] = {"there": bool(np.mean(there < .02 * height) > .5), "covered": round(float(np.mean(there < .02 * height)), 2), "size_off_pct": round(off, 1),
                      "mean_pct": round(100 * float(there.mean() + back.mean()) / 2 / height, 3)}
    whole, all_made = np.concatenate(list(skins.values())), np.concatenate(list(made.values()))
    a, b = cKDTree(all_made).query(whole)[0], cKDTree(whole).query(all_made)[0]
    return {"parts": rows, "surface_mean_pct": round(100 * float(a.mean() + b.mean()) / 2 / height, 3), "surface_p95_pct": round(100 * float(max(np.percentile(a, 95), np.percentile(b, 95))) / height, 3)}


def compare(path, views, folder, parts=None, motion=None, truth=None, details=True, poses=LIMITS["poses"]):
    """`parts`: {"parts": [names], "joints", "drives", "ranges"}; see moves.check for the last three."""
    want = parts or {}
    model = Model(path, want.get("parts", ()))
    if not model.parts:
        raise ValueError(f"{path} holds no mesh")
    height = object_height(model, views)
    out = {"outline": outlines(model, views, folder, details)}
    if want.get("parts"):
        out["parts"] = listed(model, want["parts"])
    rows = model.poses(poses, motion)
    bent = {n: max(r[n][1] for r in rows) for n in model.parts} if rows else {}
    out["movement"] = moves.check(model.parts, [{n: m for n, (m, _) in r.items()} for r in rows], height, LIMITS["percent"],
                                  want.get("joints", ()), want.get("drives", ()), want.get("ranges", ()))
    out["movement"]["between_poses"] = "not checked"
    out["movement"]["bent"] = sorted(n for n, v in bent.items() if v > LIMITS["percent"]["clash"] / 100 * height)
    if truth is not None:
        out["truth"] = against(model, truth, height)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("views")
    parser.add_argument("--parts")
    parser.add_argument("--motion")
    args = parser.parse_args(argv)
    load = lambda p: json.loads(Path(p).read_text()) if p else None
    try:
        out = compare(args.model, load(args.views), Path(args.views).parent, load(args.parts), load(args.motion))
    except (ValueError, OSError, KeyError) as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    print(json.dumps({"ok": True, **out}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())

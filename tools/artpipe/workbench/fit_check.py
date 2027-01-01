"""Compare the borders of a model with those of its pictures: the outline, and inside it where one part or bend stands before another.

    python fit_check.py MODEL.glb VIEWS.json [--out FOLDER] [--most 1.5] [--least 0.4] [--cameras NEW.json]

A total outline of 95 % can hide a lid whose rim lies 6 mm too high: the photograph's shadow of the rim then lands on the body as a
dark crescent. This block walks along every border the model shows in a picture and looks across it for the picture's own edge.
The answer names the places that do not fit: the two parts, how many mm the picture's edge lies off and to which side, over which
length, and where on the model. `--most` and `--least` are percent of the object's longest side: above the first the shape is wrong
and has to be mended (exit 1), below the second it fits, between them `frompicture.py` takes no colour in the strip. FOLDER gets one
picture per view with the model's borders on it: green fits, yellow is a strip without colour, red is wrong, grey shows no edge.
`--cameras` first moves each camera until the borders fit as well as this shape allows and writes the views with the better ones:
when all places lean one way the camera is wrong and not the sizes. The answer tells how far each camera went.
"""
import argparse
import json
import os
from pathlib import Path
import sys

for limit in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(limit, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from paths import entry_name
from workbench.output_paths import empty_folder, unused
from capabilities.retexture import raster
from depth_map import eight_bit
from workbench.sight import Sight, cover_of

MOST, LEAST = 1.5, .4                       # percent of the longest side
KINDS = ("outline", "between parts", "before itself")
NEAR = 9.                                   # pixels along a border that speak together
SIDES = (("right", "left"), ("behind", "front"), ("up", "down"))


def drawn(cam, tri, owner, size):
    """What the camera sees at the picture's size: the part of each pixel (-1 nothing), how far it is in mm, and its triangle."""
    px, deep = cam.project(tri.reshape(-1, 3))
    face, *_, near = raster.fill(px.reshape(-1, 3, 2), size, deep.reshape(-1, 3))
    own = np.where(face >= 0, owner[np.maximum(face, 0)], -1)
    far = np.where(face >= 0, near, np.inf)
    if cam.distance:                        # `near` is -distance / (distance to the eye's plane)
        far = np.where(face >= 0, cam.distance * (-1 / np.where(face >= 0, near, -1.)), np.inf)
    return own, far, face


def borders(own, far, scale):
    """Places between two pixels where something nearer ends: middle (x, y), kind, the nearer part, the farther one (-1 the ground),
    and the way across, from the nearer to the farther side."""
    rows = []
    for axis in (0, 1):
        a = tuple(slice(None, -1) if k == axis else slice(None) for k in (0, 1))
        b = tuple(slice(1, None) if k == axis else slice(None) for k in (0, 1))
        both = (own[a] >= 0) & (own[b] >= 0)
        with np.errstate(invalid="ignore"):
            step = np.where(both, far[b] - far[a], 0.)
        # A bend that stands before itself: the step is much more than the slope on either side of it.
        flat = np.abs(np.diff(np.where(own >= 0, far, np.nan), axis=axis))
        slope = np.stack([np.roll(flat, k, axis) for k in (-2, 2)])
        slope = np.where(np.isfinite(slope), slope, 0).max(0)
        jump = both & (own[a] == own[b]) & (np.abs(step) > np.maximum(3 / scale + 2.5 * slope, 4 / scale))
        for kind, hit in enumerate(((own[a] >= 0) != (own[b] >= 0), both & (own[a] != own[b]), jump)):
            y, x = np.nonzero(hit)
            forth = np.where(own[a][y, x] < 0, False, np.where(own[b][y, x] < 0, True, far[a][y, x] <= far[b][y, x]))
            one, two = own[a][y, x], own[b][y, x]
            way = np.zeros((len(y), 2))
            way[:, 1 - axis] = np.where(forth, 1., -1.)
            at = np.column_stack((x + .5 + .5 * (axis == 1), y + .5 + .5 * (axis == 0)))
            rows.append(np.column_stack((at, np.full(len(y), kind), np.where(forth, one, two), np.where(forth, two, one), way)))
    rows = np.concatenate(rows)
    return rows[:, :2], rows[:, 2].astype(int), rows[:, 3].astype(int), rows[:, 4].astype(int), rows[:, 5:]


def across(at, group, way):
    """The way straight across each border, from its neighbours on the same border, and those neighbours."""
    place = np.column_stack((at, 1e4 * group))
    tree = cKDTree(place)
    near = tree.query(place, k=min(24, len(at)), distance_upper_bound=NEAR)
    held = np.isfinite(near[0])
    index = np.where(held, near[1], 0)
    q = (at[index] - at[:, None]) * held[..., None]
    q -= q.sum(1, keepdims=True) / held.sum(1)[:, None, None]
    q *= held[..., None]
    m = np.einsum("nki,nkj->nij", q, q)
    _, axes = np.linalg.eigh(m)
    out = axes[:, :, 0]                     # least spread: across
    toward = (way[index] * held[..., None]).sum(1)
    out = out * np.where((out * toward).sum(1) < 0, -1, 1)[:, None]
    return out, index, held


def matched(picture, cover, at, kind, group, way, reach):
    """How far across each border the picture's own edge lies, in pixels (not a number where it shows none)."""
    out, index, held = across(at, group, way)
    s = np.arange(-reach - 1, reach + 1.01, .5)
    x, y = (at[:, k, None] + out[:, k, None] * s - .5 for k in (0, 1))
    soft = np.stack([ndimage.gaussian_filter(picture[..., c], 1.) for c in range(3)], -1)
    lines = np.stack([ndimage.map_coordinates(soft[..., c], [y, x], order=1, mode="nearest") for c in range(3)], -1)
    rise = np.gradient(lines, .5, axis=1)
    # What runs along the border adds up, texture and scratches do not.
    rise = np.stack([(rise[index, k] * held[..., None]).sum(1) for k in range(len(s))], 1) / held.sum(1)[:, None, None]
    edge = np.linalg.norm(rise, axis=2)[:, 2:-2]
    s = s[2:-2]
    solid = ndimage.map_coordinates(cover, [y[:, 2:-2], x[:, 2:-2]], order=1, mode="constant")
    usual = np.median(edge, 1)
    # An edge that another border of the model explains is not this one's.
    tree, taken = cKDTree(at), np.zeros(edge.shape, bool)
    for k, step in enumerate(s):
        if abs(step) > 1.5:
            far, there = tree.query(at + out * step, k=4, distance_upper_bound=2.)
            some = np.isfinite(far)
            other = np.where(some, there, 0)
            along = np.abs((out[other] * out[:, None]).sum(2)) > .7
            taken[:, k] = (some & along & ((group[other] != group[:, None]) | (np.linalg.norm(at[other] - at[:, None], axis=2) > .5 * abs(step)) & (np.abs(((at[other] - at[:, None]) * out[:, None]).sum(2)) > 1.5))).any(1)
    calm = np.where(taken, 0, edge) * np.exp(-.5 * (s / (.8 * reach)) ** 2)
    best = calm.argmax(1)
    here = np.where(np.abs(s) <= 1, edge, 0).max(1)
    top = edge[np.arange(len(at)), best]
    shown = (np.maximum(top, here) > .012) & (np.maximum(top, here) > 3 * usual)
    offset = np.where(shown, np.where(here > .5 * top, 0., s[best]), np.nan)
    # On the outline the picture's own outline decides: the place nearest to the model's where the object ends.
    ends = (solid[:, :-1] >= .5) & (solid[:, 1:] < .5)
    middle = (s[:-1] + s[1:]) / 2
    gap = np.where(ends, np.abs(middle), np.inf)
    near = gap.argmin(1)
    out_there = np.where(ends.any(1), middle[near], np.where(solid[:, len(s) // 2] < .5, -reach, reach))
    offset = np.where(kind == 0, out_there, offset)
    return offset, out


def named(vector):
    """The main ways of a step on the object, in words."""
    order = np.argsort(-np.abs(vector))
    return " and ".join(SIDES[k][0 if vector[k] > 0 else 1] for k in order if abs(vector[k]) > .45 * np.abs(vector).max())


def compared(cam, own, far, face, rgb, cover, tri, names, *, most=MOST, least=LEAST, longest=None):
    """(places that do not fit, worst first, the strip without colour as a mask, rows for the picture)."""
    longest = longest or np.ptp(tri.reshape(-1, 3), axis=0).max()
    at, kind, front, back, way = borders(own, far, cam.scale)
    group = np.unique(np.column_stack((kind, front, back)), axis=0, return_inverse=True)[1].reshape(-1)
    much, little = most / 100 * longest * cam.scale, max(least / 100 * longest * cam.scale, 1.2)
    reach = int(np.ceil(2.5 * much))
    offset, out = matched(rgb, cover, at, kind, group, way, reach)
    place = np.column_stack((at, 1e4 * group))
    near = cKDTree(place).query(place, k=min(24, len(at)), distance_upper_bound=NEAR)
    held = np.isfinite(near[0]) & np.isfinite(offset[np.where(np.isfinite(near[0]), near[1], 0)])
    around = np.where(held, offset[np.where(held, near[1], 0)], np.nan)
    enough = held.sum(1) > .5 * np.isfinite(near[0]).sum(1)
    with np.errstate(all="ignore"):
        offset = np.where(enough & np.isfinite(offset), np.nanmedian(np.where(enough[:, None], around, 0.), 1), np.nan)
    far_off = np.abs(offset) > little
    strip, h, w = np.zeros(own.shape, bool), *own.shape
    held = far_off & ((kind == 0) | (np.abs(offset) <= much))       # what lies far off inside the outline may be texture
    count = np.bincount(group)
    fits = np.bincount(group, np.abs(offset) <= little) / count
    found = []
    for g in np.unique(group):
        for sign in (-1, 1):
            use = np.flatnonzero((group == g) & far_off & (np.sign(offset) == sign))
            if len(use) < 6:
                continue
            piece = _together(at[use], NEAR)
            for k in range(piece.max() + 1):
                mine = use[piece == k]
                long = np.ptp(at[mine], axis=0).max() / cam.scale
                if long < .02 * longest:
                    continue
                gap = np.percentile(np.abs(offset[mine]), 80) / cam.scale
                x, y = np.clip(np.floor(at[mine] - out[mine]).astype(int), 0, (w - 1, h - 1)).T
                there = tri[np.maximum(face[y, x], 0)].mean(1)
                step = (out[mine] * offset[mine, None]).mean(0) / cam.scale
                space = cam.right * step[0] - cam.up * step[1]
                a, b = (names[k] if k >= 0 else None for k in (front[mine[0]], back[mine[0]]))
                # Inside the outline one stray piece of a border that fits elsewhere is texture, and a true edge lies evenly off.
                sure = long > (.03, .04, .06)[kind[mine[0]]] * longest and (kind[mine[0]] == 0 or fits[g] < .5 and np.ptp(np.percentile(offset[mine], (15, 85))) < max(.5 * gap * cam.scale, little))
                bad = bool(gap > most / 100 * longest and sure)
                held[mine] |= bad
                what = f"the outline of {a}" if b is None else (f"the bend of {a} before itself" if a == b else f"the edge of {a} before {b}")
                found.append({"wrong": bad, "part": a, **({"before": b} if b else {}), "off_mm": round(float(gap), 1), "over_mm": round(float(long), 1),
                              "at_mm": there.mean(0).round(1).tolist(), "pixel": at[mine].mean(0).round().astype(int).tolist(),
                              "say": f"{what} lies {'at least ' if gap * cam.scale > .95 * reach else ''}{gap:.1f} mm further {named(space)} in the picture"})
    for i in np.flatnonzero(held):
        s = np.arange(min(0, offset[i]) - 2, max(0, offset[i]) + 2.01, .5)
        x, y = (np.clip(np.floor(at[i, k] + out[i, k] * s).astype(int), 0, size - 1) for k, size in ((0, w), (1, h)))
        strip[y, x] = True
    strip = ndimage.binary_closing(strip, iterations=1)
    found.sort(key=lambda r: (-r["wrong"], -r["off_mm"] * r["over_mm"]))
    told = {"borders": len(at), "fit": round(float((np.abs(offset) <= little).mean()), 3), "off": round(float(far_off.mean()), 3), "no_edge": round(float(np.isnan(offset).mean()), 3)}
    return found, strip, {"at": at, "offset": offset, "little": little, "much": much, **told}


def settled(cam, tri, owner, rgb, cover_for, turns=8):
    """The camera from which the model's borders lie nearest to the picture's. The shape stays, so it cannot hide a wrong size: what
    a camera cannot mend is left over."""
    start = np.array([cam.yaw, cam.pitch, cam.roll, np.log(cam.scale), *cam.pixel, *([np.log(cam.distance)] if cam.distance else [])])
    ease = np.array([6, 6, 3, .15, 40, 40, .2])[:len(start)]
    made = lambda v: Sight(v[0], v[1], v[2], np.exp(v[3]), cam.at, v[4:6], np.exp(v[6]) if cam.distance else None, cam.size)
    size, v, best = (rgb.shape[1], rgb.shape[0]), start.copy(), (-1., start)
    much = MOST / 100 * np.ptp(tri.reshape(-1, 3), axis=0).max() * cam.scale
    for turn in range(turns + 1):
        now = made(v)
        own, far, face = drawn(now, tri, owner, size)
        at, kind, front, back, way = borders(own, far, now.scale)
        group = np.unique(np.column_stack((kind, front, back)), axis=0, return_inverse=True)[1].reshape(-1)
        offset, out = matched(rgb, cover_for(own), at, kind, group, way, int(np.ceil(2.5 * much)))
        fits = float((np.abs(offset) < 1.3).mean())
        best = max(best, (fits, v), key=lambda b: b[0])
        if turn == turns:
            break
        x, y = np.clip(np.floor(at - .7 * out).astype(int), 0, np.array(size) - 1).T
        use = np.flatnonzero(np.isfinite(offset) & (face[y, x] >= 0) & (np.abs(offset) < 2.4 * much))
        # The place on the model behind each border, held while the camera moves.
        deep = now.rays(at[use] - .7 * out[use])
        corner = tri[face[y[use], x[use]]]
        normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        slope = (normal * deep[1]).sum(1)
        ok = np.abs(slope) > 1e-6 * np.linalg.norm(normal, axis=1)
        use, normal, corner, slope = use[ok], normal[ok], corner[ok], slope[ok]
        point = deep[0][ok] + deep[1][ok] * (((corner[:, 0] - deep[0][ok]) * normal).sum(1) / slope)[:, None]
        point = np.clip(point, corner.min(1), corner.max(1))
        seen = lambda v: (made(v).project(point)[0] * out[use]).sum(1)
        here = seen(v)
        lean = np.stack([(seen(v + 1e-4 * e * np.eye(len(v))[k]) - here) / 1e-4 for k, e in enumerate(ease)], 1)       # in units of its ease
        weight = np.where(kind[use] == 0, 1., .4) / np.sqrt(1 + (offset[use] / (6 if turn < 3 else 2.5)) ** 2)
        rows = np.concatenate([lean * weight[:, None], 3 * np.eye(len(v))])
        v = v + ease * np.linalg.lstsq(rows, np.concatenate([offset[use] * weight, -3 * (v - start) / ease]), rcond=None)[0]
    return made(best[1]), best[1] - start


def refusal(places, most=4):
    """What to say when the shape is wrong, from {picture: places}: which parts, by how much, where to."""
    bad = sorted(((name, f) for name, rows in places.items() for f in rows if f["wrong"]), key=lambda r: -r[1]["off_mm"] * r[1]["over_mm"])
    if not bad:
        return None
    said = "; ".join(f"{name}: {f['say']}, over {f['over_mm']:.0f} mm at {f['at_mm']}" for name, f in bad[:most])
    more = f"; and {len(bad) - most} more" if len(bad) > most else ""
    return f"the shape does not fit the picture. {said}{more}. Mend these sizes, or the camera if all of them lean one way; `fit_check.py` draws them"


def _together(points, gap):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pairs = cKDTree(points).query_pairs(gap, output_type="ndarray")
    n = len(points)
    return connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (n, n)), directed=False)[1]


def picture(rgb, rows, path, times=2):
    """The model's borders over the photograph, coloured by how they fit."""
    image = np.asarray(Image.fromarray(np.rint(255 * np.clip(rgb, 0, 1)).astype("u1")).resize((rgb.shape[1] * times, rgb.shape[0] * times))).copy()
    x, y = np.clip((rows["at"] * times).astype(int), 0, np.array(image.shape[1::-1]) - 1).T
    off = np.abs(rows["offset"])
    colour = np.where(np.isnan(off)[:, None], (150, 150, 150), np.where((off > rows["much"])[:, None], (230, 30, 30), np.where((off > rows["little"])[:, None], (240, 190, 0), (30, 180, 60))))
    image[y, x] = colour
    Image.fromarray(image).save(path)


def check(model, views, *, out=None, most=MOST, least=LEAST, cameras=None):
    from workbench.sides import Scene
    scene, views = Scene(model), Path(views)
    tri, rows = scene.points[scene.faces].astype(float), []
    if cameras:
        unused(cameras)
    if out:
        empty_folder(out)
    doc = json.loads(views.read_text())
    for entry in doc["views"]:
        if entry.get("reference", True) is False:
            continue
        name = entry.get("name", Path(entry["image"]).stem)
        if out:
            entry_name(name, "view")
        with Image.open(views.parent / entry["image"]) as image:
            rgba = np.asarray(eight_bit(image).convert("RGBA"))
        size = (rgba.shape[1], rgba.shape[0])
        cam = Sight.read(entry, size)
        wide = .02 * max(size)
        covered = lambda own: cover_of(rgba, ndimage.distance_transform_edt(own < 0) > wide, ndimage.distance_transform_edt(own >= 0) / wide)[0]
        moved = None
        if cameras:
            cam, gone = settled(cam, tri, scene.owner, rgba[..., :3] / 255., covered)
            moved = {"yaw": round(gone[0], 2), "pitch": round(gone[1], 2), "roll": round(gone[2], 2), "scale": round(float(np.exp(gone[3])), 4), "pixel": gone[4:6].round(1).tolist()}
            entry.update(cam.told())
            for key in ("centre", "crop", "resize"):
                entry.pop(key, None)
            entry["image"] = os.path.relpath((views.parent / entry["image"]).resolve(), Path(cameras).resolve().parent)
        own, far, face = drawn(cam, tri, scene.owner, size)
        cover = covered(own)
        found, _, told = compared(cam, own, far, face, rgba[..., :3] / 255., cover, tri, scene.names, most=most, least=least)
        if out:
            picture(rgba[..., :3] / 255., told, Path(out) / f"{name}.png")
        rows.append({"view": name, **({"camera_moved": moved} if moved else {}), "status": "fail" if any(f["wrong"] for f in found) else "pass", **{k: told[k] for k in ("fit", "off", "no_edge")}, "places": found})
    if cameras:
        Path(cameras).write_text(json.dumps(doc, indent=1))
    return {"status": "fail" if any(r["status"] == "fail" for r in rows) else "pass", "views": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("views")
    parser.add_argument("--out")
    parser.add_argument("--most", type=float, default=MOST)
    parser.add_argument("--least", type=float, default=LEAST)
    parser.add_argument("--cameras")
    args = parser.parse_args(argv)
    try:
        result = check(args.model, args.views, out=args.out, most=args.most, least=args.least, cameras=args.cameras)
    except (OSError, ValueError, KeyError) as error:
        result = {"status": "not checked", "why": str(error)}
    print(json.dumps(result))
    return {"pass": 0, "fail": 1, "not checked": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())

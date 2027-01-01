"""Do the pictures of one object from several directions show one object? Asked before any 3D work, by measuring only.

    python agree.py VIEWS.json

Answers `agree`, `small shift`, `contradiction`, or `not checked` with a requested axial view.
Four things are measured, and no picture leads: two flat pictures share one axis, along it both outlines must reach
equally far. The body that all outlines leave must fill each of them. Where two neighbours see the same surface, its
colours must fit the picture as it is and not its mirror image. Small things that repeat, such as screws, must be as
many in the next picture wherever their place is in sight.
"""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from workbench.match import LIMITS, reference_views
from workbench.moves import THREADS
from workbench.outline_check import opposed_references
from workbench.sight import Sight

CELLS = 176         # along the longest side of the common body


class Picture:
    def __init__(self, view, folder, height):
        from PIL import Image
        with Image.open(Path(folder) / view["image"]) as im:
            if im.mode != "RGBA":
                raise ValueError(f"{view['image']} needs a transparent background")
            pixels = np.asarray(im)
            size = im.size
        self.name = view["name"]
        self.cam = Sight.read(view, size)
        if self.cam.distance is not None:
            raise ValueError(f"{self.name}: agree needs orthographic cameras; exclude this view or supply an orthographic reference")
        self.scale = self.cam.scale * 1000   # pixels per metre
        self.zero = self.cam.project(np.zeros(3))[0]
        if not np.isfinite(self.scale) or self.scale <= 0 or not np.isfinite(self.zero).all():
            raise ValueError(f"{self.name}: invalid camera calibration")
        self.unit = height * self.scale / 100    # pixels per percent of the height
        self.raw_mask = self.mask = pixels[..., 3] > 127
        label, n = ndimage.label(self.mask, np.ones((3, 3)))
        if not n:
            raise ValueError(f"{view['image']} is empty")
        self.mask = np.isin(label, 1 + np.flatnonzero(np.bincount(label.ravel())[1:] > .3 * self.unit ** 2))
        if self.mask[[0, -1]].any() or self.mask[:, [0, -1]].any():
            raise ValueError(f"{view['image']}: the object is cut off by the edge of the picture")
        rgb = pixels[..., :3].copy()
        rgb[~self.mask] = np.median(rgb[self.mask], axis=0)
        self.lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        ys, xs = np.nonzero(self.mask & ~ndimage.binary_erosion(self.mask))
        self.rim = self.metres(np.column_stack((xs + .5, ys + .5)))
        self.far = ndimage.distance_transform_edt(~self.mask) / self.scale
        self.shift = np.zeros(2)

    def metres(self, xy):
        return (xy - self.zero) * [1 / self.scale, -1 / self.scale]

    def pixels(self, points):
        """Where points of the object lie in this picture, after its shift, and their depth."""
        x = self.zero[0] + ((points @ self.cam.right) - self.shift[0]) * self.scale
        y = self.zero[1] - ((points @ self.cam.up) - self.shift[1]) * self.scale
        return x, y, -(points @ self.cam.back)

    def look(self, array, x, y, fill):
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        width, height = self.cam.size
        ok = (ix >= 0) & (iy >= 0) & (ix < width) & (iy < height)
        out = np.full((len(x), *array.shape[2:]), fill, array.dtype)
        out[ok] = array[iy[ok], ix[ok]]
        return out


def reaches(pics):
    """[(a, b, end, axis in a, axis in b, difference in metres)] along the one axis two flat pictures share."""
    rows = []
    for a, b in combinations(range(len(pics)), 2):
        axis = np.cross(pics[a].cam.back, pics[b].cam.back)
        size = np.linalg.norm(axis)
        if size < 1e-8:         # Parallel or opposite cameras share their entire picture plane.
            axes = [pics[a].cam.right, pics[a].cam.up, (pics[a].cam.right + pics[a].cam.up) / 2 ** .5, (pics[a].cam.right - pics[a].cam.up) / 2 ** .5]
        else:
            axes = [axis / size]
        for w in axes:
            ways = [np.array([w @ p.cam.right, w @ p.cam.up]) for p in (pics[a], pics[b])]
            ends = [(p.rim @ way) for p, way in zip((pics[a], pics[b]), ways)]
            for end in (np.min, np.max):
                rows.append((a, b, ways[0], ways[1], float(end(ends[0]) - end(ends[1]))))
    return rows


def shifts(pics, rows):
    """The move of each picture that lets the reaches fit best. Most pictures are taken to be right: few large moves, not many small ones."""
    n = len(pics)
    left, right = np.zeros((len(rows), 2 * n)), np.array([-r[4] for r in rows])
    for i, (a, b, wa, wb, _) in enumerate(rows):
        left[i, 2 * a:2 * a + 2], left[i, 2 * b:2 * b + 2] = wa, -wb
    weight, small = np.ones(len(rows)), 1e-4
    keep, move = np.ones(2 * n), np.zeros(2 * n)
    for _ in range(40):
        full = np.vstack((left * weight[:, None], 1e-3 * np.diag(keep)))
        move = np.linalg.lstsq(full, np.concatenate((right * weight, np.zeros(2 * n))), rcond=None)[0]
        weight = 1 / np.sqrt(np.maximum(np.abs(left @ move - right), small))
        keep = 1 / np.sqrt(np.maximum(np.abs(move), small))
    return move.reshape(n, 2), np.abs(left @ move - right)


def body(pics, skip=None):
    """Centres of all cells no outline shuts out, and the cell size."""
    use = [p for i, p in enumerate(pics) if i != skip]
    low, high = np.full(3, -np.inf), np.full(3, np.inf)
    for p in use:
        for i in range(3):
            way = np.array([p.cam.right[i], p.cam.up[i]])
            if np.linalg.norm(way) > .999:          # the axis lies in the picture
                ends = (p.rim + p.shift) @ way
                low[i], high[i] = max(low[i], ends.min()), min(high[i], ends.max())
    missing = np.flatnonzero(~np.isfinite(low))
    if len(missing) == 1:
        # An axial reference bounds two coordinates. Oblique picture-plane
        # slabs can then bound the third while retaining the registered origin.
        axis = missing[0]
        known = np.arange(3) != axis
        for p in use:
            rim = p.rim + p.shift
            for j, direction in enumerate((p.cam.right, p.cam.up)):
                along = direction[axis]
                if abs(along) < 1e-8:
                    continue
                a, b = direction[known] * low[known], direction[known] * high[known]
                ends = [(rim[:, j].min() - np.maximum(a, b).sum()) / along,
                        (rim[:, j].max() - np.minimum(a, b).sum()) / along]
                low[axis], high[axis] = max(low[axis], min(ends)), min(high[axis], max(ends))
    whole = max(np.ptp(p.rim, axis=0).max() for p in use)
    low, high = np.where(np.isfinite(low), low, -whole), np.where(np.isfinite(high), high, whole)
    if (high <= low).any():
        return np.zeros((0, 3)), whole / CELLS
    cell = (high - low).max() / CELLS
    axes = [np.arange(a - cell, b + 1.5 * cell, cell) for a, b in zip(low, high)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    for p in use:
        x, y, _ = p.pixels(points)
        points = points[p.look(p.far, x, y, np.inf) <= .87 * cell]
    return points, cell


def unfilled(pic, points, cell):
    """How far the part of an outline that no common body can fill lies from it, in metres, and where."""
    if not len(points):
        return float("inf"), None
    x, y, _ = pic.pixels(points)
    ys, xs = np.nonzero(pic.mask)
    far = cKDTree(np.column_stack((x, y))).query(np.column_stack((xs + .5, ys + .5)), workers=THREADS)[0] / pic.scale - .87 * cell
    i = far.argmax()
    return max(0., float(far[i])), (int(xs[i]), int(ys[i]))


def front(pic, points, cell):
    """For each pixel block the nearest cell of the body: (points in sight of this picture)."""
    x, y, z = pic.pixels(points)
    step = 1.2 * cell * pic.scale
    key = (np.floor(x / step).astype(np.int64) << 32) + np.floor(y / step).astype(np.int64)
    order = np.lexsort((z, key))
    first = np.ones(len(order), bool)
    first[1:] = key[order][1:] != key[order][:-1]
    return order[first]


def mirrored(pics, points, cell):
    """Pictures whose colours fit their neighbours better when turned left for right."""
    seen, votes = [set(front(p, points, cell).tolist()) for p in pics], {}
    for a, b in combinations(range(len(pics)), 2):
        if not .2 < pics[a].cam.back @ pics[b].cam.back < .95:
            continue
        both = np.array(sorted(seen[a] & seen[b]), int)
        if len(both) < 60:
            continue
        spots = points[both]
        for one, other in ((a, b), (b, a)):         # `one` is the picture that may be turned
            p, q = pics[one], pics[other]
            x, y, _ = p.pixels(spots)
            u, v, _ = q.pixels(spots)
            soft_p, soft_q = (cv2.GaussianBlur(k.lab, (0, 0), max(.6 * k.unit, 1)) for k in (p, q))
            middle = (p.rim[:, 0].min() + p.rim[:, 0].max()) / 2
            flip = 2 * (p.zero[0] + middle * p.scale) - x
            here, there, mate = p.look(soft_p, x, y, 0), p.look(soft_p, flip, y, 0), q.look(soft_q, u, v, 0)
            ok = p.look(p.mask, x, y, False) & p.look(p.mask, flip, y, False)
            weigh = np.array([.35, 1, 1])           # light changes from side to side, the kind of colour hardly
            tells = ok & (np.linalg.norm((here - there) * weigh, axis=1) > 8)
            if tells.sum() < 25:
                continue
            as_is, turned = (np.linalg.norm((k - mate)[tells] * weigh, axis=1) for k in (here, there))
            votes.setdefault(one, []).append((int(tells.sum()), float(np.mean(turned < as_is)), pics[other].name))
    out = []
    for i, rows in votes.items():
        total = sum(n for n, _, _ in rows)
        share = sum(n * s for n, s, _ in rows) / total
        out.append({"view": pics[i].name, "better_mirrored": round(share, 2), "places": total, "against": [name for _, _, name in rows]})
    return out


def bump(light, sigma):
    """Laplace of the Gauss-softened picture: scipy's gaussian_laplace, many times as fast."""
    x = np.arange(-int(4 * sigma + .5), int(4 * sigma + .5) + 1, dtype=float)
    soft = np.exp(-.5 * (x / sigma) ** 2)
    soft /= soft.sum()
    bent = (x ** 2 / sigma ** 4 - 1 / sigma ** 2) * soft
    return cv2.sepFilter2D(light, cv2.CV_32F, bent, soft, borderType=cv2.BORDER_REFLECT) + cv2.sepFilter2D(light, cv2.CV_32F, soft, bent, borderType=cv2.BORDER_REFLECT)


def spots(pic):
    """Small round things that stand out: (x, y, radius, sign, strength, patch, colour)."""
    light = cv2.GaussianBlur(pic.lab[..., 0], (0, 0), .8)
    soft = cv2.GaussianBlur(pic.lab, (0, 0), .3 * pic.unit)
    radii = pic.unit * np.array([.8, 1.05, 1.4, 1.85, 2.4, 3.2])
    stack = np.array([-(r / 2 ** .5) ** 2 * bump(light, r / 2 ** .5) for r in radii])
    inner = ndimage.distance_transform_edt(pic.mask)
    out = []
    for sign in (1, -1):
        field = np.where(inner >= 1.15 * radii[:, None, None], sign * stack, 0).astype("f4")     # whole on the object, else the outline makes it
        wide = np.array([cv2.dilate(f, np.ones((7, 7), "u1")) for f in field])
        wide = np.maximum(wide, np.maximum(np.pad(wide[1:], ((0, 1), (0, 0), (0, 0))), np.pad(wide[:-1], ((1, 0), (0, 0), (0, 0)))))
        top = (field == wide) & (field > 5)
        for s, y, x in np.argwhere(top):
            r = radii[s]
            k = int(round(1.7 * r))
            patch = light[y - k:y + k + 1, x - k:x + k + 1]
            if patch.shape != (2 * k + 1, 2 * k + 1):
                continue
            patch = cv2.resize(patch, (15, 15), interpolation=cv2.INTER_AREA)
            out.append((x + .5, y + .5, r, sign, float(field[s, y, x]), (patch - patch.mean()) / max(patch.std(), 1e-6), soft[y, x]))
    out.sort(key=lambda t: -t[4])
    kept = []
    for t in out:
        if all((t[0] - k[0]) ** 2 + (t[1] - k[1]) ** 2 > max(t[2], k[2]) ** 2 or t[3] != k[3] for k in kept):
            kept.append(t)
    return kept[:300]


def response(pic, x, y, r, sign):
    """How strongly a thing of this size still shows at a place, on the scale of `spots`."""
    k = int(np.ceil(5 * r))
    cx, cy = int(x), int(y)
    part = np.pad(pic.lab[..., 0], k, mode="edge")[cy:cy + 2 * k + 1, cx:cx + 2 * k + 1]
    field = -sign * (r / 2 ** .5) ** 2 * bump(cv2.GaussianBlur(part, (0, 0), .8), r / 2 ** .5)
    near = max(1, int(min(.7 * r, .8 * pic.unit)))
    return float(field[k - near:k + near + 1, k - near:k + near + 1].max())


def groups(found):
    """Spots that look alike and have one colour, four or more."""
    if len(found) < 4:
        return []
    look, size, sign = np.array([t[5].ravel() for t in found]) / 15, np.array([t[2] for t in found]), np.array([t[3] for t in found])
    like = (look @ look.T > .75) & (np.abs(np.log(size[:, None] / size)) < .3) & (sign[:, None] == sign)
    ink = np.array([t[6] for t in found])
    like &= np.linalg.norm(ink[:, None] - ink, axis=2) < 12
    out, free = [], set(range(len(found)))
    for i in np.argsort(-like.sum(1)):
        rows = [j for j in np.flatnonzero(like[i]) if j in free]
        if i in free and 4 <= len(rows) <= 60:
            out.append(rows)
            free -= set(rows)
    return out


def tone(pic, x, y, low, high):
    k = int(np.ceil(high)) + 1
    cx, cy = int(x), int(y)
    width, height = pic.cam.size
    if not (k <= cx < width - k and k <= cy < height - k):
        return None
    gy, gx = np.mgrid[-k:k + 1, -k:k + 1]
    ring = (np.hypot(gx, gy) >= low) & (np.hypot(gx, gy) <= high)
    inside = ring & pic.mask[cy - k:cy + k + 1, cx - k:cx + k + 1]
    if inside.sum() < .5 * ring.sum():      # too near the outline to tell
        return None
    ring = inside
    return np.median(pic.lab[cy - k:cy + k + 1, cx - k:cx + k + 1][ring], axis=0)


def bare(pic, there, own, other, pick, sign, odds):
    """Which of the things the other picture shows are missing here, with nothing but the ground of their mates in their place."""
    mates = other[0][pick]
    hit, near, total = own[0][pick] & mates, own[1][pick], int(mates.sum())
    if hit.sum() < max(3, .7 * total) or len(set(near[hit])) < hit.sum() or len(set(other[1][pick][mates])) < total:
        return []
    if odds(total, hit.sum()) > .01:        # so many tries find that by luck. Depths next to each other are one try
        return []
    size = np.median(there[near[hit], 2])
    tones = [(tone(pic, *there[k, :2], 0, .5 * size), tone(pic, *there[k, :2], 1.5 * size, 2.1 * size)) for k in near[hit]]
    tones = [t for t in tones if t[0] is not None and t[1] is not None]
    if len(tones) < 3:
        return []
    ink, ground = np.median([t[0] for t in tones], 0), np.median([t[1] for t in tones], 0)
    spread = np.linalg.norm(ink - ground)
    usual = np.median([response(pic, *there[k, :2], size, sign) for k in near[hit]])
    out = []
    for i in np.flatnonzero(mates & ~hit):
        x, y = own[3][pick, i], own[4][pick, i]
        here, around = tone(pic, x, y, 0, .8 * size), tone(pic, x, y, 1.5 * size, 2.1 * size)
        if here is None or around is None or spread < 6 or max(np.linalg.norm(here - ground), np.linalg.norm(around - ground)) > .3 * spread:
            continue
        if response(pic, x, y, size, sign) < .35 * usual:       # else weaker in this light, but there
            out.append(i)
    return out


def counts(pics, height):
    """Things of one kind on one flat face: all in sight in two pictures, and one missing in a third though its place there is in sight."""
    found = [spots(p) for p in pics]
    alike, rows = [groups(f) for f in found], []
    seen = [(np.array([t[:4] for t in f]), cKDTree(np.array([t[:2] for t in f]))) if f else None for f in found]
    faces = [p.cam.back for p in pics]
    deep = np.arange(-1.2, 1.2, .004) * height

    def near_by(i, r):
        return min(1.3 * pics[i].unit, .7 * r)

    def hits(i, at, r, sign):
        """Which places (..., n, 3) show such a thing in picture i, and which one it is."""
        there, tree = seen[i]
        x, y, _ = pics[i].pixels(at.reshape(-1, 3))
        far, near = tree.query(np.column_stack((x, y)))
        good = (far < near_by(i, r)) & (there[near, 3] == sign) & (np.abs(np.log(there[near, 2] / r)) < .6)
        return good.reshape(at.shape[:-1]), near.reshape(at.shape[:-1]), np.where(good, far / pics[i].unit, 0).reshape(at.shape[:-1]), x.reshape(at.shape[:-1]), y.reshape(at.shape[:-1])

    def chance(i, r, sign):
        """How likely a random place in picture i shows such a thing: gear teeth make many, screws few."""
        there, _ = seen[i]
        k = (there[:, 3] == sign) & (np.abs(np.log(there[:, 2] / r)) < .6)
        return min(1., k.sum() * np.pi * near_by(i, r) ** 2 / pics[i].mask.sum())

    kinds = sum(map(len, alike))
    for a, p in enumerate(pics):
        others = [b for b in range(len(pics)) if b != a and seen[b] and -.1 < p.cam.back @ pics[b].cam.back < .95]
        for members in alike[a]:
            flat = p.metres(np.array([found[a][i][:2] for i in members])) + p.shift
            base = flat[:, :1] * p.cam.right + flat[:, 1:] * p.cam.up
            r, sign, n = np.median([found[a][i][2] for i in members]), found[a][members[0]][3], len(members)
            # Every direction somebody drew is a direction a flat face may look in.
            ways = [w for w in faces if w @ p.cam.back > .2]
            facing = np.repeat(np.array([[w @ q.cam.back > .2 for q in pics] for w in ways]), len(deep), 0)
            at = np.concatenate([base[None] + ((deep[:, None] - base @ w) / (p.cam.back @ w))[..., None] * p.cam.back for w in ways])
            got = {b: hits(b, at, r, sign) for b in others}
            luck = {b: chance(b, r, sign) for b in others}
            for b in others:
                for c in others:
                    if b == c:
                        continue
                    # Those the third picture shows in these places. A lookalike on another face may be among the group.
                    here_c = got[c][0]
                    size_c = here_c.sum(1)
                    whole = (size_c >= max(4, .6 * n)) & facing[:, b] & facing[:, c]
                    part = (got[b][0] & here_c).sum(1)
                    if not whole.any() or (part == size_c)[whole & (size_c >= size_c[whole].max() - 1)].any():
                        continue
                    # A place just off its thing looks empty too, so every depth that fits as well has its say.
                    best = np.flatnonzero(whole & (part == part[whole].max()))
                    best = best[np.argsort((got[b][2] + got[c][2])[best].mean(1))]
                    lacks = here_c[best] & ~got[b][0][best]
                    for k in np.sort(np.unique(lacks, axis=0, return_index=True)[1]):
                        for i in bare(pics[b], seen[b][0], got[b], got[c], best[k], sign, lambda total, hit: len(at) / 4 * kinds * len(others) ** 2 * math.comb(n, total) * luck[c] ** total * luck[b] ** hit):
                            row = {"view": pics[b].name, "x": int(got[b][3][best[k], i]), "y": int(got[b][4][best[k], i]), "what": f"{p.name} and {pics[c].name} show {int(size_c[best[k]])} alike, {pics[b].name} lacks this one though its place is in sight"}
                            if all(row["view"] != o["view"] or abs(row["x"] - o["x"]) + abs(row["y"] - o["y"]) > 2 * p.unit for o in rows):
                                rows.append(row)
    return rows


def check(views, folder, limits=LIMITS):
    views = reference_views(views)
    if len(views["views"]) < 3:
        raise ValueError("Give at least three reference pictures")
    height = views["height"]
    pics = [Picture(v, folder, height) for v in views["views"]]
    directions = np.abs([p.cam.back for p in pics])
    if directions.max() < .999:
        # Ask for the axis least like the existing lines of sight.
        axes = [("left", 90, 0), ("front", 0, 0), ("top", 0, 90)]
        name, yaw, pitch = axes[directions.max(axis=0).argmin()]
        return {"verdict": "not checked", "reason": "the registered references are all oblique",
                "requested_view": {"name": name, "yaw": yaw, "pitch": pitch},
                "next": f"Add a registered orthographic {name} view at yaw {yaw}° and pitch {pitch}°, then run agree again."}
    if all(np.linalg.norm(np.cross(pics[0].cam.back, p.cam.back)) < 1e-8 for p in pics[1:]):
        raise ValueError("give another viewing direction across the object; these pictures only constrain one projection plane")
    pct = lambda v: round(100 * float(min(v, height)) / height, 2)
    rows = reaches(pics)
    before = max(abs(r[4]) for r in rows)
    pairs = sorted(({"views": [pics[r[0]].name, pics[r[1]].name], "off_pct": pct(abs(r[4]))} for r in rows if abs(r[4]) > limits["agree_pct"] / 100 * height), key=lambda r: -r["off_pct"])
    points, cell = body(pics)
    holes = [unfilled(p, points, cell) for p in pics]
    before = max(before, max(h for h, _ in holes))
    out = {"verdict": "agree", "off_pct": pct(before)}
    after = before
    if before > limits["agree_pct"] / 100 * height:
        move, left = shifts(pics, rows)
        for p, m in zip(pics, move):
            p.shift = m
        points, cell = body(pics)
        holes = [unfilled(p, points, cell) for p in pics]
        after = max(float(left.max()), max(h for h, _ in holes))
        size = np.linalg.norm(move, axis=1)
        small = max(after, size.max()) <= limits["shift_pct"] / 100 * height
        out.update(verdict="small shift" if small else "contradiction", after_shift_pct=pct(after),
                   shifts=[{"view": p.name, "right_pct": round(100 * m[0] / height, 2), "up_pct": round(100 * m[1] / height, 2)} for p, m in zip(pics, move) if np.linalg.norm(m) > .001 * height])
        if not small:
            for p in pics:
                p.shift = np.zeros(2)
            blame = []
            for i, p in enumerate(pics):        # without which picture do the others fit?
                rest = [r for r in rows if i not in r[:2]]
                blame.append((max(abs(r[4]) for r in rest), i))
            left, i = min(blame)
            if left < .6 * max(abs(r[4]) for r in rows):
                out["suspect"] = {"view": pics[i].name, "others_off_pct": pct(left)}
            else:
                without = []
                for i in range(len(pics)):
                    cells, cell = body(pics, i)
                    without.append((max(unfilled(p, cells, cell)[0] for j, p in enumerate(pics) if j != i), i))
                left, i = min(without)
                if left < .6 * before:
                    out["suspect"] = {"view": pics[i].name, "others_off_pct": pct(left)}
            out["outlines"] = pairs[:6]
    if out["verdict"] != "contradiction":
        turned = [r for r in mirrored(pics, points, cell) if r["better_mirrored"] > .62 and r["places"] >= 40]
        if turned:
            worst = max(turned, key=lambda r: r["better_mirrored"])
            out.update(verdict="contradiction", mirrored=[worst])
        fewer = counts(pics, height)
        if fewer:
            out.update(verdict="contradiction", counts=fewer[:6])
    out["next"] = {"agree": "Start.", "small shift": "Start, and move each picture by its shift before you measure in it.",
                   "contradiction": "Do not start. Draw the named picture again over a grey picture of the others' shape, or ask which one is right."}[out["verdict"]]
    references = [(pic.name, pic.cam, pic.raw_mask) for pic in pics]
    limit = limits.get("outline_pct", LIMITS["outline_pct"])
    conflicts = [{"views": row["views"], "disagreement_pct": row["reference_error_pct"],
                  "minimum_worst_outline_pct": row["minimum_worst_error_pct"]}
                 for row in opposed_references(references) if row["minimum_worst_error_pct"] > limit]
    if conflicts:
        out["registered_outline_conflicts"] = conflicts
        if out["verdict"] == "agree":
            out.update(verdict="contradiction",
                       next="Verify the registered camera centres and masks before fitting an outline.")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("views")
    args = parser.parse_args(argv)
    try:
        out = check(json.loads(Path(args.views).read_text()), Path(args.views).parent)
    except (ValueError, OSError, KeyError) as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    print(json.dumps({"ok": True, **out}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())

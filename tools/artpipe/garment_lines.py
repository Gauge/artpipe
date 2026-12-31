"""Ink lines of a garment's drawings, carried over to the cloth as lines and not as pixels.

Each drawing is traced: a line has a course and a width. Several angles draw the same line at slightly different places, so
each line comes from one angle only. A line that one angle draws and another, which sees the cloth as well, does not is a
crease of that pose."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import garment_steps

BORDER = 2.          # pixels beside the border of the garment in the picture, on top of the ink's own reach, where a line is that border
SLIP = .03           # share of the garment's size in the picture within which lines of two angles are the same line
ACROSS = .7          # cosine between a line and the way to the border from which the line crosses it and does not run along it
ALIKE = .8           # cosine between two lines from which they run the same way
WIDER = 2.5          # times SLIP: so far off, too, is the same line, where the angle of the line that is kept sees the cloth and draws nothing
APART = .2           # difference (log) between the paints on both sides from which a line is the outline of a trim
LONG = .2            # share of the garment's size from which a line that only one angle draws is no crease
WELL = .5            # an angle sees the cloth well from this facing on
OURS = 1.5           # an angle that also paints the cloth beside the line counts this much more, for its lines fit that paint


def trace(ink, reach):
    """Lines of a mask as [(points (N, 2) x and y in order, width in pixels)]. Where lines meet, the two that go straight on
    are one; stubs shorter than `reach` are left out."""
    from skimage.morphology import skeletonize
    ink = np.pad(np.asarray(ink, bool), 1); thin = skeletonize(ink); eight = np.ones((3, 3)); beside = lambda m: ndimage.convolve(m.astype(int), eight.astype(int), mode="constant") - m; paths, ends = [], []
    for last in (False, True):
        fork = thin & (beside(thin) > 2); name, count = ndimage.label(thin & ~fork, eight); joint, _ = ndimage.label(fork, eight); paths, ends = [], []
        for i, box in enumerate(ndimage.find_objects(name)):
            y, x = np.nonzero(name[box] == i + 1); at = np.stack([x + box[1].start, y + box[0].start], 1); path = in_order(at); paths.append(path)
            touch = [np.unique(joint[p[1] - 1:p[1] + 2, p[0] - 1:p[0] + 2]) for p in (path[0], path[-1])]; ends.append([int(t[t > 0][0]) if (t > 0).any() else 0 for t in touch])
        if last: break
        stub = [i for i, (p, e) in enumerate(zip(paths, ends)) if len(p) < reach and (e[0] > 0) != (e[1] > 0)]
        for i in stub: thin[paths[i][:, 1], paths[i][:, 0]] = False
        thin = skeletonize(thin)
    marked = np.full(ink.shape, -1)
    for i, p in enumerate(paths): marked[p[:, 1], p[:, 0]] = i
    y, x = ndimage.distance_transform_edt(marked < 0, return_distances=False, return_indices=True); inked = np.bincount(marked[y, x][ink], minlength=len(paths)) if paths else []; meets = {}
    for i, e in enumerate(ends):
        for side in (0, 1):
            if e[side]: p = paths[i][::-1] if side else paths[i]; way = (p[min(len(p) - 1, 6)] - p[0]).astype(float); meets.setdefault(e[side], []).append((i, side, way / max(np.linalg.norm(way), 1e-6)))
    goes_on = {}
    for arms in meets.values():
        pairs = sorted((float(a[2] @ b[2]), a[:2], b[:2]) for n, a in enumerate(arms) for b in arms[n + 1:] if a[0] != b[0])
        for cos, a, b in pairs:
            if cos < -ALIKE and a not in goes_on and b not in goes_on: goes_on[a], goes_on[b] = b, a
    lines, used = [], set()
    starts = [(i, s) for i in range(len(paths)) for s in (0, 1) if (i, s) not in goes_on] + [(i, 0) for i in range(len(paths))]
    for i, side in starts:
        if i in used: continue
        whole, area = [], 0
        while i not in used:
            used.add(i); area += inked[i]; whole.append(paths[i][::-1] if side else paths[i]); on = goes_on.get((i, 1 - side))
            if on is None: break
            i, side = on
        p = np.concatenate(whole)
        if len(p) >= 3: lines.append((p - .5, float(area / max(np.linalg.norm(np.diff(ndimage.gaussian_filter1d(p.astype(float), 2, axis=0, mode="nearest"), axis=0), axis=1).sum(), 1))))
    return lines


def in_order(at):
    """Points of a thin path in the order they are walked."""
    at = at.tolist(); left = {tuple(p) for p in at}; near = lambda p: [q for q in ((p[0] + a, p[1] + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))) if q in left]
    p = min((tuple(q) for q in at), key=lambda q: len(near(q))); out = []
    while p is not None: out.append(p); left.discard(p); p = next(iter(near(p)), None)
    return np.array(out)


def runs(good, gap=4):
    """(start, stop) of the stretches that are good; holes up to `gap` do not cut them."""
    at = np.flatnonzero(good)
    if not len(at): return []
    cut = np.flatnonzero(np.diff(at) > gap + 1); return list(zip(at[np.r_[0, cut + 1]], at[np.r_[cut, len(at) - 1]] + 1))


def course(p):
    """Direction at each point of a path, and the path's length."""
    if len(p) < 2: return np.zeros_like(p), 0.
    step = np.array([p[min(i + 4, len(p) - 1)] - p[max(i - 4, 0)] for i in range(len(p))]); return step / np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-9), float(np.linalg.norm(np.diff(ndimage.gaussian_filter1d(p, 2, axis=0, mode="nearest"), axis=0), axis=1).sum())


def on_cloth(texels, views, ink, spots, facing, ok, sees, source, pixel, steps=None):
    """The lines on the cloth: (N, uint8) 255 where another angle draws the line too, 128 where only one does, and a report.
    `ink` a mask per view, `spots` (V, N, 2) the pixel of each spot of the cloth, `ok` (V, N) whether the view shows it,
    `sees` whether it may paint there, `source` (N,) the view that does, `pixel` the size of a pixel on the cloth, `steps` a mask per view of the places where one
    part of the scene lies in front of another: a line along them is an outline, like one along the border of the garment."""
    size = float(np.median([garment_steps.size_of(np.asarray(v["mask"], bool)) for v in views])); reach = max(int(round(garment_steps.LINE * size)), 2); near, long = SLIP * size * pixel, LONG * size * pixel
    rim = texels.by_piece(lambda m, _: ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1], texels.on.astype(np.float32))[texels.on] / texels.density; edge = rim < near; drawn, clear = [], []
    tone = [np.log(np.maximum(garment_steps.bright(v["rgb"]), 2e-3)) for v in views]
    for k, v in enumerate(views):
        mask = np.asarray(v["mask"], bool); mask = mask & ~np.asarray(v["unknown"], bool) if v.get("unknown") is not None else mask; h, w = mask.shape; inner = ndimage.distance_transform_edt(np.pad(mask & ~steps[k] if steps is not None else mask, 1))[1:-1, 1:-1]; whole = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]; slope = np.stack(np.gradient(ndimage.gaussian_filter(inner, 1))[::-1], -1); slope /= np.maximum(np.linalg.norm(slope, axis=-1, keepdims=True), 1e-6)
        own = np.flatnonzero(ok[k] & (facing[k] > .3)); x, y = np.clip(spots[k].astype(int), 0, [w - 1, h - 1]).T; clear.append(ok[k] & (facing[k] > WELL) & (inner[y, x] > reach + BORDER))
        if not len(own): continue
        tree = cKDTree(spots[k][own])
        for path, width in trace(ink[k], reach):
            if width > 2 * reach: continue
            path = ndimage.gaussian_filter1d(path, 1.5, axis=0, mode="nearest"); far, i = tree.query(path, distance_upper_bound=1.5); hit = np.isfinite(far); at = own[np.where(hit, i, 0)]; px, py = np.clip(path.astype(int), 0, [w - 1, h - 1]).T
            go = course(path)[0]; aside = np.stack([-go[:, 1], go[:, 0]], 1) * (width / 2 + 2); a, b = (tone[k][np.clip((path[:, 1] + f * aside[:, 1]).astype(int), 0, h - 1), np.clip((path[:, 0] + f * aside[:, 0]).astype(int), 0, w - 1)] for f in (1, -1)); parts = np.abs(a - b).max(1) > APART
            rimmed = (inner[py, px] <= reach + BORDER) & ~edge[at] & ~(parts & (whole[py, px] > reach + BORDER)); along = np.abs((go * slope[py, px]).sum(1)) < ACROSS; good = hit & ~(rimmed & along)
            for a, b in runs(good):
                if rimmed[a:b].mean() > .5: continue
                spot, two = at[a:b][good[a:b]], parts[a:b][good[a:b]]
                for c, d in runs(np.r_[True, np.linalg.norm(np.diff(texels.p[spot], axis=0), axis=1) < 6 * pixel], 0):
                    s = spot[c:d]
                    if len(s) > 2: way, length = course(texels.p[s]); drawn.append(dict(view=k, spot=s, way=way, length=length, width=width * pixel, trim=two[c:d].mean() > .5))
    marks = np.zeros(len(texels.p), np.uint8); report = dict(drawn=len(drawn), kept=0, same=0, creases=0)
    if not drawn: return marks, report
    trees = {}
    for k in range(len(views)):
        mine = [d for d in drawn if d["view"] == k]
        if mine: trees[k] = cKDTree(np.concatenate([texels.p[d["spot"]] for d in mine])), np.concatenate([d["way"] for d in mine])
    def beside(line, tree, ways, near=near):
        """Which points of a line have one of the other lines within `near` that runs the same way."""
        p = texels.p[line["spot"]]; out = np.zeros(len(p), bool)
        for i, js in enumerate(tree.query_ball_point(p, near)): out[i] = len(js) and np.abs(ways[js] @ line["way"][i]).max() > ALIKE
        return out
    for d in drawn: may = sees[d["view"], d["spot"]]; d["score"] = float((facing[d["view"], d["spot"]] ** 4 * may).mean()) * d["length"] * (OURS if (source[d["spot"]] == d["view"]).mean() > .5 else 1)
    kept = []
    for d in sorted(drawn, key=lambda d: -d["score"]):
        if d["score"] <= 0: continue
        others = [e for e in kept if e["view"] != d["view"]]; free = sees[d["view"], d["spot"]].copy()
        if d["trim"]: free &= source[d["spot"]] == d["view"]            # the outline goes with the paint it surrounds
        if others:
            twice = beside(d, cKDTree(np.concatenate([texels.p[e["spot"]] for e in others])), np.concatenate([e["way"] for e in others]))
            for k in {e["view"] for e in others} if twice.mean() <= .5 and not d["trim"] else ():        # farther off, but the other angle shows this cloth without a line
                shows = clear[k][d["spot"]]; line = [e for e in others if e["view"] == k]
                if shows.mean() > .5 and not beside(d, *trees[k])[shows].mean() > .5: twice |= beside(d, cKDTree(np.concatenate([texels.p[e["spot"]] for e in line])), np.concatenate([e["way"] for e in line]), WIDER * near)
            if twice.mean() > .5: report["same"] += 1; continue
            free &= ~twice
        for a, b in runs(free):
            s = d["spot"][a:b]
            if len(s) < 3: continue
            way, length = course(texels.p[s])
            if b - a < len(d["spot"]) and length < (1 if d["trim"] else 2) * near: continue
            part = d | dict(spot=s, way=way, length=length); seen_by, drawn_by = 0, 0
            for k in range(len(views)):
                if k == d["view"]: continue
                shows = clear[k][s]
                if shows.mean() < .5: continue
                seen_by += 1; drawn_by += k in trees and beside(part, *trees[k])[shows].mean() > .5
            if not drawn_by and not d["trim"] and length < (long if seen_by and edge[s].mean() < .6 else 2 * near): report["creases"] += 1; continue
            kept.append(part | dict(sure=drawn_by > 0))
    report["kept"] = len(kept); draw(texels, kept, marks); return marks, report


def draw(texels, lines, marks):
    """Draw lines on the cloth with their width."""
    grid = texels.grid; h, w = grid.shape; row, col = np.nonzero(texels.on); centre = np.full((h, w), -1)
    for i, d in enumerate(lines):
        y, x = row[d["spot"]], col[d["spot"]]
        for a in range(len(y)):
            centre[y[a], x[a]] = i
            if a + 1 < len(y) and texels.piece[d["spot"][a]] == texels.piece[d["spot"][a + 1]]:
                n = max(abs(y[a + 1] - y[a]), abs(x[a + 1] - x[a])) + 1
                if n < 12 * max(texels.density * d["width"], 1): q = np.linspace(0, 1, n + 1); centre[np.rint(y[a] + (y[a + 1] - y[a]) * q).astype(int), np.rint(x[a] + (x[a + 1] - x[a]) * q).astype(int)] = i
    for piece, box in texels.boxes:
        m = grid[box] == piece; c = np.where(m, centre[box], -1)
        if not (c >= 0).any(): continue
        far, (y, x) = ndimage.distance_transform_edt(c < 0, return_indices=True); i = c[y, x]; wide = np.array([d["width"] for d in lines])[i] * texels.density; sure = np.array([d["sure"] for d in lines])[i]
        hit = m & (far <= np.maximum(wide / 2, .5)); out = np.zeros(m.shape, np.uint8); out[hit] = np.where(sure[hit], 255, 128); full = np.zeros((h, w), np.uint8); full[box] = out; marks |= full[row, col]

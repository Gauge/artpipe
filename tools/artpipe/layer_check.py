"""Look for faults in a split picture without knowing the true answer, and draw the sheets people judge by.

`look(source, layers, tree, names=None)` returns rows of `check`, `name`, `at` [x0, y0, x1, y1], `value`, `limit`, `say`,
`mend`. A row is a place to look at, not a verdict. `numbers` gives every measured value, also the quiet ones.
`sheets` writes move-N.png (each thing at both ends of its range), sheet-N.png (each layer alone) and move.mp4.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

import layer_move as lm

REF_SIDE = 1024.0  # longer canvas side (px) where the pixel widths below keep their original values
# value above limit makes a finding; set on the true layers of the known scenes and on planted faults
LIMITS = {"rest": 1.0, "owners": 0.0002, "holes": 12, "gap": .03, "seam": .06, "rim": .55, "cut": .10, "scraps": 0, "left": .30,
          "order": .08, "tree": 0, "axis": .25, "hollow": .10, "sides": 0, "paint": 0}
SAY = {
    "rest": ("the layers together do not give the picture here", "take these pixels from the picture again"),
    "owners": ("nobody owns these pixels", "find what is here or give it to a neighbour"),
    "holes": ("a hole opens when {n} moves", "complete the layer behind"),
    "gap": ("the joint of {n} opens when it turns", "let the part run on in a full round about the joint"),
    "seam": ("a step in colour runs along the old cut of {n}", "paint the hidden part again"),
    "rim": ("the edge of {n} carries the colour of what lay beside it", "solve the edge against the completed scene"),
    "cut": ("{n} ends exactly where something lies in front of it", "complete the hidden form"),
    "scraps": ("crumbs of a neighbour are left in {n}", "hand them to the layer around them"),
    "left": ("{n} still shows what stood in front of it", "take the thing off again with a wider mask"),
    "order": ("{n} lies over something that is nearer", "swap them or divide {n} here"),
    "tree": ("the carrier or joint of {n} disagrees with its layer or tree", "check the parent link or place the joint on the part"),
    "hollow": ("{n} is an open web; what fills it lies in the layer behind", "give the filling back to {n}"),
    "sides": ("left and right are mixed up at {n}", "swap the two sides"),
    "paint": ("the painted part of {n} holds something strange", "paint it again"),
    "axis": ("{n} does not meet its twin after one step", "measure place and axis again"),
}


def _box(mask, off=(0, 0)):
    import numpy as np

    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(ys):
        return None
    return [int(off[0] + xs[0]), int(off[1] + ys[0]), int(off[0] + xs[-1]) + 1, int(off[1] + ys[-1]) + 1]


def _straight(p):
    import numpy as np

    return p[..., :3] / np.maximum(p[..., 3:], 1e-3)


def _carry(c, good, reach=None):
    """Colour of the nearest good pixel everywhere."""
    from scipy import ndimage

    d, i = ndimage.distance_transform_edt(~good, return_indices=True)
    return c[i[0], i[1]], d


def _at(img, y, x):
    import cv2
    import numpy as np

    return cv2.remap(img, x.astype(np.float32)[None], y.astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def seam(s, n):
    """How much darker or lighter the made side of the old cut typically is, beyond lines beside the cut. A real edge that
    runs along the cut steps both ways; a patch of another tone steps the same way all along."""
    import numpy as np
    from scipy import ndimage

    a = s.pix[n][..., 3]
    made = s.made(n)
    solid = a > .97
    sc = max(0.25, max(s.w, s.h) / REF_SIDE)
    min_px = max(16, round(40 * sc * sc))
    if (made & solid).sum() < min_px or (solid & ~made).sum() < min_px:
        return 0.0, None, 0
    c, _ = _carry(_straight(s.pix[n]).astype(np.float32), solid)
    inner = ndimage.distance_transform_edt(np.pad(solid, 1))[1:-1, 1:-1]
    half_w = float(inner.max())
    in_min = max(1.5, min(8.0 * sc, 0.25 * half_w))
    k_box = max(3, int(round(3 * sc)) | 1)
    u = max(0.5 * k_box + 1.0, min(3.5 * sc, 0.35 * half_w))
    far = max(2.2 * u, min(9.0 * sc, 0.85 * half_w))
    min_n = max(10, round(30 * sc))
    d = np.where(made, ndimage.distance_transform_edt(made), -ndimage.distance_transform_edt(~made)).astype(np.float32)
    ys, xs = np.nonzero((d > -1.5) & (d <= 0) & (inner > in_min))
    if len(ys) < min_n:
        return 0.0, None, 0
    if len(ys) > 12000:
        k = np.linspace(0, len(ys) - 1, 12000).astype(int)
        ys, xs = ys[k], xs[k]
    gy, gx = np.gradient(ndimage.gaussian_filter(d, max(1.0, 2.0 * sc)))
    m = np.hypot(gx, gy) + 1e-6
    ny, nx = (gy / m)[ys, xs], (gx / m)[ys, xs]
    soft = np.log(ndimage.uniform_filter(c, (k_box, k_box, 1)) + .04)

    def P(t):
        return _at(soft, ys + ny * t, xs + nx * t)

    def D(t):
        return _at(d, ys + ny * t, xs + nx * t)
    ok = (D(u) > 0.5 * u) & (D(-u) < -0.5 * u)  # both sides are what they should be, also where the cut is a fine lace
    if ok.sum() < min_n:
        return 0.0, None, 0
    step = (P(u) - P(-u))[ok]
    mid = np.median(step, 0)
    usual = 0.0
    for t in (-far, far):
        w = np.sign(t)
        q = ok & (w * D(t) > 0.6 * far) & (w * D(t + u * w) > 0.85 * far)
        if q.sum() >= min_n:
            usual = max(usual, float(np.abs(np.median((P(t + u) - P(t - u))[q], 0)).max()))
    k = np.abs(mid).argmax()
    m2 = np.zeros_like(solid)
    m2[ys[ok], xs[ok]] = step[:, k] * np.sign(mid[k]) > .5 * abs(mid[k])
    return max(0.0, float(abs(mid[k])) - usual), _box(m2, s.box[n][:2]), int(ok.sum())


def rim(s, n):
    """Share of the seen outline whose colour leans to the neighbour behind instead of the layer's own inside."""
    import numpy as np
    from scipy import ndimage

    if s.blend[n] != "normal":
        return 0.0, None, 0
    x0, y0, x1, y1 = s.box[n]
    sc = max(1.0, min(x1 - x0, y1 - y0) / REF_SIDE)
    g = round(8 * sc)  # what lies just outside the box counts too
    x0, y0, x1, y1 = x0 - g, y0 - g, x1 + g, y1 + g
    p = np.pad(s.pix[n], ((g, g), (g, g), (0, 0)))
    a, seen = p[..., 3], np.pad(s.seen(n), g)
    pad = np.pad(a > .5, 1)
    d = ndimage.distance_transform_edt(pad)[1:-1, 1:-1]
    edge_ = (a > .15) & (d <= 1.5 * sc) & (seen > a * .9)
    inner = (d > 3 * sc) & (d < 7 * sc) & (seen > .9)
    min_n = round(40 * sc)
    if edge_.sum() < min_n or inner.sum() < min_n:
        return 0.0, None, 0
    behind = s.stack({}, [x0, y0, x1, y1], names=s.names[:s.names.index(n)])
    c = _straight(p)
    ci, di = _carry(c, inner)
    out = (a < .1) & (behind[..., 3] > .9)
    if out.sum() < max(10, round(20 * sc)):
        return 0.0, None, 0
    co, do = _carry(behind[..., :3], out)
    v = co - ci
    con = (v ** 2).sum(-1)
    use = edge_ & (di < 9 * sc) & (do < 6 * sc) & (con > .15 ** 2)
    if use.sum() < min_n:
        return 0.0, None, 0
    t = ((c - ci) * v).sum(-1) / np.maximum(con, 1e-6)
    off = np.sqrt(((c - ci - t[..., None] * v) ** 2).sum(-1))
    bad = use & (t > .45) & (t < 1.6) & (off < .6 * np.sqrt(con))
    return float(bad.sum() / use.sum()), _box(bad, (x0, y0)), int(use.sum())


def cut(s, n):
    """Share of the layer's outline that runs exactly along the outline of something in front."""
    import numpy as np
    from scipy import ndimage

    x0, y0, x1, y1 = s.box[n]
    solid = s.pix[n][..., 3] > .5
    line = solid & ~ndimage.binary_erosion(solid, border_value=0)
    line[:2] &= y0 > 1
    line[-2:] &= y1 < s.h - 1
    line[:, :2] &= x0 > 1
    line[:, -2:] &= x1 < s.w - 1
    if line.sum() < 40:
        return 0.0, None, 0
    hit = np.zeros_like(solid)
    for m in s.names[s.names.index(n) + 1:]:
        b = s.box[m]
        if s.blend[m] != "normal" or b[0] > x1 or b[2] < x0 or b[1] > y1 or b[3] < y0:
            continue
        f = np.zeros((y1 - y0 + 8, x1 - x0 + 8, 4), np.float32)
        lm.lay(f, s.pix[m], b, [x0 - 4, y0 - 4, x1 + 4, y1 + 4])
        q = f[..., 3] > .5
        near = ndimage.binary_dilation(q, iterations=2) & ~q
        # our outline just outside the cover, and we do not run on beneath it
        under = np.zeros_like(q)
        under[4:-4, 4:-4] = solid
        run = ndimage.uniform_filter((under & q).astype(np.float32), 9) / np.maximum(ndimage.uniform_filter(q.astype(np.float32), 9), 1e-3)
        hit |= (near & (run < .12))[4:-4, 4:-4]
    bad = line & hit
    # only stretches count, not places where two outlines cross
    lab, k = ndimage.label(ndimage.binary_dilation(bad, iterations=1), np.ones((3, 3)))
    if k:
        size = ndimage.sum(bad, lab, np.arange(k + 1))
        bad &= size[lab] >= 14
    return float(bad.sum() / line.sum()), _box(bad, (x0, y0)), int(line.sum())


def scraps(s, n):
    """Loose crumbs that look like the layer around them and not like their own."""
    import numpy as np
    from scipy import ndimage

    x0, y0, x1, y1 = s.box[n]
    a = s.pix[n][..., 3]
    lab, k = ndimage.label(a > .15, np.ones((3, 3)))
    if k < 2:
        return 0, None, int((a > .15).sum())
    size = np.bincount(lab.ravel(), minlength=k + 1)
    size[0] = 0
    big = size.max()
    small = np.flatnonzero((size > 3) & (size < max(24, .004 * big)))
    if not len(small):
        return 0, None, int(k)
    core = (lab == size.argmax()) & (a > .9)
    if not core.any():
        return 0, None, 0
    seen = s.seen(n)
    rest = s.stack({}, s.box[n], drop=(n,))
    c = _straight(s.pix[n])
    main = np.median(c[core][::7], axis=0)
    bad = np.zeros_like(lab, bool)
    count = 0
    sl = ndimage.find_objects(lab)
    for i in small[np.argsort(-size[small])][:400]:
        q = sl[i - 1]
        q = tuple(slice(max(0, t.start - 4), t.stop + 4) for t in q)
        me = lab[q] == i
        if seen[q][me].mean() < .5 * a[q][me].mean():
            continue
        ring = ndimage.binary_dilation(me, iterations=4) & ~ndimage.binary_dilation(me, iterations=2) & (lab[q] == 0)
        if ring.sum() < 8:
            continue
        own, near = np.average(c[q][me], axis=0, weights=a[q][me]), rest[q][ring][:, :3].mean(0)
        spread = rest[q][ring][:, :3].std(0).max()
        if np.abs(own - near).max() < .05 and spread < .08 and np.abs(own - main).max() > .15:
            bad[q] |= me
            count += 1
    return count, _box(bad, (x0, y0)), int(len(small))


def left(s, n):
    """How strongly made paint repeats what the picture shows in that place: correlation of fine structure, cover by cover."""
    import numpy as np
    from scipy import ndimage

    made = s.made(n)
    if (made & (s.pix[n][..., 3] > .9)).sum() < 400:
        return 0.0, None, 0
    x0, y0, x1, y1 = s.box[n]

    def fine(g):
        return g - ndimage.gaussian_filter(g, 4)
    mine = fine(_carry(_straight(s.pix[n]).mean(-1), s.pix[n][..., 3] > .9)[0].astype(np.float32))
    shown = fine(s.rest()[y0:y1, x0:x1, :3].mean(-1).astype(np.float32))
    col = _straight(s.pix[n])
    known = s.seen(n) > .9
    own = np.median(col[known], 0) if known.any() else None
    made = ndimage.binary_erosion(made & (s.pix[n][..., 3] > .9), iterations=2)
    best, box, area = 0.0, None, 0
    for m in s.names[s.names.index(n) + 1:]:
        b = s.box[m]
        if s.blend[m] != "normal" or b[0] >= x1 or b[2] <= x0 or b[1] >= y1 or b[3] <= y0:
            continue
        w = np.zeros(made.shape, bool)
        u0, v0, u1, v1 = max(x0, b[0]), max(y0, b[1]), min(x1, b[2]), min(y1, b[3])
        w[v0 - y0:v1 - y0, u0 - x0:u1 - x0] = s.seen(m)[v0 - b[1]:v1 - b[1], u0 - b[0]:u1 - b[0]] > .9
        w &= made
        if w.sum() < 300:
            continue
        u, v = mine[w], shown[w]
        if u.std() < .004 or v.std() < .004:
            continue
        near = s.rows[n].get("parent") == m or s.rows[m].get("parent") == n
        if own is not None and (near or v.std() < .015) and np.abs(col[w].mean(0) - own).max() < .05:
            continue  # its own colour: two pieces of one limb share their cloth at the joint, and plain paint tells nothing
        r = float(np.corrcoef(u, v)[0, 1])
        if r > best:
            best, box, area = r, _box(w, (x0, y0)), int(w.sum())
    return best, box, area


def hollow(s, n, deep):
    """Share of the closed body whose gaps are filled by a layer behind at the very same depth."""
    import numpy as np
    from scipy import ndimage

    if s.rows[n].get("role") in ("shadow", "reflection", "effect"):
        return 0, None, 0
    zn = deep.get(n)
    a = s.pix[n][..., 3] > .5
    if zn is None or a.sum() < 200:
        return 0.0, None, 0
    body = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(a, 6), iterations=4))[6:-6, 6:-6]
    gaps = body & ~a
    if gaps.sum() < .2 * body.sum():
        return 0.0, None, int(body.sum())
    x0, y0, x1, y1 = s.box[n]
    mine, _ = _carry(zn, a)
    best = np.full(a.shape, np.nan, np.float32)
    for m in s.names[:s.names.index(n)]:
        b, zm = s.box[m], deep.get(m)
        u0, v0, u1, v1 = max(x0, b[0]), max(y0, b[1]), min(x1, b[2]), min(y1, b[3])
        if zm is None or u0 >= u1 or v0 >= v1 or s.blend[m] != "normal":
            continue
        i, j = (slice(v0 - y0, v1 - y0), slice(u0 - x0, u1 - x0)), (slice(v0 - b[1], v1 - b[1]), slice(u0 - b[0], u1 - b[0]))
        best[i] = np.where(s.pix[m][j][..., 3] > .5, zm[j], best[i])
    known = gaps & np.isfinite(best)
    if not known.any():
        return 0, None, 0
    bad = known & (np.abs(best - mine) < .004 + .006 * mine)
    return float(bad.sum() / body.sum()), _box(bad, (x0, y0)), int(known.sum())


def sides(s, n):
    """1 when a part and what carries it are of different sides. A whole limb with both names swapped stays unseen."""
    r = s.rows[n]
    side = r.get("side")
    if side not in ("l", "r"):
        return 0, None, 0
    up = next((s.rows[k]["side"] for k in s.chain(n)[-2::-1] if s.rows.get(k, {}).get("side") in ("l", "r")), side)
    if up != side:
        return 1, s.box.get(n), 1
    return 0, None, 1


def paint(s, n):
    """The paint checks of `layer_fill_check`: how many of them object to the made part."""
    import numpy as np
    import layer_fill_check as lf

    made = s.made(n)
    x0, y0, x1, y1 = s.box[n]
    seen = (s.seen(n) > .9).sum()
    if s.source is None or made.sum() < 600 or s.blend[n] != "normal":
        return 0, None, 0
    q = np.dstack([_straight(s.pix[n]), s.pix[n][..., 3]])
    try:
        bad = lf.problems(lf.measure(np.rint(q.clip(0, 1) * 255).astype(np.uint8), made, s.source[y0:y1, x0:x1, :3]))
    except ValueError as exc:
        return None, _box(made, (x0, y0)), f"not checked: {exc}"
    if (made.sum() < 1500 or seen < max(1500, .3 * made.sum())) and not {"new_colours", "silhouette"} <= set(bad):
        bad = []  # too little is seen of this layer to call one colour or one detail strange
    return len(bad), _box(made, (x0, y0)), int(made.sum())


def depth_of(s, n):
    import numpy as np

    d = s.by[n].depth
    x0, y0, x1, y1 = s.box[n]
    return None if d is None else d[y0:y1, x0:x1].astype(np.float32) / 65535


def order(s, n, deep):
    """Share of the pixels this layer covers where its own depth says it is the farther one."""
    import numpy as np

    if s.rows[n].get("role") in ("shadow", "reflection", "effect"):
        return 0.0, None, 0
    x0, y0, x1, y1 = s.box[n]
    zn = deep.get(n)
    if zn is None:
        return 0.0, None, 0
    worst = (0.0, None, 0)
    for m in s.names[:s.names.index(n)]:
        b, zm = s.box[m], deep.get(m)
        u0, v0, u1, v1 = max(x0, b[0]), max(y0, b[1]), min(x1, b[2]), min(y1, b[3])
        if zm is None or s.blend[m] != "normal" or s.rows[m].get("role") in ("shadow", "reflection", "effect") or u0 >= u1 or v0 >= v1:
            continue
        i, j = (slice(v0 - y0, v1 - y0), slice(u0 - x0, u1 - x0)), (slice(v0 - b[1], v1 - b[1]), slice(u0 - b[0], u1 - b[0]))
        both = (s.pix[n][i][..., 3] > .5) & (s.pix[m][j][..., 3] > .5)
        if both.sum() < 60:
            continue
        bad = both & (zm[j] > zn[i] * 1.02 + .002)
        v = float(bad.sum() / both.sum())
        if v > worst[0] or not worst[2]:
            worst = (v, _box(bad, (u0, v0)), int(both.sum()))
    return worst


def tree(s, n):
    """Carriers that do not exist, go round in a circle or do not touch; joints away from their part."""
    import numpy as np
    from scipy import ndimage

    r = s.rows[n]
    p = r.get("parent")
    if p is not None and p not in s.rows:
        return 1, None, 0
    c, k = n, 0
    while c and k <= len(s.rows):
        c, k = s.rows.get(c, {}).get("parent"), k + 1
    if c:
        return 1, None, 0
    if n not in s.box:
        return 0, None, 0
    x0, y0, x1, y1 = s.box[n]
    j = r.get("joint")
    if j and r.get("motion", {}).get("kind") in ("turn", "swing", "hinge", "bend"):
        ys, xs = np.nonzero(s.pix[n][..., 3] > .5)
        away = np.hypot(ys + y0 - j["y"], xs + x0 - j["x"]).min() if len(ys) else 0
        # An arm of a wheel may start away from its place; its carrier or twin must then reach it.
        if away > max(10, j.get("half", 0) * 1.3, .35 * max(x1 - x0, y1 - y0)):
            return 1, [int(j["x"]) - 8, int(j["y"]) - 8, int(j["x"]) + 8, int(j["y"]) + 8], 0
    if p in s.box and r.get("role") != "shadow":
        f = np.zeros((y1 - y0 + 12, x1 - x0 + 12, 4), np.float32)
        lm.lay(f, s.pix[p], s.box[p], [x0 - 6, y0 - 6, x1 + 6, y1 + 6])
        me = np.pad(s.pix[n][..., 3] > .3, 6)
        if not (ndimage.binary_dilation(f[..., 3] > .3, iterations=6) & me).any():
            return 1, [x0, y0, x1, y1], 0
    return 0, None, 0


# -- moved -------------------------------------------------------------------------------------------
def gap(s, n):
    """Share of the round about a joint that was closed at rest and opens at an end of the range."""
    import numpy as np

    r = s.rows[n]
    j, m, p = r.get("joint") or {}, r.get("motion"), r.get("parent")
    h = j.get("half") or 0
    if not m or h < 2 or p not in s.box or m["kind"] not in ("turn", "swing"):
        return 0.0, None, 0
    b = [int(j["x"] - h - 3), int(j["y"] - h - 3), int(j["x"] + h + 4), int(j["y"] + h + 4)]
    yy, xx = np.mgrid[b[1]:b[3], b[0]:b[2]]
    disc = np.hypot(xx + .5 - j["x"], yy + .5 - j["y"]) < h * .9
    disc &= (xx >= 0) & (yy >= 0) & (xx < s.w) & (yy < s.h)
    pair = [k for k in s.names if k in (n, p)]
    closed = (s.stack({}, b, names=pair)[..., 3] > .9) & disc
    if closed.sum() < 12:
        return 0.0, None, 0
    worst = (0.0, None)
    for v in m["range"]:
        now = s.stack({n: v}, b, names=pair)[..., 3]
        bad = closed & (now < .75)
        q = float(bad.sum() / closed.sum())
        if q > worst[0]:
            worst = (q, _box(bad, b[:2]))
    return *worst, int(closed.sum())


def twins(s, n):
    """1 minus the overlap of this part with its twin after one step."""
    import numpy as np

    t = s.rows[n].get("twins")
    turns = next((k for k in reversed(s.chain(n)) if (s.rows[k].get("motion") or {}).get("kind") in ("turn", "swing")), None)
    if not t or not turns:
        return 0.0, None, 0
    names, step = t.get("names", ()), t.get("step")
    if n not in names or len(names) < 2 or step is None:
        return 0.0, None, 0
    k = names.index(n)
    o = names[(k + 1) % len(names)]
    if o not in s.box:
        return 0.0, None, 0
    lo, hi = s.rows[turns]["motion"]["range"]
    if not lo <= step <= hi:
        return 0.0, None, 0
    p, b = s.moved(n, {turns: step})
    c = [min(b[0], s.box[o][0]), min(b[1], s.box[o][1]), max(b[2], s.box[o][2]), max(b[3], s.box[o][3])]
    u, v = np.zeros((c[3] - c[1], c[2] - c[0], 4), np.float32), np.zeros((c[3] - c[1], c[2] - c[0], 4), np.float32)
    lm.lay(u, p, b, c)
    lm.lay(v, s.pix[o], s.box[o], c)
    from scipy import ndimage
    fill = lambda q: ndimage.binary_closing(np.pad(q[..., 3] > .5, 12), iterations=8)
    u, v = fill(u), fill(v)
    # picture edge: compare only inside the canvas
    yy, xx = np.mgrid[c[1] - 12:c[3] + 12, c[0] - 12:c[2] + 12]
    ok = (xx >= 0) & (yy >= 0) & (xx < s.w) & (yy < s.h)
    u, v = u & ok, v & ok
    return float(1 - (u & v).sum() / max(1, (u | v).sum())), list(s.box[o]), int(v.sum())


def holes(s, thing, members, poses=None):
    """Pixels where something was and nothing is once the thing has moved."""
    import numpy as np

    full = s.rest()[..., 3]
    flat = {n for n in s.names if s.blend[n] != "normal"}  # a shadow covers nothing
    members = [n for n in members if n not in flat]
    if not members:
        return 0, None, 0
    if (len(s.names) - len(flat) == 1 and s.background is None and s.source is not None
            and s.source.shape[2] == 4 and (s.source[..., 3] == 0).any()):
        return 0, None, 0  # the source deliberately has no backing behind this cutout
    boxes = [s.box[n] for n in members]
    c = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    worst = (0, None)
    support = 0
    for _, v, sh in (poses if poses is not None else lm.ends(s, thing, members))[1:]:
        if not any(v.values()) and not any(dx or dy for dx, dy in sh.values()):
            continue  # repeated rest cannot prove the plate is complete when moved
        now = s.stack(v, c, sh, drop=flat)[..., 3]
        solid = full[c[1]:c[3], c[0]:c[2]] > .98
        support = int(solid.sum())
        bad = solid & (now < .9)
        k = int(bad.sum())
        if k > worst[0]:
            worst = (k, _box(bad, c[:2]))
    norm = (REF_SIDE / max(1, 2 * max(c[2] - c[0], c[3] - c[1]))) ** 2
    return worst[0] * norm, worst[1], support


# -- all of it ---------------------------------------------------------------------------------------
class CheckRows(list):
    """Numeric rows or findings, with reasons for checks that could not judge."""

    def __init__(self, rows=(), *, not_measured=()):
        super().__init__(rows)
        self.not_measured = list(not_measured)


def _limits(overrides):
    import math

    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("layer check limits must be an object")
    limits = dict(LIMITS)
    for name, value in (overrides or {}).items():
        if name not in limits:
            raise ValueError(f"unknown layer check {name!r}")
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"invalid limit for {name!r}")
        limits[name] = value
    return limits


def whole(s, limits=None):
    """Compare premultiplied RGB and alpha against the source, or assume an opaque canvas."""
    import numpy as np

    limits = _limits(limits)
    out = CheckRows()

    def row(check, got):
        out.append({"check": check, "name": None, "value": round(float(got[0]), 5), "limit": limits[check], "at": got[1], "of": got[2]})

    if limits["rest"] is None and limits["owners"] is None:
        return out
    rest = s.rest()
    source = s.source
    alpha = 1.0
    if source is not None and source.shape[2] == 4:
        alpha = source[..., 3].astype(np.float32) / 255
    if limits["rest"] is not None:
        if source is None:
            out.not_measured.append({"check": "rest", "name": None, "at": None, "reason": "no source picture; supply the original RGB or RGBA image"})
        else:
            expected = source[..., :3] if np.isscalar(alpha) else np.rint(source[..., :3] * alpha[..., None])
            d = np.abs(np.rint(rest[..., :3] * 255) - expected).max(-1)
            d = np.maximum(d, np.abs(np.rint(rest[..., 3] * 255) - np.rint(alpha * 255)))
            bad = d > limits["rest"]
            row("rest", (d.max(), _box(bad), int(bad.sum())))
    if limits["owners"] is not None:
        nobody = rest[..., 3] + .02 < alpha
        row("owners", (nobody.mean(), _box(nobody), int(nobody.sum())))
    return out


def numbers(s, names=None, *, limits=None):
    """Numeric measurements. An override of None disables that check."""
    limits = _limits(limits)
    pick = [n for n in s.names if names is None or n in names]
    out = whole(s, limits)
    reasons = {
        "order": "no comparable opaque overlap with depth; supply per-layer depth",
        "hollow": "no comparable opaque holes with backing depth; inspect the outline or supply depth",
        "axis": "no visible twin at an allowed angle; supply twin and joint data",
        "gap": "no measurable opaque joint contact; supply a suitable joint and carrier",
        "sides": "no side metadata; supply the side when relevant",
        "paint": "no source or too little hidden paint to compare; inspect the completed part",
    }

    def row(check, name, got):
        v, at, of = got
        if v is None:
            out.not_measured.append({"check": check, "name": name, "at": at or s.box.get(name),
                                     "reason": str(of) if isinstance(of, str) and of else "not checked"})
            return
        if v == 0 and not of and check != "tree":
            reason = reasons.get(check, "too little comparable evidence; inspect the layer and its moved poses")
            if check in ("hollow", "order") and s.rows[name].get("role") in ("reflection", "effect"):
                reason = "optical overlay; inspect it over the layers it affects"
            out.not_measured.append({"check": check, "name": name, "at": s.box.get(name), "reason": reason})
        else:
            out.append({"check": check, "name": name, "value": round(float(v), 5), "limit": limits[check], "at": at, "of": of})

    for n in s.by:
        if n not in s.box and (names is None or n in names):
            out.not_measured.append({"check": "layer", "name": n, "at": None, "reason": "layer is empty or hidden; supply pixels or make it visible"})
    deep = {n: depth_of(s, n) for n in s.names} if any(limits[k] is not None for k in ("hollow", "order")) else {}
    for n in pick:
        for check, fn in (("seam", seam), ("rim", rim), ("cut", cut), ("scraps", scraps), ("left", left), ("gap", gap), ("tree", tree),
                          ("axis", twins), ("sides", sides), ("paint", paint)):
            if limits[check] is not None and (s.rows[n].get("role") != "shadow" or check == "tree"):
                row(check, n, fn(s, n))
        if s.rows[n].get("role") == "shadow":
            continue
        if limits["hollow"] is not None:
            row("hollow", n, hollow(s, n, deep))
        if limits["order"] is not None:
            row("order", n, order(s, n, deep))
    if limits["holes"] is not None:
        for t, m in s.things().items():
            if (names is None or set(m) & set(names)) and not s.still(t, m):
                row("holes", t, holes(s, t, m))
    for n, error in s.shadow_errors.items():
        if names is None or n in names:
            row("shadow", n, (None, s.box[n], f"{error}. Check the caster and receiver planes."))
    return out


def findings(s, rows, names=None):
    """The rows over their limit, worst first within each check, in words. `not_measured` also names what a builder left unchecked."""
    import layer_fields

    out = []
    for r in rows:
        if r["value"] > r["limit"]:
            n = r["name"]
            say, mend = SAY[r["check"]]
            word = s.rows.get(n, {}).get("say") or (n or "").replace("_", " ")
            out.append({"check": r["check"], "name": n, "at": r["at"] or s.box.get(n), "value": r["value"], "limit": r["limit"],
                        "say": say.format(n=word), "mend": mend.format(n=word)})
    out.sort(key=lambda r: (r["check"], -r["value"]))
    unmeasured = list(getattr(rows, "not_measured", ()))
    for name, layer in s.by.items():
        if names is not None and name not in names:
            continue
        row = s.rows.get(name, {})
        carry = layer.extra.get("carry", {})
        for key in ("open", "findings"):
            notes = row.get(key) or carry.get(key) or ()
            if isinstance(notes, (str, dict)):
                notes = [notes]
            for note in notes:
                out.append({"name": name, "check": "producer", "at": s.box.get(name),
                            **({k: v for k, v in note.items() if k != "places"} if isinstance(note, dict) else {"say": str(note)})})
        for check, state in layer_fields.checks(carry.get("facts")).items():
            if state == "not checked":  # Its builder could not tell. That is no pass.
                unmeasured.append({"check": f"producer {check}", "name": name, "at": s.box.get(name),
                                   "reason": str((carry["facts"]["checks"].get(check) or {}).get("reason") or "its builder did not check it")})
            elif state == "failed" and not (row.get("open") or carry.get("open")):  # Else its builder has said it in words.
                out.append({"name": name, "check": "producer", "at": s.box.get(name), "say": f"the builder's own check failed: {check}"})
    return CheckRows(out, not_measured=unmeasured)


def _look_key(source, layers, tree, names, limits):
    import hashlib
    import numpy as np

    digest = hashlib.blake2b(digest_size=32)

    def add(value):
        if isinstance(value, (np.ndarray, np.generic)):
            array = np.asarray(value)
            if array.dtype.hasobject or array.dtype.fields is not None:
                raise TypeError("check cache only accepts plain raster arrays")
            digest.update(b"A")
            add((array.dtype.str, array.shape))
            digest.update(np.ascontiguousarray(array).view(np.uint8).data)
        elif isinstance(value, dict):
            digest.update(b"{")
            for key, item in value.items():
                add(key)
                add(item)
            digest.update(b"}")
        elif isinstance(value, (list, tuple)):
            digest.update(b"(" if isinstance(value, tuple) else b"[")
            for item in value:
                add(item)
            digest.update(b"]")
        else:
            data = json.dumps(value, ensure_ascii=True).encode()
            digest.update(f"s{len(data)}:".encode())
            digest.update(data)

    code = Path(__file__).parent
    # A shared runtime can serve different checkouts. A checker or layer-code change invalidates old diagnostics.
    for path in sorted([*code.glob("layer_*.py"), *(code / name for name in ("layerset.py", "pixel_layers.py", "compose.py", "transform.py"))]):
        digest.update(hashlib.blake2b(path.read_bytes()).digest())
    add((np.__version__, REF_SIDE, LIMITS, SAY, names, limits, None if source is None else np.asarray(source)))
    add((layers.width, layers.height, layers.profile, layers.space, layers.background, layers.depth, layers.source,
         layers.provenance, layers.tree, tree))
    add([tuple(getattr(layer, name) for name in layer.__slots__) for layer in layers.layers])
    return digest.hexdigest()


def look(source, layers, tree=None, names=None, *, limits=None, details=False):
    """Findings with a not_measured list, reusing an exact prior check."""
    found = _cached_look(source, layers, tree, names, limits)
    return found if details else CheckRows(found["findings"], not_measured=found["not_measured"])


def _cached_look(source, layers, tree, names, limits):
    from paths import runtime_home

    names = None if names is None else set(names)
    try:
        key = _look_key(source, layers, tree, None if names is None else sorted(names), limits)
    except (OSError, TypeError, ValueError):
        return _look(source, layers, tree, names, limits)
    # One entry per bucket keeps the shared cache bounded. Always check the full content key.
    path = runtime_home / "cache" / "layer-check" / f"{key[:2]}.json"
    try:
        record = json.loads(path.read_bytes())
        if isinstance(record, dict) and record.get("key") == key:
            result = record.get("result")
            if isinstance(result, dict) and all(isinstance(result.get(k), list) for k in ("findings", "not_measured")):
                return result
    except (OSError, ValueError):
        pass
    found = _look(source, layers, tree, names, limits)
    _keep_look(path, key, found)
    return found


def _keep_look(path, key, found):
    import os
    from tempfile import NamedTemporaryFile

    try:
        data = json.dumps({"key": key, "result": found}, ensure_ascii=True, allow_nan=False)
        if json.loads(data)["result"] != found:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            try:
                file.write(data)
                file.close()
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
    except (OSError, TypeError, ValueError):
        pass  # A cache failure must not hide findings or stop a check.


def _look(source, layers, tree, names, limits):
    s = lm.Stack(layers, tree, source)
    missing = set()
    if names is not None:
        names = set(names)
        missing = names - s.by.keys()
        near = set(names)
        for n in names:
            if n in s.box:
                a = s.box[n]
                near |= {m for m in s.names if s.box[m][0] < a[2] and s.box[m][2] > a[0] and s.box[m][1] < a[3] and s.box[m][3] > a[1]}
        names = near
    got = findings(s, numbers(s, names, limits=limits), names)
    got.not_measured.extend({"check": "selection", "name": n, "at": None, "reason": "no layer by this name; use a layer ID"}
                            for n in sorted(missing))
    import layer_fields

    carried = layer_fields.inventory(layers)
    return {"findings": list(got), "not_measured": got.not_measured, **({"fields": carried} if carried else {})}


def peace(before, after, allowed=(), source=None):
    """Layers a mend changed though it was not asked to: [{name, pixels}]."""
    import numpy as np

    out = []
    old = {l.name: l for l in before.layers}
    for l in after.layers:
        o = old.pop(l.name, None)
        if l.name in allowed:
            continue
        k = l.rgba.shape[0] * l.rgba.shape[1] if o is None else int((o.rgba != l.rgba).any(-1).sum())
        if k:
            out.append({"check": "peace", "name": l.name, "pixels": k, "say": f"{l.name} changed without being asked for", "mend": "undo the mend"})
    out += [{"check": "peace", "name": n, "pixels": 0, "say": f"{n} is gone", "mend": "undo the mend"} for n in old if n not in allowed]
    return out


# -- sheets --------------------------------------------------------------------------------------------
PAPER, INK, FAINT = (246, 244, 239), (28, 28, 30), (120, 118, 112)
PLATES = ((236, 72, 153), (20, 184, 166), (250, 204, 21), (59, 130, 246), (240, 240, 240), (34, 34, 38))


def _font(size, bold=False):
    from PIL import ImageFont

    for f in (f"/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def _pic(a):
    import numpy as np
    from PIL import Image

    return Image.fromarray(np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8))


def _over(p, colour):
    import numpy as np

    return p[..., :3] + np.asarray(colour, np.float32) / 255 * (1 - p[..., 3:])


def _fit(im, w, h):
    from PIL import Image

    k = min(w / im.width, h / im.height, 3)
    return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.Resampling.LANCZOS if k < 1 else Image.Resampling.BICUBIC)


def _pages(rows, dest, stem, tall=2600):
    """rows: [(title, [(caption, picture)])], all pictures of a row equally large."""
    from PIL import Image, ImageDraw

    big, small, W = _font(34, True), _font(24), 2400
    done, page, y = [], None, 0

    def close():
        if page is not None:
            f = Path(dest) / f"{stem}-{len(done) + 1}.png"
            page.crop((0, 0, W, y + 20)).save(f)
            done.append(f)
    for title, cells in rows:
        cw = (W - 40 - 16 * (len(cells) - 1)) // len(cells)
        ims = [(c, _fit(p, cw, 760)) for c, p in cells]
        h = 60 + max(p.height for _, p in ims) + 44 + 18
        if page is None or y + h > tall:
            close()
            page, y = Image.new("RGB", (W, max(tall, h) + 40), PAPER), 20
        d = ImageDraw.Draw(page)
        d.text((20, y), title, INK, big)
        x = 20
        for c, p in ims:
            page.paste(p, (x, y + 52))
            d.text((x, y + 58 + p.height), c, FAINT, small)
            x += cw + 16
        y += h
    close()
    return done


def _title(s, n):
    w = s.rows.get(n, {}).get("say") or n.replace("_", " ")
    return w[:1].upper() + w[1:]


def move_preview(pixels, resting_alpha):
    """Mark areas newly uncovered by motion when the scene has no paint for them."""
    import numpy as np

    opened = (resting_alpha >= .99) & (pixels[..., 3] < .99)
    image = _over(pixels, (255, 0, 255))
    if opened.any():
        y, x = np.ogrid[:opened.shape[0], :opened.shape[1]]
        stripe = (x + y) % 18 < 8
        image[opened & stripe] = np.array([201, 125, 49]) / 255
        image[opened & ~stripe] = np.array([61, 52, 47]) / 255
    return image, bool(opened.any())


def sheets(s, dest, clip=True, only=None):
    import numpy as np

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    rows = []
    for t, m in reversed(list(s.things().items())):
        if s.still(t, m) and not any(s.rows[k].get("motion") for k in m) or (only and t not in only):
            continue
        poses = lm.ends(s, t, m)
        c = lm.around(s, m, poses)
        resting = s.stack({}, c)
        resting_alpha = resting[..., 3]
        views = [move_preview(resting, resting_alpha)] + [move_preview(s.stack(v, c, sh), resting_alpha)
                                                         for _, v, sh in poses[1:]]
        cells = [image for image, _ in views]
        if max(int((np.abs(k.astype(float) - cells[0]).max(-1) > .08).sum()) for k in cells[1:]) < 3e-5 * s.w * s.h:
            continue  # it stays behind something in every pose: nothing to look at
        rows.append((_title(s, t), [(w + " · hatched areas need scene paint" if opened else w, _pic(k))
                                    for (w, _, _), (k, opened) in zip(poses, views)]))
    out["move"] = _pages(rows, dest, "move")
    rows = []
    for n in reversed(s.names):
        if only and s.top(n) not in only:
            continue
        p, (x0, y0, x1, y1) = s.pix[n], s.box[n]
        if s.blend[n] != "normal":
            continue
        mean = _straight(p)[p[..., 3] > .5].mean(0) * 255 if (p[..., 3] > .5).any() else np.zeros(3)
        plate = max(PLATES, key=lambda q: np.abs(np.array(q) - mean).sum() + 40 * np.ptp(np.array(q) / 255))
        g = max(8, int(.04 * max(x1 - x0, y1 - y0)))
        q = np.pad(p, ((g, g), (g, g), (0, 0)))
        made = np.pad(s.made(n), g)
        u = _over(q, plate)
        w = _over(q, (255, 255, 255))
        yy, xx = np.mgrid[0:w.shape[0], 0:w.shape[1]]
        bar = ((xx + yy) // max(3, w.shape[1] // 90) % 2 == 0)[..., None]
        k = made[..., None]
        w = np.where(k, np.where(bar, .35 * w + .65 * np.array([.93, .2, .55]), .75 * w + .25 * np.array([.93, .2, .55])), w)
        b = lm.around(s, [n], [("", {}, {})], .25)
        r = s.rest()[b[1]:b[3], b[0]:b[2], :3]
        rows.append((_title(s, n), [("In the picture", _pic(r)), ("Alone", _pic(u)), ("Striped: never seen, painted", _pic(w))]))
    out["sheet"] = _pages(rows, dest, "sheet")
    if clip:
        out["clip"] = [loop(s, dest)]
    return out


def pose_at(s, t):
    """Everything moves at once; t runs 0..1 and the last picture joins the first."""
    values, shift = {}, {}
    for i, n in enumerate(s.movers()):
        m = s.rows[n]["motion"]
        lo, hi = m["range"]
        if hi - lo >= 360 and m["kind"] in ("turn", "swing"):
            values[n] = lo + (360.0 * t) % 360
        else:
            w = math.sin(2 * math.pi * t)
            rest = min(hi, max(lo, 0.0))
            values[n] = rest + abs(w) * ((hi if w >= 0 else lo) - rest)
    for i, (g, m) in enumerate(s.things().items()):
        if not s.still(g, m) and not s.joints(m):
            shift[g] = (lm.FREE * s.w * math.sin(2 * math.pi * t) * (1 if i % 2 else -1), 0)
    return values, shift


def loop(s, dest, seconds=4, fps=20, width=960):
    import cv2
    import numpy as np

    n = seconds * fps
    k = min(1, width / s.w)
    size = (int(s.w * k) // 2 * 2, int(s.h * k) // 2 * 2)
    f = Path(dest) / "move.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-nostdin", "-v", "error", "-threads", "2", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                          "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-b:v", "5M", str(f)], stdin=subprocess.PIPE)
    fixed = []  # scenery below everything that moves is laid once
    movers = {n for n in s.movers() if any(s.rows[n]["motion"]["range"])}
    free = {g for g, members in s.things().items() if not s.still(g, members) and not s.joints(members)}
    for q in s.names:
        if movers.intersection(s.chain(q)) or s.top(q) in free or s.blend[q] != "normal" or s.rows[q].get("role") in ("shadow", "reflection"):
            break
        fixed.append(q)
    full = [0, 0, s.w, s.h]
    base = s.stack({}, full, names=fixed)
    for i in range(n):
        v, sh = pose_at(s, i / n)
        o = s.stack(v, full, sh, names=s.names[len(fixed):], base=base)
        im = cv2.resize(_over(o, (255, 0, 255)), size, interpolation=cv2.INTER_AREA)
        p.stdin.write(np.rint(im.clip(0, 1) * 255).astype(np.uint8).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg could not write move.mp4")
    return f


def add_parser(sub):
    p = sub.add_parser("layermove", help="move every part of a split picture: sheets, clip and numbers")
    p.add_argument("layerset", help="layerset.json or its folder")
    p.add_argument("--out", required=True, help="new folder for sheets, clip and numbers.json")
    p.add_argument("--joints", help="small json with joints and groups the file lacks")
    p.add_argument("--source", help="the picture, when it does not lie beside the layers")
    p.add_argument("--truth", help="folder of a known scene to score against")
    p.add_argument("--no-clip", action="store_true")
    p.add_argument("--numbers-only", action="store_true")
    p.add_argument("--limits", type=json.loads, help='JSON object: threshold overrides, null disables a check')
    return p


def command(args):
    s = lm.read(args.layerset, args.joints, args.source)
    from owned_paths import empty_folder
    out = Path(args.out)
    empty_folder(out)
    rows = numbers(s, limits=getattr(args, "limits", None))
    import layer_fields

    carried = layer_fields.inventory(s.layerset)
    found = findings(s, rows)
    doc = {"layers": len(s.names), "moving": len(s.movers()), "numbers": rows, "findings": found, "not_measured": found.not_measured}
    if carried:
        doc["fields"] = carried
    if args.truth:
        import sys

        from paths import code_root

        sys.path.insert(0, str(code_root / "eval/artpipe/blocks/layertruth"))
        import score
        doc["truth"] = {**score.compare(s, lm.read(args.truth), Path(args.truth)), "moved_shadows": score.shadows(s, args.truth)}
    (out / "numbers.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    files = {} if args.numbers_only else sheets(s, out, not args.no_clip)
    return {"ok": True, "out": str(out), "files": {k: [str(f) for f in v] for k, v in files.items()},
            "findings": doc["findings"], "not_measured": doc["not_measured"], **({"truth": doc["truth"]["all"]} if args.truth else {})}

"""Take a limb apart at its joints, but only where two independent signs agree.

`split_limb` gets one whole limb (arm, leg), what a segmenter found inside it and what a pose model says, and returns
pieces that fill the limb exactly. A cut is made only when the segmenter's border, the pose point and the drawn line at
that place support each other; otherwise the pieces stay joined and the answer says why. CPU only, no model.
"""

from __future__ import annotations

FIND = 0.5           # segmenter score of a single find that counts as a sign
FIND_WEAK = 0.25     # a weaker find still helps when both other signs agree
RIVAL = 0.8          # another find of the same single part with this share of the best score leaves the choice open
FIND_FACE = 0.55     # face parts: weaker finds were wrong as often as right
POINT = 0.28         # pose confidence that supports a find
POINT_ALONE = 0.4    # pose confidence that, with a drawn line, makes a cut the segmenter did not see
NEAR = 0.7           # a point supports a cut within this share of the limb's width there
LINE_ABS = 6.0       # colour step (Lab) of a drawn line or colour edge
LINE_RANK = 0.7      # a cut must follow a stronger line than this share of the places along the limb
SCRAP = 0.3          # upper and lower half of a limb: one under this share of the other is a torn-off scrap
CROSS = 3.0          # a cut longer than this many limb widths runs along the limb, not across it
OUTLINE = 10.0       # colour step around a face part, and between it and its surroundings
TIE = 0.2            # two names for the same pixels need this much difference in score
MIN_SIDE = 10        # px; a part whose shorter side is under this is too small to cut


def edges(rgb, r):
    """Colour step per pixel, the strongest within r px, so that a border need not lie exactly on its line."""
    import layer_own
    import numpy as np
    from scipy import ndimage

    lab = layer_own.to_lab(rgb)
    s = max(0.8, r / 4)
    step = np.zeros(lab.shape[:2], np.float32)
    for c in range(3):
        step += ndimage.gaussian_gradient_magnitude(lab[..., c], s) ** 2
    return ndimage.maximum_filter(np.sqrt(step) * s * 2.5, size=2 * max(1, r // 2) + 1)


def along(limb, start):
    """Distance of every limb pixel from `start` (x, y) inside the limb, in px; inf where it cannot be reached."""
    import cv2
    import numpy as np

    ys, xs = np.nonzero(limb)
    k = int(np.argmin((ys - start[1]) ** 2 + (xs - start[0]) ** 2))
    y0, x0, y1, x1 = ys.min(), xs.min(), ys.max() + 1, xs.max() + 1
    box = limb[y0:y1, x0:x1]
    # Coarse grid: the distance only orders places along the limb.
    f = max(1, int(np.ceil(max(box.shape) / 160)))
    h, w = -(-box.shape[0] // f), -(-box.shape[1] // f)
    small = cv2.resize(box.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA if f == 1 else cv2.INTER_NEAREST) > 0
    sy, sx = min(h - 1, (ys[k] - y0) // f), min(w - 1, (xs[k] - x0) // f)
    small[sy, sx] = True
    dist = np.full((h, w), np.inf)
    import heapq
    dist[sy, sx] = 0
    todo = [(0.0, int(sy), int(sx))]
    steps = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1), (-1, -1, 2 ** .5), (-1, 1, 2 ** .5), (1, -1, 2 ** .5), (1, 1, 2 ** .5)]
    while todo:
        d, y, x = heapq.heappop(todo)
        if d > dist[y, x]:
            continue
        for dy, dx, c in steps:
            a, b = y + dy, x + dx
            if 0 <= a < h and 0 <= b < w and small[a, b] and d + c < dist[a, b]:
                dist[a, b] = d + c
                heapq.heappush(todo, (d + c, a, b))
    full = cv2.resize(np.where(np.isfinite(dist), dist, -1).astype(np.float32), (box.shape[1], box.shape[0]), interpolation=cv2.INTER_NEAREST) * f
    out = np.full(limb.shape, np.inf, np.float32)
    out[y0:y1, x0:x1] = np.where(box & (full >= 0), full, np.inf)
    return out


def border(piece, limb):
    """Limb pixels of `piece` that touch the rest of the limb."""
    from scipy import ndimage
    import numpy as np
    return piece & ndimage.binary_dilation(limb & ~piece, np.ones((3, 3), bool))


def width_at(limb, way, at, step):
    """Width of the limb where its distance from the root is `at`."""
    import numpy as np
    band = np.isfinite(way) & (np.abs(way - at) <= step)
    return float(band.sum()) / (2 * step) if band.any() else 0.0


def line_strength(edge, cut):
    """Colour step that two thirds of the cut reach: a line that is drawn only half way is no border."""
    import numpy as np
    return float(np.quantile(edge[cut], 1 / 3)) if cut.any() else 0.0


def line_rank(edge, limb, way, value):
    """Share of the places along the limb where a cut straight across meets a weaker line than `value`."""
    import numpy as np
    ok = np.isfinite(way) & limb
    top = way[ok].max()
    step = max(2.0, top / 60)
    k = (way[ok] / step).astype(int)
    e = edge[ok]
    got = [np.quantile(e[k == i], 1 / 3) for i in range(1, k.max()) if (k == i).sum() >= 4]
    return float(np.mean([g < value for g in got])) if got else 0.0


def _share_out(a, b, limb):
    """Give every limb pixel to the nearer of the two cores."""
    import numpy as np
    from scipy import ndimage
    iy, ix = ndimage.distance_transform_edt(~(a | b), return_distances=False, return_indices=True)
    return limb & a[iy, ix]


def _clean(piece, limb, r):
    """`piece` without the rims a loose mask leaves around it, or None when one side has no body of its own."""
    import numpy as np
    from scipy import ndimage
    import part_own

    a, b = part_own._open(piece & limb, r), part_own._open(limb & ~piece, r)
    for m in (a, b):                                  # one body each
        lab, n = ndimage.label(m)
        if n > 1:
            size = np.bincount(lab.ravel())
            size[0] = 0
            m &= lab == size.argmax()
    if min(a.sum(), b.sum()) < 0.03 * limb.sum():
        return None
    return _share_out(a, b, limb)


def _one_body(beyond, limb):
    """Give loose fragments on either side of a cut to the side they touch."""
    import numpy as np
    from scipy import ndimage
    beyond = beyond.copy()
    for take in (True, False):
        mine = beyond if take else limb & ~beyond
        lab, n = ndimage.label(mine)
        if n > 1:
            size = np.bincount(lab.ravel())
            size[0] = 0
            for k in range(1, n + 1):
                m = lab == k
                if k != size.argmax() and (ndimage.binary_dilation(m) & limb & ~mine).any():
                    beyond[m] = not take
    return beyond


def _size(mask):
    """Shorter side of the smallest turned box around the mask, px."""
    import cv2
    import numpy as np
    ys, xs = np.nonzero(mask)
    return min(cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))[1]) + 1


def _measure(distal, limb, way, edge, points):
    """Facts about the cut in front of `distal`; points: [(x, y, confidence)] of the joint."""
    import numpy as np
    cut = border(distal, limb) | border(limb & ~distal, limb)
    reach = way[cut & np.isfinite(way)]
    if not len(reach):
        return None
    top = float(way[np.isfinite(way)].max())
    at = float(np.median(reach))
    width = max(1.0, width_at(limb, way, at, max(2.0, top / 60)))
    ys, xs = np.nonzero(cut)
    cy, cx = ys.mean(), xs.mean()
    strength = line_strength(edge, cut)
    near = [round(float(np.hypot(x - cx, y - cy)) / width, 2) for x, y, c in points if c >= POINT]
    return {"at": round(at / top, 2), "crossing": round(float(cut.sum()) / 2 / width, 2), "line": round(strength, 1),
            "line_rank": round(line_rank(edge, limb, way, strength), 2), "point": min(near) if near else None,
            "width_px": round(width)}


def _drawn(f):
    return f["line"] >= LINE_ABS and f["line_rank"] >= LINE_RANK


def cut_end(limb, way, edge, finds, joint, tips, r):
    """The hand, paw or foot at the free end. finds: [(mask, score, other finder...)]; joint, tips: [(x, y, confidence)] of the wrist or
    ankle, and of points that lie in the part itself. Returns (mask or None, facts with `status` and `why`)."""
    import numpy as np

    # A second finder's own name for the same place counts as a sign and carries a weak first find.
    good = [(m & limb, s, more) for m, s, *more in finds if s >= FIND or more and s >= FIND_WEAK]
    if not good:
        best = max((f[1] for f in finds), default=0)
        return None, {"status": "unsure" if finds else "not_found", "find": round(best, 2) or None,
                      "why": "the finder is not sure of it" if finds else "the finder saw none"}
    good.sort(key=lambda g: -g[1])
    piece, score, others = good[0]
    facts = {"find": round(score, 2)}
    rivals = [f[0] & limb for f in finds if f[1] >= RIVAL * score]        # a foot in two pieces scores low on both
    apart = sum(m.any() and (piece & m).sum() < 0.5 * m.sum() for m in rivals)
    if apart:
        return None, {**facts, "status": "unsure", "why": f"{apart + 1} finds where there can be one"}
    if _size(piece) < MIN_SIDE:
        return None, {**facts, "status": "too_small", "why": f"{_size(piece):.0f} px across"}
    piece = _clean(piece, limb, max(1, min(r, int(_size(piece) / 8))))
    if piece is None:
        return None, {**facts, "status": "joined", "why": "the find covers the whole limb"}
    rest = limb & ~piece
    if np.median(way[piece & np.isfinite(way)]) <= np.median(way[rest & np.isfinite(way)]):
        return None, {**facts, "status": "unsure", "why": "it is not at the free end"}
    m = _measure(piece, limb, way, edge, joint)
    facts.update(m)
    near = part_near(piece, tips, r)
    signs = ["finder", *others] + (["point"] if near or (m["point"] is not None and m["point"] <= 1) else []) + (["line"] if _drawn(m) else [])
    facts["signs"] = signs
    if len(signs) < 2:
        return None, {**facts, "status": "unsure", "why": "only the finder sees it"}
    return piece, {**facts, "status": "found"}


def part_near(mask, points, r):
    """True when a sure point lies in the mask or within r px of it."""
    import layer_own
    big = layer_own.grow(mask, r)
    h, w = mask.shape
    return any(c >= POINT and 0 <= y < h and 0 <= x < w and big[int(y), int(x)] for x, y, c in points)


def cut_middle(rgb, limb, end, way, edge, uppers, lowers, joint, r, *, pose_joint=True):
    """The elbow or knee. uppers, lowers: finds [(mask, score)] on either side; end: mask beyond the wrist or None.
    pose_joint: false where the pose model marks no true elbow or knee (animals); the finder must then be sure itself.
    Returns (mask of everything beyond the joint or None, facts)."""
    import cv2
    import numpy as np

    tried = []
    none = np.zeros(limb.shape, bool)
    end = none if end is None else end

    def scrap(beyond):
        halves = sorted((int((limb & ~beyond).sum()), int((beyond & ~end).sum())))
        return halves[0] < SCRAP * halves[1]

    for finds, distal in ((uppers, False), (lowers, True)):
        for m, score in finds:
            if score < (FIND_WEAK if pose_joint else FIND):
                continue
            piece = _clean((m | end) if distal else (m & ~end), limb, r)
            if piece is None:
                continue
            beyond = piece if distal else limb & ~piece
            if np.median(way[beyond & np.isfinite(way)]) <= np.median(way[limb & ~beyond & np.isfinite(way)]):
                continue
            f = _measure(beyond, limb, way, edge, joint)
            if f is None or f["crossing"] > CROSS or not (beyond & ~end).sum() >= 0.05 * limb.sum():
                continue
            f["find"] = round(score, 2)
            near, far = f["point"] is not None and f["point"] <= NEAR, f["point"] is not None and f["point"] > NEAR
            f["signs"] = (["finder"] if score >= FIND else ["finder, weak"]) + (["point"] if near else []) + (["line"] if _drawn(f) else [])
            if far:
                f["why"] = "the finder's border is away from the joint"
            elif scrap(beyond):
                f["why"] = "one half would be only a scrap"
            elif score >= FIND and (near or _drawn(f)) or near and _drawn(f):
                tried.append((True, len(f["signs"]), score, beyond, f))
                continue
            else:
                f["why"] = "only one sign"
            tried.append((False, len(f["signs"]), score, None, f))
    sure = [t for t in tried if t[0]]
    if sure:
        best = max(sure, key=lambda t: (t[1], t[2]))
        return _one_body(best[3], limb), {**best[4], "status": "found"}
    points = [p for p in joint if p[2] >= POINT_ALONE]
    if points and pose_joint:
        x, y, c = max(points, key=lambda p: p[2])
        ys, xs = np.nonzero(limb & np.isfinite(way))
        k = int(np.argmin((ys - y) ** 2 + (xs - x) ** 2))
        at = float(way[ys[k], xs[k]])
        width = width_at(limb, way, at, max(2.0, float(way[np.isfinite(way)].max()) / 60))
        # Between a sure upper and a sure lower core the cut settles on the strongest line.
        seeds = np.ones(limb.shape, np.int32)
        seeds[limb] = 0
        seeds[limb & (way < at - 0.4 * width)] = 2
        seeds[limb & np.isfinite(way) & (way > at + 0.4 * width)] = 3
        if (seeds == 2).sum() >= 0.05 * limb.sum() and (seeds == 3).sum() >= 0.05 * limb.sum():
            flood = cv2.watershed(np.ascontiguousarray(rgb[..., :3]), seeds.copy())
            beyond = _share_out(flood == 3, flood == 2, limb)
            f = _measure(beyond, limb, way, edge, joint)
            if f:
                f["signs"] = ["point"] + (["line"] if _drawn(f) else [])
                if scrap(beyond):
                    f["why"] = "one half would be only a scrap"
                elif _drawn(f) and f["crossing"] <= CROSS and f["point"] <= NEAR:
                    return _one_body(beyond, limb), {**f, "status": "found"}
                tried.append((False, 1, 0, None, {"why": "a joint point but no line to cut along", **f}))
    if tried:
        return None, {**max(tried, key=lambda t: (t[1], t[2]))[4], "status": "unsure"}
    return None, {"status": "joined", "why": "no border and no sure joint point"}


def face_part(rgb, find, score, points):
    """Facts about one find on the head: `status` found, unsure or too_small. points: pose points that belong in it."""
    import layer_own
    import numpy as np

    side = _size(find)
    facts = {"find": round(float(score), 2), "side_px": round(float(side))}
    if side < MIN_SIDE:
        return {**facts, "status": "too_small", "why": f"{side:.0f} px across"}
    if score < FIND_FACE:
        return {**facts, "status": "unsure", "why": "the finder is not sure of it"}
    r = max(1, round(0.08 * side))
    lab = layer_own.to_lab(rgb)
    ring = layer_own.grow(find, 2 * r + 1) & ~layer_own.grow(find, r)
    from scipy import ndimage
    facts["line"] = round(line_strength(edges(rgb, max(2, r)), find & ~ndimage.binary_erosion(find)), 1)
    facts["step"] = round(float(np.linalg.norm(np.median(lab[find], 0) - np.median(lab[ring], 0))), 1) if ring.any() else 0.0
    facts["signs"] = (["finder"] + (["point"] if part_near(find, points, 3) else [])
                      + (["line"] if min(facts["line"], facts["step"]) >= OUTLINE else []))
    if len(facts["signs"]) < 2:
        return {**facts, "status": "unsure", "why": "only the finder sees it"}
    return {**facts, "status": "found"}


def one_name(finds):
    """Mark finds that share their pixels with another name: the surer name stays when it leads by `TIE`, else neither.
    finds: [{"name", "mask", "score"}]; returns {index: reason} of the ones to drop."""
    drop = {}
    for i, a in enumerate(finds):
        for j, b in enumerate(finds):
            if i == j or a["name"] == b["name"]:
                continue
            both = (a["mask"] & b["mask"]).sum()
            if both > 0.5 * max(a["mask"].sum(), b["mask"].sum()) and a["score"] < b["score"] + TIE:
                drop[i] = f"the same pixels also pass for {b['name']}"
    return drop


def fingers_by_points(rgb, hand, points, r):
    """Cut fingers along the pose model's finger chains, where a gap or a drawn line on both sides confirms them.
    points: {"index_1": (x, y, confidence), ...} of this hand. Returns ([(finger, mask, facts)], {finger: reason})."""
    import cv2
    import numpy as np
    from scipy import ndimage

    names = ("thumb", "index", "middle", "ring", "pinky")
    chain = {f: [points.get(f"{f}_{j}") for j in range(1, 5)] for f in names}
    refused = {f: "no sure points along it" for f in names}
    sure = [f for f in names if all(p and p[2] >= POINT for p in chain[f]) and all(part_near(hand, [p], r) for p in chain[f][1:])]
    if not sure:
        return [], refused
    # Every pixel goes to the nearest bone; the palm is the bones from the wrist to the knuckles.
    ys, xs = np.nonzero(hand)
    at = np.column_stack([xs, ys]).astype(float)

    def reach(a, b):
        a, b = np.array(a[:2], float), np.array(b[:2], float)
        t = np.clip(((at - a) @ (b - a)) / max(1e-6, float((b - a) @ (b - a))), 0, 1)
        return np.hypot(*(at - a - t[:, None] * (b - a)).T)
    wrist = points.get("hand_wrist") or points.get("wrist")
    knuckles = [chain[f][0] for f in names if chain[f][0] and chain[f][0][2] >= POINT]
    if wrist is None or len(knuckles) < 2:
        return [], refused
    palm = np.min([reach(wrist, k) for k in knuckles], axis=0)
    others = [np.min([reach(chain[f][j], chain[f][j + 1]) for j in range(3)], axis=0) for f in sure]
    pick = np.argmin([palm, *others], axis=0)
    label = np.zeros(hand.shape, np.int32)
    label[ys, xs] = pick + 1
    seeds = np.ones(hand.shape, np.int32)
    seeds[hand] = 0
    for k in range(1, len(sure) + 2):
        m = label == k
        d = ndimage.distance_transform_edt(label == k)
        seeds[m & (d >= 0.5 * d.max())] = k + 1
    flood = cv2.watershed(np.ascontiguousarray(rgb[..., :3]), seeds)
    iy, ix = ndimage.distance_transform_edt(flood <= 1, return_distances=False, return_indices=True)
    flood = np.where(hand, flood[iy, ix], 0)
    edge, got = edges(rgb, max(2, r)), []
    for k, f in enumerate(sure, 3):
        m = flood == k
        lab, n = ndimage.label(m)
        if n > 1:
            m = lab == np.bincount(lab.ravel())[1:].argmax() + 1
        if not m.any():
            continue
        across = _size(m)
        if across < MIN_SIDE:
            refused[f] = f"{across:.0f} px across"
            continue
        # The base meets the palm without a line; the sides must have one, or a gap.
        sides = m & ndimage.binary_dilation((flood > 2) & ~m, np.ones((3, 3), bool))
        drawn = float((edge[sides] >= LINE_ABS * 2).mean()) if sides.any() else 1.0
        if drawn < 2 / 3:
            refused[f] = "no line between it and the next finger"
            continue
        del refused[f]
        got.append((f, m, {"signs": ["point", "line" if sides.any() else "gap"], "side_px": round(float(across))}))
    return got, refused

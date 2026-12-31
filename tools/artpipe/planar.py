"""Shared-edge ("planar") tracing of a label map.

Every boundary between two labels (or a label and transparency) is extracted once from the pixel-edge
grid, split at junctions (points where three labels meet, or a diagonal checkerboard), fitted once, and
reused, reversed, by the region on the other side. Neighbouring shapes therefore share their outline
exactly: there are no gaps or slivers between them whatever the fit tolerance.

Layering:
    cutout   every connected region is one path with its holes; nothing overlaps.
    stacked  holes that show another colour are dropped, so a region also paints under the shapes it
             encloses, and regions are drawn outermost first. Holes that show transparency stay holes.
             With `under` a region also runs that far below every neighbour drawn after it. Two outlines
             that only meet leave half a pixel of the page between them in every renderer that smooths edges.
"""

from __future__ import annotations

import numpy as np

# Direction codes: 0 east, 1 south, 2 west, 3 north (y grows downwards).
_DX = (1, 0, -1, 0)
_DY = (0, 1, 0, -1)


def _directed_edges(lab: np.ndarray):
    """Boundary edges with the region on their left: arrays (label, x, y, dir) of each edge's start point."""
    h, w = lab.shape
    P = np.full((h + 2, w + 2), -1, np.int64)
    P[1:-1, 1:-1] = lab
    out = []
    # Horizontal edges from lattice (x, y) to (x + 1, y): pixel above is P[y, x + 1], below is P[y + 1, x + 1].
    above, below = P[0:h + 1, 1:w + 1], P[1:h + 2, 1:w + 1]
    ys, xs = np.nonzero(above != below)
    a, b = above[ys, xs], below[ys, xs]
    m = a >= 0
    out.append((a[m], xs[m], ys[m], np.zeros(m.sum(), np.int64)))           # east, above on left
    m = b >= 0
    out.append((b[m], xs[m] + 1, ys[m], np.full(m.sum(), 2, np.int64)))     # west, below on left
    # Vertical edges from (x, y) to (x, y + 1): left pixel P[y + 1, x], right pixel P[y + 1, x + 1].
    left, right = P[1:h + 1, 0:w + 1], P[1:h + 1, 1:w + 2]
    ys, xs = np.nonzero(left != right)
    l_, r_ = left[ys, xs], right[ys, xs]
    m = r_ >= 0
    out.append((r_[m], xs[m], ys[m], np.ones(m.sum(), np.int64)))            # south, right on left
    m = l_ >= 0
    out.append((l_[m], xs[m], ys[m] + 1, np.full(m.sum(), 3, np.int64)))    # north, left on left
    return [np.concatenate([o[i] for o in out]) for i in range(4)]


def _junctions(lab: np.ndarray) -> np.ndarray:
    """(h + 1, w + 1) bool: lattice points where 3+ labels meet or two labels touch only diagonally."""
    h, w = lab.shape
    P = np.full((h + 2, w + 2), -1, np.int64)
    P[1:-1, 1:-1] = lab
    a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, :-1], P[1:, 1:]  # NW, NE, SW, SE around each lattice point
    distinct = 1 + (b != a).astype(int) + ((c != a) & (c != b)).astype(int) + ((d != a) & (d != b) & (d != c)).astype(int)
    checker = (a == d) & (b == c) & (a != b)
    return (distinct >= 3) | checker


def trace_loops(lab: np.ndarray):
    """Closed boundary loops of every label region, region on the left: list of (label, points (n, 2) int)."""
    labs, xs, ys, ds = _directed_edges(lab)
    n = len(labs)
    if n == 0:
        return []
    W = lab.shape[1] + 1
    start_key = labs * ((lab.shape[0] + 1) * W) + ys * W + xs
    order = np.argsort(start_key, kind="stable")
    sorted_keys = start_key[order]
    ex, ey = xs + np.take(_DX, ds), ys + np.take(_DY, ds)
    end_key = labs * ((lab.shape[0] + 1) * W) + ey * W + ex
    lo = np.searchsorted(sorted_keys, end_key, side="left")
    hi = np.searchsorted(sorted_keys, end_key, side="right")
    nxt = np.empty(n, np.int64)
    for i in range(n):
        if hi[i] - lo[i] == 1:
            nxt[i] = order[lo[i]]
            continue
        # Two continuations (diagonal touch): turn left, so diagonal neighbours stay separate regions.
        cands = order[lo[i]:hi[i]]
        want = (ds[i] + 3) % 4
        pick = [c for c in cands if ds[c] == want]
        nxt[i] = pick[0] if pick else cands[0]
    seen = np.zeros(n, bool)
    loops = []
    for i in range(n):
        if seen[i]:
            continue
        pts = []
        j = i
        while not seen[j]:
            seen[j] = True
            pts.append((xs[j], ys[j]))
            j = nxt[j]
        loops.append((int(labs[i]), np.asarray(pts, np.int64)))
    return loops


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0].astype(float), pts[:, 1].astype(float)
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


TURN = .87              # cosine of the turn above which an edge has a corner where three colours meet
CORNER_REACH_PX = 1.75  # source px along the outline over which corner angles are measured (measured)


def _fit_chain(pts: np.ndarray, closed: bool, curve_mode: str, tol: float, corner_deg: float, scale: float = 1.0):
    """Fit one canonical chain of lattice points. Returns (start point, [("L", p) | ("C", c1, c2, p)])."""
    import cv2
    import vectorise

    P = pts.astype(float)
    # Outlines too short to measure a direction on (under four corner reaches closed, two open) stay exact.
    tiny = (len(P) - (0 if closed else 1)) < (4 if closed else 2) * CORNER_REACH_PX * scale
    if curve_mode == "pixel" or tol <= 0 or tiny:
        # Exact pixel edges: keep only direction changes.
        Q = P if not closed else np.vstack([P, P[:1]])
        d = np.diff(Q, axis=0)
        keep = np.ones(len(Q), bool)
        keep[1:-1] = np.any(d[1:] != d[:-1], axis=1)
        Q = Q[keep]
        if closed:
            Q = Q[:-1]
            if len(Q) > 2:
                d0 = Q[0] - Q[-1]
                d1 = Q[1] - Q[0]
                if d0[0] * d1[1] - d0[1] * d1[0] == 0:
                    Q = Q[1:]
            return Q[0], [("L", q) for q in Q[1:]] + [("L", Q[0])]
        return Q[0], [("L", q) for q in Q[1:]]
    # Edge midpoints follow the boundary a staircase quantises; chain ends (junctions) stay exact. Sharp
    # corners found on the midpoints move out to the lattice point the pixel outline turns at.
    Q = P if not closed else np.vstack([P, P[:1]])
    mids = (Q[:-1] + Q[1:]) / 2.0
    T = mids if closed else np.vstack([P[:1], mids, P[-1:]])
    # Each midpoint's alternatives for a sharp corner: the two lattice ends of its edge.
    ends = np.stack([Q[:-1], Q[1:]], axis=1)
    snap = ends if closed else np.concatenate([np.stack([P[:1], P[:1]], axis=1), ends, np.stack([P[-1:], P[-1:]], axis=1)])
    if curve_mode == "polygon":
        if closed:
            S = cv2.approxPolyDP(T.astype(np.float32).reshape(-1, 1, 2), float(tol), True).reshape(-1, 2).astype(float)
            if len(S) < 3:
                S = T
            return S[0], [("L", s) for s in S[1:]] + [("L", S[0])]
        S = cv2.approxPolyDP(T.astype(np.float32).reshape(-1, 1, 2), float(tol), False).reshape(-1, 2).astype(float)
        S[0], S[-1] = T[0], T[-1]
        return S[0], [("L", s) for s in S[1:]]
    segs = vectorise.fit_points(T, closed=closed, tolerance=tol, corner_deg=corner_deg, snap=snap,
                                reach=max(CORNER_REACH_PX * scale, 3.0 * tol))
    start = T[0] if not closed else segs[-1][-1]
    return start, segs


def _reverse(start, segs):
    pts = [start] + [s[-1] for s in segs]
    out = []
    for k in range(len(segs) - 1, -1, -1):
        s = segs[k]
        if s[0] == "C":
            out.append(("C", s[2], s[1], pts[k]))
        else:
            out.append(("L", pts[k]))
    return pts[-1], out


def planar_paths(lab: np.ndarray, *, scale: float = 1.0, curve_mode: str = "spline", tolerance: float = 0.35,
                 corner_deg: float = 135.0, layering: str = "stacked", precision: int = 2, under: float = 0.0):
    """Trace a label map (-1 transparent) into [(label, d)] in draw order, coordinates divided by scale."""
    from scipy import ndimage

    lab = np.asarray(lab, np.int64)
    h, w = lab.shape
    J = _junctions(lab)
    tol = float(tolerance) * scale
    cache: dict = {}

    def fmt(v):
        s = f"{float(v) / scale:.{precision}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s

    def p2s(p):
        return f"{fmt(p[0])},{fmt(p[1])}"

    def chain_segs(pts, closed):
        if closed:
            # Canonical loop: start at the smallest point, walk towards the smaller neighbour.
            k = int(np.lexsort((pts[:, 1], pts[:, 0]))[0])
            fwd = np.roll(pts, -k, axis=0)
            bwd = np.roll(fwd[::-1], 1, axis=0)
            forward = tuple(fwd[1]) <= tuple(bwd[1])
            canon = fwd if forward else bwd
        else:
            forward = tuple(pts[0]) + tuple(pts[1]) <= tuple(pts[-1]) + tuple(pts[-2])
            canon = pts if forward else pts[::-1]
        key = (closed, canon.tobytes())
        if key not in cache:
            cache[key] = _fit_chain(canon, closed, curve_mode, tol, corner_deg, scale)
        start, segs = cache[key]
        return (start, segs) if forward else _reverse(start, segs)

    def loop_d(pts):
        jidx = np.nonzero(J[pts[:, 1], pts[:, 0]])[0]
        if len(jidx) == 0:
            start, segs = chain_segs(pts, True)
            parts = [f"M{p2s(start)}"]
        else:
            r = np.roll(pts, -int(jidx[0]), axis=0)
            jr = list((jidx - jidx[0]) % len(pts)) + [len(pts)]
            rc = np.vstack([r, r[:1]])
            parts = [f"M{p2s(rc[0])}"]
            segs = []
            for a, b in zip(jr[:-1], jr[1:]):
                segs += chain_segs(rc[a:b + 1], False)[1]
        for s in segs:
            parts.append(("C" + " ".join(p2s(q) for q in s[1:])) if s[0] == "C" else f"L{p2s(s[1])}")
        return " ".join(parts) + " Z"

    def under_d(pts, m, later, top):
        """One loop of a region that runs below later ones: its visible stretches are fitted on their own."""
        nxt = np.roll(pts, -1, axis=0)
        dx, dy = (nxt - pts).T
        # The pixel on the right of each edge (outside the region): hidden edges have a later region there.
        ox = pts[:, 0] + np.select([dx > 0, dy > 0, dx < 0], [0, -1, -1], 0)
        oy = pts[:, 1] + np.select([dx > 0, dy > 0, dx < 0], [0, 0, -1], -1)
        inside = (ox >= 0) & (oy >= 0) & (ox < m.shape[1]) & (oy < m.shape[0])
        hidden = np.zeros(len(pts), bool)
        hidden[inside] = later[oy[inside], ox[inside]]
        P = pts + top
        # Where a visible edge turns at a point where three colours meet, it starts anew: the fit would round the corner.
        n = max(2, round(max(CORNER_REACH_PX * scale, 3 * tol)))
        come, go = P - np.roll(P, n, axis=0), np.roll(P, -n, axis=0) - P
        turns = (come * go).sum(1) < TURN * np.linalg.norm(come, axis=1) * np.linalg.norm(go, axis=1)
        cuts = np.flatnonzero((hidden != np.roll(hidden, 1)) | (J[P[:, 1], P[:, 0]].astype(bool) & ~hidden & turns))
        if not len(cuts):
            start, segs = chain_segs(P, True)
            parts = [f"M{p2s(start)}"]
        else:
            r = np.roll(P, -int(cuts[0]), axis=0)
            rc, at = np.vstack([r, r[:1]]), [int(c - cuts[0]) for c in cuts] + [len(P)]
            parts, segs = [f"M{p2s(rc[0])}"], []
            for a, b in zip(at[:-1], at[1:]):
                segs += chain_segs(rc[a:b + 1], False)[1]
        for q in segs:
            parts.append(("C" + " ".join(p2s(v) for v in q[1:])) if q[0] == "C" else f"L{p2s(q[1])}")
        return " ".join(parts) + " Z"

    loops = trace_loops(lab)
    # Group loops by connected region (4-connected, matching the left turn at diagonal touches).
    comp = np.full((h, w), -1, np.int64)
    n_comp = 0
    comp_label = []
    for v in np.unique(lab):
        if v < 0:
            continue
        cl, n = ndimage.label(lab == v)
        comp[cl > 0] = cl[cl > 0] - 1 + n_comp
        comp_label += [int(v)] * n
        n_comp += n
    outer: dict = {}
    holes: dict = {}
    for v, pts in loops:
        x, y, = pts[0]
        nx, ny = pts[1] if len(pts) > 1 else pts[0]
        d = (int(np.sign(nx - x)), int(np.sign(ny - y)))
        # Pixel on the left of the first edge (region) and on its right (outside or hole).
        left = {(1, 0): (x, y - 1), (0, 1): (x, y), (-1, 0): (x - 1, y), (0, -1): (x - 1, y - 1)}[d]
        right = {(1, 0): (x, y), (0, 1): (x - 1, y), (-1, 0): (x - 1, y - 1), (0, -1): (x, y - 1)}[d]
        cid = int(comp[left[1], left[0]])
        if _signed_area(pts) < 0:  # region on the left of a y-down loop: outer loops have negative area
            outer.setdefault(cid, []).append(pts)
        else:
            holes.setdefault(cid, []).append((pts, right))

    # Stacked: a hole showing another colour is dropped (the region paints under what it encloses), but
    # transparent areas enclosed in it are cut out again along their own (shared) outlines.
    hole_plan: dict = {}
    filled_area = np.zeros(n_comp, np.int64)
    objs = ndimage.find_objects(comp + 1)
    t_lab, n_t = ndimage.label(lab < 0) if layering == "stacked" else (None, 0)
    t_outer: dict = {}
    if n_t:
        for _v, pts in trace_loops(np.where(lab < 0, 0, -1)):
            if _signed_area(pts) < 0:
                x, y = pts[0]
                nx, ny = pts[1]
                d = (int(np.sign(nx - x)), int(np.sign(ny - y)))
                lx, ly = {(1, 0): (x, y - 1), (0, 1): (x, y), (-1, 0): (x - 1, y), (0, -1): (x - 1, y - 1)}[d]
                t_outer.setdefault(int(t_lab[ly, lx]), []).append(pts)
    for cid, sl in enumerate(objs):
        if sl is None:
            continue
        m = comp[sl] == cid
        filled = ndimage.binary_fill_holes(m)
        filled_area[cid] = int(filled.sum())
        if layering != "stacked" or cid not in holes:
            continue
        hl, _ = ndimage.label(filled & ~m)
        plan = []
        for pts, (rx, ry) in holes[cid]:
            if lab[ry, rx] < 0:
                plan.append(pts)  # the hole shows transparency right at its edge: keep it
                continue
            hid = hl[ry - sl[0].start, rx - sl[1].start]
            inside = np.unique(t_lab[sl][(hl == hid) & (lab[sl] < 0)]) if hid > 0 else []
            for t in inside:
                plan += [q[::-1] for q in t_outer.get(int(t), [])]
        hole_plan[cid] = plan

    order = sorted(range(n_comp), key=lambda c: (-filled_area[c], c)) if layering == "stacked" else range(n_comp)
    out = []
    if layering == "stacked" and under > 0:
        reach = max(1, int(round(under * scale)))
        turn = np.empty(n_comp + 1, np.int64)
        turn[order] = np.arange(n_comp)
        turn[-1] = -1                                   # transparency, never painted under
        drawn = turn[comp]
        for cid in order:
            sl = tuple(slice(max(0, q.start - reach - 1), q.stop + reach + 1) for q in objs[cid])
            own = comp[sl] == cid
            whole, _ = ndimage.label(ndimage.binary_fill_holes(own) & (lab[sl] >= 0))
            m = whole == whole[tuple(np.argwhere(own)[0])]                 # an island in a transparent hole stays alone
            m |= ndimage.binary_dilation(m, iterations=reach) & (drawn[sl] > turn[cid])
            top = np.array([sl[1].start, sl[0].start])
            out.append((comp_label[cid], " ".join(under_d(pts, m, drawn[sl] > turn[cid], top)
                                                  for _v, pts in trace_loops(np.where(m, 0, -1)))))
        return out
    for cid in order:
        if cid not in outer:
            continue
        ds = [loop_d(p) for p in outer[cid]]
        if layering == "stacked":
            ds += [loop_d(p) for p in hole_plan.get(cid, [])]
        else:
            ds += [loop_d(p) for p, _r in holes.get(cid, [])]
        out.append((comp_label[cid], " ".join(ds)))
    return out

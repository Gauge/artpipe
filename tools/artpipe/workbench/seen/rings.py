"""Circles seen at a slant. Each is an ellipse in the picture: its long half is the radius, its short half tells the tilt.

An ellipse here is (x, y, long half, short half, angle of the long half), pixels and radians, y down."""
import numpy as np

from . import edges

BINS = 360          # steps round a ring


def distance(ell, xy):
    """(signed distance to the ellipse, outward normal, place on the circle in radians) of each point, near the ellipse."""
    x, y, a, b, t = ell
    c, s = np.cos(t), np.sin(t)
    d = xy - (x, y)
    u, v = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    gu, gv = u / a**2, v / b**2
    size = np.hypot(gu, gv) + 1e-12
    dist = (u * gu + v * gv - 1) / (2 * size)
    nu, nv = gu / size, gv / size
    return dist, np.stack((nu * c - nv * s, nu * s + nv * c), 1), np.arctan2(v / b, u / a)


def outline(ell, n=360):
    x, y, a, b, t = ell
    p = np.linspace(0, 2 * np.pi, n, endpoint=False)
    u, v = a * np.cos(p), b * np.sin(p)
    return np.stack((x + u * np.cos(t) - v * np.sin(t), y + u * np.sin(t) + v * np.cos(t)), 1)


def tidy(ell):
    x, y, a, b, t = ell
    a, b = abs(a), abs(b)
    if b > a:
        a, b, t = b, a, t + np.pi / 2
    return np.array([x, y, a, b, (t + np.pi / 2) % np.pi - np.pi / 2])


def _moments(p):
    x, y = p[:, 0], p[:, 1]
    d = np.stack((x * x, x * y, y * y, x, y, np.ones(len(x))), 1)
    return d.T @ d / len(x)


def _conics(S):
    """Ellipses of smallest algebraic error for a stack of 6 x 6 sums (Halir and Flusser 1998). NaN where there is none."""
    S1, S2, S3 = S[:, :3, :3], S[:, :3, 3:], S[:, 3:, 3:]
    S3 = S3 + np.eye(3) * 1e-12
    T = -np.linalg.solve(S3, S2.transpose(0, 2, 1))
    M = S1 + S2 @ T
    M = np.stack((M[:, 2] / 2, -M[:, 1], M[:, 0] / 2), 1)
    bad = ~np.isfinite(M).all((1, 2))
    M[bad] = np.eye(3)
    _, vec = np.linalg.eig(M)
    vec = np.real(vec)
    cond = 4 * vec[:, 0] * vec[:, 2] - vec[:, 1] ** 2
    one = np.take_along_axis(vec, cond.argmax(1)[:, None, None], 2)[..., 0]
    full = np.concatenate((one, np.einsum("nij,nj->ni", T, one)), 1)
    full[bad | (cond.max(1) <= 0)] = np.nan
    return full


def _shapes(conic):
    """(n, 5) ellipses from (n, 6) conics."""
    A, B, C, D, E, F = conic.T
    with np.errstate(all="ignore"):
        det = 4 * A * C - B * B
        x, y = (B * E - 2 * C * D) / det, (B * D - 2 * A * E) / det
        F2 = F + (D * x + E * y) / 2
        mean, gap = (A + C) / 2, np.hypot((A - C) / 2, B / 2)
        sign = np.sign(mean)
        l1, l2 = mean - sign * gap, mean + sign * gap       # smaller size first: that is the long half
        a, b = np.sqrt(-F2 / l1), np.sqrt(-F2 / l2)
        t = .5 * np.arctan2(-sign * B, -sign * (A - C))
    return np.stack((x, y, a, b, t), 1)


def fit(xy, weight=None, start=None, rounds=8, scale=None):
    """Ellipse of smallest distance to the points, far points counting less."""
    if start is None:
        mid, size = xy.mean(0), np.abs(xy - xy.mean(0)).max() + 1e-9
        ell = _shapes(_conics(_moments((xy - mid) / size)[None]))[0] * [size, size, size, size, 1]
        ell[:2] += mid
    else:
        ell = np.array(start, float)
    weight = np.ones(len(xy)) if weight is None else weight
    for _ in range(rounds):
        if not np.isfinite(ell).all() or min(ell[2:4]) < 1:
            return None
        d, J = _jacobian(ell, xy)
        s = scale or max(.3, 1.4826 * np.median(np.abs(d)))
        w = weight / (1 + (d / (2.5 * s)) ** 2) ** 2
        H = J.T @ (J * w[:, None])
        step = np.linalg.lstsq(H + np.diag(1e-9 * np.diag(H) + 1e-12), -J.T @ (w * d), rcond=None)[0]
        step[2:4] = np.clip(step[2:4], -.3 * ell[2:4], .3 * ell[2:4])
        ell = tidy(ell + step)
        if np.abs(step[:4]).max() < .005:
            break
    return ell


def _jacobian(ell, xy):
    x, y, a, b, t = ell
    d, n, p = distance(ell, xy)
    c, s = np.cos(t), np.sin(t)
    nu, nv = n[:, 0] * c + n[:, 1] * s, -n[:, 0] * s + n[:, 1] * c
    u, v = a * np.cos(p), b * np.sin(p)
    return d, np.stack((-n[:, 0], -n[:, 1], -np.cos(p) * nu, -np.sin(p) * nv, v * nu - u * nv), 1)


def spread(ell, xy, blocks=36, floor=.25):
    """Covariance of the five numbers. Neighbouring points err together, so whole pieces of the ring vote, not points."""
    d, J = _jacobian(ell, xy)
    p = distance(ell, xy)[2]
    row = ((p + np.pi) / (2 * np.pi) * blocks).astype(int) % blocks
    count = np.bincount(row, minlength=blocks)
    w = 1 / count[row]
    H = np.linalg.pinv(J.T @ (J * w[:, None]) + 1e-12 * np.eye(5))
    used = np.flatnonzero(count)
    g = np.zeros((blocks, 5))
    np.add.at(g, row, J * (w * d)[:, None])
    # A piece may sit on a neighbouring line: add what one shared offset of `floor` pixels would do.
    base = np.zeros((blocks, 5))
    np.add.at(base, row, J * w[:, None])
    free = max(1, len(used) - 5)
    return H @ (g.T @ g * len(used) / free + floor**2 * base.T @ base) @ H


def look(ells, e, tol=None, cosine=.955, free=None, shift=0., run=None):
    """Walk along each ellipse and note where an edge runs along it. A lone crossing or a speck of texture is no edge of
    the ring: only stretches of some length count. Gives the hits (n, BINS), the point numbers and the lengths of the steps."""
    ells = np.atleast_2d(ells).astype(float).copy()
    tol = np.array([tolerance(q) for q in ells]) if tol is None else np.broadcast_to(tol, len(ells))
    ells[:, 2:4] += (np.atleast_1d(shift) * np.ones(len(ells)))[:, None]
    h, w = e["shape"]
    p = np.linspace(-np.pi, np.pi, BINS, endpoint=False) + np.pi / BINS
    a, b, t = ells[:, 2:3], ells[:, 3:4], ells[:, 4:5]
    cp, sp, ct, st = np.cos(p), np.sin(p), np.cos(t), np.sin(t)
    u, v = a * cp, b * sp
    x, y = ells[:, 0:1] + u * ct - v * st, ells[:, 1:2] + u * st + v * ct
    nu, nv = cp / a, sp / b
    size = np.hypot(nu, nv)
    nx, ny = (nu * ct - nv * st) / size, (nu * st + nv * ct) / size
    step = np.hypot(a * sp, b * cp) * 2 * np.pi / BINS
    who, best = np.full(x.shape, -1), np.full(x.shape, 1e9)
    reach = int(np.ceil(tol.max()))
    for k in np.arange(-reach, reach + .5, .5 if reach < 3 else 1.):
        qx, qy = np.rint(x + k * nx).astype(int), np.rint(y + k * ny).astype(int)
        inside = (qx >= 0) & (qy >= 0) & (qx < w) & (qy < h)
        n = np.where(inside, e["at"][np.clip(qy, 0, h - 1), np.clip(qx, 0, w - 1)], -1)
        ok = n >= 0
        if free is not None:
            ok &= free[n]
        far = np.abs((e["xy"][n, 0] - x) * nx + (e["xy"][n, 1] - y) * ny)
        ok &= (far < tol[:, None]) & (np.abs(e["normal"][n, 0] * nx + e["normal"][n, 1] * ny) > cosine) & (far < best)
        who[ok], best[ok] = n[ok], far[ok]
    hit = who >= 0
    full = hit | (np.roll(hit, 1, 1) & np.roll(hit, -1, 1))
    length = step.sum(1)
    least = np.clip(.035 * length, 7, 24) if run is None else np.broadcast_to(run, len(ells))
    flat = np.concatenate((full, np.zeros((len(ells), 1), bool)), 1).ravel()
    start = flat & ~np.r_[False, flat[:-1]]
    group = np.cumsum(start) * flat
    size = np.bincount(group, np.concatenate((step, np.zeros((len(ells), 1))), 1).ravel())
    long = (size[group] >= np.repeat(least, BINS + 1)) & flat
    long = long.reshape(len(ells), BINS + 1)[:, :-1]
    inside = (x > 1) & (y > 1) & (x < w - 2) & (y < h - 2)
    return long, np.where(long & hit, who, -1), step, inside


def judge(ells, e, free=None):
    """For each ellipse: share of the ring with an edge on it, and the share there would be by chance, read on lines beside it."""
    ells = np.atleast_2d(ells)
    tol = np.array([tolerance(q) for q in ells])
    on, who, step, _ = look(ells, e, tol, free=free)
    length = step.sum(1)
    cover = (on * step).sum(1) / length
    sides = []
    for sign in (-1, 1):
        shift = np.maximum(sign * 4.5 * tol, -.6 * ells[:, 3])
        far, _, s, _ = look(ells, e, tol, free=free, shift=shift)
        sides.append((far * s).sum(1) / s.sum(1))
    chance = np.mean(sides, 0)
    gain = (cover - chance) / (1 - chance + 1e-9)
    return {"cover": cover, "chance": chance, "gain": gain, "score": gain * np.sqrt(length), "who": who, "on": on}


def longest_gap(on):
    at = np.flatnonzero(on)
    return 360. if not len(at) else float(np.diff(np.r_[at, at[0] + BINS]).max() - 1) * 360 / BINS


def tolerance(ell):
    return max(1.3, .006 * np.sqrt(ell[2] * ell[3]))


def candidates(e, arcs, limit=420):
    """Ellipses through every long arc and every fitting pair of arcs."""
    h, w = e["shape"]
    size = max(h, w)
    mid = np.array([w, h]) / 2
    rows = [(r, t) for r, t in arcs if abs(t) > .12 and len(r) >= 18]
    rows.sort(key=lambda x: -len(x[0]) * min(1.5, abs(x[1])) ** .5)
    rows = rows[:limit]
    if not rows:
        return np.zeros((0, 5))
    pts = [(e["xy"][r] - mid) / size * 2 for r, _ in rows]
    S = np.array([_moments(p) * len(p) for p in pts])
    probe = np.array([p[np.linspace(0, len(p) - 1, 7).astype(int)] for p in pts])
    # The hollow side of each arc: both arcs of one ellipse have its centre there.
    chord = (pts_mid := np.array([p[len(p) // 2] for p in pts])) - np.array([(p[0] + p[-1]) / 2 for p in pts])
    hollow = -chord / (np.linalg.norm(chord, axis=1, keepdims=True) + 1e-12)
    i, j = np.triu_indices(len(rows))
    strong = np.array([abs(t) for _, t in rows])
    keep = np.where(i == j, strong[i] > .9, strong[i] + strong[j] > .5)
    i, j = i[keep], j[keep]
    out = []
    for lo in range(0, len(i), 40000):
        a, b = i[lo:lo + 40000], j[lo:lo + 40000]
        ell = _shapes(_conics(S[a] + S[b]))
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(ell).all(1) & (ell[:, 2] < 1.6) & (ell[:, 3] * size / 2 > 4) & (ell[:, 3] > .035 * ell[:, 2])
        ok &= (((ell[:, :2] - pts_mid[a]) * hollow[a]).sum(1) > 0) & (((ell[:, :2] - pts_mid[b]) * hollow[b]).sum(1) > 0)
        ell, a, b = ell[ok], a[ok], b[ok]
        if not len(ell):
            continue
        q = np.concatenate((probe[a], probe[b]), 1)
        c, s = np.cos(ell[:, 4])[:, None], np.sin(ell[:, 4])[:, None]
        d = q - ell[:, None, :2]
        u, v = d[..., 0] * c + d[..., 1] * s, d[..., 1] * c - d[..., 0] * s
        A, B = ell[:, 2:3], ell[:, 3:4]
        dist = np.abs((u**2 / A**2 + v**2 / B**2 - 1) / (2 * np.sqrt(u**2 / A**4 + v**2 / B**4) + 1e-9)) * size / 2
        tol = np.maximum(1.5, .008 * np.sqrt(ell[:, 2] * ell[:, 3]) * size / 2)
        good = np.sort(dist, 1)[:, -3] < tol
        length = np.array([len(r) for r, _ in rows])
        own = length[a] + np.where(a == b, 0, length[b])
        around = np.pi * (ell[:, 2] + ell[:, 3]) * size / 2
        out.append(np.column_stack((ell, own / around))[good])
    if not out:
        return np.zeros((0, 5))
    ell = np.concatenate(out)
    ell = ell[np.argsort(-ell[:, 5])]
    found = ell[:, :5] * [size / 2, size / 2, size / 2, size / 2, 1]
    found[:, :2] += mid
    return found[ell[:, 5] > .06]


def same(p, q, slack=1.):
    """Are two ellipses the same line within a few pixels?"""
    gap = slack * max(2., .012 * p[2])
    if abs(p[2] - q[2]) > gap * 2 or abs(p[3] - q[3]) > gap * 2 or np.hypot(*(p[:2] - q[:2])) > gap * 2:
        return False
    return float(np.abs(distance(q, outline(p, 24))[0]).max()) < gap


def points(ell, e, reach, cosine=.93):
    """Numbers of all edge points on the ellipse, once each."""
    who = look(ell, e, reach, cosine)[1][0]
    return np.unique(who[who >= 0])


def improve(ell, e, rounds=6):
    """Pull the ellipse onto the edges round it, with a narrowing reach."""
    for i in range(rounds):
        who = points(ell, e, tolerance(ell) * (3 if i == 0 else 1.7 if i == 1 else 1))
        if len(who) < 12:
            return None
        new = fit(e["xy"][who], None, ell, 4)
        if new is None or new[3] < 3 or new[2] > 2 * max(e["shape"]):
            return None
        done = np.abs(new[:4] - ell[:4]).max() < .01
        ell = new
        if done and i > 1:
            break
    return ell


def rings(e, limit=40, least=.3, tries=4000):
    """Every ring the edges show, best first. Each edge point supports one ring only."""
    arcs = edges.smooth_arcs(e, edges.chains(e))
    seen, kept = set(), []
    for ell in candidates(e, arcs):           # many pairs of arcs give the same ellipse
        g = max(2., .015 * ell[2])
        key = tuple(np.round(np.r_[ell[:4], np.cos(2 * ell[4]) * (ell[2] - ell[3]), np.sin(2 * ell[4]) * (ell[2] - ell[3])] / g).astype(int)) + (int(np.log2(ell[2]) * 2),)
        if key not in seen:
            seen.add(key)
            kept.append(ell)
        if len(kept) >= tries:
            break
    if not kept:
        return []
    kept = np.array(kept)
    j = judge(kept, e)
    order = np.argsort(-j["score"])
    order = order[(j["gain"][order] > .1) & (j["cover"][order] > .5 * least)]
    pool = []
    for i in order[:320]:
        if any(same(kept[i], q) for q in pool):
            continue
        ell = improve(kept[i], e)
        if ell is not None and not any(same(ell, q, .5) for q in pool):
            pool.append(ell)
    free, out, pool = np.ones(len(e["xy"]), bool), [], np.array(pool)
    while len(pool) and len(out) < limit:
        j = judge(pool, e, free)
        ok = (j["cover"] > least) & (j["gain"] > .2)
        if not ok.any():
            break
        pool, score = pool[ok], j["score"][ok]
        best = int(score.argmax())
        out.append(pool[best])
        d, n, _ = distance(pool[best], e["xy"])
        free[(np.abs(d) < 1.6 * tolerance(pool[best])) & (np.abs((n * e["normal"]).sum(1)) > .85)] = False
        pool = np.delete(pool, best, 0)
    return lines_once(out, e)


def side(ell, e):
    """+1 when it is lighter outside the ring, -1 when inside, near 0 when it changes along the way."""
    who = points(ell, e, tolerance(ell))
    return float(np.sign((distance(ell, e["xy"][who])[1] * e["normal"][who]).sum(1)).mean()) if len(who) else 0.


def lines_once(found, e, wide=5.):
    """A line of ink has two edges. Where two rings lie that close and face away from each other, their middle is the ring."""
    sides, out, used, told = [side(q, e) for q in found], [], set(), [describe(q, e) for q in found]
    for i, p in enumerate(found):
        if i in used:
            continue
        for j in range(i + 1, len(found)):
            q = found[j]
            if j in used or sides[i] * sides[j] > -.3 or abs(p[2] - q[2]) > wide or abs(p[3] - q[3]) > wide or np.hypot(*(p[:2] - q[:2])) > wide:
                continue
            gap = distance(q, outline(p, 48))[0]
            if np.abs(gap).max() < wide and (sides[i] > 0) == (gap.mean() > 0) or np.abs(gap).max() < 1.5:
                used.add(j)
                turn = (q[4] - p[4] + np.pi / 2) % np.pi - np.pi / 2
                a, b = told[i], told[j]
                mid = tidy(np.r_[(p[:4] + q[:4]) / 2, p[4] + turn / 2])
                worse = {k: max(a[k], b[k]) for k in ("size_err", "ratio_err", "turn_err", "gap", "chance", "rough", "misfit")}
                out.append({"ellipse": mid, "cov": (a["cov"] + b["cov"]) / 2, "ratio": float(mid[3] / mid[2]), "cover": min(a["cover"], b["cover"]), "side": 0., "ink": True, **worse})
                break
        else:
            out.append({**told[i], "side": sides[i], "ink": False})
    return out


SURE_COVER, SURE_GAIN = .7, .55
SIZE, ANGLE = .03, 3.           # what "sure" promises: 3 percent, 3 degrees
FLAT, WIDE = 2., 50.            # degrees across the picture that an unknown lens may have


def word(error, limit, ring=None, least=SURE_COVER):
    """How sure a number is: its own spread, and how much of the ring is really there."""
    if ring is None:
        return "sure" if error < limit else "likely" if error < 3 * limit else "not sure"
    gain = (ring["cover"] - ring["chance"]) / (1 - ring["chance"] + 1e-9)
    size = np.sqrt(ring["ellipse"][2] * ring["ellipse"][3])
    whole = ring["cover"] >= least and gain >= SURE_GAIN and ring["chance"] < .3 and ring["gap"] < 100
    # the outline of a thick disc is half its front rim and half its back rim: nearly an ellipse, a little off all along, and open where they meet
    two_rims = ring["misfit"] > .5 and ring["cover"] < .92
    thick_wire = ring.get("wire", 0) > .07 * ring["ellipse"][2]             # may as well be a flat band seen at a slant
    if error < limit and whole and not two_rims and not thick_wire and size > 38 and ring["ratio"] > .12 and ring["misfit"] < .012 * size and not ring.get("doubt"):
        return "sure"
    return "likely" if error < 3 * limit and ring["cover"] >= .5 and gain >= .4 else "not sure"


def short_err(ring):
    """The spread of short to long. A soft or rounded rim shows its edge a pixel or so beside the true one, and the short half feels it most."""
    return max(ring["ratio_err"], 1.4 / ring["ellipse"][2])


def gather(found):
    """Rings that belong together: the outlines of a round wire become one ring, rings on one axis get one letter,
    and a ring that contradicts its neighbour gets a doubt."""
    found = sorted(found, key=lambda r: -r["ellipse"][2])
    out, used = [], set()
    for i, p in enumerate(found):
        if i in used:
            continue
        for j in range(i + 1, len(found)):
            q = found[j]
            if j not in used and min(p["cover"], q["cover"]) > .45 and pair(p, q) == "wire":
                used.add(j)
                P, Q = p["ellipse"], q["ellipse"]
                mid = np.r_[(P[:4] + Q[:4]) / 2, P[4]]
                p = {**p, "ellipse": mid, "ratio": float(mid[3] / mid[2]), "wire": float((P[2] - Q[2] + P[3] - Q[3]) / 2), "cover": min(p["cover"], q["cover"]),
                     "chance": max(p["chance"], q["chance"]), "gap": max(p["gap"], q["gap"]), "size_err": max(p["size_err"], q["size_err"]), "ratio_err": max(p["ratio_err"], q["ratio_err"])}
                break
        out.append(p)
    for i, p in enumerate(out):
        for q in out[i + 1:]:
            P, Q = p["ellipse"], q["ellipse"]
            turn = abs((P[4] - Q[4] + np.pi / 2) % np.pi - np.pi / 2)
            if np.hypot(*(P[:2] - Q[:2])) < .06 * P[2] and turn < .12 and .012 + p["ratio_err"] + q["ratio_err"] < abs(p["ratio"] - q["ratio"]) < .15:
                q["doubt"] = "nearly parallel to the ring round it: it may be a hole seen through a thick plate, whose far rim cuts it off"
                if Q[2] > .94 * P[2]:
                    p["doubt"] = "another ring almost fills it: this may be the outline of a thick disc, which is no ring, and the inner one its rim"
    letter, axes = 0, []
    solid = [r for r in out if r["cover"] >= .45]
    for p in solid:
        best = None
        for group in axes:
            kinds = [pair(q, p) for q in group["rings"]]
            if "same axis" in kinds or "perhaps same axis" in kinds:
                k = "same axis" if kinds.count("same axis") >= max(1, len(kinds) / 2) else "perhaps same axis"
                if best is None or k == "same axis":
                    best = (group, k)
        if best is None:
            axes.append({"rings": [p], "word": "sure"})
        else:
            best[0]["rings"].append(p)
            if best[1] != "same axis" or min(r["cover"] for r in best[0]["rings"]) < SURE_COVER:
                best[0]["word"] = "likely"
    return out, [a for a in axes if len(a["rings"]) > 1]


def near(e, spots, reach=.02):
    """The ring that runs through a few places somebody pointed at (five or more), pulled onto the edges beside them.
    None when no edge follows it. The places only say which ring is meant, the picture gives the numbers."""
    spots = np.asarray(spots, float)
    if len(spots) < 5:
        raise ValueError("a ring needs at least five places, spread round it as far as it is seen")
    start = fit(spots)
    if start is None or not np.isfinite(start).all() or start[3] < 3:
        return None
    best = None
    size = max(3., reach * start[2])
    for widen in (1., 2., 3.5):
        ell = start
        for r in (size * widen, size * widen / 2, None, None, None):
            who = points(ell, e, tolerance(ell) if r is None else r, .9)
            if len(who) < 12:
                break
            # the places keep it from sliding to another line far from them
            xy = np.concatenate((e["xy"][who], spots))
            new = fit(xy, np.r_[np.ones(len(who)), np.full(len(spots), .2 * len(who) / len(spots) / size if r else 1e-3)], ell, 4)
            if new is None or new[3] < 3:
                break
            ell = new
        else:
            if np.median(np.abs(distance(ell, spots)[0])) < 1.3 * size:
                ring = describe(ell, e)
                if best is None or ring["cover"] - ring["chance"] > best["cover"] - best["chance"]:
                    best = ring
    return best


def pose(ell, focal, middle):
    """The circle in space behind an ellipse: [(axis towards the camera, centre, radius)] with the centre one unit away.
    Two answers fit equally. Axes: x right, y up, z towards the viewer."""
    x, y, a, b, t = ell
    c, s = np.cos(t), np.sin(t)
    R = np.array([[c, s], [-s, c]])
    A = R.T @ np.diag([1 / a**2, 1 / b**2]) @ R
    p = np.array([x, y]) - middle
    C = np.block([[A, (-A @ p)[:, None]], [(-A @ p)[None], np.array([[p @ A @ p - 1]])]])
    K = np.diag([focal, focal, 1.])
    value, vec = np.linalg.eigh(K @ C @ K)
    order = np.argsort(-value)
    l1, l2, l3 = value[order]
    v = vec[:, order]
    out = []
    ray = np.column_stack(((outline(ell, 72) - middle) / focal, np.ones(72)))
    for sign in (1, -1):
        n = v @ [sign * np.sqrt(max(0, (l1 - l2) / (l1 - l3))), 0, np.sqrt(max(0, (l2 - l3) / (l1 - l3)))]
        if n[2] > 0:
            n = -n                                   # towards the camera, which looks along +z here
        q = -ray / (ray @ n)[:, None]
        centre = _middle(q)
        far = np.linalg.norm(centre)
        out.append((np.array([n[0], -n[1], -n[2]]), np.array([centre[0], -centre[1], -centre[2]]) / far, float(np.linalg.norm(q - centre, axis=1).mean() / far)))
    return out


def _middle(q):
    """Centre of a circle in space through the points q."""
    mid = q.mean(0)
    u, _, vt = np.linalg.svd(q - mid, full_matrices=False)
    flat = (q - mid) @ vt[:2].T
    c = np.linalg.lstsq(np.column_stack((2 * flat, np.ones(len(flat)))), (flat**2).sum(1), rcond=None)[0][:2]
    return mid + c @ vt[:2]


def focal(field, shape):
    return max(shape) / 2 / np.tan(np.radians(field) / 2)


def lenses(field, shape):
    """The lenses to reckon with: [(degrees across the picture)] from the given one, a pair of limits, or all that may be."""
    if field is None:
        return [FLAT, WIDE]
    return [max(FLAT, f) for f in (field if isinstance(field, (tuple, list)) else (field, field))]


def in_space(ring, shape, field=None, middle=None):
    """Tilt, axis and size against distance for the lenses in question: middle value and half range."""
    middle = (np.array(shape[::-1]) - 1) / 2 if middle is None else middle
    ell, rows = ring["ellipse"], []
    for f in lenses(field, shape):
        for wobble in (-1, 0, 1):
            e = np.array(ell)
            e[3] = min(e[2], e[2] * max(.001, ring["ratio"] + wobble * (ring["ratio_err"] + .003)))
            (n1, c, r), (n2, c2, r2) = pose(e, focal(f, shape), middle)
            rows.append((np.degrees(np.arccos(np.clip(-n1 @ c, -1, 1))), np.degrees(np.arccos(np.clip(-n2 @ c2, -1, 1))), r * focal(f, shape), n1, n2, wobble))
    tilt = np.array([[r[0], r[1]] for r in rows])
    size = np.array([r[2] for r in rows])
    mids = [r for r in rows if r[5] == 0]
    axes = []
    for k in (3, 4):
        n = np.mean([r[k] for r in mids], 0)
        n /= np.linalg.norm(n)
        axes.append((n, float(max(np.degrees(np.arccos(np.clip(r[k] @ n, -1, 1))) for r in rows))))
    return {"tilt": float(np.mean([r[0] for r in mids])), "tilt_err": float(np.abs(tilt - np.mean([r[0] for r in mids])).max() + .3), "axes": axes,
            "radius": float(np.mean([r[2] for r in mids])), "radius_err": float(np.ptp(size) / 2 / size.mean() + ring["size_err"])}


def against(p, q, shape, field=None, middle=None):
    """Radius of ring q in units of ring p: (value, plus or minus as a share). Both are taken to lie equally far away as
    far as the picture shows; what that may hide grows with the lens."""
    P, Q = in_space(p, shape, field, middle), in_space(q, shape, field, middle)
    f = focal(max(lenses(field, shape)), shape)
    big = max(p["ellipse"][2], q["ellipse"][2])
    apart = np.hypot(*(p["ellipse"][:2] - q["ellipse"][:2]))
    tilt = np.radians(min(80, max(P["tilt"], Q["tilt"])))
    depth = apart * max(.5, np.tan(tilt), 1 / np.tan(max(tilt, .3))) if apart > .01 * big + 1 else 0
    depth = min(max(depth, .25 * big), 2.5 * big)     # a hub may stand out from its wheel and the picture not show it
    return Q["radius"] / P["radius"], float(p["size_err"] + q["size_err"] + depth / f)


def pair(p, q):
    """How two rings hang together: None, "wire" (one round wire, its two outlines), "same axis" or "perhaps same axis"."""
    P, Q = p["ellipse"], q["ellipse"]
    if P[2] < Q[2]:
        p, q, P, Q = q, p, Q, P
    away = Q[:2] - P[:2]
    long = np.array([np.cos(P[4]), np.sin(P[4])])
    along, across = abs(away @ long), abs(away @ [-long[1], long[0]])
    turn = abs((P[4] - Q[4] + np.pi / 2) % np.pi - np.pi / 2)
    off = np.degrees(turn) * min(1, 3 * (1 - max(p["ratio"], q["ratio"])))      # a round ring has no direction
    da, db = P[2] - Q[2], P[3] - Q[3]
    flat = p["ratio"] * da                     # a flat ring narrows as its circle does, a round wire stays as thick all round
    if .5 < da < .14 * P[2] and np.hypot(*away) < 1.5 + .022 * P[2] and off < 3 and da - flat > 4 and abs(db - da) < .35 * (da - flat):
        return "wire"
    apart = abs(p["ratio"] - q["ratio"])
    if along < .02 * P[2] + 1 and off < 2 + p["turn_err"] + q["turn_err"]:
        if apart < .02 + p["ratio_err"] + q["ratio_err"] and across < 6 * P[2]:
            return "same axis"
        if apart < .12:
            return "perhaps same axis"
    return None


def describe(ell, e):
    """One ring with what is known about it: numbers and their spread (two standard deviations)."""
    j = judge(ell, e)
    xy = e["xy"][points(ell, e, tolerance(ell), .955)]
    C = spread(ell, xy, floor=.3 if ell[2] < 60 else .4)
    a, b = ell[2:4]
    slope = np.array([0, 0, -b / a**2, 1 / a, 0])
    d = distance(ell, xy)[0]
    # An edge in a picture lies up to half a pixel beside the edge of the thing, whatever the spread says.
    size_err = float(np.hypot(2 * np.sqrt(C[2, 2]), .6) / a)
    ratio_err = float(np.hypot(2 * np.sqrt(slope @ C @ slope), .6 / a * np.hypot(1, b / a)))
    return {"ellipse": ell, "cov": C, "size_err": size_err, "ratio": float(b / a), "ratio_err": ratio_err,
            "turn_err": 2 * float(np.degrees(np.sqrt(C[4, 4]))), "cover": float(j["cover"][0]), "gap": longest_gap(j["on"][0]), "chance": float(j["chance"][0]),
            "rough": float(np.sqrt(np.mean(d ** 2))) if len(d) else 9., "misfit": misfit(ell, xy, d)}


def misfit(ell, xy, d, pieces=16):
    """How far whole stretches of the line leave the ellipse: high for shapes that only look like one."""
    row = ((distance(ell, xy)[2] + np.pi) / (2 * np.pi) * pieces).astype(int) % pieces
    count = np.bincount(row, minlength=pieces)
    mean = np.bincount(row, d, pieces)[count > 2] / count[count > 2]
    return float(np.sqrt(np.mean(mean**2))) if len(mean) else 9.

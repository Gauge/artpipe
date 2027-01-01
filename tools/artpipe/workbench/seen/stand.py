"""Where the camera stands, from a few marks in one picture, and the place of every mark in space.

The thing's own directions: x to its left (the viewer's right when seen from the front), y up, z to its front.
Marks do not tell front from back, so the front here is always the side turned to the viewer.
Clues: pairs of points that mirror each other (their joining lines run along x), upright edges (y), edges that run front to
back (z) or across (x), places on the horizon, round parts whose axle runs along a known direction. Any mix will do.
Each number comes with its range: the fit is repeated with every mark moved as far as a pointing hand may miss,
and with every lens the clues allow. What the clues leave open therefore comes out wide, not wrong."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import rings

AXES = {"across": 0, "upright": 1, "along": 2}
SMALL, BIG = np.tan(np.radians(1.)), np.tan(np.radians(37.5))        # half the field: 2 to 75 degrees


def angles(R):
    """(yaw, pitch, roll) in degrees of the camera round the thing: yaw 0 front, 90 the thing's own left side, pitch 90 above."""
    b = -R[2]
    up = R[:, 1]
    return np.degrees([np.arctan2(b[0], b[2]), np.arcsin(np.clip(b[1], -1, 1)), np.arctan2(up[0], -up[1])])


def turned(yaw, pitch, roll=0.):
    """The matrix whose columns are the thing's x, y, z in the camera's right, down, away."""
    a, e, q = np.radians([yaw, pitch, roll])
    back = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    up = np.cross(back, right)
    right, up = np.cos(q) * right - np.sin(q) * up, np.cos(q) * up + np.sin(q) * right
    return np.stack((right, -up, -back))


class Marks:
    """The marks in units of half the longer side, from the middle of the whole picture."""

    def __init__(self, clues, shape, middle=None):
        self.half = max(shape) / 2
        self.middle = (np.array(shape[::-1], float) - 1) / 2 if middle is None else np.asarray(middle, float)
        put = lambda p: (np.asarray(p, float) - self.middle) / self.half
        self.pairs = {n: put(v) for n, v in clues.get("pairs", {}).items()}
        self.points = {n: put(v) for n, v in clues.get("points", {}).items()}
        self.edges = [(AXES[k], put(v)) for k in AXES for v in clues.get(k, [])]
        self.horizon = [put(v) for v in clues.get("horizon", [])]
        self.round = []
        for k, ell in clues.get("round", []):
            ell = np.asarray(ell, float)
            self.round.append((AXES[k], np.r_[put(ell[:2]), ell[2:4] / self.half, ell[4]]))
        self.fine = clues.get("fine", False)
        self.seen = clues.get("seen_from", "").split()

    def shaken(self, rng, by):
        """The same marks as another hand would have set them."""
        out = object.__new__(Marks)
        out.half, out.middle, out.fine, out.seen = self.half, self.middle, self.fine, self.seen
        move = lambda p: p + rng.normal(0, by, np.shape(p))
        out.pairs = {n: move(p) for n, p in self.pairs.items()}
        out.points = {n: move(p) for n, p in self.points.items()}
        out.edges = [(a, move(p) if not self.fine else p + rng.normal(0, .0007, p.shape)) for a, p in self.edges]
        out.horizon = [move(p) for p in self.horizon]
        out.round = [(a, e + np.r_[rng.normal(0, .0015, 4), 0]) for a, e in self.round]
        return out


def _residual(p, m, R0, by):
    R, w = Rotation.from_rotvec(p[:3]).as_matrix() @ R0, p[3]
    out = []
    for axis, seg in [(0, v) for v in m.pairs.values()] + m.edges:
        v = R[:, axis] * [1, 1, w]
        mid, half = seg.mean(0), (seg[1] - seg[0]) / 2
        to = v[:2] - mid * v[2]
        out.append((half[0] * to[1] - half[1] * to[0]) / (np.hypot(*to) + 1e-9) / by * 1.4)
    for h in m.horizon:
        ray = np.r_[h * w, 1]
        out.append(ray @ R[:, 1] / w / by)
    for axis, ell in m.round:
        best = min((np.cross(n, R[:, axis]) for n in _normals(ell, w)), key=np.linalg.norm)
        out += list(best / .02)
    return np.array(out)


def _normals(ell, w):
    """The two possible axles of a circle seen as this ellipse, in camera directions right, down, away."""
    return [np.array([n[0], -n[1], -n[2]]) for n, _, _ in rings.pose(ell, 1 / w, np.zeros(2))]


STARTS = [(y, p) for y in (-150, -100, -60, -25, 0, 25, 60, 100, 150) for p in (-15, 10, 35)]


def _allowed(R, w, m):
    """Is this answer the one meant, not its reverse? It must look from where the caller says ("above", "below", "left", "right"
    of the viewer, in any mix), and the end of an edge named first must be the front one."""
    if not m.fine:
        for axis, seg in m.edges:
            v = R[:, 2] * [1, 1, w]
            if axis == 2 and (seg[1] - seg[0]) @ (v[:2] - seg.mean(0) * v[2]) > 0:
                return False
    yaw, pitch, _ = angles(R)
    fits = {"above": pitch > -1, "below": pitch < 1, "right": yaw > -1, "left": yaw < 1}
    return all(fits[k] for k in m.seen)


def solve(m, by, lens=None, guess=None):
    """(R, w, misfit) of the best fit. `lens` = (narrowest, widest) as tangent of half the field."""
    lo, hi = lens or (SMALL, BIG)
    lo, hi = lo * .9995, max(hi, lo) * 1.0005
    if guess is not None:
        tries = [guess]
    else:
        tries = [(turned(y, p), w) for y, p in STARTS for w in ((lo * hi) ** .5,)]
        tries.sort(key=lambda t: np.sum(np.minimum(3, np.abs(_residual(np.r_[0, 0, 0, t[1]], m, t[0], by * 8)))))
        # the best few of each kind: without much perspective an answer and its reverse look alike
        kinds = [[t for t in tries if (angles(t[0])[1] > 0) == above][:5] for above in (True, False)]
        tries = kinds[0] + kinds[1]
    best = None
    for R0, w in tries:
        fit = least_squares(_residual, [0, 0, 0, np.clip(w, lo * 1.0001, hi * .9999)], args=(m, R0, by), bounds=([-4] * 3 + [lo], [4] * 3 + [hi]), loss="soft_l1", x_scale=[.1, .1, .1, .1], max_nfev=40)
        R = Rotation.from_rotvec(fit.x[:3]).as_matrix() @ R0
        if R[1, 1] > 0:                                  # upside down: the clues do not know up from down
            R = R @ np.diag([-1, -1, 1])
        if R[2, 2] > 0:                                  # nor front from back: the front is the side one sees
            R = R @ np.diag([-1, 1, -1])
        lost = fit.cost + (.5 if abs(angles(R)[2]) > 45 else 0) + (0 if _allowed(R, fit.x[3], m) else 1000)
        if best is None or lost < best[2] - 1e-6:
            best = (R, float(fit.x[3]), float(lost), fit)
    return best


def places(m, R, w):
    """{name: (x, y, z)} of the marks in units of the camera's distance from the mirror plane, and whether that is a fair unit.
    A pair fixes both its points. A lone point needs a plane: see `on`."""
    x = R[:, 0]
    out = {}
    ray = lambda p: np.r_[p * w, 1.]
    if not m.pairs:
        return out, 0.
    rows = []
    for name, (p, q) in m.pairs.items():
        a, b = ray(p), ray(q)
        # half the sum lies on the mirror plane at distance 1, the difference runs along x
        side = np.eye(3) - np.outer(x, x)
        A = np.vstack((np.column_stack((side @ a, -side @ b)), np.array([[a @ x, b @ x]])))
        for k in (1., -1.):
            d = np.linalg.lstsq(A, np.r_[0, 0, 0, 2 * k], rcond=None)[0]
            rows.append((name, k, d, d[0] * a, d[1] * b))
    good = {k: sum((r[2] > 0).all() for r in rows if r[1] == k) for k in (1., -1.)}
    k = 1. if good[1.] >= good[-1.] else -1.
    for name, s, d, a, b in rows:
        if s == k:
            out[name] = (a, b)
    flat = float(np.median([1 / max(1e-9, np.linalg.norm((a + b) / 2)) for a, b in out.values()]))
    return out, flat


def read(clues, shape, middle=None, lens=None, planes=None, unit=None, miss=2.5, draws=28, seed=0):
    """Everything the marks tell. clues in pixels: {"pairs": {name: (p, q)}, "points": {name: p}, "upright": [(p, q)], "across": [...],
    "along": [(front end, back end)], "horizon": [p], "round": [(axis, ellipse)]}. planes: {point: (axis, name of a known mark)}: the point lies as far
    along that axis as the known mark; "middle" for the mirror plane. unit: a pair's name, or two names. miss: pixels a mark may be off."""
    m = Marks(clues, shape, middle)
    by = max(.5, miss) / m.half
    limits = None if lens is None else tuple(np.tan(np.radians(max(2., f)) / 2) for f in lens)
    first = solve(m, by, limits)
    count = len(m.pairs) + len(m.edges) + len(m.horizon) + 2 * len(m.round)
    if first is None or count < 2:
        return None
    rng = np.random.default_rng(seed)
    lo, hi = limits or (SMALL, BIG)
    runs = []
    for i in range(draws):
        start = np.exp(rng.uniform(np.log(lo), np.log(hi))) if hi > lo else lo
        moved = m.shaken(rng, by * .8)
        turn = Rotation.from_rotvec(rng.normal(0, .06, 3)).as_matrix()
        # what no clue holds must be seen to wander: start each fit somewhere else
        fit = solve(moved, by, limits, guess=(turn @ first[0], start))
        runs.append((moved, fit[0], fit[1], fit[2]))
    least = np.median([r[3] for r in runs])
    runs = [r for r in runs if r[3] < 3 * least + 4]
    fits = [(m, first[0], first[1], first[2])] + runs
    rows = [_all(q, R, w, planes or {}, unit) for q, R, w, _ in fits]
    # Seen without much perspective a thing has two answers: from the right and above, or from the left and below.
    yaw, pitch, roll = angles(first[0])
    turnover = solve(m, by, limits, guess=(turned(-yaw, -pitch, roll), first[1]))
    other = angles(turnover[0])
    apart = abs(other[0] - yaw) + abs(other[1] - pitch)
    other = [float(v) for v in other[:2]] if apart > 8 and turnover[2] < first[2] + max(3., .6 * first[2]) and "seen_from" not in clues else None
    # what the fit leaves over, in pixels: high when the marks contradict each other
    left = np.abs(_residual(np.r_[0, 0, 0, first[1]], m, first[0], by)) * miss
    held = _held(m, first, by, limits)
    answer = {"held": held, "other": other, "left_px": float(np.sqrt(np.mean(left**2))), "worst_px": float(left.max()), "R": first[0], "w": first[1], "numbers": {}}
    # The lens a clue does not fix has no best value: take the middle of what fits.
    for key in rows[0]:
        v = np.array([r[key] for r in rows if key in r and np.isfinite(r[key]).all()])
        if len(v) < .7 * len(rows):
            continue
        if key == "yaw":
            v = rows[0][key] + (v - rows[0][key] + 180) % 360 - 180
        mid = np.median(v, 0)
        answer["numbers"][key] = (mid, 2 * np.maximum(1.4826 * np.median(np.abs(v - mid), 0), .8 * np.std(v, 0)))
    return answer


def _held(m, fit, by, limits):
    """Which of turn round the thing's directions and lens the clues hold: {"turn": bool, "lens": bool}."""
    p = np.r_[0, 0, 0, fit[1]]
    J = np.stack([(_residual(p + h, m, fit[0], by) - _residual(p - h, m, fit[0], by)) / 2e-5 for h in np.eye(4) * 1e-5], 1)
    turn = np.linalg.svd(J[:, :3], compute_uv=False)
    turn = turn[-1] if len(turn) == 3 else 0.
    return {"turn": bool(turn > 1 / np.radians(6)), "lens": bool(limits and limits[1] - limits[0] < 1e-6 or np.linalg.svd(J, compute_uv=False)[-1] > 8 if len(J) > 3 else False)}


def _all(m, R, w, planes, unit):
    """Every number of one fit."""
    yaw, pitch, roll = angles(R)
    out = {"yaw": yaw, "pitch": pitch, "roll": roll, "field": np.degrees(2 * np.arctan(w))}
    found, flat = places(m, R, w)
    space = {}
    for name, (a, b) in found.items():
        a, b = R.T @ a, R.T @ b
        left, right = (a, b) if a[0] > b[0] else (b, a)
        space[name + " left"], space[name + " right"], space[name] = left, right, (a + b) / 2
    if not space:
        if not m.points:
            return out
        first = next(iter(m.points))                      # without a pair the first point is the start, one unit from the eye
        space[first] = R.T @ np.r_[m.points[first] * w, 1.]
        found, flat = {first: None}, 1.
    x0 = np.mean([space[n][0] for n in found])
    known = dict(space)
    todo = dict(planes)
    for _ in range(len(todo) + 1):
        for name, (axis, to) in list(todo.items()):
            if name not in m.points:
                raise ValueError(f"no point named {name}")
            if to != "middle" and to not in known:
                continue
            k = AXES[axis] if axis in AXES else {"x": 0, "y": 1, "z": 2}[axis]
            level = x0 if to == "middle" else known[to][k]
            ray = R.T @ np.r_[m.points[name] * w, 1.]
            if abs(ray[k]) > 1e-6:
                known[name] = ray * level / ray[k]
            del todo[name]
    if todo:
        raise ValueError(f"{', '.join(todo)}: no such mark to lie level with")
    shift = np.r_[x0, known[next(iter(found))][1:]]
    if unit:
        a, b = (unit + " left", unit + " right") if isinstance(unit, str) else unit
        if a not in known or b not in known:
            raise ValueError(f"the unit needs two marks whose place is known, got {a} and {b}")
        size = np.linalg.norm(known[a] - known[b])
    elif not m.pairs:
        if len(known) < 2:
            return out
        a, b = list(known)[:2]
        size = np.linalg.norm(known[a] - known[b])
    else:
        name = max(found, key=lambda n: np.linalg.norm(space[n + " left"] - space[n + " right"]))
        size = np.linalg.norm(space[name + " left"] - space[name + " right"])
    for name, p in known.items():
        out["at " + name] = (p - shift) / size
    out["_flat"] = flat                                   # how far the eye stands from the mirror plane, as a share of its distance
    return out

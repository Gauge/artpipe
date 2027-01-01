"""Straight edges that run together far off: where the camera stands, how strong the perspective is, and sizes along the edges.

The thing is taken to have three directions square to each other, as boxes, houses and most machines do. The program says so
when the picture does not bear it out. Camera axes here: x right, y down, z away; coordinates from the middle of the picture."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .stand import angles

NEAR = 1.3          # degrees an edge may miss its direction


def segments(rgb, least=.03):
    """(n, 4) straight pieces x1, y1, x2, y2, longest first, pieces of one line joined."""
    grey = cv2.cvtColor(rgb.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    found = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(grey)[0]
    if found is None:
        return np.zeros((0, 4))
    s = found.reshape(-1, 4).astype(float)
    size = max(rgb.shape)
    length = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    s = s[length > .012 * size]
    s = _join(s[np.argsort(-np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]))], size)
    length = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    s = s[length > least * size]
    return s[np.argsort(-np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]))][:400]


def _join(s, size):
    s, out = [q for q in s[:900]], []
    while s:
        a = s.pop(0)
        grown = True
        while grown:
            grown = False
            d = a[2:] - a[:2]
            n = np.hypot(*d)
            d /= n
            if not s:
                break
            b = np.array(s)
            off = np.abs((b[:, :2] - a[:2]) @ [-d[1], d[0]]), np.abs((b[:, 2:] - a[:2]) @ [-d[1], d[0]])
            t1, t2 = (b[:, :2] - a[:2]) @ d, (b[:, 2:] - a[:2]) @ d
            gap = np.maximum(np.minimum(t1, t2) - n, -np.maximum(t1, t2))
            v = b[:, 2:] - b[:, :2]
            same = (v @ d) / np.hypot(*v.T) > .5           # both have the light side on the same side
            hit = np.flatnonzero((np.maximum(*off) < 1.2) & (gap < .012 * size) & same)
            if len(hit):
                k = int(hit[0])
                t = np.array([0, n, t1[k], t2[k]])
                p = np.array([a[:2], a[2:], b[k, :2], b[k, 2:]])
                a = np.r_[p[t.argmin()], p[t.argmax()]]
                s.pop(k)
                grown = True
        out.append(a)
    return np.array(out) if out else np.zeros((0, 4))


def _miss(s, R, w):
    """Degrees by which each piece misses each of the three directions, (n, 3). w is 1 / focal length."""
    v = R * [[1], [1], [w]] if np.ndim(w) == 0 else None
    mid = (s[:, :2] + s[:, 2:]) / 2
    d = s[:, 2:] - s[:, :2]
    d = d / np.hypot(*d.T)[:, None]
    to = v[:2].T[None] - mid[:, None] * v[2][None, :, None]
    to = to / (np.linalg.norm(to, axis=2, keepdims=True) + 1e-12)
    cross = np.abs(d[:, None, 0] * to[..., 1] - d[:, None, 1] * to[..., 0])
    return np.degrees(np.arcsin(np.clip(cross, 0, 1)))


def camera(s, shape, field=None, tries=350, seed=0):
    """Three square directions and the lens that explain most of the straight edges, or None.
    {"R" columns = the directions, "w", "axis" of each piece or -1, "share" of the length explained, "field", ...}"""
    if len(s) < 6:
        return None
    size = max(shape)
    unit = size / 2
    q = (s - np.tile((np.array(shape[::-1]) - 1) / 2, 2)) / unit
    length = np.hypot(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    weight = np.minimum(length, .6)
    rng = np.random.default_rng(seed)
    if field is None:
        fields = [2., 4., 7., 11., 16., 22., 29., 37., 46., 56., 66., 76.]
    else:
        fields = sorted(set(np.linspace(*field, 3).tolist() if isinstance(field, (tuple, list)) else [float(field)]))
    chance = weight / weight.sum() * .5 + .5 / len(q)               # short edges get their turn: a third direction often has no long ones
    homog = np.stack((np.c_[q[:, :2], np.ones(len(q))], np.c_[q[:, 2:], np.ones(len(q))]), 1)
    lines = np.cross(homog[:, 0], homog[:, 1])
    pick = np.array([rng.choice(len(q), 3, replace=False, p=chance) for _ in range(tries)])
    mid, d = (q[:, :2] + q[:, 2:]) / 2, (q[:, 2:] - q[:, :2]) / length[:, None]
    few = np.arange(len(q))[:140]
    done = []
    for f in fields:
        w = float(np.tan(np.radians(f) / 2))
        planes = lines / [1, 1, w]                      # normal of the plane through the eye and the edge
        planes = planes / np.linalg.norm(planes, axis=1, keepdims=True)
        d1 = np.cross(planes[pick[:, 0]], planes[pick[:, 1]])
        ok = np.linalg.norm(d1, axis=1) > 1e-3
        d1 = d1[ok] / np.linalg.norm(d1[ok], axis=1, keepdims=True)
        d2 = np.cross(d1, planes[pick[ok, 2]])
        fine = np.linalg.norm(d2, axis=1) > .05
        d1, d2 = d1[fine], d2[fine] / np.linalg.norm(d2[fine], axis=1, keepdims=True)
        R = np.stack((d1, d2, np.cross(d1, d2)), 2).astype(np.float32)
        v = R * np.array([1, 1, w], np.float32)[None, :, None]
        to = v[:, None, :2] - mid[few][None, :, :, None].astype(np.float32) * v[:, None, 2:3]
        cross = np.abs(d[few][None, :, 0, None] * to[:, :, 1] - d[few][None, :, 1, None] * to[:, :, 0]) / (np.sqrt((to**2).sum(2)) + 1e-9)
        miss = np.degrees(cross.min(2))
        score = (np.clip(1 - (miss / (2 * NEAR)) ** 2, 0, 1) * weight[few]).sum(1)
        used = []
        for i in np.argsort(-score)[:60]:
            # another turn of the same solution brings nothing new
            if any(np.abs(np.abs(R[i].T @ o).max(0) - 1).max() < .002 for o in used):
                continue
            used.append(R[i])
            fitted = _refine(q, weight, R[i].astype(float), w, (w, w))
            if fitted:
                done.append((fitted["R"], w, _cost(q, fitted["R"], w)))
            if len(used) >= 4:
                break
    if not done:
        return None
    done.sort(key=lambda c: c[2])
    if field is None:
        for R, w, _ in done[:4]:
            fitted = _refine(q, weight, R, w, None)
            if fitted:
                done.append((fitted["R"], fitted["w"], _cost(q, fitted["R"], fitted["w"])))
    return _finish(done, q, weight)


def _distance(p, q, axis, R0):
    R = Rotation.from_rotvec(p[:3]).as_matrix() @ R0
    v = R * np.array([1, 1, p[3]])[:, None]
    mid = (q[:, :2] + q[:, 2:]) / 2
    to = v[:2, axis].T - mid * v[2, axis][:, None]
    to = to / (np.linalg.norm(to, axis=1, keepdims=True) + 1e-12)
    half = (q[:, 2:] - q[:, :2]) / 2
    return half[:, 0] * to[:, 1] - half[:, 1] * to[:, 0]


def _refine(q, weight, R, w, bounds):
    p, R0 = np.r_[0., 0, 0, w], R
    lo, hi = (0., 1.2) if bounds is None else (max(0, bounds[0] - 1e-6), bounds[1] + 1e-6)
    for reach in (2 * NEAR, 1.5 * NEAR, NEAR):
        now = Rotation.from_rotvec(p[:3]).as_matrix() @ R0
        miss = _miss(q, now, p[3])
        axis, use = miss.argmin(1), miss.min(1) < reach
        if use.sum() < 5:
            return None
        fit = least_squares(_distance, np.r_[p[:3], np.clip(p[3], lo + 1e-9, hi - 1e-9)], args=(q[use], axis[use], R0), loss="soft_l1", f_scale=.0015, max_nfev=25,
                            bounds=([-3, -3, -3, lo * .9995], [3, 3, 3, hi * 1.0005 + 1e-6]), x_scale=[.1, .1, .1, .1])
        p = fit.x
    now = Rotation.from_rotvec(p[:3]).as_matrix() @ R0
    miss = _miss(q, now, p[3])
    axis = np.where(miss.min(1) < NEAR, miss.argmin(1), -1)
    score = float((np.clip(1 - (miss.min(1) / (2 * NEAR)) ** 2, 0, 1) * weight).sum())
    return {"R": now, "w": float(p[3]), "axis": axis, "score": score}


def _cost(q, R, w, sigma=.0012):
    """How badly the pieces fit in all: distance of their ends from their direction, each piece counted up to a limit."""
    axis = _miss(q, R, w).argmin(1)
    d = _distance(np.r_[0., 0, 0, w], q, axis, R)
    return float(np.minimum(9, (d / sigma) ** 2).sum())


def _finish(fits, q, weight):
    """Names and numbers for the best fit. Every other fit that explains the edges nearly as well widens the range."""
    top = min(fits, key=lambda f: f[2])
    miss = _miss(q, top[0], top[1])
    d = _distance(np.r_[0., 0, 0, top[1]], q, miss.argmin(1), top[0])[miss.min(1) < NEAR] / .0012
    shaky = max(1., float(np.mean(d**2))) if len(d) else 9.        # an uneven hand: its edges err together, so they prove less
    good = [f for f in fits if f[2] < top[2] + 12 * (2 * shaky - 1) + .04 * top[2]]
    named = [name(R) for R, _, _ in good]
    best, w = name(top[0]), top[1]
    miss = _miss(q, best, w)
    axis = np.where(miss.min(1) < NEAR, miss.argmin(1), -1)
    use = axis >= 0
    c = {"R": best, "w": w, "axis": axis, "count": [int((axis == k).sum()) for k in range(3)], "share": float(weight[use].sum() / weight.sum())}
    # edges lying at random would also find three directions to follow
    tilted = [best @ Rotation.from_euler("xyz", a, degrees=True).as_matrix() for a in ((9, 7, 11), (-13, 8, -9), (10, -12, 14), (-8, -11, 17))]
    c["chance"] = float(np.mean([(weight * (_miss(q, R, w).min(1) < NEAR)).sum() for R in tilted]) / weight.sum())
    mid = angles(best)
    off = np.abs(np.array([angles(R) for R in named]) - mid)
    c["yaw"], c["pitch"], c["roll"] = (float(v) for v in mid)
    c["yaw_err"], c["pitch_err"], c["roll_err"] = (float(v) + .4 * (2 * shaky - 1) for v in off.max(0))
    fields = np.degrees(2 * np.arctan([f[1] for f in good]))
    c["field"], c["field_low"], c["field_high"] = float(np.degrees(2 * np.arctan(w))), float(fields.min()), float(fields.max())
    return c


def name(R):
    """The same three directions in the order x (across), y (up), z (front). Up is the one nearest the picture's own up,
    front the one that points most at the viewer."""
    up = int(np.abs(R[1]).argmax())
    rest = [k for k in range(3) if k != up]
    front = max(rest, key=lambda k: abs(R[2, k]))
    y = R[:, up] * -np.sign(R[1, up])
    z = R[:, front] * -np.sign(R[2, front] or 1.)
    return np.stack((np.cross(y, z), y, z), 1)


def trust(c):
    """The word for the directions: do straight edges in all three really carry the picture? Two directions leave the lens open."""
    if c is None:
        return "not sure"
    many = sorted(c["count"])
    if many[0] < 2:
        return "not sure"
    if c["share"] > .9 and c["share"] > 4 * c["chance"] and many[0] >= 4:
        return "sure"
    return "likely" if c["share"] > .35 and c["share"] > 3 * c["chance"] and many[1] >= 3 else "not sure"


def snap(point, s, reach):
    """The corner nearest to a place somebody pointed at: where two straight edges end near each other. (place, True when found)."""
    p = np.asarray(point, float)
    ends = np.concatenate((s[:, :2], s[:, 2:]))
    near = np.flatnonzero(np.hypot(*(ends - p).T) < 2.2 * reach) % len(s) if len(s) else []
    near = np.unique(near)[:30]
    best = None
    for i in range(len(near)):
        for j in range(i + 1, len(near)):
            a, b = s[near[i]], s[near[j]]
            da, db = a[2:] - a[:2], b[2:] - b[:2]
            det = da[0] * db[1] - da[1] * db[0]
            if abs(det) < .25 * np.hypot(*da) * np.hypot(*db):
                continue
            t = ((b[0] - a[0]) * db[1] - (b[1] - a[1]) * db[0]) / det
            x = a[:2] + t * da
            far = np.hypot(*(x - p))
            if far < reach and (best is None or far < best[0]):
                best = (far, x)
    return (best[1], True) if best else (p, False)

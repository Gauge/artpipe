"""Ground and walls as planes in space, and the light that throws the shadows on them, from the depth map alone.

The map is near 1, far 0, and linear in 1/distance. So a plane in it is a plane in space, once the map's value at
infinity is known: 0 where sky is seen, else the value that makes a wall stand square on the floor."""
import cv2 as cv
import numpy as np

import layer_own

FLAT = .8            # least share of a surface in one plane to call it one: a meadow rolls a little
FITS = .25           # least overlap of the thrown outlines with the drawn shadows
CLEAR = .6           # most a quite different direction may reach of it


def planes(rows, depth, focal=None):
    """{name: {"plane": 4 picture points, "size": [w, h], "normal", "at", "level"}} of the surfaces that are one plane.

    `normal` points to the viewer's side, x right, y down, z away; `at` is its distance from the eye. All share one unit."""
    height, width = depth.shape
    focal = focal or max(height, width)
    found, walls = {}, []
    for row in rows:
        if row.get("role") != "scene" or not row["mask"].any() or np.median(depth[row["mask"]]) < .02:
            continue
        right, down, flat, rise = layer_own.plane(depth, row["mask"])
        if flat < FLAT:
            continue
        ys, xs = np.nonzero(row["mask"])
        middle = float(np.median(depth[ys, xs]-right*xs/width-down*ys/height))+right/2+down/2
        vector, is_level = np.array([right*focal/width, down*focal/height, middle]), abs(down) >= 1.2*abs(right) and down >= .5
        if not is_level and row["mask"].mean() > .03:
            walls.append(vector)                        # one seen straight on hardly rises, and tells all the same
        if rise >= 4*layer_own.FLAT_BY:
            found[row["name"]] = (vector, is_level)
    level = [v for v, is_level in found.values() if is_level]
    if not level:
        return {}
    sky = any(r.get("role") == "scene" and np.median(depth[r["mask"]]) < .02 and r["mask"][0].any() and r["mask"].mean() > .03 for r in rows)
    zero = 0. if sky else _square(level, walls)
    if zero is None:
        return {}
    out = {}
    for row in rows:
        if row["name"] not in found:
            continue
        vector, is_level = found[row["name"]]
        vector = vector-[0, 0, zero]
        normal, at = -vector/np.linalg.norm(vector), 1/np.linalg.norm(vector)
        if quad := _rectangle(normal, at, row["mask"], focal):
            out[row["name"]] = {**quad, "normal": normal, "at": at, "level": is_level}
    return out


def _square(floors, walls):
    """The map's value at infinity for which the walls stand square on the floor; None without a wall that tells."""
    said = []
    for f in floors:
        for w in walls:                                 # (f - zero) . (w - zero) = 0
            roots = np.roots([1, -(f[2]+w[2]), f@w])
            said += [r.real for r in roots if abs(r.imag) < 1e-6 and -1 <= r.real <= .02]
    return float(np.median(said)) if said else None


def rays(points, shape, focal):
    """Directions in which picture points are seen."""
    points = np.asarray(points, float).reshape(-1, 2)
    return np.c_[(points-[shape[1]/2, shape[0]/2])/focal, np.ones(len(points))]


def on_plane(points, normal, at, shape, focal):
    """Where picture points lie on the plane; rays that miss it give nan."""
    ray = rays(points, shape, focal)
    along = -(ray@normal)
    return ray*np.where(along > 1e-6, at/np.where(along > 1e-6, along, 1), np.nan)[:, None]


def _rectangle(normal, at, mask, focal):
    """A rectangle on the plane round what is seen of it, without the far end that runs to the horizon."""
    ys, xs = np.nonzero(mask)
    pick = np.random.default_rng(0).choice(len(ys), min(len(ys), 4000), replace=False)
    seen = on_plane(np.c_[xs[pick], ys[pick]], normal, at, mask.shape, focal)
    seen = seen[np.isfinite(seen).all(axis=1)]
    if len(seen) < 100:
        return None
    seen = seen[seen[:, 2] <= 8*np.percentile(seen[:, 2], 5)]
    one = np.cross(normal, [0, 0, 1.]) if abs(normal[2]) < .9 else np.array([1., 0, 0])
    one = one-normal*(one@normal)
    one /= np.linalg.norm(one)
    two = np.cross(normal, one)
    a, b = np.percentile(seen@one, (5, 95)), np.percentile(seen@two, (5, 95))
    corners = np.array([i*one+j*two-at*normal for i, j in ((a[0], b[0]), (a[1], b[0]), (a[1], b[1]), (a[0], b[1]))])
    if (corners[:, 2] <= 1e-6).any():
        return None
    flat = corners[:, :2]/corners[:, 2:]*focal+[mask.shape[1]/2, mask.shape[0]/2]
    size = [round(float(np.ptp(a)), 3), round(float(np.ptp(b)), 3)]
    quad = [(round(float(x), 1), round(float(y), 1)) for x, y in flat]
    if min(size) <= 0 or len(set(quad)) < 4:
        return None
    return {"plane": [list(point) for point in quad], "size": size}


def thrown(caster, foot, light, normal, at, focal, small, *, _pre=None):
    """The shadow an upright flat outline standing at `foot` throws on the plane, on the small canvas; None if it falls away."""
    if _pre is not None:
        shape, quad, ray, base, face, small_caster, size = _pre
    else:
        shape = caster.shape
        base = on_plane([foot], normal, at, shape, focal)[0]
        face = np.array([0, 0, 1.])-normal*normal[2]
        face /= np.linalg.norm(face)
        x0, y0, x1, y1 = layer_own.box(caster)
        quad = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)
        ray = rays(quad, shape, focal)
        size = (round(shape[1]*small), round(shape[0]*small))
        if min(size) == 0:
            return None
        small_caster = cv.resize(caster.astype(np.float32), size, interpolation=cv.INTER_AREA)
    stands = ray*((base@face)/(ray@face))[:, None]
    falls = stands-np.outer((stands@normal+at)/(light@normal), light)
    if (falls[:, 2] <= .05*base[2]).any():
        return None
    where = falls[:, :2]/falls[:, 2:]*focal+[shape[1]/2, shape[0]/2]
    if np.abs(where).max() > 20*max(shape):
        return None
    turn = cv.getPerspectiveTransform((quad*small).astype(np.float32), (where*small).astype(np.float32))
    return cv.warpPerspective(small_caster, turn, size) > .5


def light(rows, found, focal=None):
    """The scene's `light` ({"dir", "by"}), from all shadows on one measured ground together: the one
    direction that throws their casters on what is drawn. None where no direction does, or a quite different one nearly
    does as well, or a single caster speaks: hay on a cart threw its own best with light 114 degrees wrong. A caster is taken as an upright flat outline, so its foot must be seen."""
    by_name, sets = {r["name"]: r for r in rows}, {}
    for row in rows:
        if row.get("role") == "shadow" and found.get(row.get("on"), {}).get("level") and row.get("of") in by_name:
            caster = by_name[row["of"]]
            sets.setdefault(row["on"], []).append((row["of"], caster["whole"] if "whole" in caster else caster["mask"], row["mask"]))
    best = None
    for name, pairs in sets.items():
        got = _fit(pairs, by_name[name]["mask"], found[name], focal or max(by_name[name]["mask"].shape))
        if got and (best is None or got[1] > best[1]):
            best = got
    if best is None:
        return None
    way, match, rival, names = best
    if len(names) < 2 or match < FITS or rival > CLEAR*match:
        return None
    return {"dir": [round(float(v), 3) for v in way], "by": f"shadows of {', '.join(names)}, overlap {match:.2f}, next {rival:.2f}"}


def _fit(pairs, ground, plane, focal):
    """(direction, overlap, best overlap of a quite different direction, casters) for shadows on one ground."""
    shape = ground.shape
    small = min(1., 240/max(shape))
    size = (round(shape[1]*small), round(shape[0]*small))
    if min(size) == 0:
        return None
    shrink = lambda m: cv.resize(m.astype(np.float32), size, interpolation=cv.INTER_AREA) > .5
    casters, want, room = {}, np.zeros(size[::-1], bool), shrink(ground)
    for name, caster, shadow in pairs:
        ys, xs = np.nonzero(caster)
        foot = (float(np.median(xs[ys >= np.percentile(ys, 97)])), float(ys.max()))
        if foot[1] >= shape[0]-2 or not np.isfinite(on_plane([foot], plane["normal"], plane["at"], shape, focal)).all():
            continue
        casters[name] = (caster, foot)
        want |= shrink(shadow)
    room |= want
    if want.sum() < 20 or not casters:
        return None
    normal = plane["normal"]
    ahead = np.array([0, 0, 1.])-normal*normal[2]
    ahead /= np.linalg.norm(ahead)
    aside = np.cross(ahead, normal)
    face = ahead
    pre_casters = []
    for c, foot in casters.values():
        base = on_plane([foot], normal, plane["at"], shape, focal)[0]
        x0, y0, x1, y1 = layer_own.box(c)
        quad = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)
        ray = rays(quad, shape, focal)
        small_c = cv.resize(c.astype(np.float32), size, interpolation=cv.INTER_AREA)
        pre_casters.append((c, foot, (shape, quad, ray, base, face, small_c, size)))

    def fit(turn, rise):
        way = np.cos(rise)*(np.cos(turn)*ahead+np.sin(turn)*aside)+np.sin(rise)*normal
        falls = [thrown(c, foot, way, normal, plane["at"], focal, small, _pre=pre) for c, foot, pre in pre_casters]
        falls = [f for f in falls if f is not None]
        got = np.any(falls, axis=0) & room if falls else np.zeros_like(want)
        return float((got & want).sum()/max(1, (got | want).sum())), turn, rise, way

    tried = [fit(t, r) for t in np.radians(np.arange(0, 360, 10)) for r in np.radians((8, 14, 20, 27, 35, 45, 57, 70))]
    best = max(tried, key=lambda f: f[0])
    rival = max((t[0] for t in tried if t[3]@best[3] < np.cos(np.radians(40))), default=0.)
    for step in np.radians((5, 2.5, 1.2)):
        best = max([best, *(fit(best[1]+i*step, float(np.clip(best[2]+j*step, .05, 1.5))) for i in (-1, 0, 1) for j in (-1, 0, 1))], key=lambda f: f[0])
    return best[3], best[0], rival, list(casters)

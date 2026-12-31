"""Small solid operations for local, Z-up machine parts in mm."""

from math import tau

import numpy as np

from capabilities.fracture.run import manifold


def ring(radius, n=64, at=(0, 0), angle=0):
    if radius <= 0 or n < 3:
        raise ValueError("a ring needs positive radius and at least three sides")
    t = np.arange(n) * (tau / n) + angle
    return np.column_stack((np.cos(t), np.sin(t))) * radius + at


def ccw(points):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError("expected finite outline points [x,y]")
    p = p[np.linalg.norm(np.roll(p, 1, axis=0) - p, axis=1) > 1e-7]
    if len(p) < 3:
        raise ValueError("degenerate outline")
    return p if area(p) > 0 else p[::-1]


def area(p):
    x, y = p.T
    return .5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))


def inset(p, width):
    side = np.roll(p, -1, axis=0) - p
    n = side[:, ::-1] * [-1, 1] / np.linalg.norm(side, axis=1)[:, None]
    bisector = n + np.roll(n, 1, axis=0)
    denom = (n * bisector).sum(1)
    if denom.min() < 1e-6:
        raise ValueError("outline doubles back")
    moved = p + width * bisector / denom[:, None]
    if np.any(((np.roll(moved, -1, axis=0) - moved) * side).sum(1) <= 0):
        raise ValueError("bevel consumes an edge")
    return moved


def stitch(count, levels, closed=False):
    """Triangle strips joining successive rings in one vertex array."""
    a = np.arange(count * (levels if closed else levels - 1))
    b = a + 1 - count * ((a + 1) % count == 0)
    c, d = (b + count) % (count * levels), (a + count) % (count * levels)
    return np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))


def solid(vertices, faces):
    mf = manifold()
    m = mf.Manifold(mf.Mesh64(np.ascontiguousarray(vertices, dtype=np.float64),
                              np.ascontiguousarray(faces, dtype=np.uint64)))
    if m.is_empty() or m.volume() <= 0:
        raise ValueError(f"invalid solid ({m.status()})")
    return m


def loft(paths, z, bevel, top=None):
    """Outer boundary CCW, hole boundaries CW. Preserve through holes on a tapered shell."""
    lo, hi = z
    if hi <= lo or bevel < 0:
        raise ValueError("expected increasing z and nonnegative bevel")
    bottom = [ccw(p) if i == 0 else ccw(p)[::-1] for i, p in enumerate(paths)]
    upper = bottom if top is None else [ccw(top), *bottom[1:]]
    if len(upper[0]) != len(bottom[0]):
        raise ValueError("top and outline need corresponding vertices")
    width = min(bevel, (hi - lo) / 3)
    # Limit the chamfer to what the shortest convex corner allows.
    while width > 1e-6:
        try:
            low = [inset(p, width) for p in bottom]
            high = [inset(p, width) for p in upper]
            break
        except ValueError:
            width /= 2
    else:
        width, low, high = 0, bottom, upper
    layers = [(lo, low)]
    if width:
        for h in (lo + width, hi - width):
            t = (h - lo) / (hi - lo)
            layers.append((h, [p + (q - p) * t for p, q in zip(bottom, upper)]))
    layers.append((hi, high))
    points, triangles, offset = [], [], 0
    for i, p in enumerate(bottom):
        points.extend(np.column_stack((layer[i], np.full(len(p), h))) for h, layer in layers)
        triangles.append(offset + stitch(len(p), len(layers)))
        offset += len(p) * len(layers)
    starts = np.cumsum([0] + [len(p) for p in bottom[:-1]]) * len(layers)
    for level in (0, -1):
        ids = np.concatenate([start + (level % len(layers)) * len(p) + np.arange(len(p))
                              for start, p in zip(starts, bottom)])
        cap = ids[manifold().triangulate(layers[level][1])]
        triangles.append(cap if level else cap[:, ::-1])
    return solid(np.vstack(points), np.vstack(triangles))


def section(outline):
    return manifold().CrossSection([ccw(outline)])


def plate(profile, z, bevel):
    profiles = profile.decompose()
    if len(profiles) != 1:
        raise ValueError(f"expected one connected profile, got {len(profiles)}")
    paths = sorted(profile.to_polygons(), key=lambda p: -abs(area(p)))
    return loft(paths, z, bevel)


def height(s, default=None):
    if "z" in s:
        return s["z"]
    h = s.get("thickness", s.get("length", s.get("width", default)))
    if h is None:
        raise ValueError("supply thickness, length or z")
    return [-h / 2, h / 2]


def cylinder(s):
    n = s.get("sides", 64)
    r = s["radius"]
    paths = [ring(r, n)]
    if s.get("bore"):
        if not 0 < s["bore"] < r:
            raise ValueError("bore must be smaller than radius")
        paths.append(ring(s["bore"], 64))
    b = s.get("bevel", min(.15, (r - s.get("bore", 0)) / 5))
    return loft(paths, height(s), b).translate([*s.get("at", [0, 0]), 0])


def primitive(s):
    kind = s["type"]
    if kind == "sections":
        return sections(s["sections"], s.get("outline"))
    if kind == "cylinder":
        return cylinder(s)
    if kind == "extrude":
        return loft([s["outline"]], height(s), s.get("bevel", .1))
    if kind == "lathe":
        return section(s["profile"]).revolve(s.get("sides", 80))
    raise ValueError(f"unknown solid {kind}")


def combine(items, base=None):
    for spec in items:
        tool = primitive(spec)
        if spec.get("cut"):
            if base is None:
                raise ValueError("a cut needs a solid")
            base -= tool
        else:
            base = tool if base is None else base + tool
    return base


def sweep(path, radius, sides=12, closed=False, raw=False):
    """Parallel-transport a tube frame along a 3D centre line. Cap both open ends."""
    p = np.array(path, dtype=float)
    delta = np.roll(p, -1, 0) - p
    if not closed:
        delta[-1] = delta[-2]
    delta /= np.linalg.norm(delta, axis=1)[:, None]
    tangent = delta + np.roll(delta, 1, 0)
    if not closed:
        tangent[0] = delta[0]
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.eye(3)[np.argmin(np.abs(tangent[0]))]
    frames = []
    for vec in tangent:
        # A vector in the old normal plane projected onto the new plane.
        normal = normal - (normal @ vec) * vec
        normal /= np.linalg.norm(normal)
        frames.append([normal, np.cross(vec, normal)])
    vertices = (p[:, None, :] + ring(radius, sides) @ np.array(frames)).reshape(-1, 3)
    faces = stitch(sides, len(p), closed)
    if not closed:
        tip = np.array([[0, i, i + 1] for i in range(1, sides - 1)])
        faces = np.vstack((faces, tip[:, ::-1], tip + len(vertices) - sides))
    return (vertices, faces) if raw else solid(vertices, faces)


def helix(radius, turns, z, inner=None):
    t = np.linspace(0, 1, int(abs(turns) * 36) + 2)
    angle = turns * tau * t
    r = radius if inner is None else inner + t * (radius - inner)
    return np.column_stack((r * np.cos(angle), r * np.sin(angle), z[0] + t * (z[1] - z[0])))


def threaded(s):
    """A helical ridge swept with a truncated V profile into a root cylinder."""
    lo, hi = height(s)
    lead = s["pitch"]
    pitch = abs(lead)
    root = s["radius"] - .54 * pitch
    if pitch <= 0 or root <= 0 or hi - lo <= pitch:
        raise ValueError("thread requires positive root radius and room for one pitch")
    core = cylinder(dict(s, radius=root))
    turns = (hi - lo - pitch) / lead
    a = np.linspace(0, turns * tau, 1 + int(abs(turns) * 32))
    profile = np.array([[-.06, -.44], [.54, -.08], [.54, .08], [-.06, .44]]) * pitch
    # Outward triangles for a rising right-hand helix.
    r = root + profile[:, 0]
    h = lo + .5 * pitch + a[:, None] * lead / tau + profile[:, 1]
    points = np.stack((np.cos(a[:, None]) * r, np.sin(a[:, None]) * r, h), axis=2).reshape(-1, 3)
    cap = np.array([[0, 1, 2], [0, 2, 3]])
    f = np.vstack((stitch(4, len(a)), cap[:, ::-1], cap + len(points) - 4))
    return core + solid(points, f[:, ::-1] if lead > 0 else f)


def sections(rows, outline=None):
    """Loft measured stations along a part in the front plane, optionally clipping its ends."""
    if len(rows) < 2:
        raise ValueError("at least two cross sections required")
    centers = np.asarray([row["at"] for row in rows], float)
    axis = centers[-1, :2] - centers[0, :2]
    if np.linalg.norm(axis) < 1e-6:
        raise ValueError("first and last sections need distinct centres")
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0], 0])
    axis = np.r_[axis, 0.]
    stations = centers @ axis
    if (np.diff(stations) <= 0).any():
        raise ValueError("section centres must progress along the part")
    # Parallel section planes prevent local noise in the centre line from folding a loft.
    xy = ring(1, 40)
    rings = []
    for center, row in zip(centers, rows):
        kind = row.get("kind", "rounded")
        exponent = {"round": 2, "oval": 2, "rounded": 4, "flat": 28}[kind]
        # Equal parameter increments on a superellipse bunch points near the
        # axes. Project evenly spaced rays instead to keep a stable vertex order.
        scale = np.sum(abs(xy)**exponent, axis=1)**(-1/exponent)
        if min(row["width"], row["depth"]) <= 0:
            raise ValueError("section dimensions must be positive")
        u, v = (xy*scale[:, None]*[.5*row["width"], .5*row["depth"]]).T
        rings.append(center+u[:, None]*normal+v[:, None]*[0., 0., 1.])
    if outline is not None:
        limits = np.array(outline) @ axis[:2]
        if limits.min() < stations[0]:
            rings.insert(0, rings[0]+axis*(limits.min()-stations[0]))
        if limits.max() > stations[-1]:
            rings.append(rings[-1]+axis*(limits.max()-stations[-1]))
    n = len(xy)
    cap = np.array([[0, i, i+1] for i in range(1, n-1)])
    faces = np.vstack([stitch(n, len(rings)), cap[:, ::-1], cap+n*(len(rings)-1)])
    points = np.vstack(rings)
    result = solid(points, faces)
    if outline is not None:
        lower, upper = points[:, 2].min(), points[:, 2].max()
        result ^= loft([outline], (lower-1, upper+1), 0)
    return result

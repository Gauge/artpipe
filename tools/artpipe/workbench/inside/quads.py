"""Clean four-sided meshes written straight from numbers, each with its place in a shared texture. Numpy only.

Millimetres, Z up, the front looks towards -Y, +X is the object's own left. Works in the CAD Python, in Blender and outside.

    import quads as q
    parts = {"post": q.turned([(0, 0), (6, 0), (6, 38), (4, 40), (0, 40)], 24),
             "hoop": q.turned([(48, -2), (52, -2), (52, 2), (48, 2)], 64, at=(0, 0, 90), axis=(0, 1, 0), ring=True),
             "wire": q.swept([(0, 0, 40), (10, 0, 60), (30, 0, 70)], 1.5, 8)}
    q.write("model.glb", parts, {"post": {"color": "#806040", "rough": .6}, "*": {"color": "#b08040", "metal": .9, "rough": .35}})

Give round parts more points and `eased` more steps for a detailed file beside the light one: `finish.py` bakes one onto the other.
A mesh is {"points": (n, 3), "faces": index tuples, "uv": one (u, v) for each corner}. `strip` is the place in the texture,
(left, top, right, bottom) as shares from 0 to 1 with 0 at the top, as `strips.Strips` gives it. Alike parts share one strip.
"""
import fnmatch
import json
import math
from pathlib import Path
import struct

import numpy as np

WHOLE = (0., 0., 1., 1.)
SOFT = math.cos(math.radians(35))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def frame(axis, start=None):
    """Three columns: across, across, along the axis. `start` is the direction in which a turned part begins."""
    z = unit(axis)
    x = np.asarray(start if start is not None else ((1, 0, 0) if abs(z[0]) < .9 else (0, 0, 1)), float)
    x = unit(x - z * (x @ z))
    return np.stack([x, np.cross(z, x), z], 1)


def eased(outline, radius, steps=1, closed=False):
    """An outline of (x, y) points with its corners cut (`steps` 1, for the light mesh) or round (4 and more, for the detailed one).
    `radius` is one number or one for each point. Points on the axis of a turned part (x = 0) and open ends stay as they are."""
    p, out = np.asarray(outline, float), []
    r = np.broadcast_to(np.asarray(radius, float), len(p))
    for i, here in enumerate(p):
        if r[i] <= 0 or (not closed and (i in (0, len(p) - 1) or here[0] == 0)):
            out.append(here)
            continue
        a, b = p[i - 1] - here, p[(i + 1) % len(p)] - here
        half = math.acos(min(1, max(-1, float(unit(a) @ unit(b))))) / 2
        if half > 1.55:
            out.append(here)
            continue
        cut = min(r[i] / math.tan(half), .45 * min(np.linalg.norm(a), np.linalg.norm(b)))
        one, two = here + unit(a) * cut, here + unit(b) * cut
        for t in np.linspace(0, 1, steps + 1):          # a curve that leaves both sides without a kink
            out.append((1 - t) ** 2 * one + 2 * t * (1 - t) * here + t ** 2 * two)
    return [tuple(q) for q in out]


def mesh(points, faces, uv):
    return {"points": np.asarray(points, float), "faces": [tuple(map(int, f)) for f in faces], "uv": [tuple(map(tuple, u)) for u in uv]}


def triangles(m):
    return np.array([(f[0], f[i], f[i + 1]) for f in m["faces"] for i in range(1, len(f) - 1)], int)


def flipped(m):
    return {**m, "faces": [f[::-1] for f in m["faces"]], "uv": [u[::-1] for u in m["uv"]]}


def outward(m):
    """A closed mesh with its faces looking out."""
    p = m["points"] - (m["points"].min(0) + m["points"].max(0)) / 2
    a, b, c = (p[triangles(m)[:, i]] for i in range(3))
    return flipped(m) if (a * np.cross(b, c)).sum() < 0 else m


def joined(*meshes):
    """Several meshes as one part."""
    faces, total = [], 0
    for m in meshes:
        faces += [tuple(i + total for i in f) for f in m["faces"]]
        total += len(m["points"])
    return {"points": np.concatenate([m["points"] for m in meshes]), "faces": faces, "uv": [u for m in meshes for u in m["uv"]]}


def placed(m, at=(0, 0, 0), axis=None, start=None):
    """The mesh with its own Z laid along `axis`, then moved to `at`."""
    turn = np.eye(3) if axis is None else frame(axis, start)
    return {**m, "points": m["points"] @ turn.T + np.asarray(at, float)}


def mirrored(m):
    """The same part on the other side of the plane x = 0."""
    return flipped({**m, "points": m["points"] * (-1, 1, 1)})


def around(m, count, at=(0, 0, 0), axis=(0, 0, 1), sweep=360.):
    """`count` copies turned about an axis. They share their place in the texture."""
    f, out = frame(axis), []
    for i in range(count):
        t = math.radians(sweep * i / count)
        turn = f @ np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]]) @ f.T
        out.append({**m, "points": (m["points"] - at) @ turn.T + at})
    return joined(*out)


def turned(profile, count=32, at=(0, 0, 0), axis=(0, 0, 1), *, ring=False, strip=WHOLE, repeat=1, start=None, wave=None):
    """A lathe. `profile` holds (radius, height) from one end to the other; radius 0 closes an end. With `ring` the profile
    is the closed section of a hoop. In the texture the way round runs to the right, `repeat` times over the strip, and the
    profile runs down. `wave(angle)` gives a factor on the radius, for flutes."""
    p = np.asarray(profile, float)
    rows, points, index = len(p), [], []
    for r, h in p:
        if r < 1e-9:
            index.append([len(points)] * count)
            points.append((0, 0, h))
            continue
        index.append(list(range(len(points), len(points) + count)))
        for k in range(count):
            t = 2 * math.pi * k / count
            s = r * (wave(t) if wave else 1)
            points.append((s * math.cos(t), s * math.sin(t), h))
    steps = rows if ring else rows - 1
    long = [np.hypot(*(p[(i + 1) % rows] - p[i])) for i in range(steps)]
    down = strip[1] + (strip[3] - strip[1]) * np.concatenate([[0], np.cumsum(long)]) / sum(long)
    per, faces, uv = count / repeat, [], []
    for i in range(steps):
        a, b, v, w = index[i], index[(i + 1) % rows], down[i], down[i + 1]
        for k in range(count):
            n, left = (k + 1) % count, (k % per) / per
            u0, u1 = (strip[0] + (strip[2] - strip[0]) * s for s in (left, left + 1 / per))
            if a[0] == a[1] and b[0] == b[1]:
                continue
            if a[0] == a[1]:
                faces.append((a[0], b[n], b[k]))
                uv.append((((u0 + u1) / 2, v), (u1, w), (u0, w)))
            elif b[0] == b[1]:
                faces.append((a[k], a[n], b[0]))
                uv.append(((u0, v), (u1, v), ((u0 + u1) / 2, w)))
            else:
                faces.append((a[k], a[n], b[n], b[k]))
                uv.append(((u0, v), (u1, v), (u1, w), (u0, w)))
    return placed(outward(mesh(points, faces, uv)), at, axis, start)


def swept(path, radius, sides=8, *, strip=WHOLE, repeat=None, wave=None):
    """A round section led along points without twist, ends closed. `radius` is one number or one for each point. The way
    along runs to the right in the texture, once over the strip or again every `repeat` mm. `wave(angle, mm along)` gives a factor
    on the radius: `lambda a, s: .91 + .09 * abs(np.cos(1.5 * (a - 2 * np.pi * s / 34)))` is a rope of three strands."""
    p = np.asarray(path, float)
    n, r = len(p), np.broadcast_to(np.asarray(radius, float), len(path))
    along = np.gradient(p, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    x, across = frame(along[0])[:, 0], []
    for t in along:
        x = unit(x - t * (x @ t))
        across.append(x)
    across = np.array(across)
    other, turn = np.cross(along, across), 2 * np.pi * np.arange(sides) / sides
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    reach = r[:, None] * (wave(turn[None], way[:, None]) if wave else np.ones((1, sides)))
    points = (p[:, None] + reach[..., None] * (np.cos(turn)[None, :, None] * across[:, None] + np.sin(turn)[None, :, None] * other[:, None])).reshape(-1, 3)
    per, (x0, y0, x1, y1), faces, uv = repeat or way[-1], strip, [], []
    for i in range(n - 1):
        a = way[i] % per
        b = a + way[i + 1] - way[i]
        if b > per + 1e-9:              # a step never runs over the end of the strip
            a, b = 0, min(per, b - a)
        u0, u1 = x0 + (x1 - x0) * a / per, x0 + (x1 - x0) * b / per
        for k in range(sides):
            m, v0, v1 = (k + 1) % sides, y0 + (y1 - y0) * k / sides, y0 + (y1 - y0) * (k + 1) / sides
            faces.append((i * sides + k, i * sides + m, (i + 1) * sides + m, (i + 1) * sides + k))
            uv.append(((u0, v0), (u0, v1), (u1, v1), (u1, v0)))
    for end in (range(sides)[::-1], range((n - 1) * sides, n * sides)):
        faces.append(tuple(end))
        uv.append([(x0 + (x1 - x0) * .02 * (1 + math.cos(2 * math.pi * i / sides)), y0 + (y1 - y0) * (.5 + .4 * math.sin(2 * math.pi * i / sides))) for i in end])
    return outward(mesh(points, faces, uv))


def laid(points, faces, strip):
    """Corners laid flat by the main direction of each face, one scale, from the middle of the strip."""
    points, uv = np.asarray(points, float), []
    low, high = points.min(0), points.max(0)
    size, middle, (x0, y0, x1, y1) = np.maximum(high - low, 1e-9), (low + high) / 2, strip
    flat = [(1, 2), (0, 2), (0, 1)]
    scale = min(min((x1 - x0) / size[i], (y1 - y0) / size[j]) for i, j in flat)
    for f in faces:
        q = points[list(f)]
        i, j = flat[int(np.abs(np.cross(q[1] - q[0], q[2] - q[0])).argmax())]
        uv.append([((x0 + x1) / 2 + scale * (c[i] - middle[i]), (y0 + y1) / 2 - scale * (c[j] - middle[j])) for c in q])
    return uv


def taken(points, faces, strip=WHOLE):
    """A mesh made elsewhere, such as `quads.taken(*assemble.load("cut.glb", "case"))` for a part cut in the CAD Python."""
    return mesh(points, faces, laid(points, [tuple(f) for f in faces], strip))


def plate_cap(outline):
    """Faces for a counterclockwise outline, clipping ears at concave corners."""
    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    edge = np.roll(outline, -1, axis=0) - outline
    epsilon = np.ptp(outline, axis=0).max() ** 2 * 1e-12
    turns = cross(np.roll(edge, 1, axis=0), edge)
    if (turns > epsilon).all():
        return [tuple(range(len(outline)))]
    active, faces = list(range(len(outline))), []
    while len(active) > 3:
        for i, b in enumerate(active):
            a, c = active[i - 1], active[(i + 1) % len(active)]
            p, q, r = outline[[a, b, c]]
            if cross(q - p, r - p) <= epsilon:
                continue
            others = outline[[j for j in active if j not in (a, b, c)]]
            inside = ((cross(q - p, others - p) >= -epsilon) &
                      (cross(r - q, others - q) >= -epsilon) &
                      (cross(p - r, others - r) >= -epsilon))
            if not inside.any():
                faces.append((a, b, c))
                active.pop(i)
                break
        else:
            raise ValueError("the plate cap needs a simple, nondegenerate outline")
    p, q, r = outline[active]
    if cross(q - p, r - p) <= epsilon:
        raise ValueError("the plate cap needs a simple, nondegenerate outline")
    return faces + [tuple(active)]


def plate(outline, low, high, at=(0, 0, 0), axis=(0, 0, 1), *, bevel=0., strip=WHOLE, start=None):
    """A flat outline of (x, y) points with thickness from `low` to `high` along the axis and both rims cut by `bevel`."""
    o = np.asarray(outline, float)
    if (o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1]).sum() < 0:
        o = o[::-1]
    n, side = len(o), np.roll(o, -1, 0) - o
    out = np.stack([side[:, 1], -side[:, 0]], 1) / np.linalg.norm(side, axis=1)[:, None]
    before = np.roll(out, 1, 0)
    shift = (before + out) / (1 + (before * out).sum(1))[:, None]
    rings = [(o - shift * bevel, low), (o, low + bevel), (o, high - bevel), (o - shift * bevel, high)] if bevel else [(o, low), (o, high)]
    points = np.concatenate([np.column_stack((r, np.full(n, h))) for r, h in rings])
    last = (len(rings) - 1) * n
    cap = plate_cap(rings[0][0])
    faces = [f[::-1] for f in cap] + [tuple(last + i for i in f) for f in cap]
    faces += [(r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i) for r in range(len(rings) - 1) for i in range(n)]
    return placed(mesh(points, faces, laid(points, faces, strip)), at, axis, start)


def bay(width, height, depth, wall, radius, at=(0, 0, 0), axis=(0, 0, 1), *, steps=4, strip=WHOLE, start=None):
    """A hollow rounded-rectangle shell with a through opening. Its mouth lies at depth zero."""
    if not (0 < wall < radius < min(width, height) / 2 and depth > 0 and steps >= 1):
        raise ValueError("bay needs positive depth, steps and wall < radius < half its smaller side")
    angles = np.radians(np.arange(4)[:, None] * 90 + np.linspace(0, 90, steps + 1))
    centres = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)]) * (np.array([width, height]) / 2 - radius)
    arcs = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    outer = (centres[:, None] + radius * arcs).reshape(-1, 2)
    inner = (centres[:, None] + (radius - wall) * arcs).reshape(-1, 2)
    n = len(outer)
    rings = [(outer, 0), (outer, depth), (inner, depth), (inner, 0)]
    points = np.concatenate([np.column_stack((rim, np.full(n, z))) for rim, z in rings])
    faces = []
    for ring in range(len(rings)):
        here, there = ring * n, (ring + 1) % len(rings) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append((here + i, here + j, there + j, there + i))
    return placed(taken(points, faces, strip), at, axis, start)


def block(size, at=(0, 0, 0), axis=(0, 0, 1), *, bevel=0., strip=WHOLE, start=None):
    """A box by its size and middle, every edge cut by `bevel`."""
    h, b = np.asarray(size, float) / 2, bevel
    if not b:
        return plate([(-h[0], -h[1]), (h[0], -h[1]), (h[0], h[1]), (-h[0], h[1])], -h[2], h[2], at, axis, strip=strip, start=start)
    points, ids, faces, signs = [], {}, [], (-1, 1)

    def corner(sign, k):                                # the corner `sign` as it lies on the side across axis k
        if (sign, k) not in ids:
            ids[sign, k] = len(points)
            points.append([sign[i] * (h[i] - (0 if i == k else b)) for i in range(3)])
        return ids[sign, k]

    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        put = lambda s, a, c: tuple({k: s, i: a, j: c}[n] for n in range(3))
        for s in signs:
            faces.append([corner(put(s, a, c), k) for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        for a in signs:
            for c in signs:
                faces.append([corner(put(-1, a, c), i), corner(put(1, a, c), i), corner(put(1, a, c), j), corner(put(-1, a, c), j)])
    faces += [[corner((x, y, z), k) for k in range(3)] for x in signs for y in signs for z in signs]
    points = np.array(points)
    for n, f in enumerate(faces):                       # a box is convex: outward is away from the middle
        q = points[f]
        if np.cross(q[1] - q[0], q[2] - q[0]) @ q.mean(0) < 0:
            faces[n] = f[::-1]
    return placed(mesh(points, faces, laid(points, faces, strip)), at, axis, start)


def skin(rows, *, strip=WHOLE, thick=0.):
    """A sheet through a grid of points: `rows` are cross sections (ribs), all with the same number of points. The ribs follow
    each other to the right in the texture. `thick` gives the sheet a second side and closes its rim."""
    g = np.asarray(rows, float)
    n, m = g.shape[:2]
    u, v = np.linspace(strip[0], strip[2], n), np.linspace(strip[1], strip[3], m)
    faces = [(i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1) for i in range(n - 1) for j in range(m - 1)]
    place = lambda k: (u[k % (n * m) // m], v[k % (n * m) % m])
    points = g.reshape(-1, 3)
    if thick:
        normal = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1)).reshape(-1, 3)
        normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
        rim = [i * m for i in range(n)] + [(n - 1) * m + j for j in range(1, m)] + [i * m + m - 1 for i in range(n - 2, -1, -1)] + list(range(m - 2, 0, -1))
        points = np.concatenate([points + normal * thick / 2, points - normal * thick / 2])
        faces += [tuple(k + n * m for k in f[::-1]) for f in faces] + [(b, a, a + n * m, b + n * m) for a, b in zip(rim, rim[1:] + rim[:1])]
    made = mesh(points, faces, [[place(k) for k in f] for f in faces])
    return outward(made) if thick else made


def faults(m):
    """What is wrong with a mesh, empty if nothing: numbers that are none, open edges, edges with more than two faces, faces
    without area, neighbours that look in opposite directions."""
    p = m["points"]
    if not np.isfinite(p).all():
        return {"not_a_number": int((~np.isfinite(p)).any(1).sum())}
    size = np.ptp(p, axis=0).max()
    _, same = np.unique(np.round(p / size, 6), axis=0, return_inverse=True)
    same, ways = same.reshape(-1), {}
    for f in m["faces"]:
        ids = [same[i] for i in f]
        ids = [a for a, b in zip(ids, ids[1:] + ids[:1]) if a != b]
        if len(ids) > 2:                    # a face that shrinks to a line at this fineness has no edges of its own
            for a, b in zip(ids, ids[1:] + ids[:1]):
                ways.setdefault((min(a, b), max(a, b)), []).append(a < b)
    t = p[triangles(m)]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    found = {"open_edges": sum(len(w) == 1 for w in ways.values()), "crowded_edges": sum(len(w) > 2 for w in ways.values()),
             "empty_faces": int((area < 1e-12 * size ** 2).sum()), "turned_faces": sum(len(w) == 2 and w[0] == w[1] for w in ways.values())}
    return {k: v for k, v in found.items() if v}


def corners(m):
    """Triangles with their own corners: points, normals (soft across gentle bends, hard at edges over 35 degrees), uv."""
    p, tri, uv, owner = m["points"], [], [], []
    for n, (f, u) in enumerate(zip(m["faces"], m["uv"])):
        for i in range(1, len(f) - 1):
            tri.append((f[0], f[i], f[i + 1]))
            uv.append((u[0], u[i], u[i + 1]))
            owner.append(n)
    tri, uv, owner = np.array(tri), np.array(uv, float), np.array(owner)
    flat = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    whole = np.zeros((len(m["faces"]), 3))
    np.add.at(whole, owner, flat)                       # both halves of a square share one normal
    keep = np.linalg.norm(flat, axis=1) > 0
    tri, uv, flat = tri[keep], uv[keep], whole[owner[keep]]
    one = flat / np.maximum(np.linalg.norm(flat, axis=1), 1e-300)[:, None]
    _, same = np.unique(np.round(p, 5), axis=0, return_inverse=True)
    corner, face = same.reshape(-1)[tri.reshape(-1)], np.repeat(np.arange(len(tri)), 3)
    order = np.argsort(corner, kind="stable")
    group, face, total = corner[order], face[order], flat[face[order]].copy()
    for step in range(1, len(order)):
        pair = np.flatnonzero(group[step:] == group[:-step])
        if not len(pair):
            break
        a, b = pair, pair + step
        near = (one[face[a]] * one[face[b]]).sum(1) > SOFT
        np.add.at(total, a[near], flat[face[b[near]]])
        np.add.at(total, b[near], flat[face[a[near]]])
    normal = np.empty_like(total)
    normal[order] = total / np.maximum(np.linalg.norm(total, axis=1), 1e-300)[:, None]
    return p[tri.reshape(-1)], normal, uv.reshape(-1, 2)


def look(name, looks):
    return next((v for k, v in looks.items() if fnmatch.fnmatch(name, k)), {})


def write(path, parts, looks=None, *, exact_looks=False):
    """One GLB with a node for each part. The first name or pattern of `looks` that fits a part counts: color, metal, rough,
    `shine` (0 to 1, how much a part that is no metal mirrors), `maps` (a folder with color.png, orm.png and, if there is one,
    normal.png as `strips` saves them) and `both_sides`. Set `exact_looks` for a mapping keyed by literal part names."""
    looks, blobs, views, access, meshes, nodes = looks or {}, [], [], [], [], []
    doc = {"asset": {"version": "2.0", "generator": "quads"}, "scene": 0, "materials": [], "images": [], "textures": [], "samplers": [{"wrapS": 10497, "wrapT": 10497}]}
    known, shared = {}, {}

    def put(data, target=None):
        blobs.append(data + b"\0" * (-len(data) % 4))
        views.append({"buffer": 0, "byteOffset": sum(map(len, blobs[:-1])), "byteLength": len(data), **({"target": target} if target else {})})
        return len(views) - 1

    def number(a, kind, target, **more):
        access.append({"bufferView": put(a.tobytes(), target), "componentType": 5125 if a.dtype == np.uint32 else 5126, "count": len(a), "type": kind, **more})
        return len(access) - 1

    def texture(file):
        if file not in shared:
            doc["images"].append({"bufferView": put(Path(file).read_bytes()), "mimeType": "image/png"})
            doc["textures"].append({"source": len(doc["images"]) - 1, "sampler": 0})
            shared[file] = len(doc["textures"]) - 1
        return {"index": shared[file]}

    def material(row):
        key = json.dumps(row, sort_keys=True, default=str)
        if key not in known:
            maps = row.get("maps")
            c = np.array([int(row.get("color", "#ffffff" if maps else "#808080")[i:i + 2], 16) for i in (1, 3, 5)]) / 255
            pbr = {"baseColorFactor": [*np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4).tolist(), 1.], "metallicFactor": float(row.get("metal", 1. if maps else 0.)), "roughnessFactor": float(row.get("rough", 1. if maps else .6))}
            made = {"name": row.get("name", f"look_{len(known)}"), "pbrMetallicRoughness": pbr, "doubleSided": bool(row.get("both_sides"))}
            if maps:
                pbr["baseColorTexture"], pbr["metallicRoughnessTexture"] = texture(f"{maps}/color.png"), texture(f"{maps}/orm.png")
                if Path(f"{maps}/normal.png").is_file():
                    made["normalTexture"] = texture(f"{maps}/normal.png")
            if "shine" in row:
                made["extensions"] = {"KHR_materials_specular": {"specularFactor": float(row["shine"])}}
                doc["extensionsUsed"] = ["KHR_materials_specular"]
            doc["materials"].append(made)
            known[key] = len(known)
        return known[key]

    for name, m in parts.items():
        wrong = faults(m)
        if "not_a_number" in wrong:
            raise ValueError(f"{name}: {wrong['not_a_number']} points are not a number")
        p, n, uv = corners(m)
        p, n = (np.column_stack((a[:, 0], a[:, 2], -a[:, 1])) for a in (p / 1000, n))
        corners_f32 = np.column_stack((p, n, uv)).astype("<f4")
        if not np.isfinite(corners_f32).all():
            raise ValueError(f"{name}: some corner values cannot be represented in the GLB")
        tri = corners_f32[:, :3].astype(float).reshape(-1, 3, 3)
        if not len(tri) or not np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).any(axis=1).all():
            raise ValueError(f"{name}: some triangles cannot be represented at this size and position in the GLB")
        rows, index = np.unique(corners_f32, axis=0, return_inverse=True)
        points = np.ascontiguousarray(rows[:, :3])
        where = {"POSITION": number(points, "VEC3", 34962, min=points.min(0).tolist(), max=points.max(0).tolist()), "NORMAL": number(np.ascontiguousarray(rows[:, 3:6]), "VEC3", 34962),
                 "TEXCOORD_0": number(np.ascontiguousarray(rows[:, 6:]), "VEC2", 34962)}
        row = looks.get(name, {}) if exact_looks else look(name, looks)
        meshes.append({"name": name, "primitives": [{"attributes": where, "indices": number(index.reshape(-1).astype("<u4"), "SCALAR", 34963), "material": material(row)}]})
        nodes.append({"name": name, "mesh": len(meshes) - 1})
    body = b"".join(blobs)
    doc.update(scenes=[{"nodes": list(range(len(nodes)))}], nodes=nodes, meshes=meshes, accessors=access, bufferViews=views, buffers=[{"byteLength": len(body)}])
    doc = {k: v for k, v in doc.items() if v != []}
    head = json.dumps(doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(body)) + struct.pack("<I4s", len(head), b"JSON") + head + struct.pack("<I4s", len(body), b"BIN\0") + body)
    return {"file": str(path), "parts": len(parts), "triangles": sum(len(triangles(m)) for m in parts.values()), "faults": {n: w for n, m in parts.items() if (w := faults(m))}}

"""Keep the legs of a moving figure inside its skirt, coat or apron, on a baked glTF clip (+Y up).

Cloth that hangs over both legs has no bone of its own. Bound to the hips a lifted knee comes through it, bound to the
thighs it turns into trousers. Here it hangs from a net of joints. The cloth solver of clothbake moves the net, held at
the waist, over the legs. So it lies on a lifted thigh and falls from the knee, and the sides and the back stay down.
The result is an ordinary skin that every engine plays.
"""
import time
from types import SimpleNamespace

import numpy as np

PREFIX = "cloth_"
COLUMNS, ROWS = 16, 5       # joints around the waist and from there to the hem
ACROSS, DOWN = 2, 3         # threads of the simulated net for each step between joints
FRAMES = 32                 # frames in which the legs are compared with the cloth
TRIES = 5                   # simulations, each with more room around legs that still come through
SIDE = .42                  # the solver sees every figure with a thigh this long, in metres
MEMORY = .02                # how strongly the cloth keeps its cut, per step of the solver. Without it a wide skirt collapses
SOFTEN = 2                  # passes that even out the net from frame to frame
WAIST = .2                  # the net starts this share of a thigh above the hip: a lifted thigh is higher than its joint
BLEND = .15                 # above it the cloth passes into the body within this share
JOINED = .35                # leg this close to the cloth along the surface is grown together with it and cannot part from it
REACH = .3                  # cloth ends at least this share of a thigh below the hip, so no pair of trousers counts
LIMITS = {"leg_through": .01, "hem_rise": .4, "underside_seen": .1}    # above these the worst frame is a warning


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


# -- the figure -----------------------------------------------------------------------------------
def legs(doc, world):
    """{side: (hip, knee, ankle)} joint nodes, the joint both legs hang from and the upper arms, or None."""
    from biped import gltf_roles

    try:
        roles = gltf_roles(doc, world)
    except (StopIteration, ValueError):
        return None
    chains = {s: [roles.get(f"{r}.{s}") for r in ("upperleg", "lowerleg", "foot")] for s in "lr"}
    if any(i is None for chain in chains.values() for i in chain):
        return None
    parent = {c: i for i, n in enumerate(doc["nodes"]) for c in n.get("children", [])}
    skinned = {i for s in doc["skins"] for i in s["joints"]}

    def above(i):
        while i in parent:
            i = parent[i]
            yield i
    other = set(above(chains["r"][0]))
    hips = next((i for i in above(chains["l"][0]) if i in other and i in skinned), None)
    arms = [roles[r] for r in ("upperarm.l", "upperarm.r") if roles.get(r) is not None]
    return None if hips is None else (chains, hips, arms)


def figure(doc, data):
    """All skinned triangles of the file as one surface. Copies of a vertex at a seam count as one place."""
    from retarget_skin import primitives

    skins = {n["mesh"]: n["skin"] for n in doc["nodes"] if "mesh" in n and "skin" in n}
    parts, points, faces, start = [], [], [], 0
    for (m, _), attrs, positions, tri, joints, weights in primitives(doc, bytes(data)):
        if joints is None or m not in skins:
            continue
        parts.append(SimpleNamespace(attrs=attrs, joints=joints.astype(int), weights=weights.astype(float), skin=skins[m],
                                     at=slice(start, start + len(positions)), positions=positions.astype(float)))
        points.append(positions)
        faces.append(np.asarray(tri, int) + start)
        start += len(positions)
    if not parts:
        return None
    return SimpleNamespace(parts=parts, faces=np.concatenate(faces), count=start)


def bind_matrices(doc, data):
    out = []
    for skin in doc["skins"]:
        if "inverseBindMatrices" in skin:
            accessor = doc["accessors"][skin["inverseBindMatrices"]]
            view = doc["bufferViews"][accessor["bufferView"]]
            start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            values = np.frombuffer(bytes(data[start:start + 64 * accessor["count"]]), "<f4")
            out.append(values.reshape(-1, 4, 4).transpose(0, 2, 1).astype(float))
        else:
            out.append(np.tile(np.eye(4), (len(skin["joints"]), 1, 1)))
    return out


def posed(doc, shape, inverse, world):
    """Vertices of the whole figure for one pose. `world` holds a matrix for each joint node."""
    out = np.empty((shape.count, 3))
    for part in shape.parts:
        joints = doc["skins"][part.skin]["joints"]
        m = np.stack([world[j] for j in joints]) @ inverse[part.skin][:len(joints)]
        p = np.c_[part.positions, np.ones(len(part.positions))]
        moved = np.einsum("vkij,vj->vki", m[part.joints][..., :3, :], p)
        out[part.at] = (moved * part.weights[..., None]).sum(1) / np.maximum(part.weights.sum(1), 1e-9)[:, None]
    return out


def rest_world(doc, order, parent):
    import glbcheck
    world, errors = {}, []
    for i in order:
        local = glbcheck._node_local_matrix(doc["nodes"][i], i, errors)
        if errors:
            raise ValueError(errors[0])
        world[i] = world[parent[i]] @ local if i in parent else local
    return world


def local_samples(doc, data, action, times, order):
    """The local matrix of each joint in each frame. The clip has linear keys, as retarget bakes them."""
    from scipy.spatial.transform import Rotation, Slerp

    import glbcheck

    def keys(i):
        return glbcheck._read_accessor_array(i, doc["accessors"], doc["bufferViews"], [data]).astype(float)
    errors, out, tracks = [], {}, {}
    for channel in action["channels"]:
        track = action["samplers"][channel["sampler"]]
        t, v = keys(track["input"]).ravel(), keys(track["output"])
        path = channel["target"]["path"]
        if path == "weights":
            continue
        if track.get("interpolation", "LINEAR") == "CUBICSPLINE":
            raise ValueError("cubic keys")
        if len(t) == 1:
            values = np.tile(v[:1], (len(times), 1))
        elif path == "rotation":
            values = Slerp(t, Rotation.from_quat(v))(times.clip(t[0], t[-1])).as_quat()
        else:
            values = np.column_stack([np.interp(times, t, axis) for axis in v.T])
        tracks.setdefault(channel["target"]["node"], {})[path] = values
    for i in order:
        rest = glbcheck._node_local_matrix(doc["nodes"][i], i, errors)
        m, moved = np.tile(rest, (len(times), 1, 1)), tracks.get(i, {})
        scale = moved.get("scale", np.linalg.norm(m[:, :3, :3], axis=1))
        basis = (Rotation.from_quat(moved["rotation"]).as_matrix() if "rotation" in moved
                 else m[:, :3, :3] / np.linalg.norm(m[:, :3, :3], axis=1)[:, None, :])
        m[:, :3, :3] = basis * scale[:, None, :]
        if "translation" in moved:
            m[:, :3, 3] = moved["translation"]
        out[i] = m
    if errors:
        raise ValueError(errors[0])
    return out


def joint_order(doc):
    parent = {c: i for i, n in enumerate(doc["nodes"]) for c in n.get("children", [])}
    order = []

    def visit(i):
        chain = [i]
        while chain[-1] in parent:
            chain.append(parent[chain[-1]])
        order.extend(k for k in reversed(chain) if k not in order)
    for skin in doc["skins"]:
        for i in skin["joints"]:
            visit(i)
    return order, parent


# -- what hangs loose -----------------------------------------------------------------------------
def loose(rest, faces, frame, limbs):
    """Triangles of cloth around both legs: cut level by level below the hip, it is a piece that reaches from one leg to
    the other while both legs stand in it as pieces of their own. Trousers and bare legs are cut into one piece for each
    leg. Where legs and cloth are fused, as at the hip of a generated mesh, a point goes to the nearer of both."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    size = max(float(np.ptp(rest, axis=0).max()), 1e-9)
    _, weld = np.unique(np.rint(rest / size * 1e5).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    tri = weld[faces]
    height, across = rest[:, 1][faces], ((rest - frame.middle) @ frame.side)[faces]
    low, high = height.min(1), height.max(1)
    top, bottom = frame.hip + (WAIST + BLEND) * frame.thigh, frame.ankle
    levels = np.linspace(top, bottom, 120)
    limb = {k: (v[faces] > 0).all(1) for k, v in limbs.items()}
    hanging, standing, deepest = np.zeros(len(faces), bool), np.zeros(len(faces), bool), top
    for y in levels:
        cut = np.flatnonzero((low <= y) & (high > y))
        if len(cut) < 2:
            continue
        # Triangles that share a cut edge belong to one piece.
        a, b = tri[cut], np.roll(tri[cut], -1, axis=1)
        over = height[cut] > y
        crossed = over != np.roll(over, -1, axis=1)
        keys = np.minimum(a, b) * (weld.max() + 1) + np.maximum(a, b)
        owner = np.repeat(np.arange(len(cut)), 3).reshape(-1, 3)
        _, edge = np.unique(keys[crossed], return_inverse=True)
        n = len(cut)
        graph = coo_matrix((np.ones(len(edge)), (owner[crossed], edge.reshape(-1) + n)), shape=(n + edge.max() + 1,) * 2)
        label = connected_components(graph, directed=False)[1][:n]
        order = np.argsort(label, kind="stable")
        first = np.flatnonzero(np.r_[True, np.diff(label[order]) != 0])
        left, right = np.minimum.reduceat(across[cut].min(1)[order], first), np.maximum.reduceat(across[cut].max(1)[order], first)
        both = (left < -.5 * frame.half) & (right > .5 * frame.half)
        if not both.any():
            continue
        alone = ~both & (np.abs(left + right) / 2 < 2 * frame.half) & (right - left > .6 * frame.half)
        piece = np.searchsorted(label[order][first], label)
        many = np.bincount(piece)
        part = {k: np.bincount(piece, on[cut]) > .5 * many for k, on in limb.items()}
        if (alone & part["l"]).any() and (alone & part["r"]).any():
            hanging[cut[both[piece]]] = True
            standing[cut[(alone & (part["l"] | part["r"]))[piece]]] = True
            deepest = y
    if deepest >= frame.hip - REACH * frame.thigh:
        return None
    seeds = np.setdiff1d(tri[hanging], tri[standing]), np.setdiff1d(tri[standing], tri[hanging])
    if not all(map(len, seeds)):
        return None
    place = np.zeros((weld.max() + 1, 3))
    place[weld] = rest
    a, b = tri.ravel(), np.roll(tri, -1, axis=1).ravel()
    edges = coo_matrix((np.linalg.norm(place[a] - place[b], axis=1) + 1e-6 * size, (a, b)), shape=(len(place),) * 2).tocsr()
    to_cloth, to_leg = (dijkstra(edges, directed=False, indices=i, min_only=True) for i in seeds)
    cloth = ((to_cloth < to_leg) & (place[:, 1] < top))[weld] & (limbs["arm"] == 0)
    if closed(rest, faces[cloth[faces].all(1)], frame):
        return None
    joined = (to_cloth < JOINED * frame.thigh)[weld] & ~cloth
    return cloth, cloth[faces].all(1), deepest, joined


def closed(rest, faces, frame):
    """Whether the piece has a floor between the legs. Then it is the underside of a stout body and cannot give way."""
    flat = np.stack([(rest - frame.middle) @ frame.side, (rest - frame.middle) @ frame.front], 1)
    a, b, c = flat[faces].transpose(1, 0, 2)
    turn = np.stack([p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0] for p, q in ((a, b), (b, c), (c, a))])
    over = ((turn >= 0).all(0) | (turn <= 0).all(0)) & (np.abs(turn.sum(0)) > 1e-9 * frame.thigh ** 2)
    return bool((over & (rest[faces][..., 1].max(1) < frame.hip)).any())


# -- how much of the leg shows through ------------------------------------------------------------
def crossing(start, end, corners):
    """Which segments cross any of the triangles."""
    hit = np.zeros(len(start), bool)
    low, high = np.minimum(start, end), np.maximum(start, end)
    a, u, v = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    tl, th = corners.min(1), corners.max(1)
    for at in range(0, len(start), 256):
        s = slice(at, at + 256)
        near = ((low[s, None] <= th) & (high[s, None] >= tl)).all(-1)
        i, k = np.nonzero(near)
        if not len(i):
            continue
        way = end[s][i] - start[s][i]
        p = np.cross(way, v[k])
        det = (u[k] * p).sum(1)
        safe = np.where(np.abs(det) < 1e-18, np.inf, det)
        t = start[s][i] - a[k]
        x = (t * p).sum(1) / safe
        q = np.cross(t, u[k])
        y, z = (way * q).sum(1) / safe, (v[k] * q).sum(1) / safe
        good = (x >= 0) & (y >= 0) & (x + y <= 1) & (z > 0) & (z < 1) & np.isfinite(safe)
        hit[at + np.unique(i[good])] = True
    return hit


class Legs:
    """Points on the legs with their way to the bone. Cloth between the two means that the leg has come through."""

    def __init__(self, rest, faces, chains, world, left_out, cloth_faces, limbs, frame):
        self.cloth = faces[cloth_faces]
        weight = np.zeros(len(rest))
        a, b, c = rest[faces].transpose(1, 0, 2)
        np.add.at(weight, faces.ravel(), np.repeat(np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6, 3))
        self.rows = []
        for side, chain in chains.items():
            for k in (0, 1):
                head, tail = world[chain[k]][:3, 3], world[chain[k + 1]][:3, 3]
                bone = tail - head
                at = np.flatnonzero((limbs[side] == k + 1) & ~left_out & (rest[:, 1] < frame.hip - .1 * frame.thigh))
                t = np.clip((rest[at] - head) @ bone / max(bone @ bone, 1e-12), .02, 1)
                through = crossing(rest[at], head + t[:, None] * bone, rest[self.cloth])
                self.rows.append((at[~through], t[~through], chain[k], chain[k + 1], weight[at[~through]]))
        self.points = np.unique(np.concatenate([r[0] for r in self.rows]))

    def share(self, points, world):
        """Share of the leg surface outside the cloth it was under, and those points."""
        total, out, bad = 0, 0, []
        for at, t, a, b, weight in self.rows:
            head, tail = world[a][:3, 3], world[b][:3, 3]
            hit = crossing(points[at], head + t[:, None] * (tail - head), points[self.cloth])
            total, out = total + weight.sum(), out + weight[hit].sum()
            bad.append(at[hit])
        return float(out / max(total, 1e-12)), np.concatenate(bad)


# -- the net of joints ----------------------------------------------------------------------------
def around(points, net):
    """Direction of points seen from the middle of the net, in columns of joints."""
    d = points - net.centre
    return (np.arctan2(d @ net.front, d @ net.side) / (2 * np.pi) * COLUMNS) % COLUMNS


def make_net(rest, cloth, faces, frame):
    """Threads that lie on the resting cloth, from the waist to the hem. `net.points` is (columns, rows, 3)."""
    net = SimpleNamespace(side=frame.side, front=frame.front)
    top = frame.hip + WAIST * frame.thigh
    belt = cloth & (np.abs(rest[:, 1] - top) < .2 * frame.thigh)
    points = rest[belt] if belt.sum() > 8 else rest[cloth]
    x, z = (points - frame.middle) @ frame.side, (points - frame.middle) @ frame.front
    net.centre = frame.middle + frame.side * (x.min() + x.max()) / 2 + frame.front * (z.min() + z.max()) / 2
    net.centre[1] = top
    # Triangles are finer than vertices on a simple model, so take points all over them.
    corners = rest[faces]
    mix = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6
    seen = (mix @ corners).reshape(-1, 3)
    seen = seen[seen[:, 1] < top + .1 * frame.thigh]
    where, height = around(seen, net), seen[:, 1]
    radius = np.hypot((seen - net.centre) @ net.side, (seen - net.centre) @ net.front)
    n, m = COLUMNS * ACROSS, (ROWS - 1) * DOWN + 1
    column = np.arange(n) / ACROSS
    off = np.abs((where - column[:, None] + COLUMNS / 2) % COLUMNS - COLUMNS / 2)
    hem = np.array([height[o < .6].min() if (o < .6).any() else np.nan for o in off])
    hem = np.where(np.isnan(hem), np.nanmedian(hem), hem)
    hem = (np.roll(hem, 1) + 2 * hem + np.roll(hem, -1)) / 4
    turn = column / COLUMNS * 2 * np.pi
    out = np.cos(turn)[:, None] * net.side + np.sin(turn)[:, None] * net.front
    net.hem, net.points = hem, np.empty((n, m, 3))
    for r, s in enumerate(np.linspace(0, 1, m)):
        y = top + (hem - top) * s
        near = np.exp(-(off / .5) ** 2 - ((height - y[:, None]) / (.06 * frame.thigh)) ** 2) + 1e-9 * np.exp(-off)
        wide = (near * radius).sum(1) / near.sum(1)
        net.points[:, r] = net.centre + out * wide[:, None]
        net.points[:, r, 1] = y
    # An open coat has no cloth across its opening.
    span = around(corners.reshape(-1, 3), net).reshape(-1, 3)
    span = span[:, :1] + (span - span[:, :1] + COLUMNS / 2) % COLUMNS - COLUMNS / 2
    low = corners[..., 1].mean(1) < top - .3 * (top - np.median(hem))
    middle = column + .5 / ACROSS
    net.closed = np.array([any(((span.min(1) <= c) & (span.max(1) >= c))[low].any() for c in (v, v - COLUMNS, v + COLUMNS))
                           for v in middle])
    a = np.arange(n * m).reshape(n, m)
    b = np.roll(a, -1, axis=0)
    a, b = a[net.closed], b[net.closed]
    net.faces = np.concatenate([np.stack([a[:, :-1], a[:, 1:], b[:, :-1]], -1).reshape(-1, 3),
                                np.stack([b[:, :-1], a[:, 1:], b[:, 1:]], -1).reshape(-1, 3)])
    return net


def bodies(s, rest, left_out, limbs, net):
    """Balls along both legs: [(joint, next joint, place between them, radius)]."""
    out = []
    lines = net.points[:, 1:].reshape(-1, 3)
    for side, chain in s.chains.items():
        for k in (0, 1):
            head, tail = s.world[chain[k]][:3, 3], s.world[chain[k + 1]][:3, 3]
            bone = tail - head
            p = rest[(limbs[side] == k + 1) & ~left_out]
            if len(p) < 4:
                p = rest[limbs[side] == k + 1]
            if not len(p):
                continue
            t = (p - head) @ bone / (bone @ bone)
            away = np.linalg.norm(p - head - np.clip(t, 0, 1)[:, None] * bone, axis=1)
            for v in np.linspace(.1 if k == 0 else 0, 1, 9 if k == 0 else 8):
                near = np.abs(t - v) < .15
                r = np.percentile(away[near], 85) if near.sum() > 2 else np.median(away)
                room = np.linalg.norm(lines - head - v * bone, axis=1).min()     # at rest the leg stands free in the cloth
                out.append((chain[k], chain[k + 1], v, float(min(r + .03 * s.frame.thigh, max(.95 * room, .5 * r)))))
    return out


def simulated(s, net, balls, extra, fps, loop):
    """The net in every frame of the clip, seen from the resting hips."""
    from capabilities.clothbake.run import simulate

    scale = SIDE / s.frame.thigh
    base = s.world[s.hips]
    back = base @ np.linalg.inv(s.moving[s.hips])
    n, m = net.points.shape[:2]
    # A loop runs in twice, another clip starts from its first pose at rest.
    count = s.count - 1 if loop else s.count
    lead = count * max(1, int(np.ceil(fps / count))) if loop else fps
    frames = np.r_[np.arange(lead) % count, np.arange(s.count)] if loop else np.r_[np.zeros(lead, int), np.arange(s.count)]
    proxies = []
    for (a, b, v, r), more in zip(balls, extra):
        at = s.moving[a][:, :3, 3] * (1 - v) + s.moving[b][:, :3, 3] * v
        at = np.einsum("tij,tj->ti", back[:, :3, :3], at) + back[:, :3, 3]
        start = s.world[a][:3, 3] * (1 - v) + s.world[b][:3, 3] * v
        ease = np.minimum(np.arange(len(frames)) / max(fps // 2, 1), 1)[:, None]     # the legs start where they stand at rest
        proxies.append({"radius": (r + more) * scale, "centers": (start * (1 - ease) + at[frames] * ease) * scale})
    step = {"pins": np.arange(n * m).reshape(n, m)[:, 0], "proxies": proxies, "acceleration": [0, -9.81, 0], "frames": len(frames),
            "fps": fps, "substeps": max(1, round(120 / fps)), "iterations": 10, "damping": .06, "memory": MEMORY}
    path, _ = simulate(step, net.points.reshape(-1, 3) * scale, net.faces)
    path = path[lead:].reshape(s.count, n, m, 3) / scale
    if loop:
        path = path + (path[:1] - path[-1:]) * np.linspace(0, 1, s.count)[:, None, None, None]
    # Cloth that slips off a ball does so within one frame. Each frame takes a part of its neighbours, or that is a twitch.
    for _ in range(SOFTEN):
        ends = (path[-2:-1], path[1:2]) if loop else (path[:1], path[-1:])
        full = np.concatenate([ends[0], path, ends[1]])
        path = (full[:-2] + 2 * full[1:-1] + full[2:]) / 4
    return path


def axes(p):
    """A frame of directions at every joint of a net (..., columns, rows, 3): around, down and out."""
    ring = np.roll(p, -1, -3) - np.roll(p, 1, -3)
    down = np.gradient(p, axis=-2)
    down /= np.maximum(np.linalg.norm(down, axis=-1, keepdims=True), 1e-9)
    ring -= (ring * down).sum(-1, keepdims=True) * down
    ring /= np.maximum(np.linalg.norm(ring, axis=-1, keepdims=True), 1e-9)
    return np.stack([ring, down, np.cross(ring, down)], -1)


def hang(s, rest, cloth, net):
    """Add the joints and bind the cloth to them. It passes from its old weights to the net just above it."""
    doc, base = s.doc, s.world[s.hips]
    ids = []
    for c in range(COLUMNS):
        for r in range(ROWS):
            p = net.points[c * ACROSS, r * DOWN]
            rest_joint = np.eye(4)
            rest_joint[:3, :3], rest_joint[:3, 3] = base[:3, :3], p
            place = np.linalg.solve(base, np.r_[p, 1])[:3]
            doc["nodes"].append({"name": f"{PREFIX}{c:02d}_{r}", "translation": place.tolist(), "rotation": [0, 0, 0, 1]})
            ids.append(len(doc["nodes"]) - 1)
            s.world[ids[-1]] = rest_joint
            s.parent[ids[-1]] = s.hips
    doc["nodes"][s.hips].setdefault("children", []).extend(ids)
    top = net.centre[1]
    blend = np.clip((top + BLEND * s.frame.thigh - rest[:, 1]) / (BLEND * s.frame.thigh), 0, 1) * cloth
    where = around(rest, net)
    hem = np.interp(where, np.arange(len(net.hem) + 1) / ACROSS, np.r_[net.hem, net.hem[0]])
    row = np.clip((top - rest[:, 1]) / (top - hem), 0, 1) * (ROWS - 1)
    for n, skin in enumerate(doc["skins"]):
        if s.hips not in skin["joints"] or not any(p.skin == n and blend[p.at].any() for p in s.shape.parts):
            continue
        old = len(skin["joints"])
        carry = base @ s.inverse[n][skin["joints"].index(s.hips)]
        s.inverse[n] = np.concatenate([s.inverse[n][:old], [np.linalg.inv(s.world[i]) @ carry for i in ids]])
        skin["joints"] = [*skin["joints"], *ids]
        skin["inverseBindMatrices"] = matrices(s.buffer, doc, s.inverse[n])
        for part in s.shape.parts:
            w = blend[part.at]
            if part.skin != n or not w.any():
                continue
            k = part.joints.shape[1]
            c, r = np.floor(where[part.at]).astype(int) % COLUMNS, np.minimum(row[part.at].astype(int), ROWS - 2)
            u, v = where[part.at] % 1, row[part.at] - r
            joints, weights = [part.joints], [part.weights * (1 - w)[:, None]]
            for dc, wc in ((0, 1 - u), (1, u)):
                for dr, wr in ((0, 1 - v), (1, v)):
                    joints.append((old + (c + dc) % COLUMNS * ROWS + r + dr)[:, None])
                    weights.append((w * wc * wr)[:, None])
            joints, weights = np.hstack(joints), np.hstack(weights)
            keep = np.argsort(-weights, axis=1, kind="stable")[:, :k]
            joints, weights = np.take_along_axis(joints, keep, 1), np.take_along_axis(weights, keep, 1)
            weights /= weights.sum(1, keepdims=True)
            part.joints, part.weights = np.where(weights > 0, joints, 0), weights
            for g in range(k // 4):
                cols = slice(4 * g, 4 * g + 4)
                part.attrs[f"JOINTS_{g}"] = vertex_stream(s.buffer, doc, part.joints[:, cols], "<u2", 5123)
                part.attrs[f"WEIGHTS_{g}"] = vertex_stream(s.buffer, doc, part.weights[:, cols], "<f4", 5126)
    return ids


def matrices(buffer, doc, values):
    view = buffer.append(np.asarray(values, "<f4").transpose(0, 2, 1).tobytes())
    doc["accessors"].append(dict(bufferView=view, componentType=5126, count=len(values), type="MAT4"))
    return len(doc["accessors"]) - 1


def vertex_stream(buffer, doc, values, dtype, kind):
    view = buffer.append(np.asarray(values).astype(dtype).tobytes(), 34962)
    doc["accessors"].append(dict(bufferView=view, componentType=kind, count=len(values), type="VEC4"))
    return len(doc["accessors"]) - 1


def moved(s, net, ids, path):
    """Tracks of the joints that follow the net, and their world matrices in every frame."""
    from scipy.spatial.transform import Rotation

    base = s.world[s.hips]
    size = np.linalg.norm(base[:3, :3], axis=0)
    turn, into = base[:3, :3] / size, np.linalg.inv(base)
    pick = path[:, ::ACROSS, ::DOWN]
    bend = axes(pick) @ np.swapaxes(axes(net.points[::ACROSS, ::DOWN]), -1, -2)
    tracks = {}
    for i, node in enumerate(ids):
        c, r = divmod(i, ROWS)
        local = np.tile(np.eye(4), (s.count, 1, 1))
        local[:, :3, :3] = turn.T @ bend[:, c, r] @ turn
        local[:, :3, 3] = pick[:, c, r] @ into[:3, :3].T + into[:3, 3]
        q = Rotation.from_matrix(local[:, :3, :3])
        local[:, :3, :3] = q.as_matrix()
        s.moving[node] = s.moving[s.hips] @ local
        quats = q.as_quat()
        for t in range(1, len(quats)):
            if quats[t] @ quats[t - 1] < 0:
                quats[t] *= -1
        tracks[node, "rotation"], tracks[node, "translation"] = quats, local[:, :3, 3]
    return tracks


def replace_tracks(s, action, ids, fps, tracks):
    import glb_animation

    action["channels"] = [c for c in action["channels"] if c["target"].get("node") not in ids]
    used = sorted({c["sampler"] for c in action["channels"]})
    action["samplers"] = [action["samplers"][i] for i in used]
    for c in action["channels"]:
        c["sampler"] = used.index(c["sampler"])
    glb_animation.append_tracks(s.buffer, s.doc, action, fps, tracks)


# -- how it hangs ---------------------------------------------------------------------------------
class Look:
    """How far the hem rises, and how much of the inner side shows from the front."""

    def __init__(self, rest, cloth_faces, faces, net, frame):
        self.faces, self.on, self.frame, self.net = faces, cloth_faces, frame, net
        a, b, c = rest[faces[cloth_faces]].transpose(1, 0, 2)
        away = (a + b + c) / 3 - net.centre
        away[:, 1] = 0
        self.outward = (np.cross(b - a, c - a) * away).sum(1) >= 0
        used = np.unique(faces[cloth_faces])
        where = around(rest[used], net)
        hem = np.interp(where, np.arange(len(net.hem) + 1) / ACROSS, np.r_[net.hem, net.hem[0]])
        self.edge = used[rest[used, 1] < hem + .06 * frame.thigh]
        self.height, self.length = rest[self.edge, 1], net.centre[1] - np.median(net.hem)
        self.quiet = self.inside(rest)

    def rise(self, points):
        """Highest and mean way of the hem upwards, as a share of the length of the cloth."""
        up = (points[self.edge, 1] - self.height) / self.length
        return float(np.percentile(up, 98)), float(up.mean())

    def inside(self, points, size=160):
        """Share of the visible cloth that shows its inner side from the front at eye level."""
        from capabilities.retexture import raster

        low = points[self.faces][..., 1].min(1) < self.net.centre[1] + self.frame.thigh
        faces, on = self.faces[low], self.on[low]
        p = points[faces]
        x, y, z = p @ self.frame.side, -p[..., 1], -(p @ self.frame.front)
        span = max(np.ptp(x), np.ptp(y), 1e-9)
        xy = np.stack([x - x.min(), y - y.min()], -1) / span * (size - 2) + 1
        seen = raster.fill(xy, (size, size), z)[0]
        seen = np.unique(seen[seen >= 0], return_counts=True)
        k = on[seen[0]]
        hit, many = seen[0][k], seen[1][k]
        a, b, c = p[hit].transpose(1, 0, 2)
        toward = np.cross(b - a, c - a) @ self.frame.front > 0
        out = self.outward[np.cumsum(self.on)[np.flatnonzero(low)[hit]] - 1]
        return float(many[toward != out].sum() / max(many.sum(), 1))


# -- the step -------------------------------------------------------------------------------------
def play(s, action, count, fps):
    """World matrices of every joint in each frame of a clip."""
    local = local_samples(s.doc, s.buffer.data, action, np.arange(count) / fps, s.order)
    s.moving, s.count = {}, count
    for i in s.order:
        s.moving[i] = s.moving[s.parent[i]] @ local[i] if i in s.parent else local[i]


def scene(path, name, count, fps):
    """Everything about the figure and its clip, or None without a pair of legs that stands upright."""
    import glb_animation

    doc = glb_animation.skin(path)
    buffer = glb_animation.binary_buffer(path, doc)
    order, parent = joint_order(doc)
    world = rest_world(doc, order, parent)
    found = legs(doc, world)
    shape = figure(doc, buffer.data)
    if not found or not shape:
        return None
    chains, hips, arms = found
    heads = [world[chains[s][0]][:3, 3] for s in "lr"]
    side = heads[0] - heads[1]
    side[1] = 0
    thigh = np.mean([world[chains[s][0]][1, 3] - world[chains[s][1]][1, 3] for s in "lr"])
    if np.linalg.norm(side) < 1e-6 or thigh <= 0:
        return None                                          # it does not stand upright at rest
    frame = SimpleNamespace(middle=(heads[0] + heads[1]) / 2, side=unit(side), half=np.linalg.norm(side) / 2, thigh=thigh,
                            hip=float(np.mean([h[1] for h in heads])),
                            ankle=float(np.mean([world[chains[s][2]][1, 3] for s in "lr"])))
    frame.front = np.cross(frame.side, [0, 1, 0])
    action, = [a for a in doc["animations"] if a.get("name") == name]
    s = SimpleNamespace(doc=doc, buffer=buffer, order=order, parent=parent, world=world, chains=chains, hips=hips, arms=arms,
                        shape=shape, frame=frame, action=action, inverse=bind_matrices(doc, buffer.data))
    play(s, action, count, fps)
    return s


def limb_of(s):
    """For each side, 1 where a vertex belongs to the thigh, 2 to the shin or foot, 0 elsewhere. The arms count as one."""
    kids = {}
    for c, p in s.parent.items():
        kids.setdefault(p, []).append(c)

    def below(i):
        return {i}.union(*(below(c) for c in kids.get(i, [])))
    out = {}
    for side, (hip, knee, _) in s.chains.items():
        low, all_ = below(knee), below(hip)
        kind = np.zeros(s.shape.count, int)
        for part in s.shape.parts:
            joints = np.array(s.doc["skins"][part.skin]["joints"])
            node = joints[part.joints]
            leg = (np.isin(node, list(all_)) * part.weights).sum(1)
            shin = (np.isin(node, list(low)) * part.weights).sum(1)
            kind[part.at] = np.where(leg > .5, np.where(shin > leg / 2, 2, 1), 0)
        out[side] = kind
    arms = set().union(*(below(i) for i in s.arms))
    out["arm"] = np.zeros(s.shape.count, int)
    for part in s.shape.parts:
        node = np.array(s.doc["skins"][part.skin]["joints"])[part.joints]
        out["arm"][part.at] = (np.isin(node, list(arms)) * part.weights).sum(1) > .5
    return out


def repair(path, name, count, fps, loop=False):
    """Hang loose cloth of the clip `name` from joints that follow a simulated net. Returns the report."""
    began = time.monotonic()
    try:
        s = scene(path, name, count, fps)
    except ValueError as exc:
        return {"cloth": False, "reason": str(exc)}
    if s is None:
        return {"cloth": False, "reason": "no pair of legs with hip, knee and ankle found"}
    rest = posed(s.doc, s.shape, s.inverse, s.world)
    kept = [i for i, n in enumerate(s.doc["nodes"]) if str(n.get("name", "")).startswith(PREFIX)]
    limbs = limb_of(s)
    found = loose(rest, s.shape.faces, s.frame, limbs)
    if found is None:
        return {"cloth": False, "reason": "nothing hangs over both legs"}
    cloth, cloth_faces, _, joined = found
    bones = Legs(rest, s.shape.faces, s.chains, s.world, cloth | joined, cloth_faces, limbs, s.frame)
    net = make_net(rest, cloth, s.shape.faces[cloth_faces], s.frame)
    look = Look(rest, cloth_faces, s.shape.faces, net, s.frame)
    checked = np.unique(np.linspace(0, count - 1, min(count, FRAMES)).round().astype(int))

    def measure():
        rows, bad = [], []
        for t in checked:
            world = {i: m[t] for i, m in s.moving.items()}
            points = posed(s.doc, s.shape, s.inverse, world)
            share, at = bones.share(points, world)
            back = s.world[s.hips] @ np.linalg.inv(world[s.hips])
            points = points @ back[:3, :3].T + back[:3, 3]
            rows.append((share, *look.rise(points), look.inside(points)))
            bad.append(at)
        return np.array(rows), np.concatenate(bad)

    def flaw(rows):
        """One figure for a clip: the worst frame of each measure against its limit. A leg in the cloth is an error and
        counts twice, for over a high thigh the hem of any skirt rises."""
        share, high, _, inside = rows.T
        worst = {"leg_through": 2 * share.max(), "hem_rise": high.max(), "underside_seen": inside.max() - look.quiet}
        return sum(max(worst[k], 0) / limit for k, limit in LIMITS.items())
    before, _ = measure()
    ids = kept if len(kept) == COLUMNS * ROWS else hang(s, rest, cloth, net)
    balls = bodies(s, rest, cloth | joined, limbs, net)
    extra, best = np.zeros(len(balls)), None
    for _ in range(TRIES):
        path_ = simulated(s, net, balls, extra, fps, loop)
        tracks = moved(s, net, ids, path_)
        after, bad = measure()
        if best is None or flaw(after) < flaw(best[1]):
            best = tracks, after, extra.copy()
        if after[:, 0].max() < .001:
            break
        for i, (a, b, v, _) in enumerate(balls):            # more room where the leg came through, finely near the end
            head, tail = s.world[a][:3, 3], s.world[b][:3, 3]
            near = np.linalg.norm(rest[bad] - head - v * (tail - head), axis=1) < .35 * s.frame.thigh
            extra[i] += (.05 if after[:, 0].max() > .012 else .02) * s.frame.thigh * near.any()
    tracks, after, extra = best

    def told(rows):
        share, high, mean, inside = rows.T
        return {"leg_through": {"worst": round(float(share.max()), 4), "mean": round(float(share.mean()), 4)},
                "hem_rise": {"worst": round(float(high.max()), 3), "mean": round(float(mean.mean()), 3)},
                "underside_seen": {"worst": round(float(max(inside.max() - look.quiet, 0)), 3)}}
    if flaw(after) > flaw(before) + .05:
        return {"cloth": False, "reason": "hanging the cloth from joints does not look better, so the clip stays as it was", **told(before)}
    replace_tracks(s, s.action, ids, fps, tracks)
    others = 0 if ids is kept else other_clips(s, net, balls, extra, ids, fps)
    s.buffer.write(path, s.doc)
    return {"cloth": True, "joints": len(ids), "vertices": int(cloth.sum()), "frames_checked": len(checked), "other_clips": others,
            "seconds": round(time.monotonic() - began, 1), "before": told(before), **told(after)}


def other_clips(s, net, balls, extra, ids, fps):
    """The cloth has left its old bones, so clips the model came with need the net as well."""
    done = 0
    for action in s.doc["animations"]:
        ends = [s.doc["accessors"][k["input"]]["max"][0] for k in action["samplers"]]
        if action is s.action or not ends:
            continue
        try:
            play(s, action, round(max(ends) * fps) + 1, fps)
        except ValueError:
            continue
        replace_tracks(s, action, ids, fps, moved(s, net, ids, simulated(s, net, balls, extra, fps, False)))
        done += 1
    return done

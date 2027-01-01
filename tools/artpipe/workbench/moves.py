"""Do parts run into one another, come loose, or does a closed linkage open, over all poses? Numbers only."""
from collections import OrderedDict
from math import prod
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capabilities.retexture.raster import _pixels
from host_info import _physical_ram_mib

GRID = 112          # cells along the longest side of a part
THREADS = int(os.environ.get("OMP_NUM_THREADS") or 4)       # quiet hours set it to 1
FACE_BATCH = 32
MIB = 2**20


def sample(points, faces, step, seed=17):
    """Points spread evenly over the surface, about one per `step` squared, and every corner."""
    tri = points[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    if not area.sum():
        return points
    count = int(np.clip(area.sum() / step ** 2, 200, 400_000))
    rng = np.random.default_rng(seed)
    pick = np.searchsorted(np.cumsum(area) / area.sum(), (np.arange(count) + rng.random(count)) / count).clip(0, len(tri) - 1)
    u, v = rng.random((2, count))
    over = u + v > 1
    u[over], v[over] = 1 - u[over], 1 - v[over]
    return np.concatenate((tri[pick, 0] + u[:, None] * (tri[pick, 1] - tri[pick, 0]) + v[:, None] * (tri[pick, 2] - tri[pick, 0]), np.unique(points[faces].reshape(-1, 3), axis=0)))


def filled(points, faces, low, cell, shape):
    """Which grid points lie inside: turns of the surface around them, asked along three axes, two must agree."""
    votes = np.zeros(shape, np.int8)
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        grid = (points - low) / cell
        flat = grid[:, (a, b)] + .5 + 1.3e-4        # off the lattice, so no ray runs along an edge
        size = shape[a], shape[b]
        turns = np.zeros((size[0] * size[1], shape[axis] + 1), np.int32)
        for start in range(0, len(faces), FACE_BATCH):
            batch = faces[start:start + FACE_BATCH]
            tri = flat[batch]
            u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            way = np.sign(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).astype(np.int32)
            for t, pixel, share in _pixels(tri, size, tolerance=0):
                deep = (grid[batch[t], axis] * share).sum(1)
                np.add.at(turns, (pixel % size[0] * size[1] + pixel // size[0], np.clip(np.ceil(deep), 0, shape[axis]).astype(int)), way[t])
        inside = np.cumsum(turns, 1)[:, :-1].reshape(size[0], size[1], shape[axis]) != 0
        votes += np.moveaxis(inside, 2, axis)
    return votes >= 2


def closed_edges(points, faces):
    """Each edge must have two incident faces traversing it in opposite directions."""
    _, weld = np.unique(points, axis=0, return_inverse=True)
    f = weld.reshape(-1)[faces]
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    _, index, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    if not len(counts) or (counts != 2).any():
        return False
    forward = np.bincount(index.reshape(-1), weights=edges[:, 0] < edges[:, 1], minlength=len(counts))
    return bool((forward == 1).all())


def grid_layout(low, high, room):
    size = (high - low).max()
    cell = max(size / GRID, 1e-9)
    margin = 2 * cell + min(room, size / 4)
    shape = tuple(np.ceil((high - low + 2 * margin) / cell).astype(int) + 1)
    return cell, low - margin, shape


def shell_volume(points, faces):
    tri = points[faces] - points[0]
    return abs(float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6))


class Solid:
    """One stiff part: points on its skin, and at every place near it the distance to the skin, negative inside."""

    def __init__(self, points, faces, room):
        self.low, self.high = points.min(0), points.max(0)
        self.cell, self.start, shape = grid_layout(self.low, self.high, room)
        cell = self.cell
        self.skin = sample(points, faces, cell)
        self.tree = cKDTree(self.skin)
        rng = np.random.default_rng(3)
        self.few = self.skin if len(self.skin) < 12000 else self.skin[rng.choice(len(self.skin), 12000, replace=False)]
        inside = filled(points, faces, self.start, cell, shape)
        self.volume = float(inside.sum() * cell ** 3)
        # A closed part holds the same volume whichever way it is counted; an open sheet holds next to none.
        self.closed = (closed_edges(points, faces) and self.volume > 0
                       and abs(shell_volume(points, faces) / self.volume - 1) < .35)
        far = np.where(inside, ndimage.distance_transform_edt(inside), ndimage.distance_transform_edt(~inside)) * cell
        for start in range(0, shape[0], 8):
            near = np.argwhere(far[start:start + 8] < 3 * cell)
            near[:, 0] += start
            far[tuple(near.T)] = self.tree.query(self.start + near * cell, workers=THREADS)[0]
        self.field = np.where(inside, -far, far).astype(np.float32)

    def at(self, points):
        grid = (points - self.start) / self.cell
        return ndimage.map_coordinates(self.field, grid.T, order=1, mode="constant", cval=np.inf)


def grid_memory(part, rest_bounds, room):
    points, faces = part
    low, high = rest_bounds
    cell, _, shape = grid_layout(low, high, room)
    cells = prod(int(side) for side in shape)
    # Half the squared box diagonal bounds the area of each triangle.
    samples = int(np.clip(len(faces) * np.sum((high - low) ** 2) / (2 * cell**2), 200, 400_000))
    retained = 4 * cells + 128 * (samples + len(points) + 12000)
    # Cover the distance transforms, one raster batch, and the temporary
    # arrays for sampling and welding. Add this to the retained pair.
    plane = prod(sorted(int(side) for side in shape)[-2:])
    scratch = max(96 * cells, 144 * plane * min(len(faces), FACE_BATCH)) + 512 * (
        len(points) + len(faces) + samples)
    return retained, scratch


class GridCache:
    def __init__(self, parts, bounds, room):
        self.parts, self.bounds, self.room = parts, bounds, room
        self.budget = (_physical_ram_mib(available=True) or 0) * MIB // 4
        self.cache = OrderedDict()
        self.bytes = 0

    def drop(self, name):
        if name in self.cache:
            _, reserved = self.cache.pop(name)
            self.bytes -= reserved

    def pair(self, first, second):
        pair = (first, second)
        estimates = {name: grid_memory(self.parts[name], self.bounds[name], self.room) for name in pair}
        reserve = sum(estimates[name][0] for name in pair)
        scratch = max((estimates[name][1] for name in pair if name not in self.cache), default=0)
        if reserve + scratch > self.budget:
            raise MemoryError(f"movement grid memory budget of {self.budget // MIB} MiB cannot fit "
                              f"the estimated {(reserve + scratch + MIB - 1) // MIB} MiB pair")
        pending = sum(estimates[name][0] for name in pair if name not in self.cache)
        for name in tuple(self.cache):
            if self.bytes + pending + scratch <= self.budget:
                break
            if name not in pair:
                self.drop(name)
        for name in pair:
            if name not in self.cache:
                grid = Solid(*self.parts[name], self.room)
                used = estimates[name][0]
                self.cache[name] = grid, used
                self.bytes += used
            self.cache.move_to_end(name)
        return self.cache[first][0], self.cache[second][0]


def between(a, b):
    return np.linalg.inv(a) @ b


def put(m, points):
    return points @ m[:3, :3].T + m[:3, 3]


def collision_probes(a, b, map_b_to_a):
    """Surface probes in the other part's frame, with their signed grid distances."""
    pb = put(map_b_to_a, b.few)
    pa = put(np.linalg.inv(map_b_to_a), a.few)
    return pb, pa, a.at(pb), b.at(pa)


def penetration(a, b, map_b_to_a):
    """Deepest sampled overlap and its point in the frame of a, with the probes of b (in a's frame) and of a (in b's)."""
    pb, pa, da, db = collision_probes(a, b, map_b_to_a)
    if da.min() <= db.min():
        return max(-float(da.min()), 0.), pb[da.argmin()], pb, pa
    return max(-float(db.min()), 0.), a.few[db.argmin()], pb, pa


def reaches(points, tree, linear, probes, reach):
    """Which probes lie within `reach` of the points, and the nearest point of each.

    Near means near in the frame of the points, or near in the world, which `linear` (that frame's
    rotation and scale) sets apart from it wherever a pose shrinks or stretches the part. A gap of
    either kind is a contact, so a scaled pose never parts what is touching in the drawing or in the scene.
    The world's nearest point is searched on its own, since the nearest sample of the frame need not be it."""
    distance, nearest = tree.query(probes, distance_upper_bound=reach)
    hit = np.isfinite(distance)
    if np.linalg.svd(linear, compute_uv=False).min() < 1 - 1e-6 and not hit.all():     # only a shrunk axis brings the world nearer
        unmet = np.flatnonzero(~hit)
        world, closest = cKDTree(points @ linear.T).query(probes[unmet] @ linear.T, distance_upper_bound=reach)
        found = np.isfinite(world)
        hit[unmet[found]], nearest[unmet[found]] = True, closest[found]
    return hit, nearest


def rigid(linear):
    """Whether a pose turns and moves a part without scaling it, so its frame measures the world."""
    return bool(np.abs(linear.T @ linear - np.eye(3)).max() < 1e-6)


def pieces(points, faces, reach):
    """Lumps of one part that hang on nothing of the same part within `reach`."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, same = np.unique(np.round(points / max(np.ptp(points, axis=0).max() * 1e-5, 1e-12)), axis=0, return_inverse=True)
    f = same.reshape(-1)[faces]
    n = same.max() + 1
    lump = connected_components(coo_matrix((np.ones(2 * len(f)), (f[:, [0, 1]].T.reshape(-1), f[:, [1, 2]].T.reshape(-1))), (n, n)), directed=False)[1]
    of_face = lump[f[:, 0]]
    names = np.unique(of_face)
    if len(names) == 1:
        return [points[np.unique(faces)]]
    if len(names) > 400:        # a soup of loose triangles is told by its skin alone
        names = names[np.argsort(-np.bincount(of_face)[names])][:400]
    skins = [sample(points, faces[of_face == k], reach / 2) for k in names]
    label = np.repeat(np.arange(len(skins)), [len(s) for s in skins])
    pairs = cKDTree(np.concatenate(skins)).query_pairs(reach, output_type="ndarray")
    ends = label[pairs]
    ends = np.unique(ends[ends[:, 0] != ends[:, 1]], axis=0)
    group = connected_components(coo_matrix((np.ones(len(ends)), (ends[:, 0], ends[:, 1])), (len(skins),) * 2), directed=False)[1]
    return [np.concatenate([s for s, g in zip(skins, group) if g == k]) for k in range(group.max() + 1)]


def loop(at, a, b, slide=None):
    """How far a joint opens: the best common point of both parts near `at`, and the largest distance over all poses."""
    left = np.concatenate([p[:3, :3] - q[:3, :3] for p, q in zip(a, b)])
    right = np.concatenate([q[:3, 3] - p[:3, 3] - (p[:3, :3] - q[:3, :3]) @ at for p, q in zip(a, b)])
    if slide is not None:       # along the slide the parts may part
        axes = np.array([p[:3, :3] @ slide for p in a])
        free = np.repeat([np.eye(3)], len(a), 0) - np.einsum("ni,nj->nij", axes, axes)
        left, right = np.einsum("nij,njk->nik", free, left.reshape(-1, 3, 3)).reshape(-1, 3), np.einsum("nij,nj->ni", free, right.reshape(-1, 3)).reshape(-1)
    shift = np.linalg.lstsq(left, right, rcond=1e-3)[0]
    gap = np.linalg.norm((left @ shift - right).reshape(-1, 3), axis=1)
    return shift, gap


def axis_direction(axis):
    direction = np.asarray(axis, float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or not direction.any():
        raise ValueError("a movement axis needs three finite numbers and must be nonzero")
    direction = direction / np.abs(direction).max()
    return direction / np.linalg.norm(direction)


def turned(poses, base, axis):
    """Angle about an axis in each pose, counted on from pose to pose, in degrees."""
    axis = axis_direction(axis)
    side = np.cross(axis, [0, 0, 1.] if abs(axis[2]) < .9 else [1., 0, 0])
    side /= np.linalg.norm(side)
    out = []
    for m in poses:
        now = between(base, m)[:3, :3] @ side
        out.append(np.arctan2(np.cross(side, now) @ axis, side @ now))
    return np.degrees(np.unwrap(out))


def posed_bounds(rest, poses, names, reach):
    boxes = np.asarray([rest[name] for name in names])
    centre = boxes.mean(axis=1)
    radius = (boxes[:, 1] - boxes[:, 0]) / 2
    low = np.empty((len(poses), len(names), 3))
    high = np.empty_like(low)
    padding = np.empty((len(poses), 3))
    stretch = np.empty((len(poses), len(names), 3))
    for i, pose in enumerate(poses):
        matrix = np.stack([pose[n][:3] for n in names])
        linear = matrix[:, :, :3]
        mid = np.einsum("nij,nj->ni", linear, centre) + matrix[:, :, 3]
        basis = abs(linear)
        extent = np.einsum("nij,nj->ni", basis, radius)
        # The narrow phase uses a clearance box in the part's local frame.
        # ... and the clearance is at least `reach` in the world, also where poses shrink a part.
        padding[i] = np.maximum(reach * basis.sum(axis=2).max(axis=0), reach)
        stretch[i] = np.linalg.svd(linear, compute_uv=False)
        low[i], high[i] = mid - extent, mid + extent
    return low, high, padding, stretch


def root(parent, name):
    while name != parent[name]:
        parent[name] = parent[parent[name]]
        name = parent[name]
    return name


def link(parent, a, b):
    parent[root(parent, b)] = root(parent, a)


def relative_samples(poses, a, b, bounds, possible, room, clash):
    low, high = bounds[b]
    corners = np.array([[x, y, z] for x in (low[0], high[0])
                        for y in (low[1], high[1]) for z in (low[2], high[2])])
    first = put(between(poses[0][a], poses[0][b]), corners)
    low, high = bounds[a]
    selected, fixed = [], True
    for i, pose in enumerate(poses):
        relative = between(pose[a], pose[b])
        there = put(relative, corners)
        fixed &= bool(np.abs(there - first).max() < .1 * clash)
        if possible[i] and np.all(there.min(0) <= high + room[i]) and np.all(there.max(0) >= low - room[i]):
            selected.append((i, relative))
    return selected, fixed


def metric(linear):
    """What a pose's rotation and scale make of a distance, to five significant digits (empty for a rigid pose).

    Each axis is kept to its own size, so a shared scale changing from .001 to .0015 is told apart while the relative pose
    stays as it was, and noise in an unchanged pose does not split it."""
    if rigid(linear):
        return ()
    gram = linear.T @ linear
    axes = np.maximum(np.diag(gram), 1e-300)
    return (*(float(f"{v:.5g}") for v in axes), *np.round(gram / np.sqrt(np.outer(axes, axes)), 5).ravel())


def measure_pair(sa, sb, samples, reach, height, linears):
    """Deepest overlap, and the poses at which the pair touches. `linears` holds the rotation and scale of
    each part's pose at every sample, which set the world apart from the frame of each part."""
    deepest, seen, touching = (0., 0, None), {}, []
    for (i, way), (la, lb) in zip(samples, linears):
        key = tuple(np.round(way[:3] / np.array([1, 1, 1, height * 1e-5]), 5).ravel()) + (metric(la), metric(lb))
        if key not in seen:
            depth, point, pb, pa = penetration(sa, sb, way)
            near = depth > 0 or reaches(sa.skin, sa.tree, la, pb, reach)[0].any()
            if not (rigid(la) and rigid(lb)):       # the other side's frame and the world can tell apart
                near = near or reaches(sb.skin, sb.tree, lb, pa, reach)[0].any()
            seen[key] = depth, point, near
        depth, point, near = seen[key]
        if near:
            touching.append(i)
        if depth > deepest[0]:
            deepest = depth, i, point
    return deepest, touching


def contact_checks(parts, poses, height, want):
    names = list(parts)
    if not names:
        raise ValueError("the movement check needs at least one part")
    reach, clash = want["loose"], want["clash"]
    rest = {n: (points.min(0), points.max(0)) for n, (points, _) in parts.items()}
    low, high, padding, stretch = posed_bounds(rest, poses, names, reach)
    swept_low, swept_high = low.min(axis=0), high.max(axis=0)
    swept_padding = padding.max(axis=0)
    axis = int(np.argmax(np.ptp(swept_low, axis=0)))
    order = np.argsort(swept_low[:, axis], kind="stable")
    stop = np.searchsorted(swept_low[order, axis], swept_high[:, axis] + swept_padding[axis], side="right")
    parents = np.tile(np.arange(len(names), dtype=np.intp), (len(poses), 1))
    cache = GridCache(parts, rest, 2 * clash)
    rows, unchecked, measured_closed = [], [], {}
    lumps = {}       # the full set of original lumps of a part, and which of them touch a neighbour at pose 0
    for name, part in parts.items():
        found = pieces(*part, reach)
        if len(found) > 1:
            points = np.concatenate(found)
            lumps[name] = {"points": points, "tree": cKDTree(points), "attached": np.zeros(len(found), bool),
                           "label": np.repeat(np.arange(len(found)), [len(k) for k in found])}

    def attach(lump, solid, mine, theirs):
        """Mark every lump of the part with pose `mine` that touches the neighbour `solid` with pose `theirs`.

        Each contact is judged on the same full set of lumps, so no neighbour can use up another one's lump."""
        points = put(np.linalg.inv(theirs) @ mine, lump["points"])
        hit = reaches(solid.skin, solid.tree, theirs[:3, :3], points, reach)[0] | (solid.at(points) < 0)
        back, nearest = reaches(lump["points"], lump["tree"], mine[:3, :3],
                                put(np.linalg.inv(mine) @ theirs, solid.few), reach)
        lump["attached"][np.unique(np.concatenate((lump["label"][hit], lump["label"][nearest[back]])))] = True

    def assess(a, b, samples):
        sa, sb = cache.pair(a, b)
        measured_closed[a], measured_closed[b] = sa.closed, sb.closed
        if samples[0][0] == 0:
            for name, solid, mine, theirs in ((a, sb, poses[0][a], poses[0][b]), (b, sa, poses[0][b], poses[0][a])):
                if name in lumps:
                    attach(lumps[name], solid, mine, theirs)
        linears = [(poses[i][a][:3, :3], poses[i][b][:3, :3]) for i, _ in samples]
        return measure_pair(sa, sb, samples, reach, height, linears)

    for index, first in enumerate(order):
        possible = order[index + 1:stop[first]]
        overlaps = ((swept_low[possible] <= swept_high[first] + swept_padding) &
                    (swept_high[possible] >= swept_low[first] - swept_padding)).all(axis=1)
        for second in possible[overlaps]:
            i, j = sorted((first, second))
            a, b = names[i], names[j]
            at_pose = ((low[:, i] <= high[:, j] + padding) & (high[:, i] >= low[:, j] - padding)).all(axis=1)
            # The local frame of a measures `reach` as `reach` over its smallest scale in the world, and the
            # clearance of b in the frame of a grows with the largest scale of b.
            # Never below `reach`. Both scales are bounded before the division, so it cannot overflow for any valid
            # scale, and a very small valid pose still gets a very large, finite room.
            ratio = np.minimum(np.maximum(1, stretch[:, j].max(axis=1)), 1e150) / np.maximum(stretch[:, i].min(axis=1), 1e-150)
            room = reach * np.clip(ratio, 1, 1e150)
            samples, fixed = relative_samples(poses, a, b, rest, at_pose, room, clash)
            if not samples:
                continue
            try:
                (depth, at, point), touching = assess(a, b, samples)
            except MemoryError as error:
                unchecked.append({"parts": [a, b], "status": "not checked", "first_pose": samples[0][0],
                                  "reason": str(error) or "movement grid allocation failed"})
                # Possible contact is enough to withhold a loose-part finding.
                for at, _ in samples:
                    link(parents[at], i, j)
                if samples[0][0] == 0:
                    for name in (a, b):
                        if name in lumps:
                            lumps[name]["attached"][:] = True
                continue
            for at_pose_index in touching:
                link(parents[at_pose_index], i, j)
            if depth > clash:
                rows.append({"parts": [a, b], "depth_pct": round(100 * float(depth) / height, 2),
                             "pose": at, "at": np.round(put(poses[at][a], point[None])[0], 4).tolist(), "still": fixed})
        cache.drop(names[first])

    loose, reported = [], set()
    for at, parent in enumerate(parents):
        anchor = root(parent, 0)
        left = {name for i, name in enumerate(names) if root(parent, i) != anchor}
        if len(left) > len(names) / 2:
            left = set(names) - left
        for name in sorted(left - reported):
            loose.append({"part": name, "pose": at})
        reported.update(left)
    loose.extend({"part": name, "pose": 0, "lumps": int((~lump["attached"]).sum()), "of": len(lump["attached"])}
                 for name, lump in lumps.items() if not lump["attached"].all())
    open_surfaces = []
    for name, (points, faces) in parts.items():
        closed = measured_closed.get(name)
        if closed is None:
            closed = closed_edges(points, faces) and shell_volume(points, faces) > 0
        if not closed:
            open_surfaces.append(name)
    order_by_name = {name: i for i, name in enumerate(names)}
    rows.sort(key=lambda row: [order_by_name[name] for name in row["parts"]])
    return rows, loose, open_surfaces, unchecked, cache.budget


def check(parts, poses, height, limits, joints=(), drives=(), ranges=()):
    """All faults over all poses. `parts` {name: (points, faces)}, `poses` [{name: matrix}], lengths in the unit of `parts`.

    limits in percent of `height`: clash, loose, loop; bend is the largest leftover of a part that should be stiff."""
    want = {k: limits[k] * height / 100 for k in ("clash", "loose", "loop")}
    names = list(parts)
    pct = lambda v: round(100 * float(v) / height, 2)
    poses = poses or [{n: np.eye(4) for n in names}]
    rows, loose, open_surfaces, unchecked_pairs, grid_budget = contact_checks(parts, poses, height, want)
    clashes = [r for r in rows if not r["still"]]
    opened, series = [], {n: [p[n] for p in poses] for n in names}
    for j in joints:
        lost = [n for n in (j["a"], j["b"]) if n not in parts]
        if lost:
            opened.append({"joint": [j["a"], j["b"]], "missing": lost})
            continue
        direction = axis_direction(j["axis"])
        shift, gap = loop(np.array(j["at"], float), series[j["a"]], series[j["b"]], direction if j["type"] == "slide" else None)
        side = shift - np.dot(shift, direction) * direction
        if gap.max() > want["loop"] or np.linalg.norm(side) > 5 * height / 100:
            opened.append({"joint": [j["a"], j["b"]], "opens_pct": pct(gap.max()), "pose": int(gap.argmax()), "pin_off_pct": pct(np.linalg.norm(side))})
    wrong, unchecked_drives = [], []
    for d in drives:
        pair = [d["a"], d["b"]]
        frame = d.get("frame")
        required = pair if frame is None else [*pair, frame]
        missing = [name for name in dict.fromkeys(required) if name not in parts]
        if missing:
            wrong.append({"parts": pair, "missing": missing})
            continue
        frames = [np.eye(4)] * len(poses) if frame is None else [np.linalg.inv(m) for m in series[frame]]
        ta, tb = (turned([inv @ m for inv, m in zip(frames, series[name])], np.eye(4), d["axis"]) for name in pair)
        travel = float(np.ptp(ta))
        if travel <= 1:
            unchecked_drives.append({"parts": pair, "input_turn_degrees": round(travel, 4),
                                     "reason": "sample more than one degree of input rotation to measure the drive ratio"})
            continue
        fit = np.polyfit(ta, tb, 1)
        real = fit[0]
        if abs(real - d["ratio"]) > limits["ratio"] / 100 * abs(d["ratio"]) or np.abs(tb - np.polyval(fit, ta)).max() > 1.5:
            wrong.append({"parts": pair, "ratio": round(float(real), 3), "wanted": d["ratio"]})
    for r in ranges:
        part, reference = r["part"], r.get("to")
        if part not in parts:
            wrong.append({"part": part, "missing": True})
            continue
        if reference is not None and reference not in parts:
            wrong.append({"part": part, "missing_to": reference})
            continue
        way = series[part] if reference is None else [between(base, m) for base, m in zip(series[reference], series[part])]
        if "turn" in r:
            done = np.ptp(turned(way, way[0], r["axis"]))
        else:
            direction = axis_direction(r["axis"])
            done = np.ptp([m[:3, 3] @ direction for m in way])
        need = r.get("turn", r.get("move"))
        if done < need * (1 - limits["range"] / 100):
            wrong.append({"part": r["part"], "moves": round(float(done), 4), "wanted": need})
    status = "fail" if clashes or loose or opened or wrong else (
        "not checked" if open_surfaces or unchecked_drives or unchecked_pairs else "pass")
    return {"status": status, "poses": len(poses), "clashes": clashes, "still_overlaps": [r for r in rows if r["still"]],
            "loose": loose, "open_joints": opened, "wrong_movement": wrong, "open_surfaces": open_surfaces,
            "unchecked_drives": unchecked_drives, "unchecked_pairs": unchecked_pairs, "grid_budget_bytes": grid_budget}

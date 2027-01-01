"""Close a hole in a surface: a new sheet that ends exactly on the rim and carries on the surface around it."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree

from workbench.triangle_tree import njit

MOST = 2500               # new points inside one hole


def rims(faces):
    """Closed loops of vertex numbers along the open edges, each in the direction of the faces beside it."""
    ends = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    ends = ends[ends[:, 0] != ends[:, 1]]
    key = np.sort(ends, 1)
    _, which, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    ends = ends[count[which.reshape(-1)] == 1]
    after = {}
    for a, b in ends.tolist():
        after.setdefault(a, []).append(b)
    loops = []
    while after:
        start = next(iter(after))
        path, place, here = [start], {start: 0}, start
        while here in after:
            here_next = after[here].pop()
            if not after[here]:
                del after[here]
            here = here_next
            if here in place:                          # a loop closes, also where two holes touch in one point
                loops.append(path[place[here]:])
                for p in path[place[here] + 1:]:
                    place.pop(p)
                path = path[:place[here] + 1]
            else:
                place[here] = len(path)
                path.append(here)
    return [np.array(loop) for loop in loops if len(loop) >= 3]


def inside_polygon(points, polygon):
    """Even-odd rule for many points."""
    a, b = polygon, np.roll(polygon, -1, axis=0)
    out = np.zeros(len(points), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 != y1:
            cross = (points[:, 1] >= min(y0, y1)) & (points[:, 1] < max(y0, y1))
            out ^= cross & (points[:, 0] < x0 + (points[:, 1] - y0) * (x1 - x0) / (y1 - y0))
    return out


def grid(low, high, step):
    rows = np.arange(low[1], high[1] + step, step * .866)
    return np.array([(x + (i % 2) * step / 2, y) for i, y in enumerate(rows) for x in np.arange(low[0], high[0] + step, step)])


def away_from_rim(points, rim, gap):
    """Remove grid points too close to a rim segment, using bounded temporary arrays."""
    tree = cKDTree(points)
    keep = np.ones(len(points), bool)
    starts, ends = rim, np.roll(rim, -1, 0)
    for first in range(0, len(rim), 128):
        start, end = starts[first:first + 128], ends[first:first + 128]
        along = end - start
        length = np.linalg.norm(along, axis=1)
        reach = np.nextafter(gap + length / 2, np.inf)
        candidates = tree.query_ball_point(start + along / 2, reach, return_sorted=False)
        count = np.fromiter(map(len, candidates), dtype=int)
        if not count.any():
            continue
        edge = np.repeat(np.arange(len(start)), count)
        row = np.concatenate(candidates).astype(np.intp)
        delta, line = points[row] - start[edge], along[edge]
        fraction = np.clip((delta * line).sum(1) / np.maximum(length[edge] ** 2, 1e-12), 0, 1)
        distance = np.sum((delta - fraction[:, None] * line) ** 2, axis=1)
        keep[row[distance <= gap ** 2]] = False
    return points[keep]


def proper(faces, loops, count):
    """True for one sheet whose free edges are exactly the given loops."""
    want = {tuple(sorted(e)) for loop in loops for e in zip(loop, np.roll(loop, -1))}
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    edges, times = np.unique(edges, axis=0, return_counts=True)
    free = {tuple(e) for e in edges[times == 1].tolist()}
    return times.max(initial=0) <= 2 and free == want and len(np.unique(faces)) == count


def part_ways(points, faces, joined):
    """The same sheet without inner edges between rim points that an edge of the old surface joins already."""
    faces, count = [list(f) for f in np.asarray(faces).tolist()], len(joined)
    added = []
    for _ in range(4 * count):
        sides = {}
        for k, f in enumerate(faces):
            for a, b in zip(f, f[1:] + f[:1]):
                sides[a, b] = k
        bad = next(((a, b) for a, b in sides if a < b < count and (b, a) in sides and joined[a, b]), None)
        if bad is None:
            break
        a, b = bad
        one, two = sides[a, b], sides[b, a]
        c, d = (next(v for v in faces[k] if v not in bad) for k in (one, two))
        known = (c, d) in sides or (d, c) in sides or (max(c, d) < count and joined[c, d])
        if c != d and not known:                      # the other diagonal of the two triangles
            faces[one], faces[two] = [a, d, c], [d, b, c]
        else:
            new = len(points) + len(added)
            added.append((points[a] + points[b]) / 2)
            faces[one], faces[two] = [a, new, c], [b, new, d]
            faces += [[new, b, c], [new, a, d]]
    return (np.vstack((points, added)) if added else points), np.array(faces)


def sheet(rim, step):
    """(points, faces) of a raw sheet over one loop. The first points are the loop, and its edges stay whole."""
    count = len(rim)
    loop = np.arange(count)
    middle = rim.mean(0)
    _, _, axes = np.linalg.svd(rim - middle, full_matrices=False)
    flat = (rim - middle) @ axes[:2].T
    around = np.linalg.norm(np.roll(rim, -1, 0) - rim, axis=1)
    for way in ("plane", "disc"):
        if way == "disc":
            angle = 2 * np.pi * np.r_[0, np.cumsum(around)[:-1]] / around.sum()
            flat = around.sum() / (2 * np.pi) * np.column_stack((np.cos(angle), np.sin(angle)))
        low, high = flat.min(0), flat.max(0)
        gap = max(step, np.sqrt(max(np.prod(high - low), 1e-12) / MOST))
        inner = grid(low, high, gap)
        inner = inner[inside_polygon(inner, flat)]
        if len(inner):
            inner = away_from_rim(inner, flat, .55 * gap)
        every = np.vstack((flat, inner.reshape(-1, 2)))
        try:
            faces = Delaunay(every).simplices
        except Exception:                             # all points on one line
            continue
        faces = faces[inside_polygon(every[faces].mean(1), flat)]
        a, b = every[faces[:, 1]] - every[faces[:, 0]], every[faces[:, 2]] - every[faces[:, 0]]
        faces = faces[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-12]
        if len(faces) and proper(faces, [loop], len(every)):
            return np.vstack((rim, np.tile(middle, (len(inner), 1)))), faces
    return np.vstack((rim, middle)), np.column_stack((loop, np.roll(loop, -1), np.full(count, count)))


def tube(one, two, step):
    """(points, faces) of a raw sleeve between two loops."""
    length = lambda p: np.r_[0, np.cumsum(np.linalg.norm(np.roll(p, -1, 0) - p, axis=1))]
    far = np.linalg.norm(one.mean(0) - two.mean(0))
    best = None
    for turned in (two, two[::-1]):                   # the shift and direction with the least twist
        a, b = length(one), length(turned)
        at = np.linspace(0, 1, 48, endpoint=False)
        sample = lambda p, s, shift=0.: np.column_stack([np.interp((at + shift) % 1 * s[-1], s, np.r_[p[:, k], p[:1, k]]) for k in range(3)])
        for shift in np.linspace(0, 1, 48, endpoint=False):
            twist = np.linalg.norm(sample(one, a) - sample(turned, b, shift), axis=1).sum()
            if best is None or twist < best[0]:
                best = twist, turned, shift
    _, turned, shift = best
    a, b = length(one), length(turned)
    circle = lambda s, radius, shift=0.: radius * np.column_stack((np.cos(2 * np.pi * (s[:-1] / s[-1] - shift)), np.sin(2 * np.pi * (s[:-1] / s[-1] - shift))))
    rows = int(np.clip(round(far / step), 1, 60))
    around = int(np.clip(round(max(a[-1], b[-1]) / step), 8, MOST // rows))
    outer, inner = circle(a, 2.), circle(b, 1., shift)
    rings = [np.column_stack((r * np.cos(t), r * np.sin(t))) for i in range(1, rows)
             for r in [2 - i / rows] for t in [2 * np.pi * (np.arange(around) + .5 * (i % 2)) / around]]
    flat = np.vstack((outer, inner, *rings))
    faces = Delaunay(flat).simplices
    n, m = len(one), len(turned)
    faces = faces[~((faces >= n) & (faces < n + m)).all(1)]
    loops = [np.arange(n), np.arange(n, n + m)]
    if not proper(faces, loops, len(flat)):
        raise ValueError("the two rims are too uneven to join")
    start = np.tile((one.mean(0) + two.mean(0)) / 2, (len(flat) - n - m, 1))
    return np.vstack((one, turned, start)), faces


def loft(one, two, axis, tangent, rows, around):
    """Join two rims in perimeter order, carrying matching sharp corners and their tangents across the gap."""
    def profile(points):
        edges = np.roll(points, -1, axis=0) - points
        edge = edges / np.linalg.norm(edges, axis=1)[:, None]
        turn = (np.roll(edge, 1, axis=0) * edge).sum(1)
        length = np.r_[0, np.cumsum(np.linalg.norm(edges, axis=1))]
        return length[:-1] / length[-1], np.flatnonzero(turn < .75)

    def sample(values, phase, at):
        return np.column_stack([np.interp(at, phase, column, period=1) for column in values.T])

    first, corners = profile(one)
    trial = np.arange(64) / 64
    base = sample(one, first, trial)
    transverse = np.eye(3) - np.outer(axis, axis)
    best = None
    for indices in (np.arange(len(two)), np.arange(len(two) - 1, -1, -1)):
        face = two[indices]
        phase, bends = profile(face)
        candidates = [phase - offset for offset in trial]
        if 2 <= len(corners) == len(bends):
            # Map each interval between aligned sharp corners by its own arc length.
            a, b = (one[corners] - one.mean(0)) @ transverse, (face - face.mean(0)) @ transverse
            anchors = min((np.roll(bends, n) for n in range(len(bends))),
                          key=lambda ids: np.linalg.norm(a - b[ids], axis=1).sum())
            positions = (phase[anchors] - phase[anchors[0]]) % 1
            candidates = [np.interp((phase - phase[anchors[0]]) % 1,
                                    np.r_[positions, 1.], np.r_[first[corners], first[corners[0]] + 1])]
        for last in candidates:
            delta = (base - sample(face, last, trial)) @ transverse
            cost = np.linalg.norm(delta, axis=1).mean()
            if best is None or cost < best[0]:
                best = cost, indices, last
    _, order, last = best
    turned = two[order]
    angles = np.arange(around) / around
    if len(corners):
        angles = angles[np.min(np.abs((angles[:, None] - first[corners] + .5) % 1 - .5), axis=1) > .3 / around]
        angles = np.sort(np.r_[angles, first[corners]])
    start, end = sample(one, first, angles), sample(turned, last, angles)
    chord = end - start
    a = tangent(0, start, chord)
    b = tangent(1, end, chord)
    rings = [first, *([angles] * (rows - 1)), last]
    size = len(one) + len(two)
    starts = [0, *(size + i * len(angles) for i in range(rows - 1)), len(one)]
    faces = np.vstack([stitch(p, q, i, j) for p, q, i, j in zip(rings, rings[1:], starts, starts[1:])])
    interior = [start + t * chord + t * (1 - t) * ((1 - t) * (a - chord) - t * (b - chord))
                for t in np.arange(1, rows) / rows]
    return np.vstack((one, turned, *interior)), faces, order


def stitch(p, q, first, second):
    """Triangulate an annulus by walking its two boundaries in matched perimeter order."""
    def around(parameters, start):
        turn = np.argsort(parameters % 1)
        phase = parameters[turn] % 1
        return np.r_[phase[-1] - 1, phase], start + np.r_[turn[-1], turn]

    p, a = around(p, first)
    q, b = around(q, second)
    i = j = 0
    faces = []
    while i < len(p) - 1 or j < len(q) - 1:
        if j == len(q) - 1 or (i < len(p) - 1 and p[i + 1] <= q[j + 1]):
            faces.append((a[i], a[i + 1], b[j]))
            i += 1
        else:
            faces.append((a[i], b[j + 1], b[j]))
            j += 1
    return np.asarray(faces)


@njit(cache=True)
def _least(rim, banned):
    """For each pair i < j the corner k between them that gives the least area over the loop from i to j."""
    count = len(rim)
    cost, pick = np.zeros((count, count)), np.full((count, count), -1, np.int32)
    for wide in range(2, count):
        for i in range(count - wide):
            j, best, corner = i + wide, np.inf, i + 1
            ax, ay, az = rim[j, 0] - rim[i, 0], rim[j, 1] - rim[i, 1], rim[j, 2] - rim[i, 2]
            for k in range(i + 1, j):
                sofar = cost[i, k] + cost[k, j]
                if sofar >= best:
                    continue
                bx, by, bz = rim[k, 0] - rim[i, 0], rim[k, 1] - rim[i, 1], rim[k, 2] - rim[i, 2]
                x, y, z = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
                sofar += .5 * np.sqrt(x * x + y * y + z * z)
                if sofar < best:
                    best, corner = sofar, k
            cost[i, j], pick[i, j] = best + (1e9 if banned[i, j] and wide < count - 1 else 0.), corner
    return pick


def strip(rim, step, banned):
    """(points, faces) of the sheet with the least area over a loop, for long narrow seams. `banned` are pairs of rim points
    that an edge joins already."""
    pick, stack, faces = _least(np.ascontiguousarray(rim), banned), [(0, len(rim) - 1)], []
    while stack:
        i, j = stack.pop()
        if j - i > 1:
            k = int(pick[i, j])
            faces.append((i, k, j))
            stack += [(i, k), (k, j)]
    return split_long(rim, np.array(faces), step)


def ribbon(one, two, step, banned):
    """(points, faces) of the band between two loops that run beside each other."""
    far, near = cKDTree(two).query(one)
    i = int(far.argmin())
    j = int(near[i])
    first, second = (i + np.arange(len(one) + 1)) % len(one), (j + np.arange(len(two) + 1)) % len(two) + len(one)
    path, points = np.concatenate((first, second)), np.vstack((one, two))      # cut open along the shortest way across
    closed = banned[np.ix_(path, path)] | (path[:, None] == path)
    _, faces = strip(points[path], np.inf, closed)
    return split_long(points, path[faces], step)


def split_long(rim, faces, step):
    """Split long inner edges, each time the longest ones of their triangles."""
    points = rim
    for _ in range(40):
        ends = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]], 2)
        edge, which, times = np.unique(ends.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True)
        which = which.reshape(-1, 3)
        long = np.where(times == 2, np.linalg.norm(points[edge[:, 0]] - points[edge[:, 1]], axis=1), 0)
        top = which[np.arange(len(faces)), long[which].argmax(1)]
        chosen = (np.bincount(top, minlength=len(edge)) == 2) & (long > 1.6 * step)
        if not chosen.any() or len(points) > len(rim) + MOST:
            break
        new = np.full(len(edge), -1)
        new[chosen] = len(points) + np.arange(chosen.sum())
        points = np.vstack((points, points[edge[chosen]].mean(1)))
        side = long[which].argmax(1)
        row = np.flatnonzero(chosen[top])
        a, b, c = (faces[row, (side[row] + k) % 3] for k in range(3))
        middle = new[top[row]]
        faces = np.vstack((np.delete(faces, row, 0), np.column_stack((a, middle, c)), np.column_stack((middle, b, c))))
    return points, faces


def joins(one, two, step):
    """Can a sleeve run between these two loops?"""
    try:
        tube(one, two, step)
    except ValueError:
        return False
    return True


def laplace(points, faces, plain=False):
    """Cotangent weights, kept positive so that no point leaves its neighbours."""
    rows, columns, value = [], [], []
    for k in range(3):
        i, j, o = faces[:, k], faces[:, (k + 1) % 3], faces[:, (k + 2) % 3]
        u, v = points[i] - points[o], points[j] - points[o]
        cot = np.ones(len(faces)) if plain else (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12)
        cot = np.clip(cot, .05, 20) / 2
        rows += [i, j]
        columns += [j, i]
        value += [cot, cot]
    matrix = coo_matrix((np.concatenate(value), (np.concatenate(rows), np.concatenate(columns))), shape=(len(points),) * 2).tocsr()
    return diags(np.asarray(matrix.sum(1)).ravel()) - matrix


def masses(points, faces):
    area = np.linalg.norm(np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]), axis=1) / 6
    return np.maximum(np.bincount(faces.ravel(), np.repeat(area, 3), len(points)), 1e-12)


def solve(matrix, points, free):
    fixed = ~free
    answer = points.copy()
    right = -matrix[free][:, fixed] @ points[fixed]
    answer[free] = np.column_stack([spsolve(matrix[free][:, free].tocsc(), right[:, k]) for k in range(3)])
    return answer


def shape(points, faces, rim_count, around_points, around_faces):
    """(taut sheet, sheet that carries on the surroundings): positions of `points` with the rim held.
    `around_faces` are the triangles next to the rim; numbers below `rim_count` mean the rim, others `around_points`."""
    count = len(points)
    free = np.zeros(count, bool)
    free[rim_count:] = True
    if not free.any():
        return points, points
    taut = solve(laplace(points, faces, plain=True), points, free)
    taut = solve(laplace(taut, faces), taut, free)
    joined = np.where(around_faces < rim_count, around_faces, around_faces - rim_count + count)
    all_faces = np.vstack((faces, joined))
    all_points = np.vstack((taut, around_points))
    held = np.r_[free, np.zeros(len(around_points), bool)]
    for _ in range(2):
        stiff = laplace(all_points, all_faces)
        all_points = solve((stiff.T @ diags(1 / masses(all_points, all_faces)) @ stiff).tocsr(), all_points, held)
    return taut, all_points[:count]


@njit(cache=True)
def winding(points, triangles):
    """How often the surface wraps each point: about 1 inside, about 0 outside, also where the surface has gaps."""
    out = np.zeros(len(points))
    for i in range(len(points)):
        total = 0.
        for t in range(len(triangles)):
            a0, a1, a2 = triangles[t, 0, 0] - points[i, 0], triangles[t, 0, 1] - points[i, 1], triangles[t, 0, 2] - points[i, 2]
            b0, b1, b2 = triangles[t, 1, 0] - points[i, 0], triangles[t, 1, 1] - points[i, 1], triangles[t, 1, 2] - points[i, 2]
            c0, c1, c2 = triangles[t, 2, 0] - points[i, 0], triangles[t, 2, 1] - points[i, 1], triangles[t, 2, 2] - points[i, 2]
            a, b, c = np.sqrt(a0*a0+a1*a1+a2*a2), np.sqrt(b0*b0+b1*b1+b2*b2), np.sqrt(c0*c0+c1*c1+c2*c2)
            top = a0*(b1*c2-b2*c1) - a1*(b0*c2-b2*c0) + a2*(b0*c1-b1*c0)
            low = a*b*c + (a0*b0+a1*b1+a2*b2)*c + (a0*c0+a1*c1+a2*c2)*b + (b0*c0+b1*c1+b2*c2)*a
            total += np.arctan2(top, low)
        out[i] = total / (2 * np.pi)
    return out


def within(points, triangles, most=300):
    """Share of a sample of points that lie inside the shape or on its skin."""
    some = points[np.linspace(0, len(points) - 1, min(most, len(points))).astype(int)] if len(points) else points
    return float((winding(some, triangles) > .35).mean()) if len(some) else 1.


def facing_away(points, directions, triangles, most=60):
    """Share of a sample of rays that leave without meeting any of the triangles."""
    some, free = np.linspace(0, len(points) - 1, min(most, len(points))).astype(int), 0
    a, one, two = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    size = np.linalg.norm(np.ptp(triangles.reshape(-1, 3), axis=0))
    for p, d in zip(points[some], directions[some]):
        across = np.cross(d, two)
        flat = (one * across).sum(1)
        flat = np.where(np.abs(flat) < 1e-30, np.inf, flat)
        u = ((p - a) * across).sum(1) / flat
        other = np.cross(p - a, one)
        v, far = other @ d / flat, (two * other).sum(1) / flat
        free += not ((u >= 0) & (v >= 0) & (u + v <= 1) & (far > 1e-4 * size)).any()
    return free / max(len(some), 1)


def openness(faces_of, triangles, most=60):
    """Share of the half space before some triangles from which the outside is seen: near 0 for the inner skin of a hollow."""
    across = np.cross(faces_of[:, 1] - faces_of[:, 0], faces_of[:, 2] - faces_of[:, 0])
    size = np.linalg.norm(across, axis=1)
    dice = np.random.default_rng(0)
    some = dice.choice(len(faces_of), most, p=size / size.sum())
    ways = dice.normal(size=(most, 3))
    ways = ways / np.linalg.norm(ways, axis=1, keepdims=True) + across[some] / size[some, None]
    return facing_away(faces_of[some].mean(1), ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9), triangles, most)


def lip(points, faces, loop, band, step):
    """Height of every face in the band around a rim above the surface that runs on from beyond the band.
    Returns (face numbers, height in mm); positive is outwards. Empty when there is nothing beyond to run on from."""
    from scipy.spatial import cKDTree
    rim = points[loop]
    far = cKDTree(rim).query(points[np.unique(faces)])[0]
    distance = np.full(len(points), np.inf)
    distance[np.unique(faces)] = far
    close = distance[faces].min(1) <= band
    # Only what hangs together with the rim, not the far side of a thin wall.
    reached = np.zeros(len(points), bool)
    reached[loop] = True
    zone = np.flatnonzero(close)
    for _ in range(400):
        grown = zone[reached[faces[zone]].any(1)]
        before = reached.sum()
        reached[faces[grown]] = True
        if reached.sum() == before:
            break
    zone = zone[reached[faces[zone]].all(1)]
    anchor = np.unique(faces[zone])
    for _ in range(3):
        anchor = np.unique(faces[np.isin(faces, anchor).any(1)])
    ring = faces[np.isin(faces, anchor).all(1)]
    beyond = np.setdiff1d(ring, faces[zone])
    if len(zone) == 0 or len(beyond) < 6:
        return np.zeros(0, int), np.zeros(0)
    raw, new = sheet(rim, step)
    others = np.setdiff1d(ring, loop)
    number = np.full(len(points), -1)
    number[loop] = np.arange(len(loop))
    number[others] = len(raw) + np.arange(len(others))
    every = np.vstack((raw, points[others]))
    old = {tuple(e) for e in ring[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2).tolist()}
    mine = new[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    mine = mine[(mine < len(loop)).all(1)]
    if sum(tuple(e) in old for e in loop[mine].tolist()) * 2 > len(mine):
        new = new[:, ::-1]
    mesh = np.vstack((new, number[ring]))
    free = np.ones(len(every), bool)
    free[number[beyond]] = False
    sheet_only = np.zeros(len(every), bool)
    sheet_only[len(loop):len(raw)] = True
    every = solve(laplace(every, mesh, plain=True), every, sheet_only)
    ideal = every.copy()
    for _ in range(2):
        stiff = laplace(ideal, mesh)
        ideal = solve((stiff.T @ diags(1 / masses(ideal, mesh)) @ stiff).tocsr(), ideal, free)
    corner = ideal[mesh]
    normal = np.zeros_like(ideal)
    for k in range(3):
        np.add.at(normal, mesh[:, k], np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    height = ((every - ideal) * normal).sum(1)
    return zone, height[number[faces[zone]]].mean(1)

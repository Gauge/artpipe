"""Own pieces for a body that no human base has: tail, horns, claws, another head. Each piece grows out of the body's own
surface: a patch is opened, its rim becomes the first ring of the piece, so the whole stays one closed surface of quads."""
from collections import Counter
from copy import copy
from functools import wraps

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import dummy


class Mesh:
    """Points, quads, and for each point its share of every joint. A joint has a name, a parent and a place."""

    def __init__(self, points, quads, weights, names, heads, parents):
        self.points, self.quads, self.weights = np.array(points, float), np.array(quads, int), np.array(weights, float)
        self.names, self.heads, self.parents = list(names), np.array(heads, float), list(map(int, parents))

    def add_joints(self, prefix, places, parent):
        """A chain of new joints; returns their columns."""
        first, last = len(self.names), self.names.index(parent)
        for i, p in enumerate(places):
            self.names.append(f"{prefix}_{i + 1:02d}")
            self.parents.append(last)
            last = first + i
        self.heads = np.concatenate([self.heads, np.asarray(places, float)])
        self.weights = np.pad(self.weights, ((0, 0), (0, len(places))))
        return list(range(first, first + len(places)))

    def drop_joints(self, names):
        """Take joints out that no piece uses any more; what they still carried goes to their parents."""
        for name in names:
            j = self.names.index(name)
            up = self.parents[j]
            self.weights[:, up] += self.weights[:, j]
            self.weights = np.delete(self.weights, j, 1)
            self.heads = np.delete(self.heads, j, 0)
            self.names.pop(j)
            self.parents.pop(j)
            self.parents = [up - (up > j) if q == j else q - (q > j) for q in self.parents]

    def tidy(self):
        """Drop points that no face uses."""
        used = np.unique(self.quads)
        new = np.full(len(self.points), -1)
        new[used] = np.arange(len(used))
        self.points, self.weights, self.quads = self.points[used], self.weights[used], new[self.quads]
        return new


def rims(quads):
    """Open borders as loops of points, each in the order of the faces that are missing there."""
    pairs = np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)])
    there = set(map(tuple, pairs.tolist()))
    after = {b: a for a, b in there if (b, a) not in there}  # the missing face runs the other way
    loops = []
    while after:
        loop = [next(iter(after))]
        while (n := after.pop(loop[-1])) != loop[0]:
            loop.append(n)
            if n not in after:
                raise ValueError("The border crosses itself")
        loops.append(np.array(loop))
    return loops


def faults(quads):
    """How many edges are not shared by exactly two faces that agree about inside and outside."""
    pairs = Counter(map(tuple, np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)]).tolist()))
    return sum(n != 1 or (b, a) not in pairs for (a, b), n in pairs.items())


def open_at(mesh, drop):
    """Remove faces and return the one rim they leave. Faces that hang on by a corner go too."""
    drop = np.array(drop, bool)
    for _ in range(20):
        count = np.bincount(mesh.quads[drop].ravel(), minlength=len(mesh.points))
        whole = np.bincount(mesh.quads.ravel(), minlength=len(mesh.points))
        more = ((count > 0) & (count < whole))[mesh.quads].sum(1) == 4  # held on every corner: a notch in the rim
        more &= ~drop & (_shared(mesh.quads, drop) >= 3)
        if not more.any():
            break
        drop |= more
    kept = mesh.quads[~drop]
    loops = rims(kept)
    if len(loops) != 1:
        raise ValueError(f"The patch leaves {len(loops)} rims instead of one")
    mesh.quads = kept
    return loops[0]


def _shared(quads, drop):
    """How many sides of each face touch a dropped face."""
    gone = {tuple(sorted(e)) for k in range(4) for e in quads[drop][:, [k, (k + 1) % 4]].tolist()}
    return np.array([sum(tuple(sorted((q[k], q[(k + 1) % 4]))) in gone for k in range(4)) for q in quads.tolist()])


def loft(mesh, rim, rings, weights):
    """Skin over rings, the rim first. rings: (count, len(rim), 3); an even rim is closed with quads across its end."""
    n = len(rim)
    if n % 2:
        raise ValueError("The rim needs an even number of points")
    first = len(mesh.points)
    index = np.concatenate([rim[None], first + np.arange(len(rings) * n).reshape(-1, n)])
    mesh.points = np.concatenate([mesh.points, np.reshape(rings, (-1, 3))])
    mesh.weights = np.concatenate([mesh.weights, np.repeat(weights, n, 0)])
    a, b = index[:-1], index[1:]
    side = np.stack([a, np.roll(a, -1, 1), np.roll(b, -1, 1), b], -1).reshape(-1, 4)
    end, k = index[-1], np.arange(n // 2 - 1)
    cap = np.stack([end[k], end[k + 1], end[n - 2 - k], end[n - 1 - k]], 1)
    mesh.quads = np.concatenate([mesh.quads, side, cap])
    return index


def turns(points, middle, right, up):
    """Angle of each rim point round its middle, in rim order and without a jump."""
    q = points - middle
    a = np.unwrap(np.arctan2(q @ up, q @ right))
    if abs(abs(a[-1] - a[0]) - 2 * np.pi) > 2 * np.pi * .5:
        raise ValueError("The rim does not run once round the piece")
    return a


def even(angles, share):
    """Angles moved towards even steps in the same direction."""
    n, way = len(angles), np.sign(angles[-1] - angles[0])
    flat = way * 2 * np.pi * np.arange(n) / n
    return angles + share * (flat + (angles - flat).mean() - angles)


def frames(line, first_up):
    """A direction along, one to the right and one up for every point of a line, turning as little as possible."""
    along = np.gradient(line, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    out, up = [], np.asarray(first_up, float)
    for t in along:
        up = up - t * (up @ t)
        if np.linalg.norm(up) < 1e-10:
            axis = np.eye(3)[np.argmin(np.abs(t))]
            up = axis - t * (axis @ t)
        up /= np.linalg.norm(up)
        out.append((t, np.cross(up, t), up))
    return np.array(out)


def resample(line, step):
    """A smooth line through given points with even steps, and the share of its length at every given point."""
    line = np.asarray(line, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    curve = PchipInterpolator(s, line)
    fine = curve(np.linspace(0, s[-1], 400))
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    count = max(4, round(length[-1] / step) + 1)
    at = np.interp(np.linspace(0, length[-1], count), length, np.linspace(0, s[-1], 400))
    return curve(at), at / s[-1], s / s[-1]


def patch(mesh, root, along, radius, reach=None):
    """Faces of the outer surface round a root, inside a radius across the piece's direction."""
    along = np.asarray(along, float) / np.linalg.norm(along)
    middle = mesh.points[mesh.quads].mean(1)
    a, b, c, d = (mesh.points[mesh.quads[:, k]] for k in range(4))
    out = np.cross(c - a, d - b)
    q = middle - root
    far = np.linalg.norm(q - np.outer(q @ along, along), axis=1)
    near = (far < radius) & (out @ along > 0) & (np.abs(q @ along) < (reach or 2 * radius))
    if not near.any():
        return near
    first = np.where(near, np.linalg.norm(q, axis=1), np.inf).argmin()
    return whole(mesh.quads, near, first)


def whole(quads, chosen, first):
    """The one connected patch round a face, without holes."""
    sides = np.sort(np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)]), 1)
    order = np.lexsort(sides.T[::-1])
    same = (sides[order[1:]] == sides[order[:-1]]).all(1)
    a, b = order[:-1][same] % len(quads), order[1:][same] % len(quads)

    def groups(mask):
        k = mask[a] & mask[b]
        link = coo_matrix((np.ones(k.sum()), (a[k], b[k])), (len(quads),) * 2)
        return connected_components(link, directed=False)[1]

    group = groups(chosen)
    patch_ = chosen & (group == group[first])
    rest = groups(~patch_)
    outer = np.bincount(rest[~patch_]).argmax()
    return patch_ | (rest != outer)


def seat(mesh, rim, centre, axes, size):
    """Move the rim onto the piece's own outline, so that it stands on a round foot. The rim stays on the surface."""
    p = mesh.points
    t, right, up = axes
    q = p - centre
    flat = np.stack([q @ right, q @ up, q @ t], 1)
    r = size.mean()
    near = (np.hypot(flat[:, 0], flat[:, 1]) < 2.2 * r) & (np.abs(flat[:, 2]) < 2.5 * r)
    near[rim] = True
    form = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    fit = np.linalg.lstsq(form(flat[near, 0], flat[near, 1]), flat[near, 2], rcond=1e-6)[0]
    a = even(turns(p[rim], p[rim].mean(0), right, up), .8)
    x, y = size[0] * np.cos(a), size[1] * np.sin(a)
    mesh.points[rim] = centre + np.outer(x, right) + np.outer(y, up) + np.outer(form(x, y) @ fit, t)


def _checked(edit):
    """Open the patch on a working copy. Only publish a complete finite surface."""
    @wraps(edit)
    def apply(mesh, *args, **kwargs):
        work = copy(mesh)
        work.points = mesh.points.copy()  # seat can move the original rim before loft
        result = edit(work, *args, **kwargs)
        if not np.isfinite(work.points).all():
            raise ValueError("The section must have finite coordinates. Check its line, radii and up direction.")
        mesh.points, mesh.quads, mesh.weights = work.points, work.quads, work.weights
        return result
    return apply


@_checked
def grow(mesh, line, radii, up, joints=None, weight=None, step=None, blend=3, faces=None, rounds=12, seated=False):
    """Grow a tapering piece out of the surface along a line. radii: one, or (across, up), for each given point.
    joints: columns of a chain along the piece; weight: one row for the whole piece when it has no joints of its own.
    faces: the patch to grow from, when it is known; seated: give the foot the piece's own round outline."""
    line, radii = np.asarray(line, float), np.asarray(radii, float)
    radii = np.repeat(radii[:, None], 2, 1) if radii.ndim == 1 else radii
    if faces is None:
        chosen = patch(mesh, line[0], line[1] - line[0], radii[0].mean())
    else:
        want = set(map(tuple, np.sort(faces, 1).tolist()))
        chosen = np.array([tuple(q) in want for q in np.sort(mesh.quads, 1).tolist()])
    rim = open_at(mesh, chosen)
    if len(rim) % 2:
        raise ValueError("The rim needs an even number of points")
    step = step or 2 * np.pi * radii[0].mean() / len(rim)
    centres, at, given = resample(line, step / 4)
    size, count = PchipInterpolator(given, radii)(at), max(4, round((len(centres) - 1) / 4))
    axes = frames(centres, up)
    if seated:
        seat(mesh, rim, centres[0], axes[0], size[0])
    span = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]
    along = lambda table, s: np.stack([np.interp(s, span, c) for c in table.reshape(len(table), -1).T], -1)
    angles = turns(mesh.points[rim], mesh.points[rim].mean(0), axes[0, 1], axes[0, 2])
    # The surface is slanted or curved: every rim point starts at its own height on the line and runs to the common tip.
    height = np.clip((mesh.points[rim] - centres[0]) @ axes[0, 0], 0, .5 * span[-1])
    rings = []
    for i in range(1, count + 1):
        a, s = even(angles, min(1, i / 4)), height + (span[-1] - height) * i / count
        r = along(size, s)
        rings.append(along(centres, s) + (np.cos(a) * r[:, 0])[:, None] * along(axes[:, 1], s)
                     + (np.sin(a) * r[:, 1])[:, None] * along(axes[:, 2], s))
    base = mesh.weights[rim].mean(0)
    rows = np.tile(base if weight is None else weight, (len(rings), 1))
    if joints is not None:
        place = np.array([np.linalg.norm(centres - mesh.heads[j], axis=1).argmin() for j in joints]) / (len(centres) - 1)
        mid = np.r_[place[0], (place[1:] + place[:-1]) / 2]  # a joint takes over half-way between its place and the one before
        for i in range(len(rings)):
            t, row = (i + 1) / count, base.copy()
            for m, j in zip(mid, joints):
                k = np.clip((t - m) / .1 + .5, 0, 1)
                k = k * k * (3 - 2 * k)
                row = row * (1 - k)
                row[j] += k
            rows[i] = row
    index = loft(mesh, rim, *rounded(rings, rows))
    ease(mesh, index[0], blend, rounds)
    return index


def rounded(rings, rows):
    """Two more rings that round the end off."""
    rings = np.asarray(rings, float)
    last, before = rings[-1], rings[-2]
    mid = last.mean(0)
    out = mid - before.mean(0)
    out *= np.linalg.norm(last - mid, axis=1).mean() / max(np.linalg.norm(out), 1e-9)
    more = [mid + (last - mid) * np.cos(t) + .7 * out * np.sin(t) for t in (.35, .7, 1.05, 1.35)]
    return np.concatenate([rings, more]), np.concatenate([rows, np.repeat(rows[-1:], len(more), 0)])


def ease(mesh, rim, rings, rounds=12):
    """Smooth the seam and a few rings on both sides; weights go with it."""
    links = dummy.laplacian(len(mesh.points), dummy.edges(mesh.quads))[1]
    links = links.multiply(1 / np.maximum(np.asarray(links.sum(1)), 1)).tocsr()
    near = np.zeros(len(mesh.points))
    near[rim] = 1
    reach = near.copy()
    for k in range(rings):
        near = (links @ near > 0).astype(float)
        reach = np.maximum(reach, near * (1 - (k + 1) / (rings + 1)))
    for _ in range(rounds):  # a step in and a smaller step out keeps the volume
        for part in (.5, -.52):
            mesh.points += part * reach[:, None] * (links @ mesh.points - mesh.points)
        mesh.weights += .5 * reach[:, None] * (links @ mesh.weights - mesh.weights)
    mesh.weights /= mesh.weights.sum(1, keepdims=True)


@_checked
def replace_end(mesh, drop, rings, weights, blend=2):
    """Take an end of the body off (the human head) and put sections in its place. rings: list of functions that give a
    section's points for the angles of the rim, seen along the piece; weights: one row for each."""
    rim = open_at(mesh, drop)
    if len(rim) % 2:
        raise ValueError("The rim needs an even number of points")
    mid = mesh.points[rim].mean(0)
    angles = turns(mesh.points[rim], mid, np.array([1., 0, 0]), np.array([0, 0, 1.]))
    placed = [ring(even(angles, min(1, (i + 1) / 4))) for i, ring in enumerate(rings)]
    index = loft(mesh, rim, *rounded(placed, np.asarray(weights)))
    ease(mesh, index[0], blend)
    return index


def box(count, centre, across, high, square=4.):
    """A flat section with evenly spread points: the first half on top from one side to the other, the rest back below."""
    u = (np.arange(count // 2) + .5) / (count // 2) * 2 - 1
    h = (1 - np.abs(u) ** square) ** (1 / square)
    top = centre + np.outer(u, across) + np.outer(h, high)
    low = centre + np.outer(u, across) - np.outer(h, high)
    return np.concatenate([top, low[::-1]])


def fan(mesh, drop, end, weight, parts, steps=4, blend=2):
    """Take an end off (the toes, the fingers) and run the surface to a flat end that is split into equal patches side by
    side. end: (centre, across, high), the last two as half-width and half-height; weight: the row of the end.
    Returns the faces of every patch, in the direction of `across`, ready for grow(faces=...), and the ring of the end, to
    be eased when the pieces stand."""
    rim = open_at(mesh, drop)
    n = len(rim)
    if n % 2:
        raise ValueError("The rim needs an even number of points")
    if n // 2 - 1 < 3 * parts - 1:
        raise ValueError(f"A rim of {n} points is too coarse for {parts} pieces")
    centre, across, high = (np.asarray(v, float) for v in end)
    goal = box(n, centre, across, high, 3.)
    # the rim runs one way only: turn it, or the end, until the points have the shortest ways
    ways = [min((np.square(np.roll(mesh.points[rim], -k, 0) - g).sum(), k) for k in range(n)) for g in (goal, goal[::-1])]
    if ways[1][0] < ways[0][0]:
        goal = goal[::-1]
    rim = np.roll(rim, -min(ways)[1])
    start, row = mesh.points[rim], mesh.weights[rim].mean(0)
    share = np.arange(1, steps + 1) / steps
    index = loft(mesh, rim, [start + t * (goal - start) for t in share],
                 [row + t * t * (3 - 2 * t) * (np.asarray(weight, float) - row) for t in share])
    ease(mesh, index[0], blend)
    cap = mesh.quads[1 - n // 2:]
    each, rest = divmod(len(cap) - parts + 1, parts)
    # columns left over go to the outer pieces in pairs and a single one to the middle, so both sides stay alike
    size = np.full(parts, each)
    size[parts // 2] += rest % 2
    for k in range(rest // 2):
        size[[k, -1 - k]] += 1
    first = np.r_[0, np.cumsum(size + 1)[:-1]]
    return [cap[a:a + n].copy() for a, n in zip(first, size)], index[-1]

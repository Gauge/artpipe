"""Tailor one garment as its own four-sided mesh on a dummy, from its outlines in several angles.

The pattern is cut from the dummy's own faces, so the loops round shoulders and elbows stay. Below the waist a garment
that hangs as one piece goes on as an even grid. The cloth is then pulled out to the outlines, its rims slide onto the
drawn hems, and it gets a thickness. +Y up, front at +Z; yaw as in `mannequin`.

Lengths in this file are metres on a figure of the size NORMAL. `tailor` brings every figure to that size first and the
garment back afterwards, so gaps, thickness, steps and smoothing follow the figure, however small, tall or squat it is."""
import warnings

import numpy as np
from scipy import ndimage as nd, sparse as sp
from scipy.interpolate import LinearNDInterpolator
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

NORMAL = .405       # cube root of the volume of an adult dummy 1.8 m high, without head and hands
GAP = .006          # cloth never lies closer to the dummy than this
ASSUMED = {         # goes with every result: what no picture showed
    "trunk": "Where sleeves or other clothes hide the trunk it hangs straight from the chest to the next drawn outline. Assumed, not measured.",
    "tuck": "Cloth that is tucked into other clothes lies flat on the body there. Assumed, not measured.",
    "folds": "Folds are not measured from outlines. Folds that come from a cloth simulation are invented.",
}


class Camera:
    """yaw: degrees round the figure. scale: pixels per metre at the centre. Without a distance the picture has no
    perspective. distance: metres from the lens to the upright axis through the centre; height: metres of the lens above
    the centre; tilt: degrees it looks down; middle: the pixel its axis meets, if not the picture's middle."""

    def __init__(self, yaw, center, scale, size, distance=None, height=0., tilt=0., middle=None):
        a = np.radians(yaw)
        self.rot = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
        self.center, self.scale, self.size = np.asarray(center, float), scale, size
        self.distance, self.eye, self.tilt = distance, np.array([0, height, distance or 0.]), np.radians(tilt)
        self.middle = np.array([size / 2, size / 2] if middle is None else middle, float)

    def pixels(self, points):
        """Pixel of each point and its nearness in metres: 0 at the centre, more towards the camera."""
        q = (points - self.center) @ self.rot.T
        if self.distance is None:
            return self.middle + self.scale * q[:, :2] * [1, -1], q[:, 2]
        q, c, s = q - self.eye, np.cos(self.tilt), np.sin(self.tilt)
        deep = np.maximum(-q[:, 1] * s - q[:, 2] * c, .025 * self.distance)
        across = np.stack([q[:, 0], q[:, 2] * s - q[:, 1] * c], 1)
        return self.middle + self.scale * self.distance * across / deep[:, None], self.distance - deep

    def facing(self, points, ways):
        """How far each direction points at the camera: 1 straight at it, 0 along the outline."""
        if self.distance is None:
            return ways @ self.rot[2]
        to = self.eye - (points - self.center) @ self.rot.T
        return ((ways @ self.rot.T) * to).sum(1) / np.linalg.norm(to, axis=1)

    def shift(self, points, ways, step=1e-3):
        """What a move along each direction does in the picture: right and up, 1 for the full length at the centre."""
        return (self.pixels(points + step * ways)[0] - self.pixels(points)[0]) / (step * self.scale) * [1, -1]

    def level(self, row):
        """Height at which the axis through the centre crosses a pixel row."""
        y = np.linspace(-1.5, 1.5, 601)
        rows = self.pixels(self.center + y[:, None] * [0, 1, 0])[0][:, 1]
        return self.center[1] + np.interp(-row, -rows, y)

    def resized(self, unit):
        """The same camera for a figure measured in another unit."""
        far = {} if self.distance is None else {"distance": self.distance / unit, "height": self.eye[1] / unit, "tilt": np.degrees(self.tilt)}
        new = Camera(0, self.center / unit, self.scale * unit, self.size, middle=self.middle, **far)
        new.rot = self.rot
        return new

    def at(self, picture, points):
        """The picture's value at each point, taken between pixels."""
        p, _ = self.pixels(points)
        return nd.map_coordinates(picture, (p - .5).T[::-1], order=1, mode="nearest")


def figure_size(points, quads, apart=None):
    """Cube root of the volume inside a closed surface: a size that needs no landmarks and no human proportions.
    apart: the points of head and hands, which do not count, for a style may draw them very large."""
    solid = [points[triangles(quads)]]
    if apart is not None and apart.any():
        quads = quads[~apart[quads].any(1)]
        solid = [points[triangles(quads)]]
        for loop in rims(quads):            # close each cut with a fan
            a = points[loop]
            solid.append(np.stack([np.roll(a, -1, 0), a, np.broadcast_to(a.mean(0), a.shape)], 1))
    a, b, c = np.concatenate(solid).transpose(1, 0, 2)
    return abs((np.cross(a, b) * c).sum() / 6) ** (1 / 3)


def triangles(quads):
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def even_out(picture, valid, wide):
    """A picture of heights without anything smaller than the bell of the width `wide`: at each place the round surface that
    fits its valid surroundings best. Slopes and roundness stay, also at the border."""
    a, b = np.meshgrid(*(np.arange(n) / wide for n in picture.shape), indexing="ij")
    blur = lambda x: nd.gaussian_filter(np.where(valid, x, 0.), wide, mode="constant", truncate=3)
    power = {(i, j): blur(a ** i * b ** j) for i in range(5) for j in range(5) if i + j < 5}
    terms = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
    left = np.stack([np.stack([power[i + k, j + m] for k, m in terms], -1) for i, j in terms], -2)
    right = np.stack([blur(picture * a ** i * b ** j) for i, j in terms], -1)
    here = np.stack([a ** i * b ** j for i, j in terms], -1)
    left += 1e-9 * np.eye(6)
    return np.where(valid, (here * np.linalg.solve(left, right[..., None])[..., 0]).sum(-1), picture)


def normals(points, quads):
    face = np.cross(points[quads[:, 2]] - points[quads[:, 0]], points[quads[:, 3]] - points[quads[:, 1]])
    n = np.zeros_like(points)
    for k in range(4):
        np.add.at(n, quads[:, k], face)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def compact(points, quads, *extra):
    used, quads = np.unique(quads, return_inverse=True)
    return (points[used], quads.reshape(-1, 4), *(e[used] for e in extra))


def directed(quads):
    return quads[:, [0, 1, 1, 2, 2, 3, 3, 0]].reshape(-1, 2)


def rims(quads):
    """Open rims as ordered vertex loops, running as their faces run."""
    e = directed(quads)
    _, first, uses = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
    after = {}
    for a, b in e[first[uses == 1]]:
        after.setdefault(int(a), []).append(int(b))
    loops = []
    while after:
        start = next(iter(after))
        loop, here = [], start
        while here in after:
            loop.append(here)
            follow = after[here].pop()
            if not after[here]:
                del after[here]
            here = follow
        loops.append(np.array(loop))
    return sorted(loops, key=len, reverse=True)


def tidy(quads):
    """Drop faces until every rim is a plain loop: no face hangs on by one corner or two rim sides that meet."""
    while True:
        e = directed(quads)
        _, back, uses = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
        rim = (uses[back.reshape(-1)] == 1).reshape(-1, 4)
        count = np.bincount(quads[rim], minlength=quads.max() + 1)
        bad = (rim.sum(1) >= 3) | (count[quads] > 1).any(1)
        if not bad.any() or bad.all():
            return quads
        quads = quads[~bad]


def parts(quads):
    """A part number for each face."""
    from scipy.sparse.csgraph import connected_components
    e = directed(quads)
    return connected_components(sp.coo_matrix((np.ones(len(e)), e.T), shape=(quads.max() + 1,) * 2), False)[1][quads[:, 0]]


def largest(quads):
    label = parts(quads)
    return quads[label == np.bincount(label).argmax()]


def whole(points, quads, keep, most=.15):
    """Which faces stay: `keep`, and every small patch inside the cloth that no drawn end borders on. Cloth has no holes
    there; such a patch is a pixel or two that the pictures disagree about."""
    e = np.sort(directed(quads), 1)
    _, back, uses = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    rim = np.zeros(len(points), bool)
    rim[e[uses[back.reshape(-1)] == 1]] = True
    lost = np.flatnonzero(~keep)
    if not len(lost):
        return keep
    keep, label = keep.copy(), parts(quads[lost])
    for k in np.unique(label):
        patch = lost[label == k]
        at = np.unique(quads[patch])
        if not rim[at].any() and np.ptp(points[at], 0).max() < most:
            keep[patch] = True
    return keep


class Room:
    """Signed distance to the dummy on a grid, with its slope."""

    def __init__(self, points, quads, step=.01, margin=.3):
        from scipy.spatial import cKDTree
        tris = triangles(quads)
        self.low, self.step = np.floor((points.min(0) - margin) / step) * step, step      # the same grid whatever the head's size
        self.shape = np.ceil((points.max(0) + margin - self.low) / step).astype(int) + 1
        n = normals(points, quads)
        at = np.concatenate([points, points[tris].mean(1), points[quads].mean(1)])
        way = np.concatenate([n, *(n[f].mean(1) for f in (tris, quads))])
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
        axes = [self.low[k] + step * np.arange(self.shape[k]) for k in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        reach = .06
        dist, near = cKDTree(at).query(grid, k=4, distance_upper_bound=reach, workers=2)
        band = np.isfinite(dist[:, 3])
        g, f = grid[band], near[band]
        side = ((g[:, None] - at[f]) * way[f]).sum(2).mean(1)
        field = np.zeros(len(grid))
        field[band] = np.where(side < 0, -1, 1) * np.where(dist[band, 0] < 2 * step, np.abs(side), dist[band, 0])
        far, last = nd.distance_transform_edt(~band.reshape(self.shape), sampling=step, return_indices=True)
        field = field.reshape(self.shape)[tuple(last)]
        self.field = field + np.sign(field) * far
        self.slope = np.gradient(nd.gaussian_filter(self.field, 1), step)

    def __call__(self, points, field=None):
        return nd.map_coordinates(self.field if field is None else field, ((points - self.low) / self.step).T, order=1, mode="nearest")

    def wear(self, points, quads):
        """Count something that is worn, as a shoe made of closed pieces, as part of the dummy. Its inside is solid."""
        from scipy.spatial import cKDTree
        reach = 4 * self.step
        a = np.maximum(np.floor((points.min(0) - reach - self.low) / self.step).astype(int), 0)
        b = np.minimum(np.ceil((points.max(0) + reach - self.low) / self.step).astype(int) + 1, self.shape)
        part = tuple(slice(i, j) for i, j in zip(a, b))
        axes = [self.low[k] + self.step * np.arange(a[k], b[k]) for k in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
        tris = triangles(quads)
        at = np.concatenate([points, points[quads].mean(1), points[tris].mean(1)])
        n = normals(points, quads)
        way = np.concatenate([n, n[quads].mean(1), n[tris].mean(1)])
        dist, near = cKDTree(at).query(grid, workers=2)
        shell = (dist < self.step) | (self.field[part] < 0)
        full = np.stack([nd.binary_fill_holes(shell[:, k]) for k in range(shell.shape[1])], 1)
        _, side = nd.distance_transform_edt(shell, return_indices=True)       # which side of the shell a place in it lies on
        out = ((grid - at[near]) * way[near]).sum(-1) > 0
        solid = np.where(shell, full[tuple(side)] | ~out, full)
        self.field[part] = np.minimum(self.field[part], np.where(solid, -dist, dist))
        self.slope = np.gradient(nd.gaussian_filter(self.field, 1), self.step)

    def clear(self, points, gap=GAP):
        for _ in range(8):
            deep = gap - self(points)
            low = deep > 1e-4
            if not low.any():
                break
            way = np.stack([self(points[low], s) for s in self.slope], 1)
            points = points.copy()
            points[low] += deep[low, None] * way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)
        return points


def outline_distance(mask, scale):
    """Metres to the outline, negative inside."""
    return (nd.distance_transform_edt(~mask) - nd.distance_transform_edt(mask)) / scale


def silent(mask, unknown):
    """Pixels whose nearest edge of the mask lies against something that hides the garment: no edge of the cloth."""
    near = nd.binary_dilation(unknown, iterations=3)
    out = np.zeros_like(mask)
    for side in (mask, ~mask):
        _, at = nd.distance_transform_edt(side, return_indices=True)
        out |= side & near[tuple(at)]
    return out | (unknown & ~mask)


def straight_down(reach):
    """Each column of widths, from top to bottom, without hollows: cloth spans them in a straight line."""
    rows, out = len(reach), reach.copy()
    for i in range(rows):
        for j in range(i + 2, rows):
            share = np.arange(1, j - i)[:, None] / (j - i)
            out[i + 1:j] = np.maximum(out[i + 1:j], reach[i] * (1 - share) + reach[j] * share)
    return out


def round_out(reach, known):
    """Widths by direction round an axis, without hollows between the directions that are known: the line a taut cloth
    takes round a chest."""
    turns = len(reach)
    angle = 2 * np.pi * np.arange(turns) / turns
    at = reach[:, None] * np.stack([np.cos(angle), np.sin(angle)], 1)
    out, have = reach.copy(), np.flatnonzero(known)
    for i in have:
        for j in have:
            gap = (j - i) % turns
            if 1 < gap < turns / 2:
                between = (i + np.arange(1, gap)) % turns
                side = np.array([at[j, 1] - at[i, 1], at[i, 0] - at[j, 0]])
                out[between] = np.maximum(out[between], (at[i] @ side) / np.maximum(np.stack([np.cos(angle[between]), np.sin(angle[between])], 1) @ side, 1e-9))
    return np.where(known, out, reach)


def hang(points, top):
    """Let the trunk below `top` hang straight from the chest: nowhere closer to its axis than the cloth above it.
    Sleeves often hide the waist; where an outline shows it, the pull brings the cloth in."""
    below, chest = points[:, 1] < top, np.abs(points[:, 1] - top) < .03
    middle = points[chest].mean(0)
    way = (points - middle)[:, [0, 2]]
    angle, reach = np.arctan2(way[:, 1], way[:, 0]), np.hypot(*way.T)
    marks = np.linspace(-np.pi, np.pi, 37)
    turned = np.abs((angle[chest][:, None] - marks + np.pi) % (2 * np.pi) - np.pi)
    wide = np.array([np.median(reach[chest][np.argsort(t)[:5]]) for t in turned.T])
    wide = nd.gaussian_filter1d(wide[:-1], 1, mode="wrap")
    least = np.interp(angle, marks, np.r_[wide, wide[:1]]) * np.clip((top - points[:, 1]) / .05, 0, 1)
    out = points.copy()
    out[:, [0, 2]] += np.where(below, np.maximum(least - reach, 0) / np.maximum(reach, 1e-6), 0)[:, None] * way
    return out


def tube(points, quads, loop, frames, body, flat=False, drops=None):
    """Go on from an open rim with one ring of points per frame (centre, u, v), each as wide as the ring before it and
    wide enough for the body inside, so that the cloth hangs from there and does not follow the limb.
    flat: a sleeve lies close to the arm at its front and back (u) and hangs below it (v).
    drops: how far below each frame's centre the drawn sleeve reaches."""
    middle, u, v = frames[0]
    way = points[loop] - middle
    angle = np.unwrap(np.arctan2(way @ v, way @ u))
    even = angle[0] + np.sign(angle[-1] - angle[0]) * 2 * np.pi * np.arange(len(loop)) / len(loop)
    even += (angle - even).mean()
    reach, new, faces, index = np.hypot(way @ u, way @ v), [], [], loop
    sides, wides = np.linspace(0, 2 * np.pi, 72, endpoint=False), [reach]
    for r, (middle, u, v) in enumerate(frames[1:], 1):
        turn = angle + (even - angle) * min(r / 6, 1)
        if flat:
            reach = reach * (1 - .15 * np.cos(turn) ** 2)
        near = body[np.abs((body - middle) @ np.cross(u, v)) < .05] - middle
        if len(near):
            bound = (np.stack([near @ u, near @ v], 1) @ np.stack([np.cos(sides), np.sin(sides)])).max(0) + .01
            facing = np.cos(turn[:, None] - sides)
            reach = np.maximum(reach, np.where(facing > .05, bound / np.maximum(facing, .05), np.inf).min(1))
        wide = reach
        if drops is not None:
            down = np.sin(turn) * (-1 if v[1] > 0 else 1)
            side = np.abs(reach * np.cos(turn)).max()
            hang = 1 / np.sqrt((np.cos(turn) / side) ** 2 + (down / max(drops[r], side)) ** 2)
            wide = np.where(down > 0, np.maximum(reach, hang), reach)
        wides.append(wide)
    if not flat:
        wides = straight_down(np.array(wides))
    for r, (middle, u, v) in enumerate(frames[1:], 1):
        turn, wide = angle + (even - angle) * min(r / 6, 1), wides[r]
        below = len(points) + (r - 1) * len(loop) + np.arange(len(loop))
        # The rim runs a -> b with its face behind it; the next face runs b -> a.
        faces.append(np.stack([np.roll(index, -1), index, below, np.roll(below, -1)], 1))
        new.append(middle + (wide * np.cos(turn))[:, None] * u + (wide * np.sin(turn))[:, None] * v)
        index = below
    return np.concatenate([points, *new]), np.concatenate([quads, *faces])


def cut_off(points, quads, beyond, seed):
    """Take away the connected part of the faces `beyond` a line that holds the point nearest to `seed`.
    Returns the rest, the rim left behind and the points of the part taken."""
    chosen = np.flatnonzero(beyond[quads].any(1))
    label = parts(quads[chosen])
    hit = np.linalg.norm(points[quads[chosen]].mean(1) - seed, axis=1).argmin()
    gone = chosen[label == label[hit]]
    centre = points[np.unique(quads[gone])]
    drop = np.zeros(len(quads), bool)
    drop[gone] = True
    p, q = compact(points, tidy(largest(quads[~drop])))
    from scipy.spatial import cKDTree
    tree = cKDTree(centre)
    loop = min(rims(q), key=lambda r: tree.query(p[r])[0].mean() - .1 * np.ptp(p[r], 0).max())
    return p, q, loop, centre


def sleeve_drops(frames, points, cam, mask):
    """How far the drawn sleeve hangs below the arm at every frame, read from the front picture. It ends at the outline,
    or where the trunk begins."""
    legs = points[np.abs(points[:, 0]) < np.abs(frames[0][0][0]) + .02]
    levels = np.arange(points[:, 1].min(), points[:, 1].max(), .02)
    side = np.array([np.abs(legs[np.abs(legs[:, 1] - y) < .02][:, 0]).max(initial=0) for y in levels]) + .03
    steps, drops = np.arange(0, .8, .005), []
    for middle, u, v in frames:
        line = middle + steps[:, None] * (-v if v[1] > 0 else v)
        inside = (cam.at(mask.astype(float), line) > .5) & (np.abs(line[:, 0]) > np.interp(line[:, 1], levels, side))
        drops.append(steps[np.argmin(inside)] if not inside.all() else steps[-1])
    drops = nd.median_filter(np.array(drops), 3, mode="nearest")
    # Past the cuff the picture says nothing: go on as wide as the sleeve was where it ended.
    end = np.flatnonzero(drops > .02)
    if len(end):
        drops[end[-1]:] = drops[max(end[-1] - 1, 0)]
    return nd.gaussian_filter1d(drops, 1, mode="nearest")


def grid_fill(points, quads, loop):
    """Close a round hole with an even grid of quads. loop: its rim, running as the new faces shall run."""
    count, best = len(loop), None
    around = np.bincount(quads.ravel(), minlength=len(points))
    for a in range(1, count // 2):
        b = count // 2 - a
        corner = np.zeros(count, int)
        corner[[0, a, a + b, 2 * a + b]] = 1
        for turn in range(count):
            faces = around[np.roll(loop, -turn)] + 2 - corner      # four faces at a point are even
            bad = np.abs(faces - 4).sum() + 2 * abs(a - b)
            if best is None or bad < best[0]:
                best = bad, a, b, turn
    _, a, b, turn = best
    ring, index = np.roll(loop, -turn), np.full((a + 1, b + 1), -1)
    index[:, 0], index[a, :] = ring[:a + 1], ring[a:a + b + 1]
    index[::-1, b] = ring[a + b:2 * a + b + 1]
    index[0, ::-1] = np.r_[ring[2 * a + b:], ring[0]]
    inner = index < 0
    index[inner] = len(points) + np.arange(inner.sum())
    u, v = (x[..., None] for x in np.meshgrid(np.arange(a + 1) / a, np.arange(b + 1) / b, indexing="ij"))
    side = np.where(inner[..., None], 0, points[np.where(inner, 0, index)])
    place = ((1 - v) * side[:, :1] + v * side[:, -1:] + (1 - u) * side[:1] + u * side[-1:]
             - (1 - u) * (1 - v) * side[0, 0] - u * (1 - v) * side[-1, 0] - (1 - u) * v * side[0, -1] - u * v * side[-1, -1])
    faces = np.stack([index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]], -1).reshape(-1, 4)
    return np.concatenate([points, place[inner]]), np.concatenate([quads, faces])


def without_rings(points, quads, most=.12):
    """A body mesh has small round patches of tiny faces, as on the chest. Cloth has none: an even grid takes their place."""
    face = np.cross(points[quads[:, 2]] - points[quads[:, 0]], points[quads[:, 3]] - points[quads[:, 1]])
    area = np.linalg.norm(face, axis=1) / 2
    order = np.argsort(area)
    usual = area[order][np.searchsorted(np.cumsum(area[order]), area.sum() / 2)]
    small = np.flatnonzero(area < usual / 4)
    if not len(small):
        return points, quads
    label, drop, holes = parts(quads[small]), np.zeros(len(quads), bool), []
    for k in np.unique(label):
        patch = small[label == k]
        if len(patch) < 6 or np.ptp(points[quads[patch]].reshape(-1, 3), 0).max() > most:
            continue
        loops = rims(quads[patch])
        size = len(loops[0]) if len(loops) == 1 else 0
        if size >= 8 and size % 2 == 0 and len(np.unique(loops[0])) == size and len(patch) > 1.5 * (size / 4) ** 2:
            drop[patch] = True
            holes.append(loops[0])
    quads = quads[~drop]
    for loop in holes:
        points, quads = grid_fill(points, quads, loop)
    return compact(points, quads)


def crotch(points, quads, legs):
    """Height below which the two legs are apart."""
    left, right = (np.asarray(leg[0], float) for leg in legs)
    side = (points - (left + right) / 2) @ (left - right) > 0
    e = directed(quads)
    e = e[side[e[:, 0]] != side[e[:, 1]]]
    knee = max(leg[1][1] for leg in legs)
    y = points[e, 1].mean(1)
    return y[y > knee].min()


def pattern(points, quads, waist, low, arms=(), step=.035, drawn=None, legs=()):
    """The dummy's own faces for the trunk; straight sleeves from the upper arm and a straight skirt from the waist, or
    straight trouser legs. arms: (shoulder, elbow, wrist) points. legs: (hip, knee, ankle) points. Returns points, faces, which points come from the dummy, and which belong to a sleeve."""
    points, quads = without_rings(points, quads)
    p, q, trunk, sleeve = points, quads, np.ones(len(points), bool), np.zeros(len(points))
    chest = np.inf
    for joints in arms:
        shoulder, elbow, wrist = (np.asarray(j, float) for j in joints)
        first, second = elbow - shoulder, wrist - elbow
        long = np.linalg.norm(first), np.linalg.norm(second)
        first, second = first / long[0], second / long[1]
        start = shoulder + .45 * long[0] * first
        keep, was = trunk, sleeve
        p0 = p
        p, q, loop, body = cut_off(p, q, (p - start) @ first > 0, wrist)
        from scipy.spatial import cKDTree
        same = cKDTree(p0).query(p)[1]
        trunk, sleeve = keep[same], was[same]
        begin, chest = (p[loop].mean(0) - shoulder) @ first, min(chest, p[loop, 1].min())
        frames = []
        for along in np.arange(begin, sum(long) + .12, step):
            bend = np.clip((along - long[0]) / .1 + .5, 0, 1)
            axis = first * (1 - bend) + second * bend
            axis /= np.linalg.norm(axis)
            middle = shoulder + along * first if along < long[0] else elbow + (along - long[0]) * second
            u = np.cross([0, 1, 0], axis)
            u /= np.linalg.norm(u)
            frames.append((middle, u, np.cross(axis, u)))
        count = len(p)
        p, q = tube(p, q, loop, frames, body, flat=True, drops=None if drawn is None else sleeve_drops(frames, points, *drawn))
        trunk, sleeve = np.r_[trunk, np.zeros(len(p) - count, bool)], np.r_[sleeve, np.ones(len(p) - count)]
    top = crotch(points, quads, legs) - .03 if legs else 0
    for k, (hip, knee, ankle) in enumerate(np.asarray(legs, float)):
        from scipy.spatial import cKDTree
        aside = hip - legs[1 - k][0]
        mine = (p - hip + aside / 2) @ aside > 0
        p0 = p
        p, q, loop, body = cut_off(p, q, (p[:, 1] <= top) & mine, ankle)
        same = cKDTree(p0).query(p)[1]
        trunk, sleeve = trunk[same], sleeve[same]
        p[loop, 1] = p[loop, 1].mean()
        start, count = p[loop].mean(0), len(p)
        rows = max(int(round((start[1] - low) / step)), 1)
        frames = []
        for y in np.linspace(start[1], low, rows + 1):
            axis = [np.interp(y, [ankle[1], knee[1], hip[1]], [ankle[a], knee[a], hip[a]]) for a in (0, 2)]
            shift = [start[a] - np.interp(start[1], [ankle[1], knee[1], hip[1]], [ankle[a], knee[a], hip[a]]) for a in (0, 2)]
            fade = np.clip((y - knee[1]) / (start[1] - knee[1]), 0, 1)
            frames.append((np.array([axis[0] + fade * shift[0], y, axis[1] + fade * shift[1]]), np.array([1., 0, 0]), np.array([0, 0, 1.])))
        p, q = tube(p, q, loop, frames, body[body[:, 1] > ankle[1]])
        trunk, sleeve = np.r_[trunk, np.zeros(len(p) - count, bool)], np.r_[sleeve, np.zeros(len(p) - count)]
    if low < waist and not legs:
        foot = points[points[:, 1].argmin()]
        p0 = p
        p, q, loop, body = cut_off(p, q, p[:, 1] <= waist, foot)
        from scipy.spatial import cKDTree
        same = cKDTree(p0).query(p)[1]
        trunk, sleeve = trunk[same], sleeve[same]
        if arms:
            p[trunk] = hang(p[trunk], chest)
        middle, count = p[loop].mean(0), len(p)
        rows = max(int(round((waist - low) / step)), 1)
        frames = [(np.array([middle[0], y, middle[2]]), np.array([1., 0, 0]), np.array([0, 0, 1.]))
                  for y in np.linspace(waist, low, rows + 1)]
        p[loop, 1] = waist
        p, q = tube(p, q, loop, frames, body)
        trunk, sleeve = np.r_[trunk, np.zeros(len(p) - count, bool)], np.r_[sleeve, np.zeros(len(p) - count)]
    return p, q, trunk, sleeve


def hanging_sleeves(arms, trunk_side=.45):
    """How firmly a point keeps its place where no outline speaks for it: the front and back of a sleeve lie on the arm,
    whatever the cloth below the arm does."""
    def stay(points, out):
        firm = np.zeros(len(points))
        for joints in arms:
            shoulder, elbow, wrist = (np.asarray(j, float) for j in joints)
            axis = (wrist - shoulder) / np.linalg.norm(wrist - shoulder)
            along = (points - shoulder) @ axis
            aside = np.cross([0, 1, 0], axis)
            aside /= np.linalg.norm(aside)
            far = np.linalg.norm(points - shoulder - along[:, None] * axis, axis=1)
            on = (along > trunk_side * np.linalg.norm(elbow - shoulder)) & (far < .3) & (np.sign(points[:, 0]) == np.sign(axis[0]))
            firm = np.where(on, np.clip((out @ aside) ** 2 * 2 - 1, 0, 1), firm)
        return firm
    return stay


def halve(points, quads, *extra):
    """Every face into four."""
    e = np.sort(np.stack([quads, np.roll(quads, -1, 1)], 2).reshape(-1, 2), 1)
    edges, back = np.unique(e, axis=0, return_inverse=True)
    mid = len(points) + back.reshape(-1, 4)
    centre = len(points) + len(edges) + np.arange(len(quads))
    faces = [np.stack([quads[:, k], mid[:, k], centre, mid[:, k - 1]], 1) for k in range(4)]
    more = [np.concatenate([e, e[edges].mean(1), e[quads].mean(1)]) for e in (points, *extra)]
    return more[0], np.concatenate(faces), *more[1:]


def split_long(points, quads, extra=None, most=.04, rounds=60):
    """Cut every strip of faces that is wider than `most` along its middle, from rim to rim, so that all faces stay
    four-sided. extra: a value per point that goes along."""
    points, quads, extra = points.copy(), quads.copy(), np.zeros(len(points)) if extra is None else extra.copy()
    skip = set()
    for _ in range(rounds):
        ends = np.stack([quads, np.roll(quads, -1, 1)], 2)
        size = np.linalg.norm(points[ends[:, :, 0]] - points[ends[:, :, 1]], axis=2)
        at = {}
        for f, k in np.ndindex(len(quads), 4):
            at.setdefault(tuple(sorted(ends[f, k])), []).append((f, k))
        for f, k in np.argwhere(size > most)[np.argsort(-size[size > most])]:
            if tuple(sorted(ends[f, k])) not in skip:
                break
        else:
            break
        first, strip = tuple(sorted(ends[f, k])), {}
        for start in at[first]:         # walk over opposite edges, both ways
            here = start
            while here is not None and here[0] not in strip:
                strip[here[0]] = here[1]
                over = tuple(sorted(ends[here[0], (here[1] + 2) % 4]))
                here = next((x for x in at[over] if x[0] != here[0]), None)
            if here is not None and (here[1] - strip[here[0]]) % 2:
                strip = None            # the strip crosses itself
                break
        if strip is None:
            skip.add(first)
            continue
        new, count = {}, len(points)
        for f, k in strip.items():
            for edge in (tuple(sorted(ends[f, k])), tuple(sorted(ends[f, (k + 2) % 4]))):
                new.setdefault(edge, count + len(new))
        middle = np.array(list(new))
        points, extra = np.r_[points, points[middle].mean(1)], np.r_[extra, extra[middle].mean(1)]
        more = []
        for f, k in strip.items():
            a, b, c, d = np.roll(quads[f], -k)
            low, high = new[tuple(sorted((a, b)))], new[tuple(sorted((c, d)))]
            quads[f] = a, low, high, d
            more.append((low, b, c, high))
        quads = np.r_[quads, np.array(more)]
    return points, quads, extra


class Cloth:
    def __init__(self, points, quads, sleeve=None):
        self.p, self.q = points, quads
        self.sleeve = np.zeros(len(points)) if sleeve is None else sleeve       # 1 on the points of a sleeve
        e = np.unique(np.sort(directed(quads), 1), axis=0)
        n = len(points)
        a = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        self.lap = sp.eye(n) - sp.diags(1 / np.asarray(a.sum(1)).ravel()) @ a
        self.edges = e

    def drape(self, room, gap, trunk, rounds=25):
        """Span hollows of the trunk the way cloth does: smooth, and step back out wherever that meets the dummy."""
        for _ in range(rounds):
            self.p = room.clear(self.p - .5 * trunk[:, None] * (self.lap @ self.p), gap)

    def relax(self, still, rounds=3):
        """Even out the faces by moving points along the cloth only; the points in `still` stay."""
        for _ in range(rounds):
            n, move = normals(self.p, self.q), -.4 * (self.lap @ self.p)
            move -= (move * n).sum(1, keepdims=True) * n
            self.p = self.p + np.where(still[:, None], 0, move)

    def fold(self, cameras, depths, ends, room, stiff=(8., 5., 3., 2., 2.), most=.05):
        """Lay the folds that the depth pictures show into the cloth, the wide ones first."""
        size, bend = len(self.p), self.lap.T @ self.lap
        ring = np.zeros(size, bool)
        ring[np.concatenate(rims(self.q))] = True
        sure = {}
        for yaw, d in depths.items():           # next to a jump in depth a point may belong to either side
            jump = nd.maximum_filter(d, 3) - nd.minimum_filter(d, 3) > .02
            sure[yaw] = ~nd.binary_dilation(jump) & (ends[yaw] < 0)
        for k in stiff:
            n = normals(self.p, self.q)
            want, weight = np.zeros(size), np.zeros(size)
            for yaw, cam in cameras.items():
                xy, z = cam.pixels(self.p)
                at = (xy - .5).T[::-1]
                turn = cam.facing(self.p, n)
                own = nd.map_coordinates(nearest(cam, self.p, self.q), at, order=0, mode="nearest")
                gap = nd.map_coordinates(depths[yaw], at, order=1, mode="nearest") - z
                clear = ((turn > .35) & (z > own - .015) & (np.abs(gap) < most)
                         & nd.map_coordinates(sure[yaw], at, order=0, mode="nearest"))
                want[clear] += (turn ** 3 * gap)[clear]
                weight[clear] += (turn ** 2)[clear]
            move = splu((sp.diags(weight + .02) + k * bend).tocsc()).solve(want)
            self.p = self.p + .8 * np.clip(move, -.02, .02)[:, None] * n
            # Where neighbouring faces have turned over, let the cloth fall smooth again.
            n = normals(self.p, self.q)
            face = np.cross(self.p[self.q[:, 2]] - self.p[self.q[:, 0]], self.p[self.q[:, 3]] - self.p[self.q[:, 1]])
            face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-12)
            rough = np.zeros(size)
            np.maximum.at(rough, self.q.ravel(), np.repeat(((n[self.q] * face[:, None]).sum(2).min(1) < .6) * 1., 4))
            for _ in range(4):
                self.p = self.p - .5 * (rough * ~ring)[:, None] * (self.lap @ self.p)
            self.relax(ring, 2)
            self.p = room.clear(self.p)

    def behind_sleeve(self, cam, xy, rim, turn, away):
        """Which rim points of the trunk have a sleeve between them and the drawn outline: that outline is the sleeve's."""
        import cv2
        mask = np.zeros((cam.size, cam.size), np.uint8)
        for face in np.round(xy[self.q[(self.sleeve[self.q] > .9).all(1)]] * 16).astype(np.int32):
            cv2.fillConvexPoly(mask, face, 1, shift=4)
        way = turn / np.maximum(np.linalg.norm(turn, axis=1, keepdims=True), 1e-9) * [1, -1]
        hit = np.zeros(len(rim), bool)
        for share in np.linspace(.1, 1, 15):
            at = np.clip((xy[rim] + way * (share * np.maximum(-away, 0) * cam.scale)[:, None]).astype(int), 0, cam.size - 1)
            hit |= mask[at[:, 1], at[:, 0]] > 0
        return hit & (self.sleeve[rim] < .5)

    def between(self, cam, xy, rim, turn, mine, drawn, most=.3):
        """Metres of drawn cloth between a rim point and the next own cloth outwards, 0 if there is none: a gap that the
        picture does not show, as between a trunk and a wide sleeve."""
        way = turn / np.maximum(np.linalg.norm(turn, axis=1, keepdims=True), 1e-9) * [1, -1]
        steps = np.arange(3, int(most * cam.scale))
        at = np.clip((xy[rim][:, None] + way[:, None] * steps[None, :, None]).astype(int), 0, cam.size - 1)
        own, cloth = mine[at[..., 1], at[..., 0]] > 0, drawn[at[..., 1], at[..., 0]]
        stop = own | ~cloth
        far = np.argmax(stop, 1)
        met = stop.any(1) & own[np.arange(len(rim)), far] & (far > 0) & (np.linalg.norm(turn, axis=1) > .6)
        return np.where(met, steps[far] / cam.scale, 0)

    def pull(self, cameras, alone, room, rounds=10, stiff=30., stay=None, out=None, trust=None):
        """Move the cloth out or in until its outline in every angle meets the drawn one. The whole way moved is kept
        smooth, not each step, so the cloth takes no dents from single angles.
        trust: how much each angle counts, a number or one for every pixel, 1 if not named. out: the way each point moves; for cloth that lies in folds, the outward way it had before it fell."""
        import cv2
        i, j = self.edges.T
        k = np.arange(len(i))
        slope = sp.coo_matrix((np.r_[np.ones(len(i)), -np.ones(len(i))], (np.r_[k, k], np.r_[i, j])), shape=(len(i), len(self.p))).tocsr()
        bend = (stiff * (self.lap.T @ self.lap) + .05 * (slope.T @ slope)).tocsc()
        base = self.p.copy()
        if out is None:
            out = normals(self.p, self.q)
            for _ in range(6):
                out = out - .5 * (self.lap @ out)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        moved = np.zeros(len(base))
        rest = 1e-3 + (0 if stay is None else stay(base, out))
        first = min(3, rounds - 1)           # wide sleeves come down first, else the trunk would fill their place
        for turn_no in range(rounds):
            n = normals(self.p, self.q)
            want, weight = np.zeros(len(base)), np.zeros(len(base))
            for yaw, cam in cameras.items():
                xy, _ = cam.pixels(self.p)
                mine = np.zeros((cam.size, cam.size), np.uint8)
                for face in np.round(xy[self.q] * 16).astype(np.int32):
                    cv2.fillConvexPoly(mine, face, 1, shift=4)
                rim = np.flatnonzero((np.abs(cam.facing(self.p, n)) < .35)
                                     & (cam.at(nd.distance_transform_edt(mine) / cam.scale, self.p) < .012))
                field, dx, dy = alone[yaw]
                away = cam.at(field, self.p[rim])
                grow = np.stack([cam.at(dx, self.p[rim]), cam.at(dy, self.p[rim])], 1)
                turn = cam.shift(self.p[rim], out[rim])
                facing = (grow * turn).sum(1)                       # sideways edges only: a hem is no outline to be pulled to
                sure = np.broadcast_to((trust or {}).get(yaw, 1.), (cam.size, cam.size)).astype(float)
                sure = nd.map_coordinates(sure, (xy[rim] - .5).T[::-1], order=0, mode="nearest")
                good = (facing > .6) & (np.abs(away) < .3) & (sure > 0)
                if self.sleeve.any():
                    good &= ~self.behind_sleeve(cam, xy, rim, turn, away) & ((turn_no >= first) | (self.sleeve[rim] > .5) | (away > -.06))
                    gap = np.where(good, 0, self.between(cam, xy, rim, turn, mine, field < 0))
                    wide = gap > .005               # both sides of a gap come half the way
                    want[rim[wide]] += sure[wide] * (moved[rim[wide]] + np.minimum(gap[wide] / 2 + .005, .06))
                    weight[rim[wide]] += sure[wide]
                want[rim[good]] += sure[good] * (moved[rim[good]] - np.clip(away[good], -.06, .06))
                weight[rim[good]] += sure[good]
            moved = splu((sp.diags(weight + rest) + bend).tocsc()).solve(want)
            self.p = room.clear(base + moved[:, None] * out)

    def calm(self, room, steep=35, rounds=12):
        """Iron out places where the cloth is crumpled: neighbouring faces that turn sharply both ways within one step."""
        ring = np.zeros(len(self.p), bool)
        ring[np.concatenate(rims(self.q))] = True
        near = (self.lap != 0).astype(float)
        for _ in range(rounds):
            n = np.cross(self.p[self.q[:, 2]] - self.p[self.q[:, 0]], self.p[self.q[:, 3]] - self.p[self.q[:, 1]])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            mean = normals(self.p, self.q)
            bad = np.zeros(len(self.p))
            np.maximum.at(bad, self.q.ravel(), np.repeat(((mean[self.q] * n[:, None]).sum(2).min(1) < np.cos(np.radians(steep))) * 1., 4))
            if not bad.any():
                break
            for _ in range(2):
                bad = np.minimum(near @ bad, 1)
            self.iron(np.where((bad > 0) & ~ring, .01, 1e4))
            self.p = room.clear(self.p)

    def iron(self, hold, even=12):
        """One even bend through all points that are not held. The mean roundness stays, else a sleeve would be pinched.
        even: over how many faces that roundness is taken."""
        bow = self.lap @ self.p
        for _ in range(even):
            bow = bow - .5 * (self.lap @ bow)
        solve = splu((sp.diags(hold) + self.lap.T @ self.lap).tocsc()).solve
        self.p = np.stack([solve(hold * self.p[:, a] + self.lap.T @ bow[:, a]) for a in range(3)], 1)

    def join(self, room, level, below=.25, above=.1, rounds=4):
        """One even bend from the trunk into the legs, so that no step stays under a belly or a seat."""
        y = self.p[:, 1] - level
        far = np.maximum(np.maximum(y - above, -below - y), 0) / .05
        for _ in range(rounds):
            self.iron(.001 + 1e4 * np.minimum(far, 1) ** 2, even=60)
            self.p = room.clear(self.p)

    def legs_apart(self, legs, level, gap=.001, ease=.03):
        """Two trouser legs may touch and never pass through each other: each stays on its own side of the middle between
        the two legs of the body. The middle and the way across follow the legs, so a wide stance is fine."""
        axes = [np.asarray(leg, float)[::-1] for leg in legs]            # upwards, as np.interp wants it
        lines = [np.stack([np.interp(self.p[:, 1], leg[:, 1], leg[:, k]) for k in (0, 2)], 1) for leg in axes]
        across = lines[0] - lines[1]
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-9)
        out = ((self.p[:, [0, 2]] - (lines[0] + lines[1]) / 2) * across).sum(1)
        for top in np.arange(level, level - .3, -.01):                   # where the cloth itself divides
            faces = self.q[(self.p[self.q][:, :, 1] < top).all(1)]
            if not len(faces):
                return
            label = parts(faces)
            large = [np.unique(faces[label == k]) for k, n in zip(*np.unique(label, return_counts=True)) if n > len(faces) / 5]
            if len(large) == 2:
                break
        else:
            return
        for mine in large:
            side = np.sign(np.median(out[mine]))
            room = gap * np.clip((top - self.p[mine, 1]) / ease, 0, 1)
            move = np.maximum(room - side * out[mine], 0) * side
            self.p[np.ix_(mine, [0, 2])] += move[:, None] * across[mine]
        return top, ((self.p[:, [0, 2]] - (lines[0] + lines[1]) / 2) * across).sum(1), across

    def crease(self, legs, level, gap, reach=.02):
        """Where the legs part, the cloth runs from the left leg to the right one without turning back on itself: only the
        place between the legs is put in order, height and depth stay."""
        found = self.legs_apart(legs, level, gap)
        if found is None:
            return
        top, out, across = found
        y = self.p[:, 1]
        free = (np.abs(out) < reach) & (y > top) & (y < level + 2 * reach)
        solve = splu((sp.diags(1. * free) @ self.lap + sp.diags(1. * ~free)).tocsc()).solve
        new = solve(np.where(free, 0, out))
        soft = .5 * np.clip((y - top) / reach + 3, 0, 1) * np.clip(2 - np.abs(out) / reach, 0, 1) * (y < level + 2 * reach)
        for _ in range(20):         # no step where the ordered piece begins
            new = new - soft * (self.lap @ new)
        self.p[:, [0, 2]] += (new - out)[:, None] * across
        self.legs_apart(legs, level, gap, ease=.004)

    def taut(self, room, gap, top, bottom, reach=.1, sides=(1, -1)):
        """Between shoulders and waist cloth lies taut over the high places of chest and back. A skin under tension is laid
        over the front and another over the back; it spans the hollows and never stands above the high places. Then every
        shape smaller than `reach`, a hand's breadth, is evened out. Points move only forwards or backwards; the sides, the
        sleeves and both ends keep their place."""
        near = (self.lap != 0).astype(float)
        near = sp.diags(1 / np.asarray(near.sum(1)).ravel()) @ near
        y = self.p[:, 1]
        trunk = (self.sleeve < .5) * 1.
        for _ in range(5):              # keep away from the armpits
            trunk = np.minimum(trunk, near @ trunk)
        ends = np.clip(np.minimum(top - y, y - bottom) / (reach / 2), 0, 1) * (trunk > .99)
        true = facing = normals(self.p, self.q)[:, 2]
        for _ in range(8):
            facing, ends = near @ facing, near @ ends
        cell = reach / 16
        for side in sides:              # front, back
            zone = ends * np.clip((np.minimum(facing, true) if side > 0 else -np.maximum(facing, true)) / .35 - 1, 0, 1)
            seen = (facing * side > .05) & (true * side > .05) & (trunk > 0) & (y > bottom - reach) & (y < top + reach)
            if (zone[seen] > .5).sum() < 20:
                continue
            index = np.flatnonzero(seen)                    # cloth in the crease of the armpit lies behind the chest: not seen
            beside = cKDTree(self.p[index][:, :2]).query_ball_point(self.p[index][:, :2], 2.5 * cell)
            front = np.array([self.p[index[b], 2].max() if side > 0 else -self.p[index[b], 2].min() for b in beside])
            seen[index[front - self.p[index, 2] * side > reach / 3]] = False
            flat, high = self.p[seen][:, :2], self.p[seen][:, 2] * side
            low = flat.min(0) - 2 * cell
            wide, tall = np.ceil((flat.max(0) - low) / cell).astype(int) + 3
            place = low + cell * np.stack(np.meshgrid(np.arange(wide), np.arange(tall), indexing="ij"), -1).reshape(-1, 2)
            far = cKDTree(flat).query(place)[0]
            values = LinearNDInterpolator(flat, np.stack([high, zone[seen]], 1))(place)
            cloth = np.isfinite(values[:, 0]) & (far < 2.5 * cell)
            sheet, free = np.where(cloth, values[:, 0], 0), np.where(cloth, values[:, 1], 0)
            step = lambda n: sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
            along, up = sp.kron(step(wide), sp.eye(tall)).tocsr(), sp.kron(sp.eye(wide), step(tall)).tocsr()
            pull = along.T @ along + up.T @ up
            hold = np.where(cloth, 10 * (1 - np.minimum(1.2 * free, 1)) ** 4, 0) + 1e-9
            skin, touch = sheet, cloth.copy()
            for _ in range(60):         # which places rest on the high places
                skin = splu((pull + sp.diags(hold + 1e3 * touch)).tocsc()).solve((hold + 1e3 * touch) * sheet)
                new = np.where(touch, pull @ skin + hold * (skin - sheet) > 0, cloth & (skin < sheet - 1e-5))
                if (new == touch).all():
                    break
                touch = new
            skin = skin.reshape(wide, tall)
            valid = (cloth & (free > .05)).reshape(wide, tall)          # neither sleeves nor what lies round the corner
            parts, count = nd.label(valid)
            sizes = np.bincount(parts.ravel(), minlength=count + 1)
            valid &= sizes[parts] > .1 * sizes[1:].max()
            # At the sides nothing moves.
            still = cloth.reshape(wide, tall) & ~valid
            off = np.clip(nd.distance_transform_edt(~still) * cell / reach * 3 - .3, 0, 1) if still.any() else np.ones(still.shape)
            valid &= off > 0
            soft = even_out(skin, valid, .35 * reach / cell)
            at = np.stack([place[:, 0], place[:, 1], side * soft.ravel()], 1)
            short = np.where(off > .5, np.maximum(gap - room(at), 0).reshape(wide, tall), 0) * valid
            soft += nd.gaussian_filter(nd.grey_dilation(short, footprint=np.hypot(*np.mgrid[-8:9, -8:9]) <= 8), 4)
            share = np.where(valid, off * off * (3 - 2 * off), 0) * np.minimum(1.2 * free, 1).reshape(wide, tall)
            at = ((self.p[seen, :2] - low) / cell).T
            height, share = (nd.map_coordinates(x, at, order=1) for x in (soft, share))
            self.p[seen, 2] += (side * height - self.p[seen, 2]) * share
        self.p = room.clear(self.p, gap)

    def rest_on(self, room, gap, inner, rounds=3):
        """Where the body touches the cloth, small shapes of the body must not show: bend the cloth evenly there and lift
        it off in soft slopes. inner: 0 on the rims, which stay."""
        near = (self.lap != 0).astype(float)
        near = sp.diags(1 / np.asarray(near.sum(1)).ravel()) @ near

        def outwards():
            way = np.stack([room(self.p, a) for a in room.slope], 1)
            for _ in range(6):
                way = near @ way
            return way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)
        # In an armpit the cloth lies between two parts of the body: leave it.
        free = ((outwards() * normals(self.p, self.q)).sum(1) > .8) * 1.
        zone = (room(self.p) < gap + .003) * free
        for _ in range(6):
            zone = np.maximum(zone, near @ zone)
            free = near @ free
        zone = np.clip(1.5 * zone, 0, 1) * inner * (free > .95)
        for _ in range(4):
            zone = near @ zone * inner
        for _ in range(rounds):
            self.iron(.003 + 1e4 * (1 - zone) ** 4, even=40)
            for _ in range(8):
                deep = np.clip(gap - room(self.p), 0, .004) * (zone > .05)
                if deep.max() < 2e-4:
                    break
                slope = deep
                for _ in range(25):
                    slope = np.maximum(deep, near @ slope)
                self.p = self.p + (slope * np.minimum(4 * zone, 1))[:, None] * outwards()
            self.p = room.clear(self.p, gap)

    def hem(self, room, wave=.12, reach=.05, corner=50):
        """Give every opening one smooth closed line with evenly spaced points; the cloth behind follows and its folds
        run out before it. True corners, as at the foot of an open front, stay corners."""
        size = len(self.p)
        move, ring = np.zeros((size, 3)), np.zeros(size, bool)
        for loop in rims(self.q):
            line = smooth_line(self.p[loop], wave, corner)
            move[loop], ring[loop] = line - self.p[loop], True
        i, j = self.edges.T
        k = np.arange(len(i))
        slope = sp.coo_matrix((np.r_[np.ones(len(i)), -np.ones(len(i))], (np.r_[k, k], np.r_[i, j])), shape=(len(i), size)).tocsr()
        step = np.linalg.norm(self.p[i] - self.p[j], axis=1).mean()
        follow = splu((slope.T @ slope + sp.diags(ring * 1e4 + (step / reach) ** 2 * 2)).tocsc())
        self.p = self.p + np.stack([follow.solve(ring * 1e4 * move[:, a]) for a in range(3)], 1)
        from scipy.spatial import cKDTree
        away = cKDTree(self.p[ring]).query(self.p)[0]
        hold = np.where(ring, 1e4, np.where(away > reach, 1e4, (away / reach) ** 4 * .3 + 1e-6))
        self.iron(hold)
        self.relax(ring)
        self.p = room.clear(self.p)

    def take_edges(self, cameras, ends, dummy, room, most=.03, rounds=4, reach=.04, stiff=3., trust=None, unknown=None, corners=True):
        """Put the rims onto the edges that the pictures show, corners included. Each picture only says how far a point
        lies off across the drawn line; along the line and in depth it stays free. A drawn line that no rim runs along is
        the side of the cloth, not its end, and where the two meet is no corner.
        corners: False for a garment whose ends are all round, such as trousers."""
        from scipy.spatial import cKDTree
        size, loops = len(self.p), rims(self.q)
        ring = np.zeros(size, bool)
        ring[np.concatenate(loops)] = True
        lines = {}
        for yaw, cam in cameras.items():
            # Along the dummy's own outline a leg ends before the inner side of the cloth, not the cloth.
            solid = dummy[yaw] > -100
            own = nd.binary_dilation(solid, iterations=4) & ~nd.binary_erosion(solid, iterations=4)
            if unknown and yaw in unknown:
                own |= nd.binary_dilation(unknown[yaw], iterations=4)
            lines[yaw] = drawn_lines(ends[yaw], max(int(.03 * cam.scale), 3), own)
        i, j = self.edges.T
        k = np.arange(len(i))
        slope = sp.coo_matrix((np.r_[np.ones(len(i)), -np.ones(len(i))], (np.r_[k, k], np.r_[i, j])), shape=(len(i), size)).tocsr()
        step = np.linalg.norm(self.p[i] - self.p[j], axis=1).mean()
        follow = splu((slope.T @ slope + sp.diags(ring * 1e4 + (step / reach) ** 2 * 2)).tocsc())
        before, after, long = np.arange(size), np.arange(size), np.zeros(size, bool)
        for loop in loops:
            long[loop] = np.linalg.norm(np.roll(self.p[loop], -1, 0) - self.p[loop], axis=1).sum() > 1      # a cuff is round
            before[loop], after[loop] = np.roll(loop, 1), np.roll(loop, -1)
        for _ in range(rounds):
            n, at = normals(self.p, self.q), np.flatnonzero(ring)
            left, right = np.zeros((size, 3, 3)), np.zeros((size, 3))
            fixed = np.zeros(size, bool)
            for yaw, cam in cameras.items():
                points, across, corner, arms = lines[yaw]
                if not corners:             # where a hem turns into the side of the leg it says nothing about its height
                    level = np.abs(across[:, 1]) > .9
                    points, across, corner, arms = points[level], across[level], corner[level], arms[level]
                if not len(points):
                    continue
                xy, z = cam.pixels(self.p)
                front = np.maximum(dummy[yaw], nearest(cam, self.p, self.q))
                turn = cam.facing(self.p, n)
                seen = at[(turn[at] > .35) & (z[at] > nd.map_coordinates(front, (xy[at] - .5).T[::-1], order=0, mode="nearest") - .015)]
                if not len(seen):
                    continue
                far, near = cKDTree(points).query(xy[seen])
                run = xy[after[after[seen]]] - xy[before[before[seen]]]
                run /= np.maximum(np.linalg.norm(run, axis=1, keepdims=True), 1e-9)
                good = (far < most * cam.scale) & (np.abs((run * across[near]).sum(1)) < .6)
                who, near = seen[good], near[good]
                off = ((points[near] - xy[who]) * across[near]).sum(1) / cam.scale
                # A round hem only moves up and down: small errors between the angles would else push it sideways.
                way = corners * across[near][:, :1] * cam.rot[0] - across[near][:, 1:] * cam.rot[1]
                sure = np.broadcast_to((trust or {}).get(yaw, 1.), (cam.size, cam.size))
                sure = nd.map_coordinates(sure.astype(float), (xy - .5).T[::-1], order=0, mode="nearest")
                weight = sure[who] * turn[who] ** 2
                left[who] += weight[:, None, None] * way[:, :, None] * way[:, None]
                right[who] += (weight * off)[:, None] * way
                tree = cKDTree(xy[seen])
                for c in np.flatnonzero(corner & corners):        # the closest rim point becomes the corner
                    if tree.query(arms[c])[0].max() > most * cam.scale / 2:
                        continue
                    gap = np.linalg.norm(xy[seen] - points[c], axis=1)
                    if gap.min() < 2 * most * cam.scale:
                        v = seen[gap.argmin()]
                        if not long[v]:
                            continue
                        for a, axis in ((0, cam.rot[0]), (1, -cam.rot[1])):
                            left[v] += 20 * sure[v] * turn[v] ** 2 * np.outer(axis, axis)
                            right[v] += 20 * sure[v] * turn[v] ** 2 * (points[c] - xy[v])[a] / cam.scale * axis
                        fixed[v] = True
            move = np.zeros((size, 3))
            for loop in loops:                          # one smooth move per rim; only at a corner may it bend
                count = len(loop)
                k = np.arange(count)
                bow = sp.coo_matrix((np.r_[np.full(count, 2.), -np.ones(2 * count)], (np.r_[k, k, k], np.r_[k, (k + 1) % count, (k - 1) % count])),
                                    shape=(count, count)).tocsr()
                bow = sp.diags(np.where(fixed[loop], 0, stiff)) @ bow
                rows, columns = (3 * k[:, None, None] + a for a in (np.arange(3)[None, :, None], np.arange(3)[None, None, :]))
                data = left[loop] + .02 * np.eye(3)
                known = sp.coo_matrix((data.ravel(), (np.broadcast_to(rows, data.shape).ravel(), np.broadcast_to(columns, data.shape).ravel())), shape=(3 * count,) * 2)
                move[loop] = splu((known + sp.kron(bow.T @ bow, sp.eye(3))).tocsc()).solve(right[loop].ravel()).reshape(-1, 3)
            for loop in loops:                          # keep the points evenly spaced between the corners
                line = self.p[loop] + move[loop]
                for _ in range(4):
                    bow, along = (np.roll(line, 1, 0) + np.roll(line, -1, 0)) / 2 - line, np.roll(line, -1, 0) - np.roll(line, 1, 0)
                    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
                    line = line + np.where(fixed[loop][:, None], 0, .5 * (bow * along).sum(1, keepdims=True) * along)
                move[loop] = line - self.p[loop]
            self.p = self.p + np.stack([follow.solve(ring * 1e4 * move[:, a]) for a in range(3)], 1)
            self.p = room.clear(self.p)

    def crop(self, cameras, alone, dummy, room=.06, quiet=None, beyond=None):
        """Drop what lies far outside the garment in any angle, so head and hands do not take part. What the dummy hides
        in an angle, as the back behind an open front, is unknown there and stays.
        quiet: pixels that say nothing, by angle. beyond: metres of each point past the end of a tucked garment, and whether it is tucked in; no picture shows it there."""
        out = np.full(len(self.p), -1.)
        for yaw, cam in cameras.items():
            xy, z = cam.pixels(self.p)
            hidden = nd.map_coordinates(dummy[yaw], (xy - .5).T[::-1], order=0, mode="nearest") > z + .003
            if quiet and yaw in quiet:
                hidden |= nd.map_coordinates(quiet[yaw], (xy - .5).T[::-1], order=0, mode="nearest")
            out = np.maximum(out, np.where(hidden, -1, cam.at(alone[yaw][0], self.p)))
        if beyond is not None:
            past, tucked = beyond(self.p)
            tucked &= self.sleeve < .5
            out = np.where(tucked, past, out)
        self.__init__(*compact(self.p, tidy(largest(self.q[whole(self.p, self.q, (out[self.q] < room).all(1))])), self.sleeve))

    def span(self, top, room, step=.025, turns=36, free=None, share=None):
        """Let the trunk hang straight between the chest and the places where outlines have pulled it: a hollow that no
        picture shows, as behind wide sleeves, is spanned. Where a waist is drawn, the next pull takes it in again.
        free: which points take part, all if not given; share: how much of the way each point goes."""
        on = np.flatnonzero((self.sleeve < .5) & (self.p[:, 1] < top) & (True if free is None else free))
        if len(on) < 50:
            return
        middle = np.array([(self.p[on, a].min() + self.p[on, a].max()) / 2 for a in (0, 2)])
        way = self.p[on][:, [0, 2]] - middle
        reach, angle = np.hypot(*way.T), np.mod(np.arctan2(way[:, 1], way[:, 0]), 2 * np.pi) / (2 * np.pi) * turns
        level = (top - self.p[on, 1]) / step
        rows = int(level.max()) + 2
        cell = np.round(level).astype(int) * turns + np.round(angle).astype(int) % turns
        count = np.bincount(cell, minlength=rows * turns)
        wide = np.zeros(rows * turns)
        np.maximum.at(wide, cell, reach)                    # the highest point carries the cloth
        wide, count = wide.reshape(rows, turns), count.reshape(rows, turns)
        # Beside the armpits the shoulders are no measure for the width below: there only front and back count.
        beside = int(.15 / step), np.abs(np.cos(2 * np.pi * np.arange(turns) / turns)) > .6
        if self.sleeve.any():
            count[:beside[0], beside[1]] = 0
        lift, known, base, full_round = np.zeros_like(wide), np.zeros_like(wide), np.zeros_like(wide), wide.copy()
        for row in range(rows):
            if (count[row] > 0).sum() > turns / 3:
                full_round[row] = round_out(wide[row], count[row] > 0)
        for k in range(turns):
            have = np.flatnonzero(count[:, k])
            if len(have) > 2:
                full, taut = (np.interp(np.arange(rows), have, x[have, k]) for x in (wide, full_round))
                full[have[-1] + 1:] = taut[have[-1] + 1:] = 0
                lift[:, k] = np.where(full > 0, straight_down(taut[:, None])[:, 0] - full, 0)
                known[:, k], base[:, k] = 1, full
        raw = lift.copy()
        # Directions without a column of points take the hollow of their neighbours.
        lift, known = (nd.gaussian_filter(x, 1, mode=("nearest", "wrap")) for x in (lift, known))
        lift = np.maximum(lift / np.maximum(known, .2), raw)
        have = np.flatnonzero(base.any(0))
        for k in np.flatnonzero(~base.any(0)):          # a direction without points of its own is like the next one
            next_one = have[np.abs((have - k + turns / 2) % turns - turns / 2).argmin()]
            if min((next_one - k) % turns, (k - next_one) % turns) < 3:
                base[:, k], lift[:, k] = base[:, next_one], lift[:, next_one]
        # The trunk becomes one smooth taut surface; nothing of the body below shows in it.
        if self.sleeve.any():
            base[:beside[0]][:, beside[1]] = 0
        whole = nd.gaussian_filter((base > 0) * 1., 1, mode=("nearest", "wrap"))
        taut = nd.gaussian_filter(np.where(base > 0, base + lift, 0), 1, mode=("nearest", "wrap")) / np.maximum(whole, .2)
        taut, sound = (nd.map_coordinates(np.c_[x, x[:, :1]], [level, angle], order=1, mode="nearest") for x in (taut, whole))
        more = np.clip(2 * sound - 1, 0, 1) * np.clip(level / 3, 0, 1) * (taut - reach)
        if share is not None:
            more = more * share[on]
        self.p = self.p.copy()
        self.p[on[:, None], [0, 2]] += (more / np.maximum(reach, 1e-6))[:, None] * way
        self.p = room.clear(self.p)

    def belongs(self, cameras, ends, alone, dummy, partly=(), quiet=None, beyond=None):
        """Metres inside the garment along the cloth: 0 on a drawn hem or front edge, negative beyond it."""
        n, size = normals(self.p, self.q), len(self.p)
        body = n
        for _ in range(8):
            body = body - .5 * (self.lap @ body)
        body /= np.maximum(np.linalg.norm(body, axis=1, keepdims=True), 1e-9)
        vote, seen = np.zeros(size), np.zeros(size)
        most = np.full(size, -.03)
        for yaw, cam in cameras.items():
            xy, z = cam.pixels(self.p)
            front = np.maximum(dummy[yaw], nearest(cam, self.p, self.q))
            turn = cam.facing(self.p, n)
            clear = (turn > .4) & (z > nd.map_coordinates(front, (xy - .5).T[::-1], order=0, mode="nearest") - .012)
            edge = ends[yaw]
            if quiet and yaw in quiet:
                clear &= ~nd.map_coordinates(quiet[yaw], (xy - .5).T[::-1], order=0, mode="nearest")
            vote[clear] += turn[clear] * np.clip(-cam.at(edge, self.p[clear]), -.03, .03)
            seen[clear] += turn[clear]
            # Measured a little inside the cloth, so that its own side is no end and only hems count.
            past = cam.at(alone[yaw][0], self.p - .03 * body)
            if yaw in partly:       # what the dummy hides in this angle is unknown, not missing
                past[nd.map_coordinates(dummy[yaw], (xy - .5).T[::-1], order=0, mode="nearest") > z + .003] = -.03
            if quiet and yaw in quiet:
                at = cam.pixels(self.p - .03 * body)[0]
                past[nd.map_coordinates(quiet[yaw], (at - .5).T[::-1], order=0, mode="nearest")] = -.03
            most = np.maximum(most, past)
        value = np.where(seen > .3, vote / np.maximum(seen, .3), .03)
        value = np.minimum(value, -most)
        if beyond is not None:
            past, tucked = beyond(self.p)
            tucked &= self.sleeve < .5
            value = np.where(tucked, np.clip(-past, -.03, .03), value)
        return splu((sp.eye(size) + .1 * (self.lap.T @ self.lap)).tocsc()).solve(value)

    def trim(self, inside, passes=6):
        """Keep the faces that are cloth, slide the rims onto the drawn ends and even out the rows behind them.
        inside(): metres inside the garment for each point, asked again after every move."""
        value = inside()
        keep = whole(self.p, self.q, value[self.q].mean(1) > 0)
        self.__init__(*compact(self.p, tidy(largest(self.q[keep])), self.sleeve))
        i, j = np.r_[self.edges, self.edges[:, ::-1]].T
        loops = rims(self.q)
        ring = np.zeros(len(self.p), bool)
        ring[np.concatenate(loops)] = True
        leave = ring[i] & ~ring[j]
        for _ in range(passes):
            value = inside()
            out = np.zeros_like(self.p)
            np.add.at(out, i[leave], self.p[i[leave]] - self.p[j[leave]])
            for loop in loops:
                line, way = self.p[loop], out[loop]
                # A few odd points, as beside a hand that covers the cuff, do not bend the end.
                go = np.clip(nd.median_filter(value[loop], 7, mode="wrap"), -.015, .015)
                for _ in range(3):
                    way = way + np.roll(way, 1, 0) + np.roll(way, -1, 0)
                    go = (go + np.roll(go, 1) + np.roll(go, -1)) / 3
                along = np.roll(line, -1, 0) - np.roll(line, 1, 0)
                along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
                way -= (way * along).sum(1, keepdims=True) * along
                way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
                line = line + go[:, None] * way
                # Straighten the end along the cloth only: free smoothing would draw it together like a purse.
                bow = (np.roll(line, 1, 0) + np.roll(line, -1, 0)) / 2 - line
                self.p[loop] = line + .7 * (bow * way).sum(1, keepdims=True) * way + .5 * (bow * along).sum(1, keepdims=True) * along
            self.relax(ring)


def drawn_lines(field, reach, skip):
    """The edge of a cut-out as points, the direction across it at each point, which points are corners, and the points
    of the edge at `reach` on both sides of each. skip: pixels where an edge says nothing.
    field: metres to the edge, negative inside; reach: pixels on either side over which a turn counts."""
    import cv2
    points, across, corner, arms = [], [], [], []
    for line in cv2.findContours((field < 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        line = line[:, 0].astype(float) + .5
        if len(line) < 6 * reach:
            continue
        calm = nd.gaussian_filter1d(line, 1.5, axis=0, mode="wrap")
        a, b = np.roll(calm, -reach, 0) - calm, calm - np.roll(calm, reach, 0)
        turn = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.maximum(np.hypot(*a.T) * np.hypot(*b.T), 1e-9), -1, 1)))
        sharp = (turn > 50) & (turn == nd.maximum_filter1d(turn, 2 * reach + 1, mode="wrap"))
        along = np.roll(calm, -2, 0) - np.roll(calm, 2, 0)
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9)
        use = ~skip[line[:, 1].astype(int), line[:, 0].astype(int)]
        points.append(np.where(sharp[:, None], line, calm)[use])
        across.append(np.stack([-along[:, 1], along[:, 0]], 1)[use])
        corner.append(sharp[use])
        arms.append(np.stack([np.roll(calm, -reach, 0), np.roll(calm, reach, 0)], 1)[use])
    if not points:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, bool), np.zeros((0, 2, 2))
    return tuple(np.concatenate(x) for x in (points, across, corner, arms))


def smooth_line(line, wave=.12, corner=50, window=.04):
    """A closed line without waves shorter than `wave` metres, its points evenly spaced between its corners."""
    count = len(line)
    steps = np.linalg.norm(np.roll(line, -1, 0) - line, axis=1)
    total = steps.sum()
    many = max(int(total / .003), 4 * count)
    at = np.arange(many) * total / many
    path, closed = np.r_[0, np.cumsum(steps)], np.r_[line, line[:1]]
    fine = np.stack([np.interp(at, path, closed[:, a]) for a in range(3)], 1)
    calm = nd.gaussian_filter1d(fine, window / 4 / (total / many), axis=0, mode="wrap")
    k = max(int(window / (total / many)), 1)
    a, b = np.roll(calm, -k, 0) - calm, calm - np.roll(calm, k, 0)
    turn = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12), -1, 1)))
    # A cuff or a neck is one round line; only a long rim has corners.
    peak = (total > 1) & (turn == nd.maximum_filter1d(turn, 2 * k + 1, mode="wrap")) & (turn > corner)
    corners = np.flatnonzero(peak)
    sigma = min(wave, total / 6) / 4 / (total / many)     # a narrow cuff keeps its flat shape
    if not len(corners):
        out = nd.gaussian_filter1d(fine, sigma, axis=0, mode="wrap")
        spread = np.sqrt(((fine - fine.mean(0)) ** 2).sum() / max(((out - out.mean(0)) ** 2).sum(), 1e-12))
        out = out.mean(0) + (out - out.mean(0)) * min(spread, 1.15)     # smoothing draws a ring together: give the width back
        ends = [0, many]
        out = np.r_[out, out[:1]]
    else:
        fine = np.roll(fine, -corners[0], 0)
        out = np.r_[fine, fine[:1]].copy()
        ends = [*(corners - corners[0]), many]
        for start, stop in zip(ends[:-1], ends[1:]):
            part = out[start:stop + 1]
            straight = part[:1] + np.linspace(0, 1, len(part))[:, None] * (part[-1:] - part[:1])
            bow = part - straight
            odd = np.concatenate([-bow[::-1], bow[1:], -bow[::-1][1:]])       # mirrored so that both corners hold still
            out[start:stop + 1] = straight + nd.gaussian_filter1d(odd, sigma, axis=0)[len(part) - 1:2 * len(part) - 1]
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))]
    marks = [path[e] for e in ends]
    # Points stay in order; each stretch gets as many as it had, spread evenly.
    origin = 0 if not len(corners) else at[corners[0]]
    own = np.mod(np.r_[0, np.cumsum(steps)][:-1] - origin, total)
    turnover = int(np.argmin(own))
    own = np.roll(own, -turnover)
    bounds = [at[e] if e < many else total for e in ends]
    if len(corners):
        first = [int(np.argmin(np.abs(own - b))) for b in bounds[:-1]] + [count]
        first[0] = 0
        if any(y <= x for x, y in zip(first[:-1], first[1:])):
            return line
    else:
        first = [0, count]
    # Spacing is evened out between neighbours, not over the whole rim: that would drag a long front edge sideways.
    gaps, where = np.diff(np.r_[own, own[0] + total]), []
    for i in range(len(first) - 1):
        part = gaps[first[i]:first[i + 1]]
        part = nd.gaussian_filter1d(part, 5, mode="nearest" if len(corners) else "wrap") if len(part) > 40 else np.full(len(part), part.mean())
        where.append(marks[i] + (np.cumsum(part) - part) / part.sum() * (marks[i + 1] - marks[i]))
    where = np.concatenate(where)
    if not len(corners):
        where = where + own[0]
    result = np.stack([np.interp(np.mod(where, path[-1]), path, out[:, a]) for a in range(3)], 1)
    return np.roll(result, turnover, 0)


def nearest(cam, points, quads, far=False):
    """Nearest depth per pixel by drawing the faces from back to front; far: the farthest."""
    import cv2
    xy, z = cam.pixels(points)
    deep = z[quads].mean(1)
    out = np.full((cam.size, cam.size), -1e3, np.float32)
    for k in np.argsort(-deep if far else deep):
        cv2.fillConvexPoly(out, np.round(xy[quads[k]] * 16).astype(np.int32), float(deep[k]), shift=4)
    return out


def enclosed(mask):
    """Pixels with the mask on both sides in their row, or above and below in their column."""
    across = np.maximum.accumulate(mask, 1) & np.maximum.accumulate(mask[:, ::-1], 1)[:, ::-1]
    along = np.maximum.accumulate(mask, 0) & np.maximum.accumulate(mask[::-1], 0)[::-1]
    return across | along


def covered(cam, points, quads, front):
    """Where cloth that faces the camera lies behind something nearer, such as the trunk behind an arm."""
    import cv2
    xy, z = cam.pixels(points)
    faces = quads[cam.facing(points, normals(points, quads))[quads].mean(1) > .1]
    at = np.clip(xy[faces].mean(1).astype(int), 0, cam.size - 1)
    out = np.zeros((cam.size, cam.size), np.uint8)
    for face in faces[z[faces].mean(1) < front[at[:, 1], at[:, 0]] - .02]:
        cv2.fillConvexPoly(out, np.round(xy[face] * 16).astype(np.int32), 1, shift=4)
    return (out > 0) & (front > -100)


def widened(mask, scale, most=.04):
    """The mask grown to both sides, not up or down. A leg ends at its hem only: where its inner side shows a little beside
    the drawn leg, the drawing and the cloth disagree about the width, but the cloth does not end."""
    return nd.binary_dilation(mask, np.ones((1, 2 * int(most * scale) + 1)))


def opened(seen, dummy, scale):
    """Cloth seen through an open front. Down to the legs the dummy shows in the opening; between them only the inner
    side of the back does, in the garment's own colour. Go on with both edges in a straight line down to the hem."""
    rows = np.arange(len(seen))[:, None]
    through = dummy & ~seen & np.maximum.accumulate(seen, 1) & np.maximum.accumulate(seen[:, ::-1], 1)[:, ::-1]
    label, count = nd.label(through)
    out, columns = np.zeros_like(seen), np.arange(seen.shape[1])
    for k in range(1, count + 1):
        one = label == k
        high = np.flatnonzero(one.any(1))
        if len(high) < .15 * scale:
            continue
        # The lowest full rows, before the opening runs out along the inside of the legs.
        width = one.sum(1)
        full = high[width[high] > .6 * np.median(width[high])]
        use = full[-max(int(.15 * scale), 5):]
        foot = use[-1] + 1
        left, right = np.argmax(one[use], 1), one.shape[1] - 1 - np.argmax(one[use][:, ::-1], 1)
        a, b = (np.polyval(np.polyfit(use, side, 1), rows) for side in (left, right))
        out |= (rows >= foot - .1 * scale) & (columns >= a) & (columns <= b) & seen & ~dummy
    return out


def thicken(points, quads, thick=.003):
    """A closed sheet: the outer side, the inner side and a strip of faces round every rim."""
    n, k = normals(points, quads), len(points)
    sides = [np.stack([np.roll(r, -1), r, r + k, np.roll(r, -1) + k], 1) for r in rims(quads)]
    return np.concatenate([points, points - thick * n]), np.concatenate([quads, quads[:, ::-1] + k, *sides])


def tailor(dummy, cameras, pictures, waist, arms=(), thick=.003, fine=True, legs=(), apart=None, tucked=None, under=0):
    """dummy: (points, quads). pictures: {yaw: {"seen": where the garment is seen on the dummy,
    "alone": its outline by itself, optional, "unknown": where something else hides it, optional, "depth": metres towards the
    camera from its centre, optional but needed for folds, "trust": how much this angle counts, 1 if not given; may be one
    number per pixel}}. What no picture shows is assumed: see ASSUMED.
    thick is the thickness on a figure of the size NORMAL.
    arms: (shoulder, elbow, wrist) points for sleeves. legs: two times (hip, knee, ankle) for trousers.
    apart: the dummy's points of head and hands, which do not count for the size of the figure.
    tucked: (point, way, metres): past the plane through `point` the garment lies flat on the body inside another one, and
    it ends that many metres further along `way`. under: how many garments this one is worn over.
    Returns the outer side as one open sheet and the closed mesh with thickness."""
    empty = [yaw for yaw in cameras if not np.any(pictures[yaw]["seen"])]
    if len(empty) == len(cameras):
        raise ValueError("No view shows the garment. Supply at least one visible garment mask.")
    for yaw in empty:
        warnings.warn(f"Skipping the view at {yaw} degrees because it has no visible garment.", stacklevel=2)
    cameras = {yaw: cam for yaw, cam in cameras.items() if yaw not in empty}
    pictures = {yaw: pictures[yaw] for yaw in cameras}
    unit = figure_size(*dummy, apart) / NORMAL
    points, quads = dummy[0] / unit, dummy[1]
    cameras = {yaw: cam.resized(unit) for yaw, cam in cameras.items()}
    pictures = {yaw: {**p, "depth": p["depth"] / unit} if "depth" in p else p for yaw, p in pictures.items()}
    waist, arms = waist / unit, [tuple(np.asarray(j, float) / unit for j in joints) for joints in arms]
    legs = [tuple(np.asarray(j, float) / unit for j in joints) for joints in legs]
    beyond = start = along = apart_at = None
    if tucked is not None:
        start, along = np.asarray(tucked[0], float) / unit, np.asarray(tucked[1], float) / np.linalg.norm(tucked[1])

        def beyond(at):
            down = (at - start) @ along
            return down - tucked[2] / unit, down > 0
    room = Room(points, quads)
    room.field = room.field - under * (GAP + thick)
    unknown = {yaw: p["unknown"] for yaw, p in pictures.items() if "unknown" in p}
    quiet = {yaw: silent(pictures[yaw]["seen"], hides) for yaw, hides in unknown.items()}
    trust = {yaw: p.get("trust", 1.) for yaw, p in pictures.items()}
    sure = {yaw: np.where(quiet[yaw], 0, trust[yaw]) if yaw in quiet else trust[yaw] for yaw in trust}
    behind = {yaw: nearest(cam, points, quads) for yaw, cam in cameras.items()}
    low = min(cam.level(np.flatnonzero(pictures[y]["seen"].any(1)).max()) for y, cam in cameras.items())
    low = waist if beyond is not None else low - .03
    p, q, trunk, sleeve = pattern(points, quads, waist, low, arms, legs=legs, drawn=(cameras[0], pictures[0]["seen"]) if 0 in cameras else None)
    cloth = Cloth(p, q, sleeve)
    cloth.p = room.clear(cloth.p + .004 * normals(cloth.p, cloth.q), .010)
    cloth.drape(room, .010, trunk)
    fields, partly = {}, [yaw for yaw in cameras if "alone" not in pictures[yaw]]
    for yaw, cam in cameras.items():
        if "alone" not in pictures[yaw]:        # only seen on the dummy: go on behind a hand that hangs before it
            hidden = covered(cam, cloth.p, cloth.q, behind[yaw])
            pictures = {**pictures, yaw: {**pictures[yaw], "alone": pictures[yaw]["seen"] | hidden & enclosed(pictures[yaw]["seen"])}}
        f = nd.gaussian_filter(outline_distance(pictures[yaw]["alone"], cam.scale), 1.5)
        dy, dx = np.gradient(f)
        size = np.maximum(np.hypot(dx, dy), 1e-9)
        fields[yaw] = f, dx / size, -dy / size
    cloth.crop(cameras, fields, behind, quiet=quiet, beyond=beyond)
    below = min((np.asarray(a[0])[1] for a in arms), default=None)       # from the shoulders down the trunk hangs free
    ends, lengths, on_arm = {}, {}, hanging_sleeves(arms)
    high = max(cam.level(np.flatnonzero(pictures[y]["seen"].any(1)).min()) for y, cam in cameras.items())

    def over_belly():       # the front hangs straight from the belly to the thighs
        y = cloth.p[:, 1] - apart_at
        cloth.span(high, room, free=y > -.15, share=np.clip((y - .01) / .05, 0, 1))

    if legs:
        apart_at = crotch(points, quads, legs)
        over_belly()

    def stay(at, out):
        firm = on_arm(at, out)
        return firm if beyond is None else np.maximum(firm, 10 * (cloth.sleeve < .5) * np.clip((at - start) @ along / .03, 0, 1))
    for rounds in (5, 4):
        cloth.pull(cameras, fields, room, rounds, stiff=480. if ends and fine else 30., stay=stay, trust=sure)
        if not ends:
            for yaw, cam in cameras.items():
                front, depth = nearest(cam, cloth.p, cloth.q), pictures[yaw].get("depth")
                # A hand in front hides cloth but does not end it.
                cover = pictures[yaw]["seen"] | (pictures[yaw]["alone"] & (behind[yaw] > front + .01))
                if depth is None and not legs:
                    cover = cover & ~opened(pictures[yaw]["seen"], behind[yaw] > -100, cam.scale)
                elif depth is not None:     # through an open front the far side shows: that is no cloth here
                    back = nearest(cam, cloth.p, cloth.q, far=True)
                    cover = cover & ~((depth < (front + back) / 2) & (front > behind[yaw]) & (front - back > .08))
                ends[yaw] = outline_distance(cover, cam.scale)
                if legs:
                    lengths[yaw] = outline_distance(widened(cover, cam.scale), cam.scale), (outline_distance(widened(pictures[yaw]["alone"], cam.scale), cam.scale),)
            if below is not None:
                cloth.span(below, room, free=None if beyond is None else (cloth.p - start) @ along < 0)
                cloth.pull(cameras, fields, room, 4, stay=stay, trust=sure)
            if legs:
                over_belly()
                cloth.pull(cameras, fields, room, 4, stay=stay, trust=sure)
                cloth.join(room, apart_at)
            if fine:            # a front that stands open a hand's breadth needs small faces before it is cut
                cloth.__init__(*halve(cloth.p, cloth.q, cloth.sleeve))
        cut, wide = ({y: x[k] for y, x in lengths.items()} for k in (0, 1)) if legs else (ends, fields)
        cloth.trim(lambda: cloth.belongs(cameras, cut, wide, behind, partly, quiet, beyond))
    if fine:
        if all("depth" in p for p in pictures.values()):
            depths = {y: np.where(np.isfinite(p["depth"]), p["depth"], -1e3) for y, p in pictures.items()}
            cloth.fold(cameras, depths, ends, room)
            # A depth picture may be bent as a whole; the outline is sure. Move the cloth back to it, folds and all.
            cloth.pull(cameras, fields, room, 4, stiff=480., stay=stay, trust=sure)
    cloth.calm(room)
    if legs:
        cloth.join(room, apart_at)
        cloth.pull(cameras, fields, room, 4, stiff=2000., stay=stay, trust=sure)
        cloth.legs_apart(legs, apart_at)
    cloth.hem(room, **({"corner": 180, "wave": .25} if legs else {}))
    cloth.take_edges(cameras, ends, behind, room, trust=trust, unknown=unknown, corners=not legs)
    if not legs:
        cloth.hem(room)
    if any("depth" not in p for p in pictures.values()):       # outlines show no folds: leave no ripples that look like some
        inner = np.ones(len(cloth.p))
        inner[np.concatenate(rims(cloth.q))] = 0
        cloth.rest_on(room, GAP + thick, inner)
        if below is not None:
            cloth.taut(room, GAP + thick, below, waist)
        if legs:            # and over the seat
            cloth.taut(room, GAP + thick, high + .05, apart_at - .05, sides=(-1,))
        cloth.drape(room, GAP + thick, inner, 8)
    cloth.p = room.clear(cloth.p, GAP + thick)
    if legs:                # last: between the thighs there may be less room than the cloth wants
        cloth.crease(legs, apart_at, .9 * thick)        # so that both keep their thickness
        cloth.__init__(*split_long(cloth.p, cloth.q, cloth.sleeve))
        cloth.legs_apart(legs, apart_at, .9 * thick, ease=.004)
    outer, faces = thicken(cloth.p, cloth.q, thick)
    return cloth.p * unit, cloth.q, (outer * unit, faces)

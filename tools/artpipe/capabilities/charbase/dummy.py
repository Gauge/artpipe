"""Two grey bodies from the base, point for point the same mesh: the plain body and the smooth shop dummy.

The plain body keeps face, ears, hands and feet and loses every intimate detail. The dummy also loses face, ears
and toes. Each such spot is replaced by the smoothest surface that continues its surroundings. The
faces of the base stay as they are, so the result is closed because the base is, and keeps its weights.
"""
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull, cKDTree

from . import base as basemesh
from . import raster

PLAIN = ("chest", "navel", "crotch")
DUMMY = (*PLAIN, "face", "ears", "toes")
# Spots on the unshaped base in metres: (x, y, z, radius). x is mirrored.
SPOTS = {"chest": [(.1, 1.2, .15, .07)],
         "navel": [(0, 1.02, .135, .05)],
         "crotch": [(0, .785, .02, .075), (0, .83, .08, .06), (0, .86, -.1, .06), (0, .91, -.1, .05), (0, .81, -.07, .06)],
         "face": [(.03, 1.549, .12, .04), (0, 1.52, .14, .055), (0, 1.48, .14, .045)],
         "ears": [(.077, 1.535, .02, .055)]}


def edges(quads):
    e = np.sort(np.concatenate([quads[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
    return np.unique(e, axis=0)


def laplacian(n, e):
    """Mean of the neighbours minus the vertex itself."""
    a = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    degree = np.asarray(a.sum(1)).ravel()
    return sparse.diags(1 / np.maximum(degree, 1)) @ a - sparse.eye(n), a


def cotangents(v, tris):
    """Stiffness matrix of the surface and the area that belongs to each vertex."""
    n, rows, cols, vals = len(v), [], [], []
    area = np.linalg.norm(np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]]), axis=1) / 2
    for k in range(3):
        i, j, o = tris[:, k], tris[:, (k + 1) % 3], tris[:, (k + 2) % 3]
        cot = ((v[i] - v[o]) * (v[j] - v[o])).sum(1) / np.maximum(2 * area, 1e-14)
        cot = np.clip(cot, .02, 50) / 2
        rows += [i, j, i, j]
        cols += [j, i, i, j]
        vals += [cot, cot, -cot, -cot]
    share = np.bincount(tris.ravel(), np.repeat(area / 3, 3), n)
    return (sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n, n)).tocsr(),
            np.maximum(share, 1e-12))


def rest(base):
    """The unshaped base in metres on the ground."""
    v, _ = base.shaped({}, {})
    return basemesh.to_metres(v, v[base.cubes["joint-ground"]].mean(0)[1])


class Smoother:
    """Fills the detail spots of any shape of one base."""

    def __init__(self, base, parts=DUMMY):
        self.quads = base.faces["body"][:, :, 0]
        self.ids = np.unique(self.quads)
        local = np.full(len(base.rest), -1)
        local[self.ids] = np.arange(len(self.ids))
        self.local = local[self.quads]
        self.edges = edges(self.local)
        v = rest(base)[self.ids]
        n = len(v)
        lap, near = laplacian(n, self.edges)
        self.lap = lap.tocsr()
        spot = np.zeros(n, bool)
        for part in parts:
            for x, y, z, r in SPOTS.get(part, ()):
                for side in {x, -x}:
                    spot |= np.linalg.norm(v - (side, y, z), axis=1) < r
        # Whatever a spot cuts off from the rest of the surface belongs to it: mouth, nose and eye hollows.
        keep = np.flatnonzero(~spot)
        _, label = connected_components(near[keep][:, keep], False)
        spot[keep[label != np.bincount(label).argmax()]] = True
        self.spot, self.keep = np.flatnonzero(spot), np.flatnonzero(~spot)
        # Least bending: the bi-Laplacian vanishes inside, the rim keeps place and slope. The spots are first
        # spanned like a soap film, whose real angles and areas then weigh the bending: a mouth hollow has
        # hundreds of tiny faces, which would otherwise pull the surface into a spike.
        film = v.copy()
        inner = lap.tocsr()[self.spot]
        film[self.spot] = splu(inner[:, self.spot].tocsc()).solve(-(inner[:, self.keep] @ v[self.keep]))
        stiff, area = cotangents(film, raster.triangles(local[self.quads]))
        bend = (stiff @ sparse.diags(1 / area) @ stiff).tocsr()[self.spot]
        self.solve = splu(bend[:, self.spot].tocsc())
        self.rim = bend[:, self.keep]
        x, y, z, r = SPOTS["chest"][0]
        self.chest = []
        for side in (1, -1):
            far = np.linalg.norm(film - (side * x, y, z - .02), axis=1) / r
            self.chest.append(np.where(spot, np.clip(1 - far ** 2, 0, 1) ** 2, 0))
        self.toes = [self.end(v, near, side) for side in (1, -1)] if "toes" in parts else []

    def end(self, v, near, side):
        """Toe vertices, their rim, and where each sits on a half dome over the rim: angle and share of it."""
        toes = (v[:, 1] < .08) & (v[:, 2] > .085) & (v[:, 0] * side > 0)
        rim = np.flatnonzero(~toes & (np.asarray(near[:, np.flatnonzero(toes)].sum(1)).ravel() > 0))
        toes = np.flatnonzero(toes)
        d = v[rim] - v[rim].mean(0)
        angle = np.arctan2(d[:, 1], d[:, 0])
        rim, angle = rim[np.argsort(angle)], np.linspace(-np.pi, np.pi, len(rim), endpoint=False)
        # A disc spanned over the round rim never folds; ranks spread its crowded middle evenly.
        lap = laplacian(len(v), self.edges)[0].tocsr()[toes]
        disc = splu(lap[:, toes].tocsc()).solve(-(lap[:, rim] @ np.stack([np.cos(angle), np.sin(angle)], 1)))
        rank = np.linalg.norm(disc, axis=1).argsort().argsort()
        return toes, rim, np.arctan2(disc[:, 1], disc[:, 0]), np.sqrt((rank + 1) / (len(toes) + 1)), angle

    def __call__(self, verts):
        """Positions of every base vertex with the spots filled. Works in any pose of the head and trunk."""
        out = verts.copy()
        v = verts[self.ids]
        full = v[self.spot]
        v[self.spot] = self.solve.solve(-(self.rim @ v[self.keep]))
        for bump in self.chest:
            # One plain rounded form with the volume that was there.
            share = bump[self.spot]
            v[self.spot] += share[:, None] * (share @ (full - v[self.spot]) / (share @ share))
        for toes, rim, angle, share, around in self.toes:
            v[toes] = dome(v[toes], v[rim], angle, share, around)
            for _ in range(12):
                v[toes] += .5 * (self.lap[toes] @ v)
        out[self.ids] = v
        return out


def level(points, tris, trunk, seat, height):
    """Even out the trunk: ledges, folds and the seat go, everything wider stays. trunk and seat: 0 to 1 per point.

    Waves shorter than about 8 % of the height vanish on the trunk, on the seat those up to 18 %. The rest is held."""
    stiff, area = cotangents(points, tris)
    bend = stiff @ sparse.diags(1 / area) @ stiff
    reach = height * (.0125 * np.clip(trunk, 0, 1) + .017 * np.clip(seat, 0, 1))
    hold = sparse.diags(area / np.maximum(reach, height * 2e-4) ** 4)
    return splu((bend + hold).tocsc()).solve(hold @ points)


def cuts(points, tris):
    """Pairs of triangles that cut each other. Neighbours that share a point do not count."""
    corners = points[tris]
    centre = corners.mean(1)
    reach = np.linalg.norm(corners - centre[:, None], axis=2).max(1)
    pairs = []
    # By size, so that a few large faces do not make every small one look far.
    order = np.argsort(reach)
    for block in np.array_split(order, max(1, len(order) // 2000)):
        near = cKDTree(centre[block]).query_ball_tree(cKDTree(centre), 2 * reach[block].max())
        a = np.repeat(block, [len(k) for k in near])
        b = np.fromiter((k for row in near for k in row), int, len(a))
        # Each pair is kept with its smaller face first, whose block still reaches far enough for the larger one.
        gap = np.linalg.norm(centre[a] - centre[b], axis=1)
        pairs.append(np.stack([a, b], 1)[(a != b) & (gap < reach[a] + reach[b])])
    pairs = np.unique(np.sort(np.concatenate(pairs), axis=1), axis=0)
    a, b = tris[pairs[:, 0]], tris[pairs[:, 1]]
    pairs = pairs[~(a[:, :, None] == b[:, None]).any((1, 2))]
    hit = np.zeros(len(pairs), bool)
    for one, two in ((0, 1), (1, 0)):
        face = corners[pairs[:, two]]
        for k in range(3):
            start, end = (corners[pairs[:, one], (k + s) % 3] for s in (0, 1))
            hit |= pierced(start, end, face)
    return pairs[hit]


def pierced(start, end, face):
    """Whether each segment goes through its own triangle."""
    u, v, way, t = face[:, 1] - face[:, 0], face[:, 2] - face[:, 0], end - start, start - face[:, 0]
    p = np.cross(way, v)
    det = (u * p).sum(1)
    det = np.where(np.abs(det) < 1e-18, np.inf, det)
    q = np.cross(t, u)
    x, y, z = (t * p).sum(1) / det, (way * q).sum(1) / det, (v * q).sum(1) / det
    return np.isfinite(det) & (x >= 0) & (y >= 0) & (x + y <= 1) & (z >= 0) & (z <= 1)


def part_cuts(points, tris, near, rounds=60):
    """Smooth the few spots where the surface cuts itself, toe against toe or a skin fold, until none is left.

    Returns the points and the number of cutting pairs before and after."""
    points, first, last = points.copy(), None, 0
    ring = near + sparse.eye(len(points))
    mean = sparse.diags(1 / np.maximum(np.asarray(near.sum(1)).ravel(), 1)) @ near
    for turn in range(rounds + 1):
        found = cuts(points, tris)
        last = len(found)
        first = last if first is None else first
        if not last or turn == rounds:
            break
        share = np.zeros(len(points))
        share[tris[found].ravel()] = 1
        for _ in range(2 + turn // 15):
            share = np.maximum(share, .6 * (ring @ share > 0))
        for _ in range(3):
            points += (.5 * share)[:, None] * (mean @ points - points)
    return points, first, last


def plain(points, quads, weights, names, heads, height):
    """The fixed last step for every figure: no ledges on the trunk, a plain seat, no spot that cuts itself.

    weights are the wide ones of build.soft, heads the joint places of the posed body. Returns points and cuts left."""
    def share(*start):
        return sum(weights[:, j] for j, n in enumerate(names) if n.startswith(start))
    def joint(name):
        return np.mean([heads[list(names).index(f"{name}_{s}")] for s in "lr"], 0)
    hip, knee = joint("thigh"), joint("calf")
    down = np.clip((hip[1] - points[:, 1]) / (hip[1] - knee[1]), 0, 1)
    trunk = np.clip(share("pelvis", "spine", "clavicle") + share("thigh") * np.clip(1.6 - 3 * down, 0, 1), 0, 1)
    back = np.clip((hip[2] + .01 * height - points[:, 2]) / (.03 * height), 0, 1)
    seat = trunk * back * np.sqrt(np.clip(1 - np.abs(points[:, 1] - hip[1] + .03 * height) / (.13 * height), 0, 1))
    tris = raster.triangles(quads)
    # Programs split a four-sided face along either diagonal: no cut may show in any of the two.
    both = np.concatenate([tris, raster.triangles(np.roll(quads, 1, axis=1))])
    out, _, left = part_cuts(level(points, tris, trunk, seat, height), both, laplacian(len(points), edges(quads))[1])
    return out, left


def dome(points, rim, angle, share, around):
    """One rounded end over the hull of the points: five toes become the tip of a plain foot."""
    hull = ConvexHull(np.concatenate([points, rim])).equations
    centre = rim.mean(0)
    ahead = points.mean(0) - centre
    ahead /= np.linalg.norm(ahead)
    turn = np.stack([np.interp(angle, around, (rim - centre)[:, k], period=2 * np.pi) for k in range(3)], 1)
    turn /= np.linalg.norm(turn, axis=1, keepdims=True)
    way = np.cos(share * np.pi / 2)[:, None] * ahead + np.sin(share * np.pi / 2)[:, None] * turn
    run = way @ hull[:, :3].T
    reach = np.where(run > 1e-9, -(hull[:, :3] @ centre + hull[:, 3]) / np.maximum(run, 1e-9), np.inf).min(1)
    return centre + way * reach[:, None]


@lru_cache(maxsize=4)
def smoother(base, parts=DUMMY):
    return Smoother(base, parts)

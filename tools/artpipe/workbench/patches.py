"""Continue a material over a surface: pieces of the seen surface are laid beside each other where nothing was seen.

It works on points with a normal (texels), not in the flat texture, so no cut of the unwrap shows. Values are the fine
detail of the logarithm of the colour. The calm tone is carried separately by `tone`."""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import maximum_flow
from scipy.spatial import cKDTree

WORKERS = 3


def nodes(points, normals, step):
    """A coarse copy of a surface: (index of the node for each point, how many nodes)."""
    side = np.abs(normals).argmax(1) * 2 + (np.take_along_axis(normals, np.abs(normals).argmax(1)[:, None], 1)[:, 0] > 0)
    key = np.column_stack((np.floor(points / step).astype(np.int64), side))
    _, index = np.unique(key, axis=0, return_inverse=True)
    index = index.reshape(-1)
    return index, index.max() + 1


def mean_at(index, count, values, weights=None):
    weights = np.ones(len(index)) if weights is None else weights
    total = np.bincount(index, weights, count)
    out = np.stack([np.bincount(index, weights * v, count) for v in np.atleast_2d(values.T)], -1) / np.maximum(total, 1e-12)[:, None]
    return out, total


def tone(place, values, trust, wanted, width, near=160):
    """Calm values at `wanted` places from trusted ones: a mean over `width` where something is near, over more where all is far."""
    known = np.flatnonzero(trust > .02)
    if not len(known):
        raise ValueError("nothing seen to take a tone from")
    distance, i = cKDTree(place[known]).query(wanted, k=min(near, len(known)), workers=WORKERS)
    distance, i = distance.reshape(len(wanted), -1), known[i.reshape(len(wanted), -1)]
    reach = np.maximum(width, .6 * distance[:, :1])
    w = np.exp(-.5 * (distance ** 2 - distance[:, :1] ** 2) / reach ** 2) * trust[i]
    return (values[i] * w[..., None]).sum(1) / np.maximum(w.sum(1), 1e-12)[:, None]


def frames(normals, grain, second):
    """Two directions in the surface at each point, the first along the grain."""
    first = grain - normals * (normals @ grain)[:, None]
    weak = np.linalg.norm(first, axis=1) < .35
    first[weak] = second - normals[weak] * (normals[weak] @ second)[:, None]
    first /= np.maximum(np.linalg.norm(first, axis=1), 1e-9)[:, None]
    return first, np.cross(normals, first)


class Blur:
    """Averages over a surface itself, never through a thin wall: values of points go to nodes `step` apart and from each to its neighbours."""

    def __init__(self, points, normals, step):
        self.step = step
        self.index, self.count = nodes(points, normals, step)
        where, self.held = mean_at(self.index, self.count, points)
        facing = mean_at(self.index, self.count, normals)[0]
        d, i = cKDTree(where).query(where, k=min(10, self.count), workers=WORKERS)
        d, i = d.reshape(self.count, -1), i.reshape(self.count, -1)
        w = np.exp(-.5 * (d / (.8 * step)) ** 2) * np.clip(np.einsum("nkd,nd->nk", facing[i], facing), 0, 1)
        w[:, 0] += 1e-9
        rows = np.repeat(np.arange(self.count), i.shape[1])
        once = sparse.csr_matrix((w.reshape(-1), (rows, i.reshape(-1))), shape=(self.count,) * 2)
        once = once + once.T                            # both ways alike, so no place gathers what others lose
        self.once = (sparse.diags(1 / np.asarray(once.sum(1)).reshape(-1)) @ once).astype(np.float32).tocsr()
        self.pace = float(np.sqrt((w * d ** 2).sum() / w.sum() / 2))

    def __call__(self, values, width):
        for _ in range(max(1, round((width / self.pace) ** 2))):
            values = self.once @ values
        return values

    def known(self, values, weights, width):
        """The mean of what is known about each node, and how much of it there is."""
        held = np.bincount(self.index, weights, self.count) / self.held
        total = np.stack([np.bincount(self.index, weights * v, self.count) for v in values.T], -1) / self.held[:, None]
        both = self(np.column_stack((total, held)).astype(np.float32), width)
        return both[:, :-1] / np.maximum(both[:, -1:], 1e-6), both[:, -1]


def apart(p, low, high, rng, calm=0.):
    """What is broader than `low` of a seen detail, for the whole surface: (at each point, as it goes on where nothing is seen).
    There it is as strong as where it is seen, size by size, and has no edges. `calm` is the share that belongs to the light."""
    blur = Blur(p["points"], p["normals"], max(low / 2.5, 1e-3))
    good, widths = p["known"].astype(float), low * (high / low) ** np.array([0, .5, 1.])
    levels = [blur.known(p["detail"], good, w) for w in widths]
    broad, held = levels[0]
    alike, on = np.zeros((blur.count, 3), np.float32), np.zeros(blur.count)
    use = (held > .6) & (np.bincount(blur.index, p["source"], blur.count) > .5 * blur.held)
    for k, w in enumerate(widths):
        band = levels[k][0] - (levels[k + 1][0] if k + 1 < len(widths) else 0)
        if use.sum() < 40:
            continue
        seen = band[use]
        middle, spread = np.median(seen, 0), np.percentile(np.abs(seen - np.median(seen, 0)), 90, axis=0)
        seen = np.clip(seen - middle, -spread, spread)          # a few loud marks do not speak for the rest
        noise = blur(rng.normal(size=(blur.count, 3)).astype(np.float32), w)
        noise = (noise - noise.mean(0)) / np.maximum(noise.std(0), 1e-9)
        alike += noise @ np.linalg.cholesky(np.cov(seen.T) + 1e-9 * np.eye(3)).T * (1 - calm)
    far, near = blur.known(p["detail"], good, high), np.zeros(blur.count)
    near = np.clip(far[1] * 2, 0, 1)                            # the seen tone fades out, the made one takes over
    alike = np.where(near[:, None] > .02, far[0], 0) * near[:, None] + alike * np.sqrt(1 - near ** 2)[:, None]
    d, i = cKDTree(mean_at(blur.index, blur.count, p["points"])[0]).query(p["points"], k=min(6, blur.count), workers=WORKERS)
    d, i = d.reshape(len(d), -1), i.reshape(len(i), -1)
    w = np.exp(-.5 * (d / (.6 * blur.step)) ** 2) + 1e-9
    w /= w.sum(1)[:, None]
    return tuple((v[i] * w[..., None]).sum(1) for v in (np.where(held[:, None] > .02, broad, 0), alike))


class Cloud:
    """The points of one part with quick access to the surroundings of a place, seen straight from above it."""

    def __init__(self, points, normals, grain, second, half, count):
        self.points, self.normals, self.tree = points, normals, cKDTree(points)
        self.first, self.other = frames(normals, grain, second)
        self.half, self.count = half, count             # half a piece in mm, cells across

    def around(self, i):
        """(points, their cell, their place in cells) of the square about point i."""
        ids = np.fromiter(self.tree.query_ball_point(self.points[i], self.half * 1.45), int)
        ids = ids[self.normals[ids] @ self.normals[i] > .45]
        gap = self.points[ids] - self.points[i]
        s, t = gap @ self.first[i], gap @ self.other[i]
        keep = (np.maximum(np.abs(s), np.abs(t)) < self.half) & (np.hypot(s, t) < 1.18 * self.half) & (np.abs(gap @ self.normals[i]) < .8 * self.half)
        ids, s, t = ids[keep], s[keep], t[keep]
        k = self.count / (2 * self.half)
        x, y = (s + self.half) * k, (t + self.half) * k
        cell = np.minimum(y.astype(int), self.count - 1) * self.count + np.minimum(x.astype(int), self.count - 1)
        return ids, cell, x, y

    def square(self, cell, values, use):
        """Mean value of each cell and whether it holds any used point."""
        n = self.count ** 2
        held = np.bincount(cell[use], minlength=n)
        out = np.stack([np.bincount(cell[use], values[use, c], n) for c in range(values.shape[1])], -1) / np.maximum(held, 1)[:, None]
        return out.astype(np.float32), held > 0


class Border:
    """The least visible line between two pieces, as the smallest cut through their difference."""

    def __init__(self, count):
        n = np.arange(count * count).reshape(count, count)
        self.a = np.concatenate([n[:, :-1].reshape(-1), n[:-1].reshape(-1)])
        self.b = np.concatenate([n[:, 1:].reshape(-1), n[1:].reshape(-1)])
        self.count = count

    def __call__(self, difference, old, new):
        """Cells that take the new piece. `old` cells keep, `new` cells change, the rest is free."""
        n = self.count ** 2
        cost = np.minimum(1 + 300 * (difference[self.a] + difference[self.b]), 1e6).astype(np.int32)
        hard = np.int32(10 ** 8)
        o, w = np.flatnonzero(old), np.flatnonzero(new)
        rows = np.concatenate([self.a, self.b, np.full(len(o), n), w])
        cols = np.concatenate([self.b, self.a, o, np.full(len(w), n + 1)])
        graph = sparse.csr_matrix((np.concatenate([cost, cost, np.full(len(o) + len(w), hard)]), (rows, cols)), shape=(n + 2, n + 2), dtype=np.int32)
        left = graph - maximum_flow(graph, n, n + 1).flow
        left.data = (left.data > 0).astype(np.int8)
        left.eliminate_zeros()
        reach = sparse.csgraph.breadth_first_order(left, n, return_predecessors=False)
        keep = np.zeros(n + 2, bool)
        keep[reach] = True
        return ~keep[:n]


def spread_out(points, step, rng):
    """Some of the points, about `step` apart."""
    order = rng.permutation(len(points))
    tree, free, out = cKDTree(points), np.ones(len(points), bool), []
    for i in order:
        if free[i]:
            out.append(i)
            free[tree.query_ball_point(points[i], step)] = False
    return np.array(out, int)


def taken_from(parts, clouds, count, cell, most, rng):
    """Squares of the seen surface that may be repeated: (values, part and place, place on the part)."""
    stock, home, where = [], [], []
    tries = [(k, i) for k, p in enumerate(parts) for i in rng.permutation(np.flatnonzero(p["source"]))[:most * 3 // len(parts)]]
    for k, i in (tries[j] for j in rng.permutation(len(tries))):
        cloud, p = clouds[k], parts[k]
        ids, at, _, _ = cloud.around(i)
        if len(ids) < .75 * count * count * min(1, (cloud.half * 2 / count / cell) ** 2):
            continue
        good = p["source"][ids]
        if good.mean() < .97:
            continue
        values, held = cloud.square(at, p["detail"][ids], good)
        if held.mean() < .75:
            continue
        values = values.reshape(count, count, -1)
        near = ndimage.distance_transform_edt(~held.reshape(count, count), return_distances=False, return_indices=True)
        stock.append(values[near[0], near[1]])
        home.append((k, *p["points"][i]))
        where.append(p["place"][i])
        if len(stock) >= most:
            break
    return stock, home, where


def continue_detail(parts, piece, cell, *, seed=17, most=900, place_cost=.35, calm=0., tired=.3, say=None):
    """Fill the detail of alike parts. Each of `parts` is a dict with points, normals, grain, second, detail (n, 3), known, source
    (known and allowed to be repeated) and place (n, k): where on its part a point lies, 1 being far away.
    Returns the filled details and what was used. `piece` is the side of a piece in mm, `cell` the size of a texel."""
    rng, wanted = np.random.default_rng(seed), piece
    while True:
        count = int(np.clip(round(piece / cell), 12, 64))
        clouds = [Cloud(p["points"], p["normals"], p["grain"], p["second"], piece / 2, count) for p in parts]
        stock, home, where = taken_from(parts, clouds, count, cell, most, rng)
        if len(stock) >= 150 or piece * .75 < 14 * cell:
            break
        piece *= .75
    # Small pieces cannot carry a change of tone wider than themselves: each would follow its neighbour, and where two rows meet
    # their tones have drifted apart. They carry the fine part alone, and the broad one goes on by itself.
    small, bend, split = stock and piece < .8 * wanted, 1., []
    if small:
        bend = .8                       # with a little less than the whole step no row of pieces can wander off
        split = [apart(p, .3 * piece, .3 * wanted, rng, calm) for p in parts]
        parts = [{**p, "detail": p["detail"] - seen} for p, (seen, _) in zip(parts, split)]
        stock, home, where = taken_from(parts, clouds, count, cell, most, rng)
    if not stock:
        return [np.where(p["known"][:, None], p["detail"], 0) for p in parts], {"pieces": 0, "piece_mm": 0., "sources": 0}
    stock, home, where = np.array(stock), np.array(home), np.array(where)
    stock = np.concatenate([stock, stock[:, ::-1, ::-1]])                 # turned by half a turn; never mirrored
    home, where = np.tile(home, (2, 1)), np.tile(where, (2, 1))
    lines, square, energy = stock.reshape(len(stock), -1, stock.shape[-1]), (stock ** 2).sum(-1).reshape(len(stock), -1), float((stock ** 2).sum(-1).mean())
    border, used, results, worn = Border(count), [], [], np.zeros(len(stock))
    for k, (cloud, p) in enumerate(zip(clouds, parts)):
        detail, full = np.where(p["known"][:, None], p["detail"], 0).astype(np.float32), p["known"].copy()
        open_ = np.flatnonzero(~full)
        if not len(open_):
            results.append(detail)
            continue
        spots = open_[spread_out(p["points"][open_], .55 * piece, rng)]
        if full.any():
            spots = spots[np.argsort(cKDTree(p["points"][full]).query(p["points"][spots], workers=WORKERS)[0], kind="stable")]
        for turn in range(3):
            for i in spots:
                ids, at, x, y = cloud.around(i)
                have = full[ids]
                if have.all():
                    continue
                now, old = cloud.square(at, detail[ids], have)
                m, both = old.astype(np.float32), old.any()
                cost = ((square @ m) - 2 * np.einsum("kcd,cd->k", lines, now * m[:, None], optimize=True) + (now ** 2 * m[:, None]).sum()) / max(m.sum(), 1)
                cost += place_cost * energy * np.linalg.norm(where - p["place"][i], axis=1)
                for kk, target, source in used[-400:]:
                    if kk != k or np.linalg.norm(target - p["points"][i]) < 5 * piece:
                        same = home[:, 0] == source[0]
                        cost += 1.2 * energy * np.exp(-((home[:, 1:] - source[1:]) ** 2).sum(1) / (.55 * piece) ** 2) * same
                cost += tired * energy * np.minimum(worn, 4)               # however far away: what was taken often is seen to come again
                pick = int(rng.choice(np.argsort(cost)[:3], p=(.6, .25, .15))) if len(cost) > 3 else int(cost.argmin())
                used.append((k, p["points"][i], home[pick]))
                worn += np.exp(-((home[:, 1:] - home[pick, 1:]) ** 2).sum(1) / (.55 * piece) ** 2) * (home[:, 0] == home[pick, 0])
                patch = stock[pick]
                if both:                    # its calm part bends towards the neighbours, its fine lines stay
                    gap = ((now - patch.reshape(count ** 2, -1)) * old[:, None]).reshape(count, count, -1)
                    beside = ndimage.gaussian_filter(old.reshape(count, count).astype(np.float32), count / 9)[..., None]
                    patch = patch + bend * np.clip(ndimage.gaussian_filter(gap, (count / 9, count / 9, 0)) / (beside + .06), -.4, .4)
                fixed, fresh = np.zeros(count ** 2, bool), ~old
                fixed[at[p["known"][ids]]] = True
                new = fresh.copy()
                free = old & ~fixed
                if free.any():
                    rim = np.zeros((count, count), bool)
                    rim[[0, -1]] = rim[:, [0, -1]] = True
                    gap = ((patch.reshape(count ** 2, -1) - now) ** 2).sum(-1).reshape(count, count) / max(energy, 1e-9)
                    beside = ndimage.distance_transform_edt(fresh.reshape(count, count), return_distances=False, return_indices=True)
                    gap = gap[beside[0], beside[1]].reshape(-1)         # so the cut does not favour the edge of an older piece
                    new = border(gap, fixed | (rim.reshape(-1) & old), fresh & ~(rim.reshape(-1) & old))
                soft = ndimage.gaussian_filter((new & ~fixed).reshape(count, count).astype(np.float32), 1.2)
                share = ndimage.map_coordinates(soft, (y - .5, x - .5), order=1, mode="nearest")
                share = np.where(have, np.where(p["known"][ids], 0, share), 1.)[:, None]
                put = np.stack([ndimage.map_coordinates(patch[..., c], (y - .5, x - .5), order=1, mode="nearest") for c in range(detail.shape[1])], -1)
                detail[ids] = detail[ids] * (1 - share) + put * share
                full[ids] = True
            open_ = np.flatnonzero(~full)
            if not len(open_):
                break
            spots = open_[spread_out(p["points"][open_], .3 * piece, rng)]
        results.append(detail)
    if split:
        results = [v + np.where(p["known"][:, None], seen, alike) for v, p, (seen, alike) in zip(results, parts, split)]
    return results, {"pieces": len(used), "piece_mm": round(piece, 1), "sources": len(stock) // 2}

"""Continue a picture into a gap: the broad tone flows in from the rim, the grain is copied from the same surface."""
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from workbench.triangle_tree import njit

HALF = 3                  # patch of 7 by 7 pixels
STRONG = .065             # mean change of colour (of 1) above which a surface counts as patterned
ODD, RARE = 6, .02        # a mark this many times as strong as the usual grain, on less than this share of the surface


@njit(cache=True)
def _off(a, good, ty, tx, sy, sx, limit):
    total = 0.
    for dy in range(-HALF, HALF + 1):
        for dx in range(-HALF, HALF + 1):
            y, x = ty + dy, tx + dx
            if y < 0 or x < 0 or y >= a.shape[0] or x >= a.shape[1] or not good[y, x]:
                continue
            for c in range(a.shape[2]):
                d = a[y, x, c] - a[sy + dy, sx + dx, c]
                total += d * d
        if total > limit:
            return total
    return total


@njit(cache=True)
def _match(a, inside, targets, donors, where, seed, rounds):
    """Best donor patch for every target pixel (random search and the neighbours' choices)."""
    np.random.seed(seed)
    good = np.ones(inside.shape, np.bool_)
    cost = np.empty(len(targets))
    slot = np.full(inside.shape, -1)
    for i in range(len(targets)):
        slot[targets[i, 0], targets[i, 1]] = i
        cost[i] = _off(a, good, targets[i, 0], targets[i, 1], where[i, 0], where[i, 1], np.inf)
    can = np.zeros(inside.shape, np.bool_)
    for i in range(len(donors)):
        can[donors[i, 0], donors[i, 1]] = True
    for turn in range(rounds):
        back = turn % 2 == 1
        for j in range(len(targets)):
            i = len(targets) - 1 - j if back else j
            y, x = targets[i]
            step = 1 if back else -1
            for dy, dx in ((step, 0), (0, step)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < a.shape[0] and 0 <= nx < a.shape[1] and slot[ny, nx] >= 0:
                    sy, sx = where[slot[ny, nx]][0] - dy, where[slot[ny, nx]][1] - dx
                    if 0 <= sy < a.shape[0] and 0 <= sx < a.shape[1] and can[sy, sx]:
                        value = _off(a, good, y, x, sy, sx, cost[i])
                        if value < cost[i]:
                            cost[i], where[i, 0], where[i, 1] = value, sy, sx
            for _ in range(4):
                k = np.random.randint(len(donors))
                value = _off(a, good, y, x, donors[k, 0], donors[k, 1], cost[i])
                if value < cost[i]:
                    cost[i], where[i, 0], where[i, 1] = value, donors[k, 0], donors[k, 1]
            reach = max(a.shape)
            while reach > 1:
                sy, sx = where[i, 0] + np.random.randint(-reach, reach + 1), where[i, 1] + np.random.randint(-reach, reach + 1)
                if 0 <= sy < a.shape[0] and 0 <= sx < a.shape[1] and can[sy, sx]:
                    value = _off(a, good, y, x, sy, sx, cost[i])
                    if value < cost[i]:
                        cost[i], where[i, 0], where[i, 1] = value, sy, sx
                reach //= 2
    return cost


@njit(cache=True)
def _vote(a, targets, where, cost, inside):
    total, weight = np.zeros(a.shape), np.zeros(inside.shape)
    spread = np.median(cost) + 1e-9
    for i in range(len(targets)):
        w = np.exp(-cost[i] / spread)
        for dy in range(-HALF, HALF + 1):
            for dx in range(-HALF, HALF + 1):
                y, x = targets[i, 0] + dy, targets[i, 1] + dx
                if 0 <= y < a.shape[0] and 0 <= x < a.shape[1] and inside[y, x]:
                    weight[y, x] += w
                    for c in range(a.shape[2]):
                        total[y, x, c] += w * a[where[i, 0] + dy, where[i, 1] + dx, c]
    out = a.copy()
    for y in range(a.shape[0]):
        for x in range(a.shape[1]):
            if weight[y, x] > 0:
                out[y, x] = total[y, x] / weight[y, x]
    return out


def flow_in(values, known, wanted, wrap=False):
    """`wanted` pixels as the calmest surface through the `known` ones beside them."""
    area = known | wanted
    number = np.full(area.shape, -1)
    number[wanted] = np.arange(wanted.sum())
    rows, columns, weight = [], [], []
    count = int(wanted.sum())
    diagonal, right = np.zeros(count), np.zeros((count, values.shape[2]))
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        n, k, v = (np.roll(x, (-dy, -dx), (0, 1)) for x in (number, known, values))
        edge = np.ones(area.shape, bool)
        if dy:
            edge[-1 if dy > 0 else 0] = False
        elif not wrap:
            edge[:, -1 if dx > 0 else 0] = False
        here = wanted & edge
        inner, outer = here & (n >= 0), here & k & (n < 0)
        rows.append(number[inner])
        columns.append(n[inner])
        np.add.at(diagonal, number[inner | outer], 1)
        np.add.at(right, number[outer], v[outer])
    everyone = np.arange(count)
    alone = diagonal == 0
    diagonal[alone] = 1
    mean = values[known].mean(0) if known.any() else np.full(values.shape[2], .5)
    right += 1e-6 * mean
    matrix = coo_matrix((np.r_[-np.ones(sum(map(len, rows))), diagonal + 1e-6],
                         (np.r_[np.concatenate(rows), everyone], np.r_[np.concatenate(columns), everyone])), shape=(count, count)).tocsc()
    out = values.copy()
    out[wanted] = np.column_stack([spsolve(matrix, right[:, c]) for c in range(values.shape[2])])
    return out


def meet(new, picture, known, wanted, *, contrast=False, wrap=False):
    """A foreign picture for the gap with its tone led to that of the surface beside the rim; with `contrast` also no
    rougher than that surface."""
    sigma = max(2., .04 * np.sqrt(wanted.sum()))
    mode = ("nearest", "wrap") if wrap else "nearest"

    def mean(value, where):
        under = np.maximum(gaussian_filter(where.astype(float), sigma, mode=mode), 1e-6)
        return np.stack([gaussian_filter(value[..., c] * where, sigma, mode=mode) / under for c in range(value.shape[2])], -1)

    outside, inside = mean(picture, known), mean(new, wanted)
    if contrast:
        rough = lambda value, tone, where: float(np.sqrt(((value - tone)[where] ** 2).mean()))
        near = known & (distance_transform_edt(~wanted) < 6 * sigma)
        share = rough(picture, outside, near) / max(rough(new, inside, wanted), 1e-6) if near.any() else 1
        new = inside + (new - inside) * min(1, 1.15 * share)
    edge = wanted & binary_dilation(known, iterations=2)
    off = flow_in(np.where(edge[..., None], outside - inside, 0), edge, wanted & ~edge, wrap) if edge.any() else 0 * new
    return np.where(wanted[..., None], np.clip(new + off, 0, 1), picture)


def _blocks(level_grain, goal, can, seen, rng, block):
    """Donor pixel for every wanted one, in connected pieces about `block` pixels wide that fit what lies beside them. They
    carry patterns wider than a patch, such as worn paint or rust, into the gap."""
    h, w = goal.shape
    now, done = level_grain.copy(), seen & ~goal
    where = np.full((h, w, 2), -1)
    places = np.argwhere(can)
    sums = np.pad(can.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    step = max(3, block * 2 // 3)
    used = np.zeros((h, w))
    rows = [(y, x) for y in range(-(block - step), h, step) for x in range(-(block - step), w, step)]
    rows.sort(key=lambda r: -done[max(r[0], 0):r[0] + block, max(r[1], 0):r[1] + block].sum())
    for y, x in rows:
        y0, x0, y1, x1 = max(y, 0), max(x, 0), min(y + block, h), min(x + block, w)
        need = goal[y0:y1, x0:x1] & (where[y0:y1, x0:x1, 0] < 0)
        if not need.any():
            continue
        high, wide = y1 - y0, x1 - x0
        top = places[(places[:, 0] + high <= h) & (places[:, 1] + wide <= w)]
        a, b = top.T
        full = (sums[a + high, b + wide] - sums[a, b + wide] - sums[a + high, b] + sums[a, b]) >= .9 * high * wide
        top = top[full]
        if not len(top):
            continue
        top = top[rng.choice(len(top), min(len(top), 160), replace=False)]
        beside = done[y0:y1, x0:x1]
        if beside.sum() > 4:
            here = now[y0:y1, x0:x1][beside]
            off = np.array([((now[i:i + high, j:j + wide][beside] - here) ** 2).sum() for i, j in top])
            top = top[np.argsort(off)[:max(1, len(top) // 8)]]
        worn = np.array([used[i:i + high, j:j + wide].mean() for i, j in top])        # a place copied again and again shows
        top = top[worn <= worn.min() + .1]
        i, j = top[rng.integers(len(top))]
        used[i:i + high, j:j + wide] += 1
        rows_in, columns_in = np.nonzero(need)
        where[y0 + rows_in, x0 + columns_in] = np.column_stack((i + rows_in, j + columns_in))
        now[y0 + rows_in, x0 + columns_in] = level_grain[i + rows_in, j + columns_in]
        done[y0:y1, x0:x1] |= need
    return where


def grow(picture, known, wanted, *, seed=0, wrap=False, band=None):
    """`picture` (rows, columns, channels; 0 to 1) with the `wanted` pixels filled from the `known` ones. A band beside the
    gap (pixels) often carries the dirt of the joint and gives neither tone nor grain."""
    picture = np.where(known[..., None], picture, 0).astype(float)
    deep = float(distance_transform_edt(wanted).max())
    band = max(2., .08 * deep) if band is None else band
    clean = known & (distance_transform_edt(~wanted) > band)
    if clean.sum() < 30:
        clean = known
    if not clean.any():
        raise ValueError("nothing of the surface around the gap is visible")
    mode = ("nearest", "wrap") if wrap else "nearest"

    def spread(sigma):
        under = np.maximum(gaussian_filter(clean.astype(float), sigma, mode=mode), 1e-6)
        return np.stack([gaussian_filter(picture[..., c] * clean, sigma, mode=mode) / under for c in range(picture.shape[2])], -1)
    # What is wider than sigma runs on as tone, what is narrower is a pattern to be copied. Rust, worn paint and prints change
    # the colour strongly, so they are copied up to the size of the gap. On an even surface wide changes are light and shade.
    fine, wide = spread(max(1., .06 * deep)), spread(max(3., 1.2 * deep))
    near = clean & (distance_transform_edt(~wanted) < 3 * deep)
    strong = np.sqrt((((fine - wide)[near if near.any() else clean][:, :3]) ** 2).sum(1).mean())
    sigma = max(3., .15 * deep, min(.6 * deep, .5 * float(distance_transform_edt(np.pad(clean, 1)).max())))
    broad = wide if strong > STRONG else spread(sigma)
    ring = clean & binary_dilation(wanted, iterations=int(np.ceil(band)) + 2)
    source = ring if ring.any() else clean
    tone = flow_in(broad, source, ~source & (wanted | binary_dilation(wanted, iterations=int(np.ceil(band)) + 2)), wrap)
    grain = np.where(clean[..., None], picture - broad, 0.)
    odd = np.linalg.norm(picture - spread(max(3., .15 * deep)), axis=2)
    odd = clean & (odd > ODD * max(float(np.median(odd[clean])), 1 / 255))
    if 0 < odd.sum() < RARE * clean.sum():            # one knot or scratch is no pattern: copied, it would show up again and again
        clean = clean & ~binary_dilation(odd, iterations=3)
        grain[~clean] = 0
    # Marks often sit at the edge of a part. So the grain runs on a little beyond what is seen, and places there count as well.
    grain = grain[tuple(distance_transform_edt(~clean, return_distances=False, return_indices=True))]
    donors = clean.copy()
    donors[:HALF] = donors[-HALF:] = donors[:, :HALF] = donors[:, -HALF:] = False
    out = np.where(wanted[..., None], tone, picture)
    if donors.sum() < 60:
        return np.clip(out, 0, 1), "tone only: too little of the surface is visible to copy its grain"
    levels = int(np.clip(np.ceil(np.log2(max(deep, 1) / 4)), 0, 4))
    now, where, coarse, first = None, None, None, True
    rng = np.random.default_rng(seed)
    for level in range(levels, -1, -1):
        k = 2 ** level
        h, w = (-(-s // k) for s in wanted.shape)
        pad = lambda v: np.pad(v, ((0, h * k - v.shape[0]), (0, w * k - v.shape[1])) + ((0, 0),) * (v.ndim - 2))
        pool = lambda v: pad(v).reshape(h, k, w, k, *v.shape[2:]).mean((1, 3))
        goal, pure = pool(wanted.astype(float)) > 0, pool(clean.astype(float))
        level_grain = pool(grain)
        can = (pure > .5) & ~goal
        can[:HALF] = can[-HALF:] = can[:, :HALF] = can[:, -HALF:] = False
        goal |= (pure <= .99) & binary_dilation(goal, iterations=2)
        places = np.argwhere(can)
        if len(places) < 20 or not goal.any():
            continue
        if now is None:
            now = level_grain.copy()
        else:
            bigger = np.repeat(np.repeat(now, 2, 0), 2, 1)[:h, :w]
            now = np.where(goal[..., None], bigger, level_grain)
        targets = np.argwhere(goal)
        before, where = where, places[rng.integers(len(places), size=len(targets))]
        if before is not None:                              # the pieces found at half the size stay together
            y, x = targets.T
            lay = 2 * coarse[np.minimum(y // 2, len(coarse) - 1), np.minimum(x // 2, coarse.shape[1] - 1)] + np.column_stack((y % 2, x % 2))
            good = (lay >= 0).all(1) & (lay < goal.shape).all(1)
            good[good] = can[tuple(lay[good].T)]
            where[good] = lay[good]
            now[y[good], x[good]] = level_grain[tuple(lay[good].T)]
        if first:
            first, block = False, int(max(10, .9 * deep / k))
            while block >= 2 * HALF + 1:
                lay = _blocks(level_grain, goal, can, pure > .5, rng, block)[goal]
                good = (lay[:, 0] >= 0) & can[lay[:, 0], lay[:, 1]]
                if good.mean() > .9:
                    where[good] = lay[good]
                    break
                block = block * 2 // 3
        if not np.any(now[goal]):
            now[goal] = now[where[:, 0], where[:, 1]]       # start from real grain, for a flat start stays flat
        for turn in range(3 if level else 2):
            cost = _match(now, goal, targets, places, where, seed + level * 7 + turn, 3)
            now = _vote(now, targets, where, cost, goal)
        coarse = np.full((h, w, 2), -4)
        coarse[goal] = where
        # The last choice is copied, not averaged, so the grain keeps its sharpness.
        now[goal] = np.where(level == 0, 1, 0) * now[where[:, 0], where[:, 1]] + np.where(level == 0, 0, 1) * now[goal]
    if now is not None:
        fresh = now[:wanted.shape[0], :wanted.shape[1]][wanted]
        near = clean & (distance_transform_edt(~wanted) < 2 * deep + band)      # as strong as the grain beside the gap
        share = np.sqrt((grain[near] ** 2).mean(0) / np.maximum((fresh ** 2).mean(0), 1e-9)) if near.any() else 1
        out[wanted] = tone[wanted] + fresh * np.clip(share, 1, 2.5)
        # A copied pattern ends anywhere at the rim. What is missing there flows in and dies away inwards.
        edge = wanted & binary_dilation(known, iterations=1)
        if edge.any():
            soft = lambda v, on: gaussian_filter(v * on[..., None], (1.5, 1.5, 0), mode="nearest") / np.maximum(
                gaussian_filter(on.astype(float), 1.5, mode="nearest"), 1e-6)[..., None]
            gap = np.where(edge[..., None], soft(picture, known) - soft(out, wanted), 0)
            fade = np.exp(-distance_transform_edt(wanted) / max(2., .25 * deep))[..., None]
            out = np.where(wanted[..., None], out + fade * flow_in(gap, edge, wanted & ~edge, wrap), out)
        low, high = np.quantile(picture[clean], (.002, .998), axis=0)
        out[wanted] = np.clip(out[wanted], low, high)
    return np.clip(out, 0, 1), None

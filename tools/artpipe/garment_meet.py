"""Align garment pictures and find the least visible seams between them."""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

CELL = 3.5           # pixels of the drawing between the places where a change of angle may run
FAR = 12.            # pixels of the half-size picture that a picture may be moved to meet its neighbours
HOLD = .1            # contrast (log) that paint needs to move a picture


def shift(still, moving, both, start, softs, stiff):
    """Smooth shift (H, W, 2) in pixels, x then y, after which `moving` at place + shift shows what `still` shows. Both are
    (H, W, 3) log colours; `both` is the weight of the places that can be compared. `softs`: how much the pictures are
    evened out, step by step; `stiff`: over how many pixels neighbours move alike. Where the cloth is plain nothing moves."""
    u = start.astype(np.float32); yy, xx = np.mgrid[:both.shape[0], :both.shape[1]].astype(np.float32); blur = lambda v, s: soften(v, s); far = 3 * max(softs)
    if both.sum() < 100: return u
    def band(v, w, s):
        a, b = np.maximum(blur(w, s), 1e-3), np.maximum(blur(w, far), 1e-3); return np.stack([blur(v[..., c] * w, s) / a - blur(v[..., c] * w, far) / b for c in range(3)], -1)
    for s in softs:
        at = [yy + u[..., 1], xx + u[..., 0]]; near = np.stack([ndimage.map_coordinates(moving[..., c], at, order=1, mode="nearest") for c in range(3)], -1)
        a, b = band(still, both, s), band(near, both, s); gy, gx = np.gradient((a + b) / 2, axis=(0, 1)); w = both * ndimage.binary_erosion(both > .05, iterations=max(int(s), 1)); left = a - b; k = w / (1 + (np.abs(left).sum(-1) / .3) ** 2)
        S = lambda v: sum(m * blur(v * k, d * stiff) for d, m in ((1, 1), (3, .1), (9, .02)))
        xx2, yy2, xy, bx, by = S((gx * gx).sum(-1)), S((gy * gy).sum(-1)), S((gx * gy).sum(-1)), S((gx * left).sum(-1)), S((gy * left).sum(-1))
        hold = 1e-8 + (HOLD / s) ** 2 * S(np.ones_like(k)); xx2, yy2, bx, by = xx2 + hold, yy2 + hold, bx - hold * u[..., 0], by - hold * u[..., 1]; det = xx2 * yy2 - xy * xy        # back to its place, unless paint speaks against it
        step = np.stack([(yy2 * bx - xy * by) / det, (xx2 * by - xy * bx) / det], -1); u = u + step * np.minimum(1, s / np.maximum(np.linalg.norm(step, axis=-1, keepdims=True), 1e-6))
        size = np.linalg.norm(u, axis=-1, keepdims=True); u = (u * np.minimum(1, FAR / np.maximum(size, 1e-6))).astype(np.float32)
    return u


def soften(v, sigma):
    """Even out; broad blurs run on a coarser picture."""
    n = int(max(sigma // 3, 1))
    if n == 1: return ndimage.gaussian_filter(v, sigma, truncate=2.5)
    h, w = v.shape; small = np.pad(v, ((0, -h % n), (0, -w % n)), mode="edge"); small = small.reshape(small.shape[0] // n, n, -1, n).mean((1, 3)); small = ndimage.gaussian_filter(small, sigma / n, truncate=2.5)
    y, x = np.meshgrid((np.arange(h) + .5) / n - .5, (np.arange(w) + .5) / n - .5, indexing="ij"); return ndimage.map_coordinates(small, [y, x], order=1, mode="nearest")


def meet(pictures, spots, weight, light, rounds=((8, 8), (8,), (6,), (6,), (5,)), share=.6, stiff=.15):
    """Bring all pictures of a garment into line with each other. `pictures` (V, H, W, 3) log colours, `spots` (V, N, 2) the
    pixel of each spot of the cloth, `weight` (V, N) how well it is seen there, `light` (V, N) log brightness to add to a
    picture so that its light is gone. Each picture gets one smooth shift, in its own plane, because a drawing slips as a
    drawing. All move part of the way towards their neighbours, so none drags the others along. Returns the shifts
    (V, H, W, 2) in pixels."""
    views, h, w = pictures.shape[:3]; fine = 2; H, W = -(-h // fine), -(-w // fine); half = lambda v: np.pad(v, ((0, H * fine - h), (0, W * fine - w), (0, 0)), mode="edge").reshape(H, fine, W, fine, -1).mean((1, 3))
    small = np.stack([half(p) for p in pictures]).astype(np.float32); u = np.zeros((views, H, W, 2), np.float32)
    def value(k):
        p = spots[k] / fine - .5; x, y = p.T; mx, my = [ndimage.map_coordinates(u[k][..., c], [y, x], order=1, mode="nearest") for c in (0, 1)]
        return np.stack([ndimage.map_coordinates(small[k][..., c], [y + my, x + mx], order=1, mode="nearest") for c in range(3)], 1) + light[k][:, None]
    stiff *= np.sqrt(max(len(np.unique((spot // 2).astype(int) @ [1, 100000])) for spot in spots) * 4)
    seen = [np.bincount(np.clip((spots[k] / fine).astype(int), 0, [W - 1, H - 1]) @ [1, W], weight[k], H * W).reshape(H, W) > 0 for k in range(views)]
    for softs in rounds:
        # Every view moves towards the same snapshot. Updating it mid-round
        # gave later views a different target depending on the camera order.
        shown = [value(k) for k in range(views)]
        for k in range(views):
            others = [l for l in range(views) if l != k]; total = sum(weight[l] for l in others); want = sum(weight[l][:, None] * shown[l] for l in others) / np.maximum(total, 1e-6)[:, None] - light[k][:, None]
            use = (total > .05) & (weight[k] > 0); x, y = np.clip((spots[k][use] / fine).astype(int), 0, [W - 1, H - 1]).T; at = y * W + x; how = np.minimum(total, 1)[use] * weight[k][use]
            mass = np.bincount(at, how, H * W); still = np.stack([np.bincount(at, how * want[use, c], H * W) for c in range(3)], 1) / np.maximum(mass, 1e-6)[:, None]; count = np.maximum(np.bincount(at, minlength=H * W), 1)
            u[k] += share * (shift(still.reshape(H, W, 3).astype(np.float32), small[k], (mass / count).reshape(H, W).astype(np.float32), u[k], [s / fine for s in softs], stiff / fine) - u[k])
        # What all pictures do alike, a turn or a lift of the whole paint, no picture can show: leave it out.
        alike = np.mean([(u[k] * mass[..., None]).sum((0, 1)) / max(mass.sum(), 1e-6) for k, mass in enumerate(seen)], 0); u -= alike.astype(np.float32)
    return np.stack([np.stack([ndimage.zoom(v[..., c], fine, order=1)[:h, :w] for c in range(2)], -1) for v in u]) * fine


def expand(label, cost, edges, price, new):
    """One step of alpha expansion: which nodes take the label `new`. price(label of p, label of q) per edge, a metric."""
    n = len(label); p, q = edges.T; a, b, fresh = label[p], label[q], np.full(len(p), new); old, one, two = price(a, b), price(a, fresh), price(fresh, b)
    # With x = 1 for the new label a pair costs old + (two - old) x_p - two x_q + (one + two - old) (1 - x_p) x_q.
    stay, go = cost[np.arange(n), label].copy(), cost[:, new].copy(); np.add.at(go, p, two - old); np.add.at(go, q, -two); link = one + two - old
    low = np.minimum(stay, go); up, down = go - low, stay - low; s, t = n, n + 1; big = 1000.
    # source side = old label; an arc p -> q is cut when p keeps the old and q takes the new label
    row = np.r_[np.full(n, s), np.arange(n), p]; col = np.r_[np.arange(n), np.full(n, t), q]; cap = np.rint(np.r_[up, down, np.maximum(link, 0)] * big).astype(np.int32)
    g = coo_matrix((cap, (row, col)), (n + 2, n + 2)).tocsr(); flow = maximum_flow(g, s, t); rest = g - flow.flow; rest.data = np.maximum(rest.data, 0); rest.eliminate_zeros(); same = np.zeros(n + 2, bool); same[breadth_first_order(rest, s, return_predecessors=False)] = True
    return np.where(same[:n], label, new)


def cut(inside, facing, ok, colour, zoom, lines=None):
    """Which view paints each pixel of one piece: (H, W) index of the view, -1 where none sees it. facing, ok (V, H, W);
    colour (V, H, W, 3) in log; zoom the texture pixels to one of the drawing; `lines` (V, H, W) where a view has a
    drawn line: a change of view hides best along one."""
    step = max(int(round(CELL * zoom)), 1); h, w = inside.shape; H, W = -(-h // step), -(-w // step); pad = lambda v: np.pad(v, [(0, H * step - h), (0, W * step - w)] + [(0, 0)] * (v.ndim - 2)); cells = lambda v: pad(v).reshape(H, step, W, step, *v.shape[2:])
    room = cells(inside).any((1, 3)); number = np.full((H, W), -1); number[room] = np.arange(room.sum()); share = cells(inside).sum((1, 3))[room]; views = len(facing); n = int(room.sum())
    see = np.stack([cells(o & inside).sum((1, 3))[room] / np.maximum(share, 1) for o in ok], 1); face = np.stack([cells(np.where(inside, f, 0)).sum((1, 3))[room] / np.maximum(share, 1) for f in facing], 1)
    mean = np.stack([np.stack([cells(np.where(o & inside, c[..., k], 0)).sum((1, 3))[room] / np.maximum(see[:, i] * share, 1) for k in range(3)], 1) for i, (c, o) in enumerate(zip(colour, ok))], 1)      # (n, V, 3)
    busy = np.zeros((n, views))
    for i, (c, o) in enumerate(zip(colour, ok)):
        light = c.mean(-1); m = o & inside; hi, lo = cells(np.where(m, light, -9)).max((1, 3))[room], cells(np.where(m, light, 9)).min((1, 3))[room]; busy[:, i] = np.where(see[:, i] > .5, np.clip((hi - lo) / .5, 0, 1), 0)
    drawn = np.zeros((n, views)) if lines is None else np.stack([np.minimum(cells(l & inside).sum((1, 3))[room] / np.maximum(share, 1) * 3, 1) for l in lines], 1)
    cost = .35 + 1.2 * (1 - face)
    cost += np.where(face < .2, 3., 0) + 20 * (1 - see); cost[~(see > .3).any(1)] = 0; label = cost.argmin(1); use = [v for v in range(views) if (see[:, v] > .3).mean() > .005]; label = np.where(np.isin(label, use), label, use[0]) if use else label
    pairs = np.concatenate([np.stack([number[:, :-1].ravel(), number[:, 1:].ravel()], 1), np.stack([number[:-1].ravel(), number[1:].ravel()], 1)]); pairs = pairs[(pairs >= 0).all(1)]; p, q = pairs.T
    def price(a, b):
        apart = lambda i: np.abs(mean[i, a] - mean[i, b]).mean(1) * np.minimum(see[i, a], see[i, b]); detail = np.maximum(np.maximum(busy[p, a], busy[q, a]), np.maximum(busy[p, b], busy[q, b]))
        hidden = 1 - .8 * np.maximum(np.maximum(drawn[p, a], drawn[q, a]), np.maximum(drawn[p, b], drawn[q, b])); return np.where(a == b, 0, (.4 + 3 * detail + 2 * np.minimum(apart(p) + apart(q), 1.5)) * hidden)
    for _ in range(2):
        before = label
        for v in use: label = expand(label, cost, pairs, price, v)
        if (before == label).all(): break
    grid = np.full((H, W), -1); grid[room] = np.where(see[np.arange(n), label] > 0, label, -1); return np.where(inside, np.repeat(np.repeat(grid, step, 0), step, 1)[:h, :w], -1)

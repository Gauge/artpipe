"""Folds that a garment's mesh does not have, read from the light in its pictures and written as a normal map.

`garment_colour` finds one light that turns with the camera. What is left in the pictures after that light is the shading
of finer folds. A fold is a small height over the cloth; the pictures from different angles light it differently, so one
height is sought that explains them all. Texture coordinates run right and up, and so do the two slopes."""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu

CELL = 2.            # pixels of the drawing to one step of the height grid
DEEP = .6            # how much darker (log) a fold as deep as it is wide lies, from the light it takes from itself
PRINT = .05           # pull of the brightness a cell has of its own towards none, beside one view that sees it squarely
SURE = .1             # below this the folds improve nothing worth having and are left out
CHANCE = 2.           # the pictures disagree more than they still show after the folds were fitted to them; counted this many times
AROUND = 6.           # cells over which that is weighed
STEEP = 1.2          # slopes beyond this are not believed


def frames(points, triangles, uv, face, normal):
    """Directions of the texture's right and up on the cloth, for texels of `face`, square to `normal`."""
    a, b = points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]]; u, v = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]; det = np.where(np.abs(det) < 1e-14, 1e-14, det); right = (a * v[:, 1:2] - b * u[:, 1:2]) / det[:, None]; t = right[face]
    t = t - (t * normal).sum(1, keepdims=True) * normal; t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-20); return t, np.cross(normal, t)


def strength(n, light):
    """Light on open cloth with normal n seen from the camera, and its slope along n: (N,), (N, 3)."""
    x, y, z = n.T; l = light; e = l[0] + l[9] + 2 / 3 * (l[1] * x + l[2] * y + l[3] * z) + .25 * (l[4] * x * y + l[5] * y * z + l[6] * x * z + l[7] * (x * x - y * y) + l[8] * (3 * z * z - 1))
    g = 2 / 3 * np.array(l[1:4])[None] + .25 * np.stack([l[4] * y + l[6] * z + 2 * l[7] * x, l[4] * x + l[5] * z - 2 * l[7] * y, l[5] * y + l[6] * x + 6 * l[8] * z], 1); return e, g


def solve(inside, rest, weight, normal, right, up, light, step, *, group=None, smooth=.15, low=.03, print_=PRINT, rounds=6):
    """Height of the folds on one piece. inside (H, W); rest (V, H, W) log brightness that light and paint leave over; weight
    (V, H, W); normal, right, up (V, H, W, 3) seen from each camera; step the size of a cell. A cell also has a brightness of
    its own, the same in all views: the light turns with the camera, so what is dark in every view is print, not a fold.
    Returns the slopes (H, W, 2), the light they explain in each view (V, H, W), log, and for the cells
    that two views see well: the squared slopes, those that chance would give, and the share of such cells."""
    h, w = inside.shape; number = np.full((h, w), -1); number[inside] = np.arange(inside.sum()); n = int(inside.sum())
    def slope(axis):
        """Difference to both sides, one-sided at the rim. Row 0 is the top, up is the other way."""
        fore, back = np.roll(number, -1, axis), np.roll(number, 1, axis); edge = [slice(None)] * 2; edge[axis] = -1; fore[tuple(edge)] = -1; edge[axis] = 0; back[tuple(edge)] = -1
        me, f, b = number[inside], fore[inside], back[inside]; f, b = np.where(f < 0, me, f), np.where(b < 0, me, b); gap = np.maximum((f != me).astype(float) + (b != me), 1) * step; sign = 1 if axis else -1
        i = np.arange(n); return sparse.csr_matrix((np.r_[sign / gap, -sign / gap], (np.r_[i, i], np.r_[f, b])), (n, n))
    Dx, Dy = slope(1), slope(0); me = np.arange(n); near = []
    for axis in (0, 1):
        o = np.roll(number, -1, axis); edge = [slice(None)] * 2; edge[axis] = -1; o[tuple(edge)] = -1; o = o[inside]; ok = o >= 0; near.append(np.stack([me[ok], o[ok]], 1))
    p, q = np.concatenate(near).T; adj = sparse.csr_matrix((np.ones(2 * len(p)), (np.r_[p, q], np.r_[q, p])), (n, n)); count = np.asarray(adj.sum(1)).ravel(); lap = (sparse.diags(count) - adj) / step       # bend, as a change of slope
    z = np.zeros(n); keep = smooth * (lap.T @ lap) + low * sparse.diags(np.full(n, 1. / (12 * step) ** 2)); views = [k for k in range(len(rest)) if (weight[k][inside] > 0).any()]; group = np.zeros(n, int) if group is None else group[inside]; offset = np.zeros(group.max() + 1); own = np.zeros(n)
    mine, both, total, dz, solver = [], None, None, None, None
    for turn in range(rounds):
        a, b = Dx @ z, Dy @ z; A, y, mine = sparse.csr_matrix((n, n)), np.zeros(n), []
        for k in views:
            N, T, B = normal[k][inside], right[k][inside], up[k][inside]; m = N - a[:, None] * T - b[:, None] * B; size = np.linalg.norm(m, axis=1, keepdims=True); m = m / size
            e, g = strength(m, light); e0 = strength(N, light)[0]; e, e0 = np.maximum(e, .1), np.maximum(e0, .1); g = (g - (g * m).sum(1, keepdims=True) * m) / size / e[:, None]
            J = sparse.diags(-(g * T).sum(1)) @ Dx + sparse.diags(-(g * B).sum(1)) @ Dy + DEEP * .5 * lap; now = np.log(e / e0) + DEEP * .5 * (lap @ z); mine.append((J, rest[k][inside] - now, weight[k][inside]))
        c = np.concatenate([r for _, r, _ in mine]); ww = np.concatenate([v for *_, v in mine]); gg = np.tile(group, len(mine)); c = c - np.tile(own, len(mine)); ww = ww / np.maximum(np.abs(c - offset[gg]) / .05, 1); offset = np.bincount(gg, ww * c, len(offset)) / np.maximum(np.bincount(gg, ww, len(offset)), 1e-9)
        hold = print_ / np.maximum(np.abs(own) / .05, 1); total, both, sum_ = hold.copy(), sparse.csr_matrix((n, n)), np.zeros(n)
        for J, r, v in mine: r = r - offset[group]; v = v / np.maximum(np.abs(r - own) / .08, 1); A = A + J.T @ sparse.diags(v) @ J; y += J.T @ (v * r); total += v; both = both + sparse.diags(v) @ J; sum_ += v * r
        A = A - both.T @ sparse.diags(1 / total) @ both; y -= both.T @ (sum_ / total)            # the cell's own brightness, solved for and put in
        solver = splu((A + keep).tocsc()); dz = solver.solve(y - keep @ z); z = z + dz; own = (sum_ - both @ dz) / total
    a, b = Dx @ z, Dy @ z; far = np.maximum(np.hypot(a, b) / STEEP, 1); out = np.zeros((h, w, 2), np.float32); out[inside] = np.stack([a / far, b / far], 1); model = np.zeros((len(rest), h, w), np.float32)
    for k in range(len(rest)):
        N, T, B = normal[k][inside], right[k][inside], up[k][inside]; m = N - a[:, None] * T - b[:, None] * B; m /= np.linalg.norm(m, axis=1, keepdims=True); model[k][inside] = np.log(np.maximum(strength(m, light)[0], .1) / np.maximum(strength(N, light)[0], .1)) + DEEP * .5 * (lap @ z)
    # What the pictures leave over is how far they disagree. Given back with its sign turned at random in each picture, it
    # shows how steep the folds would come out of disagreement alone.
    luck, dice, left = np.zeros(n), np.random.default_rng(0), [(J, v / np.maximum(np.abs(r - offset[group] - own - J @ dz) / .08, 1), r - offset[group] - own - J @ dz) for J, r, v in mine]
    for _ in range(4):
        sign = dice.permutation(np.resize([1., -1.], len(left))); give = [(J, v * q * e) for q, (J, v, e) in zip(sign, left)]; wrong = solver.solve(sum(J.T @ g for J, g in give) - both.T @ (sum(g for _, g in give) / total)); luck += ((Dx @ wrong) ** 2 + (Dy @ wrong) ** 2) / 4
    def round_(v): g = np.zeros((h, w)); g[inside] = v; return ndimage.gaussian_filter(g, AROUND)[inside]
    trust = np.clip(1 - CHANCE * round_(luck) / np.maximum(round_(a * a + b * b), 1e-12), 0, 1); out[inside] *= trust[:, None]; model[:, inside] *= trust; two = np.sum([weight[k][inside] > .3 for k in views], 0) > 1
    return out, model, (float(trust[two].sum()), float(two.sum()), n)


def paint_groups(colour, seed=0, most=8, bright=.45, hue=.12):
    """Which paint each spot has, (N,): colours (N, 3), linear, light taken out, sorted into groups. Groups that differ in
    brightness by less than `bright` (log) at like hue are one paint, for a fold makes that much difference by itself."""
    from scipy.cluster.vq import kmeans2
    from scipy.sparse.csgraph import connected_components
    c = np.log(np.maximum(colour, 2e-3)); light = c.mean(1, keepdims=True); f = np.concatenate([light / bright, (c - light) / hue], 1); rng = np.random.default_rng(seed); few = f[rng.choice(len(f), min(len(f), 20000), False)]
    centre, at = kmeans2(few, most, minit="++", seed=seed); centre = centre[np.bincount(at, minlength=most) > .01 * len(few)]; near = np.linalg.norm(centre[:, None] - centre[None], axis=2) < 1
    join = connected_components(sparse.csr_matrix(near), False)[1]; return join[np.concatenate([np.argmin(((p[:, None] - centre) ** 2).sum(2), 1) for p in np.array_split(f, len(f) // 200000 + 1)])]


def cells(values, inside, n):
    """Mean of (N,) or (N, C) texel values over cells of n by n texels. `inside` (H, W) says where the texels lie."""
    h, w = inside.shape; H, W = -(-h // n), -(-w // n); y, x = np.nonzero(inside); at = (y // n) * W + x // n; count = np.bincount(at, minlength=H * W); mean = lambda v: (np.bincount(at, v, H * W) / np.maximum(count, 1)).reshape(H, W)
    return (count >= n * n / 3).reshape(H, W), np.stack([mean(c) for c in values.T], -1) if values.ndim > 1 else mean(values)


def folds(texels, seen, pixel, *, smooth=.15, low=.03):
    """Normal map (H, W, 3) 8 bit of the folds, and the normals (N, 3) and the light (V, N), in log brightness, that the
    folds explain, and how sure they are: `sure` from 0 to 1 is the share of their steepness that is more than chance,
    `seen_twice` the share of the cloth that two views see well; elsewhere folds are held back. `seen`: light, turn (V, 3, 3),
    rest (V, N) log brightness without light and paint, weight (V, N), group (N,) of like paint, flipped (V, N) where the
    picture was mirrored and its light with it."""
    n = max(int(round(CELL * pixel * texels.density)), 1); step = n / texels.density; N = texels.n; T, B = frames(texels.points, texels.corners, texels.uv, texels.face, N); shade = np.zeros((len(seen["rest"]), len(N)), np.float32); slopes = np.zeros((len(N), 2), np.float32); row = np.full(texels.on.shape, -1); row[texels.on] = np.arange(len(N)); sums = np.zeros(3)
    for piece, box in texels.boxes:
        m = texels.grid[box] == piece; at = row[box][m]; use = [k for k in range(len(seen["rest"])) if (seen["weight"][k][at] > 0).mean() > .01]
        if not use or m.sum() < 9 * n * n: continue
        inside, _ = cells(np.ones(len(at)), m, n); rest, weight, vec = [], [], []
        for k in use:
            v = seen["weight"][k][at]; mass = cells(v, m, n)[1]; rest.append(cells(np.where(v > 0, v * seen["rest"][k][at], 0), m, n)[1] / np.maximum(mass, 1e-6)); weight.append(mass); vec.append([cells(q[at] @ seen["turn"][k].T * np.where(seen["flipped"][k][at], -1, 1)[:, None] ** np.array([1, 0, 0]), m, n)[1] for q in (N, T, B)])
        unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9); nn, tt, bb = [np.stack([unit(v[i]) for v in vec]) for i in range(3)]; g = seen["group"][at].astype(float); mean, square = cells(g, m, n)[1], cells(g * g, m, n)[1]; group = np.rint(mean).astype(int); pure = square - mean ** 2 < .02         # a cell on the border of two paints says nothing about light
        if not (np.stack(weight) * pure)[:, inside].any(): continue
        s, model, found = solve(inside, np.stack(rest), np.stack(weight) * pure, nn, tt, bb, seen["light"], step, group=group, smooth=smooth, low=low); y, x = np.nonzero(m)
        sums += found
        slopes[at] = np.stack([ndimage.map_coordinates(s[..., c], [(y + .5) / n - .5, (x + .5) / n - .5], order=1, mode="nearest") for c in (0, 1)], 1)
        for k, v in zip(use, model): shade[k][at] = ndimage.map_coordinates(v, [(y + .5) / n - .5, (x + .5) / n - .5], order=1, mode="nearest")
    local = np.concatenate([-slopes, np.ones((len(N), 1), np.float32)], 1); local /= np.linalg.norm(local, axis=1, keepdims=True); out = np.zeros((*texels.on.shape, 3), np.float32); out[..., 2] = 1; out[texels.on] = local
    far, near = ndimage.distance_transform_edt(~texels.on, return_indices=True); edge = (far > 0) & (far < 16); out[edge] = out[near[0][edge], near[1][edge]]
    return np.uint8(np.clip(np.rint(out * 127.5 + 127.5), 0, 255)), local[:, :1] * T + local[:, 1:2] * B + local[:, 2:] * N, shade, dict(sure=float(sums[0] / max(sums[1], 1)), seen_twice=float(sums[1] / max(sums[2], 1)))

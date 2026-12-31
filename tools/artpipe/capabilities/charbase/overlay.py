"""Lay a clean closed body over a rough first 3D shape of the same figure, as a sculptor lays a clean net over a sketch.

The body brings the net, the joints and everything the shape hides or gets wrong; the shape brings the forms a grown
block does not have: muzzle, cheeks, brows, belly. The caller names the places where the body keeps its own form. A place
is a dict: `joints` (names begin like this), and `x`, `y`, `z` as [low, high] in the body's own units, with null for an
open end; x counts from the middle, so it means both sides. All that a place names has to hold.

A shape is often hollow, with a second wall inside. That wall would pull the body inwards, so only the outermost layer of
such a shape counts."""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import dummy, raster

SOLID = .6  # a shape that fills less of its outline than this is hollow; solid ones measured .8 and more, hollow ones .2 to .5
STAGES = ((3000, .11, 6), (400, .085, 6), (60, .065, 6), (10, .045, 5), (2, .03, 4))  # stiffness, reach, rounds


def soft(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def region(points, weights, names, places, edge):
    """How much every point belongs to the places, 0 to 1, with borders as wide as `edge`."""
    out = np.zeros(len(points))
    for place in places:
        unknown = set(place) - {"joints", "x", "y", "z"}
        if unknown or not place:
            raise ValueError(f"A place takes joints, x, y and z, not {sorted(unknown) or 'nothing'}")
        w = np.ones(len(points))
        if "joints" in place:
            starts = tuple(place["joints"])
            columns = [i for i, n in enumerate(names) if n.startswith(starts)]
            if not columns:
                raise ValueError(f"No joint begins like {starts}")
            w = soft((weights[:, columns].sum(1) - .3) / .4)
        for axis, key in enumerate("xyz"):
            low, high = place.get(key, (None, None))
            q = np.abs(points[:, axis]) if key == "x" else points[:, axis]
            if low is not None:
                w = w * soft((q - low) / edge + .5)
            if high is not None:
                w = w * soft((high - q) / edge + .5)
        out = np.maximum(out, w)
    return out


def outermost(shape, faces, count=200, gap=3, *, at_faces=False):
    """Which points of a shape can be reached from outside, and how much of its outline the shape fills: about 1 when it is
    solid, far less when it is hollow. The air is flooded from outside on a grid of `count` cells over the height; gaps up to
    twice `gap` cells wide, such as a badly closed seam, let nothing in."""
    cell = np.ptp(shape[:, 1]) / count
    a, b, c = (shape[faces[:, k]] for k in range(3))
    dots = [shape, (a + b) / 2, (b + c) / 2, (c + a) / 2, (a + b + c) / 3]
    long = np.max([np.linalg.norm(u - v, axis=1) for u, v in ((a, b), (b, c), (c, a))], 0)
    big = long > 2 * cell
    if big.any():  # large faces are filled as densely as the grid asks for
        n = min(int(np.ceil(long.max() / cell)), 40)
        dots += [(a[big] * i + b[big] * j + c[big] * (n - i - j)) / n for i in range(n + 1) for j in range(n + 1 - i)]
    pad = gap + 3
    low = shape.min(0) - pad * cell
    size = np.ceil(np.ptp(shape, axis=0) / cell).astype(int) + 2 * pad + 1
    wall = np.zeros(size, bool)
    for q in dots:
        wall[tuple(((q - low) / cell).astype(int).T)] = True
    air = ndimage.label(ndimage.distance_transform_edt(~wall) > gap)[0]
    air = ndimage.distance_transform_edt(air != air[0, 0, 0]) <= gap
    if at_faces:
        normal = np.cross(b - a, c - a)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        before = (((a + b + c) / 3 + 2.5 * cell * normal - low) / cell).astype(int)
    else:
        before = ((shape + 2.5 * cell * raster.normals(shape, faces) - low) / cell).astype(int)
    seen = air[tuple(np.clip(before, 0, size - 1).T)]
    volume = abs(np.einsum("ij,ij->", a, np.cross(b, c))) / 6
    return seen, float(volume / max((~air).sum() * cell ** 3, 1e-30))


def align(points, normals, shape, shape_normals, sizes, ground=None, reach=None, rounds=12, most=2500):
    """Size and place that bring the shape onto the points. Every size is tried and judged both ways, body to shape and
    shape to body: one way alone always likes a small shape. What faces another way counts as far, and the worst part of
    each does not count. ground: the height both stand on; without it the shift is free upwards. reach: a part
    stays this near to the place where the shape has it; the whole shape is tried at several depths instead.
    Returns scale, shift and the mean distance."""
    pick = lambda n: np.linspace(0, n - 1, min(n, most)).astype(int)
    a, b = pick(len(points)), pick(len(shape))
    p, pn, q, qn = points[a], normals[a], shape[b], shape_normals[b]
    tree, best = cKDTree(p), None
    turned = .1 * np.ptp(points[:, 1])
    middle, deep = (shape.max(0) + shape.min(0)) / 2 if reach is None else shape.mean(0), np.ptp(points[:, 2])
    if reach is None:  # a tail to one side moves the bounds: the upper half tells where the figure stands
        middle[0] = np.median(shape[shape[:, 1] > middle[1], 0])
    for scale in sizes:
        z = (q - middle) * scale  # a size round its own middle, not round the ground far below
        if reach is None:
            up = p[:, 1].mean() if ground is None else ground - (shape[:, 1].min() - middle[1]) * scale
            starts = [np.array([0, up, d]) for d in np.median(p[:, 2]) + deep * np.linspace(-.6, .6, 7)]
        else:
            starts = [middle + [0, u, d] for u in (-reach / 2, reach / 2) for d in (-reach, 0, reach)]
        for shift in starts:
            first, off = middle, np.inf
            for _ in range(rounds):
                there, i = cKDTree(z + shift).query(p)
                back, k = tree.query(z + shift)
                there = there + turned * (1 - (pn * qn[i]).sum(1))
                back = back + turned * (1 - (qn * pn[k]).sum(1))
                one, two = there <= np.quantile(there, .8), back <= np.quantile(back, .6)  # the shape has more: hair, clothes
                off = (there[one].mean() + back[two].mean()) / 2
                move = (np.median((p - z[i] - shift)[one], 0) + np.median((p[k] - z - shift)[two], 0)) / 2
                if ground is not None:
                    move[1] = 0
                shift = shift + move
                if reach is not None:
                    shift = first + np.clip(shift - first, -2 * reach, 2 * reach)
            if best is None or off < best[2]:
                best = float(scale), shift - scale * middle, float(off)
    return best


def lay(mesh, shape, faces, height=None, keep=(), parts=(), even=(), ignore=(), mirror=True, stages=STAGES):
    """New points for `mesh` (a kit.Mesh) on the surface of `shape`. height: how tall the whole shape is in the
    body's units, hair and horns included, as measured in the drawing it was made from; without it the size is a guess. keep: places with the body's own form; parts: places,
    such as a head, that the shape shows in another size or position and that are brought onto the body one by one; even:
    places with fine forms where the net is evened out along the surface; ignore: places of the shape, seen on the body,
    that nothing may follow, such as hair or clothes; mirror: both halves of the body move alike. Shape and body
    face +z, y is up. Returns the points and a report."""
    x0, t = mesh.points.copy(), raster.triangles(mesh.quads)
    tall, n = np.ptp(x0[:, 1]), len(x0)
    edge = .045 * tall
    shape, faces = np.asarray(shape, float).copy(), np.asarray(faces, int)
    normal, shape_normal = raster.normals(x0, t), raster.normals(shape, faces)
    place = lambda places, p=x0, w=mesh.weights: region(p, w, mesh.names, places, edge)
    kept = place(keep)
    free = kept < .5
    if free.sum() < 20:
        raise ValueError("The places to keep leave nothing to lay over the shape")
    sizes = np.linspace(.96, 1.04, 5) * height if height else np.linspace(.8, 1.4, 25) * tall
    seen, filled = outermost(shape, faces)
    hollow = filled < SOLID
    if not hollow:
        seen[:] = True
    elif seen.sum() < 100:
        raise ValueError("The shape is hollow and nothing of its outer side can be told from the inner one")
    scale, shift, off = align(x0, normal, shape[seen], shape_normal[seen], sizes / np.ptp(shape[:, 1]), x0[:, 1].min())
    shape = shape * scale + shift
    report = dict(scale=round(float(scale), 4), shift=np.round(shift, 4).tolist(), aligned_off=round(off, 4), filled=round(filled, 3), hollow=hollow,
                  inner_points_left_out=int((~seen).sum()), parts=[])
    for part in parts:
        mine = place([part]) > .5
        near = cKDTree(x0).query(shape)[1]
        own = place([part])[near]
        inside = (own > .5) & seen
        if mine.sum() < 20 or inside.sum() < 20:
            raise ValueError("A part needs points on the body and on the shape")
        s, d, off = align(x0[mine], normal[mine], shape[inside], shape_normal[inside], np.linspace(.88, 1.12, 9), reach=.06 * tall)
        shape += own[:, None] * (shape * (s - 1) + d)
        report["parts"].append(dict(scale=round(float(s), 3), shift=np.round(d, 4).tolist(), off=round(off, 4)))
    shape_normal = raster.normals(shape, faces)

    # the shape counts only where the nearest body follows it, and not beside a place that does not
    near = cKDTree(x0).query(shape)[1]
    bad = ~seen | (kept[near] > .5) | (place(ignore, shape, mesh.weights[near]) > .5 if len(ignore) else False)
    for _ in range(2):
        touched = bad[faces].any(1)
        bad[faces[touched]] = True
    use = np.flatnonzero(~bad)
    if len(use) < 100:
        raise ValueError("The places to keep and to ignore leave nothing of the shape")
    tree = cKDTree(shape[use])

    lap, links = dummy.laplacian(n, dummy.edges(mesh.quads))
    mean = lap + sparse.identity(n)
    bend = (lap.T @ lap).tocsc()
    kept = np.clip(kept, 0, 1)
    for _ in range(14):
        kept = np.maximum(kept * .5 + .5 * (mean @ kept), kept * (kept > .97))
    if mirror:  # through the four nearest partners, as the two halves of a net are seldom exactly alike
        far, k = cKDTree(x0).query(x0 * [-1, 1, 1], k=4)
        w = 1 / (far + 1e-4 * tall) ** 2
        w *= (far[:, :1] < .02 * tall)
        lone = w.sum(1) == 0  # a tail to one side has no partner
        w /= np.maximum(w.sum(1, keepdims=True), 1e-30)
        partner = sparse.csr_matrix((w.ravel(), (np.repeat(np.arange(n), 4), k.ravel())), (n, n))

    def both(d):
        return np.where(lone[:, None], d, (d + partner @ d * [-1, 1, 1]) / 2) if mirror else d

    def pull(x, reach, count=6):
        """The matching place on the shape for every point, and how far to trust it."""
        own = raster.normals(x, t)
        far, k = tree.query(x, k=count)
        j = use[k]
        same = (own[:, None] * shape_normal[j]).sum(-1)
        best = (far + .035 * tall * (1 - same)).argmin(1)
        r = np.arange(n)
        j, same, far = j[r, best], same[r, best], far[r, best]
        trust = np.clip((same - .35) / .4, 0, 1) * np.sqrt(np.clip(1 - far / (reach * tall), 0, 1))
        return shape[j], shape_normal[j], trust
    x = x0.copy()
    for stiff, reach, rounds in stages:
        for _ in range(rounds):
            goal, out, trust = pull(x, reach)
            trust = trust * (1 - kept)
            gap = ((goal - x) * out).sum(1)
            goal = x + .75 * gap[:, None] * out + .25 * (goal - x)
            hold = .6 * kept + 1e-4
            right = trust[:, None] * (goal - x0)  # the kept places pull towards no movement
            x = x0 + both(splu((sparse.diags(trust + hold) + stiff * bend).tocsc(), permc_spec="MMD_AT_PLUS_A").solve(right))
    fine = place(even, x) * (1 - kept) if len(even) else np.zeros(n)
    if fine.any():
        for i in range(90):  # even the net out along the surface, lay it back on, and let the fine forms return
            x = x + ((.8 if i < 60 else .3) * fine)[:, None] * (mean @ x - x)
            goal, out, trust = pull(x, .04, 8)
            trust = mean @ (mean @ trust)
            x = x + (fine * trust * ((goal - x) * out).sum(1))[:, None] * out
        for _ in range(14):
            for a in (.55, -.57):
                x = x + (a * fine)[:, None] * (mean @ x - x)
    ground = x0[:, 1].min()
    x[:, 1] = np.maximum(x[:, 1], ground)
    goal, out, trust = pull(x, .03)
    on = (trust > .3) & (kept < .3)
    off = float(np.abs(((goal - x) * out).sum(1))[on].mean()) if on.any() else None
    report.update(points_on_the_shape=int(on.sum()), off_the_shape=off and round(off, 5),
                  moved_most=round(float(np.linalg.norm(x - x0, axis=1).max()), 4), self_cuts=len(dummy.cuts(x, t)))
    return x, report

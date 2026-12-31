"""Paint a garment from pictures of it: every spot takes its colour from the angle that sees it most directly.

A view is a dict: `yaw`, `camera` (an object with `pixels(points)` -> pixel and nearness in metres, larger = nearer, and
`facing(points, ways)`), `rgb` (H, W, 3) 8 bit, `mask` (H, W) true on the garment, and if known `unknown` (H, W), true where
the picture had to guess, for example behind an arm: such places count as unseen; and `added` (H, W), true
where the garment was drawn in later, for example under an apron: such places paint only what no angle really sees, or sees
only in shadow, give only their lines and no shading, and say nothing about light; and `mirrored`, true or a mask (H, W), where the picture was
made by mirroring one of the other side, so that its light comes from the other side too; and `parts` {piece: mask}, where
a sewn part such as a collar lies in the picture: only that piece takes its paint there, and no other. Metres, +Y up, front at +Z; a picture
row counts down, a texture's v counts up.
No length is fixed: what depends on the drawing is counted in its pixels, what depends on the cloth is a share of the
garment's width, the square root of the area of its largest piece."""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import garment_folds
import garment_lines
import garment_meet
import garment_steps
import paint_join
from capabilities.retexture import raster
from light_split import decode, encode, luminance

LEAST = .2             # facing below this is too flat to take colour from
FLAT = .4              # a stretch no angle sees better than this is left out, for there paint is only smeared
CLEAR = 2.5            # pixels kept free of the garment's outline and of nearer cloth
LINES = 4.             # pixels: what is broader than this in cloth drawn in later is shading and left out
FINE, WIDE = paint_join.FINE, paint_join.WIDE
EVEN = .1              # share of the width over which small folds do not switch the angle
ADDED = .4             # how much a place drawn in later counts beside one that was really seen
SHADOW = .35           # where views disagree, one that is farther from the garment's paints than another by this much (log) over a broad stretch shows a shadow or a glint there and counts little
SPREAD = .025          # over which share of the width a shadow, or cloth lifted too bright, is told from fine paint
STEP = .022            # share of the width by which something in front must be nearer to count as another part

ROUGH = dict(satin=.35, silk=.4, leather=.5, denim=.85, cotton=.85, linen=.9, wool=.95, felt=.95)       # one value for a whole garment


def roughness(material):
    """The roughness of a kind of cloth, 0 mirror to 1 dull."""
    if material not in ROUGH: raise ValueError(f"No roughness is known for {material}; known are {', '.join(sorted(ROUGH))}")
    return ROUGH[material]


def drawn_facts(folder, garment, angles):
    """What a figure's views.json says about a garment: (claims for `bake`, {angle: mirrored for its view})."""
    from PIL import Image
    notes = json.loads((Path(folder) / "views.json").read_text()); claims = [dict(view=d["angle"], box=d["box"]) for d in notes.get("detail_counts", ()) if d.get("box") and d.get("garment") == garment and d["angle"] in angles]; mirrored = {}
    for angle in angles:
        said = notes.get("mirrored", {}).get(str(angle), False); mirrored[angle] = said if isinstance(said, bool) else np.asarray(Image.open(Path(folder) / said).convert("L")) > 127
    return claims, mirrored


def triangles(faces):
    return np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]) if faces.shape[1] == 4 else np.asarray(faces)


def smooth_ways(points, faces, reach):
    """Unit normals of the points, and the same evened out over about `reach` so that small folds do not count."""
    from scipy import sparse
    n = np.zeros((len(points), 3)); w = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    for k in range(3): np.add.at(n, faces[:, k], w)
    exact = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    i = np.concatenate([faces[:, k] for k in (0, 1, 2)]); j = np.concatenate([faces[:, k] for k in (1, 2, 0)]); a = sparse.coo_matrix((np.ones(len(i)), (i, j)), (len(points),) * 2).tocsr(); a = ((a + a.T) > 0).astype(float)
    a = sparse.diags(1 / np.maximum(np.asarray(a.sum(1)).ravel(), 1)) @ a; edge = float(np.median(np.linalg.norm(points[i] - points[j], axis=1))); even = exact
    for _ in range(min(int(np.ceil((reach / max(edge, 1e-6)) ** 2)), 200)): even = .5 * even + .5 * (a @ even)
    return exact, even / np.maximum(np.linalg.norm(even, axis=1, keepdims=True), 1e-20)


class Texels:
    """The outer face of a garment, one row per texture pixel: place, normal, evened normal and piece."""

    def __init__(self, points, faces, uv, label, size):
        w, h = self.size = tuple(int(v) for v in size); t = self.corners = triangles(faces); self.uv = np.concatenate([uv[:, [0, 1, 2]], uv[:, [0, 2, 3]]]); corner = np.concatenate([uv[:, [0, 1, 2]], uv[:, [0, 2, 3]]]) * [w, h]
        corner[..., 1] = h - corner[..., 1]; face, bary, _ = raster.fill(corner, self.size); self.on = face >= 0; f, b = face[self.on], bary[self.on][..., None]
        across = np.linalg.norm(np.cross(points[t[:, 1]] - points[t[:, 0]], points[t[:, 2]] - points[t[:, 0]]), axis=1) / 2; self.width = float(np.sqrt(np.bincount(np.concatenate([label, label]), across).max()))
        exact, even = smooth_ways(points, t, EVEN * self.width); take = lambda v: (v[t[f]] * b).sum(1)
        self.p, n, m = take(points), take(exact), take(even); self.take, self.points, self.ways = take, points, exact; unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-20)
        self.face = f; self.n, self.even, self.piece = unit(n), unit(m), np.concatenate([label, label])[f]
        a3 = np.linalg.norm(np.cross(points[t[:, 1]] - points[t[:, 0]], points[t[:, 2]] - points[t[:, 0]]), axis=1).sum(); u, v = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
        self.density = float(np.sqrt(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / a3)); grid = np.full(self.on.shape, -1); grid[self.on] = self.piece
        self.boxes = [(k, tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in box)) for k, box in enumerate(ndimage.find_objects(grid + 1)) if box]; self.grid = grid

    def picture(self, values, empty=0.):
        out = np.full((*self.on.shape, *np.shape(values)[1:]), empty, np.float32); out[self.on] = values; return out

    def by_piece(self, work, *layers):
        """Run `work(inside, *cut layers)` on each piece alone, so nothing runs over a seam into another piece's paint."""
        out = np.zeros(layers[0].shape, np.float32)
        for k, box in self.boxes: m = self.grid[box] == k; out[box][m] = work(m, *(v[box] for v in layers))[m]
        return out


def fields(texels, view, names):
    """The places of the picture that belong to each piece: [(rows of the texels, mask)]."""
    mask = np.asarray(view["mask"], bool); mask = mask & ~np.asarray(view["unknown"], bool) if view.get("unknown") is not None else mask; parts = view.get("parts") or {}
    if not parts: return [(np.ones(len(texels.p), bool), mask)]
    rest = mask.copy(); out = []; left = np.ones(len(texels.p), bool)
    for piece, own in parts.items():
        own = np.asarray(own, bool); rest &= ~own; rows = texels.piece == list(names).index(piece); left &= ~rows; out.append((rows, own & mask))
    return [(left, rest), *out]


def seen(texels, view, scene, *, names=None, fine=2):
    """(pixel, facing, whether the view sees the texel clear of outlines and of nearer parts). `scene` lists (points,
    triangles) of everything in the picture, the garment included."""
    cam = view["camera"]; h, w = view["mask"].shape; tri, near = [], []
    for p, t in scene: xy, z = cam.pixels(p); tri.append((xy * fine)[t]); near.append(-z[t])
    depth = raster.fill(np.concatenate(tri), (w * fine, h * fine), np.concatenate(near))[3]; xy, z = cam.pixels(texels.p); facing = cam.facing(texels.p, texels.n)
    at = np.floor(xy * fine).astype(int); inside = ((at >= 0) & (at < [w * fine, h * fine])).all(1); x, y = np.clip(at, 0, [w * fine - 1, h * fine - 1]).T
    pixel = 1 / view.get("scale", getattr(cam, "scale", 600)); slope = pixel * np.sqrt(np.maximum(1 / np.maximum(facing, .05) ** 2 - 1, 0))
    r = int(np.ceil(CLEAR * fine)); clear = -z <= ndimage.minimum_filter(np.where(np.isfinite(depth), depth, 1e9), 2 * r + 1)[y, x] + max(STEP * texels.width, 4 * pixel) + CLEAR * slope * 1.5
    ok = inside & (facing > .05) & (-z <= depth[y, x] + 1.8 * pixel + slope) & clear
    x, y = np.clip(xy.astype(int), 0, [w - 1, h - 1]).T
    for rows, mask in fields(texels, view, names): ok[rows] &= ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1][y[rows], x[rows]] > CLEAR
    return xy, facing, ok


def covers(texels, view, scene):
    """(H, W) true where a part of the scene ends in front of another part or of nothing."""
    h, w = view["mask"].shape; tri, near = [], []
    for p, t in scene: xy, z = view["camera"].pixels(p); tri.append(xy[t]); near.append(-z[t])
    depth = raster.fill(np.concatenate(tri), (w, h), np.concatenate(near))[3]; depth = np.where(np.isfinite(depth), depth, 1e3); return ndimage.maximum_filter(depth, 3) - ndimage.minimum_filter(depth, 3) > 1.5 * STEP * texels.width


def around(count):
    """Directions spread evenly over the whole sphere."""
    k = np.arange(count) + .5; y = 1 - 2 * k / count; r = np.sqrt(1 - y * y); a = k * np.pi * (3 - 5 ** .5)
    return np.stack([r * np.cos(a), y, r * np.sin(a)], 1)


def basis(d):
    """Second-order light terms of directions (right, up, towards the camera)."""
    x, y, z = d.T; return np.stack([np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], 1)


def turned(n, yaw):
    """Directions as the camera at `yaw` sees them: right, up, towards it."""
    a = np.radians(yaw); return n @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]).T


def reach_of_light(points, ways, scene, yaws, *, count=72, width=256):
    """How much of each light term arrives at every point when the pictures at `yaws` are taken: what lies in the way
    takes light away. (V, N, 10); the last term is light that comes from everywhere, also into folds."""
    solid = np.concatenate([p[t] for p, t in scene]).astype(float); middle = (solid.min((0, 1)) + solid.max((0, 1))) / 2; scale = width / (np.linalg.norm(solid.max((0, 1)) - solid.min((0, 1))) * 1.02)
    out = np.zeros((len(yaws), len(points), 10)); out[..., 9] = 1; dirs = around(count); terms = [basis(turned(dirs, y)) for y in yaws]
    for i, d in enumerate(dirs):
        u = np.cross(d, [1, 0, 0] if abs(d[0]) < .8 else [0, 1, 0]); u /= np.linalg.norm(u); axes = np.stack([u, np.cross(d, u)], 1); flat = lambda p: (p - middle) @ axes * scale + width / 2
        depth = raster.fill(flat(solid), (width, width), -(solid @ d))[3]; at = np.clip(flat(points).astype(int), 0, width - 1); lit = -(points @ d) <= depth[at[:, 1], at[:, 0]] + 2.5 / scale
        arrives = np.maximum(ways @ d, 0) * lit * 4 / count
        for k in range(len(yaws)): out[k, :, :9] += arrives[:, None] * terms[k][i]
    return out


def paints(colour, seed=0, most=6):
    """Group colours by hue and strength without their brightness; a group's brightness is free. (N,) labels."""
    from scipy.cluster.vq import kmeans2
    c = np.log(np.maximum(colour, 2e-3)); c = c - c.mean(1, keepdims=True); rng = np.random.default_rng(seed); few = c[rng.choice(len(c), min(len(c), 20000), False)]
    centre, _ = kmeans2(few, most, minit="++", seed=seed); return np.argmin(((c[:, None] - centre) ** 2).sum(2), 1)


def light_of(arrives, colour, facing, ok, seed=0, sample=12000):
    """One light for all pictures, turning with the camera: two pictures of one spot differ only in light, and spots of
    one paint differ mostly in light. `arrives` as from reach_of_light. Returns ten strengths; the first is 1."""
    views, n = ok.shape; pick = np.random.default_rng(seed).choice(n, min(sample, n), False); good = ok[:, pick] & (facing[:, pick] > .3); k, m = np.nonzero(good); logs = np.log(np.maximum(luminance(colour[k, pick[m]]), 2e-3)); T = arrives[k, pick[m]]
    if len(k) < 50: return np.r_[1., np.zeros(8), .3]
    group = np.empty(len(k), int); at = 0
    for v in range(views):
        if (k == v).any(): g = paints(np.asarray(colour[v][pick[m[k == v]]], float), seed); group[k == v] = g + at; at += g.max() + 1
    row = np.full((views, len(pick)), -1); row[k, m] = np.arange(len(k)); first, second = [np.zeros(0, int)], [np.zeros(0, int)]          # with one view there are no pairs, only the paint speaks
    for v in range(views):
        for o in range(v + 1, views): both = good[v] & good[o]; first.append(row[v][both]); second.append(row[o][both])
    first, second = np.concatenate(first), np.concatenate(second); x = np.r_[1., np.zeros(8), .3]; base = np.r_[np.full(len(first), 1.), np.full(len(k), .5)]; w = base
    for step in range(20):
        light = np.maximum(T @ x, .05); J = T / light[:, None]; now = np.log(light); left = logs - now
        mean = np.bincount(group, w[len(first):] * left, at) / np.maximum(np.bincount(group, w[len(first):], at), 1e-9); Jm = np.stack([np.bincount(group, w[len(first):] * c, at) for c in J.T], 1) / np.maximum(np.bincount(group, w[len(first):], at), 1e-9)[:, None]
        r = np.r_[left[first] - left[second], left - mean[group]]; A = np.concatenate([J[first] - J[second], J - Jm[group]])[:, 1:]; w = base / np.maximum(np.abs(r) / .06, 1) ** 1.5       # paint lines and cast shadows are outliers
        move = np.linalg.solve((A * w[:, None]).T @ A + np.eye(9) * 2e-3 * len(r), (A * w[:, None]).T @ r - 2e-3 * len(r) * (x[1:] - np.r_[np.zeros(8), .3])); x[1:] += move * min(1, .5 / max(np.abs(move).max(), 1e-9)); x[9] = max(x[9], 0)
        if np.abs(move).max() < 1e-3: break
    return x


def unlit(arrives, colour, ok, light):
    """Colours with that light divided out; the brightly lit spots keep their brightness."""
    shade = np.maximum(arrives @ light, .05); top = np.percentile(shade[ok], 90) if ok.any() else 1; return colour / np.maximum(shade / top, .15)[..., None].astype(np.float32)


def plain(colour):
    """The cloth's own colour: the middle of the largest group of like colours."""
    c = encode(np.clip(colour, 0, 1)) * 255; key = (c // 24).astype(int) @ [1, 32, 1024]; names, at, count = np.unique(key, return_inverse=True, return_counts=True)
    centre = np.median(c[at.ravel() == count.argmax()], 0); return np.median(colour[np.abs(c - centre).max(1) < 28], 0)


def alone(view):
    """The picture with the garment's own colours carried on over everything round it, so that no outline pulls."""
    y, x = ndimage.distance_transform_edt(~ndimage.binary_erosion(view["mask"], iterations=2), return_distances=False, return_indices=True); return view["rgb"][y, x]


def broadly(texels, values, have, size):
    """Values (N,) evened out over `size` metres on each piece, from the spots of `have` only."""
    s = max(size * texels.density, 1); near = lambda v: garment_meet.soften(v, s); m = texels.picture(have.astype(np.float32)); v = texels.picture(np.where(have, values, 0).astype(np.float32))
    return texels.by_piece(lambda i, v: near(v * i), v)[texels.on] / np.maximum(texels.by_piece(lambda i, m: near(m * i), m)[texels.on], 1e-3)


def paints_shown(texels, logs, face, late, gain, size):
    """(V, N) 0 to 1, how much each view counts at a spot. Shadows and glints lie elsewhere in each picture, the paint does
    not: where the views disagree, the one closest to one of the garment's own paints counts, seen where taking the light
    out changes little. `logs` (V, N, 3) log colours without light."""
    true = (face > .3) & ~late & (np.abs(np.log(np.maximum(gain, 1e-3))) < .15); k, m = np.nonzero(true)
    if len(m) < 1000: return np.ones(face.shape, np.float32)
    take = np.random.default_rng(0).choice(len(m), min(len(m), 60000), False); some = logs[k[take], m[take]]; group = garment_folds.paint_groups(np.exp(some)); own = np.stack([np.median(some[group == g], 0) for g in np.unique(group) if (group == g).mean() > .01])
    off = np.full(face.shape, np.inf, np.float32)
    for v in range(len(face)):
        have = face[v] > 0
        if have.any(): broad = np.stack([broadly(texels, logs[v][:, c], have, size) for c in range(3)], -1); off[v] = np.where(have, np.abs(broad[:, None] - own[None]).max(-1).min(1), np.inf)
    # Drawn-in cloth can show the right paint where a real view is in
    # shadow. Keep its discount in face, and compare only to observed paints.
    candidate = (face > .3 * np.where(late, ADDED, 1)) & (~late | (off < SHADOW))
    best = np.where(candidate, off, np.inf).min(0)
    best = np.where(np.isfinite(best), best, 0)
    return np.exp(-(np.maximum(np.where(np.isfinite(off), off, 0) - best, 0) / SHADOW) ** 2).astype(np.float32)


def seam_lift(texels, logs, gain, used, size):
    """Remove a local gain spike where the fitted cloth shadows a seam more than the drawing does."""
    # The contact line can cross the inside of a UV island. Estimate the low
    # end of nearby gains on this piece, leaving uniform lighting untouched.
    mean = broadly(texels, gain, used, size)
    spread = np.sqrt(np.maximum(broadly(texels, gain * gain, used, size) - mean * mean, 0))
    extra = np.maximum(gain - np.maximum(mean - 2 * spread, 0), 0)
    # Preserve ordinary grain and soften the correction over the bright band.
    # Cap it at the added brightness, so a drawn stripe keeps its own contrast.
    bright = logs - broadly(texels, logs, used, size)
    band = np.clip((bright - .05) / .1, 0, 1)
    return used * band * np.clip(bright, 0, extra)


def not_above(texels, result, used, gain, size):
    """Bring cloth that lost its light back to the brightness of its paint where taking the light out lifted it higher: light
    can only hide the paint. The paint's own brightness is that of its spots whose light was hardly changed."""
    group = np.zeros(len(result), int); group[used] = garment_folds.paint_groups(result[used]); logs = np.log(np.maximum(luminance(result), 1e-3)); lifted = np.log(np.maximum(gain, 1e-3)); over = np.zeros(len(result), np.float32)
    for g in np.unique(group[used]):
        mine = used & (group == g); true = mine & (np.abs(lifted) < .1)
        if true.sum() > .03 * mine.sum(): over[mine] = np.clip(broadly(texels, logs, mine, size)[mine] - np.median(logs[true]), 0, np.maximum(lifted[mine], 0))
    broad = broadly(texels, over, used, size / 2)
    rim = seam_lift(texels, logs - broad, lifted - broad, used, size)
    return (result * np.exp(-broad - rim)[:, None]).astype(np.float32)


def carry_on(texels, result, used, cloth):
    """Give spots no angle sees the colour of the cloth round them, from all sides, and the plain colour far from any."""
    grid, have = texels.picture(result), texels.picture(used.astype(np.float32)); total, mass = np.zeros_like(grid), np.zeros_like(have)
    for size, trust in ((.03, 1.), (.1, 1e-2), (.3, 1e-4)):
        s = size * texels.width * texels.density; near = texels.by_piece(lambda m, h: garment_meet.soften(h * m, s), have); mass += trust * near; total += trust * np.stack([texels.by_piece(lambda m, h, v: garment_meet.soften(v * h * m, s), have, grid[..., c]) for c in range(grid.shape[-1])], -1)
    result[~used] = ((total + 1e-7 * cloth) / (mass + 1e-7)[..., None])[texels.on][~used]


def carry_flat(texels, result, used, cloth, paints):
    """The same for flat colours: such a spot gets one of the `paints` (N, 3), the one most of the cloth round it has, never a mix."""
    logs, own = np.log(np.maximum(paints, 1e-3)), lambda v: np.abs(np.log(np.maximum(v, 1e-3))[:, None] - logs[None]).max(-1).argmin(1); each = np.eye(len(paints), dtype=np.float32)
    votes = each[own(result)]; carry_on(texels, votes, used, each[own(cloth[None])[0]]); result[~used] = paints[votes[~used].argmax(1)]


def put(values, inside):
    out = np.zeros((*inside.shape, *values.shape[1:]), np.float32); out[inside] = values; return out


def picture_at(rgb, xy):
    return np.stack([ndimage.map_coordinates(c, (xy - .5).T[::-1], order=1, mode="nearest") for c in np.moveaxis(decode(rgb / 255).astype(np.float32), 2, 0)], 1)


def angles(texels, logs, face, sees, pixel, lines=None):
    """Prefer a direct view of each patch, allowing seams to follow drawn boundaries."""
    row = np.full(texels.on.shape, -1); row[texels.on] = np.arange(len(texels.p)); picks = {}
    for piece, box in texels.boxes:
        m = texels.grid[box] == piece
        at = row[box][m]
        use = [k for k in range(len(sees)) if sees[k, at].mean() > .01]
        if not use: continue
        facing, visible, colour = [np.stack([put(v[k][at], m) for k in use]) for v in (face, sees, logs)]
        ink = None if lines is None else np.stack([put(lines[k][at], m) > 0 for k in use])
        picks[piece] = use, garment_meet.cut(m, facing, visible > .5, colour, texels.density * pixel, ink)
    return picks


def blend(texels, logs, sees, picks, pixel, claimed=()):
    """Colours along those choices: fine paint changes quickly from one view to the next, broad colour slowly."""
    result = np.zeros(texels.p.shape, np.float32)
    source = np.full(len(texels.p), 255, np.uint8)
    row = np.full(texels.on.shape, -1)
    row[texels.on] = np.arange(len(texels.p))
    near, far = [v / 3 * texels.density for v in (FINE * pixel, WIDE * texels.width)]
    for piece, box in texels.boxes:
        if piece not in picks:
            continue
        m = texels.grid[box] == piece
        at = row[box][m]
        use, pick = picks[piece]
        layers = ((k, put(logs[k][at], m), put(sees[k][at].astype(np.float32), m)) for k in use)
        colour, out = paint_join.combine(pick, layers, near, far, garment_meet.soften)
        result[at], source[at] = colour[m], out[m]
    # A small claimed detail may be smaller than one seam cell, or belong to
    # an angle too scarce for angles(). Keep its exact samples on both passes.
    for k, at in claimed:
        result[at] = np.exp(logs[k, at])
        source[at] = k
    return result, source


def bake(texels, views, scene, *, names=None, light=None, lines=None, claims=None, meet=True, folds=True):
    """Colours and folds of a garment from its views. `names` match pieces to their picture masks.
    `light` says how the pictures are lit: "smooth", "steps" (flat colours with hard shadow
    edges) or "none"; `lines` whether they have ink lines, which are taken out of the colour; left out, both are read from
    the pictures (`look`). `claims` a list of {view: its yaw, box: left, top, right, bottom in its pixels} where only that
    view may paint; `meet` moves the pictures a little so that their paint meets; `folds` reads the folds the mesh lacks.
    Returns a dict: colour (H, W, 3) 8 bit, normal (the same, a normal map, or None), ways (N, 3) those normals on the
    garment, folds (None, or `sure` 0 to 1, how much of the folds is more than chance, `seen_twice`, the share of the
    cloth where folds can be told from print, and `used`, false when they were too unsure and left out), unseen and source (H, W; the index of the leading view, 255 for none), lines (H, W; the ink lines as `garment_lines` carries them over, 255 where
    another view draws the line too, 128 where only one does), traced (how many lines were drawn, kept, the same as another, creases), plain, light, look, moved_px, seen_share."""
    if not views: raise ValueError("Give at least one picture of the garment")
    yaws = [v["yaw"] for v in views]; found = [seen(texels, v, scene, names=names) for v in views]; facing, ok = np.stack([f[1] for f in found]).astype(np.float32), np.stack([f[2] for f in found])
    look = garment_steps.kind(views); light = {True: "smooth", False: "none", None: "steps" if look["steps"] > .5 else "smooth"}.get(light, light); lines = look["lines"] > .5 if lines is None else bool(lines); ink, steps = None, None
    if light not in ("smooth", "steps", "none"): raise ValueError("light is smooth, steps or none")
    if lines:
        ink = look["ink"]; views = [v | {"rgb": garment_steps.without(v["rgb"], ndimage.binary_dilation(i, iterations=1), np.asarray(v["mask"], bool))} for v, i in zip(views, ink)]
    if light == "steps": views, steps = garment_steps.flatten(views, np.stack([f[0] for f in found]), ok & (facing > .3))
    colour = np.stack([picture_at(v["rgb"], xy) for v, (xy, _, _) in zip(views, found)])
    def under(name):
        """(V, N) where a mask of the pictures lies on the cloth."""
        out = np.zeros(ok.shape, bool)
        for k, v in enumerate(views): h, w = v["mask"].shape; x, y = np.clip(found[k][0].astype(int), 0, [w - 1, h - 1]).T; out[k] = np.broadcast_to(np.asarray(False if v.get(name) is None else v[name], bool), (h, w))[y, x]
        return out
    late, flipped = under("added"), under("mirrored")
    lamp, gain = None, np.ones(ok.shape, np.float32)
    if light == "smooth":
        used = np.unique(texels.corners); arrives = np.zeros((len(views), len(texels.points), 10), np.float32); arrives[:, used] = reach_of_light(texels.points[used], texels.ways[used], scene, yaws)
        arrives = np.stack([texels.take(a) for a in arrives]).astype(np.float32); arrives[..., [1, 4, 6]] *= np.where(flipped, -1, 1)[..., None]; lamp = light_of(arrives, colour, facing, ok & ~late); gain = unlit(arrives, np.ones((*ok.shape, 1), np.float32), ok & ~late, lamp)[..., 0]
    logs = np.log(np.maximum(colour * gain[..., None], 1e-3)); even = np.stack([v["camera"].facing(texels.p, texels.even) for v in views]).astype(np.float32); face = np.minimum(even, facing + .3); face[:] = np.where(ok & (facing > LEAST), face, 0)
    face[late & (np.where(late, 0, face).max(0) > .3)] *= ADDED; sees = face > 0            # where nothing shows the cloth itself, one drawing is as good as the other
    pixel = 1 / np.median([v.get("scale", getattr(v["camera"], "scale", 600)) for v in views]); few = max(int(round(1.5 * pixel * texels.density)), 1); best = np.where(sees, facing, 0).max(0); flat = texels.picture((best < FLAT).astype(np.float32)) > 0
    flat = texels.by_piece(lambda m, v: ndimage.binary_dilation(ndimage.binary_opening(v & m, iterations=few), iterations=2 * few) & v, flat)[texels.on] > 0; sees[:, flat] = False; face[:, flat] = 0
    claimed = []
    for c in claims or ():
        k = yaws.index(c["view"]); x0, y0, x1, y1 = c["box"]; xy = found[k][0]; mine = ok[k] & (xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1); sees[:, mine] = False; sees[k, mine] = True; face[:, mine] = 0; face[k, mine] = 1
        claimed.append((k, np.flatnonzero(mine)))
    moved, places = {}, [xy for xy, _, _ in found]
    if meet and len(views) > 1:
        # Pad the alignment input at bottom/right so camera coordinates stay put.
        height, width = np.max([v["mask"].shape for v in views], axis=0)
        pictures = np.empty((len(views), height, width, 3), np.float32)
        for k, v in enumerate(views):
            h, w = v["mask"].shape
            image = alone(v)
            if (h, w) != (height, width):
                image = np.pad(image, ((0, height-h), (0, width-w), (0, 0)), mode="edge")
            pictures[k] = np.log(np.maximum(decode(image / 255), 1e-3))
        slip = garment_meet.meet(pictures, np.stack([xy for xy, _, _ in found]), np.clip(face * 2, 0, 1) ** 2, np.log(gain))
        for k, v in enumerate(views):
            xy = found[k][0]; spot = xy + np.stack([ndimage.map_coordinates(slip[k][..., c], (xy - .5).T[::-1], order=1, mode="nearest") for c in (0, 1)], 1); h, w = v["mask"].shape; x, y = np.clip(spot.astype(int), 0, [w - 1, h - 1]).T; places[k] = spot
            for view, at in claimed:
                if view == k:
                    spot[at] = xy[at]
                    x[at], y[at] = xy[at].astype(int).T
            if v.get("added") is not None:
                late[k] = np.broadcast_to(v["added"], (h, w))[y, x]
            logs[k] = np.log(np.maximum(picture_at(v["rgb"], spot) * gain[k][:, None], 1e-3)); lost = np.zeros(len(x), bool)
            for rows, on in fields(texels, v, names): lost[rows] = ~ndimage.binary_erosion(on, iterations=2)[y[rows], x[rows]]
            sees[k] &= ~lost; face[k][lost] = 0; moved[str(yaws[k])] = np.percentile(np.linalg.norm((spot - xy)[sees[k]], axis=1), [50, 95]).round(1).tolist() if sees[k].any() else None
    if light == "smooth" and len(views) > 1: face = face * paints_shown(texels, logs, face, late, gain, SPREAD * texels.width)
    drawn = None if ink is None else np.stack([ndimage.binary_dilation(i, iterations=1)[tuple(np.clip(found[k][0].astype(int), 0, np.array(i.shape)[::-1] - 1).T[::-1])] & ok[k] for k, i in enumerate(ink)])
    picks = angles(texels, logs, face, sees, pixel, drawn); result, source = blend(texels, logs, sees, picks, pixel, claimed); used = source < 255; ways, normal, shade, sure = None, None, None, None
    # Reconstructed cloth can fill a hidden area, but must not establish a paint
    # group or count as evidence for a fold.
    observed = used & ~late[np.minimum(source, len(views) - 1), np.arange(len(source))]
    if light == "smooth" and folds and observed.any():
        rims = np.stack([np.clip(ndimage.map_coordinates(ndimage.distance_transform_edt(v["mask"]), (xy - .5).T[::-1], order=1, mode="nearest") / 12, 0, 1) for v, (xy, _, _) in zip(views, found)]).astype(np.float32)      # close to an outline the light is that of the edge
        group = np.zeros(len(result), int); group[observed] = garment_folds.paint_groups(result[observed]); rest = np.log(np.maximum(luminance(np.exp(logs)), 1e-3)).astype(np.float32)
        kept = dict(light=lamp, rest=rest, weight=np.where(sees & (face > .3) & ~late, face * rims ** 2, 0), turn=np.stack([turned(np.eye(3), y).T for y in yaws]), flipped=flipped, group=group); normal, ways, shade, sure = garment_folds.folds(texels, kept, pixel); sure = {k: round(v, 3) for k, v in sure.items()} | {"used": sure["sure"] >= garment_folds.SURE}
        if not sure["used"]: normal, ways, shade = None, None, np.zeros_like(shade)
        logs = logs - np.clip(shade, -.7, .4)[..., None]; result = blend(texels, logs, sees, picks, pixel, claimed)[0]       # what the folds explain is light, not paint
    if light == "smooth" and observed.any(): result = not_above(texels, result, observed, gain[np.minimum(source, len(views) - 1), np.arange(len(source))], SPREAD * texels.width)
    shown = used & ~observed; true = observed; cloth = plain(result[true if true.mean() > .05 else used]) if used.any() else np.full(3, .5)
    if light == "smooth" and shown.any():         # no picture shows this cloth itself, so its broad shading says nothing
        s = LINES * pixel * texels.density; near = lambda v: garment_meet.soften(v, s); have, grid, mine = (texels.picture(v) for v in (used.astype(np.float32), np.log(np.maximum(result, 1e-3)), shown.astype(np.float32)))
        mass = texels.by_piece(lambda m, a: near(a * m), have); broad = np.stack([texels.by_piece(lambda m, a, v: near(a * v * m), have, grid[..., c]) for c in range(3)], -1)[texels.on] / np.maximum(mass[texels.on], 1e-3)[:, None]; part = (texels.by_piece(lambda m, v: near(v * m), mine)[texels.on] / np.maximum(mass[texels.on], 1e-3))[:, None]
        part = np.clip(part, 0, 1) * used[:, None]; result = np.where(used[:, None], result * np.exp(part * (np.log(np.maximum(cloth, 1e-3)) - broad)), result).astype(np.float32)
    if steps and steps["base"]: carry_flat(texels, result, used, cloth, decode(np.array([g["colour"] for g in steps["base"][:8]]) / 255).astype(np.float32))
    else: carry_on(texels, result, used, cloth)
    h, w = texels.on.shape; out = np.empty((h, w, 3), np.float32); out[:] = cloth; out[texels.on] = result; far, near = ndimage.distance_transform_edt(~texels.on, return_indices=True); edge = (far > 0) & (far < 16); out[edge] = out[near[0][edge], near[1][edge]]
    lead = np.full((h, w), 255, np.uint8); lead[texels.on] = source; unseen = np.zeros((h, w), bool); unseen[texels.on] = ~used
    marks, traced = None, None
    if ink is not None: marks = np.zeros((h, w), np.uint8); marks[texels.on], traced = garment_lines.on_cloth(texels, views, ink, np.stack(places), facing, ok, sees, source, pixel, [covers(texels, v, scene) for v in views])
    return dict(folds=sure, look={a: b for a, b in look.items() if a != "ink"} | {"light": light, "ink_lines": lines}, steps=steps, lines=marks, traced=traced, colour=np.uint8(np.clip(np.rint(encode(np.clip(out, 0, 1)) * 255), 0, 255)), unseen=unseen, source=lead, plain=cloth, light=lamp, moved_px=moved, normal=normal, ways=ways, seen_share=float(used.mean()))

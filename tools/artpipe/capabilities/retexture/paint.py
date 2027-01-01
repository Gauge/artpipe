"""Views of a model, and the way back from drawn views to its texture. NumPy and SciPy on the processor."""
import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import raster
from .mesh import to_linear, to_srgb, unit

THREADS = -1                # for the search of nearest texels, -1 is all
GROUND = 236                # grey of an empty view
FACING = 0.18               # below this cosine a view sees a surface too steeply to paint it
SHARE = 6                   # how strongly the view that looks straight at a surface wins
EDGE = 5                    # pixels beside an outline over which a view fades out


class Surface:
    """All triangles of a model with their place on the target pictures (atlases)."""

    def __init__(self, model, sizes, *, atlas_indices=None):
        parts = [p for p in model.parts if p.atlas >= 0]
        self.parts, self.sizes = parts, sizes
        self.atlas_indices = tuple(range(len(sizes))) if atlas_indices is None else tuple(atlas_indices)
        self.pos = np.concatenate([p.pos[p.tris] for p in parts]).astype(np.float32)
        self.normal = np.concatenate([p.normal[p.tris] for p in parts])
        self.uv = np.concatenate([p.corner_uv for p in parts]).astype(np.float32)
        self.atlas = np.concatenate([np.full(len(p.tris), p.atlas) for p in parts])
        self.part = np.concatenate([np.full(len(p.tris), i) for i, p in enumerate(parts)])
        flat = np.cross(self.pos[:, 1] - self.pos[:, 0], self.pos[:, 2] - self.pos[:, 0])
        self.flat = unit(flat)
        self.extent = float(np.ptp(self.pos.reshape(-1, 3), axis=0).max())
        rows = []
        self.shared = []                # share of painted texels used by more than one triangle, per atlas
        for a in self.atlas_indices:
            w, h = sizes[a]
            ids = np.flatnonzero(self.atlas == a)
            face, bary, hits = raster.fill(self.uv[ids] * [w, h], (w, h))
            y, x = np.nonzero(face >= 0)
            b, f = bary[y, x], ids[face[y, x]]
            self.shared.append(float((hits[y, x] > 1).mean()) if len(y) else 0.0)
            rows.append((np.full(len(y), a), y, x, f, b))
        self.a, self.y, self.x, self.f, bary = (np.concatenate(c) for c in zip(*rows))
        self.bary = bary[..., None]
        self.p = (self.pos[self.f] * self.bary).sum(1)
        self.n = unit((self.normal[self.f] * self.bary).sum(1))

    def camera(self, yaw, pitch, size, faces=None, margin=0.06, points=None):
        pts = points if points is not None else self.pos if faces is None else self.pos[faces]
        return raster.Camera(yaw, pitch, pts.reshape(-1, 3), size, margin)

    def look(self, cam):
        """(face or -1, barycentric, depth) of a camera's pixels."""
        x, y, z = cam.project(self.pos)
        face, bary, _, near = raster.fill(np.stack((x, y), -1), (cam.size, cam.size), z)
        return face, bary, near

    def pictures(self, colours, unpainted=None):
        """Texel colours (N, 3) as one RGB uint8 picture per atlas, with the empty space filled from the nearest texel."""
        out = []
        for a in self.atlas_indices:
            w, h = self.sizes[a]
            m = self.a == a
            img, full = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), bool)
            img[self.y[m], self.x[m]] = np.clip(np.rint(colours[m]), 0, 255)
            full[self.y[m], self.x[m]] = True
            if full.any():
                iy, ix = ndimage.distance_transform_edt(~full, return_distances=False, return_indices=True)
                img = img[iy, ix]
            out.append(img)
        return out


def view(surface, cam, pictures=None, shade=0.0, over=2):
    """RGB uint8 picture from a camera. Without pictures the model is plain clay. `shade` darkens slopes."""
    big = raster.Camera.__new__(raster.Camera)
    big.__dict__.update(cam.__dict__, size=cam.size * over, scale=cam.scale * over)
    face, bary, _ = surface.look(big)
    seen = face >= 0
    f, b = face[seen], bary[seen][..., None]
    rgb = np.full((len(f), 3), 205.0, np.float32)
    if pictures is not None:
        uv = (surface.uv[f] * b).sum(1)
        for a, img in enumerate(pictures):
            m = surface.atlas[f] == a
            h, w = img.shape[:2]
            rgb[m] = raster.sample(img[..., :3].astype(np.float32), uv[m, 0] * w, uv[m, 1] * h, wrap=True)
    if shade:
        n = unit((surface.normal[f] * b).sum(1))
        light = unit(cam.back + 0.45 * cam.up - 0.3 * cam.right)
        rgb *= (1 - shade + shade * np.clip(np.abs(n @ light), 0, 1))[:, None]
    out = np.full((*face.shape, 3), GROUND, np.float32)
    out[seen] = rgb
    return np.clip(np.rint(cv2.resize(out, (cam.size, cam.size), interpolation=cv2.INTER_AREA)), 0, 255).astype(np.uint8)


def backdrop(tile, outside):
    """True where a drawn view shows its background: smooth, of the background's hue, and joined to a place where the
    model is known to be absent (`outside`)."""
    img = cv2.GaussianBlur(tile, (3, 3), 0)
    hue = img.astype(np.float32) - img.mean(-1, keepdims=True)
    sure = ndimage.binary_erosion(outside, iterations=6, border_value=1)
    if not sure.any():
        return np.zeros(outside.shape, bool)
    light = img.mean(-1)
    plain = (np.abs(hue - np.median(hue[sure], axis=0)).max(-1) < 9) & (light > 0.6 * np.median(img[sure]))
    # Neighbour comparisons alone can walk from grey to white on a smooth highlight.
    # Stay within one flood-fill step of the brightness range of the known background.
    low, high = np.percentile(light[sure], [2, 98])
    plain &= (light >= low - 3) & (light <= high + 3)
    full = np.pad(~plain, 1, constant_values=True).astype(np.uint8)
    for y, x in np.argwhere(sure[::8, ::8]) * 8:
        if not full[y + 1, x + 1]:
            cv2.floodFill(img, full, (int(x), int(y)), 0, (3, 3, 3), (3, 3, 3), 4 | (2 << 8) | cv2.FLOODFILL_MASK_ONLY)
    return full[1:-1, 1:-1] == 2


def project(surface, cam, img, texels=None, empty=None):
    """(colour (N, 3), weight (N,)) every texel gets from a drawn view. Weight 0: the view does not see it. `empty`
    marks pixels of the drawing that are background and give no paint."""
    face, _, near = surface.look(cam)
    seen = face >= 0
    px = 1 / cam.scale
    # A step in depth is an outline inside the model. A slope steeper than the facing limit counts as one too.
    hole = np.where(seen, near, near[seen].max() + surface.extent if seen.any() else 0)
    step = (ndimage.maximum_filter(hole, 3) - ndimage.minimum_filter(hole, 3)) > 8 * px
    solid = ~step & seen
    if empty is not None:
        solid &= ~ndimage.binary_dilation(empty, iterations=2)
    inside = ndimage.distance_transform_edt(solid)
    core = inside >= 2                  # colour within two pixels of an outline may belong to what lies behind
    if not core.any():
        core = seen
    iy, ix = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
    clean = img[iy, ix].astype(np.float32)
    pick = np.arange(len(surface.p)) if texels is None else np.flatnonzero(texels)
    x, y, z = cam.project(surface.p[pick])
    col, row = np.floor(x).astype(int), np.floor(y).astype(int)
    ok = (col >= 0) & (row >= 0) & (col < cam.size) & (row < cam.size)
    facing = np.minimum(surface.n[pick] @ cam.back, surface.flat[surface.f[pick]] @ cam.back)
    ok &= facing > FACING
    col, row = np.clip(col, 0, cam.size - 1), np.clip(row, 0, cam.size - 1)
    slack = px * (1.5 + 1.5 / np.maximum(facing, FACING))
    ok &= z <= near[row, col] + slack
    if texels is None and len(surface.parts) > 1:
        # A nearby rail or rim can pass the depth margin and the edge
        # filter can pull a sample from a different piece. Reject both.
        part = surface.part[surface.f[pick]]
        owner = np.where(seen, surface.part[face], -1)
        ok &= (owner[row, col] == part) & (owner[iy[row, col], ix[row, col]] == part)
    weight, colour = np.zeros(len(surface.p), np.float32), np.zeros((len(surface.p), 3), np.float32)
    keep = pick[ok]
    weight[keep] = facing[ok] ** SHARE * np.clip(inside[row, col][ok] / EDGE, 0.02, 1)
    if empty is not None:
        weight[keep[empty[row, col][ok]]] = 0
    colour[keep] = raster.sample(clean, x[ok], y[ok])
    return colour, weight


def bare(tile, grow=0):
    """True where a drawn view has the dull middle grey of unpainted clay, in patches rather than specks."""
    img = cv2.GaussianBlur(tile, (0, 0), 2).astype(np.float32)
    top, mean = img.max(-1), img.mean(-1)
    dye = (top - img.min(-1)) / np.maximum(top, 1)
    dull = (mean > 60) & ((dye < 0.17) & (mean < 160) | (dye < 0.06) & (mean < 225))     # shaded clay takes a warm tint
    dull = ndimage.binary_opening(dull, iterations=5)
    return ndimage.binary_dilation(dull, iterations=grow) if grow else dull


def spread(surface, colour, known, k=8, fill=None):
    """Colour for texels no view saw (or those in `fill`), from the nearest painted surface that faces a similar way."""
    todo = np.flatnonzero(~known if fill is None else fill)
    if not len(todo) or not known.any():
        return colour
    source = np.flatnonzero(known)
    if len(source) > 400_000:
        source = np.random.default_rng(0).choice(source, 400_000, replace=False)
    lean = surface.extent * 0.05
    key = lambda i: np.column_stack((surface.p[i], surface.n[i] * lean))  # noqa: E731
    dist, near = cKDTree(key(source)).query(key(todo), k=min(k, len(source)), workers=THREADS)
    dist, near = dist.reshape(len(todo), -1), near.reshape(len(todo), -1)
    w = 1 / np.maximum(dist, surface.extent * 1e-4) ** 2
    out = colour.copy()
    out[todo] = (colour[source[near]] * w[..., None]).sum(1) / w.sum(1)[:, None]
    return out


def match(views):
    """Even out the overall colour of the views: one factor per channel and view, fitted where two views overlap.
    `views` is [(colour, weight)] and is changed in place. Returns the factors."""
    n = len(views)
    rows, goal = [], []
    for i in range(n):
        for j in range(i + 1, n):
            both = (views[i][1] > 0.02) & (views[j][1] > 0.02)
            if both.sum() < 200:
                continue
            a, b = (to_linear(np.median(v[0][both], axis=0) / 255) for v in (views[i], views[j]))
            r = np.zeros(n)
            r[i], r[j] = 1, -1
            rows.append(r)
            goal.append(np.log(np.maximum(b, 1e-3)) - np.log(np.maximum(a, 1e-3)))
    if not rows:
        return np.ones((n, 3))
    A = np.vstack((np.array(rows), 0.3 * np.eye(n)))        # the second half keeps the factors near one
    B = np.vstack((np.array(goal), np.zeros((n, 3))))
    gain = np.exp(np.clip(np.linalg.lstsq(A, B, rcond=None)[0], -0.35, 0.35))
    for (colour, _), g in zip(views, gain):
        colour[:] = to_srgb(to_linear(colour / 255) * g) * 255
    return gain


def blend(views):
    total = sum(w for _, w in views)
    colour = sum(c * w[:, None] for c, w in views) / np.maximum(total, 1e-9)[:, None]
    return colour, total


def align(surface, cam, tile, reach=16):
    """Move a drawn view back over the model when it slid. Returns the view, its background and how well the two
    outlines overlap (0 to 1) before and after."""
    given = surface.look(cam)[0] >= 0
    empty = backdrop(tile, ~given)
    drawn = ~empty

    def fit(shift):
        moved = np.roll(drawn, shift, (0, 1))
        return float((moved & given).sum() / max(1, (moved | given).sum()))

    start = best = fit((0, 0))
    shift, step = (0, 0), reach // 2
    while step:
        scores = {at: fit(at) for at in ((shift[0] - step, shift[1]), (shift[0] + step, shift[1]),
                                         (shift[0], shift[1] - step), (shift[0], shift[1] + step))}
        at = max(scores, key=scores.get)
        if scores[at] > best + 0.0005:
            shift, best = at, scores[at]
        else:
            step //= 2
    row = {"outline_fit": round(best, 4), "before_shift": round(start, 4), "shift_px": [shift[1], shift[0]]}
    return np.roll(tile, shift, (0, 1)), np.roll(empty, shift, (0, 1)), row


def _blur_surface(points, width):
    """Blur a bounded grid in model space so UV cuts and texture packing cannot split the blend."""
    step = width / 64
    coords = ((points-points.min(0)) / step).T.astype(np.float32)
    cells = np.rint(coords).astype(np.int32)
    shape = tuple(cells.max(1)+1)
    index = np.ravel_multi_index(cells, shape)
    counts = np.bincount(index, minlength=np.prod(shape)).reshape(shape).astype(np.float32)
    weights = {}

    def soften(values, sigma):
        size = max(.7, sigma/step)
        if size not in weights:
            density = ndimage.gaussian_filter(counts, size, truncate=2.5, mode="constant")
            norm = ndimage.map_coordinates(density, coords, order=1, mode="nearest")
            weights[size] = np.maximum(norm, 1e-8)
        grid = np.bincount(index, values, minlength=counts.size).reshape(shape).astype(np.float32)
        smooth = ndimage.gaussian_filter(grid, size, truncate=2.5, mode="constant")
        return ndimage.map_coordinates(smooth, coords, order=1, mode="nearest") / weights[size]

    return soften


def joined(surface, views, pixels):
    """Soften the colour change over the visible overlap on each part separately."""
    import paint_join

    colour, total = blend(views)
    labels = surface.part[surface.f]
    for label in np.unique(labels):
        at = np.flatnonzero(labels == label)
        weight = np.stack([w[at] for _, w in views])
        common = (weight > 0).sum(0) > 1
        if not common.any():
            continue
        points = surface.p[at]
        width = float(np.ptp(points, axis=0).max())
        if width <= 0:
            continue
        pick = weight.argmax(0)
        # Recover facing from the sharp projection weights. Keep full strength
        # on plain overlap while fading back towards grazing angles.
        seen = np.minimum(1., weight ** (1 / SHARE) / .5)
        near = paint_join.FINE * surface.extent / (3*pixels)
        far = paint_join.WIDE * width / 3
        layers = ((i, np.log(np.maximum(to_linear(c[at] / 255), 1e-5)), seen[i])
                  for i, (c, _) in enumerate(views))
        shares = weight / np.maximum(total[at], 1e-9)
        joined_rgb, source = paint_join.combine(pick, layers, min(near, far), far,
                                                 _blur_surface(points, width), shares)
        valid = common & (source != 255)
        colour[at[valid]] = to_srgb(joined_rgb[valid]) * 255
    return colour, total


def base_tone(rgb, normals=None):
    """Recover a plain diffuse colour from a bounded sample of one material in sRGB."""
    import light_split

    linear = to_linear(rgb / 255)
    # Vote on chromaticity, so a dark stripe or a bright highlight cannot
    # become the whole lining. The darkest paints still get their own vote.
    chroma = linear / np.maximum(linear.sum(1, keepdims=True), 1e-6)
    bins = np.rint(chroma * 12).astype(int)
    keys, counts = np.unique(bins, axis=0, return_counts=True)
    keep = np.max(abs(chroma - keys[counts.argmax()] / 12), axis=1) <= .1
    plain = linear[keep]
    if normals is not None and len(plain) >= 50 and np.ptp(plain.mean(1)) > .02:
        n = normals[keep]
        light = light_split.estimate_light([(n, plain, np.ones(len(n)))])
        if (light["fit"]["r2"] or 0) > .55:
            # A single view cannot establish absolute exposure. Reference
            # the fitted diffuse light to its bright, non-specular end.
            shade = light_split.luminance(light_split.shade(n, light))
            level = np.percentile(shade, 95)
            if level > 1e-5:
                plain = plain * (level / np.maximum(shade, .15 * level))[:, None]
    return to_srgb(np.median(plain, axis=0)) * 255


def close_edges(surface, colour, seen, pixels):
    """Bridge narrow seams left by projection and background rejection on an otherwise painted face."""
    out, filled = colour.copy(), seen.copy()
    part = surface.part[surface.f]
    # The outline filter loses EDGE pixels per view. Use the normal as
    # well as distance so this cannot reach through a wall to its lining.
    reach = 2 * EDGE * surface.extent / (.88 * pixels)
    for label in np.unique(part[~seen]):
        mine = part == label
        source = np.flatnonzero(mine & seen)
        if not len(source):
            continue
        if len(source) > 400_000:
            source = np.random.default_rng(0).choice(source, 400_000, replace=False)

        def key(i):
            return np.column_stack((surface.p[i], surface.n[i] * reach * 1.5))

        tree = cKDTree(key(source))
        todo = np.flatnonzero(mine & ~seen)
        for start in range(0, len(todo), 65536):
            take = todo[start:start+65536]
            dist, near = tree.query(key(take), distance_upper_bound=reach, workers=THREADS)
            ok = np.isfinite(dist)
            out[take[ok]] = colour[source[near[ok]]]
            filled[take[ok]] = True
    return out, filled


def lining_mask(surface, seen):
    """Find the inward walls of a partly hidden cavity, even when a view sees its floor."""
    lining = np.zeros_like(seen)
    part = surface.part[surface.f]
    for label in np.unique(part[~seen]):
        mine = np.flatnonzero(part == label)
        # A face on a convex exterior supports the piece: its own surface
        # lies behind the face plane. A lining faces back into the piece.
        # Sample the surface rather than the vertices of finely cut trim.
        sample = surface.p[mine[np.linspace(0, len(mine)-1, min(len(mine), 256), dtype=int)]]
        # An overhanging lip can put a large area ahead of a foot whose
        # face still points out. Require it to face the centre as well.
        centre = sample.mean(0)
        margin = .02 * np.ptp(sample, axis=0).max()
        faces = np.flatnonzero(surface.part == label)
        inward = np.zeros(len(surface.pos), bool)
        for first in range(0, len(faces), 4096):
            f = faces[first:first+4096]
            n = surface.flat[f]
            plane = (n * surface.pos[f, 0]).sum(1) + margin
            inward[f] = (n @ centre > plane) & ((n @ sample.T > plane[:, None]).mean(1) >= .2)
        wall = inward[surface.f[mine]]
        hidden = ~seen[mine]
        # Without an identifiable cavity (for example an entirely hidden
        # insert), the only evidence for the lining is the missing paint.
        lining[mine] = wall if (wall & hidden).any() and (~hidden).any() else hidden
    return lining


def _plain_edge(surface, out, mine, seen, base):
    """Fade a small exposure difference into the base without carrying a stripe or shadow inside."""
    import paint_join

    source = np.flatnonzero(mine & seen)
    if not len(source):
        return
    if len(source) > 400_000:
        source = np.random.default_rng(0).choice(source, 400_000, replace=False)
    # Only plain samples already close to the recovered albedo can take
    # part. In particular a nearly black rim must never tint the lining.
    similar = np.linalg.norm(out[source]-base, axis=1) <= .25 * np.linalg.norm(base)
    source = source[similar]
    if not len(source):
        return
    width = paint_join.WIDE * np.ptp(surface.p[mine], axis=0).max()
    if width <= 0:
        return

    def key(i):
        return np.column_stack((surface.p[i], surface.n[i] * width))

    tree = cKDTree(key(source))
    todo = np.flatnonzero(mine & ~seen)
    for start in range(0, len(todo), 65536):
        take = todo[start:start+65536]
        dist, near = tree.query(key(take), k=4, distance_upper_bound=width, workers=THREADS)
        weight = np.maximum(1 - dist/width, 0) ** 2
        samples = out[source[np.minimum(near, len(source)-1)]]
        delta = ((samples-base) * weight[..., None]).sum(1) / np.maximum(weight.sum(1, keepdims=True), 1e-6)
        out[take] = base + delta * weight[:, :1]


def unseen(surface, colour, seen, fallback):
    """Give hidden texels the base paint of their material."""
    out = colour.copy()
    # Parts without a material have no evidence they share a paint.
    names = [p.material if p.material is not None else -1-i for i, p in enumerate(surface.parts)]
    part = surface.part[surface.f]
    material = np.asarray(names)[part]
    for name in np.unique(material[~seen]):
        mine = material == name
        source = np.flatnonzero(mine & seen)
        hidden = mine & ~seen
        candidates = source if len(source) else np.flatnonzero(hidden)
        sample = candidates[np.linspace(0, len(candidates)-1, min(2048, len(candidates)), dtype=int)]
        base = base_tone(colour[sample], surface.n[sample]) if len(source) else base_tone(fallback[sample, :3])
        out[hidden] = base
        for label in np.unique(part[hidden]):
            _plain_edge(surface, out, part == label, seen, base)
    return out

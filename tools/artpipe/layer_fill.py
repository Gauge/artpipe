"""CPU amodal completion for a LayerSet: estimate each layer's hidden extent and fill its hidden pixels.

Every filled pixel is marked in the layer's `completed` mask; visible pixels are never touched.

Extent (`extent=`): `given` keeps the layer's alpha as the amodal shape (a model or the caller supplied it);
`hull` adds the part of the layer's convex hull that is covered by layers above; `background` makes a
background-role layer cover the whole canvas. Colour (`method=`):

- `nearest`: each hidden pixel takes the colour of the nearest visible pixel of the layer. Exact for flat
  fills and cel bands that continue under the occluder; it smears gradients and texture into rays.
- `pushpull`: pull visible colours up a mip pyramid and push them back into the hole (smooth, blurs).
- `telea`, `ns`: OpenCV inpainting (Telea fast marching, Navier-Stokes) from the visible pixels.
- `smooth`: like `pushpull` without its blocks. Colours run into each other across the hole, so it never draws
  a wedge, a streak or the outline of what stood there.
- `auto`: `nearest` when the layer's visible pixels use few colours (flat, cel, line art, pixel art),
  else `smooth`.

`rim` skips the layer's own pixels that close to the hole as colour sources: a cut from a flat picture leaves
traces of the occluder there, and every CPU method would carry them deep into the hole. `reach` keeps guessed
hidden shape within that many pixels of the layer's visible part (background-role layers keep all of it).
"""

from __future__ import annotations

METHODS = ("auto", "nearest", "pushpull", "smooth", "telea", "ns")
EXTENTS = ("given", "hull", "background")
REF_SIDE = 1024.0        # longer canvas side (px) where RIM keeps its 4-px value
FLAT_COLOURS = 24        # visible colours (5-bit bins) at or below which `auto` treats a layer as flat
RIM = 4                  # px at REF_SIDE next to the hole that still carry the occluder's edge colour
WRAP = (0.04, 0.47)      # disc radius as a share of the longer side, and the subject's share of it along the shared edge:
#                          below, the other layer lies round the subject. A straight edge has half, an object in front more
NEARER = 0.03            # of the depth range: a smaller step at the shared edge does not tell front from behind
INSIDE = 0.005           # of the longer side: how far from that edge, in both, the depth is read
REACH = 1 / 30           # default reach as a share of the longer canvas side (40 px at 1216)


def _nearest(rgb, known, hole):
    import numpy as np
    from scipy import ndimage

    out = rgb.copy()
    if not known.any():
        return out
    _, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
    out[hole] = rgb[iy[hole], ix[hole]]
    return out


def _pushpull(rgb, known, hole):
    import numpy as np

    levels = []
    c = rgb.astype(np.float64) * known[..., None]
    w = known.astype(np.float64)
    while min(w.shape) > 1:
        levels.append((c, w))
        h2, w2 = (w.shape[0] + 1) // 2, (w.shape[1] + 1) // 2
        pc = np.zeros((h2 * 2, w2 * 2, 3))
        pw = np.zeros((h2 * 2, w2 * 2))
        pc[:c.shape[0], :c.shape[1]] = c
        pw[:w.shape[0], :w.shape[1]] = w
        c = pc.reshape(h2, 2, w2, 2, 3).sum(axis=(1, 3))
        w = pw.reshape(h2, 2, w2, 2).sum(axis=(1, 3))
        if (w > 0).all():
            break
    est = c / np.maximum(w[..., None], 1e-12)
    for lc, lw in reversed(levels):
        up = np.repeat(np.repeat(est, 2, 0), 2, 1)[:lw.shape[0], :lw.shape[1]]
        mine = lc / np.maximum(lw[..., None], 1e-12)
        wt = np.clip(lw, 0, 1)[..., None]
        est = mine * wt + up * (1 - wt)
    out = rgb.copy()
    out[hole] = np.clip(np.rint(est[hole]), 0, 255).astype(np.uint8)
    return out


def _smooth(rgb, known, hole):
    import cv2
    import numpy as np

    c, w = rgb.astype(np.float32) * known[..., None], known.astype(np.float32)
    levels = []
    while min(w.shape) > 2 and not (w > 0).all():
        levels.append((c, w))
        c, w = cv2.pyrDown(c), cv2.pyrDown(w)
        gain = np.minimum(1, w * 2) / np.maximum(w, 1e-9)       # a half-known pixel already counts as known
        c, w = c * gain[..., None], w * gain
    if not (w > 0).all():
        c, w = c + (w <= 0)[..., None] * (c.sum((0, 1)) / max(float(w.sum()), 1e-9)), np.where(w > 0, w, 1)
    est = c / w[..., None]
    for c, w in reversed(levels):
        est = c + (1 - w)[..., None] * cv2.pyrUp(est, dstsize=(w.shape[1], w.shape[0]))
    out = rgb.copy()
    out[hole] = np.clip(np.rint(est[hole]), 0, 255).astype(np.uint8)
    return out


def sources(known, hole, rim=None):
    """`known` without the pixels within `rim` px of `hole` (scaled with canvas size when omitted), or all
    of `known` when that leaves under a tenth of it (a thin layer)."""
    from scipy import ndimage

    eff_rim = max(RIM, round(RIM * max(known.shape) / REF_SIDE)) if rim is None else rim
    if eff_rim <= 0 or not hole.any():
        return known
    inner = known & (ndimage.distance_transform_edt(~hole) > eff_rim)
    return inner if inner.sum() >= 0.1 * known.sum() else known


def _opencv(rgb, known, hole, flag):
    import cv2
    import numpy as np

    mask = (~known).astype(np.uint8) * 255
    filled = cv2.inpaint(np.ascontiguousarray(rgb), mask, 3, flag)
    out = rgb.copy()
    out[hole] = filled[hole]
    return out


def is_flat(rgb, known) -> bool:
    import numpy as np

    px = rgb[known] >> 3
    if not len(px):
        return True
    codes, counts = np.unique((px[:, 0].astype(np.int32) << 10) | (px[:, 1].astype(np.int32) << 5) | px[:, 2],
                              return_counts=True)
    major = counts >= max(4, 0.002 * len(px))   # ignore anti-aliasing ramps
    return int(major.sum()) <= FLAT_COLOURS


def fill_pixels(rgb, known, hole, method="auto"):
    """Fill `hole` in an (H, W, 3) uint8 image from the `known` pixels. Returns (rgb, method used)."""
    import cv2

    if method not in METHODS:
        raise ValueError(f"fill method must be one of {METHODS}")
    if method == "auto":
        method = "nearest" if is_flat(rgb, known) else "smooth"
    if method == "nearest":
        return _nearest(rgb, known, hole), method
    if method == "pushpull":
        return _pushpull(rgb, known, hole), method
    if method == "smooth":
        return _smooth(rgb, known, hole), method
    return _opencv(rgb, known, hole, cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS), method


def around(layers, subject):
    """Names of layers stacked above the layers `subject` that lie round them, like the ground round a shoe. Such a
    layer hides nothing of the subject, whatever its place in the stack."""
    import cv2
    import numpy as np

    found, r = set(), max(3, round(max(layers.width, layers.height) * WRAP[0]))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(np.float32)
    under = np.zeros((layers.height, layers.width), bool)
    pending = np.zeros_like(under)
    last_z = None
    has_under = False
    for la in layers.ordered():
        if last_z is not None and la.z > last_z:
            under |= pending
            pending[:] = False
            has_under = has_under or bool(under.any())
        last_z = la.z
        if la.name in subject:
            pending |= la.alpha >= 128
            continue
        if la.role in ("background", "shadow") or la.blend != "normal" or not la.visible or not has_under:
            continue
        front = la.alpha >= 128
        shown = under & ~front
        edge = shown & (cv2.dilate(front.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        a, b = (cv2.filter2D(m.astype(np.float32), -1, disk / disk.sum(), borderType=cv2.BORDER_CONSTANT)[edge] for m in (shown, front))
        both = a + b > 0.9                              # elsewhere a third thing takes part of the disc
        if both.sum() >= r and float((a / (a + b))[both].mean()) < WRAP[1]:
            found.add(la.name)
    return found


def hiders(layers, subject, depth):
    """(front, unclear): bool masks of the layers stacked above `subject` that can hide part of it. `depth` (H, W; more is
    nearer) decides along the edge they share, and each pixel follows the edge nearest to it: a basket hides the animal
    in it at its front rim, not at the wall behind the animal."""
    import numpy as np
    from scipy import ndimage

    front, unclear = (np.zeros((layers.height, layers.width), bool) for _ in range(2))
    k = max(2, round(max(front.shape) * INSIDE))
    calm = ndimage.gaussian_filter(np.asarray(depth, np.float32), k / 3)

    def inner(mask):
        """The depth `k` px inside `mask`, for every pixel from the nearest such place, and how far that is."""
        core = ndimage.distance_transform_edt(np.pad(mask, 1, constant_values=True))[1:-1, 1:-1] > k
        if not core.any():
            return None
        far, at = ndimage.distance_transform_edt(~core, return_indices=True)
        return calm[tuple(at)], far

    under = np.zeros_like(front)
    pending = np.zeros_like(front)
    last_z = None
    has_under = False
    for la in layers.ordered():
        if last_z is not None and la.z > last_z:
            under |= pending
            pending[:] = False
            has_under = has_under or bool(under.any())
        last_z = la.z
        if la.name in subject:
            if la.blend == "normal":
                pending |= la.alpha > 127
            continue
        if la.role in ("background", "shadow") or la.blend != "normal" or not la.visible or not has_under:
            continue
        over = la.alpha > 127
        shown = under & ~over
        one, two = inner(over), inner(shown)
        line = shown & ndimage.binary_dilation(over, iterations=k)
        if one is None or two is None:
            unclear |= over & bool(line.any())
            continue
        line &= (one[1] < 4 * k) & (two[1] < 4 * k)
        if not line.any():
            continue
        step = np.where(line, one[0] - two[0], 0)
        step = ndimage.uniform_filter(step, 4 * k + 1) / np.maximum(ndimage.uniform_filter(line.astype(np.float32), 4 * k + 1), 1e-6)
        at = ndimage.distance_transform_edt(~line, return_distances=False, return_indices=True)
        near = step[tuple(at)]
        front |= over & (near > NEARER)
        unclear |= over & (np.abs(near) <= NEARER)
    return front, unclear & ~front


def _covered_above(order, h, w, thresholds, without=()):
    """{layer: one bool mask per threshold} where the visible normal layers strictly above it, `without` the named ones, cover
    at least that much, in one pass from the front. Masks, not the light itself: that takes eight times the memory."""
    import numpy as np

    trans = np.ones((h, w), np.float64)
    out = {}
    i = len(order) - 1
    while i >= 0:
        z = order[i].z
        j = i
        while j >= 0 and order[j].z == z:
            out[order[j].name] = [trans <= 1.0 - threshold for threshold in thresholds]
            j -= 1
        for k in range(i, j, -1):
            other = order[k]
            if other.visible and other.blend == "normal" and other.name not in without:
                box = other.bbox()
                if box is not None:
                    x0, y0, x1, y1 = box
                    trans[y0:y1, x0:x1] *= 1.0 - other.alpha[y0:y1, x0:x1] / 255.0 * other.opacity
        i = j
    return out


def hidden_region(layers, layer, threshold=0.5, without=()):
    """Bool mask of pixels where the layers above, `without` the named ones, cover at least `threshold`."""
    import numpy as np

    trans = np.ones((layers.height, layers.width))
    for other in layers.ordered():
        if other.z > layer.z and other.visible and other.blend == "normal" and other.name not in without:
            box = other.bbox()
            if box is not None:
                x0, y0, x1, y1 = box
                trans[y0:y1, x0:x1] *= 1.0 - other.alpha[y0:y1, x0:x1] / 255.0 * other.opacity
    return trans <= 1.0 - threshold


def extend(layers, layer, extent, covered, reach=0):
    """The layer's amodal alpha under the chosen extent rule. `reach` > 0 keeps shape this function adds within
    that many px of the layer's own visible pixels; alpha the layer already has stays."""
    import numpy as np

    alpha = _extend(layers, layer, extent, covered)
    if reach > 0 and layer.role != "background":
        from scipy import ndimage

        own = (layer.alpha > 0) & ~covered
        if own.any():
            far = ndimage.distance_transform_edt(~own) > reach
            alpha = np.where(far, layer.alpha, alpha)
    return alpha


def _extend(layers, layer, extent, covered):
    import numpy as np

    alpha = layer.alpha.copy()
    if extent == "given":
        return alpha
    if extent == "background" or (extent == "hull" and layer.role == "background"):
        if layer.role == "background":
            alpha[covered] = 255
        return alpha
    from scipy.spatial import ConvexHull, QhullError
    from PIL import Image, ImageDraw

    ys, xs = np.nonzero(alpha >= 128)
    if len(xs) < 3:
        return alpha
    pts = np.stack([xs, ys], axis=1)
    poly = Image.new("L", (layers.width, layers.height), 0)
    try:
        hull = ConvexHull(pts)
        ImageDraw.Draw(poly).polygon([tuple(map(float, pts[v])) for v in hull.vertices], fill=255)
    except QhullError:
        # Collinear points (e.g. a 1-px mast or rope): exact 1D convex hull is the segment between endpoints.
        order = np.lexsort((pts[:, 1], pts[:, 0]))
        ImageDraw.Draw(poly).line([tuple(map(float, pts[order[0]])), tuple(map(float, pts[order[-1]]))], fill=255, width=1)
    inside = np.asarray(poly) > 0
    alpha[inside & covered & (alpha < 255)] = 255
    return alpha


def doubtful(layers, solid, unclear, reach):
    """[{"layer", "under", "boxes"}] where shape was left out because the depth does not tell front from behind.
    `solid`: the alpha of each subject layer as it was cut."""
    import layer_leftover

    rows = []
    for name, own in solid.items():
        shape = layers.get(name).copy()
        shape.rgba[..., 3] = own
        for la in layers.ordered():
            if la.z > shape.z and la.name not in solid and la.blend == "normal" and la.role != "shadow":
                boxes = layer_leftover.places((extend(layers, shape, "hull", unclear & (la.alpha > 127), reach) > 127) & (own == 0))
                if boxes:
                    rows.append({"layer": name, "under": la.name, "boxes": boxes})
    return rows


def fill_layers(layers, *, method="auto", extent="hull", names=None, threshold=0.5, mark_threshold=None,
                rim=None, reach=0, subject=(), beside=(), solid=None, hides=None, in_place=False):
    """Complete every normal layer's hidden pixels on a copy (or in place when `in_place=True`); returns (LayerSet, report).

    Pixels the layers above cover by `threshold` or more are refilled from the rest of the layer, within its
    amodal extent. A low threshold also replaces edge pixels whose colour is mixed with an upper layer (a cut
    from a flat picture). Only pixels covered by `mark_threshold` (default `threshold`) or more are recorded
    in `completed`. `rim` and `reach` (px, 0 off) are described above; a row's `cut_pixels` counts the guessed
    pixels `reach` left out. No shape is guessed for the layers `subject` under the layers `beside`
    (see `around`), or outside the mask `hides` (see `hiders`).
    """
    import numpy as np

    if extent not in EXTENTS:
        raise ValueError(f"extent must be one of {EXTENTS}")
    out = layers if in_place else layers.copy()
    order = out.ordered()
    limits = (threshold,) if mark_threshold is None else (threshold, mark_threshold)
    hidden = _covered_above(order, out.height, out.width, limits)
    hidden_beside = _covered_above(order, out.height, out.width, (threshold,), beside) if beside and subject else None
    rows = []
    for layer in order:
        if layer.blend != "normal" or (names is not None and layer.name not in names):
            continue
        covered, marked = hidden[layer.name][0], hidden[layer.name][-1]
        rule = "background" if layer.role == "background" else extent
        over = hidden_beside[layer.name][0] if hidden_beside is not None and layer.name in subject else covered
        if hides is not None and layer.name in subject:
            over = over & hides
        shape = layer
        if solid and layer.name in solid:                   # the body as it was cut, without the glow and shadow lent to it
            shape = layer.copy()
            shape.rgba[..., 3] = solid[layer.name]
        alpha = np.maximum(extend(out, shape, rule, over, reach), layer.alpha)
        hole = covered & (alpha > 0)
        known = (alpha > 0) & ~covered & (layer.alpha > 0)
        if not hole.any() or not known.any():
            continue
        cut = int((np.maximum(extend(out, shape, rule, over), layer.alpha) > 0).sum() - (alpha > 0).sum()) if reach > 0 else 0
        rgb, used = fill_pixels(layer.rgba[:, :, :3].copy(), sources(known, hole, rim), hole, method)
        layer.rgba[:, :, :3] = np.where(hole[..., None], rgb, layer.rgba[:, :, :3])
        layer.rgba[:, :, 3] = alpha
        done = (hole & marked) if layer.completed is None else (layer.completed | (hole & marked))
        layer.completed = done
        rows.append({"layer": layer.name, "method": used, "filled_pixels": int(hole.sum()),
                     "extent": rule, **({"cut_pixels": cut} if cut else {})})
    out.provenance.append({"edit": "fill", "method": method, "extent": extent, "layers": len(rows)})
    return out, {"layers": rows}


def strip_hidden(layers, *, keep_extent=True, threshold=0.5):
    """The visible-only input a decomposer starts from: hidden pixels lose their colour (and their alpha
    unless `keep_extent`). Used by the fill bench to hand a filler the truth's visible pixels."""
    import numpy as np

    out = layers.copy()
    hidden = out.hidden_masks(threshold)
    for layer in out.layers:
        if layer.blend != "normal":
            continue
        h = hidden[layer.name]
        layer.rgba[h, :3] = 0
        if not keep_extent:
            layer.rgba[h, 3] = 0
        layer.completed = np.zeros_like(h)
    return out


def subject_layers(ls):
    """Names of the layers that show the picture's subject: figures, their parts, and elements named like one."""
    from source_recipe import FIGURE

    return {la.name for la in ls.layers
            if la.role in ("figure", "part") or (la.role != "background" and "body" in la.name.split("_"))
            or (la.role != "background" and FIGURE.search(la.name.replace("_", " ")))}


def scene_layers(ls):
    """Layers that stay when the subject goes, bottom first; its shadow is no scene."""
    subject = subject_layers(ls)
    return [la for la in ls.ordered() if la.blend == "normal" and la.role != "shadow" and la.name not in subject]


def subject_cover(ls):
    """bool (H, W): where the subject shows, scene layers in front of it left out."""
    import numpy as np

    subject, cover = subject_layers(ls), np.zeros((ls.height, ls.width), bool)
    for la in ls.ordered():
        if la.blend == "normal" and la.role != "shadow":
            cover = cover | (la.alpha > 127) if la.name in subject else cover & (la.alpha <= 127)
    return cover


def subject_words(ls):
    """What the subject is called, for a model that is told to take it away."""
    from source_recipe import layer_word

    figures = [layer_word(la.name) for la in ls.ordered() if la.name in subject_layers(ls) and la.role != "part"]
    return list(dict.fromkeys(w for w in figures if w)) or ["figure"]


def scene_view(ls, scene):
    """RGB of the scene alone, as the layers will show it once the subject and its shadow are gone."""
    from copy import copy
    import numpy as np

    names = {la.name for la in scene}
    sub = copy(ls)
    sub.layers = [copy(la) for la in ls.layers]
    for la in sub.layers:
        la.visible = la.name in names
    rgba = np.asarray(sub.composite()).astype(np.float64)
    a = rgba[..., 3:4] / 255.0
    return np.rint(rgba[..., :3] * a + 128.0 * (1 - a)).astype(np.uint8)


def picture_view(ls, scene, source):
    """The picture as the model sees it: itself, and the scene layers alone where a separated shadow lies."""
    import numpy as np

    shaded = [la for la in ls.layers if la.blend != "normal" or la.role == "shadow"]
    src = np.asarray(source)[..., :3]
    if not shaded:
        return src
    dark = np.logical_or.reduce([la.alpha > 0 for la in shaded])
    return np.where(dark[..., None], scene_view(ls, scene), src)



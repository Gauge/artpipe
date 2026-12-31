"""Per-layer cleanup for a decomposed LayerSet: edge colour unmixing, specks, colour bleed, exact pixels at rest.

A layer cut from a flat picture with a soft mask carries the picture's colour at its edge, which already
contains whatever was behind it: a halo once the layer moves or sits on another backdrop. With the draw
order known, the true edge colour is solvable. At an edge pixel the source is

    C = offset + gain * (a * F + (1 - a) * B)

where `offset` and `gain` are the per-channel affine map of the layers above (Normal layers mix their
colour in, Multiply layers scale) and `B` is the composite of the layers below (completed pixels included). `unmix_edges` solves F there, layer by layer
from the back, where the pixel is visible enough to be well conditioned; faint visible pixels take the
nearest solved colour and hidden ones keep theirs. A mask that is too large is fixed by matting. `move_specks` hands small islands to the layer they sit on so
the composite stays the same. `clean` runs both, fills colour under transparent edge pixels and reports what changed.
"""

from __future__ import annotations

FRINGE_DE = 3.0         # CIEDE2000 below which an edge pixel is the backdrop, not the layer
FRINGE_ALPHA = 0.75     # only pixels this transparent or more can be fringe
MIN_VISIBLE = 0.5       # share left visible by the layers above; below it the pixel is hidden and filled
MIN_ALPHA = 0.0         # edge alpha below which the colour is not solved (faint pixels barely show, so solve all)
SHOWS = 2 / 255         # share of a pixel a layer must give the composite to count as visible there
PLATE_HOLE = 0.6        # plate-edge recovery: a pixel below this share of its 3x3 median alpha is a pinhole, kept as it was
PLATE_PALE = 0.15       # ... an outline pixel this much lighter (encoded luminance) than the layer's nearest core is pale;
                        # a change that makes a pale pixel is not taken
PLATE_MIN_GAIN = 0.1    # ... a layer whose pale outline pixels drop by less than this share keeps its old edges


def recover_foreground(source, alpha, *, plate=None, blend_space="srgb", regularize=False):
    """Recover straight RGBA from a flat source and a separate alpha in [0, 1].

    An aligned plate supplies B in C = aF + (1 - a)B. Without one, extend the
    nearest opaque source pixel whose recovered alpha is zero into the edge.
    Pixels whose source is already transparent keep their straight RGB.
    """
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    from checks.colour import linear_to_srgb, srgb_to_linear

    source = np.asarray(source)
    rgb = source[..., :3]
    a = np.rint(np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    if a.shape != rgb.shape[:2] or (plate is not None and plate.shape[:2] != a.shape):
        raise ValueError("foreground source, alpha and plate must share a canvas")
    if blend_space not in ("srgb", "linear"):
        raise ValueError("blend_space must be srgb or linear")
    rgba = np.dstack((rgb, a))
    rgba[a == 0, :3] = 0
    opaque_source = source[..., 3] == 255 if source.shape[-1] == 4 else np.ones_like(a, dtype=bool)
    edge = (a > 0) & (a < 255) & opaque_source
    facts = {"background": "unused", "clipped_pixels": 0}
    if plate is not None:
        # Counts only within the supplied raster. Changes outside alpha can
        # include a glow or an unrelated difference between source and plate.
        outside = (a == 0) & opaque_source
        facts["plate_delta_outside_alpha_pixels"] = int(np.any(rgb[outside] != plate[outside, :3], axis=1).sum())
    if not edge.any():
        return rgba, facts
    if plate is not None:
        b = plate[..., :3][edge]
        method = "plate"
        c = rgb[edge]
        if blend_space == "linear":
            c = srgb_to_linear(c, scale="byte")
            b = srgb_to_linear(b, scale="byte")
        else:
            c, b = c / 255.0, b / 255.0
        opacity = a[edge, None] / 255.0
        f = (c - (1 - opacity) * b) / opacity
        clipped = np.any((f < -1e-6) | (f > 1 + 1e-6), axis=1)
        f = np.clip(f, 0, 1)
    elif not regularize:
        known = (a == 0) & opaque_source
        if not known.any():
            facts["background"] = "unavailable"
            return rgba, facts
        indices = distance_transform_edt(~known, return_distances=False, return_indices=True)
        b = rgb[tuple(indices[:, edge])]
        method = "nearest"
        c = rgb[edge]
        if blend_space == "linear":
            c = srgb_to_linear(c, scale="byte")
            b = srgb_to_linear(b, scale="byte")
        else:
            c, b = c / 255.0, b / 255.0
        opacity = a[edge, None] / 255.0
        f = (c - (1 - opacity) * b) / opacity
        clipped = np.any((f < -1e-6) | (f > 1 + 1e-6), axis=1)
        f = np.clip(f, 0, 1)
    else:
        from scipy.ndimage import binary_erosion

        known = (a == 0) & opaque_source
        if not known.any():
            facts["background"] = "unavailable"
            return rgba, facts
        # Erode the background mask by 1 px when possible so faint edge tails do not contaminate B.
        bg_core = binary_erosion(known, iterations=1)
        bg_src = bg_core if bg_core.any() else known
        indices = distance_transform_edt(~bg_src, return_distances=False, return_indices=True)
        b = rgb[tuple(indices[:, edge])]
        method = "nearest_regularized"
        fg_known = (a >= 245) & opaque_source
        if not fg_known.any():
            fg_known = (a >= max(1, int(a.max() * 0.8))) & opaque_source
        f_dist, f_idx = distance_transform_edt(~fg_known, return_distances=True, return_indices=True)
        f0 = rgb[tuple(f_idx[:, edge])]
        c = rgb[edge]
        if blend_space == "linear":
            c = srgb_to_linear(c, scale="byte")
            b = srgb_to_linear(b, scale="byte")
            f0 = srgb_to_linear(f0, scale="byte")
        else:
            c, b, f0 = c / 255.0, b / 255.0, f0 / 255.0
        opacity = a[edge, None] / 255.0
        f_raw = (c - (1 - opacity) * b) / np.maximum(opacity, 1e-3)
        clipped = np.any((f_raw < -1e-6) | (f_raw > 1 + 1e-6), axis=1)
        # Tikhonov regularisation toward nearest solid foreground suppresses low-alpha and patterned-bg
        # colour spikes without pulling wide sheer regions toward a distant torso colour.
        f_near = np.exp(-f_dist[edge, None] / 18.0)
        over = np.maximum(0.0, -f_raw) + np.maximum(0.0, f_raw - 1.0)
        over2 = np.sum(over * over, axis=1, keepdims=True)
        lam_eff = 0.035 * (0.20 + 0.80 * f_near) + 2.0 * (0.25 + 0.75 * f_near) * over2
        f = (opacity * (c - (1 - opacity) * b) + lam_eff * f0) / (opacity * opacity + lam_eff)
        f = np.clip(f, 0, 1)
    rgba[edge, :3] = linear_to_srgb(f) if blend_space == "linear" else np.rint(f * 255).astype(np.uint8)
    facts.update(background=method, clipped_pixels=int(clipped.sum()))
    return rgba, facts


def front_colour(mixed, alpha, behind, behind_alpha=1.0):
    """The front's own colour (float, may leave 0..255 where nothing fits) at pixels that show it mixed with what is behind:
    `mixed = alpha * front + (1 - alpha) * behind_alpha * behind`. `alpha` and `behind_alpha` in 0..1, colours in 0..255.

    A picture's edge pixel holds both colours already. Laid down with its alpha as it is, it is mixed twice and the
    picture at rest changes: every step that gives an edge an alpha takes the colour from here."""
    import numpy as np

    a = np.asarray(alpha, dtype=np.float64)[..., None]
    under = np.asarray(behind, dtype=np.float64) * np.asarray(behind_alpha, dtype=np.float64)[..., None]
    return (np.asarray(mixed, dtype=np.float64) - (1.0 - a) * under) / np.maximum(a, 1e-9)


REST = 1        # levels of 255 a pixel at rest may differ


def rest_error(layers, source, where=None, *, opaque=True) -> dict:
    """The exact rest check: how far the composite of `layers` lies from `source`, a picture or another LayerSet.

    Both are laid over black and over white and compared in whole shown levels, so that colour and opacity count alike.
    A source without opacity asks for full coverage, unless `opaque` is false: then opacity is not compared, and that
    says so (`opacity: "not compared"`). Pixels outside `where` are not scored; they are counted in `unscored`, and a
    result with any of them is never `ok`. Sizes must be equal.

    Returns `max`, `over` (scored pixels past `REST`), `at` (their box or None), `unscored` and `ok`. Every step that
    returns layers must pass it with soft edges, too. Whether two layers claim one pixel is another question: see owners."""
    import numpy as np

    got = np.asarray(layers.composite())
    want = np.asarray(source.composite() if hasattr(source, "composite") else source)
    if want.ndim != 3 or want.shape[2] not in (3, 4) or want.dtype != np.uint8:
        raise ValueError("The rest check needs a picture as (height, width, 3 or 4) in 8 bit.")
    if want.shape[:2] != got.shape[:2]:
        raise ValueError(f"The picture is {want.shape[1]}x{want.shape[0]}, the layers are {got.shape[1]}x{got.shape[0]}: sizes must be equal.")
    compared = want.shape[2] == 4 or opaque
    if want.shape[2] == 3:
        want = np.dstack([want, np.full(want.shape[:2], 255, np.uint8) if opaque else got[..., 3]])

    if where is not None:
        where = np.asarray(where)
        if where.shape != got.shape[:2] or where.dtype != bool:
            raise ValueError("`where` must be a mask of true and false in the size of the picture.")

    def over(px, ground):
        a = px[..., 3:4] / 255.0
        return np.rint(px[..., :3] * a + ground * (1.0 - a))

    peak, count, bounds, unscored = 0, 0, None, 0
    for top in range(0, len(got), 128):                      # a strip at a time: the canvas may be large
        a, b = got[top:top + 128], want[top:top + 128]
        if (a[..., 3] == 255).all() and (b[..., 3] == 255).all():
            diff = np.abs(a[..., :3].astype(np.int16) - b[..., :3]).max(axis=-1)
        else:
            diff = np.max([np.abs(over(a, g) - over(b, g)).max(axis=-1) for g in (0.0, 255.0)], axis=0)
        if where is not None:
            scored = where[top:top + 128]
            unscored, diff = unscored + int((~scored).sum()), np.where(scored, diff, 0)
        peak = max(peak, int(diff.max(initial=0)))
        ys, xs = np.nonzero(diff > REST)
        if len(ys):
            count += len(ys)
            here = [int(xs.min()), top + int(ys.min()), int(xs.max()) + 1, top + int(ys.max()) + 1]
            bounds = here if bounds is None else [*map(min, bounds[:2], here[:2]), *map(max, bounds[2:], here[2:])]
    out = {"max": peak, "over": count, "unscored": unscored, "ok": not count and not unscored, "at": bounds}
    return out if compared else {**out, "opacity": "not compared"}


def _layer_box(alpha):
    """(y0, y1, x0, x1) of alpha > 0, or None for an empty layer."""
    import numpy as np

    ys = np.flatnonzero(alpha.any(axis=1))
    if not len(ys):
        return None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    xs = np.flatnonzero(alpha[y0:y1].any(axis=0))
    return y0, y1, int(xs[0]), int(xs[-1]) + 1


def _step_below(rgb, acc, rgba, opacity, blend):
    """Blend one layer's nonzero pixels onto the running composite `(rgb, acc)` in place."""
    import numpy as np

    a = rgba[..., 3] / 255.0 * opacity
    c = rgba[..., :3].astype(np.float64)
    if blend == "multiply":
        c = c * rgb / 255.0 * acc[..., None] + c * (1.0 - acc[..., None])
    out_a = a + acc * (1.0 - a)
    num = c * a[..., None] + rgb * (acc * (1.0 - a))[..., None]
    rgb[...] = np.where(out_a[..., None] > 0, num / np.maximum(out_a[..., None], 1e-12), 0.0)
    acc[...] = out_a


def _step_above(gain, offset, rgba, opacity, blend):
    """Prepend one layer below the running top-down affine map `(gain, offset)` in place."""
    import numpy as np

    a = (rgba[..., 3] / 255.0 * opacity)[..., None]
    c = rgba[..., :3].astype(np.float64)
    if blend == "normal":
        offset[...] = offset + gain * (a * c)
        gain[...] = gain * (1.0 - a)
    elif blend == "multiply":
        k = 1.0 - a + a * c / 255.0
        gain[...] = gain * k
    else:   # add / screen are not affine in a useful way here; leave such pixels unsolved
        gain[...] = np.where(a > 0, 0.0, gain)


def _solve_pixels(src, rgba, opacity, below, below_a, offset, gain):
    """Per-pixel edge colour of a layer that reproduces `src` at selected pixels, and the visible share."""
    import numpy as np

    a = rgba[..., 3] / 255.0 * opacity
    f = front_colour((src - offset) / np.maximum(gain, 1e-9), a, below, below_a)
    return np.rint(np.clip(f, 0, 255)).astype(np.uint8), gain.min(axis=-1), a


def _nearest_into(new, have, want):
    from scipy import ndimage

    if want.any() and have.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~have, return_indices=True)
        new[want, :3] = new[iy[want], ix[want], :3]


def _active_hits(order, boxes, index_map):
    """For each layer, `(ids, crop_ys, crop_xs)` of nonzero pixels hitting `index_map >= 0`, or None."""
    import numpy as np

    hits = []
    for layer, box in zip(order, boxes):
        if box is None:
            hits.append(None)
            continue
        y0, y1, x0, x1 = box
        sub_id = index_map[y0:y1, x0:x1]
        m = (layer.alpha[y0:y1, x0:x1] > 0) & (sub_id >= 0)
        if not m.any():
            hits.append(None)
            continue
        hy, hx = np.nonzero(m)
        hits.append((sub_id[hy, hx], hy + y0, hx + x0))
    return hits


def _unmix_pass(layers, order, picked, src, shared, lowest, boxes, edge_crops):
    """One back-to-front solve in O(N) layer steps using running top-down above maps and bottom-up below composites.

    With `shared` None every edge pixel is solved in turn (the topmost edge absorbs the remainder); otherwise
    shared pixels are left to the upper layers' nearest colour and the lowest solve.
    """
    import numpy as np

    h, w = src.shape[:2]
    picked_set = set(picked)

    # Active pixels: union of edge pixels across all picked layers.
    active = np.zeros((h, w), bool)
    for i in picked:
        y0, y1, x0, x1 = boxes[i]
        active[y0:y1, x0:x1] |= edge_crops[i]
    active_id = np.full((h, w), -1, dtype=np.int32)
    ay, ax = np.nonzero(active)
    k = len(ay)
    if k == 0:
        return
    active_id[ay, ax] = np.arange(k, dtype=np.int32)
    src_active = src[ay, ax]
    hits = _active_hits(order, boxes, active_id)

    # Top-to-bottom sweep: compute (offset, gain) of layers above each picked layer at its edge pixels.
    gain = np.ones((k, 3), np.float64)
    offset = np.zeros((k, 3), np.float64)
    above = {}
    for j in range(len(order) - 1, -1, -1):
        if j in picked_set:
            y0, y1, x0, x1 = boxes[j]
            eids = active_id[y0:y1, x0:x1][edge_crops[j]]
            above[j] = (offset[eids].copy(), gain[eids].copy())
        hit = hits[j]
        if hit is not None:
            ids, hy, hx = hit
            layer = order[j]
            g_s, o_s = gain[ids], offset[ids]
            _step_above(g_s, o_s, layer.rgba[hy, hx], layer.opacity, layer.blend)
            gain[ids], offset[ids] = g_s, o_s

    # Bottom-to-top sweep: solve each picked layer using updated layers below, then advance below.
    below_rgb = np.zeros((k, 3), np.float64)
    below_acc = np.zeros(k, np.float64)
    solved = {}
    for j, layer in enumerate(order):
        if j in picked_set:
            y0, y1, x0, x1 = boxes[j]
            ec = edge_crops[j]
            eids = active_id[y0:y1, x0:x1][ec]
            off_e, gain_e = above.pop(j)
            sub_rgba = layer.rgba[y0:y1, x0:x1]
            f_e, g_e, a_e = _solve_pixels(src_active[eids], sub_rgba[ec], layer.opacity,
                                          below_rgb[eids], below_acc[eids], off_e, gain_e)
            visible_e = g_e >= MIN_VISIBLE
            sh_c = None if shared is None else shared[y0:y1, x0:x1]
            ok_e = visible_e & (a_e >= MIN_ALPHA)
            if sh_c is not None:
                ok_e = ok_e & ~sh_c[ec]
            visible_c = np.zeros(ec.shape, bool)
            visible_c[ec] = visible_e
            ok_c = np.zeros(ec.shape, bool)
            ok_c[ec] = ok_e
            new_c = sub_rgba.copy()
            ey, ex = np.nonzero(ec)
            new_c[ey[ok_e], ex[ok_e], :3] = f_e[ok_e]
            want_c = visible_c & ~ok_c
            if sh_c is not None:
                want_c &= ~sh_c
            _nearest_into(new_c, ok_c, want_c)   # faint pixels; hidden ones keep their colour
            layer.rgba[y0:y1, x0:x1] = new_c
            solved[j] = (ok_c, visible_c)
        hit = hits[j]
        if hit is not None:
            ids, hy, hx = hit
            b_rgb, b_acc = below_rgb[ids], below_acc[ids]
            _step_below(b_rgb, b_acc, layer.rgba[hy, hx], layer.opacity, layer.blend)
            below_rgb[ids], below_acc[ids] = b_rgb, b_acc

    if shared is None:
        return

    # Second loop: upper layers take their nearest solved colour on shared edge pixels.
    for i in picked:
        y0, y1, x0, x1 = boxes[i]
        ok_c, visible_c = solved[i]
        want_c = visible_c & shared[y0:y1, x0:x1] & (lowest[y0:y1, x0:x1] != i)
        if want_c.any():
            new_c = order[i].rgba[y0:y1, x0:x1].copy()
            _nearest_into(new_c, ok_c, want_c)
            order[i].rgba[y0:y1, x0:x1] = new_c

    # Third loop: lowest layer on each shared pixel solves the remainder (only on shared pixels).
    want_crops = {}
    for i in picked:
        y0, y1, x0, x1 = boxes[i]
        wc = edge_crops[i] & shared[y0:y1, x0:x1] & (lowest[y0:y1, x0:x1] == i)
        if wc.any():
            want_crops[i] = wc
    if not want_crops:
        return

    sh_id = np.full((h, w), -1, dtype=np.int32)
    sy, sx = np.nonzero(shared)
    s = len(sy)
    sh_id[sy, sx] = np.arange(s, dtype=np.int32)
    src_sh = src[sy, sx]
    sh_hits = _active_hits(order, boxes, sh_id)

    gain_s = np.ones((s, 3), np.float64)
    offset_s = np.zeros((s, 3), np.float64)
    above_s = {}
    for j in range(len(order) - 1, -1, -1):
        if j in want_crops:
            y0, y1, x0, x1 = boxes[j]
            wids = sh_id[y0:y1, x0:x1][want_crops[j]]
            above_s[j] = (offset_s[wids].copy(), gain_s[wids].copy())
        hit = sh_hits[j]
        if hit is not None:
            ids, hy, hx = hit
            layer = order[j]
            g_s, o_s = gain_s[ids], offset_s[ids]
            _step_above(g_s, o_s, layer.rgba[hy, hx], layer.opacity, layer.blend)
            gain_s[ids], offset_s[ids] = g_s, o_s

    below_rgb_s = np.zeros((s, 3), np.float64)
    below_acc_s = np.zeros(s, np.float64)
    for j, layer in enumerate(order):
        if j in want_crops:
            y0, y1, x0, x1 = boxes[j]
            wc = want_crops[j]
            wids = sh_id[y0:y1, x0:x1][wc]
            off_w, gain_w = above_s.pop(j)
            sub_rgba = layer.rgba[y0:y1, x0:x1]
            f_w, g_w, a_w = _solve_pixels(src_sh[wids], sub_rgba[wc], layer.opacity,
                                          below_rgb_s[wids], below_acc_s[wids], off_w, gain_w)
            ok_w = (g_w >= MIN_VISIBLE) & (a_w >= MIN_ALPHA)
            ok_c = np.zeros(wc.shape, bool)
            ok_c[wc] = ok_w
            vis_fail_c = np.zeros(wc.shape, bool)
            vis_fail_c[wc] = (g_w >= MIN_VISIBLE) & ~ok_w
            new_c = sub_rgba.copy()
            wy, wx = np.nonzero(wc)
            new_c[wy[ok_w], wx[ok_w], :3] = f_w[ok_w]
            _nearest_into(new_c, ok_c | solved[j][0], vis_fail_c)
            layer.rgba[y0:y1, x0:x1] = new_c
        hit = sh_hits[j]
        if hit is not None:
            ids, hy, hx = hit
            b_rgb, b_acc = below_rgb_s[ids], below_acc_s[ids]
            _step_below(b_rgb, b_acc, layer.rgba[hy, hx], layer.opacity, layer.blend)
            below_rgb_s[ids], below_acc_s[ids] = b_rgb, b_acc


def _premul_error(layers, src, *, mask=None, boxes=None):
    """Per-pixel max channel premultiplied composite error vs `src`.

    When `mask` (bool HxW) is given and background is transparent, composites only the pixels in `mask`
    using the exact same W3C float64 arithmetic as `LayerSet.composite()`.
    """
    import numpy as np

    if mask is None or layers.background not in (None, "transparent"):
        c = layers.composite().astype(np.float64)
        err = np.abs(c[:, :, :3] * (c[:, :, 3:4] / 255.0) - src).max(axis=-1)
        return err[mask] if mask is not None else err

    import compose

    my, mx = np.nonzero(mask)
    k = len(my)
    if k == 0:
        return np.zeros(0, np.float64)
    order = layers.ordered()
    if boxes is None:
        boxes = [_layer_box(la.alpha) if la.visible else None for la in order]
    idx_map = np.full(mask.shape, -1, dtype=np.int32)
    idx_map[my, mx] = np.arange(k, dtype=np.int32)
    buf = np.zeros((k, 1, 4), dtype=np.float64)
    for layer, box in zip(order, boxes):
        if box is None or layer.opacity <= 0.0:
            continue
        y0, y1, x0, x1 = box
        sub_id = idx_map[y0:y1, x0:x1]
        m = (layer.alpha[y0:y1, x0:x1] > 0) & (sub_id >= 0)
        if not m.any():
            continue
        hy, hx = np.nonzero(m)
        ids = sub_id[hy, hx]
        px = layer.rgba[hy + y0, hx + x0][:, None, :]
        cs, cs_pre, raw_a = compose._decode_layer_working(px, 255, space=layers.space, alpha_mode="straight")
        sub_buf = buf[ids]
        compose._blend_step_in_place(sub_buf, cs, cs_pre, raw_a, float(layer.opacity), layer.blend)
        buf[ids] = sub_buf
    c = compose._encode_working_canvas(buf, 255, space=layers.space, output_alpha="straight")[:, 0, :].astype(np.float64)
    return np.abs(c[:, :3] * (c[:, 3:4] / 255.0) - src[my, mx]).max(axis=-1)


def unmix_rim(rgb, mask, alpha, *, behind_rgb=None, owner=None, my_idx=None, keep_alpha=False):
    """Unmix edge and half-open colours against the known behind colour using `front_colour`.

    Where `alpha` is low or direct unmixing clips or remains closer to the old background than to the
    object's own colour, fall back to the nearest sure foreground pixel inside so no background rim
    colour remains in spokes, bars, leaves, or hair. With `keep_alpha` and an aligned backing, solve
    every fractional pixel and use those same rim checks without changing the matte.
    """
    import cv2 as cv
    import numpy as np
    from scipy import ndimage

    def _to_lab(arr):
        u8 = np.asarray(arr, np.uint8)[..., :3]
        lab = cv.cvtColor(u8, cv.COLOR_RGB2LAB).astype(np.float32)
        lab[..., 0] *= 100.0 / 255.0
        lab[..., 1] -= 128.0
        lab[..., 2] -= 128.0
        return lab

    rgb_u8 = np.asarray(rgb, np.uint8)[..., :3]
    out_rgb = rgb_u8.copy()
    m = np.asarray(mask, dtype=bool)
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0).copy()
    if keep_alpha:
        out_rgb = recover_foreground(rgb_u8, a, plate=behind_rgb)[0][..., :3].copy()
    stats = {
        "edge_pixels": 0,
        "unmixed_pixels": 0,
        "fallback_interior_pixels": 0,
        "closer_to_bg_before": 0,
        "closer_to_bg_after": 0,
    }
    if not m.any() or m.all():
        return out_rgb, a, stats

    h, w = m.shape
    support = m | (a > 0.004)
    ys, xs = np.nonzero(support)
    if ys.size == 0:
        return out_rgb, a, stats
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad = max(14, int(round(max(y1 - y0, x1 - x0) * 0.10)))
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)

    c_u8 = rgb_u8[y0:y1, x0:x1]
    c_f = c_u8.astype(np.float32)
    m_c = m[y0:y1, x0:x1]
    a_c = a[y0:y1, x0:x1].copy()

    if behind_rgb is not None:
        b_u8 = np.asarray(behind_rgb, np.uint8)[..., :3]
        if b_u8.shape[:2] == rgb_u8.shape[:2]:
            b_u8 = b_u8[y0:y1, x0:x1]
        elif b_u8.shape[:2] != c_u8.shape[:2]:
            b_u8 = cv.resize(b_u8, (x1 - x0, y1 - y0), interpolation=cv.INTER_LINEAR)
        b_f = b_u8.astype(np.float32)
    else:
        bg_sure = (~m_c) & (a_c <= 0.05)
        if owner is not None and my_idx is not None:
            bg_pref = bg_sure & (owner[y0:y1, x0:x1] != my_idx)
            if int(bg_pref.sum()) >= 16:
                bg_sure = bg_pref
        if not bg_sure.any():
            bg_sure = ~m_c
        if not bg_sure.any():
            return out_rgb, a, stats
        _, (by, bx) = ndimage.distance_transform_edt(~bg_sure, return_indices=True)
        b_u8 = c_u8[by, bx]
        b_f = b_u8.astype(np.float32)

    lab_c = _to_lab(c_u8)
    lab_b = _to_lab(b_u8)
    d_cb_lab = np.linalg.norm(lab_c - lab_b, axis=-1)

    m_u8 = m_c.astype(np.uint8)
    eroded5 = cv.erode(m_u8, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))) > 0
    dt_m = cv.distanceTransform(m_u8, cv.DIST_L2, 5)
    d_cb_m = d_cb_lab[m_c]
    p65 = float(np.percentile(d_cb_m, 65)) if d_cb_m.size else 0.0
    p75 = float(np.percentile(d_cb_m, 75)) if d_cb_m.size else 0.0
    fg_sure = (eroded5 & (a_c >= 0.95)) | (m_c & (a_c >= 0.85) & (dt_m <= 2.5) & (d_cb_lab >= max(10.0, p65)))
    fg_clean = fg_sure & (d_cb_lab >= min(14.0, 0.50 * p75))
    if int(fg_clean.sum()) >= 12:
        fg_sure = fg_clean
    elif int(fg_sure.sum()) < 8:
        fg_sure = m_c & (a_c >= 0.5)
    if not fg_sure.any():
        fg_sure = m_c
    _, (fy, fx) = ndimage.distance_transform_edt(~fg_sure, return_indices=True)
    f_in_u8 = c_u8[fy, fx]
    f_in_f = f_in_u8.astype(np.float32)
    lab_fin = lab_c[fy, fx]

    rim2 = m_c & ~eroded5
    eroded7 = cv.erode(m_u8, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))) > 0
    rim3 = m_c & ~eroded7
    d_before_bg = np.linalg.norm(lab_c - lab_b, axis=-1)
    d_before_fg = np.linalg.norm(lab_c - lab_fin, axis=-1)
    edge_band = ((a_c > 0) & (a_c < 1)) if keep_alpha else (
        (a_c > 0.004) & ((a_c < 0.996) | rim2 | (rim3 & (d_before_bg < d_before_fg))))
    active = edge_band & (np.linalg.norm(lab_fin - lab_b, axis=-1) >= 12.0)
    if not active.any():
        return out_rgb, a, stats

    closer_before = active & (d_before_bg <= d_before_fg)
    stats["edge_pixels"] = int(active.sum())
    stats["closer_to_bg_before"] = int(closer_before.sum())

    axis = f_in_f - b_f
    denom = np.maximum(np.sum(axis * axis, axis=-1), 1.0)
    a_est = np.clip(np.sum((c_f - b_f) * axis, axis=-1) / denom, 0.0, 1.0)
    r_perp = np.linalg.norm((c_f - b_f) - a_est[..., None] * axis, axis=-1)

    blended_rim = active & rim2 & (r_perp <= 32.0) & (a_est < a_c - 0.06) & (a_est < 0.90)
    if not keep_alpha and blended_rim.any():
        thin_pix = dt_m <= 1.8
        a_c = np.where(blended_rim, np.where(thin_pix & (a_est >= 0.12), np.maximum(a_est, 0.12), a_est), a_c)

    need_unmix = active if keep_alpha else active & (a_c > 0.004) & ((a_c < 0.996) | blended_rim | closer_before)
    f_out_f = out_rgb[y0:y1, x0:x1].astype(np.float32)
    if need_unmix.any():
        raw_unmix = front_colour(c_f, a_c, b_f).astype(np.float32)
        clipped_unmix = np.clip(raw_unmix, 0.0, 255.0)
        clip_err = np.max(np.abs(raw_unmix - clipped_unmix), axis=-1)
        lab_u = _to_lab(np.rint(clipped_unmix).astype(np.uint8))
        du_bg = np.linalg.norm(lab_u - lab_b, axis=-1)
        du_fg = np.linalg.norm(lab_u - lab_fin, axis=-1)
        direct_ok = need_unmix & (a_c >= 0.35) & (clip_err <= 28.0) & (du_fg < du_bg)
        fallback = need_unmix & ~direct_ok
        f_out_f[direct_ok] = clipped_unmix[direct_ok]
        f_out_f[fallback] = f_in_f[fallback]
        stats["unmixed_pixels"] = int(direct_ok.sum())
        stats["fallback_interior_pixels"] = int(fallback.sum())

    out_c_u8 = np.clip(np.rint(f_out_f), 0, 255).astype(np.uint8)
    lab_out = _to_lab(out_c_u8)
    still_active = active & (a_c > 0.004)
    still_bad = still_active & (np.linalg.norm(lab_out - lab_b, axis=-1) <= np.linalg.norm(lab_out - lab_fin, axis=-1))
    if still_bad.any():
        out_c_u8[still_bad] = f_in_u8[still_bad]
        stats["fallback_interior_pixels"] += int(still_bad.sum())
        lab_out = _to_lab(out_c_u8)
        still_bad = still_active & (np.linalg.norm(lab_out - lab_b, axis=-1) <= np.linalg.norm(lab_out - lab_fin, axis=-1))

    stats["closer_to_bg_after"] = int(still_bad.sum())
    out_rgb[y0:y1, x0:x1] = out_c_u8
    a[y0:y1, x0:x1] = np.clip(a_c, 0.0, 1.0)
    return out_rgb, a, stats


def unmix_edges(layers, source, *, names=None, rim=False, behind=None):
    """Solve true edge colours of normal layers against `source` (H, W, 3|4 uint8). Returns {name: pixels changed}.

    A pixel where one layer is partly transparent has one unknown colour and is solved exactly. Pixels hidden by
    half or more belong to the fill (`layer_fill`). Where two or more partly transparent layers overlap (a hair
    tip over a face edge, a glass pane over anything) one equation has several unknowns: the upper layers take
    their nearest unambiguous colour and the lowest takes the remainder, unless that cannot reproduce the source
    (the lowest is hidden or out of gamut), in which case the topmost edge takes the remainder instead.

    When `rim=True`, also runs backdrop-aware rim unmixing (`unmix_rim`) on each picked layer's soft edge and
    opening rims (using `behind`, a layer-name dict or single RGB array, when supplied), falling back to the
    nearest sure interior foreground pixel where low alpha or clipping would leave background colour behind.
    """
    import numpy as np

    s = np.asarray(source, dtype=np.float64)
    src = s[:, :, :3] * (s[:, :, 3:4] / 255.0 if s.shape[2] == 4 else 1.0)   # premultiplied source
    order = layers.ordered()
    boxes = [_layer_box(layer.alpha) if layer.visible else None for layer in order]
    picked = []
    edge_crops = {}
    for i, layer in enumerate(order):
        box = boxes[i]
        if (box is None or layer.blend != "normal" or layer.role == "background"
                or (names is not None and layer.name not in names)):
            continue
        y0, y1, x0, x1 = box
        a = layer.alpha[y0:y1, x0:x1]
        ec = (a > 0) & (a < 255)
        if ec.any() or (rim and (a > 0).any()):
            picked.append(i)
            edge_crops[i] = ec
    if not picked:
        return {}
    before = {i: order[i].rgba[boxes[i][0]:boxes[i][1], boxes[i][2]:boxes[i][3]].copy() for i in picked}
    edge_count = np.zeros(src.shape[:2], dtype=np.int32)
    for i in picked:
        y0, y1, x0, x1 = boxes[i]
        edge_count[y0:y1, x0:x1] += edge_crops[i]
    active = edge_count >= 1
    shared = edge_count >= 2
    if active.any():
        err_before = _premul_error(layers, src, mask=active, boxes=boxes)
        if not shared.any():
            _unmix_pass(layers, order, picked, src, None, None, boxes, edge_crops)
        else:
            lowest = np.full(shared.shape, -1, dtype=np.int32)
            for i in reversed(picked):
                y0, y1, x0, x1 = boxes[i]
                lowest[y0:y1, x0:x1][edge_crops[i]] = i
            plain = layers.copy()
            plain_order = plain.ordered()
            _unmix_pass(plain, plain_order, picked, src, None, None, boxes, edge_crops)
            _unmix_pass(layers, order, picked, src, shared, lowest, boxes, edge_crops)
            back_vals = _premul_error(layers, src, mask=shared, boxes=boxes) > np.maximum(
                _premul_error(plain, src, mask=shared, boxes=boxes), 1.5)
            if back_vals.any():
                back = np.zeros(shared.shape, bool)
                back[shared] = back_vals
                for i in picked:
                    y0, y1, x0, x1 = boxes[i]
                    bc = back[y0:y1, x0:x1]
                    if bc.any():
                        order[i].rgba[y0:y1, x0:x1][bc] = plain_order[i].rgba[y0:y1, x0:x1][bc]
        # Never trade a pixel that already matched the source for a worse one (faint pixels, clipped solves).
        worse_vals = _premul_error(layers, src, mask=active, boxes=boxes) > np.maximum(err_before, 1.0)
        if worse_vals.any():
            worse = np.zeros(active.shape, bool)
            worse[active] = worse_vals
            for i in picked:
                y0, y1, x0, x1 = boxes[i]
                wc = worse[y0:y1, x0:x1]
                if wc.any():
                    order[i].rgba[y0:y1, x0:x1][wc] = before[i][wc]
    if rim:
        src_u8 = np.asarray(source, dtype=np.uint8)[..., :3]
        for i in picked:
            layer = order[i]
            bg_i = behind.get(layer.name) if isinstance(behind, dict) else behind
            a_f = layer.alpha.astype(np.float32) / 255.0
            mask_i = a_f >= 0.5
            u_rgb, u_a, _ = unmix_rim(src_u8, mask_i, a_f, behind_rgb=bg_i)
            rgba = layer.rgba.copy()
            u_a_u8 = np.clip(np.rint(u_a * 255.0), 0, 255).astype(np.uint8)
            rim_active = (u_a_u8 > 0) & ((u_a_u8 < 255) | (layer.alpha < 255) | np.any(u_rgb != src_u8, axis=-1))
            rgba[rim_active, :3] = u_rgb[rim_active]
            rgba[..., 3] = u_a_u8
            rgba[u_a_u8 == 0, :3] = 0
            layer.rgba = rgba
    return {
        order[i].name: int(np.any(
            order[i].rgba[boxes[i][0]:boxes[i][1], boxes[i][2]:boxes[i][3]] != before[i], axis=-1
        ).sum())
        for i in picked
    }


def recover_plate_edges(layers, source, *, pixel_art=None):
    """Unmix exposed cutout edges against the filled layers below them, in place."""
    import numpy as np
    from scipy.ndimage import binary_erosion
    from checks.colour import linear_to_srgb, srgb_to_linear
    from compose import _blend_step_in_place
    from layer_matte import alpha_window, recover_plate_edge

    if pixel_art:
        return {}
    order = [layer for layer in layers.ordered() if layer.visible and layer.opacity > 0]
    top = np.full(source.shape[:2], -1, dtype=np.int32)
    for i, layer in enumerate(order):
        top[layer.alpha > 0] = i

    # Use the same premultiplied working buffer as the compositor. An
    # ambiguous pixel under any other layer stays with the stack unmix pass.
    canvas = np.zeros((*top.shape, 4), dtype=np.float64)
    facts, skipped = {}, {}
    for i, layer in enumerate(order):
        win = alpha_window(layer.alpha)
        if win is None:
            continue
        below, a = canvas[win], layer.alpha[win]
        if layer.blend == "normal" and layer.role != "background" and layer.opacity == 1:
            mine = top[win] == i
            # The alpha estimator samples the backing at interior
            # anchors too, so supply the intact opaque part of the plate.
            opaque = below[..., 3] >= 1 - 1e-12
            edge = mine & opaque & ~binary_erosion(a == 255, border_value=1)
            if edge.any():
                plate = np.zeros((*a.shape, 4), np.uint8)
                plate[opaque, :3] = (linear_to_srgb(below[opaque, :3]) if layers.space == "linear"
                                     else np.rint(below[opaque, :3] * 255).astype(np.uint8))
                plate[opaque, 3] = 255
                check = {}
                corrected = recover_plate_edge(source[win], plate, layer.rgba[win], edge, blend_space=layers.space,
                                               anchor_mask=mine & (source[win][..., 3] == 255), report=check)
                corrected = _outer_edge_only(layer.rgba[win], corrected)
                before, after = _pale_outline(layer.rgba[win]), _pale_outline(corrected)
                gain = (before - after) / max(before, 1)
                changed = int(np.count_nonzero(corrected[..., 3] != a))
                if changed and gain < PLATE_MIN_GAIN:
                    skipped[layer.name] = f"pale outline pixels {before} -> {after}: gain below {PLATE_MIN_GAIN:.0%}"
                elif changed:
                    facts[layer.name] = changed
                    rgba = layer.rgba.copy()
                    rgba[win] = corrected
                    layer.rgba = rgba
                elif check["reason"] == "thin_or_unbacked":
                    skipped[layer.name] = "no backed edge thick enough to measure"
                elif check["reason"] == "rejected_by_tolerance":
                    skipped[layer.name] = "the proposed edge would change the picture at rest"
        a = layer.alpha[win][..., None] / 255
        rgb = layer.rgba[win][..., :3]
        rgb = srgb_to_linear(rgb, scale="byte") if layers.space == "linear" else rgb / 255
        _blend_step_in_place(below, rgb, rgb * a, a, layer.opacity, layer.blend)
    if skipped:
        facts["skipped"] = skipped
    return facts


def _outer_edge_only(old, new):
    """`new` with alpha lowered only on the layer's outer edge: lowered pixels joined to the transparent outside
    through other lowered pixels, no pinholes (`PLATE_HOLE`), no new pale pixels (`PLATE_PALE`). Every other
    pixel keeps its old colour and alpha."""
    import numpy as np
    from scipy import ndimage

    a0 = old[..., 3]
    eight = np.ones((3, 3), bool)
    pale = _pale_outline(new, mask=True) & ~_pale_outline(old, mask=True)
    lowered = (new[..., 3] < a0) & ~pale
    keep = ndimage.binary_propagation(lowered & ndimage.binary_dilation(a0 == 0, eight), structure=eight, mask=lowered)
    out = np.where(((new != old).any(-1) & keep)[..., None], new, old)
    for _ in range(3):
        alpha = out[..., 3].astype(np.float32)
        med = ndimage.median_filter(alpha, 3)
        hole = keep & (alpha < PLATE_HOLE * med) & (med >= 128)
        if not hole.any():
            break
        out[hole], keep = old[hole], keep & ~hole
    return out


def _pale_outline(rgba, mask=False):
    """Outline pixels (alpha at least 64, outside the core two pixels in from full opacity) more than `PLATE_PALE`
    lighter than the nearest core pixel: their count, or their mask."""
    import numpy as np
    from scipy import ndimage

    a = rgba[..., 3]
    core = ndimage.binary_erosion(a == 255, iterations=2)
    outline = (a >= 64) & ~core
    if not core.any() or not outline.any():
        return np.zeros(a.shape, bool) if mask else 0
    _, (iy, ix) = ndimage.distance_transform_edt(~core, return_indices=True)
    lum = (rgba[..., :3].astype(np.float32) / 255) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    pale = outline & (lum - lum[iy, ix] > PLATE_PALE)
    return pale if mask else int(pale.sum())


def drop_fringe(layers, *, names=None):
    """Clear translucent edge pixels whose colour matches the composite below them. Returns {name: pixels}."""
    import numpy as np
    from scipy import ndimage
    from checks import colour

    order = layers.ordered()
    h, w = layers.height, layers.width
    below_rgb = np.zeros((h, w, 3), np.float64)
    below_acc = np.zeros((h, w), np.float64)
    dropped = {}
    max_fringe = int(255 * FRINGE_ALPHA)
    for layer in order:
        box = _layer_box(layer.alpha)
        if box is None:
            continue
        y0, y1, x0, x1 = box
        if layer.blend == "normal" and layer.role != "background" and (names is None or layer.name in names):
            sub_rgba = layer.rgba[y0:y1, x0:x1]
            sub_a = sub_rgba[:, :, 3]
            edge = (sub_a > 0) & (sub_a <= max_fringe)
            if edge.any():
                backed = edge & (below_acc[y0:y1, x0:x1] > 0.99)
                solid = sub_a == 255
                if backed.any() and solid.any():
                    _, (iy, ix) = ndimage.distance_transform_edt(~solid, return_indices=True)
                    lab = colour.srgb_to_lab(sub_rgba[backed, :3], scale="byte")
                    below_px = np.clip(np.rint(below_rgb[y0:y1, x0:x1][backed]), 0, 255).astype(np.uint8)
                    de_back = colour.delta_e(lab, colour.srgb_to_lab(below_px, scale="byte"))
                    de_own = colour.delta_e(lab, colour.srgb_to_lab(sub_rgba[iy[backed], ix[backed], :3], scale="byte"))
                    kill = np.zeros_like(edge)
                    # Backdrop colour that is not the layer's own colour: a fringe. Same-colour neighbours stay.
                    kill[backed] = (de_back < FRINGE_DE) & (de_own > 2 * FRINGE_DE)
                    if kill.any():
                        sub_rgba[kill, 3] = 0
                        if layer.completed is not None:
                            layer.completed[y0:y1, x0:x1] &= ~kill
                        dropped[layer.name] = int(kill.sum())
        if layer.visible:
            _step_below(below_rgb[y0:y1, x0:x1], below_acc[y0:y1, x0:x1],
                        layer.rgba[y0:y1, x0:x1], layer.opacity, layer.blend)
    return dropped


def move_specks(layers, *, min_island=16, names=None, subject=()):
    """Give small islands to a surrounding layer below, preserving islands with no host. Specks of a `subject` layer
    never go to a scene layer: they would show in the backdrop once the subject is gone."""
    import numpy as np
    from scipy import ndimage

    order = layers.ordered()
    h, w = layers.height, layers.width
    eight = np.ones((3, 3), bool)
    moved = {}
    for i, layer in enumerate(order):
        if not layer.visible or layer.blend != "normal" or (names is not None and layer.name not in names):
            continue
        box = _layer_box(layer.alpha)
        if box is None:
            continue
        y0, y1, x0, x1 = box
        labels, count = ndimage.label(layer.alpha[y0:y1, x0:x1] > 0, structure=eight)
        if count < 2:
            continue
        sizes = np.bincount(labels.ravel())
        keep_big = sizes[1:].max()
        objs = ndimage.find_objects(labels)
        for lab in range(1, count + 1):
            if sizes[lab] >= min_island or sizes[lab] == keep_big:
                continue
            sy, sx = objs[lab - 1]
            ry0, ry1 = max(0, y0 + sy.start - 1), min(h, y0 + sy.stop + 1)
            rx0, rx1 = max(0, x0 + sx.start - 1), min(w, x0 + sx.stop + 1)
            speck = np.zeros((ry1 - ry0, rx1 - rx0), bool)
            speck[y0 + sy.start - ry0:y0 + sy.stop - ry0, x0 + sx.start - rx0:x0 + sx.stop - rx0] = (
                labels[sy, sx] == lab
            )
            ring = ndimage.binary_dilation(speck, iterations=1) & ~speck
            both = ring | speck
            host = None
            for other in reversed(order[:i]):
                if layer.name in subject and other.name not in subject:
                    continue
                if other.blend != "normal" or not other.visible:
                    continue
                oa = other.alpha[ry0:ry1, rx0:rx1]
                if np.all(oa[both] == 255):
                    host = other
                    break
                if (i > 0 and other is order[i - 1] and other.opacity == layer.opacity == 1
                        and np.all(oa[ring] == 255) and not oa[speck].any()):
                    host = other
                    break
            if host is None:
                continue
            h_rgba = host.rgba[ry0:ry1, rx0:rx1]
            l_rgba = layer.rgba[ry0:ry1, rx0:rx1]
            if not h_rgba[speck, 3].any():
                h_rgba[speck] = l_rgba[speck]
            else:
                # Composite colour at the speck = layer over host; the host takes that colour.
                a = l_rgba[speck, 3:4] / 255.0 * layer.opacity
                mix = a * l_rgba[speck, :3] + (1 - a) * h_rgba[speck, :3]
                h_rgba[speck, :3] = np.clip(np.rint(mix), 0, 255).astype(np.uint8)
            l_rgba[speck] = 0
            if layer.completed is not None:
                layer.completed[ry0:ry1, rx0:rx1] &= ~speck
            moved[layer.name] = moved.get(layer.name, 0) + int(speck.sum())
    return moved


def detached_regions(alpha):
    """Sizable separate regions as pixel counts and half-open canvas boxes. This is a review cue."""
    import numpy as np
    from scipy import ndimage

    labels, count = ndimage.label(alpha >= 128, structure=np.ones((3, 3), bool))
    if count < 2:
        return []
    sizes = np.bincount(labels.ravel())[1:]
    indices = np.flatnonzero(sizes >= max(16, .01 * sizes.max()))
    if len(indices) < 2:
        return []
    boxes = ndimage.find_objects(labels)
    regions = []
    for index in sorted(indices, key=lambda i: -sizes[i]):
        y, x = boxes[index]
        regions.append({"area_px": int(sizes[index]), "box": [x.start, y.start, x.stop, y.stop]})
    return regions


def clean(layers, source, *, unmix=True, fringe=False, specks=True, min_island=16, bleed_radius=2, subject=()):
    """Run the cleanup passes on a copy; returns (LayerSet, report)."""
    import layerset

    out = layers.copy()
    report = {}
    if specks:
        report["specks_moved"] = move_specks(out, min_island=min_island, subject=subject)
    if unmix:
        report["edges_unmixed"] = unmix_edges(out, source)
    if fringe:
        report["fringe_dropped"] = drop_fringe(out)
    if bleed_radius:
        for layer in out.layers:
            layer.rgba = layerset.bleed_colour(layer.rgba, bleed_radius)
    out.provenance.append({"edit": "cleanup", **{k: sum(v.values()) for k, v in report.items()}})
    return out, report


def share_alpha(alphas, limit):
    """Alphas (front to back, uint8) that together cover no more than the picture's own `limit` alpha.

    Two see-through layers cover more than either: 1 - (1 - a)(1 - b). Where the picture itself is
    see-through, that sum may not pass its alpha. The layer that shows most there keeps its alpha, the
    front one at a tie; the others take what is left. Everywhere else each layer keeps its whole alpha,
    also the hidden part. Returns new alphas and the number of pixels where one gave way."""
    import numpy as np

    out = [np.array(a, dtype=np.uint8, copy=True) for a in alphas]
    limit = np.asarray(limit)
    at = np.nonzero((limit < 255) & (sum((a > 0).astype(np.uint8) for a in out) > 0)) if out else ()
    if not out or not len(at[0]):
        return out, 0
    old = np.stack([a[at] for a in out]).astype(np.float64) / 255
    want = limit[at].astype(np.float64) / 255
    before = np.vstack([np.ones(len(want)), np.cumprod(1 - old, axis=0)])
    over = 1 - before[-1] > want + 1 / 255
    if not over.any():
        return out, 0
    old, want, shown = old[:, over], want[over], (old * before[:-1])[:, over]
    # Coverage adds up in -log(1 - alpha), so what is left can be handed out in turn.
    left, new = -np.log(np.maximum(1 - want, 1e-9)), np.zeros_like(old)
    for i in np.argsort(-shown, axis=0, kind="stable"):
        cols = np.arange(len(want))
        take = np.minimum(-np.log(np.maximum(1 - old[i, cols], 1e-9)), left)
        new[i, cols] = 1 - np.exp(-take)
        left = np.maximum(left - take, 0)
    for a, row in zip(out, np.rint(new * 255).astype(np.uint8)):
        a[at[0][over], at[1][over]] = row
    return out, int(over.sum())


OWNED = 0.5     # least share of the picture's own alpha that layers must show together for the pixel to be theirs


def fill_alpha(alphas, limit, *, backdrop=None):
    """Alphas (front to back, uint8) that together cover as much as the picture's own `limit` alpha: the other side of
    `share_alpha`. A model's layers often stop short of it, and the picture at rest would be see-through there.

    `backdrop`, the index of a layer that lies behind everything, takes whatever is missing. Without one the layer that
    shows most takes it, where the layers together show at least `OWNED` of it; less is a haze and gives no owner.
    That layer also gives up the level that rounding in `share_alpha` can leave too much, but never more: solid layers
    over each other in a picture of opacity 254 stay solid.
    Returns new alphas, and the masks of the pixels that were filled and of those left without an owner."""
    import numpy as np

    out = [np.array(a, dtype=np.uint8, copy=True) for a in alphas]
    limit = np.asarray(limit)
    clear, shown = np.ones(limit.shape), []
    for a in out:
        shown.append(a / 255.0 * clear)
        clear = clear * (1 - a / 255.0)
    want = limit / 255.0
    short = 1 - clear < want - .5 / 255
    long = 1 - clear > want + .5 / 255
    if backdrop is None:
        left = short & (1 - clear < OWNED * want)
        best = np.argmax(np.stack(shown), axis=0) if out else None
    else:
        left, best = np.zeros_like(short), np.full(limit.shape, backdrop)
    fill = (short & ~left) | long
    for i, a in enumerate(out):
        at = fill & (best == i)
        others = clear[at] / np.maximum(1 - a[at] / 255.0, 1e-9)
        new = np.rint(255 * np.clip(1 - (1 - want[at]) / np.maximum(others, 1e-9), 0, 1))
        a[at] = np.where(new >= a[at] - 1.0, new, a[at]).astype(np.uint8)
    return out, fill, left


def _boxes(layers, bounds=None):
    return [(layer, bounds[layer.name] if bounds is not None and layer.name in bounds else layer.bbox())
            for layer in layers.ordered() if layer.visible]


def shown(layers, *, bounds=None):
    """`layers.composite()`, bit for bit, made faster: a pixel whose uppermost layer is solid shows that layer, and only the
    others are composed, side by side on a small canvas."""
    import numpy as np
    h, w = layers.height, layers.width
    if _corrected(layers):
        return layers.composite()
    stack = _boxes(layers, bounds)
    out, state = np.zeros((h, w, 4), np.uint8), np.zeros((h, w), np.uint8)
    for la, box in reversed(stack):
        if box is None:
            continue
        win = np.s_[box[1]:box[3], box[0]:box[2]]
        px, st = la.rgba[win], state[win]
        fresh = (st == 0) & (px[..., 3] > 0)
        solid = fresh & (px[..., 3] == 255) if la.blend == "normal" and la.opacity == 1 else fresh & False
        np.copyto(out[win], px, where=solid[..., None])
        st[fresh] = 2
        st[solid] = 1
    if layers.background not in (None, "transparent"):
        state[state == 0] = 2
    mixed = state == 2
    if not mixed.any():
        return out
    at = np.nonzero(mixed)
    if len(at[0]) > 0.5 * h * w:                        # nothing to gain
        return layers.composite()
    out[at] = _composed(layers, at, stack)
    return out


def _corrected(layers):
    """Whether a layer carries a colour correction or is cut by another layer, which only the whole composite does."""
    return layers.has_clips() or any(la.extra.get("rest_delta") or la.extra.get("carry", {}).get("residual") is not None
                                    for la in layers.layers)


def _composed(layers, at, stack=None):
    """`layers.composite()[at]` at sorted (row, column) positions, using the same blending arithmetic."""
    import numpy as np
    import layerset

    if _corrected(layers):
        return layers.composite()[at]
    if layers.background in (None, "transparent"):
        import compose

        if stack is None:
            stack = [(la, la.bbox()) for la in layers.ordered() if la.visible]
        ys, xs = at
        result = np.zeros((len(ys), 4), np.uint8)
        for start in range(0, len(ys), 262144):
            stop = min(len(ys), start + 262144)
            buf = np.zeros((stop-start, 1, 4), np.float64)
            for layer, box in stack:
                if box is None or layer.opacity <= 0:
                    continue
                x0, y0, x1, y1 = box
                a = max(start, np.searchsorted(ys, y0))
                b = min(stop, np.searchsorted(ys, y1))
                if a >= b:
                    continue
                indices = np.flatnonzero((xs[a:b] >= x0) & (xs[a:b] < x1)) + a
                pixels = layer.rgba[ys[indices], xs[indices]]
                active = pixels[:, 3] > 0
                if not active.any():
                    continue
                target = indices[active] - start
                working = buf[target]
                cs, pre, alpha = compose._decode_layer_working(pixels[active, None, :], 255,
                                                                 space=layers.space, alpha_mode="straight")
                compose._blend_step_in_place(working, cs, pre, alpha, layer.opacity, layer.blend)
                buf[target] = working
            result[start:stop] = compose._encode_working_canvas(buf, 255, space=layers.space, output_alpha="straight")[:, 0]
        return result

    w = layers.width
    rows = max(1, -(-len(at[0]) // w))
    small = layerset.LayerSet(w, rows, profile=layers.profile, background=layers.background, space=layers.space)
    for la in layers.ordered():
        if la.visible:
            strip = np.zeros((rows * w, 4), np.uint8)
            strip[:len(at[0])] = la.rgba[at]
            small.add(la.name, strip.reshape(rows, w, 4), z=la.z, blend=la.blend, opacity=la.opacity, role=la.role)
    return small.composite().reshape(-1, 4)[:len(at[0])]


def writable(layer):
    """`layer`, its pixels and paint marks open to change: what comes from a file is read-only."""
    for k in ("rgba", "made"):
        v = getattr(layer, k)
        if v is not None and not v.flags.writeable:
            setattr(layer, k, v.copy())
    return layer


def rest_patch(layers, owner, at, pixels, *, top=False, suffix="seen", plain=False):
    """A correction above its owner, visible only in the resting pose. `plain`: never within one that holds differences (`rest_delta`)."""
    import numpy as np

    order = layers.ordered()
    above = next(iter(order[order.index(owner) + 1:]), None) if not top else None
    if above is not None and layers.rest_patch_carrier(above) == owner.name and not (plain and above.extra.get("rest_delta")):
        patch = writable(above)
    else:
        stem = f"{owner.name}_{suffix}"
        name = stem[:63]
        index = 2
        names = set(layers.names()) | {p["name"] for p in (layers.tree or {}).get("parts", ())}
        while name in names:
            number = f"_{index}"
            name = stem[:63-len(number)] + number
            index += 1
        z = (owner.z + above.z) / 2 if above is not None else order[-1].z + 1
        patch = layers.add(name, np.zeros_like(owner.rgba), z=z, id=layers.next_id(), role="element",
                           extra={"rest_only": True, "seen_of": owner.name})
        if layers.tree is not None:
            parent = next((row for row in layers.tree["parts"] if row["name"] == owner.name), {})
            layers.tree["parts"].append(dict(name=name, role=parent.get("role", "object"), parent=owner.name, id=patch.id))
    patch.rgba[at] = pixels if pixels.shape[1] == 4 else np.column_stack((pixels, np.full(len(pixels), 255, np.uint8)))
    _rest_patch_box(layers, patch)
    return patch


def _rest_patch_box(layers, patch):
    box = patch.bbox()
    if box is None:
        layers.layers.remove(patch)
        if layers.tree is not None:
            layers.tree["parts"] = [row for row in layers.tree["parts"] if row["name"] != patch.name]
        return
    if (delta := patch.extra.get("rest_delta")) and delta["box"] != box:
        x0, y0, _, _ = delta["box"]
        a, b, c, d = box
        delta.update(box=box, pixels=delta["pixels"][b-y0:d-y0, a-x0:c-x0].copy())
    if layers.tree is not None:
        for row in layers.tree["parts"]:
            if row["name"] == patch.name:
                row["box"] = box
                break


def paint_join_holes(alpha, made):
    """Nonopaque pixels bracketed by seen and made paint on the same raster."""
    import numpy as np

    solid = alpha == 255
    seen = np.pad(solid & ~made, 2)
    paint = np.pad(solid & made, 2)
    h, w = alpha.shape
    gap = np.zeros_like(solid)
    # A run up to three pixels across, in straight or diagonal directions.
    for dy, dx in ((1, 0), (0, 1), (1, 1), (-1, 1)):
        for a in (1, 2):
            for b in (1, 2):
                u = np.s_[2 + a*dy:2 + a*dy + h, 2 + a*dx:2 + a*dx + w]
                v = np.s_[2 - b*dy:2 - b*dy + h, 2 - b*dx:2 - b*dx + w]
                gap |= (seen[u] & paint[v]) | (paint[u] & seen[v])
    return gap & ~solid


def record_paint(layer, mask, way):
    """Register a draft's new pixels without changing any earlier paint record."""
    import numpy as np

    if layer.made is not None:
        mask &= layer.made == 0
    if mask.any():
        code = layer.ways.index(way) + 1 if way in layer.ways else len(layer.ways) + 1
        if code > 65535:
            raise ValueError(f"{layer.name} has too many distinct paint records")
        dtype = np.uint8 if code <= 255 else np.uint16
        if layer.made is None:
            layer.made = np.zeros(mask.shape, dtype)
        elif layer.made.itemsize < np.dtype(dtype).itemsize:
            layer.made = layer.made.astype(dtype)
        if code > len(layer.ways):
            layer.ways.append(way)
        writable(layer).made[mask] = code
        layer.completed = layer.made > 0


def underlap_paint(layers, source=None, *, names=None, where=None):
    """Back a soft seen seam with its own made paint, then settle the resting rim."""
    import numpy as np
    from scipy import ndimage

    rims, filled = {}, {}
    order = layers.ordered()
    positions = {la.name: i for i, la in enumerate(order)}
    for la in order:
        if la.made is None or la.blend != "normal" or (names is not None and la.name not in names):
            continue
        box = la.bbox()
        if box is None or not la.made.any():
            continue
        x0, y0, x1, y1 = box
        win = np.s_[y0:y1, x0:x1]
        made = la.made[win] > 0
        alpha = la.alpha[win]
        gap = paint_join_holes(alpha, made)
        if not gap.any():
            continue
        if source is None:
            source = layers.composite()
        opaque = np.ones(alpha.shape, bool) if source.shape[2] == 3 else source[win][..., 3] == 255
        if where is not None:
            opaque &= where[win]
        gap &= opaque
        if not gap.any():
            continue
        la = writable(la)
        rgb = la.rgba[win][..., :3]
        alpha = la.alpha[win]
        recorded = la.made[win]
        donors = ndimage.distance_transform_edt(~(made & (alpha == 255)), return_distances=False, return_indices=True)
        repaired = np.zeros_like(gap)
        while gap.any():
            at = tuple(axis[gap] for axis in donors)
            weight = alpha[gap, None].astype(np.uint16)
            seen_rgb = rgb[gap].astype(np.uint16)
            made_rgb = rgb[at].astype(np.uint16)
            rgb[gap] = (seen_rgb * weight + made_rgb * (255 - weight) + 127) // 255
            alpha[gap] = 255
            recorded[gap] = recorded[at]
            repaired |= gap
            gap = paint_join_holes(alpha, recorded > 0) & opaque
        la.completed = la.made > 0
        filled[la.name] = int(repaired.sum())
        for way in np.unique(recorded[repaired]):
            carrier = la.ways[way-1].get("for") if 0 < way <= len(la.ways) else None
            # A correction from a known lift goes away with the thing that
            # covered it. Otherwise it follows the repaired raster.
            if not isinstance(carrier, str) or positions.get(carrier, -1) <= positions[la.name]:
                carrier = la.name
            if carrier not in rims:
                rims[carrier] = np.zeros(source.shape[:2], bool)
            rims[carrier][win] |= repaired & (recorded == way)
    if rims:
        settle_matte_rims(layers, source, rims, ground_limit=0)
    return filled


def _settle_before(layers, rims, before):
    """Each edge first gives the picture its own round began with, over what lies beneath it alone: what lies on it now had left by then."""
    import numpy as np

    order = layers.ordered()
    for i, owner in enumerate(order):
        if owner.name not in rims or owner.name not in before:
            continue
        was, swapped = before[owner.name]
        region = np.asarray(rims[owner.name], bool) & (was[..., 3] > 0)
        for name in swapped:                             # the caller laid it elsewhere: that round's picture says nothing there
            region &= layers.get(name).alpha == 0
        at = np.nonzero(region)
        if not len(at[0]):
            continue
        want = was[at][:, :3]
        stack = [(la, la.bbox()) for la in layers.ordered() if la.visible and la.z <= owner.z]
        off = np.abs(_composed(layers, at, stack)[:, :3].astype(np.int16) - want).max(axis=1) > 1
        if off.any():
            rest_patch(layers, owner, tuple(axis[off] for axis in at), want[off], suffix="rim_rest")


def settle_matte_rims(layers, source, rims, *, ground_limit=2, ground_roles=None, before=None):
    """Fix the resting composite without writing source RGB or alpha back into a cutout.

    `before`: name to (the picture its round began with, opaque where it is known, names the caller laid on another side of it)."""
    import numpy as np

    source = np.asarray(source)
    if before:
        _settle_before(layers, rims, before)
    order = layers.ordered()
    on_top = {}
    claimed = np.zeros(source.shape[:2], bool)
    facts = {}
    for i in range(len(order) - 1, -1, -1):
        owner = order[i]
        if owner.name not in rims:
            continue
        region = rims[owner.name] & ~claimed
        if source.shape[-1] == 4:
            region &= source[..., 3] == 255
        claimed |= region
        at = np.nonzero(region)
        if not len(at[0]):
            continue
        want = source[at][..., :3]
        got = _composed(layers, at)
        missing = (got[:, :3] != want).any(axis=1) | (got[:, 3] != 255)
        alpha = owner.alpha[at].astype(np.float64) * owner.opacity / 255
        clear_above = np.ones(len(want), bool)
        for upper in order[i+1:]:
            if upper.visible and upper.opacity:
                clear_above &= upper.alpha[at] == 0
        if before and owner.name in before:
            # Beneath a shade or a soft edge the last level is the upper thing's: kept by this one it would stay as a speck.
            under = ~clear_above & (before[owner.name][0][at][:, 3] > 0)
            far = under & missing & (np.abs(got[:, :3].astype(np.int16) - want).max(axis=1) > 1)
            for upper in reversed(order[i+1:]):
                if not far.any():
                    break
                here = far & (upper.alpha[at] > 0) if upper.visible and upper.opacity else np.zeros_like(far)
                if here.any():
                    on_top.setdefault(upper.name, []).append((tuple(axis[here] for axis in at), want[here]))
                    far &= ~here
            missing &= ~under
        open_ground = missing & (alpha < 1) & clear_above
        n_ground = 0
        ground_names = []
        if layers.space == "srgb" and owner.blend == "normal" and not _corrected(layers):
            chosen = np.clip(np.rint((want - owner.rgba[at][:, :3] * alpha[:, None])
                                     / np.maximum(1 - alpha[:, None], 1e-6)), 0, 255).astype(np.uint8)
            for ground in reversed(order[:i]):
                if not ground.visible or not ground.opacity or not open_ground.any():
                    continue
                stored = ground.rgba[at]
                if ground_roles is not None and ground.role not in ground_roles:
                    open_ground &= stored[:, 3] == 0
                    continue
                if ground.blend == "normal" and ground.opacity == 1:
                    close = np.abs(chosen.astype(np.int16) - stored[:, :3]).max(axis=1) <= ground_limit
                    take = open_ground & close & (stored[:, 3] == 255)
                    if not take.any():
                        open_ground &= stored[:, 3] == 0
                        continue
                    pos = tuple(axis[take] for axis in at)
                    writable(ground).rgba[pos[0], pos[1], :3] = chosen[take]
                    fixed = (_composed(layers, pos)[:, :3] == want[take]).all(axis=1)
                    ground.rgba[pos[0][~fixed], pos[1][~fixed], :3] = stored[take][~fixed, :3]
                    missing[np.flatnonzero(take)[fixed]] = False
                    n_ground += int(fixed.sum())
                    if fixed.any():
                        ground_names.append(ground.name)
                open_ground &= stored[:, 3] == 0
        pos = tuple(axis[missing] for axis in at)
        overlap = missing & ~clear_above
        if missing.any():
            patch = rest_patch(layers, owner, pos, want[missing], suffix="rim_rest")
            if overlap.any():
                wherever = np.zeros_like(region)
                wherever[tuple(axis[overlap] for axis in at)] = True
                restore_exact(layers, source, 0, where=wherever, colour_owner=patch.name)
                at_overlap = tuple(axis[overlap] for axis in at)
                left = (_composed(layers, at_overlap)[:, :3] != want[overlap]).any(axis=1)
                overlap[overlap] = left
                if left.any():
                    failed = tuple(axis[overlap] for axis in at)
                    patch.rgba[failed] = 0
                    _rest_patch_box(layers, patch)
                    rest_patch(layers, owner, failed, want[overlap], top=True, suffix="rim_rest")
        facts[owner.name] = {"ground": n_ground, "rest_only": int(missing.sum())}
        if overlap.any():
            facts[owner.name]["overlapping_rest"] = int(overlap.sum())
        if ground_names:
            facts[owner.name]["ground_layers"] = ground_names
    casters = {p["name"]: p.get("of") for p in (layers.tree or {}).get("parts", ()) if p.get("role") == "shadow"}
    whole = {}
    for name, found in on_top.items():
        carrier = layers.rest_patch_carrier(layers.get(name)) or casters.get(name)
        whole.setdefault(carrier if carrier in layers.names() else name, []).extend(found)
    for name, found in whole.items():
        at = tuple(np.concatenate([pos[k] for pos, _ in found]) for k in (0, 1))
        rest_patch(layers, layers.get(name), at, np.concatenate([want for _, want in found]), top=True, suffix="rim_rest")
        facts.setdefault(name, {})["over_others"] = len(at[0])
    return facts


def _cover(layers, at, want, got, boxes):
    """Bring the opacity of the stack at `at` to `want` (n, 0 to 255) by the normal layer that shows most there. Colour cannot
    mend opacity: a black pixel half there is right over black and wrong over white. A haze owns nothing and stays (`OWNED`)."""
    import numpy as np

    rows, free, best, pick = [], np.ones(len(want)), np.zeros(len(want)), np.full(len(want), -1)
    for layer, box in reversed(boxes):
        if box is None:
            continue
        a = layer.alpha[at] / 255.0 * layer.opacity
        if layer.blend == "normal":
            more = a * free > best + 1e-9
            best, pick = np.where(more, a * free, best), np.where(more, len(rows), pick)
        rows.append((layer, a))
        free = free * (1 - a)
    ask = (got != want) & ((got > want) | (got >= OWNED * want))
    for i, (layer, _) in enumerate(rows):
        own = np.flatnonzero(ask & (pick == i))
        if not len(own):
            continue
        rest = np.prod([1 - a[own] for k, (_, a) in enumerate(rows) if k != i] or [np.ones(len(own))], axis=0)
        new = (1 - (1 - want[own] / 255.0) / np.maximum(rest, 1e-9)) / layer.opacity
        can = (new >= 0) & (new <= 1 + 1e-9)
        writable(layer).rgba[at[0][own[can]], at[1][own[can]], 3] = np.rint(np.minimum(new[can], 1) * 255).astype(np.uint8)


def restore_exact(layers, source, tolerance=REST, where=None, *, bounds=None, colour_owner=None):
    """Correct pixels where the stack does not recomposite to the source within `tolerance`, over black or over white, as
    `rest_error` judges it. Returns their count. Opacity is mended first, then colour.

    Only the visible normal layer that shows most at a pixel changes, by the colour that makes the composite right.
    Where no 8-bit colour does, every normal layer that still shows there takes the source colour (divided by the
    Multiply layers above it). Pixels hidden by the layers above keep their colour, so a fill never receives the
    picture in front of it. `where` limits it to some pixels. Optional `bounds` maps layers to windows containing all
    their nonzero alpha. With `colour_owner` only that layer may change colour, and opacity stays fixed."""
    import numpy as np

    src = np.asarray(source)

    def solid(want):
        return want[..., 3] if want.shape[-1] == 4 else np.full(want.shape[:-1], 255, np.uint8)

    def short(comp, want, tolerance=tolerance):
        """The colour that is missing (n, 3), and where it is more than allowed (n)."""
        want = want.astype(np.float64)
        diff = want[..., :3] * (want[..., 3:4] / 255.0 if want.shape[-1] == 4 else 1.0) - comp[..., :3] * (comp[..., 3:4] / 255.0)
        return diff, np.abs(diff).max(axis=-1) > tolerance

    comp, bad = shown(layers, bounds=bounds), np.zeros(src.shape[:2], bool)
    for y in range(0, len(src), 256):
        got, want = comp[y:y+256], src[y:y+256]
        opaque = got[..., 3] == 255
        if want.shape[-1] == 4:
            opaque &= want[..., 3] == 255
        diff = np.abs(want[..., :3].astype(np.int16) - got[..., :3])
        bad[y:y+256] = (diff > tolerance).any(axis=-1)
        if not opaque.all():
            partial = ~opaque
            black, off = short(got[partial], want[partial])
            white = black + (got[partial][:, 3:].astype(np.float64) - solid(want[partial])[:, None])
            bad[y:y+256][partial] = off | (np.abs(white).max(axis=-1) > tolerance)
    if where is not None:
        bad &= where
    if not bad.any():
        return 0
    at = np.nonzero(bad)                                     # work on these pixels only: large stacks have many layers
    colour, had, asked = src[..., :3][at].astype(np.float64), comp[at], solid(src[at]).astype(np.float64)
    del comp, bad

    boxes = _boxes(layers, bounds)
    if colour_owner is None and (had[:, 3] != asked).any():
        _cover(layers, at, asked, had[:, 3].astype(np.float64), boxes)
        had = _composed(layers, at, boxes)
    diff = short(had, src[at])[0]

    def missing(tolerance=tolerance):
        return short(_composed(layers, at, boxes), src[at], tolerance)

    trans, factor = np.ones(len(colour)), np.ones((len(colour), 3))
    rows, best, pick = [], np.zeros(len(colour)), np.full(len(colour), -1)
    for layer in reversed(layers.ordered()):
        if not layer.visible:
            continue
        a = layer.alpha[at] / 255.0 * layer.opacity
        if layer.blend == "multiply":
            factor = factor * (1 - a[:, None] + a[:, None] * layer.rgba[..., :3][at] / 255.0)
        elif layer.blend == "normal":
            share = a * trans
            if colour_owner is None or layer.name == colour_owner:
                more = share > best + 1e-9                   # ties go to the upper layer
                best, pick = np.where(more, share, best), np.where(more, len(rows), pick)
                rows.append((layer, share, factor))
            trans = trans * (1 - a)

    def settle(diff, some):
        for i, (layer, share, fac) in enumerate(rows):
            want = layer.rgba[..., :3][at] + diff / np.maximum(share[:, None] * fac, 1e-3)
            own = some & (pick == i) & ((want >= -0.5) & (want <= 255.5)).all(axis=1)
            if own.any():
                writable(layer).rgba[at[0][own], at[1][own], :3] = np.clip(np.rint(want[own]), 0, 255).astype(np.uint8)

    settle(diff, np.ones(len(colour), bool))
    if colour_owner is not None:
        return len(colour)
    left = missing(max(tolerance, REST))[1]              # what is left by rounding alone is no reason to repaint
    for layer, share, fac in rows if left.any() else ():
        own = left & (share > SHOWS)
        if own.any():
            writable(layer).rgba[at[0][own], at[1][own], :3] = np.clip(np.rint(colour[own] / np.maximum(fac[own], 1e-3)), 0, 255).astype(np.uint8)
    if left.any():                                           # a layer too faint for the fallback may still add a level or two
        diff, bad = missing()
        settle(diff, left & bad)
    return len(colour)


def mark_hidden(layers, threshold=0.5):
    """Keep `completed` only where a layer is hidden at least `threshold` by the layers above."""
    hidden = layers.hidden_masks(threshold)
    for layer in layers.layers:
        if layer.completed is not None:
            layer.completed &= hidden[layer.name]
    return layers


def mismatched_seen_islands(
    source_rgb,
    painted_rgb,
    seen_mask,
    whole_mask,
    cover_mask,
    *,
    max_share: float = 0.08,
    max_px: int = 6000,
    tone_de: float = 10.0,
    light_dl: float = 7.0,
):
    """Find small disconnected `seen` islands (e.g. between bars or pickets) whose light or tone
    in `source_rgb` disagrees with the surrounding painted area in `painted_rgb`.

    Those islands are painted over in the finished thing layer while the original source pixels
    remain on a seen layer so the resting composite stays exact.
    Returns `(replace_mask_bool, info)`.
    """
    import cv2
    import numpy as np

    src = np.asarray(source_rgb, dtype=np.uint8)[..., :3]
    pnt = np.asarray(painted_rgb, dtype=np.uint8)[..., :3]
    seen = np.asarray(seen_mask, dtype=bool)
    whole = np.asarray(whole_mask, dtype=bool)
    cov = np.asarray(cover_mask, dtype=bool)
    h, w = seen.shape
    replace = np.zeros((h, w), dtype=bool)
    details = []
    if not seen.any() or not cov.any():
        return replace, {"islands": 0, "pixels": 0, "details": details}

    n_cc, lab_cc, stats, _ = cv2.connectedComponentsWithStats(seen.astype(np.uint8), connectivity=8)
    if n_cc <= 2:
        return replace, {"islands": 0, "pixels": 0, "details": details}

    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)]
    total_seen = int(sum(areas))
    largest_id = 1 + int(np.argmax(areas))

    def _to_lab(arr):
        l = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2LAB).astype(np.float32)
        l[..., 0] *= 100.0 / 255.0
        l[..., 1] -= 128.0
        l[..., 2] -= 128.0
        return l

    lab_src = _to_lab(src)
    lab_pnt = _to_lab(pnt)
    painted_area = whole & (cov | ~seen)

    for cid in range(1, n_cc):
        if cid == largest_id:
            continue
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 12 or area > int(max_px) or (area / max(1, total_seen)) > float(max_share):
            continue
        isl = lab_cc == cid
        r = max(4, min(14, int(round((area ** 0.5) * 0.35))))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        ring = (cv2.dilate(isl.astype(np.uint8), k) > 0) & ~isl & painted_area
        if int(ring.sum()) < 16:
            continue
        med_src = np.median(lab_src[isl], axis=0)
        med_pnt = np.median(lab_pnt[isl], axis=0)
        med_ring = np.median(lab_pnt[ring], axis=0)
        d_src = float(np.linalg.norm(med_src - med_ring))
        dl_src = float(abs(med_src[0] - med_ring[0]))
        d_pnt = float(np.linalg.norm(med_pnt - med_ring))
        rim_in = isl & (cv2.dilate(ring.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        rim_out = ring & (cv2.dilate(isl.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        if int(rim_in.sum()) >= 6 and int(rim_out.sum()) >= 6:
            d_rim_src = float(np.linalg.norm(np.median(lab_src[rim_in], axis=0) - np.median(lab_pnt[rim_out], axis=0)))
            d_rim_pnt = float(np.linalg.norm(np.median(lab_pnt[rim_in], axis=0) - np.median(lab_pnt[rim_out], axis=0)))
        else:
            d_rim_src, d_rim_pnt = d_src, d_pnt
        differs = (d_src >= float(tone_de)) or (dl_src >= float(light_dl)) or (d_rim_src >= float(tone_de) * 1.15)
        improves = (d_pnt < d_src * 0.85) or (d_rim_pnt < d_rim_src * 0.80)
        if differs and improves:
            replace |= isl
            x, y, bw, bh = (int(stats[cid, k_s]) for k_s in (
                cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT,
            ))
            details.append({
                "box": [x, y, x + bw, y + bh],
                "area_px": area,
                "src_ring_de": round(d_src, 2),
                "src_ring_dl": round(dl_src, 2),
                "pnt_ring_de": round(d_pnt, 2),
            })

    return replace, {"islands": len(details), "pixels": int(replace.sum()), "details": details}


def drop_loose_crumbs(alpha, *, min_area: int = 32, max_share: float = 0.004, gap_px: int = 6, outline=None):
    """Drop tiny detached crumbs outside the finished outline of an alpha mask (uint8 0..255 or float 0..1).

    When `outline` (bool (H, W)) is given, any component overlapping `outline` is preserved (keeping finder-named
    small parts such as sparks, beads, or drops), while small detached blobs completely outside `outline` are dropped.
    Returns `(cleaned_alpha, {"dropped_components": int, "dropped_pixels": int, "dropped_mask": bool (H, W)})`.
    """
    import cv2
    import numpy as np

    arr = np.asarray(alpha)
    is_float = np.issubdtype(arr.dtype, np.floating)
    out = arr.copy()
    mask = (arr >= 0.04) if is_float else (arr >= 10)
    if not mask.any():
        return out, {"dropped_components": 0, "dropped_pixels": 0, "dropped_mask": np.zeros(arr.shape[:2], dtype=bool)}

    n_cc, lab_cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n_cc <= 2:
        return out, {"dropped_components": 0, "dropped_pixels": 0, "dropped_mask": np.zeros(arr.shape[:2], dtype=bool)}

    areas = np.array([int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)], dtype=np.int64)
    largest = int(areas.max())
    lim = max(int(min_area), int(round(float(max_share) * largest)))
    if outline is not None:
        touch_outline = cv2.dilate(np.asarray(outline, bool).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        keep_ids = set(int(v) for v in np.unique(lab_cc[touch_outline]) if v > 0)
        dropped = np.zeros(arr.shape[:2], dtype=bool)
        n_drop = 0
        for cid in range(1, n_cc):
            if cid in keep_ids or areas[cid - 1] >= lim:
                continue
            dropped |= lab_cc == cid
            n_drop += 1
    else:
        big_ids = [i + 1 for i, a in enumerate(areas) if a >= lim]
        if not big_ids:
            big_ids = [1 + int(np.argmax(areas))]
        big_mask = np.isin(lab_cc, big_ids)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(gap_px) + 1, 2 * int(gap_px) + 1))
        near_big = cv2.dilate(big_mask.astype(np.uint8), k) > 0

        dropped = np.zeros(arr.shape[:2], dtype=bool)
        n_drop = 0
        for cid in range(1, n_cc):
            if cid in big_ids:
                continue
            comp = lab_cc == cid
            if not (comp & near_big).any():
                dropped |= comp
                n_drop += 1

    if dropped.any():
        out[dropped] = 0.0 if is_float else 0
    return out, {
        "dropped_components": n_drop,
        "dropped_pixels": int(dropped.sum()),
        "dropped_mask": dropped,
    }

"""What a cut leaves of the subject in the layers behind it: glow, thin strands, whiskers, a dark or light outline.

`find` marks visible scene pixels near the subject that differ from their own layer further out and touch the subject.
A soft cut also mixes the subject into the scene under its half transparent rim (`rim`).
`take` hands both to the nearest subject layer, so a fill sees them as hidden and draws clean scene there. After the
fill, `soften` gives them the least opacity that still shows the original picture over the new scene; the rim keeps at
least the opacity the cut gave it.
"""

from __future__ import annotations

REF_SIDE = 1024.0         # longer canvas side (px) where OUTLINE and FRONT keep their 3-px values
OUTLINE = 3               # px at REF_SIDE around the whole subject that always go with it: the cut's own mixed edge
NEARBY = (0.0025, 10)     # of the longer side, and levels: a colour the new scene shows this close by is scenery
FRONT = 3                 # px at REF_SIDE of the edge of a layer in front of the subject that hold both


def _px(width, shape):
    return max(width, round(width * max(shape) / REF_SIDE))
DIM = 6                   # 8-bit levels: a fainter difference stays in the scene. On bright paper it would need opaque white dots
APART = 10                # levels from which the new scene differs from the picture in kind
AROUND = (0.02, 25)       # of the longer side, and levels: how far out, and how closely, kept scenery shows its own colours
STUB = 40                 # levels: right at the edge only a difference this strong, away from the subject's colour, is scenery
SPOT = 0.0045             # of the longer side: what is left of a mark smaller than this square is dust
HELD = (0.05, 0.95, 0.05) # cover between which a soft cut may hold something in front, and how far (of the longer side) to compare
OWN = (14, 1.5)           # levels: this close to a scenery colour, and that much further from the subject's own
STEP_COLOUR = 10          # levels a comparison colour counts worse from the far end of that distance
SEAM = 0.03               # of the longer side: the new scene's tone meets the kept scene's over this
ROUNDS = 250
VEIL = 0.1                # opacity this far from none and from full, over a broad place, is reported
SAMPLE = 61               # pixels along the seam whose median gives its tone
REDRAWN = 0.5             # below this share of one direction in the change, only the scene's own texture was drawn anew
EVEN = (1.5, 8, 24)       # levels: spread of a scene that counts as plain paper; a ghost on it, broad or as a thin line
FLAT = 0.3                # share of the subject's own grain under which a guessed patch shows nothing
SAME = 12.0               # CIELAB: a guessed piece this near to the object's own colour beside it stays the object's
SOLID = 0.4               # least opacity of a piece that may be a thing and no veil
RING = 0.006              # of the longer side: how far outside its cut a scene object's own ink line is looked for
KEEP = 2                  # 8-bit levels a new scene pixel may differ from the picture without the subject keeping a veil
BAND = 0.045              # of the longer side: how far from the subject leftovers are looked for
STEP = 5.0                # CIELAB distance from the layer's own colour further out
FAINT = (2.0, 1.5)        # a glow that joins a clear leftover counts from this distance, and this many times the usual
RIM = 0.012               # of the longer side: how far out scraps in the subject's own colour are looked for
LIKE = 0.5                # a scrap is this much nearer to the subject's colour than to the scene's
THIN = 0.004              # of the longer side: strands up to twice this wide are followed to twice the band
USUAL = 2.0               # times the layer's usual distance there, so texture and scenery stay
LOCAL = 2.0               # mean distance near a pixel to the distance most of its surroundings keep within
PASSING = 0.3             # a mark this wide at the end of the band, against its width at the subject, is scenery
WHOLE = 0.998             # subject cover from which nothing of the scene mixes into a pixel
EDGE = 0.004              # of the longer side: the new scene eases in over this, inside a margin 1.5 times as wide
MIN_KNOWN = 400


import cv2
import numpy as np
from layer_own import to_lab as _lab


def _mask_box(mask):

    ys = np.flatnonzero(mask.any(axis=1))
    if not len(ys):
        return None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    xs = np.flatnonzero(mask[y0:y1].any(axis=0))
    return y0, y1, int(xs[0]), int(xs[-1]) + 1


def _reflect101_indices(n: int, pad: int):

    idx = np.arange(-pad, n + pad)
    if n == 1:
        idx[:] = 0
        return idx
    period = 2 * (n - 1)
    idx = np.abs(idx) % period
    return np.where(idx >= n, period - idx, idx)


def _gaussian_roi(arr_crop, full_shape, support_box, out_box, sigma: float, cache: dict):
    """Exact match to `cv2.GaussianBlur(full, (0, 0), sigma)[out_box]` where `full` is zero outside `support_box`.

    `arr_crop` holds `full[support_box]` (float32, 2D or 3D). Uses separable 1D FFT convolution with OpenCV's
    exact `CV_32F` kernel and `BORDER_REFLECT_101` padding, evaluating only support rows and output columns.
    """
    from scipy import fft

    h, w = full_shape
    sy0, sy1, sx0, sx1 = support_box
    oy0, oy1, ox0, ox1 = out_box
    ksize = int(round(sigma * 8.0 + 1.0)) | 1
    half = ksize // 2

    if ksize <= 15:
        full = np.zeros((h, w, *arr_crop.shape[2:]), dtype=np.float32)
        full[sy0:sy1, sx0:sx1] = arr_crop
        return cv2.GaussianBlur(full, (0, 0), sigma)[oy0:oy1, ox0:ox1]

    def plan(length):
        key = (length, ksize, sigma)
        got = cache.get(key)
        if got is None:
            idx = _reflect101_indices(length, half)
            nfft = fft.next_fast_len(len(idx))
            kern = cv2.getGaussianKernel(ksize, sigma, cv2.CV_64F).ravel()
            kbuf = np.zeros(nfft, dtype=np.float64)
            kbuf[:half + 1] = kern[half:]
            kbuf[nfft - half:] = kern[:half]
            kf = fft.rfft(kbuf)
            got = (idx, nfft, kf)
            cache[key] = got
        return got

    # 1. Horizontal pass on the support rows [sy0:sy1], keeping only output columns [ox0:ox1].
    idx_x, nfft_x, kf_x = plan(w)
    row_full = np.zeros((sy1 - sy0, w, *arr_crop.shape[2:]), dtype=np.float64)
    row_full[:, sx0:sx1] = arr_crop
    pad_x = np.take(row_full, idx_x, axis=1)
    sh_x = [1] * pad_x.ndim
    sh_x[1] = len(kf_x)
    conv_x = fft.irfft(fft.rfft(pad_x, n=nfft_x, axis=1) * kf_x.reshape(sh_x), n=nfft_x, axis=1)
    sub_h = conv_x[:, half + ox0:half + ox1]

    # 2. Vertical pass on the output columns [ox0:ox1], keeping only output rows [oy0:oy1].
    idx_y, nfft_y, kf_y = plan(h)
    col_full = np.zeros((h, ox1 - ox0, *arr_crop.shape[2:]), dtype=np.float64)
    col_full[sy0:sy1] = sub_h
    pad_y = np.take(col_full, idx_y, axis=0)
    sh_y = [1] * pad_y.ndim
    sh_y[0] = len(kf_y)
    conv_y = fft.irfft(fft.rfft(pad_y, n=nfft_y, axis=0) * kf_y.reshape(sh_y), n=nfft_y, axis=0)
    return conv_y[half + oy0:half + oy1].astype(np.float32, copy=False)


def _nearest_figure_owner(figures, mask):
    """Per-pixel index in `figures` of the nearest `alpha > 127` pixel (ties to smallest index), -1 outside `mask`.

    Runs one global EDT plus an exact bounding-box-filtered boundary tie-breaker instead of O(N_figures) full EDTs.
    """
    from scipy import ndimage
    from scipy.spatial import cKDTree

    seed = np.full(mask.shape, -1, np.int32)
    fig_boxes = [None] * len(figures)
    for i in range(len(figures) - 1, -1, -1):
        la = figures[i]
        box = la.bbox()
        if box is None:
            continue
        x0, y0, x1, y1 = box
        sub = la.alpha[y0:y1, x0:x1] > 127
        fbox = _mask_box(sub)
        if fbox is None:
            continue
        by0, by1, bx0, bx1 = y0 + fbox[0], y0 + fbox[1], x0 + fbox[2], x0 + fbox[3]
        fig_boxes[i] = (by0, by1, bx0, bx1)
        seed[by0:by1, bx0:bx1][la.alpha[by0:by1, bx0:bx1] > 127] = i

    if not (seed >= 0).any():
        return np.where(mask, 0, -1)

    iy, ix = ndimage.distance_transform_edt(seed < 0, return_distances=False, return_indices=True)
    my, mx = np.nonzero(mask)
    own = seed[iy[my, mx], ix[my, mx]]
    d2 = (my - iy[my, mx]).astype(np.int64) ** 2 + (mx - ix[my, mx]).astype(np.int64) ** 2
    for j, box in enumerate(fig_boxes):
        if box is None:
            continue
        by0, by1, bx0, bx1 = box
        higher = (own > j) & (d2 > 0)
        if not higher.any():
            continue
        dy = np.maximum(0, np.maximum(by0 - my, my - (by1 - 1)))
        dx = np.maximum(0, np.maximum(bx0 - mx, mx - (bx1 - 1)))
        cand = higher & ((dy.astype(np.int64) ** 2 + dx.astype(np.int64) ** 2) <= d2)
        if not cand.any():
            continue
        cand_idx = np.flatnonzero(cand)
        sub = figures[j].alpha[by0:by1, bx0:bx1] > 127
        border = sub & ~ndimage.binary_erosion(sub, border_value=0)
        py, px = np.nonzero(border)
        pts = np.column_stack([py + by0, px + bx0])
        _, q_idx = cKDTree(pts).query(np.column_stack([my[cand_idx], mx[cand_idx]]))
        ny, nx = pts[q_idx, 0], pts[q_idx, 1]
        cand_d2 = (my[cand_idx] - ny).astype(np.int64) ** 2 + (mx[cand_idx] - nx).astype(np.int64) ** 2
        tie = cand_d2 <= d2[cand_idx]
        own[cand_idx[tie]] = j
        d2[cand_idx[tie]] = cand_d2[tie]
    owner = np.full(mask.shape, -1, np.int32)
    owner[my, mx] = own
    return owner


def find(ls, subject, *, _seen=None, _whole=None):
    """bool (H, W): visible pixels of scene layers behind the subject that still show it."""
    from scipy import ndimage

    h, w = ls.height, ls.width
    out = np.zeros((h, w), bool)
    ordered = ls.ordered()
    figures = [la for la in ordered if la.name in subject and la.blend == "normal"]
    if not figures:
        return out
    cover = np.zeros((h, w), bool)
    for la in figures:
        box = la.bbox()
        if box is not None:
            x0, y0, x1, y1 = box
            cover[y0:y1, x0:x1] |= la.alpha[y0:y1, x0:x1] > 0
    if not cover.any() or cover.all():
        return out
    top, side = max(la.z for la in figures), max(h, w)
    dist = ndimage.distance_transform_edt(~cover)
    band = (dist > 0) & (dist <= side * BAND)
    seen = ls.visible_masks() if _seen is None else _seen
    whole_rgb = np.asarray(ls.composite())[..., :3] if _whole is None else _whole
    picture, figure = _lab(whole_rgb), []
    for deep in (2, 6):                                 # the subject's colours nearest to each pixel
        inner = ndimage.binary_erosion(cover, iterations=deep)
        iy, ix = ndimage.distance_transform_edt(~(inner if inner.any() else cover), return_distances=False,
                                                return_indices=True)
        figure.append(picture[iy, ix])

    faint, behind = out.copy(), out.copy()
    sigma1, sigma4 = side * BAND, side * BAND * 4
    r_thin = max(1, round(side * THIN))
    disk_thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_thin + 1, 2 * r_thin + 1))
    fft_cache = {}
    for la in ordered:
        if la.name in subject or la.blend != "normal" or la.role == "shadow" or la.z > top:
            continue
        box = la.bbox()
        if box is None:
            continue
        bx0, by0, bx1, by1 = box
        own_sub = seen[la.name][by0:by1, bx0:bx1] > 0.5
        obox = _mask_box(own_sub)
        if obox is None:
            continue
        oy0, oy1, ox0, ox1 = by0 + obox[0], by0 + obox[1], bx0 + obox[2], bx0 + obox[3]
        own_c = seen[la.name][oy0:oy1, ox0:ox1] > 0.5
        behind[oy0:oy1, ox0:ox1] |= own_c
        band_c = band[oy0:oy1, ox0:ox1]
        if not (own_c & band_c).any():
            continue
        dist_c = dist[oy0:oy1, ox0:ox1]
        lab_c = _lab(la.rgba[oy0:oy1, ox0:ox1, :3])
        own_box = (oy0, oy1, ox0, ox1)
        # scraps at the cut are compared with the scene right there: a gap between arm and body has nothing further out
        own_f = own_c.astype(np.float32)
        own_pack = np.concatenate([lab_c * own_f[..., None], own_f[..., None]], axis=2)
        own_blur = _gaussian_roi(own_pack, (h, w), own_box, own_box, sigma1, fft_cache)
        off_c = np.linalg.norm(lab_c - own_blur[..., :3] / np.maximum(own_blur[..., 3], 1e-4)[..., None], axis=2)
        like_c = np.minimum.reduce([np.linalg.norm(lab_c - c[oy0:oy1, ox0:ox1], axis=2) for c in figure])
        out[oy0:oy1, ox0:ox1] |= own_c & (dist_c > 0) & (dist_c <= side * RIM) & (off_c > 2 * STEP) & (like_c < LIKE * off_c)

        far_c = own_c & (dist_c > side * BAND * 2)
        if far_c.sum() < MIN_KNOWN:
            far_c = own_c & (dist_c > side * BAND)
            if far_c.sum() < MIN_KNOWN:
                continue
        fbox_rel = _mask_box(far_c)
        fy0, fy1, fx0, fx1 = oy0 + fbox_rel[0], oy0 + fbox_rel[1], ox0 + fbox_rel[2], ox0 + fbox_rel[3]
        far_box = (fy0, fy1, fx0, fx1)
        rfy0, rfy1, rfx0, rfx1 = fbox_rel
        far_f = far_c[rfy0:rfy1, rfx0:rfx1].astype(np.float32)
        far_lab_pack = np.concatenate([lab_c[rfy0:rfy1, rfx0:rfx1] * far_f[..., None], far_f[..., None]], axis=2)
        near_pack = _gaussian_roi(far_lab_pack, (h, w), far_box, own_box, sigma1, fft_cache)
        weight = near_pack[..., 3]
        need_wide = bool((own_c & (weight <= 1e-4)).any())
        if need_wide:
            wide_pack = _gaussian_roi(far_lab_pack, (h, w), far_box, own_box, sigma4, fft_cache)
            wider = wide_pack[..., 3]
            known_c = np.maximum(weight, wider) > 1e-4
            mean_lab = np.where((weight > 1e-4)[..., None],
                                near_pack[..., :3] / np.maximum(weight, 1e-4)[..., None],
                                wide_pack[..., :3] / np.maximum(wider, 1e-4)[..., None])
        else:
            wider = None
            known_c = weight > 1e-4
            mean_lab = near_pack[..., :3] / np.maximum(weight, 1e-4)[..., None]

        off_c = np.linalg.norm(lab_c - mean_lab, axis=2)
        ring_c = far_c & (dist_c <= side * BAND * 4)    # how far this layer's texture usually is from its smooth version
        ring_c = ring_c if ring_c.sum() >= MIN_KNOWN else far_c
        usual = float(np.percentile(off_c[ring_c], 90))
        # a calm wall beside a busy window is judged by the wall
        off_far = off_c[rfy0:rfy1, rfx0:rfx1].astype(np.float32) * far_f
        near_off = _gaussian_roi(off_far, (h, w), far_box, own_box, sigma1, fft_cache) / np.maximum(weight, 1e-4)
        if need_wide:
            wide_off = _gaussian_roi(off_far, (h, w), far_box, own_box, sigma4, fft_cache) / np.maximum(wider, 1e-4)
            local_off = np.where(weight > 1e-4, near_off, wide_off)
        else:
            local_off = near_off
        usual_c = np.minimum(usual, LOCAL * local_off)
        clear_c = known_c & own_c & (off_c > np.maximum(STEP, USUAL * usual_c))
        # Pad by r_thin for morphological opening so edge pixels match full-canvas morphology.
        my0, my1 = max(0, oy0 - r_thin), min(h, oy1 + r_thin)
        mx0, mx1 = max(0, ox0 - r_thin), min(w, ox1 + r_thin)
        clear_pad = np.zeros((my1 - my0, mx1 - mx0), np.uint8)
        clear_pad[oy0 - my0:oy1 - my0, ox0 - mx0:ox1 - mx0] = clear_c
        opened = cv2.morphologyEx(clear_pad, cv2.MORPH_OPEN, disk_thin)[oy0 - my0:oy1 - my0, ox0 - mx0:ox1 - mx0].astype(bool)
        thin_c = clear_c & ~opened
        dim_c = known_c & own_c & (off_c > np.maximum(FAINT[0], FAINT[1] * usual_c))
        scenery_c = passes_by(clear_c, dist_c, side * BAND)
        out[oy0:oy1, ox0:ox1] |= (clear_c & band_c & ~scenery_c
                                  | thin_c & (dist_c > 0) & (dist_c <= side * BAND * 2) & ~passes_by(thin_c, dist_c, side * BAND * 2))
        faint[oy0:oy1, ox0:ox1] |= dim_c & band_c & ~scenery_c & ~passes_by(dim_c, dist_c, side * BAND)
    out = ndimage.binary_propagation(out, mask=out | faint)
    joined, count = ndimage.label(out | cover, np.ones((3, 3), int))
    keep = np.zeros(count + 1, bool)
    keep[np.unique(joined[cover])] = True
    keep[0] = False
    out &= keep[joined]
    out = ndimage.binary_dilation(out, iterations=max(1, round(side * EDGE * 1.5))) | (dist <= _px(OUTLINE, dist.shape))
    return out & behind & ~cover


def passes_by(marks, dist, limit):
    """The parts of `marks` within `limit` px of the subject that run on past it: a shelf, a roof edge or a plant behind
    the subject. What the subject left ends near it."""
    from scipy import ndimage

    start = OUTLINE + 2                                 # marks joined only by the subject's own outline are judged apart
    parts, count = ndimage.label(marks & (dist > start) & (dist <= limit), np.ones((3, 3), int))
    on = ndimage.binary_dilation(marks & (dist > limit), np.ones((3, 3), bool))
    size = lambda m: np.bincount(parts[m], minlength=count + 1)  # noqa: E731
    gone = size(on) >= np.maximum(1, PASSING * size(dist < start + 2))
    gone[0] = False
    return gone[parts]


def rim(ls, figures):
    """(bool (H, W): pixels an opaque scene shows through because the subject covers them only partly, that cover)."""

    clear, behind = np.ones((ls.height, ls.width)), np.zeros((ls.height, ls.width), bool)
    for la in figures:
        clear *= 1 - la.alpha / 255.0 * la.opacity
    low = min(la.z for la in figures)
    names = {la.name for la in figures}
    for la in ls.layers:
        if la.name not in names and la.blend == "normal" and la.role != "shadow" and la.z < low:
            behind |= la.alpha == 255
    cover = 1 - clear
    return behind & (cover > 0) & (cover < WHOLE), cover


def own_shadows(ls, subject):
    """The Multiply layers that hold a shadow the subject casts (one without a known caster counts)."""
    return [la for la in ls.ordered() if la.role == "shadow" and la.blend == "multiply" and la.visible and la.opacity == 1
            and (la.name in subject or (la.source or {}).get("caster") in (None, "", *subject))]


def take(ls, subject, rims=()):
    """Give the leftovers to the nearest subject layer, opaque. Returns what `soften` needs, or None.
    The floor under the subject's own separated shadow holds an estimate of its lit colours. It is taken too, so the
    fill draws it, and the model sees the picture's real shadow and removes it with the subject. `rims`: what `borrow`
    returned; an object's own ink is no shadowed floor."""
    from scipy import ndimage

    ordered = ls.ordered()
    figures = [la for la in ordered if la.name in subject and la.blend == "normal"]
    whole = np.asarray(ls.composite())[..., :3].copy()
    seen_initial = ls.visible_masks() if figures else None
    mask = find(ls, subject, _seen=seen_initial, _whole=whole)
    dark, shadows, fronts, mixed = np.zeros_like(mask), {}, {}, np.zeros_like(mask)
    if figures:
        h, w = mask.shape
        fig_below = np.zeros_like(mask)
        pending_fig = np.zeros_like(mask)
        last_z = None
        has_fig_below = False
        for la in ordered:                              # the edge of a thing in front holds the subject's colour too
            if last_z is not None and la.z > last_z:
                fig_below |= pending_fig
                pending_fig[:] = False
                has_fig_below = has_fig_below or bool(fig_below.any())
            last_z = la.z
            if la.name in subject:
                if la.blend == "normal":
                    box = la.bbox()
                    if box is not None:
                        x0, y0, x1, y1 = box
                        pending_fig[y0:y1, x0:x1] |= la.alpha[y0:y1, x0:x1] > 127
                continue
            if la.blend != "normal" or la.role in ("background", "shadow") or not has_fig_below:
                continue
            box = la.bbox()
            if box is None:
                continue
            x0, y0, x1, y1 = box
            front = _px(FRONT, (h, w))
            py0, py1 = max(0, y0 - front), min(h, y1 + front)
            px0, px1 = max(0, x0 - front), min(w, x1 + front)
            seen_sub = fig_below[py0:py1, px0:px1] & (la.alpha[py0:py1, px0:px1] < 128)
            if not seen_sub.any():
                continue
            edge_sub = (la.alpha[py0:py1, px0:px1] > 0) & ndimage.binary_dilation(seen_sub, iterations=front)
            if edge_sub.any():
                fronts[la.name] = la.rgba.copy()
                la.rgba[py0:py1, px0:px1][edge_sub, 3] = 0
                mask[py0:py1, px0:px1] |= edge_sub
                mixed[py0:py1, px0:px1] |= edge_sub
        shown = ls.visible_masks() if fronts else seen_initial
        first = min(la.z for la in figures)
        floor = np.zeros(mask.shape, bool)              # opaque scene in view, behind the whole subject
        for la in ls.layers:
            if la.blend == "normal" and la.name not in subject and la.z < first:
                box = la.bbox()
                if box is not None:
                    x0, y0, x1, y1 = box
                    floor[y0:y1, x0:x1] |= (la.alpha[y0:y1, x0:x1] == 255) & (shown[la.name][y0:y1, x0:x1] > WHOLE)
        for la in own_shadows(ls, subject):
            if la.z < first:
                dark |= ndimage.binary_dilation(la.alpha > 0, iterations=max(2, round(max(mask.shape) * EDGE))) & floor
                shadows[la.name] = la.alpha.copy()
        for state in rims:
            dark &= ~state["ring"]
        for name in shadows:
            ls.get(name).rgba[dark, 3] = 0
        mask |= dark
    soft, cover = np.zeros_like(mask), None
    if figures:
        soft, cover = rim(ls, figures)
        mask |= soft
        low = min(la.z for la in figures)
        for la in ordered:                              # a blend layer or a scene layer in front would count twice
            if la.z <= low or la.name in subject:
                continue
            box = la.bbox()
            if box is None:
                continue
            x0, y0, x1, y1 = box
            if la.name not in shadows and (la.blend != "normal" or la.role == "shadow"):
                mask[y0:y1, x0:x1] &= ~(la.alpha[y0:y1, x0:x1] > 0)
            else:
                mask[y0:y1, x0:x1] &= la.alpha[y0:y1, x0:x1] == 0
        gone = mask | (cover > 0)                       # on plain paper the faint halo beside the cut is the subject's too
        beside = ndimage.binary_dilation(gone, iterations=max(4, round(max(mask.shape) * EDGE))) & ~gone
        free = np.ones_like(mask)
        for la in ls.layers:
            if la.name not in subject and la.role != "background":
                box = la.bbox()
                if box is not None:
                    x0, y0, x1, y1 = box
                    free[y0:y1, x0:x1] &= la.alpha[y0:y1, x0:x1] == 0
        halo, paper = even(whole, free & ~gone & ~beside, beside & free)
        mask |= halo & (np.abs(whole - paper).max(axis=2) > KEEP)
    if not mask.any():
        return None
    picture = whole
    owner = _nearest_figure_owner(figures, mask)
    before = {la.name: fronts.get(la.name, la.rgba)[mask].copy() for la in ls.layers if la.name not in subject and la.blend == "normal"}
    for i, la in enumerate(figures):
        mine = owner == i
        la.rgba[mine, :3], la.rgba[mine, 3] = picture[mine], 255
    return {"mask": mask, "owner": owner, "names": [la.name for la in figures], "before": before, "picture": picture,
            "rim": soft & mask, "cover": cover, "dark": dark & mask, "shadows": shadows, "front": mixed & mask}


def _scene(ls, names):
    """float (H, W, 3): the picture without the layers `names`."""

    was = {la.name: la.visible for la in ls.layers}
    for la in ls.layers:
        la.visible = la.visible and la.name not in names
    out = np.asarray(ls.composite())[..., :3].astype(np.float32)
    for la in ls.layers:
        la.visible = was[la.name]
    return out


def redrawn(ls, state, drawn):
    """bool (H, W): taken pixels further out where the new scene differs from the picture only in texture. A glow, a
    strand or a leaf of the subject changes the mean colour around it; redrawn texture changes it both ways.
    `drawn`: the new scene before it was eased into the old one."""
    from scipy import ndimage

    new = _scene(ls, state["names"])
    mask = state["mask"]
    free = mask & ~state["rim"] & ~state["dark"] & (ndimage.distance_transform_edt(state["cover"] <= 0) > OUTLINE)
    off = (state["picture"].astype(np.float32) - new) * mask[..., None]
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), max(mask.shape) * EDGE)  # noqa: E731
    same = free & (np.linalg.norm(blur(off), axis=2) < REDRAWN * blur(np.linalg.norm(off, axis=2)))
    r = max(1, round(max(mask.shape) * EDGE))           # areas only: a spot this small may be a bit of a leaf
    disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))  # noqa: E731
    same = cv2.morphologyEx(same.astype(np.uint8), cv2.MORPH_OPEN, disk(r)).astype(bool)
    near, want = disk(max(1, round(max(mask.shape) * NEARBY[0]))), state["picture"].astype(np.float32)
    same |= free & ((want >= cv2.erode(new, near) - NEARBY[1]) & (want <= cv2.dilate(new, near) + NEARBY[1])).all(axis=2)
    same |= mask & ~state["dark"] & (np.abs(off).max(axis=2) <= DIM)
    same |= mask & ~state["dark"] & _misplaced(ls, state, drawn)
    parts, count = ndimage.label(mask & ~same, np.ones((3, 3), int))
    small = np.bincount(parts.ravel(), minlength=count + 1) < (max(mask.shape) * SPOT) ** 2
    small[0] = False
    same |= free & small[parts]
    parts, count = ndimage.label(free & ~same, np.ones((3, 3), int))        # dust that only touches the subject's edge
    small = np.bincount(parts.ravel(), minlength=count + 1) < (max(mask.shape) * SPOT) ** 2
    small[0] = False
    return same | small[parts]


def _misplaced(ls, state, drawn):
    """bool (H, W): scenery the model drew a little elsewhere: a bowl's rim, a rail, a plant. `drawn` is the
    new scene. The outer edge of what was taken is plain scenery, so a difference that runs out over it is the
    scene's own; a strand, a leaf or a glow of the subject ends before. Only colours of the scenery close by count."""
    from scipy import ndimage

    mask, picture = state["mask"], state["picture"]
    off = picture - drawn
    apart = np.abs(off).max(axis=2) > APART
    kept = np.zeros(mask.shape, bool)
    for name in state["before"]:
        kept |= ls.get(name).alpha == 255
    kept &= ~mask & (state["cover"] <= 0)
    near = state["cover"] > 0
    dist = ndimage.distance_transform_edt(~near)
    parts, count = ndimage.label(apart & mask & ~state["dark"] & (dist > OUTLINE), np.ones((3, 3), int))
    size = lambda m: np.bincount(parts[m], minlength=count + 1)  # noqa: E731
    out = size(ndimage.binary_dilation(kept, np.ones((3, 3), bool)))
    into = size(dist <= OUTLINE + 2)
    runs = out >= np.maximum(1, PASSING * into)
    runs[0] = False
    r = max(2, round(max(mask.shape) * AROUND[0]))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    low = cv2.erode(np.where(kept[..., None], picture, 255).astype(np.uint8), disk).astype(int)
    high = cv2.dilate(np.where(kept[..., None], picture, 0).astype(np.uint8), disk).astype(int)
    own = ((picture >= low - AROUND[1]) & (picture <= high + AROUND[1])).all(axis=2)
    found = runs[parts] & own
    inside, away = state["cover"] > 0.5, np.ones(mask.shape, bool)
    for deep in (2, 6):                                 # at the very edge a mixed pixel lies between scene and subject
        inner = ndimage.binary_erosion(inside, iterations=deep)
        if inner.any():
            iy, ix = ndimage.distance_transform_edt(~inner, return_distances=False, return_indices=True)
            away &= (off * (picture[iy, ix] - drawn)).sum(axis=2) <= 0
    away &= ~inside & (np.abs(off).max(axis=2) > STUB)      # a fainter one is the edge's own halo: it would show as an outline
    beside = ~near & ndimage.binary_dilation(found, iterations=OUTLINE + 1)
    return found | mask & (dist <= OUTLINE + 1) & own & (away | beside)


def _shade(ls, state):
    """Fit the subject's shadow layers to the newly drawn floor: picture = floor x shadow. The floor is no darker than
    the picture, so nothing is left for the subject's layers."""

    dark = state["dark"] & ~state["rim"]
    if not dark.any():
        return
    want, names = state["picture"][dark].astype(np.float32), list(state["shadows"])
    shown = ls.visible_masks()
    for name in state["before"]:
        la = ls.get(name)
        here = dark & (shown[name] > 0.5) & (la.alpha == 255)
        la.rgba[here, :3] = np.maximum(la.rgba[here, :3], state["picture"][here])
    floor = np.asarray(ls.composite())[..., :3][dark].astype(np.float32)
    share = np.clip(np.rint(255 * want / np.maximum(floor, 1)), 0, 255).astype(np.uint8)
    who = np.argmax([state["shadows"][n][dark] for n in names], axis=0)
    for i, name in enumerate(names):
        la = ls.get(name)
        now = la.rgba[dark]
        now[who == i, :3], now[who == i, 3] = share[who == i], np.where(share[who == i].min(axis=1) < 253, 255, 0)
        la.rgba[dark] = now


def places(marks, most=4):
    """[x, y, width, height] of the largest pieces of `marks`, small ones left out."""
    from scipy import ndimage

    parts, count = ndimage.label(marks, np.ones((3, 3), int))
    size = np.bincount(parts.ravel(), minlength=count + 1)[1:]
    boxes = ndimage.find_objects(parts)
    big = [i for i in np.argsort(-size, kind="stable")[:most] if size[i] >= (max(marks.shape) * SPOT * 2.5) ** 2]
    return [[int(boxes[i][1].start), int(boxes[i][0].start), int(boxes[i][1].stop - boxes[i][1].start),
             int(boxes[i][0].stop - boxes[i][0].start)] for i in big]


def soften(ls, state):
    """Undo the opacity of `take`: the least that shows the picture over the filled scene. The new scene eases into
    the old one at the outer edge. Returns facts; `see_through`: boxes where the subject holds a broad veil."""
    from scipy import ndimage

    if not state:
        return None
    mask, owner, soft = state["mask"], state["owner"], state["rim"]
    figure = np.logical_or.reduce([(ls.get(n).alpha > 0) for n in state["names"]]) & ~mask | soft
    outer = ndimage.distance_transform_edt(mask | figure)[mask]
    width = outer + ndimage.distance_transform_edt(~figure)[mask]       # a thin outline is the old mixed edge: all of it goes
    ease = np.where((width < 3 * OUTLINE) | soft[mask], 1.0, outer / max(2.0, max(mask.shape) * EDGE))
    ease = np.clip(ease, 0, 1)[:, None]
    drawn = _scene(ls, state["names"])
    for name, old in state["before"].items():
        la = ls.get(name)
        now = la.rgba[mask]
        both = (old[:, 3] > 0) & (now[:, 3] > 0)
        mixed = np.rint(now[:, :3] * ease + old[:, :3] * (1 - ease)).astype(np.uint8)
        now[both, :3] = mixed[both]
        la.rgba[mask] = now
    same = redrawn(ls, state, drawn) & ~state.get("front", np.zeros_like(mask))
    clear = same[mask]                                  # plain scenery keeps its own pixels: no veil for the subject
    for la in ls.ordered()[::-1]:
        if la.name not in state["before"]:
            continue
        old, now = state["before"][la.name], la.rgba[mask]
        put = clear & (old[:, 3] > 0)                   # under an opaque layer the newly drawn scene stays
        now[put] = old[put]
        now[clear & (old[:, 3] == 0), 3] = 0            # shape the fill guessed for a layer in front of what the picture shows
        clear &= old[:, 3] < 255
        la.rgba[mask] = now
        if la.completed is not None:
            back = np.zeros_like(mask)
            back[mask] = put
            la.completed[back] = False
    hole = (mask | (state["cover"] > 0)) & ~same
    if same.any() and hole.any():                       # the model lights what it goes on drawing in its own way
        add = level(drawn, state["picture"].astype(np.float32), same, hole, max(4, max(mask.shape) * SEAM))
        add[mask] *= ease
        for name in state["before"]:
            la = ls.get(name)
            here = hole & (la.alpha > 0) & (mask | (la.completed if la.completed is not None else False))
            la.rgba[here, :3] = np.clip(np.rint(la.rgba[here, :3] + add[here]), 0, 255).astype(np.uint8)
    for name in state["names"]:                         # also what the other subject layers were guessed to hold there
        la = ls.get(name)
        la.rgba[mask, 3] = 0
        if la.completed is not None:
            la.completed[mask] = False
    hole = (mask | (state["cover"] > 0)) & ~state["dark"]
    for name in state["before"]:
        la = ls.get(name)
        full = la.alpha == 255
        ghost, base = even(la.rgba[..., :3], full & ~mask & (state["cover"] <= 0) & ~state["dark"], hole & full)
        la.rgba[ghost, :3] = np.clip(np.rint(base[ghost]), 0, 255)
    _shade(ls, state)
    back = np.asarray(ls.composite())[..., :3][mask].astype(np.float32)
    want = state["picture"][mask].astype(np.float32)
    off = want - back
    room = np.where(off > 0, 255 - back, back)
    alpha = np.max(np.abs(off) / np.maximum(room, 1e-3), axis=1)
    alpha[np.abs(off).max(axis=1) <= KEEP] = 0
    a8 = np.ceil(np.clip(alpha, 0, 1) * 255)
    a8 = np.where(soft[mask], np.maximum(a8, np.rint(state["cover"][mask] * 255)), a8)
    held = np.zeros(mask.shape, np.float32)
    held[mask] = a8 / 255
    a8 = np.where(solid_pieces(state["picture"], held, mask & ~state["dark"], (state["cover"] > WHOLE) & ~mask)[mask], 255, a8)
    colour = np.clip(np.rint(back + off / np.maximum(a8 / 255, 1e-3)[:, None]), 0, 255)
    rgba = np.concatenate([colour, a8[:, None]], axis=1).astype(np.uint8)
    who = owner[mask]
    for i, name in enumerate(state["names"]):
        la = ls.get(name)
        spot = owner == i
        la.rgba[spot] = rgba[who == i]
    veil = np.zeros_like(mask)
    veil[mask] = (a8 > VEIL * 255) & (a8 < (1 - VEIL) * 255)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * OUTLINE + 3,) * 2)
    broad = cv2.morphologyEx((veil & ~state["dark"]).astype(np.uint8), cv2.MORPH_OPEN, disk) > 0
    return {"see_through": places(broad), "pixels": int(mask.sum()), "rim_pixels": int(soft.sum()), "mean_opacity": round(float(a8.mean() / 255), 3)}


def solid_pieces(picture, opacity, free, figure):
    """bool (H, W): broad pieces the subject keeps in `free` that are things and no glow: a pouch the cut left out. Glow,
    smoke and hair fade out; a thing ends in an edge. Only the edge of `figure` and piece together is judged, not the seam
    between them, and its outermost pixel stays soft."""
    from scipy import ndimage
    from layer_matte import CRISP, edge_crispness

    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * OUTLINE + 3,) * 2)
    veil = free & (opacity > VEIL)
    parts, count = ndimage.label(cv2.morphologyEx(veil.astype(np.uint8), cv2.MORPH_OPEN, disk))
    out = np.zeros(free.shape, bool)
    for k, box in enumerate(ndimage.find_objects(parts), 1):
        box = tuple(slice(max(0, b.start - 16), b.stop + 16) for b in box)
        piece = parts[box] == k
        if piece.sum() < (max(free.shape) * SPOT * 2.5) ** 2 or np.median(opacity[box][piece]) < SOLID:
            continue
        piece = ndimage.binary_dilation(piece, iterations=2 * OUTLINE, mask=veil[box] | piece)     # its corners too
        whole = ndimage.binary_closing(np.pad(piece | figure[box], 2), iterations=2)[2:-2, 2:-2]
        # a flat colour away from the piece has no contrast, so that part of the outline is not counted
        near = np.where(ndimage.binary_dilation(piece, iterations=8)[..., None], picture[box], 0).astype(np.uint8)
        if edge_crispness(near, whole) >= CRISP:
            out[box] |= ndimage.binary_fill_holes(piece) & free[box] & ndimage.binary_erosion(whole, border_value=1)
    return out


def even(rgb, known, hole):
    """bool (H, W), float colours: the pixels of `hole` that are plain paper with a faint ghost on it. Where the `known`
    scene next to them has one even colour, what differs from it by a few levels is the halo of what stood there."""
    from scipy import ndimage

    known = known & (ndimage.distance_transform_edt(~hole) > OUTLINE)
    if not known.any() or not hole.any():
        return np.zeros(hole.shape, bool), rgb.astype(np.float32)
    x, r = rgb.astype(np.float32), 2 * max(4, round(max(hole.shape) * EDGE)) + 1
    box = lambda v: cv2.boxFilter(v.astype(np.float32), -1, (r, r))  # noqa: E731
    share = np.maximum(box(known), 1e-4)[..., None]
    mean = box(x * known[..., None]) / share
    spread = np.sqrt(np.maximum(box(x * x * known[..., None]) / share - mean * mean, 0)).max(axis=2)
    at = tuple(ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True))
    calm = cv2.blur((spread[at] <= EVEN[0]).astype(np.float32), (4 * r + 1, 4 * r + 1)) > 0.8
    plain = known & (spread <= EVEN[0])
    if not plain.any():
        return np.zeros(hole.shape, bool), x
    base = mean[tuple(ndimage.distance_transform_edt(~plain, return_distances=False, return_indices=True))]
    base = cv2.GaussianBlur(base, (0, 0), r)
    off = np.abs(x - base).max(axis=2)
    line = hole & (off > EVEN[1]) & (off <= EVEN[2])                            # a thin line may be a little stronger
    line &= cv2.morphologyEx(line.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) == 0
    return hole & calm & ((off <= EVEN[1]) | line), base


def drop_guesses(ls, subject, solid, names):
    """Takes back shape the fill guessed for what the subject or a thing before it hides, where the drawing shows no such
    thing. A scene object hands what looks like the layer behind it (grass beside a pot) to that layer, so the scene stays
    the same; a subject layer loses a flat patch that has nothing of its own texture. `solid`: each layer's opacity before
    the fill; `names`: the layers to look at, the scene's before `soften` (it measures against them). Returns the subject's
    boxes left open: [{"layer", "boxes"}]."""
    from scipy import ndimage

    normal = [la for la in ls.ordered() if la.blend == "normal" and la.role != "shadow"]
    r, rows = max(2, round(max(ls.height, ls.width) * EDGE)), []
    soft = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), r / 2)  # noqa: E731
    for i, la in enumerate(normal):
        if la.role == "background" or la.name not in names or la.name not in solid:
            continue
        own, new = solid[la.name] > 0, (la.alpha > 0) & (solid[la.name] == 0)
        if la.name in subject:
            new &= np.logical_or.reduce([o.alpha > 127 for o in normal[i + 1:] if o.name not in subject] or [new & False])
        if not new.any() or not own.any():
            continue
        if la.name in subject:
            grey = la.rgba[..., :3].astype(np.float32).mean(axis=2)
            grain = np.abs(grey - soft(grey))
            parts, count = ndimage.label(new, np.ones((3, 3), int))
            near = own & (ndimage.distance_transform_edt(~new) <= max(own.shape) * HELD[2]) & ndimage.binary_erosion(own, iterations=r)
            usual = float(grain[near].mean()) if near.any() else 0.0
            inner = ndimage.binary_erosion(new, iterations=2)
            flat = [k for k in range(1, count + 1) if (m := inner & (parts == k)).sum() < 20 or grain[m].mean() < FLAT * usual]
            gone = np.isin(parts, flat)
        else:
            back, cover = _under(ls, [o for o in normal[:i] if o.name not in subject])
            weight = np.maximum(soft(new), 1e-3)[..., None]
            tone = [soft(v * new[..., None]) / weight for v in (la.rgba[..., :3], back)]
            core = ndimage.binary_erosion(own, iterations=r)
            at = tuple(ndimage.distance_transform_edt(~(core if core.any() else own), return_distances=False, return_indices=True))
            tone.append((soft(la.rgba[..., :3] * own[..., None]) / np.maximum(soft(own), 1e-3)[..., None])[at])
            drawn, behind, mine = (_lab(np.clip(t, 0, 255)) for t in tone)
            unlike = np.linalg.norm(drawn - mine, axis=2)
            gone = new & (cover > WHOLE) & (unlike > SAME) & (unlike > np.linalg.norm(drawn - behind, axis=2))
            parts, _ = ndimage.label((new & ~gone) | own, np.ones((3, 3), int))     # what no longer hangs on the object
            gone |= new & ~np.isin(parts, np.unique(parts[own]))
            todo = gone & (la.alpha == 255)             # the layer behind takes the drawing: the scene stays the same
            for o in [o for o in normal[:i] if o.name not in subject][::-1]:
                put = todo & (o.alpha == 255)
                o.rgba[put, :3] = la.rgba[put, :3]
                todo &= ~put
        la.rgba[gone, 3] = 0
        if la.completed is not None:
            la.completed[gone] = False
        if la.name in subject and places(gone):
            rows.append({"layer": la.name, "boxes": places(gone)})
    return rows


def _under(ls, below, mask=None):
    """(float (H, W, 3) colour, float (H, W) cover) of the layers `below` alone, without shadows and glows.

    When `mask` (bool HxW) is given, returns 1D `(rgb[mask], cover[mask])` without blending outside `mask`."""

    if mask is not None:
        my, mx = np.nonzero(mask)
        k = len(my)
        rgb = np.zeros((k, 3), np.float32)
        cover = np.zeros(k, np.float32)
        if k == 0:
            return rgb, cover
        idx_map = np.full(mask.shape, -1, dtype=np.int32)
        idx_map[my, mx] = np.arange(k, dtype=np.int32)
        for la in below:
            box = la.bbox()
            if box is None:
                continue
            x0, y0, x1, y1 = box
            sub_id = idx_map[y0:y1, x0:x1]
            hit = (la.alpha[y0:y1, x0:x1] > 0) & (sub_id >= 0)
            if not hit.any():
                continue
            hy, hx = np.nonzero(hit)
            ids = sub_id[hy, hx]
            sub = la.rgba[hy + y0, hx + x0]
            a = sub[:, 3:4].astype(np.float32) / 255 * la.opacity
            rgb[ids] = sub[:, :3] * a + rgb[ids] * (1 - a)
            cover[ids] = a[:, 0] + cover[ids] * (1 - a[:, 0])
        return rgb, cover

    rgb, cover = np.zeros((ls.height, ls.width, 3), np.float32), np.zeros((ls.height, ls.width), np.float32)
    for la in below:
        box = la.bbox()
        if box is None:
            continue
        x0, y0, x1, y1 = box
        sub = la.rgba[y0:y1, x0:x1]
        a = sub[..., 3:4].astype(np.float32) / 255 * la.opacity
        rgb[y0:y1, x0:x1] = sub[..., :3] * a + rgb[y0:y1, x0:x1] * (1 - a)
        cover[y0:y1, x0:x1] = a[..., 0] + cover[y0:y1, x0:x1] * (1 - a[..., 0])
    return rgb, cover


def borrow(ls, subject):
    """Every scene object takes its own rim along, as the subject does in `take`: a cut inside an ink line leaves the line
    in the layer behind, where it stands as an outline once the object is moved. Only pixels right at the cut that
    differ from the scene just beyond it and join the object. Call before `take`; returns what `repay` needs."""
    from scipy import ndimage

    side, out = max(ls.height, ls.width), []
    reach = max(OUTLINE + 1, round(side * RING))
    normal = [la for la in ls.ordered() if la.blend == "normal" and la.visible and la.role != "shadow"]
    closed = np.zeros((ls.height, ls.width), bool)      # the subject and everything in front of the object at hand
    for la in normal:
        if la.name in subject:                          # its soft edge too: `take` sees to that
            closed |= la.alpha > 0
    for i in range(len(normal) - 1, 0, -1):
        la = normal[i]
        if la.name in subject or la.role == "background":
            continue
        below = [b for b in normal[:i] if b.name not in subject]
        own, alpha = la.alpha > 0, la.alpha.astype(np.float32)[..., None] / 255
        scene, cover = _under(ls, below)
        picture = la.rgba[..., :3] * alpha + scene * (1 - alpha)
        dist = ndimage.distance_transform_edt(~own)
        near = (cover > WHOLE) & ~closed & (la.alpha < 255) & (dist <= reach)
        beyond = (cover > WHOLE) & ~closed & (dist > reach) & (dist <= 3 * reach)
        if near.any() and beyond.any():
            blur = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), reach)  # noqa: E731
            weight = blur(beyond)
            usual = blur(scene * beyond[..., None]) / np.maximum(weight, 1e-4)[..., None]
            off = np.linalg.norm(_lab(np.clip(picture, 0, 255)) - _lab(np.clip(usual, 0, 255)), axis=2)
            line = near & (weight > 1e-4) & (off > 2 * STEP)
            line = ndimage.binary_propagation(line & (dist <= 1.5), mask=line)
            ring = near & (ndimage.binary_dilation(line, iterations=1) | own)
            if ring.any():
                out.append({"name": la.name, "ring": ring, "picture": picture[ring], "least": la.alpha[ring].copy(),
                            "before": {b.name: b.rgba[ring].copy() for b in below}})
                la.rgba[ring, :3], la.rgba[ring, 3] = np.rint(picture[ring]), 255
        closed |= la.alpha > 127
    return out


def repay(ls, states):
    """After the fill and `soften`: what the new scene shows by itself goes back to the scene, the object keeps the rest with the
    least opacity that gives the picture. Returns the pixels each object kept."""

    kept = {}
    for state in states[::-1]:
        la, ring, want = ls.get(state["name"]), state["ring"], state["picture"]
        below = [b for b in ls.ordered() if b.name in state["before"]]
        back = _under(ls, below, mask=ring)[0]
        plain = (np.abs(want - back).max(axis=1) <= DIM) & (state["least"] == 0)
        for b in below[::-1]:
            old, now = state["before"][b.name], b.rgba[ring]
            put = plain & (old[:, 3] > 0)
            now[put] = old[put]
            now[plain & (old[:, 3] == 0), 3] = 0        # shape the fill guessed there, in front of what the picture shows
            plain = plain & (old[:, 3] < 255)           # what lies under an opaque layer stays as filled
            b.rgba[ring] = now
            if b.completed is not None:
                b.completed[ring] &= ~put & (now[:, 3] > 0)
        back = np.rint(_under(ls, below, mask=ring)[0])
        off = want - back
        room = np.where(off > 0, 255 - back, back)
        alpha = np.max(np.abs(off) / np.maximum(room, 1e-3), axis=1)
        alpha[np.abs(off).max(axis=1) <= KEEP] = 0
        a8 = np.maximum(np.ceil(np.clip(alpha, 0, 1) * 255), state["least"])
        colour = np.clip(np.rint(back + off / np.maximum(a8 / 255, 1e-3)[:, None]), 0, 255)
        la.rgba[ring] = np.concatenate([colour, a8[:, None]], axis=1).astype(np.uint8)
        if la.completed is not None:
            la.completed[ring] = False
        kept[la.name] = int((a8 > 0).sum())
    return kept


def give_back(ls, subject):
    """A soft cut often holds a front object half (a jug's handle before a leg). Where a broad, partly covered place has
    the colour of the scenery and not of the subject's solid parts nearby, the subject lets go of it. Returns the mask."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    figures = [la for la in ls.ordered() if la.name in subject and la.blend == "normal"]
    none = np.zeros((ls.height, ls.width), bool)
    if not figures:
        return none
    soft, cover = rim(ls, figures)
    picture, behind = np.asarray(ls.composite())[..., :3].astype(np.float32), _scene(ls, {la.name for la in figures})
    part = soft & (cover > HELD[0]) & (cover < HELD[1]) & (np.abs(picture - behind).max(axis=2) <= KEEP)
    disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))  # noqa: E731
    broad = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_OPEN, disk(OUTLINE)).astype(bool)
    if not broad.any():
        return none
    side, near = max(none.shape), ndimage.distance_transform_edt(~broad)
    reach = side * HELD[2]
    scale = STEP_COLOUR / reach                         # a colour from the far end counts this many levels worse
    points = lambda m: np.column_stack([picture[m], np.argwhere(m) * scale])  # noqa: E731
    scene = (ndimage.distance_transform_edt(cover <= 0) > 2 * OUTLINE) & (near < reach)
    solid = ndimage.binary_erosion(cover > 0.98, iterations=2) & (near < reach)
    if not scene.any() or not solid.any():
        return none
    wide = cv2.dilate(broad.astype(np.uint8), disk(2)).astype(bool) & soft & (np.abs(picture - behind).max(axis=2) <= KEEP)
    to_scene, to_solid = (cKDTree(points(m)).query(points(wide))[0] for m in (scene, solid))
    own = np.zeros_like(none)
    own[wide] = (to_scene < OWN[0]) & (to_solid > OWN[1] * to_scene + OWN[0])
    own = cv2.morphologyEx(own.astype(np.uint8), cv2.MORPH_CLOSE, disk(1)).astype(bool) & wide
    own = cv2.morphologyEx(own.astype(np.uint8), cv2.MORPH_OPEN, disk(2)).astype(bool)
    if own.any():                                       # its mixed edge goes to whichever side it looks like
        edge = cv2.dilate(own.astype(np.uint8), disk(OUTLINE + 1)).astype(bool) & soft & ~own & (np.abs(picture - behind).max(axis=2) <= KEEP)
        if edge.any():
            to_scene, to_solid = (cKDTree(points(m)).query(points(edge))[0] for m in (scene | own, solid))
            own[edge] = to_scene < to_solid
    for la in figures:
        la.rgba[own, 3] = 0
    return own


def level(new, picture, known, hole, reach):
    """float (H, W, 3): what to add to `new` in `hole` so it meets the `known` pixels of `picture` without a step. The
    difference along the seam fades over about `reach` px, a thin mark's within its own width."""

    from scipy import ndimage
    from scipy.spatial import cKDTree

    known = known & (ndimage.distance_transform_edt(~hole) <= 2 * OUTLINE)
    out, spots = np.zeros(new.shape, np.float32), np.argwhere(known)
    if len(spots) < SAMPLE:
        return out
    off = (picture - new)[known]                        # the tone at the seam, not the ink lines that moved
    tone = np.median(off[cKDTree(spots).query(spots, SAMPLE)[1]], axis=1)
    out[known] = np.where(np.abs(off - tone).max(axis=1, keepdims=True) <= AROUND[1], off, tone)
    fixed, free = known[..., None], hole[..., None]
    fade = float(1 / (1 + 1 / (4 * (reach / 3) ** 2)))
    kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32) / 4
    weight = cv2.GaussianBlur(known.astype(np.float32), (0, 0), reach / 3)
    start = cv2.GaussianBlur(out, (0, 0), reach / 3) / np.maximum(weight, 1e-3)[..., None] * np.minimum(1, weight * 4)[..., None]
    out = np.where(fixed, out, np.where(free, start, 0))
    for _ in range(ROUNDS):
        out = np.where(fixed, out, np.where(free, cv2.filter2D(out, -1, kernel, borderType=cv2.BORDER_REPLICATE) * fade, 0))
    return out

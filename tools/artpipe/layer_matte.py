"""Standalone trimap alpha and straight foreground recovery for element masks.

Model engines run on aligned crops. Known trimap pixels anchor the output and
the CPU colour solve removes the backing colour from fractional alpha pixels.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import reduce
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time

CPU_ENGINES = ("outline_cpu", "trimap_cpu", "plate_cpu", "hard", "given")
VITMATTE_MODELS = {
    "vitmatte_base": "matting/vitmatte-base-distinctions-646",
}
REMOVED_ENGINES = {
    "vitmatte": "Edge engine 'vitmatte' (vitmatte-small) was removed. Use 'vitmatte_base' (for machines without the memory for pixelmatte) or 'auto'.",
    "vitmatte_small": "Edge engine 'vitmatte_small' was removed. Use 'vitmatte_base' (for machines without the memory for pixelmatte) or 'auto'.",
    "vitmatte_360": "Edge engine 'vitmatte_360' was removed. Use 'vitmatte_base' (for machines without the memory for pixelmatte) or 'auto'.",
}
TRIMAP_MODELS = (*VITMATTE_MODELS, "pixelmatte")      # they solve the band around the mask
ENGINES = (*CPU_ENGINES, "feynobg", "birefnet_matting", "birefnet_dynamic", "birefnet", *TRIMAP_MODELS)
DEFAULT_ENGINE = "auto"
MARGIN = 0.12          # crop margin, share of the box size
MIN_AGREE = 0.75       # IoU between matte and segment mask needed to trust the matte
BAND = 0.012           # band half-width, share of the image diagonal (at least 3 px)
REF_SIDE = 1024.0      # longer canvas side (px) where OUTLINE_BAND keeps its 2-px value
OUTLINE_NEAR = 0.0035  # outline_cpu: half-width of the band around a sure mask edge, share of the image diagonal
OUTLINE_BAND = 2       # ... and the band, in pixels at REF_SIDE, solved around the contour it finds
FLAT = 0.25           # a thing is drawn flat when at least this share of it hardly changes from pixel to pixel (drawings 0.38 and more, photos and paintings up to 0.15)
CRISP = 0.8            # `auto` takes outline_cpu for an element with an edge at least this crisp (layeredge bench)
HARD_RIM = 0.92        # 1-pixel step along the rim: hard flat art steps directly from thing to ground within 1 px
SOFT_OUTER_BAND = 0.045  # reach of soft_trimap outside a hard mask, share of the longer side (captures loose strands)
SOFT_DEEP_CORE = 0.05    # minimum inward depth from mask edge before locking sure foreground (255)
SOFT_CLEAR_BG = 0.02     # clearance from backdrop-coloured pixels inside mask before locking sure foreground
PIXELMATTE_RAM_MIB = 15360   # 15 GiB free main memory required for PixelMatte's 14 GB weights
PIXELMATTE_FALLBACK = "vitmatte_base"
VITMATTE_DIR = VITMATTE_MODELS["vitmatte_base"]
VITMATTE_VRAM_MIB = 3500       # the base model reached 3290 on a full tile
TILE, LAP = 1024, 192      # ViTMatte compares every patch with every other, so memory grows with the square of the crop


def select_engine(engine=DEFAULT_ENGINE, *, has_plate=False):
    """The engine for soft edges when the caller names none; `refine` gives crisp ones to outline_cpu.
    Never chooses `plate_cpu` by itself: model-drawn plates drift slightly outside the target, so `plate_cpu`
    is explicit-only for exact synthetic or rendered plates."""
    if engine in REMOVED_ENGINES:
        raise ValueError(REMOVED_ENGINES[engine])
    if engine != "auto":
        return engine
    return "vitmatte_base"


def pixelmatte_ram_fits(min_mib: int = PIXELMATTE_RAM_MIB) -> tuple[bool, int | None]:
    """(fits, free MiB) for PixelMatte's weights in main memory. An unreadable amount does not stop it."""
    import host_info

    free = host_info._physical_ram_mib(available=True)
    return free is None or free >= min_mib, free


def band_radius(h, w):
    import numpy as np

    return max(3, int(round(BAND * float(np.hypot(h, w)))))


def make_trimap(mask, radius):
    """Build 0/128/255 background, unknown and foreground regions on the canvas."""
    import numpy as np
    from scipy.ndimage import binary_dilation, binary_erosion

    support = mask >= 0.5
    if radius == 0:
        return support.astype(np.uint8) * 255
    possible = binary_dilation(support, iterations=radius)
    # The image boundary is not evidence of a foreground/background edge.
    solid = binary_erosion(support, iterations=radius, border_value=1)
    return np.where(solid, 255, np.where(possible, 128, 0)).astype(np.uint8)


def crop_box(guide, radius):
    """Half-open box around the possible foreground, retaining background context."""
    import numpy as np

    ys, xs = np.nonzero(guide)
    h, w = guide.shape
    if not len(xs):
        return 0, 0, w, h
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    mx = max(16, radius, int((x1 - x0) * MARGIN))
    my = max(16, radius, int((y1 - y0) * MARGIN))
    return max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)


def cpu_alpha(source, guide, rough, *, plate=None, blend_space="srgb", foreground_rgb=None):
    """Solve a colour-guided, screened Dirichlet system on unknown trimap pixels."""
    import numpy as np
    from scipy import ndimage, sparse
    from scipy.sparse.linalg import cg
    from checks.colour import srgb_to_linear

    fg, bg = guide == 255, guide == 0
    unknown = ~(fg | bg)
    alpha = fg.astype(np.float32)
    if not unknown.any():
        return alpha

    rgb = source[..., :3].astype(np.float32) / 255
    backing = None if plate is None else plate[..., :3].astype(np.float32) / 255
    if blend_space == "linear":
        rgb = srgb_to_linear(rgb).astype(np.float32)
        if backing is not None:
            backing = srgb_to_linear(backing).astype(np.float32)
    if foreground_rgb is not None:
        if backing is None:
            raise ValueError("foreground_rgb requires a plate")
        colour = np.asarray(foreground_rgb, dtype=np.uint8)
        f = srgb_to_linear(colour, scale="byte") if blend_space == "linear" else colour / 255.0
        b = backing[unknown]
        axis = f - b
        contrast = np.einsum("ij,ij->i", axis, axis)
        opacity = np.einsum("ij,ij->i", axis, rgb[unknown] - b) / np.maximum(contrast, 1e-8)
        alpha[unknown] = np.clip(opacity, 0, 1)
        return alpha

    # Low-contrast pixels lean on the rough shape. Where colour is explained by
    # nearby foreground and background endpoints, use the projected opacity.
    prior = (rough[unknown] >= 0.5).astype(np.float32)
    confidence = np.full(prior.shape, 0.04, np.float32)
    if fg.any() and (bg.any() or backing is not None):
        fg_ix = ndimage.distance_transform_edt(~fg, return_distances=False, return_indices=True)
        f = rgb[tuple(fg_ix[:, unknown])]
        if backing is None:
            bg_ix = ndimage.distance_transform_edt(~bg, return_distances=False, return_indices=True)
            b = rgb[tuple(bg_ix[:, unknown])]
        else:
            b = backing[unknown]
        axis = f - b
        diff = rgb[unknown] - b
        contrast = np.einsum("ij,ij->i", axis, axis)
        opacity = np.clip(np.einsum("ij,ij->i", axis, diff) / np.maximum(contrast, 1e-6), 0, 1)
        residual = np.sum((diff - opacity[:, None] * axis) ** 2, axis=1)
        weight = contrast / (contrast + 0.005) * np.exp(-residual / 0.012)
        confidence += weight
        prior = (0.04 * prior + weight * opacity) / confidence

    index = np.full(guide.shape, -1, np.int32)
    index[unknown] = np.arange(len(prior), dtype=np.int32)
    diagonal = confidence.copy()
    rhs = confidence * prior
    rows, cols, weights = [], [], []
    for left, right in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        neighbouring = unknown[left] | unknown[right]
        i, j = index[left][neighbouring], index[right][neighbouring]
        difference = rgb[left][neighbouring] - rgb[right][neighbouring]
        weight = 0.25 * np.exp(-np.sum(difference**2, axis=1) / 0.02)
        for u, v, known_alpha in ((i, j, alpha[right]), (j, i, alpha[left])):
            active = u >= 0
            diagonal[u[active]] += weight[active]
            anchored = active & (v < 0)
            rhs[u[anchored]] += weight[anchored] * known_alpha[neighbouring][anchored]
        coupled = (i >= 0) & (j >= 0)
        rows.extend((i[coupled], j[coupled]))
        cols.extend((j[coupled], i[coupled]))
        weights.extend((-weight[coupled], -weight[coupled]))

    ids = np.arange(len(prior), dtype=np.int32)
    matrix = sparse.csr_matrix((np.concatenate([diagonal, *weights]),
                                (np.concatenate([ids, *rows]), np.concatenate([ids, *cols]))),
                               shape=(len(ids), len(ids)))
    solution, info = cg(matrix, rhs, x0=prior, rtol=1e-5, maxiter=250)
    if info != 0 or not np.isfinite(solution).all():
        raise RuntimeError(f"CPU trimap solve did not converge ({info})")
    alpha[unknown] = np.clip(solution, 0, 1)
    return alpha


def outline_trimap(mask):
    """Unknown only where the mask itself is unsure, plus a few pixels at its edge: a sure mask is not reopened."""
    import numpy as np

    near = max(2, round(OUTLINE_NEAR * float(np.hypot(*mask.shape))))
    guide, reach = make_trimap(mask, near), make_trimap(mask, max(near, band_radius(*mask.shape)))
    guide[(mask > .1) & (mask < .9)] = 128
    return np.where(reach == 128, guide, reach).astype(np.uint8)


def outline_cut(source, guide, rough):
    """One clean contour: a graph cut finds the picture's own edge inside the unknown band. Boolean mask."""
    import cv2
    import numpy as np

    sure, unsure = guide == 255, guide == 128
    if not unsure.any() or not sure.any() or not (guide == 0).any():
        return np.where(unsure, rough >= .5, sure)
    labels = np.where(sure, cv2.GC_FGD, np.where(unsure, np.where(rough >= .5, cv2.GC_PR_FGD, cv2.GC_PR_BGD),
                                                 cv2.GC_BGD)).astype(np.uint8)
    calm = cv2.bilateralFilter(np.ascontiguousarray(source[..., :3]), 5, 24, 3)      # paper grain is not an edge
    cv2.setRNGSeed(0)
    cv2.grabCut(calm, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    cut = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    # The cut's smoothed contour: single pixels of grain or hatching do not make it jagged.
    return cv2.GaussianBlur(cut.astype(np.float32), (0, 0), 1.0) >= .5


def edge_crispness(source, cut, *, span=2, swing=False):
    """How much of the colour change across the contour happens within `span` pixels (default 2). Drawn and
    anti-aliased edges are near 1 at span=2, outlined ones above it; hard flat rims step near 1 within span=1.
    `swing`: as a share of the whole swing, that of a dark line on the contour too, so that a line with soft sides is no hard step."""
    import numpy as np
    from scipy import ndimage

    ys, xs = np.nonzero(cut & ~ndimage.binary_erosion(cut, border_value=1))
    if len(ys) < 20 or cut.shape[0] < 2 or cut.shape[1] < 2:
        return 0.0
    rgb = source[..., :3].astype(np.float32) / 255
    signed = np.where(cut, ndimage.distance_transform_edt(cut) - .5, .5 - ndimage.distance_transform_edt(~cut))
    gy, gx = np.gradient(ndimage.gaussian_filter(signed, 1.5))
    length = np.maximum(np.hypot(gy, gx), 1e-3)
    ny, nx = (gy / length)[ys, xs], (gx / length)[ys, xs]
    across = np.stack([np.stack([ndimage.map_coordinates(rgb[..., c], [ys + t * ny, xs + t * nx], order=1,
                                                         mode="nearest") for c in range(3)], -1)
                       for t in range(-6, 7)])
    outside, inside = across[:3].mean(0), across[-4:-1].mean(0)
    axis = inside - outside
    contrast = (axis ** 2).sum(-1)
    seen = contrast > .01              # elsewhere both sides look alike and say nothing about the edge
    if seen.sum() < 20:
        return 0.0
    # From the outer colour (0) to the inner one (1): the median along the contour ignores paper grain.
    ramp = np.median((((across - outside) * axis).sum(-1) / np.maximum(contrast, 1e-6))[:, seen], axis=1)
    whole = np.ptp(ramp)
    return float((ramp[span:] - ramp[:-span]).max() / (whole if swing and whole > 1.1 else 1))        # a tenth more is grain, no line


def _is_flat_art(picture, mask):
    """Look for coherent nearly constant colour on the thing and beside its outline."""
    import cv2
    import numpy as np

    mask = np.asarray(mask, bool)
    h, w = mask.shape
    if min(h, w) < 16 or not mask.any() or mask.all():
        return False
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    reach = max(40, round(.15 * max(width, height)))
    pad = reach + 1  # gradients in the band need one more pixel of context
    area = np.s_[max(y - pad, 0):y + height + pad, max(x - pad, 0):x + width + pad]
    mask = mask[area]
    rgb = np.asarray(picture)[area][..., :3].astype(np.int16)
    step = np.zeros(mask.shape, np.int16)
    dx = np.abs(np.diff(rgb, axis=1)).max(axis=2)
    dy = np.abs(np.diff(rgb, axis=0)).max(axis=2)
    for edge, diff in ((step[:, :-1], dx), (step[:, 1:], dx), (step[:-1], dy), (step[1:], dy)):
        np.maximum(edge, diff, out=edge)
    flat = step <= 1
    _, _, stats, _ = cv2.connectedComponentsWithStats((flat & mask).astype(np.uint8), connectivity=4)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas[areas >= 40].sum() < max(40, .06 * np.count_nonzero(mask)):
        return False
    # A few solid colours alone are weak evidence for replacing the ordinary edge solve.
    near = ~mask & (cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) <= reach)
    sampled = flat & (mask | near)
    colours = rgb[sampled] >> 4
    codes = (colours[:, 0] << 8) | (colours[:, 1] << 4) | colours[:, 2]
    counts = np.bincount(codes[near[sampled]], minlength=3)
    dominant = np.partition(counts, -3)[-3:].sum()
    return dominant >= max(40, .15 * np.count_nonzero(near)) and np.unique(codes).size >= 5


def _hard_flat_or_pixel(picture, mask, pixel_art=None):
    """True for a measured pixel grid or a rim that steps from thing to ground within one pixel. `pixel_art`: what the measure of the
    whole source said, where the caller has it."""
    from layer_fill_flat_pixel import detect_fill_style

    if pixel_art or pixel_art is None and detect_fill_style(picture)["style_mode"] == "pixel_art":
        return True
    return edge_crispness(picture, mask, span=1, swing=True) >= HARD_RIM


def soft_trimap(source, mask, *, outer_frac=SOFT_OUTER_BAND):
    """Build a 0/128/255 trimap for PixelMatte from a plain hard mask without locking hair gaps, holes,
    wide fur fringes or sheer interiors opaque.

    - Outside `outer_frac` dilation of mask -> 0 (never steals neighbouring elements).
    - Inside mask, only pixels >= SOFT_DEEP_CORE from the mask edge AND >= SOFT_CLEAR_BG from any
      backdrop-like pixel in Lab are anchored to 255; everything else inside the support stays 128.
    - Returns None when there is no background around the layer (both `bg_ring` and `~possible` are empty).
    """
    import cv2
    import numpy as np
    from scipy import ndimage
    from checks.colour import srgb_to_lab

    h, w = mask.shape
    side = max(h, w)
    mask_bin = (mask >= 0.5).astype(np.uint8)
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, int(r)) + 1, 2 * max(1, int(r)) + 1))
    outer_r = max(4, round(side * outer_frac))
    deep_r = max(4, round(side * SOFT_DEEP_CORE))
    clear_r = max(2, round(side * SOFT_CLEAR_BG))

    possible = cv2.dilate(mask_bin, disc(outer_r)) > 0
    bg_ring = (cv2.dilate(possible.astype(np.uint8), disc(max(4, outer_r // 2))) > 0) & (~possible)
    if not bg_ring.any():
        bg_ring = ~possible
    if not bg_ring.any():
        return None

    lab = srgb_to_lab(source[..., :3].astype(np.uint8)).astype(np.float32)
    ring_lab = lab[bg_ring]
    step = max(1, len(ring_lab) // 24)
    samples = ring_lab[::step][:24]
    qs = np.percentile(ring_lab, [5, 25, 50, 75, 95], axis=0).astype(np.float32)
    bg_palette = np.vstack([samples, qs])

    b_idx = ndimage.distance_transform_edt(~bg_ring, return_distances=False, return_indices=True)
    d_min = np.linalg.norm(lab - lab[tuple(b_idx)], axis=-1)
    for col in bg_palette:
        d_min = np.minimum(d_min, np.linalg.norm(lab - col.reshape(1, 1, 3), axis=-1))

    dist_in = ndimage.distance_transform_edt(mask_bin > 0)
    if float(d_min[mask_bin > 0].max()) < 1.0 if (mask_bin > 0).any() else True:
        sure_fg = dist_in >= deep_r
    else:
        non_bg = (mask_bin > 0) & (d_min >= 22.0)
        solid_non_bg = cv2.erode(non_bg.astype(np.uint8), disc(clear_r)) > 0
        sure_fg = (dist_in >= deep_r) & solid_non_bg
    return np.where(sure_fg, 255, np.where(possible, 128, 0)).astype(np.uint8)


def constrain(raw, guide):
    """Enforce trimap anchors on the estimated alpha."""
    import numpy as np

    return np.where(guide == 128, np.clip(raw, 0, 1), guide == 255).astype(np.float32)


def plate_alpha(source, plate, guide, rough, *, blend_space="srgb", edge_prior=None, anchor_mask=None,
                independent=False):
    """Estimate opacity from an aligned plate and local foreground-colour samples.

    With an inferred backing and an existing cutout, retain its opacity where
    local colour samples do not explain a change.
    """
    import numpy as np
    from scipy import ndimage
    from checks.colour import srgb_to_linear

    c, b = (raster[..., :3].astype(np.float32) / 255 for raster in (source, plate))
    signal = np.max(np.abs(c - b), axis=-1)
    if blend_space == "linear":
        c, b = (srgb_to_linear(rgb).astype(np.float32) for rgb in (c, b))
    delta = c - b
    # Minimum opacity that can explain the observation with an in-gamut RGB foreground.
    required = np.max(np.where(delta >= 0, delta / np.maximum(1 - b, 1e-5),
                               -delta / np.maximum(b, 1e-5)), axis=-1)
    uncertain = guide == 128
    if not uncertain.any():
        return (guide == 255).astype(np.float32)
    support = rough >= 0.5
    indistinguishable = signal <= 2 / 255
    core = guide == 255
    # Sample just inside the observed silhouette as well as deep in the mask.
    # This keeps an ink outline available as a colour sample.
    inner = ndimage.binary_erosion(support & ~indistinguishable, border_value=1)
    strong = (required >= 0.88) & support
    lower = np.minimum(required[uncertain], 1)
    best = np.full(lower.shape, np.inf, dtype=np.float32)
    result = np.maximum(lower, support[uncertain] * 0.5)
    if edge_prior is not None:
        result = edge_prior[uncertain].copy()
    difference = delta[uncertain]
    background = b[uncertain]
    for anchors, penalty in ((core, 0.003), (inner, 0.004), (strong, 0.001)):
        if anchor_mask is not None:
            anchors = anchors & anchor_mask
        if not anchors.any():
            continue
        distance, indices = ndimage.distance_transform_edt(~anchors, return_indices=True)
        axis = c[tuple(indices[:, uncertain])] - background
        norm = np.sum(axis**2, axis=1)
        opacity = np.sum(difference * axis, axis=1) / np.maximum(norm, 1e-6)
        opacity = np.clip(opacity, lower, 1)
        residual = np.sum((difference - opacity[:, None] * axis) ** 2, axis=1)
        separation = distance[uncertain]
        cost = residual + penalty + 0.0015 * np.log1p(separation)
        # A sample at the query pixel offers an opaque prior rather than
        # independent colour evidence. Prefer a compatible neighbouring sample.
        cost += 0.008 * (separation == 0)
        use = (cost < best) & (norm > 0.002)
        if independent:
            use &= separation > 0
        if edge_prior is not None:
            # An inferred plate can repeat the source (e.g. a fill copied
            # into a partly covered pixel). That is not evidence of a hole.
            use &= (separation > 0) & (separation <= 4) & (residual <= 0.001)
            use &= ~indistinguishable[uncertain]
        result[use], best[use] = opacity[use], cost[use]
    if edge_prior is None:
        result[indistinguishable[uncertain]] = 0
    alpha = core.astype(np.float32)
    alpha[uncertain] = result
    return alpha


def alpha_window(alpha, pad=3):
    """Slices of the box around nonzero alpha plus `pad` px, or None when there is none."""
    import numpy as np

    rows, cols = np.flatnonzero(alpha.any(axis=1)), np.flatnonzero(alpha.any(axis=0))
    if not len(rows):
        return None
    return tuple(slice(max(0, int(v[0]) - pad), int(v[-1]) + pad + 1) for v in (rows, cols))


def recover_plate_edge(source, plate, cutout, editable, *, blend_space="srgb", anchor_mask=None, report=None):
    """Adjust an existing cutout against an inferred plate inside editable support.

    Keep thin structures and fully hidden or unbacked pixels fixed. At changed
    pixels the new composite must agree to two 8-bit levels per channel.
    """
    import numpy as np
    from scipy import ndimage
    from checks.colour import linear_to_srgb, srgb_to_linear
    from layer_cleanup import recover_foreground

    def note(reason, changed_px=0):
        if report is not None:
            report.update(reason=reason, changed_px=int(changed_px))

    whole, win = cutout, alpha_window(cutout[..., 3])
    if win is None:
        note("empty_cutout")
        return cutout
    # Every colour sample lies inside the cutout, so its box gives the same result as the canvas.
    source, plate, cutout, editable = source[win], plate[win], cutout[win], editable[win]
    anchor_mask = None if anchor_mask is None else anchor_mask[win]
    had_editable = bool(np.asarray(editable).any())
    original = cutout[..., 3].astype(np.float32) / 255
    support = original > 0
    thick = ndimage.binary_opening(support, border_value=1)
    editable = editable & thick & (plate[..., 3] == 255) & (source[..., 3] == 255)
    if not editable.any():
        note("thin_or_unbacked" if had_editable else "no_editable_pixels")
        return whole
    core = ndimage.binary_erosion(original == 1, border_value=1)
    guide = np.where(editable, 128, np.where(core, 255, 0)).astype(np.uint8)
    alpha = plate_alpha(source, plate, guide, original, blend_space=blend_space, edge_prior=original,
                        anchor_mask=anchor_mask)
    alpha = np.where(editable, np.maximum(alpha, 1 / 255), original)
    candidate, _ = recover_foreground(source, alpha, plate=plate, blend_space=blend_space)
    changed_alpha = editable & (candidate[..., 3] != cutout[..., 3])
    if not changed_alpha.any():
        note("no_alpha_change")
        return whole

    a = candidate[changed_alpha, 3:4] / 255
    f, b = candidate[changed_alpha, :3], plate[changed_alpha, :3]
    if blend_space == "linear":
        rgb = linear_to_srgb(a * srgb_to_linear(f, scale="byte") + (1 - a) * srgb_to_linear(b, scale="byte"))
    else:
        rgb = np.rint(a * f + (1 - a) * b)
    delta = np.abs(rgb.astype(np.int16) - source[changed_alpha, :3].astype(np.int16))
    accepted = changed_alpha.copy()
    # Leave a level of headroom for rounding the composited plate to bytes.
    accepted[changed_alpha] = delta.max(axis=1) <= 1
    n_acc = int(accepted.sum())
    note("accepted" if n_acc else "rejected_by_tolerance", n_acc)
    out = whole.copy()
    out[win][accepted] = candidate[accepted]
    return out


HALF = 0.15             # coverage from which a wide patch beside another thing's body belongs to that body
FOOT = 0.05             # coverage from which on a cutout shows something of the thing
GAP = (8, 24, 20)       # grey levels up to which two pictures agree, that the thing at the rim differs by, and least pixels


CALM = (32, 32, 20, 0.1) # a calm surface: levels the paint may miss it by, its own spread nearby, slack, and how far beside (of the longer side)
def see_through(picture, after, mask):
    """bool (H, W): places inside `mask` where the scene behind shows, as between spokes or bars. There the picture without the
    thing (`after`) is the picture itself, or misses it a little while the picture shows the calm surface beside the thing, as
    a sky painted a shade off. The thing begins at their rim with another colour."""
    import cv2
    import numpy as np
    from scipy import ndimage

    a, b = (cv2.GaussianBlur(np.ascontiguousarray(x[..., :3]), (0, 0), 0.8).astype(np.float32) for x in (picture, after))
    off = np.abs(a - b).max(axis=2)
    same = ndimage.binary_opening(mask & ((off <= GAP[0]) | _like_beside(picture, after, mask)), np.ones((3, 3)))
    groups, count = ndimage.label(same)
    out = np.zeros(mask.shape, bool)
    for k, at in enumerate(ndimage.find_objects(groups), 1):
        at = tuple(slice(max(0, s.start - 4), s.stop + 4) for s in at)
        here = groups[at] == k
        rim = ndimage.binary_dilation(here, iterations=4) & ~ndimage.binary_dilation(here, iterations=2) & mask[at]
        if here.sum() >= GAP[2] and rim.sum() >= 8 and np.median(off[at][rim]) >= GAP[1]:
            out[at] |= here
    return out


def _like_beside(picture, after, mask):
    """bool (H, W): places in `mask` with the colours of the ground seen beside it, where that ground is calm and the paint is close."""
    import cv2
    import numpy as np
    from scipy import ndimage

    picture, after = (np.ascontiguousarray(x[..., :3]) for x in (picture, after))
    off = cv2.absdiff(picture, after).max(axis=2)
    near = mask & (off <= CALM[0])
    ground = ~ndimage.binary_dilation(mask, iterations=4) & (off <= GAP[0])
    if not near.any() or not ground.any():
        return np.zeros(mask.shape, bool)
    kernel = np.ones((2 * max(8, round(max(mask.shape) * CALM[3])) + 1,) * 2, np.uint8)
    smooth = cv2.GaussianBlur(picture, (0, 0), 0.8).astype(np.int16)
    low = cv2.erode(np.where(ground[..., None], smooth, 999).astype(np.float32), kernel)
    high = cv2.dilate(np.where(ground[..., None], smooth, -999).astype(np.float32), kernel)
    calm = (high - low <= CALM[1]).all(axis=2) & (high[..., 0] >= 0)
    return near & calm & ((picture >= low - CALM[2]) & (picture <= high + CALM[2])).all(axis=2)


def _ground_around(picture, seen, side):
    """f(colours (H, W, 3)) -> bool (H, W): within the range of what `picture` shows in `seen` a little way around each pixel.
    `side`: the longer side of the whole picture, of which this is a piece."""
    import cv2
    import numpy as np

    reach = 2 * max(6, round(side * 0.012)) + 1
    kernel, shown = np.ones((reach, reach), np.uint8), picture.astype(np.float32)
    low, high = cv2.erode(np.where(seen[..., None], shown, 999), kernel), cv2.dilate(np.where(seen[..., None], shown, -999), kernel)
    return lambda c: ((c >= low - GAP[0]) & (c <= high + GAP[0])).all(axis=2)


def close_hidden_interiors(picture, alpha, cover, *, openings=None, ground_mask=None, offers_out=None, standalone=False):
    """Close holes or half-value drops inside a thing behind `cover` unless they show the same ground
    seen beside the thing AND are sure openings in the matte model (or are explicitly named in `openings`).
    Does not depend on finder score 0.5.

    When `offers_out` is a list, any interior dip that matched the exterior ground colour yet was closed
    because the matte model stayed partial (doubtful pocket) is appended as an offer dict.

    Returns `(alpha_out, closed_px)`.
    """
    import cv2
    import numpy as np
    from scipy import ndimage

    arr = np.asarray(alpha)
    is_float = np.issubdtype(arr.dtype, np.floating)
    af = arr.astype(np.float32) if is_float else (arr.astype(np.float32) / 255.0)
    h, w = af.shape[:2]
    cov = np.asarray(cover, dtype=bool)
    solid = af >= 0.5
    if not solid.any():
        return arr.copy(), 0

    open_m = np.asarray(openings, dtype=bool) if openings is not None else np.zeros((h, w), dtype=bool)
    filled = ndimage.binary_fill_holes(solid)
    filled_area = max(1, int(filled.sum()))
    # Keep the outer 2 px anti-aliased boundary of `filled` untouched; only inspect
    # enclosed holes, interior half-value drops behind `cover`, and cover-backed pockets.
    outer_border = filled & ~ndimage.binary_erosion(filled, iterations=2)
    hole_in = (filled & ~solid) & ~open_m
    drop_in = (filled & ~outer_border) & cov & (af < 0.95) & ~open_m
    cand = hole_in | drop_in
    pocket_pool = cov & (af < 0.85) & ~filled & ~open_m
    if not standalone and pocket_pool.any():
        n_p, lab_p = cv2.connectedComponents(pocket_pool.astype(np.uint8), connectivity=8)
        solid_d1 = ndimage.binary_dilation(solid, iterations=1)
        for pid in range(1, n_p):
            comp = lab_p == pid
            if int(comp.sum()) < 16:
                continue
            perim = ndimage.binary_dilation(comp, iterations=1) & ~comp
            p_tot = int(perim.sum())
            if p_tot > 0 and (int((perim & solid_d1).sum()) / p_tot) >= 0.55:
                cand |= comp

    if not cand.any():
        return arr.copy(), 0

    # Sample the ground seen beside the thing (outside `filled`)
    ring_r = max(14, int(round(0.035 * max(h, w))))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_r + 1, 2 * ring_r + 1))
    outer_ring = (cv2.dilate(filled.astype(np.uint8), k_ring) > 0) & ~filled
    if ground_mask is not None and int((np.asarray(ground_mask, dtype=bool) & outer_ring).sum()) >= 40:
        beside_ground = np.asarray(ground_mask, dtype=bool) & outer_ring
    else:
        beside_ground = outer_ring & ~cov
        if int(beside_ground.sum()) < 40:
            beside_ground = outer_ring
    if not beside_ground.any():
        return arr.copy(), 0

    rgb = np.ascontiguousarray(np.asarray(picture, dtype=np.uint8)[..., :3])
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0

    def _palette_reps(mask_pts, *, min_share: float = 0.04):
        pts = lab[mask_pts]
        if len(pts) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        if len(pts) > 4000:
            step = max(1, len(pts) // 4000)
            pts = pts[::step]
        q = np.rint(pts / 8.0).astype(np.int32)
        keys = q[:, 0] * 10000 + (q[:, 1] + 50) * 100 + (q[:, 2] + 50)
        uniq, inv, cnts = np.unique(keys, return_inverse=True, return_counts=True)
        order_u = np.argsort(-cnts)
        min_cnt = max(2, int(round(len(pts) * float(min_share))))
        keep = [idx_u for idx_u in order_u[:24] if int(cnts[idx_u]) >= min_cnt]
        if not keep:
            keep = list(order_u[:4])
        reps = [np.median(pts[inv == idx_u], axis=0) for idx_u in keep]
        return np.asarray(reps, dtype=np.float32)

    global_reps = _palette_reps(beside_ground)
    pale_ground = False
    if standalone:
        ground = lab[beside_ground]
        pale_ground = bool(((ground[:, 0] >= 85) & (np.linalg.norm(ground[:, 1:], axis=1) <= 8)).mean() > 0.5)
    win_pad = max(48, int(round(0.14 * max(h, w))))
    out_f = af.copy()
    closed_px = 0
    sure_solid = (af >= 0.95) & ~cand

    n_c, lab_c, stats_c, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    for cid in range(1, n_c):
        area = int(stats_c[cid, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        comp = lab_c == cid
        # Only apply to regions behind the cover
        if not (comp & cov).any():
            continue
        in_interior = bool((comp & filled).any()) and not bool((comp & outer_border).any())
        min_a = float(af[comp].min())
        # Continuous interior surface check: if a half-alpha drop sits on a solid surface
        # of the same colour immediately surrounding it, it is a cutout dip, not an opening.
        # In standalone mode, do not hard-snap a component bordering a soft feathered silhouette.
        # On pale neutral backing, low-chroma highlights can be gaps between feathers.
        # Require the candidate itself to fit the backing before leaving its alpha alone.
        c_pts = lab[comp]
        if pale_ground:
            pale_match = (c_pts[:, 0] >= 80) & (np.linalg.norm(c_pts[:, 1:], axis=1) <= 8)
            if pale_match.mean() >= 0.9:
                ring = ndimage.binary_dilation(comp, iterations=2) & ~comp
                if min_a < 0.08 or (ring.any() and (af[ring] < 0.9).mean() > 0.35):
                    continue
        if (comp & filled).any() and min_a > 0.0:
            adj_ob = (ndimage.binary_dilation(comp, iterations=1) & outer_border) if standalone else None
            soft_edge = adj_ob is not None and bool(adj_ob.any()) and float(np.median(af[adj_ob])) < 0.70
            ring_around = None if soft_edge else (ndimage.binary_dilation(comp, iterations=4) & ~comp & sure_solid)
            if ring_around is not None and int(ring_around.sum()) >= 12:
                surr_reps = _palette_reps(ring_around, min_share=0.08)
                c_pts_s = c_pts
                if len(c_pts_s) > 2000:
                    c_pts_s = c_pts_s[:: max(1, len(c_pts_s) // 2000)]
                if len(surr_reps) > 0:
                    d_surr = np.linalg.norm(c_pts_s[:, None, :] - surr_reps[None, :, :], axis=-1).min(axis=1)
                    if float(np.median(d_surr)) <= 10.0 and float((d_surr <= 12.0).mean()) >= 0.65:
                        out_f[comp] = 1.0
                        closed_px += area
                        continue
        x = int(stats_c[cid, cv2.CC_STAT_LEFT])
        y = int(stats_c[cid, cv2.CC_STAT_TOP])
        bw = int(stats_c[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats_c[cid, cv2.CC_STAT_HEIGHT])
        y0, y1 = max(0, y - win_pad), min(h, y + bh + win_pad)
        x0, x1 = max(0, x - win_pad), min(w, x + bw + win_pad)
        local_bg = np.zeros((h, w), dtype=bool)
        local_bg[y0:y1, x0:x1] = beside_ground[y0:y1, x0:x1]
        reps = _palette_reps(local_bg) if int(local_bg.sum()) >= 60 else global_reps
        if len(reps) == 0:
            continue
        if len(c_pts) > 4000:
            c_pts = c_pts[:: max(1, len(c_pts) // 4000)]
        d_min = np.linalg.norm(c_pts[:, None, :] - reps[None, :, :], axis=-1).min(axis=1)
        match_share = float((d_min <= 15.0).mean())
        med_de = float(np.median(d_min))
        matches_ground = match_share >= 0.50 and med_de <= 16.0
        if not matches_ground and (not standalone or (in_interior and area < 0.02 * filled_area)):
            out_f[comp] = 1.0
            closed_px += area
        elif matches_ground and in_interior and min_a >= 0.08 and area < 0.02 * filled_area:
            # Even when an enclosed bright spot (such as white eye sclera on cream paper) matches
            # the exterior ground colour, a partial dip that never reaches sure background (<= 0.08)
            # is not a sure opening in the matte model: close it and offer it as doubtful when asked.
            out_f[comp] = 1.0
            closed_px += area
            if offers_out is not None and area >= 16 and min_a < 0.70:
                offers_out.append({
                    "mask": comp,
                    "kind": "opening",
                    "box": [x, y, x + bw, y + bh],
                    "pixels": area,
                    "reason": "matches exterior ground colour but matte model stayed partial",
                })

    out = out_f if is_float else np.clip(np.rint(out_f * 255.0), 0, 255).astype(np.uint8)
    return out, closed_px


def only_ground(picture, after, mask, beside):
    """bool (H, W): places in `beside`, painted anew round the thing in `mask`, where the picture shows the ground itself: colours
    seen a little further out, and the paint far off them, as bricks that moved. They stay the picture's, or the thing would
    have to carry them. Where the thing has the same colours, as in an engraving, only the border right at its mask may be its."""
    import cv2
    import numpy as np
    from scipy import ndimage

    from layer_paint import window
    out = np.zeros(mask.shape, bool)
    off = beside & (cv2.absdiff(np.ascontiguousarray(picture), np.ascontiguousarray(after)).max(axis=2) > GAP[1])
    win = window(off, 0.04)
    if win is None or not mask[win].any():
        return out
    within, shown = _ground_around(picture[win], ~mask[win] & ~beside[win], max(mask.shape)), picture[win].astype(np.float32)
    core = ndimage.binary_erosion(mask[win], iterations=2)
    core = core if core.any() else mask[win]
    near = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
    apart = ndimage.distance_transform_edt(~mask[win]) > max(2, round(max(mask.shape) / 600))
    out[win] = off[win] & within(shown) & (apart | ~within(shown[tuple(near)]))
    return out


def _own_colours(picture, seen, reach, most=12):
    """f(colours (H, W, 3)) -> float (H, W): how far, in Lab levels, each pixel lies from the nearest of the main colours that
    `picture` shows in `seen` within `reach` px of it. A hand's skin says nothing about the wall beside the shoulder."""
    import cv2
    import numpy as np

    def lab(x):
        return cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2LAB).astype(np.float32)

    paint = lab(picture)[seen]
    some = paint[np.linspace(0, len(paint) - 1, min(len(paint), 20000)).astype(int)]
    cv2.setRNGSeed(1)
    _, _, centres = cv2.kmeans(some, min(most, len(some)), None, (3, 20, 0.5), 1, cv2.KMEANS_PP_CENTERS)
    kind = ((centres**2).sum(axis=1) - 2 * paint @ centres.T).argmin(axis=1)
    size = (2 * reach + 1,) * 2
    near = []
    for k, centre in enumerate(centres):
        at = np.zeros(seen.shape, np.float32)
        at[seen] = kind == k
        near.append((centre, cv2.boxFilter(at, -1, size, normalize=False, borderType=cv2.BORDER_CONSTANT)))
    here = sum(count for _, count in near)

    def far(colours, where=None):
        """Outside `where` (bool) nothing is asked and the answer is infinite."""
        at = np.nonzero(np.ones(seen.shape, bool) if where is None else where)
        shown, around, least = lab(colours)[at], here[at], np.full(len(at[0]), np.inf, np.float32)
        for centre, count in near:                      # with nothing of the thing near by, all its colours count
            count, away = count[at], shown - centre.astype(np.float32)
            there = (around < GAP[2]) | (count >= GAP[2]) & (count >= 0.02 * around)
            least = np.where(there, np.minimum(least, np.einsum("ij,ij->i", away, away)), least)
        out = np.full(seen.shape, np.inf, np.float32)
        out[at] = np.sqrt(least)
        return out
    return far


def _contour(grey, dark, thing, reach, along):
    """bool (H, W): the line round `thing` (bool) in `dark`, as wide as it is on most of the rim within `along` px. Other ink that
    runs into it is wider there and stays out, and where dark ground joins the line it goes on in its own width."""
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import cKDTree

    beside, near = ndimage.distance_transform_edt(~thing, return_indices=True)
    band = ~thing & (beside <= reach)
    ink = band & dark
    if not ink.any():
        return ink
    level = np.percentile(grey[ink & (beside <= 2.5)] if (ink & (beside <= 2.5)).any() else grey[ink], 25) + GAP[1]
    ink = band & (grey <= level)
    ink &= ndimage.binary_propagation(ink & (beside <= 2.5), structure=np.ones((3, 3)), mask=ink)
    rim = np.argwhere(thing & ndimage.binary_dilation(~thing, np.ones((3, 3))))
    number = np.zeros(thing.shape, np.int64)
    number[tuple(rim.T)] = np.arange(1, len(rim) + 1)
    foot = number[near[0][band], near[1][band]] - 1
    # The width at a place of the rim ends at the first pixel that is no ink.
    width = np.full(len(rim), float(reach))
    bare = ~ink[band]
    np.minimum.at(width, foot[bare], beside[band][bare] - 1)
    seen = np.zeros(len(rim), bool)
    seen[foot] = True
    rim, width = rim[seen], np.maximum(width[seen], 0)
    if not len(rim):
        return ink & False
    ends = width < reach - 1.5                          # dark cloth beside it does not end, and tells nothing of the line
    if not ends.any():
        return ink & False
    known, wide = cKDTree(rim[ends]), width[ends]
    usual = np.array([np.median(wide[at]) if at else wide[known.query(point)[1]] for point, at in zip(rim, known.query_ball_point(rim, along))])
    order = np.full(len(seen), -1)
    order[seen] = np.arange(seen.sum())
    out = np.zeros(thing.shape, bool)
    out[band] = ink[band] & (beside[band] <= usual[order[foot]] + 0.5)
    return out | (band & (grey <= level + 2 * GAP[1]) & ndimage.binary_dilation(out))      # with its soft pixel


def own_line(picture, mask, *, plate=None, light=False):
    """bool (H, W): the drawn line beside the rim of `mask`, darker than both its sides, in whatever colour. In a flat drawing it is
    the outline of what lies in front, also where that lies on a thing of its own colour. On a textured print a clean
    plate must corroborate the line. With light=True look for a pale rim against the plate."""
    import cv2
    import numpy as np
    from scipy import ndimage

    from layer_paint import window

    out, win = np.zeros(mask.shape, bool), window(mask, 0.04)
    if win is None:
        return out
    side, here, square = max(mask.shape), np.ascontiguousarray(picture[win][..., :3]), np.ones((3, 3), np.uint8)
    if light and plate is None:
        return out
    if light:
        here = 255 - here
    inner = ndimage.binary_erosion(mask[win], iterations=max(2, round(side / 256)))
    steps = cv2.absdiff(cv2.dilate(here, square), cv2.erode(here, square)).max(axis=2)
    if not inner.any() or (plate is None and (steps[inner] <= 3).mean() < FLAT):
        return out
    near = 2 * max(3, round(side / 300))
    grey = cv2.cvtColor(cv2.GaussianBlur(here, (0, 0), 0.8), cv2.COLOR_RGB2GRAY)
    # Smoothing alone darkens the ground beside a dark thing, so a line is one in the picture as it is, too.
    dark = np.logical_and(*(cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((near + 1,) * 2, np.uint8)) > GAP[1]
                            for g in (grey, cv2.cvtColor(here, cv2.COLOR_RGB2GRAY))))
    line = _contour(grey, dark, mask[win], near, max(near, round(side / 40)))
    tight = np.pad(mask[win] | line, 2).astype(np.uint8)
    tight = cv2.morphologyEx(tight, cv2.MORPH_CLOSE, square)[2:-2, 2:-2] > 0        # no crack stays between a line and its thing
    line |= tight & ndimage.binary_dilation(line) & ~mask[win]
    if plate is not None and line.any():
        clean = np.ascontiguousarray(plate[win][..., :3])
        if light:
            clean = 255 - clean
        step = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY).astype(np.int16) - cv2.cvtColor(here, cv2.COLOR_RGB2GRAY)
        confirmed = line & (step > GAP[0] * 2)
        # Also take the outside of a heavy stroke, but only where the same
        # edge is confirmed by the clean plate. Do not follow folds into cloth.
        close = ndimage.distance_transform_edt(~mask[win]) <= near
        line = ndimage.binary_propagation(confirmed, mask=~mask[win] & close & (step > GAP[0] * 2))
    out[win] = line
    return out


def covers(picture, masks, cut=None):
    """[(window, coverage 0..1) or None] per thing in `masks`: what a cutout model takes for the main thing there in the picture
    itself. `cut(crops)` gives the coverage of each crop, or None for one it could not do."""
    from layer_paint import window

    asks = [(k, win) for k, win in enumerate(window(m, 0.03) for m in masks) if win]
    seen = (cut([picture[win] for _, win in asks]) if cut and asks else None) or [None] * len(asks)
    out = [None] * len(masks)
    for (k, win), cover in zip(asks, seen):
        out[k] = None if cover is None else (win, cover)
    return out


def _along(cover, other, side):
    """bool (H, W): what is not the thing's (`other`) where the cutout `cover` took it along as a solid body, and its soft rim.
    A loose hair of the thing that runs over a tree is no such body, though it lies in the tree's mask. Both are the cutout's
    crop of a picture with the longer side `side`, so that a body which its edge cuts does not look thin."""
    import cv2
    import numpy as np

    round_ = np.ones((2 * max(2, round(side * 0.004) + 1) + 1,) * 2, np.uint8)
    body = cv2.morphologyEx(((cover > 0.5) & other).astype(np.uint8), cv2.MORPH_OPEN, round_)
    if body.any():                                      # the rest of that body, of which the cutout was only half sure
        faint = cv2.morphologyEx(((cover > HALF) & other).astype(np.uint8), cv2.MORPH_OPEN, round_)
        _, ids = cv2.connectedComponents(faint | body, connectivity=8)
        body = np.isin(ids, np.setdiff1d(ids[body > 0], 0)).astype(np.uint8)
    return other & (cv2.dilate(body, round_) > 0)


def _shown(picture, after, masks, seen, others):
    """(cover, told): how much of the things the cutouts show, 0..1, and bool (H, W) where they can be believed. A cutout that
    took something else, or a part of the thing, is believed only beside what it did take, and not where it took along a
    solid body of `others` (bool, not the things'): where the two meet it cannot tell."""
    import cv2
    import numpy as np
    from scipy import ndimage

    whole = reduce(np.logical_or, masks)
    cover, told, along = np.zeros(whole.shape, np.float32), np.zeros(whole.shape, bool), np.zeros(whole.shape, bool)
    apart = None if after is None else cv2.absdiff(np.ascontiguousarray(picture), np.ascontiguousarray(after)).max(axis=2) > GAP[1]
    for mask, one in zip(masks, seen):
        if not one:
            continue
        win, shows = one
        body = mask[win] if apart is None else mask[win] & apart[win]
        here = np.ones(body.shape, bool)
        if not body.any() or np.median(shows[body]) <= 0.5:
            core = ndimage.binary_erosion(mask[win], iterations=2)
            if not core.any():
                continue
            near = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
            here = (shows > 0.5)[tuple(near)] & ~whole[win]
        cover[win] = np.maximum(cover[win], np.where(here, shows, 0))
        along[win] |= _along(shows, others[win], max(whole.shape))
        told[win] |= here
    return np.where(along, 0, cover), told & ~along


def loose(picture, masks, seen, stays=()):
    """bool (H, W): what the cutouts (`seen`, from `covers`) show of the things outside their masks: the soft rim, loose hair,
    threads. It leaves with them, or it stays on the ground as a ring as soon as they move. A solid piece
    that the finder did not count to them stays. So does hair apart from them that is nearer to a thing of `stays` (bool masks)."""
    import cv2
    import numpy as np
    from scipy import ndimage

    if not masks or not any(seen):
        return np.zeros(picture.shape[:2], bool)
    whole = reduce(np.logical_or, masks)
    cover, _ = _shown(picture, None, masks, seen, ~whole)
    square = np.ones((3, 3), np.uint8)
    rim = (cv2.dilate((cover > FOOT).astype(np.uint8), square) > 0) & ~whole
    stay = reduce(np.logical_or, stays, np.zeros_like(whole))
    if stay.any() and rim.any():
        ids, count = ndimage.label(rim, square)
        goes, held = (ndimage.minimum(cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5), ids, range(count + 1)) for m in (whole, stay))
        rim &= ~((goes > 1.5) & (held < goes))[ids]
    return rim


def _even(picture):
    import cv2
    import numpy as np

    return cv2.GaussianBlur(np.ascontiguousarray(picture[..., :3]), (0, 0), .8).astype(np.float32)


def _runs_on(shown, part, outside, thing):
    """Whether `part` of a finder's mark is ground: the paint of `shown` runs on evenly from it to `outside`, and changes
    towards the `thing`. Between a thing's own paint and the ground lies its edge."""
    import numpy as np
    from scipy import ndimage

    square, steps = np.ones((3, 3), bool), []
    close = ndimage.binary_dilation(part, square, iterations=3) & ~ndimage.binary_dilation(part, square)
    near = ndimage.distance_transform_edt(~part, return_distances=False, return_indices=True)
    for other in (outside, thing):
        ring = close & other
        if np.count_nonzero(ring) < 3:
            return False
        steps.append(float(np.median(np.abs(shown[ring] - shown[tuple(near[:, ring])]).max(axis=1))))
    return steps[1] > GAP[1] and steps[0] < .6 * steps[1]


def to_its_line(picture, after, mask, coverage, others=None):
    """`mask` with the strip that a finder left out between its outline and the drawn line of the thing. The cutout does not deny it,
    `after`, the picture without the thing, shows something else there and not only a few px away, and it ends in the line. Where the
    outline has its line already, with the ground or a shade on it beyond, there is no such strip. `others`: the outlines of what
    stays; a cutout shows them too, so that there it says nothing for this thing."""
    import cv2
    import numpy as np
    import photo_rim
    from scipy import ndimage

    reach = 2 * max(3, round(max(mask.shape) / 300))
    square = np.ones((3, 3), bool)
    from_mask = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    changed = cv2.absdiff(picture, after).max(axis=2) > GAP[1]
    inky = ~mask & changed & photo_rim.seen_ink(picture, after, reach)
    if not (inky & (from_mask <= 3 * reach)).any():
        return mask

    told = ~mask & (from_mask <= 2 * reach) & (coverage >= .9) & changed
    if others is not None:
        told &= ~others
    beyond = ndimage.distance_transform_edt(mask | told, return_distances=False, return_indices=True)
    told &= (cv2.absdiff(picture, picture[tuple(beyond)]).max(axis=2) > GAP[0]) | inky                  # not where the paint beyond runs on
    told &= ~moved(picture, after, told)
    wide = ndimage.binary_propagation(mask, mask=mask | told)                      # what the cutout counts to it for certain, where a line ends it
    if (wide & ~mask).any():
        line = reduce(np.logical_or, photo_rim.drawn_line(picture, after, wide, reach)) & ~mask
        ends = ndimage.binary_dilation(line, square, iterations=3)
        told &= ends[tuple(ndimage.distance_transform_edt(wide, return_distances=False, return_indices=True))]         # seen at its own place of the rim
        mask = ndimage.binary_propagation(mask, mask=mask | told)
    ask = ~mask & (cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) <= reach) & ~(coverage < .9) & changed
    lined = reduce(np.logical_or, photo_rim.drawn_line(picture, after, mask, reach))
    light = (picture.astype(np.float32) + 1) / (after.astype(np.float32) + 1)
    shaded = (light.max(axis=2) < 1) & (light.min(axis=2) > .25) & (np.ptp(light, axis=2) < .15)
    lined &= ndimage.binary_dilation(~mask & (~changed | shaded), square, iterations=3)       # a line with more of the thing beyond it is an inner one
    lined = ndimage.binary_dilation(lined, square, iterations=2)
    ask &= ~moved(picture, after, ask)
    strip = ask & ~lined[tuple(ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True))]
    strip = ndimage.binary_propagation(mask, mask=mask | strip) & ~mask
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * reach + 1,) * 2)       # it goes on where the outline looks lined for a short way
    strip |= cv2.morphologyEx(np.pad(strip.astype(np.uint8), 2 * reach), cv2.MORPH_CLOSE, disc)[2 * reach:-2 * reach, 2 * reach:-2 * reach].astype(bool) & ask
    if not strip.any():
        return mask
    line = photo_rim.drawn_line(picture, after, mask | strip, reach)[0] & strip & inky
    if not line.any():
        return mask
    strip &= cv2.distanceTransform((~line).astype(np.uint8), cv2.DIST_L2, 5) <= reach
    whole = mask | strip
    return whole | ndimage.binary_closing(whole, square) & ndimage.binary_dilation(strip, square) & ~(coverage < .9)


def _inks(shown, part, thing):
    """Whether `part` is the drawn line of `thing` (both bool), darker than the paint it borders on: a cutout ends inside the line
    where dark cloth or a shadow lies behind it."""
    import numpy as np
    import photo_rim
    from scipy import ndimage

    square = np.ones((3, 3), bool)
    rims = [side & ndimage.binary_dilation(other, square, iterations=2) for side, other in ((part, thing), (thing, part))]
    if not all(r.any() for r in rims):
        return False
    line, paint = (float(np.median(shown[r].mean(axis=1))) for r in rims)
    return paint - line > 255 * photo_rim.LINE


def shared_lines(picture, masks, seen):
    """The masks of things that leave together, the front one first, without a slit between them: a line that two share goes to
    the one in front, and what else the cutouts (`seen`) count to them there to the nearer one."""
    import numpy as np
    import photo_rim
    from scipy import ndimage

    if len(masks) < 2:
        return masks
    whole, side = reduce(np.logical_or, masks), max(masks[0].shape)
    reach, out = 2 * max(3, round(side / 300)), list(masks)
    far = [ndimage.distance_transform_edt(~m) if m.any() else np.full(m.shape, np.inf) for m in masks]
    slit = ~whole & (np.sort(far, axis=0)[1] <= reach)
    if not slit.any():
        return masks
    for k, m in enumerate(masks[:-1]):
        behind = reduce(np.logical_or, masks[k + 1:]) & ~reduce(np.logical_or, masks[:k + 1])
        if (min(far[k + 1:], key=lambda f: f[m].min(initial=np.inf))[m] > reach + 1).all():
            continue
        line = photo_rim.outer_line(picture, None, m, reach) & (behind | slit)
        out = [o | line if n == k else o & ~line if n > k else o for n, o in enumerate(out)]
        slit &= ~line
    cover, told = _shown(picture, None, masks, seen, ~whole)
    slit &= told & (cover >= .9)
    nearest = np.argmin(far, axis=0)
    return [m | slit & (nearest == k) for k, m in enumerate(out)]


def without_corners(picture, masks, seen):
    """The masks without the shallow corners that a finder's outline rounds off, as the ground between hair and neck or in the jaw of
    a wrench: the cutouts (`seen`, from `covers`) show nothing of a thing there, the paint runs on evenly across the finder's
    outline, and the cutout's own edge is a true one. Whatever lies deeper is a question for the caller, not an edge."""
    import cv2
    import numpy as np
    from scipy import ndimage

    if not masks or not any(seen):
        return masks
    whole = reduce(np.logical_or, masks)
    square = np.ones((3, 3), bool)
    cover, told = _shown(picture, None, masks, seen, ~whole)
    deep = 4 * max(3, round(max(whole.shape) / 300))
    depth = cv2.distanceTransform(np.pad(whole, 1, mode="edge").astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    shown = _even(picture)
    ids, _ = ndimage.label(whole & told & (cover < .5), square)
    less = np.zeros_like(whole)
    for i, at in enumerate(ndimage.find_objects(ids), 1):
        wide = tuple(slice(max(0, e.start - 4), e.stop + 4) for e in at)
        part, out = ids[wide] == i, ~whole[wide]
        if part.sum() < GAP[2] or depth[wide][part].max() > deep or cover[wide][part].min() > FOOT or np.median(cover[wide][part]) > .25:
            continue
        kept = ~out & (cover[wide] >= .5)
        if _runs_on(shown[wide], part, out & (cover[wide] < .5), kept) and not _inks(shown[wide], part, kept):
            less[wide] |= part
    return [m & ~less for m in masks] if less.any() else masks


def moved(picture, after, ask):
    """bool (H, W): places in `ask` whose small patch `after` shows too, a few px away: ground that the drawing only moved."""
    import cv2
    import numpy as np
    from layer_paint import window

    out, reach = np.zeros(ask.shape, bool), max(2, round(max(ask.shape) / 400))
    win = window(ask, 0.01)
    if win is None:
        return out
    here, wide = np.ascontiguousarray(picture[win]), cv2.copyMakeBorder(np.ascontiguousarray(after[win]), *(reach,) * 4, cv2.BORDER_REPLICATE)
    (h, w), square, found = here.shape[:2], np.ones((3, 3), np.uint8), np.zeros(here.shape[:2], bool)
    for y, x in np.ndindex(2 * reach + 1, 2 * reach + 1):
        if (y - reach) ** 2 + (x - reach) ** 2 <= reach ** 2:
            off = cv2.absdiff(here, np.ascontiguousarray(wide[y:y + h, x:x + w])).max(axis=2) > GAP[0]
            found |= cv2.dilate(off.astype(np.uint8), square) == 0
    out[win] = found & ask[win]
    return out


def beyond(picture, after, masks, seen, beside, still=(), *, offer=None):
    """(border, strip), bool (H, W): what lies outside the cutout of the things (`seen`, from `covers`) and looks like the ground
    there, as `after` shows it: in the border `beside` that was painted anew, and as a wide strip along the rim of a mask. A
    drawing that moved the ground differs from the picture there as a thing does, so the difference is no outline. What has
    colours of its own stays, and so does a thin part of a mask. In the faint foot of a cutout only a patch that `after` shows
    a few px away is ground: anything else there is hair or a soft rim. `still`: masks of the things that stay. When `offer`
    (bool (H, W)) is given, exterior cutout-rejected lobes whose paint does not match `after` stay on the thing and are recorded
    in `offer` as numbered places."""
    import cv2
    import numpy as np
    from scipy import ndimage
    from layer_paint import window

    none = np.zeros(beside.shape, bool)
    if not masks or not any(seen):
        return none, none.copy()
    whole = reduce(np.logical_or, masks)
    win = window(whole | beside, 0.04)
    if win is None:
        return none, none.copy()
    cover, told = _shown(picture, after, masks, seen, reduce(np.logical_or, still, none) & ~whole)
    room = max(1, round(max(none.shape) / 1200))
    thing = cv2.dilate((cover > FOOT).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=room) > 0
    far = told & ~thing
    far[win] &= _ground_around(after[win], np.ones(far[win].shape, bool), max(far.shape))(picture[win].astype(np.float32))
    strip = far & whole
    groups, _ = ndimage.label(strip[win])
    wide = np.intersect1d(groups[ndimage.binary_erosion(strip[win], iterations=3)], groups[ndimage.binary_dilation(~whole[win])])
    shown = _even(picture[win]) if len(wide) else None
    wide = [i for i in wide if _runs_on(shown, groups == i, ~whole[win], whole[win] & ~strip[win])]      # grey hair before a grey roof has its edge
    strip[win] &= np.isin(groups, wide)                 # an opening within the thing is `see_through`'s
    # Cutout-rejected exterior wedges and lobes:
    # (1) Strip ONLY when BOTH hold for that very piece: cutout rejects it AND its paint matches `after` (`is_ground`).
    # (2) If only cutout rejection holds on an exterior lobe (e.g. redrawn wall patch), keep it on the thing
    #     and record it in `offer` so the caller gets a numbered place with a picture.
    weak = whole[win] & told[win] & (cover[win] < .5) & ~strip[win]
    if weak.any():
        square = np.ones((3, 3), bool)
        deep = 4 * max(3, round(max(none.shape) / 300))
        depth_w = cv2.distanceTransform(np.pad(whole[win], 1, mode="edge").astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        cov_w, pic_w, aft_w = cover[win], picture[win], after[win]
        solid_w, out_w = whole[win] & (cov_w >= .5), ~whole[win]
        if shown is None:
            shown = _even(picture[win])
        w_ids, _ = ndimage.label(weak, square)
        for i, at in enumerate(ndimage.find_objects(w_ids), 1):
            local = tuple(slice(max(0, e.start - 6), min(weak.shape[a], e.stop + 6)) for a, e in enumerate(at))
            part = w_ids[local] == i
            sz = int(part.sum())
            if sz < GAP[2]:
                continue
            bdy = ndimage.binary_dilation(part, square) & ~part
            out_l, sol_l, cov_l = out_w[local], solid_w[local], cov_w[local]
            out_hit = int((bdy & out_l).sum())
            if out_hit == 0:
                continue
            cmin, cmed = float(cov_l[part].min()), float(np.median(cov_l[part]))
            if cmin > FOOT or cmed >= .30 or (sol_l.any() and _inks(shown[local], part, sol_l)):
                continue
            p_core = part & (cov_l <= .1)
            if p_core.sum() < 4:
                p_core = part
            o_core = out_l & (cov_l <= .1)
            if o_core.sum() < 4:
                o_core = out_l
            dt_p, near_p = ndimage.distance_transform_edt(~p_core, return_distances=True, return_indices=True)
            ring_o = o_core & (dt_p > 0) & (dt_p <= 4)
            if int(ring_o.sum()) < 3:
                continue
            out_step = float(np.median(np.abs(shown[local][ring_o] - shown[local][tuple(near_p[:, ring_o])]).max(axis=1)))
            out_bdy = out_hit / max(1, int(bdy.sum()))
            dropped = False
            if cmed <= .25 and float(depth_w[local][part].max()) <= deep and out_step <= 12:
                g_core = is_ground(pic_w[local][p_core], aft_w[local][p_core])
                g_part = is_ground(pic_w[local][part], aft_w[local][part])
                if float(g_core.mean()) > .75 and float(g_part.mean()) > .65:
                    t_core = sol_l & (cov_l >= .85)
                    if t_core.sum() < 4:
                        t_core = sol_l
                    ring_t = t_core & (dt_p > 0) & (dt_p <= 5)
                    if int(ring_t.sum()) >= 3:
                        thing_step = float(np.median(np.abs(shown[local][ring_t] - shown[local][tuple(near_p[:, ring_t])]).max(axis=1)))
                        diff_p = float(np.median(np.abs(pic_w[local][p_core].astype(np.int16) - aft_w[local][p_core]).max(axis=1)))
                        diff_t = float(np.median(np.abs(pic_w[local][ring_t].astype(np.int16) - aft_w[local][ring_t]).max(axis=1)))
                        if (thing_step >= 8 and out_step < .6 * thing_step) or (diff_t >= 10 and diff_p < .5 * diff_t):
                            g_px = is_ground(pic_w[local].reshape(-1, 3), aft_w[local].reshape(-1, 3)).reshape(part.shape)
                            strip[win][local] |= part & (cov_l < .5) & g_px
                            dropped = True
            if not dropped and offer is not None and sz >= 100 and out_bdy >= .65 and out_step <= 32 and ndimage.binary_erosion(part, iterations=2).any():
                offer[win][local] |= part
    return (far | moved(picture, after, told & thing & (cover < 0.5) & beside & ~whole)) & beside & ~whole, strip


def soft_reach(picture, after, mask, least, cap):
    """int (H, W): how many px beyond its mask each part of `mask` fades out into `after` (out of focus, glowing, foggy), 0 for
    a crisp one. Along a soft edge the thing's own colour falls off evenly from a half. Ground that was only drawn anew
    beside the thing shows none of that colour, a mask that is too narrow shows all of it, and a shadow lies on one side or
    does not end within `cap`."""
    import numpy as np
    from scipy import ndimage

    out = np.zeros(mask.shape, np.int32)
    parts, _ = ndimage.label(mask, np.ones((3, 3)))
    for k, box in enumerate(ndimage.find_objects(parts), 1):
        win = tuple(slice(max(0, s.start - cap - 1), s.stop + cap + 1) for s in box)
        own = parts[win] == k
        beyond = ndimage.distance_transform_edt(~own)
        beside = (beyond > 0) & (beyond <= cap) & ~mask[win]
        ring = beside & (beyond > least) & (beyond <= least + 1)
        apart = np.abs(picture[win].astype(np.int16) - after[win]).max(axis=2)
        if ring.sum() < 20 or np.median(apart[ring]) <= 6:
            continue
        deep = ndimage.distance_transform_edt(np.pad(own, 1, mode="edge"))[1:-1, 1:-1]
        if deep.max() < 2 * (least + 1):
            continue
        _, near = ndimage.distance_transform_edt(deep < min(cap, 0.6 * deep.max()), return_indices=True)
        ground = after[win].astype(np.float32)
        axis = picture[win][tuple(near)] - ground
        size = (axis ** 2).sum(axis=2)
        share = ((picture[win] - ground) * axis).sum(axis=2) / np.maximum(size, 1)
        told = beside & (size > 900)
        if np.percentile(share[ring & told] if (ring & told).any() else [0], 20) < 0.05:
            continue                                    # a shadow lies on one side, a soft edge goes all round
        fall = []
        for d in range(1, cap + 1):
            at = told & (beyond > d - 1) & (beyond <= d)
            fall.append(float(np.median(share[at])) if at.sum() >= 20 else 0.0)
            if fall[-1] < 0.05 or (d > 1 and fall[-1] > fall[-2] + 0.02):
                break
        far = sum(f >= 0.05 for f in fall)
        if least < far < cap and fall[-1] < 0.05 and 0.25 < fall[0] < 0.65 and fall[far - 1] < 0.6 * fall[0]:
            out[win][own] = far
    return out


def _line_rim(picture, plate, rim, core, band):
    """Paint flanked by agreeing ground, with another differing pixel along its length."""
    import numpy as np

    y, x = np.nonzero(rim)
    delta = picture.astype(np.int16) - plate
    strength = np.abs(delta).max(axis=2)
    own = delta[y, x].astype(np.int32)
    contrast = strength[y, x]
    ground = (strength <= GAP[0]) & ~core
    line = np.zeros(len(y), bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        sides = []
        for sign in (-1, 1):
            room = np.ones(len(y), bool)
            backed = np.zeros(len(y), bool)
            for step in range(1, band + 2):
                yy = np.clip(y + sign * dy * step, 0, rim.shape[0] - 1)
                xx = np.clip(x + sign * dx * step, 0, rim.shape[1] - 1)
                # Crossing a stronger stroke to reach the far plate does
                # not put ground on this side of a weaker fringe.
                opposite = (delta[yy, xx] * own).sum(axis=1) < 0
                room &= ~(core[yy, xx] | (opposite & (strength[yy, xx] >= contrast)))
                backed |= room & ground[yy, xx]
            sides.append(backed)
        along = np.ones(len(y), bool)
        for sign in (-1, 1):
            yy = np.clip(y + sign * dx, 0, rim.shape[0] - 1)
            xx = np.clip(x - sign * dy, 0, rim.shape[1] - 1)
            along &= (strength[yy, xx] > GAP[0]) & ((delta[yy, xx] * own).sum(axis=1) > 0)
        line |= sides[0] & sides[1] & along
    return line & (contrast > GAP[0])


def confirmed_solid(outline, coverage):
    """Opaque in both the finder outline and the byte-quantized matte."""
    return outline & (coverage >= 254.5 / 255)


def model_rim(picture, plate, mask, coverage, band, blocked=None, outer=None, *, plate_only=False):
    """Use the matte at the rim, with a floor where colour proves a share of foreground."""
    import numpy as np
    from scipy import ndimage

    # A finder can enclose gaps or translucent strands. Its distance from the
    # outer contour does not make a weakly covered pixel an opaque core.
    core = ndimage.binary_erosion(mask & ~(coverage < 0.5), iterations=band, border_value=1)
    # A closed hole in the learned core that reveals paint absent from the
    # backing is interior. An opening declared by the caller still wins.
    enclosed = ndimage.binary_fill_holes(core) & mask & ~core
    core[enclosed] = (np.abs(picture[enclosed].astype(np.int16) - plate[enclosed]).max(axis=1) > GAP[1])
    reach = ndimage.binary_dilation(mask, iterations=band)
    rim = (reach if outer is None else reach | outer) & ~core & np.isfinite(coverage)
    allowed = mask if blocked is None else mask & ~blocked
    if blocked is not None:
        rim &= ~blocked
    solid = confirmed_solid(allowed, coverage)
    anchors = solid & ~rim
    if not anchors.any():
        anchors = allowed & (core | solid)
    if not anchors.any():
        anchors = allowed & (coverage > 0)
    if not rim.any() or not anchors.any():
        return np.zeros_like(mask), np.empty(0, np.float32), np.empty((0, 3), np.uint8)
    near = ndimage.distance_transform_edt(~anchors, return_distances=False, return_indices=True)
    inside = picture[tuple(near[:, rim])].astype(np.float32)
    c, b = picture[rim].astype(np.float32), plate[rim].astype(np.float32)
    measured = c - b
    direction = inside - b
    a = coverage[rim].copy()
    opposite = (measured * direction).sum(axis=1) <= 0
    if plate_only:
        # A flat cut supplies no learned opacity. Reject a weak excursion
        # in the opposite direction from the independently sampled paint.
        separates = (np.abs(direction).max(axis=1) >= GAP[1])
        a[separates & opposite & (np.abs(measured).max(axis=1) <= GAP[1])] = 0
    floor = np.zeros_like(a)
    pigment = inside.copy()

    def consider(sample, eligible):
        axis = sample - b
        energy = (axis * axis).sum(axis=1)
        share = (measured * axis).sum(axis=1) / np.maximum(energy, 1)
        on_line = (np.abs(measured - share[:, None] * axis) <= 1).all(axis=1)
        take = eligible & ((axis * direction).sum(axis=1) > 0) & on_line & (share > floor)
        floor[take] = np.minimum(share[take], 1)
        pigment[take] = sample[take]

    consider(inside, True)
    inside_energy = (direction * direction).sum(axis=1)
    ys, xs = np.nonzero(rim)
    ground = np.zeros_like(a, dtype=bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        y, x = ys + dy, xs + dx
        in_frame = (y >= 0) & (x >= 0) & (y < mask.shape[0]) & (x < mask.shape[1])
        y, x = np.clip(y, 0, mask.shape[0] - 1), np.clip(x, 0, mask.shape[1] - 1)
        sample = picture[y, x].astype(np.float32)
        agrees = np.abs(sample - c).max(axis=1) <= 1
        ink = (sample < inside).all(axis=1) & (((sample - b) * direction).sum(axis=1) >= inside_energy)
        consider(sample, in_frame & (solid[y, x] | (allowed[y, x] & ink)))
        ground |= in_frame & ~mask[y, x] & (coverage[y, x] <= 1 / 255) & agrees

    # A lone floor spike has no corroboration along the edge. A three-pixel
    # line can still support itself without needing an area of opaque paint.
    evidence = np.nan_to_num(coverage)
    evidence[rim] = np.maximum(a, floor)
    floor = np.minimum(floor, ndimage.rank_filter(evidence, rank=-3, size=3)[rim])
    # In a broad matte transition, require a sharp colour step across its
    # normal before forcing opacity. This keeps soft fur and solid ink apart.
    soft = ndimage.binary_erosion((coverage > 1 / 255) & (coverage < 254 / 255))[rim] & (floor > a)
    if soft.any() and edge_crispness(picture, mask) <= 1:
        normal = np.asarray(np.gradient(ndimage.gaussian_filter(np.nan_to_num(coverage), 1)))[:, ys[soft], xs[soft]]
        normal /= np.maximum(np.linalg.norm(normal, axis=0), 1e-6)
        centre = np.stack((ys[soft], xs[soft]))
        colours = picture.astype(np.float32)
        sides = [np.stack([ndimage.map_coordinates(colours[..., k], centre + sign * normal,
                                                   order=1, mode="nearest") for k in range(3)], axis=1)
                 for sign in (-1, 1)]
        axis = (pigment - b)[soft]
        levels = [(w * axis).sum(axis=1) for w in (sides[0], c[soft], sides[1])]
        span = np.ptp(levels, axis=0) / np.maximum((axis * axis).sum(axis=1), 1)
        floor[soft] *= span >= CRISP
    line = _line_rim(picture, plate, rim, core | solid, band)
    # Here the line itself proves the colour direction. Use only the least
    # opacity that can account for the difference with in-gamut paint.
    least = np.where(measured >= 0, measured / np.maximum(255 - b, 1), -measured / np.maximum(b, 1)).max(axis=1)
    floor[line] = np.maximum(floor[line], least[line])
    # A duplicate from the ground has independent backing evidence and no
    # foreground direction of its own. Keep solid matte pixels, bright metal and ink with support.
    ground &= (a < 0.5) & (np.abs(measured).max(axis=1) <= 1) & (direction.max(axis=1) <= 0)
    a = np.where(ground, 0, np.maximum(np.rint(a * 255), np.ceil(floor * 255 - 1e-6)))[:, None] / 255
    unmixed = (c - b * (1 - a)) / np.maximum(a, 1 / 255)
    in_gamut = (unmixed >= -1).all(axis=1) & (unmixed <= 256).all(axis=1)
    predicted = pigment * a + b * (1 - a)
    matches = np.abs(c - predicted).max(axis=1) <= 1
    if plate_only:
        # The plate solve already constrained the opacity with the source colour.
        matches |= ~opposite
    fits = (a[:, 0] >= 1) | ((a[:, 0] >= 0.5) & in_gamut) | ((line | matches) & (a[:, 0] > 0))
    pigment[fits] = unmixed[fits]
    return rim, a[:, 0], np.clip(np.rint(pigment), 0, 255).astype(np.uint8)


def flat_rim(picture, backing, rgba):
    """Apply the same known-ground rim solve to a flat flood-fill outline."""
    import numpy as np
    from scipy import ndimage
    from layer_fill_flat_pixel import detect_fill_style
    from layer_cleanup import drop_loose_crumbs

    if detect_fill_style(picture)["style_mode"] == "pixel_art":
        return rgba
    band = max(2, round(max(picture.shape[:2]) / 600))
    alpha = rgba[..., 3].astype(np.float32) / 255
    body = alpha >= .5
    if not body.any():
        return rgba
    # The binary flood fill supplies anchors, but it has no fractional
    # evidence for an opaque pixel next to the backdrop.
    core = ndimage.binary_erosion(body, iterations=band, border_value=1)
    if not core.any():
        return rgba
    plate = np.broadcast_to(np.asarray(backing, np.uint8), picture.shape)
    guide = make_trimap(body, band)
    coverage = plate_alpha(picture, plate, guide, alpha, independent=True)
    rim, share, paint = model_rim(picture, plate, body, coverage, band, plate_only=True)
    out = rgba.copy()
    out[rim, :3] = paint
    out[rim, 3] = np.rint(share * 255).astype(np.uint8)
    out[..., 3], _ = drop_loose_crumbs(out[..., 3], outline=body)
    out[out[..., 3] == 0, :3] = 0
    return out


def known_photo_edge(picture, plate, mark, coverage, band=0, *, guide=None, blend_space="srgb"):
    """Fit a marked edge over an aligned plate, or return None for a copied interior patch."""
    import numpy as np
    import photo_rim
    from scipy import ndimage

    mark = np.asarray(mark, bool)
    if guide is None:
        guide = make_trimap(mark, band)
    core = mark & (guide == 255)
    delta_bytes = np.abs(picture[..., :3].astype(np.int16) - plate[..., :3]).max(axis=2)
    # An exact patch well inside the known subject means the plate may have
    # left the object standing, if the match includes texture. Equal flat
    # colours provide no opacity evidence in either direction.
    copied = ndimage.binary_erosion((delta_bytes == 0) & core, iterations=3)
    if copied.any() and (np.ptp(picture[..., :3][copied], axis=0) > GAP[0]).any():
        return None
    learned = mark.astype(np.float32) if coverage is None else np.where(np.isfinite(coverage), coverage, mark)
    return photo_rim.fit(picture, plate, mark, learned, guide, band, blend_space, None if coverage is None else np.isfinite(coverage))


def _aa_ramp_mask(picture):
    """bool (H, W): pixels strictly mid-ramp between two distinct opposite neighbours across a soft edge."""
    import numpy as np

    h, w = picture.shape[:2]
    f = picture.astype(np.float32)
    pad = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode="edge")
    ramp = np.zeros((h, w), bool)
    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        n1 = pad[1 - dy:1 - dy + h, 1 - dx:1 - dx + w]
        n2 = pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        step = np.abs(n2 - n1).max(axis=2)
        d1 = np.abs(f - n1).max(axis=2)
        d2 = np.abs(f - n2).max(axis=2)
        cand = (step >= 24.0) & (np.minimum(d1, d2) >= 10.0)
        if not cand.any():
            continue
        v = n2[cand] - n1[cand]
        vv = np.sum(v * v, axis=1)
        t = np.sum((f[cand] - n1[cand]) * v, axis=1) / np.maximum(vv, 1.0)
        in_mid = (t >= 0.08) & (t <= 0.92)
        proj = n1[cand] + t[:, None] * v
        resid = np.abs(f[cand] - proj).max(axis=1)
        hit = in_mid & (resid <= 16.0)
        cy, cx = np.nonzero(cand)
        ramp[cy[hit], cx[hit]] = True
    return ramp


def flat_against(picture, after, mask, band, *, closed=None, gaps=None, coverage=None, rim_out=None, gaps_out=None, named=None):
    """Flat-art edge solve: fixed-range one-colour areas stopping at soft AA ramps, whole-area in/out/unclear
    decisions against `after`, border speck/ringing rejection, shaded-ground numbered opening questions
    (`gaps_out = 2`, never `1`), and a clean 2-px border band whose colour comes strictly from the nearest
    >= 3 px thick area or border ink line while opacity comes from `picture`. `named` (bool): what was just opened within the closed thing."""
    import cv2
    import numpy as np
    import photo_rim
    from scipy import ndimage

    picture = np.ascontiguousarray(np.asarray(picture)[..., :3], dtype=np.uint8)
    after = np.ascontiguousarray(np.asarray(after)[..., :3], dtype=np.uint8)
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    open_m = np.zeros((h, w), bool) if gaps is None else np.asarray(gaps, bool)
    if not mask.any():
        return np.zeros((h, w), np.float32), picture.copy()

    # A drawn line falls into many small areas where it runs aslant: it belongs to the thing as one, with what the mask leaves out of it.
    # So does what the cutout counts to it for certain at the rim, where `after` shows something else.
    reach = 2 * max(3, round(max(h, w) / 300))
    line, beside = photo_rim.drawn_line(picture, after, mask, reach)
    line = (line | (beside if coverage is None else beside & ~(coverage <= FOOT))) & ~open_m
    # But not beside an opening made in a closed thing: what was solid before says nothing about its edge.
    apart = np.ones((h, w), bool) if named is None or not named.any() else ndimage.distance_transform_edt(~named) > reach
    if coverage is not None and line.any():
        by_line = cv2.distanceTransform((~line).astype(np.uint8), cv2.DIST_L2, 5) <= reach
        line |= mask & (coverage >= .9) & (cv2.absdiff(picture, after).max(axis=2) > GAP[1]) & ~open_m & apart & by_line & (
            ndimage.distance_transform_edt(mask) <= reach)
    mask = mask | line

    # 1. Shift-tolerant minimum colour distance to `after` (+/- 4 px handles flat-edge drift in model drafts)
    shift = 4
    padded = cv2.copyMakeBorder(after, shift, shift, shift, shift, cv2.BORDER_REPLICATE)
    min_off = np.full((h, w), 255, np.uint8)
    for dy in range(-shift, shift + 1):
        for dx in range(-shift, shift + 1):
            if dy * dy + dx * dx > shift * shift + 1:
                continue
            d = cv2.absdiff(picture, padded[shift + dy:shift + dy + h, shift + dx:shift + dx + w]).max(axis=2)
            np.minimum(min_off, d, out=min_off)

    # Fill enclosed own_holes on `mask` first (e.g. finder punched a hole in a dark button or clipboard)
    filled_mask = mask | (own_holes(mask, picture, after) & ~open_m)
    outside = ~filled_mask
    depth_in_mask = ndimage.distance_transform_edt(filled_mask)

    # 2. One colour per area: fixed-range flood fill from flattest seeds stopping at soft AA ramp pixels.
    rgb_work = np.array(picture, dtype=np.uint8, copy=True, order="C")
    rgb16 = picture.astype(np.int16)
    g1 = np.zeros((h, w), np.int16)
    dx_g = np.abs(rgb16[:, 1:, :] - rgb16[:, :-1, :]).max(axis=2)
    dy_g = np.abs(rgb16[1:, :, :] - rgb16[:-1, :, :]).max(axis=2)
    g1[:, :-1] = np.maximum(g1[:, :-1], dx_g)
    g1[:, 1:] = np.maximum(g1[:, 1:], dx_g)
    g1[:-1, :] = np.maximum(g1[:-1, :], dy_g)
    g1[1:, :] = np.maximum(g1[1:, :], dy_g)

    aa_ramp = _aa_ramp_mask(picture)
    non_ramp = ~aa_ramp
    seed_zone = ndimage.binary_dilation(filled_mask, iterations=4)

    area_tol = 14
    labels = np.zeros((h, w), np.int32)
    next_id = 1
    ff_mask = np.ones((h + 2, w + 2), np.uint8)
    ff_mask[1:-1, 1:-1] = np.where(non_ramp, 0, 1).astype(np.uint8)

    sy, sx = np.nonzero(non_ramp & seed_zone)
    if len(sy):
        order = np.argsort(g1[sy, sx], kind="stable")
        sy, sx = sy[order], sx[order]
        lo_up = (area_tol, area_tol, area_tol)
        flags = 8 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
        for y, x in zip(sy.tolist(), sx.tolist()):
            if ff_mask[y + 1, x + 1] != 0:
                continue
            _, _, _, rect = cv2.floodFill(rgb_work, ff_mask, (x, y), 0, lo_up, lo_up, flags)
            rx, ry, rw, rh = rect
            sub = ff_mask[ry + 1:ry + rh + 1, rx + 1:rx + rw + 1]
            hit = sub == 255
            labels[ry:ry + rh, rx:rx + rw][hit] = next_id
            sub[hit] = 1
            next_id += 1

    # What the cutout shows solid stays, though the ground has its colour, as a dark check before a dark barn, and gets a number. An area is
    # divided there first, and each piece decided on its own. At the outline half a coverage says nothing: there it has to be sure.
    sure = set()
    if coverage is not None:
        told = np.nan_to_num(np.asarray(coverage, np.float32))

        def pieces(part):
            ids, n = ndimage.label(part)
            size = np.bincount(ids.ravel(), minlength=n + 1)
            return [ids == k for k in range(1, n + 1) if size[k] >= 16]

        def at_rim(part, sl):
            wide = tuple(slice(max(0, e.start - 3), e.stop + 3) for e in sl)
            near = np.zeros(outside[wide].shape, bool)
            near[tuple(slice(e.start - w.start, e.stop - w.start) for e, w in zip(sl, wide))] = part
            return bool((ndimage.binary_dilation(near, iterations=3) & outside[wide]).any())

        for aid, sl in enumerate(ndimage.find_objects(labels), 1):
            if sl is None or not (part := (labels[sl] == aid) & filled_mask[sl]).any():
                continue
            found = pieces(part & (told[sl] >= np.float32(.9 if at_rim(part, sl) else CUTOUT_SOLID_COV)))
            ids, n = ndimage.label(part & ~np.any([part & False, *found], axis=0))
            for k in range(1, n + 1) if found else ():  # what is not sure at the outline may still lie inside
                piece = ids == k
                inner = piece & (told[sl] >= np.float32(CUTOUT_SOLID_COV)) & (not at_rim(piece, sl))
                found += [inner] * bool(inner.any())
                labels[sl][piece & ~inner] = next_id
                next_id += 1
            for piece in found:
                sure.add(next_id)
                labels[sl][piece] = next_id
                next_id += 1

    # 3. Whole-area decision: classify each area intersecting `filled_mask` as ground candidate or thing
    n_areas = next_id - 1
    objs = ndimage.find_objects(labels)
    area_kind = np.zeros(n_areas + 1, np.int8)  # 1 = THING, -1 = GROUND_CAND
    ground_cand_mask = np.zeros((h, w), bool)
    thing_mask = np.zeros((h, w), bool)
    dark_px, stays_asked = picture.max(axis=2) < LINE, np.zeros((h, w), bool)

    for aid in range(1, n_areas + 1):
        sl = objs[aid - 1]
        if sl is None:
            continue
        comp = labels[sl] == aid
        fm_s = filled_mask[sl]
        in_part = comp & fm_s
        n_in = int(in_part.sum())
        if n_in == 0:
            continue
        n_out = int((comp & ~fm_s).sum())

        mo_in = min_off[sl][in_part]
        like16 = float((mo_in <= 16).mean())
        like20 = float((mo_in <= 20).mean())
        med_in = float(np.median(mo_in))
        chg_in = float((mo_in >= OTHER).mean())
        max_depth = float(depth_in_mask[sl][in_part].max())

        matches_after = (
            (like16 >= 0.55 and chg_in < 0.25)
            or (like20 >= 0.70 and med_in <= 16.0 and chg_in < 0.22)
        )
        # Thin border overshoot of a flat exterior area continuing across the rough mask boundary
        ext_fringe = (
            (n_out >= max(16, n_in) and max_depth <= 6.5)
            or (n_out >= 12 and max_depth <= 7.0 and like20 >= 0.55 and med_in <= 18.0)
        )
        caller_open = float(open_m[sl][in_part].mean()) >= 0.5

        solid = aid in sure
        if solid and not caller_open:
            area_kind[aid] = 1
            thing_mask[sl] |= in_part
            if matches_after and n_in >= 16:
                stays_asked[sl] |= in_part
        elif matches_after or ext_fringe or caller_open:
            area_kind[aid] = -1
            ground_cand_mask[sl] |= in_part
        else:
            area_kind[aid] = 1
            thing_mask[sl] |= in_part

    # Drawn dark outline (< LINE) between a thing area and non-dark exterior belongs to the thing in front
    if thing_mask.any():
        thing_d2 = ndimage.binary_dilation(thing_mask, iterations=2)
        for aid in range(1, n_areas + 1):
            if area_kind[aid] != -1:
                continue
            sl = objs[aid - 1]
            if sl is None:
                continue
            comp = labels[sl] == aid
            in_part = comp & filled_mask[sl]
            if not in_part.any() or float(open_m[sl][in_part].mean()) >= 0.5:
                continue
            if float(dark_px[sl][in_part].mean()) < 0.75:
                continue
            if int((comp & ~filled_mask[sl]).sum()) > int(in_part.sum()):
                continue
            if ndimage.binary_erosion(in_part, iterations=4).any():
                continue
            if not (in_part & thing_d2[sl]).any():
                continue
            if not (~filled_mask[sl] & ~dark_px[sl]).any():
                continue
            area_kind[aid] = 1
            thing_mask[sl] |= in_part
            ground_cand_mask[sl] &= ~in_part

    # Ground areas reachable from `outside` (bridging 1-px AA seams between adjacent ground areas) go whole;
    # ground areas completely enclosed by thing areas stay solid whole and get numbered (`gaps_out = 2`, never `1`).
    walkable = (outside | ndimage.binary_dilation(ground_cand_mask, iterations=1)) & ~thing_mask
    reach_ext = ndimage.binary_propagation(outside, structure=np.ones((3, 3)), mask=walkable)

    in_mask = thing_mask.copy()
    out_mask = outside.copy()
    possible = np.zeros((h, w), bool)

    for aid in range(1, n_areas + 1):
        if area_kind[aid] != -1:
            continue
        sl = objs[aid - 1]
        if sl is None:
            continue
        comp = labels[sl] == aid
        in_part = comp & filled_mask[sl]
        n_in = int(in_part.sum())
        if n_in == 0:
            continue
        if float(open_m[sl][in_part].mean()) >= 0.5 or bool((in_part & reach_ext[sl]).any()):
            out_mask[sl] |= in_part
        else:
            in_mask[sl] |= in_part
            if n_in >= 16:
                possible[sl] |= in_part

    possible |= stays_asked
    in_mask |= line
    out_mask &= ~line
    in_mask &= ~open_m
    out_mask |= open_m

    # Close 1-2 px internal AA seams strictly between touching thing areas (never touching `out_mask`)
    unlab_in = (labels == 0) & filled_mask & ~in_mask & ~out_mask
    if unlab_in.any():
        near_in = ndimage.binary_dilation(in_mask, iterations=2)
        near_out = ndimage.binary_dilation(out_mask, iterations=2)
        in_mask |= unlab_in & near_in & ~near_out
        if coverage is not None:                # a wide soft passage within the thing, as the shade along a nose
            solid = unlab_in & ~near_out & (np.nan_to_num(coverage) >= CUTOUT_SOLID_COV)
            in_mask |= ndimage.binary_propagation(solid & near_in, mask=solid)

    # 4. Drop 1-2 px border ringing strokes, detached strokes, and foreign-colour border crumbs.
    # Identify >= 3 px thick areas (`thick_in`, and their 1-px eroded interior `thick_core`), plus true
    # dark ink outlines along the border (`ink_border`, only when a dark line actually runs along the rim).
    thick_in = np.zeros((h, w), bool)
    thick_core = np.zeros((h, w), bool)
    for aid in range(1, n_areas + 1):
        if area_kind[aid] != 1:
            continue
        sl = objs[aid - 1]
        if sl is None:
            continue
        comp = (labels[sl] == aid) & in_mask[sl]
        if not comp.any():
            continue
        er = ndimage.binary_erosion(comp)
        if er.any():
            thick_in[sl] |= comp
            thick_core[sl] |= er

    rim_in = in_mask & ~ndimage.binary_erosion(in_mask)
    has_ink_outline = bool(
        rim_in.any()
        and dark_px.any()
        and float((ndimage.distance_transform_edt(~dark_px)[rim_in] <= 3.0).mean()) >= 0.45
    )
    ink_border = np.zeros((h, w), bool)
    if has_ink_outline:
        for aid in range(1, n_areas + 1):
            if area_kind[aid] != 1:
                continue
            sl = objs[aid - 1]
            if sl is None:
                continue
            comp = (labels[sl] == aid) & in_mask[sl]
            if comp.any() and not ndimage.binary_erosion(comp).any():
                if float(dark_px[sl][comp].mean()) >= 0.75 and int(comp.sum()) >= 8:
                    ink_border[sl] |= comp

    real_trim = np.zeros((h, w), bool)
    if thick_in.any() and out_mask.any():
        pure_out = out_mask & non_ramp
        if not pure_out.any():
            pure_out = out_mask
        out_idx = ndimage.distance_transform_edt(~pure_out, return_distances=False, return_indices=True)
        in_idx = ndimage.distance_transform_edt(~thick_in, return_distances=False, return_indices=True)
        # Strictly outside-inwards peeling: a pixel may go only when it directly touches ground
        # that is gone already (`gone`), never jumping past a kept outer fringe pixel to open an
        # inner slit. Unlabelled ramp pixels outside `in_mask` count as `gone` unless they are a
        # real anti-aliased fringe between ground and body (Section 6's exact criterion).
        gone = out_mask.copy()
        unlab_out = (labels == 0) & ~in_mask & ~out_mask
        if unlab_out.any():
            uy, ux = np.nonzero(unlab_out)
            c_u = picture[uy, ux].astype(np.float32)
            b_u = picture[out_idx[0, uy, ux], out_idx[1, uy, ux]].astype(np.float32)
            f_u = picture[in_idx[0, uy, ux], in_idx[1, uy, ux]].astype(np.float32)
            v_u = f_u - b_u
            vv_u = np.sum(v_u * v_u, axis=1)
            t_u = np.where(vv_u > 64.0, np.sum((c_u - b_u) * v_u, axis=1) / np.maximum(vv_u, 1.0), -1.0)
            p_u = b_u + np.clip(t_u, 0.0, 1.0)[:, None] * v_u
            r_u = np.abs(c_u - p_u).max(axis=1)
            same_u = np.abs(picture[uy, ux].astype(np.int16) - after[uy, ux].astype(np.int16)).max(axis=1) <= 2
            kept_ramp = (vv_u > 64.0) & (t_u >= 0.15) & (t_u < 0.98) & (r_u <= 20.0) & ~same_u
            gone[uy[~kept_ramp], ux[~kept_ramp]] = True

        # A real rim separated from `thick_in` by 1 px of non-gone ramp (e.g. a soft shade step
        # inside the same object) still touches the body; only a gap of `gone` pixels detaches it.
        thick_d1 = ndimage.binary_dilation(
            thick_in | (ndimage.binary_dilation(thick_in, iterations=1) & (labels == 0) & ~gone),
            structure=np.ones((3, 3)),
        )

        for _pass in range(3):
            gone_d1 = ndimage.binary_dilation(gone, iterations=1)
            dropped_gone = np.zeros((h, w), bool)
            for aid in range(1, n_areas + 1):
                if area_kind[aid] != 1:
                    continue
                sl = objs[aid - 1]
                if sl is None:
                    continue
                comp = (labels[sl] == aid) & in_mask[sl]
                if not comp.any() or ndimage.binary_erosion(comp).any():
                    continue
                # Only inspect 1-2 px border strokes directly touching ground that is gone already
                # (never jumping over a kept outer pixel or touching deep interior thin details).
                out_share = float((comp & gone_d1[sl]).mean())
                if out_share < 0.25:
                    continue
                touch_share = float((comp & thick_d1[sl]).mean())
                if has_ink_outline and bool((comp & ink_border[sl]).all()) and touch_share >= 0.25:
                    continue
                n_comp = int(comp.sum())
                if comp.shape[0] >= 2 and comp.shape[1] >= 2:
                    e2 = comp[:-1, :-1] & comp[:-1, 1:] & comp[1:, :-1] & comp[1:, 1:]
                    if int(e2.sum()) >= 4:
                        cov2 = np.zeros_like(comp)
                        cov2[:-1, :-1] |= e2
                        cov2[:-1, 1:] |= e2
                        cov2[1:, :-1] |= e2
                        cov2[1:, 1:] |= e2
                        is_2px_wide = float((comp & cov2).mean()) >= 0.60
                    else:
                        is_2px_wide = False
                else:
                    is_2px_wide = False
                c_pts = picture[sl][comp].astype(np.float32)
                a_pts = after[sl][comp].astype(np.float32)
                cy, cx = np.nonzero(comp)
                gy, gx = cy + sl[0].start, cx + sl[1].start
                b_pts = picture[out_idx[0, gy, gx], out_idx[1, gy, gx]].astype(np.float32)
                f_pts = picture[in_idx[0, gy, gx], in_idx[1, gy, gx]].astype(np.float32)
                d_cb = float(np.median(np.abs(c_pts - b_pts).max(axis=1)))
                d_cf = float(np.median(np.abs(c_pts - f_pts).max(axis=1)))
                d_ca = float(np.median(np.abs(c_pts - a_pts).max(axis=1)))
                vec = f_pts - b_pts
                vv = np.sum(vec * vec, axis=1)
                dot = np.sum((c_pts - b_pts) * vec, axis=1)
                d_fb = float(np.median(np.abs(f_pts - b_pts).max(axis=1)))
                t_seg = np.clip(np.where(vv > 64.0, dot / np.maximum(vv, 1.0), 0.0), 0.0, 1.0)
                resid_b = float(np.median(np.abs(c_pts - (b_pts + t_seg[:, None] * vec)).max(axis=1)))
                vec_a = f_pts - a_pts
                vv_a = np.sum(vec_a * vec_a, axis=1)
                dot_a = np.sum((c_pts - a_pts) * vec_a, axis=1)
                t_seg_a = np.clip(np.where(vv_a > 64.0, dot_a / np.maximum(vv_a, 1.0), 0.0), 0.0, 1.0)
                resid_a = float(np.median(np.abs(c_pts - (a_pts + t_seg_a[:, None] * vec_a)).max(axis=1)))
                d_fa = float(np.median(np.abs(f_pts - a_pts).max(axis=1)))
                if resid_a < resid_b:
                    resid, aa_tol = resid_a, max(45.0, 0.35 * d_fa)
                else:
                    resid, aa_tol = resid_b, max(45.0, 0.35 * d_fb)
                # Ringing overshoot (lighter/darker than both F and ground/`after`) or ground-hugging fringe
                d_ground = min(d_cb, d_ca)
                is_ringing = (
                    (float((dot <= 0).mean()) >= 0.55 and d_cb <= 55.0)
                    or (float((dot_a <= 0).mean()) >= 0.55 and d_ca <= 55.0)
                    or (d_ground <= 45.0 and d_ground < 0.45 * max(d_cf, 1.0))
                )
                span = max(int(cy.max() - cy.min()) + 1, int(cx.max() - cx.min()) + 1)
                left_in_after = d_ca > 32.0
                # Own colour: genuinely removed in `after`, distinct from ground & body, and clearly off both
                # the B->F and after->F AA segments (or a genuinely >= 2 px wide crisp flat band).
                off_segment = resid > aa_tol
                flat_band = is_2px_wide and float((comp & (g1[sl] <= 4)).mean()) >= 0.50
                own_colour = left_in_after and d_ground > 45.0 and d_cf > 24.0 and not is_ringing and (off_segment or flat_band)
                # A real trim line of its own colour >= 2 px wide or running along the outline stays with its colour.
                if touch_share >= 0.25 and own_colour and (is_2px_wide or span >= 12):
                    real_trim[sl] |= comp
                    continue
                # Never erase a genuinely >= 2 px strip in silence; Section 6's 2-px `band_in`
                # already solves clean body colour and soft opacity `t` for AA strips inside `in_mask`.
                # If ground-like/ringing and >= 16 px, offer it as a numbered question.
                if is_2px_wide:
                    if n_comp >= 16 and (is_ringing or not left_in_after):
                        possible[sl] |= comp
                    continue
                # In silence only strictly 1-px-wide ringing, detached 1-px strokes, or short /
                # non-body-coloured crumbs go — strictly pixel-by-pixel where touching `gone`
                # (never carving behind a kept outer pixel or eating a long body-coloured rim).
                peel_px = comp & gone_d1[sl]
                detached_stroke = touch_share < 0.25
                border_crumb = (
                    out_share >= 0.50
                    and touch_share >= 0.25
                    and d_cf > 24.0
                    and (n_comp < 16 or d_cf >= 0.65 * max(d_ground, 1.0))
                )
                if is_ringing or detached_stroke or border_crumb:
                    dropped_gone[sl] |= peel_px
            dropped_gone &= ~line
            if dropped_gone.any():
                in_mask &= ~dropped_gone
                out_mask |= dropped_gone
                gone |= dropped_gone
                ink_border &= ~dropped_gone
            else:
                break

    # Close any 1-px changed unlabelled ramp pixel still sandwiched directly between two `in_mask` pixels
    # (e.g. a 1-px ramp between a kept inner rim and the body), so no 0-alpha slit can sit inside `in_mask`.
    if h >= 3 and w >= 3:
        unlab_rem = (labels == 0) & filled_mask & ~in_mask & ~out_mask & ~open_m & (min_off > 16)
        if unlab_rem.any():
            sand_h = np.zeros((h, w), bool)
            sand_h[:, 1:-1] = in_mask[:, :-2] & in_mask[:, 2:]
            sand_v = np.zeros((h, w), bool)
            sand_v[1:-1, :] = in_mask[:-2, :] & in_mask[2:, :]
            in_mask |= unlab_rem & (sand_h | sand_v)

    # Close tiny enclosed < 16 px holes inside `in_mask` that are not explicitly OUT/open
    in_filled = ndimage.binary_fill_holes(in_mask)
    tiny_holes = in_filled & ~in_mask & ~open_m & ~out_mask
    if tiny_holes.any():
        nh, hl = cv2.connectedComponents(tiny_holes.astype(np.uint8), connectivity=8)
        for hid in range(1, nh):
            hc = hl == hid
            if int(hc.sum()) < 16:
                in_mask |= hc

    # No crumbs: drop any disconnected piece < 30 px (keeping at least the largest piece)
    crumb_px = 30
    if in_mask.any():
        nc, cl, stats, _ = cv2.connectedComponentsWithStats(in_mask.astype(np.uint8), connectivity=8)
        if nc > 2:
            max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
            for cid in range(1, nc):
                a = int(stats[cid, cv2.CC_STAT_AREA])
                if a < crumb_px and a < max_area:
                    c = cl == cid
                    in_mask[c] = False
                    out_mask[c] = True
                    possible[c] = False

    if not in_mask.any():
        in_mask = filled_mask & ~open_m

    # 5. Shaded-ground openings: an area kept in `in_mask` whose colour goes on outside the thing
    # (e.g. shaded grass between wheel spokes, brown bush in a bench slat gap, tan foot shadow patches)
    # becomes a numbered opening question (`gaps_out = 2`, never opened silently).
    total_in = max(1, int(in_mask.sum()))
    ext_flat = outside & non_ramp
    if ext_flat.any() and in_mask.any():
        for aid in range(1, n_areas + 1):
            if area_kind[aid] != 1:
                continue
            sl = objs[aid - 1]
            if sl is None:
                continue
            comp = (labels[sl] == aid) & in_mask[sl]
            n_in = int(comp.sum())
            if n_in < 16 or n_in > int(0.10 * total_in):
                continue
            if possible[sl][comp].all():
                continue
            med_c = np.median(picture[sl][comp].astype(np.float32), axis=0)
            med_aft = np.median(after[sl][comp].astype(np.float32), axis=0)
            diff_a = float(np.abs(med_c - med_aft).max())
            ratios = (med_c + 8.0) / np.maximum(med_aft + 8.0, 1.0)
            is_shaded = bool(
                (ratios <= 0.98).all()
                and (ratios >= 0.35).all()
                and (ratios.max() - ratios.min()) <= 0.30
            )
            n_out = int(((labels[sl] == aid) & outside[sl]).sum())
            near_after_cont = bool(diff_a <= 28.0 and n_out >= 16)
            if not (is_shaded or near_after_cont):
                continue
            # Verify the exact colour continues right outside the thing (within 50 px of its in_mask bbox)
            iy, ix = np.nonzero(comp)
            by0, by1 = sl[0].start + int(iy.min()), sl[0].start + int(iy.max()) + 1
            bx0, bx1 = sl[1].start + int(ix.min()), sl[1].start + int(ix.max()) + 1
            pad_r = 50
            y0, y1 = max(0, by0 - pad_r), min(h, by1 + pad_r)
            x0, x1 = max(0, bx0 - pad_r), min(w, bx1 + pad_r)
            ef_win = ext_flat[y0:y1, x0:x1]
            if not ef_win.any():
                continue
            ext_cols = picture[y0:y1, x0:x1][ef_win].astype(np.float32)
            if int((np.abs(ext_cols - med_c).max(axis=1) <= 16.0).sum()) < 25:
                continue
            # Must contrast with its immediate surrounding `in_mask` neighbours (2 px steps across 1-px AA)
            ry0, ry1 = max(0, by0 - 3), min(h, by1 + 3)
            rx0, rx1 = max(0, bx0 - 3), min(w, bx1 + 3)
            c_loc = (labels[ry0:ry1, rx0:rx1] == aid) & in_mask[ry0:ry1, rx0:rx1]
            ring_in = (
                ndimage.binary_dilation(c_loc, structure=np.ones((3, 3)), iterations=2)
                & ~c_loc
                & in_mask[ry0:ry1, rx0:rx1]
                & non_ramp[ry0:ry1, rx0:rx1]
            )
            if ring_in.any():
                r_cols = picture[ry0:ry1, rx0:rx1][ring_in].astype(np.float32)
                if float(np.median(np.abs(r_cols - med_c).max(axis=1))) < 24.0:
                    continue
            possible[sl] |= comp

    # 6. Clean 2-px border band (2 px on each side of the clean area border):
    # Colour never comes from `picture` here; it comes from the nearest >= 3 px thick area interior
    # (`thick_core`) or a border ink line (`ink_border`). Standalone 1-2 px thin things (twine, spokes,
    # grille bars) keep their own colour. Only opacity comes from `picture`: where the pixel lies strictly
    # between B and F, its projection `t`; elsewhere (ringing, overshoot, speck), 1 inside `in_mask` and 0 outside.
    colour_source = (thick_core & ~ndimage.binary_dilation(line) | ink_border | real_trim | line & non_ramp) & in_mask
    if not colour_source.any():
        colour_source = in_mask

    thin_own = np.zeros((h, w), bool)
    if thick_in.any():
        near_thick = ndimage.binary_dilation(thick_in, iterations=2)
        for aid in range(1, n_areas + 1):
            if area_kind[aid] != 1:
                continue
            sl = objs[aid - 1]
            if sl is None:
                continue
            comp = (labels[sl] == aid) & in_mask[sl]
            if not comp.any() or ndimage.binary_erosion(comp).any():
                continue
            if has_ink_outline and bool((comp & ink_border[sl]).all()):
                continue
            if bool((comp & possible[sl]).any()):
                continue
            # A genuine standalone 1-2 px thin thing extends away from thick areas
            if float((comp & ~near_thick[sl]).mean()) >= 0.35:
                thin_own[sl] |= comp

    band_in = in_mask & ~ndimage.binary_erosion(in_mask, iterations=2)
    out1 = ~in_mask & ~open_m & ndimage.binary_dilation(in_mask, iterations=1)
    band_out = ~in_mask & ~open_m & ndimage.binary_dilation(in_mask, iterations=2)
    out2 = band_out & ~out1
    band2 = band_in | band_out
    if thin_own.any():
        band2 &= ~ndimage.binary_dilation(thin_own, iterations=1)
    if real_trim.any():
        band2 &= ~real_trim
    if line.any():                      # behind the line's outermost pixel the picture is the thing's own
        band2 &= ~(ndimage.binary_dilation(line, np.ones((5, 5))) & ndimage.binary_erosion(in_mask))

    rgb = picture.copy()
    alpha = np.where(in_mask, 1.0, 0.0).astype(np.float32)

    if band2.any() and colour_source.any() and (~in_mask).any():
        sure_ground = ~in_mask & ~band_out & non_ramp
        if not sure_ground.any():
            sure_ground = ~in_mask & ~band_out
        if not sure_ground.any():
            sure_ground = ~in_mask
        f_idx = ndimage.distance_transform_edt(~colour_source, return_distances=False, return_indices=True)
        b_idx = ndimage.distance_transform_edt(~sure_ground, return_distances=False, return_indices=True)
        by, bx = np.nonzero(band2)
        f_px = picture[f_idx[0, by, bx], f_idx[1, by, bx]].astype(np.float32)
        b_px = picture[b_idx[0, by, bx], b_idx[1, by, bx]].astype(np.float32)
        c_px = picture[by, bx].astype(np.float32)

        rgb[by, bx] = np.clip(np.rint(f_px), 0, 255).astype(np.uint8)

        vec = f_px - b_px
        vv = np.sum(vec * vec, axis=1)
        t = np.where(vv > 64.0, np.sum((c_px - b_px) * vec, axis=1) / np.maximum(vv, 1.0), -1.0)
        proj = b_px + np.clip(t, 0.0, 1.0)[:, None] * vec
        resid = np.abs(c_px - proj).max(axis=1)
        between = (vv > 64.0) & (t > 0.02) & (t < 0.98) & (resid <= 20.0)
        on_thing = in_mask[by, bx]
        same_as_after = np.abs(picture[by, bx].astype(np.int16) - after[by, bx].astype(np.int16)).max(axis=1) <= 2
        between &= ~(~on_thing & same_as_after)
        # A pixel beside the mark that has the line's full paint is the line, not ringing.
        inked = line[f_idx[0, by, bx], f_idx[1, by, bx]] & (vv > 64.0) & (t >= .98) & (resid <= 20.0) & ~same_as_after
        if coverage is not None:
            inked &= ~(coverage[by, bx] <= FOOT)
        alpha[by, bx] = np.where(between, t, np.where(on_thing | inked, 1.0, 0.0)).astype(np.float32)

        if band_out.any():
            # Strictly outside-inwards connectivity:
            # `out1` (4-connected to `in_mask`) stays active; `out2` (2 px outside `in_mask`) stays
            # active only where 4-connected to an active `out1` pixel, so no kept outer pixel can
            # ever float across a 0-alpha slit or hang off a diagonal corner.
            active1 = out1 & (alpha > 0.02)
            if out2.any():
                active2_ok = out2 & (alpha > 0.02) & ndimage.binary_dilation(active1, iterations=1)
                drop_out2 = out2 & (alpha > 0.02) & ~active2_ok
                if drop_out2.any():
                    alpha[drop_out2] = 0.0
            active_out = band_out & (alpha > 0.02)
            if active_out.any():
                conn4 = ndimage.binary_propagation(in_mask, mask=in_mask | active_out)
                drop_float = active_out & ~conn4
                if drop_float.any():
                    alpha[drop_float] = 0.0

    a_u8 = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    if line.any() and coverage is not None:             # the areas are decided; along the line its edge is solved as in any other picture
        body = a_u8 >= 128
        told = np.where(_along(np.nan_to_num(coverage), ~body, max(h, w)), np.nan, coverage)
        near = ndimage.binary_dilation(line, np.ones((3, 3)), iterations=band)
        body |= near & ((told >= .9) | (told >= .5) & (min_off > 16)) & ~open_m             # no nick from an area that was too small to count
        guide = make_trimap(body, band)
        guide[open_m] = 0
        solved = known_photo_edge(picture, after, body, told, band, guide=guide)
        if solved is not None:
            near &= guide == 128
            a_u8[near], rgb[near] = solved[near, 3], solved[near, :3]
            agreed = near & apart & confirmed_solid(body, told)
            a_u8[agreed], rgb[agreed] = 255, picture[agreed]
    alpha = a_u8.astype(np.float32) / 255.0
    rgb = np.where((a_u8 > 0)[..., None], rgb, 0)
    if rim_out is not None:
        rim_out[:] = ((alpha > 0.0) & (alpha < 1.0)) | (mask & (alpha < 0.5)) | (~mask & (alpha >= 0.5))
    if gaps_out is not None and possible.any():
        gaps_out[_still_shut(possible & ~open_m, a_u8)] = 2
    return alpha, rgb


def against(picture, after, mask, band=None, closed=None, pixel_art=None, gaps=None, coverage=None,
            independent=False, rim_out=None, gaps_out=None, areas=True, others=None):
    """(alpha 0..1, colour uint8) of the thing in `mask` (bool), whose picture without it is `after`: opacity and unmixed
    colour at its edge follow from what each pixel would be without the thing. Laid over `after` it gives `picture` again.

    Nothing opens in silence because `picture` and `after` agree: only explicit `gaps` open (except in `closed`).
    Where the two pictures differ beside the thing, it covers what the difference needs and no more.
    For pixel art (`pixel_art=True`, or measured by `layer_fill_flat_pixel.detect_fill_style` when `pixel_art is None`),
    edges stay hard binary 0/1 with zero soft halo. When the colours cannot tell the
    rim apart, use cutout-model `coverage` (NaN where the model has no evidence).
    `gaps_out` (uint8) gets 2 where a learned opening may be that stayed shut. In flat art whole areas of one colour are in or out
    (`flat_against`), but not without `areas`: a limb lies on cloth of its own colour, and its outline is known.
    `others` (bool): the outlines of what stays."""
    import numpy as np
    from scipy import ndimage
    from layer_cleanup import recover_foreground
    import cv2
    import photo_rim

    picture, after = (np.ascontiguousarray(np.asarray(x)[..., :3]) for x in (picture, after))
    mask = np.asarray(mask, bool)
    if pixel_art is None and band is None:
        import layer_fill_flat_pixel as lffp

        pixel_art = lffp.detect_fill_style(picture)["style_mode"] == "pixel_art"
    if pixel_art:
        gaps = np.zeros(mask.shape, bool) if gaps is None else np.asarray(gaps, bool)
        hard = mask & ~(gaps if closed is None else gaps & ~closed)
        return hard.astype(np.float32), picture.copy()
    if band is None:                                    # nothing happens where the pictures agree outside the mask
        from layer_paint import window
        win = window(mask | (cv2.absdiff(picture, after).max(axis=2) > 1), 0.02)
        alpha, colour = np.zeros(mask.shape, np.float32), picture.copy()
        if win:
            band = max(2, round(max(mask.shape) / 600))
            alpha[win], colour[win] = against(picture[win], after[win], mask[win], band,
                                              None if closed is None else closed[win], pixel_art=False,
                                              gaps=None if gaps is None else np.asarray(gaps, bool)[win],
                                              coverage=None if coverage is None else coverage[win],
                                              independent=independent, areas=areas, others=None if others is None else others[win],
                                              rim_out=None if rim_out is None else rim_out[win],
                                              gaps_out=None if gaps_out is None else gaps_out[win])
        return alpha, colour
    gaps = np.zeros(mask.shape, bool) if gaps is None else np.asarray(gaps, bool)
    openings = gaps if closed is None else gaps & ~closed
    holes = own_holes(mask, picture, after) & ~gaps & ~openings
    if holes.any() and coverage is not None:
        ids, count = ndimage.label(holes, np.ones((3, 3)))
        keep_h = [
            i for i in range(1, count + 1)
            if not (vals := coverage[ids == i][np.isfinite(coverage[ids == i])]).size
            or float(np.median(vals)) >= 0.5
        ]
        holes = np.isin(ids, keep_h) if keep_h else np.zeros_like(holes)
    mask = (mask | holes) & ~openings
    if not mask.any():
        return np.zeros(mask.shape, np.float32), picture.copy()
    if coverage is not None and band:
        mask = to_its_line(picture, after, mask, coverage, others) & ~openings
    radius, opened, possible, guide, left_out = int(band), None, None, None, None

    def with_line(within):
        """`mask` and what a finder left out of the drawn line round it, unless the cutout denies it."""
        line = photo_rim.outer_line(picture, after, mask, 2 * max(3, round(max(picture.shape[:2]) / 300)), within) & ~openings
        return mask | (line if coverage is None else line & ~(coverage <= FOOT))

    if radius and areas and not pixel_art and _is_flat_art(picture, mask):
        return flat_against(picture, after, mask, radius, closed=closed, gaps=openings,
                            coverage=coverage, rim_out=rim_out, gaps_out=gaps_out, named=gaps & ~openings)
    delta = cv2.absdiff(picture, after).max(axis=2)
    if radius and coverage is not None and (delta > 1).any():
        guide = make_trimap(mask, radius)
        opened, possible = learned_gaps(picture, after, mask, coverage, guide == 255)
        # A cutout model may take a part for the whole, as a plant without its pot: what it left out and is no gap is the thing all the same.
        clear = mask & (coverage < .5)
        left_out = ndimage.binary_propagation(clear & (guide == 255), mask=clear) & ~opened
    if opened is not None and not _hard_flat_or_pixel(picture, mask, pixel_art):
        # Within the band a cutout shows the line better; where it says nothing the line itself is followed.
        body = with_line(radius if np.isfinite(coverage[guide == 128]).mean() >= .5 else 0)
        guide = make_trimap(body, radius)
        guide[openings] = 0
        # Whole-subject cutout coverage says nothing about the border between two parts of it:
        # a wide solid body outside `body` is another part, and a wide faint sheet is shadow haze, never a strand.
        solid_other = _along(np.nan_to_num(coverage), ~body, max(picture.shape[:2]))
        cov_use = np.where(solid_other, np.nan, coverage)
        fringe = ~body & (delta > 1) & np.isfinite(cov_use) & (cov_use > 1 / 255)
        wide_haze = _along(fringe.astype(np.float32), ~body, max(picture.shape[:2]))
        far = fringe & (guide == 0) & ((cov_use >= 0.5) | ~wide_haze)
        rgba = known_photo_edge(picture, after, body, cov_use, radius, guide=guide)
        if rgba is not None:
            if gaps_out is not None:
                gaps_out[_still_shut(possible, rgba[..., 3])] = 2
            outer_strand = far
            if far.any():
                # Preserve loose fringe strands that extend beyond `radius` (and their bridge across `guide == 128`).
                strand = ndimage.binary_propagation(far, mask=fringe, structure=np.ones((3, 3)))
                keep = strand & (cov_use > rgba[..., 3].astype(np.float32) / 255)
                if keep.any():
                    fa = np.clip(cov_use[keep], 0, 1).astype(np.float32)
                    c, b = picture[keep].astype(np.float32), after[keep].astype(np.float32)
                    rgba[keep, :3] = np.clip(
                        np.rint((c - b * (1 - fa[:, None])) / np.maximum(fa[:, None], 1 / 255)), 0, 255).astype(np.uint8)
                    rgba[keep, 3] = np.rint(fa * 255).astype(np.uint8)
                outer_strand = strand & (guide == 0)
            if rim_out is not None:
                rim_out[:] = ((guide == 128) & (body | (rgba[..., 3] > 0))) | outer_strand
            return rgba[..., 3].astype(np.float32) / 255, rgba[..., :3]
    if opened is not None and not pixel_art:
        mask = with_line(0)
    # A thin part is all edge: it keeps a solid middle line, or it would turn into a veil.
    solid = ndimage.binary_erosion(mask, iterations=radius, border_value=1) if radius else mask.copy()
    lost = mask & ~ndimage.binary_dilation(solid, iterations=radius + 1)
    depth = ndimage.distance_transform_edt(np.pad(mask, 1, mode="edge"))[1:-1, 1:-1]
    solid |= lost & ((depth >= 2) | (ndimage.maximum_filter(depth, 5) < 2))     # one or two pixels wide: a line has no middle
    outer = ndimage.binary_dilation(mask, iterations=radius) if radius else mask
    soft, sure = soft_reach(picture, after, mask, radius, 6 * radius) if radius else np.zeros(mask.shape, np.int32), None
    if soft.any():
        inside = ndimage.distance_transform_edt(np.pad(mask, 1, mode="edge"))[1:-1, 1:-1]
        beyond, near = ndimage.distance_transform_edt(soft == 0, return_indices=True)
        solid &= inside > soft                          # it fades inward as far as outward, and only what is deeper has its true colour
        outer |= beyond <= soft[tuple(near)]
        sure = solid | mask & (soft == 0)
        radius = max(radius, int(soft.max()))
    guide = np.where(solid, 255, np.where(outer, 128, 0)).astype(np.uint8)
    win = alpha_window(guide, 3 * radius + 2)
    alpha = np.zeros(mask.shape, np.float32)
    alpha[win] = plate_alpha(picture[win], after[win], guide[win], mask[win].astype(np.float32),
                             anchor_mask=None if sure is None else sure[win], independent=independent)
    delta = cv2.absdiff(picture, after).max(axis=2)
    # The existing difference path can claim hairs beyond the two-pixel band.
    # Where the matte observes that fringe, route that path through it as well.
    rim, rim_alpha, pigment = (model_rim(picture, after, mask, coverage if left_out is None else np.where(left_out, 1, coverage), int(band), blocked=gaps,
                              outer=~mask & (delta > 1))
                    if coverage is not None else (np.zeros_like(mask), None, None))
    same = mask & (guide == 255 if sure is not None else True) & (delta <= 6)
    alpha[same & ~rim] = 1.0
    check = ~mask & (delta > 1) & ~rim
    c, b = picture[check].astype(np.float32), after[check].astype(np.float32)
    least = np.max(np.where(c >= b, (c - b) / np.maximum(255 - b, 1),
                           (b - c) / np.maximum(b, 1)), axis=1)
    alpha[check] = np.maximum(alpha[check], np.minimum(1, np.ceil(least * 255) / 255))
    if pigment is not None:
        alpha[rim] = rim_alpha
    rgba, _ = recover_foreground(picture, alpha, plate=after)
    if pigment is not None:
        rgba[rim, :3] = pigment
        rgba[rgba[..., 3] == 0, :3] = 0
    if coverage is not None:
        agreed = confirmed_solid(mask, coverage)
        rgba[agreed, :3] = picture[agreed]
        rgba[agreed, 3] = 255
    if rim_out is not None:
        rim_out[:] = rim
    if gaps_out is not None and possible is not None:
        gaps_out[_still_shut(possible, rgba[..., 3])] = 2
    return rgba[..., 3].astype(np.float32) / 255, rgba[..., :3]


def refine(jobs, *, engine=DEFAULT_ENGINE, workdir, priority=1, band_px=None, plate=None,
           blend_space="srgb", foreground=False, foreground_rgb=None, clean_haze=True, device="auto"):
    """Refine [(source, rows)] in place. A row can supply an aligned 0/128/255 trimap.

    The matte models hand over their raw alpha. `clean_haze` clears its loose haze here, and each note counts it.
    """
    import numpy as np
    from PIL import Image
    import cutout
    import layer_cleanup

    auto = engine == "auto"
    engine = select_engine(engine, has_plate=plate is not None)
    auto = auto and engine != "plate_cpu" and band_px is None
    if engine not in ENGINES:
        raise ValueError(f"matting engine must be one of {ENGINES}")
    if band_px is not None and (type(band_px) is not int or band_px < 0):
        raise ValueError("band_px must be a nonnegative integer")
    if blend_space not in ("srgb", "linear"):
        raise ValueError("blend_space must be srgb or linear")
    if foreground_rgb is not None and (engine != "trimap_cpu" or plate is None):
        raise ValueError("foreground_rgb requires trimap_cpu and a plate")
    if engine == "plate_cpu" and plate is None:
        raise ValueError("plate_cpu requires an aligned plate")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    items, pending = [], []
    reports = [{"refined": [], "kept": []} for _ in jobs]
    for j, (src, rows) in enumerate(jobs):
        if plate is not None and plate.shape[:2] != src.shape[:2]:
            raise ValueError("plate must share the source canvas")
        radius = band_radius(*src.shape[:2]) if band_px is None else band_px
        for k, row in enumerate(rows):
            if row["role"] not in ("figure", "element") and not (foreground and row["role"] == "part"):
                continue
            mask = np.asarray(row["mask"], dtype=np.float32)
            if mask.shape != src.shape[:2] or not np.isfinite(mask).all():
                raise ValueError("mask must be finite and share the source canvas")
            guide, use, crisp, no_bg = row.get("trimap"), engine, None, False
            if guide is None and (auto or engine == "outline_cpu"):
                guide = outline_trimap(mask) if band_px is None else make_trimap(mask, radius)
                x0, y0, x1, y1 = crop_box(guide, radius)
                cut = np.zeros(mask.shape, bool)
                cut[y0:y1, x0:x1] = outline_cut(src[y0:y1, x0:x1], guide[y0:y1, x0:x1], mask[y0:y1, x0:x1])
                if auto:
                    crisp = edge_crispness(src, cut)
                if not auto or crisp >= CRISP:
                    guide, use = make_trimap(cut, max(OUTLINE_BAND, round(OUTLINE_BAND * max(src.shape[:2]) / REF_SIDE))), "outline_cpu"
                else:
                    guide = make_trimap(mask, radius)
            elif guide is None:
                if engine == "given":
                    guide = np.where(row.get("alpha", mask) > 0, 128, 0).astype(np.uint8)
                elif engine == "pixelmatte" and band_px is None:
                    guide = soft_trimap(src, mask)
                    if guide is None:
                        no_bg = True
                else:
                    guide = make_trimap(mask, radius)
                    if foreground_rgb is not None:
                        guide[guide == 255] = 128
            elif guide.shape != mask.shape or not np.isin(guide, (0, 128, 255)).all():
                raise ValueError("trimap must share the source canvas and contain only 0, 128 and 255")
            if no_bg:
                pending.append((j, k, row, src, mask, None, None, None, use, crisp, True))
                continue
            x0, y0, x1, y1 = crop_box(guide, radius)
            region = np.s_[y0:y1, x0:x1]
            item = None
            if use not in CPU_ENGINES and np.any(guide == 128):
                stem = workdir / f"{j:03d}_{k:03d}"
                item = {"input": str(stem.with_suffix(".png")),
                        "out_mask": str(stem.with_suffix(".mask.png")), "despill": False, "clean_haze": False}
                Image.fromarray(src[region][..., :3]).save(item["input"])
                if engine in TRIMAP_MODELS:
                    item["trimap"] = str(stem.with_suffix(".trimap.png"))
                    Image.fromarray(guide[region]).save(item["trimap"])
                items.append(item)
            pending.append((j, k, row, src, mask, guide, region, item, use, crisp, False))

    fallback_warning = None
    if items and engine == "pixelmatte":
        fits, avail_mib = pixelmatte_ram_fits()
        if not fits:
            engine = PIXELMATTE_FALLBACK
            fallback_warning = (
                f"PixelMatte needs {PIXELMATTE_RAM_MIB // 1024} GiB of free main memory "
                f"({avail_mib} MiB available); used {PIXELMATTE_FALLBACK} instead."
            )
            items, rebuilt = [], []
            for j, k, row, src, mask, guide, region, item, use, crisp, no_bg in pending:
                if no_bg or item is None:
                    rebuilt.append((j, k, row, src, mask, guide, region, item, use, crisp, no_bg))
                    continue
                radius = band_radius(*src.shape[:2]) if band_px is None else band_px
                if row.get("trimap") is None:
                    guide = make_trimap(mask, radius)
                x0, y0, x1, y1 = crop_box(guide, radius)
                region = np.s_[y0:y1, x0:x1]
                new_item = None
                if np.any(guide == 128):
                    stem = workdir / f"{j:03d}_{k:03d}"
                    new_item = {"input": str(stem.with_suffix(".png")),
                                "out_mask": str(stem.with_suffix(".mask.png")), "despill": False,
                                "clean_haze": False,
                                "trimap": str(stem.with_suffix(".trimap.png"))}
                    Image.fromarray(src[region][..., :3]).save(new_item["input"])
                    Image.fromarray(guide[region]).save(new_item["trimap"])
                    items.append(new_item)
                rebuilt.append((j, k, row, src, mask, guide, region, new_item, PIXELMATTE_FALLBACK, crisp, False))
            pending = rebuilt

    if items:
        worker = vitmatte if engine in VITMATTE_MODELS else cutout.extract_batch
        placement = {"device": device} if device != "auto" else {}
        worker(items, engine=engine, priority=priority, **placement)

    for j, _k, row, src, mask, guide, region, item, row_engine, crisp, no_bg in pending:
        if no_bg:
            alpha = np.clip(row.get("alpha", mask), 0, 1).astype(np.float32)
            if src.shape[-1] == 4:
                alpha = np.minimum(alpha, src[..., 3].astype(np.float32) / 255)
            row["alpha"] = alpha
            plain = f"{row['name']}: no background around the layer; kept its alpha and colours unchanged."
            note = {"name": row["name"], "alpha_source": "kept", "note": plain}
            if foreground:
                a_u8 = np.rint(alpha * 255).astype(np.uint8)
                row["foreground"] = np.dstack((src[..., :3].copy(), a_u8))
                note.update(background="unused", clipped_pixels=0)
            row["matte"] = {"engine": row_engine, **{k: v for k, v in note.items() if k != "name"}}
            reports[j].setdefault("notes", []).append(plain)
            reports[j]["refined"].append(note)
            continue
        seg = mask >= 0.5
        note = {"name": row["name"], "alpha_source": row_engine}
        if crisp is not None:
            note["edge_crispness"] = round(crisp, 3)
        if fallback_warning and row_engine == PIXELMATTE_FALLBACK:
            note["fallback"] = fallback_warning
            if fallback_warning not in reports[j].setdefault("warnings", []):
                reports[j]["warnings"].append(fallback_warning)
        if row_engine == "hard":
            alpha = seg.astype(np.float32)
        elif row_engine == "given":
            alpha = np.clip(row.get("alpha", mask), 0, 1)
        else:
            known = guide[region]
            if row_engine in ("trimap_cpu", "outline_cpu"):
                subplate = None if plate is None else plate[region]
                estimate = cpu_alpha(src[region], known, mask[region], plate=subplate,
                                     blend_space=blend_space, foreground_rgb=foreground_rgb)
            elif row_engine == "plate_cpu":
                estimate = plate_alpha(src[region], plate[region], known, mask[region], blend_space=blend_space)
                if row.get("trimap") is None:
                    from scipy.ndimage import binary_opening

                    rough = mask[region]
                    support = rough >= 0.5
                    thin = support & ~binary_opening(support, border_value=1)
                    estimate[thin] = np.maximum(estimate[thin], rough[thin])
            elif item is not None:
                with Image.open(item["out_mask"]) as im:
                    matte = np.asarray(im.convert("L"), dtype=np.uint8)
                if clean_haze:
                    hazy, matte = matte, cutout.clean_alpha_haze(matte)
                    if cleared := cutout.haze_cleared(np.where(known == 128, hazy, 0), matte):
                        note["haze_cleared_px"] = cleared
                estimate = matte.astype(np.float32) / 255
                predicted = estimate >= 0.5
                agree = float((predicted & seg[region]).sum()) / max(1, int((predicted | seg[region]).sum()))
                note["agree"] = round(agree, 3)
                if row_engine not in TRIMAP_MODELS and agree < MIN_AGREE:
                    note["alpha_source"] = "rough_mask"
                    reports[j]["kept"].append(dict(note))
                    if not foreground:
                        continue
                    estimate = seg[region]
            else:
                estimate = known == 255
            alpha = np.zeros_like(mask)
            alpha[region] = constrain(estimate, known)

        if src.shape[-1] == 4:
            source_alpha = src[..., 3] >= 128 if row_engine == "hard" else src[..., 3].astype(np.float32) / 255
            alpha = np.minimum(alpha, source_alpha)
        row["alpha"] = alpha
        if foreground:
            rgba = None
            if (plate is not None and row_engine in VITMATTE_MODELS
                    and (src.shape[-1] == 3 or np.all(src[..., 3] == 255))
                    and not _hard_flat_or_pixel(src[region], seg[region])):
                rgba = known_photo_edge(src[region], plate[region], seg[region], alpha[region],
                                        band_radius(*mask.shape) if band_px is None else band_px,
                                        guide=guide[region], blend_space=blend_space)
                if rgba is None:
                    note["plate_warning"] = "The plate repeats an opaque interior patch, so kept the learned matte."
                else:
                    row["alpha"][region] = rgba[..., 3].astype(np.float32) / 255
                    note["background"] = "plate"
            if rgba is None:
                rgba, colour = layer_cleanup.recover_foreground(
                    src[region], alpha[region], plate=None if plate is None else plate[region],
                    blend_space=blend_space, regularize=(row_engine == "pixelmatte"))
                note.update(colour)
            out = np.zeros((*mask.shape, 4), np.uint8)
            out[region] = rgba
            row["foreground"] = out
        row["matte"] = {"engine": row_engine, **{k: v for k, v in note.items() if k != "name"}}
        reports[j]["refined"].append(note)
    return reports


def rest_over(source, foreground, plate, reach, blend_space="srgb"):
    """(RGBA, the largest difference): what `foreground` over `plate` lacks to be `source` again, on the thing and up to `reach` pixels
    beside it. Laid on top it makes the picture at rest exact. It belongs to that one place and goes when the thing moves."""
    import numpy as np
    from scipy import ndimage
    from checks.colour import linear_to_srgb, srgb_to_linear

    seen, share = foreground[..., 3] > 0, foreground[..., 3:] / 255.0
    zone = ndimage.binary_dilation(seen, iterations=reach) if reach and seen.any() else seen
    if source.shape[-1] == 4:
        zone &= source[..., 3] == 255
    light = (lambda v: srgb_to_linear(v, scale="byte")) if blend_space == "linear" else (lambda v: v / 255.0)
    laid = light(foreground[..., :3]) * share + light(plate[..., :3]) * (1 - share)
    laid = (linear_to_srgb(laid) if blend_space == "linear" else np.rint(laid * 255)).astype(np.int16)
    off = np.abs(laid - source[..., :3]).max(axis=2) * zone
    out = np.zeros((*seen.shape, 4), np.uint8)
    out[off > 0] = np.dstack([source[..., :3], np.full(seen.shape, 255, np.uint8)])[off > 0]
    return out, int(off.max(initial=0))


def true_edges(picture, mask, reach=2, step=24):
    """bool (H, W): where the edge of `mask` is an edge of the picture too. Elsewhere the picture runs on across it."""
    import numpy as np
    from scipy import ndimage

    rgb = picture[..., :3].astype(np.int16)
    beyond = ~ndimage.binary_dilation(mask, iterations=reach)
    if not beyond.any():
        return mask & False
    at = ndimage.distance_transform_edt(~beyond, return_distances=False, return_indices=True)
    return mask & (np.abs(rgb - rgb[tuple(at)]).max(axis=2) >= step)


LINE = 55              # a drawn outline is darker than this in every channel


OTHER = 24             # paint this far from what lies behind it is paint of the thing


def own_holes(solid, picture, behind):
    """bool (H, W): the closed holes of `solid` that the thing itself fills, as a boss on a shield, a button or a zip pull: over most
    of the hole `picture` has other paint than `behind`, the picture without the thing. A gap shows the same in both."""
    import numpy as np
    from scipy import ndimage

    ids, count = ndimage.label(ndimage.binary_fill_holes(solid) & ~solid, np.ones((3, 3)))
    if not count:
        return ids > 0
    other = np.abs(picture[..., :3].astype(np.int16) - behind[..., :3]).max(axis=2)
    return np.isin(ids, 1 + np.flatnonzero(ndimage.median(other, ids, range(1, count + 1)) >= OTHER))


def learned_gaps(picture, behind, mask, coverage, deep):
    """(empty, possible), bool (H, W): what the matte sees through in the `deep` of `mask` and that looks like the ground.
    Nothing is opened by itself: every qualifying place stays solid in `possible` as a numbered question for the caller,
    so a lit face, a rim or a draft remain is never carved out of the thing without an eye on it."""
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import cKDTree

    def off(pixels, colours):                       # how far each pixel is from these colours, a stray one left aside
        colours = colours[::max(1, len(colours) // 4096)].astype(np.float32)
        near = max(1, round(.02 * len(colours)))
        each, which = np.unique(pixels, axis=0, return_inverse=True)
        return float(np.median(cKDTree(colours).query(each.astype(np.float32), k=[near], p=np.inf)[0][which.ravel()]))

    eight = np.ones((3, 3), bool)
    clear = mask & (coverage < .5)
    ids, _count = ndimage.label(ndimage.binary_propagation(clear & deep, eight, mask=clear), eight)
    opened, possible = np.zeros(mask.shape, bool), np.zeros(mask.shape, bool)
    for i, at in enumerate(ndimage.find_objects(ids), 1):
        wide = tuple(slice(max(0, e.start - 5), e.stop + 5) for e in at)
        part, body = ids[wide] == i, mask[wide]
        round_it = ndimage.binary_dilation(part, eight, iterations=4)
        own = round_it & body & (coverage[wide] >= .9)
        if not own.any():
            own = round_it & body & (coverage[wide] >= .5)
        seen = picture[wide][part]
        ground = off(seen, behind[wide][round_it])
        thing = off(seen, picture[wide][own]) if own.any() else OTHER
        if ground >= 2 * OTHER or ground >= thing:
            continue
        reaches = (ndimage.binary_dilation(part, eight) & ~body).any() or any(
            e.start == 0 or e.stop == size for e, size in zip(at, mask.shape))
        if reaches and _own_paint(picture[wide], behind[wide], body, part):
            continue
        possible[wide] |= part
    return opened, possible


def _own_paint(picture, behind, body, part):
    """Whether `part` of the mark `body` is paint of the thing though the ground has such colours somewhere, as a brown pot over a brown
    shelf: right there the ground is another, and it does not run on across the outline either. Through a gap it does one or the other."""
    import cv2
    import numpy as np
    from scipy import ndimage

    def soft(rgb, where):                           # its grain evened out, without the colours beside `where`
        share = cv2.GaussianBlur(where.astype(np.float32), (0, 0), 1)
        return cv2.GaussianBlur(rgb[..., :3] * where[..., None].astype(np.float32), (0, 0), 1) / np.maximum(share, 1e-3)[..., None]

    here = np.where(body[..., None], soft(picture, part), soft(picture, ~body))
    if np.median(np.abs(here - soft(behind, part)).max(axis=2)[part]) < OTHER:
        return False
    core = part & ndimage.binary_erosion(body, iterations=2, border_value=1)       # neither side's soft edge
    beside = ndimage.binary_dilation(part, iterations=5) & ~ndimage.binary_dilation(body, iterations=2)
    if not core.any() or not beside.any():
        return False
    near = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
    return bool(np.median(np.abs(here[beside] - here[tuple(near[:, beside])]).max(axis=1)) >= OTHER)


CUTOUT_SOLID_COV = 0.35


def like_outside(picture, mask):
    """bool (H, W): small places within `mask` whose colour the thing has nowhere near them, while the ground close by outside has it, as
    trousers between curled fingers. No plate is needed, so it also finds what the plate has drawn anew. Only in a drawing: in a photo
    every fold and shade would be such a place, and there the cutout model sees through."""
    import cv2
    import numpy as np
    from scipy import ndimage

    from layer_paint import window

    out, reach = np.zeros(mask.shape, bool), max(16, round(.03 * max(mask.shape)))
    win = window(mask, .03)
    if win is None:
        return out
    here, body, square = np.ascontiguousarray(picture[win][..., :3]), mask[win], np.ones((3, 3), np.uint8)
    inner = ndimage.binary_erosion(body, iterations=2 * max(2, round(max(mask.shape) / 500)))
    steps = cv2.absdiff(cv2.dilate(here, square), cv2.erode(here, square)).max(axis=2)
    if not inner.any() or (steps[inner] <= 3).mean() < FLAT:
        return out
    paint, found = here.astype(np.float32), out[win]
    colours, count = np.unique(here[body] // 24, axis=0, return_counts=True)
    for colour in colours[count >= GAP[2] // 2]:
        middle = np.median(here[body][(here[body] // 24 == colour).all(axis=1)], axis=0)
        like = np.abs(paint - middle).max(axis=2) < OTHER
        ids, _ = ndimage.label(body & like, np.ones((3, 3)))
        for i, at in enumerate(ndimage.find_objects(ids), 1):
            part = ids[at] == i
            if part.sum() < 16 or part.sum() > (reach // 2)**2:
                continue
            wide = tuple(slice(max(0, e.start - reach // 2), e.stop + reach // 2) for e in at)
            part = ids[wide] == i
            if ndimage.distance_transform_edt(np.pad(part, 1)).max() < 1.5:
                continue                                    # a drawn line
            near = ndimage.distance_transform_edt(~part) <= reach // 2
            own, ground = near & body[wide] & ~part, near & ~body[wide]
            if min(own.sum(), ground.sum()) >= GAP[2] and like[wide][own].mean() < .05 and like[wide][ground].mean() > .15:
                found[wide] |= part
    return out


def place_mask(mask, at=None):
    """The bool `mask`, or what of it lies in the box `at`, as the short text that `gap_local_mask` reads."""
    import base64
    import zlib
    import numpy as np

    if at is not None:
        mask = mask[at[1]:at[3], at[0]:at[2]]
    return base64.b64encode(zlib.compress(np.packbits(mask).tobytes(), 9)).decode()


def gap_places(mask, least=16, start=1, *, coverage=None, solid_cut=CUTOUT_SOLID_COV, near=0):
    """The connected pieces of `mask` (bool) as numbered rows: [{"id": "P1", "at": box, "pixels", "mask"}].
    When `coverage` is given, places where no cutout holds the thing solid (`median(coverage) < solid_cut`
    or no finite coverage) come first, largest first, followed by places where a cutout holds the thing solid
    (`cutout_solid: True`), largest first, with `P` numbers running on. Without `coverage`, sorted largest first.
    A crumb of fewer than `least` pixels is left out. Pieces up to `near` pixels apart are one place. `gap_mask` reads a row's own small mask again."""
    import numpy as np
    from scipy import ndimage

    ids, _ = ndimage.label(ndimage.maximum_filter(mask, 2 * -(-near // 2) + 1) if near else mask, np.ones((3, 3)))
    ids = np.where(mask, ids, 0) if near else ids
    raw = []
    for i, at in enumerate(ndimage.find_objects(ids), 1):
        part = ids[at] == i
        if (pixels := int(part.sum())) >= least:
            is_solid = False
            if coverage is not None:
                vals = coverage[at][part]
                fin = vals[np.isfinite(vals)]
                is_solid = bool(fin.size and float(np.median(fin)) >= solid_cut)
            raw.append((1 if is_solid else 0, pixels, at[0].start, at[1].start, at[1].stop, at[0].stop, part, is_solid))
    raw.sort(key=lambda r: (r[0], -r[1], r[2], r[3]))
    return [
        {"id": f"P{start + k}", "at": [x0, y0, x1, y1], "pixels": pixels,
         **({"cutout_solid": True} if is_solid else {}),
         "mask": place_mask(part)}
        for k, (_grp, pixels, y0, x0, x1, y1, part, is_solid) in enumerate(raw)
    ]


def whole_place(mask):
    """The box, size and small mask of `mask` (H, W) as one place, in pieces or not."""
    import base64
    import zlib
    import numpy as np

    y, x = np.nonzero(mask)
    at = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
    return {"at": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1], "pixels": len(x),
            "mask": base64.b64encode(zlib.compress(np.packbits(mask[at]).tobytes(), 9)).decode()}


def is_ground(paint, behind):
    """bool per pixel (N, 3): `paint` is what `behind` shows there, the same or in shade. All three colours fade alike; where the
    ground itself is nearly black nothing can be told, so there it is never the ground."""
    import numpy as np

    paint, behind = (np.asarray(x, np.float32)[:, :3] for x in (paint, behind))
    share = (paint + 8) / (behind + 8)
    return (np.ptp(share, axis=1) <= .15) & (share.mean(axis=1) >= .5) & (share.mean(axis=1) <= 1.12) & (behind.max(axis=1) >= 48)


def gap_local_mask(row, shape):
    """((x0, y0, x1, y1), local_bool_mask): compact bounding box and local mask of one row of `gap_places`."""
    import base64
    import binascii
    import zlib
    import numpy as np

    pid = row.get("id", "?") if isinstance(row, dict) else "?"
    if not isinstance(row, dict) or not isinstance(row.get("mask"), str) or not row["mask"]:
        raise ValueError(f"place {pid} has no mask")
    if not isinstance(row.get("at"), (list, tuple)) or len(row["at"]) != 4:
        raise ValueError(f"place {pid} has no bounding box")
    try:
        x0, y0, x1, y1 = (int(v) for v in row["at"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"place {pid} has a damaged bounding box") from exc
    h, w = int(shape[0]), int(shape[1])
    if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0 or x1 > w or y1 > h:
        raise ValueError(f"place {pid} has a damaged bounding box")
    size = (y1 - y0) * (x1 - x0)
    try:
        raw = zlib.decompress(base64.b64decode(row["mask"], validate=True))
    except (binascii.Error, zlib.error, ValueError) as exc:
        raise ValueError(f"place {pid} has a damaged mask") from exc
    if len(raw) * 8 < size:
        raise ValueError(f"place {pid} has a damaged mask")
    bits = np.unpackbits(np.frombuffer(raw, np.uint8), count=size)
    return (x0, y0, x1, y1), (bits.reshape(y1 - y0, x1 - x0) > 0)


def gap_mask(row, shape):
    """bool `shape`: the place of one row of `gap_places`."""
    import numpy as np

    (x0, y0, x1, y1), local = gap_local_mask(row, shape)
    out = np.zeros(shape, bool)
    out[y0:y1, x0:x1] = local
    return out


def _still_shut(parts, alpha):
    """The connected `parts` (bool) that are solid over most of their area."""
    import numpy as np
    from scipy import ndimage

    ids, count = ndimage.label(parts, np.ones((3, 3)))
    return np.isin(ids, 1 + np.flatnonzero(ndimage.median(alpha, ids, range(1, count + 1)) >= 128)) if count else ids > 0


def with_outline(picture, body, reach, shut):
    """`body` with the dark line that runs along it, no wider than `reach`, and without hairs and slivers thinner than a line."""
    import cv2
    import numpy as np
    from scipy import ndimage

    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(reach / 4)) + 1,) * 2) > 0
    wide = len(disk)
    dark = body | (picture[..., :3].max(axis=2) < LINE) & (ndimage.distance_transform_edt(~body) <= reach) & ~shut
    grown = ndimage.binary_propagation(ndimage.binary_dilation(body, iterations=2) & dark, mask=dark)      # one soft pixel can part line and cloth
    grown = ndimage.binary_closing(np.pad(grown, wide), disk)[wide:-wide, wide:-wide] & (dark | ~shut)
    at = ndimage.distance_transform_edt(~dark, return_distances=False, return_indices=True)
    seen = picture[..., :3].astype(np.int16)
    calm = lambda near: (seen - seen[tuple(near)]).max(axis=2) < 24
    far, cloth = ndimage.distance_transform_edt(~body, return_indices=True)
    grown &= dark | calm(at) | (far <= 1.5) & calm(cloth)           # a small true hole stays open: lighter than what is round it
    return ndimage.binary_opening(grown, disk)


def line_width(picture, mask, same):
    """how far the drawn outline of a thing reaches out of `mask`, one pixel over the mean of where it does not lie on an equal line (`same`); 0 without one"""
    import numpy as np
    from scipy import ndimage

    if not drawn(picture, mask):
        return 0.
    far = ndimage.distance_transform_edt(~mask)
    dark, near = picture[..., :3].max(axis=2) < LINE, (far > 0) & (far <= max(3., .008 * float(np.hypot(*mask.shape))))
    free = (far == 1) & ~(dark & same)
    return 1 + float((near & dark & ~same).sum() / max(1, free.sum()))


def drawn(picture, mask):
    """is the thing of `mask` drawn with an outline: does a dark line run along most of its rim"""
    import numpy as np
    from scipy import ndimage

    near = max(2., .004 * float(np.hypot(*mask.shape)))
    rim = mask & ~ndimage.binary_erosion(mask)
    line = picture[..., :3].max(axis=2) < LINE
    line &= ~ndimage.binary_opening(line, np.ones((2 * int(near) + 1,) * 2))      # a dark cloth beside it is no line
    return bool(rim.any()) and float((ndimage.distance_transform_edt(~line)[rim] <= near).mean() if line.any() else 0) > .8


def unseen_edge(picture, mask):
    """bool map: beside the rim of `mask`, where the colours on its two sides are as good as the same"""
    import numpy as np
    from scipy import ndimage

    far = max(4., .008 * float(np.hypot(*mask.shape)))
    inner, outer = ndimage.distance_transform_edt(mask), ndimage.distance_transform_edt(~mask)

    def beside(depth):                                  # the colour a little off the rim, carried to it
        ring = ((depth > .3 * far) & (depth < 1.5 * far)).astype(np.float32)
        weight = ndimage.gaussian_filter(ring, far)
        return np.dstack([ndimage.gaussian_filter(picture[..., c] * ring, far) for c in range(3)]) / np.maximum(weight, 1e-4)[..., None], weight > .01

    (own, near_own), (ground, near_ground) = beside(inner), beside(outer)
    return (inner + outer <= far) & near_own & near_ground & (np.abs(own - ground).max(axis=2) < 18)


def cut_marked(jobs, *, workdir, engine=DEFAULT_ENGINE, priority=1):
    """[uint8 RGBA] of things that are marked in a picture of which they are only a part, as a garment on its wearer.

    A job: `picture`, `mask`, and what is known: `front` (stands before the thing), `openings` (shows what lies behind it),
    `others` (cloth beside it), `behind` (the picture without it), `cover` (hid it, now painted: no hole there).
    The learned cutout or the clean contour of `refine` finds the edge; along an edge that nobody can see, light cloth on
    light ground, the mask decides. What the mask held and the contour smoothed away stays where the picture has an edge
    there as well: fringe, lace, pale trim. Seen paint stays exact but in the soft edge, which is freed of the colour behind it."""
    import numpy as np
    from scipy import ndimage
    import layer_cleanup

    off = lambda job: np.zeros(job["mask"].shape, bool)
    rows = [{"name": f"piece{i}", "role": "element", "mask": np.asarray(j["mask"], bool).astype(np.float32)} for i, j in enumerate(jobs)]
    refine([(j["picture"][..., :3], [r]) for j, r in zip(jobs, rows)], engine=engine, workdir=workdir, priority=priority)
    backed = {}
    hard_flat = {}
    for i, job in enumerate(jobs):
        if job.get("behind") is not None:
            hard_flat[i] = _hard_flat_or_pixel(job["picture"][..., :3], np.asarray(job["mask"], bool))
    if engine == "auto":
        for i, (job, row) in enumerate(zip(jobs, rows)):
            if (job.get("behind") is not None and row["matte"]["engine"] == "outline_cpu"
                    and not drawn(job["picture"], row["mask"] >= .5) and not hard_flat[i]):
                backed[i] = {**row}
        if backed:
            refine([(jobs[i]["picture"][..., :3], [row]) for i, row in backed.items()],
                   engine="vitmatte_base", workdir=Path(workdir) / "backed", priority=priority)
    out = []
    for i, (job, row) in enumerate(zip(jobs, rows)):
        picture, mask = np.ascontiguousarray(job["picture"][..., :3]), np.asarray(job["mask"], bool)
        alpha, shut = np.asarray(row["alpha"], np.float32).copy(), job.get("front", off(job)) | job.get("openings", off(job))
        shut = shut | job.get("others", off(job)) & (picture.max(axis=2) >= 40)      # of other cloth only a black line can be its own
        fitted, marked_body = None, mask
        plate = job.get("behind")
        learned = row if row["matte"]["engine"] in VITMATTE_MODELS else backed.get(i)
        if plate is not None and learned is not None and not hard_flat.get(i):
            marked_body = (mask | own_holes(mask, picture, plate)) & ~shut
            radius = band_radius(*mask.shape)
            guide = make_trimap(marked_body, radius)
            guide[shut] = 0
            guide[job.get("cover", off(job)) & marked_body] = 255
            fitted = known_photo_edge(picture, plate, marked_body, learned["alpha"], radius, guide=guide)
            if fitted is not None and i not in backed:
                out.append(fitted)
                continue
        dark = picture.max(axis=2) < LINE
        if job.get("behind") is not None:               # a line that stands there without the thing as well is not its own
            same = np.abs(picture.astype(np.int16) - job["behind"][..., :3]).max(axis=2) < OTHER
            line = line_width(picture, mask, same)
            shut = shut | dark & (ndimage.distance_transform_edt(~mask) > np.where(same, line, line + 1 if line else np.inf))      # nor is one wider than its own
            mask = mask | own_holes(mask, picture, job["behind"]) & ~shut
            alpha[mask & (np.asarray(row["mask"]) < .5)] = 1
        if (mask & dark).sum() < .3 * mask.sum() and not drawn(picture, mask):       # no outline: what is black at its rim is the shade beside it
            size = float(np.hypot(*mask.shape))
            wide = dark & ndimage.binary_dilation(ndimage.binary_opening(dark, np.ones((2 * round(.0015 * size) + 1,) * 2)), iterations=2)      # a thin line is its own
            depth = mask & wide & ~job.get("cover", off(job)) & (ndimage.distance_transform_edt(mask) <= .01 * size)
            shut = shut | ndimage.binary_propagation(depth & ~ndimage.binary_erosion(mask), mask=depth)
            if job.get("behind") is not None:
                shut = shut | dark & ~mask
        if row["matte"]["engine"] == "outline_cpu":
            reach = 1.5 * OUTLINE_NEAR * float(np.hypot(*mask.shape))
            body = with_outline(picture, (alpha >= .5) & ~shut, reach, shut)
            alpha = np.where(body == (alpha >= .5), alpha, body).astype(np.float32)
            alpha[ndimage.binary_erosion(body)] = 1
            alpha[~ndimage.binary_dilation(body)] = 0
        else:
            alpha = np.where(unseen_edge(picture, mask), mask, alpha).astype(np.float32)
        groups, count = ndimage.label(mask & (alpha < .5), np.ones((3, 3)))
        if count:
            own = true_edges(picture, mask)
            if job.get("behind") is not None:               # what is seen without the thing as well is not its own
                own &= np.abs(picture.astype(np.int16) - job["behind"][..., :3]).max(axis=2) >= 24
            ids, size = range(1, count + 1), np.bincount(groups.ravel())[1:]
            true = np.asarray(ndimage.mean(own, groups, ids)) >= .6
            black = (np.asarray(ndimage.median(picture.max(axis=2), groups, ids)) < LINE) & (size >= 4)
            row = true & black                              # a lone black hair is the line of something else, a row of alike ones is fringe
            row &= np.abs(np.log2(size / max(1, np.median(size[row])))) < 1 if row.any() else row
            along = np.asarray(ndimage.mean(ndimage.distance_transform_edt(alpha < .5) <= 3, groups, ids)) >= .9      # its own outline, in dashes
            true = true & ~black | row & (row.sum() >= 4) | black & along
            # Pale trim on pale ground: too faint for an edge, but as deep as no sliver of a mark, and evenly another tone.
            depth, beside = np.asarray(ndimage.maximum(ndimage.distance_transform_edt(mask & (alpha < .5)), groups, ids)), ~ndimage.binary_dilation(mask, iterations=2)
            for i in np.flatnonzero(~true & ~black & (depth >= 2) & (size >= 12)):
                part = groups == i + 1
                ring = ndimage.binary_dilation(part, iterations=6) & beside
                if job.get("behind") is not None:           # the picture without the thing tells ground from trim
                    same = np.median(np.abs(picture[part].astype(np.int16) - job["behind"][..., :3][part]).max(axis=1)) < 6
                else:                                       # a long strip is ground that the mark took along
                    same = size[i] > 40 * depth[i] ** 2
                true[i] = ring.any() and not same and np.abs(np.median(picture[part], axis=0) - np.median(picture[ring], axis=0)).max() >= 6
            alpha[np.isin(groups, 1 + np.flatnonzero(true))] = 1
        alpha[shut] = 0
        if job.get("cover") is not None:
            alpha, _ = close_hidden_interiors(picture, alpha, job["cover"], openings=shut)
        alpha, _ = layer_cleanup.drop_loose_crumbs(alpha)
        rgb, soft = picture.copy(), (alpha > .004) & (alpha < .96)
        if soft.any():
            rgb[soft] = layer_cleanup.unmix_rim(picture, alpha >= .5, alpha)[0][soft]
        alpha = np.rint(alpha * 255).astype(np.uint8)
        rgba = np.dstack([np.where((alpha > 0)[..., None], rgb, 0), alpha]).astype(np.uint8)
        if fitted is not None:
            # Leave the crisp solution on the rest of the layer. Refit where
            # the crisp outline took a visible strip both the mark and matte omit.
            overhang = (alpha >= 128) & ~marked_body & (learned["alpha"] < .25)
            labels, count = ndimage.label(overhang, np.ones((3, 3)))
            large = np.bincount(labels.ravel(), minlength=count + 1) >= GAP[2]
            large[0] = False
            edit = ndimage.binary_dilation(large[labels], iterations=2) & (fitted[..., 3] <= alpha)
            rgba[edit] = fitted[edit]
        out.append(rgba)
    return out


_staying = ContextVar("staying_vitmatte", default=None)
STAY_SECONDS = 120      # a staying worker without a new question ends, so that it never outlives a caller that died


@contextmanager
def vitmatte_stays(pixels=0):
    """Load ViTMatte once for all calls made in here, one after the other. The first call starts the worker.

    `pixels` is the size of the largest picture to come, so that the first question reserves memory for it.
    Inside another such block the worker of the outer one answers, and stays until that ends."""
    if held := _staying.get():
        held["pixels"] = max(held["pixels"], pixels)
        yield
        return
    with TemporaryDirectory(prefix="vitmatte-") as folder:
        held = {"folder": Path(folder), "asked": 0, "worker": None, "pixels": pixels}
        token = _staying.set(held)
        try:
            yield
        finally:
            _staying.reset(token)
            (held["folder"] / "end").touch()
            if held["worker"]:
                held["worker"].join()


def _ask_staying(held, job, run):
    """One question to the staying worker, or to a new one when it has ended for lack of questions."""
    folder, number = held["folder"], held["asked"]
    held["asked"] += 1
    ask, done = folder / f"{number}.json", folder / f"{number}.done"
    ask.with_suffix(".part").write_text(json.dumps({**job, "stay": [str(folder), number], "pixels": held["pixels"]}))
    ask.with_suffix(".part").replace(ask)
    for _ in range(2):
        if not held["worker"] or not held["worker"].is_alive():
            held["fault"] = None

            def work():
                try:
                    run(ask)
                except BaseException as exc:  # noqa: BLE001 - raised again in the caller's thread
                    held["fault"] = exc

            held["worker"] = threading.Thread(target=copy_context().run, args=(work,), daemon=True)
            held["worker"].start()
        while not done.exists() and held["worker"].is_alive():
            time.sleep(.01)
        if held["fault"]:
            raise held["fault"]
        if done.exists():
            return
    raise RuntimeError("The ViTMatte worker ended without an answer.")


def vitmatte(items, *, engine="vitmatte_base", priority=1, device="auto", card_only=False):
    """Alpha for each {"input", "trimap", "out_mask"} crop with ViTMatte, in one worker and one GPU lease.

    With `card_only` nothing is written on a machine without a graphics card."""
    import segment
    import worker_run

    if engine in REMOVED_ENGINES:
        raise ValueError(REMOVED_ENGINES[engine])
    try:
        folder = segment.find_model_dir(VITMATTE_MODELS[engine])
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{exc}. ./art install --component {engine} fetches it.") from exc
    job = {"items": [{**{k: str(Path(item[k]).resolve()) for k in ("input", "trimap", "out_mask")}, **({"card_only": True} if card_only else {})} for item in items],
           "model": str(folder), "engine": engine, "priority": priority, "device": device}

    def run(job_file):
        import gpu_cards
        worker_run.run([str(segment.ml_python()), "-I", str(Path(__file__).resolve()), str(job_file)],
                       gpu_cards.small_card_env(segment._worker_env(), device=device), "layer matte vitmatte")

    if held := _staying.get():
        return _ask_staying(held, job, run)
    job_file = Path(items[0]["out_mask"]).parent / "vitmatte_job.json"
    job_file.write_text(json.dumps(job))
    run(job_file)


def tiles(unknown, side=TILE):
    """[(y0, x0, y1, x1)] of at most `side` pixels a side, LAP shared, over a crop; only those with something to solve."""
    def cuts(size):
        if size <= side:
            return [(0, size)]
        n = -(-(size - LAP) // (side - LAP))
        return [(at, at + side) for at in (round(i * (size - side) / (n - 1)) for i in range(n))]

    h, w = unknown.shape
    return [(y0, x0, y1, x1) for y0, y1 in cuts(h) for x0, x1 in cuts(w) if unknown[y0:y1, x0:x1].any()]


def solve_tiled(solve, rgb, tri, side=TILE):
    """Alpha of a crop from `solve(rgb, tri)` on its tiles. Where tiles overlap, each fades out toward its own rim."""
    import numpy as np

    total, weight = np.zeros(tri.shape, np.float32), np.zeros(tri.shape, np.float32)
    boxes = tiles(tri == 128, side)
    for y0, x0, y1, x1 in boxes:
        part = solve(rgb[y0:y1, x0:x1], tri[y0:y1, x0:x1])
        if len(boxes) == 1 and part.shape == tri.shape:
            return part
        near = [np.minimum(np.arange(n), np.arange(n)[::-1]) + 1. for n in part.shape]
        fade = np.minimum(np.minimum.outer(*near), LAP).astype(np.float32)
        total[y0:y1, x0:x1] += part * fade
        weight[y0:y1, x0:x1] += fade
    return total / np.maximum(weight, 1)


def solve_in_room(ways, rgb, tri, *, short, clear):
    """Alpha from the first of `ways`, (name, solve, tile side), whose memory suffices. One that ran `short` is not tried again."""
    while True:
        name, solve, side = ways[0]
        try:
            return solve_tiled(solve, rgb, tri, side)
        except short:
            if len(ways) == 1:
                raise
        ways.pop(0)
        clear()
        print(f"ViTMatte: too little card memory for {name}, going on with {ways[0][0]}.", file=sys.stderr, flush=True)


def _questions(job):
    """The crops of a job, and for a staying worker those of every later question until the caller is through."""
    if "stay" not in job:
        yield from job["items"]
        return
    folder, number = Path(job["stay"][0]), job["stay"][1]
    while True:
        yield from job["items"]
        (folder / f"{number}.done").touch()
        number += 1
        since = time.monotonic()
        while not (ask := folder / f"{number}.json").exists():
            if (folder / "end").exists() or not folder.exists() or time.monotonic() - since > STAY_SECONDS:
                return
            time.sleep(.01)
        job = json.loads(ask.read_text())


def _worker(job_file) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from contextlib import nullcontext
    import hashlib
    import numpy as np
    import torch
    from PIL import Image
    from broker_runner import gpu
    from host_info import worker_card

    job = json.loads(Path(job_file).read_text())
    device = worker_card(torch, job["device"])
    import lease_ram
    lease_job = {"model": job.get("engine", "vitmatte_base"), "transient": True, "starts_short": True,
                 "task": "layer_matte:" + hashlib.sha256(json.dumps(job["items"]).encode()).hexdigest()[:16],
                 "resources": {"vram_mib": VITMATTE_VRAM_MIB, "source": "layer_matte_budget", "hard_limit": True}}
    if hint := lease_ram.ram_hint([item.get("input") for item in job["items"]], pixels=job.get("pixels", 0)):
        lease_job["ram_hint"] = hint
    lease = gpu(lease_job, int(job["priority"]), lambda: None, warm_weights=(job["model"],))
    with lease if device != "cpu" else nullcontext():
        from transformers import VitMatteForImageMatting, VitMatteImageProcessor
        proc = VitMatteImageProcessor.from_pretrained(job["model"], local_files_only=True)
        model = VitMatteForImageMatting.from_pretrained(job["model"], local_files_only=True, use_safetensors=True).eval()

        def solver(where):
            def solve(rgb, tri):
                model.to(where)
                inputs = proc(images=Image.fromarray(rgb), trimaps=Image.fromarray(tri), return_tensors="pt").to(where)
                with torch.no_grad():
                    return model(**inputs).alphas[0, 0, :tri.shape[0], :tri.shape[1]].float().cpu().numpy()
            return solve

        ways = [(f"tiles of {side} px", solver(device), side) for side in (TILE, TILE // 2)] if device != "cpu" else []
        ways.append(("the processor", solver("cpu"), TILE))
        for item in _questions(job):
            if item.get("card_only") and device == "cpu":
                continue
            with Image.open(item["input"]) as im:
                rgb = np.asarray(im.convert("RGB"))
            with Image.open(item["trimap"]) as im:
                known = np.asarray(im.convert("L"))

            alpha = solve_in_room(ways, rgb, known, short=torch.OutOfMemoryError, clear=torch.cuda.empty_cache)
            alpha = np.where(known == 255, 1.0, np.where(known == 0, 0.0, np.clip(alpha, 0, 1)))
            Image.fromarray(np.rint(alpha * 255).astype(np.uint8)).save(item["out_mask"])
        del model
        if device == "cuda":
            from step_measure import peak, process_peak
            peak(process_peak(torch))
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.exit(_worker(sys.argv[1]))

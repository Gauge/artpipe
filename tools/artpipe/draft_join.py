"""Compose a bounded edit into its source at a quiet structural border.

join(source, draft, *, exclude=None, protect=None, neighbours=None, goes_too=None,
follow_connected=False) returns (joined RGBA, matched draft RGBA, source weight L,
facts). Input images are Pillow images. Masks are canvas-sized boolean/grayscale
arrays or Pillow L images.
"""
import math

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import seam_cut
from call_memory import SHARED_POOL, BoundedMemory, content_key, is_missing
from mask_distance import precise_distance

_REGISTER_MEMORY = BoundedMemory(max_entries=16, pool=SHARED_POOL)
_TONE_MEMORY = BoundedMemory(max_entries=12, pool=SHARED_POOL)

STEP = 40                 # levels: a painted place that differs by more from what lies beside it shows something else, not another tone

KEPT_WHOLE = 254.5 / 255  # from here on a neighbour's pixel is the source's own; below it its share counts
LINE_MEETS_PX = 2.2       # a line that crosses the border may be this far off and still meet
BORDER_LINE_STEP_PX = 1.25  # border-crossing line step above ~1 px is reported as a broken border step


def _mask(value, shape):
    if value is None:
        return np.zeros(shape, dtype=bool)
    if isinstance(value, Image.Image):
        value = np.asarray(value.convert("L")) >= 128
    value = np.asarray(value, dtype=bool)
    if value.shape != shape:
        raise ValueError("Join mask must match the source canvas")
    return value


def _mask_alpha(value, shape):
    if value is None:
        return np.zeros(shape, dtype=np.float32)
    if isinstance(value, Image.Image):
        arr = np.asarray(value.convert("L"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(value)
        if arr.dtype == bool:
            arr = arr.astype(np.float32)
        elif np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr.astype(np.float32), 0.0, 1.0)
        else:
            arr = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    if arr.shape != shape:
        raise ValueError("Join mask must match the source canvas")
    return arr


def _small(array, limit, method=cv2.INTER_AREA):
    h, w = array.shape[:2]
    scale = min(1, limit / max(h, w))
    return cv2.resize(array, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=method)


def _fast_blur(array, sigma: float):
    """Exact Gaussian blur for small sigmas; band-limited pyramid blur for large sigmas on big images."""
    s = float(sigma)
    if s <= 0.0:
        return array
    h, w = array.shape[:2]
    if s <= 5.0 or max(h, w) <= 1024:
        return cv2.GaussianBlur(array, (0, 0), s)
    scale = max(0.125, min(0.5, 3.0 / s))
    sh, sw = max(8, int(round(h * scale))), max(8, int(round(w * scale)))
    small = cv2.resize(array, (sw, sh), interpolation=cv2.INTER_LINEAR)
    blurred = cv2.GaussianBlur(small, (0, 0), s * scale)
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


def _detect_pixel_art(rgb_u8, *, pixel_art: bool | None = None) -> bool:
    """Use the project's single grid-based pixel-art detector (`layer_fill_flat_pixel.detect_fill_style`).

    If the caller supplies `pixel_art` explicitly (True or False), the caller's field wins.
    """
    if pixel_art is not None:
        return bool(pixel_art)
    import layer_fill_flat_pixel as lffp

    return bool(lffp.detect_fill_style(np.asarray(rgb_u8, dtype=np.uint8)[..., :3]).get("style_mode") == "pixel_art")


def _fmt_offset(val, scale: float = 1.0):
    if val is None or isinstance(val, str):
        return "not measured"
    return round(float(val) * float(scale), 2)


def _difference(a, b):
    return np.max(cv2.absdiff(a, b), axis=2).astype(np.float32)


def _line_map(shape, matrix):
    """Map the line correction without inventing texels outside the draft."""
    h, w = shape
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    dx = (matrix[0, 0] - 1) * x + matrix[0, 1] * y + matrix[0, 2]
    dy = matrix[1, 0] * x + (matrix[1, 1] - 1) * y + matrix[1, 2]
    margin = max(2., max(h, w) * .03, 2 * np.max(np.abs(dx)), 2 * np.max(np.abs(dy)))
    distance = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y))
    t = np.clip(distance / margin, 0, 1)
    taper = t * t * (3 - 2 * t)
    map_x = np.clip(x + dx * taper, 0, w - 1)
    map_y = np.clip(y + dy * taper, 0, h - 1)
    return map_x, map_y


def _remap_draft(draft, mapping, pixel_art, *, native=None):
    if mapping is None:
        return draft
    if native is not None and native.shape[:2] != draft.shape[:2]:
        h, w = draft.shape[:2]
        dh, dw = native.shape[:2]
        x, y = mapping
        mapping = ((x + .5) * (dw / w) - .5, (y + .5) * (dh / h) - .5)
        draft = native
    return cv2.remap(draft, *mapping, cv2.INTER_NEAREST if pixel_art else cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def _compose_maps(first, second):
    if first is None:
        return second
    if second is None:
        return first
    return tuple(cv2.remap(axis, *second, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                 for axis in first)


def _inventions(src, draft, core_hint, width):
    """Find coherent edges supplied by the draft alone outside the marked thing."""
    orig_h, orig_w = src.shape[:2]
    if max(orig_h, orig_w) > 1536:
        sc = 1024.0 / float(max(orig_h, orig_w))
        sh, sw = max(32, int(round(orig_h * sc))), max(32, int(round(orig_w * sc)))
        inv_s, edg_s = _inventions(
            cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA),
            cv2.resize(draft, (sw, sh), interpolation=cv2.INTER_AREA),
            cv2.resize(core_hint.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0,
            max(4.0, width * sc),
        )
        return (
            cv2.resize(inv_s.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0,
            cv2.resize(edg_s.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0,
        )
    def strength(rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        softened = cv2.GaussianBlur(gray, (0, 0), max(.7, width / 28))
        dx = cv2.Sobel(softened, cv2.CV_32F, 1, 0, scale=.125)
        dy = cv2.Sobel(softened, cv2.CV_32F, 0, 1, scale=.125)
        return np.hypot(dx, dy), dx, dy

    before, sx, sy = strength(src)
    after, gx, gy = strength(draft)
    reach = max(2, round(width / 8))
    footprint = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    old_near = cv2.dilate(before, footprint)
    # Compare locally. A small bright step is significant on calm water but
    # the same gradient is irrelevant in fabric or hand-painted brushwork.
    local = _fast_blur(before, max(2., width / 4))
    edges = (after > np.maximum(1.6, 2 * local + 1)) & (after > 1.6 * old_near + .75)
    def smooth(value):
        return _fast_blur(value, max(1.5, reach))
    coherence = np.hypot(smooth(gx*gx - gy*gy), smooth(2*gx*gy)) / np.maximum(smooth(gx*gx + gy*gy), .01)
    macro_before = np.hypot(smooth(sx), smooth(sy))
    macro_after = np.hypot(smooth(gx), smooth(gy))
    persistent = (macro_after > 1.4) & (macro_after > 1.4 * cv2.dilate(macro_before, footprint) + .6)
    edges &= (coherence > .76) & ((local < .75) | persistent) & (_distance_from(core_hint) > 1)
    # A genuinely removed source edge can uncover texture from the same
    # surface. Its immediate neighbourhood is not proof of an invention.
    removed = (before > 1.6 * cv2.dilate(after, footprint) + 1) & (before > 2.5)
    edges &= (_distance_from(removed) >= width / 3) | (local < .75)
    labels, count = ndimage.label(edges, structure=np.ones((3, 3), np.uint8))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    long_enough = np.zeros(count + 1, bool)
    for label, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        if sizes[label] < max(12, round(width * 1.1)):
            continue
        h, w = ys.stop - ys.start, xs.stop - xs.start
        if max(h, w) < width:
            continue
        section = np.s_[ys, xs]
        support = labels[section] == label
        # On a smooth surface a new long curve is visible even at low
        # contrast. On a textured surface insist on a long ridge, so isolated
        # brush strokes and grain do not masquerade as objects.
        long_enough[label] = (max(h, w) >= 2.4 * min(h, w)
                              or float(np.median(local[section][support])) < .75)
    invented = long_enough[labels]
    return cv2.dilate(invented.astype(np.uint8), footprint) > 0, invented


def _distance_from(mask):
    if mask.any() and not mask.all():
        return precise_distance(mask)
    return np.full(mask.shape, 0 if mask.any() else max(mask.shape) + 100, np.float32)


def _coarse_changes(src, draft, target, width):
    """Measure continuous low-frequency change, independently of grain."""
    orig_h, orig_w = src.shape[:2]
    if max(orig_h, orig_w) > 1536:
        sc = 1024.0 / float(max(orig_h, orig_w))
        sh, sw = max(32, int(round(orig_h * sc))), max(32, int(round(orig_w * sc)))
        val_s, str_s, thr = _coarse_changes(
            cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA),
            cv2.resize(draft, (sw, sh), interpolation=cv2.INTER_AREA),
            cv2.resize(target.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0,
            max(4.0, width * sc),
        )
        return (
            cv2.resize(val_s, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR),
            cv2.resize(str_s.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0,
            thr,
        )
    sigma = max(1., width / 7)
    before = _fast_blur(src.astype(np.float32), sigma)
    after = _fast_blur(draft.astype(np.float32), sigma)
    residual = before - after
    broad = _fast_blur(residual, 2 * sigma)
    value = np.maximum(.66 * np.max(np.abs(residual), axis=2), np.max(np.abs(broad), axis=2))
    outside = value[~target]
    # Use the less changed half of the scene to estimate the redraw floor.
    floor = float(np.quantile(outside, .35)) if len(outside) else 0.
    threshold = max(7., 2.5 * floor + 5.)
    strong = value >= threshold
    size = max(1, round(width / 9))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * size + 1,) * 2)
    # A shifted edge leaves adjacent light and dark lobes whose broad
    # residual cancels. It should not join a shadow to a distant object.
    light = cv2.transform(residual, np.array([[.2126, .7152, .0722]], np.float32))
    low = cv2.transform(broad, np.array([[.2126, .7152, .0722]], np.float32))
    paired = (cv2.dilate(light, kernel) > .45 * threshold) & (cv2.erode(light, kernel) < -.45 * threshold)
    strong &= ~(paired & (np.abs(low) < .75 * threshold) & ~target)
    strong = cv2.morphologyEx(strong.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    return value, strong, threshold


def _unnamed_change(src, draft, width):
    """What a draft changed when nobody named it: the coherent difference that one shift of the whole picture leaves."""
    difference = _fast_blur(draft.astype(np.float32) - src, max(1., width / 7))
    size = np.abs(difference).max(axis=2)
    # A sky that covers most of the picture may be the change itself, and then the less changed part tells the drift.
    shifts = [np.median(part, axis=0) for part in (difference.reshape(-1, 3), difference[size <= np.quantile(size, .35)])]
    drift = min(shifts, key=lambda shift: (np.abs(difference - shift).max(axis=2) > 16).mean())
    level = np.clip(draft - drift, 0, 255).astype(np.uint8)
    _, strong, _ = _coarse_changes(src, level, np.zeros(src.shape[:2], bool), width)
    return _distance_from(strong) < width / 2


def _boxes(mask):
    labels, count = ndimage.label(mask)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    parts = []
    for number, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        parts.append({"box": [xs.start, ys.start, xs.stop, ys.stop], "pixels": int(sizes[number])})
    return sorted(parts, key=lambda part: -part["pixels"])


def _core(value, strong, target, width, threshold):
    """Follow coherent changes from the marked thing, without crossing a kept region."""
    if not target.any():
        components, count = ndimage.label(strong)
        if count == 0:
            return target
        mass = np.bincount(components.ravel(), weights=value.ravel(), minlength=count + 1)
        mass[0] = 0
        target = components == int(mass.argmax())
    gap = _distance_from(target)
    y, x = np.nonzero(target)
    span = min(np.ptp(x) + 1, np.ptp(y) + 1)
    # This is an association distance from the putative caster, not a
    # rectangular edge for the paste. More distant marks remain inspectable.
    reach = width + span
    # The mark is a hint about the thing. Do not use the filled box
    # as a bridge between otherwise separate residual components.
    components, count = ndimage.label(strong & (gap < reach))
    sizes = np.bincount(components.ravel(), minlength=count + 1)
    inside = np.bincount(components[target], minlength=count + 1)
    linked = inside >= np.maximum(3., .12 * np.minimum(sizes, target.sum()))
    linked[0] = False
    seed = target | linked[components]
    # A detached strong patch can belong to the same effect, but it must be
    # close to the core and have enough of its area there.
    distance = _distance_from(seed)
    close = (distance < width / 2) & (value > 1.35 * threshold)
    contact = np.bincount(components[close], minlength=count + 1)
    linked |= (contact >= .12 * sizes) & (sizes > width * width / 8)
    linked[0] = False
    seed |= linked[components]
    # Low-contrast fringes belong to a coherent change, but do not open a
    # route for a second change elsewhere in the picture.
    fringe = (_distance_from(seed) < width / 2) & (value >= threshold * .45)
    return ndimage.binary_fill_holes(seed | fringe) | target


def _structure(src, draft, width):
    """Price the cut by differences of edge position/shape, then tone."""
    orig_h, orig_w = src.shape[:2]
    if max(orig_h, orig_w) > 1536:
        sc = 1024.0 / float(max(orig_h, orig_w))
        sh, sw = max(32, int(round(orig_h * sc))), max(32, int(round(orig_w * sc)))
        mm_s, bg_s = _structure(
            cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA),
            cv2.resize(draft, (sw, sh), interpolation=cv2.INTER_AREA),
            max(4.0, width * sc),
        )
        return (
            cv2.resize(mm_s, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR),
            cv2.resize(bg_s, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR),
        )
    a = _fast_blur(cv2.cvtColor(src, cv2.COLOR_RGB2GRAY).astype(np.float32), max(.8, width / 22))
    b = _fast_blur(cv2.cvtColor(draft, cv2.COLOR_RGB2GRAY).astype(np.float32), max(.8, width / 22))
    ax = cv2.Sobel(a, cv2.CV_32F, 1, 0, scale=.125)
    ay = cv2.Sobel(a, cv2.CV_32F, 0, 1, scale=.125)
    bx = cv2.Sobel(b, cv2.CV_32F, 1, 0, scale=.125)
    by = cv2.Sobel(b, cv2.CV_32F, 0, 1, scale=.125)
    def near(sx, sy, dx, dy):
        # Either side can have the crisper edge. A small shift along the
        # same contour direction is cheaper than crossing a different edge.
        best = np.hypot(sx - dx, sy - dy)
        for yy, xx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            x = np.roll(dx, (yy, xx), axis=(0, 1))
            y = np.roll(dy, (yy, xx), axis=(0, 1))
            np.minimum(best, 1.25 + np.hypot(sx - x, sy - y), out=best)
        return best
    mismatch = np.maximum(near(ax, ay, bx, by), near(bx, by, ax, ay))
    background = _fast_blur(mismatch, max(1., width / 16))
    return mismatch, background


def _blend(src, draft, weights, fine, wide, *, kept_alpha=None, suppress_a=None, pixel_art=False):
    """Mix high-frequency detail in a narrow band and low frequencies broadly.

    Fractional `kept_alpha` is applied exactly once (no double blending and no jump at 0.50).
    True pixel art (`pixel_art=True`) never interpolates across the seam unless fractional
    `kept_alpha` is explicitly requested.
    """
    source_rgb, draft_rgb = src[..., :3], draft[..., :3]
    solid = weights >= .996
    if pixel_art:
        out_rgb = np.where((weights >= .5)[..., None], source_rgb, draft_rgb)
    else:
        x, y, w, h = cv2.boundingRect(((weights > 0) & ~solid).astype(np.uint8))
        if not w:
            out_rgb = np.where(solid[..., None], source_rgb, draft_rgb)
        elif max(fine * 2, wide) <= 5:
            # The small Gaussian kernels have finite support. Nothing is
            # filtered for the flat paste outside the mixed seam.
            pad = math.ceil(4 * (fine + wide)) + 2
            y0, y1 = max(0, y-pad), min(weights.shape[0], y+h+pad)
            x0, x1 = max(0, x-pad), min(weights.shape[1], x+w+pad)
            if (y1-y0) * (x1-x0) < .9 * weights.size:
                win = np.s_[y0:y1, x0:x1]
                out_rgb = np.where(solid[..., None], source_rgb, draft_rgb)
                out_rgb[win] = _blend_band(
                    source_rgb[win], draft_rgb[win], weights[win], fine, wide,
                    None if suppress_a is None else suppress_a[win],
                )
            else:
                out_rgb = _blend_band(source_rgb, draft_rgb, weights, fine, wide, suppress_a)
        else:
            out_rgb = _blend_band(source_rgb, draft_rgb, weights, fine, wide, suppress_a)
    if kept_alpha is not None:
        # Apply fractional neighbour coverage once wherever it wins the seam weight.
        soft_k = (kept_alpha > 0) & (kept_alpha < KEPT_WHOLE) & (kept_alpha > weights)
        if soft_k.any():
            ka = kept_alpha[soft_k, None]
            mix = source_rgb[soft_k].astype(np.float32) * ka + draft_rgb[soft_k].astype(np.float32) * (1 - ka)
            out_rgb[soft_k] = np.clip(np.rint(mix), 0, 255).astype(np.uint8)
    out_rgb[solid] = source_rgb[solid]
    if src.shape[2] == 4:
        out_rgba = src.copy()
        out_rgba[..., :3] = out_rgb
        return out_rgba
    return out_rgb


def _blend_band(src, draft, weights, fine, wide, suppress_a):
    a = src[..., :3].astype(np.float32)
    b = draft[..., :3].astype(np.float32)
    a_blur = a.copy() if (suppress_a is not None and suppress_a.any()) else a
    if suppress_a is not None and suppress_a.any():
        # Prevent erased kept-neighbour colours from bleeding a halo onto filled ground.
        a_blur[suppress_a] = b[suppress_a]
    narrow = weights[..., None]
    a_low = _fast_blur(a_blur, fine)
    b_low = _fast_blur(b, fine)
    a_base = _fast_blur(a_low, wide)
    b_base = _fast_blur(b_low, wide)
    medium = _fast_blur(weights, fine * 2)[..., None]
    broad = _fast_blur(weights, wide)[..., None]
    output = a_blur - a_low
    output -= b
    output += b_low
    output *= narrow
    output += b
    mid = a_low - a_base
    mid -= b_low
    mid += b_base
    mid *= medium
    output += mid
    del mid, a_low, b_low
    a_base -= b_base
    a_base *= broad
    output += a_base
    del a_base, b_base
    # Gaussian tails must not restore any part inside the changed plate.
    supported = broad[..., 0] > 0
    envelope = np.divide(weights, broad[..., 0], out=np.zeros_like(weights), where=supported)
    np.minimum(envelope, 1.0, out=envelope)
    output -= b
    output *= envelope[..., None]
    output += b
    np.rint(output, out=output)
    np.clip(output, 0, 255, out=output)
    return output.astype(np.uint8)


def _connected_change(src, draft, target, width, allow):
    """Find coherent removed change connected to `target` without a fixed reach cap.

    Uses fine-scale smoothed RGB difference so thin shadows, soft grass shadows,
    dark reflections, and tall steam stay connected, while suppressing narrow
    shifted-edge dipoles so background drift does not bridge outward.
    """
    if not target.any():
        return np.zeros(target.shape, dtype=bool)
    orig_h, orig_w = target.shape[:2]
    if max(orig_h, orig_w) > 1536:
        sc = 1024.0 / float(max(orig_h, orig_w))
        sh, sw = max(32, int(round(orig_h * sc))), max(32, int(round(orig_w * sc)))
        sub = _connected_change(
            cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA),
            cv2.resize(draft, (sw, sh), interpolation=cv2.INTER_AREA),
            cv2.resize(target.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0,
            max(4.0, width * sc),
            cv2.resize(allow.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0,
        )
        return (cv2.resize(sub.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0) & allow | (target & allow)
    a = src.astype(np.float32)
    b = draft.astype(np.float32)
    res_fine = cv2.GaussianBlur(a - b, (0, 0), 2.0)
    fine_mag = np.max(np.abs(res_fine), axis=2)
    res_broad = _fast_blur(a - b, max(4.0, width / 5.0))
    broad_mag = np.max(np.abs(res_broad), axis=2)
    value = np.maximum(fine_mag, broad_mag)

    quiet = value[~target]
    floor = float(np.quantile(quiet, 0.35)) if quiet.size else 0.0
    thr = max(8.0, 2.5 * floor + 4.0)

    light_f = cv2.transform(res_fine, np.array([[.2126, .7152, .0722]], np.float32))
    light_b = cv2.transform(res_broad, np.array([[.2126, .7152, .0722]], np.float32))
    dip_r = max(2, round(width / 12))
    dip_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dip_r + 1,) * 2)
    paired = (cv2.dilate(light_f, dip_k) > 0.45 * thr) & (cv2.erode(light_f, dip_k) < -0.45 * thr)
    dipole = paired & (np.abs(light_b) < 0.70 * thr) & ~target

    changed = (value >= thr) & ~dipole & allow
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    changed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
    bridged = cv2.morphologyEx((changed | target).astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0
    bridged &= allow

    h, w = target.shape
    gap_px = max(6, round(min(h, w) * 0.02))
    g_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap_px + 1,) * 2)
    near_target = (cv2.dilate(target.astype(np.uint8), g_k) > 0) & allow

    lbl, n = ndimage.label(bridged)
    if n == 0:
        return target & allow
    hit = np.unique(lbl[near_target])
    hit = hit[hit > 0]
    if not hit.size:
        return target & allow
    connected = np.isin(lbl, hit)

    soft_thr = max(5.0, thr * 0.55)
    soft = (value >= soft_thr) & ~dipole & allow & (_distance_from(connected) < width * 0.75)
    s_lbl, _ = ndimage.label(soft | connected)
    s_hit = np.unique(s_lbl[connected])
    s_hit = s_hit[s_hit > 0]
    grown = np.isin(s_lbl, s_hit)
    return (ndimage.binary_fill_holes(grown) & allow) | (target & allow)


def window(mask, share):
    """Slices of the box of `mask` with `share` of the longer side round it, or None where it is empty."""
    import numpy as np
    import layer_own

    x0, y0, x1, y1 = layer_own.box(np.asarray(mask) > 0)
    if x1 <= x0:
        return None
    pad = round(max(mask.shape) * share) + 2
    return (slice(max(0, y0 - pad), y1 + pad), slice(max(0, x0 - pad), x1 + pad))


def _paired_border(a, matched, mine, edge, seen):
    """Measure the offset of the same visible surface on each side of the comparison."""
    ring = (cv2.dilate(mine.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~mine & seen
    delta = a - matched[..., :a.shape[2]]
    # After registration and tone fitting, a substantial colour difference
    # in this ring is missing or redrawn paint, not a seam colour estimate.
    limit = 12
    likely = ring & (np.abs(delta).max(axis=2) <= limit)

    def average(mask, size):
        n = cv2.boxFilter(mask.astype(np.float32), -1, (size, size))
        rgb = cv2.boxFilter(delta * mask[..., None], -1, (size, size)).reshape(delta.shape)
        return rgb / np.maximum(n, 1e-3)[..., None], n

    nearby, support = average(ring, 5)
    # Check structure after removing the local offset, with no samples from
    # inside the cut. An unsupported stretch of ring leaves no boundary value.
    stable = ring & (support > .15) & (np.abs(delta - nearby).max(axis=2) <= 4)
    step, support = average(likely & stable, 9)
    return step, edge & (support > .15), delta, stable


def _evened_components(image, own, matched, seen, findings):
    if image.ndim == 2:
        guide = matched if matched.ndim == 2 else (
            matched[..., 0] if matched.shape[2] == 1 else cv2.cvtColor(matched[..., :3], cv2.COLOR_RGB2GRAY))
        result = _evened_components(image[..., None], own, guide[..., None], seen, findings)
        return result[..., 0]
    if matched.ndim == 2:
        matched = matched[..., None]

    count, labels, stats, _ = cv2.connectedComponentsWithStats(own.astype(np.uint8), connectivity=4)
    out = image
    for label, (x, y, w, h, _) in enumerate(stats[1:count], 1):
        # The paired estimate needs a four-pixel ring and its filter support.
        win = np.s_[max(0, y-8):y+h+8, max(0, x-8):x+w+8]
        mine = labels[win] == label
        neighbours = ~own[win] if seen is None else seen[win] & ~own[win]
        skipped = [] if findings is not None else None
        painted = _evened_window(image[win], mine, matched[win], neighbours, skipped=skipped)
        if skipped:
            findings.append({"box": [int(x), int(y), int(x+w), int(y+h)], "step": skipped[0]})
        if painted is not None:
            if out is image:
                out = image.copy()
            out[win][..., :painted.shape[2]][mine] = painted[mine]
    return out


def evened(image, own, matched=None, *, seen=None, findings=None):
    """`image` whose painted part `own` (bool) meets what lies beside it without a step in tone: the step along its border, where both sides
    show the same thing, is stretched over the part like a skin. Beside it nothing changes.
    Paired callers can collect visible uncorrected steps in findings.
    """
    if matched is not None:
        return _evened_components(image, own, matched, seen, findings)
    if image.ndim == 2:
        return evened(image[..., None], own)[..., 0]
    edge = own & ndimage.binary_dilation(~own)
    if not edge.any():
        return image
    win = window(own, 0.02)
    painted = _evened_window(image[win], own[win], edge=edge[win])
    if painted is None:
        return image
    out = image.copy()
    out[win] = np.where(own[win][..., None], painted, image[win])
    return out


def _evened_window(image, mine, matched=None, seen=None, *, edge=None, skipped=None):
    from scipy import sparse
    from scipy.sparse.linalg import splu, spsolve

    a = image[..., :3].astype(np.float32)
    h, w = mine.shape
    if matched is None:
        def mean(part):
            n = ndimage.uniform_filter(part.astype(np.float32), 9)
            return ndimage.uniform_filter(a * part[..., None], (9, 9, 0)) / np.maximum(n, 1e-3)[..., None], n > 0.15
        (inner, has), (outer, sees) = mean(mine), mean(~mine)
        step = outer - inner
        alike = edge & has & sees & (np.abs(step).max(axis=2) < STEP)
    else:
        edge = mine & ndimage.binary_dilation(~mine)
        step, alike, delta, stable = _paired_border(a, matched, mine, edge, seen)
        # One eighth of the perimeter must agree, with support extending
        # around the hole rather than stopping at a single side.
        supported = alike.any() and 8 * alike.sum() >= edge.sum() and all(
            2 * np.ptp(known) >= np.ptp(border) for known, border in zip(np.nonzero(alike), np.nonzero(edge)))
        if not supported:
            if skipped is not None:
                plausible = stable & (np.abs(delta).max(axis=2) < STEP)
                if plausible.sum() >= 8:
                    level = round(float(np.abs(np.median(delta[plausible], axis=0)).max()), 1)
                    if level >= 4:
                        skipped.append(level)
            return None
        if not np.any(step[alike]):
            return None
        del delta, stable
    if not alike.any():
        return None
    few = 4 if matched is None else max(4, int(np.ceil(np.sqrt(mine.sum() / 24_000))))
    small = lambda x: np.add.reduceat(np.add.reduceat(x, np.arange(0, h, few), 0), np.arange(0, w, few), 1)  # noqa: E731
    n = small(alike.astype(np.float32))
    near = np.maximum(ndimage.gaussian_filter(n, 3), 1e-6)
    channels = a.shape[2]
    skin = np.dstack([ndimage.gaussian_filter(small(np.where(alike, step[..., c], 0)), 3) / near for c in range(channels)])
    inside = small(mine.astype(np.float32)) > 0
    free = inside & (n == 0)
    skin[~inside | free] = 0
    if free.any():
        y, x = np.nonzero(free)
        at = np.full(free.shape, -1)
        at[free] = np.arange(len(y))
        diag, known, rows, cols = np.full(len(y), 1e-4), np.zeros((len(y), channels)), [], []
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            yy, xx = y + dy, x + dx
            ok = (yy >= 0) & (yy < free.shape[0]) & (xx >= 0) & (xx < free.shape[1])
            ok[ok] &= inside[yy[ok], xx[ok]]
            diag += ok
            k = np.flatnonzero(ok)
            to = at[yy[k], xx[k]]
            rows.append(k[to >= 0])
            cols.append(to[to >= 0])
            known[k[to < 0]] += skin[yy[k[to < 0]], xx[k[to < 0]]]
        rows, cols, every = np.concatenate(rows), np.concatenate(cols), np.arange(len(y))
        grid = sparse.csr_matrix((np.concatenate([diag, -np.ones(len(rows))]), (np.concatenate([every, rows]), np.concatenate([every, cols]))))
        if matched is None:
            skin[free] = np.column_stack([spsolve(grid, known[:, c]) for c in range(channels)])
        else:
            skin[free] = splu(grid.tocsc()).solve(known)
    add = np.dstack([ndimage.zoom(skin[..., c], few, order=1)[:h, :w] for c in range(channels)])
    return np.clip(np.rint(a + add), 0, 255).astype(np.uint8)


def _restore_painted_grain(source, draft, joined, painted, staying):
    """Copy local grain in contiguous patches, inside an already chosen cut."""
    if not painted.any() or not staying.any():
        return
    # Work around the actual paint. A reference patch and its smoothing
    # neighbourhood must lie entirely on the opaque, staying side.
    side = 9
    radius = side // 2
    margin = 3 * side
    x, y, w, h = cv2.boundingRect(painted.astype(np.uint8))
    area = np.s_[max(0, y-margin):y+h+margin, max(0, x-margin):x+w+margin]
    paint = painted[area]
    keep = staying[area].astype(np.uint8)
    size = (side, side)
    window = np.ones(size, np.uint8)
    safe = cv2.erode(keep, window, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    donors = cv2.erode(safe, window, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    donors &= cv2.dilate(paint.astype(np.uint8), np.ones((2*margin+1, 2*margin+1), np.uint8)).astype(bool)
    if not donors.any():
        return

    original = source[area][..., :3].astype(np.float32)
    guide = draft[area][..., :3].astype(np.float32)
    model_low = cv2.GaussianBlur(guide, size, 1.4)
    source_low = cv2.GaussianBlur(original, size, 1.4)
    # A donor and a recipient must show one material in the matched draft.
    # Two 8-bit levels allow quantization without crossing a colour boundary.
    tolerance = 2
    variation = cv2.dilate(model_low, window) - cv2.erode(model_low, window)
    source_detail = original - source_low
    offsets = source_low - model_low
    spread = (cv2.dilate(offsets, window) - cv2.erode(offsets, window)).max(axis=2)
    noise = np.sqrt(np.maximum(0, cv2.boxFilter(np.mean(source_detail ** 2, axis=2), -1, size)))
    # A quiet draft cannot vouch for a source patch with a coherent crease,
    # shadow or outline. Its low-colour variation must be within its grain.
    yy, xx = np.nonzero(donors & (variation.max(axis=2) <= tolerance) & (spread <= tolerance + noise))
    if not len(yy):
        return
    palette = cKDTree(model_low[yy, xx])
    nearby = {}
    draft_detail = guide - model_low
    output = joined[area][..., :3]
    top = y - (area[0].start or 0)
    left = x - (area[1].start or 0)
    for j in range(top, top+h, side):
        for i in range(left, left+w, side):
            cell = np.s_[j:j+side, i:i+side]
            support = paint[cell]
            if not support.any():
                continue
            low = model_low[cell][support]
            if np.ptp(low, axis=0).max() > tolerance:
                continue
            middle = np.median(low, axis=0)
            key = tuple(np.rint(middle).astype(np.int16))
            if key not in nearby:
                indices = np.asarray(palette.query_ball_point(key, tolerance + .5, p=np.inf), dtype=np.intp)
                nearby[key] = (indices, cKDTree(np.column_stack((yy[indices], xx[indices])))) if len(indices) else None
            if nearby[key] is None:
                continue
            indices, locations = nearby[key]
            _, positions = locations.query((j+radius, i+radius), k=min(side, len(indices)))
            choices = indices[np.atleast_1d(positions)]
            matching = np.abs(model_low[yy[choices], xx[choices]] - middle).max(axis=1) <= tolerance
            for nearest in choices[matching]:
                sy, sx = yy[nearest] - radius, xx[nearest] - radius
                ph, pw = support.shape
                patch = source_detail[sy:sy+ph, sx:sx+pw].copy()
                amplitude = np.abs(patch).max(axis=2)
                # A sharp outlier in a soft patch is more likely to be a
                # drawn mark than grain. Leave the whole donor piece out.
                limit = tolerance + 3 * np.median(amplitude)
                if amplitude.max() > limit:
                    continue
                patch -= patch[support].mean(axis=0)
                variance = float(np.mean(patch[support] ** 2))
                deficit = variance - float(np.mean(draft_detail[cell][support] ** 2))
                if deficit > 0:
                    value = output[cell][support] + patch[support] * math.sqrt(deficit / variance)
                    output[cell][support] = np.clip(np.rint(value), 0, 255)
                break


def _staying_outline(source, draft, kept, named, exposed):
    """Extend a rough keeper to source edges without claiming any named removal."""
    import layer_matte

    restored = np.zeros_like(kept)
    fringes = []
    labels, count = ndimage.label(kept)
    pad = max(4, round(layer_matte.OUTLINE_NEAR * np.hypot(*kept.shape)))
    named_edge = ndimage.binary_dilation(named, iterations=2)
    for label, bounds in enumerate(ndimage.find_objects(labels, count), 1):
        (top, bottom), (left, right) = [(sl.start, sl.stop) for sl in bounds]
        win = np.s_[max(0, top-2*pad):bottom+2*pad, max(0, left-2*pad):right+2*pad]
        part = labels[win] == label
        if min(bottom-top, right-left) <= 2 * pad or not exposed[win].any():
            continue
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*pad+1, 2*pad+1))
        closed = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        enclosed = ndimage.binary_fill_holes(part)
        closed &= enclosed
        fringe = cv2.dilate(closed.astype(np.uint8), kernel).astype(bool) & ~closed
        trimap = np.where(closed, 255, np.where(fringe, 128, 0)).astype(np.uint8)
        # Closing the guide removes bites and holes. Let the source colour
        # decide whether that newly enclosed space is part of the keeper.
        if (closed & ~part).any():
            trimap[closed & ~part] = 128
        cut = layer_matte.outline_cut(source[win], trimap, closed)
        y, x = np.nonzero(cut & ~kept[win] & ~named_edge[win] & exposed[win])
        if not len(y):
            continue
        # A cut can follow the outline of a different piece of paint in
        # the trimap. Require colour support from the already marked side.
        nearest = ndimage.distance_transform_edt(~part, return_distances=False, return_indices=True)
        yy, xx = nearest[:, y, x]
        rgb, guide = source[win], draft[win]
        front = rgb[yy, xx].astype(np.int16)
        agrees = np.abs(rgb[y, x] - front).max(axis=-1) <= 24
        # An open gap needs evidence of an actual rim on its outer side.
        # A draft that kept the marked ink but removed darkness next to it
        # supplies no reason to paste that darkness back.
        outside = ~ndimage.binary_dilation(cut | part)
        if outside.any():
            exterior = ndimage.distance_transform_edt(~outside, return_distances=False, return_indices=True)
            by, bx = exterior[:, y, x]
            ground = rgb[by, bx].astype(np.int16)
            rim = (np.abs(front - ground).max(axis=-1) > 24) & (np.hypot(by-y, bx-x) <= pad)
        else:
            rim = np.zeros_like(agrees)
        missing_ink = np.abs(guide[yy, xx] - front).max(axis=-1) > 24
        unchanged = np.abs(guide[y, x].astype(np.int16) - rgb[y, x]).max(axis=-1) <= 1
        agrees &= (enclosed[y, x] | rim) & (unchanged | missing_ink)
        repair = np.zeros_like(part)
        repair[y[agrees], x[agrees]] = True
        restored[win] |= repair
        fringe_anchor = np.zeros_like(part)
        fringe_anchor[y[agrees & missing_ink], x[agrees & missing_ink]] = True
        if not fringe_anchor.any():
            continue
        ink = part | repair
        fringe = _outline_fringe(
            rgb, draft[win], ink, ~ndimage.binary_dilation(cut | ink),
            exposed[win] & ~kept[win] & ~named_edge[win] & ndimage.binary_dilation(fringe_anchor),
        )
        if fringe is not None:
            fy, fx, front, share, same = fringe
            restored[win][fy[same], fx[same]] = True
            if not same.all():
                fringes.append((fy[~same] + win[0].start, fx[~same] + win[1].start, front[~same], share[~same]))
    return restored, fringes


def _outline_fringe(source, draft, ink, background, exposed):
    """Read the one-pixel coverage between established ink and its source ground."""
    edge = ndimage.binary_dilation(ink) & ~ink & exposed
    y, x = np.nonzero(edge)
    if not len(y) or not background.any():
        return None

    def sample(mask):
        yy, xx = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        return source[yy[y, x], xx[y, x]].astype(np.float32)

    front, ground = sample(ink), sample(background)
    axis = front - ground
    contrast = np.sum(axis * axis, axis=1)
    observed = source[y, x].astype(np.float32)
    share = np.sum((observed - ground) * axis, axis=1) / np.maximum(contrast, 1)
    fits = np.abs(observed - ground - share[:, None] * axis).max(axis=1) <= 8
    valid = (contrast >= 24**2) & fits & (share > .04) & (share < .98)
    same = np.abs(draft[y, x] - ground).max(axis=1) <= 8
    return y[valid], x[valid], front[valid], share[valid], same[valid]


def _touching_shade(source, draft, take_draft, named, kept):
    """Flag smooth darkening of a staying thing that the draft also lifted."""
    if not kept.any():
        return []
    active = take_draft & ~named & ~kept
    grey = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) for im in (source, draft)]
    dark = grey[1] - grey[0]
    reference = ~take_draft & ~named & ~kept
    drift = np.median(dark[reference]) if reference.any() else 0
    tone = cv2.GaussianBlur(dark, (5, 5), 0)
    quiet = np.abs(dark - tone) <= 5
    contact = ndimage.binary_dilation(kept, iterations=2) & ~kept & ~named
    shade = (active | contact) & (dark - drift >= 8)
    labels, count = ndimage.label(shade)
    attached = np.zeros(count+1, bool)
    attached[labels[contact]] = True
    attached[0] = False
    linked = attached[labels]
    shared = linked & np.isin(labels, labels[ndimage.binary_dilation(named) & linked])
    if shared.any():
        linked &= ~shared | (_distance_from(kept) < _distance_from(named))
    shade = ndimage.binary_opening(linked & active & quiet & (tone - drift >= 8), iterations=2)
    findings = []
    for part in _boxes(shade):
        if part["pixels"] < seam_cut.minimum_unasked_area(shade.size):
            break
        x0, y0, x1, y1 = part["box"]
        win = np.s_[max(0, y0-3):y1+3, max(0, x0-3):x1+3]
        patch = shade[win]
        outside = ndimage.binary_dilation(patch, iterations=3) & ~linked[win] & ~named[win] & ~kept[win]
        # A bright draft over flat source paint is not evidence of shade.
        if outside.any() and np.median(grey[0][win][outside]) >= np.median(grey[0][win][patch]) + 8:
            findings.append(part)
    return findings


def _seam_border(src, rgb, core, delta, protected, omitted, coarse, texture, width, *,
                 kept_domain=None, tight=False, pixel_art=False, seam="auto", follow_connected=False, shared_removal=False, required=None, extend_rim=True):
    """Find the seam border using the ONE shared `seam_cut.find_seam` function."""
    omit_margin = max(4.0, width * 0.12) if tight else (width / 5)
    seen_dom = ~core
    if omitted.any() and not shared_removal:
        # Exclude distant omitted objects (e.g. an erased neighbour), while allowing a smooth
        # edgeless glow/halo touching `core` to reach calm ground within `max_band_px`.
        block_omit = omitted & (delta > omit_margin)
        if extend_rim and tight and not pixel_art and block_omit.any():
            smooth_halo = omitted & (texture < 8.0)
            if smooth_halo.any():
                halo_conn = ndimage.binary_propagation(core, mask=core | smooth_halo, structure=np.ones((3, 3), bool)) & ~core
                block_omit &= ~halo_conn
        seen_dom = seen_dom & ~block_omit
    seam_mode, _ = seam_cut.parse_seam_option(seam, core.shape)
    res = seam_cut.find_seam(
        src,
        rgb,
        core,
        seen_dom,
        protect=protected if protected.any() else None,
        mode="under" if shared_removal else ("remove" if follow_connected else "whole"),
        pixel_art=bool(pixel_art),
        seam=seam, joined=True, required=required, extend_rim=extend_rim,
        max_band_px=max(12.0, min(width * 0.6, max(32.0, 0.025 * max(core.shape)))) if (tight and seam_mode == "auto") else None,
    )
    take_draft = res["take_draft"]
    seam_band = res["band"]
    outer = ~take_draft & (~seam_band | core)
    if seam_mode == "off":
        feather = 1.0 if not pixel_art else 0.0
    else:
        feather = 0.0 if pixel_art else 2.0
    signed = _distance_from(take_draft) - _distance_from(~take_draft)
    eval_r = max(1.5, feather)
    seam_px = (np.abs(signed) <= eval_r) & ~core
    if kept_domain is not None and kept_domain.any():
        kz = ndimage.binary_dilation(kept_domain, iterations=max(2, round(eval_r)))
        eval_seam = seam_px & ~kz
        if not eval_seam.any():
            eval_seam = seam_px
    else:
        eval_seam = seam_px
    seam_edge = float(np.quantile(texture[eval_seam], .9)) if eval_seam.any() else 0.
    seam_tone = float(np.quantile(coarse[eval_seam], .9)) if eval_seam.any() else 0.
    seam_max = float(np.quantile(texture[eval_seam], .99)) if eval_seam.any() else 0.
    around = (delta > width * .15) & (delta < width * 1.1) & ~protected
    ambient = float(np.quantile(texture[around], .6)) if around.any() else 0.
    edge_limit = min(18., max(8., 2.5 * ambient))
    tail_limit = min(34., max(21., 4 * ambient))
    cost_ratio = max(seam_edge / edge_limit, seam_max / tail_limit)
    # The colour fit rounds, so one level beside the hole is no difference.
    agrees_outside = shared_removal and (_difference(src, res["draft_matched"])[~core] <= 1).all()
    fits = bool(agrees_outside or not core.any() or (outer.any() and seam_px.any() and cost_ratio < 1))
    return res, outer, signed, max(1.0, feather), fits, seam_edge, seam_tone


def _line_phase(source, draft, signed, feather, *, ignore=None, allow_shift=True):
    """Check that strong linework crosses the seam at the same positions (full resolution)."""
    def edges(rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return cv2.Canny(gray, 32, 72, L2gradient=True) > 0

    old, new = edges(source), edges(draft)
    ribbon = np.abs(signed) <= max(2, feather)
    if ignore is not None and ignore.any():
        ribbon = ribbon & ~ignore
    length = max(14, round(feather * 4))
    def lines(edge, *, allow_approach: bool = False):
        support = np.zeros(edge.shape, np.uint8)
        nearby = edge & (np.abs(signed) <= 3 * length)
        detected = cv2.HoughLinesP(nearby.astype(np.uint8), 1, np.pi / 180, threshold=length,
                                   minLineLength=length, maxLineGap=2)
        if detected is not None:
            for x0, y0, x1, y1 in detected.reshape(-1, 4):
                s0, s1 = float(signed[y0, x0]), float(signed[y1, x1])
                if (min(s0, s1) <= -2.0 and max(s0, s1) >= 2.0) or (
                    allow_approach
                    and min(s0, s1) <= 3.0
                    and max(s0, s1) >= 0.5 * length
                ):
                    cv2.line(support, (x0, y0), (x1, y1), 1, 3)
        return support > 0
    sup_a = lines(old, allow_approach=False)
    sup_b = lines(new, allow_approach=False)
    sup_ab = sup_a | sup_b
    a_lines = sup_ab & old
    b_lines = sup_ab & new
    sy, sx = np.nonzero(a_lines & ribbon)
    dy, dx = np.nonzero(b_lines & ribbon)
    approach_mode = False
    if min(sy.size, dy.size) < 8 or sy.size < .35 * np.count_nonzero(old & ribbon):
        # Fallback for lines occluded by the target in `source` that stop at the seam (`signed <= 3`)
        # while continuing across the seam in `draft` (`s0 * s1 <= 0`), e.g. thin 1-px wires at 4K.
        outer_ribbon = (signed >= 3.0) & (signed <= 3.0 + max(4.0, feather))
        if ignore is not None and ignore.any():
            outer_ribbon = outer_ribbon & ~ignore
        sup_app = lines(old, allow_approach=True)
        a_app = (sup_app | sup_b) & old
        b_app = (sup_app | sup_b) & new
        sy_a, sx_a = np.nonzero(a_app & outer_ribbon)
        dy_a, dx_a = np.nonzero(b_app & outer_ribbon)
        if min(sy_a.size, dy_a.size) >= 8 and sy_a.size >= .35 * np.count_nonzero(old & outer_ribbon):
            a_lines, b_lines, sy, sx, dy, dx = a_app, b_app, sy_a, sx_a, dy_a, dx_a
            approach_mode = True
        else:
            return None, "not measured", True
    height, width = signed.shape
    ds, dd = _distance_from(a_lines), _distance_from(b_lines)

    if approach_mode:
        # Match only lines that have a counterpart within 24 px so an unrelated far-away edge
        # on another side of the cut never distorts the crossing offset.
        da0 = dd[sy, sx]
        db0 = ds[dy, dx]
        keep_a = da0 <= 24.0
        keep_b = db0 <= 24.0
        if int(keep_a.sum()) < 8 or int(keep_b.sum()) < 8:
            return None, "not measured", True
        sy, sx = sy[keep_a], sx[keep_a]
        dy, dx = dy[keep_b], dx[keep_b]

    def error(x, y):
        a = dd[np.clip(sy+y, 0, height-1), np.clip(sx+x, 0, width-1)]
        b = ds[np.clip(dy-y, 0, height-1), np.clip(dx-x, 0, width-1)]
        return max(float(np.quantile(a, .8)), float(np.quantile(b, .8)))

    first = error(0, 0)
    if first <= 1.6:
        return None, first, True
    if allow_shift:
        x, y = min(((x, y) for x in range(-3, 4) for y in range(-3, 4)),
                   key=lambda xy: (error(*xy), abs(xy[0]) + abs(xy[1])))
        best = error(x,y)
        if best < .75 * first and best <= 1.6:
            return np.array([[1.,0.,x],[0.,1.,y]], np.float32), best, True
    # Diffuse textures can have more edges on one side, but they are not
    # the repeated straight ridges for which a phase miss is visible.
    unbalanced = max(sy.size, dy.size) > 2 * min(sy.size, dy.size)
    return None, first, not unbalanced and first <= LINE_MEETS_PX



def measure_border_line_step(
    source_rgb,
    draft_rgb,
    edit_mask,
    *,
    ignore=None,
    limit_px: float = BORDER_LINE_STEP_PX,
):
    """Measure residual step (in pixels) of border-crossing lines right outside `edit_mask`.

    Works in Lab gradient space so both high-contrast lines and coloured flat-vector stripes or
    faint grey mortar lines are caught. Matches only counterparts with consistent orientation
    within 16 px. Returns `(step_px_or_not_measured, fits_bool)`.
    """
    src = np.asarray(source_rgb, dtype=np.uint8)[..., :3]
    dft = np.asarray(draft_rgb, dtype=np.uint8)[..., :3]
    h, w = src.shape[:2]
    if dft.shape[:2] != (h, w):
        dft = cv2.resize(dft, (w, h), interpolation=cv2.INTER_LANCZOS4)
    em = _mask(edit_mask, (h, w))
    if not em.any() or em.all():
        return "not measured", True
    ign = _mask(ignore, (h, w)) if ignore is not None else np.zeros((h, w), dtype=bool)
    dist_out = _distance_from(em)
    ribbon = (dist_out > 0.5) & (dist_out <= 10.0) & ~ign
    if int(ribbon.sum()) < 64:
        return "not measured", True

    # Crop to padded bbox of the border ribbon for speed even on 4K images
    ry, rx = np.nonzero(ribbon)
    pad = 24
    y0, y1 = max(0, int(ry.min()) - pad), min(h, int(ry.max()) + pad + 1)
    x0, x1 = max(0, int(rx.min()) - pad), min(w, int(rx.max()) + pad + 1)
    s_roi = src[y0:y1, x0:x1]
    d_roi = dft[y0:y1, x0:x1]
    rib = ribbon[y0:y1, x0:x1]

    def _lab_grad(rgb):
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab = cv2.GaussianBlur(lab, (0, 0), 0.8)
        gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3, scale=0.25)
        gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3, scale=0.25)
        mag = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))
        ch = np.argmax(gx * gx + gy * gy, axis=-1)
        yy_i, xx_i = np.indices(mag.shape)
        ux = gx[yy_i, xx_i, ch]
        uy = gy[yy_i, xx_i, ch]
        un = np.maximum(np.hypot(ux, uy), 1e-6)
        g6 = np.concatenate([gx, gy], axis=-1) / np.maximum(mag[..., None], 1e-6)
        return mag, ux / un, uy / un, g6, gx, gy

    es, sux, suy, sg6, sgx, sgy = _lab_grad(s_roi)
    ed, dux, duy, dg6, _, _ = _lab_grad(d_roi)

    # Non-maximum suppression along gradient normal to get crisp 1-px line centerlines
    def _nms_ridges(mag, ux, uy, thr_map):
        hh, ww = mag.shape
        yy, xx = np.mgrid[:hh, :ww].astype(np.float32)
        m_pos = cv2.remap(mag, np.clip(xx + ux, 0, ww - 1), np.clip(yy + uy, 0, hh - 1), cv2.INTER_LINEAR)
        m_neg = cv2.remap(mag, np.clip(xx - ux, 0, ww - 1), np.clip(yy - uy, 0, hh - 1), cv2.INTER_LINEAR)
        return (mag >= thr_map) & (mag >= m_pos - 1e-4) & (mag >= m_neg - 1e-4)

    dist_in = _distance_from(~em)[y0:y1, x0:x1]
    dist_out_roi = dist_out[y0:y1, x0:x1]
    ign_roi = ign[y0:y1, x0:x1]

    s_vals = es[rib]
    d_vals = ed[rib]
    s_thr = max(8.0, float(np.quantile(s_vals, 0.88)))
    d_thr = max(8.0, float(np.quantile(d_vals, 0.88)))
    s_ridge_all = _nms_ridges(es, sux, suy, s_thr)
    d_ridge_all = _nms_ridges(ed, dux, duy, d_thr)

    def _keep_crossing(ridge, cond_a, cond_b):
        lbl, cnt = ndimage.label(ridge, structure=np.ones((3, 3), np.uint8))
        if cnt == 0:
            return np.zeros_like(ridge)
        sz = np.bincount(lbl.ravel(), minlength=cnt + 1)
        sz[0] = 0
        has_a = np.unique(lbl[ridge & cond_a])
        has_b = np.unique(lbl[ridge & cond_b])
        good = np.intersect1d(has_a[has_a > 0], has_b[has_b > 0])
        good = good[sz[good] >= 10]
        return np.isin(lbl, good) if good.size else np.zeros_like(ridge)

    s_lines = _keep_crossing(
        s_ridge_all,
        (dist_out_roi >= 5.0) & (dist_out_roi <= 20.0) & ~ign_roi,
        (dist_out_roi > 0.0) & (dist_out_roi <= 4.5) & ~ign_roi,
    )
    d_lines = _keep_crossing(
        d_ridge_all,
        (dist_in >= 2.0) & ~ign_roi,
        (dist_out_roi > 0.0) & (dist_out_roi <= 6.0) & ~ign_roi,
    )
    rh, rw = s_lines.shape
    ts = np.linspace(-8.0, 8.0, 33, dtype=np.float32)[None, :]  # (1, 33)

    # 1. Primary outer-ribbon comparison at the exact same (y, x): guarantees 0.0 px when draft == source
    #    (immune to curved textures and pixel-art corners), while catching any global or local border offset.
    rib_step = None
    s_rib = s_lines & rib
    ys, xs = np.nonzero(s_rib)
    if ys.size >= 12 and int(d_lines.sum()) >= 12:
        ux_v = sux[ys, xs].astype(np.float32)
        uy_v = suy[ys, xs].astype(np.float32)
        ny = np.rint(ys[:, None].astype(np.float32) + ts * uy_v[:, None]).astype(np.int32)
        nx = np.rint(xs[:, None].astype(np.float32) + ts * ux_v[:, None]).astype(np.int32)
        in_b = (ny >= 0) & (ny < rh) & (nx >= 0) & (nx < rw)
        ny_c = np.clip(ny, 0, rh - 1)
        nx_c = np.clip(nx, 0, rw - 1)
        hit = in_b & d_lines[ny_c, nx_c]
        if hit.any():
            # Signed 6D Lab gradient cosine requires matching orientation AND polarity
            # (prevents opposite edges of a 3-4 px stripe or mortar bar from false-matching).
            cos_sim = np.sum(sg6[ys, xs][:, None, :] * dg6[ny_c, nx_c], axis=-1)
            hit &= (cos_sim >= 0.80)
        has_hit = hit.any(axis=1)
        if int(has_hit.sum()) >= 12:
            abs_t = np.where(hit[has_hit], np.abs(ts), 99.0)
            best_t = np.min(abs_t, axis=1)
            # 75th percentile catches growing steps across a border (e.g. 1 px at top -> 5 px at bottom)
            rib_step = float(np.quantile(best_t, 0.75))

    # 2. Secondary across-cut check strictly on ultra-straight lines (structure tensor coherence >= 0.94):
    #    catches a local discontinuity jumping right AT the border even when draft == source outside.
    across_step = None
    jxx = cv2.GaussianBlur(np.sum(sgx * sgx, axis=-1), (0, 0), 3.0)
    jyy = cv2.GaussianBlur(np.sum(sgy * sgy, axis=-1), (0, 0), 3.0)
    jxy = cv2.GaussianBlur(np.sum(sgx * sgy, axis=-1), (0, 0), 3.0)
    trace = jxx + jyy
    diff_j = jxx - jyy
    rad = np.sqrt(diff_j * diff_j + 4.0 * jxy * jxy)
    coh = rad / np.maximum(trace, 1e-6)
    s_straight = s_lines & (dist_out_roi >= 1.2) & (dist_out_roi <= 3.0) & (coh >= 0.94) & ~ign_roi
    d_in_lines = _keep_crossing(
        d_ridge_all,
        (dist_in >= 4.0) & (dist_in <= 20.0) & ~ign_roi,
        (dist_in > 0.0) & (dist_in <= 4.5) & ~ign_roi,
    )
    sy2, sx2 = np.nonzero(s_straight)
    if sy2.size >= 12 and int(d_in_lines.sum()) >= 12:
        # Smoothed normal angle from structure tensor (major eigenvector)
        theta = 0.5 * np.arctan2(2.0 * jxy[sy2, sx2], diff_j[sy2, sx2])
        nx_v = np.cos(theta).astype(np.float32)
        ny_v = np.sin(theta).astype(np.float32)
        tx_p, ty_p = -ny_v, nx_v
        step_l = dist_out_roi[sy2, sx2].astype(np.float32) + 2.0
        px_p = np.clip(np.rint(sx2 + step_l * tx_p).astype(np.int32), 0, rw - 1)
        py_p = np.clip(np.rint(sy2 + step_l * ty_p).astype(np.int32), 0, rh - 1)
        px_m = np.clip(np.rint(sx2 - step_l * tx_p).astype(np.int32), 0, rw - 1)
        py_m = np.clip(np.rint(sy2 - step_l * ty_p).astype(np.int32), 0, rh - 1)
        din_p = dist_in[py_p, px_p]
        din_m = dist_in[py_m, px_m]
        use_p = din_p >= din_m
        cross_ok = np.where(use_p, din_p, din_m) >= 1.5
        if int(cross_ok.sum()) >= 12:
            sy2, sx2 = sy2[cross_ok], sx2[cross_ok]
            nx_v, ny_v = nx_v[cross_ok], ny_v[cross_ok]
            tx_v = np.where(use_p[cross_ok], tx_p[cross_ok], -tx_p[cross_ok])
            ty_v = np.where(use_p[cross_ok], ty_p[cross_ok], -ty_p[cross_ok])
            sl2 = step_l[cross_ok]
            cx_in = sx2.astype(np.float32) + sl2 * tx_v
            cy_in = sy2.astype(np.float32) + sl2 * ty_v
            ny2 = np.rint(cy_in[:, None] + ts * ny_v[:, None]).astype(np.int32)
            nx2 = np.rint(cx_in[:, None] + ts * nx_v[:, None]).astype(np.int32)
            in_b2 = (ny2 >= 0) & (ny2 < rh) & (nx2 >= 0) & (nx2 < rw)
            ny2_c = np.clip(ny2, 0, rh - 1)
            nx2_c = np.clip(nx2, 0, rw - 1)
            hit2 = in_b2 & d_in_lines[ny2_c, nx2_c] & (dist_in[ny2_c, nx2_c] >= 1.0)
            if hit2.any():
                cos2 = np.sum(sg6[sy2, sx2][:, None, :] * dg6[ny2_c, nx2_c], axis=-1)
                hit2 &= (cos2 >= 0.85)
            has_hit2 = hit2.any(axis=1)
            if int(has_hit2.sum()) >= 12:
                best_t2 = np.min(np.where(hit2[has_hit2], np.abs(ts), 99.0), axis=1)
                across_step = float(np.median(best_t2))

    if rib_step is None and across_step is None:
        return "not measured", True
    if rib_step is None:
        step_px = across_step
    elif across_step is None:
        step_px = rib_step
    else:
        step_px = max(rib_step, across_step)
    return round(float(step_px), 2), bool(step_px <= float(limit_px))


def _soft_stay_edge(src_rgb, joined_rgb, plate_rgb, kept_mask, weights, final_weights, *, painted_hole=False):
    """Lay a binary staying neighbour's soft edge onto the new paint using shared `layer_matte` + `layer_cleanup`.

    For painted holes, restrict blending to a 3-px band and return the pixels where it applies.
    """
    import layer_cleanup
    import layer_matte

    h, w = src_rgb.shape[:2]
    hole = weights < 0.996
    if not hole.any() or not kept_mask.any():
        return joined_rgb, final_weights, None
    # A full-canvas complement mask (such as `neighbours=~changes` in layer rounds) locks the
    # unchanged surroundings rather than naming a foreground staying thing in front of the hole.
    outside_hole = ~hole
    if outside_hole.any() and float((kept_mask & outside_hole).sum()) / float(outside_hole.sum()) > 0.80:
        return joined_rgb, final_weights, None
    band = max(layer_matte.OUTLINE_BAND, round(layer_matte.OUTLINE_BAND * max(h, w) / layer_matte.REF_SIDE))
    # Narrow approved transition band (3 px on either side of the actual hole-to-stay seam)
    approved_band = ndimage.binary_dilation(hole, iterations=3 if painted_hole else band + 3)
    touching_rim = kept_mask & approved_band
    if not touching_rim.any():
        return joined_rgb, final_weights, None

    # Only refine staying connected components that actually border the edited hole
    lbl, _ = ndimage.label(kept_mask)
    hit = np.unique(lbl[touching_rim])
    hit = hit[hit > 0]
    if not hit.size:
        return joined_rgb, final_weights, None
    active_kept = np.isin(lbl, hit)

    ys, xs = np.nonzero(active_kept)
    pad = max(16, band + 8)
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    src_sub = src_rgb[y0:y1, x0:x1]
    k_sub = active_kept[y0:y1, x0:x1]
    nh_sub = approved_band[y0:y1, x0:x1]

    guide = layer_matte.outline_trimap(k_sub.astype(np.float32))
    cut = layer_matte.outline_cut(src_sub, guide, k_sub.astype(np.float32))
    tri = layer_matte.make_trimap(cut, band)
    alpha_sub = layer_matte.cpu_alpha(src_sub, tri, k_sub.astype(np.float32))
    fg_rgba, _ = layer_cleanup.recover_foreground(src_sub, alpha_sub)
    fg_rgb = fg_rgba[..., :3].astype(np.float32)

    edge = nh_sub & (((alpha_sub > 0.0) & (alpha_sub < KEPT_WHOLE)) | (k_sub & (alpha_sub < KEPT_WHOLE)))
    if not edge.any():
        return joined_rgb, final_weights, None

    out_rgb = joined_rgb.copy()
    out_w = final_weights.copy()
    sub_out = out_rgb[y0:y1, x0:x1]
    sub_plate = plate_rgb[y0:y1, x0:x1].astype(np.float32)
    a = alpha_sub[edge, None]
    blended = a * fg_rgb[edge] + (1.0 - a) * sub_plate[edge]
    sub_out[edge] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    out_w[y0:y1, x0:x1][edge] = alpha_sub[edge]
    actual_band = None
    if painted_hole:
        actual_band = np.zeros((h, w), dtype=bool)
        actual_band[y0:y1, x0:x1] = edge
    return out_rgb, out_w, actual_band


def _place_name(box, width, height):
    """Plain-English 3x3 location label for `[x0, y0, x1, y1]`."""
    cx = 0.5 * (box[0] + box[2]) / max(1, width)
    cy = 0.5 * (box[1] + box[3]) / max(1, height)
    if (box[2] - box[0]) >= 0.75 * width and (box[3] - box[1]) >= 0.75 * height:
        return "most of the picture"
    vert = "top" if cy < 1.0 / 3.0 else ("bottom" if cy > 2.0 / 3.0 else "middle")
    horiz = "left" if cx < 1.0 / 3.0 else ("right" if cx > 2.0 / 3.0 else "center")
    if vert == "middle" and horiz == "center":
        return "center"
    if vert == "middle":
        return f"middle-{horiz}"
    if horiz == "center":
        return f"{vert}-center"
    return f"{vert}-{horiz}"


def _register_join(src, draft, cover, reference, kept, pixel_art):
    """Find the whole and ring maps using a temporary median-matched draft."""
    key = content_key(src, draft, cover, reference, kept, bool(pixel_art))
    cached = _REGISTER_MEMORY.get(key)
    if not is_missing(cached):
        return cached
    h, w = cover.shape
    probe = draft.copy()
    probe[..., :3] = seam_cut.median_tone(src, draft[..., :3], cover, reference, pixel_art=pixel_art)
    whole_facts = {
        "used_global": False,
        "draft_scale_x": 1.0,
        "draft_scale_y": 1.0,
        "shift_xy_px": [0.0, 0.0],
        "whole_draft_inliers": 0,
        "whole_draft_residual_px": "not measured",
    }
    whole_map = bend_map = None
    if min(h, w) >= 48:
        probe, whole_facts, whole_map = align_thing(
            src,
            probe,
            exclude=cover if cover.any() else None,
            ground=False,
            local=False,
            whole_draft=True,
            max_scale_delta=0.06,
            max_shift_frac=0.06,
            pixel_art=pixel_art,
            return_map=True,
        )

    # Softly bend the draft onto the source in the agreeing ring around the marked place
    # BEFORE change detection and joining, so shifted frames/tiles/mouldings align back to
    # source (never triggering false connected growth) and lines meet cleanly at every border.
    bend_facts = {
        "used_global": False, "used_local": False, "ring_nothing_in_common": False,
        "local_warp_p90_px": 0.0, "local_warp_max_px": 0.0,
        "edge_offset_before_px": "not measured", "edge_offset_after_px": "not measured",
        "line_corr_before": 0.0, "line_corr_after": 0.0,
        "jacobian_min": 1.0,
    }
    if cover.any() and min(h, w) >= 48:
        edit_distance = _distance_from(cover)
        rgb = probe[..., :3]
        ring_w = max(64.0, min(280.0, min(h, w) * 0.28))
        ring_mask = (edit_distance > 2.0) & (edit_distance <= ring_w)
        if kept.any():
            kept_diff = _difference(src, rgb)
            ring_mask &= ~(kept & (kept_diff > 24.0))
        if int(ring_mask.sum()) >= 128:
            _, bend_facts, proposed = align_thing(
                src, probe,
                mask=ring_mask,
                exclude=cover,
                ground=False,
                max_scale_delta=0.05,
                max_shift_frac=0.05,
                local=True,
                max_local_px=max(12.0, min(28.0, min(h, w) * 0.025)),
                pixel_art=pixel_art,
                return_map=True,
            )
            met, fits = measure_border_line_step(src, rgb, cover, ignore=kept if kept.any() else None)
            if fits and met != "not measured":
                # A draft that meets at the border already stays as it was drawn. What the bend saw at the border is kept:
                # it speaks for lines too far off to be compared.
                bend_facts |= {"used_global": False, "used_local": False, "local_warp_p90_px": 0.0, "local_warp_max_px": 0.0, "jacobian_min": 1.0,
                               "edge_offset_after_px": bend_facts.get("edge_offset_before_px")}
            elif bend_facts["used_global"] or bend_facts["used_local"]:
                bend_map = proposed

    result = (_compose_maps(whole_map, bend_map), whole_facts, bend_facts)
    _REGISTER_MEMORY.put(key, result)
    return result


def _fit_join_tone(src, draft, cover, reference, go_box, distance, allow_inventions, pixel_art, calm=False):
    """Fit registered paint with the edit and its new attached paint excluded."""
    key = content_key(src, draft, cover, reference, go_box, distance, bool(allow_inventions), bool(pixel_art), bool(calm))
    cached = _TONE_MEMORY.get(key)
    if not is_missing(cached):
        return cached
    raw = draft[..., :3]
    edit_scale = np.sqrt(cover.sum())
    strong_difference = _difference(src, raw) > 18
    reference = reference & ~(go_box & strong_difference) & (draft[..., 3] > 0)
    reference &= distance >= max(4., .1 * edit_scale)
    if allow_inventions and cover.any() and not pixel_art:
        # Hold back local attached changes in the first fit. A canvas-wide
        # shift can connect them to the border, so also examine the residual
        # after fitting colours well away from the marked edit.
        labels, count = ndimage.label(strong_difference | cover)
        attached = np.zeros(count + 1, dtype=bool)
        attached[labels[cover]] = True
        for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
            attached[edge] = False
        reference &= ~attached[labels]
        del labels
        far = reference & (distance >= edit_scale)
        provisional, _ = seam_cut.match_tone(src, raw, cover, far)
        reference &= ~ndimage.binary_propagation(
            cover, mask=(_difference(src, provisional) > 18) | cover,
        )
        del provisional
    rgb, tone = seam_cut.match_tone(src, raw, cover, reference, pixel_art=pixel_art)
    if calm and tone["applied"]:
        # The shift follows the colour of each pixel, so grain on a wall in two lights would come out as specks.
        shift = np.clip(rgb.astype(np.int16) - raw + 128, 0, 255).astype(np.uint8)
        rgb = np.clip(raw.astype(np.int16) + cv2.medianBlur(shift, 5) - 128, 0, 255).astype(np.uint8)
    matched = draft.copy()
    matched[..., :3] = rgb
    result = (matched, tone)
    _TONE_MEMORY.put(key, result)
    return result


def join(
    source,
    draft,
    *,
    exclude=None,
    old_target=None,
    protect=None,
    neighbours=None,
    goes_too=None,
    goes_too_boxes=None,
    follow_connected=False,
    allow_inventions=False,
    multi_region=False,
    pixel_art=None,
    seam="auto",
    painted_hole=False,
    confirmed_remove=False,
    full_canvas=True,
    return_removed_mask=False,
    firm=None,
    stay_items=(),
    kept_shade=None,
    taken_shade=None,
    local_edit=False,
):
    """Return joined RGBA, unpasted matched RGBA, source weight and findings.

    White in exclude seeds the edit (the marked outline(s)) and is ignored during
    matching. White in protect anchors the source (reporting conflicts where the
    draft changed it). neighbours marks things that stay even where the draft
    changed them, with a clean edge to the filled ground (fractional opacity is
    applied once, exact at 1.0). goes_too marks masks of things that always go with
    exclude; goes_too_boxes marks boxes (where) whose changed draft pixels are taken
    without forcing unchanged pixels. When follow_connected is False (default), the
    join stays tight to exclude (plus any explicit goes_too / goes_too_boxes);
    callers that want connected shadows/steam/reflections pass follow_connected=True.
    When allow_inventions is True (for replace, add, and plain edit), draft-only
    object edges are preserved rather than stripped as unwanted hallucinations. When
    multi_region is True with no exclude or goes_too (plain keep_unchanged edit
    without a named thing), every separate coherent changed region is preserved.
    `pixel_art` (optional bool) overrides the grid-based pixel-art detector.
    `firm`: what the caller said stays. With `confirmed_remove` the rest of `neighbours` keeps the source only from where
    source and draft agree (`stay_rim`; `stay_items`: its things one by one). `kept_shade`: a shadow in `neighbours`, which keeps it everywhere; `taken_shade`: one that goes.
    """
    original = np.asarray(source.convert("RGBA"))
    h, w = original.shape[:2]
    is_pixel_art = _detect_pixel_art(original[..., :3], pixel_art=pixel_art)
    draft_rgba = draft.convert("RGBA")
    native = None
    if draft_rgba.size != (w, h):
        native = np.asarray(draft_rgba)
        draft_rgba = draft_rgba.resize((w, h), Image.Resampling.NEAREST if is_pixel_art else Image.Resampling.LANCZOS)
    generated = np.asarray(draft_rgba)
    target = _mask(exclude, (h, w))
    old_m = _mask(old_target, (h, w)) if old_target is not None else np.zeros((h, w), bool)
    extra_go = _mask(goes_too, (h, w))
    protected = _mask(protect, (h, w))
    kept_alpha = _mask_alpha(neighbours, (h, w))
    has_kept = bool((kept_alpha > 0).any())
    kept = kept_alpha >= KEPT_WHOLE
    if old_m.any() and has_kept:
        # Trim 1-3 px boundary bleed of the old thing inside `neighbours` by source Lab affinity
        # so nothing of the old thing's edge is pasted back onto the replaced/removed place.
        old_pure = old_m & (kept_alpha == 0)
        nb_pure = kept & ~old_m
        if old_pure.any() and nb_pure.any():
            seam_bleed = (kept_alpha > 0) & ~kept & (old_m | ndimage.binary_dilation(old_pure, iterations=2)) & (
                _distance_from(~old_m) <= 4.0
            )
            if seam_bleed.any():
                lab_s = cv2.cvtColor(original[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
                _, idx_o = ndimage.distance_transform_edt(~old_pure, return_indices=True)
                _, idx_n = ndimage.distance_transform_edt(~nb_pure, return_indices=True)
                sy_b, sx_b = np.nonzero(seam_bleed)
                pix = lab_s[sy_b, sx_b]
                d_o = np.linalg.norm(pix - lab_s[idx_o[0, sy_b, sx_b], idx_o[1, sy_b, sx_b]], axis=-1)
                d_n = np.linalg.norm(pix - lab_s[idx_n[0, sy_b, sx_b], idx_n[1, sy_b, sx_b]], axis=-1)
                is_old_bleed = (d_o + 6.0) < d_n
                if is_old_bleed.any():
                    kept_alpha = kept_alpha.copy()
                    kept_alpha[sy_b[is_old_bleed], sx_b[is_old_bleed]] = 0.0
    old_rim = (
        ndimage.binary_dilation(old_m, iterations=2) & ~kept & ~protected
        if old_m.any()
        else np.zeros((h, w), bool)
    )
    eff_target = (target & ~kept & ~protected) if allow_inventions else (target & ~kept)
    eff_go = extra_go & ~kept & ~protected
    if not allow_inventions and old_target is not None:
        # The operation supplied a confirmed source outline, independent of the join proposals.
        eff_target = target | old_m
        eff_go = extra_go
        removal_outline = eff_target | eff_go
        if painted_hole:
            removal_outline &= ~protected
    elif not allow_inventions:
        # Lower-level callers pass proposals. Respect their explicit staying pixels.
        removal_outline = (eff_target | eff_go) & (kept_alpha == 0) & ~protected
    else:
        removal_outline = np.zeros_like(target)
    forced_draft = eff_target | eff_go
    go_box_region = np.zeros((h, w), dtype=bool)
    for item in (goes_too_boxes or ()):
        b = item.get("box") if isinstance(item, dict) else item
        if isinstance(b, (list, tuple)) and len(b) == 4:
            bx0, by0 = max(0, min(w, int(b[0]))), max(0, min(h, int(b[1])))
            bx1, by1 = max(0, min(w, int(b[2]))), max(0, min(h, int(b[3])))
            if bx1 > bx0 and by1 > by0:
                go_box_region[by0:by1, bx0:bx1] = True
    go_box_region &= ~kept & ~protected
    all_protect = protected | kept
    legacy_protect = protected & ~kept
    stay_go_conflict = ((kept_alpha > 0) | protected) & (extra_go | removal_outline)

    src = original[..., :3]
    width = max(6., min(h, w) / 18)
    # Add and replace keep their proposal join because their new outlines and draft-only objects are evidence.
    shared_removal = follow_connected and old_target is not None and not allow_inventions
    # What stays beside the edit is often the very surface that goes on under it, so its colours count.
    staying_paint = ~forced_draft & (original[..., 3] > 0)
    reference = staying_paint & ~all_protect
    if multi_region and not forced_draft.any() and not is_pixel_art:
        # Nothing is named, so the fits below would take the asked-for change for drift of the whole draft and pull it back.
        found = _unnamed_change(src, generated[..., :3], width)
        if (reference & ~found).sum() >= .1 * reference.sum():
            staying_paint &= ~found
            reference &= ~found
    mapping, whole_facts, bend_facts = _register_join(
        src, generated, forced_draft, reference & (generated[..., 3] > 0), kept, is_pixel_art,
    )
    edit_distance = _distance_from(forced_draft)

    def fit(mapping):
        aligned = _remap_draft(generated, mapping, is_pixel_art, native=native)
        return _fit_join_tone(src, aligned, forced_draft, staying_paint, go_box_region, edit_distance,
                              allow_inventions, is_pixel_art, calm=multi_region)

    matched, tone = fit(mapping)
    rgb = matched[..., :3]

    coarse, strong, threshold = _coarse_changes(src, rgb, forced_draft, width)

    held_paint = None
    if confirmed_remove and old_m.any() and kept.any() and not is_pixel_art:
        import stay_rim

        firm = _mask(firm, (h, w))
        shade = _mask(kept_shade, (h, w)) & kept
        free, held, lines = stay_rim.loose(src, rgb, kept & ~shade, forced_draft, firm=firm, asked=go_box_region & (coarse >= threshold * .42), items=stay_items, dim=_mask(taken_shade, (h, w)))
        held_paint = held
        if free.any():
            # What is free counts as asked for. A strip beyond it, where both agree, is left to the search for the seam.
            strip = free | stay_rim.strip(free, kept & ~shade, held | firm | lines)
            kept, kept_alpha = kept & ~strip, np.where(strip, 0, kept_alpha)
            all_protect = protected | kept
            eff_go, removal_outline, forced_draft = eff_go | free, removal_outline | free, forced_draft | free
            edit_distance = _distance_from(forced_draft)
    if kept.any():
        changed_kept = kept & (strong | (coarse >= threshold * 0.45))
        # Expand kept_domain beyond `kept` only when a meaningful portion of the neighbour was erased
        # (never let a 1-px rim shift expand 70 px onto sunlit ground and slice an added object's shadow).
        erased_kept = int(changed_kept.sum()) >= max(64, int(0.15 * float(kept.sum())))
        if not shared_removal and not painted_hole and erased_kept and forced_draft.any():
            dist_k = _distance_from(kept)
            dist_t = _distance_from(forced_draft)
            exp_cap = min(width * 1.5, 12.0) if allow_inventions else (width * 1.5)
            kept_domain = kept | ((~forced_draft) & (dist_k < dist_t) & (dist_k < exp_cap))
        else:
            kept_domain = kept
    else:
        changed_kept = np.zeros((h, w), bool)
        kept_domain = kept

    allow = ~kept_domain
    connected_region = np.zeros((h, w), bool)
    local_changes = zone = None
    if local_edit and eff_target.any():
        import removal_base

        connected_region, local_changes = removal_base._envelope(src, rgb, eff_target & allow, allow, limit=1536)
        if not follow_connected:
            connected_region &= eff_target
        elif (connected_region & ~eff_target).sum() > min(.12 * h * w, 2 * eff_target.sum()):
            # A large surrounding repaint needs a separate answer. Retain
            # the fitted outline and changes immediately beside it.
            connected_region &= (edit_distance <= max(5., width * .45)) | eff_target
    elif follow_connected and eff_target.any() and not shared_removal:
        connected_region = _connected_change(src, rgb, eff_target, width, allow)

    inv_hint = (forced_draft | connected_region) if connected_region.any() else forced_draft
    if allow_inventions:
        invented = np.zeros((h, w), bool)
        invention_edges = np.zeros((h, w), bool)
    else:
        invented, invention_edges = _inventions(src, rgb, inv_hint, width)

    seam_mode, _ = seam_cut.parse_seam_option(seam, (h, w))
    if multi_region and not eff_target.any() and not eff_go.any() and not go_box_region.any():
        seed_all = strong & allow & (~invented)
        fringe_all = (_distance_from(seed_all) < width / 2) & (coarse >= threshold * 0.45) & allow & (~invented)
        proposed = ndimage.binary_fill_holes(seed_all | fringe_all) & allow
    elif shared_removal:
        proposed = forced_draft & allow
    elif local_edit:
        proposed = (eff_target | connected_region) & allow
    elif follow_connected:
        proposed = _core(coarse, strong & allow & (~invented | eff_target), eff_target, width, threshold) & allow
        if connected_region.any():
            proposed = (proposed | connected_region) & allow
    elif seam_mode == "off":
        proposed = eff_target.copy()
    else:
        # Tight join: stay close to eff_target (do not swallow adjacent changed neighbours or distant plumes)
        rim = (_distance_from(eff_target) < max(8.0, width * 0.25)) & strong & allow & (~invented | eff_target)
        proposed = (ndimage.binary_fill_holes(eff_target | rim) & allow) | eff_target

    go_region = np.zeros((h, w), bool)
    go_box_taken = np.zeros((h, w), bool)
    if eff_go.any() or go_box_region.any():
        size = max(1, round(width / 9))
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * size + 1,) * 2)
        broad_go = cv2.morphologyEx((coarse >= threshold * 0.60).astype(np.uint8), cv2.MORPH_OPEN, kern) > 0
        if eff_go.any() and not shared_removal:
            g_comp, g_cnt = ndimage.label((strong | broad_go) & allow)
            g_sizes = np.bincount(g_comp.ravel(), minlength=g_cnt + 1)
            g_in = np.bincount(g_comp[eff_go], minlength=g_cnt + 1)
            g_linked = g_in >= np.maximum(3.0, 0.05 * np.minimum(g_sizes, eff_go.sum()))
            g_linked[0] = False
            go_seed = eff_go | g_linked[g_comp]
            soft = (coarse >= threshold * 0.38) & allow & (_distance_from(go_seed) < width)
            s_lbl, _ = ndimage.label(soft | go_seed)
            s_ids = np.unique(s_lbl[go_seed])
            s_ids = s_ids[s_ids > 0]
            go_fringe = np.isin(s_lbl, s_ids)
            go_region = (ndimage.binary_fill_holes(go_fringe) & allow) | eff_go
        if go_box_region.any():
            # Box says where: take changed draft pixels inside each box without forcing unchanged pixels.
            box_seed = (strong | broad_go) & go_box_region & allow
            if box_seed.any():
                b_soft = (coarse >= threshold * 0.42) & go_box_region & allow & (_distance_from(box_seed) < width * 0.5)
                b_lbl, _ = ndimage.label(b_soft | box_seed)
                b_ids = np.unique(b_lbl[box_seed])
                b_ids = b_ids[b_ids > 0]
                go_box_taken = ndimage.binary_fill_holes(np.isin(b_lbl, b_ids)) & go_box_region & allow
                go_region |= go_box_taken
        proposed = (proposed | go_region) & allow

    conflict = (legacy_protect & (strong | connected_region) & proposed) | stay_go_conflict
    if legacy_protect.any():
        parts, count = ndimage.label(strong & allow)
        kept_parts = np.zeros(count + 1, bool)
        kept_parts[np.unique(parts[legacy_protect])] = True
        kept_parts[np.unique(parts[forced_draft])] = False
        kept_parts[0] = False
        protection = all_protect | kept_parts[parts]
    else:
        protection = all_protect
    if allow_inventions:
        core = proposed & ~protection
    else:
        core = proposed & ((~protection & ~invented) | forced_draft)
    if connected_region.any():
        core = (core | (connected_region & ~protection)) & allow
    if old_rim.any() and not (shared_removal or local_edit):
        core = core | (old_rim & ~protection)
    if go_region.any():
        core = (core | (go_region & ~legacy_protect)) & allow & (~protection if allow_inventions else True)
    core |= removal_outline
    if shared_removal:
        core &= ~all_protect
        removal_outline &= ~all_protect & (kept_alpha == 0)
    omitted = strong & ~core
    delta = _distance_from(core)
    _, texture = _structure(src, rgb, width)

    tight_mode = (not follow_connected) and (not multi_region)
    # Keep the broader rim for deliberate edits, not for tight layer fills.
    extend_rim = not tight_mode or local_edit or confirmed_remove
    eval_ignore_domain = kept_domain
    if tight_mode and omitted.any():
        near_omit = omitted & (delta <= width)
        if near_omit.any():
            eval_ignore_domain = kept_domain | near_omit
    seam_res, outer, signed, feather, fits, seam_edge, seam_tone = _seam_border(
        src, rgb, core, delta, protection, omitted, coarse, texture, width,
        kept_domain=eval_ignore_domain, tight=tight_mode, pixel_art=is_pixel_art,
        seam=seam, follow_connected=(follow_connected or multi_region),
        shared_removal=shared_removal, required=forced_draft, extend_rim=extend_rim,
    )
    seam_res["facts"]["tone"] = tone
    chosen_width = float(seam_res["band_width_px"])
    released_prot = seam_res["released_protect"]
    kept_zone = (
        ndimage.binary_dilation(eval_ignore_domain, iterations=max(2, round(feather)))
        if eval_ignore_domain.any()
        else np.zeros((h, w), bool)
    )
    # Ignore explicit neighbours and broad omitted objects (>=9 px blobs, e.g. an erased twin in tight mode)
    # in `_line_phase`, while NEVER hiding thin 1-4 px broken/shifted crossing lines!
    lp_base = kept_domain
    if tight_mode and omitted.any():
        omit_blobs = (
            cv2.morphologyEx(
                omitted.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            ) > 0
        ) & (delta <= width)
        if omit_blobs.any():
            lp_base = kept_domain | omit_blobs
    kept_only_zone = (
        ndimage.binary_dilation(lp_base, iterations=max(2, round(feather)))
        if lp_base.any()
        else np.zeros((h, w), bool)
    )
    line_shift, phase_error, line_fit = _line_phase(
        src, rgb, signed, feather, ignore=kept_only_zone, allow_shift=not shared_removal,
    )
    if line_shift is not None:
        line_map = _line_map((h, w), line_shift)
        matched, tone = fit(_compose_maps(mapping, line_map))
        rgb = matched[..., :3]
        _, texture = _structure(src, rgb, width)
        seam_res, outer, signed, feather, fits, seam_edge, seam_tone = _seam_border(
            src, rgb, core, delta, protection, omitted, coarse, texture, width,
            kept_domain=eval_ignore_domain, tight=tight_mode, pixel_art=is_pixel_art,
            seam=seam, follow_connected=(follow_connected or multi_region),
            shared_removal=shared_removal, required=forced_draft, extend_rim=extend_rim,
        )
        seam_res["facts"]["tone"] = tone
        chosen_width = float(seam_res["band_width_px"])
        released_prot = seam_res["released_protect"]
        kept_zone = (
            ndimage.binary_dilation(eval_ignore_domain, iterations=max(2, round(feather)))
            if eval_ignore_domain.any()
            else np.zeros((h, w), bool)
        )
        kept_only_zone = (
            ndimage.binary_dilation(lp_base, iterations=max(2, round(feather)))
            if lp_base.any()
            else np.zeros((h, w), bool)
        )
        follow_shift, phase_error, line_fit = _line_phase(src, rgb, signed, feather, ignore=kept_only_zone)
        line_fit &= follow_shift is None
        if not allow_inventions:
            _, invention_edges = _inventions(src, rgb, inv_hint, width)
    # Re-measure border-crossing lines in Lab space after alignment & join; flag any step > ~1 px.
    border_step_px, border_step_fits = measure_border_line_step(
        src, rgb, signed <= 0, ignore=kept_only_zone, limit_px=BORDER_LINE_STEP_PX,
    )
    left_over = bend_facts.get("edge_offset_after_px")
    if border_step_px == phase_error == "not measured" and isinstance(left_over, (int, float)):      # only the bend measured the border
        phase_error, line_fit = float(left_over), left_over <= LINE_MEETS_PX
    if not border_step_fits:
        line_fit = False
        if phase_error == "not measured" or (isinstance(phase_error, (int, float)) and border_step_px > phase_error):
            phase_error = float(border_step_px)
    take_draft = seam_res["take_draft"]
    if local_changes is not None:
        import removal_base

        # Use the same taper as the removal base. It crosses into agreement,
        # but does not admit a separate changed component through the seam band.
        zone = ((take_draft & core) | (forced_draft & allow)) & ~protection
        local_changes |= strong
        edge_width = max(3, round(.012 * min(h, w)))
        fringe_changes = local_changes
        if follow_connected and zone.any():
            # Feather the edge of a connected light or shadow into the old
            # ground. A separate component still gets zero draft weight.
            x, y, zw, zh = cv2.boundingRect(zone.astype(np.uint8))
            pad = edge_width + 1
            area = np.s_[max(0, y-pad):min(h, y+zh+pad), max(0, x-pad):min(w, x+zw+pad)]
            fringe_changes = local_changes.copy()
            fringe_changes[area] &= ~ndimage.binary_propagation(
                zone[area], mask=(local_changes[area] & allow[area]) | zone[area],
            )
        weights = 1 - removal_base._connected_weight(
            src, zone, fringe_changes, allow & ~protection, is_pixel_art or seam_mode == "off", feather=edge_width,
        )
        outer = weights >= .996
    elif seam_mode == "off" or is_pixel_art:
        weights = np.where(take_draft, 0.0, 1.0).astype(np.float32)
    else:
        weights = np.clip(.5 + signed / (2 * feather), 0, 1).astype(np.float32)
        weights = weights * weights * (3 - 2 * weights)
        weights[take_draft] = 0.0
        weights[outer] = 1.0
    if old_rim.any() and not (shared_removal or local_edit):
        weights[old_rim] = 0.0
    if eff_go.any():
        weights[eff_go] = 0.0
    kept_eff = kept & (~released_prot)
    kept_alpha_eff = np.where(released_prot, 0.0, kept_alpha) if has_kept else kept_alpha
    if kept_eff.any():
        weights[kept_eff] = 1.0
    if released_prot.any():
        weights[released_prot] = 0.0
    if (allow_inventions or (painted_hole and old_target is not None)) and protected.any():
        weights[protected & ~released_prot] = 1.0
    repaired_fringes = []
    if shared_removal and confirmed_remove and not is_pixel_art:
        if kept.any():
            restored, repaired_fringes = _staying_outline(src, rgb, kept, forced_draft | go_box_region, weights < 1)
            all_protect |= restored
        weights[all_protect] = 1.0
    plate = matched
    visible = (original[..., 3] == 255) & ~protected & (kept_alpha == 0)
    if zone is not None and zone.any() and not is_pixel_art and seam_mode != "off":
        import removal_base

        x, y, zw, zh = cv2.boundingRect(zone.astype(np.uint8))
        band = max(2, round(.003 * max(h, w))) + 1
        pad = band + 8
        area = np.s_[max(0, y-pad):min(h, y+zh+pad), max(0, x-pad):min(w, x+zw+pad)]
        corrected_rgb = removal_base._seam_tone(
            src[area], rgb[area], zone[area], allow[area], local_changes[area], protection[area], feather=band,
        )
        plate = matched.copy()
        # Match the surrounding paint without tinting the drawn object.
        plate[area][..., :3] = np.where(eff_target[area][..., None], rgb[area], corrected_rgb)
    if confirmed_remove:
        paint = visible & ((weights < .996) | removal_outline)
        seen = visible & ~forced_draft & (weights == 1)
        # The border samples the original source, while the part being evened
        # starts with the registered draft even where it will be mixed.
        reference = src.copy()
        reference[paint] = rgb[paint]
        tone_steps = []
        if is_pixel_art:
            import layer_fill_flat_pixel as lffp
            corrected = lffp.even_pixel_or_smooth(src, rgb, paint, seen, matched)
        else:
            corrected = evened(reference, paint, matched, seen=seen, findings=tone_steps)
        if tone_steps:
            note = max(tone_steps, key=lambda row: row["step"])
            note["say"] = f"Check the {note['step']:g}-level tone step at {note['box']}. There was not enough matching border to even it."
            seam_res["facts"]["tone_step_note"] = note
        if corrected is not reference:
            tone_changed = paint & np.any(corrected != reference, axis=2)
            if tone_changed.any():
                plate = matched.copy()
                plate[tone_changed, :3] = corrected[tone_changed]
    if shared_removal and confirmed_remove and not is_pixel_art and kept.any():
        shadows = _touching_shade(src, plate[..., :3], take_draft & (weights < .996),
                                 forced_draft | go_box_region, kept)
        if shadows:
            boxes = [part["box"] for part in shadows]
            seam_res["facts"]["shadow_note"] = {
                "boxes": boxes, "say": f"Check for a cut in the shadow of what stays at {boxes}.",
            }
    suppress_a = None
    if changed_kept.any():
        suppress_a = kept_domain & (strong | (coarse >= threshold * 0.45))
    if old_rim.any() or eff_go.any() or seam_res["rim"].any():
        old_sup = old_rim | eff_go | seam_res["rim"]
        suppress_a = old_sup if suppress_a is None else (suppress_a | old_sup)
    if tight_mode and omitted.any():
        near_omit = omitted & (delta <= width)
        if near_omit.any():
            suppress_a = near_omit if suppress_a is None else (suppress_a | near_omit)
    if seam_mode == "off" or is_pixel_art:
        joined = _blend(original, plate, weights, 1.0, 1.0,
                        kept_alpha=kept_alpha_eff if has_kept and (kept_alpha > 0).any() else None, suppress_a=suppress_a, pixel_art=True)
    else:
        joined = _blend(original, plate, weights, max(.7, feather / 3), feather,
                        kept_alpha=kept_alpha_eff if has_kept and (kept_alpha > 0).any() else None, suppress_a=suppress_a, pixel_art=False)
    final_weights = np.maximum(weights, kept_alpha_eff) if has_kept else weights
    if kept_eff.any():
        final_weights[kept_eff] = 1.0
    approved_stay_edge = strict_keep = None
    if not is_pixel_art and kept_eff.any() and not ((kept_alpha_eff > 0.0) & (kept_alpha_eff < KEPT_WHOLE)).any():
        # Binary staying neighbour touching the edited hole: lay its soft antialiased edge over the new paint
        j_rgb, final_weights, approved_stay_edge = _soft_stay_edge(
            original[..., :3], joined[..., :3], plate[..., :3], kept_eff, weights, final_weights, painted_hole=painted_hole,
        )
        joined[..., :3] = j_rgb
    if painted_hole:
        strict_keep = kept_eff & (weights >= 0.996) & ~removal_outline
        if approved_stay_edge is not None:
            strict_keep &= ~approved_stay_edge
        joined[strict_keep] = original[strict_keep]
        final_weights[strict_keep] = 1.0
    if is_pixel_art:
        # On pixel art without fractional neighbours, binary weights certify crisp hard paste
        hard_w = (weights >= 0.5).astype(np.float32)
        if has_kept:
            soft_k = (kept_alpha_eff > 0.0) & (kept_alpha_eff < KEPT_WHOLE) & (kept_alpha_eff > hard_w)
            hard_w = np.where(soft_k, kept_alpha_eff, hard_w)
            hard_w[kept_eff] = 1.0
        final_weights = hard_w
        painted_px = final_weights == 0
        if allow_inventions and painted_px.any():
            import layer_fill_flat_pixel as lffp

            vis_src = original[original[..., 3] > 0, :3]
            n_src_cols = len(np.unique(vis_src.reshape(-1, 3), axis=0)) if vis_src.size else 0
            snap_ok = (2 <= n_src_cols <= 256) or (
                n_src_cols >= 2 and lffp.detect_fill_style(original[..., :3], pixel_art=None).get("style_mode") == "pixel_art"
            )
            if snap_ok:
                snapped_rgb, _, _ = lffp.snap_painted_pixel_art(
                    original[..., :3],
                    joined[..., :3],
                    painted_px,
                    exclude_mask=core,
                    pixel_art=True,
                    new_colours=True,
                    near_colours=multi_region,
                )
                joined[painted_px, :3] = snapped_rgb[painted_px]
    if shared_removal or confirmed_remove:
        joined[all_protect] = original[all_protect]
        removal_outline &= ~all_protect & (kept_alpha == 0)
        final_weights[all_protect] = 1.0
    for y, x, front, share in repaired_fringes:
        exposed = ~all_protect[y, x] & (kept_alpha[y, x] == 0)
        y, x, front, share = y[exposed], x[exposed], front[exposed], share[exposed]
        a = share[:, None]
        joined[y, x, :3] = np.rint(a * front + (1 - a) * plate[y, x, :3]).astype(np.uint8)
        final_weights[y, x] = share
    if removal_outline.any():
        # A keeper or the feather can restore source only outside the removal outline.
        joined[removal_outline, :3] = plate[removal_outline, :3]
        final_weights[removal_outline] = 0.0
    if confirmed_remove and full_canvas and seam_mode == "auto" and not is_pixel_art:
        owned = visible & take_draft & (final_weights == 0)
        staying = visible & ~forced_draft & (final_weights >= .996)
        _restore_painted_grain(original, matched, joined, owned, staying)
    cut_invention = invention_edges & (np.abs(signed) <= feather) & ~core & ~kept_zone
    crosses_invention = int(cut_invention.sum()) >= max(4, round(feather))
    changed_all = np.any(joined != original, axis=2)
    authorized = eff_target | eff_go | go_box_taken
    scope = take_draft if shared_removal else core
    authorized_with_effects = scope | eff_go | go_box_taken
    # Count remote edits on the seam actually used, including its connected shadow.
    dist_named = _distance_from(authorized) if authorized.any() else np.zeros((h, w), np.float32)
    away = scope & ~authorized & (dist_named >= max(width, 16.0))
    if shared_removal:
        away &= changed_all
    away_px = int(away.sum())
    away_boxes = [row for row in _boxes(away) if row["pixels"] >= 64
                  and min(row["box"][2] - row["box"][0], row["box"][3] - row["box"][1]) >= 4] if away_px else []
    far_change_taken = bool((follow_connected or (away & go_region).any()) and away_boxes)
    outside_auth_px = int(np.count_nonzero(changed_all & ~authorized))
    outside_effects_px = int(np.count_nonzero(changed_all & ~authorized_with_effects))
    outside_cut_px = int(np.count_nonzero(changed_all & outer))
    exterior_total = max(1, int(np.count_nonzero(~authorized)))
    wide_change_share = outside_auth_px / float(exterior_total)
    wide_change_taken = bool(follow_connected and wide_change_share > 0.35)
    if wide_change_taken:
        far_change_taken = True
    # 35% wide change is an advisory note only so both connected and tight answers stay on the sheet.
    fits &= line_fit and not conflict.any() and not (target & legacy_protect).any() and not crosses_invention
    nb_weight_used = (
        {
            "min": round(float(final_weights[kept_alpha > 0].min()), 4),
            "mean": round(float(final_weights[kept_alpha > 0].mean()), 4),
            "max": round(float(final_weights[kept_alpha > 0].max()), 4),
        }
        if has_kept and (kept_alpha > 0).any() else None
    )
    left_out_mask = omitted & (final_weights >= 0.996)
    left_out_boxes = _boxes(left_out_mask)[:24]
    min_unasked = seam_cut.minimum_unasked_area(h * w)
    unasked_changes = []
    for part in left_out_boxes:
        if part["pixels"] < min_unasked:
            break
        bx = part["box"]
        if min(bx[2] - bx[0], bx[3] - bx[1]) < 8:
            continue
        unasked_changes.append({
            "box": bx,
            "place": _place_name(bx, w, h),
            "pixels": part["pixels"],
            "share": round(part["pixels"] / float(h * w), 4),
        })
        if len(unasked_changes) >= 12:
            break
    facts = {
        "registration_used": bool(whole_facts.get("used_global")),
        "whole_draft_aligned": bool(whole_facts.get("used_global")),
        "draft_scale_x": float(whole_facts.get("draft_scale_x", 1.0)),
        "draft_scale_y": float(whole_facts.get("draft_scale_y", 1.0)),
        "whole_draft_shift_xy_px": whole_facts.get("shift_xy_px", [0.0, 0.0]),
        "tone_offset": tone["med_shift"],
        "pixel_art_protected": bool(is_pixel_art),
        "draft_only_edges": int(invention_edges.sum()), "invented_edge_cut_pixels": int(cut_invention.sum()),
        "crosses_invention": crosses_invention, "line_border_fits": line_fit,
        "line_border_error_px": (round(phase_error, 3) if isinstance(phase_error, (int, float)) else phase_error),
        "border_line_step_px": border_step_px,
        "line_registration": line_shift.round(4).tolist() if line_shift is not None else None,
        "border_bend_used": bool(bend_facts.get("used_local") or bend_facts.get("used_global")),
        "border_bend_local_used": bool(bend_facts.get("used_local")),
        "border_bend_p90_px": float(bend_facts.get("local_warp_p90_px", 0.0)),
        "border_bend_max_px": float(bend_facts.get("local_warp_max_px", 0.0)),
        "border_bend_edge_before_px": bend_facts.get("edge_offset_before_px", "not measured"),
        "border_bend_edge_after_px": bend_facts.get("edge_offset_after_px", "not measured"),
        "border_bend_jacobian_min": float(bend_facts.get("jacobian_min", 1.0)),
        "ring_nothing_in_common": bool(bend_facts.get("ring_nothing_in_common")),
        "source_pixels": int((final_weights >= 0.996).sum()),
        "changed_pixels_from_source": int(np.count_nonzero(changed_all)),
        "object_pixels": int(eff_target.sum()),
        "effects_pixels": int(np.count_nonzero(core & ~eff_target)),
        "outside_changed": outside_auth_px,
        "outside_effects_changed": outside_effects_px,
        "outside_cut_changed": outside_cut_px,
        "changed_outside_authorized_pixels": outside_auth_px,
        "unasked_changes": unasked_changes,
        "wide_change_taken": wide_change_taken,
        "wide_change_share": round(wide_change_share, 4),
        "protected_conflicts": _boxes(conflict),
        "protected_restored_pixels": int(np.count_nonzero(all_protect & strong & ~conflict & (final_weights >= 0.996))),
        "neighbours_pixels": int(np.count_nonzero(kept_alpha > 0)),
        "neighbour_weight_used": nb_weight_used,
        "approved_stay_edge_band_px": int(approved_stay_edge.sum()) if approved_stay_edge is not None else 0,
        "stays_changed_outside_edge_band": int(np.count_nonzero(changed_all & strict_keep)) if strict_keep is not None else 0,
        "goes_too_pixels": int(eff_go.sum()),
        "follow_connected": bool(follow_connected),
        "far_change_taken": far_change_taken,
        "far_change_pixels": away_px,
        "far_change_boxes": away_boxes[:8],
        "left_out": left_out_boxes,
        "left_out_pixels": int(np.count_nonzero(left_out_mask)),
        "core_pixels": int(core.sum()), "band_pixels": int(seam_res["band"].sum()),
        "band_width_px": round(chosen_width, 2),
        "seam": seam_res["facts"],
        "fits": fits, "seam_structure_p90": round(seam_edge, 3), "seam_tone_p90": round(seam_tone, 3),
    }
    removed_out = core
    if shared_removal and confirmed_remove:
        import layer_shadow
        import stay_rim
        from layer_matte import OUTLINE_NEAR

        near_rim = max(4, round(OUTLINE_NEAR * float(np.hypot(h, w))) * 2)
        extra_taken = take_draft & ~core & ~all_protect & (np.abs(joined[..., :3].astype(np.int16) - src.astype(np.int16)).max(axis=2) > 12)
        if int(extra_taken.sum()) >= 64:
            lab_s, lab_j = seam_cut._lab(src), seam_cut._lab(joined[..., :3])
            shift_r = 1 if is_pixel_art else max(stay_rim.SHIFT, round(0.005 * max(h, w)))
            same_extra = seam_cut.same_within_shift(lab_s, lab_j, shift_r, stay_rim.NEAR_COLOUR)
            real_extra = extra_taken & ~same_extra
            if int(real_extra.sum()) >= 64:
                dist_core = _distance_from(core) if core.any() else np.full((h, w), float(near_rim + 1), np.float32)
                shade_ev, _ = layer_shadow.shadow_evidence(src, joined[..., :3], real_extra)
                lbl_e, cnt_e = ndimage.label(real_extra)
                shade_boxes, moved_boxes = [], []
                taken_shade_mask = np.zeros((h, w), bool)
                for cid_e, win_e in enumerate(ndimage.find_objects(lbl_e), 1):
                    if win_e is None:
                        continue
                    part_e = lbl_e[win_e] == cid_e
                    if int(part_e.sum()) < 64 or float(dist_core[win_e][part_e].max()) <= near_rim:
                        continue
                    box_e = [int(win_e[1].start), int(win_e[0].start), int(win_e[1].stop), int(win_e[0].stop)]
                    if float(shade_ev[win_e][part_e].mean()) >= 0.4:
                        taken_shade_mask[win_e] |= part_e
                        shade_boxes.append(box_e)
                    else:
                        moved_boxes.append(box_e)
                if shade_boxes:
                    # Include connected cast shade taken with the removal in removed_mask and name it.
                    taken_shade_mask = ndimage.binary_dilation(taken_shade_mask, iterations=2) & take_draft & ~all_protect
                    removed_out = core | taken_shade_mask
                    seam_res["facts"]["taken_shade_note"] = {
                        "boxes": shade_boxes[:8],
                        "say": f"Also took connected shade at {shade_boxes[:8]}.",
                    }
                if moved_boxes:
                    seam_res["facts"]["taken_moved_note"] = {
                        "boxes": moved_boxes[:8],
                        "say": f"Also took moved or newly uncovered paint at {moved_boxes[:8]}.",
                    }
    if return_removed_mask:
        facts["_removed_mask"] = removed_out.astype(np.uint8) * 255
        facts["_held"] = held_paint
    evidence = np.rint(final_weights * 255).astype(np.uint8)
    soft = (final_weights > 0) & (final_weights < 1)
    # The two endpoints certify unmixed pixels, even after conversion to bytes.
    evidence[soft] = np.clip(evidence[soft], 1, 254)
    return Image.fromarray(joined), Image.fromarray(matched), Image.fromarray(evidence), facts


def _thing_line_map(rgb_u8, sigma: float = 1.0):
    """Sign-invariant, colour-invariant edge magnitude of image structure in Lab space."""
    lab = cv2.cvtColor(np.asarray(rgb_u8, dtype=np.uint8)[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    if sigma > 0:
        lab = cv2.GaussianBlur(lab, (0, 0), sigma)
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3, scale=0.25)
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3, scale=0.25)
    mag = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))
    return mag.astype(np.float32)


def _detect_plain_ground(draft_rgb, ground=None):
    """Return `(is_plain, bg_rgb_f32, fg_mask)` for a draft isolated on a flat ground."""
    h, w = draft_rgb.shape[:2]
    arr = draft_rgb.astype(np.float32)
    if ground is False:
        return False, None, np.ones((h, w), dtype=bool)
    if isinstance(ground, str):
        g = ground.strip().lower()
        if g == "black":
            bg = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        elif g == "white":
            bg = np.array([255.0, 255.0, 255.0], dtype=np.float32)
        else:
            raise ValueError(f"Unknown ground colour {ground!r}; expected 'black', 'white', RGB tuple, or None")
        diff = np.max(np.abs(arr - bg[None, None, :]), axis=-1)
        fg = diff > 10.0
        return True, bg, fg
    if isinstance(ground, (tuple, list, np.ndarray)) and len(ground) == 3:
        bg = np.asarray(ground, dtype=np.float32).reshape(3)
        diff = np.max(np.abs(arr - bg[None, None, :]), axis=-1)
        fg = diff > 10.0
        return True, bg, fg

    bw = max(2, min(8, min(h, w) // 24))
    border = np.zeros((h, w), dtype=bool)
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    bpx = arr[border]
    b_med = np.median(bpx, axis=0)
    b_dev = np.max(np.abs(bpx - b_med[None, :]), axis=-1)
    if float(np.quantile(b_dev, 0.85)) <= 10.0:
        diff = np.max(np.abs(arr - b_med[None, None, :]), axis=-1)
        fg = diff > 12.0
        if fg.any() and float(fg.mean()) < 0.96:
            return True, b_med, fg
    return False, None, np.ones((h, w), dtype=bool)


def _zncc_fixed(a, b, region):
    """True zero-mean normalized cross-correlation evaluated on a FIXED `region` mask."""
    if not region.any():
        return 0.0
    av = a[region].astype(np.float32)
    bv = b[region].astype(np.float32)
    if av.size < 24:
        return 0.0
    av = av - float(av.mean())
    bv = bv - float(bv.mean())
    # Elementwise sum avoids OpenBLAS multi-thread spin-lock contention on shared hosts
    aa = float(np.sum(av * av, dtype=np.float64))
    bb = float(np.sum(bv * bv, dtype=np.float64))
    den = float(np.sqrt(aa * bb))
    return float(np.sum(av * bv, dtype=np.float64) / den) if den > 1e-8 else 0.0


def _edge_offset_stats(e_src, e_dft, support):
    """Symmetric distance (in pixels of `e_src`'s grid) between strong lines of source and draft.

    Returns `(None, None, corr)` when there are not enough strong edges to measure an offset.
    """
    if not support.any():
        return None, None, 0.0
    s_vals = e_src[support]
    d_vals = e_dft[support]
    if s_vals.size < 24 or d_vals.size < 24:
        return None, None, 0.0
    corr = _zncc_fixed(e_src, e_dft, support)
    s_thr = max(6.0, float(np.quantile(s_vals, 0.88)))
    d_thr = max(6.0, float(np.quantile(d_vals, 0.88)))
    s_bin = support & (e_src >= s_thr)
    d_bin = support & (e_dft >= d_thr)
    if int(s_bin.sum()) < 16 or int(d_bin.sum()) < 16:
        return None, None, corr
    dist_to_src = _distance_from(s_bin)
    dist_to_dft = _distance_from(d_bin)
    d_from_dft = dist_to_src[d_bin]
    d_from_src = dist_to_dft[s_bin]
    mean_px = 0.5 * (float(np.mean(d_from_dft)) + float(np.mean(d_from_src)))
    p80_px = max(float(np.quantile(d_from_dft, 0.80)), float(np.quantile(d_from_src, 0.80)))
    return mean_px, p80_px, corr


def _measure_fullres_ring_offset(src_arr, dft_rgb, ring_full, excl_full, cap_full):
    """Measure full-resolution ring-line misalignment `(mean_px, p80_px, roi_ctx)` on ridge centerlines."""
    h, w = src_arr.shape[:2]
    ry, rx = np.nonzero(ring_full)
    if ry.size < 64:
        return None
    pad = max(24, int(round(cap_full)) + 8)
    y0, y1 = max(0, int(ry.min()) - pad), min(h, int(ry.max()) + pad + 1)
    x0, x1 = max(0, int(rx.min()) - pad), min(w, int(rx.max()) + pad + 1)

    gs = cv2.cvtColor(src_arr[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gd = cv2.cvtColor(dft_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    hs_raw = gs - cv2.GaussianBlur(gs, (0, 0), 2.0)
    hd_raw = gd - cv2.GaussianBlur(gd, (0, 0), 2.0)
    excl_roi = excl_full[y0:y1, x0:x1]
    excl_guard = (
        cv2.dilate(excl_roi.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
        if excl_roi.any()
        else excl_roi
    )
    hs = np.where(excl_guard, 0.0, hs_raw)
    hd = np.where(excl_guard, 0.0, hd_raw)
    ring_r = ring_full[y0:y1, x0:x1] & ~excl_guard
    s_fine = ring_r & (np.abs(hs) >= 8.0)
    d_fine = ring_r & (np.abs(hd) >= 8.0)
    if int(s_fine.sum()) < 24 or int(d_fine.sum()) < 24:
        return None

    s_pk_thr = max(8.0, 0.45 * float(np.max(np.abs(hs[s_fine]))))
    d_pk_thr = max(8.0, 0.45 * float(np.max(np.abs(hd[d_fine]))))
    s_peak = ring_r & (np.abs(hs) >= s_pk_thr)
    d_peak = ring_r & (np.abs(hd) >= d_pk_thr)
    if int(s_peak.sum()) < 16 or int(d_peak.sum()) < 16:
        s_peak, d_peak = s_fine, d_fine
        s_pk_thr, d_pk_thr = 8.0, 8.0
    ds_full = _distance_from(np.abs(hs) >= s_pk_thr)
    dd_full = _distance_from(np.abs(hd) >= d_pk_thr)
    d_fs = dd_full[s_peak]
    d_fd = ds_full[d_peak]
    mean_px = 0.5 * (float(np.mean(d_fs)) + float(np.mean(d_fd)))
    p80_px = max(float(np.quantile(d_fs, 0.80)), float(np.quantile(d_fd, 0.80)))
    ctx = {
        "y0": y0, "y1": y1, "x0": x0, "x1": x1, "hs": hs, "hd": hd,
        "ring_r": ring_r, "s_fine": s_fine, "d_fine": d_fine,
        "s_peak": s_peak, "d_peak": d_peak, "s_pk_thr": s_pk_thr, "d_pk_thr": d_pk_thr,
        "ds_full": ds_full,
    }
    return mean_px, p80_px, ctx


def _fullres_fine_ring_bend(src_arr, dft_rgb, ring_full, excl_full, cap_full, sh: int, sw: int, zero_anchor_s):
    """Inspect the ground ring at full resolution for fine lines (e.g. 1-px wires at 4K) that vanish on a small copy.

    Places targeted full-res correlation windows along EVERY crossing segment (horizontal, vertical,
    slanted, or crossed), projects 1D line shifts onto the structure-tensor normal to remove tangent
    sliding, and carries the shifts smoothly via `_harmonic_carry`.
    """
    h, w = src_arr.shape[:2]
    measured = _measure_fullres_ring_offset(src_arr, dft_rgb, ring_full, excl_full, cap_full)
    if measured is None:
        return None
    before_mean, before_p80, ctx = measured
    y0, y1, x0, x1 = ctx["y0"], ctx["y1"], ctx["x0"], ctx["x1"]
    hs, hd = ctx["hs"], ctx["hd"]
    ring_r, s_fine = ctx["ring_r"], ctx["s_fine"]
    s_peak, d_pk_thr, ds_full = ctx["s_peak"], ctx["d_pk_thr"], ctx["ds_full"]

    # Place targeted full-resolution measurement windows along ring crossings of ANY orientation
    max_shift = max(6, min(24, int(round(cap_full))))
    patch_r = 32
    stride = 64
    rh, rw = hs.shape
    gx = cv2.Sobel(hs, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(hs, cv2.CV_32F, 0, 1, ksize=3)

    # First sample actual pixels evenly along EVERY connected crossing segment so vertical, horizontal,
    # and slanted wires on all four sides of the ring are guaranteed balanced coverage.
    chosen_wins = []
    lbl_f, nf = ndimage.label(s_fine)
    if nf > 0:
        comp_list = []
        for cid, sl in enumerate(ndimage.find_objects(lbl_f), 1):
            if sl is None:
                continue
            ys_c, xs_c = np.nonzero(lbl_f[sl] == cid)
            if ys_c.size < 12:
                continue
            comp_list.append((int(ys_c.size), sl[0].start + ys_c, sl[1].start + xs_c))
        comp_list.sort(key=lambda t: -t[0])
        per_comp = max(3, min(8, 48 // max(1, min(len(comp_list), 16))))
        for _, ys_abs, xs_abs in comp_list[:16]:
            # Sort along the component's longer spatial span (handles vertical, horizontal & slanted wires equally)
            span_y = int(ys_abs.max() - ys_abs.min())
            span_x = int(xs_abs.max() - xs_abs.min())
            order = np.argsort(ys_abs if span_y >= span_x else xs_abs)
            ys_ord, xs_ord = ys_abs[order], xs_abs[order]
            idxs = np.linspace(0, len(ys_ord) - 1, min(per_comp, len(ys_ord)), dtype=int)
            for idx_k in idxs:
                wy = int(np.clip(ys_ord[idx_k], patch_r + max_shift, rh - patch_r - max_shift - 1))
                wx = int(np.clip(xs_ord[idx_k], patch_r + max_shift, rw - patch_r - max_shift - 1))
                if wy < patch_r + max_shift or wx < patch_r + max_shift or wy >= rh - patch_r - max_shift or wx >= rw - patch_r - max_shift:
                    continue
                if any(abs(wy - oy) < 36 and abs(wx - ox) < 36 for oy, ox in chosen_wins):
                    continue
                chosen_wins.append((wy, wx))
                if len(chosen_wins) >= 64:
                    break
            if len(chosen_wins) >= 64:
                break

    if len(chosen_wins) < 32:
        grid_cands = []
        for wy in range(patch_r + max_shift, rh - patch_r - max_shift, stride):
            for wx in range(patch_r + max_shift, rw - patch_r - max_shift, stride):
                cnt = int(s_fine[wy - patch_r:wy + patch_r, wx - patch_r:wx + patch_r].sum())
                if cnt >= 16:
                    grid_cands.append((cnt, wy, wx))
        grid_cands.sort(key=lambda t: -t[0])
        for _, wy, wx in grid_cands:
            if any(abs(wy - oy) < 40 and abs(wx - ox) < 40 for oy, ox in chosen_wins):
                continue
            chosen_wins.append((wy, wx))
            if len(chosen_wins) >= 64:
                break

    if not chosen_wins:
        return {
            "used": False, "before_mean": before_mean, "before_p80": before_p80,
            "after_mean": before_mean, "after_p80": before_p80, "jacobian_min": 1.0,
        }

    fx_obs = np.zeros((sh, sw), dtype=np.float32)
    fy_obs = np.zeros((sh, sw), dtype=np.float32)
    w_obs = np.zeros((sh, sw), dtype=np.float32)
    sx_to_s = sw / float(w)
    sy_to_s = sh / float(h)
    valid_obs = 0

    for wy, wx in chosen_wins:
        tpl = np.clip(hs[wy - patch_r:wy + patch_r, wx - patch_r:wx + patch_r], -45.0, 45.0)
        srch = np.clip(
            hd[wy - patch_r - max_shift:wy + patch_r + max_shift + 1,
               wx - patch_r - max_shift:wx + patch_r + max_shift + 1],
            -45.0, 45.0,
        )
        if tpl.std() < 1.0 or srch.std() < 1.0:
            continue
        res = cv2.matchTemplate(srch, tpl, cv2.TM_CCOEFF_NORMED)
        zero_val = float(res[max_shift, max_shift])

        # Structure-tensor check: for 1D lines/wires at ANY angle (horizontal, vertical, slanted,
        # or slightly rotated), restrict peak lookup in `res` to the normal direction so the match
        # never slides along the tangent to the edge of the search window.
        gxp = gx[wy - patch_r:wy + patch_r, wx - patch_r:wx + patch_r]
        gyp = gy[wy - patch_r:wy + patch_r, wx - patch_r:wx + patch_r]
        sxx = float(np.sum(gxp * gxp))
        syy = float(np.sum(gyp * gyp))
        sxy = float(np.sum(gxp * gyp))
        tr = sxx + syy
        disc = math.hypot(sxx - syy, 2.0 * sxy)
        l1 = 0.5 * (tr + disc)
        l2 = max(0.0, 0.5 * (tr - disc))
        is_1d = bool(l1 > 1e-6 and l2 < 0.12 * l1)
        nx, ny = 0.0, 0.0
        if is_1d:
            ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
            nx, ny = math.cos(ang), math.sin(ang)
            yy_k = np.arange(res.shape[0], dtype=np.float32)[:, None] - float(max_shift)
            xx_k = np.arange(res.shape[1], dtype=np.float32)[None, :] - float(max_shift)
            tang_dist = np.abs(xx_k * (-ny) + yy_k * nx)
            res_masked = np.where(tang_dist <= 1.25, res, -2.0).astype(np.float32)
            _, max_val, _, max_loc = cv2.minMaxLoc(res_masked)
        else:
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.45:
            continue
        dx_f = float(max_loc[0] - max_shift)
        dy_f = float(max_loc[1] - max_shift)
        # Parabolic sub-pixel refinement
        mx_i, my_i = max_loc
        if 0 < mx_i < res.shape[1] - 1:
            l, c, r = float(res[my_i, mx_i - 1]), float(res[my_i, mx_i]), float(res[my_i, mx_i + 1])
            den = l - 2.0 * c + r
            if abs(den) > 1e-6:
                dx_f += float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
        if 0 < my_i < res.shape[0] - 1:
            u, c, d = float(res[my_i - 1, mx_i]), float(res[my_i, mx_i]), float(res[my_i + 1, mx_i])
            den = u - 2.0 * c + d
            if abs(den) > 1e-6:
                dy_f += float(np.clip(0.5 * (u - d) / den, -0.5, 0.5))
        if is_1d:
            proj = dx_f * nx + dy_f * ny
            dx_f, dy_f = proj * nx, proj * ny
        if abs(dx_f) < 0.25 and abs(dy_f) < 0.25 and zero_val >= 0.55:
            dx_f, dy_f = 0.0, 0.0
        elif max_val < zero_val + 0.02 and (abs(dx_f) >= 0.5 or abs(dy_f) >= 0.5):
            continue

        # Splat observation onto compact grid
        gx_s = int(np.clip(round((x0 + wx) * sx_to_s), 0, sw - 1))
        gy_s = int(np.clip(round((y0 + wy) * sy_to_s), 0, sh - 1))
        rad = max(3, int(round(patch_r * 1.25 * max(sx_to_s, sy_to_s))))
        ys0, ys1 = max(0, gy_s - rad), min(sh, gy_s + rad + 1)
        xs0, xs1 = max(0, gx_s - rad), min(sw, gx_s + rad + 1)
        wt = float(max_val)
        fx_obs[ys0:ys1, xs0:xs1] += dx_f * sx_to_s * wt
        fy_obs[ys0:ys1, xs0:xs1] += dy_f * sy_to_s * wt
        w_obs[ys0:ys1, xs0:xs1] += wt
        valid_obs += 1

    if valid_obs == 0:
        return {
            "used": False, "before_mean": before_mean, "before_p80": before_p80,
            "after_mean": before_mean, "after_p80": before_p80, "jacobian_min": 1.0,
        }

    fx_in = np.divide(fx_obs, w_obs, out=np.zeros_like(fx_obs), where=w_obs > 1e-4)
    fy_in = np.divide(fy_obs, w_obs, out=np.zeros_like(fy_obs), where=w_obs > 1e-4)
    cap_s = cap_full * max(sx_to_s, sy_to_s)
    fx_s, fy_s, jmin = _harmonic_carry(
        fx_in, fy_in, w_obs, cap_s, lam=3.0, zero_mask=None, anchor_edges=False,
    )
    if float(np.max(np.hypot(fx_s / max(sx_to_s, 1e-4), fy_s / max(sy_to_s, 1e-4)))) < 0.35:
        return {
            "used": False, "before_mean": before_mean, "before_p80": before_p80,
            "after_mean": before_mean, "after_p80": before_p80, "jacobian_min": 1.0,
        }

    # Verify full-resolution improvement on the ring ROI
    dx_roi = cv2.resize(fx_s, (w, h), interpolation=cv2.INTER_CUBIC)[y0:y1, x0:x1] * (w / float(sw))
    dy_roi = cv2.resize(fy_s, (w, h), interpolation=cv2.INTER_CUBIC)[y0:y1, x0:x1] * (h / float(sh))
    xx_r = np.arange(rw, dtype=np.float32)[None, :]
    yy_r = np.arange(rh, dtype=np.float32)[:, None]
    hd_warped = cv2.remap(
        hd,
        np.clip(xx_r + dx_roi, 0, rw - 1).astype(np.float32),
        np.clip(yy_r + dy_roi, 0, rh - 1).astype(np.float32),
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    d_after_thr = max(8.0, min(d_pk_thr, 0.38 * float(np.max(np.abs(hd_warped[ring_r]))))) if ring_r.any() else d_pk_thr
    d_fine_after = ring_r & (np.abs(hd_warped) >= d_after_thr)
    if int(d_fine_after.sum()) < 16:
        return {
            "used": False, "before_mean": before_mean, "before_p80": before_p80,
            "after_mean": before_mean, "after_p80": before_p80, "jacobian_min": 1.0,
        }
    dd_after = _distance_from(np.abs(hd_warped) >= d_after_thr)
    after_mean = 0.5 * (float(np.mean(dd_after[s_peak])) + float(np.mean(ds_full[d_fine_after])))
    after_p80 = max(float(np.quantile(dd_after[s_peak], 0.80)), float(np.quantile(ds_full[d_fine_after], 0.80)))
    if after_mean < before_mean - 0.25:
        return {
            "used": True, "dx_s": fx_s, "dy_s": fy_s, "jacobian_min": jmin,
            "before_mean": before_mean, "before_p80": before_p80,
            "after_mean": after_mean, "after_p80": after_p80,
        }
    return {
        "used": False, "before_mean": before_mean, "before_p80": before_p80,
        "after_mean": before_mean, "after_p80": before_p80, "jacobian_min": 1.0,
    }


def _apply_scale_shift_map(h: int, w: int, cx: float, cy: float, sx: float, sy: float, tx: float, ty: float):
    """Inverse lookup `(map_x, map_y)` so `output[y, x] = input[map_y, map_x]` applies scale `(sx, sy)`
    around `(cx, cy)` followed by shift `(tx, ty)`."""
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    map_x = (x - tx - cx) / max(sx, 1e-4) + cx
    map_y = (y - ty - cy) / max(sy, 1e-4) + cy
    return np.broadcast_to(map_x, (h, w)).astype(np.float32), np.broadcast_to(map_y, (h, w)).astype(np.float32)


def _jacobian_min(fx: np.ndarray, fy: np.ndarray) -> float:
    """Minimum Jacobian determinant of `(x + fx, y + fy)` so warps never fold or buckle."""
    fx_f = fx.astype(np.float32, copy=False)
    fy_f = fy.astype(np.float32, copy=False)
    if fx_f.shape[0] < 2 or fx_f.shape[1] < 2:
        return 1.0
    dfx_dx = fx_f[:-1, 1:] - fx_f[:-1, :-1]
    dfx_dy = fx_f[1:, :-1] - fx_f[:-1, :-1]
    dfy_dx = fy_f[:-1, 1:] - fy_f[:-1, :-1]
    dfy_dy = fy_f[1:, :-1] - fy_f[:-1, :-1]
    det = (1.0 + dfx_dx) * (1.0 + dfy_dy) - dfx_dy * dfy_dx
    return float(det.min()) if det.size else 1.0


def _harmonic_carry(
    fx: np.ndarray,
    fy: np.ndarray,
    weight: np.ndarray,
    cap: float,
    *,
    grid_limit: int = 160,
    lam: float = 0.12,
    zero_mask: np.ndarray | None = None,
    anchor_edges: bool = True,
):
    """Solve `(L + diag(lam * w + z)) u = (lam * w) * u_obs` on a compact grid and upsample smoothly.

    Locks onto measured border shifts where `weight > 0`, solves the exact discrete Laplace
    equation (`L u = 0`) everywhere inside `exclude` (zero overshoot, zero inward buckling),
    and anchors `u = 0` on `zero_mask` (a short way outside the ring and at canvas edges) so
    the bend stays strictly local. If the Jacobian determinant dips below 0.55, increases stiffness.
    """
    sh, sw = fx.shape[:2]
    scale = min(1.0, grid_limit / float(max(sh, sw)))
    gh = max(16, int(round(sh * scale)))
    gw = max(16, int(round(sw * scale)))
    w_peak = float(weight.max()) if weight.size else 0.0
    if w_peak <= 1e-6:
        z = np.zeros((sh, sw), dtype=np.float32)
        return z, z, 1.0

    wn = (weight / w_peak).astype(np.float32)
    wg = cv2.resize(wn, (gw, gh), interpolation=cv2.INTER_AREA)
    w_fx = cv2.resize(fx * wn, (gw, gh), interpolation=cv2.INTER_AREA)
    w_fy = cv2.resize(fy * wn, (gw, gh), interpolation=cv2.INTER_AREA)
    fgx = np.divide(w_fx, wg, out=np.zeros_like(wg), where=wg > 1e-4) * (gw / float(sw))
    fgy = np.divide(w_fy, wg, out=np.zeros_like(wg), where=wg > 1e-4) * (gh / float(sh))

    # Build zero-displacement outer anchor (always includes canvas boundary + optional far region)
    zg = np.zeros((gh, gw), dtype=np.float64)
    if zero_mask is not None:
        zm_g = cv2.resize(zero_mask.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
        zg[zm_g & (wg <= 1e-3)] = 1.0
    if anchor_edges:
        # Canvas edges anchor to 0 unless directly supported by weight (and final edge taper handles edge-touching targets)
        zg[0, :] = np.where(wg[0, :] <= 1e-3, 1.0, zg[0, :])
        zg[-1, :] = np.where(wg[-1, :] <= 1e-3, 1.0, zg[-1, :])
        zg[:, 0] = np.where(wg[:, 0] <= 1e-3, 1.0, zg[:, 0])
        zg[:, -1] = np.where(wg[:, -1] <= 1e-3, 1.0, zg[:, -1])

    n = gh * gw
    idx = np.arange(n, dtype=np.int32).reshape(gh, gw)
    h_a = idx[:, :-1].ravel()
    h_b = idx[:, 1:].ravel()
    v_a = idx[:-1, :].ravel()
    v_b = idx[1:, :].ravel()
    rows = np.concatenate([h_a, h_b, v_a, v_b])
    cols = np.concatenate([h_b, h_a, v_b, v_a])
    deg = np.bincount(rows, minlength=n).astype(np.float64)
    w_flat = wg.ravel().astype(np.float64)
    z_flat = zg.ravel()
    bx_base = (w_flat * fgx.ravel().astype(np.float64))
    by_base = (w_flat * fgy.ravel().astype(np.float64))

    off_vals = np.full(rows.shape[0], -1.0, dtype=np.float64)
    diag_idx = np.arange(n, dtype=np.int32)

    best_fx = np.zeros((sh, sw), dtype=np.float32)
    best_fy = np.zeros((sh, sw), dtype=np.float32)
    best_jmin = 1.0

    for stiff in (lam, lam * 0.35, lam * 0.12):
        # Strong zero anchor on zero_mask pulls far-away displacement cleanly to 0
        diag_vals = deg + stiff * w_flat + 2.0 * z_flat + 1e-5
        mat = sparse.csc_matrix(
            (np.concatenate([off_vals, diag_vals]), (np.concatenate([rows, diag_idx]), np.concatenate([cols, diag_idx]))),
            shape=(n, n),
        )
        lu = splu(mat)
        ux = lu.solve(stiff * bx_base).reshape(gh, gw).astype(np.float32) * (sw / float(gw))
        uy = lu.solve(stiff * by_base).reshape(gh, gw).astype(np.float32) * (sh / float(gh))
        ux_s = np.clip(cv2.resize(ux, (sw, sh), interpolation=cv2.INTER_CUBIC), -cap, cap).astype(np.float32)
        uy_s = np.clip(cv2.resize(uy, (sw, sh), interpolation=cv2.INTER_CUBIC), -cap, cap).astype(np.float32)
        jmin = _jacobian_min(ux_s, uy_s)
        best_fx, best_fy, best_jmin = ux_s, uy_s, jmin
        if jmin >= 0.55:
            break

    if best_jmin < 0.55:
        damp = max(0.0, min(1.0, 0.45 / max(1e-4, 1.0 - best_jmin)))
        best_fx = (best_fx * damp).astype(np.float32)
        best_fy = (best_fy * damp).astype(np.float32)
        best_jmin = _jacobian_min(best_fx, best_fy)

    return best_fx, best_fy, best_jmin


def _phase_corr_tile(a, b):
    """Sub-pixel phase correlation shift `(dy, dx, snr)` moving `a` onto `b` (positive = `b` shifted right/down)."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    fa = np.fft.rfft2((a - float(a.mean())) * win)
    fb = np.fft.rfft2((b - float(b.mean())) * win)
    xcorr = fa.conj() * fb
    mag = np.abs(xcorr)
    xcorr /= mag + 1e-3 * float(mag.max()) + 1e-6
    corr = np.fft.irfft2(xcorr, a.shape)
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = float(corr[iy, ix])
    snr = peak / (float(corr.std()) + 1e-9)

    def _sub(m, c0, p):
        d = m - 2.0 * c0 + p
        return 0.0 if abs(d) < 1e-12 else float(np.clip(0.5 * (m - p) / d, -0.5, 0.5))

    y = float(iy) + _sub(float(corr[(iy - 1) % h, ix]), peak, float(corr[(iy + 1) % h, ix]))
    x = float(ix) + _sub(float(corr[iy, (ix - 1) % w]), peak, float(corr[iy, (ix + 1) % w]))
    if y > h / 2.0:
        y -= h
    if x > w / 2.0:
        x -= w
    return y, x, snr


def _fit_whole_draft_scale_shift(src_arr, dft_rgb, excl_m, *, max_scale_delta: float = 0.06):
    """Measure anisotropic whole-draft `(a_x, b_x, a_y, b_y)` on unchanged tiles via phase correlation + IRLS.

    Here `map_x(x) = (1 + a_x) * x + b_x` and `map_y(y) = (1 + a_y) * y + b_y` map `source` pixel
    coordinates into `draft` coordinates, so `draft_scale_x = 1 + a_x` (> 1 means draft came back larger).
    Returns a dict with fit stats, or `None` when not enough agreeing tiles exist.
    """
    h, w = src_arr.shape[:2]
    gs = cv2.cvtColor(src_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gd = cv2.cvtColor(dft_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    tile = min(192, max(64, (min(h, w) // 4) & ~1))
    if h < tile or w < tile:
        return None
    step = max(24, tile // 3)
    max_shift = max(28.0, float(max_scale_delta) * max(h, w))

    # Build grid covering the whole canvas cleanly (including the right/bottom margins)
    ys = list(range(0, h - tile + 1, step))
    if ys[-1] != h - tile:
        ys.append(h - tile)
    xs = list(range(0, w - tile + 1, step))
    if xs[-1] != w - tile:
        xs.append(w - tile)

    raw_obs = []
    for y0 in ys:
        for x0 in xs:
            if excl_m is not None and excl_m[y0:y0 + tile, x0:x0 + tile].mean() > 0.12:
                continue
            sa = gs[y0:y0 + tile, x0:x0 + tile]
            sb = gd[y0:y0 + tile, x0:x0 + tile]
            if float(sa.std()) < 8.0 or float(sb.std()) < 8.0:
                continue
            gx_std = float(cv2.Sobel(sa, cv2.CV_32F, 1, 0, ksize=3, scale=0.25).std())
            gy_std = float(cv2.Sobel(sa, cv2.CV_32F, 0, 1, ksize=3, scale=0.25).std())
            dy, dx, snr = _phase_corr_tile(sa, sb)
            if snr < 8.0 or abs(dy) > max_shift or abs(dx) > max_shift:
                continue
            # Verify shifted tile actually agrees with source (rejects tiles from changed half of picture)
            ix, iy = int(round(dx)), int(round(dy))
            sy0 = max(0, -iy)
            sy1 = min(tile, tile - iy)
            sx0 = max(0, -ix)
            sx1 = min(tile, tile - ix)
            if (sy1 - sy0) < tile // 2 or (sx1 - sx0) < tile // 2:
                continue
            p_a = sa[sy0:sy1, sx0:sx1]
            p_b = sb[sy0 + iy:sy1 + iy, sx0 + ix:sx1 + ix]
            pa_z = p_a - float(p_a.mean())
            pb_z = p_b - float(p_b.mean())
            den = math.sqrt(float(np.sum(pa_z * pa_z, dtype=np.float64) * np.sum(pb_z * pb_z, dtype=np.float64)))
            zncc = float(np.sum(pa_z * pb_z, dtype=np.float64) / den) if den > 1e-6 else 0.0
            if zncc < 0.55:
                continue
            raw_obs.append((x0 + tile * 0.5, y0 + tile * 0.5, dx, dy, snr, gx_std, gy_std))

    if len(raw_obs) < 5:
        return None
    strong_obs = [o for o in raw_obs if o[4] >= 11.0]
    obs = strong_obs if len(strong_obs) >= 6 else raw_obs
    # Aperture filter: only tiles with real gradient along an axis constrain shift along that axis
    obs_x = [o for o in obs if o[5] >= max(2.0, 0.15 * o[6])]
    obs_y = [o for o in obs if o[6] >= max(2.0, 0.15 * o[5])]
    if len(obs_x) < 4:
        obs_x = [o for o in raw_obs if o[5] >= max(2.0, 0.15 * o[6])]
    if len(obs_y) < 4:
        obs_y = [o for o in raw_obs if o[6] >= max(2.0, 0.15 * o[5])]

    def _fit_axis(coords, vals, span_total):
        p = np.asarray(coords, dtype=np.float64)
        v = np.asarray(vals, dtype=np.float64)
        keep = np.ones(len(p), dtype=bool)
        for _ in range(6):
            if int(keep.sum()) < 4:
                return None
            # Check spatial span of kept tiles: need wide coverage to fit a slope safely
            p_span = float(p[keep].max() - p[keep].min())
            if p_span >= max(float(tile), 0.30 * float(span_total)) and int(keep.sum()) >= 5:
                slope, intercept = np.polyfit(p[keep], v[keep], 1)
            else:
                slope, intercept = 0.0, float(np.median(v[keep]))
            resid = np.abs(slope * p + intercept - v)
            lim = max(1.0, 2.0 * float(np.median(resid[keep])))
            new_keep = resid < lim
            if int(new_keep.sum()) < 4:
                break
            keep = new_keep
        p_span = float(p[keep].max() - p[keep].min())
        if p_span >= max(float(tile), 0.30 * float(span_total)) and int(keep.sum()) >= 5:
            slope, intercept = np.polyfit(p[keep], v[keep], 1)
        else:
            slope, intercept = 0.0, float(np.median(v[keep]))
        resid = np.abs(slope * p + intercept - v)
        med_r = float(np.median(resid[keep]))
        if abs(slope) > max_scale_delta or med_r > 2.0:
            return None
        return float(slope), float(intercept), med_r, int(keep.sum())

    fx = _fit_axis([o[0] for o in obs_x], [o[2] for o in obs_x], w) if len(obs_x) >= 4 else None
    fy = _fit_axis([o[1] for o in obs_y], [o[3] for o in obs_y], h) if len(obs_y) >= 4 else None
    if fx is None and fy is None:
        return None
    # Allow independent per-axis fitting (e.g. horizontal brick wall constrains Y cleanly even when X is 1D-ambiguous)
    a_x, b_x, rx_med, nx = fx if fx is not None else (0.0, 0.0, 0.0, 0)
    a_y, b_y, ry_med, ny = fy if fy is not None else (0.0, 0.0, 0.0, 0)
    inliers_n = min(nx, ny) if (fx is not None and fy is not None) else max(nx, ny)
    resid_med = max(rx_med, ry_med)

    # Snap negligible sub-pixel noise on an axis back to exact identity
    cx, cy = w * 0.5, h * 0.5
    if abs(a_x) < 0.0006 and abs(a_x * cx + b_x) < 0.25:
        a_x, b_x = 0.0, 0.0
    if abs(a_y) < 0.0006 and abs(a_y * cy + b_y) < 0.25:
        a_y, b_y = 0.0, 0.0

    tx_c = a_x * cx + b_x
    ty_c = a_y * cy + b_y
    moved = bool(
        abs(a_x) >= 0.0006 or abs(a_y) >= 0.0006 or abs(tx_c) >= 0.30 or abs(ty_c) >= 0.30
    )
    return {
        "moved": moved,
        "a_x": a_x,
        "b_x": b_x,
        "a_y": a_y,
        "b_y": b_y,
        "tx_center": tx_c,
        "ty_center": ty_c,
        "residual_px": round(resid_med, 3),
        "inliers": inliers_n,
    }


def align_thing(
    source,
    draft,
    *,
    mask=None,
    exclude=None,
    ground=None,
    extra=None,
    max_scale_delta: float = 0.35,
    max_shift_frac: float = 0.25,
    local: bool = True,
    max_local_px: float | None = None,
    ring_width: float | None = None,
    pixel_art: bool | None = None,
    whole_draft: bool = False,
    return_map: bool = False,
):
    """Lay a draft back onto `source` by shared lines — for one thing OR the ground ring around a place.

    Works for:
    - A single thing isolated on a plain ground (pure black, pure white, magenta, green — `ground`
      auto-detected from border or passed explicitly as `'black'`, `'white'`, or `(r, g, b)`).
    - A whole-thing emptied draft (cover peeled off — pass `mask` for visible parts of the thing
      and `exclude` for the covered zone, with `ground=False`).
    - The ground ring around a removed/filled place (`ground=False`, `exclude` = the changed place,
      `mask` = the surrounding ring or omitted with `ring_width` to build it automatically): finds
      local drift place by place where both show the same thing, carries it smoothly (harmonically)
      inwards across `exclude` without buckling, and skips bending with `ring_nothing_in_common=True`
      when the ring shares nothing with `source`.
    - `pixel_art` (optional bool): overrides grid-based `detect_fill_style`; true pixel rasters stay
      on their grid with nearest-neighbor from the first resize onward.

    Returns:
        `(aligned_draft, facts)` — or `(aligned_draft, aligned_extras, facts)` if `extra` is given.
        `aligned_draft` preserves `draft`'s input type (PIL Image or ndarray).
        With `return_map`, append the inverse map, or None for an unchanged draft.
    """
    from scipy.optimize import minimize

    def finish(image, facts, extras=None, mapping=None):
        result = (image, facts) if extras is None else (image, extras, facts)
        return (*result, mapping) if return_map else result

    draft_is_pil = isinstance(draft, Image.Image)
    src_arr = np.asarray(source.convert("RGB"), dtype=np.uint8) if isinstance(source, Image.Image) else np.asarray(source, dtype=np.uint8)[..., :3]
    h, w = src_arr.shape[:2]
    if draft_is_pil:
        dft_raw = np.asarray(draft.convert("RGBA" if draft.mode == "RGBA" else "RGB"), dtype=np.uint8)
    else:
        dft_raw = np.asarray(draft, dtype=np.uint8)

    is_plain_pre, _, _ = _detect_plain_ground(dft_raw[..., :3], ground=ground)
    is_pixel_art = (not is_plain_pre) and _detect_pixel_art(src_arr, pixel_art=pixel_art)
    if dft_raw.shape[:2] != (h, w):
        dft_raw = cv2.resize(dft_raw, (w, h), interpolation=cv2.INTER_NEAREST if is_pixel_art else cv2.INTER_LANCZOS4)
    dft_rgb = dft_raw[..., :3]

    mask_m = _mask(mask, (h, w)) if mask is not None else None
    excl_m = _mask(exclude, (h, w)) if exclude is not None else np.zeros((h, w), dtype=bool)
    is_plain, bg_rgb, fg_full = _detect_plain_ground(dft_rgb, ground=ground)
    if is_plain:
        is_pixel_art = False

    # Fast exact-match guard: an unchanged draft stays equal to the pixel (zero resampling).
    if (not is_plain) and np.array_equal(src_arr, dft_rgb):
        untouched = Image.fromarray(dft_raw) if draft_is_pil else dft_raw.copy()
        facts = {
            "plain_ground_detected": False,
            "ground_rgb": None,
            "used_global": False,
            "used_local": False,
            "ring_nothing_in_common": False,
            "pixel_art_protected": bool(is_pixel_art),
            "jacobian_min": 1.0,
            "scale_xy": [1.0, 1.0],
            "draft_scale_x": 1.0,
            "draft_scale_y": 1.0,
            "shift_xy_px": [0.0, 0.0],
            "local_warp_p90_px": 0.0,
            "local_warp_max_px": 0.0,
            "edge_offset_before_px": 0.0,
            "edge_offset_after_px": 0.0,
            "edge_offset_p80_before_px": 0.0,
            "edge_offset_p80_after_px": 0.0,
            "line_corr_before": 1.0,
            "line_corr_after": 1.0,
        }
        if extra is not None:
            return finish(untouched, facts, [item.copy() for item in extra])
        return finish(untouched, facts)

    # Whole-draft anisotropic size + shift measured strictly on unchanged pixels before anything else.
    if whole_draft and (not is_plain) and (not is_pixel_art):
        fit = _fit_whole_draft_scale_shift(src_arr, dft_rgb, excl_m if excl_m.any() else None, max_scale_delta=min(max_scale_delta, 0.08))
        if fit is not None:
            a_x, b_x, a_y, b_y = fit["a_x"], fit["b_x"], fit["a_y"], fit["b_y"]
            if not fit["moved"]:
                untouched = Image.fromarray(dft_raw) if draft_is_pil else dft_raw.copy()
                facts = {
                    "plain_ground_detected": False, "ground_rgb": None,
                    "used_global": False, "used_local": False, "ring_nothing_in_common": False,
                    "pixel_art_protected": False, "jacobian_min": 1.0,
                    "scale_xy": [1.0, 1.0],
                    "draft_scale_x": round(1.0 + a_x, 5), "draft_scale_y": round(1.0 + a_y, 5),
                    "shift_xy_px": [round(-fit["tx_center"], 3), round(-fit["ty_center"], 3)],
                    "whole_draft_inliers": int(fit["inliers"]),
                    "whole_draft_residual_px": float(fit["residual_px"]),
                    "local_warp_p90_px": 0.0, "local_warp_max_px": 0.0,
                    "edge_offset_before_px": "not measured", "edge_offset_after_px": "not measured",
                    "edge_offset_p80_before_px": "not measured", "edge_offset_p80_after_px": "not measured",
                    "line_corr_before": 0.0, "line_corr_after": 0.0,
                }
                if extra is not None:
                    return finish(untouched, facts, [item.copy() for item in extra])
                return finish(untouched, facts)
            xx_w = np.arange(w, dtype=np.float32)[None, :]
            yy_w = np.arange(h, dtype=np.float32)[:, None]
            mx_w = np.broadcast_to(((1.0 + a_x) * xx_w + b_x).astype(np.float32), (h, w))
            my_w = np.broadcast_to(((1.0 + a_y) * yy_w + b_y).astype(np.float32), (h, w))
            warped_w = cv2.remap(dft_raw, mx_w, my_w, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            # Verify high-pass residual on unchanged areas strictly improves before accepting
            ref_w = ~excl_m if excl_m.any() else np.ones((h, w), dtype=bool)
            s_v = _small(cv2.cvtColor(src_arr, cv2.COLOR_RGB2GRAY), 512).astype(np.float32)
            d0_v = _small(cv2.cvtColor(dft_rgb, cv2.COLOR_RGB2GRAY), 512).astype(np.float32)
            d1_v = _small(cv2.cvtColor(warped_w[..., :3], cv2.COLOR_RGB2GRAY), 512).astype(np.float32)
            r_v = _small(ref_w.astype(np.uint8), 512, cv2.INTER_NEAREST) > 0
            hs_v = s_v - cv2.GaussianBlur(s_v, (0, 0), 3.0)
            hd0_v = d0_v - cv2.GaussianBlur(d0_v, (0, 0), 3.0)
            hd1_v = d1_v - cv2.GaussianBlur(d1_v, (0, 0), 3.0)
            # Evaluate on agreeing inliers (lowest 60% residual so changed half never skews check)
            err0_map = np.abs(hs_v - hd0_v)
            err1_map = np.abs(hs_v - hd1_v)
            ev_v = r_v & (np.minimum(err0_map, err1_map) <= max(12.0, float(np.quantile(np.minimum(err0_map, err1_map)[r_v], 0.65))))
            e0 = float(err0_map[ev_v].mean()) if ev_v.any() else 0.0
            e1 = float(err1_map[ev_v].mean()) if ev_v.any() else 0.0
            accept_w = bool(e0 > 0.15 and e1 < e0 * 0.96)
            out_arr_w = warped_w if accept_w else dft_raw.copy()
            out_im_w = Image.fromarray(out_arr_w) if draft_is_pil else out_arr_w
            facts = {
                "plain_ground_detected": False, "ground_rgb": None,
                "used_global": accept_w, "used_local": False, "ring_nothing_in_common": False,
                "pixel_art_protected": False, "jacobian_min": round(float((1.0 + a_x) * (1.0 + a_y)), 4) if accept_w else 1.0,
                "scale_xy": [round(1.0 / (1.0 + a_x), 5), round(1.0 / (1.0 + a_y), 5)] if accept_w else [1.0, 1.0],
                "draft_scale_x": round(1.0 + a_x, 5), "draft_scale_y": round(1.0 + a_y, 5),
                "shift_xy_px": [round(-fit["tx_center"], 3), round(-fit["ty_center"], 3)] if accept_w else [0.0, 0.0],
                "whole_draft_inliers": int(fit["inliers"]),
                "whole_draft_residual_px": float(fit["residual_px"]),
                "local_warp_p90_px": 0.0, "local_warp_max_px": 0.0,
                "edge_offset_before_px": "not measured", "edge_offset_after_px": "not measured",
                "edge_offset_p80_before_px": "not measured", "edge_offset_p80_after_px": "not measured",
                "line_corr_before": 0.0, "line_corr_after": 0.0,
            }
            mapping = (mx_w, my_w) if accept_w else None
            if extra is not None:
                out_extras = []
                for item in extra:
                    if not accept_w:
                        out_extras.append(item.copy())
                    elif isinstance(item, Image.Image):
                        ia = np.asarray(item.resize((w, h), Image.Resampling.NEAREST) if item.size != (w, h) else item)
                        out_extras.append(Image.fromarray(cv2.remap(ia, mx_w, my_w, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101), mode=item.mode))
                    else:
                        ia = np.asarray(item)
                        out_extras.append(cv2.remap(ia, mx_w, my_w, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101))
                return finish(out_im_w, facts, out_extras, mapping)
            return finish(out_im_w, facts, mapping=mapping)

    if not is_plain and mask_m is None and excl_m.any() and ring_width is not None:
        r_dist = _distance_from(excl_m)
        mask_m = (r_dist > 2.0) & (r_dist <= float(ring_width))

    work_lim = 512
    ratio = max(h, w) / float(min(max(h, w), work_lim))
    src_s = _small(src_arr, work_lim)
    dft_s = _small(dft_rgb, work_lim)
    sh, sw = src_s.shape[:2]
    fg_s_raw = _small(fg_full.astype(np.uint8), work_lim, cv2.INTER_NEAREST) > 0
    excl_s = _small(excl_m.astype(np.uint8), work_lim, cv2.INTER_NEAREST) > 0
    mask_s = _small(mask_m.astype(np.uint8), work_lim, cv2.INTER_NEAREST) > 0 if mask_m is not None else None

    if is_plain:
        fg_s = cv2.dilate(fg_s_raw.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    elif mask_s is not None and mask_s.any():
        fg_s = mask_s & (~excl_s)
    else:
        fg_s = ~excl_s

    e_src = _thing_line_map(src_s, sigma=1.0)
    e_dft = _thing_line_map(dft_s, sigma=1.0)
    hp_src = None
    if is_plain:
        eval_ref = (mask_s & (~excl_s)) if (mask_s is not None and (mask_s & (~excl_s)).any()) else fg_s
        s_scale = max(8.0, float(np.quantile(e_src[eval_ref], 0.90)) if eval_ref.any() else 20.0)
        d_scale = max(8.0, float(np.quantile(e_dft[fg_s], 0.90)) if fg_s.any() else 20.0)
        feat_src = np.tanh(e_src / s_scale).astype(np.float32)
        feat_dft = np.where(fg_s, np.tanh(e_dft / d_scale), 0.0).astype(np.float32)
    else:
        g_src = cv2.cvtColor(src_s, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_dft = cv2.cvtColor(dft_s, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hp_src = g_src - cv2.GaussianBlur(g_src, (0, 0), 3.0)
        hp_dft = g_dft - cv2.GaussianBlur(g_dft, (0, 0), 3.0)
        eval_ref = (mask_s & (~excl_s)) if (mask_s is not None and (mask_s & (~excl_s)).any()) else (~excl_s)
        sc_hp = max(5.0, float(np.quantile(np.abs(hp_src[eval_ref]), 0.90)) if eval_ref.any() else 15.0)
        feat_src = np.tanh(hp_src / sc_hp).astype(np.float32)
        feat_dft = np.tanh(hp_dft / sc_hp).astype(np.float32)

    if mask_s is not None and (mask_s & (~excl_s)).any():
        src_eval = mask_s & (~excl_s)
        ys_m, xs_m = np.nonzero(src_eval)
        span_m = max(16, int(max(ys_m.max() - ys_m.min(), xs_m.max() - xs_m.min())))
    else:
        src_eval = fg_s & (~excl_s)
        ys_m, xs_m = np.nonzero(src_eval)
        span_m = max(16, int(max(ys_m.max() - ys_m.min(), xs_m.max() - xs_m.min()))) if ys_m.size else max(sh, sw)

    # Guard out the target object's own rim from compact ring-evidence & offset checks so the
    # excluded object boundary in `source` never fakes ring evidence on large canvases.
    excl_rim_s = (
        cv2.dilate(excl_s.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        if excl_s.any()
        else excl_s
    )
    ev_mask = (src_eval & ~excl_rim_s) if (not is_plain and int((src_eval & ~excl_rim_s).sum()) >= 64) else src_eval

    # Ring without structural evidence on compact copy: on large canvases (> work_lim),
    # inspect the ring at FULL resolution so fine 1-px lines are never lost to downsampling.
    no_evidence = False
    fine_fullres = None
    if not is_plain:
        s_edges_ev = int(np.count_nonzero(ev_mask & (e_src >= 6.0)))
        d_edges_ev = int(np.count_nonzero(ev_mask & (e_dft >= 6.0)))
        hp_std_ev = float(np.std(hp_src[ev_mask])) if (hp_src is not None and ev_mask.any()) else 0.0
        if int(ev_mask.sum()) < 64 or s_edges_ev < 32 or d_edges_ev < 32 or hp_std_ev < 1.5:
            no_evidence = True

    active_s_pre = (excl_s | src_eval) if (not is_plain and (excl_s.any() or mask_s is not None)) else None
    taper_s_pre = max(12.0, min(48.0, 0.08 * max(sh, sw)))
    zero_anchor_pre = (_distance_from(active_s_pre) > taper_s_pre) if (active_s_pre is not None and active_s_pre.any() and not active_s_pre.all()) else None

    if no_evidence and (not is_plain) and (not is_pixel_art) and local and max(h, w) > work_lim:
        ring_full = (mask_m & ~excl_m) if mask_m is not None else (~excl_m)
        cap_full = float(max_local_px) if max_local_px is not None else max(12.0, min(28.0, min(h, w) * 0.025))
        fine_fullres = _fullres_fine_ring_bend(src_arr, dft_rgb, ring_full, excl_m, cap_full, sh, sw, zero_anchor_pre)
        if fine_fullres is not None:
            no_evidence = False

    if no_evidence:
        pil_resamp = Image.Resampling.NEAREST if is_pixel_art else Image.Resampling.LANCZOS
        untouched = (
            draft.resize((w, h), pil_resamp)
            if draft_is_pil and draft.size != (w, h)
            else (Image.fromarray(dft_raw) if draft_is_pil else dft_raw.copy())
        )
        facts = {
            "plain_ground_detected": False,
            "ground_rgb": None,
            "used_global": False,
            "used_local": False,
            "ring_nothing_in_common": True,
            "ring_no_evidence": True,
            "pixel_art_protected": bool(is_pixel_art),
            "jacobian_min": 1.0,
            "scale_xy": [1.0, 1.0],
            "shift_xy_px": [0.0, 0.0],
            "local_warp_p90_px": 0.0,
            "local_warp_max_px": 0.0,
            "edge_offset_before_px": "not measured",
            "edge_offset_after_px": "not measured",
            "edge_offset_p80_before_px": "not measured",
            "edge_offset_p80_after_px": "not measured",
            "line_corr_before": 0.0,
            "line_corr_after": 0.0,
        }
        if extra is not None:
            out_extras = [
                (item.resize((w, h), pil_resamp) if isinstance(item, Image.Image) and item.size != (w, h) else item.copy())
                for item in extra
            ]
            return finish(untouched, facts, out_extras)
        return finish(untouched, facts)

    if fine_fullres is not None:
        # Fine-line full-resolution path handled directly without losing thin lines to compact downsampling
        sx, sy, tx_s, ty_s = 1.0, 1.0, 0.0, 0.0
        cx_s, cy_s = sw / 2.0, sh / 2.0
        used_global = False
        used_local = bool(fine_fullres["used"])
        ring_nothing_in_common = False
        dx_loc_s = fine_fullres.get("dx_s")
        dy_loc_s = fine_fullres.get("dy_s")
        mx_g, my_g = _apply_scale_shift_map(sh, sw, cx_s, cy_s, 1.0, 1.0, 0.0, 0.0)
        jacobian_min = float(fine_fullres.get("jacobian_min", 1.0))
        med_before_s = fine_fullres["before_mean"] / ratio
        p80_before_s = fine_fullres["before_p80"] / ratio
        med_after_s = fine_fullres["after_mean"] / ratio
        p80_after_s = fine_fullres["after_p80"] / ratio
        corr_before = 0.0
        corr_after = 0.0
        active_s = active_s_pre
        taper_s = taper_s_pre
    else:
        if fg_s.any():
            py, px = np.nonzero(fg_s)
            cx_s, cy_s = float(px.mean()), float(py.mean())
        else:
            cx_s, cy_s = sw / 2.0, sh / 2.0

        med_before_s, p80_before_s, corr_before = _edge_offset_stats(e_src, e_dft, src_eval)

        starts = [(1.0, 1.0, 0.0, 0.0)]
        if is_plain and mask_s is not None and mask_s.any() and fg_s_raw.any():
            dy, dx = np.nonzero(fg_s_raw)
            my, mx = np.nonzero(mask_s)
            dw, dh = max(4.0, float(dx.max() - dx.min() + 1)), max(4.0, float(dy.max() - dy.min() + 1))
            mw, mh = max(4.0, float(mx.max() - mx.min() + 1)), max(4.0, float(my.max() - my.min() + 1))
            sx_bb = float(np.clip(mw / dw, 1.0 - max_scale_delta, 1.0 + max_scale_delta))
            sy_bb = float(np.clip(mh / dh, 1.0 - max_scale_delta, 1.0 + max_scale_delta))
            s_iso = float(np.clip(0.5 * (sx_bb + sy_bb), 1.0 - max_scale_delta, 1.0 + max_scale_delta))
            dcx, dcy = 0.5 * (float(dx.min()) + float(dx.max())), 0.5 * (float(dy.min()) + float(dy.max()))
            mcx, mcy = 0.5 * (float(mx.min()) + float(mx.max())), 0.5 * (float(my.min()) + float(my.max()))
            tx_bb = mcx - ((dcx - cx_s) * sx_bb + cx_s)
            ty_bb = mcy - ((dcy - cy_s) * sy_bb + cy_s)
            tx_iso = mcx - ((dcx - cx_s) * s_iso + cx_s)
            ty_iso = mcy - ((dcy - cy_s) * s_iso + cy_s)
            starts.append((sx_bb, sy_bb, tx_bb, ty_bb))
            starts.append((s_iso, s_iso, tx_iso, ty_iso))
            ty_top = float(my.min()) - ((float(dy.min()) - cy_s) * s_iso + cy_s)
            starts.append((s_iso, s_iso, tx_iso, ty_top))

        max_shift_s = max(8.0, float(max_shift_frac * max(sh, sw)))
        eff_scale_lim = max_scale_delta if is_plain else min(max_scale_delta, 0.08)
        eff_shift_lim = max_shift_s if is_plain else min(max_shift_s, max(6.0, 0.06 * max(sh, sw)))
        eff_aniso_lim = min(0.18, eff_scale_lim) if is_plain else min(0.06 if whole_draft else 0.03, eff_scale_lim)

        fs_c = cv2.GaussianBlur(feat_src, (0, 0), 2.5)
        fd_c = cv2.GaussianBlur(feat_dft, (0, 0), 2.5)
        fs_f = cv2.GaussianBlur(feat_src, (0, 0), 1.0)
        fd_f = cv2.GaussianBlur(feat_dft, (0, 0), 1.0)
        fg_f = fg_s.astype(np.float32)

        ker_ev = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        src_eval_coarse = (cv2.dilate(src_eval.astype(np.uint8), ker_ev) > 0) & (~excl_s)

        score_bmode = cv2.BORDER_CONSTANT if is_plain else cv2.BORDER_REFLECT_101

        def _score_params(params, f_s, f_d, eval_reg):
            sx, sy, tx, ty = (float(v) for v in params)
            if (abs(sx - 1.0) > eff_scale_lim + 1e-3 or abs(sy - 1.0) > eff_scale_lim + 1e-3
                    or abs(sx - sy) > eff_aniso_lim + 1e-3
                    or abs(tx) > eff_shift_lim + 1e-3 or abs(ty) > eff_shift_lim + 1e-3):
                return -2.0
            mx, my = _apply_scale_shift_map(sh, sw, cx_s, cy_s, sx, sy, tx, ty)
            w_d = cv2.remap(f_d, mx, my, cv2.INTER_LINEAR, borderMode=score_bmode, borderValue=0.0)
            z = _zncc_fixed(f_s, w_d, eval_reg)
            if is_plain and mask_s is not None and mask_s.any():
                w_fg = cv2.remap(fg_f, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.5
                inter = float((w_fg & mask_s).sum())
                union = float((w_fg | mask_s).sum())
                iou = inter / max(1.0, union)
                return z + 0.35 * iou
            return z

        # Downsample coarse Stage 1 search to <= 256 px so grid search + Powell take ~1s instead of 10s
        c_lim = 256
        c_scale = min(1.0, c_lim / float(max(sh, sw)))
        ch, cw = max(16, int(round(sh * c_scale))), max(16, int(round(sw * c_scale)))
        sx_c, sy_c = cw / float(sw), ch / float(sh)
        cx_c, cy_c = cx_s * sx_c, cy_s * sy_c
        fs_c2 = cv2.resize(fs_c, (cw, ch), interpolation=cv2.INTER_AREA)
        fd_c2 = cv2.resize(fd_c, (cw, ch), interpolation=cv2.INTER_AREA)
        ev_c2 = cv2.resize(src_eval_coarse.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
        fg_c2 = cv2.resize(fg_f, (cw, ch), interpolation=cv2.INTER_NEAREST)
        mk_c2 = cv2.resize(mask_s.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0 if (is_plain and mask_s is not None and mask_s.any()) else None

        def _score_coarse(params):
            sx, sy, tx, ty = (float(v) for v in params)
            if (abs(sx - 1.0) > eff_scale_lim + 1e-3 or abs(sy - 1.0) > eff_scale_lim + 1e-3
                    or abs(sx - sy) > eff_aniso_lim + 1e-3
                    or abs(tx) > eff_shift_lim + 1e-3 or abs(ty) > eff_shift_lim + 1e-3):
                return -2.0
            mx, my = _apply_scale_shift_map(ch, cw, cx_c, cy_c, sx, sy, tx * sx_c, ty * sy_c)
            w_d = cv2.remap(fd_c2, mx, my, cv2.INTER_LINEAR, borderMode=score_bmode, borderValue=0.0)
            z = _zncc_fixed(fs_c2, w_d, ev_c2)
            if mk_c2 is not None:
                w_fg = cv2.remap(fg_c2, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.5
                inter = float((w_fg & mk_c2).sum())
                union = float((w_fg | mk_c2).sum())
                return z + 0.35 * (inter / max(1.0, union))
            return z

        best_p = (1.0, 1.0, 0.0, 0.0)
        best_sc = _score_coarse(best_p)
        for st in starts:
            sc = _score_coarse(st)
            if sc > best_sc:
                best_sc, best_p = sc, st

        anchors = [best_p]
        if best_p != (1.0, 1.0, 0.0, 0.0):
            anchors.append((1.0, 1.0, 0.0, 0.0))
        step_t = max(3.0, round(0.025 * span_m))
        ds_vals = (-0.06, 0.0, 0.06) if is_plain else (-0.025, 0.0, 0.025)
        dt_vals = (-2 * step_t, -step_t, 0.0, step_t, 2 * step_t) if is_plain else (-step_t, 0.0, step_t)
        for ax, ay, atx, aty in anchors:
            for ds in ds_vals:
                for dty in dt_vals:
                    for dtx in dt_vals:
                        cand = (ax + ds, ay + ds, atx + dtx, aty + dty)
                        sc = _score_coarse(cand)
                        if sc > best_sc:
                            best_sc, best_p = sc, cand

        res = minimize(
            lambda p: -_score_params(p, fs_f, fd_f, src_eval),
            x0=np.array(best_p, dtype=np.float64),
            method="Powell",
            options={"xtol": 2e-3, "ftol": 2e-4, "maxiter": 16, "maxfev": 140},
        )
        cand_p = tuple(float(v) for v in res.x)
        sc_id_fine = _score_params((1.0, 1.0, 0.0, 0.0), fs_f, fd_f, src_eval)
        sc_glob_fine = _score_params(cand_p, fs_f, fd_f, src_eval)

        mx_g, my_g = _apply_scale_shift_map(sh, sw, cx_s, cy_s, *cand_p)
        ed_glob = cv2.remap(e_dft, mx_g, my_g, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        med_g_s, p80_g_s, corr_g = _edge_offset_stats(e_src, ed_glob, src_eval)

        moved_enough = (
            abs(cand_p[0] - 1.0) > 1e-3 or abs(cand_p[1] - 1.0) > 1e-3
            or abs(cand_p[2]) > 0.15 or abs(cand_p[3]) > 0.15
        )
        used_global = bool(moved_enough and sc_glob_fine > sc_id_fine + 0.005)
        if used_global:
            sx, sy, tx_s, ty_s = cand_p
        else:
            sx, sy, tx_s, ty_s = 1.0, 1.0, 0.0, 0.0
            mx_g, my_g = _apply_scale_shift_map(sh, sw, cx_s, cy_s, 1.0, 1.0, 0.0, 0.0)
            ed_glob = e_dft
            med_g_s, p80_g_s, corr_g = med_before_s, p80_before_s, corr_before
            sc_glob_fine = sc_id_fine

        # Check whether the ring around an in-scene place actually has anything in common with source.
        ring_nothing_in_common = False
        if not is_plain and int(src_eval.sum()) >= 64:
            dft_g_rgb = cv2.remap(dft_s, mx_g, my_g, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            coarse_s = cv2.GaussianBlur(src_s.astype(np.float32), (0, 0), 4.0)
            coarse_d = cv2.GaussianBlur(dft_g_rgb.astype(np.float32), (0, 0), 4.0)
            coarse_diff = np.max(np.abs(coarse_s - coarse_d), axis=-1)
            s_edges_n = int(np.count_nonzero(src_eval & (e_src >= 6.0)))
            agree_ring = src_eval & (coarse_diff <= 48.0)
            agree_frac = float(agree_ring.sum()) / max(1, int(src_eval.sum()))
            common_corr = max(corr_g, sc_glob_fine, corr_before, sc_id_fine)
            # Nothing in common: either strong edges exist in the ring with almost zero correlation,
            # OR almost the entire ring changed colour/content completely.
            if (s_edges_n >= 48 and common_corr < 0.18 and agree_frac < 0.65) or (agree_frac < 0.20 and common_corr < 0.25):
                ring_nothing_in_common = True
                used_global = False
                sx, sy, tx_s, ty_s = 1.0, 1.0, 0.0, 0.0
                mx_g, my_g = _apply_scale_shift_map(sh, sw, cx_s, cy_s, 1.0, 1.0, 0.0, 0.0)
                ed_glob = e_dft
                med_g_s, p80_g_s, corr_g = med_before_s, p80_before_s, corr_before

        # Stage 2: Smooth regularized local correction measured strictly on visible agreeing lines
        used_local = False
        dx_loc_s = np.zeros((sh, sw), dtype=np.float32)
        dy_loc_s = np.zeros((sh, sw), dtype=np.float32)
        med_after_s, p80_after_s, corr_after = med_g_s, p80_g_s, corr_g
        jacobian_min = 1.0

        # Pixel art is never interpolated: allow whole-pixel integer translation only (no fractional scale or local bend).
        if is_pixel_art:
            local = False
            if used_global:
                sx, sy = 1.0, 1.0
                tx_i = float(round(tx_s * (w / float(sw)))) * (sw / float(w))
                ty_i = float(round(ty_s * (h / float(sh)))) * (sh / float(h))
                sc_int = _score_params((1.0, 1.0, tx_i, ty_i), fs_f, fd_f, src_eval)
                if (abs(tx_i) > 1e-3 or abs(ty_i) > 1e-3) and sc_int > sc_id_fine + 0.005:
                    tx_s, ty_s = tx_i, ty_i
                    mx_g, my_g = _apply_scale_shift_map(sh, sw, cx_s, cy_s, 1.0, 1.0, tx_s, ty_s)
                    ed_glob = cv2.remap(e_dft, mx_g, my_g, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                    med_after_s, p80_after_s, corr_after = _edge_offset_stats(e_src, ed_glob, src_eval)
                else:
                    used_global = False
                    tx_s, ty_s = 0.0, 0.0

        # Build locality anchor mask for same-scene ground bends: displacement falls to zero outside ring + taper
        active_s = (excl_s | src_eval) if (not is_plain and (excl_s.any() or mask_s is not None)) else None
        taper_s = max(12.0, min(48.0, 0.08 * max(sh, sw)))
        zero_anchor_s = (_distance_from(active_s) > taper_s) if (active_s is not None and active_s.any() and not active_s.all()) else None

        if local and (not ring_nothing_in_common) and int(src_eval.sum()) >= 64:
            fd_glob = cv2.remap(feat_dft, mx_g, my_g, cv2.INTER_LINEAR, borderMode=score_bmode, borderValue=0.0)
            fg_glob = cv2.remap(fg_f, mx_g, my_g, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.5
            excl_guard = cv2.dilate(excl_s.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0 if excl_s.any() else excl_s
            vis_support = (src_eval & fg_glob & (~excl_guard)) if is_plain else (src_eval & (~excl_guard))

            # For same-scene ground alignment, down-weight pixels where the draft changed content/colour
            # (e.g. an erased neighbour or unrelated invention in the ring) so only shared ground anchors the bend.
            agree_w = np.ones((sh, sw), dtype=np.float32)
            if not is_plain and vis_support.any():
                dft_g_rgb = cv2.remap(dft_s, mx_g, my_g, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                cs_b = cv2.GaussianBlur(src_s.astype(np.float32), (0, 0), 5.0)
                cd_b = cv2.GaussianBlur(dft_g_rgb.astype(np.float32), (0, 0), 5.0)
                cdiff = np.max(np.abs(cs_b - cd_b), axis=-1)
                agree_w = np.clip((52.0 - cdiff) / 28.0, 0.0, 1.0).astype(np.float32)

            ed_g_norm = np.tanh(ed_glob / max(8.0, float(np.quantile(ed_glob[vis_support], 0.90)) if vis_support.any() else 20.0))
            es_v_norm = np.tanh(e_src / max(8.0, float(np.quantile(e_src[vis_support], 0.90)) if vis_support.any() else 20.0))
            ed_g_near = cv2.GaussianBlur(ed_g_norm, (0, 0), 2.0)
            if is_plain:
                line_w = np.where(vis_support, ed_g_norm * (0.20 + es_v_norm), 0.0).astype(np.float32)
            else:
                line_w = np.where(vis_support, agree_w * es_v_norm * (0.20 + ed_g_near), 0.0).astype(np.float32)

            if float(line_w.sum()) > 1.0:
                cap_s = (max_local_px / ratio) if max_local_px is not None else max(6.0, (0.045 if is_plain else 0.03) * span_m)
                xx_s = np.arange(sw, dtype=np.float32)[None, :]
                yy_s = np.arange(sh, dtype=np.float32)[:, None]

                if is_plain:
                    f_a = cv2.GaussianBlur(feat_src, (0, 0), 1.2)
                    f_b = cv2.GaussianBlur(fd_glob, (0, 0), 1.2)
                    u_a = np.clip(f_a * 255.0, 0, 255).astype(np.uint8)
                    u_b = np.clip(f_b * 255.0, 0, 255).astype(np.uint8)
                    flow = cv2.calcOpticalFlowFarneback(
                        u_a, u_b, None,
                        pyr_scale=0.5, levels=4, winsize=21, iterations=5, poly_n=7, poly_sigma=1.5, flags=0,
                    )
                    mag = np.hypot(flow[..., 0], flow[..., 1])
                    scale_clip = np.minimum(1.0, cap_s / np.maximum(mag, 1e-6))
                    fx = flow[..., 0] * scale_clip
                    fy = flow[..., 1] * scale_clip
                    sig_loc = max(6.0, 0.045 * span_m)
                    w_sm = cv2.GaussianBlur(line_w, (0, 0), sig_loc)
                    fx_sm = cv2.GaussianBlur(fx * line_w, (0, 0), sig_loc) / np.maximum(w_sm, 1e-4)
                    fy_sm = cv2.GaussianBlur(fy * line_w, (0, 0), sig_loc) / np.maximum(w_sm, 1e-4)
                    w_peak = max(1e-4, float(w_sm.max()))
                    damp = w_sm / (w_sm + 0.015 * w_peak)
                    fx_sm = np.clip(fx_sm * damp, -cap_s, cap_s).astype(np.float32)
                    fy_sm = np.clip(fy_sm * damp, -cap_s, cap_s).astype(np.float32)
                    jmin_cand = _jacobian_min(fx_sm, fy_sm)
                else:
                    f_a = cv2.GaussianBlur(feat_src, (0, 0), 0.9)
                    u_a = np.clip((f_a * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
                    fx_sm = np.zeros((sh, sw), dtype=np.float32)
                    fy_sm = np.zeros((sh, sw), dtype=np.float32)
                    jmin_cand = 1.0
                    for pass_idx, (wsz, lam_p) in enumerate(((21, 0.14), (13, 0.10))):
                        if pass_idx == 0:
                            fd_cur = fd_glob
                        else:
                            lx_p = np.clip(xx_s + fx_sm, 0, sw - 1)
                            ly_p = np.clip(yy_s + fy_sm, 0, sh - 1)
                            mx_p = cv2.remap(mx_g, lx_p, ly_p, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                            my_p = cv2.remap(my_g, lx_p, ly_p, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                            fd_cur = cv2.remap(feat_dft, mx_p, my_p, cv2.INTER_LINEAR, borderMode=score_bmode, borderValue=0.0)
                        f_b = cv2.GaussianBlur(fd_cur, (0, 0), 0.9)
                        u_b = np.clip((f_b * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
                        flow = cv2.calcOpticalFlowFarneback(
                            u_a, u_b, None,
                            pyr_scale=0.5, levels=4 if pass_idx == 0 else 3, winsize=wsz,
                            iterations=5, poly_n=7, poly_sigma=1.5, flags=0,
                        )
                        mag = np.hypot(flow[..., 0], flow[..., 1])
                        step_cap = cap_s if pass_idx == 0 else min(cap_s * 0.5, 4.0)
                        scale_clip = np.minimum(1.0, step_cap / np.maximum(mag, 1e-6))
                        dfx = flow[..., 0] * scale_clip
                        dfy = flow[..., 1] * scale_clip
                        sig_r = max(3.5, min(8.0, 0.014 * max(sh, sw)))
                        w_r = cv2.GaussianBlur(line_w, (0, 0), sig_r)
                        dfx_r = cv2.GaussianBlur(dfx * line_w, (0, 0), sig_r) / np.maximum(w_r, 1e-4)
                        dfy_r = cv2.GaussianBlur(dfy * line_w, (0, 0), sig_r) / np.maximum(w_r, 1e-4)
                        tot_x = np.clip(fx_sm + dfx_r, -cap_s, cap_s)
                        tot_y = np.clip(fy_sm + dfy_r, -cap_s, cap_s)
                        fx_sm, fy_sm, jmin_cand = _harmonic_carry(
                            tot_x, tot_y, line_w, cap_s, lam=lam_p, zero_mask=zero_anchor_s
                        )

                lx = np.clip(xx_s + fx_sm, 0, sw - 1)
                ly = np.clip(yy_s + fy_sm, 0, sh - 1)
                mx_tot = cv2.remap(mx_g, lx, ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                my_tot = cv2.remap(my_g, lx, ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                fd_loc = cv2.remap(feat_dft, mx_tot, my_tot, cv2.INTER_LINEAR, borderMode=score_bmode, borderValue=0.0)
                ed_loc = cv2.remap(e_dft, mx_tot, my_tot, cv2.INTER_LINEAR, borderMode=score_bmode, borderValue=0.0)
                eval_accept = vis_support if (not is_plain and int(vis_support.sum()) >= 64) else src_eval
                z_g = _zncc_fixed(fs_f, cv2.remap(fd_f, mx_g, my_g, cv2.INTER_LINEAR, borderMode=score_bmode, borderValue=0.0), eval_accept)
                z_l = _zncc_fixed(fs_f, cv2.GaussianBlur(fd_loc, (0, 0), 1.0), eval_accept)
                med_l_s, p80_l_s, corr_l = _edge_offset_stats(e_src, ed_loc, eval_accept)
                if (z_l > z_g + 0.004) or (med_l_s is not None and med_g_s is not None and ((corr_l > corr_g + 0.005 and med_l_s <= med_g_s + 0.1) or (med_l_s < med_g_s - 0.12 and z_l >= z_g - 0.003))):
                    used_local = True
                    dx_loc_s, dy_loc_s = fx_sm, fy_sm
                    med_after_s, p80_after_s, corr_after = med_l_s, p80_l_s, corr_l
                    jacobian_min = jmin_cand

    cx_f = cx_s * (w / float(sw))
    cy_f = cy_s * (h / float(sh))
    tx_f = tx_s * (w / float(sw))
    ty_f = ty_s * (h / float(sh))
    xx_f = np.arange(w, dtype=np.float32)[None, :]
    yy_f = np.arange(h, dtype=np.float32)[:, None]

    # Compose total displacement on the compact working grid and upsample cleanly (fast even at 4K)
    if used_global or used_local:
        xx_s0 = np.arange(sw, dtype=np.float32)[None, :]
        yy_s0 = np.arange(sh, dtype=np.float32)[:, None]
        if used_local:
            lx_s = np.clip(xx_s0 + dx_loc_s, 0, sw - 1)
            ly_s = np.clip(yy_s0 + dy_loc_s, 0, sh - 1)
            mx_c = cv2.remap(mx_g, lx_s, ly_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            my_c = cv2.remap(my_g, lx_s, ly_s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            mx_c, my_c = mx_g, my_g
        dx_c = (mx_c - xx_s0).astype(np.float32)
        dy_c = (my_c - yy_s0).astype(np.float32)

        # For same-scene ground alignment (non-plain, non-pixel-art): taper displacement smoothly to 0
        # a short way outside the active ring AND at every canvas edge so distant pixels stay untouched
        # and OpenCV never clips/folds at edges. Keep taper width >= 4x peak displacement so the taper
        # itself never compresses the Jacobian below 0.6.
        if not is_plain and not is_pixel_art and not whole_draft:
            if active_s is not None and active_s.any() and not active_s.all():
                d_out = _distance_from(active_s)
                peak_s = float(np.max(np.hypot(dx_c, dy_c)))
                eff_taper_s = max(taper_s, 4.0 * peak_s + 4.0)
                t_loc = np.clip(1.0 - d_out / max(1.0, eff_taper_s), 0.0, 1.0)
                env_loc = (t_loc * t_loc * (3.0 - 2.0 * t_loc)).astype(np.float32)
                dx_c = dx_c * env_loc
                dy_c = dy_c * env_loc
            dx_full = cv2.resize(dx_c, (w, h), interpolation=cv2.INTER_CUBIC) * (w / float(sw))
            dy_full = cv2.resize(dy_c, (w, h), interpolation=cv2.INTER_CUBIC) * (h / float(sh))
            # Smoothly taper to 0 at canvas borders using edge-strip magnitude so interior warps are untouched
            edge_x = max(float(np.max(np.abs(dx_full[:, :4]))), float(np.max(np.abs(dx_full[:, -4:]))))
            edge_y = max(float(np.max(np.abs(dy_full[:4, :]))), float(np.max(np.abs(dy_full[-4:, :]))))
            if edge_x > 1e-4:
                mx_e = max(6.0, min(w * 0.20, 4.0 * edge_x + 2.0))
                tx_e = np.clip(np.minimum(xx_f, (w - 1.0) - xx_f) / mx_e, 0.0, 1.0)
                dx_full = dx_full * (tx_e * tx_e * (3.0 - 2.0 * tx_e))
            if edge_y > 1e-4:
                my_e = max(6.0, min(h * 0.20, 4.0 * edge_y + 2.0))
                ty_e = np.clip(np.minimum(yy_f, (h - 1.0) - yy_f) / my_e, 0.0, 1.0)
                dy_full = dy_full * (ty_e * ty_e * (3.0 - 2.0 * ty_e))
            # Validate the ACTUAL full-resolution map passed to OpenCV for folds (including edges)
            actual_jmin = _jacobian_min(dx_full, dy_full)
            for _ in range(3):
                if actual_jmin >= 0.55:
                    break
                damp = max(0.0, min(0.9, 0.42 / max(1e-4, 1.0 - actual_jmin)))
                dx_full = (dx_full * damp).astype(np.float32)
                dy_full = (dy_full * damp).astype(np.float32)
                actual_jmin = _jacobian_min(dx_full, dy_full)
            if actual_jmin < 0.50:
                dx_full.fill(0.0)
                dy_full.fill(0.0)
                used_global = False
                used_local = False
                actual_jmin = 1.0
            jacobian_min = actual_jmin
            mx_full = np.clip(xx_f + dx_full, 0.0, float(w - 1)).astype(np.float32)
            my_full = np.clip(yy_f + dy_full, 0.0, float(h - 1)).astype(np.float32)
            # Re-verify after safety clip so reported Jacobian matches the exact map OpenCV sees
            jacobian_min = _jacobian_min(mx_full - xx_f, my_full - yy_f)
        elif is_pixel_art:
            # Whole-pixel integer shift only, zero interpolation
            tx_int = float(round(tx_f))
            ty_int = float(round(ty_f))
            mx_full = np.broadcast_to((xx_f - tx_int).astype(np.float32), (h, w)).copy()
            my_full = np.broadcast_to((yy_f - ty_int).astype(np.float32), (h, w)).copy()
            jacobian_min = 1.0
        else:
            mx_full, my_full = _apply_scale_shift_map(h, w, cx_f, cy_f, sx, sy, tx_f, ty_f)
            if used_local:
                dx_f = cv2.resize(dx_loc_s, (w, h), interpolation=cv2.INTER_CUBIC) * (w / float(sw))
                dy_f = cv2.resize(dy_loc_s, (w, h), interpolation=cv2.INTER_CUBIC) * (h / float(sh))
                lx_f = np.clip(xx_f + dx_f, 0, w - 1)
                ly_f = np.clip(yy_f + dy_f, 0, h - 1)
                mx_full = cv2.remap(mx_full, lx_f, ly_f, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                my_full = cv2.remap(my_full, lx_f, ly_f, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                jacobian_min = _jacobian_min(mx_full - xx_f, my_full - yy_f)

        if used_local:
            loc_mag = np.hypot(mx_full - xx_f, my_full - yy_f)
            loc_p90 = float(np.quantile(loc_mag[fg_full], 0.90)) if fg_full.any() else float(np.quantile(loc_mag, 0.90))
            loc_max = float(loc_mag.max())
        else:
            loc_p90, loc_max = 0.0, 0.0
    else:
        mx_full = None
        my_full = None
        loc_p90, loc_max = 0.0, 0.0

    # On canvases larger than `work_lim`, verify the compact bend at FULL resolution on the ring
    # lines: drop any compact warp that moves full-res ring lines further apart than before, and
    # run `_fullres_fine_ring_bend` when thin full-res crossing lines still need alignment.
    if fine_fullres is None and (not is_plain) and (not is_pixel_art) and max(h, w) > work_lim:
        ring_full_v = (mask_m & ~excl_m) if mask_m is not None else (~excl_m)
        cap_full_v = float(max_local_px) if max_local_px is not None else max(12.0, min(28.0, min(h, w) * 0.025))
        fr_before = _measure_fullres_ring_offset(src_arr, dft_rgb, ring_full_v, excl_m, cap_full_v)
        if fr_before is not None:
            fr_b_mean, fr_b_p80, fr_ctx = fr_before
            cur_mean, cur_p80 = fr_b_mean, fr_b_p80
            cur_dft_rgb = dft_rgb
            if mx_full is not None and (used_global or used_local):
                y0v, y1v, x0v, x1v = fr_ctx["y0"], fr_ctx["y1"], fr_ctx["x0"], fr_ctx["x1"]
                warped_roi = cv2.remap(
                    dft_rgb,
                    mx_full[y0v:y1v, x0v:x1v],
                    my_full[y0v:y1v, x0v:x1v],
                    cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                gd_w = cv2.cvtColor(warped_roi, cv2.COLOR_RGB2GRAY).astype(np.float32)
                hd_w = gd_w - cv2.GaussianBlur(gd_w, (0, 0), 2.0)
                excl_r = excl_m[y0v:y1v, x0v:x1v]
                if excl_r.any():
                    eg_r = cv2.dilate(excl_r.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
                    hd_w = np.where(eg_r, 0.0, hd_w)
                d_athr = max(8.0, min(fr_ctx["d_pk_thr"], 0.38 * float(np.max(np.abs(hd_w[fr_ctx["ring_r"]]))))) if fr_ctx["ring_r"].any() else fr_ctx["d_pk_thr"]
                d_after_m = fr_ctx["ring_r"] & (np.abs(hd_w) >= d_athr)
                if int(d_after_m.sum()) >= 16:
                    dd_a = _distance_from(np.abs(hd_w) >= d_athr)
                    cur_mean = 0.5 * (float(np.mean(dd_a[fr_ctx["s_peak"]])) + float(np.mean(fr_ctx["ds_full"][d_after_m])))
                    cur_p80 = max(float(np.quantile(dd_a[fr_ctx["s_peak"]], 0.80)), float(np.quantile(fr_ctx["ds_full"][d_after_m], 0.80)))
                    if cur_mean > fr_b_mean + 0.15 or (cur_p80 > fr_b_p80 + 0.6 and cur_mean >= fr_b_mean - 0.10):
                        # Compact bend made full-resolution ring lines worse -> drop it
                        used_global = False
                        used_local = False
                        mx_full = None
                        my_full = None
                        sx, sy, tx_f, ty_f = 1.0, 1.0, 0.0, 0.0
                        loc_p90, loc_max = 0.0, 0.0
                        jacobian_min = 1.0
                        cur_mean, cur_p80 = fr_b_mean, fr_b_p80
                        med_before_s, p80_before_s = fr_b_mean / ratio, fr_b_p80 / ratio
                        med_after_s, p80_after_s = fr_b_mean / ratio, fr_b_p80 / ratio
                    else:
                        # Compact bend verified at full res: keep it and check if thin lines still remain off
                        cur_dft_rgb = cv2.remap(dft_rgb, mx_full, my_full, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
                        med_before_s, p80_before_s = fr_b_mean / ratio, fr_b_p80 / ratio
                        med_after_s, p80_after_s = cur_mean / ratio, cur_p80 / ratio
            if local and (not ring_nothing_in_common) and cur_mean > 1.0:
                res_fr = _fullres_fine_ring_bend(src_arr, cur_dft_rgb, ring_full_v, excl_m, cap_full_v, sh, sw, None)
                if res_fr is not None and res_fr.get("used") and res_fr["after_mean"] < cur_mean - 0.25:
                    dx_fr_c = res_fr["dx_s"]
                    dy_fr_c = res_fr["dy_s"]
                    if active_s is not None and active_s.any() and not active_s.all():
                        d_out_f = _distance_from(active_s)
                        peak_f = float(np.max(np.hypot(dx_fr_c, dy_fr_c)))
                        eff_tf = max(taper_s, 4.0 * peak_f + 4.0)
                        t_lf = np.clip(1.0 - d_out_f / max(1.0, eff_tf), 0.0, 1.0)
                        env_lf = (t_lf * t_lf * (3.0 - 2.0 * t_lf)).astype(np.float32)
                        dx_fr_c = dx_fr_c * env_lf
                        dy_fr_c = dy_fr_c * env_lf
                    dx_fr_full = cv2.resize(dx_fr_c, (w, h), interpolation=cv2.INTER_CUBIC) * (w / float(sw))
                    dy_fr_full = cv2.resize(dy_fr_c, (w, h), interpolation=cv2.INTER_CUBIC) * (h / float(sh))
                    if mx_full is not None:
                        lx_comp = np.clip(xx_f + dx_fr_full, 0.0, float(w - 1)).astype(np.float32)
                        ly_comp = np.clip(yy_f + dy_fr_full, 0.0, float(h - 1)).astype(np.float32)
                        cand_mx = cv2.remap(mx_full, lx_comp, ly_comp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        cand_my = cv2.remap(my_full, lx_comp, ly_comp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    else:
                        cand_mx = np.clip(xx_f + dx_fr_full, 0.0, float(w - 1)).astype(np.float32)
                        cand_my = np.clip(yy_f + dy_fr_full, 0.0, float(h - 1)).astype(np.float32)
                    cand_jac = _jacobian_min(cand_mx - xx_f, cand_my - yy_f)
                    if cand_jac >= 0.55:
                        mx_full, my_full = cand_mx, cand_my
                        used_local = True
                        jacobian_min = cand_jac
                        loc_mag = np.hypot(mx_full - xx_f, my_full - yy_f)
                        loc_p90 = float(np.quantile(loc_mag[fg_full], 0.90)) if fg_full.any() else float(np.quantile(loc_mag, 0.90))
                        loc_max = float(loc_mag.max())
                        med_before_s, p80_before_s = fr_b_mean / ratio, fr_b_p80 / ratio
                        med_after_s, p80_after_s = res_fr["after_mean"] / ratio, res_fr["after_p80"] / ratio

    bmode = cv2.BORDER_CONSTANT if is_plain else cv2.BORDER_REFLECT_101
    if is_plain and bg_rgb is not None:
        bval = tuple(float(v) for v in bg_rgb) + ((255.0,) if dft_raw.shape[2] == 4 else ())
    else:
        bval = 0.0
    rgb_interp = cv2.INTER_NEAREST if is_pixel_art else cv2.INTER_CUBIC

    def _remap_any(img):
        is_p = isinstance(img, Image.Image)
        arr = np.asarray(img, dtype=np.uint8) if is_p else np.asarray(img)
        if arr.shape[:2] != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_NEAREST if is_pixel_art else cv2.INTER_LINEAR)
        if mx_full is None:
            out = arr.copy()
            return Image.fromarray(out) if is_p else out
        if arr.ndim == 2:
            out = cv2.remap(arr, mx_full, my_full, cv2.INTER_NEAREST if is_pixel_art else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        else:
            bv = bval[: arr.shape[2]] if isinstance(bval, tuple) else bval
            out = cv2.remap(arr, mx_full, my_full, rgb_interp, borderMode=bmode, borderValue=bv)
        return Image.fromarray(out) if is_p else out

    pil_resamp = Image.Resampling.NEAREST if is_pixel_art else Image.Resampling.LANCZOS
    aligned = _remap_any(draft) if (used_global or used_local) else (
        draft.resize((w, h), pil_resamp) if draft_is_pil and draft.size != (w, h)
        else (Image.fromarray(dft_raw) if draft_is_pil else dft_raw.copy())
    )
    facts = {
        "plain_ground_detected": bool(is_plain),
        "ground_rgb": [round(float(v), 1) for v in bg_rgb] if bg_rgb is not None else None,
        "used_global": bool(used_global),
        "used_local": bool(used_local),
        "ring_nothing_in_common": bool(ring_nothing_in_common),
        "pixel_art_protected": bool(is_pixel_art),
        "jacobian_min": round(float(jacobian_min), 4),
        "scale_xy": [round(float(sx), 4), round(float(sy), 4)],
        "shift_xy_px": [round(float(tx_f), 2), round(float(ty_f), 2)],
        "local_warp_p90_px": round(float(loc_p90), 2),
        "local_warp_max_px": round(float(loc_max), 2),
        "edge_offset_before_px": _fmt_offset(med_before_s, ratio),
        "edge_offset_after_px": _fmt_offset(med_after_s, ratio),
        "edge_offset_p80_before_px": _fmt_offset(p80_before_s, ratio),
        "edge_offset_p80_after_px": _fmt_offset(p80_after_s, ratio),
        "line_corr_before": round(float(corr_before), 4),
        "line_corr_after": round(float(corr_after), 4),
    }

    mapping = (mx_full, my_full) if used_global or used_local else None
    if extra is not None:
        aligned_extras = [_remap_any(item) for item in extra]
        return finish(aligned, facts, aligned_extras, mapping)
    return finish(aligned, facts, mapping=mapping)

"""Shared foreground, alpha, border-backdrop, and flat flood-fill primitives.

Unifies the 12 flat-backdrop foreground finders across intake, checks, segmentation,
placement, and evaluation behind one deterministic CPU implementation (`OPERATIONS.md`
sections 4.3 and 5). Top-level imports stay stdlib-only so CLI discovery stays fast.
"""

from __future__ import annotations

from pathlib import Path


def _srgb_to_lab(rgb):
    from checks.colour import srgb_to_lab

    return srgb_to_lab(rgb)


def _srgb_to_oklab(rgb):
    from checks.colour import srgb_to_oklab

    return srgb_to_oklab(rgb, scale="auto")


def _by_colour(fn, rgb):
    from checks.colour import by_colour

    # Float pictures state their range (0..1 or 0..255) only as a whole.
    return fn(rgb) if rgb.dtype.kind == "f" else by_colour(fn, rgb)


def grow(mask, steps: int):
    """Mask widened by `steps` pixels across edges (scipy's default binary_dilation, many times faster)."""
    import cv2
    import numpy as np

    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return cv2.dilate(np.asarray(mask, np.uint8), cross, iterations=steps).view(bool)


def shrink(mask, steps: int):
    """Mask narrowed by `steps` pixels across edges. The frame counts as outside, as in scipy's binary_erosion."""
    import cv2
    import numpy as np

    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return cv2.erode(np.asarray(mask, np.uint8), cross, iterations=steps,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).view(bool)


def _distance(to_space, rgb, ref):
    """Each pixel's distance from the colour `ref`, without a converted copy of the picture."""
    import numpy as np

    return _by_colour(lambda band: np.linalg.norm(to_space(band) - ref, axis=-1), rgb)


def _near(to_space, rgb, ref, tol):
    """The pixels at most `tol` from the colour `ref`."""
    import numpy as np

    return _by_colour(lambda band: np.linalg.norm(to_space(band) - ref, axis=-1) <= tol, rgb)


# Statistics over a region settle long before this many pixels. Smaller regions are measured whole.
SAMPLE_PIXELS = 1 << 22


def sample(pixels, limit: int = SAMPLE_PIXELS):
    """Every pixel of a selection, or an even spread of at most `limit` from a larger one."""
    return pixels if len(pixels) <= limit else pixels[:: -(-len(pixels) // limit)]


def _as_array(image):
    import numpy as np

    if hasattr(image, "convert"):
        mode = "RGBA" if "A" in image.getbands() else "RGB"
        return np.asarray(image.convert(mode), dtype=np.uint8)
    return np.asarray(image)


def _border_ring(arr, width: int | None = None, *, divisor: int = 32):
    import numpy as np

    h, w = arr.shape[:2]
    pad = max(1, min(4, h // divisor, w // divisor)) if width is None else max(1, min(int(width), h, w))
    return np.concatenate(
        [
            arr[:pad].reshape(-1, arr.shape[-1]),
            arr[-pad:].reshape(-1, arr.shape[-1]),
            arr[:, :pad].reshape(-1, arr.shape[-1]),
            arr[:, -pad:].reshape(-1, arr.shape[-1]),
        ],
        axis=0,
    )


def has_transparency(rgba, *, opaque_floor: int = 250, min_alpha: int = 128) -> bool:
    """True when an RGBA array carries meaningful transparency alongside visible pixels."""
    import numpy as np

    arr = _as_array(rgba)
    if arr.ndim != 3 or arr.shape[-1] != 4:
        return False
    alpha = arr[..., 3]
    return int(alpha.min()) < opaque_floor and bool((alpha >= min_alpha).any())


def clean_mask(
    mask,
    min_ratio: float = 0.00002,
    *,
    min_px: int = 4,
    relative_to: str = "canvas",
    keep_largest: bool = False,
):
    """Drop tiny 8-connected foreground specks."""
    import cv2
    import numpy as np

    m = np.asarray(mask, dtype=bool)
    fg_total = int(m.sum())
    if fg_total == 0:
        return m
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return m
    ref = fg_total if relative_to == "foreground" else m.size
    floor = max(int(min_px), float(min_ratio) * ref)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= floor
    if keep_largest and not keep[1:].any():
        keep[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))] = True
    return keep[labels]


def envelope(mask, radius: int = 8):
    """Close gaps up to ~2*radius pixels and fill interior holes."""
    import cv2
    import numpy as np
    from scipy.ndimage import binary_fill_holes

    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m
    if radius > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(radius) + 1, 2 * int(radius) + 1))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    return binary_fill_holes(m)


def trim_alpha(alpha):
    """Zero sub-half (<128) matte fringe more than 1 px (4-connected) outside the solid core."""
    import numpy as np

    a = np.asarray(alpha, dtype=np.uint8)
    core = a >= 128
    near = core.copy()
    near[1:] |= core[:-1]
    near[:-1] |= core[1:]
    near[:, 1:] |= core[:, :-1]
    near[:, :-1] |= core[:, 1:]
    return np.where(near, a, 0).astype(np.uint8)


def border_colour(image, *, width: int | None = 1, method: str = "median", return_spread: bool = False):
    """Estimate the border backdrop RGB colour (and optional Euclidean RGB median spread).

    method:
    - "median": per-channel median of border ring pixels.
    - "dominant": most frequent exact RGB triplet on the border ring.
    - "oklab_mode": median of the dominant quantised Oklab border cluster (robust to close crops).
    """
    import numpy as np

    rgb = _as_array(image)[..., :3]
    ring = _border_ring(rgb, width=width)
    if method == "dominant":
        cols, counts = np.unique(ring, axis=0, return_counts=True)
        bg = tuple(int(v) for v in cols[counts.argmax()])
    elif method == "oklab_mode":
        blab = _srgb_to_oklab(ring)
        q = np.round(blab / 0.02).astype(np.int32)
        _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        sel = inv.reshape(-1) == counts.argmax()
        ref = np.median(blab[sel], axis=0)
        near = np.linalg.norm(blab - ref, axis=-1) <= 0.08
        bg = tuple(int(round(v)) for v in np.median(ring[near], axis=0))
    else:
        med = np.median(ring.astype(np.float64), axis=0)
        bg = tuple(int(round(v)) for v in med)
    if not return_spread:
        return bg
    med_f = np.asarray(bg, dtype=np.float64)
    spread = float(np.median(np.linalg.norm(ring.astype(np.float64) - med_f, axis=1)))
    return bg, spread


def _border_flood(passable):
    """4-connected flood-fill from all four frame edges."""
    import cv2
    import numpy as np

    n, labels = cv2.connectedComponents(np.asarray(passable, dtype=np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    edge = edge[edge > 0]
    if not edge.size:
        return np.zeros(passable.shape, dtype=bool)
    lut = np.zeros(n, dtype=bool)
    lut[edge] = True
    return lut[labels]


def _remove_enclosed_backdrop(rgb, fg, ground, spread: float = 0.0, *, offers_out=None):
    """Punch out enclosed flat-backdrop pockets (e.g. gaps between long hair/arms/staffs and torso).

    Preserves interior white/grey garments and small highlights:
    - Skips monochrome uncoloured line art where >45% of figure pixels match raw paper colour.
    - Measures Lab distance and lightness spread from the eroded exterior background ring around the
      figure (`near_bg`) so pure digital `#FFFFFF` backdrops (`near_p90 == 0`) do not carve `#FCFCFD`
      blouses (`dist ~ 1.45`) and 3D-shaded garments (`L_std > 1.8`) are not mistaken for flat ground.
    """
    import cv2
    import numpy as np

    if not fg.any() or not ground.any():
        return fg
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    pure_ground = cv2.erode(ground.astype(np.uint8), k3) > 0
    if not pure_ground.any():
        pure_ground = ground
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55))
    near_bg = pure_ground & (cv2.dilate(fg.astype(np.uint8), k25) > 0)
    around = _srgb_to_lab(sample(rgb[near_bg if near_bg.any() else pure_ground]))
    ref_lab = np.median(around, axis=0)
    near_d = np.linalg.norm(around - ref_lab, axis=1)
    near_p90 = max(float(spread) * 0.5, float(np.percentile(near_d, 90)))
    near_l_iqr = float(np.percentile(around[:, 0], 85) - np.percentile(around[:, 0], 15))
    tight_tol = max(1.15, min(4.5, near_p90 * 1.5 + 0.85))
    max_l_std = max(1.0, min(2.0, near_l_iqr * 0.9 + 0.65))
    tight = fg & _near(_srgb_to_lab, rgb, ref_lab, tight_tol if offers_out is None else max(tight_tol, 2.2))
    fg_area = int(fg.sum())
    if float(tight.sum()) / max(1, fg_area) > 0.45:
        return fg
    n, lbl, st, _ = cv2.connectedComponentsWithStats(tight.astype(np.uint8), connectivity=4)
    if offers_out is not None:
        # A coat highlight, eye and opening can be the same paper colour.
        # The flat cutout has no second observation, so preserve them and ask.
        from scipy import ndimage

        for k in sorted(range(1, n), key=lambda k: -int(st[k, cv2.CC_STAT_AREA])):
            x, y, w, h, area = (int(v) for v in st[k])
            if not 4 <= area <= 0.15 * fg_area:
                continue
            win = np.s_[max(0, y - 1):min(y + h + 1, fg.shape[0]), max(0, x - 1):min(x + w + 1, fg.shape[1])]
            patch = lbl[win] == k
            if (ndimage.binary_dilation(patch) & ground[win]).any():
                continue
            mask = np.zeros_like(fg)
            mask[win] = patch
            offers_out.append({"mask": mask, "box": [x, y, x + w, y + h], "pixels": area,
                               "reason": "enclosed paint matches the backdrop"})
            if len(offers_out) >= 8:
                break
        return fg

    out = fg.copy()
    min_pocket = max(64, int(round(0.0012 * fg_area)))
    for k in range(1, n):
        if int(st[k, cv2.CC_STAT_AREA]) >= min_pocket:
            x, y, w, h = (int(v) for v in st[k, :4])
            box = slice(y, y + h), slice(x, x + w)
            comp = lbl[box] == k
            if float(np.std(_srgb_to_lab(rgb[box][comp])[:, 0])) <= max_l_std:
                out[box][comp] = False
    return out


def clear_enclosed_paper_pockets(rgba_u8):
    """Clear small neutral pale paper pockets enclosed inside a dark outline of an RGBA sprite/icon."""
    import cv2
    import numpy as np
    from scipy import ndimage

    arr = np.asarray(rgba_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        return arr
    opaque = arr[..., 3] >= 128
    opaque_area = int(opaque.sum())
    if opaque_area < 16:
        return arr
    lab = _srgb_to_lab(arr[..., :3])
    L, C = lab[..., 0], np.hypot(lab[..., 1], lab[..., 2])
    pale = opaque & (L >= 84.0) & (C <= 5.0)
    if not pale.any():
        return arr
    n, lbl, st, _ = cv2.connectedComponentsWithStats(pale.astype(np.uint8), connectivity=4)
    out, changed = arr.copy(), False
    for k in range(1, n):
        if not 4 <= int(st[k, cv2.CC_STAT_AREA]) <= 0.40 * opaque_area:
            continue
        comp = lbl == k
        perim = ndimage.binary_dilation(comp) & ~comp
        if (perim & ~opaque).any() or (ndimage.binary_fill_holes(comp) & ~comp).any():
            continue
        rim_L = L[perim]
        if float(np.std(L[comp])) <= 3.0 and float(np.median(rim_L)) <= 22.0 and float((rim_L < 38.0).mean()) >= 0.70:
            out[comp] = 0
            changed = True
    return out if changed else arr


def _flood_lab(rgba, *, min_ratio: float = 0.00002, remove_pockets: bool = True, offers_out=None):
    import numpy as np

    arr = _as_array(rgba)
    if has_transparency(arr):
        return clean_mask(arr[..., 3] >= 128, min_ratio=min_ratio), "transparent"
    rgb = arr[..., :3]
    border = _border_ring(rgb, width=None, divisor=32)
    blab = _srgb_to_lab(border)
    bg_lab = np.median(blab, axis=0)
    bdist = np.linalg.norm(blab - bg_lab, axis=1)
    if float((bdist <= 6.0).mean()) < 0.6:
        return None, None
    spread = float(np.percentile(bdist[bdist <= 6.0], 90))
    ground = _border_flood(_near(_srgb_to_lab, rgb, bg_lab, max(4.0, spread * 2.5 + 2.0)))
    fg = clean_mask(~ground, min_ratio=min_ratio)
    if remove_pockets and fg.any():
        fg = _remove_enclosed_backdrop(rgb, fg, ground, spread, offers_out=offers_out)
    return fg, [int(v) for v in np.median(border, axis=0)]


def _inner_sheet(rgb, mask, *, min_ratio: float = 0.00002, remove_pockets: bool = True, offers_out=None):
    """Detect a flat inner sheet surrounded by an outer scan/mat border and flood-fill again."""
    import numpy as np

    box = figure_box(mask)
    if box is None:
        return None
    inset = max(2, int(0.01 * max(mask.shape)))
    x0, y0, x1, y1 = box[0] + inset, box[1] + inset, box[2] - inset, box[3] - inset
    if y1 - y0 < 32 or x1 - x0 < 32:
        return None
    sub, sm = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    pad = max(1, min(4, (y1 - y0) // 32, (x1 - x0) // 32))
    ring = np.zeros(sm.shape, dtype=bool)
    ring[:pad], ring[-pad:], ring[:, :pad], ring[:, -pad:] = True, True, True, True
    if float(sm[ring].mean()) < 0.9:
        return None
    sub_offers = [] if offers_out is not None else None
    m2, bg2 = _flood_lab(sub, min_ratio=min_ratio, remove_pockets=remove_pockets, offers_out=sub_offers)
    if m2 is None or not 0.02 <= float(m2.mean()) <= 0.95:
        return None
    full = np.zeros_like(mask)
    full[y0:y1, x0:x1] = m2 & sm
    if offers_out is not None:
        offers_out.clear()
        for o in sub_offers:
            fm = np.zeros_like(mask)
            fm[y0:y1, x0:x1] = o["mask"] & sm
            bx0, by0, bx1, by1 = o["box"]
            offers_out.append({**o, "mask": fm, "box": [bx0 + x0, by0 + y0, bx1 + x0, by1 + y0]})
    return clean_mask(full, min_ratio=min_ratio), bg2


def foreground(
    rgba,
    *,
    inner_sheet: bool = True,
    fill_holes: bool = False,
    fallback: bool = False,
    tolerance: float | None = None,
    min_ratio: float = 0.00002,
    offers_out=None,
):
    """Return (fg_mask, background) via alpha or flat-backdrop border flood-fill.

    background is:
    - "transparent" when source RGBA transparency was used,
    - [r, g, b] list when a flat border backdrop was flood-filled,
    - None when the border is not flat (unless `fallback=True` or explicit `tolerance` is given).
    """
    import numpy as np
    from scipy.ndimage import binary_fill_holes

    arr = _as_array(rgba)
    if has_transparency(arr):
        fg = clean_mask(arr[..., 3] >= 128, min_ratio=min_ratio)
        return (binary_fill_holes(fg) if fill_holes else fg), "transparent"

    if tolerance is None:
        mask, bg = _flood_lab(arr, min_ratio=min_ratio, remove_pockets=not fill_holes, offers_out=offers_out)
        if inner_sheet and mask is not None and bg != "transparent":
            inner = _inner_sheet(arr[..., :3], mask, min_ratio=min_ratio, remove_pockets=not fill_holes, offers_out=offers_out)
            if inner is not None:
                mask, bg = inner
        if mask is not None:
            return (binary_fill_holes(mask) if fill_holes else mask), bg
        if not fallback:
            return None, None

    # Explicit RGB tolerance or fallback when border has close-crop contact / mild variation.
    rgb = arr[..., :3]
    border = _border_ring(rgb, width=None, divisor=16).astype(np.float32)
    bg_f = np.median(border, axis=0)
    if tolerance is None:
        noise = float(np.percentile(np.abs(border - bg_f).max(-1), 98))
        tol = max(10.0, min(28.0, 2.0 * noise + 8.0))
        bg_like = _by_colour(lambda band: np.abs(band.astype(np.float32) - bg_f).max(-1) <= tol, rgb)
    else:
        tol = float(tolerance)
        bg_like = _by_colour(lambda band: np.linalg.norm(band.astype(np.float32) - bg_f, axis=-1) <= tol, rgb)
    ground = _border_flood(bg_like)
    fg = ~ground
    if fill_holes:
        fg = binary_fill_holes(fg)
    elif ground.any():
        fg = _remove_enclosed_backdrop(rgb, fg, ground, spread=1.5, offers_out=offers_out)
    fg = clean_mask(fg, min_ratio=min_ratio)
    if fallback and not fg.any():
        fg = (255 - rgb).max(-1) > 20
    return fg, [int(round(v)) for v in bg_f]


def figure_and_background(rgba):
    """(`figure_mask(rgba)`, the background `foreground(rgba)` reports), from one flood fill instead of two."""
    arr = _as_array(rgba)
    if has_transparency(arr):
        return foreground(arr)
    mask, bg = _flood_lab(arr)
    if mask is None:
        return foreground(arr, inner_sheet=False, fallback=True)[0], None
    inner = _inner_sheet(arr[..., :3], mask)
    return mask, bg if inner is None else inner[1]


def read_mask_array(mask, size: tuple[int, int] | None = None):
    """Convert a path, PIL Image, or array mask into a boolean (H, W) array."""
    import numpy as np
    from PIL import Image

    if isinstance(mask, (str, Path)):
        with Image.open(mask) as im:
            if "A" in im.getbands() and im.mode != "LA":
                m = np.asarray(im.getchannel("A")) >= 128
            else:
                m = np.asarray(im.convert("L")) >= 128
    elif hasattr(mask, "convert"):
        m = np.asarray(mask.convert("L")) >= 128
    else:
        arr = np.asarray(mask)
        if arr.dtype == bool:
            m = arr[..., 0] if arr.ndim == 3 else arr
        else:
            m = (arr[..., 0] if arr.ndim == 3 else arr) >= 128
    if size is not None and m.shape[::-1] != tuple(size):
        raise ValueError(f"mask is {m.shape[1]}x{m.shape[0]}, expected {size[0]}x{size[1]}")
    return m


def figure_mask(
    image,
    mask=None,
    *,
    require_flat: bool = False,
    fill_holes: bool = False,
    inner_sheet: bool = False,
    tolerance: float | None = None,
):
    """Boolean foreground mask for transparent RGBA, explicit mask, or flat-backdrop RGB."""
    arr = _as_array(image)
    h, w = arr.shape[:2]
    if mask is not None:
        return read_mask_array(mask, (w, h))
    fg, _ = foreground(
        arr,
        inner_sheet=inner_sheet,
        fill_holes=fill_holes,
        fallback=not require_flat,
        tolerance=tolerance,
    )
    if fg is None:
        raise ValueError("No flat background or alpha; pass --mask")
    return fg


def figure_box(mask) -> tuple[int, int, int, int] | None:
    """Tight (x0, y0, x1, y1) bounding box of nonzero pixels, or None when empty."""
    import numpy as np

    m = np.asarray(mask)
    xs, ys = np.flatnonzero(m.any(axis=0)), np.flatnonzero(m.any(axis=1))
    if not xs.size:
        return None
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def figure_height(image) -> float:
    """Height of the foreground figure in pixels (full image height if empty)."""
    import numpy as np

    arr = _as_array(image)
    fg = figure_mask(arr, fill_holes=True, inner_sheet=False)
    rows = np.flatnonzero(fg.sum(axis=1) > 2)
    return float(rows[-1] - rows[0] + 1) if len(rows) else float(arr.shape[0])


def inspect_figure(
    rgba,
    *,
    bg_tol_min: float = 0.012,
    bg_tol_max: float = 0.06,
    shadow_chroma: float = 0.02,
    shadow_depth: float = 0.25,
    shadow_band: float = 0.08,
    speck_distance: float = 0.06,
    speck_reach: int = 24,
) -> dict:
    """Rich Oklab flat-backdrop decomposition (fg, raw, bg, envelope, shade) for reference checks.

    Uses dominant quantised Oklab border colour, border flood-fill, neutral floor-shadow stripping,
    and closed-outline island preservation (e.g. pale lace on white backdrops).
    """
    import numpy as np

    arr = _as_array(rgba)
    if has_transparency(arr):
        alpha = arr[..., 3]
        fg = clean_mask(alpha >= 128, min_ratio=0.0005, min_px=16, relative_to="foreground", keep_largest=True)
        return {
            "fg": fg,
            "raw": (alpha >= 128) | fg,
            "bg": None,
            "envelope": envelope(fg, speck_reach),
            "shade": np.zeros(alpha.shape, dtype=bool),
        }

    rgb = arr[..., :3]
    h, w = rgb.shape[:2]
    pad = max(1, min(4, h // 16, w // 16))
    border = _srgb_to_oklab(_border_ring(rgb, width=pad))
    q = np.round(border / 0.02).astype(np.int32)
    _, inverse, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    ref = np.median(border[inverse.reshape(-1) == counts.argmax()], axis=0)
    near = border[np.linalg.norm(border - ref, axis=-1) <= 0.08]
    ref = np.median(near, axis=0)
    noise = float(np.percentile(np.linalg.norm(near - ref, axis=-1), 99))
    tol = float(np.clip(2.5 * noise + 0.01, bg_tol_min, bg_tol_max))

    def classify(band):
        lab = _srgb_to_oklab(band)
        dist = np.linalg.norm(lab - ref, axis=-1)
        chroma = np.linalg.norm(lab[..., 1:] - ref[1:], axis=-1)
        shade = (chroma <= shadow_chroma) & (lab[..., 0] < ref[0]) & (ref[0] - lab[..., 0] <= shadow_depth)
        return dist <= tol, dist > max(speck_distance, tol), shade

    near_ref, raw, shade = _by_colour(classify, rgb)
    ground = _border_flood(near_ref)
    fg = clean_mask(~ground, min_ratio=0.0005, min_px=16, relative_to="foreground", keep_largest=True)
    rows = np.flatnonzero(fg.any(axis=1))
    low = np.zeros_like(fg)
    if len(rows):
        top, bottom = int(rows[0]), int(rows[-1])
        low[int(bottom - shadow_band * (bottom - top)) :, :] = True
        shadow = _border_flood(ground | (shade & low)) & ~ground
        if shadow.any():
            fg = clean_mask(fg & ~shadow, min_ratio=0.0005, min_px=16, relative_to="foreground", keep_largest=True)
    env8 = envelope(fg, 8)
    fg = fg | (raw & env8 & ~(shade & low if len(rows) else shade))
    bg_rgb = tuple(
        int(x)
        for x in np.median(
            np.concatenate([rgb[:pad].reshape(-1, 3), rgb[-pad:].reshape(-1, 3)], axis=0),
            axis=0,
        )
    )
    return {
        "fg": fg,
        "raw": raw | fg,
        "bg": bg_rgb,
        "envelope": envelope(fg, speck_reach),
        "shade": shade,
    }


def extract_foreground(rgba, *, cutout_opaque: bool = False):
    """Return (cleaned_rgba, fg_bool_mask, bg_rgb_tuple_or_None) for view placement and flat cutouts."""
    import numpy as np

    arr = _as_array(rgba)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        out = np.dstack([arr, np.full(arr.shape[:2], 255, dtype=np.uint8)])
    else:
        out = arr.copy()
    h, w = out.shape[:2]
    if has_transparency(out):
        raw_mask = out[:, :, 3] >= 128
        fg_mask = clean_mask(raw_mask, min_ratio=0.0005, min_px=16, relative_to="foreground", keep_largest=True)
        dropped = raw_mask & ~fg_mask
        if dropped.any():
            out[:, :, 3] = np.where(dropped, 0, out[:, :, 3])
        return out, fg_mask, None

    pad = max(1, min(4, h // 16, w // 16))
    border = _border_ring(out[..., :3], width=pad)
    bg_rgb = tuple(int(round(v)) for v in np.median(border, axis=0))
    border_lab = _srgb_to_oklab(border.reshape(-1, 1, 3)).reshape(-1, 3)
    bg_lab = np.median(border_lab, axis=0)
    border_dist = np.linalg.norm(border_lab - bg_lab, axis=-1)
    tol = float(max(0.045, min(0.14, np.percentile(border_dist, 90) * 2.5 + 0.03)))
    dist = _distance(_srgb_to_oklab, out[..., :3], bg_lab) if cutout_opaque else None
    bg_bool = _near(_srgb_to_oklab, out[..., :3], bg_lab, tol) if dist is None else dist <= tol
    if h >= 32 and w >= 32:
        for q in (10, 90):
            mode_c = np.percentile(border_lab, q, axis=0)
            if float(np.linalg.norm(mode_c - bg_lab)) > 0.05:
                inliers = np.linalg.norm(border_lab - mode_c, axis=-1) <= 0.055
                if float(inliers.mean()) >= 0.14:
                    c_med = np.median(border_lab[inliers], axis=0)
                    bg_bool |= _near(_srgb_to_oklab, out[..., :3], c_med, 0.06)
                    if dist is not None:
                        dist = np.minimum(dist, _distance(_srgb_to_oklab, out[..., :3], c_med))
    ground = _border_flood(bg_bool)
    fg_mask = ~ground if ground.any() else ~bg_bool
    fg_mask = clean_mask(fg_mask, min_ratio=0.0005, min_px=16, relative_to="foreground", keep_largest=True)
    if cutout_opaque and fg_mask.any() and not fg_mask.all():
        soft = np.clip((dist - tol * 0.75) / max(1e-4, tol * 0.45), 0.0, 1.0)
        alpha_f = np.where(fg_mask, np.maximum(soft, 0.92), soft * 0.25)
        out[:, :, 3] = np.where(fg_mask, np.rint(alpha_f * 255.0), 0).clip(0, 255).astype(np.uint8)
        return out, fg_mask, None
    return out, fg_mask, bg_rgb

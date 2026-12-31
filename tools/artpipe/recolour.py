"""Unified CPU recolour building block (block 5).

Supports deterministic colour changes inside an optional grayscale/binary mask:
- ``shift``: perceptual shift in CIE L*a*b* (Cartesian [dL, da, db] or LCh
  lightness/chroma/hue) or Oklab / Oklch, preserving shading.
- ``map``: map to a colour or palette (nearest swatch in Oklab/Lab/sRGB, or
  1-to-1 source_palette -> palette cluster shift, or midtone luminance tint
  ramp, or reference-region statistical transfer, or multi-channel RGB weight
  mask tint), optionally keeping shading (linear sRGB relative luminance Y).
- ``lock`` / ``quantise``: exact snap of every selected active pixel to an
  explicit palette or N-colour k-means++ fitted palette, with dithering
  (``none``, ``ordered`` 8x8 Bayer, or serpentine ``floyd_steinberg``), optional
  alpha binarisation + Oklab defringe, and optional mode-P indexed PNG export.
- ``key``: fill closed 4-connected line-art regions from a painted key image or
  registered (key_ink, key_paint) cel pair while preserving ink pixels.

Heavy libraries (NumPy, Pillow, SciPy) are imported lazily inside runtime
functions so planning and CLI startup remain stdlib-only.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

MODES = ("shift", "map", "lock", "quantise", "key")
SPACES = ("oklab", "lab", "srgb")
DITHERS = ("none", "ordered", "floyd_steinberg")
HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

# 8x8 Bayer threshold matrix indices (0..63); thresholds are (v + 0.5) / 64.0.
_BAYER8_TUPLE = (
    (0, 32, 8, 40, 2, 34, 10, 42),
    (48, 16, 56, 24, 50, 18, 58, 26),
    (12, 44, 4, 36, 14, 46, 6, 38),
    (60, 28, 52, 20, 62, 30, 54, 22),
    (3, 35, 11, 43, 1, 33, 9, 41),
    (51, 19, 59, 27, 49, 17, 57, 25),
    (15, 47, 7, 39, 13, 45, 5, 37),
    (63, 31, 55, 23, 61, 29, 53, 21),
)


def _is_num(value) -> bool:
    return type(value) in (int, float)


def parse_palette(colors, *, max_colors: int = 1024, label: str = "palette") -> list[str]:
    """Validate a non-empty list of #rrggbb hex colours and return lowercase strings."""
    if not isinstance(colors, (list, tuple)) or not 1 <= len(colors) <= max_colors:
        raise ValueError(f"expected 1 to {max_colors} #rrggbb colors in {label}")
    if any(not isinstance(c, str) or not HEX_RE.fullmatch(c.strip()) for c in colors):
        raise ValueError(f"{label} must be a #rrggbb hex string")
    return [c.strip().lower() for c in colors]


def palette_to_rgb(colors) -> "np.ndarray":
    """Convert a list of #rrggbb strings or (R, G, B) triplets into an (N, 3) uint8 array."""
    import numpy as np
    from checks import colour

    if isinstance(colors, np.ndarray):
        arr = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
        if len(arr) == 0:
            raise ValueError("palette must not be empty")
        return arr
    rows = [colour.hex_to_rgb(c) if isinstance(c, str) else tuple(int(v) for v in c[:3]) for c in colors]
    if not rows:
        raise ValueError("palette must not be empty")
    return np.asarray(rows, dtype=np.uint8).reshape(-1, 3)


def _to_space(rgb_u8, space: str):
    import numpy as np
    from checks import colour

    if space == "oklab":
        return colour.srgb_to_oklab(rgb_u8, scale="byte")
    if space == "lab":
        return colour.srgb_to_lab(rgb_u8, scale="byte")
    if space == "srgb":
        return np.asarray(rgb_u8, dtype=np.float64)
    raise ValueError(f"unknown colour space {space!r}; choose from {SPACES}")


# ---------------------------------------------------------------------------
# 1. Perceptual shift (Lab / Oklab, Cartesian & cylindrical LCh / Oklch)
# ---------------------------------------------------------------------------

def shift_colours(
    rgb_pixels,
    *,
    shift=None,
    hue: float = 0.0,
    chroma: float = 0.0,
    chroma_scale: float = 1.0,
    lightness: float = 0.0,
    space: str = "lab",
    weights=None,
):
    """Apply a perceptual colour shift to (..., 3) uint8 sRGB pixels.

    When ``weights`` (in [0, 1], shape ``rgb_pixels.shape[:-1]``) is supplied,
    perceptual offsets scale by ``w`` and ``chroma_scale`` scales by ``chroma_scale ** w``
    so soft-feathered masks interpolate in Lab/Oklab/LCh/Oklch and invert algebraically.
    ``lightness`` counts from -100 to 100 in both spaces.
    """
    import numpy as np
    from checks import colour

    if space not in ("lab", "oklab"):
        raise ValueError("shift space must be 'lab' or 'oklab'")
    arr = np.asarray(rgb_pixels, dtype=np.uint8)
    if arr.size == 0:
        return arr.copy()

    if space == "oklab":
        lightness = float(lightness) / 100      # its own L runs from 0 to 1
    w = None if weights is None else np.clip(np.asarray(weights, dtype=np.float64), 0.0, 1.0)
    coords = colour.srgb_to_lab(arr, scale="byte") if space == "lab" else colour.srgb_to_oklab(arr, scale="byte")
    if shift is not None:
        d = np.asarray(shift, dtype=np.float64)
        if d.shape != (3,):
            raise ValueError("shift must be a 3-element [dL, da, db] offset")
        coords = coords + (d if w is None else (w[..., None] * d))

    has_polar = (hue != 0.0) or (chroma != 0.0) or (chroma_scale != 1.0) or (lightness != 0.0)
    if has_polar:
        lch = colour.lab_to_lch(coords) if space == "lab" else colour.oklab_to_oklch(coords)
        L, C, H = lch[..., 0], lch[..., 1], lch[..., 2]
        achromatic_eps = 1.0 if space == "lab" else 0.004
        chromatic = C > achromatic_eps
        cs = float(chroma_scale)
        if w is None:
            L_new = L + float(lightness)
            C_scaled = C * max(0.0, cs)
            d_chroma = float(chroma)
            d_hue = float(hue)
        else:
            L_new = L + w * float(lightness)
            cs_w = np.where(w <= 0.0, 1.0, (cs ** w) if cs > 0.0 else 0.0)
            C_scaled = C * cs_w
            d_chroma = w * float(chroma)
            d_hue = w * float(hue)
        C_new = np.where(
            chromatic,
            np.maximum(0.0, C_scaled + d_chroma),
            np.minimum(C, np.maximum(0.0, C_scaled)),
        )
        H_new = np.where(chromatic, (H + d_hue) % 360.0, H)
        lch_new = np.stack([L_new, C_new, H_new], axis=-1)
        coords = colour.lch_to_lab(lch_new) if space == "lab" else colour.oklch_to_oklab(lch_new)

    if space == "lab":
        return colour.lab_to_srgb(coords)
    return colour.oklab_to_srgb(coords)


# ---------------------------------------------------------------------------
# 2. Shading preservation, palette mapping, cluster shift, reference transfer & tint
# ---------------------------------------------------------------------------

def preserve_shading_linear(source_rgb, target_rgb, *, float32_compat: bool = False):
    """Adjust target_rgb towards black or white in linear sRGB to match source_rgb luminance Y."""
    import numpy as np
    from checks import colour

    if float32_compat:
        u_src = np.asarray(source_rgb, dtype=np.float32) / np.float32(255.0)
        u_tgt = np.asarray(target_rgb, dtype=np.float32) / np.float32(255.0)
        lin_src = np.where(u_src <= np.float32(0.04045), u_src / np.float32(12.92),
                           ((u_src + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4))
        rgb = np.where(u_tgt <= np.float32(0.04045), u_tgt / np.float32(12.92),
                       ((u_tgt + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4))
        y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        wanted = (lin_src @ y)[..., None]
        current = (rgb @ y)[..., None]
        end = (wanted > current).astype(np.float32)
        scale = np.abs(wanted - current) / np.maximum(np.abs(end - current), np.float32(1e-8))
        rgb = np.clip(rgb + (end - rgb) * scale, np.float32(0.0), np.float32(1.0))
        enc = np.float32(255.0) * np.where(
            rgb <= np.float32(0.0031308),
            rgb * np.float32(12.92),
            np.float32(1.055) * (rgb ** np.float32(1.0 / 2.4)) - np.float32(0.055),
        )
        return np.rint(enc).astype(np.uint8)

    lin_src = colour.srgb_to_linear(source_rgb, scale="byte")
    rgb = colour.srgb_to_linear(target_rgb, scale="byte")
    y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    wanted = (lin_src @ y)[..., None]
    current = (rgb @ y)[..., None]
    end = (wanted > current).astype(np.float64)
    scale = np.abs(wanted - current) / np.maximum(np.abs(end - current), 1e-8)
    out_lin = np.clip(rgb + (end - rgb) * scale, 0.0, 1.0)
    return np.rint(colour.linear_to_srgb_unit(out_lin) * 255.0).astype(np.uint8)


def shift_clusters_lab(rgb_pixels, source_lab, target_lab, *, shifts_lab=None):
    """Assign each pixel to its nearest source_lab cluster and add (target_lab - source_lab) in CIE Lab."""
    import numpy as np
    from checks import colour

    arr = np.asarray(rgb_pixels, dtype=np.uint8)
    shape = arr.shape
    flat = arr.reshape(-1, 3)
    if len(flat) == 0:
        return arr.copy()
    src_c = np.asarray(source_lab, dtype=np.float64).reshape(-1, 3)
    lab = colour.srgb_to_lab(flat, scale="byte")
    if shifts_lab is None:
        tgt_c = np.asarray(target_lab, dtype=np.float64).reshape(-1, 3)
        if len(src_c) != len(tgt_c):
            raise ValueError("source_lab and target_lab must have equal length")
        shifts = tgt_c - src_c
    else:
        shifts = np.asarray(shifts_lab, dtype=np.float64).reshape(-1, 3)
    assign = ((lab[:, None, :] - src_c[None, :, :]) ** 2).sum(axis=-1).argmin(axis=1)
    shifted = lab + shifts[assign]
    return colour.lab_to_srgb(shifted).reshape(shape)


MAP_GROUPS = 24          # colours a picture is reduced to before each is given its target
MAP_ALIKE = 0.05         # Oklab distance up to which such colours are one area with its grain and shading


def _map_targets(colours, count, pal_rgb, space):
    """The target for each colour. An area half way between two targets would break into blotches of both, so
    similar colours take the target of their common mean."""
    import numpy as np
    from scipy.cluster.hierarchy import fcluster, linkage

    here, targets = _to_space(colours, space), _to_space(pal_rgb, space)
    if len(colours) <= MAP_GROUPS:
        return _nearest_indices(here, targets)
    groups = fit_palette(colours.repeat(count, axis=0), MAP_GROUPS, accents=True)
    at = _nearest_indices(_to_space(colours, "oklab"), _to_space(groups, "oklab"))
    if len(groups) > 1:
        at = fcluster(linkage(_to_space(groups, "oklab"), "complete"), MAP_ALIKE, "distance")[at] - 1
    total = np.maximum(np.bincount(at, count), 1)
    mean = np.stack([np.bincount(at, count * here[:, c]) for c in range(3)], 1) / total[:, None]
    return _nearest_indices(mean, targets)[at]


def map_colours(
    rgb_pixels,
    palette,
    *,
    source_palette=None,
    keep_shading: bool = True,
    space: str = "oklab",
    legacy_srgb_compat: bool = False,
):
    """Map (..., 3) uint8 pixels to a target colour or palette, optionally keeping shading.

    Without `source_palette`, similar colours are grouped first and each group takes the nearest target."""
    import numpy as np
    from checks import colour

    arr = np.asarray(rgb_pixels, dtype=np.uint8)
    shape = arr.shape
    flat = arr.reshape(-1, 3)
    if len(flat) == 0:
        return arr.copy()

    pal_rgb = palette_to_rgb(palette)
    if source_palette is not None:
        src_rgb = palette_to_rgb(source_palette)
        if len(src_rgb) != len(pal_rgb):
            raise ValueError("source_palette and palette must have equal length")
        use_space = "lab" if space == "srgb" else space
        src_coords = _to_space(src_rgb, use_space)
        tgt_coords = _to_space(pal_rgb, use_space)
        px_coords = _to_space(flat, use_space)
        assign = ((px_coords[:, None, :] - src_coords[None, :, :]) ** 2).sum(axis=-1).argmin(axis=1)
        if not keep_shading:
            return pal_rgb[assign].reshape(shape)
        shifted = px_coords + (tgt_coords - src_coords)[assign]
        out = colour.lab_to_srgb(shifted) if use_space == "lab" else colour.oklab_to_srgb(shifted)
        return out.reshape(shape)

    if legacy_srgb_compat:
        colors_f = pal_rgb.astype(np.float32)
        source_f = flat.astype(np.float32)
        matched_f = np.broadcast_to(colors_f[0], source_f.shape)
        if len(colors_f) > 1:
            matched_f = matched_f.copy()
            best = np.full(len(source_f), np.inf, dtype=np.float32)
            for c in colors_f:
                diff = source_f - c
                dist = np.einsum("ij,ij->i", diff, diff)
                closer = dist < best
                matched_f[closer] = c
                best[closer] = dist[closer]
        if keep_shading:
            return preserve_shading_linear(flat, matched_f, float32_compat=True).reshape(shape)
        return np.rint(matched_f).astype(np.uint8).reshape(shape)

    if len(pal_rgb) == 1:
        matched = np.broadcast_to(pal_rgb[0], flat.shape).copy()
    else:
        colours, which, count = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
        matched = pal_rgb[_map_targets(colours, count, pal_rgb, space)[which.reshape(-1)]]

    if keep_shading:
        return preserve_shading_linear(flat, matched).reshape(shape)
    return matched.reshape(shape)


def match_reference(rgb_pixels, ref_rgb_pixels, *, space: str = "lab", keep_shading: bool = False):
    """Transfer per-channel mean and spread from reference pixels onto selected pixels."""
    import numpy as np
    from checks import colour

    arr = np.asarray(rgb_pixels, dtype=np.uint8)
    ref = np.asarray(ref_rgb_pixels, dtype=np.uint8).reshape(-1, 3)
    if len(ref) == 0:
        raise ValueError("reference selection must contain at least one pixel")
    shape = arr.shape
    flat = arr.reshape(-1, 3)
    if len(flat) == 0:
        return arr.copy()

    if space == "oklab":
        src_c = colour.srgb_to_oklab(flat, scale="byte")
        want_c = colour.srgb_to_oklab(ref, scale="byte")
        out = (src_c - src_c.mean(0)) / np.maximum(src_c.std(0), 1e-4) * want_c.std(0) + want_c.mean(0)
        if keep_shading:
            out[:, 0] = src_c[:, 0]
        else:
            out[:, 0] = np.clip(out[:, 0], 0.0, 1.0)
        return colour.oklab_to_srgb(out).reshape(shape)

    if space != "lab":
        raise ValueError("match_reference space must be 'lab' or 'oklab'")
    src_c = colour.srgb_to_lab(flat, scale="byte")
    want_c = colour.srgb_to_lab(ref, scale="byte")
    out = (src_c - src_c.mean(0)) / np.maximum(src_c.std(0), 1e-3) * want_c.std(0) + want_c.mean(0)
    if keep_shading:
        out[:, 0] = src_c[:, 0]
    else:
        out[:, 0] = np.clip(out[:, 0], 0.0, 100.0)
    return colour.lab_to_srgb(out).reshape(shape)


def tint_image(image, mid_color: str, *, black: str = "black", white: str = "white"):
    """Monochrome luminance ramp tint preserving black and white endpoints (consolidates input_tint)."""
    from PIL import ImageOps

    has_alpha = image.mode == "RGBA"
    alpha = image.getchannel("A") if has_alpha else None
    tinted = ImageOps.colorize(image.convert("L"), black, white, mid=mid_color)
    if has_alpha:
        tinted = tinted.convert("RGBA")
        tinted.putalpha(alpha)
    return tinted


def paint_layers(source, entries, resolve=None):
    """Paint an ordered list of (rule_dict, coverage_L_image) layers over source RGBA."""
    import numpy as np
    from PIL import Image

    delta = Image.new("RGBA", source.size)
    for item, coverage in entries:
        box = coverage.getbbox()
        if box is None:
            continue
        data = np.array(source.crop(box))
        visible = np.asarray(coverage.crop(box))
        data[..., 3] = visible
        inside = visible > 0
        if "match" in item:
            ref = item["match"]
            with Image.open(resolve(ref["image"])) as im, Image.open(resolve(ref["mask"])) as m:
                ref_img, keep = np.asarray(im.convert("RGB")), np.asarray(m.convert("L"))
            if keep.shape != ref_img.shape[:2] or not keep.any():
                raise ValueError("match mask must match its image and select the element")
            data[inside, :3] = match_reference(data[inside, :3], ref_img[keep > 127], space="lab", keep_shading=False)
        elif "shift" in item:
            data[inside, :3] = shift_colours(data[inside, :3], shift=item["shift"], space="lab")
        else:
            pal = [item["color"]] if "color" in item else item["palette"]
            data[inside, :3] = map_colours(
                data[inside, :3],
                pal,
                keep_shading=bool(item.get("preserve_luminance", False)),
                legacy_srgb_compat=True,
            )
        delta.alpha_composite(Image.fromarray(data), dest=box[:2])
    return delta


def apply_tint_mask(image, mask, colors, *, keep_shading: bool = False):
    """Apply an up-to-3-channel RGB tint weight mask with palette colours, preserving alpha (modsprite)."""
    import numpy as np
    from PIL import Image

    cols = np.asarray(palette_to_rgb(colors), dtype=np.float32)
    weights = np.asarray(mask, dtype=np.float32)[:, :, : len(cols)] / 255.0
    total = weights.sum(axis=2, keepdims=True)
    src_rgb = np.asarray(image.convert("RGB"))
    target_mix = weights @ cols / np.maximum(total, 1.0)
    if keep_shading:
        active = (total[..., 0] > 0)
        if np.any(active):
            shaded = preserve_shading_linear(
                src_rgb[active],
                np.rint(target_mix[active]).clip(0, 255).astype(np.uint8),
            ).astype(np.float32)
            target_mix = target_mix.copy()
            target_mix[active] = shaded
        rgb = src_rgb * np.maximum(1.0 - total, 0.0) + target_mix * np.minimum(total, 1.0)
    else:
        rgb = src_rgb * np.maximum(1.0 - total, 0.0) + weights @ cols / np.maximum(total, 1.0)
    painted = Image.fromarray(np.rint(rgb).clip(0, 255).astype("uint8"))
    if "A" in image.getbands():
        painted.putalpha(image.getchannel("A"))
    return painted


# ---------------------------------------------------------------------------
# 3. Palette fitting, locking (none / ordered / Floyd-Steinberg dither) & indexed PNG
# ---------------------------------------------------------------------------

def _nearest_indices(px_coords, pal_coords, chunk: int = 8192):
    import numpy as np

    nearest = np.empty(len(px_coords), dtype=np.int32)
    for start in range(0, len(px_coords), chunk):
        sub = px_coords[start : start + chunk]
        diff = sub[:, None, :] - pal_coords[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        nearest[start : start + chunk] = np.argmin(d2, axis=1)
    return nearest


def fit_palette(rgb_pixels, k: int, seed: int = 42, max_iter: int = 50, *, space: str = "oklab", accents: bool = False):
    """Compute a deterministic k-colour sRGB uint8 palette via weighted k-means++ in Oklab or Lab.

    Plain k-means spends a small palette on shades of the largest area, so a coloured thing in a grey scene
    turns grey. `accents` counts a hue difference three times and an area less than in proportion."""
    import numpy as np
    from checks import colour

    if type(k) is not int or not 1 <= k <= 1024:
        raise ValueError("palette colour count k must be an integer in 1..1024")
    if space not in ("oklab", "lab"):
        raise ValueError("fit_palette space must be 'oklab' or 'lab'")
    pixels = np.asarray(rgb_pixels, dtype=np.uint8).reshape(-1, 3)
    if len(pixels) == 0:
        return np.zeros((0, 3), dtype=np.uint8)

    packed = (
        (pixels[:, 0].astype(np.int32) << 16)
        | (pixels[:, 1].astype(np.int32) << 8)
        | pixels[:, 2].astype(np.int32)
    )
    uniq_packed, counts = np.unique(packed, return_counts=True)
    uniq_rgb = np.stack(
        [(uniq_packed >> 16) & 255, (uniq_packed >> 8) & 255, uniq_packed & 255],
        axis=-1,
    ).astype(np.uint8)

    to_sp = (lambda a: colour.srgb_to_oklab(a, scale="byte")) if space == "oklab" else (
        lambda a: colour.srgb_to_lab(a, scale="byte")
    )
    from_sp = colour.oklab_to_srgb if space == "oklab" else colour.lab_to_srgb

    if len(uniq_rgb) <= k:
        lab = to_sp(uniq_rgb)
        order = np.lexsort((uniq_packed, np.round(lab[:, 0], 8)))
        return uniq_rgb[order]

    # Cap k-means++ working set on continuous-tone multi-megapixel images (which can hold >400k
    # unique 24-bit colours) by 5-bit-per-channel perceptual histogram binning (<=32,768 bins,
    # <0.5 dE bin radius), while keeping <=16,384 unique-colour images 100% unbinned.
    if len(uniq_rgb) > (max(k, 256) if accents else 16384):
        r_u = (uniq_packed >> 16) & 255
        g_u = (uniq_packed >> 8) & 255
        b_u = uniq_packed & 255
        q_key = ((r_u >> 3) << 10) | ((g_u >> 3) << 5) | (b_u >> 3)
        uq, inv = np.unique(q_key, return_inverse=True)
        w_raw = counts.astype(np.float64)
        w_bin = np.bincount(inv, weights=w_raw)
        r_mean = np.rint(np.bincount(inv, weights=w_raw * r_u) / w_bin).clip(0, 255).astype(np.uint8)
        g_mean = np.rint(np.bincount(inv, weights=w_raw * g_u) / w_bin).clip(0, 255).astype(np.uint8)
        b_mean = np.rint(np.bincount(inv, weights=w_raw * b_u) / w_bin).clip(0, 255).astype(np.uint8)
        uniq_rgb = np.stack([r_mean, g_mean, b_mean], axis=-1)
        weights = w_bin
        if len(uniq_rgb) <= k:
            lab = to_sp(uniq_rgb)
            packed_b = (r_mean.astype(np.int32) << 16) | (g_mean.astype(np.int32) << 8) | b_mean.astype(np.int32)
            order = np.lexsort((packed_b, np.round(lab[:, 0], 8)))
            return uniq_rgb[order]
    else:
        weights = counts.astype(np.float64)

    pts = to_sp(uniq_rgb)
    area, stretch = weights, np.ones(3)
    if accents:
        weights, stretch = weights ** 0.75, np.array([1.0, 3.0, 3.0])
        pts = pts * stretch
    rng = np.random.default_rng(seed)

    def _normalized_probs(raw_w):
        w_pos = np.maximum(np.asarray(raw_w, dtype=np.float64), 0.0)
        total_w = float(w_pos.sum())
        if not np.isfinite(total_w) or total_w <= 1e-18:
            return None
        p = w_pos / total_w
        if abs(float(p.sum()) - 1.0) > 1e-15:
            p = p / float(p.sum())
        return p

    centroids = np.empty((k, 3), dtype=np.float64)
    probs = _normalized_probs(weights)
    first = int(rng.choice(len(pts), p=probs)) if probs is not None else 0
    centroids[0] = pts[first]
    min_d2 = np.sum((pts - centroids[0]) ** 2, axis=1)

    for idx in range(1, k):
        p_next = _normalized_probs(weights * min_d2)
        if p_next is None:
            pick = int(np.argmax(min_d2))
        else:
            pick = int(rng.choice(len(pts), p=p_next))
        centroids[idx] = pts[pick]
        d2 = np.sum((pts - centroids[idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    labels = np.full(len(pts), -1, dtype=np.int32)
    for _ in range(max_iter):
        diff = pts[:, None, :] - centroids[None, :, :]
        d2_mat = np.sum(diff * diff, axis=2)
        new_labels = np.argmin(d2_mat, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        min_assigned = d2_mat[np.arange(len(pts)), labels]
        for c in range(k):
            m = labels == c
            if np.any(m):
                w_c = weights[m]
                centroids[c] = (pts[m] * w_c[:, None]).sum(axis=0) / w_c.sum()
            else:
                far = int(np.argmax(weights * min_assigned))
                centroids[c] = pts[far]
                min_assigned[far] = 0.0

    if accents:  # each swatch is the true mean colour of its share of the picture
        for c in range(k):
            m = labels == c
            if np.any(m):
                centroids[c] = np.average(pts[m], axis=0, weights=area[m])
    pal_rgb = from_sp(centroids / stretch)
    pal_packed = (
        (pal_rgb[:, 0].astype(np.int32) << 16)
        | (pal_rgb[:, 1].astype(np.int32) << 8)
        | pal_rgb[:, 2].astype(np.int32)
    )
    uniq_pal_packed = np.unique(pal_packed)
    dedup_rgb = np.stack(
        [(uniq_pal_packed >> 16) & 255, (uniq_pal_packed >> 8) & 255, uniq_pal_packed & 255],
        axis=-1,
    ).astype(np.uint8)
    dedup_lab = to_sp(dedup_rgb)
    order = np.lexsort((uniq_pal_packed, np.round(dedup_lab[:, 0], 8)))
    return dedup_rgb[order]


def defringe_rgba(rgba, *, alpha_threshold: int = 128):
    """Strip background matte fringe via canonical `cutout.defringe_rgba`."""
    import cutout

    return cutout.defringe_rgba(rgba, alpha_threshold=alpha_threshold)


def _ordered_dither_indices(active_rgb, active_y, active_x, pal_rgb, space: str, chunk: int = 8192):
    """Pairwise 8x8 Bayer ordered dithering in perceptual space; on-palette pixels never stipple."""
    import numpy as np

    n = len(active_rgb)
    if len(pal_rgb) == 1 or n == 0:
        return np.zeros(n, dtype=np.int32)

    px_c = _to_space(active_rgb, space)
    pal_c = _to_space(pal_rgb, space)
    bayer = (np.asarray(_BAYER8_TUPLE, dtype=np.float64) + 0.5) / 64.0
    thresholds = bayer[active_y & 7, active_x & 7]

    chosen = np.empty(n, dtype=np.int32)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        sub = px_c[start:end]
        diff = sub[:, None, :] - pal_c[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        if len(pal_c) == 2:
            idx1 = np.argmin(d2, axis=1)
            idx2 = 1 - idx1
        else:
            part = np.argpartition(d2, 1, axis=1)[:, :2]
            d_first = d2[np.arange(end - start), part[:, 0]]
            d_second = d2[np.arange(end - start), part[:, 1]]
            swap = d_second < d_first
            idx1 = np.where(swap, part[:, 1], part[:, 0])
            idx2 = np.where(swap, part[:, 0], part[:, 1])

        c1 = pal_c[idx1]
        c2 = pal_c[idx2]
        seg = c2 - c1
        seg_d2 = np.sum(seg * seg, axis=1)
        proj = np.sum((sub - c1) * seg, axis=1) / np.maximum(seg_d2, 1e-12)
        t = np.clip(proj, 0.0, 0.5)
        chosen[start:end] = np.where(t > thresholds[start:end], idx2, idx1)
    return chosen


def _floyd_steinberg_lock(rgba_crop, active_crop, pal_rgb, space: str):
    """Serpentine Floyd-Steinberg error diffusion in linear sRGB, confined strictly to active_crop."""
    import numpy as np
    from checks import colour

    h, w = active_crop.shape
    if len(pal_rgb) == 1:
        out = rgba_crop[:, :, :3].copy()
        out[active_crop] = pal_rgb[0]
        return out

    lin_img = colour.srgb_to_linear(rgba_crop[:, :, :3], scale="byte")
    pal_lin = colour.srgb_to_linear(pal_rgb, scale="byte")
    buf_r = lin_img[:, :, 0].ravel().tolist()
    buf_g = lin_img[:, :, 1].ravel().tolist()
    buf_b = lin_img[:, :, 2].ravel().tolist()
    act = active_crop.ravel().tolist()

    # Pre-unpack palette in linear sRGB (perceptually uniform enough for bounded local error diffusion,
    # or weighted perceptual linear RGB) so nearest lookup in Python 3.12 runs at ~15M ops/s.
    if space == "srgb":
        # Linear RGB Euclidean
        pr = pal_lin[:, 0].tolist()
        pg = pal_lin[:, 1].tolist()
        pb = pal_lin[:, 2].tolist()
        use_oklab = False
    else:
        pal_ok = colour.srgb_to_oklab(pal_rgb, scale="byte")
        ok_l = pal_ok[:, 0].tolist()
        ok_a = pal_ok[:, 1].tolist()
        ok_b = pal_ok[:, 2].tolist()
        pr = pal_lin[:, 0].tolist()
        pg = pal_lin[:, 1].tolist()
        pb = pal_lin[:, 2].tolist()
        use_oklab = True

    p_count = len(pal_rgb)
    out_idx = [-1] * (h * w)
    cbrt_fn = lambda v: (v ** (1.0 / 3.0)) if v > 0.0 else 0.0

    for y in range(h):
        row_off = y * w
        has_next = (y + 1) < h
        next_off = (y + 1) * w
        if (y & 1) == 0:
            xs = range(w)
            step = 1
        else:
            xs = range(w - 1, -1, -1)
            step = -1

        for x in xs:
            i = row_off + x
            if not act[i]:
                continue
            r = buf_r[i]
            g = buf_g[i]
            b = buf_b[i]
            rc = 0.0 if r < 0.0 else (1.0 if r > 1.0 else r)
            gc = 0.0 if g < 0.0 else (1.0 if g > 1.0 else g)
            bc = 0.0 if b < 0.0 else (1.0 if b > 1.0 else b)

            best_k = 0
            best_d = 1e30
            if use_oklab:
                l_ = cbrt_fn(0.4122214708 * rc + 0.5363325363 * gc + 0.0514459929 * bc)
                m_ = cbrt_fn(0.2119034982 * rc + 0.6806995451 * gc + 0.1073969566 * bc)
                s_ = cbrt_fn(0.0883024619 * rc + 0.2817188376 * gc + 0.6299787005 * bc)
                L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
                A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
                B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
                for k in range(p_count):
                    dl = L - ok_l[k]
                    da = A - ok_a[k]
                    db = B - ok_b[k]
                    d = dl * dl + da * da + db * db
                    if d < best_d:
                        best_d = d
                        best_k = k
            else:
                for k in range(p_count):
                    dr = rc - pr[k]
                    dg = gc - pg[k]
                    db = bc - pb[k]
                    d = dr * dr + dg * dg + db * db
                    if d < best_d:
                        best_d = d
                        best_k = k

            out_idx[i] = best_k
            # Bound diffused error to [-0.25, 0.25] per channel to prevent runaway ringing on out-of-gamut regions.
            er = rc - pr[best_k]
            eg = gc - pg[best_k]
            eb = bc - pb[best_k]
            er = -0.25 if er < -0.25 else (0.25 if er > 0.25 else er)
            eg = -0.25 if eg < -0.25 else (0.25 if eg > 0.25 else eg)
            eb = -0.25 if eb < -0.25 else (0.25 if eb > 0.25 else eb)

            nx = x + step
            if 0 <= nx < w:
                ni = row_off + nx
                if act[ni]:
                    buf_r[ni] += er * 0.4375
                    buf_g[ni] += eg * 0.4375
                    buf_b[ni] += eb * 0.4375
            if has_next:
                bx = x - step
                if 0 <= bx < w:
                    bi = next_off + bx
                    if act[bi]:
                        buf_r[bi] += er * 0.1875
                        buf_g[bi] += eg * 0.1875
                        buf_b[bi] += eb * 0.1875
                ci = next_off + x
                if act[ci]:
                    buf_r[ci] += er * 0.3125
                    buf_g[ci] += eg * 0.3125
                    buf_b[ci] += eb * 0.3125
                if 0 <= nx < w:
                    di = next_off + nx
                    if act[di]:
                        buf_r[di] += er * 0.0625
                        buf_g[di] += eg * 0.0625
                        buf_b[di] += eb * 0.0625

    idx_arr = np.asarray(out_idx, dtype=np.int32).reshape(h, w)
    out_rgb = rgba_crop[:, :, :3].copy()
    valid = idx_arr >= 0
    out_rgb[valid] = pal_rgb[idx_arr[valid]]
    return out_rgb


def lock_palette(
    rgba,
    palette_rgb,
    *,
    mask=None,
    dither: str = "none",
    space: str = "oklab",
    alpha_threshold: int | None = None,
    defringe: bool = False,
    require_opaque_only: bool = False,
):
    """Snap selected RGBA pixels strictly to palette_rgb (0 out-of-palette pixels)."""
    import numpy as np

    if dither not in DITHERS:
        raise ValueError(f"dither must be one of {DITHERS}")
    if space not in SPACES:
        raise ValueError(f"space must be one of {SPACES}")

    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError("expected (H, W, 4) uint8 RGBA array")
    is_empty_pal = isinstance(palette_rgb, np.ndarray) and palette_rgb.size == 0
    pal = np.zeros((0, 3), dtype=np.uint8) if is_empty_pal else palette_to_rgb(palette_rgb)

    work = defringe_rgba(arr, alpha_threshold=alpha_threshold or 128) if defringe else arr.copy()
    if mask is None:
        sel = np.ones(arr.shape[:2], dtype=bool)
    else:
        m = np.asarray(mask)
        sel = m if m.dtype == bool else (m > 0)

    out = arr.copy()
    if alpha_threshold is not None:
        if type(alpha_threshold) is not int or not 1 <= alpha_threshold <= 255:
            raise ValueError("alpha_threshold must be an integer in 1..255")
        keep_a = work[:, :, 3] >= alpha_threshold
        out[sel & (~keep_a)] = 0
        out[sel & keep_a, 3] = 255
        active = sel & keep_a
        if mask is None and not np.any(active) and not is_empty_pal:
            raise ValueError("no opaque pixels remain after alpha binarization")
    elif require_opaque_only:
        out = np.zeros_like(arr)
        active = sel & (work[:, :, 3] == 255)
        if not np.any(active) and not is_empty_pal:
            raise ValueError("no opaque pixels remain after alpha binarization")
        out[active, 3] = 255
    else:
        # Preserve exact source alpha bytes; lock every selected pixel with alpha > 0, zero RGB where alpha == 0.
        transparent_sel = sel & (work[:, :, 3] == 0)
        out[transparent_sel, :3] = 0
        active = sel & (work[:, :, 3] > 0)

    if not np.any(active) or len(pal) == 0:
        return out

    if dither == "none":
        px_c = _to_space(work[active, :3], space)
        pal_c = _to_space(pal, space)
        nearest = _nearest_indices(px_c, pal_c)
        out[active, :3] = pal[nearest]
    elif dither == "ordered":
        ys, xs = np.nonzero(active)
        indices = _ordered_dither_indices(work[active, :3], ys, xs, pal, space)
        out[active, :3] = pal[indices]
    else:
        ys, xs = np.nonzero(active)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        locked_crop = _floyd_steinberg_lock(
            work[y0:y1, x0:x1],
            active[y0:y1, x0:x1],
            pal,
            space,
        )
        sub_act = active[y0:y1, x0:x1]
        out_crop = out[y0:y1, x0:x1, :3]
        out_crop[sub_act] = locked_crop[sub_act]

    return out


def export_indexed_png(path: Path, rgba, *, palette_rgb=None, transparent_slot: int = 0, reserved: dict | None = None):
    """Write a verified mode-P indexed PNG with exact PLTE + tRNS round-trip verification."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(rgba, dtype=np.uint8).copy()
    if np.any((arr[:, :, 3] > 0) & (arr[:, :, 3] < 255)):
        raise ValueError("mode-P indexed PNG requires binary alpha (set alpha_threshold in 1..255)")
    arr[arr[:, :, 3] == 0] = 0

    reserved = reserved or {}
    if type(transparent_slot) is not int or not 0 <= transparent_slot <= 255:
        raise ValueError("transparent slot must be an integer in 0..255")
    colors: dict[int, tuple[int, int, int, int]] = {}
    for k, hx in reserved.items():
        slot = int(k)
        if not 0 <= slot <= 255 or slot == transparent_slot:
            raise ValueError("reserved slot out of range or collides with transparent slot")
        colors[slot] = (*bytes.fromhex(hx[1:]), 255)
    colors[transparent_slot] = (0, 0, 0, 0)

    slots = {c: k for k, c in colors.items()}
    free = iter(i for i in range(256) if i not in colors)

    def assign(color_rgba):
        if color_rgba not in slots:
            idx = next(free, None)
            if idx is None:
                raise ValueError("indexed palette exceeds 256 slots including reserved and transparent")
            colors[idx] = color_rgba
            slots[color_rgba] = idx
        return slots[color_rgba]

    if palette_rgb is not None:
        for rgb in palette_to_rgb(palette_rgb):
            assign((int(rgb[0]), int(rgb[1]), int(rgb[2]), 255))

    values, inverse = np.unique(arr.reshape(-1, 4), axis=0, return_inverse=True)
    lut = np.array([assign(tuple(int(x) for x in c)) for c in values], dtype=np.uint8)
    plane = lut[inverse].reshape(arr.shape[:2])

    table = [colors.get(i, (0, 0, 0, 255)) for i in range(256)]
    rgb_bytes = bytes(v for color in table for v in color[:3])
    alpha_bytes = bytes(color[3] for color in table)

    image = Image.fromarray(plane)
    image.putpalette(rgb_bytes)
    image.save(path, transparency=alpha_bytes)
    with Image.open(path) as saved:
        if (
            saved.mode != "P"
            or saved.getpalette() != list(rgb_bytes)
            or not np.array_equal(np.asarray(saved), plane)
            or not np.array_equal(np.asarray(saved.convert("RGBA")), arr)
        ):
            raise ValueError("indexed PNG round-trip verification failed")
    return {"transparent": transparent_slot, "palette": {str(i): list(c) for i, c in sorted(colors.items())}}


# ---------------------------------------------------------------------------
# 4. Anti-aliased boundary unmixing (prevents colour halos at hard mask edges)
# ---------------------------------------------------------------------------

def _apply_with_edge_unmix(source_rgba, mask_u8, recolour_fn, *, edge_unmix: bool = True, weighted_recolour_fn=None):
    """Apply recolour_fn inside mask_u8 > 0 with optional linear-light AA boundary unmixing."""
    import numpy as np
    from scipy import ndimage
    from checks import colour

    src = np.asarray(source_rgba, dtype=np.uint8)
    m_u8 = np.asarray(mask_u8, dtype=np.uint8)
    inside = m_u8 > 0
    if not np.any(inside):
        return src.copy()

    # Crop to mask bounding box so small selections run in microseconds.
    ys, xs = np.nonzero(inside)
    pad = 4
    h, w = src.shape[:2]
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)

    src_crop = src[y0:y1, x0:x1]
    m_crop = m_u8[y0:y1, x0:x1]
    in_crop = m_crop > 0

    direct_rgb = src_crop[:, :, :3].copy()
    direct_rgb[in_crop] = recolour_fn(src_crop[:, :, :3][in_crop])

    # Check if there are hard mask edges (m == 255) touching an opaque exterior (m == 0 & alpha > 0).
    ext_opaque = (m_crop == 0) & (src_crop[:, :, 3] > 0)
    hard_in = m_crop == 255
    if edge_unmix and np.any(ext_opaque) and np.any(hard_in):
        ring_in = hard_in & ndimage.binary_dilation(ext_opaque, iterations=2)
        # 1px erosion preserves thin 2-3px strokes/fronds; fall back to 2px deep_in where available.
        core_in = hard_in & (~ndimage.binary_dilation(ext_opaque, iterations=1))
        if not np.any(core_in):
            core_in = hard_in
        ring_out = ext_opaque & ndimage.binary_dilation(in_crop, iterations=2)
        if np.any(ring_in) and np.any(core_in) and np.any(ring_out):
            lin = colour.srgb_to_linear(src_crop[:, :, :3], scale="byte")
            gx = np.zeros(lin.shape[:2], dtype=np.float64)
            gy = np.zeros(lin.shape[:2], dtype=np.float64)
            if lin.shape[1] > 1:
                d_x = np.linalg.norm(lin[:, 1:] - lin[:, :-1], axis=-1)
                gx[:, 1:] = np.maximum(gx[:, 1:], d_x)
                gx[:, :-1] = np.maximum(gx[:, :-1], d_x)
            if lin.shape[0] > 1:
                d_y = np.linalg.norm(lin[1:, :] - lin[:-1, :], axis=-1)
                gy[1:, :] = np.maximum(gy[1:, :], d_y)
                gy[:-1, :] = np.maximum(gy[:-1, :], d_y)
            has_grad = np.maximum(gx, gy) > 0.02

            _, in_idx = ndimage.distance_transform_edt(~core_in, return_indices=True)
            _, out_idx = ndimage.distance_transform_edt(~ring_out, return_indices=True)

            by, bx = np.nonzero(ring_in & has_grad)
            if len(by):
                p_lin = lin[by, bx]
                ci = lin[in_idx[0, by, bx], in_idx[1, by, bx]]
                co = lin[out_idx[0, by, bx], out_idx[1, by, bx]]
                d = ci - co
                sep2 = np.sum(d * d, axis=-1)
                valid_sep = sep2 > 0.0025
                if np.any(valid_sep):
                    by, bx = by[valid_sep], bx[valid_sep]
                    p_lin, ci, co, d, sep2 = p_lin[valid_sep], ci[valid_sep], co[valid_sep], d[valid_sep], sep2[valid_sep]
                    t = np.clip(np.sum((p_lin - co) * d, axis=-1) / sep2, 0.0, 1.0)
                    proj_pt = co + t[:, None] * d
                    res = np.linalg.norm(p_lin - proj_pt, axis=-1)
                    aff = np.clip(1.0 - res / 0.10, 0.0, 1.0)
                    aa_sel = (aff > 0.25) & (t >= 0.06) & (t <= 0.94)
                    if np.any(aa_sel):
                        by, bx = by[aa_sel], bx[aa_sel]
                        p_lin, ci, co, t, aff = p_lin[aa_sel], ci[aa_sel], co[aa_sel], t[aa_sel], aff[aa_sel]
                        # Estimate unmixed pure interior colour before recolouring, then remix with C_out.
                        safe_t = np.maximum(t[:, None], 0.25)
                        unmixed_lin = np.where(
                            t[:, None] >= 0.25,
                            np.clip((p_lin - (1.0 - t[:, None]) * co) / safe_t, 0.0, 1.0),
                            np.clip(ci, 0.0, 1.0),
                        )
                        est_u8 = colour.linear_to_srgb(unmixed_lin)
                        rec_u8 = recolour_fn(est_u8)
                        rec_lin = colour.srgb_to_linear(rec_u8, scale="byte")
                        remixed_lin = t[:, None] * rec_lin + (1.0 - t[:, None]) * co
                        direct_lin = colour.srgb_to_linear(direct_rgb[by, bx], scale="byte")
                        final_lin = aff[:, None] * remixed_lin + (1.0 - aff[:, None]) * direct_lin
                        direct_rgb[by, bx] = colour.linear_to_srgb(final_lin)

    # Blend soft mask weights (0 < m_crop < 255) over source RGB while keeping exact source alpha!
    out = src.copy()
    out_crop = out[y0:y1, x0:x1]
    soft = (m_crop > 0) & (m_crop < 255)
    full = m_crop == 255
    if np.any(full):
        out_crop[full, :3] = direct_rgb[full]
    if np.any(soft):
        if weighted_recolour_fn is not None:
            out_crop[soft, :3] = weighted_recolour_fn(
                src_crop[soft, :3],
                m_crop[soft].astype(np.float64) / 255.0,
            )
        else:
            w_f = (m_crop[soft].astype(np.float32) / 255.0)[:, None]
            blended = np.rint(
                src_crop[soft, :3].astype(np.float32) * (1.0 - w_f)
                + direct_rgb[soft].astype(np.float32) * w_f
            ).clip(0, 255).astype(np.uint8)
            out_crop[soft, :3] = blended
    return out


# ---------------------------------------------------------------------------
# 5. Line-art colour key transfer (consolidates capabilities/inkpaint + direct key strokes)
# ---------------------------------------------------------------------------

def extract_closed_regions(rgba_or_path, paper=(255, 255, 255), extract_config=None, dest: Path | None = None, *, paper_tolerance: int = 0):
    """Separate ink lines and label closed 4-connected regions (1..N; 0 = ink or border-open exterior)."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    if isinstance(rgba_or_path, (str, Path)):
        with Image.open(rgba_or_path) as image:
            lines = np.array(image.convert("RGBA"))
    else:
        lines = np.array(rgba_or_path, dtype=np.uint8).copy()

    paper_arr = np.asarray(paper, dtype=np.int16)
    if extract_config:
        from capabilities.inkpaint.extract import separate

        lines, tone, repaired = separate(lines, paper_arr, extract_config)
        if dest is not None:
            Image.fromarray(tone).save(dest / "tone.png")
            Image.fromarray(repaired).save(dest / "corrections.png")
    elif lines[..., 3].min() == 255:
        if paper_tolerance > 0:
            is_paper = np.abs(lines[..., :3].astype(np.int16) - paper_arr).max(axis=2) <= paper_tolerance
        else:
            is_paper = np.all(lines[..., :3] == paper_arr, axis=2)
        lines[is_paper, 3] = 0

    ink_mask = lines[..., 3] > 0
    bounds = Image.fromarray(ink_mask).getbbox()
    if bounds is None:
        raise ValueError("Drawing has no ink")
    labels, n = ndimage.label(~ink_mask)
    enclosed = np.ones(n + 1, dtype=bool)
    enclosed[0] = False
    enclosed[labels[[0, -1]]] = False
    enclosed[labels[:, [0, -1]]] = False
    if int(enclosed.sum()) > 65535:
        raise ValueError("More than 65535 closed regions")
    ids = np.where(enclosed, enclosed.cumsum(), 0).astype(np.uint16)[labels]
    return lines, ids, bounds


FLAT = 16  # levels by which the pixels of one flat paint may differ


def _dominant_key_colors(region_ids, paint_rgba):
    import numpy as np
    from scipy import ndimage

    colors = {}
    for i, box in enumerate(ndimage.find_objects(region_ids), 1):
        if box is None:
            continue
        rgba = paint_rgba[box][region_ids[box] == i]
        values, counts = np.unique(rgba, axis=0, return_counts=True)
        color = values[counts.argmax()]
        if counts.max() * 2 <= len(rgba):
            # Generated, painted and JPEG keys are never one exact value. The middle colour counts when most pixels are near it.
            color = np.median(rgba, axis=0).round().astype(np.uint8)
            near = np.abs(rgba.astype(np.int16) - color).max(axis=1) <= FLAT
            if near.sum() * 2 <= len(rgba):
                continue
            color = np.median(rgba[near], axis=0).round().astype(np.uint8)
        if color[3]:
            colors[i] = color.tolist()
    return colors


def _assign_bipartite_regions(target_ids, warped_ids, key_colors, minimum: float):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching

    sizes = np.bincount(target_ids.ravel())
    n = len(sizes) - 1
    if not n:
        return []
    stride = 65536
    valid = (target_ids > 0) & (warped_ids > 0)
    pairs = target_ids[valid].astype(np.int64) * stride + warped_ids[valid]
    pairs, counts = np.unique(pairs, return_counts=True)
    rows, cols = divmod(pairs, stride)
    m = int(warped_ids.max())
    graph = csr_matrix(
        (
            np.r_[counts + 1, np.ones(n)],
            (np.r_[rows - 1, np.arange(n)], np.r_[cols - 1, m + np.arange(n)]),
        ),
        shape=(n, m + n),
    )
    _, selected = min_weight_full_bipartite_matching(graph, maximize=True)
    majority = {
        i: (j, count)
        for i, j, count in zip(rows.tolist(), cols.tolist(), counts.tolist())
        if 2 * count > sizes[i]
    }
    faces = []
    for i, choice in enumerate(selected, 1):
        source, hits = majority.get(i, (None, 0))
        overlap = hits / int(sizes[i])
        color = key_colors.get(source) if overlap >= minimum else None
        face = dict(
            id=i,
            key=source,
            overlap=overlap,
            rgba=color,
            primary=bool(source == choice + 1),
            pixels=int(sizes[i]),
        )
        if source is None:
            face["hole_reason"] = "No key region covers a majority. New regions stay empty for manual fill."
        elif overlap < minimum:
            face["hole_reason"] = "Key overlap is below min_overlap."
        elif color is None:
            face["hole_reason"] = "The key has no majority color with nonzero alpha."
        faces.append(face)
    usage = Counter(f["key"] for f in faces)
    for face in faces:
        face["split"] = bool(face["key"] and usage[face["key"]] > 1)
    return faces


def _assign_turned_regions(target_ids, warped_ids, key_colors, minimum: float):
    """Assign regions. Where some stay empty, turn, scale and shift the key as the matched regions moved, then try again."""
    import numpy as np
    from scipy import ndimage

    faces = _assign_bipartite_regions(target_ids, warped_ids, key_colors, minimum)
    for _ in range(3):
        sizes = np.bincount(warped_ids.ravel())
        pairs = [(f["id"], f["key"]) for f in faces
                 if f["primary"] and f["pixels"] >= 16 and .8 < f["pixels"] / sizes[f["key"]] < 1.25]
        if len(pairs) < 2 or all(f["key"] for f in faces):
            break
        ids, keys = zip(*pairs)
        new = np.array(ndimage.center_of_mass(target_ids > 0, target_ids, ids)) @ (1, 1j)
        old = np.array(ndimage.center_of_mass(warped_ids > 0, warped_ids, keys)) @ (1, 1j)
        weight = sizes[list(keys)] / sizes[list(keys)].sum()
        middle, before = weight @ new, weight @ old
        spread = weight @ abs(new - middle) ** 2
        if not spread:
            break
        # As complex numbers one factor turns and scales. It leads from the new drawing back to the key.
        turn = weight @ ((old - before) * (new - middle).conj()) / spread
        back = before - turn * middle
        moved = ndimage.affine_transform(warped_ids, [[turn.real, -turn.imag], [turn.imag, turn.real]],
                                         (back.real, back.imag), order=0)
        again = _assign_bipartite_regions(target_ids, moved, key_colors, minimum)
        if sum(f["pixels"] for f in again if f["rgba"]) <= sum(f["pixels"] for f in faces if f["rgba"]):
            break
        faces, warped_ids = again, moved
    return faces


def transfer_colour_key(
    input_rgba,
    *,
    key_rgba=None,
    key_ink_rgba=None,
    key_paint_rgba=None,
    mask=None,
    paper=(255, 255, 255),
    paper_tolerance: int = 16,
    align: str = "bounds",
    min_overlap: float = 0.0,
    extract_config=None,
    underfill_aa: bool = True,
):
    """Fill closed line-art regions from a painted key image or (key_ink, key_paint) pair.

    Returns ``(composite_rgba, info_dict, ids_u16, holes_bool, lines_rgba, fill_rgba)``.
    """
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    src = np.asarray(input_rgba, dtype=np.uint8)
    paper_arr = np.asarray(paper, dtype=np.int16)

    if key_ink_rgba is not None and key_paint_rgba is not None:
        lines, target_ids, bounds = extract_closed_regions(src, paper=paper, extract_config=extract_config)
        _, key_ids, key_bounds = extract_closed_regions(key_ink_rgba, paper=paper, extract_config=extract_config)
        kp = np.asarray(key_paint_rgba, dtype=np.uint8)
        if kp.shape[:2] != key_ids.shape:
            raise ValueError("key_paint and key_ink must be registered to the same size")
        key_colors = _dominant_key_colors(key_ids, kp)
        warp_im = Image.new("I", target_ids.shape[::-1])
        src_im = Image.fromarray(key_ids.astype(np.int32))
        if align == "canvas":
            key_bounds, bounds = (0, 0, *src_im.size), (0, 0, *warp_im.size)
        x, y, right, bottom = bounds
        warp_im.paste(src_im.crop(key_bounds).resize((right - x, bottom - y), Image.Resampling.NEAREST), (x, y))
        warped = np.asarray(warp_im)
        assign = _assign_bipartite_regions if align == "canvas" else _assign_turned_regions
        faces = assign(target_ids, warped, key_colors, min_overlap or 0.0)
    else:
        if key_rgba is None:
            raise ValueError("key mode requires either key (painted strokes/fills) or both key_ink and key_paint")
        kr = np.asarray(key_rgba, dtype=np.uint8)
        if kr.shape[:2] != src.shape[:2]:
            raise ValueError("key image must match input dimensions")
        # Separate crisp ink core even on anti-aliased opaque drawings.
        eff_extract = extract_config
        if eff_extract is None and src[..., 3].min() == 255 and paper_tolerance > 0:
            lines, target_ids, bounds = extract_closed_regions(src, paper=paper, paper_tolerance=paper_tolerance)
        else:
            lines, target_ids, bounds = extract_closed_regions(src, paper=paper, extract_config=eff_extract)
        key_bounds = bounds
        ink_mask = lines[..., 3] > 0
        ink_dilated = ndimage.binary_dilation(ink_mask, iterations=1)
        faces = []
        key_colors = {}
        for i, box in enumerate(ndimage.find_objects(target_ids), 1):
            if box is None:
                continue
            reg = target_ids[box] == i
            # Prefer interior pixels away from 1px AA ink border when sampling key strokes.
            inner = reg & (~ink_dilated[box])
            sample_mask = inner if np.any(inner) else reg
            samples = kr[box][sample_mask]
            # Filter out transparent pixels, unpainted paper pixels, and untouched source ink pixels.
            not_trans = samples[:, 3] > 16
            not_paper = np.abs(samples[:, :3].astype(np.int16) - paper_arr).max(axis=1) > max(paper_tolerance, 8)
            painted = samples[not_trans & not_paper]
            if len(painted) == 0:
                # Also allow intentional paper-coloured key if key has explicit alpha strokes on transparent canvas.
                if kr[..., 3].min() < 255 and np.any(not_trans):
                    painted = samples[not_trans]
            color = None
            if len(painted) > 0:
                vals, cnts = np.unique(painted, axis=0, return_counts=True)
                best = vals[cnts.argmax()].copy()
                best[3] = 255
                color = best.tolist()
                key_colors[i] = color
            face = dict(id=i, key=i if color else None, overlap=1.0 if color else 0.0, rgba=color,
                        primary=bool(color), pixels=int(reg.sum()), split=False)
            if color is None:
                face["hole_reason"] = "No painted key stroke found inside closed region."
            faces.append(face)

    pal_table = np.array([[0, 0, 0, 0]] + [f["rgba"] or [0, 0, 0, 0] for f in faces], dtype=np.uint8)
    fill = pal_table[target_ids]
    holes = (target_ids > 0) & (fill[..., 3] == 0)

    # Underfill anti-aliased ink fringes on opaque paper drawings so no white halo remains under AA ink edges.
    is_opaque_paper = src[..., 3].min() == 255 and extract_config is None
    if underfill_aa and (key_ink_rgba is None):
        filled_mask = fill[..., 3] > 0
        if np.any(filled_mask):
            _, nearest_idx = ndimage.distance_transform_edt(~filled_mask, return_indices=True)
            near_fill = fill[nearest_idx[0], nearest_idx[1]]
            aa_band = (~filled_mask) & ndimage.binary_dilation(filled_mask, iterations=2) & (lines[..., 3] > 0)
            if is_opaque_paper and np.any(aa_band):
                # Solid ink (contrast >= 180 from paper) keeps ink_alpha = 1.0 (byte-identical);
                # only intermediate grey AA pixels (paper_tolerance < contrast < 180) blend over fill.
                p_f = paper_arr.astype(np.float32)
                s_f = src[..., :3].astype(np.float32)
                contrast = np.abs(s_f - p_f).max(axis=-1)
                solid_contrast = max(float(paper_tolerance) + 32.0, 180.0)
                ink_alpha = np.clip(
                    (contrast - float(paper_tolerance)) / max(solid_contrast - float(paper_tolerance), 1.0),
                    0.0,
                    1.0,
                )
                aa_only = aa_band & (ink_alpha < 1.0)
                if np.any(aa_only):
                    blended = np.rint(
                        s_f * ink_alpha[..., None] + near_fill[..., :3].astype(np.float32) * (1.0 - ink_alpha[..., None])
                    ).clip(0, 255).astype(np.uint8)
                    lines = lines.copy()
                    lines[aa_only, :3] = blended[aa_only]
                    fill = fill.copy()
                    fill[aa_only] = near_fill[aa_only]

    # Composite fill under untouched ink lines.
    comp_im = Image.new("RGBA", (src.shape[1], src.shape[0]), (0, 0, 0, 0))
    if is_opaque_paper and key_ink_rgba is None:
        # Preserve original opaque paper outside filled regions while keeping ink untouched.
        comp_im = Image.fromarray(src.copy(), "RGBA")
        fill_im = Image.fromarray(fill, "RGBA")
        comp_im = Image.alpha_composite(comp_im, fill_im)
        comp_im = Image.alpha_composite(comp_im, Image.fromarray(lines, "RGBA"))
    else:
        comp_im = Image.alpha_composite(comp_im, Image.fromarray(fill, "RGBA"))
        comp_im = Image.alpha_composite(comp_im, Image.fromarray(lines, "RGBA"))

    comp = np.asarray(comp_im, dtype=np.uint8).copy()
    if mask is not None:
        m = np.asarray(mask)
        m_u8 = (m.astype(np.uint8) * 255) if m.dtype == bool else m.astype(np.uint8)
        out = src.copy()
        full = m_u8 == 255
        soft = (m_u8 > 0) & (m_u8 < 255)
        out[full, :3] = comp[full, :3]
        if is_opaque_paper:
            out[full, 3] = src[full, 3]
        else:
            out[full, 3] = np.maximum(src[full, 3], comp[full, 3])
        if np.any(soft):
            w_f = (m_u8[soft].astype(np.float32) / 255.0)[:, None]
            out[soft, :3] = np.rint(src[soft, :3] * (1.0 - w_f) + comp[soft, :3] * w_f).clip(0, 255).astype(np.uint8)
        comp = out

    info = dict(
        size=[int(src.shape[1]), int(src.shape[0])],
        key_bounds=list(key_bounds) if key_bounds else None,
        bounds=list(bounds) if bounds else None,
        regions=faces,
        holes=sum(r["rgba"] is None for r in faces),
        filled_regions=sum(r["rgba"] is not None for r in faces),
    )
    return comp, info, target_ids, holes, lines, fill


# ---------------------------------------------------------------------------
# 6. Unified recolour_array & metadata / summary reporting
# ---------------------------------------------------------------------------

def _swatch_summary(rgb, active_mask, *, max_swatches: int = 8):
    import numpy as np
    from checks import colour

    sel = np.asarray(active_mask, dtype=bool)
    if not np.any(sel):
        return {"unique_colors": 0, "swatches": []}
    px = np.asarray(rgb, dtype=np.uint8)[sel]
    if len(px) > 65536:
        px = px[:: max(1, len(px) // 32768)]
    packed = (px[:, 0].astype(np.int32) << 16) | (px[:, 1].astype(np.int32) << 8) | px[:, 2].astype(np.int32)
    uniq, counts = np.unique(packed, return_counts=True)
    order = np.argsort(-counts)[:max_swatches]
    total = float(len(px))
    top_u = uniq[order]
    top_rgb = np.stack([(top_u >> 16) & 255, (top_u >> 8) & 255, top_u & 255], axis=-1).astype(np.uint8)
    top_lab = colour.srgb_to_lab(top_rgb, scale="byte")
    swatches = [
        {
            "hex": colour.rgb_to_hex(top_rgb[i]),
            "lab": [round(float(v), 2) for v in top_lab[i]],
            "share": round(float(counts[order[i]]) / total, 4),
        }
        for i in range(len(order))
    ]
    return {"unique_colors": int(len(uniq)), "swatches": swatches}


def _luminance_correlation(before_rgb, after_rgb, active_mask) -> float | None:
    import numpy as np
    from checks import colour

    sel = np.asarray(active_mask, dtype=bool)
    n = int(sel.sum())
    if n < 4:
        return None
    b_px = before_rgb[sel]
    a_px = after_rgb[sel]
    if n > 65536:
        stride = max(1, n // 32768)
        b_px = b_px[::stride]
        a_px = a_px[::stride]
    y0 = colour.relative_luminance(b_px, scale="byte")
    y1 = colour.relative_luminance(a_px, scale="byte")
    s0, s1 = float(y0.std()), float(y1.std())
    if s0 < 1e-6 or s1 < 1e-6:
        return 1.0 if abs(s0 - s1) < 1e-4 else 0.0
    corr = float(np.corrcoef(y0, y1)[0, 1])
    return round(corr, 6) if np.isfinite(corr) else 0.0


GREY_CHROMA = 12  # CIELAB chroma under which a pixel reads as grey
GREY_SHARE = .15  # a picture with less coloured area than this shows almost nothing of a hue turn


def grey_note(rgb, active_mask, *, hue=0.0, chroma_scale=1.0, shift=None, chroma=0.0):
    """The short fact for a hue or chroma change that has almost no colour to work on, else None."""
    import numpy as np
    from checks import colour

    if shift is not None or chroma or not (hue or chroma_scale != 1.0) or not np.any(active_mask):
        return None
    lab = colour.srgb_to_lab(rgb[active_mask], scale="byte")
    share = float((np.hypot(lab[..., 1], lab[..., 2]) > GREY_CHROMA).mean())
    if share >= GREY_SHARE:
        return None
    return (f"Only {share:.0%} of the chosen area has colour. Turning the hue does almost nothing on grey. "
            "Use mode map with a color to colour it.")


def warnings(dest):
    """The facts a finished recolour gives its caller."""
    report = Path(dest) / "palette.json"
    note = json.loads(report.read_text(encoding="utf-8")).get("note") if report.is_file() else None
    return [note] if note else []


def recolour_array(
    rgba,
    *,
    mode: str = "shift",
    mask=None,
    protect_mask=None,
    space: str | None = None,
    keep_shading: bool = True,
    edge_unmix: bool = True,
    # shift options
    shift=None,
    hue: float = 0.0,
    chroma: float = 0.0,
    chroma_scale: float = 1.0,
    lightness: float = 0.0,
    protect_dark_lines: float | None = None,
    # map / lock / quantise options
    color: str | None = None,
    palette=None,
    source_palette=None,
    colors: int | None = None,
    dither: str = "none",
    alpha_threshold: int | None = None,
    defringe: bool = False,
    seed: int = 42,
    tint: str | None = None,
    match_pixels=None,
    weights_mask=None,
    # key options
    key_rgba=None,
    key_ink_rgba=None,
    key_paint_rgba=None,
    paper=(255, 255, 255),
    paper_tolerance: int = 16,
    align: str = "bounds",
    min_overlap: float = 0.0,
    extract_config=None,
):
    """Run the unified CPU recolour block on an (H, W, 4) uint8 RGBA array.

    Returns ``(recoloured_rgba, palette_report_dict)``.
    """
    import numpy as np
    from PIL import Image
    from checks import colour

    if mode not in MODES:
        raise ValueError(f"unknown recolour mode {mode!r}; choose from {MODES}")
    src = np.asarray(rgba, dtype=np.uint8)
    if src.ndim == 3 and src.shape[2] == 3:
        src = np.dstack([src, np.full(src.shape[:2], 255, dtype=np.uint8)])
    if src.ndim != 3 or src.shape[2] != 4 or min(src.shape[:2]) < 1:
        raise ValueError("expected non-empty (H, W, 4) or (H, W, 3) uint8 image array")

    h, w = src.shape[:2]
    has_selection = mask is not None or protect_mask is not None
    if mask is None:
        m_u8 = np.full((h, w), 255, dtype=np.uint8)
    else:
        m_arr = np.asarray(mask)
        if m_arr.shape[:2] != (h, w):
            raise ValueError(f"mask shape {m_arr.shape[:2]} must match image {(h, w)}")
        m_u8 = (m_arr.astype(np.uint8) * 255) if m_arr.dtype == bool else m_arr.astype(np.uint8)

    if protect_mask is not None:
        protect = np.asarray(protect_mask, dtype=np.uint8)
        if protect.shape != (h, w):
            raise ValueError(f"protect shape {protect.shape} must match image {(h, w)}")
        selection = m_u8
        m_u8 = (selection.astype(np.uint16) * (255 - protect) // 255).astype(np.uint8)
    else:
        selection = m_u8

    eff_mask = m_u8.copy()
    if protect_dark_lines is not None and mode in ("shift", "map"):
        in_m = eff_mask > 0
        if np.any(in_m):
            lab_l = colour.srgb_to_lab(src[:, :, :3][in_m], scale="byte")[..., 0]
            taper = np.clip((lab_l - float(protect_dark_lines)) / 12.0, 0.0, 1.0)
            eff_mask[in_m] = np.rint(eff_mask[in_m].astype(np.float64) * taper).astype(np.uint8)

    resolved_space = space or ("lab" if mode == "shift" else "oklab")
    extra_meta: dict = {}

    if mode == "shift":
        fn = lambda px: shift_colours(
            px,
            shift=shift,
            hue=hue,
            chroma=chroma,
            chroma_scale=chroma_scale,
            lightness=lightness,
            space=resolved_space,
        )
        w_fn = lambda px, w_soft: shift_colours(
            px,
            shift=shift,
            hue=hue,
            chroma=chroma,
            chroma_scale=chroma_scale,
            lightness=lightness,
            space=resolved_space,
            weights=w_soft,
        )
        out = _apply_with_edge_unmix(
            src,
            eff_mask,
            fn,
            edge_unmix=edge_unmix and (has_selection),
            weighted_recolour_fn=w_fn,
        )

    elif mode == "map":
        if weights_mask is not None:
            pal_list = [color] if color is not None else palette
            if not pal_list:
                raise ValueError("weights_mask requires palette or color")
            tinted = np.asarray(
                apply_tint_mask(Image.fromarray(src, "RGBA"), weights_mask, pal_list, keep_shading=keep_shading),
                dtype=np.uint8,
            )
            out = src.copy()
            full = eff_mask == 255
            soft = (eff_mask > 0) & (eff_mask < 255)
            out[full, :3] = tinted[full, :3]
            if np.any(soft):
                wf = (eff_mask[soft].astype(np.float32) / 255.0)[:, None]
                out[soft, :3] = np.rint(src[soft, :3] * (1.0 - wf) + tinted[soft, :3] * wf).clip(0, 255).astype(np.uint8)
        elif tint is not None:
            tinted = np.asarray(tint_image(Image.fromarray(src, "RGBA"), tint), dtype=np.uint8)
            out = src.copy()
            full = eff_mask == 255
            soft = (eff_mask > 0) & (eff_mask < 255)
            out[full, :3] = tinted[full, :3]
            if np.any(soft):
                wf = (eff_mask[soft].astype(np.float32) / 255.0)[:, None]
                out[soft, :3] = np.rint(src[soft, :3] * (1.0 - wf) + tinted[soft, :3] * wf).clip(0, 255).astype(np.uint8)
        elif match_pixels is not None:
            fn = lambda px: match_reference(px, match_pixels, space=resolved_space if resolved_space != "srgb" else "lab",
                                            keep_shading=keep_shading)
            out = _apply_with_edge_unmix(src, eff_mask, fn, edge_unmix=edge_unmix and (has_selection))
        else:
            pal_list = [color] if color is not None else palette
            if not pal_list:
                raise ValueError("map mode requires palette, color, tint, match or weights_mask")
            fn = lambda px: map_colours(
                px,
                pal_list,
                source_palette=source_palette,
                keep_shading=keep_shading,
                space=resolved_space,
            )
            out = _apply_with_edge_unmix(src, eff_mask, fn, edge_unmix=edge_unmix and (has_selection))

    elif mode in ("lock", "quantise"):
        active_for_fit = (m_u8 > 0) & (src[:, :, 3] >= (alpha_threshold or 1))
        if mode == "quantise" or (palette is None and color is None):
            k = colors if colors is not None else 16
            fit_src = defringe_rgba(src, alpha_threshold=alpha_threshold or 128) if defringe else src
            pal_rgb = fit_palette(fit_src[active_for_fit, :3], k, seed=seed,
                                  space="lab" if resolved_space == "lab" else "oklab")
        else:
            pal_list = [color] if color is not None else palette
            pal_rgb = palette_to_rgb(pal_list)
            # Deduplicate palette entries preserving order.
            seen = set()
            dedup = []
            for row in pal_rgb.tolist():
                t = tuple(row)
                if t not in seen:
                    seen.add(t)
                    dedup.append(row)
            pal_rgb = np.asarray(dedup, dtype=np.uint8).reshape(-1, 3)

        out = lock_palette(
            src,
            pal_rgb,
            mask=(m_u8 > 0) if has_selection else None,
            dither=dither,
            space=resolved_space,
            alpha_threshold=alpha_threshold,
            defringe=defringe,
        )
        locked_active = (m_u8 > 0) & (out[:, :, 3] > 0)
        pal_hex = [colour.rgb_to_hex(c) for c in pal_rgb]
        pal_packed_set = set(
            ((pal_rgb[:, 0].astype(np.int32) << 16) | (pal_rgb[:, 1].astype(np.int32) << 8) | pal_rgb[:, 2].astype(np.int32)).tolist()
        )
        if np.any(locked_active):
            px_l = out[locked_active, :3]
            px_packed = (px_l[:, 0].astype(np.int32) << 16) | (px_l[:, 1].astype(np.int32) << 8) | px_l[:, 2].astype(np.int32)
            uniq_p, uniq_cnt = np.unique(px_packed, return_counts=True)
            used_hex = [f"#{(int(p) >> 16) & 255:02x}{(int(p) >> 8) & 255:02x}{int(p) & 255:02x}" for p in uniq_p]
            out_of_pal = int(sum(int(cnt) for p, cnt in zip(uniq_p.tolist(), uniq_cnt.tolist()) if p not in pal_packed_set))
        else:
            used_hex = []
            out_of_pal = 0
        extra_meta.update(palette=pal_hex, colors_used=used_hex, out_of_palette_pixels=out_of_pal)

    else:  # mode == "key"
        out, key_info, ids, holes, lines, fill = transfer_colour_key(
            src,
            key_rgba=key_rgba,
            key_ink_rgba=key_ink_rgba,
            key_paint_rgba=key_paint_rgba,
            mask=m_u8 if has_selection else None,
            paper=paper,
            paper_tolerance=paper_tolerance,
            align=align,
            min_overlap=min_overlap,
            extract_config=extract_config,
        )
        extra_meta.update(
            key_regions=len(key_info["regions"]),
            filled_regions=key_info["filled_regions"],
            holes=key_info["holes"],
            _key_artifacts=(key_info, ids, holes, lines, fill),
        )

    outside_mask = m_u8 == 0
    outside_diff = np.abs(out.astype(np.int16) - src.astype(np.int16))
    outside_max = int(outside_diff[outside_mask].max()) if np.any(outside_mask) else 0
    outside_changed = int(np.any(out[outside_mask] != src[outside_mask], axis=-1).sum()) if np.any(outside_mask) else 0
    alpha_changed = int((out[:, :, 3] != src[:, :, 3]).sum())
    changed_pixels = int(np.any(out != src, axis=-1).sum())
    selected_mask = (m_u8 > 0) & (np.maximum(src[:, :, 3], out[:, :, 3]) > 0)
    selected_pixels = int((m_u8 > 0).sum())
    # Include enclosed gaps in the audit without extending the blend mask.
    from scipy import ndimage

    target = ndimage.binary_fill_holes(selection > 0) & (src[:, :, 3] > 0)
    if protect_mask is not None:
        target &= protect < 255
    if protect_dark_lines is not None:
        target &= (m_u8 == 0) | (eff_mask > 0)
    leftover = target & (out[:, :, 3] > 0) & (outside_diff[:, :, :3].max(axis=-1) <= 2)
    patches, count = ndimage.label(leftover, structure=np.ones((3, 3), dtype=bool))
    largest = None
    if count:
        area = np.bincount(patches.ravel())[1:]
        index = int(area.argmax())
        y, x = ndimage.find_objects(patches == index + 1, max_label=1)[0]
        largest = {"pixels": int(area[index]), "box": [x.start, y.start, x.stop, y.stop]}
    target_pixels = int(target.sum())
    leftover_pixels = int(leftover.sum())

    if outside_max > 0:
        raise ValueError(f"pixels outside mask changed (max diff {outside_max})")
    alpha_expected_preserved = (alpha_threshold is None) and (mode != "key")
    if alpha_expected_preserved and alpha_changed > 0:
        raise ValueError("source alpha changed unexpectedly")

    note = grey_note(src[:, :, :3], selected_mask & (src[:, :, 3] > 0), hue=hue, chroma_scale=chroma_scale, shift=shift,
                     chroma=chroma) if mode == "shift" else None
    report = {
        **({"note": note} if note else {}),
        "mode": mode,
        "space": resolved_space,
        "keep_shading": bool(keep_shading),
        "dither": dither if mode in ("lock", "quantise") else "none",
        "size": [int(w), int(h)],
        "coverage": round(selected_pixels / float(w * h), 6),
        "selected_pixels": selected_pixels,
        "changed_pixels": changed_pixels,
        "outside_pixels": int(outside_mask.sum()),
        "outside_changed": outside_changed,
        "outside_max": outside_max,
        "leftover_target_pixels": target_pixels,
        "leftover_pixels": leftover_pixels,
        "leftover_share": round(leftover_pixels / target_pixels, 6) if target_pixels else None,
        "largest_leftover_patch": largest,
        "alpha_changed": alpha_changed,
        "alpha_preserved": (alpha_changed == 0) if alpha_expected_preserved else True,
        "shading_correlation": _luminance_correlation(src[:, :, :3], out[:, :, :3], selected_mask),
        "before": _swatch_summary(src[:, :, :3], selected_mask),
        "after": _swatch_summary(out[:, :, :3], selected_mask),
        **{k: v for k, v in extra_meta.items() if not k.startswith("_")},
    }
    if "_key_artifacts" in extra_meta:
        report["_key_artifacts"] = extra_meta["_key_artifacts"]
    return out, report

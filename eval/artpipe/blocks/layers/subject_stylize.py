"""Deterministic per-layer stylization for `layer_subjects` across all six target styles.

Every style (`photoreal`, `toon_3d`, `cel_anime`, `flat_vector`, `painterly`, `pixel_art`) is applied
independently to each isolated 3D-rendered amodal object layer, cast-shadow layer, and clean background
BEFORE W3C float64 `LayerSet.composite()`. Hidden regions behind occluders therefore carry complete,
style-authentic brushwork, cel ink contours, flat vector colour shapes, or pixel-art texels, while the
stack recomposes to `source.png` with zero pixel error (`max_abs_diff == 0`).
"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layerset  # noqa: E402

STYLES = ("toon_3d", "photoreal", "flat_vector", "cel_anime", "painterly", "pixel_art")
PIXEL_FACTOR = 4
MIN_ISLAND = 16


def clean_islands_and_bleed(rgba: np.ndarray, *, min_island: int = MIN_ISLAND, bleed: int = 2) -> np.ndarray:
    """Drop disconnected alpha>0 specks smaller than `min_island` px and bleed straight RGB outward."""
    out = np.array(rgba, dtype=np.uint8, copy=True)
    alpha = out[..., 3]
    if not np.any(alpha > 0):
        return out
    labels, count = ndimage.label(alpha > 0, structure=np.ones((3, 3), dtype=bool))
    if count > 1:
        sizes = np.bincount(labels.ravel())
        drop = (labels > 0) & (sizes[labels] < min_island)
        if np.any(drop):
            if int(np.sum(~drop & (labels > 0))) > 0:
                out[drop] = 0
    return layerset.bleed_colour(out, bleed)


def _bleed_wide(rgb: np.ndarray, alpha: np.ndarray, radius: int = 12) -> np.ndarray:
    """Extend straight RGB outward across transparent pixels so spatial filters never pull in black."""
    known = alpha > 0
    if not np.any(known) or np.all(known):
        return rgb.copy()
    dist, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
    out = rgb.copy()
    sel = (~known) & (dist <= radius)
    out[sel] = rgb[iy[sel], ix[sel]]
    # Beyond radius, fill with nearest colour too so wide filters stay uncontaminated
    far = (~known) & (dist > radius)
    if np.any(far):
        out[far] = rgb[iy[far], ix[far]]
    return out


def _kuwahara(rgb: np.ndarray, radius: int = 4) -> np.ndarray:
    """Fast 4-quadrant Kuwahara oil/gouache brush-dab filter using O(1) box filters."""
    f = rgb.astype(np.float32)
    lum = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    lum2 = lum * lum
    k = radius + 1
    half = radius // 2

    means = []
    vars_ = []
    for dy in (-half, radius - half):
        for dx in (-half, radius - half):
            shifted_f = np.roll(np.roll(f, dy, axis=0), dx, axis=1)
            shifted_l = np.roll(np.roll(lum, dy, axis=0), dx, axis=1)
            shifted_l2 = np.roll(np.roll(lum2, dy, axis=0), dx, axis=1)
            m_rgb = cv2.boxFilter(shifted_f, -1, (k, k), borderType=cv2.BORDER_REPLICATE)
            m_l = cv2.boxFilter(shifted_l, -1, (k, k), borderType=cv2.BORDER_REPLICATE)
            m_l2 = cv2.boxFilter(shifted_l2, -1, (k, k), borderType=cv2.BORDER_REPLICATE)
            v = np.maximum(0.0, m_l2 - m_l * m_l)
            means.append(m_rgb)
            vars_.append(v)

    v_stack = np.stack(vars_, axis=0)          # (4, H, W)
    m_stack = np.stack(means, axis=0)          # (4, H, W, 3)
    best = np.argmin(v_stack, axis=0)          # (H, W)
    yy, xx = np.indices(best.shape)
    picked = m_stack[best, yy, xx]
    return np.clip(np.rint(picked), 0, 255).astype(np.uint8)


def _kmeans_quantize_masked(rgb: np.ndarray, mask: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Deterministic k-means colour quantization in Lab space over `mask` pixels."""
    ys, xs = np.nonzero(mask)
    if len(xs) < max(32, k * 4):
        return rgb.copy()
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    pts = lab[ys, xs].astype(np.float32)
    rng = np.random.default_rng(seed)
    # Deterministic subsample for fast centroid fit, then nearest-centroid assign for all pixels
    if len(pts) > 12000:
        idx = rng.choice(len(pts), size=12000, replace=False)
        sample = pts[idx]
    else:
        sample = pts
    # Initialize centroids evenly by luminance quantile so results are 100% deterministic across runs
    order = np.argsort(sample[:, 0] * 4.0 + sample[:, 1] + sample[:, 2])
    picks = np.linspace(0, len(order) - 1, k, dtype=int)
    centers = sample[order[picks]].copy()
    for _ in range(10):
        d2 = np.sum((sample[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        lbl = np.argmin(d2, axis=1)
        for ci in range(k):
            sel = sample[lbl == ci]
            if len(sel):
                centers[ci] = sel.mean(axis=0)
    full_d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    full_lbl = np.argmin(full_d2, axis=1)
    q_lab = lab.copy()
    q_lab[ys, xs] = np.clip(np.rint(centers[full_lbl]), 0, 255).astype(np.uint8)
    return cv2.cvtColor(q_lab, cv2.COLOR_LAB2RGB)


def stylize_object_layer(rgba: np.ndarray, style: str, seed: int) -> np.ndarray:
    """Stylize an isolated straight-alpha `(H, W, 4)` object render into `style`."""
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}")
    alpha = rgba[..., 3].copy()
    if not np.any(alpha > 0):
        return clean_islands_and_bleed(rgba)

    if style == "photoreal":
        return clean_islands_and_bleed(rgba)

    rgb = _bleed_wide(rgba[..., :3], alpha, radius=14)

    if style == "toon_3d":
        # Stylized 3D toon render: bilateral surface smoothing + 3-band soft luminance ramp + warm saturation boost
        smooth = cv2.bilateralFilter(rgb, d=7, sigmaColor=36, sigmaSpace=7)
        hsv = cv2.cvtColor(smooth, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.18, 0, 255)
        v = hsv[..., 2] / 255.0
        # Soft-stepped 3-band 3D toon ramp preserving specular rim highlights
        v_toon = np.where(v < 0.34, 0.24 + 0.25 * (v / 0.34),
                 np.where(v < 0.72, 0.58 + 0.22 * ((v - 0.34) / 0.38),
                          0.88 + 0.12 * ((v - 0.72) / 0.28)))
        hsv[..., 2] = np.clip(v_toon * 255.0, 0, 255)
        toon_rgb = cv2.cvtColor(np.rint(hsv).astype(np.uint8), cv2.COLOR_HSV2RGB)
        # Subtle dark 3D rim accent inside solid silhouette
        solid = alpha >= 96
        inner = ndimage.binary_erosion(solid, iterations=1, border_value=0)
        rim = solid & ~inner
        toon_rgb[rim] = np.rint(toon_rgb[rim].astype(np.float32) * 0.62).astype(np.uint8)
        out = np.dstack([toon_rgb, alpha])
        return clean_islands_and_bleed(out)

    if style == "cel_anime":
        # 2-tone cel anime shading + crisp interior crease ink lines + exterior contour ink line
        smooth = cv2.bilateralFilter(rgb, d=9, sigmaColor=48, sigmaSpace=9)
        smooth = cv2.bilateralFilter(smooth, d=7, sigmaColor=38, sigmaSpace=7)
        lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB).astype(np.float32)
        active = alpha >= 64
        l_med = float(np.percentile(lab[active, 0], 42)) if np.any(active) else 128.0
        # Crisp 2-tone cel shadow step with 3-unit transition
        t = np.clip((lab[..., 0] - (l_med - 2.5)) / 5.0, 0.0, 1.0)
        l_shadow = np.clip(lab[..., 0] * 0.74, 18.0, 235.0)
        l_lit = np.clip(lab[..., 0] * 1.05 + 6.0, 24.0, 250.0)
        lab[..., 0] = l_shadow * (1.0 - t) + l_lit * t
        cel_rgb = cv2.cvtColor(np.clip(np.rint(lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

        # Interior crease/detail ink lines strictly inside eroded solid mask
        solid = alpha >= 110
        interior = ndimage.binary_erosion(solid, iterations=2, border_value=0)
        grey = cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY)
        g_small = cv2.GaussianBlur(grey, (3, 3), 0.8).astype(np.float32)
        g_wide = cv2.GaussianBlur(grey, (11, 11), 2.6).astype(np.float32)
        dog = (g_wide - g_small) > 6.5
        interior_ink = dog & interior
        # Exterior anime ink outline (2 px inside silhouette)
        outer_ink = solid & ~ndimage.binary_erosion(solid, iterations=2, border_value=0)
        ink_mask = outer_ink | interior_ink
        ink_col = np.array([28, 24, 34], dtype=np.uint8)
        cel_rgb[ink_mask] = ink_col
        out = np.dstack([cel_rgb, alpha])
        return clean_islands_and_bleed(out)

    if style == "flat_vector":
        # Clean flat vector colour regions (zero shading gradients, zero black ink outlines) + crisp AA alpha
        ms = cv2.pyrMeanShiftFiltering(rgb, sp=12, sr=32)
        q_rgb = _kmeans_quantize_masked(ms, alpha >= 32, k=7, seed=seed)
        q_rgb = cv2.medianBlur(q_rgb, 5)
        # Boost vector palette vibrancy slightly
        hsv = cv2.cvtColor(q_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * 1.04 + 4.0, 0, 255)
        vec_rgb = cv2.cvtColor(np.rint(hsv).astype(np.uint8), cv2.COLOR_HSV2RGB)

        # Razor-clean supersampled vector-antialiased alpha contour
        h, w = alpha.shape
        up_a = cv2.resize(alpha, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        hard_up = np.where(up_a >= 120, 255, 0).astype(np.uint8)
        aa_up = cv2.GaussianBlur(hard_up, (3, 3), 0.75)
        vec_a = cv2.resize(aa_up, (w, h), interpolation=cv2.INTER_AREA)
        vec_a[vec_a < 4] = 0
        out = np.dstack([vec_rgb, vec_a])
        return clean_islands_and_bleed(out)

    if style == "painterly":
        # Multi-pass Kuwahara gouache/oil brush dabs + directional bristle grain + feathered brush alpha
        dab = _kuwahara(_kuwahara(rgb, radius=4), radius=3)
        rng = np.random.default_rng(seed)
        h, w = alpha.shape
        # Oriented brush-bristle canvas streak field
        noise = rng.standard_normal((max(8, h // 2), max(8, w // 6))).astype(np.float32)
        streaks = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        streaks = cv2.GaussianBlur(streaks, (7, 3), 1.4)
        paint_rgb = np.clip(np.rint(dab.astype(np.float32) + streaks[..., None] * 6.5), 0, 255).astype(np.uint8)

        # Soft organic brush-feathered alpha edge
        jitter = cv2.resize(rng.standard_normal((max(8, h // 6), max(8, w // 6))).astype(np.float32),
                            (w, h), interpolation=cv2.INTER_CUBIC)
        af = cv2.GaussianBlur(alpha.astype(np.float32), (5, 5), 1.05)
        edge_band = (af > 6.0) & (af < 249.0)
        af = np.where(edge_band, np.clip(af + jitter * 14.0, 0.0, 255.0), af)
        af[af < 6.0] = 0.0
        paint_a = np.rint(af).astype(np.uint8)
        out = np.dstack([paint_rgb, paint_a])
        return clean_islands_and_bleed(out)

    if style == "pixel_art":
        # True 4x4 pixel-grid sprite: premultiplied area downsample, binary grid alpha, Bayer dither, 1-texel outline
        h, w = alpha.shape
        sh, sw = h // PIXEL_FACTOR, w // PIXEL_FACTOR
        af = alpha.astype(np.float32) / 255.0
        pm = rgb.astype(np.float32) * af[..., None]
        pm_small = cv2.resize(pm, (sw, sh), interpolation=cv2.INTER_AREA)
        a_small = cv2.resize(af, (sw, sh), interpolation=cv2.INTER_AREA)
        solid_s = a_small >= 0.28

        # Prune 1-texel specks at sprite resolution (>= 2 texels = >= 32 canvas px > MIN_ISLAND)
        lbl_s, cnt_s = ndimage.label(solid_s, structure=np.ones((3, 3), dtype=bool))
        if cnt_s > 1:
            sz_s = np.bincount(lbl_s.ravel())
            drop_s = (lbl_s > 0) & (sz_s[lbl_s] < 2)
            if int(np.sum(solid_s & ~drop_s)) > 0:
                solid_s = solid_s & ~drop_s

        rgb_small = np.where(a_small[..., None] > 1e-3,
                             pm_small / np.maximum(a_small[..., None], 1e-3),
                             cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA))
        rgb_small_u8 = np.clip(np.rint(rgb_small), 0, 255).astype(np.uint8)
        rgb_small_u8 = _bleed_wide(rgb_small_u8, solid_s.astype(np.uint8) * 255, radius=4)

        # 2x2 Bayer ordered dither before 10-colour sprite palette quantization
        bayer = np.array([[-0.375, 0.125], [0.375, -0.125]], dtype=np.float32)
        tiled = np.tile(bayer, (sh // 2 + 1, sw // 2 + 1))[:sh, :sw]
        dithered = np.clip(np.rint(rgb_small_u8.astype(np.float32) + tiled[..., None] * 14.0), 0, 255).astype(np.uint8)
        q_small = _kmeans_quantize_masked(dithered, solid_s, k=10, seed=seed)

        # 1-texel dark sprite outline on outer solid texels
        rim_s = solid_s & ~ndimage.binary_erosion(solid_s, iterations=1, border_value=0)
        q_small[rim_s] = np.clip(np.rint(q_small[rim_s].astype(np.float32) * 0.30), 0, 255).astype(np.uint8)
        a_u8_small = np.where(solid_s, 255, 0).astype(np.uint8)
        rgba_small = clean_islands_and_bleed(np.dstack([q_small, a_u8_small]), min_island=2, bleed=2)

        big = np.repeat(np.repeat(rgba_small, PIXEL_FACTOR, axis=0), PIXEL_FACTOR, axis=1)
        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[:big.shape[0], :big.shape[1]] = big[:h, :w]
        return clean_islands_and_bleed(out, min_island=MIN_ISLAND, bleed=2)

    raise AssertionError(style)


def stylize_background(bg_rgb: np.ndarray, style: str, seed: int) -> np.ndarray:
    """Stylize an opaque `(H, W, 3|4)` clean background to match `style`; returns `(H, W, 4)` opaque RGBA."""
    rgb = bg_rgb[..., :3].copy()
    h, w = rgb.shape[:2]

    if style == "photoreal":
        out = rgb
    elif style == "toon_3d":
        smooth = cv2.bilateralFilter(rgb, d=9, sigmaColor=36, sigmaSpace=9)
        hsv = cv2.cvtColor(smooth, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.12, 0, 255)
        out = cv2.cvtColor(np.rint(hsv).astype(np.uint8), cv2.COLOR_HSV2RGB)
    elif style == "cel_anime":
        smooth = cv2.bilateralFilter(rgb, d=11, sigmaColor=46, sigmaSpace=11)
        out = _kmeans_quantize_masked(smooth, np.ones((h, w), dtype=bool), k=10, seed=seed + 71)
        out = cv2.bilateralFilter(out, d=5, sigmaColor=24, sigmaSpace=5)
    elif style == "flat_vector":
        ms = cv2.pyrMeanShiftFiltering(rgb, sp=14, sr=30)
        out = _kmeans_quantize_masked(ms, np.ones((h, w), dtype=bool), k=8, seed=seed + 131)
        out = cv2.medianBlur(out, 5)
    elif style == "painterly":
        dab = _kuwahara(_kuwahara(rgb, radius=5), radius=4)
        rng = np.random.default_rng(seed + 197)
        noise = rng.standard_normal((max(8, h // 3), max(8, w // 7))).astype(np.float32)
        streaks = cv2.GaussianBlur(cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC), (9, 3), 1.6)
        out = np.clip(np.rint(dab.astype(np.float32) + streaks[..., None] * 5.5), 0, 255).astype(np.uint8)
    elif style == "pixel_art":
        sh, sw = h // PIXEL_FACTOR, w // PIXEL_FACTOR
        small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        bayer = np.array([[-0.375, 0.125], [0.375, -0.125]], dtype=np.float32)
        tiled = np.tile(bayer, (sh // 2 + 1, sw // 2 + 1))[:sh, :sw]
        dith = np.clip(np.rint(small.astype(np.float32) + tiled[..., None] * 11.0), 0, 255).astype(np.uint8)
        q_small = _kmeans_quantize_masked(dith, np.ones((sh, sw), dtype=bool), k=12, seed=seed + 251)
        big = np.repeat(np.repeat(q_small, PIXEL_FACTOR, axis=0), PIXEL_FACTOR, axis=1)
        out = np.zeros((h, w, 3), dtype=np.uint8)
        out[:big.shape[0], :big.shape[1]] = big[:h, :w]
    else:
        raise ValueError(f"unknown style {style!r}")

    return np.dstack([out, np.full((h, w), 255, dtype=np.uint8)])


def stylize_shadow_layer(shadow_rgba: np.ndarray, style: str) -> np.ndarray:
    """Stylize a `blend='multiply'` cast-shadow layer (`(H, W, 4)` straight RGBA with constant shadow tint)."""
    out = shadow_rgba.copy()
    alpha = out[..., 3]
    if not np.any(alpha > 0):
        return out
    h, w = alpha.shape
    tint = np.median(out[alpha > 0, :3], axis=0).astype(np.uint8)

    if style == "photoreal":
        a_out = cv2.GaussianBlur(alpha, (9, 9), 2.2)
    elif style == "toon_3d":
        a_out = cv2.GaussianBlur(alpha, (5, 5), 1.2)
    elif style in ("cel_anime", "flat_vector"):
        # Crisp stylized 2D shadow silhouette with clean 1-px antialiased rim
        peak = int(np.percentile(alpha[alpha > 0], 85))
        hard = np.where(alpha >= max(24, peak // 3), min(165, max(85, peak)), 0).astype(np.uint8)
        a_out = cv2.GaussianBlur(hard, (3, 3), 0.75)
    elif style == "painterly":
        a_out = cv2.GaussianBlur(alpha, (11, 11), 2.8)
    elif style == "pixel_art":
        sh, sw = h // PIXEL_FACTOR, w // PIXEL_FACTOR
        a_small = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
        peak = int(np.percentile(alpha[alpha > 0], 85))
        lvl = min(155, max(90, peak))
        s_small = np.where(a_small >= 36, lvl, 0).astype(np.uint8)
        # Drop 1-texel shadow specks
        lbl_s, cnt_s = ndimage.label(s_small > 0, structure=np.ones((3, 3), dtype=bool))
        if cnt_s > 1:
            sz_s = np.bincount(lbl_s.ravel())
            s_small[(lbl_s > 0) & (sz_s[lbl_s] < 2)] = 0
        big = np.repeat(np.repeat(s_small, PIXEL_FACTOR, axis=0), PIXEL_FACTOR, axis=1)
        a_out = np.zeros((h, w), dtype=np.uint8)
        a_out[:big.shape[0], :big.shape[1]] = big[:h, :w]
    else:
        raise ValueError(f"unknown style {style!r}")

    a_out[a_out < 5] = 0
    res = np.zeros((h, w, 4), dtype=np.uint8)
    active = a_out > 0
    res[active, :3] = tint
    res[..., 3] = a_out
    return clean_islands_and_bleed(res, min_island=MIN_ISLAND, bleed=2)

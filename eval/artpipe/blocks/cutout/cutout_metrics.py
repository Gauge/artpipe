"""Measured known-answer validation checks and planted-defect controls for building block 3 (cutout).

All checks are deterministic pixel/geometry measurements — no visual inspection or VLM calls:
- `alpha_mae` (`sad_kpx` in extras): resolution-normalized Sum of Absolute Differences `mean(|A_pred - A_gt|)`.
- `grad_error`: normalized 1st-order Gaussian-derivative spatial gradient error along the alpha boundary.
- `boundary_iou`: soft contour/thin-part/semi-transparent Boundary IoU within distance `d = 2%` of diagonal.
- `subject_holes`: false interior hole share inside the eroded opaque subject core (+ discrete `hole_count`).
- `bg_islands`: leaked background alpha mass outside the dilated ground-truth silhouette (+ `island_count`).
- `spill_halo`: perimeter-normalized foreground colour spill + outer alpha halo error on opposite-luminance plates.
- `pixel_art_binary`: count of fractional `0 < alpha < 255` pixels on hard-edged pixel-art items (limit `== 0`).
"""

from __future__ import annotations

from functools import lru_cache
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

ROOT = Path(__file__).resolve().parents[3]
_TOOLS = str(ROOT / "tools/artpipe")
if _TOOLS in sys.path:
    sys.path.remove(_TOOLS)
sys.path.insert(0, _TOOLS)

DEFAULT_LIMITS: dict[str, float | int] = {
    "alpha_mae": 0.025,
    "grad_error": 0.30,
    "boundary_iou": 0.85,
    "subject_holes": 0.02,
    "bg_islands": 0.02,
    "spill_halo": 14.0,
    "pixel_art_binary": 0,
}


def composite_rgba(fg_rgba: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    """Composite straight-alpha `fg_rgba` (H, W, 4) over `bg_rgb` (H, W, 3) -> uint8 (H, W, 3)."""
    fg = np.asarray(fg_rgba, dtype=np.uint8)
    bg = np.asarray(bg_rgb, dtype=np.uint8)[..., :3]
    a = fg[..., 3:4].astype(np.float32) / 255.0
    comp = fg[..., :3].astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a)
    return np.rint(np.clip(comp, 0.0, 255.0)).astype(np.uint8)


def prepare_known_fg(
    rgba_u8: np.ndarray,
    *,
    orig_rgb_u8: np.ndarray | None = None,
    fix_truncation: bool = False,
    binary: bool = False,
) -> np.ndarray:
    """Normalize a known-answer foreground RGBA layer so straight RGB has zero baked-in backdrop fringe."""
    import cutout
    from checks import figure as fig

    arr = np.array(rgba_u8, dtype=np.uint8, copy=True)
    rgb = arr[..., :3]
    a = arr[..., 3]

    if binary:
        a = np.where(a >= 128, 255, 0).astype(np.uint8)
    elif fix_truncation:
        # ComfyUI RemoveBackground used int(255. * sigmoid(x)), leaving 254 across solid interiors.
        a = np.where(a >= 253, 255, np.where(a <= 2, 0, a)).astype(np.uint8)

    if orig_rgb_u8 is not None and not binary:
        orig = np.asarray(orig_rgb_u8, dtype=np.uint8)[..., :3]
        if orig.shape[:2] == a.shape:
            bg_tuple, spread = fig.border_colour(orig, return_spread=True)
            rgb = cutout.unmix_foreground(orig, a.astype(np.float32) / 255.0, bg_rgb=bg_tuple if spread <= 18.0 else None)
    else:
        zero = a == 0
        if zero.any():
            rgb = rgb.copy()
            rgb[zero] = 0

    return np.dstack((rgb, a))


@lru_cache(maxsize=8)
def _gauss_deriv_kernels(sigma: float = 1.4) -> tuple[np.ndarray, np.ndarray]:
    """1D Gaussian smoothing and normalized 1st-derivative kernels (unit step -> peak magnitude ~1.0)."""
    radius = max(3, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    g = np.exp(-(x * x) / (2.0 * sigma * sigma))
    g /= float(g.sum())
    dg = -x * g
    pos = float(dg[dg > 0].sum())
    if pos > 1e-8:
        dg /= pos
    return g, dg


def _grad_mag(alpha_f: np.ndarray) -> np.ndarray:
    g, dg = _gauss_deriv_kernels(1.4)
    gx = cv2.sepFilter2D(alpha_f, cv2.CV_32F, dg, g, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.sepFilter2D(alpha_f, cv2.CV_32F, g, dg, borderType=cv2.BORDER_REPLICATE)
    return np.hypot(gx, gy)


@lru_cache(maxsize=32)
def _disk(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def score_cutout(
    pred_rgba: np.ndarray,
    gt_fg_rgba: np.ndarray,
    bg_rgb: np.ndarray,
    *,
    hard_alpha: bool = False,
    check_binary: bool = False,
    limits: dict[str, float | int] | None = None,
) -> dict:
    """Measure alpha accuracy, boundary/thin-part preservation, topology defects, and edge halo/spill."""
    lim = {**DEFAULT_LIMITS, **(limits or {})}
    pred = np.asarray(pred_rgba, dtype=np.uint8)
    gt = np.asarray(gt_fg_rgba, dtype=np.uint8)
    bg = np.asarray(bg_rgb, dtype=np.uint8)[..., :3]
    h, w = gt.shape[:2]

    pa_u8 = pred[..., 3]
    ga_u8 = gt[..., 3]
    pa = pa_u8.astype(np.float32) / 255.0
    ga = ga_u8.astype(np.float32) / 255.0

    # 1. Alpha MAE & SAD (kilopixels)
    adiff = np.abs(pa - ga)
    alpha_mae = float(adiff.mean())
    sad_kpx = float(adiff.sum() / 1000.0)

    # 2. Spatial gradient error normalized by GT boundary support
    mag_p = _grad_mag(pa)
    mag_g = _grad_mag(ga)
    k4 = _disk(4)
    gt_band = (cv2.dilate((ga > 0.02).astype(np.uint8), k4) > 0) & ~(
        cv2.erode((ga >= 0.98).astype(np.uint8), k4) > 0
    )
    band_px = max(64, int(gt_band.sum()))
    grad_err = float(np.abs(mag_p - mag_g).sum() / band_px)

    # 3. Soft Boundary IoU (includes contour d-band, all thin parts <= 2d, and all semi-transparent regions)
    d = max(3, min(32, int(round(0.02 * math.hypot(h, w)))))
    kd = _disk(d)
    gt_core_d = cv2.erode((ga >= 0.95).astype(np.uint8), kd) > 0
    pr_core_d = cv2.erode((pa >= 0.95).astype(np.uint8), kd) > 0
    active_b = ~(gt_core_d & pr_core_d)
    b_num = float(np.minimum(pa[active_b], ga[active_b]).sum())
    b_den = float(np.maximum(pa[active_b], ga[active_b]).sum())
    boundary_iou = b_num / b_den if b_den > 1e-6 else 1.0

    m_den = float(np.maximum(pa, ga).sum())
    mask_iou = float(np.minimum(pa, ga).sum()) / m_den if m_den > 1e-6 else 1.0

    # 4. Subject holes (false missing alpha inside eroded solid GT interior)
    k2 = _disk(2)
    gt_solid = cv2.erode((ga >= 0.85).astype(np.uint8), k2) > 0
    solid_px = max(1, int(gt_solid.sum()))
    missing_core = np.where(gt_solid, np.clip(ga - pa, 0.0, 1.0), 0.0)
    hole_share = float(missing_core.sum() / solid_px)
    hole_mask = (gt_solid & (pa < 0.50)).astype(np.uint8)
    n_h, _, h_stats, _ = cv2.connectedComponentsWithStats(hole_mask, connectivity=4)
    min_hole_px = max(4, int(round(0.0002 * solid_px)))
    hole_count = int((h_stats[1:, cv2.CC_STAT_AREA] >= min_hole_px).sum()) if n_h > 1 else 0

    # 5. Background left in / detached islands outside 3px-dilated GT foreground
    k3 = _disk(3)
    outside_gt = ~(cv2.dilate((ga > 0.03).astype(np.uint8), k3) > 0)
    gt_mass = max(64.0, float(ga.sum()))
    bg_leak_share = float(pa[outside_gt].sum() / gt_mass)
    isl_mask = (outside_gt & (pa >= 0.20)).astype(np.uint8)
    n_i, _, i_stats, _ = cv2.connectedComponentsWithStats(isl_mask, connectivity=8)
    min_isl_px = max(6, int(round(0.00005 * h * w)))
    island_count = int((i_stats[1:, cv2.CC_STAT_AREA] >= min_isl_px).sum()) if n_i > 1 else 0

    # 6. Edge halo & colour spill when re-composited over maximum-contrast verification background
    pred_rgb = pred[..., :3].astype(np.float32)
    gt_rgb = gt[..., :3].astype(np.float32)
    bg_f = bg.astype(np.float32)
    bg_lum = 0.2126 * bg_f[..., 0] + 0.7152 * bg_f[..., 1] + 0.0722 * bg_f[..., 2]
    p_dark = np.array([18.0, 20.0, 26.0], dtype=np.float32)
    p_light = np.array([242.0, 243.0, 247.0], dtype=np.float32)
    p_opp = np.where((bg_lum >= 128.0)[..., None], p_dark, p_light)

    # 1. True composited spill zone: pixels where GT blended foreground with bg_rgb (0.04 <= ga <= 0.96)
    frac_both = (pa >= 0.04) & (pa <= 0.96) & (ga >= 0.04) & (ga <= 0.96)
    rgb_err = np.abs(pred_rgb - gt_rgb).mean(axis=2)
    e_spill = np.where(frac_both, pa * rgb_err, 0.0)

    # 2. Exterior alpha halo zone: 2..6 px outside outer silhouette hull (1px anti-aliasing step excluded)
    near_1px = binary_fill_holes(cv2.dilate((ga >= 0.20).astype(np.uint8), _disk(1)) > 0)
    outer_6px = cv2.dilate(near_1px.astype(np.uint8), _disk(5)) > 0
    outer_ring = outer_6px & (~near_1px)
    excess_a = np.clip(pa - ga, 0.0, 1.0)
    halo_rgb_err = np.abs(pred_rgb - p_opp).mean(axis=2)
    e_halo = np.where(outer_ring & (excess_a > 0.08), excess_a * halo_rgb_err, 0.0)

    perim_ring = (cv2.dilate(near_1px.astype(np.uint8), _disk(2)) > 0) ^ (
        cv2.erode(near_1px.astype(np.uint8), _disk(2)) > 0
    )
    perim_px = max(64, int((perim_ring | frac_both).sum()))
    spill_halo = float((e_spill.sum() + e_halo.sum()) / perim_px)

    checks = [
        {"name": "alpha_mae", "value": round(alpha_mae, 6), "op": "<=", "limit": lim["alpha_mae"], "unit": "alpha"},
        {"name": "grad_error", "value": round(grad_err, 5), "op": "<=", "limit": lim["grad_error"], "unit": "grad"},
        {"name": "boundary_iou", "value": round(boundary_iou, 5), "op": ">=", "limit": lim["boundary_iou"], "unit": "iou"},
        {"name": "subject_holes", "value": round(hole_share, 6), "op": "<=", "limit": lim["subject_holes"], "unit": "share"},
        {"name": "bg_islands", "value": round(bg_leak_share, 6), "op": "<=", "limit": lim["bg_islands"], "unit": "share"},
        {"name": "spill_halo", "value": round(spill_halo, 4), "op": "<=", "limit": lim["spill_halo"], "unit": "levels"},
    ]
    if hard_alpha or check_binary:
        frac_px = int(((pa_u8 > 0) & (pa_u8 < 255)).sum())
        checks.append(
            {
                "name": "pixel_art_binary",
                "value": frac_px,
                "op": "==",
                "limit": int(lim["pixel_art_binary"]),
                "unit": "px",
            }
        )

    return {
        "checks": checks,
        "sad_kpx": round(sad_kpx, 4),
        "mask_iou": round(mask_iou, 5),
        "hole_count": hole_count,
        "island_count": island_count,
    }


def plant_defect(gt_fg_rgba: np.ndarray, bg_rgb: np.ndarray, target_check: str) -> np.ndarray:
    """Synthesize a realistic bad cutout RGBA targeting `target_check` for check validation."""
    gt = np.array(gt_fg_rgba, dtype=np.uint8, copy=True)
    bg = np.asarray(bg_rgb, dtype=np.uint8)[..., :3]
    comp = composite_rgba(gt, bg)
    h, w = gt.shape[:2]
    ga = gt[..., 3].astype(np.float32) / 255.0
    out_rgb = gt[..., :3].copy()
    out_a = gt[..., 3].copy()

    if target_check == "alpha_mae":
        # Severe under-segmentation: erase ~45% of foreground + background spill slab
        ys, xs = np.nonzero(ga > 0.2)
        if ys.size:
            cut_y = int(np.quantile(ys, 0.52))
            out_a[cut_y:, :] = 0
            out_rgb[cut_y:, :] = 0
        # Also include a slab of unremoved background when foreground is small relative to canvas
        if float(ga.mean()) < 0.12:
            slab_h = max(8, h // 5)
            out_a[:slab_h, :] = 255
            out_rgb[:slab_h, :] = comp[:slab_h, :]

    elif target_check == "grad_error":
        # High-frequency staircase + period-8 sawtooth chatter tuned to sigma=1.4 derivative peak
        k6 = _disk(6)
        band = (cv2.dilate((ga > 0.02).astype(np.uint8), k6) > 0) & ~(
            cv2.erode((ga >= 0.98).astype(np.uint8), k6) > 0
        )
        yy, xx = np.indices((h, w))
        checker = (((xx // 4 + yy // 4) % 2) * 255).astype(np.uint8)
        out_a = np.where(band, checker, out_a).astype(np.uint8)

    elif target_check == "boundary_iou":
        # Morphological erosion/opening snaps off thin parts, hair strands, and shrinks contour
        r = max(4, min(22, int(round(0.018 * math.hypot(h, w)))))
        out_a = cv2.erode(out_a, _disk(r))
        out_rgb[out_a == 0] = 0

    elif target_check == "subject_holes":
        # False interior holes punched inside opaque torso/body (camouflage / white-on-white dropout)
        k2 = _disk(3)
        solid = cv2.erode((ga >= 0.90).astype(np.uint8), k2)
        ys, xs = np.nonzero(solid > 0)
        if ys.size >= 32:
            cy = int(np.median(ys))
            cx = int(np.median(xs))
            rh = max(4, int(round(0.14 * (ys.max() - ys.min() + 1))))
            rw = max(4, int(round(0.16 * (xs.max() - xs.min() + 1))))
            hole = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(hole, (cx, cy), (rw, rh), 0, 0, 360, 255, -1)
            punch = (hole > 0) & (solid > 0)
            out_a[punch] = 0
            out_rgb[punch] = 0

    elif target_check == "bg_islands":
        # Background left in: unremoved background patches / clutter islands scaled to subject mass
        outside = ~(cv2.dilate((ga > 0.03).astype(np.uint8), _disk(5)) > 0)
        ys, xs = np.nonzero(outside)
        if ys.size >= 64:
            fg_area = max(64.0, float(ga.sum()))
            patch_r = max(6, int(round(math.sqrt(0.03 * fg_area / math.pi))))
            for q in (0.12, 0.36, 0.62, 0.86):
                idx = int(q * (ys.size - 1))
                py, px = int(ys[idx]), int(xs[idx])
                patch = np.zeros((h, w), dtype=np.uint8)
                cv2.circle(patch, (px, py), patch_r, 255, -1)
                leak = (patch > 0) & outside
                out_a[leak] = 245
                out_rgb[leak] = comp[leak]

    elif target_check == "spill_halo":
        # Halo & colour fringe: dilated 5px outer background halo + un-despilled backdrop fringe RGB
        dil = cv2.dilate(out_a, _disk(5))
        soft = cv2.GaussianBlur(dil, (7, 7), sigmaX=1.8)
        out_a = np.maximum(out_a, soft)
        bg_med_lum = float(0.2126 * bg[..., 0].mean() + 0.7152 * bg[..., 1].mean() + 0.0722 * bg[..., 2].mean())
        fringe_bg = np.full((h, w, 3), (250, 252, 250) if bg_med_lum >= 128.0 else (12, 14, 18), dtype=np.uint8)
        dirty_comp = composite_rgba(gt, fringe_bg)
        ring = (out_a > 0) & (ga < 0.98)
        out_rgb[ring] = dirty_comp[ring]

    elif target_check == "pixel_art_binary":
        # Soft blurred anti-aliased alpha on a binary pixel-art sprite
        out_a = cv2.GaussianBlur(out_a, (5, 5), sigmaX=1.2)
        if not ((out_a > 0) & (out_a < 255)).any():
            out_a[0, 0] = 128

    else:
        raise ValueError(f"Unknown target_check {target_check!r}")

    return np.dstack((out_rgb, out_a))

"""Deterministic builder for `data/artpipe/validation/cutout_edge/` (`artpipe.block_cases/1`).

Builds 69 unbiased known-RGBA composited cutout cases complementing the shared `chars/`, `pixelchars/`,
`objects/`, `pixel/`, and `corpus/` sets so every declared variable regime has >= 18 items across >= 4 styles:
- 16 `subject="scene"` foreground-in-scene cases (all 8 styles x 2 scenes: `street` and `clearing`).
- 8 `longhair_gap_*` cases across 7 styles (`photoreal`, `semi_real` x2, `painterly`, `cel_anime`,
  `flat_vector`, `line_art`, `toon_3d`): long hair with background gaps both between strands and
  enclosed between hair and arms/body.
- 7 `fur` & `hair` sub-pixel strand cases across 5 styles.
- 10 `semi_transparent` cases across 6 styles (6 translucent `glass` lanterns + 4 volumetric `smoke` plumes).
- 3 `thin_parts` cases + 3 `frame_edge_multi` (2-3 borders) cases.
- 9 `white_on_white` cases across 7 styles + 9 `dark_on_dark` cases across 6 styles.
- 3 monochrome `achromatic_grey` cases (`photoreal`, `painterly`, `cel_anime`) + 2 `small_sprite` binary badges (`cel_anime`, `toon_3d`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for _p in (str(HERE), str(ROOT / "tools/artpipe")):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from backgrounds import make_background
from cutout_metrics import composite_rgba, prepare_known_fg


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_clean_fg(val_root: Path, rel_cutout: str, rel_orig: str | None = None, *, fix_trunc: bool = False, binary: bool = False):
    with Image.open(val_root / rel_cutout) as cim:
        rgba = np.asarray(cim.convert("RGBA"), dtype=np.uint8)
    orig = None
    if rel_orig and (val_root / rel_orig).is_file():
        with Image.open(val_root / rel_orig) as oim:
            orig = np.asarray(oim.convert("RGB"), dtype=np.uint8)
    return prepare_known_fg(rgba, orig_rgb_u8=orig, fix_truncation=fix_trunc, binary=binary)


def _trim_nonzero(rgba: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(rgba[..., 3] > 0)
    if not ys.size:
        return rgba
    return rgba[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1].copy()


def _place_on_canvas(
    fg_rgba: np.ndarray,
    canvas_hw: tuple[int, int],
    *,
    height_frac: float = 0.76,
    anchor: str = "bottom_center",
    nearest: bool = False,
) -> np.ndarray:
    """Scale and place `fg_rgba` onto an empty `(H, W, 4)` straight-alpha canvas."""
    ch, cw = int(canvas_hw[0]), int(canvas_hw[1])
    crop = _trim_nonzero(fg_rgba)
    fh, fw = crop.shape[:2]
    if nearest:
        scale_i = max(1, min(ch // max(1, fh), cw // max(1, fw), int(round((ch * height_frac) / max(1, fh)))))
        nh, nw = min(ch, fh * scale_i), min(cw, fw * scale_i)
        scaled = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    else:
        target_h = max(32, int(round(ch * height_frac)))
        scale = min(target_h / max(1, fh), (cw * 0.82) / max(1, fw))
        nh = max(16, min(ch, int(round(fh * scale))))
        nw = max(16, min(cw, int(round(fw * scale))))
        a_f = crop[..., 3:4].astype(np.float32) / 255.0
        pre = np.concatenate([crop[..., :3].astype(np.float32) * a_f, a_f], axis=2)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        pre_s = cv2.resize(pre, (nw, nh), interpolation=interp)
        sa = np.clip(pre_s[..., 3:4], 0.0, 1.0)
        srgb = np.where(sa > (0.5 / 255.0), np.clip(pre_s[..., :3] / np.maximum(sa, 1e-4), 0.0, 255.0), 0.0)
        scaled = np.dstack((np.rint(srgb).astype(np.uint8), np.rint(sa[..., 0] * 255.0).astype(np.uint8)))

    out = np.zeros((ch, cw, 4), dtype=np.uint8)
    if anchor == "bottom_center":
        y0, x0 = ch - nh, (cw - nw) // 2
    elif anchor == "bottom_left":
        y0, x0 = ch - nh, 0
    elif anchor == "bottom_right":
        y0, x0 = ch - nh, cw - nw
    else:
        y0, x0 = (ch - nh) // 2, (cw - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = scaled
    return out


def _add_supersampled_strands(
    fg_rgba: np.ndarray,
    *,
    seed: int,
    count: int = 380,
    min_len: float = 5.0,
    max_len: float = 14.0,
    y_max_frac: float = 0.65,
    curl: float = 0.25,
    thickness_4x: int = 2,
) -> np.ndarray:
    """Add physically integrated 4x-supersampled sub-pixel fur/hair strands along the subject contour."""
    rng = np.random.default_rng(seed)
    h, w = fg_rgba.shape[:2]
    a_f = fg_rgba[..., 3].astype(np.float32) / 255.0
    solid = (a_f >= 0.85).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    contour = (solid > 0) & ~(cv2.erode(solid, k3) > 0)

    smooth = cv2.GaussianBlur(a_f, (15, 15), sigmaX=4.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)

    ys, xs = np.nonzero(contour)
    if ys.size < 32:
        return fg_rgba
    y_top, y_bot = int(ys.min()), int(ys.max())
    y_lim = y_top + int(round((y_bot - y_top) * y_max_frac))
    keep = ys <= y_lim
    if int(keep.sum()) >= 32:
        ys, xs = ys[keep], xs[keep]

    pad = int(math.ceil(max_len + 6))
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    sh, sw = y1 - y0, x1 - x0

    hi_a = np.zeros((sh * 4, sw * 4), dtype=np.float32)
    hi_rgb_acc = np.zeros((sh * 4, sw * 4, 3), dtype=np.float32)
    hi_w_acc = np.zeros((sh * 4, sw * 4), dtype=np.float32)

    picks = rng.choice(ys.size, size=min(count, ys.size), replace=ys.size < count)
    for idx in picks:
        py, px = int(ys[idx]), int(xs[idx])
        nx, ny = -float(gx[py, px]), -float(gy[py, px])
        norm = math.hypot(nx, ny)
        if norm < 1e-4:
            continue
        nx, ny = nx / norm, ny / norm
        angle = math.atan2(ny, nx) + float(rng.normal(0.0, 0.30))
        length = float(rng.uniform(min_len, max_len))
        iy = int(np.clip(round(py - 2.0 * ny), 0, h - 1))
        ix = int(np.clip(round(px - 2.0 * nx), 0, w - 1))
        col = fg_rgba[iy, ix, :3].astype(np.float32)
        if fg_rgba[iy, ix, 3] < 180:
            col = fg_rgba[py, px, :3].astype(np.float32)
        col = np.clip(col * float(rng.uniform(0.88, 1.12)), 0.0, 255.0)

        sx = (px - x0 + 0.5) * 4.0
        sy = (py - y0 + 0.5) * 4.0
        bend = float(rng.normal(0.0, curl))
        pts = [(sx, sy)]
        for seg in (0.35, 0.70, 1.0):
            ang_s = angle + bend * seg
            pts.append((sx + math.cos(ang_s) * length * 4.0 * seg, sy + math.sin(ang_s) * length * 4.0 * seg))

        strand_mask = np.zeros((sh * 4, sw * 4), dtype=np.uint8)
        for s_i, op in enumerate((0.92, 0.68, 0.38)):
            p_a = (int(round(pts[s_i][0])), int(round(pts[s_i][1])))
            p_b = (int(round(pts[s_i + 1][0])), int(round(pts[s_i + 1][1])))
            th = max(1, thickness_4x if s_i == 0 else 1)
            strand_mask.fill(0)
            cv2.line(strand_mask, p_a, p_b, int(round(op * 255)), thickness=th, lineType=cv2.LINE_AA)
            nz = strand_mask > 0
            if nz.any():
                val = strand_mask[nz].astype(np.float32) / 255.0
                hi_a[nz] = np.maximum(hi_a[nz], val)
                hi_rgb_acc[nz] += col[None, :] * val[:, None]
                hi_w_acc[nz] += val

    lo_a = cv2.resize(hi_a, (sw, sh), interpolation=cv2.INTER_AREA)
    hi_rgb = np.where(hi_w_acc[..., None] > 1e-5, hi_rgb_acc / np.maximum(hi_w_acc[..., None], 1e-5), 0.0)
    lo_rgb = cv2.resize(hi_rgb, (sw, sh), interpolation=cv2.INTER_AREA)

    out = fg_rgba.copy()
    sub = out[y0:y1, x0:x1]
    base_a = sub[..., 3].astype(np.float32) / 255.0
    base_rgb = sub[..., :3].astype(np.float32)
    comb_a = base_a + lo_a * (1.0 - base_a)
    comb_rgb = np.where(
        comb_a[..., None] > 1e-4,
        (base_rgb * base_a[..., None] + lo_rgb * lo_a[..., None] * (1.0 - base_a[..., None]))
        / np.maximum(comb_a[..., None], 1e-4),
        0.0,
    )
    sub[..., :3] = np.rint(np.clip(comb_rgb, 0.0, 255.0)).astype(np.uint8)
    sub[..., 3] = np.rint(np.clip(comb_a, 0.0, 1.0) * 255.0).astype(np.uint8)
    sub[sub[..., 3] == 0, :3] = 0
    return out


def _add_arching_hair_locks(fg_rgba: np.ndarray, *, seed: int = 77) -> np.ndarray:
    """Add multi-strand arching long hair locks from temples to elbows, enclosing hair-to-body gaps."""
    rng = np.random.default_rng(seed)
    h, w = fg_rgba.shape[:2]
    ys, xs = np.nonzero(fg_rgba[..., 3] >= 200)
    if ys.size < 64:
        return fg_rgba
    y_top, y_bot = int(ys.min()), int(ys.max())
    fig_h = max(32, y_bot - y_top)
    head_band = (ys >= y_top + int(0.03 * fig_h)) & (ys <= y_top + int(0.14 * fig_h))
    mid_band = (ys >= y_top + int(0.36 * fig_h)) & (ys <= y_top + int(0.48 * fig_h))
    if not head_band.any() or not mid_band.any():
        return fg_rgba

    head_xs = xs[head_band]
    mid_xs = xs[mid_band]
    head_y = int(np.median(ys[head_band]))
    mid_y = int(np.median(ys[mid_band]))
    hair_px = fg_rgba[ys[head_band], head_xs, :3].astype(np.float32)
    hair_col = np.median(hair_px, axis=0)

    # Downsample to 2x supersampling grid on upper 60% crop for speed
    y1 = min(h, mid_y + int(0.12 * fig_h))
    hi_a = np.zeros((y1 * 2, w * 2), dtype=np.float32)
    hi_rgb = np.zeros((y1 * 2, w * 2, 3), dtype=np.float32)
    hi_w = np.zeros((y1 * 2, w * 2), dtype=np.float32)

    for side_sign, hx_anchor, mx_anchor in [
        (-1.0, int(head_xs.min()) + 4, int(mid_xs.min()) + 6),
        (1.0, int(head_xs.max()) - 4, int(mid_xs.max()) - 6),
    ]:
        for s_idx in range(14):
            bow = (24.0 + s_idx * 2.6) * side_sign
            col_s = np.clip(hair_col * float(rng.uniform(0.84, 1.14)), 0.0, 255.0)
            ts = np.linspace(0.0, 1.0, 24)
            pts = []
            for t in ts:
                px = (1.0 - t) * hx_anchor + t * mx_anchor + bow * math.sin(math.pi * t)
                py = (1.0 - t) * head_y + t * mid_y + float(rng.normal(0.0, 0.5))
                pts.append([int(round(px * 2.0)), int(round(py * 2.0))])
            pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            mask_s = np.zeros((y1 * 2, w * 2), dtype=np.uint8)
            th = 5 if (s_idx % 3 != 0) else 3  # Leave deliberate inter-strand gaps between locks
            op = int(round(float(rng.uniform(0.75, 0.98)) * 255))
            cv2.polylines(mask_s, [pts_arr], False, op, thickness=th, lineType=cv2.LINE_AA)
            nz = mask_s > 0
            if nz.any():
                v = mask_s[nz].astype(np.float32) / 255.0
                hi_a[nz] = np.maximum(hi_a[nz], v)
                hi_rgb[nz] += col_s[None, :] * v[:, None]
                hi_w[nz] += v

    lo_a = cv2.resize(hi_a, (w, y1), interpolation=cv2.INTER_AREA)
    lo_rgb = cv2.resize(
        np.where(hi_w[..., None] > 1e-5, hi_rgb / np.maximum(hi_w[..., None], 1e-5), 0.0),
        (w, y1),
        interpolation=cv2.INTER_AREA,
    )
    out = fg_rgba.copy()
    sub = out[:y1, :]
    ba = sub[..., 3].astype(np.float32) / 255.0
    brgb = sub[..., :3].astype(np.float32)
    ca = ba + lo_a * (1.0 - ba)
    crgb = np.where(
        ca[..., None] > 1e-4,
        (brgb * ba[..., None] + lo_rgb * lo_a[..., None] * (1.0 - ba[..., None])) / np.maximum(ca[..., None], 1e-4),
        0.0,
    )
    sub[..., :3] = np.rint(np.clip(crgb, 0.0, 255.0)).astype(np.uint8)
    sub[..., 3] = np.rint(np.clip(ca, 0.0, 1.0) * 255.0).astype(np.uint8)
    sub[sub[..., 3] == 0, :3] = 0
    return out


def _make_glass_lantern(fg_rgba: np.ndarray) -> np.ndarray:
    """Turn enclosed bright lantern pane pixels into translucent glass (`0.52..0.96` alpha + speculars)."""
    out = fg_rgba.copy()
    a = out[..., 3].astype(np.float32) / 255.0
    rgb = out[..., :3].astype(np.float32)
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    sat = rgb.max(axis=2) - rgb.min(axis=2)

    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    deep = cv2.erode((a >= 0.90).astype(np.uint8), k7) > 0
    pane = deep & (lum >= 165.0) & (sat <= 55.0)
    if int(pane.sum()) < 200 and deep.any():
        pane = deep & (lum >= float(np.quantile(lum[deep], 0.65)))

    pane_f = cv2.GaussianBlur(pane.astype(np.float32), (9, 9), sigmaX=2.2)
    h, w = a.shape
    yy, xx = np.ogrid[:h, :w]
    spec = 0.28 * np.exp(-(((xx - w * 0.48) + 0.55 * (yy - h * 0.50)) ** 2) / (2.0 * 18.0 ** 2))
    glass_a = np.clip(0.56 + spec + 0.12 * ((lum - 165.0) / 90.0), 0.52, 0.96)
    new_a = a * (1.0 - pane_f) + np.minimum(a, glass_a) * pane_f
    tint = np.clip(rgb * 1.04 + np.array([10.0, 12.0, 16.0], dtype=np.float32), 0.0, 255.0)
    out[..., :3] = np.rint(rgb * (1.0 - pane_f[..., None]) + tint * pane_f[..., None]).astype(np.uint8)
    out[..., 3] = np.rint(np.clip(new_a, 0.0, 1.0) * 255.0).astype(np.uint8)
    return out


def _add_smoke_plume(fg_rgba: np.ndarray, *, seed: int) -> np.ndarray:
    """Attach a rising continuous soft-alpha smoke plume above an opaque lantern/torch subject."""
    rng = np.random.default_rng(seed)
    out = fg_rgba.copy()
    h, w = out.shape[:2]
    ys, xs = np.nonzero(out[..., 3] >= 180)
    if not ys.size:
        return out
    top_y = int(ys.min())
    top_xs = xs[ys <= top_y + 18]
    cx0 = float(np.median(top_xs)) if top_xs.size else w * 0.5

    if top_y < int(h * 0.24):
        shift = int(h * 0.24) - top_y
        shifted = np.zeros_like(out)
        keep_h = h - shift
        shifted[shift:, :] = out[:keep_h, :]
        out = shifted
        top_y += shift

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    t = np.clip((float(top_y + 8) - yy) / max(32.0, float(top_y + 8)), 0.0, 1.0)
    active = (yy <= float(top_y + 10)) & (t > 0.0)
    phase = float(rng.uniform(0.0, 3.14))
    center_x = cx0 + 22.0 * np.sin(4.2 * t + phase) * (t ** 0.8)
    sigma_x = 12.0 + 34.0 * (t ** 0.85)
    plume = np.exp(-0.5 * ((xx - center_x) / sigma_x) ** 2)
    wisp = 0.72 + 0.28 * np.sin(xx / 13.0 + 3.0 * t) * np.cos(yy / 17.0 + phase)
    envelope = np.sin(np.pi * np.clip(t * 0.92 + 0.06, 0.0, 1.0)) ** 0.75 * (1.0 - 0.55 * t)
    smoke_a = np.where(active, np.clip(0.76 * plume * wisp * envelope, 0.0, 0.78), 0.0)
    smoke_a[smoke_a < 0.025] = 0.0
    smoke_a = cv2.GaussianBlur(smoke_a.astype(np.float32), (7, 7), sigmaX=1.6)

    smoke_rgb = np.stack(
        [216.0 + 16.0 * (1.0 - t), 220.0 + 14.0 * (1.0 - t), 228.0 + 14.0 * (1.0 - t)],
        axis=2,
    )
    base_a = out[..., 3].astype(np.float32) / 255.0
    base_rgb = out[..., :3].astype(np.float32)
    comb_a = base_a + smoke_a * (1.0 - base_a)
    comb_rgb = np.where(
        comb_a[..., None] > 1e-4,
        (base_rgb * base_a[..., None] + smoke_rgb * smoke_a[..., None] * (1.0 - base_a[..., None]))
        / np.maximum(comb_a[..., None], 1e-4),
        0.0,
    )
    out[..., :3] = np.rint(np.clip(comb_rgb, 0.0, 255.0)).astype(np.uint8)
    out[..., 3] = np.rint(np.clip(comb_a, 0.0, 1.0) * 255.0).astype(np.uint8)
    out[out[..., 3] == 0, :3] = 0
    return out


def _add_thin_rods(fg_rgba: np.ndarray) -> np.ndarray:
    """Attach crisp 4x-supersampled 2px staff and antenna rods to a subject."""
    h, w = fg_rgba.shape[:2]
    ys, xs = np.nonzero(fg_rgba[..., 3] >= 200)
    if not ys.size:
        return fg_rgba
    top_y, bot_y = int(ys.min()), int(ys.max())
    cx = int(np.median(xs))
    col = np.median(fg_rgba[..., :3][fg_rgba[..., 3] >= 200], axis=0).astype(np.float32)
    rod_col = np.clip(col * 0.55 + np.array([35.0, 32.0, 30.0]), 20.0, 220.0)

    hi = np.zeros((h * 4, w * 4), dtype=np.uint8)
    rx = min(w - 18, int(xs.max()) + 22)
    cv2.line(hi, (rx * 4, max(8, top_y - 28) * 4), ((rx - 28) * 4, min(h - 4, bot_y) * 4), 255, thickness=9, lineType=cv2.LINE_AA)
    cv2.line(hi, (cx * 4, (top_y + 24) * 4), ((cx - 34) * 4, max(6, top_y - 46) * 4), 255, thickness=6, lineType=cv2.LINE_AA)
    cv2.line(hi, ((cx + 14) * 4, (top_y + 24) * 4), ((cx + 46) * 4, max(6, top_y - 42) * 4), 255, thickness=6, lineType=cv2.LINE_AA)
    cv2.circle(hi, (rx * 4, max(24, top_y) * 4), 44, 255, thickness=7, lineType=cv2.LINE_AA)

    rod_a = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    out = fg_rgba.copy()
    base_a = out[..., 3].astype(np.float32) / 255.0
    base_rgb = out[..., :3].astype(np.float32)
    comb_a = base_a + rod_a * (1.0 - base_a)
    comb_rgb = np.where(
        comb_a[..., None] > 1e-4,
        (base_rgb * base_a[..., None] + rod_col[None, None, :] * rod_a[..., None] * (1.0 - base_a[..., None]))
        / np.maximum(comb_a[..., None], 1e-4),
        0.0,
    )
    out[..., :3] = np.rint(np.clip(comb_rgb, 0.0, 255.0)).astype(np.uint8)
    out[..., 3] = np.rint(np.clip(comb_a, 0.0, 1.0) * 255.0).astype(np.uint8)
    return out


def _crop_multi_border(fg_rgba: np.ndarray, borders: int = 3) -> np.ndarray:
    """Crop tightly around the upper/mid subject so foreground cleanly touches 2 or 3 frame borders."""
    crop = _trim_nonzero(fg_rgba)
    fh, fw = crop.shape[:2]
    if borders >= 3:
        y0, y1 = int(round(fh * 0.06)), int(round(fh * 0.78))
        x0 = int(round(fw * 0.14))
        sub = crop[y0:y1, x0:].copy()
        sh, sw = sub.shape[:2]
        pad_r = max(48, int(round(sw * 0.45)))
        out = np.zeros((sh, sw + pad_r, 4), dtype=np.uint8)
        out[:, :sw] = sub
        return out
    y1, x1 = int(round(fh * 0.82)), int(round(fw * 0.86))
    sub = crop[:y1, :x1].copy()
    sh, sw = sub.shape[:2]
    pad_t, pad_l = max(36, int(round(sh * 0.18))), max(48, int(round(sw * 0.36)))
    out = np.zeros((sh + pad_t, sw + pad_l, 4), dtype=np.uint8)
    out[pad_t:, pad_l:] = sub
    return out


def _to_achromatic(fg_rgba: np.ndarray) -> np.ndarray:
    """Convert foreground RGB to neutral greyscale luminance while preserving exact alpha."""
    out = fg_rgba.copy()
    rgb = out[..., :3].astype(np.float32)
    lum = np.rint(np.clip(0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2], 0.0, 255.0)).astype(np.uint8)
    out[..., 0] = lum
    out[..., 1] = lum
    out[..., 2] = lum
    out[out[..., 3] == 0, :3] = 0
    return out


def _to_small_binary_badge(fg_rgba: np.ndarray, size: int = 192, n_colours: int = 12) -> np.ndarray:
    """Build a crisp <=192px binary-alpha limited-palette sprite/badge from a clean cutout."""
    placed = _place_on_canvas(fg_rgba, (size, size), height_frac=0.82, anchor="center", nearest=False)
    a_bin = np.where(placed[..., 3] >= 128, 255, 0).astype(np.uint8)
    rgb = placed[..., :3].copy()
    # Posterize RGB to a crisp limited palette
    step = max(16, 256 // max(2, int(round(n_colours ** (1.0 / 3.0)))))
    rgb = ((rgb // step) * step + step // 2).clip(0, 255).astype(np.uint8)
    rgb[a_bin == 0] = 0
    return np.dstack((rgb, a_bin))


def _save_case(
    out_root: Path,
    case_id: str,
    *,
    style: str,
    subject: str,
    fg_rgba: np.ndarray,
    bg_rgb: np.ndarray,
    tags: list[str],
    source: dict,
    licence: str,
) -> dict:
    cdir = out_root / "cases" / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    comp = composite_rgba(fg_rgba, bg_rgb)

    img_rel = f"cases/{case_id}/image.png"
    cut_rel = f"cases/{case_id}/cutout.png"
    bg_rel = f"cases/{case_id}/background.png"

    Image.fromarray(comp, "RGB").save(out_root / img_rel)
    Image.fromarray(fg_rgba, "RGBA").save(out_root / cut_rel)
    Image.fromarray(bg_rgb, "RGB").save(out_root / bg_rel)

    a = fg_rgba[..., 3]
    is_bin = not bool(((a > 0) & (a < 255)).any())
    h, w = a.shape
    return {
        "id": case_id,
        "style": style,
        "subject": subject,
        "image": img_rel,
        "cutout": cut_rel,
        "files": {"background": bg_rel},
        "props": {
            "size": [int(w), int(h)],
            "mode": "RGB",
            "bit_depth": 8,
            "palette": False,
            "alpha": "binary" if is_bin else "soft",
            "format": "PNG",
        },
        "tags": ["cutout_edge", *tags],
        "source": {**source, "sha256": _sha256(out_root / img_rel)},
        "licence": licence,
    }


def _chars_lic(val_root: Path, char_id: str, fallback: str) -> str:
    mf_p = val_root / "chars/manifest.json"
    if mf_p.is_file():
        doc = json.loads(mf_p.read_text())
        for c in doc.get("cases", []):
            if c["id"] == char_id and c.get("licence"):
                return c["licence"]
    return fallback


def build(val_root: Path | None = None) -> Path:
    if val_root is None:
        import paths

        val_root = Path(paths.runtime_home) / "data/artpipe/validation"
    val_root = Path(val_root).resolve()
    out_root = val_root / "cutout_edge"
    out_root.mkdir(parents=True, exist_ok=True)
    # Which local chars/ cases feed the long-hair and white-on-white rows (case ids stay local).
    roles_p = val_root / "chars/cutout_roles.json"
    roles = json.loads(roles_p.read_text()) if roles_p.is_file() else {}

    gen_lic = "CC0-1.0 (project generated-and-composited validation asset, eval/artpipe/blocks/cutout/build_cases.py)"
    cases: list[dict] = []

    # ------------------------------------------------------------------
    # 1. 16 subject="scene" foreground-in-scene cases (8 styles x 2 scenes)
    # ------------------------------------------------------------------
    scene_pairs = [
        ("photoreal", "chars/cases/photoreal_ranger/cutout.png", "chars/cases/photoreal_ranger/clean.png",
         "chars/cases/photoreal_artisan/cutout.png", "chars/cases/photoreal_artisan/clean.png", False),
        ("semi_real", "chars/cases/semi_real_officer/cutout.png", "chars/cases/semi_real_officer/clean.png",
         "chars/cases/semi_real_paladin/cutout.png", "chars/cases/semi_real_paladin/clean.png", False),
        ("painterly", "chars/cases/painterly_traveller/cutout.png", "chars/cases/painterly_traveller/clean.png",
         "chars/cases/painterly_scholar/cutout.png", "chars/cases/painterly_scholar/clean.png", False),
        ("cel_anime", "chars/cases/cel_anime_knight/cutout.png", "chars/cases/cel_anime_knight/clean.png",
         "chars/cases/cel_anime_apprentice/cutout.png", "chars/cases/cel_anime_apprentice/clean.png", False),
        ("flat_vector", "chars/cases/flat_vector_kid/cutout.png", "chars/cases/flat_vector_kid/clean.png",
         "chars/cases/flat_vector_courier/cutout.png", "chars/cases/flat_vector_courier/clean.png", False),
        ("line_art", "chars/cases/line_art_monk/cutout.png", "chars/cases/line_art_monk/clean.png",
         "chars/cases/line_art_aviator/cutout.png", "chars/cases/line_art_aviator/clean.png", False),
        ("pixel_art", "pixel/cases/character_cell4/image.png", None,
         "pixel/cases/character_cell7_off35/image.png", None, True),
        ("toon_3d", "chars/cases/toon_3d_captain/cutout.png", "chars/cases/toon_3d_captain/clean.png",
         "chars/cases/toon_3d_mage/cutout.png", "chars/cases/toon_3d_mage/clean.png", False),
    ]

    for style, cut1, orig1, cut2, orig2, is_pix in scene_pairs:
        canvas_hw = (180, 320) if is_pix else (540, 960)
        for env, cut_rel, orig_rel, anchor, edge_tag in [
            ("street", cut1, orig1, "bottom_center", "frame_edge_1"),
            ("clearing", cut2, orig2, "bottom_left", "frame_edge_multi"),
        ]:
            fg_src = _load_clean_fg(val_root, cut_rel, orig_rel, fix_trunc=cut_rel.startswith("objects/"), binary=is_pix)
            fg_canvas = _place_on_canvas(
                fg_src,
                canvas_hw,
                height_frac=0.72 if is_pix else 0.80,
                anchor=anchor,
                nearest=is_pix,
            )
            sc_path = val_root / f"scenes/cases/{style}_{env}/image.png"
            with Image.open(sc_path) as sim:
                sc_rgb = np.asarray(sim.convert("RGB"), dtype=np.uint8)
            interp = cv2.INTER_NEAREST if is_pix else cv2.INTER_AREA
            bg_rgb = cv2.resize(sc_rgb, (canvas_hw[1], canvas_hw[0]), interpolation=interp)
            tgs = ["scene_fg", "frame_edge", edge_tag, "bg_scene"]
            if is_pix:
                tgs.append("pixel_binary")
            cases.append(
                _save_case(
                    out_root,
                    f"scene_{style}_{env}",
                    style=style,
                    subject="scene",
                    fg_rgba=fg_canvas,
                    bg_rgb=bg_rgb,
                    tags=tgs,
                    source={"kind": "composited", "fg": cut_rel, "bg": f"scenes/cases/{style}_{env}/image.png"},
                    licence=gen_lic,
                )
            )

    # ------------------------------------------------------------------
    # 2. Long hair with background gaps (between strands AND between hair & arms/body: 8 cases across 7 styles)
    # ------------------------------------------------------------------
    longhair_specs = [tuple(r) for r in roles.get("longhair_gap", [])]
    for cid, style, char_id, bg_kind, aux_rel, add_arches, seed in longhair_specs:
        cut_rel = f"chars/cases/{char_id}/cutout.png"
        orig_rel = f"chars/cases/{char_id}/clean.png"
        fg0 = _load_clean_fg(val_root, cut_rel, orig_rel)
        # Keep high-res corpus sheets at <= 1100px longest side for crisp, fast inference
        if max(fg0.shape[:2]) > 1100:
            scale = 1024.0 / max(fg0.shape[:2])
            fg0 = _place_on_canvas(fg0, (int(round(fg0.shape[0] * scale)), int(round(fg0.shape[1] * scale))), height_frac=0.94, anchor="center")
        if add_arches:
            fg0 = _add_arching_hair_locks(fg0, seed=seed)
        fg_lh = _add_supersampled_strands(fg0, seed=seed, count=360, min_len=6.0, max_len=16.0, y_max_frac=0.72, curl=0.38, thickness_4x=1)
        bg = make_background(
            bg_kind,
            fg_lh.shape[:2],
            fg_rgba=fg_lh,
            seed_key=cid,
            scene_path=(val_root / aux_rel) if (bg_kind == "scene" and aux_rel) else None,
            texture_path=(val_root / aux_rel) if (bg_kind == "busy" and aux_rel) else None,
        )
        cases.append(
            _save_case(
                out_root,
                cid,
                style=style,
                subject="character",
                fg_rgba=fg_lh,
                bg_rgb=bg,
                tags=["hair", "long_hair_gaps", "enclosed_bg_pocket", "soft_edge", f"bg_{bg_kind}"],
                source={"kind": "composited_long_hair_gaps", "base": cut_rel},
                licence=_chars_lic(val_root, char_id, gen_lic),
            )
        )

    # ------------------------------------------------------------------
    # 3. Fur (4 cases) & Hair wisps (3 cases)
    # ------------------------------------------------------------------
    fur_specs = [
        ("fur_cloak_photoreal", "photoreal", "chars/cases/photoreal_ranger/cutout.png", "chars/cases/photoreal_ranger/clean.png", "scene", "scenes/cases/photoreal_clearing/image.png", 101),
        ("fur_collar_semi_real", "semi_real", "chars/cases/semi_real_paladin/cutout.png", "chars/cases/semi_real_paladin/clean.png", "gradient", None, 102),
        ("fur_pelt_painterly", "painterly", "objects/cases/painterly_lantern/cutout.png", "objects/cases/painterly_lantern/image.png", "busy", "textures/cases/painterly_stone/image.png", 103),
        ("fur_hood_toon_3d", "toon_3d", "chars/cases/toon_3d_captain/cutout.png", "chars/cases/toon_3d_captain/clean.png", "gradient", None, 104),
    ]
    for cid, style, cut_rel, orig_rel, bg_kind, aux_rel, seed in fur_specs:
        fg0 = _load_clean_fg(val_root, cut_rel, orig_rel, fix_trunc=cut_rel.startswith("objects/"))
        fg_fur = _add_supersampled_strands(fg0, seed=seed, count=460, min_len=5.0, max_len=13.0, y_max_frac=0.62, curl=0.22)
        bg = make_background(
            bg_kind,
            fg_fur.shape[:2],
            fg_rgba=fg_fur,
            seed_key=cid,
            scene_path=(val_root / aux_rel) if (bg_kind == "scene" and aux_rel) else None,
            texture_path=(val_root / aux_rel) if (bg_kind == "busy" and aux_rel) else None,
        )
        cases.append(
            _save_case(
                out_root,
                cid,
                style=style,
                subject="object" if cut_rel.startswith("objects/") else "character",
                fg_rgba=fg_fur,
                bg_rgb=bg,
                tags=["fur", "soft_edge", f"bg_{bg_kind}"],
                source={"kind": "procedural_augmentation", "base": cut_rel, "effect": "4x_supersampled_fur"},
                licence=gen_lic,
            )
        )

    hair_wisp_src = _load_clean_fg(val_root, "corpus/cases/image-hair/image.png")
    hair_canvas = _place_on_canvas(hair_wisp_src, (512, 384), height_frac=0.80, anchor="center")
    cases.append(
        _save_case(
            out_root,
            "hair_wisps_line_art",
            style="line_art",
            subject="object",
            fg_rgba=hair_canvas,
            bg_rgb=make_background("gradient", hair_canvas.shape[:2], fg_rgba=hair_canvas, seed_key="hair_wisps_line_art"),
            tags=["hair", "thin_parts", "soft_edge", "bg_gradient"],
            source={"kind": "composited", "base": "corpus/cases/image-hair/image.png"},
            licence=gen_lic,
        )
    )

    gwen_fg = _load_clean_fg(val_root, "chars/cases/cel_anime_licensed_gwen/cutout.png", "chars/cases/cel_anime_licensed_gwen/clean.png")
    gwen_hair = _add_supersampled_strands(gwen_fg, seed=202, count=320, min_len=6.0, max_len=16.0, y_max_frac=0.36, curl=0.45, thickness_4x=1)
    cases.append(
        _save_case(
            out_root,
            "hair_flyaway_cel_anime",
            style="cel_anime",
            subject="character",
            fg_rgba=gwen_hair,
            bg_rgb=make_background(
                "busy",
                gwen_hair.shape[:2],
                fg_rgba=gwen_hair,
                seed_key="hair_flyaway_cel_anime",
                texture_path=val_root / "textures/cases/flat_vector_foliage/image.png",
            ),
            tags=["hair", "soft_edge", "bg_busy"],
            source={"kind": "procedural_augmentation", "base": "chars/cases/cel_anime_licensed_gwen/cutout.png"},
            licence=_chars_lic(val_root, "cel_anime_licensed_gwen", gen_lic),
        )
    )

    off_fg = _load_clean_fg(val_root, "chars/cases/semi_real_officer/cutout.png", "chars/cases/semi_real_officer/clean.png")
    off_hair = _add_supersampled_strands(off_fg, seed=203, count=340, min_len=6.0, max_len=15.0, y_max_frac=0.30, curl=0.40, thickness_4x=1)
    cases.append(
        _save_case(
            out_root,
            "hair_strands_semi_real",
            style="semi_real",
            subject="character",
            fg_rgba=off_hair,
            bg_rgb=make_background(
                "scene",
                off_hair.shape[:2],
                fg_rgba=off_hair,
                seed_key="hair_strands_semi_real",
                scene_path=val_root / "scenes/cases/semi_real_street/image.png",
            ),
            tags=["hair", "soft_edge", "bg_scene"],
            source={"kind": "procedural_augmentation", "base": "chars/cases/semi_real_officer/cutout.png"},
            licence=gen_lic,
        )
    )

    # ------------------------------------------------------------------
    # 4. Glass / semi-transparent panels (6 cases across 6 styles) & Smoke plumes (4 cases across 4 styles)
    #    Total semi_transparent = 10 cases (20 items across 6 styles)
    # ------------------------------------------------------------------
    for style in ("photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "toon_3d"):
        cut_rel = f"objects/cases/{style}_lantern/cutout.png"
        orig_rel = f"objects/cases/{style}_lantern/image.png"
        lan_fg = _load_clean_fg(val_root, cut_rel, orig_rel, fix_trunc=True)
        glass_fg = _make_glass_lantern(lan_fg)
        bg = make_background(
            "scene",
            glass_fg.shape[:2],
            fg_rgba=glass_fg,
            seed_key=f"glass_lantern_{style}",
            scene_path=val_root / f"scenes/cases/{style}_street/image.png",
        )
        cases.append(
            _save_case(
                out_root,
                f"glass_lantern_{style}",
                style=style,
                subject="object",
                fg_rgba=glass_fg,
                bg_rgb=bg,
                tags=["glass", "transparent", "soft_edge", "bg_scene"],
                source={"kind": "procedural_augmentation", "base": cut_rel, "effect": "translucent_glass_pane"},
                licence=gen_lic,
            )
        )

    for idx, (style, bg_kind) in enumerate(
        [("photoreal", "dark_on_dark"), ("semi_real", "gradient"), ("painterly", "gradient"), ("toon_3d", "noise")]
    ):
        cut_rel = f"objects/cases/{style}_lantern/cutout.png"
        orig_rel = f"objects/cases/{style}_lantern/image.png"
        lan_fg = _load_clean_fg(val_root, cut_rel, orig_rel, fix_trunc=True)
        smoke_fg = _add_smoke_plume(lan_fg, seed=310 + idx)
        bg = make_background(bg_kind, smoke_fg.shape[:2], fg_rgba=smoke_fg, seed_key=f"smoke_lantern_{style}")
        cases.append(
            _save_case(
                out_root,
                f"smoke_lantern_{style}",
                style=style,
                subject="object",
                fg_rgba=smoke_fg,
                bg_rgb=bg,
                tags=["smoke", "transparent", "soft_edge", f"bg_{bg_kind}"],
                source={"kind": "procedural_augmentation", "base": cut_rel, "effect": "volumetric_smoke_plume"},
                licence=gen_lic,
            )
        )

    # ------------------------------------------------------------------
    # 5. Thin parts (3 cases) & Multi-border frame-edge crops (3 cases)
    # ------------------------------------------------------------------
    willow_src = _load_clean_fg(val_root, "corpus/cases/image-willow/image.png")
    willow_canvas = _place_on_canvas(willow_src, (512, 384), height_frac=0.80, anchor="center")
    cases.append(
        _save_case(
            out_root,
            "thin_willow_line_art",
            style="line_art",
            subject="object",
            fg_rgba=willow_canvas,
            bg_rgb=make_background("gradient", willow_canvas.shape[:2], fg_rgba=willow_canvas, seed_key="thin_willow"),
            tags=["thin_parts", "soft_edge", "bg_gradient"],
            source={"kind": "composited", "base": "corpus/cases/image-willow/image.png"},
            licence=gen_lic,
        )
    )

    fern_fg = _load_clean_fg(val_root, "objects/cases/photoreal_fern/cutout.png", "objects/cases/photoreal_fern/image.png", fix_trunc=True)
    cases.append(
        _save_case(
            out_root,
            "thin_fern_photoreal",
            style="photoreal",
            subject="object",
            fg_rgba=fern_fg,
            bg_rgb=make_background(
                "scene",
                fern_fg.shape[:2],
                fg_rgba=fern_fg,
                seed_key="thin_fern_photoreal",
                scene_path=val_root / "scenes/cases/photoreal_street/image.png",
            ),
            tags=["thin_parts", "soft_edge", "bg_scene"],
            source={"kind": "composited", "base": "objects/cases/photoreal_fern/cutout.png"},
            licence=gen_lic,
        )
    )

    cour_fg = _load_clean_fg(val_root, "chars/cases/flat_vector_courier/cutout.png", "chars/cases/flat_vector_courier/clean.png")
    cour_rods = _add_thin_rods(cour_fg)
    cases.append(
        _save_case(
            out_root,
            "thin_staff_flat_vector",
            style="flat_vector",
            subject="character",
            fg_rgba=cour_rods,
            bg_rgb=make_background("gradient", cour_rods.shape[:2], fg_rgba=cour_rods, seed_key="thin_staff_flat_vector"),
            tags=["thin_parts", "soft_edge", "bg_gradient"],
            source={"kind": "procedural_augmentation", "base": "chars/cases/flat_vector_courier/cutout.png"},
            licence=gen_lic,
        )
    )

    edge_specs = [
        ("edge3_crop_photoreal", "photoreal", "chars/cases/photoreal_ranger/cutout.png", "chars/cases/photoreal_ranger/clean.png", 3, "gradient"),
        ("edge3_crop_cel_anime", "cel_anime", "chars/cases/cel_anime_knight/cutout.png", "chars/cases/cel_anime_knight/clean.png", 3, "busy"),
        ("edge2_corner_toon_3d", "toon_3d", "chars/cases/toon_3d_captain/cutout.png", "chars/cases/toon_3d_captain/clean.png", 2, "noise"),
    ]
    for cid, style, cut_rel, orig_rel, nborders, bg_kind in edge_specs:
        fg0 = _load_clean_fg(val_root, cut_rel, orig_rel)
        fg_crop = _crop_multi_border(fg0, borders=nborders)
        bg = make_background(
            bg_kind,
            fg_crop.shape[:2],
            fg_rgba=fg_crop,
            seed_key=cid,
            texture_path=(val_root / "textures/cases/photoreal_stone/image.png") if bg_kind == "busy" else None,
        )
        cases.append(
            _save_case(
                out_root,
                cid,
                style=style,
                subject="character",
                fg_rgba=fg_crop,
                bg_rgb=bg,
                tags=["frame_edge", "frame_edge_multi", f"borders_{nborders}", f"bg_{bg_kind}"],
                source={"kind": "cropped_composite", "base": cut_rel, "borders": nborders},
                licence=gen_lic,
            )
        )

    # ------------------------------------------------------------------
    # 6. White-on-white (9 cases across 7 styles -> 18 items)
    # ------------------------------------------------------------------
    wow_specs = [tuple(r) for r in roles.get("white_on_white", [])]
    for cid, style, subj, cut_rel, orig_rel, char_id in wow_specs:
        fg0 = _load_clean_fg(val_root, cut_rel, orig_rel, fix_trunc=cut_rel.startswith("objects/"))
        if max(fg0.shape[:2]) > 1200:
            scale = 1024.0 / max(fg0.shape[:2])
            fg0 = _place_on_canvas(fg0, (int(round(fg0.shape[0] * scale)), int(round(fg0.shape[1] * scale))), height_frac=0.94, anchor="center")
        bg = make_background("white_on_white", fg0.shape[:2], fg_rgba=fg0, seed_key=cid)
        extra_t = ["enclosed_bg_pocket"] if (char_id and "corpus" in char_id) or "lantern" in cut_rel else []
        cases.append(
            _save_case(
                out_root,
                cid,
                style=style,
                subject=subj,
                fg_rgba=fg0,
                bg_rgb=bg,
                tags=["white_on_white", "low_contrast", "bg_white_on_white", *extra_t],
                source={"kind": "composited", "base": cut_rel, "bg_rgb": [248, 248, 251]},
                licence=_chars_lic(val_root, char_id, gen_lic) if char_id else gen_lic,
            )
        )

    # ------------------------------------------------------------------
    # 7. Dark-on-dark (9 cases across 6 styles -> 20 items incl. smoke_lantern_photoreal)
    # ------------------------------------------------------------------
    dod_specs = [
        ("dod_artisan_photoreal", "photoreal", "chars/cases/photoreal_artisan/cutout.png", "chars/cases/photoreal_artisan/clean.png", "photoreal_artisan"),
        ("dod_ranger_photoreal", "photoreal", "chars/cases/photoreal_ranger/cutout.png", "chars/cases/photoreal_ranger/clean.png", "photoreal_ranger"),
        ("dod_officer_semi_real", "semi_real", "chars/cases/semi_real_officer/cutout.png", "chars/cases/semi_real_officer/clean.png", "semi_real_officer"),
        ("dod_traveller_painterly", "painterly", "chars/cases/painterly_traveller/cutout.png", "chars/cases/painterly_traveller/clean.png", "painterly_traveller"),
        ("dod_scholar_painterly", "painterly", "chars/cases/painterly_scholar/cutout.png", "chars/cases/painterly_scholar/clean.png", "painterly_scholar"),
        ("dod_apprentice_cel_anime", "cel_anime", "chars/cases/cel_anime_apprentice/cutout.png", "chars/cases/cel_anime_apprentice/clean.png", "cel_anime_apprentice"),
        ("dod_courier_flat_vector", "flat_vector", "chars/cases/flat_vector_courier/cutout.png", "chars/cases/flat_vector_courier/clean.png", "flat_vector_courier"),
        ("dod_kid_flat_vector", "flat_vector", "chars/cases/flat_vector_kid/cutout.png", "chars/cases/flat_vector_kid/clean.png", "flat_vector_kid"),
        ("dod_captain_toon_3d", "toon_3d", "chars/cases/toon_3d_captain/cutout.png", "chars/cases/toon_3d_captain/clean.png", "toon_3d_captain"),
    ]
    for cid, style, cut_rel, orig_rel, char_id in dod_specs:
        fg0 = _load_clean_fg(val_root, cut_rel, orig_rel)
        bg = make_background("dark_on_dark", fg0.shape[:2], fg_rgba=fg0, seed_key=cid)
        cases.append(
            _save_case(
                out_root,
                cid,
                style=style,
                subject="character",
                fg_rgba=fg0,
                bg_rgb=bg,
                tags=["dark_on_dark", "low_contrast", "bg_dark_on_dark"],
                source={"kind": "composited", "base": cut_rel, "bg_rgb": [16, 18, 24]},
                licence=_chars_lic(val_root, char_id, gen_lic),
            )
        )

    # ------------------------------------------------------------------
    # 8. Monochrome achromatic renders across non-line-art styles (3 cases) & <=192px binary badges (2 cases)
    # ------------------------------------------------------------------
    achrom_specs = [
        ("achrom_noir_photoreal", "photoreal", "chars/cases/photoreal_artisan/cutout.png", "chars/cases/photoreal_artisan/clean.png", "gradient"),
        ("achrom_wash_painterly", "painterly", "chars/cases/painterly_scholar/cutout.png", "chars/cases/painterly_scholar/clean.png", "noise"),
        ("achrom_manga_cel_anime", "cel_anime", "chars/cases/cel_anime_knight/cutout.png", "chars/cases/cel_anime_knight/clean.png", "flat"),
    ]
    for cid, style, cut_rel, orig_rel, bg_kind in achrom_specs:
        fg_bw = _to_achromatic(_load_clean_fg(val_root, cut_rel, orig_rel))
        bg_bw = _to_achromatic(
            np.dstack(
                (
                    make_background(bg_kind, fg_bw.shape[:2], fg_rgba=fg_bw, seed_key=cid),
                    np.full(fg_bw.shape[:2], 255, dtype=np.uint8),
                )
            )
        )[..., :3]
        cases.append(
            _save_case(
                out_root,
                cid,
                style=style,
                subject="character",
                fg_rgba=fg_bw,
                bg_rgb=bg_bw,
                tags=["grayscale", "monochrome", f"bg_{bg_kind}"],
                source={"kind": "achromatic_render", "base": cut_rel},
                licence=gen_lic,
            )
        )

    badge_specs = [
        ("badge_binary_cel_anime", "cel_anime", "objects/cases/cel_anime_lantern/cutout.png", "objects/cases/cel_anime_lantern/image.png", "flat"),
        ("badge_binary_toon_3d", "toon_3d", "objects/cases/toon_3d_lantern/cutout.png", "objects/cases/toon_3d_lantern/image.png", "gradient"),
    ]
    for cid, style, cut_rel, orig_rel, bg_kind in badge_specs:
        fg_b = _to_small_binary_badge(_load_clean_fg(val_root, cut_rel, orig_rel, fix_trunc=True), size=192)
        bg = make_background(bg_kind, fg_b.shape[:2], fg_rgba=fg_b, seed_key=cid)
        cases.append(
            _save_case(
                out_root,
                cid,
                style=style,
                subject="object",
                fg_rgba=fg_b,
                bg_rgb=bg,
                tags=["pixel_binary", "near_palette", "enclosed_bg_pocket", f"bg_{bg_kind}"],
                source={"kind": "binary_palette_badge", "base": cut_rel},
                licence=gen_lic,
            )
        )

    doc = {
        "schema": "artpipe.block_cases/1",
        "set": "cutout_edge",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "builder": "eval/artpipe/blocks/cutout/build_cases.py",
        "cases": cases,
    }
    manifest = out_root / "manifest.json"
    manifest.write_text(json.dumps(doc, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    p = build()
    print(f"wrote {p}")

"""Detect flat-colour and pixel-art pictures, gently align whole regions/grids, and check style fidelity.

Stdlib-only at import time so `./art check` and CLI discovery load zero heavy libraries.

Design principle (Round 3):
- Never run per-pixel nearest-palette snapping or bilateral/median posterization over generated areas:
  per-pixel snapping creates colour-banding blotches in flat skies, dithered speckles on flat objects,
  and jagged halos around silhouettes.
- Instead:
  1. `analyze_style(source_rgb)` measures palette compactness, flat-fill share, orthogonal step edges,
     and exact pixel-grid step/phase.
  2. `downsample_pixel_grid(img_rgb, style_info, edit_mask, origin_offset)` cleanly averages exact `s x s`
     cells ONLY when the source has a verified exact pixel grid (`exact_grid == True`), without snapping
     colours to a discrete palette.
  3. `match_flat_region_tone(source_rgb, fresh_rgb, pad, overlap, style_info)` shifts whole uniform flat
     regions that cross an extend join by ONE uniform RGB offset matching their immediate source neighbour
     (no per-pixel quantization or blotches).
  4. `check_flat_pixel_match(...)` checks sharpness, contour steepness, colour count, off-palette share,
     flat-region noise, and pixel-grid uniformity between old and new areas. If a take fails the check,
     regenerate on another seed rather than trying to repair it with filters.
"""

from __future__ import annotations

import math


def _extract_palette(rgb, *, max_colours: int = 48, min_share: float = 0.0012, merge_de: float = 5.5):
    """Extract representative exact RGB centroids of the source's dominant flat/pixel colours."""
    import numpy as np
    from checks import colour

    flat = rgb.reshape(-1, 3)
    n_px = len(flat)
    if n_px == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    q = (flat >> 3).astype(np.int32)
    codes = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    uniq, inv, cnt = np.unique(codes, return_inverse=True, return_counts=True)
    order = np.argsort(cnt)[::-1]
    min_cnt = max(8, int(min_share * n_px))
    cand_rgb = []
    for idx in order[: max_colours * 3]:
        if cnt[idx] < min_cnt and len(cand_rgb) >= 6:
            break
        pts = flat[inv == idx]
        med = np.median(pts, axis=0)
        cand_rgb.append(np.clip(np.rint(med), 0, 255).astype(np.uint8))
    if not cand_rgb:
        return np.median(flat, axis=0, keepdims=True).astype(np.uint8)

    cand_arr = np.asarray(cand_rgb, dtype=np.uint8)
    cand_lab = colour.srgb_to_lab(cand_arr[None], scale="byte")[0].astype(np.float32)
    kept_idx: list[int] = []
    for i in range(len(cand_arr)):
        if len(kept_idx) >= max_colours:
            break
        if kept_idx:
            d = np.linalg.norm(cand_lab[kept_idx] - cand_lab[i], axis=-1)
            if float(d.min()) < merge_de:
                continue
        kept_idx.append(i)
    return cand_arr[kept_idx]


def _detect_exact_grid(rgb):
    """Detect an exact or near-exact integer pixel-art grid `(size, (ox, oy), uniformity, bound_ratio)`."""
    import numpy as np

    h, w = rgb.shape[:2]
    if h < 2 or w < 2:
        return (0, (0, 0), 0.0, 0.0)
    g = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    ex = np.abs(np.diff(g, axis=1)).mean(axis=0)
    ey = np.abs(np.diff(g, axis=0)).mean(axis=1)
    best = (0, (0, 0), 0.0, 0.0)
    # Include the exact steps missing from the old list. Multiples such as 14, 18 and 32
    # are deliberately not added: on flat sprites they can look uniform without being the
    # original pixel cells. Candidates are ordered so a later exact step can replace a
    # harmonic divisor only when its boundary evidence remains comparable.
    for s in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16):
        if h < s * 12 or w < s * 12:
            continue
        x_means = [float(ex[k::s].mean()) for k in range(s)]
        y_means = [float(ey[k::s].mean()) for k in range(s)]
        bx_i = int(np.argmax(x_means))
        by_i = int(np.argmax(y_means))
        x_off = float(np.mean([x_means[k] for k in range(s) if k != bx_i]))
        y_off = float(np.mean([y_means[k] for k in range(s) if k != by_i]))
        if x_means[bx_i] < max(0.35, 1.8 * x_off) or y_means[by_i] < max(0.35, 1.8 * y_off):
            continue
        ox = (bx_i + 1) % s
        oy = (by_i + 1) % s
        th, tw = (h - oy) // s, (w - ox) // s
        if th < 8 or tw < 8:
            continue
        c = g[oy : oy + th * s, ox : ox + tw * s].reshape(th, s, tw, s)
        cell_rng = c.max(axis=(1, 3)) - c.min(axis=(1, 3))
        unif = float((cell_rng <= 7.0).mean())
        inner = float(np.abs(np.diff(c, axis=3)).mean() + np.abs(np.diff(c, axis=1)).mean())
        bx = float(np.abs(c[:, :, 1:, 0] - c[:, :, :-1, -1]).mean())
        by = float(np.abs(c[1:, 0, :, :] - c[:-1, -1, :, :]).mean())
        ratio = (bx + by) / max(0.05, inner)
        if unif >= 0.72 and ratio >= 1.45:
            if best[0] == 0 or (unif >= best[2] - 0.02 and ratio >= max(2.2, best[3] * 0.85)):
                best = (s, (ox, oy), unif, ratio)
    return best


def _estimate_soft_pixel_step(rgb) -> tuple[int, tuple[int, int]]:
    """Estimate effective pixel block size `s` (2..6) for AI-generated pixel art with mild VAE softening."""
    import numpy as np

    h, w = rgb.shape[:2]
    g = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    dx = np.abs(np.diff(g, axis=1)) > 14.0
    dy = np.abs(np.diff(g, axis=0)) > 14.0
    runs: list[int] = []
    for row in dx[:: max(1, h // 96)]:
        idx = np.nonzero(row)[0]
        if len(idx) >= 2:
            diffs = np.diff(idx)
            good = diffs[(diffs >= 2) & (diffs <= 12)]
            if len(good):
                runs.extend(good.tolist())
    for col in dy[:, :: max(1, w // 96)].T:
        idx = np.nonzero(col)[0]
        if len(idx) >= 2:
            diffs = np.diff(idx)
            good = diffs[(diffs >= 2) & (diffs <= 12)]
            if len(good):
                runs.extend(good.tolist())
    if len(runs) >= 20:
        arr = np.asarray(runs, dtype=np.int32)
        short = arr[(arr >= 2) & (arr <= 6)]
        if len(short) >= 12:
            vals, cnts = np.unique(short, return_counts=True)
            s = int(vals[int(np.argmax(cnts))])
        else:
            s = int(np.clip(round(float(np.percentile(arr, 30))), 2, 6))
    else:
        s = 4 if max(h, w) >= 512 else 2

    ex = np.abs(np.diff(g, axis=1)).mean(axis=0)
    ey = np.abs(np.diff(g, axis=0)).mean(axis=1)
    ox = int((int(np.argmax([ex[k::s].mean() for k in range(s)])) + 1) % s)
    oy = int((int(np.argmax([ey[k::s].mean() for k in range(s)])) + 1) % s)
    return s, (ox, oy)


def analyze_style(source_rgb) -> dict:
    """Classify `source_rgb` (uint8 HxWx3 or PIL Image) as `'pixel_art'`, `'flat_art'`, or `'continuous'`."""
    import numpy as np
    from PIL import Image

    alpha = None
    if isinstance(source_rgb, Image.Image):
        if source_rgb.mode in ("RGBA", "LA", "PA") or "transparency" in source_rgb.info:
            rgba = np.asarray(source_rgb.convert("RGBA"), dtype=np.uint8)
            rgb = rgba[..., :3].copy()
            alpha = rgba[..., 3]
            rgb[alpha == 0] = 0
        else:
            rgb = np.asarray(source_rgb.convert("RGB"), dtype=np.uint8).copy()
    else:
        source = np.asarray(source_rgb, dtype=np.uint8)
        rgb = source[..., :3].copy()
        if source.ndim == 3 and source.shape[-1] == 4:
            alpha = source[..., 3]
            rgb[alpha == 0] = 0

    work_rgb = rgb
    work_vis = None
    if alpha is not None and not bool((alpha > 0).all()):
        vis = alpha > 0
        if vis.any():
            ys, xs = np.nonzero(vis)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            work_rgb = rgb[y0:y1, x0:x1]
            work_vis = vis[y0:y1, x0:x1]
        else:
            work_vis = np.zeros(rgb.shape[:2], dtype=bool)

    h, w = work_rgb.shape[:2]
    g = (0.299 * work_rgb[..., 0] + 0.587 * work_rgb[..., 1] + 0.114 * work_rgb[..., 2]).astype(np.float32)

    vis_pixels = work_rgb[work_vis] if work_vis is not None else work_rgb.reshape(-1, 3)
    if len(vis_pixels):
        q4 = vis_pixels >> 4
        c4 = (q4[:, 0].astype(np.int32) << 8) | (q4[:, 1].astype(np.int32) << 4) | q4[:, 2]
        _, cnt4 = np.unique(c4, return_counts=True)
        cnt4 = np.sort(cnt4)[::-1]
        n92 = int(np.searchsorted(np.cumsum(cnt4) / max(1, cnt4.sum()), 0.92) + 1)
        exact_codes = (
            (vis_pixels[:, 0].astype(np.int32) << 16)
            | (vis_pixels[:, 1].astype(np.int32) << 8)
            | vis_pixels[:, 2].astype(np.int32)
        )
        unique_rgb = int(np.unique(exact_codes).size)
    else:
        n92 = 0
        unique_rgb = 0

    dx_rgb = np.abs(work_rgb[:, 1:].astype(np.int16) - work_rgb[:, :-1].astype(np.int16)).max(axis=-1)
    dy_rgb = np.abs(work_rgb[1:, :].astype(np.int16) - work_rgb[:-1, :].astype(np.int16)).max(axis=-1)
    if h > 1 and w > 1:
        flat_share = float(((dx_rgb[:-1, :] <= 4) & (dy_rgb[:, :-1] <= 4)).mean())
    elif dx_rgb.size:
        flat_share = float((dx_rgb <= 4).mean())
    elif dy_rgb.size:
        flat_share = float((dy_rgb <= 4).mean())
    else:
        flat_share = 1.0

    if dx_rgb.size:
        bimod = float(((dx_rgb <= 4) | (dx_rgb >= 18)).mean())
    elif dy_rgb.size:
        bimod = float(((dy_rgb <= 4) | (dy_rgb >= 18)).mean())
    else:
        bimod = 1.0

    # Share of non-identical adjacent visible pairs that change smoothly (1..12 per channel).
    smooth_pairs = []
    if work_vis is not None:
        if dx_rgb.size:
            mask_x = work_vis[:, 1:] & work_vis[:, :-1]
            if mask_x.any():
                smooth_pairs.append(dx_rgb[mask_x])
        if dy_rgb.size:
            mask_y = work_vis[1:, :] & work_vis[:-1, :]
            if mask_y.any():
                smooth_pairs.append(dy_rgb[mask_y])
    else:
        if dx_rgb.size:
            smooth_pairs.append(dx_rgb.ravel())
        if dy_rgb.size:
            smooth_pairs.append(dy_rgb.ravel())
    if smooth_pairs:
        all_diffs = np.concatenate(smooth_pairs)
        nonzero_diffs = all_diffs[all_diffs > 0]
        smooth_step_share = float(((nonzero_diffs >= 1) & (nonzero_diffs <= 12)).mean()) if nonzero_diffs.size else 0.0
    else:
        smooth_step_share = 0.0

    if h > 1 and w > 1:
        gx = np.abs(np.diff(g, axis=1))[:-1, :]
        gy = np.abs(np.diff(g, axis=0))[:, :-1]
        strong = np.hypot(gx, gy) > 15.0
        if int(strong.sum()) > 100:
            ang = np.arctan2(gy[strong], gx[strong])
            ortho = float(((ang < 0.15) | (ang > (math.pi / 2.0 - 0.15))).mean())
        elif int(strong.sum()) > 0:
            ang = np.arctan2(gy[strong], gx[strong])
            ortho = float(((ang < 0.15) | (ang > (math.pi / 2.0 - 0.15))).mean())
        else:
            ortho = 0.0
    else:
        ortho = 0.0

    if w >= 3:
        span3 = np.abs(g[:, 2:] - g[:, :-2])
        step1 = np.maximum(np.abs(g[:, 1:-1] - g[:, :-2]), np.abs(g[:, 2:] - g[:, 1:-1]))
        m3 = span3 > 25.0
        steep = float(np.median(step1[m3] / span3[m3])) if int(m3.sum()) > 50 else 0.0
    else:
        steep = 0.0

    exact_s, exact_off, exact_u, exact_ratio = _detect_exact_grid(work_rgb)

    kind = "continuous"
    grid_size = 0
    grid_offset = (0, 0)
    if exact_s >= 2 and n92 <= 70:
        kind = "pixel_art"
        grid_size = exact_s
        grid_offset = exact_off
    elif n92 <= 70 and max(h, w) <= 1024 and ortho >= 0.40 and bimod >= 0.78 and steep >= 0.75:
        if not (flat_share >= 0.90 and n92 <= 20):
            kind = "pixel_art"
            grid_size, grid_offset = _estimate_soft_pixel_step(work_rgb)
    elif 0 < unique_rgb <= 64 and n92 <= 48 and max(h, w) <= 64 and bimod >= 0.85 and smooth_step_share < 0.15:
        kind = "pixel_art"
        grid_size = 1
        grid_offset = (0, 0)
    if kind == "continuous" and n92 <= 55 and flat_share >= 0.62 and bimod >= 0.88:
        kind = "flat_art"

    pal = _extract_palette(work_rgb, max_colours=48 if kind != "continuous" else 32)
    return {
        "kind": kind,
        "grid_size": int(grid_size),
        "grid_offset": [int(grid_offset[0]), int(grid_offset[1])],
        "exact_grid": bool(exact_s >= 2),
        "grid_uniformity": round(float(exact_u), 3),
        "grid_bound_ratio": round(float(exact_ratio), 2),
        "n_colours_92": int(n92),
        "unique_rgb": int(unique_rgb),
        "visible_size": [int(w), int(h)],
        "visible_pixels": int(len(vis_pixels)),
        "smooth_step_share": round(smooth_step_share, 3),
        "flat_share": round(flat_share, 3),
        "bimodal_step_share": round(bimod, 3),
        "ortho_edge_share": round(ortho, 3),
        "edge_steepness": round(steep, 3),
        "palette_count": int(len(pal)),
        "palette_rgb": pal.tolist(),
    }


def measure_pixel_exact(source_rgb) -> tuple[bool, str, dict]:
    """Decide whether an input image qualifies for automatic pixel_exact mode.

    Requires a small exact palette on visible pixels, no smooth shading/enlarged
    soft picture, and either a crisp integer pixel grid or a small native 1x sprite.
    """
    style = analyze_style(source_rgb)
    vis_px = style["visible_pixels"]
    vw, vh = style["visible_size"]
    unique_rgb = style["unique_rgb"]
    n92 = style["n_colours_92"]
    smooth = style["smooth_step_share"]
    bimod = style["bimodal_step_share"]
    ortho = style["ortho_edge_share"]

    if vis_px == 0:
        return False, "no visible pixels to measure", style
    if unique_rgb > 64 or n92 > 48:
        return False, f"palette too large on visible pixels ({unique_rgb} unique RGB, n92={n92})", style
    if smooth >= 0.15:
        return False, f"smooth shading detected on visible pixels (smooth_step_share={smooth:.3f})", style
    if style["exact_grid"]:
        if style["grid_uniformity"] >= 0.90 and style["grid_bound_ratio"] >= 3.0 and ortho >= 0.85:
            return (
                True,
                f"measured {style['grid_size']}x pixel grid and small palette ({unique_rgb} unique RGB) on visible pixels",
                style,
            )
        return (
            False,
            f"weak or non-orthogonal grid ({style['grid_size']}x, uniformity={style['grid_uniformity']}, "
            f"ratio={style['grid_bound_ratio']}, ortho={ortho})",
            style,
        )
    if max(vw, vh) <= 64 and bimod >= 0.85:
        return (
            True,
            f"measured native 1x pixel sprite ({vw}x{vh}, {unique_rgb} unique RGB) on visible pixels",
            style,
        )
    if max(vw, vh) <= 96 and bimod >= 0.90 and ortho >= 0.85:
        return (
            True,
            f"measured native 1x pixel sprite ({vw}x{vh}, {unique_rgb} unique RGB, ortho={ortho}) on visible pixels",
            style,
        )
    return False, f"no pixel grid measured on visible {vw}x{vh} image", style


def downsample_pixel_grid(
    target_rgb,
    edit_mask,
    style_info: dict,
    *,
    origin_offset: tuple[int, int] = (0, 0),
):
    """Cleanly resample exact `s x s` pixel cells ONLY when `exact_grid == True`, WITHOUT palette snapping."""
    import numpy as np

    out = np.asarray(target_rgb, dtype=np.uint8)[..., :3].copy()
    mask = np.asarray(edit_mask, dtype=bool)
    if not style_info.get("exact_grid") or not mask.any():
        return out, {"applied": False}
    s = max(2, int(style_info.get("grid_size") or 0))
    if s < 2:
        return out, {"applied": False}
    ox0, oy0 = style_info.get("grid_offset", [0, 0])
    ox = (int(ox0) + int(origin_offset[0])) % s
    oy = (int(oy0) + int(origin_offset[1])) % s
    h, w = out.shape[:2]
    cells = 0
    for ys in range(oy - s if oy > 0 else 0, h, s):
        y0, y1 = max(0, ys), min(h, ys + s)
        if y1 <= y0 or not mask[y0:y1].any():
            continue
        for xs in range(ox - s if ox > 0 else 0, w, s):
            x0, x1 = max(0, xs), min(w, xs + s)
            if x1 <= x0:
                continue
            sub_m = mask[y0:y1, x0:x1]
            if not sub_m.any():
                continue
            block = out[y0:y1, x0:x1]
            pts = block[sub_m] if sub_m.sum() >= max(1, (y1 - y0) * (x1 - x0) // 2) else block.reshape(-1, 3)
            col = np.clip(np.rint(np.median(pts, axis=0)), 0, 255).astype(np.uint8)
            out[y0:y1, x0:x1][sub_m] = col
            cells += 1
    return out, {"applied": cells > 0, "grid_size": s, "grid_offset": [ox, oy], "cells": cells}


def match_flat_region_tone(
    source_rgb,
    fresh_rgb,
    pad: tuple[int, int, int, int] | list[int],
    overlap: int,
    style_info: dict,
):
    """On `flat_art`, shift whole uniform flat regions touching the join as ONE solid colour matching their neighbour.

    Never snaps pixel-by-pixel (which creates posterized blotches in slightly shaded areas). Only fills a connected
    low-gradient region in the padded extension when that entire region is internally uniform AND sits directly
    adjacent to a matching-colour source region across the join.
    """
    import cv2
    import numpy as np
    from scipy import ndimage as ndi
    from checks import colour

    out = np.asarray(fresh_rgb, dtype=np.uint8)[..., :3].copy()
    if style_info.get("kind") != "flat_art":
        return out, {"applied": False}
    src = np.asarray(source_rgb, dtype=np.uint8)[..., :3]
    left, top, right, bottom = (int(v) for v in pad)
    sh, sw = src.shape[:2]
    H, W = out.shape[:2]
    if (W, H) != (sw + left + right, sh + top + bottom):
        return out, {"applied": False}

    # Find connected flat regions in `out` (low local gradient)
    g = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    flat_m = mag < 14.0

    src_m = np.zeros((H, W), dtype=bool)
    src_m[top : top + sh, left : left + sw] = True
    pad_m = ~src_m
    src_canvas = np.zeros((H, W, 3), dtype=np.uint8)
    src_canvas[top : top + sh, left : left + sw] = src

    lbl, n = ndi.label(flat_m)
    lab_out = colour.srgb_to_lab(out, scale="byte").astype(np.float32)
    lab_src = colour.srgb_to_lab(src_canvas, scale="byte").astype(np.float32)

    regions_filled = 0
    for cid in range(1, n + 1):
        comp = lbl == cid
        pad_part = comp & pad_m
        src_part = comp & src_m
        # Region must span BOTH sides of the join with meaningful area
        if int(pad_part.sum()) < 512 or int(src_part.sum()) < 256:
            continue
        # Both sides must be genuinely flat (tight internal spread) and reasonably close in hue/tone
        src_med_lab = np.median(lab_src[src_part], axis=0)
        pad_med_lab = np.median(lab_out[pad_part], axis=0)
        src_spread = float(np.percentile(np.linalg.norm(lab_src[src_part] - src_med_lab, axis=-1), 85))
        pad_spread = float(np.percentile(np.linalg.norm(lab_out[pad_part] - pad_med_lab, axis=-1), 85))
        dist = float(np.linalg.norm(pad_med_lab - src_med_lab))
        if src_spread <= 4.0 and pad_spread <= 7.0 and 1.2 <= dist <= 18.0:
            # Fill the ENTIRE flat padded region cleanly in the exact source neighbour colour!
            neighbour_rgb = np.clip(np.rint(np.median(src_canvas[src_part], axis=0)), 0, 255).astype(np.uint8)
            out[pad_part] = neighbour_rgb
            regions_filled += 1

    return out, {"applied": regions_filled > 0, "regions_matched": regions_filled}


def check_flat_pixel_match(
    source_rgb,
    result_rgb,
    old_mask,
    new_mask,
    style_info: dict | None = None,
    *,
    mode: str = "extend",
) -> dict:
    """Compare sharpness, colour count, off-palette share, and pixel-grid uniformity between old and new areas."""
    import cv2
    import numpy as np
    from checks import colour

    if style_info is None:
        style_info = analyze_style(source_rgb)
    kind = style_info.get("kind", "continuous")
    res = np.asarray(result_rgb, dtype=np.uint8)[..., :3]
    old_m = np.asarray(old_mask, dtype=bool)
    new_m = np.asarray(new_mask, dtype=bool)
    if int(old_m.sum()) < 256 or int(new_m.sum()) < 256:
        return {"style": kind, "warnings": []}

    g = cv2.cvtColor(res, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)

    span3x = np.abs(g[:, 2:] - g[:, :-2])
    step1x = np.maximum(np.abs(g[:, 1:-1] - g[:, :-2]), np.abs(g[:, 2:] - g[:, 1:-1]))
    span3y = np.abs(g[2:, :] - g[:-2, :])
    step1y = np.maximum(np.abs(g[1:-1, :] - g[:-2, :]), np.abs(g[2:, :] - g[1:-1, :]))

    def _steepness(mask_bool):
        mx = mask_bool[:, 1:-1] & (span3x > 20.0)
        my = mask_bool[1:-1, :] & (span3y > 20.0)
        vals = []
        if int(mx.sum()) >= 20:
            vals.append(step1x[mx] / np.maximum(span3x[mx], 1e-3))
        if int(my.sum()) >= 20:
            vals.append(step1y[my] / np.maximum(span3y[my], 1e-3))
        if not vals:
            return None
        return float(np.median(np.concatenate(vals)))

    steep_old = _steepness(old_m)
    steep_new = _steepness(new_m)
    steep_ratio = (steep_new / max(0.05, steep_old)) if (steep_old is not None and steep_new is not None) else 1.0

    strong_old = mag[old_m & (mag > 15.0)]
    strong_new = mag[new_m & (mag > 15.0)]
    if len(strong_old) >= 32 and len(strong_new) >= 32:
        p92_old = float(np.percentile(strong_old, 75))
        p92_new = float(np.percentile(strong_new, 75))
    else:
        p92_old = float(np.percentile(mag[old_m], 95))
        p92_new = float(np.percentile(mag[new_m], 95))
    sharp_ratio = p92_new / max(1.0, p92_old)

    def _n_cols(pix):
        q = (pix >> 3).astype(np.int32)
        c = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
        _, cnt = np.unique(c, return_counts=True)
        return int((cnt >= max(4, 0.002 * len(c))).sum())

    col_old = _n_cols(res[old_m])
    col_new = _n_cols(res[new_m])
    col_ratio = float(col_new) / max(1.0, float(col_old))

    off_pal = 0.0
    pal_rgb = np.asarray(style_info.get("palette_rgb", []), dtype=np.uint8)
    if kind in ("flat_art", "pixel_art") and len(pal_rgb) > 0:
        pal_lab = colour.srgb_to_lab(pal_rgb[None], scale="byte")[0].astype(np.float32)
        new_pix = res[new_m]
        rng = np.random.default_rng(0)
        idx = rng.choice(len(new_pix), min(4000, len(new_pix)), replace=False)
        n_lab = colour.srgb_to_lab(new_pix[idx].reshape(-1, 1, 3), scale="byte")[:, 0, :].astype(np.float32)
        dmin = np.linalg.norm(n_lab[:, None, :] - pal_lab[None, :, :], axis=-1).min(axis=1)
        off_pal = float((dmin > 9.0).mean())

    flat_old = float((mag[old_m] < 8.0).mean())
    flat_new = float((mag[new_m] < 8.0).mean())
    flat_drop = flat_old - flat_new

    grid_drop = 0.0
    if kind == "pixel_art":
        s = max(2, int(style_info.get("grid_size") or 4))
        h, w = res.shape[:2]
        th, tw = h // s, w // s
        if th >= 4 and tw >= 4:
            g_b = g[: th * s, : tw * s].reshape(th, s, tw, s)
            u_cells = (g_b.max(axis=(1, 3)) - g_b.min(axis=(1, 3))) <= 9.0
            o_cells = old_m[: th * s, : tw * s].reshape(th, s, tw, s).all(axis=(1, 3))
            n_cells = new_m[: th * s, : tw * s].reshape(th, s, tw, s).all(axis=(1, 3))
            if int(o_cells.sum()) >= 16 and int(n_cells.sum()) >= 16:
                grid_drop = float(u_cells[o_cells].mean() - u_cells[n_cells].mean())

    warnings: list[str] = []
    if kind in ("flat_art", "pixel_art"):
        if steep_ratio < 0.78 or (p92_old >= 25.0 and sharp_ratio < 0.55):
            warnings.append(
                f"The new area looks softer than the original {kind.replace('_', ' ')} "
                f"(contour steepness {steep_ratio:.2f}x, edge sharpness {sharp_ratio:.2f}x). "
                "Try another seed instead of filtering."
            )
        if mode == "extend" and off_pal > 0.16:
            warnings.append(
                f"The new area drifted away from the source's flat palette ({off_pal:.0%} off-palette pixels, "
                f"colour count {col_new} vs {col_old} in the old area)."
            )
        elif col_ratio > 1.65 and col_new - col_old >= 8:
            warnings.append(
                f"The new area gained extra colour shades/gradients ({col_new} colours vs {col_old} in the old area)."
            )
        if kind == "flat_art" and flat_drop > 0.14:
            warnings.append(
                f"Flat fills turned grainy or shaded in the new area (flat share dropped by {flat_drop:.0%})."
            )
        if kind == "pixel_art" and grid_drop > 0.12:
            warnings.append(
                f"Pixel blocks are uneven or blurred in the new area (grid uniformity dropped by {grid_drop:.0%})."
            )
    else:
        if p92_old >= 40.0 and sharp_ratio < 0.45 and steep_ratio < 0.75:
            warnings.append(
                f"The new area is much softer than the original picture (sharpness {sharp_ratio:.2f}x, "
                f"contour steepness {steep_ratio:.2f}x). Consider two_pass: true for native sharpness."
            )

    return {
        "style": kind,
        "sharpness_ratio": round(sharp_ratio, 3),
        "contour_steepness_ratio": round(steep_ratio, 3),
        "colour_count_old": col_old,
        "colour_count_new": col_new,
        "colour_count_ratio": round(col_ratio, 3),
        "off_palette_share": round(off_pal, 3),
        "flat_share_drop": round(flat_drop, 3),
        "grid_uniformity_drop": round(grid_drop, 3),
        "warnings": warnings,
    }

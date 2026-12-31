"""Seamless canvas extension blending, overlap tone matching, and extend line checks.

Stdlib-only at import time so `./art check` and CLI discovery load zero heavy libraries.

Key operations:
- `default_overlap(size, pad)`: wide inward overlap (10-25% of source axis, bounded to keep >=55% protected core).
- `match_overlap_tone(source, fresh, pad, overlap)`: robust spatially varying colour/tone correction estimated from
  the overlap region (where both source and denoised pixels exist) and propagated smoothly into the new area.
- `seam_cut_blend(source, fresh, pad, overlap)`: minimum-cost seam path through quiet places in the overlap, combined
  with two-band (low-frequency wide smooth blend + high-frequency narrow seam-cut blend) compositing. Every pixel
  outside the overlap stays byte-for-byte identical to the source.
- `measure_extend_seam(after, source, pad, overlap, feather)`: measures both tone step and structure break across
  the old edge and overlap zone against same-row/same-column parallel reference lines elsewhere in the image.
"""

from __future__ import annotations

import math

OVERLAP_FRACTION = 0.20     # 20% of source axis into the old picture (inside the 10-25% range)
OVERLAP_MIN = 48
OVERLAP_MAX = 256
DEFAULT_HIGH_FEATHER = 6

# Thresholds for the two-part extend line check (tone step + structure discontinuity).
# Validated against human eye on good and bad extensions + clean interior controls.
LINE_TONE_LIMIT = 1.65
LINE_STRUCT_LIMIT = 1.45


def default_overlap(size: tuple[int, int], pad: tuple[int, int, int, int] | list[int]) -> int:
    """Choose a wide inward overlap (10-25% of the extended axis) leaving at least ~55% protected core."""
    w, h = int(size[0]), int(size[1])
    left, top, right, bottom = (int(v) for v in pad)
    if not any((left, top, right, bottom)):
        return 0
    caps: list[int] = []
    targets: list[int] = []
    if left or right:
        # Leave at least 55% of width untouched in the protected core.
        n_sides = int(left > 0) + int(right > 0)
        caps.append(max(0, int(0.45 * w) // n_sides))
        targets.append(round(OVERLAP_FRACTION * w))
    if top or bottom:
        n_sides = int(top > 0) + int(bottom > 0)
        caps.append(max(0, int(0.45 * h) // n_sides))
        targets.append(round(OVERLAP_FRACTION * h))
    cap = min(caps) if caps else 0
    if cap < 8:
        return 0
    target = min(targets) if targets else OVERLAP_MIN
    return max(min(OVERLAP_MIN, cap), min(OVERLAP_MAX, target, cap))


def blur_prefill(source_rgba, pad: tuple[int, int, int, int] | list[int]):
    """Build a continued-blur canvas prefill (zero mirror axis, zero coloured guide, zero height steps).

    Extends source edge colours smoothly outward and applies a progressively wider Gaussian blur as distance
    from the source edge grows, giving edit and outpaint models clean colour/tone context without hard edges
    or solid magenta/purple guide bars.
    """
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi

    left, top, right, bottom = (int(v) for v in pad)
    src = np.asarray(source_rgba.convert("RGBA"), dtype=np.uint8)
    sh, sw = src.shape[:2]
    padded = np.pad(src[..., :3], ((top, bottom), (left, right), (0, 0)), mode="edge").astype(np.float32)
    H, W = padded.shape[:2]
    inside = np.zeros((H, W), dtype=bool)
    inside[top : top + sh, left : left + sw] = True
    dist = ndi.distance_transform_edt(~inside).astype(np.float32)
    max_d = max(16.0, float(max(left, top, right, bottom)))
    # Multi-scale progressive blur: gentle right next to old edge, broad farther out into empty margin
    b_mid = ndi.gaussian_filter(padded, sigma=(10.0, 10.0, 0.0), mode="nearest")
    b_far = ndi.gaussian_filter(padded, sigma=(28.0, 28.0, 0.0), mode="nearest")
    t1 = np.clip(dist / max(12.0, 0.20 * max_d), 0.0, 1.0)[..., None]
    t2 = np.clip((dist - 0.15 * max_d) / max(24.0, 0.55 * max_d), 0.0, 1.0)[..., None]
    blended = padded * (1.0 - t1) + b_mid * t1
    blended = blended * (1.0 - t2) + b_far * t2
    out = np.empty((H, W, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    out[..., 3] = 255
    out[top : top + sh, left : left + sw] = src
    return Image.fromarray(out, "RGBA")


def _min_seam_path(cost, *, step_penalty: float = 0.15):
    """Minimum-energy continuous path across `cost` of shape (L, W), moving at most +-1 col per row."""
    import numpy as np

    L, W = cost.shape
    if W <= 1:
        return np.zeros(L, dtype=np.int32)
    dp = cost.astype(np.float64).copy()
    back = np.zeros((L, W), dtype=np.int8)
    for y in range(1, L):
        prev = dp[y - 1]
        left = np.empty(W, dtype=np.float64)
        left[0] = np.inf
        left[1:] = prev[:-1] + step_penalty
        right = np.empty(W, dtype=np.float64)
        right[-1] = np.inf
        right[:-1] = prev[1:] + step_penalty
        # Pick smallest of (left=-1, center=0, right=+1), preferring center on ties
        best = prev.copy()
        choice = np.zeros(W, dtype=np.int8)
        m_left = left < best
        best[m_left] = left[m_left]
        choice[m_left] = -1
        m_right = right < best
        best[m_right] = right[m_right]
        choice[m_right] = 1
        dp[y] += best
        back[y] = choice
    path = np.empty(L, dtype=np.int32)
    path[-1] = int(np.argmin(dp[-1]))
    for y in range(L - 2, -1, -1):
        path[y] = path[y + 1] + int(back[y + 1, path[y + 1]])
    return path


def _smoothstep(t):
    import numpy as np

    u = np.clip(t, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def match_overlap_tone(
    source_rgba,
    fresh_rgba,
    pad: tuple[int, int, int, int] | list[int],
    overlap: int = 0,
    *,
    reach: int | None = None,
    max_shift: float = 24.0,
):
    """Correct low-frequency colour/brightness drift of `fresh_rgba` measured in the overlap strip.

    Inside the overlap (where the model was allowed to denoise over known source pixels), `source - fresh`
    directly measures denoiser + VAE tone drift. Outliers where the model drew a different feature are
    down-weighted via a Gaussian kernel on colour difference, smoothed along the edge, and propagated outward
    into the padded area with a smooth decay over `reach` pixels.

    Returns `(corrected_rgba_pil, info_dict)`.
    """
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi

    left, top, right, bottom = (int(v) for v in pad)
    src = np.asarray(source_rgba.convert("RGBA"), dtype=np.float32)
    new = np.asarray(fresh_rgba.convert("RGBA"), dtype=np.float32).copy()
    sh, sw = src.shape[:2]
    H, W = new.shape[:2]
    if (W, H) != (sw + left + right, sh + top + bottom) or not any((left, top, right, bottom)):
        return fresh_rgba, {"applied": False}

    # Build measurement band inside source adjacent to padded sides.
    # With overlap > 0, measure across the overlap strip (where the model actually denoised!).
    # With overlap == 0, fall back to a narrow 12px band inside source (VAE/edit drift).
    band_w = max(12, int(overlap)) if overlap > 0 else 12
    inside = np.zeros((H, W), dtype=bool)
    inside[top : top + sh, left : left + sw] = True
    src_full = np.zeros((H, W, 4), dtype=np.float32)
    src_full[top : top + sh, left : left + sw] = src

    yy, xx = np.mgrid[0:H, 0:W]
    band = np.zeros((H, W), dtype=bool)
    if left > 0:
        band |= inside & (xx >= left) & (xx < min(left + sw, left + band_w))
    if right > 0:
        band |= inside & (xx >= max(left, left + sw - band_w)) & (xx < left + sw)
    if top > 0:
        band |= inside & (yy >= top) & (yy < min(top + sh, top + band_w))
    if bottom > 0:
        band |= inside & (yy >= max(top, top + sh - band_w)) & (yy < top + sh)
    band &= src_full[..., 3] > 250

    if int(band.sum()) < 64:
        return fresh_rgba, {"applied": False}

    diff = src_full[..., :3] - new[..., :3]
    # Robust weight: trust pixels where fresh matches source closely in structure/colour; down-weight new objects.
    mag = np.linalg.norm(diff, axis=-1)
    w = np.where(band, np.exp(-((mag / 26.0) ** 2)), 0.0).astype(np.float32)
    # Give slightly higher weight near the outer edge of the overlap (where denoiser strength approached 1.0)
    if overlap > 16:
        dist_from_pad = ndi.distance_transform_edt(inside).astype(np.float32)
        outer_boost = np.exp(-dist_from_pad / max(12.0, overlap * 0.55))
        w *= (0.35 + 0.65 * outer_boost)

    # Anisotropic smoothing: along horizontal extends (left/right), keep vertical sigma tight so sky/water/
    # railing/planks/paving each keep their own exact band tone without bleeding across strata!
    horiz_ext = (left > 0 or right > 0) and not (top > 0 or bottom > 0)
    vert_ext = (top > 0 or bottom > 0) and not (left > 0 or right > 0)
    base_sig = float(max(14.0, min(42.0, band_w * 0.42)))
    if horiz_ext:
        sigma_yx = (max(6.0, min(14.0, sh * 0.015)), base_sig)
    elif vert_ext:
        sigma_yx = (base_sig, max(6.0, min(14.0, sw * 0.015)))
    else:
        sigma_yx = (base_sig * 0.6, base_sig * 0.6)
    w_sm = ndi.gaussian_filter(w, sigma=sigma_yx, mode="nearest")
    step = np.zeros((H, W, 3), dtype=np.float32)
    for c in range(3):
        step[..., c] = ndi.gaussian_filter(diff[..., c] * w, sigma=sigma_yx, mode="nearest") / np.maximum(w_sm, 1e-4)

    # Seed propagation from the outer rim of the measured band where weight is reliable
    reliable = band & (w_sm > 0.02)
    if not reliable.any():
        reliable = band
    edge_seed = reliable & (ndi.distance_transform_edt(np.pad(inside, 1, mode="edge"))[1:-1, 1:-1] <= max(2, min(8, band_w // 4)))
    if not edge_seed.any():
        edge_seed = reliable
    far, at = ndi.distance_transform_edt(~edge_seed, return_indices=True)
    max_pad = max(left, top, right, bottom)
    eff_reach = float(reach if reach is not None else max(256, 2 * max_pad))
    # Inside source (including overlap) apply full smooth correction so low-freq blend sees matched tone;
    # in the new pad decay smoothly over `eff_reach` pixels.
    fade = np.where(inside, 1.0, np.clip(1.0 - far / max(1.0, eff_reach), 0.0, 1.0) ** 1.5).astype(np.float32)
    propagated = np.where(inside[..., None] & (w_sm[..., None] > 0.05), step, step[at[0], at[1]])
    shift = np.clip(propagated, -float(max_shift), float(max_shift)) * fade[..., None]
    new[..., :3] = np.clip(np.rint(new[..., :3] + shift), 0, 255)
    pad_mask = ~inside
    med = np.median(shift[pad_mask], axis=0) if pad_mask.any() else np.zeros(3)
    peak = float(np.abs(shift[pad_mask]).max()) if pad_mask.any() else 0.0
    return Image.fromarray(new.astype(np.uint8), "RGBA"), {
        "applied": True,
        "band_px": band_w,
        "reach_px": int(eff_reach),
        "median_shift_rgb": [round(float(v), 2) for v in med],
        "max_shift_rgb": round(peak, 2),
    }


def _side_seam_masks(src_rgb, new_rgb, H, W, pad, overlap, high_feather):
    """Compute `(hf_mask, lf_mask, side_info)` in float32 [0..1] across all active padded sides.

    `hf_mask` transitions across a minimum-cost curved seam path inside each side's overlap strip.
    `lf_mask` transitions smoothly across the full overlap width.
    Both are strictly 0 inside the protected core and strictly 1 inside the padded margins.
    """
    import numpy as np
    from scipy import ndimage as ndi
    from checks import colour

    left, top, right, bottom = pad
    sw = W - left - right
    sh = H - top - bottom
    hf = np.zeros((H, W), dtype=np.float32)
    lf = np.zeros((H, W), dtype=np.float32)

    # Mark padded exterior as 1.0
    if left > 0:
        hf[:, :left] = 1.0
        lf[:, :left] = 1.0
    if right > 0:
        hf[:, left + sw :] = 1.0
        lf[:, left + sw :] = 1.0
    if top > 0:
        hf[:top, :] = 1.0
        lf[:top, :] = 1.0
    if bottom > 0:
        hf[top + sh :, :] = 1.0
        lf[top + sh :, :] = 1.0

    info = {}
    if overlap <= 0:
        return hf, lf, info

    def _grad(lab):
        gy = np.zeros_like(lab)
        gx = np.zeros_like(lab)
        gy[1:-1] = 0.5 * (lab[2:] - lab[:-2])
        gx[:, 1:-1] = 0.5 * (lab[:, 2:] - lab[:, :-2])
        return gx, gy

    def _strip_cost(y0, y1, x0, x1):
        # The central difference only needs one pixel of context at each end of a strip.
        y, x = max(0, y0 - 1), max(0, x0 - 1)
        win = np.s_[y:min(H, y1 + 1), x:min(W, x1 + 1)]
        core = np.s_[y0-y:y1-y, x0-x:x1-x]
        source, fresh = (colour.srgb_to_lab(im[win], scale="byte", dtype=np.float32) for im in (src_rgb, new_rgb))
        s_lab, n_lab = source[core], fresh[core]
        s_gx, s_gy = (g[core] for g in _grad(source))
        n_gx, n_gy = (g[core] for g in _grad(fresh))
        d_col = np.sum((s_lab - n_lab) ** 2, axis=-1)
        d_grad = np.sum((s_gx - n_gx) ** 2 + (s_gy - n_gy) ** 2, axis=-1)
        busy = np.sum(s_gx ** 2 + s_gy ** 2 + n_gx ** 2 + n_gy ** 2, axis=-1)
        # Prefer quiet places AND places where strong lines align on both sides (high d_grad weight)
        raw = d_col + 1.25 * d_grad + 0.06 * busy
        return ndi.gaussian_filter(raw.astype(np.float32), sigma=1.5, mode="nearest")

    margin = min(max(3, high_feather), max(1, overlap // 4))
    half_f = max(1.0, float(high_feather) / 2.0)

    def _apply_vertical(side_name, x_start, is_left):
        # Strip spans columns [x_start, x_start + overlap) over source rows [top, top + sh)
        x0, x1 = x_start, x_start + overlap
        y0, y1 = top, top + sh
        sl = (slice(y0, y1), slice(x0, x1))
        cost_full = _strip_cost(y0, y1, x0, x1)
        # Restrict seam path to [margin, overlap - margin) so feather never leaves the overlap
        inner_lo = margin
        inner_hi = max(inner_lo + 1, overlap - margin)
        path = inner_lo + _min_seam_path(cost_full[:, inner_lo:inner_hi], step_penalty=0.35)
        cols = np.arange(overlap, dtype=np.float32)[None, :]
        if is_left:
            # New pad is on the left (col < path -> 1.0, col > path -> 0.0)
            signed = (path[:, None].astype(np.float32) - cols) / (2.0 * half_f) + 0.5
            lf_strip = _smoothstep((overlap - 1 - cols) / max(1.0, float(overlap - 1)))
        else:
            # New pad is on the right (col > path -> 1.0, col < path -> 0.0)
            signed = (cols - path[:, None].astype(np.float32)) / (2.0 * half_f) + 0.5
            lf_strip = _smoothstep(cols / max(1.0, float(overlap - 1)))
        hf_strip = _smoothstep(signed)
        # Guarantee exact 0 on the protected-core edge pixel of the strip
        if is_left:
            hf_strip[:, -1] = 0.0
            lf_strip[:, -1] = 0.0
        else:
            hf_strip[:, 0] = 0.0
            lf_strip[:, 0] = 0.0
        hf[sl] = np.maximum(hf[sl], hf_strip)
        lf[sl] = np.maximum(lf[sl], np.broadcast_to(lf_strip, hf_strip.shape))
        mean_cost = float(np.sqrt(np.mean(cost_full[np.arange(len(path)), path])))
        wander = float(np.ptp(path))
        info[side_name] = {"mean_cost": round(mean_cost, 2), "wander_px": round(wander, 1)}

    def _apply_horizontal(side_name, y_start, is_top):
        y0, y1 = y_start, y_start + overlap
        x0, x1 = left, left + sw
        sl = (slice(y0, y1), slice(x0, x1))
        cost_full = _strip_cost(y0, y1, x0, x1).T  # (sw, overlap)
        inner_lo = margin
        inner_hi = max(inner_lo + 1, overlap - margin)
        path = inner_lo + _min_seam_path(cost_full[:, inner_lo:inner_hi], step_penalty=0.35)
        rows = np.arange(overlap, dtype=np.float32)[:, None]
        if is_top:
            signed = (path[None, :].astype(np.float32) - rows) / (2.0 * half_f) + 0.5
            lf_strip = _smoothstep((overlap - 1 - rows) / max(1.0, float(overlap - 1)))
        else:
            signed = (rows - path[None, :].astype(np.float32)) / (2.0 * half_f) + 0.5
            lf_strip = _smoothstep(rows / max(1.0, float(overlap - 1)))
        hf_strip = _smoothstep(signed)
        if is_top:
            hf_strip[-1, :] = 0.0
            lf_strip[-1, :] = 0.0
        else:
            hf_strip[0, :] = 0.0
            lf_strip[0, :] = 0.0
        hf[sl] = np.maximum(hf[sl], hf_strip)
        lf[sl] = np.maximum(lf[sl], np.broadcast_to(lf_strip, hf_strip.shape))
        mean_cost = float(np.sqrt(np.mean(cost_full[np.arange(len(path)), path])))
        wander = float(np.ptp(path))
        info[side_name] = {"mean_cost": round(mean_cost, 2), "wander_px": round(wander, 1)}

    if left > 0:
        _apply_vertical("left", left, True)
    if right > 0:
        _apply_vertical("right", left + sw - overlap, False)
    if top > 0:
        _apply_horizontal("top", top, True)
    if bottom > 0:
        _apply_horizontal("bottom", top + sh - overlap, False)

    # Strictly enforce protected core = 0
    core_x0 = left + (overlap if left > 0 else 0)
    core_x1 = left + sw - (overlap if right > 0 else 0)
    core_y0 = top + (overlap if top > 0 else 0)
    core_y1 = top + sh - (overlap if bottom > 0 else 0)
    if core_x1 > core_x0 and core_y1 > core_y0:
        hf[core_y0:core_y1, core_x0:core_x1] = 0.0
        lf[core_y0:core_y1, core_x0:core_x1] = 0.0

    return hf, lf, info


def seam_cut_blend(
    source_rgba,
    fresh_rgba,
    pad: tuple[int, int, int, int] | list[int],
    overlap: int,
    *,
    high_feather: int = DEFAULT_HIGH_FEATHER,
    low_sigma: float | None = None,
    style_kind: str = "continuous",
):
    """Blend `fresh_rgba` onto `source_rgba` through a quiet-place seam cut inside `overlap`.

    Uses two-band blending on continuous styles:
    - Low-frequency tone blends smoothly across the full overlap width (eliminating broad colour cliffs).
    - High-frequency texture switches along the minimum-energy curved seam path with a narrow soft feather
      (eliminating double-exposure ghosting and straight vertical/horizontal cut lines).
    On `pixel_art` and `flat_art`, skips the wide low-frequency Gaussian blur (which creates blurry bands
    and soft gradients in flat skies/fills) and switches sharply along the quiet-place seam path.
    All pixels outside the overlap (the protected core) stay byte-for-byte identical to `source_rgba`.

    Returns `(out_rgba_pil, blend_mask_L_pil, info_dict)`.
    """
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi

    left, top, right, bottom = (int(v) for v in pad)
    src = np.asarray(source_rgba.convert("RGBA"), dtype=np.uint8)
    new = np.asarray(fresh_rgba.convert("RGBA"), dtype=np.uint8)
    sh, sw = src.shape[:2]
    H, W = new.shape[:2]
    if (W, H) != (sw + left + right, sh + top + bottom):
        raise ValueError(f"fresh size {(W, H)} does not match source {(sw, sh)} + pad {pad}")

    # Build edge-padded source for clean low-pass filtering without dark border bleed
    base_rgb = np.pad(src[..., :3], ((top, bottom), (left, right), (0, 0)), mode="edge")
    new_rgb = new[..., :3]

    if overlap <= 0:
        out = new.copy()
        out[..., 3] = 255
        out[top : top + sh, left : left + sw] = src
        mask_u8 = np.full((H, W), 255, dtype=np.uint8)
        mask_u8[top : top + sh, left : left + sw] = 0
        return Image.fromarray(out, "RGBA"), Image.fromarray(mask_u8, "L"), {"mode": "exact_core", "overlap": 0}

    eff_feather = 0 if style_kind == "pixel_art" else (1 if style_kind == "flat_art" else int(high_feather))
    hf, lf, side_info = _side_seam_masks(base_rgb, new_rgb, H, W, (left, top, right, bottom), overlap, max(1, eff_feather))
    out = np.empty((H, W, 4), dtype=np.uint8)
    if style_kind in ("pixel_art", "flat_art"):
        # Hard/crisp seam cut — NO low-frequency Gaussian blur across flat fills or pixel blocks!
        sigma = 0.0
        eff_mask = (hf >= 0.5).astype(np.float32) if style_kind == "pixel_art" else hf
    else:
        sigma = float(low_sigma if low_sigma is not None else max(6.0, min(28.0, overlap / 3.5)))
        eff_mask = np.maximum(hf, lf * 0.25)
    for channel in range(3):
        base = base_rgb[..., channel].astype(np.float32)
        fresh = new_rgb[..., channel].astype(np.float32)
        if sigma:
            low_b = ndi.gaussian_filter(base, sigma, mode="nearest")
            low_n = ndi.gaussian_filter(fresh, sigma, mode="nearest")
            values = (low_b * (1.0 - lf) + low_n * lf) + ((base - low_b) * (1.0 - hf) + (fresh - low_n) * hf)
        else:
            values = base * (1.0 - eff_mask) + fresh * eff_mask
        out[..., channel] = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    out[..., 3] = 255

    # Guarantee byte-identical protected core (RGB and alpha)
    core_x0 = left + (overlap if left > 0 else 0)
    core_x1 = left + sw - (overlap if right > 0 else 0)
    core_y0 = top + (overlap if top > 0 else 0)
    core_y1 = top + sh - (overlap if bottom > 0 else 0)
    if core_x1 > core_x0 and core_y1 > core_y0:
        sx0 = core_x0 - left
        sy0 = core_y0 - top
        out[core_y0:core_y1, core_x0:core_x1] = src[sy0 : sy0 + (core_y1 - core_y0), sx0 : sx0 + (core_x1 - core_x0)]

    # Export mask showing where new pixels took over (strictly 0 in protected core)
    mask_u8 = np.clip(np.rint(eff_mask * 255.0), 0, 255).astype(np.uint8)
    if core_x1 > core_x0 and core_y1 > core_y0:
        mask_u8[core_y0:core_y1, core_x0:core_x1] = 0
    return Image.fromarray(out, "RGBA"), Image.fromarray(mask_u8, "L"), {
        "mode": "seam_cut",
        "style_kind": style_kind,
        "overlap": int(overlap),
        "high_feather": int(eff_feather),
        "low_sigma": round(sigma, 1),
        "sides": side_info,
    }


def _axis_line_seam(lab, at: int, overlap: int, s0: int, s1: int, *, src_lab=None, src_offset: int = 0) -> dict:
    """Measure tone step and structure discontinuity along vertical join columns vs same-row parallel columns.

    `lab` has the seam line running vertically (along axis 0, rows `s0:s1`), with candidate column indices around
    `at` (and `[at, at + overlap]` when `overlap > 0`). When `src_lab` is supplied (same row slice, columns starting
    at `src_offset` in `lab`), any natural vertical edge already present in `source` inside the overlap is subtracted
    so a real railing post, wall corner, or mast inside the overlap is never mistaken for a join seam.
    """
    import numpy as np

    sub = lab[s0:s1, :, :]
    H, W, _ = sub.shape
    if H < 32 or W < 48:
        return {"tone_ratio": 0.0, "structure_ratio": 0.0, "fine_median_ratio": 0.0, "tone_peak_de": 0.0}

    seg_n = max(4, min(12, H // 96))
    bounds = np.linspace(0, H, seg_n + 1, dtype=int)
    w = min(12, max(4, W // 16))

    lo = max(w + 2, at - 2)
    hi = min(W - w - 2, at + max(0, overlap) + 2)
    if hi < lo:
        return {"tone_ratio": 0.0, "structure_ratio": 0.0, "fine_median_ratio": 0.0, "tone_peak_de": 0.0}

    # Reference parallel columns on BOTH sides of the join zone (avoiding the join zone itself)
    ref_lo = max(w + 2, lo - max(96, overlap + 64))
    ref_hi = min(W - w - 2, hi + max(96, overlap + 64))
    step_stride = max(2, (ref_hi - ref_lo) // 48)
    ref_ks = [k for k in range(ref_lo, ref_hi + 1, step_stride) if k < lo - max(10, w) or k > hi + max(10, w)]
    if len(ref_ks) < 6:
        ref_ks = [k for k in range(w + 2, W - w - 2, max(2, W // 48)) if k < lo - max(8, w) or k > hi + max(8, w)]
    if len(ref_ks) < 4:
        return {"tone_ratio": 0.0, "structure_ratio": 0.0, "fine_median_ratio": 0.0, "tone_peak_de": 0.0}

    gy = sub[2:, :, :] - sub[:-2, :, :]
    src_sub = src_lab[s0:s1, :, :] if src_lab is not None else None
    src_W = src_sub.shape[1] if src_sub is not None else 0
    src_gy = (src_sub[2:, :, :] - src_sub[:-2, :, :]) if src_sub is not None else None

    def _col_features(arr, arr_gy, k: int):
        W_a = arr.shape[1]
        d1 = np.linalg.norm(arr[:, k] - arr[:, k - 1], axis=-1)
        mL = arr[:, k - w : k].mean(axis=1)
        mR = arr[:, k : k + w].mean(axis=1)
        step_c = mR - mL
        adj = []
        if k - 2 * w >= 0:
            adj.append(mL - arr[:, k - 2 * w : k - w].mean(axis=1))
        if k + 2 * w <= W_a:
            adj.append(arr[:, k + w : k + 2 * w].mean(axis=1) - mR)
        step_ex = step_c - (sum(adj) / len(adj)) if adj else step_c
        kl, kr = max(0, k - 2), min(W_a - 1, k + 2)
        dg = np.linalg.norm(arr_gy[:, kr] - arr_gy[:, kl], axis=-1)
        tone = np.zeros(seg_n, dtype=np.float32)
        fine = np.zeros(seg_n, dtype=np.float32)
        sbrk = np.zeros(seg_n, dtype=np.float32)
        for s in range(seg_n):
            r0, r1 = bounds[s], bounds[s + 1]
            fine[s] = float(d1[r0:r1].mean())
            tone[s] = float(np.linalg.norm(np.median(step_ex[r0:r1], axis=0)))
            g0, g1 = r0, min(H - 2, r1)
            sbrk[s] = float(dg[g0:g1].mean()) if g1 > g0 else 0.0
        return tone, fine, sbrk

    def _features(ks, *, subtract_source: bool = False):
        n_k = len(ks)
        tone = np.zeros((n_k, seg_n), dtype=np.float32)
        fine = np.zeros((n_k, seg_n), dtype=np.float32)
        sbrk = np.zeros((n_k, seg_n), dtype=np.float32)
        for ki, k in enumerate(ks):
            t, f, sb = _col_features(sub, gy, k)
            if subtract_source and src_sub is not None:
                sk = k - src_offset
                # Only subtract source's own step when the full w-wide window lies cleanly inside source
                if w <= sk <= src_W - w:
                    st, sf, ssb = _col_features(src_sub, src_gy, sk)
                    t = np.maximum(0.0, t - st)
                    f = np.maximum(0.0, f - sf)
                    sb = np.maximum(0.0, sb - ssb)
            tone[ki], fine[ki], sbrk[ki] = t, f, sb
        return tone, fine, sbrk

    cand_set = set(range(max(lo, at - 2), min(hi, at + 2) + 1))
    if overlap > 0:
        cand_set.update(range(max(lo, at + overlap - 2), min(hi, at + overlap + 2) + 1))
        if overlap > 8:
            cand_set.update(range(lo, hi + 1, max(2, overlap // 12)))
    j_ks = sorted(cand_set)

    jt, jf, js = _features(j_ks, subtract_source=True)
    rt, rf, rs = _features(ref_ks, subtract_source=False)

    ref_t = np.maximum(np.percentile(rt, 85, axis=0), 1.4)
    ref_f = np.maximum(np.percentile(rf, 85, axis=0), 1.3)
    ref_s = np.maximum(np.percentile(rs, 85, axis=0), 1.6)

    rt_mat = jt / ref_t[None, :]
    rf_mat = jf / ref_f[None, :]
    rs_mat = js / ref_s[None, :]

    tone_p75 = np.percentile(rt_mat, 75, axis=1)
    fine_p75 = np.percentile(rf_mat, 75, axis=1)
    fine_med = np.median(rf_mat, axis=1)
    struct_p75 = np.percentile(rs_mat, 75, axis=1)

    best_t_idx = int(np.argmax(tone_p75))
    tone_ratio = float(tone_p75[best_t_idx])
    tone_peak_de = float(np.percentile(jt[best_t_idx], 75))
    if tone_peak_de < 1.6:
        tone_ratio = min(tone_ratio, 1.0)

    struct_combined = np.maximum(
        np.where(fine_med >= 0.85, fine_p75, fine_med * 1.35),
        np.where(fine_med >= 0.70, struct_p75, struct_p75 * 0.85),
    )
    structure_ratio = float(struct_combined.max())
    return {
        "tone_ratio": round(tone_ratio, 3),
        "structure_ratio": round(structure_ratio, 3),
        "fine_median_ratio": round(float(fine_med.max()), 3),
        "tone_peak_de": round(tone_peak_de, 2),
    }


def measure_extend_seam(
    after,
    source,
    pad: tuple[int, int, int, int] | list[int],
    *,
    overlap: int = 0,
    feather: int = 0,
) -> dict:
    """Measure tone step and structure discontinuity across every padded side vs parallel lines elsewhere.

    Returns a structured dict with:
    - `tone_seam_ratio`: worst tone-step ratio across padded sides (`> LINE_TONE_LIMIT` warns).
    - `structure_seam_ratio`: worst structure-break ratio across padded sides (`> LINE_STRUCT_LIMIT` warns).
    - `line_seam_ratio`: combined max normalized ratio (`> 1.0` means a visible line is likely).
    - `worst_side`: side name (`left`, `right`, `top`, `bottom`) or None.
    - `sides`: per-side raw measurements.
    - `warning`: plain warning string when a line is detected, else None.
    """
    import numpy as np
    from PIL import Image
    from checks import colour

    left, top, right, bottom = (int(v) for v in pad)
    if isinstance(source, Image.Image):
        src_rgb = np.asarray(source.convert("RGB"))
        sw, sh = source.size
    else:
        src_arr = np.asarray(source)
        src_rgb = src_arr[..., :3] if src_arr.ndim == 3 else np.stack([src_arr] * 3, axis=-1)
        sh, sw = src_rgb.shape[:2]
    ew, eh = sw + left + right, sh + top + bottom
    if isinstance(after, Image.Image):
        aft_rgb = np.asarray(after.convert("RGB"))
    else:
        aft_rgb = np.asarray(after)[..., :3]
    if (aft_rgb.shape[1], aft_rgb.shape[0]) != (ew, eh):
        aft_rgb = np.asarray(Image.fromarray(aft_rgb).resize((ew, eh), Image.Resampling.LANCZOS))

    lab = colour.srgb_to_lab(aft_rgb, scale="byte").astype(np.float32)
    lab_t = np.swapaxes(lab, 0, 1)
    # Build source Lab padded to the same row/col height for subtracting real edges inside overlap
    src_lab_h = np.zeros((eh, sw, 3), dtype=np.float32)
    src_lab_raw = colour.srgb_to_lab(src_rgb, scale="byte").astype(np.float32)
    src_lab_h[top : top + sh, :, :] = src_lab_raw
    src_lab_v = np.zeros((ew, sh, 3), dtype=np.float32)
    src_lab_v[left : left + sw, :, :] = np.swapaxes(src_lab_raw, 0, 1)

    ov = max(0, int(overlap))
    sides = {}
    if left > 0:
        sides["left"] = _axis_line_seam(lab, left, ov, top, top + sh, src_lab=src_lab_h, src_offset=left)
    if right > 0:
        sides["right"] = _axis_line_seam(lab, left + sw - ov, ov, top, top + sh, src_lab=src_lab_h, src_offset=left)
    if top > 0:
        sides["top"] = _axis_line_seam(lab_t, top, ov, left, left + sw, src_lab=src_lab_v, src_offset=top)
    if bottom > 0:
        sides["bottom"] = _axis_line_seam(lab_t, top + sh - ov, ov, left, left + sw, src_lab=src_lab_v, src_offset=top)

    if not sides:
        return {
            "tone_seam_ratio": 0.0,
            "structure_seam_ratio": 0.0,
            "line_seam_ratio": 0.0,
            "worst_side": None,
            "sides": {},
            "warning": None,
        }

    worst_side = None
    worst_norm = 0.0
    worst_tone = 0.0
    worst_struct = 0.0
    for sname, m in sides.items():
        tr = float(m["tone_ratio"])
        sr = float(m["structure_ratio"])
        worst_tone = max(worst_tone, tr)
        worst_struct = max(worst_struct, sr)
        norm = max(tr / LINE_TONE_LIMIT, sr / LINE_STRUCT_LIMIT)
        if norm > worst_norm:
            worst_norm = norm
            worst_side = sname

    warning = None
    if worst_side is not None and (worst_tone > LINE_TONE_LIMIT or worst_struct > LINE_STRUCT_LIMIT):
        m = sides[worst_side]
        kinds = []
        if m["tone_ratio"] > LINE_TONE_LIMIT:
            kinds.append(f"tone step ({m['tone_ratio']:.2f}x nearby lines, {m['tone_peak_de']:.1f} dE)")
        if m["structure_ratio"] > LINE_STRUCT_LIMIT:
            kinds.append(f"structure break ({m['structure_ratio']:.2f}x nearby lines)")
        desc = " and ".join(kinds)
        warning = (
            f"A straight join line may show on the {worst_side} edge: {desc}. "
            "Inspect that edge at 100%; widen overlap or try another seed."
        )

    return {
        "tone_seam_ratio": round(worst_tone, 3),
        "structure_seam_ratio": round(worst_struct, 3),
        "line_seam_ratio": round(worst_norm, 3),
        "worst_side": worst_side,
        "sides": sides,
        "warning": warning,
    }


def check_crossing_lines(
    after_rgb,
    source_rgb,
    pad: tuple[int, int, int, int] | list[int],
    *,
    overlap: int = 0,
) -> dict:
    """Check whether lines crossing the old edge keep place (offset), angle, spacing, and stroke thickness.

    Inspects strong edges approaching each padded boundary from the old side vs continuing into the new side:
    - `place_step_px`: vertical/horizontal step of prominent crossing lines at the join (> 4 px warns).
    - `angle_diff_deg`: slope-angle break of crossing lines across the join (> 10 deg warns).
    - `spacing_ratio_err`: relative change in spacing of parallel crossing bars/courses (> 0.25 warns).
    - `thickness_ratio_err`: relative change in median stroke width of crossing edges (> 0.40 warns).
    """
    import cv2
    import numpy as np

    left, top, right, bottom = (int(v) for v in pad)
    aft = np.asarray(after_rgb, dtype=np.uint8)[..., :3]
    src = np.asarray(source_rgb, dtype=np.uint8)[..., :3]
    sh, sw = src.shape[:2]
    H, W = aft.shape[:2]
    if (W, H) != (sw + left + right, sh + top + bottom):
        return {"sides": {}, "warnings": []}

    gray = cv2.cvtColor(aft, cv2.COLOR_RGB2GRAY).astype(np.float32)

    def _side_lines(sname: str, g_arr, seam_x: int, old_left_of_seam: bool):
        bh, bw = g_arr.shape
        span = min(140, seam_x - 4, bw - seam_x - 4)
        if bh < 64 or span < 36:
            return None
        if old_left_of_seam:
            o_reg = g_arr[:, seam_x - span : seam_x]
            n_reg = g_arr[:, seam_x : seam_x + span]
        else:
            o_reg = g_arr[:, seam_x : seam_x + span]
            n_reg = g_arr[:, seam_x - span : seam_x]

        # 1. Prominent horizontal-ish crossing lines via HoughLinesP on both sides of the join
        def _extract_h_lines(strip, near_right: bool):
            edges = cv2.Canny(strip.astype(np.uint8), 55, 145)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=max(24, span // 3),
                                    minLineLength=max(24, span // 3), maxLineGap=8)
            out = []
            if lines is None:
                return out
            sw_s = strip.shape[1]
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                if x2 < x1:
                    x1, y1, x2, y2 = x2, y2, x1, y1
                dx, dy = float(x2 - x1), float(y2 - y1)
                if dx < 16.0:
                    continue
                ang = math.degrees(math.atan2(dy, dx))
                if abs(ang) > 35.0:
                    continue
                # Must reach near the join boundary
                if near_right and x2 < sw_s - max(18, span // 4):
                    continue
                if (not near_right) and x1 > max(18, span // 4):
                    continue
                # Extrapolate y right at the join edge (x = sw_s if near_right else 0)
                join_x = float(sw_s) if near_right else 0.0
                y_at = y1 + (dy / dx) * (join_x - x1)
                out.append((y_at, ang, math.hypot(dx, dy)))
            return out

        o_lines = _extract_h_lines(o_reg, near_right=old_left_of_seam)
        n_lines = _extract_h_lines(n_reg, near_right=not old_left_of_seam)

        steps = []
        ang_diffs = []
        for yo, ao, _ in o_lines:
            # Find nearest continuing line on the new side within +-22 px
            cands = [(abs(yn - yo), abs(an - ao)) for yn, an, _ in n_lines if abs(yn - yo) <= 22.0]
            if cands:
                cands.sort(key=lambda t: t[0])
                steps.append(cands[0][0])
                ang_diffs.append(cands[0][1])

        place_step = float(np.percentile(steps, 75)) if len(steps) >= 3 else 0.0
        angle_diff = float(np.percentile(ang_diffs, 75)) if len(ang_diffs) >= 3 else 0.0

        # 2. Spacing of parallel lines (vertical edges along rows, e.g., railing bars/posts)
        def _bar_spacing(strip):
            gy_s = np.abs(cv2.Sobel(strip, cv2.CV_32F, 1, 0, ksize=3))
            # Check horizontal bands for repeating vertical peaks
            nb = max(3, min(6, bh // 96))
            bnds = np.linspace(0, bh, nb + 1, dtype=int)
            best_sp = []
            for bi in range(nb):
                prof = gy_s[bnds[bi] : bnds[bi + 1]].mean(axis=0)
                if float(prof.max()) < 18.0:
                    continue
                thr = max(14.0, float(np.percentile(prof, 72)))
                peaks = [i for i in range(2, len(prof) - 2) if prof[i] > thr and prof[i] >= prof[i - 1] and prof[i] >= prof[i + 1]]
                if len(peaks) >= 4:
                    diffs = np.diff(peaks)
                    med = float(np.median(diffs))
                    if med >= 6.0 and float(np.std(diffs)) / max(1.0, med) < 0.35:
                        best_sp.append((bi, med))
            return dict(best_sp)

        sp_o = _bar_spacing(o_reg)
        sp_n = _bar_spacing(n_reg)
        spacing_err = 0.0
        for bi, so in sp_o.items():
            if bi in sp_n:
                err = abs(sp_n[bi] - so) / max(1.0, so)
                if err > spacing_err:
                    spacing_err = err

        # 3. Stroke thickness of strong horizontal edges crossing the join (width of edge response)
        def _stroke_width(strip):
            g_y = np.abs(cv2.Sobel(strip, cv2.CV_32F, 0, 1, ksize=3))
            thr = max(24.0, float(np.percentile(g_y, 92)))
            bw_m = (g_y > thr).astype(np.uint8)
            area = int(bw_m.sum())
            if area < 64:
                return None
            # Count vertical transitions (each horizontal stroke has 2 transitions: top + bottom)
            trans = int(np.abs(np.diff(bw_m.astype(np.int8), axis=0)).sum())
            return float(2.0 * area) / max(1.0, float(trans))

        wo, wn = _stroke_width(o_reg), _stroke_width(n_reg)
        thick_err = (abs(wn - wo) / max(1.0, wo)) if (wo is not None and wn is not None and wo >= 1.5) else 0.0

        return {
            "matched_lines": len(steps),
            "place_step_px": round(place_step, 2),
            "angle_diff_deg": round(angle_diff, 2),
            "spacing_ratio_err": round(spacing_err, 3),
            "thickness_ratio_err": round(thick_err, 3),
        }

    sides_res = {}
    warnings = []
    checks = []
    if left > 0:
        checks.append(("left", gray[top : top + sh, :], left + overlap // 2, False))
    if right > 0:
        checks.append(("right", gray[top : top + sh, :], left + sw - overlap // 2, True))
    if top > 0:
        checks.append(("top", gray[:, left : left + sw].T, top + overlap // 2, False))
    if bottom > 0:
        checks.append(("bottom", gray[:, left : left + sw].T, top + sh - overlap // 2, True))

    for sname, garr, sx, old_l in checks:
        m = _side_lines(sname, garr, sx, old_l)
        if m is None:
            continue
        sides_res[sname] = m
        faults = []
        if m["place_step_px"] > 5.0 and m["matched_lines"] >= 3:
            faults.append(f"lines step by {m['place_step_px']:.1f} px")
        if m["angle_diff_deg"] > 10.0 and m["matched_lines"] >= 3:
            faults.append(f"line angles bend by {m['angle_diff_deg']:.1f} deg")
        if m["spacing_ratio_err"] > 0.25:
            faults.append(f"parallel line spacing shifts by {m['spacing_ratio_err']:.0%}")
        if m["thickness_ratio_err"] > 0.42:
            faults.append(f"line thickness shifts by {m['thickness_ratio_err']:.0%}")
        if faults:
            warnings.append(
                f"Lines crossing the {sname} join do not match: {', '.join(faults)}. Try another seed."
            )

    return {"sides": sides_res, "warnings": warnings}

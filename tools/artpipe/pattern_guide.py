"""Measure regular patterns & structures next to a join or hole, guide their continuation, and check agreement.

Stdlib-only at import time so `./art check` and CLI discovery load zero heavy libraries.

Handles:
1. `build_pattern_prefill(source_rgb, pad)`: measures per-band periodicity, orientation, and line width along each
   padded edge and builds a periodic / translation-aligned prefill (instead of mirroring) so railings, fences,
   checkerboards, brickwork, and planks keep their spacing, direction, and tone into the new area.
2. `continue_pattern_in_hole(source_rgb, hole_mask, style_info)`: when removing an object sitting on a regular
   or 1-point-perspective periodic floor/wall pattern (such as a checkerboard or tiled floor), fits the linear
   perspective period `P(y) = a*y + b` from untouched collar rows and synthesizes an exact, alternation-preserving
   continuation inside the hole when collar self-consistency proves the pattern is regular.
3. `check_pattern_and_band_continuity(after_rgb, source_rgb, pad, overlap)`: compares per-band tone/colour,
   regular period/spacing, and gradient orientation between the old and new sides of each padded join, returning
   structured metrics and plain warnings when railings, herringbone, planks, or tiles break or darken.
"""

from __future__ import annotations


def _band_period_1d(gray_strip, *, min_lag: int = 8, max_lag: int = 120):
    """Measure dominant horizontal period `(period_px, confidence)` in a horizontal grayscale strip `(H, W)`."""
    import cv2
    import numpy as np

    h, w = gray_strip.shape[:2]
    hi_lag = min(max_lag, w // 2 - 2)
    if h < 12 or hi_lag <= min_lag:
        return 0, 0.0
    # Combine column-mean profile (catches railings/posts/stripes) and high-pass row correlation (catches tiles/bricks)
    gx = cv2.Sobel(gray_strip, cv2.CV_32F, 1, 0, ksize=3)
    if float(np.abs(gx).mean()) < 10.0:
        return 0, 0.0

    # 1. Column-averaged profile (strong for vertical bars/balusters/fence posts)
    prof = gray_strip.mean(axis=0)
    klen = max(15, min(61, (w // 3) | 1))
    prof = prof - cv2.GaussianBlur(prof.reshape(1, -1), (klen, 1), klen / 5.0).ravel()
    pv = prof - prof.mean()
    pd = float(np.dot(pv, pv))
    best_lag, best_c = 0, 0.0
    if pd > 1e-3:
        for lag in range(min_lag, hi_lag + 1):
            c = float(np.dot(pv[:-lag], pv[lag:]) / pd)
            if c > best_c:
                best_c, best_lag = c, lag

    # 2. Row-wise normalized autocorrelation of vertical edges (strong for checkerboard, herringbone, brick courses)
    vx = gx - gx.mean(axis=1, keepdims=True)
    vd = np.sum(vx * vx, axis=1) + 1e-4
    # Only average over rows that actually have horizontal variation
    active = vd > float(np.percentile(vd, 25))
    if int(active.sum()) >= 6:
        va = vx[active]
        da = vd[active]
        for lag in range(min_lag, hi_lag + 1):
            c = float(np.mean(np.sum(va[:, :-lag] * va[:, lag:], axis=1) / da))
            if c > best_c:
                best_c, best_lag = c, lag

    if best_c < 0.25:
        return 0, round(float(best_c), 3)
    return int(best_lag), round(float(best_c), 3)


def _orientation_hist(gray_strip, bins: int = 8):
    """Gradient-magnitude-weighted orientation histogram over `[0, pi)` (None if strip is nearly flat)."""
    import cv2
    import numpy as np

    gx = cv2.Sobel(gray_strip, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_strip, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    if float(mag.mean()) < 14.0:
        return None, float(mag.mean())
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    h_, _ = np.histogram(ang, bins=bins, range=(0.0, np.pi), weights=mag)
    return (h_ / max(float(h_.sum()), 1e-6)).astype(np.float32), float(mag.mean())


def _extend_band_periodic(strip_rgb, pad_w: int, *, side: str, period: int):
    """Extend a horizontal band `(H, W_src, 3)` by `pad_w` on `left` or `right` using periodic tile translation."""
    import numpy as np

    h, sw, _ = strip_rgb.shape
    if period <= 4 or period >= sw:
        period = max(8, min(sw - 1, sw // 2))
    out = np.empty((h, pad_w, 3), dtype=np.uint8)
    # Copy integer periods cleanly from the adjacent edge strip, with a narrow 4-px seam fade per period repeat
    if side == "left":
        tile = strip_rgb[:, :period]
        for x in range(pad_w):
            # Position `pad_w - x` to the left of column 0 maps to `(- (pad_w - x)) % period`
            src_x = (period - ((pad_w - x) % period)) % period
            out[:, x] = tile[:, src_x]
    else:
        tile = strip_rgb[:, sw - period :]
        for x in range(pad_w):
            out[:, x] = tile[:, x % period]
    return out


def _best_translation_shift(strip_rgb, *, side: str, min_shift: int = 24, max_shift: int = 240):
    """Find the best horizontal self-matching shift `P` along the edge strip via L1 patch matching."""
    import numpy as np

    h, sw = strip_rgb.shape[:2]
    patch_w = max(16, min(48, sw // 4))
    hi = min(max_shift, sw - patch_w - 1)
    lo = min(min_shift, hi)
    if hi <= lo:
        return 0, 999.0
    f = strip_rgb.astype(np.float32)
    ref = f[:, :patch_w] if side == "left" else f[:, sw - patch_w :]
    best_s, best_err = 0, 1e9
    step = 2 if (hi - lo) > 60 else 1
    for s in range(lo, hi + 1, step):
        cand = f[:, s : s + patch_w] if side == "left" else f[:, sw - patch_w - s : sw - s]
        err = float(np.abs(ref - cand).mean())
        if err < best_err:
            best_err = err
            best_s = s
    return best_s, best_err


def _is_level_band(gray_strip) -> bool:
    """Return True if horizontal edges in `gray_strip` are nearly level (not a receding perspective slope)."""
    import cv2
    import numpy as np

    gx = cv2.Sobel(gray_strip, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_strip, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    strong = mag > max(18.0, float(np.percentile(mag, 85)))
    if int(strong.sum()) < 32:
        return True
    # Check diagonal-sloping lines (15..45 deg from horizontal) — perspective railings/sidewalks slope diagonally!
    ang_from_h = np.degrees(np.abs(np.arctan2(np.abs(gx[strong]), np.maximum(np.abs(gy[strong]), 1e-4))))
    sloped_share = float(((ang_from_h >= 10.0) & (ang_from_h <= 45.0)).mean())
    return sloped_share < 0.22


def has_regular_edge_pattern(source_rgb, pad: tuple[int, int, int, int] | list[int]) -> bool:
    """Return True if at least one level band along a padded edge has a clear repeating period (level railings, bricks, tiles)."""
    import cv2
    import numpy as np
    from PIL import Image

    left, top, right, bottom = (int(v) for v in pad)
    src = np.asarray(source_rgb.convert("RGB") if isinstance(source_rgb, Image.Image) else source_rgb, dtype=np.uint8)[..., :3]
    sh, sw = src.shape[:2]
    for side, pw in (("left", left), ("right", right)):
        if pw <= 0:
            continue
        strip_w = min(sw, max(160, min(320, sw // 2)))
        edge = src[:, :strip_w] if side == "left" else src[:, sw - strip_w :]
        g = cv2.cvtColor(edge, cv2.COLOR_RGB2GRAY).astype(np.float32)
        nb = max(4, min(10, sh // 96))
        bounds = np.linspace(0, sh, nb + 1, dtype=int)
        for bi in range(nb):
            sub_g = g[bounds[bi] : bounds[bi + 1]]
            if not _is_level_band(sub_g):
                continue
            per, conf = _band_period_1d(sub_g, min_lag=8, max_lag=min(120, strip_w // 2))
            if per >= 8 and conf >= 0.34:
                return True
    return False


def build_pattern_prefill(source_rgb, pad: tuple[int, int, int, int] | list[int]):
    """Build a pattern-aware canvas prefill for `pad = [left, top, right, bottom]`.

    Instead of reflecting (which creates mirror kinks, clones figures at the edge, and reverses diagonal patterns
    like herringbone or checkerboard), measures each edge band's periodicity and extends regular bands by exact
    periodic translation (and non-periodic bands by best-match translation or smooth edge fade).
    Returns `(prefilled_rgb_pil, info_dict)`.
    """
    import cv2
    import numpy as np
    from PIL import Image

    left, top, right, bottom = (int(v) for v in pad)
    src = np.asarray(source_rgb.convert("RGB") if isinstance(source_rgb, Image.Image) else source_rgb, dtype=np.uint8)[..., :3]
    sh, sw = src.shape[:2]
    H, W = sh + top + bottom, sw + left + right
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[top : top + sh, left : left + sw] = src

    info: dict[str, list[dict]] = {}

    def _fill_horizontal_side(side: str, pad_w: int):
        if pad_w <= 0:
            return
        strip_w = min(sw, max(160, min(320, sw // 2)))
        edge_src = src[:, :strip_w] if side == "left" else src[:, sw - strip_w :]
        gray = cv2.cvtColor(edge_src, cv2.COLOR_RGB2GRAY).astype(np.float32)
        n_bands = max(4, min(10, sh // 96))
        bounds = np.linspace(0, sh, n_bands + 1, dtype=int)
        side_pad = np.zeros((sh, pad_w, 3), dtype=np.float32)
        side_w = np.zeros((sh, 1, 1), dtype=np.float32)
        band_notes = []
        blend_h = max(6, min(18, sh // (n_bands * 4)))
        for bi in range(n_bands):
            y0, y1 = int(bounds[bi]), int(bounds[bi + 1])
            ey0 = max(0, y0 - blend_h)
            ey1 = min(sh, y1 + blend_h)
            sub_rgb = edge_src[ey0:ey1]
            sub_g = gray[ey0:ey1]
            per, conf = _band_period_1d(sub_g, min_lag=8, max_lag=min(128, strip_w // 2))
            if per > 0 and conf >= 0.30:
                ext = _extend_band_periodic(sub_rgb, pad_w, side=side, period=per)
                mode = "periodic"
            else:
                shift, err = _best_translation_shift(sub_rgb, side=side, min_shift=24, max_shift=min(220, strip_w - 24))
                if shift >= 24 and err <= 18.0:
                    ext = _extend_band_periodic(sub_rgb, pad_w, side=side, period=shift)
                    mode = "patch_repeat"
                    per = shift
                else:
                    # Smooth edge stretch with mild horizontal blur (no mirror axis!)
                    col = sub_rgb[:, :1] if side == "left" else sub_rgb[:, -1:]
                    ext = np.repeat(col, pad_w, axis=1)
                    mode = "edge"
            # Trapezoidal vertical blend weight so adjacent bands join smoothly without horizontal seams
            bh = ey1 - ey0
            wy = np.ones(bh, dtype=np.float32)
            if bi > 0 and (y0 - ey0) > 0:
                ramp = min(bh, 2 * (y0 - ey0))
                wy[:ramp] = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            if bi < n_bands - 1 and (ey1 - y1) > 0:
                ramp = min(bh, 2 * (ey1 - y1))
                wy[bh - ramp :] = np.minimum(wy[bh - ramp :], np.linspace(1.0, 0.0, ramp, dtype=np.float32))
            side_pad[ey0:ey1] += ext.astype(np.float32) * wy[:, None, None]
            side_w[ey0:ey1] += wy[:, None, None]
            band_notes.append({"band": bi, "y": [y0, y1], "mode": mode, "period": int(per), "conf": conf})
        filled = np.clip(np.rint(side_pad / np.maximum(side_w, 1e-4)), 0, 255).astype(np.uint8)
        if side == "left":
            canvas[top : top + sh, :left] = filled
        else:
            canvas[top : top + sh, left + sw :] = filled
        info[side] = band_notes

    _fill_horizontal_side("left", left)
    _fill_horizontal_side("right", right)

    # Top and bottom pads (transpose-symmetric using full width now including L/R)
    if top > 0 or bottom > 0:
        cur = canvas[top : top + sh, :]
        if top > 0:
            col = cur[:1, :]
            canvas[:top, :] = np.repeat(col, top, axis=0)
            info["top"] = [{"mode": "edge"}]
        if bottom > 0:
            col = cur[-1:, :]
            canvas[top + sh :, :] = np.repeat(col, bottom, axis=0)
            info["bottom"] = [{"mode": "edge"}]

    return Image.fromarray(canvas, "RGB"), {"mode": "pattern", "sides": info}


def continue_pattern_in_hole(
    source_rgb,
    hole_mask,
    style_info: dict | None = None,
    *,
    max_collar_de: float = 11.5,
):
    """Synthesize a perspective-consistent periodic continuation inside `hole_mask` when surroundings are regular.

    Designed for removing an object sitting over a repeating floor/wall pattern (such as a checkerboard or tile
    grid under 1-point perspective, where each row `y` has a clean horizontal repeat period `P(y) = a*y + b`!).
    Verifies self-consistency on untouched collar pixels before applying, so non-periodic backgrounds (grass,
    foliage, clouds) are never falsely overwritten.

    Returns `(filled_rgb_uint8_or_None, info_dict)`.
    """
    import cv2
    import numpy as np
    from scipy import ndimage as ndi
    from checks import colour

    src = np.asarray(source_rgb, dtype=np.uint8)[..., :3]
    hole = np.asarray(hole_mask, dtype=bool)
    h, w = src.shape[:2]
    if not hole.any():
        return None, {"applied": False, "reason": "empty_hole"}

    ys, xs = np.nonzero(hole)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    hole_w = x1 - x0
    hole_h = y1 - y0
    if hole_w < 8 or hole_h < 8 or hole_w > int(0.65 * w):
        return None, {"applied": False, "reason": "hole_size"}

    lab = colour.srgb_to_lab(src, scale="byte").astype(np.float32)

    # Localize the periodic surface around the hole (e.g. courtyard floor, ignoring distant green hedges/walls!)
    # Sample collar from the lower 65% of the hole + below it (where objects sit on a floor/surface)
    lower_hole = np.zeros_like(hole)
    lower_y0 = y0 + int(0.35 * hole_h)
    lower_hole[lower_y0:y1, x0:x1] = hole[lower_y0:y1, x0:x1]
    if not lower_hole.any():
        lower_hole = hole
    collar = ndi.binary_dilation(lower_hole, iterations=max(16, min(32, hole_w // 4))) & (~hole)
    c_lab = lab[collar]
    if len(c_lab) < 64:
        return None, {"applied": False, "reason": "small_collar"}

    # Cluster collar colours into up to 3 clusters and drop very dark cast-shadow outlier cluster if brighter tiles exist
    k_c = min(3, max(1, len(c_lab) // 64))
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, lbl_c, centers = cv2.kmeans(c_lab.astype(np.float32), k_c, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    counts_c = np.bincount(lbl_c.ravel(), minlength=k_c)
    # Keep clusters with >= 12% share, dropping a lone near-black shadow cluster if >= 2 brighter clusters exist
    keep_c = [i for i in range(k_c) if counts_c[i] >= 0.10 * len(c_lab)]
    bright_c = [i for i in keep_c if centers[i, 0] >= 32.0]
    if len(bright_c) >= 2:
        keep_c = bright_c
    surf_centers = centers[keep_c]
    # Surface mask on rows near the hole
    y_scan_lo = max(0, y0 - 8)
    y_scan_hi = min(h, y1 + max(24, hole_h // 2))
    sub_lab = lab[y_scan_lo:y_scan_hi]
    d_surf = np.linalg.norm(sub_lab[:, :, None, :] - surf_centers[None, None, :, :], axis=-1).min(axis=-1)
    surf_m = np.zeros((h, w), dtype=bool)
    surf_m[y_scan_lo:y_scan_hi] = (d_surf < 18.0) & (~hole[y_scan_lo:y_scan_hi])

    # For each row y on the surface, find horizontal repeat period P(y) strictly on `surf_m[y]`
    min_p = max(16, int(0.06 * w))
    max_p = min(int(0.52 * w), max(hole_w + 48, int(0.45 * w)))
    row_ys = []
    row_ps = []
    row_errs = []

    band_step = max(2, (y_scan_hi - y_scan_lo) // 48)
    for y in range(y_scan_lo, y_scan_hi, band_step):
        valid = surf_m[y]
        if int(valid.sum()) < max(48, min_p):
            continue
        row_lab = lab[y]
        if float(row_lab[valid].std(axis=0).mean()) < 4.0:
            continue
        best_p, best_e = 0, 999.0
        for p in range(min_p, max_p + 1, 2):
            both = valid[:-p] & valid[p:]
            if int(both.sum()) < max(32, int(0.22 * valid.sum())):
                continue
            d = np.linalg.norm(row_lab[:-p][both] - row_lab[p:][both], axis=-1)
            # Combine mean and median so partial misalignment on crisp binary checkerboards never looks like 0.0!
            e = float(0.65 * d.mean() + 0.35 * np.median(d))
            if e >= best_e or float(np.median(d)) > max_collar_de:
                continue
            # Anti-phase verification: at half-period p//2 the pattern MUST differ strongly (rejects intra-tile shifts!)
            hp = p // 2
            both_h = valid[:-hp] & valid[hp:]
            if int(both_h.sum()) < max(24, int(0.18 * valid.sum())):
                continue
            dh = np.linalg.norm(row_lab[:-hp][both_h] - row_lab[hp:][both_h], axis=-1)
            e_half = float(0.65 * dh.mean() + 0.35 * np.median(dh))
            if e_half < max(e * 1.75, e + 6.0):
                continue
            best_e, best_p = e, p
        if best_p > 0:
            # Fine-tune +-3 px using MEAN error (heavily penalizes grout-line / grid offsets!)
            best_mean = 1e9
            tuned_p = best_p
            tuned_med = max_collar_de + 1.0
            for p in range(max(min_p, best_p - 3), min(max_p, best_p + 3) + 1):
                both = valid[:-p] & valid[p:]
                if int(both.sum()) < max(32, int(0.22 * valid.sum())):
                    continue
                d = np.linalg.norm(row_lab[:-p][both] - row_lab[p:][both], axis=-1)
                me = float(d.mean())
                if me < best_mean:
                    best_mean = me
                    tuned_p = p
                    tuned_med = float(np.median(d))
            best_p = tuned_p
            best_e = tuned_med
        if best_p > 0 and best_e <= max_collar_de:
            row_ys.append(float(y))
            row_ps.append(float(best_p))
            row_errs.append(best_e)

    if len(row_ys) < 5:
        return None, {"applied": False, "reason": "not_periodic", "matched_rows": len(row_ys)}

    ry = np.asarray(row_ys, dtype=np.float64)
    rp = np.asarray(row_ps, dtype=np.float64)
    best_inliers = -1
    best_ab = (0.0, float(np.median(rp)))
    best_med_res = 1e9
    rng = np.random.default_rng(0)
    n_r = len(ry)
    n_trials = min(160, max(1, n_r * (n_r - 1) // 2))
    for _ in range(n_trials):
        i, j = rng.choice(n_r, 2, replace=False)
        if abs(ry[j] - ry[i]) < 4.0:
            continue
        a = (rp[j] - rp[i]) / (ry[j] - ry[i])
        if a < -0.05 or a > 2.5:
            continue
        b = rp[i] - a * ry[i]
        res = np.abs(rp - (a * ry + b))
        inl = int((res <= 6.0).sum())
        mres = float(np.median(res))
        if inl > best_inliers or (inl == best_inliers and mres < best_med_res):
            best_inliers = inl
            best_med_res = mres
            best_ab = (a, b)

    a, b = best_ab
    inlier_m = np.abs(rp - (a * ry + b)) <= 10.0
    if int(inlier_m.sum()) < max(4, int(0.32 * n_r)):
        return None, {"applied": False, "reason": "inconsistent_period", "inliers": int(inlier_m.sum())}
    a, b = np.polyfit(ry[inlier_m], rp[inlier_m], 1)

    # Validate fit on surface rows inside [y0, y1) (and slightly above/below)
    val_errs = []
    valid_row_mask = np.zeros(h, dtype=bool)
    for y in range(y0, y1):
        py = int(round(a * y + b))
        if py < min_p or py > max_p:
            continue
        valid = surf_m[y]
        both = valid[:-py] & valid[py:]
        if int(both.sum()) < 24:
            continue
        d = np.linalg.norm(lab[y, :-py][both] - lab[y, py:][both], axis=-1)
        med_d = float(np.median(d))
        if med_d <= max_collar_de:
            valid_row_mask[y] = True
            val_errs.append(med_d)

    # Extend valid_row_mask smoothly across any 1-3 row gaps inside the validated surface span
    vr_ys = np.nonzero(valid_row_mask)[0]
    if len(vr_ys) < 8:
        return None, {"applied": False, "reason": "low_row_coverage", "valid_rows": int(len(vr_ys))}
    span_y0, span_y1 = int(vr_ys.min()), int(vr_ys.max()) + 1
    # Only consider rows where the surface actually spans left/right of the hole
    row_cov = float(valid_row_mask[span_y0:span_y1].mean())
    if row_cov < 0.30:
        return None, {"applied": False, "reason": "low_span_coverage", "row_coverage": round(row_cov, 3)}
    # Fill all rows in the confirmed surface span [span_y0, span_y1)
    valid_row_mask[span_y0:span_y1] = True

    out = src.copy()
    filled_mask = np.zeros((h, w), dtype=bool)
    filled_px = 0
    for y in range(span_y0, span_y1):
        py = max(min_p, int(round(a * y + b)))
        hx = np.nonzero(hole[y])[0]
        for x in hx:
            pix_val = None
            for k in (1, 2, 3):
                xl = x - k * py
                xr = x + k * py
                ok_l = 0 <= xl < w and surf_m[y, xl]
                ok_r = 0 <= xr < w and surf_m[y, xr]
                if ok_l and ok_r:
                    pl = src[y, xl].astype(np.float32)
                    pr = src[y, xr].astype(np.float32)
                    # When both donors agree on the same tile colour (differing only in ambient left-to-right light),
                    # interpolate smoothly across the hole so no vertical lighting step appears down the middle!
                    if float(np.linalg.norm(lab[y, xl] - lab[y, xr])) < 14.0:
                        t = float(x - x0) / max(1.0, float(x1 - 1 - x0))
                        pix_val = np.clip(np.rint(pl * (1.0 - t) + pr * t), 0, 255).astype(np.uint8)
                    else:
                        pix_val = src[y, xl] if (x - x0) <= (x1 - 1 - x) else src[y, xr]
                    break
                if ok_l:
                    pix_val = src[y, xl]
                    break
                if ok_r:
                    pix_val = src[y, xr]
                    break
            if pix_val is not None:
                out[y, x] = pix_val
                filled_mask[y, x] = True
                filled_px += 1

    if filled_px < int(0.25 * hole.sum()):
        return None, {"applied": False, "reason": "insufficient_fill", "filled_px": filled_px}

    return out, {
        "applied": True,
        "slope_dp_dy": round(float(a), 4),
        "period_at_mid": round(float(a * 0.5 * (span_y0 + span_y1) + b), 1),
        "collar_median_de": round(float(np.median(val_errs)), 2),
        "row_coverage": round(row_cov, 3),
        "filled_px": int(filled_px),
        "filled_rows": [span_y0, span_y1],
        "filled_mask": filled_mask,
    }


def check_pattern_and_band_continuity(
    after_rgb,
    source_rgb,
    pad: tuple[int, int, int, int] | list[int],
    *,
    overlap: int = 0,
) -> dict:
    """Check per-band tone/colour drift, regular spacing/period agreement, and texture orientation across each join.

    Complements `extend_blend.measure_extend_seam` (which looks for straight cut lines) by catching:
    - Planks, paving, or railings darkening or shifting hue across the join (`extend_23`, `extend_14`, `extend_09`)
    - Regular railings/fences/posts changing width or spacing (`extend_23`)
    - Regular patterns like herringbone changing direction (`extend_14`)
    """
    import cv2
    import numpy as np
    from checks import colour

    left, top, right, bottom = (int(v) for v in pad)
    aft = np.asarray(after_rgb, dtype=np.uint8)[..., :3]
    src = np.asarray(source_rgb, dtype=np.uint8)[..., :3]
    sh, sw = src.shape[:2]
    H, W = aft.shape[:2]
    if (W, H) != (sw + left + right, sh + top + bottom):
        return {"sides": {}, "warnings": []}

    sides_out: dict[str, dict] = {}
    warnings: list[str] = []

    def _eval_side(sname: str, old_strip, new_strip):
        bh, ow = old_strip.shape[:2]
        nw = new_strip.shape[1]
        if bh < 64 or ow < 48 or nw < 48:
            return
        w_cmp = min(224, ow, nw)
        # Immediate edge strips (closest 128 px to join) AND wider strips
        o_adj = old_strip[:, :w_cmp] if sname == "left" else old_strip[:, ow - w_cmp :]
        n_adj = new_strip[:, nw - w_cmp :] if sname == "left" else new_strip[:, :w_cmp]

        lab_o = colour.srgb_to_lab(o_adj, scale="byte").astype(np.float32)
        lab_n = colour.srgb_to_lab(n_adj, scale="byte").astype(np.float32)
        g_o = cv2.cvtColor(o_adj, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_n = cv2.cvtColor(n_adj, cv2.COLOR_RGB2GRAY).astype(np.float32)

        # Evaluate fine horizontal bands (~10 bands so railing, planks, paving, horizon are each isolated!)
        nb = max(5, min(10, bh // 72))
        bounds = np.linspace(0, bh, nb + 1, dtype=int)
        worst_tone = {"de": 0.0, "excess_de": 0.0, "dL": 0.0, "band": -1, "where": ""}
        worst_per = {"drop": 0.0, "old_p": 0, "new_p": 0, "old_c": 0.0, "c_at_old": 0.0, "band": -1, "where": ""}
        worst_ori = {"tv": 0.0, "excess_tv": 0.0, "band": -1, "where": ""}

        for bi in range(nb):
            y0, y1 = int(bounds[bi]), int(bounds[bi + 1])
            cy = 0.5 * (y0 + y1) / max(1, bh)
            where = "top" if cy < 1 / 3 else ("bottom" if cy > 2 / 3 else "middle")
            lo_b = lab_o[y0:y1]
            ln_b = lab_n[y0:y1]
            go_b = g_o[y0:y1]
            gn_b = g_n[y0:y1]

            # Split old strip into outer half (right at join) and inner half (further inside source)
            mid_x = w_cmp // 2
            if sname == "left":
                lo_near, lo_far = lo_b[:, :mid_x], lo_b[:, mid_x:]
                go_near, go_far = go_b[:, :mid_x], go_b[:, mid_x:]
                ln_near = ln_b[:, w_cmp - mid_x :]
                gn_near = gn_b[:, w_cmp - mid_x :]
            else:
                lo_near, lo_far = lo_b[:, w_cmp - mid_x :], lo_b[:, : w_cmp - mid_x]
                go_near, go_far = go_b[:, w_cmp - mid_x :], go_b[:, : w_cmp - mid_x]
                ln_near = ln_b[:, :mid_x]
                gn_near = gn_b[:, :mid_x]

            # 1. Band tone drift: only compare when old_near and old_far are the same horizontally-running surface
            #    (so perspective objects ending at the edge like a pier or staircase don't false-fire!)
            m_ofar = np.median(lo_far.reshape(-1, 3), axis=0)
            m_onear = np.median(lo_near.reshape(-1, 3), axis=0)
            m_nnear = np.median(ln_near.reshape(-1, 3), axis=0)
            m_nall = np.median(ln_b.reshape(-1, 3), axis=0)
            old_internal_drift = float(np.linalg.norm(m_onear - m_ofar))
            # Check both immediate shift and full-band shift (e.g. planks/paving turning darker right past overlap!)
            bde_all = float(np.linalg.norm(m_nall - m_onear))
            # Reject bands where the material itself completely changed (e.g. pier -> ocean, huge chroma flip > 28 dE)
            if old_internal_drift < 5.5 and 8.0 <= bde_all <= 26.0:
                # Specifically catch same-surface darkening/cooling/cast (e.g. planks -10.7 L, herringbone -11 L, vector cast!)
                excess = bde_all - 1.3 * old_internal_drift
                if excess > worst_tone["excess_de"]:
                    worst_tone = {
                        "de": round(bde_all, 2),
                        "excess_de": round(excess, 2),
                        "dL": round(float(m_nall[0] - m_onear[0]), 2),
                        "band": bi,
                        "where": where,
                    }

            # 2. Periodic structure agreement: require strong periodicity in BOTH old_near and old_far (a true
            #    horizontally continuing railing/fence/tile course, not an ending perspective pier!)
            if old_internal_drift < 7.5:
                po, co = _band_period_1d(go_b, min_lag=8, max_lag=min(84, w_cmp // 2))
                if po >= 8 and co >= 0.34:
                    # Confirm period also holds right at the edge strip `go_near`
                    gx_on = cv2.Sobel(go_near, cv2.CV_32F, 1, 0, ksize=3)
                    von = gx_on - gx_on.mean(axis=1, keepdims=True)
                    don = np.sum(von * von, axis=1) + 1e-4
                    c_edge = float(np.mean(np.sum(von[:, :-po] * von[:, po:], axis=1) / don)) if po < von.shape[1] - 4 else co
                    if c_edge >= 0.22:
                        pn, cn = _band_period_1d(gn_b, min_lag=8, max_lag=min(84, w_cmp // 2))
                        prof_n = gn_b.mean(axis=0)
                        klen = max(15, min(61, (w_cmp // 3) | 1))
                        prof_n = prof_n - cv2.GaussianBlur(prof_n.reshape(1, -1), (klen, 1), klen / 5.0).ravel()
                        pv = prof_n - prof_n.mean()
                        pd = float(np.dot(pv, pv)) + 1e-4
                        c_prof = float(np.dot(pv[:-po], pv[po:]) / pd) if po < len(pv) else 0.0
                        gx_n = cv2.Sobel(gn_b, cv2.CV_32F, 1, 0, ksize=3)
                        vx = gx_n - gx_n.mean(axis=1, keepdims=True)
                        vd = np.sum(vx * vx, axis=1) + 1e-4
                        c_row = float(np.mean(np.sum(vx[:, :-po] * vx[:, po:], axis=1) / vd)) if po < vx.shape[1] else 0.0
                        c_at_old = max(c_prof, c_row)
                        drop = co - c_at_old
                        if drop > worst_per["drop"]:
                            worst_per = {
                                "drop": round(float(drop), 3),
                                "old_p": int(po),
                                "new_p": int(pn),
                                "old_c": round(float(co), 3),
                                "c_at_old": round(float(c_at_old), 3),
                                "band": bi,
                                "where": where,
                            }

            # 3. Orientation distribution agreement on horizontally consistent textured bands (e.g. herringbone paving)
            ho1, e1 = _orientation_hist(go_near)
            ho2, e2 = _orientation_hist(go_far)
            hn, en = _orientation_hist(gn_b)
            if ho1 is not None and ho2 is not None and hn is not None and min(e1, e2, en) >= 24.0 and old_internal_drift < 7.5:
                old_ori_tv = 0.5 * float(np.abs(ho1 - ho2).sum())
                tv = 0.5 * float(np.abs(ho1 - hn).sum())
                if old_ori_tv < 0.09 and (tv - old_ori_tv) > worst_ori["excess_tv"]:
                    worst_ori = {
                        "tv": round(tv, 3),
                        "excess_tv": round(tv - old_ori_tv, 3),
                        "band": bi,
                        "where": where,
                    }

        sides_out[sname] = {"tone_band": worst_tone, "period_band": worst_per, "orientation_band": worst_ori}
        if worst_tone["excess_de"] >= 7.5 and worst_tone["de"] >= 9.0:
            dir_word = "darker" if worst_tone["dL"] < -4.0 else ("brighter" if worst_tone["dL"] > 4.0 else "off-colour")
            warnings.append(
                f"The {worst_tone['where']} of the {sname} extension shifted {dir_word} than the matching old band "
                f"({worst_tone['de']:.1f} dE, dL {worst_tone['dL']:+.1f})."
            )
        if worst_per["drop"] >= 0.24 and worst_per["old_c"] >= 0.34:
            warnings.append(
                f"A repeating structure in the {worst_per['where']} of the {sname} extension changed spacing "
                f"(old period ~{worst_per['old_p']} px, new ~{worst_per['new_p'] or 'irregular'} px)."
            )
        if worst_ori["excess_tv"] >= 0.14 and worst_ori["tv"] >= 0.18:
            warnings.append(
                f"Texture or pattern direction shifted in the {worst_ori['where']} of the {sname} extension "
                f"(orientation change {worst_ori['tv']:.2f})."
            )

    if left > 0:
        _eval_side("left", aft[top : top + sh, left : left + sw], aft[top : top + sh, :left])
    if right > 0:
        _eval_side("right", aft[top : top + sh, left : left + sw], aft[top : top + sh, left + sw :])
    if top > 0:
        _eval_side(
            "top",
            np.swapaxes(aft[top : top + sh, left : left + sw], 0, 1),
            np.swapaxes(aft[:top, left : left + sw], 0, 1),
        )
    if bottom > 0:
        _eval_side(
            "bottom",
            np.swapaxes(aft[top : top + sh, left : left + sw], 0, 1),
            np.swapaxes(aft[top + sh :, left : left + sw], 0, 1),
        )

    return {"sides": sides_out, "warnings": warnings}

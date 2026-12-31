"""Separate effect paint from the source against its shared emptied place (`draft_join` + `goes_too`).

For shadows, `plain_plate` (an edit keeping the caster and its shadow on one even pale ground) gives
shadow shape and softness directly without any rules for ground texture, tiles, joints, checks, or
pebbles: the thing is cut out in `plain_plate` itself (`cutout.dual_matte`), caller-excluded regions
are removed before connected components are formed, the shadow is aligned onto the source caster by
shift and size, carried under the thing strictly inside the thing's alpha at full strength, and
painted as one ordinary normal-blend RGBA layer (`(1 - a) * ground + a * colour`) fitted over the
whole shadow at once. When a shadow is cut by the picture edge, `cut_sides` records which sides and
`extend_shadow_px` continues it straight along its own direction with the same colour, opacity, and
width. An empty shadow is never called a result.
"""
from __future__ import annotations

import os
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize, minimize_scalar

from checks import colour
from layer_cleanup import front_colour
from layer_shadow import LUMA
from layer_shadow_plate import normal_pixels
from light_split import fill_nearest, masked_blur


def _dilate(mask: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0 or not mask.any():
        return mask.copy()
    return ndi.distance_transform_edt(~mask) <= float(radius)


def _scene_reflection(actor, guide):
    """Reject a view-wide mirror or a reflection spanning multiple scene parts."""
    def columns(mask):
        return np.count_nonzero(mask.any(axis=0)) / mask.shape[1]

    return columns(actor) > 0.82 and (not guide.any() or columns(guide) > 0.65)


def keep_scene_reflection(source):
    """Keep a reflected environment in its receiver without inventing a caster."""
    import layerset
    from layer_cleanup import rest_error

    h, w = source.shape[:2]
    stack = layerset.LayerSet(w, h)
    stack.add("ground", source.copy(), role="background")
    return stack, {"status": "not done", "issues": ["scene reflection is not separable"],
                   "rest": rest_error(stack, source)}


def check_removal(source, ground, alpha, name, *, parts=(), effect=None, expected=None):
    """Report retained caster material and coherent changes outside its effect."""
    src = source[..., :3].astype(np.float32)
    empty = ground[..., :3].astype(np.float32)
    occupied = alpha >= 0.48
    width = max(1.2, max(occupied.shape) * 0.004)
    difference = src - empty
    colour_error = np.max(abs(difference), axis=-1)
    broad = ndi.gaussian_filter(difference, (width, width, 0))
    fitted = np.max(abs(broad), axis=-1)
    same = (colour_error < 13) & (fitted < 15)
    rows = list(parts)
    known = occupied.copy()
    if expected is not None:
        known |= np.asarray(expected, dtype=bool)
    if effect is not None:
        known |= effect
    if effect is None:
        rows.append((name, occupied, True))
    problems, matched = [], set()
    for part, region, leaves in rows:
        region = np.asarray(region, dtype=bool)
        if not region.any():
            continue
        if leaves:
            claim = region & occupied
            missing = region & ~_dilate(occupied, width) & (fitted > 22) & (colour_error > 16)
            if part != name and missing.sum() >= max(16, region.sum() * 0.12):
                problems.append({"part": part, "issue": "missing from caster matte", "pixels": int(missing.sum())})
            if not claim.any():
                continue
            observed = same & claim
            labels, n = ndi.label(observed, np.ones((3, 3)))
            areas = np.bincount(labels.ravel(), minlength=n + 1)
            size = int(areas[1:].max(initial=0))
            if size >= max(16, 0.14 * claim.sum()):
                if part != name or not matched:
                    problems.append({"part": part, "issue": "still present in empty place", "pixels": size})
                matched.add(part)
        else:
            claim = region & ~_dilate(known, width * 2)
            gone = claim & (fitted > 22) & (colour_error > 16)
            if gone.sum() >= max(20, claim.sum() * 0.65):
                problems.append({"part": part, "issue": "changed outside the caster and effect", "pixels": int(gone.sum())})
            known |= region
    if effect is not None:
        guard = _dilate(known, width * 3)
        stray = (fitted > 28) & (colour_error > 21) & ~guard
        labels, n = ndi.label(stray, np.ones((3, 3)))
        minimum = max(48, round(max(occupied.sum(), occupied.size * 0.02) * 0.10))
        areas = np.bincount(labels.ravel(), minlength=n + 1)
        if areas[1:].max(initial=0) >= minimum:
            region = labels == (np.argmax(areas[1:]) + 1)
            y, x = np.nonzero(region)
            problems.append({"part": "receiver", "issue": "unassigned removal or repaint",
                             "box": [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)],
                             "pixels": int(region.sum())})
    return problems


def caster_pixels(source, under, alpha):
    rgba = source.copy()
    a = np.rint(alpha * 255).astype(np.uint8)
    rgba[..., 3] = a
    rim = (a > 0) & (a < 255)
    front = front_colour(source[rim, :3], a[rim] / 255, under[rim, :3])
    rgba[rim, :3] = np.rint(np.clip(front, 0, 255)).astype(np.uint8)
    rgba[a == 0] = 0
    return rgba


def receiver_edge(ground, shadow):
    """Find a long receiver edge with opaque cast paint on both sides."""
    scale = max(ground.shape[:2])
    distance = max(2.0, scale * 0.012)
    minimum = max(12, round(scale * 0.08))
    gray = cv2.cvtColor(ground[..., :3], cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), max(1.0, scale * 0.003))
    edges = cv2.Canny(smooth, 28, 70)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, minimum // 2,
                            minLineLength=minimum, maxLineGap=round(distance))
    if lines is None:
        return False
    h, w = shadow.shape
    for x0, y0, x1, y1 in lines.reshape(-1, 4):
        length = np.hypot(x1 - x0, y1 - y0)
        if length < minimum:
            continue
        points = np.linspace((x0, y0), (x1, y1), 17)
        offset = np.array([y0 - y1, x1 - x0]) * (distance / length)
        left, right = (np.rint(points + sign * offset).astype(int) for sign in (-1, 1))
        a = shadow[left[:, 1].clip(0, h - 1), left[:, 0].clip(0, w - 1)]
        b = shadow[right[:, 1].clip(0, h - 1), right[:, 0].clip(0, w - 1)]
        if np.count_nonzero(a & b) >= 6:
            return True
    return False


def _contact_curve(actor, contact, width):
    """Let the reflection leave the actual low contour, close to the contact."""
    y, x = np.nonzero(actor)
    line = float(contact[1]) if contact is not None else float(y.max() + 1)
    columns = np.full(actor.shape[1], -1, dtype=np.float32)
    np.maximum.at(columns, x, y + 1)
    low = abs(columns - line) <= width * 2
    if low.any():
        index = np.flatnonzero(low)
        columns = np.interp(np.arange(actor.shape[1]), index, columns[index])
        distance = ndi.distance_transform_edt(~low)
        line = line + (columns - line) * np.exp(-distance / max(width * 2, 1))
    return np.arange(actor.shape[0])[:, None] >= line


def _touch_under(
    painted: np.ndarray,
    actor: np.ndarray,
    role: str,
    clear: np.ndarray,
    *,
    contact=None,
    reach: int,
) -> np.ndarray:
    """Continue the effect under the thing's edge strictly inside `actor` so no gap or outside tab opens."""
    sup = (painted[..., 3] > 12) & clear
    if not sup.any():
        return painted
    collar = actor & _dilate(sup, reach)
    if role == "reflection":
        if contact is not None:
            cy = int(round(contact[1]))
        else:
            yy = np.flatnonzero(actor.any(axis=1))
            cy = int(yy[-1] + 1) if len(yy) else actor.shape[0]
        collar &= np.arange(actor.shape[0])[:, None] >= max(0, cy - reach)
    if collar.any():
        painted = fill_nearest(painted, sup, collar)
    return painted


def find_plain_crop(source_rgb: np.ndarray, plain_rgb: np.ndarray, src_matte: np.ndarray) -> tuple[int, int, int, int]:
    """Locate the thing roughly in `plain_rgb` via 1/4-scale masked template matching and return a tight crop box."""
    h, w = source_rgb.shape[:2]
    if plain_rgb.shape[:2] != (h, w):
        plain_rgb = cv2.resize(plain_rgb, (w, h), interpolation=cv2.INTER_AREA)
    ys, xs = np.where(src_matte > 0.25)
    if not len(ys):
        return 0, 0, w, h
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bw, bh = x1 - x0, y1 - y0

    s = 4 if max(h, w) >= 256 else 1
    sw, sh = max(32, w // s), max(32, h // s)
    src_s = cv2.resize(source_rgb, (sw, sh), interpolation=cv2.INTER_AREA) if s > 1 else source_rgb
    pln_s = cv2.resize(plain_rgb, (sw, sh), interpolation=cv2.INTER_AREA) if s > 1 else plain_rgb
    m_s = (
        cv2.resize((src_matte > 0.25).astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
        if s > 1 else (src_matte > 0.25)
    )
    sy0, sy1 = max(0, y0 // s), min(sh, max(y0 // s + 4, (y1 + s - 1) // s))
    sx0, sx1 = max(0, x0 // s), min(sw, max(x0 // s + 4, (x1 + s - 1) // s))
    pad_s = max(24, round(max(h, w) * 0.14) // s)
    ry0, ry1 = max(0, sy0 - pad_s), min(sh, sy1 + pad_s)
    rx0, rx1 = max(0, sx0 - pad_s), min(sw, sx1 + pad_s)
    tpl = src_s[sy0:sy1, sx0:sx1]
    tmask = m_s[sy0:sy1, sx0:sx1].astype(np.uint8) * 255
    search = pln_s[ry0:ry1, rx0:rx1]
    dx, dy = 0, 0
    if search.shape[0] >= tpl.shape[0] and search.shape[1] >= tpl.shape[1] and tmask.any():
        res = cv2.matchTemplate(search, tpl, cv2.TM_SQDIFF, mask=tmask)
        _, _, min_loc, _ = cv2.minMaxLoc(res)
        dx = int(((rx0 + min_loc[0]) - sx0) * s)
        dy = int(((ry0 + min_loc[1]) - sy0) * s)

    px = max(24, min(64, round(bw * 0.12)))
    py = max(24, min(64, round(bh * 0.12)))
    cx0 = max(0, min(w - 16, x0 + dx - px))
    cy0 = max(0, min(h - 16, y0 + dy - py))
    cx1 = max(cx0 + 16, min(w, x1 + dx + px))
    cy1 = max(cy0 + 16, min(h, y1 + dy + py))
    return cx0, cy0, cx1, cy1


def cutout_plain_caster(
    source_rgb: np.ndarray,
    plain_rgb: np.ndarray,
    src_matte: np.ndarray,
    *,
    priority: int | None = None,
    runner=None,
) -> tuple[np.ndarray, dict]:
    """Cut out the thing in `plain_rgb` itself via `cutout.dual_matte` on a tight crop."""
    import cutout

    h, w = source_rgb.shape[:2]
    if plain_rgb.shape[:2] != (h, w):
        plain_rgb = cv2.resize(plain_rgb, (w, h), interpolation=cv2.INTER_AREA)
    cx0, cy0, cx1, cy1 = find_plain_crop(source_rgb, plain_rgb, src_matte)
    crop = plain_rgb[cy0:cy1, cx0:cx1]
    prio = int(os.environ.get("ARTPIPE_GPU_PRIORITY", 2)) if priority is None else int(priority)
    alpha_crop, info = cutout.dual_matte(crop, priority=prio, runner=runner)
    full_alpha = np.zeros((h, w), dtype=np.float32)
    full_alpha[cy0:cy1, cx0:cx1] = alpha_crop
    return full_alpha, {
        "crop": [cx0, cy0, cx1, cy1],
        "agree_share": info.get("agree_share"),
        "unresolved_px": info.get("unresolved_px"),
        "engines": info.get("engines"),
    }


def fit_matte_affine(plain_matte: np.ndarray, src_matte: np.ndarray) -> tuple[np.ndarray, dict]:
    """Align `plain_matte` onto `src_matte` by shift and size `(sx, sy, tx, ty)` via matte overlap."""
    h, w = src_matte.shape
    pm = plain_matte > 0.5
    sm = src_matte > 0.5
    if not pm.any() or not sm.any():
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32), {"ok": False}

    pys, pxs = np.where(pm)
    sys_, sxs = np.where(sm)
    px0, px1, py0, py1 = float(pxs.min()), float(pxs.max()) + 1.0, float(pys.min()), float(pys.max()) + 1.0
    sx0, sx1, sy0, sy1 = float(sxs.min()), float(sxs.max()) + 1.0, float(sys_.min()), float(sys_.max()) + 1.0
    sx_init = float(np.clip((sx1 - sx0) / max(px1 - px0, 1.0), 0.75, 1.35))
    sy_init = float(np.clip((sy1 - sy0) / max(py1 - py0, 1.0), 0.75, 1.35))
    tx_init = sx0 - sx_init * px0
    ty_init = sy0 - sy_init * py0

    ds = min(1.0, 256.0 / max(h, w))
    sw, sh = max(32, round(w * ds)), max(32, round(h * ds))
    pm_s = cv2.resize(plain_matte.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    sm_s = cv2.resize(src_matte.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)

    def iou_of(p_arr, s_arr):
        a, b = p_arr > 0.5, s_arr > 0.5
        u = int((a | b).sum())
        return float((a & b).sum()) / u if u else 0.0

    iou_before = iou_of(pm_s, sm_s)

    def loss(params):
        sx, sy, tx_s, ty_s = params
        if not (0.70 <= sx <= 1.40 and 0.70 <= sy <= 1.40):
            return 1e6
        mat = np.array([[sx, 0.0, tx_s], [0.0, sy, ty_s]], dtype=np.float32)
        warped = cv2.warpAffine(pm_s, mat, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0.0)
        return float(np.mean((warped - sm_s) ** 2))

    res = minimize(
        loss,
        np.array([sx_init, sy_init, tx_init * ds, ty_init * ds], dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 300},
    )
    sx, sy, tx_s, ty_s = (float(v) for v in res.x)
    tx, ty = tx_s / ds, ty_s / ds
    mat_s = np.array([[sx, 0.0, tx_s], [0.0, sy, ty_s]], dtype=np.float32)
    warped_s = cv2.warpAffine(pm_s, mat_s, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0.0)
    iou_after = iou_of(warped_s, sm_s)
    mat = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float32)
    return mat, {
        "sx": round(sx, 4),
        "sy": round(sy, 4),
        "tx": round(tx, 2),
        "ty": round(ty, 2),
        "iou_before": round(iou_before, 4),
        "iou_after": round(iou_after, 4),
    }


def _fit_normal_shadow_colour(
    source_rgb: np.ndarray,
    clean_rgb: np.ndarray,
    shape_src: np.ndarray,
    src_clear: np.ndarray,
) -> tuple[float, np.ndarray, float, list[str]]:
    """Fit one ordinary normal-blend layer `(1 - a) * ground + a * C` (`a(x) = alpha0 * shape(x)`)
    over the whole shadow at once. Uses unblurred pixels on aligned surfaces so ink lines, plank
    joints, and grout pin down translucency, and smoothed fields with translucent tie-breaking on
    re-synthesized granular grounds."""
    h, w = source_rgb.shape[:2]
    scale = max(h, w)
    erode_px = max(2, round(scale * 0.004))
    interior = ndi.binary_erosion(shape_src > 0.35, iterations=erode_px) & src_clear
    if int(interior.sum()) < 64:
        interior = (shape_src > 0.25) & src_clear
    if int(interior.sum()) < 32:
        interior = (shape_src > 0.12) & src_clear
    if not interior.any():
        return 0.55, np.array([0.05, 0.06, 0.08], dtype=np.float32), 0.0, [
            "shadow interior too small to measure strength from source"
        ]

    s_srgb = source_rgb.astype(np.float32) / 255.0
    e_srgb = clean_rgb.astype(np.float32) / 255.0
    sl, el = s_srgb @ LUMA, e_srgb @ LUMA
    shf = sl - ndi.gaussian_filter(sl, 4.0)
    ehf = el - ndi.gaussian_filter(el, 4.0)
    sv, ev = shf[interior], ehf[interior]
    denom_c = float(np.linalg.norm(sv) * np.linalg.norm(ev))
    hf_corr = float(np.dot(sv, ev) / denom_c) if denom_c > 1e-4 else 1.0

    if hf_corr >= 0.70:
        E_img, S_img = e_srgb, s_srgb
        reg_scale = 0.025
    else:
        sigma = max(10.0, scale * 0.012)
        E_img = masked_blur(e_srgb, interior, sigma)
        S_img = masked_blur(s_srgb, interior, sigma)
        reg_scale = 0.24

    sh_v = shape_src[interior].astype(np.float64)
    w_v = sh_v * sh_v
    E = E_img[interior].astype(np.float64)
    S = S_img[interior].astype(np.float64)
    reg_C = reg_scale * float(np.sum(w_v * sh_v * sh_v))

    def best_C(alpha0: float) -> tuple[float, np.ndarray]:
        a = alpha0 * sh_v
        wa2 = float(np.sum(w_v * a * a))
        rhs = np.sum((w_v * a)[:, None] * ((S - E) + a[:, None] * E), axis=0)
        C = np.clip(rhs / max(wa2 + reg_C, 1e-8), 0.0, 0.65)
        pred = (1.0 - a)[:, None] * E + a[:, None] * C[None, :]
        err = float(np.sum(w_v[:, None] * (pred - S) ** 2)) + reg_C * float(np.sum(C * C))
        return err, C

    grid = np.linspace(0.04, 0.92, 45)
    errs = [best_C(float(a))[0] for a in grid]
    i_best = int(np.argmin(errs))
    lo = float(grid[max(0, i_best - 2)])
    hi = float(grid[min(len(grid) - 1, i_best + 2)])
    res = minimize_scalar(lambda a: best_C(float(a))[0], bounds=(lo, hi), method="bounded")
    alpha0 = float(res.x)
    _, C = best_C(alpha0)

    notes = []
    # Measure variation across coarse spatial tiles inside `interior`
    tile = max(32, round(scale * 0.08))
    tile_drops = []
    iy, ix = np.where(interior)
    for ty0 in range(int(iy.min()), int(iy.max()) + 1, tile):
        for tx0 in range(int(ix.min()), int(ix.max()) + 1, tile):
            cm = interior[ty0:ty0 + tile, tx0:tx0 + tile]
            if int(cm.sum()) >= 32:
                ec = e_srgb[ty0:ty0 + tile, tx0:tx0 + tile][cm]
                sc = s_srgb[ty0:ty0 + tile, tx0:tx0 + tile][cm]
                tile_drops.append(float(((ec - sc) @ LUMA).mean()))
    spread = float(np.std(tile_drops)) if len(tile_drops) >= 3 else 0.0
    if spread > 0.12:
        notes.append(f"shadow strength varied across ground tiles (std {spread:.2f}); used middle value")
    return alpha0, C.astype(np.float32), spread, notes


def _render_touching_outline(source_rgb: np.ndarray, touching_mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Draw the bright outline of a dropped touching shadow onto `source_rgb` so the caller can pass exclude_boxes."""
    vis = source_rgb[..., :3].copy()
    m_u8 = touching_mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Soft magenta tint inside + crisp red-magenta outer border
    tint = vis.astype(np.float32)
    tint[touching_mask] = tint[touching_mask] * 0.55 + np.array([255.0, 0.0, 220.0], dtype=np.float32) * 0.45
    vis = np.clip(np.rint(tint), 0, 255).astype(np.uint8)
    cv2.drawContours(vis, contours, -1, (255, 20, 180), max(2, round(max(vis.shape[:2]) * 0.003)))
    ys, xs = np.where(touching_mask)
    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(ys) else [0, 0, 0, 0]
    return vis, box


def detect_cut_sides(mask: np.ndarray) -> list[str]:
    """Return which sides of the picture frame (`left`, `right`, `top`, `bottom`) the shadow touches."""
    sides = []
    if mask[:, :2].any():
        sides.append("left")
    if mask[:, -2:].any():
        sides.append("right")
    if mask[:2, :].any():
        sides.append("top")
    if mask[-2:, :].any():
        sides.append("bottom")
    return sides


def extend_cut_shadow(painted: np.ndarray, cut_sides: list[str], extend_px: int) -> tuple[np.ndarray, list[int]]:
    """Carry a cut shadow straight past each cut picture edge in its own direction with the same
    colour, opacity, and width (flat geometric continuation, zero GPU drawing). Returns
    `(extended_rgba, [pad_left, pad_top, pad_right, pad_bottom])`."""
    ext = int(extend_px)
    if ext <= 0 or not cut_sides:
        return painted, [0, 0, 0, 0]
    h, w = painted.shape[:2]
    pad_l = ext if "left" in cut_sides else 0
    pad_r = ext if "right" in cut_sides else 0
    pad_t = ext if "top" in cut_sides else 0
    pad_b = ext if "bottom" in cut_sides else 0
    nh, nw = h + pad_t + pad_b, w + pad_l + pad_r
    out = np.zeros((nh, nw, 4), dtype=np.uint8)
    out[pad_t:pad_t + h, pad_l:pad_l + w] = painted

    alpha = painted[..., 3].astype(np.float32)
    band = max(12, min(96, round(max(h, w) * 0.10)))

    def _fit_slope(xs_pts, ys_pts, along_x: bool) -> float:
        if len(xs_pts) < 8:
            return 0.0
        u = xs_pts if along_x else ys_pts
        v = ys_pts if along_x else xs_pts
        u_mean, v_mean = float(u.mean()), float(v.mean())
        den = float(np.sum((u - u_mean) ** 2))
        if den < 4.0:
            return 0.0
        slope = float(np.sum((u - u_mean) * (v - v_mean)) / den)
        return float(np.clip(slope, -1.5, 1.5))

    if pad_r > 0:
        strip = alpha[:, max(0, w - band):w]
        xs_c, ys_c = [], []
        for ix in range(strip.shape[1]):
            col = strip[:, ix]
            if col.sum() > 20.0:
                xs_c.append(float(ix))
                ys_c.append(float(np.sum(np.arange(h) * col) / col.sum()))
        slope = _fit_slope(np.array(xs_c), np.array(ys_c), True)
        edge_col = painted[:, w - 1].astype(np.float32)
        ys_grid = np.arange(nh, dtype=np.float32)
        for dx in range(1, pad_r + 1):
            src_y = ys_grid - pad_t - slope * float(dx)
            y0 = np.floor(src_y).astype(np.int32)
            t = (src_y - y0)[..., None]
            valid = (y0 >= 0) & (y0 < h - 1)
            yc = np.clip(y0, 0, h - 2)
            interp = edge_col[yc] * (1.0 - t) + edge_col[yc + 1] * t
            out[valid, pad_l + w - 1 + dx] = np.clip(np.rint(interp[valid]), 0, 255).astype(np.uint8)

    if pad_l > 0:
        strip = alpha[:, :min(w, band)]
        xs_c, ys_c = [], []
        for ix in range(strip.shape[1]):
            col = strip[:, ix]
            if col.sum() > 20.0:
                xs_c.append(float(ix))
                ys_c.append(float(np.sum(np.arange(h) * col) / col.sum()))
        slope = _fit_slope(np.array(xs_c), np.array(ys_c), True)
        edge_col = painted[:, 0].astype(np.float32)
        ys_grid = np.arange(nh, dtype=np.float32)
        for dx in range(1, pad_l + 1):
            src_y = ys_grid - pad_t + slope * float(dx)
            y0 = np.floor(src_y).astype(np.int32)
            t = (src_y - y0)[..., None]
            valid = (y0 >= 0) & (y0 < h - 1)
            yc = np.clip(y0, 0, h - 2)
            interp = edge_col[yc] * (1.0 - t) + edge_col[yc + 1] * t
            out[valid, pad_l - dx] = np.clip(np.rint(interp[valid]), 0, 255).astype(np.uint8)

    if pad_b > 0:
        strip = alpha[max(0, h - band):h, :]
        xs_c, ys_c = [], []
        for iy in range(strip.shape[0]):
            row = strip[iy, :]
            if row.sum() > 20.0:
                ys_c.append(float(iy))
                xs_c.append(float(np.sum(np.arange(w) * row) / row.sum()))
        slope = _fit_slope(np.array(xs_c), np.array(ys_c), False)
        edge_row = painted[h - 1, :].astype(np.float32)
        xs_grid = np.arange(nw, dtype=np.float32)
        for dy in range(1, pad_b + 1):
            src_x = xs_grid - pad_l - slope * float(dy)
            x0 = np.floor(src_x).astype(np.int32)
            t = (src_x - x0)[..., None]
            valid = (x0 >= 0) & (x0 < w - 1)
            xc = np.clip(x0, 0, w - 2)
            interp = edge_row[xc] * (1.0 - t) + edge_row[xc + 1] * t
            out[pad_t + h - 1 + dy, valid] = np.clip(np.rint(interp[valid]), 0, 255).astype(np.uint8)

    if pad_t > 0:
        strip = alpha[:min(h, band), :]
        xs_c, ys_c = [], []
        for iy in range(strip.shape[0]):
            row = strip[iy, :]
            if row.sum() > 20.0:
                ys_c.append(float(iy))
                xs_c.append(float(np.sum(np.arange(w) * row) / row.sum()))
        slope = _fit_slope(np.array(xs_c), np.array(ys_c), False)
        edge_row = painted[0, :].astype(np.float32)
        xs_grid = np.arange(nw, dtype=np.float32)
        for dy in range(1, pad_t + 1):
            src_x = xs_grid - pad_l + slope * float(dy)
            x0 = np.floor(src_x).astype(np.int32)
            t = (src_x - x0)[..., None]
            valid = (x0 >= 0) & (x0 < w - 1)
            xc = np.clip(x0, 0, w - 2)
            interp = edge_row[xc] * (1.0 - t) + edge_row[xc + 1] * t
            out[pad_t - dy, valid] = np.clip(np.rint(interp[valid]), 0, 255).astype(np.uint8)

    return out, [pad_l, pad_t, pad_r, pad_b]


def extract_plain_shadow(
    source_rgb: np.ndarray,
    clean_rgb: np.ndarray,
    plain_rgb: np.ndarray,
    src_matte: np.ndarray,
    plain_matte: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
    draft_images: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract cast shadow shape & softness from `plain_rgb` (removing `plain_matte`), apply
    `exclude_mask` BEFORE connected-component labeling, align by shift and size onto `src_matte`,
    carry under the thing strictly inside `src_matte`, and paint as ONE ordinary normal-blend RGBA
    layer (`(1 - a) * ground + a * colour`). Zero rules about ground texture, joints, checks, or pebbles."""
    from PIL import Image

    h, w = source_rgb.shape[:2]
    scale = max(h, w)
    if plain_rgb.shape[:2] != (h, w):
        plain_rgb = cv2.resize(plain_rgb, (w, h), interpolation=cv2.INTER_AREA)
    if plain_matte.shape != (h, w):
        plain_matte = cv2.resize(plain_matte.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    # 1. Remove the thing using `plain_matte` (from `plain_rgb` itself) + thin anti-alias contact strip
    plain_actor = plain_matte > 0.35
    clear_px = max(2, round(scale * 0.0022))
    plain_clear = ~_dilate(plain_actor, clear_px)

    # Fit shift + size affine transform BEFORE component labeling so `exclude_mask` removes
    # unwanted neighbouring shadows BEFORE connected pieces are formed!
    mat, align_info = fit_matte_affine(plain_matte, src_matte)
    excl_plain = np.zeros((h, w), dtype=bool)
    if exclude_mask is not None and (exclude_mask >= 0.5).any():
        mat_inv = cv2.invertAffineTransform(mat)
        excl_plain = cv2.warpAffine(
            (exclude_mask >= 0.5).astype(np.float32), mat_inv, (w, h),
            flags=cv2.INTER_NEAREST, borderValue=0.0,
        ) > 0.5

    # 2. Identify the even lit plain ground and fit a 2D linear lighting plane
    p_f = plain_rgb.astype(np.float32)
    p_lin = colour.srgb_to_linear(p_f / 255.0, scale="unit")
    p_lab = colour.srgb_to_lab(plain_rgb, scale="byte", dtype=np.float32)
    L_f, a_f, b_f = p_lab[..., 0], p_lab[..., 1], p_lab[..., 2]
    chroma = np.hypot(a_f, b_f)
    sm_L = ndi.gaussian_filter(L_f, 1.2)
    grad = np.hypot(ndi.sobel(sm_L, axis=1), ndi.sobel(sm_L, axis=0))

    pys, _ = np.where(plain_actor)
    y_top = int(pys.min()) if len(pys) else 0
    near_ground_zone = plain_clear & ~excl_plain & (np.arange(h)[:, None] >= max(0, y_top - round(0.1 * scale)))
    smooth = near_ground_zone & (grad < 8.0) & (chroma < 22.0)
    if int(smooth.sum()) < 256:
        smooth = plain_clear & ~excl_plain & (grad < 12.0) & (chroma < 28.0)
    if int(smooth.sum()) < 64:
        smooth = plain_clear & ~excl_plain
    L_hi = float(np.quantile(L_f[smooth], 0.65))
    bright_smooth = smooth & (L_f >= L_hi)
    g_lab0 = np.median(np.stack([L_f[bright_smooth], a_f[bright_smooth], b_f[bright_smooth]], axis=-1), axis=0)
    de = np.sqrt((L_f - g_lab0[0]) ** 2 + (a_f - g_lab0[1]) ** 2 + (b_f - g_lab0[2]) ** 2)
    lit_cand = plain_clear & ~excl_plain & (grad < 14.0) & (de < 12.0)

    l_lbl, l_n = ndi.label(lit_cand, np.ones((3, 3)))
    lit_ground = np.zeros((h, w), dtype=bool)
    if l_n > 0:
        counts = np.bincount(l_lbl.ravel(), minlength=l_n + 1)
        counts[0] = 0
        big = int(counts.argmax())
        near_act = _dilate(plain_actor, max(18, round(scale * 0.04)))
        near_ids = np.unique(l_lbl[near_act])
        keep_l = np.zeros(l_n + 1, dtype=bool)
        keep_l[big] = True
        for nid in near_ids:
            if nid > 0 and counts[nid] >= max(128, round(scale * scale * 0.001)):
                keep_l[nid] = True
        lit_ground = keep_l[l_lbl]
    if int(lit_ground.sum()) < 128:
        lit_ground = bright_smooth

    ly, lx = np.where(lit_ground)
    stride = max(1, len(ly) // 4000)
    xs_n = (lx[::stride].astype(np.float64) / max(w - 1, 1)) - 0.5
    ys_n = (ly[::stride].astype(np.float64) / max(h - 1, 1)) - 0.5
    design = np.stack([np.ones_like(xs_n), xs_n, ys_n], axis=-1)
    gx_grid = (np.arange(w, dtype=np.float64) / max(w - 1, 1)) - 0.5
    gy_grid = (np.arange(h, dtype=np.float64) / max(h - 1, 1)) - 0.5
    g_plane_lin = np.empty((h, w, 3), dtype=np.float32)
    for ch in range(3):
        coef, _, _, _ = np.linalg.lstsq(design, p_lin[ly[::stride], lx[::stride], ch].astype(np.float64), rcond=None)
        plane = coef[0] + coef[1] * gx_grid[None, :] + coef[2] * gy_grid[:, None]
        g_plane_lin[..., ch] = np.clip(plane, 0.05, 1.5).astype(np.float32)

    r_plain_lin = np.clip((p_lin + 0.002) / (g_plane_lin + 0.002), 0.005, 1.2)
    r_plain_srgb = np.power(np.clip(r_plain_lin, 0.005, 1.0), 1.0 / 2.2)
    d_plain = np.clip(1.0 - (r_plain_srgb @ LUMA), 0.0, 1.0)
    lit_noise = float(np.median(np.abs(d_plain[lit_ground]))) if lit_ground.any() else 0.005
    noise_floor = max(0.018, 3.0 * lit_noise)

    # 3. Form connected shadow pieces AFTER removing caller-excluded regions
    not_brighter = r_plain_srgb.max(axis=-1) < 1.03
    on_ground_colour = (a_f > -14.0) & (a_f < 24.0) & (b_f > -34.0) & (b_f < 28.0)
    core_thr = max(0.06, noise_floor * 2.2)
    rim_thr = max(0.025, noise_floor * 1.15)
    cand_core = plain_clear & ~excl_plain & not_brighter & on_ground_colour & (d_plain > core_thr)
    cand_rim = plain_clear & ~excl_plain & not_brighter & on_ground_colour & (d_plain > rim_thr)

    s_lin = colour.srgb_to_linear(source_rgb.astype(np.float32) / 255.0, scale="unit")
    e_lin = colour.srgb_to_linear(clean_rgb.astype(np.float32) / 255.0, scale="unit")
    src_clear = ~_dilate(src_matte > 0.06, clear_px)

    lbl, n = ndi.label(ndi.binary_closing(cand_rim, iterations=1), np.ones((3, 3)))
    sup_plain = np.zeros((h, w), dtype=bool)
    dropped_touching_src = np.zeros((h, w), dtype=bool)
    notes = []
    too_small = 0
    not_touching_caster = 0
    min_core = max(24, round(scale * scale * 0.0001))
    if n > 0:
        near_actor = _dilate(plain_actor, max(clear_px + 8, round(scale * 0.02)))
        lit_dil = _dilate(lit_ground, 3)
        border_edge = np.zeros((h, w), dtype=bool)
        border_edge[0, :] = border_edge[-1, :] = border_edge[:, 0] = border_edge[:, -1] = True
        excl_border = _dilate(excl_plain, 2)
        for cid in range(1, n + 1):
            comp = (lbl == cid) & cand_rim
            if int((comp & cand_core).sum()) < min_core:
                too_small += 1
                continue
            if not (comp & near_actor).any():
                not_touching_caster += 1
                continue
            comp_src = cv2.warpAffine(comp.astype(np.float32), mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0.0) > 0.5
            perim = _dilate(comp, 2) & ~comp & ~plain_actor & ~border_edge & ~excl_border
            lit_share = float((perim & lit_dil).sum()) / max(int(perim.sum()), 1)
            if lit_share < 0.35:
                dropped_touching_src |= comp_src
                notes.append(f"dropped touching region merged with non-ground or neighbour shadow (lit_ground share {lit_share:.2f})")
                continue
            chk = comp_src & src_clear
            if int(chk.sum()) >= 32:
                mean_drop = float(((e_lin[chk] - s_lin[chk]) @ LUMA).mean())
                if mean_drop < 0.004:
                    dropped_touching_src |= comp_src
                    notes.append(f"dropped non-shadow region (no net darkening in source vs clean: {mean_drop:.3f})")
                    continue
                unchanged = chk & (np.abs((e_lin - s_lin) @ LUMA) < 0.015)
                if float(unchanged.mean()) > 0.30 and int(unchanged.sum()) > 500:
                    notes.append("another shadow or dark patch may touch this shadow; pass exclude_boxes to leave it out")
            sup_plain |= ndi.binary_fill_holes(comp | plain_actor) & ~plain_actor & plain_clear & ~excl_plain

    if not sup_plain.any():
        extra = {"align": align_info, "notes": notes, "empty": True}
        if dropped_touching_src.any():
            vis, tbox = _render_touching_outline(source_rgb, dropped_touching_src)
            if draft_images is not None:
                draft_images["touching_outline"] = Image.fromarray(vis)
            extra["touching_box"] = tbox
            notes.append(
                f"no shadow kept because two shadows or a non-ground object touched (outline in touching_outline.png, box {tbox}); pass exclude_boxes to leave out what does not belong"
            )
        elif n == 0 or not cand_core.any():
            notes.append(
                f"empty shadow: no darkened ground pixels in plain_plate above threshold ({core_thr:.3f}, lit noise {lit_noise:.3f}) outside the caster and excluded regions"
            )
        else:
            reasons = []
            if not_touching_caster:
                reasons.append(f"{not_touching_caster} darkened region(s) did not touch the caster")
            if too_small:
                reasons.append(f"{too_small} darkened region(s) had fewer than {min_core} core pixels")
            detail = "; ".join(reasons) if reasons else "no darkened region qualified"
            notes.append(
                f"empty shadow: none of the {n} darkened region(s) in plain_plate qualified ({detail})"
            )
        return np.zeros((h, w, 4), dtype=np.uint8), np.zeros((h, w), dtype=bool), extra

    # 4. Shape & softness from `plain_rgb`: flat uniform interior opacity on sharp shadows (no ground
    # pattern travelling), smooth penumbra on soft shadows.
    d_q85 = float(np.quantile(d_plain[sup_plain], 0.85))
    erode_in = ndi.binary_erosion(sup_plain, iterations=max(4, round(scale * 0.006)))
    if int(erode_in.sum()) >= 64:
        med_in = float(np.median(d_plain[erode_in]))
        q20_in = float(np.quantile(d_plain[erode_in], 0.20))
        outer_ring = _dilate(sup_plain, 4) & ~ndi.binary_erosion(sup_plain, iterations=4) & plain_clear & ~excl_plain
        mid_frac = float(((d_plain[outer_ring] > 0.15 * d_q85) & (d_plain[outer_ring] < 0.75 * d_q85)).mean()) if outer_ring.any() else 1.0
        is_hard_edge = (mid_frac < 0.38) and (q20_in > 0.35 * d_q85)
    else:
        is_hard_edge = False
        med_in = d_q85

    d_core = max(med_in * 0.96, 0.40 * d_q85) if is_hard_edge else d_q85
    sup_tail = _dilate(sup_plain, 4) & plain_clear & ~excl_plain & not_brighter & on_ground_colour
    shape_outside = np.where(
        sup_tail,
        np.clip((d_plain - noise_floor) / max(d_core - noise_floor, 0.06), 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    # Carry under the thing at uniform FULL shadow strength (seeded ONLY from core shadow pixels,
    # never faint anti-aliased edge pixels so zero Voronoi pie-slices or pale corner tabs appear!),
    # bridging narrow feet/legs inside the thing, strictly inside the thing's opaque outline
    # (`src_matte > 0.75`), then soften its hidden end.
    valid_contact = (shape_outside > 0.10) & plain_clear
    valid_strong = (shape_outside >= 0.80) & plain_clear
    if int(valid_strong.sum()) < 16:
        valid_strong = (shape_outside >= 0.55) & plain_clear
    if not valid_strong.any():
        valid_strong = valid_contact

    full_val = float(np.quantile(shape_outside[valid_strong], 0.85)) if valid_strong.any() else 1.0
    if is_hard_edge:
        full_val = max(full_val, 0.96)
    else:
        full_val = max(full_val, 0.88)

    # Seamlessly bridge the 2-px contact strip up to `plain_matte <= 0.60`
    contact_strip = (~plain_clear) & (plain_matte <= 0.60) & _dilate(valid_contact, clear_px + 2)
    shape_ext = shape_outside.copy()
    if contact_strip.any() and valid_contact.any():
        shape_ext = fill_nearest(shape_ext, valid_contact, contact_strip)

    reach = max(clear_px + 10, round(scale * 0.028))
    under_in = plain_actor & _dilate(valid_strong, reach)
    if under_in.any():
        k_r = max(5, round(scale * 0.016))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_r + 1, 2 * k_r + 1))
        under_in = (cv2.morphologyEx(under_in.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0) & plain_actor

    out_w = np.clip(cv2.warpAffine(shape_ext, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0), 0.0, 1.0)
    under_w = cv2.warpAffine(under_in.astype(np.float32), mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0) > 0.5
    warped_plain_clear = cv2.warpAffine(
        plain_clear.astype(np.float32), mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=1.0
    ) > 0.5

    in_thing = src_matte > 0.75
    shape_src = np.where(in_thing & under_w, np.maximum(out_w, full_val), out_w)
    if exclude_mask is not None:
        shape_src[exclude_mask >= 0.5] = 0.0

    # Ensure full unbroken continuation strictly inside `in_thing` at uniform `full_val` (no Voronoi wedges)
    src_strong = (shape_src >= 0.80) & (~in_thing)
    if int(src_strong.sum()) < 16:
        src_strong = (shape_src >= 0.55) & (~in_thing)
    src_in_fill = in_thing & _dilate(src_strong, max(clear_px + 8, round(scale * 0.022)))
    if src_in_fill.any():
        k_r2 = max(5, round(scale * 0.016))
        k_close2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_r2 + 1, 2 * k_r2 + 1))
        src_in_fill = (cv2.morphologyEx(src_in_fill.astype(np.uint8), cv2.MORPH_CLOSE, k_close2) > 0) & in_thing
        shape_src = np.where(src_in_fill, np.maximum(shape_src, full_val), shape_src)

    # Close any 1-to-5 px blind slit sandwiched strictly between `out_w` and `in_thing` where
    # `plain_actor` slightly overhung `src_matte`; morphological closing cannot bulge outward.
    slit_zone = ((~warped_plain_clear) & (~in_thing)) | (in_thing & _dilate(~in_thing, 2))
    if slit_zone.any():
        r_slit = max(4, round(scale * 0.008))
        k_slit = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_slit + 1, 2 * r_slit + 1))
        closed_shape = cv2.morphologyEx(shape_src, cv2.MORPH_CLOSE, k_slit)
        shape_src = np.where(slit_zone, np.maximum(shape_src, closed_shape), shape_src)

    # Soften the carry boundary inside the caster without changing the measured outside shape.
    shape_src = np.where(in_thing, np.maximum(out_w, cv2.GaussianBlur(shape_src, (0, 0), 0.9)), shape_src)
    if exclude_mask is not None:
        shape_src[exclude_mask >= 0.5] = 0.0

    # 5. Paint as ONE ordinary normal-blend RGBA layer (`(1 - a) * ground + a * C`) fitted globally
    alpha0, colour_c, spread, tone_notes = _fit_normal_shadow_colour(source_rgb, clean_rgb, shape_src, src_clear)
    notes.extend(tone_notes)
    is_faint = alpha0 < 0.20
    if is_faint:
        notes.append("faint")

    a_map = np.clip(alpha0 * shape_src, 0.0, 0.94)
    a_u8 = np.clip(np.rint(a_map * 255.0), 0, 255).astype(np.uint8)
    rgb = np.broadcast_to(np.clip(np.rint(colour_c * 255.0), 0, 255).astype(np.uint8), (h, w, 3)).copy()
    painted = np.dstack([rgb, a_u8])
    painted[a_u8 < 4] = 0
    if not (painted[..., 3] > 0).any():
        notes.append(f"empty shadow: fitted opacity ({alpha0:.3f}) left no visible pixels above 4 of 255")

    return painted, shape_src > 0.15, {
        "align": align_info,
        "d_core_plain": round(d_core, 4),
        "is_hard_edge": bool(is_hard_edge),
        "lit_noise": round(lit_noise, 4),
        "blend": "normal",
        "alpha0": round(alpha0, 3),
        "colour": [round(float(v), 3) for v in colour_c],
        "faint": is_faint,
        "tile_spread": round(spread, 3),
        "effect_px": int((painted[..., 3] > 0).sum()),
        "notes": notes,
    }


def extract(
    source: np.ndarray,
    ground: np.ndarray,
    alpha: np.ndarray,
    changed_domain=None,
    *,
    role: str,
    contact=None,
    proposal=None,
    exclude_mask=None,
    reason_out: list[str] | None = None,
) -> tuple[np.ndarray, str, np.ndarray]:
    """Extract effect RGBA, blend mode and support from `source` vs `ground` (emptied place).
    For real-scene shadows use `extract_plain_shadow` via `plain_plate`; this rule-free fallback
    handles direct difference measurement, glows, and reflections."""
    h, w = source.shape[:2]
    scale = max(h, w)
    actor = np.asarray(alpha, dtype=np.float32) > 0.06
    if isinstance(changed_domain, dict):
        domain = np.asarray(changed_domain["core"], dtype=bool)
        weight_u8 = np.where(domain, 0, 255).astype(np.uint8)
    elif changed_domain is None:
        domain = np.ones((h, w), dtype=bool)
        weight_u8 = np.zeros((h, w), dtype=np.uint8)
    else:
        arr = np.asarray(changed_domain)
        if arr.dtype == bool:
            domain = arr
            weight_u8 = np.where(domain, 0, 255).astype(np.uint8)
        else:
            weight_u8 = arr.astype(np.uint8)
            domain = weight_u8 < 254

    guide = np.asarray(proposal) >= 0.5 if proposal is not None else np.zeros((h, w), dtype=bool)
    if guide.any():
        domain = domain | _dilate(guide, max(4, round(scale * 0.01)))

    excl = np.asarray(exclude_mask) >= 0.5 if exclude_mask is not None else np.zeros((h, w), dtype=bool)
    if excl.shape != (h, w):
        raise ValueError("exclude_mask must match the canvas")

    clear_px = max(2, round(scale * 0.0025))
    clear = ~_dilate(actor, clear_px)
    allowed = domain & clear & ~excl

    src_rgb = source[..., :3]
    emp_rgb = ground[..., :3]
    s_f = src_rgb.astype(np.float32)
    e_f = emp_rgb.astype(np.float32)
    sl, el = s_f @ LUMA, e_f @ LUMA
    s_sm = ndi.gaussian_filter(sl, 1.8)
    e_sm = ndi.gaussian_filter(el, 1.8)

    band = (weight_u8 > 32) & (weight_u8 < 250) & clear
    if int(band.sum()) > 64:
        noise = float(np.median(np.abs(sl[band] - el[band])))
    else:
        quiet = clear & ~domain
        noise = float(np.median(np.abs(sl[quiet] - el[quiet]))) if int(quiet.sum()) > 64 else 1.5

    if role == "shadow":
        diff = e_f - s_f
        sm = masked_blur(diff, clear, 0.8)
        lift = sm @ LUMA
        min_e = ndi.minimum_filter(e_sm, size=7)
        max_e = ndi.maximum_filter(e_sm, size=7)
        shift_dark = np.maximum(0.0, min_e - s_sm)
        broad_bright = ndi.gaussian_filter(np.maximum(0.0, s_sm - e_sm), max(7.0, scale * 0.01))
        nearby_bright = ndi.maximum_filter(np.maximum(0.0, (s_sm - max_e) - broad_bright), size=21)
        not_dipole = shift_dark > 1.3 * nearby_bright + 4.0
        col_ok = sm.min(axis=-1) >= -np.maximum(4.0, 0.25 * np.maximum(lift, 0.0))
        core_thr = max(12.0, 3.0 * noise + 5.0)
        rim_thr = max(7.0, 2.0 * noise + 2.5)
        core = allowed & col_ok & not_dipole & (shift_dark > core_thr)
        penumbra = _dilate(core, max(12, round(scale * 0.022)))
        rim = allowed & col_ok & not_dipole & penumbra & (
            (shift_dark > rim_thr) | ((lift > core_thr) & _dilate(core, 5.0))
        )
        labels, n = ndi.label(ndi.binary_closing(rim, iterations=2), np.ones((3, 3)))
        support = np.zeros((h, w), dtype=bool)
        min_core = max(16, round(scale * scale * 0.00010))
        c_cnt = np.zeros(n + 1, dtype=np.int64)
        n_cnt = np.zeros(n + 1, dtype=np.int64)
        if n > 0:
            near = _dilate(actor, max(clear_px + 10, round(scale * 0.022)))
            if guide.any():
                near = near | guide
            c_cnt = np.bincount(labels[core], minlength=n + 1)
            n_cnt = np.bincount(labels[near & rim], minlength=n + 1)
            keep = (c_cnt >= min_core) & (n_cnt > 0)
            keep[0] = False
            support = rim & keep[labels]
        if not support.any():
            if reason_out is not None:
                if not allowed.any():
                    reason_out.append("empty shadow: no unexcluded changed pixels outside the caster to measure")
                elif n == 0 or not core.any():
                    reason_out.append(
                        f"empty shadow: no darkened pixels found between source and clean_plate above threshold ({core_thr:.1f} luma, noise {noise:.1f})"
                    )
                else:
                    big_unattached = int(((c_cnt[1:] >= min_core) & (n_cnt[1:] == 0)).sum())
                    small_only = int((c_cnt[1:] < min_core).sum())
                    parts = []
                    if big_unattached:
                        parts.append(f"{big_unattached} darkened region(s) did not touch the caster")
                    if small_only:
                        parts.append(f"{small_only} darkened region(s) had fewer than {min_core} core pixels")
                    detail = "; ".join(parts) if parts else "no darkened region qualified"
                    reason_out.append(
                        f"empty shadow: none of the {n} darkened region(s) between source and clean_plate qualified ({detail})"
                    )
            return np.zeros((h, w, 4), dtype=np.uint8), "normal", support

        fade = np.clip(ndi.gaussian_filter(support.astype(np.float32), 1.0) * 1.1, 0.0, 1.0)
        alpha0, colour_c, _, _ = _fit_normal_shadow_colour(src_rgb, emp_rgb, fade, clear)
        a_u8 = np.clip(np.rint(np.clip(alpha0 * fade, 0.0, 0.94) * 255.0), 0, 255).astype(np.uint8)
        rgb = np.broadcast_to(np.clip(np.rint(colour_c * 255.0), 0, 255).astype(np.uint8), (h, w, 3)).copy()
        painted = np.dstack([rgb, a_u8])
        painted[a_u8 < 4] = 0
        painted = _touch_under(painted, actor, role, clear, reach=max(clear_px + 8, round(scale * 0.016)))
        if reason_out is not None and not (painted[..., 3] > 0).any():
            reason_out.append(f"empty shadow: fitted opacity ({alpha0:.3f}) left no visible pixels above 4 of 255")
        return painted, "normal", support

    if role == "glow":
        min_e = ndi.minimum_filter(e_sm, size=7)
        max_e = ndi.maximum_filter(e_sm, size=7)
        shift_bright = np.maximum(0.0, s_sm - max_e)
        nearby_dark = ndi.maximum_filter(np.maximum(0.0, min_e - s_sm), size=21)
        not_dipole = shift_bright > 1.2 * nearby_dark + 2.5
        pos = np.clip(s_f - e_f, 0.0, 255.0)
        sigma_g = max(6.0, scale * 0.012)
        sm_broad = masked_blur(pos, clear & ~excl, sigma_g)
        sig = sm_broad.max(axis=-1)
        core = allowed & not_dipole & (shift_bright > max(5.0, 2.0 * noise + 1.5)) & (sig > max(7.0, 2.4 * noise + 2.0))
        penumbra = _dilate(core, max(28, round(scale * 0.08)))
        rim = allowed & penumbra & ((shift_bright > max(2.0, 0.9 * noise + 0.6)) | (sig > max(4.0, 1.4 * noise + 1.2)))
        labels, n = ndi.label(ndi.binary_closing(rim, iterations=2), np.ones((3, 3)))
        support = np.zeros((h, w), dtype=bool)
        if n > 0:
            near = _dilate(actor, max(16, round(scale * 0.05)))
            if guide.any():
                near = near | guide
            min_core = max(24, round(scale * scale * 0.00018))
            c_cnt = np.bincount(labels[core], minlength=n + 1)
            n_cnt = np.bincount(labels[near & rim], minlength=n + 1)
            keep = (c_cnt >= min_core) & (n_cnt > 0)
            keep[0] = False
            support = rim & keep[labels]
        if not support.any():
            if reason_out is not None:
                reason_out.append("empty glow: no brightened glow region touching the caster exceeded the noise threshold")
            return np.zeros((h, w, 4), dtype=np.uint8), "add", support

        sup_for_fade = support | (~clear & _dilate(support, clear_px + 6))
        fade = np.clip(ndi.gaussian_filter(sup_for_fade.astype(np.float32), max(2.5, sigma_g * 0.45)) * 1.15, 0.0, 1.0)
        if excl.any():
            fade *= np.clip(1.0 - ndi.gaussian_filter(excl.astype(np.float32), 2.0), 0.0, 1.0)

        glow_clean = support & clear
        sigma_near = max(6.0, scale * 0.008)
        sigma_far = max(22.0, scale * 0.028)
        sm_near = masked_blur(pos, glow_clean, sigma_near)
        sm_far = masked_blur(pos, glow_clean, sigma_far)
        dist_actor = ndi.distance_transform_edt(clear).astype(np.float32)
        near_w = np.exp(-((dist_actor / max(14.0, sigma_g * 2.0)) ** 2))[..., None]
        sm = sm_near * near_w + sm_far * (1.0 - near_w)

        add_rgb = sm * fade[..., None]
        reach = max(clear_px + 12, round(scale * 0.030))
        under = actor & _dilate(support, reach)
        rim_src = support & clear
        if under.any() and rim_src.any():
            add_rgb = fill_nearest(add_rgb, rim_src, under)

        peak = np.clip(add_rgb.max(axis=-1), 0.0, 255.0)
        rgb = np.where(peak[..., None] > 1.0, np.clip(add_rgb / np.maximum(peak[..., None], 1.0) * 255.0, 0, 255), 0)
        painted = np.clip(np.rint(np.dstack([rgb, peak])), 0, 255).astype(np.uint8)
        painted[painted[..., 3] < 4] = 0
        return painted, "add", support

    # role == "reflection": own colours with opacity below contact line
    sigma_c = max(1.3, scale * 0.004)
    below = _contact_curve(actor, contact, sigma_c * 2)
    xx = np.flatnonzero(actor.any(axis=0))
    pad_x = max(8, round(scale * 0.04))
    x0 = max(0, int(xx[0]) - pad_x) if len(xx) else 0
    x1 = min(w, int(xx[-1]) + pad_x) if len(xx) else w
    band_x = np.zeros((h, w), dtype=bool)
    band_x[:, x0:x1] = True
    if guide.any():
        band_x |= _dilate(guide, max(4, round(scale * 0.01)))
    valid = allowed & below & band_x
    min_e = ndi.minimum_filter(e_f, size=(7, 7, 1))
    max_e = ndi.maximum_filter(e_f, size=(7, 7, 1))
    shift_diff = np.maximum(np.maximum(0.0, min_e - s_f), np.maximum(0.0, s_f - max_e)).max(axis=-1)
    shift_sig = ndi.gaussian_filter(shift_diff, 1.0)
    sm = masked_blur(s_f - e_f, valid, 1.2)
    sig = np.max(np.abs(sm), axis=-1)
    core_thr = max(12.0, 3.0 * noise + 4.0)
    rim_thr = max(7.0, 2.0 * noise + 2.5)
    core = valid & (shift_sig > core_thr)
    penumbra = _dilate(core, max(10, round(scale * 0.015)))
    rim = valid & penumbra & ((shift_sig > rim_thr) | ((sig > core_thr) & _dilate(core, 4.0)))
    labels, n = ndi.label(ndi.binary_closing(rim, iterations=2), np.ones((3, 3)))
    support = np.zeros((h, w), dtype=bool)
    if n > 0:
        near = _dilate(actor, max(clear_px + 10, round(scale * 0.025)))
        if guide.any():
            near = near | guide
        min_core = max(20, round(scale * scale * 0.00012))
        c_cnt = np.bincount(labels[core], minlength=n + 1)
        n_cnt = np.bincount(labels[near & rim], minlength=n + 1)
        keep = (c_cnt >= min_core) & (n_cnt > 0)
        keep[0] = False
        support = rim & keep[labels]
    if not support.any():
        if reason_out is not None:
            reason_out.append("empty reflection: no changed reflection region below the caster contact line exceeded the noise threshold")
        return np.zeros((h, w, 4), dtype=np.uint8), "normal", support
    painted, _ = normal_pixels(source, ground, support)
    soft = np.clip((sig - rim_thr * 0.5) / max(5.0, core_thr - rim_thr * 0.5), 0.0, 1.0)
    painted[..., 3] = np.clip(np.rint(painted[..., 3].astype(np.float32) * soft), 0, 255).astype(np.uint8)
    painted = _touch_under(painted, actor, role, clear, contact=contact, reach=max(clear_px + 8, round(scale * 0.016)))
    painted[painted[..., 3] < 4] = 0
    return painted, "normal", support


def check_moved_still(
    source: np.ndarray,
    moved_still: np.ndarray,
    caster_matte: np.ndarray,
    shift_px: tuple[int, int] | list[int],
) -> dict:
    """Measure where the thing actually arrived in a single-still repose ('put it there,
    the picture is made new'). Returns an advisory note when it drifted or snapped back;
    never refuses."""
    h, w = source.shape[:2]
    src = source[..., :3]
    still = moved_still[..., :3]
    if still.shape[:2] != (h, w):
        still = cv2.resize(still, (w, h), interpolation=cv2.INTER_AREA)
    m = np.asarray(caster_matte, dtype=np.float32) > 0.5
    dx, dy = int(round(shift_px[0])), int(round(shift_px[1]))
    if not m.any():
        return {"target_shift": [dx, dy], "actual_shift": None, "error_px": None,
                "arrived": False, "note": "caster matte is empty; placement could not be checked"}
    ys, xs = np.where(m)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    tpl = src[y0:y1, x0:x1]
    tmask = m[y0:y1, x0:x1].astype(np.uint8) * 255
    res = cv2.matchTemplate(still, tpl, cv2.TM_SQDIFF, mask=tmask)
    _, _, min_loc, _ = cv2.minMaxLoc(res)
    ax, ay = int(min_loc[0] - x0), int(min_loc[1] - y0)
    err = float(np.hypot(ax - dx, ay - dy))
    target_dist = float(np.hypot(dx, dy))
    tol = max(12.0, 0.15 * target_dist)
    arrived = err <= tol
    note = None
    if not arrived:
        if target_dist >= 20.0 and float(np.hypot(ax, ay)) < 0.35 * target_dist:
            note = (f"thing did not arrive at ({dx:+d}, {dy:+d}) px: measured ({ax:+d}, {ay:+d}) px "
                    f"(error {err:.1f} px; likely snapped back toward source)")
        else:
            note = (f"thing drifted from target ({dx:+d}, {dy:+d}) px: measured ({ax:+d}, {ay:+d}) px "
                    f"(error {err:.1f} px)")
    return {
        "target_shift": [dx, dy],
        "actual_shift": [ax, ay],
        "error_px": round(err, 2),
        "arrived": arrived,
        "note": note,
    }


def _pad_rgba_canvas(arr: np.ndarray, pad: list[int], *, edge_fill: bool = False) -> np.ndarray:
    pad_l, pad_t, pad_r, pad_b = pad
    if not any(pad):
        return arr
    mode = "edge" if edge_fill else "constant"
    if arr.ndim == 3:
        return np.pad(arr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode=mode)
    return np.pad(arr, ((pad_t, pad_b), (pad_l, pad_r)), mode=mode)


def separate_joined(
    source,
    edited,
    actor,
    *,
    name="caster",
    proposal=None,
    role="shadow",
    roles=None,
    contact=None,
    direction=None,
    reflection_scope="object",
    white_shapes=(),
    caster_matte=None,
    caster_parts=(),
    crosses_receiver_edge=False,
    draft_images=None,
    neighbours=None,
    goes_too=None,
    exclude_mask=None,
    measure_only=False,
    join_weight=None,
    picture=None,
    plain_plate=None,
    plain_matte=None,
    plain_cutout_runner=None,
    extend_shadow_px=0,
):
    """Join the removal draft via shared `draft_join(..., goes_too=..., follow_connected=True)`
    (unless `measure_only=True`) and separate effects against the emptied place. Caller-excluded
    regions stay untouched in the ground and are removed before shadow pieces are formed. An empty
    shadow is never called a result (`status='not done'`)."""
    from PIL import Image
    from draft_join import join
    from layer_cleanup import rest_error
    from layer_shadow import attach_tree
    from layerset import LayerSet

    role_list = tuple(dict.fromkeys(roles)) if roles else (role,)
    if not role_list or any(r not in ("shadow", "reflection", "glow") for r in role_list):
        raise ValueError("joined_edit supports shadow, reflection and glow")

    canvas = source.shape[:2]
    if source.shape != edited.shape or source.shape[-1] != 4 or actor.shape != canvas:
        raise ValueError("joined_edit needs same-canvas source, draft and finder")
    if caster_matte is None or caster_matte.shape != canvas or not (caster_matte > 0.1).any():
        raise ValueError("joined_edit needs a visible same-canvas caster matte")
    if not (source[..., 3] == 255).all() or not (edited[..., 3] == 255).all():
        raise ValueError("joined_edit needs opaque source and draft")
    guide = np.asarray(proposal) >= 0.5 if proposal is not None else np.zeros(canvas, bool)
    if guide.shape != canvas:
        raise ValueError("joined_edit proposal must match the canvas")
    excl = np.asarray(exclude_mask) >= 0.5 if exclude_mask is not None else np.zeros(canvas, bool)
    if excl.shape != canvas:
        raise ValueError("joined_edit exclude_mask must match the canvas")

    if role_list == ("reflection",) and (reflection_scope == "scene" or _scene_reflection(actor, guide)):
        return keep_scene_reflection(source)
    if "reflection" in role_list:
        if contact is None:
            y, x = np.nonzero(caster_matte > 0.1)
            contact = [float(np.median(x[y >= np.quantile(y, 0.9)])), int(y.max() + 1)]
        else:
            cy = int(round(contact[1]))
            if (caster_matte[cy:, :] > 0.1).any():
                caster_matte = caster_matte.copy()
                caster_matte[cy:, :] = 0.0
                actor = actor & (np.arange(canvas[0])[:, None] < cy)

    target = caster_matte > 0.05
    protected = np.zeros(canvas, bool)
    for _, region, leaves in caster_parts:
        if not leaves:
            protected |= region
    # Whatever the caller excluded as not belonging stays untouched in the ground as in source
    if excl.any():
        protected |= excl

    issues, notices = [], []
    if measure_only:
        ground = edited.copy()
        if join_weight is not None:
            jw = np.asarray(join_weight)
            if jw.shape != canvas:
                raise ValueError("joined_edit join_weight must match the canvas")
            weight_u8 = np.clip(np.rint(jw * 255.0), 0, 255).astype(np.uint8) if np.issubdtype(jw.dtype, np.floating) else jw.astype(np.uint8)
        else:
            same = np.max(np.abs(source[..., :3].astype(np.int16) - ground[..., :3].astype(np.int16)), axis=-1) <= 1
            weight_u8 = np.where(same & ~target, 255, 0).astype(np.uint8)
        join_facts = {"fits": True, "measure_only": True}
    else:
        goes_mask = guide.copy()
        if goes_too is not None:
            extra_go = np.asarray(goes_too) >= 0.5
            if extra_go.shape != canvas:
                raise ValueError("joined_edit goes_too must match the canvas")
            goes_mask |= extra_go
        goes_mask &= ~(protected & ~target)
        joined, matched, weight_im, join_facts = join(
            Image.fromarray(source),
            Image.fromarray(edited),
            exclude=target,
            protect=protected & ~target,
            neighbours=neighbours,
            goes_too=goes_mask if goes_mask.any() else None,
            follow_connected=True,
        )
        if draft_images is not None:
            draft_images["matched"] = matched
            draft_images["weight"] = weight_im
        ground = np.asarray(joined).copy()
        weight_u8 = np.asarray(weight_im)
        if not join_facts["fits"]:
            notices.append("draft_join border did not fully fit; inspect clean.png before use")

    kept_exclusion = excl & ~target
    if kept_exclusion.any():
        ground[kept_exclusion] = source[kept_exclusion]
        weight_u8 = weight_u8.copy()
        weight_u8[kept_exclusion] = 255
        if draft_images is not None and "weight" in draft_images:
            draft_images["weight"] = Image.fromarray(weight_u8)

    stack = LayerSet(canvas[1], canvas[0])
    stack.add("ground", ground, role="background")
    retained = check_removal(source, ground, caster_matte, name,
                             parts=(part for part in caster_parts if part[2]))
    facts = {
        "draft_join": join_facts,
        "removal_mismatches": retained,
        "issues": issues,
        "notices": notices,
    }
    if retained:
        issues.extend(f"{item['part']}: {item['issue']}" for item in retained)
        notices.append(f"empty shadow: caster removal was incomplete in clean_plate ({'; '.join(issues)})")
        facts.update(status="not done", rest=None, effect_pixels=0, effects={})
        return stack, facts

    order_rank = {"shadow": 0, "reflection": 1, "glow": 2}
    ordered_roles = sorted(role_list, key=lambda r: order_rank[r])
    any_visible = np.zeros(canvas, dtype=bool)
    per_effect = {}
    tree_rows_by_role = {"shadow": [], "reflection": [], "glow": []}
    emitted_layers = []
    cut_sides_shadow = []
    for r in ordered_roles:
        r_notices = []
        extra_meta = {}
        if r == "shadow" and plain_plate is not None:
            p_rgb = np.asarray(plain_plate)[..., :3]
            if plain_matte is not None:
                p_matte = np.asarray(plain_matte, dtype=np.float32)
                if p_matte.max() > 1.0:
                    p_matte = p_matte / 255.0
                cut_meta = {"supplied": True}
            else:
                p_matte, cut_meta = cutout_plain_caster(
                    source[..., :3], p_rgb, caster_matte, runner=plain_cutout_runner
                )
                if draft_images is not None:
                    draft_images["plain_matte"] = Image.fromarray(np.clip(np.rint(p_matte * 255.0), 0, 255).astype(np.uint8))
            painted, support, p_facts = extract_plain_shadow(
                source[..., :3], ground[..., :3], p_rgb, caster_matte, p_matte,
                exclude_mask=excl if excl.any() else None,
                draft_images=draft_images,
            )
            blend = "normal"
            r_notices.extend(p_facts.get("notes", []))
            extra_meta = {"plain_ground": {**p_facts, "plain_cutout": cut_meta}}
        else:
            if r == "shadow":
                r_notices.append("no plain_plate supplied; pass plain_plate for ground-free shadow shape")
            painted, blend, support = extract(
                source, ground, caster_matte, weight_u8,
                role=r, contact=contact, proposal=guide if guide.any() else None,
                exclude_mask=excl if excl.any() else None,
                reason_out=r_notices,
            )
        visible = painted[..., 3] > 0
        if visible.any() and r == "shadow" and not guide.any() and plain_plate is None:
            pixels = max(2, round(max(canvas) * 0.028))
            if not (support & _dilate(target, pixels)).any():
                r_notices.append("shadow does not touch the caster; inspect or pass proposal")
        cut_sides = []
        if visible.any():
            any_visible |= visible
            if r == "shadow" and (crosses_receiver_edge or receiver_edge(ground, painted[..., 3] >= 20)):
                r_notices.append("crosses a receiver edge; a large move needs a new cast or repose_still")
            if picture is None:
                cut_sides = detect_cut_sides(visible)
                if cut_sides:
                    r_notices.append(f"cut by the picture edge ({', '.join(cut_sides)})")
                    if r == "shadow":
                        cut_sides_shadow = list(cut_sides)
            row = {"name": r, "caster": name, "receiver": "ground", "on": ["ground"]}
            if cut_sides:
                row["cut_sides"] = list(cut_sides)
            if r == "reflection" and contact is not None:
                row["mirror_line"] = round(contact[1])
            tree_rows_by_role[r].append(row)
            emitted_layers.append((r, painted, blend, cut_sides))
        else:
            reason = f"joined_{r}_not_measurable" if len(ordered_roles) > 1 else "joined_effect_not_measurable"
            r_notices.append(reason)
            issues.append(reason)
        per_effect[r] = {"blend": blend, "effect_pixels": int(visible.sum()), "cut_sides": cut_sides,
                         "notices": r_notices, **extra_meta}
        notices.extend(r_notices)

    # An empty shadow/effect layer is never called a result!
    if not any_visible.any():
        facts.update(status="not done", rest=None, rest_raw_mae=None, effect_pixels=0, effects=per_effect)
        return stack, facts

    # Optional flat straight continuation of a shadow cut by the picture edge (zero GPU drawing)
    ext_pad = [0, 0, 0, 0]
    if int(extend_shadow_px or 0) > 0 and cut_sides_shadow and picture is None:
        ext_n = int(extend_shadow_px)
        ext_pad = [
            ext_n if "left" in cut_sides_shadow else 0,
            ext_n if "top" in cut_sides_shadow else 0,
            ext_n if "right" in cut_sides_shadow else 0,
            ext_n if "bottom" in cut_sides_shadow else 0,
        ]
        if any(ext_pad):
            picture = [ext_pad[0], ext_pad[1], ext_pad[0] + canvas[1], ext_pad[1] + canvas[0]]
            ground = _pad_rgba_canvas(ground, ext_pad, edge_fill=True)
            source_padded = _pad_rgba_canvas(source, ext_pad, edge_fill=True)
            caster_matte_padded = _pad_rgba_canvas(caster_matte, ext_pad, edge_fill=False)
            new_layers = []
            for r, painted, blend, c_sides in emitted_layers:
                if r == "shadow" and c_sides:
                    painted_ext, _ = extend_cut_shadow(painted, c_sides, ext_n)
                    new_layers.append((r, painted_ext, blend, c_sides))
                else:
                    new_layers.append((r, _pad_rgba_canvas(painted, ext_pad, edge_fill=False), blend, c_sides))
            emitted_layers = new_layers
            stack = LayerSet(ground.shape[1], ground.shape[0])
            stack.add("ground", ground, role="background")
        else:
            source_padded, caster_matte_padded = source, caster_matte
    else:
        source_padded, caster_matte_padded = source, caster_matte

    for r, painted, blend, c_sides in emitted_layers:
        layer_obj = stack.add(r, painted, role="shadow" if r == "shadow" else "effect", blend=blend)
        if c_sides:
            layer_obj.extra["cut_sides"] = list(c_sides)

    outside = check_removal(source, np.asarray(stack.get("ground").rgba)[ext_pad[1]:ext_pad[1] + canvas[0], ext_pad[0]:ext_pad[0] + canvas[1]],
                            caster_matte, name,
                            parts=(part for part in caster_parts if not part[2]), effect=any_visible, expected=guide)
    facts["removal_mismatches"].extend(outside)
    notices.extend(f"{item['part']}: {item['issue']}" for item in outside)
    stack.add(name, caster_pixels(source_padded, stack.composite(), caster_matte_padded), role="element")
    stack.renumber()

    attach_tree(stack, [])
    if tree_rows_by_role["shadow"]:
        attach_tree(stack, tree_rows_by_role["shadow"], role="shadow")
    if tree_rows_by_role["reflection"]:
        attach_tree(stack, tree_rows_by_role["reflection"], role="reflection")
    if tree_rows_by_role["glow"]:
        row = next(r for r in stack.tree["parts"] if r["name"] == "glow")
        row.update(parent=name, of=name, on="ground")
    if picture is not None:
        stack.tree["picture"] = [int(v) for v in picture]

    raw_comp = stack.composite()
    raw_mae = round(float(np.abs(source_padded[..., :3].astype(np.float32) - raw_comp[..., :3].astype(np.float32)).mean()), 3)
    change = source_padded[..., :3].astype(np.int16) - raw_comp[..., :3].astype(np.int16)
    stack.get(name).extra["carry"] = {"residual": change, "fade_over": {"px": max(2, round(max(source_padded.shape[:2]) * 0.025))}}
    rest = rest_error(stack, source_padded)
    if not rest["ok"]:
        notices.append("rest_error")
    facts.update(
        status="separated",
        rest=rest,
        rest_raw_mae=raw_mae,
        effect_pixels=int(any_visible.sum()),
        cut_sides=cut_sides_shadow,
        extend_shadow_pad=ext_pad if any(ext_pad) else None,
        effects=per_effect,
    )
    return stack, facts

"""Independent W3C Compositing and Blending Level 1 reference compositor.

Written directly from the W3C specification formulas (https://www.w3.org/TR/compositing-1/)
without calling tools/artpipe/compose.py, using full-canvas arrays (rather than ROI windowing)
so any ROI offset, negative-coordinate clip, group-isolation, alpha-premultiplication, gamma
or blend-formula bug in compose.py is caught independently.
"""

from __future__ import annotations

import numpy as np


def iec_srgb_to_linear(u: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def iec_linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def w3c_blend_fn(mode: str, cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """W3C Compositing-1 Section 10.1 separable blend functions B(Cb, Cs)."""
    if mode == "normal":
        return cs
    if mode == "multiply":
        return cb * cs
    if mode == "screen":
        return cb + cs - (cb * cs)
    if mode == "overlay":
        # B(Cb, Cs) = HardLight(Cs, Cb)
        return np.where(cb <= 0.5, 2.0 * cb * cs, 1.0 - 2.0 * (1.0 - cb) * (1.0 - cs))
    if mode == "hard_light":
        return np.where(cs <= 0.5, 2.0 * cb * cs, 1.0 - 2.0 * (1.0 - cb) * (1.0 - cs))
    if mode == "darken":
        return np.minimum(cb, cs)
    if mode == "lighten":
        return np.maximum(cb, cs)
    if mode == "color_dodge":
        out = np.zeros_like(cb)
        m1 = (cb > 0.0) & (cs >= 1.0)
        m2 = (cb > 0.0) & (cs < 1.0)
        out[m1] = 1.0
        out[m2] = np.minimum(1.0, cb[m2] / (1.0 - cs[m2]))
        return out
    if mode == "color_burn":
        out = np.ones_like(cb)
        m0 = (cb < 1.0) & (cs <= 0.0)
        m2 = (cb < 1.0) & (cs > 0.0)
        out[m0] = 0.0
        out[m2] = 1.0 - np.minimum(1.0, (1.0 - cb[m2]) / cs[m2])
        return out
    if mode == "soft_light":
        d = np.where(cb <= 0.25, ((16.0 * cb - 12.0) * cb + 4.0) * cb, np.sqrt(np.maximum(cb, 0.0)))
        return np.where(
            cs <= 0.5,
            cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb),
            cb + (2.0 * cs - 1.0) * (d - cb),
        )
    if mode == "difference":
        return np.abs(cb - cs)
    if mode == "exclusion":
        return cb + cs - 2.0 * cb * cs
    raise ValueError(f"unsupported reference blend mode {mode!r}")


def _place_full_canvas(arr: np.ndarray, x: int, y: int, W: int, H: int) -> np.ndarray:
    """Place (lh, lw, C) onto full (H, W, C) zero-filled canvas by explicit coordinate bounds."""
    lh, lw = arr.shape[:2]
    out = np.zeros((H, W) + arr.shape[2:], dtype=arr.dtype)
    dx0, dy0 = max(0, x), max(0, y)
    dx1, dy1 = min(W, x + lw), min(H, y + lh)
    if dx1 > dx0 and dy1 > dy0:
        sx0, sy0 = dx0 - x, dy0 - y
        out[dy0:dy1, dx0:dx1] = arr[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    return out


def reference_composite(
    layers: list[dict],
    size: tuple[int, int],
    *,
    base_rgba: np.ndarray | None = None,
    background_rgba: tuple[int, int, int, int] = (0, 0, 0, 0),
    protect_mask: np.ndarray | None = None,
    space: str = "srgb",
    alpha: str = "straight",
    output_alpha: str = "straight",
    bits: int = 8,
    keep_base_alpha: bool = False,
) -> np.ndarray:
    """Independent full-canvas W3C reference compositor.

    Each item in `layers` holds:
      - rgba: uint8 or uint16 (lh, lw, 4) array
      - mask: optional float64 [0..1] (lh, lw) array
      - protect: optional float64 [0..1] (lh, lw) or (H, W) array
      - x, y: int placement
      - z: number (default 0)
      - blend: canonical mode name
      - opacity: float in 0..1
      - visible: bool
      - groups: list[str]
      - alpha: optional 'straight' or 'premultiplied'
    """
    W, H = int(size[0]), int(size[1])
    maxv = 65535 if bits == 16 else 255
    dt = np.uint16 if bits == 16 else np.uint8

    init_px = np.empty((H, W, 4), dtype=dt)
    init_px[:] = np.array(background_rgba, dtype=dt)
    if base_rgba is not None:
        b_px = np.asarray(base_rgba, dtype=dt)
        if background_rgba[3] == 0:
            init_px = b_px.copy()
        else:
            # Straight sRGB src-over for base over background
            bg_f = init_px.astype(np.float64) / maxv
            bs_f = b_px.astype(np.float64) / maxv
            ab, as_ = bg_f[..., 3:4], bs_f[..., 3:4]
            ao = as_ + ab * (1.0 - as_)
            co = np.where(ao > 1e-12, (bs_f[..., :3] * as_ + bg_f[..., :3] * ab * (1.0 - as_)) / np.where(ao > 1e-12, ao, 1.0), 0.0)
            init_px = np.concatenate([
                np.floor(np.clip(co, 0.0, 1.0) * maxv + 0.5).astype(dt),
                np.floor(np.clip(ao, 0.0, 1.0) * maxv + 0.5).astype(dt),
            ], axis=-1)
            init_px[init_px[..., 3] == 0, :3] = 0

    work_init = init_px.copy()
    if keep_base_alpha:
        work_init[..., 3] = maxv

    init_f = work_init.astype(np.float64) / maxv
    init_c = iec_srgb_to_linear(init_f[..., :3]) if space == "linear" else init_f[..., :3]
    init_a = init_f[..., 3:4]
    root_cb = init_c * init_a
    root_ab = init_a.copy()

    c_prot = np.zeros((H, W, 1), dtype=np.float64)
    c_prot_exact = np.zeros((H, W), dtype=np.bool_)
    if protect_mask is not None:
        pm = np.asarray(protect_mask, dtype=np.float64)
        c_prot[..., 0] = np.clip(pm, 0.0, 1.0)
        c_prot_exact = pm >= 1.0

    # Sort layers stably by (z, list_index)
    indexed = [(float(L.get("z", 0)), idx, L) for idx, L in enumerate(layers)]
    ordered = [L for _, _, L in sorted(indexed, key=lambda t: (t[0], t[1]))]

    touched = np.zeros((H, W), dtype=np.bool_)

    def _eval_group(depth: int, start: int, cb_in: np.ndarray, ab_in: np.ndarray):
        if depth == 0:
            cb_cur, ab_cur = cb_in, ab_in
        else:
            cb_cur = np.zeros((H, W, 3), dtype=np.float64)
            ab_cur = np.zeros((H, W, 1), dtype=np.float64)

        idx = start
        prefix = list(ordered[start].get("groups", ()))[:depth]
        while idx < len(ordered):
            L = ordered[idx]
            groups = list(L.get("groups", ()))
            if groups[:depth] != prefix:
                break
            if len(groups) > depth:
                g_cb, g_ab, idx = _eval_group(depth + 1, idx, cb_cur, ab_cur)
                # Composite isolated group onto parent with normal src-over, opacity=1
                cb_cur = g_cb + cb_cur * (1.0 - g_ab)
                ab_cur = g_ab + ab_cur * (1.0 - g_ab)
                continue

            vis = bool(L.get("visible", True))
            op = float(L.get("opacity", 1.0))
            if vis and op > 0.0:
                l_rgba = np.asarray(L["rgba"], dtype=np.float64) / maxv
                lh, lw = l_rgba.shape[:2]
                x, y = int(L.get("x", 0)), int(L.get("y", 0))
                l_alpha_mode = L.get("alpha") or alpha

                raw_rgb = l_rgba[..., :3]
                raw_a = l_rgba[..., 3:4]
                if l_alpha_mode == "straight":
                    cs_local = iec_srgb_to_linear(raw_rgb) if space == "linear" else raw_rgb
                    cs_pre_local = cs_local * raw_a
                else:
                    safe = np.where(raw_a > 1e-12, raw_a, 1.0)
                    srgb_un = np.where(raw_a > 1e-12, np.clip(raw_rgb / safe, 0.0, 1.0), 0.0)
                    if space == "srgb":
                        cs_local = srgb_un
                        cs_pre_local = np.minimum(raw_rgb, raw_a)
                    else:
                        cs_local = iec_srgb_to_linear(srgb_un)
                        cs_pre_local = cs_local * raw_a

                weight_local = np.full((lh, lw, 1), op, dtype=np.float64)
                if L.get("mask") is not None:
                    weight_local = weight_local * np.asarray(L["mask"], dtype=np.float64)[..., None]
                if L.get("protect") is not None:
                    lp = np.asarray(L["protect"], dtype=np.float64)
                    if lp.shape == (lh, lw):
                        weight_local = weight_local * (1.0 - lp[..., None])

                cs_full = _place_full_canvas(cs_local, x, y, W, H)
                cs_pre_full = _place_full_canvas(cs_pre_local * weight_local, x, y, W, H)
                as_full = _place_full_canvas(raw_a * weight_local, x, y, W, H)

                if L.get("protect") is not None:
                    lp = np.asarray(L["protect"], dtype=np.float64)
                    if lp.shape == (H, W) and (lh, lw) != (H, W):
                        cs_pre_full = cs_pre_full * (1.0 - lp[..., None])
                        as_full = as_full * (1.0 - lp[..., None])

                cs_pre_full = cs_pre_full * (1.0 - c_prot)
                as_full = as_full * (1.0 - c_prot)
                touched[:] |= (as_full[..., 0] > 0.0)

                mode = L.get("blend", "normal")
                if mode == "add":
                    cb_cur = np.minimum(1.0, cb_cur + cs_pre_full)
                    ab_cur = np.minimum(1.0, ab_cur + as_full)
                else:
                    safe_ab = np.where(ab_cur > 1e-12, ab_cur, 1.0)
                    Cb = np.where(ab_cur > 1e-12, np.clip(cb_cur / safe_ab, 0.0, 1.0), 0.0)
                    B = w3c_blend_fn(mode, Cb, cs_full)
                    cb_cur = (1.0 - ab_cur) * cs_pre_full + (1.0 - as_full) * cb_cur + ab_cur * as_full * B
                    ab_cur = as_full + ab_cur * (1.0 - as_full)

            idx += 1
        return cb_cur, ab_cur, idx

    pos = 0
    while pos < len(ordered):
        root_cb, root_ab, pos = _eval_group(0, pos, root_cb, root_ab)

    ao = np.clip(root_ab, 0.0, 1.0)
    co_pre = np.clip(root_cb, 0.0, 1.0)
    safe_ao = np.where(ao > 1e-12, ao, 1.0)

    if output_alpha == "straight":
        co = np.where(ao > 1e-12, np.clip(co_pre / safe_ao, 0.0, 1.0), 0.0)
        if space == "linear":
            co = iec_linear_to_srgb(co)
        rgb_int = np.floor(np.clip(co, 0.0, 1.0) * maxv + 0.5).astype(dt)
    else:
        if space == "linear":
            co_lin = np.where(ao > 1e-12, np.clip(co_pre / safe_ao, 0.0, 1.0), 0.0)
            co_srgb_pre = iec_linear_to_srgb(co_lin) * ao
        else:
            co_srgb_pre = np.minimum(co_pre, ao)
        rgb_int = np.floor(np.clip(co_srgb_pre, 0.0, 1.0) * maxv + 0.5).astype(dt)

    a_int = np.floor(ao * maxv + 0.5).astype(dt)
    rgb_int = np.where(a_int > 0, rgb_int, 0)
    out = np.concatenate([rgb_int, a_int], axis=-1)

    if output_alpha == "straight" and not np.all(touched):
        out[~touched] = init_px[~touched]
    if keep_base_alpha:
        out[..., 3] = init_px[..., 3]
    if np.any(c_prot_exact):
        out[c_prot_exact] = init_px[c_prot_exact]
    return out

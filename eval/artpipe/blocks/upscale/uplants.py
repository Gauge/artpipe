"""Planted defects for the upscale bench. Each plant takes a clean output and returns the defective one; the
check named in `PLANTS` is the one that must catch it. Strengths run from clearly visible to coarse, so the
catch rate says where each check's limit sits relative to defects a person would reject.

Every plant is deterministic from (kind, index): the same input and index always gives the same defect.
"""
from __future__ import annotations

import cv2
import numpy as np

import umetrics as metrics

# check -> list of (plant name, parameters). 12 per check; the suite spreads them over cases and scales.
PLANTS: dict[str, list[tuple[str, dict]]] = {
    "size_exact": [("crop", {"dx": 1, "dy": 0}), ("crop", {"dx": 0, "dy": 1}), ("crop", {"dx": 1, "dy": 1}),
                   ("crop", {"dx": 2, "dy": 2}), ("pad", {"dx": 1, "dy": 0}), ("pad", {"dx": 0, "dy": 1}),
                   ("pad", {"dx": 2, "dy": 2}), ("resize", {"dx": -1, "dy": -1}), ("resize", {"dx": 1, "dy": 1}),
                   ("resize", {"dx": -2, "dy": 0}), ("resize", {"dx": 0, "dy": 3}), ("crop", {"dx": 4, "dy": 4})],
    "sharpness_ratio": [("blur", {"k": 0.25}), ("blur", {"k": 0.3}), ("blur", {"k": 0.4}), ("blur", {"k": 0.5}),
                        ("blur", {"k": 0.7}), ("blur", {"k": 1.0}), ("blur", {"k": 1.5}), ("halfres", {"f": 0.7}),
                        ("halfres", {"f": 0.5}), ("halfres", {"f": 0.35}), ("box", {"k": 0.5}), ("box", {"k": 1.0})],
    # Unsharp masks that draw a visible halo (amount 2 and up). Milder sharpening (amount 1 to 1.5) leaves overshoot
    # no larger than Lanczos's own ringing on the same edges, so no check can tell it from the baseline.
    "halo_excess": [("unsharp", {"amount": 2.0, "k": 0.5}), ("unsharp", {"amount": 2.0, "k": 0.7}),
                    ("unsharp", {"amount": 3.0, "k": 0.5}), ("unsharp", {"amount": 2.5, "k": 1.0}),
                    ("unsharp", {"amount": 3.0, "k": 1.0}), ("unsharp", {"amount": 4.0, "k": 0.7}),
                    ("unsharp", {"amount": 2.5, "k": 1.5}), ("unsharp", {"amount": 5.0, "k": 0.5}),
                    ("unsharp", {"amount": 3.5, "k": 1.2}), ("unsharp", {"amount": 6.0, "k": 1.0}),
                    ("unsharp", {"amount": 4.0, "k": 2.0}), ("unsharp", {"amount": 3.0, "k": 0.7})],
    "fidelity_loss": [("swap", {"strength": 0.6, "shift": 5}), ("swap", {"strength": 0.8, "shift": 7}),
                      ("swap", {"strength": 1.0, "shift": 5}), ("swap", {"strength": 1.0, "shift": 11}),
                      ("swap", {"strength": 0.6, "shift": 11}), ("swap", {"strength": 0.8, "shift": 3}),
                      ("warp", {"amp": 1.5}), ("warp", {"amp": 1.8}), ("warp", {"amp": 2.0}), ("warp", {"amp": 2.5}),
                      ("warp", {"amp": 3.0}), ("warp", {"amp": 3.5})],
    "tile_seam": [("tiles", {"t": 192, "d": 4}), ("tiles", {"t": 128, "d": 5}), ("tiles", {"t": 192, "d": -6}),
                  ("tiles", {"t": 256, "d": 6}), ("tiles", {"t": 128, "d": 8}), ("tiles", {"t": 192, "d": 10}),
                  ("tiles", {"t": 160, "d": -8}), ("tiles", {"t": 256, "d": 12}), ("tiles", {"t": 96, "d": 6}),
                  ("tiles", {"t": 128, "d": -10}), ("tiles", {"t": 192, "d": 16}), ("tiles", {"t": 224, "d": -12})],
    "blockiness": [("cells", {"p": 0.15, "src": "lr"}), ("cells", {"p": 0.25, "src": "lr"}),
                   ("cells", {"p": 0.4, "src": "lr"}), ("cells", {"p": 0.6, "src": "lr"}),
                   ("cells", {"p": 0.8, "src": "lr"}), ("cells", {"p": 1.0, "src": "lr"}),
                   ("cells", {"p": 0.15, "src": "down"}), ("cells", {"p": 0.25, "src": "down"}),
                   ("cells", {"p": 0.4, "src": "down"}), ("cells", {"p": 0.6, "src": "down"}),
                   ("cells", {"p": 0.8, "src": "down"}), ("cells", {"p": 1.0, "src": "down"})],
    "colour_shift": [("offset", {"v": (6, 0, 0)}), ("offset", {"v": (0, 8, 0)}), ("offset", {"v": (0, 0, 10)}),
                     ("offset", {"v": (-8, -8, -8)}), ("offset", {"v": (12, 12, 12)}), ("gain", {"g": (1.05, 1.0, 1.0)}),
                     ("gain", {"g": (1.0, 0.94, 1.0)}), ("gain", {"g": (0.9, 1.0, 1.1)}), ("gamma", {"g": 0.85}),
                     ("gamma", {"g": 1.2}), ("offset", {"v": (16, -10, 0)}), ("gain", {"g": (1.12, 1.12, 0.9)})],
    "content_drift": [("shift", {"n": 1, "ax": 1}), ("shift", {"n": 2, "ax": 0}), ("shift", {"n": 3, "ax": 1}),
                      ("patch", {"size": 24, "dy": 1.0}), ("patch", {"size": 32, "dy": 1.0}),
                      ("patch", {"size": 40, "dy": -1.0}), ("patch", {"size": 28, "dy": -1.0}),
                      ("warp", {"size": 40, "amp": 3.0}), ("warp", {"size": 48, "amp": 4.0}),
                      ("warp", {"size": 36, "amp": 5.0}), ("patch", {"size": 48, "dy": 1.0}),
                      ("shift", {"n": 4, "ax": 0})],
    "flat_noise": [("noise", {"sd": 3.0}), ("noise", {"sd": 4.0}), ("noise", {"sd": 5.0}), ("noise", {"sd": 6.0}),
                   ("noise", {"sd": 8.0}), ("noise", {"sd": 10.0}), ("texture", {"amp": 4.0}),
                   ("texture", {"amp": 6.0}), ("texture", {"amp": 8.0}), ("texture", {"amp": 12.0}),
                   ("grain", {"sd": 5.0}), ("grain", {"sd": 8.0})],
    "alpha_error": [("blur", {"k": 0.7}), ("blur", {"k": 1.0}), ("blur", {"k": 1.5}), ("threshold", {"t": 128}),
                    ("dilate", {"k": 1.0}), ("erode", {"k": 1.0}), ("dilate", {"k": 1.5}), ("erode", {"k": 2.0}),
                    ("quantise", {"n": 3}), ("opaque", {}), ("blur", {"k": 2.0}), ("threshold", {"t": 64})],
    "alpha_shift": [("shift", {"dx": 2, "dy": 0}), ("shift", {"dx": 0, "dy": 2}), ("shift", {"dx": 2, "dy": 2}),
                    ("shift", {"dx": 3, "dy": 0}), ("shift", {"dx": 0, "dy": 3}), ("shift", {"dx": -3, "dy": 1}),
                    ("shift", {"dx": 4, "dy": 0}), ("shift", {"dx": 0, "dy": -4}), ("shift", {"dx": 5, "dy": 3}),
                    ("shift", {"dx": -2, "dy": -2}), ("shift", {"dx": 6, "dy": 0}), ("shift", {"dx": 0, "dy": 5})],
    "hidden_leak": [("straight", {"filt": "lanczos"}), ("straight", {"filt": "cubic"}), ("straight", {"filt": "linear"}),
                    ("straight", {"filt": "lanczos"}), ("straight", {"filt": "cubic"}), ("straight", {"filt": "linear"}),
                    ("straight", {"filt": "lanczos"}), ("straight", {"filt": "cubic"}), ("straight", {"filt": "linear"}),
                    ("straight", {"filt": "lanczos"}), ("straight", {"filt": "cubic"}), ("straight", {"filt": "linear"})],
    "edge_smear": [("resample", {"filt": "lanczos"}), ("resample", {"filt": "cubic"}), ("resample", {"filt": "linear"}),
                   ("blur", {"k": 0.15}), ("blur", {"k": 0.25}), ("blur", {"k": 0.4}), ("blur", {"k": 0.6}),
                   ("resample", {"filt": "area_up"}), ("blur", {"k": 0.1}), ("blur", {"k": 0.8}),
                   ("sparkle", {"share": 0.02}), ("sparkle", {"share": 0.06})],
    "palette_new_share": [("jitter", {"v": 1}), ("jitter", {"v": 2}), ("jitter", {"v": 3}), ("jitter", {"v": 5}),
                          ("jitter", {"v": 8}), ("tint", {"v": (2, 0, 0)}), ("tint", {"v": (0, 3, 0)}),
                          ("tint", {"v": (0, 0, 5)}), ("tint", {"v": (-4, -4, -4)}), ("jitter", {"v": 12}),
                          ("tint", {"v": (6, 6, 6)}), ("jitter", {"v": 20})],
}
# Checks that need an alpha channel, a flat region, or pixel-art cells to apply at all.
NEEDS = {"alpha_error": "alpha", "alpha_shift": "alpha", "hidden_leak": "alpha_zero", "flat_noise": "flat",
         "edge_smear": "sprite", "palette_new_share": "sprite", "tile_seam": "opaque", "sharpness_ratio": "photo",
         "halo_excess": "photo", "fidelity_loss": "photo", "blockiness": "photo"}


def _rng(seed):
    return np.random.default_rng(seed)


def _clip(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def _with_rgb(out, rgb):
    r = out.copy()
    r[..., :3] = _clip(rgb)
    return r


def _blur_rgba(out, sigma):
    return metrics.unpremult(cv2.GaussianBlur(metrics.premult(out), (0, 0), sigma))


def apply(check, name, params, out, lr, s, seed, extra=None):
    """-> (planted RGBA uint8, meta). `out` is the clean output (H, W, 4)."""
    rng = _rng(seed)
    H, W = out.shape[:2]
    f = out.astype(np.float32)
    if check == "size_exact":
        dx, dy = params["dx"], params["dy"]
        if name == "crop":
            return out[: H - dy, : W - dx].copy(), {}
        if name == "pad":
            return np.pad(out, ((0, dy), (0, dx), (0, 0)), mode="edge"), {}
        return cv2.resize(out, (W + dx, H + dy), interpolation=cv2.INTER_LINEAR), {}
    if check == "sharpness_ratio":
        if name == "blur":
            return _blur_rgba(out, params["k"] * s), {}
        if name == "box":
            k = max(2, int(round(params["k"] * s)) | 1)
            return metrics.unpremult(cv2.blur(metrics.premult(out), (k, k))), {}
        small = cv2.resize(out, (max(2, int(W * params["f"])), max(2, int(H * params["f"]))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR), {}
    if check == "fidelity_loss":
        rgb = f[..., :3]
        if name == "warp":
            field = cv2.GaussianBlur(rng.normal(0, 1, (2, H, W)).astype(np.float32).transpose(1, 2, 0), (0, 0), 10)
            field = field / max(float(field.std()), 1e-6) * params["amp"]
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            warped = cv2.remap(out, xx + field[..., 0], yy + field[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            return warped, {}
        low = cv2.GaussianBlur(rgb, (0, 0), 1.5 * s)
        shift = params.get("shift", 7) * s
        detail = np.roll(rgb - low, (shift, shift * 2 // 3 + 1), (0, 1))
        keep = (1.0 - params["strength"]) * (rgb - low)
        return _with_rgb(out, low + keep + params["strength"] * detail), {}
    if check == "halo_excess":
        k, amount = params["k"] * s, params["amount"]
        blur = cv2.GaussianBlur(f[..., :3], (0, 0), k)
        return _with_rgb(out, f[..., :3] + amount * (f[..., :3] - blur)), {}
    if check == "blockiness":
        h, w = lr.shape[:2]
        src = lr if params["src"] == "lr" else metrics.area_down(out, s)
        near = np.repeat(np.repeat(src, s, 0), s, 1)
        cells = (rng.random((h, w)) < params["p"])
        mask = np.repeat(np.repeat(cells, s, 0), s, 1)[..., None]
        return np.where(mask, near, out), {}
    if check == "tile_seam":
        t, d = min(params["t"], min(H, W) // 2), params["d"]
        off = np.zeros((H, W), np.float32)
        gy, gx = (np.arange(H) // t)[:, None], (np.arange(W) // t)[None, :]
        sign = np.where((gy + gx) % 2 == 1, 1.0, 0.0)
        off = sign * d
        lines = (list(range(t, W, t)), list(range(t, H, t)))
        return _with_rgb(out, f[..., :3] + off[..., None]), {"lines": lines}
    if check == "colour_shift":
        if name == "offset":
            return _with_rgb(out, f[..., :3] + np.array(params["v"], np.float32)), {}
        if name == "gain":
            return _with_rgb(out, f[..., :3] * np.array(params["g"], np.float32)), {}
        return _with_rgb(out, 255.0 * (f[..., :3] / 255.0) ** params["g"]), {}
    if check == "content_drift":
        if name == "shift":
            n = params["n"] * s
            return np.roll(out, n, axis=params["ax"]), {}
        size = params["size"] * s
        size = min(size, H // 2, W // 2)
        g = cv2.GaussianBlur(luma_edges(out), (0, 0), size / 4)
        y0, x0 = np.unravel_index(int(np.argmax(g)), g.shape)
        y0 = int(np.clip(y0 - size // 2, 0, H - size))
        x0 = int(np.clip(x0 - size // 2, 0, W - size))
        res = out.copy()
        if name == "patch":
            sy = int(np.clip(y0 + params["dy"] * size, 0, H - size))
            sx = int(np.clip(x0 + size, 0, W - size)) if x0 + 2 * size <= W else max(0, x0 - size)
            res[y0:y0 + size, x0:x0 + size, :3] = out[sy:sy + size, sx:sx + size, :3][::-1]
            return res, {}
        amp = params["amp"] * s
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        mx = (xx + amp * np.sin(yy / size * 6.2832)).astype(np.float32)
        my = (yy + amp * np.cos(xx / size * 6.2832)).astype(np.float32)
        patch = cv2.remap(out[y0:y0 + size, x0:x0 + size], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        res[y0:y0 + size, x0:x0 + size] = patch
        return res, {}
    if check == "flat_noise":
        m = metrics.flat_mask(lr)
        big = np.repeat(np.repeat(m, s, 0), s, 1)
        if name == "noise":
            n = cv2.GaussianBlur(rng.normal(0, params["sd"], (H, W)).astype(np.float32), (0, 0), 0.8) * 1.6
        elif name == "grain":
            n = rng.normal(0, params["sd"], (H, W)).astype(np.float32)
        else:
            n = _value_noise(rng, H, W, params["amp"])
        return _with_rgb(out, f[..., :3] + (n * big)[..., None]), {}
    if check == "alpha_error":
        a = out[..., 3].astype(np.float32)
        if name == "blur":
            a = cv2.GaussianBlur(a, (0, 0), params["k"] * s)
        elif name == "threshold":
            a = np.where(a >= params["t"], 255.0, 0.0)
        elif name in ("dilate", "erode"):
            k = max(1, int(round(params["k"] * s)))
            kern = np.ones((2 * k + 1, 2 * k + 1), np.uint8)
            a = (cv2.dilate if name == "dilate" else cv2.erode)(a.astype(np.uint8), kern).astype(np.float32)
        elif name == "quantise":
            a = np.floor(a / 256.0 * params["n"]) * (255.0 / (params["n"] - 1))
        else:
            a = np.full_like(a, 255.0)
        res = out.copy()
        res[..., 3] = _clip(a)
        return res, {}
    if check == "alpha_shift":
        res = out.copy()
        res[..., 3] = _translate(out[..., 3], params["dx"], params["dy"])
        return res, {}
    if check == "hidden_leak":
        interp = {"lanczos": cv2.INTER_LANCZOS4, "cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR}[params["filt"]]
        lr_other = extra["lr_other"]
        # Straight (non-premultiplied) resampling lets colour under alpha 0 bleed into the edge.
        return cv2.resize(lr, (W, H), interpolation=interp), {"other": cv2.resize(lr_other, (W, H), interpolation=interp)}
    if check == "edge_smear":
        if name == "resample":
            h, w = lr.shape[:2]
            if params["filt"] == "area_up":
                small = cv2.resize(lr, (w // 2 or 1, h // 2 or 1), interpolation=cv2.INTER_AREA)
                return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR), {}
            interp = {"lanczos": cv2.INTER_LANCZOS4, "cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR}[params["filt"]]
            return cv2.resize(lr, (W, H), interpolation=interp), {}
        if name == "blur":
            return _blur_rgba(out, params["k"] * s), {}
        res = out.copy()
        m = (rng.random((H, W)) < params["share"]) & (out[..., 3] > 0)
        res[..., :3][m] = _clip(res[..., :3][m].astype(np.float32) + rng.integers(-60, 61, (int(m.sum()), 3)))
        return res, {}
    if check == "palette_new_share":
        h, w = lr.shape[:2]
        if name == "jitter":
            v = rng.integers(-params["v"], params["v"] + 1, (h, w, 3)).astype(np.float32)
            v[v == 0] = params["v"]
            big = np.repeat(np.repeat(v, s, 0), s, 1)
            return _with_rgb(out, f[..., :3] + big), {}
        return _with_rgb(out, f[..., :3] + np.array(params["v"], np.float32)), {}
    raise KeyError(check)


def luma_edges(out):
    y = metrics.luma(out)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1)
    return np.sqrt(gx * gx + gy * gy)


def _value_noise(rng, H, W, amp):
    """Smooth multi-scale texture of the given amplitude (levels)."""
    acc = np.zeros((H, W), np.float32)
    for cell, w in ((4, 0.5), (8, 0.3), (16, 0.2)):
        grid = rng.normal(0, 1, (H // cell + 2, W // cell + 2)).astype(np.float32)
        acc += w * cv2.resize(grid, (W + 2 * cell, H + 2 * cell), interpolation=cv2.INTER_CUBIC)[:H, :W]
    return acc / max(acc.std(), 1e-6) * amp


def _translate(a, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(a, m, (a.shape[1], a.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)

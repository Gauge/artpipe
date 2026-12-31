"""Procedural 2D drawings, SVG vector shapes, shutter-integrated motion blur and CC-BY PSD extractors.

Every builder returns `(fg_rgb, alpha)` as uint8 arrays `(H, W, 3)` and `(H, W)` representing exact
unmixed straight foreground colour and exact opacity in `0..255`. No cutout model is ever used.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))


def _u8(x) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def bleed_rgb(fg_rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Extend nearest alpha > 0 foreground RGB across all alpha == 0 pixels (alpha untouched)."""
    out = np.array(fg_rgb, dtype=np.uint8, copy=True)
    known = alpha > 0
    if not known.any() or known.all():
        return out
    _, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
    out[~known] = out[iy[~known], ix[~known]]
    return out


def trim_and_clean(fg_rgb: np.ndarray, alpha: np.ndarray, *, min_island: int = 16,
                   pad: int = 4, grid: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Prune stray disconnected micro-specks < min_island px, trim to alpha > 0 with margin, bleed RGB."""
    a = np.array(alpha, dtype=np.uint8, copy=True)
    fg = np.array(fg_rgb, dtype=np.uint8, copy=True)
    labels, n = ndimage.label(a > 0, structure=np.ones((3, 3), bool))
    if n > 1 and min_island > 1:
        sizes = np.bincount(labels.ravel())
        drop = (sizes[labels] < min_island) & (labels > 0)
        if not np.all(drop[a > 0]):
            a[drop] = 0
    ys, xs = np.nonzero(a > 0)
    if not len(xs):
        raise ValueError("element alpha is empty")
    h, w = a.shape
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    if grid > 1:
        x0 = (x0 // grid) * grid
        y0 = (y0 // grid) * grid
        x1 = min(w, ((x1 + grid - 1) // grid) * grid)
        y1 = min(h, ((y1 + grid - 1) // grid) * grid)
    fg_c = bleed_rgb(fg[y0:y1, x0:x1], a[y0:y1, x0:x1])
    return fg_c, a[y0:y1, x0:x1]


def fbm_noise(h: int, w: int, rng: np.random.Generator, *, octaves: int = 5, base_scale: int = 48) -> np.ndarray:
    """Smooth multi-octave value noise in [0, 1]."""
    acc = np.zeros((h, w), dtype=np.float64)
    amp = 1.0
    total = 0.0
    for oc in range(octaves):
        sc = max(2, base_scale // (2 ** oc))
        gh, gw = max(3, h // sc + 3), max(3, w // sc + 3)
        small = rng.random((gh, gw))
        big = ndimage.zoom(small, (h / (gh - 1), w / (gw - 1)), order=3)[:h, :w]
        acc += amp * np.clip(big, 0.0, 1.0)
        total += amp
        amp *= 0.52
    out = acc / max(total, 1e-9)
    lo, hi = float(out.min()), float(out.max())
    return (out - lo) / max(hi - lo, 1e-9)


def curl_warp(yy: np.ndarray, xx: np.ndarray, rng: np.random.Generator, strength: float = 28.0) -> tuple[np.ndarray, np.ndarray]:
    """Divergence-free 2D curl-noise coordinate warp for billowing smoke and wisps."""
    h, w = yy.shape
    psi = fbm_noise(h, w, rng, octaves=4, base_scale=64)
    gy, gx = np.gradient(psi)
    scale = strength / max(float(np.hypot(gx, gy).mean()), 1e-5) * 0.35
    wy = np.clip(yy + gx * scale, 0, h - 1)
    wx = np.clip(xx - gy * scale, 0, w - 1)
    return wy, wx


def over_premult_float(layers_f: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 straight-alpha over-compositing of `(rgb_0_255, alpha_0_1)` onto vacuum -> `(fg_u8, a_u8)`."""
    h, w = layers_f[0][1].shape
    c_pre = np.zeros((h, w, 3), dtype=np.float64)
    a_acc = np.zeros((h, w), dtype=np.float64)
    for rgb, a in layers_f:
        a_c = np.clip(a, 0.0, 1.0)
        c_pre = np.clip(rgb, 0.0, 255.0) * a_c[..., None] + c_pre * (1.0 - a_c[..., None])
        a_acc = a_c + a_acc * (1.0 - a_c)
    fg = np.where(a_acc[..., None] > 1e-6, c_pre / np.maximum(a_acc[..., None], 1e-6), 0.0)
    a_u8 = _u8(a_acc * 255.0)
    fg_u8 = bleed_rgb(_u8(fg), a_u8)
    return fg_u8, a_u8


def render_svg_straight(svg_text: str, width: int, height: int, *, assets_home: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise an SVG with resvg_py over transparent vacuum and unpremultiply to exact straight RGBA."""
    resvg_mod = None
    candidates = []
    if assets_home:
        candidates.append(Path(assets_home) / "packages/resvg-py-0.5.0")
    candidates.append(ROOT / "packages/resvg-py-0.5.0")
    for cand in candidates:
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    try:
        import resvg_py as resvg_mod
    except ImportError:
        resvg_mod = None

    if resvg_mod is not None:
        png_bytes = resvg_mod.svg_to_bytes(svg_string=svg_text, width=width, height=height)
        with Image.open(io.BytesIO(png_bytes)) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        fg = bleed_rgb(rgba[..., :3], rgba[..., 3])
        return fg, rgba[..., 3].copy()

    # Fallback should never be hit when resvg-py is staged, but keeps unit tests portable.
    raise RuntimeError("resvg_py is required for SVG vector rasterisation")


def supersample_canvas(w: int, h: int, ss: int, draw_fn) -> tuple[np.ndarray, np.ndarray]:
    """Draw on a `(w*ss, h*ss)` premultiplied buffer and box-filter to exact `(fg_u8, alpha_u8)`."""
    rgba_hi = draw_fn(w * ss, h * ss, ss)  # (H*ss, W*ss, 4) uint8 straight
    a_hi = rgba_hi[..., 3:4].astype(np.float64) / 255.0
    pm_hi = np.concatenate([rgba_hi[..., :3].astype(np.float64) * a_hi, a_hi], axis=-1)
    pm = pm_hi.reshape(h, ss, w, ss, 4).mean(axis=(1, 3))
    a = np.clip(pm[..., 3], 0.0, 1.0)
    fg = np.where(a[..., None] > 1e-6, pm[..., :3] / np.maximum(a[..., None], 1e-6), 0.0)
    a_u8 = _u8(a * 255.0)
    return bleed_rgb(_u8(fg), a_u8), a_u8


def bezier_points(p0, p1, p2, p3, n: int = 96) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    u = 1.0 - t
    return (u ** 3) * np.asarray(p0) + 3 * (u ** 2) * t * np.asarray(p1) + 3 * u * (t ** 2) * np.asarray(p2) + (t ** 3) * np.asarray(p3)


def draw_tapered_strand(c_pre: np.ndarray, a_acc: np.ndarray, pts: np.ndarray,
                        r_start: float, r_end: float, col_start, col_end, *, opacity: float = 1.0):
    """Anti-aliased subpixel tapered strand accumulated in float64 premultiplied space."""
    h, w = a_acc.shape
    n = len(pts)
    ts = np.linspace(0.0, 1.0, n)
    radii = r_start * (1.0 - ts) + r_end * ts
    cols = np.asarray(col_start, float)[None, :] * (1.0 - ts[:, None]) + np.asarray(col_end, float)[None, :] * ts[:, None]
    pad = int(math.ceil(max(r_start, r_end) + 2.0))
    x0 = max(0, int(math.floor(pts[:, 0].min())) - pad)
    x1 = min(w, int(math.ceil(pts[:, 0].max())) + pad + 1)
    y0 = max(0, int(math.floor(pts[:, 1].min())) - pad)
    y1 = min(h, int(math.ceil(pts[:, 1].max())) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    # Distance to polyline segments
    best_cov = np.zeros((y1 - y0, x1 - x0), dtype=np.float64)
    best_t = np.zeros((y1 - y0, x1 - x0), dtype=np.float64)
    step = max(1, n // 36)
    idxs = list(range(0, n - 1, step))
    if idxs[-1] != n - 2:
        idxs.append(n - 2)
    for idx in idxs:
        j = min(n - 1, idx + step)
        ax, ay = pts[idx]
        bx, by = pts[j]
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy + 1e-9
        u = np.clip(((xx - ax) * dx + (yy - ay) * dy) / denom, 0.0, 1.0)
        dist = np.hypot(xx - (ax + u * dx), yy - (ay + u * dy))
        t_seg = (idx + u * (j - idx)) / max(n - 1, 1)
        rad = r_start * (1.0 - t_seg) + r_end * t_seg
        cov = np.clip(rad + 0.5 - dist, 0.0, 1.0) * opacity
        upd = cov > best_cov
        best_cov = np.where(upd, cov, best_cov)
        best_t = np.where(upd, t_seg, best_t)
    if not np.any(best_cov > 1e-4):
        return
    col = (np.asarray(col_start, float)[None, None, :] * (1.0 - best_t[..., None])
           + np.asarray(col_end, float)[None, None, :] * best_t[..., None])
    c_roi = c_pre[y0:y1, x0:x1]
    a_roi = a_acc[y0:y1, x0:x1]
    c_pre[y0:y1, x0:x1] = col * best_cov[..., None] + c_roi * (1.0 - best_cov[..., None])
    a_acc[y0:y1, x0:x1] = best_cov + a_roi * (1.0 - best_cov)


# ---------------------------------------------------------------- 1. HAIR & FUR

def build_hair_lock(seed: int, style: str) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h, w = 380, 320
    c_pre = np.zeros((h, w, 3), dtype=np.float64)
    a_acc = np.zeros((h, w), dtype=np.float64)

    palettes = {
        "cel_anime": ((52, 66, 138), (94, 122, 212), (210, 230, 255)),
        "painterly": ((74, 42, 24), (158, 96, 52), (232, 186, 128)),
        "line_art": ((28, 25, 30), (54, 48, 56), (242, 238, 230)),
    }
    dark, mid, hi = palettes.get(style, palettes["cel_anime"])

    # Dense inner hair mass so the lock has an authentic opaque crown and separates into fine tips & gaps
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    crown = np.clip(1.0 - np.hypot((xx - 158) / 56.0, (yy - 82) / 52.0), 0.0, 1.0)
    crown_a = np.clip(crown * 3.2, 0.0, 1.0)
    if style == "line_art":
        base_col = np.full((h, w, 3), hi, dtype=np.float64)
    else:
        sheen = np.exp(-((yy - 118 + 12 * np.sin(xx / 18.0)) / 16.0) ** 2)
        base_col = np.asarray(mid)[None, None, :] * (0.78 + 0.22 * (1.0 - yy / h)[..., None])
        if style == "cel_anime":
            base_col = np.where((sheen > 0.55)[..., None], np.asarray(hi)[None, None, :], base_col)
        else:
            base_col = base_col * (1.0 - 0.35 * sheen[..., None]) + np.asarray(hi)[None, None, :] * (0.35 * sheen[..., None])
    c_pre = base_col * crown_a[..., None]
    a_acc = crown_a.copy()

    n_strands = 190 if style != "line_art" else 145
    for i in range(n_strands):
        frac = i / max(1, n_strands - 1)
        sx = 112 + frac * 94 + rng.normal(0, 3.0)
        sy = 54 + abs(frac - 0.5) * 34 + rng.normal(0, 3.0)
        wave = math.sin(frac * 6.2 + seed) * 34.0 + rng.normal(0, 14.0)
        ex = 76 + frac * 168 + wave * 0.8 + rng.normal(0, 12.0)
        ey = 275 + rng.uniform(-35, 78) - abs(frac - 0.5) * 42
        p0 = (sx, sy)
        p1 = (sx - 24 + wave * 0.5, sy + (ey - sy) * 0.33)
        p2 = (ex + wave * 0.5, sy + (ey - sy) * 0.68)
        p3 = (ex, min(h - 8, ey))
        pts = bezier_points(p0, p1, p2, p3, 64)
        flyaway = i >= int(n_strands * 0.76)
        r0 = rng.uniform(0.8, 1.6) if flyaway else rng.uniform(1.8, 3.6)
        r1 = rng.uniform(0.18, 0.45) if flyaway else rng.uniform(0.28, 0.68)
        if style == "line_art":
            cs = dark if (i % 3 != 0 or flyaway) else hi
            ce = dark
        else:
            mix = rng.uniform(0.15, 0.92)
            cs = np.asarray(dark) * (1 - mix) + np.asarray(mid) * mix
            if not flyaway and rng.random() < 0.24:
                cs = np.asarray(mid) * 0.45 + np.asarray(hi) * 0.55
            ce = np.asarray(dark) * 0.6 + np.asarray(mid) * 0.4
        op = rng.uniform(0.55, 0.92) if flyaway else 1.0
        draw_tapered_strand(c_pre, a_acc, pts, r0, r1, cs, ce, opacity=op)

    if style == "cel_anime":
        # Crisp cel specular band across the mid-locks
        yy_s = 148 + 14 * np.sin((xx - 90) / 26.0)
        band = (np.abs(yy - yy_s) < 7.5) & (a_acc > 0.65) & (((xx.astype(int) // 9) % 3) != 1)
        c_pre[band] = np.asarray(hi, float) * a_acc[band, None]

    fg = np.where(a_acc[..., None] > 1e-6, c_pre / np.maximum(a_acc[..., None], 1e-6), 0.0)
    a_u8 = _u8(a_acc * 255.0)
    return trim_and_clean(_u8(fg), a_u8)


def build_fur_tail(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Painterly animal fox/wolf tail tuft with layered undercoat and hundreds of fine guard hairs."""
    rng = np.random.default_rng(seed)
    h, w = 360, 360
    c_pre = np.zeros((h, w, 3), dtype=np.float64)
    a_acc = np.zeros((h, w), dtype=np.float64)

    spine = bezier_points((78, 292), (112, 165), (210, 96), (294, 72), 80)
    # Soft undercoat core along spine
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    d_min = np.full((h, w), 1e9, dtype=np.float64)
    s_best = np.zeros((h, w), dtype=np.float64)
    for k in range(0, len(spine), 2):
        s = k / (len(spine) - 1)
        rad = 18.0 + 38.0 * math.sin(math.pi * (0.12 + 0.78 * s))
        d = np.hypot(xx - spine[k, 0], yy - spine[k, 1]) / rad
        upd = d < d_min
        d_min = np.where(upd, d, d_min)
        s_best = np.where(upd, s, s_best)
    under_a = np.clip((1.02 - d_min) * 2.4, 0.0, 1.0)
    noise = fbm_noise(h, w, rng, octaves=4, base_scale=24)
    tip_cream = np.clip((s_best - 0.66) / 0.22 + (noise - 0.5) * 0.25, 0.0, 1.0)
    rust = np.array([172.0, 88.0, 38.0])
    cream = np.array([242.0, 232.0, 214.0])
    col_u = (rust[None, None, :] * (1.0 - tip_cream[..., None]) + cream[None, None, :] * tip_cream[..., None]) * (0.76 + 0.34 * noise[..., None])
    c_pre = col_u * under_a[..., None]
    a_acc = under_a.copy()

    # 420 radially fanned guard hairs sprouting along the tail spine
    for i in range(420):
        s = rng.uniform(0.03, 0.98)
        idx = min(len(spine) - 2, int(s * (len(spine) - 2)))
        base = spine[idx]
        tang = spine[idx + 1] - spine[idx]
        tang = tang / max(float(np.hypot(*tang)), 1e-6)
        norm = np.array([-tang[1], tang[0]])
        side = 1.0 if (i % 2 == 0) else -1.0
        spread = 16.0 + 42.0 * math.sin(math.pi * (0.12 + 0.78 * s))
        root = base + norm * side * rng.uniform(0.15, 0.85) * spread
        out_dir = tang * rng.uniform(0.45, 1.1) + norm * side * rng.uniform(0.45, 1.15)
        out_dir /= max(float(np.hypot(*out_dir)), 1e-6)
        length = rng.uniform(24.0, 56.0) * (0.65 + 0.55 * math.sin(math.pi * s))
        mid_pt = root + out_dir * (length * 0.55) + norm * side * rng.uniform(-5, 9)
        tip_pt = root + out_dir * length + tang * rng.uniform(4, 14)
        pts = bezier_points(root, (root + mid_pt) * 0.5, mid_pt, tip_pt, 24)
        is_tip = s > 0.68
        c0 = cream * rng.uniform(0.82, 1.02) if is_tip else rust * rng.uniform(0.55, 1.18)
        c1 = cream * rng.uniform(0.9, 1.05) if is_tip else (rust * 0.5 + np.array([62.0, 32.0, 18.0]) * 0.5)
        draw_tapered_strand(c_pre, a_acc, pts, rng.uniform(1.1, 2.2), rng.uniform(0.18, 0.42), c0, c1,
                            opacity=rng.uniform(0.68, 0.98))

    fg = np.where(a_acc[..., None] > 1e-6, c_pre / np.maximum(a_acc[..., None], 1e-6), 0.0)
    return trim_and_clean(_u8(fg), _u8(a_acc * 255.0))


# ---------------------------------------------------------------- 2. THIN STEMS & WIRES

def build_botanical_stems(seed: int, style: str) -> tuple[np.ndarray, np.ndarray]:
    """Maidenhair fern frond or winter berry twigs with subpixel stems, petioles, and leaves/berries."""
    rng = np.random.default_rng(seed)
    h, w = 380, 340
    c_pre = np.zeros((h, w, 3), dtype=np.float64)
    a_acc = np.zeros((h, w), dtype=np.float64)

    rachis = bezier_points((72, 344), (118, 240), (176, 138), (264, 48), 90)
    stem_col = (34, 30, 32) if style == "line_art" else ((68, 46, 32) if style == "painterly" else (46, 94, 52))
    tip_col = (34, 30, 32) if style == "line_art" else ((112, 78, 52) if style == "painterly" else (88, 152, 74))
    draw_tapered_strand(c_pre, a_acc, rachis, 2.8, 0.75, stem_col, tip_col)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    n_pinnae = 18
    for i in range(n_pinnae):
        s = 0.10 + 0.84 * (i / (n_pinnae - 1))
        idx = min(len(rachis) - 2, int(s * (len(rachis) - 2)))
        base = rachis[idx]
        tang = rachis[idx + 1] - rachis[idx]
        tang /= max(float(np.hypot(*tang)), 1e-6)
        norm = np.array([-tang[1], tang[0]])
        side = 1.0 if i % 2 == 0 else -1.0
        arm_len = (78.0 * (1.0 - 0.62 * s)) * rng.uniform(0.85, 1.15)
        end = base + (tang * 0.45 + norm * side * 0.88) * arm_len
        ctrl = (base + end) * 0.5 + norm * side * rng.uniform(4, 14)
        pinna = bezier_points(base, ctrl, (ctrl + end) * 0.5, end, 32)
        draw_tapered_strand(c_pre, a_acc, pinna, 1.45, 0.45, stem_col, tip_col)

        # Fine capillary petiolules + leaflets or berries
        for k in (0.38, 0.68, 0.96):
            p_idx = min(len(pinna) - 1, int(k * (len(pinna) - 1)))
            pb = pinna[p_idx]
            twig_end = pb + np.array([side * rng.uniform(8, 16), rng.uniform(-14, 10)])
            twig = bezier_points(pb, (pb + twig_end) * 0.5, twig_end, twig_end, 12)
            draw_tapered_strand(c_pre, a_acc, twig, 0.85, 0.42, stem_col, tip_col)
            cx, cy = twig_end
            rad = rng.uniform(5.2, 8.8) * (1.0 - 0.3 * s)
            x0, x1 = max(0, int(cx - rad - 3)), min(w, int(cx + rad + 4))
            y0, y1 = max(0, int(cy - rad - 3)), min(h, int(cy + rad + 4))
            if x1 <= x0 or y1 <= y0:
                continue
            ly, lx = yy[y0:y1, x0:x1], xx[y0:y1, x0:x1]
            if style == "painterly":
                # Painted crimson winter berry with highlight
                d = np.hypot(lx - cx, ly - cy)
                cov = np.clip(rad + 0.5 - d, 0.0, 1.0)
                spec = np.exp(-((lx - (cx - rad * 0.32)) ** 2 + (ly - (cy - rad * 0.32)) ** 2) / max(1.5, rad * 0.35))
                bcol = np.array([178.0, 38.0, 48.0])[None, None, :] * (0.72 + 0.28 * (rad - d)[..., None] / max(rad, 1.0))
                bcol = np.clip(bcol + 95.0 * spec[..., None], 0, 255)
            elif style == "line_art":
                # Fan-shaped ginkgo/maidenhair leaflet with crisp ink outline & cream fill
                ang = math.atan2(cy - pb[1], cx - pb[0])
                u = (lx - pb[0]) * math.cos(ang) + (ly - pb[1]) * math.sin(ang)
                v = -(lx - pb[0]) * math.sin(ang) + (ly - pb[1]) * math.cos(ang)
                fan = np.maximum(np.hypot(u - rad * 0.9, v * 0.82) - rad, -(u - 1.0))
                cov = np.clip(0.5 - fan, 0.0, 1.0)
                rim = np.clip(1.3 - np.abs(fan), 0.0, 1.0)
                bcol = np.array([245.0, 243.0, 236.0])[None, None, :] * (1.0 - rim[..., None]) + np.array([32.0, 28.0, 34.0])[None, None, :] * rim[..., None]
            else:
                d = np.hypot((lx - cx) * 0.85, (ly - cy) * 1.15)
                cov = np.clip(rad + 0.5 - d, 0.0, 1.0)
                bcol = np.array([86.0, 168.0, 82.0])[None, None, :]
            c_pre[y0:y1, x0:x1] = bcol * cov[..., None] + c_pre[y0:y1, x0:x1] * (1.0 - cov[..., None])
            a_acc[y0:y1, x0:x1] = cov + a_acc[y0:y1, x0:x1] * (1.0 - cov)

    fg = np.where(a_acc[..., None] > 1e-6, c_pre / np.maximum(a_acc[..., None], 1e-6), 0.0)
    return trim_and_clean(_u8(fg), _u8(a_acc * 255.0))


def build_spoke_wheel_svg(assets_home: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """SVG vintage spoked bicycle wheel with 28 tensioned tangential wire spokes (0.95 px wide)."""
    cx, cy = 180, 180
    spokes = []
    for i in range(28):
        a0 = (2 * math.pi * i) / 28.0
        offset = 0.36 if (i % 2 == 0) else -0.36
        hx = cx + 24.0 * math.cos(a0 + offset)
        hy = cy + 24.0 * math.sin(a0 + offset)
        rx = cx + 132.0 * math.cos(a0)
        ry = cy + 132.0 * math.sin(a0)
        col = "#b8c4d0" if (i % 2 == 0) else "#8d9aa8"
        spokes.append(f'<line x1="{hx:.2f}" y1="{hy:.2f}" x2="{rx:.2f}" y2="{ry:.2f}" stroke="{col}" stroke-width="1.35" stroke-linecap="round"/>')
        nx = cx + 129.0 * math.cos(a0)
        ny = cy + 129.0 * math.sin(a0)
        spokes.append(f'<circle cx="{nx:.2f}" cy="{ny:.2f}" r="2.1" fill="#d9a441"/>')
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="360" height="360" viewBox="0 0 360 360">
      <circle cx="{cx}" cy="{cy}" r="146" fill="none" stroke="#242933" stroke-width="14"/>
      <circle cx="{cx}" cy="{cy}" r="146" fill="none" stroke="#3c4352" stroke-width="4" stroke-dasharray="9 5"/>
      <circle cx="{cx}" cy="{cy}" r="134" fill="none" stroke="#c8963e" stroke-width="6.5"/>
      {''.join(spokes)}
      <circle cx="{cx}" cy="{cy}" r="26" fill="#394457" stroke="#e2b45a" stroke-width="4"/>
      <circle cx="{cx}" cy="{cy}" r="10" fill="#e8edf3" stroke="#1f2530" stroke-width="2.5"/>
    </svg>"""
    fg, a = render_svg_straight(svg, 360, 360, assets_home=assets_home)
    return trim_and_clean(fg, a)


def build_antenna_or_coil(seed: int, style: str) -> tuple[np.ndarray, np.ndarray]:
    """Cel rooftop radio mast with guy wires or photorealistic specular copper wire filigree spiral."""
    rng = np.random.default_rng(seed)
    h, w = 380, 340
    c_pre = np.zeros((h, w, 3), dtype=np.float64)
    a_acc = np.zeros((h, w), dtype=np.float64)

    if style == "cel_anime":
        # Truss mast + crossbars + sagging catenary guy wires + red warning beacon
        draw_tapered_strand(c_pre, a_acc, bezier_points((152, 346), (156, 220), (162, 120), (167, 36), 60), 3.4, 1.5, (196, 62, 58), (220, 84, 76))
        draw_tapered_strand(c_pre, a_acc, bezier_points((188, 346), (184, 220), (178, 120), (173, 36), 60), 3.4, 1.5, (148, 44, 46), (196, 62, 58))
        for k in range(11):
            t0, t1 = k / 11.0, (k + 1) / 11.0
            y0, y1 = 340 - t0 * 292, 340 - t1 * 292
            xl0, xr0 = 152 + t0 * 15, 188 - t0 * 15
            xl1, xr1 = 152 + t1 * 15, 188 - t1 * 15
            col = (232, 236, 244) if (k % 2 == 0) else (196, 62, 58)
            draw_tapered_strand(c_pre, a_acc, np.array([[xl0, y0], [xr0, y0]]), 1.5, 1.5, col, col)
            draw_tapered_strand(c_pre, a_acc, np.array([[xl0, y0], [xr1, y1]] if k % 2 == 0 else [[xr0, y0], [xl1, y1]]), 1.15, 1.15, (92, 104, 122), (92, 104, 122))
        for y_bar, span in ((92, 74), (146, 56), (204, 42)):
            draw_tapered_strand(c_pre, a_acc, np.array([[170 - span, y_bar], [170 + span, y_bar]]), 1.7, 1.7, (70, 82, 98), (112, 126, 145))
            # Sagging cables
            for sgn in (-1, 1):
                cable = bezier_points((170 + sgn * span, y_bar), (170 + sgn * (span + 26), y_bar + 54),
                                      (170 + sgn * 96, 305), (170 + sgn * 124, 342), 48)
                draw_tapered_strand(c_pre, a_acc, cable, 0.95, 0.75, (52, 58, 70), (76, 84, 98))
    else:
        # Photoreal shaded metallic copper coil & filigree wire loops
        for turn in range(9):
            ang = np.linspace(0, 2 * math.pi, 96)
            r = 34 + turn * 13.0 + 4.0 * np.sin(5 * ang + turn * 0.6)
            pts = np.stack([170 + r * np.cos(ang), 186 + r * 0.88 * np.sin(ang)], axis=-1)
            # Anisotropic copper shading along tangent direction
            for seg in range(0, len(pts) - 3, 3):
                sub = pts[seg:seg + 4]
                tg = sub[-1] - sub[0]
                spec = max(0.0, (tg[0] * 0.65 - tg[1] * 0.76) / max(float(np.hypot(*tg)), 1e-6)) ** 3
                c0 = np.clip(np.array([152.0, 82.0, 48.0]) + spec * np.array([102.0, 134.0, 146.0]), 0, 255)
                draw_tapered_strand(c_pre, a_acc, sub, 1.35, 1.35, c0, c0)
        for spoke in range(12):
            a0 = 2 * math.pi * spoke / 12.0
            p_end = (170 + 150 * math.cos(a0), 186 + 134 * math.sin(a0))
            ctrl = (170 + 82 * math.cos(a0 + 0.32), 186 + 74 * math.sin(a0 + 0.32))
            pts = bezier_points((170, 186), ctrl, (ctrl[0] * 0.5 + p_end[0] * 0.5, ctrl[1] * 0.5 + p_end[1] * 0.5), p_end, 36)
            draw_tapered_strand(c_pre, a_acc, pts, 1.8, 0.75, (218, 146, 98), (132, 68, 42))

    fg = np.where(a_acc[..., None] > 1e-6, c_pre / np.maximum(a_acc[..., None], 1e-6), 0.0)
    return trim_and_clean(_u8(fg), _u8(a_acc * 255.0))


# ---------------------------------------------------------------- 3. LACE & NETTING

def build_floral_lace_svg(assets_home: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """SVG Venetian eyelet lace rosette with >90 enclosed mesh and picot openings."""
    cx, cy = 180, 180
    elems = []
    # Fine concentric spiderweb bride threads
    for r in (36, 58, 82, 106, 128, 146):
        w = 3.2 if r in (58, 106, 146) else 1.5
        elems.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#f5efe6" stroke-width="{w}"/>')
    for i in range(24):
        a = 2 * math.pi * i / 24.0
        x1, y1 = cx + 22 * math.cos(a), cy + 22 * math.sin(a)
        x2, y2 = cx + 146 * math.cos(a + 0.13), cy + 146 * math.sin(a + 0.13)
        x3, y3 = cx + 146 * math.cos(a - 0.13), cy + 146 * math.sin(a - 0.13)
        elems.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="#efe7dc" stroke-width="1.35"/>')
        elems.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x3:.2f}" y2="{y3:.2f}" stroke="#e7ddd0" stroke-width="1.15"/>')
        # Outer scalloped picot loops
        px, py = cx + 154 * math.cos(a), cy + 154 * math.sin(a)
        elems.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="8.5" fill="none" stroke="#f7f2ea" stroke-width="2.6"/>')
        qx, qy = cx + 163 * math.cos(a), cy + 163 * math.sin(a)
        elems.append(f'<circle cx="{qx:.2f}" cy="{qy:.2f}" r="3.2" fill="none" stroke="#f7f2ea" stroke-width="1.5"/>')
    # 12 floral eyelet petals (ring with hollow hole)
    for i in range(12):
        a = 2 * math.pi * i / 12.0
        px, py = cx + 82 * math.cos(a), cy + 82 * math.sin(a)
        elems.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="14" fill="none" stroke="#fbf7f0" stroke-width="5.2"/>')
    elems.append(f'<circle cx="{cx}" cy="{cy}" r="22" fill="none" stroke="#fbf7f0" stroke-width="7.5"/>')
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="360" height="360" viewBox="0 0 360 360">{"".join(elems)}</svg>'
    fg, a = render_svg_straight(svg, 360, 360, assets_home=assets_home)
    return trim_and_clean(fg, a)


def build_woven_netting(seed: int, style: str) -> tuple[np.ndarray, np.ndarray]:
    """Draped fishnet / gothic lace collar / gossamer veil / brass wire gauze with real subpixel mesh holes."""
    rng = np.random.default_rng(seed)
    h, w = 360, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # Draped cloth silhouette with scalloped bottom wave
    dx = (xx - 180.0) / 145.0
    dy = (yy - 176.0) / 138.0
    scallop = 0.06 * np.cos(dx * math.pi * 7.0)
    inside_dist = 1.0 - np.maximum(np.abs(dx), np.abs(dy + 0.08 * dx * dx) - scallop)

    # Perspective/drape warp on mesh coordinates
    u = xx + 12.0 * np.sin(yy / 36.0) + 6.0 * np.cos(xx / 45.0)
    v = yy + 14.0 * np.cos(xx / 38.0)

    if style == "line_art":
        period = 15.0
        d1 = np.abs(((u + v) % period) - period * 0.5)
        d2 = np.abs(((u - v) % period) - period * 0.5)
        thread = np.clip(1.65 - np.minimum(d1, d2), 0.0, 1.0)
        knot = np.clip(2.6 - np.hypot(d1, d2), 0.0, 1.0)
        border = np.clip(2.2 - np.abs(inside_dist * 140.0), 0.0, 1.0) * (inside_dist > -0.02)
        a = np.maximum(np.maximum(thread, knot) * np.clip(inside_dist * 28.0, 0.0, 1.0), border)
        fg = np.full((h, w, 3), (30, 28, 36), dtype=np.float64)
    elif style == "cel_anime":
        # Dark gothic lace collar with diamond net + solid velvet top band + scalloped trim
        period = 14.0
        d1 = np.abs(((u + v * 1.15) % period) - period * 0.5)
        d2 = np.abs(((u - v * 1.15) % period) - period * 0.5)
        net = np.clip(1.75 - np.minimum(d1, d2), 0.0, 1.0)
        band = np.clip((0.35 - (yy - 56.0) / 140.0) * 18.0, 0.0, 1.0)
        rim = np.clip(3.2 - np.abs(inside_dist * 135.0), 0.0, 1.0)
        a = np.clip(np.maximum(np.maximum(net * 0.92, band), rim), 0.0, 1.0) * np.clip((inside_dist + 0.015) * 40.0, 0.0, 1.0)
        fg = np.where((rim > 0.45)[..., None], np.array([78.0, 62.0, 98.0]), np.array([38.0, 30.0, 52.0]))
    elif style == "painterly":
        # Gossamer sheer veil with woven threads + semi-transparent fabric sheen
        period = 11.0
        d1 = np.abs((u % period) - period * 0.5)
        d2 = np.abs((v % period) - period * 0.5)
        weave = np.clip(1.45 - np.minimum(d1, d2), 0.0, 1.0) * 0.62
        folds = 0.22 + 0.26 * (0.5 + 0.5 * np.sin(u / 19.0 + 0.8 * np.cos(v / 27.0)))
        env = np.clip(inside_dist * 16.0, 0.0, 1.0)
        rim = np.clip(2.8 - np.abs(inside_dist * 130.0), 0.0, 1.0)
        a = np.clip((weave + folds * 0.72 + rim * 0.85), 0.0, 1.0) * env
        noise = fbm_noise(h, w, rng, octaves=3, base_scale=28)
        fg = (np.array([218.0, 198.0, 226.0])[None, None, :] * (0.82 + 0.26 * noise[..., None])
              + 32.0 * folds[..., None])
    else:
        # Photoreal metallic brass woven wire sieve with solid circular brass hoop
        r = np.hypot(xx - 180.0, yy - 180.0)
        hoop = np.clip(8.5 - np.abs(r - 142.0), 0.0, 1.0)
        in_disk = np.clip(145.0 - r, 0.0, 1.0)
        period = 9.0
        wx = np.abs((xx % period) - period * 0.5)
        wy = np.abs((yy % period) - period * 0.5)
        wire = np.clip(1.38 - np.minimum(wx, wy), 0.0, 1.0) * in_disk
        a = np.maximum(hoop, wire)
        spec = 0.5 + 0.5 * np.cos((xx - yy) / 42.0)
        fg = np.array([154.0, 118.0, 56.0])[None, None, :] + spec[..., None] * np.array([86.0, 74.0, 46.0])[None, None, :]

    return trim_and_clean(_u8(fg), _u8(a * 255.0))


# ---------------------------------------------------------------- 4. GLASS & LIQUID

def build_glass_vessel(seed: int, style: str) -> tuple[np.ndarray, np.ndarray]:
    """Translucent glass flask/beaker/soap-bubbles/water-splash with Fresnel rim & bright speculars."""
    rng = np.random.default_rng(seed)
    h, w = 380, 340
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    if style == "photoreal":
        # Cluster of thin-film iridescent soap bubbles + rim droplets
        c_pre = np.zeros((h, w, 3), dtype=np.float64)
        a_acc = np.zeros((h, w), dtype=np.float64)
        bubbles = [(156, 178, 108), (232, 116, 62), (104, 266, 48), (224, 256, 42)]
        for bx, by, br in bubbles:
            dx = (xx - bx) / br
            dy = (yy - by) / br
            r2 = dx * dx + dy * dy
            inside = r2 < 1.0
            nz = np.sqrt(np.maximum(0.0, 1.0 - r2))
            # Schlick Fresnel + thin-film interference hue rotation
            fresnel = (1.0 - nz) ** 2.6
            edge_aa = np.clip((br + 0.6 - np.hypot(xx - bx, yy - by)), 0.0, 1.0)
            spec1 = np.exp(-((dx + 0.42) ** 2 + (dy + 0.45) ** 2) / 0.018) * inside
            spec2 = np.exp(-((dx - 0.36) ** 2 + (dy - 0.38) ** 2) / 0.045) * 0.45 * inside
            phase = 6.5 * nz + 2.2 * dx - 1.7 * dy + bx * 0.03
            film_rgb = np.stack([
                165 + 85 * np.sin(phase),
                175 + 75 * np.sin(phase + 2.1),
                195 + 60 * np.sin(phase + 4.2),
            ], axis=-1)
            a_b = np.clip((0.09 + 0.78 * fresnel + 0.96 * spec1 + 0.55 * spec2), 0.0, 1.0) * edge_aa
            col = (film_rgb * (0.12 + 0.75 * fresnel)[..., None] + 255.0 * (spec1 + spec2 * 0.85)[..., None])
            col /= np.maximum((0.12 + 0.75 * fresnel + spec1 + spec2 * 0.85)[..., None], 1e-5)
            c_pre = np.clip(col, 0, 255) * a_b[..., None] + c_pre * (1.0 - a_b[..., None])
            a_acc = a_b + a_acc * (1.0 - a_b)
        fg = np.where(a_acc[..., None] > 1e-6, c_pre / np.maximum(a_acc[..., None], 1e-6), 0.0)
        return trim_and_clean(_u8(fg), _u8(a_acc * 255.0))

    if style == "painterly":
        # Translucent water crown splash
        noise = fbm_noise(h, w, rng, octaves=4, base_scale=28)
        cx, cy = 170.0, 232.0
        ang = np.arctan2(yy - cy, xx - cx)
        rad = np.hypot((xx - cx) * 0.92, (yy - cy) * 1.08)
        crown_r = 108.0 + 34.0 * np.sin(7 * ang + 0.4) + 18.0 * (noise - 0.5)
        body = np.clip((crown_r - rad) / 4.5, 0.0, 1.0) * (yy < 298)
        # Hollow bowl thickness + thick rim ligaments
        rim = np.exp(-((rad - crown_r + 6.0) / 8.5) ** 2) * body
        sheet = (0.24 + 0.34 * noise) * body
        spec = np.clip((noise - 0.62) * 3.0, 0.0, 1.0) * body
        a = np.clip(sheet + 0.68 * rim + 0.55 * spec, 0.0, 1.0)
        fg = (np.array([72.0, 156.0, 198.0])[None, None, :] * (1.0 - spec[..., None])
              + np.array([244.0, 250.0, 255.0])[None, None, :] * np.clip(spec + 0.45 * rim, 0.0, 1.0)[..., None])
        return trim_and_clean(_u8(fg), _u8(a * 255.0))

    # Alchemist potion flask / laboratory beaker / pen-and-wash jar
    cx = 170.0
    neck = (yy >= 58) & (yy <= 148)
    half_w = np.where(neck, 26.0 + 4.0 * np.exp(-((yy - 64) / 8.0) ** 2),
                      np.sqrt(np.maximum(0.0, 114.0 ** 2 - (yy - 236.0) ** 2)))
    half_w = np.where((yy > 140) & (yy < 160), np.maximum(half_w, 26.0 + (yy - 140) * 2.2), half_w)
    valid_y = (yy >= 58) & (yy <= 346) & (half_w > 1.0)
    dx = (xx - cx) / np.maximum(half_w, 1.0)
    cov_outer = np.clip(half_w + 0.6 - np.abs(xx - cx), 0.0, 1.0) * valid_y
    nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(dx * dx, 1.0)))
    fresnel = (1.0 - nz) ** 2.2

    meniscus_y = 218.0 + 5.0 * np.sin((xx - cx) / 22.0)
    in_liquid = cov_outer * np.clip(yy - meniscus_y + 0.5, 0.0, 1.0) * np.clip(half_w - 6.0 - np.abs(xx - cx), 0.0, 1.0)
    meniscus_band = cov_outer * np.exp(-((yy - meniscus_y) / 3.0) ** 2) * (np.abs(xx - cx) < half_w - 5.0)
    spec_streak = cov_outer * np.exp(-((dx + 0.58) / 0.10) ** 2) * (yy > 165) * (yy < 312)
    cork = np.clip(22.0 - np.abs(xx - cx), 0.0, 1.0) * np.clip(14.0 - np.abs(yy - 50.0), 0.0, 1.0)

    if style == "cel_anime":
        liq_col = np.array([36.0, 206.0, 148.0])
        glass_col = np.array([196.0, 232.0, 248.0])
        spec_streak = (spec_streak > 0.42).astype(np.float64)
    elif style == "flat_vector":
        liq_col = np.array([238.0, 142.0, 52.0])
        glass_col = np.array([208.0, 228.0, 244.0])
    else:  # line_art ink & wash jar
        liq_col = np.array([92.0, 118.0, 134.0])
        glass_col = np.array([228.0, 226.0, 218.0])

    a_glass = (0.14 + 0.68 * fresnel) * cov_outer
    a_liq = 0.56 * in_liquid + 0.78 * meniscus_band
    a = np.clip(a_glass + a_liq * (1.0 - a_glass * 0.4) + 0.92 * spec_streak, 0.0, 1.0)
    fg = (glass_col[None, None, :] * a_glass[..., None]
          + liq_col[None, None, :] * a_liq[..., None]
          + np.array([252.0, 254.0, 255.0])[None, None, :] * (spec_streak * 1.35 + meniscus_band * 0.5)[..., None])
    fg /= np.maximum((a_glass + a_liq + spec_streak * 1.35 + meniscus_band * 0.5)[..., None], 1e-5)

    # Opaque cork stopper at neck so there is a strong solid anchor too
    fg = fg * (1.0 - cork[..., None]) + np.array([154.0, 104.0, 62.0])[None, None, :] * cork[..., None]
    a = np.maximum(a, cork)
    if style == "line_art":
        rim_ink = cov_outer * (fresnel > 0.66)
        fg = np.where(rim_ink[..., None] > 0, np.array([30.0, 28.0, 34.0]), fg)
        a = np.maximum(a, rim_ink * 0.96)
    return trim_and_clean(_u8(fg), _u8(a * 255.0))


# ---------------------------------------------------------------- 5. SMOKE & GLOW

def build_smoke_or_glow(seed: int, style: str, variant: str) -> tuple[np.ndarray, np.ndarray]:
    """Curl-noise billowing smoke plumes, arcane flames, neon beacons, and bioluminescent jellyfish."""
    rng = np.random.default_rng(seed)
    h, w = 384, 340
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    if variant == "neon_beacon":
        # Crisp flat-vector lantern emitter + multi-stop smooth radial & beam glow
        r = np.hypot(xx - 170.0, yy - 190.0)
        core = np.clip(28.0 + 0.6 - r, 0.0, 1.0)
        ring = np.clip(3.2 - np.abs(r - 44.0), 0.0, 1.0)
        beam = np.exp(-((xx - 170.0) / (26.0 + 0.35 * np.abs(yy - 190.0))) ** 2) * np.exp(-((yy - 190.0) / 142.0) ** 2)
        halo = np.exp(-(r / 82.0) ** 1.75) * 0.85
        a = np.clip(np.maximum(np.maximum(core, ring * 0.92), halo + 0.42 * beam) - 0.02, 0.0, 1.0)
        t = np.clip(r / 125.0, 0.0, 1.0)
        c_hot = np.array([255.0, 250.0, 224.0])
        c_mid = np.array([255.0, 168.0, 48.0])
        c_out = np.array([232.0, 62.0, 96.0])
        fg = np.where((t < 0.35)[..., None],
                      c_hot * (1 - t[..., None] / 0.35) + c_mid * (t[..., None] / 0.35),
                      c_mid * (1 - (t[..., None] - 0.35) / 0.65) + c_out * ((t[..., None] - 0.35) / 0.65))
        return trim_and_clean(_u8(fg), _u8(a * 255.0))

    if variant == "jellyfish":
        # Bioluminescent jellyfish bell + glowing oral arms & fine trailing tentacles
        wy, wx = curl_warp(yy, xx, rng, strength=12.0)
        dx = (wx - 170.0) / 82.0
        dy = (wy - 122.0) / 62.0
        bell = np.clip(1.0 - np.hypot(dx, dy), 0.0, 1.0) * (wy < 152 + 8 * np.sin(dx * 9.0))
        bell_rim = np.exp(-((np.hypot(dx, dy) - 0.86) / 0.12) ** 2) * (wy < 154)
        glow_halo = np.exp(-(np.hypot((xx - 170.0) / 108.0, (yy - 142.0) / 102.0)) ** 2.1) * 0.42
        a = np.clip(bell * 0.78 + bell_rim * 0.55 + glow_halo - 0.02, 0.0, 1.0)
        c_pre = (np.array([86.0, 224.0, 248.0])[None, None, :] * a[..., None]
                 + np.array([235.0, 252.0, 255.0])[None, None, :] * (bell_rim * 0.45)[..., None])
        for k in range(13):
            tx = 112 + k * 9.6
            pts = bezier_points((tx, 146), (tx + 22 * math.sin(k), 218), (tx - 24 * math.cos(k), 286),
                                (tx + 14 * math.sin(k * 1.7), 354), 48)
            col0 = (228, 136, 255) if (k % 2 == 0) else (98, 238, 255)
            draw_tapered_strand(c_pre, a, pts, 2.2 if k in (4, 6, 8) else 1.1, 0.3, col0, (64, 148, 235), opacity=0.82)
        fg = np.where(a[..., None] > 1e-6, np.clip(c_pre / np.maximum(a[..., None], 1e-6), 0, 255), 0.0)
        return trim_and_clean(_u8(fg), _u8(a * 255.0))

    # Curl-warped rising plume (incense smoke, arcane flame, or campfire smoke + ember base)
    wy, wx = curl_warp(yy, xx, rng, strength=34.0)
    n1 = fbm_noise(h, w, rng, octaves=5, base_scale=44)
    n2 = fbm_noise(h, w, rng, octaves=4, base_scale=22)
    t_up = np.clip((332.0 - wy) / 285.0, 0.0, 1.0)
    swirl_x = 170.0 + 36.0 * np.sin(t_up * 4.8 + 0.5) * (t_up ** 0.8)
    width_y = 18.0 + 68.0 * (t_up ** 0.85)
    plume = np.exp(-((wx - swirl_x) / width_y) ** 2) * np.sin(math.pi * np.clip(t_up * 1.04, 0.0, 1.0)) ** 0.45
    density = np.clip(plume * (0.52 + 0.88 * n1) - 0.10 * (1.0 - plume) - 0.03, 0.0, 1.0)
    # Brass censer / ember core at base so solid core pixels (alpha >= 0.5) are plentiful
    base_core = np.clip(1.0 - np.hypot((xx - 170.0) / 34.0, (yy - 324.0) / 18.0), 0.0, 1.0)
    a = np.clip(np.maximum(density * 1.18, np.clip(base_core * 3.0, 0.0, 1.0)), 0.0, 1.0)
    a[a < 0.015] = 0.0

    if style == "cel_anime":
        heat = np.clip(plume * (1.1 - 0.65 * t_up) + 0.25 * n2, 0.0, 1.0)
        fg = np.where((heat > 0.68)[..., None], np.array([252.0, 250.0, 210.0]),
                      np.where((heat > 0.36)[..., None], np.array([76.0, 224.0, 246.0]),
                               np.array([136.0, 88.0, 232.0])))
    elif style == "photoreal":
        ember = np.exp(-((yy - 314.0) / 36.0) ** 2) * np.clip(1.2 - np.abs(xx - 170.0) / 42.0, 0.0, 1.0)
        smoke_tone = 152.0 + 68.0 * n2 - 36.0 * (1.0 - t_up)
        cool_smoke = np.stack([smoke_tone * 0.96, smoke_tone * 0.98, smoke_tone * 1.05], axis=-1)
        warm_glow = np.array([252.0, 134.0, 44.0])[None, None, :]
        fg = cool_smoke * (1.0 - ember[..., None]) + warm_glow * ember[..., None]
    else:
        # Painterly incense smoke + brass censer bowl
        wisp_col = (np.array([208.0, 196.0, 184.0])[None, None, :] * (1.0 - 0.45 * t_up[..., None])
                    + np.array([148.0, 166.0, 196.0])[None, None, :] * (0.45 * t_up[..., None]))
        wisp_col *= (0.84 + 0.28 * n2[..., None])
        censer = np.clip(base_core * 4.0, 0.0, 1.0)
        fg = wisp_col * (1.0 - censer[..., None]) + np.array([184.0, 136.0, 64.0])[None, None, :] * censer[..., None]

    return trim_and_clean(_u8(fg), _u8(a * 255.0))


# ---------------------------------------------------------------- 6. MOTION BLUR (EXACT SHUTTER INTEGRATION)

def integrate_shutter(h: int, w: int, n_subframes: int, frame_fn) -> tuple[np.ndarray, np.ndarray]:
    """Physically exact temporal shutter integration over `t in [0, 1]`:
    `alpha = mean_t(a_t)`, `F = sum_t(a_t * C_t) / sum_t(a_t)`."""
    sum_ac = np.zeros((h, w, 3), dtype=np.float64)
    sum_a = np.zeros((h, w), dtype=np.float64)
    for k in range(n_subframes):
        t = (k + 0.5) / n_subframes
        c_t, a_t = frame_fn(t)  # c_t: (H, W, 3) float 0..255, a_t: (H, W) float 0..1
        sum_ac += c_t * a_t[..., None]
        sum_a += a_t
    alpha = np.clip(sum_a / n_subframes, 0.0, 1.0)
    fg = np.where(sum_a[..., None] > 1e-6, sum_ac / np.maximum(sum_a[..., None], 1e-6), 0.0)
    return trim_and_clean(_u8(fg), _u8(alpha * 255.0))


def build_motion_blur(seed: int, variant: str) -> tuple[np.ndarray, np.ndarray]:
    h, w = 360, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    if variant == "swing_blade":
        # Swinging cel-shaded katana/halberd blade pivoting around hilt (78, 286)
        px, py = 78.0, 286.0

        def sub(t: float):
            ang = -1.18 + 0.62 * (t ** 0.85)  # accelerating slash
            ca, sa = math.cos(ang), math.sin(ang)
            u = (xx - px) * ca + (yy - py) * sa
            v = -(xx - px) * sa + (yy - py) * ca
            # Hilt + tsuba guard + curved steel blade
            hilt = (u >= -42) & (u <= 8) & (np.abs(v) <= 6.5)
            guard = (np.abs(u - 10) <= 4.5) & (np.abs(v) <= 22.0)
            curve_v = v - 0.00055 * (np.maximum(0.0, u - 14.0) ** 2)
            taper_w = 11.5 * (1.0 - 0.45 * np.clip((u - 14.0) / 235.0, 0.0, 1.0))
            tip_cut = (u <= 246.0 - 1.4 * np.maximum(0.0, -curve_v))
            blade = (u > 12.0) & (u <= 246.0) & (np.abs(curve_v) <= taper_w) & tip_cut
            a = (hilt | guard | blade).astype(np.float64)
            col = np.zeros((h, w, 3), dtype=np.float64)
            col[hilt] = (78, 38, 52)
            col[guard] = (216, 174, 68)
            edge_gleam = blade & (curve_v < -taper_w * 0.25)
            col[blade] = (146, 166, 194)
            col[edge_gleam] = (238, 246, 255)
            return col, a

        return integrate_shutter(h, w, 128, sub)

    if variant == "spinning_prop":
        # Rotating 3-blade yellow-tipped aircraft propeller around stationary central hub
        cx, cy = 180.0, 180.0

        def sub(t: float):
            theta0 = -0.35 + 0.56 * t
            col = np.zeros((h, w, 3), dtype=np.float64)
            a = np.zeros((h, w), dtype=np.float64)
            for b in range(3):
                ang = theta0 + 2 * math.pi * b / 3.0
                ca, sa = math.cos(ang), math.sin(ang)
                u = (xx - cx) * ca + (yy - cy) * sa
                v = -(xx - cx) * sa + (yy - cy) * ca
                chord = 16.0 * np.sin(math.pi * np.clip(u / 146.0, 0.04, 0.98)) ** 0.65
                on = (u >= 16.0) & (u <= 144.0) & (np.abs(v) <= chord)
                a[on] = 1.0
                tip = on & (u > 118.0)
                stripe = on & (u > 108.0) & (u <= 118.0)
                col[on] = (54, 64, 78)
                col[stripe] = (238, 242, 246)
                col[tip] = (238, 182, 42)
            r = np.hypot(xx - cx, yy - cy)
            hub = r <= 23.0
            cap = r <= 10.0
            a[hub] = 1.0
            col[hub] = (176, 56, 48)
            col[cap] = (224, 228, 236)
            return col, a

        return integrate_shutter(h, w, 128, sub)

    if variant == "flying_arrow":
        # Painted fletched arrow streaking diagonally across the frame
        def sub(t: float):
            ox = 136.0 + 72.0 * t
            oy = 206.0 - 38.0 * t
            ang = -0.48
            ca, sa = math.cos(ang), math.sin(ang)
            u = (xx - ox) * ca + (yy - oy) * sa
            v = -(xx - ox) * sa + (yy - oy) * ca
            shaft = (u >= -118.0) & (u <= 92.0) & (np.abs(v) <= 3.2)
            head = (u > 90.0) & (u <= 126.0) & (np.abs(v) <= 13.0 * (1.0 - (u - 90.0) / 36.0))
            fletch = (u >= -114.0) & (u <= -66.0) & (np.abs(v) > 2.5) & (np.abs(v) <= 15.0 * (1.0 - np.abs(u + 90.0) / 32.0))
            on = shaft | head | fletch
            col = np.zeros((h, w, 3), dtype=np.float64)
            col[shaft] = (158, 108, 58)
            col[head] = (192, 202, 214)
            col[fletch] = (212, 58, 52)
            # Decorative painted crest bands on shaft
            bands = shaft & (((u.astype(int) // 8) % 2) == 0) & (u < -30.0) & (u > -64.0)
            col[bands] = (242, 212, 92)
            return col, on.astype(np.float64)

        return integrate_shutter(h, w, 128, sub)

    # Line-art swinging clock pendulum & escapement bob
    px, py = 180.0, 44.0

    def sub(t: float):
        ang = -0.34 + 0.68 * math.sin(t * math.pi * 0.5)
        ca, sa = math.cos(ang), math.sin(ang)
        dx, dy = xx - px, yy - py
        # Rod along (+sin(ang), +cos(ang))
        u = dx * sa + dy * ca
        v = dx * ca - dy * sa
        rod = (u >= 0.0) & (u <= 228.0) & (np.abs(v) <= 3.0)
        bob_r = np.hypot(u - 246.0, v)
        bob = bob_r <= 38.0
        rim = bob & (bob_r >= 32.5)
        rod_edge = rod & (np.abs(v) >= 1.6)
        mount = np.hypot(dx, dy) <= 14.0
        on = rod | bob | mount
        col = np.zeros((h, w, 3), dtype=np.float64)
        col[on] = (246, 242, 232)
        col[rim | rod_edge | (mount & (np.hypot(dx, dy) >= 10.5))] = (28, 26, 32)
        inner_ring = bob & (np.abs(bob_r - 20.0) <= 1.8)
        col[inner_ring] = (28, 26, 32)
        return col, on.astype(np.float64)

    return integrate_shutter(h, w, 48, sub)


# ---------------------------------------------------------------- 7. SOFT BRUSH EDGES

def build_soft_brush(seed: int, variant: str) -> tuple[np.ndarray, np.ndarray]:
    """Watercolour bloom, impasto cumulus cloud, or sumi-e ink-wash bamboo with textured soft brush edges."""
    rng = np.random.default_rng(seed)
    h, w = 360, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    grain = fbm_noise(h, w, rng, octaves=5, base_scale=28)
    fine = fbm_noise(h, w, rng, octaves=3, base_scale=10)

    if variant == "watercolour_bloom":
        # Layered wet-on-wet watercolour peony petals + golden stamen centre
        c_pre = np.zeros((h, w, 3), dtype=np.float64)
        a_acc = np.zeros((h, w), dtype=np.float64)
        cx, cy = 180.0, 182.0
        for ring_i, (n_pet, rad_r, pet_r, col_a, col_b) in enumerate([
            (7, 68.0, 56.0, (214, 72, 108), (244, 158, 174)),
            (6, 42.0, 44.0, (232, 92, 122), (252, 196, 188)),
        ]):
            for k in range(n_pet):
                ang = 2 * math.pi * k / n_pet + ring_i * 0.45
                px = cx + rad_r * math.cos(ang)
                py = cy + rad_r * math.sin(ang)
                d = np.hypot((xx - px) * (0.9 + 0.2 * math.cos(ang)), (yy - py) * (0.9 + 0.2 * math.sin(ang)))
                # Soft watercolour bleed (10-18 px falloff) + pigment edge darkening (watercolour backrun!)
                raw = (pet_r + 14.0 * (grain - 0.5) - d) / 11.5
                a_p = np.clip(raw, 0.0, 1.0) * (0.78 + 0.22 * fine)
                pigment_rim = np.exp(-((raw - 0.42) / 0.32) ** 2)
                pcol = (np.asarray(col_b, float)[None, None, :] * (1.0 - 0.58 * pigment_rim[..., None])
                        + np.asarray(col_a, float)[None, None, :] * (0.58 * pigment_rim[..., None]))
                c_pre = pcol * a_p[..., None] + c_pre * (1.0 - a_p[..., None])
                a_acc = a_p + a_acc * (1.0 - a_p)
        stamen = np.clip((30.0 + 7.0 * (fine - 0.5) - np.hypot(xx - cx, yy - cy)) / 5.5, 0.0, 1.0)
        scol = np.array([244.0, 188.0, 52.0])[None, None, :] * (0.82 + 0.32 * fine[..., None])
        c_pre = scol * stamen[..., None] + c_pre * (1.0 - stamen[..., None])
        a_acc = stamen + a_acc * (1.0 - stamen)
        fg = np.where(a_acc[..., None] > 1e-6, c_pre / np.maximum(a_acc[..., None], 1e-6), 0.0)
        return trim_and_clean(_u8(fg), _u8(np.clip(a_acc, 0.0, 1.0) * 255.0))

    if variant == "impasto_cloud":
        # Dry-brush scumbled oil impasto cumulus cloud with sunlit cream top & slate-violet base
        puffs = [(180, 162, 74), (118, 188, 56), (238, 186, 58), (154, 126, 54), (212, 134, 48), (178, 204, 66)]
        field = np.zeros((h, w), dtype=np.float64)
        for px, py, pr in puffs:
            d = np.hypot(xx - px, yy - py)
            field = np.maximum(field, (pr + 16.0 * (grain - 0.45) + 7.0 * (fine - 0.5) - d) / 13.0)
        a = np.clip(field, 0.0, 1.0)
        a[a < 0.02] = 0.0
        sun = np.clip(1.15 - (yy - 88.0) / 155.0 + 0.25 * (grain - 0.5), 0.0, 1.0)
        fg = (np.array([112.0, 118.0, 148.0])[None, None, :] * (1.0 - sun[..., None])
              + np.array([250.0, 242.0, 224.0])[None, None, :] * sun[..., None])
        return trim_and_clean(_u8(fg), _u8(a * 255.0))

    # Sumi-e ink wash bamboo stalk & feathered dry-brush leaves
    a_acc = np.zeros((h, w), dtype=np.float64)
    c_pre = np.zeros((h, w, 3), dtype=np.float64)
    for seg_y0, seg_y1, x_off in ((54, 142, 0.0), (148, 240, 4.0), (246, 336, 9.0)):
        cx_s = 136.0 + x_off + 0.04 * (yy - seg_y0)
        in_y = np.clip(np.minimum(yy - seg_y0, seg_y1 - yy) / 4.0, 0.0, 1.0)
        stalk = np.clip((13.5 + 3.5 * (fine - 0.5) - np.abs(xx - cx_s)) / 3.8, 0.0, 1.0) * in_y
        shade = 34.0 + 58.0 * np.clip((xx - (cx_s - 10.0)) / 20.0, 0.0, 1.0) + 18.0 * grain
        col = np.repeat(shade[..., None], 3, axis=-1)
        c_pre = col * stalk[..., None] + c_pre * (1.0 - stalk[..., None])
        a_acc = stalk + a_acc * (1.0 - stalk)
    leaves = [(146, 144, 0.35, 96), (148, 146, 0.82, 84), (140, 242, -0.28, 92), (144, 244, 0.42, 104), (134, 92, -0.55, 78)]
    for lx0, ly0, ang, llen in leaves:
        ca, sa = math.cos(ang), math.sin(ang)
        u = (xx - lx0) * ca + (yy - ly0) * sa
        v = -(xx - lx0) * sa + (yy - ly0) * ca
        s = np.clip(u / llen, 0.0, 1.0)
        hw = 13.0 * np.sin(math.pi * s) ** 0.75
        dry = 1.0 - 0.42 * (s ** 1.4) * (fine > 0.56)
        leaf_a = np.clip((hw + 3.2 * (grain - 0.5) - np.abs(v)) / 3.8, 0.0, 1.0) * (u >= -2) * (u <= llen + 3) * dry
        ink = np.full((h, w, 3), 28.0, dtype=np.float64) + 32.0 * s[..., None]
        c_pre = ink * leaf_a[..., None] + c_pre * (1.0 - leaf_a[..., None])
        a_acc = leaf_a + a_acc * (1.0 - leaf_a)
    fg = np.where(a_acc[..., None] > 1e-6, c_pre / np.maximum(a_acc[..., None], 1e-6), 28.0)
    return trim_and_clean(_u8(fg), _u8(np.clip(a_acc, 0.0, 1.0) * 255.0))


# ---------------------------------------------------------------- 8. ANTIALIASED VECTOR SHAPES (SVG)

def build_vector_svg(variant: str, assets_home: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    if variant == "compass_crest":
        pts_main, pts_sub = [], []
        cx, cy = 180, 180
        for i in range(4):
            a = i * math.pi / 2.0
            a1, a2 = a - 0.24, a + 0.24
            tx, ty = cx + 148 * math.cos(a), cy + 148 * math.sin(a)
            m1x, m1y = cx + 38 * math.cos(a1), cy + 38 * math.sin(a1)
            m2x, m2y = cx + 38 * math.cos(a2), cy + 38 * math.sin(a2)
            pts_main.append(f'<polygon points="{cx},{cy} {m1x:.1f},{m1y:.1f} {tx:.1f},{ty:.1f}" fill="#e6b655"/>')
            pts_main.append(f'<polygon points="{cx},{cy} {tx:.1f},{ty:.1f} {m2x:.1f},{m2y:.1f}" fill="#9c6b24"/>')
            b = a + math.pi / 4.0
            bx, by = cx + 104 * math.cos(b), cy + 104 * math.sin(b)
            s1x, s1y = cx + 30 * math.cos(b - 0.24), cy + 30 * math.sin(b - 0.24)
            s2x, s2y = cx + 30 * math.cos(b + 0.24), cy + 30 * math.sin(b + 0.24)
            pts_sub.append(f'<polygon points="{cx},{cy} {s1x:.1f},{s1y:.1f} {bx:.1f},{by:.1f}" fill="#4d79a8"/>')
            pts_sub.append(f'<polygon points="{cx},{cy} {bx:.1f},{by:.1f} {s2x:.1f},{s2y:.1f}" fill="#2b486b"/>')
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="360" height="360" viewBox="0 0 360 360">
          <circle cx="180" cy="180" r="118" fill="none" stroke="#2b486b" stroke-width="14"/>
          <circle cx="180" cy="180" r="118" fill="none" stroke="#f0c975" stroke-width="5"/>
          {''.join(pts_sub)}{''.join(pts_main)}
          <circle cx="180" cy="180" r="22" fill="#f7f2e7" stroke="#2b486b" stroke-width="5"/>
          <circle cx="180" cy="180" r="8" fill="#c94b42"/>
        </svg>"""
    elif variant == "monstera_emblem":
        svg = """<svg xmlns="http://www.w3.org/2000/svg" width="360" height="360" viewBox="0 0 360 360">
          <circle cx="180" cy="188" r="132" fill="none" stroke="#d9a441" stroke-width="10"/>
          <path d="M180,44 C258,64 304,140 284,226 C268,292 218,324 180,330 C142,324 92,292 76,226 C56,140 102,64 180,44 Z
                   M124,132 C104,136 96,154 114,160 L158,170 C166,172 168,160 158,154 Z
                   M236,132 L202,154 C192,160 194,172 202,170 L246,160 C264,154 256,136 236,132 Z
                   M112,202 C92,208 92,228 112,230 L158,232 C166,232 166,218 156,214 Z
                   M248,202 L204,214 C194,218 194,232 202,232 L248,230 C268,228 268,208 248,202 Z"
                fill="#2e8b57" fill-rule="evenodd" stroke="#1b5434" stroke-width="4"/>
          <path d="M180,56 L180,342" stroke="#7fd19e" stroke-width="6" stroke-linecap="round"/>
        </svg>"""
    elif variant == "clockwork_gear":
        teeth = []
        cx, cy = 180, 180
        for i in range(18):
            deg = i * 20
            teeth.append(f'<rect x="169" y="28" width="22" height="26" rx="4" fill="#d9a441" stroke="#3a2816" stroke-width="3" transform="rotate({deg} 180 180)"/>')
        spokes = [f'<rect x="173" y="64" width="14" height="232" fill="#c78d32" stroke="#3a2816" stroke-width="3" transform="rotate({d} 180 180)"/>' for d in (0, 60, 120)]
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="360" height="360" viewBox="0 0 360 360">
          {''.join(teeth)}
          <path d="M180,48 A132,132 0 1,0 180,312 A132,132 0 1,0 180,48 Z M180,82 A98,98 0 1,1 180,278 A98,98 0 1,1 180,82 Z"
                fill="#e8be66" fill-rule="evenodd" stroke="#3a2816" stroke-width="3.5"/>
          {''.join(spokes)}
          <circle cx="180" cy="180" r="36" fill="#70b7d9" stroke="#3a2816" stroke-width="4"/>
          <circle cx="180" cy="180" r="14" fill="#f7f4ec" stroke="#3a2816" stroke-width="3"/>
        </svg>"""
    elif variant == "artnouveau_tile":
        petals = [f'<path d="M180,180 C152,118 148,54 180,32 C212,54 208,118 180,180 Z" fill="#f7f3ea" stroke="#232026" stroke-width="3.2" transform="rotate({d} 180 180)"/>' for d in range(0, 360, 45)]
        loops = [f'<circle cx="180" cy="64" r="24" fill="none" stroke="#232026" stroke-width="2.6" transform="rotate({d + 22.5} 180 180)"/>' for d in range(0, 360, 45)]
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="360" height="360" viewBox="0 0 360 360">
          <circle cx="180" cy="180" r="148" fill="none" stroke="#232026" stroke-width="5"/>
          {''.join(loops)}{''.join(petals)}
          <circle cx="180" cy="180" r="28" fill="#f7f3ea" stroke="#232026" stroke-width="4"/>
        </svg>"""
    else:
        # Clothed adult courier bust in winter coat, scarf & messenger cap (flat_vector)
        svg = """<svg xmlns="http://www.w3.org/2000/svg" width="360" height="380" viewBox="0 0 360 380">
          <path d="M68,354 C74,262 114,228 180,228 C246,228 286,262 292,354 Z" fill="#2f4b6e"/>
          <path d="M132,228 L180,298 L228,228 Z" fill="#e8dfd1"/>
          <rect x="160" y="184" width="40" height="56" rx="14" fill="#d9a382"/>
          <path d="M126,214 C150,236 210,236 234,214 L242,248 C206,266 154,266 118,248 Z" fill="#c94f44"/>
          <path d="M204,238 L228,318 L198,324 L186,248 Z" fill="#b33d33"/>
          <ellipse cx="180" cy="142" rx="46" ry="54" fill="#e0ab8b"/>
          <ellipse cx="134" cy="146" rx="8" ry="13" fill="#d49b79"/>
          <ellipse cx="226" cy="146" rx="8" ry="13" fill="#d49b79"/>
          <path d="M132,126 C134,84 226,84 228,126 C210,108 150,108 132,126 Z" fill="#4a3427"/>
          <ellipse cx="163" cy="140" rx="5.5" ry="6" fill="#262228"/>
          <ellipse cx="197" cy="140" rx="5.5" ry="6" fill="#262228"/>
          <path d="M154,126 Q163,121 172,126" fill="none" stroke="#3b281e" stroke-width="3" stroke-linecap="round"/>
          <path d="M188,126 Q197,121 206,126" fill="none" stroke="#3b281e" stroke-width="3" stroke-linecap="round"/>
          <path d="M168,168 Q180,175 192,168" fill="none" stroke="#9e5e4b" stroke-width="3" stroke-linecap="round"/>
          <path d="M124,114 C126,68 234,68 236,114 Z" fill="#3a5c85"/>
          <path d="M118,112 C154,102 218,102 254,118 C236,126 146,124 118,112 Z" fill="#243a54"/>
        </svg>"""
    fg, a = render_svg_straight(svg, 360, 380 if variant == "adult_courier" else 360, assets_home=assets_home)
    return trim_and_clean(fg, a)


# ---------------------------------------------------------------- 9. PIXEL ART (BINARY INTEGER GRID)

def _upscale_pixel_grid(px_rgba: np.ndarray, grid: int) -> tuple[np.ndarray, np.ndarray]:
    fg_s = bleed_rgb(px_rgba[..., :3], px_rgba[..., 3])
    fg = np.repeat(np.repeat(fg_s, grid, axis=0), grid, axis=1)
    a = np.repeat(np.repeat(np.where(px_rgba[..., 3] >= 128, 255, 0).astype(np.uint8), grid, axis=0), grid, axis=1)
    return trim_and_clean(fg, a, min_island=1, pad=grid * 2, grid=grid)


def build_pixel_art(seed: int, variant: str) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    if variant == "alchemist_lantern":
        grid = 4
        sh, sw = 76, 64
        yy, xx = np.mgrid[0:sh, 0:sw]
        rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
        cx = 32
        ring = (np.hypot(xx - cx, yy - 11) <= 6.2) & (np.hypot(xx - cx, yy - 11) >= 3.2)
        cap = (yy >= 16) & (yy <= 23) & (np.abs(xx - cx) <= 6 + (yy - 16) * 1.4)
        glass = (yy >= 24) & (yy <= 52) & (np.abs(xx - cx) <= 13 - np.abs(yy - 38) // 6)
        bars = glass & ((np.abs(xx - cx) == 12) | (np.abs(xx - cx) == 0) | (yy == 24) | (yy == 52))
        base = (yy >= 53) & (yy <= 62) & (np.abs(xx - cx) <= 15 - (yy - 53) // 2)
        flame = (yy >= 31) & (yy <= 46) & (np.hypot((xx - cx) * 1.3, yy - 40) <= 6.8)
        fill = ring | cap | glass | base
        outline = ndimage.binary_dilation(fill, structure=np.array([[0,1,0],[1,1,1],[0,1,0]], bool)) & ~fill
        rgba[fill] = (176, 128, 52, 255)
        rgba[glass] = (64, 178, 198, 255)
        rgba[flame] = (250, 236, 132, 255)
        rgba[bars | ring] = (132, 92, 38, 255)
        rgba[outline] = (28, 22, 32, 255)
        return _upscale_pixel_grid(rgba, grid)

    if variant == "adult_ranger":
        # Clothed adult forest ranger sprite in hooded cloak, belted tunic, trousers & boots
        grid = 3
        sh, sw = 96, 72
        yy, xx = np.mgrid[0:sh, 0:sw]
        rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
        cx = 36
        cloak = (yy >= 26) & (yy <= 74) & (np.abs(xx - cx) <= 10 + (yy - 26) * 0.28)
        tunic = (yy >= 28) & (yy <= 58) & (np.abs(xx - cx) <= 9)
        belt = (yy >= 45) & (yy <= 48) & (np.abs(xx - cx) <= 9)
        leg_l = (yy >= 58) & (yy <= 84) & (xx >= cx - 8) & (xx <= cx - 2)
        leg_r = (yy >= 58) & (yy <= 84) & (xx >= cx + 2) & (xx <= cx + 8)
        boots = ((leg_l | leg_r) & (yy >= 72))
        hood = (np.hypot((xx - cx) * 1.05, yy - 18) <= 11.5) & (yy <= 28)
        face = (np.hypot(xx - cx, yy - 19) <= 6.5)
        eyes = (yy == 19) & ((xx == cx - 3) | (xx == cx + 3))
        fill = cloak | tunic | leg_l | leg_r | hood | face
        outline = ndimage.binary_dilation(fill, structure=np.array([[0,1,0],[1,1,1],[0,1,0]], bool)) & ~fill
        rgba[cloak | hood] = (46, 98, 62, 255)
        rgba[tunic] = (126, 88, 54, 255)
        rgba[leg_l | leg_r] = (68, 62, 56, 255)
        rgba[boots | belt] = (54, 36, 26, 255)
        rgba[face] = (224, 174, 142, 255)
        rgba[eyes | outline] = (24, 22, 28, 255)
        return _upscale_pixel_grid(rgba, grid)

    if variant == "crystal_cluster":
        grid = 4
        sh, sw = 76, 72
        yy, xx = np.mgrid[0:sh, 0:sw]
        rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
        shards = [(36, 58, 0.0, 44, 9), (24, 60, -0.36, 34, 7), (48, 60, 0.34, 36, 7), (17, 62, -0.68, 24, 5), (55, 62, 0.65, 24, 5)]
        fill = np.zeros((sh, sw), bool)
        for bx, by, ang, clen, cw in shards:
            ca, sa = math.cos(ang), math.sin(ang)
            u = -(xx - bx) * sa - (yy - by) * ca
            v = (xx - bx) * ca - (yy - by) * sa
            w_here = np.where(u < clen - cw * 1.4, cw, np.maximum(0.0, (clen - u) / 1.4))
            on = (u >= 0) & (u <= clen) & (np.abs(v) <= w_here)
            fill |= on
            rgba[on] = (152, 86, 214, 255)
            rgba[on & (v < -1)] = (196, 138, 246, 255)
            rgba[on & (u > clen - cw * 1.5) & (v < 0)] = (236, 212, 255, 255)
        rock = (yy >= 55) & (yy <= 66) & (np.abs(xx - 36) <= 22 - (yy - 55))
        fill |= rock
        rgba[rock] = (86, 82, 98, 255)
        outline = ndimage.binary_dilation(fill, structure=np.array([[0,1,0],[1,1,1],[0,1,0]], bool)) & ~fill
        rgba[outline] = (32, 20, 46, 255)
        return _upscale_pixel_grid(rgba, grid)

    if variant == "bonsai_tree":
        grid = 2
        sh, sw = 152, 152
        yy, xx = np.mgrid[0:sh, 0:sw]
        rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
        pot = (yy >= 116) & (yy <= 138) & (np.abs(xx - 76) <= 36 - (yy - 116) // 3)
        trunk = np.zeros((sh, sw), bool)
        for t in np.linspace(0, 1, 90):
            tx = 76 - 18 * math.sin(t * 2.6)
            ty = 118 - t * 68
            r = 8.5 * (1 - 0.62 * t)
            trunk |= np.hypot(xx - tx, yy - ty) <= r
        for bx, by, ex, ey in ((62, 88, 36, 74), (72, 72, 108, 62), (68, 54, 48, 42)):
            for s in np.linspace(0, 1, 40):
                trunk |= np.hypot(xx - (bx + (ex - bx) * s), yy - (by + (ey - by) * s)) <= 3.2 * (1 - 0.4 * s)
        pads = [(38, 68, 22, 11), (108, 58, 24, 11), (72, 36, 28, 13), (52, 46, 18, 9)]
        foliage = np.zeros((sh, sw), bool)
        hi_fol = np.zeros((sh, sw), bool)
        for px, py, rx, ry in pads:
            d = np.hypot((xx - px) / rx, (yy - py) / ry)
            bumpy = d <= 1.0 + 0.14 * np.sin(xx * 0.7 + yy * 0.5)
            foliage |= bumpy
            hi_fol |= bumpy & (yy < py - 1)
        fill = pot | trunk | foliage
        outline = ndimage.binary_dilation(fill, structure=np.array([[0,1,0],[1,1,1],[0,1,0]], bool)) & ~fill
        rgba[trunk] = (116, 76, 48, 255)
        rgba[pot] = (72, 108, 138, 255)
        rgba[foliage] = (52, 128, 64, 255)
        rgba[hi_fol] = (96, 178, 86, 255)
        rgba[outline] = (24, 26, 22, 255)
        return _upscale_pixel_grid(rgba, grid)

    if variant == "feathered_wing":
        grid = 3
        sh, sw = 96, 104
        yy, xx = np.mgrid[0:sh, 0:sw]
        rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
        fill = np.zeros((sh, sw), bool)
        tip_mask = np.zeros((sh, sw), bool)
        for k in range(9):
            ang = -0.15 + k * 0.17
            flen = 72 - k * 4.2
            bx, by = 20, 32 + k * 2.5
            ca, sa = math.cos(ang), math.sin(ang)
            u = (xx - bx) * ca + (yy - by) * sa
            v = -(xx - bx) * sa + (yy - by) * ca
            on = (u >= 0) & (u <= flen) & (np.abs(v) <= 5.2 * (1.0 - 0.55 * (u / flen) ** 2))
            fill |= on
            tip_mask |= on & (u > flen * 0.68)
        shoulder = np.hypot((xx - 26) / 14.0, (yy - 34) / 16.0) <= 1.0
        fill |= shoulder
        outline = ndimage.binary_dilation(fill, structure=np.array([[0,1,0],[1,1,1],[0,1,0]], bool)) & ~fill
        rgba[fill] = (228, 222, 206, 255)
        rgba[tip_mask] = (156, 122, 78, 255)
        rgba[shoulder] = (246, 242, 232, 255)
        rgba[outline] = (34, 28, 32, 255)
        return _upscale_pixel_grid(rgba, grid)

    # Dithered pixel-art enchanted banner/cloak with 1-bit connected checkerboard hem
    grid = 2
    sh, sw = 144, 128
    yy, xx = np.mgrid[0:sh, 0:sw]
    rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
    w_row = 24 + (yy - 18) * 0.28 + 4.0 * np.sin(yy / 9.0)
    in_x = np.abs(xx - 64) <= w_row
    solid = (yy >= 18) & (yy <= 104) & in_x
    # Connected 2x1 / crosshatch dither fringe so every pixel component stays 8-connected to the cloak!
    dither1 = (yy > 104) & (yy <= 116) & in_x & (((xx + yy) % 2 == 0) | ((xx % 3) == 0))
    dither2 = (yy > 116) & (yy <= 126) & in_x & (((xx + yy) % 2 == 0) & ((xx % 2) == (yy % 2)))
    # Connect dither2 upward along columns even-x
    dither2 &= ((xx % 2) == 0)
    clasp = np.hypot(xx - 64, yy - 22) <= 9.0
    fill = solid | dither1 | dither2 | clasp
    rgba[fill] = (72, 64, 148, 255)
    rgba[dither1 | dither2] = (108, 186, 232, 255)
    rgba[clasp] = (232, 188, 72, 255)
    border = solid & (np.abs(np.abs(xx - 64) - w_row) <= 1.6)
    rgba[border] = (28, 24, 52, 255)
    # Clean any isolated 1-cell specks before upscaling so lint is 0
    labels, n = ndimage.label(rgba[..., 3] > 0, structure=np.ones((3, 3), bool))
    if n > 1:
        sizes = np.bincount(labels.ravel())
        rgba[(sizes[labels] < 4) & (labels > 0)] = 0
    return _upscale_pixel_grid(rgba, grid)


# ---------------------------------------------------------------- 10. PLAIN HARD OUTLINES (BINARY ALPHA)

def build_hard_outline(seed: int, variant: str) -> tuple[np.ndarray, np.ndarray]:
    """Binary `{0, 255}` silhouette cutouts with crisp dark/coloured ink outlines (hard-edge controls)."""
    rng = np.random.default_rng(seed)
    h, w = 360, 340
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    if variant == "adult_scholar":
        # Clothed adult scholar bust in high-collar jacket, waistcoat, cravat & spectacles (cel_anime)
        coat = (yy >= 224) & (yy <= 342) & (np.abs(xx - 170) <= 44 + (yy - 224) * 0.62)
        neck = (yy >= 186) & (yy <= 236) & (np.abs(xx - 170) <= 20)
        head = np.hypot((xx - 170) / 44.0, (yy - 142) / 52.0) <= 1.0
        ears = (np.hypot((np.abs(xx - 170) - 44) / 8.0, (yy - 146) / 13.0) <= 1.0)
        hair_back = (np.hypot((xx - 170) / 52.0, (yy - 134) / 58.0) <= 1.0) & (yy <= 182)
        mask = coat | neck | head | ears | hair_back
        fg = np.zeros((h, w, 3), dtype=np.float64)
        fg[hair_back] = (54, 44, 64)
        fg[coat] = (58, 78, 68)
        lapel = coat & (np.abs(xx - 170) <= 24 * (1.0 - (yy - 224) / 118.0))
        fg[lapel] = (238, 232, 218)
        fg[neck | head | ears] = (232, 192, 166)
        # Cel shadow under chin
        fg[neck & (yy < 208)] = (196, 154, 132)
        bangs = head & (yy < 118 + 8 * np.sin(xx / 11.0))
        fg[bangs] = (54, 44, 64)
        # Spectacles & adult features
        glasses = ((np.abs(np.hypot(xx - 153, yy - 142) - 11.5) <= 1.6)
                   | (np.abs(np.hypot(xx - 187, yy - 142) - 11.5) <= 1.6)
                   | ((yy >= 141) & (yy <= 143) & (np.abs(xx - 170) <= 6)))
        eyes = (np.hypot(xx - 153, yy - 142) <= 3.8) | (np.hypot(xx - 187, yy - 142) <= 3.8)
        mouth = (np.abs(yy - 170) <= 1.3) & (np.abs(xx - 170) <= 9)
        fg[glasses] = (186, 148, 68)
        fg[eyes | mouth] = (34, 28, 36)
        rim = mask & ~ndimage.binary_erosion(mask, iterations=3, border_value=0)
        fg[rim] = (28, 24, 32)
        a = np.where(mask, 255, 0).astype(np.uint8)
        return trim_and_clean(_u8(fg), a)

    if variant == "teapot":
        body = np.hypot((xx - 172) / 76.0, (yy - 208) / 64.0) <= 1.0
        lid = np.hypot((xx - 172) / 46.0, (yy - 142) / 14.0) <= 1.0
        knob = np.hypot(xx - 172, yy - 124) <= 10.0
        handle = (np.hypot((xx - 246) / 34.0, (yy - 202) / 42.0) <= 1.0) & ~(np.hypot((xx - 242) / 20.0, (yy - 202) / 28.0) <= 1.0)
        spout = (xx >= 62) & (xx <= 112) & (np.abs((yy - 188) - 0.55 * (xx - 86)) <= 13.0 * (0.55 + 0.45 * (xx - 62) / 50.0))
        foot = (yy >= 262) & (yy <= 278) & (np.abs(xx - 172) <= 44)
        mask = body | lid | knob | handle | spout | foot
        fg = np.full((h, w, 3), (248, 245, 238), dtype=np.float64)
        band = body & (np.abs(yy - 206) <= 12)
        fg[band] = (68, 108, 162)
        rim = mask & ~ndimage.binary_erosion(mask, iterations=3, border_value=0)
        fg[rim] = (26, 24, 30)
        return trim_and_clean(_u8(fg), np.where(mask, 255, 0).astype(np.uint8))

    if variant == "heraldic_shield":
        dx = np.abs(xx - 170.0)
        top_w = 104.0
        taper = np.where(yy < 180, top_w, top_w * np.maximum(0.0, 1.0 - (np.maximum(0.0, yy - 180.0) / 142.0) ** 1.45))
        mask = (yy >= 54) & (yy <= 318) & (dx <= taper)
        fg = np.where((xx < 170)[..., None], np.array([188.0, 48.0, 52.0]), np.array([44.0, 84.0, 148.0]))
        chevron = mask & (np.abs((yy - 166.0) - 0.72 * dx) <= 18.0)
        fg[chevron] = (236, 192, 72)
        border = mask & ~ndimage.binary_erosion(mask, iterations=6, border_value=0)
        outer = mask & ~ndimage.binary_erosion(mask, iterations=3, border_value=0)
        fg[border] = (236, 192, 72)
        fg[outer] = (28, 26, 34)
        return trim_and_clean(_u8(fg), np.where(mask, 255, 0).astype(np.uint8))

    # Painted terracotta amphora with binary cut-paper outline
    noise = fbm_noise(h, w, rng, octaves=4, base_scale=22)
    prof = (72.0 * np.sin(math.pi * np.clip((yy - 112.0) / 196.0, 0.0, 1.0)) ** 0.72
            + 24.0 * np.exp(-((yy - 92.0) / 26.0) ** 2)
            + 34.0 * np.exp(-((yy - 68.0) / 10.0) ** 2))
    body = (yy >= 62) & (yy <= 312) & (np.abs(xx - 170) <= prof)
    handles = ((np.hypot((np.abs(xx - 170) - 56) / 24.0, (yy - 134) / 36.0) <= 1.0)
               & ~(np.hypot((np.abs(xx - 170) - 53) / 13.0, (yy - 134) / 23.0) <= 1.0))
    mask = body | handles
    shade = 0.68 + 0.36 * (1.0 - (xx - 110.0) / 135.0) + 0.16 * (noise - 0.5)
    fg = np.array([192.0, 102.0, 62.0])[None, None, :] * np.clip(shade, 0.45, 1.25)[..., None]
    frieze = body & (np.abs(yy - 196) <= 16)
    fg[frieze] = np.array([48.0, 38.0, 34.0]) * np.clip(shade[frieze, None], 0.7, 1.1)
    rim = mask & ~ndimage.binary_erosion(mask, iterations=2, border_value=0)
    fg[rim] = (42, 28, 24)
    return trim_and_clean(_u8(fg), np.where(mask, 255, 0).astype(np.uint8))


# ---------------------------------------------------------------- CC BY 4.0 PSD EXTRACTOR (REAL ARTIST ALPHA)

_PSD_CACHE: dict[str, dict] = {}


def _load_psd_cached(psd_path: Path) -> dict:
    key = str(psd_path.resolve())
    if key not in _PSD_CACHE:
        import psd
        _PSD_CACHE[key] = psd.read(psd_path)
    return _PSD_CACHE[key]


def scale_straight_rgba(fg_rgb: np.ndarray, alpha: np.ndarray, max_side: int = 360) -> tuple[np.ndarray, np.ndarray]:
    """Premultiplied area downscale of an artist layer so transparent zero-RGB pixels never bleed dark fringes."""
    h, w = alpha.shape
    if max(h, w) <= max_side:
        return bleed_rgb(fg_rgb, alpha), alpha
    scale = max_side / float(max(h, w))
    nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    a_f = alpha.astype(np.float32) / 255.0
    pm = np.concatenate([fg_rgb.astype(np.float32) * a_f[..., None], a_f[..., None] * 255.0], axis=-1)
    chans = [np.asarray(Image.fromarray(pm[..., c]).resize((nw, nh), Image.Resampling.BOX), dtype=np.float64)
             for c in range(4)]
    pm_s = np.stack(chans, axis=-1)
    a_s = np.clip(pm_s[..., 3], 0.0, 255.0)
    a_u8 = _u8(a_s)
    fg_s = np.where(a_s[..., None] > 0.5, pm_s[..., :3] * 255.0 / np.maximum(a_s[..., None], 0.5), 0.0)
    return bleed_rgb(_u8(fg_s), a_u8), a_u8


def extract_psd_element(rig_file: str, layer_names: list[str], *, assets_home: Path,
                        max_side: int = 360, harden_binary: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Extract and stack real artist-authored transparent layers from `Aka.psd` / `Midori.psd` (CC BY 4.0)."""
    psd_path = Path(assets_home) / "data/artpipe/answer_keys" / rig_file
    if not psd_path.is_file():
        raise FileNotFoundError(f"missing artist answer-key PSD: {psd_path}")
    doc = _load_psd_cached(psd_path)
    by_name = {la["name"]: la for la in doc["layers"]}
    selected = [by_name[n] for n in layer_names if n in by_name]
    if not selected:
        raise KeyError(f"none of {layer_names} found in {rig_file}")

    # Crop to union bounding box at native 3500x5500 first for speed and exactness
    ys_all, xs_all = [], []
    for la in selected:
        ys, xs = np.nonzero(la["rgba"][..., 3] > 0)
        if len(xs):
            ys_all.extend([int(ys.min()), int(ys.max())])
            xs_all.extend([int(xs.min()), int(xs.max())])
    y0, y1 = max(0, min(ys_all) - 8), min(doc["height"], max(ys_all) + 9)
    x0, x1 = max(0, min(xs_all) - 8), min(doc["width"], max(xs_all) + 9)

    stack = []
    for la in selected:
        crop = la["rgba"][y0:y1, x0:x1].astype(np.float64)
        a = crop[..., 3] / 255.0
        if la["blend"] == "add" and stack:
            prev_rgb, prev_a = stack[-1]
            stack[-1] = (np.clip(prev_rgb + crop[..., :3] * a[..., None], 0.0, 255.0), prev_a)
        else:
            stack.append((crop[..., :3], a))

    fg, alpha = over_premult_float(stack)
    fg, alpha = scale_straight_rgba(fg, alpha, max_side=max_side)
    if harden_binary:
        alpha = np.where(alpha >= 128, 255, 0).astype(np.uint8)
    return trim_and_clean(fg, alpha)

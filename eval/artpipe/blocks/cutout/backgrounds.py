"""Deterministic background generators for known-answer cutout compositing tests.

Covers all 8 background regimes required by the cutout reliability spec:
- `flat`: uniform backdrop colour well-separated from the subject border.
- `gradient`: smooth 2D luminance and chromatic ramp.
- `noise`: mid-tone backdrop with multi-scale per-pixel grain.
- `busy`: tiled/cropped real texture (`textures/`) or multi-frequency procedural clutter.
- `scene`: real environmental scene plate (`scenes/`).
- `similar_colour`: low-contrast backdrop close in sRGB/perceptual tone to the subject's dominant colour.
- `white_on_white`: high-key `#F7F7FA` pale backdrop.
- `dark_on_dark`: low-key `#101218` dark backdrop.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BACKGROUND_KINDS = (
    "flat",
    "gradient",
    "noise",
    "busy",
    "scene",
    "similar_colour",
    "white_on_white",
    "dark_on_dark",
)


def _seed_int(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")


def dominant_fg_rgb(fg_rgba: np.ndarray) -> np.ndarray:
    """Median sRGB triplet `(3,)` of opaque foreground pixels (`alpha >= 160`)."""
    fg = np.asarray(fg_rgba, dtype=np.uint8)
    mask = fg[..., 3] >= 160
    if not mask.any():
        mask = fg[..., 3] > 16
    if not mask.any():
        return np.array([128, 128, 128], dtype=np.uint8)
    return np.rint(np.median(fg[..., :3][mask], axis=0)).astype(np.uint8)


def _resize_cover(rgb: np.ndarray, h: int, w: int) -> np.ndarray:
    sh, sw = rgb.shape[:2]
    if sh == h and sw == w:
        return rgb.copy()
    scale = max(w / max(1, sw), h / max(1, sh))
    nw = max(w, int(round(sw * scale)))
    nh = max(h, int(round(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    y0 = max(0, (nh - h) // 2)
    x0 = max(0, (nw - w) // 2)
    return resized[y0 : y0 + h, x0 : x0 + w].copy()


def make_background(
    kind: str,
    shape_hw: tuple[int, int],
    *,
    fg_rgba: np.ndarray | None = None,
    seed_key: str = "cutout",
    scene_path: str | Path | None = None,
    texture_path: str | Path | None = None,
) -> np.ndarray:
    """Build a deterministic `(H, W, 3)` uint8 background for `kind`."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    rng = np.random.default_rng(_seed_int(f"{kind}:{seed_key}:{h}x{w}"))
    dom = dominant_fg_rgb(fg_rgba) if fg_rgba is not None else np.array([128, 128, 128], dtype=np.uint8)
    lum = 0.2126 * float(dom[0]) + 0.7152 * float(dom[1]) + 0.0722 * float(dom[2])

    if kind == "flat":
        # Pick the studio backdrop swatch with maximum 5th-percentile separation from foreground pixels
        # (camouflage and extreme luminance keys are tested separately by similar_colour / white_on_white / dark_on_dark).
        swatches = [
            (232, 235, 240),
            (52, 58, 70),
            (182, 214, 194),
            (214, 194, 222),
            (192, 208, 232),
        ]
        if fg_rgba is not None and bool((fg_rgba[..., 3] >= 128).any()):
            fg_pts = fg_rgba[..., :3][fg_rgba[..., 3] >= 128].astype(np.float32)
            if fg_pts.shape[0] > 4096:
                fg_pts = fg_pts[:: max(1, fg_pts.shape[0] // 4096)]
            best_c = swatches[0]
            best_d = -1.0
            for sw in swatches:
                d = float(np.percentile(np.linalg.norm(fg_pts - np.array(sw, dtype=np.float32), axis=1), 2))
                if d > best_d:
                    best_d, best_c = d, sw
            colour = best_c
        else:
            colour = (232, 235, 240) if lum < 165.0 else (52, 58, 70)
        return np.full((h, w, 3), colour, dtype=np.uint8)

    if kind == "white_on_white":
        return np.full((h, w, 3), (248, 248, 251), dtype=np.uint8)

    if kind == "dark_on_dark":
        return np.full((h, w, 3), (16, 18, 24), dtype=np.uint8)

    if kind == "gradient":
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        c0 = np.array([38.0, 62.0, 108.0], dtype=np.float32) if lum > 130.0 else np.array([236.0, 214.0, 186.0], dtype=np.float32)
        c1 = np.array([178.0, 142.0, 198.0], dtype=np.float32) if lum > 130.0 else np.array([132.0, 182.0, 218.0], dtype=np.float32)
        t = np.clip(0.65 * yy + 0.35 * xx, 0.0, 1.0)[..., None]
        arr = c0 * (1.0 - t) + c1 * t
        return np.rint(np.clip(arr, 0.0, 255.0)).astype(np.uint8)

    if kind == "noise":
        base = 72.0 if lum > 140.0 else 188.0
        fine = rng.normal(0.0, 22.0, size=(h, w, 3)).astype(np.float32)
        coarse_h, coarse_w = max(2, h // 8), max(2, w // 8)
        coarse = rng.normal(0.0, 18.0, size=(coarse_h, coarse_w, 3)).astype(np.float32)
        coarse_up = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
        tint = np.array([base - 8.0, base, base + 10.0], dtype=np.float32)
        return np.rint(np.clip(tint + fine + coarse_up, 0.0, 255.0)).astype(np.uint8)

    if kind == "busy":
        if texture_path and Path(texture_path).is_file():
            with Image.open(texture_path) as im:
                tex = np.asarray(im.convert("RGB"), dtype=np.uint8)
            return _resize_cover(tex, h, w)
        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, h, dtype=np.float32),
            np.linspace(0.0, 1.0, w, dtype=np.float32),
            indexing="ij",
        )
        w1 = np.sin(2.0 * np.pi * (7.0 * xx + 5.0 * yy))
        w2 = np.cos(2.0 * np.pi * (13.0 * xx - 9.0 * yy))
        chk = ((np.floor(xx * 18.0) + np.floor(yy * 18.0)) % 2.0) * 2.0 - 1.0
        r = 128.0 + 48.0 * w1 + 26.0 * chk
        g = 122.0 + 44.0 * w2 - 20.0 * w1
        b = 134.0 - 38.0 * w1 + 32.0 * w2
        noise = rng.normal(0.0, 10.0, size=(h, w, 3)).astype(np.float32)
        return np.rint(np.clip(np.dstack((r, g, b)) + noise, 0.0, 255.0)).astype(np.uint8)

    if kind == "scene":
        if scene_path and Path(scene_path).is_file():
            with Image.open(scene_path) as im:
                sc = np.asarray(im.convert("RGB"), dtype=np.uint8)
            return _resize_cover(sc, h, w)
        return make_background("gradient", (h, w), fg_rgba=fg_rgba, seed_key=seed_key)

    if kind == "similar_colour":
        # Shift subject dominant colour by only ~12 levels with subtle spatial wave so border flood-fill fails
        shift = np.array([12.0, -10.0, 14.0], dtype=np.float32) if lum < 210.0 else np.array([-14.0, -12.0, -10.0], dtype=np.float32)
        base_c = np.clip(dom.astype(np.float32) + shift, 8.0, 247.0)
        yy = np.linspace(0.0, np.pi, h, dtype=np.float32)[:, None, None]
        xx = np.linspace(0.0, np.pi, w, dtype=np.float32)[None, :, None]
        wave = 7.0 * np.sin(2.0 * yy) * np.cos(2.0 * xx)
        return np.rint(np.clip(base_c + wave, 0.0, 255.0)).astype(np.uint8)

    raise ValueError(f"Unknown background kind {kind!r}; expected one of {BACKGROUND_KINDS}")

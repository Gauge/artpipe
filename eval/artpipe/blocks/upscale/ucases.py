"""Known-answer inputs for the upscale bench: a truth image, the low-resolution input made from it, and the scale.

The truth is a shipset image (shrunk to at most MAX_SIDE px, cropped to a multiple of 4); the input is the truth
shrunk by `scale` with a premultiplied area filter, so the original before downscaling is the known answer.
Pixel-art sprites use their native sprite as the input and the nearest-neighbour sprite as the truth.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import umetrics as metrics

MAX_SIDE = 512
SCALES = (2, 4)
HIDDEN = ("zero", "kept")
STANDARD_STYLES = ("photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "line_art", "toon_3d", "pixel_art")
PER_GROUP = 2          # cases per (style, subject)
ALPHA_PER_GROUP = 1    # of those, the ones that also run as RGBA cutouts
SPRITES = 12           # native pixel-art sprites
TILES = 4              # periodic tiles
TEXTURES = 4


def load_rgba(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGBA"))


def _shrink(rgba: np.ndarray) -> np.ndarray:
    h, w = rgba.shape[:2]
    f = min(1.0, MAX_SIDE / max(h, w))
    if f < 1.0:
        size = (max(4, round(w * f)), max(4, round(h * f)))
        rgba = metrics.unpremult(cv2.resize(metrics.premult(rgba), size, interpolation=cv2.INTER_AREA))
    h, w = rgba.shape[:2]
    return np.ascontiguousarray(rgba[: h // 4 * 4, : w // 4 * 4])


def _hide(lr: np.ndarray, kept_rgb: np.ndarray | None) -> np.ndarray:
    """Colour under alpha 0: zero, or the original backdrop colour (`kept_rgb`, area-shrunk with the image)."""
    out = lr.copy()
    hidden = out[..., 3] == 0
    out[..., :3][hidden] = 0 if kept_rgb is None else kept_rgb[hidden]
    return out


@lru_cache(maxsize=64)
def prepare(image: str, cutout: str | None, kind: str, scale: int, hidden: str = "zero",
            native: str | None = None, origin: tuple = (0, 0)) -> dict:
    """-> {"truth": RGBA, "lr": RGBA, "scale": int}. `kind` is photo (opaque), alpha (cutout alpha added) or sprite."""
    if kind == "sprite":
        lr = load_rgba(native)
        truth = sprite_truth(load_rgba(image), lr, origin, scale)
        return {"truth": truth, "lr": lr, "scale": scale}
    rgba = load_rgba(image)
    if kind == "alpha":
        a = load_rgba(cutout)[..., 3]
        if a.shape != rgba.shape[:2]:
            a = cv2.resize(a, (rgba.shape[1], rgba.shape[0]), interpolation=cv2.INTER_AREA)
        rgba = rgba.copy()
        rgba[..., 3] = a
    else:
        rgba[..., 3] = 255
    truth = _shrink(rgba)
    lr = metrics.area_down(truth, scale)
    if kind == "alpha":
        kept = None
        if hidden == "kept":
            kept = cv2.resize(truth[..., :3], (lr.shape[1], lr.shape[0]), interpolation=cv2.INTER_AREA)
        lr = _hide(lr, kept)
    return {"truth": truth, "lr": lr, "scale": scale}


def input_path(root: Path, lr: np.ndarray, alpha: bool) -> Path:
    """The input image as a PNG, named by its pixels (RGB when opaque, so a model step sees a plain image)."""
    arr = lr if alpha else lr[..., :3]
    key = hashlib.sha256(arr.tobytes() + str(arr.shape).encode()).hexdigest()[:20]
    path = root / f"{key}.png"
    if not path.is_file():
        root.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(path)
    return path


def sprite_truth(img: np.ndarray, lr: np.ndarray, origin=None, g=None):
    """The part of a sprite image that is `lr` repeated g x g: searched over the margin, `origin` tried first.
    Returns the cropped array, or None when no placement matches exactly."""
    h, w = lr.shape[:2]
    gs = [g] if g else range(max(1, min(img.shape[0] // h, img.shape[1] // w)), 1, -1)
    for g in gs:
        up = np.repeat(np.repeat(lr, g, 0), g, 1)
        sy, sx = img.shape[0] - h * g, img.shape[1] - w * g
        if sy < 0 or sx < 0 or sy > 24 or sx > 24:
            continue
        spots = [tuple(origin)] if origin else []
        spots += [(x, y) for y in range(sy + 1) for x in range(sx + 1)]
        for ox, oy in spots:
            if ox <= sx and oy <= sy and (img[oy:oy + h * g, ox:ox + w * g] == up).all():
                return np.ascontiguousarray(img[oy:oy + h * g, ox:ox + w * g])
    return None


def _native_ok(case: dict) -> bool:
    """A sprite whose grid region is exactly its native sprite repeated g x g (so nearest is the known answer)."""
    p = case["props"]
    native = (case.get("files") or {}).get("truth")
    if not p.get("grid") or p.get("blurred") or not native or not 2 <= p["grid"] <= 8:
        return False
    truth = sprite_truth(load_rgba(case["image"]), load_rgba(native), tuple(p.get("grid_origin") or (0, 0)), p["grid"])
    return truth is not None


def select(cases: list[dict]) -> list[dict]:
    """The bench inputs: dicts with `case`, `kind`, `style`, `subject`, `scales`, `alphas` (alpha variants)."""
    out = []
    groups: dict[tuple, list[dict]] = {}
    for c in cases:
        if c["set"] in ("chars", "objects", "scenes", "pixelchars") and c["style"] in STANDARD_STYLES:
            groups.setdefault((c["style"], c["subject"]), []).append(c)
    for (style, subject), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda c: c["id"])[:PER_GROUP]
        for n, c in enumerate(rows):
            out.append({"case": c["id"], "kind": "photo", "scales": SCALES, "style": style, "subject": subject})
            if subject in ("character", "object") and n < ALPHA_PER_GROUP and c.get("cutout"):
                out.append({"case": c["id"], "kind": "alpha", "scales": SCALES, "style": style, "subject": subject})
    sprites = sorted((c for c in cases if c["set"] in ("pixel", "pixelgen", "derived") and c["style"] == "pixel_art"
                      and _native_ok(c)), key=lambda c: c["id"])
    step = max(1, len(sprites) // SPRITES)
    for c in sprites[::step][:SPRITES]:
        out.append({"case": c["id"], "kind": "sprite", "scales": (c["props"]["grid"],), "style": "pixel_art",
                    "subject": c["subject"], "origin": tuple(c["props"].get("grid_origin") or (0, 0))})
    for sub, n in (("tiles", TILES), ("textures", TEXTURES)):
        rows = sorted((c for c in cases if c["set"] == sub), key=lambda c: c["id"])
        for c in rows[:n]:
            out.append({"case": c["id"], "kind": "photo", "scales": SCALES, "style": c["style"],
                        "subject": c["subject"], "periodic": bool(c["props"].get("periodic"))})
    return out

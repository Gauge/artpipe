"""Measures for `line_split` against known line and colour layers. Limits are in `LIMITS`; ΔE is CIE76.

- `recall`: share of true stroke pixels (coverage >= 0.5) found; `precision`: share of found stroke pixels within one
  pixel of a true stroke.
- `alpha_err`: mean coverage error over the union of both strokes.
- `under_de`: mean colour error of the filled colour layer under true strokes, allowing the unseen meeting line of two
  fills to lie `slack` pixels away (one cell for pixel art); `halo_de`: the same on the two pixels
  around them, where a leftover line edge shows.
- `line_de`: median colour error of the line layer on solid stroke pixels.
- `recomposite`: largest 8-bit error of the stack against the input.
- `decision`: 1 when `has_line_art` equals the key.
"""

from __future__ import annotations

import numpy as np

LIMITS = {"recall": (">=", 0.90), "precision": (">=", 0.90), "alpha_err": ("<=", 0.20), "under_de": ("<=", 8.0),
          "halo_de": ("<=", 4.0), "line_de": ("<=", 6.0), "recomposite": ("<=", 0), "decision": ("==", 1)}
# plant -> the check that must catch it
PLANTS = {"dropped": "recall", "extra": "precision", "fat": "alpha_err", "smeared": "under_de", "halo": "halo_de",
          "blackened": "line_de", "broken": "recomposite", "denied": "decision"}


def _lab(rgb):
    import cv2
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _de(a, b):
    return np.linalg.norm(_lab(a) - _lab(b), axis=-1)


def _grow(mask, r):
    import cv2
    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) > 0


def _nearby_de(got, want, r):
    """Colour error against the best match within r pixels: where two fills meet under a stroke cannot be seen."""
    best = _de(got, want)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy or dx:
                best = np.minimum(best, _de(got, np.roll(want, (dy, dx), (0, 1))))
    return best


def _solids(ts):
    """Ink areas over three strokes wide (black hair, massed foliage), grown by 2 px: either layer may hold them."""
    import cv2
    import line_split

    k = int(3 * line_split.stroke_width(ts) + 2) | 1
    wide = cv2.morphologyEx(ts.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return _grow(wide > 0, 2 + k // 4)


def measure(lines, color, image, true_lines, true_color, slack=1):
    import line_split

    t, p = true_lines[..., 3] / 255.0, lines[..., 3] / 255.0
    ts, ps = t >= 0.5, p >= 0.5
    counted = ~_solids(ts)
    ts, ps = ts & counted, ps & counted
    body = true_color[..., 3] >= 128
    union = ((t > 0.05) | (p > 0.05)) & counted
    de = _de(color[..., :3], true_color[..., :3])
    near = _nearby_de(color[..., :3], true_color[..., :3], slack)
    under = ts & body & (color[..., 3] > 0)
    halo = _grow(ts, 2) & ~ts & counted & body & (color[..., 3] > 0)
    solid = (t >= 0.95) & ps
    return {"recall": float((ps & ts).sum() / max(1, ts.sum())),
            "precision": float((ps & _grow(ts, 1)).sum() / max(1, ps.sum())),
            "alpha_err": float(np.abs(t - p)[union].mean()) if union.any() else 0.0,
            "under_de": float(near[under].mean()) if under.any() else 0.0,
            "halo_de": float(de[halo].mean()) if halo.any() else 0.0,
            "line_de": float(np.median(_de(lines[..., :3], true_lines[..., :3])[solid])) if solid.any() else 100.0,
            "recomposite": line_split.recomposite_error(lines, color, image)["max"]}


def checks(values):
    return [{"name": k, "value": round(float(v), 4), "op": LIMITS[k][0], "limit": LIMITS[k][1]} for k, v in values.items()]


def plant(kind, true_lines, true_color):
    """(lines, color, has_line_art) with one defect in an otherwise perfect answer."""
    import cv2

    lines, color, said = true_lines.copy(), true_color.copy(), True
    h, w = lines.shape[:2]
    on = lines[..., 3] >= 128
    if kind == "dropped":
        lines[:, : int(np.quantile(np.nonzero(on)[1], 0.2))] = 0
    elif kind == "extra":
        ys, xs = np.nonzero(on)
        for f in np.linspace(0.02, 0.98, 25):
            cv2.line(lines, (0, int(f * h)), (w, int(f * h)), (10, 10, 10, 255), max(2, int(on.sum() / (60 * w))))
    elif kind == "fat":
        big = cv2.dilate(lines, np.ones((5, 5), np.uint8))
        lines = np.where(lines[..., 3:] > 0, np.dstack([lines[..., :3], big[..., 3]]), big)
    elif kind == "smeared":
        blur = cv2.GaussianBlur(color[..., :3], (0, 0), 25)
        dark = blur * 0.8
        color[on, :3] = dark[on].astype(np.uint8)
    elif kind == "halo":
        ring = _grow(on, 2) & ~on
        color[ring, :3] = (color[ring, :3] * 0.72).astype(np.uint8)
    elif kind == "blackened":
        lines[..., :3] = np.where(lines[..., 3:] > 0, 255 - lines[..., :3] // 2, 0)
    elif kind == "broken":
        color = np.roll(color, 1, axis=1)
    elif kind == "denied":
        said = False
    return lines, color, said

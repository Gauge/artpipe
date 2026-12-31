"""Answer-key pictures for `line_split`: known strokes over a known line-free colour layer (CPU, deterministic).

`drawn_case` draws shapes with their own fills and strokes. `inked_case` takes a real line drawing, lifts its ink as
coverage, recolours it and puts it over flats filled into the drawing's own regions. Both return
`{"image", "lines", "color", "vars"}`, straight RGBA uint8, with `image` the exact 8-bit stack of the two layers.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import line_split  # noqa: E402

STYLES = ("cel_anime", "flat_vector", "painterly", "photoreal", "pixel_art")
INKS = ("black", "brown", "per_shape", "navy_on_dark")
WIDTHS = (1.2, 2, 3.5, 6, 10)
LICENCE = "CC0-1.0 (project procedural answer key, eval/artpipe/blocks/linesplit/line_scenes.py)"
SS = 4


def _smooth_noise(h, w, rng, cell):
    small = rng.random((h // cell + 3, w // cell + 3)).astype(np.float32)
    import cv2
    return cv2.resize(small, None, fx=cell, fy=cell, interpolation=cv2.INTER_CUBIC)[:h, :w]


def _blob(rng, cx, cy, r, n=9, wobble=0.25):
    """Closed smooth outline through n radial points (Catmull-Rom)."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(-0.15, 0.15, n)
    rad = r * (1 + rng.uniform(-wobble, wobble, n))
    p = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang) * rng.uniform(0.8, 1.3)], 1)
    return _curve(p, closed=True)


def _curve(p, closed=False, steps=16):
    n = len(p)
    out = []
    for i in range(n if closed else n - 1):
        a, b, c, d = (p[(i + k) % n] if closed else p[min(max(i + k, 0), n - 1)] for k in (-1, 0, 1, 2))
        t = np.linspace(0, 1, steps, endpoint=False)[:, None]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - 3 * c + d - a) * t ** 3))
    return np.concatenate(out + ([] if closed else [p[-1:]]))


def _cover(size, draw, aa):
    """Coverage 0..1 of what `draw(canvas, scale)` paints on a supersampled uint8 canvas."""
    import cv2

    w, h = size
    s = SS if aa else 1
    big = np.zeros((h * s, w * s), np.uint8)
    draw(big, s)
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 if s > 1 else big / np.float32(255)


def _fill(points):
    import cv2
    return lambda im, s: cv2.fillPoly(im, [np.int32(np.rint(points * s))], 255)


def _stroke(points, width, taper, closed):
    import cv2

    def draw(im, s):
        pts = np.concatenate([points, points[:1]]) if closed else points
        n = len(pts) - 1
        for i in range(n):
            t = i / max(1, n)
            k = width * (1 - 0.7 * abs(2 * t - 1) ** 2 if taper else 1)
            cv2.line(im, tuple(int(round(v * s)) for v in pts[i]), tuple(int(round(v * s)) for v in pts[i + 1]), 255,
                     max(1, int(round(k * s))))
    return draw


def _paint(h, w, base, style, rng, photo):
    """Line-free fill of one shape over the whole canvas, float RGB."""
    out = np.empty((h, w, 3), np.float32)
    out[:] = base
    if style in ("cel_anime", "pixel_art"):
        yy, xx = np.mgrid[0:h, 0:w]
        side = (xx - w / 2) * rng.uniform(-1, 1) + (yy - h / 2) * rng.uniform(0.2, 1) > rng.uniform(-0.1, 0.2) * h
        out[side] *= 0.74
    elif style == "painterly":
        out *= (0.8 + 0.35 * _smooth_noise(h, w, rng, 7) + 0.12 * _smooth_noise(h, w, rng, 23))[..., None]
    elif style == "photoreal":
        tone = photo.astype(np.float32) / max(1.0, float(photo.mean()))
        out = 0.55 * out * np.clip(tone, 0.4, 1.7) + 0.45 * photo
    return np.clip(out, 0, 255)


def drawn_case(seed, *, style, ink, width, layer, size=(512, 512), photo=None):
    """Shapes with strokes on their outlines and inner detail strokes. `layer`: transparent outside the figure."""
    rng = np.random.default_rng(seed)
    cell = 4 if style == "pixel_art" else 1
    w, h = size[0] // cell, size[1] // cell
    aa = cell == 1
    k = max(1, round(width / cell)) if cell > 1 else width
    if photo is not None:
        photo = np.asarray(Image.fromarray(photo).resize((w, h), Image.Resampling.LANCZOS))
    dark = ink == "navy_on_dark"
    span = (38, 95) if dark else (95, 245)
    colour = np.empty((h, w, 3), np.float32)
    colour[:] = _paint(h, w, rng.integers(150, 240, 3), style, rng, photo)
    alpha = np.zeros((h, w), np.float32) if layer else np.ones((h, w), np.float32)
    lines_a, lines_rgb = np.zeros((h, w), np.float32), np.zeros((h, w, 3), np.float32)
    named = {"black": (12, 10, 14), "brown": (92, 46, 28), "navy_on_dark": (6, 6, 14)}
    for i in range(int(rng.integers(5, 8))):
        r = rng.uniform(0.1, 0.24) * min(w, h)
        pts = _blob(rng, rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h, r)
        base = rng.integers(*span, 3).astype(np.float32)
        tone = np.asarray(named.get(ink, base * 0.32), np.float32)
        body = _cover((w, h), _fill(pts), False)[..., None]         # fills meet hard under the stroke
        colour = colour * (1 - body) + _paint(h, w, base, style, rng, photo) * body
        alpha = np.maximum(alpha, body[..., 0])
        lines_a *= 1 - body[..., 0]                                 # a nearer shape hides older strokes
        strokes = [_cover((w, h), _stroke(pts, k, False, True), aa)]
        for _ in range(int(rng.integers(1, 4))):
            q = np.stack([rng.uniform(-0.45, 0.45, 4) * r + pts[:, 0].mean(), rng.uniform(-0.45, 0.45, 4) * r + pts[:, 1].mean()], 1)
            strokes.append(_cover((w, h), _stroke(_curve(q), k, cell == 1, False), aa) * (body[..., 0] > 0))
        a = np.maximum.reduce(strokes)
        lines_rgb = np.where(a[..., None] > 0, (tone * a[..., None] + lines_rgb * (lines_a * (1 - a))[..., None])
                             / np.maximum(a + lines_a * (1 - a), 1e-6)[..., None], lines_rgb)
        lines_a = a + lines_a * (1 - a)
    return _finish(colour, alpha, lines_rgb, lines_a, cell,
                   {"style": style, "ink": ink, "width": width, "layer": bool(layer), "source": "drawn"})


def _finish(colour, alpha, lines_rgb, lines_a, cell, vars_):
    q = lambda x: np.clip(np.rint(x), 0, 255).astype(np.uint8)  # noqa: E731
    lines = np.dstack([q(lines_rgb), q(lines_a * 255)])
    color = np.dstack([q(colour), q(alpha * 255)])
    if cell > 1:
        lines[..., 3] = np.where(lines[..., 3] >= 128, 255, 0)
        lines, color = (np.repeat(np.repeat(x, cell, 0), cell, 1) for x in (lines, color))
    lines[lines[..., 3] == 0] = 0
    return {"image": line_split.stack(lines, color), "lines": lines, "color": color, "vars": vars_}


def inked_case(seed, drawing, *, style, ink, photo=None):
    """A real line drawing (dark ink on light paper) over fills placed in its own regions."""
    import cv2

    rng = np.random.default_rng(seed)
    lum = cv2.cvtColor(drawing, cv2.COLOR_RGB2GRAY).astype(np.float32)
    paper = float(np.median(lum[lum > 200]))
    a = np.clip((paper - 6 - lum) / (paper - 6 - np.percentile(lum, 0.5)), 0, 1)
    h, w = lum.shape
    free = (a < 0.35).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    iy, ix = line_split.nearest_index((labels > 0) & (stats[labels, cv2.CC_STAT_AREA] >= 30))
    labels = labels[iy, ix]
    dark = ink == "navy_on_dark"
    table = rng.integers(*((38, 95) if dark else (110, 245)), (n, 3)).astype(np.float32)
    shade = _paint(h, w, (200, 200, 200), style, rng, photo if photo is None else cv2.resize(photo, (w, h))) / 200
    colour = np.clip(table[labels] * shade, 0, 255)
    if ink == "per_shape":
        tone = cv2.blur(table[labels] * 0.32, (15, 15))
    else:
        tone = np.empty((h, w, 3), np.float32)
        tone[:] = {"black": (12, 10, 14), "brown": (92, 46, 28), "navy_on_dark": (6, 6, 14)}[ink]
    return _finish(colour, np.ones((h, w), np.float32), tone, a, 1,
                   {"style": style, "ink": ink, "width": 0, "layer": False, "source": "drawing"})

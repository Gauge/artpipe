"""Answer-key layered scenes and characters for the layering bench (CPU, deterministic).

Every case is composed from known full-canvas RGBA layers, so the truth for each visible mask, each
amodal layer, the draw order, the hidden region of every layer (own alpha covered by nearer layers) and
the hidden pixels themselves is exact. Characters follow the rig part schema in `layerset.py`:
back hair, body, neck, face base, ears, eye whites, irises, highlights, lids, brows, mouth inside,
teeth, lips, side and front hair, arms split at the elbow, hands, clothing, an accessory and a
face shadow on its own Multiply layer.

`scene_case(seed, ...)` and `character_case(seed, ...)` return a `Case` whose `truth` is a LayerSet
with `completed` set to each layer's hidden mask; `compose_case(layers, ...)` builds a case from any
caller-supplied RGBA layers (frozen cutouts, generated part sheets). `write_case` saves a case as a
PNG stack plus `source.png` and returns its `artpipe.block_cases/1` row.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layerset  # noqa: E402

STYLES = ("flat", "cel", "soft", "line_art", "pixel_art", "textured")
BACKGROUNDS = ("flat", "gradient", "noise", "stripes")
EDGES = ("hard", "antialiased", "hair", "semi")
LICENCE = "CC0-1.0 (project procedural layered known-answer fixture, eval/artpipe/blocks/layers/layer_scenes.py)"
SS = 4  # supersampling factor for anti-aliased shapes


@dataclass
class Case:
    id: str
    subject: str
    style: str
    background: str
    edge: str
    seed: int
    truth: "layerset.LayerSet"
    source: np.ndarray
    vars: dict = field(default_factory=dict)


# -- drawing helpers -----------------------------------------------------------------------------
def _alpha(size, draw, *, aa=True):
    """Coverage (H, W) uint8 of shapes drawn by `draw(ImageDraw, scale)` in white."""
    w, h = size
    s = SS if aa else 1
    im = Image.new("L", (w * s, h * s), 0)
    draw(ImageDraw.Draw(im), s)
    if s > 1:
        im = im.resize((w, h), Image.Resampling.BOX)
    return np.asarray(im, dtype=np.uint8)


def _ellipse(cx, cy, rx, ry):
    return lambda d, s: d.ellipse([(cx - rx) * s, (cy - ry) * s, (cx + rx) * s, (cy + ry) * s], fill=255)


def _poly(points):
    return lambda d, s: d.polygon([(x * s, y * s) for x, y in points], fill=255)


def _rect(x0, y0, x1, y1):
    return lambda d, s: d.rectangle([x0 * s, y0 * s, x1 * s - 1, y1 * s - 1], fill=255)


def _limb(x0, y0, x1, y1, r):
    """Capsule from (x0, y0) to (x1, y1) with radius r."""
    def draw(d, s):
        d.line([(x0 * s, y0 * s), (x1 * s, y1 * s)], fill=255, width=max(1, int(round(2 * r * s))))
        for x, y in ((x0, y0), (x1, y1)):
            d.ellipse([(x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s], fill=255)
    return draw


def _arc_band(cx, cy, rx, ry, start, end, width):
    def draw(d, s):
        d.arc([(cx - rx) * s, (cy - ry) * s, (cx + rx) * s, (cy + ry) * s], start, end, fill=255,
              width=max(1, int(round(width * s))))
    return draw


def _union(*draws):
    def draw(d, s):
        for fn in draws:
            fn(d, s)
    return draw


def _noise(h, w, rng, scale=8):
    small = rng.random((max(2, h // scale + 2), max(2, w // scale + 2)))
    big = ndimage.zoom(small, (h / (small.shape[0] - 1), w / (small.shape[1] - 1)), order=3)
    return np.clip(big[:h, :w], 0, 1)


def _clip_rgb(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _paint(alpha, rgb, style, rng, *, light=(-1.0, -1.0), outline=None):
    """Fill a coverage mask with `rgb` in a style; returns (H, W, 4) uint8 straight RGBA."""
    h, w = alpha.shape
    base = np.empty((h, w, 3), np.float64)
    base[:] = rgb
    inside = alpha > 0
    if style in ("cel", "soft") and inside.any():
        ys, xs = np.nonzero(inside)
        cy, cx = ys.mean(), xs.mean()
        span = max(4.0, float(max(np.ptp(ys), np.ptp(xs))) / 2.0)
        yy, xx = np.mgrid[0:h, 0:w]
        t = ((xx - cx) * light[0] + (yy - cy) * light[1]) / (span * math.hypot(*light))
        if style == "cel":
            shade = np.where(t < -0.25, 0.72, 1.0)
        else:
            shade = np.clip(1.0 - 0.35 * (t + 1.0) / 2.0 - 0.0, 0.6, 1.0)
        base *= shade[..., None]
    elif style == "textured":
        base *= (0.82 + 0.3 * _noise(h, w, rng, scale=4))[..., None]
    elif style == "line_art":
        base[:] = (250, 250, 248)
    if outline is None:
        outline = style in ("cel", "line_art")
    if outline:
        width = 2 if style == "line_art" else 1
        solid = alpha >= 128
        line = solid & ~ndimage.binary_erosion(solid, iterations=width, border_value=0)
        ink = (30, 26, 34)
        base[line] = ink
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = _clip_rgb(base)
    out[..., 3] = alpha
    return out


def _background(size, kind, rng, palette):
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    a, b = np.asarray(palette[0], float), np.asarray(palette[1], float)
    if kind == "flat":
        t = np.zeros((h, w))
    elif kind == "gradient":
        t = yy / max(1, h - 1)
    elif kind == "noise":
        t = _noise(h, w, rng, scale=6)
    else:  # stripes: diagonal bands make any blur or wrong fill measurable
        period = max(6, w // 12)
        t = ((xx + yy) % period < period / 2).astype(np.float64)
    rgb = a[None, None] * (1 - t[..., None]) + b[None, None] * t[..., None]
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = _clip_rgb(rgb)
    out[..., 3] = 255
    return out


def _hue(rng, lo=60, hi=220):
    return tuple(int(v) for v in rng.integers(lo, hi, size=3))


def _strands(alpha, rng, count=18, length=6):
    """Soften the lower edge of hair into fractional strands (hair edge regime)."""
    h, w = alpha.shape
    out = alpha.astype(np.float64)
    solid = alpha >= 128
    ys, xs = np.nonzero(solid)
    if not len(xs):
        return alpha
    for _ in range(count):
        i = int(rng.integers(len(xs)))
        x, y = int(xs[i]), int(ys[i])
        while y + 1 < h and solid[y + 1, x]:
            y += 1
        for k in range(1, length + 1):
            if y + k >= h:
                break
            out[y + k, x] = max(out[y + k, x], 255.0 * (1 - k / (length + 1)))
    return _clip_rgb(out)


# -- case assembly -------------------------------------------------------------------------------
def compose_case(layers, size, *, case_id, subject, style, background, edge, seed, profile="generic", vars=None):
    """Build a Case from caller layers: list of dicts {name, rgba, group?, role?, blend?, opacity?, extra?} back to front."""
    w, h = size
    truth = layerset.LayerSet(w, h, profile=profile, source={"name": case_id, "kind": "procedural", "seed": seed})
    layers = [row for row in layers if np.any(row["rgba"][..., 3])]  # tiny parts can vanish in pixel art
    for i, row in enumerate(layers):
        truth.add(row["name"], row["rgba"], group=row.get("group", ()), z=float(i), role=row.get("role", "element"),
                  blend=row.get("blend", "normal"), opacity=row.get("opacity", 1.0), side=row.get("side"),
                  source={"kind": "answer_key", "builder": "layer_scenes.py", "seed": seed}, extra=row.get("extra"))
    hidden = truth.hidden_masks()
    for layer in truth.layers:
        layer.completed = hidden[layer.name] if layer.blend == "normal" else np.zeros((h, w), bool)
    source = truth.composite()
    return Case(case_id, subject, style, background, edge, seed, truth, source,
                {"style": style, "subject": subject, "background": background, "edge": edge, **(vars or {})})


def _pixelate(layers, factor):
    """Render pixel art: nearest downsample, binary alpha, nearest upsample."""
    out = []
    for row in layers:
        rgba = row["rgba"]
        h, w = rgba.shape[:2]
        small = rgba[factor // 2::factor, factor // 2::factor].copy()
        small[..., 3] = np.where(small[..., 3] >= 128, 255, 0)
        big = np.repeat(np.repeat(small, factor, 0), factor, 1)[:h, :w]
        pad = np.zeros_like(rgba)
        pad[:big.shape[0], :big.shape[1]] = big
        out.append({**row, "rgba": pad})
    return out


def _finish(layers, style, edge, rng):
    if edge == "hard" or style == "pixel_art":
        for row in layers:
            if row.get("blend", "normal") == "normal" and row["name"] != "background":
                row["rgba"][..., 3] = np.where(row["rgba"][..., 3] >= 128, 255, 0)
    if style == "pixel_art":
        layers = _pixelate(layers, 4)
    for row in layers:
        # Colour bleeds past each edge, as an artist's layer would; alpha is untouched.
        row["rgba"] = layerset.bleed_colour(row["rgba"], 2)
    return layers


def scene_case(seed, *, size=(256, 160), style="flat", background="stripes", edge="antialiased", occlusion=0.3):
    """Background, ground, two or three props, a figure with a Multiply cast shadow, optional glass pane."""
    rng = np.random.default_rng(seed)
    w, h = size
    aa = edge != "hard"
    sky = (_hue(rng, 120, 240), _hue(rng, 80, 200))
    layers = [{"name": "background", "rgba": _background(size, background, rng, sky), "role": "background",
               "group": ("backdrop",)}]
    gy = int(h * 0.68)
    wave = [(x, gy + 4 * math.sin(x / max(8, w / 6) + seed)) for x in range(0, w + 8, 8)]
    ground = _alpha(size, _poly([(0, h), *wave, (w, h)]), aa=aa)
    layers.append({"name": "ground", "rgba": _paint(ground, _hue(rng, 60, 160), "textured" if style == "textured" else style,
                                                    rng, outline=False), "role": "element", "group": ("backdrop",)})
    span = max(0.15, min(0.85, occlusion))
    hx = int(rng.integers(int(w * 0.08), int(w * 0.3)))
    house = _alpha(size, _union(_rect(hx, gy - h * 0.32, hx + w * 0.22, gy + 6),
                                _poly([(hx - 6, gy - h * 0.32), (hx + w * 0.11, gy - h * 0.5), (hx + w * 0.22 + 6, gy - h * 0.32)])), aa=aa)
    layers.append({"name": "house", "rgba": _paint(house, _hue(rng), style, rng), "group": ("midground",)})
    tx = hx + w * 0.22 * (1 - span) + w * 0.06
    crown = _alpha(size, _ellipse(tx + w * 0.06, gy - h * 0.38, w * 0.09, h * 0.16), aa=aa)
    trunk = _alpha(size, _rect(tx + w * 0.045, gy - h * 0.26, tx + w * 0.075, gy + 8), aa=aa)
    layers.append({"name": "tree_trunk", "rgba": _paint(trunk, (110, 80, 50), style, rng), "group": ("midground", "tree")})
    layers.append({"name": "tree_crown", "rgba": _paint(crown, _hue(rng, 40, 170), style, rng), "group": ("midground", "tree")})
    fx = int(w * 0.62 + rng.integers(-8, 8))
    shadow = _alpha(size, _ellipse(fx + w * 0.05, gy + h * 0.2, w * 0.1, h * 0.035), aa=True)
    srgba = np.zeros((h, w, 4), np.uint8)
    srgba[..., :3] = (40, 36, 60)
    srgba[..., 3] = (shadow.astype(np.uint16) * 140 // 255).astype(np.uint8)
    layers.append({"name": "cast_shadow", "rgba": srgba, "role": "shadow", "blend": "multiply", "group": ("foreground",)})
    body = _alpha(size, _limb(fx + w * 0.05, gy - h * 0.2, fx + w * 0.05, gy + h * 0.16, w * 0.045), aa=aa)
    head = _alpha(size, _ellipse(fx + w * 0.05, gy - h * 0.31, w * 0.04, w * 0.04), aa=aa)
    if edge == "hair":
        head = _strands(np.maximum(head, _alpha(size, _ellipse(fx + w * 0.05, gy - h * 0.33, w * 0.05, w * 0.045), aa=aa)), rng)
    figure = np.maximum(body, head)
    layers.append({"name": "figure", "rgba": _paint(figure, _hue(rng), style, rng), "role": "figure", "group": ("foreground",)})
    rx = int(w * 0.8)
    rock = _alpha(size, _ellipse(rx, gy + h * 0.12, w * 0.12, h * 0.09), aa=aa)
    layers.append({"name": "rock", "rgba": _paint(rock, _hue(rng, 90, 150), style, rng), "group": ("foreground",)})
    if edge == "semi":
        pane = _alpha(size, _rect(fx - w * 0.06, gy - h * 0.45, fx + w * 0.2, gy - h * 0.05), aa=True)
        prgba = np.zeros((h, w, 4), np.uint8)
        prgba[..., :3] = (200, 230, 250)
        prgba[..., 3] = (pane.astype(np.uint16) * 110 // 255).astype(np.uint8)
        layers.append({"name": "glass", "rgba": prgba, "role": "effect", "group": ("foreground",)})
    layers = _finish(layers, style, edge, rng)
    cid = f"scene_{style}_{background}_{edge}_{seed}"
    return compose_case(layers, size, case_id=cid, subject="scene", style=style, background=background, edge=edge,
                        seed=seed, profile="scene", vars={"occlusion": round(span, 2)})


def character_case(seed, *, size=(192, 224), style="cel", background="gradient", edge="antialiased"):
    """A front-view character split into the rig part schema, every part complete under its occluders."""
    rng = np.random.default_rng(seed)
    w, h = size
    aa = edge != "hard"
    A = lambda fn: _alpha(size, fn, aa=aa)  # noqa: E731
    cx = w / 2 + rng.uniform(-w * 0.03, w * 0.03)
    hy, r = h * 0.3, w * 0.17
    skin = tuple(int(v) for v in rng.integers([215, 170, 140], [250, 205, 180]))
    hair = _hue(rng, 30, 200)
    cloth = _hue(rng, 40, 210)
    eye = _hue(rng, 20, 200)
    layers = [{"name": "background", "rgba": _background(size, background, rng, (_hue(rng, 150, 240), _hue(rng, 100, 220))),
               "role": "background", "group": ("backdrop",)}]

    def part(name, alpha, colour, *, st=None, outline=None, **kw):
        group = layerset.RIG_INDEX[layerset.schema_part(name)][0]
        layers.append({"name": name, "rgba": _paint(alpha, colour, st or style, rng, outline=outline), "role": "part",
                       "group": group, "side": name[-1] if name[-2:] in ("_l", "_r") else None, **kw})

    back = A(_ellipse(cx, hy + r * 0.9, r * 1.25, r * 1.9))
    part("hair_back", _strands(back, rng) if edge == "hair" else back, hair)
    sy = h * 0.56
    part("torso", A(_poly([(cx - r * 1.2, sy), (cx + r * 1.2, sy), (cx + r * 1.0, h), (cx - r * 1.0, h)])), skin)
    part("neck", A(_rect(cx - r * 0.3, hy + r * 0.4, cx + r * 0.3, sy + r * 0.2)), skin)
    part("top", A(_poly([(cx - r * 1.25, sy + r * 0.1), (cx - r * 0.25, sy), (cx, sy + r * 0.45), (cx + r * 0.25, sy),
                         (cx + r * 1.25, sy + r * 0.1), (cx + r * 1.05, h), (cx - r * 1.05, h)])), cloth)
    for side, sgn in (("r", -1), ("l", 1)):  # character's right is the viewer's left
        shx, shy = cx + sgn * r * 1.15, sy + r * 0.25
        ex, ey = shx + sgn * r * 0.25, shy + r * 1.3
        wx, wy = ex - sgn * r * 0.05, ey + r * 1.1
        part(f"upper_arm_{side}", A(_limb(shx, shy, ex, ey, r * 0.24)), cloth)
        part(f"forearm_{side}", A(_limb(ex, ey, wx, wy, r * 0.21)), skin)
        part(f"hand_{side}", A(_ellipse(wx, wy + r * 0.2, r * 0.22, r * 0.27)), skin)
    for side, sgn in (("r", -1), ("l", 1)):
        part(f"ear_{side}", A(_ellipse(cx + sgn * r * 1.05, hy + r * 0.15, r * 0.2, r * 0.3)), skin)
    part("face_base", A(_ellipse(cx, hy, r, r * 1.1)), skin)
    blush = _alpha(size, _union(_ellipse(cx - r * 0.5, hy + r * 0.38, r * 0.2, r * 0.1),
                                _ellipse(cx + r * 0.5, hy + r * 0.38, r * 0.2, r * 0.1)), aa=True)
    part("cheek", blush, (240, 120, 130), st="flat", outline=False, opacity=0.6)
    part("nose", A(_ellipse(cx, hy + r * 0.25, r * 0.05, r * 0.04)), tuple(int(v * 0.8) for v in skin), outline=False)
    for side, sgn in (("r", -1), ("l", 1)):
        ex, ey = cx + sgn * r * 0.42, hy + r * 0.05
        part(f"eye_white_{side}", A(_ellipse(ex, ey, r * 0.24, r * 0.15)), (250, 250, 252), st="flat")
        part(f"iris_{side}", A(_ellipse(ex, ey + r * 0.02, r * 0.14, r * 0.18)), eye, outline=False)
        part(f"highlight_{side}", A(_ellipse(ex - r * 0.05, ey - r * 0.06, r * 0.04, r * 0.04)), (255, 255, 255),
             st="flat", outline=False)
        part(f"lid_lower_{side}", A(_arc_band(ex, ey - r * 0.02, r * 0.24, r * 0.17, 30, 150, max(1.0, r * 0.03))),
             tuple(int(v * 0.7) for v in skin), st="flat", outline=False)
        lid = A(_union(_poly([(ex - r * 0.3, ey - r * 0.04), (ex - r * 0.3, ey - r * 0.3), (ex + r * 0.3, ey - r * 0.3),
                              (ex + r * 0.3, ey - r * 0.04), (ex, ey - r * 0.13)])))
        part(f"lid_upper_{side}", lid, skin, outline=False)
        part(f"lash_{side}", A(_arc_band(ex, ey + r * 0.02, r * 0.27, r * 0.17, 195, 345, max(1.5, r * 0.06))),
             (35, 25, 40), st="flat", outline=False)
        part(f"brow_{side}", A(_arc_band(ex, ey - r * 0.14, r * 0.25, r * 0.12, 200, 340, max(1.5, r * 0.06))),
             tuple(int(v * 0.6) for v in hair), st="flat", outline=False)
    my = hy + r * 0.55
    part("mouth_inside", A(_ellipse(cx, my, r * 0.2, r * 0.11)), (120, 40, 50), st="flat", outline=False)
    part("teeth", A(_rect(cx - r * 0.15, my - r * 0.1, cx + r * 0.15, my - r * 0.03)), (248, 248, 245), st="flat", outline=False)
    part("tongue", A(_ellipse(cx, my + r * 0.07, r * 0.12, r * 0.05)), (220, 100, 110), st="flat", outline=False)
    part("lip_lower", A(_arc_band(cx, my - r * 0.02, r * 0.21, r * 0.12, 20, 160, max(1.2, r * 0.05))),
         tuple(int(v * 0.85) for v in skin), st="flat", outline=False)
    part("lip_upper", A(_arc_band(cx, my + r * 0.02, r * 0.21, r * 0.12, 200, 340, max(1.2, r * 0.05))),
         tuple(int(v * 0.85) for v in skin), st="flat", outline=False)
    shade = _alpha(size, _ellipse(cx, hy - r * 0.55, r * 0.9, r * 0.3), aa=True)
    srgba = np.zeros((h, w, 4), np.uint8)
    srgba[..., :3] = (150, 110, 150)
    srgba[..., 3] = (shade.astype(np.uint16) * 120 // 255).astype(np.uint8)
    layers.append({"name": "shadow_face", "rgba": srgba, "role": "shadow", "blend": "multiply", "group": ("shadows",)})
    for side, sgn in (("r", -1), ("l", 1)):
        x0 = cx + sgn * r * 0.85
        side_hair = A(_poly([(x0, hy - r * 0.9), (x0 + sgn * r * 0.3, hy - r * 0.5), (x0 + sgn * r * 0.3, hy + r * 1.4),
                             (x0 - sgn * r * 0.05, hy + r * 1.2)]))
        part(f"hair_side_{side}", side_hair, hair)
    teeth_pts = [(cx - r * 1.05, hy - r * 0.35)]
    for k in range(7):
        x = cx - r * 1.05 + (k + 0.5) * (2.1 * r / 7)
        teeth_pts += [(x, hy - r * (0.22 + 0.12 * (k % 2))), (x + 2.1 * r / 14, hy - r * 0.45)]
    bangs = A(_union(_ellipse(cx, hy - r * 0.7, r * 1.08, r * 0.5), _poly(teeth_pts + [(cx + r * 1.05, hy - r * 0.35)])))
    part("hair_front", _strands(bangs, rng) if edge == "hair" else bangs, hair)
    ribbon = A(_union(_poly([(cx + r * 0.6, hy - r * 1.0), (cx + r * 1.1, hy - r * 1.3), (cx + r * 1.1, hy - r * 0.75)]),
                      _poly([(cx + r * 0.6, hy - r * 1.0), (cx + r * 0.1, hy - r * 1.3), (cx + r * 0.1, hy - r * 0.75)])))
    part("accessory", ribbon, _hue(rng, 120, 250))
    if edge == "semi":
        veil = _alpha(size, _rect(cx - r * 1.3, sy + r * 0.8, cx + r * 1.3, h), aa=True)
        vrgba = np.zeros((h, w, 4), np.uint8)
        vrgba[..., :3] = (235, 235, 255)
        vrgba[..., 3] = (veil.astype(np.uint16) * 120 // 255).astype(np.uint8)
        layers.append({"name": "veil", "rgba": vrgba, "role": "effect", "group": ("clothing",)})
    layers = _finish(layers, style, edge, rng)
    order = {row["name"]: i for i, row in enumerate(layers)}
    rank = lambda row: (layerset.RIG_INDEX.get(layerset.schema_part(row["name"]) or "", (None, -1 if row["name"] == "background" else 44))[1], order[row["name"]])  # noqa: E731
    layers.sort(key=rank)
    cid = f"char_{style}_{background}_{edge}_{seed}"
    return compose_case(layers, size, case_id=cid, subject="character", style=style, background=background, edge=edge,
                        seed=seed, profile="rig")


# -- files ---------------------------------------------------------------------------------------
def write_case(case: Case, set_dir) -> dict:
    """Save `cases/<id>/` (layerset PNG stack + source.png) and return its manifest row."""
    set_dir = Path(set_dir)
    rel = Path("cases") / case.id
    dest = set_dir / rel
    case.truth.save(dest)
    Image.fromarray(case.source, "RGBA").save(dest / "source.png")
    style_map = {"flat": "flat_vector", "cel": "cel_anime", "soft": "semi_real", "line_art": "line_art",
                 "pixel_art": "pixel_art", "textured": "painterly"}
    return {
        "id": case.id, "style": style_map.get(case.style, case.style), "subject": case.subject,
        "image": str(rel / "source.png"),
        "files": {"layerset": str(rel / "layerset.json")},
        "props": {"size": [case.truth.width, case.truth.height], "mode": "RGBA", "layers": len(case.truth.layers),
                  "profile": case.truth.profile},
        "tags": [f"edge_{case.edge}", f"bg_{case.background}", f"style_{case.style}"],
        "vars": case.vars,
        "source": {"kind": "procedural", "recipe": {"builder": "eval/artpipe/blocks/layers/layer_scenes.py",
                                                    "subject": case.subject, "seed": case.seed, "style": case.style,
                                                    "background": case.background, "edge": case.edge}},
        "licence": LICENCE,
    }

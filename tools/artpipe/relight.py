"""Relight any picture, layer, layer stack or flat-lit folder with any lights (CPU).

`relight(split, lights, ...)` lights a `light_split.Split` (albedo, normals, depth and alpha per layer) and
returns one `Lit` per layer. Conventions are `light_split`'s: view space, x right, y up, z toward the viewer;
Lambert plus ambient in linear light; stored-value maps that Multiply and Add the way 2D tools blend:

    relit = albedo x shading x shadow + highlight        (stored sRGB values, exact to 8-bit rounding)

- `shading` (Multiply): ambient plus every light's diffuse part, as if nothing blocked it.
- `shadow` (Multiply): what cast shadows take away from that.
- `highlight` (Add): speculars, emission and glow, and light beyond what the albedo can show (over 1).

Lights (`lights`, list of dicts):
- directional: `direction` [x, y, z] toward the light; or positional: `position` [x, y, z] in canvas pixels
  (top-left origin, y down, z toward the viewer from the depth-0 plane), with `radius` (px, distance of half
  strength; default a quarter of the diagonal);
- `colour` "#rrggbb" or linear [r, g, b] (default white), `intensity` (default 1), `specular` (default 0),
  `shininess` (default 24), `shadow` (default true), `softness` (penumbra, default 0.1), `bands` (stepped cel light; default 0, smooth),
  `layers` (only light these).
  `shadow` may be a number 0..1: how much of the light a cast shadow takes away.
Cast shadows skip layers that cast none (`no_cast`) or catch none (`no_catch`); by default sky, sun, moon and text
  (by name), paper backdrops and own-light layers do neither. Shadows on a blurred backdrop are softer.
Emission (`emissive`, list of dicts): `mask` (H, W) 0..1 and / or `layer`; `colour` (default: the source's own
  colours), `intensity` (default 1), `glow` (px radius of the halo, default 0), `glow_strength` (default 0.5),
  `light` (intensity of the light it casts on other surfaces, default 0) and `light_radius`.

Nothing here knows about scenes or times of day: every value comes from the caller.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

LIGHT_KEYS = {"direction", "position", "colour", "intensity", "radius", "specular", "shininess", "shadow", "softness",
              "bands", "layers"}
UNLIT_KEYS = {"mask", "layer", "area", "intensity"}
EMIT_KEYS = {"mask", "layer", "colour", "intensity", "glow", "glow_strength", "light", "light_radius"}
RELIEF = 0.35             # depth 0..1 spans this share of the canvas diagonal, in pixels
SHADOW_STEPS = 72         # least samples along each shadow ray
SHADOW_STRIDE = 2.0       # widest gap between them in pixels, up to 4 x SHADOW_STEPS: wider gaps leave combed edges
SHADOW_SIDE = 720         # shadows are traced at up to this size and scaled back
THICKNESS = 0.03          # how deep an occluder reaches behind its surface, share of the depth range (a layer is a card)
EMITTER_LIGHTS = 6        # an emissive mask lights its surroundings from up to this many points
RIM = 1.6                 # brightness of the rim under a light from straight behind, where the surface turns away
RIM_SHINE = 1.0           # how much of it is a reflection on top of the surface's own colour
WRAP = 0.25               # an estimated shape is unsure where light turns to shade: how far the turn is spread
SHADOW_FADE = 0.1         # share of the diagonal at which a shadow on an estimated shape has lost half its strength
SHADOWLESS_WORDS = {"sky", "sun", "moon", "star", "stars", "text", "caption", "title", "logo", "lettering"}
PAPER_VALUE = 0.85        # a backdrop is paper when it is pale as a whole (median brightest channel at least this)
PAPER_SHARE = 0.25        # ... and at least this share of it is one flat pale tone
PAPER_TONE = 0.06         # ... (each channel within this of the tone)
PAPER_RELIEF = 0.15       # ... whose depth stays within this share of the depth range
BACKDROP_SOFTNESS = 0.6   # extra penumbra (softness) of shadows on a blurred backdrop
SOFT_DETAIL = (0.3, 0.6)  # a backdrop's fine detail over the layers' in front: blurred at the first, sharp at the second
SOFT_DIMMING = 0.4        # a fully soft backdrop shadow takes this much less light away


# -- plan-time checks (standard library) -----------------------------------------------------------
def _num(v, low=None):
    return type(v) in (int, float) and math.isfinite(v) and (low is None or v >= low)


def _vec(v):
    return isinstance(v, (list, tuple)) and len(v) == 3 and all(_num(x) for x in v)


def parse_colour(value):
    """Linear RGB from "#rrggbb" (sRGB) or a linear [r, g, b]."""
    if isinstance(value, str):
        s = value.lstrip("#")
        if len(s) != 6 or any(c not in "0123456789abcdefABCDEF" for c in s):
            raise ValueError(f"colour {value!r} is not #rrggbb")
        unit = [int(s[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        return [u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4 for u in unit]
    if not _vec(value) or min(value) < 0:
        raise ValueError("colour must be #rrggbb or three nonnegative linear values")
    return [float(v) for v in value]


def validate(lights, ambient=None, emissive=None, unlit=None):
    if not isinstance(lights, list) or not isinstance(emissive or [], list) or not (lights or emissive or ambient is not None):
        raise ValueError("relight needs lights, ambient or emissive")
    for i, li in enumerate(lights):
        where = f"lights[{i}]"
        if not isinstance(li, dict) or set(li) - LIGHT_KEYS:
            raise ValueError(f"{where}: fields are {sorted(LIGHT_KEYS)}")
        if ("direction" in li) == ("position" in li) or not _vec(li.get("direction", li.get("position"))):
            raise ValueError(f"{where} needs direction or position as [x, y, z]")
        if "direction" in li and not any(li["direction"]):
            raise ValueError(f"{where}: direction is zero")
        for k, low in (("intensity", 0), ("radius", 1e-6), ("specular", 0), ("shininess", 1), ("softness", 0)):
            if k in li and not _num(li[k], low):
                raise ValueError(f"{where}: {k} must be a number of at least {low:g}")
        if "shadow" in li and not (isinstance(li["shadow"], bool) or (_num(li["shadow"], 0) and li["shadow"] <= 1)):
            raise ValueError(f"{where}: shadow is true, false or 0..1")
        if "bands" in li and (type(li["bands"]) is not int or not 0 <= li["bands"] <= 16):
            raise ValueError(f"{where}: bands is a whole number from 0 (smooth) to 16")
        if "colour" in li:
            parse_colour(li["colour"])
    for i, em in enumerate(emissive or []):
        where = f"emissive[{i}]"
        if not isinstance(em, dict) or set(em) - EMIT_KEYS or not (em.get("mask") is not None or em.get("layer")):
            raise ValueError(f"{where} needs mask or layer; fields are {sorted(EMIT_KEYS)}")
        for k in ("intensity", "glow", "glow_strength", "light", "light_radius"):
            if k in em and not _num(em[k], 0):
                raise ValueError(f"{where}: {k} must be a nonnegative number")
        if em.get("colour") is not None:
            parse_colour(em["colour"])
    if not isinstance(unlit or [], list):
        raise ValueError("unlit is a list of areas")
    for i, row in enumerate(unlit or []):
        where = f"unlit[{i}]"
        if not isinstance(row, dict) or set(row) - UNLIT_KEYS or not (set(row) & {"mask", "layer", "area"}):
            raise ValueError(f"{where} needs mask, layer or area; fields are {sorted(UNLIT_KEYS)}")
        if row.get("area") not in (None, "distance"):
            raise ValueError(f"{where}: area can only be distance")
        if "intensity" in row and not _num(row["intensity"], 0):
            raise ValueError(f"{where}: intensity must be a nonnegative number")
    if ambient is not None and not _num(ambient, 0):
        parse_colour(ambient)


# -- geometry --------------------------------------------------------------------------------------
class Lit:
    """One relit layer: `rgba`, and uint8 RGB `shading`, `shadow`, `highlight` (alpha is the layer's own)."""

    def __init__(self, name, rgba, shading, shadow, highlight):
        self.name, self.rgba, self.shading, self.shadow, self.highlight = name, rgba, shading, shadow, highlight


def _resize(a, w, h, *, mix=True):
    """`mix=False` takes single pixels: a mean across a depth jump is a surface that is not there."""
    import cv2
    import numpy as np

    a = np.asarray(a, np.float32)
    small = w * h < a.shape[0] * a.shape[1]
    return cv2.resize(a, (w, h), interpolation=(cv2.INTER_AREA if small else cv2.INTER_LINEAR) if mix else cv2.INTER_NEAREST)


def inflate_normals(mask, side=192):
    """Unit normals of a silhouette blown up like a balloon, (H, W, 3), facing the viewer outside it.

    Uses canonical `normalmap.inflate_u` so silhouette inflation agrees across normalmap, litsprite and relight.
    """
    import numpy as np
    import normalmap

    mask = np.asarray(mask, dtype=bool)
    out = np.zeros((*mask.shape, 3))
    out[..., 2] = 1.0
    u = normalmap.inflate_u(mask, side=side, border_zero=False)
    if not u.any():
        return out
    gy, gx = np.gradient(u)
    v = np.stack([-2 * gx, 2 * gy, 2 * np.sqrt(u) + 0.5], -1)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(mask[..., None], v, out)


def restore_colour(layer, lit, share=0.3):
    """Give a surface its colour back where the split filed it as highlight: an albedo that could not reach `share`
    of the source even fully lit is not its paint. Compares with the albedo alone, because the shading map can hold
    streaks that would switch neighbouring pixels differently. Returns the pixels changed."""
    import numpy as np
    import light_split as ls

    paint = ls.luminance(ls.to_linear(layer.albedo))
    whole = ls.luminance(ls.to_linear(lit))
    bad = (layer.alpha > 0) & (whole > 0.001) & (paint < share * whole)
    for field, value in (("albedo", lit), ("shading", np.full_like(lit, 255)), ("highlight", np.zeros_like(lit))):
        setattr(layer, field, np.where(bad[..., None], value, getattr(layer, field)))
    return int(bad.sum())


BURNT = (0.5, 0.8)       # brightest channel (stored) from which a pixel's hue is trusted less, and where it is not at all
HUE_EDGE = 0.05           # colour step between neighbours (at HUE_SIDE px) that ends a surface
HUE_SIDE = 512


def true_hue(rgb8, solid):
    """Linear colour of the picture with burnt places in the hue of the same surface next to them, (H, W, 3).

    A highlight is the surface's colour thinned with white. The hue of the pixels that are not burnt spreads into it
    over soft changes and stops at edges, so skin takes from skin, and a white jug from its own dim side."""
    import cv2
    import numpy as np
    from scipy import sparse
    from scipy.sparse.linalg import splu
    import light_split as ls

    lin = ls.to_linear(rgb8).astype(np.float64)
    top = rgb8.max(-1) / 255.0
    lost = np.clip((top - BURNT[0]) / (BURNT[1] - BURNT[0]), 0, 1) * solid
    if not (lost > 0).any():
        return lin
    h, w = top.shape
    s = min(1.0, HUE_SIDE / max(h, w))
    sw, sh = max(8, round(w * s)), max(8, round(h * s))
    small = cv2.resize(rgb8, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float64) / 255
    hue = ls.decode(small)
    hue /= np.maximum(hue.max(-1, keepdims=True), 1e-4)
    inside = cv2.resize(solid.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.99
    level = small.max(-1)
    sure = np.power(1 - np.clip((level - BURNT[0]) / (BURNT[1] - BURNT[0]), 0, 1), 5)     # half thinned is no witness
    sure = np.maximum(sure * np.clip(level / 0.15, 0, 1), 1e-4) * inside + 1e-9      # black has no hue either
    index = np.arange(sw * sh).reshape(sh, sw)
    rows, cols, vals = [], [], []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        step = np.abs(small[a] - small[b]).max(-1)
        k = np.exp(-np.square(step / HUE_EDGE)) * (inside[a] & inside[b])
        rows.append(index[a].ravel()), cols.append(index[b].ravel()), vals.append(k.ravel())
    i, j, k = (np.concatenate(x) for x in (rows, cols, vals))
    n = sw * sh
    link = sparse.coo_matrix((np.r_[k, k], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsc()
    system = sparse.diags(np.asarray(link.sum(0)).ravel() + sure.ravel()) - link
    found = splu(system.tocsc()).solve((hue * sure[..., None]).reshape(n, 3)).reshape(sh, sw, 3)
    # White thins a colour, so its surface is the more saturated one: a yellow cloth keeps its yellow beside dull folds.
    richer = np.clip((hue.min(-1) - found.min(-1)) / 0.1, 0, 1) * inside
    turn = np.log(np.clip(found, 0.02, 1) / np.clip(hue, 0.02, 1)) * richer[..., None]
    # Only the broad change: small painted lights (foam, a drawn cloud) differ from their surroundings on purpose.
    turn = by_picture(turn, np.uint8(small * 255), size=0.02)
    turn = np.exp(cv2.resize(turn.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR))
    out = lin * turn
    out *= lin.max(-1, keepdims=True) / np.maximum(out.max(-1, keepdims=True), 1e-6)
    return lin + lost[..., None] * (out - lin)


def thinned(rgb8, solid):
    """Share of each linear channel that is the surface's own colour, below 1 where a highlight thinned it with white."""
    import numpy as np
    import light_split as ls

    return np.clip(true_hue(rgb8, solid) / np.maximum(ls.to_linear(rgb8), 1e-4), 0, 1).astype(np.float32)


def cast_shadow(receiver, occluder, solid, light, relief, *, softness=0.1, thickness=THICKNESS, steps=SHADOW_STEPS,
                fade=0.0):
    """Share of `light` that reaches each pixel, (H, W) in 0..1.

    `receiver`: height in px of the surface being lit. `occluder`, `solid`: height and coverage (0..1) of what
    can block it. A ray walks from the surface toward the light; it is blocked where it passes below the
    occluder's surface and above its back (`thickness` x `relief` deeper). `fade`: px at which it has lost half its strength."""
    import cv2
    import numpy as np

    h, w = receiver.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if "direction" in light:
        d = np.array(light["direction"], np.float64)
        d = d / np.linalg.norm(d)
        flat = math.hypot(d[0], d[1])
        if flat < 1e-3 or d[2] <= -0.999:
            return np.ones((h, w), np.float32)
        ux, uy, slope = d[0] / flat, -d[1] / flat, d[2] / flat
        reach = np.full((h, w), min(math.hypot(h, w), relief * 1.2 / max(abs(slope), 1e-3)), np.float32)
        ux, uy, slope = (np.full((h, w), v, np.float32) for v in (ux, uy, slope))
    else:
        px, py, pz = light["position"]
        dx, dy = px - xx, py - yy
        reach = np.maximum(np.hypot(dx, dy), 1e-3).astype(np.float32)
        ux, uy, slope = dx / reach, dy / reach, (pz - receiver) / reach
    blocked = np.zeros((h, w), np.float32)
    occ = np.where(solid > 0.02, occluder, -1e4).astype(np.float32)
    cover = solid.astype(np.float32)
    deep = max(thickness * relief, 1.0)
    bias = max(0.012 * relief, 0.75)
    steps = int(np.clip(1.5 * float(reach.max()) / SHADOW_STRIDE, steps, 4 * steps))
    for i in range(steps):
        t = reach * ((i + 0.5) / steps) ** 1.5            # finer near the surface, where contact shadows live
        x, y = xx + ux * t, yy + uy * t
        z = receiver + slope * t + bias
        top = cv2.remap(occ, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=-1e4)
        c = cv2.remap(cover, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        width = 1.0 + softness * t                        # the penumbra widens with distance
        # A card thinner than the penumbra still blocks fully at its middle.
        inside = np.clip((top - z) / width, 0, 1) * np.clip((z - (top - np.maximum(deep, width))) / width + 1, 0, 1)
        if fade:
            inside = inside / (1 + (t / fade) ** 2)
        np.maximum(blocked, inside * c, out=blocked)
    if softness:
        blocked = cv2.GaussianBlur(blocked, (0, 0), max(0.6, softness * 6))
    return 1.0 - np.clip(blocked, 0, 1)


def _without_threads(seen):
    """Cast shadows (share of light seen, (H, W)) without the thin dark lines an estimated depth map draws: it places
    an outline a few pixels outside the thing, which then shades its own edge."""
    import cv2
    import numpy as np

    px = 2 * max(1, round(2.5 * float(np.hypot(*seen.shape)) / 1448)) + 1
    return cv2.morphologyEx(seen.astype(np.float32), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px, px)))


def distance(depth, mask, near=0.03, end=0.06):
    """How far each pixel of a frame-filling layer belongs to its farthest surface, 1 to 0. A layer that does not
    fill the frame, or one flat card, which is a wall, has none."""
    import numpy as np

    if mask.mean() <= 0.95 or np.ptp(depth) <= end:
        return np.zeros(mask.shape, np.float32)
    d = np.asarray(depth, np.float64)
    return np.clip((end - (d - d.min())) / (end - near), 0, 1).astype(np.float32)


def _incidence(normals, light, height, diag):
    """(n . l, falloff, unit direction) of one light over the canvas."""
    import numpy as np
    from light_split import unit

    if "direction" in light:
        d = unit(light["direction"])
        return np.clip(normals @ d, 0, 1), 1.0, d
    h, w = height.shape
    yy, xx = np.mgrid[0:h, 0:w]
    px, py, pz = light["position"]
    v = np.stack([px - xx - 0.5, yy + 0.5 - py, pz - height], -1).astype(np.float64)
    dist2 = (v * v).sum(-1)
    v /= np.sqrt(np.maximum(dist2, 1e-9))[..., None]
    r = light.get("radius") or diag / 4
    return np.clip((normals * v).sum(-1), 0, 1), 1.0 / (1.0 + dist2 / (r * r)), v


def _rim(normals, direction):
    """The bright rim a light from behind draws on the side turned to it, 0 for a light in front.

    Only for a silhouette that was rounded: its normals never turn fully away at the outline, so n . l misses the rim.
    Measured or estimated surfaces have their own; there it would light the ground and wash out its shadows."""
    import numpy as np

    back = np.clip(-direction[..., 2], 0, 1)
    if not np.any(back > 0):
        return 0.0
    side = np.hypot(direction[..., 0], direction[..., 1])
    lean = np.maximum(np.hypot(normals[..., 0], normals[..., 1]), 1e-6)
    turned = (normals[..., 0] * direction[..., 0] + normals[..., 1] * direction[..., 1]) / lean
    grazing = (1 - np.clip(normals[..., 2], 0, 1)) ** 2
    return np.clip(RIM * back * grazing * np.clip(1 - side + turned, 0, 1), 0, 1)


def by_picture(field, rgb8, size=0.012, edge=2e-3):
    """`field` (H, W[, C]) smoothed so that it changes where the picture does: a guided filter with the colours as guide.

    An estimated shape is noisy on plain surfaces and misses outlines by some pixels. `size`: share of the diagonal."""
    import cv2
    import numpy as np

    k = 2 * max(1, round(size * math.hypot(*rgb8.shape[:2]))) + 1
    mean = lambda a: cv2.blur(a, (k, k), borderType=cv2.BORDER_REFLECT).reshape(a.shape)
    guide = rgb8[..., :3].astype(np.float32) / 255
    x = np.asarray(field, np.float32).reshape(*guide.shape[:2], -1)
    mg, mx = mean(guide), mean(x)
    cov = np.stack([mean(guide * guide[..., i:i + 1]) - mg * mg[..., i:i + 1] for i in range(3)], -1)
    cov = cov + edge * np.eye(3, dtype=np.float32)
    both = np.stack([mean(guide * x[..., c:c + 1]) - mg * mx[..., c:c + 1] for c in range(x.shape[-1])], -1)
    slope = np.linalg.solve(cov, both)                                  # (H, W, 3, C)
    base = mx - np.einsum("hwic,hwi->hwc", slope, mg)
    slope = mean(slope.reshape(*guide.shape[:2], -1)).reshape(slope.shape)
    return (np.einsum("hwic,hwi->hwc", slope, guide) + mean(base)).reshape(np.shape(field))


def paper_margin(rgb8):
    """Blank pale paper round a picture, 0..1 (H, W): one plain tone along most of at least three sides."""
    import cv2
    import numpy as np
    from scipy import ndimage

    v = cv2.GaussianBlur(rgb8[..., :3], (0, 0), max(0.8, math.hypot(*rgb8.shape[:2]) / 1448)).astype(np.float32) / 255
    rim = np.zeros(v.shape[:2], bool)
    d = max(1, round(0.01 * min(rim.shape)))
    sides = (np.s_[:d], np.s_[-d:], np.s_[:, :d], np.s_[:, -d:])
    for side in sides:
        rim[side] = True
    tone = np.median(v[rim], axis=0)
    blank = np.abs(v - tone).max(-1) <= PAPER_TONE
    if tone.max() < PAPER_VALUE or tone.max() - tone.min() > 0.2 or sum(blank[x].mean() > 0.7 for x in sides) < 3:
        return np.zeros(rim.shape, np.float32)
    labels, _ = ndimage.label(blank)
    keep = np.unique(labels[rim & blank])
    margin = ndimage.binary_closing(np.isin(labels, keep), iterations=2) | (rim & blank)
    return cv2.GaussianBlur(margin.astype(np.float32), (0, 0), 1.5)


def without_paper(depth, paper, band=0.03):
    """The depth with the painting carried on under its blank paper: the sheet lies nearer than the painted scene, and
    that step would turn the painting's borders sideways."""
    import cv2
    import numpy as np
    from scipy import ndimage

    if paper.max() <= 0:
        return depth
    away = ndimage.distance_transform_edt(paper < 0.02)
    inside = away > band * min(paper.shape)
    if not inside.any():
        return depth
    near = ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True)
    depth = np.asarray(depth, np.float32)
    carried = cv2.GaussianBlur(depth[tuple(near)], (0, 0), band * min(paper.shape) / 2)
    keep = np.clip((away / (band * min(paper.shape)) - 1), 0, 1).astype(np.float32)     # soft from the band inwards
    return np.minimum(depth, depth * keep + carried * (1 - keep))       # a blank sky already lies behind the scene


def emitter_lights(mask, colour, intensity, radius, height, relief, count=EMITTER_LIGHTS):
    """Point lights standing in for an emissive mask: one per separate patch, largest first."""
    import numpy as np
    from scipy import ndimage

    labels, n = ndimage.label(mask > 0.3)
    if not n:
        return []
    area = ndimage.sum_labels(mask, labels, range(1, n + 1))
    order = np.argsort(-area)[:count]
    total = float(area[order].sum())
    out = []
    for i in order:
        cy, cx = ndimage.center_of_mass(mask, labels, i + 1)
        z = float(np.median(height[labels == i + 1])) + 0.12 * relief
        share = float(area[i]) / total
        out.append({"position": [cx + 0.5, cy + 0.5, z], "colour": colour, "intensity": intensity * math.sqrt(share),
                    "radius": radius, "shadow": False})
    return out


# -- which layers take part in cast shadows ---------------------------------------------------------
def _backdrop(layer):
    import light_split as ls

    return layer.role == "background" or ls.backdrop_like(layer.alpha > 0)


def paper_like(layer):
    """A backdrop that is mostly one flat pale tone: paper or a blank wall, which a drawing does not shade."""
    import numpy as np

    solid = layer.alpha > 200
    if not _backdrop(layer) or not solid.any():
        return False
    rgb = layer.albedo[solid].astype(np.float64) / 255
    v = rgb.max(-1)
    pale = (v >= 0.8) & ((v - rgb.min(-1)) / np.maximum(v, 1e-6) <= 0.4)
    if not pale.any() or float(np.median(v)) < PAPER_VALUE:
        return False
    tone = np.median(rgb[pale], axis=0)
    sheet = np.abs(rgb - tone).max(-1) <= PAPER_TONE
    if float(sheet.mean()) < PAPER_SHARE:
        return False
    # Paper lies flat. Pale ground that reaches from near to far is a room, and things in a room cast shadows.
    near, far = np.percentile(np.asarray(layer.depth, np.float64)[solid][sheet], (95, 5))
    return float(near - far) <= PAPER_RELIEF


def shadow_roles(layers, emissive=None, unlit=None, no_cast=None, no_catch=None):
    """({layer: why} that cast no shadow, {layer: why} that catch none). A caller list replaces the default; the
    default is sky, sun, moon and text by name, paper backdrops and layers named in `emissive` or `unlit` rows."""
    import re

    auto = {}
    own = {row["layer"] for row in list(emissive or []) + list(unlit or []) if isinstance(row, dict) and row.get("layer")}
    for l in layers:
        if set(re.split(r"[^a-z]+", l.name.lower())) & SHADOWLESS_WORDS:
            auto[l.name] = "name"
        elif l.name in own:
            auto[l.name] = "own light"
        elif paper_like(l):
            auto[l.name] = "paper backdrop"
    pick = lambda asked: dict(auto) if asked is None else {n: "caller" for n in asked}
    return pick(no_cast), pick(no_catch)


def backdrop_softness(layers, no_catch=()):
    """{backdrop: 0..1}: how blurred each backdrop that catches shadows is, from its fine detail (median Laplacian)
    over the layers' in front. A far backdrop in a photo is out of focus; shadows on it get a wider penumbra and
    are lighter. Draw-order depth says nothing about distance, so depth is not used. Flat fills are not judged."""
    import numpy as np
    from scipy import ndimage
    import light_split as ls

    def detail(l):
        inner = ndimage.binary_erosion(l.alpha > 200, iterations=6)
        if inner.sum() < 100:
            return None
        y = ls.encode(ls.luminance(ls.to_linear(l.albedo)))
        if float(np.mean(np.abs(ndimage.gaussian_filter(y, 1.0) - ndimage.gaussian_filter(y, 4.0))[inner])) <= 0.004:
            return None                                   # a flat fill: no detail to judge focus by
        return float(np.median(np.abs(ndimage.laplace(ndimage.gaussian_filter(y, 0.7)))[inner]))

    front = [d for d in (detail(l) for l in layers if not _backdrop(l)) if d is not None]
    sharp = float(np.median(front)) if front else 0.0
    out = {}
    for l in layers:
        if not _backdrop(l) or l.name in no_catch:
            continue
        d = detail(l)
        if d is None or sharp <= 0:
            continue
        lo, hi = SOFT_DETAIL
        out[l.name] = round(float(np.clip((hi - d / sharp) / (hi - lo), 0, 1)), 3)
    return out


# -- relight ---------------------------------------------------------------------------------------
def relight(split, lights, *, ambient=0.0, emissive=None, unlit=None, source_rgb=None, relief=RELIEF, detail=1.0,
            source_highlight=0.0, guide=None, no_cast=None, no_catch=None, soft_backdrops=BACKDROP_SOFTNESS,
            progress=None):
    """Relight every layer of a `light_split.Split`. Returns (list of Lit back to front, report).

    `unlit`: areas that keep their source colours times `intensity` whatever the lights do, such as a sky or a
    screen: rows with `mask` (0..1 over the canvas), `layer`, both, or `area` "distance", the far end of a
    frame-filling layer. `facts["unlit"]` maps each layer to the area treated that way.
    `source_rgb`: {layer: uint8 RGB} lit source colours, for emission that keeps them. `detail`: how much of the
    source shading that its light model did not explain (occlusion, painted creases) is kept, 0..1.
    `source_highlight`: how much of the source's highlight layer is kept. `guide`: linear RGB (H, W, 3) picture
    of the wanted light; its smooth light per layer replaces the lights' diffuse part.
    `no_cast`, `no_catch`: layer names that cast or catch no shadow (None: `shadow_roles`' default).
    `soft_backdrops`: extra penumbra for shadows on blurred backdrops (`backdrop_softness`), 0 for none."""
    import numpy as np
    import light_split as ls

    emissive = list(emissive or [])
    h, w = split.height, split.width
    diag = math.hypot(h, w)
    depth_px = relief * diag
    amb = np.array([ambient] * 3 if _num(ambient) else parse_colour(ambient), np.float64)
    layers = split.layers
    heights = [np.asarray(l.depth, np.float64) * depth_px for l in layers]
    masks = [l.alpha.astype(np.float64) / 255 for l in layers]
    index = {l.name: i for i, l in enumerate(layers)}
    lights = [{**li, "colour": parse_colour(li.get("colour", [1, 1, 1])), "intensity": float(li.get("intensity", 1.0))}
              for li in lights]

    # Front surface over everything, for glow and for the shadows of the visible stack.
    top_height = np.zeros((h, w))
    for hh, m in zip(heights, masks):
        top_height = np.where(m > 0.5, hh, top_height)

    # Emission: per layer a linear Add map; optionally lights for the neighbours, and a halo over everything.
    emit = [np.zeros((h, w, 3)) for _ in layers]
    glow = np.zeros((h, w, 3))
    visible = _visible(masks)
    facts = {"emitters": []}
    for em in emissive:
        names = [em["layer"]] if em.get("layer") else [l.name for l in layers]
        if em.get("layer") and em["layer"] not in index:
            raise ValueError(f"emissive layer {em['layer']!r} is not in {list(index)}")
        m = np.clip(np.asarray(em["mask"], np.float64), 0, 1) if em.get("mask") is not None else np.ones((h, w))
        k = float(em.get("intensity", 1.0))
        seen = np.zeros((h, w, 3))
        for name in names:
            i = index[name]
            if em.get("colour") is not None:
                col = np.broadcast_to(np.array(parse_colour(em["colour"])), (h, w, 3))
            else:
                src = (source_rgb or {}).get(name)
                col = ls.to_linear(src if src is not None else layers[i].albedo)
            part = col * (m * (masks[i] > 0) * k)[..., None]
            if em.get("layer") is None:                       # a canvas mask belongs to whatever shows there
                part = part * (visible[i] > 0.01)[..., None]
            emit[i] = np.maximum(emit[i], part)
            seen += part * visible[i][..., None]
        weight = seen.max(-1)
        mean = (seen[weight > 0].mean(0) if (weight > 0).any() else np.ones(3))
        mean = mean / max(float(mean.max()), 1e-6)
        made = []
        if em.get("light"):
            made = emitter_lights(np.clip(weight / max(float(weight.max()), 1e-6), 0, 1), mean.tolist(),
                                  float(em["light"]), float(em.get("light_radius") or diag / 6), top_height, depth_px)
            lights += made
        if em.get("glow"):
            import cv2
            r = float(em["glow"])
            soft = sum(cv2.GaussianBlur(np.minimum(seen, 4.0), (0, 0), r * s) for s in (0.35, 1.0, 2.0)) / 3
            glow += soft * float(em.get("glow_strength", 0.5))
        facts["emitters"].append({"layer": em.get("layer"), "pixels": int((weight > 0).sum()), "lights": len(made)})

    s = min(1.0, SHADOW_SIDE / max(h, w))
    sw, sh = max(8, round(w * s)), max(8, round(h * s))
    # Outlines between two depths would float in the scene and throw specks of shadow.
    small_h = [_resize(x, sw, sh, mix=not split.report.get("depth_map")) * s for x in heights]
    small_m = [_resize(m, sw, sh) for m in masks]
    # The far end of a layer that fills the frame is sky or distance: it neither casts nor catches shadows.
    guessed = split.report.get("depth_map") == "estimated"
    far = [np.maximum(distance(l.depth, m), getattr(l, "paper", 0)) for l, m in zip(layers, masks)]
    blocks = [(m * (1 - _resize(f, sw, sh))).astype(np.float32) for m, f in zip(small_m, far)]
    own, own_gain = _unlit_areas(unlit, layers, far, index, visible)
    casts_none, catches_none = shadow_roles(layers, emissive, unlit, no_cast, no_catch)
    soft = backdrop_softness(layers, catches_none) if soft_backdrops else {}
    out, shadow_share = [], {}
    reach = np.zeros((len(lights), h, w), np.float32)
    for i, l in enumerate(layers):
        solid = masks[i] > 0
        diffuse, open_ = np.zeros((h, w, 3)), np.zeros((h, w, 3))      # with and without cast shadows
        spec = np.zeros((h, w, 3))
        for n, li in enumerate(lights):
            if li.get("layers") and l.name not in li["layers"]:
                continue
            ndl, fall, direction = _incidence(l.normal, li, heights[i], diag)
            if guessed:
                ndl = np.clip(((l.normal * direction).sum(-1) + WRAP) / (1 + WRAP), 0, 1)
            rim = _rim(l.normal, direction) if getattr(l, "rounded", False) else 0.0
            if li.get("bands"):                                        # stepped light, as cel art paints it
                ndl = np.ceil(ndl * int(li["bands"]) - 0.5) / int(li["bands"])
            col = np.array(li["colour"]) * li["intensity"]
            lit = (ndl * fall)[..., None] * col
            seen = 1.0
            if li.get("shadow", True) and l.name not in catches_none:
                occ, cov = small_h[i].copy(), blocks[i].copy()       # its own relief, then the layers in front
                if l.name in casts_none:
                    cov = np.zeros_like(cov)
                for j in range(i + 1, len(layers)):
                    if layers[j].name in casts_none:
                        continue
                    front = blocks[j] > 0.5
                    occ = np.where(front, np.maximum(small_h[j], occ), occ)
                    cov = np.maximum(cov, blocks[j])
                small = {**li}
                if "position" in li:
                    small["position"] = [v * s for v in li["position"]]
                k = soft.get(l.name, 0.0)
                seen = cast_shadow(small_h[i], occ, cov, small, depth_px * s,
                                   softness=li.get("softness", 0.1) + k * soft_backdrops,
                                   fade=SHADOW_FADE * diag * s if guessed else 0)
                seen = _resize(seen, w, h)
                if split.report.get("depth_map"):
                    seen = _without_threads(seen)
                if guessed:
                    seen = np.clip(by_picture(seen, (source_rgb or {}).get(l.name, l.albedo)), 0, 1)
                seen = seen[..., None]
                seen = 1 - (1 - seen) * (1 - far[i][..., None]) * float(li.get("shadow", True)) * (1 - SOFT_DIMMING * k)
            glint = (rim * fall)[..., None] * col if np.any(rim) else 0.0      # its own surface does not shade the rim
            open_ += np.maximum(lit, glint)
            got = np.maximum(lit * seen, glint)
            diffuse += got
            reach[n] += (got.max(-1) > 0.05) * visible[i]
            if np.any(rim):                                            # the reflection itself; drawn lines stay dark
                spec += (RIM_SHINE * np.square(rim) * fall)[..., None] * col * np.sqrt(ls.to_linear(l.albedo))
            if li.get("specular"):
                half = direction + np.array([0.0, 0.0, 1.0])
                half = half / np.maximum(np.linalg.norm(half, axis=-1, keepdims=True), 1e-9)
                ndh = np.clip((l.normal * half).sum(-1), 0, 1) ** float(li.get("shininess", 24.0))
                spec += (float(li["specular"]) * ndh * fall * (ndl > 0))[..., None] * col * seen
        if guide is not None:
            diffuse = open_ = _guide_light(guide, l, visible[i])
        base = amb + diffuse
        full = amb + open_
        crease = _crease(l, split.light, detail)
        white = 0.0
        if getattr(l, "thinned", None) is not None:      # a burnt highlight shows in the light; in shade its surface does
            paint = ls.to_linear(l.albedo)
            l.albedo = _byte(ls.encode(paint * l.thinned))
            shown = np.clip(base.max(-1, keepdims=True), 0, 1)
            white = np.maximum(paint - ls.to_linear(l.albedo), 0) * base * shown * crease
        albedo = l.albedo.astype(np.float64) / 255
        shading8 = _byte(ls.encode(np.clip(full * crease, 0, 1)))
        want = ls.encode(np.clip(base * crease, 0, 1))
        shadow8 = _byte(np.where(shading8 > 0, want / np.maximum(shading8 / 255, 1e-6), 1.0))
        over = np.maximum(base * crease - 1, 0) * ls.to_linear(l.albedo)      # brighter than the albedo can show
        add = spec + white + emit[i] + over + glow * (visible[i] > 0.01)[..., None]
        if source_highlight:
            add = add + ls.to_linear(l.highlight) * source_highlight
        lit_lin = ls.decode(np.clip(albedo * (shading8 / 255) * (shadow8 / 255), 0, 1)) + add
        total = ls.encode(_shoulder(lit_lin))
        if own[i] is not None:                                      # its own colours, not a lit surface
            m = own[i][..., None]
            src = (source_rgb or {}).get(l.name)
            src = ls.recompose(l.albedo, l.shading, l.highlight) if src is None else src
            glowing = glow * (visible[i] > 0.01)[..., None]
            shown = src / 255.0 if own_gain[i] is None and not glowing.any() else ls.encode(
                np.clip(ls.to_linear(src) * (1.0 if own_gain[i] is None else own_gain[i][..., None]) + glowing, 0, 1))
            total = total * (1 - m) + shown * m
            shadow8 = _byte(shadow8 / 255 * (1 - m) + m)
            room = total * 255 / np.maximum(albedo * (shadow8 / 255), 1e-6)
            shading8 = np.where(m > 0, np.minimum(np.where(m >= 1, 255, shading8), np.floor(np.clip(room, 0, 255))),
                                shading8).astype(np.uint8)
        flat = albedo * (shading8 / 255) * (shadow8 / 255)
        highlight8 = _byte(np.maximum(total - flat, 0))
        for a, blank in ((shading8, 255), (shadow8, 255), (highlight8, 0)):
            a[~solid] = blank
        rgb = np.clip(np.rint(flat * 255 + highlight8), 0, 255).astype(np.uint8)
        rgb[~solid] = l.albedo[~solid]
        out.append(Lit(l.name, np.dstack([rgb, l.alpha]), shading8, shadow8, highlight8))
        shadow_share[l.name] = round(float((shadow8[solid].mean(-1) < 250).mean()), 4) if solid.any() else 0.0
        if progress:
            progress(l.name)
    front = max(float(sum(visible).sum()), 1.0)
    facts.update(lights=len(lights), light_reach=[round(float(x.sum()) / front, 4) for x in reach], shadow_share=shadow_share, relief_px=round(depth_px, 1),
                 no_shadow_distance={l.name: round(float(f.mean()), 4) for l, f in zip(layers, far) if f.any()},
                 no_cast=casts_none, no_catch=catches_none, soft_backdrops={n: k for n, k in soft.items() if k},
                 unlit={l.name: m for l, m in zip(layers, own) if m is not None})
    return out, facts


def _unlit_areas(rows, layers, far, index, visible):
    """(area 0..1 or None, gain or None) per layer for the caller's `unlit` rows; later rows win on gain."""
    import numpy as np

    area, gain = [None] * len(layers), [None] * len(layers)
    for row in rows or []:
        if row.get("layer") and row["layer"] not in index:
            raise ValueError(f"unlit layer {row['layer']!r} is not in {list(index)}")
        for i in [index[row["layer"]]] if row.get("layer") else range(len(layers)):
            m = far[i].astype(np.float64) if row.get("area") else np.ones(layers[i].alpha.shape)
            if row.get("mask") is not None:
                m = m * np.clip(np.asarray(row["mask"], np.float64), 0, 1)
                if not row.get("layer"):                     # a canvas mask belongs to whatever shows there
                    m = m * (visible[i] > 0.01)
            m = m * (layers[i].alpha > 0)
            if not m.any():
                continue
            area[i] = m if area[i] is None else np.maximum(area[i], m)
            k = float(row.get("intensity", 1.0))
            if k != 1.0 or gain[i] is not None:
                gain[i] = np.where(m > 0, k, 1.0 if gain[i] is None else gain[i])
    return area, gain


def _byte(x):
    import numpy as np

    return np.clip(np.rint(np.asarray(x) * 255), 0, 255).astype(np.uint8)


def _shoulder(x, start=0.85):
    """Roll values above `start` off toward 1 so strong lights keep colour instead of clipping."""
    import numpy as np

    over = np.maximum(x - start, 0)
    return np.where(x > start, start + (1 - start) * (1 - np.exp(-over / (1 - start))), x)


def _visible(masks):
    import numpy as np

    out, trans = [None] * len(masks), np.ones_like(masks[0]) if masks else None
    for i in range(len(masks) - 1, -1, -1):
        out[i] = masks[i] * trans
        trans = trans * (1 - masks[i])
    return out


def _crease(layer, light, detail):
    """Darkness of the source over its own light model, at most 1: occlusion and painted creases that are not light.

    Read from the whole picture over the albedo, not from the shading map: a split can put a dark streak in the
    shading and cancel it in the highlight, and nothing of that is in the source."""
    import numpy as np
    import light_split as ls

    if not detail:
        return 1.0
    paint = ls.luminance(ls.to_linear(layer.albedo))
    whole = ls.luminance(ls.to_linear(ls.recompose(layer.albedo, layer.shading, layer.highlight)))
    have = np.where(paint > 0.004, whole / np.maximum(paint, 0.004), 1.0)
    model = np.minimum(ls.shade(layer.normal, light), 1.0).mean(-1)
    ratio = np.clip(have / np.maximum(model, 0.05), 0.15, 1.0)
    return (1 - detail + detail * ratio)[..., None]


def _guide_light(guide, layer, visible):
    """Smooth light of a guide picture on one layer: guide over albedo, edge-aware, carried under occluders."""
    import numpy as np
    import light_split as ls

    solid = layer.alpha > 0
    trust = (visible > 0.9) & (ls.luminance(ls.to_linear(layer.albedo)) > 0.02)
    if not trust.any():
        return np.ones(guide.shape)
    ratio = np.clip(guide / np.maximum(ls.to_linear(layer.albedo), 0.02), 0, 4)
    sigma = 0.012 * math.hypot(*solid.shape)
    smooth = ls.masked_blur(ratio, trust.astype(np.float64), sigma)
    return np.where(solid[..., None], ls.fill_nearest(smooth, trust, solid & ~trust), 0.0)


# -- files -----------------------------------------------------------------------------------------
SHAPES = ("auto", "bevel", "depth", "flat")


def _load_rgba(path):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGBA")).copy()


def input_kind(path):
    """image, layerset or flatlit, from the file alone (a folder holding flatlit.json or layerset.json counts)."""
    path = Path(path)
    if path.is_dir():
        for leaf in ("flatlit.json", "layerset.json"):
            if (path / leaf).is_file():
                path = path / leaf
                break
        else:
            raise ValueError(f"{path} holds neither flatlit.json nor layerset.json")
    if path.suffix.lower() != ".json":
        return "image", path
    schema = str(json.loads(path.read_text(encoding="utf-8-sig")).get("schema", ""))
    for kind in ("flatlit", "layerset"):
        if schema.startswith(f"artpipe.{kind}/"):
            return kind, path
    raise ValueError(f"{path.name}: schema {schema!r} is not artpipe.flatlit or artpipe.layerset")


def from_flatlit(path):
    """(Split, {layer: lit source RGB}) of a flat-lit folder. Its cast shadows belong to the old light: dropped."""
    import flatlit
    import light_split as ls

    folder = Path(path).parent
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    layers, lit = [], {}
    for row in doc["layers"]:
        m = flatlit.load_maps(folder, row["name"])
        layers.append(ls.LayerSplit(row["name"], m["alpha"], m["albedo"], m["shading"], m["highlight"], m["normal"], m["depth"],
                                    m["residual"], None, group=tuple(row.get("group") or ()), role=row.get("role", "element"),
                                    z=float(row.get("z", 0.0))))
        lit[row["name"]] = ls.recompose(m["albedo"], m["shading"], m["highlight"])
        layers[-1].rounded = doc.get("engine", {}).get("normals") == "bevel" and not _backdrop(layers[-1])
    c = doc["canvas"]
    return ls.Split(c["width"], c["height"], layers, [], doc["light"], {"engine": "flatlit"}), lit


def from_picture(rgba, layers=None, *, shape="auto", depth=None, normal=None, albedo=None, albedo_is_source=False,
                 estimated=False):
    """(Split, lit source RGB) of a picture or layerset through `light_split`. `albedo`: (H, W, 3) uint8 picture."""
    import numpy as np
    import light_split as ls

    if estimated and depth is not None and layers is None and np.asarray(rgba)[..., 3].min() > 0:
        depth = without_paper(depth, paper_margin(np.asarray(rgba)[..., :3]))
    normals = "map" if normal is not None else {"flat": "bevel", "auto": "auto"}.get(shape, shape)
    if normals == "depth" and depth is None:
        raise ValueError("shape depth needs a depth map")
    options = {"depth": depth, "normal_map": normal, "normals": normals}
    if albedo is not None:
        options.update(engine="albedo_image", albedo=ls.to_linear(albedo))
    split = ls.split(rgba, layers, **options)
    if depth is not None:
        split.report["depth_map"] = "estimated" if estimated else True
        clean = np.clip(ls.sharp_depth(depth), 0, 1)
        seen = layers.visible_masks() if layers is not None else {l.name: np.ones(l.alpha.shape) for l in split.layers}
        for l in split.layers:
            l.depth = ls.layer_depth(l.alpha > 0, seen[l.name], depth=clean)
    lit = {l.name: ls.recompose(l.albedo, l.shading, l.highlight) for l in split.layers}
    split.report["colour_restored_px"] = 0
    for l in split.layers:
        if albedo is None and not albedo_is_source:
            l.thinned = thinned(lit[l.name], l.alpha > 0)
        if not albedo_is_source:
            split.report["colour_restored_px"] += restore_colour(l, lit[l.name])
        mask = l.alpha > 0
        if split.report["normals"] == "bevel" and shape != "flat" and not (l.role == "background" or ls.backdrop_like(mask)):
            l.normal, l.rounded = inflate_normals(mask), True
        if depth is not None and normal is None:        # sky has no surface: a silhouette against it must not bend it
            f = distance(l.depth, mask)
            if estimated:
                l.normal = by_picture(l.normal, lit[l.name])
                l.paper = paper_margin(lit[l.name]) if mask.all() else np.zeros(mask.shape, np.float32)
                f = np.maximum(f, l.paper)
            f = f[..., None]
            l.normal = l.normal * (1 - f) + np.array([0.0, 0.0, 1.0]) * f
            l.normal /= np.linalg.norm(l.normal, axis=-1, keepdims=True)
        if shape == "flat":
            l.normal = np.zeros_like(l.normal)
            l.normal[..., 2] = 1.0
        if albedo_is_source:               # the art is already flat colour: nothing to take out of it
            l.albedo, l.shading = lit[l.name], np.full_like(l.shading, 255)
            l.highlight = np.zeros_like(l.highlight)
    return split, lit


def stack(split, lits, name="relight"):
    """LayerSet: per layer NAME.albedo (Normal), NAME.shading, NAME.shadow (Multiply) and NAME.highlight (Add)."""
    import numpy as np
    import layerset

    out = layerset.LayerSet(split.width, split.height, source={"name": name, "kind": "relight"})
    z = 0.0
    for l, lit in zip(split.layers, lits):
        for suffix, rgb, blend in (("albedo", l.albedo, "normal"), ("shading", lit.shading, "multiply"),
                                   ("shadow", lit.shadow, "multiply"), ("highlight", lit.highlight, "add")):
            role = l.role if suffix == "albedo" else ("shadow" if suffix == "shadow" else "effect")
            out.add(f"{l.name}.{suffix}", np.dstack([rgb, l.alpha]), group=tuple(l.group) + (l.name,), blend=blend, z=z,
                    role=role, source={"step": "relight"})
            z += 1
    return out


def flatten(layers):
    """Composite [(rgb, alpha)] back to front; returns straight RGBA uint8."""
    import numpy as np

    h, w = layers[0][1].shape
    col, cov = np.zeros((h, w, 3)), np.zeros((h, w, 1))
    for rgb, alpha in layers:
        a = alpha[..., None] / 255.0
        col, cov = rgb * a + col * (1 - a), a + cov * (1 - a)
    rgb = np.where(cov > 0, col / np.maximum(cov, 1e-9), 0)
    return np.clip(np.rint(np.concatenate([rgb, cov * 255], -1)), 0, 255).astype(np.uint8)


DARK = 0.25               # a picture whose bright spots (99th percentile) stay below this stored value is almost black
BLACK = 0.04              # ... and below this it holds too few steps of tone to bring anything back
LIFTED = 0.8              # its bright spots are brought to this linear value, so that a new light has paint to show


def lift(rgb):
    """(picture as paint under full light, gain) of an almost black picture; gain 1 leaves it, 0 says it is black."""
    import numpy as np
    import light_split as ls

    top = float(np.percentile(rgb.max(-1), 99)) / 255
    if top >= DARK:
        return rgb, 1.0
    if top < BLACK:
        return rgb, 0.0
    gain = LIFTED / float(ls.to_linear(np.array([top * 255]))[0])
    bright = np.clip(ls.to_linear(rgb) * gain, 0, 1)
    grey = ls.luminance(bright)[..., None]          # the last few steps above black hold no colour, only rounding
    sure = np.clip((rgb.max(-1, keepdims=True).astype(np.float64) - 4) / 24, 0, 1)
    return _byte(ls.encode(grey + (bright - grey) * sure)), gain


def run_relight(step, dest, resolve):
    """Write relit.png, the combined and per-layer light maps, the editable stack and relight.json."""
    import numpy as np
    from PIL import Image
    import layerset
    import light_split as ls

    dest = Path(dest)
    kind, path = input_kind(resolve(step["input"]))
    shape = step.get("shape", "auto")
    if kind == "flatlit":
        split, lit_source = from_flatlit(path)
        made = {"kind": kind}
    else:
        layers = layerset.load(path) if kind == "layerset" else None
        picture = layers.composite() if layers is not None else _load_rgba(path)
        opaque = bool((picture[..., 3] == 255).all())
        size = (picture.shape[1], picture.shape[0])
        dark, gain = picture, 1.0
        if layers is None and not step.get("albedo") and not step.get("albedo_source") and (picture[..., 3] > 0).any():
            seen = picture[..., 3] > 0
            lifted, gain = lift(picture[seen][:, :3])
            picture = picture.copy()
            picture[seen, :3] = lifted

        def image(key, mode="RGB"):
            with Image.open(resolve(step[key])) as im:
                if im.size != size:
                    raise ValueError(f"{key} is {im.size[0]}x{im.size[1]}, the input is {size[0]}x{size[1]}")
                return np.asarray(im.convert(mode) if mode else im)

        depth, estimated = None, False
        if step.get("depth"):
            depth = image("depth", None).astype(np.float64)
            depth = depth[..., 0] if depth.ndim == 3 else depth
            depth = (depth - depth.min()) / max(float(np.ptp(depth)), 1e-9)
        elif shape == "depth" or (shape == "auto" and opaque):
            import layer_depth

            flat = dest / "depth_input.png"
            a = picture[..., 3:4] / 255.0
            Image.fromarray(np.rint(picture[..., :3] * a + 128 * (1 - a)).astype(np.uint8)).save(flat)
            depth, estimated = np.asarray(layer_depth.estimate([flat], clip=False)[0], np.float64), True
            flat.unlink()
            Image.fromarray(np.rint(np.clip(depth, 0, 1) * 65535).astype(np.uint16)).save(dest / "depth.png")
        normal = None
        if step.get("normal"):
            normal = image("normal").astype(np.float64) / 127.5 - 1
            normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
        split, lit_source = from_picture(picture, layers, shape=shape, depth=depth, normal=normal,
                                         albedo=image("albedo") if step.get("albedo") else None,
                                         albedo_is_source=bool(step.get("albedo_source")), estimated=estimated)
        if gain > 1:                    # areas that glow or stay unlit keep the colours the picture really has
            lit_source = {name: dark[..., :3] for name in lit_source}
        made = {"kind": kind, "brightened": round(gain, 1), "albedo": "source" if step.get("albedo_source") else ("given" if step.get("albedo") else "light_split"), "normals": split.report["normals"],
                "colour_restored_px": split.report["colour_restored_px"],
                "depth": "estimated" if estimated else ("given" if depth is not None else "draw order")}
    def area_mask(ref):
        with Image.open(resolve(ref)) as im:
            m = im.getchannel("A") if im.mode == "RGBA" and im.getextrema()[3][0] < 255 else im.convert("L")
            if m.size != (split.width, split.height):
                raise ValueError(f"mask {ref} is {m.size[0]}x{m.size[1]}, the input is {split.width}x{split.height}")
            return np.asarray(m, np.float64) / 255

    emissive = []
    for em in step.get("emissive") or []:
        em = dict(em)
        if em.get("mask") is not None:
            em["mask"] = area_mask(em["mask"])
        emissive.append(em)
    unlit = []
    for row in step.get("unlit") or []:
        row = dict(row)
        if row.get("mask") is not None:
            row["mask"] = area_mask(row["mask"])
        unlit.append(row)
    guide = None
    if step.get("guide"):
        with Image.open(resolve(step["guide"])) as im:
            guide = ls.to_linear(np.asarray(im.convert("RGB").resize((split.width, split.height), Image.LANCZOS)))
    lits, facts = relight(split, step.get("lights") or [], ambient=step.get("ambient", 0.0) or 0.0, emissive=emissive, unlit=unlit,
                          source_rgb=lit_source, relief=float(step.get("relief", RELIEF)), detail=float(step.get("detail", 1.0)),
                          source_highlight=float(step.get("source_highlight", 0.0)), guide=guide,
                          no_cast=step.get("no_cast"), no_catch=step.get("no_catch"),
                          soft_backdrops=float(step.get("soft_backdrops", BACKDROP_SOFTNESS)))
    (dest / "layers").mkdir(parents=True, exist_ok=True)
    rows = []
    for l, lit in zip(split.layers, lits):
        files = {"relit": f"layers/{l.name}.relit.png"}
        Image.fromarray(lit.rgba).save(dest / files["relit"])
        for part in ("shading", "shadow", "highlight"):
            files[part] = f"layers/{l.name}.{part}.png"
            Image.fromarray(np.dstack([getattr(lit, part), l.alpha])).save(dest / files[part])
        rows.append({"name": l.name, "role": l.role, "z": l.z, "files": files, "shadow_share": facts["shadow_share"][l.name]})
    relit = flatten([(x.rgba[..., :3], l.alpha) for x, l in zip(lits, split.layers)])
    Image.fromarray(relit).save(dest / "relit.png")
    for part in ("shading", "shadow", "highlight"):
        Image.fromarray(flatten([(getattr(x, part), l.alpha) for x, l in zip(lits, split.layers)])).save(dest / f"{part}.png")
    areas = facts.pop("unlit")
    shown = flatten([(np.repeat(_byte(areas.get(l.name, np.zeros(l.alpha.shape)))[..., None], 3, -1), l.alpha)
                     for l in split.layers])[..., 0]
    Image.fromarray(shown).save(dest / "unlit.png")
    unlit_doc = {"file": "unlit.png", "asked": step.get("unlit") or [], "share": round(float(shown.mean()) / 255, 4),
                 "layers": {n: round(float(m.mean()), 4) for n, m in areas.items()}}
    result = stack(split, lits)
    result.save(dest / "stack")
    err = np.abs(result.composite().astype(int) - relit.astype(int)).max(-1)
    solid = np.all([(l.alpha == 0) | (l.alpha == 255) for l in split.layers], axis=0)
    doc = {"schema": "artpipe.relight/1", "canvas": {"width": split.width, "height": split.height}, "input": made,
           "lights": step.get("lights") or [], "ambient": step.get("ambient", 0.0), "source_light": split.light, "unlit": unlit_doc,
           "layers": rows, "stack": "stack/layerset.json",
           "math": "relit = albedo x shading x shadow + highlight, stored sRGB values",
           "stack_error": {"mean": round(float(err.mean()), 3),
                           "max_solid": int(err[solid].max()) if solid.any() else 0},
           "facts": {k: v for k, v in facts.items() if k != "shadow_share"}}
    (dest / "relight.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return dest / "relit.png"

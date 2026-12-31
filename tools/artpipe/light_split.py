"""Split lighting out of an image or a layer stack: per layer albedo, Multiply shading, Add highlight,
normals, depth, cast shadows and an estimated source light.

`split(source, layers=None, ...)` returns a `Split`: one `LayerSplit` per normal layer (back to front), the
cast shadows (Multiply layers of the stack, each with its caster), the estimated key light and ambient,
and a report. Without `layers` the whole image is one layer named `image`.

Every engine proposes, per layer, a linear albedo `A` and a preferred linear shading `S` (Multiply cannot
brighten, so `S <= 1`). `exact_split` then turns them into the exported maps in stored sRGB values, the
space PSD tools and 2D rigs blend in:

    shading = min(S', layer / albedo')      highlight = layer - albedo' x shading      (all sRGB, 0..1)

so `albedo x shading + highlight` reproduces each layer's colours to 8-bit rounding, whatever the engine.
Multiply is nearly gamma invariant (sRGB is close to a power law), so `srgb_to_linear(shading)` is the
linear shading factor to within a few per cent; Add is not, and is done in stored values.

Albedo scale is ambiguous in any single-image split. Every engine is normalised the same way: a layer's
albedo is its colour where it is most lit (the shading's `NORM_PERCENTILE` percentile is 1).

Engines (`ENGINES`, licence facts in `ENGINE_INFO`):
- `anchored` (CPU, default for 2D art): material groups from chroma k-means, merged when a darker group
  could be a shaded version of a lighter one; each group's lit colour is its anchor; shading is the
  edge-preserving (bilateral, log luminance) smoothing of `layer / anchor` inside the group, so strong cel
  bands stay in the shading and fine texture stays in the albedo. Pixels clearly brighter than the anchor
  become highlight. Small bright groups that are the neighbour's colour plus white light are highlights.
- `retinex` (CPU comparison): one group per layer, Gaussian smoothing of log luminance (no edge stops).
- `marigold` (GPU, `light_models`): Marigold IID Lighting v1.1 albedo and diffuse shading for the whole
  image, moved onto each layer (`transfer`).
- `albedo_image` (caller): a flat-colour image from any source, such as an edit model asked for flat
  colours; shading is `source / albedo`, moved onto each layer the same way.

Normals (`NORMALS`): `bevel` (silhouette inflation per layer), `depth` (gradients of a relative depth map,
larger = nearer), `blend` (depth and bevel), `map` (a caller normal map, such as `light_models.normals`),
`auto` (`map` if given, else `blend` if a depth map is given, else `bevel`). Normals are tangent space,
OpenGL convention: x right, y up, z toward the viewer.

Light (`estimate_light`): Lambert plus ambient, `S = ambient + intensity x colour x max(0, n . l)`, fitted
to the linear shading luminance of every lit layer by a direction grid search and per-channel least
squares. The residual `S_baked - S_model` per layer is returned as a signed map, outside the stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SCHEMA = "artpipe.lightsplit/1"
ENGINES = ("anchored", "retinex", "gentle", "marigold", "albedo_image")
NORMALS = ("auto", "bevel", "depth", "blend", "map")
ENGINE_INFO = {
    "anchored": {"device": "cpu", "licence": "project code", "commercial": True, "weights": None},
    "retinex": {"device": "cpu", "licence": "project code", "commercial": True, "weights": None},
    "gentle": {"device": "cpu", "licence": "project code", "commercial": True, "weights": None},
    "marigold": {"device": "gpu", "licence": "CreativeML Open RAIL++-M (card metadata: openrail++)",
                 "commercial": "conditional: use-based restrictions of the OpenRAIL++ licence",
                 "weights": "prs-eth/marigold-iid-lighting-v1-1 @ 08c3930 (fp16 safetensors)"},
    "albedo_image": {"device": "caller", "licence": "that of the engine that made the albedo image",
                     "commercial": "caller", "weights": None},
}
NORM_PERCENTILE = 97       # shading percentile that is 1 (the layer's lit colour is its albedo)
HIGHLIGHT_MARGIN = 0.12    # luminance above the anchor (share) before a pixel is a highlight
GAIN_TRUST = 0.75         # apply a light-consistent layer gain only below this (layer mostly in shadow)
STEP_RATIO = 0.6         # a band joins a touching member of its material at most this much darker
RANGE_SIGMA = 0.15         # bilateral range sigma on log shading: steps above ~2x this stay in the shading
LUMA = (0.2126, 0.7152, 0.0722)
FLAT_SHADING_STD = 0.10
LIGHT_MIN_R2 = 0.06       # a light fit explaining less of the shading than this is reported as unknown
LIGHT_MIN_PIXELS = 5000   # ... and so is one from fewer evidence pixels than this
JOINT_MIN_R2 = 0.12       # the joint fit's r2 (centred log colour within materials) below which it is unknown   # a layer whose smoothed log shading varies less than this measures as flat
VIEW_SPACE = "x right, y up, z toward the viewer (OpenGL tangent space)"


@dataclass
class LayerSplit:
    name: str
    alpha: object            # (H, W) uint8 coverage
    albedo: object           # (H, W, 3) uint8 sRGB
    shading: object          # (H, W, 3) uint8 sRGB Multiply factor
    highlight: object        # (H, W, 3) uint8 sRGB Add
    normal: object           # (H, W, 3) float unit vectors, view space
    depth: object            # (H, W) float 0..1, larger = nearer
    residual: object         # (H, W, 3) float signed, shading' minus model shading' (stored values)
    materials: object        # (H, W) int16 material group per pixel (-1 outside)
    group: tuple = ()
    role: str = "element"
    z: float = 0.0
    stats: dict = field(default_factory=dict)


@dataclass
class Split:
    width: int
    height: int
    layers: list
    shadows: list             # [{"name", "rgba", "caster", "z"}]
    light: dict
    report: dict
    extras: dict = field(default_factory=dict)   # {"glow_masks": {layer: (H, W) bool}} for the export


# -- colour helpers ------------------------------------------------------------------------------------
def to_linear(rgb8):
    from checks import colour

    return colour.srgb_to_linear(rgb8, scale="byte")


def encode(linear):
    from checks import colour

    return colour.linear_to_srgb_unit(linear)


def decode(unit):
    from checks import colour

    return colour.srgb_to_linear(unit, scale="unit")


def luminance(rgb):
    import numpy as np

    return np.asarray(rgb, dtype=np.float64) @ np.array(LUMA)


# -- shading model -------------------------------------------------------------------------------------
def unit(v):
    import numpy as np

    v = np.asarray(v, dtype=np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def shade(normals, light, *, ao=None, bands=0):
    """Linear diffuse shading (H, W, 3) for unit `normals` (view space) and a light dict
    {"key": {"direction", "colour", "intensity"}, "ambient"}. `bands` > 0 quantises n . l (cel)."""
    import numpy as np

    key = light["key"]
    d = np.clip(np.asarray(normals, dtype=np.float64) @ unit(key["direction"]), 0, 1)
    if bands:
        d = np.ceil(d * bands - 0.5) / bands
    s = np.asarray(light["ambient"], dtype=np.float64) + float(key["intensity"]) * d[..., None] * np.asarray(
        key["colour"], dtype=np.float64)
    if ao is not None:
        s = s * np.asarray(ao, dtype=np.float64)[..., None]
    return s


def specular(normals, light, strength=0.6, shininess=24.0):
    """Linear Blinn-Phong highlight (H, W, 3), viewer along +z."""
    import numpy as np

    key = light["key"]
    h = unit(unit(key["direction"]) + np.array([0.0, 0.0, 1.0]))
    d = np.clip(np.asarray(normals, dtype=np.float64) @ h, 0, 1) ** shininess
    return strength * float(key["intensity"]) * d[..., None] * np.asarray(key["colour"], dtype=np.float64)


def relight(albedo8, normals, light, *, ao=None, highlight=None, bands=0):
    """Stored-value relight of one layer: albedo' x encode(min(S, 1)) + highlight' (uint8 RGB).

    `highlight` is a linear Add map (for example `specular(...)`) or None."""
    import numpy as np

    s = np.minimum(shade(normals, light, ao=ao, bands=bands), 1.0)
    out = albedo8.astype(np.float64) / 255.0 * encode(s)
    if highlight is not None:
        out = out + encode(np.clip(highlight, 0, 1))
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


# -- exact split ---------------------------------------------------------------------------------------
def exact_split(rgb8, albedo_lin, shading_lin):
    """Stored-value maps (albedo8, shading8, highlight8) with albedo8 x shading8 / 255 + highlight8 == rgb8
    to rounding. `shading_lin` is the preferred linear shading (clipped to 0..1)."""
    import numpy as np

    a8 = np.clip(np.rint(encode(np.clip(albedo_lin, 0, 1)) * 255.0), 0, 255)
    i = rgb8.astype(np.float64)
    pref = np.clip(np.rint(encode(np.clip(shading_lin, 0, 1)) * 255.0), 0, 255)
    # Largest shading that does not exceed the pixel: floor(i * 255 / a), at most the preferred value.
    cap = np.where(a8 > 0, np.floor((i + 0.5) * 255.0 / np.maximum(a8, 1.0)), 255.0)
    s8 = np.minimum(pref, np.clip(cap, 0, 255))
    h8 = np.clip(np.rint(i - a8 * s8 / 255.0), 0, 255)
    return a8.astype(np.uint8), s8.astype(np.uint8), h8.astype(np.uint8)


def recompose(albedo8, shading8, highlight8):
    import numpy as np

    out = albedo8.astype(np.float64) * shading8 / 255.0 + highlight8
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# -- small field helpers -------------------------------------------------------------------------------
def fill_nearest(field, known, todo=None, *, indices=None):
    """Copy the nearest known value into `todo` (default: every unknown pixel). Works for any dtype/channels."""
    import numpy as np
    from scipy import ndimage

    out = np.array(field, copy=True)
    if not known.any():
        return out
    todo = ~known if todo is None else (todo & ~known)
    if not todo.any():
        return out
    if indices is None:
        indices = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    iy, ix = indices
    out[todo] = field[iy[todo], ix[todo]]
    return out


def masked_blur(field, weight, sigma):
    """Normalised Gaussian convolution: smooths `field` using only pixels with weight > 0."""
    import numpy as np
    from scipy import ndimage

    sig = float(sigma)
    arr = np.asarray(field)
    if sig >= 16.0 and arr.ndim in (2, 3) and min(arr.shape[:2]) >= 16:
        from scipy import fft

        h, w_dim = arr.shape[:2]
        wf = np.asarray(weight, dtype=np.float32)
        ey = np.exp(-0.5 * (np.pi * sig * np.arange(h, dtype=np.float64) / h) ** 2)
        ex = np.exp(-0.5 * (np.pi * sig * np.arange(w_dim, dtype=np.float64) / w_dim) ** 2)
        eig2d = (ey[:, None] * ex[None, :]).astype(np.float32)
        if arr.ndim == 3:
            c = arr.shape[2]
            stacked = np.empty((h, w_dim, c + 1), dtype=np.float32)
            stacked[..., :c] = arr.astype(np.float32, copy=False) * wf[..., None]
            stacked[..., c] = wf
            spec = fft.dctn(stacked, type=2, axes=(0, 1), workers=1)
            spec *= eig2d[..., None]
            blurred = fft.idctn(spec, type=2, axes=(0, 1), workers=1)
            num, den = blurred[..., :c], blurred[..., c : c + 1]
        else:
            stacked = np.empty((h, w_dim, 2), dtype=np.float32)
            stacked[..., 0] = arr.astype(np.float32, copy=False) * wf
            stacked[..., 1] = wf
            spec = fft.dctn(stacked, type=2, axes=(0, 1), workers=1)
            spec *= eig2d[..., None]
            blurred = fft.idctn(spec, type=2, axes=(0, 1), workers=1)
            num, den = blurred[..., 0], blurred[..., 1]
        out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), arr)
        return out.astype(np.result_type(arr.dtype, np.float64), copy=False)

    w = np.asarray(weight, dtype=np.float64)
    if arr.ndim == 3:
        num = ndimage.gaussian_filter(arr * w[..., None], sigma=(sig, sig, 0))
        den = ndimage.gaussian_filter(w, sig)[..., None]
    else:
        num = ndimage.gaussian_filter(arr * w, sig)
        den = ndimage.gaussian_filter(w, sig)
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), arr)


GENTLE_STRENGTH = 0.8     # share of the broad light the gentle engine removes (0 keeps the source, 1 all of it)
GENTLE_SCALE = 0.12       # its blur sigma as a share of the part's size (square root of its area)
GENTLE_MIN_SIGMA = 6.0    # ... and at least this many pixels
GENTLE_FLOOR = 0.25       # the darkest shading it takes out (a deep shadow keeps the rest in the albedo)
GENTLE_CHROMA = 0.06      # pixels within this chromaticity distance (L1, r+g+b = 1) of the part's main colour
GENTLE_MAIN_SHARE = 0.25  # ... measure the light, when they cover at least this share of the part
GENTLE_CLIP = 0.97        # the gain stops before the part's local brightest channel passes this
GENTLE_STEP = 0.06        # touching parts of one colour differ in shading by at most this share at their seam


def propose_gentle(rgb8, mask, *, strength=GENTLE_STRENGTH, scale=GENTLE_SCALE):
    """(albedo, shading, info, groups) removing only a part's broad, smooth light: shading is a heavy masked blur
    of its log luminance, relative to its lit level, raised to `strength`. Grey, so hue stays; no bands, no
    clustering, so painted lines and fine detail stay in the albedo. Only pixels near the part's main
    chromaticity measure the light (`main_colour_share`), and a region of another colour is paint that keeps its
    own colour (no gain there, fading in over one more `GENTLE_CHROMA`). The gain never lifts the part's local
    brightest channel past `GENTLE_CLIP`, so pale paint does not burn out."""
    import numpy as np

    lin = to_linear(rgb8)
    groups = np.where(mask, 0, -1).astype(np.int16)
    S = np.ones(lin.shape)
    if not mask.any() or strength <= 0:
        return lin, S, {"groups": [], "gentle": {"strength": float(strength)}}, groups
    y0, y1, x0, x1 = mask_box(mask, pad=0)
    m = mask[y0:y1, x0:x1]
    ly = np.log(np.maximum(luminance(lin[y0:y1, x0:x1]), 1e-3))
    lo, hi = np.percentile(ly[m], [5, 99])
    sigma = max(GENTLE_MIN_SIGMA, scale * float(np.sqrt(m.sum())))
    # Light changes brightness, not hue: only pixels near the part's main chromaticity say where the light is,
    # so a brown patch on a cream head is paint, not shadow (the others take the light of their neighbours).
    c8 = rgb8[y0:y1, x0:x1].astype(np.float64) + 1.0
    chroma = c8 / c8.sum(-1, keepdims=True)
    main = np.median(chroma[m & (ly >= lo)], axis=0)
    near = m & (np.abs(chroma - main).sum(-1) <= GENTLE_CHROMA)
    use = near if near.sum() >= GENTLE_MAIN_SHARE * m.sum() else m
    broad = masked_blur(np.clip(ly, lo, hi), use, sigma)     # clipped so ink lines do not pull it down
    top = float(np.percentile(broad[m], NORM_PERCENTILE))
    ls = np.maximum(strength * np.minimum(broad - top, 0.0), np.log(GENTLE_FLOOR))
    if use is near:
        dist = np.abs(chroma - main).sum(-1)
        paint = masked_blur(np.clip(2.0 - dist / GENTLE_CHROMA, 0.0, 1.0), m, 2.0)
        ls = ls * paint
    from scipy import ndimage
    bright = ndimage.maximum_filter(np.where(m, lin[y0:y1, x0:x1].max(-1), 0.0), size=max(3, int(sigma / 3)))
    cap = masked_blur(bright, m, max(2.0, sigma / 6)) / GENTLE_CLIP
    ls = np.maximum(ls, np.minimum(np.log(np.maximum(cap, 1e-6)), 0.0))
    ls = np.maximum(ls, np.minimum(np.log(np.maximum(lin[y0:y1, x0:x1].max(-1), 1e-6) / GENTLE_CLIP), 0.0))  # spots too
    S[y0:y1, x0:x1] = np.where(m, np.exp(ls), 1.0)[..., None]
    A = np.clip(lin / S, 0, 1)
    info = {"groups": [], "gentle": {"strength": float(strength), "sigma": round(sigma, 1),
                                     "main_colour_share": round(float(use.sum() / m.sum()), 3),
                                     "main": [round(float(c), 4) for c in main],
                                     "min_shading": round(float(np.exp(ls[m].min())), 3)}}
    return A, S, info, groups


EMISSIVE_WORDS = {"fire", "fires", "flame", "flames", "spark", "sparks", "ember", "embers", "glow", "glowing", "lamp",
                  "lamps", "lantern", "neon", "candle", "torch", "lava", "laser", "screen", "magic"}
UNLIT_WORDS = {"sky", "sun", "moon", "stars", "star"}
GLOW_VALUE = 0.75         # a suggested glow spot: brightest channel (stored value) at least this,
GLOW_SATURATION = 0.3     # ... saturation at least this,
GLOW_CONTRAST = 2.5       # ... luminance this many times its surroundings (masked blur, sigma 20 px),
GLOW_PIXELS = (12, 0.02)  # ... at least this many pixels and at most this share of its layer (small),
GLOW_DARK = 0.4           # ... inside a darker part: the ring 3-14 px out at most this share of its luminance,
GLOW_BLOOM = 0.45         # ... fading out: the ring 1-2 px out lit this share of the way from the outer ring,
GLOW_RARE = 0.02          # ... in a hue (+-GLOW_HUE degrees) that at most this share of the picture's bright,
GLOW_HUE = 15             # saturated pixels outside named lights has: a lit highlight takes the light's hue,
GLOW_TINT = 0.8           # ... tinting its halo: the ring 3-6 px out at least this share of its saturation (a
                          # pale reflection leaves it duller), and at least half of the spot shown
GLOW_SHAPE = (20, 0.6, 0.2)   # a found spot grows to its glowing shape: connected pixels within this many degrees
GLOW_REACH = 30               # of its hue, at least this share of its value and this saturation, at most this many
                              # px out, holes filled (the dark outline stops it; spots of one shape join)
SPARK_DARK = 0.15         # sparks: spots on a background layer in a named light's hue, in near darkness,
SPARK_PIXELS = 400
SPARK_EDGE = 2            # ... and more than this many px from the edge of a layer drawn above (a cutout's leftover)
OWN_SATURATION = (0.5, 0.7)   # a named own-light layer glows where saturation reaches these shares of its glow's
OWN_VALUE = (0.35, 0.55)      # ... (ramp) and the brightest channel these values (ramp); paper and smoke are lit


def own_light_weight(rgba):
    """(H, W) 0..1: the part of a caller-named own-light layer in its glowing colour. The glow's saturation is the
    75th percentile over the layer's bright solid pixels; paler (paper rim, brush gaps) and dark (smoke, rock)
    pixels weigh 0 and take the light like any other layer."""
    import numpy as np

    rgb = rgba[..., :3].astype(np.float64) / 255.0
    v = rgb.max(-1)
    sat = (v - rgb.min(-1)) / np.maximum(v, 1e-6)
    solid = rgba[..., 3] >= 128
    bright = solid & (v >= OWN_VALUE[1])
    if not bright.any():
        return np.zeros(v.shape)
    top = float(np.percentile(sat[bright], 75))
    lo, hi = OWN_SATURATION[0] * top, OWN_SATURATION[1] * top
    ramp = lambda x, a, b: np.clip((x - a) / max(b - a, 1e-6), 0.0, 1.0)
    return ramp(sat, lo, hi) * ramp(v, *OWN_VALUE) * (rgba[..., 3] > 0)


def glow_facts(layers, *, emissive=(), unlit=()):
    """(facts, masks): layers and areas that make their own light (flames, sparks, glowing eyes, lamps) or are
    not lit (sky, sun, moon). Caller names come first (`source` "caller"); layer names and glowing spots
    (`_glow_spots`: small, bright, saturated, inside a darker part, fading out, in a hue the light does not
    explain, tinting its halo, grown to its whole glowing shape; or sparks of a named light on the background, off
    the edges of layers above) are suggestions (`source` "suggested"), with a mask per layer. Suggestions do not change the split; pass the accepted ones to `split(emissive=, unlit=)` and relight."""
    import re
    import numpy as np
    from scipy import ndimage

    facts, masks = {"emissive": [], "unlit": []}, {}
    context = _glow_context(layers, emissive, unlit)
    for layer in layers.ordered():
        if layer.blend != "normal":
            continue
        words = set(re.split(r"[^a-z]+", layer.name.lower()))
        for kind, named, vocab in (("emissive", emissive, EMISSIVE_WORDS), ("unlit", unlit, UNLIT_WORDS)):
            if layer.name in named:
                weight = own_light_weight(layer.rgba)
                masks[layer.name] = weight
                facts[kind].append({"layer": layer.name, "source": "caller", "mask": f"glow/{layer.name}.png",
                                    "share": round(float(weight[layer.alpha >= 128].mean()) if (layer.alpha >= 128).any()
                                                   else 0.0, 3)})
            elif words & vocab:
                facts[kind].append({"layer": layer.name, "source": "suggested", "reason": "layer name"})
        if layer.name in emissive or layer.name in unlit:
            continue
        spots, why = _glow_spots(layer, context)
        if spots.any():
            masks[layer.name] = spots
            facts["emissive"].append({"layer": layer.name, "source": "suggested", "reason": why,
                                      "pixels": int(spots.sum()), "mask": f"glow/{layer.name}.png"})
    return facts, masks


def _hsv(rgb):
    """(hue degrees, saturation, value) of float RGB."""
    import numpy as np

    v, lo = rgb.max(-1), rgb.min(-1)
    c = v - lo
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    safe = np.maximum(c, 1e-6)
    h = np.where(v == r, ((g - b) / safe) % 6, np.where(v == g, (b - r) / safe + 2, (r - g) / safe + 4)) * 60
    return h, c / np.maximum(v, 1e-6), v


def _hue_gap(h, ref):
    import numpy as np

    return np.abs((np.asarray(h) - ref + 180) % 360 - 180)


def _glow_context(layers, emissive=(), unlit=()):
    """Picture-wide facts for `_glow_spots`: hue and value of every visible pixel, which of them belong to named
    lights (caller or layer name), and the glow hues of those lights."""
    import re
    import numpy as np

    names = set(emissive) | set(unlit)
    top = np.full((layers.height, layers.width), -1)
    ordered = [l for l in layers.ordered() if l.blend == "normal"]
    for i, l in enumerate(ordered):
        top = np.where(l.alpha >= 128, i, top)
    h, s, v = _hsv(np.asarray(layers.composite())[..., :3].astype(np.float64) / 255)
    lights, hues = np.zeros(top.shape, bool), []
    seen = {l.name: top == i for i, l in enumerate(ordered)}
    for i, l in enumerate(ordered):
        if l.name in names or set(re.split(r"[^a-z]+", l.name.lower())) & (EMISSIVE_WORDS | UNLIT_WORDS):
            lights |= seen[l.name]
            bright = seen[l.name] & (s >= 0.5) & (v >= GLOW_VALUE)
            if bright.sum() > 50:
                hues.append(float(np.angle(np.exp(1j * np.radians(h[bright])).mean(), deg=True) % 360))
    return {"hue": h, "pool": (s >= GLOW_SATURATION) & (v >= 0.5) & ~lights, "light_hues": hues, "seen": seen,
            "top": top, "index": {l.name: i for i, l in enumerate(ordered)}}


def _glow_spots(layer, context):
    """(mask, reason) of the spots on one layer that glow by themselves; the mask is empty when none do."""
    import numpy as np
    from scipy import ndimage

    solid = layer.alpha >= 128
    out = np.zeros(solid.shape, bool)
    if solid.sum() < 200:
        return out, ""
    h, sat, v = _hsv(layer.rgba[..., :3].astype(np.float64) / 255)
    lum = luminance(to_linear(layer.rgba[..., :3]))
    seed = solid & (v >= GLOW_VALUE) & (sat >= GLOW_SATURATION) & (lum >= GLOW_CONTRAST * masked_blur(lum, solid, 20))
    lab, n = ndimage.label(ndimage.binary_closing(seed, iterations=1) & solid)
    pool, hues = context["pool"], context["light_hues"]
    backdrop = layer.role == "background"
    shown = context["seen"].get(layer.name, np.zeros(solid.shape, bool))
    edge = np.zeros(solid.shape, bool)
    if backdrop and layer.name in context["index"]:
        above = context["top"] > context["index"][layer.name]
        edge = ndimage.binary_dilation(above, iterations=SPARK_EDGE) & ~ndimage.binary_erosion(above, iterations=SPARK_EDGE)
    reasons, (low, high), pad = set(), GLOW_PIXELS, 16
    for i, box in enumerate(ndimage.find_objects(lab), 1):
        y0, y1 = max(box[0].start - pad, 0), min(box[0].stop + pad, solid.shape[0])
        x0, x1 = max(box[1].start - pad, 0), min(box[1].stop + pad, solid.shape[1])
        spot, s, L = lab[y0:y1, x0:x1] == i, solid[y0:y1, x0:x1], lum[y0:y1, x0:x1]
        area = int(spot.sum())
        if area < low or area > high * solid.sum():
            continue
        grow = lambda k: ndimage.binary_dilation(spot, iterations=k)
        ring, near, far = grow(14) & ~grow(3) & s, grow(2) & ~spot & s, grow(12) & ~grow(6) & s
        if ring.sum() < 10 or not near.any() or not far.any():
            continue
        core, outer = float(np.median(L[spot])), float(np.median(L[far]))
        dark = float(np.median(L[ring])) / max(core, 1e-6)
        bloom = (float(np.median(L[near])) - outer) / max(core - outer, 1e-6)
        hue = float(np.angle(np.exp(1j * np.radians(h[y0:y1, x0:x1][spot])).mean(), deg=True) % 360)
        alike = pool & (_hue_gap(context["hue"], hue) <= GLOW_HUE)
        own = int((alike[y0:y1, x0:x1] & grow(14)).sum())     # the spot and its halo do not count against it
        rare = (int(alike.sum()) - own) / max(int(pool.sum()) - own, 1)
        halo = grow(6) & ~grow(2) & s
        tint = (float(np.median(sat[y0:y1, x0:x1][halo])) if halo.any() else 0.0) / \
            max(float(np.median(sat[y0:y1, x0:x1][spot])), 1e-6)
        if (dark <= GLOW_DARK and bloom >= GLOW_BLOOM and rare <= GLOW_RARE and tint >= GLOW_TINT
                and shown[y0:y1, x0:x1][spot].mean() >= 0.5):
            reasons.add("small bright spots of a rare hue that fade into a darker part")
            out |= _glow_shape(lab == i, hue, h, sat, v, solid)
        elif (backdrop and area <= SPARK_PIXELS and dark <= SPARK_DARK and any(_hue_gap(hue, c) <= GLOW_HUE for c in hues)
              and not edge[y0:y1, x0:x1][spot].any()):
            reasons.add("sparks in a named light's hue in near darkness")
            out[y0:y1, x0:x1] |= spot
    return out, "; ".join(sorted(reasons))


def _glow_shape(spot, hue, h, sat, v, solid):
    """The whole glowing shape a found spot lies in (`GLOW_SHAPE`, `GLOW_REACH`): the spot alone when the shape
    would outgrow the size limit of a spot."""
    import numpy as np
    from scipy import ndimage

    ys, xs = np.nonzero(spot)
    y0, y1 = max(ys.min() - GLOW_REACH, 0), min(ys.max() + GLOW_REACH + 1, spot.shape[0])
    x0, x1 = max(xs.min() - GLOW_REACH, 0), min(xs.max() + GLOW_REACH + 1, spot.shape[1])
    box = (slice(y0, y1), slice(x0, x1))
    seed, gap, share, low = spot[box], *GLOW_SHAPE
    alike = (solid[box] & (_hue_gap(h[box], hue) <= gap) & (v[box] >= share * float(np.median(v[spot])))
             & (sat[box] >= low) & ndimage.binary_dilation(seed, iterations=GLOW_REACH))
    shape = ndimage.binary_fill_holes(ndimage.binary_propagation(seed, mask=alike | seed)) & solid[box]
    out = np.zeros(spot.shape, bool)
    out[box] = seed if shape.sum() > GLOW_PIXELS[1] * solid.sum() else shape
    return out


def gentle_seams(work, vis):
    """Limit the shading step between touching gentle parts of one main colour: each part, smallest last, is
    shifted toward the largest such neighbour until their seam levels differ by at most `GENTLE_STEP`."""
    import numpy as np
    from scipy import ndimage

    items = [wk for wk in work if "main" in wk["info"].get("gentle", {}) and not wk["planar"]]
    items.sort(key=lambda wk: -int((vis[wk["layer"].name] >= 0.5).sum()))
    done, limit = [], float(np.log1p(GENTLE_STEP))
    for wk in items:
        own = vis[wk["layer"].name] >= 0.5
        grown = ndimage.binary_dilation(own, iterations=3)
        main = np.asarray(wk["info"]["gentle"]["main"])
        for ref in done:
            if np.abs(np.asarray(ref["info"]["gentle"]["main"]) - main).sum() > GENTLE_CHROMA:
                continue
            other = vis[ref["layer"].name] >= 0.5
            ring_r = other & grown
            if ring_r.sum() < 20:
                continue
            ring_w = own & ndimage.binary_dilation(other, iterations=3)
            if ring_w.sum() < 20:
                continue
            d = float(np.median(np.log(np.maximum(luminance(ref["S"][ring_r]), 1e-6))) -
                      np.median(np.log(np.maximum(luminance(wk["S"][ring_w]), 1e-6))))
            shift = np.sign(d) * max(abs(d) - limit, 0.0)
            if shift:
                lin = to_linear(wk["rgb8"])
                S = wk["S"] * np.exp(shift)
                S = np.maximum(S, np.minimum(lin.max(-1, keepdims=True) / GENTLE_CLIP, 1.0))   # never clip
                wk["S"], wk["A"] = S, np.clip(lin / np.maximum(S, 1e-6), 0, 1)
                wk["info"]["gentle"]["seam_shift"] = round(float(shift), 3)
                wk["info"]["gentle"]["seam_with"] = ref["layer"].name
            break
        done.append(wk)


def mask_box(mask, pad=4):
    """Return (y0, y1, x0, x1) on a half-open, optionally padded mask extent."""
    import numpy as np

    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    h, w = mask.shape
    return (max(0, ys.min() - pad), min(h, ys.max() + pad + 1), max(0, xs.min() - pad), min(w, xs.max() + pad + 1))


# -- material groups -----------------------------------------------------------------------------------
def _kmeans(x, k, seed=0, iters=12):
    import numpy as np

    rng = np.random.default_rng(seed)
    sample = x if len(x) <= 20000 else x[rng.choice(len(x), 20000, replace=False)]
    centres = [sample[rng.integers(len(sample))]]
    for _ in range(1, k):
        d = np.min([((sample - c) ** 2).sum(1) for c in centres], axis=0)
        if d.sum() <= 1e-9:
            break
        centres.append(sample[rng.choice(len(sample), p=d / d.sum())])
    c = np.array(centres)
    for _ in range(iters):
        lab = np.argmin(((sample[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        for j in range(len(c)):
            if (lab == j).any():
                c[j] = sample[lab == j].mean(0)
    full = np.empty(len(x), np.int32)
    for s in range(0, len(x), 200000):
        full[s:s + 200000] = np.argmin(((x[s:s + 200000, None, :] - c[None]) ** 2).sum(-1), axis=1)
    return full, c


def _clusters(rgb8, mask, *, k=8, seed=0):
    """Colour k-means clusters of a layer's pixels with their stats and pixel adjacency (None if empty)."""
    import numpy as np
    from checks import colour

    h, w = mask.shape
    idx = np.nonzero(mask)
    if not len(idx[0]):
        return None
    px = rgb8[idx]
    lab = colour.srgb_to_lab(px, scale="byte")
    feats = np.column_stack([lab[:, 0] * 0.5, lab[:, 1], lab[:, 2]])
    uniq = len(np.unique((px // 8).astype(np.int32) @ np.array([1024, 32, 1])))
    kk = max(1, min(k, uniq))
    labels, _ = _kmeans(feats, kk, seed=seed)
    lin = to_linear(px)
    y = luminance(lin)
    tot = np.maximum(lin.sum(1, keepdims=True), 1e-4)
    chrom = lin / tot          # chromaticity: unchanged when shading scales a colour
    clusters = []
    for j in range(kk):
        sel = labels == j
        if not sel.any():
            continue
        lit = sel & (tot[:, 0] > 0.015)
        clusters.append({"id": j, "area": int(sel.sum()), "y": float(np.median(y[sel])),
                         "L": float(np.median(lab[sel, 0])), "chr": np.median(chrom[lit if lit.any() else sel], axis=0),
                         "rgb": np.median(lin[sel], axis=0)})
    lab_img = np.full((h, w), -1, np.int32)
    lab_img[idx] = labels
    adj = np.zeros((kk, kk), np.int64)
    for a_, b_ in ((lab_img[1:], lab_img[:-1]), (lab_img[:, 1:], lab_img[:, :-1])):
        pair = (a_ >= 0) & (b_ >= 0) & (a_ != b_)
        np.add.at(adj, (a_[pair], b_[pair]), 1)
    return {"idx": idx, "labels": labels, "lin": lin, "y": y, "kk": kk, "clusters": clusters,
            "adj": adj + adj.T, "total": len(px)}


def _is_ink(c):
    import numpy as np

    return c["L"] < 22 and float(np.linalg.norm(c["chr"] - 1 / 3)) < 0.05


SHADE_DIR_DEG = 8.0      # a band's log colour ratio to its lit neighbour within this of the shared shade ratio
SHADE_NEUTRAL_DEG = 4.0  # a shared ratio this close to grey needs no merge (chromaticity already matches)


def band_pairs(rgb8, mask, *, k=8, seed=0):
    """Touching (darker, lighter) colour-cluster pairs of one layer: [(log(dark / light) linear rgb, weight)].

    Under one light, every material's shadow band relates to its lit band by about the same colour ratio
    (ambient / (ambient + key)), so these ratios agree across materials; see `shared_shade_dir`."""
    import numpy as np

    cl = _clusters(rgb8, mask, k=k, seed=seed)
    if cl is None:
        return []
    out = []
    big = [c for c in cl["clusters"] if c["area"] >= 0.01 * cl["total"] and not _is_ink(c)]
    for d in big:
        for b in big:
            if b is d or not (0.08 <= d["y"] / max(b["y"], 1e-6) <= 0.85):
                continue
            touch = int(cl["adj"][d["id"], b["id"]])
            if touch < max(5, int(0.02 * np.sqrt(min(d["area"], b["area"])) * 4)):
                continue
            v = np.log(np.maximum(d["rgb"], 1e-4) / np.maximum(b["rgb"], 1e-4))
            out.append((v, float(min(d["area"], b["area"]))))
    return out


def shared_shade_dir(pairs_by_layer):
    """The picture's shared shade ratio direction (unit log-rgb vector) from `band_pairs` of each layer, or
    (None, info). It needs pairs from at least two layers, or three pairs, agreeing within SHADE_DIR_DEG, and
    a ratio that is not grey (grey ratios already merge by chromaticity)."""
    import numpy as np

    rows = [(li, v / np.linalg.norm(v), w_) for li, pairs in enumerate(pairs_by_layer) for v, w_ in pairs
            if np.linalg.norm(v) > 0.08]
    if not rows:
        return None, {"pairs": 0}
    cos_t = np.cos(np.radians(SHADE_DIR_DEG))
    best = None
    for _, u, _ in rows:
        sup = [(li, w_) for li, u2, w_ in rows if float(u @ u2) >= cos_t]
        layers_ = {li for li, _ in sup}
        score = sum(w_ for _, w_ in sup)
        if (len(layers_) >= 2 or len(sup) >= 3) and (best is None or score > best[0]):
            best = (score, u, len(sup), len(layers_))
    if best is None:
        return None, {"pairs": len(rows), "agreeing": 0}
    _, u, n_sup, n_lay = best
    members = np.array([u2 for _, u2, _ in rows if float(u @ u2) >= cos_t])
    u = members.mean(0)
    u /= np.linalg.norm(u)
    grey = np.ones(3) / np.sqrt(3)
    off = float(np.degrees(np.arccos(np.clip(abs(u @ grey), -1, 1))))
    info = {"pairs": len(rows), "agreeing": n_sup, "layers": n_lay, "off_grey_deg": round(off, 1),
            "ratio_dir": [round(float(v), 4) for v in u]}
    if off < SHADE_NEUTRAL_DEG or float(u @ grey) > 0:
        return None, info
    return u, info


def material_groups(rgb8, mask, *, k=8, chroma_tol=0.12, seed=0, shade_dir=None):
    """Group a layer's pixels into materials. Returns (groups (H, W) int16, -1 outside; info per group).

    Colour k-means clusters are merged into the group of a brighter, large cluster of near chromaticity (linear rgb / sum, within `chroma_tol`) when their luminance ratio could come from shading. Ink (L* < 22) never joins a lighter group. A small
    cluster brighter than its neighbour that is that neighbour's colour plus white light is a highlight of
    the neighbour (`info[g]["highlight"]` lists those pixels as a mask). `shade_dir` (from `shared_shade_dir`):
    a darker cluster whose log colour ratio to the group points along it joins too (a cel band under a
    coloured ambient light)."""
    import numpy as np

    h, w = mask.shape
    groups = np.full((h, w), -1, np.int16)
    cl = _clusters(rgb8, mask, k=k, seed=seed)
    if cl is None:
        return groups, []
    idx, labels, lin, y, kk, clusters, adj, total = (cl[k_] for k_ in ("idx", "labels", "lin", "y", "kk", "clusters",
                                                                      "adj", "total"))
    is_ink = _is_ink
    cos_shade = np.cos(np.radians(SHADE_DIR_DEG))

    def shade_band(c, ref):
        """`c` is `ref` under the picture's shared shade ratio."""
        if shade_dir is None or c["y"] >= ref["y"]:
            return False
        v = np.log(np.maximum(c["rgb"], 1e-4) / np.maximum(ref["rgb"], 1e-4))
        mag = float(np.linalg.norm(v))
        return 0.08 < mag < 3.0 and float(v @ shade_dir) / mag >= cos_shade

    def compatible(c, anchor):
        dchr = float(np.linalg.norm(c["chr"] - anchor["chr"]))
        grey = np.full(3, 1 / 3)
        neutral = np.linalg.norm(anchor["chr"] - grey) < 0.03 or np.linalg.norm(c["chr"] - grey) < 0.03
        if is_ink(c) and not is_ink(anchor):
            return False
        ratio = c["y"] / max(anchor["y"], 1e-6)
        rmin = 0.28 if neutral else 0.18
        if shade_band(c, anchor) and ratio >= 0.08:
            return True
        return dchr <= chroma_tol and rmin <= ratio <= 1.0 + HIGHLIGHT_MARGIN

    by_id = {c["id"]: c for c in clusters}

    def joins(c, g):
        if compatible(c, g["anchor"]):
            return True
        # A soft gradient cut into bands: join through a touching member one small step brighter.
        for mid in g["members"]:
            m_ = by_id[mid]
            if adj[c["id"], mid] >= 3 and float(np.linalg.norm(c["chr"] - m_["chr"])) <= chroma_tol \
                    and c["y"] >= STEP_RATIO * m_["y"] and c["y"] >= 0.08 * g["anchor"]["y"] \
                    and not (is_ink(c) and not is_ink(g["anchor"])):
                return True
            if adj[c["id"], mid] >= 3 and shade_band(c, m_) and not is_ink(c):
                return True
        return False

    # Small clusters brighter than every large one are highlight candidates, placed after the materials.
    y_big = max([c["y"] for c in clusters if c["area"] >= 0.08 * total] or [0.0])
    deferred = [c for c in clusters if c["area"] < 0.08 * total and c["y"] > y_big * (1 + HIGHLIGHT_MARGIN)]
    grp = []        # [{"anchor": cluster, "members": [ids], "highlight": [ids]}]
    for c in sorted((c for c in clusters if c not in deferred), key=lambda c: -c["y"]):
        for g in grp:
            if joins(c, g):
                g["members"].append(c["id"])
                break
        else:
            grp.append({"anchor": c, "members": [c["id"]], "highlight": []})
    for c in sorted(deferred, key=lambda c: c["y"]):
        best = max(grp, key=lambda g: sum(adj[c["id"], m] for m in g["members"] + g["highlight"]), default=None)
        if best is not None and sum(adj[c["id"], m] for m in best["members"] + best["highlight"]) >= 3 \
                and bool(np.all(c["rgb"] >= best["anchor"]["rgb"] * 0.9)):
            best["highlight"].append(c["id"])
            continue
        for g in grp:
            if joins(c, g):
                g["members"].append(c["id"])
                break
        else:
            grp.append({"anchor": c, "members": [c["id"]], "highlight": []})
    # A small group brighter than a touching group, and that group's colour plus white light, is its highlight.
    for g in list(grp):
        area = sum(by_id[m]["area"] for m in g["members"])
        if area >= 0.08 * total or len(grp) < 2:
            continue
        touch = {}
        for o in grp:
            if o is not g:
                touch[id(o)] = (sum(adj[m, n] for m in g["members"] for n in o["members"]), o)
        cnt, o = max(touch.values(), key=lambda t: t[0])
        a = o["anchor"]
        if cnt >= 3 and g["anchor"]["y"] > a["y"] * (1 + HIGHLIGHT_MARGIN) and bool(np.all(g["anchor"]["rgb"] >= a["rgb"] * 0.9)):
            o["highlight"].extend(g["members"])
            grp.remove(g)
    for g in grp:
        # The anchor (lit colour): brightest first, the member where the area reaches a tenth of the group.
        mem = sorted((by_id[m] for m in g["members"]), key=lambda m: -m["y"])
        area, acc = sum(m["area"] for m in mem), 0
        for m in mem:
            acc += m["area"]
            if acc >= 0.1 * area:
                g["anchor"] = m
                break
    cmap = np.full(kk, -1, np.int32)
    for gi, g in enumerate(grp):
        cmap[g["members"] + g["highlight"]] = gi
    groups[idx] = cmap[labels].astype(np.int16)
    info = []
    for gi, g in enumerate(grp):
        a = g["anchor"]
        sel = labels == a["id"]
        ya = y[sel]
        lo, hi = np.percentile(ya, 40), np.percentile(ya, 90)
        core = sel & (y >= lo) & (y <= hi)
        anchor_rgb = np.median(lin[core if core.any() else sel], axis=0)
        hl = np.zeros((h, w), bool)
        if g["highlight"]:
            hl[idx] = np.isin(labels, g["highlight"])
        info.append({"anchor": np.maximum(anchor_rgb, 1e-4), "highlight": hl,
                     "anchor_srgb": [int(v) for v in np.rint(encode(anchor_rgb) * 255)],
                     "area": int((groups == gi).sum())})
    return groups, info


def _bilateral_log(logs, valid, sigma_space, sigma_range):
    import cv2
    import numpy as np

    filled = fill_nearest(logs.astype(np.float32), valid)
    out = cv2.bilateralFilter(filled.astype(np.float32), d=-1, sigmaColor=float(sigma_range),
                              sigmaSpace=float(sigma_space))
    return out.astype(np.float64)


DARK_PAINT = 0.02         # linear luminance below which nothing counts as a highlight


def propose_anchored(rgb8, mask, *, detail=None, edge_stop=True, seed=0, shade_dir=None):
    """CPU proposal for one layer: (albedo_lin, shading_lin, info). `edge_stop=False` is the retinex variant."""
    import numpy as np

    h, w = mask.shape
    A = np.zeros((h, w, 3))
    S = np.ones((h, w, 3))
    box = mask_box(mask)
    info = {"groups": [], "highlight_px": 0}
    groups_full = np.full((h, w), -1, np.int16)
    if box is None:
        return A, S, info, groups_full
    y0, y1, x0, x1 = box
    rgb = rgb8[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1]
    lin = to_linear(rgb)
    Y = luminance(lin)
    diag = float(np.hypot(h, w))
    if edge_stop:
        groups, ginfo = material_groups(rgb, m, seed=seed, shade_dir=shade_dir)
    else:
        groups = np.where(m, 0, -1).astype(np.int16)
        yy = Y[m]
        anchor_y = np.percentile(yy, 90)
        core = m & (Y >= np.percentile(yy, 60)) & (Y <= anchor_y)
        ginfo = [{"anchor": np.maximum(np.median(lin[core if core.any() else m], axis=0), 1e-4),
                  "highlight": np.zeros_like(m), "area": int(m.sum())}]
    sig_s = detail if detail is not None else max(2.0, 0.004 * diag)
    a_loc = np.zeros(rgb.shape)
    s_loc = np.ones(rgb.shape)
    hl_all = np.zeros(m.shape, bool)
    for gi, g in enumerate(ginfo):
        gm = groups == gi
        if not gm.any():
            continue
        anchor = g["anchor"]
        ya = float(luminance(anchor))
        s_raw = np.maximum(Y / max(ya, 1e-6), 1e-4)
        # What is lighter than a black line and still dark is dark paint, not a reflection on the black.
        hl = gm & (g["highlight"] | ((s_raw > 1.0 + HIGHLIGHT_MARGIN) & (Y > DARK_PAINT)))
        base = gm & ~hl
        if not base.any():
            base = gm
        logs = np.log(np.minimum(s_raw, 1.0 + HIGHLIGHT_MARGIN))
        if edge_stop:
            sm = _bilateral_log(logs, base, sig_s, RANGE_SIGMA)
        else:
            sm = masked_blur(fill_nearest(logs, base), gm.astype(float), 0.03 * diag)
        s_lum = np.minimum(np.exp(sm), 1.0)
        # Shading colour: per-channel ratio to the anchor, relative to luminance, smoothed hard.
        ratio = lin / anchor
        chroma = ratio / np.maximum(s_raw[..., None], 1e-4)
        chroma = masked_blur(fill_nearest(chroma, base), base.astype(float), max(3.0, 2 * sig_s))
        chroma = np.clip(chroma / max(float(luminance(chroma[base].mean(0))), 1e-6), 0.5, 2.0)
        s_c = np.clip(s_lum[..., None] * chroma, 1e-4, 1.0)
        alb = np.where(hl[..., None], anchor * np.ones_like(lin), lin / s_c)
        a_loc[gm] = np.clip(alb[gm], 0, 1)
        s_loc[gm] = s_c[gm]
        hl_all |= hl
        info["groups"].append({"anchor_srgb": [int(v) for v in np.rint(encode(anchor) * 255)], "area": int(gm.sum()),
                               "highlight_px": int(hl.sum())})
    A[y0:y1, x0:x1] = a_loc
    S[y0:y1, x0:x1] = s_loc
    groups_full[y0:y1, x0:x1] = groups
    info["highlight_px"] = int(hl_all.sum())
    return A, S, info, groups_full


def transfer(source_rgb8, source_albedo_lin, layer_rgb8, mask, visible, *, sigma=1.5, light=None):
    """Move a whole-image albedo onto one layer: the source shading `source / albedo` is trusted where the
    layer is visible (share >= 0.9) and filled from there elsewhere; the layer albedo is `layer / shading`.

    `light` is the model's own shading. It then gives the light's colour: the plain quotient also holds every colour
    error of the model's albedo (blue trousers whose albedo came out black would be lit red)."""
    import numpy as np

    i_src = to_linear(source_rgb8[..., :3])
    s_src = i_src / np.maximum(source_albedo_lin, 1e-3)
    if light is not None:
        tint = masked_blur(np.asarray(light, np.float64), np.ones(mask.shape), max(2.0, min(mask.shape) * TINT_BLUR))
        tint = tint / np.maximum(luminance(tint), 1e-3)[..., None]
        s_src = (luminance(i_src) / np.maximum(luminance(source_albedo_lin), 1e-3))[..., None] * np.clip(tint, .25, 4)
    s_src = np.clip(s_src, 1e-3, 4.0)
    trust = mask & (visible >= 0.9)
    if not trust.any():
        trust = mask & (visible > 0)
    if not trust.any():
        return np.zeros(layer_rgb8.shape[:2] + (3,)), np.ones(layer_rgb8.shape[:2] + (3,))
    s = fill_nearest(s_src, trust)
    s = masked_blur(s, mask.astype(float), sigma) if sigma else s
    a = to_linear(layer_rgb8) / np.maximum(s, 1e-3)
    over = np.maximum(a.max(-1, keepdims=True), 1)      # past white the whole colour is scaled: clipping bleaches skin
    return a / over, s * over


def normalise(albedo_lin, shading_lin, mask, highlight=None, *, top=None):
    """Scale so the shading's NORM_PERCENTILE percentile on the layer is 1 (albedo scaled the other way).
    `top`: an albedo level that is not scaled past 1."""
    import numpy as np

    sel = mask if highlight is None else (mask & ~highlight)
    if not sel.any():
        return albedo_lin, shading_lin, 1.0
    k = float(np.percentile(luminance(shading_lin[sel]), NORM_PERCENTILE))
    k = max(k if top is None else min(k, 1 / max(float(top), 1e-3)), 1e-3)
    return np.clip(albedo_lin * k, 0, 1), shading_lin / k, k


TINT_BLUR = 0.01          # the light's colour changes slowly: blur of the model's shading, share of the shorter side
PLANE_MERGE_DEG = 15.0    # backdrop normal clusters closer than this are one plane
PLANE_MIN_SHARE = 0.05    # a plane covers at least this share of its layer


def backdrop_planes(normals, mask, *, max_planes=4, seed=0):
    """Split a backdrop into planes from its normals (a normal map or depth): (labels (H, W) int, -1 outside;
    [unit plane normal]) or None. Normals are smoothed, clustered, and clusters closer than PLANE_MERGE_DEG or
    smaller than PLANE_MIN_SHARE are merged into their nearest plane."""
    import numpy as np
    from scipy import ndimage

    if mask.sum() < 200:
        return None
    sm = np.stack([ndimage.gaussian_filter(np.where(mask, normals[..., c], 0.0), 3) for c in range(3)], -1)
    sm /= np.maximum(np.linalg.norm(sm, axis=-1, keepdims=True), 1e-9)
    x = sm[mask]
    labels, centres = _kmeans(x, max_planes, seed=seed)
    cents = [unit(x[labels == j].mean(0)) for j in range(max_planes) if (labels == j).any()]
    ids = [j for j in range(max_planes) if (labels == j).any()]
    share = {j: float((labels == j).mean()) for j in ids}
    keep = sorted(ids, key=lambda j: -share[j])
    planes = []                          # [(normal, [cluster ids])]
    cent = dict(zip(ids, cents))
    for j in keep:
        near = [p for p in planes if np.degrees(np.arccos(np.clip(p[0] @ cent[j], -1, 1))) < PLANE_MERGE_DEG]
        if near or share[j] < PLANE_MIN_SHARE:
            target = near[0] if near else max(planes, key=lambda p: p[0] @ cent[j]) if planes else None
            if target is not None:
                target[1].append(j)
                continue
        planes.append([cent[j], [j]])
    # Label each pixel by its own (unsmoothed) normal so plane seams stay sharp, then take a 5x5 majority so
    # normal noise does not speckle the labels; plane normals are the median of their raw normals.
    raw = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
    cn = np.array([unit(p[0]) for p in planes])
    near = (raw @ cn.T).argmax(-1)
    votes = np.stack([ndimage.uniform_filter(((near == i) & mask).astype(np.float64), 5) for i in range(len(cn))], -1)
    out = np.where(mask, votes.argmax(-1), -1).astype(np.int16)
    normals_p = []
    for i in range(len(cn)):
        sel = out == i
        normals_p.append(unit(np.median(raw[sel], axis=0)) if sel.any() else cn[i])
    return out, normals_p


FLAT_LEVEL_SPREAD = 0.15   # log spread of the light model's shading over a flat layer that still counts as even
FLAT_LEVEL_MIN = 0.1       # lowest light-model level given to a flat layer


def flat_level(normals, mask, light):
    """The light model's one shading level (RGB) for a layer that measures flat, or None when the model does
    not light it evenly (log luminance spread above FLAT_LEVEL_SPREAD: the art is unshaded paint) or lights it
    at or above GAIN_TRUST (keep its colour as its albedo, as the per-layer gain does)."""
    import numpy as np

    if mask.sum() < 20:
        return None
    s = np.minimum(shade(normals[mask], light), 1.0)
    y = np.log(np.maximum(luminance(s), 1e-4))
    if float(np.percentile(y, 90) - np.percentile(y, 10)) > FLAT_LEVEL_SPREAD:
        return None
    level = np.median(s, axis=0)
    if float(luminance(level)) >= GAIN_TRUST:
        return None
    return np.maximum(level, FLAT_LEVEL_MIN)


def layer_traits(rgb8, mask, shading_lin, *, backdrop=False):
    """Measured traits of one layer, reported with the split and used to choose its treatment.

    shading_std: spread of the smoothed log shading inside the layer (3 px in from its edge) after the CPU
    split; below FLAT_SHADING_STD the layer measures as flat (no form shading to explain). texture: spread
    of the source luminance that the smoothing removes (painted or photographic texture). tones: distinct
    colours (16 levels per channel) per thousand pixels (posterised art is low)."""
    import numpy as np
    from scipy import ndimage

    out = {"backdrop": bool(backdrop), "flat": False, "shading_std": None, "texture": None, "tones": None}
    inner = ndimage.binary_erosion(mask, iterations=3)
    if inner.sum() < 50:
        return out
    ls = np.log(np.maximum(luminance(shading_lin), 1e-3))
    wt = ndimage.gaussian_filter(mask.astype(float), 3)
    low = ndimage.gaussian_filter(np.where(mask, ls, 0.0), 3) / np.maximum(wt, 1e-6)
    ly = np.log(np.maximum(luminance(to_linear(rgb8)), 1e-3))
    ly_low = ndimage.gaussian_filter(np.where(mask, ly, 0.0), 3) / np.maximum(wt, 1e-6)
    q = (rgb8[inner] // 16).astype(np.int32) @ np.array([256, 16, 1])
    out.update(shading_std=round(float(low[inner].std()), 4), texture=round(float((ly - ly_low)[inner].std()), 4),
               tones=round(1000.0 * len(np.unique(q)) / inner.sum(), 2))
    out["flat"] = out["shading_std"] < FLAT_SHADING_STD
    return out


# -- normals and depth ---------------------------------------------------------------------------------
def bevel_height(mask, width=None):
    """Silhouette inflation: circular profile over the distance to the edge, flat top past `width`."""
    import numpy as np
    from scipy import ndimage

    if not mask.any():
        return np.zeros(mask.shape)
    # The frame is not an edge of the shape: past the canvas border the surface continues.
    dist = ndimage.distance_transform_edt(np.pad(mask, 1, mode="edge"))[1:-1, 1:-1]
    width = width or max(2.0, float(dist.max()) * 0.6)
    t = np.minimum(dist / width, 1.0)
    return np.sqrt(t * (2 - t)) * width


def backdrop_like(mask, min_share=0.2):
    """A layer that covers much of the canvas and runs off two or more of its edges (ground, wall, sky)."""
    if mask.mean() < min_share:
        return False
    edges = sum(bool(e.mean() > 0.15) for e in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    return edges >= 2


def normals_from_height(height, mask=None, strength=1.0):
    """Unit view-space normals (OpenGL: +y up) from a height field in pixels."""
    import numpy as np
    import normalmap

    hgt = np.asarray(height, dtype=np.float64)
    if mask is not None and mask.any():
        hgt = np.where(mask, hgt, masked_blur(fill_nearest(hgt, mask), mask.astype(float), 1.0))
    n = normalmap.height_to_normals(hgt, strength=1.0, convention="opengl", tileable=False)
    if strength != 1.0:
        n = n.copy()
        n[..., :2] *= strength
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n


DEPTH_SCALE = 0.5         # depth 0..1 is this share of the canvas diagonal deep: a table top then tilts as it looks
TORN_SLOPE = 5.0          # depth steeper than this (px per px) is a jump between two surfaces, not a slope of one


GENTLE = 2.0              # an estimate spends its range on the room and leaves the things in it too flat: their gentle
GENTLE_SLOPE = 0.5        # slopes (well under this) count this much more, a steep floor stays as it is


def depth_jumps(depth, scale):
    """(slopes, mask of the pixels on a jump between two surfaces, px size unit) of a depth map `scale` px deep."""
    import numpy as np
    from scipy import ndimage

    r = max(1.0, float(np.hypot(*depth.shape)) / 1448)
    gy, gx = np.gradient(depth * scale)
    steep = ndimage.maximum_filter(np.hypot(gx, gy), 3) > TORN_SLOPE
    return np.stack([gx, gy], -1), ndimage.binary_dilation(steep, iterations=round(2 * r)), r


def _calm(slope, height, sigma):
    """The slopes without the fine weave an estimate leaves on plain walls, not blurred across creases or outlines."""
    import cv2
    import numpy as np

    steps = np.dstack([slope, height * 0.02]).astype(np.float32)       # 0.15 of slope or 8 px of depth is an edge
    return cv2.bilateralFilter(steps, 0, 0.15, sigma)[..., :2].astype(np.float64)


def depth_normals(depth, mask, scale):
    """Unit normals of the surfaces in a relative depth map (0..1, larger = nearer; `scale` px deep).

    Where one thing ends in front of another the depth jumps. That jump is no surface: its slope would draw a dark
    line around every outline facing away from the light. Each side takes the slope of its own surface there, and
    the smoothing sees only surfaces, so it does not blend the two."""
    import numpy as np
    from scipy import ndimage

    slope, torn, r = depth_jumps(fill_nearest(np.asarray(depth, dtype=np.float64), mask), scale)
    surface = ndimage.binary_opening(mask & ~torn, iterations=round(2 * r))     # a sliver between two jumps has no slope
    if not surface.any():
        surface = mask
    slope = fill_nearest(masked_blur(slope, surface.astype(np.float64), 1.5 * r), surface)
    calm = _calm(slope, fill_nearest(np.asarray(depth, dtype=np.float64), mask) * scale, 8 * r)
    slope = slope + calm * GENTLE * np.exp(-np.square(calm).sum(-1, keepdims=True) / GENTLE_SLOPE ** 2)
    n = np.dstack([-slope[..., 0], slope[..., 1], np.ones(mask.shape)])
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def sharp_depth(depth):
    """Estimated depth with clean jumps: a pixel halfway between two surfaces moves to the nearer one of them.

    An estimate fades from the front thing to the ground behind it over a few pixels. That ramp would stand in the
    scene as a slanted wall and stripe every cast shadow that passes it."""
    import numpy as np
    from scipy import ndimage

    d = np.asarray(depth, dtype=np.float64)
    _, torn, r = depth_jumps(d, DEPTH_SCALE * float(np.hypot(*d.shape)))
    size = 2 * round(5 * r) + 1                         # the surfaces beside the jump: an estimate over- and undershoots on it
    low = ndimage.minimum_filter(np.where(torn, np.inf, d), size)
    high = ndimage.maximum_filter(np.where(torn, -np.inf, d), size)
    side = np.where(high - d < d - low, high, low)
    if not torn.any() or torn.all():
        return d
    return np.where(torn, np.where(np.isfinite(low), side, fill_nearest(d, ~torn)), d)


def layer_normals(mask, *, method="bevel", depth=None, normal_map=None, depth_scale=None):
    import numpy as np

    h, w = mask.shape
    flat = np.zeros((h, w, 3))
    flat[..., 2] = 1.0
    if not mask.any() or method == "flat":
        return flat
    if method == "map":
        n = fill_nearest(np.asarray(normal_map, dtype=np.float64), mask & np.isfinite(normal_map).all(-1))
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        return np.where(mask[..., None], n, flat)
    nb = normals_from_height(bevel_height(mask), mask) if method in ("bevel", "blend") else None
    if method == "bevel":
        return np.where(mask[..., None], nb, flat)
    # Depth (0..1 relative, larger = nearer) scaled to pixels: the canvas diagonal times depth_scale.
    nd = depth_normals(depth, mask, (depth_scale or DEPTH_SCALE) * float(np.hypot(h, w)))
    if method == "depth":
        return np.where(mask[..., None], nd, flat)
    n = nd + nb
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    return np.where(mask[..., None], n, flat)


def layer_depth(mask, visible, *, depth=None, rank=0.5, height=None):
    """Per-layer depth 0..1 (larger = nearer): the global depth where the layer is visible, filled
    elsewhere; without a depth map, the layer's draw rank plus a little silhouette inflation."""
    import numpy as np

    if depth is not None:
        trust = mask & (visible >= 0.5)
        d = fill_nearest(np.asarray(depth, dtype=np.float64), trust if trust.any() else mask)
        return np.where(mask, np.clip(d, 0, 1), 0.0)
    hgt = height if height is not None else bevel_height(mask)
    hmax = max(float(hgt.max()), 1e-6)
    return np.where(mask, np.clip(rank + 0.05 * hgt / hmax, 0, 1), 0.0)


# -- light estimation ----------------------------------------------------------------------------------
def _fib_dirs(n=700, zmin=-0.35):
    import numpy as np

    i = np.arange(n) + 0.5
    z = 1 - i / n * (1 - zmin)
    r = np.sqrt(np.maximum(0, 1 - z * z))
    phi = i * np.pi * (3 - np.sqrt(5))
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def _fit_ak(d, s, wts):
    """Weighted least squares s ~ a + k d with a, k >= 0. Returns (a, k, sse)."""
    import numpy as np

    sw = wts.sum()
    md, ms = (wts * d).sum() / sw, (wts * s).sum() / sw
    vd = (wts * (d - md) ** 2).sum()
    k = (wts * (d - md) * (s - ms)).sum() / vd if vd > 1e-12 else 0.0
    k = max(k, 0.0)
    a = max(ms - k * md, 0.0)
    if a == 0.0 and (wts * d * d).sum() > 0:
        k = max((wts * d * s).sum() / (wts * d * d).sum(), 0.0)
    sse = float((wts * (s - a - k * d) ** 2).sum())
    return a, k, sse


LIGHT_PRIOR = 2.0   # weight against key lights from below (y < -0.1) or behind (z < 0): rare in pictures


def _prior(l, behind=1.0):
    return 1.0 + LIGHT_PRIOR * (max(0.0, -float(l[1]) - 0.1) + behind * max(0.0, -float(l[2])))


def estimate_light(samples, *, seed=0, max_samples=30000):
    """Fit the Lambert + ambient model to samples [(normals (N, 3), shading_lin (N, 3), weight (N,))].

    Returns the light dict (direction, colour, intensity, ambient) plus `fit` facts (r2, pixels, method)."""
    import numpy as np

    if not samples:
        return default_light(note="no samples")
    n = np.concatenate([s[0] for s in samples])
    s = np.concatenate([s[1] for s in samples])
    wt = np.concatenate([s_[2] for s_ in samples])
    ok = np.isfinite(n).all(1) & np.isfinite(s).all(1) & (wt > 0)
    n, s, wt = n[ok], s[ok], wt[ok]
    if len(n) < 50:
        return default_light(note=f"too few samples ({len(n)})")
    rng = np.random.default_rng(seed)
    if len(n) > max_samples:
        pick = rng.choice(len(n), max_samples, replace=False, p=wt / wt.sum())
        n, s, wt = n[pick], s[pick], np.ones(max_samples)
    y = luminance(s)
    dirs = _fib_dirs()
    d_all = np.clip(n @ dirs.T, 0, None)          # (N, D)
    best = None
    for j in range(dirs.shape[0]):
        a, k, sse = _fit_ak(d_all[:, j], y, wt)
        sse *= _prior(dirs[j])
        if best is None or sse < best[0]:
            best = (sse, j, a, k)
    # Refine around the best direction.
    sse, j, a, k = best
    l = dirs[j]
    for step in (0.08, 0.03, 0.01):
        for _ in range(12):
            improved = False
            for axis in range(3):
                for sign in (-1, 1):
                    cand = unit(l + sign * step * np.eye(3)[axis])
                    a2, k2, sse2 = _fit_ak(np.clip(n @ cand, 0, None), y, wt)
                    sse2 *= _prior(cand)
                    if sse2 < sse - 1e-12:
                        sse, l, a, k, improved = sse2, cand, a2, k2, True
            if not improved:
                break
    d = np.clip(n @ l, 0, None)
    amb, ks = np.zeros(3), np.zeros(3)
    for c in range(3):
        amb[c], ks[c], _ = _fit_ak(d, s[:, c], wt)
    sse = _fit_ak(d, y, wt)[2]
    var = float((wt * (y - (wt * y).sum() / wt.sum()) ** 2).sum())
    r2 = 1 - sse / var if var > 1e-12 else 0.0
    inten = float(ks.max())
    colour = (ks / inten).tolist() if inten > 1e-6 else [1.0, 1.0, 1.0]
    return {"key": {"direction": [round(float(v), 4) for v in l], "colour": [round(float(v), 4) for v in colour],
                    "intensity": round(inten, 4)},
            "ambient": [round(float(v), 4) for v in amb], "model": "lambert_ambient", "space": VIEW_SPACE,
            "units": {"direction": "unit vector", "colour": "linear sRGB, max channel 1",
                      "intensity": "linear shading factor", "ambient": "linear shading factor per channel"},
            "fit": {"r2": round(float(r2), 4), "pixels": int(len(n)), "method": "direction grid + local search",
                    "known": bool(r2 >= LIGHT_MIN_R2 and len(n) >= LIGHT_MIN_PIXELS),
                    **({} if r2 >= LIGHT_MIN_R2 and len(n) >= LIGHT_MIN_PIXELS else
                       {"note": "too little curved, unlit surface to fit the light; pass light= to split"})}}


JOINT_BEHIND = 0.25       # joint fit: prior weight against lights from behind (backlit pictures exist)
RHO_GRID = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5, 7.0, 10.0, 16.0, 30.0)   # key / ambient


def _material_logs(mat, y):
    """Per-material centred values: y minus its material mean (mat sorted ascending)."""
    import numpy as np

    starts = np.flatnonzero(np.r_[True, mat[1:] != mat[:-1]])
    counts = np.diff(np.r_[starts, len(mat)])
    if y.ndim == 1:
        means = np.add.reduceat(y, starts) / counts
        return y - np.repeat(means, counts)
    means = np.add.reduceat(y, starts, axis=0) / counts[:, None]
    return y - np.repeat(means, counts, axis=0)


def _joint_sse(n, lg, mat, wt, l, rhos):
    """SSE per rho of centred log shading log(1 + rho n.l) against centred log colour `lg` (one channel)."""
    import numpy as np

    d = np.clip(n @ l, 0, None)
    pred = _material_logs(mat, np.log1p(d[:, None] * np.asarray(rhos)[None]))
    return (wt[:, None] * (lg[:, None] - pred) ** 2).sum(0)


RIVAL_DEG = 40.0          # joint fit: the best light at least this far away, without priors, fits better: unknown
SHADOW_AGAINST = 0.0      # joint fit: cast shadows (confidence >= SHADOW_MIN_CONF) whose mean cosine with the
SHADOW_MIN_CONF = 0.5     # light's shadow direction is below this point against it: unknown
JOINT_ZMIN = -1.0         # joint fit: the direction grid covers the whole sphere (backlit pictures exist)
SHADOW_WEIGHT = 1.0       # joint fit: weight of the cast-shadow direction against the colour evidence
FLOOR_NORMAL = (0.0, 0.89, 0.45)   # a typical floor seen from a little above, when no plane says otherwise


def shadow_directions(shadows, layers):
    """Cast-shadow evidence: [(unit image direction (x right, y up) from the caster's contact point to its
    shadow, confidence 0..1)]. `shadows`: split shadow rows {"rgba", "caster"}; `layers`: {name: alpha}."""
    import numpy as np

    out = []
    for sh in shadows:
        a = sh["rgba"][..., 3].astype(np.float64) / 255.0
        cast = layers.get(sh.get("caster"))
        if cast is None or a.sum() < 20:
            continue
        cm = cast > 127
        ys, xs = np.nonzero(cm)
        if len(ys) < 20:
            continue
        h = ys.max() - ys.min() + 1
        foot = ys >= ys.max() - max(2, int(0.05 * h))
        cx, cy = xs[foot].mean(), ys[foot].mean()
        yy, xx = np.nonzero(a > 0.05)
        wgt = a[yy, xx]
        sx, sy = (xx * wgt).sum() / wgt.sum(), (yy * wgt).sum() / wgt.sum()
        u = np.array([sx - cx, -(sy - cy)])
        mag = float(np.linalg.norm(u))
        if mag < 1e-6:
            continue
        out.append((u / mag, float(min(1.0, mag / (0.25 * h)))))
    return out


def _shadow_penalty(l, evidence, floor):
    """1 + weight x (1 - cos) / 2 between each shadow's image direction and the light's, along the floor."""
    import numpy as np

    if not evidence:
        return 1.0
    v = -np.asarray(l) + float(np.asarray(l) @ floor) * floor
    p2 = v[:2]
    n2 = float(np.linalg.norm(p2))
    pen = 0.0
    for u, conf in evidence:
        cos = float(p2 @ u) / n2 if n2 > 1e-6 else 0.0
        pen += conf * (1 - cos) / 2
    return 1.0 + SHADOW_WEIGHT * pen / len(evidence)


def shadow_agreement(l, evidence, floor):
    """Confidence-weighted mean cosine between the cast shadows' image directions and light `l`'s shadow
    direction along the floor (1 agree, -1 opposite), with the summed confidence; (None, 0) without shadows."""
    import numpy as np

    v = -np.asarray(l) + float(np.asarray(l) @ floor) * floor
    n2 = float(np.linalg.norm(v[:2]))
    conf = sum(c for _, c in evidence)
    if not evidence or n2 < 1e-6 or conf <= 0:
        return None, 0.0
    return float(sum(c * float(v[:2] @ u) / n2 for u, c in evidence) / conf), float(conf)


def estimate_light_joint(items, *, seed=0, max_samples=12000, shading=None, shadows=(), floor=None):
    """Fit one Lambert + ambient light over the whole picture from colour alone, robust to paint.

    `items`: [(normals (N, 3), linear colour (N, 3), material id (N,), weight (N,))]. Within one material
    (pixels of one paint: a material group, or a plane's paint) only colour ratios count, so each material's
    level is unknown paint times shading: log colour minus its material mean is fitted by
    log(amb + key n.l) minus its material mean. Ambient and key colour come out per channel (key / ambient
    ratio per channel); key and ambient colours are taken as opposites around grey, and the overall level is
    set from `shading` samples [(normals, shading_lin, weight)] when given (the split's own shading), else so
    that a fully lit surface has luminance 1. `shadows`: cast-shadow
    image directions from `shadow_directions`; they penalise lights whose shadow along the `floor` normal
    would point elsewhere."""
    import numpy as np

    items = [it for it in items if len(it[0])]
    if not items:
        return default_light(note="no samples")
    n = np.concatenate([it[0] for it in items])
    rgb = np.concatenate([it[1] for it in items])
    mat = np.concatenate([it[2] for it in items]).astype(np.int64)
    wt = np.concatenate([it[3] for it in items]).astype(np.float64)
    ok = np.isfinite(n).all(1) & (rgb.min(1) > 2e-3) & (wt > 0)
    n, rgb, mat, wt = n[ok], rgb[ok], mat[ok], wt[ok]
    # A material counts only if its normals vary (a flat face alone says nothing) and it has enough pixels.
    keep = np.zeros(len(n), bool)
    for m in np.unique(mat):
        sel = mat == m
        if sel.sum() >= 40 and float(np.linalg.norm(n[sel].std(0))) > 0.05:
            keep |= sel
    n, rgb, mat, wt = n[keep], rgb[keep], mat[keep], wt[keep]
    if len(n) < 200:
        return default_light(note=f"too few varied-normal material pixels ({len(n)})")
    # Large materials (a backdrop) count by the square root of their area, so they cannot outvote the rest.
    _, inv, cnt = np.unique(mat, return_inverse=True, return_counts=True)
    wt = wt / np.sqrt(cnt[inv])
    rng = np.random.default_rng(seed)
    if len(n) > max_samples:
        pick = rng.choice(len(n), max_samples, replace=False, p=wt / wt.sum())
        n, rgb, mat, wt = n[pick], rgb[pick], mat[pick], np.ones(max_samples)
    order = np.argsort(mat, kind="stable")
    n, rgb, mat, wt = n[order], rgb[order], mat[order], wt[order]
    lg = _material_logs(mat, np.log(luminance(rgb)))
    rhos = np.asarray(RHO_GRID)
    floor = unit(floor if floor is not None else FLOOR_NORMAL)
    pen = lambda l_: _prior(l_, JOINT_BEHIND) * _shadow_penalty(l_, shadows, floor)   # noqa: E731
    best = None
    grid = _fib_dirs(int(round(400 * (1 - JOINT_ZMIN) / 1.35)), zmin=JOINT_ZMIN)
    raw = np.empty(len(grid))
    for i, l in enumerate(grid):
        sse = _joint_sse(n, lg, mat, wt, l, rhos)
        j = int(np.argmin(sse))
        raw[i] = float(sse[j])
        val = raw[i] * pen(l)
        if best is None or val < best[0]:
            best = (val, l, float(rhos[j]))
    val, l, rho = best
    for step in (0.06, 0.02, 0.007):
        for _ in range(10):
            improved = False
            for axis in range(3):
                for sign in (-1, 1):
                    cand = unit(l + sign * step * np.eye(3)[axis])
                    rr = np.asarray([rho / 1.25, rho, rho * 1.25])
                    sse = _joint_sse(n, lg, mat, wt, cand, rr)
                    j = int(np.argmin(sse))
                    v2 = float(sse[j]) * pen(cand)
                    if v2 < val - 1e-12:
                        val, l, rho, improved = v2, cand, float(rr[j]), True
            if not improved:
                break
    # Per-channel key / ambient ratio at that direction.
    lgc = _material_logs(mat, np.log(rgb))
    fine = rho * np.geomspace(0.25, 4.0, 25)
    rho_c = np.array([float(fine[int(np.argmin(_joint_sse(n, lgc[:, c], mat, wt, l, fine)))]) for c in range(3)])
    var = float((wt * lg ** 2).sum())
    sse_l = float(_joint_sse(n, lg, mat, wt, l, [rho])[0])
    r2 = 1 - sse_l / var if var > 1e-12 else 0.0
    # Ambiguity: the best direction at least RIVAL_DEG away, without the priors, against the chosen one.
    far = np.asarray(grid) @ l < np.cos(np.radians(RIVAL_DEG))
    k_r = int(np.argmin(np.where(far, raw, np.inf))) if far.any() else None
    rival = float(raw[k_r]) / max(sse_l, 1e-12) if k_r is not None else np.inf
    # Level: shade = amb_c (1 + rho_c d). Match the split's own shading where given, else lit luminance 1.
    shape = lambda d: 1 + rho_c[None] * d[:, None]           # noqa: E731
    amb = None
    if shading:
        sn = np.concatenate([s_[0] for s_ in shading])
        ss = np.concatenate([s_[1] for s_ in shading])
        if len(sn) >= 50:
            f = shape(np.clip(sn @ l, 0, None))
            amb = np.clip((f * ss).sum(0) / np.maximum((f * f).sum(0), 1e-9), 1e-3, None)
    if amb is None:
        amb = np.ones(3)
    # Colour: only key / ambient per channel is seen, not either colour (white balance). Take key and ambient
    # as opposites around grey (sqrt(ambient x key) neutral, as a warm key with a cool fill), at the level
    # found above. Bench: lit-is-white 14/9/3 passes, opposites 15/15/5 (varied, validation, fresh holdout).
    lvl = float(luminance(amb))
    amb = rho_c ** -0.5
    amb = amb * lvl / max(float(luminance(amb)), 1e-9)
    # Scale (keeping the colour) so a fully lit surface reaches at most 1 in its top channel: no clipping.
    amb = amb / max(1.0, float((amb * (1 + rho_c)).max()))
    key = amb * rho_c
    inten = float(key.max())
    agree = shadow_agreement(l, shadows, floor)
    why = []
    if r2 < JOINT_MIN_R2 or len(n) < LIGHT_MIN_PIXELS // 4:
        why.append("too little shading variation within materials to fit the light")
    if rival < 1.0:
        why.append("a light at least %d degrees away explains the colours better; the priors chose this one"
                   % RIVAL_DEG)
    if agree[0] is not None and agree[1] >= SHADOW_MIN_CONF and agree[0] < SHADOW_AGAINST:
        why.append("the cast shadows point against this light")
    known = not why
    out = {"key": {"direction": [round(float(v), 4) for v in l], "colour": [round(float(v), 4) for v in key / inten],
                   "intensity": round(inten, 4)},
           "ambient": [round(float(v), 4) for v in amb], "model": "lambert_ambient", "space": VIEW_SPACE,
           "units": {"direction": "unit vector", "colour": "linear sRGB, max channel 1",
                     "intensity": "linear shading factor", "ambient": "linear shading factor per channel"},
           "fit": {"r2": round(float(r2), 4), "pixels": int(len(n)), "materials": int(len(np.unique(mat))),
                   "method": "joint: per-material colour ratios, direction grid + local search", "known": known,
                   "shadows": len(shadows), "shadow_cos": None if agree[0] is None else round(agree[0], 3),
                   "shadow_conf": round(agree[1], 3), "rival": round(float(min(rival, 99.0)), 4),
                   "rival_direction": [round(float(v), 3) for v in grid[k_r]] if k_r is not None else None}}
    if not known:
        out["fit"]["note"] = "; ".join(why) + "; pass light= to split"
    return out


def default_light(note=""):
    return {"key": {"direction": [-0.4, 0.5, 0.768], "colour": [1.0, 1.0, 1.0], "intensity": 0.6},
            "ambient": [0.4, 0.4, 0.4], "model": "lambert_ambient", "space": VIEW_SPACE,
            "fit": {"r2": None, "pixels": 0, "method": "default", "known": False, "note": note}}


def given_light(light):
    """A caller-supplied light dict, checked and completed (key direction normalised, colour default white)."""
    import numpy as np

    try:
        key = light["key"]
        d = unit(np.asarray(key["direction"], dtype=np.float64))
        inten = float(key.get("intensity", 0.6))
        colour = [float(v) for v in key.get("colour", (1.0, 1.0, 1.0))]
        amb = light.get("ambient", 0.4)
        amb = [float(amb)] * 3 if np.isscalar(amb) else [float(v) for v in amb]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"light needs key.direction, key.intensity and ambient: {exc}") from None
    if len(colour) != 3 or len(amb) != 3 or not np.isfinite(d).all() or np.linalg.norm(d) < 0.5:
        raise ValueError("light key.direction needs 3 finite numbers; colour and ambient 3 numbers each")
    return {"key": {"direction": [round(float(v), 4) for v in d], "colour": colour, "intensity": inten},
            "ambient": amb, "model": "lambert_ambient", "space": VIEW_SPACE,
            "fit": {"r2": None, "pixels": 0, "method": "given", "known": True}}


# -- shadows -------------------------------------------------------------------------------------------
def caster_contact_region(mask, radius=0, *, point=None, lower_fraction=0.0):
    """Select a caster silhouette or proximity band, optionally around its point or lower edge."""
    import numpy as np
    from scipy import ndimage

    region = ndimage.binary_dilation(mask, iterations=radius) if radius else mask.copy()
    if point is not None:
        y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
        return region & ((x - point[0]) ** 2 + (y - point[1]) ** 2 <= (radius * 3) ** 2)
    if lower_fraction and (box := mask_box(mask, pad=0)):
        y0, y1, _, _ = box
        cut = y0 + int(lower_fraction * (y1 - 1 - y0))
        region[:min(cut, max(0, y1 - 1 - radius))] = False
    return region


def caster_of(shadow_alpha, layers):
    """Name of the figure or element whose lower edge overlaps the shadow most (None if nothing does)."""
    import numpy as np
    from scipy import ndimage

    sm = shadow_alpha > 0
    if not sm.any():
        return None
    grow = ndimage.binary_dilation(sm, iterations=max(3, int(0.04 * np.hypot(*sm.shape))))
    best, name = 0, None
    for layer in layers:
        if layer.blend != "normal" or layer.role in ("background", "shadow"):
            continue
        a = layer.alpha > 127
        if not a.any() or backdrop_like(a):
            continue
        low = caster_contact_region(a, lower_fraction=.6)
        score = int((low & grow).sum())
        if layer.role == "figure":
            score *= 2
        if score > best:
            best, name = score, layer.name
    return name


# -- driver --------------------------------------------------------------------------------------------
def _single(source):
    import numpy as np
    import layerset

    src = np.asarray(source)
    h, w = src.shape[:2]
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., :3] = src[..., :3]
    rgba[..., 3] = src[..., 3] if src.shape[2] == 4 else 255
    out = layerset.LayerSet(w, h, source={"name": "image", "kind": "light_split"})
    out.add("image", rgba, role="element", z=0.0)
    return out


NORMAL_FALLBACK = ("silhouette bevel normals (depth plus bevel when depth is given): no backdrop planes, and "
                   "the light fit has only the bevel's guess of curved surfaces")


def model_normals(paths, *, use="auto", priority=1):
    """(normal maps or Nones, facts) for pictures on disk: Marigold Normals v1.1 when it is installed
    (`use="auto"`) or required (`"marigold"`, raising when missing); `"none"` skips it. `facts` names the
    model, revision and licence, or the fallback and why; pass it to `split(normal_facts=...)`."""
    import light_models

    n = len(paths)
    if use == "none":
        return [None] * n, {"normal_map": None, "fallback": NORMAL_FALLBACK, "reason": "not asked for"}
    if not light_models.available("normals"):
        if use == "marigold":
            raise RuntimeError("Marigold Normals v1.1 is not installed (models/marigold-normals-v1-1 and an "
                               "interpreter with Diffusers' Marigold pipelines)")
        return [None] * n, {"normal_map": None, "fallback": NORMAL_FALLBACK,
                            "reason": "Marigold Normals v1.1 not installed, or no Diffusers interpreter"}
    return light_models.normals(paths, priority=priority), marigold_facts()


def marigold_facts():
    import light_models

    return {"normal_map": "Marigold Normals v1.1", "revision": light_models.MODELS["normals"]["revision"],
            **light_models.LICENCE}


def split(source, layers=None, *, engine="auto", normals="auto", depth=None, normal_map=None,
          albedo=None, light_samples="lit", seed=0, detail=None, consistent=True, flat_shading="flat",
          light=None, light_fit="joint", band_merge=True, normal_facts=None, strength=GENTLE_STRENGTH,
          emissive=(), unlit=(), shading=None):
    """Run the light split. `source`: (H, W, 3|4) uint8. `layers`: a LayerSet aligned with it (or None).

    `albedo`: (H, W, 3) linear albedo for whole-image engines (`marigold` output or an `albedo_image`).
    `shading`: the model's linear shading that came with it, if any; gives the light's colour (`transfer`).
    `depth`: (H, W) relative depth, larger = nearer. `normal_map`: (H, W, 3) unit view-space normals.
    `flat_shading`: "flat" keeps a flat layer (a backdrop, ground or sky, or a layer whose shading measures
    as flat, such as a box face) unshaded: albedo = its colour, shading 1, flat normals, so painted texture
    and gradients stay in the albedo (a plane has no form shading); "split" splits it like any other layer.
    Each layer reports its measured traits (`stats["traits"]`). With a normal map (or depth plus a given `light`),
    a flat backdrop is split into planes by its normals and each plane gets the light model's level
    (`stats["planes"]`).
    `light`: a caller-supplied light dict ({"key": {"direction", "colour", "intensity"}, "ambient"}) used instead
    of the fit. Without one, a picture with no curved, unlit-by-highlight surface to fit gives
    `light["fit"]["known"] == False` (a default light; ask the caller for one).
    `normal_facts`: where the normal map came from (`model_normals`), kept in `report["normal_map"]`.
    `light_fit`: "joint" (default) fits one light over all layers from colour ratios within each material, so
    paint differences do not count, plus cast-shadow directions; "shading" fits the split's shading of curved
    layers. `band_merge`: find the picture's shared shadow colour ratio (`shared_shade_dir`) and merge cel
    bands of one material under a coloured ambient light.
    `engine="gentle"` removes only each part's broad, smooth light (`propose_gentle`, `strength` 0..1) and keeps
    painted lines and fine detail: no bands, no clustering, no light-consistent gain; only backdrops stay flat.
    `engine="auto"` (default) runs `anchored` and the light fit, and switches to `gentle` when the fit is
    unknown (a given `light` is used after that choice); `report["engine_choice"]` says which and why.
    `emissive`, `unlit`: layer names that make their own light or are not lit (sky, sun); their pixels in the
    glowing colour (`own_light_weight`) keep their source colour as albedo with shading 1, the rest is split. `report["glow"]` lists them with suggestions (`glow_facts`)."""
    import numpy as np

    if engine == "auto":
        args = dict(normals=normals, depth=depth, normal_map=normal_map, albedo=albedo, light_samples=light_samples,
                    seed=seed, detail=detail, consistent=consistent, flat_shading=flat_shading, light_fit=light_fit,
                    band_merge=band_merge, normal_facts=normal_facts, strength=strength, emissive=emissive,
                    unlit=unlit, shading=shading)
        probe = split(source, layers, engine="anchored", light=None, **args)
        fit = probe.light["fit"]
        if fit.get("known", True):
            out = probe if light is None else split(source, layers, engine="anchored", light=light, **args)
            out.report["engine_choice"] = "auto: the light fit is known, so anchored"
        else:
            out = split(source, layers, engine="gentle", light=light, **args)
            out.report["engine_choice"] = ("auto: the light fit is unknown (" + str(fit.get("note") or "no note") +
                                           f"), so gentle at strength {strength}")
        return out
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    if normals not in NORMALS:
        raise ValueError(f"normals must be one of {NORMALS}")
    if light_fit not in ("shading", "joint"):
        raise ValueError("light_fit must be shading or joint")
    if engine in ("marigold", "albedo_image") and albedo is None:
        raise ValueError(f"engine {engine} needs a whole-image albedo (light_models.intrinsics or an image)")
    src = np.asarray(source)
    stack = layers if layers is not None else _single(src)
    h, w = stack.height, stack.width
    if src.shape[:2] != (h, w):
        raise ValueError("source and layers differ in size")
    method = normals
    if method == "auto":
        method = "map" if normal_map is not None else ("blend" if depth is not None else "bevel")
    if method == "map" and normal_map is None:
        raise ValueError("normals=map needs normal_map")
    if method in ("depth", "blend") and depth is None:
        raise ValueError(f"normals={method} needs depth")
    vis = stack.visible_masks()
    ordered = stack.ordered()
    normal_layers = [l for l in ordered if l.blend == "normal"]
    n_rank = max(1, len(normal_layers))
    out_layers, shadows, work = [], [], []
    shade_dir, shade_info = None, None
    if engine == "anchored" and band_merge:
        pairs = []
        for layer in normal_layers:
            box = mask_box(layer.alpha > 0)
            if box is not None:
                y0, y1, x0, x1 = box
                pairs.append(band_pairs(layer.rgba[y0:y1, x0:x1, :3], layer.alpha[y0:y1, x0:x1] > 0, seed=seed))
        shade_dir, shade_info = shared_shade_dir(pairs)
    for layer in ordered:
        if layer.blend != "normal":
            if layer.blend == "multiply" or layer.role == "shadow":
                shadows.append({"name": layer.name, "rgba": layer.rgba.copy(), "z": layer.z,
                                "caster": caster_of(layer.alpha, ordered), "opacity": layer.opacity})
            continue
        mask = layer.alpha > 0
        rgb8 = layer.rgba[..., :3]
        if engine == "gentle":
            A, S, info, groups = propose_gentle(rgb8, mask, strength=strength)
        elif engine in ("anchored", "retinex"):
            A, S, info, groups = propose_anchored(rgb8, mask, detail=detail, edge_stop=engine == "anchored", seed=seed,
                                                  shade_dir=shade_dir)
        else:
            A, S = transfer(src, albedo, rgb8, mask, vis[layer.name], light=shading)
            info, groups = {"groups": []}, np.where(mask, 0, -1).astype(np.int16)
        # A reflection or a lamp can be much brighter than the lit surfaces: a whole-image model's albedo is not
        # pushed into white for them, they go to the highlight.
        top = None if engine not in ("marigold", "albedo_image") or not mask.any() else np.percentile(A.max(-1)[mask], 98)
        A, S, k = normalise(A, S, mask, top=top)
        rank = (normal_layers.index(layer) + 0.5) / n_rank
        traits = layer_traits(rgb8, mask, S, backdrop=layer.role == "background" or backdrop_like(mask))
        info["traits"] = traits
        planar = flat_shading == "flat" and (traits["backdrop"] or (traits["flat"] and engine != "gentle"))
        # A backdrop or a layer that measures as flat is not a raised shape: no silhouette inflation for it.
        lm = method
        if (traits["backdrop"] or planar) and method in ("bevel", "blend"):
            lm = "depth" if method == "blend" and traits["backdrop"] else "flat"
        nrm = layer_normals(mask, method=lm, depth=depth, normal_map=normal_map)
        dep = layer_depth(mask, vis[layer.name], depth=depth, rank=rank)
        work.append({"layer": layer, "rgb8": rgb8, "mask": mask, "A": A, "S": S, "k": k, "info": info,
                     "groups": groups, "normal": nrm, "depth": dep, "flat": lm == "flat", "planar": planar})

    def evidence(wk):
        layer, mask = wk["layer"], wk["mask"]
        if light_samples == "lit" and (layer.role == "background" or wk["flat"]):
            return None
        # Pixels the split explains with shading alone (no highlight), fully visible, not ink.
        lit = to_linear(wk["rgb8"])
        sel = mask & (vis[layer.name] >= 0.9) & (luminance(lit) <= luminance(wk["A"] * wk["S"]) * 1.02 + 1e-3)
        if layer.role != "background":
            sel &= (wk["groups"] >= 0) & (wk["A"].max(-1) > 0.03)
        return sel if sel.sum() >= 20 else None

    samples = []
    for wk in work:
        sel = evidence(wk)
        if sel is not None:
            samples.append((wk["normal"][sel], wk["S"][sel], vis[wk["layer"].name][sel]))
    if light is not None:
        light = given_light(light)
    elif light_fit == "joint":
        items = []
        for li, wk in enumerate(work):
            lit = to_linear(wk["rgb8"])
            sel = wk["mask"] & (vis[wk["layer"].name] >= 0.9) & (wk["groups"] >= 0)
            sel &= luminance(lit) <= luminance(wk["A"] * wk["S"]) * 1.02 + 1e-3      # not highlight
            nrm = wk["normal"]
            if wk["layer"].role == "background" or wk["info"]["traits"]["backdrop"]:
                # A backdrop's planes each have one normal and an unknown paint (a darker floor of the wall's
                # hue is usually darker paint), so a backdrop says nothing about the light.
                continue
            if sel.sum() >= 40:
                items.append((nrm[sel], lit[sel], li * 1000 + wk["groups"][sel].astype(np.int64),
                              vis[wk["layer"].name][sel]))
        floor = None
        for wk in work:
            if method == "map" and (wk["layer"].role == "background" or wk["info"]["traits"]["backdrop"]):
                planes = backdrop_planes(wk["normal"], wk["mask"])
                if planes is not None:
                    floor = max(planes[1], key=lambda pn: pn[1])
                    floor = floor if floor[1] > 0.3 else None
        alphas = {wk["layer"].name: wk["layer"].alpha for wk in work}
        light = estimate_light_joint(items, seed=seed, shading=samples, shadows=shadow_directions(shadows, alphas),
                                     floor=floor)
    else:
        light = estimate_light(samples, seed=seed)
    if consistent and engine != "gentle" and light["fit"].get("known", True):
        # One gain per layer so its shading level agrees with the fitted light: a layer that is wholly in
        # shadow keeps its darkness in the shading, not in the albedo.
        for wk in work:
            sel = evidence(wk)
            if sel is None or wk["layer"].role == "background":
                continue
            s_model = luminance(np.minimum(shade(wk["normal"][sel], light), 1.0))
            s_pred = luminance(wk["S"][sel])
            g = float(np.clip((s_model * s_pred).sum() / max((s_pred * s_pred).sum(), 1e-9), 0.25, 1.0))
            if engine in ("marigold", "albedo_image"):      # the model's paint is not pushed past white for it
                g = max(g, min(float(np.percentile(wk["A"].max(-1)[wk["mask"]], 98)), 1.0))
            if g > GAIN_TRUST:      # weak evidence: keep the layer's lit colour as its albedo
                continue
            wk["S"], wk["A"], wk["k"] = wk["S"] * g, np.clip(wk["A"] / g, 0, 1), wk["k"] * g
            wk["info"]["light_gain"] = round(g, 4)
    for wk in work:
        if wk["planar"] and engine == "gentle":
            wk["A"], wk["S"], wk["k"] = to_linear(wk["rgb8"]), np.ones(wk["A"].shape), 1.0
            wk["info"]["flat_shading"] = "unshaded (backdrop)"
            continue
        if wk["planar"]:
            lin = to_linear(wk["rgb8"])
            planes = None
            given = light["fit"].get("method") == "given"
            if wk["layer"].role == "background" or wk["info"]["traits"]["backdrop"]:
                # Planes need a known light. Relative depth has no scale, so its plane tilts are only trusted
                # with a caller-supplied light (bench: fitted light + depth planes lost on one key set).
                if (method == "map" and light["fit"].get("known", True)) or (method in ("depth", "blend") and given):
                    planes = backdrop_planes(wk["normal"], wk["mask"])
            elif (method == "map" and light["fit"].get("known", True)) or given:
                # An object that measures flat is often one wholly in shadow (a backlit scene): when the light
                # model agrees it is evenly lit and below GAIN_TRUST, that level is its shading, not its paint.
                level = flat_level(wk["normal"], wk["mask"] & (vis[wk["layer"].name] >= 0.5), light)
                if level is not None:
                    wk["A"], wk["S"], wk["k"] = np.clip(lin / level, 0, 1), np.broadcast_to(level, lin.shape).copy(), 1.0
                    wk["info"]["flat_shading"] = f"evenly lit by the light model at {float(luminance(level)):.3f}"
                    continue
            if planes is None or len(planes[1]) < 2:
                wk["A"], wk["S"], wk["k"] = lin, np.ones(lin.shape), 1.0
                wk["info"]["flat_shading"] = "unshaded (flat layer)"
                continue
            labels, normals_p = planes
            levels = [np.clip(shade(n[None], light)[0], 1e-3, 1.0) for n in normals_p]
            top = max(float(luminance(v)) for v in levels)
            S = np.ones(lin.shape)
            nrm = wk["normal"].copy()
            for i, (n, v) in enumerate(zip(normals_p, levels)):
                S[labels == i] = v / max(top, 1e-6)
                nrm[labels == i] = n
            wk["A"], wk["S"], wk["k"], wk["normal"] = np.clip(lin / S, 0, 1), S, 1.0, nrm
            wk["info"]["flat_shading"] = f"{len(normals_p)} planes, light-model level each"
            wk["info"]["planes"] = [{"normal": [round(float(c), 3) for c in n], "level": round(float(luminance(v)) / top, 3),
                                     "share": round(float((labels == i).sum() / max(wk["mask"].sum(), 1)), 3)}
                                    for i, (n, v) in enumerate(zip(normals_p, levels))]
    if engine == "gentle":
        gentle_seams(work, vis)
    own_light = set(emissive) | set(unlit)
    for wk in work:
        if wk["layer"].name in own_light:      # the glowing colour keeps its source colour; paper and smoke stay lit
            weight = own_light_weight(wk["layer"].rgba)[..., None]
            wk["A"] = weight * to_linear(wk["rgb8"]) + (1 - weight) * wk["A"]
            wk["S"] = weight + (1 - weight) * wk["S"]
            wk["info"]["flat_shading"] = "own light (caller): glowing colour keeps its source colour, shading 1"
            wk["info"]["own_light_share"] = round(float(weight[..., 0][wk["layer"].alpha >= 128].mean()), 3)
    for wk in work:
        layer = wk["layer"]
        a8, s8, h8 = exact_split(wk["rgb8"], wk["A"], wk["S"])
        model = np.minimum(shade(wk["normal"], light), 1.0)
        res = np.where(wk["mask"][..., None], s8 / 255.0 - encode(model), 0.0)
        m = wk["mask"]
        stats = {"engine": engine, "norm_gain": round(wk["k"], 4), **wk["info"],
                 "residual_mean_abs": round(float(np.abs(res[m]).mean()), 4) if m.any() else 0.0}
        out_layers.append(LayerSplit(layer.name, layer.alpha.copy(), a8, s8, h8, wk["normal"], wk["depth"], res,
                                     wk["groups"], group=tuple(layer.group), role=layer.role, z=layer.z, stats=stats))
    report = {"schema": SCHEMA, "engine": engine, "engine_info": ENGINE_INFO[engine], "normals": method,
              "layers": len(out_layers), "shadows": len(shadows), "light_fit": light.get("fit"),
              "consistent": consistent, "shade_ratio": shade_info,
              "normal_map": normal_facts or ({"normal_map": "caller"} if normal_map is not None else
                                             {"normal_map": None, "fallback": NORMAL_FALLBACK})}
    report["glow"], glow_masks = glow_facts(stack, emissive=emissive, unlit=unlit)
    return Split(w, h, out_layers, shadows, light, report, {"glow_masks": glow_masks})

"""Read lit, shade, highlight and line tones from a region of a design view."""
import numpy as np
from PIL import Image

# Palette shade keeps a readable terminator even when the design shades softly or the base is
# dark: at most SHADE_MAX of the lit luminance and at least SHADE_STEP darker in OKLab lightness.
SHADE_MAX = .45
SHADE_STEP = .12


import depth_map
from checks import colour


def to_linear(c):
    return colour.srgb_to_linear(c, scale="unit")


def to_srgb(c):
    return colour.linear_to_srgb_unit(c)


def oklab(rgb):
    return colour.srgb_to_oklab(rgb, scale="unit")


def hexcolor(rgb):
    return "#" + "".join(f"{round(float(x) * 255):02x}" for x in np.clip(rgb, 0, 1))


def extract(path, box=(0, 0, 1, 1), k=6):
    """Cluster the region, ignoring transparent pixels and the border background colour."""
    with Image.open(path) as im:
        im = depth_map.eight_bit(im).convert("RGBA")
        w, h = im.size
        # The background is the colour around the whole sheet, not around the box.
        full = np.asarray(im)
        edge = np.concatenate([full[0], full[-1], full[:, 0], full[:, -1]])[:, :3] / 255
        del full
        background = np.median(edge, 0)
        im = im.crop((round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h)))
        im.thumbnail((160, 160), Image.Resampling.BOX)
    a = np.asarray(im, dtype=float) / 255
    rgb = a[..., :3].reshape(-1, 3)
    keep = (a[..., 3].ravel() > .5) & (np.abs(rgb - background).max(1) > .06)
    if keep.sum() < 16:
        keep = a[..., 3].ravel() > .5
    rgb = rgb[keep]
    if not len(rgb):
        raise ValueError("Palette region has no opaque pixels")
    lab = oklab(rgb)
    k = min(k, len(rgb))
    # Deterministic start at lightness quantiles.
    order = np.argsort(lab[:, 0])
    centers = lab[order[np.linspace(0, len(order) - 1, k).astype(int)]]
    for _ in range(12):
        label = ((lab[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        centers = np.array([lab[label == i].mean(0) if (label == i).any() else centers[i] for i in range(k)])
    rows = []
    for i in range(k):
        sel = label == i
        if sel.any():
            rows.append(dict(color=hexcolor(rgb[sel].mean(0)), weight=round(float(sel.mean()), 4),
                             lightness=round(float(centers[i, 0]), 4)))
    return sorted(rows, key=lambda r: r["lightness"])


def rgb(color):
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def luminance(lin):
    return float(lin @ np.array([.2126, .7152, .0722]))


def roles(colors, base=None):
    """Read the design's shading relation and apply it to the material's base #RRGGBB.

    The dominant cluster is the design's lit tone. Shade is the most common darker tone of the
    same hue (0.45 of the lit tone if there is none, as in flat designs), kept as a linear ratio so
    it also multiplies a base texture. The ratio is deepened where needed to keep form contrast
    (SHADE_MAX, SHADE_STEP). Highlight brightening and rim keep the base hue. Line is the darkest
    tone when it is dark enough to be ink.
    """
    labs = [oklab(rgb(c["color"])) for c in colors]
    weights = [c["weight"] for c in colors]
    lit = int(np.argmax(weights))
    lit_lab = labs[lit]

    def hue_close(lab):
        chroma = np.hypot(*lab[1:])
        lit_chroma = np.hypot(*lit_lab[1:])
        if lit_chroma < .03:
            return chroma < .06
        if chroma < .4 * lit_chroma:
            return False
        return np.dot(lab[1:], lit_lab[1:]) / (chroma * lit_chroma) > .8

    # Ignore specks such as antialiased edges: a shade covers 3% of the box, a highlight 1%.
    shades = [i for i, lab in enumerate(labs) if i != lit and hue_close(lab) and weights[i] >= .03
              and .5 * lit_lab[0] < lab[0] < .95 * lit_lab[0]]
    lights = [i for i, lab in enumerate(labs) if i != lit and hue_close(lab) and weights[i] >= .01
              and lab[0] > lit_lab[0] * 1.04]
    lit_lin = to_linear(rgb(colors[lit]["color"]))
    if shades:
        shade_lin = to_linear(rgb(colors[max(shades, key=lambda i: weights[i])]["color"]))
        # Channels with almost no light carry no reliable ratio. Use the luminance ratio there.
        overall = luminance(shade_lin) / max(luminance(lit_lin), 1e-4)
        ratio = np.where(lit_lin > .03, shade_lin / np.maximum(lit_lin, 1e-4), overall)
        ratio = np.clip(ratio, 0, 1)
    else:
        ratio = np.full(3, .45)
    if lights:
        high = to_linear(rgb(colors[max(lights, key=lambda i: labs[i][0])]["color"]))
        add = float(np.clip(luminance(high) / max(luminance(lit_lin), 1e-4) - 1, .15, 1))
    else:
        add = .15
    base_lin = to_linear(rgb(base)) if base else lit_lin
    light = float(oklab(to_srgb(base_lin))[0])
    limit = min(SHADE_MAX, (max(light - SHADE_STEP, 0) / light) ** 3 if light > 0 else SHADE_MAX)
    kept = luminance(base_lin * ratio) / max(luminance(base_lin), 1e-6)
    if kept > limit:
        ratio = ratio * limit / kept
    darkest = int(np.argmin([lab[0] for lab in labs]))
    if labs[darkest][0] < .4:
        line = rgb(colors[darkest]["color"])
    else:
        line = to_srgb(base_lin * ratio * .25)
    return dict(lit=hexcolor(to_srgb(base_lin)), shade=hexcolor(to_srgb(base_lin * ratio)),
                shade_ratio=[round(float(x), 4) for x in ratio], highlight=hexcolor(to_srgb(base_lin * (1 + add))),
                brighten=round(add, 4), rim=hexcolor(to_srgb(base_lin * add)), line=hexcolor(line),
                design_lit=colors[lit]["color"])


def matcap(tones, size=256):
    """Additive sRGB matcap: the base hue brightened in an upper-left lobe, black elsewhere."""
    add = to_linear(rgb(tones["lit"])) * tones["brighten"]
    y, x = np.mgrid[0:size, 0:size] / (size - 1) * 2 - 1
    z2 = 1 - x * x - y * y
    n = np.stack([x, -y, np.sqrt(np.clip(z2, 0, 1))], -1)
    key = np.array([-.45, .55, .7])
    key /= np.linalg.norm(key)
    lobe = np.clip(n @ key, 0, 1) ** 12 * (z2 > 0)
    out = to_srgb(lobe[..., None] * add)
    return Image.fromarray(np.round(out * 255).astype("uint8"), "RGB")


def ramp(colors, tones, width=256, height=8):
    """Left is fully shaded and right fully lit. Design tones of the same hue between the design's
    shade and lit tones become stops, mapped onto the material base by the same linear ratio."""
    base = to_linear(rgb(tones["lit"]))
    design = to_linear(rgb(tones["design_lit"]))
    ratio = np.array(tones["shade_ratio"])
    lo, hi = luminance(design * ratio), luminance(design)
    stops = [(0., base * ratio), (1., base)]
    lit_lab = oklab(rgb(tones["design_lit"]))
    for c in colors:
        lin = to_linear(rgb(c["color"]))
        lab = oklab(rgb(c["color"]))
        if hi - lo > 1e-4 and lo < luminance(lin) < hi and np.linalg.norm(lab[1:] - lit_lab[1:]) < .06:
            stops.append(((luminance(lin) - lo) / (hi - lo), base * np.clip(lin / np.maximum(design, 1e-4), 0, 1)))
    stops.sort(key=lambda s: s[0])
    t = np.linspace(0, 1, width)
    pos = np.array([s[0] for s in stops])
    lin = np.array([s[1] for s in stops])
    row = np.stack([np.interp(t, pos, lin[:, i]) for i in range(3)], -1)
    out = np.repeat(to_srgb(row)[None], height, 0)
    return Image.fromarray(np.round(out * 255).astype("uint8"), "RGB")

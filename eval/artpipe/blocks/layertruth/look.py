"""From light to picture: grade and drawing style, applied to each layer by itself.

Every style is a function of one layer's own pixels and of fields fixed to the canvas (grain, brush directions), so the
same picture comes out whether a layer is seen alone or in the stack.
"""
import numpy as np
from scipy import ndimage


def tone(rgb, exposure=0.0, warm=0.0, contrast=1.08, sat=1.08):
    """Scene light to display values 0..1 with a soft shoulder."""
    x = np.maximum(np.asarray(rgb, np.float32), 0) * 2.0 ** exposure
    x = x * np.array([1 + warm, 1, 1 - warm], np.float32)
    y = x @ np.array([.2126, .7152, .0722], np.float32)
    x = np.maximum(y[..., None] + (x - y[..., None]) * sat, 0)
    x = x * .72
    x = (x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14)
    x = np.clip(x, 0, 1)
    s = np.where(x <= .0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1 / 2.4) - .055)
    return np.clip((s - .5) * contrast + .5, 0, 1)


def straight(rgb, a):
    """Colour without the alpha, carried on into the empty pixels beside the edge."""
    a = np.asarray(a, np.float32)
    c = np.asarray(rgb, np.float32) / np.maximum(a, 1e-4)[..., None]
    good = a > .25
    if good.any() and not good.all():
        near = ndimage.distance_transform_edt(~good, return_distances=False, return_indices=True)
        thin = ~good
        c[thin] = c[near[0][thin], near[1][thin]]
    return c


def noise(shape, scale, seed, origin=(0, 0)):
    """Smooth canvas noise in 0..1; `shape` is the whole canvas."""
    r = np.random.default_rng(seed)
    h, w = shape
    g = r.random((int(h / scale) + 4, int(w / scale) + 4)).astype(np.float32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) / scale + 1
    return ndimage.map_coordinates(g, [y, x], order=3, mode="nearest")


def grain(canvas, seed, amount):
    r = np.random.default_rng(seed)
    n = ndimage.gaussian_filter(r.normal(size=canvas).astype(np.float32), .6)
    return n / n.std() * amount


# -- flat colours with outlines --------------------------------------------------------------------
def outlines(a, z, nor, focal_px, width=1.3, inside=1.0):
    """Ink coverage 0..1 on the layer's own contour, depth steps and creases."""
    solid = a > .5
    d = ndimage.distance_transform_edt(np.pad(solid, 1))[1:-1, 1:-1]
    ink = np.clip(width + .9 - d, 0, 1) * solid if width else np.zeros_like(a)
    if not inside:
        return ink
    zz = np.where(solid & (z < 1e6), z, np.nan)
    fill = ndimage.distance_transform_edt(np.isnan(zz), return_distances=False, return_indices=True)
    zz = zz[fill[0], fill[1]] if np.isfinite(zz).any() else np.zeros_like(a)
    lap = np.abs(ndimage.laplace(1 / np.maximum(zz, .01))) * zz * focal_px
    step = np.clip((lap - 14) / 14, 0, 1)
    e = 0
    for ax in (0, 1):
        g = np.stack([ndimage.sobel(nor[..., i], ax) for i in range(3)], -1) / 4
        e = e + (g ** 2).sum(-1)
    crease = np.clip((np.sqrt(e) - .33) / .3, 0, 1)
    inner = np.maximum(step, crease * .8) * solid
    inner = ndimage.grey_dilation(inner, size=(2, 2)) * solid if width > 1.6 else inner
    return np.maximum(ink, ndimage.gaussian_filter(inner, .45) * 1.15 * inside).clip(0, 1)


def flat(c, alb, a, z, nor, focal, seed, ink=(.13, .1, .12), steps=3, width=1.4, inner=1.0):
    """Few steps of light over the own colour, dark outlines."""
    alb = ndimage.median_filter(alb, size=(5, 5, 1))
    base = tone(alb * 1.25, 0, 0, 1.05, 1.25)
    y = c.mean(-1) / np.maximum(tone(alb * .9, 0, 0, 1.0, 1.0).mean(-1), .06)
    y = ndimage.gaussian_filter(np.clip(y, 0, 1.7), 1.6)
    k = np.clip((y - .45) / .75, 0, 1) * steps
    f = np.floor(k)
    q = (f + np.clip((k - f - .5) / .12 + .5, 0, 1)) / steps
    shade = .5 + .56 * q
    cool = np.stack([shade * (1 - .07 * (1 - q)), shade, shade * (1 + .13 * (1 - q))], -1)
    q8 = np.round(base * 14) / 14
    out = np.clip((.65 * q8 + .35 * base) * cool, 0, 1)
    i = outlines(a, z, nor, focal, width, inner)[..., None]
    return out * (1 - i) + np.array(ink, np.float32) * i


# -- painted -----------------------------------------------------------------------------------------
def kuwahara(c, w, r, field):
    """Directional Kuwahara: eight sectors of an oval turned along the strokes; w = weight of each pixel."""
    best, var = None, None
    sm = lambda x: ndimage.gaussian_filter(x, r * .42)
    W = np.maximum(sm(w), 1e-4)
    m = np.stack([sm(c[..., i] * w) / W for i in range(3)], -1)
    s = sum(sm(c[..., i] ** 2 * w) / W for i in range(3)) - (m ** 2).sum(-1)
    y, x = np.mgrid[0:c.shape[0], 0:c.shape[1]].astype(np.float32)
    num, den = 0, 0
    for k in range(8):
        a = field + k * np.pi / 4
        rr = r * (1.25 if k % 4 == 0 else .75)
        p = [y + np.sin(a) * rr, x + np.cos(a) * rr]
        sv = ndimage.map_coordinates(np.maximum(s, 0), p, order=1, mode="nearest")
        sw = ndimage.map_coordinates(W, p, order=1, mode="nearest")
        q = (1 / (1e-4 + sv)) ** 3 * np.where(sw > .3, 1, 1e-6)
        num = num + np.stack([ndimage.map_coordinates(m[..., i], p, order=1, mode="nearest") for i in range(3)], -1) * q[..., None]
        den = den + q
    return num / den[..., None]


def strokes(canvas, seed, length=26, width=2.2):
    """Bristle relief along a wandering direction; returns (relief about 0, direction)."""
    ang = noise(canvas, 150, seed) * 5.5 + noise(canvas, 45, seed + 1) * 1.6
    r = np.random.default_rng(seed + 2)
    n = ndimage.gaussian_filter(r.normal(size=canvas).astype(np.float32), width * .5)
    y, x = np.mgrid[0:canvas[0], 0:canvas[1]].astype(np.float32)
    acc = 0
    for t in np.linspace(-length / 2, length / 2, 15):
        acc = acc + ndimage.map_coordinates(n, [y + np.sin(ang) * t, x + np.cos(ang) * t], order=1, mode="reflect")
    return acc / acc.std(), ang


def paint(c, a, relief, ang, seed, size=4.0, relief_amount=.035, levels=0):
    w = (a > .25).astype(np.float32)
    out = kuwahara(c, w, size, ang)
    out = kuwahara(out, w, size * .6, ang) * .7 + out * .3
    out = out + relief[..., None] * relief_amount * (.35 + out.mean(-1, keepdims=True))
    y = out.mean(-1, keepdims=True)
    out = y + (out - y) * 1.15
    if levels:
        out = .5 * out + .5 * np.round(out * levels) / levels
    return np.clip(out, 0, 1)


def ragged(a, canvas_noise, amount=1.1):
    """A brushed edge: the coverage moved in and out by a noise fixed to the canvas."""
    solid = a > .5
    d = ndimage.distance_transform_edt(solid) - ndimage.distance_transform_edt(~solid)
    e = np.clip((d + (canvas_noise - .5) * 2 * amount) * .7 + .5, 0, 1)
    return np.where(np.abs(d) < 4, np.minimum(e, ndimage.maximum_filter(a, 3)), a)

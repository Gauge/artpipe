"""Measures for local element fixes. Every function takes the final written images.

- outside: pixels that differ from the before image where the edit mask is black
- seam: extra edge energy on the mask boundary versus a reference (ground truth or before)
- inside_gt: mean absolute RGB error to ground truth inside the mask (planted cases)
- colour checks: lowest row (length), mean colour (palette) and blob count of a colour selection
- view_match: colour-histogram intersection between an element crop here and in another view
"""

import numpy as np
from PIL import Image


def load(path, size=None):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size and im.size != tuple(size):
            im = im.resize(tuple(size), Image.Resampling.LANCZOS)
        return np.asarray(im).astype(np.int16)


def load_mask(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) > 0


def outside(before, after, mask):
    diff = np.abs(after - before).max(axis=2)
    out = diff[~mask]
    return {"outside_changed": int((out > 0).sum()), "outside_max": int(out.max() if out.size else 0)}


def _grad(img):
    g = img.astype(np.float32).mean(axis=2)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1] = g[2:] - g[:-2]
    return np.hypot(gx, gy) / 2


def ring(mask, width=2):
    from scipy import ndimage

    grown = ndimage.binary_dilation(mask, iterations=width)
    shrunk = ndimage.binary_erosion(mask, iterations=width)
    return grown & ~shrunk


def seam(after, reference, mask, width=2):
    """Mean gradient magnitude on the mask boundary band minus the reference's. Near 0 is invisible;
    a pasted flat patch scores tens of levels."""
    band = ring(mask, width)
    if not band.any():
        return 0.0
    return float(_grad(after)[band].mean() - _grad(reference)[band].mean())


def line_jump(img, line):
    """Step across a straight seam divided by the median step of nearby parallel lines (1 = no seam)."""
    a = img.astype(np.float32)
    if line["axis"] == "h":
        a = a[:, line["from"]:line["to"]]
        step = lambda k: np.abs(a[k] - a[k - 1]).max(axis=-1).mean()  # noqa: E731
    else:
        a = a[line["from"]:line["to"]]
        step = lambda k: np.abs(a[:, k] - a[:, k - 1]).max(axis=-1).mean()  # noqa: E731
    at = line["at"]
    near = [step(at + d) for d in (-8, -7, -6, -5, -4, 4, 5, 6, 7, 8)]
    return float(step(at) / max(np.median(near), 1e-3))


def inside_gt(after, truth, mask):
    if not mask.any():
        return 0.0
    return float(np.abs(after - truth)[mask].mean())


def rgb_to_hsv(img):
    a = img.astype(np.float32) / 255
    mx, mn = a.max(axis=2), a.min(axis=2)
    d = mx - mn
    h = np.zeros_like(mx)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    nz = d > 1e-6
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = ((g - b)[rm] / d[rm]) % 6
    h[gm] = (b - r)[gm] / d[gm] + 2
    h[bm] = (r - g)[bm] / d[bm] + 4
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    return h * 60, s, mx


def select(img, hue, sat_min=0.25, val_min=0.2, box=None):
    """Pixels whose hue lies in [lo, hi] degrees (wrapping) with enough saturation and value."""
    h, s, v = rgb_to_hsv(img)
    lo, hi = hue
    hit = ((h >= lo) & (h <= hi)) if lo <= hi else ((h >= lo) | (h <= hi))
    hit &= (s >= sat_min) & (v >= val_min)
    if box:
        keep = np.zeros_like(hit)
        x0, y0, x1, y1 = box
        keep[y0:y1, x0:x1] = True
        hit &= keep
    return hit


def lowest_row(sel, min_pixels=3):
    rows = np.nonzero(sel.sum(axis=1) >= min_pixels)[0]
    return int(rows.max()) if rows.size else -1


def blobs(sel, min_area=20):
    from scipy import ndimage

    labels, n = ndimage.label(sel)
    if not n:
        return 0
    areas = ndimage.sum(sel, labels, range(1, n + 1))
    return int((np.asarray(areas) >= min_area).sum())


def mean_colour(img, sel):
    return [round(float(c), 1) for c in img[sel].mean(axis=0)] if sel.any() else None


def colour_distance(a, b):
    if a is None or b is None:
        return None
    return round(float(np.linalg.norm(np.subtract(a, b))), 1)


def histogram(img, sel, bins=8):
    if not sel.any():
        return None
    q = (img[sel] // (256 // bins)).astype(np.int32)
    idx = q[:, 0] * bins * bins + q[:, 1] * bins + q[:, 2]
    hist = np.bincount(idx, minlength=bins ** 3).astype(np.float64)
    return hist / hist.sum()


def view_match(img_a, sel_a, img_b, sel_b):
    """Histogram intersection, 1 = same colour distribution, 0 = disjoint."""
    ha, hb = histogram(img_a, sel_a), histogram(img_b, sel_b)
    if ha is None or hb is None:
        return 0.0
    return round(float(np.minimum(ha, hb).sum()), 3)

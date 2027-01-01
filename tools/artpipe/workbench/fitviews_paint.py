"""Keep distinct authored pigments independent in the recorded lighting."""
from collections import defaultdict

import cv2
import numpy as np

from capabilities.retexture import mesh

NAMES = ("dark", "neutral", "red", "orange", "yellow", "green", "cyan", "blue", "violet", "magenta")
HUE_BREAKS = np.array([18., 42., 78., 158., 198., 259., 300., 342.], np.float32)
LUMA = np.array([.2126, .7152, .0722], np.float32)


def hsv(rgb):
    return cv2.cvtColor(mesh.to_srgb(rgb).astype(np.float32), cv2.COLOR_RGB2HSV)


def families(rgb):
    hue, saturation, value = np.moveaxis(hsv(rgb), -1, 0)
    indices = (np.searchsorted(HUE_BREAKS, hue) % (len(NAMES)-2) + 2).astype(np.uint8)
    return np.where(value < .16, 0, np.where(saturation < .24, 1, indices)).astype(np.uint8)


def compatible(first, second):
    """Reject a different hue at an edge or where a paint island is displaced."""
    h1, s1, v1 = np.moveaxis(hsv(first), -1, 0)
    h2, s2, v2 = np.moveaxis(hsv(second), -1, 0)
    angle = np.abs((h1-h2+180)%360-180)
    bright = np.minimum(v1,v2) > .14
    chromatic = np.minimum(s1,s2) > .24
    different_strength = np.abs(s1-s2) > .34
    return ~(bright & ((chromatic & (angle > 30.)) | different_strength))


def texel_ids(uv, side, wrap):
    if wrap == "repeat":
        uv = uv % 1.
    elif wrap == "mirror":
        uv = 1 - np.abs(uv%2 - 1)
    return np.clip((uv*side).astype(np.int32), 0, side-1).T


def separated(labels, chart, name):
    count = np.bincount(labels[chart], minlength=len(NAMES))
    # A coherent decal can be a small part of the chart or be outside the
    # qualifying cameras. Isolate it before deciding whether it can be fitted.
    limit = max(12, count.sum()*.0015)
    candidates = np.flatnonzero(count >= limit)
    kernel = np.ones((3,3),np.uint8)
    present = sum(np.count_nonzero(cv2.erode((chart & (labels == k)).astype(np.uint8),kernel)) >= 5
                  for k in candidates if k != 0)
    named = any(word in name.lower().replace("_"," ").split()
                for word in ("label", "decal", "emblem", "print", "sticker"))
    return present >= 2 or named


def neighbouring_hues(source, labels, chart):
    """Keep the edge of a continuous pigment gradient with its dominant swatch."""
    aliases = np.arange(len(NAMES), dtype=np.uint8)
    count = np.bincount(labels[chart],minlength=len(NAMES))
    dominant = int(np.argmax(count))
    if dominant < 2:
        return aliases
    hue = hsv(source)[...,0]

    def centre(k):
        radians = np.deg2rad(hue[chart & (labels == k)])
        return np.rad2deg(np.angle(np.mean(np.exp(1j*radians))))

    anchor = centre(dominant)
    for k in np.flatnonzero(count >= 10):
        if k >= 2 and abs((centre(k)-anchor+180)%360-180) < 30.:
            aliases[k] = dominant
    return aliases


def bound_detail(residual):
    """Limit chromatic high-band corrections across authored paint islands."""
    lum = (residual@LUMA)[...,None]
    return lum + np.clip(residual-lum,-.055,.055)


def supported_tint(observations):
    """Estimate a small reflectance correction with independent evidence."""
    if not observations:
        return None
    directions = np.asarray([view.frame()[0][2] for view, _ in observations])
    angles = np.any(directions @ directions.T < np.cos(np.deg2rad(15)))
    paired = defaultdict(set)
    for view, _ in observations:
        if view.pair is not None:
            paired[view.pair].add(view.low_side)
    if not angles and not any(len(lights) == 2 for lights in paired.values()):
        return None
    residuals = np.array([value for _, value in observations])
    median = np.median(residuals, axis=0)
    luminance = residuals @ LUMA
    chroma = residuals - luminance[:, None]
    if np.max(np.ptp(chroma, axis=0)) > .30 or np.ptp(luminance) > .50:
        return None
    level = float(median @ LUMA)
    return np.clip(level, -.32, .32) + np.clip(median-level, -.075, .075)


def apply(source, tints, aliases=None):
    """Apply distinct swatch gains with a small continuous transition at their edges."""
    labels = families(source)
    if aliases is not None:
        labels = aliases[labels]
    field = np.zeros_like(source)
    for index, tint in tints.items():
        field[labels == index] = tint
    smooth = cv2.GaussianBlur(field,(0,0),.85)
    edge = np.max(np.abs(source-cv2.GaussianBlur(source,(0,0),.85)),axis=2)
    keep = (edge > .025) | (np.abs(field).max(2) < 1e-5)
    return source*np.exp(np.where(keep[...,None],field,smooth))

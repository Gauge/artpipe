"""Project facial features once. Let the profiles contribute hair, ears and cheeks."""

import cv2 as cv
import numpy as np
from .projection import camera, SIZE


def ramp(x):
    v = np.clip(x, 0, 1)
    return v * v * (3 - 2 * v)


def skin(rgb):
    r, g, b = rgb.T
    return (r > g + 12) & (g > b + 4) & (r > b + 28) & (r > 65)


def cheek(image, top, width, angle):
    """Remove isolated profile marks in a warm cheek before blending into the front."""
    yy, xx = np.indices(image.shape[:2])
    forward = ((SIZE - 1) / 2 - xx) * (1 if angle == 90 else -1) / width
    close = cv.morphologyEx(
        image, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17))
    )
    patch = (
        (forward > -0.035)
        & (forward < 0.57)
        & (yy > top + 0.57 * width)
        & (yy < top + 1.28 * width)
    )
    patch &= (close.mean(2) - image.mean(2) > 6) & (
        close[:, :, 0].astype(float) > close[:, :, 2] + 17.0
    )
    return cv.inpaint(
        image,
        cv.dilate(patch.astype("uint8"), np.ones((3, 3), "uint8")),
        4,
        cv.INPAINT_TELEA,
    )


def project_head(points, colours, views, standalone=False, *, owners=None, piece=None):
    """Return a blend weight per texel. Standalone uses the whole bust-free head."""
    w = (views[0][0] > -1e4).sum(1)
    top = np.flatnonzero(w)[0]
    width = w.max() if standalone else np.percentile(w[top + 35 : top + 100], 65)
    if width < 4:
        raise ValueError(
            "Cannot locate the head. Use an upright centred figure or turn head off."
        )
    neck = np.argmax(w > width * 1.39)
    if neck < top + width:
        neck = top + 1.45 * width
    mid = (SIZE - 1) / 2
    weight = np.zeros(len(points), "f")
    region = (
        np.ones(len(points), bool)
        if standalone
        else mid - points[:, 1] < neck + 0.5 * width
    )
    p = points[region]
    if not len(p):
        return weight
    x, yy, d = p.T
    y = mid - yy
    q = (y - top) / width
    jaw = d[(q > 0.52) & (q < 1.02)]
    center = np.median(jaw if len(jaw) else d)
    deg = np.abs(np.rad2deg(np.arctan2(x, (d - center) * 0.86)))
    features = ramp((q - 0.41) / 0.27) * (1 - ramp((q - 1.25) / 0.29))
    front = np.maximum(
        1 - ramp((deg - 34) / 22), (1 - ramp((deg - 40) / 18)) * features
    )
    front *= 1 - ramp((np.abs(x) / width - 0.296) / 0.10) * features
    back = ramp((deg - 126) / 15)
    lateral = 1 - front - back
    ref = np.empty((0, 3))
    total = np.zeros_like(p)
    support = np.zeros(len(p), "f")
    for a, wt in [
        (0, front),
        (90, lateral * (x > 0)),
        (180, back),
        (270, lateral * (x <= 0)),
    ]:
        im = views[a][1]
        px = (p @ camera(a))[:, 0] + mid
        if a in (90, 270):
            if owners is None:
                im = cheek(im, top, width, a)
            px += (
                (1 if a == 90 else -1)
                * np.maximum(0.0, d - center - 0.09 * width)
                * 0.61
                * features
            )
        if owners is not None:
            # A feature can only come from this solid, even near the profile seam.
            ix, iy = [np.clip(np.rint(v).astype(int), 0, SIZE - 1) for v in (px, y)]
            z = (p @ camera(a))[:, 2]
            ok = (owners[a][iy, ix] == piece) & (np.abs(views[a][0][iy, ix] - z) < 2)
            wt = wt * ok
            support += wt
            px = ix.astype("f")
            y_sample = iy.astype("f")
        else:
            y_sample = y
        pix = np.vstack(
            [
                cv.remap(
                    im,
                    px[b, None],
                    y_sample[b, None],
                    cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE,
                )[:, 0]
                for b in np.array_split(np.arange(len(y)), len(y) // 20000 + 1)
            ]
        ).astype("f")
        if a == 0:
            ref = pix[(front > 0.6) & skin(pix)]
        elif a in (90, 270):
            side = pix[(wt > 0.55) & skin(pix)]
            if len(side) > 60 and len(ref) > 60:
                change = np.clip(np.median(ref, 0) - np.median(side, 0), -24, 24)
                pix += change * ramp((pix[:, 0] - pix[:, 2] - 16) / 24)[:, None]
        total += pix * wt[:, None]
    limit = np.minimum(
        neck - 0.08 * width + 0.46 * width * ramp((d / width + 0.02) / 0.45),
        top + width * 1.49,
    )
    alpha = 1 - ramp((y - limit + 9) / 15)
    alpha *= 1 - ramp((np.abs(x) / width - 0.43) / 0.09) * ramp((q - 1.05) / 0.18)
    weight[region] = 1 if standalone else alpha
    if owners is not None:
        weight[region] *= support > 0.45
        total /= np.maximum(support, 0.01)[:, None]
    colours[region] += weight[region, None] * (total - colours[region])
    return weight

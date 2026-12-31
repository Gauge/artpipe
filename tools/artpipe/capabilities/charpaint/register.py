"""Pull the aligned drawing towards the model's internal material edges."""

import cv2 as cv
import numpy as np


def guide(image, mask):
    # The texture is often darker than the drawing, even for a matching panel.
    lab = cv.cvtColor(cv.GaussianBlur(image, (0, 0), 1.8), cv.COLOR_RGB2LAB).astype("f")
    lo, hi = np.percentile(lab[mask], [3, 97], axis=0).astype("f")
    lab = np.clip((lab - lo) / np.maximum(hi - lo, [40, 32, 32]), 0, 1).astype("f")
    lab[~mask] = 0.5
    # Bring out local contrast on the dark side of coats and belts.
    lum = lab[:, :, 0]
    local = lum - cv.GaussianBlur(lum, (0, 0), 12)
    light = np.uint8(np.clip(40 + 170 * lum + 145 * local, 0, 255))
    return light, cv.GaussianBlur(lab, (0, 0), 3)


def register(drawing, base, mask, support, *, edges=None):
    """Use the mesh for displacement only. Keep the drawing for all pixel values."""
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    if min(w, h) < 32:
        return drawing
    pad = 32
    crop = np.s_[max(y - pad, 0) : y + h + pad, max(x - pad, 0) : x + w + pad]
    m = mask[crop]
    if edges is None:
        a, model = guide(base[crop], m)
        b, ref = guide(drawing[crop], m)
    else:
        # Compare like with like where the mesh has no colour to match.
        model, ref = [cv.cvtColor(image[crop], cv.COLOR_GRAY2RGB) for image in edges]
        a, b = [np.uint8(np.clip(image[crop] * 420, 0, 255)) for image in edges]
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def flow(first, second):
        return cv.GaussianBlur(dis.calc(first, second, None), (0, 0), 4)

    forward = flow(a, b)
    reverse = flow(b, a)
    grid = np.indices(m.shape, dtype="f")[::-1].transpose(1, 2, 0).copy()
    uv = grid + forward

    def sample(img, at):
        return cv.remap(img, at, None, cv.INTER_LINEAR)

    def length(x):
        return np.linalg.norm(x, axis=2)

    error = length(forward + sample(reverse, uv))

    def ramp(a):
        return np.clip(a, 0, 1)

    # Only accept paths whose reverse brings us back within 0.5% of height.
    ok = (
        (length(forward) < 0.035 * h)
        & (length(sample(reverse, uv)) < 0.035 * h)
        & (error < 0.005 * h)
    )
    gain = length(model - ref) - length(model - sample(ref, uv))
    if edges is not None:
        ok &= cv.dilate(model[:, :, 0], np.ones((21, 21), np.uint8)) > 0.05
    weight = ok * ramp((cv.GaussianBlur(gain, (0, 0), 6) + 0.015) / 0.055)
    # Smooth corresponding vectors together, retaining zero displacement
    # at ambiguous locations and across a failed return check.
    sigma = 0.011 * h
    move = cv.GaussianBlur(weight[:, :, None] * forward, (0, 0), sigma)
    move /= np.maximum(0.58, cv.GaussianBlur(weight, (0, 0), sigma))[:, :, None]
    distance = cv.distanceTransform((m & ok).astype("uint8"), cv.DIST_L2, 3)
    move *= (ramp(distance / (0.016 * h)) * support[crop])[:, :, None]
    uv = grid + move
    error = length(move + sample(reverse, uv))
    move *= ramp((0.007 * h - error) / (0.004 * h))[:, :, None]
    uv = grid + move
    move[
        (length(move + sample(reverse, uv)) > 0.007 * h)
        | (sample(m.astype("f"), uv) < 0.99)
    ] = 0
    out = drawing.copy()
    out[crop] = cv.remap(drawing[crop], grid + move, None, cv.INTER_LINEAR)
    return out

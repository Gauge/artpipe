"""Tripod bracket registration, linear radiance merge and oriented spherical stitching."""
import cv2
import numpy as np
from PIL import Image

from .projection import directions


def decode(path):
    frame = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if frame is None or frame.dtype not in (np.uint8, np.uint16) or frame.ndim != 3:
        raise ValueError("Use RGB 8 or 16-bit sRGB brackets")
    white = np.iinfo(frame.dtype).max
    if frame.shape[2] == 4 and np.any(frame[:, :, 3] != white):
        raise ValueError("Use opaque brackets")
    encoded = frame[:, :, 2::-1].astype(np.float32) / white
    return np.where(encoded <= .04045, encoded / 12.92, ((encoded + .055) / 1.055)**2.4)


def translation(reference, moving, ratio):
    # Bring both into the brighter exposure, including its clipping. Compare
    # high-pass detail so the sky gradient cannot dominate the translation.
    def detail(frame, gain):
        gray = cv2.cvtColor(np.sqrt(np.minimum(frame * gain, 1)), cv2.COLOR_RGB2GRAY)
        return gray - cv2.GaussianBlur(gray, (0, 0), 1.5)

    a = detail(reference, max(1., ratio))
    b = detail(moving, max(1., 1/ratio))
    radius = min(48, min(a.shape) // 6)
    template = a[radius:-radius, radius:-radius]
    if not radius or template.std() < 1e-5 or b.std() < 1e-5:
        return 0, 0, None
    scores = cv2.matchTemplate(b, template, cv2.TM_CCOEFF_NORMED)
    score = scores.max()
    # Prefer the smallest shift in repeated patterns.
    y, x = np.where(scores >= score - 1e-5)
    i = np.argmin((x-radius)**2 + (y-radius)**2)
    return int(radius-x[i]), int(radius-y[i]), float(score)


def merge(frames, ev, wrap):
    if any(f.shape != frames[0].shape for f in frames):
        raise ValueError("Use equal-size images within each bracket")
    ref = int(np.argsort(ev)[(len(ev)-1)//2])
    h, w = frames[ref].shape[:2]
    if wrap and w != h*2:
        raise ValueError("Expected 2:1 panorama brackets or supplied directions")
    if min(w, h) < 8:
        raise ValueError("Brackets must be at least 8x8")
    rows = []
    weighted = np.zeros_like(frames[ref])
    weights = np.zeros_like(weighted)
    # Each exposure provides an interval. Saturated/black samples only give
    # lower/upper bounds. An empty intersection signals possible motion.
    low = np.zeros_like(weighted)
    high = np.full_like(weighted, np.inf)
    clipped = np.ones_like(weighted, bool)
    black = np.ones_like(weighted, bool)
    for i, (image, stop) in enumerate(zip(frames, ev)):
        dx, dy, score = (0, 0, 1.) if i == ref else translation(
            frames[ref], image, 2.**(stop-ev[ref]))
        rows.append(dict(ev=stop, shift_px=[dx, dy], score=score,
                         saturated_pixels=int((image >= 1).any(2).sum()),
                         black_pixels=int((image == 0).any(2).sum())))
        image = np.roll(image, (dy, dx), axis=(0, 1))
        y, x = np.ogrid[:h, :w]
        valid = ((y-dy >= 0) & (y-dy < h) & (wrap | ((x-dx >= 0) & (x-dx < w))))[:, :, None]
        gain = 2.**stop
        # Permit half a stop of disagreement plus a small absolute noise floor.
        np.maximum(low, (image - .004)/gain, out=low, where=valid)
        np.minimum(high, (image + .004)*np.sqrt(2.)/gain, out=high, where=valid & (image < 1))
        clipped &= (image >= 1) | ~valid
        black &= (image <= 0) | ~valid
        weight = np.minimum(image, 1-image) * valid
        weighted += weight * image / gain
        weights += weight

    ghost = (low > high).any(2)
    # Keep the reference at disagreements to avoid multiple silhouettes.
    merged = frames[ref] / (2.**ev[ref])
    np.divide(weighted, weights, out=merged, where=(weights > 0) & ~ghost[:, :, None])
    # Preserve the tightest measured lower bound where all shots saturated.
    merged[clipped] = low[clipped] / .996
    return merged, np.stack((clipped.any(2), ghost, black.any(2)), axis=2), dict(
        width=w, height=h, reference=ref, frames=rows)


def project(rays, direction, shape):
    """Map world rays to continuous pixel centres and feather each image edge."""
    yaw, pitch, roll, fov = np.radians(direction)
    h, w = shape
    right = np.array([np.cos(yaw), 0, np.sin(yaw)])
    forward = np.array([np.sin(yaw)*np.cos(pitch), np.sin(pitch), -np.cos(yaw)*np.cos(pitch)])
    down = np.cross(forward, right)
    basis = np.stack([np.cos(roll)*right + np.sin(roll)*down,
                      np.cos(roll)*down - np.sin(roll)*right, forward])
    a, b, z = (rays @ basis.T).T
    scale = w / (2*np.tan(fov/2)) / np.maximum(z, 1e-6)
    u, v = a*scale, b*scale
    weight = np.clip(np.minimum(1-abs(u)*2/w, 1-abs(v)*2/h)*5, 0, 1)
    weight[z <= 0] = 0
    return np.float32(u+(w-1)/2), np.float32(v+(h-1)/2), weight.astype(np.float32)


def stitch(step, dest, resolve):
    width = step["width"]
    size = (width, width//2)
    ev = step["exposures"]
    stacks = []
    total = np.zeros(size[::-1], np.float32)
    rgb = np.zeros(total.shape + (3,), np.float32)
    flags = np.zeros_like(rgb, bool)
    if "directions" in step:
        rays = directions(width)[0]
    for i, direction in enumerate(step.get("directions", [None])):
        paths = step["brackets"][i*len(ev):(i+1)*len(ev)]
        image, mask, row = merge([decode(resolve(p)) for p in paths], ev, direction is None)
        stacks.append(dict(direction=direction, **row))
        if direction is None:
            rgb = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            flags = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
            break
        u, v, weight = project(rays, direction, image.shape[:2])
        u, v, weight = (a.reshape(total.shape) for a in (u, v, weight))
        part = cv2.remap(image, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        which = cv2.remap(mask.astype(np.uint8), u, v, cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_REPLICATE).astype(bool)
        # Prefer a fully exposed overlap to a clipped direction. Otherwise
        # even a tiny feather weight can leave a dark line through a light.
        lost = which[:, :, 0] | which[:, :, 2]
        previous_lost = flags[:, :, 0] | flags[:, :, 2]
        replace = (weight > 0) & ~lost & previous_lost
        total[replace] = 0
        rgb[replace] = 0
        flags[replace] = False
        weight[lost & ~previous_lost & (total > 0)] = 0
        covered = weight > 0
        shared = covered & (total > 0) & ~lost
        # Also mark disagreement between adjacent camera directions.
        other = rgb[shared] / total[shared, None]
        flags[shared, 1] |= (np.maximum(part[shared], other) >
                             np.minimum(part[shared], other)*np.sqrt(2.) + .01).any(1)
        flags[covered] |= which[covered]
        total += weight
        rgb += part * weight[:, :, None]
    if "directions" in step:
        holes = int((total == 0).sum())
        if holes:
            raise ValueError(f"{holes} panorama pixels uncovered, check directions, overlap and poles")
        rgb /= total[:, :, None]
    bright, ghost, dark = flags.transpose(2, 0, 1)
    Image.fromarray(ghost.astype(np.uint8)*255).save(dest / "ghost.png")
    clipped = np.stack((bright, np.zeros_like(ghost), dark), axis=2)
    Image.fromarray(clipped.astype(np.uint8)*255).save(dest / "clipped.png")
    return rgb, dict(stacks=stacks, ghost_pixels=int(ghost.sum()),
                     highlight_pixels=int(bright.sum()), shadow_pixels=int(dark.sum()))

"""Periodic normalized convolution and staggered flow-map sampling."""
import json
import math

import numpy as np
from PIL import Image
from scipy import ndimage

import sprites


def field(step, mask, paint):
    h, w = mask.shape
    marks = np.zeros((h, w, 3), float)
    if paint is not None:
        rgba = np.asarray(paint, float)
        marks[..., 2] = rgba[..., 3] / 255
        marks[..., :2] = np.maximum(-127, rgba[..., :2] - 128) * step["range_px"] / 127 * marks[..., 2:]
    for x, y, dx, dy in step["arrows"]:
        if x >= w or y >= h:
            raise ValueError("Arrow anchor outside texture")
        marks[y, x] += [dx, dy, 1]
    marks[mask] = 0
    if not marks[..., 2].any():
        raise ValueError("No brush marks outside obstacles")
    sigma = step.get("sigma", max(h, w) / 6)
    sums = ndimage.gaussian_filter(marks, (sigma, sigma, 0), mode="wrap")
    weight = sums[..., 2:]
    v = np.divide(sums[..., :2], weight, out=np.zeros_like(marks[..., :2]), where=weight > 0)
    if mask.any():
        # Deflect along the soft boundary. Limit travel in either phase to
        # the distance to solid texels minus the bilinear filter footprint.
        smooth = ndimage.gaussian_filter(mask.astype(float), 2, mode="wrap")
        normal = np.stack([ndimage.sobel(smooth, axis=i, mode="wrap") for i in (1, 0)], axis=-1)
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
        v -= normal * (normal * v).sum(axis=-1, keepdims=True)
        distance = ndimage.distance_transform_edt(np.tile(~mask, (3, 3)))[h:2*h, w:2*w]
        v *= np.minimum(1, np.maximum(distance - math.sqrt(2), 0)
                        / np.maximum(np.linalg.norm(v, axis=-1), 1e-12))[..., None]
    return v


def border(values):
    return [float(np.abs(np.take(values, 0, axis=i).astype(float)
                         - np.take(values, -1, axis=i)).mean()) for i in (1, 0)]


def run(step, dest, resolve, render):
    src = sprites._read(resolve(step["input"]))
    w, h = src.size

    def aligned(name):
        image = sprites._read(resolve(step[name]))
        if image.size != src.size:
            raise ValueError(f"{name} must match the texture size")
        return image

    mask = (np.asarray(aligned("obstacles").convert("L")) >= 128
            if "obstacles" in step else np.zeros((h, w), bool))
    v = field(step, mask, aligned("paint") if "paint" in step else None)
    scale = max(step["range_px"], float(np.abs(v).max()))
    rg = np.rint(v * 127 / scale + 128).astype("uint8")
    Image.fromarray(np.dstack((rg, np.zeros_like(rg[..., 0])))).save(dest / "velocity.png")
    shear = sum(((v - np.roll(v, offset, axis)) ** 2).sum(-1)
                for axis in (0, 1) for offset in (-1, 1)) ** .5
    shear[mask] = 0
    foam = np.rint(shear * (255 / max(1e-10, shear.max()))).astype("uint8")
    Image.fromarray(foam).save(dest / "foam.png")

    grid = np.indices(mask.shape, dtype=float)
    rgba = np.asarray(src, np.float32)
    rgba[..., :3] *= rgba[..., 3:] / 255
    borders = dict(velocity=border(rg), foam=border(foam), frames=[0., 0.])
    leaks = 0

    def sample(phase):
        nonlocal leaks
        coords = grid - (2 * phase - 1) * v[..., ::-1].transpose(2, 0, 1)

        def warp(channel):
            return ndimage.map_coordinates(channel, coords, order=1, mode="grid-wrap")

        if mask.any():
            leaks += int(np.count_nonzero(warp(mask.astype(float))[~mask] > 0))
        return np.stack([warp(channel) for channel in rgba.transpose(2, 0, 1)], axis=-1)

    def draw(i, count):
        # Exchanging the phases after half a wave closes one full loop.
        t = .5 * i / count
        a = math.sin(math.pi * t) ** 2
        out = a * sample(t % 1) + (1 - a) * sample((t + .5) % 1)
        out[..., :3] *= 255 / np.maximum(out[..., 3:], 1e-8)
        pixels = np.rint(out.clip(0, 255)).astype("uint8")
        pixels[mask] = np.asarray(src)[mask]
        borders["frames"] = list(map(max, borders["frames"], border(pixels)))
        return Image.fromarray(pixels)

    path = sprites._animated(step, dest, draw)
    periodic = draw(step["count"], step["count"]).tobytes() == sprites._read(dest / "frames/0000.png").tobytes()
    report = dict(range_px=scale, axes="right,down", units="px/loop", border_mae_xy=borders,
                  leaked_samples=leaks, periodic=periodic)
    sprites._json(dest / "flow.json", report)
    return path


def measure(step, path):
    info = json.loads((path.parent / "flow.json").read_text())
    return dict(no_leaks=info["leaked_samples"] == 0, periodic=info["periodic"],
                border=max(map(max, info["border_mae_xy"].values())))

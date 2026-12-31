"""Bake a straight-alpha atlas in Blender using an orthographic absorbing slab."""
import json
from pathlib import Path
import sys

import numpy as np


def light(alpha, thickness):
    """Camera-weighted single scattering, homogeneous along the view axis."""
    tau = -np.log(np.maximum(1 - alpha, 1 / 65536))

    def side(axis, reverse):
        density = np.flip(tau, axis) if reverse else tau
        optical_path = (density.cumsum(axis) - density / 2) / thickness
        return np.exp(-np.flip(optical_path, axis) if reverse else -optical_path)

    # Average light transmission over the visible scattering depth. At the
    # back, incident and outgoing rays always travel one full slab in total.
    trans = np.exp(-tau)
    front = (1 + trans) / 2
    back = np.divide(tau * trans, 1 - trans, out=np.ones_like(tau), where=tau > 0)
    # Median scattering location along the viewing ray, 1 at the front.
    depth = 1 - np.divide(-np.log(front), tau, out=np.full_like(tau, .5), where=tau > 0)
    return np.stack([side(1, True), side(0, False), front,
                     side(1, False), side(0, True), back, depth], -1)


def bake(dest):
    import bpy

    settings = json.loads((dest / "bake.json").read_text())
    image = bpy.data.images.load(str(dest / "atlas.png"))
    image.colorspace_settings.name = "Non-Color"
    width, height = image.size
    pixels = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(pixels)
    alpha = pixels.reshape(height, width, 4)[::-1, :, 3]
    with (dest / "light.bin").open("wb") as stream:
        for x, y, w, h in settings["rects"]:
            values = light(alpha[y:y+h, x:x+w], settings["thickness_px"])
            np.rint(255 * values).astype(np.uint8).tofile(stream)


if __name__ == "__main__":
    bake(Path(sys.argv[-1]))

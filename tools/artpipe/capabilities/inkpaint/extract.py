"""Separate visible pigment by contrast to paper and bridge short aligned breaks."""
import numpy as np
from scipy import ndimage


def separate(rgba, paper, config):
    contrast = np.abs(rgba[..., :3].astype(np.int16)-paper).max(axis=2)
    if np.any(rgba[..., 3] != 255):
        # Alpha already separates pigment on a transparent drawing.
        contrast = rgba[..., 3]
    mask = contrast >= config["ink_min"]
    tone = rgba.copy()
    tone[mask | (contrast <= config.get("paper_tolerance", 0))] = 0
    lines = rgba.copy()
    lines[~mask] = 0
    repaired = np.zeros_like(mask)
    gap = config.get("gap_px", 0)
    if gap and mask.any():
        # A closing can also join nearby parallel lines. Require continuation
        # for two samples on both ends, and never erode existing ink.
        for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
            length = int(gap / np.hypot(dy, dx))
            if not length:
                continue
            padded = np.pad(mask, 1)
            support = mask & (np.roll(padded, (dy, dx), axis=(0, 1))[1:-1, 1:-1] |
                              np.roll(padded, (-dy, -dx), axis=(0, 1))[1:-1, 1:-1])
            a = np.arange(length+1)
            footprint = np.zeros((dy*length+1, abs(dx)*length+1), bool)
            footprint[a*dy, a*dx if dx >= 0 else length-a] = True
            closed = ndimage.binary_closing(np.pad(support, length), structure=footprint)
            repaired |= closed[length:-length, length:-length] & ~mask
        if repaired.any():
            nearest = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
            lines[repaired] = lines[tuple(nearest[:, repaired])]
            tone[repaired] = 0
    return lines, tone, repaired

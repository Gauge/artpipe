"""Find transverse plate shadows on isolated drawings and split layered caps."""

import cv2
import numpy as np
from scipy import ndimage as nd


def transverse(im):
    # Rectify to a common relative scale. The shadow must separate bright
    # material above and below and persist right across the visible face.
    if im.getbbox() is None:
        raise ValueError("Empty isolated drawing. Restore the outline and rerun.")
    a = cv2.resize(
        np.asarray(im.crop(im.getbbox())), (160, 160), interpolation=cv2.INTER_AREA
    )
    grey = a[:, :, :3].mean(2)
    mask = a[:, :, 3] > 127
    if not mask.any():
        raise ValueError("No opaque pixels. Check the drawing alpha channel.")
    smooth = nd.gaussian_filter(grey, 1)
    dark = nd.minimum_filter1d(smooth, 5, axis=0)
    upper = np.roll(smooth, 9, axis=0)
    lower = np.roll(smooth, -11, axis=0)
    contrast = np.minimum(upper, lower) - dark
    strength = np.clip(contrast / max(24, np.ptp(grey[mask]) * 0.43), 0, 1)
    x = np.arange(12, 148)
    slopes, mid = np.meshgrid(np.arange(-0.6, 0.61, 0.025), np.arange(42, 119, 2))
    y = np.rint(mid[..., None] + slopes[..., None] * (x - 80)).astype(int)
    y = np.clip(y, 12, 146)
    valid = mask[y - 9, x] & mask[y + 11, x]
    score = (strength[y, x] * valid).sum(-1) / np.maximum(len(x) * 0.72, valid.sum(-1))
    i = np.unravel_index(score.argmax(), score.shape)
    return dict(
        score=float(score[i]), fraction=float(mid[i] / 160), slope=float(slopes[i])
    )


def inspect(cards):
    views = [transverse(im) for im in cards]
    matches = []
    for i in range(2):
        a, b = views[i], views[i + 2]
        if (
            min(a["score"], b["score"]) > 0.69
            and abs(a["fraction"] - b["fraction"]) < 0.12
            and abs(a["slope"] + b["slope"]) < 0.24
        ):
            matches.append(i)
    return dict(views=views, pairs=matches, plates=2 if matches else 1)

"""Measure a neck opening in the two placed garment drawings."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def cutout(path):
    with Image.open(path) as src:
        im = src.convert("RGBA")
        mask = im.getchannel("A").point(lambda a: 255 if a > 127 else 0)
        if not mask.getbbox() or mask.getextrema()[0] != 0:
            raise ValueError(f"Expected a transparent cut-out at {path}")
        im = im.crop(mask.getbbox())
    if min(im.size) < 32:
        raise ValueError(f"Too few pixels to read a neckline in {path}")
    return np.asarray(im)


def measure(folder):
    front, side = [
        cutout(Path(folder) / f"object_{angle}.png") for angle in ("000", "090")
    ]
    # The 090 camera sees the front on the left. Measure to the crest
    # of the rear collar, before the line drops into the shoulders.
    h, w = side.shape[:2]
    _, x = np.where(side[: max(2, round(h * 0.02)), :, 3] > 127)
    # Stop inside the crest to keep the back lip of the collar intact.
    depth = (x.min() + 0.35 * np.ptp(x) + 0.5) / w
    h, w = front.shape[:2]
    visible = front[..., 3] > 127
    luma = front[..., :3].mean(2) * visible
    light = gaussian_filter(luma, max(0.8, h / 360))
    # Paired outward transitions follow the inner edge, even if only one
    # edge is in shadow. A transparent opening is stronger evidence.
    top = np.where(visible[: max(2, round(0.012 * h))])[1]
    center = (top.min() + top.max() + 1) // 2
    width = max(4, (top.max() - top.min()) // 2)
    r = np.arange(min(center, w - center - 1, round(width * 1.7)))
    if len(r) < 4:
        raise ValueError("The collar reaches the edge of the drawing.")
    n = int(0.5 * h)
    levels = light[:n, center - r] + light[:n, center + r]
    grad = np.gradient(levels, axis=1)
    # Do not follow the outer silhouette.
    inside = visible[:n, center - r] | visible[:n, center + r]
    grad *= inside
    # With an alpha hole, the first cloth pixel on each side gives a
    # direct measurement. Ignore the empty air above a raised collar.
    gap = np.zeros(n)
    for i in np.flatnonzero(~visible[:n, center]):
        left = np.flatnonzero(visible[i, :center])
        right = np.flatnonzero(visible[i, center:])
        if left.size and right.size:
            gap[i] = (center - left[-1] + right[0]) / 2
    path = []
    pos = width
    step = max(2, round(h * 0.015))
    if np.count_nonzero(gap) < 2 * step:
        gap.fill(0)  # A dipped back collar can expose air for just a few rows.
    for i in range(0, n, step):
        score = grad[i : i + step].mean(0)
        score = score / max(1, np.max(score))
        score -= 0.05 * ((r - pos) / step) ** 2
        if i > 0.05 * h:
            score[r > pos + 1] = -100
        pos = np.argmax(score)
        if np.median(gap[i : i + step]) > 0:
            pos = round(float(np.median(gap[i : i + step])))
        path.append((i, pos))
    heights, widths = np.array(path).T
    # Track the first meeting of the two edges, not the button below it.
    # A jacket may remain open. Stop where its lapels become parallel.
    start = max(1, int(0.05 * h / step))
    hits = np.flatnonzero(widths[start:] <= max(2, width * 0.07))
    stop = start + (hits[0] if hits.size else np.argmin(widths[start:]))
    if (
        widths.max() > min(center, w - center)
        or stop < 3
        or widths[stop] > 0.72 * width
        or not 0.2 < depth < 0.95
    ):
        raise ValueError("No distinct narrowing neckline or collar in profile.")
    widths[0] = np.median(widths[:3])
    if hits.size:
        widths[stop] = 0
    rows = []
    for y in np.linspace(0, heights[stop] + step / 2, 6):
        # Keep one source pixel of the transition on the cloth side.
        half = max(0, np.interp(y, heights + step / 2, widths) - 1)
        rows.append(
            [
                round(float(t), 3)
                for t in (y / h, (center - half) / w, (center + half) / w)
            ]
        )
    return {"rows": rows, "depth": round(float(depth), 3)}


def measured_row(folder, layer):
    if (
        not isinstance(layer.get("id"), str)
        or Path(layer["id"]).name != layer["id"]
        or layer["id"] in ("", ".", "..")
    ):
        raise ValueError("Expected a layer id.")
    return {**layer, "neckline": measure(Path(folder) / layer["id"])}

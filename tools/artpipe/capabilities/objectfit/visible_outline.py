"""Foreground contour samples owned by one layer on the dressed sheet."""

import cv2
import numpy as np

from mask_distance import precise_distance

def assign_unlabelled(foreground, owned, other):
    """Assign only narrow unlabelled strips. Ties stay unassigned."""
    fg = np.asarray(foreground, bool)
    layer = np.asarray(owned, bool) & fg
    occupied = np.asarray(other, bool) & fg
    if fg.ndim != 2 or occupied.shape != fg.shape or layer.shape != fg.shape:
        raise ValueError("Use same-size 2D foreground and layer masks.")
    if not layer.any():
        return layer
    height = np.ptp(np.where(fg)[0]) + 1

    own = precise_distance(layer)
    return layer | (
        fg & ~occupied & (own <= 0.004 * height) & (own < precise_distance(occupied))
    )


def visible_outline(foreground, owned, *, other=None):
    """Return foreground-facing owned pixels, with optional competing labels.

    Without the other labels there is no evidence that a strip is unlabelled.
    Preserve the conservative two-mask call for such inputs.
    """
    fg = np.asarray(foreground, dtype=bool)
    layer = np.asarray(owned, dtype=bool)
    if fg.ndim != 2 or fg.shape != layer.shape:
        raise ValueError("Use same-size 2D foreground and layer masks.")
    if other is not None:
        layer = assign_unlabelled(fg, layer, other)
    inner = cv2.erode(fg.astype("uint8"), np.ones((3, 3), np.uint8))
    return layer & fg & (inner == 0)

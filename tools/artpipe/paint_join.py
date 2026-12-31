"""Blend overlapping views at two scales, preserving sharp marks across broad changes of tone."""

import numpy as np

# Gaussian widths span roughly three standard deviations of surface.
FINE = 7.       # source pixels
WIDE = .15      # fraction of a piece's width


def combine(pick, views, near, far, soften, shares=None):
    """Blend log colours. Each view gives its ID, log RGB and confidence on a common surface.

    The surface may be an image grid or samples on a mesh. The caller supplies the
    corresponding blur. Optional projection shares preserve gradual transitions
    where several cameras have similar confidence. Bare pixels stay out of both bands.
    """
    sharp = np.zeros((*pick.shape, 3), np.float32)
    broad = np.zeros_like(sharp)
    a, b = np.full(pick.shape, 1e-6, np.float32), np.full(pick.shape, 1e-6, np.float32)
    first = np.zeros(pick.shape, np.float32)
    source = np.full(pick.shape, 255, np.uint8)
    for i, (key, logs, seen) in enumerate(views):
        mine = (pick == i if shares is None else shares[i]) * seen
        if not mine.any():
            continue
        fine = soften(mine, near) * seen
        wide = soften(mine, far) * seen
        low = np.stack([soften(logs[..., c] * seen, far) for c in range(3)], -1)
        low /= np.maximum(soften(seen, far), 1e-4)[..., None]
        sharp += fine[..., None] * (logs - low)
        broad += wide[..., None] * low
        a += fine
        b += wide
        source[fine > np.maximum(first, 1e-4)] = key
        first = np.maximum(first, fine)
    return np.exp(sharp / a[..., None] + broad / b[..., None]), source

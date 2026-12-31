"""Preserve drawn seams while removing the broad illumination of a reference."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def bleed(rgb, mask, width=4):
    """Extend only interior paint, including the seam, through the filter margin."""
    if not mask.any():
        raise ValueError(
            "No paint in the mask. Supply a drawing with an opaque interior."
        )
    dist, idx = distance_transform_edt(~mask, return_indices=True)
    out = rgb.copy()
    rim = (dist > 0) & (dist <= width)
    out[rim] = rgb[tuple(idx[:, rim])]
    return out


def detail(rgb, mask, scale):
    """Separate the local crease and a bounded relief from the lighting field."""
    if not np.isfinite(scale) or scale <= 0 or not mask.any():
        raise ValueError(
            "Supply a positive metres-per-pixel scale and visible material."
        )
    color = rgb.astype(np.float32)
    nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    full = color[tuple(nearest)]
    light = full @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    # The relief represents broad folds only. Fine marks stay in the paint.
    large = gaussian_filter(light, 0.032 / scale)
    folds = gaussian_filter(light, 0.006 / scale) - large
    relief = 0.006 * np.tanh(folds / 15.0)
    local = light - large
    return np.median(color[mask], axis=0) + local[..., None], relief


def bury_ends(points, half_width, depth, blend):
    """Turn a returning arc under its support, with a smooth transition at the sides."""
    if blend <= 0 or half_width <= blend:
        raise ValueError("Measure a positive return shorter than the half span.")
    out = points.copy()
    x = np.abs(points[:, 0])
    u = np.maximum(0, (x - half_width + blend) / blend)
    out[:, 0] = np.sign(points[:, 0]) * (
        np.minimum(x, half_width - blend) + blend * np.tanh(u)
    )
    out[:, 2] -= depth * np.minimum(1, u) ** 2
    return out

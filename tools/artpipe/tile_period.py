"""Find axis-aligned rectangular repeats in a cropped RGB texture."""

from __future__ import annotations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks


def _lines(rgb, axis):
    """Sample across the pattern while retaining each pixel along the search axis."""
    rows = np.moveaxis(rgb, axis, 0)
    across = np.linspace(0, rows.shape[1] - 1, min(96, rows.shape[1]), dtype=int)
    return rows[:, across].astype(np.float32)


def _similarity(left, right):
    """Compare translates on their common support. Remove low-frequency shading and slow colour variation."""
    count = len(left)
    features = left - gaussian_filter1d(left, 6, axis=0)
    other = features if right is left else right - gaussian_filter1d(right, 6, axis=0)
    size = next_fast_len(2 * count - 1)
    forward = rfft(features, size, axis=0)
    shifted = forward if other is features else rfft(other, size, axis=0)
    dot = irfft((forward.conj() * shifted).sum(axis=(1, 2)), size)[:count]
    head = np.r_[0., np.cumsum(np.square(features).sum(axis=(1, 2)), dtype=np.float64)]
    tail = head if other is features else np.r_[0., np.cumsum(np.square(other).sum(axis=(1, 2)), dtype=np.float64)]
    lag = np.arange(count)
    overlap = head[count - lag] + tail[-1] - tail[lag]
    # Flat overlaps alone do not establish a repeat.
    contrast = overlap >= 2 * (count - lag) * features.shape[1] * features.shape[2]
    return np.divide(2 * dot, overlap, out=np.zeros(count), where=contrast)


def _period(scores):
    # A peak needs at least one sixth of the image still in view at both positions.
    limit = len(scores) - max(12, len(scores) // 6)
    peaks = find_peaks(scores, height=0.88, prominence=0.12)[0]
    peaks = peaks[(peaks >= 2) & (peaks <= limit)]
    if not len(peaks):
        return None
    # Prefer the fundamental when a multiple scores almost as well.
    best = scores[peaks].max()
    peak = int(peaks[scores[peaks] >= best - 0.06][0])
    before, middle, after = scores[peak - 1:peak + 2]
    return peak + float(0.5 * (before - after) / (before - 2 * middle + after))


def _staggered(rgb, axis, cross_period):
    """A half-cell sideways translation indicates alternating rows, as in bricks or hexagons."""
    rows = np.moveaxis(rgb, axis, 0)
    offset = round(cross_period / 2)
    if not 0 < offset < rows.shape[1] // 2:
        return None
    left = _lines(rows[:, :-offset], 0)
    right = _lines(rows[:, offset:], 0)
    spacing = _period(np.minimum(_similarity(left, right), _similarity(right, left)))
    return 2 * spacing if spacing else None


def _join_limit(rows):
    return max(3., 1.35 * float(np.abs(np.diff(rows, axis=0)).mean()))


def _cut(rgb, axis, period):
    rows = _lines(rgb, axis)
    count = len(rows)
    repeats = int((count + 0.5) / period)
    allowed = _join_limit(rows)
    for length in dict.fromkeys([round(repeats * period), round(period)]):
        if length >= count:
            if np.abs(rows[0] - rows[-1]).mean() <= allowed:
                return rgb
            continue
        # Prefer a matching strip on each side and a quiet join. A single period gives more freedom
        # to position it when colour varies between cells across the widest crop.
        phase = np.abs(rows[:-length] - rows[length:]).mean(axis=(1, 2))
        seam = np.abs(rows[:-length] - rows[length - 1:-1]).mean(axis=(1, 2))
        cost = seam + 0.15 * uniform_filter1d(phase, size=5, mode="nearest")
        start = int(np.argmin(np.where(seam <= allowed, cost, np.inf)))
        if seam[start] <= allowed:
            select = slice(start, start + length)
            return rgb[select] if axis == 0 else rgb[:, select]
    return None


def crop_repeat(rgb):
    """Return a whole-period crop, or None if the picture lacks a convincing rectangular repeat."""
    if min(rgb.shape[:2]) < 3:
        return None
    lines = [_lines(rgb, axis) for axis in (0, 1)]
    periods = [_period(_similarity(row, row)) for row in lines]
    if periods.count(None) == 1:
        axis = periods.index(None)
        periods[axis] = _staggered(rgb, axis, periods[1 - axis])
    if not any(periods):
        return None
    for axis, period in enumerate(periods):
        if period is None:
            # Stripes can be constant along one axis. A distinctly varying axis needs a repeat.
            if np.std(lines[axis], axis=0).mean() > 1:
                return None
        elif period > rgb.shape[axis]:
            return None
        else:
            rgb = _cut(rgb, axis, period)
            if rgb is None:
                return None
    # Cutting the second axis can discard the pixels that made the first join look quiet.
    for axis in (0, 1):
        rows = _lines(rgb, axis)
        if np.abs(rows[0] - rows[-1]).mean() > _join_limit(rows):
            return None
    return rgb

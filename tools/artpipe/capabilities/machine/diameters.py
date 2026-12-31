"""Turned parts measured along their axes. Return distances and radii in picture pixels."""

import cv2
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d


def samples(gray, line, width, count=80):
    a, b = np.asarray(line, float)
    delta = b-a
    length = np.linalg.norm(delta)
    if length <= 0 or width < 2:
        raise ValueError("give two distinct ends and a visible width of at least two pixels")
    normal = np.array([-delta[1], delta[0]])/length
    axis = np.linspace(a, b, count)
    span = max(3, round(width*1.2))
    grid = axis[:, None, :] + np.arange(-span, span+1)[None, :, None]*normal
    strip = cv2.remap(gray, grid.astype("f"), None, cv2.INTER_LINEAR).astype("f")
    edge = gaussian_filter1d(abs(np.gradient(strip, axis=1)), max(1, count*width/length*.1), axis=0)
    distances = np.arange(max(1, round(width*.31)), span)
    sides = [distances[edge[:, span+sign*distances].argmax(1)] for sign in (1, -1)]
    # Shadows merge with one boundary. Prefer the closer edge if they disagree.
    lo, hi = np.minimum(*sides), np.maximum(*sides)
    radius = np.where(hi-lo > width*.22, lo, (lo+hi)/2)
    return median_filter(radius, size=max(3, int(.055*count) | 1), mode="nearest")


def _reduce(radii, start, end):
    """Fit a polyline in axial coordinates, capped at five straight or conical spans."""
    t = np.linspace(start, end, len(radii))
    selected = [0, len(radii)-1]
    while len(selected) < 6:
        delta = abs(radii - np.interp(t, t[selected], radii[selected]))
        i = int(delta.argmax())
        if delta[i] < max(1., .1*np.median(radii)):
            break
        selected = sorted([*selected, i])
    return np.column_stack((t[selected], radii[selected])).round(2).tolist()


def profiles(gray, bars, skip=0):
    """Pool like-length bars by their exposed shaft, rejecting unlike profiles."""
    sampled = []
    for bar in bars:
        a, b = np.array(bar["line"])
        length = np.linalg.norm(b-a)
        start = min(skip, length*.85)
        radii = samples(gray, [a+(b-a)*start/length, b], bar["width"])
        sampled.append((length, start, radii))
    for obj, (length, start, radii) in zip(bars, sampled):
        group = [p for ref, (d, _, p) in zip(bars, sampled) if abs(length-d) < .12*min(d, length) and
                 abs(abs((np.array(obj["line"][1])-obj["line"][0])[0]/length)-abs((np.array(ref["line"][1])-ref["line"][0])[0]/d)) < .18]
        common = np.median(group, axis=0)
        if np.mean(abs(radii-common) > .32*common) > .5:
            common = radii
        obj["width"] = float(2*np.median(common))
        obj["profile"] = _reduce(common, start, length)
        if start:
            obj["profile"][0][0] = 0.

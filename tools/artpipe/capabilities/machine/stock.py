"""Cross sections of straight stock, including end shapes and narrow collars."""

import cv2
import numpy as np
from scipy.ndimage import grey_closing, median_filter


def measure(mask, gray, line, width):
    a, b = np.array(line, float)
    length = np.linalg.norm(b-a)
    if length < 3*width or width < 6:
        return None
    axis = (b-a)/length
    normal = np.array([-axis[1], axis[0]])
    n = int(np.ceil(width))
    along = np.linspace(a, b, round(length)+1)
    grid = along[:, None]+normal*np.arange(-n, n+1)[None, :, None]
    sample = grid.astype("f")
    seen = cv2.remap(mask.astype("uint8"), sample, None, cv2.INTER_NEAREST)
    lo = np.argmax(seen, 1)
    hi = 2*n-np.argmax(seen[:, ::-1], 1)
    inside = (lo < n-.3*width) & (hi > n+.3*width) & (seen.sum(1) > .6*width)
    if inside.mean() < .4:
        return None
    strip = cv2.remap(gray, sample, None, cv2.INTER_LINEAR)[inside]
    # Ignore bevels. Broad highlights or shading across the central area
    # indicate curvature, even where illumination changes along the stock.
    m = max(2, round(.32*width))
    tone = strip[:, n-m:n+m+1].astype(float)
    variation = np.median(np.ptp(np.percentile(tone, [5, 95], axis=1), axis=0))
    evidence = dict(across_light=round(float(variation), 2))
    if variation <= .05*255:
        # Retain terminal curves. Bridge central occlusions and short
        # interruptions of the two edges, such as a pin on the near side.
        visible = np.flatnonzero(seen.any(1))
        start, end = visible[[0, -1]]
        if end-start < .75*length:
            return None
        border = []
        for edge, sign in ((lo, -1), (hi, 1)):
            limits = (edge-n)*sign
            valid = seen.any(1) & ((limits >= .25*width) |
                                   (np.minimum(np.arange(len(lo))-start, end-np.arange(len(lo))) < .4*width))
            x = np.arange(start, end+1)
            radius = np.interp(x, np.flatnonzero(valid), limits[valid])
            # Close a pin notch smaller than one width, but keep the tip.
            pad = round(.45*width)
            radius = grey_closing(np.pad(radius, pad, mode="edge"), size=2*pad+1)[pad:-pad]
            radius = median_filter(radius, size=2*round(.07*width)+1, mode="nearest")
            border.append(along[x]+normal*sign*(radius[:, None]+.5))
        polygon = np.vstack((border[0], border[1][::-1]))
        evidence["outline"] = cv2.approxPolyDP(polygon.astype("f"), max(1., .065*width), True).reshape(-1, 2)
        return evidence

    # Subsampled cross sections lose collars narrower than one bin. Keep
    # every symmetric, filled section and suppress fragments past each end.
    usable = (seen.sum(1) >= .9*(hi-lo+1)) & (abs(hi+lo-2*n) <= .18*width) & (hi-lo >= .65*width)
    if usable.mean() < .65:
        return evidence
    samples = np.flatnonzero(usable)
    gap = np.diff(samples)
    spans = np.split(samples, 1+np.flatnonzero(gap > .25*width))
    run = max(spans, key=len)
    first, last = run[[0, -1]]
    if last-first < .8*length:
        return evidence
    radius = (hi[run]-lo[run]+1)*.5
    radii = median_filter(np.interp(np.arange(first, last+1), run, radius), 3, mode="nearest")
    if np.ptp(radii) > max(1.5, .07*width):
        samples = np.column_stack((np.arange(len(radii)), radii)).astype("f")
        profile = cv2.approxPolyDP(samples, max(1., .025*width), False).reshape(-1, 2)
        evidence.update(line=along[[first, last]].round(3).tolist(), profile=profile.tolist())
    return evidence


def eye(subject, anchor, width):
    """Is there one round window below a common point of suspension?"""
    x, y = np.rint(anchor).astype(int)
    h, w = subject.shape
    left, right = max(0, int(x-3*width)), min(w, int(x+3*width))
    top, bottom = max(0, y), min(h, int(y+5*width))
    if right-left < width or bottom-top < width:
        return None
    roi = subject[top:bottom, left:right]
    _, _, stats, centres = cv2.connectedComponentsWithStats((~roi).astype("uint8"))
    candidates = []
    for (u, v, a, b, area), c in zip(stats[1:], centres[1:]):
        if not u*v or u+a == roi.shape[1] or v+b == roi.shape[0]:
            continue
        if min(a, b) < .36*width or max(a, b) > 1.5*width or min(a, b) < .6*max(a, b):
            continue
        c = c+[left, top]
        delta = c-anchor
        if abs(delta[0]) > width or delta[1] < width or area < .54*a*b:
            continue
        # Left and right quarters remain visible despite a tab at the top
        # and the chain ends entering the bottom of the ring.
        angles = np.linspace(-np.pi/5, np.pi/5, 25)
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        samples = c+np.vstack((directions, -directions))[:, None]*np.arange(2*width)[None, :, None]
        ink = cv2.remap(subject.astype("uint8"), samples.astype("f"), None, cv2.INTER_NEAREST)
        bore = np.argmax(ink, axis=1)
        end = np.argmax((ink == 0) & (np.arange(ink.shape[1]) > bore[:, None]), axis=1)
        useful = (bore > 0) & (end > bore)
        if useful.reshape(2, -1).mean(1).min() < .55:
            continue
        r, inner = np.median(end[useful])-.5, np.median(bore[useful])-.5
        if .3*r < inner < .82*r and r < 1.5*width:
            candidates.append((np.linalg.norm(delta), c, r, inner))
    return min(candidates, key=lambda q: q[0])[1:] if candidates else None

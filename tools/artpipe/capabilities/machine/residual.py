"""Preserve attached material and visible cutaways after fitting a flat face."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def sleeves(gray, line, width):
    """Find transverse seams by dark troughs spanning the central part of a barrel."""
    a, b = np.array(line, float)
    length = np.linalg.norm(b-a)
    if width < 4 or length < 2*width:
        return []
    side = np.array([a[1]-b[1], b[0]-a[0]])/length
    grid = np.linspace(a, b, round(length)+1)[:, None]+np.linspace(-.3, .3, 21)[None, :, None]*width*side
    strip = cv2.remap(gray, grid.astype("f"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    values = np.median(strip, axis=1)
    valley = gaussian_filter1d(values, .08*width)-gaussian_filter1d(values, .012*width)
    marks = find_peaks(valley, height=max(12., .1*np.ptp(values)), distance=.25*width)[0]
    marks = marks[(marks > .2*width) & (marks < length-.2*width)]
    if len(marks) < 2 or len(marks) % 2:
        return []
    return (marks/round(length)).round(5).tolist()


def bridges(gray, shaft, moving, support, barrel):
    """Only transfer visible material between a moving sleeve and a neighbouring face."""
    line, width = shaft["line"], shaft["width"]
    cuts = sleeves(gray, line, width)
    if not cuts:
        return None
    a, b = np.asarray(line)
    axis = b-a
    normal = np.array([-axis[1], axis[0]])/np.linalg.norm(axis)
    centre = np.mean(np.argwhere(moving)[:, ::-1], axis=0)
    normal *= np.sign(normal @ (centre-a))
    # The measured width excludes a collar. Reassign its extension only in
    # the moving intervals, leaving the rest of the original masks intact.
    vector = np.arange(round(.48*width), round(2*width)+1)
    region = np.zeros_like(moving)
    for low, high in np.reshape(cuts, (-1, 2)):
        bases = a+np.linspace(low, high, max(2, round((high-low)*np.linalg.norm(axis))+1))[:, None]*axis
        x, y = np.rint(bases[:, None]+vector[None, :, None]*normal).astype(int).transpose(2, 0, 1)
        valid = (x >= 0) & (x < moving.shape[1]) & (y >= 0) & (y < moving.shape[0])
        x, y = x.clip(0, moving.shape[1]-1), y.clip(0, moving.shape[0]-1)
        hit = moving[y, x] & valid
        gap = valid & (hit.cumsum(axis=1) == 0) & hit.any(axis=1)[:, None]
        own = gap & (support[y, x] | barrel[y, x])
        if own.sum() > .9*gap.sum():
            region[y[gap], x[gap]] = True
    if not region.any():
        return None
    region = cv2.morphologyEx(region.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), "uint8")) > 0
    return region, cuts


def _touching(extra, face, minimum):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(extra.astype("uint8"))
    touching = cv2.dilate(face.astype("uint8"), np.ones((3, 3), "uint8")) > 0
    indices = np.intersect1d(np.unique(labels[touching]), np.flatnonzero(stats[:, -1] > minimum))
    return np.isin(labels, indices[indices > 0]) if count > 1 else np.zeros_like(extra)


def contour(mask, path, occluded, holes=(), attached=None, radial_tolerance=0):
    """Union supported overhangs, trim exposed excess and retain hidden stretches."""
    ideal = np.zeros_like(mask, dtype="uint8")
    cv2.fillPoly(ideal, [np.rint(path).astype("int32")], 1)
    # The bore is cut separately on its own axis. Do not turn it into an
    # accidental notch where its edge is tangent to an outer interruption.
    for hole in holes:
        centre = np.mean(hole, axis=0)
        hole = centre+(hole-centre)*.99
        cv2.fillPoly(ideal, [np.rint(hole).astype("int32")], 2)
    occluded = occluded | (ideal == 2)
    ideal = ideal > 0
    minimum = .01*mask.sum()
    added = _touching(mask & ~ideal, ideal, minimum)
    if radial_tolerance:
        # A mated insert must be circular within the radial uncertainty of
        # the measured pair. Keep only departures beyond that band.
        distance = cv2.distanceTransform((~ideal).astype("uint8"), cv2.DIST_L2, 5)
        _, labels = cv2.connectedComponents(added.astype("uint8"))
        added &= np.isin(labels, np.unique(labels[added & (distance > radial_tolerance)]))
    if attached is not None:
        # A measured sleeve seam is additional evidence even on a very narrow neck.
        added |= attached & ~ideal
    absent = ideal & ~(mask | occluded)
    # Ignore the sampling fringe but keep every resolved cut that reaches an edge.
    distance = cv2.distanceTransform(absent.astype("uint8"), cv2.DIST_L2, 5)
    _, labels = cv2.connectedComponents(absent.astype("uint8"))
    missing = np.isin(labels, np.unique(labels[distance > max(1.5, radial_tolerance)])) & absent
    if not added.any() and not missing.any():
        return None
    result = ((ideal & ~missing) | added).astype("uint8")
    paths = cv2.findContours(result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not paths:
        return None
    path = max(paths, key=cv2.contourArea)
    limit = max(.75, .0015*max(cv2.boundingRect(path)[2:]))
    simple = cv2.approxPolyDP(path, limit, True).reshape(-1, 2)
    if len(simple) < 3:
        return None
    return simple, dict(added_px=int(added.sum()), removed_px=int(missing.sum()))

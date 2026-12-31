"""Closed dark edges on a visible horizontal face, in that face's coordinates."""

import cv2
import numpy as np


def _closed(gray, mask, top, span):
    # A closing across both lips estimates the metal brightness behind a dark slot.
    width = max(3, round(.15*span) | 1)
    height = max(3, round(.08*span) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, height))
    contrast = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    threshold = max(24, .40*np.percentile(gray[top], 80))
    dark = (contrast >= threshold) & mask
    contours = cv2.findContours(dark.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < max(4, .02*span) or h < 2 or w > .5*span or w < 1.3*h:
            continue
        if cv2.contourArea(contour) < .28*(w-1)*(h-1):
            continue
        band = np.s_[max(0, y-2):y+h+2, max(0, x-2):x+w+2]
        # The recess itself has no upward normal. Test the surrounding band.
        if not mask[band].all() or top[band].mean() < .25:
            continue
        # Demand two brighter lips, rejecting cast shadows and open seams.
        strip = gray[band].astype(float)
        if len(strip) < h+4:
            continue
        floor = np.percentile(strip[2:-2, 2:-2], 25)
        if min(np.median(strip[:2]), np.median(strip[-2:]))-floor < .5*threshold:
            continue
        yield (x+(w-1)/2, y+(h-1)/2, w, h), "closed edge"


def _around_axis(gray, mask, top, shaft, shaft_mask):
    """Two short dark shoulders extending past the shaft can complete an interrupted bore."""
    a, b = np.asarray(shaft["line"])
    width = shaft["width"]
    if abs((a-b)[1]) < .98*np.linalg.norm(a-b) or width < 6:
        return
    rows = np.flatnonzero(top.any(1))
    rows = rows[shaft_mask[rows].sum(1) > .45*width]
    if not len(rows):
        return
    centre = a[0]+(rows-a[1])*(b[0]-a[0])/(b[1]-a[1])
    edges = []
    for direction in (-1, 1):
        steps = np.arange(round(.43*width), round(.9*width))
        x = np.rint(centre[:, None]+direction*steps).astype(int)
        if x.min() < 0 or x.max() >= gray.shape[1]:
            return
        values = gray[rows[:, None], x]
        inside = mask[rows[:, None], x]
        background = np.median(values[:, -max(2, len(steps)//4):], 1)
        dark = (values < .6*background[:, None]) & inside
        edges.append(np.max(np.where(dark, steps, 0), axis=1))
    radius = np.minimum(*edges)
    at = radius.argmax()
    if radius[at] > .55*width and (radius > .52*width).sum() >= 2:
        yield (centre[at], rows[at], 2*radius[at], None), "opposed edges beside axis"


def _capsule(u, d, w, h):
    angle = np.linspace(-np.pi/2, np.pi/2, 13)
    extra = max(0., w-h)/2
    end = np.column_stack((extra+.5*h*np.cos(angle), .5*h*np.sin(angle)))
    if extra == 0:
        end = end[:-1]
    return np.round([u, d]+np.vstack((end, -end)), 3).tolist()


def measure(gray, mask, top, part, shafts, project):
    """Return top openings and their image evidence. No depth of cut is inferred here."""
    x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
    if top.sum() < .05*mask.sum() or min(w, h) < 8:
        return [], []
    # The proxy may shrink the upper surface. Register its visible band to
    # the fitted near/far planes before converting image points to depths.
    v0, v1 = np.percentile(np.nonzero(top)[0], [1, 99])
    if v1-v0 < 4:
        return [], []
    front, back = part["side"]
    extent = back-front
    cuts, evidence = [], []
    candidates = list(_closed(gray, mask, top, w))
    for shaft, shaft_mask in shafts:
        candidates.extend(_around_axis(gray, mask, top, shaft, shaft_mask))
    for (u, v, width, height), source in candidates:
        fraction = (v1-v)/(v1-v0)
        if not 0 < fraction < 1:
            continue
        d = (fraction-.5)*extent
        low, high = project([[u-width/2, v], [u+width/2, v]], d+(front+back)/2)
        span = abs(high-low)
        centre = (low+high)/2
        if not part["box"][0] < low < high < part["box"][2]:
            continue
        broad = span if height is None else min(span, height*extent/(v1-v0))
        if broad < 1 or abs(d)+broad/2 >= extent*.5:
            continue
        cuts.append(dict(outline=_capsule(centre, d, span, broad)))
        evidence.append(dict(source=source, at=[round(float(u), 2), round(float(v), 2)],
                             width=round(float(width), 2)))
    return cuts, evidence


def front(gray, mask, facing):
    """A closed, dark depression must have a brighter, uninterrupted lip on every side."""
    _, _, w, h = cv2.boundingRect(mask.astype("uint8"))
    if min(w, h) < 12 or facing.sum() < .35*mask.sum():
        return []
    span = max(w, h)
    radius = max(2, round(.05*span))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    shade = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    dark = (shade > max(25, .4*np.percentile(gray[mask], 75))) & mask
    results = []
    for edge in cv2.findContours(dark.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, dx, dy = cv2.boundingRect(edge)
        if min(dx, dy) < max(3, .009*span) or max(dx, dy) > .6*span:
            continue
        if cv2.contourArea(edge) < .4*dx*dy or x < 2 or y < 2:
            continue
        box = np.s_[y-2:y+dy+2, x-2:x+dx+2]
        inside = np.zeros((dy+4, dx+4), np.uint8)
        if mask[box].shape != inside.shape:
            continue
        cv2.fillPoly(inside, [edge-np.array([x-2, y-2], 'int32')], 1)
        band = cv2.dilate(inside, np.ones((5, 5), "uint8")) > 0
        lip = band & (inside == 0)
        if not mask[box][band].all() or facing[box][lip].mean() < .7:
            continue
        floor = np.percentile(gray[box][inside > 0], 80)
        if floor >= .7*np.percentile(gray[box][lip], 20):
            continue
        path = cv2.approxPolyDP(edge, max(.6, .004*max(dx, dy)), True).reshape(-1, 2)
        if len(path) >= 3:
            results.append(path)
    return results

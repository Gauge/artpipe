"""Look for a circular rim and a symmetric profile in the front silhouette alone."""

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares


def _profile(radii):
    """Round measured bends with tangent arcs. Leave abrupt shoulders and the two rims sharp."""
    samples = np.column_stack((np.arange(len(radii)), radii)).astype("f")
    tol = max(.8, .006*max(radii))
    path = cv2.approxPolyDP(samples, tol, False).reshape(-1, 2).astype(float)
    result = [path[0]]
    for a, b, c in zip(path, path[1:], path[2:]):
        left, right = b-a, c-b
        left /= np.linalg.norm(left)
        right /= np.linalg.norm(right)
        angle = np.arccos(np.clip(left @ right, -1., 1.))
        # A nearly square corner supported by two long straight runs is a step.
        radius = .45*min(np.linalg.norm(b-a), np.linalg.norm(c-b))
        if angle > np.radians(65) and radius > 2*tol:
            result.append(b)
            continue
        if angle < .01:
            continue
        radius = min(radius, 2*tol/np.sin(angle/2))
        # Circle tangent to the two segments at equal distances from b.
        count = max(2, int(np.ceil(angle/np.radians(8))))
        t = np.linspace(-angle/2, angle/2, count+1)
        along = (left+right)/(2*np.cos(angle/2))
        across = (right-left)/(2*np.sin(angle/2))
        r = radius/np.tan(angle/2)
        result.extend(b+r*(np.sin(t)[:, None]*along+(1/np.cos(angle/2)-np.cos(t))[:, None]*across))
    result.append(path[-1])
    return np.round(result, 5).tolist()


def rim_profile(mask):
    x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
    if w < 1.3*h or h < 10:
        return None
    crop = mask[y:y+h, x:x+w]
    # Test both possible rims. A projected horizontal circle is locally an
    # ellipse, allowing a small image roll. Require support across its width.
    t = np.linspace(-1., 1., w)
    arc = np.sqrt(1-t*t)
    design = np.column_stack([np.ones(w), t, arc])
    upper = np.argmax(crop, axis=0)
    lower = h-1-np.argmax(crop[::-1], axis=0)
    candidates = []
    for sign, border in ((-1, upper), (1, lower)):
        sel = (abs(t) < .99) & crop.any(0)
        if sel.sum() < .75*w:
            continue
        result = least_squares(lambda p: (design@p-border)[sel], [np.median(border), 0., sign*.05*w],
                               loss="soft_l1", f_scale=max(1., .003*w))
        centre, tilt, height = result.x
        error = abs(design@result.x-border)
        if not .03*w < sign*height < .15*w or abs(tilt) > .05*w or not 0 < centre < h:
            continue
        if (error[sel] < max(2.5, .011*w)).mean() < .74:
            continue
        support = np.ptp(np.flatnonzero(crop[round(min(centre, h-1))])) if crop[round(min(centre, h-1))].any() else 0
        if support < .88*w:
            continue
        candidates.append((np.median(error[sel]), sign, centre, height))
    if not candidates:
        return None
    _, sign, rim, minor = min(candidates)
    top, bottom = (round(rim), h-1) if sign < 0 else (0, round(rim))
    if bottom-top < 6:
        return None
    visible = crop[top:bottom+1]
    a, b = np.argmax(visible, 1), w-1-np.argmax(visible[:, ::-1], 1)
    good = visible.any(1) & (abs((a+b+1)*.5-w/2) < .07*w) & (b-a > .05*w)
    if good.mean() < .70:
        return None
    if sign > 0:
        start = np.flatnonzero(good)[0]
        top += int(start)
        a, b, good = a[start:], b[start:], good[start:]
    radii = np.interp(np.arange(len(a)), np.flatnonzero(good), .5*(b[good]-a[good]+1))
    radii = median_filter(radii, 3, mode="nearest")
    radii[0 if sign < 0 else -1] = w/2
    profile = _profile(radii)
    return dict(line=[[x+w/2, y+top], [x+w/2, y+bottom]], width=float(w), profile=profile,
                rim=dict(centre=[x+w/2, round(float(y+rim), 2)], radius=w/2,
                         tilt_deg=round(float(np.degrees(np.arcsin(abs(minor)/(w/2)))), 2)))


def steps(gray, centre, radius):
    """Concentric changes of brightness that persist around most of the circumference."""
    from scipy.signal import find_peaks
    from .measure import polar

    if radius < 14:
        return []
    strip = polar(gray, centre, round(radius), 240).astype(float)
    gradient = np.gradient(strip, axis=0)
    support = (abs(gradient) > 5).mean(1)
    peaks = find_peaks(support, height=.6, distance=max(3, .07*radius))[0]
    return [int(r) for r in peaks if .13*radius < r < .95*radius]


def _lip(gray, x, y, radius, slope, radii):
    """Sample both halves of the projected rim. Ignore isolated highlights."""
    u = np.linspace(-.91, .91, 121)
    arc = np.sqrt(1-u*u)
    dx = radii[:, None] * u
    dy = radii[:, None] * slope * arc
    def read(side):
        grid = np.stack((x+dx, y+side*dy), axis=-1).astype("f")
        return cv2.remap(gray, grid, None, cv2.INTER_LINEAR).astype(float)
    back, front = read(-1), read(1)
    step = max(1, int(np.ceil(1/max(.1, slope))))
    if len(radii) <= step:
        return None
    # A thin rolled lip may only project to a single pixel in height.
    gradients = np.minimum(abs(back[step:]-back[:-step]), abs(front[step:]-front[:-step]))
    support = (gradients >= 6).mean(1)
    if np.max(support) < .26:
        return None
    candidates = (radii[step:]+radii[:-step])*.5
    return float(radius-candidates[support.argmax()])


def _shoulders(gray, x, y, radius, slope, radii):
    """Find front half-ellipses at smaller diameters where a foot steps out."""
    if slope*radius < 5:
        return []
    # Use near-tangent samples too: an arbitrary horizontal stripe cannot
    # follow an ellipse both near its centre and at the two outer edges.
    u = np.linspace(-.97, .97, 121)
    v = np.sqrt(1-u*u)
    end = len(radii)-1
    offsets = np.arange(2, min(end, int(2.2*slope*radius)))
    if len(offsets) < 3:
        return []
    sizes = np.linspace(.65*radius, .985*radius, min(60, round(radius/2)))
    scores = []
    for size in sizes:
        yy = y-offsets[:, None]+slope*size*v
        xx = np.broadcast_to(x+size*u, yy.shape)
        coords = np.stack((xx, yy), axis=-1).astype("f")
        def sample(dy):
            return cv2.remap(gray, coords + np.float32([0, dy]), None, cv2.INTER_LINEAR).astype(float)
        change = abs(sample(1.25)-sample(-1.25))
        sharp = change >= .8*cv2.dilate(change, np.ones((7, 1), "uint8"))
        support = (sharp * np.minimum(1, change/22)).mean(1)
        support[radii[end-offsets]+1 < size] = 0
        scores.append(support)
    from scipy.signal import find_peaks

    scores = np.asarray(scores)
    peaks = find_peaks(scores.max(0), prominence=.09, height=.38, distance=max(3, .025*radius))[0]
    steps = []
    previous = 0.
    for k in peaks[::-1]:
        size = sizes[scores[:, k].argmax()]
        if size < previous-.06*radius:
            continue
        size = max(previous, size)
        steps.append([int(end-offsets[k]), round(float(size), 2)])
        previous = size
    return steps


def detail(shape, gray):
    """Turn a rim into an open wall or a tiered foot only with image evidence."""
    centre = shape["rim"]["centre"]
    radius = shape["rim"]["radius"]
    slope = np.sin(np.radians(shape["rim"]["tilt_deg"]))
    path = np.asarray(shape["profile"])
    height = path[-1, 0]
    if abs(shape["line"][0][1]-centre[1]) < 1:
        if height < 6 or path[-1, 1] > .8*radius or path[:, 1].max() > 1.05*radius:
            return
        width = _lip(gray, *centre, radius, slope, np.arange(.78*radius, radius))
        if width is None:
            return
        # The lip is usually a bead. Estimate the wall at the first
        # shoulder, and offset the whole inner contour towards the axis.
        lip = min(width, .2*height)
        wall = min(lip, .08*height)
        bottom = height-wall
        dist = path[path[:, 0] < bottom, 0]
        dist = np.r_[dist, bottom]
        inside = np.column_stack((dist, np.interp(dist, *path.T)-wall))
        inside[:, 1] = np.minimum(inside[:, 1], radius-lip)
        if inside[:, 1].min() <= 0:
            return
        shape["inner_profile"] = inside.round(4).tolist()
        shape["assumed"] = ["The lip is visible. The hidden inner wall follows the outer contour "
                            "and the floor is one wall thickness above the base."]
        shape["rim"].update(lip_px=round(lip, 2), wall_px=round(wall, 2), inside_depth_px=round(bottom, 2))
        return

    radii = np.interp(np.arange(round(height)+1), *path.T)
    steps = _shoulders(gray, *centre, radius, slope, radii)
    if len(steps) < 2:
        return
    # The top annulus projects above the first outside corner. Replace
    # that foreshortened slope with the observed levels of the shoulder.
    start = max(0, steps[0][0]-round(slope*steps[0][1]))
    if start < 2:
        return
    prefix = path[path[:, 0] < start].tolist()
    prefix.append([steps[0][0], float(radii[start])])
    for i, (s, r) in enumerate(steps):
        if i:
            prefix.append([s, steps[i-1][1]])
        prefix.append([s, r])
    prefix.extend([[steps[-1][0], radius], [height, radius]])
    shape["profile"] = [row.tolist() for row in cv2.approxPolyDP(np.array(prefix, "f"), .1, False).reshape(-1, 2)]
    shape["rim"]["shoulders_px"] = steps


def joint(gray, circle, attached=None):
    """Trace an annular valley between two bright faces, excluding attached material."""
    x, y, radius = circle
    if radius < 16:
        return None
    angles = np.arange(360)*np.pi/180
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    distance = np.arange(.84*radius, 1.16*radius, .5)
    grid = [x, y]+rays[:, None]*distance[None, :, None]
    strip = cv2.remap(gray, grid.astype("f"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    strip = cv2.GaussianBlur(strip.astype("f"), (5, 3), 1.)
    span = max(5, round(.09*radius))
    if 2*span >= len(distance):
        return None
    inside, outside = strip[:, :-2*span], strip[:, 2*span:]
    contrast = np.minimum(inside, outside)-strip[:, span:-span]
    start = np.argmax(contrast, 1)+span
    keep = contrast.max(1) >= 28
    if attached is not None:
        keep &= ~cv2.remap(attached.astype("uint8"), grid.astype("f"), None, cv2.INTER_NEAREST).any(1)
    if keep.mean() < .6:
        return None
    # Half contrast on each side locates each lip, even with a shadow
    # on just one side. The black centre cannot locate either edge.
    axis = np.arange(len(strip))
    edges = []
    for sign in (-1, 1):
        side = strip[axis[:, None], start[:, None]+sign*np.arange(span+1)]
        level = (side[:, 0]+side[:, -1])/2
        delta = np.argmax(side >= level[:, None], axis=1)
        keep &= (delta > 0) & (delta < span)
        edges.append([x, y]+rays*distance[start+sign*delta, None])
    middle = np.mean(edges, axis=0)
    if keep.mean() < .6:
        return None
    # Robustly reject local seams that cross the circular joint. Permit
    # foreshortening in the picture, independent of the nominal circle.
    def fit():
        c, axes, angle = cv2.fitEllipse(middle[keep].astype("f"))
        if min(axes) < 1.65*radius or max(axes) > 2.35*radius:
            return c, np.full(len(keep), np.inf)
        uv = (middle-c) @ cv2.getRotationMatrix2D((0, 0), -angle, 1)[:, :2]
        return c, abs(np.linalg.norm(uv*2/axes, axis=1)-1)*radius

    c, err = fit()
    for _ in range(2):
        keep &= err <= max(2., .015*radius)
        if keep.mean() < .58:
            return None
        c, err = fit()
    keep &= err <= max(2., .015*radius)
    if keep.mean() < .58:
        return None
    fits = []
    for edge in edges:
        _, axes, angle = cv2.fitEllipse(edge[keep].astype("f"))
        fits.append(c+(rays[::3]*axes*.5) @ cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2])
    return dict(centre=c, inner=fits[0], outer=fits[1], share=round(float(keep.mean()), 3),
                p95=round(float(np.percentile(err[keep], 95)), 2))

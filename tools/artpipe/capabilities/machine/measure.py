"""Image measurements in source pixels. No language-model geometry."""

from math import tau

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d


def polar(gray, center, radius, n=768):
    angles = np.arange(n) * (tau / n)
    r = np.arange(radius)[:, None]
    x = center[0] + r * np.cos(angles)
    y = center[1] + r * np.sin(angles)
    return cv2.remap(gray, x.astype("f"), y.astype("f"), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).astype("f")


def tooth_spectrum(p):
    """Search rings for repeating contrast. Suppress spokes and single long shadows.

    A generated rim need not be regular. Pool power in adjacent frequency
    bins, keeping the peak and its radial extent for review.
    """
    n = p.shape[1]
    contrast = p - gaussian_filter1d(p, n/96, axis=1, mode="wrap")
    contrast = uniform_filter1d(contrast, 3, axis=0)
    contrast = np.clip(contrast, -60, 60)
    power = np.abs(np.fft.rfft(contrast, axis=1)) ** 2 / n**2
    total = power.sum(1, keepdims=True)
    score = gaussian_filter1d(power, 1.7, axis=1) / (total + 60)
    # Recover low tooth counts whose second harmonic survives the high pass
    # more strongly than the fundamental on a nearly binary silhouette.
    raw = (np.abs(np.fft.rfft(p-p.mean(1, keepdims=True), axis=1)) / n)**2
    share = raw / (raw.sum(1, keepdims=True)+60)
    score = np.maximum(score, np.where(share > .36, .35*share, 0))
    radius = np.arange(len(p))[:, None]
    freq = np.arange(power.shape[1])
    # A coarse wheel can have fewer than one tooth per ten radial pixels.
    # Keep such peaks if the fundamental repeats coherently around the rim.
    score[((freq < np.maximum(10, radius * .18)) & (score < .09)) |
          (freq < 6) | (freq > radius * 1.15)] = 0
    return uniform_filter1d(score, 4, axis=0)


def tooth_peaks(p):
    score = tooth_spectrum(p)
    peaks = score.max(1)
    candidates = np.flatnonzero((peaks == maximum_filter1d(peaks, 15)) & (peaks > .012))
    return sorted([(int(r), int(score[r].argmax()), round(float(peaks[r]), 5))
                   for r in candidates], key=lambda x: -x[2])


def circles(gray):
    """Find possible pivots and rims at multiple scales, verify radial edge coverage."""
    size = min(gray.shape)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1)
    rows = []
    for low, high in [(.005, .028), (.022, .15), (.14, .48)]:
        hits = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT_ALT, 1.25, size * max(.012, low*.5),
                                param1=180, param2=.7, minRadius=max(3, round(low * size)),
                                maxRadius=round(high * size))
        if hits is not None:
            rows.extend(hits[0])
    result = []
    for x, y, r in rows:
        p = polar(smooth, (x, y), int(1.3*r)+5, 160)
        grad = np.abs(p[2:] - p[:-2])
        lo = max(2, int(.85*r)-1)
        edge = grad[lo:int(1.15*r)+1]
        coverage = np.mean(edge.max(0) > 17)
        sharp = np.mean(np.clip(edge, 0, 64), axis=1)
        score = coverage * sharp.max()
        if coverage < .55 or score < 7:
            continue
        result.append((float(x), float(y), float(lo+sharp.argmax()+1), round(float(score), 2)))
    return sorted(result, key=lambda item: -item[-1])


def centres(rows, distance):
    result = []
    for x, y, radius, score in rows:
        near = next((c for c in result if np.hypot(c["center"][0]-x, c["center"][1]-y) < distance), None)
        if near is None:
            near = {"center": [x, y], "rings": [], "strength": score}
            result.append(near)
        near["rings"].append(radius)
    return result


def _circle(points):
    a = np.column_stack((2 * points, np.ones(len(points))))
    x, y, c = np.linalg.lstsq(a, np.sum(points ** 2, axis=1), rcond=None)[0]
    return np.array([x, y]), np.sqrt(max(0, c+x*x+y*y))


def rim(mask):
    """RANSAC on the largest exterior contour ignores crowns, stems, and shadows."""
    paths = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not paths:
        raise ValueError("empty subject, supply a white-on-black mask")
    p = max(paths, key=cv2.contourArea).reshape(-1, 2).astype(float)
    span = np.ptp(p, axis=0).max()
    tolerance = max(2, .009 * span)
    rng = np.random.default_rng(0)
    best = np.zeros(len(p), bool)
    for _ in range(100):
        center, r = _circle(p[rng.choice(len(p), 3, replace=False)])
        if not .23 * span < r < .58 * span:
            continue
        hits = abs(np.linalg.norm(p - center, axis=1) - r) < tolerance
        if hits.sum() > best.sum():
            best = hits
    if best.sum() < .28 * len(p):
        return None
    center, r = _circle(p[best])
    return dict(center=center.round(2).tolist(), radius=round(float(r), 2),
                coverage=round(float(best.sum()/len(p)), 3))


def bolt_circles(centers):
    """Find regularly spaced, similarly sized centres, with no privileged picture axis."""
    from itertools import combinations

    if len(centers) < 4:
        return []
    points = np.array([c["center"] for c in centers])
    radii = np.array([min(c["rings"]) for c in centers])
    matches = {}
    # Use triples only to propose a fit. A fourth fastener must confirm it.
    for triple in combinations(range(min(48, len(centers))), 3):
        ids = list(triple)
        if radii[ids].max() > 1.5 * radii[ids].min():
            continue
        center, r = _circle(points[ids])
        if not 3 * radii[ids].max() < r < np.ptp(points, axis=0).max():
            continue
        delta = points - center
        tol = min(.028 * r, .55 * np.mean(radii[ids]))
        use = np.flatnonzero((abs(np.linalg.norm(delta, axis=1) - r) <= tol) &
                             (abs(radii - np.mean(radii[ids])) <= .32 * np.mean(radii[ids])))
        if len(use) < 4 or tuple(use) in matches:
            continue
        angles = np.arctan2(*delta[use, ::-1].T)
        for n in range(len(use), min(2 * len(use), 48) + 1):
            phase = np.angle(np.mean(np.exp(1j*n*angles))) / n
            slots = n*(angles - phase)/tau
            if len(np.unique(np.round(slots) % n)) < len(use):
                continue
            err = np.max(abs(slots - np.round(slots))) * tau * r/n
            if err < tol * 1.4:
                matches[tuple(use)] = dict(center=center.round(2).tolist(), radius=round(float(r), 2),
                                           count=n, observed=len(use), angle=round(float(-np.degrees(phase)), 2),
                                           ids=[centers[i]["id"] for i in use], error_px=round(float(err), 2))
                break
    return sorted(matches.values(), key=lambda m: (-m["observed"], m["error_px"]))


def wheel_evidence(gray, c):
    """Look for an annulus of alternating radial edges outside a measured hub."""
    span = min(gray.shape)
    limit = int(min(.48*span, max(.16*span, max(c["rings"])*1.55)))
    p = polar(gray, c["center"], limit)
    band = gaussian_filter1d(p, 1.25, axis=0)
    radial = abs(np.gradient(band, axis=0))
    tangent = abs(np.gradient(band, axis=1)) * p.shape[1] / (tau*np.arange(1, len(p)+1)[:, None])
    contrast = tangent - radial*.45
    energy = np.mean(np.clip(contrast, 0, 30), axis=1) * np.mean(contrast > 8, axis=1)
    strength = uniform_filter1d(energy, 5)
    score = tooth_spectrum(p)
    candidates = np.flatnonzero((strength == maximum_filter1d(strength, 15)) &
                                (np.arange(limit) > min(c["rings"]) * 1.65) &
                                (np.arange(limit) < limit-3))
    rows = []
    for r in candidates:
        pool = score[r-2:r+3].mean(0)
        n = int(pool.argmax())
        if n < 6:
            continue
        # A broad, persistent harmonic inside the rim indicates radial spokes.
        inner = p[round(.38*r):round(.76*r)]
        power = np.abs(np.fft.rfft(inner - inner.mean(1, keepdims=True), axis=1)).mean(0)
        spoke = 3 + int(power[3:13].argmax())
        count = spoke if power[spoke] > 1.65 * np.median(power[2:14]) else 0
        # Circles inside the measured rim may be a hub or an inner boundary.
        coaxial = any(.34*r < k < .98*r for k in c["rings"]) and len(c["rings"]) >= 2
        confidence = strength[r] * np.sqrt(pool[n] * 30) * (1.55 if coaxial else 1)
        rows.append(dict(radius=int(r), teeth=n, spokes=count, score=round(float(confidence), 3)))
    return sorted(rows, key=lambda row: -row["score"])[:5]


def profiles(mask, tolerance=1.5):
    """Exterior contours and their through holes, simplified in source pixels."""
    contours, hierarchy = cv2.findContours(mask.astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    rows = []
    for i, (_, _, child, parent) in enumerate(hierarchy[0]):
        if parent >= 0:
            continue
        outline = cv2.approxPolyDP(contours[i], tolerance, True).reshape(-1, 2)
        if len(outline) < 3 or cv2.contourArea(outline) < tolerance**2 * 4:
            continue
        windows = []
        while child >= 0:
            hole = cv2.approxPolyDP(contours[child], tolerance, True).reshape(-1, 2)
            if len(hole) > 2 and cv2.contourArea(hole) > tolerance**2 * 4:
                windows.append(hole.tolist())
            child = hierarchy[0][child][0]
        rows.append(dict(outline=outline.tolist(), windows=windows, area=cv2.contourArea(outline)))
    return sorted(rows, key=lambda item: -item["area"])


def frame_profiles(mask, frame, rgb):
    """Read rim gaps and outlying islands on a circular body."""
    x, y = frame["center"]
    r = frame["radius"]
    dy, dx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    distance = np.hypot(dx-x, dy-y) / r
    outer = mask & (distance > .86) & (distance < 1.05)
    # Dark floor shadows can join the mask. Keep extensions whose colour is
    # closer to the rim than to the background.
    tint = rgb.astype("f") - rgb.mean(2, keepdims=True)
    ref = np.median(tint[outer], axis=0)
    if np.linalg.norm(ref) > 16:
        mask = mask & ((tint @ ref) > .18 * float(ref @ ref))
    k = max(3, int(.018*r) | 1)
    clean = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    clamped = (distance > .86) & (distance < 1.035) & (clean > 0)
    profiles_out = profiles(clamped, .006*r)
    extensions = profiles((distance > 1.035) & (clean > 0), .004*r)
    # Keep connected protrusions with a substantial area beyond the fitted arc.
    extra = []
    for p in extensions:
        points = np.array(p["outline"])
        size = np.linalg.norm(points - [x, y], axis=1)
        if .003*r*r < p["area"] < .35*r*r and max(size) > r*1.08:
            extra.append(p)
    return dict(rim=profiles_out[0] if profiles_out else None, extensions=extra)

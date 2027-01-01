"""Match local features in original photographs and fit relative camera rotations."""
from itertools import combinations
import math

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation


def features(rgb):
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    points, codes = cv2.SIFT_create(nfeatures=3500, contrastThreshold=.015).detectAndCompute(grey, None)
    return np.asarray([k.pt for k in points], dtype=np.float32).reshape(-1, 2), codes


def matches(source, target, ratio=.76):
    """Return descriptor matches which choose each other, nearest first."""
    if source is None or target is None or min(len(source), len(target)) < 2:
        return np.empty((0, 2), int)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = [a for a, b in matcher.knnMatch(source, target, k=2) if a.distance < ratio * b.distance]
    back = {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(target, source, k=2)
            if a.distance < ratio * b.distance}
    return np.asarray([(a.queryIdx, a.trainIdx) for a in sorted(forward, key=lambda m: m.distance)
                       if back.get(a.trainIdx) == a.queryIdx], int).reshape(-1, 2)


def angle(a, b):
    return float(np.degrees(Rotation.from_matrix(a @ b.T).magnitude()))


def within(mask, points):
    x, y = np.clip(np.floor(points).astype(int), 0, np.array(mask.shape[::-1]) - 1).T
    return mask[y, x]


def intrinsics(size, ratio):
    w, h = size
    f = max(w, h) * ratio
    return np.array([[f, 0., w / 2], [0., f, h / 2], [0., 0., 1.]])


def fundamental(first, second):
    if len(first) < 12:
        return None, None
    matrix, inliers = cv2.findFundamentalMat(first, second, cv2.USAC_MAGSAC, 1.4, .999, 8000)
    if matrix is None or matrix.shape != (3, 3) or inliers is None:
        return None, None
    return matrix, inliers.ravel().astype(bool)


def focal_ratio(fits):
    """Self-calibrate a shared focal length from the equal singular values of E."""
    if not fits:
        return 1.10

    def error(log_ratio):
        ratio = math.exp(log_ratio)
        costs = []
        for f, a, b in fits:
            singular = np.linalg.svd(intrinsics(b, ratio).T @ f @ intrinsics(a, ratio), compute_uv=False)
            costs.append(math.log(max(singular[0], 1e-12) / max(singular[1], 1e-12)) ** 2)
        # A broad phone-lens prior keeps a nearly planar pair from choosing an extreme.
        return float(np.median(costs) + .008 * (log_ratio - math.log(1.10)) ** 2)

    bounds = np.log([.62, 2.5])
    return math.exp(minimize_scalar(error, bounds=tuple(bounds), method="bounded").x)


def residual(f, a, b):
    ah, bh = [np.column_stack([p, np.ones(len(p))]) for p in (a, b)]
    fa, fb = ah @ f.T, bh @ f
    return np.abs((fa * bh).sum(1)) / np.maximum(1e-10, np.sqrt((fa[:, :2] ** 2 + fb[:, :2] ** 2).sum(1)))


def coherent(full_a, full_b, subject, background):
    """Check a background solution against independent matches on the object."""
    if background.sum() < 24:
        return "object-only"
    f, used = fundamental(full_a[background], full_b[background])
    if f is None or used.sum() < 20:
        return "object-only"
    if subject.sum() < 12:
        return "motion-unknown"
    a, b = full_a[subject], full_b[subject]
    own, own_inliers = fundamental(a, b)
    on_background = residual(f, a, b) < 2.4
    if on_background.sum() >= max(12, .65 * len(a)):
        return "static"
    if own is not None and own_inliers.sum() >= max(12, .55 * len(a)) and on_background.mean() < .30:
        return "moved"
    return "motion-unknown"


def spread(points, extent):
    if len(points) < 4:
        return 0.
    hull = cv2.convexHull(points.astype("f4"))
    return cv2.contourArea(hull) / max(extent, 1)


def relative(f, a, b, sz_a, sz_b, ratio):
    ka, kb = intrinsics(sz_a, ratio), intrinsics(sz_b, ratio)
    an, bn = ((p - k[:2, 2]) / k[0, 0] for p, k in ((a, ka), (b, kb)))
    e = kb.T @ f @ ka
    _, h = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 2.)
    count, r, t, near = cv2.recoverPose(e, an, bn, np.eye(3))
    support = min(spread(a, np.prod(sz_a)), spread(b, np.prod(sz_b)))
    flat = h is not None and float(h.mean()) > .88
    usable = count >= max(12, .55 * len(a)) and support >= .006 and not flat
    return r, t[:, 0], {"matches": len(a), "positive_depth": int(count), "coverage": round(support, 4),
                         "near_planar": bool(flat), "usable": bool(usable)}


def estimate(images, masks, *, focal=None, mode="auto"):
    """Estimate a camera graph in OpenCV world-to-camera convention."""
    descriptions = [features(im) for im in images]
    sizes = [im.shape[:2][::-1] for im in images]
    fits, facts = {}, {}
    for i, j in combinations(range(len(images)), 2):
        a, ac = descriptions[i]
        b, bc = descriptions[j]
        links = matches(ac, bc)
        a, b = a[links[:, 0]], b[links[:, 1]]
        one, two = within(masks[i], a), within(masks[j], b)
        subject, background = one & two, ~one & ~two
        motion = coherent(a, b, subject, background)
        # Background-only agreement cannot certify that the object was stationary.
        chosen = subject | background if mode == "whole" or (mode == "auto" and motion == "static") else subject
        a, b = a[chosen], b[chosen]
        f, used = fundamental(a, b)
        fact = facts[i, j] = {"motion": motion, "used": "whole" if chosen.sum() > subject.sum() else "object",
                              "subject_matches": int(subject.sum()), "background_matches": int(background.sum())}
        if f is not None and used.sum() >= 12:
            fits[i, j] = f, a[used], b[used]
        else:
            fact["usable"] = False
    ratio = focal if focal is not None else focal_ratio([(f, sizes[i], sizes[j]) for (i, j), (f, _, _) in fits.items()])
    edges = {}
    for (i, j), (f, a, b) in fits.items():
        try:
            r, t, proof = relative(f, a, b, sizes[i], sizes[j], ratio)
        except cv2.error:
            facts[i, j]["usable"] = False
            continue
        facts[i, j].update(proof)
        edges[i, j] = r, t, proof["positive_depth"] * (1 if proof["usable"] else .05)

    # The easiest measured pair supplies the next view. Translation lengths are
    # unobservable from disjoint two-view reconstructions and stay provisional.
    poses = {0: (np.eye(3), np.zeros(3))}
    reliable = {0}
    while edges:
        choices = [(strength, i, j) for (i, j), (_, _, strength) in edges.items() if (i in poses) != (j in poses)]
        if not choices:
            break
        _, i, j = max(choices)
        r, t, _ = edges[i, j]
        usable = facts[i, j]["usable"]
        if j in poses:
            i, j, r, t = j, i, r.T, -r.T @ t
        at, move = poses[i]
        poses[j] = r @ at, r @ move + t
        if usable and i in reliable:
            reliable.add(j)
    for (i, j), (r, _, _) in edges.items():
        if i in poses and j in poses:
            facts[i, j]["cycle_deg"] = round(angle(r, poses[j][0] @ poses[i][0].T), 4)
            facts[i, j]["path_valid"] = i in reliable and j in reliable
    return poses, [intrinsics(size, ratio) for size in sizes], {f"{i}:{j}": v for (i, j), v in facts.items()}

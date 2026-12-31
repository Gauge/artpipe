"""Bend a redrawn picture back onto the picture it was drawn from, trusting only what should not have changed."""
import cv2
import numpy as np


def grey(a):
    return cv2.cvtColor(np.clip(a, 0, 255).astype("uint8"), cv2.COLOR_RGB2GRAY)


def edges(g):
    g = g.astype("float32")
    return cv2.GaussianBlur(cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 2)


def warp(img, T, size, interp=cv2.INTER_LINEAR):
    return cv2.warpAffine(img, T, size, flags=interp | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def _by_points(ga, gb, mask, size):
    sift = cv2.SIFT_create(3000)
    ka, da = sift.detectAndCompute(ga, cv2.dilate(mask, np.ones((5, 5), "uint8")))
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or min(len(ka), len(kb)) <= 20:
        return None
    pairs = [p[0] for p in cv2.BFMatcher().knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < .75 * p[1].distance]
    if len(pairs) <= 12:
        return None
    F, _ = cv2.estimateAffinePartial2D(np.float32([ka[p.queryIdx].pt for p in pairs]),
                                       np.float32([kb[p.trainIdx].pt for p in pairs]),
                                       method=cv2.RANSAC, ransacReprojThreshold=3)
    return None if F is None or not _plausible(F, size, .15) else F.astype("float32")


def _plausible(T, size, squeeze=.05):
    mid = np.array([size[0] / 2, size[1] / 2, 1])
    return np.abs(T @ mid - mid[:2]).max() < 60 and np.abs(T[:, :2] - np.eye(2)).max() < squeeze


def align(cur, new, keep, spread=45, most=5):
    """(new bent onto cur, function bending any other layer of new alike, facts). keep marks the unchanged pixels."""
    h, w = cur.shape[:2]
    size = (w, h)
    fit = lambda a: a if a.shape[:2] == (h, w) else cv2.resize(a, size, interpolation=cv2.INTER_LANCZOS4)
    new = fit(new.astype("float32"))
    mask = (keep * 255).astype("uint8")
    ga, gb = grey(cur), grey(new)
    ea, eb = edges(ga), edges(gb)

    def like(T):
        return float(np.corrcoef(ea[keep], warp(eb, T, size)[keep])[0, 1])

    starts = [np.float32([[1, 0, 0], [0, 1, 0]]), np.float32([[1, 0, 0], [0, 1, -9]])]
    found = _by_points(ga, gb, mask, size)
    if found is not None:
        starts.insert(0, found)
    best = max(((like(T), i) for i, T in enumerate(starts)))
    best = (best[0], starts[best[1]])
    half = lambda a: cv2.resize(a, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    small = (half(mask) > 127).astype("uint8") * 255
    for T0 in starts:
        for a, b in ((half(ga), half(gb)), (half(ea), half(eb))):
            T = T0.copy()
            T[:, 2] *= .5
            try:
                _, T = cv2.findTransformECC(a, b, T, cv2.MOTION_AFFINE, (3, 60, 1e-5), small, 5)
            except cv2.error:
                continue
            T = T.copy()
            T[:, 2] *= 2
            if _plausible(T, size) and (score := like(T)) > best[0]:
                best = (score, T)
    score, T = best
    flat = warp(new, T, size, cv2.INTER_LANCZOS4)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(1)
    f = flow.calc(ga, grey(flat), None)
    k = keep.astype("float32")
    trust = cv2.GaussianBlur(k, (0, 0), spread) + 1e-3
    f = np.stack([cv2.GaussianBlur(f[..., i] * k, (0, 0), spread) / trust for i in (0, 1)], -1)
    far = np.linalg.norm(f, axis=-1)
    f *= np.minimum(1, most / np.maximum(far, 1e-6))[..., None]
    y, x = np.mgrid[:h, :w].astype("float32")
    mx, my = x + f[..., 0].astype("float32"), y + f[..., 1].astype("float32")
    bend = lambda a, i=cv2.INTER_LINEAR: cv2.remap(a, mx, my, i, borderMode=cv2.BORDER_REPLICATE)
    also = lambda a: bend(warp(fit(a.astype("float32")), T, size))
    centre = T @ np.array([w / 2, h / 2, 1]) - (w / 2, h / 2)
    return bend(flat, cv2.INTER_LANCZOS4), also, dict(
        likeness=round(score, 3), shift_px=round(float(np.hypot(*centre)), 1), bend_px=round(float(far[keep].mean()), 2))

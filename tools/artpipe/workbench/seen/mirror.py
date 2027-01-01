"""Does the thing have a mirror axis in this picture, and which parts break it."""
import cv2
import numpy as np


def _flip(img, angle, offset, size):
    """The picture mirrored in the line at `angle` degrees from upright, `offset` pixels right of the middle."""
    a = np.radians(angle)
    n = np.array([np.cos(a), np.sin(a)])
    c = (size - 1) / 2
    M = np.eye(2) - 2 * np.outer(n, n)
    t = np.array([c, c]) - M @ [c, c] + 2 * offset * n
    return cv2.warpAffine(img, np.column_stack((M, t)), (size, size), flags=cv2.INTER_LINEAR, borderValue=0)


def _overlap(a, b):
    return float(np.minimum(a, b).sum() / np.maximum(np.maximum(a, b).sum(), 1e-6))


def find(rgb, mask):
    """{"sure", "same", "inside", "line": two ends in pixels, "angle", "breaks": [{"box", "share"}]}. The outline decides first; what is
    painted inside has to follow it. A thing seen from the side of its mirror plane has no such axis in the picture, and then this says so."""
    y, x = np.nonzero(mask)
    if len(x) < 400:
        return None
    x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1
    side = int(np.ceil(np.hypot(x1 - x0, y1 - y0) * 1.06))
    ox, oy = (x0 + x1 - side) // 2, (y0 + y1 - side) // 2
    shift = np.float32([[1, 0, -ox], [0, 1, -oy]])
    whole = cv2.warpAffine(mask.astype(np.float32), shift, (side, side))
    grey = cv2.warpAffine(rgb.astype(np.float32).mean(2), shift, (side, side))
    small = 96
    m = cv2.resize(whole, (small, small), interpolation=cv2.INTER_AREA)
    centre = (np.array(np.nonzero(m > .5)[::-1]).mean(1) - (small - 1) / 2)
    tries = []
    for angle in np.arange(-90, 90, 5.):
        n = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        for off in centre @ n + np.arange(-14, 14.1, 2):
            tries.append((_overlap(m, _flip(m, angle, off, small)), angle, off / small))
    tries.sort(reverse=True)
    mid = 288
    M = cv2.resize(whole, (mid, mid), interpolation=cv2.INTER_AREA)
    best = None
    seen = []
    for _, angle, off in tries[:40]:
        if any(abs((angle - a + 90) % 180 - 90) < 11 and abs(off - o) < .05 for a, o in seen) or len(seen) > 4:
            continue
        seen.append((angle, off))
        off, step, now = off * mid, 4., None
        now = _overlap(M, _flip(M, angle, off, mid))
        while step > .12:
            moves = [(_overlap(M, _flip(M, angle + da * step * .5, off + do * step * .7, mid)), angle + da * step * .5, off + do * step * .7) for da, do in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            top = max(moves)
            if top[0] > now:
                now, angle, off = top
            else:
                step /= 2
        # an upright axis is what one means unless another fits clearly better
        worth = now - .02 * min(1, abs((angle + 45) % 90 - 45) / 20) - (.015 if abs(angle) > 45 else 0)
        if best is None or worth > best[0]:
            best = (worth, now, angle, off / mid)
    _, same, angle, off = best
    G = cv2.GaussianBlur(cv2.resize(grey, (mid, mid), interpolation=cv2.INTER_AREA), (0, 0), 2)
    other, both = _flip(G, angle, off * mid, mid), (M > .9) & (_flip(M, angle, off * mid, mid) > .9)
    detail = lambda g: (cv2.GaussianBlur(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 2.5))[both]
    a, b = detail(G), detail(other)
    inside = float(np.corrcoef(a, b)[0, 1]) if both.sum() > 200 and a.std() > 1e-3 and b.std() > 1e-3 else 0.
    n = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    c = np.array([ox, oy]) + (side - 1) / 2 + n * off * side
    run = np.array([-n[1], n[0]])
    ends = [(c - run * side * .47).round(1).tolist(), (c + run * side * .47).round(1).tolist()]
    word = "sure" if same > .97 and inside > .75 else "likely" if same > .9 and inside > .55 else "not sure"
    # what lies on one side only and is thicker than the slip of the axis
    k = 3 + 2 * int(.006 * mid)
    lone = cv2.morphologyEx(((M > .5) & (_flip(M, angle, off * mid, mid) < .5)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    count, label, stats, _ = cv2.connectedComponentsWithStats(lone)
    breaks, joint = [], 0.
    for i in range(1, count):
        share = stats[i, 4] / max(1, (M > .5).sum())
        if share > .004:
            l, t, w, h = (stats[i, :4] * side / mid)
            piece = (label == i).astype(np.uint8)
            rim = cv2.dilate(piece, np.ones((3, 3), np.uint8)) - piece
            joint = max(joint, float(rim[(M > .5) & (cv2.dilate(lone, np.ones((3, 3), np.uint8)) > 0)].sum() / rim.sum()))
            breaks.append({"box": [round(float(v)) for v in (ox + l, oy + t, ox + l + w, oy + t + h)], "share": round(float(share), 3)})
    breaks.sort(key=lambda r: -r["share"])
    # one part that breaks an otherwise exact axis does not make the axis unsure, if it stands out from the rest. A wedge along
    # a whole side is no part: the side itself runs another way
    clean = _overlap(M * (1 - lone), _flip(M, angle, off * mid, mid) * (1 - _flip(lone.astype(np.float32), angle, off * mid, mid)))
    if breaks and len(breaks) <= 2 and joint < .3 and clean > .965 and inside > .8 and same > .75:
        word = "sure"
    return {"sure": word, "same": round(same, 3), "inside": round(inside, 2), "line": ends, "angle": round(float((angle + 90) % 180 - 90), 1), "breaks": breaks[:8]}

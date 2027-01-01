"""Edges of a picture to a fraction of a pixel, and the smooth curves they form."""
import cv2
import numpy as np

from depth_map import eight_bit

cv2.setNumThreads(1)


def load(path, cutout=None):
    """(colour picture 0..255 as float, mask or None). What is transparent becomes a flat grey, so only real edges count."""
    from PIL import Image
    with Image.open(path) as im:
        rgba = np.asarray(eight_bit(im).convert("RGBA"), np.float32)
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    if cutout:
        with Image.open(cutout) as im:
            im = eight_bit(im)
            other = np.asarray(im.convert("RGBA"))[..., 3].astype(np.float32)
            grey = np.asarray(im.convert("L"))
        if other.min() > 250:
            other = np.where(grey > 127, 255, 0).astype(np.float32)
        if other.shape != alpha.shape:
            raise ValueError(f"the cutout is {other.shape[1]} x {other.shape[0]} pixels, the picture {alpha.shape[1]} x {alpha.shape[0]}")
        alpha = np.minimum(alpha, other)
    if alpha.min() > 250:
        return rgb, None
    cover = alpha[..., None] / 255
    seen = rgb[alpha > 127]
    ground = 235. if not len(seen) or seen.mean() < 128 else 20.
    return rgb * cover + ground * (1 - cover), alpha > 127


def noise(rgb):
    """Spread of the finest grain in grey levels."""
    grey = rgb.mean(2)
    fine = grey - cv2.GaussianBlur(grey, (0, 0), 1)
    return float(1.4826 * np.median(np.abs(fine - np.median(fine))) / .8)


def find(rgb, sigma=1.2, low=None, high=None):
    """Edge points: {"xy": (n, 2) with pixel centres at whole numbers, "normal": (n, 2) unit, towards the lighter side,
    "strength": (n,), "chain": label image, "at": label image of point numbers or -1}."""
    smooth = cv2.GaussianBlur(rgb, (0, 0), sigma)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8
    total = dx.sum(2) ** 2 + dy.sum(2) ** 2
    best = (dx**2 + dy**2).argmax(2)[..., None]
    gx, gy = np.take_along_axis(dx, best, 2)[..., 0], np.take_along_axis(dy, best, 2)[..., 0]
    grey = total > 4 * (gx**2 + gy**2)          # the channels agree: their mean is less noisy than one of them
    gx, gy = np.where(grey, dx.mean(2), gx), np.where(grey, dy.mean(2), gy)
    size = np.hypot(gx, gy)
    if high is None:
        grain = noise(rgb)
        high = max(2.2, 1.6 * grain / sigma)
    low = .45 * high if low is None else low
    h, w = size.shape
    ux, uy = gx / (size + 1e-9), gy / (size + 1e-9)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ahead = cv2.remap(size, xx + ux, yy + uy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    behind = cv2.remap(size, xx - ux, yy - uy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    peak = (size >= ahead) & (size > behind) & (size > low)
    peak[[0, -1]] = peak[:, [0, -1]] = False
    count, label = cv2.connectedComponents(peak.astype(np.uint8), connectivity=8)
    top = np.zeros(count)
    np.maximum.at(top, label.ravel(), size.ravel())
    keep = top > high
    keep[0] = False
    peak &= keep[label]
    y, x = np.nonzero(peak)
    a, b, c = behind[y, x], size[y, x], ahead[y, x]
    bend = a - 2 * b + c
    shift = np.clip(np.where(bend < -1e-6, .5 * (a - c) / np.where(bend < -1e-6, bend, 1), 0), -.6, .6)
    normal = np.stack((ux[y, x], uy[y, x]), 1).astype(float)
    at = np.full((h, w), -1, np.int32)
    at[y, x] = np.arange(len(x))
    return {"xy": np.stack((x, y), 1) + shift[:, None] * normal, "normal": normal, "strength": b.astype(float), "at": at, "shape": (h, w)}


def chains(e, least=12):
    """Edge points in the order one walks along them, broken where edges meet or turn sharply."""
    at, xy, normal = e["at"], e["xy"], e["normal"]
    h, w = at.shape
    y, x = np.nonzero(at >= 0)
    around = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, -1), (-1, 1)]
    ahead, back = np.full(len(x), -1), np.full(len(x), -1)
    # Each point looks along its own tangent, both ways, for the neighbour that continues it best.
    tangent = np.stack((-normal[:, 1], normal[:, 0]), 1)
    score = np.full((2, len(x)), .3)
    for dy, dx in around:
        ny, nx = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
        n = at[ny, nx]
        ok = n >= 0
        step = np.array([dx, dy]) / np.hypot(dx, dy)
        turn = (normal * normal[n]).sum(1)
        for side, sign in enumerate((1, -1)):
            value = np.where(ok & (turn > .8), sign * (tangent @ step) * .7 + turn * .3 - .02 * (abs(dx) + abs(dy)), 0)
            better = value > score[side]
            score[side][better] = value[better]
            (ahead if side == 0 else back)[better] = n[better]
    good = (ahead >= 0) & (back[ahead] == np.arange(len(x)))
    ahead = np.where(good, ahead, -1)
    first = np.ones(len(x), bool)
    first[ahead[good]] = False
    seen, out = np.zeros(len(x), bool), []
    for starts in (np.flatnonzero(first), np.arange(len(x))):
        for i in starts:
            if seen[i]:
                continue
            row = []
            while i >= 0 and not seen[i]:
                seen[i] = True
                row.append(i)
                i = ahead[i]
            if len(row) >= least:
                out.append(np.array(row))
    return out


def smooth_arcs(e, rows, least=18):
    """Pieces of the chains that bend steadily one way: (point numbers, angle turned in radians, signed)."""
    out = []
    for row in rows:
        p = e["xy"][row]
        n = len(p)
        if n < least:
            continue
        k = max(2, min(8, n // 6))
        kernel = np.hanning(2 * k + 3)[1:-1]
        kernel /= kernel.sum()
        pad = np.concatenate([2 * p[0] - p[k:0:-1], p, 2 * p[-1] - p[-2:-k - 2:-1]])
        q = np.stack([np.convolve(pad[:, i], kernel, "valid") for i in (0, 1)], 1)
        d = q[np.minimum(np.arange(n) + k, n - 1)] - q[np.maximum(np.arange(n) - k, 0)]
        way = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        # corners
        jump = np.abs(way[np.minimum(np.arange(n) + k, n - 1)] - way[np.maximum(np.arange(n) - k, 0)])
        limit = max(.45, 12 * 2 * k / n)
        cuts = [0]
        for i in np.flatnonzero(jump > limit):
            if i - cuts[-1] > k:
                cuts.append(int(i))
        cuts.append(n)
        for a, b in zip(cuts, cuts[1:]):
            out += _one_way(row, way, a, b, least)
    return out


def _one_way(row, way, a, b, least):
    """Split where the bend changes sign: farthest point from the straight line in the plot of direction over length."""
    if b - a < least:
        return []
    part = way[a:b]
    up, down = np.maximum.accumulate(part) - part, part - np.minimum.accumulate(part)
    slack = .07
    if up.max() < slack or down.max() < slack:
        return [(row[a:b], float(part[-1] - part[0]))]
    i = int(part.argmax()) if 4 < part.argmax() < len(part) - 5 else int(part.argmin())
    if not 4 < i < len(part) - 5:
        i = len(part) // 2
    return _one_way(row, way, a, a + i, least) + _one_way(row, way, a + i, b, least)

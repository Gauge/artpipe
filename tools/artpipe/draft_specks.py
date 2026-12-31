"""Small dark specks in the place that a removal freed: found, numbered by the caller of this module, and filled from beside.

Measured only: a spot of a few pixels, clearly darker than everything round it, with no second one like it near by. Gravel, leaves
and cloth have many such spots, so theirs are no specks."""

LEAST, MOST = 3, 100        # pixels; from MOST on a place has a number of its own as a thing
DARKER = 40                 # levels below the darkest tenth of what lies round it
FEW, ROUND = 2, .25         # as many like it within this share of the short side are the ground's own


def find(rgb, free):
    """[{"box", "pixels", "mask" (H, W)}] of the specks of `rgb` that lie within `free`, bool (H, W)."""
    import cv2 as cv
    import numpy as np

    if not free.any():
        return []
    ys, xs = np.nonzero(free)
    h, w = free.shape
    pad = max(24, round(ROUND * min(h, w)))
    y0, y1, x0, x1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1), max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    grey = cv.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv.COLOR_RGB2GRAY)
    hat = cv.morphologyEx(grey, cv.MORPH_BLACKHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15)))
    count, ids, stats, _ = cv.connectedComponentsWithStats((hat > DARKER // 2).astype(np.uint8), connectivity=8)
    spots = []
    for k in range(1, count):
        x, y, bw, bh, pixels = stats[k].tolist()
        if not LEAST <= pixels <= MOST or max(bw, bh) > 15:
            continue
        cut = np.s_[max(0, y - 6):y + bh + 6, max(0, x - 6):x + bw + 6]
        own = ids[cut] == k
        ring = (cv.dilate(own.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (cv.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
        if ring.any() and np.percentile(grey[cut][ring], 10) - np.percentile(grey[cut][own], 25) >= DARKER:
            spots.append((k, x, y, bw, bh, pixels))
    out = []
    for k, x, y, bw, bh, pixels in spots:
        beside = sum(abs(x - one[1]) <= pad and abs(y - one[2]) <= pad for one in spots) - 1
        held = np.zeros((h, w), bool)
        held[y0:y1, x0:x1] = ids == k
        if beside < FEW and np.count_nonzero(held & free) * 2 > pixels:
            out.append({"box": [int(x0 + x), int(y0 + y), int(x0 + x + bw), int(y0 + y + bh)], "pixels": pixels, "mask": held})
    return out


def area(mask, within):
    """bool (H, W): a speck with its soft edge, as far as it lies `within`."""
    import cv2 as cv
    import numpy as np

    return (cv.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & within


def fill(rgb, mask, within):
    """(`rgb` with `mask` and its soft edge painted over from what lies beside it, the pixels painted). Nothing changes but `within`."""
    import cv2 as cv
    import numpy as np

    wide = cv.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    own = area(mask, within)
    return np.where(own[..., None], cv.inpaint(np.ascontiguousarray(rgb), wide, 3, cv.INPAINT_TELEA), rgb), own

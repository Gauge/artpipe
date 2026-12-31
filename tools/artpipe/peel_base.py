"""The last touches on the bald grey figure of peel.py: feet, back, throat, wrists and waist, by one rule for every figure."""
import cv2
import numpy as np
from scipy import ndimage as nd

CLOSE = .014      # shares of the height: a cloth further from the back than this hangs loose and tells nothing of it
MOST = .024       # the back is moved by no more than this
GREY = .06       # as on the stages: a good one has .046, a bad one .088
ENCLOSED = .6    # so much of its rim makes a gap in the hand part of it
LEAST = .003      # the thinnest cloth
FOOT = .075       # a foot with its instep stands this high above the ground; what is above stays


def blur(a, s):
    return cv2.GaussianBlur(a.astype("float32"), (0, 0), s)


def near(m, r):
    return nd.distance_transform_edt(~m) <= r if m.any() else m.copy()


def tall(m):
    rows = np.flatnonzero(m.any(1))
    return rows[0], len(rows)


def reform(pic, old, new, zone, ground, grey):
    """the grey body gets the outline new instead of old within the zone: its light runs on, its fine dark outline follows"""
    new = np.where(zone, new, old)
    moved = new != old
    if not moved.any():
        return pic, old
    work = near(moved, 5) & grey | moved & new                       # the old outline goes, also where it is inside now
    known = grey & old & new & ~near(moved, 5) & ~near(~old, 3)
    if known.sum() < 50:
        return pic, old
    far, (iy, ix) = nd.distance_transform_edt(~known, return_indices=True)
    calm = blur(pic * known[..., None], 4) / np.maximum(blur(known, 4), 1e-3)[..., None]
    body = blur(calm[iy, ix], 2)
    rim = (.8 * np.clip(1 - nd.distance_transform_edt(new) / 2.6, 0, 1))[..., None]
    t = (np.maximum(np.clip(blur(near(work, 1), 1.5), 0, 1), work) * (work | grey) * new)[..., None]
    out = pic * (1 - t) + (body * (1 - rim) + np.float32((34, 36, 42)) * rim) * t
    gone = near(moved & ~new, 1.5) & ~new & ~near(old & new & ~grey, 0)
    return np.where(gone[..., None], ground, out), new


def feet(m, grey):
    """a foot that shoes had hidden is one closed smooth form, without toes"""
    top, h = tall(m)
    low = np.arange(len(m))[:, None] > top + h * (1 - FOOT * 1.25)
    part = m & grey & low
    if not part.any():
        return m, part
    r = max(2, round(.012 * h))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    pad = lambda v: np.pad(v, 3 * r)
    out = m & ~part
    lb, k = nd.label(part)
    for i in range(1, k + 1):                                        # each on its own: two feet never grow together
        one = lb == i
        if one.sum() < (.008 * h) ** 2:
            continue
        shut = nd.binary_fill_holes(cv2.morphologyEx(pad(one).astype("uint8"), cv2.MORPH_CLOSE, disc) > 0)
        xs = np.flatnonzero(shut.any(0))
        for end in (slice(xs[0], xs[0] + len(xs) // 3), slice(xs[-1] + 1 - len(xs) // 3, xs[-1] + 1)):      # small notches between toes; a gap between two feet stays
            tip = np.zeros_like(shut)
            tip[:, end] = shut[:, end]
            points = cv2.convexHull(np.argwhere(tip)[:, ::-1].astype("int32"))
            full = cv2.fillConvexPoly(np.zeros(shut.shape, "uint8"), points, 1) > 0
            if full.sum() < 1.12 * tip.sum():
                shut |= full
        even = blur(shut, .55 * r) > .5
        even = cv2.morphologyEx(even.astype("uint8"), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r + 1, r + 1))) > 0
        out |= even[3 * r:-3 * r, 3 * r:-3 * r]
    out[len(m) - 1:] = m[len(m) - 1:]
    zone = np.arange(len(m))[:, None] > top + h * (1 - FOOT)
    ground = np.flatnonzero(part.any(1))[-1]
    return np.where(zone, out & (np.arange(len(m))[:, None] <= ground), m), zone & near(part, 2 * r)


def whole_hand(hand, found):
    """a hole or a notch that the hand encloses on most sides is hand; found: all that was marked as hand, also a rest of a cuff beside it"""
    out = hand.copy()
    lb, k = nd.label(near(hand, 1))
    for i in range(1, k + 1):
        one = hand & (lb == i)
        if one.sum() >= 400:
            out |= nd.binary_fill_holes(one)
    lb, k = nd.label(found & ~out)
    for i in range(1, k + 1):
        one = lb == i
        ring = near(one, 2) & ~one
        if (ring & hand).sum() > ENCLOSED * ring.sum():
            out |= one
    return out


def edge(m, left):
    """per row the first pixel of the body from this side, nan where there is none"""
    v = m if left else m[:, ::-1]
    x = np.where(v.any(1), np.argmax(v, 1), np.nan)
    return x if left else m.shape[1] - 1 - x


def back_gap(m, cloth, rows, left):
    """how far inside the cloth the back stands on the whole, in pixels. left: the back is on the left"""
    d = (edge(m, left) - edge(cloth, left))[rows[0]:rows[1]] * (1 if left else -1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) > 20 else None


def back(m, cloth, rows, left, gap):
    """the back runs like that of the close cloth over it, one even gap inside: no hump below the neck and no dent"""
    h = tall(m)[1]
    a, b = rows
    if gap is None or gap > CLOSE * h or b - a < .08 * h:
        return m, m & False
    own, over = edge(m, left), edge(cloth, left)
    sign = 1 if left else -1
    up = a
    for up in range(a, max(1, a - int(.06 * h)), -1):                # above the collar as far as the neck stands out of the drawn nape
        if not np.isfinite(own[up] + over[up]) or (own[up] - over[up]) * sign >= -1:
            break
    a = up
    line = np.arange(a, b)
    good = np.isfinite(own[a:b]) & np.isfinite(over[a:b])
    if good.mean() < .9:
        return m, m & False
    own, over = (np.interp(line, line[good], v[a:b][good]) for v in (own, over))
    move = nd.median_filter(over, max(3, round(.012 * h)) | 1, mode="nearest") + sign * max(gap, LEAST * h) - own
    move = nd.gaussian_filter1d(np.clip(move, -MOST * h, MOST * h), .012 * h, mode="nearest")
    move *= np.clip((line - a) / (.012 * h), 0, 1)
    end = np.clip((b - 1 - line) / (.12 * h), 0, 1)
    want = own + move * end * end * (3 - 2 * end)
    xx = np.arange(m.shape[1])
    out, zone = m.copy(), m & False
    for y, x, o in zip(line, want, own):
        l, r = sorted((x, o))
        band = (xx >= np.floor(l) - 1) & (xx <= np.ceil(r) + 1)
        out[y, band] = (xx >= round(x) if left else xx <= round(x))[band]
        zone[y, band] = True
    return out, zone


def throat(m, skin, line, left):
    """below the collar line the front runs from the throat to the chest in one line, not down a tube first and then out.
    skin: a jaw that hangs lower stays. left: he looks to the left"""
    h = tall(m)[1]
    x = edge(m & ~skin, left)
    sign = 1 if left else -1
    a, b = line, line + int(.075 * h)
    part = x[a:b] * sign
    if not np.isfinite(part).all():
        return m, m & False
    want = np.maximum.accumulate(part[::-1])[::-1]                   # from below upwards never further forward
    t = np.linspace(0, 1, b - a)
    hull = part.copy()
    pts = []
    for i, v in enumerate(want):                                     # the straightest line that does not cut into the body
        while len(pts) > 1 and (pts[-1][1] - pts[-2][1]) * (i - pts[-2][0]) >= (v - pts[-2][1]) * (pts[-1][0] - pts[-2][0]):
            pts.pop()
        pts.append((i, v))
    hull = np.interp(np.arange(b - a), *zip(*pts))
    mix = nd.gaussian_filter1d(np.minimum(hull, want), .006 * h, mode="nearest")
    want = mix * (1 - t ** 4) + part * t ** 4
    xx = np.arange(m.shape[1])
    out, zone = m.copy(), m & False
    for y, w, o in zip(range(a, b), want * sign, part * sign):
        l, r = sorted((w, o))
        band = (xx >= np.floor(l) - 1) & (xx <= np.ceil(r) + 1)
        out[y, band] = (xx >= round(w) if left else xx <= round(w))[band]
        zone[y, band] = True
    return out | skin & m, zone & ~skin


def nape(m, line, left):
    """a nib at the nape, between skull and collar line, goes; a nape without one stays as it is. left: the back is on the left"""
    h = tall(m)[1]
    a, b = max(0, line - int(.075 * h)), line
    own = edge(m, left)[a:b]
    if b - a < 20 or not np.isfinite(own).all():
        return m, m & False
    calm = nd.median_filter(own, max(3, round(.02 * h)) | 1, mode="nearest")      # a curve passes it as it is, a short bump does not
    t = np.clip(np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / (.01 * h), 0, 1)
    nib = nd.binary_dilation(np.abs(calm - own) * t >= 1.5, iterations=max(2, round(.01 * h)))
    want = own + (nd.gaussian_filter1d(calm, .005 * h, mode="nearest") - own) * t
    xx = np.arange(m.shape[1])
    out, zone = m.copy(), m & False
    for y, w, o in zip(np.arange(a, b)[nib], want[nib], own[nib]):
        band = (xx >= min(w, o) - 3) & (xx <= max(w, o) + 3)
        out[y, band] = ((xx >= round(w) if left else xx <= round(w)) & (m[y] | (xx >= min(w, o) - 1) & (xx <= max(w, o) + 1)))[band]
        zone[y, band] = True
    return out, zone


def reskin(pic, new, zone, ground, skin):
    """the bare head gets the outline new within the zone: what is new or grey at its edge takes the skin beside it"""
    p = near(zone, 1)
    known = skin & new & ~near(~new, 3)
    if not known.any():
        return pic
    iy, ix = nd.distance_transform_edt(~known, return_distances=False, return_indices=True)
    calm = blur(pic * known[..., None], 2) / np.maximum(blur(known, 2), 1e-3)[..., None]
    dull = new & ~skin & near(~new, 4) & near(known, 4) & p
    out = np.where(dull[..., None], calm[iy, ix], pic)
    return np.where((p & ~new)[..., None], ground, out)


def lumps(m, trunk, hand, grey):
    """small grey pieces beside the trunk that lead to no hand and hang on no shoulder"""
    top, h = tall(m)
    beside = m & grey & ~near(trunk, 1.5) & ~near(hand, 1)
    beside[:top + int(.2 * h)] = False
    beside[top + int(.85 * h):] = False
    lb, k = nd.label(beside)
    out = m & False
    arm = near(hand, 6)
    for i, box in enumerate(nd.find_objects(lb), 1):
        one = lb == i
        if one.sum() < 12 or (one & arm).any() or box[0].start <= top + int(.2 * h) or one.sum() > .01 * m.sum():
            continue
        out |= one
    return out


def hands_wrong(hand, stub):
    """what is wrong with the hands of the finished figure from the front or from behind. stub: how much of a grey hand shows beside a drawn one"""
    lb, k = nd.label(near(hand, 1))
    size = np.bincount(lb[hand], minlength=k + 1)[1:] if k else np.zeros(0)
    many = int((size > .3 * size.max()).sum()) if k and size.max() >= 400 else 0
    return ["a grey hand of the dummy shows beside the drawn one"] * (stub > GREY) + [f"{many} hands show"] * (many > 2)

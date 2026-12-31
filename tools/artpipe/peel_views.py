"""What one stage of peel.py cannot see of itself: whether its views agree, whether a hand shows twice, whether bits of the removed cloth stick to the grey body."""
import cv2
import numpy as np
from scipy import ndimage as nd

from mask_distance import near


def lab(pic):
    return cv2.cvtColor((np.clip(pic, 0, 255) / 255).astype("float32"), cv2.COLOR_RGB2LAB)


def tall(m):
    rows = np.flatnonzero(m.any(1))
    return rows[0], rows[-1] + 1 - rows[0]


def mirrored(m, whole, onto):
    """the mask m of a figure `whole` as the opposite view shows it, laid on the figure `onto`: same crown, same soles, same middle"""
    (y0, h), (y1, k) = tall(whole), tall(onto)
    mid = lambda f, y, n: np.median(np.nonzero(f[y:y + n // 8])[1])      # the head stands still, hems and hands do not
    s = k / h
    move = np.float32([[-s, 0, mid(onto, y1, k) + s * mid(whole, y0, h)], [0, s, y1 - s * y0]])
    return cv2.warpAffine(m.astype("uint8"), move, m.shape[::-1], flags=cv2.INTER_NEAREST) > 0


def missing(whole, body, other, body_other, but=None):
    """(share of the figure, where in the other view) of what stands beside the body in this view while the opposite view shows empty ground there.
    From before and behind the outline is the same picture mirrored: cloth that hangs behind the legs is seen from both sides. but: hands and the like"""
    h, k = tall(whole)[1], tall(other)[1]
    free = whole & ~near(body, .004 * h)
    if but is not None:
        free &= ~near(but, .02 * h)
    gone = mirrored(free, whole, other) & ~near(other | body_other, .006 * k)
    gone = nd.binary_opening(gone, iterations=max(1, round(.002 * k)))
    return gone.sum() / other.sum(), gone


def stub(pic, hand, trunk, ground):
    """share of a drawn hand that shows beside it as grey: the dummy's own hand, which no arm explains"""
    p = lab(pic)
    grey = (np.hypot(p[..., 1], p[..., 2]) < 6) & (np.abs(p - lab(ground)).max(-1) > 8) & ~hand
    lb, k = nd.label(near(hand, 1))
    best, yx = 0, np.stack(np.mgrid[:hand.shape[0], :hand.shape[1]], -1).astype("float32")
    for i in range(1, k + 1):
        one = hand & (lb == i)
        if one.sum() < 400:
            continue
        at = np.argwhere(one).astype("float32")
        axis = np.linalg.eigh(np.cov((at - at.mean(0)).T))[1][:, -1].astype("float32")
        axis = axis if axis[0] > 0 else -axis
        ends = np.percentile(at @ axis, (2, 98))
        long = np.ptp(ends)
        beside = near(one, .5 * long) & ~near(one, 2) & (yx @ axis > ends[0] + .04 * long) & ~near(trunk, 4)      # below the wrist
        best = max(best, nd.binary_opening(beside & grey).sum() / one.sum())
    return float(best)


HIDDEN = .9      # so much of a hand must have lain under a removed piece


def drift(new, there, was, here):
    """how far cloth drawn anew lies from the same cloth where it was seen before, in Lab colours with half the lightness: light differs with the shape, the hue does not.
    Good drawings of three figures reach 20, a red cardigan that came out brown 24, a dark collar that came out bright red 30"""
    there, here = (nd.binary_erosion(m, iterations=2) for m in (there, here))
    if min(there.sum(), here.sum()) < 150:
        return 0.
    return float(np.linalg.norm((np.median(new[there], 0) - np.median(was[here], 0)) * (.5, 1, 1)))


def second(hand, first, under=None):
    """share of the hands of a side view that the dressed sheet does not show, while it does show one there: the far hand was made up.
    first: the hands on the sheet. Where the sheet hides both, cloth may well uncover them, and this says nothing.
    under: what the pieces taken off so far had covered. One hand that lay wholly under them was hidden there and may come out"""
    if first.sum() < 400:
        return 0.
    lb, k = nd.label(near(hand, 1))
    kept = near(first, 6)
    new = [one for i in range(1, k + 1) if (one := hand & (lb == i)).sum() >= 400 and not (one & kept).any()]
    if under is not None and len(new) == 1 and (new[0] & near(under, 3)).sum() >= HIDDEN * new[0].sum():
        return 0.
    made_up = sum(one.sum() for one in new)
    return float(made_up / max(1, hand.sum()))


def rests(before, after, off, body, whole, but, ground):
    """share of the figure where bits in the colour of the removed cloth stand beside the grey body. Grey cloth cannot be told from the body: None"""
    was, now = lab(before), lab(after)
    core = nd.binary_erosion(off, iterations=3)
    if core.sum() < 300:
        return None
    tone = np.median(was[core], 0)
    if np.hypot(*tone[1:]) < 8:
        return None
    like = (np.hypot(*np.moveaxis(now[..., 1:] - tone[1:], -1, 0)) < 8) & (np.abs(now - lab(ground)).max(-1) > 9)
    like &= near(off, 25) & ~near(but, 4) & ~nd.binary_erosion(body, iterations=3)
    return float(nd.binary_opening(like).sum() / whole.sum())


ROOM = .0055      # least hair above the skull, share of the height: about 10 mm
UP = np.arange(-180, 180)      # degrees from straight up, to the right


def skulls(views):
    """{view: (middle of the skull x, y, how far the drawn skull reaches in each direction, what is kept of that)} of {view: (bald figure, hair of the sheet)}.
    A drawing without hair keeps the outline of the hair, so the skull comes out as large as skull and hair together. It is drawn in by one amount,
    round and the same in all views; a knot of hair says nothing about it. {} when the hair stands high enough above the skull."""
    out, short = {}, []
    for a, (figure, hair) in views.items():
        y0, h = tall(figure)
        cy = int(y0 + .075 * h)
        cx = float(np.mean(np.flatnonzero(figure[cy])[[0, -1]]))
        q, t = np.arange(4, .13 * h)[:, None], np.radians(UP)
        x, y = (v.round().astype(int) for v in (cx + q * np.sin(t), cy - q * np.cos(t)))
        there = (x >= 0) & (y >= 0) & (x < figure.shape[1]) & (y < figure.shape[0])
        far = lambda m: ((there & m[np.where(there, y, 0), np.where(there, x, 0)]) * q).max(0).astype(float)
        bald, worn = far(figure), far(hair)
        over = ((worn - bald) / h)[(np.abs(UP) <= 45) & (worn > .85 * bald)]
        short.extend(ROOM - over[over < 3 * ROOM])
        out[a] = [cx, cy, nd.gaussian_filter1d(bald, 3, mode="wrap"), h]
    less = float(np.clip(np.median(short), 0, 2 * ROOM)) if len(short) > 45 else 0
    w = np.clip((100 - np.abs(UP)) / 65, 0, 1)
    w = w * w * (3 - 2 * w)      # brow, ears and nape stay
    return {a: (cx, cy, bald, 1 - less * h * w / np.maximum(bald, 1)) for a, (cx, cy, bald, h) in out.items()} if less > .1 * ROOM else {}


def lowered(pic, skull, at=(0, 0), scale=1.):
    """the picture with its skull drawn in as skulls() says. at, scale: where in the whole picture this one lies, when it is an enlarged part"""
    cx, cy, bald, keep = skull
    yy, xx = np.mgrid[:pic.shape[0], :pic.shape[1]].astype("float32")
    dx, dy = (xx + .5) / scale - .5 + at[0] - cx, (yy + .5) / scale - .5 + at[1] - cy
    r, t = np.hypot(dx, dy), np.degrees(np.arctan2(dx, -dy))
    k, b = (np.interp(t, UP, v, period=360) for v in (keep, bald))
    u = r / np.maximum(k * b, 1)
    w = np.clip((u - .5) / .5, 0, 1) * np.clip((1.6 - u) / .5, 0, 1)
    more = 1 + (1 / k - 1) * w * w * (3 - 2 * w)
    where = lambda d, c, o: ((c + d * more - o + .5) * scale - .5).astype("float32")
    return cv2.remap(pic.astype("float32"), where(dx, cx, at[0]), where(dy, cy, at[1]), cv2.INTER_CUBIC if pic.ndim == 3 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


MOST = dict(missing=.005, stub=.06, rests=.0026, second=.1, drift=22)      # most on the good stages of three figures: .0046, .046, .0021; on the ones sent back: .0094, .088, .0031

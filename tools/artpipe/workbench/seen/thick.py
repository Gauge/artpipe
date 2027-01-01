"""How thick a thin part is along its length: masts, spokes, staffs, wires, limbs of a frame."""
import cv2
import numpy as np


def measure(rgb, first, last, guess=None, stations=12, mask=None):
    """Widths across the line from `first` to `last` (the middle of the part at both ends), or None.
    {"at": shares of the length, "width": pixels, "error": pixels, "sure"}. With `guess` (pixels) edges far from it are left alone."""
    p, q = np.asarray(first, float), np.asarray(last, float)
    length = np.hypot(*(q - p))
    if length < 20:
        raise ValueError("the two ends lie too close together")
    d = (q - p) / length
    n = np.array([-d[1], d[0]])
    reach = 1.25 * guess if guess else max(14., .22 * length)
    fine = 4
    off = np.arange(-reach, reach + 1e-6, 1 / fine)
    along = np.linspace(0, 1, int(np.clip(length / 1.5, 40, 600)))
    x = p[0] + d[0] * length * along[:, None] + n[0] * off
    y = p[1] + d[1] * length * along[:, None] + n[1] * off
    strip = cv2.remap(rgb.astype(np.float32), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    strip = strip.reshape(len(along), len(off), -1)
    if mask is not None:
        m = cv2.remap(mask.astype(np.float32) * 255, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
        strip = np.concatenate((strip, np.repeat(m[..., None], 2, 2)), 2)
    strip = cv2.GaussianBlur(strip, (0, 0), sigmaX=1.1 * fine, sigmaY=max(1.2, len(along) / stations / 10)).reshape(len(along), len(off), -1)
    rise = np.gradient(strip, axis=1)
    slope = np.sqrt((rise**2).sum(2))
    middle = _follow(slope, off, along, guess)
    if middle is None:
        return None
    left, right, bold, other = middle
    ink = [_ink(rise[..., :3].mean(2), off, side) for side in (left, right)]
    outline = 0.
    if min(abs(v) for v in ink) > .3:                      # a drawn outline: the edge of the thing is the middle of the line,
        left, right = left + ink[0], right + ink[1]        # and nobody can say better than about half a line where it lies
        outline = .6 * max(abs(v) for v in ink)
    at = (np.arange(stations) + .5) / stations
    rows = [np.flatnonzero(np.abs(along - a) < .5 / stations) for a in at]
    width = right - left
    value = np.array([np.median(width[r]) for r in rows])
    loose = np.array([1.4826 * np.median(np.abs(width[r] - np.median(width[r]))) for r in rows])
    error = np.hypot(.55, 1.6 * loose / np.sqrt(np.maximum(1, [len(r) / 8 for r in rows])))
    # an uneven hand shows in how the stations jump from one to the next
    jump = 1.4826 * float(np.median(np.abs(value[:-2] - 2 * value[1:-1] + value[2:]))) / 2.45
    # and in how each side swings about its own smooth run
    swing = max(1.4826 * float(np.median(np.abs(k - np.polyval(np.polyfit(along, k, 2), along)))) for k in (left, right))
    floor = float(np.sqrt(outline**2 + (1.5 * jump) ** 2 + (1.5 * swing) ** 2))
    error = np.hypot(error, floor)
    # one odd station is a crossing part or a hidden stretch: compare each with a smooth run through the others
    line = np.poly1d(_robust(at, value, 1))
    odd = np.abs(value - line(at)) > np.maximum(2., .2 * np.abs(line(at)))
    weak = np.array([np.median(bold[r]) for r in rows]) < 2.5
    words = ["not sure" if o or w else "sure" if e / v < .03 else "likely" if e / v < .09 else "not sure" for v, e, o, w in zip(value, error, odd, weak)]
    slant = np.arctan(np.median(np.gradient((left + right) / 2, along * length)))
    fit = np.poly1d(_robust(at[~odd], value[~odd], 1)) if (~odd).sum() >= 4 else line
    off_line = float(np.std((value - fit(at))[~odd])) if (~odd).sum() >= 4 else 9.
    err = np.sqrt(.5**2 + off_line**2 + floor**2)
    ends = [float(fit(0)), float(fit(1))]
    whole = "sure" if odd.sum() <= 2 and not weak.any() and err / max(1, min(ends)) < .03 else "likely" if odd.sum() <= 4 and weak.mean() < .4 and err / max(1, min(ends)) < .1 else "not sure"
    if guess and not .8 * guess < float(np.median(value)) < 1.25 * guess:      # the edges found are not those the caller sees
        other = sorted({*other, round(float(guess), 1)})
    if other:                                              # two pairs of edges fit the line: the caller has to say which one is meant
        words, whole = ["not sure"] * len(words), "not sure"
    return {"or": other, "at": at.round(3).tolist(), "width": (value * np.cos(slant)).round(2).tolist(), "error": error.round(2).tolist(), "sure": words,
            "ends": [round(v * float(np.cos(slant)), 2) for v in ends], "ends_error": round(float(err), 2), "ends_sure": whole,
            "sides": np.stack((left, right), 1)[:: max(1, len(along) // 60)], "along": along[:: max(1, len(along) // 60)], "n": n, "d": d, "length": float(length), "start": p}


def _ink(rise, off, side, wide=6.):
    """Half the way to the other edge of a thin line that runs along `side`, 0 when there is none."""
    move = np.arange(-wide, wide + .01, off[1] - off[0])
    rows = np.arange(len(side))[:, None]
    at = np.clip(np.searchsorted(off, side[:, None] + move), 0, len(off) - 1)
    run = np.median(rise[rows, at], 0)
    here = run[len(run) // 2 - 1: len(run) // 2 + 2]
    here = here[np.abs(here).argmax()]
    back = np.where(np.sign(run) == -np.sign(here), np.abs(run), 0)
    k = int(back.argmax())
    return float(move[k] / 2) if back[k] > .55 * abs(here) else 0.


def _robust(x, y, order):
    c = np.polyfit(x, y, order)
    for _ in range(11):
        r = y - np.polyval(c, x)
        s = max(.3, 1.4826 * np.median(np.abs(r)))
        w = 1 / (1 + (r / (2 * s)) ** 2) ** 2
        c = np.polyfit(x, y, order, w=np.sqrt(w))
    return c


def _follow(slope, off, along, guess):
    """The two edges of the part from end to end: the steadiest strong pair, one on each side of its middle line."""
    zero = len(off) // 2
    n = len(along)
    total = np.sort(slope, 0)[n // 4: 3 * n // 4].mean(0)              # what runs along the part, not across it
    best, ways = None, []
    peaks = [i for i in range(2, len(off) - 2) if total[i] >= total[i - 1] and total[i] > total[i + 1] and total[i] > .12 * total.max() and total[i] > .15]
    for i in peaks:
        for j in peaks:
            w = off[j] - off[i]
            mid = (off[i] + off[j]) / 2
            if off[i] >= .5 or off[j] <= -.5 or w < 1.5 or abs(mid) > .18 * w + 2 or guess and not .6 * guess < w < 1.5 * guess:
                continue
            score = min(total[i], total[j]) + .3 * max(total[i], total[j]) - .25 * total.max() * abs(mid) / max(w, 3)
            if guess:
                score *= np.exp(-.5 * (np.log(w / guess) / .3) ** 2)      # the eye of the caller is good to about a sixth
            ways.append((score, w))
            if best is None or score > best[0]:
                best = (score, i, j)
    if best is None:
        return None
    step = off[1] - off[0]
    wide = off[best[2]] - off[best[1]]
    other = sorted({round(float(w), 1) for s, w in ways if s > .72 * best[0] and abs(w - wide) > max(4, .15 * wide)})
    sides, bold = [], []
    for k in best[1:]:
        reach = max(3, int(.35 * (off[best[2]] - off[best[1]]) / step))
        lo, hi = max(1, k - reach), min(len(off) - 1, k + reach + 1)
        usual = float(np.median(slope[:, lo:hi].max(1)))         # a crossing part is bolder: it must not pull the way to itself
        cost = -np.minimum(slope[:, lo:hi], 1.5 * usual)
        path = _path(cost, stiff=.03 * usual)
        i = path + lo
        a, b, c = slope[np.arange(n), np.maximum(i - 1, 0)], slope[np.arange(n), i], slope[np.arange(n), np.minimum(i + 1, len(off) - 1)]
        bend = a - 2 * b + c
        sides.append(off[i] + step * np.clip(np.where(bend < -1e-6, .5 * (a - c) / np.where(bend < -1e-6, bend, 1), 0), -.5, .5))
        bold.append(b * 4)
    return sides[0], sides[1], np.minimum(*bold), other


def _path(cost, stiff):
    """Cheapest way through the rows that moves at most one step a row."""
    n, m = cost.shape
    total, back = cost[0].copy(), np.zeros((n, m), np.int8)
    for i in range(1, n):
        ways = np.stack((np.r_[np.inf, total[:-1]] + stiff, total, np.r_[total[1:], np.inf] + stiff))
        k = ways.argmin(0)
        back[i] = k - 1
        total = ways[k, np.arange(m)] + cost[i]
    path = np.zeros(n, int)
    path[-1] = int(total.argmin())
    for i in range(n - 1, 0, -1):
        path[i - 1] = path[i] + back[i, path[i]]
    return path

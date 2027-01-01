"""Things that repeat, counted: round a ring that is unrolled first, or along a line between two places."""
import cv2
import numpy as np

from . import rings

TURN = 2048
EVEN = .8                       # the least steady pace of a wave that lost no piece


def _grey(rgb):
    return rgb.astype(np.float32).mean(2) if rgb.ndim == 3 else rgb.astype(np.float32)


def unroll(grey, ell, field=2., answer=0, inner=.12, outer=1.25, rows=None):
    """(strip, radii): the ring laid out flat as if seen face on, one row for each distance from the middle (1 is the ring).
    A slanted ring has two answers for its plane, and its far side shrinks with the lens (`field` in degrees)."""
    h, w = grey.shape
    middle, f = np.array([(w - 1) / 2, (h - 1) / 2]), rings.focal(field, grey.shape)
    normal, centre, radius = rings.pose(ell, f, middle)[answer]
    # start where the long half of the ellipse points, so that both answers turn alike
    long = np.array([np.cos(ell[4]), -np.sin(ell[4]), 0])
    u = long - (long @ normal) * normal
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    rows = rows or int(np.clip(ell[2] * (outer - inner) / 1.5, 40, 320))
    r = np.linspace(inner, outer, rows)
    p = np.arange(TURN) * 2 * np.pi / TURN
    q = centre + radius * r[:, None, None] * (np.cos(p)[:, None] * u + np.sin(p)[:, None] * v)
    x, y = middle[0] + f * q[..., 0] / -q[..., 2], middle[1] - f * q[..., 1] / -q[..., 2]
    return cv2.remap(grey, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), r


def _wind(f, low, high):
    """How often the wave between two counts goes round, how much of the way it is really there, and how even its pace is (1 is even)."""
    k = np.arange(f.shape[-1])
    keep = np.exp(-.5 * ((np.log(np.maximum(k, .5)) - np.log((low * high) ** .5)) / (np.log(high / low) / 2.2)) ** 2) * (k > 0)
    wave = np.fft.ifft(np.concatenate((f * keep * 2, np.zeros((*f.shape[:-1], TURN - f.shape[-1]))), -1), axis=-1)
    size = np.abs(wave)
    step = np.angle(wave * np.conj(np.roll(wave, 1, -1)))
    there = (size > .3 * np.median(size, -1, keepdims=True)).mean(-1)
    # each piece should take as long as the next. Where gaps turn from light to dark the wave slips by one, and there it all but stands still
    turns = step.sum(-1) / (2 * np.pi)
    wide = np.maximum(3, (TURN / np.maximum(np.abs(turns), 1)).astype(int))
    pace = [np.convolve(np.r_[s, s[:w]], np.ones(w), "valid") / (2 * np.pi) for s, w in zip(step, wide)]
    return turns, there, np.array([min(p.min(), 2 - p.max()) for p in pace])


def round_ring(rgb, ell, between=None, lens=None, most=200):
    """[{"count", "between": (from, to) in ring radii, "sure"}] for whatever repeats round the ring, strongest first.
    The plane and lens under which the ring repeats most evenly are the right ones."""
    grey = _grey(rgb)
    fields = [2., 14., 28., 45., 62.] if lens is None else sorted({max(2., f) for f in (lens[0], sum(lens) / 2, lens[1])})
    best, seen = None, {}
    for k, field in enumerate(fields):
        for answer in ((0,) if k == 0 or ell[3] > .97 * ell[2] else (0, 1)):
            found = _flat_ring(*unroll(grey, ell, field, answer), ell, between, most)
            power = sum(r["strength"] for r in found[:2])
            for r in found[:1]:
                seen[r["count"]] = max(seen.get(r["count"], 0), r["strength"])
            if best is None or power > best[0]:
                best = (power, found)
    out = best[1]
    if out and any(v > .7 * out[0]["strength"] for c, v in seen.items() if c != out[0]["count"]) and out[0]["sure"] == "sure":
        out[0]["sure"] = "likely"
    return out


def _flat_ring(strip, radii, ell, between, most):
    if between is not None:
        use = (radii >= between[0]) & (radii <= between[1])
        if use.sum() < 4:
            raise ValueError("between needs two distances from the middle, 1 is the ring, for example [0.9, 1.1]")
        strip, radii = strip[use], radii[use]
    strip = cv2.GaussianBlur(strip, (0, 0), 1.2, borderType=cv2.BORDER_REPLICATE)
    f = np.fft.rfft(strip - strip.mean(1, keepdims=True), axis=1) / TURN
    power = np.abs(f) ** 2
    whole = power[:, 1:].sum(1) + 4.
    # a count that repeats cannot be finer than the picture shows it: four pixels a piece
    around = np.pi * (ell[2] + ell[3]) * radii
    votes = {}
    for i in range(len(radii)):
        top = int(min(most, around[i] / 4, 700))
        if top < 5:
            continue
        # a view at a slant smears each count over its neighbours
        pool = np.convolve(power[i, :2 * top + 8], [.6, .8, 1, .8, .6], "same")
        order = [n for n in np.argsort(-pool[:top + 1]) if n >= 3][:40]
        peaks = [n for n in order if pool[n] >= pool[max(0, n - 3):n + 4].max() - 1e-12 and pool[n] > .06 * whole[i]][:3]
        for n in peaks:
            n = _ground(pool, n)
            turns, there, even = _wind(f[i:i + 1, :min(4 * n + 8, f.shape[1])], .62 * n, 1.5 * n)
            count = int(round(float(turns[0])))
            if abs(turns[0] - count) < .02 and count >= 3 and abs(count - n) <= max(1, .12 * n):
                votes.setdefault(count, []).append((i, float(there[0]), float(pool[n] / whole[i]), float(even[0])))
    rows = []
    step = radii[1] - radii[0]
    for count, seen in votes.items():
        at = sorted(seen)
        runs, run = [], [at[0]]
        for v in at[1:]:
            if v[0] - run[-1][0] <= 2:
                run.append(v)
            else:
                runs.append(run)
                run = [v]
        runs.append(run)
        run = max(runs, key=len)
        band = len(run) * step
        there, share = np.median([v[1] for v in run]), np.median([v[2] for v in run])
        rows.append({"count": count, "between": (float(radii[run[0][0]]), float(radii[run[-1][0]])), "there": float(there), "share": float(share), "rows": len(run), "even": float(np.median([v[3] for v in run])),
                     "strength": len(run) * share * there})
    rows.sort(key=lambda r: -r["strength"])
    out = []
    for r in rows:
        # neighbours of a true count, its double or its half at the same place are its shadow
        mine = [o for o in out if min(o["between"][1], r["between"][1]) - max(o["between"][0], r["between"][0]) > -.03]
        rival = next((o for o in mine if r["strength"] > .45 * o["strength"]), None)
        if rival:
            rival["rival"] = r["count"]
        if mine:
            continue
        out.append(r)
    for r in out:
        wide = r["between"][1] - r["between"][0]
        few = between is None and r["count"] < 7             # a hub a little off its middle gives threes and fours, crossing rings give fives
        good = not few and r["there"] > .97 and r["even"] > EVEN and r["share"] > .22 and r["rows"] >= 5 and wide > .025 and "rival" not in r
        r["sure"] = "sure" if good and wide * ell[2] > 6 else "likely" if r["there"] > .85 and r["even"] > EVEN - .02 and r["rows"] >= 4 and r["share"] > .12 else "not sure"
    return out


def _ground(pool, n):
    """The base count of a wave whose double or triple is stronger, as with thin spokes or drawn outlines."""
    for d in (4, 3, 2):
        if n % d <= 1 or n % d == d - 1:
            m = int(round(n / d))
            if m >= 3 and pool[m] > .12 * pool[n] and pool[m] >= pool[max(1, m - 3):m + 4].max() - 1e-12 and pool[m] > 6 * np.median(pool[max(1, m - 8):m + 9]):
                return m
    return n


def _by_turns(grey, p, q, m, bend, width):
    """Are the places 0, 2, 4 alike and 1, 3, 5 different from them, seen in a wider strip? Tall things fan out when seen from above or
    below, so the lean of the first and of the last is tried too."""
    length = np.hypot(*(q - p))
    d = (q - p) / length
    n = np.array([-d[1], d[0]])
    k = (np.arange(m + 1)[:, None] + (np.arange(16) + .5) / 16 - .5) / m
    at = k * (1 + bend) / (1 + bend * k)
    grey = cv2.GaussianBlur(grey, (0, 0), 2)
    leans = np.tan(np.radians(np.arange(-30, 31, 6)))
    for wide in (2, 3.5, 6, 9):
        rows = (np.linspace(-.5, .5, 32) * width * wide)[:, None, None]
        best = (0., 1.)
        for one in leans:
            for two in leans:
                run = length * at + rows * (one + (two - one) * at)
                x, y = p[0] + d[0] * run + n[0] * rows, p[1] + d[1] * run + n[1] * rows
                patch = cv2.remap(grey, x.reshape(32, -1).astype(np.float32), y.reshape(32, -1).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                patch = patch.reshape(32, m + 1, 16).transpose(1, 0, 2)
                patch = patch - patch.mean((1, 2), keepdims=True)
                patch /= np.sqrt((patch**2).sum((1, 2), keepdims=True)) + 40.
                after = float(np.median((patch[2:] * patch[:-2]).sum((1, 2))))
                if after > best[0]:
                    best = (after, float(np.median((patch[1:] * patch[:-1]).sum((1, 2)))))
        if best[0] > .4 and best[0] - best[1] > .1:
            return True
    return False


def along(rgb, first, last, width=None, most=80):
    """Count of alike things in a row. The two places are the middle of the first and the middle of the last thing.
    {"count", "sure", "score", "rivals", "places"}. Things that shrink with distance are followed."""
    p, q = np.asarray(first, float), np.asarray(last, float)
    length = np.hypot(*(q - p))
    if length < 24:
        raise ValueError("the two places lie too close together to count between them")
    d = (q - p) / length
    n = np.array([-d[1], d[0]])
    width = width or max(8., .06 * length)
    fine = int(np.clip(length * 1.5, 300, 2400))
    rows = np.linspace(-width / 2, width / 2, int(np.clip(width / 1.5, 7, 41)))
    pad = .6                                               # as a share of the length, so that half a thing beyond the ends is seen
    t = np.linspace(-pad, 1 + pad, int(fine * (1 + 2 * pad)))
    x = p[0] + d[0] * length * t + n[0] * rows[:, None]
    y = p[1] + d[1] * length * t + n[1] * rows[:, None]
    strip = cv2.remap(_grey(rgb), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    strip = cv2.GaussianBlur(strip, (0, 0), 1.)
    best = {}
    cells = 36
    for m in range(1, most):                               # steps from the first to the last
        if length / m < 5:
            break
        for bend in ((0.,) if m < 2 else (0., -.06, .06, -.13, .13, -.21, .21, -.3, .3, -.4, .4, -.52, .52)):
            k = (np.arange(m + 1)[:, None] + (np.arange(cells) + .5) / cells - .5) / m
            at = k * (1 + bend) / (1 + bend * k * 1.) if bend else k          # equal steps in space, seen running away
            if (at < -pad).any() or (at > 1 + pad).any():
                continue
            at = (at + pad) / (1 + 2 * pad) * (strip.shape[1] - 1)
            i = np.clip(at.astype(int), 0, strip.shape[1] - 2)
            f = (at - i).astype(np.float32)
            patch = strip[:, i] * (1 - f) + strip[:, i + 1] * f                # rows x things x cells
            patch = patch.transpose(1, 0, 2)
            patch = patch - patch.mean((1, 2), keepdims=True)
            size = np.sqrt((patch**2).sum((1, 2))) + 40.
            like = (patch[1:] * patch[:-1]).sum((1, 2)) / (size[1:] * size[:-1])
            all_like = patch.sum(0)
            whole = np.array([(c * all_like).sum() / (s * np.sqrt((all_like**2).sum()) + 1e-9) for c, s in zip(patch, size)])
            score = float(.5 * np.mean(like) + .5 * np.mean(whole))
            if m not in best or score > best[m][0]:
                best[m] = (score, bend, float(np.min(whole)), whole)
    top = max(v[0] for v in best.values())
    good = [m for m, v in best.items() if v[0] > max(.45, .86 * top)]
    if not good or max(good) < 2:
        return {"count": None, "sure": "cannot be counted", "score": round(top, 2)}
    m = max(good)
    # a thing and the gap beside it can look alike in a drawing: then half as many fit clearly better
    twice = next((k for k in sorted(good, reverse=True) if k >= 2 and m % k == 0 and m // k in (2, 3) and best[k][0] > best[m][0] + .05), None)
    m = twice or m
    score, bend, worst, _ = best[m]
    rivals = [k + 1 for k in good if k != m and best[k][0] > .95 * score and m % k]
    # a drawn outline does not tell a thing from the gap beside it. Further out the ends of the things show, and there is nothing at the gaps
    half = m // 2 if m % 2 == 0 and m >= 4 and m // 2 in good and _by_turns(_grey(rgb), p, q, m, bend, width) else None
    if half:
        rivals.append(m + 1)
        m = half
        score, bend, worst, _ = best[m]
    k = np.arange(m + 1) / m
    at = k * (1 + bend) / (1 + bend * k)
    word = "sure" if score > .72 and worst > .55 and not rivals and not twice and length / m > 8 else "likely" if score > .55 and worst > .25 and len(rivals) < 2 else "not sure"
    return {"count": m + 1, "sure": word, "score": round(score, 2), "rivals": rivals, "places": (p + d * length * at[:, None]).round(1).tolist()}

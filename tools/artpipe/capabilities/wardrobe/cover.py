"""Which pixel belongs to which thing. Every wording that was searched votes for its thing, every pixel of the figure without face, hair and bare skin gets exactly one owner.

A vote is worth 1 over the size of what the words marked, so a small thing wins over the large one it lies on. Words that mostly mark what others own lose their weight, and the colours
of what a thing is sure to have decide where the words do not."""
import re

import cv2
import numpy as np
import scipy.ndimage as nd

from .plan import BAND

PLACE, HAND = "place", "hand"      # votes that are no wording: a place the vision model named, wherever it is, and the hands for what is worn on them
ROUNDS = 4          # the weight of the words and the colours are worked out anew from what the last round gave
LAST = .2           # a garment also claims what it covers by its kind, with this share of a wording: it gets what nothing else explains
BINS = (6, 10, 10)  # of the colours: light, red to green, yellow to blue
TINT = .5           # power of the colours beside the words
BLUR = .008         # of the height: the colours of a pixel are those around it
NEAR = .03          # of the height: how far a thing reaches into what no word marked
REACH = .06         # of the height: farther than this from every thing a place stays without an owner and is named
CHIN = .14          # of the height: where the chin of a tall grown figure lies
HALF = np.float32([.5, 1, 1])                                         # light and shade weigh half
SURE = .8           # two marks with this much in common are the same place
RISES = .005        # of the height: a shirt reaches so much higher than the jacket over it
COLLAR = .05         # and ends so close below the upper edge when only its collar shows
NARROWS = 1.4       # and is so much wider in its upper half than in its lower one
ISLE = .015         # of the thing: a smaller piece that lies in another thing belongs to that


def heights(figure, chin=None):
    """0 at the top of the figure, 1 at its feet, for every row. The places of plan.BAND are those of a tall grown figure with its chin at CHIN:
    with a larger head, or something that rises above it, the rest of the body is counted from the chin that was found."""
    rows = np.flatnonzero(figure.any(1))
    h = (np.arange(len(figure))[:, None] - rows[0]) / max(1, rows[-1] - rows[0]) if len(rows) else np.zeros((len(figure), 1))
    if chin is None or not CHIN < chin < .7:
        return h
    return np.where(h < chin, h * CHIN / chin, CHIN + (h - chin) * (1 - CHIN) / (1 - chin))


def chin(found, least=60):
    """where the face ends in front, as a share of the height, or None"""
    here = found.get("000", {})
    face, figure = here.get("is.face"), here.get("is.figure")
    if face is None or face.sum() < least or not figure.any():
        return None
    rows = np.flatnonzero(figure.any(1))
    return float((np.percentile(np.nonzero(face)[0], 99) - rows[0]) / max(1, rows[-1] - rows[0]))


def zone(x):
    """(highest, lowest) place of a thing on a standing figure"""
    if x["type"] in ("hair", "beard", "glasses"):
        return 0., 1.1
    if x["type"] in ("hat", "hairpiece"):
        return 0., .35
    has = [BAND[z] for z in x.get("covers") or [] if z in BAND]
    if x["type"] in ("cuffs", "gloves"):
        has.append((BAND["arms"][0], BAND["hands"][1]))
    top, low = min((b[0] for b in has), default=0.), max((b[1] for b in has), default=1.1)
    return top, 1.1 if x["type"] == "garment" else low               # a coat or a cape hangs as long as it likes


def waist(belts, figure):
    """the row where the belts sit, or None when no word shows one"""
    rows = [np.median(np.nonzero(m & figure)[0]) for m in belts if (m & figure).any()]
    return int(np.median(rows)) if rows else None


def beyond(x, row, high):
    """the rows a chest plate cannot reach: it ends at the belt"""
    out, has = np.zeros((high, 1), bool), set(x.get("covers") or [])
    if row is not None and x["type"] == "armour" and has and has <= {"neck", "shoulders", "chest", "back"}:
        out[row:] = True
    return out


def agreed(masks):
    """the place most wordings mark alike, or None"""
    masks = [m for m in masks if m.any()]
    for m in masks:
        if len(masks) > 2 and sum((m & q).sum() >= SURE * (m | q).sum() for q in masks) > len(masks) / 2:
            return m
    return None


def claims(x, words, figure, skip, half=None, least=60, chin=None):
    """{wording: (mask, size of all it marked)} of one thing in one view. What lies on face or hair, or far from where such a thing is worn, is no vote."""
    out, h, (top, low) = {}, heights(figure, chin), zone(x)
    sure = agreed([m & figure & ~skip for w, m in words.items() if isinstance(w, int)])
    for w, m in words.items():
        m = m & figure
        if x["type"] not in ("hair", "beard", "hat", "hairpiece"):
            if (m & skip).sum() > m.sum() / 2:
                continue
            m = m & ~skip
        size = m.sum()
        if w != PLACE:
            inside = m & (h >= top) & (h <= low)
            if inside.sum() < .4 * size:
                continue
            if sure is None or (m & sure).sum() < SURE * (m | sure).sum():
                m = inside                                           # not every figure is built like a man: what most words agree on is not cut
        if half is not None:
            m = half(m)
            size = m.sum()
        if m.sum() >= least:
            out[w] = m, size
    if x["type"] in ("garment", "legwear"):
        zones = [BAND[z] for z in x.get("covers") or [] if z in BAND and not (x["type"] == "legwear" and z == "belly")]
        if zones and (m := figure & ~skip & (h >= min(b[0] for b in zones)) & (h <= max(b[1] for b in zones))).any():
            out[None] = m, m.sum()
    return out


def tones(picture):
    lab = cv2.cvtColor((cv2.bilateralFilter(picture, 7, 30, 5) / 255).astype("float32"), cv2.COLOR_RGB2LAB)
    at = [np.clip(((lab[..., k] + (50 if k else 0)) / 100 * n).astype(int), 0, n - 1) for k, n in enumerate(BINS)]
    return at[0] * BINS[1] * BINS[2] + at[1] * BINS[2] + at[2]


def islands(owner, count, share=ISLE):
    """a small piece of one thing that lies in another belongs to that"""
    for i in range(count):
        parts, n = nd.label(owner == i)
        if n < 2:
            continue
        size, where = np.bincount(parts.ravel()), nd.find_objects(parts)
        size[0] = 0
        for q in np.flatnonzero((size > 0) & (size < share * size.sum())):
            box = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in where[q - 1])
            m = parts[box] == q
            rim = nd.binary_dilation(m, iterations=2) & ~m
            round_ = owner[box][rim]
            round_ = round_[(round_ >= 0) & (round_ != i)]
            if len(round_) > rim.sum() / 2:
                owner[box][m] = np.bincount(round_).argmax()
    return owner


def upper(both):
    """of two belts, the one that is worn higher: in every column the first run, as thick as this belt is elsewhere"""
    out, cols = both & False, np.flatnonzero(both.any(0))
    if not len(cols):
        return out
    first = both.argmax(0)
    run = np.array([np.flatnonzero(np.append(~both[first[c]:, c], True))[0] for c in cols])
    top = np.percentile(first[cols], 25)
    thick = np.median(run[first[cols] <= top + .02 * len(both)])
    for c, n in zip(cols, run):
        if first[c] < top + 1.2 * thick:
            out[first[c]:first[c] + int(min(n, 1.35 * thick)), c] = True
    return out


def higher(rows, ids, votes, views):
    """[(upper, lower)] for two belts: by what they are called, by what they cover, else by where their words show them. The same in every view."""
    belts = [x for x in rows if x["type"] == "belt" and x["id"] in ids]
    if len(belts) != 2:
        return []

    def called(x):
        name = f"{x['id']} {x['name']} {x['find']}".replace("_", " ").lower()
        return bool(re.search(r"\b(lower|bottom|hip|hips)\b", name)) - bool(re.search(r"\b(upper|top|waist)\b", name))

    def shown(x):
        at = [np.nonzero(m)[0].mean() / len(m) for got in votes.values() for w, (m, _) in got.get(x["id"], {}).items() if w is not None]
        return float(np.mean(at)) if at else .5
    for rule in (called, lambda x: float(np.mean([sum(BAND[z]) / 2 for z in x.get("covers") or [] if z in BAND] or [.5])), shown):
        one, two = (rule(x) for x in belts)
        if one != two:
            return [tuple(x["id"] for x in sorted(belts, key=rule))]
    return []


def solve(rows, votes, views):
    """({id: {view: mask}}, {(view, id): {wording: share of its mark that is the thing's own}})
    votes {view: {id: claims}}; said in a row is how many wordings were searched for it; views {view: (figure, skip, picture)}"""
    ids = [x["id"] for x in rows if any(x["id"] in got for got in votes.values())]
    if not ids:
        return {}, {}
    said = {x["id"]: max(1, x.get("said", 1)) for x in rows}
    belts = higher(rows, ids, votes, views)
    tone = {a: tones(picture) for a, (_, _, picture) in views.items()}
    weight = {(a, n): {w: 1. if w is not None else LAST for w in got[n]} for a, got in votes.items() for n in got}
    tint, owners = None, {}
    for turn in range(ROUNDS + 1):
        for a, (figure, skip, _) in views.items():
            score = np.zeros((len(ids), *figure.shape), "float32")
            for i, n in enumerate(ids):
                for w, (m, size) in votes[a].get(n, {}).items():
                    score[i][m] += weight[a, n][w] / size
                if n in votes[a]:                                    # wordings that found nothing here count as well
                    score[i] /= sum(weight[a, n].values()) + max(0, said[n] - sum(w is not None for w in weight[a, n]))
            if tint is not None:
                k = max(3, int(BLUR * len(figure)) | 1)
                score *= np.exp(np.stack([cv2.blur(np.log(t[tone[a]]), (k, k)) for t in tint]))
            owner = np.where(score.max(0) > 0, score.argmax(0), -1)
            if turn == ROUNDS:
                owner = settled(owner, figure, skip, tone[a], tint, ids, belts)
            owners[a] = owner
        if turn == ROUNDS:
            break
        shades = np.zeros((len(ids), int(np.prod(BINS))))
        for a, owner in owners.items():
            for i, n in enumerate(ids):
                shades[i] += np.bincount(tone[a][owner == i], minlength=shades.shape[1])
                for w, (m, size) in votes[a].get(n, {}).items():
                    if w is not None:
                        weight[a, n][w] = max(.02, (m & (owner == i)).sum() / size) ** 2
        shades = nd.gaussian_filter(shades.reshape(-1, *BINS), (0, .6, .6, .6)).reshape(len(ids), -1)
        shades /= np.maximum(1, shades.sum(1, keepdims=True))
        tint = (np.clip((shades + 1e-4) / (shades.mean(0) + 1e-4), .05, 4) ** TINT).astype("float32")
    marks = {n: {a: owner == i for a, owner in owners.items() if (owner == i).any()} for i, n in enumerate(ids)}
    share = {(a, n): {w: float((m & marks[n][a]).sum() / m.sum()) if a in marks[n] else 0. for w, (m, _) in got.items() if w is not None} for a, all_ in votes.items() for n, got in all_.items()}
    return {n: m for n, m in marks.items() if m}, share


def settled(owner, figure, skip, tone, tint, ids, belts):
    """what no word marked goes to the thing beside it that has its colour; two belts are told apart; edges are evened"""
    high = len(figure)
    for one, two in belts:
        i, k = ids.index(one), ids.index(two)
        both = (owner == i) | (owner == k)
        owner[both] = k
        owner[upper(both)] = i
    free = figure & (owner < 0) & ~skip
    if free.any() and (owner >= 0).any():
        far = np.full((len(ids), *figure.shape), np.inf, "float32")
        for i in range(len(ids)):
            if (owner == i).any():
                far[i] = nd.distance_transform_edt(owner != i)
        best = np.exp(-far / (NEAR * high)) * (tint[:, tone] if tint is not None else 1)
        owner = np.where(free & (far.min(0) <= REACH * high), best.argmax(0), owner)
    k = max(3, high // 250 | 1)
    much = np.stack([cv2.blur((owner == i).astype("float32"), (k, k)) for i in range(len(ids))])
    return islands(np.where(owner >= 0, much.argmax(0), -1), len(ids))


def holds(marks, votes, n, least=.5):
    """the thing whose mark lies over most of what the words of n show, or None"""
    best = {}
    for a, got in votes.items():
        for w, (m, _) in got.get(n, {}).items():
            if w is not None:
                for o, mark in marks.items():
                    if o != n and a in mark:
                        best.setdefault(o, []).append((m & mark[a]).sum() / m.sum())
    best = {o: float(np.mean(v)) for o, v in best.items()}
    return max(best, key=best.get) if best and max(best.values()) >= least else None


def alike(votes, one, two, same):
    """do the words of two small things of a kind show the same place?"""
    for a, got in votes.items():
        p, q = ([m for w, (m, _) in got.get(n, {}).items() if w is not None] for n in (one, two))
        if p and q:
            p, q = np.any(p, 0), np.any(q, 0)
            return bool((p & q).sum() >= same * q.sum())
    return False


def hues(pixels):
    """the main colours of these Lab pixels, light counted half"""
    if len(pixels) < 60:
        return []
    some = (pixels[np.linspace(0, len(pixels) - 1, min(4000, len(pixels))).astype(int)] * HALF).astype("float32")
    cv2.setRNGSeed(1)
    _, own, mid = cv2.kmeans(some, 3, None, (3, 30, .1), 2, cv2.KMEANS_PP_CENTERS)
    return [m for i, m in enumerate(mid) if (own == i).mean() > .2]


def hued(picture, those, wide=1., light=14):
    """has the colour of one of these tones: light may differ with the side it falls on, the hue may not"""
    c = picture * HALF
    chroma, out = np.hypot(c[..., 1], c[..., 2]), np.zeros(c.shape[:2], bool)
    for t in those:
        own = np.hypot(t[1], t[2])
        if own >= 5:
            same = (c[..., 1] * t[1] + c[..., 2] * t[2]) / np.maximum(chroma * own, 1e-6) > np.cos(np.radians(25 * wide))
            out |= (chroma >= 5) & same & (np.abs(c[..., 0] - t[0]) < light)
        else:
            out |= np.linalg.norm(c - t, axis=-1) < 9 * wide
    return out


def far(picture, those):
    """how far the hue of each pixel is from the nearest of these tones, light left out"""
    return np.min([np.linalg.norm(picture[..., 1:] - t[1:], axis=-1) for t in those] or [np.full(picture.shape[:2], np.inf)], 0)


def buried(rows, marks, figures, little=.1):
    """([(id, id)], [(id, id)]): answers that the first lies over the second though next to nothing of it is seen on the trunk. The first list are those the pictures speak against:
    a shirt of which only the collar shows is under the jacket, whatever was said about their edges. The second are in doubt and stay as they were said: a stole and braces are as narrow, and lie on top."""
    trunk, shows = ("chest", "back", "belly", "hips"), {}
    zones = {x["id"]: {z for z in x.get("covers") or () if z in trunk} for x in rows if x["type"] in ("garment", "legwear", "armour")}
    high = {a: heights(f) for a, f in figures.items() if a in ("000", "180") and f.any()}
    for n, has in zones.items():
        if has:
            place = {a: figures[a] & (h >= min(BAND[z][0] for z in has)) & (h <= max(BAND[z][1] for z in has)) for a, h in high.items()}
            shows[n] = sum(int((p & marks.get(n, {}).get(a, p & False)).sum()) for a, p in place.items()) / max(1, sum(int(p.sum()) for p in place.values()))
    out = [(x["id"], o) for x in rows for o in x.get("lies_over") or () if x["id"] in shows and o in shows and zones[x["id"]] & zones[o]
           and shows[x["id"]] < little and shows[x["id"]] < shows[o] / 2]
    sure = [(n, o) for n, o in out if peeps(marks.get(n, {}).get("000"), marks.get(o, {}).get("000"))]
    return sure, [p for p in out if p not in sure]


def peeps(m, over):
    """does m come out of the neck of the other one? It reaches above it and either ends there, as a collar does, or gets narrower downwards, as in the opening of a jacket; a strip that lies on top runs down in one width"""
    if m is None or over is None or not m.any() or not over.any():
        return False
    top, low = np.percentile(np.nonzero(m)[0], [1, 99])
    high = np.percentile(np.nonzero(over)[0], 1)
    if top > high - RISES * len(m):
        return False
    if low < high + COLLAR * len(m):
        return True
    wide = m[int(top):int(low) + 1].sum(1)
    half = len(wide) // 2
    return half > 0 and wide[:half].mean() > NARROWS * wide[half:].mean()


def by_colour(marks, pictures, skip=(), single=()):
    """(marks, [(id, view)]). A thing with a mark in one view and next to none in another: there its colour is looked for at the same height,
    among what was given to things of quite another colour.
    Front and back are never told from each other: a cape on the back would take the print of a shirt. single are the things of one side only, the far side has none of them. No word finds a red plate in front when all of them hit the grey suit it lies on."""
    seen = {a: cv2.cvtColor(cv2.GaussianBlur((p / 255).astype("float32"), (0, 0), 1.5), cv2.COLOR_RGB2LAB) for a, p in pictures.items()}
    size = {n: {a: int(m.sum()) for a, m in got.items() if a in seen} for n, got in marks.items()}
    best = {n: max(v, key=v.get) for n, v in size.items() if v and max(v.values()) > 150}

    def inner(m):
        core = nd.binary_erosion(m, iterations=2)
        return core if core.sum() > 60 else m
    own = {n: hues(seen[a][inner(marks[n][a])]) for n, a in best.items()}
    out, said, mine = {n: dict(v) for n, v in marks.items()}, [], {}
    for n, first in best.items():
        if n in skip:
            continue
        tall, rows = len(seen[first]), np.nonzero(marks[n][first])[0]
        high, low = np.percentile(rows, [2, 98]) + (-.01 * tall, .01 * tall)
        for a in seen:
            if a == first or {a, first} == {"000", "180"} or n in single and {a, first} == {"090", "270"} or size[n].get(a, 0) >= .3 * size[n][first]:
                continue
            level = np.arange(tall)[:, None]
            band = (level >= high) & (level <= low)
            here, take, free = hued(seen[a], own[n], .8) & band, np.zeros(seen[a].shape[:2], bool), np.zeros(seen[a].shape[:2], bool)
            for o in own:
                if o != n and a in marks[o]:
                    if (o, a) not in mine:
                        mine[o, a] = hued(seen[a], own[o], 1.2)
                    take |= marks[o][a] & here & ~mine[o, a]
                    free |= marks[o][a] & (~mine[o, a] | (far(seen[a], own[n]) < far(seen[a], own[o])))      # dull red is also nearly grey: the nearer one has it
            lb, k = nd.label(nd.binary_opening(take, iterations=max(1, tall // 400)))
            take = np.isin(lb, 1 + np.flatnonzero(nd.sum(lb > 0, lb, range(1, k + 1)) > max(80, .08 * size[n][first]))) if k else lb > 0
            if take.sum() <= .1 * size[n][first]:                    # no sure core, nothing to grow from
                continue
            wider = nd.binary_opening(free & band & hued(seen[a], own[n], 1.4, 25) | take, iterations=max(1, tall // 600)) | take      # one piece lies in light and in shade
            lb, k = nd.label(wider)
            much = nd.sum(wider, lb, range(1, k + 1)) * [(take & (lb == i)).any() for i in range(1, k + 1)] if k else np.zeros(0)
            wider = np.isin(lb, 1 + np.flatnonzero(much > .25 * much.max(initial=0)))      # a scrap beside whole pieces is the edge of something else
            most = 2.5 * size[n][first]                              # it ran out over something else: then the sure core alone
            if (take := wider if wider.sum() < most else take).sum() >= most:
                continue
            said.append((n, a))
            for o in out:
                if o != n and a in out[o]:
                    out[o][a] = out[o][a] & ~take
            out[n][a] = out[n].get(a, take & False) | take
    return out, said

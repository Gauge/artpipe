"""Settle by itself what the pictures say about the parts: which wording to trust, where to look closer, what to ask."""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from workbench import parts3d

MISSED = .25              # weight of a picture in which a name was not found
STEEP = .15               # a triangle seen flatter than this does not vote
MOST = 6                  # wordings tried for one part
ALIKE = .8                # two wordings that share this much of their surface mean the same and vote together
REACH = .007              # a place listens to its surroundings over this share of the model's size
GAP = .008                # a loose piece listens to surface closer than this share of the size ...
DARK = .3                 # ... when less than this share of it was seen
SAMPLE = 12000            # triangles used to compare sets of wordings
GOOD = .3                 # weight of how good the wordings are by themselves
WEAK = .35                # worth of a wording times its share of pictures, under which a part was not really found
LEFT = .5                 # vote of what is left over for such a part
ALL, SOME = .7, .15      # a name covers a loose piece entirely, or a part of it, in one picture
SKIN = .8                 # a loose piece with more than this share of the surface is a skin over several parts
OWN, CLEAR, FAINT = .1, .6, .25   # a name holds a place of its own: this share of the piece, its votes, the votes of any other name
REST = .35                # a place belongs to no part when no name has more of the votes than this
CLOSER = 8                # closer pictures for each round
WINDOW = .35              # a closer picture shows at least this share of the model, for context
AROUND = [(yaw, pitch) for pitch in (-35, 12, 48) for yaw in range(0, 360, 30)] + [(0, 88), (0, -88)]


@dataclass
class Ballot:
    """One picture: the triangles it shows, how well, over how many pixels, and how much of each a wording covers."""
    face: np.ndarray
    sight: np.ndarray
    pixels: np.ndarray
    cover: np.ndarray     # triangles by wordings
    sure: np.ndarray      # 0 where the wording was not found


def wordings(name, words):
    """Ways to say a part's name, the caller's own first."""
    plain = name.replace("_", " ")
    out = [*words, plain, *(w.split()[-1] for w in [*words, plain])]
    return list(dict.fromkeys(w.strip().lower() for w in out if w.strip()))[:MOST]


def ballot(whole, look, found, keys):
    _, own, slope, far = look
    good = (own >= 0) & (slope > STEEP) & ~parts3d.rims(far, whole.size * .01)
    face, back = np.unique(own[good], return_inverse=True)
    pixels = np.bincount(back, minlength=len(face)).astype(np.float32)
    weight = slope[good]
    mean = lambda value: (np.bincount(back, value, len(face)) / np.maximum(pixels, 1)).astype(np.float32)
    sight = mean(weight)
    cover, sure = np.zeros((len(face), len(keys)), np.float32), np.zeros(len(keys))
    for k, key in enumerate(keys):
        if key in found:
            mask, sure[k] = found[key]
            cover[:, k] = mean(weight * mask[good]) / np.maximum(sight, 1e-6)
    return Ballot(face, sight, pixels, cover, sure)


def unnest(cover, sure, pixels):
    """A part found inside another one is taken out of it; of two names for one thing the clearly surer stays."""
    size = pixels @ cover
    got = cover.copy()
    for a in range(len(sure)):
        for b in range(len(sure)):
            if a == b or not size[a] or not size[b]:
                continue
            both = float(pixels @ np.minimum(cover[:, a], cover[:, b]))
            twins = both > .8 * max(size[a], size[b])
            if (twins and sure[b] - sure[a] > .1) or (not twins and both > .7 * size[b] and size[b] < .7 * size[a]):
                got[:, a] *= 1 - cover[:, b]
    return got


def tally(count, ballots, picks, asked=None):
    """(share of the pictures that call a triangle so, how well it was seen). `picks` lists the wordings of each part."""
    yes, no, seen = np.zeros((count, len(picks))), np.zeros((count, len(picks))), np.zeros(count)
    for view, one in enumerate(ballots):
        seen[one.face] += one.sight
        cover, sure = np.zeros((len(one.face), len(picks)), np.float32), np.zeros(len(picks))
        for k, pick in enumerate(picks):
            weight = one.sure[pick]
            if weight.sum() > 0:
                cover[:, k] = one.cover[:, pick] @ weight / weight.sum()
                sure[k] = weight.sum() / (weight > 0).sum()
        cover = unnest(cover, sure, one.pixels)
        for k in range(len(picks)):
            if sure[k]:
                yes[one.face, k] += one.sight * cover[:, k] * sure[k]
                no[one.face, k] += one.sight * (1 - cover[:, k]) * sure[k]
            elif asked is None or any(i in asked[view] for i in picks[k]):
                no[one.face, k] += MISSED * one.sight
    return yes / np.maximum(yes + no, 1e-9), seen


def quality(area, polls, wording):
    """(share of the votes per triangle, how good the wording is): the pictures call the same surface so, and surely."""
    share, seen = tally(len(area), polls, [[wording]])
    share, sight = share[:, 0], area * np.minimum(seen / .6, 1)
    found = [one.sure[wording] for one in polls if one.sure[wording]]
    if not found:
        return share, 0.
    return share, float((sight * share ** 2).sum() / max((sight * share).sum(), 1e-30) * np.mean(found))


def explained(area, polls, picks, worth):
    """How well a choice of wordings explains the object: every part adds how clearly the pictures agree on it, times the root of
    its size. So one name that swallows its neighbours adds less than the neighbours with names of their own."""
    share, seen = tally(len(area), polls, picks)
    sight = area * np.minimum(seen / .6, 1)
    sight = sight / max(sight.sum(), 1e-30)
    best = share.argmax(1)
    ranked = np.sort(np.column_stack((share, np.full(len(share), REST))), 1)
    lead = np.where(share.max(1) > REST, ranked[:, -1] - ranked[:, -2], 0)
    gain, mass = (np.bincount(best, v, share.shape[1]) for v in (sight * lead, sight * (lead > 0)))
    return float((gain / np.sqrt(np.maximum(mass, 1e-9))).sum() + GOOD * worth.sum())


def choose(area, polls, owners, parts):
    """(the wordings each part is counted with, how steadily each part was found, how good every wording is).

    A good wording is found surely, and covers the same surface in every picture. Among those, the set is taken that explains
    most of the object: words that also fit a neighbour or the whole object push other names back and lose there."""
    owners = np.asarray(owners)
    sight = area * np.minimum(sum(np.bincount(one.face, one.sight, len(area)) for one in polls) / .6, 1)
    found = [quality(area, polls, w) for w in range(len(owners))]
    good = np.array([q for _, q in found])
    own = [np.flatnonzero(owners == k) for k in range(parts)]
    # The search runs on a sample of the triangles, and starts once from every wording of every part.
    some = np.sort(np.random.default_rng(0).choice(len(area), min(SAMPLE, len(area)), replace=False))
    place = np.full(len(area), -1)
    place[some] = np.arange(len(some))
    few = []
    for one in polls:
        on = place[one.face] >= 0
        few.append(Ballot(place[one.face[on]], one.sight[on], one.pixels[on], one.cover[on], one.sure))
    usable = [[int(w) for w in mine if good[w] > .6 * good[mine].max()] or [int(mine[0])] for mine in own]
    known = {}

    def value(pick):
        if tuple(pick) not in known:
            known[tuple(pick)] = explained(area[some], few, [[w] for w in pick], good[pick])
        return known[tuple(pick)]

    def climb(pick):
        for _ in range(4):
            before = list(pick)
            for k in range(parts):
                pick[k] = max(usable[k], key=lambda w: value([*pick[:k], w, *pick[k + 1:]]))
            if pick == before:
                break
        return pick
    first = [max(mine, key=lambda w: good[w]) for mine in usable]
    starts = [first] + [[*first[:k], w, *first[k + 1:]] for k in range(parts) for w in usable[k]]
    best = max((climb(list(s)) for s in starts), key=value)
    alike = lambda a, b: (sight * np.minimum(found[a][0], found[b][0])).sum() / max((sight * np.maximum(found[a][0], found[b][0])).sum(), 1e-30)
    picks = [[int(w) for w in own[k] if w == best[k] or (good[w] > .9 * good[best[k]] and alike(w, best[k]) > ALIKE)] for k in range(parts)]
    steady = np.array([good[w] * np.mean([one.sure[w] > 0 for one in polls]) if polls else 0 for w in best])
    return picks, steady, good


def leftover(share, steady):
    """When the words fail for one part only, what no other part claims is likely that one. It gets a vote just strong enough
    to be asked about."""
    weak = np.flatnonzero(steady < WEAK)
    if len(weak) != 1 or len(steady) < 2:
        return share
    out = share.copy()
    out[:, weak[0]] = np.maximum(out[:, weak[0]], LEFT * (1 - np.delete(share, weak[0], 1).max(1)))
    return out


def entire(whole, polls, picks, share):
    """A loose piece that some pictures call by one name from end to end, and others by no name, gets a vote for that name all
    over, just strong enough to be asked about. A name that covers only a part of a piece in the pictures is left as it is."""
    shells = whole.shell.max() + 1
    if shells < 2:
        return share
    size, hits = np.zeros((len(polls), shells)), np.zeros((len(polls), shells, len(picks)))
    for n, one in enumerate(polls):
        size[n] = np.bincount(whole.shell[one.face], one.pixels, shells)
        for k, pick in enumerate(picks):
            weight = one.sure[pick]
            if weight.sum() > 0:
                hits[n, :, k] = np.bincount(whole.shell[one.face], one.pixels * (one.cover[:, pick] @ weight) / weight.sum(), shells)
    shown = size > np.maximum(size.max(0) / 3, 20)                # pictures in which the piece is hardly seen say nothing
    part = hits / np.maximum(size, 1)[..., None] * shown[..., None]
    full, some = (part >= ALL).sum(0), ((part > SOME) & (part < ALL)).sum(0)
    best, rows = full.argmax(1), np.arange(shells)
    others = (part > SOME).sum(0)
    others[rows, best] = 0
    most = full[rows, best]
    clear = (most >= 2) & (most > 2 * some[rows, best]) & (most > 3 * others.max(1)) & (most >= .1 * shown.sum(0))
    out, mine = share.copy(), np.flatnonzero(clear[whole.shell])
    out[mine, best[whole.shell[mine]]] = np.maximum(out[mine, best[whole.shell[mine]]], LEFT)
    return out


def single(whole, share, seen):
    """In an object put together from loose pieces, every piece speaks with one voice: a part may be several pieces, a piece is
    hardly ever two parts. Only a piece on which two names each hold a clear place of their own stays open to a cut."""
    shells = whole.shell.max() + 1
    size = np.bincount(whole.shell, whole.area, shells)
    if shells < 2 or size.max() > SKIN * size.sum():
        return share
    sight = whole.area * np.maximum(np.minimum(seen / .6, 1), 1e-4)
    total = np.maximum(np.bincount(whole.shell, sight, shells), 1e-30)
    of_piece = lambda value: np.stack([np.bincount(whole.shell, sight * v, shells) / total for v in value.T], 1)
    ranked = np.sort(share, 1)
    alone = (share == ranked[:, -1:]) & (ranked[:, -1:] > CLEAR)
    if share.shape[1] > 1:
        alone &= ranked[:, -2:-1] < FAINT
    several = (of_piece(alone) > OWN).sum(1) > 1
    return np.where(several[whole.shell, None], share, of_piece(share)[whole.shell])


def links(whole, colour, cost, seen):
    """(pairs, how well they listen to each other): neighbours on the surface, and a loose piece that was hardly seen with the
    surface close to it."""
    a, b = whole.pairs.T
    far = np.linalg.norm(whole.centre[a] - whole.centre[b], axis=1)
    ease = cost / np.maximum(far, 1e-3 * np.median(far) + 1e-9)
    place, pairs, weight = cKDTree(whole.centre), [whole.pairs], [ease]
    if whole.shell.max():
        gap, near = place.query(whole.centre, k=8, distance_upper_bound=GAP * whole.size)
        here = np.repeat(np.arange(len(whole)), 8).reshape(near.shape)
        good = np.isfinite(gap)
        good[good] = whole.shell[near[good]] != whole.shell[here[good]]
        first = good & (np.cumsum(good, 1) == 1)
        i, j = here[first], near[first]
        shown = np.bincount(whole.shell, whole.area * np.minimum(seen / .6, 1)) / np.maximum(np.bincount(whole.shell, whole.area), 1e-30)
        dark = np.minimum(shown[whole.shell[i]], shown[whole.shell[j]]) < DARK
        i, j = i[dark], j[dark]
        alike = np.exp(-np.abs(colour[i] - colour[j]).max(1) / .12)
        pairs.append(np.column_stack((i, j)))
        weight.append(.3 * alike * np.sqrt(np.minimum(whole.area[i], whole.area[j])) / (GAP * whole.size) * 2)
    return np.concatenate(pairs), np.concatenate(weight)


def spread(whole, share, seen, pairs, ease, reach=REACH):
    """Votes after every place has listened to its surroundings. Folds and colour edges hardly let anything through, so a
    doubtful place follows the surface it runs on into and not the one behind a border."""
    count = len(whole)
    own = whole.area * np.maximum(np.minimum(seen / .6, 1), 1e-4)
    i, j = pairs.T
    flow = (reach * whole.size) ** 2 * ease
    net = coo_matrix((np.r_[flow, flow], (np.r_[i, j], np.r_[j, i])), shape=(count, count)).tocsr()
    total = own + np.asarray(net.sum(1)).ravel()
    scale = 1 / np.sqrt(total)
    system = diags(scale) @ (diags(total) - net) @ diags(scale)
    out = np.empty_like(share)
    for k in range(share.shape[1]):
        out[:, k] = scale * cg(system, scale * own * share[:, k], x0=share[:, k] / scale, rtol=1e-5, maxiter=600)[0]
    return np.clip(out, 0, 1)


# -- a closer look --------------------------------------------------------------------------------------------------------

def closer(whole, eye, patch, unsure, most=CLOSER, small=252):
    """Cameras that show the doubtful patches large and from where most of them is in sight."""
    area = np.bincount(patch, whole.area * unsure)
    wanted = [p for p in np.argsort(-area)[:3 * most] if area[p] > 0]
    if not wanted:
        return []
    half = whole.size / 2
    sight = np.zeros((len(AROUND), len(whole)), np.float32)
    for v, cam in enumerate(parts3d.cameras(whole.points, small, AROUND)):
        _, own, slope, _ = eye.look(cam, colour=False)
        hit = own >= 0
        each = np.maximum(np.bincount(own[hit], minlength=len(whole)), 1)
        sight[v] = np.bincount(own[hit], slope[hit], len(whole)) / each
    left, out = np.where(unsure, whole.area, 0), []
    for p in wanted:
        if len(out) == most:
            break
        mine = patch == p
        if left[mine].sum() < .3 * whole.area[mine].sum():
            continue
        for _ in range(2):
            gain = sight[:, mine] @ left[mine]
            v = int(gain.argmax())
            if gain[v] < .1 * area[p] or len(out) == most:
                break
            spots = whole.tri[mine].reshape(-1, 3)
            middle = (spots.min(0) + spots.max(0)) / 2
            wide = max(float((spots.max(0) - spots.min(0)).max()) * 1.6, WINDOW * whole.size) / 2
            box = np.array([middle + wide * np.array(c) for c in np.ndindex(2, 2, 2)]) - wide * .5
            out.append((AROUND[v], box, half))
            near = np.linalg.norm(whole.centre - middle, axis=1) < 2 * wide
            left = np.where(near, left * (1 - np.minimum(sight[v] / .5, 1)), left)
    return out


# -- a short question -----------------------------------------------------------------------------------------------------

def questions(whole, patch, unsure, label, share, colour, names, least, seen):
    """The doubtful patches gathered into few questions: same two candidates and same look are asked for together."""
    rows = []
    for p in np.unique(patch[unsure]):
        mine = patch == p
        area = whole.area[mine]
        if area.sum() < least:
            continue
        mean = np.average(share[mine], axis=0, weights=area + 1e-12)
        first = np.argsort(-mean)[:2].tolist()
        now = int(label[mine][0])
        told = [now, *(k for k in first if k != now)] if now < len(names) else first
        tone = np.average(colour[mine], axis=0, weights=area + 1e-12)
        inside = bool((area * (seen[mine] > 0)).sum() < .05 * area.sum())
        for row in rows:
            if row["of"] == told[0] and row["inside"] == inside and (inside or (
                    set(told[:2]) == set(row["told"][:2]) and np.abs(tone - row["tone"]).max() < .12)):
                row["patches"].append(int(p))
                row["area"] += area.sum()
                break
        else:
            rows.append({"of": told[0], "told": told, "tone": tone, "patches": [int(p)], "area": area.sum(), "inside": inside})
    rows.sort(key=lambda r: -r["area"])
    out = []
    for n, r in enumerate(rows, 1):
        choices = [names[k] for k in r["told"][:1 if r["inside"] else 2]]
        place = "the red inner surface, which no picture shows," if r["inside"] else "the red place"
        out.append({"question": n, "patches": r["patches"], "choices": choices,
                    "share_of_surface": round(float(r["area"] / whole.area.sum()), 4),
                    "ask": f"Question {n}: does {place} belong to {' or '.join(choices)}, or to something else?"})
    return out


def ask_sheet(whole, eye, patch, rows, font, size=420, most=8):
    """One strip for each question: where the place is, and two closer looks at it with its outline in red."""
    strips = []
    for row in rows[:most]:
        mine = np.isin(patch, row["patches"])
        alone = np.flatnonzero((eye.order >= 0) & mine[eye.order])
        gain = []
        for cam in parts3d.cameras(whole.points, 168, AROUND):
            _, own, slope, _ = eye.look(cam, colour=False)
            hit = own >= 0
            gain.append(float((slope[hit] * mine[own[hit]]).sum()))
        first = int(np.argmax(gain))
        turned = [abs((AROUND[v][0] - AROUND[first][0] + 180) % 360 - 180) > 50 for v in range(len(AROUND))]
        best = [first, int(np.argmax(np.where(turned, gain, -1)))]
        spots = whole.tri[mine].reshape(-1, 3)
        wide = max(float((spots.max(0) - spots.min(0)).max()) * 1.3, .3 * whole.size) / 2
        box = (spots.min(0) + spots.max(0)) / 2 + wide * (np.array(list(np.ndindex(2, 2, 2))) - .5)
        cams = [parts3d.cameras(whole.points, size, [AROUND[first]])[0],
                *(parts3d.cameras(box, size, [AROUND[v]], whole.size / 2)[0] for v in best)]
        tiles = []
        for cam in cams:
            image, own, _, _ = eye.look(cam)
            picture = parts3d.on_paper(image)
            on = (own >= 0) & mine[own]
            through = eye.look(cam, alone, colour=False)[1] >= 0
            if on.sum() < .05 * through.sum():        # it lies inside: shown through what covers it
                on = through
            edge = on.copy()
            edge[1:-1, 1:-1] &= ~(on[:-2, 1:-1] & on[2:, 1:-1] & on[1:-1, :-2] & on[1:-1, 2:])
            picture[on] = (.72 * picture[on] + .28 * np.array([255, 0, 0])).astype(np.uint8)
            picture[edge] = (230, 0, 0)
            tiles.append(picture)
        bar = Image.new("RGB", (size * len(tiles), 30), "white")
        ImageDraw.Draw(bar).text((8, 6), row["ask"], fill="black", font=font(15))
        strips.append(np.vstack((np.asarray(bar), np.hstack(tiles))))
    return Image.fromarray(np.vstack(strips))

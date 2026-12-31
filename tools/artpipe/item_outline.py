"""Where a garment runs on under what lies in front of it.

Every covered place gets an outline. It comes from what knows most: a picture without the things in
front, the same garment from the opposite side, and last its own form, continued straight. Each pixel
carries the name of what it rests on, so the doubt is said and never becomes a hole."""
import cv2 as cv
import numpy as np

import item_profile
from layer_own import grow

# Shares of the piece itself, never pixels.
RUN = 3.            # a piece this much longer than wide is a run, like a strap or a leg
LONG = 2.           # a run goes on under a cover for at most so much of its seen length
DEEP = .35          # and a broad piece for so much
NOTCH = .3          # a join that goes this deep into the piece, by its own width, is a bite out of it and no end
EDGE = .5           # the direction of an edge is measured over so much of the width of the join
SAME = .75          # an outline from elsewhere has to cover so much of what is seen
SURE = {"seen": 1., "state": .9, "opened": .8, "free": .7, "opposite": .6, "between": .6, "form": .3}


def _u8(mask):
    return np.asarray(mask).astype(np.uint8)


def window(mask, room=0):
    """The box around a mask as slices, wider by `room`."""
    x, y, w, h = cv.boundingRect(_u8(mask))
    return np.s_[max(0, y-room):y+h+room, max(0, x-room):x+w+room]


def _held(region, seen):
    """The parts of a region that touch the piece."""
    _, parts = cv.connectedComponents(_u8(region | seen), connectivity=8)
    return region & np.isin(parts, np.unique(parts[seen]))


def between(seen, front, angles=8):
    """Covered pixels with the piece on both sides along a line that stays under the cover."""
    height, width = seen.shape
    size = int(np.ceil(np.hypot(height, width)))+2
    found = np.zeros(seen.shape, np.uint8)
    for k in range(angles):
        turn = cv.getRotationMatrix2D((width/2, height/2), 180*k/angles, 1)
        turn[:, 2] += (size-width)/2, (size-height)/2
        flat = lambda m: cv.warpAffine(_u8(m), turn, (size, size), flags=cv.INTER_NEAREST) > 0
        own, cover = flat(seen), flat(front)
        def reach(own, cover):
            at = np.arange(size)[None]
            last = np.maximum.accumulate(np.where(own, at, -1), axis=1)
            stop = np.maximum.accumulate(np.where(~own & ~cover, at, -1), axis=1)
            return last > stop
        both = cover & reach(own, cover) & reach(own[:, ::-1], cover[:, ::-1])[:, ::-1]
        found |= cv.warpAffine(_u8(both), cv.invertAffineTransform(turn), (width, height), flags=cv.INTER_NEAREST)
    return (found > 0) & front


def _edge(line, start, step, length, closed):
    """The direction in which an outline arrives at one of its points, from the `length` before it."""
    at, back = line[start].astype(float), []
    for k in range(1, len(line)):
        i = start-step*k
        if not closed(i % len(line)):
            break
        back.append(line[i % len(line)])
        if np.linalg.norm(line[i % len(line)]-at) >= length:
            break
    if len(back) < 3:
        return None
    # The very corner is rounded by the marks: the last bit does not count.
    back = np.array(back[len(back)//5:], float)
    way = np.linalg.svd(back-back.mean(0), full_matrices=False)[2][0]
    return way if way@(at-back.mean(0)) >= 0 else -way


def form(seen, front, limbs=None):
    """The piece continued under the cover: first every bite closes, then the ends of the closed piece run on."""
    whole = seen
    for _ in range(3):
        bites, ends = _joins(whole, front)
        new = bites & ~whole
        if not new.any():
            break
        whole = whole | new
    # Closed bites can leave one broad end where there were several narrow ones.
    ends = _joins(whole, front)[1] & ~whole
    if limbs is not None:
        ends &= ~limbs
    return (whole | ends) & front & ~seen


def _joins(seen, front):
    """(closed bites, continued ends) of a piece at every join with its cover, as far as its own form carries.

    A bite out of the piece is closed from edge to edge. An end runs on straight. limbs: an arm that comes
    out of a sleeve lies beside its end, not on it. There only bites close."""
    found = np.zeros(seen.shape, np.uint8)
    cover = cv.dilate(_u8(front), np.ones((3, 3), np.uint8)) > 0
    count, pieces, stats, _ = cv.connectedComponentsWithStats(_u8(seen), connectivity=8)
    whole = max(1, stats[1:, cv.CC_STAT_AREA].max(initial=1))
    ends = np.zeros_like(found)
    for index in range(1, count):
        if stats[index, cv.CC_STAT_AREA] < .02*whole:
            continue
        piece = pieces == index
        thick = 2*float(cv.distanceTransform(np.pad(_u8(piece), 1), cv.DIST_L2, 5).max())
        lines, _ = cv.findContours(_u8(piece), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
        line = max(lines, key=len)[:, 0]
        touch = cover[line[:, 1], line[:, 0]]
        # A gap of a few points in a join is a flaw of the marks.
        gap = max(3, len(line)//100) | 1
        touch = cv.morphologyEx(np.concatenate([touch]*3).astype(np.uint8)[None], cv.MORPH_CLOSE, np.ones((1, gap), np.uint8))[0][len(line):2*len(line)] > 0
        if not touch.any() or touch.all():
            continue
        first = np.flatnonzero(touch & ~np.roll(touch, 1))
        for a in first:
            n = int(np.argmin(np.roll(touch, -a)))
            b = (a+n-1) % len(line)
            p, q = line[a].astype(float), line[b].astype(float)
            wide = np.linalg.norm(q-p)
            if n < gap or wide < 3:
                continue
            free = lambda i, t=touch: not t[i]
            ways = [_edge(line, a, 1, EDGE*wide, free), _edge(line, b, -1, EDGE*wide, free)]
            across = (q-p)/wide
            out = np.array([across[1], -across[0]])
            join = line[(a+np.arange(n)) % len(line)].astype(float)
            inside = np.argwhere(piece)[:, ::-1].astype(float)
            if out@(inside.mean(0)-join.mean(0)) > 0:
                out = -out
            # Two edges that point at each other are one edge with something on it.
            facing = all(w is not None for w in ways) and ways[0]@across-ways[1]@across > 1.2
            if facing or ((join-p)@-out).max() > NOTCH*wide:
                made = np.zeros(seen.shape, np.uint8)
                cv.fillPoly(made, [join.round().astype(np.int32)], 1)
                found |= made
                continue
            # An edge that runs along the join instead of into the cover says nothing.
            ways = [w if w is not None and w@out > .35 else None for w in ways]
            known = [w for w in ways if w is not None]
            if not known:
                ways = [out, out]
            else:
                ways = [w if w is not None else known[0] for w in ways]
            # It may grow narrower but not wider than it is seen to be.
            if ways[1]@across > ways[0]@across:
                middle = ways[0]+ways[1]
                ways = [middle/np.linalg.norm(middle)]*2
            along = ways[0]+ways[1]
            along /= np.linalg.norm(along)
            reach = (inside@along)
            seen_length = np.percentile(reach, 99)-np.percentile(reach, 1)
            if wide < .5*thick:         # a corner of it goes under, not the piece
                limit = DEEP*wide
            else:
                limit = LONG*seen_length if seen_length >= RUN*wide else max(DEEP*seen_length, min(wide, seen_length)*DEEP)
            meet = (ways[0]-ways[1])@across
            if meet > 1e-3:
                limit = min(limit, .8*wide/meet)
            shape = np.vstack([join, q+ways[1]*limit, p+ways[0]*limit]).round().astype(np.int32)
            made = np.zeros(seen.shape, np.uint8)
            cv.fillPoly(made, [shape], 1)
            ends |= made
    return (found > 0) & front & ~seen, (ends > 0) & front & ~seen


def register(seen, shape, cover=None):
    """An outline seen from elsewhere, moved and scaled onto what is seen here, or None if it is another shape.

    cover: what lay on it there. It moves along, and the answer is (outline, cover)."""
    if not seen.any() or not shape.any():
        return None
    # Its edges against the open ground agree wherever both views show them: match box to box, then by the edges.
    best = None
    (x, y, w, h), (u, v, m, n) = cv.boundingRect(_u8(seen)), cv.boundingRect(_u8(shape))
    for sx, sy, dx, dy in {(1., 1., 0., 0.), (1., 1., x+w/2-u-m/2, y-v), (1., 1., x+w/2-u-m/2, y+h-v-n), (w/m, h/n, x-u*w/m, y-v*h/n)}:
        if not (.8 < sx < 1.25 and .8 < sy < 1.25):
            continue
        way = np.float32([[sx, 0, dx], [0, sy, dy]])
        moved = cv.warpAffine(_u8(shape)*255, way, seen.shape[::-1]) >= 128
        share = (moved & seen).sum()/seen.sum()
        if best is None or share > best[0]+1e-6:
            best = share, moved, way
    if best is None or best[0] < SAME:
        return None
    return best[1] if cover is None else (best[1], cv.warpAffine(_u8(cover)*255, best[2], seen.shape[::-1]) >= 128)


def surety(parts):
    """How sure an outline is, by what each of its pixels rests on: 0 to 1."""
    sizes = {name: int(part.sum()) for name, part in parts.items()}
    return round(sum(SURE.get(name, .5)*size for name, size in sizes.items())/max(1, sum(sizes.values())), 3)


def expect(seen, front, others=(), limbs=None, one=1., pair=False):
    """Every covered pixel of a garment: ({pixels: bool}, {source: its pixels}, how sure 0 to 1).

    seen: what the picture shows of it. front: what may lie on it; openings and skin seen through it are not
    in it. others: (name, outline) or (name, outline, what lay on it there) in this view's own frame, the
    surest first. pair: nothing runs from one of its two members to the other. limbs: the part of the cover that is an arm or a hand. A witness that was covered in the same place knows nothing of it."""
    seen, front = np.asarray(seen, bool), np.asarray(front, bool)
    front = front & ~seen
    parts, taken = {}, np.zeros_like(seen)
    if not seen.any() and not any(other[1].any() for other in others):
        return taken, parts, 0.
    box = window(seen | np.any([other[1] for other in others] or [seen], axis=0), 0)
    grown = window(seen | front, 2)
    box = tuple(slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(box, grown))
    own, cover = seen[box], front[box]
    # The marks of two things that touch leave a line between them: it belongs to the cover.
    line = cv.morphologyEx(_u8(own | cover), cv.MORPH_CLOSE, item_profile.square(5, one)) > 0
    line &= ~own & ~cover & grow(own, max(1, round(3*one))) & grow(cover, max(1, round(3*one)))
    cover = cover | line
    limb = np.asarray(limbs, bool)[box] & cover if limbs is not None else None
    blind = np.ones_like(cover)
    for name, shape, *lay in others:
        shape = np.asarray(shape, bool)[box]
        if own.any() and (shape & own).sum() < SAME*own.sum():
            continue
        new = shape & cover & ~taken[box]
        if limb is not None:
            new &= ~limb
        if own.any():
            new = _held(new, own | taken[box])
        parts[name] = new
        taken[box] |= new
        blind = np.asarray(lay[0], bool)[box] if lay else np.zeros_like(cover)
        break
    if own.any():
        members = [own]
        if pair:
            count, parts_, stats, _ = cv.connectedComponentsWithStats(_u8(own), connectivity=8)
            size = stats[:, cv.CC_STAT_AREA]
            members = [parts_ == k for k in range(1, count) if size[k] >= .1*size[1:].max()] or [own]
        new = np.any([between(member, cover) for member in members], axis=0) & ~taken[box]
        parts["between"] = new
        taken[box] |= new
        # Where another picture shows the outline, the form has nothing to guess.
        if ((blind if limb is None else blind | limb) & cover).any():
            new = _held(form(own | taken[box], cover, limb) & (blind if limb is None else blind | limb) & ~taken[box], own | taken[box])
            parts["form"] = new
            taken[box] |= new
        # The slit that rounding leaves between seen and made cloth closes.
        both = own | taken[box]
        slit = cv.morphologyEx(_u8(both), cv.MORPH_CLOSE, item_profile.square(5, one)) > 0
        slit &= cover & ~both
        taken[box] |= slit
    full = {}
    for name, part in parts.items():
        if part.any():
            full[name] = np.zeros_like(seen)
            full[name][box] = part
    return taken, full, surety(full)

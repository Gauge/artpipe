"""Give every pixel of a picture one owner, from the segmenter's raw finds, the colours and the depth map.

`settle(rgb, finds, depth)` takes finds (`{"word", "source", "score", "mask"}`, one per separate thing a word found)
and returns rows whose masks share nothing and leave no pixel over. Nothing here looks at what a word means: which
find is a group, which lies in another, which pieces are one thing and what an unnamed surface belongs to is measured.

1. `gather`: finds of one thing under several words become one candidate, the caller's word first. A find that only
   gathers others found apart is dropped. One that lies in another is carried by it (`parent`).
2. `partition`: where candidates overlap, the inner one or the one whose surface runs on there keeps the pixels.
3. `unnamed`: what no word found joins the neighbour whose surface runs on into it, or becomes a thing of its own
   with a question.
4. `pieces`: parts of one thing that a nearer thing cuts apart are joined; far parts that nothing cuts are separated.
5. `seen_through`: the gaps in leaves, lattices and handles go to what is seen through them.
"""
from __future__ import annotations

from pathlib import Path
import unicodedata

import cv2 as cv
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

SOURCES = ("caller", "prompt", "vision", "vocabulary", "generic", "unnamed")     # whose name a thing takes
PART = "a part of a thing"     # why a find is no thing: it is handed on for the thing it lies in
SAME = .75           # overlap of two finds that are one thing
INSIDE = .85         # share of a find in a larger one that lies in or on it
GROUP = .85          # share of a find that separate finds fill, which makes it a mere group of them
LEAST = .0006        # of what the segmenter was shown (the picture, or one enlarged quarter): smaller finds are dropped
SPECK = 24           # px: the least a word of the caller's may bear
SURE = .2            # least share of a find's area the segmenter is sure of
TELLS = .5           # least score of the word that says what a thing is, of the score it was found with
EDGES = .05, .1      # of the root of a thing's size, and of its size: what is left of it, nowhere thicker and no more, is the edges of what lies in it
FILLS = .8           # of the picture: a find of unknown kind that large is the ground of all else, not a thing the rest lies in
OPENS = 10.          # least step of colour (dE) from a line to the thing around it
THIN = .9            # least share of a line's surroundings that is one thing, for it to stand before that
LINE = .7            # least reach of a line, of half its outline
REGION = .003        # of the picture: an unnamed surface smaller than this always joins a neighbour
RUN_STEP = 3.        # colour step (dE) over a border, above the surface's own texture, up to which it runs on
RUN_DEPTH = .02      # the same for the depth map, of its range
JOIN_COLOUR = 9.     # dE between the ends of two pieces of one thing
JOIN_DEPTH = .1      # difference of depth between them
COVERED = .9         # share of the gap between two pieces that nearer things must fill
# On 84 known scenes the three together join 60 pairs of pieces rightly and 3 wrongly. Outlines that run on behind
# the cover were tried as a further sign: they held for as many wrong pairs as right ones.
EIGHT = np.ones((3, 3), np.uint8)


def to_lab(rgb):
    out = np.empty((*rgb.shape[:2], 3), np.float32)
    for top in range(0, len(rgb), 256):             # band by band: a second whole picture in float is 190 MB at 4000 px
        band = rgb[top:top+256, :, :3].astype(np.float32)
        band /= 255
        out[top:top+256] = cv.cvtColor(band, cv.COLOR_RGB2LAB)
    return out


def mask_box(mask):
    """[x0, y0, x1, y1] of `mask` via flatnonzero, or None if empty."""
    ys = np.flatnonzero(mask.any(axis=1))
    if not len(ys):
        return None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    xs = np.flatnonzero(mask[y0:y1].any(axis=0))
    return [int(xs[0]), y0, int(xs[-1]) + 1, y1]


def merge_boxes(boxes):
    """Merge overlapping [x0, y0, x1, y1] boxes until no two overlap; returns merged boxes."""
    groups = [list(b) for b in boxes]
    merged = True
    while merged and len(groups) > 1:
        merged = False
        out = []
        for b in groups:
            for ob in out:
                if b[0] < ob[2] and ob[0] < b[2] and b[1] < ob[3] and ob[1] < b[3]:
                    ob[0], ob[1] = min(ob[0], b[0]), min(ob[1], b[1])
                    ob[2], ob[3] = max(ob[2], b[2]), max(ob[3], b[3])
                    merged = True
                    break
            else:
                out.append(b)
        groups = out
    return groups


def box(mask):
    return mask_box(mask) or [0, 0, 0, 0]


def box_of(mask, win):
    """`box` on the canvas of what was cut out at `win`."""
    x0, y0, x1, y1 = box(mask)
    return [x0+win[1].start, y0+win[0].start, x1+win[1].start, y1+win[0].start]


def grow(mask, px=1):
    if px <= 0:
        return mask.astype(bool)
    size = 2*px+1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    pixels = mask.astype(np.uint8)
    if px < 24:
        return cv.dilate(pixels, kernel) > 0

    # The ellipse is exactly the union of the centred rectangles at its distinct row widths.
    # OpenCV uses separable dilation for rectangles.
    widths = kernel.sum(axis=1)
    result = np.zeros_like(pixels)
    scratch = np.empty_like(pixels)
    for width in np.unique(widths):
        height = int(np.count_nonzero(widths >= width))
        cv.dilate(pixels, cv.getStructuringElement(cv.MORPH_RECT, (int(width), height)), dst=scratch)
        np.bitwise_or(result, scratch, out=result)
    return result > 0


def window(mask, shape, pad):
    x0, y0, x1, y1 = box(mask)
    return np.s_[max(0, y0-pad):min(shape[0], y1+pad), max(0, x0-pad):min(shape[1], x1+pad)]


def nonzero_window(mask):
    """Smallest slice containing the nonzero values, without enumerating their coordinates."""
    ys = np.flatnonzero(mask.any(axis=1))
    if not ys.size:
        return np.s_[:0, :0]
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    xs = np.flatnonzero(mask[y0:y1].any(axis=0))
    return np.s_[y0:y1, int(xs[0]):int(xs[-1])+1]


def empty_pages():
    """Keep the empty part of a mask out of main memory, for this process. Linux only; elsewhere nothing changes.

    `place` relies on pages nobody wrote to. The C library hands out used ones again once a large array was freed, and
    numpy asks for pages of 2 MB, where one row of a mask fills hundreds. With both, a picture of 2048 x 1152 with 200
    rows took 7.0 GB; without them 1.9 GB, pixel for pixel the same."""
    import ctypes
    import sys

    if not sys.platform.startswith("linux"):
        return
    try:
        ctypes.CDLL(None).mallopt(-3, 1_000_000)            # M_MMAP_THRESHOLD: a fixed one no longer grows
    except (AttributeError, OSError):
        pass
    try:
        from numpy._core import multiarray
    except ImportError:
        from numpy.core import multiarray
    if hasattr(multiarray, "_set_madvise_hugepage"):
        multiarray._set_madvise_hugepage(False)


def place(array, shape, win):
    """Keep the canvas interface while allocating and writing only this window: main memory holds no page of zeros, so a
    small thing in a picture of 4000 px costs what it covers and not 64 MB."""
    out = np.zeros(shape, dtype=array.dtype)
    out[win] = array
    return out


def above(soft, limit=.5):
    """`soft > limit`, written only where the find is."""
    win = nonzero_window(soft)
    return place(soft[win] > limit, soft.shape, win)


def lean(array, dtype=None):
    """A copy that is written only where the array holds something."""
    win = nonzero_window(array)
    return place(array[win].astype(dtype or array.dtype), array.shape, win)


def letters(text, other, also=""):
    """`text` with `other` for all that is no letter, mark or digit of any script and not in `also`."""
    return "".join(c if c.isalnum() or c in also or unicodedata.category(c)[0] == "M" else other
                   for c in unicodedata.normalize("NFC", str(text)))


def named(word, fallback="thing"):
    from paths import layer_label

    return layer_label(str(word).casefold())[:40] or fallback


def smallest(find, shape):
    """The smallest area `find` may have. A word of the caller's is only held to be more than a speck."""
    return SPECK if find.get("source") == "caller" else LEAST*find.get("shown", shape[0]*shape[1])


# -- 1. candidates ------------------------------------------------------------------------------
def gather(finds, shape):
    """Candidates (`name`, `word`, `source`, `words`, `score`, `mask` bool, `soft`, `area`), and what was dropped."""
    kept, told = [], []
    rank = lambda f: SOURCES.index(f["source"])
    as_said = lambda f: dict({k: f.get(k) for k in ("stratum", "part", "parent", "beneath_say")}, word=f["word"], source=f["source"], role=f.get("role"),
                             role_source=f.get("role_source") or ("word" if f.get("role") else None),
                             called=f.get("name"), part_of=f.get("parent"))
    for find in sorted(finds, key=lambda f: -f["score"]):
        raw = find["mask"]
        win = nonzero_window(raw)
        soft_c = raw[win].astype(np.float32, copy=False)
        soft = raw if raw.dtype == np.float32 else place(soft_c, shape, win)        # shared, and never written to
        hard_c = soft_c > .5
        area = int(hard_c.sum())
        small = area < smallest(find, shape)
        if small or (find["source"] != "caller" and (soft_c > .8).sum() < SURE*max(1, (soft_c > .2).sum())):
            told.append(dict(word=find["word"], why="too small" if small else "no sure outline", score=float(find["score"]),
                             box=box_of(soft_c > (.5 if area else 0), win)))
            continue
        x0, y0, x1, y1 = box(hard_c)
        tight = hard_c[y0:y1, x0:x1]
        y0, y1 = y0 + win[0].start, y1 + win[0].start
        x0, x1 = x0 + win[1].start, x1 + win[1].start
        for c in kept:
            if min(area, c["area"]) < SAME*max(area, c["area"]):
                continue
            ox0, oy0, ox1, oy1 = c["box"]
            if x0 >= ox1 or y0 >= oy1 or x1 <= ox0 or y1 <= oy0:
                continue
            both = int((tight & c["mask"][y0:y1, x0:x1]).sum())
            if both >= SAME*(area+c["area"]-both):
                c["words"].setdefault(find["word"], find["score"])
                c["shown"] = min(c["shown"], find.get("shown", c["shown"]))
                c["roles"].setdefault(find.get("role"), find["score"])          # finds come best first
                if find["source"] == "caller":
                    c["said"].setdefault(find["word"], find)
                explicit = next((f["role"] for f in (c, find) if f.get("role_source") == "caller"), None)
                if (rank(find), -find["score"]) < (rank(c), -c["words"][c["word"]]):
                    c.update(as_said(find))
                if explicit:
                    c.update(role=explicit, role_source="caller")
                break
        else:
            kept.append(dict(as_said(find), words={find["word"]: find["score"]}, said={find["word"]: find} if find["source"] == "caller" else {},
                             roles={find.get("role"): find["score"]}, score=float(find["score"]),
                             mask=place(tight, shape, np.s_[y0:y1, x0:x1]), soft=soft, area=area,
                             box=[x0, y0, x1, y1], shown=find.get("shown", shape[0]*shape[1])))
    # What a phrase of unknown kind is, the best plain word says that found the same: a "tiled hall" is a floor. A faint
    # one says nothing: "animal" at .31 on a windmill at .96 had it searched for ears and paws.
    for c in kept:
        c["role"] = c["role"] or next((role for role, score in c.pop("roles").items() if role and score >= TELLS*c["score"]), None)
        if c["role"] and not c["role_source"]:
            c["role_source"] = "word"
        c.pop("roles", None)
    told += requested(kept, finds, shape, as_said)
    for c in kept:
        c.pop("said")
    lies = inside(kept)
    # A find that others fill, each a thing apart, is a word for several things and no thing. The caller's stays as their carrier.
    alone = []
    for i, c in enumerate(kept):
        members = [j for j in range(len(kept)) if lies[j, i] >= INSIDE and kept[j]["area"] < SAME*c["area"]]
        top = [j for j in members if not any(lies[j, k] >= INSIDE and kept[k]["area"] > kept[j]["area"] for k in members if k != j)]
        if len(top) >= 2 and c["source"] != "caller":
            x0, y0, x1, y1 = c["box"]
            win = np.s_[y0:y1, x0:x1]
            covered = np.zeros_like(c["mask"][win])
            for j in top:
                covered |= kept[j]["mask"][win]
            if np.count_nonzero(covered & c["mask"][win]) >= GROUP*c["area"]:
                told.append(dict(word=c["word"], why="a group", of=[kept[j]["word"] for j in top], score=c["score"], mask=c["mask"], box=c["box"]))
                continue
        alone.append(c)
    return alone, told


def inside(rows):
    """Share of each row's mask that lies in each other one."""
    count = len(rows)
    share = np.zeros((count, count), np.float32)
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            x0, y0, x1, y1 = (max(a["box"][0], b["box"][0]), max(a["box"][1], b["box"][1]),
                              min(a["box"][2], b["box"][2]), min(a["box"][3], b["box"][3]))
            if i != j and x1 > x0 and y1 > y0:
                share[i, j] = np.count_nonzero(a["mask"][y0:y1, x0:x1] & b["mask"][y0:y1, x0:x1])/max(1, a["area"])
    return share


# -- 2. one owner per pixel ---------------------------------------------------------------------
def partition(rgb, rows, depth):
    """Owner index per pixel (-1: nobody). Later rows lie on top; overlaps are settled place by place."""
    lab, shape = None, rgb.shape[:2]
    lies = inside(rows)
    def order_key(i):
        row = rows[i]
        return -row["area"], -float(row.get("score") or 0), tuple(row["box"]), row.get("name") or row.get("word", "")

    order = sorted(range(len(rows)), key=order_key)
    owner = np.full(shape, -1, np.int32)
    for i in order:
        mask = rows[i]["mask"]
        x0, y0, x1, y1 = rows[i]["box"]
        if x1 <= x0 or y1 <= y0:
            continue
        rwin = (slice(y0, y1), slice(x0, x1))
        m_w = mask[rwin]
        own_w = owner[rwin]
        for j in np.unique(own_w[m_w]):
            both_w = m_w & (own_w == j)
            if j < 0:
                own_w[both_w] = i
                continue
            caller_i, caller_j = rows[i]["source"] == "caller", rows[j]["source"] == "caller"
            if caller_i and not caller_j and rows[i].get("role") != "scene":
                if lies[i, j] >= INSIDE:
                    own_w[both_w] = i
                    continue
                if lab is None:
                    lab = to_lab(rgb)
                both = place(both_w, shape, rwin)
                c_out, b_out = mask & ~both, rows[j]["mask"] & ~mask
                for part in apart(both):
                    if not front(lab, depth, part, b_out, c_out, rows[j]["soft"], rows[i]["soft"], clear_depth=True):
                        owner[part] = i
                continue
            if caller_j and not caller_i and rows[j].get("role") != "scene":
                # A built-in word takes a smaller part wholly inside a caller-named thing, never most of the thing or
                # a faint guess. One that goes on outside only takes pixels whose depth clearly belongs to it.
                if (rows[i]["area"] < SAME * rows[j]["area"] and lies[i, j] >= INSIDE
                        and rows[i]["score"] >= TELLS * rows[j]["score"]):
                    own_w[both_w] = i
                    continue
                if lies[i, j] < INSIDE:
                    if lab is None:
                        lab = to_lab(rgb)
                    both = place(both_w, shape, rwin)
                    b_out, c_out = mask & ~both, rows[j]["mask"] & ~mask
                    for part in apart(both):
                        if front(lab, depth, part, b_out, c_out, rows[i]["soft"], rows[j]["soft"], clear_depth=True):
                            owner[part] = i
                continue
            if rows[i]["area"] < rows[j]["area"] and lies[i, j] >= INSIDE:
                own_w[both_w] = i
                continue
            if lab is None:
                lab = to_lab(rgb)
            both = place(both_w, shape, rwin)
            for part in apart(both):
                if front(lab, depth, part, mask & ~both, rows[j]["mask"] & ~mask, rows[i]["soft"], rows[j]["soft"]):
                    owner[part] = i
    return owner


def apart(mask, least=1):
    b = mask_box(mask)
    if b is None:
        return
    x0, y0, x1, y1 = b
    count, groups, stats, _ = cv.connectedComponentsWithStats(mask[y0:y1, x0:x1].astype(np.uint8), connectivity=8)
    for k in range(1, count):
        if stats[k, 4] >= least:
            x, y, w, h = stats[k, :4]
            win = np.s_[y0 + y:y0 + y + h, x0 + x:x0 + x + w]
            yield place(groups[y:y+h, x:x+w] == k, mask.shape, win)


def front(lab, depth, part, a, b, soft_a, soft_b, reach=14, clear_depth=False):
    """Does `a` own the pixels both claim? Its surface runs on into them by colour and depth, or the finder is surer.
    With `clear_depth`, `a` wins only when depth itself clearly runs on from `a` and breaks from `b`."""
    win = window(part, part.shape, reach)
    part, near = part[win], grow(part[win], reach)
    a, b, lab, depth = a[win] & near, b[win] & near, lab[win], depth[win]
    enough = min(a.sum(), b.sum()) >= 20
    if clear_depth and not enough:
        return False
    votes = float(np.clip(soft_a[win][part].mean()-soft_b[win][part].mean(), -.5, .5))*2
    if enough:
        deep = [abs(np.median(depth[s])-np.median(depth[part])) for s in (a, b)]
        depth_vote = float(np.clip((deep[1]-deep[0])/.04, -1, 1))
        if clear_depth and not (depth_vote >= 1 and runs_on(lab, depth, b, part)[1] > RUN_DEPTH
                                and runs_on(lab, depth, a, part)[1] <= RUN_DEPTH):
            return False
        like = [np.median(cKDTree(lab[s][::max(1, s.sum()//800)]).query(lab[part][::max(1, part.sum()//400)])[0]) for s in (a, b)]
        votes += float(np.clip((like[1]-like[0])/8, -1, 1)) + depth_vote
    return votes > 0


# -- 3. pixels nobody named -----------------------------------------------------------------------
def runs_on(lab, depth, one, two, gap=2):
    """(colour step over the border above the first one's own texture, depth step, pixel pairs)."""
    steps, deep, own = [], [], []
    for dy, dx in ((0, gap), (gap, 0), (0, -gap), (-gap, 0)):
        h, w = one.shape
        a = np.s_[max(0, -dy):h-max(0, dy), max(0, -dx):w-max(0, dx)]
        b = np.s_[max(0, dy):h-max(0, -dy), max(0, dx):w-max(0, -dx)]
        for goal, dest in ((two, steps), (one, own)):
            hit = one[a] & goal[b]
            if hit.any():
                dest.append(np.linalg.norm(lab[a][hit]-lab[b][hit], axis=1))
                if goal is two:
                    deep.append(np.abs(depth[a][hit]-depth[b][hit]))
    if not steps or not own:
        return np.inf, np.inf, 0
    steps = np.concatenate(steps)
    return float(np.median(steps)-np.median(np.concatenate(own))), float(np.median(np.concatenate(deep))), len(steps)


def unnamed(rgb, rows, owner, depth, empty=None):
    """Large surfaces nobody named: joined to the neighbour that runs on into them, else rows of their own."""
    free = owner < 0 if empty is None else (owner < 0) & ~empty
    if not free.any():
        return list(rows), owner
    lab, shape = to_lab(rgb), rgb.shape[:2]
    core = cv.morphologyEx(free.astype(np.uint8), cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
    # Edges of colour and depth inside the free area divide it into surfaces.
    smooth = cv.bilateralFilter(lab, 9, 12, 5)
    slope = np.max([np.linalg.norm(cv.Sobel(smooth, cv.CV_32F, *d, ksize=3), axis=2)/8 for d in ((1, 0), (0, 1))], axis=0)
    deep = np.max([np.abs(cv.Sobel(depth.astype(np.float32), cv.CV_32F, *d, ksize=3))/8 for d in ((1, 0), (0, 1))], axis=0)
    calm = (core > 0) & (slope < 5) & (deep < .012)
    least = REGION*shape[0]*shape[1]
    seeds, made = np.zeros(shape, np.int32), 0
    for part in apart(cv.morphologyEx(calm.astype(np.uint8), cv.MORPH_OPEN, EIGHT) > 0, least/2):
        made += 1
        seeds[part] = made
    if made:
        flood(lab, depth, seeds, free)
    out = list(rows)
    regions = [seeds == k for k in range(1, made+1)]
    for part in sorted(regions, key=lambda m: -m.sum()):
        part &= free & (owner < 0)
        if part.sum() < least:
            continue
        win = window(part, shape, 6)
        here, own = part[win], owner[win]
        ring = grow(here, 3) & ~here
        around = np.bincount(own[ring & (own >= 0)], minlength=1)
        best = None
        for k in np.flatnonzero(around > .1*max(1, ring.sum())):
            step, drop, pairs = runs_on(lab[win], depth[win], own == k, here)
            if pairs >= 12 and step <= RUN_STEP and drop <= RUN_DEPTH and (best is None or around[k] > around[best]):
                best = int(k)
        if best is None:
            out.append(dict(word="unnamed", source="unnamed", words={}, role=None, score=0., mask=lean(part),
                            soft=lean(part, np.float32), area=int(part.sum()), box=box(part)))
            best = len(out)-1
        owner[part] = best
    out += thin(lab, owner, free, least, len(out))
    return one_thing(out, owner, depth, len(rows))


def thin(lab, owner, free, least, start):
    """Lines nobody named, like a rope before the sky: rows for them, their pixels taken in place. A strip the finder merely
    left between two outlines has another owner on each side, or looks like what it lies in."""
    out = []
    for part in apart(free & (owner < 0), least):
        win = window(part, owner.shape, 6)
        here, own = part[win], owner[win]
        x0, y0, x1, y1 = box(here)
        rim = sum(cv.arcLength(c, True) for c in cv.findContours(here.astype(np.uint8), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0])
        if 2*np.hypot(x1-x0, y1-y0) < LINE*rim:             # shreds of paint have much more edge than reach
            continue
        ring = own[grow(here, 3) & ~here]
        count = np.bincount(ring[ring >= 0], minlength=1)
        k = int(count.argmax())
        if count[k] < THIN*max(1, len(ring)):
            continue
        beside = grow(here, 5) & (own == k)
        if np.linalg.norm(np.median(lab[win][here], 0)-np.median(lab[win][beside], 0)) < OPENS:
            continue
        out.append(dict(word="unnamed", source="unnamed", words={}, role=None, score=0., mask=part, soft=lean(part, np.float32),
                        area=int(part.sum()), box=box(part)))
        owner[part] = start+len(out)-1
    return out


def one_thing(rows, owner, depth, start):
    """Unnamed neighbours without a step of depth between them are the colours of one thing."""
    to = {k: k for k in range(start, len(rows))}
    for a in to:
        for b in range(start, a):
            one, two = owner == a, owner == b
            if not one.any() or not two.any() or np.count_nonzero(grow(one, 2) & two) < 12:
                continue
            if abs(step_at(depth, one, two)) < ONE_THING:
                owner[one] = b
                to[a] = b
    kept = [k for k in range(len(rows)) if k < start or to[k] == k]
    turn = np.full(len(rows)+1, -1)
    turn[kept] = np.arange(len(kept))
    out = [rows[k] for k in kept]
    for n in range(start, len(out)):
        mask = lean(owner == kept[n])
        out[n] = dict(out[n], mask=mask, soft=lean(mask, np.float32), area=int(mask.sum()), box=box(mask))
    return out, turn[owner]


def edges(lab, depth, free):
    """The picture `cv.watershed` floods: lightness, colour and depth. It takes three channels, so of the two colour axes it
    gets the one mixture along which neighbours in and beside `free` differ most: a yellow field against a blue sky of the
    same lightness differs in b alone, a red one against green in a."""
    hue, near = lab[..., 1:], free if free.all() else grow(free, 2)
    spread = np.zeros((2, 2))
    for one, two, both in ((hue[1:], hue[:-1], near[1:] & near[:-1]), (hue[:, 1:], hue[:, :-1], near[:, 1:] & near[:, :-1])):
        step = (one[both]-two[both]).astype(np.float64)
        spread += step.T @ step
    way = np.linalg.eigh(spread)[1][:, 1]
    mixed = hue @ way.astype(np.float32)
    return np.dstack([np.clip(lab[..., 0]*2, 0, 255), np.clip(mixed+128, 0, 255), np.clip(depth, 0, 1)*255]).astype(np.uint8)


def flood(lab, depth, seeds, free):
    """Let the seeds (> 0) grow over `free`, stopping last at edges of colour and depth. Changes `seeds`."""
    view = edges(lab, depth, free)
    marks = seeds.astype(np.int32).copy()
    wall = int(marks.max())+1
    marks[~free & (marks == 0)] = wall
    cv.watershed(view, marks)
    line = (marks <= 0) & free
    marks[~free] = 0
    marks[marks == wall] = 0
    if line.any() and (marks > 0).any():
        away, at = ndimage.distance_transform_edt(marks <= 0, return_indices=True)
        take = line & (away <= 3)
        marks[take] = marks[tuple(at)][take]
    grown = (marks > 0) & free
    seeds[grown] = marks[grown]


def only_edges(left, size):
    """Whether `left` of a thing of `size` pixels, when others have taken theirs, is but a rim: the thing is their whole then, without pixels."""
    return 0 < np.count_nonzero(left) < EDGES[1]*size and from_mask(~np.pad(left, 1)).max() < EDGES[0]*size**.5


def _fill_rest_window(rgb, owner, depth, d_flat, void=None):
    """Watershed-fill `owner < 0` on one crop using all three Lab colour channels and depth. `void` stays without owner."""
    free = (owner < 0) if void is None else ((owner < 0) & ~void)
    has_owner = (owner >= 0).any() if void is None else ((owner >= 0) & ~void).any()
    if not free.any() or not has_owner:
        return owner
    marks = np.where(free, 0, owner+2).astype(np.int32)     # 1 is the empty canvas; >= 2 are owners
    if void is not None:
        marks[void] = 1
    lab = to_lab(rgb)
    if d_flat:
        view = np.dstack([np.clip(lab[..., 0]*2, 0, 255), np.clip(lab[..., 1]+128, 0, 255), np.clip(lab[..., 2]+128, 0, 255)]).astype(np.uint8)
        cv.watershed(view, marks)
        out = np.where(free & (marks > 1), marks-2, owner)
    else:
        from skimage.segmentation import watershed

        d = np.clip(depth, 0, 1).astype(np.float32) * 255.0
        grad = np.zeros(free.shape, np.float32)
        for ch in (lab[..., 0]*2.0, lab[..., 1], lab[..., 2], d):
            gx = cv.Sobel(ch, cv.CV_32F, 1, 0, ksize=3, scale=0.25)
            gy = cv.Sobel(ch, cv.CV_32F, 0, 1, ksize=3, scale=0.25)
            np.maximum(grad, np.hypot(gx, gy), out=grad)
        scope = cv.dilate(free.astype(np.uint8), EIGHT) > 0
        filled = watershed(np.clip(np.rint(grad), 0, 255).astype(np.uint8), np.where(scope, marks, 0), mask=scope)
        out = np.where(free & (filled > 1), filled-2, owner)
    left = (out < 0) if void is None else ((out < 0) & ~void)
    if left.any():
        at = ndimage.distance_transform_edt(out < 0, return_distances=False, return_indices=True)
        out = np.where(left, out[tuple(at)], out)
    return out


def fill_rest(rgb, owner, depth, empty=None):
    """Every pixel still without owner goes to the neighbour the edges leave it to, using all three Lab colour channels and depth.

    `empty` canvas stays without owner. Runs only inside the padded window of each disconnected unowned region so 4K
    canvases avoid full-frame Lab/watershed allocations."""
    void = None if empty is None else np.asarray(empty, dtype=bool)
    free = (owner < 0) if void is None else ((owner < 0) & ~void)
    has_owner = (owner >= 0).any() if void is None else ((owner >= 0) & ~void).any()
    if not free.any() or not has_owner:
        return owner
    d_min, d_max = float(np.clip(depth, 0, 1).min()), float(np.clip(depth, 0, 1).max())
    d_flat = (d_max - d_min) * 255.0 < 1e-3
    h, w = owner.shape
    pad = 4
    # Group unowned pixels that lie within 2*pad of each other so independent regions never cross owned barriers.
    count, labels, stats, _ = cv.connectedComponentsWithStats(free.astype(np.uint8), connectivity=8)
    if count <= 1:
        return owner
    boxes = []
    for k in range(1, count):
        x, y, bw, bh = int(stats[k, cv.CC_STAT_LEFT]), int(stats[k, cv.CC_STAT_TOP]), int(stats[k, cv.CC_STAT_WIDTH]), int(stats[k, cv.CC_STAT_HEIGHT])
        boxes.append([max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)])
    boxes = merge_boxes(boxes)
    if len(boxes) == 1 and boxes[0] == [0, 0, w, h]:
        return _fill_rest_window(rgb, owner, depth, d_flat, void)
    out = owner.copy()
    for x0, y0, x1, y1 in boxes:
        win = (slice(y0, y1), slice(x0, x1))
        w_void = void[win] if void is not None else None
        w_has = (out[win] >= 0).any() if w_void is None else ((out[win] >= 0) & ~w_void).any()
        if not w_has:
            return _fill_rest_window(rgb, owner, depth, d_flat, void)
        out[win] = _fill_rest_window(rgb[win], out[win], depth[win], d_flat, w_void)
    return out


def on_paint(finds, empty):
    """(finds without the empty canvas, those that were mostly of it): a word for the backdrop is no thing of a cutout."""
    kept, told = [], []
    for f in finds:
        hard = f["mask"] > .5
        if np.count_nonzero(hard & empty) >= .5*max(1, np.count_nonzero(hard)):
            told.append(dict(word=f["word"], why="empty canvas", box=box(hard) if hard.any() else [0, 0, 1, 1]))
        else:
            win = nonzero_window(f["mask"])
            kept.append(dict(f, mask=place(np.where(empty[win], 0, f["mask"][win]), empty.shape, win)))
    return kept, told


def step_at(depth, a, b, zone=None, reach=12, beside=3):
    """How far `b` stands before `a` where they meet, each pixel against the nearest one over the border. A floor that
    runs into the distance has no step against the wall it meets, though its middle lies far from the wall's."""
    if zone is None:
        bw = nonzero_window(b)
        if bw[0].stop == 0:
            return 0.
        h, w = depth.shape
        wy0, wy1 = max(0, bw[0].start - reach), min(h, bw[0].stop + reach)
        wx0, wx1 = max(0, bw[1].start - reach), min(w, bw[1].stop + reach)
        b_pad = (slice(wy0, wy1), slice(wx0, wx1))
        meet = a[b_pad] & grow(b[b_pad], reach)
        mw = nonzero_window(meet)
        if mw[0].stop == 0:
            return 0.
        win = np.s_[max(0, wy0 + mw[0].start - reach):min(h, wy0 + mw[0].stop + reach),
                    max(0, wx0 + mw[1].start - reach):min(w, wx0 + mw[1].stop + reach)]
    else:
        win = window(zone, depth.shape, reach)
    a, b, depth = a[win], b[win], depth[win]
    one, two = a & ~grow(b, beside), b & ~grow(a, beside)
    if zone is not None:
        near = grow(zone[win], reach-4)
        one, two = one & near, two & near
    if min(one.sum(), two.sum()) < 12:
        one, two = a & grow(b, reach), b & grow(a, reach)
        if min(one.sum(), two.sum()) < 6:
            return 0.
    away, at = ndimage.distance_transform_edt(~two, return_indices=True)
    take = one & (away <= reach+2)
    if take.sum() < 6:
        return 0.
    return float(np.median(depth[at[0][take], at[1][take]]-depth[take]))


# -- 4. pieces ------------------------------------------------------------------------------------
def from_mask(mask):
    return cv.distanceTransform((~mask).astype(np.uint8), cv.DIST_L2, 5)


def bridge(a, b, owner, depth, deep_of, mine, away=from_mask, surfaces=(), need_ends=True, far_a=None):
    """The gap between two pieces: share filled by nearer things, its length, and the ends of both pieces beside it.
    A wall covers nothing that hangs on it: one of `surfaces` counts only where it lies clearly before both."""
    wa, wb = nonzero_window(a), nonzero_window(b)
    if wa[0].stop == 0 or wb[0].stop == 0:
        return 1., 0., None
    h, w = owner.shape
    far = far_a if far_a is not None else away(a)
    length = float(far[wb][b[wb]].min())
    tol = max(4., .15*length)
    side = max(6., .2*length)
    # Every pixel with far + back <= length + tol (and end_a with back <= length + side) lies within
    # box(b) padded by length + max(tol, side). Computing `back` inside `bwin` is exact since bwin holds all of b.
    pad = int(np.ceil(length + max(tol, side))) + 2
    by0, by1 = max(0, wb[0].start - pad), min(h, wb[0].stop + pad)
    bx0, bx1 = max(0, wb[1].start - pad), min(w, wb[1].stop + pad)
    bwin = (slice(by0, by1), slice(bx0, bx1))
    back_bw = from_mask(b[bwin]) if away is from_mask else away(b)[bwin]
    # Gap pixels also lie inside box(a) padded by length + tol, so intersect bwin with that box.
    gpad = int(np.ceil(length + tol)) + 2
    gy0, gy1 = max(by0, wa[0].start - gpad), min(by1, wa[0].stop + gpad)
    gx0, gx1 = max(bx0, wa[1].start - gpad), min(bx1, wa[1].stop + gpad)
    if gy0 >= gy1 or gx0 >= gx1:
        return 1., length, None
    gwin = (slice(gy0, gy1), slice(gx0, gx1))
    gb = (slice(gy0 - by0, gy1 - by0), slice(gx0 - bx0, gx1 - bx0))
    gap_w = (far[gwin] + back_bw[gb] <= length + tol) & ~a[gwin] & ~b[gwin]
    if not gap_w.any():
        return 1., length, None
    limit = max(np.median(depth[wa][a[wa]]), np.median(depth[wb][b[wb]]))
    owners = owner[gwin][gap_w]
    if callable(deep_of):
        near_ids = [int(k) for k in np.unique(owners) if k >= 0 and int(k) not in mine
                    and deep_of(int(k)) >= limit + (.02 if int(k) in surfaces else -.02)]
    else:
        near_ids = [k for k, d in deep_of.items() if k not in mine and d >= limit+(.02 if k in surfaces else -.02)]
    if near_ids:
        max_k = max(near_ids)
        lut = np.zeros(max_k + 1, dtype=bool)
        lut[near_ids] = True
        ok = (owners >= 0) & (owners <= max_k)
        nearer_share = float(lut[owners[ok]].sum()) / len(owners)
    else:
        nearer_share = 0.0
    if not need_ends:
        return nearer_share, length, None
    ay0, ay1 = max(by0, wa[0].start), min(by1, wa[0].stop)
    ax0, ax1 = max(bx0, wa[1].start), min(bx1, wa[1].stop)
    if ay0 < ay1 and ax0 < ax1:
        awin = (slice(ay0, ay1), slice(ax0, ax1))
        ab = (slice(ay0 - by0, ay1 - by0), slice(ax0 - bx0, ax1 - bx0))
        end_a = place(a[awin] & (back_bw[ab] <= length + side), (h, w), awin)
    else:
        end_a = np.zeros((h, w), bool)
    end_b = place(b[wb] & (far[wb] <= length + side), (h, w), wb)
    return nearer_share, length, (end_a, end_b)


def alike(lab, depth, one, two):
    """(colour distance, depth distance) of two pieces at the ends that face each other."""
    if min(one.sum(), two.sum()) < 12:
        return np.inf, np.inf
    pick = lambda m: lab[m][::max(1, int(m.sum())//500)]
    p, q = pick(one), pick(two)
    colour = max(np.median(cKDTree(p).query(q)[0]), np.median(cKDTree(q).query(p)[0]))
    return float(colour)+.5*float(np.linalg.norm(np.median(p, 0)-np.median(q, 0))), float(abs(np.median(depth[one])-np.median(depth[two])))


def pieces(rgb, rows, owner, depth):
    """Join what one cover cuts apart, separate what nothing cuts. Returns rows, owner and doubts."""
    lab, shape, doubts = to_lab(rgb), rgb.shape[:2], []
    small = max(1, round(max(shape)/512))
    lab_s, depth_s, owner_s = lab[::small, ::small], depth[::small, ::small], owner[::small, ::small].copy()
    least = max(30, LEAST*owner_s.size)
    # Separate: a find whose large pieces have nothing nearer between them is several things.
    deep_of = {k: float(np.median(depth_s[owner_s == k])) for k in np.unique(owner_s) if k >= 0}
    out = [dict(r) for r in rows]
    surfaces = {k for k, r in enumerate(rows) if r.get("role") == "scene"}
    for k in list(deep_of):
        if rows[k]["source"] == "caller":
            continue
        parts = sorted(apart(owner_s == k, max(least, REGION*owner_s.size)), key=lambda m: -m.sum())
        groups = []
        for part in parts:
            for g in groups:
                share, length, ends = bridge(g, part, owner_s, depth_s, deep_of, {k})
                near = length <= max(4, .03*max(owner_s.shape))
                if share >= .5 or near:
                    g |= part
                    break
            else:
                groups.append(part.copy())
        if len(groups) < 2 or rows[k].get("role") == "scene" or rows[k]["source"] == "unnamed" and len(groups) < 2:
            continue
        nearest = np.zeros(shape, np.int32)
        best_distance = np.full(shape, np.inf)
        for n, group in enumerate(groups):
            big = cv.resize(group.astype(np.uint8), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
            distance = ndimage.distance_transform_edt(~big)
            closer = distance < best_distance
            best_distance[closer] = distance[closer]
            nearest[closer] = n
        mine = owner == k
        for n in range(1, len(groups)):
            part = lean(mine & (nearest == n))
            new = dict(rows[k], mask=part, soft=lean(np.where(grow(part, 3), rows[k]["soft"], 0)), area=int(part.sum()),
                       box=box(part))
            out.append(new)
            owner[part] = len(out)-1
        owner_s = owner[::small, ::small].copy()
        deep_of = {j: float(np.median(depth_s[owner_s == j])) for j in np.unique(owner_s) if j >= 0}
    # Join: two rows of like surface with only nearer things between them.
    from layer_parts import runs as runs_into
    done, maps = set(), {}
    def away(k):
        if k not in maps:
            m = owner_s == k
            maps[k] = m, from_mask(m), int(m.sum())
        return maps[k]
    while True:
        ids = [k for k in np.unique(owner_s) if k >= 0]
        deep_of = {k: float(np.median(depth_s[owner_s == k])) for k in ids}
        best = None
        for n, i in enumerate(ids):
            for j in ids[n+1:]:
                if (i, j) in done or not akin(out[i], out[j]):
                    continue
                (a, far, size), (b, back, other) = away(i), away(j)
                if min(size, other) < 30 or far[b].min() > .5*max(owner_s.shape):
                    continue
                share, length, ends = bridge(a, b, owner_s, depth_s, deep_of, {i, j}, lambda m: far if m is a else back, surfaces)
                if ends is None or length < 1.5 or share < COVERED or length > .5*max(owner_s.shape):
                    done.add((i, j))
                    continue
                colour, step = alike(lab_s, depth_s, *ends)
                together = one_find(out[i], out[j], a, b, small)
                fits = colour <= JOIN_COLOUR and step <= JOIN_DEPTH
                if fits or together and step <= 2*JOIN_DEPTH:
                    if best is None or colour < best[0]:
                        best = colour, i, j
                    continue
                done.add((i, j))
                if (colour <= 3*JOIN_COLOUR and step <= JOIN_DEPTH
                        and "unnamed" not in (out[i]["source"], out[j]["source"])
                        and runs_into(a, b, ends) is True):
                    doubts.append(dict(about=[i, j], why="one or two", value=[round(colour, 1), round(step, 3), round(share, 2)]))
        if best is None:
            break
        _, i, j = best
        if (rank := lambda k: (SOURCES.index(out[k]["source"]), -out[k]["area"]))(j) < rank(i):
            i, j = j, i
        out[i]["words"] = {**out[j]["words"], **out[i]["words"]}
        out[i]["soft"] = lean(np.maximum(out[i]["soft"], out[j]["soft"]))
        out[i].setdefault("joined", []).append(box(owner == j))
        owner[owner == j], owner_s[owner_s == j] = i, i
        maps.pop(i, None), maps.pop(j, None)
        done = {d for d in done if i not in d and j not in d}
        doubts = [d for d in doubts if not {i, j} & set(d["about"])]
    return out, owner, doubts


def akin(a, b):
    """Two rows can be one thing when one word found both, or when one of them has no name yet."""
    if "caller" == a["source"] == b["source"] and (a["word"] != b["word"] or a.get("request") != b.get("request")):
        return False
    return bool(set(a["words"]) & set(b["words"])) or "unnamed" in (a["source"], b["source"])


def one_find(a, b, seen_a, seen_b, small):
    """Did the segmenter itself give both pieces in one mask?"""
    return any((soft[::small, ::small][other] > .5).mean() > .7 for soft, other in ((a["soft"], seen_b), (b["soft"], seen_a)))


# -- 5. what is seen through a thing -------------------------------------------------------------------
def _lab_bins(values):
    c0 = np.clip((values[:, 0].astype(np.float64) / 104.0 * 26.0).astype(np.intp), 0, 25)
    c1 = np.clip(((values[:, 1].astype(np.float64) + 60.0) / 120.0 * 24.0).astype(np.intp), 0, 23)
    c2 = np.clip(((values[:, 2].astype(np.float64) + 60.0) / 120.0 * 24.0).astype(np.intp), 0, 23)
    return c0 * 576 + c1 * 24 + c2


def _common_flat(lab_mask, at_idx):
    count = np.bincount(_lab_bins(lab_mask), minlength=26 * 24 * 24).astype(np.float64).reshape(26, 24, 24)
    count = ndimage.gaussian_filter(count, 1.)
    return count.ravel()[at_idx] / max(1e-9, count.sum())


def common(lab, mask, at):
    """How common each colour `at` is among the colours of `mask`: shares of a smoothed histogram of Lab."""
    return _common_flat(lab[mask], _lab_bins(at))


def seen_through(rgb, rows, owner, depth):
    """Give the gaps in leaves, lattices, spokes and handles to what is seen through them. Changes `owner`.

    A gap has a colour that is common beside the thing in something behind it and rare in the thing, a hard edge all
    round, looks like what lies right beside it, and the depth map falls away in it. On a scene with known layers this
    took the wrong owners from 9.7 to 8.5 %; coats, hair and shoes of the colour of their background stay whole."""
    lab, reach = None, int(.05*max(owner.shape))
    old = owner.copy()
    windows = ndimage.find_objects(old + 1, max_label=len(rows))
    middle, varying = {}, []
    for t, original in enumerate(windows):
        if original is None:
            continue
        values = depth[original][old[original] == t]
        middle[t] = float(np.median(values))
        if rows[t].get("role") != "scene" and not (
            np.isfinite(values[0]) and np.all(values == values[0])
        ):
            # A component and the rest of the same flat row have the same depth.
            # If the row is in front of the neighbour, its component cannot pass the midpoint test.
            varying.append(t)
    if not varying:
        return owner
    lab = to_lab(rgb)
    for t in varying:
        y, x = windows[t]
        win = np.s_[max(0, y.start-reach):y.stop+reach, max(0, x.start-reach):x.stop+reach]
        thing, own, seen, deep = old[win] == t, old[win], lab[win], depth[win]
        rim, band = grow(thing, 2) & ~thing, None
        best, who = np.zeros(thing.shape), np.full(thing.shape, -1)
        thing_idx = None
        for s in np.unique(own[rim]):
            if s < 0 or middle[int(s)] >= middle[t] or np.count_nonzero(rim & (own == s)) < 20:
                continue
            if band is None:
                band = grow(thing, reach//2)
            beside = (own == s) & band
            if beside.sum() < 200:
                continue
            if thing_idx is None:
                thing_idx = _lab_bins(seen[thing])
            # Gaps the map has seen are no colour of the thing. Not so before another thing: a trunk may stand before a trunk.
            solid = thing & (deep > (middle[int(s)]+middle[t])/2) if rows[s].get("role") == "scene" else thing
            share, rare = np.zeros(thing.shape), np.zeros(thing.shape)
            share[thing] = _common_flat(seen[beside], thing_idx)
            rare[thing] = _common_flat(seen[solid if solid.any() else thing], thing_idx)
            hit = thing & (share > GAP*rare) & (share > 2e-4) & (share > best)
            best[hit], who[hit] = share[hit], s
        if (who < 0).all():
            continue
        gap = (cv.medianBlur((who >= 0).astype(np.uint8), 3) > 0) & (who >= 0)
        count, groups, stats, _ = cv.connectedComponentsWithStats(gap.astype(np.uint8), connectivity=4)
        edge, soft = np.zeros(count), np.zeros(count)
        if count > 1:
            gh, gw = groups.shape
            for dy, dx in ((0, 3), (3, 0), (0, -3), (-3, 0)):
                over = np.roll(groups, (dy, dx), (0, 1))
                pick = thing & ~gap & (over > 0)
                if not pick.any():
                    continue
                py, px = np.nonzero(pick)
                sy = (py - dy) % gh
                sx = (px - dx) % gw
                step = np.linalg.norm(seen[py, px] - seen[sy, sx], axis=1)
                ov_p = over[py, px]
                edge += np.bincount(ov_p, minlength=count)
                soft += np.bincount(ov_p[step < HARD], minlength=count)
        for k in range(1, count):
            x, y, w, h, size = stats[k]
            if size < max(9, 2e-5*old.size) or soft[k] > .25*max(1, edge[k]):
                continue
            near = np.s_[max(0, y-reach):y+h+reach, max(0, x-reach):x+w+reach]
            here = groups[near] == k
            s = int(np.bincount(who[near][here]).argmax())
            behind, solid = own[near] == s, thing[near] & ~gap[near]
            if behind.sum() < 50 or not solid.any():
                continue
            back, front_, at = (float(np.median(deep[near][m])) for m in (behind, solid, here))
            if front_-back < .03 or at > (back+front_)/2:
                continue
            one, two = (seen[near][m][::max(1, int(m.sum())//n)] for m, n in ((behind, 600), (here, 200)))
            if np.median(cKDTree(one).query(two)[0]) <= 6 and np.linalg.norm(np.median(one, 0)-np.median(two, 0)) <= 24:
                owner[win][near][here] = s
    return owner


# -- all of it --------------------------------------------------------------------------------------
def settle(rgb, finds, depth, empty=None):
    """Rows (`name`, `word`, `mask` bool, `box`, `area`, `parent`, `depth`), doubts and what was dropped.

    Finds of role `shadow` or `reflection` lie on a surface and take no pixel from it: they come as rows after all
    others, `of` the thing they belong to. `empty` canvas (a mask) belongs to nobody."""
    from layer_discover import _iou

    shape = rgb.shape[:2]
    effects = ("shadow", "reflection")
    explicit = [f for f in finds if f.get("role_source") == "caller"
                and np.count_nonzero(f["mask"] > .5) >= smallest(f, shape)]
    # Gather sees solids only. Settle near-identical solid/cast and cast/cast conflicts here.
    finds = [f for f in finds if f.get("role_source") == "caller" or not any(
        (f.get("role") in effects or c["role"] in effects) and _iou(f["mask"], c["mask"]) >= SAME for c in explicit)]
    cast = [f for f in finds if f.get("role") in effects]
    rows, told = gather([f for f in finds if f.get("role") not in effects], shape)
    if empty is None:
        # "Watercolour" or "greenhouse" is the picture or its place and would hold all things in it. Of a known kind, like a
        # face seen close, it is one thing.
        for r in rows:
            if not r.get("role") and r["area"] >= FILLS*shape[0]*shape[1]:
                r.update(role="scene", role_source="geometry")
    lies = inside(rows)
    # The wall of a tower is the tower; a find without a step of depth is a part of its thing, found when that is taken apart.
    drawn = {i for i, r in enumerate(rows) if r["source"] != "caller"
             and any(lies[i, j] >= INSIDE and rows[j]["area"] > r["area"] and rows[j].get("role") != "scene" for j in range(len(rows)))
             and (r.get("role") == "scene" or flat(r, rows, depth))}
    # One plate of a stack is no drawing on it while the others are plates: what the finder calls alike is alike.
    drawn -= {i for i in drawn if rows[i].get("role") != "scene" and any(
        j not in drawn and j != i and rows[j]["area"] >= .3*rows[i]["area"] and rows[i]["area"] >= .3*rows[j]["area"]
        and lies[j, i] < INSIDE and set(rows[i]["words"]) & set(rows[j]["words"])
        and any(lies[i, k] >= INSIDE and lies[j, k] >= INSIDE and rows[k]["area"] > rows[i]["area"] for k in range(len(rows))) for j in range(len(rows)))}
    built = body(rows, lies)-drawn
    told += [dict(word=r["word"], why="a surface of a thing", box=r["box"]) if r.get("role") == "scene" else
             dict(word=r["word"], why=PART, box=r["box"], score=r["score"], source=r["source"], soft=r["soft"])
             for i, r in enumerate(rows) if i in drawn | built]
    rows = [r for i, r in enumerate(rows) if i not in drawn | built]
    owner = partition(rgb, rows, depth)
    rows, owner = unnamed(rgb, rows, owner, depth, empty)
    owner, void = fill_rest(rgb, owner, depth, empty), None
    if empty is not None and empty.any():       # it lies behind everything like a sky, and goes again below
        void = len(rows)
        rows, owner = [*rows, dict(word="empty", source="empty", words={}, role="scene", score=0., mask=empty, area=int(empty.sum()),
                                   soft=empty.astype(np.float32), box=box(empty))], np.where(empty, void, owner)
    rows, owner, doubts = pieces(rgb, rows, owner, depth)
    owner = seen_through(rgb, rows, owner, depth)
    final, where = [], {}
    windows = ndimage.find_objects(owner + 1, max_label=len(rows))
    for k, (row, win) in enumerate(zip(rows, windows)):
        if win is None or k == void:
            continue
        local = owner[win] == k
        area = int(local.sum())
        if area >= smallest(row, shape)/2 and not (row["source"] != "unnamed" and only_edges(local, int(np.count_nonzero(row["mask"])))):
            where[k] = len(final)
            mask = place(local, shape, win)
            original = row["mask"]
            raw = nonzero_window(original)
            whole = place(original[raw], shape, raw)
            whole[win] |= local
            final.append(dict(row, whole=whole, mask=mask, area=area,
                              box=[win[1].start, win[0].start, win[1].stop, win[0].stop]))
    if not final:
        mask = np.ones(shape, bool) if empty is None else ~empty
        final.append(dict(word="unnamed", source="unnamed", words={}, role=None, score=0., whole=mask,
                          mask=mask, soft=mask.astype(np.float32), area=int(mask.sum()), box=box(mask)))
    lost = [row for k, row in enumerate(rows) if k not in where and row["source"] not in ("unnamed", "empty")
            and not any(np.count_nonzero(row["mask"] & f["mask"]) >= SAME*f["area"] and row["word"] == f["word"] for f in final)]
    reassign = len(where) != len(rows) or np.any(owner < 0)
    if reassign:
        keep = np.full(len(rows)+1, -1, dtype=owner.dtype)
        for k, n in where.items():
            keep[k] = n
        owner = fill_rest(rgb, keep[owner], depth, empty) if where else np.where(final[0]["mask"], 0, -1)
        windows = ndimage.find_objects(owner + 1, max_label=len(final))
    for n, (row, win) in enumerate(zip(final, windows)):
        if reassign:
            local = owner[win] == n
            row["mask"] = place(local, shape, win)
            row["area"] = int(local.sum())
            row["box"] = [win[1].start, win[0].start, win[1].stop, win[0].stop]
        values = depth[win][row["mask"][win]]
        row["depth"] = [round(float(np.percentile(values, q)), 3) for q in (10, 90)]
    lying, more = cast_of(rgb, cast, final, depth)
    told += more
    things = len(final)
    final += lying
    names = {}
    for row in final:
        names.setdefault(row.pop("called", None) or named(row["word"]), []).append(row)
    taken = set(names)
    for name, group in names.items():
        for k, row in enumerate(sorted(group, key=lambda r: r["box"][0]), 1):
            row["name"] = name if len(group) == 1 else next(f"{name}_{n}" for n in range(k, 999) if f"{name}_{n}" not in taken)
            taken.add(row["name"])
    for row in lost:
        parts = [f["name"] for f in final[:things] if np.count_nonzero(f["mask"] & row["mask"]) >= .1*row["area"]]
        told.append(dict(word=row["word"], why="others hold all of it", box=row["box"], of=parts, score=row["score"], source=row["source"], mask=row["whole"] if "whole" in row else row["mask"],
                         called=row.get("called")))
    surfaces(final[:things], depth)
    declared = {r["name"]: r["parent"] for r in final[:things] if r.get("parent") in taken and r["parent"] != r["name"]}
    carriers(final[:things])
    by_name = {r["name"]: r for r in final[:things]}
    for name, parent in declared.items():
        seen = {name}
        ancestor = parent
        while ancestor in by_name and ancestor not in seen:
            seen.add(ancestor)
            ancestor = by_name[ancestor].get("parent")
        if parent in by_name and ancestor not in seen:
            by_name[name]["parent"] = parent
    for row in final[things:]:
        row["parent"], row["of"] = None, row["of"]["name"] if row["of"] is not None else None
    doubts = [dict(d, about=[final[where[k]]["name"] for k in d["about"]]) for d in doubts if all(k in where for k in d["about"])]
    return final, doubts, told


def mirrored(rgb, thing, mask):
    """How well a surface repeats the thing above it upside down: best correlation of its lights over the mirror lines."""
    grey = to_lab(rgb)[..., 0]
    x0, y0, x1, y1 = box(mask)
    tx0, ty0, tx1, ty1 = box(thing)
    best = 0.
    for line in range(ty1-(ty1-ty0)//6, min(ty1+(ty1-ty0)//8, rgb.shape[0]), 2):
        ys, xs = np.nonzero(mask)
        up = 2*line-ys
        ok = (up >= 0) & (ys > line)
        ys, xs, up = ys[ok], xs[ok], up[ok]
        hit = thing[up, xs]
        if hit.sum() < max(200, .3*mask.sum()):
            continue
        a, b = grey[ys[hit], xs[hit]], grey[up[hit], xs[hit]]
        if a.std() > 1 and b.std() > 1:
            best = max(best, float(np.corrcoef(a, b)[0, 1])*min(1., hit.sum()/max(1, ok.sum())/.6))
    return best


AS_WELL = .9         # of the best find's score: another find fits the caller's phrase as well
MANY = 3             # finds from which a caller's phrase no longer names each one
GAP = 4.             # times as common a colour must be behind a thing as in it to be a gap
HARD = 12.           # colour step (dE) at the edge of a gap
ONE_THING = .02      # depth step from which two unnamed neighbours are two things
BUILT_OF = 3         # least finds of one word that can be the body of a thing
RIM = .4             # least share of the thing's outline they hold together
FLAT_BY = .03         # of the map's range: farther from its plane a pixel is no part of it
MIRROR = .3          # least likeness of a reflection to its thing
SHADE = .55          # least share of a shadow's edge along which its inside is the darker side


def cast_of(rgb, finds, rows, depth):
    """Shadow and reflection rows, each with the thing it belongs to, and what turned out to be neither."""
    if not finds:
        return [], []
    from layer_mirror import fit

    lab, out, told = to_lab(rgb), [], []
    things = [r for r in rows if r.get("role") != "scene"]
    whole = {id(r): r["mask"] for r in things}
    for r in things:                                # what a thing carries mirrors and shades with it
        if r.get("parent") is None:
            whole[id(r)] = r["whole"] | r["mask"]
    for find in sorted(finds, key=lambda f: -f["score"]):
        mask = find["mask"] > .5
        if mask.sum() < smallest(find, mask.shape):
            told.append(dict(word=find["word"], why="too small", box=box(mask) if mask.any() else [0, 0, 1, 1]))
            continue
        if any((mask & o["mask"]).sum() > .5*min(mask.sum(), o["area"]) for o in out):
            continue
        near = grow(mask, max(6, mask.shape[0]//60))
        # What it lies on throws nothing here, and only there light and shade can be compared.
        # For reflections, a merged caster mask may still hold its mirror image, so keep every thing in candidates.
        ground = max(rows, key=lambda r: np.count_nonzero(r["mask"] & mask))
        if find["role"] == "reflection":
            touch = [(np.count_nonzero(whole[id(r)] & near), r) for r in things]
        else:
            touch = [(np.count_nonzero(whole[id(r)] & near & ~ground["mask"]), r) for r in things if r is not ground]
        mirror = None
        if find["role"] == "reflection":
            candidates = [r for n, r in sorted(touch, key=lambda hit: -hit[0])[:5] if n >= 20 and r["area"] > .2*mask.sum()]
            proposals = [(fit(rgb, whole[id(r)], proposal=mask), r) for r in candidates]
            matches = [(m["likeness"], r, m) for m, r in proposals
                       if m is not None and np.count_nonzero(mask & m["support"]) >= .2 * min(int(mask.sum()), int(m["support"].sum()))]
            if matches:
                _, thing, mirror = max(matches, key=lambda match: match[0])
                mask = mirror["support"]
                taken = mirror["from_caster"] & thing["mask"]
                ring = grow(mask, 8) & ~mask
                nearby = [(np.count_nonzero(r["mask"] & ring), r) for r in rows if r.get("role") == "scene"]
                pixels, surface = max(nearby, default=(0, None), key=lambda match: match[0])
                if taken.any() and pixels and (thing["mask"] & ~taken).any():
                    thing["mask"] = thing["mask"] & ~taken
                    thing["whole"] = thing["whole"] & ~mirror["from_caster"]
                    thing["soft"] = np.where(taken, 0, thing["soft"])
                    surface["mask"] = surface["mask"] | taken
                    surface["whole"] = surface["whole"] | taken
                    surface["soft"] = np.where(taken, 1, surface["soft"])
                    for r in (thing, surface):
                        r["area"], r["box"] = int(r["mask"].sum()), box(r["mask"])
                        r["depth"] = [round(float(np.percentile(depth[r["mask"]], q)), 3) for q in (10, 90)]
                    whole[id(thing)] = thing["whole"]
            else:
                fits = [(mirrored(rgb, whole[id(r)], mask), r) for r in candidates]
                like, thing = max(fits, key=lambda f: f[0], default=(0, None))
                if like < MIRROR:
                    told.append(dict(word=find["word"], why="mirrors nothing", box=box(mask), value=round(like, 2)))
                    continue
        else:
            deep, far = cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, 5), from_mask(mask)
            edge = min(4., .4*float(deep.max()))                # a soft edge says nothing; that of a thin shadow is thin
            inner, outer = (deep > edge) & (deep < 14), (far > edge+1) & (far < 14)
            enough = min(40, .2*mask.sum())
            outer &= ground["mask"]
            inner &= ground["mask"]
            count, thing = max(touch, key=lambda t: t[0], default=(0, None))
            if min(outer.sum(), inner.sum()) < enough or count < min(20, .5*enough):
                told.append(dict(word=find["word"], why="touches no thing", box=box(mask)))
                continue
            at = ndimage.distance_transform_edt(~inner, return_distances=False, return_indices=True)
            darker = lab[..., 0][outer] > lab[..., 0][at[0][outer], at[1][outer]]+1
            if darker.mean() < (max(SHADE, .75) if count < 20 else SHADE):
                told.append(dict(word=find["word"], why="not darker than its ground", box=box(mask), value=round(float(darker.mean()), 2)))
                continue
            if count < 20:
                thing = None
        if thing is not None and mirror is None:
            mask &= ~whole[id(thing)]
        if mask.sum() < smallest(find, mask.shape):
            told.append(dict(word=find["word"], why="too small", box=box(mask) if mask.any() else [0, 0, 1, 1]))
            continue
        values = depth[mask]
        called = f"{find['role']}_of_{thing_name(thing)}" if thing is not None else "cast_shadow"
        out.append(dict(word=find["word"], called=called, source=find["source"], words={find["word"]: find["score"]},
                        role_source=find.get("role_source") or "word",
                        role=find["role"], score=find["score"], mask=mask, soft=find["mask"], whole=mask, area=int(mask.sum()), box=box(mask),
                        of=thing, depth=[round(float(np.percentile(values, q)), 3) for q in (10, 90)],
                        **({"mirror_line": mirror["line"]} if mirror else {})))
    return out, told


def thing_name(row):
    return named(row["word"])


def flat(row, rows, depth, limit=.008):
    """A find inside another thing without any step of depth around it is drawn on it, like a window on a train."""
    around = grow(row["mask"], 9) & ~row["mask"]
    return bool(around.any()) and abs(step_at(depth, around, row["mask"])) < limit


def there(place, at, shape, middle=(.5, .5)):
    """How far a box lies on the side the caller's field `place` names, from the picture's middle: None where it does not, or where
    `place` holds no such word. Of several things the left one lies left of their `middle`, wherever they all are."""
    x, y = (at[0]+at[2])/2/shape[1], (at[1]+at[3])/2/shape[0]
    away = lambda mx, my: {"left": mx-x, "right": x-mx, "top": my-y, "bottom": y-my, "front": y-my, "middle": .2-abs(x-mx), "centre": .2-abs(x-mx)}
    first, second = away(.5, .5), away(*middle)
    asked = [w for w in str(place or "").lower().split() if w in first]
    if not asked or any(max(first[w], second[w]) <= 0 for w in asked):
        return None
    return sum(max(first[w], second[w]) for w in asked)


def fitting(ask, found, shape):
    """[((overlap with its box, how far on its side), find)] of those in `found` (with "box") that lie where `ask` says."""
    middle = np.mean([(c["box"][0]+c["box"][2], c["box"][1]+c["box"][3]) for c in found] or [shape[::-1]], axis=0)/2/shape[::-1]
    at = [((_box_iou(ask.get("aim"), c["box"]), there(ask.get("place"), c["box"], shape, middle)), c) for c in found]
    return [((over, side or 0.), c) for (over, side), c in at if (over > 0 or not ask.get("aim")) and (side is not None or not ask.get("place"))]


def placed_only(finds, shape):
    """`finds` without those of a word that the caller asked for only at certain places (`at`, `place`) and that lie elsewhere.
    For a search with `only`: "the object in the hands" at one box is one thing, not all forty that the finder calls so."""
    asks = {f["word"]: f.get("requests") or [f] for f in finds if f.get("source") == "caller"}
    drop = set()
    for word, some in asks.items():
        if not all(a.get("aim") or a.get("place") for a in some):
            continue
        ours = [{"box": box(f["mask"] > .5), "score": f["score"], "find": f} for f in finds if f["word"] == word and (f["mask"] > .5).any()]
        pairs = [((*fit, c["score"], -n), n, c) for n, ask in enumerate(some) for fit, c in fitting(ask, ours, shape)]
        met, held = set(), set()
        for _, n, c in sorted(pairs, key=lambda p: p[0], reverse=True):
            if n not in met and id(c["find"]) not in held:
                met.add(n), held.add(id(c["find"]))
        drop |= {id(c["find"]) for c in ours} - held
    return [f for f in finds if id(f) not in drop]


def requested(rows, finds, shape, as_said):
    """Give each request of the caller's its find, in place: a word may carry several (`requests`), each with its own box (`aim`),
    `place`, name and fields. One with a box or a place takes the one find that fits it best, and its name goes nowhere else.
    Returns what found nothing where it was asked for."""
    asks = {}
    for f in finds:
        if f["source"] == "caller" and f["word"] not in asks:
            asks[f["word"]] = [dict(f, **ask) for ask in f.get("requests") or [{}]]
    def give(c, word, n):
        said = as_said(asks[word][n])
        if not said["role"] or c["role_source"] == "caller" and said["role_source"] != "caller":
            said.update(role=c["role"], role_source=c["role_source"])
        c.update(said, request=(word, n))
    placed = {(word, n) for word, some in asks.items() for n, a in enumerate(some) if a.get("aim") or a.get("place")}
    pairs = []
    for word, n in placed:
        some = [c for c in rows if word in c["said"]]
        pairs += [((*fit, c["said"][word]["score"], -n), word, n, c) for fit, c in fitting(asks[word][n], some, shape)]
    held, met = set(), set()
    for _, word, n, c in sorted(pairs, key=lambda p: p[0], reverse=True):
        if (word, n) not in met and id(c) not in held:
            met.add((word, n)), held.add(id(c))
            give(c, word, n)
    told = [dict(word=word, why="nothing found at that place", request=(word, n), box=[int(v) for v in asks[word][n].get("aim") or (0, 0, *shape[::-1])])
            for word, n in sorted(placed-met)]
    rest = [c for c in rows if id(c) not in held and c["source"] == "caller"]
    # A phrase that catches many things means the best of them; the others go by a plainer word, as do all that no request is
    # left for. Things that fit it equally well all keep it.
    for word, some in asks.items():
        left = [n for n in range(len(some)) if (word, n) not in placed]
        group = sorted((c for c in rest if c["word"] == word), key=lambda c: -c["words"][word])
        for k, c in enumerate(group):
            n = left[0] if len(left) == 1 else left[k] if k < len(left) else None
            if n is None:
                c.update(called=None, stratum=None, part=None, parent=None, part_of=None, beneath_say=None)
            else:
                give(c, word, n)
                if some[n].get("name") or k == 0 or len(group) < MANY or c["words"][word] >= AS_WELL*group[0]["words"][word]:
                    continue
            plain = {w: v for w, v in c["words"].items() if len(w.split()) < len(word.split())}
            if plain:
                c["word"] = max(plain, key=plain.get)
    # Two phrases of the caller's found the same two things: each names one of them, the one it fits best.
    for word, some in asks.items():
        left = [n for n in range(len(some)) if (word, n) not in placed]
        spare = [c for c in rest if word in c["said"] and sum(o["word"] == c["word"] for o in rows) > 1]
        if left and spare and not any(c["word"] == word for c in rows):
            give(max(spare, key=lambda c: c["words"][word]), word, left[0])
    return told


def _box_iou(a, b):
    if a is None or b is None or len(a) != 4 or len(b) != 4:
        return 0.0
    ix, iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def body(rows, lies):
    """Finds of one word that make up the outline of a larger thing are what it is built of, like the stones of an
    arch or the books of a pile: its parts. What a thing holds, like books on a shelf, leaves the outline to it. The caller's
    own finds always stay things."""
    out = set()
    for t, thing in enumerate(rows):
        if thing.get("role") == "scene":
            continue
        groups = {}
        for i, r in enumerate(rows):
            if r["source"] != "caller" and i != t and r["area"] < SAME*thing["area"] and lies[i, t] >= INSIDE:
                groups.setdefault(r["word"], []).append(i)
        # No rim geometry is needed if nothing can qualify under the existing rule.
        parts = [members for members in groups.values() if len(members) >= BUILT_OF]
        if not parts:
            continue
        x0, y0, x1, y1 = thing["box"]
        win = np.s_[max(0, y0-3):y1+3, max(0, x0-3):x1+3]
        here = thing["mask"][win]
        rim = here & (from_mask(~here) <= 2)
        need = RIM*np.count_nonzero(rim)
        for members in parts:
            held = np.any([rows[i]["mask"][win] for i in members], axis=0)
            if np.count_nonzero(rim & grow(held, 2)) >= need:
                out.update(members)
    return out


def plane(depth, mask):
    """The plane a mask lies in: how the depth rises to the right and downwards over the whole picture, the share of its
    pixels within `FLAT_BY` of it, and how far it rises within the largest piece, 0 when that piece slopes another way:
    any two stones share a plane. A plane in space is a plane in a map of this kind, near and far alike."""
    win = nonzero_window(mask)
    crop = mask[win]

    def fit(part):
        ys, xs = np.nonzero(part)
        if len(ys) > 20000:
            pick = np.random.default_rng(0).choice(len(ys), 20000, replace=False)
            ys, xs = ys[pick], xs[pick]
        ys, xs = ys + win[0].start, xs + win[1].start
        at, value = np.c_[xs/mask.shape[1], ys/mask.shape[0], np.ones(len(xs))], depth[ys, xs]
        weight, to, off = np.ones(len(xs)), np.zeros(3), np.zeros(len(xs))
        for _ in range(8):                              # what stands before it by mistake shall not tilt it
            to = np.linalg.lstsq(at*weight[:, None], value*weight, rcond=None)[0]
            off = np.abs(value-at@to)
            weight = 1/np.sqrt(1+(off/.02)**2)
        return to[:2], float((off < FLAT_BY).mean())

    _, lab, stats, _ = cv.connectedComponentsWithStats(crop.astype(np.uint8), connectivity=8)
    big = 1+int(stats[1:, cv.CC_STAT_AREA].argmax())
    slope, flat = fit(crop)
    own, _ = fit(lab == big)
    rise = abs(slope[0])*stats[big, cv.CC_STAT_WIDTH]/mask.shape[1]+abs(slope[1])*stats[big, cv.CC_STAT_HEIGHT]/mask.shape[0]
    same = np.linalg.norm(own-slope) <= .5*np.linalg.norm(slope)
    return float(slope[0]), float(slope[1]), flat, float(rise)*same


def surface(row, rows, depth):
    """Whether a row is ground, wall or ceiling by its form: True, False, or None when the map cannot say.

    A surface is flat, reaches the frame or carries things, and has nothing behind it. At the far end of the map all is
    flat, and a rug is as flat as its floor: there only the word can tell."""
    mask = row["mask"]
    height, width = mask.shape
    win = nonzero_window(mask)
    level_values = depth[win][mask[win]]
    if level_values.size and 0 <= level_values[0] <= 1 and np.all(level_values == level_values[0]):
        return None
    right, down, flat, rise = plane(depth, mask)
    edge = [int(np.count_nonzero(side)) for side in (mask[0], mask[-1], mask[:, 0], mask[:, -1])]
    frame, slope = sum(edge)/(2*(height+width)), float(np.hypot(right, down))
    x0, y0, x1, y1 = box(mask)
    if flat < .6 and frame < .02:
        return False
    # What hardly rises lies within FLAT_BY of a plane whatever its form.
    if flat < .9 or rise < 4*FLAT_BY or (np.median(depth[mask]) < .05 and slope < .15):
        return None
    rim = grow(mask, 3) & ~mask
    before = behind = 0
    beyond = False                                      # the far end seen past its edge: a house, not a wall
    for other in rows:
        touch = np.count_nonzero(other["mask"] & rim) if other is not row else 0
        if touch <= 20:
            continue
        step = step_at(depth, mask, other["mask"])
        before, behind = before+(step > .03), behind+(step < -.03)
        beyond |= touch >= .03*np.count_nonzero(rim) and np.median(depth[other["mask"]]) < .02
        ox0, oy0, ox1, oy1 = box(other["mask"])         # by its extent: a rug may hide most of its floor
        if touch >= .4*np.count_nonzero(rim) and abs(step) < .045 and (ox1-ox0)*(oy1-oy0) > (x1-x0)*(y1-y0):
            return None
    level = abs(down) >= 1.2*abs(right) and abs(down) >= .5
    if level and down > 0:
        return True if behind <= before and (frame >= .05 or (x1-x0 >= .3*width and before >= 2)) else None
    if level:
        return True if edge[0] else None
    return True if not behind and not beyond and edge[0] >= .05*width and mask.mean() > .01 else None


def surfaces(rows, depth):
    """Set the role of every row by its form; the word decides only where the form cannot."""
    seen = [surface(r, rows, depth) for r in rows]
    for row, is_surface in zip(rows, seen):
        if is_surface is not None and row.get("role") not in ("character", "clothing", "shadow", "reflection", "effect"):
            role = "scene" if is_surface else "object" if row.get("role") == "scene" else row.get("role")
            if role != row.get("role"):
                row.update(role=role, role_source="geometry")
        row["surface"] = is_surface


def carriers(rows):
    """A thing seen wholly within the outline of another is carried by the smallest such one."""
    whole_sizes = [int(np.count_nonzero(r["whole"])) for r in rows]
    parents = {}
    for i, carrier in enumerate(rows):
        if carrier.get("role") == "scene":
            continue
        children = [j for j, row in enumerate(rows) if whole_sizes[j] < whole_sizes[i]
                    and (j not in parents or whole_sizes[i] < whole_sizes[parents[j]])]
        if not children:
            continue
        win = window(carrier["whole"], carrier["whole"].shape, 4)
        closed = cv.morphologyEx(carrier["whole"][win].astype(np.uint8), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for j in children:
            child = rows[j]
            if np.count_nonzero(closed[child["mask"][win]]) >= INSIDE * child["area"]:
                parents[j] = i
    for i, row in enumerate(rows):
        row["parent"] = rows[parents[i]]["name"] if i in parents else None


def _lookup_piece_mask(piece_ref, shape, names, owner, pieces=None):
    """Resolve `piece` by int preview number (matching L<n> or 1-based index), string id ('L18'), or layer name."""
    h, w = shape
    if pieces is not None:
        if isinstance(pieces, dict):
            candidates = [piece_ref]
            if isinstance(piece_ref, int):
                candidates.extend([f"L{piece_ref}", str(piece_ref)])
            elif isinstance(piece_ref, str):
                s = piece_ref.strip()
                candidates.append(s)
                if s.upper().startswith("L") and s[1:].isdigit():
                    candidates.extend([int(s[1:]), s.upper(), s.lower()])
                elif s.isdigit():
                    candidates.extend([int(s), f"L{s}"])
            for key in candidates:
                if key in pieces:
                    val = pieces[key]
                    m = val["mask"] if isinstance(val, dict) else val
                    return np.asarray(m, dtype=bool)
        elif isinstance(pieces, (list, tuple)):
            s = str(piece_ref).strip()
            numeric = s[1:] if s.upper().startswith("L") else s
            wanted_id = f"L{int(numeric)}" if numeric.isdigit() else s
            for item in pieces:
                if isinstance(item, dict) and (str(item.get("id", "")).upper() == wanted_id.upper()
                                               or item.get("name") == s):
                    return np.asarray(item["mask"], dtype=bool)
            if numeric.isdigit() and not any(isinstance(item, dict) and item.get("id") for item in pieces):
                idx = int(numeric) - 1
                if 0 <= idx < len(pieces):
                    item = pieces[idx]
                    return np.asarray(item["mask"] if isinstance(item, dict) else item, dtype=bool)
    if isinstance(piece_ref, str) and piece_ref in names:
        return owner == names.index(piece_ref)
    raise ValueError(f"unknown piece reference {piece_ref!r}")


def _colour_region_from_point(picture, cc_mask, x: int, y: int, *, tolerance: float = 22.0):
    """Colour-and-edge-bounded region grow inside `cc_mask` starting from `(x, y)`."""
    from collections import deque

    h, w = cc_mask.shape
    lab = to_lab(np.asarray(picture, dtype=np.uint8)[..., :3])
    seed_lab = lab[y, x]
    # Limit to local pixels within `tolerance` Lab of seed (or connected through low step <= 0.8*tol)
    d_seed = np.linalg.norm(lab - seed_lab, axis=-1)
    step_lim = max(8.0, float(tolerance) * 0.78)
    eligible = cc_mask & (d_seed <= float(tolerance))
    eligible[y, x] = True
    # 8-connected BFS checking step between adjacent pixels so strong ink outlines stop the grow
    visited = np.zeros((h, w), dtype=bool)
    visited[y, x] = True
    q = deque([(y, x)])
    while q:
        cy, cx = q.popleft()
        c_lab = lab[cy, cx]
        for dy in (-1, 0, 1):
            ny = cy + dy
            if ny < 0 or ny >= h:
                continue
            for dx in (-1, 0, 1):
                nx = cx + dx
                if (dy == 0 and dx == 0) or nx < 0 or nx >= w or visited[ny, nx] or not eligible[ny, nx]:
                    continue
                if float(np.linalg.norm(lab[ny, nx] - c_lab)) <= step_lim:
                    visited[ny, nx] = True
                    q.append((ny, nx))
    # Fill tiny enclosed hatching/highlight holes inside the grown patch (kept strictly inside cc_mask)
    filled = ndimage.binary_fill_holes(visited) & cc_mask
    return filled


def select_piece(picture, owner, names, move: dict, *, pieces=None, scene=()):
    """Resolve one `give_to` move (`piece`, `point`/`points`, `box`/`boxes`, `mask`, optional `from`) to a bool (H, W) mask.

    Shared by finder proposals (`layerfind`) and finished `LayerSet`s (`layerwork` / `layer_rounds`).
    """
    from PIL import Image

    own = np.asarray(owner, dtype=np.int32)
    h, w = own.shape
    to_name = str(move.get("to") or "").strip()
    if to_name and to_name not in names:
        raise ValueError(f"target part/layer {to_name!r} is not in {', '.join(names)}")
    to_idx = names.index(to_name) if to_name in names else -1

    from_name = move.get("from")
    from_idx = None
    if from_name is not None:
        from_name = str(from_name)
        if from_name not in names:
            raise ValueError(f"source part/layer {from_name!r} is not in {', '.join(names)}")
        from_idx = names.index(from_name)

    sel = np.zeros((h, w), dtype=bool)
    had_selector = False

    if move.get("piece") is not None:
        had_selector = True
        pm = _lookup_piece_mask(move["piece"], (h, w), names, own, pieces=pieces)
        if pm.shape != (h, w):
            raise ValueError(f"piece mask shape {pm.shape} does not match {(h, w)}")
        sel |= pm

    if move.get("mask") is not None:
        had_selector = True
        raw = move["mask"]
        if isinstance(raw, (str, Path)):
            with Image.open(raw) as im:
                m = np.asarray(im.convert("L"), dtype=np.uint8) >= 128
        else:
            arr = np.asarray(raw)
            m = (arr[..., -1] if arr.ndim == 3 else arr) > 0
        if m.shape != (h, w):
            raise ValueError(f"mask shape {m.shape} does not match {(h, w)}")
        sel |= m

    boxes = []
    if move.get("box") is not None:
        boxes.append(move["box"])
    for b in move.get("boxes") or ():
        boxes.append(b)
    box_mask = np.zeros((h, w), dtype=bool)
    for b in boxes:
        x0, y0, x1, y1 = (int(round(float(v))) for v in b)
        x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
        y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
        if x1 > x0 and y1 > y0:
            box_mask[y0:y1, x0:x1] = True

    pts = []
    if move.get("point") is not None:
        pts.append(move["point"])
    for p in move.get("points") or ():
        pts.append(p)

    if pts:
        had_selector = True
        tol = move.get("tolerance")
        for pt in pts:
            px, py = (int(round(float(v))) for v in pt)
            if not (0 <= px < w and 0 <= py < h):
                raise ValueError(f"give_to point {pt} is outside the picture")
            cur = from_idx if from_idx is not None else int(own[py, px])
            if cur < 0:
                raise ValueError(f"give_to point {pt} is not on an owned part")
            domain = (own == cur)
            if boxes:
                domain = domain & box_mask
            if not domain[py, px]:
                raise ValueError(f"give_to point {pt} is not on source part {from_name!r}")
            if from_idx is None and not boxes and names[cur] in scene:
                raise ValueError(f"give_to point {pt} is on ground layer {names[cur]!r}; give a box or an explicit from")
            _, cc_lab = cv.connectedComponents(domain.astype(np.uint8), connectivity=8)
            cc_id = int(cc_lab[py, px])
            cc = cc_lab == cc_id
            if tol is not None and picture is not None:
                cc = _colour_region_from_point(picture, cc, px, py, tolerance=float(tol))
            sel |= cc
    elif boxes:
        had_selector = True
        if from_idx is not None:
            sel |= box_mask & (own == from_idx)
        else:
            sel |= box_mask & (own != to_idx)

    if not had_selector:
        raise ValueError("give_to entry needs one of `piece`, `point`/`points`, `box`/`boxes`, or `mask`")
    if from_idx is not None:
        sel &= own == from_idx
    if not sel.any():
        raise ValueError("give_to selection contains no pixels")
    return sel


def _norm_give_to_moves(moves) -> list[dict]:
    if moves is None:
        return []
    if isinstance(moves, dict):
        return [moves]
    if isinstance(moves, (list, tuple)):
        return [dict(m) for m in moves]
    raise ValueError(f"unsupported give_to value: {moves!r}")


def give_to_owners(picture, owner, names, moves, *, pieces=None, scene=()):
    """Reassign pixels in an integer owner map (`layerfind` / `layer_rounds`) via one or more `give_to` dicts."""
    out = np.asarray(owner, dtype=np.int32).copy()
    names = list(names)
    details = []
    total = 0
    for move in _norm_give_to_moves(moves):
        to_name = str(move.get("to") or "").strip()
        if to_name not in names:
            raise ValueError(f"target part {to_name!r} is not in {', '.join(names)}")
        to_idx = names.index(to_name)
        sel = select_piece(picture, out, names, move, pieces=pieces, scene=scene)
        moved = int(np.count_nonzero(sel & (out != to_idx)))
        if not moved:
            raise ValueError(f"give_to selection already belongs to {to_name!r}")
        out[sel] = to_idx
        total += moved
        details.append({"to": to_name, "moved_px": moved})
    return out, {"moves": details, "moved_px": total}


def give_to_layers(layers, picture, moves, *, pieces=None):
    """Reassign mis-owned pixels in a finished `LayerSet` in one call while keeping the resting picture exact.

    Layers above `to` are cleared on the moved pixels so `to` shows through; previous non-scene owners
    below `to` are also cleared on the moved pixels so no duplicate copy stays behind; `to` receives
    the exact source pixels (`made=0`). Returns `(new_layers, report)`.
    """
    import layer_cleanup

    out = layers.copy()
    pic = np.asarray(picture, dtype=np.uint8)
    src_rgb = pic[..., :3]
    src_a = pic[..., 3] if pic.shape[2] == 4 else np.full(src_rgb.shape[:2], 255, dtype=np.uint8)
    h, w = src_rgb.shape[:2]

    order = out.ordered()
    names = [la.name for la in order]
    roles = {p["name"]: p.get("role") for p in ((out.tree or {}).get("parts") or ())}
    scene = {la.name for la in order if la.name == "background" or la.role == "background" or roles.get(la.name) == "scene"}

    # Topmost visible owner per pixel (normal visible layers from back to front)
    owner = np.full((h, w), -1, dtype=np.int32)
    for idx, la in enumerate(order):
        if la.visible and la.blend == "normal":
            owner[la.alpha > 0] = idx

    details = []
    total = 0
    changed_layers: set[str] = set()
    moved_region = np.zeros((h, w), dtype=bool)
    for move in _norm_give_to_moves(moves):
        to_name = str(move.get("to") or "").strip()
        if to_name not in names:
            raise ValueError(f"target layer {to_name!r} is not in {', '.join(names)}")
        to_idx = names.index(to_name)
        to_layer = order[to_idx]
        if not to_layer.visible or to_layer.blend != "normal":
            raise ValueError(f"target layer {to_name!r} must be visible and use normal blending")
        move_pieces = pieces
        if move_pieces is None and move.get("piece") is not None:
            move_pieces = {la.id: owner == idx for idx, la in enumerate(order) if la.id}
        sel = select_piece(src_rgb, owner, names, move, pieces=move_pieces, scene=scene) & (owner != to_idx)
        moved = int(np.count_nonzero(sel))
        if not moved:
            raise ValueError(f"give_to selection already belongs to {to_name!r}")
        moved_region |= sel
        if moved:
            # Clear layers above `to` on `sel`
            for k in range(to_idx + 1, len(order)):
                la = order[k]
                if la.visible and la.blend == "normal":
                    hit = sel & (la.alpha > 0)
                    if hit.any():
                        la.rgba[hit] = 0
                        if la.made is not None:
                            la.made[hit] = 0
                            la.completed = la.made > 0
                        changed_layers.add(la.name)
            # Clear previous non-scene owners below `to` on `sel` so no stale duplicate remains
            for k in range(0, to_idx):
                la = order[k]
                if not la.visible or la.blend != "normal":
                    continue
                is_scene = la.name == "background" or la.role == "background" or roles.get(la.name) == "scene"
                if is_scene:
                    continue
                hit = sel & (owner == k)
                if hit.any():
                    la.rgba[hit] = 0
                    if la.made is not None:
                        la.made[hit] = 0
                        la.completed = la.made > 0
                    changed_layers.add(la.name)
            # Give exact source pixels to `to`
            to_layer.rgba[sel, :3] = src_rgb[sel]
            to_layer.rgba[sel, 3] = src_a[sel]
            if to_layer.made is not None:
                to_layer.made[sel] = 0
                to_layer.completed = to_layer.made > 0
            changed_layers.add(to_name)
            owner[sel] = to_idx
        total += moved
        details.append({"to": to_name, "moved_px": moved})

    rest = layer_cleanup.rest_error(out, pic)
    if not rest["ok"]:
        layer_cleanup.restore_exact(out, pic, where=moved_region)
        rest = layer_cleanup.rest_error(out, pic)
        if not rest["ok"]:
            raise ValueError("give_to cannot preserve the resting picture with this selection")
    return out, {
        "moves": details,
        "moved_px": total,
        "changed": sorted(changed_layers),
        "emptied": sorted(la.name for la in order if la.name in changed_layers and not la.alpha.any()),
        "rest": rest,
    }

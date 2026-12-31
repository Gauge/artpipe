"""What the finder sees beside the caller's words, for two things a caller must know before anything is painted:
whether a worn thing lies on cloth that goes on beneath it, and whether something nobody named covers a named thing.

The finder is asked for `WATCH` in the same model load. Its masks come small (`SIDE`), as they only answer questions.
A person's innermost clothes never come off: `over_cloth` says yes only where one and the same garment goes on along both long
sides of a thing and runs on beneath it, and no in every other case. The caller's names decide nothing here, but the caller may
name the garment beneath, which the finder then has to see there (`named_beneath`). `staying` is the one place that says what does
not come off; the rounds, `redo` and every other step that has something painted beneath a cover ask it. `Guard` holds their work to it.
"""
import contextvars
from functools import reduce, wraps
from operator import or_

PERSON = ("person", "character", "human figure")
ANIMAL = ("animal", "bird")
CLOTH = ("garment", "clothing")
GARMENTS = ("coat", "jacket", "shirt", "dress", "trousers", "shorts", "skirt", "swimsuit", "underwear", "apron")
HELD = ("object in the hands", "held object", "thing carried by the person", "object", "bag")
HAND = ("hand",)     # of a named person too: fingers lie on what it holds, while the person lies behind that
BARE_BENEATH = ("arm", "leg", "head", "hair", "hat", "glasses", "jewelry", "wristwatch")
NO_CLOTH = tuple(w for w in (*HAND, *BARE_BENEATH, *HELD) if w != "object")     # what is known not to be clothes; "object" says nothing
WATCH = (*PERSON, *ANIMAL, *CLOTH, *GARMENTS, *HELD, *HAND, *BARE_BENEATH)
SIDE = 1024          # longer side of the small masks
IS_PERSON = .3       # score at which a find counts as a person: to take one for a thing would be the worse mistake
SAME = .5            # overlap (intersection over union) at which a find means the row itself
IS_GARMENT = .3      # score at which a thing found as a garment is one
SURE = .6            # score of a garment that settles what lies beneath a thing
ALONG = .7           # least share of each long side along which the garment goes on
BENEATH = .5         # least share of the thing over which the garment's own outline runs on
BARE = .1            # share of the thing's rim on the person that no garment explains: skin, or not known
OUTFIT = .6          # a find that covers more of the person than this may be all it wears, seen as one
STRETCH = .4         # least share of its length that a belt with bags runs on between them
THIN = .2            # most a thing may be thick, against the garment's own width that way: what is broader may be the next garment
WITHIN = .8          # share of a thing, and of what is seen of a person, that the finder's outline of the person holds when the thing lies on it
ON = .5              # least share of a thing's rim that is the person's for the person to carry it
HOLDS = .6           # a find that holds two others and little else is an outfit, not a garment


def check_over(elements):
    """`over` of an element names a garment in words."""
    if any(isinstance(e, dict) and e.get("over") is not None and not (isinstance(e["over"], str) and e["over"].strip()) for e in elements or ()):
        raise ValueError('over names the garment beneath a worn thing in words, such as "over": "shirt"')


def said_beneath(entries):
    """The garments that a caller names beneath things (`over` of an element or a part), as the finder is asked for them."""
    said = [e.get(k) for e in entries or () if isinstance(e, dict) for k in ("over", "beneath_say")]
    return list(dict.fromkeys(" ".join(w.lower().split()) for w in said if isinstance(w, str) and w.strip()))


def asked(words, more=()):
    """`words` of a search and those of `WATCH` and `more` that are not in it, marked so that they never become a layer."""
    have = {w["word"] for w in words}
    return [*words, *({"word": w, "source": "watch", "role": None, "side": SIDE} for w in dict.fromkeys((*WATCH, *more)) if w not in have)]


def split(finds, more=()):
    """(finds for the layers, signs): the signs are what was found for the words of `WATCH` and `more`, whoever asked for them."""
    return [f for f in finds if f.get("source") != "watch"], [f for f in finds if f["word"] in WATCH or f["word"] in more]


def laid(signs, view, shape):
    """The signs of the cut-out `view` (x0, y0, x1, y1) of a picture of `shape`, on the small canvas of the whole."""
    import cv2
    import numpy as np

    size, out = shape_of(shape), []
    x0, x1 = (round(v * size[1] / shape[1]) for v in (view[0], view[2]))
    y0, y1 = (round(v * size[0] / shape[0]) for v in (view[1], view[3]))
    for f in signs:
        mask = np.zeros(size, bool)
        mask[y0:y1, x0:x1] = cv2.resize(np.asarray(f["mask"], np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) > .5
        out.append({**f, "mask": mask})
    return out


def small(mask, shape):
    """bool `shape`: a mask of the picture at the size of the signs."""
    import cv2
    import numpy as np

    mask = np.asarray(mask)
    if mask.shape == tuple(shape):
        return mask > .5
    return cv2.resize((mask > .5).astype(np.uint8), tuple(shape)[::-1], interpolation=cv2.INTER_AREA if mask.shape[0] > shape[0] else cv2.INTER_NEAREST) > 0


def shape_of(shape):
    """(height, width) of the small masks for a picture of `shape`."""
    scale = min(1, SIDE / max(shape[:2]))
    return max(1, round(shape[0] * scale)), max(1, round(shape[1] * scale))


def _share(part, whole):
    import numpy as np

    return np.count_nonzero(part & whole) / max(1, np.count_nonzero(whole))


def _iou(a, b):
    import numpy as np

    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def is_person(mask, signs):
    """Whether the finder saw a person where this row lies. `mask` holds the row and what it carries."""
    like = lambda words, score: max((_iou(f["mask"], mask) for f in signs if f["word"] in words and f["score"] >= score), default=0)  # noqa: E731
    return like(PERSON, IS_PERSON) >= max(SAME, like(GARMENTS, SURE))


def is_animal(mask, signs):
    """Whether the finder is sure of an animal where this row lies, and saw no person there."""
    like = lambda words, score: any(f["word"] in words and f["score"] >= score and _iou(f["mask"], mask) >= SAME for f in signs)  # noqa: E731
    return like(ANIMAL, SURE) and not like(PERSON, 0)


def garments(signs):
    """(word, mask) of the garments found, without those that only gather others (an outfit)."""
    found = []
    for f in sorted((f for f in signs if f["word"] in (*CLOTH, *GARMENTS) and f["score"] >= SURE), key=lambda f: -f["score"]):
        same = next((i for i, (_, g) in enumerate(found) if _iou(f["mask"], g) >= .8), None)
        if same is not None and found[same][0] in CLOTH:                       # "apron" says more than "clothing"
            found[same] = (f["word"], found[same][1])
        elif same is None and f["mask"].any():
            found.append((f["word"], f["mask"]))
    out = []
    for word, g in found:
        inner = [m for _, m in found if m is not g and _share(g, m) >= .8 and m.sum() < .8 * g.sum()]
        apart = [m for i, m in enumerate(inner) if not any(_share(n, m) > .2 for n in inner[:i])]
        if not (len(apart) > 1 and sum(int((g & m).sum()) for m in apart) >= HOLDS * g.sum()):
            out.append((word, g))
    return out


def _sides(thing):
    """(one long side, the other, the two ends): bool strips just outside the thing, told apart by which way its outline faces."""
    import numpy as np
    from scipy import ndimage

    y, x = np.nonzero(thing)
    at = np.stack([x - x.mean(), y - y.mean()])
    across = np.linalg.eigh(at @ at.T / max(1, at.shape[1]))[1][:, 0]          # the short axis
    soft = ndimage.gaussian_filter(thing.astype(np.float32), 2)
    gy, gx = np.gradient(soft)
    steep = np.hypot(gx, gy) + 1e-6
    faces = -(gx * across[0] + gy * across[1]) / steep
    near = ndimage.binary_dilation(thing, np.ones((3, 3)), iterations=5) & ~ndimage.binary_dilation(thing, np.ones((3, 3)), iterations=1)
    return near & (faces > .5), near & (faces < -.5), near & (np.abs(faces) <= .5)


def carried(thing, person, signs, least=ON):
    """Whether `thing` lies on `person`: most of its rim is the person's, or the finder's outline of that person holds it, and the finder
    does not see it as held in the hands."""
    held = any(f["word"] in HELD and f["word"] != "object" and f["score"] >= SAME and _iou(f["mask"], thing) >= SAME for f in signs)
    dressed = any(f["word"] in (*CLOTH, *GARMENTS) and _iou(f["mask"], thing) >= SAME for f in signs)
    inside = any(f["word"] in PERSON and f["score"] >= IS_PERSON and min(_share(f["mask"], person), _share(f["mask"], thing)) >= WITHIN for f in signs)
    return (dressed or not held) and (inside or carried_by(thing, person) >= least)


def carried_by(thing, person):
    """Share of the rim of `thing` that is the person's."""
    one, two, ends = _sides(thing)
    return _share(person, one | two | ends)


def over_cloth(thing, person, signs, others=None):
    """The finder's word for the one garment that goes on along both long sides of `thing` and beneath it, so that taking it off
    shows cloth, or None.

    `person`: the person with all it wears. `others`: what other named things cover, which says nothing here. All masks are small.
    A garment found with a gap where the thing lies settles nothing: the outlines look the same for clothes seen in an open coat.
    None also means that it is not known: a garment itself, skin beside it, another garment on the other side, an unsure find."""
    import numpy as np
    from scipy import ndimage

    worn = [f for f in signs if f["word"] in (*CLOTH, *GARMENTS)]
    if not thing.any() or any(f["score"] >= IS_GARMENT and _iou(f["mask"], thing) >= SAME for f in worn):
        return None
    hidden = np.zeros_like(thing) if others is None else others & ~thing
    found = garments(signs)
    one, two, ends = (s & ~hidden for s in _sides(thing))
    if min(one.sum(), two.sum()) < 8:
        return None
    cloth = np.any([f["mask"] for f in worn if f["score"] >= SURE], axis=0) if found else np.zeros_like(thing)
    rim = (one | two | ends) & person
    if _share(~cloth, rim) > BARE or any(_share(person & ~cloth, e) > 3 * BARE for e in (ends,) if e.sum() >= 8):
        return None
    y, x = np.nonzero(thing)
    axis = np.linalg.eigh(np.cov(np.stack([x, y]).astype(float)))[1][:, 0]
    thick = 2 * float(ndimage.distance_transform_edt(np.pad(thing, 1)).max())

    def wide(g):
        gy, gx = np.nonzero(g)
        return np.ptp(gx * axis[0] + gy * axis[1])
    return next((word for word, g in found if min(_share(g, one), _share(g, two)) >= ALONG and _share(g, thing) >= BENEATH
                 and _share(g, person) <= OUTFIT and thick <= THIN * wide(g)), None)


def _strip(thing, thick):
    """The longest stretch along `thing` that is about as thin as its thin places and at most `thick`, such as a belt between its bags, or
    None where that is less than `STRETCH` of its length."""
    import numpy as np
    from scipy import ndimage

    y, x = np.nonzero(thing)
    along = np.linalg.eigh(np.cov(np.stack([x, y]).astype(float)))[1][:, 1]
    at = np.rint(x * along[0] + y * along[1]).astype(int)
    at -= at.min()
    wide = ndimage.uniform_filter1d(np.bincount(at).astype(float), 5)
    runs, n = ndimage.label(wide <= min(thick, 1.4 * np.percentile(wide, 25)))
    best = max(range(1, n + 1), key=lambda k: (runs == k).sum(), default=0)
    if not best or (runs == best).sum() < STRETCH * len(wide):
        return None
    on = runs[at] == best
    out = np.zeros_like(thing)
    out[y[on], x[on]] = True
    return out


def named_beneath(rgb, thing, person, signs, garment):
    """Whether `garment` (bool), which the caller names beneath `thing`, is seen there: it is a garment of its own to the finder, and goes
    on along one long side of a narrow thing, or on both sides of a broad one or in its opening. Bare skin beside the thing, or outlines
    that put the garment in front of it, say no. A belt with bags on it is narrow: the strip between them is judged (`_strip`)."""
    import numpy as np
    import layer_rounds
    from scipy import ndimage

    worn = [f for f in signs if f["word"] in (*CLOTH, *GARMENTS) and f["score"] >= IS_GARMENT]
    if not thing.any() or _iou(garment, thing) >= SAME or not any(_iou(f["mask"], garment) >= SAME for f in worn):
        return False
    seen, cloth = garment & ~thing, np.any([f["mask"] for f in worn], axis=0)
    thing = np.any([p for p in _pieces(thing, 1) if 20 * p.sum() >= thing.sum()], axis=0)       # specks have no sides
    y, x = np.nonzero(thing)
    axis = np.linalg.eigh(np.cov(np.stack([x, y]).astype(float)))[1][:, 0]
    gy, gx = np.nonzero(garment)
    thick = THIN * np.ptp(gx * axis[0] + gy * axis[1])
    narrow = [thing] if 2 * float(ndimage.distance_transform_edt(np.pad(thing, 1)).max()) <= thick else []
    if (strip := _strip(thing, thick)) is not None:
        narrow.append(strip)
    along = lambda s: max(_share(seen, e & ~thing) if e.sum() >= 8 else 0 for e in _sides(s)[:2])  # noqa: E731
    if narrow:
        there = max(map(along, narrow)) >= ALONG
        beside = np.any(_sides(thing), axis=0) & person
    else:
        beside = layer_rounds._hull(thing) & person & ~thing
        there = min(_share(seen, s) if s.sum() >= 8 else 0 for s in _sides(thing)[:2]) >= SAME or _share(beside, seen) >= SAME
    return bool(there and _share(~cloth, beside) <= 3 * BARE and not _in_front(rgb, thing, seen))


def no_cloth(thing, signs):
    """The finder's word for a thing that is no clothing, such as a hand, glasses or what is held, or None where a garment is seen there too."""
    if any(f["word"] in (*CLOTH, *GARMENTS) and _iou(f["mask"], thing) >= SAME for f in signs):
        return None
    return next((f["word"] for f in sorted(signs, key=lambda f: -f["score"])
                 if f["word"] in NO_CLOTH and f["score"] >= SAME and _iou(f["mask"], thing) >= SAME), None)


def _of_this_person(signs, whole, others):
    """The signs without garments that lie on another person: more on one of the `others` than on `whole`, the person with all it wears."""
    return [f for f in signs if f["word"] in (*PERSON, *ANIMAL, *HELD, *HAND, *BARE_BENEATH) or not any(_share(m, f["mask"]) > _share(whole, f["mask"]) for m in others)]


def _fact(row, parts, key):
    value = row.get(key)
    return value if value is not None else parts.get(row["name"], {}).get(key)


def staying(rows, tree, fronts=()):
    """Names of the things that lie on a person and do not come off: nobody showed cloth beneath them, and nothing says that they are no
    clothes. Every step that has something painted beneath a cover asks here, whatever `role` or order the caller gave it.

    `worn` of a row or its part says what `settle` found: "over" (cloth goes on beneath it), "free" (no clothing) or "open". Without that
    word what lies on a person stays. `fronts`: names known to lie in front, beside those that the orders put there."""
    import layer_order
    import layer_rounds

    by, top = {r["name"]: r for r in rows}, layer_rounds._tops(rows)
    parts = {p["name"]: p for p in (tree or {}).get("parts") or ()}
    ahead = {*fronts, *(a for a, b in layer_order.pairs(tree or {}) if a in by and b in by and top[a] == top[b])}
    said = {n: _fact(r, parts, "worn") for n, r in by.items()}
    return {n for n in by if said[n] not in ("over", "free")
            and (n in ahead and n != top[n] if layer_rounds._person(by[top[n]], parts) else said[n] == "open")}


PIECE = 2e-4         # share of the picture from which a loose piece of a thing counts
SEEN = .25           # score from which the finder's word for an unnamed cover is told
MINE = .3            # share of a find that lies on named things from which it is no news
MOST = 6             # covers told of one thing
ACROSS = .25         # share of a hand within the outline of a thing, its bays filled, from which its fingers lie on the thing
NEAR = .5            # most two pieces of a thing may lie apart, against its size, for what is between them to run across it


def _pieces(mask, least):
    import cv2
    import numpy as np

    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [ids == i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= least]


def _in_front(rgb, thing, cover):
    """Whether the outlines say that `cover` lies before `thing`. No depth is asked."""
    import numpy as np
    import layer_order

    rows = [{"name": "thing", "mask": thing & ~cover, "whole": thing, "role": "object"}, {"name": "cover", "mask": cover, "whole": cover, "role": "object"}]
    meets = layer_order._meetings(rgb, rows, np.full(thing.shape, .5, np.float32))
    said = {n: sum(m["size"] for m in meets if m["front"] == n and m["sure"] in ("sure", "likely")) for n in ("thing", "cover")}
    return said["cover"] > 2 * said["thing"]


def unnamed_covers(rgb, name, named, signs, behind=(), people=()):
    """[{"at", "word" or None, "pieces"}]: what nobody named and covers `name`, in the small picture `rgb`. `of` says whose part it
    is, where something named that is taken to lie `behind` the thing (`people` with a hand on it) runs across it.

    `named`: {name: small bool mask} of all named things. A thing that lies in pieces has something before it: a find that touches
    two of them, or where the finder has none, the place between them. Other finds count where the outlines put them in front."""
    import numpy as np
    import layer_own
    from scipy import ndimage

    eight, thing = np.ones((3, 3)), named[name]
    others = np.any([m for n, m in named.items() if n != name], axis=0) if len(named) > 1 else np.zeros_like(thing)
    least = max(12, PIECE * thing.size)
    pieces = _pieces(thing, least)
    out, taken, joined = [], [], others.copy()
    finds = sorted((f for f in signs if f["word"] in HELD and f["score"] >= SEEN and f["mask"].any()), key=lambda f: -f["score"])
    for f in finds:
        cover = f["mask"]
        if cover.sum() < least or _share(others | thing, cover) > MINE or any(_iou(cover, t) >= SAME or _share(t, cover) >= .8 for t in taken):
            continue
        near = ndimage.binary_dilation(cover, eight, iterations=3)
        touched = sum(bool((p & near).any()) for p in pieces)
        if not touched or not (touched > 1 or _in_front(rgb, thing, cover)):
            continue
        taken.append(cover)
        joined |= cover
        out.append({"at": layer_own.box(cover), "word": f["word"], "score": round(float(f["score"]), 2), "pieces": touched})
    out += _parts_across(rgb, name, named, signs, behind, people, pieces)
    apart = _pieces(ndimage.binary_dilation(thing | joined, eight, iterations=3), least)
    if len(apart) > 1:                                      # pieces that nothing known joins
        home = max(apart, key=lambda a: (a & thing).sum())
        far, (iy, ix) = ndimage.distance_transform_edt(~(home & thing), return_indices=True)
        for a in apart:
            if a is not home and (loose := a & thing).any():
                y, x = np.unravel_index(np.where(loose, far, np.inf).argmin(), far.shape)
                y0, x0 = int(iy[y, x]), int(ix[y, x])
                out.append({"at": [min(x, x0), min(y, y0), max(x, x0) + 1, max(y, y0) + 1], "word": None, "pieces": 2})
    return out[:MOST]


def _parts_across(rgb, name, named, signs, behind, people, pieces):
    """Parts of named things that run across `name`: hands of `people`, and what of a thing `behind` it lies between two near pieces of it."""
    import numpy as np
    import layer_own
    import layer_rounds
    from scipy import ndimage

    thing, out, seen = named[name], [], np.zeros_like(named[name])
    if not thing.any() or name in people:
        return []
    full = layer_rounds._hull(thing)
    for f in sorted((f for f in signs if f["word"] in HAND and f["score"] >= SURE and f["mask"].any()), key=lambda f: -f["score"]):
        hand = f["mask"]
        whose = next((p for p in people if _share(named[p], hand) >= .5), None)
        if whose is None or any(_share(m, hand) >= .5 and _share(hand, m) >= .5 for n, m in named.items() if n not in (name, whose)):
            continue                                        # named already, or nobody's
        near = ndimage.binary_dilation(hand, np.ones((3, 3)), iterations=3)
        touched = sum(bool((p & near).any()) for p in pieces)
        if touched and (touched > 1 or _share(full, hand) >= ACROSS or _in_front(rgb, thing, hand)):
            seen |= near
            out.append({"at": layer_own.box(hand), "word": f["word"], "of": whose, "pieces": touched})
    if len(pieces) < 2:
        return out
    home = max(pieces, key=np.count_nonzero)
    far, (iy, ix) = ndimage.distance_transform_edt(~home, return_indices=True)
    for piece in pieces:
        y, x = np.unravel_index(np.where(piece, far, np.inf).argmin(), far.shape)
        if piece is home or far[y, x] > NEAR * np.sqrt(thing.sum()):
            continue
        way = np.linspace((iy[y, x], ix[y, x]), (y, x), max(3, int(far[y, x]) + 1))[1:-1].round().astype(int).T
        whose = next((n for n in behind if named[n][way[0], way[1]].mean() >= .5), None)
        if whose is not None and not seen[way[0], way[1]].any():
            pad = 3
            out.append({"at": [max(0, int(way[1].min()) - pad), max(0, int(way[0].min()) - pad), int(way[1].max()) + pad + 1, int(way[0].max()) + pad + 1],
                        "word": None, "of": whose, "pieces": 2})
    return out


COVERED = "something nobody named lies before it here{sees}: name that in elements too, such as {entry}{put}, or the part of {name} behind it is missing in its layer"

ACROSS_IT = "a part of {whose} runs across it here{sees}: name that part in elements too, such as {entry}{put}, or the part of {name} behind it is missing in its layer"

HAND_ON_IT = "a hand of {whose} lies on it here, so when {name} leaves, what lies beneath the hand is made up from drawings of its own (`whole_held`); name the hand in elements, such as {entry}{put}, only if it needs a layer"


HANGS = '; if it hangs on {name}, put "part": {word}, "parent": {of} into that row, and both leave in one drawing (apart, scraps of both stay)'

PUT = ' and "say" with a word for what you see there (the finder needs one beside the box)'


def _groups(rows, size):
    """({name: small mask} of the things, {group: its mask}, {name: its group})."""
    import layer_rounds

    top, groups = layer_rounds._tops(rows), {}
    masks = {r["name"]: small(r["mask"], size) for r in rows if r.get("role") != "scene" and not r.get("rest_of") and r.get("source") != "unnamed"}
    for n, m in masks.items():
        groups[top[n]] = groups[top[n]] | m if top[n] in groups else m
    return masks, groups, top


def settle(view, rows, tree, signs):
    """Write on the rows and their parts what the signs tell of who is a `person` and of what lies on one: `worn` ("over" cloth, which is
    named in `beneath`, "free" for what is no clothing, or "open"), `parent` for what a person wears that hangs on nothing, and `hand` and
    `gripped` for a hand that was named and for what a hand touches.
    `view`: the picture at the size of the signs. `staying` reads it. A person that has no row of its own counts all the same."""
    import numpy as np
    import layer_hands
    import layer_order
    import layer_rounds

    size = view.shape[:2]
    parts, by = {p["name"]: p for p in tree.get("parts") or ()}, {r["name"]: r for r in rows}
    masks, groups, top = _groups(rows, size)
    for p in parts.values():                                # `changes` sets the field of the caller; in the tree `over` lists things
        if isinstance(p.get("over"), str):
            p.update(beneath_say=p["over"], over=[])

    def tell(row, **facts):
        row.update(facts)
        parts.setdefault(row["name"], {}).update(facts)
        for one in (row, parts[row["name"]]):
            if one.get("beneath", 0) is None:
                del one["beneath"]

    for n, mask in groups.items():
        if n in by and is_person(mask, signs):
            tell(by[n], person=True)
        elif n in by and layer_rounds._role(by[n], parts) == layer_rounds.PEOPLE and is_animal(mask, signs):
            tell(by[n], person=False)                       # what it wears is no matter of clothes
    people = [n for n in groups if n in by and layer_rounds._person(by[n], parts)]
    unnamed = [f["mask"] for f in signs if f["word"] in PERSON and f["score"] >= IS_PERSON and f["mask"].any()
               and not any(_iou(f["mask"], groups[p]) >= SAME or _share(groups[p], f["mask"]) >= .8 for p in people)]
    clothes = lambda n: layer_rounds._role(by[n], parts) in ("item", "clothing") or any(  # noqa: E731
        f["word"] in (*CLOTH, *GARMENTS) and _iou(f["mask"], masks[n]) >= SAME for f in signs)
    place = layer_order.place_rank(groups)
    on = {}                                                 # name: the person it lies on, with all that wears
    for n in sorted((n for n in masks if n == top[n] and n not in people and masks[n].any()), key=place.get):
        r = by[n]                                           # what a person wears goes with it, also where the finder left it out of the person
        if layer_rounds._carrier(r) or not (clothes(n) or layer_rounds._named_cover(r, parts, ())) or any(r.get(k) for k in ("part", "of", "stratum_of")):
            continue
        least = ON / 2 if said_beneath([r, parts.get(n)]) else ON        # who says what lies beneath it says that it is worn: bags may hang beside the person
        rim = {p: carried_by(masks[n], groups[p] & ~masks[n]) for p in people if carried(masks[n], groups[p] & ~masks[n], signs, least)}
        if rim:                                             # of several, the one it lies on most, then the larger, then the place
            whose = min(rim, key=lambda p: (-round(rim[p], 3), place[p]))
            tell(r, parent=whose)
            groups[whose] = groups[whose] | groups.pop(n)
            top.update({k: whose for k, t in top.items() if t == n})
        elif not (found := [m for m in unnamed if carried(masks[n], m & ~masks[n], signs)]):
            if no_cloth(masks[n], signs):           # held or beside them; `carried_by` may still hang it on one
                tell(r, worn="free")
        else:
            on[n] = max(found, key=lambda m: carried_by(masks[n], m & ~masks[n]))
    for n in (n for n in masks if n != top[n] and top[n] in groups and top[n] in by and masks[n].any()):
        body, seen = groups[top[n]], _fact(by[top[n]], parts, "person")     # a named person too much hidden for the finder to know the row
        if top[n] not in people and seen is None and not no_cloth(body, signs):
            found = [m for m in unnamed if _share(m, body) >= .8 and carried(masks[n], m & ~masks[n], signs)]
            on.update({n: max(found, key=np.count_nonzero)} if found else {})
        if top[n] not in people and n not in on and clothes(n) and not any(by[n].get(k) for k in ("part", "of", "stratum_of")):
            found = [groups[p] for p in people if carried(masks[n], groups[p] & ~masks[n], signs)]      # it hangs on a thing, and lies on a person
            on.update({n: max(found, key=lambda m: carried_by(masks[n], m & ~masks[n]))} if found else {})
    pairs = set(layer_order.pairs(tree))
    given = {(o["front"], o["behind"]) for o in layer_order.effective_orders(tree) if o["by"] == "caller"}
    role = {n: layer_rounds._role(by[n], parts) for n in masks}
    for n in masks:
        beneath = [b for a, b in pairs if a == n and b in top and top[b] == top[n]]
        whole = on.get(n)
        if whole is None:
            if not beneath or n == top[n] or top[n] not in people:
                continue
            whole = groups[top[n]]
        others = [m for k, m in masks.items() if (k, n) in pairs]
        theirs = [groups[p] for p in people if groups[p] is not whole]
        mine = _of_this_person(signs, (whole | masks[n]) & ~np.any([whole & False, *theirs], axis=0), theirs + [m for m in unnamed if m is not whole])
        cloth, word = over_cloth(masks[n], whole, mine, np.any(others, axis=0) if others else None), None
        if not cloth:                                       # the caller names what lies beneath: in words, or as a thing that it lies on
            says = said_beneath([by[n], parts.get(n)])
            called = [(f["word"], f["mask"]) for f in mine if f["word"] in says and f["score"] >= SURE]
            called += [(_word(by[b], parts), masks[b]) for b in beneath if b in masks and ((n, b) in given or role[n] == role[b] == "clothing")]
            cloth = next((w for w, m in called if named_beneath(view, masks[n], whole, mine, m)), None)
        if not cloth:
            word = no_cloth(masks[n], signs)
        tell(by[n], worn="over" if cloth else "free" if word else "open", beneath=cloth)
    hands = [f["mask"] for f in signs if f["word"] in HAND and f["score"] >= SURE and f["mask"].any()]
    named = {n: any(_iou(h, m) >= SAME for h in hands) for n, m in masks.items()} if hands else {}
    for n, is_hand in named.items():                        # a hand on what it holds: `layer_hands` gives it back whole once that has left
        if is_hand:
            tell(by[n], hand=True)
        elif n not in people and _fact(by[n], parts, "worn") in (None, "free"):
            if any(layer_hands.touches(h, masks[n], view) for h in hands):
                tell(by[n], gripped=True)
    tree["signs"] = True
    return masks, groups, top


def settle_rows(source, rows, tree, workdir=None):
    """`settle` by one look at the picture at `source`, for rows that the finder was not asked about, or whose caller has said more since.
    Without a finder nothing is written, and what lies on a person stays."""
    import cv2
    import numpy as np
    import layer_discover
    from PIL import Image

    try:
        signs = layer_discover.signs_of(source, said_beneath(tree.get("parts")), workdir)
    except (OSError, RuntimeError):
        return
    with Image.open(source) as im:
        picture = np.asarray(im.convert("RGB"))
    settle(cv2.resize(picture, shape_of(picture.shape)[::-1], interpolation=cv2.INTER_AREA), rows, tree, signs)


def asks(layers):
    """Whether what a person wears is asked about in this set. The character way makes its own sets and has its own checks."""
    source = layers.source or {}
    return layers.tree is not None and layers.profile not in ("character", "coarse", "rig") and source.get("kind") != "figure"


def settle_set(layers):
    """`settle_rows` for a finished set whose tree does not hold the signs. One that does not say how it was made is only asked with a person in it."""
    import tempfile
    from pathlib import Path
    from PIL import Image
    import layer_rounds

    if not asks(layers) or layers.tree.get("signs"):
        return
    if (layers.source or {}).get("step") != "rounds" and not any(layer_rounds._person(p) for p in layers.tree.get("parts") or ()):
        return
    with tempfile.TemporaryDirectory(prefix="layersigns-") as tmp:
        Image.fromarray(layers.composite()[..., :3]).save(Path(tmp) / "picture.png")
        settle_rows(Path(tmp) / "picture.png", layer_rounds.rows_of(layers), layers.tree, tmp)


SEEN_ON = ("continue", "source_cap", "gaps_closed")     # paint that only carries on what is seen
EDGE = .004          # share of the picture's larger side by which paint may run on under the edge of a thing that stays


class Guard:
    """Holds one piece of work on a set to what stays on a person: no draft lifts it (`ask`), and in the end no new paint lies beneath
    it (`compare`). Without such a thing it does nothing. `entry` marks the steps that work on a set, `hold` opens the guard there."""

    def __init__(self, rows=(), tree=None, old=None):
        import layer_rounds

        parts, facts = {p["name"]: p for p in (tree or {}).get("parts") or ()}, ("part", "of", "stratum_of")
        limbs = {r["name"] for r in rows if layer_rounds._role(r, parts) == "part" or any(_fact(r, parts, k) for k in facts)}
        worn = {r["name"] for r in rows if layer_rounds._role(r, parts) in ("item", "clothing") or layer_rounds._named_cover(r, parts, ())}
        masks, self.top = {r["name"]: r["mask"] > .5 for r in rows}, layer_rounds._tops(rows)
        self.stay = {n: masks[n] for n in sorted(staying(rows, tree, worn - limbs) - limbs) if masks[n].any()}
        self.body, self.old = {}, [la.copy() for la in old.layers if la.made is not None] if old and self.stay else ()
        for n, whose in ((n, self.top[n]) for n in self.stay):  # what else shows of the person. One without a row never leaves
            rest = masks[whose] & ~reduce(or_, self.stay.values())
            self.body[n] = rest & False if whose == n else rest if rest.any() else masks[n]

    def ask(self, thing):
        """Refuse a draft without `thing` (bool) that takes what stays off its person. A cut-out of the picture is left to `compare`."""
        for n, mask in self.stay.items():
            if thing.shape == mask.shape and _share(thing, mask) >= .5 > _share(thing, self.body[n]):
                refuse(n)

    def compare(self, out):
        """Refuse the set `out` where a layer of the same person, or of the ground of one without a row, has paint of a model beneath what
        stays that was not there before."""
        import numpy as np
        import layer_rounds
        from scipy import ndimage

        rows = layer_rounds.rows_of(out) if self.stay else ()
        by, top = {r["name"]: r for r in rows}, layer_rounds._tops(rows)
        for n, mask in self.stay.items():
            own = {m for m in by if n in (m, by[m].get("stratum_of"), by[m].get("parent"))}
            low = min((out.get(m).z for m in own), default=0)
            win = np.s_[tuple(slice(v.min(), v.max() + 1) for v in np.nonzero(mask))]
            shut = mask[win] & np.any([mask[win] & False, *(out.get(m).alpha[win] == 255 for m in own)], axis=0)     # an opened place shows the picture
            deep = ndimage.distance_transform_edt(np.pad(shut, 1))[1:-1, 1:-1] > max(2, EDGE * max(mask.shape))
            for la in (out.get(m) for m in by.keys() - own if top[m] == self.top[n] or n == self.top[n]):
                if la.made is not None and la.z < low:
                    drawn = [False, *(w.get("way") not in SEEN_ON and w.get("engine") != "cpu" for w in la.ways)]
                    new = deep & np.isin(la.made[win], [k for k, w in enumerate(drawn) if w]) & (la.alpha[win] > 0)
                    for was in self.old if new.any() else ():
                        new &= (was.made[win] == 0) | (was.rgba[win] != la.rgba[win]).any(axis=2)
                    if new.any():
                        refuse(n, la.name)


GUARD = contextvars.ContextVar("layer_signs_guard", default=None)


def guard():
    """The guard of the work at hand. Outside of such work it knows of nothing that stays."""
    return GUARD.get() or Guard()


def refuse(name, under=None):
    import layer_rounds

    raise ValueError(f"Nothing new is painted {f'on {under} ' if under else ''}beneath {name}, which is {layer_rounds.WORN}.")


def entry(work):
    """For a function that works on a set: the guard that it opens ends with it."""
    @wraps(work)
    def inside(*args, **kwargs):
        return contextvars.copy_context().run(work, *args, **kwargs)
    return inside


def hold(layers, lifts=(), look=True):
    """Open the guard for a finished set. `lifts`: layers that a draft is to be without, each by itself. `look`: ask the finder first."""
    import layer_rounds

    if look:
        settle_set(layers)
    if n := next((n for n in lifts if n in layers.names() and not layer_rounds.leaving(layers, None, [n])[0]), None):
        refuse(n)
    GUARD.set(Guard(layer_rounds.rows_of(layers), layers.tree, layers) if asks(layers) else Guard())


def _word(row, parts):
    return _fact(row, parts, "word") or row["name"].replace("_", " ")


def note(rgb, rows, tree, signs):
    """Write what the signs tell on the rows and their parts: `settle`, and the open point `covered`."""
    import json
    import cv2
    import numpy as np
    import layer_order
    import layer_rounds

    size = shape_of(rgb.shape)
    view = cv2.resize(np.ascontiguousarray(rgb[..., :3]), size[::-1], interpolation=cv2.INTER_AREA)
    masks, _, top = settle(view, rows, tree, signs)
    parts, by, named, first = {p["name"]: p for p in tree.get("parts") or ()}, {r["name"]: r for r in rows}, {}, {}
    for n, mask in masks.items():
        whole = by[n].get("stratum_of") or n
        named[whole] = named[whole] | mask if whole in named else mask
        first.setdefault(whole, by[n])
    pairs, people = set(layer_order.pairs(tree)), [n for n in dict.fromkeys(top[n] for n in masks) if n in by and layer_rounds._person(by[n], parts)]
    for n, r in first.items():
        if r.get("source") != "caller":
            continue
        under = [k for k in named if (n, k) in pairs]
        for c in unnamed_covers(view, n, named, signs, under, [p for p in people if p in under]):
            at = [int(round(v * s)) for v, s in zip(c["at"], (rgb.shape[1] / size[1], rgb.shape[0] / size[0]) * 2)]
            sees = f" (the finder sees: {c['word']})" if c["word"] else ""
            point = {"check": "covered", "at": at, "tried": 0, "say": (HAND_ON_IT if c.get("of") and c["word"] == "hand" else ACROSS_IT if c.get("of") else COVERED).format(
                sees=sees, name=n, whose=c.get("of"), put="" if c["word"] else PUT,
                entry=json.dumps({**({"say": c["word"]} if c["word"] else {}), "at": at, **({"role": "item"} if c.get("of") else {})}))}
            if not c.get("of") and _fact(r, parts, "worn") == "over":       # such as the bags on a belt
                point["say"] += HANGS.format(name=n, word=json.dumps(c["word"] or "bag"), of=json.dumps(r["name"]))
            r["open"] = parts[r["name"]]["open"] = [*(parts[r["name"]].get("open") or ()), point]


def left_on(rows, tree):
    """{name: why}: things of the caller's that were to come off a person, or whose name does not say what they are, and that stay on.
    Clothes that nobody asked to take off are no news."""
    import layer_order
    import layer_rounds

    parts, by = {p["name"]: p for p in tree.get("parts") or ()}, {r["name"]: r for r in rows}
    given = {o["front"] for o in layer_order.effective_orders(tree) if o["by"] == "caller"}
    role = {n: layer_rounds._role(r, parts) for n, r in by.items()}
    given |= {a for a, b in layer_order.pairs(tree) if a in by and b in by and role[a] == role[b] == "clothing"}
    return {n: why for n, why in layer_rounds._worn_alone(rows, tree).items() if (by[n].get("source") or parts.get(n, {}).get("found")) == "caller"
            and (role[n] != "clothing" or n in given or said_beneath([by[n], parts.get(n)]))}


def questions(rows, tree):
    """One question for each worn thing that stays on until the caller says more."""
    import layer_rounds

    return [{"about": [n], "why": "worn", "at": layer_rounds._box_of(rows, n), "took": "left on the person",
             "choices": ["left on the person", "over" if why == layer_rounds.WORN else "item"],
             "ask": f"{f'Does a garment go on beneath {n}?' if why == layer_rounds.WORN else f'Should {n} come off?'} It is {why}."}
            for n, why in left_on(rows, tree).items()]


def words(rows, tree):
    """Sentences for what a caller must know before anything is painted: what covers a named thing unnamed, and what stays on a person."""
    out = [f"{p['name']}: {o['say']}, at {', '.join(map(str, o['at']))} (left, top, right, bottom)." for p in tree.get("parts") or ()
           for o in p.get("open") or () if o.get("check") == "covered"]
    return out + [f"{n}: {why}." for n, why in left_on(rows, tree).items()]

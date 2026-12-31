"""Cut what the caller named: the finder knows which thing is meant, and a matte of the box round it knows where that thing ends.

An outline by name tears holes into dark or painted parts and misses ropes, claws and whiskers. A matte holds the thing in one
piece with its thin parts, but takes the neighbours too. `mend` keeps what each is good at and leaves only the edge to ViTMatte."""
from pathlib import Path

MATTES = ("ben2", "feynobg")               # the first finds more thin parts, the second takes less of what stands beside the thing
HELD = .8               # a matte that holds less of an outline than this says nothing about that thing
END, ASK = .04, .5      # what the matte holds beside the outline, as a share of it: a bit it missed, and what is worth a question


def _disk(radius):
    import cv2

    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def _grown(mask, radius):
    import cv2
    import numpy as np

    return cv2.dilate(mask.astype(np.uint8), _disk(radius)) > 0


def _shrunk(mask, radius):
    """Smaller by `radius`, but not at the picture's border, where the thing goes on."""
    import cv2
    import numpy as np

    return cv2.erode(mask.astype(np.uint8), _disk(radius), borderType=cv2.BORDER_CONSTANT, borderValue=1) > 0


def _slim(mask, radius):
    """What is no wider than about twice `radius`."""
    return mask & ~_grown(_shrunk(mask, radius), radius)


def _closed(mask, radius):
    import numpy as np

    wide = np.pad(mask, radius + 1, mode="edge")
    return _shrunk(_grown(wide, radius), radius)[radius + 1:-radius - 1, radius + 1:-radius - 1] | mask


def bounds(mask):
    """[x0, y0, x1, y1] of a mask."""
    import numpy as np

    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None


def box_round(outline):
    """[x0, y0, x1, y1] of an outline with a fifth of its size round it, inside the picture."""
    import numpy as np

    ys, xs = np.nonzero(outline)
    room = max(16, round(.2 * max(np.ptp(ys), np.ptp(xs))))
    return [int(v) for v in (max(0, xs.min() - room), max(0, ys.min() - room),
                             min(outline.shape[1], xs.max() + room + 1), min(outline.shape[0], ys.max() + room + 1))]


def held(outline, matte):
    """The share of an outline that a matte holds too."""
    return float((matte[outline] >= .5).mean()) if outline.any() else 0.


def matte_of(source, outline, things, work, *, engines=MATTES, device="auto", priority=1):
    """(matte of the picture as shares, faint, agreed, [{engine, held}]) from the box round `outline`, zero outside it.

    The matte is the most that a model says which holds a named thing, `agreed` the least of those. `faint` is what any model
    saw, also one that does not hold the things: `mend` looks there for whiskers."""
    import numpy as np
    from PIL import Image

    import cutout

    x0, y0, x1, y1 = box_round(outline)
    crop, total, asked = Path(work) / "box.png", np.zeros(outline.shape, np.float32), []
    faint, agreed = np.zeros_like(total), None
    Image.fromarray(source[y0:y1, x0:x1, :3]).save(crop)
    for engine in engines:
        try:
            cutout.extract_batch([{"input": str(crop), "out_mask": str(Path(work) / f"{engine}.png"), "despill": False}],
                                 engine=engine, device=device, priority=priority)
        except FileNotFoundError as exc:
            if engine == engines[0]:
                raise
            asked.append({"engine": engine, "missing": str(exc)})
            continue
        one = np.zeros_like(total)
        with Image.open(Path(work) / f"{engine}.png") as image:
            one[y0:y1, x0:x1] = np.asarray(image.convert("L"), np.float32) / 255
        faint = np.maximum(faint, one)
        shares = [held(thing, one) for thing in things]
        asked.append({"engine": engine, "held": [round(share, 3) for share in shares]})
        if any(share >= HELD for share in shares):
            total = np.maximum(total, one)
            agreed = one if agreed is None else np.minimum(agreed, one)
    return total, faint, total if agreed is None else agreed, asked


def _shows_ground(picture, gap, thing, ground, reach):
    """Is the paint in `gap` nearer to the ground beside it than to the thing round it?"""
    import cv2
    import numpy as np
    from scipy.spatial import cKDTree

    ys, xs = np.nonzero(gap)
    far, window = 1, np.s_[:, :]
    while far <= 8:                                         # the ground next to the gap says most, but it may begin further off
        window = np.s_[max(0, ys.min() - far * reach):ys.max() + far * reach + 1, max(0, xs.min() - far * reach):xs.max() + far * reach + 1]
        if ground[window].sum() >= 200:
            break
        far *= 2
    lab = cv2.cvtColor(picture[window].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    seen = lab[gap[window]][::max(1, len(ys) // 500)]
    distance = []
    for side in (ground[window], thing[window]):
        paint = lab[side]
        if len(paint) < 8:
            return False
        paint = paint[::max(1, len(paint) // 4000)]
        near = max(1, round(.02 * len(paint)))              # a few stray pixels are no paint
        distance.append(float(np.median(cKDTree(paint).query(seen, k=[near])[0])))
    return distance[0] < 12 and distance[0] < distance[1]


def _whiskers(picture, want, faint, out):
    """Lines a few pixels wide that start on the thing and that a matte only hints at.

    The hint says which of the picture's lines they are, the paint how far they go. A line no stronger than the scratches of
    the ground beside it is one of those."""
    import cv2
    import numpy as np
    from scipy import ndimage

    eight, disk = np.ones((3, 3), bool), _disk(2)
    light = cv2.cvtColor(picture.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
    near, hint = _grown(want, 2), cv2.morphologyEx(faint.astype(np.float32), cv2.MORPH_TOPHAT, disk) >= .012
    lines = np.zeros_like(want)
    for kind in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):     # a line lighter than its ground, or darker
        ridge = cv2.morphologyEx(light, kind, disk)
        labels, _ = ndimage.label((ridge >= 8) & _grown(hint, 6) & ~near & ~out, eight)
        for i, at in enumerate(ndimage.find_objects(labels), 1):
            line = labels[at] == i
            length = float(np.hypot(*line.shape))
            if length < max(10, max(want.shape) / 120) or line.sum() > 4 * length or (_grown(hint[at], 1) & line).sum() < .75 * line.sum():
                continue
            wide = tuple(slice(max(0, e.start - 30), e.stop + 30) for e in at)
            whole = labels[wide] == i
            beside = ~near[wide] & ~_grown(whole | hint[wide], 2)
            if (_grown(whole, 3) & want[wide]).any() and (beside.sum() < 100 or np.median(ridge[at][line])
                                                          >= 1.3 * np.percentile(ridge[wide][beside], 98)):
                lines[wide] |= whole
    return lines | _grown(lines, 3) & near & ~want & ~out & _grown(hint, 1)


def mend(picture, outline, matte, things=(), apart=(), faint=None, agreed=None):
    """(outline, trimap, places, facts) from the outline of what is wanted and a matte of its surroundings.

    `things` are the outlines of the single named things, `apart` those of what stays out. Filled are holes the matte holds solid,
    added are thin parts and small ends the matte holds beside the outline, opened are gaps through which the ground shows.
    `faint` and `agreed` are what `matte_of` calls so. `places` are the doubtful ones: [(mask, does it belong now, what it is)]."""
    import numpy as np
    from scipy import ndimage

    eight = np.ones((3, 3), bool)
    outline = outline.astype(bool)
    side = max(outline.shape)
    rim, slim = max(3, round(side / 300)), max(4, round(side / 110))
    out = np.any([np.zeros_like(outline), *apart], axis=0) & ~outline
    matte = np.where(out, 0, matte)
    trust = np.zeros_like(outline)                      # where the matte has a say: near the things it holds
    for thing in things or (outline,):
        if held(thing, matte) >= HELD:
            trust |= thing
    blind = outline & ~trust
    matte = np.where(blind, 1, matte)
    places, solid, reach = [], outline.copy(), max(24, side // 25)

    def parts(mask):
        labels, count = ndimage.label(mask, eight)
        for i, at in enumerate(ndimage.find_objects(labels), 1):
            wide = tuple(slice(max(0, e.start - 3 * rim), e.stop + 3 * rim) for e in at)
            yield labels[wide] == i, wide

    # Holes and notches
    for hole, at in parts(ndimage.binary_fill_holes(_closed(outline, max(4, round(side / 60)))) & ~outline & ~out):
        size = int(hole.sum())
        about = outline[at] & ndimage.binary_dilation(hole, eight, iterations=2)
        unseen = about.any() and blind[at][about].mean() > .5
        if np.median(matte[at][hole]) >= .9 or unseen and size <= (side / 60) ** 2:
            solid[at] |= hole
        elif unseen and not _touches_border(hole, at, outline.shape):
            whole = _full(hole, at, outline.shape)
            if _shows_ground(picture, whole, outline, ~_grown(outline | whole, rim) & ~out, reach):
                places.append((whole, False, "a hole in the outline that no matte rules on"))
            else:
                solid |= whole
    filled = solid & ~outline

    # Thin parts that hang on it: a line is faint here and there, haze and hatching beside the thing are faint throughout
    seen = matte >= .12
    thin = _slim(seen, slim) & ~solid & ~out
    labels, count = ndimage.label(thin | (_grown(solid, rim) & seen & ~solid & ~out), eight)
    good = np.zeros(count + 1, bool)
    if count:
        away = np.where(_grown(solid, rim), 0, labels)
        size = np.maximum(np.bincount(away.ravel(), minlength=count + 1), 1)
        good = np.bincount(away.ravel(), matte.ravel(), count + 1) / size >= .4
        on = np.zeros(count + 1, bool)
        on[np.unique(labels[_grown(solid, 2)])] = True
        good &= on
        if out.any():                                       # what runs along a named neighbour is that one's edge
            good &= np.bincount(away[_grown(out, rim)], minlength=count + 1) / size <= .6
        good[0] = False
    added = thin & good[labels]

    # Ends the outline missed
    ends, beside = np.zeros_like(outline), _grown(solid | added, 3)
    sure = matte if agreed is None else agreed              # an end that one model alone holds is a question
    beyond = (matte >= .5) & ~solid & ~added & ~out
    for end, at in [*parts(_shrunk(beyond & (sure >= .5), 1)), *parts(_shrunk(beyond & (sure < .5), 1))]:
        if not (end & beside[at]).any():
            continue
        size, whole = int(end.sum()), int(outline.sum())
        both = bool((sure[at][end] >= .5).all())
        end = _grown(end, 1) & (matte[at] >= .5) & ~solid[at] & ~out[at]
        end &= (sure[at] >= .5) == both
        if both and size <= END * whole:
            ends[at] |= end
            if size > (side / 60) ** 2:
                places.append((_full(end, at, outline.shape), True, "the matte added this to the outline"))
        elif (side / 60) ** 2 < size <= ASK * whole:
            places.append((_full(end, at, outline.shape), False, "the matte holds this beside the outline"))
    want = solid | added | ends

    lines = _whiskers(picture, want, matte if faint is None else faint, out)

    # Gaps: the outline ran over them, the matte sees through, and they show the ground
    gaps = np.zeros_like(outline)
    ground = ~_grown(want, rim) & (matte <= .02)
    sure_thing = want & (matte >= .9)
    for gap, at in parts(_shrunk(trust & outline & (matte <= .05), 1)):
        if gap.sum() < 6:
            continue
        gap = _full(gap, at, outline.shape)
        if _shows_ground(picture, gap, sure_thing, ground, reach):
            gaps |= gap
        else:
            places.append((gap, True, "the matte sees through the outline here"))
    want = want & ~gaps | lines

    inside = np.pad(want, 1, mode="edge")
    deep = ndimage.distance_transform_edt(inside)[1:-1, 1:-1]
    trimap = np.full(outline.shape, 128, np.uint8)
    trimap[(deep > rim) & ((matte >= .9) | (deep > 4 * rim))] = 255
    trimap[~_grown(want, rim) | gaps | out & ~_grown(want, max(1, rim // 2))] = 0      # a named neighbour begins at its own outline
    facts = {"filled_px": int(filled.sum()), "added_px": int((added | ends).sum()), "opened_px": int(gaps.sum()), "line_px": int(lines.sum()),
             "unruled": bool(blind.any())}
    return want, trimap, places, facts


def _full(part, at, shape):
    import numpy as np

    out = np.zeros(shape, bool)
    out[at] = part
    return out


def _touches_border(part, at, shape):
    return bool(any(e.start == 0 and part.take(0, axis).any() or e.stop >= size and part.take(-1, axis).any()
                    for axis, (e, size) in enumerate(zip(at, shape))))

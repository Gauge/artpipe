"""What a lifted thing leaves behind, for `layer_rounds`: the shared fill paints it, here only is told what goes with the thing.

`hidden` asks `layer_fill_shared` for the drawings of each large thing and of the small ones together, finds in them what the
thing throws, and has them joined again so that only the thing, its edge and its shade change. All else is the picture's own,
pixel for pixel. Every drawing is kept to be chosen from; none is refused. `carry_on` fills slivers without a model."""
from __future__ import annotations

from functools import partial, reduce
from pathlib import Path

SHARED = 3              # things of a round that are taken away one by one, those that cover most; the others leave together
BIG = 0.02              # share of the picture a thing covers from which it leaves by itself
GROW = 0.01             # of the longer side
MARGIN = 0.004          # of the longer side: the edge of a lifted thing that is painted beneath it
WORDS = 6               # things named in one instruction
GROUPS = 6              # groups of small things in a round at most; in a round that is fuller they get more things each
HANG = 0.05             # of the longer side: how far loose hairs and twigs reach out of a mask
STRAND = 22             # levels by which a strand differs from the ground without it
SHADE = 0.02            # share of a reflection from which it counts
CONTINUED = "only the colours beside it run on here, without their pattern"


def grown(mask, share=GROW):
    import cv2
    import numpy as np
    import layer_own

    r = max(2, round(max(mask.shape) * share))
    if r > 12:                                          # a large kernel is slow, the distance is not
        return cv2.distanceTransform(1 - mask.astype(np.uint8), cv2.DIST_L2, 5) <= r if mask.any() else mask.copy()
    return layer_own.grow(mask, r)


def _parts(mask):
    """Separate places of a mask, largest first; ones that nearly touch are one."""
    import cv2
    import numpy as np

    r = max(1, round(max(mask.shape) * 0.012))
    joined = cv2.morphologyEx(np.pad(mask.astype(np.uint8), r), cv2.MORPH_CLOSE, np.ones((2 * r + 1, 2 * r + 1), np.uint8))[r:-r, r:-r]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined | mask.astype(np.uint8))
    for k in sorted(range(1, count), key=lambda k: -stats[k, 4]):
        yield (labels == k) & mask


def window(mask, share):
    """Slices of the box of `mask` with `share` of the longer side round it, or None where it is empty."""
    import numpy as np
    import layer_own

    x0, y0, x1, y1 = layer_own.box(np.asarray(mask) > 0)
    if x1 <= x0:
        return None
    pad = round(max(mask.shape) * share) + 2
    return (slice(max(0, y0 - pad), y1 + pad), slice(max(0, x0 - pad), x1 + pad))


def carry_on(picture, hole, seed=17, side=None):
    """Continue the colours at the edge of a hole when no model paints there."""
    import layer_fill

    if side is None and (win := window(hole, 0.1)):
        out = picture.astype("uint8")
        out[win] = carry_on(picture[win], hole[win], seed, max(hole.shape))
        return out
    return layer_fill._smooth(picture, layer_fill.sources(~hole, hole), hole)


def edge_connected(body, edge, stop):
    """Keep edge pixels with a path back to the body outside a shadow."""
    from scipy import ndimage

    return ndimage.binary_propagation(body, mask=body | (edge & ~stop))


def halo(lit, drawn, mask, stop=None):
    """bool (H, W): how far each part of `mask` fades out beside itself, further than the border of a crisp thing."""
    import numpy as np
    from scipy import ndimage
    import layer_matte

    side, out = max(mask.shape), np.zeros(mask.shape, bool)
    win = window(mask, HANG + 0.01)
    if win is None:
        return out
    soft = layer_matte.soft_reach(lit[win], drawn[win], mask[win], max(2, round(side * MARGIN)), round(side * HANG))
    if soft.any():
        beyond, near = ndimage.distance_transform_edt(~mask[win], return_indices=True)
        reach = beyond <= soft[tuple(near)]
        if stop is not None and stop[win].any():
            reach = edge_connected(mask[win], reach, stop[win])
        out[win] = reach
    return out


def own_edge(lit, drawn, mask, where):
    """bool (H, W): places of `where` that hang on `mask` and show its edge or its contact shade on what `drawn` shows there: a mix of the
    colour beside them in the mask and of the drawn ground, or that ground with less light. What only looks different in the drawing does not count."""
    import numpy as np
    from scipy import ndimage
    from layer_matte import GAP

    out, win = np.zeros(mask.shape, bool), window(mask, HANG)
    if win is None or not (where & grown(mask, MARGIN)).any():
        return out
    mine, a, d = mask[win], lit[win][..., :3].astype(np.float32), drawn[win][..., :3].astype(np.float32)
    found = np.zeros(mine.shape, bool)
    for deep in (0, 3):                                 # its outline, and its colour within
        core = ndimage.binary_erosion(mine, iterations=deep, border_value=1) if deep else mine
        if not core.any():
            continue
        near = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
        for axis in (a[tuple(near)] - d, -d):
            share = ((a - d) * axis).sum(axis=2) / np.maximum((axis ** 2).sum(axis=2), 1)
            found |= (np.abs(a - d - share[..., None] * axis).max(axis=2) <= GAP[0]) & (share > 0) & (share <= 1.05) & (np.abs(a - d).max(axis=2) > GAP[0])
    found = ndimage.binary_closing(np.pad(found | mine, 1), np.ones((3, 3)))[1:-1, 1:-1] & where[win] | mine
    out[win] = ndimage.binary_propagation(mine, mask=found, structure=np.ones((3, 3), bool)) & ~mine
    return out


def strands(lit, drawn, where, still=()):
    """bool (H, W): what hangs out of the hole `where` and left with the thing: loose hairs, twigs, threads that its mask missed.
    They run from its edge and grow fewer with the distance. Ground that the model only drew anew differs far off as
    well; on eight known drawings a looser rule took such ground and made it worse. Hairs that all reach far are missed."""
    import cv2
    import numpy as np
    from scipy import ndimage

    side, out = max(where.shape), np.zeros_like(where)
    win = window(where, HANG + 0.02)
    if win is None:
        return out
    hole, k = where[win], side / max(where[win].shape)
    beside = grown(hole, HANG * k) & ~hole
    for m in still:
        beside &= ~m[win]
    if beside.sum() < 100:
        return out
    a, b = (cv2.GaussianBlur(x[win], (0, 0), 0.7).astype(np.float32) for x in (lit, drawn))
    off, w, wide = (a - b) * beside[..., None], beside.astype(np.float32), side * 0.012
    off -= cv2.GaussianBlur(off, (0, 0), wide) / np.maximum(cv2.GaussianBlur(w, (0, 0), wide), 1e-3)[..., None]     # an edit's own tone
    off = np.abs(off).max(axis=2) * beside
    faint = off > max(6.0, 2.5 * float(np.median(off[beside])))
    clear = off > STRAND
    away = ndimage.distance_transform_edt(~hole)
    groups, _ = ndimage.label(faint, np.ones((3, 3)))
    found = np.zeros_like(hole)
    for part in _parts(hole):                           # each thing by itself
        mine = beside & grown(part, HANG * k)
        close, far = mine & (away <= side * HANG / 4), mine & (away > side * HANG / 2)
        if not close.any() or (far.any() and clear[far].mean() > 0.25 * clear[close].mean()):
            continue
        held = np.intersect1d(groups[grown(part, 2.5 / max(part.shape)) & faint], groups[clear & mine])
        found |= np.isin(groups, held[held > 0]) & mine
    out[win] = ndimage.binary_dilation(found) & beside
    return out


def _hanging(rim, stay):
    """`rim` without the solid pieces that lie on a thing of `stay` (bool masks): a thread or a soft edge is narrower than the margin round
    a thing. A wider piece is that other thing, into which the cutout ran on."""
    import numpy as np
    from scipy import ndimage

    if not any((rim & m).any() for m in stay):
        return rim
    wide = 2 * max(1, round(max(rim.shape) * MARGIN)) + 1
    rim = rim.copy()
    for m in stay:
        ids, _ = ndimage.label(rim & m, np.ones((3, 3)))
        rim &= ~np.isin(ids, np.setdiff1d(ids[ndimage.binary_erosion(ids > 0, np.ones((wide, wide)))], 0))
    return rim


def word_of(name, rows=()):
    """What a row is called without its number: `tree_3` is a tree. What the caller called it always stands."""
    import source_recipe

    row = dict(rows).get(name, {})
    word = row.get("word") or source_recipe.layer_word(name) or "object"
    if row.get("word") and "caller" in (row.get("found"), row.get("source")):
        return word
    return "object" if word in ("unnamed", "rest", "rest paint") else word       # a surface nobody named: the finder calls it so


def spot(box, view):
    """Where a box lies in a view, in words an edit model follows: "at the bottom left"."""
    x, y = ((box[i] + box[i + 2]) / 2 - view[i] for i in (0, 1))
    x, y = x / max(view[2] - view[0], 1), y / max(view[3] - view[1], 1)
    across, down = "left" if x < .36 else "right" if x > .64 else "", "top" if y < .33 else "bottom" if y > .67 else ""
    if not across and not down:
        return "in the middle"
    return f"at the {down} {across}".replace("  ", " ").rstrip() if down else f"on the {across}"


def _patches(mask):
    """Labels of `mask`; a crack of a few pixels does not part a patch."""
    import cv2
    import numpy as np
    from scipy import ndimage

    return ndimage.label(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))[0] * mask


WHOLLY = 0.8            # share of a connected shade that leads to one thing, from which all of it is that thing's
ROUGH = 0.25            # step of light between neighbouring pixels from which a line was drawn anew and no shade lifted
TINT = 0.2              # step of light per colour by which most of a painted shadow of one tint varies around its middle
SMALL = 640             # longer side of the copy in which shade is followed to its thing


def thrown_on_things(before, drawings, casters, ones, stay=()):
    """bool (H, W): `thrown` for a thing on a figure, where the shade lies on cloth and skin with lines of their own: the shade that the things `ones` (numbers in `casters`, their masks) throw, on whatever it lies. What most
    drawings made lighter is shade; the light has the one direction in which most of it leads back to a thing, and the first
    thing met there, other than the one it lies on, threw it. `stay`: masks of the things that
    stay. Shade keeps what it lies on, so where a thing changed all over, or lines went, something was taken and nothing was lit.
    Only shade that touches its thing is taken: farther off
    the drawings are lighter in places they only drew anew, and a shadow that lies apart comes from the finder (`falls`)."""
    import cv2
    import numpy as np

    h, w = before.shape[:2]
    k = min(1.0, SMALL / max(h, w))
    size = max(1, round(w * k)), max(1, round(h * k))
    soft = lambda x: cv2.GaussianBlur(cv2.resize(x, size, interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 1) + 1  # noqa: E731
    most = lambda votes: np.sum(votes, axis=0) * 2 > len(votes)  # noqa: E731
    label, none, reach = np.zeros(size[::-1], np.float32), np.zeros((h, w), bool), 4
    for i, m in enumerate(casters, 1):
        small = cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        label[small > 0] = i
        if i - 1 in ones:
            reach = max(reach, round(0.75 * max(cv2.boundingRect(small)[2:])))
    own = [i + 1 for i in ones]
    mine = np.isin(label, own)
    if not mine.any() or not len(drawings):
        return none
    near = cv2.dilate(mine.astype(np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8)) > 0
    stay = [cv2.resize(np.asarray(m).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 for m in stay]
    first, lit, lighter = soft(before), [], []
    for drawing in drawings:
        share, tone = soft(drawing) / first, np.ones(3)
        calm = ~mine & (np.abs(share.mean(axis=2) - 1) < 0.05)
        if calm.any():                                  # an edit shifts the whole picture a little
            share /= (tone := np.median(share[calm], axis=0))
        lit.append(_lit(share, near & ~mine, stay))
        lighter.append((drawing.astype(np.float32).sum(axis=2) + 3) / (before.astype(np.float32).sum(axis=2) + 3) > 1.05 * tone.mean())
    shade = most(lit)
    if shade.sum() < 30:
        return none
    step = max(1, reach / 80)

    def led_back(angle):
        """(score, what each shaded pixel leads to) for light from this side."""
        met, far, turn = np.zeros_like(label), np.zeros_like(label), np.radians(angle)
        for d in np.arange(step, reach + step, step):
            there = cv2.warpAffine(label, np.float32([[1, 0, d * np.cos(turn)], [0, 1, d * np.sin(turn)]]), size, flags=cv2.INTER_NEAREST)
            first = ~mine & (met == 0) & (there > 0) & (there != label)
            met[first], far[first] = there[first], d
        led, close = shade & (met > 0), np.isin(met, own) & (far <= max(2, reach / 12))
        return (led / (1 + 3 * far / reach)).sum() / shade.sum() + (0.5 * shade[close].mean() if close.any() else 0), met

    rough = max(range(0, 360, 15), key=lambda a: led_back(a)[0])
    met = max((led_back(rough + a) for a in (-10, -5, 0, 5, 10)), key=lambda t: t[0])[1]
    # A shadow that hangs together is one thing's: a corner that just misses it goes along, or stays with the other it belongs to.
    _, pieces = cv2.connectedComponents(shade.astype(np.uint8))
    count = lambda m: np.bincount(pieces[shade & m], minlength=pieces.max() + 1)  # noqa: E731
    all_, here = np.maximum(count(shade), 1), np.isin(met, own)
    touches = count(cv2.dilate(mine.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) > 0
    a, b = count(here) / all_, count((met > 0) & ~here) / all_
    whole, part = touches & (b < 1 - WHOLLY), touches & (a >= 1 - WHOLLY)
    found = shade & (whole[pieces] | here & part[pieces])
    # The copy is coarse, so its edge is looked for again in the picture itself.
    full = lambda m: cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)  # noqa: E731
    r = 2 * round(3 / k) + 1
    return (full(found) > 0) | (cv2.dilate(full(found), np.ones((r, r), np.uint8)) > 0) & most(lighter) & (full(shade & ~found) == 0)


def _lit(share, where, stay):
    """bool: what in `where` one drawing lit and did not take. `share`: its light by that of the picture before."""
    import cv2
    import numpy as np

    opened = lambda m, by: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, by)  # noqa: E731
    square = np.ones((3, 3), np.uint8)
    mean, low = share.mean(axis=2), share.min(axis=2)
    shade = (low > 1.05) & (np.ptp(share, axis=2) < np.maximum(0.35, 0.9 * (mean - 1)))
    shade = where & (opened(shade & where, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0)
    # A painted shadow may be of another colour than its ground, say purple on brown: then the drawing lifts one tint all over
    # and none more at its edge. A thing that was taken had an outline there, and that is gone too.
    tinted, changed = where & (low > 0.9) & (mean > 1.2), np.abs(share - 1).max(axis=2) > 0.15
    for m in stay:
        if m.any() and changed[m].mean() > 0.5:
            shade &= ~m
            tinted &= ~m
    light, tints = np.log(mean), np.log(np.maximum(share, 1e-3))
    rough = cv2.dilate(light, square) - cv2.erode(light, square) > ROUGH
    shade = opened(shade & ~rough, square) > 0
    _, spots, boxes, _ = cv2.connectedComponentsWithStats(opened(tinted, square))
    for n, (x, y, bw, bh, area) in enumerate(boxes[1:], 1):
        at = np.s_[max(0, y - 5):y + bh + 5, max(0, x - 5):x + bw + 5]
        spot = spots[at] == n
        edge = where[at] & (cv2.dilate(spot.astype(np.uint8), square, iterations=4) > cv2.erode(spot.astype(np.uint8), square, iterations=4))
        if (area >= 30 and (np.abs(tints[at][spot] - np.median(tints[at][spot], axis=0)).max(axis=1) < TINT).mean() > 0.7
                and (light[at][edge] > np.median(light[at][spot]) + TINT).mean() < 0.2):
            shade[at] |= spot
    return shade


def _wide(shade):
    """`shade` (bool) without its threads: a line or an outline that a drawing moved is no shade."""
    import numpy as np
    from scipy import ndimage

    return ndimage.binary_opening(shade, np.ones((7, 7), bool))


def thrown(shadows, mine, others=(), darker=()):
    """(bool, bool): the shade that the things in `mine` throw, and what stays on the ground though it may be theirs.
    `shadows`: what `layer_shadow.by_difference` finds in each drawing; most must have lifted it. Shade that hangs together with
    its thing leaves with it. Where it touches another of `others` (masks) too it stays, for nobody can tell whose it is; so
    does what lies apart, unless the caller names it (`falls`), and what is only `darker` beside the thing (bool, per drawing)
    without being told as its shade."""
    import numpy as np
    from scipy import ndimage

    ours, doubt = np.zeros(mine.shape, bool), np.zeros(mine.shape, bool)
    shade = (np.sum([s > SHADE for s in shadows], axis=0) * 2 > len(shadows)) & ~mine
    border = MARGIN + 3 / max(mine.shape)
    dim = (np.sum(darker, axis=0) * 2 > max(1, len(darker))) & ~shade & ~mine & ~reduce(np.logical_or, others, mine)
    if dim.any():
        dim, count = ndimage.label(_wide(dim))
        doubt = np.isin(dim, np.setdiff1d(dim[grown(mine, border)], 0))
    if not shade.any():
        return ours, doubt
    pieces = _patches(shade)
    pwin = window(shade, border)
    touch = lambda m: np.setdiff1d(pieces[grown(m, border)], 0)  # noqa: E731
    size, here, there = np.bincount(pieces.ravel()), touch(mine), np.zeros(0, int)
    for m in others:                                    # what it lies on did not throw it
        if pwin is not None and not m[pwin].any():
            continue
        lies = np.flatnonzero(np.bincount(pieces[m], minlength=len(size)) * 2 > size)
        there = np.union1d(there, np.setdiff1d(touch(m & ~mine), lies))
    return np.isin(pieces, np.setdiff1d(here, there)), doubt | np.isin(pieces, np.intersect1d(here, there))


def taken_too(before, after, where):
    """bool: the drawing took away what shows in `where` (bool) instead of only lighting it anew. Relit, its fine marks stay in place
    (they agree by 0.68 to 0.86 in the pictures looked at); gone, they agree by nothing (0.00 to 0.02). A plain place has no marks and tells nothing."""
    import cv2
    import numpy as np

    win = window(where, 0.01)
    if not win or np.count_nonzero(where) < 40:
        return False
    # the edge of a shade ends with the place: only what lies inside it speaks for a thing
    at, marks = cv2.erode(where[win].astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=1) > 0, []
    if np.count_nonzero(at) < 40:
        return False
    share = np.maximum(cv2.GaussianBlur(at.astype(np.float32), (0, 0), 4), 1e-3)      # what lies beside the place says nothing of it
    for picture in (before, after):
        grey = np.asarray(picture)[win][..., :3].astype(np.float32).mean(axis=2)
        marks.append((grey - cv2.GaussianBlur(np.where(at, grey, 0), (0, 0), 4) / share)[at])
    old, new = marks
    if old.std() < 6:
        return False
    return float((old * new).sum()) < 0.25 * float(np.sqrt((old ** 2).sum() * (new ** 2).sum()))


def shade_of(before, after, mine, stays):
    """(shadow, reflection, darker) of one drawing without the thing in `mine`, as `thrown` takes them: `layer_shadow.by_difference`,
    and bool (H, W) where the picture is only darker than the drawing, outside what `stays` (bool)."""
    import numpy as np
    import layer_shadow

    shadow, reflection, other = layer_shadow.by_difference(before, after, mine)
    return shadow, reflection, other & ~stays & (before.sum(axis=2, dtype=np.int32) < after.sum(axis=2, dtype=np.int32))


def seam_ground(picture, drawn, changes, free):
    """bool (H, W): ground beside `changes`, within `free`, that has to come from the drawing too, or the seam would run through something:
    from the seam on as far as the two show different things there. A drawing that is a little lighter or darker all over shows the same."""
    import numpy as np
    from scipy import ndimage
    from layer_matte import GAP

    out, win = np.zeros(changes.shape, bool), window(changes | free & (picture != drawn).any(axis=2), 0)
    if win is None:
        return out
    mine, ground = changes[win], free[win]
    off = ndimage.gaussian_filter(drawn[win][..., :3].astype(np.float32) - picture[win][..., :3], (1, 1, 0))
    at = np.argwhere(ground)
    if not len(at):
        return out
    at = at[::max(1, len(at) // 20000)]
    flat = lambda y, x: np.column_stack([np.ones(len(y)), y / 1000, x / 1000])  # noqa: E731  the tone all over: a level and a slope
    values, some = off[tuple(at.T)], np.ones(len(at), bool)
    tone = np.vstack([np.median(values, axis=0), np.zeros((2, 3))])
    for _ in range(5):
        some = np.abs(values - flat(*at.T) @ tone).max(axis=1) <= GAP[0]
        if some.sum() < 50:
            break
        tone = np.linalg.lstsq(flat(*at[some].T), values[some], rcond=None)[0]
    y, x = np.nonzero(ground)
    other = np.zeros(ground.shape, bool)
    other[y, x] = np.abs(off[y, x] - flat(y, x) @ tone).max(axis=1) > GAP[0]
    other = ndimage.binary_opening(np.pad(other | mine, 1, mode="edge"), np.ones((3, 3)))[1:-1, 1:-1] & ground
    run = ndimage.binary_propagation(other & ndimage.binary_dilation(mine, iterations=3), mask=other, structure=np.ones((3, 3)))
    if run.any():                                       # its soft end, and the way to the seam
        run = ndimage.binary_dilation(run, iterations=3) & ground
    out[win] = run
    return out


def _islands(gone, shade, dark=None):
    """bool (H, W): what the leaving shade encloses or nearly does. Pixels there that were found too dark or too faint for shade
    would stand as dark specks and slits in the paint. With `dark` (bool, darker in the picture than in the drawings) only what mostly is
    so, of any size: a shade can tint what it lies on so much that only its edge was known as one."""
    import numpy as np
    from scipy import ndimage

    out = np.zeros(gone.shape, bool)
    win = window(shade, 0.01)
    if win is None:
        return out
    r = max(2, round(max(gone.shape) * 0.002))
    here = np.pad(gone[win], r)
    near = ndimage.distance_transform_edt(~here) <= r
    closed = (ndimage.distance_transform_edt(near) > r) & ~here
    holes = ndimage.binary_fill_holes(here | closed) & ~here
    ids, count = ndimage.label(holes, np.ones((3, 3)))
    if count:
        least = (0.02 * max(gone.shape)) ** 2             # a larger one is a place the shade leaves out
        touched = np.unique(ids[ndimage.binary_dilation(np.pad(shade[win], r), np.ones((3, 3))) & holes])
        size = np.bincount(ids.ravel())
        good = np.flatnonzero(size <= least if dark is None else np.bincount(ids[np.pad(dark[win], r)], minlength=len(size)) * 2 > size)
        inner = np.isin(ids, np.setdiff1d(np.intersect1d(good, touched), 0))
        out[win] = inner[r:-r, r:-r]
    return out


def _analyze_draft_task(task):
    """Run per-draft shade/strand/halo/edge analysis for `hidden` inside a worker process."""
    import numpy as np

    (c, base, is_pixel, gone, stays, stay, place, known_fall, protected, hangs,
     kept_whole, need_bared, left, out, rim_zone) = task
    full = _whole(c, base, pixel_art=bool(is_pixel))
    lit = shade_of(base, full, gone, stays)
    for m in stay:
        dark = m & ~gone & ((lit[0] > SHADE) | lit[2])
        if dark.any() and taken_too(base, full, m & ~place & grown(dark, 0.01)):
            lit[0][m], lit[1][m], lit[2][m] = 0, 0, False
    dimmed = base.sum(axis=2, dtype=np.int32) < full.sum(axis=2, dtype=np.int32)
    darker = lit[2] & ~stays & dimmed
    stop = (lit[0] > SHADE) | known_fall | protected
    hair = strands(base, full, place, (*stay, stop)) | (
        hangs & ~stop & (np.abs(full.astype(np.int16) - base).max(axis=2) > 6)
    )
    soft = halo(base, full, gone, stop)
    edge = own_edge(base, full, gone, place & kept_whole)
    bared = left & (np.abs(full.astype(np.int16) - out).max(axis=2) > 6) if need_bared else None
    delta = full[rim_zone].astype(np.int16) - base[rim_zone]
    lit_rim = (delta.sum(axis=1) >= 6) & (delta.min(axis=1) >= -2)
    return full, lit[0], lit[1], dimmed, darker, hair, soft, edge, bared, lit_rim


def _join_draft_task(task):
    """Run per-draft `joined` compositing (when no hand grip is active) inside a worker process."""
    import numpy as np
    from draft_join import evened
    import layer_fill_shared as fill

    image, c, base, out, changes, beside, has_hold, is_pixel, draft_rims, gone, protected, kept_whole = task
    shape = base.shape[:2]
    image, wrote, lost = np.asarray(image)[..., :3], changes, []
    x0, y0, x1, y1 = c["patch_box"]
    drawn, share, inside = base.copy(), np.zeros(shape, np.float32), np.zeros(shape, bool)
    if (laid_on := c.get("patch_matched")) is not None:
        drawn[y0:y1, x0:x1], share[y0:y1, x0:x1], inside[y0:y1, x0:x1] = laid_on, c["patch_mask"] / 255, True
    if has_hold:
        wrote = changes | (seam_ground(base, drawn, changes, inside & ~(changes | beside)) & (image != base).any(axis=2))
        lost = fill.also_gone(base, image, changes, taken=wrote)
        for lx0, ly0, lx1, ly1 in (q["box"] for q in lost):
            wrote[ly0:ly1, lx0:lx1] &= changes[ly0:ly1, lx0:lx1]
    image = np.where(wrote[..., None], image, out)
    if not is_pixel and inside.any():
        raw = np.where(wrote[..., None], drawn, out)
        tone = evened(raw, wrote, drawn, seen=inside & ~wrote & (raw == base).all(axis=2)).astype(np.float32) - raw
        image = np.clip(np.rint(image + tone * share[..., None]), 0, 255).astype(np.uint8)
    witness_out = None
    if draft_rims and c.get("raw_path"):
        witness_out = _draft_rim(base, c, gone, is_pixel, protected | kept_whole)
        rim, backing, available = witness_out
        exact = (gone | rim) & available & ~protected
        if is_pixel:
            import pixel_layers
            exact &= ~pixel_layers.Cells(is_pixel, shape).whole(~exact)
        image[exact] = backing[exact]
        wrote = wrote | exact
    return (image, wrote, lost), witness_out


def _whole(c, picture, *, pixel_art=False):
    """A candidate's raw drawing on the whole canvas."""
    import numpy as np
    import layer_fill_shared as fill
    from PIL import Image

    with Image.open(c["raw_path"]) as im:
        raw = np.asarray(im.convert("RGB"))
    box = tuple(c["draft_box"]) if c.get("draft_box") else (0, 0, picture.shape[1], picture.shape[0])
    return fill._paste_crop(picture, raw, box, pixel_art=pixel_art)


def _group_draft(base, candidate, target, removal, neighbours, source_boxes, pixel_style, *,
                 protected=None, cut=None, gone_answer=None, accounted=None, keep_names=()):
    """Use the same uncut drawing as a removal in edit."""
    import layer_saves
    import removal_base

    options = dict(pixel_art=bool(pixel_style), protected=protected, connected=True,
                   gone_answer=gone_answer, accounted=accounted, keep_names=keep_names)
    saves = layer_saves.CURRENT.get()
    if saves is None:
        return removal_base.compose(base, candidate, target, removal, neighbours, source_boxes, cut=cut, **options)

    key = saves.finding_key("connected-join", [
        base, Path(candidate["raw_path"]), candidate.get("draft_box"), target, removal,
        neighbours, source_boxes, bool(cut), options,
    ])
    hit, answer = saves.recalled(key)
    if hit:
        result, crops = answer
        for batch in crops:                 # restore cutout evidence and the local cut cache in its normal order
            cut(batch)
        return result

    crops, complete = [], True

    def traced(batch):
        nonlocal complete
        crops.append(batch)
        found = cut(batch)
        complete &= found is not None and all(mask is not None for mask in found)
        return found

    result = removal_base.compose(base, candidate, target, removal, neighbours, source_boxes,
                                  cut=traced if cut else None, **options)
    if complete:
        saves.remember(key, (result, crops))
    return result


def _part_draft_base(base, current, candidate, target, owned, pixel_style, source_boxes, evidence):
    """A redo of just one part still has that part's existing paint boundary."""
    import numpy as np
    import pixel_layers
    import removal_base

    rim, backing, available = evidence
    owned = owned | rim
    if bounds := candidate.get("draft_box"):
        x0, y0, x1, y1 = bounds
        drawn = np.zeros_like(owned)
        drawn[y0:y1, x0:x1] = True
        owned &= drawn
    cells = pixel_layers.Cells(pixel_style, target.shape) if pixel_style else None
    if cells is not None:
        owned = ~cells.whole(~owned)
    output, _, _ = removal_base.compose(base, candidate, target, owned | target, (), source_boxes,
                                        pixel_art=bool(pixel_style), protected=~owned)
    if cells is not None:
        output = cells.spread(cells.colours(output, owned))
    exact = (target | rim) & owned
    merged = np.where(owned[..., None], output, current)
    if not pixel_style and exact.any():
        keep_src = ~target & exact & (backing == base).all(axis=2)
        backing = removal_base._seam_tone(merged, backing, exact, available, exact, feather=0)
        if keep_src.any():
            backing[keep_src] = base[keep_src]
    merged[exact] = backing[exact]
    return merged, owned


def _draft_rim(source, candidate, target, pixel_style, blocked):
    """An outline that is continuous with the thing and absent from its plate."""
    import numpy as np
    from scipy import ndimage as ndi
    import photo_rim
    import pixel_layers
    import removal_base
    import seam_cut

    raw, available = removal_base._load_plate(source, candidate, bool(pixel_style))
    reach = max(4, round(max(target.shape) / 140))
    fit = available & ~grown(target, .025)
    backing, _ = removal_base._tone(source, raw, fit & seam_cut.tone_pairs(source, raw, fit))
    if blocked is None:
        blocked = np.zeros_like(target)
    rim = photo_rim.outer_line(source, backing, target, reach)
    if win := window(target, .012):
        mark, src, plate = target[win], source[win].astype(np.int16), backing[win].astype(np.int16)
        distance, inner = ndi.distance_transform_edt(~mark, return_indices=True)
        near = (distance <= reach) & ~mark & available[win] & ~blocked[win]
        # A colour visible again one pixel away is an alignment shift, not missing paint.
        padded = np.pad(plate, ((1, 1), (1, 1), (0, 0)), mode="edge")
        h, w = mark.shape
        absent = np.minimum.reduce([np.abs(src - padded[y:y+h, x:x+w]).max(axis=2)
                                    for y in range(3) for x in range(3)]) > 10
        paint = src[tuple(inner)] - plate
        observed = src - plate
        share = (observed.astype(np.float32) * paint).sum(axis=2) / np.maximum(
            (paint.astype(np.float32)**2).sum(axis=2), 1)
        # A weak alpha has little foreground colour to explain a mismatch.
        # A strong edge alone can be foliage or grit in the old background.
        error = np.abs(observed - share[..., None] * paint).max(axis=2)
        continuous = (share > .12) & (share <= 1.2) & (error < 13 * np.sqrt(np.maximum(share, 0)))
        coherent = near & absent & continuous
        joined = ndi.binary_propagation(mark, mask=mark | coherent, structure=np.ones((3, 3)))
        rim[win] |= joined & ~mark
    if pixel_style:
        cells = pixel_layers.Cells(pixel_style, target.shape)
        rim, blocked = cells.whole(rim), cells.whole(blocked | ~available)
    return rim & ~target & ~blocked & available, backing, available


def _bases_sheet(source, draft):
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps

    left, right = (ImageOps.contain(Image.fromarray(a), (600, 560)) for a in (source, draft))
    sheet = Image.new("RGB", (left.width + right.width, left.height + 23), "#f1f0ec")
    text = ImageDraw.Draw(sheet)
    for x, label, image in ((0, "Source base", left), (left.width, "Draft base", right)):
        text.text((x + 4, 4), label, fill="black")
        sheet.paste(image, (x, 23))
    return np.asarray(sheet)



def _loss_sheet(source, drawing, places):
    """The numbered loss is visible on the source and next to the proposed answer."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps

    panels = [ImageOps.contain(Image.fromarray(im), (640, 600)) for im in (source, drawing)]
    width, height = panels[0].size
    sheet = Image.new("RGB", (width * 2, height + 23), "#f1f0ec")
    pen = ImageDraw.Draw(sheet)
    for side, label, panel in zip((0, 1), ("Source", "Joined drawing"), panels):
        sheet.paste(panel, (side * width, 23))
        pen.text((side * width + 4, 4), label, fill="black")
        for place in places:
            x, y, u, v = place["box"]
            coords = [round(ix * width / source.shape[1]) + side * width if j % 2 == 0
                      else round(ix * height / source.shape[0]) + 23 for j, ix in enumerate((x, y, u, v))]
            pen.rectangle(coords, outline="#ff187e", width=2)
            pen.text((coords[0]+3, coords[1]+3), str(place["number"]), fill="white", stroke_width=2, stroke_fill="black")
    return np.asarray(sheet)


def grouped(things):
    """Small things in groups that lie near each other, as one instruction names only so many. `things`: with "mask"."""
    import numpy as np

    def split(some, few):
        if few < 2:
            return [some]
        spread = np.ptp([t[1] for t in some], axis=0)
        some = sorted(some, key=lambda t: t[1][int(spread[1] > spread[0])])
        left = few // 2
        cut = round(len(some) * left / few)
        return split(some[:cut], left) + split(some[cut:], few - left)

    middle = [(t, [float(v.mean()) for v in np.nonzero(t["mask"])[::-1]]) for t in things]
    return [[t for t, _ in g] for g in split(middle, groups(len(things)))] if things else []


def large(things):
    """Those that leave one by one, with four drawings each: all that lies on another thing that stays (`alone`), and with them up to
    `SHARED` in all of what covers most. `drafted`: what `alone` was when the round was drawn first, None for a thing added since. Those keep
    their turn, and with it the seed of their drawings."""
    import layer_order

    rank = layer_order.place_rank({t.get("id", k): t["mask"] for k, t in enumerate(things)})
    some = sorted((k for k, t in enumerate(things) if t.get("alone") or t["mask"].mean() >= BIG),
                  key=lambda k: (not things[k].get("alone"), rank[things[k].get("id", k)]))
    some = some[:max(SHARED, sum(bool(t.get("alone")) for t in things))]
    if any("drafted" in t for t in things):
        some.sort(key=lambda k: (things[k].get("drafted") is None, not things[k].get("drafted"), rank[things[k].get("id", k)]))
    return [things[k] for k in some]


def groups(count):
    return min(GROUPS, -(-count // WORDS))


def _together(things, number=1):
    """One entry for several small things that leave in one instruction."""
    import numpy as np

    said = list(dict.fromkeys(t["name"] for t in things))
    if len(said) > 1:
        said = [", ".join(f"the {n}" if i else n for i, n in enumerate(said[:-1])) + f" and the {said[-1]}"]
    belongs = list(dict.fromkeys(b for t in things for b in t.get("belongs") or ()))
    behind = list(dict.fromkeys(b for t in things for b in (t.get("behind") or "").split(", ") if b))
    effects = ["their cast shadows"]
    if any(t.get("mirrors") is not None and t["mirrors"].any() for t in things):
        effects.append("their reflections")
    return {"id": things[0]["id"] if len(things) == 1 else f"small_things_{number}", "name": said[0], "mask": np.any([t["mask"] for t in things], axis=0),
            "belongs": belongs if len(things) == 1 else effects, "behind": ", ".join(behind[:4]) or None,
            "take": next((t["take"] for t in things if t.get("take")), None),
            "on": things[0].get("on"), "left": things[0].get("left"), "gripped": any(t.get("gripped") for t in things), "worn": all(t.get("worn") for t in things), "hands": _stood(things),
            "of": [n for t in things for n in t["of"]]}


def _stood(things):
    """The hands that left before one of these things, as one (mask, picture), or None."""
    import numpy as np

    stood = [t["hands"] for t in things if t.get("hands") is not None]
    return (np.any([m for m, _ in stood], axis=0), stood[0][1]) if stood else None


def emptied(thing, view=None, still=()):
    """The instruction that says what the picture shows without `thing`: "Remove" recolours a large plane
    or leaves a hat in the air, the empty place in words does not. "left": tells for the picture or a cut of it what stays, in words, the farthest
    first, and whether people do (`still`: ids of the others of this call that the picture shows): an "empty" place with "nobody" in it would send them away with the thing. None: nothing to name there."""
    left, company = thing["left"](view, **({"still": still} if still else {}))
    if not left:
        return None
    only = f"{', '.join(left[:-1])} and {left[-1]} in front of it" if len(left) > 1 else left[0]
    if company:
        return (f"The same place without the {thing['name']}: {only}. They all stay as they are, in their places, and what the {thing['name']} covered "
                f"of them is seen whole. No {thing['name']}, no shadow of it. Same style, same light, same colours, same camera.")
    return (f"The same place, empty: only {only}. Nobody and nothing stands in front: no {thing['name']}, no shadow of it. "
            "Same style, same light, same colours, same camera.")


def as_told(thing):
    """The instruction in the caller's own words (`say`): what really lies where `thing` stands."""
    return (f"The same place without the {thing['name']}. Where the {thing['name']} was: {str(thing['say']).strip().rstrip('.')}. Everything else stays as it is, "
            f"in its place, and nothing new is added. No {thing['name']}, no shadow of it. Same style, same light, same colours, same camera.")


def _front_first(turns, things):
    """The turns, a cover before what it lies on (`over`): what is still covered cannot be taken out from beneath. Rings are settled as
    in the plan of the rounds (`layer_order.free`)."""
    import layer_order

    over = {t["id"]: set(t.get("over") or ()) for t in things}
    held = [{t["id"] for t in things if set(t["of"]) & set(turn["of"])} for turn in turns]
    above = {k: {j for j in range(len(turns)) if j != k and any(over[a] & held[k] for a in held[j])} for k in range(len(turns))}
    by_id = layer_order.place_rank({t["id"]: t.get("mask") for t in turns})
    rank, left, out = {k: by_id[t["id"]] for k, t in enumerate(turns)}, list(range(len(turns))), []
    while left:
        out.append(layer_order.free(left, above, rank)[0])
        left.remove(out[-1])
    return [turns[k] for k in out]


def in_turns(things):
    """[(number, turn, wave)]: how the things of one round leave, what is large by itself and small things together. The number is the turn's place
    front to back, on which its seed hangs. All turns of one wave can be drawn at once: none of them stands on another. `things`: as `hidden` takes them."""
    import numpy as np

    things = [{**t, "of": [k]} for k, t in enumerate(things)]
    big = large(things)
    small = [t for t in things if not any(t is b for b in big)]
    worn = list(dict.fromkeys(t["on"] for t in small if t.get("on")))      # what one person wears is asked for apart from the room's things
    small = [g for w in (None, *worn) for g in grouped([t for t in small if t.get("on") == w])]
    turns = _front_first([*(_together([b]) for b in big), *(_together(g, k) for k, g in enumerate(small, 1))], things)
    over = {t["id"]: set(t.get("over") or ()) for t in things}
    held = [{things[k]["id"] for k in t["of"]} for t in turns]
    near, waves = [grown(t["mask"], HANG) for t in turns], []
    for k in range(len(turns)):
        before = [j for j in range(k) if np.any(near[k] & turns[j]["mask"]) or np.any(near[j] & turns[k]["mask"])]
        covers = [waves[j] for j in range(k) if any(over[a] & held[k] for a in held[j])]
        first = max(covers, default=0) + 1
        waves.append(next(w for w in range(first, len(turns) + len(covers) + 2) if w not in {waves[j] for j in before}))
    return sorted(((n, t, w) for n, (t, w) in enumerate(zip(turns, waves))), key=lambda row: (row[2], row[0]))


def _drawings_sign(candidates, before, outline, settings):
    """The sign of the drawings of one thing as they came from the model: an answer that names it is about these and no others."""
    from hashlib import blake2b
    import json
    import numpy as np
    from PIL import Image

    told = blake2b(digest_size=4)
    told.update(json.dumps(settings, sort_keys=True, default=str).encode())
    told.update(np.ascontiguousarray(before).data)
    told.update(np.ascontiguousarray(outline).data)
    for c in candidates:
        told.update(json.dumps([c["id"], c.get("seed"), c.get("prompt")]).encode())
        if c.get("raw_path"):
            with Image.open(c["raw_path"]) as im:
                told.update(np.asarray(im.convert("RGB")).tobytes())
    return told.hexdigest()


def hidden(picture, things, casters=(), *, runner=None, seed=17, kept=None, recipe=None, look=None, stay=(), picks=None, pixel_art=None, rim=None,
           detect_reflections=True, keep_shade=None, save_drafts=False, drafts=None, hold=None, ask=False, invented=None, again=None, figures=(), shades=None, signs=None,
           paired_bases=False, draft_rims=False, edit_model=None, group_cut=None, group_stays=None, group_keep=(), kept_answer=None, gone_answer=None):
    """(picture without `things`, record). `things`: {"id", "name" in words, "mask", "belongs", "behind" (words), "take" (the
    drawing the caller chose), "on" (the person who wears it), "alone" (bool, it is not taken away together
    with others), "over" (ids of things of this call it lies in front of),
    "falls" and "mirrors" (bool, a shadow and a mirror image the caller knows of)}. `casters`: masks of the other things that throw
    shade of their own. `stay`: masks of what must not be touched where loose hairs are looked for. `rim`: bool (H, W), what a
    cutout shows of the things outside their masks (`layer_matte.loose`). `recipe`: the picture's own
    model for a light pass, as `fill_behind` takes it. `kept(id, drawing, picture)` keeps a drawing and returns where.
    Each draft is made on `picture`, the accepted one of the step before, and joined onto what this step has so far.
    `picks`: optional `{id: drawing}` map for this round, matching both single things and `small_things_N` groups.
    With `detect_reflections=False` only a supplied reflection mask can separate a reflection; a 2D bool mask limits automatic
    reflections to that surface plus any supplied reflection mask. `keep_shade` is the mask of shade reserved for later rounds.

    `hold`: bool (H, W), what stays and is no ground. With it the ground beside a thing may come from the drawing as well, up to where both
    show the same; without it nothing beside the thing changes.

    `figures`: masks of the persons who stay, with what is theirs, on whom nothing of `things` lies. They stay the source's to the pixel: what
    a drawing lights anew on them is no shade that leaves, nor one that goes on behind the thing.

    `ask`: nothing is accepted that the caller has not chosen. A thing without `take` has its drawings made and named in `waiting`, and what
    touches it waits for that choice (`later`), as it is drawn on the picture that the choice gives. `invented(pictures, own)`: what speaks
    against each of {drawing: picture}, as {drawing: [mark]}: {"word", "at"}, a thing in `own` (bool, what they painted) of which the source
    shows no pixel, and {"lost", "at"}, a thing gone that stays. Such a drawing goes behind the others and has its `marks` in `tries`. Where
    all of a thing make something up, the thing waits too, unless the caller chose. `again`: {id: {"say", "seed"}}, the caller's own words
    for what lies there, or another seed. `shades`: {id: [(box, bool (H, W) or None, id of its owner)]}, whose the shade is that is asked about beside a
    thing. That of a thing that leaves or has left goes too, other shade stays; `told_shade` in the record: [(owner, bool)], `asked_shade`: {id: bool}.
    `signs`: {id: sign}, the sheet that `picks` were made on (`_drawings_sign`). A choice made on other drawings takes nothing: the thing waits, `stale`.

    `drafts`: what the caller asks of the drafts of each thing, `(id) -> [{"edit_model", "prompt"?}]` (`removal_drafts`).

    `paired_bases` shows draft-base alternatives, chosen by appending `_draft_base` to a candidate ID.
    Rounds pass named outlines in `group_stays` and default to the connected drawing. Redo works within its existing part.

    The record: `ways`, `made` (uint8 map into `ways`, from 1), `tries` (every drawing with its notes), `open` (what to look at),
    `went` (bool, shade that left with the things), `with_it` (bool, all that left with them: place, edge, shade, hair), `mirrored` (float, their reflections), `strands` (bool), `edits`,
    `waiting` and `later` (both empty when all was accepted), `unseen` (ids of what was taken without the caller's choice),
    `hands` [(id, bool mask of a hand that gripped it, bool mask of it as it now comes whole from a drawing)].

    A thing with "worn" lies on a person, whose pose the drawings are told to keep. One with "gripped" has its hands made whole (`layer_hands`, with `look.hands`). Its "hands": (bool mask, picture) of those that
    left before it."""
    import re
    import shutil
    import tempfile
    from hashlib import blake2b as digest
    import numpy as np
    from scipy import ndimage
    import layer_fill_shared as fill
    from draft_join import evened
    import layer_hands
    import layer_leftovers
    import paths
    import pixel_layers

    out, shape = picture.copy(), picture.shape[:2]
    is_pixel = pixel_layers.measured(out, pixel_art) or False
    record = {"ways": [], "made": np.zeros(shape, np.uint8), "tries": [], "open": [], "open_ways": [], "edits": 0,
              "went": np.zeros(shape, bool), "with_it": np.zeros(shape, bool), "mirrored": np.zeros(shape, np.float32), "strands": np.zeros(shape, bool),
              "shadow_doubt": np.zeros(shape, bool), "drafts": [], "waiting": [], "later": [], "unseen": [], "hands": [], "told_shade": [], "asked_shade": {}, "stands": {}}
    group_join = group_stays is not None
    record["whole_losses"], record["group_notices"] = [], []
    cutouts = {}

    def cut_source(crops):
        keys = [(c.shape, digest(c.tobytes(), digest_size=16).digest()) for c in crops]
        missing = {k: c for k, c in zip(keys, crops) if k not in cutouts}
        if missing:
            cutouts.update(zip(missing, group_cut(list(missing.values())) or ()))
        return [cutouts.get(key) for key in keys]
    if draft_rims:
        record.update(rim=np.zeros(shape, bool), backing=picture.copy(), backed=np.zeros(shape, bool))

    def add_open(entry, way_id=0):
        record["open"].append(entry)
        record["open_ways"].append(int(way_id))
    things = [{**t, "of": [k]} for k, t in enumerate([t for t in things if t["mask"].any()])]
    several = {b["id"] for b in large(things)}
    turns = in_turns(things)
    root = Path(paths.code_root) / "data/artpipe/tmp/layer_paint"
    root.mkdir(parents=True, exist_ok=True)

    def told(what, ones):
        """bool: the shade or mirror images that the caller knows of these things."""
        return np.any([np.zeros(shape, bool), *(things[k][what] for k in ones if things[k].get(what) is not None)], axis=0)

    def way(**row):
        if row not in record["ways"]:
            record["ways"].append(row)
        return record["ways"].index(row) + 1

    def box(mask):
        y, x = np.nonzero(mask)
        return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]

    masks, left, laid = [t["mask"] for t in things], np.zeros(shape, bool), np.zeros(shape, bool)
    planned_lift = reduce(np.logical_or, masks, np.zeros(shape, bool)) if group_join else None
    undecided, print_of, mask_of, delta_of = np.zeros(shape, bool), {}, {}, {}
    rim = rim if rim is None else _hanging(rim, stay)
    for place_, (n, t, _) in enumerate(turns):
        few = t["id"] not in several
        if picks and picks.get(t["id"]):
            t = {**t, "take": picks[t["id"]]}
        if again and again.get(t["id"]):
            t = {**t, **{k: again[t["id"]].get(k) for k in ("say", "seed")}}
        gone, own = t["mask"], None
        if (undecided & grown(gone, HANG)).any():       # it is drawn where that is gone, on what the caller chooses there
            record["later"].append(t["id"])
            undecided |= gone | told("falls", t["of"])
            continue
        # What leaves in one step is drawn on the picture it began with, so another choice for one asks for no new drawing of the others.
        # Only what touches a thing that left before it, or its shade, is drawn where that is gone.
        on = [n_ for n_, m in print_of.items() if (m & grown(gone, HANG)).any()]
        if on:
            deps = set(on)
            while more := {d for n_ in deps for d in record["stands"].get(n_, {}).get("on") or () if d not in deps}:
                deps |= more
            dep_left = reduce(np.logical_or, (mask_of[n_] for n_ in deps if n_ in mask_of), np.zeros(shape, bool))
            dep_delta = reduce(np.logical_or, (delta_of[n_] for n_ in deps if n_ in delta_of), np.zeros(shape, bool))
            base = np.where(dep_delta[..., None], out, picture)
        else:
            dep_left, base = np.zeros(shape, bool), picture
        stood = record["stands"][t["id"]] = {"on": on, "edits": 0}
        # What stays is the source's to the pixel, also under the margin round the thing. Only what the picture shows of the thing there leaves.
        kept_whole = np.zeros(shape, bool) if hold is None else reduce(np.logical_or, stay, hold) & ~(gone | left)
        if hold is not None and rim is not None:
            kept_whole &= ~(rim & grown(gone, HANG))
        if t.get("hands") is not None:                  # a hand that left before the thing it grips stands again: only so its drafts keep it
            base = np.where(t["hands"][0][..., None], t["hands"][1], base)
        place, number_, res, stage = grown(gone, MARGIN), int(seed) + 1000 * n if t.get("seed") is None else int(t["seed"]), None, Path(tempfile.mkdtemp(dir=root))
        known_fall = told("falls", t["of"]) & ~t["mask"]
        known_glass = told("mirrors", t["of"]) & ~t["mask"]
        protected = told("falls", [k for k in range(len(things)) if k not in t["of"]])
        if keep_shade is not None:
            protected |= keep_shade
        protected &= ~(gone | known_fall | known_glass)

        pose = layer_hands.KEEP if t.get("gripped") else layer_hands.POSE if t.get("worn") else None

        def draw(steps, number, tag=f"thing_{number_}", few=few, t=t, pose=pose):
            if few:                                     # small things have one seed: whole picture and tight cut
                steps = [s for s in steps if not re.search(r"_2(_d\d+)?(_own)?$", s["id"])]
            if t.get("say"):
                told_ = " ".join([as_told(t), *([pose] if pose else [])])
                steps = [fill.resaid(s, told_) if re.fullmatch(r"(whole|tight)_\d", s["id"]) else s for s in steps]
            elif t.get("left") and (t.get("worn") or not few and not t.get("on")):
                # Of what lies on a person every second drawing hears these words: asked to remove a belt, the model leaves one standing.
                which = ("tight_1" if few else r"(whole|tight)_2") if t.get("worn") else r"(whole|tight)_\d"
                still = {things[k]["id"] for k, m in enumerate(masks) if k not in t["of"] and (m & ~dep_left).any()}
                words = {"whole": emptied(t, None, still), "tight": emptied(t, fill.tight_crop_box(gone, shape)[0], still)}
                steps = [{**s, "prompt": " ".join([said_, *([pose] if pose else [])])} if s.get("kind") == "edit" and re.fullmatch(which, s["id"])
                         and (said_ := words[s["id"][:5]]) else s for s in steps]
            reports, dirs = runner([{**s, "id": f"{tag}_{s['id']}"} for s in steps], number)
            record["edits"] += len(steps)
            stood["edits"] += len(steps)
            stood["stopped"] = any(r.get("stopped") for r in reports.values())
            return tuple({s["id"]: d[f"{tag}_{s['id']}"] for s in steps if f"{tag}_{s['id']}" in d} for d in (reports, dirs))
        try:
            why = "no model draws in this run"
            if runner:
                res = fill.fill_behind(base, gone, t["name"], belongs=t["belongs"], behind=t["behind"], recipe=recipe, seeds=(number_, number_ + 1),
                                       runner=draw, stage=stage, keep=True, include_unfit=True, pixel_art=is_pixel or pixel_art, extra_words=pose,
                                       standing=[*(m & ~left for k, m in enumerate(masks) if k not in t["of"]), *casters, *stay],
                                       drafts=drafts([things[k] for k in t["of"]]) if drafts else None,
                                       **({"edit_model": edit_model} if edit_model else {}))
                why = res.get("reason")
            asks, whose = [], (shades or {}).get(t["id"], ())
            going = {o["id"] for k, o in enumerate(things) if k in t["of"] or not (o["mask"] & ~left).any()}

            def answered(asked):
                """(bool, bool): what of the shade `asked` about goes now, and what stays, as the caller said."""
                goes, waits = np.zeros(shape, bool), np.zeros(shape, bool)
                for at, owner in whose:
                    m = asked & at if isinstance(at, np.ndarray) else asked.copy()
                    if at is not None and not isinstance(at, np.ndarray):
                        m[:] = False
                        m[at[1]:at[3], at[0]:at[2]] = asked[at[1]:at[3], at[0]:at[2]]
                    if not m.any():
                        continue
                    record["told_shade"].append((owner, m))
                    (goes if owner in going else waits)[m] = True
                    for k, o in enumerate(things):
                        if o["id"] == owner:            # it leaves later in this call, and its shade with it
                            things[k] = {**o, "falls": m if o.get("falls") is None else o["falls"] | m}
                return goes, waits
            sheet = stale = None
            if res and res["candidates"]:
                sheet = _drawings_sign([c for c in res["candidates"] if c.get("join_variant") != "tight"],
                                       base, gone, [number_, t.get("say"), recipe, edit_model])
                redrawn = t.get("say") or t.get("seed") is not None
                if t["take"] and (signs or {}).get(t["id"], None if redrawn else sheet) != sheet:
                    stale, t = t["take"], {**t, "take": None}
                stood["sheet"] = sheet
                if whose and not stale:
                    figure = reduce(np.logical_or, figures, np.zeros(shape, bool)) & ~left
                    goes, waits = answered(fill.measured_shade(res, shape)[1] & ~(gone | known_fall | known_glass | protected | figure))
                    known_fall, protected = known_fall | goes, protected | waits
                shadows, mirrored, darker, dimmed, hairs, softs, lit_rims, bared, edges = [], [], [], [], [], [], [], [], []
                drawings, grip, as_drawn = {}, None, lambda i: i.removesuffix("_tight_join")
                stays = reduce(np.logical_or, stay, np.zeros(shape, bool))
                hangs = place & False if rim is None else rim & grown(place, HANG)
                rim_zone = grown(known_fall, .005) & ~(known_fall | t["mask"] | protected) if known_fall.any() else known_fall
                once = lambda found: [c for c in found["candidates"] if c.get("join_variant") != "tight"]  # noqa: E731
                once_list = once(res)
                import layer_pool
                import layer_shadow
                if (shape[0] * shape[1] >= layer_pool.MIN_PIXELS
                        and layer_pool.worker_limit(len(once_list)) > 1
                        and shade_of is _ORIG_SHADE_OF and strands is _ORIG_STRANDS
                        and halo is _ORIG_HALO and own_edge is _ORIG_OWN_EDGE
                        and layer_pool.unpatched((layer_shadow, "by_difference"))):
                    need_bared = bool(on)
                    draft_tasks = [
                        (c, base, bool(is_pixel), gone, stays, stay, place, known_fall, protected, hangs,
                         kept_whole, need_bared, dep_left if need_bared else None, base if need_bared else None, rim_zone)
                        for c in once_list
                    ]
                    for c, (full, sh, mir, dim, drk, hr, sf, ed, br, lr) in zip(
                        once_list, layer_pool.map_ordered(_analyze_draft_task, draft_tasks)
                    ):
                        if t.get("gripped") and hasattr(look, "hands"):
                            drawings[c["id"]] = full
                        shadows.append(sh)
                        mirrored.append(mir)
                        dimmed.append(dim)
                        darker.append(drk)
                        hairs.append(hr)
                        softs.append(sf)
                        edges.append(ed)
                        if need_bared:
                            bared.append(br)
                        lit_rims.append(lr)
                else:
                    for c in once_list:                     # the second join of a drawing is no second vote
                        full = _whole(c, base, pixel_art=bool(is_pixel))
                        if t.get("gripped") and hasattr(look, "hands"):
                            drawings[c["id"]] = full
                        lit = shade_of(base, full, gone, stays)
                        for m in stay:                      # a neighbour that the drawing left out throws no shade: it stands there
                            dark = m & ~gone & ((lit[0] > SHADE) | lit[2])
                            if dark.any() and taken_too(base, full, m & ~place & grown(dark, 0.01)):
                                lit[0][m], lit[1][m], lit[2][m] = 0, 0, False
                        shadows.append(lit[0])
                        mirrored.append(lit[1])
                        dimmed.append(base.sum(axis=2, dtype=np.int32) < full.sum(axis=2, dtype=np.int32))
                        darker.append(lit[2] & ~stays & (base.sum(axis=2, dtype=np.int32) < full.sum(axis=2, dtype=np.int32)))
                        stop = (lit[0] > SHADE) | known_fall | protected
                        hairs.append(strands(base, full, place, (*stay, stop)) |
                                     hangs & ~stop & (np.abs(full.astype(np.int16) - base).max(axis=2) > 6))
                        softs.append(halo(base, full, gone, stop))
                        edges.append(own_edge(base, full, gone, place & kept_whole))
                        if on:                              # only there does made paint show the next thing
                            bared.append(dep_left & (np.abs(full.astype(np.int16) - base).max(axis=2) > 6))
                        delta = full[rim_zone].astype(np.int16) - base[rim_zone]
                        lit_rims.append((delta.sum(axis=1) >= 6) & (delta.min(axis=1) >= -2))
                most = lambda votes: np.sum(votes, axis=0) * 2 > len(votes)  # noqa: E731
                place = place | most(softs)             # out of focus or glowing: all of its edge leaves, not just the border of a crisp thing
                # Where a thing before it left in this call, there is only made paint, and it shows this thing: that goes along.
                if bared and (more := most(bared) & ~protected).any():
                    place = ndimage.binary_propagation(place, mask=place | more, structure=np.ones((3, 3), bool))
                hair, mirror = most(hairs) & ~place, most([m > SHADE for m in mirrored])
                if detect_reflections is False:
                    mirror &= known_glass
                elif detect_reflections is not True:
                    mirror &= (np.asarray(detect_reflections, bool) | known_glass)
                shade, doubt = thrown(shadows, gone, [*(m & ~left for k, m in enumerate(masks) if k not in t["of"]), *casters], darker)
                # What the drafts show to have gone with it leaves here too, on whatever it lies, but not on what stands beside it.
                lit_gone, unsure = fill.measured_shade(res, shape)
                stand = reduce(np.logical_or, figures, np.zeros(shape, bool)) & ~left
                shade &= ~stand
                unsure &= ~(known_fall | known_glass | stand)
                others = reduce(np.logical_or, [*(m & ~left for k, m in enumerate(masks) if k not in t["of"]), *casters], np.zeros(shape, bool))
                standing = others | stays | (False if hold is None else hold)         # what a drawing did to these is no shade that is sure
                wide = max(1, round(max(shape) * MARGIN))
                shut = lambda m: ndimage.binary_closing(np.pad(m, wide), np.ones((3, 3)), iterations=wide)[wide:-wide, wide:-wide]  # noqa: E731
                on_it = most(edges) | (lit_gone & ~standing | shade & ~others) & ~unsure     # its edge and its shade lie on what it stands on
                kept_whole &= ~(on_it | place & ~others & shut(on_it | gone) & ~shut(gone))      # and no thin line stays between them
                unsure = unsure & lit_gone & ~(gone | hair | protected)
                shade_review = unsure.copy()
                unsure &= ~place
                lit_gone = lit_gone & ~(unsure | standing | place | hair | protected)           # nobody has said whose it is, so it stays
                shade = (shade | mirror | lit_gone) & ~(unsure | place | hair | protected | stand)
                rim_fall = np.zeros(shape, bool)
                if rim_zone.any():
                    rim_fall[rim_zone] = most(lit_rims)
                shade |= known_fall | known_glass | rim_fall & ~stand
                enclosed = partial(_islands, place | shade | hair, shade)
                patch = _patches(tinted := enclosed(most(dimmed)) & stays & ~(protected | stand))
                tinted &= ~np.isin(patch, np.setdiff1d(patch[ndimage.binary_dilation(unsure, np.ones((3, 3)))], 0))      # beside what is asked about it is part of the question
                shade |= enclosed() & ~(protected | stays) | tinted
                patch = _patches(doubt)
                doubt &= ~np.isin(patch, np.setdiff1d(patch[shade], 0)) & ~place & ~hair      # the caller settled that one
                if whose:
                    goes, waits = answered(doubt)
                    shade, doubt = shade | goes, doubt & ~(goes | waits)
                say_whose = f'say whose it is with your drawing for {t["id"]}: `whose` with its number on the sheet, or "shade": NAME in `picks` for all of it'
                named = layer_leftovers.pieces          # loose pixels are no question
                if named(shade_review).any():
                    record["asked_shade"][t["id"]] = shade_review.copy()
                    asks.append({"check": "shade", "at": box(shade_review), "tried": 0, "hint": True, "say":
                                 f"what lies here beside {t['name']} breaks off or is gone in the drawings, but it may belong to something else, so it stayed; {say_whose}"})
                if doubt.sum() >= 40:
                    record["shadow_doubt"] |= doubt & ~stays
                if named(doubt).any():
                    record["asked_shade"][t["id"]] = doubt | record["asked_shade"].get(t["id"], False)
                    asks.append({"check": "shade", "at": box(doubt), "tried": 0,
                                 "say": f"it is darker here beside {t['name']} than in the drawing without it; whether that is its shade was not clear, so it stayed; {say_whose}"})
                for ask_ in asks:
                    add_open(ask_)
                if drawings:
                    grip = layer_hands.Grip(base, gone, drawings, look.hands, stay)
                    if not grip.hands:
                        grip = None
                        add_open({"check": "hand", "at": box(gone), "tried": 0, "hint": True, "say": layer_hands.LOOSE.format(name=t["name"])})
                changes = (place & ~kept_whole | shade | hair & ~kept_whole) & ~protected
                own = changes
                shade, hair = shade & own, hair & own
                m_here = shade & mirror
                if m_here.any():
                    mwin = window(m_here, 0)
                    record["mirrored"][mwin] = np.maximum(
                        record["mirrored"][mwin],
                        np.where(m_here[mwin], np.median([m[mwin] for m in mirrored], axis=0), 0),
                    )
                told_m = known_glass & shade
                if told_m.any():
                    record["mirrored"] = np.maximum(record["mirrored"], told_m.astype(np.float32))
                del shadows, mirrored, darker, dimmed, hairs, softs, bared, edges
                beside = ~changes
                if hold is not None:                    # the ground may change; not a thing that stays, nor what this step does elsewhere
                    beside &= reduce(np.logical_or, [m & ~left for k, m in enumerate(masks) if k not in t["of"]], hold | protected | (laid if base is picture else gone & False))
                rejoined = dict(source=base, thing_mask=gone, thing_name=t["name"], neighbours=beside, goes_too=changes & ~gone if (changes & ~gone).any() else None,
                                include_unfit=True, stage=stage / "again", keep_matched=True,
                                ground_shade=(lit_gone, unsure))

                witnesses = {}

                def witness(c):
                    if c["id"] not in witnesses:
                        witnesses[c["id"]] = _draft_rim(base, c, gone, is_pixel, protected | kept_whole)
                    return witnesses[c["id"]]

                def joined(image, c):
                    """(the picture with this drawing on it, bool: what it wrote, [what nobody named and it left out: that stays])"""
                    image, wrote, lost = np.asarray(image)[..., :3], changes, []
                    x0, y0, x1, y1 = c["patch_box"]
                    drawn, share, inside = base.copy(), np.zeros(shape, np.float32), np.zeros(shape, bool)
                    if (laid_on := c.get("patch_matched")) is not None:
                        drawn[y0:y1, x0:x1], share[y0:y1, x0:x1], inside[y0:y1, x0:x1] = laid_on, c["patch_mask"] / 255, True
                    if hold is not None:
                        wrote = changes | (seam_ground(base, drawn, changes, inside & ~(changes | beside)) & (image != base).any(axis=2))
                        lost = fill.also_gone(base, image, changes, taken=wrote)
                        for x0, y0, x1, y1 in (q["box"] for q in lost):
                            wrote[y0:y1, x0:x1] &= changes[y0:y1, x0:x1]
                    image = np.where(wrote[..., None], image, out)
                    if not is_pixel and inside.any():       # the tone of the drawing meets the picture's, as far as the drawing has a share
                        raw = np.where(wrote[..., None], drawn, out)
                        tone = evened(raw, wrote, drawn, seen=inside & ~wrote & (raw == base).all(axis=2)).astype(np.float32) - raw
                        image = np.clip(np.rint(image + tone * share[..., None]), 0, 255).astype(np.uint8)
                    if draft_rims and c.get("raw_path"):
                        import removal_base

                        rim, backing, available = witness(c)
                        exact = (gone | rim) & available & ~protected
                        if is_pixel:
                            import pixel_layers
                            exact &= ~pixel_layers.Cells(is_pixel, shape).whole(~exact)
                        elif exact.any():
                            keep_src = ~gone & exact & (backing == base).all(axis=2)
                            backing = removal_base._seam_tone(image, backing, exact, available, exact, protected, feather=0)
                            if keep_src.any():
                                backing[keep_src] = base[keep_src]
                        image[exact] = backing[exact]
                        wrote = wrote | exact
                    if grip:
                        image, grip.laid = grip.lay(image, as_drawn(c["id"]), pixel_art=is_pixel)
                        wrote = wrote | grip.laid
                    return image, wrote, lost
                take = t["take"]
                use_draft_base = paired_bases and isinstance(take, str) and take.endswith("_draft_base")
                native_take = take.removesuffix("_draft_base") if use_draft_base else take
                use_draft_base |= group_join and not take
                try:
                    res = fill.rejoin_behind(res, **rejoined, **({"choose": native_take} if native_take else {"unattended": True}))
                except ValueError as exc:               # the choice names no drawing that is there
                    if not t["take"]:
                        raise
                    why, t["take"], use_draft_base = str(exc), None, group_join
                    add_open({"check": "unseen", "at": box(place), "tried": 0, "hint": True, "say": why})
                    res = fill.rejoin_behind(res, **rejoined, unattended=True)
                once_each = once(res)
                drawn_as, laid_as = {}, {}
                if (not grip and shape[0] * shape[1] >= layer_pool.MIN_PIXELS
                        and layer_pool.worker_limit(len(once_each)) > 1
                        and seam_ground is _ORIG_SEAM_GROUND
                        and getattr(evened, "__module__", None) == "draft_join"
                        and layer_pool.unpatched((fill, "also_gone"))):
                    join_tasks = [
                        (fill.pick_candidate(res, c["id"], source=base)["image"], c, base, out, changes, beside,
                         hold is not None, is_pixel, draft_rims, gone, protected, kept_whole)
                        for c in once_each
                    ]
                    for c, (jres, wout) in zip(once_each, layer_pool.map_ordered(_join_draft_task, join_tasks)):
                        drawn_as[c["id"]] = jres
                        laid_as[c["id"]] = None
                        if wout is not None:
                            witnesses[c["id"]] = wout
                else:
                    for c in once_each:
                        drawn_as[c["id"]] = joined(fill.pick_candidate(res, c["id"], source=base)["image"], c)
                        laid_as[c["id"]] = grip.laid if grip else None
                proposal, strange = res["proposal"], {}
                if invented and drawn_as:
                    strange = invented({k: v[0] for k, v in drawn_as.items()}, reduce(np.logical_or, [v[1] for v in drawn_as.values()]))
                if not t["take"] and (grip or t.get("worn")) and len(once_each) > 1:       # nobody chose: one without the thing, that shows the hands best
                    stands = lambda c: any(not n.endswith(" stayed") for n in fill.still_there(c))  # noqa: E731  (what goes too here is only its shade and hair)
                    best = max(once_each, key=lambda c: (not stands(c), not strange.get(c["id"]), *(grip.rank(c["id"]) if grip else ()), c["id"] == proposal))["id"]
                    proposal = best if best != as_drawn(proposal) else proposal
                elif not t["take"] and strange.get(as_drawn(proposal)) and (clean := [c for c in once_each if not strange.get(c["id"])]):
                    proposal = fill.unattended_decision(clean)["proposal"] or proposal
                draft_bases, group_facts = {}, {}
                selected = next(c for c in res["candidates"] if c["id"] == proposal)
                if paired_bases and (kept or use_draft_base):
                    import removal_base

                    from layer_saves import CURRENT

                    saved = CURRENT.get()
                    if is_pixel:
                        source_boxes = []
                    elif saved is None:
                        source_boxes = removal_base._body_boxes(base)
                    else:
                        source_boxes = saved.measure("body-boxes", base, lambda: removal_base._body_boxes(base))
                    variants = once_each if any(c["id"] == proposal for c in once_each) else [*once_each, selected]
                    neighbours = [(name, mask & ~(gone | left)) for name, mask in group_stays or ()]
                    for c in variants:
                        if not c.get("raw_path"):
                            continue
                        drawing = c["id"]
                        if group_join:
                            told_gone = gone_answer & grown(gone, .10) if gone_answer is not None else np.zeros_like(gone)
                            lifted = gone | known_fall | known_glass | told_gone
                            firm = protected | kept_answer if kept_answer is not None else protected
                            if base is picture:
                                firm = firm | left
                            image, alpha, facts = _group_draft(base, c, gone, lifted, neighbours, source_boxes, is_pixel,
                                                               protected=firm & ~gone, cut=cut_source if group_cut else None,
                                                               gone_answer=told_gone, accounted=planned_lift | known_fall | known_glass,
                                                               keep_names=group_keep)
                            wrote = alpha > 0
                            image = np.where(wrote[..., None], image, out)
                            if grip:
                                image, hand_paint = grip.lay(image, as_drawn(drawing), pixel_art=is_pixel)
                                image[protected] = out[protected]
                                wrote = np.any(image != out, axis=2)
                            group_facts[drawing] = facts
                        else:
                            image, wrote = _part_draft_base(base, out, c, gone, changes, is_pixel, source_boxes, witness(c))
                            if grip:
                                image, hand_paint = grip.lay(image, as_drawn(drawing), pixel_art=is_pixel)
                                allowed = ~protected & (wrote | hand_paint)
                                image = np.where(allowed[..., None], image, out)
                                wrote |= hand_paint & ~protected
                        draft_bases[drawing] = (image, wrote, [])
                    if group_join and not t["take"] and proposal in group_facts:
                        def group_rank(cid):
                            facts = group_facts[cid]
                            losses = sum(p["kind"] == "missing" for p in facts["places"])
                            hands = grip.rank(as_drawn(cid)) if grip else ()
                            return facts["raw_target"].get("gone") is not False, -losses, *hands, not strange.get(cid), cid == proposal

                        proposal = max(group_facts, key=group_rank)
                        selected = next(c for c in res["candidates"] if c["id"] == proposal)
                    use_draft_base &= proposal in draft_bases
                    if invented and group_join and draft_bases:       # joined another way, a drawing may show other things
                        for k, marks in invented({k: v[0] for k, v in draft_bases.items()}, reduce(np.logical_or, [v[1] for v in draft_bases.values()])).items():
                            strange[f"{k}_draft_base"] = [m for m in marks if "word" in m]          # what is lost has numbers of its own
                full_drawing = group_join and use_draft_base
                if full_drawing:
                    record["group_join"] = True
                    chosen_facts = group_facts[proposal]
                    record["whole_losses"].extend(chosen_facts["whole_losses"])
                    record["group_notices"].extend(
                        (things[t["of"][0]]["id"], {"check": "also_gone", "at": p["box"], "tried": 0, "hint": True,
                                                  "say": f"the drawing without {t['name']} left out {p.get('name', 'source paint')}. It stayed in the source where the differences separate"})
                        for p in chosen_facts["places"] if p["kind"] == "missing" and p["kept"] and not p.get("joined_loss")
                    )
                    record["group_notices"].extend(
                        (things[t["of"][0]]["id"], {"check": "left", "at": p["box"], "tried": 0, "hint": True,
                                                  "say": f"Part of {t['name']} still stands here in the selected drawing. Try a drawing which removes it."})
                        for p in chosen_facts["places"] if p["kind"] == "target_remnant"
                    )
                    record["group_notices"].extend(
                        (things[t["of"][0]]["id"], {"check": "also_gone", "at": p["box"], "tried": 0, "hint": True,
                                                  "say": f"{p['name']}: {p['reason']}."})
                        for p in chosen_facts["places"] if p.get("joined_loss") and p.get("reason")
                    )
                new, own, lost = (draft_bases[proposal] if use_draft_base else drawn_as[proposal] if proposal in drawn_as
                                  else joined(res["image"], selected))
                if use_draft_base:
                    changes = own
                elif grip:
                    changes = changes | (laid_as[proposal] if proposal in laid_as else grip.laid)
                all_strange = bool(drawn_as) and all(any("word" in m for m in strange.get(k, ())) for k in (*drawn_as, *(f"{k}_draft_base" for k in draft_bases if group_join)))
                if draft_rims and selected.get("raw_path"):
                    rim, backing, available = witness(selected)
                    # An accessory can touch the target but carry a handle or lead further out.
                    # This is only the witness; a verified whole outline still decides what leaves.
                    seen_here = available & grown(gone, .10) & ~(protected | kept_whole)
                    record["backing"][seen_here] = (new if full_drawing else backing)[seen_here]
                    record["backed"] |= seen_here
                    record["rim"] |= rim & own
                    changes = changes | (rim & own)
                files, taken_way, first = [], 0, len(record["tries"])
                candidates = once_each if proposal not in draft_bases or proposal in drawn_as else [*once_each, selected]
                for c in candidates:
                    row = {"way": "redraw", "engine": c["engine"], "seed": c["seed"], "try": 1}
                    shown = drawn_as[c["id"]][0] if c["id"] in drawn_as else joined(res["image"], c)[0]
                    files.append(kept(t["id"], c["id"], shown) if kept else c["id"])
                    group = {"sheet": sheet, **({"group": t["id"]} if len(t["of"]) > 1 else {})}
                    cid = c["id"]
                    alternative = draft_bases.get(cid)
                    comparison = kept(t["id"], f"{cid}_bases", _bases_sheet(shown, alternative[0])) if kept and alternative else None
                    record["tries"].append({**row, **group, **({"base": "source", "comparison": comparison} if alternative else {}), **({k: c[k] for k in ("prompt", "own_words", "drawn_at") if c.get(k)} if drafts else {}), "thing": t["name"], "drawing": c["id"], "taken": cid == proposal and not use_draft_base, "notes": c["notes"], "file": files[-1],
                                            **({"marks": strange[c["id"]]} if strange.get(c["id"]) else {})})
                    if alternative:
                        draft_id = f"{cid}_draft_base"
                        file = kept(t["id"], draft_id, alternative[0]) if kept else draft_id
                        files.append(file)
                        review = group_facts.get(cid, {}).get("places", ())
                        numbered = [dict(p, number=n) for n, p in enumerate((p for p in review if p["kind"] == "missing"), 1)]
                        loss_sheet = kept(t["id"], f"{cid}_losses", _loss_sheet(base, alternative[0], numbered)) if kept and numbered else None
                        notes = [*c["notes"], *(f"{p.get('name', p['kind'])} at {p['box']}: " +
                                               p.get("reason", "which thing casts its shade?" if p.get("joined_loss") and p.get("kept") else "check what this drawing took")
                                               for p in review)]
                        record["tries"].append({**row, **group, "thing": t["name"], "drawing": draft_id,
                                                "base": "draft", "comparison": comparison, "notes": notes,
                                                "file": file, "taken": cid == proposal and use_draft_base,
                                                **({"marks": strange[draft_id]} if strange.get(draft_id) else {}),
                                                **({"losses": numbered, "loss_sheet": loss_sheet} if numbered else {})})
                    if cid == proposal:
                        picked = f"{cid}_draft_base" if use_draft_base else cid
                        taken_way = way(**row, drawing=picked, **({"group_join": True} if full_drawing else {}))
                        record["made"][own] = taken_way
                for row in res.get("failed_drafts") or ():
                    group = {"group": t["id"]} if len(t["of"]) > 1 else {}
                    record["tries"].append({"way": "redraw", "engine": row["edit_model"], "seed": row["seed"], **group, "thing": t["name"],
                                            "error": row["error"], "failed": {**row, "cover": t["id"]}})
                if not t["take"] and (ask or all_strange or stale):
                    tries = [r for r in record["tries"][first:] if "drawing" in r]          # not the ones that failed
                    for row in tries:
                        row["taken"] = False
                    record["waiting"].append({"id": t["id"], "name": t["name"], "at": box(gone | own), "sheet": sheet, **({} if all_strange else {"suggested": f"{proposal}_draft_base" if use_draft_base else proposal}), **({"stale": stale} if stale else {}), "all_made_up": all_strange, "things": [things[k]["id"] for k in t["of"]],
                                              "drawings": [{k: r[k] for k in ("drawing", "file", "notes", "marks", "losses", "loss_sheet") if k in r} for r in tries],
                                              **({"shade": [{"at": a["at"], "say": a["say"]} for a in asks]} if asks else {})})
                    # The same test as for `base`: what stands farther off is drawn on the picture of before, whatever is chosen here.
                    undecided |= gone | shade | record["asked_shade"].get(t["id"], False)
                if not taken_way:
                    chosen_c = next((c for c in res["candidates"] if c["id"] == proposal), None)
                    if chosen_c is not None:
                        taken_way = way(way="redraw", engine=chosen_c["engine"], seed=chosen_c["seed"], drawing=chosen_c["id"], **{"try": 1})
                        record["made"][own] = taken_way
                if grip:
                    for hand, giver in zip(grip.hands, grip.donors(as_drawn(proposal))):
                        add_open({"check": "hand", "at": box(hand), "tried": 0, "hint": True, "say": layer_hands.said(t["name"], giver)}, taken_way)
                    for hand, _, whole_hand in grip.drawn_hands(as_drawn(proposal)):
                        near = grown(hand, MARGIN)
                        record["hands"].append((max((things[k] for k in t["of"]), key=lambda o: int((o["mask"] & near).sum()))["id"], hand, whole_hand))
                for q in lost:
                    add_open({"check": "also_gone", "at": q["box"], "tried": 0, "hint": True,
                              "say": f"{q['say']}: the drawing without {t['name']} left it out though nobody named it, so it stayed; a row of its own lifts it"}, taken_way)
                if not t["take"]:
                    record["unseen"].append(t["id"])
                    proposed_answer = f"{proposal}_draft_base" if use_draft_base else proposal
                    add_open({"check": "unseen", "at": box(place), "tried": 0, "hint": True,
                              "say": f"not looked at: {len(once_each)} drawings show what lies behind {t['name']}, and {proposed_answer} was taken without an eye on it. "
                                     f"Look at {', '.join(files)} and name the best in `picks` for {t['id']}"}, taken_way)
                if save_drafts:
                    chosen = next(c for c in res["candidates"] if c["id"] == proposal)
                    if chosen.get("raw_path"):
                        # Only the part and its surroundings, as joined: the picture that `kept` shows.
                        x0, y0, x1, y1 = box(t["mask"] | own)
                        pad = max(x1 - x0, y1 - y0)
                        box_ = [max(0, x0-pad), max(0, y0-pad), min(shape[1], x1+pad), min(shape[0], y1+pad)]
                        a, b, c, d = box_
                        record["drafts"].append(([things[k]["id"] for k in t["of"]], box_, new[b:d, a:c].copy()))

                unlit = _wide(known_fall & (new.sum(axis=2, dtype=np.int16) <= out.sum(axis=2, dtype=np.int16)))
                if unlit.sum() >= 40:
                    add_open({"check": "shade", "at": box(unlit), "tried": 0,
                              "say": f"the drawing still shows shade in the place named for {t['name']}; compare its edge with the source"}, taken_way)
                if look and not (record["waiting"] and record["waiting"][-1]["id"] == t["id"]):
                    if ahead := getattr(look, "ahead", None):   # both pictures with one load of the finder
                        ahead(out, new, last=place_ == len(turns) - 1)
                    known = [(m, w) for w, _, m in look(out)]
                    for word, _, m in look(new):
                        m = np.asarray(m) > 0.5
                        if (m & own).sum() > 0.5 * m.sum() and not any((m & (np.asarray(o) > 0.5)).sum() > 0.5 * m.sum() for o, _ in known):
                            add_open({"check": "stranger", "at": box(m), "tried": 0, "hint": True, "say": f"the drawing may have added {word} here"}, taken_way)
                out_changed = (new != out).any(axis=2)
                out = np.ascontiguousarray(new).copy()
                if fill.still_there(next(c for c in res["candidates"] if c["id"] == proposal)):
                    add_open({"check": "left", "at": box(place), "tried": 0, "hint": True,
                              "say": f"some of {t['name']} may still stand in the drawing taken ({proposal})"}, taken_way)
                left |= t["mask"]
                mask_of[t["id"]] = t["mask"]
                delta_of[t["id"]] = out_changed | t["mask"] | shade
                print_of[t["id"]] = delta_of[t["id"]]
                laid |= own
                record["with_it"] |= changes
                record["went"] |= shade
                record["strands"] |= hair
                res = drawn_as = draft_bases = witnesses = drawings = once_each = candidates = selected = new = own = changes = beside = rejoined = grip = group_facts = None
                continue
        except Exception as exc:  # noqa: BLE001 - a fault in one place never stops the split
            why = f"{type(exc).__name__}: {str(exc)[:200]}"
        finally:
            res = None
            shutil.rmtree(stage, ignore_errors=True)
        own = grown(t["mask"], MARGIN) & ~kept_whole if own is None else own
        known = known_fall | known_glass
        continued = (own | known) & ~protected
        new_out = carry_on(out, continued, number_)     # a shadow the caller knows of leaves here too
        out_changed = (new_out != out).any(axis=2)
        out = new_out
        record["went"] |= known
        record["mirrored"] = np.maximum(record["mirrored"], known_glass)
        cont_way = way(way="continue", engine="cpu", seed=number_, **{"try": 0})
        if ask and runner:                              # nothing came of it, so there is nothing to choose: other words or another seed
            record["waiting"].append({"id": t["id"], "name": t["name"], "at": box(place), "all_made_up": False, "things": [things[k]["id"] for k in t["of"]],
                                      "drawings": [], "why": str(why)[:200], **({"stopped": True} if stood.pop("stopped", False) else {})})
            undecided |= t["mask"] | known
        record["made"][continued] = cont_way
        record["with_it"] |= continued
        left |= t["mask"]
        mask_of[t["id"]] = t["mask"]
        delta_of[t["id"]] = out_changed | t["mask"] | known
        print_of[t["id"]] = delta_of[t["id"]]
        laid |= continued
        group = {"group": t["id"]} if len(t["of"]) > 1 else {}
        record["tries"].append({"way": "redraw", **group, "thing": t["name"], "error": str(why)[:200]})
        add_open({"check": "smear", "at": box(place), "tried": 0, "say": f"not painted: only a hint of the colours beside it ({str(why)[:120]})"}, cont_way)
    return out, record


_ORIG_SHADE_OF = shade_of
_ORIG_STRANDS = strands
_ORIG_HALO = halo
_ORIG_OWN_EDGE = own_edge
_ORIG_SEAM_GROUND = seam_ground


"""Where the paint of something that goes ends inside the outline of something that stays."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import layer_shadow
from layer_matte import OUTLINE_NEAR
from seam_cut import _lab, _linked

EIGHT = np.ones((3, 3), bool)
SAMPLES = 400               # colours on each side that a pixel is held against
PART = 100                  # px at 1000 on the longer side: a smaller change deep in what stays is no lost part
LINE = 8                    # px: so much paint of another colour in the rim is a line or a strap
NEAR_COLOUR = 9.            # Lab: nearer is the same paint
PATTERN = 2.                # levels: less is grain
CUT = .2                    # with more of its border at something held, shade is held with it
SHIFT = 4                   # px: a line that the draft drew again lies no further from its place
RIDGE = 12.                 # levels: so much lighter or darker than both its sides is a line
LONG = 24                   # px: a shorter one is grain
TINT = 1.7                  # shade takes from every colour, from none so many times more than from another


def _disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(radius)) + 1,) * 2)


def _open(mask, radius):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _disk(radius)) > 0


def _some(pixels):
    return pixels[np.linspace(0, len(pixels) - 1, min(SAMPLES, len(pixels))).astype(int)]


def _colours_of(lab, mask):
    """Some of the colours that `mask` has; None if there are none."""
    inner = cv2.erode(mask.astype(np.uint8), _disk(3)) > 0              # its last pixels may be those of another
    colours = lab[inner if np.count_nonzero(inner) >= 9 else mask]
    return _some(colours) if len(colours) else None


def _far_from(colours, paint):
    return cKDTree(colours).query(paint, k=min(3, len(colours)))[0].reshape(len(paint), -1).mean(axis=1)


def _mixed(paint, behind, colours):
    """How far each colour of `paint` is from the nearest mix of one of `colours` and the colour of `behind` at its place."""
    best = np.full(len(paint), np.inf, np.float32)
    for colour in colours[np.linspace(0, len(colours) - 1, min(24, len(colours))).astype(int)]:
        way = behind - colour
        part = np.clip(((paint - colour) * way).sum(axis=1) / np.maximum((way * way).sum(axis=1), 1e-3), 0, 1)
        best = np.minimum(best, np.linalg.norm(paint - colour - part[:, None] * way, axis=1))
    return best


def _less_light(source, draft, difference, noise, change, near):
    """bool (H, W): where `source` shows what `draft` shows, only in less light: darker by about the same share in every colour, and with
    its pattern."""
    shade, _ = layer_shadow.shadow_evidence(source, draft, change)
    beyond = change.astype(np.float32)                                  # the thing beside it does not mix in

    def smooth(image, sigma):
        weight = np.maximum(cv2.GaussianBlur(beyond, (0, 0), sigma), 1e-3)[..., None]
        return cv2.GaussianBlur(image * beyond[..., None], (0, 0), sigma) / weight

    darker = smooth(difference, 2)
    shade |= change & (darker[..., 0] < -noise) & (np.abs(darker[..., 0]) > 1.5 * np.hypot(darker[..., 1], darker[..., 2]))
    if not shade.any():
        return shade
    lit = [smooth((image[..., :3].astype(np.float32) / 255) ** 2.2, 1.5) + .004 for image in (source, draft)]
    share = lit[0] / lit[1]
    shade &= share.max(axis=2) <= TINT * share.min(axis=2)
    inside = cv2.erode(shade.astype(np.uint8), _disk(4)).astype(np.float32)     # its own edge is no pattern
    weight = cv2.GaussianBlur(inside, (0, 0), 4) + 1e-3
    grain = [(lambda a: (a - cv2.GaussianBlur(a * inside, (0, 0), 4) / weight) * inside)(np.log(image.mean(axis=2))) for image in lit]
    size = (2 * near + 1,) * 2
    both, one, two = (cv2.boxFilter(a, -1, size) for a in (grain[0] * grain[1], grain[0] ** 2, grain[1] ** 2))
    level = cv2.boxFilter(source[..., :3].mean(axis=2).astype(np.float32), -1, size) / 2.2
    share = np.maximum(cv2.boxFilter(inside, -1, size), 1e-3)
    both, one, two = both / share, one / share, two / share
    lost = (one > .06 ** 2) & (one * level ** 2 > PATTERN ** 2) & (both < .3 * np.sqrt(one * two)) & (two < .25 * one)          # a pattern, and none in the draft
    return shade & ~lost


def _doubled(source, draft, stays, free, limit):
    """bool (H, W) inside `free`: round a thin line of the source that is kept between two strips of the draft, where the draft shows the same
    line a little beside it. Both would stand there. The threads of cloth and the grain of wood are too short for a line, or hang together."""
    out = np.zeros(free.shape, bool)
    kernel = _disk(SHIFT)
    kept = stays & ~free & (cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0)
    for way in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        one, two = (cv2.morphologyEx(image[..., 0].astype(np.float32), way, kernel) >= RIDGE for image in (source, draft))
        one, two = one & kept, two & free & ~one
        if not two.any() or not one.any():
            continue
        far, (ys, xs) = ndimage.distance_transform_edt(~two, return_indices=True)
        one &= far <= SHIFT
        for win, piece in _pieces(_dilated(one, 1)):                    # a pixel may be missing in it
            its = piece & one[win]
            count, long = np.count_nonzero(its), max(np.ptp(axis) for axis in np.nonzero(piece)) - 1
            if long >= LONG and long / 2 <= count <= SHIFT * long:
                apart = np.linalg.norm(source[win][its] - draft[ys[win][its], xs[win][its]], axis=1)
                if np.median(apart) <= 2 * limit:
                    out[win] |= its
    return _dilated(out, SHIFT + 1) & free


def _pieces(mask, least=1, reach=0):
    """(window, piece) of each connected piece of `mask` with `least` pixels and more; the window goes `reach` beyond it."""
    ids, count = ndimage.label(mask, EIGHT)
    sizes = np.bincount(ids.ravel(), minlength=count + 1)
    for number, at in enumerate(ndimage.find_objects(ids), 1):
        if sizes[number] >= least:
            window = tuple(slice(max(0, side.start - reach), side.stop + reach) for side in at)
            yield window, ids[window] == number


def loose(source, draft, stays, goes, *, firm=None, asked=None, items=(), dim=None):
    """(loose, held, lines), bool (H, W) inside `stays`: where the draft decides, what the draft changed and the source keeps, and lines that
    both show a few pixels apart: where the source's is kept, the draft's beside it is not taken.

    An outline is never right to the pixel. From the border with `goes` inwards the draft decides over the rim of the thing and over the
    shade it threw, and only if source and draft meet again behind that: there the source goes on, so the seam lies there.
    - Where they do not meet again, the draft lost or redrew what stays. That is `held`, down to the border. So is all of an item of
      `items` (masks) that the draft lost for the most part.
    - A rim has the colour of the thing, or a mix of it with what the draft shows. Another colour (a strap, a cable, a dark line) is `held`.
    `dim`: shade that goes, measured before; what goes on beside it in the same paint is the same shade.
    `asked`: the caller said that the draft counts. `firm`: the caller said it stays, to the last pixel."""
    none = np.zeros(stays.shape, bool)
    firm, asked = none if firm is None else firm, none if asked is None else asked
    beside = goes | asked
    inner = stays & ~firm
    if not inner.any() or not beside.any():
        return none, none, none
    near = max(3, round(OUTLINE_NEAR * float(np.hypot(*stays.shape))) * 2)
    lab = _lab(source)
    shown = _lab(draft)
    difference = lab - shown
    apart = np.linalg.norm(difference, axis=2)
    away = ndimage.distance_transform_edt(~beside)
    calm = apart[~goes & (away > 4 * near)]
    calm = calm[calm < 16]                                              # more is another picture, no grain
    noise = max(3., float(np.quantile(calm, .9))) if len(calm) else 3.
    wide = np.linalg.norm(cv2.GaussianBlur(difference, (5, 5), 0), axis=2)      # a line moved by a pixel cancels out
    differs = (wide > noise) & (cv2.boxFilter((apart > noise).astype(np.float32), -1, (5, 5)) > .5)
    rim = inner & (away <= near)
    # Beyond the rim only broad change is followed: a line drawn again a little beside its place leads nowhere.
    broad = _open(differs, max(2, near // 4))
    change = _linked(inner & (differs & rim | broad), _dilated(beside, 2))
    if not change.any():
        return none, none, none
    calm_stay = stays & ~change & ~goes
    limit = max(NEAR_COLOUR, 2 * noise)
    light = _less_light(source, draft, difference, noise, change, near)
    for win, piece in list(_pieces(light, 1, 4 * near)):                # shade falls on what stays, so the draft shows its paint there
        own = _colours_of(lab[win], calm_stay[win])
        if own is None or np.mean(_far_from(own, shown[win][piece]) <= 1.5 * limit) < .5:
            light[win][piece] = False
    known = light if dim is None else light | dim
    if known.any():                                                     # its end at the border is the same shade
        weight = cv2.GaussianBlur(known.astype(np.float32), (0, 0), 4)
        there = cv2.GaussianBlur(lab * known[..., None], (0, 0), 4) / np.maximum(weight, 1e-3)[..., None]
        light |= change & (weight > .01) & (difference[..., 0] < -noise) & (np.linalg.norm(lab - there, axis=2) <= limit)
    least = PART * (max(stays.shape) / 1000) ** 2
    held = none.copy()
    for item in items or [stays]:                                       # the draft lost the whole of it
        item = item & stays & ~goes
        if item.any() and np.count_nonzero(item & broad & ~light) >= .5 * np.count_nonzero(item):
            held |= change & item
    for win, piece in _pieces(change & ~rim & ~light & ~asked, least, 4 * near):
        its, own = (_colours_of(lab[win], mask[win]) for mask in (beside, calm_stay))
        if its is not None and own is not None:                         # the outline reaches far into the thing: its paint, and none of the other's
            paint = lab[win][piece]
            if np.mean(2 * _far_from(its, paint) < _far_from(own, paint)) >= .8:
                continue
        held[win] |= change[win] & _dilated(piece, 2 * near) & ~asked[win]
    met = _dilated(calm_stay | light, 1.5 * near)                 # a strip that is changed to its far side is lost
    for win, piece in _pieces(change & ~held & ~light & ~met & ~asked, 9, near):
        held[win] |= change[win] & _dilated(piece, near) & ~asked[win]
    free = change & ~held
    free = _dilated(free, 2) & inner & ~held                            # the antialiased pixels at its end
    crumbs = inner & ~held & (apart > 1.5 * noise) & _dilated(free, near / 2)       # single pixels of the edge, too few to be a change
    free |= _dilated(_linked(crumbs, _dilated(free, 1)), 1) & inner & ~held
    # Only the colour of the thing, or its mix with what is behind it, is a rim.
    near_held = _dilated(held, 1)
    for win, piece in list(_pieces(free & ~light & ~asked & (apart > 1.5 * noise), 1, 4 * near)):
        colours = _colours_of(lab[win], beside[win])
        if colours is None:
            continue
        paint = lab[win][piece]
        its = _far_from(colours, paint) <= limit
        thing = beside[win].copy()
        thing[piece] |= its
        mix = _dilated(thing, 2)[piece] & (_mixed(paint, shown[win][piece], colours) <= limit)
        other = np.zeros(piece.shape, bool)
        other[piece] = ~its & ~mix
        for at, one in _pieces(other):
            if np.count_nonzero(one) >= LINE or (one & near_held[win][at]).any():
                held[win][at] |= one
    # Shade ends where both agree. Where it ends at what is held, it is part of a neighbour drawn anew, and would be cut in the middle.
    for win, piece in list(_pieces(free & light & ~held & ~asked, least, near)):
        rim_of = _dilated(piece, 2) & ~piece & ~beside[win]
        if np.count_nonzero(rim_of & held[win]) > CUT * np.count_nonzero(rim_of & stays[win]):
            held[win] |= _dilated(piece, near) & change[win]
    # What is reached only over something held is no rim, nor shade of the thing: the shade of a lost neighbour goes with that one.
    free = _linked(free & ~held, _dilated(beside, 2))
    lines = _doubled(lab, shown, stays, free & ~asked, limit)
    return _linked(free & ~lines, _dilated(beside, 2)), held, lines


def strip(free, stays, kept):
    """bool (H, W): the part of `stays` beside `free` in which a seam may lie; none beside `kept`."""
    return _dilated(free, max(3, OUTLINE_NEAR * float(np.hypot(*stays.shape)))) & stays & ~_dilated(kept & ~free, 1)


def _dilated(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), _disk(radius)) > 0

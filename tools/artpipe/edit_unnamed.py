"""An edit that names no thing: what of the draft was asked for, what is drift of the redraw, and what the caller has to be told.

Nobody marked the change, so the join finds it. One rule holds for everything here: the source goes back without a word only where source and
draft agree. Whatever else stays out becomes a numbered row, and `goes_too: ["#N"]` on a rejoin brings it in.
"""
import cv2
import numpy as np
from scipy import ndimage

import seam_cut

CLEAR = 30               # levels: a change whose strongest place stays below was a faint wish, and then nothing in the draft is too faint
SHIFT = 6, .5, 4         # levels by which the whole draft moved, and that against the change: from there on the shift is the wish, like light fog,
                         # unless something stands out so many times as much, like stains that went
AGREE = 3.5, 10          # levels over an area, and in small marks: up to here a draft and its source agree when the wish is faint
TELL = 8, 20             # the same beside a clear change, at most: the more the rest of the draft drifts, the more a place has to differ
ROW = .25                # from which on a place gets a row of its own: levels x root of its share, over the drift of the draft
FAINT_SIZE, FAINT_PEAK = .15, .4      # of the main change: a separate change below both stays out at first
TINT = 12, .15           # levels, and part of the strongest change: a separate one below both is the drift of the draft, however wide it is
FAINT_ALL = 2            # so many times as much faint as clear paint: then nearly all is faint, and that is the wish
WHOLE = .85, .6          # share of the picture from which on there is no source left to keep: a faint wish, a clear one such as deep snow
BORDER_STEP = 14, 28     # levels beside the border that count as another brightness, and from which on something else is there
BORDER_REACH = .12       # of the longer side: how far such a step fades out
MARK = 12, .35           # levels at which a loose mark counts, and how calm one of the two pictures has to be there, compared with the mark
MARKS = 8                # so many loose marks are the wish, like snow; fewer get rows
MARK_TOO = .7, 24        # then a mark on restless ground counts as well when it is half as strong as the others, and all of a mark from these levels on
SAME_CELL = 24           # levels: a cell of pixel art that differs less, brightness matched, was not changed
SAME_TONE = 8            # the same for a cell in a colour of the source that changed at most other places
EIGHT = np.ones((3, 3), int)


def _blur(value, sigma):
    return cv2.GaussianBlur(value, (0, 0), sigma)


def _size(difference):
    return np.abs(difference).max(axis=2)


def _width(shape):
    return max(6., min(shape[:2]) / 18)


def visible_difference(difference, limits):
    """Where two pictures differ over an area, or in small marks. Single pixels are grain."""
    area, mark = limits
    return (_size(_blur(difference, _width(difference.shape) / 7)) >= area) | (_size(_blur(difference, 1.5)) >= mark)


def settle(src, raw, matched, out, mask, *, visible, stays, take, pixel):
    """Finish what the join found. `out` and `mask` change in place.

    `raw` is the draft, `matched` the draft in the brightness of the source, `stays` what the caller keeps, `take` what the caller brings in.
    Returns the rows of what stays out, their masks, and facts for the report."""
    free = visible & ~stays
    source = src.astype(np.float32)
    inside = (mask > 0) | (out != src).any(axis=2)
    shift = np.median((raw.astype(np.float32) - matched)[free], axis=0) if free.any() else np.zeros(3)
    wished = float(_size(_blur(matched.astype(np.float32) - source, 3))[stays & visible].max(initial=0))
    if wished < CLEAR and not _is_clear(source, out, inside) or _is_the_shift(src, raw, matched, mask, free):
        if share := _take_faint_wish(src, raw, out, mask, free, take, pixel):
            return [], [], {"whole_draft_taken": True} if share == 1 else {"draft_taken_share": share}
    if pixel:
        _peel_rim(out, mask, src, matched)
    difference = matched.astype(np.float32) - source
    if not pixel:
        _take_missed(src, matched, difference, out, mask, free)
        if (mask >= 128).sum() >= WHOLE[1] * free.sum():
            out[:] = src
            mask[:] = 0
            _bring_in(src, raw, out, mask, free, False)
            return [], [], {"whole_draft_taken": True}
    left = _give_back_faint(out, mask, src, pixel)
    if take.any():
        _bring_in(src, matched, out, mask, take & free, pixel)
    if not pixel:
        _take_marks(src, difference, out, mask, free)
        _level_border(out, mask, difference, src, free)
    elif (mask == 0).any():
        difference = difference - np.median(difference[mask == 0], axis=0)      # pixel art keeps the brightness of the draft
    rows, masks, rest = _left_out(difference, left & (mask == 0), mask, free)
    facts = {"drift_left_out": rest} if rest else {}
    if np.abs(shift).max() >= SHIFT[0]:
        facts["shift_taken_out"] = [int(level) for level in np.rint(shift)]
    return rows, masks, facts


def _is_the_shift(src, raw, matched, mask, free):
    """Light fog and a wall a shade warmer move the picture as a whole, and matching the brightness takes just that out again."""
    least, part, clear = SHIFT
    shift = np.median(_size(_blur(raw.astype(np.float32) - matched, 3))[free]) if free.any() else 0
    taken = (mask >= 128) & free
    change = _size(_blur(matched.astype(np.float32) - src, 3))[taken] if taken.any() else np.zeros(1)
    return bool(shift >= least and shift >= part * np.quantile(change, .75) and change.max() < clear * shift)


def _is_clear(source, out, inside):
    return bool(inside.any()) and float(_size(_blur(out.astype(np.float32) - source, 3))[inside].max()) >= CLEAR


def _take_faint_wish(src, raw, out, mask, free, take, pixel):
    """A sky a little darker, some fog, freckles away: take the draft as it is wherever it differs. Returns the share, 0 for no change at all."""
    width = _width(src.shape)
    difference = raw.astype(np.float32) - src
    region = (visible_difference(difference, AGREE) | take) & free
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(width / 5)) + 1,) * 2)
    region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_REPLICATE) > 0
    region = ndimage.binary_fill_holes(region) & free
    if not pixel:
        region = (cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & free        # the soft border lies beside the change
    if region.sum() < 16:
        return 0
    if region.sum() >= WHOLE[int(_size(_blur(difference, 3)).max() >= CLEAR)] * free.sum():
        region = free.copy()
    out[:] = src
    mask[:] = 0
    _bring_in(src, raw, out, mask, region, pixel, level=True)
    return round(float((mask > 0).mean()), 4)


def _bring_in(src, paint, out, mask, region, pixel, level=False):
    """Lay the paint over the region: with a soft border, or in whole cells on pixel art."""
    if not region.any():
        return
    if pixel:
        import layer_fill_flat_pixel as flat

        paint = flat.snap_painted_pixel_art(src, paint, region, pixel_art=True, new_colours=True, near_colours=True)[0]
        out[region] = paint[region]
        mask[region] = 255
        return
    depth = cv2.distanceTransform(np.pad(region | (mask >= 128), 1, mode="edge").astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    share = np.clip(depth / 4, 0, 1)
    share = np.maximum(share * share * (3 - 2 * share), mask / 255.)
    fresh = region & (share * 255 > mask)
    mixed = np.rint(src + (paint.astype(np.float32) - src) * share[..., None])
    out[fresh] = np.clip(mixed, 0, 255).astype(np.uint8)[fresh]
    mask[fresh] = np.clip(np.rint(share * 255), 1, 255).astype(np.uint8)[fresh]
    if level:
        _level_border(out, mask, paint.astype(np.float32) - src, src, region)


def _take_missed(src, matched, difference, out, mask, free):
    """Take what the join passed over although it touches the change and moved half as much, and close to it whatever moved a quarter as much.

    A draft that drifts everywhere raises the limit of the join, and then the sky between two trees stays the old one, or freckles by the eye."""
    if not (mask >= 128).any():
        return
    size = _size(_blur(difference, 1.5))
    main = np.quantile(size[mask >= 128], .75)
    for touching in (True, False):
        taken = mask >= 128
        if touching:
            region = (size >= np.clip(.5 * main, 2 * AGREE[1], 2 * CLEAR)) & ~taken & free
            region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        else:
            region = (size >= np.clip(.25 * main, AGREE[1], CLEAR)) & ~taken & free
            near = cv2.distanceTransform((~taken).astype(np.uint8), cv2.DIST_L2, 5) <= _width(mask.shape)
            # A field that changed far beyond the horizon is something else than the sky above it.
            parts, count = ndimage.label(cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8)))
            if count:
                region &= np.concatenate([[False], ndimage.mean(near, parts, np.arange(1, count + 1)) >= .9])[parts]
        region = (cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & free
        if touching:
            parts, _ = ndimage.label(region | taken, structure=EIGHT)
            region &= np.isin(parts, np.unique(parts[taken]))
        _bring_in(src, matched, out, mask, region, False)


def _give_back_faint(out, mask, src, pixel):
    """Leave out separate changes that are small and faint beside the main one, unless there are so many that they are the wish.

    A small thing that was asked for, such as a mouse on the floor, is not faint. On pixel art a wide faint patch goes too: its border is a hard
    line. Returns what went."""
    difference = _size(out.astype(np.float32) - src)
    labels, count = ndimage.label((mask > 0) | (difference > 0), structure=EIGHT)
    none = np.zeros(mask.shape, bool)
    if count < 2:
        return none
    numbers = np.arange(1, count + 1)
    sizes = ndimage.sum_labels(np.ones_like(labels), labels, numbers)
    peaks = ndimage.maximum(_blur(difference, 3), labels, numbers)
    tint = (peaks < TINT[0]) & (peaks < TINT[1] * peaks.max())
    main = int(np.argmax(sizes * peaks * ~tint))
    faint = ((sizes < FAINT_SIZE * sizes[main]) | pixel) & (peaks < FAINT_PEAK * peaks[main])
    if sizes[faint & ~tint].sum() >= FAINT_ALL * sizes[~faint & ~tint].sum():
        faint[:] = False
    faint |= tint
    back = np.concatenate([[False], faint])[labels]
    out[back] = src[back]
    mask[back] = 0
    return back & (difference > 0)


def _take_marks(src, difference, out, mask, free):
    """Take many loose marks that only one of the two pictures has, like flakes over a road. Drift shows at lines and grain that both have.

    Only the mark itself comes, not the brightness around it."""
    least, calm = MARK
    outside = (mask == 0) & free
    size = _size(_blur(difference - _blur(difference, 12), 1))
    parts, count = ndimage.label((size >= least) & outside, structure=EIGHT)
    if not count:
        return

    def contrast(picture):
        mean = _blur(picture, 5)
        return np.sqrt(np.maximum(_blur(picture * picture, 5) - mean * mean, 0)).max(axis=2)

    source = src.astype(np.float32)
    calmer = np.minimum(contrast(source), contrast(source + difference))
    numbers = np.arange(1, count + 1)
    peaks = ndimage.maximum(size, parts, numbers)
    restless = ndimage.mean(calmer, parts, numbers) / peaks
    marks = (restless <= calm) & (ndimage.sum_labels(np.ones_like(parts), parts, numbers) >= 4)
    # The strongest stars came with the join; the small ones beside them are the same wish, however few they are.
    whole, pieces = ndimage.label(mask > 0, structure=EIGHT)
    kin = int((np.bincount(whole.ravel())[1:] <= _width(src.shape) ** 2).sum())
    if kin and kin == pieces:
        marks &= peaks >= MARK_TOO[1]
    elif marks.sum() + kin < MARKS:
        return
    if not marks.any():
        return
    strong = peaks >= .5 * np.median(peaks[marks])
    more = strong & (restless <= MARK_TOO[0]) & ~marks
    if more.sum() <= 2 * (strong & marks).sum():        # more than that is the grain of the ground, such as wheat
        marks |= more
    peak = cv2.dilate(np.concatenate([[0], peaks * marks])[parts].astype(np.float32), np.ones((9, 9), np.uint8)) * outside
    region = peak > 0
    share = np.clip((size / np.clip(peak, 1, MARK_TOO[1] / .6) - .2) / .4, 0, 1) * region
    out[region] = np.rint(source + difference * share[..., None]).clip(0, 255).astype(np.uint8)[region]
    mask[region] = np.rint(share * 255).astype(np.uint8)[region]


def _peel_rim(out, mask, src, matched):
    """On pixel art nothing may fade. Give whole cells of the rim back where the draft shows the same as the source.

    The join adds a rim of half its width and up to a cell around a change. Whatever reaches deeper goes back only when the draft
    differs as much right beside it, and no change may vanish this way."""
    import layer_fill_flat_pixel as flat

    inside = (mask > 0) | (out != src).any(axis=2)
    if not inside.any() or inside.all():
        return
    difference = matched.astype(np.float32) - src
    size = _size(difference)
    same = inside & (size <= SAME_CELL)
    # A brown roof that became a little redder: some of its tiles moved less than the others, and all have the old brown in common.
    _, tone = np.unique((src >> 3).reshape(-1, 3), axis=0, return_inverse=True)
    tone = tone.reshape(mask.shape)
    moved, there = (np.bincount(tone[area], minlength=tone.max() + 1) for area in (inside & ~same, inside))
    same &= ~((moved > .5 * there)[tone] & (size > SAME_TONE))
    style = flat.detect_fill_style(src, pixel_art=True)
    same = flat.snap_alpha_grid(same, style) & inside
    deepest = _width(src.shape) / 2 + max(1, int(style.get("grid_size") or 1)) + 1
    depth = cv2.distanceTransform(np.pad(inside, 1, mode="edge").astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    parts, count = ndimage.label(same)
    if not count:
        return
    numbers = np.arange(1, count + 1)
    rim = (ndimage.maximum(depth, parts, numbers) <= deepest) & (ndimage.minimum(depth, parts, numbers) < 2)
    for number in numbers[~rim]:
        part = parts == number
        beside = cv2.dilate(part.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) & ~inside
        if beside.sum() >= 64:
            rim[number - 1] = np.abs(np.median(difference[part], axis=0) - np.median(difference[beside], axis=0)).max() <= SAME_CELL / 3
    back = np.concatenate([[False], rim])[parts]
    whole, _ = ndimage.label(inside, structure=EIGHT)
    before, after = (np.bincount(whole[area], minlength=whole.max() + 1) for area in (inside, inside & ~back))
    back &= (after > 0)[whole] & (after >= .1 * before)[whole]
    out[back] = src[back]
    mask[back] = 0


def _level_border(out, mask, difference, src, free):
    """Take out the brightness that the draft has beside the border too, and let that fade inwards.

    There the cut made the step, and on a wall or a worktop it shows as a line. Where the draft agrees with the source just outside, the step is
    the edge of the change itself and stays as it is. Only pixels inside the change move."""
    inside = (((mask > 0) | (out != src).any(axis=2)) & free).astype(np.uint8)
    if not inside.any() or inside.all():
        return
    depth, nearest = cv2.distanceTransformWithLabels(inside, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    away = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)
    ring = ((away > 1) & (away <= 9) & free).astype(np.float32)
    low, high = BORDER_STEP
    weight = ring * np.clip((high - _size(_blur(difference, 2))) / (high - low), 0, 1).astype(np.float32)
    beside = _blur(difference * weight[..., None], 6) / np.maximum(_blur(ring, 6), 1e-3)[..., None]
    rim = np.zeros((int(nearest.max()) + 1, 3), np.float32)
    outer = inside == 0
    rim[nearest[outer]] = beside[outer]
    carried = rim[nearest] * inside[..., None]
    reach = BORDER_REACH * max(inside.shape)
    fine, wide = (_blur(carried, sigma) / np.maximum(_blur(inside.astype(np.float32), sigma), 1e-3)[..., None] for sigma in (4, reach / 4))
    turn = np.clip(depth / (reach / 2), 0, 1)[..., None]
    fade = np.clip(depth / reach, 0, 1)
    fade = (1 - fade) ** 2 * (1 + 2 * fade) * (mask / 255.)
    moved = np.rint(out - ((1 - turn) * fine + turn * wide) * fade[..., None])
    np.copyto(out, np.clip(moved, 0, 255).astype(np.uint8), where=inside[..., None] > 0)


def _left_out(difference, left, mask, free):
    """Rows for what the draft changed and the result does not show, the largest first, and one line for the small rest."""
    h, w = mask.shape
    width = _width(mask.shape)
    outside = (mask == 0) & free
    size = _size(_blur(difference, 1.5))
    drift = float(np.quantile(size[outside & ~left], .9)) if (outside & ~left).any() else 0
    limits = [min(most, least + drift) for least, most in zip(AGREE, TELL)]
    lost = (visible_difference(difference, limits) | left) & outside
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(width / 6)) + 1,) * 2)
    near, _ = ndimage.label(cv2.morphologyEx(lost.astype(np.uint8), cv2.MORPH_CLOSE, kernel) | lost, structure=EIGHT)
    kept, groups = np.unique(near * lost, return_inverse=True)      # numbers without gaps, 0 where nothing is lost
    groups, count = groups.reshape(lost.shape), len(kept) - 1
    if not count:
        return [], [], None
    numbers = np.arange(1, count + 1)
    sizes = ndimage.sum_labels(lost, groups, numbers)
    levels = np.array([np.quantile(size[at][groups[at] == n], .9) for n, at in enumerate(ndimage.find_objects(groups), 1)])
    told = (sizes >= 16) & (levels * np.sqrt(sizes / (h * w)) >= ROW * (2 + drift))
    rows, masks = [], []
    for number in sorted(numbers[told], key=lambda n: -sizes[n - 1]):
        area = groups == number
        ys, xs = np.nonzero(area)
        rows.append({"box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], "pixels": int(sizes[number - 1]),
                     "share": round(float(sizes[number - 1]) / (h * w), 4), "levels": round(float(levels[number - 1]), 1)})
        masks.append(cv2.dilate((near == kept[number]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    rest = {"places": int((~told).sum()), "share": round(float(sizes[~told].sum()) / (h * w), 4),
            "levels": round(float(levels[~told].max()), 1)} if (~told).any() else None
    return rows, masks, rest

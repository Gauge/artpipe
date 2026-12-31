"""What leaves the ground together with a removed thing: its shade and its reflection, measured in the drafts without it."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

import layer_shadow

SMALL = 960                 # longest side of the copy that is measured
LEAST = 6.0                 # CIELAB: a smaller step beside the thing is the grain of a draft
FAINT = 14.0                # below this a wide change is a surface painted a little differently
TINT = .2                   # so much less light at its rim than in its middle is a drawn outline
OUTLINED = .3               # ... on this share of the rim
SHARED = .25                # shade that touches other things along so much of what it touches its own thing may be theirs
INK = 16                    # of 255: drawn as solid black
PLAIN = .5                  # shade is the ground with less light on this share of it
CUT = .25                   # of the side of a square as large as it: along so much of its border the source goes on as it is, a piece of a larger shade
OTHER = 35.                 # CIELAB: beside the shade stands something in another colour than its ground
NAMED = 40                  # pixels: a smaller part gets no number
DEPARTS = .25              # of the light, as a logarithm: what lies so far from the shade round it is not shade
EIGHT = np.ones((3, 3), bool)


def _lab(rgb, blur):
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    return cv2.GaussianBlur(lab, (0, 0), blur) if blur else lab


def numbered(gone, unsure):
    """[{"id", "box", "pixels", "goes", "mask"}], the parts a sheet shows as S1, S2 ...: first what goes, then what stays, each by size."""
    rows = []
    for goes, region in ((True, gone & ~unsure), (False, unsure)):
        # Pieces with a leg or a joint of the ground between them are one shade: one number, one answer.
        r = max(1, round(.0075 * max(region.shape)))
        pieces, n = ndimage.label(cv2.dilate(region.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)), structure=EIGHT)
        pieces[~region] = 0
        sizes, places = np.bincount(pieces.ravel(), minlength=n + 1), ndimage.find_objects(pieces)
        for k in sorted(range(1, n + 1), key=lambda k: -sizes[k]):
            if sizes[k] >= NAMED:
                y, x = places[k - 1]
                rows.append({"id": f"S{len(rows) + 1}", "box": [x.start, y.start, x.stop, y.stop], "pixels": int(sizes[k]), "goes": goes, "mask": pieces == k})
    return rows


def _rgb(picture):
    """uint8 (H, W, 3) of a grey, RGB or RGBA picture."""
    a = np.asarray(picture)
    return np.repeat(a.reshape(*a.shape[:2], -1)[..., :1], 3, axis=2) if a.ndim == 2 or a.shape[2] < 3 else a[..., :3]


def _touching(region, seed):
    pieces, _ = ndimage.label(region, structure=EIGHT)
    return np.isin(pieces, np.setdiff1d(pieces[seed], 0))


def _fit(src, draft, thing, seen, pixel_art):
    """`draft` laid on the source, its tone matched far from the thing."""
    import draft_join

    staying = seen & ~thing
    mapping, _, _ = draft_join._register_join(src, draft, thing, staying, np.zeros_like(thing), pixel_art)
    draft = draft_join._remap_draft(draft, mapping, pixel_art)
    return draft[..., :3]


def _fit_step_task(task):
    before, draft_small, mine, seen_small, pixel_art, blur, old, far, others = task
    new = _lab(_fit(before, draft_small, mine, seen_small, pixel_art), blur)
    step = new - old
    calm = far & seen_small & ~others & (np.abs(step).max(axis=2) < 12)
    if np.count_nonzero(calm) > 200:                # an edit shifts the whole picture a little
        step -= np.median(step[calm], axis=0)
    step[~seen_small] = np.nan
    return step, seen_small


def _darker_than_around(part, ground, light, dimmed):
    """Whether the source, not the draft, has the step at the border of `part`: shade that lay there, not paint that one draft added.

    `light`: [light of the draft, light of the source]."""
    ring = cv2.dilate(part.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & ground
    if not ring.any() or dimmed[part].mean() < .5:
        return False
    drawn, stood = (np.log(np.median(p[ring]) / np.median(p[part])) for p in light)
    return stood > abs(drawn)


def _border(part, at_mine):
    """bool: a thin line a little outside `part`, not along its own thing. Empty where the thing encloses it."""
    beyond = ndimage.distance_transform_edt(~part)
    return (beyond > 4) & (beyond <= 6) & ~at_mine


def _runs_on(part, border, bare, stood, other, most):
    """Whether `part` may be another's: the source goes on beyond its border as dark as within, so the drafts cut it out of a larger shade,
    or something in another colour than the ground (`other`) stands at more than `most` of its border.

    `bare`, `stood`: CIELAB of the ground without shade and of the source."""
    if not border.any():
        return False
    inside = ndimage.binary_erosion(part, EIGHT, iterations=4)            # past the soft edge
    if not inside.any():
        return False
    y, x = (at[border] for at in ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True))
    fell = np.linalg.norm(bare - stood, axis=2)
    here = fell[y, x]
    same = np.linalg.norm(stood[border] - stood[y, x], axis=1) < .2 * here
    thing = np.linalg.norm(stood[border] - bare[y, x], axis=1) > np.maximum(other, 1.5 * here)
    cut = np.count_nonzero(same & (here > max(4., .7 * np.median(fell[inside])))) / 2         # the line is two pixels wide
    return cut > CUT * np.sqrt(part.sum()) or np.count_nonzero(thing) > most


def _whole(mask, cell, offset, *, touched=False):
    """`mask` (bool) on whole cells, `cell` and `offset` (x, y): each as most of it is, or with `touched` every one that has a pixel of it."""
    rows, cols = (np.floor((np.arange(n) - o) / c).astype(int) for n, o, c in zip(mask.shape, offset[::-1], cell[::-1]))
    rows, cols = rows - rows[0], cols - cols[0]
    sums = lambda m: np.add.reduceat(np.add.reduceat(m, np.flatnonzero(np.diff(rows, prepend=-1)), axis=0), np.flatnonzero(np.diff(cols, prepend=-1)), axis=1)  # noqa: E731
    count = sums(mask.astype(np.int64))
    return (count > 0 if touched else 2 * count >= np.outer(np.bincount(rows), np.bincount(cols)))[np.ix_(rows, cols)]


def _stands_in(piece, before, plate, thing, image, foot, hatched):
    """bool: what stands inside a shade or crosses a mirror image, in `piece` (bool) of the small copy.

    Shade takes much the same share of the light all over. What departs from the shade round it, with an edge of its own, is something else.
    In a mirror image (`image`, bool) the thing itself has such places too: one that the thing has not, at the same distance above `foot`, is another's."""
    ys, xs = np.nonzero(piece)
    pad, out = 8, np.zeros_like(piece)
    win = np.s_[max(0, ys.min() - pad):ys.max() + pad + 1, max(0, xs.min() - pad):xs.max() + pad + 1]
    here, src, lit = piece[win], before[win].astype(np.float32), plate[win].astype(np.float32)
    src_, lit_ = (cv2.GaussianBlur(p, (0, 0), .7) for p in (src, lit))
    mirror = np.count_nonzero(image[win] & here) * 2 > here.sum()
    share, wide = np.zeros(3, np.float32), max(3., .5 * np.sqrt(here.sum()))
    fell = np.log((src_ + INK) / (lit_ + INK))
    level, away, ought = fell, fell - np.median(fell[here], axis=0), src_
    for _ in range(7):                                      # what the shade is without the places that depart from it
        plain = here & (np.abs(away).max(axis=2) < DEPARTS)
        if not plain.any():
            return out
        if mirror:                                          # some of the ground with a colour laid over it, not a share of its light
            x, y = lit_[plain], src_[plain]
            share = np.clip(((x - x.mean(0)) * (y - y.mean(0))).sum(0) / np.maximum(((x - x.mean(0)) ** 2).sum(0), 1), 0, 1)
            level = src_ - share * lit_
        weight = plain.astype(np.float32)
        near = cv2.GaussianBlur(weight, (0, 0), wide)[..., None]
        base = np.where(near > 1e-3, cv2.GaussianBlur(level * weight[..., None], (0, 0), wide) / np.maximum(near, 1e-6), np.median(level[plain], axis=0))
        ought = base + share * lit_ if mirror else (lit_ + INK) * np.exp(base) - INK
        away = np.log((src_ + INK) / (np.maximum(ought, 0) + INK))
    seen = np.abs(src_ - ought).max(axis=2)
    # Less of the same shade, as at its end, or none, as beside it and between its strokes, is nothing that stands there.
    way, back = lit_ - ought, src_ - ought                  # back to the bare ground: how far, and how far off that line
    part_ = np.sum(back * way, axis=2) / np.maximum(np.sum(way * way, axis=2), 1)
    less = (part_ > 0) & (np.abs(back - part_[..., None] * way).max(axis=2) < INK)
    parts, n = ndimage.label(ndimage.binary_opening(here & ~hatched[win] & ~less & (np.abs(away).max(axis=2) > DEPARTS) & (seen > INK), EIGHT), structure=EIGHT)
    for i in range(1, n + 1):
        part = parts == i
        if part.sum() < NAMED:
            continue
        inner = part & ~ndimage.binary_erosion(part, EIGHT, iterations=2)
        outer = ndimage.binary_dilation(part, EIGHT, iterations=3) & ~ndimage.binary_dilation(part, EIGHT) & here
        if np.count_nonzero(inner & ndimage.binary_dilation(thing[win], EIGHT, iterations=5)) > SHARED * inner.sum():
            continue                                        # it lies along the thing: a piece of it that the outline missed
        # A shade that fades has no edge there; one that ends beside it has no more of itself round it.
        if outer.sum() < .5 * inner.sum() / 2:
            continue
        way = np.median(away[part], axis=0)
        way /= np.linalg.norm(way)
        if np.median((away @ way)[outer]) > .4 * np.median((away @ way)[inner]):
            continue
        if (part & image[win]).sum() * 2 > part.sum() and _mirrored(part, here, win, src, thing, before, foot):
            continue
        out[win] |= ndimage.binary_dilation(part, EIGHT, iterations=2) & here
    return out


def _mirrored(part, here, win, src, thing, before, foot):
    """bool: the thing has a place like `part` where a mirror image would take it from."""
    ys, xs = np.nonzero(part)
    y, x = ys + win[0].start, xs + win[1].start
    up = np.rint(2 * foot[x] - y).astype(int)
    slack = max(3, round(.15 * np.ptp(np.nonzero(thing)[0])))
    there = np.zeros_like(thing)
    ok = (up >= 0) & (up < len(thing))
    there[up[ok], x[ok]] = True
    there = cv2.dilate(there.astype(np.uint8), np.ones((2 * slack + 1, max(3, slack // 2) | 1), np.uint8)).astype(bool) & thing
    round_ = ndimage.binary_dilation(part, EIGHT, iterations=6) & ~ndimage.binary_dilation(part, EIGHT) & here
    if not there.any() or not round_.any():
        return False
    step = np.median(src[part], axis=0) - np.median(src[round_], axis=0)
    own = before[there].astype(np.float32)
    way = step / max(np.linalg.norm(step), 1e-3)
    band = thing & there.any(axis=1)[:, None]               # all of the thing at that height
    along = own @ way
    return np.count_nonzero(along - np.percentile(before[band].astype(np.float32) @ way, 20) > .5 * np.linalg.norm(step)) >= .3 * len(ys)


def goes_with(source, drafts, thing, stays=None, *, standing=(), pixel_art=False):
    """(gone, unsure), bool (H, W): paint of the ground that went with `thing` in the drafts, outside its outline.

    `drafts`: [(uint8 RGB on the canvas of `source`, bool (H, W) of what it shows)]. `stays`: bool, other things.
    `standing`: [bool], things that may be beside it or under it: on them nothing is sure. `pixel_art`: bool, or the measure of the cells. A change counts
    where two thirds of the drafts made the same one, where it hangs together with the outline, and where it is light the thing took
    (shade) or colour it gave (reflection). It ends where drafts and source are the same again. `unsure` is the part of `gone`
    that may be something else: it lies along another thing too, has an outline of its own, is not plainly the ground
    with less light, was cut out of a larger shade, or only one draft shows it and the source does not. A mirror image below the foot of the thing is its own, whatever it runs into."""
    src = _rgb(source)
    h, w = src.shape[:2]
    offset = tuple(pixel_art.get("grid_offset") or (0, 0)) if isinstance(pixel_art, dict) else (0, 0)
    cell = np.broadcast_to(np.float64(pixel_art.get("cell") or pixel_art["grid_size"]), 2) if isinstance(pixel_art, dict) else None
    grid = pixel_art if isinstance(pixel_art, dict) and pixel_art.get("cell_cuts") else None      # cells of no whole number
    pixel_art = bool(pixel_art)
    thing = np.asarray(thing, bool)
    none = np.zeros((h, w), bool)
    if not thing.any() or not drafts:
        return none, none.copy()
    stays = none if stays is None else np.asarray(stays, bool) & ~thing
    k = min(1., SMALL / max(h, w))
    size = max(1, round(w * k)), max(1, round(h * k))
    area = cv2.INTER_NEAREST if pixel_art else cv2.INTER_AREA

    def small(mask):
        return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

    held = np.any([stays, *standing], axis=0)                 # as fine as it is given: a thin line is lost in the small copy
    mine, others, standing = small(thing), small(stays), [small(m) for m in standing]
    before = np.ascontiguousarray(cv2.resize(src, size, interpolation=area))
    blur = 0. if pixel_art else 1.5
    old_raw = _lab(before, 0)
    old = cv2.GaussianBlur(old_raw, (0, 0), blur) if blur else old_raw
    beside = ndimage.distance_transform_edt(~mine)
    scale = np.sqrt(mine.sum())
    far = beside > max(12., .5 * scale)
    import draft_join
    import layer_pool

    fit_tasks = [
        (before, np.ascontiguousarray(cv2.resize(_rgb(draft), size, interpolation=area)),
         mine, small(np.asarray(seen, bool)), pixel_art, blur, old, far, others)
        for draft, seen in drafts
    ]
    if h * w >= layer_pool.MIN_PIXELS and _fit is _ORIG_FIT and layer_pool.unpatched((draft_join, "_register_join")):
        fitted = layer_pool.map_ordered(_fit_step_task, fit_tasks)
    else:
        fitted = [_fit_step_task(task) for task in fit_tasks]
    steps = [s for s, _ in fitted]
    shown = [m for _, m in fitted]
    steps, count = np.stack(steps), np.sum(shown, axis=0)
    n_steps = len(steps)
    all_seen = int(count.min()) == n_steps
    if all_seen:
        s_sorted = np.sort(steps, axis=0)
        step = s_sorted[n_steps // 2] if (n_steps & 1) else 0.5 * (s_sorted[n_steps // 2 - 1] + s_sorted[n_steps // 2])
    else:
        s_sorted = np.sort(np.where(np.isnan(steps), np.inf, steps), axis=0)
        lo = np.maximum(0, (count - 1) // 2)
        hi = np.maximum(0, count // 2)
        a_med = np.take_along_axis(s_sorted, lo[None, ..., None], axis=0)[0]
        b_med = np.take_along_axis(s_sorted, hi[None, ..., None], axis=0)[0]
        step = np.where(count[..., None] > 0, np.where((lo == hi)[..., None], a_med, 0.5 * (a_med + b_med)), 0.0).astype(steps.dtype, copy=False)
    size_ = np.linalg.norm(step, axis=2)
    steps_finite = steps if all_seen else np.where(np.isnan(steps), 0.0, steps)
    along = np.sum(steps_finite * step, axis=3) / np.maximum(size_, 1e-3)
    agree = np.sum(along > .4 * size_, axis=0) * 3 >= 2 * np.maximum(count, 1)
    ground = ~mine & ~others & (count > 0)
    rest = far & ground
    grain = float(np.percentile(size_[rest], 60)) if rest.any() else 0.
    floor = float(np.clip(2 * grain, LEAST, 2 * LEAST))
    # Light it took: the draft is lighter there. Colour it gave: the source leans from the draft to the colours of the thing.
    lighter = step[..., 0] > .5 * size_
    tint = np.median(old[mine], axis=0) - (old + step)
    given = -np.sum(tint * step, axis=2) / np.maximum(np.linalg.norm(tint, axis=2) * size_, 1e-3) > .6
    changed = ground & agree & (size_ > floor)
    # Shade keeps what it lies on; where the source shows lines and colours that the drafts have not, another thing went.
    plate = np.clip(np.rint(255 * cv2.cvtColor((old_raw + step).astype(np.float32), cv2.COLOR_LAB2RGB)), 0, 255).astype(np.uint8)
    area_ = changed & lighter
    dimmed, _ = layer_shadow.shadow_evidence(before, plate, ndimage.binary_dilation(area_, EIGHT, iterations=2) & ground)
    hatched = np.zeros_like(area_)
    if not pixel_art and area_.any():
        # Hatching is shade too: dark strokes all through it, and between them the ground, dimmed. A rope is light between its lines,
        # a dark post has none. Compute only on the box around `area_` padded for all local filter radii.
        ay, ax = np.nonzero(area_)
        sh_h, sh_w = area_.shape
        hpad = 24
        hy0, hy1 = max(0, int(ay.min()) - hpad), min(sh_h, int(ay.max()) + 1 + hpad)
        hx0, hx1 = max(0, int(ax.min()) - hpad), min(sh_w, int(ax.max()) + 1 + hpad)
        hwin = np.s_[hy0:hy1, hx0:hx1]
        area_w = area_[hwin]
        before_w = before[hwin]
        between_w = cv2.morphologyEx(before_w, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        strokes_w = area_w & (_lab(between_w, 0)[..., 0] - old_raw[hwin][..., 0] > 8) & ndimage.binary_erosion(area_w | mine[hwin], EIGHT, iterations=3)
        hatched_w = cv2.blur(strokes_w.astype(np.float32), (21, 21)) > .15 * cv2.blur(area_w.astype(np.float32), (21, 21))
        hatched[hwin] = hatched_w
        # Without its strokes the source has no grain to compare.
        dimmed[hwin] |= layer_shadow.shadow_evidence(
            *(cv2.GaussianBlur(p, (0, 0), 1.5) for p in (between_w, plate[hwin])), area_w, whole_pixels=area_.size,
        )[0] & hatched_w
    # Shade in solid ink shows nothing of what it lies on, so there is nothing to compare: black all through it is enough.
    black = (before.max(axis=2) <= INK).astype(np.uint8)
    ink = cv2.dilate(cv2.morphologyEx(black, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), EIGHT.astype(np.uint8), iterations=3) > 0
    dimmed |= changed & lighter & ink
    # Dark parts of a thing that went can pass for shade here and there, but not nearly everywhere.
    here = (changed & ground).astype(np.float32)
    dimmed &= cv2.blur(here * dimmed, (21, 21)) > .8 * cv2.blur(here, (21, 21))
    ys, xs = np.nonzero(mine)
    foot = np.full(size[0], -1)
    np.maximum.at(foot, xs, ys)
    known = np.flatnonzero(foot >= 0)
    side = max(3, round(.05 * np.ptp(xs)))
    foot = np.interp(np.arange(size[0]), known, foot[known], left=ys.max(), right=ys.max())        # beside it, below all of it
    down = np.arange(size[1])[:, None] - foot[None]
    column = (np.arange(size[0]) >= xs.min() - side) & (np.arange(size[0]) <= xs.max() + side)
    under = (down > 0) & (down <= 1.1 * (np.ptp(ys) + 1)) & column[None]
    ours = cv2.blur((dimmed | given & under).astype(np.float32), (7, 7)) > .5

    def solid(region):
        """Closed over hatching and grain; without the thin lines that a draft merely moved."""
        if not region.any():
            return np.zeros_like(region)
        r = 3
        ry, rx = np.nonzero(region)
        rh, rw = region.shape
        spad = 12
        sy0, sy1 = max(0, int(ry.min()) - spad), min(rh, int(ry.max()) + 1 + spad)
        sx0, sx1 = max(0, int(rx.min()) - spad), min(rw, int(rx.max()) + 1 + spad)
        swin = np.s_[sy0:sy1, sx0:sx1]
        closed = ndimage.binary_closing(np.pad(region[swin], r), EIGHT, iterations=r)[r:-r, r:-r] & (ground[swin] | mine[swin])
        opened = ndimage.binary_opening(closed, EIGHT, iterations=r)
        out_s = np.zeros_like(region)
        out_s[swin] = ndimage.binary_dilation(opened, EIGHT, iterations=2) & closed & ~mine[swin]
        return out_s

    # What was not outlined of the thing may lie between it and its reflection, so any change leads on.
    edge = ndimage.binary_dilation(mine, EIGHT, iterations=3)
    core = solid(changed & ours | mine) & (_touching(solid(changed | mine) | edge, mine))
    clear = under & (beside > 4)                       # the soft edge of the outline itself has its colours too
    mirrored = core & given & clear
    mirrored_under = mirrored.sum() > max(12, .3 * np.count_nonzero(core & clear))
    if mirrored_under:
        # A mirror image has lights and edges of its own: where one is, every change under the thing that hangs together with it is in it.
        core |= _touching(solid(changed & under | core) & under | core, mirrored)
    cleared = plate.copy()                               # the ground as the drafts show it that took all of it
    if core.any() and len(steps) > 1:
        # A draft may have kept a piece of it: what goes on from there and is lit in half of them belongs to it too.
        light = steps[..., 0] if all_seen else np.where(np.isnan(steps[..., 0]), -np.inf, steps[..., 0])
        at = len(steps) - count + count // 2                  # drafts that do not show a place are sorted first and have no vote
        which = np.take_along_axis(np.argsort(light, axis=0), np.minimum(at, len(steps) - 1)[None], axis=0)[0]
        half = np.take_along_axis(light, which[None], axis=0)[0]
        more = ground & (half > 2 * floor)
        if more.any():
            my, mx = np.nonzero(more)
            mh, mw = more.shape
            mpad = 16
            my0, my1 = max(0, int(my.min()) - mpad), min(mh, int(my.max()) + 1 + mpad)
            mx0, mx1 = max(0, int(mx.min()) - mpad), min(mw, int(mx.max()) + 1 + mpad)
            mwin = np.s_[my0:my1, mx0:mx1]
            colour_w = np.take_along_axis(steps_finite[:, my0:my1, mx0:mx1], which[None, my0:my1, mx0:mx1, None], axis=0)[0]
            shown_w = np.clip(np.rint(255 * cv2.cvtColor((old_raw[mwin] + colour_w).astype(np.float32), cv2.COLOR_LAB2RGB)), 0, 255).astype(np.uint8)
            cleared[mwin][more[mwin]] = shown_w[more[mwin]]
            sup_w = ndimage.binary_dilation(more[mwin], EIGHT, iterations=2) & ground[mwin]
            more[mwin] &= layer_shadow.shadow_evidence(before[mwin], shown_w, sup_w, whole_pixels=more.size)[0] | ink[mwin]
            beyond = solid(more | core | mine) & ndimage.binary_closing(more, EIGHT, iterations=3) & ~ndimage.binary_dilation(mine, EIGHT, iterations=3)
            pieces, n = ndimage.label(beyond | core, structure=EIGHT)
            whole, sure = np.bincount(pieces.ravel(), minlength=n + 1), np.bincount(pieces[core], minlength=n + 1)
            core |= (sure > .3 * whole)[pieces] & (pieces > 0)
    if core.any():
        # Its soft end: as far as the drafts still differ, a little beyond the measured core.
        reach = max(6., .25 * np.sqrt(core.sum()))
        cy, cx = np.nonzero(core)
        ch_c, cw_c = core.shape
        rpad = int(np.ceil(reach)) + 2
        cy0, cy1 = max(0, int(cy.min()) - rpad), min(ch_c, int(cy.max()) + 1 + rpad)
        cx0, cx1 = max(0, int(cx.min()) - rpad), min(cw_c, int(cx.max()) + 1 + rpad)
        cwin = np.s_[cy0:cy1, cx0:cx1]
        soft = np.zeros_like(core)
        soft[cwin] = ground[cwin] & agree[cwin] & ours[cwin] & (size_[cwin] > .5 * floor) & (ndimage.distance_transform_edt(~core[cwin]) <= reach)
        core |= _touching(soft | core, core)
        if cell is not None:                                       # its rim is a row of whole cells in a colour between the two
            core |= ndimage.binary_dilation(core, EIGHT, iterations=max(1, int(np.ceil(cell.max() * k)))) & ground & agree & (size_ > .5 * floor)
        core = ndimage.binary_opening(core | mine, EIGHT, iterations=2) & ~mine & ground | core & solid(core)
        core = (ndimage.binary_fill_holes(core | mine) & ground)
        # A shade ends. What runs from one edge of the picture to the other is the draft's own tone.
        core &= ~((core.sum(axis=1) > .9 * size[0])[:, None] | (core.sum(axis=0) > .9 * size[1])[None])
        # A line that leads away from it, along a table edge or a joint, is not in it.
        r = max(2, round(.02 * np.sqrt(core.sum())))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        body = cv2.morphologyEx(np.pad(core | mine, r).astype(np.uint8), cv2.MORPH_OPEN, disk)[r:-r, r:-r]
        core &= cv2.dilate(body, disk) > 0
    light = [cv2.GaussianBlur(p.astype(np.float32).mean(axis=2) + 3, (0, 0), 1) for p in (plate, before)]
    taken = np.log(light[0] / light[1])                 # how much of the light is gone
    # Shade has the colours of the ground, dimmed. Only an image in other colours is told apart from shade that it runs into.
    image = core & under if mirrored_under and dimmed[mirrored].mean() < .5 else np.zeros_like(core)
    gone, unsure = np.zeros_like(core), np.zeros_like(core)
    at_mine = ndimage.binary_dilation(mine, EIGHT, iterations=4)
    inner = ndimage.binary_erosion(core | mine | others, EIGHT, iterations=4, border_value=1)
    lines = cv2.dilate(taken, np.ones((7, 7), np.uint8))        # a drawn line counts for the ground beside it too
    bare, stood = (_lab(p, 2.5) for p in (plate, before))
    known = np.any([others, *standing], axis=0)         # what stands there has a name, and `theirs` looks at it
    pieces, n = ndimage.label(core, structure=EIGHT)
    for i in range(1, n + 1):
        piece = pieces == i
        if piece.sum() < 12 or beside[piece].max() <= 4:        # the soft edge of the outline itself
            continue
        wide = np.count_nonzero(piece & (beside > scale)) > .5 * piece.sum()
        # A draft differs a little everywhere: only what stands out of that is shade.
        if np.median(size_[piece]) < 1.5 * grain or np.percentile(size_[piece], 75) < FAINT and wide:
            continue
        gone |= piece
        if len(steps) == 1:
            unsure |= piece & image
        parts, m = ndimage.label(piece & ~image, structure=EIGHT)
        for j in range(1, m + 1):
            part = parts == j
            if part.sum() < NAMED:
                continue
            rim, middle = part & ~inner, part & inner
            # A thing that the drafts took has an outline, darker than its own middle; shade has none.
            plain, border = dimmed[part].mean() >= PLAIN, _border(part, at_mine) & ~piece & (count > 0)
            if not plain and np.median(taken[part]) < TINT / 2:      # not even darker: that is for the join alone, but for the shade in it
                if border.any():
                    gone &= ~part | ndimage.binary_opening(np.pad(part & dimmed & (taken > TINT / 2), 2), EIGHT, iterations=2)[2:-2, 2:-2]
                continue
            local = part.astype(np.float32)
            local = cv2.blur(taken * local, (31, 31)) / np.maximum(cv2.blur(local, (31, 31)), 1e-3)
            outlined = rim.any() and (lines[rim] > local[rim] + TINT).mean() > OUTLINED and ((taken[rim] > np.median(taken[part]) + TINT).mean() > OUTLINED
                                      or middle.any() and ((lines[rim] > np.median(lines[middle]) + TINT).mean() > OUTLINED
                                                           or (lines[rim] > np.median(taken[middle]) + TINT).mean() > .75))      # narrow, and its lines are most of it
            # Along another thing it may be that one's; what lies under it, or only stands where it ends, did not throw it.
            along = np.any([others, *(m & (beside < .5 * beside[part].max()) for m in standing if np.count_nonzero(part & m) < .1 * part.sum())], axis=0)
            theirs = np.count_nonzero(part & ndimage.binary_dilation(along & ~mine, EIGHT, iterations=4) & ~at_mine) > SHARED * np.count_nonzero(part & at_mine)
            if (outlined or theirs or border.any() and not plain or _runs_on(part, border & ~known, bare, stood, OTHER, SHARED * np.count_nonzero(part & at_mine))
                    or len(steps) == 1 and not _darker_than_around(part, ground & ~core, light, dimmed)):
                unsure |= part
        unsure |= _stands_in(piece, before, cleared, mine, image, foot, hatched)
    big = lambda m: cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0  # noqa: E731
    if standing:                                               # what a drawing did to a thing that stays is never sure
        unsure |= gone & np.any(standing, axis=0)
    free = ~thing & ~stays
    gone, unsure = big(gone), big(unsure)
    if cell is not None:
        if grid is not None:
            import pixel_layers

            grid = pixel_layers.Cells(grid, (h, w))
        most, whole = (grid.most, grid.whole) if grid is not None else (lambda m: _whole(m, cell, offset), lambda m: _whole(m, cell, offset, touched=True))
        gone = most(gone)
        unsure = whole(unsure | gone & held)                # a cell is asked whole, however little of it is unsure or another's
        gone |= unsure
    return gone & free, unsure & gone & free


_ORIG_FIT = _fit


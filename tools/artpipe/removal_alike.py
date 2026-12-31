"""Pieces that a removal drawing took beside the outline and that look like the thing asked for.

A thing asked for can be many: specks, small letters, arcs, foam. Its outline then holds a part of them, and the join would
put back the rest although the drawing had removed it. What goes along is told by paint and size, measured inside the outline
on what the drawings took there. Only flecks within reach of its flecks go without asking: a larger piece in its paint may
be another thing, a bough beside a twig, and no measure tells them apart."""
import cv2
import numpy as np

LIMIT = 1600
REACH = .06         # of the short side: the way from one piece to the next
BINS = (12, 16, 16)
RECT = np.ones((3, 3), np.uint8)


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _gone(a, b):
    """bool: the paint of `a` is not in `b`, not even two pixels away."""
    off = np.linalg.norm(a - b, axis=2)
    near = np.full(off.shape, np.inf, np.float32)
    padded = cv2.copyMakeBorder(b, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
    h, w = off.shape
    for dy in range(5):
        for dx in range(5):
            near = np.minimum(near, np.linalg.norm(a - padded[dy:dy+h, dx:dx+w], axis=2))
    return (near > 10) & (off > 16)


def _colours(lab, where):
    """The share of each colour among the pixels of `where`, blurred to the neighbouring colours."""
    from scipy import ndimage as ndi

    table = np.histogramdd(lab[where], bins=BINS, range=((0, 100), (-90, 90), (-90, 90)))[0]
    return ndi.gaussian_filter(table, .7) / max(1, table.sum())


def _cells(lab):
    low, wide = np.array((0, -90, -90)), np.array((100, 180, 180))
    return tuple(np.clip(((lab - low) / wide * BINS).astype(int), 0, np.array(BINS) - 1).reshape(-1, 3).T)


def _parts(mask):
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return ids, stats


def _went(lab, thing, gone):
    """Whether a good part of what stands out in the place asked for is gone in a drawing."""
    light = (lab[..., 0] * 2.55).clip(0, 255).astype(np.uint8)
    width = 2 * max(5, round(.02 * max(light.shape))) + 1
    drawn = thing & (np.abs(light.astype(np.float32) - cv2.medianBlur(light, width)) > 30)
    return np.count_nonzero(drawn) < 12 or np.count_nonzero(drawn & gone) >= .35 * np.count_nonzero(drawn)


def find(source, drafts, asked, kept=None):
    """{"goes", "ask", "left"}: masks on the canvas of the source, or None where nothing of the kind lies beside the outline.

    `drafts`: [(drawing on the canvas of the source, bool of what it shows)]. `asked`: the outline. `kept`: what stays anyway.
    goes: a fleck like its flecks and in their reach, taken by a drawing.
    ask: such a fleck out of reach, or a piece in paint that hardly anything else here has. left: a fleck like them that stands in every drawing."""
    h, w = asked.shape
    f = min(1., LIMIT / max(h, w))
    size = (max(1, round(w * f)), max(1, round(h * f)))
    small = (lambda x, how=cv2.INTER_AREA: x if f == 1 else cv2.resize(x, size, interpolation=how))
    a = _lab(small(source))
    thing = small(asked.astype(np.float32)) > .5
    aside = small(kept.astype(np.float32)) > .3 if kept is not None else np.zeros_like(thing)
    gone = np.zeros_like(thing)
    for full, seen in drafts:
        gone |= _gone(a, _lab(small(full))) & (small(seen.astype(np.float32)) > .5)
    took = gone & thing
    if np.count_nonzero(took) < 24:
        return None
    # Its own colours, against those of the picture that no drawing touched.
    own, rest = _colours(a, took), _colours(a, ~gone & ~thing)
    cell = _cells(a)
    p, q = own[cell].reshape(took.shape), rest[cell].reshape(took.shape)
    usual = np.quantile(p[took], .15)
    ids, stats = _parts(took)
    areas, wide = stats[1:, 4], stats[1:, 2:4].max(axis=1)
    real = areas >= 4
    if not real.any():
        return None
    total = int(areas.sum())
    # The size that holds most of the paint asked for. A letter is not a line of text, and a fleck is not a cloud.
    order = np.argsort(wide[real])
    reachs = np.cumsum(areas[real][order]) / areas[real].sum()
    extent = float(wide[real][order][np.searchsorted(reachs, .9).clip(0, len(order) - 1)])
    # Paint that is its own: the pink of an arc, and not the black outline that everything here has.
    token = (own > 5 * rest) & (own > .002)
    is_token = token[cell].reshape(took.shape)
    marked = float(np.mean(is_token[took])) >= .3
    scattered = np.count_nonzero(real) >= 6 and np.max(areas) < .3 * total
    # A plain rectangle over a few flecks holds next to nothing of what it marks.
    scattered |= np.count_nonzero(real) >= 3 and total < .1 * np.count_nonzero(thing) and extent < .02 * min(size)
    if scattered and not _went(a, thing, gone):
        return None                 # the thing still stands: what differs is a redrawn line here and there, and no fleck of it
    if not marked and not scattered:
        return None
    beside = gone & ~aside & ~thing
    out = {"goes": np.zeros_like(thing), "ask": np.zeros_like(thing), "left": np.zeros_like(thing)}
    if marked and not scattered:
        # Knit over the drawn line between two pieces. A piece counts where most of what was lost there is of that paint;
        # the lit side of another lost thing is not.
        seeds = beside & is_token
        knit = cv2.morphologyEx(seeds.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        ids, stats = _parts(knit)
        count = np.bincount(ids[seeds], minlength=len(stats))
        lost = np.bincount(ids[beside], minlength=len(stats))
        for k in np.flatnonzero(count >= max(12, .0005 * total)):
            if k == 0:
                continue
            x, y, bw, bh = stats[k, :4]
            pad = max(4, round(.5 * np.sqrt(stats[k, 4])))
            win = np.s_[max(0, y-pad):y+bh+pad, max(0, x-pad):x+bw+pad]
            piece = ids[win] == k
            round_it = cv2.dilate(piece.astype(np.uint8), np.ones((2 * pad + 1,) * 2, np.uint8)) > 0
            foreign = beside[win] & round_it & ~is_token[win]
            if np.count_nonzero(foreign) <= 2.6 * count[k]:
                out["ask"][win] |= piece
    if scattered:
        knit = cv2.morphologyEx(beside.astype(np.uint8), cv2.MORPH_CLOSE, RECT)
        ids, stats = _parts(knit)
        count = np.bincount(ids[beside], minlength=len(stats))
        same = np.bincount(ids[beside], weights=(p[beside] >= usual), minlength=len(stats)) / np.maximum(1, count)
        alike = (count >= 3) & (count <= 2 * np.max(areas)) & (stats[:, 2:4].max(axis=1) <= 1.6 * extent) & (same >= .6)
        alike[0] = False
        # A fleck beside a larger lost thing belongs to that.
        other = np.isin(ids, np.flatnonzero((count > 4 * np.max(areas)) & (stats[:, 2:4].max(axis=1) > 3 * extent)))
        other[ids == 0] = False
        if other.any():
            alike[np.unique(ids[cv2.dilate(other.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0])] = False
        reach = max(3, round(REACH * min(size)))
        ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
        waiting, front = set(np.flatnonzero(alike).tolist()), took
        while waiting:
            new = waiting & set(np.unique(ids[cv2.dilate(front.astype(np.uint8), ball) > 0]).tolist())
            if not new:
                break
            front = np.isin(ids, list(new))
            out["goes"] |= front
            waiting -= new
        out["ask"] |= np.isin(ids, list(waiting))
        # What still stands in every drawing: flecks of that paint and size on quiet ground.
        width = 2 * max(3, min(60, round(extent * 1.5))) + 1
        light = (a[..., 0] * 2.55).clip(0, 255).astype(np.uint8)
        off = np.abs(light.astype(np.float32) - cv2.medianBlur(light, width)) > 30
        sids, sstats = _parts(off)
        good = (sstats[:, 4] >= 3) & (sstats[:, 4] <= 2 * np.max(areas)) & (sstats[:, 2:4].max(axis=1) <= 1.6 * extent)
        good[0] = False
        far = cv2.dilate((off & ~np.isin(sids, np.flatnonzero(good))).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        good[np.unique(sids[far | gone | aside | thing | (p < usual)])] = False
        within = cv2.dilate((took | out["goes"] | out["ask"]).astype(np.uint8), ball) > 0
        good &= np.isin(np.arange(len(good)), np.unique(sids[within]))
        out["left"] = np.isin(sids, np.flatnonzero(good))
    for name in ("goes", "ask"):            # with the drawn line and the soft edge of each piece
        wide = 3 if name == "goes" else 6
        out[name] |= (cv2.dilate(out[name].astype(np.uint8), RECT, iterations=wide) > 0) & gone & ~aside
    for name in out:
        if f != 1:
            out[name] = cv2.resize(out[name].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        out[name] &= ~asked
    if not any(mask.any() for mask in out.values()):
        return None
    return {**out, "extent": extent / f, "flecks": bool(scattered)}


def clear(image, source, flecks, *, keep=None):
    """(`image` with those of the small `flecks` that still stand painted over from beside, the pixels painted)."""
    ids, stats = _parts(flecks)
    same = np.abs(image.astype(np.int16) - source).max(axis=2) <= 24
    ring = cv2.dilate(flecks.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    light = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ground = cv2.blur((light * (ring & ~flecks)), (15, 15)) / np.maximum(cv2.blur((ring & ~flecks).astype(np.float32), (15, 15)), 1e-3)
    seen = flecks & same & (np.abs(light - ground) > 14)
    stands = np.bincount(ids[seen], minlength=len(stats)) >= 2
    stands[0] = False
    rest = np.isin(ids, np.flatnonzero(stands))
    if not rest.any():
        return image, rest
    wide = cv2.dilate(rest.astype(np.uint8), RECT)
    if keep is not None:
        wide &= (~np.asarray(keep, dtype=bool)).astype(np.uint8)
    if not wide.any():
        return image, np.zeros_like(rest)
    return cv2.inpaint(np.ascontiguousarray(image), wide, 3, cv2.INPAINT_TELEA), wide > 0

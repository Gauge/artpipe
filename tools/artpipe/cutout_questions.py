"""Review evidence on a cutout. These measurements never change the matte."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def _box(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def _offer(mask, kind, reason):
    return {"mask": mask, "box": _box(mask), "pixels": int(mask.sum()), "kind": kind, "reason": reason}


SEEN = 16  # a smaller change of alpha, of 255, does not show


def answer_review(looks, first, last, alternate):
    """What each applied answer moved, and the new steep alpha steps across its border that still stand.

    `first` and `last` are the alpha before and after the whole list, the looks hold the crop of each answer."""
    review, questions, moved = [], [], []
    inputs = "the input mattes" if alternate is not None else "the incoming matte"
    for look in looks:
        rect, region, changed = look["rect"], look["mask"], look["changed"]
        top, left = rect[0].start, rect[1].start
        x0, y0, x1, y1 = _box(changed)
        review.append({"id": look["id"], "action": look["action"], "box": [x0 + left, y0 + top, x1 + left, y1 + top]})
        change = look["after"].astype(np.int16) - look["before"]
        moved.append(((left, top), change <= -SEEN, change >= SEEN))
        old, new = first[rect].astype(np.int16), last[rect].astype(np.int16)
        other = alternate[rect].astype(np.int16) if alternate is not None else None
        cuts = np.zeros_like(region)
        for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
            crosses = ndi.binary_dilation(region[a] ^ region[b])
            stepped = (np.abs(new[a] - new[b]) >= 96) & (changed[a] | changed[b])
            existing = np.abs(old[a] - old[b]) >= 48
            if other is not None:
                existing |= np.abs(other[a] - other[b]) >= 48
            evidence = crosses & stepped & ~ndi.binary_dilation(existing)
            cuts[a] |= evidence & region[a]
            cuts[b] |= evidence & region[b]
        labels, _ = ndi.label(cuts, np.ones((3, 3)))
        sizes = np.bincount(labels.ravel())[1:]
        if len(sizes) and sizes.max() >= 3:
            strongest = np.zeros(first.shape, bool)
            strongest[rect] = labels == sizes.argmax() + 1
            questions.append(_offer(strongest, "answer border",
                                    f"New alpha step at {look['id']} {look['action']} border, absent in {inputs}"))
    return review, questions, moved


LONG = 6       # from this many pixels on, a stretch that rims took away is named


def rims_taken(before, after, kind, most):
    """(box of every stretch where rims made solid pixels vanish, the longest first, and the first `most` as places).

    A place also holds the thinned pixels beside its stretch, so that keep brings back a whole edge."""
    solid = before >= 128
    labels, _ = ndi.label(solid & (after <= 12), np.ones((3, 3)))
    found = sorted(((max(side.stop - side.start for side in box), index, box)
                    for index, box in enumerate(ndi.find_objects(labels), 1)), key=lambda row: (-row[0], row[1]))
    found = [row for row in found if row[0] >= LONG]
    places = []
    for long, index, _ in found[:most]:
        gone = labels == index
        beside = ndi.binary_dilation(gone, np.ones((3, 3)), iterations=2) & solid & (after < before) & (labels == 0)
        places.append(_offer(gone | beside, kind, f"Rims took a solid stretch {long} px long. Keep puts it back"))
    return [[x.start, y.start, x.stop, y.stop] for *_, (y, x) in found], places


def rims_left(unclear, kind, most):
    """(box of every stretch that rims left because its colour is that of a line beside the cut, the longest first, places)."""
    labels, _ = ndi.label(unclear, np.ones((3, 3)))
    found = sorted(((max(side.stop - side.start for side in box), index, box)
                    for index, box in enumerate(ndi.find_objects(labels), 1)), key=lambda row: (-row[0], row[1]))
    found = [row for row in found if row[0] >= LONG]
    return [[x.start, y.start, x.stop, y.stop] for *_, (y, x) in found], [
        _offer(labels == index, kind, f"Outline or shadow beside the cut, {long} px long") for long, index, _ in found[:most]]


MOST_OPENINGS = 12
TRIES = 1000     # patches looked at. Each costs some hundredths of a second, and a busy photo has about 200
# A patch in a colour the thing itself is made of is the thing, not ground. A quarter of the thing settles it.
# A twentieth does when it is also this many times the patch: a wall has its colour far beyond one small gap.
OWN_SHARE, SOME_SHARE, SOME_TIMES = .25, .05, 100


def _near(mask, distance):
    """Pixels at most this far from the mask."""
    import cv2

    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= distance


def _colours(source, mask):
    """The Lab colours under the mask, each once, and how many pixels have it."""
    import cutout_wand

    red, green, blue = (source[..., i][mask].astype(np.int32) for i in range(3))
    counts = np.bincount(red << 16 | green << 8 | blue, minlength=1 << 24)
    packed = np.flatnonzero(counts)
    rgb = np.stack((packed >> 16, packed >> 8 & 255, packed & 255), axis=-1).astype(np.uint8)
    return cutout_wand.lab_of(rgb[None])[0], counts[packed]


def openings(source, alpha, second, left_out=None, unnumbered=None):
    """Ask about the largest kept patches the wand would open, so that the answer opens what the sheet shows.

    A patch in a colour that a good part of the thing has is no question. Its box goes into the list `left_out`,
    and the boxes of those after the largest twelve go into the list `unnumbered`."""
    import cutout_wand

    solid, clear = alpha >= 128, alpha <= cutout_wand.CLEAR
    if not solid.any() or not clear.any():
        return []
    opaque = source[..., 3] >= 250 if source.shape[-1] == 4 else np.ones_like(solid)
    lab = cutout_wand.lab_of(source)
    ground = clear & opaque
    y, x = np.nonzero(solid & opaque & _near(ground, 45))
    gy, gx = np.nonzero(ground & _near(solid, 5))
    if not len(x) or not len(gx):
        return []
    # Use position as well as colour so a matching patch across the picture is not evidence.
    points = np.column_stack((lab[gy, gx], gy * .42, gx * .42))
    _, ids = cKDTree(points).query(np.column_stack((lab[y, x], y * .42, x * .42)), distance_upper_bound=19, workers=2)
    met = ids < len(points)                          # further away in place and colour is no evidence, see below
    y, x, ids = y[met], x[met], ids[met]
    space = np.hypot(y - gy[ids], x - gx[ids])
    like = (np.linalg.norm(lab[y, x] - lab[gy[ids], gx[ids]], axis=1) <= 8) & (space <= 40)
    same, away = np.zeros_like(solid), np.zeros(alpha.shape)
    same[y, x], away[y, x] = like, space
    labels, _ = ndi.label(same)
    sizes = np.bincount(labels.ravel())
    largest = cutout_wand.largest(alpha)
    colours, counts = _colours(source, solid)
    seen, found = np.zeros_like(solid), []
    rects = ndi.find_objects(labels)
    for index in np.argsort(-sizes[1:])[:TRIES] + 1:
        rect = rects[index - 1]
        part = (labels[rect] == index) & ~seen[rect]
        if np.count_nonzero(part) < 6:
            continue
        depth = ndi.distance_transform_edt(np.pad(part, 1))[1:-1, 1:-1]
        dy, dx = np.unravel_index(int(depth.argmax()), depth.shape)
        if depth[dy, dx] < 1.5:
            continue                                 # a soft rim, not an opening
        py, px = rect[0].start + dy, rect[1].start + dx
        window, patch, _, limit, _, known = cutout_wand.opening(lab, alpha, (px, py))
        # The colour may run on through the clear ground into other bits. Each of those is a place of its own.
        bits, _ = ndi.label(patch & ~clear[window], np.ones((3, 3)))
        patch = bits == bits[py - window[0].start, px - window[1].start]
        cut = cutout_wand.runs_on(patch, window, alpha.shape)
        patch &= ~seen[window]
        count = np.count_nonzero(patch)
        if cut or not known or not 6 <= count <= largest:
            continue
        ring = ndi.binary_dilation(patch, iterations=3) & solid[window] & ~ndi.binary_dilation(patch)
        around = lab[window]
        own = np.median(around[patch], axis=0)
        if not ring.any() or np.linalg.norm(around[ring] - own, axis=1).mean() < 10:
            continue                                 # it fades into the thing, there is no edge to stop at
        seen[window] |= patch
        here = solid[window] & ndi.binary_dilation(patch, iterations=2)
        alike = (counts[np.linalg.norm(colours - own, axis=1) <= limit].sum()
                 - np.count_nonzero(np.linalg.norm(around[here] - own, axis=1) <= limit))
        share = alike / counts.sum()
        if share >= OWN_SHARE or share >= SOME_SHARE and alike >= SOME_TIMES * count:
            if left_out is not None:
                left_out.append((count, [int(v) for v in np.add(_box(patch), [window[1].start, window[0].start] * 2)]))
            continue
        reason = f"Colour like clear ground {round(float(np.median(away[rect][part])))} px away"
        if second is not None and np.mean(second[window][patch] <= 32) > .3:
            reason += " and open in the second matte"
        found.append((count, window, patch, reason))
    rows = []
    found.sort(key=lambda row: -row[0])
    if unnumbered is not None:
        unnumbered.extend([int(v) for v in np.add(_box(patch), [window[1].start, window[0].start] * 2)]
                          for _, window, patch, _ in found[MOST_OPENINGS:])
    for _, window, patch, reason in found[:MOST_OPENINGS]:
        mask = np.zeros_like(solid)
        mask[window] = patch
        rows.append(_offer(mask, "possible opening", reason))
    return rows


def prioritize(questions, ordinary, *, limit):
    """Keep question masks disjoint, and retain the existing limit on ordinary places."""
    if not questions:
        return ordinary
    claimed = np.zeros_like(questions[0]["mask"])
    result = []
    for row in [*questions, *ordinary]:
        mask = row["mask"] & ~claimed
        if mask.any():
            result.append({**row, **_offer(mask, row["kind"], row["reason"])})
            claimed |= mask
        if len(result) >= limit:
            break
    return result

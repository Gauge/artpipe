"""A magic wand for ground left in small openings. Colour finds the ground, ViTMatte fits only its rim."""
from pathlib import Path

REACH = 128           # how far around a point its ground, the thing and their colours are read, in source pixels
RIM = 2               # width of the unknown rim around a patch
BOX_PATCHES = 48       # most patches one point takes in a box
ENLARGE = 3           # the rim is fitted on an enlarged crop
CLEAR, SOLID = 12, 128
LONG = 8              # a shorter bit is no strand
FEWEST = 4            # fewer pixels than this are no opening
WHOLE = 'To take a whole thing away, name it: {"drop":"gate","points":[[x,y]]}.'


def largest(alpha):
    """Most pixels that still count as a small opening. More of one colour is mostly the thing itself."""
    import numpy as np

    return min(max(1000, alpha.size // 400), int(.12 * np.count_nonzero(alpha >= SOLID)))


def refused(notes):
    """Why some points opened nothing although colour was found there, or None."""
    points = [note["point"] for note in notes if "too_large" in note and "not_in_ground" not in note]
    strange = [note["point"] for note in notes if "too_large" in note and "not_in_ground" in note]
    if strange:
        return (f"the clear ground has no such colour as {strange}, and it covers too much for a small opening, so the point sits on "
                f"the subject and nothing was taken there. Ground in a colour of its own goes with drop and area. {WHOLE}")
    return (f"the colour at {points} runs on through too much for a small opening, so the point may sit on "
            f"the subject. Look at 300% and move it onto the ground, or put a box around a large opening. {WHOLE}") if points else None


def lab_of(source):
    import cv2
    import numpy as np

    return cv2.cvtColor(np.ascontiguousarray(source[..., :3]).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def tolerance(lab, ground):
    """Colour distance that still counts as the same ground, from the grain measured in clear ground."""
    import cv2
    import numpy as np

    if np.count_nonzero(ground) < 25:
        return 6.0
    grain = np.linalg.norm(lab - cv2.medianBlur(lab, 3), axis=2)[ground]
    return float(np.clip(4 * np.percentile(grain, 75), 6, 12))


def connected(lab, member, step):
    """Label member pixels, joined only across neighbours without an edge between them."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ids = np.full(member.shape, -1)
    ids[member] = np.arange(np.count_nonzero(member))
    rows, columns = [], []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        joined = member[a] & member[b] & (np.linalg.norm(lab[a] - lab[b], axis=2) <= step)
        rows.append(ids[a][joined])
        columns.append(ids[b][joined])
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    count = np.count_nonzero(member)
    _, found = connected_components(coo_matrix((np.ones(len(rows)), (rows, columns)), (count, count)), directed=False)
    labels = np.zeros(member.shape, np.int32)
    labels[member] = found + 1
    return labels


def like_ground(lab, alpha, seed, limit, local):
    """Pixels coloured like the point, and in the local part also other colours of its ground.

    Clear ground may hold colours the thing has too, so a further ground colour counts only near the point's own."""
    import numpy as np
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree

    def distances(mask, where, most, rank=1):
        """From the pixels `where` to the nearest colour in the mask, or to the one of this rank, inf beyond `most`."""
        samples, away = lab[mask], np.full(alpha.shape, np.inf)
        away[where] = cKDTree(samples[::max(1, len(samples) // 4000)]).query(
            lab[where], k=[rank], distance_upper_bound=most, workers=2)[0][:, 0]
        return away

    distance = np.linalg.norm(lab - seed, axis=2)
    same = distance <= limit
    clear = ndi.binary_erosion(alpha <= CLEAR, iterations=2) & local
    thing = ndi.binary_erosion(alpha >= 250, iterations=2) & (distance > 2 * limit) & local
    known, close, bound = False, (distance <= max(30, 3 * limit)) & ~same, np.nextafter(limit, np.inf)
    if np.count_nonzero(clear) >= 25:
        samples = lab[clear]
        # The eighth nearest, so that a few stray pixels are no evidence. Else the point shows something the clear ground does not.
        known = bool(np.sort(np.linalg.norm(samples[::max(1, len(samples) // 4000)] - seed, axis=1))[7] <= limit)
        if close.any():                              # only a colour in the range of the clear ground can be like it
            likely = thing & ((lab >= samples.min(axis=0) - bound) & (lab <= samples.max(axis=0) + bound)).all(axis=2)
            thing &= ~likely | (distances(clear, likely, bound) > limit)
    if not close.any() or np.count_nonzero(thing) < 25:
        return same, known
    away = np.where(close, distances(thing, close, 100), 0)
    # Uneven ground may drift from the point's colour while it stays far from every colour of the thing.
    drift = (distance <= away) & ((distance <= 2 * limit) | (3 * distance <= away))
    like = same | drift
    if known:
        known_ground = distances(clear, close & local & ~drift & (away > 0), bound, 8)
        like |= (known_ground <= limit) & (known_ground < away)
    return like, known


def in_ground(source, alpha, seed, limit):
    """Whether clear ground anywhere in the picture has this colour. Without clear ground nobody can tell, and that counts as yes."""
    import numpy as np

    clear = source[..., :3][alpha <= CLEAR]
    if len(clear) < 25:
        return True
    away = np.linalg.norm(lab_of(clear[None, ::max(1, len(clear) // 20000)])[0] - seed, axis=1)
    return bool(np.partition(away, 7)[7] <= limit)


def beside_ground(lab, alpha, point):
    """The point, or the ground up to two pixels away where the point met the mixed edge of a narrow gap instead."""
    import numpy as np

    x, y = point
    wide = np.s_[max(0, y - REACH):y + REACH, max(0, x - REACH):x + REACH]
    clear = alpha[wide] <= CLEAR
    limit, samples = tolerance(lab[wide], clear), lab[wide][clear]

    def even(x, y):
        around = lab[max(0, y-1):y+2, max(0, x-1):x+2].reshape(-1, 3)
        return np.count_nonzero(np.linalg.norm(around - lab[y, x], axis=1) <= limit)

    def ground(x, y):
        return np.count_nonzero(np.linalg.norm(samples - lab[y, x], axis=1) <= limit) >= 8

    if alpha[y, x] <= CLEAR or even(x, y) > 5 or ground(x, y):
        return point
    for dx, dy in sorted(((dx, dy) for dy in range(-2, 3) for dx in range(-2, 3) if dx or dy), key=lambda step: step[0]**2 + step[1]**2):
        there = x + dx, y + dy
        if 0 <= there[0] < alpha.shape[1] and 0 <= there[1] < alpha.shape[0] and alpha[there[1], there[0]] > CLEAR and ground(*there):
            return there
    return point


def pick(source, alpha, points, box=None, second=False):
    """Return the ground patch at the points as (rows and columns, patch in them), and a note for each point.

    One point with a box also stands for the enclosed patches of its colour in the box. Several points each
    open their own place, since one of them on the thing would take its colour everywhere. Without a box, a
    patch too large for a small opening stays shut: the point most likely sits on the thing. With a box that
    goes for a colour the clear ground does not have, unless a `second` matte tells afterwards what was solid.
    A point in an opening that is open already takes nothing."""
    import numpy as np
    from scipy import ndimage as ndi

    most = largest(alpha)
    # No search reaches further than this, so the rest of the picture is left out.
    ends = np.array([*points, *([box[:2], box[2:]] if box else [])], float)
    x0, y0 = np.maximum(0, np.floor(ends.min(axis=0)).astype(int) - 4 * REACH - 2).tolist()
    x1, y1 = np.ceil(ends.max(axis=0)).astype(int) + 4 * REACH + 2
    rect = np.s_[y0:min(y1, alpha.shape[0]), x0:min(x1, alpha.shape[1])]
    picture, source, alpha = (source, alpha), source[rect], alpha[rect]
    points = [(int(x) - x0, int(y) - y0) for x, y in points]
    box = box and [box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0]
    lab = lab_of(source)
    patch = np.zeros(alpha.shape, bool)
    kept = alpha > CLEAR
    inside = np.ones(alpha.shape, bool)
    if box:
        inside[:] = False
        inside[max(0, int(box[1])):int(np.ceil(box[3])), max(0, int(box[0])):int(np.ceil(box[2]))] = True

    done = np.zeros(alpha.shape, bool)       # what is left of openings that are open already
    has_clear = int(np.count_nonzero(picture[1] <= CLEAR)) >= 25

    def click(point, own=True):
        """(colour, tolerance, pixels it covers, new ones among them, whether the search was cut off, ground colour check)"""
        reach = REACH
        while True:
            wide, chosen, seed, limit, cut, known = opening(lab, alpha, point, reach)
            if (not cut or reach >= 4 * REACH
                    or not box and np.count_nonzero(chosen & kept[wide]) > most):
                break
            reach *= 2
        left = chosen & kept[wide]
        if not own and (left & ~inside[wide]).any():
            return seed, limit, 0, 0, False, "seen"
        if not kept[point[1], point[0]]:         # the point is on clear ground: is more left than the soft rim?
            solid = alpha[wide] >= SOLID
            own_rim = ~solid & ndi.binary_dilation(solid & ~left, np.ones((3, 3)), iterations=RIM)
            if np.count_nonzero(left & ~own_rim) < FEWEST:
                done[wide] |= left
                return seed, limit, 0, 0, False, "seen"
            ground_seen = "seen"
        elif not has_clear:
            ground_seen = "none"
        elif not known and not in_ground(*picture, seed, limit):
            ground_seen = "absent"
        else:
            ground_seen = "seen"
        shut_box = bool(box and not second and ground_seen == "absent")
        covers = int(np.count_nonzero(left))
        chosen &= inside[wide]
        left &= inside[wide]
        pixels, new = int(np.count_nonzero(left)), int(np.count_nonzero(left & ~patch[wide]))
        if shut_box and covers > most:
            return seed, limit, covers, new, False, ground_seen
        if pixels and (box or pixels <= most):
            patch[wide] |= chosen
        return seed, limit, pixels, new, runs_on(left, wide, alpha.shape), ground_seen

    notes, clicked = [], []
    for point in dict.fromkeys(points):
        seed, limit, pixels, new, cut, ground_seen = click(beside_ground(lab, alpha, point))
        shut_box = bool(box and not second and ground_seen == "absent")
        note = {"point": [point[0] + x0, point[1] + y0], "tolerance": round(limit, 1), "pixels": new}
        if pixels and not new:
            note["same_opening"] = True
        if ground_seen == "none":
            note["no_clear_ground"] = True
        elif ground_seen == "absent" and (box or pixels <= most):
            note["not_in_ground"] = True
        if (not box or shut_box) and pixels > most:
            note.update(pixels=0, too_large=pixels)
            cut = False
        if cut:
            note["cut_off"] = True
        notes.append(note)
        clicked.append((seed, limit))
    own = [index for index, note in enumerate(notes) if "same_opening" not in note]
    if box and len(own) == 1 and "too_large" not in notes[own[0]]:     # one opening named: the box asks for the others like it
        note, (seed, limit) = notes[own[0]], clicked[own[0]]
        labels, _ = ndi.label((np.linalg.norm(lab - seed, axis=2) <= limit) & kept & inside)
        sizes = np.bincount(labels.ravel())
        note["more_patches"] = 0
        for index in np.argsort(-sizes[1:])[:BOX_PATCHES] + 1:
            part = (labels == index) & ~patch & ~done
            if np.count_nonzero(part) < FEWEST:
                continue
            depth = ndi.distance_transform_edt(np.pad(part, 1))[1:-1, 1:-1]
            y, x = np.unravel_index(int(depth.argmax()), depth.shape)
            *_, got, past, _ = click((int(x), int(y)), own=False)
            note["pixels"] += got
            note["more_patches"] += got > 0
            if past:
                note["cut_off"] = True
        if not second and "not_in_ground" in note and note["pixels"] > most:
            patch[:] = False
            note.update(pixels=0, more_patches=0, too_large=note["pixels"])
    return (rect, patch), notes


def runs_on(left, window, shape):
    """Whether a patch meets a side of its window that is not a side of the picture."""
    (rows, columns), (height, width) = window, shape
    return bool((columns.start > 0 and left[:, 0].any()) or (columns.stop < width and left[:, -1].any())
                or (rows.start > 0 and left[0].any()) or (rows.stop < height and left[-1].any()))


def open_ground(alpha):
    """Clear pixels joined to the side of the picture."""
    import numpy as np
    from scipy import ndimage as ndi

    clear, _ = ndi.label(alpha <= CLEAR)
    return np.isin(clear, np.setdiff1d(np.concatenate((clear[0], clear[-1], clear[:, 0], clear[:, -1])), [0]))


def opening(lab, alpha, point, reach=REACH):
    """(window, patch in it, colour, tolerance, whether the window cut it off, whether clear ground has the colour)."""
    import numpy as np
    from scipy import ndimage as ndi

    height, width = alpha.shape
    x, y = point
    wide = (slice(max(0, y - reach), min(height, y + reach)), slice(max(0, x - reach), min(width, x + reach)))
    y, x = y - wide[0].start, x - wide[1].start
    part, old = lab[wide], alpha[wide]
    local = np.zeros(old.shape, bool)
    local[max(0, y - REACH):y + REACH, max(0, x - REACH):x + REACH] = True
    limit = tolerance(part, (old <= CLEAR) & local)
    around = part[max(0, y-1):y+2, max(0, x-1):x+2].reshape(-1, 3)
    seed = np.median(around[np.linalg.norm(around - part[y, x], axis=1) <= limit], axis=0)
    like, known = like_ground(part, old, seed, limit, local)
    like[y, x] = True
    labels = connected(part, like, limit)
    chosen = labels == labels[y, x]
    # Where a patch runs into open ground, only its kept part and what lies beside it are the place.
    kept = chosen & (old > CLEAR)
    chosen &= ~open_ground(old) | ndi.binary_dilation(kept, iterations=RIM)
    return wide, chosen, seed, limit, runs_on(kept, wide, alpha.shape), known


def rim(source, alpha, patch):
    """The unknown pixels between a patch and the sure inside of the thing. `alpha` is the one before the patch goes."""
    import numpy as np
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree

    unknown = ndi.binary_dilation(patch & ~open_ground(alpha), np.ones((3, 3)), iterations=RIM) & ~patch
    clear = unknown & (alpha <= CLEAR)
    if clear.any():                      # ground that is open already stays open, a cut strand may come back
        lab = lab_of(source)
        clear[clear] = cKDTree(lab[patch]).query(lab[clear])[0] <= 6
        unknown &= ~clear
    return unknown


def solve(source, alpha, patch, unknown, *, device="auto", work_dir=None):
    """New alpha after a patch goes. Only its rim is fitted, enlarged."""
    import cv2
    import numpy as np
    from PIL import Image
    from tempfile import TemporaryDirectory
    import layer_matte

    result = np.where(patch, 0, alpha).astype(np.uint8)
    if not unknown.any():
        return result
    guide = np.where(alpha >= SOLID, 255, 0).astype(np.uint8)
    guide[(alpha > CLEAR) & (alpha < 250)] = 128
    guide[unknown] = 128
    guide[patch] = 0
    crops = []
    with TemporaryDirectory(prefix="cutout-wand-", dir=work_dir) as work:
        for number, (rect, mine) in enumerate(_windows(patch | unknown)):
            size = (guide[rect].shape[1] * ENLARGE, guide[rect].shape[0] * ENLARGE)
            files = [Path(work) / f"{number}-{name}.png" for name in ("source", "trimap", "mask")]
            Image.fromarray(cv2.resize(np.ascontiguousarray(source[rect][..., :3]), size,
                                       interpolation=cv2.INTER_CUBIC)).save(files[0])
            Image.fromarray(cv2.resize(guide[rect], size, interpolation=cv2.INTER_NEAREST)).save(files[1])
            crops.append((rect, unknown[rect] & mine, files))
        layer_matte.vitmatte([{"input": str(a), "trimap": str(b), "out_mask": str(c)}
                              for *_, (a, b, c) in crops], device=device)
        for rect, fit, files in crops:
            with Image.open(files[2]) as im:
                fitted = np.asarray(im.convert("L"))
            fitted = cv2.resize(fitted, (fitted.shape[1] // ENLARGE, fitted.shape[0] // ENLARGE),
                                interpolation=cv2.INTER_AREA)
            result[rect][fit] = fitted[fit]
    strand, shown = _strands(source, alpha, patch, unknown)
    result[strand] = np.maximum(result[strand], np.minimum(alpha[strand], shown[strand]))
    return result


def _strands(source, alpha, patch, unknown):
    """Pixels of thin strands beside an opening that was half open already, and how much of the thing their colour shows.

    An earlier matte had told them from the ground there, and ViTMatte may lose them again. Colour speaks only
    where the thing beside it differs clearly from the ground. A strand is at most three pixels wide and runs on.
    What is wider or lies along the thing is its edge or its shadow, and is left to ViTMatte."""
    import numpy as np
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree

    around = np.ones((3, 3))
    labels, count = ndi.label(patch & (alpha > CLEAR), around)
    half = 1 + np.flatnonzero(ndi.median(alpha, labels, np.arange(1, count + 1)) < SOLID) if count else []
    soft = (alpha > CLEAR) & (alpha < 250)
    told = unknown & soft & ndi.binary_dilation(np.isin(labels, half), around, iterations=RIM)
    shown = np.zeros_like(alpha)
    if not told.any():
        return told, shown
    near = ndi.binary_dilation(told, around, iterations=12)
    solid = alpha >= 250
    lab = lab_of(source)
    inside = ndi.binary_erosion(patch, around)
    seen = near & soft
    ground, own = lab[inside if inside.any() else patch], lab[near & solid & ~patch]
    ground_near = cKDTree(ground)
    if len(own):
        own = own[ground_near.query(own)[0] > 6]    # ground that still stands has its colour too
    if len(own) < 8:
        return told & False, shown
    ground = ground[ground_near.query(lab[seen])[1]]
    own = own[cKDTree(own).query(lab[seen], k=8)[1]].mean(axis=1)
    way, colour = own - ground, lab[seen] - ground
    far = np.linalg.norm(way, axis=1)
    share = (way * colour).sum(axis=1) / np.maximum(far ** 2, 1)
    # A pixel in the ground's colour, or a thing nearly in that colour, says nothing.
    shown[seen] = np.where((far > 12) & (np.linalg.norm(colour, axis=1) > 6), np.clip(255 * share, 0, 255), 0)
    lines = shown > 64
    beside = ndi.binary_dilation(solid, around, iterations=3, mask=lines | solid)     # no ground in between
    lines &= ~ndi.binary_opening(lines, np.ones((4, 4)))
    lines, count = ndi.label(lines & ~ndi.binary_dilation(solid, around), around)
    keep = np.zeros(count + 1, bool)
    for index, rect in enumerate(ndi.find_objects(lines), 1):
        line = lines[rect] == index
        keep[index] = max(line.shape) >= LONG and np.mean(beside[rect][line]) < .4
    return told & keep[lines], shown


def _windows(mask):
    """Crops with room around them. Places far apart get their own, so that no crop spans the picture."""
    import numpy as np
    from scipy import ndimage as ndi

    near = ndi.binary_dilation(mask, np.ones((3, 3)), iterations=24)
    labels, _ = ndi.label(near)
    rects = [tuple(slice(max(0, axis.start - 8), axis.stop + 8) for axis in rect) for rect in ndi.find_objects(labels)]
    return [(rect, labels[rect] == index) for index, rect in enumerate(rects, 1)]

"""Lines drawn on the face of the dressed figure, such as a scar, that its bare drawing lost or drew shorter."""
import numpy as np
from scipy import ndimage

from capabilities.charbase import raster

from .common import BROWS, LIDS, LIPS, OVAL, inside

FINE = 2.       # pixels of the sheet: what is wider than this is shading, not a line
STRONG = .05    # how much darker than the skin beside it a line is


def lines(picture):
    """The fine dark and coloured part of a drawing, as a difference in brightness (log) per channel."""
    log = np.log(np.maximum(picture.astype(float), 8))
    return log - ndimage.gaussian_filter(np.stack([ndimage.median_filter(log[..., i], 9) for i in range(3)], 2), (1, 1, 0))


def visible(sheet, layers):
    """Where garments and hair are seen in the dressed drawing. Their cut-outs also hold what lies hidden, such as the hair behind the face."""
    out = np.zeros(sheet.shape[:2], bool)
    for layer in layers:
        alike = np.abs(layer[..., :3].astype(float) - sheet).max(2)
        out |= ndimage.median_filter((layer[..., 3] > 127) & (ndimage.uniform_filter(alike, 3) < 12), 7)
    return out


def uncovered(common, points, joints, cameras, sheets, layers, tone):
    """How much each point of forearms, neck and nape is skin that the dressed figure shows, 0 to 1. The dummy's grey starts under the cuff and the collar.

    sheets: angle -> dressed drawing, layers: angle -> cut-outs of its garments, tone: the skin of the face. A cut-out may be drawn anew and
    differ from the sheet, so skin also has to look like it. Trunk, upper arms and legs are never skin, whatever they show."""
    names, out = common.base.joint_names, np.zeros(len(points))
    own_hue = np.log(np.maximum(tone, 4)) - np.log(np.maximum(tone, 4)).mean()

    def other(sheet):
        """What does not have the colour of skin, in light or in shade."""
        log = np.log(np.maximum(ndimage.uniform_filter(sheet.astype(float), (3, 3, 1)), 4))
        light = log.mean(2)
        return (np.linalg.norm(log - light[..., None] - own_hue, axis=2) > .22) | (light < np.log(np.mean(tone)) - 1.2)
    cover = {y: ndimage.binary_dilation(ndimage.median_filter(visible(sheet, layers.get(y, ())) | other(sheet), 5), iterations=1) for y, sheet in sheets.items()}

    def covered(y, places):
        at = np.floor(cameras[y](places)[0]).astype(int)
        return cover[y][at[:, 1].clip(0, cover[y].shape[0] - 1), at[:, 0].clip(0, cover[y].shape[1] - 1)]
    for side in "lr":
        elbow, wrist = (joints[names.index(n + side)] for n in ("lowerarm_", "hand_"))
        own = common.weights[:, [names.index("lowerarm_" + side), names.index("hand_" + side)]].sum(1) > .5
        along = (points - elbow) @ (wrist - elbow) / ((wrist - elbow) ** 2).sum()
        cuff = []
        for y in cover:
            free = 1.
            for t in np.arange(.98, .1, -.04):  # from the wrist up, as long as the sheet shows the arm
                ring = own & (np.abs(along - t) < .05)
                if not ring.any() or covered(y, points[ring]).mean() > .4:
                    break
                free = t
            cuff.append(free)
        if cuff and max(cuff) < .95:
            start = max(max(cuff) - .06, .12)  # a little of it lies under the cuff
            out = np.maximum(out, own * np.clip((along - start) / .04 + .5, 0, 1))
    neck = common.weights[:, names.index("neck_01")]
    foot = joints[names.index("neck_01")]
    middle = points[(neck > .5) & (common.head > .1)].mean(0)  # beside the column of the neck begins the shoulder
    use = (neck > .35) & (common.head < .5) & (points[:, 1] > foot[1]) & (np.hypot(*(points - middle)[:, [0, 2]].T) < 1.15 * np.abs(points[(neck > .5) & (common.head > .1), 0]).max()) & (common.regions == "skin")
    normals = raster.normals(points, common.tris)
    show = np.zeros(len(points))
    for y in cover:
        facing = normals @ cameras[y].axes()[2]
        here = use & (facing > .15)
        show[here] = np.maximum(show[here], ~covered(y, points[here]))
    for _ in range(2):
        show = common.mean @ show
    return np.maximum(out, use * np.clip(2 * show - .5, 0, 1))


def together(sheet, base, use):
    """How far the face of the bare drawing lies beside the one of the sheet, in pixels (down, right), and how alike both are."""
    best = (-1., (0., 0.))
    for step, reach in ((1., 5), (.25, 4)):
        middle = best[1]
        for down in middle[0] + step * np.arange(-reach, reach + 1):
            for right in middle[1] + step * np.arange(-reach, reach + 1):
                moved = ndimage.shift(sheet, (down, right), order=1, mode="nearest")
                a, b = moved[use] - moved[use].mean(), base[use] - base[use].mean()
                best = max(best, (float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9)), (down, right)))
    return best[1], best[0]


def compared(sheet, base, places, layers):
    """The dressed front drawing laid on the bare one, how far each pixel lies from garments and hair, where the face has plain skin, and
    how wide the face is. None if the eyes of the two are not alike.

    places: the face points of the bare drawing. layers: the cut-outs of garments, hair and beard."""
    y, x = np.mgrid[:base.shape[0], :base.shape[1]] + .5
    spots = np.stack([x, y], -1).reshape(-1, 2)

    def area(ids):
        return inside(places[ids], spots).reshape(x.shape)
    wide = np.ptp(places[OVAL][:, 0])
    face, eyes = area(OVAL), area(LIDS[:16]) | area(LIDS[16:32])
    grey = [np.log(np.maximum(p.astype(float).mean(2), 8)) for p in (sheet, base)]
    look = ndimage.binary_dilation(eyes, iterations=max(1, round(.06 * wide)))
    move, alike = together(ndimage.gaussian_filter(grey[0], .7), ndimage.gaussian_filter(grey[1], .7), look)
    if alike < .8:  # another face, or eyes drawn anew
        return None
    drawn = np.stack([ndimage.shift(sheet[..., i].astype(float), move, order=3, mode="nearest") for i in range(3)], 2).clip(0, 255)
    covered = ndimage.shift(visible(sheet, layers).astype(float), move, order=1) > .1
    beside = ndimage.distance_transform_edt(~covered) if covered.any() else np.full(covered.shape, 1e3)  # hair and beard have an edge and a shadow of their own
    free = (ndimage.distance_transform_edt(face) > .06 * wide) & (beside > 1) & ~ndimage.binary_dilation(eyes, iterations=max(1, round(.025 * wide)))
    for ids in (BROWS[:10], BROWS[10:], LIPS):
        free &= ~ndimage.binary_dilation(area(ids), iterations=max(1, round(.02 * wide)))
    nose = np.linalg.norm(np.stack([x, y], -1) - places[[2, 98, 327]].mean(0), axis=2) < .8 * np.ptp(places[[98, 327], 0])
    free &= ~nose  # its lines are shape
    return drawn, beside, free, wide


def missing(sheet, base, places, layers):
    """What to add to the bare front drawing (log, per channel) so that it has the lines of the dressed one,
    and where these are. None if nothing is missing.

    places: the face points of the bare drawing. layers: the cut-outs of garments, hair and beard."""
    both = compared(sheet, base, places, layers)
    if both is None:
        return None
    drawn, beside, free, wide = both
    ours, theirs = lines(base), lines(drawn)
    new = -theirs.mean(2) - ndimage.maximum_filter(-ours.mean(2), 3)
    broad = ndimage.gaussian_filter(np.log(np.maximum(drawn.mean(2), 8)), 1)
    tint = np.log(np.maximum(ndimage.gaussian_filter(drawn, (1, 1, 0)), 8))
    tint = tint[..., 2] - tint[..., 0]
    label, n = ndimage.label((-theirs.mean(2) > STRONG) & (new > STRONG / 2) & free, np.ones((3, 3)))
    known, keep = ndimage.binary_dilation((-ours.mean(2) > STRONG) & free, iterations=3), np.zeros(n + 1, bool)
    for i, part in enumerate(ndimage.find_objects(label), 1):
        own = label[part] == i
        at = np.argwhere(own)
        if len(at) < 4:
            continue
        value, way = np.linalg.eigh(np.cov(at.T))
        long, across = np.sqrt(12 * value[-1]), way[:, 0] * (FINE + 2)
        # Beside a line lies the same skin on both sides. Beside the edge of hair or of a shadow it does not.
        a, b = (np.median(ndimage.map_coordinates(broad, (at + [part[0].start, part[1].start] + s * across).T, order=1)) for s in (-1, 1))
        further = known[tuple((at + [part[0].start, part[1].start]).T)].any()  # it goes on where the bare drawing stopped
        if abs(a - b) > .15 and not further:
            continue
        # A light of another colour ends in a line too: there the skin on one side is bluer than on the other.
        c, d = (np.median(ndimage.map_coordinates(tint, (at + [part[0].start, part[1].start] + s * across).T, order=1)) for s in (-1, 1))
        if abs(c - d) > .2:
            continue
        if (beside[part][own] < .05 * wide).mean() > .8:
            continue
        keep[i] = long > .06 * wide and own.sum() / long < 1.4 * FINE
    if not keep.any():
        return None
    whole, _ = ndimage.label((-theirs.mean(2) > STRONG) & free, np.ones((3, 3)))  # with the part the bare drawing kept: it may end in a hook
    whole = np.isin(whole, np.unique(whole[keep[label]]))
    where = ndimage.gaussian_filter(ndimage.binary_dilation(whole, iterations=2).astype(float), .7) * free
    line = np.clip(-theirs.mean(2) / STRONG - .5, 0, 1) * where
    return (theirs - ours) * where[..., None], line[..., None]


def strange(sheet, base, painted, solid, places, layers):
    """Thin dark lines of the painted face that the figure's own dressed drawing does not have, as (across, down, length) in its pixels.

    painted: the front of the painted model without light, in pixels of the sheet. solid: where the model is. What garments, hair or beard
    hide is not judged. If the two drawings do not show the same face, every line counts."""
    both = compared(sheet, base, places, layers)
    drawn, beside, free, wide = both or compared(base, base, places, ())
    y, x = np.mgrid[:base.shape[0], :base.shape[1]] + .5
    oval = places[OVAL]
    brow = places[BROWS, 1].min()
    skull = inside(oval * [1, 0] + np.c_[np.zeros(len(oval)), np.where(oval[:, 1] < brow, oval[:, 1] - .5 * wide, oval[:, 1])], np.stack([x, y], -1).reshape(-1, 2)).reshape(x.shape)
    free = free | (skull & (y < brow - .04 * wide) & (ndimage.distance_transform_edt(solid) > .1 * wide))  # and the forehead up to the hair
    ours = -lines(painted).mean(2)
    theirs = ndimage.maximum_filter(-lines(drawn).mean(2), 5) if both else np.zeros(ours.shape)
    label, n = ndimage.label((ours > STRONG) & (theirs < ours / 2) & free & (beside > 2), np.ones((3, 3)))
    out = []
    for i in range(1, n + 1):
        at = np.argwhere(label == i)
        long = float(np.hypot(*np.ptp(at, 0)) + 1)
        if len(at) >= 4 and long > .05 * wide:
            out.append((*(float(v) for v in at.mean(0)[::-1].round(1)), round(long, 1)))
    return out


def added(picture, box, more):
    """A drawing with the missing lines, and how certain each pixel lies on one. box: the part of the sheet's picture it shows."""
    if more is None:
        return picture, None
    k = (box[2] - box[0]) / picture.shape[1]
    row, column = np.mgrid[:picture.shape[0], :picture.shape[1]]
    at = [(row + .5) * k + box[1] - .5, (column + .5) * k + box[0] - .5]
    change, line = (np.stack([ndimage.map_coordinates(part[..., i], at, order=3, mode="constant") for i in range(part.shape[2])], 2) for part in more)
    return np.clip(picture * np.exp(change), 0, 255).astype(np.uint8), np.clip(line[..., 0], 0, 1)

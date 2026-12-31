"""Join what is seen of a garment with a picture in which it lies free: one whole garment.

The picture is the source. A take is the same view with the things in front taken off. `draft_join`
moves and tones it onto the picture and finds the seam; here is only what of the result is the garment.
Every measure is a note for the one who looks. None refuses a take."""
import textwrap

import cv2 as cv
import numpy as np
from PIL import Image

import draft_join
import item_profile
import layer_paint
from layer_cleanup import front_colour
from layer_own import grow

RIM = 5             # thousandths of the height of the figure: beside what lay in front the seen edge is mixed with it
STAYS = .33         # a join that leaves less than this of the seen garment says so
SAME = .6           # below this a drawing says little about what is seen
JOINED = "fits", "line_border_error_px", "whole_draft_shift_xy_px", "draft_scale_x", "draft_scale_y"      # what is said of the join


def _u8(mask):
    return np.asarray(mask).astype(np.uint8)


def _grow(mask, by):
    return grow(mask, max(1, round(by)))


def _shrink(mask, by):
    by = max(1, round(by))
    return cv.erode(_u8(mask), cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*by+1, 2*by+1)), borderValue=0) > 0


def _lab(picture):
    return cv.cvtColor(picture.astype(np.float32)/255, cv.COLOR_BGR2Lab)


def agrees(picture, seen, take, shape):
    """How well a take shows the same garment, judged only where the garment is seen: 0 to 1."""
    core = _shrink(seen, 2)
    if not core.any():
        return dict(score=0., outline=0., colour=0., folds=0.)
    outline = float((core & shape).sum()/core.sum())
    both = core & shape
    if both.sum() < 50:
        return dict(score=0., outline=outline, colour=0., folds=0.)
    one, two = _lab(picture), _lab(take)
    colour = float(np.exp(-np.linalg.norm((np.median(one[both], axis=0)-np.median(two[both], axis=0))*[.7, 1., 1.])/12.))
    flat = lambda lab: lab[..., 0]-cv.GaussianBlur(lab[..., 0], (0, 0), 6)
    a, b = flat(one)[both], flat(two)[both]
    folds = float(np.clip(np.corrcoef(a, b)[0, 1], 0, 1)) if a.std() > .3 and b.std() > .3 else .5
    return dict(score=round(outline*(.6*colour+.4*folds), 4), outline=round(outline, 4), colour=round(colour, 4), folds=round(folds, 4))


def trace(result, hidden, front, one=1.):
    """Does an edge of the made part follow the outline of the thing that lay there? 1 is none."""
    inside = _shrink(hidden, 3*one)
    light = _lab(result[..., :3])
    slope = np.linalg.norm([cv.Sobel(light[..., k], cv.CV_32F, d, 1-d, ksize=3)/8 for k in range(3) for d in (0, 1)], axis=0)
    outline = _grow(front, 1) & ~_shrink(front, 1) & inside
    beside = _grow(front, 12*one) & ~_grow(front, 4*one) | _shrink(front, 4*one) & ~_shrink(front, 12*one)
    beside &= inside
    if outline.sum() < 40 or beside.sum() < 40:
        return 1.
    return round(float((slope[outline].mean()+.5)/(slope[beside].mean()+.5)), 3)


def ledge(image, front, one=1., reach=24, made=None):
    """An edge in a finished garment that runs along the outline of what lay on it: (strength, its pixels).

    Folds and seams cross that outline any way they like, so their steps cancel out along it. A hem or a
    shadow left by the thing has the same step all along. Strength is that step against the steps at other
    distances from the outline, and 1 or less is none. made: the pixels that no picture showed. Only a broad
    made part can end in a ledge, a narrow one ends in the waistband or the hem that is there."""
    solid = image[..., 3] >= 128
    front = np.asarray(front, bool)
    signed = cv.distanceTransform(_u8(~front), cv.DIST_L2, 5)-cv.distanceTransform(_u8(front), cv.DIST_L2, 5)
    room = _shrink(solid, 4*one)
    near = room & (np.abs(signed) <= 2*reach*one)
    empty = np.zeros_like(solid)
    if made is not None:
        broad = _shrink(made, reach*one)
        near &= _grow(broad, 2.5*reach*one) if broad.any() else broad
    if not near.any() or not front.any():
        return 0., empty
    lab = cv.GaussianBlur(_lab(image[..., :3]), (0, 0), 1.2*one)
    even = cv.GaussianBlur(signed, (0, 0), 3*one)
    gx, gy = cv.Sobel(even, cv.CV_32F, 1, 0, ksize=3), cv.Sobel(even, cv.CV_32F, 0, 1, ksize=3)
    size = np.maximum(np.hypot(gx, gy), 1e-6)
    step = np.dstack([(cv.Sobel(lab[..., k], cv.CV_32F, 1, 0, ksize=3)*gx+cv.Sobel(lab[..., k], cv.CV_32F, 0, 1, ksize=3)*gy)/size/8*one for k in range(3)])
    # Stretch by stretch along the outline: one straight run of it can carry a hem and the next none.
    along = near & (np.abs(signed) <= reach*one)
    sector = (np.round(np.arctan2(gy, gx)/(np.pi/2)).astype(int)) % 4
    strength, found = 0., empty
    bins = np.arange(-reach, reach+1, 2)
    pieces = []
    for side in range(4):
        count, parts = cv.connectedComponents(_u8(along & (sector == side)))
        pieces += [parts == index for index in range(1, count)]
    for piece in pieces:
        x, y, w, h = cv.boundingRect(_u8(piece))
        if max(w, h) < 30*one:
            continue
        inside = piece[y:y+h, x:x+w]
        at = np.digitize(signed[y:y+h, x:x+w][inside]/one, bins)
        steps = step[y:y+h, x:x+w][inside]
        number = np.bincount(at, minlength=len(bins)+1).astype(float)
        mean = np.stack([np.bincount(at, steps[:, k], minlength=len(bins)+1) for k in range(3)], axis=1)/np.maximum(number, 1)[:, None]
        usable = number >= .3*np.median(number[number > 0])
        if usable.sum() < 6:
            continue
        size = np.linalg.norm(mean-np.median(mean[usable], axis=0), axis=1)*usable
        usual = np.median(size[usable])
        top = int(size.argmax())
        value = float(size[top]/max(5*usual, .35))
        if value > 1:
            line = np.zeros_like(solid)
            line[y:y+h, x:x+w][inside] = np.abs(at-top) <= 1
            found = found | line
        strength = max(strength, value)
    return round(strength, 2), found


def whole(picture, seen, take, shape, front, one=None):
    """(BGRA picture of the whole garment, what was found): the first of `joins`."""
    return joins(picture, seen, take, shape, front, one)[0][1:]


def joins(picture, seen, take, shape, front, one=None):
    """Both ways to join, as (name, BGRA picture, what was found), the one that is taken when nobody looks first.

    `close` keeps all that is seen but the seam and the shade that the thing threw, `wide` lets all go that changed beside it.
    seen: the garment's own pixels in the picture. shape: the garment in the take.
    front: everything else of the figure that may lie before it."""
    seen, shape, front = (np.asarray(m, bool) for m in (seen, shape, front))
    one = one or item_profile.unit(seen | front)
    said = agrees(picture, seen, take, shape)
    lies = front & ~seen & _grow(seen | shape, 2*RIM*one)
    # The mark of the garment travels in the lowest step of the opacity, so it moves with the drawing.
    marked = Image.fromarray(np.dstack([take[..., ::-1], np.where(shape, 255, 254).astype(np.uint8)]))
    # The shade that the thing threw goes with it, on whatever it lies.
    cast = layer_paint.thrown_on_things(picture[..., ::-1], [take[..., ::-1]], [lies], [0], [front & ~lies]) & ~lies & ~front
    return [(name, *_joined(picture, seen, marked, lies, cast, connected, front, one, said)) for name, connected in (("close", False), ("wide", True))]


def _joined(picture, seen, marked, lies, cast, connected, front, one, said):
    joined, matched, share, found = draft_join.join(Image.fromarray(picture[..., ::-1]), marked, exclude=Image.fromarray(lies),
                                                  goes_too=Image.fromarray(cast) if cast.any() else None, follow_connected=connected)
    shape = np.asarray(matched)[..., 3] == 255
    drawn = np.asarray(share) < 128
    kept = seen & ~drawn
    body = kept | shape & (drawn | _grow(lies, RIM*one))
    # A hair between the two parts closes, true openings stay. Crumbs without a hold on the garment go.
    closed = cv.morphologyEx(_u8(body), cv.MORPH_CLOSE, item_profile.square(5, one)) > 0
    body |= closed & (shape | seen)
    count, pieces, stats, _ = cv.connectedComponentsWithStats(_u8(body), connectivity=8)
    if count > 1:
        size = stats[:, cv.CC_STAT_AREA]
        body &= ~((size < .02*size[1:].sum()) & (np.bincount(pieces[kept], minlength=count) == 0))[pieces]
    alpha = _smooth(body, kept)
    result = np.dstack([edge_colour(np.asarray(joined)[..., 2::-1].copy(), alpha/255., body), alpha])
    said = dict(said, **{k: found[k] for k in JOINED}, seen_pixels=int((body & kept).sum()), made_pixels=int((body & ~kept).sum()),
                stays=round(float(kept.sum()/max(1, seen.sum())), 3),
                follows_front=trace(result, body & ~kept, front, one))
    return result, said


def edge_colour(picture, alpha, solid):
    """The garment's own paint at its soft edge, where the picture shows it mixed with what lies beside it.

    alpha: 0 to 1. Beside means the nearest pixel that is no garment at all. Where no paint of
    the garment explains the mixture, the nearest full paint further in stands."""
    alpha = np.asarray(alpha, np.float32)
    mixed, outside, inside = (alpha > 0) & (alpha < 1), alpha <= 0, solid & (alpha >= 1)
    result = picture.copy()
    if not mixed.any() or not outside.any() or not inside.any():
        return result
    def nearest(where):
        _, at = cv.distanceTransformWithLabels(_u8(~where), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
        table = np.zeros((at.max()+1, 3), np.float32)
        table[at[where]] = picture[where]
        return table[at[mixed]]
    beside, full = nearest(outside), nearest(inside)
    own = front_colour(picture[mixed], alpha[mixed], beside)
    # A hard edge in the picture is not mixed at all, whatever alpha it gets here.
    hard = np.linalg.norm(picture[mixed]-full, axis=1) < .5*(1-alpha[mixed])*np.linalg.norm(beside-full, axis=1)
    own[hard] = picture[mixed][hard]
    # An edge has the paint of the cloth beside it, but for its folds. Far beyond that the mixture was no mixture.
    fits = ((own > -8) & (own < 263)).all(1) & (np.linalg.norm(own-full, axis=1) < np.linalg.norm(beside-full, axis=1)*.5+8)
    result[mixed] = np.clip(np.where(fits[:, None], own, full), 0, 255).round().astype(np.uint8)
    return result


def _smooth(body, own):
    """An even edge: soft by about a pixel, without steps, and never wider than the cloth."""
    soft = cv.GaussianBlur(body.astype(np.float32), (0, 0), 1.6)
    edge = np.clip((soft-.5)*3+.5, 0, 1)
    edge[_shrink(body, 3)] = 1.
    return (edge*255).round().astype(np.uint8)


def notes(said):
    """What a join says of itself, in words for the sheet."""
    out = [f"{1-said['stays']:.0%} of the seen cloth is drawn anew"] if said["stays"] < STAYS else []
    if not said["fits"]:
        out.append(f"the seam may show, lines are apart by {said['line_border_error_px']} px")
    if said["score"] < SAME:
        out.append(f"agrees little with what is seen ({said['score']})")
    if said.get("ledge", 0) > 1:
        out.append(f"an edge follows the outline of what lay there ({said['ledge']})")
    return out+said.get("notes", [])


def sheet(path, seen, drafts):
    """All drafts of one view side by side at 1:1 on magenta, what is seen first. drafts: (name, BGRA picture, notes)."""
    from PIL import ImageDraw, ImageFont
    told = [("seen", seen, []), *drafts]
    ys, xs = np.nonzero(np.any([d[1][..., 3] > 0 for d in told], axis=0))
    box = np.s_[max(0, ys.min()-8):ys.max()+9, max(0, xs.min()-8):xs.max()+9]
    height, width, font = seen[box].shape[0], max(260, seen[box].shape[1]), ImageFont.load_default(13)
    lines = [[name, *(part for note in found for part in textwrap.wrap(f"- {note}", width//7))] for name, _, found in told]
    page = Image.new("RGB", (len(told)*(width+8), height+8+17*max(map(len, lines))), "white")
    pen = ImageDraw.Draw(page)
    for i, (_, image, _) in enumerate(told):
        share = image[box][..., 3:]/255.
        page.paste(Image.fromarray((image[box][..., 2::-1]*share+np.array([255, 0, 255])*(1-share)).round().astype(np.uint8)), (i*(width+8), 0))
        for k, line in enumerate(lines[i]):
            pen.text((i*(width+8)+2, height+4+17*k), line, "black", font)
    page.save(path)

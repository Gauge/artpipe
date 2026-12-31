"""Ground seen through a loop, a bow or between two legs is no part of the thing: it becomes transparent."""
import cv2 as cv
import numpy as np


def clear(image, ground):
    """(picture, cleared pixels). ground: colour behind the drawing (BGR), or a picture of it.
    A patch goes when it has the ground's colour and the thing round it is much darker. Light things keep every
    patch, for on them ground and cloth cannot be told apart."""
    mask = image[:, :, 3] > 127
    colour = image[:, :, :3].astype("int16")
    light = colour.mean(2)
    like = mask & (np.abs(colour-np.asarray(ground, "int16")).max(2) <= 18)
    count, groups, stats, _ = cv.connectedComponentsWithStats(like.astype("uint8"), connectivity=8)
    out, gone = image.copy(), np.zeros_like(mask)
    least = max(8, round(2e-5*mask.size))
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < least:
            continue
        box = np.s_[max(0, y-9):y+h+9, max(0, x-9):x+w+9]
        one = (groups[box] == i).astype("uint8")
        grown = lambda r: cv.dilate(one, cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*r+1, 2*r+1))) > 0
        ring = mask[box] & grown(5) & ~grown(2)
        if ring.sum() < 12:
            continue
        inside, beside = np.median(light[box][one > 0]), np.median(light[box][ring])
        if (light[box][ring] < inside-80).mean() < .85:               # shine fades out, ground ends at an edge all round: .95 and more, shine .71 at most
            continue
        # The soft edge of the patch goes with it, the dark thing stays.
        gone[box] |= (one > 0) | grown(3) & mask[box] & (light[box] > beside+.4*(inside-beside))
    if (mask & ~gone & (light > np.mean(ground)-35)).sum() > .04*mask.sum():      # a pale shirt on pale ground
        return image, 0
    out[gone] = 0
    return out, int(gone.sum())


def ground_of(view):
    return np.median(np.r_[view[:, :12].reshape(-1, 3), view[:, -12:].reshape(-1, 3)], axis=0)


def has_white(views, labels):
    """Is white part of the thing? The sheet decides, for its ground is grey: near-white pixels inside the thing's own
    label there are buttons, rivets or a pattern. A sheet on white ground cannot tell, so white counts as the thing's."""
    told = False
    for view, label in zip(views, labels):
        if view is None or label is None or label.shape != view.shape[:2] or not label.any():
            continue
        paper = ground_of(view).min()
        if paper > 235:
            return True
        told = True
        inner = cv.erode(label.astype("uint8"), np.ones((3, 3), np.uint8)) > 0
        if (view.min(2)[inner] > max(205, paper+12)).sum() >= 3:
            return True
    return not told


def clear_files(out, sheet, label, metal=False):
    """All cut-outs of one thing. Drawings made alone stand on white, the ones on the figure on the sheet's ground.
    sheet(view), label(view): the sheet's picture and the thing's own place in it. metal: bare metal is as grey as that ground"""
    done, angles = [], ("000", "090", "180", "270")
    white = has_white([sheet(a) for a in angles], [label(a) for a in angles])
    for path in sorted([*out.glob("object_???.png"), *out.glob("_straight/???.png"), *out.glob("_large/???.png")]):
        image = cv.imread(str(path), -1)
        if image is None or image.ndim != 3 or image.shape[2] != 4:
            continue
        grounds = [] if white else [(255, 255, 255)]
        view = sheet(path.stem[-3:]) if path.name.startswith("object_") and not metal else None
        if view is not None and view.shape[:2] == image.shape[:2]:
            grounds.append(ground_of(view))
        total = 0
        for ground in grounds:
            image, n = clear(image, ground)
            total += n
        if total:
            cv.imwrite(str(path), image)
            done.append(f"View {path.stem[-3:]} had {total} pixels of ground inside the thing{'' if path.parent == out else ', drawn alone'}. They are transparent now.")
    return done

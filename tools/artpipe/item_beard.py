"""Three-view facial hair texture and cheek line in the sheet camera."""
import cv2 as cv
import numpy as np


def components(mask, limit):
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
    if n == 1:
        raise ValueError("No visible hair")
    return np.r_[False, stats[1:, 4] >= limit * stats[1:, 4].max()][labels]


def main_piece(image, label):
    """Hair without loose bits: what lies beside its own label on the dressed
    figure, and pieces that hang free and are small beside the main one."""
    mask = image[:, :, 3] >= 128
    if not mask.any():
        return image
    if label is not None and label.shape == mask.shape and (label & mask).sum() > .7*mask.sum():
        r = max(1, round(.0017*len(mask)))
        disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*r+1, 2*r+1))
        mask &= cv.dilate(label.astype("uint8"), disk) > 0
    out = image.copy()
    out[~components(mask, .05)] = 0
    return out


def pale_edge(image):
    """One pixel less where the edge is lighter than the hair beside it: that is ground."""
    mask = image[:, :, 3] >= 128
    inner = cv.erode(mask.astype("uint8"), np.ones((3, 3), np.uint8)) > 0
    core = cv.erode(mask.astype("uint8"), np.ones((5, 5), np.uint8)).astype("float32")
    light = cv.cvtColor(image[:, :, :3], cv.COLOR_BGR2GRAY).astype("float32")
    beside = cv.GaussianBlur(core, (0, 0), 3)
    hair = cv.GaussianBlur(light*core, (0, 0), 3)/np.maximum(beside, 1e-6)
    out = image.copy()
    out[mask & ~inner & (beside > .02) & (light > hair+20)] = 0
    return out


def extract(image, sheet):
    """Remove skin at the mouth and around the jaw before enlarging."""
    mask = image[:, :, 3] >= 128
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    if min(w, h) < 5:
        raise ValueError("No beard in the visible mask")
    # Keep a margin to learn the actual skin chroma beside this cheek.
    r = max(3, round(h*.07))
    rect = np.s_[max(0,y-r):y+h+r, max(0,x-r):x+w+r]
    mask = mask[rect]
    bgr = image[rect][:, :, :3]
    if sheet is not None:
        bgr = sheet[rect]
    lab = cv.cvtColor(bgr, cv.COLOR_BGR2Lab).astype('float32')
    ab = lab[:, :, 1:]
    distance = cv.distanceTransform(mask.astype("uint8"), cv.DIST_L2, 5)
    core = distance > distance.max()*.46
    hair = np.median(ab[core], axis=0)
    ring = (cv.dilate(mask.astype('uint8'), np.ones((2*r+1, 2*r+1), np.uint8)) > 0) & ~mask
    # Sample skin above the jaw. Avoid the collar and neutral ground below.
    ring[int(.65*len(ring)):] = False
    ring &= (lab[:, :, 1] > 131) & (lab[:, :, 0] > 60)
    if ring.sum() >= 5:
        skin = np.median(ab[ring], axis=0)
        axis = skin-hair
        if np.linalg.norm(axis) > 4:
            projection = (ab-hair) @ axis / (axis @ axis)
            mask &= projection < .53
    # A narrow strap of neck or a thin rim below the jaw is not a lock.
    radius = max(1, round(min(w, h)*.015))
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    mask = cv.morphologyEx(mask.astype('uint8'), cv.MORPH_OPEN, disk)
    mask = components(mask, .012)
    # Remove skin-coloured antialiasing without flattening strand luminance.
    edge = cv.distanceTransform(mask.astype('uint8'), cv.DIST_L2, 5) <= radius*2
    lab[edge, 1:] = hair
    result = np.zeros_like(image)
    patch = result[rect]
    patch[mask, :3] = cv.cvtColor(lab.astype('uint8'), cv.COLOR_Lab2BGR)[mask]
    patch[mask, 3] = 255
    return result


def texture(guide, drawn):
    """Keep stray faces, ears and invented mouth lines out of the strand pass."""
    alpha = guide[:, :, 3] >= 128
    drawn = cv.resize(drawn, (guide.shape[1], guide.shape[0]))
    grey = cv.cvtColor(drawn, cv.COLOR_BGR2GRAY).astype("float32")
    ink = grey < 225
    # A detached patch of hair sometimes prompts a complete face. Do not
    # transfer even the high frequencies of such a picture onto the cheek.
    used = bool(ink.any() and (ink & ~alpha).sum() < .08*ink.sum()
                and (ink & alpha).sum() > .55*alpha.sum())
    if not used:
        grey = cv.cvtColor(guide[:, :, :3], cv.COLOR_BGR2GRAY).astype("float32")
    fine = grey - cv.GaussianBlur(grey, (0, 0), 2 if used else 5)
    if used:
        fine[~ink] = 0
    inside = cv.distanceTransform(alpha.astype("uint8"), cv.DIST_L2, 5)
    delta = np.clip(fine, -10, 10) * np.clip((inside-4)/12, 0, 1)
    result = guide.copy()
    result[:, :, :3] = np.clip(guide[:, :, :3] + delta[:, :, None], 0, 255)
    return result, used


def repair(pieces):
    """Replace cast shadow along the jaw and join a broken moustache in profile."""
    front = pieces["000"][:, :, 3] >= 128
    # Only bridge a profile joint when the moustache belongs to the cheek
    # in front. Leave the larger opening between the lips untouched.
    x, y, w, h = cv.boundingRect(front.astype('uint8'))
    connected = front[y + h//2:y + 3*h//4, x + w//4:x + 3*w//4].any()
    for angle, image in pieces.items():
        mask = image[:, :, 3] >= 128
        x, y, w, h = cv.boundingRect(mask.astype('uint8'))
        view = image[y:y+h, x:x+w]
        alpha = mask[y:y+h, x:x+w]
        if connected and angle != "000":
            radius = max(2, round(h*.035))
            disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
            closed = cv.morphologyEx(alpha.astype('uint8'), cv.MORPH_CLOSE, disk,
                                     borderType=cv.BORDER_CONSTANT, borderValue=0)
            # Repair only near the profile's mouth, not the lower lip.
            i, j = np.indices(alpha.shape)
            zone = (j < .32*w if angle == "090" else j > .68*w) & (i > .40*h) & (i < .69*h)
            add = zone & (closed > 0) & ~alpha
            if add.any():
                from scipy.ndimage import distance_transform_edt
                nearest = distance_transform_edt(~alpha, return_distances=False, return_indices=True)
                view[add] = view[tuple(nearest[:, add])]
                alpha[add] = True
        grey = cv.cvtColor(view[:, :, :3], cv.COLOR_BGR2GRAY)
        bottom = h-1-alpha[::-1].argmax(0)
        limit = .62 * np.median(grey[alpha])
        for col, end in enumerate(bottom):
            if end < .56*h:
                continue
            start = end
            while start >= 0 and end-start < .12*h and alpha[start, col] and grey[start, col] < limit:
                start -= 1
            if start < end and start >= 0 and alpha[start, col]:
                for dest in range(start+1, end+1):
                    src = max(0, start-(dest-start-1))
                    view[dest, col] = view[src if alpha[src, col] else start, col]

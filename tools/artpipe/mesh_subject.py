"""Prepares the picture a shape model sees: the subject alone, clean and large. Writes it as subject.png."""
import numpy as np

SIDE = 1024
SOFT = 0.05              # alpha below this is haze
SPECK = 0.0005           # pieces smaller than this share of the subject are dirt
STRONG = 0.10            # Oklab distance from which a pixel is clearly not ground
HATCH = 0.0065           # reach of the softening, share of the subject: wider than ink lines, finer than parts
REACH = 0.01             # a missing part must come this close to the subject, share of the side


def graph(job, source):
    """ComfyUI pass that returns the picture with the model's mask as alpha."""
    import cutout
    nodes = {}

    def node(kind, **inputs):
        key = str(len(nodes) + 1)
        nodes[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    image = node("LoadImage", image=str(source))
    node("SaveImage", images=cutout.comfy_matte(node, image), filename_prefix="artpipe/subject")
    return nodes


def _all_ground(solid, far):
    """True when the outline of the mask runs through ground nearly everywhere: paper was cut out, not the thing."""
    from scipy import ndimage
    rim = solid & ~ndimage.binary_erosion(solid, iterations=4) & ndimage.binary_erosion(solid, iterations=2)
    return bool(rim.any()) and float((far[rim] < 0.05).mean()) > 0.8


def _ground(rgb):
    """Distance to an even ground in Oklab and how much lighter each pixel is. (None, None) without one."""
    from checks import figure
    lab = figure._srgb_to_oklab(rgb)
    ring = figure._border_ring(lab)
    centre = np.median(ring, axis=0)
    if np.percentile(np.linalg.norm(ring - centre, axis=1), 95) > 0.05:
        return None, None
    return np.linalg.norm((lab - centre) * [1, 1.5, 1.5], axis=2), lab[..., 0] - centre[0]


def clean(rgb, alpha, *, strict=False):
    """(alpha, notes): without haze and dirt, with thin parts the model left out.

    `strict` also takes out even ground inside the mask. It can eat a light thing on a light ground,
    so it is for a second try after a plate was found."""
    from checks import figure
    from scipy import ndimage
    alpha = np.where(alpha < SOFT, 0, alpha).astype(np.float32)
    notes = {}
    solid = alpha > 0.5
    if not solid.any():
        return alpha, {"empty": True}
    far, lighter = _ground(rgb)
    if far is not None:
        if strict and _all_ground(solid, far):
            # Ground inside the mask that is open to the outside: a slab of paper kept with the subject.
            slab = figure._border_flood((far < 0.03) | ~solid) & solid
            slab = ndimage.binary_opening(slab, iterations=3)
            if slab.sum() > 0.02 * solid.sum():
                keep = flat(rgb)
                alpha = np.where(slab, 0, alpha) if keep is None else np.minimum(alpha, keep)
                notes["ground_removed"] = round(1 - float((alpha > 0.5).sum() / solid.sum()), 3)
                solid = alpha > 0.5
        # Cords, strings and tips: thin and joined to the subject. Only parts that are lighter than
        # the ground in good measure, since a dark one cannot be told from a cast shadow.
        missing = (far > STRONG) & ~ndimage.binary_dilation(solid, iterations=3)
        labels, count = ndimage.label(missing, np.ones((3, 3)))
        near = ndimage.binary_dilation(solid, iterations=3 + max(1, round(REACH * max(solid.shape))))
        added = np.zeros_like(solid)
        areas = np.bincount(labels.ravel(), minlength=count + 1)
        boxes = ndimage.find_objects(labels)
        for index in range(1, count + 1):
            area = areas[index]
            if not SPECK * solid.sum() <= area <= 0.25 * solid.sum():
                continue
            box = boxes[index - 1]
            part = labels[box] == index
            thick = ndimage.distance_transform_edt(np.pad(part, 1)).max()
            bright = (lighter[box][part] > STRONG / 2).mean() > 0.3
            if bright and thick ** 2 * 8 <= area and (part & near[box]).any():
                added[box] |= part
        if added.any():
            added = ndimage.binary_dilation(added, iterations=3) & (far > 0.05)
            alpha[added] = np.maximum(alpha[added], 1)
            notes["thin_parts_added"] = round(float(added.sum() / solid.sum()), 3)
    labels, count = ndimage.label(alpha > SOFT, np.ones((3, 3)))
    if count > 1:
        areas = np.bincount(labels.ravel(), minlength=count + 1)
        areas[0] = 0
        small = areas < SPECK * areas.sum()
        alpha[small[labels] & (labels > 0)] = 0
    return alpha, notes


def flat(rgb):
    """A second opinion for an even ground: everything that is not ground. None when the ground is not even."""
    from checks import figure
    mask, ground = figure.foreground(rgb)
    if mask is None or ground is None or not 0.005 < mask.mean() < 0.9:
        return None
    return mask.astype(np.float32)


def write(path, rgb, alpha, *, soften=False):
    """The subject with the cleaned mask as transparency. Returns its share of the picture.

    The first picture keeps its own pixels: ComfyUI crops and enlarges it.
    `soften` turns hatching and grain into tone and crops here. The shape model takes strong ink lines
    for a drawing on paper and builds the sheet."""
    from PIL import Image
    import cutout
    ys, xs = np.nonzero(alpha > 0.5)
    side = int(max(np.ptp(ys), np.ptp(xs)) + 1)
    share = round(side / max(alpha.shape), 3)
    if not soften:
        Image.fromarray(np.dstack([rgb, np.rint(alpha * 255).astype(np.uint8)]), "RGBA").save(path)
        return share
    import cv2
    rgb = cutout.unmix_foreground(rgb, alpha)
    top, left = (int(round((v.min() + v.max() + 1 - side) / 2)) for v in (ys, xs))
    pre = np.dstack([rgb / 255.0 * alpha[..., None], alpha])
    blurred = cv2.GaussianBlur(pre.astype(np.float32), (0, 0), HATCH * side)
    pre = np.dstack([blurred[..., :3] / np.maximum(blurred[..., 3:], 1e-4) * alpha[..., None], alpha])
    out = np.zeros((side, side, 4), np.float32)
    y0, x0 = max(0, top), max(0, left)
    part = pre[y0:top + side, x0:left + side]
    out[y0 - top:y0 - top + part.shape[0], x0 - left:x0 - left + part.shape[1]] = part
    planes = [np.asarray(Image.fromarray(out[..., i]).resize((SIDE, SIDE), Image.Resampling.LANCZOS)) for i in range(4)]
    a = np.clip(planes[3], 0, 1)
    colour = np.clip(np.dstack(planes[:3]) / np.maximum(a, 1 / 255)[..., None], 0, 1)
    colour[a < 1 / 255] = 0
    Image.fromarray(np.rint(np.dstack([colour, a]) * 255).astype(np.uint8), "RGBA").save(path)
    return share

"""Fixed visibility and detection gates for the cast-shadow keys."""

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

LUMA = np.array([.2126, .7152, .0722])
CONTRAST_LIMIT = 1.0
TEXTURE_FLOOR = 8.0  # sRGB luma code values at 8 bits
MIN_VISIBLE = 32
ALPHA_SHARE = .25
MIN_IOU = .5
MAX_FALSE_SHARE = .5


def keys(layers, source):
    """Measure each visible cast against the scene with just that cast removed."""
    source = np.asarray(source)[..., :3] @ LUMA
    visible = layers.visible_masks()
    measurements, masks = [], []
    for shadow in layers.ordered():
        if shadow.role != "shadow":
            continue
        clean = layers.copy()
        clean.layers = [l for l in clean.layers if l.name != shadow.name]
        lit = clean.composite()[..., :3] @ LUMA
        mask = (shadow.alpha >= max(1, np.ceil(shadow.alpha.max() * ALPHA_SHARE))) & (visible[shadow.name] >= .01)
        # Keep shadow pixels only where at least half the overlying coverage transmits to the receiver.
        relative_alpha = shadow.alpha.astype(float) / 255 * shadow.opacity
        mask &= visible[shadow.name] >= relative_alpha * .5
        # Local texture is measured on the same receiver without this effect.
        avg = ndimage.gaussian_filter(lit, 4)
        noise = np.sqrt(np.maximum(ndimage.gaussian_filter(lit * lit, 4) - avg * avg, 0))
        delta = np.maximum(lit - source, 0)
        contrast = delta[mask] / np.maximum(noise[mask], TEXTURE_FLOOR)
        q75 = float(np.quantile(contrast, .75)) if contrast.size else 0.0
        count = int(np.count_nonzero(contrast >= CONTRAST_LIMIT))
        measurements.append({
            "name": shadow.name, "caster": shadow.source.get("caster"), "pixels": int(mask.sum()),
            "contrast_q75": round(q75, 4), "delta_y_q75": round(float(np.quantile(delta[mask], .75)), 3) if mask.any() else 0,
            "texture_median": round(float(np.median(noise[mask])), 3) if mask.any() else 0,
            "above_limit_pixels": count, "required": q75 >= CONTRAST_LIMIT and count >= MIN_VISIBLE,
        })
        masks.append(mask)
    return measurements, masks


def gate(key_masks, required, proposals, *, key_owners=None, proposal_owners=None):
    """Grade union separately from one-to-one caster recovery; ignore optional faint area."""
    if not key_masks:
        raise ValueError("these keys must contain at least one annotated cast")
    shape = key_masks[0].shape
    empty = np.zeros(shape, dtype=bool)
    truth = [m for m, need in zip(key_masks, required, strict=True) if need]
    optional = [m for m, need in zip(key_masks, required, strict=True) if not need]
    expected = np.logical_or.reduce(truth, axis=0) if truth else empty
    ignore = (np.logical_or.reduce(optional, axis=0) & ~expected) if optional else empty
    clipped = [np.asarray(p, dtype=bool) & ~ignore for p in proposals]
    found = [p for p in clipped if p.any()]
    actual = np.logical_or.reduce(found, axis=0) if found else empty
    if not truth:
        return {"status": "too_faint_to_require", "union": None, "per_caster": None,
                "false_pixels": int(actual.sum()), "required_casters": 0, "faint_casters": len(optional)}
    tp = int((expected & actual).sum())
    false = int((actual & ~expected).sum())
    area = int(expected.sum())
    iou = tp / max(1, area + false)
    pair = np.zeros((len(truth), len(found)))
    for i, key in enumerate(truth):
        for j, pred in enumerate(found):
            extra = int((pred & ~key).sum())
            if extra <= MAX_FALSE_SHARE * key.sum():
                pair[i, j] = int((pred & key).sum()) / max(1, int(key.sum()) + extra)
    match = linear_sum_assignment(-pair) if pair.size else ([], [])
    matched = pair[match]
    per_caster = bool(len(truth) == len(found) and np.all(matched >= MIN_IOU))
    ownership = None
    if key_owners is not None and proposal_owners is not None:
        key_ids = [name for name, keep in zip(key_owners, required, strict=True) if keep]
        predicted_ids = [name for name, mask in zip(proposal_owners, clipped, strict=True) if mask.any()]
        if all(name is not None for name in key_ids):
            ownership = per_caster and all(key_ids[i] == predicted_ids[j] for i, j in zip(*match, strict=True))
    return {
        "status": "required", "union": iou >= MIN_IOU and false <= MAX_FALSE_SHARE * area,
        "union_iou": round(iou, 5), "false_pixels": false, "false_share": round(false / area, 5),
        "per_caster": per_caster, "ownership": ownership,
        "required_casters": len(truth), "faint_casters": len(optional), "predicted_instances": len(found),
    }


def from_case(root, case):
    import layerset

    layers = layerset.load(root / case["files"]["layerset"])
    with Image.open(root / case["image"]) as image:
        source = np.asarray(image.convert("RGBA"))
    measurements, masks = keys(layers, source)
    return layers, source, measurements, masks

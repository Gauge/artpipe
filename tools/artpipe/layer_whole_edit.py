"""Quarter-based SAM 3 particle detection for falling leaves and petals."""

from __future__ import annotations

import numpy as np


def quarters(shape):
    """Four overlapping quadrants, with 12% overlap on each interior side."""
    h, w = shape
    return [(x0, y0, x1, y1) for y0, y1 in ((0, round(h * .56)), (round(h * .44), h))
            for x0, x1 in ((0, round(w * .56)), (round(w * .44), w))]


def prepare_quarters(source, dest):
    """Write the four doubled crops for separate SAM 3 instance detection."""
    from pathlib import Path
    from PIL import Image, ImageOps

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image)
        for name, box in zip(("tl", "tr", "bl", "br"), quarters(image.size[::-1]), strict=True):
            crop = image.crop(box)
            path = dest / f"{name}.png"
            crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS).save(path)
            paths.append(path)
    return paths


def stitch_quarters(shape, masks):
    """Map enlarged SAM masks back to the source and union duplicate hits."""
    from PIL import Image

    out = np.zeros(shape, np.uint8)
    for (x0, y0, x1, y1), mask in zip(quarters(shape), masks, strict=True):
        rescaled = np.asarray(Image.fromarray(mask).resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR))
        area = out[y0:y1, x0:x1]
        np.maximum(area, rescaled, out=area)
    return out


def find_particles(source, dest, phrases):
    """Find discrete particles in four views under one SAM 3 lease."""
    import os
    from PIL import Image
    import segment

    vocabulary = [{"id": "particles", "phrases": phrases, "expand_phrases": False}]
    entries = [{"image": str(path), "out": str(dest / path.stem), "vocabulary": vocabulary}
               for path in prepare_quarters(source, dest / "crops")]
    docs = segment.segment_batch(entries, engine="sam3", device="cuda", mask_mode="soft",
                                 overlap="allow", clip_foreground="none", instances=True,
                                 priority=int(os.environ.get("ARTPIPE_GPU_PRIORITY", segment.DEFAULT_PRIORITY)))
    masks = []
    counts = []
    for entry, doc in zip(entries, docs, strict=True):
        row = next((row for row in doc["parts"] if row["name"] == "particles"), {})
        counts.append(len(row.get("instances", [])))
        path = row.get("mask")
        with Image.open(os.path.join(entry["out"], path) if path else entry["image"]) as image:
            masks.append(np.asarray(image.convert("L")) if path else np.zeros(image.size[::-1], np.uint8))
    return masks, counts


def particles(source, masks, *, dense=False):
    """Separate discrete quarter detections. Dense precipitation is unresolved."""
    import layerset
    from layer_shadow_plate import falling, split_normal

    h, w = source.shape[:2]
    stack = layerset.LayerSet(w, h)
    stack.add("ground", source.copy(), role="background")
    if dense:
        return stack, {"status": "not done", "issues": ["dense_precipitation"]}
    union = stitch_quarters((h, w), masks) >= 128
    if not union.any() or union.mean() > .5:
        return stack, {"status": "not done", "issues": ["particle_support_unusable"]}
    plate, support = falling(source, proposal=union)
    facts, missing = split_normal(stack, source, plate, [{"name": "particles", "role": "effect", "mask": support}])
    return stack, {"status": "separated" if facts else "not done",
                   "issues": [row["reason"] for row in missing]}

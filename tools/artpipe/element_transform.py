"""Deterministic element moves on `edit`: lift a masked element (from the input or another image),
scale, mirror, rotate or place it in a target box, fill the uncovered pixels, and write a seam band
mask so a later low-denoise masked repair can blend the joins. Everything here runs on the CPU."""

import json

KEYS = {"name", "mask", "from", "from_mask", "box", "scale", "offset", "anchor", "mirror", "rotate", "blend"}
BLENDS = ("alpha", "poisson")
FILLS = ("telea", "none")
EVIDENCE = {"seam.png": "image", "moved.png": "image", "transform.json": "json"}


def _number(v):
    return type(v) in (int, float) and not isinstance(v, bool)


def validate(job):
    if "transform" not in job:
        return
    allowed = {"kind", "id", "seed", "input", "protect", "transform", "fill", "seam_width"}
    if unknown := job.keys() - allowed:
        raise ValueError(f"transform is a CPU edit. Remove {sorted(unknown)} and chain a masked repair to blend")
    entries = job["transform"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("transform needs a nonempty list of named element moves")
    names = set()
    for item in entries:
        if not isinstance(item, dict) or "name" not in item or item.keys() - KEYS:
            raise ValueError(f"each transform takes name and some of {sorted(KEYS - {'name'})}")
        if not isinstance(item["name"], str) or not item["name"].strip() or item["name"] in names:
            raise ValueError("use distinct nonempty transform names")
        names.add(item["name"])
        if "from" in item and "from_mask" not in item:
            raise ValueError("from needs from_mask, the element in that image")
        if "from" not in item and "mask" not in item:
            raise ValueError("transform needs mask (element in the input) or from and from_mask")
        if "box" in item and {"scale", "offset", "anchor"} & item.keys():
            raise ValueError("box places the element by itself. Use scale, offset and anchor instead of box")
        if "box" in item and not (isinstance(item["box"], list) and len(item["box"]) == 4
                                  and all(type(v) is int for v in item["box"])
                                  and item["box"][2] > item["box"][0] and item["box"][3] > item["box"][1]):
            raise ValueError("box is [x0, y0, x1, y1] in input pixels")
        scale = item.get("scale", 1)
        scale = scale if isinstance(scale, list) else [scale, scale]
        if len(scale) != 2 or not all(_number(v) and 0.05 <= v <= 20 for v in scale):
            raise ValueError("scale is a number or [x, y] from 0.05 to 20")
        for key in ("offset", "anchor"):
            if key in item and not (isinstance(item[key], list) and len(item[key]) == 2
                                    and all(_number(v) for v in item[key])):
                raise ValueError(f"{key} is [x, y] in pixels")
        if item.get("blend", "alpha") not in BLENDS:
            raise ValueError(f"blend is one of {BLENDS}")
        if type(item.get("mirror", False)) is not bool or not _number(item.get("rotate", 0)):
            raise ValueError("mirror is boolean and rotate is degrees")
    if job.get("fill", "telea") not in FILLS:
        raise ValueError(f"fill is one of {FILLS}")
    if type(job.get("seam_width", 6)) is not int or not 1 <= job.get("seam_width", 6) <= 64:
        raise ValueError("seam_width is 1 to 64 pixels")


def _lift(item, source, resolve):
    """Return the element as RGBA (alpha = its mask) in its own image's coordinates."""
    from PIL import Image

    if "from" in item:
        with Image.open(resolve(item["from"])) as im:
            image = im.convert("RGBA")
        key = "from_mask"
    else:
        image, key = source, "mask"
    with Image.open(resolve(item[key])) as m:
        mask = m.convert("L")
    if mask.size != image.size or mask.getbbox() is None:
        raise ValueError(f"{key} must match its image and select the element")
    layer = image.copy()
    layer.putalpha(Image.composite(image.getchannel("A"), Image.new("L", image.size), mask))
    return layer, mask


def _matrix(item, bbox):
    """Forward affine (2x3) from element image coordinates to input coordinates (continuous: pixel
    (i, j) covers [i, i+1) x [j, j+1), as in the transform block)."""
    import numpy as np

    x0, y0, x1, y1 = bbox
    if "box" in item:
        bx0, by0, bx1, by1 = item["box"]
        sx, sy = (bx1 - bx0) / (x1 - x0), (by1 - by0) / (y1 - y0)
        anchor, target = ((x0 + x1) / 2, (y0 + y1) / 2), ((bx0 + bx1) / 2, (by0 + by1) / 2)
    else:
        scale = item.get("scale", 1)
        sx, sy = scale if isinstance(scale, list) else (scale, scale)
        anchor = item.get("anchor", ((x0 + x1) / 2, (y0 + y1) / 2))
        dx, dy = item.get("offset", (0, 0))
        target = (anchor[0] + dx, anchor[1] + dy)
    if item.get("mirror"):
        sx = -sx
    t = np.radians(item.get("rotate", 0))
    c, s = np.cos(t), np.sin(t)
    a = np.array([[c * sx, -s * sy], [s * sx, c * sy]])
    b = np.array(target) - a @ np.array(anchor)
    return np.hstack([a, b[:, None]])


def run(job, dest, resolve):
    import cv2
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    import pixel_edits
    import transform

    with Image.open(resolve(job["input"])) as im:
        source = im.convert("RGBA")
    w, h = source.size
    canvas = np.asarray(source).copy()
    vacated = np.zeros((h, w), bool)
    placed = np.zeros((h, w), np.float32)
    layers, records = [], []
    for item in job["transform"]:
        layer, mask = _lift(item, source, resolve)
        if "from" not in item:
            vacated |= np.asarray(mask) > 0
        m = _matrix(item, mask.getbbox())
        # Continuous coordinates (bbox edges), premultiplied alpha: the element's old surroundings
        # never bleed into its moved edge, and scaled or rotated moves carry no half-pixel shift.
        warped = transform.warp(transform.Raster(np.asarray(layer), "RGBA"), [*m.tolist(), [0, 0, 1]], (w, h),
                                filter="lanczos4", fill="transparent")[0].px
        layers.append((warped, item.get("blend", "alpha")))
        placed = np.maximum(placed, warped[..., 3] / 255)
        records.append({"name": item["name"], "matrix": np.round(m, 5).tolist()})
    hole = vacated & (placed < 0.5)
    if job.get("fill", "telea") == "telea" and hole.any():
        grown = ndimage.binary_dilation(hole, iterations=2) & ~(placed >= 0.5)
        rgb = cv2.inpaint(np.ascontiguousarray(canvas[..., :3]), grown.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
        canvas[..., :3] = np.where(grown[..., None], rgb, canvas[..., :3])
    for warped, blend in layers:
        a = warped[..., 3:4].astype(np.float32) / 255
        inside = warped[..., 3] > 127
        if blend == "poisson" and inside.any():
            # Gradient-domain placement: keep the element's gradients, match its border to the canvas.
            ys, xs = np.nonzero(inside)
            y0, y1, x0, x1 = max(ys.min() - 2, 1), min(ys.max() + 3, h - 1), max(xs.min() - 2, 1), min(xs.max() + 3, w - 1)
            m8 = np.zeros((y1 - y0, x1 - x0), np.uint8)
            m8[inside[y0:y1, x0:x1]] = 255
            region = np.ascontiguousarray(canvas[y0:y1, x0:x1, :3])
            # Continue the element's own edge pixels outward so its border step is not copied in.
            near = ndimage.distance_transform_edt(~inside[y0:y1, x0:x1], return_distances=False, return_indices=True)
            src = np.ascontiguousarray(warped[y0:y1, x0:x1, :3][near[0], near[1]])
            pad = lambda im: cv2.copyMakeBorder(im, 1, 1, 1, 1, cv2.BORDER_REFLECT)  # noqa: E731
            bx, by, bw, bh = cv2.boundingRect(pad(m8))
            out = cv2.seamlessClone(pad(src), pad(region), pad(m8), (bx + bw // 2, by + bh // 2),
                                    cv2.NORMAL_CLONE)[1:-1, 1:-1]
            canvas[y0:y1, x0:x1, :3] = np.where(m8[..., None] > 0, out, region)
            continue
        canvas[..., :3] = (warped[..., :3] * a + canvas[..., :3] * (1 - a)).round().astype(np.uint8)
    fresh = Image.fromarray(canvas, "RGBA")
    changed = vacated | (placed > 0)
    select = Image.fromarray((ndimage.binary_dilation(changed, iterations=job.get("seam_width", 6)) * 255).astype(np.uint8))
    if "protect" in job:
        with Image.open(resolve(job["protect"])) as p:
            keep = p.convert("L")
        if keep.size != source.size:
            raise ValueError("protect must match the input")
        select = Image.fromarray((np.asarray(select) * (255 - np.asarray(keep, dtype=np.uint16)) // 255).astype(np.uint8))
    Image.fromarray(canvas, "RGBA").save(dest / "moved.png")
    # The seam band straddles every boundary of what moved or was filled.
    # Image borders are not seams: erode with the outside counted as inside.
    edge = changed ^ ndimage.binary_erosion(changed, iterations=1, border_value=1)
    for warped, _ in layers:
        alpha = warped[..., 3] > 127
        edge |= alpha ^ ndimage.binary_erosion(alpha, iterations=1, border_value=1)
    band = ndimage.binary_dilation(edge, iterations=job.get("seam_width", 6)) & (np.asarray(select) > 0)
    Image.fromarray((band * 255).astype(np.uint8)).save(dest / "seam.png")
    (dest / "transform.json").write_text(json.dumps(
        {"entries": records, "vacated_pixels": int(vacated.sum()), "filled_pixels": int(hole.sum()),
         "seam_pixels": int(band.sum()), "fill": job.get("fill", "telea")}, indent=2) + "\n")
    return pixel_edits.finish(dest, source, fresh, select, "edited.png", [e["name"] for e in job["transform"]])

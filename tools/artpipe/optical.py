"""Fit the visible foreground into a shared box at each delivery size."""
import json


def boxes(step):
    for entry in step.get("optical_sizes", []):
        yield {"size": entry} if type(entry) is int else entry


def validate(step):
    assets = step.get("optical_inputs", [])
    if not isinstance(assets, list) or any(not isinstance(p, str) or not p for p in assets):
        raise ValueError("optical_inputs must list images")
    if "optical_sizes" not in step and not assets:
        return
    if not isinstance(step.get("optical_sizes"), list) or not step["optical_sizes"]:
        raise ValueError("optical_sizes needs a list of sizes or objects")
    seen = set()
    for box in boxes(step):
        if not isinstance(box, dict) or set(box) - {"size", "inset", "offset", "foreground", "background", "mask"}:
            raise ValueError("expected optical size, inset, offset, foreground, background or mask")
        n, inset, offset = box.get("size"), box.get("inset", 0), box.get("offset", [0, 0])
        if type(n) is not int or not 4 <= n <= 2048 or n in seen:
            raise ValueError("optical sizes must be unique integers in 4..2048")
        seen.add(n)
        if type(inset) is not int or not 0 <= 2*inset < n:
            raise ValueError("optical inset must leave visible pixels")
        if not isinstance(offset, list) or len(offset) != 2 or any(type(v) is not int or abs(v) >= n for v in offset):
            raise ValueError("optical offset requires two integer pixel shifts smaller than size")
        for role in ("foreground", "background", "mask"):
            if role in box and (type(box[role]) is not int or not 1 <= box[role] <= len(assets)):
                raise ValueError(f"{role} must reference optical_inputs starting at 1")


def outputs(step):
    if "optical_sizes" not in step:
        return {}
    files = {"optical": "directory", "optical/metrics.json": "metadata"}
    for box in boxes(step):
        for layer in ("icon", "foreground", "background"):
            files[f"optical/{box['size']}-{layer}.png"] = "image"
        if "mask" in box:
            files[f"optical/{box['size']}-mask.png"] = "image"
    return files


def companions(step):
    return {k: dict(type=v, deliver=v == "directory") for k, v in outputs(step).items()}


def holes(mask):
    import numpy as np
    from scipy import ndimage
    return ndimage.label(~np.pad(mask, 1))[1] - 1


def measure(image, original):
    import numpy as np
    from scipy import ndimage

    alpha = np.asarray(image.getchannel("A"))
    mask = alpha >= 128
    count = holes(mask)
    # Centres of locally maximal inscribed discs, including thin ends.
    distance = ndimage.distance_transform_edt(np.pad(mask, 1))
    peaks = distance[(distance > 0) & (distance == ndimage.maximum_filter(distance, 3))]
    stroke = float(2 * peaks.min() - 1) if peaks.size else 0
    drift = None
    if alpha.any():
        drift = [float(v + .5 - image.width/2) for v in ndimage.center_of_mass(alpha)[::-1]]
    return dict(holes=count, lost_holes=max(0, original-count), minimum_stroke_px=stroke,
                anchor_drift_px=drift, bounds=image.getbbox())


def export(step, source, dest, resolve):
    from PIL import Image, ImageChops, ImageOps
    import numpy as np

    import transform

    folder = dest / "optical"
    folder.mkdir(exist_ok=True)
    rows = []

    def load(index):
        with Image.open(resolve(step["optical_inputs"][index-1])) as im:
            return ImageOps.exif_transpose(im).convert("RGBA")

    def mass(image):
        return int(np.asarray(image.getchannel("A")).sum())

    for box in boxes(step):
        n = box["size"]
        dx, dy = box.get("offset", (0, 0))
        bound = n - 2 * box.get("inset", 0)
        art = load(box["foreground"]) if "foreground" in box else source
        if not art.getbbox():
            raise ValueError("optical foreground is empty")
        raster = transform.Raster(np.asarray(art), "RGBA")
        crop = transform.window(raster, transform.content_box(raster))
        before = holes(crop.px[..., 3] >= 128)
        w, h = [max(1, round(v*bound/max(crop.size))) for v in crop.size]
        patch = transform.resize(crop, (w, h), filter="lanczos")[0]
        # Centred in the n x n box (leftover pixel right and down), then shifted by the offset.
        empty = transform.Raster(np.zeros((n, n, 4), np.uint8), "RGBA")
        fg = transform.to_pil(transform.paste(empty, patch, ((n-w)//2 + dx, (n-h)//2 + dy), "replace"))
        patch = transform.to_pil(patch)
        bg = Image.new("RGBA", fg.size)
        if "background" in box:
            bg = load(box["background"]).resize(fg.size, Image.Resampling.LANCZOS)
        clipped = mass(patch) - mass(fg)
        foreground = fg.copy()
        combined = Image.alpha_composite(bg, fg)
        lost = 0
        if "mask" in box:
            mask = load(box["mask"])
            mask = mask.getchannel("A") if mask.getextrema()[3][0] < 255 else mask.convert("L")
            mask = mask.resize(fg.size, Image.Resampling.LANCZOS)
            mask.save(folder / f"{n}-mask.png")
            old = mass(fg)
            for image in (combined, fg):
                image.putalpha(ImageChops.multiply(image.getchannel("A"), mask))
            lost = old - mass(fg)
        for layer, image in (("icon", combined), ("background", bg), ("foreground", foreground)):
            image.save(folder / f"{n}-{layer}.png")
        rows.append(dict(**box, source_holes=before, canvas_clipped_px=clipped/255,
                         mask_clipped_px=lost/255, **measure(fg, before)))
    (folder / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False))

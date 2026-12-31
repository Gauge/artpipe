"""Portable layers with socket placement, resolved looks and RGB tint weights."""
import json
import numpy as np
from PIL import Image, ImageColor, ImageDraw

import asset25d
import sprites
from .plan import stack


LUMA = np.float32([.299, .587, .114])


def middle(image, mask):
    """Median brightness of the pixels that take a palette colour, 1 to 254. They get exactly that colour."""
    rgba = np.asarray(image.convert("RGBA"), np.float32)
    here = (np.asarray(mask).max(axis=-1) >= 128) & (rgba[..., 3] >= 128)
    if not here.any():
        here = np.asarray(mask).max(axis=-1) > 0
    return float(np.clip(np.median(rgba[here][:, :3] @ LUMA), 1, 254)) if here.any() else 127.


def tint(image, mask, colors, light=None):
    """Mix the palette in by the mask. Pixels darker or brighter than `light` stay so: folds, seams, highlights."""
    light = middle(image, mask) if light is None else light
    rgba = np.asarray(image.convert("RGBA"), np.float32)
    colors = np.float32(colors)
    weights = np.asarray(mask, np.float32)[..., :len(colors)] / 255
    total = weights.sum(axis=-1, keepdims=True)
    paint = weights @ colors / np.maximum(total, 1e-6)
    y = (rgba[..., :3] @ LUMA)[..., None]
    shaded = np.where(y <= light, paint * y / light, paint + (255 - paint) * (y - light) / (255 - light))
    total = np.minimum(total, 1)
    rgb = rgba[..., :3] * (1 - total) + shaded * total
    return Image.fromarray(np.dstack((np.rint(rgb), rgba[..., 3])).clip(0, 255).astype("uint8"))


def run(step, dest, resolve, render):
    record = {k: step[k] for k in ("size", "sockets", "order", "palettes")}
    record.update(items={}, looks={}, tables={})
    (dest / "layers").mkdir()
    (dest / "previews").mkdir()
    images, masks, palettes = {}, {}, {}
    for name, values in step["palettes"].items():
        (dest / "palettes").mkdir(exist_ok=True)
        palettes[name] = [ImageColor.getrgb(c) for c in values]
        leaf = f"palettes/{name}.png"
        Image.fromarray(np.uint8([palettes[name]])).save(dest / leaf)
        record["tables"][name] = leaf
    for name, spec in step["items"].items():
        image = images[name] = sprites._read(resolve(step["images"][spec["image"]]))
        item = record["items"][name] = dict(spec, image=f"layers/{name}.png")
        item.setdefault("anchor", [0, 0])
        item["offset"] = [s-a for s, a in zip(step["sockets"][spec["socket"]], item["anchor"])]
        image.save(dest / item["image"])
        if "mask" in spec:
            with Image.open(resolve(step["masks"][spec["mask"]])) as raw:
                if raw.size != image.size:
                    raise ValueError(f"{name} tint mask must match the layer")
                if raw.mode in ("1", "L"):
                    blank = Image.new("L", raw.size)
                    masks[name] = Image.merge("RGB", [raw.convert("L"), blank, blank])
                else:
                    masks[name] = raw.convert("RGB")
            item["mask"] = f"layers/{name}-tint.png"
            masks[name].save(dest / item["mask"])
            item["tint_light"] = round(middle(image, masks[name]), 2)
    for name, look in step["looks"].items():
        canvas = Image.new("RGBA", step["size"])
        layers = stack(step, look)
        for key in layers:
            image = images[key]
            if key in masks and "palette" in look:
                image = tint(image, masks[key], palettes[look["palette"]],
                             record["items"][key]["tint_light"])
            canvas.alpha_composite(image, record["items"][key]["offset"])
        row = record["looks"][name] = dict(look, visible=layers, image=f"previews/{name}.png",
                                          sockets=f"previews/{name}-sockets.png")
        canvas.save(dest / row["image"])
        draw = ImageDraw.Draw(canvas)
        for x, y in step["sockets"].values():
            draw.ellipse((x-4, y-4, x+4, y+4), outline="black", width=2)
            draw.line((x-3, y, x+3, y), fill="white")
            draw.line((x, y-3, x, y+3), fill="white")
        canvas.save(dest / row["sockets"])
    path = dest / "character.json"
    sprites._json(path, record)
    return path


def asset(step, path, provenance):
    data = json.loads(path.read_text())
    files = {"character": path.name}
    for name, row in data["items"].items():
        files["layer_" + name] = row["image"]
        if "mask" in row:
            files["mask_" + name] = row["mask"]
    files.update({"table_" + k: v for k, v in data["tables"].items()})
    pages, frames = [], []
    for key, look in sorted(data["looks"].items()):
        files["sockets_" + key] = look["sockets"]
        frames.append({"page": len(pages), "rect": [0, 0, *data["size"]]})
        pages.append({"image": look["image"], "size": data["size"], "alpha": "straight", "maps": {}})
    return {"schema": asset25d.VERSION, "pages": pages, "frames": frames, "directions": [], "clips": [],
            "pivot": None, "pixels_per_unit": None, "attachments": files, "provenance": provenance}

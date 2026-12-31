"""Prepare registered card textures for Blender. Distances use glTF metres."""
import json

from PIL import Image, ImageOps

import asset25d
import depth_map
import spatial


def geometry(row, size, rect, pivot, ppu):
    """Recover a cropped quad relative to the pivot in the original frame."""
    x, y, w, h = rect
    scale = row["height"] / h if "height" in row else 1 / (ppu or size[1])
    px, py = row.get("pivot", pivot)
    return {"width": w*scale, "height": h*scale,
            "left": (x-px*size[0])*scale, "bottom": (py*size[1]-y-h)*scale}


def _image(path):
    with Image.open(path) as image:
        return depth_map.eight_bit(ImageOps.exif_transpose(image)).convert("RGBA")


def _card(row, source, dest, resolve):
    frame_id = row.get("frame", 0)
    normal = None
    ppu = None
    if source.suffix.lower() == ".json":
        if source.name != "25d.json":
            raise ValueError("Use the original 25d.json package name")
        record = json.loads(source.read_text(encoding="utf-8-sig"))
        asset25d.validate(record, source.parent)
        if frame_id >= len(record["frames"]):
            raise ValueError(f"Unknown frame {frame_id}")
        frame = record["frames"][frame_id]
        page = record["pages"][frame["page"]]
        if page["alpha"] == "premultiplied" or "alpha" in page["maps"]:
            raise ValueError("Supply opaque or straight RGBA pages with embedded alpha")
        x, y, w, h = frame["rect"]

        def crop(name):
            image = _image(resolve(source.parent / name)).crop((x, y, x+w, y+h))
            return image.transpose(Image.Transpose.ROTATE_90) if frame.get("rotated") else image

        image = crop(page["image"])
        rect = [*frame.get("offset", [0, 0]), *image.size]
        size = frame.get("source_size", image.size)
        pivot = frame.get("pivot", record["pivot"]) or [0.5, 1]
        ppu = record["pixels_per_unit"]
        if "normal" in page["maps"] and "normal" not in row:
            data = page["maps"]["normal"]
            if data["space"] != "tangent":
                raise ValueError("Use a tangent-space normal for a lit card")
            normal = crop(data["path"]).convert("RGB")
            if data["y"] == "down":
                r, g, b = normal.split()
                normal = Image.merge("RGB", (r, ImageOps.invert(g), b))
    else:
        if frame_id:
            raise ValueError("A still image only has frame 0")
        image = _image(source)
        original_size = image.size
        box = image.getchannel("A").getbbox()
        if not box:
            raise ValueError("Transparent sprite")
        image = image.crop(box)
        size, rect, pivot = image.size, [0, 0, *image.size], [0.5, 1]
    if "normal" in row:
        normal = _image(resolve(row["normal"])).convert("RGB")
        if source.suffix.lower() != ".json":
            if normal.size != original_size:
                raise ValueError("Normal must match the source sprite")
            normal = normal.crop(box)
        if normal.size != image.size:
            raise ValueError("Normal must match the frame crop")
    visible = image.getchannel("A").getbbox()
    if not visible:
        raise ValueError("Empty sprite frame")
    # Keep the canvas pivot and scale, but use the same visible extent as a raw sprite.
    if source.suffix.lower() == ".json":
        image = image.crop(visible)
        rect = [rect[0]+visible[0], rect[1]+visible[1], *image.size]
        if normal is not None:
            normal = normal.crop(visible)
    card = dict(geometry(row, size, rect, pivot, ppu), texture="card.png", yaw=row["yaw"])
    image.save(dest / card["texture"])
    if normal is not None:
        card["normal"] = "normal.png"
        normal.save(dest / card["normal"])
    return card


def run(step, dest, resolve, render):
    config = {k: step[k] for k in ("camera", "target", "span", "size", "light", "ambient",
                                   "energy", "samples", "cutoff", "seed")}
    config["card"] = _card(step, resolve(step["input"]), dest, resolve)
    spatial.write_json(dest / "cards.json", config)
    spatial.run_blender(dest, "capabilities/litscene/scene.py")
    return dest / "lit.png"


def asset(step, path, provenance):
    size = step["size"]
    links = {"comparison": "unshadowed.png"}
    return {"schema": asset25d.VERSION, "pages": [{"image": "lit.png", "size": size,
            "alpha": "straight", "role": "color", "maps": {}}],
            "frames": [{"page": 0, "rect": [0, 0, *size]}], "clips": [], "directions": [],
            "pivot": None, "pixels_per_unit": size[0]/step["span"], "attachments": links,
            "provenance": provenance}

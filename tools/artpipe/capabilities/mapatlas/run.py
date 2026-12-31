"""Use atlaspack's placement records verbatim, including empty frame slots."""
import json

import numpy as np
from PIL import Image, ImageOps

import asset25d
import atlaspack
from .plan import ROLES


def _pack_map(step, role, page, frames, dest, resolve):
    number = page["page"]
    size = page["size"]
    sheet = None
    e = step["extrude"]
    for index, row in enumerate(frames):
        if row["page"] != number:
            continue
        with Image.open(resolve(step[role][index])) as raw:
            source = ImageOps.exif_transpose(raw)
        original = row["sourceSize"]
        if source.size != (original["w"], original["h"]):
            raise ValueError(f"{role}[{index}] dimensions differ from albedo")
        crop = row["spriteSourceSize"]
        x, y, w, h = (crop[k] for k in "xywh")
        tile = source.crop((x, y, x+w, y+h))
        if role == "depth":
            if tile.mode not in ("I;16", "L"):
                raise ValueError("depth must be 8 or 16 bit grayscale")
        elif role == "normal":
            # Preserve coverage from litsprite and give RGB normals opaque alpha.
            tile = tile.convert("RGBA")
        elif tile.mode not in ("RGB", "RGBA"):
            tile = tile.convert("RGB")
        if sheet is None:
            sheet = Image.new(tile.mode, (size["w"], size["h"]))
        elif sheet.mode != tile.mode:
            raise ValueError(f"Use a consistent pixel format for {role} on page {number}")
        border = ((e, e), (e, e)) + ((0, 0),) * (np.asarray(tile).ndim - 2)
        padded = np.pad(np.asarray(tile), border, mode="edge")
        sheet.paste(Image.fromarray(padded), (row["frame"]["x"]-e, row["frame"]["y"]-e))
    name = f"pages/{role}-{number}.png"
    sheet.save(dest / name)
    data = {"path": name, "color_space": "srgb" if role == "emissive" else "linear"}
    if role == "normal":
        data.update(space="tangent", y=step["normal_y"])
    if role == "depth":
        data.update(encoding=step["encoding"], near=step["near"])
    return data


def run(step, dest, resolve, render):
    pages = dest / "pages"
    pages.mkdir()
    config = {k: step[k] for k in ("max_size", "trim", "trim_alpha", "padding", "extrude", "pivot")}
    packed = atlaspack.atlaspack(dict(config, frames=step["albedo"], preview=False), pages, resolve, render)
    atlas = json.loads(packed.read_text())
    packed.unlink()
    meta = atlas["meta"]
    for page in meta["pages"]:
        page["image"] = "pages/" + page["image"]
        page["maps"] = {r: _pack_map(step, r, page, atlas["frames"], dest, resolve)
                        for r in ROLES if r in step}
        if "pack" in step:
            import surface_fields
            names = {c.lstrip("!").split(".")[0] for c in step["pack"] if isinstance(c, str)}
            images = {}
            for name in names or {"albedo"}:
                leaf = page["image"] if name == "albedo" else page["maps"][name]["path"]
                with Image.open(dest / leaf) as im:
                    images[name] = im.copy()
            path = f"pages/packed-{page['page']}.png"
            surface_fields.packed(step["pack"], images).save(dest / path)
            page["maps"]["packed"] = dict(path=path, color_space=step["pack_space"])
            meta["packed_channels"] = step["pack"]
    meta["image"] = meta["pages"][0]["image"]
    for i, row in enumerate(atlas["frames"]):
        row["filename"] = f"{i:04d}.png"  # Stable under content-addressed reuse.
        size = meta["pages"][row["page"]]["size"]
        x, y, w, h = (row["frame"][k] for k in "xywh")
        row["uv"] = [x/size["w"], y/size["h"], (x+w)/size["w"], (y+h)/size["h"]]
    path = dest / "atlas.json"
    path.write_text(json.dumps(atlas, indent=2))
    return path


def asset(step, path, provenance):
    atlas = json.loads(path.read_text())
    pages = [{"image": p["image"], "size": [p["size"][k] for k in "wh"],
              "alpha": "straight", "role": "albedo", "maps": p["maps"]}
             for p in atlas["meta"]["pages"]]
    frames = [{"page": r["page"], "rect": [r["frame"][k] for k in "xywh"],
               "source_size": [r["sourceSize"][k] for k in "wh"],
               "offset": [r["sourceOffset"][k] for k in "xy"]} for r in atlas["frames"]]
    return {"schema": asset25d.VERSION, "pages": pages, "frames": frames, "clips": [], "directions": [],
            "pivot": step["pivot"], "pixels_per_unit": step.get("pixels_per_unit"),
            "attachments": {"atlas": path.name}, "provenance": provenance}

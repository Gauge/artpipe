"""Keep every map on the input atlas's exact timeline and UV layout."""
import json
import numpy as np
from PIL import Image

import asset25d
import flipbook
import spatial


def flow(current, following, limit):
    import cv2

    def guide(frame):
        return np.rint((frame[..., :3].max(-1) / 255 + 1) * frame[..., 3] / 2).astype(np.uint8)

    vectors = np.zeros((*current.shape[:2], 2), np.float32)
    if following is not None:
        vectors = cv2.calcOpticalFlowFarneback(guide(current), guide(following),
                                               None, .5, 3, 15, 3, 5, 1.2, 0)
        vectors[current[..., 3] == 0] = 0
    return np.rint(128 + 127 * np.clip(vectors / limit, -1, 1)).astype(np.uint8)


def rectangles(atlas, size):
    if atlas["meta"].get("origin", "top-left") != "top-left" or atlas["meta"].get("alpha", "straight") != "straight":
        raise ValueError("expected top-left straight alpha")
    if atlas["meta"].get("pages"):
        raise ValueError("supply a single page")
    atlas["meta"]["image"] = "atlas.png"
    book = flipbook.convert(atlas, actual_size=size)
    rects = [[entry["frame"][k] for k in "xywh"] for entry in atlas["frames"]]
    if len({tuple(r[2:]) for r in rects}) != 1 or any(
            f.get("rotated") or f.get("trimmed") for f in atlas["frames"]):
        raise ValueError("expected equal untrimmed upright frames")
    pad = atlas["meta"].get("padding", 0)
    occupied = Image.new("1", size)
    for x, y, w, h in rects:
        box = (x-pad, y-pad, x+w+pad, y+h+pad)
        if min(box[:2]) < 0 or box[2] > size[0] or box[3] > size[1] or occupied.crop(box).getbbox():
            raise ValueError("overlapping or out-of-bounds padded frames")
        occupied.paste(1, box)
    return rects, book


def run(step, dest, resolve, render):
    atlas = json.loads(resolve(step["input"]).read_text(encoding="utf-8-sig"))
    with Image.open(resolve(step["sheet"])) as image:
        if "A" not in image.getbands():
            raise ValueError("expected an alpha channel")
        sheet = image.convert("RGBA")
    rects, book = rectangles(atlas, sheet.size)
    sheet.save(dest / "atlas.png")
    spatial.write_json(dest / "atlas.json", atlas)
    spatial.write_json(dest / "flipbook.json", book)
    spatial.write_json(dest / "bake.json", dict(rects=rects, thickness_px=step["thickness_px"]))
    spatial.run_blender(dest, "capabilities/billboardfx/scene.py")
    pad = atlas["meta"].get("padding", 0)
    maps = {k: Image.new("RGB", sheet.size) for k in ("positive", "negative", "flow")}
    maps["depth"] = Image.new("L", sheet.size)

    def frame(index):
        x, y, w, h = rects[index % len(rects)]
        return np.asarray(sheet.crop((x, y, x+w, y+h)))

    raw = dest / "light.bin"
    with raw.open("rb") as stream:
        for i, (x, y, w, h) in enumerate(rects):
            light = np.fromfile(stream, np.uint8, w*h*7).reshape(h, w, 7)
            current = frame(i)
            following = frame(i+1) if i+1 < len(rects) or book["loop"] else None
            motion = flow(current, following, step["flow_px"])
            layers = dict(positive=light[..., :3], negative=light[..., 3:6],
                          flow=np.dstack((motion, current[..., 3])), depth=light[..., 6])
            for name, values in layers.items():
                tile = np.pad(values, [(pad, pad)] * 2 + [(0, 0)] * (values.ndim - 2), mode="edge")
                maps[name].paste(Image.fromarray(tile), (x-pad, y-pad))
    raw.unlink()
    for name, page in maps.items():
        page.save(dest / (name + ".png"))
    path = dest / "billboard.json"
    spatial.write_json(path, dict(schema="artpipe.billboardfx.v1", atlas="atlas.json", playback="flipbook.json",
        maps={k: k + ".png" for k in maps}, axes=["right", "up", "viewer"], billboard=step["billboard"],
        light="dot(L*L, select(negative.rgb, positive.rgb, L>=0))", thickness_px=step["thickness_px"],
        flow="(flow.rg * 255 - 128) * flow_px / 127, right/down to next frame", flow_px=step["flow_px"],
        fade_m=step["fade_m"], fade="smoothstep(0, fade_m, sceneZ - billboardZ + (depth.r - 0.5) * thickness_px * metres_per_pixel)"))
    return path


def asset(step, path, provenance):
    atlas = json.loads((path.parent / "atlas.json").read_text())
    meta = atlas["meta"]
    maps = {k: dict(path=v, color_space="linear") for k, v in json.loads(path.read_text())["maps"].items()}
    maps["depth"].update(encoding="relative", near=1)
    frames = [dict(page=0, rect=[f["frame"][k] for k in "xywh"], pivot=[f["pivot"][k] for k in "xy"])
              for f in atlas["frames"]]
    keys = [dict(frame=i, duration_ms=f["duration"]) for i, f in enumerate(atlas["frames"])]
    return dict(schema=asset25d.VERSION, pages=[dict(image="atlas.png", alpha="straight", maps=maps,
                size=[meta["size"][k] for k in "wh"])], directions=[], pivot=None, pixels_per_unit=None,
                frames=frames, billboard=step["billboard"], blend=meta.get("blend", "normal"),
                clips=[dict(name="fx", direction=None, loop=meta.get("loop", True), keys=keys)],
                attachments=dict(settings=path.name, playback="flipbook.json", atlas="atlas.json"),
                provenance=provenance)

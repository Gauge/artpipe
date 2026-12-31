"""Prepare RGBA textures, export a skin and delegate the registered bake."""
import json

from PIL import Image, ImageDraw

import asset25d
import depth_map
import glbcheck
import spatial
from .plan import render_options


FINE = 4                    # a stroke is drawn this much larger and scaled down
RAYS = 16                   # rays per asked sample: like a drawing four times as large, scaled down


def paint(card, size):
    width, height = card["size"]
    scale = 2 * size / max(width, height)
    w, h = max(1, round(scale * width)), max(1, round(scale * height))
    mask = Image.new("L", (w * FINE, h * FINE))
    points = [(x * (w * FINE - 1), y * (h * FINE - 1)) for x, y in card["stroke"]]
    if points[0] == points[-1]:
        points.append(points[1])                # a closed stroke is also joined where it began
    ImageDraw.Draw(mask).line(points, 255, max(FINE, round(card["width"] * min(w, h) * FINE)), joint="curve")
    image = Image.new("RGBA", (w, h), card["color"])
    image.putalpha(mask.resize((w, h), Image.Resampling.BOX))      # one colour throughout, so no dark rim is sampled
    return image


def run(step, dest, resolve, render):
    opts = dict(step)
    if "rig" in step:
        source = resolve(step["rig"])
        report = glbcheck.inspect_glb(source, require_skin=True, require_animation="keys" not in step)
        if "keys" in step and report["action_readiness"]["animation_count"]:
            raise ValueError("supply keys only for an unanimated rig")
        opts["rig"] = str(source)
    for i, card in enumerate(step["cards"]):
        if "image" in card:
            with Image.open(resolve(step["images"][card["image"]])) as source:
                texture = depth_map.eight_bit(source).convert("RGBA")
        else:
            texture = paint(card, step["size"])
        if not texture.getchannel("A").getbbox():
            raise ValueError(f"empty card {i}")
        texture.save(dest / f"card-{i}.png")
    spatial.write_json(dest / "bind.json", opts)
    spatial.run_blender(dest, "capabilities/cardrig/scene.py")
    (dest / "blender.log").rename(dest / "bind.log")
    path = dest / "cards.glb"
    glbcheck.inspect_glb(path, require_skin=True, require_animation=True)
    job = render_options(step)
    spatial.bake({**job, "samples": job["samples"] * RAYS}, dest, path)
    return path


def asset(step, path, provenance):
    atlas = json.loads((path.parent / "atlas.json").read_text())
    info = json.loads((path.parent / "dirsprite.json").read_text())
    clip = info["clips"][0]
    frames = [dict(page=0, rect=[f["frame"][k] for k in "xywh"]) for f in atlas["frames"]]
    keys = [dict(frame=i, duration_ms=d) for i, d in enumerate(info["durations_ms"])]
    maps = dict(albedo=dict(path="albedo.png", color_space="srgb"),
                normal=dict(path="normal.png", color_space="linear", space="view", y="up"),
                depth=dict(path="depth.png", color_space="linear", encoding="linear", near=0))
    size = [atlas["meta"]["size"][k] for k in "wh"]
    # Camera local +Z points back to the eye. Convert Blender Z-up to glTF Y-up.
    x, y, z = [row[2] for row in info["directions"][0]["camera_to_world"]]
    return dict(schema=asset25d.VERSION, pages=[dict(image="atlas.png", size=size, alpha="straight", maps=maps)],
                frames=frames, pivot=info["pivot"], pixels_per_unit=info["camera"]["pixels_per_unit"],
                directions=[dict(id="view", vector=[x, z, -y])],
                clips=[dict(name=clip["name"], direction="view", loop=clip["loop"], keys=keys)],
                attachments=dict(rig=path.name, camera="dirsprite.json", atlas="atlas.json"), provenance=provenance)

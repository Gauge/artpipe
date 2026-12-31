"""Headless Cycles sky bake and linear EXR IO inside Blender."""
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from projection import cube_faces, diffuse, grounded, linear_srgb, references, twilight

dest = Path(sys.argv[-1])
job = json.loads((dest / "request.json").read_text())
width = job["width"]
scene = bpy.context.scene
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.color_depth = "32"


def sky():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.object.camera_add(rotation=(math.pi/2, 0, 0))
    scene.camera = bpy.context.object
    scene.camera.data.type = "PANO"
    scene.camera.data.panorama_type = "EQUIRECTANGULAR"
    tree = scene.world.node_tree
    node = tree.nodes.new("ShaderNodeTexSky")
    node.sky_type = "MULTIPLE_SCATTERING" if bpy.app.version >= (5, 0, 0) else "NISHITA"
    node.sun_disc = True
    node.sun_elevation = math.radians(job["elevation"])
    node.sun_rotation = math.radians(job["rotation"])
    background = tree.nodes.get("Background")
    tree.links.new(node.outputs[0], background.inputs["Color"])
    background.inputs["Strength"].default_value = 1
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = job["samples"]
    scene.cycles.seed = job["seed"] % 2147483647
    scene.cycles.use_denoising = False
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = width, width//2
    scene.render.filepath = str(dest / "sky.exr")
    bpy.ops.render.render(write_still=True)
    return scene.render.filepath


def save(path, rgb):
    if not np.isfinite(rgb).all():
        raise ValueError("Non-finite lighting")
    h, w = rgb.shape[:2]
    im = bpy.data.images.new(path.name, width=w, height=h, float_buffer=True)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb[::-1]
    im.pixels.foreach_set(rgba.ravel())
    im.save_render(str(path), scene=scene)
    bpy.data.images.remove(im)


if "brackets" in job:
    rgb = np.load(dest / "linear.npy")
else:
    source = bpy.data.images.load(job.get("input") or sky())
    w, h = source.size
    if not w or w != 2*h:
        raise ValueError("Expected 2:1 panorama")
    if w != width:
        source.scale(width, width//2)
    pixels = np.empty(width * (width//2) * 4, dtype=np.float32)
    source.pixels.foreach_get(pixels)
    rgb = pixels.reshape(width//2, width, 4)[::-1, :, :3]
    # Bracket merges and floating-point images are already in linear light.
    if not source.is_float:
        rgb = linear_srgb(rgb)
if not job.keys() & {"input", "brackets"}:
    rgb = grounded(twilight(rgb, job["elevation"]), job["ground"])
rgb = rgb * job["strength"]
save(dest / "environment.exr", rgb)
response = diffuse(rgb, job["filter_width"])
save(dest / "diffuse.exr", response)
(dest / "references.json").write_text(json.dumps(references(rgb, response), indent=2, allow_nan=False))
(dest / "cube").mkdir()
for name, face in cube_faces(rgb, width//4):
    save(dest / "cube" / (name + ".exr"), face)
positive = np.maximum(rgb, 0)
preview = positive / (1 + positive)
srgb = np.where(preview < .0031308, preview*12.92, 1.055 * preview**(1/2.4) - .055)
(dest / "preview.raw").write_bytes(np.round(srgb*255).astype(np.uint8).tobytes())
(dest / "lighting.json").write_text(json.dumps({
    "width": width, "peak": float(rgb.max()), "diffuse": "irradiance/pi, SH bands 0-2",
    "color_space": "linear Rec.709", "up": "+Y", "center": "-Z",
    **{k: job[k] for k in ("heading", "capture") if k in job}}, allow_nan=False))

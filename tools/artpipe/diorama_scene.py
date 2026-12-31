"""Run in headless Blender via spatial.run_blender. Render the exported GLB."""

import json
import math
from pathlib import Path
import sys

import bpy


dest = Path(sys.argv[sys.argv.index("--") + 1])
metadata = json.loads((dest / "scene.json").read_text())
preview = metadata["preview"]
frames = dest / "frames"
frames.mkdir()
scene = bpy.context.scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=True)
if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=str(dest / "scene.glb")):
    raise ValueError("Blender could not import scene.glb")
(cam,) = [obj for obj in scene.objects if obj.type == "CAMERA"]
scene.camera = cam
# glTF carries a vertical FOV. Avoid horizontal sensor fitting in wide renders.
cam.data.sensor_fit = "VERTICAL"
cam.data.lens = cam.data.sensor_height / (2 * math.tan(metadata["camera"]["yfov"] / 2))

render = scene.render
render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 4
scene.cycles.max_bounces = 1
scene.cycles.transparent_max_bounces = len(metadata["layers"]) + 1
scene.cycles.use_denoising = False
render.threads_mode = "FIXED"
render.threads = preview["threads"]
render.use_persistent_data = True
render.filter_size = 1.0
render.resolution_x, render.resolution_y = metadata["source_pixels"]
render.resolution_percentage = 100
render.film_transparent = True
render.image_settings.file_format = "PNG"
render.image_settings.color_mode = "RGBA"
render.image_settings.color_depth = "8"
render.image_settings.compression = 20
scene.view_settings.view_transform = "Standard"
scene.world.use_nodes = False
scene.world.color = (1.0, 1.0, 1.0)

render.filepath = str(dest / "reference.png")
bpy.ops.render.render(write_still=True)
cam.data.lens /= preview["crop"]
for i in range(preview["frames"]):
    cam.location.x = preview["travel_x"] * (i / (preview["frames"] - 1) - 0.5)
    render.filepath = str(frames / f"{i:04d}.png")
    bpy.ops.render.render(write_still=True)

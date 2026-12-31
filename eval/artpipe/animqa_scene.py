"""Blender-only fixture. Fixed orthographic camera, bouncing sphere and contact pass."""

from pathlib import Path
import shutil
import sys

import bpy


dest = Path(sys.argv[sys.argv.index("--") + 1])
for folder in ("frames", "masks"):
    (dest / folder).mkdir()

scene = bpy.context.scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 8
scene.cycles.seed = 17
scene.cycles.use_denoising = False
scene.render.threads_mode = "FIXED"
scene.render.threads = 4
scene.render.resolution_x = scene.render.resolution_y = 80
scene.render.resolution_percentage = 100
scene.render.fps = 16
scene.render.film_transparent = True
scene.render.use_persistent_data = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.image_settings.color_depth = "8"

bpy.ops.object.camera_add(location=(0, 0, 80))
camera = bpy.context.object
camera.data.type = "ORTHO"
camera.data.ortho_scale = 80
scene.camera = camera
bpy.ops.object.light_add(type="AREA", location=(-18, 20, 40))
lamp = bpy.context.object
lamp.data.energy = 45000
lamp.data.size = 35
bpy.ops.mesh.primitive_uv_sphere_add(radius=14)
ball = bpy.context.object
bpy.ops.object.shade_smooth()


def render(path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


planted = []
for i in range(16):
    scene.frame_set(i)
    lift = max(0., 11 * (1 - ((i - 8) / 6)**2))
    planted.append(lift == 0)
    ball.location.y = -12 + lift
    render(dest / "frames" / f"{i:04d}.png")

# The contact patch is fixed while planted. Render each distinct state once.
ball.hide_render = True
render(dest / "air.png")
bpy.ops.mesh.primitive_plane_add(location=(0, -25, 0))
bpy.context.object.scale = (4, 1, 1)
render(dest / "plant.png")
for i, plant in enumerate(planted):
    shutil.copyfile(dest / ("plant.png" if plant else "air.png"), dest / "masks" / f"{i:04d}.png")

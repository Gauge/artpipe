"""Blender CPU check of tangent orientation on a single UV-mapped quad."""

import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector


dest = Path(sys.argv[sys.argv.index("--") + 1])
info = json.loads((dest / "litsprite.json").read_text(encoding="utf-8"))
files = info["frames"][0]["maps"]
width, height = info["size"]
scene = bpy.context.scene
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=True)
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 64  # fewer leave a dotted pattern in the shaded parts
scene.cycles.max_bounces = 1
scene.cycles.use_denoising = False
scene.render.threads_mode = "FIXED"
scene.render.threads = info["preview_threads"]
scene.render.film_transparent = True
scene.render.resolution_percentage = 100
scene.render.resolution_x, scene.render.resolution_y = width, height
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"
scene.world.use_nodes = False
scene.world.color = (0.18, 0.18, 0.18)

bpy.ops.object.camera_add(location=(0, 0, 3))
scene.camera = bpy.context.object
scene.camera.data.type = "ORTHO"
scene.camera.data.ortho_scale = 2
bpy.ops.mesh.primitive_plane_add(size=2)
quad = bpy.context.object
quad.scale = (width / max(width, height), height / max(width, height), 1)
material = bpy.data.materials.new("Sprite")
material.use_nodes = True
quad.data.materials.append(material)
nodes = material.node_tree.nodes
link = material.node_tree.links.new
surface = nodes.get("Principled BSDF")


def texture(role):
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(dest / files[role]))
    tex.interpolation = "Closest" if info["settings"]["quantize"] else "Linear"
    if role != "albedo":
        tex.image.colorspace_settings.name = "Non-Color"
        tex.image.alpha_mode = "CHANNEL_PACKED"
    return tex.outputs


base = texture("albedo")
link(base["Color"], surface.inputs["Base Color"])
link(base["Alpha"], surface.inputs["Alpha"])
link(texture("roughness")["Color"], surface.inputs["Roughness"])
rgb = texture("normal")["Color"]
if info["settings"]["convention"] == "directx":
    convert = nodes.new("ShaderNodeVectorMath")
    convert.operation = "MULTIPLY_ADD"
    link(rgb, convert.inputs[0])
    convert.inputs[1].default_value = (1, -1, 1)
    convert.inputs[2].default_value = (0, 1, 0)
    rgb = convert.outputs[0]
normal = nodes.new("ShaderNodeNormalMap")
normal.space = "TANGENT"
link(rgb, normal.inputs["Color"])
link(normal.outputs["Normal"], surface.inputs["Normal"])

bpy.ops.object.light_add(type="SUN")
sun = bpy.context.object
sun.data.energy = 3.0
for name, x in (("left", -1), ("right", 1)):
    sun.rotation_euler = Vector((x, 0.35, 0.55)).to_track_quat("Z", "Y").to_euler()
    scene.render.filepath = str(dest / f"light-{name}.png")
    bpy.ops.render.render(write_still=True)

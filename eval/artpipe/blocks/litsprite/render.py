"""Blender: render a model as a sprite with its true normals and one diffuse picture per light.

    blender -b --factory-startup -P render.py -- MODEL.glb OUT_DIR [TURN_DEGREES]

Writes sprite.png (its own materials, key light and ambient), normal.png (16 bit, camera space, x right, y up, z to the viewer)
and light0.png ... light3.png (equal power, no ambient, shadows on) for the directions in LIGHTS."""
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

LIGHTS = [[-1, 0, 1], [1, 0, 1], [0, 1, 1], [0, -1, 1]]
SIZE = 512

model, out, *turn = sys.argv[sys.argv.index("--") + 1:]
out = Path(out).resolve()
out.mkdir(parents=True, exist_ok=True)
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
bpy.ops.import_scene.gltf(filepath=str(Path(model).resolve()))
scene, view = bpy.context.scene, bpy.context.view_layer
shapes = [ob for ob in scene.objects if ob.type == "MESH" and not ob.hide_render]
view.update()
deps = bpy.context.evaluated_depsgraph_get()
points = [ob.matrix_world @ v.co for ob in shapes for me in [ob.evaluated_get(deps).data] for v in me.vertices]
low, high = (Vector(f(p[i] for p in points) for i in range(3)) for f in (min, max))
centre, a, e = (low + high) / 2, math.radians(float(turn[0]) if turn else 30), math.radians(12)
back = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
scene.collection.objects.link(camera)
scene.camera = camera
camera.rotation_euler = back.to_track_quat("Z", "Y").to_euler()
right, up = (camera.rotation_euler.to_matrix() @ Vector(v) for v in ((1, 0, 0), (0, 1, 0)))
across, tall = ([(p - centre) @ axis for p in points] for axis in (right, up))
centre += right * (min(across) + max(across)) / 2 + up * (min(tall) + max(tall)) / 2
span, far = max(max(across) - min(across), max(tall) - min(tall)) * 1.12, (high - low).length * 3
camera.location = centre + back * far
camera.data.type, camera.data.ortho_scale, camera.data.clip_end = "ORTHO", span, far * 3

scene.render.engine = "CYCLES"
scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = "CPU", 48, False
scene.render.threads_mode, scene.render.threads = "FIXED", 4
scene.render.resolution_x = scene.render.resolution_y = SIZE
scene.render.film_transparent = True
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"
world = scene.world = bpy.data.worlds.new("world")
world.use_nodes = True
ambient = world.node_tree.nodes["Background"].inputs
ambient["Color"].default_value = (1, 1, 1, 1)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
scene.collection.objects.link(sun)


def shoot(name, light, power, fill):
    toward = camera.rotation_euler.to_matrix() @ Vector(light)
    sun.rotation_euler = toward.to_track_quat("Z", "Y").to_euler()
    sun.data.energy, ambient["Strength"].default_value = power, fill
    scene.render.filepath = str(out / name)
    bpy.ops.render.render(write_still=True)


shoot("sprite.png", (-.6, .7, .7), 2.6, .35)

# The same paint without gloss or metal: what the photometric method asks for.
materials = [m for m in bpy.data.materials if m.use_nodes]
for mat in materials:
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            for name, value in (("Metallic", 0), ("Roughness", 1), ("Specular IOR Level", 0), ("Sheen Weight", 0),
                                ("Coat Weight", 0), ("Transmission Weight", 0), ("Emission Strength", 0)):
                for link in list(node.inputs[name].links):
                    mat.node_tree.links.remove(link)
                node.inputs[name].default_value = value
for i, light in enumerate(LIGHTS):
    shoot(f"light{i}.png", light, 3, 0)

true = bpy.data.materials.new("true")
true.use_nodes = True
nodes, links = true.node_tree.nodes, true.node_tree.links
nodes.clear()
geometry, turned, half, glow, end = (nodes.new(f"ShaderNode{n}") for n in
                                     ("NewGeometry", "VectorTransform", "VectorMath", "Emission", "OutputMaterial"))
turned.vector_type, turned.convert_from, turned.convert_to = "NORMAL", "WORLD", "CAMERA"
half.operation = "MULTIPLY_ADD"
half.inputs[1].default_value, half.inputs[2].default_value = (.5, .5, -.5), (.5, .5, .5)      # camera z points into the scene
links.new(geometry.outputs["Normal"], turned.inputs["Vector"])
links.new(turned.outputs["Vector"], half.inputs[0])
links.new(half.outputs["Vector"], glow.inputs["Color"])
links.new(glow.outputs["Emission"], end.inputs["Surface"])
view.material_override = true
scene.view_settings.view_transform = "Raw"
scene.render.image_settings.color_depth = "16"
shoot("normal.png", (0, 0, 1), 0, 0)

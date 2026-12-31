"""Headless Blender adapter for sprite contact previews."""
import json
from pathlib import Path
import sys

import bpy
from math import radians
from mathutils import Vector


def xyz(v):
    return Vector((v[0], -v[2], v[1]))  # glTF to Blender


def setup(job):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = job["samples"]
    scene.cycles.seed = job["seed"] % (2**30)
    scene.cycles.transparent_max_bounces = 32
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 8
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = job["size"]
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.world.use_nodes = False
    scene.world.color = [job["ambient"]]*3
    bpy.ops.object.camera_add(location=xyz(job["camera"]))
    camera = scene.camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = job["span"] * max(1, job["size"][1]/job["size"][0])
    camera.rotation_euler = (xyz(job["target"])-camera.location).to_track_quat("-Z", "Y").to_euler()
    bpy.ops.object.light_add(type="SUN", location=xyz(job["light"]))
    sun = bpy.context.object
    sun.rotation_euler = (-sun.location).to_track_quat("-Z", "Y").to_euler()
    sun.data.energy = job["energy"]
    return scene


def material(path, cutoff=None, normal=None):
    mat = bpy.data.materials.new(path.stem)
    mat.use_nodes = True
    tree = mat.node_tree
    shader = tree.nodes.get("Principled BSDF")
    base = tree.nodes.new("ShaderNodeTexImage")
    base.image = bpy.data.images.load(str(path))
    base.extension = "EXTEND"
    tree.links.new(base.outputs["Color"], shader.inputs["Base Color"])
    alpha = base.outputs["Alpha"]
    if cutoff is not None:
        mask = tree.nodes.new("ShaderNodeMath")
        mask.operation = "GREATER_THAN"
        mask.inputs[1].default_value = min(cutoff, 0.99999)
        tree.links.new(alpha, mask.inputs[0])
        alpha = mask.outputs[0]
    else:
        mat.surface_render_method = "BLENDED"
    tree.links.new(alpha, shader.inputs["Alpha"])
    if normal:
        height = tree.nodes.new("ShaderNodeTexImage")
        height.image = bpy.data.images.load(str(normal))
        height.image.colorspace_settings.name = "Non-Color"
        height.extension = "EXTEND"
        node = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(height.outputs["Color"], node.inputs["Color"])
        tree.links.new(node.outputs["Normal"], shader.inputs["Normal"])
    return mat


def quad(name, points, mat=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new()
    for loop, coord in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        loop.uv = coord
    if mat:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def flat(name, size, mat=None):
    x, y = (v/2 for v in size)
    return quad(name, [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)], mat)


def render(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def preview(dest, job):
    scene = setup(job)
    flat("Ground", [job["span"] * 4] * 2)
    card = job["card"]
    x, z = card["left"], card["bottom"]
    w, h = card["width"], card["height"]
    normal = dest / card["normal"] if "normal" in card else None
    mat = material(dest / card["texture"], job["cutoff"], normal)
    actor = quad("Sprite", [(x, 0, z), (x+w, 0, z), (x+w, 0, z+h), (x, 0, z+h)], mat)
    actor.rotation_euler.z = radians(card["yaw"])
    # The card's shading is painted in. Bounce light off it only adds coloured fireflies to the plane.
    actor.visible_diffuse = actor.visible_glossy = False
    render(scene, dest / "lit.png")
    actor.visible_shadow = False
    render(scene, dest / "unshadowed.png")


if __name__ == "__main__":
    folder = Path(sys.argv[sys.argv.index("--")+1])
    preview(folder, json.loads((folder / "cards.json").read_text()))

"""Review only. Reopen the delivery and light its named parts in CPU Blender."""
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def material_nodes(material):
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()

    def node(kind, *values, **properties):
        result = tree.nodes.new("ShaderNode" + kind)
        for name, value in properties.items():
            setattr(result, name, value)
        for socket, value in zip(result.inputs, values):
            if isinstance(value, bpy.types.NodeSocket):
                tree.links.new(value, socket)
            else:
                socket.default_value = value
        return result.outputs
    return node


def image(path, mask=False):
    im = bpy.data.images.load(str(path), check_existing=True)
    if mask:
        im.colorspace_settings.name = "Non-Color"
    return im


def light_vector(view):
    """Toward the key light, with yaw from the front like the camera and elevation in degrees."""
    if "light" not in view:
        return Vector((-.6, -.68, .45)).normalized()
    yaw, elevation = (math.radians(a) for a in view["light"])
    return Vector((math.sin(yaw)*math.cos(elevation), -math.cos(yaw)*math.cos(elevation), math.sin(elevation)))


def toon(material, dest, record, key, threshold=False):
    node = material_nodes(material)
    opts = record["controls"]
    toon_params = record["parameters"]["extensions"]["VRMC_materials_mtoon"]

    def texture(key, mask=False):
        return node("TexImage", image=image(dest / record["maps"][key], mask))[0]

    def scalar(op, a, b, **kwargs):
        return node("Math", a, b, operation=op, **kwargs)[0]

    geo = node("NewGeometry")
    normal, view = geo["Normal"], geo["Incoming"]
    if threshold and "threshold_map" in record["maps"]:
        # Review approximation of a project shader that reads the threshold map.
        yaw = math.degrees(math.atan2(key.x, -key.y))
        channel = node("SeparateColor", texture("threshold_map", True))[0 if yaw >= 0 else 1]
        diffuse = scalar("MULTIPLY", scalar("SUBTRACT", channel, abs(yaw)/180), 2)
    else:
        diffuse = node("VectorMath", normal, key, operation="DOT_PRODUCT")["Value"]
    if "shading_shift" in record["maps"]:
        scale = toon_params["shadingShiftTexture"]["scale"]
        shift = scalar("MULTIPLY", texture("shading_shift", True), -scale)
    else:
        shift = scalar("MULTIPLY", texture("face_shadow", True), opts.get("shadow_strength", 1))
    diffuse = scalar("SUBTRACT", diffuse, shift)
    diffuse = scalar("ADD", diffuse, toon_params.get("shadingShiftFactor", 0))
    soft = max(opts.get("ramp_softness", 1), .0001)
    ramp = scalar("ADD", .5, scalar("MULTIPLY", diffuse, .5/soft), use_clamp=True)
    color = node("MixRGB", ramp, texture("shade"), texture("base"))[0]
    facing = node("VectorMath", normal, view, operation="DOT_PRODUCT")["Value"]
    edge = scalar("POWER", scalar("SUBTRACT", 1, facing, use_clamp=True), 4)
    # MToon defines the rim multiplier as sRGB, unlike shift and width.
    rim = scalar("MULTIPLY", edge, texture("rim_mask"))
    color = node("MixRGB", rim, color, texture("rim_color"), blend_type="ADD")[0]
    if "matcap" in record["maps"]:
        local = node("VectorTransform", normal, vector_type="NORMAL", convert_from="WORLD", convert_to="CAMERA")[0]
        uv = node("VectorMath", node("VectorMath", local, (.5, .5, 0), operation="MULTIPLY")[0],
                  (.5, .5, 0), operation="ADD")[0]
        cap = node("TexImage", uv, image=image(dest / record["maps"]["matcap"]), extension="EXTEND")[0]
        color = node("MixRGB", 1, color, cap, blend_type="ADD")[0]
    half = node("VectorMath", node("VectorMath", view, key, operation="ADD")[0], operation="NORMALIZE")[0]
    nh = node("VectorMath", normal, half, operation="DOT_PRODUCT")["Value"]
    gloss = scalar("POWER", scalar("MAXIMUM", nh, 0), 48)
    shine = scalar("MULTIPLY", texture("specular_mask", True), opts.get("specular", 0)*.28)
    color = node("MixRGB", scalar("MULTIPLY", gloss, shine), color, (1, 1, 1, 1), blend_type="ADD")[0]
    node("OutputMaterial", node("Emission", color)[0])


def ink(material, rgb):
    """Inverted hull: show only faces whose flipped winding points at the camera."""
    node = material_nodes(material)
    node("OutputMaterial", node("MixShader", node("NewGeometry")["Backfacing"],
                               node("Emission", (*rgb, 1))[0], node("BsdfTransparent")[0])[0])


def drawing(material, path):
    node = material_nodes(material)
    tex = node("TexImage", image=image(path), extension="EXTEND")
    painted = node("Emission", tex["Color"])[0]
    node("OutputMaterial", node("MixShader", tex["Alpha"], node("BsdfTransparent")[0], painted)[0])


def outline(scene, obj, dest, records):
    """Displace a backface-only copy of each selected surface at the evaluated pose."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.data
    for slot in mesh.materials:
        if slot is None or slot.name not in records:
            continue
        record = records[slot.name]
        width = record["controls"].get("outline_width", 0)
        if not width:
            continue
        mask = image(dest / record["maps"]["outline_mask"], True)
        w, h = mask.size
        pixels = mask.pixels[:]
        vertices, faces, seen = [], [], {}
        transform = evaluated.matrix_world
        normals = transform.to_3x3().inverted_safe().transposed()
        for poly in mesh.polygons:
            if mesh.materials[poly.material_index] != slot:
                continue
            face = []
            for loop in poly.loop_indices:
                vi = mesh.loops[loop].vertex_index
                if vi not in seen:
                    factor = 1
                    if mesh.uv_layers.active:
                        u, v = mesh.uv_layers.active.data[loop].uv
                        factor = pixels[4*(int(v*h) % h*w + int(u*w) % w)]
                    vert = mesh.vertices[vi]
                    seen[vi] = len(vertices)
                    vertices.append(transform @ vert.co + (normals @ vert.normal).normalized() * width * factor)
                face.append(seen[vi])
            faces.append(face)
        shell = bpy.data.meshes.new("Review outline")
        shell.from_pydata(vertices, [], faces)
        ink = bpy.data.materials.new("Ink")
        node = material_nodes(ink)
        rgb = record["parameters"]["extensions"]["VRMC_materials_mtoon"]["outlineColorFactor"]
        node("OutputMaterial", node("MixShader", node("NewGeometry")["Backfacing"],
                                   node("BsdfTransparent")[0], node("Emission", (*rgb, 1))[0])[0])
        shell.materials.append(ink)
        stroke = bpy.data.objects.new("Review outline", shell)
        scene.collection.objects.link(stroke)
        yield stroke


def main(dest):
    settings = json.loads((dest / "preview.json").read_text())
    look = json.loads((dest / "look.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(dest / "look.glb"), import_shading="NORMALS")
    scene = bpy.context.scene
    # The glTF importer can add a separate unbound bone display mesh.
    meshes = [o for o in scene.objects if o.type == "MESH" and not o.hide_render and o.visible_get()]
    for name, record in look["materials"].items():
        if name in look["hulls"]:
            hull = look["hulls"][name]
            ink(bpy.data.materials[hull["name"]], hull["color"])
    low, high = Vector((math.inf,)*3), Vector((-math.inf,)*3)
    for obj in meshes:
        if "target" in settings:
            slots = {i for i, mat in enumerate(obj.data.materials) if mat and mat.name == settings["target"]}
            indices = {i for poly in obj.data.polygons if poly.material_index in slots for i in poly.vertices}
            points = (obj.data.vertices[i].co for i in indices)
        else:
            points = (Vector(corner) for corner in obj.bound_box)
        for point in points:
            world = obj.matrix_world @ point
            for axis in range(3):
                low[axis] = min(low[axis], world[axis])
                high[axis] = max(high[axis], world[axis])
    if not math.isfinite(low.x):
        raise ValueError("Preview target has no visible faces")
    center = (low+high)*.5
    camera = bpy.data.objects.new("Review", bpy.data.cameras.new("Review"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = max(high-low)*1.58
    camera.data.clip_start = camera.data.ortho_scale*.01
    camera.data.clip_end = camera.data.ortho_scale*20
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 6
    scene.cycles.seed = settings["seed"] % (2**31)
    scene.cycles.max_bounces = 1
    scene.cycles.use_denoising = True
    scene.cycles.transparent_max_bounces = 16
    scene.render.resolution_x = scene.render.resolution_y = settings.get("size", 512)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Background")
    scene.world.color = (.15, .18, .235)
    light = bpy.data.objects.new("Key", bpy.data.lights.new("Key", "SUN"))
    light.data.energy = 2
    light.rotation_euler = Vector((.6, .68, -.45)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(light)
    for i, view in enumerate(settings["views"]):
        key = light_vector(view)
        light.rotation_euler = key.to_track_quat("Z", "Y").to_euler()
        for name, record in look["materials"].items():
            toon(bpy.data.materials[name], dest, record, key, settings.get("threshold", False))
        expr = look["expressions"].get(view.get("expression"), {})
        for obj in meshes:
            if obj.data.shape_keys:
                for key in list(obj.data.shape_keys.key_blocks)[1:]:
                    key.value = expr.get("morphs", {}).get(key.name, 0)
        for name, strip in look["atlases"].items():
            tile = expr.get("tiles", {}).get(name, next(iter(strip["tiles"])))
            drawing(bpy.data.materials[name], dest / strip["tiles"][tile])
        bpy.context.view_layer.update()
        strokes = [s for obj in meshes for s in outline(scene, obj, dest, look["materials"])]
        yaw = math.radians(view["yaw"])
        axis = Vector((math.sin(yaw), -math.cos(yaw), 0))
        camera.location = center + axis*camera.data.ortho_scale*3
        camera.rotation_euler = (-axis).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(dest / f"view{i}.png")
        bpy.ops.render.render(write_still=True)
        for stroke in strokes:
            bpy.data.objects.remove(stroke, do_unlink=True)


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))

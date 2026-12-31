"""Headless Cycles pass capture. Called by impostor.bake on a private scene."""
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np


def load_scene(job):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=True)
    if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=job["input"], disable_bone_shape=True):
        raise ValueError("Could not import GLB")
    scene = bpy.context.scene
    scene.frame_set(1)
    graph = bpy.context.evaluated_depsgraph_get()
    materials = set()
    points = []
    for obj in scene.objects:
        if obj.type == "LIGHT":
            obj.hide_render = True
        if obj.type != "MESH" or obj.hide_render or not obj.data.polygons:
            continue
        evaluated = obj.evaluated_get(graph)
        coords = np.empty((len(evaluated.data.vertices), 3), np.float32)
        evaluated.data.vertices.foreach_get("co", coords.ravel())
        transform = np.asarray(evaluated.matrix_world)
        points.append(coords @ transform[:3, :3].T + transform[:3, 3])
        if not obj.material_slots:
            obj.data.materials.append(bpy.data.materials.new("Default"))
        for slot in obj.material_slots:
            if not slot.material:
                slot.material = bpy.data.materials.new("Default")
            materials.add(slot.material)
    if not points:
        raise ValueError("No visible mesh faces in GLB")
    low = np.min([p.min(axis=0) for p in points], axis=0)
    high = np.max([p.max(axis=0) for p in points], axis=0)
    center = (low + high) / 2
    radius = max(float(np.linalg.norm(p - center, axis=1).max()) for p in points)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Expected a finite nonzero bounding sphere")
    # Convert Blender Z-up to the source glTF Y-up coordinates.
    x, y, z = map(float, center)
    bounds = {"bounding_sphere": {"center": [x, z, -y], "radius": radius},
              "pivot": [x, float(low[2]), -y]}
    return scene, materials, Vector(center), radius, bounds


def transfer(tree, src, dst):
    if src.is_linked:
        tree.links.new(src.links[0].from_socket, dst)
    else:
        dst.default_value = src.default_value


def channel(mat, name):
    """Read the importer's actual texture, factor and vertex color graph as unlit data."""
    if mat.node_tree is None:
        mat.use_nodes = True
    tree = mat.node_tree
    new, link = tree.nodes.new, tree.links.new
    shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    unlit = next((n for n in tree.nodes if n.type == "EMISSION" and n.label != "Capture"), None)
    if not shader and not unlit:
        raise ValueError(f"Unsupported GLB material {mat.name}")
    emit = new("ShaderNodeEmission")
    emit.label = "Capture"
    color = emit.inputs["Color"]
    surface = tree.get_output_node("ALL").inputs["Surface"]
    if name == "albedo":
        transfer(tree, shader.inputs["Base Color"] if shader else unlit.inputs["Color"], color)
    elif name == "normal":
        # Pack signed world normals before passing them through an emission closure.
        pack = new("ShaderNodeVectorMath")
        pack.operation = "MULTIPLY_ADD"
        pack.inputs[1].default_value = pack.inputs[2].default_value = (.5, .5, .5)
        if shader and shader.inputs["Normal"].is_linked:
            transfer(tree, shader.inputs["Normal"], pack.inputs[0])
        else:
            link(new("ShaderNodeNewGeometry").outputs["Normal"], pack.inputs[0])
        link(pack.outputs[0], color)
    elif name == "depth":
        link(new("ShaderNodeCameraData").outputs["View Z Depth"], color)
    elif name == "orm":
        pack = new("ShaderNodeCombineColor")
        pack.inputs[0].default_value = pack.inputs[1].default_value = 1
        pack.inputs[2].default_value = 0
        for node in tree.nodes:
            if node.type == "GROUP" and "Occlusion" in node.inputs and node.inputs["Occlusion"].is_linked:
                transfer(tree, node.inputs["Occlusion"], pack.inputs[0])
                break
        if shader:
            transfer(tree, shader.inputs["Roughness"], pack.inputs[1])
            transfer(tree, shader.inputs["Metallic"], pack.inputs[2])
        link(pack.outputs[0], color)
    elif name == "emissive":
        color.default_value = (0, 0, 0, 1)
        if shader:
            transfer(tree, shader.inputs["Emission Color"], color)
            transfer(tree, shader.inputs["Emission Strength"], emit.inputs["Strength"])
    out = emit.outputs[0]
    if shader:
        # Reuse glTF MASK/BLEND alpha on every pass, including metallic surfaces.
        alpha = shader.inputs["Alpha"]
        if alpha.is_linked or alpha.default_value < 1:
            mix = new("ShaderNodeMixShader")
            transfer(tree, alpha, mix.inputs[0])
            link(new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
            link(out, mix.inputs[2])
            out = mix.outputs[0]
        link(out, surface)
    else:
        # Preserve the importer's unlit camera-ray and transparency switches.
        previous = next((n for n in tree.nodes if n.label == "Capture" and n.outputs[0].is_linked), unlit)
        for original in list(previous.outputs[0].links):
            link(out, original.to_socket)


def frame_basis(view):
    x, y, z = view
    eye = Vector((x, -z, y))
    right = Vector((0, 0, 1)).cross(eye)
    if right.length < 1e-6:
        right = Vector((1, 0, 0))
    right.normalize()
    return Matrix((right, eye.cross(right), eye))


def capture(scene, path, name, radius):
    # Float EXR retains signed data and linear depth without display transforms.
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path), check_existing=False)
    width, height = image.size
    buf = np.empty((height, width, 4), np.float32)
    image.pixels.foreach_get(buf.ravel())
    bpy.data.images.remove(image)
    path.unlink()
    if not np.isfinite(buf).all():
        raise ValueError(f"Nonfinite values in {name} pass")
    rgb, alpha = buf[:, :, :3], buf[:, :, 3:]
    rgb /= np.maximum(alpha, 1e-8)  # EXR is premultiplied
    if name == "normal":
        normals = rgb * 2 - 1
        # Orient double-sided geometry toward the viewer, even at grazing angles.
        normals *= np.where(normals[:, :, 2:] < 0, -1, 1)
        normals[:, :, 2] = np.maximum(normals[:, :, 2], 1e-6)
        normals /= np.linalg.norm(normals, axis=2, keepdims=True)
        rgb[:] = normals * .5 + .5
    elif name == "depth":
        rgb[:] = (rgb - 2 * radius) / (2 * radius)
    elif name in ("albedo", "emissive"):
        np.clip(rgb, 0, 1, out=rgb)
        rgb[:] = np.where(rgb <= .0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - .055)
    tile = np.rint(np.clip(buf[::-1], 0, 1) * 255).astype(np.uint8)
    tile[tile[:, :, 3] == 0] = 0
    return tile


def padded(tile, pad):
    """Dilate RGB into transparent neighbors within this cell. Never expand coverage."""
    cell = np.pad(tile, ((pad, pad), (pad, pad), (0, 0)))
    valid = cell[:, :, 3] > 0
    rgb = cell[:, :, :3]
    for _ in range(pad):
        expanded = valid.copy()
        for dst, src in ((np.s_[1:], np.s_[:-1]), (np.s_[:-1], np.s_[1:]),
                         (np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:])):
            fill = valid[src] & ~expanded[dst]
            rgb[dst][fill] = rgb[src][fill]
            expanded[dst] |= fill
        valid = expanded
    return cell


def main(dest):
    job = json.loads((dest / "bake.json").read_text())
    scene, materials, center, radius, bounds = load_scene(job)
    render = scene.render
    render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.seed = job["seed"] % (2 ** 31)
    scene.cycles.samples = job["samples"]
    scene.cycles.max_bounces = 0
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.pixel_filter_type = "BOX"
    render.threads_mode = "FIXED"
    render.threads = job["threads"]
    render.film_transparent = True
    render.use_persistent_data = True
    render.use_compositing = render.use_sequencer = False
    render.image_settings.file_format = "OPEN_EXR"
    render.image_settings.color_mode = "RGBA"
    render.image_settings.color_depth = "32"
    size, pad = job["size"], job["padding"]
    render.resolution_percentage = 100
    grid, rows = job["grid"], job["rows"]
    inner = size - 2 * pad
    render.resolution_x = inner * grid

    # Rotate instances into the camera frame. A single orthographic exposure
    # covers a rectangular batch, so depth, scale and sampling stay registered.
    source = bpy.data.collections.new("Source GLB")
    for obj in list(scene.objects):
        source.objects.link(obj)
        for collection in list(obj.users_collection):
            if collection != source:
                collection.objects.unlink(obj)
    camera = bpy.data.objects.new("Impostor", bpy.data.cameras.new("Orthographic"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.location.z = 3 * radius
    camera.data.ortho_scale = 2 * radius * grid
    camera.data.clip_start = radius * .01
    camera.data.clip_end = radius * 6

    # Limit floating-point render buffers and instance count on larger grids.
    batch = min(rows, max(1, 2048**2 // (grid * inner**2)), max(1, 128 // grid))
    instances = []
    for _ in range(batch * grid):
        instance = bpy.data.objects.new("View", None)
        instance.instance_type = "COLLECTION"
        instance.instance_collection = source
        scene.collection.objects.link(instance)
        instances.append(instance)
    for name in job["passes"]:
        for mat in materials:
            channel(mat, name)
        atlas = np.zeros((size * rows, size * grid, 4), np.uint8)
        for start in range(0, rows, batch):
            count = min(batch, rows - start)
            render.resolution_y = inner * count
            for i, obj in enumerate(instances):
                obj.hide_render = i >= count * grid
                if obj.hide_render:
                    continue
                frame = job["frames"][start * grid + i]
                rotation = frame_basis(frame["direction"])
                offset = Vector((2 * (i % grid) + 1 - grid, count - 1 - 2 * (i // grid), 0)) * radius
                obj.matrix_world = Matrix.Translation(offset - rotation @ center) @ rotation.to_4x4()
            pixels = capture(scene, dest / "frame.exr", name, radius)
            for j in range(count):
                for i in range(grid):
                    x, y = i * size, (j + start) * size
                    tile = pixels[j * inner:(j + 1) * inner, i * inner:(i + 1) * inner]
                    atlas[y:y + size, x:x + size] = padded(tile, pad)
        np.save(dest / name, atlas, allow_pickle=False)
    (dest / "impostor.json").write_text(json.dumps(bounds, allow_nan=False))


main(Path(sys.argv[sys.argv.index("--") + 1]))

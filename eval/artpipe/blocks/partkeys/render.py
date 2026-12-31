"""BlenderSession entry point. Save the rig and independent geometry passes."""

import json
import math
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import Figure


def material(colour, style):
    name = repr(colour)
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*colour, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*colour, 1)
    shader.inputs["Roughness"].default_value = .52
    if style == "realistic":
        nodes = mat.node_tree.nodes
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 125
        noise.inputs["Detail"].default_value = 2
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = .22
        bump.inputs["Distance"].default_value = .003
        mat.node_tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        mat.node_tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])
    return mat


def make_rig(figure, style):
    arm = bpy.data.armatures.new("Figure skeleton")
    rig = bpy.data.objects.new("Figure skeleton", arm)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, part in figure.pieces.items():
        bone = arm.edit_bones.new(name)
        bone.head, bone.tail = part.joint, part.tip
        if part.parent:
            bone.parent = arm.edit_bones[part.parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    rig.select_set(False)
    objects = {}
    for name, part in figure.pieces.items():
        objects[name] = []
        for shape, centre, dims, colour, angles, direction in part.solids:
            if shape == "box":
                bpy.ops.mesh.primitive_cube_add(size=2)
            elif shape == "cone":
                bpy.ops.mesh.primitive_cone_add(vertices=24)
            elif shape == "cylinder":
                bpy.ops.mesh.primitive_cylinder_add(vertices=32)
            else:
                bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16)
            obj = bpy.context.object
            obj.name = name
            obj["part"] = name
            obj.parent = rig
            obj.parent_type = "BONE"
            obj.parent_bone = name
            obj.matrix_parent_inverse = (rig.matrix_world @ arm.bones[name].matrix_local).inverted()
            obj.matrix_parent_inverse.translation -= Vector((0, arm.bones[name].length, 0))
            obj.location = centre
            obj.scale = dims
            obj.rotation_euler = (Vector(direction).to_track_quat("Z", "Y").to_euler()
                                  if direction else Euler(angles))
            obj.data.materials.append(material(colour, style))
            if shape == "box":
                bevel = obj.modifiers.new("Rounded panels", "BEVEL")
                bevel.width = .19
                bevel.segments = 3
                obj.modifiers.new("Panel normals", "WEIGHTED_NORMAL")
            elif shape == "ellipsoid":
                for poly in obj.data.polygons:
                    poly.use_smooth = True
            objects[name].append(obj)
    bpy.context.view_layer.update()
    return rig, objects


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def setup(cfg, objects):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12 if cfg["style"] == "realistic" else 8
    scene.cycles.seed = cfg["seed"]
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = cfg["threads"]
    scene.render.resolution_x = scene.render.resolution_y = cfg["size"]
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.dither_intensity = 0
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Studio fill")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (.58, .68, .83, 1)
    scene.world.node_tree.nodes.get("Background").inputs[1].default_value = .28
    for location, power, width, colour in (
        ((-3, -4, 5), 480, 3.0, (1, .86, .73)),
        ((3, -1, 2.7), 160, 4.0, (.69, .83, 1)),
        ((1, 3, 4), 350, 2.0, (1, .92, .79)),
    ):
        bpy.ops.object.light_add(type="AREA", location=location)
        light = bpy.context.object
        light.data.energy, light.data.size, light.data.color = power, width, colour
        aim(light, (0, 0, .85))
    yaw = math.radians(cfg["yaw"])
    bpy.ops.object.camera_add(location=(4 * math.sin(yaw), -4 * math.cos(yaw), 1.43))
    camera = bpy.context.object
    aim(camera, (0, 0, .93))
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1
    bpy.context.view_layer.update()
    inv = camera.matrix_world.inverted()
    coords = [inv @ obj.matrix_world @ Vector(v)
              for group in objects.values() for obj in group for v in obj.bound_box]
    xmin, ymin = (min(v[i] for v in coords) for i in (0, 1))
    xmax, ymax = (max(v[i] for v in coords) for i in (0, 1))
    camera.location += camera.matrix_world.to_quaternion() @ Vector(((xmin + xmax) / 2, (ymin + ymax) / 2, 0))
    camera.data.ortho_scale = max(xmax - xmin, ymax - ymin) / cfg["occupancy"]
    bpy.context.view_layer.update()
    return scene


def render_evidence(scene, rig, folder):
    """Ray cast closed solids at pixel centres, with and without other pieces."""
    camera = scene.camera
    n = scene.render.resolution_x
    depsgraph = bpy.context.evaluated_depsgraph_get()
    matrix = camera.matrix_world
    rotation = matrix.to_quaternion()
    direction = rotation @ Vector((0, 0, -1))
    scale = camera.data.ortho_scale
    top_left = matrix.translation + rotation @ Vector((-scale / 2, scale / 2, 0))
    dx = rotation @ Vector((scale / n, 0, 0))
    dy = rotation @ Vector((0, -scale / n, 0))
    cols = [dx * (i + .5) for i in range(n)]
    rows = [top_left + dy * (i + .5) for i in range(n)]
    groups = {bone.name: [] for bone in rig.pose.bones}
    for obj in scene.objects:
        if obj.type == "MESH" and obj.parent == rig:
            groups[obj.parent_bone].append(obj)

    def project(p):
        uv = world_to_camera_view(scene, camera, p)
        return [float(uv.x * n), float((1 - uv.y) * n)]

    evidence = {}
    data = {}
    union = np.zeros((n, n), bool)
    windows = {}
    for name, group in groups.items():
        meshes = [obj.evaluated_get(depsgraph) for obj in group]
        projected = np.array([project(obj.matrix_world @ v.co) for obj in meshes for v in obj.data.vertices])
        low = np.maximum(np.floor(projected.min(0)).astype(int) - 1, 0)
        high = np.minimum(np.ceil(projected.max(0)).astype(int) + 1, n)
        windows[name] = (*low, *high)
        for obj in group:
            obj.hide_viewport = True
    for name, group in groups.items():
        for obj in group:
            obj.hide_viewport = False
        bpy.context.view_layer.update()
        x0, y0, x1, y1 = windows[name]
        depth = np.full((y1 - y0, x1 - x0), np.inf, dtype=np.float32)
        for y in range(y0, y1):
            origin = rows[y]
            for x in range(x0, x1):
                ray = origin + cols[x]
                hit, point, _, _, obj, _ = scene.ray_cast(depsgraph, ray, direction)
                if hit:
                    if obj.parent_bone != name:
                        raise RuntimeError(f"Isolation failed for {name}: hit {obj.name}")
                    depth[y - y0, x - x0] = (point - ray).dot(direction)
        for obj in group:
            obj.hide_viewport = True
        union[y0:y1, x0:x1] |= np.isfinite(depth)
        evidence[name] = depth
        bone = rig.pose.bones[name]
        data[name] = {"origin": [int(x0), int(y0)], "parent": bone.parent.name if bone.parent else None,
                      "head_world": list(rig.matrix_world @ bone.head), "tail_world": list(rig.matrix_world @ bone.tail)}

    for group in groups.values():
        for obj in group:
            obj.hide_viewport = False
    bpy.context.view_layer.update()
    # Full-scene pass uses Blender's evaluated scene ray caster, not a composite
    # of the isolated masks. Keep its integer ID pixels for exact comparisons.
    ids = np.zeros((n, n), dtype=np.uint16)
    lookup = {name: i + 1 for i, name in enumerate(groups)}
    ys, xs = np.where(union)
    for y in range(max(0, int(ys.min()) - 1), min(n, int(ys.max()) + 2)):
        for x in range(max(0, int(xs.min()) - 1), min(n, int(xs.max()) + 2)):
            hit, _, _, _, obj, _ = scene.ray_cast(depsgraph, rows[y] + cols[x], direction)
            if hit:
                ids[y, x] = lookup[obj.parent_bone]
    evidence["scene_ids"] = ids
    np.savez_compressed(folder / "geometry_passes.npz", **evidence)
    (folder / "rig.json").write_text(json.dumps({
        "bones": data, "id_order": list(groups), "world_to_camera": [list(row) for row in matrix.inverted()],
        "scale": scale, "size": n,
    }, indent=2) + "\n")


def main():
    folder = Path(sys.argv[-1])
    cfg = json.loads((folder / "request.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig, objects = make_rig(Figure(cfg["model"], cfg["pose"]), cfg["style"])
    scene = setup(cfg, objects)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "figure.blend"), compress=True)
    render_evidence(scene, rig, folder)
    scene.render.filepath = str(folder / "blender_rgba.png")
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

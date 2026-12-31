"""Blender half: separate named nodes with pivots on their axes, one baked clip, GLB, views and film."""
import json
import math
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
import numpy as np

LIGHT = .43  # so much that a matte surface facing the viewer shows its own colour


def linear(code):
    raw = [int(code[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [((c + .055) / 1.055) ** 2.4 if c > .04045 else c / 12.92 for c in raw] + [1.]


def materials(defs):
    out = {}
    for name, spec in defs.items():
        mat = out[name] = bpy.data.materials.new(name)
        mat.use_nodes = True
        slots = mat.node_tree.nodes["Principled BSDF"].inputs
        slots["Base Color"].default_value = mat.diffuse_color = linear(spec["color"])
        slots["Metallic"].default_value = spec["metallic"]
        slots["Roughness"].default_value = spec["roughness"]
    return out


def mesh(row, data, mats):
    name = row["id"]
    me = bpy.data.meshes.new(name)
    vertices, faces = data[f"v_{name}"], data[f"f_{name}"]
    me.from_pydata(vertices.tolist(), [], faces.tolist())
    if f"uv_{name}" in data:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", data[f"uv_{name}"].astype(np.float32).ravel())
    me.materials.append(mats[row["material"]])
    if f"s_{name}" not in data and f"uv_{name}" not in data:
        # Cuts leave triangles without area, whose normals draw lines. Flat faces stay in triangles: one face round a hole loses a piece on the way out.
        bm = bmesh.new()
        bm.from_mesh(me)
        torn = lambda: sum(not e.is_manifold for e in bm.edges)
        before = torn()
        bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges)     # metres
        if any(len(f.verts) > 3 for f in bm.faces):
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
        if torn() <= before:
            bm.to_mesh(me)
        bm.free()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(32))
    me.validate()
    ob = bpy.data.objects.new(name, me)
    if f"s_{name}" not in data:
        me.normals_split_custom_set(even_normals(me).tolist())
    bpy.context.collection.objects.link(ob)
    if f"s_{name}" in data:
        ob.shape_key_add(name="rest")
        key = ob.shape_key_add(name="length")
        key.data.foreach_set("co", data[f"s_{name}"].astype(np.float32).ravel())
        key.slider_min, key.slider_max = -2, 2
    for k, v in row.get("extras", {}).items():
        ob[k] = v
    return ob


def even_normals(me, angle=32, thin=5e-6):
    """One normal per corner: the large faces round it decide, so that a flat face stays flat up to its edge. A sliver has no direction of its own and takes that of its widest neighbour."""
    count = len(me.polygons)
    normal, area = np.empty(3 * count), np.empty(count)
    me.polygons.foreach_get("normal", normal), me.polygons.foreach_get("area", area)
    normal = normal.reshape(-1, 3)
    edges = {}
    for face in me.polygons:
        for key in face.edge_keys:
            edges.setdefault(key, []).append(face.index)
    points = np.array([v.co for v in me.vertices])
    long = np.array([max(np.linalg.norm(points[a] - points[b]) for a, b in face.edge_keys) for face in me.polygons])
    wide = 2 * area / np.maximum(long, 1e-12)
    # Up to eight times that when it is over a hundred times as long: a cut's own error already tilts it visibly.
    sliver = (wide < thin) | (wide < 8 * thin) & (long > 100 * wide)
    for _ in range(40):
        left = np.flatnonzero(sliver)
        if not len(left):
            break
        for f in left:
            near = [k for key in me.polygons[f].edge_keys for k in edges[key] if k != f and not sliver[k]]
            if near:
                normal[f], sliver[f], area[f] = normal[max(near, key=lambda k: area[k])], False, 0.
    # A small face that leans by less than two degrees against one twenty times its size belongs to it.
    big = area.copy()
    for _ in range(6):
        for face in me.polygons:
            f = face.index
            near = [k for key in face.edge_keys for k in edges[key] if big[k] > 20 * area[f] and big[k] > big[f] and normal[k] @ normal[f] > math.cos(math.radians(2))]
            if near:
                k = max(near, key=lambda k: big[k])
                normal[f], big[f] = normal[k], big[k]
    around = [[] for _ in me.vertices]
    for face in me.polygons:
        for v in face.vertices:
            around[v].append(face.index)
    around, limit, out = [np.array(a, int) for a in around], math.cos(math.radians(angle)), np.empty((len(me.loops), 3))
    for face in me.polygons:
        for loop in face.loop_indices:
            near = around[me.loops[loop].vertex_index]
            near = near[normal[near] @ normal[face.index] > limit]
            way = (normal[near] * area[near, None] ** 2).sum(0)
            size = np.linalg.norm(way)
            out[loop] = way / size if size > 0 else normal[face.index]
    return out


def seen_from(shot, points):
    """Where points lie in a shot, in pixels from its upper left corner."""
    wide, high = shot["size"]
    place = np.array(shot["place"])
    p = (points - place[:3, 3]) @ place[:3, :3]
    across = p[:, :2] / shot["span"] if "span" in shot else p[:, :2] / -p[:, 2:] / (2 * math.tan(shot["angle"] / 2))
    across = across - np.array(shot.get("shift", (0, 0)))
    return np.stack([wide / 2 + across[:, 0] * wide, high / 2 - across[:, 1] * wide], 1)


def lay(ob, marks, shot, place, dest):
    """Lay the drawn front on the faces that look at its camera."""
    me = ob.data
    plain = me.materials[0]
    mat = plain.copy()
    mat.name = f"{plain.name}_{ob.name}"
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    slots = nodes["Principled BSDF"].inputs
    for key, space in (("color", "sRGB"), ("surface", "Non-Color")):
        image = nodes.new("ShaderNodeTexImage")
        image.image = bpy.data.images.load(str(dest / marks[key]))
        image.image.colorspace_settings.name = space
        image.image.pack()
        image.extension = "EXTEND"
        if key == "color":
            links.new(image.outputs[0], slots["Base Color"])
        else:
            split = nodes.new("ShaderNodeSeparateColor")
            links.new(image.outputs[0], split.inputs[0])
            links.new(split.outputs[1], slots["Roughness"])
            links.new(split.outputs[2], slots["Metallic"])
    me.materials.append(mat)
    points = np.array([v.co for v in me.vertices]) @ place[:3, :3].T + place[:3, 3]
    x0, y0, x1, y1 = marks["box"]
    uv = (seen_from(shot, points) - [x0, y0]) / [x1 - x0, y1 - y0]
    layer = me.uv_layers.new(name="UVMap")
    camera = np.array(shot["place"])
    for face in me.polygons:
        normal = place[:3, :3] @ np.array(face.normal)
        to = camera[:3, 2] if "span" in shot else camera[:3, 3] - points[face.vertices[0]]
        if normal @ to / np.linalg.norm(to) > .3:
            face.material_index = 1
        for loop in face.loop_indices:
            u, v = uv[me.loops[loop].vertex_index]
            layer.data[loop].uv = (float(u), float(1 - v))


def surroundings(wide=512):
    """What bright metal mirrors: a room with a lit ceiling panel, two tall lamps, pale walls and a darker floor. Row 0 looks down."""
    high = wide // 2
    u, v = np.meshgrid((np.arange(wide) + .5) / wide, (np.arange(high) + .5) / high)
    turn, up = (u - .5) * 2 * np.pi, (v - .5) * np.pi
    x, y, z = -np.cos(turn) * np.cos(up), np.sin(turn) * np.cos(up), np.sin(up)

    def soft(t):
        return 1 / (1 + np.exp(-np.clip(t, -40, 40)))
    room = .1 + .26 * soft((z + .05) / .06) + .12 * soft((-y - .3) / .2)
    room = room + 2.2 * soft((z - .62) / .05) * soft((.75 - abs(x)) / .06)
    for side, power in ((-1, 3.4), (1, 1.8)):
        room = room + power * soft((.26 - abs(np.arctan2(side * x, -y) - .95)) / .03) * soft((.6 - abs(z - .1)) / .08)
    tint = np.array([1., .99, .97])
    return np.dstack([room[..., None] * tint, np.ones((high, wide))]).astype(np.float32)


def animate(objects, job, data):
    frames = job["frames"]
    scene = bpy.context.scene
    scene.render.fps = job["fps"]
    scene.frame_start, scene.frame_end = 0, frames
    for row in job["parts"]:
        ob = objects[row["id"]]
        ob.rotation_mode = "QUATERNION"
        local = data[f"m_{row['id']}"]
        last, keys = None, []
        for f in range(frames + 1):
            place, turn, _ = Matrix(local[f].tolist()).decompose()
            if last is not None and turn.dot(last) < 0:
                turn.negate()
            last = turn
            keys.append((place, turn))
        ob.location, ob.rotation_quaternion = keys[0]
        if np.abs(local - local[0]).max() > 1e-9:
            for f, (place, turn) in enumerate(keys):
                ob.location, ob.rotation_quaternion = place, turn
                ob.keyframe_insert("location", frame=f)
                ob.keyframe_insert("rotation_quaternion", frame=f)
        if f"k_{row['id']}" in data:
            key = ob.data.shape_keys.key_blocks["length"]
            for f, value in enumerate(data[f"k_{row['id']}"]):
                key.value = value
                key.keyframe_insert("value", frame=f)
    for action in bpy.data.actions:
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        for point in curve.keyframe_points:
                            point.interpolation = "LINEAR"


def studio(job):
    scene = bpy.context.scene
    render, cycles = scene.render, scene.cycles
    render.engine, cycles.device = "CYCLES", "CPU"
    cycles.use_denoising, cycles.max_bounces, cycles.seed = True, 4, 1
    render.threads_mode, render.threads = "FIXED", job["threads"]
    render.use_persistent_data = True
    render.resolution_percentage = 100
    render.film_transparent = True
    render.image_settings.file_format, render.image_settings.color_mode = "PNG", "RGBA"
    scene.view_settings.view_transform = "Standard"
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (.8, .82, .85, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = .55 * LIGHT
    # Mirrors see a room, matt surfaces keep the even light by which their colour was set.
    nodes, links = world.node_tree.nodes, world.node_tree.links
    room = surroundings()
    image = bpy.data.images.new("room", room.shape[1], room.shape[0], float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(room.ravel())
    image.pack()
    around, mirror, path, mix = (nodes.new(f"ShaderNode{n}") for n in ("TexEnvironment", "Background", "LightPath", "MixShader"))
    around.image = image
    links.new(around.outputs[0], mirror.inputs[0])
    links.new(path.outputs["Is Glossy Ray"], mix.inputs[0])
    links.new(nodes["Background"].outputs[0], mix.inputs[1])
    links.new(mirror.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes["World Output"].inputs[0])
    size, middle = job["radius"], Vector(job["middle"])
    lamps = []
    for name, way, power, wide in (("key", (-1.2, -1.6, 1.8), 420, 1.6), ("fill", (1.9, -1.1, .7), 150, 2.4), ("rim", (.4, 1.8, 1.6), 300, 1.6)):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.size = power * LIGHT * size * size, wide * size
        lamp = bpy.data.objects.new(name, data)
        lamp.location = middle + Vector(way) * size * 1.6
        lamp.rotation_euler = (middle - lamp.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lamp)
        lamp.visible_glossy = False     # mirrors see the lamps of the room, not these
        lamps.append(lamp)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    bpy.context.collection.objects.link(camera)
    scene.camera = camera
    return camera


def clay():
    """Plain light grey for renders that a picture is drawn over."""
    mat = bpy.data.materials.get("clay") or bpy.data.materials.new("clay")
    mat.use_nodes = True
    slots = mat.node_tree.nodes["Principled BSDF"].inputs
    slots["Base Color"].default_value, slots["Roughness"].default_value = (.45, .45, .45, 1), .8
    return mat


def shoot(camera, shot, out):
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = shot["size"]
    scene.cycles.samples = shot.get("samples", 24)
    lens = camera.data
    camera.matrix_world = Matrix(shot["place"])
    lens.sensor_fit = "HORIZONTAL"
    lens.clip_start, lens.clip_end = shot["clip"]
    if "span" in shot:
        lens.type, lens.ortho_scale = "ORTHO", shot["span"]
    else:
        lens.type, lens.angle = "PERSP", shot["angle"]
    lens.shift_x, lens.shift_y = shot.get("shift", (0, 0))
    bpy.context.view_layer.material_override = clay() if shot.get("clay") else None
    only = shot.get("only")
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            ob.hide_render = bool(only) and ob.name != only
    for i, f in enumerate(shot.get("frames", [0])):
        scene.frame_set(f)
        if "places" in shot:
            camera.matrix_world = Matrix(shot["places"][i])
        scene.render.filepath = str(out / (f"{shot['name']}-{f:04d}.png" if "frames" in shot else f"{shot['name']}.png"))
        bpy.ops.render.render(write_still=True)


def main(dest):
    job, data = json.loads((dest / "scene.json").read_text()), np.load(dest / "scene.npz")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats = materials(job["materials"])
    objects = {row["id"]: mesh(row, data, mats) for row in job["parts"]}
    for row in job["parts"]:
        if row["parent"] != "ground":
            objects[row["id"]].parent = objects[row["parent"]]
            objects[row["id"]].matrix_parent_inverse = Matrix.Identity(4)
    for name, row in job.get("marks", {}).get("parts", {}).items():
        if not objects[name].data.uv_layers:
            lay(objects[name], row, job["marks"]["shot"], data[f"w_{name}"], dest)
    animate(objects, job, data)
    bpy.context.scene.frame_set(0)
    bpy.context.scene.name = job["name"]
    bpy.ops.export_scene.gltf(filepath=str(dest / "machine.glb"), export_format="GLB", export_yup=True, export_apply=False,
                              export_animations=True, export_animation_mode="ACTIVE_ACTIONS", export_nla_strips_merged_animation_name="cycle",
                              export_frame_range=True, export_force_sampling=True, export_extras=True, export_morph=True)
    if job["shots"]:
        camera = studio(job)
        (dest / "shots").mkdir(exist_ok=True)
        for shot in job["shots"]:
            shoot(camera, shot, dest / "shots")


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))

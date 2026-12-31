"""Inside Blender: lit pictures of GLB models for the sample report, on a neutral ground, as large as the frame.

Spec (a JSON file after --): {"jobs": [{"models": [paths], "out": picture, "yaw", "pitch", "frames": n, "clip", "wire"}]}.
Several models stand side by side at one scale. "with": [paths] are drawn at their own place beside the first ones, "over"
draws `models` see-through over these, and "apart" pulls models from their common middle. "at" is a moment of the clip,
"bones" shows the skeleton inside. With `frames` the pictures are OUT-000.png and so on: the model's
own animation if it has one, else one turn around it. {"material": {"albedo", "normal", "roughness", "metallic"}} shows
maps on a ball and a wall, {"sky": picture} three balls in surroundings."""
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

SPEC = json.loads(Path(sys.argv[-1]).read_text())


def bounds(objects):
    deps, points = bpy.context.evaluated_depsgraph_get(), []
    for obj in objects:
        thing = obj.evaluated_get(deps)
        mesh = thing.to_mesh()
        step = max(1, len(mesh.vertices) // 4000)
        points += [thing.matrix_world @ v.co for v in list(mesh.vertices)[::step]]
        thing.to_mesh_clear()
    return points


def light(name, energy, way, angle):
    lamp = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
    lamp.data.energy, lamp.data.angle = energy, math.radians(angle)
    lamp.rotation_euler = Vector(way).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(lamp)


def shapes(objects):
    return [o for o in objects if o.type == "MESH" and o.visible_get() and o.data.vertices]


def bring(paths):
    """The objects of each file, without the shapes the importer adds for bones."""
    scene, groups = bpy.context.scene, []
    for path in paths:
        before = set(scene.objects)
        bpy.ops.import_scene.gltf(filepath=path)
        groups.append([o for o in scene.objects if o not in before])
    return groups


def glass(objects):
    """One clear colour, so that what is inside can be seen."""
    paint = bpy.data.materials.new("Glass")
    paint.use_nodes = True
    skin = paint.node_tree.nodes["Principled BSDF"]
    skin.inputs["Base Color"].default_value, skin.inputs["Alpha"].default_value = (.05, .35, .9, 1), .28
    reach = max(max(o.dimensions) for o in objects)
    for obj in objects:
        lift = obj.modifiers.new("Lift", "DISPLACE")  # a skin that touches the model would flicker
        lift.strength, lift.mid_level = reach * .008 / max(1e-9, sum(abs(v) for v in obj.matrix_world.to_scale()) / 3), 0
        obj.data.materials.clear()
        obj.data.materials.append(paint)
        obj.visible_shadow = False


def skeleton(objects):
    """Balls at the joints and sticks between them, for each skeleton."""
    bpy.context.view_layer.update()
    paint = bpy.data.materials.new("Bone")
    paint.use_nodes = True
    paint.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1, .22, .01, 1)
    thick = max(max(o.dimensions) for o in shapes(objects)) * .006
    for rig in [o for o in objects if o.type == "ARMATURE"]:
        for bone in rig.pose.bones:
            here = rig.matrix_world @ bone.head
            bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=thick * 1.7, location=here)
            bpy.context.object.data.materials.append(paint)
            for child in bone.children:
                way = rig.matrix_world @ child.head - here
                if way.length > thick:
                    bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=thick * 1.3, radius2=thick * .6, depth=way.length,
                                                    location=here + way / 2, rotation=way.to_track_quat("Z", "Y").to_euler())
                    bpy.context.object.data.materials.append(paint)


def cull(objects):
    """Drawn outlines are shells turned inside out: their near side must stay clear, as in a game."""
    for paint in {s.material for o in objects for s in o.material_slots if s.material and s.material.name.endswith(" outline")}:
        nodes, links = paint.node_tree.nodes, paint.node_tree.links
        end = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
        mix, side, clear = nodes.new("ShaderNodeMixShader"), nodes.new("ShaderNodeNewGeometry"), nodes.new("ShaderNodeBsdfTransparent")
        before = end.inputs["Surface"].links[0].from_socket
        links.new(side.outputs["Backfacing"], mix.inputs[0])
        links.new(before, mix.inputs[1])
        links.new(clear.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], end.inputs["Surface"])
        for obj in objects:
            if paint.name in obj.material_slots:
                obj.visible_shadow = False


def middle(objects):
    points = bounds(objects)
    return Vector([(min(p[i] for p in points) + max(p[i] for p in points)) / 2 for i in range(3)])


def surface(maps):
    """A ball and a block that wear a set of maps, so that relief and gloss show in the light."""
    paint = bpy.data.materials.new("Surface")
    paint.use_nodes = True
    nodes, links = paint.node_tree.nodes, paint.node_tree.links
    skin, place, spread = nodes["Principled BSDF"], nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping")
    spread.inputs["Scale"].default_value = (2, 2, 2)
    links.new(place.outputs["UV"], spread.inputs["Vector"])
    for name, plug in (("albedo", "Base Color"), ("roughness", "Roughness"), ("metallic", "Metallic"), ("normal", "Normal")):
        if name not in maps:
            continue
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(maps[name])
        links.new(spread.outputs["Vector"], node.inputs["Vector"])
        if name != "albedo":
            node.image.colorspace_settings.name = "Non-Color"
        out = node.outputs["Color"]
        if name == "normal":
            bump = nodes.new("ShaderNodeNormalMap")
            links.new(out, bump.inputs["Color"])
            out = bump.outputs["Normal"]
        links.new(out, skin.inputs[plug])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=1, location=(-1.2, 0, 1))
    ball = bpy.context.object
    for at in ball.data.uv_layers.active.data:
        at.uv.x *= 2
    bpy.ops.object.shade_smooth()
    bpy.ops.mesh.primitive_plane_add(size=2, location=(1.2, 0, 1), rotation=(math.pi / 2, 0, 0))
    for thing in (ball, bpy.context.object):
        thing.data.materials.append(paint)


def render(job):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene, right = bpy.context.scene, 0.
    if job.get("sky"):
        return under_sky(job)
    if job.get("material"):
        surface(job["material"])
        job.setdefault("models", [])
        job.setdefault("yaw", 14)
    groups = bring(job["models"])
    if job.get("over") or job.get("bones"):
        glass(shapes(o for g in groups for o in g))
    bring(job.get("over", []) + job.get("with", []))
    cull(shapes(scene.objects))
    keys = [o.data.shape_keys for o in shapes(scene.objects) if o.type == "MESH" and o.data.shape_keys]
    driven = [o for o in [*scene.objects, *keys] if o.animation_data]  # a face moves by its shape keys
    moving = [t for o in driven for t in o.animation_data.nla_tracks]
    clips = sorted({t.name for t in moving})
    clip = job.get("clip") if job.get("clip") in clips else next((c for c in clips if "walk" in c.lower()), clips[0] if clips else None)
    count, last, moment = job.get("frames", 0), 0, job.get("at")
    if job.get("clip") and count and not clips:
        raise ValueError(f"no clip {job['clip']}: nothing in this model moves")
    for o in driven:
        o.animation_data.action = None
        for t in o.animation_data.nla_tracks:
            t.mute = not count and moment is None or t.name != clip
            if not t.mute:
                last = max([last, *(s.frame_end for s in t.strips)])
    scene.frame_set(0)
    if job.get("apart"):
        bpy.context.view_layer.update()
        whole = middle(shapes(scene.objects))
        for new in groups:
            away = (middle(shapes(new)) - whole) * job["apart"]
            for o in new:
                if o.parent is None:
                    o.location += away
    elif len(groups) > 1:
        for new in groups:
            bpy.context.view_layer.update()
            points = bounds(shapes(new))
            low, high = min(p.x for p in points), max(p.x for p in points)
            deep, under = sum(p.y for p in points) / len(points), min(p.z for p in points)
            for o in new:
                if o.parent is None:
                    o.location += Vector((right - low, -deep, -under))
            right += (high - low) * 1.12
    if job.get("eye"):
        return photograph(job)
    if job.get("bones"):
        skeleton(list(scene.objects))
    for obj in shapes(scene.objects):
        if job.get("wire"):
            plain = bpy.data.materials.new("Plain")  # without colours the lines can be seen
            plain.use_nodes = True
            plain.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.72, .68, .6, 1)
            for slot in obj.material_slots or (None,):
                if slot:
                    slot.material = plain
                else:
                    obj.data.materials.append(plain)
            line = bpy.data.materials.new("Line")
            line.use_nodes = True
            line.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.01, .02, .05, 1)
            obj.data.materials.append(line)
            size = max(obj.dimensions)
            wire = obj.modifiers.new("Wire", "WIREFRAME")
            wire.use_replace, wire.use_even_offset, wire.material_offset = False, False, len(obj.data.materials)
            wire.thickness = size * .0022 / max(1e-9, sum(abs(v) for v in obj.matrix_world.to_scale()) / 3)  # in the units of the mesh
    bpy.context.view_layer.update()
    points = []
    for f in ([last * moment] if moment is not None else [0, last * .25, last * .5, last * .75] if count and last else [0]):
        scene.frame_set(int(f))
        points += bounds(shapes(scene.objects))
    under = min(p.z for p in points)
    low = Vector([min(p[i] for p in points) for i in range(3)])
    high = Vector([max(p[i] for p in points) for i in range(3)])
    centre, size = (low + high) / 2, (high - low).length
    bpy.ops.mesh.primitive_plane_add(size=size * 60, location=(centre.x, centre.y, under - size * .001))
    ground = bpy.data.materials.new("Ground")
    ground.use_nodes = True
    ground.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.42, .43, .45, 1)
    ground.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 1
    bpy.context.object.data.materials.append(ground)
    camera = bpy.data.objects.new("View", bpy.data.cameras.new("View"))
    scene.collection.objects.link(camera)
    scene.camera, camera.data.lens = camera, 70
    camera.data.clip_start, camera.data.clip_end = size * .01, size * 200
    wide, tall = job.get("size", [800, 600])
    half = math.tan(camera.data.angle / 2)
    pitch = math.radians(job.get("pitch", 18))

    def look(yaw):
        """Turn to `yaw`, then move until every point just fits."""
        a = math.radians(yaw)
        back = Vector((math.sin(a) * math.cos(pitch), -math.cos(a) * math.cos(pitch), math.sin(pitch)))
        turn = (-back).to_track_quat("-Z", "Y")
        side, up = turn @ Vector((1, 0, 0)), turn @ Vector((0, 1, 0))
        aim = centre.copy()
        for _ in range(4):
            rel = [p - aim for p in points]
            far = max(max(abs(v.dot(side)), abs(v.dot(up)) * wide / tall) / (half * .92) + v.dot(back) for v in rel)
            spots = [(v.dot(side) / (far - v.dot(back)), v.dot(up) / (far - v.dot(back))) for v in rel]
            aim += side * far * (min(s[0] for s in spots) + max(s[0] for s in spots)) / 2
            aim += up * far * (min(s[1] for s in spots) + max(s[1] for s in spots)) / 2
        camera.location, camera.rotation_euler = aim + back * far, turn.to_euler()

    daylight()
    finish(job)
    out, yaw = Path(job["out"]), job.get("yaw", 32)
    for i in range(count or 1):
        look(yaw + (360 * i / count if count and not last else 0))
        if last and moment is None:
            scene.frame_set(int(last * i / count))
        scene.render.filepath = str(out.with_name(f"{out.stem}-{i:03d}.png") if count else out)
        bpy.ops.render.render(write_still=True)


def daylight(strength=1.):
    light("Key", 3.2 * strength, (.55, .75, -.8), 12)
    light("Fill", .8 * strength, (-.8, .5, -.3), 60)
    light("Rim", 1.2 * strength, (-.3, -.9, -.5), 20)
    world = bpy.context.scene.world = bpy.data.worlds.new("Room")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (.75, .8, .88, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = .55


def photograph(job):
    """What a camera at `eye` sees when it looks at `aim` (glTF axes, metres). `focal` is in pixels."""
    scene = bpy.context.scene
    eye, aim = (Vector((v[0], -v[2], v[1])) for v in (job["eye"], job["aim"]))
    camera = scene.camera = bpy.data.objects.new("View", bpy.data.cameras.new("View"))
    scene.collection.objects.link(camera)
    camera.data.sensor_width, camera.data.lens = 36, job["focal"] * 36 / job["size"][0]
    camera.data.clip_start = .01
    camera.location, camera.rotation_euler = eye, (aim - eye).to_track_quat("-Z", "Y").to_euler()
    daylight(.8)
    finish(job)
    bpy.ops.render.render(write_still=True)


def under_sky(job):
    """A picture of the whole surroundings, used as the light and background of a chrome, a clay and a glossy ball."""
    scene = bpy.context.scene
    for i, (metal, rough, tone) in enumerate(((1, .03, .9), (0, .9, .55), (0, .15, .12))):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=1, location=(2.3 * (i - 1), 0, 0))
        bpy.ops.object.shade_smooth()
        paint = bpy.data.materials.new("Ball")
        paint.use_nodes = True
        skin = paint.node_tree.nodes["Principled BSDF"]
        for name, value in (("Metallic", metal), ("Roughness", rough), ("Base Color", (tone, tone, tone, 1))):
            skin.inputs[name].default_value = value
        bpy.context.object.data.materials.append(paint)
    world = scene.world = bpy.data.worlds.new("Sky")
    world.use_nodes = True
    node = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    node.image = bpy.data.images.load(job["sky"])
    world.node_tree.links.new(node.outputs["Color"], world.node_tree.nodes["Background"].inputs[0])
    camera = scene.camera = bpy.data.objects.new("View", bpy.data.cameras.new("View"))
    scene.collection.objects.link(camera)
    camera.data.lens = 28
    pitch, yaw = math.radians(job.get("pitch", 8)), math.radians(job.get("yaw", 32))
    camera.location = Vector((0, -8, 8 * math.tan(pitch)))
    camera.rotation_euler = (math.pi / 2 - pitch * .4, 0, 0)
    node.texture_mapping.rotation = (0, 0, yaw)
    finish(job)
    bpy.ops.render.render(write_still=True)


def finish(job):
    scene = bpy.context.scene
    scene.render.engine, scene.cycles.device = "CYCLES", "CPU"
    scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.max_bounces = job.get("samples", 24), True, 4
    scene.render.threads_mode, scene.render.threads = "FIXED", SPEC.get("threads", 4)
    scene.render.resolution_x, scene.render.resolution_y = job.get("size", [800, 600])
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format, scene.render.filepath = "PNG", str(job["out"])


for job in SPEC["jobs"]:
    try:
        render(job)
        print("VIEW OK", job["out"], flush=True)
    except Exception as exc:  # the next picture may still work
        print("VIEW FAIL", job["out"], type(exc).__name__, exc, flush=True)

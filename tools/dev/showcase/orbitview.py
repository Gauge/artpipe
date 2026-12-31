"""Review-only Blender helper: orbit stills of static GLB assets (kits, terrain, foliage, LODs).

Run inside Blender: blender -b --factory-startup --python orbitview.py -- spec.json
spec: jobs [{model, out, prefix?, elevation?, yaws?, lens?, margin?}], size, samples, elevation, yaws, background.
Writes PREFIX###.png per yaw (degrees) and PREFIXsheet.png is built outside Blender.
"""
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

spec = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())


def bounds(meshes):
    low, high = Vector((math.inf,) * 3), Vector((-math.inf,) * 3)
    deps = bpy.context.evaluated_depsgraph_get()
    for obj in meshes:
        ev = obj.evaluated_get(deps)
        mesh = ev.to_mesh()
        for v in mesh.vertices:
            w = ev.matrix_world @ v.co
            for a in range(3):
                low[a], high[a] = min(low[a], w[a]), max(high[a], w[a])
        ev.to_mesh_clear()
    return low, high


def render(job):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    if "layout" in job:
        # Review layout only: place stand-alone GLBs by glTF coordinates (x, y up, z) and rotation about Y.
        for item in job["layout"]:
            before = set(scene.objects)
            bpy.ops.import_scene.gltf(filepath=item["model"])
            new = [o for o in scene.objects if o not in before]
            pivot = bpy.data.objects.new("place", None)
            scene.collection.objects.link(pivot)
            for o in new:
                if o.parent is None:
                    o.parent = pivot
            x, y, z = item.get("at", (0, 0, 0))
            pivot.location = (x, -z, y)
            pivot.rotation_euler = (0, 0, math.radians(item.get("turn", 0)))
        bpy.context.view_layer.update()
        if job.get("export"):
            bpy.ops.export_scene.gltf(filepath=job["export"], export_format="GLB")
    else:
        bpy.ops.import_scene.gltf(filepath=job["model"])
    for o in scene.objects:
        if o.animation_data:
            o.animation_data.action = None
            for t in o.animation_data.nla_tracks:
                t.mute = True
    meshes = [o for o in scene.objects if o.type == "MESH" and o.visible_get()]
    low, high = bounds(meshes)
    center, size = (low + high) * .5, high - low
    radius = max(size.length * .5, 1e-3)
    camera = bpy.data.objects.new("Review", bpy.data.cameras.new("Review"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.lens = job.get("lens", spec.get("lens", 50))
    fov = camera.data.angle
    dist = radius * job.get("margin", spec.get("margin", 1.1)) / math.sin(fov / 2)
    camera.data.clip_start, camera.data.clip_end = dist * .01, dist * 10
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = spec.get("samples", 12)
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.render.resolution_x = scene.render.resolution_y = spec.get("size", 1024)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.color = tuple(spec.get("background", (.42, .47, .55)))
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 3
    sun.rotation_euler = Vector((.5, .7, -.6)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(sun)
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    elev = math.radians(job.get("elevation", spec.get("elevation", 25)))
    for yaw_deg in job.get("yaws", spec.get("yaws", list(range(0, 360, 45)))):
        yaw = math.radians(yaw_deg)
        # glTF imports +Y up as Blender +Z up; yaw 0 looks along +Y (the asset's front faces -Y).
        axis = Vector((math.sin(yaw) * math.cos(elev), -math.cos(yaw) * math.cos(elev), math.sin(elev)))
        camera.location = center + axis * dist
        camera.rotation_euler = (-axis).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out / f"{job.get('prefix', 'orbit-')}{int(yaw_deg) % 360:03d}.png")
        bpy.ops.render.render(write_still=True)
    (out / f"{job.get('prefix', 'orbit-')}info.json").write_text(json.dumps(
        dict(model=job.get("model") or job.get("export"), center=list(center), size=list(size), meshes=len(meshes))))


for job in spec["jobs"]:
    try:
        render(job)
        print("ORBIT OK", job.get("model") or job.get("export"), flush=True)
    except Exception as exc:  # keep going; the log names the failure
        print("ORBIT FAIL", job.get("model") or job.get("export"), exc, flush=True)

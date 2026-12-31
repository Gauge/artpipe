"""Review-only Blender helper: toon-shaded stills and animation frames of a charlook model.

Reuses charlook's review shading (tools/artpipe/capabilities/charlook/scene.py) so frames match the
charlook previews. Run inside Blender: blender -b --factory-startup --python animview.py -- spec.json
spec: model, look (charlook step folder), out, size, samples, target (material or null), margin,
      yaws, elevation, expression, outline, clip ({name, fps, start, end} or null), prefix.
"""
import importlib.util
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

spec = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
lib = importlib.util.spec_from_file_location("charlook_scene", spec["charlook_scene"])
cl = importlib.util.module_from_spec(lib)
lib.loader.exec_module(cl)

look_dir = Path(spec["look"])
look = json.loads((look_dir / "look.json").read_text())
out = Path(spec["out"])
out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=spec["model"], import_shading="NORMALS")
scene = bpy.context.scene
meshes = [o for o in scene.objects if o.type == "MESH" and not o.hide_render and o.visible_get()]
for name, record in look["materials"].items():
    if name in bpy.data.materials:
        cl.toon(bpy.data.materials[name], look_dir, record, cl.light_vector({}))


def select_clip(name):
    """Solo one glTF animation on every object and shape-key block."""
    owners = [o for o in scene.objects if o.animation_data] + [
        o.data.shape_keys for o in meshes if o.data.shape_keys and o.data.shape_keys.animation_data]
    found = False
    for owner in owners:
        ad = owner.animation_data
        ad.action = None
        for track in ad.nla_tracks:
            hit = track.name == name or track.name.startswith(name + "_") or any(
                s.action and (s.action.name == name or s.action.name.startswith(name + "_")) for s in track.strips)
            track.mute = not hit
            found |= hit
    return found


clip = spec.get("clip")
if clip and not select_clip(clip["name"]):
    names = sorted({t.name for o in scene.objects if o.animation_data for t in o.animation_data.nla_tracks})
    raise SystemExit(f"clip {clip['name']} not found in {names}")
if not clip:
    for o in list(scene.objects) + [m.data.shape_keys for m in meshes if m.data.shape_keys]:
        if o is not None and o.animation_data:
            o.animation_data.action = None
            for t in o.animation_data.nla_tracks:
                t.mute = True

def apply_expression(name):
    expr = look["expressions"].get(name or "", {})
    for atlas, strip in look["atlases"].items():
        tile = expr.get("tiles", {}).get(atlas, next(iter(strip["tiles"])))
        cl.drawing(bpy.data.materials[atlas], look_dir / strip["tiles"][tile])
    if not clip:
        for obj in meshes:
            if obj.data.shape_keys:
                for key in list(obj.data.shape_keys.key_blocks)[1:]:
                    key.value = expr.get("morphs", {}).get(key.name, 0)


apply_expression(spec.get("expression"))

fps = clip.get("fps", 30) if clip else 30
scene.render.fps = fps
times = [0.0]
still = spec.get("still", False)
if clip and not still:
    n = max(1, int(round((clip["end"] - clip.get("start", 0)) * fps)))
    times = [clip.get("start", 0) + i / fps for i in range(n)]
elif clip:
    times = [clip.get("start", 0)]


def set_time(t):
    frame = t * fps
    scene.frame_set(int(math.floor(frame)), subframe=frame - math.floor(frame))


def bounds(target):
    low, high = Vector((math.inf,) * 3), Vector((-math.inf,) * 3)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in meshes:
        ev = obj.evaluated_get(depsgraph)
        mesh = ev.to_mesh()
        if target:
            slots = {i for i, mat in enumerate(mesh.materials) if mat and mat.name == target}
            idx = {i for p in mesh.polygons if p.material_index in slots for i in p.vertices}
        else:
            idx = range(len(mesh.vertices))
        for i in idx:
            w = ev.matrix_world @ mesh.vertices[i].co
            for a in range(3):
                low[a], high[a] = min(low[a], w[a]), max(high[a], w[a])
        ev.to_mesh_clear()
    return low, high


samples = [times[0]] if (not clip or still) else [times[int(k * (len(times) - 1) / 4)] for k in range(5)]
low, high = Vector((math.inf,) * 3), Vector((-math.inf,) * 3)
for t in samples:
    set_time(t)
    a, b = bounds(spec.get("target"))
    for k in range(3):
        low[k], high[k] = min(low[k], a[k]), max(high[k], b[k])
center = (low + high) * .5
center.z += spec.get("lift", 0) * (high - low).z
camera = bpy.data.objects.new("Review", bpy.data.cameras.new("Review"))
scene.collection.objects.link(camera)
scene.camera = camera
camera.data.type = "ORTHO"
camera.data.ortho_scale = max(high - low) * spec.get("margin", 1.15)
camera.data.clip_start = camera.data.ortho_scale * .01
camera.data.clip_end = camera.data.ortho_scale * 40
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = spec.get("samples", 6)
scene.cycles.seed = spec.get("seed", 1)
scene.cycles.max_bounces = 1
scene.cycles.use_denoising = spec.get("denoise", True)
scene.cycles.transparent_max_bounces = 16
scene.render.resolution_x = scene.render.resolution_y = spec.get("size", 1024)
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = spec.get("transparent", False)
scene.view_settings.view_transform = "Standard"
scene.world = bpy.data.worlds.new("Background")
scene.world.color = tuple(spec.get("background", (.15, .18, .235)))
light = bpy.data.objects.new("Key", bpy.data.lights.new("Key", "SUN"))
light.data.energy = 2
light.rotation_euler = Vector((.6, .68, -.45)).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(light)

frame = 0
elev = math.radians(spec.get("elevation", 0))
for exname in spec.get("expressions", [spec.get("expression")]):
  apply_expression(exname)
  for t in times:
    set_time(t)
    bpy.context.view_layer.update()
    strokes = [s for obj in meshes for s in cl.outline(scene, obj, look_dir, look["materials"])] if spec.get("outline", True) else []
    for yaw_deg in spec.get("yaws", [0]):
        yaw = math.radians(yaw_deg)
        axis = Vector((math.sin(yaw) * math.cos(elev), -math.cos(yaw) * math.cos(elev), math.sin(elev)))
        camera.location = center + axis * camera.data.ortho_scale * 3
        camera.rotation_euler = (-axis).to_track_quat("-Z", "Y").to_euler()
        if clip and not still:
            name = f"{spec.get('prefix', 'f')}{frame:04d}.png"
        else:
            name = f"{spec.get('prefix', 'yaw')}{(exname + '-') if exname else ''}{int(yaw_deg) % 360:03d}.png"
        scene.render.filepath = str(out / name)
        bpy.ops.render.render(write_still=True)
        frame += 1
    for s in strokes:
        bpy.data.objects.remove(s, do_unlink=True)
(out / f"{spec.get('prefix', 'f')}info.json").write_text(json.dumps(dict(center=list(center), ortho=camera.data.ortho_scale, frames=len(times), fps=fps)))

"""Blender studio for directional sprites. Keep the view scale fixed across frames."""
import math
import os

import bpy
from mathutils import Vector


scene = bpy.context.scene


def setup(job):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=True)
    scene.render.fps = job["fps"]
    scene.render.fps_base = 1.
    # The importer's hidden icosphere for bone display would pollute sprite bounds.
    if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=job["input"], disable_bone_shape=True):
        raise ValueError("Blender glTF importer could not read this asset")
    objects = list(scene.objects)
    meshes = [o for o in objects if o.type == "MESH"]
    if not meshes:
        raise ValueError("The GLB contains no mesh objects")
    for o in objects:
        if o.type == "LIGHT":
            o.hide_render = True
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(job.get("samples", 32))
    scene.cycles.max_bounces = 3
    scene.cycles.use_denoising = bool(job.get("denoise", True))
    if "threads" in job:
        render_threads = job["threads"]
        if type(render_threads) is not int or render_threads < 1:
            raise ValueError("threads must be a positive integer")
    else:
        avail = None
        if hasattr(os, "sched_getaffinity"):
            try:
                avail = len(os.sched_getaffinity(0))
            except OSError:
                avail = None
        render_threads = min(max(1, avail or os.cpu_count() or 1), 12)
    scene.render.threads_mode = "FIXED"
    scene.render.threads = render_threads
    scene.render.film_transparent = True
    scene.render.resolution_percentage = 100
    size = job["size"]
    scene.render.resolution_x, scene.render.resolution_y = (size, size) if isinstance(size, int) else size
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_persistent_data = True
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.image_settings.compression = 20
    try:
        scene.view_settings.view_transform = "Standard"
    except TypeError:
        print("Using Blender fallback display transform")
    scene.world.use_nodes = False
    scene.world.color = (.42,.47,.55)
    return objects, meshes


def linked(name, data):
    item = bpy.data.objects.new(name, data)
    scene.collection.objects.link(item)
    return item


def view(elevation, angle):
    tilt, yaw = math.radians(elevation), math.radians(angle)
    eye = Vector((math.sin(yaw)*math.cos(tilt),-math.cos(yaw)*math.cos(tilt),math.sin(tilt)))
    if abs(elevation) == 90:
        from mathutils import Euler
        return eye, Euler((math.pi/2 - tilt, 0, yaw)).to_quaternion()
    orientation = (-eye).to_track_quat("-Z","Y")
    return eye, orientation


def lights(target, radius):
    for name, xyz, hue, power in [
            ("Warm key",(-1.7,-2.5,3.),(1.,.91,.79),145),
            ("Cool fill",(2.,-1.5,1.),(.64,.81,1.),48),
            ("Edge",(.9,2.,1.9),(1.,.83,.58),165)]:
        lamp = linked(name,bpy.data.lights.new(name,"AREA"))
        arm = Vector(xyz)
        lamp.location = target + arm * radius
        lamp.rotation_euler = (-arm).to_track_quat("-Z","Y").to_euler()
        lamp.data.shape = "DISK"
        lamp.data.size = radius*1.5
        lamp.data.energy = power*radius**2
        lamp.data.color = hue

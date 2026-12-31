"""Blender worker for one shared orbit around sampled glTF animation tracks."""
import json
import math
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dirsprite_studio import scene, setup, linked, lights, view
from dirsprite_passes import setup_passes
import surface_camera


# Import once on a fixed time base. Sample each clip in seconds, including subframes.
RATE = 120


def tracks(objects):
    """Use Blender's glTF NLA stashes, including the action slots for multi-owner clips."""
    for o in objects:
        for owner in (o, getattr(o.data, "shape_keys", None)):
            anim = getattr(owner, "animation_data", None)
            if not anim:
                continue
            actions = {t.name: t.strips[0] for t in anim.nla_tracks if t.strips}
            rest = (o.matrix_basis.copy() if owner == o else [k.value for k in owner.key_blocks])
            yield owner, anim, actions, rest


def activate(bindings, name):
    extent = None
    for owner, anim, actions, rest in bindings:
        anim.action = None
        if isinstance(owner, bpy.types.Object):
            owner.matrix_basis = rest
            if owner.pose:
                for bone in owner.pose.bones:
                    bone.matrix_basis = Matrix.Identity(4)
        else:
            for key, value in zip(owner.key_blocks, rest):
                key.value = value
        if name in actions:
            strip = actions[name]
            anim.action = strip.action
            if hasattr(strip, "action_slot"):
                anim.action_slot = strip.action_slot
            extent = max(extent or 0, strip.action.frame_range[1])
    if extent is None and (bindings or name != "static"):
        raise ValueError(f"No imported glTF action named {name!r}")
    return (extent or 0) / RATE


def motion_root(objects, name, bone_only=False):
    bones = [(o, b) for o in objects if o.pose for b in o.pose.bones
             if (b.name == name if name else b.parent is None)]
    if len(bones) == 1:
        obj, bone = bones[0]
        return lambda: obj.matrix_world @ bone.matrix
    if bone_only:
        raise ValueError(f"Expected one socket bone named {name!r}")
    candidates = [o for o in objects if (o.name == name if name else o.animation_data and o.parent not in objects)]
    if len(candidates) != 1:
        raise ValueError("Set root to one unambiguous bone or object for root-motion locking")
    return lambda: candidates[0].matrix_world.copy()


def pose(meshes):
    """Read deformed vertices for exact extents, including skinning and morphs."""
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in meshes:
        mesh = obj.evaluated_get(graph)
        points = np.empty((len(mesh.data.vertices), 3), dtype=np.float32)
        mesh.data.vertices.foreach_get("co", points.ravel())
        transform = np.asarray(mesh.matrix_world)
        yield points @ transform[:3, :3].T + transform[:3, 3]


def sample(clip, index):
    frame = (clip["start"] + index * clip.get("stride", 1)) * RATE / clip["fps"]
    scene.frame_set(math.floor(frame), subframe=frame % 1)


def lock_motion(objects, clip):
    """Cancel the extracted world-space translation and yaw on a shared parent."""
    policy = clip.pop("root_motion")
    clip["root_motion_mode"] = policy
    if policy == "keep":
        return [Matrix.Identity(4)] * clip["count"]
    root = motion_root(objects, clip.get("root"))
    axes = Vector((int(policy != "lock-z"), int(policy != "lock-z"), int(policy != "in-place")))
    transforms, deltas = [], []
    # A range cut mid-stride must stay registered with a take starting at time zero.
    scene.frame_set(0)
    origin = root()
    for i in range(clip["count"]):
        sample(clip, i)
        pose = root()
        if i == 0:
            previous = pose

        def yaw_since(ref):
            turn = pose.to_quaternion() @ ref.to_quaternion().inverted()
            return turn.to_euler("XYZ").z if policy != "lock-z" else 0.

        deltas.append([*((pose.translation - previous.translation) * axes), yaw_since(previous)])
        shift = (pose.translation - origin.translation) * axes
        transforms.append(Matrix.Translation(origin.translation) @ Matrix.Rotation(-yaw_since(origin), 4, "Z")
                          @ Matrix.Translation(-origin.translation - shift))
        previous = pose
    clip["root_motion"] = deltas
    return transforms


def open_loop(clip, corrections):
    """Drop the closing pose of a loop: it repeats the first one, and would stand still for a frame each round."""
    last = clip["count"] = clip["count"] - 1
    clip["end"] = clip["start"] + (last - 1) * clip.get("stride", 1)
    corrections.pop()
    for event in clip["events"]:
        event["frame"] %= last
    if "root_motion" in clip:           # the step into the closing pose now leads into the first one
        clip["root_motion"][0] = clip["root_motion"].pop()


def measure(objects, meshes, bindings, clips, parent):
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    radius = 0
    center = None
    corrections = []
    for clip in clips:
        parent.matrix_world = Matrix.Identity(4)
        seconds = activate(bindings, clip["name"])
        clip["source_seconds"] = seconds
        last = round(seconds * clip["fps"])
        whole = "end" not in clip
        end = clip.setdefault("end", last)
        if end > last or clip["start"] > end:
            raise ValueError(f"{clip['name']} range outside 0..{last} at {clip['fps']} fps")
        count = clip["count"] = (end - clip["start"]) // clip.get("stride", 1) + 1
        if any(e["frame"] >= count for e in clip.setdefault("events", [])):
            raise ValueError(f"event outside {clip['name']}")
        corrections.append(lock_motion(objects, clip))
        for i, correction in enumerate(corrections[-1]):
            parent.matrix_world = correction
            sample(clip, i)
            points = np.concatenate(list(pose(meshes)))
            low = np.minimum(low, points.min(axis=0))
            high = np.maximum(high, points.max(axis=0))
            if center is None:
                center = (low + high) / 2
            radius = max(radius, np.linalg.norm(points[:, :2] - center[:2], axis=1).max())
            if i == 0:
                initial = points
        match = count > 1 and np.allclose(initial, points, rtol=0, atol=max(np.ptp(initial, axis=0)) * 1e-5)
        clip["loop_match"] = bool(match)
        clip.setdefault("loop", bool(match))
        if whole and match and clip["loop"] and count > 2:
            open_loop(clip, corrections[-1])
    center[2] = (low[2] + high[2]) / 2
    return center, float(radius), float((high[2] - low[2]) / 2), corrections


def orbit(job, center, radius, half_height):
    """Enclose every deformed pose in one cylinder about the initial ground anchor."""
    w, h = job["size"]
    pad = job["padding"]
    tilt = abs(math.radians(job["elevation"]))
    y = half_height * math.cos(tilt) + radius * math.sin(tilt)
    z = radius * math.cos(tilt) + half_height * math.sin(tilt)
    span = max(radius, y, z)
    if not span > 0:
        raise ValueError("No visible geometry")
    required = max(2 * radius / (w - 2*pad), 2 * y / (h - 2*pad))
    camera = linked("Sprite camera", bpy.data.cameras.new("Orbit"))
    scene.camera = camera
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = job.get("sensor_width_mm", 36)
    camera.data.lens = job.get("lens_mm", 50)
    meta = dict(type=job["camera"], elevation=job["elevation"], target=center.tolist())
    if job["camera"] == "orthographic":
        camera.data.type = "ORTHO"
        scale = job.get("ortho_scale", w * required)
        distance = job.get("distance", span * 5)
        camera.data.ortho_scale = scale
        pixels = w / scale
        meta.update(ortho_scale=scale, pixels_per_unit=pixels)
    else:
        camera.data.type = "PERSP"
        focal = w * camera.data.lens / camera.data.sensor_width
        distance = job.get("distance", z + focal * required)
        meta.update(lens_mm=camera.data.lens, sensor_width_mm=camera.data.sensor_width)
        # Align the bottom rim, whose depth differs from the cylinder's nearest point.
        bottom_z = radius * math.cos(tilt) - half_height * math.sin(math.radians(job["elevation"]))
        pixels = focal / max(distance - bottom_z, 1.e-8)
    if distance <= z:
        raise ValueError("distance puts the camera inside the sprite bounds")
    camera.data.shift_y = ((h/2 - pad) - y * pixels) / w
    camera.data.clip_start = min(span * .001, (distance - z) / 2)
    camera.data.clip_end = distance + 20 * span
    meta.update(distance=distance, shift_y=camera.data.shift_y, depth_range=[distance-z, distance+z])
    if job["camera"] == "perspective":
        meta.update(focal_px=focal, principal_px=[w/2, h/2 + camera.data.shift_y*w], radial=job.get("radial", 0))
    return camera, meta, span


def ground(job, cam, camera, center, half_height):
    """Where the ground under the model's axis lies in every view, normalized from the top left."""
    eye, rotation = view(camera["elevation"], 0)
    cam.rotation_euler = rotation.to_euler()
    cam.location = Vector(center) + eye * camera["distance"]
    bpy.context.view_layer.update()
    w, h = job["size"]
    point = world_to_camera_view(scene, cam, Vector((center[0], center[1], center[2] - half_height)))
    x, y = surface_camera.project(point.x * w, (1 - point.y) * h, camera)
    return [round(min(1, max(0, x / w)), 6), round(min(1, max(0, y / h)), 6)]


def main(dest):
    job = json.loads((dest / "bake.json").read_text(encoding="utf-8"))
    objects, meshes = setup({**job, "fps": RATE})
    scene.cycles.seed = job["seed"] % (2**31)
    scene.cycles.use_animated_seed = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.render.dither_intensity = 0
    bindings = list(tracks(objects))
    clips = job["clips"]
    parent = linked("Motion compensation", None)
    for obj in objects:
        if obj.parent is None:
            obj.parent = parent
    sockets = {name: motion_root(objects, name, bone_only=True) for name in job.get("sockets", [])}
    center, radius, half_height, corrections = measure(objects, meshes, bindings, clips, parent)
    cam, camera, span = orbit(job, center, radius, half_height)
    if "lights" in job or "hdri" in job:
        surface_camera.illuminate(job, Vector(center), linked, scene.world)
    else:
        lights(Vector(center), span * 2)
    count = job["directions"]
    directions = []
    for i in range(count):
        mirror = job["mirror"] and i > count // 2
        directions.append(dict(index=i, angle=(job["angle"] + i * 360 / count) % 360,
                               source=count-i if mirror else i, mirror_x=mirror))
    if "eye_separation" in job:
        directions = [dict(item, index=i*2+side, source=i*2+side, eye=label,
                           offset=(side-.5)*job["eye_separation"])
                      for i, item in enumerate(directions) for side, label in enumerate(("left", "right"))]
    info = dict(camera=camera, clips=clips, directions=directions, ground=ground(job, cam, camera, center, half_height))
    if "lights" in job or "hdri" in job:
        info.update(lights=job.get("lights", []), hdri_strength=job.get("hdri_strength", 1 if "hdri" in job else 0))
    setup_passes(job, meshes, info, center, half_height, span)
    for c, clip in enumerate(clips):
        activate(bindings, clip["name"])
        for i, correction in enumerate(corrections[c]):
            parent.matrix_world = correction
            sample(clip, i)
            for item in directions:
                if item["mirror_x"]:
                    continue
                eye, rotation = view(camera["elevation"], item["angle"])
                item["camera_to_world"] = np.asarray(rotation.to_matrix()).tolist()
                cam.rotation_euler = rotation.to_euler()
                cam.location = Vector(center) + eye * camera["distance"]
                if "offset" in item:
                    cam.location += rotation @ Vector((item["offset"], 0, 0))
                if job.get("anchors") and not c and not i:
                    bpy.context.view_layer.update()
                    w, h = job["size"]
                    item["anchors"] = []
                    for x, y, z, u, v in job["anchors"]:
                        pt = world_to_camera_view(scene, cam, Vector((x, -z, y)))
                        px = surface_camera.project(pt.x*w, (1-pt.y)*h, camera)
                        item["anchors"].append(dict(pixel=px, error_px=math.dist(px, (u, v)), in_front=pt.z > 0))
                if sockets:
                    bpy.context.view_layer.update()
                    w, h = job["size"]
                    pixels = {}
                    for name, get_pose in sockets.items():
                        pt = world_to_camera_view(scene, cam, get_pose().translation)
                        pixels[name] = surface_camera.project(pt.x * w, (1 - pt.y) * h, camera)
                    clip.setdefault("sockets", {}).setdefault(item["index"], []).append(pixels)
                folder = dest / f"clips/{c:02d}/{item['index']:02d}"
                path = folder / "frames" / f"{i:04d}.exr"
                path.parent.mkdir(parents=True, exist_ok=True)
                scene.render.filepath = str(path)
                bpy.ops.render.render(write_still=True)
    (dest / "dirsprite.json").write_text(json.dumps(info, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--")+1]))

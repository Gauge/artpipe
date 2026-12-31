"""Calibrated shot controls used by the planner, Blender, and frame packager."""
FIELDS = " hdri hdri_strength lights lens_mm sensor_width_mm radial eye_separation anchors silhouette"


def validate(job):
    import shapes
    shapes.validate(job, {
        "lights": [{"position": "num[3]", "color": "num[3]", "power": "num", "size": "num"}],
        "hdri_strength": "num", "lens_mm": "num", "sensor_width_mm": "num", "eye_separation": "num",
        "anchors": ["num[5]"], "radial": "num",
    })
    if any(job.get(key, 1) <= 0 for key in ("lens_mm", "sensor_width_mm", "eye_separation")):
        raise ValueError("Use positive lens, sensor width and eye separation")
    if "hdri_strength" in job and ("hdri" not in job or job["hdri_strength"] < 0):
        raise ValueError("hdri_strength needs hdri and must be nonnegative")
    if job.keys() & {"lens_mm", "sensor_width_mm", "eye_separation", "radial"} and job.get("camera") != "perspective":
        raise ValueError("Lens, sensor, stereo and radial distortion require perspective")
    if job.get("mirror") and job.keys() & {"eye_separation", "lights", "hdri", "anchors", "silhouette"}:
        raise ValueError("Render measured views without mirroring")
    for light in job.get("lights", []):
        if (light["size"] <= 0 or light["power"] < 0 or min(light["color"]) < 0 or
                max(light["color"]) > 1 or not any(light["position"])):
            raise ValueError("Specify a nonzero light offset, RGB 0..1, positive size and nonnegative power")


def illuminate(job, center, linked, world):
    import bpy
    from mathutils import Vector
    world.color = (0, 0, 0)
    if "hdri" in job:
        world.use_nodes = True
        tree = world.node_tree
        tree.nodes.clear()
        tex = tree.nodes.new("ShaderNodeTexEnvironment")
        tex.image = bpy.data.images.load(job["hdri"])
        if tex.image.size[0] != tex.image.size[1] * 2:
            raise ValueError("Supply a 2:1 equirectangular HDR panorama")
        bg = tree.nodes.new("ShaderNodeBackground")
        bg.inputs["Strength"].default_value = job.get("hdri_strength", 1)
        tree.links.new(tex.outputs["Color"], bg.inputs["Color"])
        tree.links.new(bg.outputs[0], tree.nodes.new("ShaderNodeOutputWorld").inputs[0])
    for i, spec in enumerate(job.get("lights", [])):
        lamp = linked(str(i), bpy.data.lights.new(str(i), "AREA"))
        arm = Vector(spec["position"])
        lamp.location = center + arm
        lamp.rotation_euler = (-arm).to_track_quat("-Z", "Y").to_euler()
        lamp.data.shape = "DISK"
        lamp.data.size = spec["size"]
        lamp.data.energy = spec["power"]
        lamp.data.color = spec["color"]


def project(x, y, camera):
    """Radial displacement relative to optical centre in focal length units."""
    if not camera.get("radial"):
        return [x, y]
    cx, cy = camera["principal_px"]
    radius2 = ((x-cx)**2 + (y-cy)**2) / camera["focal_px"]**2
    return [x + (x-cx)*camera["radial"]*radius2, y + (y-cy)*camera["radial"]*radius2]


def distort(passes, camera):
    import cv2
    import numpy as np
    h, w = passes["color"].shape[:2]
    cx, cy = camera["principal_px"]
    y, x = np.ogrid[:h, :w]
    dx, dy = x + .5 - cx, y + .5 - cy
    k = camera["radial"]
    r2 = (dx**2 + dy**2) / camera["focal_px"]**2
    if 1 + 3*k*r2.max() <= 0:
        raise ValueError("radial distortion folds inside the frame")
    # Invert r' = r(1+k*r^2) at each destination pixel by bisection.
    lo, hi = np.zeros_like(r2), np.full_like(r2, 1.5 if k < 0 else 1.)
    for _ in range(22):
        mid = .5*(lo+hi)
        small = mid*(1+k*r2*mid**2) < 1
        lo[small] = mid[small]
        hi[~small] = mid[~small]
    mx = (cx + dx*mid - .5).astype("float32")
    my = (cy + dy*mid - .5).astype("float32")
    for key, a in passes.items():
        if key == "color":
            p = a.astype("float32")
            p[..., :3] *= p[..., 3:]
            p = cv2.remap(p, mx, my, cv2.INTER_LINEAR)
            p[..., :3] /= np.maximum(p[..., 3:], 1e-8)
            passes[key] = np.rint(p.clip(0, 255)).astype("uint8")
        else:
            passes[key] = cv2.remap(a, mx, my, cv2.INTER_NEAREST)


def compare(info, path, silhouette):
    import numpy as np
    from PIL import Image
    with Image.open(path) as source, Image.open(silhouette) as target:
        if source.size != target.size:
            raise ValueError("Silhouette must match output rectangle")
        a = np.asarray(source.getchannel("A")) >= 128
        b = np.asarray(target.getchannel("A") if "A" in target.getbands() else target.convert("L")) >= 128
    info["first_silhouette_iou"] = float((a & b).sum() / max(1, (a | b).sum()))

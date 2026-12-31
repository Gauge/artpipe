"""Build editable surfaces of revolution and bent-wire details in Blender."""
import json
import math
from pathlib import Path
import sys
import bpy
from mathutils import Vector

dest = Path(sys.argv[sys.argv.index("--") + 1])
job = json.loads((dest / "lathe.json").read_text())
sides = int(job.get("sides", 40))
scale = float(job.get("height", 0.5))
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=True)
scene = bpy.context.scene
pi, tau, cos, sin = math.pi, math.tau, math.cos, math.sin

DEFAULT_MATERIALS = {
    "body": {"name": "Body", "color": "#808080", "metallic": 0.37, "roughness": 0.25, "emission": 0.0},
    "metal": {"name": "Metal", "color": "#B0B0B0", "metallic": 0.75, "roughness": 0.26, "emission": 0.0},
    "glow": {"name": "Glow", "color": "#FFFFFF", "metallic": 0.03, "roughness": 0.19, "emission": 0.8},
}


def material(name, code, metallic, roughness, luminance=0):
    raw = bytes.fromhex(code.removeprefix("#"))
    if len(raw) != 3:
        raise ValueError(f"{name} needs #RRGGBB")
    rgba = [((x / 255 + 0.055) / 1.055) ** 2.4 if x > 10 else x / 3294.6 for x in raw] + [1.0]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = rgba
    sockets = mat.node_tree.nodes["Principled BSDF"].inputs
    sockets["Base Color"].default_value = rgba
    sockets["Metallic"].default_value = metallic
    sockets["Roughness"].default_value = roughness
    if luminance:
        sockets["Emission Color"].default_value = rgba
        sockets["Emission Strength"].default_value = luminance
    return mat


_materials = {}
_material_defs = job.get("materials") or {}


def get_material(key):
    if key in _materials:
        return _materials[key]
    base = DEFAULT_MATERIALS.get(key)
    spec = _material_defs.get(key)
    if base is None and spec is None:
        if isinstance(key, str) and len(key.removeprefix("#")) == 6:
            mat = material(key, key, 0.0, 0.5, 0.0)
            _materials[key] = mat
            return mat
        raise ValueError(f"Unknown material {key!r}")
    # Normalized jobs include the role colors even when the caller omitted them.
    if base is not None and key in job:
        base = {**base, "color": job[key]}
    merged = {**(base or {"name": key, "metallic": 0.0, "roughness": 0.5, "emission": 0.0}), **(spec or {})}
    mat = material(
        merged.get("name", key),
        merged["color"],
        float(merged.get("metallic", 0.0)),
        float(merged.get("roughness", 0.5)),
        float(merged.get("emission", 0.0)),
    )
    _materials[key] = mat
    return mat


def surface(name, rings, mat, smooth=True, loop=False):
    n = len(rings[0])
    verts = [tuple(Vector(p) * scale) for ring in rings for p in ring]
    faces = []
    for i in range(len(rings) if loop else len(rings) - 1):
        k = (i + 1) % len(rings)
        for j in range(n):
            a = (j + 1) % n
            faces.append((i * n + j, i * n + a, k * n + a, k * n + j))
    if not loop:
        faces.extend((tuple(reversed(range(n))), tuple(range(len(verts) - n, len(verts)))))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    if smooth:
        for face in mesh.polygons:
            face.use_smooth = len(face.vertices) == 4
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    scene.collection.objects.link(obj)
    return obj


def lathe(name, profile, mat, n=sides, smooth=True):
    return surface(name, [[(r * cos(j * tau / n), r * sin(j * tau / n), z) for j in range(n)] for z, r in profile], mat, smooth)


def band(z, r, h, mat=None, name="Beaded edge", n=sides, smooth=True):
    return lathe(name, [(z - h, r - h), (z - 0.6 * h, r - 0.2 * h), (z, r), (z + 0.6 * h, r - 0.2 * h), (z + h, r - h)], mat or get_material("metal"), n=n, smooth=smooth)


def tube(name, points, radius, mat, loop=False, sides=None):
    # Coordinates and radius are fractions of the requested height. Limit
    # the chord across each flat to half a percent of that height.
    n = sides or max(12, math.ceil(pi / math.asin(min(1., .0025 / radius))))
    p = list(map(Vector, points))
    rings = []
    axis = Vector((0, 1, 0))
    for i, x in enumerate(p):
        tangent = (p[(i + 1) % len(p)] - p[i - 1] if loop else p[min(i + 1, len(p) - 1)] - p[max(0, i - 1)]).normalized()
        if abs(axis.dot(tangent)) > 0.999:
            axis = Vector((0, 0, 1)) if abs(tangent.z) < 0.9 else Vector((1, 0, 0))
        normal = axis.cross(tangent).normalized()
        axis = tangent.cross(normal).normalized()
        rings.append([x + radius * (cos(j * tau / n) * normal + sin(j * tau / n) * axis) for j in range(n)])
    return surface(name, rings, mat, loop=loop)


def bosses(z, r, count, size, mat, name="Rivet"):
    pieces = []
    for j in range(count):
        t = j * tau / count
        obj = lathe(
            name,
            [(z - size, 0.2 * size), (z - 0.65 * size, 0.78 * size), (z, size),
             (z + 0.65 * size, 0.78 * size), (z + size, 0.2 * size)],
            mat,
            n=8,
        )
        obj.location = (r * scale * cos(t), r * scale * sin(t), 0.0)
        pieces.append(obj)
    return pieces


def place(objects, part):
    """Keep meshes editable around their local axis. Rotate offsets in the same frame."""
    if "axis" not in part and "at" not in part:
        return
    point = Vector(part.get("at", [0, 0, 0])) * scale
    axis = part.get("axis", [0, 0, 1])
    direction = Vector([c / math.hypot(*axis) for c in axis])
    rotation = Vector((0, 0, 1)).rotation_difference(direction)
    for obj in objects:
        obj.location = point + rotation @ obj.location
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = rotation


parts = job.get("parts")
if parts:
    for part in parts:
        ptype = part["type"]
        if ptype == "lathe":
            obj = lathe(
                part.get("name", "Turned body"),
                part["profile"],
                get_material(part.get("material", "body")),
                n=int(part.get("sides", sides)),
                smooth=bool(part.get("smooth", True)),
            )
        elif ptype == "band":
            obj = band(
                part["z"],
                part["r"],
                part["h"],
                get_material(part.get("material", "metal")),
                name=part.get("name", "Beaded edge"),
                n=int(part.get("sides", sides)),
                smooth=bool(part.get("smooth", True)),
            )
        elif ptype == "bosses":
            group = bosses(
                part["z"],
                part["r"],
                int(part["count"]),
                part["size"],
                get_material(part.get("material", "metal")),
                name=part.get("name", "Rivet"),
            )
        elif ptype == "tube":
            obj = tube(
                part.get("name", "Tube"),
                part["points"],
                part["radius"],
                get_material(part.get("material", "metal")),
                loop=bool(part.get("loop", False)),
                sides=part.get("sides"),
            )
        else:
            raise ValueError(f"Unsupported lathe part type {ptype!r}")
        place(group if ptype == "bosses" else [obj], part)
elif "profile" in job:
    lathe("Turned body", job["profile"], get_material("body"))
else:
    raise ValueError("lathe_scene.py requires profile or parts in lathe.json")

bpy.ops.wm.save_as_mainfile(filepath=str(dest / "prop.blend"))
bpy.ops.export_scene.gltf(filepath=str(dest / "prop.glb"), export_format="GLB", export_animations=False)

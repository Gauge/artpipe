"""Put named parts and their movement into one GLB. Works in the CAD Python and in Blender's.

Build in millimetres with Z up. The front looks towards -Y, and +X is the object's own left side.

    import assemble as a
    a.write("model.glb", {"body": a.part(shape, "#556070", metal=.8, rough=.4), "wheel": a.part("wheel.stl", "#c09040")},
            poses=[{"wheel": a.turn((0, -1, 0), (10, 0, 50), angle)} for angle in range(0, 361, 6)])

A shape is a build123d object, a Blender object, a file or (vertices, faces). An STL counts in millimetres with Z up,
a GLB is taken over from its metres with Y up and keeps its place.
A pose names only the parts that moved, each with one matrix from its place in the file to its new place.
"""
import json
import math
import struct
from pathlib import Path

import numpy as np

CREASE = math.cos(math.radians(35))


def turn(axis, at, degrees):
    """Turn about an axis through the point `at`, right-handed."""
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    out = np.eye(4)
    out[:3, :3] = c * np.eye(3) + (1 - c) * np.outer((x, y, z), (x, y, z)) + s * np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    out[:3, 3] = np.asarray(at, float) - out[:3, :3] @ np.asarray(at, float)
    return out


def move(x=0, y=0, z=0):
    out = np.eye(4)
    out[:3, 3] = x, y, z
    return out


def four_bar(crank_pivot, crank_pin, rocker_pin, rocker_pivot, degrees):
    """Angles (crank, rod, rocker) in degrees from the drawn state when the crank has turned by `degrees`.

    All four points are (u, v) in the plane of the linkage. The way it is folded stays as drawn."""
    a, b, c, d = (np.asarray(p, float) for p in (crank_pivot, crank_pin, rocker_pin, rocker_pivot))
    rod, rocker = np.linalg.norm(c - b), np.linalg.norm(c - d)
    t = math.radians(degrees)
    arm = b - a
    pin = a + np.array([arm[0] * math.cos(t) - arm[1] * math.sin(t), arm[0] * math.sin(t) + arm[1] * math.cos(t)])
    way = d - pin
    dist = np.linalg.norm(way)
    if dist > rod + rocker or dist < abs(rod - rocker):
        raise ValueError(f"the linkage cannot reach {degrees} degrees: pins {dist:.2f} apart, rod {rod:.2f} and rocker {rocker:.2f}")
    along = (rod ** 2 - rocker ** 2 + dist ** 2) / (2 * dist)
    high = math.sqrt(max(0, rod ** 2 - along ** 2))
    side = np.sign(np.cross([*(d - b), 0], [*(c - b), 0])[2]) or 1
    u = way / dist
    joint = pin + along * u + side * high * np.array([-u[1], u[0]])
    angle = lambda new, old: math.degrees(math.atan2(old[0] * new[1] - old[1] * new[0], old @ new))
    return degrees, angle(joint - pin, c - b), angle(joint - d, c - d)


def load(path, name=None):
    """(vertices, faces) in mm with Z up of a triangulated GLB, or only of what lies below the node `name`."""
    data = Path(path).read_bytes()
    size, = struct.unpack_from("<I", data, 12)
    doc, data = json.loads(data[20:20 + size]), data[28 + size:]
    if doc.get("extensionsRequired"):
        raise ValueError(f"{path} needs {', '.join(doc['extensionsRequired'])}")

    def read(index):
        row = doc["accessors"][index]
        view = doc["bufferViews"][row["bufferView"]]
        kind, wide = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[row["componentType"]]), {"SCALAR": 1, "VEC3": 3}[row["type"]]
        width = kind.itemsize * wide
        step = view.get("byteStride") or width
        raw = np.frombuffer(data, "u1", (row["count"] - 1) * step + width, view.get("byteOffset", 0) + row.get("byteOffset", 0))
        return np.lib.stride_tricks.as_strided(raw, (row["count"], width), (step, 1)).copy().view(kind).reshape(-1, wide)

    points, faces, total = [], [], 0
    todo = [(i, np.eye(4), name is None) for i in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    while todo:
        i, above, wanted = todo.pop()
        node = doc["nodes"][i]
        own = np.array(node["matrix"], float).reshape(4, 4).T if "matrix" in node else np.eye(4)
        if "matrix" not in node:
            x, y, z, w = node.get("rotation", (0, 0, 0, 1))
            own[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(node.get("scale", (1, 1, 1)), float)
            own[:3, 3] = node.get("translation", (0, 0, 0))
        own, wanted = above @ own, wanted or node.get("name") == name
        todo += [(child, own, wanted) for child in node.get("children", [])]
        for prim in doc["meshes"][node["mesh"]]["primitives"] if wanted and "mesh" in node else []:
            if prim.get("mode", 4) != 4:
                raise ValueError(f"{path}: triangulate the selected mesh before importing it into the workbench")
            v = read(prim["attributes"]["POSITION"]).astype(float) @ own[:3, :3].T + own[:3, 3]
            points.append(1000 * v @ TO_GLTF[:3, :3])
            faces.append((read(prim["indices"]).astype(int) if "indices" in prim else np.arange(len(v))).reshape(-1, 3) + total)
            total += len(v)
    if not points:
        raise ValueError(f"{path} has no mesh" + (f" below {name}" if name else ""))
    return np.concatenate(points), np.concatenate(faces)


def arrays(shape, fine=.05):
    """(vertices, faces) in mm of anything `part` takes."""
    if isinstance(shape, (str, Path)):
        path = Path(shape)
        data = path.read_bytes()
        if path.suffix.lower() == ".stl":
            count, = struct.unpack_from("<I", data, 80)
            if len(data) != 84 + 50 * count:
                raise ValueError(f"{path}: save the STL as binary")
            rows = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count, 84)
            return rows["v"].reshape(-1, 3).astype(float), np.arange(3 * count).reshape(-1, 3)
        if path.suffix.lower() == ".glb":
            return load(path)
        raise ValueError(f"{path}: give an STL or GLB file, a shape or (vertices, faces)")
    if type(shape).__name__ == "Manifold":         # a body from partkit.closed_body
        mesh = shape.to_mesh()
        return np.asarray(mesh.vert_properties, float)[:, :3], np.asarray(mesh.tri_verts, int)
    if hasattr(shape, "tessellate"):
        linear, angular = (fine, .2) if np.isscalar(fine) else fine
        points, faces = shape.tessellate(linear, angular)
        return np.array([tuple(p) for p in points], float), np.array(faces, int)
    if hasattr(shape, "evaluated_get"):
        import bpy
        body = shape.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = body.to_mesh()
        mesh.calc_loop_triangles()
        points = np.array([tuple(body.matrix_world @ v.co) for v in mesh.vertices], float)
        return points, np.array([tuple(t.vertices) for t in mesh.loop_triangles], int)
    points, faces = shape
    if isinstance(faces, np.ndarray) and faces.ndim == 2 and faces.shape[1] == 3:
        return np.asarray(points, float), np.asarray(faces, int)
    triangles = [(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)]
    return np.asarray(points, float), np.array(triangles, int)


def part(shape, color="#808080", metal=0., rough=.6, fine=.05, normals=None):
    """A named-part value. CAD tolerance is a distance in mm or (distance, angle in radians). `normals`, one for each corner of each
    face, count where they are not zero, such as those of a smooth wall before it was cut."""
    points, faces = arrays(shape, fine)
    if not len(faces):
        raise ValueError("a part has no faces")
    return {"points": points, "faces": faces, "color": color, "metal": metal, "rough": rough, **({"normals": normals} if normals is not None else {})}


def corners(points, faces, given=None):
    """Points and normals per corner: soft across gentle bends, hard at edges sharper than 35 degrees. A `given` normal counts where
    it stands within 60 degrees of its face."""
    flat = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    size = np.linalg.norm(flat, axis=1)
    valid = size > 1e-12
    faces, flat = faces[valid], flat[valid]
    unit = flat / size[valid, None]
    authored = None
    if given is not None:
        given = np.asarray(given, float)[valid]
        long = np.linalg.norm(given, axis=2)
        sure = np.einsum("fci,fi->fc", given, unit) > .5 * np.maximum(long, .5)
        if sure.all():
            return points[faces.reshape(-1)], (given / long[..., None]).reshape(-1, 3)
        authored = given.reshape(-1, 3), long.ravel(), sure.ravel()
    _, same = np.unique(np.round(points, 4), axis=0, return_inverse=True)
    owner, corner = np.repeat(np.arange(len(faces)), 3), same.reshape(-1)[faces.reshape(-1)]
    order = np.argsort(corner, kind="stable")
    group, face, total = corner[order], owner[order], flat[owner[order]].copy()
    for step in range(1, 40):
        pair = np.flatnonzero(group[step:] == group[:-step])
        if not len(pair):
            break
        close = pair[(unit[face[pair]] * unit[face[pair + step]]).sum(1) > CREASE]
        np.add.at(total, close, flat[face[close + step]])
        np.add.at(total, close + step, flat[face[close]])
    normal = np.empty_like(total)
    normal[order] = total / np.maximum(np.linalg.norm(total, axis=1), 1e-12)[:, None]
    if authored is not None:
        given, long, sure = authored
        normal[sure] = given[sure] / long[sure, None]
    return points[faces.reshape(-1)], normal


def linear(color):
    v = np.array([int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]) / 255
    return [*np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4).round(5).tolist(), 1.]


def quaternion(m):
    trace = np.trace(m)
    diagonal = np.r_[1 + 2 * m.diagonal() - trace, 1 + trace]
    antisymmetric = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    # Recover signs relative to the largest component, which is nonzero even
    # at a half turn when the scalar component and skew terms vanish.
    largest = int(diagonal.argmax())
    if largest == 3:
        q = np.r_[antisymmetric, diagonal[3]]
    else:
        q = np.r_[m[largest] + m[:, largest], antisymmetric[largest]]
        q[largest] = diagonal[largest]
    return q / np.linalg.norm(q)


# mm with Z up to the metres with Y up of glTF; the front looks towards +Z there.
TO_GLTF = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.]])


def write(path, parts, poses=(), seconds=4., clip="movement"):
    data, views, accessors, doc = bytearray(), [], [], {"asset": {"version": "2.0", "generator": "assemble"}}

    def add(array, kind, code, bounds=False):
        while len(data) % 4:
            data.append(0)
        raw = array.astype({5126: "<f4", 5125: "<u4"}[code]).tobytes()
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
        data.extend(raw)
        row = {"bufferView": len(views) - 1, "componentType": code, "count": len(array), "type": kind}
        if bounds:
            values = array.astype("f4").reshape(len(array), -1)
            row.update(min=values.min(0).tolist(), max=values.max(0).tolist())
        accessors.append(row)
        return len(accessors) - 1

    unknown = {name for pose in poses for name in pose} - set(parts)
    if unknown:
        raise ValueError(f"poses name parts that do not exist: {', '.join(sorted(unknown))}")
    nodes, meshes, materials, middles = [], [], [], {}
    for name, p in parts.items():
        points, normal = corners(p["points"], p["faces"], p.get("normals"))
        points, normal = points @ TO_GLTF[:3, :3].T / 1000, normal @ TO_GLTF[:3, :3].T
        both, index = np.unique(np.hstack((points, normal)).round(7), axis=0, return_inverse=True)
        middle = middles[name] = (both[:, :3].min(0) + both[:, :3].max(0)) / 2
        materials.append({"name": name, "pbrMetallicRoughness": {"baseColorFactor": linear(p["color"]), "metallicFactor": p["metal"], "roughnessFactor": p["rough"]}})
        meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": add(both[:, :3] - middle, "VEC3", 5126, True), "NORMAL": add(both[:, 3:], "VEC3", 5126)},
                                                     "indices": add(index.reshape(-1), "SCALAR", 5125), "material": len(materials) - 1}]})
        nodes.append({"name": name, "mesh": len(meshes) - 1, "translation": middle.tolist()})
    if len(poses):
        times = add(np.linspace(0, seconds, len(poses)), "SCALAR", 5126, True)
        channels, samplers = [], []
        for i, name in enumerate(parts):
            if not any(name in pose for pose in poses):
                continue
            place, spin = [], []
            for pose in poses:
                m = np.asarray(pose.get(name, np.eye(4)), float)
                m = TO_GLTF @ np.vstack((np.hstack((m[:3, :3], m[:3, 3:] / 1000)), [0, 0, 0, 1])) @ TO_GLTF.T
                q = quaternion(m[:3, :3])
                spin.append(-q if spin and q @ spin[-1] < 0 else q)
                place.append(m[:3, :3] @ middles[name] + m[:3, 3])
            for target, values, kind in (("translation", place, "VEC3"), ("rotation", spin, "VEC4")):
                samplers.append({"input": times, "output": add(np.array(values), kind, 5126), "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": i, "path": target}})
        doc["animations"] = [{"name": clip, "channels": channels, "samplers": samplers}]
    while len(data) % 4:
        data.append(0)
    doc.update(scene=0, scenes=[{"nodes": list(range(len(nodes)))}], nodes=nodes, meshes=meshes, materials=materials,
               buffers=[{"byteLength": len(data)}], bufferViews=views, accessors=accessors)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with Path(path).open("wb") as glb:
        glb.write(struct.pack("<4sIIII", b"glTF", 2, 28 + len(text) + len(data), len(text), 0x4E4F534A))
        glb.write(text)
        glb.write(struct.pack("<II", len(data), 0x004E4942))
        glb.write(data)
    return {"file": str(path), "parts": len(parts), "poses": len(poses), "triangles": int(sum(len(p["faces"]) for p in parts.values()))}

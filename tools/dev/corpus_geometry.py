"""Small deterministic glTF test scenes, including intentionally damaged topology."""
import json
import struct

import numpy as np


def _glb(doc, binary):
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return (struct.pack("<4sIII4s", b"glTF", 2, len(header)+len(binary)+28, len(header), b"JSON")
            + header + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def clip(source, name):
    """Leave the source accessor and skin tables intact. Expose just the selected action."""
    raw = source.read_bytes()
    end = 20 + struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:end])
    doc["animations"] = [a for a in doc["animations"] if a["name"] == name]
    if len(doc["animations"]) != 1:
        raise ValueError(f"Expected one {name} in {source}")
    return _glb(doc, raw[end+8:])


def _sphere(n=12):
    """Welded poles and rings, +Y up."""
    vertices = [(0, 1, 0)]
    faces = []
    for i in range(1, n):
        angle = np.pi*i/n
        for j in range(2*n):
            u = np.pi*j/n
            vertices.append((np.sin(angle)*np.cos(u), np.cos(angle), np.sin(angle)*np.sin(u)))
    end = len(vertices)
    vertices.append((0, -1, 0))
    for j in range(2*n):
        a, b = j+1, (j+1) % (2*n)+1
        faces.append((0, b, a))
        for i in range(n-2):
            faces.extend(((a, b, b+2*n), (a, b+2*n, a+2*n)))
            a, b = a+2*n, b+2*n
        faces.append((a, b, end))
    return np.array(vertices), np.array(faces)


def _box():
    return (np.array([(-1,-1,-1), (1,-1,-1), (1,1,-1), (-1,1,-1),
                      (-1,-1,1), (1,-1,1), (1,1,1), (-1,1,1)], dtype=float),
            np.array([(0,2,1), (0,3,2), (4,5,6), (4,6,7), (0,1,5), (0,5,4),
                      (1,2,6), (1,6,5), (2,3,7), (2,7,6), (3,0,4), (3,4,7)]))


def _character(tags):
    primitive = _box if "block" in tags else lambda: _sphere(6)
    pieces = []

    def part(center, radii, angle=0):
        p, f = primitive()
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        pieces.append(((p*radii) @ rotation + center, f))

    if "quadruped" in tags:
        part((0, .64, 0), (.31, .32, .75))
        part((0, .97, .66), (.27, .26, .3))
        for side in (-1, 1):
            for z in (-.45, .45):
                part((side*.18, .3, z), (.09, .32, .1))
            part((side*.18, 1.23, .63), (.054, .16, .08))
        part((0, .79, -.86), (.045, .05, .39))
    else:
        arm = -.72 if "a-pose" in tags else .82 if "reaching" in tags else 0
        width = .035 if "thin" in tags else .083
        part((0, 1.29, 0), (.285, .425, .17))
        part((0, 1.85, 0), (.33, .30, .31) if "stylized" in tags else (.18, .22, .17))
        for side in (-1, 1):
            part((side*.137, .5, 0), (.107, .50, .122), side*.05)
            part((side*.16, .09, .066), (.108, .095, .195))
            part((side*(.23+.35*np.cos(arm)), 1.54+.35*np.sin(arm), 0),
                 (.39, width, width), side*arm)
            if "accessory" in tags:
                part((side*.57, 1.82, -.14), (.03, .12, .03))
    if "multiple" in tags:
        return pieces
    indices = np.cumsum([0] + [len(v) for v, _ in pieces])
    return [(np.vstack([v for v, _ in pieces]), np.vstack([f+i for i, (_, f) in zip(indices, pieces)]))]


def _pieces(case):
    tags = case["tags"]
    if "character" in tags:
        return _character(tags)
    if "box" in tags:
        p, f = _box()
    elif "card" in tags:
        p, f = _box()
        p, f = p[:4], f[:2]
    else:
        p, f = _sphere(case.get("rings", 12))
        if "organic" in tags:
            y = p[:, 1]
            p[:, 0] *= 1 + .24*y
            p[:, 2] += .33*y**2
    count = case.get("damage", 1)
    if "hole" in tags:
        f = f[count:]
    if "duplicate" in tags:
        f = np.vstack((f, np.repeat(f[:1], count, axis=0)))
    if "degenerate" in tags:
        f = np.vstack((f, np.zeros((count, 3), dtype=int)))
    if "reversed" in tags:
        f[::max(len(f)//count, 1)] = f[::max(len(f)//count, 1), ::-1]
    if "thin" in tags:
        p *= (.012, 1., .018)
    if "multiple" in tags:
        return [(p, f), (p*.36+[1.7, 0, .45], f), (p*.56+[-2, 0, -.8], f)]
    return [(p, f)]


def scene(case):
    data = bytearray()
    views, accessors, meshes, nodes = [], [], [], []

    def accessor(values, xyz):
        values = np.asarray(values, dtype="<f4" if xyz else "<u4")
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": values.nbytes})
        data.extend(values.tobytes())
        spec = {"bufferView": len(views)-1, "componentType": 5126 if xyz else 5125,
                "type": "VEC3" if xyz else "SCALAR", "count": len(values) if xyz else values.size}
        if xyz:
            spec.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        accessors.append(spec)
        return len(accessors)-1

    for i, (vertices, faces) in enumerate(_pieces(case)):
        primitive = {"attributes": {"POSITION": accessor(vertices, True)}, "indices": accessor(faces, False)}
        meshes.append({"primitives": [primitive]})
        nodes.append({"mesh": i})
        if "nonuniform" in case["tags"]:
            nodes[-1]["scale"] = [.4, 1.8, 1.15]
    return _glb({"asset": {"version": "2.0", "generator": "Artpipe validation fixtures"},
                 "buffers": [{"byteLength": len(data)}], "bufferViews": views, "accessors": accessors,
                 "meshes": meshes, "nodes": nodes, "scene": 0,
                 "scenes": [{"nodes": list(range(len(nodes)))}]}, data)

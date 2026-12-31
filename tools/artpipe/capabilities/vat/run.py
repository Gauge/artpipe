"""Flatten each posed frame without welding, optimizing or renumbering vertices."""
import json

import glbcheck


def frame(path):
    import numpy as np

    doc, binary, _ = glbcheck._parse_glb_container(path)
    if (doc.get("skins") or doc.get("animations") or len(doc.get("buffers", [])) != 1
            or binary is None or any("uri" in r for r in doc["buffers"] + doc.get("images", []))):
        raise ValueError("Use static self-contained GLB frames")

    def read(index):
        if "sparse" in doc["accessors"][index]:
            raise ValueError("Sparse attributes require prior expansion")
        data = glbcheck._read_accessor_array(index, doc["accessors"], doc["bufferViews"], [binary])
        if data is None or not np.isfinite(data).all():
            raise ValueError("Expected dense finite vertex data")
        return data

    positions, normals, faces, layout = [], [], [], []
    roots = doc["scenes"][doc.get("scene", 0)]["nodes"]
    queue = [(i, np.eye(4)) for i in roots]
    seen = set()
    offset = 0
    for index, parent in queue:
        if index in seen:
            raise ValueError("Repeated node in frame")
        seen.add(index)
        node = doc["nodes"][index]
        errors = []
        transform = parent @ glbcheck._node_local_matrix(node, index, errors)
        if errors:
            raise ValueError(errors[0])
        queue.extend((child, transform) for child in node.get("children", []))
        if "mesh" not in node:
            continue
        linear = transform[:3, :3]
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:
            if primitive.get("mode", 4) != 4 or "indices" not in primitive or "targets" in primitive:
                raise ValueError("Supply indexed triangles with deformation already applied")
            attrs = primitive["attributes"]
            xyz = read(attrs["POSITION"]) @ linear.T + transform[:3, 3]
            tri = read(primitive["indices"]).astype(np.int64).reshape(-1, 3)
            if tri.min() < 0 or tri.max() >= len(xyz):
                raise ValueError("Index outside vertex range")
            if np.linalg.det(linear) < 0:
                tri = tri[:, ::-1]
            if "NORMAL" in attrs:
                normal = read(attrs["NORMAL"]) @ np.linalg.inv(linear)
            else:
                a, b, c = xyz[tri].transpose(1, 0, 2)
                normal = np.zeros_like(xyz)
                np.add.at(normal, tri, np.cross(b-a, c-a)[:, None, :])
            lengths = np.linalg.norm(normal, axis=1, keepdims=True)
            if normal.shape != xyz.shape or not np.all(lengths > 0):
                raise ValueError("Missing or invalid vertex normals")
            ids = read(attrs["_ID"]) if "_ID" in attrs else None
            if ids is not None and (len(ids) != len(xyz) or len(np.unique(ids, axis=0)) != len(ids)):
                raise ValueError("Expected unique _ID per vertex")
            layout.append((index, node.get("name"), len(xyz), None if ids is None else ids.tobytes()))
            faces.append(tri + offset)
            positions.append(xyz)
            normals.append(normal/lengths)
            offset += len(xyz)
    return layout, np.vstack(faces), np.vstack(positions), np.vstack(normals)


def texture(path, data, size):
    import cv2
    import numpy as np

    height, width = size
    padded = np.zeros((len(data), width*height, 3), dtype=np.uint16)
    padded[:, :data.shape[1]] = np.rint(np.clip(data, 0, 1)*65535)
    if not cv2.imwrite(str(path), padded.reshape(-1, width, 3)[:, :, ::-1]):
        raise ValueError("Could not encode VAT")
    decoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.dtype != np.uint16 or decoded.shape != (len(data)*height, width, 3):
        raise ValueError("Expected lossless RGB16 PNG")
    return decoded[:, :, ::-1] / 65535.


def sequence(paths):
    import numpy as np

    positions, normals = [], []
    for index, path in enumerate(paths):
        layout, faces, xyz, normal = frame(path)
        if not index:
            base_layout, base_faces = layout, faces
        elif layout != base_layout or not np.array_equal(faces, base_faces):
            raise ValueError(f"Topology or vertex order changed at frame {index}")
        positions.append(xyz)
        normals.append(normal)
    return np.array(positions), np.array(normals), base_faces


def lookup(path, positions, normals, faces, uv):
    """Write one ordered primitive without vertex deduplication."""
    import numpy as np
    from shadowproxy import _write_glb
    from spatial import plain_surface

    blob = bytearray()
    views, accessors = [], []

    def add(values, kind):
        indices = kind == "SCALAR"
        array = np.asarray(values, dtype="<u4" if indices else "<f4")
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=array.nbytes,
                          target=34963 if indices else 34962))
        blob.extend(array.tobytes())
        accessors.append(dict(bufferView=len(views)-1, componentType=5125 if indices else 5126,
                              type=kind, count=len(array), min=array.min(axis=0).tolist(),
                              max=array.max(axis=0).tolist()))
        return len(accessors)-1

    attrs = dict(POSITION=add(positions, "VEC3"), NORMAL=add(normals, "VEC3"),
                 _VAT_UV=add(uv, "VEC2"))
    primitive = dict(attributes=attrs, indices=add(faces.reshape(-1, 1), "SCALAR"))
    doc = dict(asset={"version": "2.0"}, scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
               meshes=[dict(primitives=[primitive])], buffers=[dict(byteLength=len(blob))],
               bufferViews=views, accessors=accessors)
    plain_surface(doc)
    _write_glb(path, doc, blob)


def run(step, dest, resolve, render):
    import numpy as np

    sources = list(map(resolve, step["meshes"]))
    positions, normals, base_faces = sequence(sources)
    count, vertices, _ = positions.shape
    lower, upper = positions.min(axis=(0, 1)), positions.max(axis=(0, 1))
    width = min(step["width"], vertices)
    rows = (vertices+width-1)//width
    extent = upper-lower
    encoded = (positions-lower)/np.where(extent > 0, extent, 1)
    pos = texture(dest / "position.png", encoded, (rows, width))
    directions = texture(dest / "normal.png", (normals+1)/2, (rows, width))
    ids = np.arange(vertices)
    coords = np.column_stack([(ids%width+.5)/width, (ids//width+.5)/(rows*count)])
    path = dest / "lookup.glb"
    lookup(path, positions[0], normals[0], base_faces, coords)

    # Re-read the exported attribute and sample the actual PNGs at texel centres.
    doc, blob, _ = glbcheck._parse_glb_container(path)
    attr = doc["meshes"][0]["primitives"][0]["attributes"]["_VAT_UV"]
    uv = glbcheck._read_accessor_array(attr, doc["accessors"], doc["bufferViews"], [blob])
    x = (uv[:, 0]*width).astype(int)
    y = ((uv[:, 1]+np.arange(count)[:, None]/count)*(rows*count)).astype(int)
    valid = np.array_equal(x, ids%width) and np.array_equal(y, ids//width+np.arange(count)[:, None]*rows)
    errors = np.linalg.norm(lower+pos[y, x]*extent-positions, axis=-1)
    decoded = directions[y, x]*2-1
    decoded /= np.linalg.norm(decoded, axis=-1, keepdims=True)
    angles = np.degrees(np.arccos(np.clip((decoded*normals).sum(axis=-1), -1, 1)))
    report = dict(size=[width, rows*count], rows_per_frame=rows, vertices=vertices, frames=count,
                  fps=step["fps"], duration_s=count/step["fps"], units="m", up="+Y",
                  min=lower.tolist(), max=upper.tolist(), format="linear RGB16", lookup="_VAT_UV",
                  origin="top left", frame_v=1/count, roundtrip=bool(valid),
                  max_error=float(errors.max()), rms_error=float(np.sqrt(np.mean(errors**2))),
                  max_degrees=float(angles.max()), worst_frame=int(errors.max(axis=1).argmax()))
    (dest / "vat.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    if step.get("exchange"):
        import model_exchange
        model_exchange.exchange(step, dest, sources[0], frames=(positions, base_faces))
    return path


def measure(step, path):
    return json.loads((path.parent / "vat.json").read_text(encoding="utf-8"))

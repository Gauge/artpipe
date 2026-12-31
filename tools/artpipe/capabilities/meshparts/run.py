"""Author one surface per node. Keep existing binary ranges stable across part edits."""
import copy
import hashlib
import json

import numpy as np

import glb_animation
import glbcheck
import spatial
from .plan import check_parts


def loft(rows, sides):
    """Open elliptical sections with a duplicate UV seam at the back."""
    angle = np.linspace(-np.pi, np.pi, sides + 1)
    points, uv, faces = [], [], []
    for i, (x, y, z, rx, rz) in enumerate(rows):
        for j, a in enumerate(angle):
            k = len(points)
            if i and j:
                faces.append([k-sides-2, k-sides-1, k, k-1])
            points.append([x + rx*np.sin(a), y, z + rz*np.cos(a)])
            uv.append([j/sides, 1-i/(len(rows)-1)])
        points[-1] = points[-sides-1]
    return points, faces, uv


def normals(points, faces):
    # Average across exact positional seams, including the back of a loft.
    a, b, c = points[faces].transpose(1, 0, 2).astype(float)
    cross = np.cross(b-a, c-a)
    if np.any(np.linalg.norm(cross, axis=1) == 0):
        raise ValueError("Collapsed triangle in part")
    unique, ids = np.unique(points, axis=0, return_inverse=True)
    sums = np.zeros_like(unique, dtype=float)
    for column in faces.T:
        np.add.at(sums, ids.ravel()[column], cross)
    lengths = np.linalg.norm(sums, axis=1)
    if np.any(lengths == 0):
        raise ValueError("Check unused vertices and inconsistent winding")
    return (sums / lengths[:, None])[ids.ravel()]


def color_material(doc, name, primitive, color):
    idx = primitive.get("material")
    if idx is None and not color and primitive["attributes"]:
        return
    mats = doc.setdefault("materials", [])
    if idx is None:
        primitive["material"] = idx = len(mats)
        mats.append({"name": name, "pbrMetallicRoughness": {"metallicFactor": 0}})
    if not color:
        return
    if any(p is not primitive and p.get("material") == idx
           for m in doc["meshes"] for p in m["primitives"]):
        primitive["material"] = len(mats)
        mats.append(dict(copy.deepcopy(mats[idx]), name=name))
        idx = len(mats)-1
    pbr = mats[idx].setdefault("pbrMetallicRoughness", {})
    alpha = pbr.get("baseColorFactor", [1] * 4)[3]
    rgb = [x/255 for x in bytes.fromhex(color[1:])]
    pbr["baseColorFactor"] = [x/12.92 if x <= .04045 else ((x+.055)/1.055)**2.4 for x in rgb] + [alpha]


def surface(doc, name, spec):
    matches = [node for node in doc["nodes"] if node.get("name") == name]
    if not matches:
        if not spec.keys() & {"rings", "vertices"} or doc.get("skins"):
            raise ValueError(f"No part {name}. Add new surfaces before binding or use charfit")
        doc["scenes"][doc.get("scene", 0)]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append(dict(name=name, mesh=len(doc["meshes"])))
        doc["meshes"].append(dict(name=name, primitives=[{"attributes": {}}]))
        return doc["meshes"][-1]["primitives"][0]
    if len(matches) != 1 or "mesh" not in matches[0]:
        raise ValueError(f"Expected one mesh node named {name}")
    mesh = matches[0]["mesh"]
    primitives = doc["meshes"][mesh]["primitives"]
    if len(primitives) != 1 or sum(n.get("mesh") == mesh for n in doc["nodes"]) != 1:
        raise ValueError(f"{name} needs a unique mesh with one primitive")
    prim, = primitives
    if prim.get("mode", 4) != 4 or prim.get("extensions"):
        raise ValueError(f"Use plain triangles for {name}")
    return prim


def textured(value):
    return isinstance(value, dict) and any(key.endswith("Texture") or textured(item)
                                           for key, item in value.items())


def from_node(doc, blob, spec):
    """Extract local rest geometry only. Bind and shade it in the receiving asset."""
    def read(index):
        acc = doc["accessors"][index]
        values = glbcheck._read_accessor_array(index, doc["accessors"], doc["bufferViews"], [blob])
        if "sparse" in acc or values is None:
            raise ValueError("Expected dense donor geometry")
        if acc.get("normalized"):
            values = values / np.iinfo(values.dtype).max
        return values

    donor = surface(doc, spec["from_node"], {})
    attrs = donor["attributes"]
    vertices = read(attrs["POSITION"])
    if vertices.dtype.kind != "f":
        raise ValueError("Expand quantized donor positions first")
    indices = read(donor["indices"]) if "indices" in donor else np.arange(len(vertices))
    result = dict(spec, vertices=vertices, faces=indices.reshape(-1, 3))
    if "TEXCOORD_0" in attrs:
        result["uv"] = read(attrs["TEXCOORD_0"])
    regions = {k[8:]: np.flatnonzero(read(v)).tolist() for k, v in attrs.items() if k.startswith("_REGION_")}
    result["regions"] = {**regions, **spec.get("regions", {})}
    return result


def change(doc, buffer, name, spec):
    def read(index):
        if "sparse" in doc["accessors"][index]:
            raise ValueError("Expand sparse data before editing geometry")
        values = glbcheck._read_accessor_array(index, doc["accessors"], buffer.views, [buffer.data])
        if values is None:
            raise ValueError("Expected dense attributes")
        # The bytearray can grow as new attributes are appended.
        return values.copy()

    def add(values, kind, code=5126, bounds=False, normalized=False):
        array = np.asarray(values, {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[code])
        if not np.isfinite(array).all():
            raise ValueError("Non-finite mesh attribute")
        view = buffer.append(array.tobytes(), 34963 if code == 5125 else 34962)
        row = dict(bufferView=view, componentType=code, type=kind, count=len(array))
        if normalized:
            row["normalized"] = True
        if bounds:
            row.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        doc["accessors"].append(row)
        return len(doc["accessors"])-1

    prim = surface(doc, name, spec)
    color_material(doc, name, prim, spec.get("color"))
    attrs = prim["attributes"]
    rebuild = bool(spec.keys() & {"vertices", "rings"})
    if rebuild or "scale" in spec:
        if prim.get("targets"):
            raise ValueError("Edit geometry before adding morph targets")
        old = read(attrs["POSITION"]) if "POSITION" in attrs else None
        if old is not None and old.dtype.kind != "f":
            raise ValueError("Expand quantized positions before editing")
        if rebuild:
            if "rings" in spec:
                points, faces, uv = loft(spec["rings"], spec.get("sides", 32))
            else:
                points, faces, uv = spec["vertices"], spec["faces"], spec.get("uv")
            points = np.asarray(points, dtype="<f4")
            triangles = np.asarray([tri for f in faces
                                    for tri in ([f] if len(f) == 3 else [f[:3], [f[0], f[2], f[3]]])])
            prim["indices"] = add(triangles.ravel(), "SCALAR", 5125)
            previous, attrs = attrs, {}
            prim["attributes"] = attrs
            if uv is not None:
                attrs["TEXCOORD_0"] = add(uv, "VEC2")
            elif "material" in prim and textured(doc["materials"][prim["material"]]):
                raise ValueError("Replacement needs uv for the existing texture")
        else:
            points = old
            indices = read(prim["indices"]) if "indices" in prim else np.arange(len(points))
            triangles = indices.reshape(-1, 3)
            attrs.pop("TANGENT", None)
        if "scale" in spec:
            offset = points - spec.get("pivot", [0, 0, 0])
            delta = offset * (np.array(spec["scale"]) - 1)
            if "radius" in spec:
                t = np.maximum(0, 1 - np.linalg.norm(offset, axis=1, keepdims=True)/spec["radius"])
                delta *= t*t*(3-2*t)
            points = (points + delta).astype("<f4")
        if rebuild and "JOINTS_0" in previous:
            from scipy.spatial import cKDTree
            indices = cKDTree(old).query(points)[1]
            for key, index in previous.items():
                if key.startswith(("JOINTS_", "WEIGHTS_")):
                    acc = doc["accessors"][index]
                    attrs[key] = add(read(index)[indices], "VEC4", acc["componentType"],
                                     normalized=acc.get("normalized", False))
        attrs["POSITION"] = add(points, "VEC3", bounds=True)
        attrs["NORMAL"] = add(normals(points, triangles), "VEC3")
    n = doc["accessors"][attrs["POSITION"]]["count"]
    for key, ids in spec.get("regions", {}).items():
        if not ids or max(ids) >= n:
            raise ValueError(f"{name}.{key} vertex outside part")
        mask = np.zeros(n, dtype="<f4")
        mask[ids] = 1
        attrs["_REGION_" + key] = add(mask, "SCALAR")


def inventory(doc, blob):
    """Hashes include triangle order, all vertex streams and the material declaration."""
    rows = []
    for i, node in enumerate(doc["nodes"]):
        if "mesh" not in node:
            continue
        for j, prim in enumerate(doc["meshes"][node["mesh"]]["primitives"]):
            streams = dict(prim["attributes"])
            if "indices" in prim:
                streams["indices"] = prim["indices"]
            hashes, regions = {}, {}
            for key, index in streams.items():
                array = glbcheck._read_accessor_array(index, doc["accessors"], doc["bufferViews"], [blob])
                if array is None or "sparse" in doc["accessors"][index]:
                    raise ValueError("Use dense GLB streams")
                hashes[key] = hashlib.sha256(array.tobytes()).hexdigest()
                if key.startswith("_REGION_"):
                    regions[key[8:]] = np.flatnonzero(array).tolist()
            mat = prim.get("material")
            if mat is not None:
                raw = json.dumps(doc["materials"][mat], sort_keys=True).encode()
                hashes["material"] = hashlib.sha256(raw).hexdigest()
            rows.append(dict(name=node.get("name"), node=i, mesh=node["mesh"], primitive=j,
                             material=mat, skin=node.get("skin"), regions=regions, sha256=hashes))
    return rows


def run(step, dest, resolve, render):
    parts = {}
    if "geometry" in step:
        parts = json.loads(resolve(step["geometry"]).read_text(encoding="utf-8-sig"))
        if not isinstance(parts, dict) or not all(isinstance(p, dict) for p in parts.values()):
            raise ValueError("geometry must map part names to descriptions")
    for name, spec in step["parts"].items():
        parts.setdefault(name, {}).update(spec)
    check_parts(parts, "input" in step, "donor" in step)
    if "donor" in step:
        donor = resolve(step["donor"])
        glbcheck.inspect_glb(donor, check_quality=False)
        model, blob, _ = glbcheck._parse_glb_container(donor)
        if len(model["buffers"]) != 1 or model.get("extensionsRequired"):
            raise ValueError("Use a self-contained donor without required extensions")
        for key, spec in parts.items():
            if "from_node" in spec:
                parts[key] = from_node(model, blob, spec)
    if "input" in step:
        source = resolve(step["input"])
        glbcheck.inspect_glb(source, check_quality=False)
        doc = spatial.glb_info(source)
        if len(doc["buffers"]) != 1 or doc.get("extensionsRequired"):
            raise ValueError("Use a self-contained GLB without required extensions")
        buffer = glb_animation.binary_buffer(source, doc)
    else:
        doc = dict(asset={"version": "2.0"}, scene=0, scenes=[{"nodes": []}],
                   nodes=[], meshes=[], accessors=[], materials=[])
        buffer = spatial.GLBuffer()
    for name, spec in parts.items():
        change(doc, buffer, name, spec)
    target = dest / "parts.glb"
    buffer.write(target, doc)
    _, errors, _ = glbcheck.inspect_kept(target, [resolve(step[k]) for k in ("input", "donor") if k in step],
                                         require_skin=bool(doc.get("skins")), allow_open=True)
    if errors:
        raise ValueError("; ".join(errors))
    model, blob, _ = glbcheck._parse_glb_container(target)
    spatial.write_json(dest / "parts.json", dict(edited=list(parts), parts=inventory(model, blob)))
    return target

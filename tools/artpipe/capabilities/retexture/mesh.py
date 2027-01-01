"""Read the triangles, UVs and colours of a GLB and put new base colour pictures back.

Pictures go through `glb_maps`. No stored vertex position, normal, weight or animation byte is changed: new data is appended to the binary chunk and
the document points at it. A new UV layout splits vertices along its cuts, so those primitives get copied attributes."""
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import struct

import numpy as np

COMPRESSED = ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_meshopt_compression")
MAX_TRIANGLES = 1_500_000


@dataclass
class Part:
    """One triangle primitive in scene space."""
    mesh: int
    index: int
    material: int | None
    name: str
    pos: np.ndarray                 # (V, 3) as shown in the scene
    normal: np.ndarray              # (V, 3)
    tris: np.ndarray                # (T, 3)
    uv: np.ndarray | None           # (V, 2) of the base colour
    colour: np.ndarray | None       # (V, 3) linear vertex colour
    atlas: int = -1                 # which target picture it is painted on
    corner_uv: np.ndarray | None = None    # (T, 3, 2) on that picture
    mirrored: bool = False          # the node mirrors, so `tris` has the stored corner order turned round
    moved: bool = False             # True when corner_uv is a new layout
    tangent: np.ndarray | None = None  # (V, 4) world tangent and bitangent handedness


@dataclass
class Model:
    path: Path
    doc: dict
    blob: bytes
    parts: list = field(default_factory=list)
    pictures: dict | None = None


def to_linear(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(np.asarray(c, np.float32), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


def vertex_normals(pos, tris):
    """Area weighted normals over welded positions, so a UV cut does not show as an edge."""
    _, weld = np.unique(np.round(pos / max(float(np.ptp(pos, axis=0).max()), 1e-12) * 1e6).astype(np.int64),
                        axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    p = pos[tris]
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    out = np.zeros((weld.max() + 1, 3))
    for k in range(3):
        np.add.at(out, weld[tris[:, k]], face)
    return unit(out)[weld].astype(np.float32)


def load(path, *, triangle_limit=MAX_TRIANGLES, instances=False, tangents=False):
    import glbcheck
    doc, blob, _ = glbcheck._parse_glb_container(Path(path))
    used = set(doc.get("extensionsUsed", []))
    if used & set(COMPRESSED):
        raise ValueError("the GLB is compressed: give the version before glbpack")
    model = Model(Path(path), doc, blob or b"")
    accessors, views = doc.get("accessors", []), doc.get("bufferViews", [])

    def read(i):
        if i is None:
            return None
        if "sparse" in accessors[i]:
            raise ValueError("sparse vertex data is not supported")
        a = glbcheck._read_accessor_array(i, accessors, views, [model.blob])
        if a is None:
            raise ValueError("a mesh attribute has no data in this file")
        a = np.array(a)
        if accessors[i].get("normalized") and a.dtype.kind in "iu":
            a = np.maximum(a.astype(np.float32) / np.iinfo(a.dtype).max, -1)
        return a

    seen, nodes = set(), doc.get("nodes", [])
    scene = doc.get("scenes", [{"nodes": range(len(nodes))}])[doc.get("scene", 0)]
    stack = [(i, np.eye(4)) for i in scene.get("nodes", [])]
    while stack:
        i, parent = stack.pop()
        node = nodes[i]
        world = parent @ glbcheck._node_local_matrix(node, i, [])
        stack += [(c, world) for c in node.get("children", [])]
        if "mesh" not in node or (not instances and node["mesh"] in seen):
            continue                    # a mesh placed twice shares its paint
        seen.add(node["mesh"])
        m = np.eye(4) if "skin" in node else world      # skinned vertices ignore their node
        for k, prim in enumerate(doc["meshes"][node["mesh"]]["primitives"]):
            if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                continue
            att = prim["attributes"]
            pos = read(att["POSITION"]).astype(np.float64) @ m[:3, :3].T + m[:3, 3]
            idx = read(prim.get("indices"))
            tris = (np.arange(len(pos)) if idx is None else idx.astype(np.int64)).reshape(-1, 3)
            mirrored = bool(np.linalg.det(m[:3, :3]) < 0)
            if mirrored:
                tris = tris[:, [0, 2, 1]]
            mat = doc.get("materials", [])[prim["material"]] if "material" in prim else {}
            tex = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture", {})
            if "KHR_texture_transform" in tex.get("extensions", {}):
                raise ValueError("a base colour with KHR_texture_transform is not supported: bake it first")
            uv = read(att.get(f"TEXCOORD_{tex.get('texCoord', 0)}"))
            colour = read(att.get("COLOR_0"))
            normal = read(att.get("NORMAL"))
            normal = vertex_normals(pos, tris) if normal is None else \
                unit(normal.astype(np.float64) @ np.linalg.inv(m[:3, :3])).astype(np.float32)
            tangent = read(att.get("TANGENT")) if tangents else None
            if tangent is not None:
                tangent = np.column_stack((unit(tangent[:, :3] @ m[:3, :3].T),
                                           -tangent[:, 3] if mirrored else tangent[:, 3])).astype(np.float32)
            name = node.get("name") or doc["meshes"][node["mesh"]].get("name") or f"mesh{node['mesh']}"
            model.parts.append(Part(node["mesh"], k, prim.get("material"), name, pos, normal, tris,
                                    None if uv is None else uv.astype(np.float64),
                                    None if colour is None else colour[:, :3].astype(np.float32),
                                    mirrored=mirrored, tangent=tangent))
    count = sum(len(p.tris) for p in model.parts)
    if not count:
        raise ValueError("the GLB has no triangles")
    if count > triangle_limit:
        raise ValueError(f"{count} triangles; reduce it to {triangle_limit} or fewer with meshprep first")
    return model


def picture(model, material):
    """(RGBA uint8 picture or None, linear base colour factor) of a material."""
    if material is None:
        return None, np.ones(3, np.float32)
    pbr = model.doc["materials"][material].get("pbrMetallicRoughness", {})
    factor = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3], np.float32)
    if "baseColorTexture" not in pbr:
        return None, factor
    if model.pictures is None:
        import glb_maps
        model.pictures = glb_maps.read_base_colors(model.path)
    if material not in model.pictures:
        raise ValueError("the base colour picture is not embedded PNG, JPEG or WebP: give the version before ktx2")
    return np.asarray(model.pictures[material].convert("RGBA")), factor


def lining(model, name):
    """Plain base colour and finish of a named material in the input model."""
    import glb_maps
    from .paint import base_tone

    index = glb_maps.choose(model.doc, name)
    image, factor = picture(model, index)
    pbr = model.doc["materials"][index].get("pbrMetallicRoughness", {})
    if image is not None:
        sample = image[::max(1, image.shape[0]//64), ::max(1, image.shape[1]//64)].reshape(-1, 4)
        rgb = sample[sample[:, 3] > 0, :3]
        if len(rgb):
            factor *= to_linear(base_tone(rgb) / 255)
    return {"name": name, "rgb": np.rint(to_srgb(factor)*255).astype(int).tolist(),
            "metallic": pbr.get("metallicFactor", 1.), "roughness": pbr.get("roughnessFactor", 1.)}


def save(model, path, atlases):
    """Each atlas has an RGB(A) picture, optional finish and optional roughness/metallic map."""
    from PIL import Image
    import glb_maps
    doc = json.loads(json.dumps(model.doc))
    blob = bytearray(model.blob)

    def view(data, target=None):
        blob.extend(bytes(-len(blob) % 4))
        row = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            row["target"] = target
        blob.extend(data)
        doc.setdefault("bufferViews", []).append(row)
        return len(doc["bufferViews"]) - 1

    def raw(i):
        """Stored values of an accessor, unscaled."""
        import glbcheck
        return np.array(glbcheck._read_accessor_array(i, model.doc["accessors"], model.doc["bufferViews"], [model.blob]))

    def accessor(values, like, target=34962):
        row = {k: v for k, v in like.items() if k not in ("bufferView", "byteOffset", "count", "name", "sparse")}
        size = values.itemsize * (values.shape[1] if values.ndim > 1 else 1)
        if target == 34962 and size % 4:            # vertex data sits on four byte steps
            wide = np.zeros((len(values), size + -size % 4), np.uint8)
            wide[:, :size] = np.ascontiguousarray(values).view(np.uint8).reshape(len(values), size)
            row["bufferView"] = view(wide.tobytes(), target)
            doc["bufferViews"][-1]["byteStride"] = wide.shape[1]
        else:
            row["bufferView"] = view(np.ascontiguousarray(values).tobytes(), target)
        row["count"] = len(values)
        doc["accessors"].append(row)
        return len(doc["accessors"]) - 1

    dot = io.BytesIO()                      # stands in until glb_maps puts the pictures
    Image.new("RGB", (1, 1)).save(dot, "PNG")
    doc.setdefault("images", []).append({"bufferView": view(dot.getvalue()), "mimeType": "image/png"})
    doc.setdefault("samplers", []).append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
    doc.setdefault("textures", []).append({"source": len(doc["images"]) - 1, "sampler": len(doc["samplers"]) - 1})
    # New UVs go to the first set no part of that picture uses, so the old maps keep theirs.
    free = {a: max([sum(k.startswith("TEXCOORD_") for k in doc["meshes"][p.mesh]["primitives"][p.index]["attributes"])
                    for p in model.parts if p.atlas == a]) for a in {p.atlas for p in model.parts if p.moved}}
    made, finishes = {}, {}
    placeholder = len(doc["textures"]) - 1
    for part in model.parts:
        if part.atlas < 0:
            continue
        prim = doc["meshes"][part.mesh]["primitives"][part.index]
        channel = None
        if part.moved:
            channel = free[part.atlas]
            order = part.tris.reshape(-1)
            key = np.column_stack((order, part.corner_uv.reshape(-1, 2).astype(np.float32).view(np.int32)))
            _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
            keep = order[first]                     # source vertex of every new vertex
            for att in (prim["attributes"], *prim.get("targets", [])):
                for name, i in list(att.items()):
                    att[name] = accessor(raw(i)[keep], doc["accessors"][i])
            uv = part.corner_uv.reshape(-1, 2)[first].astype(np.float32)
            new = accessor(uv, {"componentType": 5126, "type": "VEC2"})
            for n in range(channel + 1):            # glTF wants no gap: a part without the lower sets gets this one there
                if n == channel or f"TEXCOORD_{n}" not in prim["attributes"]:
                    prim["attributes"][f"TEXCOORD_{n}"] = new
            index = inverse.reshape(-1).astype(np.uint32)
            if part.mirrored:
                index = index.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
            prim["indices"] = accessor(index, {"componentType": 5125, "type": "SCALAR"}, 34963)
        prim["attributes"].pop("COLOR_0", None)     # its colour is in the picture now
        key = (part.material, part.atlas, channel)
        if key not in made:
            source = (doc["materials"][part.material] if part.material is not None
                      else {"pbrMetallicRoughness": {"metallicFactor": 0}})
            mat = json.loads(json.dumps(source))
            pbr = mat.setdefault("pbrMetallicRoughness", {})
            alpha = pbr.get("baseColorFactor", [1, 1, 1, 1])[3]
            pbr["baseColorFactor"] = [1, 1, 1, alpha]
            coord = channel if channel is not None else pbr.get("baseColorTexture", {}).get("texCoord", 0)
            pbr["baseColorTexture"] = {"index": placeholder, "texCoord": coord}
            finish = atlases[part.atlas].get("finish")
            if finish:
                pbr.update(metallicFactor=finish["metallic"], roughnessFactor=finish["roughness"])
                pbr.pop("metallicRoughnessTexture", None)
                # The supplied finish changes inside. Keep any source occlusion
                # texture on its original UVs, independent of the new map.
                if "finish_map" in atlases[part.atlas]:
                    if part.atlas not in finishes:
                        packed = Image.fromarray(atlases[part.atlas]["finish_map"])
                        data, _ = glb_maps.png(packed)
                        doc["images"].append({"bufferView": view(data), "mimeType": "image/png"})
                        doc["textures"].append({"source": len(doc["images"])-1, "sampler": len(doc["samplers"])-1})
                        finishes[part.atlas] = len(doc["textures"])-1
                    pbr.update(metallicFactor=1., roughnessFactor=1.,
                               metallicRoughnessTexture={"index": finishes[part.atlas], "texCoord": coord})
                for old in ("emissiveTexture", "emissiveFactor"):
                    mat.pop(old, None)
            here = [p for m in model.doc["meshes"] for p in m["primitives"] if p.get("material") == part.material]
            mine = [p for p in model.parts if p.material == part.material and p.atlas == part.atlas]
            if part.material is not None and len(here) == len(mine):    # nothing else wears it: change it in place
                doc["materials"][part.material], made[key] = mat, part.material
            else:
                doc.setdefault("materials", []).append(mat)
                made[key] = len(doc["materials"]) - 1
        prim["material"] = made[key]
    blob.extend(bytes(-len(blob) % 4))
    doc["buffers"] = [{**(doc.get("buffers") or [{}])[0], "byteLength": len(blob)}]
    head = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    head += b" " * (-len(head) % 4)
    draft = Path(path).with_suffix(".draft.glb")
    draft.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(blob)) +
                      struct.pack("<I4s", len(head), b"JSON") + head +
                      struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))
    glb_maps.replace(draft, {index: {"base_color": Image.fromarray(atlases[key[1]]["picture"])}
                             for key, index in made.items()}, Path(path))
    draft.unlink()


def repeated(model):
    """A note for each painted mesh that stands in several places: load() keeps one placement of it."""
    doc = model.doc
    nodes = doc.get("nodes", [])
    scene = doc.get("scenes", [{"nodes": range(len(nodes))}])[doc.get("scene", 0)]
    shown = {part.mesh: part.name for part in model.parts}
    stack, visited, names, many = list(scene.get("nodes", [])), set(), {}, set()
    while stack:
        index = stack.pop()
        if index in visited:
            continue
        visited.add(index)
        node = nodes[index]
        stack.extend(node.get("children", ()))
        if node.get("mesh") in shown:
            names.setdefault(node["mesh"], []).append(node.get("name") or f"node {index}")
            if "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
                many.add(node["mesh"])
    return [f"The mesh of {shown[key]!r} is placed {len(found) if key not in many else 'several'} times. The views show one "
            "placement and every other one gets the same paint. For separate paint, give each placement its own mesh."
            for key, found in names.items() if len(found) > 1 or key in many]

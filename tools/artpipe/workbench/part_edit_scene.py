"""Read and update static named GLB meshes while preserving the scene and its materials."""

from copy import deepcopy
from dataclasses import dataclass
import io
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

import glb_maps
import glbcheck
import spatial
from workbench.posed import placed
from workbench.sight import from_glb, to_glb


@dataclass
class Batch:
    """Triangles and ordinary vertex attributes, per corner, in world millimetres."""

    points: np.ndarray
    attrs: dict
    material: int | None

    def take(self, rows):
        return Batch(
            self.points[rows],
            {key: value[rows] for key, value in self.attrs.items()},
            self.material,
        )


def unit(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-20)


def fitted_tangent(tangents, normals=None):
    xyz = tangents[..., :3]
    if normals is not None:
        xyz = xyz - (xyz * normals).sum(axis=-1, keepdims=True) * normals
    return np.concatenate((unit(xyz), np.where(tangents[..., 3:] >= 0, 1, -1)), axis=-1)


def points_mm(values, what):
    values = np.asarray(values, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"{what} needs three finite workbench coordinates")
    return values


def frame(direction, up=None):
    """Three columns: across, up in the joint plane, and the outward axis."""
    z = points_mm(direction, "joint direction")
    if np.linalg.norm(z) < 1e-12:
        raise ValueError("joint direction must be nonzero")
    z = unit(z)
    choices = [1, 0, 2]
    up = (
        np.eye(3)[choices[abs(z[choices]).argmin()]]
        if up is None
        else points_mm(up, "joint up")
    )
    across = np.cross(up, z)
    if np.linalg.norm(across) < 1e-12:
        raise ValueError("joint up must differ from its axis")
    across = unit(across)
    return np.column_stack((across, np.cross(z, across), z))


class EditScene:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.doc, data, extras = glbcheck._parse_glb_container(self.path)
        del extras
        if self.doc.get("animations") or self.doc.get("skins"):
            raise ValueError(
                "part editing takes a static GLB; export the required pose first"
            )
        if set(self.doc.get("extensionsUsed", [])) & {
            "KHR_draco_mesh_compression",
            "EXT_meshopt_compression",
            "EXT_mesh_gpu_instancing",
            "KHR_materials_variants",
            "KHR_texture_basisu",
        }:
            raise ValueError(
                "part editing takes a plain uncompressed GLB with fixed materials and no GPU instances"
            )
        if any(
            "uri" in row
            for row in self.doc.get("buffers", []) + self.doc.get("images", [])
        ):
            raise ValueError(
                "embed external buffers and images in the GLB before editing"
            )
        self.buffer = spatial.GLBuffer()
        self.buffer.data = bytearray(data or b"")
        self.buffer.views = self.doc.setdefault("bufferViews", [])
        for key in (
            "nodes",
            "meshes",
            "accessors",
            "materials",
            "textures",
            "images",
            "samplers",
        ):
            self.doc.setdefault(key, [])
        self.material_copies = {}
        self.images = {}

    @property
    def nodes(self):
        return self.doc["nodes"]

    def parent(self, index):
        return next(
            (i for i, row in enumerate(self.nodes) if index in row.get("children", [])),
            None,
        )

    def world(self, index):
        parent = self.parent(index)
        own = placed(self.nodes[index])
        return own if parent is None else self.world(parent) @ own

    def active(self):
        def below(ids):
            for index in ids:
                yield index
                yield from below(self.nodes[index].get("children", []))

        return list(
            dict.fromkeys(
                below(self.doc["scenes"][self.doc.get("scene", 0)].get("nodes", []))
            )
        )

    def find(self, name, *, mesh=True):
        ids = [i for i in self.active() if not mesh or "mesh" in self.nodes[i]]
        matches = [i for i in ids if name is None or self.nodes[i].get("name") == name]
        if len(matches) != 1:
            names = [self.nodes[i].get("name", f"node {i}") for i in ids]
            raise ValueError(
                f"expected exactly one {'mesh ' if mesh else ''}node {name!r}; available: {names}"
            )
        return matches[0]

    def read(self, index):
        row = self.doc["accessors"][index]
        if "sparse" in row:
            raise ValueError("sparse mesh attributes must be expanded before editing")
        data = glbcheck._read_accessor_array(
            index, self.doc["accessors"], self.buffer.views, [self.buffer.data]
        )
        if data is None:
            raise ValueError("missing geometry accessor data")
        if row.get("normalized") and data.dtype.kind in "iu":
            return np.maximum(data.astype(np.float64) / np.iinfo(data.dtype).max, -1.0)
        # Later writes can reallocate the scene's bytearray while a caller
        # still uses the accessor. Keep the returned values independent.
        return data.copy()

    def geometry(self, index, *, shading=True):
        result = []
        world = self.world(index)
        if not np.isfinite(world).all() or not np.array_equal(world[3], [0, 0, 0, 1]):
            raise ValueError("editable nodes need a finite affine transform")
        linear = world[:3, :3]
        orientation, _ = np.linalg.slogdet(linear)
        if orientation == 0:
            raise ValueError("editable nodes need a nonsingular transform")
        for prim in self.doc["meshes"][self.nodes[index]["mesh"]]["primitives"]:
            if (
                prim.get("mode", 4) != 4
                or prim.get("targets")
                or prim.get("extensions")
            ):
                raise ValueError(
                    "editable primitives must be plain triangles without shape keys or extensions"
                )
            att = prim["attributes"]
            pos = self.read(att["POSITION"])
            keys = [k for k in att if k.startswith(("TEXCOORD_", "COLOR_"))]
            attrs = {k: self.read(att[k]) for k in keys}
            if shading and "NORMAL" in att:
                attrs["NORMAL"] = unit(
                    from_glb(self.read(att["NORMAL"]) @ np.linalg.inv(linear))
                )
            if shading and "TANGENT" in att:
                original = self.read(att["TANGENT"])
                tangent = np.column_stack(
                    (from_glb(original[:, :3] @ linear.T), original[:, 3] * orientation)
                )
                attrs["TANGENT"] = fitted_tangent(tangent, attrs.get("NORMAL"))
            indices = self.read(prim["indices"]) if "indices" in prim else np.arange(len(pos), dtype=np.uint32)
            if indices.ndim != 1 or indices.dtype.kind != "u" or len(indices) % 3 or np.any(indices >= len(pos)):
                raise ValueError("invalid triangle indices")
            faces = indices.reshape(-1, 3)
            if orientation < 0:
                faces = faces[:, ::-1]
            at = from_glb(pos @ linear.T + world[:3, 3])
            result.append(
                Batch(
                    at[faces],
                    {k: v[faces] for k, v in attrs.items()},
                    prim.get("material"),
                )
            )
        if not result:
            raise ValueError("the part has no triangles")
        return result

    def view_bytes(self, index):
        view = self.buffer.views[index]
        start = view.get("byteOffset", 0)
        return bytes(self.buffer.data[start : start + view["byteLength"]])

    def texture(self, index):
        image = glb_maps.image_index(self.doc, {"index": index})
        if image not in self.images:
            row = self.doc["images"][image]
            with Image.open(io.BytesIO(self.view_bytes(row["bufferView"]))) as picture:
                self.images[image] = picture.copy()
        return self.images[image]

    def add_texture(self, picture, sampler=None):
        data, _ = glb_maps.png(picture)
        images = self.doc["images"]
        images.append({"bufferView": self.buffer.append(data), "mimeType": "image/png"})
        tex = {"source": len(images) - 1}
        if sampler is not None:
            tex["sampler"] = sampler
        textures = self.doc["textures"]
        textures.append(tex)
        return len(textures) - 1

    def add_material(self, material):
        rows = self.doc["materials"]
        rows.append(material)
        return len(rows) - 1

    def import_material(self, other, index):
        if index is None or other is self:
            return index
        key = (other.path, index)
        if key not in self.material_copies:
            material = deepcopy(other.doc["materials"][index])
            textures = {}
            for row in texture_fields(material):
                source = row["index"]
                if source not in textures:
                    texture = other.doc["textures"][source]
                    sampler = None
                    if "sampler" in texture:
                        self.doc["samplers"].append(
                            deepcopy(other.doc["samplers"][texture["sampler"]])
                        )
                        sampler = len(self.doc["samplers"]) - 1
                    textures[source] = self.add_texture(other.texture(source), sampler)
                row["index"] = textures[source]
            self.material_copies[key] = self.add_material(material)
        return self.material_copies[key]

    def add_node(self, name, parent=None):
        if not name or any(self.nodes[i].get("name") == name for i in self.active()):
            raise ValueError(f"part name already exists or is empty: {name!r}")
        index = len(self.nodes)
        self.nodes.append({"name": name})
        owner = (
            self.nodes[parent]
            if parent is not None
            else self.doc["scenes"][self.doc.get("scene", 0)]
        )
        owner.setdefault("children" if parent is not None else "nodes", []).append(
            index
        )
        return index

    def remove_mesh(self, index):
        self.nodes[index].pop("mesh")
        self.nodes[index].pop("weights", None)
        if not any(self.nodes[index].get(key) for key in ("children", "extensions")) and "camera" not in self.nodes[index]:
            parent = self.parent(index)
            if parent is not None:
                self.nodes[parent]["children"].remove(index)
            for scene in self.doc["scenes"]:
                if index in scene.get("nodes", []):
                    scene["nodes"].remove(index)

    def accessor(self, data, *, indices=False, bounds=False):
        arr = np.ascontiguousarray(data, dtype="<u4" if indices else "<f4")
        width = 1 if indices else arr.shape[1]
        view = self.buffer.append(arr.tobytes(), 34963 if indices else 34962)
        row = {
            "bufferView": view,
            "componentType": 5125 if indices else 5126,
            "count": len(arr),
            "type": "SCALAR" if width == 1 else f"VEC{width}",
        }
        if bounds:
            row.update(min=arr.min(axis=0).tolist(), max=arr.max(axis=0).tolist())
        self.doc["accessors"].append(row)
        return len(self.doc["accessors"]) - 1

    def set_mesh(self, index, batches):
        world = self.world(index)
        linear = world[:3, :3]
        inverse = np.linalg.inv(linear)
        orientation = np.sign(np.linalg.det(linear))
        primitives = []
        for batch in batches:
            if not len(batch.points):
                continue
            points = batch.points
            attrs = dict(batch.attrs)
            if "NORMAL" not in attrs:
                normal = unit(
                    np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
                )
                attrs["NORMAL"] = np.broadcast_to(normal[:, None, :], points.shape)
            attrs["NORMAL"] = unit(to_glb(attrs["NORMAL"]) @ linear)
            if "TANGENT" in attrs:
                tangents = attrs["TANGENT"]
                local = np.concatenate(
                    (
                        to_glb(tangents[..., :3]) @ inverse.T,
                        tangents[..., 3:] * orientation,
                    ),
                    axis=-1,
                )
                attrs["TANGENT"] = fitted_tangent(local, attrs["NORMAL"])
            attrs["POSITION"] = (to_glb(points) - world[:3, 3]) @ inverse.T
            if orientation < 0:
                attrs = {key: a[:, ::-1] for key, a in attrs.items()}
            keys = sorted(attrs)
            widths = [attrs[key].shape[-1] for key in keys]
            rows = np.column_stack(
                [attrs[key].reshape(-1, w) for key, w in zip(keys, widths)]
            ).astype("<f4")
            if not np.isfinite(rows).all():
                raise ValueError("edited mesh has nonfinite attributes")
            verts, corners = np.unique(rows, axis=0, return_inverse=True)
            pieces = np.split(verts, np.cumsum(widths)[:-1], axis=1)
            attributes = {
                key: self.accessor(value, bounds=key == "POSITION")
                for key, value in zip(keys, pieces)
            }
            primitive = {
                "attributes": attributes,
                "indices": self.accessor(corners, indices=True),
            }
            if batch.material is not None:
                primitive["material"] = batch.material
            primitives.append(primitive)
        if not primitives:
            raise ValueError("the edit would leave the part with no faces")
        self.nodes[index]["mesh"] = len(self.doc["meshes"])
        self.doc["meshes"].append(
            {"name": self.nodes[index]["name"], "primitives": primitives}
        )

    def write(self, output, *, force=False, inputs=()):
        output = Path(output).resolve()
        if output in {self.path, *(Path(p).resolve() for p in inputs)}:
            raise ValueError("the output must differ from all input paths")
        if output.exists() and not force:
            raise ValueError(f"{output} already exists; use --force for this output")
        if not any("mesh" in self.nodes[i] for i in self.active()):
            raise ValueError("the edit would leave the scene empty")
        compact(self.doc, self.buffer)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".part-edit-", dir=output.parent
        ) as stage:
            temp = Path(stage) / "result.glb"
            self.buffer.write(temp, self.doc)
            if force:
                os.replace(temp, output)
            else:
                from paths import publish_new

                publish_new(temp, output)


def texture_fields(row):
    if isinstance(row, dict):
        for key, item in row.items():
            if (
                key.lower().endswith("texture")
                and isinstance(item, dict)
                and "index" in item
            ):
                yield item
            else:
                yield from texture_fields(item)
    elif isinstance(row, list):
        for item in row:
            yield from texture_fields(item)


def compact(doc, buffer):
    """Drop unreachable static geometry and its old bytes, keeping the scene tree."""
    reachable = set()

    def walk(index):
        if index not in reachable:
            reachable.add(index)
            for child in doc["nodes"][index].get("children", []):
                walk(child)

    for scene in doc["scenes"]:
        for index in scene.get("nodes", []):
            walk(index)

    def retain(key, ids):
        ids = sorted(set(ids))
        doc[key] = [doc[key][i] for i in ids]
        return {old: new for new, old in enumerate(ids)}

    change = retain("nodes", reachable)
    for row in [*doc["nodes"], *doc["scenes"]]:
        for key in ("nodes", "children"):
            if key in row:
                row[key] = [change[i] for i in row[key]]
    meshes = retain("meshes", [row["mesh"] for row in doc["nodes"] if "mesh" in row])
    for row in doc["nodes"]:
        if "mesh" in row:
            row["mesh"] = meshes[row["mesh"]]
    primitives = [p for mesh in doc["meshes"] for p in mesh["primitives"]]
    materials = retain(
        "materials", [p["material"] for p in primitives if "material" in p]
    )
    attribute_sets = [attributes for p in primitives for attributes in
                      (p["attributes"], *p.get("targets", []))]
    accessors = [index for attributes in attribute_sets for index in attributes.values()]
    for p in primitives:
        if "indices" in p:
            accessors.append(p["indices"])
        if "material" in p:
            p["material"] = materials[p["material"]]
    change = retain("accessors", accessors)
    for attributes in attribute_sets:
        for key, index in attributes.items():
            attributes[key] = change[index]
    for p in primitives:
        if "indices" in p:
            p["indices"] = change[p["indices"]]
    # glb_maps compacts unused image views and updates texture references.
    # Compact other unreferenced ranges here before invoking its image pass.
    refs = [r for r in [*doc["accessors"], *doc["images"]] if "bufferView" in r]
    for accessor in doc["accessors"]:
        if "sparse" in accessor:
            refs.extend(accessor["sparse"][key] for key in ("indices", "values"))
    keep = sorted({r["bufferView"] for r in refs})
    new = spatial.GLBuffer()
    mapping = {}
    for i in keep:
        row = deepcopy(buffer.views[i])
        start = row.get("byteOffset", 0)
        mapping[i] = new.append(bytes(buffer.data[start : start + row["byteLength"]]))
        new.views[-1].update(
            {k: v for k, v in row.items() if k in ("target", "byteStride")}
        )
    for row in refs:
        row["bufferView"] = mapping[row["bufferView"]]
    buffer.data, buffer.views = new.data, new.views
    glb_maps.compact(doc, buffer)

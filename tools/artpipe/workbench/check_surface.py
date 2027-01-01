"""Geometry and material samples for the two sheet checks that inspect surfaces."""
from pathlib import Path

import numpy as np
from PIL import Image

import glb_maps
from capabilities.retexture import mesh, raster
from depth_map import eight_bit
from workbench.sight import Sight, from_glb


class Surface:
    def __init__(self, path, *, slots=("base_color", "normal", "orm"), largest=None):
        """`slots` and `largest` (pixels) keep the memory small where only some maps or coarse colours count."""
        self.model = mesh.load(path, instances=True, tangents=True)
        self.parts = self.model.parts
        self.position = from_glb(np.concatenate([p.pos[p.tris] for p in self.parts])).astype(np.float32)
        self.normal = (from_glb(np.concatenate([p.normal[p.tris] for p in self.parts])) / 1000).astype(np.float32)
        self.uv = np.concatenate([p.uv[p.tris] if p.uv is not None else np.zeros((len(p.tris), 3, 2))
                                  for p in self.parts]).astype(np.float32)
        self.vertex_colour = np.concatenate([p.colour[p.tris] if p.colour is not None else np.ones((len(p.tris), 3, 3))
                                             for p in self.parts]).astype(np.float32)
        counts = [len(p.tris) for p in self.parts]
        self.first_face = np.cumsum([0, *counts[:-1]])
        self.owner = np.repeat(np.arange(len(self.parts)), counts)
        self.material = np.repeat([p.material if p.material is not None else -1 for p in self.parts], counts)
        self.rows = {i: row for i, row in enumerate(glb_maps.read(self.model.path, slots))}
        self.docs = {i: row for i, row in enumerate(self.model.doc.get("materials", []))}
        self.rows[-1], self.docs[-1] = {"name": "(default)", "maps": {}, "unread": {}}, {}
        pictures = {}
        for i, row in self.rows.items():
            row["wrap"] = {}
            for slot, image in row["maps"].items():
                linear_colour = slot == "base_color"
                key = (id(image), linear_colour)
                if key not in pictures:
                    if largest and max(image.size) > largest:
                        ratio = largest / max(image.size)
                        image = image.resize([max(1, round(s * ratio)) for s in image.size], Image.Resampling.BOX)
                    pixels = np.asarray(image, dtype=np.float32) / 255
                    if linear_colour:
                        pixels[..., :3] = mesh.to_linear(pixels[..., :3])
                    pictures[key] = pixels
                row["maps"][slot] = pictures[key]
                holder, field = glb_maps.holder(self.docs[i], slot)
                info = holder.get(field, {})
                texture = self.model.doc["textures"][info["index"]]
                sampler = self.model.doc["samplers"][texture["sampler"]] if "sampler" in texture else {}
                row["wrap"][slot] = tuple(sampler.get(axis, 10497) for axis in ("wrapS", "wrapT"))
                pbr = self.docs[i].get("pbrMetallicRoughness", {})
                if (info.get("texCoord", 0) != pbr.get("baseColorTexture", {}).get("texCoord", 0)
                    or "KHR_texture_transform" in info.get("extensions", {})):
                    row["unread"][slot] = "uses separate texture coordinates or a texture transform"
            for slot in row["unread"]:
                row["maps"].pop(slot, None)

    def rasterize(self, cam, size, selector=slice(None)):
        indices = np.arange(len(self.position))[selector]
        if not len(indices):
            raise ValueError("the named part has no triangles")
        points = self.position[indices]
        xy, z = cam.project(points)
        face, weights, _, depth = raster.fill(xy, size, z)
        seen = face >= 0
        if cam.distance:
            bary = weights[seen] * -z[face[seen]]
            weights[seen] = bary / bary.sum(1, keepdims=True)
        return np.where(seen, indices[face], -1), weights, depth

    def samples(self, faces, weights):
        shade_normal = self.mesh_normals(faces, weights)
        vertex_colour = (self.vertex_colour[faces] * weights[..., None]).sum(1)
        coords = (self.uv[faces] * weights[..., None]).sum(1)
        material = self.material[faces]
        base = np.ones((len(faces), 3), np.float32)
        rm = np.ones((len(faces), 2), np.float32)
        normal = np.tile([0., 0., 1.], (len(faces), 1))
        has_normal = np.zeros(len(faces), bool)
        has_color = np.zeros(len(faces), bool)
        for i in np.unique(material):
            select = material == i
            doc = self.docs[i]
            pbr = doc.get("pbrMetallicRoughness", {})
            maps, wrapping = (self.rows[i][key] for key in ("maps", "wrap"))
            uv = coords[select]
            if "base_color" in maps:
                base[select] = sample(maps["base_color"], uv, wrapping["base_color"])[:, :3]
                has_color[select] = True
            base[select] *= np.asarray(pbr.get("baseColorFactor", [1., 1., 1., 1.]))[:3]
            if "orm" in maps:
                rm[select] = sample(maps["orm"], uv, wrapping["orm"])[:, 1:3]
            rm[select] *= (pbr.get("roughnessFactor", 1.), pbr.get("metallicFactor", 1.))
            if "normal" in maps:
                local = sample(maps["normal"], uv, wrapping["normal"])[:, :3] * 2 - 1
                local[:, :2] *= doc["normalTexture"].get("scale", 1.)
                normal[select] = mesh.unit(local)
                has_normal[select] = True
        base *= vertex_colour
        has_color |= (abs(vertex_colour - 1) > 1e-4).any(1)
        if has_normal.any():
            # UV derivatives supply a frame for primitives without exported tangents.
            use = np.flatnonzero(has_normal)
            tri, tex = self.position[faces[use]], self.uv[faces[use]]
            e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            d1, d2 = tex[:, 1] - tex[:, 0], tex[:, 2] - tex[:, 0]
            det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            n = shade_normal[use]
            t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * np.sign(det[:, None])
            crosses = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * np.sign(det[:, None])
            authored = np.zeros(len(use), bool)
            handedness = np.zeros(len(use))
            owners = self.owner[faces[use]]
            for index in np.unique(owners):
                part = self.parts[index]
                if part.tangent is None:
                    continue
                chosen = owners == index
                pixels = use[chosen]
                local_faces = faces[pixels] - self.first_face[index]
                stored = (part.tangent[part.tris[local_faces]] * weights[pixels, :, None]).sum(1)
                t[chosen] = from_glb(stored[:, :3]) / 1000
                authored[chosen] = True
                handedness[chosen] = np.sign(stored[:, 3])
            tangent = mesh.unit(t - (t * n).sum(1, keepdims=True) * n)
            side = np.cross(n, tangent)
            handedness[~authored] = np.sign((side[~authored] * crosses[~authored]).sum(1))
            side *= handedness[:, None]
            xyz = normal[use]
            updated = mesh.unit(tangent * xyz[:, :1] + side * xyz[:, 1:2] + n * xyz[:, 2:])
            valid = (authored | (abs(det) > 1e-10)) & (handedness != 0) & (np.linalg.norm(side, axis=1) > .5)
            has_normal[use] = valid
            shade_normal[use] = np.where(valid[:, None], updated, n)
        return mesh.to_srgb(base), rm, normal, shade_normal, has_color, has_normal

    def mesh_normals(self, faces, weights):
        """Exported geometric shading normals, before applying any texture map."""
        return mesh.unit((self.normal[faces] * weights[..., None]).sum(1))


def sample(image, uv, wrapping):
    """Bilinear level-zero lookup with the glTF address mode of each axis."""
    h, w = image.shape[:2]
    pixels = []
    for coords, size, mode in zip(uv.T, (w, h), wrapping):
        if mode == 33648:  # MIRRORED_REPEAT
            coords = 1 - np.abs(coords % 2 - 1)
        pixels.append(coords * size if mode == 10497 else np.clip(coords * size, .5, size - .5))
    return raster.sample(image, *pixels, wrap=True)


def registered_details(sheet):
    """Yield the two views of each feature with their shared camera."""
    for detail in sheet.get("details", ()):
        yield tuple(
            {**detail["camera"], "name": detail["name"] + suffix, "image": detail[lighting],
             "lighting_role": "details." + lighting}
            for lighting, suffix in (("standard", ""), ("low_side", " (low side)"))
        )


def scaled_camera(entry, dimensions, max_side=None):
    cam = Sight.read(entry, dimensions)
    cam.source_scale = cam.scale
    if max_side and max(dimensions) > max_side:
        ratio = max_side / max(dimensions)
        cam.pixel *= ratio
        cam.scale *= ratio
        cam.size = tuple(max(1, round(d * ratio)) for d in dimensions)
    return cam


def picture(folder, entry, max_side=None):
    path = Path(folder) / entry["image"]
    with Image.open(path) as source:
        image = eight_bit(source).convert("RGBA")
    cam = scaled_camera(entry, image.size, max_side)
    if cam.size != image.size:
        image = image.resize(cam.size, Image.Resampling.LANCZOS)
    return cam, np.asarray(image)

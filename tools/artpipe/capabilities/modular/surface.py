"""Write a self-contained static part. Mesh views precede replaceable texture data."""
import io
import numpy as np
from PIL import Image

import depth_map
from spatial import GLBuffer

from .toon import apply


def linear(rgb):
    c = np.frombuffer(bytes.fromhex(rgb[1:]), np.uint8) / 255.
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055)**2.4).tolist()


def projection(mesh, band, repeat, hull):
    """Unroll each planar face in metres. Keep parallel faces aligned across bays."""
    n = mesh.face_normals.copy()
    if hull:
        # Box projection keeps detail coherent across neighbouring facets.
        axis = abs(n).argmax(axis=1)
        n = np.eye(3)[axis] * np.sign(n[np.arange(len(axis)), axis])[:, None]
    # Keep U along the length of a trim and along +X on a horizontal top.
    up = np.where(abs(n[:, 1:2]) > .999999, [0, 0, -1], [0, 1, 0])
    tangent = np.cross(up, n)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    down = np.cross(tangent, n)
    uv = np.stack([np.einsum("fvi,fi->fv", mesh.triangles, axis)
                   for axis in (tangent, down)], axis=-1) / repeat
    if band:
        # Fit V to the selected horizontal strip. U continues at kit density.
        groups = np.round(n, 7)
        for group in np.unique(groups, axis=0):
            mask = (groups == group).all(axis=1)
            v = uv[mask, :, 1]
            uv[mask, :, 1] = band[0] + (band[1]-band[0]) * (v-v.min()) / np.ptp(v)
    return uv.reshape(-1, 2)


def export(path, step, resolve, parts, report):
    buf = GLBuffer()
    doc = dict(asset={"version": "2.0", "generator": "artpipe.modular"},
               scene=0, scenes=[{"nodes": []}], nodes=[], meshes=[], materials=[], accessors=[])
    maps = []
    transparent = set()
    for image in step.get("maps", []):
        with Image.open(resolve(image)) as im:
            png = io.BytesIO()
            pixels = depth_map.eight_bit(im).convert("RGBA" if im.has_transparency_data else "RGB")
            if pixels.mode == "RGBA" and pixels.getchannel("A").getextrema()[0] < 255:
                transparent.add(len(maps))
            pixels.save(png, format="PNG")
            maps.append((im.size, png.getvalue()))

    def accessor(data, kind, **extra):
        scalar = kind == "SCALAR"
        data = np.asarray(data, dtype="<u4" if scalar else "<f4")
        view = buf.append(data.tobytes(), 34963 if scalar else 34962)
        doc["accessors"].append(dict(bufferView=view, componentType=5125 if scalar else 5126,
                                     count=len(data), type=kind, **extra))
        return len(doc["accessors"])-1

    slots = step["materials"]
    used = set()
    definitions = {}
    report["material_ids"] = {}
    report["materials"] = {}
    for name, role, mesh in parts:
        key = next((k for k in (name, role, "surface") if k in slots), role)
        used.add(key)
        mat = slots.get(key, {})
        ident = mat.get("id", key)
        size = {maps[mat[k]][0] for k in ("albedo", "normal", "orm") if k in mat}
        if len(size) > 1:
            raise ValueError(f"Use aligned maps for {ident}")
        pixels = next(iter(size), (512, 512))
        repeat = np.array(pixels) / report["texels_per_meter"]
        if ident in definitions and definitions[ident][1] != mat:
            raise ValueError(f"Conflicting material definitions for {ident}")
        if ident not in definitions:
            definitions[ident] = (len(doc["materials"]), mat)
            opacity = mat.get("opacity", 1)
            pbr = dict(baseColorFactor=linear(mat.get("color", "#ffffff")) + [opacity],
                       metallicFactor=mat.get("metallic", 1 if "orm" in mat else 0),
                       roughnessFactor=mat.get("roughness", 1))
            surface = dict(name=ident, pbrMetallicRoughness=pbr, doubleSided=step["part"] == "sheet")
            if opacity < 1 or mat.get("albedo") in transparent:
                surface["alphaMode"] = "BLEND"
            if "albedo" in mat:
                pbr["baseColorTexture"] = dict(index=mat["albedo"])
            if "normal" in mat:
                surface["normalTexture"] = dict(index=mat["normal"])
            if "orm" in mat:
                pbr["metallicRoughnessTexture"] = surface["occlusionTexture"] = dict(index=mat["orm"])
            apply(surface, mat, doc)
            doc["materials"].append(surface)
            report["materials"][ident] = dict(metres_per_repeat=repeat.tolist(), **mat)
        report["material_ids"][name] = ident
        if step["part"] == "sheet":
            # No attribute seams on a sheet. Keep one vertex per grid point.
            pos = mesh.vertices.astype("<f4")
            normals = np.broadcast_to([0., 1., 0.], pos.shape)
            uv = pos[:, [0, 2]] / repeat
            if "band" in mat:
                top, bottom = mat["band"]
                uv[:, 1] = top + (bottom-top)*pos[:, 2]/step["depth"]
            indices = mesh.faces.ravel()
        else:
            uv = projection(mesh, mat.get("band"), repeat, step["part"] == "hull")
            if step["profile"].get("smooth"):
                normals = mesh.vertex_normals[mesh.faces].reshape(-1, 3)
            else:
                normals = np.repeat(mesh.face_normals, 3, axis=0)
            pos = mesh.triangles.reshape(-1, 3).astype("<f4")
            indices = np.arange(len(pos))
        attrs = dict(POSITION=accessor(pos, "VEC3", min=pos.min(0).tolist(), max=pos.max(0).tolist()),
                     NORMAL=accessor(normals, "VEC3"), TEXCOORD_0=accessor(uv, "VEC2"))
        prim = dict(attributes=attrs, indices=accessor(indices, "SCALAR"),
                    material=definitions[ident][0])
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append(dict(name=name, mesh=len(doc["meshes"])))
        doc["meshes"].append(dict(name=name, primitives=[prim]))
    if slots.keys() - used:
        raise ValueError(f"Unmatched material slots {sorted(slots.keys()-used)}")
    if maps:
        doc["images"] = [dict(bufferView=buf.append(png), mimeType="image/png") for _, png in maps]
        doc["textures"] = [dict(source=i) for i in range(len(maps))]
    buf.write(path, doc)

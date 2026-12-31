"""Patch the JSON and append only changed binary streams to a static or rigged GLB."""
from io import BytesIO

from PIL import Image

import depth_map
import glb_animation
import glbcheck
import spatial
import vrm
from . import expressions, plan, surface


class Asset:
    def __init__(self, source, images, *, avatar=False, proxies=()):
        self.images = images
        self.proxies = list(proxies)
        self.doc = glb_animation.self_contained(source)
        self.require_skin = avatar or bool(self.doc.get("skins"))
        glbcheck.inspect_glb(source, require_skin=self.require_skin, check_quality=False)
        if self.doc.get("extensionsRequired"):
            raise ValueError("Expand required extensions before editing the GLB")
        self.buf = glb_animation.binary_buffer(source, self.doc)
        self.parts = self.doc.setdefault("extras", {}).setdefault(
            "artpipeLook", dict(materials={}, atlases={}, expressions={}))
        self.primitives = {}
        for mesh in self.doc["meshes"]:
            for prim in mesh["primitives"]:
                self.primitives.setdefault(prim.get("material"), []).append(prim)

    def proxy(self, i):
        """World-space vertices and normals of every mesh in a proxy GLB."""
        import numpy as np
        from .geometry import read, unit
        doc = glb_animation.self_contained(self.proxies[i])
        data = glb_animation.binary_buffer(self.proxies[i], doc).data
        verts, normals = [], []
        pending = [(n, np.eye(4)) for n in doc["scenes"][doc.get("scene", 0)]["nodes"]]
        while pending:
            idx, parent = pending.pop()
            node = doc["nodes"][idx]
            world = parent @ _matrix(node)
            pending.extend((c, world) for c in node.get("children", []))
            for prim in doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []:
                if "NORMAL" not in prim["attributes"]:
                    raise ValueError("Proxy meshes need NORMAL")
                p = read(doc, data, prim["attributes"]["POSITION"]).astype(float)
                n = read(doc, data, prim["attributes"]["NORMAL"]).astype(float)
                verts.append(p @ world[:3, :3].T + world[:3, 3])
                normals.append(unit(n @ np.linalg.inv(world[:3, :3]), n))
        if not verts:
            raise ValueError("Proxy GLB has no meshes")
        return np.concatenate(verts), np.concatenate(normals)

    def use(self, *extensions):
        used = self.doc.setdefault("extensionsUsed", [])
        used.extend(k for k in extensions if k not in used)

    def image(self, i):
        with Image.open(self.images[i]) as im:
            return depth_map.eight_bit(im).convert("RGBA")

    def texture(self, index):
        tex = self.doc["textures"][index]
        image = self.doc["images"][tex["source"]]
        view = self.buf.views[image["bufferView"]]
        offset = view.get("byteOffset", 0)
        with Image.open(BytesIO(self.buf.data[offset:offset+view["byteLength"]])) as im:
            return depth_map.eight_bit(im).convert("RGBA")

    def embed(self, im, name, *, clamp=False, sampler=None):
        data = BytesIO()
        im.save(data, format="PNG")
        images = self.doc.setdefault("images", [])
        textures = self.doc.setdefault("textures", [])
        tex = dict(source=len(images), name=name)
        if clamp:
            samplers = self.doc.setdefault("samplers", [])
            settings = dict(magFilter=9729, minFilter=9729, wrapS=33071, wrapT=33071)
            if settings not in samplers:
                samplers.append(settings)
            sampler = samplers.index(settings)
        if sampler is not None:
            tex["sampler"] = sampler
        images.append(dict(name=name, bufferView=self.buf.append(data.getvalue()), mimeType="image/png"))
        textures.append(tex)
        return len(textures)-1

    def patch(self, step):
        for group, apply in (("materials", surface.apply), ("atlases", expressions.pack)):
            for name, changes in step[group].items():
                ids = [i for i, m in enumerate(self.doc.get("materials", [])) if m.get("name") == name]
                if len(ids) != 1 or ids[0] not in self.primitives:
                    raise ValueError(f"Expected one assigned material named {name}")
                if name in self.parts["atlases" if group == "materials" else "materials"]:
                    raise ValueError(f"Use a dedicated atlas material for {name}")
                records = self.parts[group]
                records[name] = apply(self, name, ids[0], changes, records.get(name, {}), self.primitives[ids[0]])
        self.parts["expressions"].update(step["expressions"])
        return expressions.bindings(self.doc, self.parts["atlases"], self.parts["expressions"])

    def describe(self, dest, bindings):
        parts = dest / "parts"
        parts.mkdir()
        spatial.write_json(parts / "expressions.json", bindings)
        report = dict(materials={}, atlases={}, expressions=self.parts["expressions"], bindings=bindings, hulls={})
        for name, record in self.parts["materials"].items():
            i = record["material"]
            folder = dest / plan.folder(name)
            folder.mkdir()
            files = {}
            for key, image in surface.maps(self, record):
                path = folder / (key + ".png")
                image.save(path)
                files[key] = path.relative_to(dest).as_posix()
            normals = [p["attributes"].get("NORMAL") for p in self.primitives[i]]
            report["materials"][name] = dict(record, maps=files, normals=normals,
                                              parameters=self.doc["materials"][i])
            if not record.get("hull", {"detached": True})["detached"]:
                ink = self.doc["materials"][record["hull"]["material"]]
                report["hulls"][name] = dict(record["hull"], name=ink["name"],
                                             color=ink["pbrMetallicRoughness"]["baseColorFactor"][:3])
        for name, record in self.parts["atlases"].items():
            folder = dest / plan.folder(name)
            folder.mkdir()
            sheet = self.texture(record["texture"])
            sheet.save(folder / "atlas.png")
            tiles = {}
            for label, region in record["regions"].items():
                tile = folder / plan.tile_file(label)
                sheet.crop(region["box"]).save(tile)
                tiles[label] = tile.relative_to(dest).as_posix()
            report["atlases"][name] = dict(record, tiles=tiles, atlas=(folder / "atlas.png").relative_to(dest).as_posix())
        spatial.write_json(dest / "look.json", report)


def _matrix(node):
    import numpy as np
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    rot = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                    [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                    [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    m = np.eye(4)
    m[:3, :3] = rot * np.array(node.get("scale", [1, 1, 1]))
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def run(step, dest, resolve, render):
    source = resolve(step["input"])
    asset = Asset(source, [resolve(ref) for ref in step.get("images", [])], avatar="vrm" in step,
                  proxies=[resolve(ref) for ref in step.get("proxies", [])])
    bindings = asset.patch(step)
    path = dest / "look.glb"
    asset.buf.write(path, asset.doc)
    glbcheck.inspect_glb(path, require_skin=asset.require_skin, check_quality=False)
    asset.describe(dest, bindings)
    if "vrm" in step:
        avatar = dest / "look.vrm"
        vrm.export(path, avatar, step["vrm"], expressions=bindings)
        model, _, _ = vrm.read(avatar)
        if (model["extensions"]["VRMC_vrm"].get("expressions", {}) != bindings
                or model.get("materials") != asset.doc.get("materials")):
            raise ValueError("VRM lost material or expression data")
    if "preview" in step:
        for view in step["preview"]["views"]:
            if "expression" in view and view["expression"] not in asset.parts["expressions"]:
                raise ValueError(f"Unknown preview expression {view['expression']}")
        spatial.write_json(dest / "preview.json", dict(step["preview"], seed=step["seed"]))
        spatial.run_blender(dest, "capabilities/charlook/scene.py")
    return path

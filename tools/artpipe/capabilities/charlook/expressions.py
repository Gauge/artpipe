"""Keep independent drawing strips and resolve symbolic bindings after each patch."""
import numpy as np
from PIL import Image

from .geometry import read

PRESET = set("happy angry sad relaxed surprised aa ih ou ee oh blink blinkLeft blinkRight "
             "lookUp lookDown lookLeft lookRight neutral".split())


def pack(asset, name, index, tiles, previous, primitives):
    for prim in primitives:
        if "TEXCOORD_0" not in prim["attributes"]:
            raise ValueError(f"{name} needs UV0")
        uv = read(asset.doc, asset.buf.data, prim["attributes"]["TEXCOORD_0"])
        if uv.min() < -1e-6 or uv.max() > 1.000001:
            raise ValueError(f"{name} needs UV0 inside [0,1]")
        prim["attributes"].pop("COLOR_0", None)
        del uv

    drawings = {}
    if previous:
        sheet = asset.texture(previous["texture"])
        for label, rect in previous["regions"].items():
            drawings[label] = sheet.crop(rect["box"])
    for tile in tiles:
        drawings[tile["name"]] = asset.image(tile["image"])
    w, h = next(iter(drawings.values())).size
    if any(im.size != (w, h) for im in drawings.values()):
        raise ValueError(f"Use equal tile sizes within {name}")
    # Two duplicated texels at each edge and linear sampling without mip bleed.
    stride = w + 4
    sheet = Image.new("RGBA", (len(drawings)*stride, h+4))
    regions = {}
    for i, (label, tile) in enumerate(drawings.items()):
        sheet.paste(Image.fromarray(np.pad(np.asarray(tile), ((2, 2), (2, 2), (0, 0)), "edge")),
                    (i*stride, 0))
        x = i*stride + 2
        regions[label] = dict(box=[x, 2, x+w, h+2], offset=[x/sheet.width, 2/sheet.height],
                              scale=[w/sheet.width, h/sheet.height])
    texture = asset.embed(sheet, name, clamp=True)
    rest = next(iter(regions.values()))
    transform = {k: rest[k] for k in ("offset", "scale")}
    tex = dict(index=texture, extensions={"KHR_texture_transform": transform})
    asset.use("KHR_texture_transform", "KHR_materials_unlit")
    mat = asset.doc["materials"][index]
    mat.update(alphaMode="BLEND", pbrMetallicRoughness=dict(baseColorTexture=tex, metallicFactor=0),
               extensions={"KHR_materials_unlit": {}})
    for k in ("alphaCutoff", "emissiveTexture", "emissiveFactor", "normalTexture", "occlusionTexture"):
        mat.pop(k, None)
    return dict(material=index, texture=texture, regions=regions)


def bindings(doc, atlases, expressions):
    targets = {}
    pending = list(doc["scenes"][doc.get("scene", 0)]["nodes"])
    while pending:
        idx = pending.pop()
        node = doc["nodes"][idx]
        pending.extend(node.get("children", []))
        if "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        names = mesh.get("extras", {}).get("targetNames", [])
        if names and (len(names) != len(set(names)) or any(
                len(p.get("targets", [])) != len(names) for p in mesh["primitives"])):
            raise ValueError("Use one unique name per shape on a mesh")
        for i, name in enumerate(names):
            targets.setdefault(name, []).append(dict(node=idx, index=i))

    result = {}
    for name, expr in expressions.items():
        entry = dict(isBinary=bool(expr.get("tiles")))
        for target, weight in expr.get("morphs", {}).items():
            if target not in targets:
                raise ValueError(f"Unknown active morph {target}")
            for bind in targets[target]:
                entry.setdefault("morphTargetBinds", []).append(dict(bind, weight=weight))
        for material, tile in expr.get("tiles", {}).items():
            try:
                strip = atlases[material]
                uv = strip["regions"][tile]
            except KeyError as exc:
                raise ValueError(f"Unknown tile {material}/{tile}") from exc
            entry.setdefault("textureTransformBinds", []).append(
                dict(material=strip["material"], offset=uv["offset"], scale=uv["scale"]))
        result.setdefault("preset" if name in PRESET else "custom", {})[name] = entry
    return result

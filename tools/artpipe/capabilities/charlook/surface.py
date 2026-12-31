"""Surface maps, MToon 1.0 and the glTF specular fallback."""
import numpy as np
from PIL import Image, ImageStat

from . import depth, hull, palette
from .geometry import read, smooth
from .plan import MASKS, NORMALS, PALETTE

MTOON = "VRMC_materials_mtoon"
SPECULAR = "KHR_materials_specular"


def linear(color):
    return [x/12.92 if x <= .04045 else ((x+.055)/1.055)**2.4
            for x in (c/255 for c in bytes.fromhex(color[1:]))]


def swatch(values):
    rgb = [round(255*(12.92*x if x <= .0031308 else 1.055*x**(1/2.4)-.055)) for x in values]
    return Image.new("RGB", (1, 1), tuple(rgb))


def detail(image, strength):
    if strength == 1:
        return image
    rgb = image.convert("RGB")
    avg = tuple(round(x) for x in ImageStat.Stat(rgb, image.getchannel("A")).mean)
    out = Image.blend(Image.new("RGB", image.size, avg), rgb, strength)
    out.putalpha(image.getchannel("A"))
    return out


def apply(asset, name, index, patch, previous, primitives):
    material = asset.doc["materials"][index]
    controls = dict(previous.get("controls", {}))
    patch = dict(patch)
    if patch.pop("replace", False):
        # Changing the finish keeps the slot and its geometry, including normals.
        material = {k: material[k] for k in ("name", "doubleSided", "extras") if k in material}
        asset.doc["materials"][index] = material
        controls = {k: v for k, v in controls.items() if k in NORMALS or k in ("hull_width", "hull_creases", "proxy_fit")}
        material.get("extras", {}).pop("artpipeDepth", None)
        if material.get("extras") == {}:
            del material["extras"]
    pbr = material.setdefault("pbrMetallicRoughness", {})
    # Within the saved controls, integer map values address embedded textures.
    # A patch always addresses the job's own images list.
    if not previous and "base" not in patch:
        if any("COLOR_0" in p["attributes"] for p in primitives):
            raise ValueError(f"Supply base for {name}. MToon ignores vertex colors")
        if "baseColorTexture" in pbr:
            tex = pbr["baseColorTexture"]
            if tex.get("texCoord", 0) or tex.get("extensions"):
                raise ValueError(f"Supply an untransformed UV0 base for {name}")
            controls["base"] = tex["index"]
    depth_patch = {k: patch.pop(k) for k in ("palette", "palette_box", "threshold_map", "matcap", "ramp",
                                             "hair_shadow", "bake_size", "proxy_mesh") if k in patch}
    # shade and shade_tint are alternatives: setting one clears the other.
    for key, other in (("shade", "shade_tint"), ("shade_tint", "shade")):
        if key in patch:
            controls.pop(other, None)
    for key, value in patch.items():
        if key in MASKS or key == "normal_mask" or key in ("base", "shade") and type(value) is int:
            im = asset.image(value)
            if key in MASKS or key == "normal_mask":
                gray = im.getchannel("R")
                im = gray.convert("RGB")
                if key == "specular_mask":
                    im.putalpha(gray)  # KHR_materials_specular reads the alpha channel.
            value = asset.embed(im, name + "." + key)
        controls[key] = value
    if any(type(controls.get(k)) is int for k in ("base", "shade", *MASKS)):
        if any("TEXCOORD_0" not in p["attributes"] for p in primitives):
            raise ValueError(f"{name} needs UV0 for texture maps")
    if patch.keys() & set(NORMALS) or "proxy_mesh" in depth_patch:
        normals(asset, name, primitives, controls, depth_patch)
    factor = list(pbr.get("baseColorFactor", [1, 1, 1, 1]))
    if "base" in patch:
        for prim in primitives:
            prim["attributes"].pop("COLOR_0", None)
        factor[:3] = [1, 1, 1]
    base = controls.get("base")
    if isinstance(base, str):
        factor[:3] = linear(base)
        pbr.pop("baseColorTexture", None)
    elif base is not None and (not previous or patch.keys() & {"base", "texture_detail"}):
        strength = controls.get("texture_detail", 1)
        if strength != 1:
            image = detail(asset.texture(base), strength)
            sampler = asset.doc["textures"][base].get("sampler")
            base = asset.embed(image, name + ".base", sampler=sampler)
        pbr["baseColorTexture"] = dict(index=base)
    pbr["baseColorFactor"] = factor
    pbr.setdefault("metallicFactor", 0)

    extras = derive(asset, name, primitives, controls, depth_patch, factor, pbr, rebase="base" in patch)
    tones = controls.get("palette_tones", {})

    def color(key, role):
        value = controls.get(key, "#000000")
        if value == PALETTE:
            if not tones:
                raise ValueError(f"{name}.{key} needs a palette image")
            return tones[role]
        return value

    width = controls.get("outline_width", 0)
    toon = dict(specVersion="1.0", shadingToonyFactor=1-controls.get("ramp_softness", 1),
                parametricRimColorFactor=linear(color("rim_color", "rim")),
                parametricRimFresnelPowerFactor=4,
                outlineWidthMode="worldCoordinates" if width else "none", outlineWidthFactor=width,
                outlineColorFactor=linear(color("outline_color", "line")),
                outlineLightingMixFactor=0)
    if "shade_shift" in controls:
        toon["shadingShiftFactor"] = controls["shade_shift"]
    shade = controls.get("shade")
    if shade == PALETTE:
        shade = color("shade", "shade")
    tint = linear(controls["shade_tint"]) if "shade_tint" in controls else None
    if controls.get("shade") == PALETTE:
        tint = tones["shade_ratio"]
    if tint is not None:
        # A tint over the base: MToon multiplies the shade factor by the base texture or colour.
        if "baseColorTexture" in pbr:
            toon.update(shadeColorFactor=list(tint), shadeMultiplyTexture=pbr["baseColorTexture"])
        else:
            toon["shadeColorFactor"] = [b * t for b, t in zip(factor[:3], tint)]
    elif shade is None:
        toon["shadeColorFactor"] = factor[:3]
        if "baseColorTexture" in pbr:
            toon["shadeMultiplyTexture"] = pbr["baseColorTexture"]
    elif isinstance(shade, str):
        toon["shadeColorFactor"] = linear(shade)
    else:
        toon.update(shadeColorFactor=[1, 1, 1], shadeMultiplyTexture=dict(index=shade))
    if "hair_shadow" in controls:
        if "shift" not in controls["hair_shadow"] or patch.keys() & {"face_shadow", "shadow_strength"}:
            controls["hair_shadow"]["shift"] = shift_texture(asset, name, controls)
        toon["shadingShiftTexture"] = dict(index=controls["hair_shadow"]["shift"], scale=-2)
    elif "face_shadow" in controls:
        toon["shadingShiftTexture"] = dict(index=controls["face_shadow"], scale=-controls.get("shadow_strength", 1))
    if "matcap" in controls:
        toon.update(matcapFactor=[1, 1, 1], matcapTexture=dict(index=controls["matcap"]))
    for key, target in (("rim_mask", "rimMultiplyTexture"), ("outline_mask", "outlineWidthMultiplyTexture")):
        if key in controls:
            toon[target] = dict(index=controls[key])
    ext = material.setdefault("extensions", {})
    ext[MTOON] = toon
    if extras:
        material.setdefault("extras", {})["artpipeDepth"] = extras
    elif "artpipeDepth" in material.get("extras", {}):
        del material["extras"]["artpipeDepth"]
        if not material["extras"]:
            del material["extras"]
    old_hull = previous.get("hull")
    recolor = ("outline_color" in patch or "palette" in depth_patch or "base" in patch) and old_hull
    if patch.keys() & {"hull_width", "hull_creases", "outline_mask"} and (controls.get("hull_width") or old_hull):
        mask = asset.texture(controls["outline_mask"]) if "outline_mask" in controls else None

        def width_factor(prim):
            if mask is None or "TEXCOORD_0" not in prim["attributes"]:
                return np.ones(asset.doc["accessors"][prim["attributes"]["POSITION"]]["count"])
            return depth.sample(mask, read(asset.doc, asset.buf.data, prim["attributes"]["TEXCOORD_0"]))
        hull_record = hull.build(asset, name, index, controls.get("hull_width", 0),
                                 toon["outlineColorFactor"], width_factor, old_hull,
                                 creases=controls.get("hull_creases", True))
    else:
        hull_record = old_hull
        if recolor:
            # A colour edit changes only the hull material, never its geometry.
            asset.doc["materials"][old_hull["material"]]["pbrMetallicRoughness"]["baseColorFactor"][:3] = \
                toon["outlineColorFactor"]
    asset.use(MTOON)
    if controls.keys() & {"specular", "specular_mask"}:
        ext.pop("KHR_materials_unlit", None)
        spec = ext.setdefault(SPECULAR, {})
        spec["specularFactor"] = controls.get("specular", 1)
        if "specular_mask" in controls:
            spec["specularTexture"] = dict(index=controls["specular_mask"])
        asset.use(SPECULAR)
    result = dict(material=index, controls=controls)
    if hull_record:
        result["hull"] = hull_record
    return result


def normals(asset, name, primitives, controls, depth_patch):
    """Rebuild stored normals from the author's basis: smoothing, then the proxy transfer."""
    proxy = None
    if controls.get("normal_proxy"):
        points = depth.mesh_points(asset.doc, asset.buf.data, primitives)
        mesh = None
        if "proxy_mesh" in depth_patch:
            mesh = asset.proxy(depth_patch["proxy_mesh"])
            controls["proxy_mesh"] = True
        elif controls.get("proxy_mesh"):
            raise ValueError(f"Supply proxies and proxy_mesh again to edit the normals of {name}")
        proxy = depth.Proxy(points, mesh)
        controls["proxy_fit"] = dict(center=[round(float(x), 5) for x in proxy.center],
                                     radii=[round(float(x), 5) for x in proxy.radii])
    else:
        controls.pop("proxy_fit", None)
    mask = asset.texture(controls["normal_mask"]) if "normal_mask" in controls else None
    for prim in primitives:
        adjust = None
        if proxy is not None:
            attrs = prim["attributes"]
            pts = read(asset.doc, asset.buf.data, attrs["POSITION"]).astype(float)
            keep = None
            if mask is not None and "TEXCOORD_0" in attrs:
                keep = depth.sample(mask, read(asset.doc, asset.buf.data, attrs["TEXCOORD_0"]))
            adjust = depth.proxy_adjust(proxy, pts, controls, keep)
        smooth(asset.doc, asset.buf, prim, controls.get("normal_smoothing", 0), adjust)


def base_color(asset, factor, pbr):
    if "baseColorTexture" not in pbr:
        return "#" + "".join(f"{round(255*float(x)):02x}" for x in palette.to_srgb(np.array(factor[:3])))
    im = asset.texture(pbr["baseColorTexture"]["index"])
    rgb = np.asarray(im.convert("RGB"), dtype=float).reshape(-1, 3)
    alpha = np.asarray(im.getchannel("A")).ravel() > 127
    return palette.hexcolor(np.median(rgb[alpha] if alpha.any() else rgb, 0) / 255)


def derive(asset, name, primitives, controls, patch, factor, pbr, rebase=False):
    """Palette tones, matcap, ramp and threshold parts. Returns the material extras record."""
    size = patch.get("bake_size", controls.get("bake_size", 1024))
    if "bake_size" in patch:
        controls["bake_size"] = patch["bake_size"]
    if "palette" in patch:
        controls["palette_colors"] = palette.extract(asset.images[patch["palette"]],
                                                     patch.get("palette_box", (0, 0, 1, 1)))
    # Derived tones follow both the palette and the material's own base colour.
    rebase = rebase and "palette_colors" in controls
    if "palette" in patch or rebase:
        controls["palette_tones"] = palette.roles(controls["palette_colors"], base_color(asset, factor, pbr))
    tones = controls.get("palette_tones")
    for key, make in (("matcap", palette.matcap), ("ramp", None)):
        value = patch.get(key)
        refresh = ("palette" in patch or rebase) and controls.get(key + "_from") == PALETTE
        if value == "none":
            controls.pop(key, None)
            controls.pop(key + "_from", None)
        elif type(value) is int:
            controls[key] = asset.embed(asset.image(value).convert("RGB"), f"{name}.{key}")
            controls.pop(key + "_from", None)
        elif value == PALETTE or refresh:
            if not tones:
                raise ValueError(f"{name}.{key} needs a palette image")
            im = make(tones) if make else palette.ramp(controls["palette_colors"], tones)
            controls[key] = asset.embed(im, f"{name}.{key}")
            controls[key + "_from"] = PALETTE
    value = patch.get("threshold_map")
    if value == "none":
        controls.pop("threshold_map", None)
    elif value == "bake":
        if any("TEXCOORD_0" not in p["attributes"] for p in primitives):
            raise ValueError(f"{name} needs UV0 to bake a threshold map")
        im = depth.threshold(asset.doc, asset.buf.data, primitives, size)
        controls["threshold_map"] = asset.embed(im, f"{name}.threshold_map")
    elif type(value) is int:
        controls["threshold_map"] = asset.embed(asset.image(value).convert("RGB"), f"{name}.threshold_map")
    if "hair_shadow" in patch:
        hair = patch["hair_shadow"]
        if not hair["casters"]:
            controls.pop("hair_shadow", None)
        else:
            if any("TEXCOORD_0" not in p["attributes"] for p in primitives):
                raise ValueError(f"{name} needs UV0 for a hair shadow mask")
            casters = []
            for caster in hair["casters"]:
                ids = [i for i, m in enumerate(asset.doc["materials"]) if m.get("name") == caster]
                if len(ids) != 1 or ids[0] not in asset.primitives:
                    raise ValueError(f"Expected one assigned caster material named {caster}")
                casters.extend(asset.primitives[ids[0]])
            im = depth.hair_shadow(asset.doc, asset.buf.data, primitives, casters, size,
                                   hair.get("elevation", 60), hair.get("softness", .004), hair.get("drop", 0))
            controls["hair_shadow"] = dict(hair, texture=asset.embed(im, f"{name}.hair_shadow"))
    extras = {}
    for key, field in (("threshold_map", "thresholdTexture"), ("ramp", "shadeRampTexture")):
        if key in controls:
            extras[field] = dict(index=controls[key])
    if "hair_shadow" in controls:
        extras["hairShadowTexture"] = dict(index=controls["hair_shadow"]["texture"],
                                           strength=controls["hair_shadow"].get("strength", 1))
    return extras


def shift_texture(asset, name, controls):
    """Combine the face shadow and hair shadow into one MToon shading shift with scale -2."""
    hair = controls["hair_shadow"]
    mask = asset.texture(hair["texture"]).getchannel("R")
    total = np.asarray(mask, dtype=float) / 255 * hair.get("strength", 1) * 2
    if "face_shadow" in controls:
        face = asset.texture(controls["face_shadow"]).getchannel("R").resize(mask.size, Image.Resampling.BILINEAR)
        total += np.asarray(face, dtype=float) / 255 * controls.get("shadow_strength", 1)
    im = Image.fromarray(np.round(np.clip(total / 2, 0, 1) * 255).astype("uint8")).convert("RGB")
    return asset.embed(im, f"{name}.shading_shift")


def maps(asset, record):
    mat = asset.doc["materials"][record["material"]]
    pbr = mat["pbrMetallicRoughness"]
    toon = mat["extensions"][MTOON]
    controls = record["controls"]
    for key, tex, factor in (("base", pbr.get("baseColorTexture"), pbr["baseColorFactor"][:3]),
                             ("shade", toon.get("shadeMultiplyTexture"), toon["shadeColorFactor"])):
        if tex:
            image = asset.texture(tex["index"])
            if factor != [1, 1, 1]:
                # Base texture and factor multiply in linear light.
                import numpy as np
                rgb = np.asarray(image.convert("RGB"), dtype=np.float32)/255
                rgb = np.where(rgb < .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)*factor
                rgb = np.where(rgb < .0031308, rgb*12.92, 1.055*rgb**(1/2.4)-.055)
                alpha = image.getchannel("A")
                image = Image.fromarray(np.round(255*rgb).astype("uint8"))
                image.putalpha(alpha)
        else:
            image = swatch(factor)
        yield key, image
    for key in MASKS:
        if key in controls:
            yield key, asset.texture(controls[key]).getchannel("R")
        else:
            yield key, Image.new("L", (1, 1), 0 if key == "face_shadow" else 255)
    tones = controls.get("palette_tones", {})
    for key, role in (("outline_color", "line"), ("rim_color", "rim")):
        value = controls.get(key, "#000000")
        yield key, Image.new("RGB", (1, 1), tones[role] if value == PALETTE else value)
    for key in ("threshold_map", "matcap", "ramp"):
        if key in controls:
            yield key, asset.texture(controls[key]).convert("RGB")
    if "hair_shadow" in controls:
        yield "hair_shadow", asset.texture(controls["hair_shadow"]["texture"]).getchannel("R")
    if "shadingShiftTexture" in toon:
        yield "shading_shift", asset.texture(toon["shadingShiftTexture"]["index"]).getchannel("R")

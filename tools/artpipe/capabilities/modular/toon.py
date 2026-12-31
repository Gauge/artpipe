"""Write VRMC_materials_mtoon 1.0 on a plain glTF material. The PBR fields stay the fallback."""
import math
import re

MTOON = "VRMC_materials_mtoon"
KEYS = {"shade", "toony", "shift", "rim", "outline", "outline_color"}


def linear(rgb):
    return [x/12.92 if x <= .04045 else ((x+.055)/1.055)**2.4
            for x in (c/255 for c in bytes.fromhex(rgb[1:]))]


def check(mat, where):
    """Validate the toon keys of one material or option object."""
    for key in ("shade", "rim", "outline_color"):
        if key in mat and (not isinstance(mat[key], str) or not re.fullmatch("#[a-fA-F0-9]{6}", mat[key])):
            raise ValueError(f"{where}: {key} must be #rrggbb")
    limits = {"toony": (0, 1), "shift": (-1, 1), "outline": (0, math.inf)}
    for key, (low, high) in limits.items():
        if key in mat and (type(mat[key]) not in (int, float) or not math.isfinite(mat[key])
                           or not low <= mat[key] <= high):
            raise ValueError(f"{where}: {key} must be in [{low},{high}]")


def apply(material, mat, doc):
    """Add MToon when any toon key is present. Shade multiplies the base texture."""
    if not KEYS & mat.keys():
        return
    pbr = material["pbrMetallicRoughness"]
    width = mat.get("outline", 0)
    toon = dict(specVersion="1.0",
                shadeColorFactor=linear(mat["shade"]) if "shade" in mat else pbr["baseColorFactor"][:3],
                shadingToonyFactor=mat.get("toony", .9), shadingShiftFactor=mat.get("shift", 0),
                parametricRimColorFactor=linear(mat.get("rim", "#000000")),
                outlineWidthMode="worldCoordinates" if width else "none", outlineWidthFactor=width,
                outlineColorFactor=linear(mat.get("outline_color", "#000000")))
    if "baseColorTexture" in pbr:
        toon["shadeMultiplyTexture"] = dict(pbr["baseColorTexture"])
    material.setdefault("extensions", {})[MTOON] = toon
    used = doc.setdefault("extensionsUsed", [])
    if MTOON not in used:
        used.append(MTOON)

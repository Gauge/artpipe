"""Validate a part patch before loading the rig or opening any images."""
import re
from urllib.parse import quote

import vrm

MASKS = ("specular_mask", "rim_mask", "outline_mask", "face_shadow")
MAPS = ("base", "shade", *MASKS, "outline_color", "rim_color")
UNITS = ("ramp_softness", "texture_detail", "normal_smoothing", "specular", "shadow_strength",
         "normal_proxy", "nose_shadow", "cheek_shadow")
# Depth parts. Each key is optional and independent of the others.
DEPTH = ("normal_proxy", "proxy_mesh", "nose_shadow", "cheek_shadow", "normal_mask", "threshold_map",
         "bake_size", "shade_shift", "hull_width", "hull_creases", "palette", "palette_box", "matcap", "ramp", "hair_shadow")
NORMALS = ("normal_smoothing", "normal_proxy", "proxy_mesh", "nose_shadow", "cheek_shadow", "normal_mask")
PALETTE = "palette"  # Keyword for colours and maps derived from the palette image.
HAIR = {"casters": ["str"], "elevation?": "num", "softness?": "num", "drop?": "num", "strength?": "num"}
NESTED = {
    "materials": {"*": {"replace?": "bool", "base?": ("str", "int"), "shade?": ("str", "int"),
                        "outline_color?": "str", "rim_color?": "str", "outline_width?": "num", "shade_tint?": "str",
                        "proxy_mesh?": "int", "normal_mask?": "int", "threshold_map?": ("str", "int"),
                        "bake_size?": "int", "shade_shift?": "num", "hull_width?": "num", "hull_creases?": "bool",
                        "palette?": "int", "palette_box?": "num[4]", "matcap?": ("str", "int"),
                        "ramp?": "str", "hair_shadow?": HAIR,
                        **{k+"?": "int" for k in MASKS}, **{k+"?": "num" for k in UNITS}}},
    "atlases": {"*": [{"name": "str", "image": "int"}]},
    "expressions": {"*": {"morphs?": {"*": "num"}, "tiles?": {"*": "str"}}},
    "vrm": {**vrm.META, "bones?": {"*": "str"}},
    "preview": {"target?": "str", "size?": "int", "threshold?": "bool",
                "views": [{"yaw": "num", "expression?": "str", "light?": "num[2]"}]},
}


def validate(step):
    def image(i):
        if not 0 <= i < len(step.get("images", [])):
            raise ValueError(f"Invalid images index {i}")

    if not any(step.get(k) for k in ("materials", "atlases", "expressions", "vrm", "preview")):
        raise ValueError("Choose materials, atlases, expressions, vrm or preview")
    if step["materials"].keys() & step["atlases"].keys():
        raise ValueError("Reserve a separate material for each atlas")
    for part in ("materials", "atlases", "expressions"):
        if any(not name.strip() for name in step[part]):
            raise ValueError(f"Expected nonempty names in {part}")
    for name, row in step["materials"].items():
        if "shade" in row and "shade_tint" in row:
            raise ValueError(f"{name} takes shade or shade_tint, not both")
        if row.get("replace") and "base" not in row:
            raise ValueError(f"{name} needs base when replacing a material")
        for k, v in row.items():
            if k in ("replace", "hair_shadow", "bake_size", "palette_box", "hull_creases"):
                continue
            if k in MASKS or k in ("base", "shade", "normal_mask", "palette", "threshold_map", "matcap") and type(v) is int:
                image(v)
            elif k == "proxy_mesh":
                if not 0 <= v < len(step.get("proxies", [])):
                    raise ValueError(f"Invalid proxies index {v}")
            elif k == "shade_shift":
                if not -1 <= v <= 1:
                    raise ValueError(f"{name}.shade_shift must be in [-1,1]")
            elif k in ("threshold_map", "matcap", "ramp"):
                word = "bake" if k == "threshold_map" else PALETTE
                if v not in (word, "none"):
                    raise ValueError(f"{name}.{k} needs an images index, {word} or none")
            elif k in ("shade", "rim_color", "outline_color") and v == PALETTE:
                pass
            elif k in UNITS:
                if not 0 <= v <= 1:
                    raise ValueError(f"{name}.{k} must be in [0,1]")
            elif k in ("outline_width", "hull_width"):
                if v < 0:
                    raise ValueError(f"{k} must be nonnegative in metres")
            elif not re.fullmatch("#[0-9a-fA-F]{6}", v):
                raise ValueError(f"{name}.{k} needs #RRGGBB")
        if not 64 <= row.get("bake_size", 1024) <= 4096:
            raise ValueError(f"{name}.bake_size must be in 64..4096")
        box = row.get("palette_box", [0, 0, 1, 1])
        if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise ValueError(f"{name}.palette_box needs fractions x0 < x1 and y0 < y1")
        hair = row.get("hair_shadow", {})
        if not 0 <= hair.get("elevation", 60) <= 90 or min(hair.get("softness", .004), hair.get("drop", 0)) < 0 \
                or not 0 <= hair.get("strength", 1) <= 1 or name in hair.get("casters", []):
            raise ValueError(f"{name}.hair_shadow needs other casters, elevation 0..90, "
                             "softness and drop >= 0 m and strength 0..1")
    for name, tiles in step["atlases"].items():
        if not tiles or len({t["name"] for t in tiles}) != len(tiles):
            raise ValueError(f"Expected unique tiles for {name}")
        for tile in tiles:
            image(tile["image"])
    for name, row in step["expressions"].items():
        if not row.get("tiles") and not row.get("morphs"):
            raise ValueError(f"Expected tiles or morphs for {name}")
        if any(not k.strip() or not 0 <= v <= 1 for k, v in row.get("morphs", {}).items()):
            raise ValueError(f"{name} needs named morph weights in [0,1]")
    if "preview" in step:
        p = step["preview"]
        if not 64 <= p.get("size", 512) <= 2048 or not 1 <= len(p["views"]) <= 32:
            raise ValueError("Use 1..32 preview views and size 64..2048")
        if any(not -90 <= v.get("light", [0, 0])[1] <= 90 for v in p["views"]):
            raise ValueError("Preview light elevation must be in [-90,90] degrees")
    if "vrm" in step:
        vrm.validate(step["vrm"])


def folder(name):
    return "parts/material-" + quote(name, safe="")


def tile_file(name):
    return "tile-" + quote(name, safe="") + ".png"


def outputs(step):
    files = {"parts/expressions.json": dict(type="json", deliver=False)}
    for name in step["materials"]:
        for key in MAPS:
            files[f"{folder(name)}/{key}.png"] = dict(type="image", deliver=False)
    for name, tiles in step["atlases"].items():
        files[f"{folder(name)}/atlas.png"] = dict(type="image", deliver=False)
        for tile in tiles:
            files[f"{folder(name)}/{tile_file(tile['name'])}"] = dict(type="image", deliver=False)
    if "vrm" in step:
        files["look.vrm"] = dict(type="vrm", deliver=True)
    for name, row in step["materials"].items():
        for key in ("threshold_map", "matcap", "ramp", "hair_shadow"):
            if row.get(key, "none") != "none" and (key != "hair_shadow" or row[key]["casters"]):
                files[f"{folder(name)}/{key}.png"] = dict(type="image", deliver=False)
    for i, _ in enumerate(step.get("preview", {}).get("views", [])):
        files[f"view{i}.png"] = dict(type="image", deliver=False)
    return files


def needs(step):
    return {"group": "blender"} if "preview" in step else {}


def check_inputs(step, inputs):
    for name, tiles in step.get("atlases", {}).items():
        sizes = {inputs.image(step["images"][tile["image"]])[0] for tile in tiles}
        if len(sizes - {None}) > 1:
            raise ValueError(f"Use equal tile sizes within {name}")

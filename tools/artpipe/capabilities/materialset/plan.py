"""Stdlib-only planning validation for the materialset capability."""

import json
import math
import re

import surface_fields


CHANNELS = ("albedo", "normal", "height", "orm")
NESTED = {
    "palette": ["str"],
    "layers": [{"id": "str", "albedo": "int", "mask": "int", "normal?": "int", "height?": "int", "orm?": "int"}],
    "parts": [{"id": "str", "rect": "int[4]", "albedo?": ("str", "int"), "reuse?": "int",
               "height?": ("int", {"layers": ["any"]}), "normal?": "int", "orm?": "int", "roughness?": "num",
               "mask?": ("int", {"layers": ["any"]}), "levels?": "num[2]", "bounds?": "num[4]",
               "feather?": "num[2]", "relief?": "num"}],
}
CONDITIONS = {
    "kit": "Read texels_per_meter and any palette from @materialset. Omit both options when matching a kit.",
    "sources": "Zero-based image indices in parts or layers. reuse indexes a previous parts/ID directory.",
    "parts": "trim or decal. Top-left pixel rect [x,y,w,h] excludes padding. Supply U-periodic full-width trim.",
    "layers": "pbr. Each mask covers the output. Registered layer maps repeat at one source pixel per texel.",
}


def _palette(colors):
    if not isinstance(colors, list) or not 1 <= len(colors) <= 256 or not all(
            isinstance(c, str) and re.fullmatch("#[0-9a-fA-F]{6}", c) for c in colors):
        raise ValueError("Use 1..256 #rrggbb palette colors")


def kit_options(path):
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(doc, dict) or doc.get("schema") != "artpipe.materialset.v1"
            or not isinstance(doc.get("conventions"), dict)):
        raise ValueError("kit requires a materialset.json")
    density = doc["conventions"].get("texels_per_meter")
    if type(density) not in (float, int) or not 16 <= density <= 8192:
        raise ValueError("Invalid kit texels_per_meter")
    result = {"texels_per_meter": density}
    if "palette" in doc:
        _palette(doc["palette"])
        result["palette"] = doc["palette"]
    return result


def check_inputs(step, inputs):
    if "kit" in step:
        if {"palette", "texels_per_meter", "lights"} & step.keys():
            raise ValueError("Use kit without palette, texels_per_meter or measured lights")
        if path := inputs.path(step["kit"]):
            kit_options(path)
    if "parts" in step and {"decal_count", "strip_count"} & step.keys():
        raise ValueError("parts replaces strip_count and decal_count")
    for row in step.get("parts", step.get("layers", [])):
        for role in ("reuse", *CHANNELS, "mask"):
            if isinstance(row.get(role), int):
                source = step["sources"][row[role]]
                path = inputs.path(source)
                if path and path.is_dir() != (role == "reuse"):
                    raise ValueError("Use a part directory for reuse and images for maps")


def _validate_sources(step):
    if "palette" in step:
        _palette(step["palette"])
        if "lights" in step:
            raise ValueError("Keep measured albedo separate from palette mapping")
    if not {"parts", "layers"} & step.keys():
        if "sources" in step:
            raise ValueError("sources require parts or layers")
        return
    if len(step.keys() & {"parts", "layers", "field", "input"}) != 1:
        raise ValueError("Use parts or layers without input or field")
    if ("layers" in step) != (step["mode"] == "pbr"):
        raise ValueError("layers require pbr, parts require trim or decal")
    rows = step["parts"] if "parts" in step else step["layers"]
    names = set()
    used = set()
    rects = []
    for row in rows:
        name = row["id"]
        if not re.fullmatch("[a-z][a-z0-9_-]{0,62}", name) or name in names:
            raise ValueError("Use distinct lowercase ids starting with a letter")
        names.add(name)
        for key in (*CHANNELS, "mask", "reuse"):
            value = row.get(key)
            if isinstance(value, int):
                if not 0 <= value < len(step.get("sources", [])):
                    raise ValueError(f"Invalid sources index for {name}.{key}")
                used.add(value)
            elif isinstance(value, dict):
                surface_fields.validate_field(value, False)
            elif isinstance(value, str) and not re.fullmatch("#[0-9a-fA-F]{6}", value):
                raise ValueError("Expected #rrggbb albedo")
        if "parts" in step:
            rects.append(_validate_part(step, row, rects))
    if not rows or len(used) != len(step.get("sources", [])):
        raise ValueError("Supply a nonempty list and reference every entry in sources")


def _validate_part(step, row, rects):
    x, y, w, h = row["rect"]
    trim = step["mode"] == "trim"
    size, pad = step["size"], step["padding"]
    if trim and (x or w != size or row.keys() & {"mask", "levels", "bounds", "feather", "relief"}):
        raise ValueError("Use full-width trim without decal opacity controls")
    dx = 0 if trim else pad
    left, top, right, bottom = x - dx, y - pad, x + w + dx, y + h + pad
    if min(w, h) < 3 or min(left, top) < 0 or max(right, bottom) > size:
        raise ValueError("rect must be at least 3x3 and fit with padding")
    if any(left < r and right > l and top < b and bottom > t for l, t, r, b in rects):
        raise ValueError("Part rectangles overlap including padding")
    if "reuse" in row and row.keys() - {"id", "rect", "reuse", "albedo"}:
        raise ValueError("reuse keeps the data maps and accepts only replacement albedo")
    if "roughness" in row and ("orm" in row or not surface_fields.unit(row["roughness"])):
        raise ValueError("Use roughness 0..1 or orm")
    if "relief" in row and ("height" in row or not -1 <= row["relief"] <= 1):
        raise ValueError("Use relief -1..1 or height")
    a, b, c, d = row.get("bounds", [0, 1, 0, 1])
    if not (0 <= a < b <= 1 and 0 <= c < d <= 1):
        raise ValueError("Use normalized bounds [top left, top right, bottom left, bottom right]")
    if not all(surface_fields.unit(v) for v in row.get("feather", [])):
        raise ValueError("Use feather [horizontal, vertical] in 0..1")
    lo, hi = row.get("levels", [0, 1])
    if not (surface_fields.unit(lo) and surface_fields.unit(hi) and lo != hi):
        raise ValueError("levels requires distinct black and white values in 0..1")
    return left, top, right, bottom


def outputs(step):
    import surface_capture
    result = surface_capture.outputs(step)
    if "pack" in step:
        result["packed.png"] = {"type": "image", "deliver": True}
    for group in ("parts", "layers"):
        for row in step.get(group, []):
            folder = f"{group}/{row['id']}"
            result[folder] = {"type": "directory", "deliver": True}
            roles = [*CHANNELS, "roughness"] if group == "parts" else [k for k in (*CHANNELS, "mask") if k in row]
            if group == "parts" and step["mode"] == "decal":
                roles.append("alpha")
            for role in roles:
                result[f"{folder}/{role}.png"] = {"type": "image", "deliver": False}
    return result


def validate(step):
    import surface_capture
    surface_capture.validate(step)
    _validate_sources(step)
    if "field" in step:
        if step["mode"] != "pbr":
            raise ValueError("field requires pbr mode")
        surface_fields.validate_field(step["field"], "input" in step)
    surface_fields.check_pack(step, {"albedo", "normal", "ao", "roughness", "metallic", "height", "orm"}
                              | {name[:-4] for name in surface_capture.outputs(step)})
    for key in ("base_color", "accent_color"):
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", step[key]):
            raise ValueError(f"{key} must be an sRGB #rrggbb hex string")
    rr = step["roughness_range"]
    if (
        not isinstance(rr, list)
        or len(rr) != 2
        or any(type(v) not in (int, float) or not math.isfinite(v) or not 0.0 <= v <= 1.0 for v in rr)
        or rr[0] > rr[1]
    ):
        raise ValueError("roughness_range must be [min, max] in [0, 1] with min <= max")

    if "parts" in step:
        return
    size = step["size"]
    pad = step["padding"]
    if step["mode"] == "trim":
        if step["strip_count"] * (2 * pad + 8) > size:
            raise ValueError("strip_count and padding leave insufficient vertical height per trim strip")
    elif step["mode"] == "decal":
        cols = math.ceil(math.sqrt(step["decal_count"]))
        rows = math.ceil(step["decal_count"] / cols)
        if min(size // cols, size // rows) - 2 * pad < 8:
            raise ValueError("decal_count and padding leave insufficient cell size in decal atlas")


def plan_notes(step):
    """A pattern that nothing will draw."""
    if step.get("pattern", "bricks") == "bricks":
        return []
    mode = step.get("mode", "pbr")
    if mode != "pbr":
        return [f"{step.get('id', 'materialset')}: pattern {step['pattern']} draws nothing in {mode} mode, which has its own "
                f"{'strips' if mode == 'trim' else 'shapes'}. For your own pictures name `parts`, for the pattern use mode pbr."]
    if other := next((key for key in ("input", "field", "layers") if key in step), None):
        return [f"{step.get('id', 'materialset')}: pattern {step['pattern']} draws nothing beside {other}, which sets the surface."]
    return []


def cache_bypass(step):
    if step.get("mode") == "pbr" and step.get("input") and step.get("tileable") and not (
            step.get("lights") or step.get("field")):
        return "Photo tiling can use a SciPy backend outside the cache key."

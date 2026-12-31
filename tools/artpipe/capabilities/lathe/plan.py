import math
import re

HEX_COLOR = re.compile(r"#?[0-9a-fA-F]{6}")
DEFAULT_ROLES = ("body", "metal", "glow")
DEPRECATED_SHAPES = ("vase", "flask", "lantern")
DEPRECATED = {
    "shape": "Deprecated; supply profile or parts directly (see workflows/artpipe/lathe-vase.json, lathe-flask.json, lathe-lantern.json).",
}
CONDITIONS = {
    "profile": "exclusive with parts and deprecated shape (except shape='custom')",
    "parts": "exclusive with profile and deprecated shape (except shape='custom')",
    "shape": "deprecated for one release; supply profile or parts instead",
}
NESTED = {
    "profile": ["num[2]"],
    "parts": [(
        {"type": "str", "at?": "num[3]", "axis?": "num[3]", "profile": ["num[2]"], "name?": "str", "material?": "str", "sides?": "int", "smooth?": "bool"},
        {"type": "str", "at?": "num[3]", "axis?": "num[3]", "z": "num", "r": "num", "h": "num", "name?": "str", "material?": "str", "sides?": "int", "smooth?": "bool"},
        {"type": "str", "at?": "num[3]", "axis?": "num[3]", "z": "num", "r": "num", "count": "int", "size": "num", "name?": "str", "material?": "str"},
        {"type": "str", "at?": "num[3]", "axis?": "num[3]", "points": ["num[3]"], "radius": "num", "name?": "str", "material?": "str", "loop?": "bool", "sides?": "int"},
    )],
    "materials": {
        "*": {"color?": "str", "name?": "str", "metallic?": "num", "roughness?": "num", "emission?": "num"},
    },
}


def _num(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_profile(profile, *, normalized):
    if (not isinstance(profile, list) or len(profile) < 2
            or any(not isinstance(p, list) or len(p) != 2 or not _num(p[0]) or not _num(p[1]) or p[1] <= 0 for p in profile)):
        raise ValueError("profile needs at least two [height,radius] pairs with positive radii")
    if any(a == b for a, b in zip(profile, profile[1:])):
        raise ValueError("profile cannot repeat consecutive identical [height,radius] points")
    if normalized:
        zs = [p[0] for p in profile]
        if min(zs) != 0 or max(zs) != 1:
            raise ValueError("profile heights must span 0 to 1 with positive radii")


def _check_materials(materials):
    if not isinstance(materials, dict):
        raise ValueError("materials must be an object")
    for role, spec in materials.items():
        if not isinstance(role, str) or not role.strip() or not isinstance(spec, dict):
            raise ValueError("each material needs a nonempty name and object definition")
        extras = set(spec) - {"color", "name", "metallic", "roughness", "emission"}
        if extras:
            raise ValueError(f"materials.{role}: unsupported keys {sorted(extras)}")
        if "color" in spec:
            if not isinstance(spec["color"], str) or not HEX_COLOR.fullmatch(spec["color"]):
                raise ValueError(f"materials.{role}.color needs an RGB hex color")
        elif role not in DEFAULT_ROLES:
            raise ValueError(f"materials.{role} needs color as an RGB hex string")
        if "name" in spec and (not isinstance(spec["name"], str) or not spec["name"].strip()):
            raise ValueError(f"materials.{role}.name must be nonempty text")
        for key in ("metallic", "roughness"):
            if key in spec and (not _num(spec[key]) or not 0 <= spec[key] <= 1):
                raise ValueError(f"materials.{role}.{key} must be in 0..1")
        if "emission" in spec and (not _num(spec["emission"]) or spec["emission"] < 0):
            raise ValueError(f"materials.{role}.emission must be >= 0")


def _check_parts(parts, known_materials):
    if not isinstance(parts, list) or not parts:
        raise ValueError("parts must be a nonempty list of geometry objects")
    for idx, part in enumerate(parts):
        if not isinstance(part, dict):
            raise ValueError(f"parts[{idx}] must be an object")
        ptype = part.get("type")
        if ptype not in ("lathe", "band", "bosses", "tube"):
            raise ValueError(f"parts[{idx}].type must be lathe, band, bosses, or tube")
        if "name" in part and (not isinstance(part["name"], str) or not part["name"].strip()):
            raise ValueError(f"parts[{idx}].name must be nonempty text")
        if "material" in part:
            mat = part["material"]
            if not isinstance(mat, str) or (mat not in known_materials and not HEX_COLOR.fullmatch(mat)):
                raise ValueError(f"parts[{idx}].material must name a material or RGB hex color")
        for key in ("at", "axis"):
            if key in part:
                vector = part[key]
                if not isinstance(vector, list) or len(vector) != 3 or not all(_num(c) for c in vector):
                    raise ValueError(f"parts[{idx}].{key} needs three finite numbers [x,y,z]")
                if key == "axis" and not any(vector):
                    raise ValueError(f"parts[{idx}].axis cannot be zero. Give a direction or omit it for local Z.")
        if ptype == "lathe":
            extras = set(part) - {"at", "axis", "type", "profile", "name", "material", "sides", "smooth"}
            if extras or "profile" not in part:
                raise ValueError(f"parts[{idx}] (lathe) needs profile and only optional name, material, sides, smooth, at, axis")
            _check_profile(part["profile"], normalized=False)
            if "sides" in part and (type(part["sides"]) is not int or not 8 <= part["sides"] <= 96):
                raise ValueError(f"parts[{idx}].sides must be an integer in 8..96")
            if "smooth" in part and type(part["smooth"]) is not bool:
                raise ValueError(f"parts[{idx}].smooth must be boolean")
        elif ptype == "band":
            extras = set(part) - {"at", "axis", "type", "z", "r", "h", "name", "material", "sides", "smooth"}
            if extras or not {"z", "r", "h"} <= part.keys():
                raise ValueError(f"parts[{idx}] (band) needs z, r, and h")
            if not (_num(part["z"]) and _num(part["r"]) and _num(part["h"]) and part["r"] > 0 and part["h"] > 0 and part["h"] < part["r"]):
                raise ValueError(f"parts[{idx}] (band) needs finite z and 0 < h < r")
            if "sides" in part and (type(part["sides"]) is not int or not 8 <= part["sides"] <= 96):
                raise ValueError(f"parts[{idx}].sides must be an integer in 8..96")
            if "smooth" in part and type(part["smooth"]) is not bool:
                raise ValueError(f"parts[{idx}].smooth must be boolean")
        elif ptype == "bosses":
            extras = set(part) - {"at", "axis", "type", "z", "r", "count", "size", "name", "material"}
            if extras or not {"z", "r", "count", "size"} <= part.keys():
                raise ValueError(f"parts[{idx}] (bosses) needs z, r, count, and size")
            if not (_num(part["z"]) and _num(part["r"]) and part["r"] > 0 and type(part["count"]) is int and part["count"] >= 1 and _num(part["size"]) and part["size"] > 0):
                raise ValueError(f"parts[{idx}] (bosses) needs positive r, size, and integer count >= 1")
        elif ptype == "tube":
            extras = set(part) - {"at", "axis", "type", "points", "radius", "name", "material", "loop", "sides"}
            if extras or not {"points", "radius"} <= part.keys():
                raise ValueError(f"parts[{idx}] (tube) needs points and radius")
            loop = part.get("loop", False)
            if type(loop) is not bool:
                raise ValueError(f"parts[{idx}].loop must be boolean")
            pts = part["points"]
            min_pts = 3 if loop else 2
            if (not isinstance(pts, list) or len(pts) < min_pts
                    or any(not isinstance(p, list) or len(p) != 3 or not all(_num(v) for v in p) for p in pts)):
                raise ValueError(f"parts[{idx}].points needs at least {min_pts} [x,y,z] triples")
            if any(a == b for a, b in zip(pts, pts[1:])) or (loop and pts[0] == pts[-1]):
                raise ValueError(f"parts[{idx}].points cannot repeat consecutive identical points")
            if not _num(part["radius"]) or part["radius"] <= 0:
                raise ValueError(f"parts[{idx}].radius must be positive")
            if "sides" in part and (type(part["sides"]) is not int or part["sides"] < 12):
                raise ValueError(f"parts[{idx}].sides needs an integer of at least 12 for a tube. Omit sides to fit the radius.")


def validate(step):
    height = step.get("height", 0.5)
    if not _num(height) or height <= 0:
        raise ValueError("height must be positive")
    sides = step.get("sides", 40)
    if type(sides) is not int or not 8 <= sides <= 96:
        raise ValueError("sides must be an integer in 8..96")
    for key in DEFAULT_ROLES:
        if key in step and (not isinstance(step[key], str) or not HEX_COLOR.fullmatch(step[key])):
            raise ValueError(f"{key} needs an RGB hex color")
    if "materials" in step:
        _check_materials(step["materials"])

    has_profile = "profile" in step
    has_parts = "parts" in step
    shape = step.get("shape")
    if has_profile and has_parts:
        raise ValueError("Use profile or parts exclusively")
    if shape is not None:
        if shape not in (*DEPRECATED_SHAPES, "custom"):
            raise ValueError("Choose shape from ['vase', 'flask', 'lantern', 'custom']")
        if shape == "custom":
            if not (has_profile or has_parts):
                raise ValueError("Supply profile ([[height,radius], ...]) or parts; shape='custom' is deprecated")
        elif has_profile or has_parts:
            raise ValueError("Use profile/parts or deprecated shape exclusively")
    elif not (has_profile or has_parts):
        raise ValueError("Supply profile ([[height,radius], ...]) or parts; lathe has no built-in default shape")

    if has_profile:
        _check_profile(step["profile"], normalized=True)
    if has_parts:
        known = set(DEFAULT_ROLES) | set((step.get("materials") or {}).keys())
        _check_parts(step["parts"], known)

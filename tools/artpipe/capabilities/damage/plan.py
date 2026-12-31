import math


STATES = ("intact", "worn", "broken")
ROLES = {"albedo", "normal", "height", "ao", "roughness", "orm", "emissive", "rim"}


def _unit(value):
    return type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1


def validate(step):
    roles = step["roles"]
    if (not roles or roles[0] != "albedo" or any(type(k) is not str or k not in ROLES for k in roles)
            or len(set(roles)) != len(roles) or len(step["images"]) % len(roles)):
        raise ValueError("Supply distinct roles starting with albedo and complete sets of images")
    if ("normal" in roles) != ("normal_y" in step):
        raise ValueError("Supply normal_y exactly when normal is present")
    n = len(step["images"]) // len(roles)
    for name, size in (("parts", 4), ("pivots", 2)):
        if name in step:
            rows = step[name]
            if len(rows) != n or any(type(row) is not list or len(row) != size for row in rows):
                raise ValueError(f"Expected {n} {name} with {size} entries each")
    for x, y, w, h in step.get("parts", []):
        if any(type(k) is not int for k in (x, y, w, h)) or min(x, y) < 0 or min(w, h) < 1:
            raise ValueError("Invalid part rectangle")
    if any(not _unit(k) for pair in step.get("pivots", []) for k in pair):
        raise ValueError("Pivots must be normalized")
    if not step["stamps"]:
        raise ValueError("Expected stamps")
    for stamp in step["stamps"]:
        if (type(stamp) is not dict or set(stamp) not in ({"state", "uv", "paint"}, {"state", "uv", "erase"})
                or stamp["state"] not in STATES[1:]):
            raise ValueError("Expected worn or broken stamp with uv and either paint or erase")
        uv = stamp["uv"]
        if type(uv) is not list or len(uv) != 4 or not all(map(_unit, uv)) or min(uv[2:]) <= 0 or (
                uv[0] + uv[2] > 1 or uv[1] + uv[3] > 1):
            raise ValueError("uv must be [u,v,width,height] within [0,1]")
        paint = stamp.get("paint", {"albedo": stamp.get("erase")})
        if type(paint) is not dict or not paint or set(paint) - set(roles) or any(
                type(i) is not int or not 0 <= i < len(step["decals"]) for i in paint.values()):
            raise ValueError("Use known roles and zero-based decal indices")


def outputs(step):
    names = {}
    for i in range(len(step["images"]) // len(step["roles"])):
        for state in STATES:
            for role in [*step["roles"], "mask"]:
                names[f"{state}/{i}/{role}.png"] = {"type": "image", "deliver": True}
    return names

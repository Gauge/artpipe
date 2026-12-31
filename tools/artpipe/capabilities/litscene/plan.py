import math

NESTED = {
    "placements": [{"at?": "num[3]", "height?": "num", "yaw?": "num", "snap?": "bool", "cast?": "bool",
                    "frame?": "int", "normal?": "int", "proxy?": "int", "decal?": "int",
                    "decal_size?": "num[2]", "pivot?": "num[2]"}],
    "floor": "num[2]", "camera": "num[3]", "target": "num[3]", "light": "num[3]", "size": "int[2]",
}
CONDITIONS = {"placements": "one per sprite", "proxy": "requires cast", "decal_size": "requires decal"}


def vector(values, length, label, positive=False, integer=False):
    if not (isinstance(values, list) and len(values) == length and
            all(type(v) in ((int,) if integer else (int, float)) and math.isfinite(v)
                and (not positive or v > 0) for v in values)):
        raise ValueError(f"Invalid {label}, expected {length} coordinates")


def validate(step):
    vector(step["size"], 2, "size", positive=True, integer=True)
    for key in ("camera", "target", "light"):
        vector(step[key], 3, key)
    if step["camera"] == step["target"] or not any(step["light"]) or step["span"] <= 0:
        raise ValueError("Provide a distinct camera and target, nonzero light and positive span")
    if "pivot" in step:
        vector(step["pivot"], 2, "pivot")
        if not all(0 <= v <= 1 for v in step["pivot"]):
            raise ValueError("Use a normalized pivot")

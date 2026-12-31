import math


def validate(step):
    if min(step.get(k, 1) for k in ("height", "radius", "leaf_radius", "spread")) <= 0:
        raise ValueError("Plant dimensions must be positive")
    if "guide" in step and "shape" in step:
        raise ValueError("guide already sets the shape")
    if "targets" in step and step.get("shape") in ("bush", "conifer"):
        raise ValueError("targets grow from a central stem. Leave shape out")
    if min(step.get("grid", 1), step.get("texels_per_meter", 1)) <= 0:
        raise ValueError("grid and texels_per_meter must be positive")
    for key in ("guide", "targets"):
        if key not in step:
            continue
        points = step[key]
        if len(points) < (2 if key == "guide" else 1) or any(
                not isinstance(p, list) or len(p) != 3 or any(
                    type(v) not in (int, float) or not math.isfinite(v) for v in p) for p in points):
            raise ValueError(f"Expected {key} as a list of 3D points")
        if any(a == b for a, b in zip(points, points[1:])):
            raise ValueError("Duplicate consecutive points")


def needs(step):
    return {"solid": "foliage" not in step}

import math


def validate(step):
    if not step["arrows"] and "paint" not in step:
        raise ValueError("Supply arrows or a paint layer")
    for arrow in step["arrows"]:
        if (not isinstance(arrow, list) or len(arrow) != 4
                or not all(type(v) in (int, float) and math.isfinite(v) for v in arrow)
                or any(type(v) is not int or v < 0 for v in arrow[:2])):
            raise ValueError("arrows need [integer x, integer y, dx, dy]")
    if min(step["fps"], step["range_px"], step.get("sigma", 1)) <= 0:
        raise ValueError("fps, range_px and sigma must be positive")

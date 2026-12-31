import math


FIELD_HINTS = {"lights": "list e.g. [[0,0,1]]; one per shot including input; omit glare and procedural layers"}

def numbers(seq, size):
    return (isinstance(seq, list) and len(seq) == size and
            all(type(x) in (int, float) and math.isfinite(x) for x in seq))


def size(step):
    return tuple(round(x * step["ppm"]) for x in step["metres"])


def outputs(step):
    import surface_capture
    return surface_capture.outputs(step)


def validate(step):
    import surface_capture
    surface_capture.validate(step)
    if not numbers(step["metres"], 2) or min(step["metres"]) <= 0 or step["ppm"] <= 0 or min(size(step)) < 3:
        raise ValueError("Use positive metres and ppm for a tile at least 3x3")
    if "crossed_corners" in step and "crossed" not in step:
        raise ValueError("crossed_corners requires crossed")
    for key in ("corners", "crossed_corners"):
        if key not in step:
            continue
        pts = step[key]
        if len(pts) != 4 or not all(numbers(p, 2) for p in pts):
            raise ValueError("Expected four pixel pairs")
        for i, (x, y) in enumerate(pts):
            a, b = pts[i-1]
            c, d = pts[(i+1) % 4]
            if (x-a)*(d-y) <= (y-b)*(c-x):
                raise ValueError("Use convex clockwise corners")
    if "reference" in step:
        r = step["reference"]
        if (len(r) != 7 or any(type(x) != int for x in r) or min(r) < 0
                or min(r[2:]) == 0 or max(r[4:]) > 255):
            raise ValueError("Use integer reference [x,y,w,h,R,G,B] and nonzero channels")

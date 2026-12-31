import math


def vector(v, n):
    return (isinstance(v, list) and len(v) == n and
            all(type(x) in (int, float) and math.isfinite(x) for x in v))


def validate(step):
    if step["disparities"] % 16 or step["block"] % 2 == 0:
        raise ValueError("Use a multiple of 16 disparities and an odd block")
    c = step["calibration"]
    if "K1" in c:
        for key in ("K1", "K2", "R"):
            m = c.get(key)
            if not isinstance(m, list) or len(m) != 3 or not all(vector(row, 3) for row in m):
                raise ValueError(f"Expected 3x3 {key}")
            if key != "R" and min(m[0][0], m[1][1]) <= 0:
                raise ValueError("Expected positive focal lengths")
        if not vector(c.get("T"), 3) or c["T"][0] >= 0 or abs(c["T"][0]) <= abs(c["T"][1]):
            raise ValueError("Use horizontal stereo translation T with negative x in metres")
        for k in ("D1", "D2"):
            if k in c and not any(vector(c[k], n) for n in (4, 5, 8, 12, 14)):
                raise ValueError(f"Invalid distortion vector {k}")
        allowed = {"K1", "K2", "R", "T", "D1", "D2"}
    else:
        allowed = {"focal_px", "baseline_m", "cx", "cy", "cx_offset"}
        if (not vector(list(c.values()), len(c)) or c.get("focal_px", 0) <= 0
                or c.get("baseline_m", 0) <= 0):
            raise ValueError("Use positive focal_px and baseline_m")
    if set(c) - allowed:
        raise ValueError(f"Unexpected calibration fields {sorted(set(c) - allowed)}")

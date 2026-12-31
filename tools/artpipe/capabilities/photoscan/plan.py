import math


def vector(value, n):
    return (isinstance(value, list) and len(value) == n and
            all(type(x) in (float, int) and math.isfinite(x) for x in value))


def validate(step):
    views, anchors = step["views"], step["anchors"]
    if len(views) < 3 or len(step["pixels"]) != len(views)+1:
        raise ValueError("Supply at least three views and pixels for each followed by the holdout")
    if not vector(step["intrinsics"], 4) or min(step["intrinsics"][:2]) <= 0:
        raise ValueError("Expected intrinsics [fx,fy,cx,cy] with positive focal lengths")
    if len(anchors) < 4 or not all(vector(a, 3) for a in anchors):
        raise ValueError("Supply four or more [x,y,z] anchors in metres")
    for row in step["pixels"]:
        if (not isinstance(row, list) or len(row) != len(anchors)
                or not all(p is None or vector(p, 2) for p in row)
                or sum(p is not None for p in row) < 4):
            raise ValueError("Give [u,v] pixels or null per anchor with at least four visible")
    box = step["bounds"]
    if (len(box) != 2 or not all(vector(a, 3) for a in box)
            or any(a >= b for a, b in zip(*box))):
        raise ValueError("Expected bounds as increasing [min,max] XYZ vectors")
    if not step["distances"] or not all(
            vector(d, 5) and all(type(x) is int and x >= 0 for x in d[:4])
            and d[:2] != d[2:4] and d[4] > 0 for d in step["distances"]):
        raise ValueError("Supply distances as [u1,v1,u2,v2,metres] using distinct integer pixels")

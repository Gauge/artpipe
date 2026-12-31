"""Portable distance and view selection for the two foliage GLBs."""
import math


def sample(lod, eye):
    """eye is a glTF object-space camera point, in metres."""
    x, y, z = [a-b for a, b in zip(eye, lod["center"])]
    start, end = lod["transition"]
    far = min(1., max(0., (math.hypot(x, y, z)-start) / (end-start)))
    yaw = math.atan2(x, z)
    views = lod["views"]
    cell = math.floor(yaw * views / math.tau + 0.5) % views
    return {"near_weight": 1-far, "far_weight": far, "yaw_radians": yaw,
            "uv_offset": [cell / views, 0], "cell": cell}

import math


def vector(v, length):
    return isinstance(v, list) and len(v) == length and all(
        type(x) in (int, float) and math.isfinite(x) for x in v)


def validate(step):
    axes = step["lines"]
    if len(axes) < 2 or set(axes) - {"x", "y", "z"}:
        raise ValueError("lines need at least two of x, y, z")
    for group in axes.values():
        if not isinstance(group, list) or len(group) < 2 or not all(
                vector(s, 4) and s[:2] != s[2:] for s in group):
            raise ValueError("Each axis needs at least two nonzero [u1,v1,u2,v2] segments")
    if len(step["anchors"]) < 3 or not all(vector(a, 5) for a in step["anchors"]):
        raise ValueError("Supply at least three [x,y,z,u,v] anchors")
    if not step["proxies"] or not all(isinstance(p, list) and len(p) == 3 and
            all(vector(a, 3) for a in p) for p in step["proxies"]):
        raise ValueError("Each proxy needs an origin and two edge vectors")
    for key in ("density", "focal_px"):
        if step.get(key, 1) <= 0:
            raise ValueError(f"{key} must be positive")


def outputs(step):
    return {f"layers/{i:02d}.png": {"type": "image", "deliver": False}
            for i in range(len(step["proxies"]))}


def cache_bypass(step):
    return "Camera previews depend on Blender rendering and the configured thread count."

import math
import re


def accept_file(role, path):
    ext = path.suffix.lower()
    if ext not in (".ply", ".splat"):
        raise ValueError("Expected Gaussian PLY or SPLAT")
    with path.open("rb") as stream:
        header = stream.read(8192)
    if ext == ".ply" and (not header.startswith(b"ply") or b"binary_little_endian" not in header
                          or b"scale_0" not in header or b"opacity" not in header):
        raise ValueError("Expected binary little-endian Gaussian PLY")
    if not header or (ext == ".splat" and path.stat().st_size % 32):
        raise ValueError("Empty or truncated splat")
    return True


def background(step):
    value = step.get("background", "auto")
    if not isinstance(value, str) or not re.fullmatch(r"auto|#[0-9a-fA-F]{6}", value):
        raise ValueError("background must be auto or #rrggbb")
    return value.lower()


def validate(step):
    background(step)
    if "target" in step:
        target = step["target"]
        if len(target) != 3 or not all(type(n) in (int, float) and math.isfinite(n) for n in target):
            raise ValueError("target requires three finite coordinates")
    if step.get("distance") == 0:
        raise ValueError("distance must be positive")

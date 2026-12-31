import re

from paths import runtime_path

NESTED = {"print": {"trim_mm": "num[2]", "dpi": "int", "bleed_mm?": "num", "safe_mm?": "num",
                    "intent?": "str", "matte?": "str"}}


def validate(step):
    if "icc" in step and "print" not in step:
        raise ValueError("icc requires print")
    if "print" not in step:
        return
    spec = step["print"]
    safe = spec.get("safe_mm", 0)
    if (spec["dpi"] < 1 or spec.get("bleed_mm", 0) < 0 or safe < 0 or
            min(spec["trim_mm"]) <= 2*safe):
        raise ValueError("Use positive trim and dpi, nonnegative bleed and an interior safe area")
    if spec.get("intent", "relative") not in ("perceptual", "relative", "saturation", "absolute"):
        raise ValueError("Invalid ICC intent")
    if "matte" in spec and not re.fullmatch("#[0-9a-fA-F]{6}", spec["matte"]):
        raise ValueError("Use a #rrggbb matte")
    if not step["display"].lower().startswith("srgb"):
        raise ValueError("Print conversion needs an sRGB display transform")


def accept_file(role, path):
    if role == "icc":
        if path.suffix.lower() not in (".icc", ".icm"):
            raise ValueError("Expected ICC profile")
        return True
    return path.suffix.lower() == ".exr"


def needs(step):
    packages = ["PIL", "numpy"]
    if step.get("input", "").lower().endswith((".tif", ".tiff")):
        packages.append("tifffile")
    if not runtime_path("packages/delivery/PyOpenColorIO/PyOpenColorIO.so").is_file():
        packages.append("PyOpenColorIO")
    needs = {"packages": packages}
    if "master" in step or step.get("input", "").lower().endswith(".exr"):
        needs["commands"] = ["ffmpeg", "ffprobe"]
    return needs


def outputs(step):
    files = {}
    for name, key in (("maps", "maps"), ("masters", "master")):
        if key in step:
            files[name] = {"type": "directory", "deliver": True}
    if "master" in step:
        files["masters/000000.exr"] = {"type": "exr", "deliver": False}
    if "print" in step:
        for leaf in ("print.tif", "proof.png", "guides.png", "print.json"):
            files[leaf] = {"type": "metadata" if leaf.endswith(".json") else "image", "deliver": True}
    return files

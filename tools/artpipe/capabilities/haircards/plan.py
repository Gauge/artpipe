import math
import re


def validate(step):
    if ("guides" in step) == ("input" in step):
        raise ValueError("Supply guides or input exclusively")
    if step.get("join") and (step["cards"] < 2 or
                             ("guides" in step and len(step["guides"]) != step["cards"])):
        raise ValueError("join needs at least two cards and one ordered guide per card")
    if step["width"] <= 0 or step["taper"] <= 0:
        raise ValueError("width and taper must be positive")
    for key in ("color", "tip_color"):
        if key in step and not re.fullmatch(r"#[0-9a-fA-F]{6}", step[key]):
            raise ValueError(f"{key} must be #rrggbb")
    if "tip_color" in step and "color" not in step:
        raise ValueError("tip_color needs color")
    if len(step["strip"]) != 2 or any(type(x) != int or x < 2 for x in step["strip"]):
        raise ValueError("strip needs width and height >=2")
    if (not step["angles"] or len(step["normal"]) != 3 or not any(step["normal"])
            or not all(type(x) in (int, float) and math.isfinite(x)
                       for x in step["angles"]+step["normal"])):
        raise ValueError("Supply numeric angles and a nonzero xyz normal")
    middle = step.get("around")
    if middle and not (len(middle) == 3 and all(type(x) in (int, float) and math.isfinite(x) for x in middle)):
        raise ValueError("around is [x,y,z] in metres")

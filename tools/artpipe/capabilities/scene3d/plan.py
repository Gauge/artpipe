"""Check the placements before any model is read."""
import math
import re

NESTED = {"place": [{"model": "int", "at?": ("num[2]", "num[3]"), "turn?": "num", "scale?": "num", "height?": "num",
                     "on?": "str", "name?": "str"}]}


def validate(step):
    if not re.fullmatch(r"#[0-9A-Fa-f]{6}", step["ground_color"]):
        raise ValueError("ground_color needs #RRGGBB")
    if step.get("ground") == 0:
        raise ValueError("ground must be above zero")
    names = []
    for i, item in enumerate(step["place"]):
        if not 0 <= item["model"] < len(step["models"]):
            raise ValueError(f"place[{i}].model must be 0 to {len(step['models']) - 1}")
        at = item.get("at", [0, 0])
        if len(at) not in (2, 3) or not all(math.isfinite(v) for v in at):
            raise ValueError(f"place[{i}].at needs [x, z] or [x, y, z]")
        if "scale" in item and "height" in item:
            raise ValueError(f"place[{i}] takes scale or height, not both")
        if item.get("scale", 1) <= 0 or item.get("height", 1) <= 0:
            raise ValueError(f"place[{i}] needs a size above zero")
        if "on" in item and (len(at) == 3 or item["on"] not in names):
            raise ValueError(f"place[{i}].on needs [x, z] and the name of an earlier object. Earlier: {names}")
        name = item.get("name", f"object_{i}")
        if name in names or not name.strip():
            raise ValueError(f"place[{i}] needs its own name")
        names.append(name)

"""Keep font discovery and shaping out of planning."""
import re


def validate(step):
    if not step["labels"] and "captions" not in step:
        raise ValueError("provide labels or captions")
    if "max_cps" in step and "captions" not in step:
        raise ValueError("max_cps needs captions")
    if any(not isinstance(s, str) or not s.strip() for s in step["labels"]):
        raise ValueError("labels must be nonempty strings")
    for key in ("foreground", "background"):
        if not re.fullmatch("#[0-9a-fA-F]{6}", step[key]):
            raise ValueError(f"{key} needs #rrggbb")

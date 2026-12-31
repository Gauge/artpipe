"""Verify sparse normalized socket keys before rendering."""
import math

NESTED = {"anchors": {"*": [{"frame": "int", "x": "num", "y": "num", "angle?": "num"}]}}


def validate(step):
    if not step["anchors"]:
        raise ValueError("Supply at least one named anchor")
    for name, marks in step["anchors"].items():
        if not name.strip() or not isinstance(marks, list) or not marks:
            raise ValueError("Each named anchor needs a list of marks")
        used = set()
        for mark in marks:
            if not isinstance(mark, dict) or set(mark) - {"frame", "x", "y", "angle"}:
                raise ValueError("Expected {frame, x, y, angle?}")
            i = mark.get("frame")
            if type(i) != int or i < 0 or i in used:
                raise ValueError("Expected unique nonnegative frame indices")
            used.add(i)
            for value in (mark.get("x"), mark.get("y"), mark.get("angle", 0)):
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError("Supply finite x, y and angle")
            if not all(0 <= mark[k] < 1 for k in ("x", "y")):
                raise ValueError("Mark coordinates must be normalized in [0,1)")

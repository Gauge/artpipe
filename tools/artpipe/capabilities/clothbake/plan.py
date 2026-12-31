import math
import re

import paths


def numbers(values, n):
    return isinstance(values, list) and len(values) == n and all(
        type(v) in (int, float) and math.isfinite(v) for v in values)


def validate(step):
    grid = step["grid"]
    if (len(grid) not in (2, 4) or not numbers(grid, len(grid))
            or any(type(v) != int or v < 2 for v in grid[:2]) or any(v <= 0 for v in grid[2:])):
        raise ValueError("grid requires columns and rows >= 2 and optional positive width and height")
    if not step["pins"] or any(type(i) != int or i < 0 or (
            "mesh" not in step and i >= grid[0]*grid[1]) for i in step["pins"]):
        raise ValueError("pins must reference cloth vertices")
    if not step["angles"] or not numbers(step["angles"], len(step["angles"])):
        raise ValueError("expected camera angles in degrees")
    if step.get("color") and not re.fullmatch("#[0-9a-fA-F]{6}", step["color"]):
        raise ValueError("color is #rrggbb")
    if not numbers(step["acceleration"], 3):
        raise ValueError("expected acceleration [x,y,z]")
    for sphere in step["proxies"]:
        if (not isinstance(sphere, dict) or not numbers([sphere.get("radius")], 1)
                or sphere["radius"] <= 0 or not isinstance(sphere.get("centers"), list)
                or not sphere["centers"] or not all(numbers(v, 3) for v in sphere["centers"])):
            raise ValueError("expected a positive radius and centers [[x,y,z], ...]")


def newton_python():
    """Python of the optional Newton environment. A link, so its path is not resolved."""
    found = [root / "packages/newton-cpu/.venv/bin/python" for root in (paths.code_root, paths.runtime_home)]
    return next((py for py in found if py.is_file()), found[-1])


def needs(step):
    return {"commands": [str(newton_python())]} if step.get("solver") == "newton" else {}

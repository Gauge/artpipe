"""Small inline parts and external geometry use the same validation."""
import re

import shapes

PART = {
    "from_node?": "str", "vertices?": ["num[3]"], "faces?": [("int[3]", "int[4]")], "uv?": ["num[2]"],
    "rings?": ["num[5]"], "sides?": "int", "regions?": {"*": ["int"]},
    "color?": "str", "scale?": "num[3]", "pivot?": "num[3]", "radius?": "num",
}
NESTED = {"parts": {"*": PART}}


def check_parts(parts, existing, donor=False):
    shapes.check(parts, NESTED["parts"], "parts")
    if not parts:
        raise ValueError("Supply a nonempty parts mapping")
    if donor != any("from_node" in s for s in parts.values()):
        raise ValueError("Supply donor together with from_node on the receiving part")
    for name, spec in parts.items():
        if not name.strip() or len(name.encode()) > 63 or not spec:
            raise ValueError("Each part needs a name up to 63 bytes and a nonempty description")
        if "from_node" in spec and {"vertices", "faces", "rings", "uv"} & spec.keys():
            raise ValueError("from_node supplies the complete surface")
        if "rings" in spec:
            rows = spec["rings"]
            if ({"vertices", "uv", "faces"} & spec.keys() or len(rows) < 2
                    or any(min(r[3:]) <= 0 for r in rows) or not 3 <= spec.get("sides", 32) <= 1024):
                raise ValueError("Use at least two positive-radius rings and 3..1024 sides alone")
        elif "sides" in spec or ("vertices" in spec) != ("faces" in spec) or (
                "uv" in spec and "vertices" not in spec):
            raise ValueError("Use vertices and faces together, sides with rings only")
        if "vertices" in spec:
            n = len(spec["vertices"])
            if (not spec["faces"] or any(min(f) < 0 or max(f) >= n or len(set(f)) != len(f)
                                         for f in spec["faces"]) or len(spec.get("uv", spec["vertices"])) != n):
                raise ValueError("Check faces and uv against the vertex count")
        elif not {"rings", "from_node"} & spec.keys() and not existing:
            raise ValueError(f"{name} needs geometry or an existing mesh")
        if ("color" in spec and not re.fullmatch("#[0-9a-fA-F]{6}", spec["color"])):
            raise ValueError("color must be #RRGGBB")
        if (min(spec.get("scale", [1])) <= 0 or spec.get("radius", 1) <= 0
                or ("scale" not in spec and spec.keys() & {"pivot", "radius"})):
            raise ValueError("Use positive scale and radius, pivot and radius require scale")
        for key, ids in spec.get("regions", {}).items():
            if (not re.fullmatch("[A-Z][A-Z0-9_]{0,53}", key) or not ids
                    or min(ids) < 0 or len(set(ids)) != len(ids)):
                raise ValueError("Use uppercase region names with distinct nonnegative vertex indices")


def validate(step):
    if "geometry" not in step:
        check_parts(step["parts"], "input" in step, "donor" in step)

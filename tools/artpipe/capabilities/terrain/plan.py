"""Stdlib-only planning validation for the terrain capability."""

import re

from capabilities.modular.toon import KEYS, check


LIMITS = {"height": 1, "slope": 90, "flow": 1}
NESTED = {"layers": [{"id": "str", **{key + "?": "num[3]" for key in LIMITS}}]}
CONDITIONS = {"layers": "First layer is the base. Later layers intersect [low,high,feather] "
                         "ranges for normalized height, slope in degrees or normalized log flow."}


def outputs(step):
    return {f"masks/{row['id']}.png": {"type": "image", "deliver": True}
            for row in step.get("layers", [])}


def validate(step):
    if step.get("mtoon") is not None:
        if not isinstance(step["mtoon"], dict) or not step["mtoon"] or step["mtoon"].keys() - KEYS:
            raise ValueError(f"mtoon accepts {sorted(KEYS)}")
        check(step["mtoon"], "mtoon")
    if "chunk" in step:
        chunk = step["chunk"]
        cells = step["size"] - (0 if step["tileable"] else 1)
        if (len(chunk) != 4 or any(type(v) != int for v in chunk)
                or not 0 <= chunk[0] < chunk[2] or not 0 <= chunk[1] < chunk[3]
                or cells % chunk[2] or cells % chunk[3]):
            raise ValueError("chunk needs [x,z,columns,rows] with zero-based indices and grid counts "
                             "dividing size-1 (size when tileable)")
    if step["water_level"] >= step.get("snow_level", .78):
        raise ValueError("water_level must be less than snow_level")
    if step["mesh_step"] >= step["size"]:
        raise ValueError("mesh_step must be smaller than size")
    if step["tileable"] and step["falloff"] > 0:
        raise ValueError("tileable terrain cannot combine with positive radial falloff")
    if "layers" in step:
        rows = step["layers"]
        if not rows or set(rows[0]) != {"id"}:
            raise ValueError("Start layers with a base containing only id")
        ids = set()
        for index, row in enumerate(rows):
            name = row["id"]
            if not re.fullmatch("[a-z][a-z0-9_-]{0,62}", name) or name in ids:
                raise ValueError("Use distinct lowercase layer ids starting with a letter")
            ids.add(name)
            if index and len(row) == 1:
                raise ValueError("Each layer after the base needs a height, slope or flow range")
            for key in LIMITS.keys() & row.keys():
                lo, hi, feather = row[key]
                if not 0 <= lo <= hi <= LIMITS[key] or not 0 <= feather <= LIMITS[key]:
                    raise ValueError(f"Use {key} [low, high, feather] within 0..{LIMITS[key]}")

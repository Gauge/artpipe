"""Validate switches before starting Blender."""
import math


def validate(step):
    keep = step.get("preserve_materials", [])
    if any(not isinstance(k, str) or not k.strip() for k in keep) or len(set(keep)) != len(keep):
        raise ValueError("preserve_materials needs distinct nonempty material names")
    ratio, distance = 1, 0
    if not step["levels"]:
        raise ValueError("Supply at least one reduction")
    for pair in step["levels"]:
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(type(v) in (float, int) and math.isfinite(v) for v in pair)
                or not (0 < pair[0] < ratio and distance < pair[1])):
            raise ValueError("levels need decreasing ratios in (0,1) and increasing positive distances")
        ratio, distance = pair


def outputs(step):
    return {f"lod{i+1}.glb": {"type": "glb", "deliver": True} for i in range(len(step["levels"]))}

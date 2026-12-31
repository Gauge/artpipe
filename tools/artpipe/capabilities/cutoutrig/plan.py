"""Validate the shared skeleton and all facing bindings before opening any images."""
import math
from registry import IDENT


NESTED = {
    "layers": {"*": {"image": "int", "mask?": "int"}},
    "bones": {"*": {"pivot": "num[2]", "parent?": ("str", "null"),
                    "keys?": [{"frame": "int", "x?": "num", "y?": "num", "angle?": "num"}]}},
    "parts": {"*": {"bone": "str", "layer": "str", "blend?": "str"}},
    "facings": {"*": {"order": ["str"], "swaps?": {"*": "str"}}},
}
CONDITIONS = {"image,mask": "zero-based indices", "pivot": "absolute pixels", "order": "every part once"}


def validate(step):
    split_fields = {"part_elements", "part_tree", "motion"}
    manual_fields = {"layers", "bones", "parts", "facings"}
    if step.get("layerset") is not None:
        conflict = (manual_fields | {"images", "masks", "part_elements", "part_tree"}) & step.keys()
        if conflict:
            raise ValueError(f"Use layerset without {', '.join(sorted(conflict))}")
        if "facing" in step and step.get("view") in ("front", "back"):
            raise ValueError("facing belongs to a side or three_quarter view")
        if step.get("play") is not None:
            from capabilities.livesplash.plan import check_play
            check_play(step["play"])
        validate_playback(step, 1)
        return
    if step.get("play") is not None:
        raise ValueError("play belongs to a layerset; a manual rig moves by its keys, a partsplit rig by motion")
    if not step.get("images"):
        raise ValueError("Provide images (for a manual or partsplit rig) or layerset")
    if split_fields & step.keys():
        if (not split_fields <= step.keys() or len(step["images"]) != 1
                or (manual_fields | {"masks"}) & step.keys()):
            raise ValueError("Provide one image, part_elements, part_tree and motion for a partsplit rig")
        if step["count"] < 4:
            raise ValueError("A partsplit motion needs at least four frames")
        if "facing" in step and step.get("view") in ("front", "back"):
            raise ValueError("facing belongs to a side or three_quarter view")
        validate_playback(step, 1)
        return
    if {"view", "facing"} & step.keys():
        raise ValueError("view and facing go with a partsplit rig (part_elements, part_tree and motion)")
    if not manual_fields <= step.keys():
        raise ValueError("Provide layers, bones, parts and facings for a manual rig")
    layers, bones, parts = (step[k] for k in ("layers", "bones", "parts"))
    for group in (layers, bones, parts, step["facings"]):
        if not group or any(not IDENT.fullmatch(k) or not isinstance(v, dict) for k, v in group.items()):
            raise ValueError("Use nonempty objects keyed by lowercase IDs")
    for layer in layers.values():
        if "image" not in layer or set(layer) - {"image", "mask"}:
            raise ValueError("Layers need image and optional mask indices")
        for role, i in layer.items():
            if type(i) != int or not 0 <= i < len(step.get(role + "s", [])):
                raise ValueError(f"Invalid {role} index")

    def number(x):
        return type(x) in (float, int) and math.isfinite(x)

    validate_playback(step, len(step["facings"]))
    for name, bone in bones.items():
        chain = set()
        while name is not None:
            if not isinstance(name, str) or name not in bones or name in chain:
                raise ValueError("Missing bone or parent cycle")
            chain.add(name)
            name = bones[name].get("parent")
        pivot = bone.get("pivot")
        if (set(bone) - {"pivot", "parent", "keys"} or not isinstance(pivot, list)
                or len(pivot) != 2 or not all(map(number, pivot))):
            raise ValueError("Each bone needs a [x,y] rest pivot")
        used = set()
        for key in bone.get("keys", []):
            i = key.get("frame")
            if (type(i) != int or i in used or not 0 <= i < step["count"]
                    or set(key) - {"frame", "x", "y", "angle"} or not all(map(number, key.values()))):
                raise ValueError("Provide unique in-range keys with numeric x, y or angle")
            used.add(i)
    for part in parts.values():
        if (set(part) - {"bone", "layer", "blend"} or part.get("layer") not in layers
                or part.get("bone") not in bones):
            raise ValueError("Bind a known bone and layer")
        if "blend" in part and (part["blend"] not in bones or
                bones[part["bone"]]["pivot"] == bones[part["blend"]]["pivot"]):
            raise ValueError("Blend needs a second bone with a distinct pivot")
    for facing in step["facings"].values():
        if set(facing) - {"order", "swaps"} or sorted(facing.get("order", [])) != sorted(parts):
            raise ValueError("Order every part exactly once per facing")
        for name, layer in facing.get("swaps", {}).items():
            if name not in parts or layer not in layers:
                raise ValueError("Unknown swapped part or layer")


def validate_playback(step, facings):
    if "pivot" in step:
        if len(step["pivot"]) != 2 or not all(type(v) in (float, int) and 0 <= v <= 1 for v in step["pivot"]):
            raise ValueError("Use a normalized [x,y] canvas pivot")
    if "height" in step and "pixels_per_unit" in step:
        raise ValueError("Set height or pixels_per_unit, not both")
    if "sockets" in step:
        from capabilities.animmeta import plan
        plan.validate({"sockets": step["sockets"]})
        if any(len(series) != step["count"] * facings for series in step["sockets"].values()):
            raise ValueError("Provide one socket sample per output frame")


def outputs(step):
    return {f"layers/{name}.png": {"type": "image", "deliver": False} for name in step.get("layers", {})}

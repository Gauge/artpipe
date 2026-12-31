"""Validate socket and tint references before compositing."""
import re
from registry import IDENT

NESTED = {"sockets": {"*": "int[2]"}, "order": ["str"], "palettes": {"*": ["str"]},
          "items": {"*": {"slot": "str", "socket": "str", "image": "int", "mask?": "int", "anchor?": "int[2]"}},
          "looks": {"*": {"items": ["str"], "palette?": "str"}}}


def pair(value):
    return isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value)


def stack(step, look):
    by_slot = {}
    if not isinstance(look.get("items"), list) or not look["items"]:
        raise ValueError("Select items in each look")
    for name in look["items"]:
        if name not in step["items"]:
            raise ValueError(f"Unknown item {name}")
        slot = step["items"][name]["slot"]
        if slot in by_slot:
            raise ValueError("Select only one item per slot")
        by_slot[slot] = name
    return [by_slot[slot] for slot in step["order"] if slot in by_slot]


def validate(step):
    if not pair(step["size"]) or min(step["size"]) <= 0:
        raise ValueError("Supply positive canvas size [w,h]")
    for group in ("sockets", "palettes", "looks", "items"):
        if ((group != "palettes" and not step[group]) or any(not IDENT.fullmatch(k) for k in step[group])):
            raise ValueError(f"Use lowercase IDs for {group}")
    order = step["order"]
    if len(set(order)) != len(order) or any(not IDENT.fullmatch(k) for k in order):
        raise ValueError("Order unique slots by lowercase ID")
    for socket in step["sockets"].values():
        if not pair(socket) or any(not 0 <= x < dim for x, dim in zip(socket, step["size"])):
            raise ValueError("Each socket must be on the canvas")
    for colors in step["palettes"].values():
        if (not isinstance(colors, list) or not 1 <= len(colors) <= 3
                or any(not isinstance(c, str) or not re.fullmatch("#[0-9a-fA-F]{6}", c) for c in colors)):
            raise ValueError("Palette tables need one to three #rrggbb entries")
    for item in step["items"].values():
        if (set(item) - {"slot", "socket", "image", "mask", "anchor"}
                or item.get("slot") not in order or item.get("socket") not in step["sockets"]
                or not pair(item.get("anchor", [0, 0])) or "image" not in item):
            raise ValueError("Use known slot, socket, image and optional pixel anchor")
        for role in ("image", "mask"):
            if role in item and (type(item[role]) != int or not 0 <= item[role] < len(step.get(role + "s", []))):
                raise ValueError(f"Invalid {role} index")
    for look in step["looks"].values():
        if set(look) - {"items", "palette"} or ("palette" in look and look["palette"] not in step["palettes"]):
            raise ValueError("Specify items and an optional known palette")
        stack(step, look)


def outputs(step):
    files = {f"layers/{name}.png": {"type": "image", "deliver": False} for name in step["items"]}
    if step["palettes"]:
        files["palettes"] = {"type": "directory", "deliver": True}
    return files

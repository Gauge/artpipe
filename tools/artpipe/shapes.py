"""Compact JSON shapes used by both the planner and describe.

An object key ending in ? is optional, * is a named mapping, [x] is a
list of x ([x, 1] with at least one), and a tuple of alternatives is exposed as {"oneOf": [...]}.
"""
import json
import math
import re


WORDS = {"num": "a number", "int": "a whole number", "str": "text", "text": "text", "bool": "true or false"}


def found(value):
    """What stands there, short enough for a message."""
    if isinstance(value, dict):
        names = ", ".join(map(str, list(value)[:6])) + (", ..." if len(value) > 6 else "")
        return f"an object with {names}" if value else "an empty object"
    text = json.dumps(value, ensure_ascii=False, default=str)
    kind = "a list " if isinstance(value, list) else "the text " if isinstance(value, str) else ""
    return kind + (text if len(text) <= 60 else text[:57] + "...")


def _names(shape):
    fields = [f for f in shape if f != "*" and not f.endswith("?")]
    return f" with {', '.join(fields)}" if fields else ""


def check(value, shape, path, *, extra=False):
    """Raise ValueError naming the field, what it must be and what was found. extra accepts fields the shape lacks."""
    here = path or "the file"
    if isinstance(shape, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{here} must be an object{_names(shape)}, found {found(value)}")
        for field in shape:
            if field != "*" and not field.endswith("?") and field not in value:
                raise ValueError(f"{here} needs {field}, found {found(value)}")
        for name, item in value.items():
            rule = shape.get(name, shape.get(name + "?", shape.get("*")))
            if rule is None or name.endswith("?"):
                if extra:
                    continue
                known = ", ".join(f.rstrip("?") for f in shape if f != "*")
                raise ValueError(f"{path}.{name} is not supported" + (f", use {known}" if known else ""))
            check(item, rule, f"{path}.{name}" if path else name, extra=extra)
        return
    if isinstance(shape, list):
        if not isinstance(value, list):
            raise ValueError(f"{here} must be a list, found {found(value)}")
        if len(shape) > 1 and len(value) < shape[1]:
            raise ValueError(f"{here} must be a list of at least {shape[1]}, found {len(value) or 'an empty list'}")
        for i, item in enumerate(value):
            check(item, shape[0], f"{path}[{i}]", extra=extra)
        return
    if isinstance(shape, tuple):
        inside = None
        for option in shape:
            try:
                check(value, option, path, extra=extra)
                return
            except ValueError as exc:
                if isinstance(value, (dict, list)) and type(option) is type(value):
                    inside = exc        # the caller meant this one: say what is wrong in it
        if inside is not None and sum(type(option) is type(value) for option in shape) == 1:
            raise inside
        raise ValueError(f"{here} must match one of {_choices(shape)}, found {found(value)}")
    if pair := re.fullmatch(r"(num|int)\[(\d+)\]", shape):
        if isinstance(value, list) and len(value) == int(pair[2]):
            check(value, [pair[1]], path)
            return
        raise ValueError(f"{here} must be {shape} (a list of {pair[2]} numbers), found {found(value)}")
    if (shape == "any" or shape == "null" and value is None
          or shape == "bool" and type(value) is bool or shape == "int" and type(value) is int
          or shape == "int" and extra and type(value) is float and value.is_integer()     # 512.0 in a file is 512
          or shape == "text" and isinstance(value, str)
          or shape == "num" and type(value) in (int, float) and math.isfinite(value)
          or shape == "str" and isinstance(value, str) and value.strip()):
        return
    raise ValueError(f"{here} must be {shape}" + (f" ({WORDS[shape]})" if shape in WORDS else "") + f", found {found(value)}")


def _choices(shape):
    return " or ".join("an object" + _names(o) if isinstance(o, dict) else "a list" if isinstance(o, list) else WORDS.get(o, o)
                       for o in shape)


def validate(step, rules):
    for name, shape in rules.items():
        if name in step:
            check(step[name], shape, name)


def describe(shape):
    if isinstance(shape, tuple):
        return {"oneOf": [describe(s) for s in shape]}
    if isinstance(shape, list):
        return [describe(shape[0])]
    if isinstance(shape, dict):
        return {k: describe(v) for k, v in shape.items()}
    return shape


CHANNELS = {name + "?": "num" for name in ("x", "y", "angle", "sx", "sy", "opacity")}
EVENTS = [{"frame": "int", "tag": "str"}]
CLIP = {"name": "str", "fps?": "num", "start?": "int", "end?": "int", "frames?": "int",
        "root_motion?": "str", "root?": "str", "loop?": "bool", "events?": EVENTS}
CONTACTS = [{"joint": "str", "start": "int", "end": "int", "target?": "num[3]", "blend?": "int"}]
MORPHS = [{"name": "str", "input": "str", "pairs?": ["int[2]"]}]
REGION_BOX = {"box": "int[4]", "prompt": "str", "strength?": "num"}
REGION_KLEIN = {"mask": "str", "reference?": "str", "control?": "str",
                "weight?": "num", "strength?": "num", "prompt?": "str"}
REGION_SDXL = {**REGION_KLEIN, "role?": "str", "reference_fit?": "str",
               "control_type?": "str", "controlnet?": "str"}
RECOLOR = [{"name": "str", "mask": "str", "color?": "str", "palette?": ["str"],
            "preserve_luminance?": "bool", "shift?": "num[3]"}]
LEGACY = {
    "layers": {"layers": [("str", {"input?": "str", "image?": "str", "name?": "str", "at?": "num[2]",
                                  "x?": "int", "y?": "int", "z?": "num",
                                  "opacity?": "num", "visible?": "bool", "blend?": "str",
                                  "group?": ("str", ["str"]), "groups?": ["str"],
                                  "group_ids?": ["int"],
                                  "mask?": "str", "protect?": "str", "alpha?": "str"})]},
    "diorama": {"proxies": [({"type": "str", "near": "num", "far": "num", "x?": "num", "y?": "num"},
                            {"type": "str", "distance": "num", "rect?": "num[4]"})]},
    "animate": {"parts": [{"name": "str", "input": "str", "parent?": ("null", "str"),
                           "at?": "num[2]", "pivot?": "num[2]", "crop?": "num[4]", "ease?": "str",
                           "keys?": [{"frame": "int", **CHANNELS}], **CHANNELS}]},
    "rig": {"rigid_parts": {"*": "str"}, "morph_targets": MORPHS, "template": [{"name": "str", "parent": ("int", "null"), "head": "num[3]", "tail": "num[3]"}]},
    "retarget": {"contacts": CONTACTS, "bone_map": {"*": "str"}},
    "animexport": {"clips": [{"name": "str", "from": "int", "to": "int", "direction?": "str",
                              "vector?": "num[2]", "loop?": "bool"}]},
    "dirsprite": {"events": EVENTS, "clips": [("str", CLIP)]},
    **{k: {"regions": [(REGION_BOX, REGION_SDXL)]} for k in (
        "image", "background", "character", "portrait", "icon", "prop", "texture", "illustration")},
    "pose": {"regions": [REGION_SDXL]},
    "edit": {"regions": [REGION_KLEIN], "recolor": RECOLOR},
    "repair": {"recolor": RECOLOR},
    "img2img": {"recolor": RECOLOR},
}


def animation(step):
    parts = step["parts"]
    if type(step.get("count", 24)) is not int:
        raise ValueError(f"count must be int (a whole number), found {found(step['count'])}")
    by_name = {part["name"]: part for part in parts}
    if not parts or len(parts) != len(by_name):
        raise ValueError("Use a nonempty list of parts with unique names")
    for part in parts:
        keys = part.get("keys", [])
        frames = {key["frame"] for key in keys}
        if len(keys) != len(frames) or any(not 0 <= i < step.get("count", 24) for i in frames):
            raise ValueError(f"{part['name']} needs unique key frames in range")
        if part.get("ease", "smooth") not in ("smooth", "linear", "hold"):
            raise ValueError("ease must be smooth, linear or hold")
        if any(not 0 <= row.get("opacity", 1) <= 1 for row in [part, *keys]):
            raise ValueError("opacity must be in 0..1")
        seen = set()
        name = part["name"]
        while name:
            if name in seen or name not in by_name:
                raise ValueError(f"Unknown parent or cycle at {name}")
            seen.add(name)
            name = by_name[name].get("parent")

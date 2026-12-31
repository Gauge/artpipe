"""The first-job view of the public field schemas."""
import json
import re

import registry


# These are priorities, not schemas. Types, enums and object shapes come from
# describe or the manifest below. Put renderer tuning in the full view.
COMMON = ("input reference mask control layers clips frames prompt width height size seconds "
          "fps engine format method mode text language voice style seed").split()
FIRST = {
    "edit": "engine mask protect keep_unchanged operation element box",
    "repaint": "element mask box pad overlap seam_cut two_pass method intended_colours protect",
    "repair": "mask element box method protect",
    "inpaint": "mask element box method protect",
    "outpaint": "pad overlap seam_cut two_pass method",
    "pixelicon": "input size colors",
    "videofill": "mask_input pad reuse_background grow_shadow",
    "videocut": "cuts clips crossfade_s keep_audio start end reverse speed",
    "video": "input start picture frames fps",
    "terrain": "size height mesh_step seed",
    "autotile": "transition mode tile_size corner_rule",
    "music": "lyrics seconds ending",
    "dialogue": "text engine language voice",
    "litsprite": "method engine lights",
    "relight": "lights ambient shape engine",
    "uikit": "sizes margins label",
    "voice": "engine language voice",
    "guidedvideo": "frames width height loop",
    "layerise": "elements tree changes redo fill profile",
    "dialoguebank": "speakers lines",
    "cutout": "engine refine",
    "lathe": "profile parts body height",
    "branching": "foliage shape height leaves spread",
    "vectorise": "input mode colors smoothing subpixel",
    "refset": "input description style images",
    "fx": "effect palette count amount",
    "uisound": "style key scale cues",
    "ambienceloop": "prompt seconds",
}


def shape_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "[" + ", ".join(map(shape_text, value)) + "]"
    if "oneOf" in value:
        return " | ".join(map(shape_text, value["oneOf"]))
    return "{" + ", ".join(f"{key}: {shape_text(item)}" for key, item in value.items()) + "}"


def choice_label(value):
    """Quote numeric strings and other JSON-looking enum values."""
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", value) and value not in (
            "true", "false", "null"):
        return value
    return json.dumps(value, ensure_ascii=False)


def field(kind, name, schema):
    spec = registry.PLUGINS.get(kind, {})
    rule = registry.fields(spec).get(name, {}) if spec else {}
    declared = schema.get("field_hints", {}).get(name)
    if declared:
        return declared
    choices = rule.get("enum") or schema.get("choices", {}).get(name)
    if not choices and isinstance(schema.get(name), (list, tuple)):
        values = schema[name]
        if values and all(isinstance(value, (int, str)) for value in values):
            choices = values
    if not choices and name == "method":
        choices = schema.get("methods")
    if not choices and name == "ending" and isinstance(schema.get(name), dict):
        choices = schema[name]
    if choices:
        return " | ".join(map(choice_label, choices))
    if "types" in rule:
        label = "|".join(rule["types"])
        return label + "[]" if rule.get("many") else label
    label = rule.get("type") or schema.get("types", {}).get(name, "str").split("=", 1)[0]
    if layout := rule.get("layout"):
        label = "[" + ", ".join(layout) + "]"
    elif label in ("list", "object"):
        nested = schema.get("nested", {}).get(name)
        sample = rule.get("example", spec.get("example", {}).get(name))
        shape = shape_text(nested) if nested is not None else ""
        if shape and (len(shape) <= 100 or sample is None):
            label = shape
        elif sample is not None:
            label += " e.g. " + json.dumps(sample, ensure_ascii=False, separators=(",", ":"))
    elif label == "str" and re.fullmatch(r"#[\da-fA-F]{6}", str(rule.get("default", ""))):
        label = "#rrggbb"
    if "unit" in rule:
        label += " " + rule["unit"]
    ranges = []
    for key, sign in (("min", ">"), ("max", "<")):
        if key in rule:
            op = sign if rule.get("exclusive_" + key) else sign + "="
            ranges.append(f"{op} {rule[key]}")
    if ranges:
        if len(ranges) == 2 and not (rule.get("exclusive_min") or rule.get("exclusive_max")):
            label += f" ({rule['min']}..{rule['max']})"
        else:
            label += " (" + ", ".join(ranges) + ")"
    return label


def pick(info, kind, schema):
    goal = info["goal"]
    names = info.get("optional", [])
    preferred = FIRST.get(goal, FIRST.get(kind, "")).split()
    example = info.get("brief", {}) or {}
    selected = dict.fromkeys([*preferred, *example, *COMMON, *names])
    if preferred:
        selected = dict.fromkeys([*preferred, *example])
    result = {}
    for name in selected:
        if name not in names or goal == "score" and name == "ending":
            continue
        if name in ("start", "picture") and goal == "video":
            label = "picture (generate first) | words" if name == "start" else "options of an image step, model included; not a file"
        elif name == "frames" and kind == "video":
            label = schema["frames"] + " frames"
        elif name == "language" and kind == "voice":
            label = " | ".join(registry.hook("voice", "LANGUAGES"))
        elif name == "seconds" and kind in ("music", "sfx", "audio"):
            label = "num s"
        else:
            label = field(kind, name, schema)
        # Large nested schemas belong in describe unless the field is the
        # central input, in which case the example supplies the short shape.
        if label in ("list", "object") or len(label) > 120:
            continue
        if name == "pad" and label == "int[4]":
            label = "[left, top, right, bottom] px"
        result[name] = label
        if len(result) == 8:
            break
    return result

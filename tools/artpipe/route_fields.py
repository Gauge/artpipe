"""The first-job view of the public field schemas."""
import json
import re
import shlex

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
QUICK_FIELDS = {**FIRST, "image": "prompt engine model size steps sampler scheduler cfg guidance seed",
                "animate": "parts count fps size loop preview", "model": "prompt engine size mesh steps sampler scheduler",
                "layerfind": "elements only tree changes profile engine", "normalmap": "strength convention form"}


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


def details(command, selector=None):
    return f"{command} --full" + (f" or {command} {selector}" if selector else "")


def compact_json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def route_json(result):
    header = {key: value for key, value in result.items() if key != "ways"}
    return compact_json(header)[:-1] + ',"ways":[\n' + ",\n".join(map(compact_json, result["ways"])) + "\n]}"


def _slots(doc):
    return dict.fromkeys(re.findall(r'"\$([A-Za-z][\w-]*)"', compact_json(doc)))


def _recipe_slots(route):
    if not route.get("recipe"):
        return []
    import chain_recipes

    return list(_slots(chain_recipes.read(route["goal"])))


def plan_example(kind, brief, slots=()):
    if kind == "symbolic":
        return "./art plan workflows/artpipe/symbolic.json --brief"
    if not brief:
        return None
    brief = dict(brief)
    brief.setdefault("seed", 17)
    text = compact_json(brief)
    names = dict.fromkeys([*slots, *_slots(brief)])
    binds = f" --inputs {shlex.quote(compact_json({name: f'<{name} file>' for name in names}))}" if names else ""
    return f"./art plan {shlex.quote(text)}{binds} --brief"


def _way_set(row):
    if row.get("route"):
        return f"route {row['route']}"
    return ", ".join(f"{name}={value if isinstance(value, str) else compact_json(value)}"
                     for name, value in row.get("set", {}).items()) or "as shown"


def _way_fit(row, *, many):
    verdict = row.get("verdict", "unknown")
    state, _, reason = verdict.partition(": ")
    if row.get("download_bytes") and state == "here":
        return "download files" if many else f"get {row['download_bytes'] / (1 << 30):.2g} GiB"
    if state == "here" and reason.startswith("install"):
        return "supply files" if "files your user" in reason else "install tools"
    if reason.startswith("needs more GPU memory"):
        return "offload or more memory" if state == "here" else "unfit: memory"
    if reason.startswith("its GPU memory need is not on record"):
        return "fit unmeasured"
    if reason.startswith("no GPU detected"):
        return "no graphics card"
    if state == "here" and (need := re.match(r"free (\d+ MiB) more GPU memory", reason)):
        return f"free {need[1]}" if many else f"free {need[1]} graphics memory"
    if many and reason:
        return {"here": "check fit", "never": "unfit"}.get(state, state)
    return f"{state}: {_words(reason, 5)}" if reason else state


def _words(text, count):
    words = text.split()
    return " ".join(words[:count]) + ("…" if len(words) > count else "")


def _route_ways(info):
    if info.get("ways"):
        return info["ways"]
    if info.get("recipe"):
        files = info.get("missing_kinds", ())
        return [{"route": info["goal"], "good": info["description"],
                 "verdict": f"missing: {', '.join(files)}" if files else info.get("verdict", "unknown"),
                 **{k: info[k] for k in ("recipe", "brief", "review", "commercial", "overrides", "download_bytes") if k in info}}]
    return []


def way_rank(row):
    """Prefer measured fit and reviewed commercial terms for a suggested way."""
    verdict = row.get("verdict", "")
    if row.get("commercial") == "yes":
        if verdict == "now":
            return 0
        if verdict.startswith("here: install") or verdict.startswith("here:") and row.get("download_bytes"):
            return 1
    return 3 if verdict.startswith("never") else 2


def quick_route(info):
    if not info["ok"]:
        if "blocks" in info:
            info = {key: value for key, value in info.items() if key not in ("blocks", "tools", "workflows", "all_kinds")}
        if command := info.get("fix_cmd"):
            return {**info, "next": command}
        if info.get("closest"):
            return {**info, "next": f"./art route {info['closest']}"}
        return info
    goal = info["goal"]
    command = f"./art route {goal}"
    if "drafts" in info:
        return {"ok": True, "goal": goal, "read_first": info["read_first"],
                "next": "./art route image", "review": info["what"], "more": details(command)}
    ways = _route_ways(info)
    result = {key: info[key] for key in ("ok", "goal", "required", "brief", "read_first", "guides", "limitations",
                                        "description", "verdict", "missing_kinds") if info.get(key) is not None}
    if slots := _recipe_slots(info):
        result["inputs"] = slots
    has_ranges = any("liked" in row for row in ways)
    numbered = sorted(enumerate(ways, 1), key=lambda item: way_rank(item[1]))
    if len(compact_json(info.get("brief"))) > 700 or (len(ways) > 10 and not has_ranges):
        result.pop("brief", None)
        result["plan"] = f"./art describe {goal}"
    if ways:
        many = len(ways) > 10
        first_number, first = numbered[0]
        if way_rank(first) < 2:
            result["next"] = f"{command} --way {first_number}"
            result["message"] = (f"Way {first_number} is ready to try." if way_rank(first) == 0
                                 else f"Way {first_number} can fit after setup. Check what it needs.")
        elif all(way_rank(row) == 3 for row in ways):
            result.update(next="./art route", message="No listed way fits this machine. Choose another goal.")
        else:
            result.update(next=f"{command} --way {first_number}", message="Check fit and terms before choosing this way.")
        result["way_count"] = len(ways)
        result["way_columns"] = ["set", "good for", "fit", "details"]
        result["ways"] = [
            [_way_set(row), _words(row.get("good", "").split("; hard construction:", 1)[0],
                                   4 if many else 9) or "this goal",
             _way_fit(row, many=many), f"{command} --way {number}"]
            for number, row in numbered[:5]
        ]
    if has_ranges:
        result["sampling"] = "Choose a set and values from liked; --way N gives its terms."
        result["liked"] = {str(number): row["liked"] for number, row in numbered[:3] if "liked" in row}
        if result.get("brief"):
            result["save"] = "./art plan JSON --save NAME --receipt"
        result.pop("read_first", None)
    elif info.get("public_workflows"):
        result["sampling"] = f"{command} --full gives ranges for this stage."
    elif info.get("other_choices"):
        result["choices"] = [row["ways"] for row in info["other_choices"]]
    if not ways and info.get("check"):
        result["check"] = info["check"]
        result["next"] = f"./art describe {goal}"
    result["more"] = details(command)
    return result


def one_way(info, number):
    if not info["ok"]:
        return info
    ways = _route_ways(info)
    if not 1 <= number <= len(ways):
        goal = info["goal"]
        error = ValueError(f"Choose a way from 1 through {len(ways)} for {goal}." if ways
                           else f"No numbered ways for {goal}.")
        error.fix_cmd = shlex.join(["./art", "route", goal])
        raise error
    return {"ok": True, "goal": info["goal"], "number": number, "way": ways[number - 1],
            **({"next": "./art plan JSON --save NAME --receipt"} if info.get("brief")
               else {"next": f"./art describe {info['goal']}"})}


def quick_description(kind, schema, route):
    import choice

    required = route.get("required", schema.get("required", []))
    slots = _recipe_slots(route)
    required_names = required if isinstance(required, list) else required.keys()
    types = schema.get("types", {})
    brief = route.get("brief", {})
    example_steps = route.get("steps")
    if kind == "video":
        brief = route.get("examples", {}).get("from existing picture", brief)
        example_steps = ["video"]
    first = (example_steps or [kind])[0]
    chooses_picture = first in choice.KINDS or kind in ("edit", "identity", "refset")
    if chooses_picture:
        brief = choice.open_brief(brief)
    names = list(dict.fromkeys([*required_names, *QUICK_FIELDS.get(kind, "").split(),
                                *brief, *COMMON]))
    picked = {name: types[name] for name in names if name in types and name not in required_names}
    result = {"required": required,
              "types": {**{name: types[name] for name in required_names if name in types},
                        **dict(list(picked.items())[:5])},
              "plan": plan_example(kind, brief, slots),
              "review": route.get("review"),
              "guide": route.get("read_first") or schema.get("guide") or next(iter(route.get("guides", ())), None)}
    if route.get("recipe"):
        result["recipe"] = route["recipe"]
    if slots:
        result["inputs"] = slots
    if "job" not in route and example_steps:
        result["steps"] = example_steps
    if "limitations" in route:
        result["limitations"] = route["limitations"]
    if outputs := route.get("outputs"):
        result["outputs"] = dict(list(outputs.items())[:6])
    elif bundle := route.get("bundle"):
        result["outputs"] = {step: files[:3] for step, files in list(bundle.items())[:4]}
    if kind == "video":
        result["start"] = 'Use input for an approved still or "start":"words" for direct text-to-video.'
    elif chooses_picture and brief.keys() & {"steps", "picture", "engine"}:
        result["choose"] = f"Choose a model and liked settings with ./art route {kind}"
    return {key: value for key, value in result.items() if value is not None and (value or key == "required")}


def one_field(kind, name, response):
    schema = next((group[kind] for key in ("step_fields", "goals", "templates")
                   if kind in (group := response.get(key, {}))), {})
    required = schema.get("required", [])
    info = {key: schema[section][name] for key, section in (
        ("type", "types"), ("input", "inputs"), ("option", "options"), ("default", "defaults"),
        ("shape", "nested"), ("choices", "choices"), ("hint", "field_hints"), ("help", "help"),
        ("brief_value", "brief")) if isinstance(schema.get(section), dict) and name in schema[section]}
    if isinstance(schema.get("optional"), dict) and name in schema["optional"]:
        info["optional"] = schema["optional"][name]
    if name in schema:
        info["value"] = schema[name]
    if not info and not (name in required or name in schema.get("fields", ()) or name in schema.get("optional", ())):
        raise ValueError(f"Unknown field {name!r}. See ./art describe {kind} --full")
    rule = info.get("input", info.get("option"))
    mandatory = name in required or (isinstance(rule, dict) and rule.get("required", False))
    return {"ok": True, "kind": kind, "field": name, "required": mandatory, **info}

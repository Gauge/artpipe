"""Stdlib-only capability discovery. Runtime code is imported only for selected steps."""
import ast
from copy import deepcopy
from functools import lru_cache
from importlib import import_module
import json
import math
from pathlib import Path
import re
import doc_rules
import held
import shapes

from paths import code_root, contained
from acceptance import DEFAULTS

BASE = Path(__file__).with_name("capabilities")
GUIDE_ONLY = frozenset({"issues", "results"})
IDENT = re.compile("[a-z][a-z_0-9]{0,62}")
TYPES = {"int": (int,), "num": (int, float), "bool": (bool,), "str": (str,), "list": (list,), "object": (dict,)}
RESERVED = {"kind", "id", "seed", "goal", "variants", "integrity", "health"}


def _device_class_label(value) -> None:
    """resources.measured_on: a device class record, or a list of them (GPU and CPU); no product names."""
    from host_info import DEVICE_CLASS_KEYS
    items = value if isinstance(value, list) and value else [value]
    for item in items:
        if (not isinstance(item, dict) or set(item) != set(DEVICE_CLASS_KEYS)
                or not isinstance(item["type"], str) or not item["type"]
                or not isinstance(item["shared_memory"], bool)
                or any(item[k] is not None and not isinstance(item[k], str) for k in ("vendor", "arch"))
                or item["vram_gib"] is not None and (isinstance(item["vram_gib"], bool) or not isinstance(item["vram_gib"], int))):
            raise ValueError(f"Invalid resources.measured_on: expected {{{', '.join(DEVICE_CLASS_KEYS)}}} records")


def _option_types(type_name):
    if not isinstance(type_name, str) or not type_name:
        return None
    parts = type_name.split("|")
    if any(part not in TYPES for part in parts):
        return None
    return tuple(cls for part in parts for cls in TYPES[part])


def _option(name, value, rule):
    # A null default is the explicit auto/unset state, not a type error.
    if value is None and "default" in rule and rule["default"] is None and not rule.get("required", False):
        return
    if type(value) not in _option_types(rule["type"]):
        raise ValueError(f"{name} must be {rule['type']}")
    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{name} must contain text")
    if type(value) in (float, int):
        low, high = rule.get("min", -math.inf), rule.get("max", math.inf)
        if (not math.isfinite(value) or not low <= value <= high or
                rule.get("exclusive_min") and value == low or rule.get("exclusive_max") and value == high):
            raise ValueError(f"{name} outside allowed range")
    if "enum" in rule and value not in rule["enum"]:
        raise ValueError(f"Choose {name} from {rule['enum']}")


def safe_leaf(name):
    return (isinstance(name, str) and bool(name) and not name.startswith("/")
            and not any(c in name for c in ("\\", ":", "\0"))
            and all(part not in ("", ".", "..") for part in name.split("/")))


def _validate(spec, directory):
    if set(spec) - {"engine_for", "engines", "job", "start", "untested", "limitations", "short_guide", "guide_doc", *GUIDE_ONLY} != {"version", "kind", "summary", "group", "inputs", "options", "primary", "outputs",
                     "models", "backend", "needs", "resources", "checks", "example", "review", "tests",
                     "doc", "cacheable"}:
        raise ValueError("Missing or unknown manifest fields")
    backend_parts = spec["backend"].split("+") if isinstance(spec.get("backend"), str) else []
    if (type(spec["version"]) != int or spec["version"] != 1 or spec["kind"] != directory
            or not IDENT.fullmatch(directory) or not IDENT.fullmatch(spec["group"])
            or not backend_parts or set(backend_parts) - {"comfy", "blender", "python", "onnx"}
            or len(set(backend_parts)) != len(backend_parts) or type(spec["cacheable"]) != bool):
        raise ValueError("Invalid capability identity, backend or version")
    engines = spec.get("engines", {})
    if "start" in spec:
        entry = spec["start"]
        if (not isinstance(entry, dict) or set(entry) != {"group", "input", "output", "avoid"}
                or entry["group"] not in ("2D", "Sound", "Video", "3D")
                or not all(isinstance(value, str) and value.strip() and value.splitlines() == [value]
                           for value in entry.values())):
            raise ValueError("start needs group (2D, Sound, Video or 3D), input, output and avoid")
    if not isinstance(engines, dict) or any(not IDENT.fullmatch(key) or not isinstance(row, dict)
                                            for key, row in engines.items()):
        raise ValueError("Expected engine facts")
    if "engine_for" in spec:
        target = spec["engine_for"]
        if not IDENT.fullmatch(target) or directory not in {target + "_" + key for key in engines}:
            raise ValueError("Engine plugin name must be KIND_ENGINE with matching facts")
    for field in ("needs", "inputs", "options", "outputs", "resources", "checks", "example"):
        if not isinstance(spec[field], dict):
            raise ValueError(f"{field} must be an object")
    for field in ("summary", "doc", "review"):
        if not isinstance(spec[field], str) or not spec[field].strip():
            raise ValueError(f"Missing {field}")
    if type(spec.get("short_guide", False)) is not bool:
        raise ValueError("short_guide must be boolean")
    if spec.get("short_guide"):
        guide_doc = spec.get("guide_doc")
        if not isinstance(guide_doc, str) or not guide_doc.strip():
            raise ValueError("short_guide requires a separate nonempty guide_doc")
    elif "guide_doc" in spec:
        raise ValueError("guide_doc requires short_guide")
    # The plan warns about untested operations. Limitations describe observed behavior and review coverage.
    for field in ("untested", "limitations"):
        note = spec.get(field, "-")
        if not isinstance(note, str) or not note.strip() or note.splitlines() != [note]:
            raise ValueError(f"{field} must be one line")
    for field in sorted(GUIDE_ONLY):
        lines = spec.get(field, [])
        if not isinstance(lines, list) or any(
                not isinstance(v, str) or not v.strip() or v.splitlines() != [v] for v in lines):
            raise ValueError(f"{field} must be a list of nonempty lines")
    needs = spec["needs"]
    if set(needs) - {"packages", "commands", "nodes", "solid"} or type(needs.get("solid", False)) != bool:
        raise ValueError("Invalid requirements")
    for items in (spec["tests"], spec["models"], *(needs.get(k, []) for k in ("packages", "commands", "nodes"))):
        if not isinstance(items, list) or any(not isinstance(v, str) or not v for v in items):
            raise ValueError("Expected string lists for tests, models and dependencies")
    if not spec["tests"] or spec["example"].keys() & RESERVED:
        raise ValueError("Expected tests and example settings")
    if "model" in spec["options"] and not spec["models"]:
        raise ValueError("Expected a model ID for the model option")
    resources = spec["resources"]
    required_resources = {"vram_mib", "ram_mib", "disk_mib", "seconds"}
    if not (required_resources <= set(resources) <= (required_resources | {"measured_on"})):
        raise ValueError("Invalid resource fields")
    for key in required_resources:
        if resources[key] is not None:
            _option(key, resources[key], {"type": "num", "min": 0})
    if resources.get("measured_on") is not None:
        _device_class_label(resources["measured_on"])
    fields = {**spec["inputs"], **spec["options"]}
    if (RESERVED & fields.keys() or spec["inputs"].keys() & spec["options"].keys()
            or any(not IDENT.fullmatch(k) or type(v.get("required", False)) != bool for k, v in fields.items())):
        raise ValueError("Invalid or duplicate field")
    for name, rule in spec["inputs"].items():
        if (set(rule) - {"types", "required", "many", "help"} or type(rule.get("many", False)) != bool
                or not isinstance(rule["types"], list) or not rule["types"]
                or not all(IDENT.fullmatch(t) for t in rule["types"])):
            raise ValueError(f"Invalid input {name}")
    for name, rule in spec["options"].items():
        if (set(rule) - {"type", "default", "required", "enum", "min", "max", "help",
                               "exclusive_min", "exclusive_max", "unit", "layout", "example"}
                or _option_types(rule.get("type")) is None or rule.get("required", False) == ("default" in rule)):
            raise ValueError(f"{name} requires a type and either required or default")
        for bound in ("min", "max"):
            if bound in rule:
                if rule["type"] not in ("int", "num"):
                    raise ValueError(f"Non-numeric option {name} cannot have bounds")
                _option(name, rule[bound], {"type": "num"})
        for bound in ("min", "max"):
            exclusive = "exclusive_" + bound
            if exclusive in rule and (type(rule[exclusive]) is not bool or bound not in rule):
                raise ValueError(f"Invalid {exclusive} for {name}")
        if "layout" in rule and (rule["type"] != "list" or not isinstance(rule["layout"], list)
                                 or not rule["layout"] or not all(isinstance(x, str) for x in rule["layout"])):
            raise ValueError(f"Invalid numeric layout for {name}")
        if "unit" in rule and (not isinstance(rule["unit"], str)
                               or (rule["type"] not in ("num", "int") and "layout" not in rule)):
            raise ValueError(f"Only numbers and numeric tuples have an outer unit ({name})")
        if "example" in rule:
            _option(name, rule["example"], rule)
        if rule.get("min", -math.inf) > rule.get("max", math.inf):
            raise ValueError(f"Invalid bounds for {name}")
        if rule.get("default") is not None:
            _option(name, rule["default"], rule)
        if "enum" in rule:
            if not isinstance(rule["enum"], list) or not rule["enum"]:
                raise ValueError(f"Invalid enum for {name}")
            for item in rule["enum"]:
                _option(name, item, rule)
    if spec["primary"] not in spec["outputs"]:
        raise ValueError("Missing primary output")
    for leaf, rule in spec["outputs"].items():
        if (not safe_leaf(leaf) or not IDENT.fullmatch(rule["type"]) or type(rule["deliver"]) != bool
                or set(rule) != {"type", "deliver"}):
            raise ValueError(f"Invalid output {leaf}")
    for name, check in spec["checks"].items():
        if name in DEFAULTS or not IDENT.fullmatch(name) or (check != {"structural": True} and
                (set(check) != {"op", "option"} or check["op"] not in ("<=", ">=", "==")
                 or spec["options"][check["option"]]["type"] not in ("int", "num")
                 or spec["options"][check["option"]].get("default", False) is not None)):
            raise ValueError(f"Invalid check {name}")


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate manifest field")
    return data


def discover(base=BASE):
    base = Path(base).absolute()
    plugins, errors = {}, {}
    for path in sorted(base.glob("*/manifest.json")):
        try:
            contained(base, path)
            spec = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
            json.dumps(spec, allow_nan=False)
            _validate(spec, path.parent.name)
            if spec["kind"] in plugins:
                raise ValueError("Duplicate kind")
            plugins[spec["kind"]] = spec
        except (ValueError, OSError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            errors[path.parent.name] = str(exc)
    declared = {(kind, name): row for kind, spec in plugins.items()
                for name, row in spec.get("engines", {}).items()}
    for kind, spec in tuple(plugins.items()):
        try:
            engines = spec.get("engines", {})
            for name, row in engines.items():
                if "same_as" in row:
                    source = row["same_as"]
                    shared = declared.get((source, name)) if isinstance(source, str) else None
                    if len(row) != 1 or shared is None or "same_as" in shared:
                        raise ValueError(f"Unknown or indirect source for shared engine {name}")
                    engines[name] = deepcopy(shared)
            default = spec["options"].get("engine", {}).get("default")
            if spec["resources"]["vram_mib"] is None and isinstance(default, str):
                engine = engines.get(default, {})
                need = engine.get("vram_mib", engine.get("vram_mib_est"))
                if need is not None:
                    _option("vram_mib", need, {"type": "num", "min": 0})
                    spec["resources"]["vram_mib"] = need
        except ValueError as exc:
            errors[kind] = str(exc)
            del plugins[kind]
    return plugins, errors


PLUGINS, ERRORS = discover()


def select_engine(step):
    """Expand an explicit engine of a legacy step before binding its model profile."""
    kind = step.get("kind")
    if kind in PLUGINS or not isinstance(step.get("engine"), str):
        return
    base = "sfx" if kind == "audio" and step["engine"] == "moss" else kind
    name = base + "_" + step["engine"]
    if PLUGINS.get(name, {}).get("engine_for") == base:
        if kind == "audio":
            if step.get("mode", "sfx") != "sfx":
                raise ValueError("MOSS supports mode sfx only")
            step.pop("mode", None)
        step["kind"] = name


def fields(spec):
    return {**spec["inputs"], **spec["options"]}


def check_collisions(legacy):
    for name in PLUGINS.keys() & set(legacy):
        ERRORS[name] = "Capability collides with a legacy kind or goal"


def run_module(kind):
    return import_module(f"capabilities.{kind}.run")


@lru_cache(maxsize=None)
def hook(kind, name):
    if kind in PLUGINS and (BASE / kind / "plan.py").is_file():
        return getattr(import_module(f"capabilities.{kind}.plan"), name, None)


class CPUFill(dict):
    """Validated fill that cannot draw. Keep the choice out of job JSON and recompute it on each validation."""


class FillResume(dict):
    """Plan-only model selection for a fill whose proposal is produced in the same job."""

    def __init__(self, values, generator, budget, pending_model, *, remaining=None):
        super().__init__(values)
        self.generator = generator
        self.budget = budget
        self.pending_model = pending_model
        self.remaining = remaining


def normalize(step):
    options = PLUGINS[step["kind"]]["options"]
    defaults = {k: v["default"] for k, v in options.items() if v.get("default") is not None}
    values = {**defaults, **step}
    if isinstance(step, FillResume):
        return FillResume(values, step.generator, step.budget, step.pending_model, remaining=step.remaining)
    return CPUFill(values) if isinstance(step, CPUFill) else values


def validate(step):
    spec = PLUGINS[step["kind"]]
    for name, rule in spec["options"].items():
        if name in step:
            try:
                _option(name, step[name], rule)
            except ValueError as error:
                explain = hook(step["kind"], "option_error")
                if explain and (message := explain(name, step[name])):
                    raise ValueError(message) from error
                from route_fields import field
                hint = field(step["kind"], name, detail(spec))
                if hint == rule["type"]:
                    raise
                raise ValueError(f"{error}. Use {hint}.") from error
    try:
        shapes.validate(step, hook(step["kind"], "NESTED") or {})
    except ValueError as error:
        name = re.split(r"[.\[ ]", str(error), maxsplit=1)[0]
        from route_fields import field
        hint = field(step["kind"], name, detail(spec))
        raise ValueError(f"{error}. Use {hint} for {name}.") from error
    custom = hook(step["kind"], "validate")
    if custom:
        custom(normalize(step))


def inputs(step):
    """Expose mutable path locations, including list entries, with their input role."""
    for name, rule in PLUGINS[step["kind"]]["inputs"].items():
        if name not in step:
            continue
        if rule.get("many"):
            values = step[name]
            if not isinstance(values, list) or not values:
                raise ValueError(f"{name} expects a nonempty list")
            for index in range(len(values)):
                yield values, index, name
        else:
            yield step, name, name
    if extra := hook(step["kind"], "inputs"):
        yield from extra(step)


def primary(step):
    kind = step["kind"]
    spec = PLUGINS[kind]
    choose = hook(kind, "primary")
    leaf = choose(normalize(step)) if choose else spec["primary"]
    if not safe_leaf(leaf):
        raise ValueError("Unsafe primary output path")
    return leaf


def outputs(step, *, resolve=None):
    kind = step["kind"]
    spec = PLUGINS[kind]
    norm = normalize(step)
    result = dict(spec["outputs"])
    if refine := hook(kind, "outputs"):
        for leaf, rule in refine(norm).items():
            if rule is None:
                result.pop(leaf, None)
            else:
                result[leaf] = rule
    if resolve is not None and (from_inputs := hook(kind, "outputs_from_inputs")):
        for leaf, rule in from_inputs(norm, resolve).items():
            if rule is None:
                result.pop(leaf, None)
            else:
                result[leaf] = rule
    if not all(safe_leaf(path) for path in result):
        raise ValueError("Unsafe output path")
    main = primary(step)
    if main not in result:
        raise ValueError(f"Primary output {main} missing from declared outputs for {kind}")
    return result


def needs(step):
    if isinstance(step, CPUFill):
        return {**PLUGINS[step["kind"]]["needs"], "group": "cpu", "nodes": []}
    spec = PLUGINS[step["kind"]]
    primary_backend = spec["backend"].split("+")[0]
    group = {"python": "cpu", "blender": "blender", "onnx": "onnx"}.get(primary_backend)
    if primary_backend == "comfy":
        group = "comfy/" + (spec["models"][0] if spec["models"] else step["kind"])
    refine = hook(step["kind"], "needs")
    return {"group": group, **spec["needs"], **(refine(normalize(step)) if refine else {})}


def _offered_types(kind, types, *, for_guide=False, hidden=None):
    if for_guide:
        return list(types)
    if hidden is None:
        hidden = held.names()
    return held.offered(types, hidden) or list(types)


def compact(spec, *, hidden=None):
    hidden = held.names() if hidden is None else hidden
    result = {}
    for name, rule in fields(spec).items():
        if "types" in rule:
            label = "|".join(_offered_types(spec["kind"], rule["types"], hidden=hidden)) + ("[]" if rule.get("many") else "")
        else:
            label = rule["type"]
            default = rule.get("default")
            if default is not None:
                label += "=" + (default if isinstance(default, str) else json.dumps(default, separators=(",", ":")))
        result[name] = label
    return {"required": [k for k, v in fields(spec).items() if v.get("required")],
            "fields": list(result), "types": result,
            **{k: spec[k] for k in ("limitations", "untested", "engines") if k in spec}}


def copy_defaults(value):
    if isinstance(value, dict):
        return {k: copy_defaults(v) for k, v in value.items()}
    if isinstance(value, list):
        return [copy_defaults(v) for v in value]
    return value


def detail(spec, full=False, *, hidden=None):
    """Import only the requested planner, never the renderer."""
    kind = spec["kind"]
    hidden = held.names() if hidden is None else hidden
    info = ({k: v for k, v in spec.items() if k not in GUIDE_ONLY | {"short_guide", "guide_doc"}}
            if full else compact(spec, hidden=hidden))
    if full and "inputs" in info:
        info["inputs"] = {
            name: {**rule, "types": _offered_types(kind, rule["types"], hidden=hidden)}
            for name, rule in info["inputs"].items()
        }
    nested = hook(kind, "NESTED") or {}
    if nested:
        info["nested"] = shapes.describe(nested)
    if conditions := hook(kind, "CONDITIONS"):
        info["conditions"] = conditions
    hints = hook(kind, "FIELD_HINTS")
    if dynamic_hints := hook(kind, "field_hints"):
        hints = {**(hints or {}), **dynamic_hints()}
    if hints:
        info["field_hints"] = dict(hints)
    if defaults := hook(kind, "DEFAULTS"):
        info["defaults"] = copy_defaults(defaults)
    if prompt_facts := hook(kind, "PROMPT_FACTS"):
        info["prompt_facts"] = dict(prompt_facts)
    if deprecated := hook(kind, "DEPRECATED"):
        info["deprecated"] = dict(deprecated)
    if extra := hook(kind, "engines"):
        # Engines other modules register at run time, listed beside the manifest's table.
        info["engines"] = {**spec.get("engines", {}), **extra()}
    if modes := hook(kind, "modes"):
        info["modes"] = modes()
    if not full:
        for name, rule in spec["options"].items():
            if rule["type"] in ("list", "object") and name not in nested and rule.get("help"):
                info.setdefault("help", {})[name] = rule["help"]
    guide_path = guide(kind)
    if (Path(code_root) / guide_path).is_file():
        info["guide"] = guide_path
    return info


def guide(kind):
    return (BASE / kind / "README.md").relative_to(code_root).as_posix()


def _guide_table(headers, rows):
    def row(cells):
        cells = [str(cell).replace("|", r"\|").replace("\n", "<br>") for cell in cells]
        return "| " + " | ".join(cells) + " |"
    return [row(headers), row(["---"] * len(headers)), *(row(cells) for cells in rows), ""]


def _guide_value(value):
    literal = json.dumps(value, ensure_ascii=False)
    fence = "`" * (max((len(run) for run in re.findall(r"`+", literal)), default=0) + 1)
    return f"{fence}{literal}{fence}"


def _option_row(name, rule, *, kind=None):
    if "types" in rule:
        listed = _offered_types(kind, rule["types"], for_guide=True) if kind else rule["types"]
        accepts = " or ".join(f"`{t}`" for t in listed)
        if rule.get("many"):
            accepts = f"list of {accepts}"
    else:
        accepts = f"`{rule['type']}`"
        if choices := rule.get("enum"):
            accepts += " · " + ", ".join(_guide_value(v) for v in choices)
        elif "min" in rule and "max" in rule:
            if rule.get("exclusive_min") or rule.get("exclusive_max"):
                lo = ">" if rule.get("exclusive_min") else "≥"
                hi = "<" if rule.get("exclusive_max") else "≤"
                accepts += f" · {lo} {rule['min']}, {hi} {rule['max']}"
            else:
                accepts += f" · {rule['min']} to {rule['max']}"
        elif "min" in rule:
            accepts += f" · {'above' if rule.get('exclusive_min') else 'at least'} {rule['min']}"
        elif "max" in rule:
            accepts += f" · {'below' if rule.get('exclusive_max') else 'at most'} {rule['max']}"
    default = "Required" if rule.get("required") else _guide_value(rule["default"]) if "default" in rule else "Optional"
    return f"`{name}`", accepts, default, rule.get("help", "")


def markdown(spec):
    kind = spec["kind"]
    short = spec.get("short_guide", False)
    lines = [f"# {kind}", "", spec["summary"], "",
             *([spec["limitations"], ""] if "limitations" in spec else []),
             *([f"**Untested:** {spec['untested']}", ""] if "untested" in spec else []),
             spec["guide_doc"] if short else spec["doc"], ""]
    if short:
        lines.extend(["## Review", "", spec["review"], "",
                      f"Run `./art describe {kind} --full` for fields, defaults, outputs and requirements.", ""])
        if issues := spec.get("issues"):
            lines.extend(["## Known issues", "", *(f"- {line}" for line in issues), ""])
        return "\n".join(lines)
    example = json.dumps({"goal": kind, **spec["example"]}, ensure_ascii=False)
    binding = ()
    if re.search(r'"\$[A-Za-z][A-Za-z0-9_]*"(?=\s*[,}\]])', example):
        binding = ("Bind each `$name` slot with `./art plan BRIEF --inputs '{\"name\":\"relative/path\"}'`, using the slot name without `$` and a path relative to the checkout.", "")
    lines.extend(["## Example brief", "", "```json", example, "```", "", *binding,
                  "## Options", "", f"See `./art describe {kind} --full` for the full contract.", ""])
    if fields := {**spec["inputs"], **spec["options"]}:
        lines.extend(_guide_table(("Field", "Accepts", "Default or requirement", "Notes"),
                                  (_option_row(name, rule, kind=kind) for name, rule in fields.items())))
    lines.extend(["## Outputs", "", f"Primary file `{spec['primary']}` via `{spec['backend']}`.", ""])
    lines.extend(_guide_table(("File", "Type", "Bundle eligible"),
                              ((f"`{name}`", f"`{rule['type']}`", "Yes" if rule["deliver"] else "No")
                               for name, rule in spec["outputs"].items())))
    if checks := spec["checks"]:
        lines.extend(["## Checks", ""])
        lines.extend(_guide_table(("Check", "Requirement"),
                                  ((f"`{name}`", "Structural" if rule.get("structural") else f"{rule['op']} `{rule['option']}`")
                                   for name, rule in checks.items())))
    if needs := spec["needs"]:
        lines.extend(["## Requirements", ""])
        lines.extend(_guide_table(("Requirement", "Value"),
                                  ((key.capitalize(), ", ".join(f"`{item}`" for item in values)
                                    if isinstance(values, list) else "Yes" if values else "No")
                                   for key, values in needs.items())))
    resources = spec["resources"]
    lines.extend(["## Resource estimates", ""])
    lines.extend(_guide_table(("VRAM (MiB)", "RAM (MiB)", "Disk (MiB)", "Seconds"),
                              [tuple(resources[k] if resources[k] is not None else "Unknown"
                                     for k in ("vram_mib", "ram_mib", "disk_mib", "seconds"))]))
    if device := resources.get("measured_on"):
        lines.extend(["Measured on the following device classes.", ""])
        lines.extend(_guide_table(("Vendor", "Type", "VRAM (GiB)", "Architecture", "Shared memory"),
                                  ((*[row[k] if row[k] is not None else "Unknown"
                                      for k in ("vendor", "type", "vram_gib", "arch")],
                                    "Yes" if row["shared_memory"] else "No")
                                   for row in (device if isinstance(device, list) else [device]))))
    if spec["models"]:
        lines.extend(["Models " + ", ".join(spec["models"]), ""])
    lines.extend(["## Review", "", spec["review"], "",
                  f"Use `./art describe {kind} --full` for integrity overrides.", ""])
    if spec.get("results"):
        lines.extend(["## Results", ""] + [f"- {line}" for line in spec["results"]] + [""])
    if spec.get("issues"):
        lines.extend(["## Known issues", ""] + [f"- {line}" for line in spec["issues"]] + [""])
    return "\n".join(lines)


def write_guide(kind):
    path = contained(code_root, guide(kind))
    path.write_text(markdown(PLUGINS[kind]), encoding="utf-8", newline="\n")
    return guide(kind)


def has_tests():
    """A project exported for a caller has no developer tests. A checkout with the folder must have every named file."""
    return (Path(code_root) / "eval").is_dir()


def audit(spec, models):
    kind = spec["kind"]
    if set(spec["models"]) - set(models):
        raise ValueError("Unknown model ID")
    for path in spec["tests"]:
        if not safe_leaf(path) or not path.startswith("eval/") or has_tests() and not contained(code_root, path).is_file():
            raise ValueError(f"Missing test {path}")
    if contained(code_root, guide(kind)).read_text(encoding="utf-8") != markdown(spec):
        raise ValueError(f"Stale guide. Run tools/dev/art-dev docs {kind} --write")
    module = ast.parse(contained(BASE, f"{kind}/run.py").read_text(encoding="utf-8"))
    functions = {node.name for node in module.body if isinstance(node, ast.FunctionDef)}
    required = {"run"}
    if spec["checks"]:
        required.add("measure")
    if "25d.json" in spec["outputs"]:
        required.add("asset")
    if required - functions:
        raise ValueError(f"Missing hooks {sorted(required - functions)}")
    if problems := doc_rules.check(Path(code_root), BASE / kind, spec["doc"]):
        raise ValueError("\n".join(problems))

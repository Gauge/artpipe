"""Read user manifests and invoke explicitly selected extension programs."""

from dataclasses import dataclass
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import subprocess
import re

import art_config
from paths import contained

SCHEMAS = {"graphs": "graph", "adapters": "adapter", "checks": "check"}
SCALARS = {"text": str, "integer": int, "number": (int, float), "boolean": bool}
MEDIA = {"image", "audio", "glb", "video", "file"}
ANALYSE = {"image", "ref"}
COMPARE = {"min": operator.ge, "max": operator.le, "eq": operator.eq}


def component_row(record):
    path, digest, size = (record[key] for key in ("path", "sha256", "bytes"))
    if (not isinstance(path, str) or not path.startswith(("models/", "comfyui/models/"))
            or not path.endswith(".safetensors") or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or type(size) is not int or size <= 0 or not art_config.NAME.fullmatch(record["group"])):
        raise ValueError("expected group, model path, safetensors digest and byte count")
    if any(part in ("", ".", "..") for part in path.split("/")) or any(c in path for c in ("\\", ":", "\0")):
        raise ValueError("unsafe component path")
    source = art_config._p_url(record["source"]["url"])
    license = record["terms"]["license"]
    if not isinstance(license, str) or not license.strip():
        raise ValueError("component needs a licence")
    return {"path": path, "sha256": digest, "bytes": size, "group": record["group"], "source": source,
            "license": license, "install_id": record["id"], "origin": "user",
            "record_sha256": hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()}


def _object(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON field")
    return data


def _json(raw):
    result = json.loads(raw, object_pairs_hook=_object)
    json.dumps(result, allow_nan=False)
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    return result


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def _names(value):
    return (isinstance(value, list) and all(isinstance(n, str) and n for n in value)
            and len(set(value)) == len(value))


def directory(cfg):
    return art_config.extensions_dir(cfg.home, {}, cfg.values)


@dataclass
class Extension:
    group: str
    name: str
    manifest: dict
    path: Path
    sha256: str
    graph: dict | None = None

    def record(self):
        return {"schema": self.manifest["schema"], "name": self.name, "sha256": self.sha256}


def load(group, name, cfg=None):
    cfg = cfg or art_config.load()
    kind = SCHEMAS[group]
    key = f"{group}.{name}"
    try:
        if not isinstance(name, str) or not art_config.NAME.fullmatch(name):
            raise ValueError("invalid extension name")
        base = directory(cfg)
        category = contained(base, group)
        folder = contained(category, name)
        path = contained(folder, "manifest.json")
        raw = path.read_bytes()
        data = _json(raw)
        if data.get("schema") != f"artpipe.{kind}/1":
            raise ValueError(f"expected schema artpipe.{kind}/1")
        if data.get("name", name) != name:
            raise ValueError("name must match the directory")
        asset = data.get("graph" if group == "graphs" else "executable")
        if not isinstance(asset, str) or not asset or Path(asset).is_absolute():
            raise ValueError("expected an extension-relative graph or executable path")
        payload = contained(folder, asset)
        if not payload.is_file():
            raise ValueError("graph or executable must be a regular file")
        if group == "graphs":
            graph = _graph(data, payload)
        else:
            graph = None
            if not os.access(payload, os.X_OK):
                raise ValueError("executable must have execute permission")
            timeout = data.get("timeout", 30)
            if not numeric(timeout) or timeout <= 0:
                raise ValueError("timeout must be positive seconds")
            (_adapter if group == "adapters" else _check)(data)
        digest = hashlib.sha256(raw + b"\0" + payload.read_bytes()).hexdigest()
        return Extension(group, name, data, payload, digest, graph)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise art_config.ConfigProblem(f"{kind}_invalid", key, f"{key}: {exc}",
                                       f"fix {key}/manifest.json in the extensions directory") from exc


def _graph(data, payload):
    import supplied_graph as sg

    graph = sg.load(payload)
    if not isinstance(data.get("block"), str) or not art_config.NAME.fullmatch(data["block"]):
        raise ValueError("block must name a step kind")
    for key in ("models", "nodes"):
        if not _names(data.get(key)):
            raise ValueError(f"{key} must be a list of unique names")
    if set(data["nodes"]) != {node["class_type"] for node in graph.values()}:
        raise ValueError("nodes must match the classes used in the graph")
    inputs = data.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("inputs must be an object")
    dummy = {}
    targets = set()
    for name, rule in inputs.items():
        if (not art_config.NAME.fullmatch(name) or not isinstance(rule, dict)
                or set(rule) != {"node", "field", "type"}
                or name in {"goal", "kind", "id", "variants", "engine", "integrity", "health"}):
            raise ValueError("each input needs a name, node, field and type")
        node, field, kind = rule["node"], rule["field"], rule["type"]
        if (not isinstance(node, str) or not isinstance(field, str) or node not in graph
                or field not in graph[node]["inputs"] or (node, field) in targets
                or field == "filename_prefix"):
            raise ValueError(f"input {name} must bind a unique existing node field")
        targets.add((node, field))
        media = sg.FILE_FIELDS.get((graph[node]["class_type"], field))
        original = graph[node]["inputs"][field]
        if isinstance(original, str) and original.lower().endswith(sg.MODEL_EXT):
            raise ValueError(f"input {name} cannot override a weight path")
        if name == "seed" and (kind != "integer" or field not in sg.SEED_FIELDS):
            raise ValueError("seed must bind to an integer seed field")
        if media is not None and kind == media:
            dummy[name] = "input"
        elif media is None and kind in SCALARS and not isinstance(graph[node]["inputs"][field], list):
            dummy[name] = {"text": "", "integer": 0, "number": 0, "boolean": False}[kind]
        else:
            raise ValueError(f"input {name} has an incompatible type")
    if any((node, field) not in targets for node, spec in graph.items()
           for field in spec["inputs"] if (spec["class_type"], field) in sg.FILE_FIELDS):
        raise ValueError("declare every loader file as an input")
    if any(field.endswith("seed") and type(val) is not int
           for spec in graph.values() for field, val in spec["inputs"].items() if field in sg.SEED_FIELDS):
        raise ValueError("seed fields must contain pinned integers")
    sg.validate_bindings(graph, graph_fields(data, dummy))
    return graph


def graph_fields(data, values):
    inputs = data["inputs"]
    if not isinstance(values, dict) or values.keys() != inputs.keys():
        raise ValueError(f"graph inputs must be {sorted(inputs)}")
    files, fields = [], {}
    for name, rule in inputs.items():
        value, kind = values[name], rule["type"]
        if kind in SCALARS:
            if not (numeric(value) if kind == "number" else type(value) is SCALARS[kind]):
                raise ValueError(f"graph input {name} expects {kind}")
        else:
            if not isinstance(value, str) or not value:
                raise ValueError(f"graph input {name} expects a {kind} path")
            files.append(value)
            value = {"file": len(files) - 1}
        fields[f"{rule['node']}.{rule['field']}"] = value
    if not isinstance(data.get("outputs"), dict):
        raise ValueError("outputs must map file leaves to nodes")
    result = {"set": fields, "save": data["outputs"]}
    if files:
        result["files"] = files
    return result


def verify_graph_models(ext, locks, graph=None):
    import model_registry
    import supplied_graph as sg

    registry = model_registry.Registry(locks)
    rows, issues = sg.pinned(sg.models(graph if graph is not None else ext.graph), locks)
    declared = [{row["path"] for row in registry.resolve(name)["components"]}
                for name in ext.manifest["models"]]
    used = {row["path"] for row in rows}
    if issues or any(not used.intersection(group) for group in declared) or used - set().union(*declared):
        raise ValueError("graph models must declare the record IDs of its pinned weights")


def lower_graph(step):
    engine = step.get("engine")
    if not isinstance(engine, str) or not engine.startswith("graph:"):
        return step
    ext = load("graphs", engine[6:])
    block = step["kind"]
    if ext.manifest["block"] != block:
        raise ValueError(f"{engine} declares block {ext.manifest['block']}, not {block}")
    common = {"id", "kind", "seed", "integrity", "health"}
    values = {k: v for k, v in step.items() if k not in common | {"engine"}}
    if "seed" in ext.manifest["inputs"]:
        values["seed"] = step["seed"]
    return {**{k: v for k, v in step.items() if k in common}, "kind": "comfygraph",
            "named_graph": ext.record(), **graph_fields(ext.manifest, values)}


def step_graph(step):
    identity = step["named_graph"]
    ext = load("graphs", identity.get("name"))
    if ext.record() != identity:
        raise ValueError(f"graph:{ext.name} changed since planning; create a new plan")
    values = {}
    for name, rule in ext.manifest["inputs"].items():
        value = step.get("set", {}).get(f"{rule['node']}.{rule['field']}")
        if name == "seed":
            value = step["seed"]
        if rule["type"] not in SCALARS:
            files = step.get("files", ())
            if (not isinstance(value, dict) or type(value.get("file")) is not int
                    or not 0 <= value["file"] < len(files)):
                raise ValueError(f"graph input {name} needs a file binding")
            value = files[value["file"]]
        values[name] = value
    expected = graph_fields(ext.manifest, values)
    if any(step.get(k) != expected.get(k) for k in ("set", "save", "files")):
        raise ValueError(f"graph:{ext.name} bindings must match its manifest")
    return ext


def _adapter(data):
    roles = data.get("roles")
    if not _names(roles) or not roles or set(roles) - {"describe", "vision", "judge", "generate"}:
        raise ValueError("roles must list supported adapter roles")
    blocks = data.get("blocks")
    if not isinstance(blocks, dict) or not blocks:
        raise ValueError("blocks must declare capability rows")
    for name, row in blocks.items():
        if (not art_config.NAME.fullmatch(name) or not isinstance(row, dict)
                or row.get("support") not in ("native", "emulated", "unsupported")
                or (row["support"] == "emulated" and not isinstance(row.get("method"), str))):
            raise ValueError("each block needs native, emulated (with method), or unsupported support")


def _check(data):
    if not isinstance(data.get("measure"), str) or not data["measure"]:
        raise ValueError("measure must describe the measurement")
    if not _names(data.get("inputs")) or "image" not in data["inputs"] or set(data["inputs"]) - ANALYSE:
        raise ValueError("inputs must list image and optionally ref")
    if not isinstance(data.get("cost"), dict) or any(not numeric(v) or v < 0 for v in data["cost"].values()):
        raise ValueError("cost must map units to nonnegative values")
    limit = data.get("limits")
    if not isinstance(limit, dict) or len(limit) != 1 or any(k not in COMPARE or not numeric(v) for k, v in limit.items()):
        raise ValueError("limits must declare one numeric min, max or eq")


def inventory(group, cfg=None):
    cfg = cfg or art_config.load()
    found, problems = {}, []
    try:
        folder = contained(directory(cfg), group)
    except ValueError as exc:
        return {}, [{"code": "extension_invalid", "key": group, "fact": str(exc), "fix": "fix the extension directory"}]
    for path in sorted(folder.glob("*/manifest.json")):
        try:
            ext = load(group, path.parent.name, cfg)
            if group == "graphs":
                import model_registry
                verify_graph_models(ext, model_registry.load_locks())
            found[path.parent.name] = ext
        except art_config.ConfigProblem as exc:
            problems.append(exc.as_dict())
        except (ValueError, OSError, KeyError) as exc:
            problems.append({"code": "graph_invalid", "key": f"graphs.{path.parent.name}",
                             "fact": str(exc), "fix": "fix the graph model declarations"})
    return found, problems


def invoke(ext, request, *, cfg, endpoint=None, output_dir=None, timeout=None):
    kind = SCHEMAS[ext.group]
    key = ""
    if endpoint is not None:
        art_config.require_terms(endpoint)
        key = art_config.read_key(endpoint)
        request = {**request, "endpoint": {k: endpoint[k] for k in ("url", "model") if k in endpoint},
                   "key": key}
    request = {**request, "schema": f"artpipe.{kind}/1"}
    if output_dir is not None:
        request["output_dir"] = str(output_dir)
    # The executable is user code. Supply the request key only on stdin, and
    # never forward executable output or stderr on failures.
    env = art_config.scrub_env({k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT")
                               if k in os.environ}, cfg)
    limit = timeout if timeout is not None else ext.manifest.get("timeout", 30)
    try:
        proc = subprocess.run([str(ext.path)], input=json.dumps(request, allow_nan=False), text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                              cwd=output_dir or ext.path.parent, timeout=limit, check=True)
        reply = _json(proc.stdout)
        if key and _contains_key(reply, key):
            raise invalid_reply(ext, "reply contained the endpoint key")
        return reply
    except subprocess.TimeoutExpired:
        fact = f"timed out after {limit:g} seconds"
    except subprocess.CalledProcessError as exc:
        fact = f"exited with status {exc.returncode}"
    except OSError:
        fact = "could not start the executable"
    except (ValueError, TypeError):
        fact = "expected one finite JSON object on stdout"
    raise invalid_reply(ext, fact)


def _contains_key(value, key):
    if isinstance(value, dict):
        return any(_contains_key(k, key) or _contains_key(v, key) for k, v in value.items())
    if isinstance(value, list):
        return any(_contains_key(v, key) for v in value)
    return isinstance(value, str) and (value == key or len(key) >= 8 and key in value)


def invalid_reply(ext, fact):
    kind = SCHEMAS[ext.group]
    return art_config.ConfigProblem(f"{kind}_invalid", f"{ext.group}.{ext.name}", fact,
                                    f"check the {kind} executable and its reply")


def adapter_for(role, block, cfg, endpoint):
    ext = load("adapters", endpoint["type"][8:], cfg)
    support = ext.manifest["blocks"].get(block, {}).get("support")
    if role not in ext.manifest["roles"] or support not in ("native", "emulated"):
        raise art_config.ConfigProblem("provider_unsupported", f"roles.{role}",
                                       f"{ext.name} does not support {role} for {block}",
                                       "choose an endpoint supporting this operation")
    return ext


def role_config(role, cfg, *, block=None, comfy=False):
    ep = art_config.resolve(role, cfg)
    if comfy and ep["type"] != "comfy":
        raise art_config.ConfigProblem("provider_unsupported", f"roles.{role}",
                                       "this step requires a ComfyUI endpoint",
                                       "choose a ComfyUI endpoint or plan a provider step")
    if block is not None and ep["type"].startswith("adapter:"):
        adapter_for(role, block, cfg, ep)
    art_config.require_terms(ep)
    art_config.read_key(ep)
    return ep


def provider_for(step, cfg):
    ep = role_config("generate", cfg)
    if not ep["type"].startswith("adapter:"):
        raise art_config.ConfigProblem("provider_unsupported", "roles.generate",
                                       "a provider step requires an adapter",
                                       "./art config --set endpoints.NAME.type=adapter:ADAPTER roles.generate=NAME "
                                       "(./art describe extensions lists the adapters)")
    ext = adapter_for("generate", step["block"], cfg, ep)
    pin = {**ext.record(), "endpoint": ep["name"]}
    if step.get("adapter_pin", pin) != pin:
        raise art_config.ConfigProblem("adapter_changed", f"adapters.{ext.name}",
                                       "the provider endpoint or executable changed since planning",
                                       "create a new plan from the original brief")
    return ep, ext, pin


def needs_config(exc, *, step=None):
    row = {"key": exc.key, "code": exc.code, "why": exc.fact, "set": exc.fix}
    if step is not None:
        row["step"] = step
    return row


def job_requirements(steps, cfg):
    import steer

    missing = []
    for step in steps:
        try:
            if step["kind"] == "provider":
                _, _, pin = provider_for(step, cfg)
                step["adapter_pin"] = pin
            elif step["kind"] == "machine_read" and (step.get("layout", "discover") == "discover" or step.get("names")):
                role_config("vision", cfg)
            elif any(name.startswith("comfy/") for name in steer.resources([step])):
                # Retain the local default without probing any service.
                role_config("generate", cfg, comfy=True)
        except art_config.ConfigProblem as exc:
            row = needs_config(exc, step=step["id"])
            if step["kind"] == "machine_read" and exc.code == "role_unset":
                row["set"] = ("For an existing picture endpoint, run ./art config --set roles.vision=NAME. "
                              "For a new OpenAI-compatible picture endpoint, run ./art config --offline --set "
                              "endpoints.NAME.type=openai endpoints.NAME.url=URL endpoints.NAME.model=MODEL roles.vision=NAME. "
                              "Use the endpoint name, service address and model name from your installation.")
            missing.append(row)
    return missing


def measure(ext, image, ref, cfg):
    paths = {"image": image, "ref": ref}
    requested = ext.manifest["inputs"]
    if any(paths[key] is None for key in requested):
        raise ValueError(f"check {ext.name} needs --ref")
    override = cfg.group(f"limits.{ext.name}.")
    limit = override or ext.manifest["limits"]
    if len(limit) != 1 or limit.keys() != ext.manifest["limits"].keys():
        raise ValueError(f"project limits for {ext.name} must override its declared bound")
    bound, threshold = next(iter(limit.items()))
    reply = invoke(ext, {"inputs": {k: str(Path(paths[k]).resolve()) for k in requested},
                         "limit": limit}, cfg=cfg)
    actual = reply.get("value")
    if (not numeric(actual) or type(reply.get("pass")) is not bool or reply.get("limit") != limit
            or reply["pass"] != COMPARE[bound](actual, threshold)):
        raise invalid_reply(ext, "expected consistent pass, numeric value and the supplied limit")
    origin = cfg.origin[f"limits.{ext.name}.{bound}"].split(":", 1)[0] if override else "manifest"
    return {"pass": reply["pass"], "value": actual, "limit": limit, "origin": "user", "advisory": True,
            "validated": False, "limit_origin": origin,
            "extension": ext.record()}

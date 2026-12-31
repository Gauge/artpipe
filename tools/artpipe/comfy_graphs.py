"""No-submit checks against one live node catalog, shared by preflight and run."""

from pathlib import Path
import time
from urllib.parse import quote

import comfy_server as server
import diorama
import model_profiles as profiles
from paths import Store, code_root, runtime_home
import registry
import ways

MODEL_FIELDS = {"ckpt_name", "unet_name", "clip_name", "clip_name1", "clip_name2", "vae_name", "model_name",
                "bg_removal_name", "control_net_name", "lora_name", "clip_vision"}
LORA_LOADERS = ("LoraLoaderModelOnly", "LoraLoader")
STAGED_LORAS = "artpipe"
SCALARS = {"INT": (int,), "FLOAT": (int, float), "BOOLEAN": (bool,), "STRING": (str,), "COLOR": (str,)}


def _preflight_path(value):
    """Resolve saved takes as at execution. Future @step inputs stay symbolic."""
    source = Path(value)
    if any(source.is_relative_to(prefix) for prefix in Store.prefixes):
        return Store(code_root, runtime_home).local(source)
    return source


def build(step):
    """Use production graph builders. Never stage, synthesize controls or render here."""
    if isinstance(step, registry.CPUFill):
        return None
    kind = step["kind"]
    if kind in registry.PLUGINS:
        preview = registry.hook(kind, "preflight")
        if preview:
            return preview(registry.normalize(step))
    if kind == "multiview":
        return None  # The isolated worker owns SDXL. Matte passes validate when submitted.
    if kind == "video":
        from video import graph
        return graph(step, _preflight_path)
    if kind in profiles.AUDIO:
        import acestep
        if acestep.is_ace(step) and acestep.edit_mode(step) != "generate":
            return None
        from sound import audio_graph
        return audio_graph(step)[0]
    if kind == "mesh":
        from spatial import trellis
        # The material graph includes the decode nodes. Check its loader and
        # paint/bake nodes before spending a GPU pass on the raw surface.
        surface = None if step.get("material") == "clay" else Path("surface.glb")
        # TRELLIS reads alpha during preflight. Resolve shared run paths just
        # as execution does, leaving step references for the actual render.
        image = Path(step.get("front") or step["input"])
        if not str(image).startswith("@"):
            image = Store(code_root, runtime_home).local(image)
        return trellis(step, image, surface)
    if kind == "vid2sheet" and step.get("alpha") == "matte":
        step = {"kind": "cutout", "engine": "birefnet", "input": "@frame"}
    elif kind != "tile" and kind not in profiles.FAMILIES or not profiles._families(step):
        return None
    from visual import visual
    return visual(step, None, _preflight_path, lambda graph: graph)


def _input_error(value, spec, graph, nodes, field, cls):
    kind = spec[0]
    options = spec[1] if len(spec) > 1 else {}
    if isinstance(value, list):
        if (len(value) != 2 or type(value[1]) is not int or not isinstance(value[0], str)
                or value[0] not in graph):
            return "type_mismatch", f"Invalid link {value}"
        source = nodes.get(graph[value[0]]["class_type"])
        if source is None:
            return  # The source is already reported as missing.
        outputs = source.get("output", [])
        if not 0 <= value[1] < len(outputs):
            return "type_mismatch", f"No output at {value}"
        actual = outputs[value[1]]
        expected = "COMBO" if isinstance(kind, list) else kind
        if isinstance(actual, str) and isinstance(expected, str):
            have = set(map(str.strip, actual.split(",")))
            need = set(map(str.strip, expected.split(",")))
            # Like ComfyUI's validate_node_input, a match type connects to anything.
            if not {"*", "COMFY_MATCHTYPE_V3"} & (have | need) and have.isdisjoint(need):
                return "type_mismatch", f"{value} supplies {actual}, expected {expected}"
        return
    # LoadImage choices are a snapshot taken before Artpipe stages its inputs.
    if cls in ("LoadImage", "LoadImageMask") and field == "image" and isinstance(value, str):
        return
    if (cls in LORA_LOADERS and field == "lora_name" and isinstance(value, str)
            and (value.startswith(("@", STAGED_LORAS + "/")) or Path(value).is_absolute())):
        return  # A trained output, staged into the LoRA folder like an input image.
    if cls == "LoadAudio" and field == "audio" and isinstance(value, str):
        return  # Supplied graphs stage bound audio files at run time.
    if (cls == "Load3DAdvanced" and field == "model_file"
            and isinstance(value, str) and Path(value).suffix.lower() == ".glb"):
        return  # The conditioned GLB is staged after validation, like an input image.
    if (cls == "Load3DAdvanced" and field == "viewport_state" and kind == "LOAD_3D"
            and value == {}):
        return  # Headless viewport widget. The model comes from model_file.
    choices = kind if isinstance(kind, list) else None
    if kind == "COMBO":
        choices = options.get("options", [])
    elif kind == "COMFY_DYNAMICCOMBO_V3":
        choices = [option["key"] for option in options["options"]]
    if choices is not None:
        if value not in choices:
            cause = "missing_model" if field in MODEL_FIELDS else "invalid_enum"
            return cause, f"{value!r} absent from {cls}.{field}"
    elif kind in SCALARS:
        if type(value) not in SCALARS[kind]:
            return "type_mismatch", f"Expected {kind}, received {type(value).__name__}"
        if kind in ("INT", "FLOAT") and not options.get("min", value) <= value <= options.get("max", value):
            return "out_of_range", f"{value} outside {options.get('min')}..{options.get('max')}"
    elif isinstance(kind, str) and kind.isupper() and kind != "*" and "DYNAMIC" not in kind:
        return "type_mismatch", f"Expected a {kind} link"


def _fields(schema, values, prefix=""):
    for group in ("required", "optional"):
        for name, spec in schema.get(group, {}).items():
            field = prefix + name
            if spec[0] == "COMFY_AUTOGROW_V3":
                template = spec[1]["template"]
                required = template["input"].get("required", {})
                names = template.get("names") or (
                    [f"{template['prefix']}{i}" for i in range(template["max"])]
                    if "prefix" in template else None
                )
                if len(required) == 1 and names is not None:
                    child = next(iter(required.values()))
                    low = template.get("min", 0)
                    for i, sub in enumerate(names):
                        yield f"{field}.{sub}", child, (
                            group == "required" and i < low)
                    continue
            yield field, spec, group == "required"
            if spec[0] == "COMFY_DYNAMICCOMBO_V3":
                for branch in spec[1]["options"]:
                    if branch["key"] == values.get(field):
                        yield from _fields(branch["inputs"], values, field + ".")


def validate_graph(graph, nodes, step):
    errors = []
    for key, node in graph.items():
        cls, values = node["class_type"], node["inputs"]
        where = dict(step=step, node_id=key, class_type=cls)
        if cls not in nodes:
            errors.append(dict(where, cause="missing_node", message=f"{cls} absent from /object_info"))
            continue
        inputs = nodes[cls].get("input", {})
        fields = {}
        for field, spec, required in _fields(inputs, values):
            fields[field] = spec
            if required and field not in values:
                errors.append(dict(where, input=field, cause="missing_input", message=f"{field} required"))
        for field, value in values.items():
            spec = fields.get(field)
            if not spec:
                errors.append(dict(where, input=field, cause="unknown_input", message=f"No input {field}"))
                continue
            error = _input_error(value, spec, graph, nodes, field, cls)
            if error:
                errors.append(dict(where, input=field, cause=error[0], message=error[1]))
    return errors


def load_nodes(graphs, catalog):
    """A full catalog enumerates every model directory, even for unrelated loaders."""
    classes = dict.fromkeys(node["class_type"] for graph in graphs for node in graph.values())
    for cls in classes:
        if cls in catalog:
            continue
        try:
            catalog.update(server.api("/object_info/" + quote(cls, safe="")))
        except server.RouteNotFound:
            # Some servers expose only the complete catalog.
            catalog.update(server.api("/object_info"))
            return


def preflight(steps, *, catalog=None):
    started = time.monotonic()
    inner = [(j, part) for j in steps for part in (diorama.passes(j) if j["kind"] == "diorama" else (j,))]
    graphs = [(j["id"], graph) for j, part in inner if (graph := build(part))]
    errors, offline = [], {}
    if graphs:
        try:
            nodes = {} if catalog is None else catalog
            load_nodes((graph for _, graph in graphs), nodes)
            for step, graph in graphs:
                errors.extend(validate_graph(graph, nodes, step))
            missing = [e for e in errors if e.get("cause") == "missing_node"]
            if missing:
                import comfy_policy
                from supplied_graph import node_request
                known = comfy_policy.catalog(runtime_home / "comfyui")
                for error in missing:
                    error["request"] = node_request(error["class_type"], known)
            required = server.requirements(steps)
            if required:
                for message in server.flag_errors(required, server.api("/system_stats")):
                    errors.append(dict(cause="launch_flags", message=message))
        except (OSError, server.HTTPException, RuntimeError) as exc:
            if isinstance(exc, ConnectionRefusedError):
                offline = server.offline(steps)
            errors.append(dict(cause="timeout" if isinstance(exc, TimeoutError) else "server_down",
                               message=str(exc)))
    result = dict(ok=not errors, graphs=len(graphs), errors=errors[:20],
                  elapsed_ms=round((time.monotonic() - started) * 1000, 1))
    if errors:
        result.update({"error": "ComfyUI preflight failed", "error_count": len(errors), **offline})
        if offline and (named := [ways.message(j, offline["error"])
                                  for j in steps if j["kind"] == "diorama" and diorama.paints(j)]):
            result["error"] = " ".join(named)
    return result


def fresh_text(graph, nonce):
    """Change Comfy's ancestor cache key while retaining the exact text sent to CLIP."""
    for key, node in list(graph.items()):
        text = node["inputs"].get("text")
        if node["class_type"] == "CLIPTextEncode" and isinstance(text, str):
            link = "regress_" + key
            if link in graph:
                raise ValueError("Duplicate regression node")
            graph[link] = {"class_type": "StringSubstring",
                           "inputs": {"string": text + nonce, "start": 0, "end": len(text)}}
            node["inputs"]["text"] = [link, 0]

"""Bind, check and record a supplied ComfyUI API-format graph.

Shared by the comfygraph capability (shared server through the broker) and the trial-node
sandbox lane. Nothing here submits prompts, installs nodes or downloads weights.
"""
import hashlib
import json
from pathlib import Path
import re

MODEL_EXT = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft", ".onnx", ".pkl")
PRIMARY_MODEL_FOLDERS = ("diffusion_models", "checkpoints", "unet")
AUXILIARY_MODEL_FOLDERS = (
    "text_encoders", "clip", "vae", "loras", "controlnet", "clip_vision", "ipadapter", "model_patches",
)
FILE_FIELDS = {("LoadImage", "image"): "image", ("LoadImageMask", "image"): "image",
               ("Load3DAdvanced", "model_file"): "glb", ("LoadAudio", "audio"): "audio"}
RASTER = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO = {".wav", ".flac", ".mp3", ".ogg"}
SAVE_SUFFIX = {"SaveImage": {".png"}, "SaveAnimatedPNG": {".png"}, "SaveAnimatedWEBP": {".webp"},
               "SaveAudio": {".flac"}, "SaveAudioMP3": {".mp3"}, "SaveAudioOpus": {".opus"},
               "SaveGLB": {".glb"}, "SaveWEBM": {".webm"}, "SaveVideo": {".mp4", ".webm"}}
SEED_FIELDS = ("seed", "noise_seed")
NODE_ID = re.compile(r"[A-Za-z0-9_:.-]{1,64}")


def load(path, *, max_bytes=None):
    """Accept only ComfyUI's API format: {id: {class_type, inputs}}. UI workflows are rejected."""
    p = Path(path)
    if max_bytes is None:
        text = p.read_text(encoding="utf-8-sig")
    else:
        with p.open("rb") as fh:
            if p.stat().st_size > max_bytes or len(raw := fh.read(max_bytes + 1)) > max_bytes:
                raise ValueError(f"Graph {p.name} exceeds {max_bytes} byte limit")
        text = raw.decode("utf-8-sig")
    return check(json.loads(text))


def check(graph):
    if not isinstance(graph, dict) or not graph:
        raise ValueError("Expected a ComfyUI API graph object")
    if "nodes" in graph and "links" in graph:
        raise ValueError("This is a UI workflow. Export it with 'Save (API)' in ComfyUI")
    for key, node in graph.items():
        if not NODE_ID.fullmatch(str(key)) or not isinstance(node, dict):
            raise ValueError(f"Invalid node id {key!r}")
        if not isinstance(node.get("class_type"), str) or not isinstance(node.get("inputs"), dict):
            raise ValueError(f"Node {key} needs class_type and inputs")
        for field, value in node["inputs"].items():
            if isinstance(value, list) and (len(value) != 2 or str(value[0]) not in graph
                                            or type(value[1]) is not int):
                raise ValueError(f"Node {key}.{field} links to a missing node")
    return graph


def digest(graph):
    return hashlib.sha256(json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _target(graph, key):
    node, sep, field = key.partition(".")
    if not sep or node not in graph or not field:
        raise ValueError(f"set key {key} must be NODE.INPUT for an existing node")
    return node, field


def validate_bindings(graph, step):
    """Check set and save against the graph before any server is involved."""
    files = step.get("files") or []
    for key, value in (step.get("set") or {}).items():
        node, field = _target(graph, key)
        if isinstance(value, dict):
            if set(value) != {"file"} or type(value["file"]) is not int or not 0 <= value["file"] < len(files):
                raise ValueError(f"set {key} expects {{\"file\": INDEX}} within files")
            cls = graph[node]["class_type"]
            if (cls, field) not in FILE_FIELDS:
                raise ValueError(f"set {key}: files bind to {sorted(f'{c}.{f}' for c, f in FILE_FIELDS)}")
        elif not isinstance(value, (str, int, float, bool)) or value is None:
            raise ValueError(f"set {key} expects a scalar or a file binding")
    save = step.get("save") or {}
    if not save:
        raise ValueError("save maps at least one output file to a node id")
    seen = set()
    for leaf, node in save.items():
        node = str(node)
        if node not in graph:
            raise ValueError(f"save {leaf}: no node {node}")
        if node in seen:
            raise ValueError(f"save maps node {node} twice")
        seen.add(node)
        if "/" in leaf or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}\.[a-z0-9]{2,5}", leaf) or leaf == "graph.json":
            raise ValueError(f"save {leaf}: use a plain file name with an extension")
        cls = graph[node]["class_type"]
        if "filename_prefix" not in graph[node]["inputs"]:
            raise ValueError(f"save {leaf}: node {node} ({cls}) does not write files")
        allowed = SAVE_SUFFIX.get(cls)
        if allowed and Path(leaf).suffix.lower() not in allowed:
            raise ValueError(f"save {leaf}: {cls} writes {sorted(allowed)}")
    unused = [i for i in range(len(files)) if not any(
        isinstance(v, dict) and v.get("file") == i for v in (step.get("set") or {}).values())]
    if unused:
        raise ValueError(f"files {unused} are not bound with set")


def bind(graph, step, resolve):
    """Return a bound copy. File values become resolved paths for the runner to stage."""
    bound = json.loads(json.dumps(graph))
    files = step.get("files") or []
    for key, value in (step.get("set") or {}).items():
        node, field = _target(bound, key)
        if isinstance(value, dict):
            path = Path(resolve(files[value["file"]]))
            kind = FILE_FIELDS[(bound[node]["class_type"], field)]
            suffix = path.suffix.lower()
            if str(path).startswith("@"):  # an earlier step's output; preflight cannot see it yet
                bound[node]["inputs"][field] = str(path)
                continue
            if ((kind == "image" and suffix not in RASTER) or (kind == "audio" and suffix not in AUDIO)
                    or (kind == "glb" and suffix != ".glb")):
                raise ValueError(f"set {key}: {path.name} is not a {kind} file")
            bound[node]["inputs"][field] = str(path)
        else:
            bound[node]["inputs"][field] = value
    return bound


def models(graph):
    """Model filenames by node and input, detected by weight file extension."""
    refs = []
    for key, node in graph.items():
        for field, value in node["inputs"].items():
            if isinstance(value, str) and value.lower().endswith(MODEL_EXT):
                refs.append({"node": key, "class_type": node["class_type"], "input": field,
                             "file": value.replace("\\", "/")})
    return refs


def _profile_rows():
    """Registered profile pins (./art register) count as pinned files."""
    try:
        import model_profiles as profiles
        import model_records
    except Exception:  # noqa: BLE001 - planning keeps working without optional profiles
        return []
    rows = []
    names = sorted(model_records.profile_names(local=False), key=lambda name: name + ".json")
    names += model_records.registered_names(profiles.runtime_home)
    for name in names:
        try:
            data = profiles.metadata(name)
            for slot, pin in data.get("pins", {}).items():
                rel = profiles.relative_file(slot, data["files"][slot], data.get("family"))
                rows.append({"path": rel, "sha256": pin["sha256"], "bytes": pin["bytes"], "group": name,
                             "source": data.get("source", "local"), "license": data.get("license", "unknown")})
        except (ValueError, KeyError, TypeError):
            continue
    return rows


def pinned(refs, locks):
    """Match each referenced file to exactly one hash pin. Return (rows, problems)."""
    rows, problems = {}, []
    candidates = [r for r in [*locks, *_profile_rows()] if "sha256" in r
                  and r["path"].startswith(("comfyui/models/", "models/"))]
    for ref in refs:
        name = ref["file"]
        matches = {r["sha256"]: r for r in candidates
                   if r["path"].endswith("/" + name) and len(Path(r["path"]).parts) >= 3}
        if len(matches) == 1:
            row = next(iter(matches.values()))
            rows[row["path"]] = row
        elif not matches:
            problems.append(dict(ref, cause="unpinned_model"))
        else:
            problems.append(dict(ref, cause="ambiguous_model", sha256=sorted(matches)))
    return list(rows.values()), problems


def _model_folder(path):
    parts = Path(str(path).replace("\\", "/")).parts
    if len(parts) >= 4 and parts[:2] == ("comfyui", "models"):
        return parts[2]
    if len(parts) >= 3 and parts[0] == "models":
        return parts[1]
    return None


def model_name(rows, fallback):
    """Queue model name from pinned rows: first loaded diffusion model or checkpoint, never a shared encoder, VAE or LoRA."""
    for row in rows:
        if row.get("group") and _model_folder(row.get("path", "")) in PRIMARY_MODEL_FOLDERS:
            return row["group"]
    other = sorted({row["group"] for row in rows
                    if row.get("group") and _model_folder(row.get("path", "")) not in AUXILIARY_MODEL_FOLDERS})
    return other[0] if other else fallback


def model_request(problem, root):
    """The exact command to make for an unpinned or missing model file."""
    import model_profiles as profiles
    name = problem["file"]
    if problem["cause"] == "ambiguous_model":
        return f"Rename {name} or use a subfolder so it matches one pinned file"
    found = [(base, p) for base in (Path(root) / "models", Path(root) / "comfyui/models") if base.is_dir()
             for p in base.glob("*/" + name) if p.is_file()]
    folder = found[0][1].relative_to(found[0][0]).parts[0] if found else None
    slots = {}
    for key, value in profiles.FOLDERS.items():
        slots.setdefault(value, key)
    slot = slots.get(folder)
    parent = next((fam for fam, files in profiles.BASE.items() if slot in files), None) if slot else None
    stem = re.sub(r"[^a-z0-9]+", "-", Path(name).stem.lower()).strip("-")[:40] or "model"
    if found and parent:
        return (f"./art register {stem} {parent} '{{\"files\":{{\"{slot}\":\"{name}\"}},"
                f"\"source\":\"URL\",\"license\":\"SPDX\"}}'  # then log source and licence in LICENSES.md")
    if found:
        return (f"Pin models/{folder}/{name}: add a lock row with url, sha256, bytes and license "
                f"(./art install --component ID installs pinned rows) and log it in LICENSES.md")
    return (f"Download {name} with a pinned URL and SHA-256, add its lock row and licence, then "
            f"./art install --component ID")


def missing_install(rows, runtime_path):
    """Pinned rows whose file is absent: ./art install --component installs them."""
    import model_registry
    registry = model_registry.Registry()
    out = []
    for row in rows:
        if not runtime_path(row["path"]).is_file():
            ident = registry.by_path.get(row["path"], {}).get("id") or row.get("group")
            out.append({"file": row["path"], "cause": "model_not_installed",
                        "request": f"./art install --component {ident}"})
    return out


def node_packs(classes, catalog, licenses, fallback=None):
    """Map classes to their node pack via /object_info python_module and the lock's licences.
    fallback(pack) classifies an installed pack the lock has not recorded yet (read-only)."""
    packs, problems = {}, []
    licenses = {"comfyui": licenses.get("comfyui"), "nodes": dict(licenses.get("nodes", {}))}
    if fallback and not licenses["comfyui"]:
        licenses["comfyui"] = fallback(None)
    for cls in sorted(classes):
        info = catalog.get(cls)
        if info is None:
            continue
        module = str(info.get("python_module", ""))
        if module.startswith("custom_nodes."):
            pack = module.split(".")[1]
            if pack not in licenses["nodes"] and fallback:
                licenses["nodes"][pack] = fallback(pack)
            entry = licenses["nodes"].get(pack)
            packs.setdefault(pack, {"classes": [], "license": entry})["classes"].append(cls)
            if not entry or entry.get("class") in (None, "unknown"):
                problems.append({"class_type": cls, "pack": pack, "cause": "unknown_node_license",
                                 "request": "./art comfy licenses --record  # an unknown licence needs the owner"})
        else:
            packs.setdefault("comfyui", {"classes": [], "license": licenses.get("comfyui")})["classes"].append(cls)
    return packs, problems


def node_request(cls, registry):
    url = registry.get("nodes", {}).get(cls)
    if url:
        return f"./art comfy node add {url}@HEAD  # or try it first: ./art comfy sandbox node {url}@HEAD"
    return f"No registry entry provides {cls}. Find its repository, then ./art comfy node add URL@COMMIT"


def seeds(graph):
    return {f"{k}.{f}": v for k, n in graph.items() for f, v in n["inputs"].items()
            if f in SEED_FIELDS and isinstance(v, int)}


def output_tag(node):
    return re.sub(r"[^A-Za-z0-9]", "_", str(node))

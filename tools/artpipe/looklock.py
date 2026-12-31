"""Portable, content-pinned visual inputs. No implicit look or process-wide registry."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

import caller_files
import model_profiles as profiles
from paths import Store, runtime_path


CONSUMERS = profiles.DRAW + profiles.REPAIR + ["edit", "pose"]
FIELDS = "name model references style palette loras lora lora_weight seed_policy seed look_hash"
REQUIRED = "name model"
DESCRIPTION = {
    "defaults": {"references": [], "style": "", "palette": [], "loras": [], "seed_policy": "step"},
    "name": "Record label, independent of the step ID",
    "model": "Visual profile ID",
    "style": "Text from the brief appended to each prompt",
    "references": "Ordered approved images. First is the edit or repair input or pose reference.",
    "palette": "Array of #rrggbb colors for prompt guidance",
    "loras": "Ordered [{file, weight}] under comfyui/models/loras or one lora with lora_weight (default 0.75). Steps may also name a trained output, such as @train/lora.safetensors, or an absolute path",
    "seed_policy": {"step": "Step seed or job default", "fixed": "Lock seed unless a step or variant supplies one"},
    "seed": "Step seed, then job seed, then 42",
    "look_hash": "Optional expected SHA-256, pinned by plan when inputs exist",
    "output": "look.json",
    "use": {"look": "@id or project-relative look.json", "steps": CONSUMERS},
}


# Said with every edit that uses a look. "He sits and reads" kept a drawn heron's head in 1 of 4 edits without it, in 7 of 8 with it.
# The exact words matter: "Apart from that keep the same ..." kept it in 2 of 4.
KEEP = "Keep the same character as in the picture: the same head and face, body, clothes, colours and drawing style."


def fetched_lora(value):
    """Resolve a bare fetched LoRA ID from local model metadata without opening weights."""
    if not isinstance(value, str) or value.endswith(".safetensors") or value.startswith("@") or "/" in value or "\\" in value:
        return None
    import model_fetch
    rec = model_fetch.fetched_records(profiles.runtime_home).get(value)
    return rec if rec and rec.get("type") == "lora" else None


def supplied(item):
    """A LoRA named by an Artpipe output (@id or @RUN:id/name) rather than a model-store file."""
    return isinstance(item.get("file"), str) and (item["file"].startswith("@") or Path(item["file"]).is_absolute())


def inside(j, resolve):
    """Refuse a LoRA file outside the project while planning. The run loads none from elsewhere."""
    home = Path(profiles.runtime_home)
    for item in adapters(j):
        value = item.get("file") if isinstance(item, dict) else None
        if not isinstance(value, str) or not Path(value).expanduser().is_absolute():
            continue
        file = Path(value).expanduser().resolve()
        if any(file.is_relative_to(home / base) for base in ("models", "comfyui/models/loras")):
            continue
        try:
            resolve(value)
        except ValueError:
            raise ValueError(f"The LoRA {value} lies outside this project and would not be loaded. Copy it into "
                             f"{home / 'comfyui/models/loras'} and name it as {file.name}") from None


def resolved(j, resolve):
    """Replace output references and fetched LoRA IDs with concrete paths."""
    items = adapters(j)
    if not any(supplied(item) or fetched_lora(item.get("file")) for item in items):
        return j
    j = {k: v for k, v in j.items() if k not in ("lora", "lora_weight", "lora_clip_weight")}
    out = []
    for item in items:
        if supplied(item):
            path = str(resolve(item["file"]))
            if not path.endswith(".safetensors"):
                raise ValueError(f"{item['file']} is no LoRA: {Path(path).name}")
            out.append(dict(item, file=path))
        elif rec := fetched_lora(item.get("file")):
            out.append(dict(item, file=rec["slot_file"]))
        else:
            out.append(item)
    j["loras"] = out
    return j


def adapters(j):
    if "loras" in j and ("lora" in j or "lora_weight" in j or "lora_clip_weight" in j):
        raise ValueError("use loras or lora with lora_weight")
    if "lora" in j:
        item = {"file": j["lora"], "weight": j.get("lora_weight", 0.75)}
        if "lora_clip_weight" in j:
            item["clip_weight"] = j["lora_clip_weight"]
        return [item]
    if "lora_weight" in j or "lora_clip_weight" in j:
        raise ValueError("lora_weight needs one LoRA")
    items = j.get("loras", [])
    for i, item in enumerate(items if isinstance(items, list) else ()):
        if isinstance(item, dict) and "file" not in item:
            other = next((k for k in ("name", "path", "lora", "id") if k in item), None)
            raise ValueError(f"loras[{i}] needs the field `file`" + (f", not `{other}`" if other else "")
                             + ': {"file": "NAME.safetensors", "weight": 0.75}')
    return items


def _target_engine_and_model(j):
    if str(j.get("engine", "")).startswith("graph:") or (
        j.get("kind") == "edit" and {"recolor", "transform", "repose", "canvas", "cleanup"} & j.keys()
    ):
        return None, None
    if j.get("kind") in CONSUMERS:
        mid = profiles.model_id(j)
        if not mid:
            return None, None
        return profiles.metadata(mid)["family"], mid
    if isinstance(j.get("model"), str):
        mid = j["model"]
        return profiles.metadata(mid)["family"], mid
    return None, None


def _check_lora_base_match(lora_target, j, *, explicit_base=None, inspect_header=False):
    target_engine, target_model = _target_engine_and_model(j)
    if not target_engine:
        return []
    import civitai
    extra = {"explicit_base": explicit_base} if explicit_base is not None else {}
    res = civitai.check_lora_compatibility(
        lora_target,
        target_engine,
        target_model=target_model,
        inspect_header=inspect_header,
        home=profiles.runtime_home,
        **extra,
    )
    if not res["compatible"]:
        raise ValueError(res["errors"][0])
    return list(res.get("warnings") or ())


def lora_warnings(j):
    """Collect non-fatal LoRA compatibility notes (e.g. explicit or download family vs keys)."""
    target_engine, target_model = _target_engine_and_model(j)
    if not target_engine:
        return []
    import civitai
    notes = []
    for item in adapters(j):
        if not isinstance(item, dict) or not isinstance(item.get("file"), str):
            continue
        explicit = item.get("family") or item.get("base_model")
        if supplied(item):
            if item["file"].startswith("@") or not Path(item["file"]).is_file():
                continue
            target = Path(item["file"])
        elif rec := fetched_lora(item["file"]):
            target = rec
        else:
            target = item["file"]
        extra = {"explicit_base": explicit} if explicit is not None else {}
        res = civitai.check_lora_compatibility(
            target, target_engine, target_model=target_model,
            inspect_header=True, home=profiles.runtime_home, **extra,
        )
        notes.extend(res.get("warnings") or ())
    return notes


def validate_options(j):
    palette = j.get("palette", [])
    if not isinstance(palette, list) or not all(
        isinstance(c, str) and re.fullmatch("#[0-9a-fA-F]{6}", c) for c in palette
    ):
        raise ValueError("palette must be a list of #rrggbb colors")
    items = adapters(j)
    if not isinstance(items, list):
        raise ValueError("loras must be a list of {file, weight}")
    for item in items:
        if not isinstance(item, dict) or not ({"file", "weight"} <= set(item) <= {"file", "weight", "clip_weight", "family", "base_model"}):
            raise ValueError("each LoRA needs file and weight (plus optional clip_weight or family)")
        if type(item["weight"]) not in (int, float) or not math.isfinite(item["weight"]):
            raise ValueError("LoRA weight must be a finite number")
        if "clip_weight" in item and (type(item["clip_weight"]) not in (int, float) or not math.isfinite(item["clip_weight"])):
            raise ValueError("LoRA clip_weight must be a finite number")
        explicit = item.get("family") if "family" in item else item.get("base_model")
        if ("family" in item or "base_model" in item) and (not isinstance(explicit, str) or not explicit.strip()):
            raise ValueError("LoRA family must be a nonempty model family name")
        if supplied(item):
            # A plain @id stands for the step's main file, whose type is checked when it is resolved.
            if not item["file"].endswith(".safetensors") and (not item["file"].startswith("@") or "/" in item["file"]):
                raise ValueError("a supplied LoRA is @STEP, @STEP/NAME.safetensors or an absolute path ending in .safetensors")
            if not item["file"].startswith("@") and Path(item["file"]).is_file():
                _check_lora_base_match(Path(item["file"]), j, explicit_base=explicit, inspect_header=True)
            continue
        if rec := fetched_lora(item["file"]):
            _check_lora_base_match(rec, j, explicit_base=explicit, inspect_header=False)
            continue
        # Plain job planning is metadata-only. A saved look must pin actual bytes.
        profiles.relative_file("lora", item["file"])
        _check_lora_base_match(item["file"], j, explicit_base=explicit, inspect_header=False)
    if "look_hash" in j:
        if j.get("kind") in CONSUMERS and "look" not in j:
            raise ValueError("look_hash needs look")
        if not isinstance(j["look_hash"], str) or not re.fullmatch("[0-9a-f]{64}", j["look_hash"]):
            raise ValueError("look_hash must be a SHA-256 digest")


def validate(j):
    if not isinstance(j.get("name"), str) or not j["name"].strip():
        raise ValueError("look name must be nonempty text")
    if not isinstance(j.get("style", ""), str):
        raise ValueError("style must be text")
    if j.get("seed_policy", "step") not in ("step", "fixed"):
        raise ValueError("seed_policy must be step or fixed")
    if "seed" in j and (type(j["seed"]) is not int or not 0 <= j["seed"] < 2**63):
        raise ValueError("seed must be a nonnegative 63-bit integer")
    refs = j.get("references", [])
    if not isinstance(refs, list) or not all(
        isinstance(p, str) and p.strip() and not Path(p).is_absolute() and ".." not in Path(p).parts
        for p in refs
    ):
        raise ValueError("references must be an ordered list of project-relative images")
    validate_options(j)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _pin(j, record):
    digest = record.get("look_hash")
    if digest:
        if j.setdefault("look_hash", digest) != digest:
            raise ValueError(f"{j['id']}: look hash drift for {record['name']}, expected {j['look_hash']}, got {digest}")


def snapshot(j, resolve, *, planning=False):
    """Hash approved files and profile pins. Future outputs get their hashes at execution."""
    from weight_pins import file_digest

    model = j["model"]
    profile = profiles.load(model)
    if profile["family"] not in profiles.FAMILIES["image"]:
        raise ValueError(f"{model} is not a visual generation profile")
    rows = profiles.weight_rows({model: profile}, profiles.locks())
    pins = {row["path"]: row["sha256"] for row in rows}
    refs = []
    pending = False
    for source in j.get("references", []):
        if planning and source.startswith(("@", "$")):
            pending = True
        else:
            path = resolve(source)
            if source.startswith("@"):
                source = Store(profiles.ROOT, profiles.runtime_home).relative(path)
            pins[source] = _digest(path)
        refs.append(source)
    loras = adapters(j)
    for item in loras:
        path = profiles._file("lora", item["file"])
        installed = runtime_path(path)
        if not installed.is_file():
            raise ValueError(f"missing LoRA {path}")
        pins[path], _ = file_digest(profiles.runtime_home, installed)
    record = {
        "schema": "artpipe.look.v1", "name": j["name"], "model": model,
        "profile": {"family": profile["family"], "files": profile["files"]},
        "style": j.get("style", ""), "palette": j.get("palette", []),
        "references": refs, "loras": loras, "sha256": pins,
        "seed_policy": j.get("seed_policy", "step"),
    }
    if record["seed_policy"] == "fixed":
        record["seed"] = j.get("seed", 42)
    if not pending:
        canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        record["look_hash"] = hashlib.sha256(canonical.encode()).hexdigest()
    return record


def read(path, local):
    """Only accept complete records reproducible from this project's files and profiles."""
    if path.suffix.lower() != ".json" or not path.is_file():
        raise ValueError(f"expected a look JSON file, got {path.name}")
    record = caller_files.load(path, f"look file {path.name}")
    if (not isinstance(record, dict) or record.get("schema") != "artpipe.look.v1"
            or not isinstance(record.get("sha256"), dict)
            or not {"model", "references", "look_hash"} <= record.keys()):
        raise ValueError(f"expected an Artpipe look record in {path.name}")
    validate(record)
    if any(p.startswith(("@", "$")) for p in record["references"]):
        raise ValueError("saved looks need resolved references")
    current = snapshot(record, local)
    if current != record:
        changed = [p for p, digest in current["sha256"].items() if record["sha256"].get(p) != digest]
        raise ValueError("look hash drift: " + (", ".join(changed) or path.name))
    return record


def plan(j, local):
    record = snapshot(j, local, planning=True)
    _pin(j, record)
    return record


def bind(j, records, local):
    """Apply defaults before normal step validation. Explicit step fields win."""
    source = j["look"]
    if (j["kind"] not in CONSUMERS or not isinstance(source, str) or not source.strip()
            or Path(source).is_absolute()):
        raise ValueError(f"{j['id']}: look needs a looklock step or look.json path on a visual generator")
    if source.startswith("$"):
        return []
    if source.startswith("@"):
        source = source.partition("/")[0]
        if source not in records:
            raise ValueError(f"{j['id']}: expected earlier looklock step, got {source}")
    elif source not in records:
        # A batch can reuse large adapter files. Cache only within this validation.
        records[source] = read(local(source), local)
    record = records[source]
    _pin(j, record)
    locked = {key: record[key] for key in ("model", "style", "palette", "loras")}
    if record["seed_policy"] == "fixed":
        locked["seed"] = record["seed"]
    refs = record["references"]
    kind = j["kind"]
    if kind in profiles.DRAW:
        locked.update(input=None, references=refs)
    elif kind == "edit":
        locked.update(input=refs[0] if refs else None, references=refs[1:])
    else:
        if len(refs) > 1:
            raise ValueError(f"{j['id']}: {kind} accepts only one locked reference")
        locked["reference" if kind == "pose" else "input"] = refs[0] if refs else None
    if "engine" in j and j["engine"] != record["profile"]["family"]:
        j.setdefault("model", j["engine"])
    if "lora_weight" in j and "lora" not in j and len(locked["loras"]) == 1:
        j["lora"] = locked["loras"][0]["file"]
    if "lora" in j:
        j["loras"] = adapters(j)
        del j["lora"]
        j.pop("lora_weight", None)
        j.pop("lora_clip_weight", None)
    changed = []
    for key, value in locked.items():
        if key in j:
            if j[key] != value:
                changed.append(key)
        elif value or key == "seed":
            j[key] = deepcopy(value)
    return sorted(changed)


def verify(j, resolve, local):
    record = read(resolve(j["look"]), local)
    _pin(j, record)
    return record["look_hash"]


def looklock(j, dest, resolve, render):
    record = snapshot(j, resolve)
    _pin(j, record)
    path = dest / "look.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    return path

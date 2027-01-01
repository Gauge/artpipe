"""First-run questions for the human user, and the stored answers (`./art setup`).

A calling agent runs `./art setup` once before any work and asks its user the questions it returns;
`./art setup --set downloads=yes model_storage_gb=200` stores the answers. Agent machine configuration
(`gpu_device`, `vlm_max_slots`) is stored in the same file via `./art setup --set gpu_device=cuda:0`.
Other commands read settings with `load()` / `get()` / `configured_gpu_device()`. Stdlib only.
Answers live in the runtime home at data/artpipe/setup.json, or at ARTPIPE_SETUP_FILE when set
(tests and trial runs; under the project). The same file holds `./art config` settings
(tools/artpipe/art_config.py, schema artpipe.setup/2).
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import time

QUESTIONS = [
    {"id": "downloads", "question": "May Artpipe download model files needed for your jobs?",
     "choices": ["yes", "no", "ask_each_time"], "required": True},
    {"id": "model_storage_gb", "question": "How many GiB may Artpipe use for model files, including models already installed?",
     "unit": "GiB", "required": True, "why": "limits new model downloads"},
    {"id": "commercial_use", "question": "Will you use Artpipe or its outputs commercially?",
     "choices": ["yes", "no", "unsure"], "required": False,
     "why": "steers model choice by licence; unanswered counts as unsure"},
]
AGENT_SETTINGS = {
    "gpu_device": {
        "type": "device",
        "help": "Target compute device ID from ./art host (e.g. cuda:0, rocm:0) or cpu; omit on single-GPU hosts.",
    },
    "small_gpu_device": {
        "type": "device",
        "help": "Optional compute device ID from ./art host (e.g. cuda:0) or cpu for finder and matte workers inside a run; unset uses gpu_device.",
    },
    "vlm_max_slots": {
        "type": "positive_int",
        "help": "Maximum concurrent vision-endpoint requests across local processes (default 1).",
    },
}
TYPICAL_GB = {"image model": "5-25", "video model": "15-60", "LoRA": "0.05-1", "upscaler or segmenter": "0.1-4"}
UNATTENDED = {"downloads": "yes", "model_storage_gb": None, "commercial_use": "unsure"}


def _home(home=None) -> Path:
    if home is not None:
        return Path(home)
    import paths  # the project's runtime home rules (ARTPIPE_HOME; worktrees share the main checkout's)

    return Path(paths.resolve_runtime_home())


def path(home=None) -> Path:
    override = os.environ.get("ARTPIPE_SETUP_FILE")
    if not override:
        return _home(home) / "data/artpipe/setup.json"
    out = Path(override).expanduser().resolve()
    import paths

    runtime = paths.resolve_runtime_home()
    base = _home(home).resolve() if home is not None else runtime
    roots = (base, paths.code_root) if base == runtime else (base,)
    if not any(out.is_relative_to(root) for root in roots):
        raise ValueError(f"ARTPIPE_SETUP_FILE must be under the project: {override}")
    return out


def _read(home=None) -> dict:
    import art_config

    p = path(home)
    try:
        return art_config._read_doc(p)
    except ValueError as exc:
        raise ValueError(f"{exc}. Check {p}, restore a backup or move the damaged file aside "
                         "and answer ./art setup again.") from exc


def _values(doc) -> dict:
    if isinstance(doc.get("answers"), dict):
        return {k: v["value"] if isinstance(v, dict) and "value" in v else v for k, v in doc["answers"].items()}
    if isinstance(doc.get("settings"), dict):
        doc = doc["settings"]
    return {k: doc[k] for k in (*[q["id"] for q in QUESTIONS], *AGENT_SETTINGS) if k in doc}


def load(home=None) -> dict:
    """{question_or_setting_id: value} ({} when nothing is stored yet)."""
    return _values(_read(home))


def get(key: str, default=None, home=None):
    return load(home).get(key, default)


def storage_limit(home=None):
    """The configured limit and its recorded author, if known."""
    doc = _read(home)
    answers = doc.get("answers")
    record = answers.get("model_storage_gb") if isinstance(answers, dict) else None
    by = record.get("by") if isinstance(record, dict) else None
    return _values(doc).get("model_storage_gb"), by if by in ("user", "caller", "agent") else "setup"


def configured_gpu_device(home=None) -> str | None:
    """Explicit target device configured by the calling agent, or None if unconfigured.

    Layers, lowest first: install file, project file (ARTPIPE_PROJECT), ARTPIPE_GPU_DEVICE
    ("none" or "unset" clears it)."""
    import art_config
    try:
        val = art_config.load(home).get("gpu_device")
    except ValueError:
        val = get("gpu_device", default=None, home=home)
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def configured_small_gpu_device(home=None) -> str | None:
    """Explicit target device for finder and matte workers inside a run, or None if unconfigured.

    Layers, lowest first: install file, project file (ARTPIPE_PROJECT), ARTPIPE_SMALL_GPU_DEVICE
    ("none" or "unset" clears it)."""
    import art_config
    try:
        val = art_config.load(home).get("small_gpu_device")
    except ValueError:
        val = get("small_gpu_device", default=None, home=home)
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


def _parse(key, raw):
    if key in AGENT_SETTINGS:
        kind = AGENT_SETTINGS[key]["type"]
        if kind == "device":
            if raw.lower() in ("none", "unset", ""):
                return None
            if raw.lower() == "auto":
                raise ValueError(f"{key} must name a specific device ID from ./art host or 'cpu', never 'auto'")
            return raw
        if kind == "positive_int":
            if raw.lower() in ("none", "unset", ""):
                return None
            try:
                val = int(raw)
            except ValueError:
                raise ValueError(f"{key} must be a positive integer") from None
            if val < 1:
                raise ValueError(f"{key} must be at least 1")
            return val
    q = next((q for q in QUESTIONS if q["id"] == key), None)
    if q is None:
        known = [q["id"] for q in QUESTIONS] + sorted(AGENT_SETTINGS)
        raise ValueError(f"Unknown setting {key!r}; settings are {', '.join(known)}")
    if "choices" in q:
        if raw not in q["choices"]:
            raise ValueError(f"{key} is one of {', '.join(q['choices'])}")
        return raw
    try:
        val = float(raw)
    except ValueError:
        raise ValueError(f"{key} is a number of {q['unit']}") from None
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"{key} must be finite and nonnegative")
    return int(val) if val.is_integer() else val


def _dir_bytes(folder: Path, budget_s: float = 2.0) -> tuple[int, bool]:
    """(bytes, complete) of unique regular files under folder within budget_s."""
    total, stop, stack, seen = 0, time.time() + budget_s, [folder], set()
    while stack:
        if time.time() > stop:
            return total, False
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif e.is_file(follow_symlinks=False):
                        st = e.stat(follow_symlinks=False)
                        ident = (st.st_dev, st.st_ino)
                        if ident not in seen:
                            seen.add(ident)
                            total += st.st_size
        except OSError:
            continue
    return total, True


def _dir_gib(folder: Path, budget_s: float = 2.0):
    """Size of a folder in GiB, or a lower bound (with '+') when walking it takes longer than budget_s."""
    total, complete_walk = _dir_bytes(folder, budget_s=budget_s)
    if not complete_walk:
        return f"{total / 2**30:.0f}+"
    return round(total / 2**30, 1)


def storage_facts(home=None, *, free_mib_override: int | None = None) -> dict:
    """Compare stored model bytes against model_storage_gb cap and free disk space."""
    h = _home(home)
    total_bytes = 0
    complete_walk = True
    seen = set()
    for rel in ("models", "comfyui/models"):
        folder = h / rel
        if not folder.is_dir():
            continue
        stack = [folder]
        stop = time.time() + 2.0
        while stack:
            if time.time() > stop:
                complete_walk = False
                break
            try:
                with os.scandir(stack.pop()) as it:
                    for e in it:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        elif e.is_file(follow_symlinks=False):
                            st = e.stat(follow_symlinks=False)
                            ident = (st.st_dev, st.st_ino)
                            if ident not in seen:
                                seen.add(ident)
                                total_bytes += st.st_size
            except OSError:
                continue
    used_mib = (total_bytes + 2**20 - 1) // 2**20
    if free_mib_override is not None:
        free_bytes = free_mib_override * 2**20
    else:
        target = (h / "models") if (h / "models").exists() else h
        try:
            free_bytes = shutil.disk_usage(target).free
        except OSError:
            free_bytes = None
    cap_gb, cap_set_by = storage_limit(h)
    cap_bytes = int(float(cap_gb) * 2**30) if isinstance(cap_gb, (int, float)) and not isinstance(cap_gb, bool) else None
    cap_mib = cap_bytes // 2**20 if cap_bytes is not None else None
    remaining_mib = max(0, cap_mib - used_mib) if cap_mib is not None else None
    exceeded = bool(cap_bytes is not None and total_bytes > cap_bytes)
    return {
        "models_used_bytes": total_bytes,
        "models_used_mib": used_mib,
        "models_walk_complete": complete_walk,
        "model_storage_gb": cap_gb,
        "cap_set_by": cap_set_by if cap_bytes is not None else None,
        "cap_mib": cap_mib,
        "cap_bytes": cap_bytes,
        "remaining_cap_mib": remaining_mib,
        "disk_free_mib": free_bytes // 2**20 if free_bytes is not None else None,
        "disk_free_bytes": free_bytes,
        "cap_exceeded": exceeded,
    }


def storage_limit_label(by):
    return {"user": "The owner's model storage limit", "caller": "The caller's model storage limit",
            "agent": "The agent's model storage limit"}.get(by, "The model storage limit in setup")


def storage_block(storage, download_bytes, *, free_bytes=None, volume_bytes=None):
    """Explain why a new model download exceeds the cap or available disk space."""
    if download_bytes <= 0:
        return None
    used = storage["models_used_bytes"]
    required = used + download_bytes
    cap = storage["cap_bytes"]
    free = storage["disk_free_bytes"] if free_bytes is None else free_bytes
    disk_need = download_bytes if volume_bytes is None else volume_bytes
    cap_blocks = cap is not None and required > cap
    disk_blocks = free is not None and disk_need > free
    if not (cap_blocks or disk_blocks):
        return None
    extra = max(0, disk_need - free) if free is not None else None
    result = {"download_bytes": download_bytes, "download_mib": -(-download_bytes // 2**20),
              "download_gib": download_bytes / 2**30,
              "models_used_bytes": used, "models_used_mib": storage["models_used_mib"],
              "cap_bytes": cap, "cap_mib": storage["cap_mib"], "minimum_cap_bytes": required,
              "free_bytes": free, "additional_free_bytes": extra}
    messages = []
    if cap_blocks:
        # Round up to a hundredth of a GiB so the displayed setting always fits.
        minimum = -(-required * 100 // 2**30) / 100
        shortfall = required - cap
        by = storage.get("cap_set_by") or "setup"
        result.update(code="storage_cap_exceeded" if used > cap else "download_exceeds_storage_cap",
                      cap_set_by=by, additional_cap_bytes=shortfall, additional_cap_gib=shortfall / 2**30,
                      minimum_model_storage_gb=minimum,
                      fix_cmd="./art setup")
        # Small files still need space even when they round to zero at two decimals.
        missing = f"{download_bytes / 2**30:.2f} GiB" if download_bytes >= 2**30 / 100 else "less than 0.01 GiB"
        messages.append(f"{storage_limit_label(by)} ({cap / 2**30:g} GiB) blocks this download. "
                        f"The missing files need {missing} and would bring the total to {required / 2**30:.2f} GiB. "
                        f"Ask the owner before raising model_storage_gb to at least {minimum:g}.")
    if disk_blocks:
        result.setdefault("code", "insufficient_model_disk_space")
        if disk_need != download_bytes:
            result["volume_download_bytes"] = disk_need
        need_gib = f"{disk_need / 2**30:.2f} GiB" if disk_need >= 2**30 / 100 else "less than 0.01 GiB"
        have_gib = f"{free / 2**30:.2f} GiB"
        more_gib = f"{-(-extra * 100 // 2**30) / 100:.2f} GiB"
        messages.append(f"The job needs {need_gib} free for models and has {have_gib}. "
                        f"Free at least {more_gib} more.")
    result["detail"] = " ".join(messages)
    return result


def facts(home=None) -> dict:
    h = _home(home)
    models = h / "models"
    target = models if models.exists() else h
    try:
        free = round(shutil.disk_usage(target).free / 2**30)
    except OSError:
        free = None
    return {"free_gib": free, "models_gib": _dir_gib(models) if models.is_dir() else 0, "typical_gib": TYPICAL_GB}


def complete(home=None) -> bool:
    """All required questions answered (cheap: no disk walk)."""
    answers = load(home)
    return all(q["id"] in answers for q in QUESTIONS if q["required"])


# What to run next; each command checks its own needs, so nothing else needs checking first.
START = {"original 3D character from words": "./art route chain_3d_character",
         "character reference images": './art brief intake DIR IMAGE "NOTE" [IMAGE "NOTE" ...]',
         "anything else": "./art route GOAL (no GOAL lists the choices)"}


def status(home=None) -> dict:
    doc = _read(home)
    answers = _values(doc)
    missing = [q for q in QUESTIONS if q["id"] not in answers and (q["required"] or not answers)]
    is_complete = all(q["id"] in answers for q in QUESTIONS if q["required"])
    out = {"ok": True, "complete": is_complete}
    stored = doc.get("answers", {})
    pending = [k for k in answers if isinstance(stored, dict) and isinstance(stored.get(k), dict)
               and stored[k].get("pending_owner_confirmation")]
    if pending:
        out["pending_owner_confirmation"] = pending
        out["confirm"] = "./art setup --set " + " ".join(f"{k}={answers[k]}" for k in pending) + " --by user"
    if is_complete:
        settings = {q["id"]: answers.get(q["id"], "unsure" if q["id"] == "commercial_use" else None)
                    for q in QUESTIONS}
        for agent_key in AGENT_SETTINGS:
            if answers.get(agent_key) is not None:
                settings[agent_key] = answers[agent_key]
        out["settings"] = settings
        out["unit"] = "GiB"
    if missing:
        f = facts(home)
        ask = []
        for q in missing:
            item = {k: q[k] for k in ("id", "question", "choices", "unit", "why") if k in q}
            if q["id"] == "model_storage_gb":
                item["facts"] = f
            if not q["required"]:
                item["optional"] = True
            ask.append(item)
        out.update(action="ask_user", question=ask[0], ask=ask)
        out["set"] = "./art setup --set " + " ".join(f"{q['id']}=..." for q in missing) + " --by user"
        out["note"] = "Ask your user. If nobody can answer, use ./art setup --unattended for caller defaults."
    import held

    out["start"] = START if held.on() else {k: v for k, v in START.items() if v.split()[-1] not in held.NAMES}
    if is_complete:
        out["next"] = "./art route"
    return out


def prepare_cli(folder, modules):
    """Warm only the CLI's own imports after setup. Python checks the source hash on each load."""
    import py_compile
    import sys

    if sys.pycache_prefix or (folder / "__pycache__").is_symlink():
        return
    for module in modules:
        source = Path(getattr(module, "__file__", None) or "")
        if source.parent != folder or source.suffix != ".py" or source.name == "main.py":
            continue
        try:
            if source.is_file() and not source.is_symlink():
                py_compile.compile(str(source), quiet=2, invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
        except OSError:
            pass  # Read-only checkout or no space: the CLI still works from source.


def store(pairs, home=None, by="caller", *, unattended=False) -> dict:
    """Store `key=value` answers and return the new status."""
    import art_config
    from render_lock import file_lock

    p = path(home)
    with file_lock(p.with_suffix(".lock"), track=False):
        doc = art_config.migrate(_read(home))
        if _store_answers(pairs, home, by, unattended, doc):
            art_config._write_doc(p, doc)
        return status(home)


def _store_answers(pairs, home, by, unattended, doc):
    if unattended:
        by = "caller"
        defaults = {k: v for k, v in UNATTENDED.items() if k not in doc["answers"]}
        if "model_storage_gb" in defaults:
            storage = storage_facts(home)
            used_bytes = storage["models_used_bytes"]
            free_bytes = storage["disk_free_bytes"] or 0
            # Round down half-free to 0.01 GiB; round installed size up so existing weights fit.
            installed = -(-used_bytes * 100 // 2**30) / 100
            allowance = ((used_bytes + free_bytes // 2) * 100 // 2**30) / 100
            val = max(installed, allowance)
            defaults["model_storage_gb"] = int(val) if val.is_integer() else round(val, 2)
        pairs = [f"{key}={value}" for key, value in defaults.items()]
        if not pairs:
            return False
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep:
            raise ValueError(f"Expected key=value, got {pair!r}")
        k = key.strip()
        parsed = _parse(k, raw.strip())
        if parsed is None and k in AGENT_SETTINGS:
            doc["answers"].pop(k, None)
        else:
            doc["answers"][k] = {"value": parsed, "by": by, "at": stamp}
            if unattended:
                doc["answers"][k]["pending_owner_confirmation"] = True
    return True

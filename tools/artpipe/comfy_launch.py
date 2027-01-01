"""Interpreter and node policy shared by managed ComfyUI launchers."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PYTHON = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
START_DEADLINE = "ARTPIPE_COMFY_START_DEADLINE"
START_TIMEOUT = 600
PACK, PACK_ENV = "comfyui_nodes", "ARTPIPE_COMFY_TEMPLATES"
PACK_FROM = "ARTPIPE_COMFY_TEMPLATES_FROM"
WORD_FINDER = "models/sam3/aemotion-5eac5d5"


def interpreter(comfy):
    """Keep the venv entry point so Python sees its own site-packages."""
    return comfy / ".venv" / PYTHON


def worker_interpreter(home):
    """Choose the ML interpreter used by the isolated image workers."""
    override = os.environ.get("ARTPIPE_ML_PYTHON")
    if override and Path(override).is_file():
        return Path(override)
    env_home = os.environ.get("ARTPIPE_HOME")
    for root in (Path(env_home) if env_home else home, home):
        candidate = interpreter(root / "comfyui")
        if candidate.is_file():
            return candidate
    return Path(sys.executable)


def check_python(python, timeout):
    if not python.is_file():
        raise FileNotFoundError(f"ComfyUI Python is missing: {python}. Run ./art comfy verify.")
    try:
        result = subprocess.run([str(python), "-I", "-B", "-c",
                                 "import importlib.util; raise SystemExit(importlib.util.find_spec('torch') is None)"],
                                capture_output=True, text=True, timeout=min(15, timeout))
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"ComfyUI Python did not answer the torch check: {python}") from exc
    if result.returncode:
        detail = result.stderr.strip()
        if detail:
            raise RuntimeError(f"ComfyUI Python could not check torch at {python}: {detail[-400:]}")
        raise RuntimeError(f"ComfyUI Python has no torch: {python}. Run ./art comfy verify.")


def checkout():
    from paths import code_root

    return Path(os.environ.get(PACK_FROM) or code_root)


def handed_on():
    """What a service that starts ComfyUI for this checkout has to know about the pack."""
    return {PACK_FROM: str(checkout()), **({PACK_ENV: os.environ[PACK_ENV]} if PACK_ENV in os.environ else {})}


def pack_note():
    """Report an accidentally missing template pack."""
    pack = checkout() / PACK
    if os.environ.get(PACK_ENV) == "0" or pack.is_dir():
        return {}
    return {"workflow_templates": f"{pack} is missing. Restore it from Git and start ComfyUI again to load the templates."}


def start_flags(comfy, flags, code, home, port):
    """Add the templates and select the pinned custom nodes to load."""
    pack = pack_flags(code, home, port)
    if pack:
        input_dir = Path(flags[flags.index("--input-directory") + 1]) if "--input-directory" in flags else comfy / "input"
        from comfy_workflows import MASKED_SAMPLE, SAMPLE

        for name in (SAMPLE, MASKED_SAMPLE):
            install_sample(Path(code) / PACK, input_dir, name)
    return [*pack, *node_flags(comfy, flags, Path(code) / PACK if pack else None)]


def install_sample(pack, input_dir, name):
    """Give Load Image a runnable example without overwriting an existing file."""
    from tempfile import NamedTemporaryFile

    from paths import publish_new

    source = pack / "Artpipe" / name
    target = input_dir / name
    if not source.is_file() or target.exists():
        return
    input_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=input_dir, suffix=".tmp", delete=False) as fresh:
        staged = Path(fresh.name)
        try:
            fresh.write(source.read_bytes())
            fresh.close()
            publish_new(staged, target)
        except FileExistsError:
            pass
        finally:
            staged.unlink(missing_ok=True)


def pack_flags(code, home, port):
    """Register this checkout's templates alongside ComfyUI's installed packs."""
    pack = Path(code) / PACK
    if os.environ.get(PACK_ENV) == "0" or not pack.is_dir():
        return []
    # A file for each checkout and port: two starts at the same time must not read the path of the other.
    mark = hashlib.sha256(str(Path(code).resolve()).encode()).hexdigest()[:10]
    paths = Path(home) / f"data/artpipe/comfy/templates/{int(port)}-{mark}.yaml"
    # JSON is YAML, and quotes any path. The word finder is a whole checkpoint in a folder of its own.
    text = json.dumps({"artpipe_templates": {"base_path": str(home), "custom_nodes": str(pack), "checkpoints": WORD_FINDER}}) + "\n"
    if not paths.is_file() or paths.read_text() != text:
        paths.parent.mkdir(parents=True, exist_ok=True)
        fresh = paths.with_suffix(f".{os.getpid()}.tmp")
        fresh.write_text(text)
        fresh.replace(paths)
    return ["--extra-model-paths-config", str(paths)]


def node_flags(comfy, flags=(), pack=None):
    """Keep the legacy Manager's unconditional dependency fixer out of Artpipe starts. `pack` is a folder of nodes loaded beside them."""
    import yaml

    if "--disable-all-custom-nodes" in flags:
        return []
    folders = [comfy / "custom_nodes", *([pack] if pack else [])]
    extra = comfy / "extra_model_paths.yaml"
    if extra.is_file():
        data = yaml.safe_load(extra.read_text()) or {}
        for entry in data.values():
            if isinstance(entry, dict) and "custom_nodes" in entry:
                base = comfy / os.path.expanduser(str(entry.get("base_path", "")))
                folders.extend(base / name.strip() for name in entry["custom_nodes"].splitlines() if name.strip())
    names = {p.name for folder in folders if folder.is_dir() for p in folder.iterdir()
             if not p.name.startswith((".", "-")) and p.name != "__pycache__"
             and not p.name.endswith(".disabled") and (p.is_dir() or p.suffix == ".py")}
    managers = {name for name in names if name.casefold().replace("_", "-") == "comfyui-manager"}
    if not managers:
        return []
    others = sorted(names - managers)
    return ["--disable-all-custom-nodes", *(["--whitelist-custom-nodes", *others] if others else [])]

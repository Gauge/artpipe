"""Read-only capability inventory and explicit, pinned weight installation."""
from datetime import datetime, timezone
from functools import cache
import json
import os
from pathlib import Path
import re
import shlex
import secrets
import shutil
import stat
import subprocess
import sys
import zipfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import block_needs
import capacity
import contract
import film_encode
import held
import interpolate
import model_profiles as profiles
import paths
import printprep_runtime
import registry
import rigging
from render_lock import render_lock
from step_cache import sha
import steer
import weight_pins
from workbench_jobs import RELIEF_TEXT_PACKAGE, cad_python_fault, relief_packages, relief_text_install_command

LOG = "data/artpipe/downloads.jsonl"
# Programs only the operating system provides, and the package that has them.
SYSTEM = {"espeak-ng": "espeak-ng", "fc-match": "fontconfig", "bwrap": "bubblewrap"}
MAPPING_FIX = "./art comfy selfcontain --models-only --apply"
PIN = re.compile(r"https://(?:(?:huggingface\.co/[\w.-]+/[\w.-]+/resolve|"
                 r"raw\.githubusercontent\.com/[\w.-]+/[\w.-]+)/[a-f0-9]{40}/[^?#\s]+|"
                 r"download\.openmmlab\.com/mmpose/v1/projects/[\w./-]+_\d{8}\.zip|"
                 r"storage\.googleapis\.com/mediapipe-models/((?:hand|face|pose)_landmarker)/(\1(?:_full)?)/float16/1/\2\.task|"
                 r"codeload\.github\.com/[\w.-]+/[\w.-]+/tar\.gz/[a-f0-9]{40}|"
                 r"civitai\.com/api/download/models/\d+\?fileId=\d+|"      # one file of one version, held to its SHA-256 like the rest
                 r"files\.pythonhosted\.org/packages/[a-f0-9]{2}/[a-f0-9]{2}/[a-f0-9]{60}/[\w.-]+\.whl)$")


def source(models, row):
    """Download only from reviewed locks, never a job or local profile's source field."""
    row = next((r for r in models.rows if r["path"] == row["path"] and r.get("sha256") == row.get("sha256")), None)
    if row is None:
        return None
    _, terms = models.reviewed.get(row.get("sha256"), (None, {}))
    for url in (row.get("url"), terms.get("download"), row.get("source")):
        if url and PIN.fullmatch(url):
            return url
    return None


def defaults(kinds, model=None):
    held.refuse(kinds)
    steps = []
    for kind in dict.fromkeys(kinds):
        if kind in steer.FLOWS or kind == "video":
            steps.extend(steer.expand(steer.example_brief(kind))["steps"])
        elif kind in contract.FIELDS:
            steps.append(steer.example(kind))
        else:
            raise ValueError(f"Unknown kind {kind}. See ./art list")
    if not model:
        return resolve_methods(steps)
    if model:
        family = profiles.metadata(model)["family"]
        matches = [s for s in steps if family in profiles.FAMILIES.get(s["kind"], ())]
        if not matches:
            raise ValueError(f"{model} is incompatible with the requested kinds")
        for step in matches:
            step.pop("engine", None)
            step["model"] = model
            profiles.bind(step)
    return steps


def resolve_methods(steps):
    """Use the same engine as validation when a route or recipe leaves it implicit."""
    import repaint
    for step in steps:
        if step["kind"] in ("repaint", "inpaint", "repair", "outpaint"):
            repaint.choose_method(step)
            repaint.set_method(step)
    return steps


def alternatives(steps):
    """One variant per dependency-changing option. No combinations are installed."""
    for step in steps:
        kind = step["kind"]
        for name, spec in registry.PLUGINS.items():
            if spec.get("engine_for") == kind or (kind == "audio" and spec.get("engine_for") == "sfx"):
                yield {"kind": name, **spec["example"]}
        for model in profiles.FAMILIES.get(kind, ()):
            if model != profiles.model_id(step):
                yield {**step, "model": model, "engine": {"music": "stable_audio", "sfx": "stable_audio", "depth": "da3", "cutout": "birefnet"}.get(model, model)}
        if kind in ("music", "audio"):
            yield {**step, "model": "acestep", "engine": "acestep", "mode": "stems", "input": "$source",
                   "stems": ["drums"]}
        if "cutout" in contract.FIELDS[kind].split():
            yield {**step, "cutout": True}
        if kind == "pose":
            yield {**step, "reference": "$reference"}
            for control in getattr(profiles, "CONTROL_TYPES", ()):
                yield {**step, "controlnet": control}
        if kind == "vid2sheet":
            yield {**step, "input": "source.mp4", "alpha": "matte"}
        if kind in registry.PLUGINS:
            variants = registry.hook(kind, "install_options")
            if variants:
                for settings in variants():
                    yield {**step, **settings}


def tool_states(home, req, missing_packages):
    missing = set(missing_packages(req["packages"]))
    for name in dict.fromkeys([*req["packages"], *sorted(missing)]):
        yield name, name not in missing, "manual" if name == RELIEF_TEXT_PACKAGE else "setup"
    for cmd in req["commands"]:
        provider = "system" if cmd in SYSTEM else "setup"
        if manual_key(cmd):
            provider = "unsupported" if sys.platform == "win32" else "manual"
        yield cmd, bool(paths.find_command(cmd, home=home)), provider
    if req["blender"]:
        name = "Blender"
        present = capacity.blender_available()
        if present and len(capacity.blender_command()) > 1:
            try:
                present = not subprocess.run([capacity.blender_command()[0], "info", "org.blender.Blender"],
                                             capture_output=True, timeout=2).returncode
            except subprocess.TimeoutExpired:
                name = "Blender (probe timed out)"
                present = False
        yield name, present, "setup"
    if req["qwen"]:
        yield "qwen_tts", (home / "packages/voice/qwen_tts").is_dir(), "setup"
    if req.get("ace_edit"):
        from acestep import worker_python
        yield "packages/acestep", worker_python(home / "packages/acestep").is_file(), "setup"
    if any(row.get("group") == "multiview" for row in req["files"]):
        from multiview import missing
        yield "packages/mvadapter", not missing(home / "packages/mvadapter"), "setup"
    if any(r["path"].startswith("packages/audioqa/") for r in req["files"]):
        yield "packages/audioqa", (home / "packages/audioqa/faster_whisper/__init__.py").is_file(), "setup"
    if any(r["path"].startswith("comfyui/models/") for r in req["files"]):
        yield "comfyui", (home / "comfyui/main.py").is_file(), "setup"


@cache
def archives():
    lock = paths.code_root / "setup.lock.json"
    return json.loads(lock.read_text()).get("archives", {}) if lock.is_file() else {}


def tools(home, req, missing_packages, terms):
    for name, present, provider in tool_states(home, req, missing_packages):
        key = "ffmpeg" if name == "ffprobe" else name.lower()
        pin = {**terms.get(name, {}), **archives().get(key, {})}
        if meta := MANUAL_TOOLS.get(manual_key(name)):
            pin = {**meta, **pin}
        if name == RELIEF_TEXT_PACKAGE:
            pin.update(license="Matplotlib", commercial_use="yes")
        if provider == "unsupported":
            pin.update(detail=NEWTON_WINDOWS_UNSUPPORTED, bytes=None)
        yield {"id": name, "state": "present" if present else "missing", "provider": provider,
               "bytes": pin.get("bytes"), "license": pin.get("license", "unknown"),
               "commercial_use": pin.get("commercial_use", "unknown"),
               **({"detail": pin["detail"]} if "detail" in pin else {})}


CLI_PACKAGES = frozenset({"PIL", "numpy", "scipy", "cv2", "onnxruntime", "regex", "psutil", "yaml", "trimesh"})
NEWTON_PYTHON = "packages/newton-cpu/.venv/bin/python"
NEWTON_REQUIREMENT = "Newton requires Python >=3.11. Install Python 3.11 for the setup command."
NEWTON_WINDOWS_UNSUPPORTED = 'Artpipe does not support the Newton solver on Windows. Use solver "pbd" or run the job on Linux.'
MANUAL_TOOLS = {
    NEWTON_PYTHON: {
        "detail": NEWTON_REQUIREMENT,
        "bytes": 159849464,
        "license": "Apache-2.0",
        "commercial_use": "yes",
    },
}


def manual_key(name):
    posix = Path(name).as_posix()
    return next((suffix for suffix in MANUAL_TOOLS if posix.endswith(suffix)), None)


def manual_install(name):
    if sys.platform != "win32" and manual_key(name) == NEWTON_PYTHON:
        target = Path(name).parent.parent
        venv = shlex.quote(str(target.relative_to(paths.code_root) if target.is_relative_to(paths.code_root) else target))
        version_check = shlex.quote("import sys; sys.exit(sys.version_info < (3, 11))")
        return (f"(if command -v python3.11 >/dev/null; then python3.11 -m venv {venv}; "
                f"else python3 -c {version_check} && python3 -m venv {venv}; fi) && "
                f"{venv}/bin/pip install newton==1.9.0 warp-lang==1.20.1")


def optional_setup(steps, home):
    import art_config

    cfg = None
    for step in steps:
        if detail := printprep_runtime.crossing_advice(step):
            yield {"step": step.get("id", step["kind"]), "detail": detail}
        if step["kind"] == "dresslook":
            cfg = cfg or art_config.load(home)
            try:
                art_config.resolve("vision", cfg)
            except art_config.ConfigProblem as problem:
                yield {"step": step.get("id", step["kind"]), "detail": f"Optional Dresslook vision: {problem.fact}.",
                       "configure": problem.fix}


def setup_stage(name, req):
    if name == RELIEF_TEXT_PACKAGE:
        return None  # Install into the caller Python, independent of ComfyUI setup.
    if name == printprep_runtime.TOOL:
        return printprep_runtime.STAGE if printprep_runtime.can_setup() else None
    if name.startswith("Blender"):
        return "blender"
    if name in ("ffmpeg", "ffprobe") or name.startswith("ffmpeg encoder "):
        return "ffmpeg"
    if name.startswith("RIFE ") or name == str(interpolate.python_path()):
        return "rife"
    for stage in ("acestep", "audioqa", "mvadapter", "unirig", "unirig-cuda"):
        if name.split(" ", 1)[0] == f"packages/{stage}":
            return stage
    if name == "qwen_tts":
        return "voice"
    if name == "PyOpenColorIO":  # not among the ComfyUI packages
        return "colordeliver"
    for stage, row in archives().items():
        if "into" in row and (name == stage or name.endswith(f"/packages/{row['into']}/{row['executable']}")):
            return stage
    if "/packages/gapkit/" in name:
        from install_gapkit import TOOLS
        return next((kind for kind, (_, folder) in TOOLS.items() if f"/gapkit/{folder}/" in name), None)
    if name in CLI_PACKAGES:
        return "cli"
    if name == "comfyui" or name in req["packages"]:
        return "comfy"
    return None


def file_stage(row):
    """The setup stage that brings a pinned file no download URL covers."""
    if row.get("group") == "rife":
        return "rife"
    return "audioqa" if row["path"].startswith("packages/audioqa/") else None


def target(home, name):
    """Keep existing loader links readable. New weights always live in the shared store."""
    logical = paths.loader_path(home, name)
    resolved = logical.resolve()
    if not resolved.is_relative_to(home):
        raise ValueError(f"Model outside runtime home: {name}")
    if logical.exists() or logical.is_symlink() or not name.startswith("comfyui/models/"):
        return logical, False
    # A linked loader directory can have a different spelling, e.g. ip_adapter.
    if resolved.is_relative_to(home / "models"):
        return resolved, False
    shared = home / name.removeprefix("comfyui/")
    if not shared.resolve().is_relative_to(home):
        raise ValueError(f"Model outside runtime home: {name}")
    return shared, True


def _staged_location(home, logical, row):
    """Identify an external staged backing file without changing the logical model name."""
    raw = os.environ.get("ARTPIPE_EXTRA_MODELS", "")
    if not raw:
        return None
    roots = [Path(p) for p in raw.split(os.pathsep) if p and Path(p).is_absolute()]
    if not roots:
        return None
    name = row["path"].removeprefix("comfyui/")
    if not name.startswith("models/") or ".." in Path(name).parts:
        return None
    rel = Path(name).relative_to("models")
    rels = [rel]
    if logical.is_file():
        resolved_logical = logical.resolve()
        if resolved_logical.is_relative_to(home / "models"):
            alt = resolved_logical.relative_to(home / "models")
            if alt not in rels:
                rels.append(alt)
        for root in roots:
            for r in rels:
                candidate = root / r
                if candidate.is_file() and candidate.resolve() == candidate and logical.samefile(candidate):
                    return "staged", candidate
    elif not os.path.lexists(logical) and row.get("sha256"):
        # Explicit installs run outside a read-only view so new downloads can
        # still be written. Only use a staged original matching this install pin.
        pins = json.loads(os.environ.get("ARTPIPE_STAGED_PINS", "{}"))
        if pins.get(name) == row["sha256"]:
            for root in roots:
                candidate = root / rel
                if candidate.is_file() and candidate.resolve() == candidate:
                    return "staged", candidate
    return None


RECEIPT = ".artpipe-archive.json"
# Runs under python -I: reads the archive, never imports or runs its contents. Only regular files and folders
# named in `members` are written, below a new empty folder, through tarfile's data filter.
UNPACK = r"""
import json, sys, tarfile
from pathlib import PurePosixPath
archive, dest, spec = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
strip, wanted = int(spec.get("strip", 0)), spec["members"]
if not hasattr(tarfile, "data_filter"):
    raise SystemExit("This Python lacks tarfile's data filter")
def chosen(rel):
    return any(rel == w.rstrip("/") or (w.endswith("/") and rel.startswith(w)) for w in wanted)
with tarfile.open(archive, "r:gz") as tar:
    members = []
    for member in tar.getmembers():
        parts = PurePosixPath(member.name).parts[strip:]
        rel = "/".join(parts)
        if not parts or not chosen(rel):
            continue
        if ".." in parts or PurePosixPath(member.name).is_absolute() or not (member.isfile() or member.isdir()):
            raise SystemExit("Refusing archive member " + member.name)
        members.append(member.replace(name=rel, deep=False))
    tar.extractall(dest, members=members, filter="data")
files = sorted(m.name for m in members if m.isfile())
missing = [w for w in wanted if not any(f == w.rstrip("/") or f.startswith(w) for f in files)]
if missing:
    raise SystemExit("Archive lacks " + ", ".join(missing))
print(json.dumps(files))
"""


def _unpacked(dest, row):
    receipt = dest / RECEIPT
    try:
        return json.loads(receipt.read_text())["sha256"] == row["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _unpack(home, item, log):
    """Extract a verified archive into a new empty folder, then move it into place whole."""
    dest, spec = item.unpack, item.row["extract"]
    if os.path.lexists(dest):
        raise ValueError(f"{dest.relative_to(home)} exists without a matching receipt, existing folder preserved")
    if sha(item.path) != item.row["sha256"]:
        raise ValueError("Archive SHA-256 changed after download")
    stage = paths.contained(home, dest.parent.relative_to(home) / (".unpack-" + secrets.token_hex(8)))
    stage.mkdir(parents=True)
    try:
        done = subprocess.run([sys.executable, "-I", "-B", "-c", UNPACK, str(item.path), str(stage),
                               json.dumps(spec)], capture_output=True, text=True, timeout=1800,
                              stdin=subprocess.DEVNULL, cwd=stage)
        if done.returncode:
            raise ValueError((done.stderr or done.stdout).strip()[-600:])
        files = json.loads(done.stdout)
        for path in stage.rglob("*"):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError(f"Unexpected extracted entry {path.relative_to(stage)}")
        (stage / RECEIPT).write_text(json.dumps({"sha256": item.row["sha256"], "source": item.url,
                                                 "archive": item.row["path"], "files": len(files)}) + "\n")
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    log.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "id": item.info["id"],
                          "unpacked": dest.relative_to(home).as_posix(), "files": len(files),
                          "sha256": item.row["sha256"], "status": "verified"}, separators=(",", ":")) + "\n")


# Wheels whose code runs from a shared folder beside them. Other wheels are read as they are.
WHEEL_LIBS = {"packages/altvisual": ("nobg", "pymatting", "numba", "llvmlite")}


def _wheel_info(name):
    """The metadata folder that shows this wheel is unpacked, or None when it needs no unpacking."""
    path = Path(name)
    if path.suffix != ".whl" or path.name.split("-")[0] not in WHEEL_LIBS.get(path.parent.as_posix(), ()):
        return None
    return "-".join(path.name.split("-")[:2]) + ".dist-info"


def _wheel_unpacked(archive, lib, info):
    """Check the payload even if RECORD survived a partial removal. Hand installs can omit metadata."""
    if not lib.is_dir() or lib.is_symlink():
        return False
    try:
        with zipfile.ZipFile(archive) as wheel:
            found = False
            for member in wheel.infolist():
                path = Path(member.filename)
                if not path.parts or path.is_absolute() or ".." in path.parts or stat.S_ISLNK(member.external_attr >> 16):
                    return False
                if member.is_dir() or path.parts[0].endswith((".dist-info", ".data")):
                    continue
                target = lib / path
                if any((lib / part).is_symlink() for part in path.parents) or target.is_symlink():
                    return False
                if not target.is_file() or target.stat().st_size != member.file_size:
                    return False
                found = True
            return found
    except (OSError, zipfile.BadZipFile):
        return False


def _broken_off(folder, whole):
    """Did unpacking `whole` stop half way in `folder`? Then each file there is the start of its original, and none is foreign."""
    if folder.is_symlink() or not folder.is_dir():
        return False
    for path in folder.rglob("*"):
        if not path.is_symlink() and (path.is_dir() or (
                path.parent.name == "__pycache__" and path.suffix == ".pyc" and path.is_file())):
            continue
        original = whole / path.relative_to(folder)
        if path.is_symlink() or not original.is_file() or path.stat().st_size > original.stat().st_size:
            return False
        with path.open("rb") as part, original.open("rb") as full:
            while data := part.read(1 << 20):
                if full.read(len(data)) != data:
                    return False
    return True


def _unpack_wheel(home, item, log):
    """Extract a verified wheel into the shared lib folder. Its metadata folder moves last and marks it complete."""
    lib = paths.contained(home, item.path.parent.relative_to(home) / "lib")
    if sha(item.archive) != item.row["sha256"]:
        raise ValueError("Wheel SHA-256 changed after download")
    stage = paths.contained(home, lib.parent.relative_to(home) / (".unpack-" + secrets.token_hex(8)))
    stage.mkdir(parents=True)
    try:
        with zipfile.ZipFile(item.archive) as wheel:
            for member in wheel.infolist():
                parts = Path(member.filename).parts
                if not parts or ".." in parts or Path(member.filename).is_absolute() or stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError(f"Refusing wheel member {member.filename}")
            wheel.extractall(stage)
        if not (stage / item.wheel_info / "RECORD").is_file():
            raise ValueError(f"Wheel lacks {item.wheel_info}/RECORD")
        folders = sorted(stage.iterdir(), key=lambda p: (p.name == item.wheel_info, p.name))
        broken = []
        for folder in folders:
            if _broken_off(lib / folder.name, folder):
                broken.append(folder.name)
            elif os.path.lexists(lib / folder.name):
                raise ValueError(f"{(lib / folder.name).relative_to(home)} exists without {item.wheel_info}, "
                                 "existing folder preserved. Move it aside after review and install again")
        lib.mkdir(exist_ok=True)
        for folder in folders:
            if folder.name in broken:
                (lib / folder.name).rename(stage / (folder.name + ".broken-off"))
            folder.rename(lib / folder.name)
    finally:
        shutil.rmtree(stage)
    log.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "id": item.info["id"],
                          "unpacked": lib.relative_to(home).as_posix(), "sha256": item.row["sha256"],
                          "status": "verified"}, separators=(",", ":")) + "\n")


class Artifact:
    def __init__(self, home, models, row, deep=False, *, force=False):
        self.row, self.url = row, source(models, row)
        name = row["path"]
        self.path, self.mapping = target(home, name)
        location = _staged_location(home, self.path, row)
        if location:
            self.mapping = False
        self.unpack, self.archived = None, False
        # Keep all write destinations in the canonical installation.
        installed = location[1] if location and not self.path.is_file() else self.path
        size = row.get("bytes")
        self.fetch = row.get("archive") or row      # the pinned download: the file itself, or a zip that holds it
        self.part = self.path.with_name(self.path.name + (".zip" if row.get("archive") else "") + ".partial")
        self.offset = 0
        if installed.is_file():
            actual = installed.stat().st_size
            good = actual and (size is None or size == actual)
            if good and deep and "sha256" in row:
                verified, verified_size = weight_pins.file_digest(
                    home, installed, expected=row["sha256"], force=force)
                good = verified == row["sha256"] and (size is None or size == verified_size)
            self.state = "present" if good else "changed"
        elif location or self.path.exists() or self.path.is_symlink():
            self.state = "changed"
        else:
            self.state = "missing"
            if self.url and self.part.is_file() and not self.part.is_symlink():
                self.offset = min(self.part.stat().st_size, self.fetch["bytes"])
        if row.get("extract"):
            # A code archive counts as installed only once extracted with a receipt for this pin.
            self.unpack = paths.contained(home, row["extract"]["to"])
            if not self.unpack.is_relative_to(home / "packages") or row["extract"].get("format") != "tar.gz":
                raise ValueError(f"Invalid extract target {row['extract']['to']}")
            if self.state == "present" and not _unpacked(self.unpack, row):
                if os.path.lexists(self.unpack):
                    self.state = "changed"
                else:
                    self.state, self.offset, self.archived = "missing", size, True
        self.archive, self.wheel_info = installed, _wheel_info(name)
        if self.wheel_info and self.state == "present" and not any(
                _wheel_unpacked(installed, folder / "lib", self.wheel_info) for folder in (installed.parent, self.path.parent)):
            self.state, self.offset, self.archived = "missing", size, True
        part = models.component(row) if "sha256" in row else {}
        locked = getattr(models, "by_path", {}).get(name, {})
        if part and locked.get("sha256") == row["sha256"]:
            part = {**part, "id": locked["id"]}
        self.info = {"id": part.get("id", name), "group": row.get("group"),
                     "bytes": size, "state": self.state,
                     **{k: part.get(k, "unknown") for k in ("license", "commercial_use", "commercial_outputs")}}
        if self.unpack:
            self.info["extract"] = row["extract"]["to"]
        if location:
            self.info.update(storage=location[0], storage_path=str(location[1]), path=name)
        if self.offset and not self.archived:
            self.info["partial_bytes"] = self.offset
        self.stage = None if self.url else file_stage(row)
        if not self.url and not self.stage:
            self.info["local_only"] = True
        if self.mapping:
            self.info["mapping_needed"] = True

    @property
    def unavailable(self):
        """Missing, with neither a pinned URL nor a setup stage that installs it."""
        return self.state == "missing" and not self.url and not self.stage

    @property
    def download(self):
        return self.fetch["bytes"] - self.offset if self.state == "missing" and self.url else 0


LOCAL_MODEL_HELP = "Ask the model owner for the pinned file or select an installed compatible model"


class Plan:
    def __init__(self, home, models, steps, missing_packages, *, kinds=None,
                 components=(), deep=False, optional=False, force=False, check_tools=True):
        self.home, self.models, self.steps = home, models, list(steps or ())
        self._relief_inputs = {}
        self.kinds = list(dict.fromkeys(kinds or [s["kind"] for s in steps or ()]))
        self.req = self._dependencies(steps)
        for name in dict.fromkeys(components):
            if name in models.by_id:
                component_paths = [models.by_id[name]["path"]]
            elif name in models.groups:  # a locked group (e.g. siglip-so400m) names all its files
                component_paths = [r["path"] for r in models.groups[name]]
            else:
                raise ValueError(f"Unknown component {name}")
            self.req["files"].extend(next(r for r in models.rows if r["path"] == p) for p in component_paths)
        self.required, self.extra, self.tools = [], [], []
        self.model_needs = []
        for step in steps or ():
            discover = registry.hook(step["kind"], "missing_model_groups") if step["kind"] in registry.PLUGINS else None
            absent = list(discover(registry.normalize(step))) if discover else []
            for group, detail, fallback in [*absent, *block_needs.missing(step)]:
                rows = [r for r in models.rows if r["group"] == group]
                installable = rows and all(source(models, row) for row in rows)
                need = {"step": step.get("id", step["kind"]), "model": group, "detail": detail}
                if installable:
                    self.req["files"].extend(rows)
                    need["fix_cmd"] = shlex.join(["./art", "install", "--component", group])
                else:
                    need["fallback"] = fallback
                self.model_needs.append(need)
        seen, tool_ids = {}, set()

        def include(req, optional):
            for row in req["files"]:
                name = row["path"]
                if name in seen:
                    if seen[name] != row.get("sha256"):
                        raise ValueError(f"Conflicting model pins for {name}")
                    continue
                seen[name] = row.get("sha256")
                item = Artifact(home, models, row, deep and not optional, force=force)
                if optional:
                    item.info["optional"] = True
                (self.extra if optional else self.required).append(item)
            for tool in tools(home, req, missing_packages, models.tools) if check_tools else ():
                if tool["id"] not in tool_ids:
                    if optional:
                        tool["optional"] = True
                    self.tools.append(tool)
                    tool_ids.add(tool["id"])

        include(self.req, False)
        self.step_codecs = {}
        self.advice = []
        if check_tools:
            self.advice.extend(optional_setup(self.steps, home))
            if any(printprep_runtime.needs_geometry(step) for step in self.steps):
                python = printprep_runtime.worker_python(home)
                detail = printprep_runtime.worker_fault(python)
                timed_out = printprep_runtime.import_fault(python) == printprep_runtime.PROBE_TIMEOUT
                state = "unverified" if timed_out else "missing" if detail else "present"
                self.tools.append({"id": printprep_runtime.TOOL, "state": state,
                                   "provider": "setup" if printprep_runtime.can_setup() else "manual",
                                   "python": python, **({"detail": detail} if detail else {})})
            for step in self.steps:
                key = step.get("id", step["kind"])
                self.step_codecs.setdefault(key, set()).update(film_encode.required_encoders(step, home))
            codecs = {codec for group in self.step_codecs.values() for codec in group}
            if codecs and (exe := paths.find_command("ffmpeg", home=home)):
                for codec in sorted(codecs):
                    if film_encode.opens_encoder(exe, codec) is False:
                        self.tools.append({"id": f"ffmpeg encoder {codec}", "state": "missing", "provider": "setup"})
            for name in interpolate.environment_problems(steps) + rigging.problems(steps or [], home=home):
                self.tools.append({"id": name, "state": "missing", "provider": "setup"})
        if optional:
            variants = list(alternatives(steps))
            if variants:
                include(self._dependencies(variants), True)
        existing = next(p for p in (home, *home.parents) if p.is_dir())
        self.free = shutil.disk_usage(existing).free
        self.download = sum(i.download for i in self.required)
        self.disk = sum(i.row.get("bytes", 0) for i in self.required)
        self.missing_tools = [t["id"] for t in self.tools if t["state"] in {"missing", "unverified"} and not t.get("optional")]
        packages = {*self.req["packages"], *(tool["id"] for tool in self.tools if tool["id"] in CLI_PACKAGES)}
        self.missing_packages = [name for name in self.missing_tools if name in packages]
        stages = ({stage for tool in self.tools if tool["state"] == "missing" and not tool.get("optional")
                                    if (stage := setup_stage(tool["id"], self.req))}
                                   | {i.stage for i in self.required if i.state == "missing" and i.stage})
        if "voice" in stages and not (home / "comfyui/main.py").is_file():
            stages.add("comfy")
        if "cli" in stages and (home / "comfyui/main.py").is_file():
            stages.add("comfy")         # its environment is the one in use and lacks a package
        if "comfy" in stages:
            stages.discard("cli")
        self.setup_stages = sorted(stages)
        self.mapping = any(i.mapping for i in self.required)
        # The run checks each file against its digest, so a file nobody registered would stop it.
        self.unregistered = [i.row for i in self.required if i.state == "present" and i.row.get("own") and "sha256" not in i.row]
        unknown = {row["path"] for row in self.unregistered}
        self.problems = [i.row["path"] for i in self.required if i.state != "present" or i.mapping or i.row["path"] in unknown]
        self.problems.extend(self.missing_tools)
        self.problems.extend(f"{n['step']}: {n['model']}" for n in self.model_needs if "fallback" in n)

    def _relief_input(self, value):
        if value.startswith("$"):
            return None
        if value not in self._relief_inputs:
            try:
                if value.startswith("@"):
                    from runs import Bindings

                    path = Bindings(paths.code_root, self.home).bind(value)
                else:
                    path = paths.Store(paths.code_root, self.home).local(value)
            except (OSError, ValueError):
                path = None  # Unavailable sources are handled by input validation.
            self._relief_inputs[value] = path
        return self._relief_inputs[value]

    def _dependencies(self, steps):
        req = steer.dependencies(steps, self.models.rows)
        extra = [name for step in steps or () for name in relief_packages(step, self._relief_input)]
        if extra:
            req["packages"] = list(dict.fromkeys([*req["packages"], *extra]))
        return req

    def model_folders(self):
        return sorted({Path(item.row["path"]).parts[2] for item in self.required if item.mapping})

    def restart_notice(self):
        if not self.mapping:
            return None
        import comfy_server

        stop = "./art comfy stop"
        start = comfy_server.start_command(self.steps)
        if start is None:
            return None
        return {
            "folders": [f"models/{name}" for name in self.model_folders()],
            "detail": "ComfyUI reads new model search folders at startup. When idle, stop the managed server "
                      f"with {stop}, rerun the install to register the folders, then run {start}.",
            "stop_cmd": stop,
            "start_cmd": start,
        }

    def install_command(self):
        files = [i for i in self.required if i.state == "missing" and i.url]
        if not files:
            return None
        wanted = {i.row["path"] for i in self.required}
        standard = steer.dependencies(defaults(self.kinds), self.models.rows)["files"]
        if self.kinds and wanted == {r["path"] for r in standard}:
            chosen, seen = [], set()
            for kind in self.kinds:
                paths = {r["path"] for r in steer.dependencies(defaults([kind]), self.models.rows)["files"]}
                if paths - seen:
                    chosen.append(kind)
                    seen.update(paths)
            return shlex.join(["./art", "install", *chosen])
        if len(self.model_needs) == 1 and (need := self.model_needs[0]).get("fix_cmd"):
            if all(i.info["group"] == need["model"] for i in files):
                return need["fix_cmd"]
        if len(self.kinds) > 1:
            # A mixed job may only be missing the usual files of one kind.
            # Keep that kind's install command when it covers exactly the needed downloads.
            missing = {i.row["path"] for i in files}
            for kind in self.kinds:
                paths = {r["path"] for r in steer.dependencies(defaults([kind]), self.models.rows)["files"]}
                if missing <= paths <= wanted:
                    return shlex.join(["./art", "install", kind])
        # Omit prompts, source filenames, and settings unrelated to dependencies.
        names, listed = {}, {r["path"] for r in self.models.rows}
        for item in files:
            # One group name replaces its file IDs when the job needs the whole group.
            group = item.info["group"]
            rows = self.models.groups.get(group, []) if item.row["path"] in listed else []
            whole = group not in self.models.by_id and len(rows) > 1 and all(r["path"] in wanted for r in rows)
            names[group if whole else item.info["id"]] = None
        return shlex.join(["./art", "install", "--component", *names])

    def storage_error(self, storage=None):
        if self.download == 0:
            return None
        import setup_settings

        directories = {}
        for item in self.required:
            if item.download:
                folder = next(parent for parent in item.path.parents if parent.is_dir())
                directories[folder] = directories.get(folder, 0) + item.download
        volumes = {}
        for folder, count in directories.items():
            device = folder.stat().st_dev
            free = shutil.disk_usage(folder).free
            previous_folder, previous_free, previous_count = volumes.get(device, (folder, free, 0))
            if previous_free < free:
                folder, free = previous_folder, previous_free
            volumes[device] = (folder, free, previous_count + count)
        folder, free, count = min(volumes.values(), key=lambda row: row[1] - row[2])
        block = setup_settings.storage_block(storage if storage is not None else setup_settings.storage_facts(self.home),
                                             self.download, free_bytes=free, volume_bytes=count)
        if block and free < count:
            location = folder.relative_to(self.home).as_posix() if folder.is_relative_to(self.home) else str(folder)
            block["volume_path"] = location
            block["detail"] += f" Download location: {location}."
        return block

    def setup_command(self):
        if sys.platform == "win32" and any(manual_key(name) == NEWTON_PYTHON for name in self.missing_tools):
            return None  # Installing other dependencies cannot make the selected solver available.
        if printprep_runtime.STAGE in self.setup_stages:
            return printprep_runtime.setup_command(self.setup_stages)
        if self.setup_stages:
            return shlex.join(["./art", "setup", "--tools",
                               *(arg for name in self.setup_stages for arg in ("--stage", name))])
        return None

    def system_note(self, *, short=False):
        """Artpipe cannot install these, so say who can."""
        names = sorted({SYSTEM[name] for name in self.missing_tools if name in SYSTEM})
        if short and names:
            return "your system's package manager for " + ", ".join(names)
        return ("Install with your system's package manager (needs administrator rights): " + ", ".join(names)
                if names else None)

    def report(self):
        info = {"ok": True, "ready": not self.problems, "kinds": self.kinds,
                "models": [i.info for i in self.required + self.extra], "tools": self.tools,
                "download_bytes": self.download, "disk_bytes": self.disk, "free_bytes": self.free,
                "optional_download_bytes": sum(i.download for i in self.extra),
                "optional_disk_bytes": sum(i.row.get("bytes", 0) for i in self.extra)}
        if self.mapping and (self.home / "comfyui/main.py").is_file():
            info["mapping_fix_cmd"] = MAPPING_FIX
        if self.missing_tools:
            info["missing_tools"] = self.missing_tools
        if cmd := self.setup_command():
            info["setup_fix_cmd"] = cmd
        if note := self.system_note():
            info["system_packages"] = note
        if self.model_needs:
            info["model_needs"] = self.model_needs
        newton_detail = NEWTON_WINDOWS_UNSUPPORTED if sys.platform == "win32" else NEWTON_REQUIREMENT
        advice = [*self.advice, *({"detail": newton_detail} for name in self.missing_tools
                                  if manual_key(name) == NEWTON_PYTHON)]
        if advice:
            info["advice"] = advice
        if missing_local := [i.row["path"] for i in self.required if i.unavailable]:
            info["missing_local_models"] = missing_local
            info["local_model_fallback"] = LOCAL_MODEL_HELP
        if self.unregistered:
            info["unregistered_models"] = [row["path"] for row in self.unregistered]
        if self.problems:
            fix = self.fix()
            if fix:
                info["fix_cmd"] = fix
        return info

    def manual_command(self):
        cmds = list(dict.fromkeys(cmd for name in self.missing_tools if (cmd := manual_install(name))))
        if RELIEF_TEXT_PACKAGE in self.missing_tools:
            cmds.append(relief_text_install_command(self.home))
        if "mitsuba" in self.missing_tools:
            from workbench_jobs import fit_install_command

            cmds.append(fit_install_command(workbench_job=True))
        return " && ".join(cmds) if cmds else None

    def fix(self):
        if any(i.state == "changed" or i.unavailable for i in self.required):
            return None
        if self.unregistered:
            return " && ".join(filter(None, (*map(profiles.register_command, self.unregistered),
                                             self.install_command() if self.download else None)))
        if cmd := self.install_command():
            return cmd
        if any("fallback" in n for n in self.model_needs):
            return None
        if cmd := self.manual_command():
            return cmd
        return self.setup_command() if self.missing_tools or self.setup_stages else MAPPING_FIX

    def packages_note(self):
        """Which Python lacks which packages, or None. Another environment may well have them."""
        if not self.missing_packages:
            return None
        note = f"the Python looked at, {sys.executable}, has no {', '.join(self.missing_packages)}"
        if other := self.other_python():
            return f"{note}, but {other} has. Plan, doctor and run all use the Python that ARTPIPE_PYTHON names: set it to that one"
        return f"{note} (ARTPIPE_PYTHON names another)"

    def other_python(self):
        """ComfyUI's Python, when that is not this one and has every package this one lacks, else None."""
        venv = Path(self.home) / "comfyui/.venv"
        python = next((p for leaf in ("bin/python", "Scripts/python.exe") if (p := venv / leaf).is_file()), None)
        if not self.missing_packages or python is None or venv.resolve() == Path(sys.prefix).resolve():
            return None
        held = {entry.name.partition(".")[0] for folder in (*venv.glob("lib/python*/site-packages"), venv / "Lib/site-packages")
                if folder.is_dir() for entry in folder.iterdir()}
        return python if {name.partition(".")[0] for name in self.missing_packages} <= held else None

    def fixes(self):
        """Setup and install commands plus packages the system must supply."""
        return list(dict.fromkeys(filter(None, (self.setup_command(), self.fix(), self.system_note(short=True)))))

    def unregistered_only(self, step=None):
        """What to say when all that is lacking is the pin of a weight file on disk, else None."""
        lacking = set(self.problems if step is None else self.step_problems(step))
        rows = [row for row in self.unregistered if row["path"] in lacking]
        if not rows or lacking != {row["path"] for row in rows}:
            return None
        return ("the run stops at a weight file nobody registered: " + ", ".join(row["path"] for row in rows)
                + ". Register it with " + " && ".join(map(profiles.register_command, rows)) + ", then this step runs as it is")

    def step_problems(self, step):
        if not self.problems:
            return []
        key = step.get("id", step["kind"])
        req = self._dependencies([step])
        needed = ({r["path"] for r in req["files"]} | set(req["packages"]) | set(req["commands"])
                  | set(interpolate.environment_problems([step]))
                  | set(rigging.problems([step], home=self.home))
                  | {f"{n['step']}: {n['model']}" for n in self.model_needs if n.get("step") == key})
        needed.update(f"ffmpeg encoder {codec}" for codec in self.step_codecs.get(key, ()))
        if printprep_runtime.needs_geometry(step):
            needed.add(printprep_runtime.TOOL)
        # In a mixed job Turbo provides the encoder and VAE for stems and Base.
        # Checking those steps alone would instead look for separate files.
        if len(self.steps) > 1 and profiles.ace_parts(step):
            needed.add(profiles.relative_file("checkpoint", profiles.BASE["acestep"]["checkpoint"]))
        if req["blender"]:
            needed.update(("Blender", "Blender (probe timed out)"))
        if req["qwen"]:
            needed.add("qwen_tts")
        if req.get("ace_edit"):
            needed.add("packages/acestep")
        if any(r.get("group") == "multiview" for r in req["files"]):
            needed.add("packages/mvadapter")
        if any(r["path"].startswith("packages/audioqa/") for r in req["files"]):
            needed.add("packages/audioqa")
        if any(r["path"].startswith("comfyui/models/") for r in req["files"]):
            needed.add("comfyui")
        return [p for p in self.problems if p in needed]

    def _other_ways(self):
        """The ways a caller can name instead, for each step that lacks something."""
        import ways

        if {"PIL", "numpy"} & set(self.problems):       # every way needs these, so none is better off
            return ""
        named = []
        for step in self.steps:
            if ways.options(step) and self.step_problems(step) and not self.unregistered_only(step):
                named.append(ways.message(step, "it is not installed", home=self.home))
        return " ".join(named)

    def require(self):
        if not self.problems:
            return
        changed = [i.row["path"] for i in self.required if i.state == "changed"]
        unavailable = [i for i in self.required if i.unavailable]
        cmd = self.fix()
        if changed:
            msg = "Model digest mismatch: " + changed[0] + ". Existing file preserved"
        elif unavailable:
            msg = "Missing local model " + unavailable[0].row["path"] + ". " + LOCAL_MODEL_HELP
            if self.missing_tools:
                msg += ". Missing tools: " + ", ".join(self.missing_tools)
        elif self.unregistered:
            msg = "Not registered: " + ", ".join(row["path"] for row in self.unregistered) + ". The file is there; fix_cmd registers it, then this job runs as it is"
        elif local := next((n for n in self.model_needs if "fallback" in n), None):
            msg = f"{local['step']}: {local['detail']}. {local['fallback']}"
        elif cmd == MAPPING_FIX:
            msg = "Model paths need offline registration"
        else:
            names = ["PIL (Pillow)" if tool == "PIL" else tool for tool in self.missing_tools]
            if cmd and cmd.startswith("./art install"):
                names.append(f"models ({self.download} bytes)")
            # Files that come with a setup stage, not with the model download, have no other name.
            msg = "Missing " + ", ".join(names or self.problems)
            if note := self.system_note():
                msg += ". " + note
        if named := self._other_ways():
            msg += ". " + named
        exc = RuntimeError(msg)
        exc.code = "missing_dependencies"
        exc.download_bytes, exc.disk_bytes, exc.missing = self.download, self.disk, self.problems
        if cmd:
            exc.fix_cmd = cmd
        if setup_cmd := self.setup_command():
            exc.setup_fix_cmd = setup_cmd
        if self.model_needs:
            exc.model_needs = self.model_needs
        raise exc


def _open(request):
    """Civitai gives some files only to a login: the user's token goes to Civitai alone, never on to its file host."""
    import model_fetch

    if request.host != "civitai.com":
        return urlopen(request, timeout=90)
    request.add_header("User-Agent", model_fetch.USER_AGENT)
    if token := model_fetch.read_token("civitai"):
        request.add_header("Authorization", f"Bearer {token}")
    try:
        return model_fetch._opener().open(request, timeout=90)
    except HTTPError as exc:
        if exc.code not in (401, 403):
            raise
        raise PermissionError(f"Civitai gives this file only to a login (HTTP {exc.code}). Ask your user to put a token as civitai_token into "
                              f"{model_fetch.DEFAULT_SETTINGS}, or to download {request.full_url} to the path that the plan names") from None


def _transfer(item):
    """Resume only the requested interval, or restart if the server ignored Range."""
    size, offset = item.fetch["bytes"], item.offset
    if item.part.exists() and (item.part.stat().st_size > size or item.part.stat().st_nlink != 1):
        raise ValueError(f"Invalid partial file, preserved {item.part}")
    if offset == size:
        return 0
    request = Request(item.url, headers={"Accept-Encoding": "identity"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with _open(request) as response:
        if response.status == 206:
            expected = f"bytes {offset}-{size - 1}/{size}"
            if response.headers.get("Content-Range") != expected:
                raise ValueError("Unexpected Content-Range")
        elif response.status == 200:
            offset = 0
        else:
            raise ValueError(f"Unexpected HTTP status {response.status}")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != size - offset:
            raise ValueError(f"The server offers {offset + int(length)} bytes, the lock expects {size}. "
                             f"The source may have changed. Source: {item.url}")
        transferred = size - offset
        with item.part.open("ab" if offset else "wb") as output:
            while chunk := response.read(1024 * 1024):
                offset += len(chunk)
                if offset > size:
                    raise ValueError("Download exceeds pinned size")
                output.write(chunk)
        if offset != size:
            raise OSError(f"Incomplete download ({offset}/{size} bytes), rerun install to resume")
        return transferred


def _member(item):
    """Take the one pinned file out of a verified zip, reading no more than its pinned size."""
    import zipfile

    out = item.path.with_name(item.path.name + ".partial")
    out.unlink(missing_ok=True)      # a rest of an earlier try; a link there would lead the bytes to another file
    with zipfile.ZipFile(item.part) as archive, archive.open(item.fetch["member"]) as source, out.open("xb") as output:
        left = item.row["bytes"] + 1
        while left and (chunk := source.read(min(left, 1024 * 1024))):
            output.write(chunk)
            left -= len(chunk)
    if sha(out) != item.row["sha256"]:
        out.unlink()
        raise ValueError(f"{item.fetch['member']} in the archive differs from its pin")
    item.part.unlink()
    return out


def _download(home, item, log):
    path = paths.contained(home, item.path)
    if not path.is_relative_to(home / "models") and not path.is_relative_to(home / "packages"):
        raise ValueError(f"Invalid install target {path}")
    paths.contained(home, item.part)
    path.parent.mkdir(exist_ok=True, parents=True)
    record = {"time": datetime.now(timezone.utc).isoformat(), "id": item.info["id"],
              "source": item.url, "license": item.info["license"], "sha256": item.row["sha256"],
              "path": path.relative_to(home).as_posix(), "bytes": item.row["bytes"],
              "offset": item.offset, "status": "failed"}
    try:
        record["downloaded_bytes"] = _transfer(item)
        if sha(item.part) != item.fetch["sha256"]:
            item.part.unlink()
            raise ValueError("SHA-256 mismatch, partial discarded")
        whole = _member(item) if item.fetch is not item.row else item.part
        if path.exists() or path.is_symlink():
            raise ValueError("Target changed during download, existing file preserved")
        whole.replace(path)
        record["status"] = "verified"
        return record["downloaded_bytes"]
    except Exception as exc:
        fail = RuntimeError(f"Could not install {item.info['id']}: {exc}")
        fail.code = "download_failed"
        fail.fix_cmd = "./art install --component " + item.info["id"]
        raise fail from exc
    finally:
        log.write(json.dumps(record, separators=(",", ":")) + "\n")
        log.flush()


def _register(plan):
    """ComfyEnv owns snapshots, drift checks and the offline-only mapping update."""
    import comfy_env
    try:
        result = comfy_env.ensure_model_paths(plan.home, apply=True, model_folders=plan.model_folders())
        if not result.get("ok"):
            raise RuntimeError("ComfyUI model-path validation failed")
        return result
    except Exception as exc:
        notice = plan.restart_notice() if isinstance(exc, comfy_env.LiveServer) else None
        detail = notice["detail"] if notice else f"Model path setup requires offline ComfyEnv maintenance: {exc}"
        failure = RuntimeError(detail)
        failure.code = "model_paths"
        failure.fix_cmd = notice["stop_cmd"] if notice else MAPPING_FIX
        if notice:
            failure.model_paths_restart = notice
        raise failure from exc


def dry_run(plan):
    """Check required artifacts using local pins and installed bytes only."""
    checks, errors = [], []
    for item in plan.required:
        size, digest = item.row.get("bytes"), item.row.get("sha256")
        name = item.info["id"]
        licence = item.info["license"]
        checks.append({"id": name, "source": item.url or item.row.get("source"),
                       "bytes": size, "sha256": digest, "license": licence,
                       "state": item.state, "would_fetch_bytes": item.download})
        if type(size) is not int or size <= 0:
            errors.append(f"{name}: invalid pinned byte size")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            errors.append(f"{name}: missing or invalid SHA-256 pin")
        if not isinstance(licence, str) or licence.lower() in ("", "unknown", "unverified"):
            errors.append(f"{name}: licence is unverified")
        if item.state == "changed":
            errors.append(f"{name}: installed size or SHA-256 differs")
        if item.unavailable:
            errors.append(f"{name}: no reviewed pinned download URL")
    if block := plan.storage_error():
        errors.append(block["detail"])
    errors.extend(n["detail"] for n in plan.model_needs if "fallback" in n)
    report = plan.report()
    for step in plan.steps:
        if registry.hook(step["kind"], "workbench") and (fault := cad_python_fault(step)):
            report["ready"] = False
            report.setdefault("advice", []).append({"step": step.get("id", step["kind"]), "detail": fault})
    if plan.mapping and (plan.home / "comfyui/main.py").is_file():
        import comfy_env

        try:
            comfy_env._offline(plan.home)
        except comfy_env.LiveServer:
            if notice := plan.restart_notice():
                report["model_paths_restart"] = notice
        except (OSError, ValueError):
            pass  # The dry-run can still report the pins and the mapping requirement.
    if block:
        report["storage_error"] = block
    import ways
    if notes := ways.helper_notes(plan.steps):
        report["warnings"] = notes
    report.update(ok=not errors, dry_run=True, checks=checks, errors=errors, downloaded_bytes=0)
    return report


def prerequisite_action(info, setup_command=None):
    if storage := info.get("storage_error"):
        if command := storage.get("fix_cmd"):
            return {"next": command}
        return {"action": "free_disk", "message": storage["detail"]}
    if info.get("model_paths_restart") or info.get("server_probe") == "comfyui_busy":
        return {"next": "./art comfy health"}
    env = info.get("comfy_env") or {}
    if env.get("ok") is False and env.get("fix_cmd"):
        return {"next": env["fix_cmd"]}
    if setup_command:
        return {"next": setup_command}
    if advice := info.get("install_plan", {}).get("advice"):
        return {"advice": advice}
    return {}


def preview_action(info, home, command, after, *, user_confirmed):
    import setup_settings

    storage = info.get("storage_error")
    if not info["ok"] and (not storage or any(error != storage["detail"] for error in info.get("errors", ()))):
        return {"action": "review_install_errors", "message": "Resolve the reported pin or file errors before installing."}
    if action := prerequisite_action(info, info.get("setup_fix_cmd")):
        return action
    if info.get("system_packages"):
        return {"action": "install_system_packages", "message": info["system_packages"]}
    if info["download_bytes"]:
        permission = setup_settings.get("downloads", home=home)
        if permission == "ask_each_time":
            confirmed = f"{command} --user-confirmed"
            if user_confirmed:
                return {"next": confirmed}
            return {"action": "confirm_with_user", "confirm_cmd": confirmed,
                    "message": "Ask the owner to confirm this download before using confirm_cmd."}
        if permission == "no":
            return {"action": "downloads_disabled", "message": "Setup disables model downloads. Ask the owner how to proceed."}
        if permission != "yes" or setup_settings.get("model_storage_gb", home=home) is None:
            return {"next": "./art setup"}
        return {"next": command}
    if not info.get("ready"):
        if mapping := info.get("mapping_fix_cmd"):
            return {"next": mapping}
    return after


def preview_summary(info, details):
    """Keep short previews and make the original arrays available intact."""
    limit = 3
    large = {key: len(info.get(key, ())) for key in ("checks", "models", "tools", "errors") if len(info.get(key, ())) > limit}
    if not large:
        return info
    rows = info.get("checks") or info.get("models") or []
    out = {key: value for key, value in info.items() if key not in large}
    out.update(counts=large, details=details)
    if rows:
        out["preview"] = [{key: row[key] for key in ("id", "state") if key in row} for row in rows[:limit]]
        out["one_component"] = shlex.join(["./art", "install", "--dry-run", "--component", rows[0]["id"], "--full"])
    if "errors" in large:
        out["issues"] = info["errors"][:limit]
    return out


def require_download_permission(home, download_bytes, *, user_confirmed=False, command=None):
    if not download_bytes:
        return
    import model_fetch
    import setup_settings

    permission = setup_settings.get("downloads", home=home)
    if permission == "no":
        raise model_fetch.FetchPolicyError(
            "Model downloads are disabled by setup. Ask the owner to confirm answers with ./art setup.",
            code="downloads_disabled", action="ask_user", fix_cmd="./art setup")
    if permission == "ask_each_time" and not user_confirmed:
        raise model_fetch.FetchPolicyError(
            "Ask the owner to confirm this model download, then rerun with --user-confirmed.",
            code="confirm_download", action="confirm_with_user", confirm_flag="--user-confirmed",
            fix_cmd=command + " --user-confirmed" if command else None, download_bytes=download_bytes)


def install(build, home, event, *, register=True, user_confirmed=False, command=None):
    """Recheck after waiting so concurrent installs cannot download the same pin twice."""
    with render_lock(paths.contained(home, "data/artpipe/install.lock")):
        plan = build(deep=True)
        if (any(i.state == "changed" or i.unavailable for i in plan.required)
                or any("fallback" in n for n in plan.model_needs)):
            plan.require()
        if block := plan.storage_error():
            exc = RuntimeError(block["detail"])
            exc.code = "storage_limit_exceeded" if "fix_cmd" in block else block["code"]
            exc.fix_cmd = block.get("fix_cmd")
            exc.storage_error = block
            raise exc
        pending = [i for i in plan.required if i.state == "missing" and i.url]
        require_download_permission(home, plan.download, user_confirmed=user_confirmed,
                                    command=command or plan.install_command())
        mapping = None
        if plan.mapping and (home / "comfyui/main.py").is_file():
            if not register:
                raise ValueError(f"Model paths need offline registration. Run {MAPPING_FIX} before installing.")
            mapping = _register(plan)
            if any(i.mapping and paths.loader_path(home, i.row["path"]) != i.path for i in plan.required):
                raise RuntimeError("ComfyEnv did not register the required loader paths")
        log_path = paths.contained(home, LOG)
        downloaded = 0
        if pending:
            with log_path.open("a", encoding="utf-8") as log:
                for item in pending:
                    event(install=item.info["id"], download_bytes=item.download)
                    if not item.archived:
                        downloaded += _download(home, item, log)
                    if item.unpack:
                        _unpack(home, item, log)
                    if item.wheel_info:
                        if not item.archived:
                            item.archive = item.path
                        _unpack_wheel(home, item, log)
        report = build().report()
        report.update(installed=[i.info["id"] for i in pending], log=LOG if pending or log_path.exists() else None,
                      downloaded_bytes=downloaded)
        if mapping:
            report["model_paths"] = {k: mapping[k] for k in ("write_model_paths", "snapshot") if k in mapping}
        return report

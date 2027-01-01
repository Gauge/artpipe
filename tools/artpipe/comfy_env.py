"""Pin, stage and restore the local ComfyUI installation. No live server control."""
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

import comfy_canary
from comfy_launch import PYTHON
import comfy_model_links
import comfy_policy
import comfy_smoke
import portable
from paths import BOOTSTRAP_PLACEMENT, code_root, runtime_home as ROOT
from startup_env import REPORTING_OFF
from render_lock import render_lock


LOCK = "comfyui.lock.json"
CHANGES = "comfyui.changes.md"
PINS = "comfyui.requirements.txt"
PATHS = "extra_model_paths.yaml"
STATE = Path("data/artpipe/comfy")
GOLDEN_BEFORE = "golden-before.json"  # in a snapshot: what the change after it replaced


def _local(path):
    if path.resolve() != path:
        raise ValueError(f"Expected a local path without symlinks: {path}")
    return path


def _atomic(path, data):
    tmp = path.with_name("." + secrets.token_hex(12) + ".tmp")
    try:
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _json(obj):
    return (json.dumps(obj, indent=2) + "\n").encode()


def _run(*cmd, cwd=None, env=None, timeout=300):
    from diagnostics import remaining

    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=remaining(timeout), stdin=subprocess.DEVNULL)
    if p.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {(p.stderr or p.stdout)[-1200:].strip()}")
    return p.stdout


def _git(repo, *args):
    # Never kill a live checkout partway through writing its tracked files.
    timeout = None if args[0] in {"checkout", "worktree"} else 1800
    settings = ("-c", "core.longpaths=true", "-c", "core.autocrlf=false") if os.name == "nt" else ()
    return _run("git", "--no-optional-locks", "-c", "gc.auto=0", *settings, "-C", repo, *args,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, timeout=timeout).rstrip("\n")


def environment(root):
    """Child-process settings shared by setup and ComfyUI environment operations."""
    cache = _local(root / "data/artpipe/cache")
    tmp = _local(root / "data/artpipe/tmp")
    base = _local(root / STATE)
    tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for var in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "UV_PYTHON"):
        env.pop(var, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", **REPORTING_OFF,
               HOME=str(base / "home"), USERPROFILE=str(base / "home"),
               XDG_BIN_HOME=str(base / "bin"), XDG_DATA_HOME=str(base / "share"),
               XDG_CONFIG_HOME=str(base / "config"),
               TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp), XDG_CACHE_HOME=str(cache),
               HF_HOME=str(cache / "hf"), TORCH_HOME=str(cache / "torch"),
               UV_CACHE_DIR=str(cache / "uv"), UV_LINK_MODE="hardlink", UV_NO_CONFIG="1",
               UV_PYTHON_INSTALL_DIR=str(base / "python"), UV_PYTHON_BIN_DIR=str(base / "bin"),
               UV_HTTP_TIMEOUT="300")
    return env


def _uv(root, *args):
    # UV_HTTP_TIMEOUT bounds stalled network I/O. Installing tens of thousands
    # of hardlinks can take hours on a busy shared disk. Do not interrupt it.
    timeout = None if args[:2] == ("pip", "install") else 7200
    return _run("uv", *args, cwd=root, env=environment(root), timeout=timeout)


def _freeze(root, venv):
    python = venv / PYTHON
    if not python.is_file():
        raise ValueError(f"Missing venv interpreter: {python}")
    return _uv(root, "pip", "freeze", "--python", python)


def _digest(freeze):
    return hashlib.sha256(freeze.encode()).hexdigest()


def _location(root, path):
    resolved = path.resolve(strict=True)
    if resolved.is_relative_to(root):
        return resolved.relative_to(root).as_posix()
    if resolved.is_relative_to(Path.home()):
        return "~/" + resolved.relative_to(Path.home()).as_posix()
    return str(resolved)


def _base_python(root, python):
    if os.name == "nt":
        # Windows venv launchers are copies, so resolve() alone identifies the stub.
        path = _run(python, "-I", "-B", "-c", "import sys; print(sys._base_executable)", env=environment(root))
        return Path(path.strip()).resolve(strict=True)
    return python.resolve(strict=True)


def _name(value):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", value) or value == "__pycache__":
        raise ValueError(f"Invalid custom node name: {value}")
    return value


def _repo(path, expected, dirty, *, links=None):
    if not (path / ".git").exists():
        raise ValueError(f"Missing Git installation: {path.name}")
    remotes = _git(path, "remote").splitlines()
    url = _git(path, "remote", "get-url", "origin") if "origin" in remotes else expected.get("url")
    status = _git(path, "status", "--porcelain=v1", "--untracked-files=all")
    for line in status.splitlines():
        if links is not None and line == "?? " + PATHS:
            continue  # Managed separately by its full-content hash.
        # Stock zero-byte placeholders disappear behind the locked model links.
        name = Path(line[3:])
        if (links and line[:3] == " D " and name.parent.as_posix() in links
                and re.fullmatch(r"put_[a-z0-9_]+_here", name.name)):
            continue
        dirty.append(f"{path.name}: {line}")
    return {"url": url, "commit": _git(path, "rev-parse", "HEAD")}


def _model_config(root, stage=None, *, model_folders=()):
    """ComfyUI accepts JSON as YAML. Append the project store after local weights."""
    folders = set("""
        checkpoints configs loras vae text_encoders diffusion_models clip_vision style_models
        embeddings diffusers vae_approx controlnet gligen upscale_models latent_upscale_models
        hypernetworks photomaker classifiers model_patches audio_encoders background_removal
        frame_interpolation geometry_estimation optical_flow detection ipadapter
    """.split())
    aliases = {"clip": "text_encoders", "unet": "diffusion_models", "t2i_adapter": "controlnet",
               "ip_adapter": "ipadapter"}
    for name in model_folders:
        if name in ("custom_nodes", "base_path", "is_default") or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid model folder: {name}")
        folders.add(aliases.get(name, name))
    for base in (_local(root / "models"), root / "comfyui/models"):
        if base.is_dir():
            for path in base.iterdir():
                if path.name in ("custom_nodes", "base_path", "is_default") or not path.is_dir():
                    continue
                if not path.resolve().is_relative_to(root):
                    raise ValueError(f"External model directory: {path}")
                if re.fullmatch(r"[A-Za-z0-9_-]+", path.name):
                    folders.add(aliases.get(path.name, path.name))
    paths = {name: "models/" + name for name in sorted(folders)}
    for alias, key in aliases.items():
        paths[key] += "\nmodels/" + alias
    if stage:
        return _json({"installed": {"base_path": str(root / "comfyui"), **paths},
                      "artpipe": {"base_path": str(root), **paths}})
    return _json({"artpipe": {"base_path": "..", **paths}})


def _observe(root, expected, *, stray=None, read_only=False):
    core = _local(root / "comfyui")
    nodes = _local(core / "custom_nodes")
    venv = _local(core / ".venv")
    models = _local(core / "models")
    dirty, links, styles, files = [], {}, set(), {}
    if models.is_dir():
        for path, is_link in portable._scan(models):
            if is_link:
                rel = path.relative_to(core).as_posix()
                try:
                    target = path.resolve(strict=True)
                except (OSError, RuntimeError) as exc:
                    dirty.append(f"Cannot resolve model link target for {rel}: {os.readlink(path)} ({exc})")
                    continue
                placement = comfy_model_links.placement(root, target)
                style = "absolute" if os.path.isabs(os.readlink(path)) else "relative"
                if target.is_file():
                    files[rel] = {"target": placement, "style": style}
                    if stray is not None:
                        stray[path.relative_to(root).as_posix()] = placement
                    continue
                links[rel] = placement
                styles.add(style)
    source = _repo(core, expected["comfyui"], dirty, links=links)
    installed = {}
    tracked = set(_git(core, "ls-files", "custom_nodes").splitlines())
    if nodes.is_dir():
        for path in sorted(nodes.iterdir()):
            if path.name == "__pycache__" or path.relative_to(core).as_posix() in tracked:
                continue
            if path.is_symlink() or (path.is_dir() and not (path / ".git").exists()):
                dirty.append(f"Unmanaged custom node: {path.name}")
            elif path.is_dir():
                name = _name(path.name)
                installed[name] = _repo(path, expected["custom_nodes"].get(name, {}), dirty)
            elif path.suffix == ".py":
                dirty.append(f"Unmanaged custom node: {path.name}")
    python = venv / PYTHON
    if read_only:
        if not python.is_file():
            raise ValueError(f"Missing venv interpreter: {python}")
        env = {**os.environ, "UV_NO_CONFIG": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        freeze = _run("uv", "--no-cache", "pip", "freeze", "--python", python, cwd=root, env=env)
    else:
        env = environment(root)
        freeze = _freeze(root, venv)
    version = _run(python, "-I", "-B", "-c", "import platform;print(platform.python_version())",
                   env=env).strip()
    config = _local(core / PATHS)
    actual = {"comfyui": source, "custom_nodes": installed,
              "extra_model_paths_sha256": hashlib.sha256(config.read_bytes()).hexdigest() if config.exists() else None,
              "python": {"version": version, "executable": _location(root, _base_python(root, python))},
              "pip_freeze_sha256": _digest(freeze),
              "model_link_style": next(iter(styles)) if len(styles) == 1 else ("mixed" if styles else "none"),
              "model_file_links": files, "local_model_links": links}
    if "licenses" in expected:
        # Reviewed licence facts are lock metadata, carried through snapshots and switches.
        actual["licenses"] = deepcopy(expected["licenses"])
    if "releases" in expected:
        actual["releases"] = deepcopy(expected["releases"])
    return actual, freeze, dirty


def _drift(expected, actual, dirty):
    result = {}
    if dirty:
        result["dirty"] = dirty[:30]
    for key, value in actual.items():
        if key in ("custom_nodes", "local_model_links", "model_file_links", "python", "comfyui"):
            old = expected.get(key, {})
            for name in sorted(old.keys() | value.keys()):
                if old.get(name) != value.get(name):
                    result[key + "." + name] = {"expected": old.get(name), "actual": value.get(name)}
        elif expected.get(key) != value:
            result[key] = {"expected": expected.get(key), "actual": value}
    return result


# Where this machine keeps its Python, links and model paths. Selfcontain may record them, and only them.
PLACEMENT = ("python.executable", "model_link_style", "extra_model_paths_sha256",
             "model_file_links.", "local_model_links.")
PINNED = ("comfyui", "custom_nodes", "pip_freeze_sha256")


def _allowed(key, keys):
    return any(key == k or (k.endswith(".") and key.startswith(k)) for k in keys)


def _lock_path(root, *, write=False):
    overlay = root / STATE / LOCK
    if overlay.exists() or (write and (root / BOOTSTRAP_PLACEMENT).exists()):
        return _local(overlay)
    return _local(root / LOCK)


def _shipped(root):
    """Pins in the shipped lock that a local lock (data/artpipe/comfy) records differently."""
    overlay, shipped = root / STATE / LOCK, root / LOCK
    if not overlay.exists() or not shipped.is_file():
        return []
    local, base = json.loads(_local(overlay).read_text()), json.loads(_local(shipped).read_text())
    return [k for k in PINNED if local.get(k) != base.get(k)]


def _pinned(root):
    """The lock this Artpipe version ships."""
    lock = root / LOCK
    return json.loads(_local(lock if lock.is_file() else code_root / LOCK).read_text())


def _installed_torch(root):
    """The version from the package folder's name. Nothing is run or written."""
    folders = (root / "comfyui/.venv").glob("[Ll]ib/**/site-packages/torch-*.dist-info") if os.name == "nt" else (
        root / "comfyui/.venv/lib").glob("python*/site-packages/torch-*.dist-info")
    return next((p.name.removeprefix("torch-").removesuffix(".dist-info") for p in folders), None)


def _behind(root):
    """(installed release, pinned release) when the ComfyUI here is one that an earlier Artpipe version pinned.

    Releases of one ComfyUI commit differ in their packages, told apart by `torch`."""
    if not (root / "comfyui/.git").exists():
        return None
    lock = _pinned(root)
    rows = lock.get("releases", [])
    pinned = next((i for i in reversed(range(len(rows))) if rows[i]["commit"] == lock["comfyui"]["commit"]
                   and rows[i]["pip_freeze_sha256"] == lock["pip_freeze_sha256"]), None)
    if pinned is None:
        return None
    try:
        head = _git(root / "comfyui", "rev-parse", "HEAD").strip()
    except RuntimeError:
        return None                                     # the inspection reports a broken checkout
    same = [i for i, row in enumerate(rows) if row["commit"] == head]
    if len(same) > 1:
        torch = _installed_torch(root)
        same = [i for i in same if rows[i].get("torch") == torch] or same
    return (rows[same[-1]], rows[pinned]) if same and same[-1] < pinned else None


def _offer(root):
    if not (found := _behind(root)):
        return None
    old, new = found
    names = [row["version"] + (f" with PyTorch {row['torch']}" if row.get("torch") else "") for row in found]
    command, consent = f"./art comfy update --to {new['commit']}", ""
    if old["commit"] == new["commit"]:                  # only the packages differ, and those need the owner's word
        command += f" --packages {PINS} --approve NOTE"
        consent = " NOTE is the owner's approval of the new packages."
    return {"installed": names[0], "pinned": names[1], "check": command,
            "apply": ["./art comfy stop", command + " --apply", "./art comfy start"],
            "message": f"ComfyUI {names[0]} is installed and keeps working. This Artpipe version is tested with {names[1]}. "
                       f"To update: {command} tries it without changing anything; then, while nothing renders, "
                       f"./art comfy stop and the same command with --apply. ./art comfy rollback undoes it.{consent}"}


def _read(root):
    lock = _lock_path(root)
    receipt = root / BOOTSTRAP_PLACEMENT
    bootstrapped = lock == root / LOCK and receipt.exists()
    expected = json.loads((code_root / LOCK if bootstrapped and not lock.exists() else lock).read_text())
    if lock == root / LOCK and (found := _behind(root)):      # a new Artpipe over an older install: that one's own pins hold
        expected["comfyui"]["commit"], expected["pip_freeze_sha256"] = found[0]["commit"], found[0]["pip_freeze_sha256"]
    if bootstrapped:
        placement = json.loads(_local(receipt).read_text())
        expected["python"]["executable"] = placement["python_executable"]
        if os.name == "nt" and "windows_packages" in placement:
            expected["pip_freeze_sha256"] = _windows_package_lock()[placement["windows_packages"]]["pip_freeze_sha256"]
        expected.update(extra_model_paths_sha256=placement["extra_model_paths_sha256"],
                        model_link_style="none", local_model_links={}, model_file_links={})
    return expected


def _pin_drift(root, state):
    path = _local(root / PINS)
    if path.exists():
        digest = _digest(path.read_text())
        expected = state["pip_freeze_sha256"]
        if os.name == "nt" and expected in {row["pip_freeze_sha256"] for row in
                                             (_windows_package_lock()["cpu"], _windows_package_lock()["cuda"])}:
            expected = _pinned(root)["pip_freeze_sha256"]
        if digest != expected and not (
                _behind(root) and digest == _pinned(root)["pip_freeze_sha256"]):     # the file came with a newer Artpipe
            return {PINS: {"expected": expected, "actual": digest}}
    return {}


def verify(root=ROOT, *, details=False, read_only=False):
    try:
        expected = _read(root)
        stray = {}
        actual, _, dirty = _observe(root, expected, stray=stray, read_only=read_only)
        drift = _drift(expected, actual, dirty)
        drift.update(_pin_drift(root, expected))
        result = {"ok": not drift, "drift": drift, "stray_model_links": stray}
        if _lock_path(root) != root / LOCK:
            result["lock"] = _lock_path(root).relative_to(root).as_posix()
            if differs := _shipped(root):
                result["shipped_lock_differs"] = differs
        if offer := _offer(root):
            result["update"] = offer
        if details:
            result["installed"] = actual
            result["python_in_root"] = _base_python(root, root / "comfyui/.venv" / PYTHON).is_relative_to(root)
        return result
    except (TimeoutError, subprocess.TimeoutExpired):
        if read_only:
            raise TimeoutError("ComfyUI environment probe timed out") from None
        return {"ok": False, "drift": {"inspection": "ComfyUI environment probe timed out"}}
    except Exception as exc:
        if not (root / "comfyui/.git").exists():
            cmd = "./art setup --tools --stage comfy"
            return {"ok": False,
                    "error": f"ComfyUI is not installed here. Install it with {cmd}.",
                    "fix_cmd": cmd, "next": cmd,
                    "drift": {"inspection": str(exc)}}
        return {"ok": False, "drift": {"inspection": str(exc)}}


def _clean(root, *, allow_drift=False, allow_keys=(), allowed=None):
    """The installation as observed, refusing to go on when it differs from the lock.

    `allow_keys` names drift entries the caller exists to repair (an offline model-path registration repairs
    `extra_model_paths_sha256`); a key ending in "." covers its entries. Anything else, or any dirty file,
    still refuses. A dict passed as `allowed` receives the accepted entries."""
    expected = _read(root)
    actual, freeze, dirty = _observe(root, expected)
    drift = _drift(expected, actual, dirty)
    drift.update(_pin_drift(root, expected))
    blocking = {k: v for k, v in drift.items() if not _allowed(k, allow_keys)}
    if dirty or (blocking and not allow_drift):
        raise ValueError(f"Refusing to change installation with drift: {json.dumps(blocking or drift)}")
    if allowed is not None:
        allowed.update((k, v) for k, v in drift.items() if _allowed(k, allow_keys))
    return actual, freeze


def _fetch(repo, source, ref):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_./+-]*", ref) or ".." in ref:
        raise ValueError(f"Invalid Git ref: {ref}")
    _git(repo, "fetch", "--quiet", "--no-tags", "--depth=1", source, ref)
    return _git(repo, "rev-parse", "--verify", "FETCH_HEAD^{commit}")


def _store(root, path, commit):
    """Keep reachable Git objects independently of changes to the live checkout."""
    if not re.fullmatch("[0-9a-f]{40,64}", commit):
        raise ValueError("Expected a pinned Git commit")
    repo = _local(root / STATE / "repositories" / (commit + ".git"))
    if not repo.exists():
        if path is None:
            raise ValueError(f"Missing local snapshot repository: {commit}")
        repo.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=repo.parent) as folder:
            tmp = Path(folder) / "git"
            _git(repo.parent, "init", "--quiet", "--template=", "--bare", tmp)
            if _fetch(tmp, path, commit) != commit:
                raise ValueError("Unexpected Git commit")
            _git(tmp, "update-ref", "refs/heads/snapshot", commit)
            tmp.rename(repo)
    if _git(repo, "rev-parse", "--verify", "refs/heads/snapshot^{commit}") != commit:
        raise ValueError("Missing saved Git commit")
    return repo


def _snapshot(root, state, freeze):
    core = root / "comfyui"
    links = comfy_model_links.capture(root, state)
    _store(root, core, state["comfyui"]["commit"])
    for name, node in state["custom_nodes"].items():
        _store(root, core / "custom_nodes" / _name(name), node["commit"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ-") + secrets.token_hex(4)
    folder = _local(root / STATE / "snapshots" / stamp)
    folder.mkdir(parents=True)
    _atomic(folder / "requirements.txt", freeze.encode())
    if state["extra_model_paths_sha256"]:
        _atomic(folder / PATHS, _local(core / PATHS).read_bytes())
    python = core / ".venv" / PYTHON
    links["python"] = os.readlink(python) if python.is_symlink() else None
    _atomic(folder / "links.json", _json(links))
    cfg = core / ".venv/pyvenv.cfg"
    if cfg.is_file():
        _atomic(folder / "pyvenv.cfg", cfg.read_bytes())
    voice = _local(root / STATE / "qwen.json")
    _atomic(folder / "qwen.json", voice.read_bytes() if voice.exists() else _json(None))
    _atomic(folder / LOCK, _json(state))
    # Write the receipt last so an interrupted snapshot can never be selected.
    _atomic(folder / "receipt.json", _json({
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()
    }))
    return folder


def snapshot(root=ROOT):
    with render_lock(_local(root / STATE / "environment.lock")):
        state, freeze = _clean(root, allow_drift=True)
        folder = _snapshot(root, state, freeze)
        return {"ok": True, "snapshot": folder.name, "path": folder.relative_to(root).as_posix(),
                "pip_freeze_sha256": state["pip_freeze_sha256"]}


def _source(root, url):
    if not url:
        raise ValueError("Repository has no URL. Use a local commit hash.")
    parsed = urlsplit(url)
    if parsed.scheme == "https" and parsed.hostname and not (
            parsed.username or parsed.password or parsed.query or parsed.fragment):
        return url
    path = Path(parsed.path).resolve()
    if parsed.scheme in ("", "file") and path.is_relative_to(root) and path.is_dir():
        return str(path)
    raise ValueError("Use an HTTPS repository without credentials or a local project repository")


def _node_ref(root, nodes, spec, action):
    url, sep, ref = spec.rpartition("@")
    if not sep or not ref:
        raise ValueError("Expected URL@REF")
    if action == "update" and url in nodes:
        return url, ref
    url = _source(root, url)
    name = _name(Path(urlsplit(url).path).name.removesuffix(".git"))
    if action == "add":
        if name in nodes or (root / "comfyui/custom_nodes" / name).exists():
            raise ValueError(f"Node already installed: {name}")
        nodes[name] = {"url": url}
    elif name not in nodes or nodes[name]["url"] != url:
        raise ValueError(f"Node URL does not match lock: {name}")
    return name, ref


def _checkout(root, scratch, path, live, pin, ref):
    # A private Git directory avoids even a .git/worktrees write on the live repo.
    repo = scratch / (path.name + ".git")
    _git(scratch, "init", "--quiet", "--template=", "--bare", repo)
    source = None
    if live.exists() and (not pin.get("url") or re.fullmatch("[0-9a-f]{7,64}", ref)):
        try:
            ref = _git(live, "rev-parse", "--verify", ref + "^{commit}")
            source = live
        except RuntimeError:
            pass
    if source:
        # Borrow immutable objects only. Repacking a shallow repo over the
        # local transport can cost minutes on a shared disk. All refs, indexes
        # and worktree metadata still belong to the disposable Git directory.
        objects, shallow = (Path(p) for p in _git(
            source, "rev-parse", "--path-format=absolute", "--git-path", "objects",
            "--git-path", "shallow").splitlines())
        if not objects.resolve().is_relative_to(root):
            raise ValueError("Git objects outside project")
        info = repo / "objects/info"
        info.mkdir(exist_ok=True)
        _atomic(info / "alternates", os.fsencode(objects) + b"\n")
        if shallow.exists():
            _atomic(repo / "shallow", shallow.read_bytes())
        commit = ref
    else:
        commit = _fetch(repo, _source(root, pin.get("url")), ref)
    _git(repo, "worktree", "add", "--quiet", "--detach", path, commit)
    pin["commit"] = commit


def _pending(root, python, freeze):
    key = _digest(str(Path(python).resolve(strict=True)) + "\n" + freeze)
    return _local(root / STATE / ("venv-" + key + ".partial"))


def _new_venv(root, dest, python, freeze):
    # On slow volumes, resume only an interrupted bootstrap with identical
    # interpreter and package pins. Never recycle a venv that ran candidate code.
    pending = _pending(root, python, freeze)
    if pending.exists():
        if _base_python(root, pending / PYTHON) != Path(python).resolve(strict=True):
            raise ValueError("Interrupted venv has a different interpreter")
        pending.rename(dest)
        # uv installs the embedded help tree before its wheel metadata. On a
        # resumed install, replacing thousands of stale links can be far slower
        # than installing into an empty directory. Keep incomplete data outside
        # Python's search path until the disposable checkout is cleaned up.
        for site in dest.glob("lib/python*/site-packages"):
            docs = _local(site / "comfyui_embedded_docs")
            if docs.is_dir() and not list(site.glob("comfyui_embedded_docs-*.dist-info")):
                docs.rename(dest.with_name(".interrupted-docs-" + secrets.token_hex(8)))
    else:
        _uv(root, "venv", "--no-project", "--relocatable", "--python", python, dest)
    try:
        _populate(root, dest, freeze)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        dest.rename(pending)
        raise
    if _freeze(root, dest) != freeze:
        raise ValueError("Recreated venv differs from the pip freeze lock")


def _populate(root, dest, freeze):
    # CUDA-local versions are only on PyTorch's own index. Never search that
    # index for unrelated dependencies from the snapshot.
    groups = {}
    for line in freeze.splitlines():
        match = re.fullmatch(r"(?:torch|torchvision|torchaudio)==[0-9.]+\+(cu\d+|cpu)", line)
        groups.setdefault(match[1] if match else "pypi", []).append(line)
    with tempfile.TemporaryDirectory(dir=root / STATE) as tmp:
        for index, lines in groups.items():
            print(json.dumps({"comfy": "install", "index": index, "pins": len(lines)}),
                  file=sys.stderr, flush=True)
            req = Path(tmp) / (index + ".txt")
            req.write_text("\n".join(lines) + "\n")
            args = [] if index == "pypi" else ["--index-url", "https://download.pytorch.org/whl/" + index]
            if os.name == "nt":
                args.append("--only-binary=:all:")
            _uv(root, "pip", "install", "--python", dest / PYTHON, "--no-deps", "-r", req, *args)


def _init_repo(dest, source, commit):
    _git(dest.parent, "init", "--quiet", "--template=", dest)
    if _fetch(dest, source, commit) != commit:
        raise ValueError("Unexpected Git commit")
    _git(dest, "checkout", "--quiet", "--detach", commit)


def _windows_package_lock():
    lock = json.loads((code_root / "setup.lock.json").read_text(encoding="utf-8"))
    return lock["windows-x86_64"]["comfy"]


def _windows_freeze(pins, flavor):
    lock = _windows_package_lock()
    skip = set(lock["without_windows_wheels"])
    if flavor == "cpu":
        skip.update(lock["cpu_only_skip"])
    rows = []
    for line in pins.splitlines(keepends=True):
        name = line.partition("==")[0]
        if name in skip:
            continue
        if flavor == "cpu" and name in ("torch", "torchaudio", "torchvision"):
            line = line.replace("+cu130", "+cpu")
        rows.append(line)
    freeze = "".join(rows)
    if _digest(freeze) != lock[flavor]["pip_freeze_sha256"]:
        raise ValueError("The Windows packages do not match their freeze pin")
    return freeze


def bootstrap(root, python):
    """Install a frozen, independent runtime in an empty slot for Artpipe setup."""
    root = Path(root).resolve(strict=True)
    python = Path(python).resolve(strict=True)
    if not python.is_relative_to(root):
        raise ValueError("Setup requires a project-local Python")
    with render_lock(_local(root / STATE / "environment.lock")):
        live = _local(root / "comfyui")
        if live.exists():
            raise ValueError("ComfyUI already exists. Use verify or update.")
        target = _read(root if _lock_path(root).exists() else code_root)
        pins = _local(root / PINS if (root / PINS).exists() else code_root / PINS).read_text()
        if _digest(pins) != target["pip_freeze_sha256"]:
            raise ValueError(f"{PINS} does not match {LOCK}")
        freeze, flavor = pins, None
        if os.name == "nt":
            from setup_runtime import template_cards

            flavor = "cuda" if template_cards(root) else "cpu"
            freeze = _windows_freeze(pins, flavor)
        version = _run(python, "-I", "-B", "-c", "import platform;print(platform.python_version())",
                       env=environment(root)).strip()
        if version != target["python"]["version"]:
            raise ValueError(f"Setup requires Python {target['python']['version']}")
        with tempfile.TemporaryDirectory(prefix="setup-", dir=root / STATE) as tmp:
            stage = Path(tmp) / "comfyui"
            pin = target["comfyui"]
            _init_repo(stage, _source(root, pin["url"]), pin["commit"])
            nodes = _local(stage / "custom_nodes")
            nodes.mkdir(exist_ok=True)
            for name, pin in target["custom_nodes"].items():
                dest = _local(nodes / _name(name))
                if dest.exists():
                    raise ValueError(f"Conflicting upstream custom node: {name}")
                _init_repo(dest, _source(root, pin["url"]), pin["commit"])
            _new_venv(root, _local(stage / ".venv"), python, freeze)
            if _local(stage / PATHS).exists():
                raise ValueError("Review upstream extra_model_paths.yaml before setup")
            with ExitStack() as undo:
                _move(undo, stage, live)
                config = _model_config(root)
                _atomic(live / PATHS, config)
                placement = {"python_executable": _location(root, python),
                             "extra_model_paths_sha256": hashlib.sha256(config).hexdigest()}
                if flavor:
                    placement["windows_packages"] = flavor
                if not (root / PINS).exists():
                    _optional_file(undo, root / PINS, pins.encode())
                _optional_file(undo, root / BOOTSTRAP_PLACEMENT, _json(placement))
                report = verify(root, details=True)
                if not report["ok"]:
                    raise ValueError(f"Setup verification failed: {report['drift']}")
                undo.pop_all()
            return report


def review_repository(root, name, url, path, *, scan=True):
    """Licence, origin and script findings for one staged checkout. Reads files only."""
    registry = comfy_policy.catalog(root / "comfyui")
    review = {"name": name, "url": url, "license": comfy_policy.classify_license(path),
              "origin": comfy_policy.origin(url, root, registry)}
    if scan:
        review["scan"] = comfy_policy.scan(path)
    return review


def dependency_dry_run(root, python, requirements, freeze, *, core=False):
    """Resolve requirements against a venv without installing. Changes to installed packages need
    approval; ComfyUI's own frontend and template packages may move with a core update."""
    report = {"requirements": [Path(p).parent.name + "/" + Path(p).name for p in requirements],
              "changes": [], "reasons": []}
    if not requirements:
        return report
    cmd = ["uv", "pip", "install", "--dry-run", "--python", str(python),
           *[a for p in requirements for a in ("-r", str(p))]]
    p = subprocess.run(cmd, cwd=root, env=environment(root), capture_output=True, text=True,
                       timeout=1800, stdin=subprocess.DEVNULL)
    text = (p.stdout or "") + (p.stderr or "")
    report["resolver"] = [line.strip() for line in text.splitlines() if line.strip()][-12:]
    if p.returncode:
        report["reasons"].append("dependency resolution failed: " + text.strip()[-400:])
        return report
    removed, added = comfy_policy.parse_dry_run(text)
    if core:
        owned = re.compile(r"comfyui[-_].+|comfy[-_].+")
        moved = {k for k in added if owned.fullmatch(k)}
        report["comfyui_packages"] = sorted(moved)
        removed = {k: v for k, v in removed.items() if k not in moved}
        added = {k: v for k, v in added.items() if k not in moved}
    rows, reasons = comfy_policy.dependency_changes(removed, added, comfy_policy.freeze_pins(freeze))
    report.update(changes=rows, reasons=reasons)
    return report


def package_pins(freeze, path):
    """A complete pins file in `uv pip freeze` form and its gate report against the installed pins."""
    text = Path(path).read_text(encoding="utf-8")
    for line in text.splitlines():
        if not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+", line):
            raise ValueError(f"Expected NAME==VERSION on every line of {path}: {line[:80]}")
    old, new = comfy_policy.freeze_pins(freeze), comfy_policy.freeze_pins(text)
    rows, reasons = comfy_policy.dependency_changes({k: v for k, v in old.items() if new.get(k) != v},
                                                    {k: v for k, v in new.items() if old.get(k) != v}, old)
    return text, {"requirements": [Path(path).name], "changes": rows, "reasons": reasons}


def _stage(root, scratch, state, freeze, to, nodes, action, *, approve=None, packages=None):
    core = root / "comfyui"
    stage = scratch / "comfyui"
    target = deepcopy(state)
    _checkout(root, scratch, stage, core, target["comfyui"], to)
    old, new = state["custom_nodes"], target["custom_nodes"]
    refs = {name: pin["commit"] for name, pin in new.items()}
    for spec in (list(new) if nodes == [] else nodes or []):
        if action == "update" and "@" not in spec:
            spec += "@HEAD"
        name, ref = _node_ref(root, new, spec, action)
        if action == "remove":
            if not old[name]["commit"].startswith(ref) or len(ref) < 7:
                raise ValueError("Remove requires the currently locked commit")
            del new[name]
        else:
            refs[name] = ref
    _local(stage / "custom_nodes").mkdir(exist_ok=True)
    requirements = []
    core_changed = target["comfyui"] != state["comfyui"]
    if core_changed:
        requirements.append(stage / "requirements.txt")
    reviews = []
    for name, pin in new.items():
        path = Path("custom_nodes") / _name(name)
        _checkout(root, scratch, stage / path, core / path, pin, refs[name])
        if old.get(name) != pin:
            requirements.append(stage / path / "requirements.txt")
            reviews.append(review_repository(root, name, pin["url"], stage / path))
    if core_changed:
        reviews.insert(0, review_repository(root, "comfyui", target["comfyui"]["url"], stage, scan=False))
    licenses = target.setdefault("licenses", {"comfyui": None, "nodes": {}})
    licenses.setdefault("nodes", {})
    for name in old.keys() - new.keys():
        licenses["nodes"].pop(name, None)
    for review in reviews:
        entry = {**review["license"], "origin": review["origin"]}
        entry.pop("source", None)
        if review["name"] == "comfyui":
            licenses["comfyui"] = entry
        else:
            licenses["nodes"][review["name"]] = entry
    venv = _local(stage / ".venv")
    req = [p for p in requirements if _local(p).is_file()]
    pinned = None
    if packages:
        freeze, pinned = package_pins(freeze, packages)
        gate = {"reviews": reviews, "dependencies": pinned, **comfy_policy.decide(reviews, pinned)}
        if gate["decision"] == "approval" and not approve:
            return stage, target, gate      # before anything is downloaded
    _new_venv(root, venv, core / ".venv" / PYTHON, freeze)
    deps = dependency_dry_run(root, venv / PYTHON, req, freeze, core=core_changed)
    if pinned:
        deps = {**deps, "requirements": pinned["requirements"] + deps["requirements"],
                "changes": pinned["changes"] + deps["changes"], "reasons": pinned["reasons"] + deps["reasons"]}
    gate = {"reviews": reviews, "dependencies": deps,
            **comfy_policy.decide(reviews, deps, comfy_policy.requirement_flags(req))}
    if gate["decision"] == "approval" and not approve:
        return stage, target, gate
    if req:
        _uv(root, "pip", "install", "--python", venv / PYTHON, *[a for p in req for a in ("-r", p)])
    target["pip_freeze_sha256"] = _digest(_freeze(root, venv))
    _atomic(_local(stage / PATHS), _model_config(root, stage))
    return stage, target, gate


def _configured_local_port():
    """The configured ComfyUI port when it is the local managed server (./art config); a remote one is not ours."""
    import art_config
    info = art_config.comfy()
    return (info["port"],) if info["local"] else ()


class LiveServer(ValueError):
    """The model search paths cannot change while ComfyUI is running."""


def _running_from(root):
    """PIDs of servers started from this installation, on any port and also without a record. Linux only."""
    main, found = root / "comfyui/main.py", []
    for folder in Path("/proc").glob("[0-9]*"):
        try:
            args = (folder / "cmdline").read_bytes().decode(errors="replace").split("\0")[:8]
            if any(arg.endswith("main.py") and (folder / "cwd").resolve() / arg == main for arg in args):
                found.append(int(folder.name))
        except OSError:
            continue        # it ended, or belongs to somebody else
    return found


def _offline(root):
    from broker import owner_exited

    # Never send stop, cancel or queue edits, even when the server appears idle.
    ports = set(_configured_local_port()) or {8188}
    for port in sorted(ports):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                err = LiveServer(f"Live server on port {port}. Stop it when idle with ./art comfy stop before applying.")
                err.fix_cmd = err.next = "./art comfy stop"
                raise err
        except ConnectionRefusedError:
            pass
    if pids := _running_from(root):
        raise LiveServer(f"ComfyUI of this installation still runs as PID {pids[0]}. Stop it when idle before applying.")
    # A managed server publishes its PID before it listens, possibly on a
    # non-default port. Cover that startup window and legacy shell launches.
    output = _local(root / "output")
    for record in output.glob("comfyui*"):
        if not re.fullmatch(r"comfyui(?:-\d+)?\.(?:lock|pid)", record.name):
            continue
        data = _local(record).read_text()
        pid = int(data) if record.suffix == ".pid" else json.loads(data)["pid"]
        if type(pid) is not int or pid <= 0:
            raise ValueError(f"Invalid ComfyUI PID in {record.name}")
        if owner_exited({"host": socket.gethostname(), "pid": pid}):
            continue
        err = LiveServer("ComfyUI process still running. Stop it when idle with ./art comfy stop before applying.")
        err.fix_cmd = err.next = "./art comfy stop"
        raise err


def _smoke(root, stage, target, *, apply=False, lane=None, families=None):
    print(json.dumps({"comfy": "smoke"}), file=sys.stderr, flush=True)
    if lane is None:
        import comfy_sandbox
        lane = comfy_sandbox.Lane(root, maintenance=True)
    smoke = comfy_smoke.run(stage, stage / ".venv" / PYTHON, environment(root), lane=lane, families=families)
    result = {"ok": smoke.get("ok") is True, "dry_run": not apply, "applied": False,
              "candidate": target, "smoke": smoke}
    if result["ok"] and _digest(_freeze(root, stage / ".venv")) != target["pip_freeze_sha256"]:
        result.update(ok=False, error="Staged packages changed during smoke tests")
    return result


def _record(root, name, row):
    """Append one JSON line to a runtime audit file under data/artpipe/comfy."""
    path = _local(root / STATE / name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


def _changelog(root, summary, details):
    """Short reviewed history next to the lock. One table row per applied change or rollback."""
    path = _local(root / CHANGES)
    if not path.exists():
        path.write_text("# ComfyUI changes\n\nApplied through ./art comfy. Newest last.\n\n"
                        "| Date (UTC) | Change | Licence | Decision | Canary | Snapshot |\n"
                        "| --- | --- | --- | --- | --- | --- |\n", encoding="utf-8")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    cells = [stamp, summary, details.get("license", ""), details.get("decision", ""),
             details.get("canary", ""), details.get("snapshot", "")]
    with path.open("a", encoding="utf-8") as f:
        f.write("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |\n")


def _describe(state, target):
    parts = []
    if state["comfyui"] != target["comfyui"]:
        parts.append(f"core {state['comfyui']['commit'][:10]} -> {target['comfyui']['commit'][:10]}")
    old, new = state["custom_nodes"], target["custom_nodes"]
    for name in sorted(old.keys() | new.keys()):
        if name not in new:
            parts.append(f"remove {name}")
        elif name not in old:
            parts.append(f"add {name}@{new[name]['commit'][:10]}")
        elif old[name] != new[name]:
            parts.append(f"pin {name} {old[name]['commit'][:10]} -> {new[name]['commit'][:10]}")
    if state["pip_freeze_sha256"] != target["pip_freeze_sha256"]:
        parts.append("packages changed")
    return ", ".join(parts) or "no change"


def update(root, to, nodes=None, *, apply=False, action="update", approve=None, lane=None, families=None,
           packages=None, live=False, accept=None):
    """The change gate: review, dry run, staged install, canary, then an optional offline switch.

    With `live` the servers run on until the canary has passed and stop only for the switch (comfy_window).
    `accept` names the only golden changes that `approve` covers."""
    start = time.monotonic()
    with render_lock(_local(root / STATE / "environment.lock")):
        state, freeze = _clean(root, allow_drift=not apply)
        if apply and not live:
            _offline(root)
        with tempfile.TemporaryDirectory(prefix="stage-", dir=root / STATE) as folder:
            scratch = Path(folder)
            print(json.dumps({"comfy": "stage", "ref": to}), file=sys.stderr, flush=True)
            stage, target, gate = _stage(root, scratch, state, freeze, to, nodes, action, approve=approve, packages=packages)
            change = _describe(state, target)
            if gate["decision"] == "approval" and not approve:
                result = {"ok": False, "dry_run": not apply, "applied": False, "change": change,
                          "gate": gate, "decision": "approval",
                          "error": "Owner approval required. Nothing was installed: " + "; ".join(gate["reasons"])}
            else:
                if live and lane is None:
                    import comfy_sandbox
                    lane = comfy_sandbox.Lane(root)     # an ordinary job, so the other card goes on
                result = _smoke(root, stage, target, apply=apply, lane=lane, families=families)
                verdict = comfy_canary.evaluate(root, result["smoke"].get("renders", {}))
                if families:
                    verdict["not_run"] = []
                result.update(change=change, gate=gate, canary=verdict,
                              decision="approved" if approve else gate["decision"])
                if result["ok"] and not verdict["ok"]:
                    differs = verdict["changed"] + verdict["missing_golden"]
                    if families:
                        result.update(ok=False, error="A partial canary cannot pass the gate")
                    elif approve and accept is not None and (more := sorted(
                            {*differs, *verdict["not_run"]} - set(accept))):
                        result.update(ok=False, decision="approval",
                                      error="Canary differs in families that --accept does not name: " + ", ".join(more))
                    elif approve:
                        result["golden_change_approved"] = differs
                    else:
                        result.update(ok=False, decision="approval",
                                      error="Canary differs from golden outputs beyond tolerance or has no golden: "
                                            + ", ".join(differs + verdict["not_run"]))
                # These stop nothing, but an approval covers them like the others.
                bare = [f for f in verdict.get("without_golden", ()) if accept is None or f in accept]
                if result["ok"] and approve and bare:
                    result["golden_change_approved"] = [*result.get("golden_change_approved", ()), *bare]
                if result["ok"] and apply and live:
                    result.update(_apply_live(root, state, freeze, target, stage))
                elif result["ok"] and apply:
                    result.update(applied=True, snapshot=_apply(root, state, freeze, target, stage).name)
                if result["applied"]:
                    licenses = ", ".join(f"{r['name']} {r['license']['spdx']}" for r in gate["reviews"])
                    _changelog(root, change, {"license": licenses, "snapshot": result["snapshot"],
                                              "decision": ("owner: " + approve) if approve else "automatic",
                                              "canary": "within tolerance" if verdict["ok"] and not result.get("golden_change_approved") else
                                              "approved change: " + ", ".join(result.get("golden_change_approved", []))})
                    if approved := result.get("golden_change_approved"):
                        renders = {k: v for k, v in result["smoke"]["renders"].items() if k in approved or accept is None and not verdict["ok"]}
                        old = comfy_canary.load(root)["families"]
                        _atomic(_local(root / STATE / "snapshots" / result["snapshot"] / GOLDEN_BEFORE),
                                _json({family: old.get(family) for family in renders}))
                        result["golden_recorded"] = comfy_canary.record(
                            root, renders, "approved:" + target["comfyui"]["commit"][:12])
            result["seconds"] = round(time.monotonic() - start, 2)
            _record(root, "gate.jsonl", {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                         "change": change, "ok": result["ok"], "applied": result["applied"],
                                         "decision": result.get("decision"), "reasons": gate["reasons"],
                                         "canary": (result.get("canary") or {}).get("families"),
                                         "error": result.get("error")})
    return result


def _apply(root, state, freeze, target, stage):
    with render_lock(root / "data/artpipe/render.lock", comfy_maintenance=True):
        if _clean(root)[0] != state:
            raise ValueError("Live installation changed during staging")
        with _transaction(root, state, freeze, target) as (stack, backup):
            _switch(root, state, target, stage, stack, backup)
    return backup


def _torch(freeze):
    found = re.search(r"(?m)^torch==(\S+)$", freeze)
    return found and found[1]


def _apply_live(root, state, freeze, target, stage):
    """Switch in one window. A server that does not come up on the new build brings the old one back at once."""
    import comfy_window
    import qwen_env
    voice = _local(root / STATE / "qwen.json")
    qwen_env.resolve(root, voice.read_bytes() if voice.exists() else None)      # the way back needs these files too
    torch, failed = _torch(_freeze(root, stage / ".venv")), None
    with comfy_window.hold(root) as window:
        backup = _apply(root, state, freeze, target, stage)
        if failed := window.start(torch):
            window.stop()
            _restore(root, backup.name)
    if failed:
        return {"ok": False, "window": window.times, "restored": backup.name,
                "error": "A server did not start on the new build, so the old one is back: " + "; ".join(failed)}
    return {"applied": True, "snapshot": backup.name, "window": window.times, "servers": window.servers}


@contextmanager
def _transaction(root, state, freeze, target, *, lock=None):
    _offline(root)
    backup = _snapshot(root, state, freeze)
    output = root / "output"
    guards = {output / "comfyui.guard", *output.glob("comfyui-[0-9]*.guard")}
    for port in _configured_local_port():
        if port != 8188:
            guards.add(output / f"comfyui-{port}.guard")
    with ExitStack() as servers, ExitStack() as undo:
        for guard in sorted(guards):
            servers.enter_context(render_lock(_local(guard)))
        _offline(root)
        yield undo, backup
        if (state["pip_freeze_sha256"] != target["pip_freeze_sha256"]
                or _pin_drift(root, target)):
            _optional_file(undo, root / PINS, _freeze(root, root / "comfyui/.venv").encode())
        _optional_file(undo, lock or _lock_path(root, write=True), _json(target))
        result = verify(root)
        if not result["ok"]:
            raise ValueError(f"Post-change verification failed: {result['drift']}")
        undo.pop_all()


def _move(stack, src, dest):
    _local(src)
    _local(dest)
    if dest.exists():
        raise ValueError(f"Refusing to overwrite {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dest)
    stack.callback(dest.rename, src)


def _change_commit(stack, path, source, commit, *, core=False):
    original = _git(path, "rev-parse", "HEAD")
    branch = _git(path, "branch", "--show-current")
    if original == commit:
        return
    if _fetch(path, source, commit) != commit:
        raise ValueError("Candidate commit changed")
    if core:
        # Git's default checkout would overwrite ignored files. Reject changes to
        # runtime trees even when upstream starts tracking a new file there.
        for rel in _git(path, "diff", "-z", "--name-only", "--no-renames", original, commit).split("\0"):
            if rel.split("/")[0] in {PATHS, "models", "input", "output", "temp", "user", ".venv", "custom_nodes"}:
                raise ValueError(f"Review upstream changes to protected path {rel} manually")
    _git(path, "checkout", "--quiet", "--no-overwrite-ignore", "--detach", commit)
    stack.callback(_git, path, "checkout", "--quiet", "--no-overwrite-ignore", branch or original)


def _switch(root, state, target, stage, stack, backup, *, restoring=None):
    """Switch only tracked files and prepared directories. Never clean a checkout."""
    core = root / "comfyui"
    nodes = core / "custom_nodes"
    old, new = state["custom_nodes"], target["custom_nodes"]

    def source(name, pin):
        if restoring:
            return _store(root, None, pin["commit"])
        return stage / "custom_nodes" / name if name else stage

    if state["comfyui"] != target["comfyui"]:
        pin = target["comfyui"]
        _change_commit(stack, core, source(None, pin), pin["commit"], core=True)
    for name in old.keys() - new.keys():
        _move(stack, nodes / _name(name), backup / "custom_nodes" / name)
    for name, pin in new.items():
        path = nodes / _name(name)
        if old.get(name) == pin:
            continue
        repo = source(name, pin)
        if name in old:
            _change_commit(stack, path, repo, pin["commit"])
        else:
            saved = restoring / "custom_nodes" / name if restoring else None
            if not saved or not saved.exists():
                saved = stage.parent / ("new-" + name)
                _init_repo(saved, repo, pin["commit"])
            _move(stack, saved, path)
    if state["pip_freeze_sha256"] != target["pip_freeze_sha256"]:
        # Rename the old environment intact for exact recovery, including scripts.
        saved = restoring / ".venv" if restoring else None
        env = saved if saved and saved.is_dir() else stage / ".venv"
        _move(stack, core / ".venv", backup / ".venv")
        _move(stack, env, core / ".venv")


def _link(path, target, *, directory):
    temp = path.with_name("." + secrets.token_hex(12))
    temp.symlink_to(target, target_is_directory=directory)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _repoint(stack, path, target, *, directory=None):
    if not path.is_symlink() or path.parent.resolve() != path.parent:
        raise ValueError(f"Expected a symlink: {path}")
    previous = os.readlink(path)
    if target != previous:
        was_directory = path.is_dir()
        _link(path, target, directory=was_directory if directory is None else directory)
        stack.callback(_link, path, previous, directory=was_directory)


def _python(stack, root, executable, cfg):
    venv = root / "comfyui/.venv"
    _repoint(stack, venv / PYTHON, executable)
    path = _local(venv / "pyvenv.cfg")
    if cfg is not None:
        stack.callback(_atomic, path, path.read_bytes())
        _atomic(path, cfg)


def _install_python(root, version):
    _uv(root, "python", "install", "--install-dir", root / STATE / "python", version)
    python = Path(_uv(root, "python", "find", "--managed-python", "--no-project", version).strip())
    python = python.resolve(strict=True)
    if not python.is_relative_to(root / STATE / "python"):
        raise ValueError("uv selected an external Python interpreter")
    return python


def _optional_file(stack, path, config):
    _local(path)
    if path.exists():
        stack.callback(_atomic, path, path.read_bytes())
    else:
        stack.callback(path.unlink, missing_ok=True)
    if config is None:
        path.unlink(missing_ok=True)
    else:
        _atomic(path, config)


def _redundant(files, config):
    """Only retire links exposing precisely the same filename and model type."""
    if not config:
        return []
    paths = json.loads(config)["artpipe"]
    return sorted(rel for rel, pin in files.items()
                  if rel == pin["target"] and len(Path(rel).parts) >= 3
                  and "models/" + Path(rel).parts[1] in paths.get(Path(rel).parts[1], "").splitlines())


def _retire(stack, root, aliases):
    for rel in aliases:
        path = root / "comfyui" / rel
        _local(path.parent)
        value = os.readlink(path)  # Never remove a regular file.
        if (not path.is_relative_to(root / "comfyui/models") or ".." in Path(rel).parts
                or path.resolve(strict=True) != root / rel or not path.is_file()):
            raise ValueError(f"Model alias changed: {rel}")
        path.unlink()
        stack.callback(path.symlink_to, value)


def ensure_model_paths(root, *, apply=False, model_folders=()):
    """Plan or register the shared model store without changing any links."""
    return selfcontain(root, apply=apply, models_only=True, model_folders=model_folders)


def selfcontain(root, *, apply=False, models_only=False, model_folders=()):
    """Plan or apply local Python, relative links and root model paths.

    Registering the model paths is what repairs a model-path file the lock does not record (an install made before
    the lock tracked it), so that one drift entry does not stop a models-only run. A full run rewrites and records
    every placement fact (Python location, link spelling, model links, model paths), so drift in those alone does
    not stop it either: a lock written on another machine, or links added outside ./art comfy, are recorded from
    the installation as observed. Pins (Git, packages, Python version) and dirty files still refuse. When the
    shipped lock does not describe this machine, the result goes to the local lock in data/artpipe/comfy and the
    shipped pins file stays unchanged."""
    keys = ("extra_model_paths_sha256",) if models_only else PLACEMENT
    with render_lock(_local(root / STATE / "environment.lock")):
        accepted = {}
        state, freeze = _clean(root, allow_keys=keys, allowed=accepted)
        recorded = sorted(accepted)
        lock = _lock_path(root, write=True)
        if lock == root / LOCK and any(k != "extra_model_paths_sha256" for k in recorded):
            lock = root / STATE / LOCK
        venv = root / "comfyui/.venv"
        python = venv / PYTHON
        move = not models_only and not python.resolve().is_relative_to(root)
        links = {"planned": 0, "changed": 0} if models_only else portable.relink_models(root)
        rewritten = set(links.pop("paths", []))
        config = _model_config(root, model_folders=model_folders)
        retire = [] if models_only else _redundant(state["model_file_links"], config)
        links["planned"] -= sum(state["model_file_links"][p]["style"] == "absolute" for p in retire)
        digest = hashlib.sha256(config).hexdigest()
        configure = digest != state["extra_model_paths_sha256"]
        report = {"ok": True, "dry_run": not apply, "python": state["python"],
                  "install_python": move, "model_links": links, "write_model_paths": configure,
                  "model_paths": json.loads(config)["artpipe"], "replace_file_links": retire}
        if recorded:
            report.update(record_drift=recorded, lock=lock.relative_to(root).as_posix())
        if not apply or not (move or links["planned"] or configure or retire or recorded):
            return report
        _offline(root)
        target = deepcopy(state)
        if move:
            local = _install_python(root, state["python"]["version"])
            target["python"]["executable"] = _location(root, local)
            cfg = (venv / "pyvenv.cfg").read_text()
            cfg, count = re.subn(r"(?m)^home\s*=.*$", lambda _: f"home = {local.parent}", cfg)
            if count != 1:
                raise ValueError("Missing venv home")
        if links["planned"] and state["local_model_links"]:
            styles = {"relative" if f"comfyui/{rel}" in rewritten
                      or not os.path.isabs(os.readlink(root / "comfyui" / rel)) else "absolute"
                      for rel in state["local_model_links"]}
            target["model_link_style"] = next(iter(styles)) if len(styles) == 1 else "mixed"
        for rel in retire:
            del target["model_file_links"][rel]
        for rel, pin in target["model_file_links"].items():
            if f"comfyui/{rel}" in rewritten:
                pin["style"] = "relative"
        target["extra_model_paths_sha256"] = digest
        with render_lock(root / "data/artpipe/render.lock", comfy_maintenance=True):
            if _clean(root, allow_keys=keys)[0] != state:
                raise ValueError("Installation changed since planning")
            with _transaction(root, state, freeze, target, lock=lock) as (stack, backup):
                if configure:
                    _optional_file(stack, root / "comfyui" / PATHS, config)
                if move:
                    _python(stack, root, os.path.relpath(local, python.parent), cfg.encode())
                _retire(stack, root, retire)
                if links["planned"]:
                    change = portable.relink_models(root, apply=True)
                    stack.callback(portable.undo, root, change["undo_record"], apply=True)
                    change.pop("paths")
                    report["model_links"] = change
        report.update(snapshot=backup.name, python=target["python"])
        return report


def _saved(root, name):
    folder = _local(root / STATE / "snapshots")
    if not name:
        matches = sorted(p.parent.name for p in folder.glob("*/receipt.json"))
        if not matches:
            raise ValueError("No ComfyUI snapshots")
        name = matches[-1]
    if not re.fullmatch("[0-9]{8}T[0-9]{12}Z-[0-9a-f]{8}", name):
        raise ValueError("Use the snapshot ID returned by ./art comfy snapshot")
    path = _local(folder / name)
    receipt = json.loads(_local(path / "receipt.json").read_text())
    for filename in (LOCK, "links.json", "requirements.txt", "pyvenv.cfg", PATHS, "qwen.json"):
        saved = _local(path / filename)
        if filename in ("pyvenv.cfg", PATHS, "qwen.json") and not saved.exists() and filename not in receipt:
            continue
        if hashlib.sha256(saved.read_bytes()).hexdigest() != receipt.get(filename):
            raise ValueError(f"Modified snapshot file: {filename}")
    state = _read(path)
    freeze = _local(path / "requirements.txt").read_text()
    if _digest(freeze) != state["pip_freeze_sha256"]:
        raise ValueError("Snapshot pip freeze hash mismatch")
    return path, state, freeze


def rollback(root, name=None, *, live=False):
    """Restore a snapshot. With `live` the running servers stop only for the switch (comfy_window)."""
    with render_lock(_local(root / STATE / "environment.lock")):
        return _restore(root, name, live=live)


def _restore(root, name, *, live=False):
    if not live:
        _offline(root)
    path, target, pins = _saved(root, name)
    links = json.loads(_local(path / "links.json").read_text())
    comfy_model_links.restore_targets(root, target, links)
    try:
        state, freeze = _clean(root, allow_drift=True)
    except ValueError as exc:
        if not (root / "comfyui/.git").exists() and "Missing Git installation: comfyui" in str(exc):
            cmd = "./art setup --tools --stage comfy"
            err = ValueError(f"ComfyUI is not installed here, so no installation can be rolled back. Reinstall it with {cmd}.")
            err.fix_cmd = err.setup_fix_cmd = err.next = cmd
            raise err from None
        raise
    current, saved = state["local_model_links"].keys(), links["models"].keys()
    if current - saved or not (saved - current).issubset(links.get("external", {})):
        raise ValueError("Model link set changed. Review manually before rollback.")
    with tempfile.TemporaryDirectory(dir=root / STATE) as tmp:
        stage = Path(tmp) / "restore"
        stage.mkdir()
        if state["pip_freeze_sha256"] != target["pip_freeze_sha256"]:
            saved = _local(path / ".venv")
            # A saved relative Python link resolves only after moving the venv back.
            if not saved.is_dir():
                exe = root / Path(target["python"]["executable"]).expanduser()
                _new_venv(root, stage / ".venv", exe, pins)
        import comfy_window
        import qwen_env
        voice = _local(path / "qwen.json")
        qwen_env.resolve(root, voice.read_bytes() if voice.exists() and json.loads(voice.read_bytes()) else None)
        with (comfy_window.hold(root) if live else nullcontext()) as window, \
                render_lock(root / "data/artpipe/render.lock", comfy_maintenance=True):
            if _clean(root, allow_drift=True)[0] != state:
                raise ValueError("Installation changed since planning rollback")
            restore_links = comfy_model_links.restore_targets(root, target, links)
            with _transaction(root, state, freeze, target) as (stack, backup):
                _switch(root, state, target, stage, stack, backup, restoring=path)
                if state["extra_model_paths_sha256"] != target["extra_model_paths_sha256"]:
                    config = path / PATHS
                    _optional_file(stack, root / "comfyui" / PATHS, config.read_bytes() if config.exists() else None)
                if voice.exists():
                    qwen_env.restore_selection(root, path, stack)
                remove = state["model_file_links"].keys() - links["files"].keys()
                if remove:
                    config = _local(root / "comfyui" / PATHS)
                    if not config.exists() or config.read_bytes() != _model_config(root):
                        raise ValueError("Review new model aliases before rollback")
                    if not remove.issubset(_redundant(state["model_file_links"], config.read_bytes())):
                        raise ValueError("Refusing to remove unmatched model aliases")
                    _retire(stack, root, remove)
                for link, value, directory in restore_links:
                    if link.is_symlink():
                        _repoint(stack, link, value, directory=directory)
                    else:
                        link.symlink_to(value, target_is_directory=directory)  # never overwrite another file
                        stack.callback(link.unlink)
                if links["python"]:
                    cfg = _local(path / "pyvenv.cfg")
                    _python(stack, root, links["python"], cfg.read_bytes() if cfg.exists() else None)
    before = _local(path / GOLDEN_BEFORE)
    if before.exists():
        comfy_canary.put_back(root, json.loads(before.read_text()))
    _changelog(root, f"rollback to {path.name}", {"decision": "rollback", "snapshot": backup.name,
                                                  "canary": "restored pins"})
    return {"ok": True, "restored": path.name, "snapshot": backup.name, "verified": True,
            **({"window": window.times, "servers": window.servers} if live else {})}


def licenses(root, *, record=False):
    """Classify the installed core and node licences. --record writes them as lock metadata only."""
    with render_lock(_local(root / STATE / "environment.lock")):
        state, _ = _clean(root, allow_drift=not record)
        registry = comfy_policy.catalog(root / "comfyui")

        def entry(path, url):
            found = comfy_policy.classify_license(path)
            found.pop("source", None)
            return {**found, "origin": comfy_policy.origin(url, root, registry)}

        found = {"comfyui": entry(root / "comfyui", state["comfyui"]["url"]),
                 "nodes": {name: entry(root / "comfyui/custom_nodes" / _name(name), pin["url"])
                           for name, pin in sorted(state["custom_nodes"].items())}}
        unknown = [n for n, e in found["nodes"].items() if e["class"] not in comfy_policy.AUTOMATIC]
        report = {"ok": True, "licenses": found, "needs_owner": unknown, "recorded": False,
                  "changed": found != state.get("licenses")}
        if record and report["changed"]:
            lock = _read(root)
            lock["licenses"] = found
            _atomic(_lock_path(root, write=True), _json(lock))
            _changelog(root, "record installed licences", {"license": ", ".join(
                f"{n} {e['spdx']}" for n, e in found["nodes"].items()), "decision": "metadata only"})
            report["recorded"] = True
        return report


def add_commands(sub):
    for name, help_text in (
        ("status", "show installed versions and drift"),
        ("verify", "compare Git, Python, packages and links to comfyui.lock.json"),
        ("snapshot", "save recoverable Git and Python pins without model weights"),
        ("rollback", "restore a snapshot and verify, defaulting to the newest"),
        ("update", "stage and smoke-test a ComfyUI revision"),
        ("selfcontain", "plan local Python, relative links and root model search paths"),
        ("node", "stage and smoke-test a pinned custom node change"),
        ("licenses", "classify installed core and node licences against the change policy"),
        ("voice", "build and render-test isolated Qwen SoX and FlashAttention tools"),
    ):
        cmd = sub.add_parser(name, help=help_text, allow_abbrev=False)
        if name == "rollback":
            cmd.add_argument("snapshot", nargs="?")
            cmd.add_argument("--voice-only", action="store_true",
                             help="restore just the selected Qwen tools and preserve ComfyUI and models")
        if name == "selfcontain":
            cmd.add_argument("--models-only", action="store_true",
                             help="register root model paths without changing Python or links")
        if name == "update":
            cmd.add_argument("--to", required=True, metavar="REF")
            cmd.add_argument("--packages", metavar="FILE",
                             help="complete package pins to install instead, one NAME==VERSION per line as in comfyui.requirements.txt")
            cmd.add_argument("--nodes", nargs="*", metavar="NAME@REF",
                             help="refresh selected nodes, or all if no names follow")
        if name == "node":
            cmd.add_argument("action", choices=("add", "remove", "pin"))
            cmd.add_argument("spec", metavar="URL@REF")
        if name == "voice":
            cmd.add_argument("--sox-only", action="store_true", help="keep PyTorch SDPA")
            cmd.add_argument("--apply", action="store_true", help="snapshot and activate tested Qwen tools")
        if name in ("update", "node", "selfcontain"):
            cmd.add_argument("--apply", action="store_true", help="snapshot, switch offline and verify")
        if name in ("update", "rollback"):
            cmd.add_argument("--live", action="store_true",
                             help="let the servers run until the switch, then hold the queues, restart them and go on")
        if name == "update":
            cmd.add_argument("--accept", nargs="+", metavar="FAMILY",
                             help="with --approve: the only families whose golden output may change")
        if name in ("update", "node"):
            cmd.add_argument("--approve", metavar="NOTE",
                             help="owner approval for every reason the gate lists, recorded in the change log")
            cmd.add_argument("--families", nargs="+", choices=(*comfy_canary.FAMILIES, *comfy_canary.MORE),
                             help="diagnostic canary subset. A partial canary never passes the gate")
        if name == "licenses":
            cmd.add_argument("--record", action="store_true", help="write the findings into comfyui.lock.json")


def command(args):
    name = args.comfy_command
    if name in {"status", "verify"}:
        return verify(ROOT, details=name == "status")
    if name == "snapshot":
        return snapshot(ROOT)
    if name == "rollback":
        if args.voice_only:
            import qwen_env
            return qwen_env.rollback(ROOT, args.snapshot)
        return rollback(ROOT, args.snapshot, live=args.live)
    if name == "selfcontain":
        return selfcontain(ROOT, apply=args.apply, models_only=args.models_only)
    if name == "voice":
        import qwen_env
        return qwen_env.install(ROOT, flash=not args.sox_only, apply=args.apply)
    if name == "licenses":
        return licenses(ROOT, record=args.record)
    if name == "node":
        return update(ROOT, _read(ROOT)["comfyui"]["commit"], [args.spec],
                      action=args.action, apply=args.apply, approve=args.approve, families=args.families)
    return update(ROOT, args.to, args.nodes, apply=args.apply, approve=args.approve, families=args.families,
                  packages=args.packages, live=args.live, accept=args.accept)

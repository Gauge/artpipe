#!/usr/bin/env python3
"""Portable cross-platform launcher for tools/artpipe/main.py."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from startup_env import REPORTING_OFF, disable_reporting
from paths import contained, resolve_runtime_home, runtime_home


def build_env(root=ROOT, base_env=None, *, scratch=None, tools=None):
    """Build project-contained temp, cache, offline, and import environment."""
    root = Path(root).resolve()
    scratch = scratch or root
    home = resolve_runtime_home(root, base_env)
    cache = contained(home, "data/artpipe/cache")
    hf_home = cache / "hf"
    torch_home = cache / "torch"
    tmp_dir = scratch / "data" / "artpipe" / "tmp"
    tools_dir = root / "tools" / "artpipe"

    env = dict(os.environ if base_env is None else base_env)
    binaries = [(tools or home) / "packages" / name for name in ("blender", "ffmpeg/bin", "uv")]
    local_bins = [str(path) for path in binaries if path.is_dir() and path.resolve() == path]
    if local_bins:
        env["PATH"] = os.pathsep.join([*local_bins, env.get("PATH", os.defpath)])
    env.update(
        {
            "ARTPIPE_CLI_LAUNCHED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            **REPORTING_OFF,
            "HF_HOME": str(hf_home),
            "TORCH_HOME": str(torch_home),
            "XDG_CACHE_HOME": str(cache),
            "TMPDIR": str(tmp_dir),
            "TEMP": str(tmp_dir),
            "TMP": str(tmp_dir),
        }
    )
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    tools_str = str(tools_dir)
    if tools_str not in parts:
        parts.insert(0, tools_str)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def ensure_dirs(root=ROOT):
    """Keep scratch local and share library caches with the runtime."""
    root = Path(root).resolve()
    contained(root, "data/artpipe/tmp").mkdir(parents=True, exist_ok=True)
    home = resolve_runtime_home(root)
    for subdir in ("hf", "torch"):
        contained(home, "data/artpipe/cache/" + subdir).mkdir(parents=True, exist_ok=True)


def find_python(
    root=ROOT,
    env=None,
    *,
    current_executable=None,
    in_venv=None,
    platform_name=None,
    usable=None,
):
    """Select Python executable without dereferencing venv symlinks.

    Prefer ARTPIPE_PYTHON, then the current interpreter if in a virtual
    environment. Otherwise try the separately installed packages/cli venv,
    then comfyui/.venv and the root .venv. The small packages/cli of
    `./art setup --stage cli` lacks PyTorch, so comfyui/.venv goes before it. Check
    the host OS layout first and the other layout second in each. Fall back
    to the current interpreter.
    """
    env = os.environ if env is None else env
    override = env.get("ARTPIPE_PYTHON", "").strip()
    if override:
        found = shutil.which(override)
        return Path(found) if found and not os.path.isfile(override) else Path(override)

    current = Path(current_executable or sys.executable)
    active_venv = (sys.prefix != sys.base_prefix) if in_venv is None else in_venv
    if active_venv:
        return current

    home = resolve_runtime_home(root, env)
    is_windows = (os.name == "nt") if platform_name is None else (platform_name == "nt")
    layouts = ("Scripts/python.exe", "bin/python") if is_windows else ("bin/python", "Scripts/python.exe")
    venvs = [home / "packages/cli", home / "comfyui/.venv", home / ".venv"]
    if (venvs[0] / ".artpipe.json").is_file():
        venvs[:2] = venvs[1], venvs[0]
    for venv in venvs:
        for layout in layouts:
            candidate = venv / layout
            if candidate.is_file() and (usable is None or usable(candidate)):
                return candidate
    return current


def enter_runtime_view(root, home, args):
    view = root / "tools/dev/runtime_view.py"
    if sys.platform.startswith("linux") and view.is_file():
        from runpy import run_path

        run_path(str(view))["enter"](root, home, args)


def main(argv=None, *, in_venv=None):
    disable_reporting()
    started = time.monotonic()
    args = sys.argv[1:] if argv is None else list(argv)
    enter_runtime_view(ROOT, runtime_home, args)
    # Child CLI tests inherit their worker's disposable home, including caches.
    scratch = runtime_home if runtime_home.is_relative_to(ROOT / "data/artpipe/tmp") else ROOT
    try:
        ensure_dirs(scratch)
    except OSError as exc:
        import errno
        message = f"Cannot create Artpipe folders at {exc.filename or scratch} ({exc.strerror})"
        if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            message += ", use a writable project and runtime home"
        action = ("Free space on the runtime volume and repeat the command." if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", None))
                  else "Check that the project and runtime directory exist and can be written, then repeat the command.")
        print(json.dumps({"ok": False, "code": "runtime_error", "error": message, "action": action}))
        return 1
    return launch(args, build_env(ROOT, scratch=scratch), started, in_venv)


def launch(args, env, started, in_venv):
    # Pass one absolute home to every worker, even if its cwd or HOME changes.
    env["ARTPIPE_HOME"] = str(runtime_home)
    python_exe = find_python(ROOT, env, in_venv=in_venv, usable=supported_python)
    if not os.path.isfile(python_exe):
        message = f"art.py: Python interpreter not found: {python_exe}"
        print(message, file=sys.stderr)
        print(json.dumps({"ok": False, "code": "python_not_found", "error": message,
                          "action": "Set ARTPIPE_PYTHON to an installed Python 3.11.4+ interpreter and repeat the command."}))
        return 1
    script = ROOT / "tools" / "artpipe" / "main.py"
    # Artpipe's documents and JSON output are UTF-8 regardless of the Windows code page.
    utf8 = ["-X", "utf8"] if os.name == "nt" else []
    if utf8:
        env["PYTHONUTF8"] = "1"
    command = [str(python_exe), *utf8, "-B", "-s", str(script), *args]
    if os.name == "posix" and args[:1] in (["run"], ["make"], ["retry"], ["setup"]):
        # A signal sent to the CLI PID must reach the manifest or setup owner.
        os.chdir(ROOT)
        os.execve(python_exe, command, env)
    try:
        return subprocess.run(command, cwd=str(ROOT), env=env).returncode
    except KeyboardInterrupt:
        return 130


def supported_python(python):
    if Path(sys.executable) == python:
        return sys.version_info >= (3, 11, 4)
    try:
        return subprocess.run(
            [str(python), "-I", "-B", "-S", "-c", "import sys; sys.exit(sys.version_info < (3, 11, 4))"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


if __name__ == "__main__":
    os.environ.setdefault("ARTPIPE_CALLER_CWD", os.getcwd())
    raise SystemExit(main())

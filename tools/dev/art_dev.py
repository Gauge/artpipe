#!/usr/bin/env python3
"""Developer launcher for tools/dev/dev_main.py (tests, benches, gallery, regress, corpus, docs)."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "tools/artpipe"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from art import build_env as _base_build_env, ensure_dirs, enter_runtime_view, find_python
from paths import contained, runtime_home


def build_env(root=ROOT, base_env=None, *, scratch=None, tools=None):
    """Build project-contained environment with tools/dev and tools/artpipe on PYTHONPATH."""
    root = Path(root).resolve()
    env = _base_build_env(root, base_env, scratch=scratch, tools=tools)
    dev_str = str(root / "tools" / "dev")
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if dev_str not in parts:
        parts.insert(0, dev_str)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    # Development keeps Civitai queries and cache SFW; the published default is unfiltered.
    env["ARTPIPE_CIVITAI_SFW"] = "1"
    # Keep 3D on in developer runs even if an install stores three_d=false (docs/dev/HELD-3D.md).
    env.setdefault("ARTPIPE_THREE_D", "1")
    return env


def prepare_test_bytecode(root=ROOT):
    """Persist project bytecode while the read-only test process runs."""
    import importlib.util
    import py_compile
    import stat

    if sys.pycache_prefix:
        return

    def modules():
        yield root, ["art.py"]
        for base in (root / "tools/artpipe", root / "tools/dev", root / "eval"):
            if not base.is_dir():
                continue
            for folder, dirs, files in os.walk(base):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                yield Path(folder), files

    for folder, files in modules():
        if (folder / "__pycache__").is_symlink():
            continue
        for name in files:
            if not name.endswith(".py") or name.endswith("_scene.py"):
                continue
            source = folder / name
            cached = Path(importlib.util.cache_from_source(str(source)))
            try:
                info = source.lstat()
                if not stat.S_ISREG(info.st_mode):
                    continue
                try:
                    if cached.stat().st_mtime_ns >= info.st_mtime_ns:
                        continue
                except FileNotFoundError:
                    pass
                py_compile.compile(str(source), quiet=2)
            except OSError:
                continue


def test_prefix(env):
    """Use a private, memory-backed checkout scratch directory when supported."""
    if sys.platform != "linux" or not (bwrap := shutil.which("bwrap")):
        return []
    paths = [ROOT, sys.executable, *(v for k, v in env.items() if k.startswith("ARTPIPE_"))]
    if any(Path(p).is_relative_to("/tmp") for p in paths):
        return []
    view = Path("/tmp") / ROOT.name
    prefix = [bwrap, "--die-with-parent", "--unshare-pid", "--dev-bind", "/", "/", "--proc", "/proc",
              "--tmpfs", "/tmp", "--ro-bind", str(ROOT), str(view),
              "--tmpfs", str(view / "data"), "--dir", str(view / "data/artpipe/tmp"),
              "--chdir", str(view), "--"]
    try:
        if not subprocess.run([*prefix, "/bin/true"], capture_output=True).returncode:
            for key in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME", "PYTHONPATH"):
                if key in env:
                    env[key] = env[key].replace(str(ROOT), str(view))
            return prefix
    except OSError:
        pass
    return []


def main(argv=None, *, in_venv=None):
    started = time.monotonic()
    args = sys.argv[1:] if argv is None else list(argv)
    enter_runtime_view(ROOT, runtime_home, args)
    scratch = runtime_home if runtime_home.is_relative_to(ROOT / "data/artpipe/tmp") else ROOT
    if args[:1] == ["test"]:
        import tempfile

        tmp = contained(scratch, "data/artpipe/tmp")
        tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as home:
            parent_env = dict(os.environ, ARTPIPE_HOME=home)
            if python := staged_test_python(ROOT, runtime_home, parent_env):
                parent_env["ARTPIPE_PYTHON"] = str(python)
            env = build_env(ROOT, parent_env, scratch=scratch,
                            tools=runtime_home)
            return launch(args, env, started, in_venv)
    ensure_dirs(scratch)
    return launch(args, build_env(ROOT, scratch=scratch), started, in_venv)


def staged_test_python(root, home, env):
    """Keep bare dev test workers off the canonical interpreter and its imports."""
    if env.get("ARTPIPE_PYTHON") or env.get("ARTPIPE_NVME") == "0" or root == home:
        return None
    try:
        common = Path(subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                              cwd=root, stderr=subprocess.DEVNULL, text=True).strip())
        if common.name != ".git" or common.parent.name != "repo":
            return None
        base = common.parent.parent
        source = base / "runtime/ready/source"
        python = base / "venv/bin/python"
        if source.is_file() and source.read_text().strip() == str(home) and python.is_file():
            return python
    except (OSError, subprocess.CalledProcessError):
        pass
    return None


def launch(args, env, started, in_venv):
    env["ARTPIPE_HOME"] = str(runtime_home)
    prefix = []
    if args[:1] == ["test"]:
        env["ARTPIPE_TEST_STARTED"] = str(started)
        if "--disk" not in args and "--report" not in args:
            prefix = test_prefix(env)
        env["ARTPIPE_TEST_SCRATCH"] = "tmpfs" if prefix else "disk"
    python_exe = find_python(ROOT, env, in_venv=in_venv)
    if not os.path.isfile(python_exe):
        print(f"art-dev: Python interpreter not found: {python_exe}", file=sys.stderr)
        return 1
    script = (Path() if prefix else ROOT) / "tools" / "dev" / "dev_main.py"
    command = [*prefix, str(python_exe), "-B", "-s", str(script), *args]
    if args[:1] == ["test"] and "--report" not in args:
        with subprocess.Popen(command, cwd=str(ROOT), env=env) as proc:
            if not any(arg.partition("=")[0] == "--changed" for arg in args):
                prepare_test_bytecode()
            return proc.wait()
    if os.name == "posix" and (args[:1] in (["regress"], ["bench"], ["sweep"], ["mutate"])
                               or (args[:1] == ["gallery"] and "--serve" in args)):
        os.chdir(ROOT)
        os.execve(python_exe, command, env)
    return subprocess.run(command, cwd=str(ROOT), env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())

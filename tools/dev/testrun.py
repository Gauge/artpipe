"""Offline unittest discovery, scheduling and performance history."""

import ast
from collections import Counter, deque
import contextlib
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import unittest

import capacity
import host_info
import lease_ram
from paths import code_root as ROOT, runtime_home, runtime_path

GLOBS = ("eval/**/test_*.py", "tools/artpipe/capabilities/**/test_*.py")
HISTORY = "data/artpipe/test-history.jsonl"
FIXTURES = "data/artpipe/cache/test-fixtures.zip"
HELD_TESTS = "eval/artpipe/held_tests.txt"     # what only 3D can pass
TEST_THREADS = 8
MODULE_RAM_MIB = 512
BLENDER_RAM_MIB = 1536
LARGE_RAM_MIB = 1024
MODULE_WAIT_S = 1800
MEMORY_WAIT_S = 300
TOOLS = ROOT / "tools/artpipe"
DEV_TOOLS = ROOT / "tools/dev"
COSTS = DEV_TOOLS / "test-costs.json"
TOOL_ENV = {"ARTPIPE_PYTHON", "ARTPIPE_BLENDER", "ARTPIPE_GODOT", "ARTPIPE_XVFB",
            "ARTPIPE_TEST_COMFY_PORT", "ARTPIPE_TEST_CROSSING_PYTHON"}


def gate_errors(tests):
    """Keep optional tool switches discoverable, including module-level aliases."""
    known = TOOL_ENV | {"ARTPIPE_HOME", "ARTPIPE_THREE_D", "ARTPIPE_THREADS", "ARTPIPE_QWEN_THREADS", "ARTPIPE_TEST_ENGINES", "ARTPIPE_TEST_RIFE", "ARTPIPE_TEST_STEPS", "ARTPIPE_CANONICAL",
                        "ARTPIPE_NVME_VIEW", "ARTPIPE_EXTRA_MODELS", "ARTPIPE_STAGED_PINS",
                        "ARTPIPE_WINDOWS_WORKBENCH_SMOKE", "ARTPIPE_TEST_PRINTPREP_CACHE", "ARTPIPE_PRINT_PYTHON", "ARTPIPE_DEV_ROOT",
                        "ARTPIPE_SAMPLE_STOCK",
                        "ARTPIPE_PROJECT", "ARTPIPE_GPU_DEVICE"}
    errors = []
    for path, source in tests.items():
        if "ARTPIPE_" not in source:
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue  # Reported by the loader.
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args and ast.unparse(node.func) in (
                    "os.getenv", "getenv", "os.environ.get", "environ.get"):
                key = node.args[0]
            elif isinstance(node, ast.Subscript) and ast.unparse(node.value) in ("os.environ", "environ"):
                key = node.slice
            else:
                continue
            if isinstance(key, ast.Constant) and str(key.value).startswith("ARTPIPE_") and key.value not in known:
                errors.append((f"{path}:{node.lineno}", f"Unregistered test setting {key.value} in testrun.TOOL_ENV"))
    return errors


def detect_engines(base, env, binaries):
    """Look for an editor and display server only after explicit opt-in."""
    package = runtime_path("packages/godot")
    for key, options in {
        "ARTPIPE_GODOT": [*sorted(package.glob("Godot_v4*"), reverse=True), "godot4", "godot"],
        "ARTPIPE_XVFB": [package / "usr/bin/Xvfb", "Xvfb"],
    }.items():
        override = os.environ.get(key)
        for option in ([override] if override else options):
            if str(option).endswith((".zip", ".tar.gz")):
                continue
            if exe := shutil.which(str(option)):
                env[key] = os.path.abspath(exe)
                binaries.append(str(Path(exe).parent))
                break
        if override and key not in env:
            raise ValueError(f"{key} must point to an executable")
    if "ARTPIPE_GODOT" in env and os.name == "posix":
        # Some existing tests use which("godot4") instead of ARTPIPE_GODOT.
        script = base / "godot4"
        script.write_text('#!/bin/sh\nexec "$ARTPIPE_GODOT" "$@"\n')
        script.chmod(0o700)


def detect_tools(base, *, need_blender=True, web_tools=False):
    """Resolve optional executables once, before decorators in any worker run."""
    env = {"ARTPIPE_PYTHON": sys.executable}
    if port := os.environ.get("ARTPIPE_TEST_COMFY_PORT"):
        if not port.isdecimal() or not 1 <= int(port) <= 65535 or int(port) == 8188:
            raise ValueError("ARTPIPE_TEST_COMFY_PORT must be an isolated loopback port (1–65535 except 8188)")
        env["ARTPIPE_TEST_COMFY_PORT"] = port
    if crossing := os.environ.get("ARTPIPE_TEST_CROSSING_PYTHON"):
        executable = Path(crossing).expanduser().absolute()
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError("ARTPIPE_TEST_CROSSING_PYTHON must point to an executable")
        env["ARTPIPE_TEST_CROSSING_PYTHON"] = str(executable)
    binaries = [str(base)]
    if os.environ.get("ARTPIPE_TEST_ENGINES") == "1":
        detect_engines(base, env, binaries)
    if web_tools and os.name == "posix":
        # Resolve approved executables before switching to isolated test homes.
        # Keep package models, caches and unrelated commands out of the workers.
        from paths import find_command
        for name in ("ktx", "gltfpack"):
            executable = find_command(name)
            if executable:
                launcher = base / name
                launcher.write_text('#!/bin/sh\nexec ' + shlex.quote(executable) + ' "$@"\n')
                launcher.chmod(0o700)
    env["PATH"] = os.pathsep.join([*binaries, os.environ.get("PATH", "")])
    if not need_blender:
        return env
    portable = runtime_path("packages/blender/blender.exe" if os.name == "nt" else "packages/blender/blender")
    if (not os.environ.get("ARTPIPE_BLENDER", "").strip()
            and portable.is_file() and os.access(portable, os.X_OK)):
        env["ARTPIPE_BLENDER"] = str(portable)
        return env
    try:
        blender = capacity.blender_command(root=ROOT)
    except RuntimeError:
        blender = []
    if len(blender) == 1:
        env["ARTPIPE_BLENDER"] = blender[0]
    elif blender and subprocess.run([blender[0], "info", blender[-1]], capture_output=True).returncode == 0:
        # Flatpak needs an argv prefix. Give tests that expect one executable a
        # private launcher and forward the scene's own sandbox/cache settings.
        script = base / "blender"
        names = ("TMPDIR TEMP TMP XDG_CACHE_HOME XDG_CONFIG_HOME XDG_DATA_HOME BLENDER_USER_CONFIG "
                 "BLENDER_USER_SCRIPTS BLENDER_USER_EXTENSIONS PYTHONPYCACHEPREFIX OCIO")
        script.write_text('#!/bin/sh\nset -- org.blender.Blender "$@"\n' +
                          "".join(f'if [ -n "${key}" ]; then set -- "--env={key}=${key}" "$@"; fi\n'
                                  for key in names.split()) +
                          'exec ' + shlex.join(blender[:-1]) + ' "$@"\n')
        script.chmod(0o700)
        env["ARTPIPE_BLENDER"] = str(script)
    return env


def add_options(p):
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--changed", nargs="?", const="main", metavar="REF",
                        help="limit tests to changes since REF (default main)")
    choice.add_argument("--report", action="store_true", help="show recent measurements")
    choice.add_argument("--full", action="store_true", help="run all offline tests and show failures first")
    p.add_argument("-j", "--workers", type=int, help="override automatic pool size")
    p.add_argument("--blender-jobs", type=int, help="override the limit on concurrent Blender modules")
    p.add_argument("--budget", type=float, metavar="SECONDS", help="stop pending tests at this suite deadline")
    p.add_argument("--keep-free-mib", type=int, metavar="MIB", help="minimum available host RAM to preserve")
    p.add_argument("--coverage", action="store_true", help="measure Python line coverage")
    p.add_argument("--details", action="store_true", help="include case timings and module file operation counts")
    p.add_argument("--three-d-off", action="store_true", help="run with 3D hidden (ARTPIPE_THREE_D=0); tests listed in held_tests.txt may fail")
    p.add_argument("--disk", action="store_true", help="do not use private tmpfs for test scratch files")


def discover(root=ROOT):
    return sorted({p.relative_to(root) for glob in GLOBS for p in root.glob(glob) if p.is_file()})


def changed_files(ref):
    def git(*args):
        p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
        if p.returncode:
            raise ValueError(p.stderr.decode(errors="replace").strip())
        return {Path(os.fsdecode(name)) for name in p.stdout.split(b"\0") if name}

    # Diff the merge base against this worktree, including staged edits. Comparing
    # against the ref tip would also select changes made only on main.
    return git("diff", "--name-only", "-z", "--no-renames", "--merge-base",
               "--end-of-options", ref, "--") | git("ls-files", "--others", "--exclude-standard", "-z")


def imports(source):
    """Include local imports inside functions and references to scripts run by path."""
    names = set(re.findall(r"\b(\w+)\.py\b", source))
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[-1] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[-1])
            names.update(a.name for a in node.names)
    return names


def capability(path):
    parts = path.parts
    if len(parts) >= 5 and parts[:3] == ("tools", "artpipe", "capabilities"):
        return parts[3]


def plugin_selection(files, paths, root=ROOT, *, scope=None):
    """Return the exclusive plugin scope, or None when a shared file changed."""
    kinds, recipes = set(), set()
    for path in files:
        if kind := capability(path):
            kinds.add(kind)
        elif (path.parent == Path("eval/artpipe") and
              (match := re.fullmatch(r"test_capability_([a-z][a-z_0-9]*)\.py", path.name))):
            kinds.add(match[1])
        elif path.parent == Path("workflows/artpipe") and path.suffix == ".json":
            recipes.add(path.stem)
        else:
            return None
    if not kinds and not recipes:
        return {}
    owned = {}
    for kind in sorted(kinds | recipes):
        folder = root / "tools/artpipe/capabilities" / kind
        try:
            declared = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # The normal check reports invalid manifests. A recipe without
            # a matching plugin may instead be a built-in or shared workflow.
            if kind not in kinds:
                return None
            declared = {}
        if isinstance(declared, dict) and isinstance(declared.get("tests"), list):
            owned.update({Path(p): kind for p in declared["tests"] if isinstance(p, str)})
        owned[Path(f"eval/artpipe/test_capability_{kind}.py")] = kind
    if scope is not None:
        scope.update(kinds | recipes)
    selected = {}
    for path in paths:
        if path == Path("eval/artpipe/test_architecture.py"):
            selected[path] = "plugin discovery, check and describe"
        elif path in owned:
            selected[path] = f"tests for plugin {owned[path]}"
        elif (kind := capability(path)) and kind in kinds | recipes:
            selected[path] = f"inside plugin {kind}"
    return selected


def affected(files, tests, root=ROOT, *, reasons=None, read=None, scope=None):
    """Map changed paths to tests, preserving a concrete reason for each match."""
    why = reasons if reasons is not None else {}
    plugins = plugin_selection(files, tests, root, scope=scope)
    if plugins is not None:
        why.update(plugins)
        return sorted(why)
    # Only shared changes need the project import graph and all test sources.
    if read:
        tests = {p: read(p) for p in tests}
    changed = {}

    def all_tests(reason):
        for path in tests:
            why.setdefault(path, reason)
        return sorted(why)

    for p in sorted(files):
        names = set()
        if p in tests:
            why[p] = "changed test"
            names.add(p.stem)
        elif p.name == ".gitignore":
            continue
        elif kind := capability(p):
            names.update((kind, "capability_" + kind, "architecture", "core_stdlib"))
            for t, src in tests.items():
                if t.parts[:4] == p.parts[:4] or f'"{kind}"' in src or f"'{kind}'" in src:
                    why.setdefault(t, f"references plugin {kind}")
        elif p.suffix == ".md" or p.parts[0] == "docs":
            for t, src in tests.items():
                if p.name in src:
                    why.setdefault(t, f"references {p}")
            if p.parts[0] == "docs":
                names.add("catalog")
        elif p.parts[0] == "models" or "models" in p.parts or p.name.endswith(".lock.json") or p.name == "engines.json":
            names.update(("model_profiles", "steer", "core_stdlib", "comfy_env", "repaint_block"))
        elif p.parts[:3] == ("eval", "artpipe", "corpus"):
            names.add("corpus")
        elif p.parts[:3] == ("eval", "artpipe", "samples"):
            names.add("samples")
        elif p.parts[:3] == ("eval", "artpipe", "quality2d"):
            names.add("quality2d")
        elif p.parts[:3] == ("eval", "artpipe", "localfix"):
            names.add("localfix")
        elif p.parts[0] == "workflows":
            names.update(("core_stdlib", "steer", p.stem.replace("-", "_")))
            for t, src in tests.items():
                if p.name in src:
                    why.setdefault(t, f"references {p}")
            if (root / p).is_file():
                names.update(re.findall(r'"(?:kind|goal)"\s*:\s*"(\w+)"', (root / p).read_text()))
        elif p.name in ("art", "art.py", "art-dev"):
            names.update(("art", "art_dev", "launch", "core_stdlib"))
        elif p.suffix == ".py":
            name = p.stem.removeprefix("test_")
            names.update((name, name.removesuffix("_scene")))
            if name in {"main", "contract", "steer", "paths", "model_profiles"}:
                names.update(("core_stdlib", "launch"))
        else:
            return all_tests(f"unclassified change to {p}")
        for name in names:
            changed.setdefault(name, p)
    if not changed:
        return sorted(why)
    try:
        graph = {}
        for base in (root / "tools/artpipe", root / "tools/dev"):
            if not base.is_dir():
                continue
            for path in base.rglob("*.py"):
                rel = path.relative_to(root)
                if rel in tests:
                    continue
                kind = capability(rel)
                name = "capability_" + kind if kind else path.stem
                graph.setdefault(name, set()).update(imports(path.read_text()))
        # The runner is a CLI leaf. Its own regression suite exercises this entry point.
        graph.get("main", set()).discard("testrun")
        graph.get("dev_main", set()).discard("testrun")
        graph.update({p.stem: imports(p.read_text()) for p in (root / "eval").rglob("*.py")
                      if p.relative_to(root) not in tests})
        deps = {path: imports(src) for path, src in tests.items()}
        for path, names in deps.items():
            if kind := capability(path):
                names.add("capability_" + kind)
        while True:
            size = len(changed)
            for path, names in deps.items():
                name = path.stem.removeprefix("test_")
                if name in changed:
                    why.setdefault(path, f"matches {name} via {changed[name]}")
                elif hits := names & changed.keys():
                    via = min(hits)
                    why.setdefault(path, f"depends on {via} via {changed[via]}")
            for name, names in graph.items():
                if hits := names & changed.keys():
                    changed.setdefault(name, changed[min(hits)])
            for path in why:
                changed.setdefault(path.stem, path)
            if len(changed) == size:
                break
    except SyntaxError as exc:
        return all_tests(f"import scan failed ({exc.msg})")
    return sorted(why)


def stamp():
    t = os.times()
    return time.monotonic(), t.user + t.system + t.children_user + t.children_system


def elapsed(start):
    return {k: round(x - y, 4) for k, x, y in zip(("wall_s", "cpu_s"), stamp(), start)}


# Installed once per worker. Include children in CPU time and count actual (unmocked) launches.
_launches = Counter()
_file_ops = Counter()
_fixtures = {}
_generated = {}
_hits = Counter()
_test_home = None
_runtime_fixtures = ()


@lru_cache(maxsize=None)
def fixture_version(source):
    return hashlib.sha256(Path(source).read_bytes()).digest()


def cached_fixture(source, label, build):
    """Reuse only immutable input bytes. A source edit invalidates its fixtures."""
    key = hashlib.sha256(fixture_version(source) + repr(label).encode()).hexdigest()
    if key in _fixtures:
        _hits["hits"] += 1
    else:
        _generated[key] = _fixtures[key] = bytes(build())
        _hits["built"] += 1
    return _fixtures[key]


def read_fixtures(path):
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            return {key: archive.read(key) for key in archive.namelist()}
    except (OSError, zipfile.BadZipFile):
        return {}  # A missing or damaged cache is a cold start.


def save_fixtures(path, generated):
    """Publish immutable input bytes and retain other runs' completed entries."""
    import zipfile

    from render_lock import file_lock

    if not generated:
        return
    temp = None
    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        with file_lock(path.with_name(path.name + ".lock"), track=False):
            entries = read_fixtures(path) | generated
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                temp = Path(f.name)
                with zipfile.ZipFile(f, "w") as archive:
                    for key in list(entries)[-32:]:
                        archive.writestr(key, entries[key])
            os.replace(temp, path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


def count_stats(frame, event, arg, stat=os.stat, lstat=os.lstat):
    # CPython emits no audit event for these calls. Profile only for --details.
    if event == "c_call":
        if arg is stat:
            _file_ops["stat"] += 1
        elif arg is lstat:
            _file_ops["lstat"] += 1


@lru_cache(maxsize=16)
def guard_roots(shared, root, prefix, interpreter):
    allowed = [prefix, interpreter, root / "data/artpipe/tmp", root / "packages/devtools"]
    guarded = [Path(home) / folder for home in (shared, root)
               for folder in ("comfyui", "models", "data", "output", "input", "packages")]

    def boundaries(paths):
        plain = frozenset(os.path.normcase(os.fspath(path)) for path in paths)
        return plain, tuple(path.rstrip(os.sep) + os.sep for path in plain)

    return boundaries(allowed), boundaries(guarded)


def guard(path, shared=runtime_home):
    """Fail accidental access to live data, including via a stale imported constant."""
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    absolute = os.path.abspath(os.fsdecode(path))
    p = os.path.normcase(absolute)
    allowed, guarded = guard_roots(shared, ROOT, sys.prefix, sys.base_prefix)
    # The interpreter may be inside the installation. Compare directory boundaries
    # so an adjacent directory cannot inherit the interpreter or scratch exception.
    if p in allowed[0] or p.startswith(allowed[1]):
        return
    if p in guarded[0] or p.startswith(guarded[1]):
        raise AssertionError(f"Test accessed the shared runtime: {absolute}")


def audit(event, args):
    if event in ("open", "os.listdir", "os.scandir"):
        _file_ops[event] += 1
    elif event == "compile" and isinstance(args[1], str) and args[1].endswith(".py"):
        _file_ops["compile"] += 1
    if event in ("open", "os.listdir", "os.scandir", "os.mkdir", "os.remove", "os.rmdir", "os.rename"):
        guard(args[0])
        if event == "os.rename":
            guard(args[1])
    elif event == "subprocess.Popen":
        name = Path(os.fsdecode(args[0])).name
        _launches["blender" if "org.blender.Blender" in args[1] else name] += 1
    if event == "socket.connect" and isinstance(args[1], tuple) and args[1][1] == 8188:
        raise AssertionError("Mock ComfyUI in offline tests")


def stage_runtime_fixtures(base):
    from capabilities.fracture.plan import needs

    # The offline solid and colour fixtures need the pinned native libraries,
    # even though their case runtimes may never access the installation.
    colour = runtime_path("packages/delivery/PyOpenColorIO")
    libraries = [Path(needs({})["commands"][0]), *colour.glob("*.so"), *colour.glob("*.py")]
    for library in libraries:
        if not library.is_file() or library.is_symlink():
            continue
        staged = base / "runtime-fixtures" / library.relative_to(runtime_home)
        staged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(library, staged)
        if os.name == "posix":
            staged.chmod(staged.stat().st_mode & ~0o222)
    compiler = runtime_path("packages/altvisual/lib")
    if (compiler / "numba").is_dir():
        shutil.copytree(compiler, base / "compiler-fixture/lib", ignore=shutil.ignore_patterns("__pycache__"))


def restore_runtime_fixtures():
    for source, relative in _runtime_fixtures:
        target = _test_home / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)


class Results(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.timings = []

    def startTest(self, test):
        super().startTest(test)
        self.start = stamp()
        self.before = _launches.copy()
        self.variants = Counter()
        self.problems = self.problem_count()
        # Keep the path stable for modules which captured a lock or cache path
        # at import, but never reuse the last case's files. Class-level fixtures
        # live in the separate temporary directory.
        if _test_home is not None and any(_test_home.iterdir()):
            shutil.rmtree(_test_home)
            _test_home.mkdir()
        restore_runtime_fixtures()

    def problem_count(self):
        return len(self.failures) + len(self.errors) + len(self.unexpectedSuccesses)

    def addSubTest(self, test, subtest, err):
        self.variants["failed" if err else "passed"] += 1
        super().addSubTest(test, subtest, err)

    def stopTest(self, test):
        skipped = any(t is test for t, _ in self.skipped)
        self.timings.append(dict(test=test.id(), **elapsed(self.start), launches=_launches - self.before,
                                 skipped=skipped, passed=not skipped and self.problem_count() == self.problems,
                                 subtests=self.variants))
        super().stopTest(test)


def pass_counts(timings):
    # Class-level skips have no individual startTest/stopTest events. Subtracting
    # all skip events from testsRun can otherwise yield more than 100 percent.
    executed = sum(not t["skipped"] for t in timings)
    passed = sum(t["passed"] for t in timings)
    return dict(executed=executed, passed=passed, pass_pct=round(passed * 100 / executed, 2) if executed else None)


def sort_held(failures, timings, listed):
    """Split the failures of a run without 3D: real ones, and the listed tests that need 3D.

    A listed test that passes all the same is a failure too, or the list would hide its next fault.
    """
    def ident(name):
        found = re.search(r"\(([\w.]+)\)", name)
        return found[1] if found else name

    expected = {ident(name) for name, _ in failures} & listed
    real = [row for row in failures if ident(row[0]) not in listed]
    real += [(t["test"], f"passes without 3D: take it off {HELD_TESTS}") for t in timings if t["passed"] and t["test"] in listed]
    return real, sorted(expected)


def end_with_parent(parent):
    """Give each POSIX worker its own group, and bind Linux workers to the parent."""
    if os.name == "posix":
        os.setsid()
    if sys.platform != "linux":
        return
    import ctypes
    import signal

    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    if os.getppid() != parent:  # it ended before the call above
        os._exit(1)


def init_worker(cover, base, tools, details=False, fixtures=None, threads=TEST_THREADS, parent=None):
    if parent is not None:
        end_with_parent(parent)
    # Each process gets a disposable runtime. Rebind modules imported by the
    # launcher (render_lock's default argument otherwise keeps the live path).
    global _runtime_fixtures, _test_home
    home = Path(base) / str(os.getpid())
    _fixtures.update(fixtures or {})
    home.mkdir()
    _test_home = home / "runtime"
    _test_home.mkdir()
    staged = Path(base) / "runtime-fixtures"
    _runtime_fixtures = tuple((path, path.relative_to(staged)) for path in staged.rglob("*") if path.is_file())
    restore_runtime_fixtures()
    # Offline workers must not start a transient service under the desktop's user manager.
    os.environ.pop("XDG_RUNTIME_DIR", None)
    os.environ.pop("DBUS_SESSION_BUS_ADDRESS", None)
    if os.environ.get("ARTPIPE_TEST_ENGINES") != "1":
        os.environ.pop("ARTPIPE_GODOT", None)
        os.environ.pop("ARTPIPE_XVFB", None)
    os.environ.update(tools, ARTPIPE_THREADS=str(capacity.threads(threads)),
                      ARTPIPE_HOME=str(_test_home), ARTPIPE_TESTS=str(runtime_home), TMPDIR=str(home), TEMP=str(home), TMP=str(home),
                      XDG_CACHE_HOME=str(_test_home / "cache"), TORCH_HOME=str(_test_home / "torch"),
                      XDG_CONFIG_HOME=str(_test_home / "config"), XDG_DATA_HOME=str(_test_home / "data"),
                      HF_HOME=str(_test_home / "hf"))
    compiler = Path(base) / "compiler-fixture"
    if compiler.is_dir():
        copies = json.loads(os.environ.get("ARTPIPE_PACKAGE_COPIES") or "{}")
        copies[str(_test_home / "packages/altvisual")] = str(compiler)
        os.environ["ARTPIPE_PACKAGE_COPIES"] = json.dumps(copies)
        os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(base) / "compiler-cache"))
    tempfile.tempdir = str(home)
    # A relative filename should resolve inside the sandbox. CPython's audit
    # hook also receives bare child names from dir_fd based temporary cleanup.
    os.chdir(home)
    sys.path.insert(0, str(ROOT))
    from no_servers import watch

    # Install the ordinary test guard before the fallback audit hook. It keeps
    # the same refusal for direct tests and suite runs, including child commands.
    watch(runtime_home, ROOT)
    sys.addaudithook(audit)
    if details:
        sys.setprofile(count_stats)
    reset_worker_imports(cover)


def reset_worker_imports(cover):
    # A fork also inherits the broker's reference to the old paths module and
    # ComfyUI's server, output and lock paths, even after deleting paths itself.
    scoped = {"paths", "probe", "render_lock", "model_profiles", "model_records", "steer", "contract", "main", "dev_main",
              "art", "art_dev", "sound", "broker", "broker_runner", "visual", "video", "spatial",
              "installation", "portable", "acestep", "looklock", "capacity", "placement",
              "catalog_cli", "catalog", "job_queue", "choice", "own_model", "repair_families",
              "samples", "samples_choice"}
    for name, mod in list(sys.modules.items()):
        if not cover and name not in scoped and not name.startswith("comfy_"):
            continue
        if name not in (__name__, "__main__", "__mp_main__") and str(
                getattr(mod, "__file__", "")).startswith((str(TOOLS) + os.sep, str(DEV_TOOLS) + os.sep)):
            del sys.modules[name]


def tracer():
    import coverage
    return coverage.Coverage(config_file=False, data_file=None,
                             include=[str(TOOLS / "*.py"), str(DEV_TOOLS / "*.py"), str(ROOT / "art.py")])


# Resetting coverage for every module discards its recorded filename lookups.
# A worker can return cumulative line sets because the parent takes their union.
worker_tracer = lru_cache(maxsize=1)(tracer)


def start_trace(trace):
    """Avoid coverage.py 7.10's inspect.stack scan for a diagnostic string."""
    from coverage import collector
    from unittest.mock import patch

    def origin():
        # Preserve the collector creation site without loading source text or
        # resolving every imported module. Leave tracing and analysis intact.
        return "\n".join(f"{frame.f_code.co_name} : {frame.f_code.co_filename}:{line}"
                         for frame, line in traceback.walk_stack(None))

    with patch.object(collector, "short_stack", origin, create=True):
        trace.start()


def reset_memory_peak():
    if sys.platform == "linux":
        try:
            Path("/proc/self/clear_refs").write_text("5", encoding="ascii")
            return True
        except OSError:
            pass  # A worker can still report its lifetime high-water mark.
    return False


def discard_fixture_aliases():
    """A helper on one test's search path must not shadow another test's helper."""
    visible = {os.path.normcase(os.path.abspath(path)) for path in sys.path if isinstance(path, str)}
    evaluation = os.path.normcase(str(ROOT / "eval")) + os.sep
    development = os.path.normcase(str(DEV_TOOLS))
    for name, module in list(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        if "." in name or not isinstance(origin, str) or getattr(module, "__path__", None) is not None:
            continue
        origin = os.path.normcase(origin)
        directory = os.path.dirname(origin)
        helper = origin.startswith(evaluation) or (origin.startswith(development + os.sep) and directory != development)
        if helper and directory not in visible:
            sys.modules.pop(name, None)


def import_test_module(path, name):
    source = (ROOT / path).resolve()
    if all(part.isidentifier() for part in path.with_suffix("").parts):
        cached = sys.modules.get(name)
        spec = importlib.util.find_spec(name) if cached is None else None
        origin = spec.origin if spec else getattr(cached, "__file__", None)
        if not origin or Path(origin).resolve() != source:
            raise ImportError(f"{path.as_posix()} resolved to {origin or 'no file'} as {name}")
        module = importlib.import_module(name)
        if not getattr(module, "__file__", None) or Path(module.__file__).resolve() != source:
            raise ImportError(f"{path.as_posix()} loaded a different file as {name}")
        return module
    # Literal dots and other non-package names must not alias a directory
    # hierarchy. Load those files under an identity derived from the whole path.
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load test file {path.as_posix()}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_module(path, cover):
    start = stamp()
    module_peak = reset_memory_peak()
    launches, ops = _launches.copy(), _file_ops.copy()
    before_hits = _hits.copy()
    trace = worker_tracer() if cover else None
    result = Results()
    errors = []
    parts = path.with_suffix("").parts
    by_file = not all(part.isidentifier() for part in parts)
    module_name = "_artpipe_test_file_" + os.fsencode(path.as_posix()).hex() if by_file else ".".join(parts)
    module_skip = None
    saved_path = sys.path[:]
    sys.path.insert(0, str(ROOT / path.parent))
    # A module of the same name from another folder (psd, rig) must not stand in for the test's neighbour.
    beside = {p.stem for p in (ROOT / path.parent).glob("*.py")}
    hidden = {n: sys.modules.pop(n) for n in beside & set(sys.modules)
              if Path(getattr(sys.modules[n], "__file__", None) or "").parent != ROOT / path.parent}
    try:
        if trace:
            start_trace(trace)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            module = import_test_module(path, module_name)
            unittest.TestLoader().loadTestsFromModule(module).run(result)
    except unittest.SkipTest as exc:
        module_skip = str(exc)
    except (Exception, SystemExit):
        errors.append((str(path), traceback.format_exc()))
    finally:
        if by_file:
            sys.modules.pop(module_name, None)
        sys.path[:] = saved_path
        sys.modules.update(hidden)
        discard_fixture_aliases()
        if trace:
            trace.stop()
    errors.extend((str(test), reason) for test, reason in result.failures + result.errors)
    errors.extend((str(test), "unexpected success") for test in result.unexpectedSuccesses)
    reasons = Counter(reason for _, reason in result.skipped)
    skipped = {test.id(): reason for test, reason in result.skipped}
    if module_skip is not None:
        reasons[module_skip] += 1
        skipped[module_name] = module_skip
    row = dict(module=path.as_posix(), **elapsed(start), tests=result.testsRun, skipped=sum(reasons.values()),
               skip_reasons=reasons, skipped_tests=skipped,
               failures=errors, launches=_launches - launches, file_ops=_file_ops - ops, timings=result.timings,
               process_peak_mib=host_info.process_peak_mib(),
               memory_peak_scope="module" if module_peak else "worker")
    if trace:
        data = trace.get_data()
        row["lines"] = {p: data.lines(p) for p in data.measured_files()}
    row["fixtures"] = _hits - before_hits
    row["generated"] = _generated.copy()
    _generated.clear()
    return row


def bake_threads(size, free):
    # Split remaining CPU capacity without starving ordinary test workers.
    # Explicit ARTPIPE_THREADS takes precedence over this automatic range.
    return capacity.threads(max(4, min(TEST_THREADS, (free - max(0, size - 2)) // 2)))


def limits(count, load, workers, blender_jobs):
    # Reserve one CPU for each other worker. Two small CPU bakes can then
    # overlap even when part of the load is waiting for the content drive.
    free = max(1, capacity.available_cpus() - math.ceil(load))
    size = min(count, workers or min(8, free))
    two_bakes = 2 * bake_threads(size, free) + max(0, size - 2)
    return size, min(size, blender_jobs or (2 if free >= two_bakes else 1))


def uses_blender(source):
    # Assertions about a plan's "blender" resource do not launch a renderer.
    return re.search(r"""blender_session|BlenderSession|ARTPIPE_BLENDER|blender_command|run_blender|
                         build_subjects\.build\(|org\.blender\.Blender|(?:which|subprocess\.\w+)\(\s*\[?\s*['"]blender['"]|
                         \[\s*['"]blender['"]\s*,\s*['"]-(?:\w|-[a-z])""", source, re.X | re.I)


def measured_costs(history):
    try:
        starting = json.loads(COSTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        starting = {}
    times = {name: row[0] for name, row in starting.items()}
    peaks = {name: row[1] for name, row in starting.items()}
    for entry in recent(history):
        for row in entry.get("by_module", []):
            key = row["module"]
            times[key] = row["wall_s"]
            # A local worker's high-water mark excludes renderer and codec children.
            if row.get("memory_peak_scope") == "module" and (amount := row.get("process_peak_mib")):
                peaks[key] = max(peaks.get(key, 0), math.ceil(amount))
    return times, peaks


def module_resources(path, source, peaks):
    blender = bool(uses_blender(source))
    memory = max(peaks.get(path.as_posix(), 0), BLENDER_RAM_MIB if blender else MODULE_RAM_MIB)
    # The reference at 8192 pixels tests the actual size ceiling, using its own process.
    if path.name == "test_inspect_memory.py":
        memory = max(memory, 4096)
    return memory, blender


def memory_headroom(override=None):
    total = host_info._physical_ram_mib() or 16384
    normal = min(4096, max(1024, total // 8)) if override is None else override
    return max(normal, lease_ram.queue_policy(runtime_home).get("ram_headroom_mib", 0))


def schedule(pool, tests, workers, blender_jobs, cover, *, reserve=None, peaks=None, wait_for_ram=False,
             large_pool=None, deadline=None):
    """Fill available slots in duration order while reserving headroom for admitted work."""
    from concurrent.futures import CancelledError, FIRST_COMPLETED, wait
    from concurrent.futures.process import BrokenProcessPool

    pending = {}
    submitted = {}
    resources = {path: module_resources(path, source, peaks or {}) for path, source in tests.items()}
    waiting = dict.fromkeys(tests)
    errors = {}
    stopped, memory_deadline = None, None
    while waiting or pending:
        completed = sorted((future for future in pending if future.done()), key=lambda f: pending[f][0])
        for future in completed:
            path, _ = pending.pop(future)
            try:
                error = future.exception(timeout=0)
                if error is not None:
                    if isinstance(error, BrokenProcessPool):
                        stopped = "A test worker exited unexpectedly"
                    errors[path] = f"{type(error).__name__}: {error}"
                    continue
                row = future.result(timeout=0)
            except CancelledError:
                errors[path] = "Test work was cancelled"
                continue
            except Exception as exc:
                errors[path] = f"Could not retrieve worker result: {type(exc).__name__}: {exc}"
                continue
            if not isinstance(row, dict) or not isinstance(row.get("module"), str):
                errors[path] = "Worker did not return a named module result"
                continue
            if row["module"] != path.as_posix():
                errors[path] = f"Worker returned {row['module']} for this path"
                claimed = Path(row["module"])
                if claimed in tests:
                    errors.setdefault(claimed, f"Result came from the worker assigned to {path.as_posix()}")
            yield row

        now = time.monotonic()
        expired = {path for path, until in pending.values() if now >= until}
        if expired or (deadline is not None and now >= deadline):
            reason = "Suite deadline expired" if not expired else "Stopped after a worker stalled"
            for path, _ in pending.values():
                errors[path] = f"Worker did not return within {MODULE_WAIT_S} seconds" if path in expired else reason
            errors.update(dict.fromkeys(waiting, reason))
            return errors, bool(pending)
        if not pending and stopped:
            errors.update(dict.fromkeys(waiting, stopped))
            break
        if not pending and not waiting:
            break
        available = host_info._physical_ram_mib(available=True) if reserve is not None else None
        remaining = max(0, available - reserve) if available is not None else None
        for path in list(waiting) if stopped is None else ():
            if len(pending) >= workers:
                break
            memory, blender = resources[path]
            active = [resources[task] for task, _ in pending.values()]
            if blender and sum(r[1] for r in active) >= blender_jobs:
                continue
            if memory >= LARGE_RAM_MIB and any(size >= LARGE_RAM_MIB and not (blender and rendering)
                                                for size, rendering in active):
                continue
            if remaining is None:
                if reserve is not None and pending:
                    break
            elif memory + sum(r[0] for r in active) > remaining:
                continue
            executor = large_pool if large_pool is not None and memory >= LARGE_RAM_MIB else pool
            try:
                future = executor.submit(run_module, path, cover)
            except Exception as exc:
                errors[path] = f"Could not submit module: {type(exc).__name__}: {exc}"
                stopped = "Stopped after test dispatch failed"
                waiting.pop(path)
                break
            if future in submitted:
                errors[path] = f"Executor reused the Future for {submitted[future].as_posix()}"
                stopped = "Stopped after the executor reused a Future"
                waiting.pop(path)
                break
            waiting.pop(path)
            submitted[future] = path
            pending[future] = path, time.monotonic() + MODULE_WAIT_S
            memory_deadline = None
        if pending:
            until = min(end for _, end in pending.values())
            if deadline is not None:
                until = min(until, deadline)
            wait(pending, timeout=min(1, max(0, until - time.monotonic())), return_when=FIRST_COMPLETED)
        elif waiting and not stopped:
            need = min(resources[path][0] for path in waiting)
            total = host_info._physical_ram_mib() if wait_for_ram else None
            reason = f"{available} MiB available, need {need} MiB for a module plus {reserve} MiB kept free"
            if available is not None and total is not None and total >= reserve + need:
                if memory_deadline is None:
                    memory_deadline = time.monotonic() + MEMORY_WAIT_S
                until = min(memory_deadline, deadline) if deadline is not None else memory_deadline
                left = until - time.monotonic()
                if left > 0:
                    time.sleep(min(.25, left))
                    continue
                reason = f"Memory admission deadline expired: {reason}"
            errors.update(dict.fromkeys(waiting, reason))
            break
    return errors, False


def kill_test_workers(pool):
    """Unblock pool shutdown when a test never returns (Python 3.12 has no kill_workers API)."""
    import signal

    for process in tuple((getattr(pool, "_processes", None) or {}).values()):
        try:
            if process.is_alive():
                if os.name == "posix" and os.getpgid(process.pid) == process.pid:
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
        except ProcessLookupError:
            pass


def account_modules(tests, rows, dispatch_errors):
    """Report every difference between selected paths and trustworthy results."""
    expected = {p.as_posix() for p in tests}
    counts = Counter(r["module"] for r in rows)
    required = {"wall_s", "tests", "skipped", "failures", "skip_reasons", "skipped_tests", "timings", "generated", "file_ops", "fixtures"}
    issues = {p.as_posix(): message for p, message in dispatch_errors.items()}
    for name in sorted(counts.keys() | expected):
        if name not in expected:
            issues[name] = "Unexpected result for an unselected module"
        elif counts[name] > 1:
            issues[name] = f"Module returned {counts[name]} results; expected exactly one"
        elif not counts[name]:
            issues.setdefault(name, "Module returned no result")
    for row in rows:
        if not required <= row.keys():
            issues.setdefault(row["module"], "Module returned an incomplete result")
    return ([row for row in rows if row["module"] not in issues],
            sorted(expected & issues.keys()), sorted(issues.items()))


def full_lines(summary):
    for name, reason in summary.get("failures", ()):
        yield f"FAIL {name}\n{str(reason).rstrip()}"
    if "error" in summary:
        yield f"FAIL {summary['error']}"
        return
    missed = len(summary.get("not_run_modules", ()))
    line = (f"{summary['passed']}/{summary['executed']} executed tests passed, "
            f"{summary['skipped']} skipped in {summary['modules']} modules, {summary['wall_s']:.1f}s")
    if missed:
        line += f", {missed} modules incomplete"
    if summary.get("over_budget"):
        line += f", exceeded {summary['budget_s']:g}s budget"
    yield line


def coverage_report(rows):
    trace = tracer()
    for row in rows:
        trace.get_data().add_lines(row.pop("lines"))
    modules = {}
    for p in [ROOT / "art.py", *sorted(TOOLS.rglob("*.py"))]:
        if p.name.startswith("test_") and capability(p.relative_to(ROOT)):
            continue
        _, statements, _, missing, _ = trace.analysis2(str(p))
        modules[p.relative_to(ROOT).as_posix()] = [len(statements) - len(missing), len(statements)]
    hit, total = map(sum, zip(*modules.values()))
    return {"percent": round(100 * hit / max(1, total), 2), "lines": modules}


def recent(path):
    if path.exists():
        with path.open(encoding="utf-8") as history:
            for line in deque(history, maxlen=100):
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue  # Ignore an interrupted append.


def skipped_line(summary):
    """What did not run, by reason, for the last line of a run. A fault once got through behind 27 tests that were skipped in silence."""
    reasons = sorted(summary["skip_reasons"].items(), key=lambda r: (-r[1], r[0]))
    return f"NOT RUN: {summary['skipped']} of {summary['tests']} tests were skipped. " + "; ".join(f"{n} x {why}" for why, n in reasons) if reasons else "Every test ran, none was skipped."


def report(path):
    full, partial, measured = deque(maxlen=10), deque(maxlen=10), deque(maxlen=2)
    for row in recent(path):
        if not row.get("changed") and row.get("coverage"):
            measured.append(row["coverage"])
        (partial if row.get("changed") else full).append(row)

    def trend(rows):
        return [{k: r[k] for k in ("at", "checkout", "wall_s", "cpu_s", "load", "tests",
                                   "skipped", "ok", "budget_s", "scratch", "file_ops", "fixtures",
                                   "pass_pct", "subtests", "setup_s", "pool_load", "blender_jobs",
                                   "blender_threads", "io_full_pct", "import_s") if k in r}
                for r in rows]

    out = dict(ok=True, history=str(path), full=trend(full), changed=trend(partial),
               slowest=(full or partial)[-1]["slowest"] if full or partial else [])
    if measured:
        out["coverage_pct"] = measured[-1]["percent"]
    if len(measured) == 2:
        old, new = measured
        out["change_pp"] = round(new["percent"] - old["percent"], 2)
        out["changed_lines"] = {p: [old["lines"].get(p), new["lines"].get(p)]
                                for p in sorted(old["lines"].keys() | new["lines"].keys())
                                if old["lines"].get(p) != new["lines"].get(p)}
    return out


def preload(tests):
    """Share expensive imports only when multiple selected modules use them."""
    timings = {}
    for name, marker in (("numpy", "numpy"), ("numpy.testing", "np.testing"),
                         ("numpy.random", "np.random"), ("PIL.Image", "PIL"),
                         ("PIL.ImageDraw", "ImageDraw"), ("cv2", "import litsprite")):
        if sum(marker in s for s in tests.values()) >= 2:
            before = time.monotonic()
            with contextlib.suppress(ImportError):
                module = importlib.import_module(name)
                if name == "PIL.Image":
                    module.preinit()
                elif name == "cv2":
                    # Keep OpenCV's thread pool inactive across the fork.
                    module.setNumThreads(1)
            timings[name] = round(time.monotonic() - before, 4)
    return timings


def io_pressure():
    """Linux percentage of the last minute spent stalled on I/O, if available."""
    try:
        for line in Path("/proc/pressure/io").read_text().splitlines():
            if line.startswith("full "):
                for item in line.split():
                    if item.startswith("avg60="):
                        return float(item[6:])
    except (OSError, ValueError):
        pass
    return None


def collect(ref, share):
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

    @lru_cache(maxsize=None)
    def source(path):
        return (ROOT / path).read_text(encoding="utf-8")

    paths = discover()
    reasons, scope = {}, set()
    if ref:
        paths = affected(changed_files(ref), paths, reasons=reasons, read=source, scope=scope)
    tests = {p: source(p) for p in paths}
    # Full suites can import libraries now. Changed runs first need the
    # selected plugin names, then overlap library imports with preflight.
    timings = preload(tests) if share and not ref and len(tests) > 1 else {}
    return tests, timings, {p.as_posix(): reasons[p] for p in paths if p in reasons}, scope


_startup = None


def start_setup(options):
    """Overlap selection or shared library loading with the stdlib CLI."""
    global _startup
    # argparse otherwise probes the terminal for each option. With redirected
    # output that can mean thousands of ioctls on the content drive. LANGUAGE
    # skips failed gettext lookups without changing filesystem encoding.
    os.environ.update(LANGUAGE="C", COLUMNS="80", LINES="24")
    if sys.platform != "linux":
        return
    # Use the same option parser as main. Overlap Git and discovery with
    # importing the CLI, deferring errors and help to its normal parser.
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    add_options(parser)
    try:
        args, unknown = parser.parse_known_args(options)
    except argparse.ArgumentError:
        return
    if not unknown and not args.report and args.workers is None:
        pool = ThreadPoolExecutor(max_workers=1)
        _startup = pool, pool.submit(collect, args.changed, True)


def command(args, check):
    global _startup
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    import multiprocessing

    start = stamp()
    start = (float(os.environ.pop("ARTPIPE_TEST_STARTED", start[0])), start[1])
    path = runtime_path(HISTORY)
    if args.report:
        return report(path)
    os.environ["ARTPIPE_THREE_D"] = "0" if args.three_d_off else "1"      # the workers inherit it
    if any(n is not None and n < 1 for n in (args.blender_jobs, args.workers)):
        raise ValueError("Worker counts must be positive")
    budget = args.budget if args.budget is not None else (None if args.full else 300)
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise ValueError("Budget must be positive and finite")
    if args.keep_free_mib is not None and args.keep_free_mib < 0:
        raise ValueError("Available RAM reserve cannot be negative")
    reserve = memory_headroom(args.keep_free_mib)
    load = round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else 0
    pressure = io_pressure()
    if args.coverage:
        sys.path.insert(0, str(ROOT / "packages/devtools"))
        try:
            tracer()
        except ImportError as exc:
            raise ValueError("Install coverage in packages/devtools (docs/dev/process/TESTING.md)") from exc

    context = multiprocessing.get_context("fork" if sys.platform == "linux" and not args.full else "spawn")
    # Join the loader before forking. A selected run loads only its dependencies.
    shared = context.get_start_method() == "fork" and args.workers != 1
    if _startup is None:
        loader = ThreadPoolExecutor(max_workers=1)
        loading = loader.submit(collect, args.changed, shared)
    else:
        loader, loading = _startup
        _startup = None
    with loader:
        scope = set()
        if args.changed:
            tests, import_s, selection, scope = loading.result()
            warming = loader.submit(preload, tests) if shared and len(tests) > 1 else None
        wall, cpu = time.monotonic(), time.thread_time()
        preflight = check(core=True, plugin_kinds=scope) if scope else check(core=True)
        check_time = dict(wall_s=round(time.monotonic() - wall, 4), cpu_s=round(time.thread_time() - cpu, 4))
        if not args.changed:
            tests, import_s, selection, _ = loading.result()
        elif warming:
            import_s = warming.result()
        if scope:
            check_time["plugins"] = sorted(scope)
    failures = list(preflight["errors"].items()) + gate_errors(tests)
    pool_load = load
    workers = blender_jobs = threads = 0
    rows = []
    dispatch_errors = {}
    tools = {}
    setup_s = elapsed(start)["wall_s"]
    if tests:
        try:
            with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as base:
                if args.full:
                    stage_runtime_fixtures(Path(base))
                heavy = sum(bool(uses_blender(src)) for src in tests.values())
                tools = detect_tools(Path(base), need_blender=bool(heavy),
                                     web_tools=any(p.name == "test_webformats.py" for p in tests))
                uses_cache = any("cached_fixture" in src or "video_fixtures" in src for src in tests.values())
                fixtures = read_fixtures(runtime_path(FIXTURES)) if uses_cache else {}
                # Imports and the recipe check can outlast a burst of disk load.
                # Use fresh headroom for the pool and retain the initial reading.
                if hasattr(os, "getloadavg"):
                    pool_load = round(os.getloadavg()[0], 2)
                workers, blender_jobs = limits(len(tests), pool_load, args.workers, args.blender_jobs)
                if (available := host_info._physical_ram_mib(available=True)) is not None:
                    workers = min(workers, max(1, (available - reserve) // MODULE_RAM_MIB))
                blender_jobs = min(blender_jobs, workers)
                free = max(1, capacity.available_cpus() - math.ceil(pool_load))
                threads = bake_threads(workers, free) if blender_jobs > 1 else capacity.threads(TEST_THREADS)
                if not heavy:
                    blender_jobs = 0
                estimates, peaks = measured_costs(path)
                tests = {p: tests[p] for p in sorted(tests, key=lambda p: -estimates.get(p.as_posix(), 0))}
                setup_s = elapsed(start)["wall_s"]
                with contextlib.ExitStack() as pools:
                    init = dict(mp_context=context, initializer=init_worker,
                                initargs=(args.coverage, base, tools, args.details, fixtures, threads, os.getpid()))
                    large_slots = max(1, blender_jobs) if args.full else 0
                    # Release a large module's allocator and imports before another
                    # large module starts. Small modules share their cheap workers.
                    large = pools.enter_context(ProcessPoolExecutor(large_slots, max_tasks_per_child=1, **init)) if large_slots else None
                    pool = pools.enter_context(ProcessPoolExecutor(max(1, workers - large_slots), **init))
                    batches = schedule(pool, tests, workers, blender_jobs, args.coverage, reserve=reserve,
                                       peaks=peaks, wait_for_ram=args.full, large_pool=large,
                                       deadline=None if args.budget is None else start[0] + args.budget)
                    try:
                        while True:
                            rows.append(next(batches))
                    except StopIteration as done:
                        dispatch_errors, stalled = done.value
                    except Exception as exc:
                        stalled = True
                        returned = {r["module"] for r in rows}
                        reason = f"Test dispatch failed: {type(exc).__name__}: {exc}"
                        dispatch_errors = {p: reason for p in tests if p.as_posix() not in returned}
                        failures.append(("test dispatch", reason))
                    if stalled:
                        kill_test_workers(pool)
                        if large is not None:
                            kill_test_workers(large)
        except Exception as exc:
            failures.append(("test setup", f"{type(exc).__name__}: {exc}"))
    rows, not_run, accounting = account_modules(tests, rows, dispatch_errors)
    failures.extend(accounting)
    generated = {k: v for row in rows for k, v in row.pop("generated").items()}
    if generated:
        try:
            save_fixtures(runtime_path(FIXTURES), generated)
        except OSError as exc:
            failures.append(("test fixture cache", str(exc)))
    reasons = Counter()
    for row in rows:
        failures.extend(row.pop("failures"))
        reasons.update(row.pop("skip_reasons"))
    timings = [t for row in rows for t in row.pop("timings")]
    needs_3d = None
    if args.three_d_off:
        listed = {line.strip() for line in (ROOT / HELD_TESTS).read_text(encoding="utf-8").splitlines() if line.strip() and line[0] != "#"}
        failures, needs_3d = sort_held(failures, timings, listed)
    summary = dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds"), checkout=ROOT.name,
                   changed=args.changed, three_d=not args.three_d_off, workers=workers, load=load, check=check_time, modules=len(rows),
                   import_s=import_s, pool_load=pool_load, io_full_pct=pressure, blender_threads=threads if blender_jobs else 0,
                   scratch=os.environ.get("ARTPIPE_TEST_SCRATCH", "disk"), setup_s=setup_s, blender_jobs=blender_jobs,
                   tools={name: name in tools for name in sorted(TOOL_ENV)}, skip_reasons=reasons,
                   skipped_tests={k: v for r in rows for k, v in r.pop("skipped_tests").items()},
                   tests=sum(r["tests"] for r in rows), skipped=sum(r["skipped"] for r in rows),
                   failures=failures, slowest=sorted(timings, key=lambda r: -r["wall_s"])[:50 if args.full else 10],
                   budget_s=budget, ram_headroom_mib=reserve, not_run_modules=not_run)
    if args.changed:
        summary["selection"] = selection
    if needs_3d is not None:
        summary["needs_3d"] = needs_3d
    if args.coverage:
        summary["coverage"] = coverage_report(rows)
    summary.update(pass_counts(timings))
    summary["subtests"] = sum((t["subtests"] for t in timings), Counter())
    summary["file_ops"] = sum((r["file_ops"] for r in rows), Counter())
    summary["fixtures"] = sum((r["fixtures"] for r in rows), Counter())
    summary.update(elapsed(start))
    summary["over_budget"] = budget is not None and summary["wall_s"] > budget
    summary["ok"] = not failures and not summary["over_budget"]
    rows.sort(key=lambda r: -r["wall_s"])
    from render_lock import file_lock

    path.parent.mkdir(exist_ok=True, parents=True)
    with file_lock(path.with_name(path.name + ".lock"), track=False), path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(summary, by_module=rows, failures=[t for t, _ in failures]),
                           separators=(",", ":")) + "\n")
    if args.details:
        summary.update(by_module=rows, timings=timings)
    return summary

"""Offline tests for portable launchers (art, art.py), render_lock, and qvoice lock scope."""

import ast
import errno
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import render_lock as rl  # noqa: E402
import qwen_env  # noqa: E402, F401  qvoice.main imports it, and it needs the real render_lock

SCRATCH = ROOT / "data/artpipe/tmp"


def scratch():
    """The project's git-ignored scratch folder, created on demand: a fresh worktree has none."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return SCRATCH


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


art_launcher = _load_module("art_launcher", ROOT / "art.py")
art_dev_launcher = _load_module("art_dev_launcher", ROOT / "tools/dev/art_dev.py")


class RenderLockNativePosixTests(unittest.TestCase):
    """Native POSIX fcntl.flock tests (run on Linux/macOS)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=scratch())
        self.addCleanup(self.temp.cleanup)
        self.lock_file = Path(self.temp.name) / "sub" / "render.lock"

    @unittest.skipIf(os.name == "nt", "POSIX flock test")
    def test_acquires_and_releases_on_normal_and_error_exit(self):
        import fcntl

        with rl.render_lock(self.lock_file) as yielded:
            self.assertEqual(yielded, self.lock_file)
            self.assertTrue(self.lock_file.is_file())
            with self.lock_file.open("a+b") as probe:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

        # Immediately acquirable after normal exit.
        with self.lock_file.open("a+b") as probe:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)

        # Still released when an exception escapes the context.
        with self.assertRaises(RuntimeError):
            with rl.render_lock(self.lock_file):
                raise RuntimeError("simulated render failure")

        with self.lock_file.open("a+b") as probe:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)

    @unittest.skipIf(os.name == "nt", "POSIX cross-process flock test")
    def test_cross_process_blocking_exclusion(self):
        import select

        child_code = "\n".join(
            [
                "import sys, time",
                f"sys.path.insert(0, {str(ROOT / 'tools/artpipe')!r})",
                "from render_lock import render_lock",
                "print('ready', flush=True)",
                "with render_lock(sys.argv[1]):",
                "    print(time.monotonic(), flush=True)",
            ]
        )
        cmd = [sys.executable, "-B", "-I", "-S", "-c", child_code, str(self.lock_file)]
        with rl.render_lock(self.lock_file):
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
            self.addCleanup(proc.stdout.close)
            try:
                self.assertTrue(select.select([proc.stdout], [], [], 300)[0], "child never started")
                self.assertEqual(proc.stdout.readline(), "ready\n")
                self.assertFalse(select.select([proc.stdout], [], [], .15)[0], "child acquired a held lock")
                released_at = time.monotonic()
            except Exception:
                proc.kill()
                proc.wait()
                raise
        try:
            self.assertEqual(proc.wait(timeout=300), 0)
            self.assertGreaterEqual(float(proc.stdout.readline()), released_at)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def test_invalid_poll_interval_rejected(self):
        with self.assertRaises(ValueError):
            with rl.render_lock(self.lock_file, poll_interval=0):
                pass


class RenderLockSimulatedWindowsTests(unittest.TestCase):
    """Simulated Windows msvcrt byte-range lock tests (does not prove native Windows)."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=scratch())
        self.addCleanup(self.temp.cleanup)
        self.lock_file = Path(self.temp.name) / "win.lock"

    def _fake_msvcrt(self, fail_sequence):
        calls = []
        seq = list(fail_sequence)

        class FakeMsvcrt:
            LK_NBLCK = 2
            LK_UNLCK = 0

            @staticmethod
            def locking(fd, mode, nbytes):
                calls.append((fd, mode, nbytes))
                if mode == FakeMsvcrt.LK_NBLCK and seq:
                    err = seq.pop(0)
                    if err is not None:
                        raise err

        return FakeMsvcrt, calls

    def test_blocking_retry_and_release_on_normal_and_error_exit(self):
        fake, calls = self._fake_msvcrt(
            [
                PermissionError(errno.EACCES, "locked"),
                OSError(errno.EDEADLK, "retry"),
                BlockingIOError(errno.EAGAIN, "busy"),
                None,
            ]
        )
        sleeps = []
        with mock.patch.object(rl, "_is_windows", return_value=True), mock.patch.dict(
            sys.modules, {"msvcrt": fake}
        ), mock.patch.object(rl.time, "sleep", side_effect=sleeps.append):
            with rl.render_lock(self.lock_file, poll_interval=0.02):
                self.assertEqual(len(sleeps), 3)
                self.assertEqual([c[1] for c in calls], [fake.LK_NBLCK] * 4)
                self.assertTrue(all(c[2] == 1 for c in calls))

        self.assertEqual(calls[-1][1], fake.LK_UNLCK)
        self.assertEqual(calls[-1][2], 1)

        # Release still runs if the body raises.
        fake2, calls2 = self._fake_msvcrt([None])
        with mock.patch.object(rl, "_is_windows", return_value=True), mock.patch.dict(
            sys.modules, {"msvcrt": fake2}
        ):
            with self.assertRaises(RuntimeError):
                with rl.render_lock(self.lock_file):
                    raise RuntimeError("boom")
        self.assertEqual([c[1] for c in calls2], [fake2.LK_NBLCK, fake2.LK_UNLCK])

    def test_unexpected_oserror_propagates_without_unlock(self):
        fake, calls = self._fake_msvcrt([OSError(errno.EBADF, "bad fd")])
        with mock.patch.object(rl, "_is_windows", return_value=True), mock.patch.dict(
            sys.modules, {"msvcrt": fake}
        ):
            with self.assertRaises(OSError):
                with rl.render_lock(self.lock_file):
                    pass
        self.assertEqual([c[1] for c in calls], [fake.LK_NBLCK])


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=scratch())
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def launcher_env(self):
        """Pin the interpreter and the runtime home of a spawned launcher.

        The Bash launcher follows the ambient ARTPIPE_PYTHON and ARTPIPE_HOME. The test runner
        exports both, so the full suite passes; a bare module run exports neither, and the
        launcher would then take the first python3 on PATH and the caller's runtime home.
        """
        return dict(os.environ, ARTPIPE_PYTHON=str(sys.executable), ARTPIPE_HOME=str(self.work))

    @unittest.skipUnless(os.name == "posix", "POSIX signals")
    def test_sigterm_during_dispatch_checkpoints_interruption(self):
        import select

        # Block in the step itself so even a fast machine cannot finish first.
        code = """
import execution, main, signal
def step(*args, **kwargs):
    print("ready", flush=True)
    signal.pause()
execution.dispatch = step
main.run({"steps": [{"id": "spark", "kind": "particles", "seed": 17}]})
"""
        env = dict(os.environ, ARTPIPE_HOME=str(self.work))
        with subprocess.Popen([sys.executable, "-B", "-c", code], env=env,
                              cwd=ROOT / "tools/artpipe", stderr=subprocess.PIPE, text=True) as proc:
            try:
                self.assertTrue(select.select([proc.stderr], [], [], 30)[0])
                manifest = self.work / json.loads(proc.stderr.readline())["manifest"]
                self.assertEqual(proc.stderr.readline().strip(), "ready")
                proc.terminate()
                self.assertEqual(proc.wait(timeout=30), 143)
            finally:
                if proc.poll() is None:
                    proc.kill()
        state = json.loads(manifest.read_text())
        self.assertEqual(state["owner"]["pid"], proc.pid)
        self.assertEqual(state["state"], "interrupted")
        self.assertEqual(state["steps"][0]["state"], "interrupted")
        detail = state["interruption"]
        self.assertEqual((detail["signal"], detail["step"]), ("SIGTERM", "spark"))
        self.assertGreaterEqual(detail["time"], state["owner"]["started"])
        self.assertRegex(manifest.with_name("error.log").read_text(), "SIGTERM.*spark")

    def test_runner_clock_starts_before_child_imports(self):
        before = time.monotonic()
        with (mock.patch.object(art_dev_launcher, "ensure_dirs"),
              mock.patch.object(art_dev_launcher, "staged_test_python", return_value=None),
              mock.patch.object(art_dev_launcher, "prepare_test_bytecode") as compile_all,
              mock.patch.object(art_dev_launcher, "test_prefix", return_value=[]),
              mock.patch.object(art_dev_launcher, "find_python", return_value=Path(sys.executable)),
              mock.patch.object(subprocess, "Popen") as launch):
            launch.return_value.__enter__.return_value.wait.return_value = 1
            self.assertEqual(art_dev_launcher.main(["test", "--changed"]), 1)
            compile_all.assert_not_called()
        env = launch.call_args.kwargs["env"]
        start = float(env["ARTPIPE_TEST_STARTED"])
        for name in ("XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME"):
            cache = Path(env[name])
            self.assertTrue(cache.is_relative_to(Path(env["TMPDIR"])))
            self.assertFalse(cache.exists())
        self.assertLessEqual(before, start)
        self.assertLessEqual(start, time.monotonic())
        self.assertEqual(launch.call_args.args[0][-2:], ["test", "--changed"])

    def test_project_bytecode_is_reused_and_refreshed(self):
        from importlib.util import cache_from_source
        import py_compile

        project = self.work / "project"
        sources = [project / p for p in ("art.py", "tools/artpipe/core.py", "eval/future/test_core.py",
                                        "comfyui/.venv/lib/untouched.py", "packages/devtools/untouched.py",
                                        "tools/artpipe/dirsprite_scene.py")]
        for source in sources:
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text("version = 1")
        with (mock.patch.object(sys, "pycache_prefix", None),
              mock.patch.object(py_compile, "compile", wraps=py_compile.compile) as compile_source):
            art_dev_launcher.prepare_test_bytecode(project)
            self.assertEqual([Path(cache_from_source(str(p))).exists() for p in sources],
                             [True, True, True, False, False, False])
            compile_source.reset_mock()
            art_dev_launcher.prepare_test_bytecode(project)
            compile_source.assert_not_called()
            os.utime(sources[1], (time.time() + 5,) * 2)
            art_dev_launcher.prepare_test_bytecode(project)
            compile_source.assert_called_once_with(str(sources[1]), quiet=2)
            compile_source.reset_mock()
            Path(cache_from_source(str(sources[1]))).unlink()
            with mock.patch.object(sys, "pycache_prefix", str(self.work / "outside")):
                art_dev_launcher.prepare_test_bytecode(project)
            compile_source.assert_not_called()
            compile_source.side_effect = PermissionError("read-only")
            art_dev_launcher.prepare_test_bytecode(project)
            compile_source.assert_called_once_with(str(sources[1]), quiet=2)

    def test_private_scratch_and_disk_fallback(self):
        env = {"TMPDIR": "/project/data/artpipe/tmp", "ARTPIPE_HOME": "/shared"}
        with (mock.patch.object(sys, "platform", "linux"),
              mock.patch.object(art_dev_launcher, "ROOT", Path("/project")),
              mock.patch.object(sys, "executable", "/usr/bin/python3"),
              mock.patch.object(art_dev_launcher.shutil, "which", return_value="/bin/bwrap"),
              mock.patch.object(subprocess, "run") as probe):
            probe.return_value.returncode = 0
            prefix = art_dev_launcher.test_prefix(env)
            self.assertEqual(prefix[-3:], ["--chdir", "/tmp/project", "--"])
            self.assertIn("--ro-bind", prefix)
            self.assertEqual(env["TMPDIR"], "/tmp/project/data/artpipe/tmp")
            self.assertEqual(env["ARTPIPE_HOME"], "/shared")
            probe.assert_called_once_with([*prefix, "/bin/true"], capture_output=True)
            probe.return_value.returncode = 1
            self.assertEqual(art_dev_launcher.test_prefix(env), [])
            probe.side_effect = OSError
            self.assertEqual(art_dev_launcher.test_prefix(env), [])
            probe.reset_mock()
            self.assertEqual(art_dev_launcher.test_prefix({"ARTPIPE_HOME": "/tmp/other"}), [])
            probe.assert_not_called()

    def test_read_only_home_gives_a_machine_readable_error_before_launch(self):
        import contextlib

        for code in (errno.EACCES, errno.EROFS):
            output = io.StringIO()
            error = OSError(code, os.strerror(code), str(self.work / "Müller's copy"))
            with mock.patch.object(art_launcher, "ensure_dirs", side_effect=error), \
                    mock.patch.object(art_launcher, "enter_runtime_view"), contextlib.redirect_stdout(output):
                self.assertEqual(art_launcher.main(["route"]), 1)
            result = json.loads(output.getvalue())
            self.assertFalse(result["ok"])
            self.assertIn("Müller's copy", result["error"])
            self.assertIn("writable", result["error"])

    def test_art_py_build_env_contains_project_paths_and_offline_flags(self):
        fake_root = self.work / "proj"
        home = self.work / "runtime"
        with mock.patch.dict(os.environ, ARTPIPE_HOME=str(home)):
            art_launcher.ensure_dirs(fake_root)
        self.assertTrue((fake_root / "data/artpipe/tmp").is_dir())
        for name in ("hf", "torch"):
            self.assertTrue((home / "data/artpipe/cache" / name).is_dir())
        self.assertFalse((fake_root / "data/artpipe/cache").exists())
        env = art_launcher.build_env(fake_root, base_env={"PATH": "/usr/bin"})
        resolved = fake_root.resolve()
        self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(env["PYTHONNOUSERSITE"], "1")
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(env["HF_HUB_DISABLE_TELEMETRY"], "1")
        self.assertEqual(env["TMPDIR"], str(resolved / "data/artpipe/tmp"))
        self.assertEqual(env["TEMP"], str(resolved / "data/artpipe/tmp"))
        self.assertEqual(env["TMP"], str(resolved / "data/artpipe/tmp"))
        self.assertEqual(env["HF_HOME"], str(resolved / "data/artpipe/cache/hf"))
        self.assertEqual(env["TORCH_HOME"], str(resolved / "data/artpipe/cache/torch"))
        self.assertEqual(env["XDG_CACHE_HOME"], str(resolved / "data/artpipe/cache"))
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], str(resolved / "tools/artpipe"))

    def test_art_py_find_python_selection_posix_and_simulated_windows(self):
        proj = self.work / "fakeproj"
        posix_py = proj / "comfyui/.venv/bin/python"
        win_py = proj / "comfyui/.venv/Scripts/python.exe"
        posix_py.parent.mkdir(parents=True)
        win_py.parent.mkdir(parents=True)
        posix_py.write_text("")
        win_py.write_text("")

        # Override wins.
        self.assertEqual(
            art_launcher.find_python(proj, env={"ARTPIPE_PYTHON": str(posix_py)}),
            posix_py,
        )
        # Active venv stays on current_executable.
        self.assertEqual(
            art_launcher.find_python(
                proj, env={}, current_executable="/custom/venv/python", in_venv=True
            ),
            Path("/custom/venv/python"),
        )
        # System python auto-selects OS-specific project venv.
        self.assertEqual(
            art_launcher.find_python(
                proj, env={}, current_executable="/usr/bin/python3", in_venv=False, platform_name="posix"
            ),
            posix_py.resolve(),
        )
        self.assertEqual(
            art_launcher.find_python(
                proj, env={}, current_executable="C:/Python/python.exe", in_venv=False, platform_name="nt"
            ),
            win_py.resolve(),
        )

    def test_art_py_cli_offline_plan_from_other_cwd(self):
        # On POSIX the symlink test already runs art.main with --help.
        if os.name == "nt":
            help_res = subprocess.run(
                [sys.executable, "-B", str(ROOT / "art.py"), "--help"],
                cwd=str(self.work),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(help_res.returncode, 0, help_res.stderr + help_res.stdout)
            self.assertIn("usage:", help_res.stdout.lower())

        # The Bash test below exercises a root-relative file. Check stdin here.
        stdin_job = (ROOT / "workflows/artpipe/normalmap.json").read_text()
        pipe_res = subprocess.run(
            [sys.executable, "-B", str(ROOT / "art.py"), "plan", "-"],
            cwd=str(self.work),
            input=stdin_job,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(pipe_res.returncode, 0, pipe_res.stderr + pipe_res.stdout)
        data = json.loads(pipe_res.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual([s["kind"] for s in data["steps"]], ["texture", "tile", "normalmap"])

    @unittest.skipIf(os.name == "nt", "Bash launcher test")
    def test_bash_art_launcher_help_plan_and_symlink(self):
        plan_res = subprocess.run(
            [str(ROOT / "art"), "plan", "workflows/artpipe/normalmap.json"],
            cwd=str(self.work),
            env=self.launcher_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(plan_res.returncode, 0, plan_res.stderr + plan_res.stdout)
        self.assertTrue(json.loads(plan_res.stdout)["ok"])

        link = self.work / "art-symlink"
        link.symlink_to(ROOT / "art")
        sym_res = subprocess.run(
            [str(link), "--help"],
            cwd=str(self.work),
            env=self.launcher_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sym_res.returncode, 0, sym_res.stderr + sym_res.stdout)
        self.assertIn("usage:", sym_res.stdout.lower())


class QvoicePortabilityTests(unittest.TestCase):
    """Offline AST and mocked-runtime checks for tools/artpipe/qvoice.py (no model load)."""

    def test_no_fcntl_import_and_uses_render_lock_and_threads_env(self):
        src = (ROOT / "tools/artpipe/qvoice.py").read_text()
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        self.assertNotIn("fcntl", imported)
        self.assertIn("os", imported)
        self.assertIn("render_lock", imported)
        self.assertIn("ARTPIPE_QWEN_THREADS", src)

    def _run_mocked_qvoice(self, job, *, cuda_available, free_bytes, threads_env=None):
        events = []

        class FakeLock:
            def __enter__(self):
                events.append("lock_enter")
                return Path("mock.lock")

            def __exit__(self, *_exc):
                events.append("lock_exit")

        fake_torch = types.ModuleType("torch")
        fake_torch.bfloat16 = "bf16"
        fake_torch.float32 = "f32"
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: cuda_available,
            mem_get_info=lambda: (events.append("mem_info") or free_bytes, 16 * 2**30),
        )
        fake_torch.set_num_threads = lambda n: events.append(("threads", n))
        fake_torch.manual_seed = lambda s: events.append(("seed", s))
        fake_torch.inference_mode = lambda: contextlib.nullcontext()

        import contextlib

        class FakeModel:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                events.append(("load", kwargs["device_map"]))
                return cls()

            def generate_custom_voice(self, **_kwargs):
                events.append("generate")
                return ([[0.0, 0.0, 0.0, 0.0]], 4)

        fake_qwen = types.ModuleType("qwen_tts")
        fake_qwen.Qwen3TTSModel = FakeModel

        fake_sf = types.ModuleType("soundfile")
        fake_sf.write = lambda path, data, rate, subtype=None: events.append(("write", Path(path).name))

        fake_rl = types.ModuleType("render_lock")
        fake_rl.render_lock = lambda *_a, **_kw: FakeLock()
        fake_rl.holder = fake_rl.idle_render_lock = lambda *_a, **_kw: None  # comfy_server imports them too

        with tempfile.TemporaryDirectory(dir=scratch()) as td:
            dest = Path(td)
            env_patch = {} if threads_env is None else {"ARTPIPE_QWEN_THREADS": str(threads_env)}
            with mock.patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "qwen_tts": fake_qwen,
                    "soundfile": fake_sf,
                    "render_lock": fake_rl,
                },
            ), mock.patch.dict(os.environ, env_patch, clear=False):
                if threads_env is None:
                    os.environ.pop("ARTPIPE_QWEN_THREADS", None)
                qvoice = _load_module("qvoice_under_test", ROOT / "tools/artpipe/qvoice.py")
                with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(job))), mock.patch.object(
                    sys, "argv", ["qvoice.py", str(dest)]
                ):
                    qvoice.main()
            cues = json.loads((dest / "cues.json").read_text())
        return events, cues

    def test_lock_scope_for_cpu_auto_fallback_and_cuda(self):
        # Explicit CPU: never locks, respects ARTPIPE_QWEN_THREADS.
        events, cues = self._run_mocked_qvoice(
            {"text": "hi", "device": "cpu"},
            cuda_available=True,
            free_bytes=12 * 2**30,
            threads_env=4,
        )
        self.assertNotIn("lock_enter", events)
        self.assertIn(("threads", 4), events)
        self.assertEqual(cues[0]["device"], "cpu")

        # Low VRAM on resolved GPU: locks for mem_get_info, releases lock and raises explicit error with options (never silently drops to CPU).
        with self.assertRaisesRegex(RuntimeError, "requires 6144 MiB free VRAM.*device='cpu'"):
            self._run_mocked_qvoice(
                {"text": "hi", "device": "auto"},
                cuda_available=True,
                free_bytes=2 * 2**30,
            )

        # Auto with >= 6 GiB VRAM: holds lock through load, generate, and write, then exits.
        events, cues = self._run_mocked_qvoice(
            {"text": "hi", "device": "auto"},
            cuda_available=True,
            free_bytes=10 * 2**30,
        )
        self.assertEqual(cues[0]["device"], "cuda")
        self.assertLess(events.index("lock_enter"), events.index(("load", "cuda:0")))
        self.assertLess(events.index(("write", "take.wav")), events.index("lock_exit"))


if __name__ == "__main__":
    unittest.main()

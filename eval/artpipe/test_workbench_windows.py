"""Simulated Windows runner tests and an opt-in native process-tree smoke test."""

from contextlib import contextmanager
import ctypes as c
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from workbench import closed, closed_windows as winjob


class WindowsRunner(unittest.TestCase):
    def test_native_windows_runs_in_the_job_without_bubblewrap(self):
        with tempfile.TemporaryDirectory(prefix="closed test ") as folder:
            root = Path(folder)
            work, inputs, script = root / "job area", root / "input area", root / "make part.py"
            inputs.mkdir()
            script.write_text("print('made')", encoding="utf-8")
            events = []

            @contextmanager
            def process(words, job, env, out, memory):
                self.assertEqual(words, [str(Path(sys.executable)), "-B", "-s", str(work / script.name)])
                self.assertEqual(job, work)
                self.assertEqual(env["ARTPIPE_WORKBENCH_INPUTS"], str(inputs))
                self.assertEqual(env["THREADS"], "1")
                self.assertEqual(memory, 512)
                out.write(b"made\n")
                events.append("launched")
                try:
                    yield type("Child", (), {"poll": lambda self: 0, "peak_mib": lambda self: 3., "returncode": 0})()
                finally:
                    events.append("ended tree")

            with patch.object(closed.sys, "platform", "win32"), patch.object(closed.shutil, "which", return_value=None), \
                    patch.object(closed, "windows_process", process, create=True), patch.object(closed, "cad_python", return_value=Path(sys.executable)):
                report = closed.run("cad", script, work, inputs, threads=1, memory=512)
            self.assertEqual(events, ["launched", "ended tree"])
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["said"], "made")
            self.assertEqual(report["peak_mib"], 3)
            self.assertIn("no filesystem or network isolation", report["protection"].lower())

    def test_windows_job_inherits_only_stdio_handles_and_waits_for_children(self):
        kernel = Mock()
        kernel.CreateJobObjectW.return_value = 31
        duplicated = iter((17, 18))
        events = []

        def set_limits(_job, kind, pointer, _size):
            limits = c.cast(pointer, c.POINTER(winjob.ExtendedLimits)).contents
            self.assertEqual(kind, winjob.JOB_EXTENDED_LIMITS)
            self.assertEqual(limits.basic.flags, winjob.KILL_ON_CLOSE | winjob.JOB_MEMORY)
            self.assertEqual(limits.job_memory, 512 * 2**20)
            return True

        def duplicate(_p, _h, _q, pointer, _rights, inherited, _opts):
            self.assertTrue(inherited)
            c.cast(pointer, c.POINTER(winjob.HANDLE))[0] = next(duplicated)
            return True

        def initialize(_storage, _count, _flags, size):
            c.cast(size, c.POINTER(winjob.SIZE))[0] = 96
            return True

        def attribute(_list, _flags, kind, values, _size, *_):
            events.append((kind, list(values)))
            return True

        def create(executable, command, _a, _b, inherit, flags, _env, cwd, _startup, info):
            self.assertEqual(executable, r"C:\Program Files\python.exe")
            self.assertEqual(command.value, '"C:\\Program Files\\python.exe" "a b.py"')
            self.assertEqual(cwd, r"C:\job folder")
            self.assertTrue(inherit)
            self.assertTrue(flags & winjob.EXTENDED_STARTUPINFO_PRESENT)
            p = c.cast(info, c.POINTER(winjob.ProcessInfo)).contents
            p.process, p.thread = 41, 42
            events.append("created")
            return True

        def query(_job, kind, data, _size, _returned):
            if kind == winjob.JOB_EXTENDED_LIMITS:
                c.cast(data, c.POINTER(winjob.ExtendedLimits)).contents.peak_job_memory = 5 * 2**20
            elif kind == winjob.JOB_ACCOUNTING:
                c.cast(data, c.POINTER(winjob.Accounting)).contents.active = int("terminated" not in events)
            else:
                class Ids(c.Structure):
                    _fields_ = [("assigned", winjob.DWORD), ("count", winjob.DWORD), ("ids", winjob.SIZE * 1)]
                row = c.cast(data, c.POINTER(Ids)).contents
                row.assigned = row.count = 1
                row.ids[0] = 51
            return True

        def is_member(_child, _job, result):
            c.cast(result, c.POINTER(winjob.BOOL))[0] = 1
            return True

        kernel.SetInformationJobObject.side_effect = set_limits
        kernel.DuplicateHandle.side_effect = duplicate
        kernel.InitializeProcThreadAttributeList.side_effect = initialize
        kernel.UpdateProcThreadAttribute.side_effect = attribute
        kernel.CreateProcessW.side_effect = create
        kernel.QueryInformationJobObject.side_effect = query
        kernel.OpenProcess.return_value = 52
        kernel.IsProcessInJob.side_effect = is_member
        kernel.TerminateJobObject.side_effect = lambda *_: events.append("terminated") or True
        kernel.WaitForSingleObject.side_effect = lambda handle, _ms: events.append(("waited", handle)) or 0
        with tempfile.TemporaryFile() as output:
            with winjob.process([r"C:\Program Files\python.exe", "a b.py"], r"C:\job folder", {}, output, 512,
                                kernel=kernel, fd_handle=lambda descriptor: descriptor) as process:
                self.assertEqual(process.peak_mib(), 5)
        self.assertEqual(events, [(winjob.HANDLE_LIST, [17, 18]), (winjob.JOB_LIST, [31]), "created",
                                  "terminated", ("waited", 41), ("waited", 52)])
        self.assertEqual({call.args[0] for call in kernel.CloseHandle.call_args_list}, {17, 18, 31, 41, 42, 52})

    def test_windows_wall_clock_expiry_closes_the_job(self):
        events = []

        @contextmanager
        def process(*_args):
            child = Mock(returncode=1)
            child.poll.return_value = None
            child.peak_mib.return_value = 2.
            try:
                yield child
            finally:
                events.append("ended tree")

        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            script = job / "entry.py"
            script.touch()
            with patch.object(closed.sys, "platform", "win32"), patch.object(closed, "windows_process", process), \
                    patch.object(closed, "cad_python", return_value=Path(sys.executable)), \
                    patch.object(closed.time, "monotonic", side_effect=[0., 2., 2.]):
                result = closed.run("cad", script, job, seconds=1, memory=32, threads=1)
        self.assertEqual(events, ["ended tree"])
        self.assertEqual(result["stopped"], "time: over 1 s")

    def test_missing_linux_sandbox_gives_the_install_command(self):
        with patch.object(closed.sys, "platform", "linux"), patch.object(closed.shutil, "which", return_value=None):
            with self.assertRaisesRegex(ValueError, "sudo apt install bubblewrap"):
                closed.run("cad", "unused.py", ".")


@unittest.skipUnless(sys.platform == "win32" and os.getenv("ARTPIPE_WINDOWS_WORKBENCH_SMOKE") == "1",
                     "requires native Windows and ARTPIPE_WINDOWS_WORKBENCH_SMOKE=1")
class NativeWindowsSmoke(unittest.TestCase):
    def test_job_runs_a_script_and_ends_its_descendant(self):
        import _winapi

        with tempfile.TemporaryDirectory(prefix="Workbench smoke ") as folder:
            work = Path(folder) / "job with spaces"
            work.mkdir()
            script = work / "launch child.py"
            script.write_text(
                "from pathlib import Path\n"
                "import subprocess, sys\n"
                "child = subprocess.Popen([sys.executable, '-c', "
                "'import time; print(123, flush=True); time.sleep(60)'], stdout=subprocess.PIPE)\n"
                "assert child.stdout.readline().strip() == b'123'\n"
                "Path('child.txt').write_text(str(child.pid))\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"ARTPIPE_CAD_PYTHON": sys.executable}):
                report = closed.run("cad", script, work, seconds=10, memory=256, threads=1)
            self.assertTrue(report["ok"], report)
            pid = int((work / "child.txt").read_text())
            try:
                handle = _winapi.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
            except OSError as error:
                self.assertEqual(error.winerror, 87)  # PID already gone
            else:
                try:
                    self.assertEqual(_winapi.WaitForSingleObject(handle, 0), 0)
                finally:
                    _winapi.CloseHandle(handle)

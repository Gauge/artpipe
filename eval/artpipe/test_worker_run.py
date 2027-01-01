import os
import subprocess
import sys, unittest
import tempfile
from pathlib import Path
from unittest import mock

TOOLS = str(Path(__file__).resolve().parents[2] / "tools/artpipe")
sys.path.insert(0, TOOLS)
import leased_run  # noqa: E402
import worker_run  # noqa: E402


class WorkerRun(unittest.TestCase):
    def test_search_deadline_exits_the_worker_and_names_the_limit(self):
        from render_lock import file_lock

        code = """
import sys, time
sys.path.insert(0, sys.argv[1])
from render_lock import file_lock
from worker_run import deadline
with file_lock(sys.argv[2]), deadline(.05, 'segment sam3'):
    time.sleep(10)
"""
        with tempfile.TemporaryDirectory() as folder:
            lock = Path(folder) / "card.lock"
            with self.assertRaisesRegex(TimeoutError, r"segment sam3 worker exceeded its 0.05 s time limit"):
                worker_run.run([sys.executable, "-c", code, TOOLS, str(lock)], {}, "segment sam3")
            with file_lock(lock, blocking=False, track=False):
                self.assertTrue(lock.exists())

    def test_a_long_batch_outlives_the_limit_while_it_gets_on(self):
        code = """
import sys, time
sys.path.insert(0, sys.argv[1])
from worker_run import deadline, progress
with deadline(1.5, 'segment sam3'):
    for _ in range(5):
        time.sleep(.5)
        progress.get()()
    if len(sys.argv) > 2:
        time.sleep(20)
progress.get()()
"""
        worker_run.run([sys.executable, "-c", code, TOOLS], {}, "segment sam3")
        with self.assertRaisesRegex(TimeoutError, "without progress"):
            worker_run.run([sys.executable, "-c", code, TOOLS, "stall"], {}, "segment sam3")

    def test_the_limit_of_a_search_follows_its_fullest_picture_not_the_batch(self):
        import segment

        one = {"image": "a.png", "parts": {f"w{n}": {"phrases": ["cup"]} for n in range(8)}}
        self.assertEqual(segment.search_seconds([one], True), segment.search_seconds([one] * 400, True))
        self.assertGreaterEqual(segment.search_seconds([one], True), 150)
        listed = {"image": "a.png", "parts": ["cup", {"phrases": ["hat", "cap"]}], "vocabulary": ["tree"] * 90}
        self.assertGreater(segment.search_seconds([one, listed], True), segment.search_seconds([one], True) + 80)
        self.assertGreater(segment.search_seconds([one], False), 1700)

    def test_a_failed_worker_names_its_own_last_message(self):
        code = "import sys; print('loading', file=sys.stderr); raise RuntimeError('Missing local model packages/x/nobg.whl')"
        with mock.patch.object(sys, "stderr", mock.MagicMock()) as err:
            with self.assertRaisesRegex(RuntimeError, r"cutout feynobg worker exited 1: RuntimeError: Missing local model packages/x/nobg\.whl"):
                worker_run.run([sys.executable, "-c", code], {}, "cutout feynobg")
        self.assertIn("loading", "".join(c.args[0] for c in err.write.call_args_list))   # the worker's stderr stays visible

    def test_a_cancel_in_the_worker_is_a_cancel_here(self):
        from broker_runner import Cancelled

        code = "import sys; sys.path.insert(0, sys.argv[1]); from broker_runner import Cancelled; raise Cancelled('GPU job cancelled')"
        with self.assertRaisesRegex(Cancelled, "^GPU job cancelled$"):
            worker_run.run([sys.executable, "-c", code, TOOLS], {}, "cutout feynobg")

    def test_success_and_silent_failure(self):
        worker_run.run([sys.executable, "-c", "pass"], {}, "x")
        with self.assertRaisesRegex(RuntimeError, "x worker exited 3: no message"):
            worker_run.run([sys.executable, "-c", "raise SystemExit(3)"], {}, "x")

    @unittest.skipIf(sys.platform == "win32", "signals")
    def test_a_worker_ended_for_memory_says_what_to_do(self):
        with self.assertRaisesRegex(RuntimeError, "main memory was full.*start the same command again"):
            worker_run.run([sys.executable, "-c", "import os, signal, sys; print('loading', file=sys.stderr); os.kill(os.getpid(), signal.SIGKILL)"], {}, "x")

    def test_the_service_of_a_low_priority_caller_keeps_words_and_the_reason_of_the_end(self):
        said = []

        def start(cmd, **options):
            said.append((cmd, options["env"]))
            return subprocess.CompletedProcess(cmd, 137, "", "loading")

        with (mock.patch.object(worker_run, "_nice_zero_prefix", return_value=["systemd-run", "--"]),
              mock.patch.object(worker_run.subprocess, "run", side_effect=start),
              mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": "/run/user/1"}),
              self.assertRaisesRegex(RuntimeError, "main memory was full")):
            worker_run.run(["python", "a$HOME"], {}, "x")
        self.assertEqual(said[0][0][-2:], ["python", "a$$HOME"])         # the service manager fills in names after one `$`
        self.assertEqual(said[0][1]["XDG_RUNTIME_DIR"], "/run/user/1")

    def test_worker_stdout_does_not_mix_with_cli_json(self):
        code = """
import json, sys
sys.path.insert(0, sys.argv[1])
import worker_run
worker_run.run([sys.executable, '-c', 'print("Loading weights from local directory")'], {}, 'matte')
print(json.dumps({'ok': True}))
"""
        result = subprocess.run([sys.executable, "-c", code, TOOLS], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout, '{"ok": true}\n')
        self.assertIn("Loading weights from local directory", result.stderr)

    @unittest.skipUnless(sys.platform.startswith("linux"), "systemd-run is Linux-only")
    def test_low_priority_caller_gets_nice_zero_prefix(self):
        import os
        user = f"0::/user.slice/user-1.slice/user@{os.getuid()}.service/work.slice/run-1.scope\n"
        with mock.patch("os.nice", return_value=0):
            self.assertIsNone(worker_run._nice_zero_prefix(["python"], {"A": "1"}))
        with (mock.patch("os.nice", return_value=15),
              mock.patch("shutil.which", return_value="/bin/systemd-run"),
              mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": "/run/user/1"}, clear=True),
              mock.patch.object(Path, "read_text", return_value=user)):
            prefix = worker_run._nice_zero_prefix(["python"], {"ARTPIPE_HOME": "/h"})
        self.assertIsNotNone(prefix)
        self.assertIn("Nice=0", prefix)
        self.assertIn("--slice=work.slice", prefix)
        self.assertIn("--setenv=ARTPIPE_HOME", prefix)
        self.assertFalse(any(arg == "--setenv=ARTPIPE_HOME=/h" for arg in prefix))
        self.assertEqual(prefix[-1], "--")


class LeasedRun(unittest.TestCase):
    def test_group_context_uses_background_priority(self):
        from contextlib import nullcontext

        art = mock.Mock()
        doc = {"steps": []}
        with mock.patch("broker_runner.group", return_value=nullcontext()) as group:
            self.assertIs(leased_run.run(art, doc), art.run.return_value)
        group.assert_called_once_with()
        art.run.assert_called_once_with(doc, priority=1)

    def test_a_server_that_is_down_says_how_to_start_it(self):
        from contextlib import nullcontext

        art = mock.Mock()
        art.run.side_effect = ConnectionRefusedError(111, "Connection refused")
        with (mock.patch("broker_runner.group", return_value=nullcontext()),
              self.assertRaisesRegex(RuntimeError, r"ComfyUI is not running.*\./art comfy start")):
            leased_run.run(art, {"steps": []})


if __name__ == "__main__":
    unittest.main()

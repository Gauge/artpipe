"""A detached run answers with its manifest and outlives the caller's shell."""
import contextlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from argparse import Namespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import detached_run
import image_inspect
import registry

CHILD = """import json, os, pathlib, sys, time
job = sys.stdin.read()
if job == "bad":
    print(json.dumps({"ok": False, "code": "invalid_request", "error": "no such kind"})); sys.exit(1)
if job == "crash":
    sys.exit("boom")
out = pathlib.Path("out/RUN"); out.mkdir()
print(json.dumps({"manifest": "output/artpipe/RUN/manifest.json", "next": "./art status RUN --wait"}), file=sys.stderr, flush=True)
while not (out / "release").exists():
    time.sleep(.02)
(out / "result").write_text(os.environ["ARTPIPE_DETACHED"])
(out / "result").replace(out / "done")
"""


class DetachedRun(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        (self.home / "child.py").write_text(CHILD)
        self.out = self.home / "out"
        self.children = []
        self.popen = subprocess.Popen

    def spawn(self, *args, **kwargs):
        child = self.popen(*args, **kwargs)
        self.children.append(child)

        def finish():
            if child.poll() is None:
                child.kill()
            child.wait()

        self.addCleanup(finish)
        return child

    def start(self, job):
        with patch.object(detached_run.subprocess, "Popen", side_effect=self.spawn):
            return detached_run.start([sys.executable, str(self.home / "child.py")], self.out, cwd=self.home, stdin=job)

    def release(self, run):
        (run / "release").touch()
        if self.children:
            self.assertEqual(self.children[-1].wait(), 0)
        else:
            # The surviving grandchild publishes its result atomically.
            deadline = time.monotonic() + 5
            while not (run / "done").exists() and time.monotonic() < deadline:
                time.sleep(.02)
        self.assertEqual((run / "done").read_text(), "1")

    @unittest.skipUnless(os.name == "posix", "process groups")
    def test_answers_before_the_end_and_survives_the_callers_group(self):
        caller = subprocess.Popen(
            [sys.executable, "-c", "import sys, time; sys.path.insert(0, sys.argv[1]); import detached_run as d; from pathlib import Path\n"
             "print(d.start([sys.executable, 'child.py'], Path('out'), cwd='.', stdin='good')[0]['next'], flush=True); "
             "import threading; threading.Event().wait()",
             str(Path(detached_run.__file__).parent)], cwd=self.home, stdout=subprocess.PIPE, text=True, start_new_session=True)
        run = self.out / "RUN"
        try:
            self.assertEqual(caller.stdout.readline().strip(), "./art status RUN --wait")
            self.assertFalse((run / "done").exists())
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(caller.pid, signal.SIGKILL)
            caller.wait()
            caller.stdout.close()
            if run.is_dir():
                self.release(run)
        self.assertIn('"next"', (run / "runner.log").read_text())
        self.assertFalse(list(self.out.glob(".starting-*")))

    def test_a_refused_job_answers_for_itself(self):
        self.assertEqual(self.start("bad"), (None, {"ok": False, "code": "invalid_request", "error": "no such kind"}, 1))
        begun, last, _ = self.start("crash")
        self.assertIsNone(begun)
        self.assertEqual(last["code"], "runner_failed")
        self.assertIn("boom", last["error"])
        self.assertFalse(list(self.out.iterdir()))

    def test_log_is_published_while_the_child_still_has_it_open(self):
        run = self.out / "RUN"
        begun, _, code = self.start("wait")
        try:
            self.assertIsNone(code)
            self.assertNotIn("log", begun)
            self.assertFalse((run / "done").exists())
            self.assertIn('"next"', (run / "runner.log").read_text(encoding="utf-8"))
            self.assertFalse(list(self.out.glob(".starting-*")))
        finally:
            self.release(run)

    def test_a_slow_start_is_answered_and_goes_on(self):
        child = ("from pathlib import Path; import time; "
                 "exec('while not Path(\"continue\").exists(): time.sleep(.02)'); "
                 "print('{\"ok\": false}')")
        try:
            with patch.object(detached_run.subprocess, "Popen", side_effect=self.spawn):
                begun, last, code = detached_run.start([sys.executable, "-c", child], self.out, cwd=self.home, patience=0)
            self.assertEqual((begun, last["state"], code), (None, "starting", None))
        finally:
            (self.home / "continue").touch()
            for proc in self.children:
                proc.wait()
        self.assertIn("ok", Path(last["log"]).read_text())

    def test_the_child_does_not_detach_again(self):
        with patch.dict(os.environ, {detached_run.MARK: "1"}):
            self.assertFalse(detached_run.requested(Namespace(detach=True)))
            self.assertNotIn(detached_run.MARK, os.environ)
        self.assertTrue(detached_run.requested(Namespace(detach=True)))
        self.assertFalse(detached_run.requested(Namespace(detach=False)))


class CallerAnswers(unittest.TestCase):
    def test_a_missing_look_is_said_and_a_wrong_command_is_not_one(self):
        for error, said in ((RuntimeError("role_unset"), True), (ValueError("bad option"), False)):
            with patch.object(image_inspect, "inspect", side_effect=error), self.assertRaises(type(error)):
                image_inspect.dispatch(Namespace(vision=True))
            self.assertEqual(getattr(error, "unseen", None) == image_inspect.UNSEEN, said)

    def test_a_checker_that_does_not_answer_is_no_look(self):
        down, seen = {"ok": False, "why": "refused"}, {"ok": True, "pass": False}
        rows = [{"checks": {"vision": down}}, {"checks": {"vision": seen}}, {"vision": down}, {"checks": {}}]
        with patch.object(image_inspect, "inspect", return_value={"ok": False, "results": rows}):
            image_inspect.dispatch(Namespace(vision=True))
        self.assertEqual(["unseen" in row for row in rows], [True, False, True, False])

    def test_missing_developer_tests_count_only_in_a_checkout(self):
        spec = next(iter(registry.PLUGINS.values()))
        lost = {**spec, "tests": ["eval/artpipe/test_lost.py"]}
        with self.assertRaisesRegex(ValueError, "Missing test"):
            registry.audit(lost, set(spec["models"]))
        with patch.object(registry, "has_tests", return_value=False):
            registry.audit(lost, set(spec["models"]))


if __name__ == "__main__":
    unittest.main()

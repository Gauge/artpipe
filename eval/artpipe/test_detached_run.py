"""A detached run answers with its manifest and outlives the caller's shell."""
import json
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
if job == "wait":
    for _ in range(100):
        if (out / "release").exists():
            break
        time.sleep(.05)
else:
    time.sleep(.6)
(out / "done").write_text(os.environ["ARTPIPE_DETACHED"])
"""


class DetachedRun(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        (self.home / "child.py").write_text(CHILD)
        self.out = self.home / "out"

    def start(self, job):
        return detached_run.start([sys.executable, str(self.home / "child.py")], self.out, cwd=self.home, stdin=job)

    @unittest.skipUnless(os.name == "posix", "process groups")
    def test_answers_before_the_end_and_survives_the_callers_group(self):
        caller = subprocess.Popen(
            [sys.executable, "-c", "import sys, time; sys.path.insert(0, sys.argv[1]); import detached_run as d; from pathlib import Path\n"
             "print(d.start([sys.executable, 'child.py'], Path('out'), cwd='.', stdin='good')[0]['next'], flush=True); time.sleep(30)",
             str(Path(detached_run.__file__).parent)], cwd=self.home, stdout=subprocess.PIPE, text=True, start_new_session=True)
        self.assertEqual(caller.stdout.readline().strip(), "./art status RUN --wait")
        self.assertFalse((self.out / "RUN/done").exists())
        os.killpg(caller.pid, signal.SIGKILL)
        caller.wait(); caller.stdout.close()
        for _ in range(100):
            if (self.out / "RUN/done").exists():
                break
            time.sleep(.05)
        self.assertEqual((self.out / "RUN/done").read_text(), "1")
        self.assertIn('"next"', (self.out / "RUN/runner.log").read_text())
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
            (run / "release").touch()
            for _ in range(100):
                if (run / "done").exists():
                    break
                time.sleep(.05)

    def test_a_slow_start_is_answered_and_goes_on(self):
        begun, last, code = detached_run.start([sys.executable, "-c", "import time; time.sleep(.4); print('{\"ok\": false}')"],
                                               self.out, cwd=self.home, patience=0)
        self.assertEqual((begun, last["state"], code), (None, "starting", None))
        os.waitpid(last["pid"], 0) if os.name == "posix" else time.sleep(1)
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

"""The gate of the long check: the changed files decide, and only a green result for exactly this commit opens it."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/dev"), str(ROOT / "tools/artpipe")]
import steps_run  # noqa: E402

HEAD = "a" * 40


class Gate(unittest.TestCase):
    def ask(self, changed, result=None, commit=HEAD):
        with TemporaryDirectory() as folder, mock.patch.object(steps_run, "git", lambda *w: HEAD if w[0] == "rev-parse" else "\n".join(changed)):
            if result is not None:
                (Path(folder) / f"steps-{commit}.json").write_text(json.dumps({"commit": commit, "tests": 33, "seconds": 9, "failures": [], **result}))
            return steps_run.gate("base", Path(folder))

    def test_each_step_asks_for_the_check_and_other_files_do_not(self):
        for name in ("capabilities/greybody/shape.py", "capabilities/undress/run.py", "capabilities/basemesh/manifest.json", "capabilities/charbase/outline.py", "six_steps.py"):
            got = self.ask(["README.md", "tools/artpipe/" + name])
            self.assertFalse(got["ok"], name)
            self.assertIn("steps_run.py", got["next"])
        self.assertTrue(self.ask(["tools/artpipe/peel.py", "tools/artpipe/six_steps_note.md", "docs/greybody.md"])["ok"])

    def test_only_a_green_result_of_this_commit_counts(self):
        changed = ["tools/artpipe/six_steps.py"]
        got = self.ask(changed, {"ok": True})
        self.assertTrue(got["ok"])
        self.assertIn(HEAD, got["line"])
        self.assertFalse(self.ask(changed, {"ok": True}, "b" * 40)["ok"])
        self.assertIn("1 tests failed", self.ask(changed, {"ok": False, "failures": [["x", "y"]]})["error"])

    def test_every_test_of_the_body_is_in_one_share(self):
        groups, count = steps_run.parts()
        names = [n for g in groups for n in g]
        self.assertEqual((len(names), len(set(names)), names[0]), (count, count, "test_steps_joined"))
        self.assertGreater(count, 30)


class Skipped(unittest.TestCase):
    def test_the_last_line_counts_what_did_not_run_by_reason(self):
        import testrun
        said = testrun.skipped_line({"tests": 50, "skipped": 30, "skip_reasons": {"no torch": 3, "the body archive is not installed": 27}})
        self.assertEqual(said, "NOT RUN: 30 of 50 tests were skipped. 27 x the body archive is not installed; 3 x no torch")
        self.assertIn("none was skipped", testrun.skipped_line({"tests": 5, "skipped": 0, "skip_reasons": {}}))

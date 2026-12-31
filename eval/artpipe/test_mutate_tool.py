"""The mutation tool: what it mutates, what a weak test leaves, and that the checkout survives a run."""

from contextlib import redirect_stdout
from datetime import datetime
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
import mutate
import mutate_campaign

MODULE = "tools/artpipe/sample.py"
TEST = "eval/artpipe/test_sample.py"
SOURCE = '''"""A sample module the mutation tests measure."""

STEP = 2


def scale(value):
    """Multiply a value by the step."""
    return value * STEP


def describe(value):
    """Name a value as small or large."""
    if value < STEP:
        return "small"
    return "large"


def join_words(words):
    """Join words with a comma."""
    return ", ".join(words)


def head(words):
    """Every word but the last."""
    return words[:-1]


def first_word(words):
    """The first word, or a dash when there are none."""
    if words:
        return words[0]
    return "-"
'''
WEAK = '''import unittest

import sample


class ScaleTests(unittest.TestCase):
    def test_scale(self):
        self.assertEqual(sample.scale(3), 6)
'''
STRONG = '''import unittest

import sample


class SampleTests(unittest.TestCase):
    def test_scale(self):
        self.assertEqual(sample.scale(3), 6)

    def test_describe(self):
        self.assertEqual(sample.describe(1), "small")
        self.assertEqual(sample.describe(2), "large")

    def test_join_words(self):
        self.assertEqual(sample.join_words(["a", "b"]), "a, b")

    def test_head(self):
        self.assertEqual(sample.head(["a", "b", "c"]), ["a", "b"])

    def test_first_word(self):
        self.assertEqual(sample.first_word(["a"]), "a")
        self.assertEqual(sample.first_word([]), "-")
'''
HANGS = '''import unittest

import sample


class ScaleTests(unittest.TestCase):
    def test_scale(self):
        while sample.scale(3) != 6:
            pass
'''
# Reads its own key at import, so a mutant of the key or the table never reaches a test.
IMPORTS = '''KEY = "a"
TABLE = {"a": 1}
VALUE = TABLE[KEY]


def value():
    return VALUE
'''
IMPORTS_TEST = '''import unittest

import sample


class ValueTests(unittest.TestCase):
    def test_value(self):
        self.assertEqual(sample.value(), 1)
'''
# A mutant of scale interrupts the tool the way Ctrl-C would, then waits to be killed.
INTERRUPTS = '''import os
from pathlib import Path
import signal
import time
import unittest

import sample


class ScaleTests(unittest.TestCase):
    def test_scale(self):
        if sample.scale(3) != 6:
            Path(os.environ["MUTATE_PIDS"], str(os.getpid())).touch()
            os.kill(os.getppid(), signal.SIGINT)
            time.sleep(60)
'''
# What a test inside the copy can reach: only the copy.
CONFINED = '''import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class CopyTests(unittest.TestCase):
    def test_the_copy_is_the_whole_project(self):
        self.assertTrue((ROOT / "tools/artpipe/sample.py").is_file())
        self.assertFalse((ROOT / ".private").exists())
        self.assertFalse((ROOT / ".worktrees").exists())
        self.assertFalse((ROOT / "untracked.txt").exists())
        self.assertEqual(Path(os.environ["ARTPIPE_HOME"]).resolve(), ROOT)
        self.assertTrue(Path(tempfile.gettempdir()).resolve().is_relative_to(ROOT))
        self.assertNotEqual(subprocess.run(["git", "rev-parse"], cwd=ROOT, capture_output=True).returncode, 0)
'''
BROKEN = '''import unittest


class BrokenTests(unittest.TestCase):
    def test_it(self):
        self.assertEqual(1, 2)
'''


class MutateToolTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.git("init", "-q")
        self.put(MODULE, SOURCE)

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True)

    def put(self, rel, text, *, track=True):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if track:
            self.git("add", "--", rel)

    def tree(self):
        return sorted(path.relative_to(self.root).as_posix() for path in self.root.rglob("*"))

    def sandboxes(self):
        return sorted(path.name for path in Path(tempfile.gettempdir()).glob("artpipe-mutate-*"))

    def environment(self, **values):
        """Set process environment for the cases that follow and put it back afterwards."""
        saved = {name: os.environ.get(name) for name in values}
        os.environ.update(values)

        def restore():
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

        self.addCleanup(restore)

    def run_tool(self, tests=WEAK, **options):
        self.put(TEST, tests)
        settings = {"module": MODULE, "tests": "test_sample", "jobs": 2, "timeout": None,
                    "max": None, "lines": None, "out": None}
        settings.update(options)
        return mutate.command(SimpleNamespace(**settings), self.root)

    def test_a_weak_test_leaves_the_mutants_it_never_calls(self):
        report = self.run_tool()
        self.assertTrue(report["ok"], report)
        survivors = {(row["line"], row["operator"]) for row in report["survivors"]}
        self.assertEqual(report["counts"], {"total": 19, "killed": 3, "survived": 16, "timeout": 0, "error": 0})
        self.assertLess(report["score"], 1.0)
        self.assertIn((13, "compare"), survivors)  # describe: value < STEP
        self.assertIn((20, "string"), survivors)  # join_words: ", "
        self.assertIn((25, "slice"), survivors)  # head: words[:-1]
        self.assertIn((31, "number"), survivors)  # first_word: words[0]
        self.assertFalse({line for line, _ in survivors} & {3, 8})  # what scale reads is killed

    def test_a_strong_test_kills_every_mutant(self):
        report = self.run_tool(tests=STRONG)
        self.assertEqual(report["counts"], {"total": 19, "killed": 19, "survived": 0, "timeout": 0, "error": 0})
        self.assertEqual(report["score"], 1.0)
        self.assertEqual(report["survivors"], [])
        self.assertTrue(all(row["killed_by"] for row in report["mutants"] if row["status"] == "killed"))

    def test_the_module_and_the_rest_of_the_tree_are_untouched(self):
        self.put(TEST, WEAK)
        before, left = self.tree(), self.sandboxes()
        self.run_tool(max=2)
        self.assertEqual(self.tree(), before)
        self.assertEqual(self.sandboxes(), left)
        self.assertEqual((self.root / MODULE).read_text(encoding="utf-8"), SOURCE)

    def test_a_report_path_under_docs_is_refused(self):
        self.environment(ARTPIPE_CALLER_CWD=str(self.root))
        for name in ("docs/dev/mutation.md", str(self.root / "docs/dev/mutation.md")):
            with self.subTest(name):
                with self.assertRaises(ValueError) as caught:
                    self.run_tool(out=name)
                self.assertIn("refusing to write the mutation report to docs/dev/mutation.md", str(caught.exception))

    def test_a_failing_clean_run_stops_before_any_mutant(self):
        report = self.run_tool(tests=BROKEN)
        self.assertFalse(report["ok"])
        self.assertEqual(report["code"], "clean_run_failed")
        self.assertIn("assertEqual", report["detail"])
        self.assertNotIn("mutants", report)

    def test_a_hanging_mutant_is_a_timeout_and_counts_as_killed(self):
        report = self.run_tool(tests=HANGS, timeout=2, lines="3-8")
        statuses = {(row["line"], row["operator"]): row["status"] for row in report["mutants"]}
        self.assertEqual(statuses, {(3, "number"): "timeout", (8, "arithmetic"): "timeout", (8, "return"): "timeout"})
        self.assertEqual(report["counts"]["timeout"], 3)
        self.assertEqual(report["score"], 1.0)

    def test_a_mutant_that_breaks_the_import_is_an_error_outside_the_score(self):
        self.put(MODULE, IMPORTS)
        report = self.run_tool(tests=IMPORTS_TEST)
        self.assertEqual(report["counts"], {"total": 5, "killed": 2, "survived": 0, "timeout": 0, "error": 3})
        self.assertEqual(report["score"], 1.0)

    def test_an_interrupt_kills_the_tests_and_removes_the_copies(self):
        pids = tempfile.TemporaryDirectory()
        self.addCleanup(pids.cleanup)
        self.environment(MUTATE_PIDS=pids.name)
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        self.put(TEST, INTERRUPTS)
        before, left = self.tree(), self.sandboxes()
        started = time.monotonic()
        report = self.run_tool(tests=INTERRUPTS, jobs=1, lines="8-8")
        self.assertLess(time.monotonic() - started, 30)  # the sleeping test was killed, not waited for
        self.assertEqual(report["code"], "interrupted")
        self.assertEqual((self.tree(), self.sandboxes()), (before, left))
        self.assertEqual((self.root / MODULE).read_text(encoding="utf-8"), SOURCE)
        for pid in os.listdir(pids.name):
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid), 0)

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_a_copy_inside_the_checkout_holds_only_tracked_files_and_reaches_nothing_else(self):
        """The launcher points TMPDIR into the checkout and ARTPIPE_HOME at the real runtime."""
        self.put(".gitignore", ".private/\n.worktrees/\ndata/\n")
        self.put(".private/fixture.txt", "ignored fixture", track=False)
        self.put(".worktrees/other/AGENTS.md", "another checkout", track=False)
        self.put("untracked.txt", "untracked fixture", track=False)
        scratch = self.root / "data/artpipe/tmp"
        scratch.mkdir(parents=True)
        self.environment(ARTPIPE_HOME=str(self.root))
        with mock.patch.object(tempfile, "tempdir", str(scratch)):
            report = self.run_tool(tests=CONFINED, max=1)
        self.assertTrue(report["ok"], report)
        self.assertEqual(list(scratch.iterdir()), [])

    def test_max_and_lines_limit_which_mutants_run(self):
        self.assertEqual([row["id"] for row in self.run_tool(max=3)["mutants"]], ["M1", "M2", "M3"])
        self.assertEqual(self.run_tool(lines="13-13")["counts"]["total"], 2)

    def cli(self, *argv):
        import dev_main

        output = io.StringIO()
        with (mock.patch.object(dev_main, "ROOT", self.root),
              mock.patch.object(sys, "argv", ["art-dev", "mutate", *argv]),
              redirect_stdout(output)):
            code = dev_main.cli()
        result = json.loads(output.getvalue())
        self.assertEqual(code, int(not result["ok"]))
        return result

    def test_ids_filter_and_reject_unknown_ids_from_the_cli(self):
        self.put(TEST, WEAK)
        result = self.cli("--module", str(self.root / MODULE), "--tests", "test_sample", "--ids", "M3,M1")
        self.assertEqual([row["id"] for row in result["mutants"]], ["M1", "M3"])
        unknown = self.cli("--module", str(self.root / MODULE), "--tests", "test_sample", "--ids", "M900")
        self.assertEqual(unknown["code"], "invalid_request")

    def test_plan_maps_direct_and_indirect_imports_and_samples_within_budget(self):
        caller = self.root / "runs"
        caller.mkdir()
        self.environment(ARTPIPE_CALLER_CWD=str(caller))
        self.put("tools/artpipe/main.py", "import sample\n\ndef execute():\n    return sample.scale(3)\n")
        self.put("eval/artpipe/test_main.py", "import main\n")
        self.put(TEST, WEAK)
        args = ("plan", "--seed", "29", "--max", "11", "--budget", "25", "--jobs", "2")
        self.assertTrue(self.cli(*args)["ok"])
        data = json.loads((caller / "plan.json").read_text())
        self.assertEqual([row["module"] for row in data["modules"]], ["tools/artpipe/main.py", MODULE])
        row = data["modules"][1]
        self.assertEqual(row["test_map"]["incidental"], ["eval/artpipe/test_main.py"])
        self.assertEqual(row["tests"], [TEST])
        self.assertLessEqual(row["est_worker_seconds"], 25)
        self.assertEqual(set(row["operators"]), set(row["sampled_operators"]))
        self.cli(*args)
        self.assertEqual(json.loads((caller / "plan.json").read_text()), data)

    def test_batch_pauses_at_a_module_boundary_and_resumes_without_rewriting_results(self):
        self.environment(ARTPIPE_CALLER_CWD=str(self.root))
        self.put(TEST, WEAK)
        self.put("tools/artpipe/other.py", SOURCE)
        self.put("eval/artpipe/test_other.py", WEAK.replace("sample", "other"))
        self.cli("plan", "--max", "1")
        run_module = mutate.run_module

        def pause_after_start(*args, **kwargs):
            os.kill(os.getpid(), signal.SIGTERM)
            return run_module(*args, **kwargs)

        batch = ("batch", "plan.json", "--jobs-schedule", "08:00=2,23:00=1")
        with mock.patch.object(mutate, "run_module", side_effect=pause_after_start):
            partial = self.cli(*batch)
        self.assertEqual((partial["completed"], partial["pending"], partial["paused"]), (1, 1, True))
        result = next(Path(partial["results"]).rglob("*.json"))
        stamp = result.stat().st_mtime_ns
        resumed = self.cli(*batch)
        self.assertEqual((resumed["completed"], resumed["pending"]), (2, 0))
        self.assertEqual(result.stat().st_mtime_ns, stamp)
        self.put(MODULE, SOURCE + "\n# The plan no longer matches.\n")
        self.assertIn("differ from the plan", self.cli(*batch)["error"])

    def test_report_marks_missing_ignored_inputs_unscorable_and_attributes_kills(self):
        self.environment(ARTPIPE_CALLER_CWD=str(self.root))
        self.put(".gitignore", "ignored.txt\n")
        self.put("ignored.txt", "needed by the clean test", track=False)
        self.put("tools/artpipe/other.py", SOURCE)
        self.put("eval/artpipe/test_other.py", WEAK.replace("sample", "other")
                 + "\n    def test_fixture_exists(self):\n"
                   "        from pathlib import Path\n"
                   "        self.assertTrue((Path(__file__).parents[2] / 'ignored.txt').is_file())\n")
        self.put(TEST, WEAK + "\n    def test_scale_again(self):\n"
                              "        self.assertEqual(sample.scale(3), 6)\n"
                              "\n    def test_unchanged(self):\n"
                              "        self.assertTrue(callable(sample.head))\n"
                              "\n    @unittest.skip('needs an optional tool')\n"
                              "    def test_skipped(self):\n"
                              "        pass\n")
        self.cli("plan")
        self.assertEqual(self.cli("batch", "plan.json", "--jobs", "2")["not_scorable"], 1)
        report = self.cli("report")
        self.assertEqual((report["scored"], report["not_scorable"], report["pending"]), (1, 1, 0))
        result = (self.root / "SURVIVORS.md").read_text()
        self.assertIn("Modules without a score", result)
        self.assertIn("test_fixture_exists", result)
        queue = json.loads((self.root / "triage_queue.json").read_text())
        self.assertIn("untested path", {row["static_class"] for task in queue["tasks"] for row in task["survivors"]})
        useful = (self.root / "USEFULNESS.md").read_text()
        self.assertIn("test_sample.ScaleTests.test_unchanged", useful)
        self.assertNotIn("test_sample.ScaleTests.test_skipped", useful)
        self.assertIn("Redundant under the cover (1)\n  - `test_sample.ScaleTests.test_scale_again`", useful)

    def test_schedule_takes_the_quietest_setting_in_the_module_window_and_wraps_at_midnight(self):
        schedule = mutate_campaign.Schedule("08:00=14,18:00=5,23:00=2/19")
        for hour, minute, seconds, expected in ((7, 59, 20, (2, 19)), (8, 0, 20, (14, 0)),
                                                (17, 59, 70, (5, 0)), (22, 59, 20, (5, 0)),
                                                (22, 59, 70, (2, 19)), (23, 59, 70, (2, 19))):
            with self.subTest(hour=hour, minute=minute, seconds=seconds):
                at = datetime(2030, 1, 15, hour, minute).timestamp()
                self.assertEqual(schedule.limits(14, at, seconds), expected)
        noon = datetime(2030, 1, 15, 12, 0).timestamp()
        self.assertEqual(schedule.limits(8, noon, 20), (8, 0))
        self.assertEqual(mutate_campaign.Schedule("").limits(14, datetime(2030, 1, 15, 23, 30).timestamp(), 60),
                         (14, 0))   # no schedule, no built-in quiet hours
        for bad in ("8:00=2", "08:00=0", "08:00=15", "08:00=2/20", "08:00=2,08:00=3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mutate_campaign.Schedule(bad)

    def test_batch_reads_the_schedule_only_between_modules(self):
        self.environment(ARTPIPE_CALLER_CWD=str(self.root))
        self.put(TEST, WEAK)
        self.put("tools/artpipe/other.py", SOURCE)
        self.put("eval/artpipe/test_other.py", WEAK.replace("sample", "other"))
        self.cli("plan", "--max", "2")
        clock = iter([datetime(2030, 1, 15, 21, 0).timestamp(), datetime(2030, 1, 15, 23, 30).timestamp()])
        run_module, slots, seen = mutate.run_module, mutate.TestSlots, []

        def start_module(*args, **kwargs):
            seen.append({"jobs": args[4], "nice": kwargs["nice"], "slots": []})
            return run_module(*args, **kwargs)

        def make_slots(jobs, nice=0):
            seen[-1]["slots"].append((jobs, nice))
            return slots(jobs, nice)

        with (mock.patch.object(mutate_campaign.time, "time", lambda: next(clock)),
              mock.patch.object(mutate, "run_module", side_effect=start_module),
              mock.patch.object(mutate, "TestSlots", side_effect=make_slots)):
            done = self.cli("batch", "plan.json", "--jobs-schedule", "08:00=2,23:00=1/19")
        self.assertEqual((done["completed"], done["pending"]), (2, 0))
        self.assertEqual(seen, [{"jobs": 2, "nice": 0, "slots": [(2, 0)]},
                                {"jobs": 1, "nice": 19, "slots": [(1, 19)]}])
        results = sorted(Path(done["results"]).rglob("*.json"))
        self.assertEqual(sorted((json.loads(path.read_text())["jobs"], json.loads(path.read_text())["nice"])
                                for path in results), [(1, 19), (2, 0)])

    def test_a_failing_class_fixture_kills_the_mutant(self):
        fixture = ('import unittest\n\nimport sample\n\n\nclass FixtureTests(unittest.TestCase):\n'
                   '    @classmethod\n    def setUpClass(cls):\n'
                   '        if sample.scale(3) != 6:\n            raise RuntimeError("scale changed")\n\n'
                   '    def test_nothing(self):\n        pass\n')
        report = self.run_tool(tests=fixture, lines="8-8")
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["counts"]["killed"], report["counts"]["total"])
        self.assertTrue(all(row["killed_by"] and row["killed_by"][0].startswith("setUpClass")
                            for row in report["mutants"]))

    def test_the_operators_skip_docstrings_logging_annotations_and_the_main_block(self):
        rows = mutate.mutants('"""Doc."""\n'
                              'import logging\n'
                              '\n'
                              'COUNT: int = 2\n'
                              '\n'
                              '\n'
                              'def total(items: list, factor: int = 1) -> int:\n'
                              '    """Sum the items."""\n'
                              '    logging.info("count %s", len(items))\n'
                              '    return sum(items) * factor\n'
                              '\n'
                              '\n'
                              'if __name__ == "__main__":\n'
                              '    print(total([1, 2], 2))\n')
        self.assertEqual(sorted((row.line, row.operator) for row in rows),
                         [(4, "number"), (7, "number"), (10, "arithmetic"), (10, "return")])


if __name__ == "__main__":
    unittest.main()

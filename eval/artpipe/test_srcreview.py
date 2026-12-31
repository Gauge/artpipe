"""Review status of chained sources: facts in plan and status, nothing blocked."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import execution
import main
import reviewlog
import runs


def particles(name="source"):
    return dict(id=name, kind="particles", size=[16, 16], count=3, seed=17, preview=False)


class SourceReview(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        self.home = self.root / "runtime"
        self.enterContext(mock.patch.object(main, "ROOT", self.root))
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(execution, "fingerprint", return_value={"test": "1"}))
        self.enterContext(mock.patch.dict(os.environ, {"ARTPIPE_REVIEW_LOG": str(self.root / "reviews.jsonl")}))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.run_ = runs.Run(self.root, main.run({"steps": [particles()]})["manifest"], self.home)
        self.ref = f"@{self.run_.folder.name}:source"

    def cli(self, *args):
        with mock.patch.object(sys, "argv", ["art", *args]):
            return main.main()

    def fact(self, suffix="/atlas"):
        plan = main.plan({"goal": "flipbook", "input": self.ref + suffix})
        return plan["source_review"][self.ref + suffix]

    def bundle(self, **fields):
        path = self.home / self.run_.bundle(["source"])["review"]
        doc = json.loads(path.read_text())
        doc["assets"][0].update(fields)
        path.write_text(json.dumps(doc))

    def test_measured_only_then_review_pass_and_fail(self):
        first = self.fact()
        self.assertIn(first["review"], ("measured only", "no record"))
        if first["review"] == "measured only":
            self.assertEqual(set(first["checks"]), {"passed", "failed", "skipped"})
        self.bundle(reviewed=False)
        self.assertEqual(self.fact()["review"], first["review"])   # a pending bundle is not a review
        self.bundle(reviewed=True, reviewer="agent-a")
        self.assertEqual(self.fact(), {"review": "pass", "by": "agent-a", "via": "bundle"})
        self.bundle(reviewed=True, reviewer="agent-b", defects="seam on the left edge")
        self.assertEqual(self.fact(), {"review": "fail", "defects": "seam on the left edge", "by": "agent-b",
                                       "via": "bundle"})

    def test_review_log_matches_image_pixels(self):
        primary = self.run_.root / self.run_.done["source"]["result"]["path"]
        self.assertEqual(primary.suffix, ".png")
        log = reviewlog.ReviewLog()
        image = reviewlog.pixel_hash(primary)
        log.record(image=image, question="q", model="m", verdict="accept", reviewer="r1", answer={"accept": True})
        fact = self.fact()
        self.assertEqual((fact["review"], fact["by"], fact["via"]), ("pass", "r1", "review log"))
        log.record(image=image, question="q2", model="m", verdict="reject", reviewer="r2",
                   answer={"accept": False, "defects": ["extra finger", "cut-off hem"]})
        fact = self.fact()
        self.assertEqual(fact["review"], "fail")
        self.assertEqual(fact["defects"], "extra finger; cut-off hem")
        self.assertEqual(fact["log"], {"accept": 1, "reject": 1})
        log.record(image="0" * 64, question="q", model="m", verdict="reject")   # other pixels: no effect
        self.assertEqual(self.fact()["log"], {"accept": 1, "reject": 1})

    def test_saw_note_is_seen_and_a_later_verdict_takes_precedence(self):
        self.assertTrue(self.cli("saw", f"{self.run_.folder.name}/source", "The left edge is cropped.")["ok"])
        fact = self.fact()
        self.assertEqual(fact["review"], "seen")
        self.assertEqual(fact["saw"], "The left edge is cropped.")
        self.bundle(reviewed=True, defects="left edge cropped")
        self.assertEqual(self.fact()["review"], "fail")

    def test_imported_file_in_job_and_nothing_blocked(self):
        imported = self.root / "imported.png"
        imported.write_bytes((self.run_.root / self.run_.done["source"]["result"]["path"]).read_bytes())
        plan = main.plan({"goal": "normalmap", "input": "imported.png"})
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["source_review"]["imported.png"]["review"], "no record")
        job = {"steps": [particles("a"), dict(id="uv", kind="flipbook", input="@a/atlas")]}
        self.assertNotIn("source_review", main.plan(job))   # produced inside this job: nothing earlier
        self.bundle(reviewed=True, defects="bad", reviewer="x")
        self.assertTrue(main.plan({"goal": "flipbook", "input": self.ref + "/atlas"})["ok"])   # a fail never blocks

    def test_status_reports_consumed_source_review(self):
        follow = runs.Run(self.root, main.run({"goal": "flipbook", "input": self.ref + "/atlas"})["manifest"], self.home)
        info = self.cli("status", follow.manifest)
        step = next(iter(info["source_review"]))
        self.assertEqual(list(info["source_review"][step]), [self.ref + "/atlas"])   # one row per source
        before = info["source_review"][step][self.ref + "/atlas"]["review"]
        self.assertIn(before, ("measured only", "no record"))
        self.bundle(reviewed=True, defects="muddy colours", reviewer="x")   # a later review shows live
        after = self.cli("status", follow.manifest)["source_review"][step][self.ref + "/atlas"]
        self.assertEqual((after["review"], after["defects"]), ("fail", "muddy colours"))
        self.assertNotIn("source_review", self.cli("status", self.run_.manifest))

    def test_saw_note_is_read_instead_of_measured_only(self):
        before = self.fact()
        self.assertIn(before["review"], ("measured only", "no record"))
        said = self.cli("saw", f"{self.run_.folder.name}/source", "hands clean, lighting good")
        self.assertTrue(said["ok"])
        after = self.fact()
        self.assertEqual(after, {"review": "seen", "saw": "hands clean, lighting good", "via": "saw"})


if __name__ == "__main__":
    unittest.main()

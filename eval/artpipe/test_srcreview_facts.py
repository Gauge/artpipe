"""Focused source provenance checks independent of a renderer."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import reviewlog
import srcreview
from step_cache import sha


def value(row):
    return [(row, "input")]


class SourceReviewFacts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "source.json"
        self.manifest.write_text("{}")
        self.run = SimpleNamespace(root=self.root, folder=self.root, manifest=self.manifest.name,
                                   store=SimpleNamespace(root=self.root, home=self.root), carried={}, done={
                                       "reviewed": {"result": {"path": "source.png"}},
                                       "checked": {"checks": [{"ok": True}, {"ok": False}, {"skipped": True}]},
                                       "healthy": {"result": {"health": {"ready": True}}},
                                       "plain": {"result": {}},
                                   })
        self.carrier = SimpleNamespace(carried={"reviewed": "original"}, done={"unfinished": None})
        self.bindings = Mock()
        self.bindings.run.side_effect = {"old": self.run, "resumed": self.carrier}.__getitem__
        self.bindings.origin.return_value = self.run
        self.bindings.home = self.bindings.root = self.root
        self.reader = srcreview.Sources(self.bindings)
        self.reader._log = {}
        self.reader._bundles = {}
        self.imported = {"review": "no record", "why": "not an Artpipe output (imported file)"}
        self.missing = {"review": "no record", "why": "step not completed"}
        self.measured = {"review": "measured only", "checks": {"passed": 1, "failed": 1, "skipped": 1}}
        self.plain = {"review": "no record", "why": "no review and no checks recorded"}

    def test_review_log_excludes_failed_controls_and_resolves_defect_reasons(self):
        (self.root / "source.png").touch()
        self.reader._log = None
        base = {"image": "digest", "verdict": "reject", "reviewer": "agent-a",
                "answer": {"reasons": ["open seam", "incorrect tint"]}}
        ignored = [dict(base, **changes) for changes in (
            {"ok": False}, {"control": "sample"}, {"image": None}, {"verdict": "other"},
        )]
        rows = [base, *ignored]
        self.reader._bundles = {(self.run.manifest, sha(self.manifest), "reviewed"):
                                {"reviewed": True, "reviewer": "agent-b"}}
        with patch.object(reviewlog, "ReviewLog", return_value=Mock(reviews=Mock(return_value=rows))), \
                patch.object(reviewlog, "pixel_hash", return_value="digest"):
            self.assertEqual(self.reader.of(self.run, "reviewed"), {
                "review": "fail", "defects": "open seam; incorrect tint", "mixed": True,
                "by": ["agent-b", "agent-a"], "via": ["bundle", "review log"],
                "log": {"accept": 0, "reject": 1},
            })
        self.assertEqual(self.reader.log(), {"digest": [base]})

    def test_uses_measurements_or_an_exact_missing_review_reason(self):
        self.assertEqual(self.reader.of(self.run, "checked"), self.measured)
        self.assertEqual(self.reader.of(self.run, "healthy"),
                         {"review": "measured only", "checks": {"passed": 0, "failed": 0, "skipped": 0}})
        self.assertEqual(self.reader.of(self.run, "plain"), self.plain)
        self.assertEqual(self.reader.of(self.run, "undefined"), {"review": "unknown", "why": "KeyError: 'undefined'"})

    def test_paths_resolve_carried_and_local_step_sources(self):
        self.assertEqual(self.reader.ref("@old:checked/asset"), self.measured)
        self.assertEqual(self.reader.ref("@old:missing"), self.missing)
        self.assertEqual(self.reader.ref("@checked/atlas", run=self.run), self.measured)
        self.assertEqual(self.reader.ref("@missing", run=self.run),
                         {"review": "no record", "why": "produced earlier in this job"})
        self.assertEqual(self.reader.ref("photo.png", run=self.run), self.imported)
        self.assertEqual(self.reader.ref("@resumed:reviewed/icon"), self.plain)
        self.assertEqual(self.reader.ref("@reviewed/icon", carried={"reviewed": "original"}), self.plain)
        self.assertEqual(self.reader.path("output/artpipe/resumed/reviewed/icon"), self.plain)
        self.bindings.origin.assert_called_with("reviewed", "original")
        self.assertEqual(self.reader.path("output/artpipe/old/checked/icon"), self.measured)
        for path in ("outside/artpipe/old/checked/icon", "output/artpipe/old/checked",
                     "output/artpipe/old/unfinished/icon", "/output/artpipe/old/checked/icon"):
            self.assertEqual(self.reader.path(path), self.imported)
        with patch.object(self.bindings, "run", side_effect=ValueError("x" * 140)):
            self.assertEqual(self.reader.ref("@failure:checked"), {"review": "unknown", "why": "ValueError: " + "x" * 108})

    def test_planned_filters_placeholders_and_same_job_refs_but_keeps_carried_inputs(self):
        planned = {"steps": [{"input": item} for item in (
            "@reviewed/icon", "@new/result", "", 7, "$asset", "import.png", "import.png",
        )], "carried": {"reviewed": "original"}}
        with patch.object(srcreview.Sources, "bundles", return_value={}), \
                patch.object(srcreview.Sources, "log", return_value={}):
            self.assertEqual(srcreview.planned(planned, self.bindings, value),
                             {"@reviewed/icon": self.plain, "import.png": self.imported})
        self.bindings.origin.assert_called_once_with("reviewed", "original")

    def test_consumed_tracks_origins_deduplicates_paths_and_keeps_unresolved_inputs(self):
        self.run.done["consumer"] = {"inputs": {
            "@old:checked/main": {"origin": {"run": "old", "step": "checked"}},
            "selected-origin": {"origin": {"run": "old", "step": "checked"}},
            "@old:missing/main": {"origin": {"run": "old", "step": "missing"}},
            "duplicate-output": {"path": "output/artpipe/old/checked/icon"},
            "@checked": {},
            "output/artpipe/old/checked/alternate": {},
            "alias": {"path": "output/artpipe/resumed/reviewed/icon"},
            "disk.png": {},
        }}
        with patch.object(srcreview.Sources, "bundles", return_value={}), \
                patch.object(srcreview.Sources, "log", return_value={}):
            self.assertEqual(srcreview.consumed(self.run, self.bindings), {"consumer": {
                "@old:checked/main": self.measured, "selected-origin": self.measured,
                "@old:missing/main": self.missing, "@checked": self.measured,
                "output/artpipe/old/checked/alternate": self.measured, "alias": self.plain, "disk.png": self.imported,
            }})

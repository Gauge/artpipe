"""Test showcase updates against an isolated catalogue and review log."""

import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


class ShowcaseApplyTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        review = self.home / "review"
        review.mkdir()
        (review / "donottouch.json").write_text(json.dumps({"pairs": [["lathe", "locked"]], "kinds": ["private"]}))
        self.doc = self.home / "output/showcase/lathe/showcase.json"
        self.doc.parent.mkdir(parents=True)
        self.doc.write_text(json.dumps({"examples": [{"id": "locked"}, {"id": "older"}]}))
        (self.home / "prop.glb").write_bytes(b"example")
        self.entry = {"id": "older", "caption": "Updated vessel", "result": "works",
                      "outputs": [{"path": "prop.glb"}], "discard": "temporary note"}
        spec = importlib.util.spec_from_file_location("showcase_apply", ROOT / "tools/dev/showcase/apply.py")
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, ARTPIPE_HOME=str(self.home), SHOWCASE_REVIEW="review"):
            spec.loader.exec_module(self.module)
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_replace_keeps_order_and_updates_review_log_by_id(self):
        module = self.module
        module.NEW.write_text('{"kind":"other","id":"prior"}\n\n')
        newer = dict(self.entry, id="newer", caption="Second vessel")
        module.apply([dict(kind="lathe", mode="replace", entry=self.entry), dict(kind="lathe", mode="add", entry=newer)])
        examples = json.loads(self.doc.read_text())["examples"]
        self.assertEqual([e["id"] for e in examples], ["locked", "older", "newer"])
        self.assertEqual(examples[1], {k: v for k, v in self.entry.items() if k != "discard"})
        rows = [json.loads(line) for line in module.NEW.read_text().splitlines()]
        self.assertEqual(rows, [
            {"kind": "other", "id": "prior"},
            {"kind": "lathe", "id": "older", "outputs": ["prop.glb"], "inputs": [], "summary": "Updated vessel",
             "mode": "replace"},
            {"kind": "lathe", "id": "newer", "outputs": ["prop.glb"], "inputs": [], "summary": "Second vessel",
             "mode": "add"},
        ])
        self.assertFalse(self.doc.with_suffix(".json.tmp").exists())

    def test_preflight_rejects_a_locked_entry_before_replacing_anything(self):
        before = self.doc.read_bytes()
        with self.assertRaises(AssertionError):
            self.module.apply([
                dict(kind="lathe", mode="replace", entry=self.entry),
                dict(kind="lathe", mode="replace", entry=dict(self.entry, id="locked")),
            ])
        self.assertEqual(self.doc.read_bytes(), before)
        self.assertFalse(self.module.NEW.exists())
        cases = [("private", self.entry), ("lathe", dict(self.entry, outputs=[])),
                 ("lathe", dict(self.entry, result="limitation")), ("lathe", dict(self.entry, run="missing")),
                 ("lathe", dict(self.entry, inputs=[{"path": "missing"}]))]
        for kind, entry in cases:
            with self.subTest(kind=kind, entry=entry), self.assertRaises(AssertionError):
                self.module.check(kind, entry)

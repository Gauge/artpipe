"""Offline catalog tests using real Run manifests and staged review bundles."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import catalog
from art_store import database
from runs import Run, sha


class CatalogTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp"))
        self.root = Path(temp)
        self.db = self.enterContext(database(self.root, catalog.SCHEMA))
        first = self.manifest("20261201T103000Z-a", "prop", 0)
        self.manifest("20261202T110000Z-b", "icon", 7, legacy=True)
        self.key = first.state["id"] + "/sample"
        self.review = self.root / first.bundle(["sample"])["review"]

    def manifest(self, run_id, kind, seed, legacy=False):
        folder = self.root / "output/artpipe" / run_id
        dest = folder / "sample"
        dest.mkdir(parents=True)
        image, companion = dest / "pass-01.png", dest / "pass-01.api.json"
        if kind == "vid2sheet":
            image, companion = dest / "frames.json", dest / "frames/0000.png"
            companion.parent.mkdir()
        image.write_bytes(b"mock")
        companion.write_text("{}")
        path = folder / "manifest.json"
        step = {"id": "sample", "kind": kind, "seed": seed, "prompt": "A pebble"}
        job = {"steps": [step]}
        if not legacy:
            step["model"] = "local"
            job["briefs"] = {"sample": {"goal": "sprite", "prompt": step["prompt"]}}
        result = {"path": image.relative_to(self.root).as_posix(), "sha256": sha(image),
                  "bytes": 4, "size": [64, 64], "warnings": ["near edge"]}
        data = {
            "id": run_id, "state": "ok", "job": job, "manifest": path.relative_to(self.root).as_posix(),
            "models": {"local": {"family": "anime"}},
            "steps": [{"id": "sample", "state": "ok", "result": result,
                       "files": {p.relative_to(dest).as_posix(): sha(p) for p in (image, companion)}}],
        }
        path.write_text(json.dumps(data))
        return Run(self.root, run_id, home=self.root)

    def edit_review(self, **fields):
        data = json.loads(self.review.read_text())
        data["assets"][0].update(fields)
        self.review.write_text(json.dumps(data))

    def test_index_filters_and_idempotence(self):
        self.assertEqual(self.db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
        self.edit_review(tags=["small", "round"], rights="local", defects="one pixel")
        self.assertEqual(catalog.index(self.root, self.db), {"ok": True, "indexed": 2})
        writes = self.db.total_changes
        self.assertEqual(catalog.index(self.root, self.db), {"ok": True, "indexed": 2})
        self.assertEqual(self.db.total_changes, writes)
        self.assertEqual(len(catalog.query(self.db)["assets"]), 2)
        self.assertEqual(len(catalog.query(self.db, limit=1)["assets"]), 1)
        items = catalog.query(self.db, seed=0, kind="prop", model="local", goal="sprite",
                              tag="small", date="2026-12-01", review="pending")["assets"]
        self.assertEqual([item["id"] for item in items], [self.key])
        for key, value in (("kind", "music"), ("goal", "fx"), ("model", "unknown"),
                           ("seed", 1), ("tag", "sm"), ("date", "2026-12-03"), ("review", "accepted")):
            self.assertEqual(catalog.query(self.db, **{key: value})["assets"], [])
        with self.assertRaises(ValueError):
            catalog.query(self.db, limit=-1)
        detail = catalog.show(self.db, self.key)["asset"]
        self.assertEqual(detail["brief"]["prompt"], "A pebble")
        self.assertEqual(detail["profile"], {"family": "anime"})
        self.assertEqual(detail["size"], [64, 64])
        self.assertEqual(detail["bytes"], 4)
        self.assertEqual(detail["rights"], "local")
        self.assertEqual(detail["defects"], "one pixel")
        self.assertEqual(len(detail["files"]), 2)
        for entry in detail["files"]:
            self.assertEqual(entry["sha256"], sha(self.root / entry["path"]))
        self.edit_review(tags=["new"])
        catalog.index(self.root, self.db)
        self.assertFalse(catalog.query(self.db, tag="small")["assets"])
        legacy = catalog.query(self.db, kind="icon")["assets"][0]
        self.assertEqual((legacy["goal"], legacy["model"]), ("icon", "anime"))

    def test_cpu_recolor_is_distinct_from_legacy_implicit_anima(self):
        for kind in ("edit", "img2img"):
            run = self.manifest(f"20261203T110000Z-{kind}", kind, 3, legacy=True)
            path = self.root / run.manifest
            doc = json.loads(path.read_text())
            step, = doc["job"]["steps"]
            step.pop("prompt")
            step.update(input="source.png", recolor=[dict(name="sky", mask="mask.png", color="#336699")])
            path.write_text(json.dumps(doc))
            row, = catalog._records(self.root, path, {})
            self.assertIsNone(row["model"])
            self.assertIsNone(row["profile"])

    def test_malformed_review_does_not_hide_valid_results(self):
        self.review.write_text("{")
        scan = catalog.index(self.root, self.db)
        self.assertFalse(scan["ok"])
        self.assertIn("review.json", scan["errors"][0])
        self.assertEqual(scan["indexed"], 2)
        self.assertEqual(catalog.show(self.db, self.key)["asset"]["review"], "pending")

    def test_approval_requires_actual_review_and_survives_reindex(self):
        for reviewed in (False, "true"):
            self.edit_review(reviewed=reviewed)
            catalog.index(self.root, self.db)
            with self.assertRaisesRegex(ValueError, "reviewed"):
                catalog.promote(self.root, self.db, self.key, "reviewer")
        self.edit_review(reviewed=True)
        catalog.index(self.root, self.db)
        with self.assertRaisesRegex(ValueError, "reviewer"):
            catalog.promote(self.root, self.db, self.key)
        catalog.promote(self.root, self.db, self.key, "reviewer")
        before = catalog.show(self.db, self.key)["asset"]
        self.assertEqual((before["review"], before["reviewer"]), ("accepted", "reviewer"))
        self.assertTrue(before["accepted_at"])
        self.assertTrue(catalog.index(self.root, self.db)["ok"])
        self.assertEqual(catalog.show(self.db, self.key)["asset"], before)
        self.assertEqual(len(catalog.query(self.db, review="accepted")["assets"]), 1)

    def test_promote_nested_frames(self):
        run = self.manifest("20261203T110000Z-c", "vid2sheet", 13, legacy=True)
        self.review = self.root / run.bundle(["sample"])["review"]
        self.edit_review(reviewed=True, reviewer="reviewer")
        self.assertTrue(catalog.index(self.root, self.db)["ok"])
        key = run.state["id"] + "/sample"
        self.assertTrue((self.review.parent / "sample/frames/0000.png").is_file())
        self.assertEqual(catalog.promote(self.root, self.db, key)["review"], "accepted")

    def test_reject_stale_or_mismatched_evidence(self):
        self.edit_review(reviewed=True, reviewer="reviewer")
        catalog.index(self.root, self.db)
        with self.assertRaisesRegex(ValueError, "Reviewer"):
            catalog.promote(self.root, self.db, self.key, "other")
        self.edit_review(reviewed=False)
        with self.assertRaisesRegex(ValueError, "changed"):
            catalog.promote(self.root, self.db, self.key)
        self.edit_review(reviewed=True)
        catalog.index(self.root, self.db)
        copy = self.review.parent / "sample/pass-01.png"
        copy.write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "differ"):
            catalog.promote(self.root, self.db, self.key)
        copy.write_bytes(b"mock")
        original = self.root / catalog.show(self.db, self.key)["asset"]["path"]
        original.write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "changed output"):
            catalog.promote(self.root, self.db, self.key)
        check = catalog.index(self.root, self.db)
        self.assertFalse(check["ok"])
        self.assertEqual(check["indexed"], 1)


if __name__ == "__main__":
    unittest.main()

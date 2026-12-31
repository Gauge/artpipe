"""Unit tests for the `layer_soft` soft-edge answer-key generator, exact recomposition check and planted errors."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools/artpipe", ROOT / "eval/artpipe/blocks", ROOT / "eval/artpipe/blocks/layers"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_soft  # noqa: E402
import harness  # noqa: E402
import layer_scoring  # noqa: E402
import layer_soft  # noqa: E402
import layerset  # noqa: E402


class LayerSoftRosterTests(unittest.TestCase):
    def test_roster_covers_all_categories_styles_sources_and_holdout(self):
        specs = layer_soft.ELEMENT_SPECS
        self.assertGreaterEqual(len(specs), 60)
        ids = [s.id for s in specs]
        self.assertEqual(len(ids), len(set(ids)), "duplicate element IDs")

        by_edge = {e: 0 for e in layer_soft.EDGE_TYPES}
        by_style = {st: 0 for st in layer_soft.STYLES}
        by_source = {"procedural": 0, "render_3d": 0, "licensed_transparent": 0}
        for s in specs:
            self.assertIn(s.edge_type, by_edge)
            self.assertIn(s.style, by_style)
            self.assertIn(s.source_kind, by_source)
            by_edge[s.edge_type] += 1
            by_style[s.style] += 1
            by_source[s.source_kind] += 1

        for edge_t, count in by_edge.items():
            self.assertGreaterEqual(count, 6, f"edge_type {edge_t} under-represented: {count}")
        for style_t, count in by_style.items():
            self.assertGreaterEqual(count, 6, f"style {style_t} under-represented: {count}")

        # Preference order: procedural > render_3d > licensed_transparent
        self.assertGreater(by_source["procedural"], by_source["render_3d"])
        self.assertGreater(by_source["render_3d"], by_source["licensed_transparent"])
        self.assertGreaterEqual(by_source["licensed_transparent"], 4)

        holdout_share = sum(1 for s in specs if s.holdout) / len(specs)
        self.assertGreaterEqual(holdout_share, 0.28)
        self.assertLessEqual(holdout_share, 0.38)

        # First 20 elements already cover every edge type and every style
        first20 = specs[:20]
        self.assertEqual({s.edge_type for s in first20}, set(layer_soft.EDGE_TYPES))
        self.assertEqual({s.style for s in first20}, set(layer_soft.STYLES))


class LayerSoftBuildAndVerifyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="test-layersoft-"))
        # Pick 6 representative procedural elements spanning soft, motion blur, glass, smoke, pixel_art and hard_outline
        wanted = {
            "e01_cel_hair_lock",
            "e07_cel_potion_vial",
            "e17_pix_lantern",
            "e20_cel_adult_scholar_hard",
        }
        orig = layer_soft.ELEMENT_SPECS
        try:
            layer_soft.ELEMENT_SPECS = tuple(s for s in orig if s.id in wanted)
            cls.build_res = build_soft.build(cls.tmp, procedural_only=True, fresh=True, contact_sheet=True)
        finally:
            layer_soft.ELEMENT_SPECS = orig

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_build_and_exact_recomposition_pass(self):
        self.assertTrue(self.build_res["ok"])
        self.assertEqual(self.build_res["elements"], 4)
        self.assertEqual(self.build_res["cases"], 12)
        self.assertTrue((self.tmp / "contact_sheet.png").is_file())
        self.assertTrue((self.tmp / "edge_crops_1to1.png").is_file())

        ver = layer_soft.verify_manifest(self.tmp / "layer_soft/manifest.json")
        self.assertTrue(ver["ok"], ver)
        self.assertEqual(ver["passed"], 12)
        self.assertEqual(ver["failed"], [])

    def test_harness_and_layer_scoring_accept_cases(self):
        cases = harness.load_cases(self.tmp, sets={"layer_soft"})
        self.assertEqual(len(cases), 12)
        # Check first soft case and first binary case against layer_scoring oracle checks
        for cid in ("layer_soft/e01_cel_hair_lock_busy", "layer_soft/e17_pix_lantern_close"):
            case = next(c for c in cases if c["id"] == cid)
            truth = layerset.load(case["files"]["layerset"])
            self.assertEqual(truth.validate(), [])
            self.assertEqual(truth.lint(), [])
            metrics = layer_scoring.score(truth, truth, seams=False)
            self.assertEqual(metrics["recomposite_max"], 0)
            self.assertEqual(metrics["visible_iou_min"], 1.0)
            self.assertEqual(metrics["halo_de"], 0.0)
            self.assertEqual(metrics["structure"], 0)

    def test_planted_errors_all_fail_recomposition_check(self):
        manifest = json.loads((self.tmp / "layer_soft/manifest.json").read_text(encoding="utf-8"))
        soft_row = next(c for c in manifest["cases"] if c["id"] == "e01_cel_hair_lock_plain")
        proof = layer_soft.prove_planted_errors(soft_row, self.tmp / "layer_soft")
        self.assertTrue(proof["ok"], proof)
        self.assertEqual(proof["caught"], 8)
        for kind, detail in proof["details"].items():
            self.assertTrue(detail["caught"], f"planted defect {kind} was not caught: {detail}")

    def test_binary_category_rejects_fractional_alpha_plant(self):
        manifest = json.loads((self.tmp / "layer_soft/manifest.json").read_text(encoding="utf-8"))
        pix_row = next(c for c in manifest["cases"] if c["id"] == "e17_pix_lantern_plain")
        td = Path(tempfile.mkdtemp(prefix="test-pixplant-"))
        self.addCleanup(shutil.rmtree, td, True)
        eid = pix_row["props"]["element_id"]
        shutil.copytree(self.tmp / "layer_soft/elements" / eid, td / "elements" / eid)
        shutil.copytree(self.tmp / "layer_soft/cases" / pix_row["id"], td / "cases" / pix_row["id"])
        # Corrupt one pixel of pixel_art alpha to fractional 128 and update composite to match
        ap = td / pix_row["files"]["alpha"]
        with Image.open(ap) as im:
            a = np.asarray(im.convert("L"), dtype=np.uint8).copy()
        ys, xs = np.nonzero(a == 255)
        a[ys[0], xs[0]] = 128
        Image.fromarray(a, "L").save(ap)
        res = layer_soft.verify_case(pix_row, td)
        self.assertFalse(res["ok"])
        self.assertTrue(any("fractional" in f or "mismatch" in f for f in res["failures"]))


if __name__ == "__main__":
    unittest.main()

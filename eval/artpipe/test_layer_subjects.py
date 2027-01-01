"""Unit tests for the `layer_subjects` multi-subject layered answer-key generator, verifier, and CPU baselines."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools/artpipe", ROOT / "eval/artpipe/blocks", ROOT / "eval/artpipe/blocks/layers"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_subjects  # noqa: E402
import harness  # noqa: E402
import layer_scoring  # noqa: E402
import layer_subjects  # noqa: E402
import layerset  # noqa: E402
import subject_assets  # noqa: E402
import subject_blender  # noqa: E402


class LayerSubjectsRosterTests(unittest.TestCase):
    def test_batch_respects_the_shared_thread_limit(self):
        class RenderComplete:
            returncode = 0

        def render(command, **_):
            self.assertEqual(command[command.index("-t") + 1], "1")
            self.assertEqual(json.loads(Path(command[-1]).read_text())["threads"], 1)
            return RenderComplete()

        with (tempfile.TemporaryDirectory() as folder,
              patch.dict("os.environ", ARTPIPE_THREADS="1"),
              patch("capacity.blender_command", return_value=["blender"]),
              patch.object(subject_blender.subprocess, "run", side_effect=render) as worker):
            subject_blender.render_scenes_batch(subject_assets.SCENE_SPECS[:1], Path(folder), threads=8)
        worker.assert_called_once()

    def test_roster_covers_groups_categories_styles_and_disjoint_subject_holdout(self):
        summary = subject_assets.validate_roster_invariants()
        self.assertGreaterEqual(summary["total_scenes"], 80)
        self.assertEqual(summary["total_subjects"], 45)
        self.assertEqual(summary["holdout_subjects"], 15)

        for st, cnt in summary["by_style"].items():
            self.assertGreaterEqual(cnt, 12, f"style {st} under-represented: {cnt}")
        for grp, cnt in summary["by_group"].items():
            self.assertGreaterEqual(cnt, 6, f"group {grp} under-represented: {cnt}")

        # Resolutions must all be 768 or 1024 px
        for sc in subject_assets.SCENE_SPECS:
            self.assertTrue(set(sc.size) <= {768, 1024}, f"{sc.id} unexpected size {sc.size}")

        # Subject-level holdout ~1/3 in every category and strictly disjoint across scenes
        for cat in subject_assets.CATEGORIES:
            cat_assets = [a for a in subject_assets.SUBJECT_ASSETS.values() if a.category == cat]
            self.assertGreaterEqual(len(cat_assets), 6)
            hold_ratio = sum(1 for a in cat_assets if a.holdout) / len(cat_assets)
            self.assertAlmostEqual(hold_ratio, 1.0 / 3.0, places=2)
            for a in cat_assets:
                self.assertTrue("CC0" in a.licence or "CC-BY" in a.licence or "CC BY" in a.licence, a.licence)

        # First 15 scenes span all 8 groups and all 6 styles for early peer handoff
        first15 = subject_assets.SCENE_SPECS[:15]
        self.assertEqual({s.group for s in first15}, set(subject_assets.SCENE_GROUPS))
        self.assertEqual({s.style for s in first15}, set(subject_assets.STYLES))

    def test_non_human_part_guard_rejects_human_anatomy_and_rig_schema(self):
        self.assertEqual(subject_assets.check_non_human_parts("person", ["head", "torso", "arm_l"]), [])
        self.assertEqual(subject_assets.check_non_human_parts("animal", ["head", "muzzle", "forelegs", "tail"]), [])
        self.assertEqual(subject_assets.check_non_human_parts("vehicle", ["chassis", "windshield", "wheels"]), [])
        self.assertIn("torso", subject_assets.check_non_human_parts("animal", ["head", "torso", "tail"]))
        self.assertIn("upper_arm_l", subject_assets.check_non_human_parts("vehicle", ["chassis", "upper_arm_l"]))
        self.assertIn("lip_upper", subject_assets.check_non_human_parts("plant", ["pot", "lip_upper"]))


class LayerSubjectsBuildAndVerifyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="test-layersubjects-"))
        wanted = {
            "s01_animals_fox_tree_toon",
            "s04_plants_conservatory_paint",
            "s13_buildings_blacksmith_pixel",
        }
        orig = subject_assets.SCENE_SPECS
        try:
            subject_assets.SCENE_SPECS = tuple(s for s in orig if s.id in wanted)
            cls.build_res = build_subjects.build(
                cls.tmp,
                synthetic_fallback=True,
                fresh=True,
                contact_sheet=True,
                run_baselines=True,
                threads=8,
            )
        finally:
            subject_assets.SCENE_SPECS = orig

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_build_exact_recomposition_and_subject_disjointness(self):
        self.assertTrue(self.build_res["ok"])
        self.assertEqual(self.build_res["cases"], 3)
        self.assertEqual(self.build_res["holdout_cases"], 1)
        self.assertTrue((self.tmp / "subjects_contact_sheet.png").is_file())
        self.assertTrue((self.tmp / "subjects_amodal_1to1.png").is_file())
        self.assertTrue((self.tmp / "subjects_cpu_baselines.json").is_file())

        ver = layer_subjects.verify_manifest(self.tmp / "layer_subjects/manifest.json")
        self.assertTrue(ver["ok"], ver)
        self.assertEqual(ver["max_abs_diff"], 0)
        self.assertEqual(ver["subject_leak"], [])

    def test_planted_errors_all_caught(self):
        manifest = json.loads((self.tmp / "layer_subjects/manifest.json").read_text(encoding="utf-8"))
        proof = layer_subjects.prove_planted_errors(manifest["cases"][0], self.tmp / "layer_subjects")
        self.assertTrue(proof["ok"], proof)
        self.assertEqual(proof["caught"], 10)
        for kind, detail in proof["details"].items():
            self.assertTrue(detail["caught"], f"planted error {kind} was not caught: {detail}")

    def test_harness_layer_scoring_and_cpu_baselines(self):
        cases = harness.load_cases(self.tmp, sets={"layer_subjects"})
        self.assertEqual(len(cases), 3)
        for case in cases:
            truth = layerset.load(case["files"]["layerset"])
            self.assertEqual(truth.validate(), [])
            self.assertEqual(truth.lint(), [])
            self.assertTrue(any(l.blend == "multiply" and l.role == "shadow" for l in truth.layers))
            m = layer_scoring.score(truth, truth, seams=False)
            self.assertEqual(m["recomposite_max"], 0)
            self.assertEqual(m["visible_iou_min"], 1.0)
            self.assertEqual(m["z_order"], 1.0)
            self.assertEqual(m["structure"], 0)

        bench = json.loads((self.tmp / "subjects_cpu_baselines.json").read_text(encoding="utf-8"))
        self.assertIn("by_category", bench["layerfind_cpu_flat_saliency"])
        self.assertIn("by_hidden_size", bench["layerfind_cpu_flat_saliency"])
        self.assertIn("by_category", bench["layerorder_cpu_segment_order"])
        self.assertEqual(set(bench["layerorder_cpu"]), {"segment_order", "colour_order", "both_order"})
        self.assertIn("given_auto", bench["layerfill_cpu"])
        self.assertLessEqual(bench["layerfill_cpu"]["given_auto"]["max_recomposite_max"], 2)

    def test_pixel_art_scene_rejects_fractional_alpha_plant(self):
        manifest = json.loads((self.tmp / "layer_subjects/manifest.json").read_text(encoding="utf-8"))
        pix_row = next(c for c in manifest["cases"] if c["style"] == "pixel_art")
        td = Path(tempfile.mkdtemp(prefix="test-subjpix-"))
        self.addCleanup(shutil.rmtree, td, True)
        shutil.copytree(self.tmp / "layer_subjects/cases" / pix_row["id"], td / "cases" / pix_row["id"])
        ls_p = td / pix_row["files"]["layerset"]
        ls_doc = json.loads(ls_p.read_text(encoding="utf-8"))
        fg_l = [l for l in ls_doc["layers"] if l["blend"] == "normal" and l["role"] != "background"][-1]
        img_p = ls_p.parent / fg_l["image"]
        with Image.open(img_p) as im:
            arr = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
        ys, xs = np.nonzero(arr[..., 3] == 255)
        arr[ys[0], xs[0], 3] = 128
        Image.fromarray(arr, "RGBA").save(img_p)
        fg_l["sha256"] = layerset._digest(arr)
        ls_p.write_text(json.dumps(ls_doc, indent=1) + "\n", encoding="utf-8")
        res = layer_subjects.verify_case(pix_row, td)
        self.assertFalse(res["ok"])


if __name__ == "__main__":
    unittest.main()

"""Layering bench pieces: answer-key scene generator, scoring harness, planted defects and suite items."""

from __future__ import annotations

from pathlib import Path
import json
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))

import layer_scenes  # noqa: E402
import layer_scoring  # noqa: E402
import layerset  # noqa: E402


def _passes(check):
    v, lim = check["value"], check["limit"]
    return v <= lim if check["op"] == "<=" else v >= lim


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = layer_scenes.scene_case(7, size=(128, 80), style="cel", background="stripes", edge="semi")
        cls.char = layer_scenes.character_case(7, size=(112, 128), style="flat", edge="hair")

    def test_cases_are_well_formed_answer_keys(self):
        for case in (self.scene, self.char):
            truth = case.truth
            self.assertEqual(truth.validate(), [], case.id)
            self.assertEqual(truth.lint(), [], case.id)
            np.testing.assert_array_equal(case.source, truth.composite())
            hidden = truth.hidden_masks()
            for layer in truth.layers:
                expect = hidden[layer.name] if layer.blend == "normal" else np.zeros_like(hidden[layer.name])
                np.testing.assert_array_equal(layer.completed, expect, err_msg=layer.name)
            self.assertGreater(sum(int(l.completed.sum()) for l in truth.layers), 500)

    def test_character_follows_the_rig_schema(self):
        truth = self.char.truth
        names = {l.name for l in truth.layers}
        for part in ("hair_back", "face_base", "eye_white_l", "iris_r", "highlight_l", "lid_upper_r", "brow_l",
                     "mouth_inside", "teeth", "lip_upper", "lip_lower", "upper_arm_l", "forearm_l", "hand_r",
                     "hair_front", "hair_side_l", "ear_r", "neck", "shadow_face"):
            self.assertIn(part, names)
        for layer in truth.layers:
            if layer.role == "part":
                self.assertEqual(layer.group, layerset.RIG_INDEX[layerset.schema_part(layer.name)][0])
        ranks = [layerset.RIG_INDEX[layerset.schema_part(l.name)][1] for l in truth.ordered() if layerset.schema_part(l.name)]
        self.assertEqual(ranks, sorted(ranks))
        hid = truth.hidden_masks()
        # Hidden areas a rig needs drawn: iris under the lid, neck under the chin, hair behind the face.
        for part in ("iris_l", "neck", "hair_back", "eye_white_r"):
            self.assertGreater(int(hid[part].sum()), 0, part)
        self.assertEqual(truth.get("shadow_face").blend, "multiply")

    def test_deterministic_and_style_variants(self):
        again = layer_scenes.character_case(7, size=(112, 128), style="flat", edge="hair")
        np.testing.assert_array_equal(again.source, self.char.source)
        pixel = layer_scenes.scene_case(3, size=(96, 64), style="pixel_art")
        alphas = np.unique(np.concatenate([l.alpha.ravel() for l in pixel.truth.layers if l.blend == "normal"]))
        self.assertTrue(set(alphas.tolist()) <= {0, 255})
        self.assertEqual(pixel.truth.validate(), [])

    def test_write_case_row(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        row = layer_scenes.write_case(self.scene, tmp)
        self.assertEqual(row["subject"], "scene")
        self.assertTrue((tmp / row["image"]).is_file())
        back = layerset.load(tmp / row["files"]["layerset"])
        self.assertEqual(len(back.layers), len(self.scene.truth.layers))
        json.dumps(row)


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = layer_scenes.character_case(11, size=(96, 112), style="cel", background="stripes")
        cls.scene = layer_scenes.scene_case(11, size=(128, 80), style="textured", background="noise")

    def test_answer_key_scores_ideal(self):
        for case in (self.case, self.scene):
            m = layer_scoring.score(case.truth, case.truth)
            self.assertTrue(all(_passes(c) for c in layer_scoring.checks(m)), m)
            self.assertEqual((m["recomposite_max"], m["visible_iou_min"], m["z_order"], m["hidden_de"]), (0, 1.0, 1.0, 0.0))

    def test_each_plant_fails_its_target(self):
        for case in (self.case, self.scene):
            for kind, target in layer_scoring.PLANTS.items():
                pred, named = layer_scoring.plant(case.truth, kind)
                self.assertEqual(named, target)
                # Seams and recolour are the slow measures; run them only for the plants they target.
                m = layer_scoring.score(case.truth, pred, seams=target == "seam_de", recolour=target == "recolour_de")
                checks = {c["name"]: c for c in layer_scoring.checks(m)}
                self.assertFalse(_passes(checks[target]), f"{case.id} {kind}: {checks[target]}")
                self.assertEqual(case.truth.validate(), [], "plants must not touch the answer key")

    def test_unnamed_prediction_is_matched_by_overlap(self):
        pred = self.scene.truth.copy()
        for i, layer in enumerate(pred.layers):
            layer.name = f"layer{i}"
        m = layer_scoring.score(self.scene.truth, pred, recolour=False, seams=False)
        self.assertEqual(m["matched"], m["truth_layers"])
        self.assertEqual(m["visible_iou_min"], 1.0)

    def test_fast_composite_matches_compose(self):
        truth = self.case.truth
        rgb, acc = layer_scoring.fast_composite(layer_scoring._stack(truth))
        ref = truth.composite().astype(np.float64)
        on = acc > 0
        self.assertLessEqual(float(np.abs(rgb[on] - ref[on, :3]).max()), 1.0)
        self.assertLessEqual(float(np.abs(acc * 255 - ref[..., 3]).max()), 1.0)


class SuiteTests(unittest.TestCase):
    def test_items_cover_oracle_and_every_plant(self):
        import harness

        suite = harness.load_suite("layers")
        cases = [{"id": "layer_scenes/x", "set": "layer_scenes", "vars": {"style": "flat"}}, {"id": "other/y", "set": "other"}]
        items = list(suite.items(cases, {}))
        clean = [i for i in items if i["expect"] == "pass"]
        self.assertEqual([i["variant"] for i in clean], ["oracle", "cleanup_oracle", "cleanup_naive_cut", "cleanup_island"])
        self.assertEqual({i["targets"] for i in items if i["expect"] == "fail"}, set(layer_scoring.PLANTS.values()))
        harness.check_rule(suite.RULE, "layers")

    def test_fill_suite_items(self):
        import harness

        suite = harness.load_suite("layerfill")
        items = list(suite.items([{"id": "layer_scenes/x", "set": "layer_scenes", "vars": {}}], {}))
        self.assertEqual(sum(i.get("role") == "control" for i in items), 1)
        self.assertEqual(len([i for i in items if i["expect"] == "fail"]), len(suite.PLANTS) + len(suite.fill_checks.PLANTS))
        known = set(suite.CHECKS) | set(suite.fill_checks.LIMITS)
        self.assertTrue(all(i["targets"] in known for i in items if i["expect"] == "fail"))
        harness.check_rule(suite.RULE, "layerfill")


if __name__ == "__main__":
    unittest.main()

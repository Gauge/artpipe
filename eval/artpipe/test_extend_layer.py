"""Alpha and loop extension on `repaint` (extend_layer). No model runs: a stand-in painter fills the opaque
sub-steps, so these tests cover geometry, keying, exact source pixels and the measures."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "tools/artpipe/capabilities/repaint"))

import extend_layer  # noqa: E402
import repaint  # noqa: E402


def hill(w=96, h=64):
    """A layer with a level silhouette that runs off the left, right and bottom; soft top edge, hidden colour."""
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = (70, 120, 60)
    out[: h // 2, :, :3] = (9, 9, 9)            # hidden colour under alpha 0 must survive
    out[h // 2:, :, 3] = 255
    out[h // 2, :, 3] = 128
    out[h // 2, :, :3] = (70, 120, 60)
    return out


def painter(job, dest, resolve, render):
    """Stand-in for run_repaint on an opaque picture: edge rows for pad, a straight blend across a hole."""
    with Image.open(resolve(job["input"])) as im:
        assert im.mode == "RGB"
        rgb = np.asarray(im)
    if job.get("pad"):
        left, top, right, bottom = job["pad"]
        out = np.pad(rgb, ((top, bottom), (left, right), (0, 0)), mode="edge")
    else:
        hole = np.asarray(Image.open(job["mask"])) > 0
        out = rgb.copy()
        axis = 1 if hole.any(0).sum() < hole.shape[1] else 0
        lines = np.nonzero(hole.any(1 - axis))[0]
        a = np.moveaxis(out, axis, 0)
        a[lines[0]:lines[-1] + 1] = a[lines[0] - 1]
    path = Path(dest) / "retouched.png"
    Image.fromarray(out).save(path)
    return path


def extend(source, matte=None, paint=None, **step):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        Image.fromarray(source).save(tmp / "in.png")
        (tmp / "out").mkdir()
        path = extend_layer.run({"input": "in.png", "prompt": "hill", "seed": 1, **step}, tmp / "out",
                                lambda p: tmp / p, None, paint or painter, matte)
        return np.asarray(Image.open(path)), json.loads((tmp / "out/paste.json").read_text())


class Extend(unittest.TestCase):
    def test_alpha_continues_and_source_is_exact(self):
        src = hill()
        out, doc = extend(src, pad=[20, 0, 12, 0], alpha="extend")
        self.assertEqual(out.shape, (64, 128, 4))
        np.testing.assert_array_equal(out[:, 20:116], src)
        self.assertTrue((out[40:, :20, 3] == 255).all())
        self.assertTrue((out[:30, :20, 3] == 0).all())
        self.assertEqual(doc["outside_changed"], 0)
        self.assertEqual(doc["generated_sides"], ["left", "right"])
        self.assertLessEqual(max(doc["joins"].values()), 1.0)

    def test_untouched_sides_are_empty_and_cost_nothing(self):
        src = np.zeros((40, 40, 4), np.uint8)
        src[10:30, 10:30] = (200, 40, 40, 255)
        out, doc = extend(src, pad=[8, 8, 8, 8], alpha="extend")
        self.assertEqual(doc["steps"], [])
        self.assertEqual(int(out[..., 3].astype(bool).sum()), 400)

    def test_matte_removes_a_floor_only_when_it_knows_the_layer(self):
        src = np.zeros((60, 60, 4), np.uint8)
        src[10:, 20:40] = (200, 160, 40, 255)

        def with_floor(job, dest, resolve, render):
            path = painter(job, dest, resolve, render)
            rgb = np.asarray(Image.open(path)).copy()
            rgb[70:, :20] = rgb[70:, 40:] = (120, 100, 120)
            Image.fromarray(rgb).save(path)
            return path

        right = np.zeros((80, 60))
        right[10:, 20:40] = 1
        for matte, floor in ((right, False), (np.ones((80, 60)), True), (None, True)):
            out, doc = extend(src, matte=lambda p, m=matte: m, paint=with_floor, alpha="extend", pad=[0, 0, 0, 20])
            self.assertEqual(bool(out[72:, :18, 3].any()), floor)
            self.assertTrue((out[62:, 24:36, 3] == 255).all())
            self.assertEqual(doc["steps"][0]["matte_used"], not floor)
            np.testing.assert_array_equal(out[:60], src)

    def test_no_feather_over_the_prefill(self):
        for step, want in (({}, 0), ({"overlap": 8}, 8), ({"overlap": 8, "feather": 3}, 3)):
            for grow in ({"pad": [0, 0, 24, 0]}, {"pad": [12, 0, 12, 0], "loop": "x"}):
                _, doc = extend(hill(), alpha="extend", **grow, **step)
                self.assertEqual({s["feather"] for s in doc["steps"]}, {want})

    def test_loop_wraps_without_a_step(self):
        src = hill()
        src[:, :, 0] = np.linspace(40, 90, 96).astype(np.uint8)       # ends differ, so a plain wrap has a step
        out, doc = extend(src, pad=[16, 0, 16, 0], loop="x")
        self.assertEqual(out.shape, (64, 128, 4))
        np.testing.assert_array_equal(out[:, 16:112], src)
        self.assertLessEqual(doc["wrap"]["x"], 1.0)

    def test_loop_both_axes_keeps_source(self):
        src = np.random.default_rng(0).integers(90, 110, (48, 64, 3)).astype(np.uint8)
        out, doc = extend(src, pad=[8, 4, 8, 12], loop="xy")
        self.assertEqual(out.shape, (64, 80, 4))
        np.testing.assert_array_equal(out[4:52, 8:72, :3], src)
        self.assertEqual(len(doc["steps"]), 3)
        self.assertEqual(set(doc["wrap"]), {"x", "y"})

    def test_loop_with_overlap_only(self):
        out, doc = extend(hill(), pad=[0, 0, 0, 0], loop="x", overlap=8)
        self.assertEqual(out.shape, (64, 96, 4))
        np.testing.assert_array_equal(out[:, 8:88], hill()[:, 8:88])

    def test_ring_round_trip(self):
        a = np.arange(7 * 5 * 4).reshape(7, 5, 4).astype(np.uint8)
        for axis in (0, 1):
            canvas, start = extend_layer.ring(a, axis, 6)
            back = extend_layer.unring(canvas, axis, start, 6, 2)
            view = np.moveaxis(back, axis, 0)[2:2 + a.shape[axis]]
            np.testing.assert_array_equal(np.moveaxis(view, 0, axis), a)

    def test_step_ratio_sees_colour_and_alpha_seams(self):
        src = hill(128, 64)
        self.assertLessEqual(extend_layer.step_ratio(src, 1, 0), 1.0)
        cut = src.copy()
        cut[:, 64:, :3] = np.clip(cut[:, 64:, :3].astype(int) + 40, 0, 255)
        self.assertGreater(extend_layer.step_ratio(cut, 1, 64), 1.0)
        gap = src.copy()
        gap[:, 64:, 3] = 0
        self.assertGreater(extend_layer.step_ratio(gap, 1, 64), 1.0)

    def test_backdrop_is_far_from_the_layer(self):
        white = np.full((8, 8, 4), 255, np.uint8)
        self.assertNotEqual(extend_layer.pick_backdrop(white)[0], "light grey")
        greys = np.zeros((60, 60, 4), np.uint8)
        greys[20:, 20:40] = (128, 128, 128, 255)
        greys[20:30, 20:40, :3], greys[30:40, 20:40, :3] = 235, 40
        self.assertNotIn("grey", extend_layer.pick_backdrop(greys)[0])

    def test_backdrop_hue_in_new_paint_is_limited_to_what_the_layer_has(self):
        source = np.full((20, 20, 4), (90, 140, 60, 255), np.uint8)
        painted = np.full((20, 40, 4), (90, 140, 60, 255), np.uint8)
        painted[:, 20:] = (190, 60, 170, 255)                           # leaves the model turned pink
        new = np.zeros((20, 40), bool)
        new[:, 20:] = True
        magenta = extend_layer.BACKDROPS["magenta"]
        out = extend_layer.unstain(painted, magenta, new, source)
        np.testing.assert_array_equal(out[:, :20], painted[:, :20])
        lab = extend_layer._lab(out[..., :3])[0, 30]
        self.assertLess(np.hypot(lab[1], lab[2]), 25)
        pink = np.full((20, 20, 4), (190, 60, 170, 255), np.uint8)       # a layer that is pink itself stays so
        np.testing.assert_array_equal(extend_layer.unstain(painted, magenta, new, pink), painted)
        np.testing.assert_array_equal(extend_layer.unstain(painted, extend_layer.BACKDROPS["mid grey"], new, source), painted)

    def test_weightless_matte_is_available_to_a_repaint_caller(self):
        import contract
        import cutout

        self.assertIn("cutout_engine", contract.FIELDS["repaint"].split())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "painted.png"
            Image.new("RGB", (64, 64), "white").save(path)
            with Image.open(path) as backdrop:
                backdrop.paste("navy", (20, 20, 44, 44))
                backdrop.save(path)
            with mock.patch.object(cutout, "find_weights", wraps=cutout.find_weights) as weights:
                alpha, warning = extend_layer.model_matte(path, engine="flat")
            weights.assert_not_called()
            self.assertIsNone(warning)
            self.assertEqual((alpha[0, 0], alpha[32, 32]), (0, 1))

    def test_model_matte_uses_caller_engine_and_surfaces_missing_weights_warning(self):
        import cutout
        with mock.patch.object(cutout, "find_weights", side_effect=FileNotFoundError("no weights")) as fw:
            cov, warn = extend_layer.model_matte("dummy.png", engine="pixelmatte")
        fw.assert_called_once_with("pixelmatte")
        self.assertIsNone(cov)
        self.assertIn("pixelmatte", warn)
        self.assertIn("chroma key", warn)
        # Missing weights during run() surfaces warning in paste.json instead of silent fallback.
        with mock.patch.object(cutout, "find_weights", side_effect=FileNotFoundError("no weights")):
            _, doc = extend(hill(), matte=extend_layer.model_matte, alpha="extend", pad=[16, 0, 0, 0], cutout_engine="ben2")
        self.assertTrue(any("ben2" in w for w in doc.get("warnings", ())))
        self.assertIn("matte_warning", doc["steps"][0])


class BlankJoin(unittest.TestCase):
    """The bench check for a drawing that stops at a join, and the case builder's cure for inputs that already do."""

    def setUp(self):
        folder = str(ROOT / "eval/artpipe/blocks/extend")            # every block has a `suite`: load this one afresh
        with mock.patch.dict(sys.modules), mock.patch.object(sys, "path", [folder, *sys.path]):
            for name in ("suite", "build_cases"):
                sys.modules.pop(name, None)
            self.build = importlib.import_module("build_cases")
        self.suite = self.build.suite
        self.paper = np.full((60, 240, 4), 255, np.uint8)
        self.paper[..., :3] = np.random.default_rng(3).integers(0, 2, (60, 240, 1)) * 255
        self.drawn = self.paper[:, 20:220].copy()
        self.case = {"props": {"kind": "strip_loop_x", "offset": [20, 0], "step": {"loop": "x", "pad": [20, 0, 20, 0]}}}

    def test_gap_is_measured_and_a_full_drawing_is_not(self):
        out = self.paper.copy()
        self.assertEqual(self.suite.blank_join(self.case, self.drawn, out), 0)
        out[:, :14, :3] = 255
        self.assertGreater(self.suite.blank_join(self.case, self.drawn, out), 6)

    def test_paper_margin_is_trimmed_only_where_there_is_one(self):
        self.assertIs(self.build.trimmed(self.drawn, 1), self.drawn)
        margin = self.drawn.copy()
        margin[:, :30, :3] = 255
        self.assertLess(self.build.trimmed(margin, 1).shape[1], 173)


class Plan(unittest.TestCase):
    def step(self, **extra):
        return {"kind": "repaint", "id": "a", "seed": 1, "input": "x.png", "prompt": "p", **extra}

    def test_refusals(self):
        for bad in ({"alpha": "extend"}, {"loop": "x", "pad": [0, 4, 0, 4]}, {"loop": "z", "pad": [4, 0, 4, 0]},
                    {"alpha": "extend", "pad": [0, 0, 0, 0]}, {"loop": "x", "pad": [4, 0, 4, 0], "control": "c.png"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                extend_layer.validate(self.step(**bad))
        extend_layer.validate(self.step(loop="x", pad=[0, 0, 0, 0], overlap=16))

    def test_unset_options_leave_defaults_alone(self):
        for step in (self.step(pad=[8, 0, 0, 0]), self.step(pad=[8, 0, 0, 0], alpha="opaque"), self.step(box=[0, 0, 9, 9])):
            self.assertFalse(extend_layer.wanted(step))
        base = repaint.block_defaults(self.step(pad=[8, 0, 0, 0]), "sdxl")
        self.assertFalse({"alpha", "loop"} & set(base))


if __name__ == "__main__":
    unittest.main()

"""A part of a picture drawn anew, and the border of a repeating picture made with it."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import comfy_graphs
import contract
import gapfill
import model_profiles
import tile_redraw
import visual


def speckled(size=256, seed=1):
    return np.random.default_rng(seed).integers(60, 200, (size, size, 3), dtype=np.uint8)


class GapTests(unittest.TestCase):
    def setUp(self):
        self.gap = np.zeros((256, 256), bool)
        self.gap[:, 100:156] = True

    def test_a_drift_in_colour_is_taken_out_and_the_rest_stays(self):
        picture = np.full((256, 256, 3), 150, np.uint8)
        out, miss = gapfill.join(picture, picture + np.uint8([12, 0, 6]), self.gap)
        self.assertLessEqual(np.abs(out.astype(int) - 150).max(), 1)
        picture = speckled()
        out, miss = gapfill.join(picture, picture[::-1], self.gap)
        far = np.r_[0:60, 196:256]                      # beyond the zone in which the cut may run
        np.testing.assert_array_equal(out[:, far], picture[:, far])
        self.assertGreater(miss, gapfill.join(picture, picture, self.gap)[1])

    def test_a_large_drift_is_no_other_thing(self):
        sky = np.repeat(np.linspace(120, 220, 256)[:, None, None], 256, axis=1) + np.array([-20, 0, 20])
        out, _ = gapfill.join(sky.astype(np.uint8), (sky * .9 + 22).clip(0, 255).astype(np.uint8), self.gap)
        self.assertLessEqual(np.abs(out - sky).max(), 3)

    def test_a_drawing_that_lies_a_little_beside_is_moved_back(self):
        from scipy import ndimage
        rough = ndimage.gaussian_filter(np.random.default_rng(3).normal(size=(256, 256)), 5, mode="wrap")
        picture = np.repeat((128 + rough / rough.std() * 40).clip(0, 255)[..., None], 3, axis=2).astype(np.uint8)
        out, _ = gapfill.join(picture, np.roll(picture, (3, 2), axis=(0, 1)), self.gap, wrap=True)
        beside = np.abs(np.roll(picture, (3, 2), axis=(0, 1)).astype(int) - picture)[self.gap].mean()
        self.assertLess(np.abs(out.astype(int) - picture)[self.gap].mean(), beside / 3)

    def test_a_thing_the_model_left_out_does_not_show_through(self):
        paper = np.full((256, 256, 3), 230, np.uint8)
        picture = paper.copy()
        picture[110:140, 84:130] = 20                   # reaches from the kept part into the gap
        out, _ = gapfill.join(picture, paper, self.gap)
        self.assertLess(((out > 40) & (out < 210)).mean(), .002)
        self.assertGreater(out[125, 90, 0], 200)

    def test_a_blank_gap_and_a_cover_that_stayed_are_seen(self):
        picture = speckled()
        self.assertGreater(gapfill.detail(picture, self.gap), .8)
        self.assertEqual(gapfill.left_over(picture, self.gap, gapfill.GREY), 0)
        blank = picture.copy()
        blank[self.gap] = (120, 130, 125)
        self.assertLess(gapfill.detail(blank, self.gap), .1)
        self.assertGreater(gapfill.left_over(blank, self.gap, gapfill.GREY), .8)


class TileRedrawTests(unittest.TestCase):
    def tile(self, draw, **options):
        with tempfile.TemporaryDirectory() as folder, patch("visual.visual", draw):
            dest = Path(folder)
            picture = speckled()
            Image.fromarray(picture).save(dest / "in.png")
            path = visual.tile({"input": dest / "in.png", "redraw": True, "seed": 5, **options}, dest, Path)
            return picture, np.asarray(Image.open(path)), tile_redraw.warnings(dest)

    def draw(self, fails):
        self.seeds = []

        def draw(job, dest, resolve, render):
            self.assertEqual(job["tileable"], "raw")
            self.seeds.append(job["seed"])
            shown = np.array(Image.open(job["references"][0]))
            if len(self.seeds) > fails:
                hidden = (shown == shown[128, 128]).all(-1)
                shown[hidden] = speckled(seed=2)[hidden]
            Image.fromarray(shown).resize((job["width"], job["height"]), Image.NEAREST).save(dest / "pass-01.png")
            return dest / "pass-01.png"
        return draw

    def test_only_the_border_is_drawn_and_a_cover_that_stays_is_tried_again(self):
        picture, out, notes = self.tile(self.draw(2))
        self.assertEqual((self.seeds, notes), ([5, 5, 6], []))
        np.testing.assert_array_equal(out[62:194, 62:194], picture[62:194, 62:194])
        self.assertGreater(np.abs(out[:8].astype(int) - picture[:8]).mean(), 10)

    def test_when_no_drawing_is_good_the_border_is_cut_and_the_result_says_so(self):
        picture, out, notes = self.tile(self.draw(99))
        self.assertEqual(len(self.seeds), tile_redraw.TRIES)
        self.assertIn("cut", notes[0])
        np.testing.assert_array_equal(out, visual.seamless(Image.fromarray(picture)))

    def test_the_quick_form_names_the_other_one(self):
        _, _, notes = self.tile(self.draw(0), redraw=False)
        self.assertEqual(self.seeds, [])
        self.assertIn("redraw=true", notes[0])

    def test_only_the_redraw_needs_a_model(self):
        step = {"kind": "tile", "id": "a", "input": "in.png", "seed": 1}
        self.assertEqual(model_profiles._families(step), ())
        self.assertIsNone(comfy_graphs.build(step))
        graph = comfy_graphs.build(dict(step, redraw=True, prompt="river pebbles"))
        self.assertIn("SeamlessTiling", {node["class_type"] for node in graph.values()})
        self.assertIn("river pebbles", str(graph))
        with self.assertRaisesRegex(ValueError, "redraw=true"):
            contract.settings(dict(step, prompt="river pebbles"))

    def test_a_tile_redraw_takes_only_a_model_that_sees_the_picture_and_repeats(self):
        import contract

        job = {"kind": "tile", "input": "in.png", "redraw": True, "steps": 8}
        contract.settings({**job, "edit_engine": "klein"})
        for engine in ("qwenedit", "zimage", "sdxl"):
            with self.subTest(engine=engine), self.assertRaisesRegex(ValueError, "must be klein"):
                contract.settings({**job, "edit_engine": engine})
        with self.assertRaisesRegex(ValueError, "belongs to redraw"):
            contract.settings({"kind": "tile", "input": "in.png", "edit_engine": "klein"})

    def test_edit_engine_cutout_engine_and_sampling_overrides_work_across_tools(self):
        import steer
        from capabilities.relight import plan as rel_plan
        from capabilities.refsheet import draw as rs_draw

        # 1. tile redraw / gapfill forwards edit_engine and sampling
        step = tile_redraw.preview({"input": "in.png", "seed": 7, "edit_engine": "qwenedit", "steps": 12, "sampler": "euler"})
        self.assertEqual((step["engine"], step["steps"], step["sampler"]), ("qwenedit", 12, "euler"))
        # 2. relight redraw exposes edit_engine and sampling in plan and notes
        rstep = {"kind": "relight", "engine": "redraw", "edit_engine": "qwenedit", "steps": 10, "input": "a.png"}
        self.assertEqual(rel_plan.needs(rstep)["group"], "comfy/qwenedit")
        self.assertTrue(any("qwenedit" in n for n in rel_plan.plan_notes(rstep)))
        # 3. refsheet exposes edit_engine, cutout_engine and sampling
        person = {"style": "ink", "age": 30, "words": "coat"}
        j = rs_draw.job(person, 0, 1, [], edit_engine="qwenedit", sampling={"steps": 9})["steps"][0]
        self.assertEqual((j["engine"], j["steps"]), ("qwenedit", 9))
        self.assertEqual(rs_draw.cutting("a.png", cutout_engine="pixelmatte")["steps"][0]["engine"], "pixelmatte")
        # 4. steer goal: identity allows overriding engine instead of forcing klein
        expanded = steer.expand({"goal": "identity", "input": "a.png", "prompt": "smile", "engine": "qwenedit", "seed": 1})
        self.assertEqual(expanded["steps"][0]["engine"], "qwenedit")


if __name__ == "__main__":
    unittest.main()

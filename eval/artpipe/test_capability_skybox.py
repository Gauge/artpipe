import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from PIL import Image
from capabilities.skybox.run import close_sphere, fade, measure, metrics, pole_border_rows, restore_latitudes, run
import acceptance
import registry
import main
from capabilities.skybox import join


class SkyboxTests(unittest.TestCase):
    def test_smooth_wrap_has_exact_samples(self):
        np.testing.assert_array_equal(fade(4).ravel(), [1, .84375, .5, .15625])
        rgb = np.full((8, 8, 3), 80, np.uint8)
        rgb[:, 4:] = 120
        wrapped = close_sphere(rgb, .5, 0)
        np.testing.assert_array_equal(wrapped[4, :, 0], [100, 97, 90, 83, 117, 110, 103, 100])

    def test_metrics_include_rows_below_both_poles(self):
        pixels = np.zeros((129, 8, 3), np.uint8)
        pixels[1, 1::2, 0] = 255
        pixels[-2, 1::2] = [255, 255, 0]
        pixels[2, 1::2] = 255
        result = metrics(pixels)
        self.assertAlmostEqual(result["seam"], 2 / 129, places=8)
        self.assertAlmostEqual(result["pole"], 1 / 3, places=7)
        short = np.zeros((20, 8, 3), np.uint8)
        short[1, 1::2] = 255
        self.assertEqual(metrics(short)["pole"], 0.0)
        north = short.copy()
        north[0, 1::2] = 255
        self.assertEqual(metrics(north)["pole"], .5)

    def test_spherical_output_clips_above_the_rgb_maximum(self):
        rgb = np.array([[[0] * 3, [255] * 3, [4] * 3, [132] * 3]], dtype=np.uint8)
        np.testing.assert_array_equal(close_sphere(rgb, .5, 0)[0, :, 0], [66, 255, 0, 66])

    def test_run_checks_geometry_and_persists_the_rgb_cube_and_measurements(self):
        step = {"width": 32, "wrap": 0, "cap": 0, "redraw": False}
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            raw = dest / "raw.png"
            Image.new("RGBA", (32, 17), (36, 91, 207, 12)).save(raw)
            with patch("capabilities.skybox.run.visual.visual", return_value=raw) as render:
                with self.assertRaisesRegex(ValueError, "^Expected a 2:1 panorama at the requested resolution$"):
                    run(step, dest, None, None)
                Image.new("RGBA", (32, 16), (36, 91, 207, 12)).save(raw)
                path = run(step, dest, None, None)
            render.assert_called_with(dict(step, height=16, engine="klein"), dest, None, None)
            self.assertEqual(path, dest / "panorama.png")
            with Image.open(path) as image:
                self.assertEqual((image.mode, image.size, image.getpixel((0, 0))), ("RGB", (32, 16), (36, 91, 207)))
            faces = sorted((dest / "cube").glob("*.png"))
            self.assertEqual(len(faces), 6)
            for face in faces:
                with Image.open(face) as image:
                    self.assertEqual((image.size, image.getpixel((4, 4))), ((8, 8), (36, 91, 207)))
            measurement = measure(step, path)
            self.assertEqual(measurement["seam"], 0.0)
            self.assertAlmostEqual(measurement["pole"], 0.0, places=6)
            self.assertEqual((dest / "quality.json").read_text(),
                             json.dumps({"raw": measurement, "result": measurement,
                                         "pole_rows_removed": {"north": 0, "south": 0}, "warnings": []}, indent=2))

    def test_flat_strips_are_rejected_then_removed_before_projecting(self):
        step = {"kind": "skybox", "width": 256, "redraw": False, "wrap": .04, "cap": .08, "max_pole": .08}
        rgb = np.full((128, 256, 3), (80, 90, 140), dtype=np.uint8)
        rgb[64:] = (128, 80, 49)
        rgb[:6] = 0
        rgb[-8:] = (65, 62, 85)
        rgb[6, ::9] += 12  # a strip can sit against real texture
        rgb[64, ::9] += 3
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            raw = dest / "raw.png"
            Image.fromarray(rgb).save(raw)
            self.assertLess(metrics(rgb)["pole"], step["max_pole"])
            with self.assertRaisesRegex(acceptance.Rejected, "pole_border_free"):
                acceptance.Gates(step, {}).measure(registry.PLUGINS["skybox"], registry.run_module("skybox"), raw)
            with patch("capabilities.skybox.run.visual.visual", return_value=raw):
                path = run(step, dest, None, None)
            acceptance.Gates(step, {}).measure(registry.PLUGINS["skybox"], registry.run_module("skybox"), path)
            report = json.loads((dest / "quality.json").read_text())
            self.assertEqual(report["pole_rows_removed"], {"north": 6, "south": 8})
            for face, expected in (("py", (80, 90, 140)), ("ny", (128, 80, 49))):
                with Image.open(dest / "cube" / (face + ".png")) as im:
                    np.testing.assert_allclose(im.getpixel((32, 32)), expected, atol=2)

    def test_a_cold_dark_pole_with_sparse_stars_is_picture_content(self):
        height, width = 128, 256
        light = np.round(np.linspace(0, 13, height)).astype(np.uint8)
        night = np.broadcast_to(light[:, None, None] + np.array([0, 1, 3], np.uint8), (height, width, 3)).copy()
        night[2::5, 4::27] = (24, 37, 48)
        night[96:] += 35  # a brighter horizon is well inside the picture
        for rgb in (night, close_sphere(night, .04, .08)):
            borders = pole_border_rows(rgb)
            self.assertEqual(borders, {"north": 0, "south": 0})
            self.assertTrue(metrics(rgb)["pole_border_free"])
            np.testing.assert_array_equal(restore_latitudes(rgb, borders), rgb)

        framed = night + np.array([0, 1, 3], np.uint8)
        framed[:5] = 0
        self.assertEqual(pole_border_rows(framed), {"north": 5, "south": 0})
        self.assertTrue(metrics(restore_latitudes(framed, {"north": 5, "south": 0}))["pole_border_free"])

    def test_single_hemisphere_restoration_keeps_equator_and_other_half(self):
        rgb = np.repeat(np.arange(11, dtype=np.uint8)[:, None, None], 3, axis=2)
        fixed = restore_latitudes(rgb, {"north": 2, "south": 0})
        self.assertEqual(fixed.shape, rgb.shape)
        self.assertEqual(int(fixed[0, 0, 0]), 2)
        np.testing.assert_array_equal(fixed[5:], rgb[5:])

    def test_report_rejects_nonfinite_measurements(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            raw = dest / "raw.png"
            Image.new("RGB", (32, 16)).save(raw)
            with patch("capabilities.skybox.run.visual.visual", return_value=raw), \
                    patch("capabilities.skybox.run.metrics", return_value={"seam": float("nan"), "join_colour": 0, "join_lines": 0}):
                with self.assertRaisesRegex(ValueError, "Out of range float values"):
                    run({"width": 32, "wrap": 0, "cap": 0, "redraw": False}, dest, None, None)
            self.assertFalse((dest / "quality.json").exists())

    def test_plan_requires_width_to_be_a_multiple_of_thirty_two(self):
        from capabilities.skybox import plan

        plan.validate({"width": 64})
        with self.assertRaisesRegex(ValueError, "^Skybox width must be a multiple of 32$"):
            plan.validate({"width": 66})

    def test_default_vram_budget_includes_the_cold_peak_and_margin(self):
        self.assertEqual(registry.PLUGINS["skybox"]["resources"]["vram_mib"], 13755 + 680)

    def test_prompt_and_threshold(self):
        step = registry.normalize({"kind":"skybox", "seed":17, "prompt":"open sky",
                                   "width":128, "redraw":False, "wrap":0, "max_seam":0})
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            def render(graph):
                prompts = [v["inputs"]["text"] for v in graph.values() if v["class_type"] == "CLIPTextEncode"]
                self.assertEqual(prompts, ["open sky"])
                raw = np.zeros((64, 128, 3), dtype=np.uint8)
                raw[:, -1] = 255
                Image.fromarray(raw).save(dest / "raw.png")
                return dest / "raw.png"

            path = run(step, dest, None, render)
            self.assertEqual(len(list((dest / "cube").glob("*.png"))), 6)
            with self.assertRaisesRegex(acceptance.Rejected, "seam"):
                acceptance.Gates(step, {}).measure(registry.PLUGINS["skybox"],
                                                   registry.run_module("skybox"), path)

    def test_a_wire_near_the_pole_draws_no_ring_and_uneven_rows_no_stripes(self):
        sky = np.full((256, 512, 3), 160, np.uint8)
        sky[10:12, 100:200] = 20
        capped = close_sphere(sky, 0, .08).astype(int)
        self.assertLess(np.abs(capped[:, 300:400] - 160).max(), 2)              # the other side of the pole stays clear sky
        self.assertLess(capped[10, 150, 0], 100)
        ground = np.random.default_rng(3).integers(60, 200, (256, 512, 3), dtype=np.uint8)
        ground[-20:, 100:300] //= 3
        capped = close_sphere(ground, 0, .08)
        self.assertEqual(pole_border_rows(capped), {"north": 0, "south": 0})
        self.assertLess(np.abs(np.diff(capped[-4:].astype(float), axis=0)).mean(), 15)

    def test_a_thing_that_ends_at_the_seam_leaves_no_streak(self):
        sky = np.full((256, 512, 3), 160, np.uint8)
        sky[120:123, :200] = 20
        off = np.abs(close_sphere(sky, .04, 0).astype(int) - sky)
        self.assertLess(off[:, 4:-4].max(), 10)

    @staticmethod
    def dusk(step=0, blend=0):
        """A sky that brightens to one side over uneven ground. `step` sets the two ends apart, `blend` ramps that in."""
        turn = np.arange(1024) / 1024 * 2 * np.pi
        up = np.linspace(1, 0, 256)[:, None]
        sky = 120 + 60 * up + 30 * np.cos(turn - 2) * (1 - up)
        off = step * np.linspace(1, 0, 1024)
        if blend:
            ramp = np.linspace(.5, 1, blend)
            off[:blend] *= ramp
            off[-blend:] = step * (1 - ramp[::-1])
        ground = ndimage.gaussian_filter(np.random.default_rng(5).normal(90, 60, (256, 1024)), 2, mode="wrap")
        rgb = np.concatenate([sky + off, ground])[..., None] * [1, .95, .9]
        return rgb.clip(0, 255).round().astype(np.uint8)

    def test_the_join_is_seen_through_a_blend_and_a_good_one_is_not(self):
        good = join.visible(self.dusk())
        self.assertEqual(join.shows(good), [])
        self.assertGreater(join.visible(self.dusk(12))["join_colour"], join.LIMITS["join_colour"])
        blended = self.dusk(20, blend=41)
        self.assertLess(metrics(blended)["seam"], .02)                          # the outermost columns agree
        self.assertGreater(join.visible(blended)["join_colour"], join.LIMITS["join_colour"])

    def test_things_that_do_not_meet_at_the_join_are_seen(self):
        def wires(drop):
            sky = self.dusk()
            for x in range(1024):
                for y in range(40, 200, 40):
                    y += round(6 * np.sin(x / 1024 * 2 * np.pi) + drop * x / 1024)
                    sky[y:y + 2, x] = 20
            return join.visible(sky)["join_lines"]

        self.assertLess(wires(0), join.LIMITS["join_lines"])
        self.assertGreater(wires(18), join.LIMITS["join_lines"])

    def test_the_colour_is_spread_wide_and_things_at_the_join_tint_nothing(self):
        sky = self.dusk(12)
        fixed = close_sphere(sky, .5, 0)
        self.assertLess(join.visible(fixed)["join_colour"], join.LIMITS["join_colour"])
        window = np.full((256, 512, 3), 40, np.uint8)
        window[:, :250] = 230                                                   # a dark wall meets a bright window
        self.assertLess(np.abs(close_sphere(window, .5, 0).astype(int) - window)[:, 4:-4].max(), 3)

    def test_a_straight_cut_that_was_only_moved_and_tilted_is_seen(self):
        y, x = np.mgrid[:512, :1024]
        grain = np.random.default_rng(4).normal(0, 3, (512, 1024, 1))
        field = np.dstack([90 + 0 * x, 120 + y / 16, 60 + 0 * x]) + grain
        edge = 1030 + (y - 256) / 25                                            # a little beside the join
        tone = np.where(((x + 512) % 1024 + 512 >= edge)[..., None], 30, 0)
        self.assertGreater(join.cut((field + tone).clip(0, 255).astype(np.uint8), .09), join.CUT)
        self.assertLess(join.cut(field.astype(np.uint8), .09), .3)
        struts = field - 40 * ((x % 64) < 4)[..., None]                         # a picture built of uprights
        self.assertLess(join.cut(struts.clip(0, 255).astype(np.uint8), .09), join.CUT)

    def test_the_join_is_drawn_anew_and_again_if_it_still_shows(self):
        step = registry.normalize({"kind": "skybox", "seed": 17, "prompt": "open sky", "width": 1024})
        seen = []

        def draw(job, folder, resolve, render):
            if "references" not in job:
                return folder / "raw.png"
            with Image.open(job["references"][0]) as covered:
                shown = np.array(covered.convert("RGB"))
            hidden = (shown == (255, 0, 255)).all(-1)
            self.assertTrue(hidden[:, 512].all())
            self.assertAlmostEqual(hidden.mean(), .2, delta=.03)
            seen.append(job["seed"])
            whole = np.roll(self.dusk(), 512, axis=1).astype(float)
            sides = np.flatnonzero(hidden[0])[[0, -1]] + (-1, 1)
            off = [(shown[:256, x].astype(float) - whole[:256, x]).mean() for x in sides]
            whole[:256] += np.interp(np.arange(1024), sides, off)[:, None]      # the light of one side goes over into the other
            shown[hidden] = whole.clip(0, 255).round()[hidden]
            if len(seen) == 1:
                shown[:256, 512:560] //= 2
            Image.fromarray(shown).resize((job["width"], job["height"])).save(folder / "pass-01.png")
            return folder / "pass-01.png"

        with tempfile.TemporaryDirectory() as folder, patch("visual.visual", draw):
            dest = Path(folder)
            Image.fromarray(self.dusk(12)).save(dest / "raw.png")
            run(step, dest, None, None)
            report = json.loads((dest / "quality.json").read_text())
        self.assertEqual(seen, [18, 19])
        self.assertGreater(report["raw"]["join_colour"], join.LIMITS["join_colour"])
        self.assertEqual(join.shows(report["result"]), [])
        self.assertEqual(report["warnings"], [])

    def test_the_nodes_of_the_redraw_are_declared(self):
        import gapfill
        import visual
        from capabilities.skybox.plan import needs

        step = registry.normalize({"kind": "skybox", "seed": 17, "prompt": "open sky", "width": 1024})
        graph = visual.visual(gapfill.step((1024, 512), "sky", 18, "gap.png", "klein"), None, Path, lambda g: g)
        # The picture with the gap is given back in place, so it is encoded on the grid of the result.
        scale, = [n["inputs"] for n in graph.values() if n["class_type"].startswith("ImageScale")]
        latent, = [n["inputs"] for n in graph.values() if n["class_type"] == "EmptyFlux2LatentImage"]
        self.assertEqual((scale["width"], scale["height"]), (latent["width"], latent["height"]))
        self.assertLessEqual({node["class_type"] for node in graph.values()}, set(needs(step)["nodes"]))
        self.assertEqual(needs(dict(step, redraw=False)), {})

    def test_without_a_redraw_a_blend_does_not_hide_things_that_do_not_meet(self):
        step = {"kind": "skybox", "width": 1024, "wrap": .5, "cap": 0, "redraw": False, "max_join": 1.4}
        sky = self.dusk()
        for x in range(1024):
            for y in range(40, 200, 40):
                y += round(18 * x / 1024)
                sky[y:y + 2, x] = 20
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            Image.fromarray(sky).save(dest / "raw.png")
            with patch("capabilities.skybox.run.visual.visual", return_value=dest / "raw.png"):
                path = run(step, dest, None, None)
            self.assertIn("lines", json.loads((dest / "quality.json").read_text())["warnings"][0])
            with self.assertRaisesRegex(acceptance.Rejected, "join_lines"):
                acceptance.Gates(step, {}).measure(registry.PLUGINS["skybox"], registry.run_module("skybox"), path)

    def test_wrap_and_poles(self):
        raw = np.random.default_rng(7).integers(0, 256, (128, 256, 3), dtype=np.uint8)
        fixed = close_sphere(raw, .1, .1)
        np.testing.assert_array_equal(raw, close_sphere(raw, 0, 0))
        np.testing.assert_array_equal(raw[32:96, 64:192], fixed[32:96, 64:192])
        self.assertLess(metrics(close_sphere(raw, .1, 0))["seam"], .001)
        self.assertLess(metrics(fixed)["seam"], .1 * metrics(raw)["seam"])
        self.assertLess(metrics(fixed)["pole"], metrics(raw)["pole"])
        with self.assertRaisesRegex(ValueError, "width"):
            main.plan({"goal":"skybox", "prompt":"land", "width":255})

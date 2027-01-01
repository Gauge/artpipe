"""Fast deterministic unit tests for building block 3 (cutout) and its validation checks (<= 5 s)."""

from __future__ import annotations

from contextlib import nullcontext
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "eval/artpipe/blocks/cutout"), str(ROOT / "eval/artpipe/blocks"), str(ROOT / "tools/artpipe")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import backgrounds
import cutout
import harness
import cutout_metrics as metrics
import registry


class CutoutBlockTests(unittest.TestCase):
    def test_cpu_cutout_batch_works_without_unix_memory_accounting(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, {"resource": None}):
            root = Path(folder)
            source, output = root / "source.png", root / "cutout.png"
            Image.new("RGBA", (16, 16), (90, 100, 110, 128)).save(source)
            result = cutout.extract_batch([{"input": str(source), "out_cutout": str(output), "despill": False}],
                                          engine="alpha")
            self.assertIsNone(result["rss_mib"])
            self.assertEqual(len(result["items"]), 1)
            with Image.open(output) as image:
                self.assertEqual(image.getpixel((8, 8)), (90, 100, 110, 128))

    def test_neural_budgets_cover_peak_and_cuda_overhead(self):
        manifest = registry.PLUGINS["cutout"]
        for engine, peak in (("birefnet", 3145.2), ("feynobg", 3193.7), ("pixelmatte", 3687.9)):
            with self.subTest(engine=engine):
                need = manifest["engines"][engine]["vram_mib"]
                self.assertGreaterEqual(need, peak + 768)
                self.assertEqual(cutout.ENGINES[engine]["vram_mib"], need)
        default = manifest["options"]["engine"]["default"]
        self.assertEqual(manifest["resources"]["vram_mib"], cutout.ENGINES[default]["vram_mib"])
        for engine, reserved in (
            ("birefnet_matting", 11730), ("lucida", 11730), ("ben2", 2812),
        ):
            with self.subTest(engine=engine):
                need = manifest["engines"][engine]["vram_mib"]
                self.assertEqual(need, cutout.ENGINES[engine]["vram_mib"])
                self.assertGreaterEqual(need, reserved + 768)

    def test_engine_catalog_keeps_weights_and_capabilities(self):
        expected = {
            "birefnet": ("comfyui/models/background_removal/birefnet.safetensors", 1024, 4000, "mit", True),
            "birefnet_matting": ("models/birefnet_hr_matting/model.safetensors", 2048, 12500, "mit", False),
            "birefnet_dynamic": ("models/matting/birefnet-dynamic-matting/model.safetensors", 1536, 8200, "mit", False),
            "lucida": ("models/lucida/lucida.safetensors", 2048, 12500, "mit", False),
            "ben2": ("models/ben2/model.safetensors", 1024, 3600, "mit", False),
            "feynobg": ("models/FeyNobg/model.safetensors", 1024, 4000, "apache-2.0", False),
            "pixelmatte": ("models/matting/pixelmatte-prx-7b/model.safetensors", 1024, 4500, "apache-2.0", False),
            "flat": (None, None, 0, "builtin", False),
            "named": (None, None, 8200, "SAM License", False),
            "backdrop": (None, None, 12500, "Apache-2.0", False),
            "alpha": (None, None, 0, "builtin", False),
        }
        self.assertEqual(set(cutout.ENGINES), set(expected))
        self.assertEqual(cutout.MODEL_ENGINES, tuple(list(expected)[:7]))
        self.assertEqual(cutout.CPU_ENGINES, ("flat", "alpha"))
        for engine, values in expected.items():
            with self.subTest(engine=engine):
                row = cutout.ENGINES[engine]
                self.assertEqual(tuple(row[k] for k in ("weights", "resolution", "vram_mib", "license", "comfy")), values)
                permission = "conditional" if engine == "named" else "yes"
                self.assertEqual((row["commercial_use"], row["commercial_outputs"]), (permission, permission))
                self.assertTrue(row["summary"])
        self.assertEqual(cutout.resolve_engine({}), "feynobg")
        self.assertEqual(cutout.resolve_engine({"engine": "birefnet", "matting": "alpha"}), "alpha")
        with self.assertRaisesRegex(ValueError, "Conflicting engine"):
            cutout.resolve_engine({"engine": "flat", "matting": "alpha"})
        with self.assertRaisesRegex(ValueError, "was removed"):
            cutout.resolve_engine({"engine": "birefnet_lite"})
        with self.assertRaisesRegex(ValueError, "Unknown cutout engine"):
            cutout.resolve_engine({"engine": "unknown"})
        from capabilities.cutout import plan as cutout_plan
        for eng in ("feynobg", "pixelmatte", "birefnet_matting", "birefnet_dynamic", "lucida", "ben2"):
            pkgs = cutout_plan.needs({"kind": "cutout", "engine": eng, "input": "a.png"})["packages"]
            for req in ("torch", "transformers", "torchvision", "safetensors"):
                self.assertIn(req, pkgs, eng)
        for eng in ("flat", "alpha"):
            pkgs = cutout_plan.needs({"kind": "cutout", "engine": eng, "input": "a.png"})["packages"]
            self.assertNotIn("torch", pkgs, eng)

    def test_full_route_offers_a_named_cutout_that_can_be_planned(self):
        import main

        with mock.patch.multiple(main, diagnostic_hardware=mock.Mock(return_value={"devices": []}),
                                 card_load=mock.Mock(return_value=None), comfy_cache=mock.Mock(return_value=None)):
            route = main.routes_for_host(["cutout"], full=True)
        named, = [row for row in route["ways"] if row["set"].get("engine") == "named"]
        self.assertIn("things", named["also"])
        job = main.validate({**route["brief"], **named["set"], "things": ["lantern", "hanging chain"]}, slots={})
        self.assertEqual(job["steps"][0]["engine"], "named")

    def test_settings_of_the_comfyui_profile_choose_birefnet_and_the_plan_says_so(self):
        for options in ({"model": "custom"}, {"variant": "custom"}, {"offload": {"method": "cpu"}}):
            step = {"kind": "cutout", **options}
            self.assertEqual(cutout.resolve_engine(step), "birefnet")
            self.assertIn(next(iter(options)), cutout.choose(step))
            self.assertEqual(step["engine"], "birefnet")
        for step in ({"kind": "cutout"}, {"kind": "cutout", "device": "cpu"}, {"kind": "cutout", "engine": "flat"}):
            before = dict(step)
            self.assertIsNone(cutout.choose(step))
            self.assertEqual(step, before)

    def test_pixelmatte_brings_a_first_matte_only_without_a_trimap(self):
        import job_fit

        plain, guided = {"input": "a.png"}, {"input": "a.png", "trimap": "t.png"}
        with mock.patch.object(cutout, "find_weights", lambda engine: Path(engine)), \
                mock.patch.object(cutout, "sys", mock.Mock(flags=mock.Mock(isolated=1))), \
                mock.patch.object(cutout, "_run_neural_worker_inproc", side_effect=lambda job: job):
            self.assertEqual(cutout.extract_batch([plain, guided], engine="pixelmatte")["first_weights"], "feynobg")
            photo = cutout.extract_batch([plain], engine="pixelmatte", first_matte="birefnet_dynamic")
            self.assertEqual((photo["first_matte"], photo["weights"]), ("birefnet_dynamic", "pixelmatte"))
            self.assertNotIn("first_weights", cutout.extract_batch([guided], engine="pixelmatte"))
            for bad in (dict(items=[guided], engine="ben2"), dict(items=[plain], engine="ben2", first_matte="feynobg"),
                        dict(items=[plain], engine="pixelmatte", first_matte="ben2")):
                with self.assertRaises(ValueError):
                    cutout.extract_batch(**bad)
        # The budget covers whichever model needs more VRAM. The mmap floor is separate.
        step = {"kind": "cutout", "engine": "pixelmatte", "first_matte": "birefnet_dynamic"}
        engine, vram, ram = job_fit.declarations(step, "cuda")
        self.assertEqual((engine, vram), ("pixelmatte", cutout.ENGINES["birefnet_dynamic"]["vram_mib"]))
        self.assertEqual(ram, 4864 + 3328)
        self.assertIn("15360 MiB", job_fit.pixelmatte_need(step, {"ram_mib": 16384, "ram_available_mib": 15000}))

    def test_restore_drawn_scales_at_256_1024_and_4096(self):
        for side in (256, 1024, 4096):
            # Compact strip of width `side` with a dropped dark branch 1.5% of `side` wide.
            h = max(64, side // 16)
            rgba = np.full((h, side, 4), (240, 240, 240, 0), dtype=np.uint8)
            # Kept main body on left.
            body_x = side // 4
            rgba[h // 4:3 * h // 4, side // 8:body_x] = (40, 30, 25, 255)
            # Dropped thin dark branch extending right (alpha=0, width 1.5% of side, length 20% of side).
            bw = max(4, round(0.015 * side))
            blen = round(0.2 * side)
            y0 = h // 2 - bw // 2
            rgba[y0:y0 + bw, body_x:body_x + blen] = (40, 30, 25, 0)
            out = cutout.restore_drawn(rgba)
            self.assertIsNotNone(out, f"side={side}: branch not restored")
            restored = (out[y0:y0 + bw, body_x:body_x + blen, 3] > 127).mean()
            self.assertGreater(restored, 0.90, f"side={side}: restored={restored:.3f}")

    def test_unmix_foreground_scales_at_256_1024_and_4096(self):
        fg = np.array([200.0, 40.0, 40.0], dtype=np.float32)
        bg = np.array([40.0, 200.0, 40.0], dtype=np.float32)
        for side in (256, 1024, 4096):
            # Test a horizontal strip of width `side` with a 1.5%-wide alpha ramp.
            h = 32
            ramp_w = max(3, round(0.015 * side))
            alpha = np.zeros((h, side), dtype=np.float32)
            mid = side // 2
            alpha[:, :mid] = 1.0
            alpha[:, mid:mid + ramp_w] = np.linspace(0.85, 0.15, ramp_w, dtype=np.float32)[None, :]
            rgb = np.rint(alpha[..., None] * fg + (1.0 - alpha[..., None]) * bg).astype(np.uint8)
            out = cutout.unmix_foreground(rgb, alpha)
            band = (alpha > 0.1) & (alpha < 0.9)
            mae = float(np.abs(out[band].astype(np.float32) - fg).mean())
            self.assertLess(mae, 10.0, f"side={side}, mae={mae:.2f}")

    def test_wide_trimap_reaches_far_outside_and_a_little_inside(self):
        alpha = np.zeros((400, 200), np.float32)
        alpha[100:300, 50:150] = 1
        alpha[180:220, 90:110] = .5                                    # glass inside the figure stays open
        guide = cutout.wide_trimap(alpha)
        self.assertEqual(guide[:, 100].tolist().index(128), 100 - 12)   # 3 % of 400
        self.assertEqual(guide[:, 100].tolist().index(255), 100 + 6)
        self.assertEqual((guide[0, 0], guide[200, 100]), (0, 128))

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"), "needs torch")
    def test_pixelmatte_refiner_in_tiles_equals_the_whole_picture(self):
        import torch
        import pixelmatte

        torch.manual_seed(0)
        refiner = pixelmatte.HighPassRefiner(**{**pixelmatte.REFINER, "channels": 8})
        rgb, alpha = torch.rand(1, 3, 400, 500) * 2 - 1, torch.rand(1, 1, 400, 500)
        sign = torch.randint(-1, 2, (1, 1, 20, 25)).float().repeat_interleave(20, 2).repeat_interleave(20, 3)
        with torch.no_grad():
            whole, tiles = refiner(rgb, sign, alpha), pixelmatte.refine_tiled(refiner, rgb, sign, alpha, tile=160)
        self.assertGreater(float((whole - alpha).abs().max()), .01)
        self.assertLess(float((whole - tiles).abs().max()), 1e-5)

    def test_picture_size_keeps_the_shape_and_the_pixel_budget(self):
        self.assertEqual(cutout.picture_size(1000, 1000, 1536), (1536, 1536))
        self.assertEqual(cutout.picture_size(90, 360, 1536), (768, 3072))
        for h, w in ((720, 1080), (1920, 817), (50, 4000)):
            size = cutout.picture_size(h, w, 1536)
            self.assertTrue(all(side % 32 == 0 and side >= 256 for side in size))
            self.assertLess(size[0] * size[1], 1536 ** 2 * 1.1)

    def test_weights_and_python_can_use_offline_extra_roots(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fallback = root / "fallback"
            fallback.mkdir()
            extra = root / "extra"
            weights = extra / "background_removal/birefnet.safetensors"
            weights.parent.mkdir(parents=True)
            weights.touch()
            env = {"ARTPIPE_HOME": str(root), "ARTPIPE_EXTRA_MODELS": str(extra),
                   "ARTPIPE_ML_PYTHON": str(root / "missing")}
            with (mock.patch.dict(os.environ, env), mock.patch("paths.runtime_path", return_value=root / "absent"),
                  mock.patch.object(cutout, "_runtime_home", return_value=fallback)):
                self.assertEqual(cutout.find_weights("birefnet"), weights)
                self.assertEqual(cutout.ml_python(), Path(sys.executable))
                python = root / "comfyui/.venv/bin/python"
                python.parent.mkdir(parents=True)
                python.touch()
                self.assertEqual(cutout.ml_python(), python)
                weights.unlink()
                with self.assertRaisesRegex(FileNotFoundError, "Missing weights for cutout engine"):
                    cutout.find_weights("birefnet")

    def test_topology_counts_thresholded_components_holes_and_small_islands(self):
        alpha = np.zeros((8, 10), np.uint8)
        alpha[2:6, 3:7] = 255
        alpha[3:5, 4:6] = 0
        alpha[0, 0] = 128
        alpha[7, 9] = 127
        report = cutout.edge_statistics(alpha, engine="alpha", method="alpha")
        self.assertEqual(report, {
            "engine": "alpha", "method": "alpha", "size": [10, 8], "coverage": .175,
            "opaque_share": .15, "transparent_share": .825, "fractional_pixels": 2,
            "fractional_share": .025, "binary_alpha": False, "components": 2, "islands": 2,
            "holes": 1, "touches_border": ["top", "left"], "bbox": [0, 0, 10, 8],
        })
        alpha.fill(0)
        empty = cutout.edge_statistics(alpha, engine="alpha", method="alpha")
        self.assertEqual((empty["bbox"], empty["components"], empty["holes"], empty["islands"]), (None, 0, 0, 0))
        singleton = cutout.edge_statistics(np.array([[255]], np.uint8), engine="alpha", method="alpha")
        self.assertEqual(singleton["coverage"], 1.0)

    def test_comfy_mask_graph_defaults_to_1024(self):
        emit = mock.Mock(return_value=["fixture-node", 0])
        with mock.patch("model_profiles.loader", return_value=lambda slot: [slot, 0]):
            cutout.comfy_mask(emit, ["source", 0])
        emit.assert_called_once_with("RemoveBackground", bg_removal_model=["matte", 0], image=["source", 0], resolution=1024)

    def test_a_drawn_part_that_the_matte_dropped_comes_back_without_its_shadow(self):
        yy, xx = np.mgrid[:120, :120]
        rgba = np.full((120, 120, 4), (225, 222, 214, 0), np.uint8)
        depth = np.clip(1 - np.hypot((xx - 60) / 56, (yy - 88) / 28), 0, 1)[..., None]      # a soft shadow
        rgba[..., :3] = np.rint(rgba[..., :3] * (1 - .4 * depth))
        seat = (yy >= 60) & (yy < 90) & (xx >= 30) & (xx < 90)
        rgba[seat, :3] = (190, 30, 40)
        rgba[70:73, 50:70, :3] = (225, 222, 214)      # a pale line on it, in the backdrop's colour
        cat = (yy >= 25) & (yy < 60) & (xx >= 40) & (xx < 80)
        rgba[cat] = (120, 120, 125, 255)
        whole = cutout.restore_drawn(rgba)
        inside = (yy >= 62) & (yy < 88) & (xx >= 32) & (xx < 88)
        self.assertTrue((whole[inside, 3] >= 250).all())
        self.assertTrue((whole[95:, :, 3] == 0).all())
        np.testing.assert_array_equal(whole[cat], rgba[cat])
        np.testing.assert_array_equal(whole[seat, :3], rgba[seat, :3])
        only_shadow = rgba.copy()
        only_shadow[seat, :3] = (150, 148, 143)
        self.assertIsNone(cutout.restore_drawn(only_shadow))
        scene = rgba.copy()
        scene[:, ::2, :3] = (20, 90, 30)
        self.assertIsNone(cutout.restore_drawn(np.where(rgba[..., 3:] > 0, rgba, scene)))

    def test_a_coloured_glow_behind_the_subject_stays_backdrop(self):
        yy, xx = np.mgrid[:512, :512]
        away = np.hypot(xx - 256, yy - 256)
        glow = np.clip(1 - away / 246, 0, 1)[..., None]
        rgba = np.zeros((512, 512, 4), np.uint8)
        rgba[..., :3] = np.rint(np.array((250, 250, 250)) * (1 - glow) + np.array((240, 150, 60)) * glow)
        rgba[away < 80] = (180, 40, 40, 255)
        self.assertIsNone(cutout.restore_drawn(rgba))
        post = (abs(xx - 256) < 30) & (yy >= 330) & (yy < 460)      # a drawn part in the glow still comes back alone
        rgba[(abs(xx - 256) < 30) & (yy > 300) & (yy < 460) & (away >= 80), :3] = (30, 60, 160)
        whole = cutout.restore_drawn(rgba)
        self.assertTrue((whole[post, 3] > 127).mean() > .97)
        self.assertLess((whole[(away >= 90) & (abs(xx - 256) > 40), 3] > 0).mean(), .001)

    def test_trimap_uses_exact_confidence_cutoffs_when_erosion_exhausts_seeds(self):
        alpha = np.full((9, 9), .5, dtype=np.float32)
        alpha[1, 1] = .01
        alpha[7, 7] = 1.
        result = cutout.trimap(alpha, 2)
        expected = np.full((9, 9), .5)
        expected[1, 1] = 0
        expected[7, 7] = 1
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(cutout.trimap(np.array([[.05, .5, .95]]), 1), [[0, .5, 1]])

    def test_despill_removes_known_mixture_on_nearly_opaque_edge(self):
        source = np.full((12, 15, 3), (20, 220, 120), np.uint8)
        source[:, 7:] = (20, 20, 20)
        source[:, 7] = (20, 40, 30)
        alpha = np.zeros((12, 15), np.float32)
        alpha[:, 7:] = 1
        alpha[:, 7] = .9
        result = cutout.unmix_foreground(source, alpha)
        self.assertLessEqual(int(result[5, 7, 1]), 25)
        np.testing.assert_array_equal(result[:, 8:], source[:, 8:])
        # A dark stripe far inside an object has no local backdrop to remove.
        source = np.full((12, 60, 3), 200, np.uint8)
        source[:, 30] = 175
        alpha = np.ones((12, 60), np.float32)
        alpha[:, :3] = 0
        alpha[:, 30] = .9
        np.testing.assert_array_equal(cutout.unmix_foreground(source, alpha)[:, 30], source[:, 30])

    def test_explicit_spill_unmixes_half_alpha_without_changing_opaque_rgb(self):
        rgb = np.array([[[200, 100, 50], [120, 110, 110], [30, 60, 90]]], dtype=np.uint8)
        alpha = np.array([[0, .5, 1]], dtype=np.float32)
        for backing in ((40, 60, 80), "#283c50"):
            with self.subTest(backing=backing):
                result = cutout.unmix_foreground(rgb, alpha, bg_rgb=backing)
                np.testing.assert_array_equal(result, [[[0, 0, 0], [200, 160, 140], [30, 60, 90]]])

    def test_automatic_spill_unmixes_confident_local_colours_with_physical_cap(self):
        for foreground, background, middle in (
            ((102, 108, 110), (90, 100, 110), (96, 104, 110)),
            ((220, 120, 140), (100, 100, 100), (184, 114, 128)),
        ):
            with self.subTest(foreground=foreground):
                rgba = np.zeros((16, 9, 3), np.uint8)
                rgba[:, :4], rgba[:, 4], rgba[:, 5:] = background, middle, foreground
                matte = np.tile([.08, .08, .08, .08, .5, .9, .9, .9, .9], (16, 1)).astype(np.float32)
                result = cutout.unmix_foreground(rgba, matte)
                np.testing.assert_array_equal(result[:, 4], np.tile(foreground, (16, 1)))
                np.testing.assert_array_equal(result[:, 5:], rgba[:, 5:])

    def test_finalize_applies_soft_matte_at_byte_scale_and_keeps_report_name(self):
        source = np.full((3, 4, 4), (20, 80, 120, 255), np.uint8)
        raw = np.full((3, 4), .5, np.float32)
        result = np.full_like(source, (30, 90, 100, 128))
        model = mock.Mock()
        model.apply.return_value = Image.fromarray(result)
        with (mock.patch("soft_matte.enabled", return_value=True),
              mock.patch("soft_matte.Matte", return_value=model) as matte,
              mock.patch("soft_matte.preview") as preview, mock.patch("soft_matte.report") as report):
            out = cutout.finalize_rgba(
                source, raw, engine="flat", despill=False, step={"edge_radius": 0},
                input_path=Path("image.png"), resolve=Path, dest=Path("fixture-output"),
            )
        matte.assert_called_once_with({}, [Path("image.png")], (4, 3), Path, Path("fixture-output"))
        index, rgb, mask = model.apply.call_args.args
        self.assertEqual((index, rgb.mode, mask.mode, mask.getpixel((0, 0))), (0, "RGB", "L", 128))
        preview.assert_called_once_with(Path("fixture-output"), model.apply.return_value, 0)
        report.assert_called_once_with(Path("fixture-output"), {"image": model})
        np.testing.assert_array_equal(out, result)

    def test_laplacian_refine_feeds_normalized_rgb_and_trimap_to_estimator(self):
        rgb = np.full((3, 3, 3), (64, 128, 192), np.uint8)
        alpha = np.array([[0, 127, 255]] * 3, np.uint8)
        folder = Path("synthetic-altvisual")
        package = mock.Mock()
        package.estimate_alpha_cf.return_value = np.array([[0., .75, 1.]] * 3)
        package.estimate_foreground_ml.return_value = np.full((3, 3, 3), [.25, .5, .75])
        with (mock.patch.dict(sys.modules, {"pymatting": package}),
              mock.patch.object(cutout, "_altvisual_lib", return_value=folder),
              mock.patch.object(sys, "path", list(sys.path)),
              mock.patch.dict(os.environ, {}),
              mock.patch("paths.runtime_path", return_value=Path("fixture-cache"))):
            result = cutout.laplacian_refine(rgb, alpha, radius=1)
            self.assertIn(str(folder), sys.path)
        decoded_rgb, guide = package.estimate_alpha_cf.call_args.args
        np.testing.assert_allclose(decoded_rgb[0, 0], np.array([64, 128, 192]) / 255)
        np.testing.assert_array_equal(guide, [[0., .5, 1.]] * 3)
        np.testing.assert_array_equal(np.asarray(result)[1], [[64, 128, 191, 0], [64, 128, 191, 191], [64, 128, 191, 255]])

    def test_cpu_extract_writes_hard_mask_pngs_and_json_from_partial_alpha(self):
        pixels = np.array([[[33, 44, 55, 0], [66, 77, 88, 127], [90, 100, 110, 128]]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            input_path, dest = root / "input.png", root / "output"
            Image.fromarray(pixels).save(input_path)
            report = cutout.extract(input_path, dest, engine="alpha", despill=False, hard_alpha=True, write_pass01=True)
            self.assertEqual(report, json.loads((dest / "cutout.json").read_text()))
            self.assertEqual((report["engine"], report["hard_alpha"], report["despill"]), ("alpha", True, "off"))
            with Image.open(dest / "mask.png") as mask:
                np.testing.assert_array_equal(np.asarray(mask), [[0, 0, 255]])
            with Image.open(dest / "cutout.png") as rgba:
                np.testing.assert_array_equal(np.asarray(rgba), [[[0, 0, 0, 0], [0, 0, 0, 0], [90, 100, 110, 255]]])
            self.assertEqual((dest / "pass-01.png").read_bytes(), (dest / "cutout.png").read_bytes())
        self.assertEqual(cutout.extract_batch([], engine="alpha"), {
            "engine": "alpha", "device": "cpu", "load_seconds": 0.0, "peak_vram_mib": 0.0, "rss_mib": 0.0,
            "items": [],
        })

    def test_cpu_cutout_preserves_gray_tones_from_16_bit_png(self):
        from capabilities.cutout.run import run

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "gray.png"
            pixels = np.full((16, 24), 4096, dtype=np.uint16)
            pixels[:, 12:] = 32768
            pixels[0, 0] = 0
            Image.fromarray(pixels).save(source, transparency=0)
            step = {"input": str(source), "engine": "alpha", "despill": False, "clean_haze": False}
            output = root / "job"
            output.mkdir()
            paths = [run(step, output, Path, None), root / "extract/cutout.png"]
            cutout.extract(source, paths[1].parent, engine="alpha", despill=False)
            for path in paths:
                with self.subTest(path=path.name), Image.open(path) as image:
                    self.assertEqual([image.getpixel(point) for point in ((0, 0), (6, 8), (18, 8))],
                                     [(0, 0, 0, 0), (16, 16, 16, 255), (128, 128, 128, 255)])

    def test_cpu_cutout_batch_works_without_unix_memory_accounting(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, {"resource": None}):
            root = Path(folder)
            source, output = root / "source.png", root / "cutout.png"
            Image.new("RGBA", (16, 16), (90, 100, 110, 128)).save(source)
            result = cutout.extract_batch([{"input": str(source), "out_cutout": str(output), "despill": False}],
                                          engine="alpha")
            self.assertIsNone(result["rss_mib"])
            self.assertEqual(len(result["items"]), 1)
            with Image.open(output) as image:
                self.assertEqual(image.getpixel((8, 8)), (90, 100, 110, 128))

    def test_neural_batch_and_worker_entry_pass_only_local_input_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            items = [{"input": "fixture.png", "hard_alpha": True, "out_mask": "fixture-mask.png"}]

            def worker(command, *, env, capture_output, text, errors):
                self.assertEqual((capture_output, text, errors), (True, True, "replace"))
                self.assertEqual(command[1:4], ["-I", cutout.__file__, "--worker-job"])
                self.assertEqual(command[5], "--worker-out")
                self.assertEqual(env["ARTPIPE_HOME"], str(root))
                self.assertEqual(env["HF_HUB_OFFLINE"], "1")
                self.assertNotIn("PYTHONPATH", env)
                job = json.loads(Path(command[4]).read_text())
                self.assertEqual(job, {
                    "engine": "ben2", "weights": str(root / "weights.safetensors"), "device": "cpu", "priority": 3,
                    "resolution": 384, "use_broker": False, "items": items,
                })
                with (mock.patch.object(sys, "argv", [command[2], *command[3:]]),
                      mock.patch.object(cutout, "_run_neural_worker_inproc", return_value={"items": [{"fixture": 1}]}) as run):
                    cutout._cli()
                run.assert_called_once_with(job)
                return subprocess.CompletedProcess(command, 0, stderr="")

            with (mock.patch.dict(os.environ, {"ARTPIPE_HOME": str(root), "PYTHONPATH": "fixture"}),
                  mock.patch.object(cutout, "_runtime_home", return_value=root),
                  mock.patch.object(cutout, "ml_python", return_value=root / "fixture-python"),
                  mock.patch.object(cutout, "find_weights", return_value=root / "weights.safetensors"),
                  mock.patch("worker_run._nice_zero_prefix", return_value=None),       # the start at low priority has its own test
                  mock.patch.object(cutout.subprocess, "run", side_effect=worker)):
                result = cutout.extract_batch(items, engine="ben2", device="cpu", priority=3,
                                              resolution=384, use_broker=False)
            self.assertEqual(result, {"items": [{"fixture": 1}]})

    def test_neural_worker_reuses_predictor_and_writes_mask_stats_under_one_lease(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "source.png"
            pixels = np.array([[[20, 80, 120, 128], [36, 48, 60, 255]]], np.uint8)
            Image.fromarray(pixels).save(image)
            predictor = mock.Mock(return_value=np.array([[.5, .75]], np.float32))
            models = mock.Mock()
            models.load_predictor.return_value = (predictor, object())
            broker = mock.Mock()
            broker.gpu.return_value = nullcontext()
            torch = mock.Mock()
            torch.cuda.is_available.return_value = True
            torch.cuda.device_count.return_value = 2
            torch.cuda.max_memory_allocated.return_value = 7 * 1024**2
            mask, report_path = root / "masks/one.png", root / "reports/one.json"
            job = {"engine": "ben2", "device": "cuda:1", "weights": str(root / "fixture.safetensors"),
                   "resolution": 384, "priority": 7, "items": [
                       {"input": str(image), "out_mask": str(mask), "out_json": str(report_path), "despill": False},
                       {"input": str(image), "hard_alpha": True},
                   ]}
            with (mock.patch.dict(sys.modules, {"torch": torch, "cutout_models": models, "broker_runner": broker}),
                  mock.patch("host_info.resolve_runtime_device", return_value=("cuda:1", 1)),
                  mock.patch("setup_settings.configured_gpu_device", return_value=None),
                  mock.patch.object(cutout, "_altvisual_lib", return_value=root / "altvisual"),
                  mock.patch.object(cutout, "_make_room") as reserve):
                result = cutout._run_neural_worker_inproc(job)
            reserve.assert_called_once_with(3600, ordinal=1)
            self.assertEqual(broker.gpu.call_count, 1)
            lease, priority, on_pending = broker.gpu.call_args.args
            self.assertEqual((priority, on_pending), (7, None))
            self.assertEqual(lease["resources"], {"vram_mib": 3600, "estimated": True})
            self.assertTrue(lease["task"].startswith("cutout:"))
            models.load_predictor.assert_called_once_with(
                "ben2", root / "fixture.safetensors", device="cuda:1", resolution=384, altvisual_lib=root / "altvisual",
            )
            self.assertEqual(predictor.call_count, 2)
            np.testing.assert_array_equal(predictor.call_args.args[0], [[[74, 104, 124], [36, 48, 60]]])
            self.assertEqual((result["device"], result["resolution"], result["peak_vram_mib"]), ("cuda:1", 384, 7.0))
            self.assertEqual(result["items"][0], json.loads(report_path.read_text()))
            self.assertEqual(result["items"][0]["despill"], "off")
            self.assertTrue(result["items"][1]["hard_alpha"])
            with Image.open(mask) as im:
                np.testing.assert_array_equal(np.asarray(im), [[128, 191]])

    def test_unmix_foreground_recovers_true_rgb_without_touching_interior(self):
        fg = np.zeros((48, 48, 4), dtype=np.uint8)
        fg[12:36, 12:36] = (40, 90, 200, 255)
        # Soft anti-aliased transition ring
        fg[10:12, 12:36] = (40, 90, 200, 128)
        fg[36:38, 12:36] = (40, 90, 200, 128)
        bg = np.full((48, 48, 3), (240, 250, 240), dtype=np.uint8)
        comp = metrics.composite_rgba(fg, bg)

        alpha_f = fg[..., 3].astype(np.float32) / 255.0
        exact_rgb = cutout.unmix_foreground(comp, alpha_f, bg_rgb=(240, 250, 240))
        auto_rgb = cutout.unmix_foreground(comp, alpha_f, bg_rgb=None)

        # Interior opaque pixels must stay byte-identical; transparent pixels must zero out.
        np.testing.assert_array_equal(exact_rgb[16:32, 16:32], fg[16:32, 16:32, :3])
        np.testing.assert_array_equal(auto_rgb[16:32, 16:32], fg[16:32, 16:32, :3])
        self.assertEqual(int(exact_rgb[0, 0].sum()), 0)
        self.assertEqual(int(auto_rgb[0, 0].sum()), 0)

        # Both exact and blur-fusion unmixing cut edge spill error dramatically vs raw composited RGB.
        raw_err = float(np.abs(comp[10:12, 14:34].astype(np.float32) - fg[10:12, 14:34, :3]).mean())
        exact_err = float(np.abs(exact_rgb[10:12, 14:34].astype(np.float32) - fg[10:12, 14:34, :3]).mean())
        auto_err = float(np.abs(auto_rgb[10:12, 14:34].astype(np.float32) - fg[10:12, 14:34, :3]).mean())
        self.assertLessEqual(exact_err, 2.0)
        self.assertLess(auto_err, raw_err * 0.35)

    def test_all_seven_metrics_and_planted_defects(self):
        fg = np.zeros((96, 96, 4), dtype=np.uint8)
        fg[20:76, 28:68] = (45, 75, 160, 255)
        # Thin 2px staff sticking out to the right
        fg[16:72, 74:76] = (60, 50, 40, 255)
        bg = backgrounds.make_background("gradient", (96, 96), fg_rgba=fg, seed_key="unit")

        clean = metrics.score_cutout(fg, fg, bg, hard_alpha=True)
        for chk in clean["checks"]:
            self.assertTrue(
                harness.score(chk)["pass"],
                f"clean ground-truth failed {chk['name']}: {chk}",
            )

        targets = (
            "alpha_mae",
            "grad_error",
            "boundary_iou",
            "subject_holes",
            "bg_islands",
            "spill_halo",
            "pixel_art_binary",
        )
        for target in targets:
            with self.subTest(target=target):
                bad = metrics.plant_defect(fg, bg, target)
                res = metrics.score_cutout(bad, fg, bg, hard_alpha=(target == "pixel_art_binary"))
                by_name = {c["name"]: harness.score(c) for c in res["checks"]}
                self.assertFalse(
                    by_name[target]["pass"],
                    f"planted {target} was not caught: {by_name[target]}",
                )

    def test_cpu_flat_and_alpha_suite_via_harness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "val"
            out = Path(tmp) / "out"
            cdir = root / "pixel/cases/sprite_a"
            cdir.mkdir(parents=True)

            sprite = np.zeros((32, 32, 4), dtype=np.uint8)
            sprite[8:24, 10:22] = (200, 60, 50, 255)
            Image.fromarray(sprite, "RGBA").save(cdir / "image.png")

            manifest = {
                "schema": "artpipe.block_cases/1",
                "set": "pixel",
                "cases": [
                    {
                        "id": "sprite_a",
                        "style": "pixel_art",
                        "subject": "object",
                        "image": "cases/sprite_a/image.png",
                        "props": {"size": [32, 32], "mode": "RGBA", "alpha": "binary"},
                        "tags": ["pixel", "alpha"],
                        "licence": "CC0-1.0",
                    }
                ],
            }
            (root / "pixel/manifest.json").write_text(json.dumps(manifest))

            with mock.patch.object(cutout, "_runtime_home", return_value=Path(tmp)):
                summary = harness.run("cutout", engines={"alpha", "flat", "cpu"}, root=root, out=out, fresh=True, suite=harness.load_suite("cutout"))

            self.assertEqual(summary["errors"], [])
            self.assertEqual(summary["overall"]["pass"], summary["overall"]["n"])
            self.assertEqual(summary["planted"]["caught"], summary["planted"]["n"])

    def test_flat_cutout_offers_enclosed_pockets_while_element_masks_exclude_them(self):
        import element_masks

        # Known-answer RGBA figure with two long hair locks curving down to touch the waist,
        # enclosing left and right background pockets between hair and torso, plus a white bodice.
        fg = np.zeros((160, 140, 4), dtype=np.uint8)
        fg[20:46, 52:88] = (235, 200, 185, 255)    # head
        fg[16:30, 32:108] = (38, 150, 165, 255)    # top hair crown
        fg[46:136, 50:90] = (55, 65, 95, 255)      # torso & skirt
        fg[56:84, 58:82] = (252, 252, 254, 255)    # bright white bodice panel (must stay opaque!)
        # Left & right long hair locks curving down and touching skirt hem at y=110..124
        fg[30:124, 28:38] = (38, 150, 165, 255)    # left hair fall
        fg[110:124, 38:50] = (38, 150, 165, 255)   # left hair tip touching skirt -> encloses pocket x=38..50, y=30..110 (960 px)
        fg[30:124, 102:112] = (38, 150, 165, 255)  # right hair fall
        fg[110:124, 90:102] = (38, 150, 165, 255)  # right hair tip touching skirt -> encloses pocket x=90..102, y=30..110 (960 px)

        bg = np.full((160, 140, 3), (226, 228, 232), dtype=np.uint8)
        comp_rgb = metrics.composite_rgba(fg, bg)

        with tempfile.TemporaryDirectory() as tmp:
            src_p = Path(tmp) / "hairlocks_flat.png"
            out_dir = Path(tmp) / "out"
            Image.fromarray(comp_rgb, "RGB").save(src_p)

            stats = cutout.extract(src_p, out_dir, engine="flat", hard_alpha=True)
            pred = np.asarray(Image.open(out_dir / "cutout.png").convert("RGBA"), dtype=np.uint8)

            # Colour alone cannot distinguish the pockets from enclosed paint.
            self.assertEqual(int(pred[70, 44, 3]), 255)
            self.assertEqual(int(pred[70, 96, 3]), 255)
            self.assertEqual(int(pred[70, 70, 3]), 255, "white bodice panel falsely punched out")
            self.assertEqual(stats["holes"], 0)
            self.assertEqual(len(stats["offers"]), 2)
            self.assertTrue((out_dir / "pockets-preview.png").is_file())

            # element_masks.figure_mask must also exclude enclosed pockets on both flat RGB and transparent RGBA.
            em_rgb = element_masks.figure_mask(comp_rgb)
            em_rgba = element_masks.figure_mask(fg)
            self.assertFalse(bool(em_rgb[70, 44]))
            self.assertFalse(bool(em_rgba[70, 44]))
            self.assertTrue(bool(em_rgb[70, 70]))
            self.assertTrue(bool(em_rgba[70, 70]))

    def test_dual_matte_selects_engines_by_ram_and_supports_band_and_zoom(self):
        # 1. Total machine RAM selection (never switches on momentary free RAM)
        hi = cutout.select_dual_engines(total_ram_gib_val=24.0)
        self.assertEqual((hi["primary"], hi["secondary"], hi["fallback"], hi["total_ram_gib"]), ("feynobg", "pixelmatte", False, 24.0))
        lo = cutout.select_dual_engines(total_ram_gib_val=10.0)
        self.assertEqual((lo["primary"], lo["secondary"], lo["fallback"], lo["total_ram_gib"]), ("feynobg", "birefnet_matting", True, 10.0))

        # 2. wide_trimap honours fractional and pixel `band`
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[30:70, 30:70] = 1.0
        t_narrow = cutout.wide_trimap(mask, band=2)
        t_wide = cutout.wide_trimap(mask, band=12)
        t_frac = cutout.wide_trimap(mask, band=0.08)
        self.assertGreater(int((t_wide == 128).sum()), int((t_narrow == 128).sum()))
        self.assertGreater(int((t_frac == 128).sum()), int((t_narrow == 128).sum()))
        with self.assertRaises(ValueError):
            cutout.wide_trimap(mask, band=0)

        # 3. dual_matte resolves disputed region via zoomed second look and passes `band`
        rgb = np.full((128, 128, 3), 180, dtype=np.uint8)
        calls = []

        def fake_runner(crops, *, engines, band, pass_name):
            calls.append((pass_name, len(crops), band, [c.shape[:2] for c in crops]))
            out1, out2 = [], []
            for c in crops:
                h, w = c.shape[:2]
                a1 = np.zeros((h, w), dtype=np.float32)
                a1[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
                if pass_name == "first":
                    a2 = a1.copy()
                    # Disputed opening hole in the middle
                    a2[50:78, 50:78] = 0.0
                else:
                    # Zoomed second look resolves opening: both agree it is open (0.0)
                    a1[:] = 0.0
                    a1[0, 0] = 1.0  # the surrounding foreground was found
                    a2 = a1.copy()
                out1.append(a1)
                out2.append(a2)
            return out1, out2

        alpha_z, info_z = cutout.dual_matte(rgb, band=6, zoom=True, runner=fake_runner, total_ram_gib=24.0)
        self.assertEqual([c[0] for c in calls], ["first", "second"])
        self.assertEqual(calls[0][2], 6)
        self.assertGreater(calls[1][3][0][0], 64)  # zoomed up >= 2x
        self.assertEqual(len(info_z["second_looks"]), 1)
        self.assertEqual(info_z["uncertain"], [])
        self.assertLess(float(alpha_z[64, 64]), 0.05)  # opening resolved to 0
        self.assertGreater(float(alpha_z[36, 36]), 0.95)  # agreed foreground kept

        # 4. zoom=False skips second look and keeps disputed area conservative
        calls.clear()
        alpha_nz, info_nz = cutout.dual_matte(rgb, band=0.05, zoom=False, runner=fake_runner, total_ram_gib=24.0)
        self.assertEqual([c[0] for c in calls], ["first"])
        self.assertEqual(info_nz["second_looks"], [])
        self.assertGreater(float(alpha_nz[64, 64]), 0.95)

        # 5. Explicit zoom={"boxes": [...]} runs second look on caller's box even when first pass agreed
        calls.clear()
        def agreed_runner(crops, *, engines, band, pass_name):
            calls.append((pass_name, [c.shape[:2] for c in crops]))
            return ([np.ones(c.shape[:2], dtype=np.float32) for c in crops],
                    [np.ones(c.shape[:2], dtype=np.float32) for c in crops])
        _, info_box = cutout.dual_matte(rgb, zoom={"boxes": [[16, 16, 64, 64]]}, runner=agreed_runner, total_ram_gib=10.0)
        self.assertEqual([c[0] for c in calls], ["first", "second"])
        self.assertTrue(info_box["engines"]["fallback"])

    def test_run_dual_batch_builds_trimap_from_primary_without_rerunning_first_matte(self):
        rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
        batch_calls = []

        def fake_extract_batch(items, *, engine, **kw):
            batch_calls.append((engine, [dict(it) for it in items], kw))
            for it in items:
                p = Path(it["out_mask"])
                p.parent.mkdir(parents=True, exist_ok=True)
                arr = np.zeros((64, 64), dtype=np.uint8)
                arr[16:48, 16:48] = 255
                Image.fromarray(arr, "L").save(p)
            return {"items": []}

        with mock.patch.object(cutout, "extract_batch", side_effect=fake_extract_batch):
            alpha, info = cutout.dual_matte(rgb, band=4, zoom=False, total_ram_gib=24.0)
        self.assertEqual([c[0] for c in batch_calls], ["feynobg", "pixelmatte"])
        self.assertNotIn("trimap", batch_calls[0][1][0])
        self.assertIn("trimap", batch_calls[1][1][0])
        self.assertEqual(alpha.shape, (64, 64))
        self.assertFalse(info["engines"]["fallback"])

    def test_dual_matte_caps_opacity_and_scopes_overlapping_zoom_to_image_edge(self):
        rgba = np.full((16, 20, 4), 180, np.uint8)
        rgba[:, 0, 3] = 0
        rgba[5, 13, 3] = 90
        scope = np.zeros((16, 20), np.float32)
        scope[:10, :10] = 0.75
        scope[:, 10:] = 0.01

        def runner(crops, *, engines, band, pass_name):
            masks = [np.full(c.shape[:2], .6 if pass_name == "first" else .2 + .15 * i, np.float32)
                     for i, c in enumerate(crops)]
            return masks, masks

        boxes = [[-5, -5, 13, 12], [4, 0, 20, 16]]
        first, _ = cutout.dual_matte(rgba, scope, zoom={"boxes": boxes}, runner=runner, keep_inputs=False)
        second, info = cutout.dual_matte(rgba, scope, zoom={"boxes": boxes[::-1]}, runner=runner, keep_inputs=False)
        np.testing.assert_array_equal(first, second)
        self.assertNotIn("a1", info)
        self.assertTrue((first[:, 0] == 0).all())
        self.assertAlmostEqual(float(first[0, 6]), .2)
        self.assertAlmostEqual(float(first[0, 11]), .6)
        self.assertAlmostEqual(float(first[5, 13]), 90 / 255)

    def test_zoom_area_resampling_keeps_fractional_coverage_of_a_thin_strand(self):
        rgb = np.zeros((8, 8, 3), np.uint8)

        def runner(crops, *, engines, band, pass_name):
            h, w = crops[0].shape[:2]
            a = np.ones((h, w), np.float32)
            if pass_name == "second":
                a[:, 4:8] = 0
                a[:, 4] = .8
            return [a], [a]

        alpha, _ = cutout.dual_matte(rgb, runner=runner, zoom={
            "boxes": [[0, 0, 8, 8]], "scale_min": 2, "scale_max": 2})
        self.assertAlmostEqual(float(alpha[4, 2]), .4)
        self.assertEqual(float(alpha[4, 3]), 0)
        self.assertEqual(float(alpha[4, 4]), 1)

    def test_dual_matte_empty_zoom_keeps_foreground_and_worker_error_is_not_retried(self):
        rgb = np.zeros((12, 12, 3), np.uint8)

        def runner(crops, *, engines, band, pass_name):
            mats = [np.full(c.shape[:2], 240 if pass_name == "first" else 0, np.uint8) for c in crops]
            return mats, [np.zeros_like(m) for m in mats]

        alpha, info = cutout.dual_matte(rgb, zoom={"boxes": [[0, 0, 12, 12]]}, runner=runner)
        self.assertEqual(info["empty_looks"], ["secondary"])
        self.assertEqual(info["unresolved_px"], 144)
        self.assertGreater(float(alpha[2, 2]), .9)
        bad = mock.Mock(side_effect=TypeError("inside the runner"))
        with self.assertRaisesRegex(TypeError, "inside the runner"):
            cutout.dual_matte(rgb, runner=bad)
        bad.assert_called_once()


if __name__ == "__main__":
    unittest.main()

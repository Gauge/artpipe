"""Unit tests for shared checks/colour.py and the unified CPU recolour block."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import acceptance  # noqa: E402
from capabilities.modsprite import run as modsprite_run  # noqa: E402
from capabilities.recolour import plan as rec_plan  # noqa: E402
from capabilities.recolour import run as rec_run  # noqa: E402
from checks import colour  # noqa: E402
import pixel_edits  # noqa: E402
import pixelize  # noqa: E402
import recolour  # noqa: E402
import registry  # noqa: E402


class SharedColourModuleTests(unittest.TestCase):
    def test_uint8_low_bytes_are_not_misread_as_unit_floats(self):
        # Regression: uint8 [1, 1, 1] is near-black, never unit white [1.0, 1.0, 1.0].
        dark = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.uint8)
        lab = colour.srgb_to_lab(dark)
        self.assertAlmostEqual(float(lab[0, 0]), 0.0, places=4)
        self.assertLess(float(lab[1, 0]), 1.0)
        unit_white = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)
        self.assertAlmostEqual(float(colour.srgb_to_lab(unit_white)[0, 0]), 100.0, places=3)

    def test_oklab_and_oklch_roundtrip_exact(self):
        rng = np.random.default_rng(7)
        samples = rng.integers(0, 256, size=(512, 3), dtype=np.uint8)
        ok = colour.srgb_to_oklab(samples)
        self.assertTrue(np.array_equal(colour.oklab_to_srgb(ok), samples))
        lch = colour.oklab_to_oklch(ok)
        self.assertTrue(np.allclose(colour.oklch_to_oklab(lch), ok, atol=1e-12))

    def test_lab_lch_and_ciede2000_parametric_weights(self):
        rng = np.random.default_rng(11)
        samples = rng.integers(0, 256, size=(256, 3), dtype=np.uint8)
        lab = colour.srgb_to_lab(samples)
        back = colour.lab_to_srgb(lab)
        self.assertLessEqual(int(np.abs(back.astype(int) - samples.astype(int)).max()), 1)
        self.assertTrue(np.allclose(colour.lch_to_lab(colour.lab_to_lch(lab)), lab, atol=1e-11))
        # Sharma et al. (2005) reference pair 1 and parametric kL=2 check.
        p1, p2 = [50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]
        self.assertAlmostEqual(float(colour.delta_e(p1, p2)), 2.0425, places=3)
        self.assertLess(float(colour.delta_e([40.0, 10.0, 10.0], [60.0, 10.0, 10.0], kL=2.0)),
                        float(colour.delta_e([40.0, 10.0, 10.0], [60.0, 10.0, 10.0], kL=1.0)))

    def test_premultiply_and_unpremultiply_linear_zeroes_transparent_rgb(self):
        rgba = np.array(
            [[[200, 100, 50, 0], [200, 100, 50, 255], [180, 90, 40, 128]]],
            dtype=np.uint8,
        )
        pm, a = colour.premultiply_linear(rgba)
        self.assertTrue(np.all(pm[0, 0] == 0.0))
        restored = colour.unpremultiply_linear(pm, a)
        self.assertTrue(np.array_equal(restored[0, 0], [0, 0, 0, 0]))
        self.assertTrue(np.array_equal(restored[0, 1], [200, 100, 50, 255]))
        self.assertLessEqual(int(np.abs(restored[0, 2].astype(int) - rgba[0, 2].astype(int)).max()), 1)


class RecolourBlockTests(unittest.TestCase):
    def test_leftover_reports_enclosed_old_colour_with_zero_outside_drift(self):
        src = np.full((32, 32, 4), [30, 43, 80, 255], dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[4:28, 4:28] = 255
        mask[10:14, 9:15] = 0
        _, report = recolour.recolour_array(src, mode="map", color="#b52f41", mask=mask, edge_unmix=False)
        self.assertEqual(report["outside_changed"], 0)
        self.assertEqual(report["leftover_share"], round(24 / (24 * 24), 6))
        self.assertEqual(report["largest_leftover_patch"], {"pixels": 24, "box": [9, 10, 15, 14]})
        mask[10:14, 9:15] = 255
        _, clean = recolour.recolour_array(src, mode="map", color="#b52f41", mask=mask, edge_unmix=False)
        self.assertEqual(clean["leftover_share"], 0)
        self.assertIsNone(clean["largest_leftover_patch"])
        protect = np.zeros_like(mask)
        protect[10:14, 9:15] = 255
        out, protected = recolour.recolour_array(src, mode="map", color="#b52f41", mask=mask,
                                                  protect_mask=protect, edge_unmix=False)
        np.testing.assert_array_equal(out[protect > 0], src[protect > 0])
        self.assertEqual(protected["leftover_share"], 0)

    def _shaded_gradient_rgba(self, h=48, w=64):
        yy = np.linspace(0.15, 0.9, h)[:, None]
        xx = np.linspace(0.0, 1.0, w)[None, :]
        r = np.clip((0.75 * yy + 0.15 * xx) * 255, 0, 255).astype(np.uint8)
        g = np.clip((0.25 * yy + 0.10 * (1 - xx)) * 255, 0, 255).astype(np.uint8)
        b = np.clip((0.20 * yy + 0.02 * xx) * 255, 0, 255).astype(np.uint8)
        a = np.full((h, w), 255, dtype=np.uint8)
        a[:, -6:] = np.linspace(220, 0, 6).astype(np.uint8)[None, :]
        return np.stack([r, g, b, a], axis=-1)

    def test_planted_lab_shift_roundtrip_and_mask_isolation(self):
        src = self._shaded_gradient_rgba()
        mask = np.zeros(src.shape[:2], dtype=np.uint8)
        mask[8:40, 10:54] = 255
        shifted, rep1 = recolour.recolour_array(
            src, mode="shift", mask=mask, shift=[5.0, -18.0, -12.0], space="lab", edge_unmix=False
        )
        self.assertEqual(rep1["outside_changed"], 0)
        self.assertEqual(rep1["alpha_changed"], 0)
        recovered, rep2 = recolour.recolour_array(
            shifted, mode="shift", mask=mask, shift=[-5.0, 18.0, 12.0], space="lab", edge_unmix=False
        )
        self.assertEqual(rep2["outside_changed"], 0)
        sel = mask > 0
        de = colour.delta_e(colour.srgb_to_lab(src[sel, :3]), colour.srgb_to_lab(recovered[sel, :3]))
        self.assertLessEqual(float(de.mean()), 1.0)
        self.assertLessEqual(float(np.percentile(de, 95)), 2.5)

    def test_hue_shift_keeps_achromatic_greys_neutral(self):
        greys = np.array(
            [[[0, 0, 0, 255], [64, 64, 64, 255], [128, 128, 128, 255], [255, 255, 255, 255], [210, 60, 50, 255]]],
            dtype=np.uint8,
        )
        for sp in ("lab", "oklab"):
            out, _ = recolour.recolour_array(greys, mode="shift", hue=135.0, space=sp)
            for idx in range(4):
                px = out[0, idx, :3].astype(int)
                self.assertLessEqual(max(px) - min(px), 1, f"achromatic grey drifted in {sp}: {px}")
            # Chromatic pixel moved strongly.
            self.assertGreater(
                float(colour.delta_e(colour.srgb_to_lab(greys[0, 4, :3]), colour.srgb_to_lab(out[0, 4, :3]))),
                25.0,
            )

    def test_map_preserves_shading_luminance_correlation(self):
        src = self._shaded_gradient_rgba()
        mask = np.zeros(src.shape[:2], dtype=np.uint8)
        mask[4:44, 6:56] = 255
        out, rep = recolour.recolour_array(
            src,
            mode="map",
            mask=mask,
            palette=["#2060c8", "#30a870"],
            keep_shading=True,
            space="oklab",
            edge_unmix=False,
        )
        self.assertEqual(rep["outside_changed"], 0)
        self.assertEqual(rep["alpha_changed"], 0)
        self.assertGreaterEqual(rep["shading_correlation"], 0.995)

    def test_source_to_target_palette_cluster_shift_keeps_shading(self):
        src = self._shaded_gradient_rgba()
        out, rep = recolour.recolour_array(
            src,
            mode="map",
            source_palette=["#903028"],
            palette=["#286898"],
            keep_shading=True,
            space="lab",
        )
        self.assertGreaterEqual(rep["shading_correlation"], 0.98)
        med_lab = np.median(colour.srgb_to_lab(out[:, :50, :3]).reshape(-1, 3), axis=0)
        self.assertLess(med_lab[2], 0.0)  # Shifted to blue (-b*).

    def test_lock_dither_modes_have_zero_out_of_palette_pixels(self):
        src = self._shaded_gradient_rgba(40, 60)
        mask = np.zeros(src.shape[:2], dtype=np.uint8)
        mask[5:35, 5:58] = 255
        pal = ["#10141c", "#3b2832", "#7a3b42", "#c46252", "#eb9c6b", "#f7e2a8"]
        pal_set = {colour.hex_to_rgb(c) for c in pal}

        errs = {}
        for dither in ("none", "ordered", "floyd_steinberg"):
            out, rep = recolour.recolour_array(src, mode="lock", mask=mask, palette=pal, dither=dither)
            self.assertEqual(rep["out_of_palette_pixels"], 0)
            self.assertEqual(rep["outside_changed"], 0)
            self.assertEqual(rep["alpha_changed"], 0)
            active = (mask > 0) & (out[:, :, 3] > 0)
            used = {tuple(int(v) for v in row) for row in np.unique(out[active, :3], axis=0)}
            self.assertTrue(used <= pal_set, f"{dither} produced non-palette colours {used - pal_set}")
            # Measure low-frequency block-averaged linear error on the interior gradient.
            src_lin = colour.srgb_to_linear(src[8:32, 8:48, :3], scale="byte").reshape(6, 4, 10, 4, 3).mean((1, 3))
            out_lin = colour.srgb_to_linear(out[8:32, 8:48, :3], scale="byte").reshape(6, 4, 10, 4, 3).mean((1, 3))
            errs[dither] = float(np.abs(src_lin - out_lin).mean())

        self.assertLess(errs["ordered"], errs["none"])
        self.assertLess(errs["floyd_steinberg"], errs["none"])

    def test_ordered_dither_does_not_stipple_exact_palette_flats(self):
        pal = ["#1a1c2c", "#5d275d", "#b13e53", "#ef7d57"]
        flat = np.zeros((24, 24, 4), dtype=np.uint8)
        flat[:, :12] = (*colour.hex_to_rgb(pal[1]), 255)
        flat[:, 12:] = (*colour.hex_to_rgb(pal[2]), 255)
        out, rep = recolour.recolour_array(flat, mode="lock", palette=pal, dither="ordered")
        self.assertEqual(rep["out_of_palette_pixels"], 0)
        self.assertTrue(np.array_equal(out, flat))

    def test_anti_aliased_edge_unmix_reduces_boundary_halo(self):
        # High-res red disc composited over green background, downsampled 4x for genuine linear AA edge.
        hi_bg = np.full((192, 192, 3), (36, 168, 64), dtype=np.uint8)
        hi_mask = Image.new("L", (192, 192), 0)
        ImageDraw.Draw(hi_mask).ellipse((36, 36, 156, 156), fill=255)
        aa_alpha = np.asarray(hi_mask.resize((48, 48), Image.Resampling.BOX), dtype=np.float64) / 255.0
        red_lin = colour.srgb_to_linear(np.array([216, 40, 44], dtype=np.uint8), scale="byte")
        blue_lin = colour.srgb_to_linear(np.array([42, 88, 218], dtype=np.uint8), scale="byte")
        bg_lin = colour.srgb_to_linear(hi_bg[:48, :48], scale="byte")

        src_rgb = colour.linear_to_srgb(aa_alpha[..., None] * red_lin + (1.0 - aa_alpha[..., None]) * bg_lin)
        truth_rgb = colour.linear_to_srgb(aa_alpha[..., None] * blue_lin + (1.0 - aa_alpha[..., None]) * bg_lin)
        src_rgba = np.dstack([src_rgb, np.full((48, 48), 255, dtype=np.uint8)])

        # Hard binary mask includes the inner AA transition pixels (alpha >= 0.30).
        hard_mask = np.where(aa_alpha >= 0.30, 255, 0).astype(np.uint8)
        d_shift = (colour.srgb_to_lab(np.array([[42, 88, 218]], np.uint8))[0]
                   - colour.srgb_to_lab(np.array([[216, 40, 44]], np.uint8))[0]).tolist()

        naive, _ = recolour.recolour_array(src_rgba, mode="shift", mask=hard_mask, shift=d_shift, edge_unmix=False)
        unmixed, rep = recolour.recolour_array(src_rgba, mode="shift", mask=hard_mask, shift=d_shift, edge_unmix=True)
        self.assertEqual(rep["outside_changed"], 0)

        aa_ring = (hard_mask == 255) & (aa_alpha < 0.92)
        de_naive = colour.delta_e(colour.srgb_to_lab(naive[aa_ring, :3]), colour.srgb_to_lab(truth_rgb[aa_ring]))
        de_unmixed = colour.delta_e(colour.srgb_to_lab(unmixed[aa_ring, :3]), colour.srgb_to_lab(truth_rgb[aa_ring]))
        self.assertLess(float(de_unmixed.mean()), float(de_naive.mean()) * 0.45)
        self.assertLess(float(de_unmixed.mean()), 4.5)

    def test_colour_key_transfer_fills_closed_regions_and_keeps_ink(self):
        # Two closed boxes on white paper; key paints left red, right blue.
        line = np.full((48, 64, 4), (255, 255, 255, 255), dtype=np.uint8)
        line[6:42, [6, 30, 34, 58], :3] = (15, 15, 20)
        line[[6, 41], 6:31, :3] = (15, 15, 20)
        line[[6, 41], 34:59, :3] = (15, 15, 20)
        ink_mask = line[:, :, 0] < 30

        key = line.copy()
        key[18:26, 15:22, :3] = (210, 55, 45)
        key[18:26, 43:50, :3] = (40, 165, 155)

        out, rep = recolour.recolour_array(line, mode="key", key_rgba=key)
        self.assertEqual(rep["filled_regions"], 2)
        self.assertEqual(rep["holes"], 0)
        self.assertTrue(np.array_equal(out[ink_mask, :3], line[ink_mask, :3]))
        self.assertTrue(np.array_equal(out[12, 12, :3], [210, 55, 45]))
        self.assertTrue(np.array_equal(out[12, 46, :3], [40, 165, 155]))
        self.assertTrue(np.array_equal(out[2, 2, :3], [255, 255, 255]))

    def test_capability_plugin_end_to_end_including_indexed_png(self):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            src = self._shaded_gradient_rgba(32, 32)
            Image.fromarray(src, "RGBA").save(folder / "in.png")

            step = registry.normalize(
                {
                    "kind": "recolour",
                    "id": "lock1",
                    "seed": 19,
                    "input": "in.png",
                    "mode": "lock",
                    "palette": ["#181820", "#583848", "#b85850", "#f0c888"],
                    "dither": "ordered",
                    "alpha_threshold": 128,
                    "defringe": True,
                    "indexed": True,
                    "max_out_of_palette": 0,
                }
            )
            rec_plan.validate(step)
            self.assertIn("indexed.png", registry.outputs(step))

            dest = folder / "out"
            dest.mkdir()
            out_path = rec_run.run(step, dest, lambda p: folder / p, None)
            self.assertTrue(out_path.is_file())
            self.assertTrue((dest / "indexed.png").is_file())
            self.assertTrue((dest / "palette.json").is_file())

            with Image.open(dest / "indexed.png") as idx_im, Image.open(out_path) as rgba_im:
                self.assertEqual(idx_im.mode, "P")
                self.assertTrue(np.array_equal(np.asarray(idx_im.convert("RGBA")), np.asarray(rgba_im)))

            acceptance.Gates({"max_out_of_palette": 0}, {}).measure(
                registry.PLUGINS["recolour"], rec_run, out_path
            )
            companion = rec_run.asset(step, out_path, {"ok": True})
            self.assertEqual(companion["pages"][0]["size"], [32, 32])
            self.assertIn("indexed", companion["attachments"])
        self.assertLess(time.perf_counter() - t0, 5.0)

    def test_consolidated_callers_match_reference_implementations(self):
        rng = np.random.default_rng(42)
        px = rng.integers(0, 256, size=(256, 3), dtype=np.uint8)
        self.assertTrue(np.array_equal(
            pixel_edits._shift(px, [10.0, -15.0, 20.0]),
            recolour.shift_colours(px, shift=[10.0, -15.0, 20.0], space="lab"),
        ))
        item = {"palette": ["#336699", "#cc4422"], "preserve_luminance": True}
        self.assertTrue(np.array_equal(
            pixel_edits._colors(px, item),
            recolour.map_colours(px, item["palette"], keep_shading=True, legacy_srgb_compat=True),
        ))
        rgba = rng.integers(0, 256, size=(16, 16, 4), dtype=np.uint8)
        rgba[:, :, 3] = 255
        pal = pixelize.kmeans_oklab_palette(rgba[:, :, :3], 6, seed=11)
        self.assertTrue(np.array_equal(pal, recolour.fit_palette(rgba[:, :, :3], 6, seed=11, accents=True)))
        self.assertTrue(np.array_equal(
            pixelize.quantize_oklab(rgba, pal),
            recolour.lock_palette(rgba, pal, require_opaque_only=True),
        ))
        im_rgb = Image.fromarray(rgba[:, :, :3], "RGB")
        self.assertTrue(np.array_equal(
            np.asarray(ImageOps.colorize(im_rgb.convert("L"), "black", "white", mid="#557799")),
            np.asarray(recolour.tint_image(im_rgb, "#557799")),
        ))
        # On a flat part the mod sprite tint is the plain mask tint. It also keeps folds, see test_modsprite.
        im_rgba = Image.new("RGBA", (16, 16), (120, 90, 60, 255))
        wmask = Image.fromarray(rng.integers(0, 80, size=(16, 16, 3), dtype=np.uint8), "RGB")
        cols = [(200, 40, 40), (40, 180, 60)]
        self.assertTrue(np.array_equal(
            np.asarray(modsprite_run.tint(im_rgba, wmask, cols)),
            np.asarray(recolour.apply_tint_mask(im_rgba, wmask, cols, keep_shading=False)),
        ))

    def test_five_case_bench_subset_via_shared_harness(self):
        import importlib.util

        sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))
        import harness

        bc_path = ROOT / "eval/artpipe/blocks/recolour/build_cases.py"
        spec = importlib.util.spec_from_file_location("recolour_build_cases", bc_path)
        build_cases = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build_cases)

        with tempfile.TemporaryDirectory() as td:
            val_dir = Path(td) / "validation"
            out_dir = Path(td) / "bench_out"
            build_cases.build_all(val_dir)
            # Pick a 5-case subset covering shift, map, lock, key and planted checks.
            summary = harness.run(
                "recolour",
                root=val_dir,
                out=out_dir,
                filters=harness.parse_filters(
                    "id=gradient_smooth_2d|achromatic_ramp_with_accent|skin_tones_fitzpatrick|hard_mask_aa_emblem|icon_three_panels"
                ),
            )
            self.assertTrue(summary["decision"]["pass"], summary["decision"].get("reasons"))
            self.assertEqual(summary["overall"]["pass"], summary["overall"]["n"])
            self.assertEqual(summary["planted"]["caught"], summary["planted"]["n"])
            self.assertGreaterEqual(summary["overall"]["n"], 8)
            self.assertGreaterEqual(summary["planted"]["n"], 24)
            self.assertEqual(summary["errors"], [])

    def test_tiny_and_degenerate_fit_palette_and_soft_mask_shift_roundtrip(self):
        # 1. Empty pixel array, 1x1 empty-mask quantise, fewer unique colours/pixels than k, and all-transparent inputs never raise!
        empty_pal = recolour.fit_palette(np.zeros((0, 3), dtype=np.uint8), 12)
        self.assertEqual(empty_pal.shape, (0, 3))

        px_1x1 = np.array([[[224, 241, 255, 255]]], dtype=np.uint8)
        zero_mask = np.zeros((1, 1), dtype=np.uint8)
        for dith in ("none", "ordered", "floyd_steinberg"):
            out_z, rep_z = recolour.recolour_array(px_1x1, mode="quantise", mask=zero_mask, colors=12, dither=dith, space="lab")
            self.assertTrue(np.array_equal(out_z, px_1x1))
            self.assertEqual(rep_z["out_of_palette_pixels"], 0)
            self.assertEqual(rep_z["palette"], [])

            out_1, rep_1 = recolour.recolour_array(px_1x1, mode="quantise", colors=12, dither=dith, space="oklab")
            self.assertTrue(np.array_equal(out_1, px_1x1))
            self.assertEqual(rep_1["palette"], ["#e0f1ff"])

        all_trans = np.zeros((3, 3, 4), dtype=np.uint8)
        out_t, rep_t = recolour.recolour_array(all_trans, mode="quantise", colors=8, dither="floyd_steinberg")
        self.assertTrue(np.array_equal(out_t, all_trans))
        self.assertEqual(rep_t["out_of_palette_pixels"], 0)

        # 2. Perceptual soft-feathered mask shift inverts cleanly within 8-bit quantization (< 0.5 dE00).
        tiny_3 = np.array([[[180, 239, 255, 255], [180, 238, 255, 255], [181, 238, 255, 255]]], dtype=np.uint8)
        soft_m = np.array([[0, 170, 156]], dtype=np.uint8)
        fwd, _ = recolour.recolour_array(tiny_3, mode="shift", mask=soft_m, hue=-28.0, chroma_scale=0.78, space="oklab", edge_unmix=False)
        rec, _ = recolour.recolour_array(fwd, mode="shift", mask=soft_m, hue=28.0, chroma_scale=1.0 / 0.78, space="oklab", edge_unmix=False)
        self.assertTrue(np.array_equal(rec[0, 0], tiny_3[0, 0]))
        de_soft = colour.delta_e(colour.srgb_to_lab(tiny_3[0, 1:, :3]), colour.srgb_to_lab(rec[0, 1:, :3]))
        self.assertLess(float(de_soft.mean()), 0.5)

        # 3. Pure lightness shift on near-neutral warm paper (0 < C <= achromatic_eps) preserves subtle chroma instead of zeroing it.
        warm_paper = np.array([[[245, 244, 242, 255]]], dtype=np.uint8)
        c_before = float(colour.lab_to_lch(colour.srgb_to_lab(warm_paper[:, :, :3]))[0, 0, 1])
        lit, _ = recolour.recolour_array(warm_paper, mode="shift", lightness=-4.0, space="lab")
        c_after = float(colour.lab_to_lch(colour.srgb_to_lab(lit[:, :, :3]))[0, 0, 1])
        self.assertGreater(c_before, 0.3)
        self.assertAlmostEqual(c_after, c_before, delta=0.6)


    def test_lightness_means_the_same_step_in_both_spaces(self):
        ramp = np.dstack([np.tile(np.arange(40, 216, dtype=np.uint8), (8, 1))] * 3)
        for step in (-3.0, 10.0):
            shown = {space: recolour.recolour_array(ramp, mode="shift", lightness=step, space=space)[0][..., :3].astype(float).mean()
                     for space in ("lab", "oklab")}
            with self.subTest(step=step):
                self.assertAlmostEqual(shown["oklab"], shown["lab"], delta=6)
                self.assertGreater((shown["oklab"] - ramp.mean()) * step, 0)


class RecolourPlanTests(unittest.TestCase):
    def test_oklab_refuses_shift_and_chroma_in_steps_of_lab(self):
        for step in ({"shift": [-3, 0, 0]}, {"chroma": 12}):
            with self.subTest(step=step):
                self.assertIsNone(rec_plan.validate({"space": "lab", **step}))
                with self.assertRaisesRegex(ValueError, "count from -1 to 1"):
                    rec_plan.validate({"space": "oklab", **step})
        self.assertIsNone(rec_plan.validate({"space": "oklab", "lightness": -30, "chroma": .05}))

    def test_shift_requires_perceptual_space_and_three_bounded_numbers(self):
        for step in ({"hue": 5}, {"space": "lab", "shift": [-200, 0, 200.0]}, {"space": "oklab", "shift": [0, .5, -1]}):
            with self.subTest(step=step):
                self.assertIsNone(rec_plan.validate(step))
        with self.assertRaisesRegex(ValueError, "requires perceptual space"):
            rec_plan.validate({"space": "srgb"})
        msg = "shift must be a 3-number"
        for shift in ((1, 2, 3), [1, 2, 3, 4], [1, 2], [0, 0, 200.1], [False, 0, 1], ["2", 0, 1]):
            with self.subTest(shift=shift), self.assertRaisesRegex(ValueError, msg):
                rec_plan.validate({"mode": "shift", "space": "lab", "shift": shift})

    def test_map_requires_a_source_and_validates_color_and_palette_labels(self):
        base = {"mode": "map", "space": "srgb"}
        color = "#d12561"
        for options in ({"color": color}, {"palette": [color]}, {"tint": color}, {"match_image": "reference.png"},
                        {"match_image": "reference.png", "match_mask": "mask.png"}, {"color": color, "tint": color}):
            with self.subTest(options=options):
                self.assertIsNone(rec_plan.validate({**base, **options}))
        invalid = (
            ({}, "map mode requires color, palette, tint or match_image"),
            ({"color": color, "palette": [color]}, "supply either color or palette, not both"),
            ({"color": "red"}, "^color "),
            ({"palette": ["red"]}, "^palette "),
            ({"tint": "red"}, "^tint "),
            ({"color": color, "match_mask": "mask.png"}, "match_mask requires match_image"),
            ({"palette": [color], "source_palette": ["red"]}, "^source_palette "),
            ({"palette": [color], "source_palette": [color] * 2}, "source_palette must have the same length"),
        )
        for options, message in invalid:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                rec_plan.validate({**base, **options})

    def test_palette_map_caps_palette_and_weight_mask_channels(self):
        palette = [f"#{i:06x}" for i in range(257)]
        base = {"mode": "map", "palette": palette[:256]}
        self.assertIsNone(rec_plan.validate({**base, "source_palette": palette[:256]}))
        with self.assertRaisesRegex(ValueError, "1 to 256 #rrggbb colors in source_palette"):
            rec_plan.validate({**base, "source_palette": palette})
        self.assertIsNone(rec_plan.validate({**base, "palette": palette[:3], "weights_mask": "mix.png"}))
        with self.assertRaisesRegex(ValueError, "weights_mask supports 1 to 3"):
            rec_plan.validate({**base, "palette": palette[:4], "weights_mask": "mix.png"})

    def test_lock_and_quantise_validate_palette_cardinality_and_exclusivity(self):
        palette = [f"#{i:06x}" for i in range(1025)]
        lock = {"mode": "lock"}
        quantise = {"mode": "quantise"}
        valid = [(lock, {"color": palette[-1]}), (lock, {"palette": palette[:1024]}), (lock, {"colors": 1024}),
                 (quantise, {"colors": 1024}), (lock, {"palette": palette[:255], "indexed": True}),
                 (quantise, {"colors": 255, "indexed": True})]
        for mode, fields in valid:
            with self.subTest(mode=mode, fields=list(fields)):
                self.assertIsNone(rec_plan.validate({**mode, **fields}))
        invalid = (
            (lock, {}, "lock mode requires palette, color or colors"),
            (lock, {"color": "none"}, "^color "),
            (lock, {"palette": ["none"]}, "^palette "),
            (lock, {"color": palette[0], "palette": palette[:1]}, "supply either color or palette, not both"),
            (lock, {"palette": palette}, "1 to 1024 #rrggbb colors in palette"),
            (lock, {"palette": palette[:256], "indexed": True}, "255 opaque palette colours plus 1 transparent slot"),
            (lock, {"colors": 256, "indexed": True}, "at most 255 opaque colours$"),
            (quantise, {}, "requires colors"),
            (quantise, {"color": palette[0], "colors": 8}, "quantise mode fits N colours"),
            (quantise, {"palette": palette[:2], "colors": 8}, "quantise mode fits N colours"),
            (quantise, {"colors": 256, "indexed": True}, "at most 255 opaque colours$"),
        )
        for mode, fields, message in invalid:
            with self.subTest(mode=mode, fields=list(fields)), self.assertRaisesRegex(ValueError, message):
                rec_plan.validate({**mode, **fields})

    def test_key_requires_complete_pair_or_single_input_and_rgb_paper(self):
        key = {"mode": "key", "key": "key.png"}
        pair = {"key_ink": "ink.png", "key_paint": "paint.png"}
        self.assertIsNone(rec_plan.validate(key))
        self.assertIsNone(rec_plan.validate({"mode": "key", **pair, "paper": [0, 21, 255]}))
        for config, msg in (({}, "key mode requires either key or both"),
                            ({"key_ink": "ink.png"}, "supply key_ink and key_paint together"),
                            ({"key_paint": "paint.png"}, "supply key_ink and key_paint together"),
                            ({**pair, "key": "key.png"}, "use either key or")):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, msg):
                rec_plan.validate({"mode": "key", **config})
        for paper in ((0, 1, 255), [255, 255], [255] * 4, [1, 15, 256], [-1, 1, 2], [0, True, 255]):
            with self.subTest(paper=paper), self.assertRaisesRegex(ValueError, "paper expects three RGB byte"):
                rec_plan.validate({**key, "paper": paper})

    def test_key_extraction_respects_gap_and_threshold_order(self):
        fields = {"mode": "key", "key": "key.png"}
        for config in ({"ink_min": 1}, {"ink_min": 255, "paper_tolerance": 0, "gap_px": 0},
                       {"ink_min": 85, "paper_tolerance": 84, "gap_px": 64}):
            with self.subTest(config=config):
                self.assertIsNone(rec_plan.validate({**fields, "extract": config}))
        invalid = [
            [1, 2, 3], {}, {"ink_min": 1, "unknown": 0}, {"ink_min": 2, "paper_tolerance": 2},
            {"ink_min": 256}, {"ink_min": 8, "paper_tolerance": -1}, {"ink_min": 8, "gap_px": -1},
            {"ink_min": 8, "gap_px": 65}, {"ink_min": 8, "gap_px": True}, {"ink_min": 8.5},
        ]
        for config in invalid:
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "extract needs 0 <= paper_tolerance"):
                rec_plan.validate({**fields, "extract": config})

    def test_artifact_descriptor_names_types_and_delivery(self):
        indexed = {"indexed.png": {"type": "image", "deliver": True}}
        painted = {"ids.png": {"type": "image", "deliver": True},
                   "holes.png": {"type": "image", "deliver": True},
                   "paint.json": {"type": "metadata", "deliver": True}}
        self.assertEqual(rec_plan.outputs({"mode": "map"}), {})
        self.assertEqual(rec_plan.outputs({"mode": "lock", "indexed": True}), indexed)
        self.assertEqual(rec_plan.outputs({"mode": "key"}), painted)
        self.assertEqual(rec_plan.outputs({"mode": "key", "indexed": True}), {**indexed, **painted})


class RecolourRuntimeTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        self.save("source.png", [[[30, 60, 90], [60, 50, 20], [90, 50, 60]],
                                 [[65, 40, 34], [105, 65, 45], [90, 50, 60]]])
        self.step = {"input": "source.png", "mode": "shift"}

    def save(self, name, data):
        Image.fromarray(np.asarray(data, dtype=np.uint8)).save(self.dest / name)

    def invoke(self, **changes):
        return rec_run.run(dict(self.step, **changes), self.dest, lambda name: self.dest / name, None)

    def test_runtime_loads_masks_and_forwards_explicit_options(self):
        self.save("mask.png", np.repeat(np.array([[255, 128, 0], [60, 70, 80]])[..., None], 3, axis=2))
        self.save("protect.png", [[0, 127, 255], [255, 0, 128]])
        self.save("weights.png", [[10, 20, 30], [40, 50, 60]])
        self.save("key.png", np.full((2, 3, 3), 245))
        options = {
            "space": "lab", "keep_shading": False, "edge_unmix": False, "shift": [2, 3, 4], "hue": 13,
            "chroma": 7, "chroma_scale": .7, "lightness": -4, "protect_dark_lines": True, "color": "#224466",
            "palette": ["#224466", "#ffaa99"], "source_palette": ["#102233", "#995555"], "colors": 2,
            "dither": "ordered", "alpha_threshold": 30, "defringe": True, "seed": 7, "tint": "#224466",
            "paper": [240, 231, 225], "paper_tolerance": 8, "align": "none", "min_overlap": .45,
        }
        rgba = np.full((2, 3, 4), (15, 20, 25, 128), dtype=np.uint8)
        report = {"size": [3, 2], "palette": options["palette"]}
        indexed_result = {"palette_entries": 2}
        with (patch.object(recolour, "recolour_array", return_value=(rgba, report)) as core,
              patch.object(recolour, "export_indexed_png", return_value=indexed_result) as indexed):
            output = self.invoke(**options, mask="mask.png", protect="protect.png", weights_mask="weights.png", key="key.png",
                                 extract={"threshold": .8}, indexed=True)
        source, = core.call_args.args
        inputs = core.call_args.kwargs
        np.testing.assert_array_equal(source[0, 0], [30, 60, 90, 255])
        np.testing.assert_array_equal(inputs["mask"], [[255, 128, 0], [60, 70, 80]])
        np.testing.assert_array_equal(inputs["protect_mask"], [[0, 127, 255], [255, 0, 128]])
        self.assertEqual({key: inputs[key] for key in options}, options)
        self.assertEqual(inputs["extract_config"], {"threshold": .8})
        self.assertIsNone(inputs["key_ink_rgba"])
        np.testing.assert_array_equal(inputs["key_rgba"][0, 1], [245, 245, 245, 255])
        self.assertEqual(inputs["weights_mask"].mode, "RGB")
        self.assertEqual(inputs["weights_mask"].getpixel((2, 1)), (60, 0, 0))
        indexed.assert_called_once_with(self.dest / "indexed.png", rgba, palette_rgb=options["palette"])
        self.assertEqual(output, self.dest / "recoloured.png")
        with Image.open(output) as image:
            np.testing.assert_array_equal(np.asarray(image), rgba)
        report_path = self.dest / "palette.json"
        self.assertEqual(report_path.read_text(), json.dumps({"size": [3, 2], "palette": options["palette"],
                                                             "indexed": indexed_result}, indent=2) + "\n")

    def test_runtime_defaults_and_distinct_weight_image_modes(self):
        rgba = np.zeros((2, 3, 4), dtype=np.uint8)
        binary = self.dest / "binary.png"
        Image.new("1", (3, 2), 1).save(binary)
        self.save("channels.png", np.full((2, 3, 4), (20, 50, 70, 170)))
        with patch.object(recolour, "recolour_array", return_value=(rgba, {})) as core:
            for source, expected in (("binary.png", (255, 0, 0)), ("channels.png", (20, 50, 70))):
                with self.subTest(source=source):
                    self.invoke(weights_mask=source)
                    kwargs = core.call_args.kwargs
                    defaults = {"keep_shading": True, "edge_unmix": True, "hue": 0., "chroma": 0., "chroma_scale": 1.,
                                "lightness": 0., "dither": "none", "seed": 42, "paper": [255, 255, 255], "defringe": False,
                                "paper_tolerance": 16, "align": "bounds", "min_overlap": 0.0}
                    self.assertEqual({key: kwargs[key] for key in defaults}, defaults)
                    self.assertEqual(kwargs["weights_mask"].mode, "RGB")
                    self.assertEqual(kwargs["weights_mask"].getpixel((1, 1)), expected)
            self.invoke(key_ink="source.png")
            self.assertIsNone(core.call_args.kwargs["key_ink_rgba"])
            self.invoke(key_ink="source.png", key_paint="source.png")
            np.testing.assert_array_equal(core.call_args.kwargs["key_ink_rgba"][0, 2], [90, 50, 60, 255])
            np.testing.assert_array_equal(core.call_args.kwargs["key_paint_rgba"][0, 2], [90, 50, 60, 255])

    def test_reference_selection_respects_mask_threshold_and_alpha(self):
        self.save("reference.png", [[[10, 20, 30, 0], [40, 50, 60, 1], [70, 80, 90, 255]]])
        self.save("reference_mask.png", [[[127]*3, [128]*3, [255]*3]])
        self.save("empty_mask.png", [[127, 0, 127]])
        self.save("wrong_size.png", [[255]])
        self.save("opaque_reference.png", [[[10, 20, 30], [40, 50, 60], [70, 80, 90]]])
        self.save("transparent_reference.png", [[[10, 20, 30, 0], [40, 50, 60, 0], [70, 80, 90, 0]]])
        self.save("faint_reference.png", [[[10, 20, 30, 0], [40, 50, 60, 1], [70, 80, 90, 0]]])
        with patch.object(recolour, "recolour_array", return_value=(np.zeros((2, 3, 4), dtype=np.uint8), {})) as core:
            for file, mask, expected in (
                ("reference.png", None, [[40, 50, 60], [70, 80, 90]]),
                ("reference.png", "reference_mask.png", [[40, 50, 60], [70, 80, 90]]),
                ("opaque_reference.png", None, [[10, 20, 30], [40, 50, 60], [70, 80, 90]]),
                ("transparent_reference.png", None, [[10, 20, 30], [40, 50, 60], [70, 80, 90]]),
                ("faint_reference.png", None, [[40, 50, 60]]),
            ):
                with self.subTest(file=file, mask=mask):
                    options = {"match_mask": mask} if mask else {}
                    self.invoke(mode="match", match_image=file, **options)
                    np.testing.assert_array_equal(core.call_args.kwargs["match_pixels"], expected)
            for mask in ("empty_mask.png", "wrong_size.png"):
                with self.subTest(mask=mask), self.assertRaisesRegex(ValueError, "match_mask must match match_image"):
                    self.invoke(mode="match", match_image="reference.png", match_mask=mask)
        with self.assertRaisesRegex(ValueError, "weights_mask must match input size"):
            self.invoke(weights_mask="wrong_size.png")
        with self.assertRaisesRegex(ValueError, "mask size.*must match input"):
            self.invoke(mask="wrong_size.png")

    def test_key_outputs_region_artifacts_and_asset_manifest(self):
        line = Image.new("RGB", (64, 48), "white")
        draw = ImageDraw.Draw(line)
        draw.rectangle((6, 6, 30, 41), outline=(15, 15, 20))
        draw.rectangle((34, 6, 58, 41), outline=(15, 15, 20))
        key = line.copy()
        ImageDraw.Draw(key).rectangle((15, 18, 21, 25), fill=(210, 55, 45))
        ImageDraw.Draw(key).rectangle((43, 18, 49, 25), fill=(40, 165, 155))
        line.save(self.dest / "line.png")
        key.save(self.dest / "key.png")
        out = self.invoke(mode="key", input="line.png", key="key.png")
        with Image.open(out) as image:
            self.assertEqual(image.getpixel((12, 12)), (210, 55, 45, 255))
            self.assertEqual(image.getpixel((46, 12)), (40, 165, 155, 255))
        with Image.open(self.dest / "ids.png") as ids, Image.open(self.dest / "holes.png") as holes:
            self.assertEqual((ids.size, holes.size), ((64, 48), (64, 48)))
            self.assertNotEqual(ids.getpixel((12, 12)), ids.getpixel((46, 12)))
            self.assertEqual(holes.getextrema(), (0, 0))
        self.assertTrue((self.dest / "paint.json").read_bytes().endswith(b"\n"))
        self.assertNotIn("_key_artifacts", json.loads((self.dest / "palette.json").read_text()))
        p = {"source": "test fixture"}
        self.assertEqual(rec_run.asset({"mode": "key"}, out, p), {
            "schema": "artpipe.25d.v1", "pages": [{"image": "recoloured.png", "alpha": "straight", "size": [64, 48], "maps": {}}],
            "frames": [{"page": 0, "rect": [0, 0, 64, 48]}], "directions": [], "clips": [],
            "pixels_per_unit": None, "pivot": None, "provenance": p,
            "attachments": {"palette": "palette.json", "paint": "paint.json"},
        })

    def test_measure_reports_alpha_fallback_and_palette_violations(self):
        palette = self.dest / "palette.json"
        out = self.dest / "recoloured.png"
        palette.write_text(json.dumps({"outside_changed": 0, "outside_max": 0, "alpha_changed": 1,
                                      "out_of_palette_pixels": 3}))
        self.assertEqual(rec_run.measure({}, out), {"outside_unchanged": True, "alpha_preserved": False, "out_of_palette_pixels": 3})
        palette.write_text(json.dumps({"outside_changed": 0, "outside_max": 2, "alpha_changed": 0}))
        self.assertEqual(rec_run.measure({}, out), {"outside_unchanged": False, "alpha_preserved": True, "out_of_palette_pixels": 0})
        with patch.object(recolour, "recolour_array", return_value=(np.zeros((2, 3, 4), dtype=np.uint8), {"bad": float("nan")})):
            with self.assertRaisesRegex(ValueError, "Out of range float"):
                self.invoke()


class RecolourNumericContractTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.colors = np.array([[1, 5, 11], [21, 144, 90], [230, 140, 40], [100, 100, 100],
                                [230, 234, 233]], dtype=np.uint8)
        self.target = np.array([[4, 7, 9], [155, 33, 15], [39, 55, 134], [250, 254, 254],
                                [18, 25, 28]], dtype=np.uint8)
        self.rgba = np.concatenate((self.colors, np.arange(100, 105, dtype=np.uint8)[:, None]), axis=1)[None]

    def test_recolour_palette_weights_and_compatibility_shading(self):
        with self.assertRaisesRegex(ValueError, "palette must not be empty"):
            recolour.palette_to_rgb([])
        with self.assertRaisesRegex(ValueError, "shift space must be"):
            recolour.shift_colours(self.colors, space="srgb")
        source = self.colors.copy()
        applied = recolour.shift_colours(source, shift=(4, 2, -3), hue=15, chroma_scale=.5, weights=[-1, 0, .3, 1, 3])
        np.testing.assert_array_equal(applied, [[1, 5, 11], [21, 144, 90], [219, 150, 68], [111, 109, 112], [245, 244, 247]])
        np.testing.assert_array_equal(source, self.colors)
        np.testing.assert_array_equal(recolour.shift_colours(source, chroma_scale=1), source)
        for compatibility in (True, False):
            out = recolour.preserve_shading_linear(source, self.target, float32_compat=compatibility)
            np.testing.assert_array_equal(out, [[3, 5, 6], [174, 109, 106], [157, 160, 185],
                                                [99, 100, 100], [233, 233, 233]])
        np.testing.assert_array_equal(recolour.match_reference(source, self.target, space="oklab"),
                                      [[1, 0, 5], [20, 96, 79], [197, 94, 26], [67, 51, 88], [208, 194, 238]])
        wrong = colour.srgb_to_lab(self.target)
        with self.assertRaisesRegex(ValueError, "source_lab and target_lab must have equal length"):
            recolour.shift_clusters_lab(source, wrong[:2], wrong[:1])
        np.testing.assert_array_equal(recolour.map_colours(source, self.target, source_palette=source, keep_shading=False),
                                      self.target)
        np.testing.assert_array_equal(recolour.map_colours(source, self.target[:1], keep_shading=False),
                                      np.tile(self.target[0], (len(source), 1)))
        with self.assertRaisesRegex(ValueError, "reference selection"):
            recolour.match_reference(source, np.zeros((0, 3), dtype=np.uint8), space="oklab")

    def test_an_area_between_two_target_colours_goes_to_one_as_a_whole(self):
        """Half way between green and orange, the grain of a brown ground must not decide pixel by pixel."""
        grain = np.random.default_rng(3).integers(-5, 6, (4000, 3))
        ground = np.clip([175, 128, 80] + grain, 0, 255).astype(np.uint8)
        sky = np.clip([150, 200, 240] + grain, 0, 255).astype(np.uint8)
        targets = ["#ee6c4d", "#6c9a5a", "#98c1d9"]
        out = recolour.map_colours(np.concatenate([ground, sky]), targets, keep_shading=False)
        single = recolour._nearest_indices(recolour._to_space(ground, "oklab"),
                                           recolour._to_space(recolour.palette_to_rgb(targets), "oklab"))
        self.assertGreater(np.bincount(single).min(), 200)                  # each pixel on its own would mix them
        shares = np.unique(out[:4000], axis=0, return_counts=True)[1] / 4000
        self.assertGreater(shares.max(), .9)
        self.assertEqual(len(np.unique(out[4000:], axis=0)), 1)

    def test_recolour_composes_coverage_layers_and_tint_weights(self):
        im = Image.fromarray(self.rgba)
        mask = Image.fromarray(np.array([[[0, 0, 0], [128, 0, 0], [255, 255, 0], [0, 120, 20], [255, 0, 255]]],
                                        dtype=np.uint8))
        palette = ["#d02152", "#174988", "#108044"]
        weighted = recolour.apply_tint_mask(im, mask, palette, keep_shading=True)
        np.testing.assert_array_equal(np.asarray(weighted), [[[1, 5, 11, 100], [84, 131, 107, 101],
                                      [175, 156, 172, 102], [96, 101, 106, 103], [235, 233, 232, 104]]])
        raw = recolour.apply_tint_mask(im, mask, palette)
        self.assertEqual(raw.getpixel((2, 0)), (116, 53, 109, 102))
        self.assertEqual(raw.getpixel((0, 0)), (1, 5, 11, 100))

        a = Image.new("L", im.size)
        b = Image.new("L", im.size)
        a.putpixel((1, 0), 255)
        a.putpixel((2, 0), 255)
        b.putpixel((2, 0), 128)
        b.putpixel((3, 0), 255)
        delta = recolour.paint_layers(im, [({"color": "#ff0000"}, a), ({"color": "#0000ff"}, b)])
        self.assertEqual([delta.getpixel((i, 0)) for i in range(5)],
                         [(0, 0, 0, 0), (255, 0, 0, 255), (127, 0, 128, 255), (0, 0, 255, 255), (0, 0, 0, 0)])
        im.save(self.home / "ref.png")
        wrong = Image.new("L", im.size, 0)
        wrong.save(self.home / "ref-mask.png")
        with self.assertRaisesRegex(ValueError, "match mask must match its image"):
            recolour.paint_layers(im, [({"match": {"image": "ref.png", "mask": "ref-mask.png"}}, a)], self.home.joinpath)

    def test_recolour_palette_fit_reduces_tones_and_preserves_exact_small_palettes(self):
        for k in (0, 1025, True):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "integer in 1..1024"):
                recolour.fit_palette(self.colors, k)
        np.testing.assert_array_equal(recolour.fit_palette(self.colors, 2, seed=8), [[46, 79, 66], [233, 189, 148]])
        self.assertEqual(recolour.fit_palette(self.colors[:0], 4, space="lab").shape, (0, 3))
        # Over 16K distinct byte colours reduce to one centroid per 5-bit cube.
        r, g, b = np.indices((16, 32, 33), dtype=np.uint8)
        gradient = np.stack([r.ravel() + 128, g.ravel(), b.ravel()], axis=1)
        pal = recolour.fit_palette(gradient, 1024, seed=4)
        self.assertEqual(len(pal), 2 * 4 * 5)
        self.assertEqual({tuple(row) for row in pal},
                         {(r, g, b) for r in (132, 140) for g in (4, 12, 20, 28) for b in (4, 12, 20, 28, 32)})

    def test_recolour_ordered_thresholds_and_serpentine_mask_limits(self):
        indices = recolour._ordered_dither_indices(
            np.repeat([[52], [19], [51], [125], [0], [255]], 3, axis=1),
            np.array([2, 2, 2, 0, 0, 0]), np.array([0, 2, 0, 1, 0, 0]),
            np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8), "srgb", chunk=2)
        np.testing.assert_array_equal(indices, [1, 1, 1, 0, 0, 1])

        alpha = np.tile(np.array([255, 255, 0, 255, 255], dtype=np.uint8), (3, 1))
        rgb = np.array([[[90, 143, 15], [17, 230, 10], [230, 7, 45], [60, 25, 80], [41, 200, 190]],
                        [[50, 85, 112], [240, 155, 9], [130, 130, 130], [70, 50, 48], [123, 16, 47]],
                        [[199, 70, 20], [155, 155, 14], [59, 60, 13], [200, 182, 193], [69, 236, 58]]], dtype=np.uint8)
        rgba = np.dstack((rgb, alpha))
        pal = np.array([[0, 0, 0], [180, 0, 0], [10, 210, 0], [255, 255, 255], [20, 20, 210]], dtype=np.uint8)
        for space, colors in (
            ("srgb", [[0, 2, 0, 0, 2], [2, 1, 0, 0, 0], [1, 1, 0, 3, 2]]),
            ("oklab", [[2, 2, 0, 4, 2], [1, 2, 0, 0, 1], [1, 2, 0, 3, 2]]),
        ):
            with self.subTest(space=space):
                locked = recolour.lock_palette(rgba, pal, dither="floyd_steinberg", space=space)
                np.testing.assert_array_equal(locked[..., :3], pal[colors])
                np.testing.assert_array_equal(locked[..., 3], alpha)

    def test_recolour_lock_threshold_defringe_and_indexed_slots(self):
        base = np.array([[[255, 0, 0, 255], [0, 0, 255, 100], [0, 0, 255, 0], [0, 0, 255, 255]]],
                        dtype=np.uint8)
        cleaned = recolour.defringe_rgba(base, alpha_threshold=80)
        np.testing.assert_array_equal(cleaned[0, 1], [255, 0, 0, 100])
        np.testing.assert_array_equal(cleaned[0, 2], base[0, 2])
        for opts in ({"alpha_threshold": 200}, {"require_opaque_only": True}):
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, "no opaque pixels"):
                recolour.lock_palette(self.rgba, ["#c06040"], **opts)
        out = recolour.lock_palette(base, ["#ff0000", "#0000ff"], alpha_threshold=100)
        np.testing.assert_array_equal(out, [[[255, 0, 0, 255], [0, 0, 255, 255], [0, 0, 0, 0], [0, 0, 255, 255]]])
        with self.assertRaisesRegex(ValueError, "binary alpha"):
            recolour.export_indexed_png(self.home / "bad.png", base)
        path = self.home / "indexed.png"
        doc = recolour.export_indexed_png(path, out, transparent_slot=17, reserved={0: "#0000ff"},
                                          palette_rgb=["#ff0000", "#0000ff"])
        self.assertEqual(doc, {"transparent": 17, "palette": {"0": [0, 0, 255, 255],
                                                              "1": [255, 0, 0, 255], "17": [0, 0, 0, 0]}})
        with Image.open(path) as im:
            self.assertEqual(im.mode, "P")
            np.testing.assert_array_equal(im, [[1, 0, 17, 0]])
            np.testing.assert_array_equal(im.convert("RGBA"), out)
        for slot, reserved in ((-1, {}), (17, {17: "#ff0000"}), (17, {256: "#0000ff"})):
            with self.subTest(slot=slot, reserved=reserved), self.assertRaises(ValueError):
                recolour.export_indexed_png(path, out, transparent_slot=slot, reserved=reserved)

    def test_recolour_report_contains_selected_swatches_and_exact_alpha(self):
        mask = np.array([[255, 128, 0, 255, 0]], dtype=np.uint8)
        opts = dict(mode="map", tint="#aa2040", keep_shading=False, mask=mask)
        out, doc = recolour.recolour_array(self.rgba, **opts)
        np.testing.assert_array_equal(out[0, [2, 4]], self.rgba[0, [2, 4]])
        np.testing.assert_array_equal(out[..., 3], self.rgba[..., 3])
        self.assertEqual({k: doc[k] for k in ("mode", "space", "size", "coverage", "changed_pixels",
                                             "outside_pixels", "outside_changed", "outside_max", "alpha_changed")},
                         {"mode": "map", "space": "oklab", "size": [5, 1], "coverage": .6, "changed_pixels": 3,
                          "outside_pixels": 2, "outside_changed": 0, "outside_max": 0, "alpha_changed": 0})
        self.assertEqual(recolour.recolour_array(self.rgba)[1]["mode"], "shift")
        self.assertEqual(recolour.recolour_array(self.rgba)[1]["space"], "lab")

        color = "#b02561"
        mapped, doc = recolour.recolour_array(self.rgba, mode="lock", color=color, alpha_threshold=103, mask=mask)
        self.assertEqual(doc["palette"], [color])
        self.assertTrue(doc["alpha_preserved"])
        self.assertEqual(doc["alpha_changed"], 3)
        self.assertEqual(doc["colors_used"], [color])
        np.testing.assert_array_equal(mapped[0, 3], [176, 37, 97, 255])

    def test_recolour_closed_regions_distinguish_ink_paper_holes_and_thresholds(self):
        inks = np.full((12, 15, 4), 255, dtype=np.uint8)
        d = ImageDraw.Draw(im := Image.fromarray(inks))
        d.rectangle((2, 2, 7, 8), outline=(20, 20, 20, 255))
        d.rectangle((9, 2, 12, 8), outline=(20, 20, 20, 255))
        ink = np.array(im)
        key = np.zeros_like(ink)
        key[4, 4] = (129, 39, 15, 100)
        tuned = ink.copy()
        tuned[2, 4] = [118, 118, 118, 255]
        mask = np.zeros(ink.shape[:2], dtype=np.uint8)
        mask[2:9, 3:7] = 128
        mask[4, 4] = 255
        out, report = recolour.recolour_array(tuned, mode="key", key_rgba=key, mask=mask)
        self.assertEqual((report["key_regions"], report["filled_regions"], report["holes"]), (2, 1, 1))
        key_info, ids, holes, lines, fill = report["_key_artifacts"]
        self.assertEqual((key_info["bounds"], key_info["regions"][0]["pixels"]), ([2, 2, 13, 9], 20))
        self.assertFalse(holes[4, 4])
        self.assertTrue(holes[4, 10])
        self.assertEqual(ids[4, 4], 1)
        np.testing.assert_array_equal(out[4, 4], [129, 39, 15, 255])
        np.testing.assert_array_equal(out[4, 5], [192, 147, 135, 255])
        np.testing.assert_array_equal(out[4, 10], tuned[4, 10])
        np.testing.assert_array_equal(lines[2, 4], [121, 97, 91, 255])
        np.testing.assert_array_equal(fill[2, 4], [129, 39, 15, 255])
        matched = recolour._assign_bipartite_regions(
            np.array([[1, 1, 1, 1]], dtype=np.uint16), np.array([[1, 1, 1, 0]], dtype=np.uint16),
            {1: [100, 50, 20, 255]}, minimum=.8)
        self.assertEqual(matched[0]["hole_reason"], "Key overlap is below min_overlap.")

    def test_recolour_reference_spaces_and_byte_scale_cover_dark_patches(self):
        self.assertEqual(recolour.shift_colours(self.colors).tolist(), self.colors.tolist())
        np.testing.assert_array_equal(recolour.shift_colours(self.colors[1:2], chroma_scale=2), [[0, 155, 49]])
        np.testing.assert_array_equal(recolour.shift_colours(self.colors[1:2], lightness=2), [[31, 149, 95]])
        low = np.array([[5, 10, 4], [8, 3, 6]], dtype=np.uint8)
        np.testing.assert_array_equal(recolour.preserve_shading_linear(low, low, float32_compat=True), low)
        np.testing.assert_array_equal(recolour.preserve_shading_linear(
            [[70, 10, 91], [4, 10, 91]], [[3, 25, 100], [10, 25, 100]], float32_compat=True),
            [[21, 34, 102], [6, 17, 78]])
        rgb = recolour.map_colours([[14, 3, 1], [224, 197, 60]], ["#070301", "#fce464"], keep_shading=False)
        np.testing.assert_array_equal(rgb, [[7, 3, 1], [252, 228, 100]])
        digital = colour.srgb_to_lab(self.colors, scale="byte")
        np.testing.assert_array_equal(recolour.shift_clusters_lab(self.colors, digital, digital), self.colors)
        matched = recolour.match_reference(self.colors, self.target, space="lab")
        self.assertEqual(matched.shape, self.colors.shape)
        self.assertEqual(matched[2].tolist(), [200, 91, 35])
        np.testing.assert_array_equal(recolour.fit_palette(low, 2, space="lab"), [[8, 3, 6], [5, 10, 4]])
        weighted = np.array([[10, 10, 10], [20, 20, 20], [20, 20, 20]], dtype=np.uint8)
        np.testing.assert_array_equal(recolour.fit_palette(weighted, 1, space="lab"), [[17, 17, 17]])
        tied = np.repeat(np.array([[141, 5, 45], [32, 4, 218], [141, 5, 46]], dtype=np.uint8),
                         [20, 15, 1], axis=0)
        np.testing.assert_array_equal(recolour.fit_palette(tied, 2), [[32, 4, 218], [141, 5, 45]])

    def test_recolour_mask_edge_unmix_respects_transparent_neighbours_and_weighted_rgb(self):
        from PIL import ImageColor

        rgba = np.array([[[0, 0, 255, 255], [188, 0, 188, 255], [255, 0, 0, 255], [255, 0, 0, 255]]],
                        dtype=np.uint8)
        hard = np.array([[0, 255, 255, 255]], dtype=np.uint8)
        fn = lambda rgb: np.full_like(rgb, ImageColor.getrgb("#00ff00"))
        no_selection = recolour._apply_with_edge_unmix(rgba, np.zeros_like(hard), fn)
        np.testing.assert_array_equal(no_selection, rgba)
        self.assertFalse(np.shares_memory(no_selection, rgba))
        for alpha, mixed in ((0, [0, 255, 0]), (1, [0, 191, 184]), (255, [0, 191, 184])):
            with self.subTest(alpha=alpha):
                rgba[0, 0, 3] = alpha
                value = recolour._apply_with_edge_unmix(rgba, hard, fn)
                np.testing.assert_array_equal(value[0, 1, :3], mixed)
                np.testing.assert_array_equal(value[0, 0], rgba[0, 0])
        soft = np.array([[0, 128, 255, 1]], dtype=np.uint8)
        value = recolour._apply_with_edge_unmix(rgba, soft, fn, edge_unmix=False)
        np.testing.assert_array_equal(value[0, 1], [94, 128, 94, 255])
        np.testing.assert_array_equal(value[0, 3], [254, 1, 0, 255])

    def test_recolour_ordered_divisor_and_indexed_verification_distinguish_identical_colours(self):
        from unittest.mock import patch

        ordered = recolour._ordered_dither_indices(
            np.array([[65, 65, 65]]), np.array([1]), np.array([1]),
            np.array([[0, 0, 0], [255, 255, 255]]), "srgb")
        np.testing.assert_array_equal(ordered, [0])
        path = self.home / "black.png"
        black = np.array([[[0, 0, 0, 255]]], dtype=np.uint8)
        recolour.export_indexed_png(path, black)
        with Image.open(path) as im:
            self.assertEqual(im.getpalette()[750:753], [0, 0, 0])
        write = Image.Image.save

        def wrong_slot(png, path, *args, **kwargs):
            png.putpixel((0, 0), 250)  # a different PLTE entry with the same black and alpha
            return write(png, path, *args, **kwargs)

        with patch.object(Image.Image, "save", wrong_slot):
            with self.assertRaisesRegex(ValueError, "round-trip verification failed"):
                recolour.export_indexed_png(path, black)

    def test_recolour_alpha_defringe_and_weighted_map_exclude_inactive_samples(self):
        rgba = np.array([[[20, 20, 220, 255], [220, 20, 20, 180], [200, 10, 2, 0], [210, 210, 200, 1]]],
                        dtype=np.uint8)
        pal = ["#1414dc", "#dc1414"]
        explicit, report = recolour.recolour_array(rgba, mode="lock", palette=pal)
        np.testing.assert_array_equal(explicit[0, 1], [220, 20, 20, 180])
        self.assertEqual(report["before"]["unique_colors"], 3)
        self.assertTrue(report["alpha_preserved"])
        defringed = recolour.defringe_rgba(rgba, alpha_threshold=64)
        np.testing.assert_array_equal(defringed[0, 1], [20, 20, 220, 180])
        np.testing.assert_array_equal(recolour.defringe_rgba(rgba[:, ::-1].transpose(1, 0, 2), alpha_threshold=64)[2, 0],
                                      [20, 20, 220, 180])
        implicit, report = recolour.recolour_array(rgba, mode="lock", colors=1)
        self.assertEqual(len(report["palette"]), 1)
        self.assertNotEqual(tuple(implicit[0, 0, :3]), tuple(rgba[0, 0, :3]))
        graphics = np.array([[[255, 255, 255, 255], [0, 0, 0, 255], [8, 8, 8, 0]]], dtype=np.uint8)
        weights = Image.new("RGB", (3, 1), (255, 0, 0))
        mask = np.array([[1, 128, 0]], dtype=np.uint8)
        out, _ = recolour.recolour_array(graphics, mode="map", color="#000000", weights_mask=weights,
                                       keep_shading=False, mask=mask)
        np.testing.assert_array_equal(out[0, 0], [254, 254, 254, 255])
        red = np.array([[[255, 0, 0, 255], [25, 184, 4, 255]]], dtype=np.uint8)
        tinted, report = recolour.recolour_array(red, mode="map", tint="#000000", mask=np.array([[1, 0]], dtype=np.uint8))
        np.testing.assert_array_equal(tinted[0, 0], [254, 0, 0, 255])
        self.assertEqual([entry["hex"] for entry in report["before"]["swatches"]], ["#ff0000"])
        partial, _ = recolour.recolour_array(self.rgba, mode="map", tint="#aa2040",
                                            mask=np.array([[1, 128, 0, 255, 0]], dtype=np.uint8))
        np.testing.assert_array_equal(partial[0, 1], [78, 84, 70, 101])

        protected, _ = recolour.recolour_array(graphics, shift=(15, 0, 0), protect_dark_lines=10.)
        self.assertEqual(protected[0, 1].tolist(), graphics[0, 1].tolist())
        shifted, report = recolour.recolour_array(graphics, shift=(15, 0, 0))
        self.assertGreater(shifted[0, 1, 0], 0)
        self.assertEqual(report["after"]["unique_colors"], 2)

    def test_recolour_key_default_detects_near_white_and_accepts_an_explicit_paper_stroke(self):
        im = Image.new("RGBA", (12, 10), (250, 250, 250, 255))
        ImageDraw.Draw(im).rectangle((2, 2, 8, 7), outline="black")
        key = np.zeros((10, 12, 4), dtype=np.uint8)
        key[4, 4] = [255, 255, 255, 230]
        out, report = recolour.recolour_array(np.asarray(im), mode="key", key_rgba=key)
        self.assertEqual(report["filled_regions"], 1)
        self.assertEqual(report["_key_artifacts"][0]["size"], [12, 10])
        np.testing.assert_array_equal(out[4, 4], [255, 255, 255, 255])
        im.putpixel((0, 0), (255, 255, 255, 255))
        lines, ids, bounds = recolour.extract_closed_regions(np.asarray(im))
        self.assertEqual((bounds, lines[0, 0, 3]), ((0, 0, 12, 10), 0))
        self.assertEqual(ids.dtype, np.uint16)

        src = np.zeros((8, 12, 4), dtype=np.uint8)
        src[..., 1] = 47
        src[..., 2] = 15
        src[..., 3] = 255
        _, report = recolour.recolour_array(src)
        self.assertEqual(report["before"]["swatches"][0]["hex"], "#002f0f")


    def test_recolour_palette_fit_reseeds_an_empty_cluster_after_label_updates(self):
        colors = np.array([
            [23, 151, 82], [80, 97, 38], [88, 191, 120], [91, 104, 226],
            [92, 179, 35], [99, 161, 41], [138, 140, 190], [157, 214, 163],
            [198, 20, 9], [210, 5, 129], [222, 250, 7], [226, 23, 124],
        ], dtype=np.uint8)
        population = colors.repeat([9, 74, 3, 19, 53, 65, 57, 87, 72, 71, 16, 55], axis=0)
        np.testing.assert_array_equal(recolour.fit_palette(population, 5, seed=13183),
                                      [[78, 103, 43], [198, 20, 9], [217, 14, 127], [126, 132, 200], [129, 193, 98]])

    def test_a_hue_turn_on_grey_says_that_it_does_almost_nothing(self):
        grey = np.full((40, 40, 3), 120, np.uint8)
        _, report = recolour.recolour_array(grey, mode="shift", hue=40)
        self.assertIn("grey", report["note"])
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "palette.json").write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(recolour.warnings(tmp), [report["note"]])
        coloured = grey.copy()
        coloured[:10] = (200, 40, 30)  # a quarter has colour
        self.assertNotIn("note", recolour.recolour_array(coloured, mode="shift", hue=40)[1])
        self.assertNotIn("note", recolour.recolour_array(grey, mode="map", color="#aa3322")[1])


if __name__ == "__main__":
    unittest.main()

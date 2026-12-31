"""Tiny known-answer tests for tools/artpipe/transform.py (the full corpus bench is `tools/dev/art-dev bench transform`)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import transform as T  # noqa: E402
import transform_grid as grid_math


def _rgba(w=13, h=9, seed=3):
    rng = np.random.default_rng(seed)
    px = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    px[..., 3] = 255
    px[:2, :, 3] = 0
    return T.Raster(px, "RGBA")


class Validate(unittest.TestCase):
    def test_rejects_unknown_keys_and_ops(self):
        with self.assertRaises(ValueError):
            T.validate_ops([{"op": "scale", "factor": 2, "colour": 1}])
        with self.assertRaises(ValueError):
            T.validate_ops([{"op": "blur"}])
        T.validate_ops([{"op": "scale", "factor": 2, "filter": "nearest"}, {"op": "flip", "axis": "x"}])


class Lossless(unittest.TestCase):
    def test_round_trips_are_exact(self):
        r = _rgba()
        for ops in ([{"op": "flip", "axis": "x"}, {"op": "flip", "axis": "x"}],
                    [{"op": "rotate", "degrees": 90, "expand": True}, {"op": "rotate", "degrees": -90, "expand": True}],
                    [{"op": "pad", "left": 3, "top": 1, "right": 2, "bottom": 5}, {"op": "crop", "box": [3, 1, 16, 10]}],
                    [{"op": "scale", "factor": 3, "filter": "nearest"}, {"op": "scale", "factor": 1 / 3, "filter": "nearest"}],
                    [{"op": "wrap", "mode": "shift", "shift": [5, 4]}, {"op": "wrap", "mode": "shift", "shift": [-5, -4]}]):
            out, _, rec = T.apply(r, ops)
            self.assertTrue(np.array_equal(out.px, r.px), ops)
            self.assertTrue(rec["lossless"], ops)
            self.assertTrue(np.allclose(np.array(rec["matrix"]), np.eye(3)), ops)

    def test_palette_stays_indexed_through_lossless_ops(self):
        px = (np.arange(35, dtype=np.uint8) % 4).reshape(5, 7, 1)
        r = T.Raster(px, "P", palette=[0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255] + [0] * 756)
        out, _, _ = T.apply(r, [{"op": "rotate", "degrees": 90, "expand": True}, {"op": "scale", "factor": 2, "filter": "nearest"}])
        self.assertEqual(out.mode, "P")
        self.assertEqual(out.size, (10, 14))


class Matrix(unittest.TestCase):
    def test_points_follow_pixels(self):
        r = T.Raster(np.zeros((20, 30, 4), np.uint8), "RGBA")
        r.px[5, 7] = 255
        ops = [{"op": "pad", "left": 4, "top": 2}, {"op": "flip", "axis": "y"}, {"op": "scale", "factor": 2, "filter": "nearest"}]
        out, _, rec = T.apply(r, ops, points=[[7.5, 5.5]])
        x, y = rec["points"][0]
        self.assertEqual(out.px[int(y), int(x), 3], 255)
        self.assertEqual(int(np.argwhere(out.px[..., 3]).min(0)[1]), int(x) - 1)  # 2x2 block [22, 24)

    def test_scale_matrix_maps_linear_ramp(self):
        w, h = 40, 30
        xs = np.tile((np.arange(w) + 0.5) * 1000, (h, 1))
        px = np.zeros((h, w, 3), np.uint16)
        px[..., 0] = xs.astype(np.uint16)
        r = T.Raster(px, "RGB")
        out, _, rec = T.apply(r, [{"op": "scale", "size": [25, 18], "filter": "bilinear"}])
        inv = np.array(rec["inverse"])
        col = 12
        x_in = inv[0, 0] * (col + 0.5) + inv[0, 2]
        self.assertAlmostEqual(out.px[9, col, 0] / 1000, x_in, delta=0.05)


class Alpha(unittest.TestCase):
    def test_premultiplied_scale_leaks_no_hidden_rgb(self):
        px = np.zeros((16, 16, 4), np.uint8)
        px[..., :3] = (255, 0, 255)  # hidden colour under alpha 0
        px[4:12, 4:12] = (0, 200, 0, 255)
        out, _, _ = T.apply(T.Raster(px, "RGBA"), [{"op": "scale", "factor": 0.5, "filter": "lanczos"}])
        edge = out.px[(out.px[..., 3] > 0) & (out.px[..., 3] < 255)]
        self.assertTrue(len(edge))
        self.assertLessEqual(int(edge[:, 0].max()), 8)

    def test_trim_alpha_drops_isolated_tail(self):
        a = np.zeros((10, 10), np.uint8)
        a[3:7, 3:7] = 255
        a[0, 9] = 60
        a[2, 4] = 60
        out = np.asarray(T.trim_alpha(a, 128, 1))
        self.assertEqual(out[0, 9], 0)
        self.assertEqual(out[2, 4], 60)

    def test_trim_alpha_16bit_rgba_la_and_pil_exact(self):
        from PIL import Image

        px = np.zeros((10, 10, 4), np.uint16)
        px[3:7, 3:7] = (12345, 45678, 60001, 128 * 257)  # exact 16-bit core threshold (32896)
        px[2, 4] = (1001, 2002, 3003, 15421)             # 1-px 4-neighbour rim, non-multiple of 257
        px[2, 2] = (9999, 8888, 7777, 128 * 257 - 1)     # diagonal (Manhattan dist 2 > reach 1), 1 below core
        px[0, 9] = (65535, 0, 65535, 40 * 257)           # isolated 16-bit matte tail
        px[9, 0] = (500, 600, 700, 0)                    # hidden colour under zero alpha
        out, _, rec = T.apply(T.Raster(px, "RGBA"), [{"op": "trim_alpha", "core": 128, "reach": 1}])
        self.assertEqual(out.bits, 16)
        self.assertEqual(out.mode, "RGBA")
        self.assertEqual(out.px.dtype, np.uint16)
        self.assertNotIn("notes", rec["ops"][0])
        self.assertEqual(rec["ops"][0]["cleared"], 2)
        self.assertEqual(tuple(int(v) for v in out.px[3, 3]), (12345, 45678, 60001, 32896))
        self.assertEqual(tuple(int(v) for v in out.px[2, 4]), (1001, 2002, 3003, 15421))
        self.assertEqual(tuple(int(v) for v in out.px[2, 2]), (0, 0, 0, 0))
        self.assertEqual(tuple(int(v) for v in out.px[0, 9]), (0, 0, 0, 0))
        self.assertEqual(tuple(int(v) for v in out.px[9, 0]), (0, 0, 0, 0))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trim16.png"
            T.save(out, p)
            reloaded = T.load(p)
            self.assertEqual(reloaded.bits, 16)
            self.assertTrue(np.array_equal(reloaded.px, out.px))

        # 16-bit LA with custom core=200 and reach=2 (Manhattan distance <= 2 kept, distance 3 cleared).
        la = np.zeros((9, 9, 2), np.uint16)
        la[4, 4] = (50000, 200 * 257)
        la[3, 3] = (41234, 9000)   # |dr|+|dc| = 2 -> kept
        la[2, 3] = (31234, 9000)   # |dr|+|dc| = 3 -> cleared
        out_la, _, rec_la = T.apply(T.Raster(la, "LA"), [{"op": "trim_alpha", "core": 200, "reach": 2}])
        self.assertEqual(out_la.bits, 16)
        self.assertEqual(out_la.mode, "LA")
        self.assertEqual(rec_la["ops"][0]["cleared"], 1)
        self.assertEqual(tuple(int(v) for v in out_la.px[3, 3]), (41234, 9000))
        self.assertEqual(tuple(int(v) for v in out_la.px[2, 3]), (0, 0))

        # Direct PIL I;16 image input/output preserves exact 16-bit values.
        im16 = Image.fromarray(np.ascontiguousarray(px[..., 3], "<u2"))
        trimmed_im = T.trim_alpha(im16, 128, 1)
        self.assertFalse(isinstance(trimmed_im, np.ndarray))
        self.assertTrue(np.array_equal(np.asarray(trimmed_im, dtype=np.uint16), out.px[..., 3]))

    def test_suite_trim_gates_unplantable_and_plants_on_haze_and_16bit(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "transform_suite", ROOT / "eval/artpipe/blocks/transform/suite.py")
        suite = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(suite)

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Full-canvas soft alpha with no pixel outside _trim_near: clean runs, planted_trim_tail skipped.
            full = np.full((24, 24, 4), 255, np.uint8)
            full[0, 0, 3] = 254
            p_full = Path(tmp) / "full.png"
            T.save(T.Raster(full, "RGBA"), p_full)
            case_full = {"id": "synth/full_soft", "set": "synth", "image": str(p_full),
                         "style": "synthetic", "subject": "geometric", "tags": [], "props": {}}
            variants_full = [it["variant"] for it in suite._items([case_full])]
            self.assertIn("image:trim", variants_full)
            self.assertNotIn("image:planted_trim_tail", variants_full)

            # 2) Everywhere-nonzero haze (no a0 == 0 pixel anywhere): planted_trim_tail is emitted and caught.
            haze = np.zeros((24, 24, 4), np.uint8)
            haze[..., 3] = 15
            haze[8:16, 8:16] = (40, 120, 200, 255)
            p_haze = Path(tmp) / "haze.png"
            T.save(T.Raster(haze, "RGBA"), p_haze)
            case_haze = {"id": "synth/haze_soft", "set": "synth", "image": str(p_haze),
                         "style": "synthetic", "subject": "geometric", "tags": [], "props": {}}
            variants_haze = [it["variant"] for it in suite._items([case_haze])]
            self.assertIn("image:planted_trim_tail", variants_haze)
            r_haze = T.load(p_haze)
            clean_checks = {c["name"]: c["value"] for c in suite._trim(case_haze, r_haze, {"trim": True})}
            planted_checks = {c["name"]: c["value"] for c in suite._trim(case_haze, r_haze, {"trim": True, "tail": True})}
            self.assertEqual(clean_checks["trim_violations"], 0)
            self.assertEqual(planted_checks["trim_violations"], 1)

            # 3) 16-bit RGBA soft tail (> 128 in uint16, < 128 * 257): clean trims to 0 violations, planted catches 1.
            px16 = np.zeros((24, 24, 4), np.uint16)
            px16[8:16, 8:16] = (10000, 20000, 30000, 65535)
            px16[0, 0] = (40000, 10000, 5000, 20 * 257)  # 5140: above 8-bit 128, below 16-bit 32896
            r16 = T.Raster(px16, "RGBA")
            c16 = {c["name"]: c["value"] for c in suite._trim(case_haze, r16, {"trim": True})}
            p16 = {c["name"]: c["value"] for c in suite._trim(case_haze, r16, {"trim": True, "tail": True})}
            self.assertEqual(c16["trim_violations"], 0)
            self.assertEqual(p16["trim_violations"], 1)


class Fit(unittest.TestCase):
    def test_ground_and_axis_placement(self):
        px = np.zeros((40, 20, 4), np.uint8)
        px[10:30, 5:15] = 255
        out, _, rec = T.apply(T.Raster(px, "RGBA"), [{"op": "fit", "canvas": [64, 64], "height": 40,
                                                      "at_x": 32, "ground": 60, "background": "transparent"}])
        ys, xs = np.nonzero(out.px[..., 3])
        self.assertEqual(ys.max() + 1, 60)
        self.assertEqual(ys.max() + 1 - ys.min(), 40)
        self.assertAlmostEqual((xs.min() + xs.max() + 1) / 2, 32, delta=0.5)


class Grid(unittest.TestCase):
    def test_snaps_to_known_cells(self):
        rng = np.random.default_rng(1)
        cells = rng.integers(0, 256, (6, 5, 4), dtype=np.uint8)
        cells[..., 3] = 255
        big = np.repeat(np.repeat(cells, 4, 0), 4, 1)
        out, _, rec = T.apply(T.Raster(big, "RGBA"), [{"op": "grid", "cell": 4}])
        self.assertTrue(np.array_equal(out.px, cells))


class Wrap(unittest.TestCase):
    def test_periodic_edges_match(self):
        rng = np.random.default_rng(2)
        ramp = np.linspace(0, 255, 32)
        px = np.stack([np.tile(ramp, (24, 1))] * 3, -1) + rng.normal(0, 3, (24, 32, 3))
        r = T.Raster(np.clip(px, 0, 255).astype(np.uint8), "RGB")
        out, _, rec = T.apply(r, [{"op": "wrap", "mode": "periodic"}])
        self.assertLess(rec["ops"][0]["seam_after"]["h_ratio"], 1.35)
        self.assertGreater(rec["ops"][0]["seam_before"]["h_ratio"], 1.35)


class WrapSeamless(unittest.TestCase):
    def test_seamless_tile_is_kept_and_open_scene_flagged(self):
        rng = np.random.default_rng(5)
        crop = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        top = np.concatenate([crop, crop[:, ::-1]], 1)
        tile = np.roll(np.concatenate([top, top[::-1]], 0), (5, 3), axis=(0, 1))  # exactly periodic
        out, _, rec = T.apply(T.Raster(tile, "RGB"), [{"op": "wrap", "mode": "periodic"}])
        self.assertTrue(rec["ops"][0]["already_seamless"])
        self.assertTrue(np.array_equal(out.px, tile))
        # A smooth scene with one hard vertical edge near the left: the wrap fix leaves it one pixel in.
        scene = np.zeros((32, 32, 3), np.uint8)
        scene[:] = np.linspace(20, 60, 32, dtype=np.uint8)[None, :, None]
        scene[:, 1:] += 150
        out, _, rec = T.apply(T.Raster(scene, "RGB"), [{"op": "wrap", "mode": "periodic"}])
        self.assertFalse(rec["ops"][0]["already_seamless"])
        self.assertTrue(rec["seam_band"]["needs_repaint"])


class GridDetect(unittest.TestCase):
    def test_axis_folding_scores_periodic_spikes_and_phase(self):
        profile = np.zeros(71)
        profile[4:69:6] = 9.
        profile[10], profile[58] = 6., 11.
        for lo, hi, step, expected, phase in ((0, 71, 6, .9412168772, 5), (2, 70, 6, .9912955598, 5),
                                               (0, 71, 3, .5940153002, 2), (0, 71, 12, .7119417463, 5)):
            with self.subTest(lo=lo, hi=hi, step=step):
                score, offset = grid_math._axis_step_score(profile, lo, hi, step)
                self.assertEqual(offset, phase)
                self.assertAlmostEqual(score, expected, places=9)
        step, offset, score = grid_math._detect_axis_period(profile, 2, 70)
        self.assertEqual((step, offset), (6, 5))
        self.assertAlmostEqual(score, .9912955598, places=9)
        self.assertIsNone(grid_math._detect_axis_period(profile, 2, 70, min_score=.995))
        self.assertIsNone(grid_math._detect_axis_period(profile, 0, 11))
        self.assertIsNone(grid_math._detect_axis_period(np.zeros(21), 0, 21))
        self.assertEqual(grid_math._axis_step_score(profile, 0, 11, 3), (-1., 0))
        self.assertEqual(grid_math._axis_step_score(profile, 0, 71, 1), (-1., 0))
        np.testing.assert_allclose(grid_math._step_score(profile, 2, 70, 6), (1., 5.), atol=1e-12)
        short = np.tile([0., 1.], 6)
        self.assertEqual(grid_math._detect_axis_period(short, 0, 12)[:2], (2, 0))
        four_hits = np.zeros(24)
        four_hits[1::6] = 3.
        self.assertAlmostEqual(grid_math._axis_step_score(four_hits, 0, 24, 6)[0], 1.)
        self.assertEqual(grid_math._axis_step_score(np.ones(24), 0, 24, 6), (-1., 0))
        amplitude = four_hits*.05
        self.assertAlmostEqual(grid_math._axis_step_score(amplitude, 0, 24, 6)[0], 1.)
        four_hits[1] = 0.
        self.assertEqual(grid_math._axis_step_score(four_hits, 0, 24, 6), (-1., 1))
        low_contrast = np.array([1, 5, 5, 4, 2, 4, 2, 3, 1, 5, 2, 3, 3, 3, 3, 0, 0, 3, 0, 3, 1, 2, 3, 2])
        self.assertIsNone(grid_math._detect_axis_period(low_contrast, 0, 24))
        # The folded scores for periods two and three coincide. Retain the smaller period.
        t = 4*np.sqrt(6)/(3*np.sqrt(16/3))
        tied = np.tile([1., 0., (2*t-2)/(2+t), 0., 0., 0.], 4)
        self.assertEqual(grid_math._detect_axis_period(tied, 0, 24)[:2], (2, 1))

    def test_fractional_grid_scans_short_and_long_period_profiles(self):
        for n, expected in ((54, (5.4203, 2.160, .4670)), (131, (5.3993, 2.237, .4650)),
                            (1024, (5.4001, 2.237, .4663)), (1050, (5.3997, 2.280, .4664))):
            with self.subTest(n=n):
                x = np.arange(n) + 1
                a = 2*np.pi*(x - 2.25)/5.4
                profile = .51 + .475*np.cos(a) + .025*np.cos(2*a)
                observed = grid_math._fractional_period(profile, 0, n, min_score=.4)
                np.testing.assert_allclose(observed, expected, atol=.00011, rtol=0)
        self.assertIsNone(grid_math._fractional_period(np.zeros(32), 0, 32))
        self.assertIsNone(grid_math._fractional_period(np.ones(15), 0, 15))
        steps = np.linspace(0.01, 0.20, 257)
        magnitude, phase = grid_math._fourier(np.r_[1., np.zeros(19)], 0, 20, steps)
        np.testing.assert_allclose(magnitude, 1., atol=1e-12)
        np.testing.assert_allclose(phase, -2*np.pi*steps, atol=1e-12)
        _, phase = grid_math._fourier(np.array([0., 1., 0., 0.]), 1, 4, [.125])
        np.testing.assert_allclose(phase, [-np.pi / 2], atol=1e-12)
        for n, density in ((1024, 4), (1025, 2)):
            with self.subTest(n=n), patch.object(grid_math, "_fourier", wraps=grid_math._fourier) as fourier:
                grid_math._fractional_period(np.ones(n), 0, n)
                freqs = fourier.call_args_list[0].args[3]
                self.assertAlmostEqual(float(freqs[1] - freqs[0]), 1/(density*n), places=12)
        x = np.arange(500) + 1
        fundamental = 2*np.pi*(x - 1.52)/7
        for harmonic, expected in ((2., (7.0004, 1.514, .2122)), (2.04, (7.0004, 1.518, .2119))):
            with self.subTest(harmonic=harmonic):
                profile = .53 + .22*np.cos(fundamental) + .24*np.cos(harmonic*fundamental)
                np.testing.assert_allclose(grid_math._fractional_period(profile, 0, 500, .18), expected, atol=.00011, rtol=0)

        def peak_at_limit(profile, lo, hi, freqs):
            scores = np.zeros(len(freqs))
            scores[np.argmin(np.abs(freqs - .4))] = 1.
            return scores, np.zeros(len(freqs))

        with patch.object(grid_math, "_fourier", side_effect=peak_at_limit):
            self.assertEqual(grid_math._fractional_period(np.ones(20), 0, 20), (2.5, 0., 1.))

    def test_merges_agreeing_and_harmonic_grid_estimates(self):
        folded = (6, 5, .91)
        nearby = (6.2, 4.8, .92)
        finer = (3.01, 1.3, .72)
        finer_but_not_harmonic = (3.4, 1.3, .72)
        for estimates, expected in (((None, finer), finer), ((folded, None), folded),
                                    ((folded, nearby), folded), ((folded, finer), finer),
                                    ((folded, finer_but_not_harmonic), folded)):
            with self.subTest(estimates=estimates):
                self.assertEqual(grid_math._merge_fractional(*estimates), expected)
        profile = np.zeros(100)
        profile[3::3] = 9
        step, offset, score = grid_math._finer_divisor((9, 4, .75), profile, 0, 100)
        self.assertEqual((step, offset), (3, 1))
        self.assertGreater(score, .9)
        binary = np.tile([0., 1.], 20)
        step, offset, score = grid_math._finer_divisor((4, 1, .8), binary, 0, 40)
        self.assertEqual((step, offset), (2, 0))
        self.assertAlmostEqual(score, 1.)
        with patch.object(grid_math, "_step_score", side_effect=[(.95, 0.), (.4, 1.)]):
            self.assertEqual(grid_math._finer_divisor((4, 1, .8), binary, 0, 40)[:2], (2, 0))

    def test_grid_detection_recovers_offsets_and_harmonics_on_either_axis(self):
        rng = np.random.default_rng(91)

        def colors(height, width):
            pixels = rng.integers(30, 200, (height, width, 4), dtype=np.uint8)
            pixels[..., 3] = 255
            return pixels

        inputs = [
            (np.pad(grid_math.upscale_nearest(colors(16, 14), 5), ((3, 1), (2, 3), (0, 0))), (15, 17, 2, 3, .6339)),
            (np.repeat(np.repeat(colors(16, 14), 5, axis=0), 10, axis=1), (28, 16, 0, 0, .6530)),
            (np.repeat(np.repeat(colors(16, 14), 10, axis=0), 5, axis=1), (14, 32, 0, 0, .6515)),
        ]
        for pixels, (w, h, ox, oy, score) in inputs:
            with self.subTest(shape=pixels.shape):
                self.assertEqual(grid_math.detect_grid(pixels), {"w": w, "h": h, "offset_x": ox, "offset_y": oy,
                                                                  "cell_w": 5., "cell_h": 5., "detected": True, "score": score})
        stripe = rng.integers(5, 250, (1, 15, 4), dtype=np.uint8)
        stripe[..., 3] = 255
        strip = np.pad(np.broadcast_to(np.repeat(stripe, 6, axis=1), (37, 90, 4)), ((0, 0), (2, 0), (0, 0)))
        self.assertEqual(grid_math.detect_grid(strip), {"w": 15, "h": 6, "offset_x": 2, "offset_y": 0, "cell_w": 6.,
                                                        "cell_h": 6., "detected": True, "score": .7822})
        self.assertEqual(grid_math.detect_grid(strip.transpose(1, 0, 2)), {"w": 6, "h": 15, "offset_x": 0, "offset_y": 2,
                                                                             "cell_w": 6., "cell_h": 6., "detected": True, "score": .7822})
        one_row = strip[:1]
        self.assertEqual(grid_math.detect_grid(one_row)["h"], 1)
        hidden = np.zeros((6, 48, 4), dtype=np.uint8)
        hidden[0] = np.tile(np.repeat([[64, 80, 100, 0], [128, 100, 80, 0]], 3, axis=0), (8, 1))
        found = grid_math.detect_grid(hidden)
        self.assertEqual((found["w"], found["h"], found["score"]), (16, 2, 1.))

    def test_fractional_detection_requires_matching_steps_on_two_axes(self):
        from PIL import Image

        rng = np.random.default_rng(3)
        cells = rng.integers(0, 256, (24, 24, 4), dtype=np.uint8)
        cells[..., 3] = 255
        image = Image.fromarray(grid_math.upscale_nearest(cells, 4))
        both = grid_math.detect_grid(np.asarray(image.resize((125, 125), Image.Resampling.LANCZOS)))
        self.assertEqual((both["w"], both["h"], both["offset_x"], both["offset_y"]), (24, 24, .013, .013))
        self.assertEqual((both["cell_w"], both["cell_h"], both["score"]), (5.2073, 5.2073, .5993))
        pixels = np.ones((40, 60, 4), dtype=np.uint8)
        with (patch.object(grid_math, "_detect_axis_period", return_value=None),
              patch.object(grid_math, "_fractional_period", side_effect=[(4.8, .2, .95), (6.1, .4, .93)])):
            self.assertFalse(grid_math.detect_grid(pixels)["detected"])
        with (patch.object(grid_math, "_detect_axis_period", return_value=None),
              patch.object(grid_math, "_fractional_period", side_effect=[(4.8, .2, .95), (5., .4, .93)]),
              patch.object(grid_math, "_step_score", return_value=(.8, .5)) as score):
            agreed = grid_math.detect_grid(pixels)
        self.assertEqual((agreed["cell_w"], agreed["cell_h"]), (4.8, 5.))
        score.assert_not_called()

    def test_grid_uses_the_stronger_axis_for_incommensurate_periods(self):
        pixels = np.ones((40, 60, 4), dtype=np.uint8)
        for votes, expected in (
            ([(4, 1, .8), (7, 2, .8)], (4., 1, .75)),
            ([(4, 1, .8), (7, 2, .9)], (7., .75, 2)),
        ):
            with (self.subTest(votes=votes), patch.object(grid_math, "_detect_axis_period", side_effect=votes),
                  patch.object(grid_math, "_finer_divisor", side_effect=lambda vote, *args: vote),
                  patch.object(grid_math, "_fractional_period", return_value=None),
                  patch.object(grid_math, "_step_score", return_value=(.45, .75))):
                observed = grid_math.detect_grid(pixels)
            step, ox, oy = expected
            self.assertEqual((observed["cell_w"], observed["cell_h"], observed["offset_x"], observed["offset_y"]),
                             (step, step, ox, oy))

    def test_grid_takes_a_whole_number_and_says_a_faint_reading_as_pixelize_does(self):
        import pixelize
        from PIL import Image
        y, x = np.mgrid[:384, :384]
        wave = 128 + 50 * np.sin(x * np.pi / 5) + 50 * np.sin(y * np.pi / 5)
        plaid = np.dstack([wave, wave * .8, wave * .6]) + np.random.default_rng(1).normal(0, 15, (384, 384, 3))
        plaid = np.dstack([plaid.clip(0, 255).astype(np.uint8), np.full((384, 384), 255, np.uint8)])

        def run(**fields):
            T.validate_ops([{"op": "grid", **fields}])
            return T.apply(T.Raster(plaid, "RGBA"), [{"op": "grid", **fields}])[2]["ops"][0]
        read = run()
        with tempfile.TemporaryDirectory() as folder:
            Image.fromarray(plaid).save(Path(folder) / "a.png")
            pixelize.pixelize({"input": "a.png"}, Path(folder) / "out", lambda _: Path(folder) / "a.png", None)
            other = pixelize.warnings(Path(folder) / "out")[0]
            from capabilities.transform import run as step
            job = {"input": "a.png", "ops": [{"op": "grid"}]}
            step.run(job, Path(folder), lambda _: Path(folder) / "a.png", None)
            said = step.warnings(job, Path(folder))
        self.assertTrue(read["grid"]["detected"])
        self.assertEqual(said, read["notes"])
        for note in (read["notes"][0], other):
            self.assertRegex(note, r"in all from faint signs \(score 0\.\d\d\): compare .* with the source\. If that is wrong")
        named = run(size=64)
        self.assertEqual((named["grid"]["w"], named["grid"]["h"], named["grid"]["detected"]), (64, 64, False))
        self.assertFalse(named.get("notes"))
        for wrong in (0, True, 2.5, [64]):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                T.validate_ops([{"op": "grid", "size": wrong}])

    def test_resample_is_another_name_for_filter(self):
        picture = np.random.default_rng(2).integers(0, 255, (12, 12, 4), dtype=np.uint8)
        done = [T.apply(T.Raster(picture, "RGBA"), [{"op": "scale", "factor": 2.5, key: "nearest"}])[0].px for key in ("filter", "resample")]
        self.assertTrue(np.array_equal(*done))
        for op in ({"op": "scale", "factor": 2, "filter": "box", "resample": "box"}, {"op": "flip", "axis": "x", "resample": "box"},
                   {"op": "scale", "factor": 2, "resample": "best"}):
            with self.subTest(op=op), self.assertRaises(ValueError):
                T.validate_ops([op])

    def test_explicit_grid_sizes_and_fallbacks_keep_the_longest_side(self):
        for shape, expected in (((1, 4), (4, 1, 1., 1.)), ((64, 32), (32, 64, 1., 1.)),
                                ((19, 133), (64, 9, 2.0781, 2.1111)), ((133, 19), (9, 64, 2.1111, 2.0781))):
            with self.subTest(shape=shape):
                rgba = np.zeros((*shape, 4), dtype=np.uint8)
                w, h, cw, ch = expected
                self.assertEqual(grid_math.resolve_target_grid(rgba, None), {"w": w, "h": h, "offset_x": 0, "offset_y": 0,
                                                                              "cell_w": cw, "cell_h": ch, "detected": False, "score": 0.})
        portrait = grid_math.resolve_target_grid(np.zeros((34, 11, 4), dtype=np.uint8), 13)
        self.assertEqual((portrait["w"], portrait["h"], portrait["cell_w"], portrait["cell_h"]), (4, 13, 2.75, 2.6154))
        landscape = grid_math.resolve_target_grid(np.zeros((11, 34, 4), dtype=np.uint8), 13)
        self.assertEqual((landscape["w"], landscape["h"], landscape["cell_w"], landscape["cell_h"]), (13, 4, 2.6154, 2.75))
        narrow = grid_math.resolve_target_grid(np.zeros((77, 1, 4), dtype=np.uint8), 8)
        self.assertEqual((narrow["w"], narrow["h"], narrow["score"]), (1, 8, 0.))
        tall = grid_math.detect_grid(np.zeros((178, 1, 4), dtype=np.uint8))
        self.assertEqual((tall["w"], tall["h"]), (1, 64))

    def test_cell_bounds_keep_phase_even_for_partial_edge_cells(self):
        for args, bounds in (
            ((13, 3, 2, 4), [(2, 6), (6, 10), (10, 13)]), ((12, 3, 3, 4), [(0, 3), (3, 7), (7, 11)]),
            ((11, 3, 2.2, 3.3), [(0, 2), (2, 5), (5, 8)]), ((5, 3, 0, 1.5), [(0, 1), (1, 3), (3, 5)]),
            ((1, 3, 1, 2), [(0, 1), (0, 1), (0, 1)]),
        ):
            with self.subTest(args=args):
                self.assertEqual(grid_math._cell_bounds(*args), bounds)
        self.assertEqual(grid_math.cell_start(4, 8, 1, 2), (0., 2.))
        self.assertEqual(grid_math.cell_start(7, 2, .2, .5), (0., 3.5))
        self.assertEqual(grid_math.cell_start(11, 4, 1, 4), (-3., 4.))
        for invalid in (0, -1, True, 1.5):
            with self.subTest(factor=invalid), self.assertRaisesRegex(ValueError, "upscale factor must be an integer"):
                grid_math.upscale_nearest(np.zeros((2, 2, 4), dtype=np.uint8), invalid)

    def test_defringe_propagates_seed_colors_and_skips_detached_transparency(self):
        alpha = np.array([[250, 128, 250, 0, 128, 130], [128, 128, 128, 0, 128, 128]], dtype=np.uint8)
        rgba = np.zeros((2, 6, 4), dtype=np.uint8)
        rgba[..., 3] = alpha
        rgba[0, 0, :3] = [200, 20, 40]
        rgba[0, 2, :3] = [11, 81, 101]
        rgb, solid, valid = grid_math._defringe_rgb(rgba, 128, 4)
        np.testing.assert_array_equal(solid, alpha >= 250)
        np.testing.assert_array_equal(valid, [[1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]])
        # Canonical cutout.defringe_rgba copies nearest solid interior colour (no blended off-palette average)
        np.testing.assert_array_equal(rgb[0, 0], [200, 20, 40])
        np.testing.assert_array_equal(rgb[0, 2], [11, 81, 101])
        self.assertIn(rgb[0, 1].tolist(), ([200, 20, 40], [11, 81, 101]))
        np.testing.assert_array_equal(rgb[1, 0], [200, 20, 40])
        np.testing.assert_array_equal(rgb[1, 2], [11, 81, 101])
        # Entry #24: cutout.defringe_rgba, recolour.defringe_rgba and transform_grid._defringe_rgb agree
        import cutout, recolour
        clean = cutout.defringe_rgba(rgba[:, :3], alpha_threshold=128)
        np.testing.assert_array_equal(clean, recolour.defringe_rgba(rgba[:, :3], alpha_threshold=128))
        np.testing.assert_array_equal(clean[..., :3], rgb[:, :3])
        for sampling in ("median", "mode"):
            grid = grid_math.resolve_target_grid(rgba, (3, 1))
            got = grid_math.downscale_grid(rgba, grid, sampler=sampling, alpha_threshold=128, defringe=True)
            np.testing.assert_array_equal(got, [[[200, 20, 40, 255], [0, 0, 0, 0], [0, 0, 0, 0]]])
        faint = rgba.copy()
        faint[..., 3] = 127
        _, solid, valid = grid_math._defringe_rgb(faint, 128, 4)
        self.assertFalse(np.any(solid | valid))
        rgba[0, 2, 3] = 255
        _, solid, _ = grid_math._defringe_rgb(rgba, 128, 4)
        self.assertTrue(solid[0, 0])
        large = np.repeat(np.repeat(rgba, 3, 0), 4, 1)
        grid = grid_math.resolve_target_grid(large, (3, 1))
        with patch.object(grid_math, "_defringe_rgb", wraps=grid_math._defringe_rgb) as cleanup:
            grid_math.downscale_grid(large, grid, alpha_threshold=128)
        self.assertEqual(cleanup.call_args.args[1:], (128, 10))
        tall = large.transpose(1, 0, 2)
        with patch.object(grid_math, "_defringe_rgb", wraps=grid_math._defringe_rgb) as cleanup:
            grid_math.downscale_grid(tall, grid_math.resolve_target_grid(tall, (1, 3)), alpha_threshold=128)
        self.assertEqual(cleanup.call_args.args[1:], (128, 10))

    def test_rgb_cell_sampler_modes_choose_stable_exact_bytes(self):
        samples = np.array([[41, 42, 43], [42, 43, 44], [42, 43, 44], [240, 10, 30]], dtype=np.uint8)
        np.testing.assert_array_equal(grid_math._sample_cell_color(samples, "mode"), [42, 43, 44])
        np.testing.assert_array_equal(grid_math._sample_cell_color(samples, "median"), [42, 43, 44])
        pair = np.array([[41, 42, 43], [42, 43, 44]], dtype=np.uint8)
        np.testing.assert_array_equal(grid_math._sample_cell_color(pair, "mode"), [42, 43, 44])
        np.testing.assert_array_equal(grid_math._sample_cell_color(pair, "median"), [42, 43, 44])
        unrelated = np.array([[200, 230, 32], [22, 64, 164]], dtype=np.uint8)
        np.testing.assert_array_equal(grid_math._sample_cell_color(unrelated, "mode"), [22, 64, 164])
        np.testing.assert_array_equal(grid_math._sample_cell_color(unrelated[:1], "mode"), [200, 230, 32])
        exact = np.array([[41, 42, 43], [41, 42, 43], [47, 46, 45], [47, 47, 47]], dtype=np.uint8)
        np.testing.assert_array_equal(grid_math._sample_cell_color(exact, "mode"), [41, 42, 43])
        np.testing.assert_array_equal(grid_math._sample_cell_color(exact, "median"), [44, 44, 44])
        red_buckets = np.array([[40, 42, 43], [47, 42, 43], [48, 42, 43]], dtype=np.uint8)
        np.testing.assert_array_equal(grid_math._sample_cell_color(red_buckets, "mode"), [44, 42, 43])
        near = np.array([[33, 64, 64], [42, 64, 64]], dtype=np.uint8)
        np.testing.assert_array_equal(grid_math._sample_cell_color(near, "mode"), [33, 64, 64])

    def test_non_integer_step_and_16_bit(self):
        from PIL import Image
        rng = np.random.default_rng(3)
        cells = rng.integers(0, 256, (24, 24, 4), dtype=np.uint8)
        cells[..., 3] = 255
        big = Image.fromarray(np.repeat(np.repeat(cells, 4, 0), 4, 1), "RGBA")
        res = np.asarray(big.resize((120, 120), Image.Resampling.LANCZOS))  # 4 px cells -> 5 px
        _, _, rec = T.apply(T.Raster(res.copy(), "RGBA"), [{"op": "grid", "cell": "detect"}])
        g = rec["ops"][0]["grid"]
        self.assertTrue(g["detected"])
        self.assertAlmostEqual(g["cell_w"], 5.0, delta=0.1)
        deep = T.Raster(np.repeat(np.repeat(cells, 4, 0), 4, 1).astype(np.uint16) * 257, "RGBA")
        out, _, rec = T.apply(deep, [{"op": "grid", "cell": 4}])
        self.assertTrue(np.array_equal(out.px, cells))
        self.assertTrue(rec["ops"][0]["notes"])


class Capability(unittest.TestCase):
    def test_mask_levels_follow_the_loaded_raster(self):
        from capabilities.transform import run as cap_run
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            src, mask = dest / "été test.png", dest / "mask input.png"
            Image.new("RGB", (3, 1)).save(src)
            step = {"input": src, "mask": mask, "ops": [{"op": "flip", "axis": "x"}]}
            Image.fromarray(np.array([[0, 32768, 65535]], np.uint16)).save(mask)
            cap_run.run(step, dest, str, None)
            self.assertEqual(T.load(dest / "mask.png").px.ravel().tolist(), [255, 128, 0])
            indexed = Image.fromarray(np.array([[0, 1, 2]], np.uint8))
            indexed.putpalette([0, 0, 0] * 3)
            indexed.save(mask, transparency=bytes([0, 128, 255]))
            cap_run.run(step, dest, str, None)
            self.assertEqual(T.load(dest / "mask.png").px.ravel().tolist(), [255, 128, 0])

    def test_gray16_colour_key_survives_flip(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "key.png"
            Image.fromarray(np.array([[65535, 5000]], np.uint16)).save(path, transparency=65535)
            out, _, _ = T.apply(T.load(path), [{"op": "flip", "axis": "x"}])
            self.assertEqual(out.mode, "LA")
            self.assertEqual(out.px.tolist(), [[[5000, 65535], [65535, 0]]])

    def test_colour_key_survives_flip(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "key.png"
            for mode, key in (("RGB", (7, 12, 30)), ("L", 23)):
                with self.subTest(mode=mode):
                    image = Image.new(mode, (2, 1))
                    image.putpixel((0, 0), key)
                    image.save(path, transparency=key)
                    out, _, _ = T.apply(T.load(path), [{"op": "flip", "axis": "x"}])
                    T.save(out, path)
                    with Image.open(path) as result:
                        self.assertEqual(result.convert("RGBA").getchannel("A").tobytes(), bytes([255, 0]))

    def test_plan_and_run_write_image_and_record(self):
        from capabilities.transform import plan as cap_plan
        from capabilities.transform import run as cap_run
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.png"
            T.save(_rgba(), src)
            step = {"kind": "transform", "input": str(src), "ops": [{"op": "pad", "to": [16, 16], "align": [0.5, 0.5]}]}
            dest = Path(tmp) / "out"
            dest.mkdir()
            cap_run.run(step, dest, lambda p: p, None)
            rec = json.loads((dest / "transform.json").read_text())
            self.assertEqual(T.load(dest / "transformed.png").size, (16, 16))
            self.assertEqual(rec["output"]["size"], [16, 16])
            self.assertTrue(hasattr(cap_plan, "plan") or hasattr(cap_plan, "validate"))


class TransformContractTests(unittest.TestCase):
    def test_planning_preserves_supported_filter_fill_space_and_center_options(self):
        accepted = [
            {"op": "rotate", "degrees": 45., "center": [1, 2], "filter": "bilinear", "fill": "#22446680", "space": "linear"},
            {"op": "affine", "matrix": [[.5, 0, 1], [0, 1, 0]], "size": [2, 3], "fill": "reflect"},
            {"op": "scale", "factor": [2, 3], "precision": "auto"},
            {"op": "scale", "width": 7, "height": 3},
            {"op": "fit", "canvas": [8, 3], "axis": "center", "max_size": [None, 3], "clamp": [0, None]},
            {"op": "wrap", "mode": "shift", "shift": [-2, 3]},
            {"op": "trim_alpha", "core": 255, "reach": 0},
            {"op": "fit", "canvas": [8, 3], "size": [3, 2]},
            {"op": "crop", "to": "content", "context": 8, "margin": [1, 2, 3, 4], "fill": [0, 65535, 1, 3]},
        ]
        self.assertIs(T.validate_ops(accepted), accepted)
        invalid = [
            ({"op": "crop", "box": [0, 0, 1, 1], "fill": [1.5]}, "fill is one of"),
            ({"op": "pad", "left": 3, "fill": [65536]}, "fill is one of"),
            ({"op": "crop", "to": "content", "context": 8.1}, "context is a fraction"),
            ({"op": "crop", "to": "content", "context": "inside"}, "context is a fraction"),
            ({"op": "scale", "factor": -1}, "factor is a positive number"),
            ({"op": "scale"}, "scale takes one of"),
            ({"op": "scale", "factor": 2, "width": 10}, "scale takes one of"),
            ({"op": "crop", "to": "content", "min_size": 0}, "min_size is pixels"),
            ({"op": "wrap", "mode": "invalid"}, "wrap mode is periodic"),
            ({"op": "trim_alpha", "reach": True}, "reach is the kept rim"),
            ({"op": "scale", "width": 0}, "width is pixels"),
            ({"op": "affine", "matrix": [[0, 1, 0], [1, 0, 0]], "size": [0, 2]}, "size is"),
            ({"op": "fit", "canvas": [8, 3], "clamp": [-1, 2]}, "clamp is null"),
            ({"op": "fit", "canvas": [8, 3], "composite": "copy"}, "composite is over or replace"),
            ({"op": "trim_alpha", "reach": 17}, "reach is the kept rim"),
        ]
        for op, message in invalid:
            with self.subTest(op=op), self.assertRaisesRegex(ValueError, message):
                T.validate_ops([op])

    def test_affine_validation_requires_both_matrix_rows_to_be_numeric_lists(self):
        for matrix in ([None, [0, 1, 0]], [[1, 0, 0], "bad-row"], [[1, 0, 0], (0, 1, 0)]):
            with self.subTest(matrix=matrix), self.assertRaisesRegex(ValueError, "matrix is"):
                T.validate_ops([{"op": "affine", "matrix": matrix}])

    def test_integer_and_non_native_pillow_modes_record_conversions_at_exact_limits(self):
        from PIL import Image

        for source, mode, values, facts in [
            (Image.fromarray(np.array([[0, 65535]], np.uint16)), "L", [[[0], [65535]]], {}),
            (Image.fromarray(np.array([[1, 65535]], np.int32)), "L", [[[1], [65535]]], {"converted_from": "I"}),
            (Image.new("CMYK", (1, 1), (0, 40, 90, 0)), "RGB", [[[255, 215, 165]]], {"converted_from": "CMYK"}),
            (Image.new("RGB", (1, 1), (8, 16, 32)), "RGB", [[[8, 16, 32]]], {}),
        ]:
            with self.subTest(mode=source.mode):
                raster = T.from_pil(source)
                self.assertEqual((raster.mode, raster.info), (mode, facts))
                np.testing.assert_array_equal(raster.px, values)
        for pixel in (-1, 65536):
            with self.subTest(pixel=pixel), self.assertRaisesRegex(ValueError, "outside 0..65535"):
                T.from_pil(Image.fromarray(np.array([[pixel]], np.int32)))

    def test_palette_fill_preserves_opacity_indices_or_expands_when_color_is_unavailable(self):
        from PIL import Image

        colors = [40, 80, 120, 10, 20, 30, 40, 80, 120] + [0] * 759
        image = Image.fromarray(np.array([[0, 1]], np.uint8), "P")
        image.putpalette(colors)
        image.info["transparency"] = bytes([0, 128, 255])
        raster = T.from_pil(image)
        self.assertEqual(raster.transparency, [0, 128, 255])
        self.assertEqual(T._palette_index(raster, "#285078"), 2)
        scalar_transparency = T.Raster(raster.px, "P", palette=raster.palette, transparency=0)
        self.assertEqual(T._palette_index(scalar_transparency, "#285078"), 2)
        self.assertIsNone(T._palette_index(raster, "#0a141e"))
        self.assertEqual(T.parse_fill("transparent", raster), [0])
        self.assertEqual(T.parse_fill([2], raster), [2])
        filled = T.window(raster, [-1, 0, 3, 1], "#285078")
        self.assertEqual(filled.mode, "P")
        np.testing.assert_array_equal(filled.px[..., 0], [[2, 0, 1, 2]])
        notes = []
        expanded = T.window(raster, [-1, 0, 3, 1], "#ffeedd", notes)
        self.assertEqual(expanded.mode, "RGBA")
        self.assertEqual(notes, ["palette expanded to RGBA: fill #ffeedd is not in the palette"])
        np.testing.assert_array_equal(expanded.px, [[[255, 238, 221, 255], [40, 80, 120, 0],
                                                     [10, 20, 30, 128], [255, 238, 221, 255]]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "indexed.png"
            T.save(raster, path)
            loaded = T.load(path)
        self.assertEqual(loaded.transparency, [0, 128, 255])
        np.testing.assert_array_equal(loaded.px, raster.px)

    def test_fill_and_window_keep_transparency_and_wrapped_boundaries(self):
        gray = T.Raster(np.arange(1, 10, dtype=np.uint16).reshape((3, 3, 1)) * 17, "L")
        self.assertEqual(T.parse_fill("#FF800080", gray), [38905])
        self.assertEqual(T.parse_fill([220], gray), [220])
        grayscale_alpha = T.Raster(np.dstack((gray.px[..., 0], np.full((3, 3), 32768, np.uint16))), "LA")
        self.assertEqual(T.parse_fill("#FF800080", grayscale_alpha), [38905, 32896])
        self.assertEqual(T.parse_fill([220], grayscale_alpha), [220, 65535])
        self.assertEqual(T.parse_fill("border_median", grayscale_alpha), [85, 32768])
        unequal = T.Raster(np.array([[[0], [0]], [[5], [5]], [[200], [200]]], np.uint8), "L")
        self.assertEqual(T.parse_fill("border_median", unequal), [5])
        notes = []
        crop = T.window(gray, [-1, 1, 2, 4], "transparent", notes)
        self.assertEqual(notes, ["L gained an alpha channel for the transparent fill"])
        np.testing.assert_array_equal(crop.px, [[[0, 0], [68, 65535], [85, 65535]],
                                               [[0, 0], [119, 65535], [136, 65535]],
                                               [[0, 0], [0, 0], [0, 0]]])
        wrapped = T.window(gray, [-1, 0, 4, 3], "wrap")
        np.testing.assert_array_equal(wrapped.px[..., 0], gray.px[:, [2, 0, 1, 2, 0], 0])
        missing = T.window(gray, [3, 0, 5, 1], [444])
        np.testing.assert_array_equal(missing.px[..., 0], [[444, 444]])
        with self.assertRaisesRegex(ValueError, "reflect fill needs the box to overlap"):
            T.window(gray, [3, 0, 5, 1], "reflect")
        self.assertEqual(T.content_box(grayscale_alpha, threshold=32768), None)

    def test_resampling_preserves_declared_precision_and_linear_premultiplication(self):
        pixels = np.array([[[0, 0, 255, 128], [255, 128, 0, 64]]], dtype=np.uint8)
        r = T.Raster(pixels, "RGBA")
        m = [[1, 0, .5], [0, 1, 0], [0, 0, 1]]
        image, facts = T.warp(r, m, (4, 1), filter="bilinear", fill=[64, 128, 200, 32], space="linear")
        self.assertEqual(facts, {"resampler": "opencv float32 bilinear linear premultiplied"})
        np.testing.assert_array_equal(image.px, [[[26, 59, 245, 80], [156, 76, 213, 96],
                                                 [216, 128, 121, 48], [64, 128, 200, 32]]])
        _, facts = T.resize(r, (3, 1), filter="bilinear")
        self.assertEqual(facts, {"filter": "bilinear", "resampler": "pillow 8-bit premultiplied"})
        _, facts = T.resize(r, (3, 1), filter="bilinear", alpha="straight", precision="float")
        self.assertEqual(facts, {"filter": "bilinear", "resampler": "float32 srgb straight"})
        integer, facts = T.resize(r, (4, 3), filter="nearest")
        np.testing.assert_array_equal(integer.px, np.repeat(np.repeat(pixels, 3, axis=0), 2, axis=1))
        self.assertEqual(facts["resampler"], "integer nearest")

        fx = np.array([[[.25, .1, .05, .5], [.25, .1, .05, 0]]], dtype=np.float32)
        with np.errstate(divide="raise", invalid="raise"):
            straight = T._from_float(fx, r, "srgb", "premultiplied")
        np.testing.assert_array_equal(straight, [[[128, 51, 26, 128], [0, 0, 0, 0]]])

    def test_palette_affine_and_point_wrap_keep_pixel_centres(self):
        palette = [0, 0, 0, 255, 128, 0, 0, 255, 128] + [0] * 759
        src = T.Raster(np.array([[[1], [2]]], np.uint8), "P", palette=palette, transparency=0)
        matrix = [[1, 0, 1], [0, 1, 0], [0, 0, 1]]
        result, facts = T.warp(src, matrix, (4, 1), filter="nearest")
        self.assertEqual((result.mode, facts["lossless"]), ("P", True))
        np.testing.assert_array_equal(result.px[..., 0], [[0, 1, 2, 0]])
        notes = []
        mixed, facts = T.warp(src, [[1, 0, .5], [0, 1, 0], [0, 0, 1]], (3, 1),
                              filter="bilinear", notes=notes)
        self.assertEqual(notes, ["palette expanded to RGBA for bilinear resampling"])
        self.assertEqual(facts["resampler"], "opencv float32 bilinear srgb premultiplied")
        np.testing.assert_array_equal(mixed.px, [[[255, 128, 0, 128], [128, 192, 64, 255], [0, 255, 128, 128]]])
        out, _, rec = T.apply(src, [{"op": "wrap", "mode": "shift", "shift": [1, -1]}], points=[[1.5, .5], [.5, .5]])
        self.assertEqual(rec["modulo"], [2, 1])
        self.assertEqual(rec["points"], [[.5, .5], [1.5, .5]])
        np.testing.assert_array_equal(out.px[..., 0], [[2, 1]])
        wrapped, _ = T.warp(src, matrix, (4, 1), filter="nearest", fill="wrap")
        np.testing.assert_array_equal(wrapped.px[..., 0], [[2, 1, 2, 1]])
        self.assertEqual(T.apply_points([[1, 2, 3], [4, 5, 6], [0, 0, 1]], [[2, 4]]), [[13, 34]])
        tracked = T.Raster(np.array([[[25], [200]]], np.uint8), "L")
        _, moved, _ = T.apply(src, [{"op": "wrap", "mode": "shift", "shift": [1, 0]}], mask=tracked)
        np.testing.assert_array_equal(moved.px[..., 0], [[200, 25]])

    def test_context_growth_uses_minimum_side_and_keeps_input_regions(self):
        self.assertEqual(T.context_box([3, 3, 6, 5], (20, 10), context=.5, minimum=8, square=True), [1, 0, 9, 8])
        self.assertEqual(T.context_box([3, 3, 6, 5], (20, 10), margin=[1, 3, 2, 4]), [2, 0, 8, 9])
        self.assertEqual(T.shift_inside([-2, -3, 4, 5], (8, 9), keep=[-1, -1, 3, 3]), [-1, -1, 5, 7])
        raster = T.Raster(np.zeros((6, 6, 4), np.uint8), "RGBA")
        raster.px[2:4, 2:5, 3] = 200
        value, _, record = T.run_op(raster, {"op": "crop", "to": "content", "context": .5})
        self.assertEqual((value.size, record["content"], record["box"]), ((7, 6), [2, 2, 5, 4], [0, 0, 7, 6]))
        padded, _, record = T.run_op(raster, {"op": "pad", "to": [6, 6]})
        self.assertEqual(padded.size, (6, 6))

    def test_layout_respects_max_size_upscale_alignment_and_ground_coordinates(self):
        box = [1, 2, 7, 6]
        self.assertEqual(T.layout(box, [40, 20], max_size=[10, None], axis=3, at_x=12, margin=[1, 2, 3, 4]),
                         ((10, 7), (9, 5), (5 / 3, 5 / 3)))
        self.assertEqual(T.layout(box, [40, 20], mode="width", width=10, axis=3, at_x=12, margin=[1, 2, 3, 4], cell=2),
                         ((6, 4), (10, 8), (1., 1.)))
        self.assertEqual(T.layout(box, [40, 20], mode="none", width=14, upscale=False),
                         ((6, 4), (17, 8), (1., 1.)))
        self.assertEqual(T.layout(box, [12, 20], ground=3, margin=[1, 3, 1, 0], clamp=None)[0], (2, 1))
        self.assertEqual(T.layout(box, [8, 20], region=[0, 0, 8, 12], clamp=None)[0], (8, 5))
        self.assertEqual(T.layout(box, [20, 20], size=[9, 7], axis=3, at_x=9, ground=13, clamp=None),
                         ((9, 7), (6, 6), (1.5, 1.75)))
        r = T.Raster(np.full((4, 6, 4), 200, dtype=np.uint8), "RGBA")
        mask = T.Raster(np.full((4, 6, 1), 255, dtype=np.uint8), "L")
        value, out_mask, info = T.run_op(r, {
            "op": "fit", "canvas": [20, 18], "content": [1, 1, 5, 3], "max_size": [8, None], "axis": "center",
        }, mask)
        self.assertEqual((value.size, out_mask.size, info["placed"], info["axis"]),
                         ((20, 18), (20, 18), [6, 7, 14, 11], 3.))
        self.assertEqual(info["matrix"], [[2., 0., 4.], [0., 2., 5.], [0., 0., 1.]])
        _, _, capped = T.run_op(r, {"op": "fit", "canvas": [20, 18], "upscale": False, "content": "image"})
        self.assertEqual(capped["placed"], [7, 7, 13, 11])

    def test_paste_clips_layer_and_uses_source_over_in_16_bit(self):
        canvas = T.Raster(np.array([[[6000, 30000], [6000, 30000]]], dtype=np.uint16), "LA")
        layer = T.Raster(np.array([[[40000, 32768], [0, 65535]]], dtype=np.uint16), "LA")
        pasted = T.paste(canvas, layer, (1, 0), "over")
        alpha = 32768 + 30000 * (1 - 32768 / 65535)
        luma = (40000 * 32768 + 6000 * 30000 * (1 - 32768 / 65535)) / alpha
        np.testing.assert_array_equal(pasted.px, [[[6000, 30000], [round(luma), round(alpha)]]])
        replace = T.paste(canvas, layer, (-1, 0), "replace")
        np.testing.assert_array_equal(replace.px, [[[0, 65535], [6000, 30000]]])
        for offset in ((2, 0), (0, 1), (-3, 0)):
            np.testing.assert_array_equal(T.paste(canvas, layer, offset).px, canvas.px)

        rgba = T.Raster(np.zeros((2, 2, 4), dtype=np.uint8), "RGBA")
        paint = T.Raster(np.array([[[10, 0, 0, 64], [20, 0, 0, 128]], [[30, 0, 0, 192], [40, 0, 0, 255]]],
                                  dtype=np.uint8), "RGBA")
        np.testing.assert_array_equal(T.paste(rgba, paint, (-1, -1)).px[0, 0], [40, 0, 0, 255])

    def test_16_bit_png_writer_duplicates_gray_and_keeps_alpha(self):
        import cv2

        data = np.array([[[345, 42000], [60000, 512]]], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gray-alpha.png"
            T.save(T.Raster(data, "LA"), path)
            stored = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(stored, [[[345, 345, 345, 42000], [60000, 60000, 60000, 512]]])
            restored = T.load(path)
        np.testing.assert_array_equal(restored.px, [[[345, 345, 345, 42000], [60000, 60000, 60000, 512]]])

    def test_nonquarter_rotate_and_mask_resize_use_default_centers_and_kernels(self):
        r = T.Raster(np.zeros((4, 6, 4), dtype=np.uint8), "RGBA")
        mask = T.Raster(np.array([[0, 10, 40, 120, 180, 220]] * 4, dtype=np.uint8)[..., None], "L")
        _, moved, info = T.apply(r, [{"op": "scale", "factor": 1.5}], mask=mask)
        expected, _ = T.resize(mask, (9, 6), filter="lanczos")
        np.testing.assert_array_equal(moved.px, expected.px)
        self.assertEqual(info["ops"][0]["filter"], "lanczos")

        _, _, info = T.apply(r, [{"op": "rotate", "degrees": 30.}], points=[[3., 2.]])
        np.testing.assert_allclose(info["points"], [[3., 2.]], atol=5e-10)
        square = T.Raster(r.px[:, :4].copy(), "RGBA")
        _, _, explicit = T.apply(square, [{"op": "rotate", "degrees": 90, "center": [1, 2], "filter": "nearest"}],
                                  points=[[1, 2]])
        self.assertEqual(explicit["points"], [[1., 2.]])
        self.assertEqual(explicit["ops"][0]["resampler"], "opencv nearest")

    def test_seam_removal_keeps_alpha_and_quantizes_at_each_native_depth(self):
        values = np.array([[1000, 4000, 5000, 63000], [10000, 30000, 33000, 36000],
                           [55000, 33000, 6000, 8000], [23000, 10000, 15000, 35000]], dtype=np.uint16)
        alpha = np.arange(16, dtype=np.uint16).reshape(4, 4) * 4096
        layers = [
            (T.Raster(np.dstack((values, alpha)), "LA"),
             [[38883, 15983, 0, 38883], [24933, 31271, 30395, 24933],
              [41576, 32487, 13735, 41576], [38883, 15983, 0, 38883]], [.9104, .8969]),
            (T.Raster((np.dstack((values, alpha)) // 257).astype(np.uint8), "LA"),
             [[151, 62, 0, 151], [97, 121, 118, 97], [162, 126, 53, 162], [151, 62, 0, 151]], [.9105, .8963]),
        ]
        for raster, expected, ratios in layers:
            with self.subTest(bits=raster.bits):
                tiled, _, rec = T.apply(raster, [{"op": "wrap", "when": "always"}])
                np.testing.assert_array_equal(tiled.px[..., 0], expected)
                np.testing.assert_array_equal(tiled.px[..., 1], raster.px[..., 1])
                self.assertEqual(rec["seam_band"], {"x": ratios[0], "y": ratios[1], "limit": 1., "needs_repaint": False})
                self.assertEqual((rec["seam"]["h_ratio"], rec["seam"]["v_ratio"]), (0., 0.))
        thin = T.Raster(values[:3, :, None], "L")
        self.assertIsNone(T.seam_band(thin)["y"])
        steps = T.seam_metrics(T.Raster(values[:, :, None], "L"))
        self.assertAlmostEqual(steps["v_ratio"], steps["v_seam"] / steps["v_interior"])

    def test_grid_offset_uses_original_cell_bounds_for_pixels_and_points(self):
        r = T.Raster(np.repeat(np.repeat(np.array([[10, 20], [30, 40]], dtype=np.uint8), 2, axis=0), 2, axis=1)[..., None], "L")
        padded = T.window(r, [-1, -1, 4, 4], [0])
        out, mask, rec = T.apply(padded, [{"op": "grid", "cell": 2, "offset": [1, 1], "upscale": 2}],
                                 mask=padded, points=[[1, 1], [3, 3]])
        self.assertEqual(out.size, (4, 4))
        self.assertEqual(mask.size, (4, 4))
        self.assertEqual(rec["ops"][0]["cell_origin"], [1, 1])
        self.assertEqual(rec["points"], [[0., 0.], [2., 2.]])
        np.testing.assert_array_equal(out.px[..., 0], r.px[..., 0])


class PixelArtWarningTests(unittest.TestCase):
    def test_only_small_pictures_of_few_colours_enlarged_by_the_default_filter_are_named(self):
        from capabilities.transform import run
        art = T.Raster(np.random.default_rng(1).choice(np.uint8([0, 90, 250]), (24, 32, 3)), "RGB")
        photo = T.Raster(np.random.default_rng(1).integers(0, 256, (24, 32, 3), np.uint8), "RGB")
        self.assertTrue(run.soft_pixels(art, [{"op": "scale", "factor": 4}]))
        self.assertTrue(run.soft_pixels(art, [{"op": "flip", "axis": "x"}, {"op": "scale", "size": [128, 96]}]))
        self.assertFalse(run.soft_pixels(photo, [{"op": "scale", "factor": 4}]))
        for op in ({"op": "scale", "factor": 4, "filter": "nearest"}, {"op": "scale", "factor": .5}, {"op": "flip", "axis": "x"}):
            self.assertFalse(run.soft_pixels(art, [op]))


if __name__ == "__main__":
    unittest.main()


class TransformPlanTests(unittest.TestCase):
    def test_points_boxes_and_mask_declarations_preserve_continuous_coordinates(self):
        from capabilities.transform import plan

        step = {"input": "fixture.png", "ops": [{"op": "fit", "canvas": [12, 18], "content": "mask"}],
                "points": [[-.25, 2.5]], "boxes": [[0, 1.5, 12, 4.25]], "mask": "mask.png"}
        self.assertIsNone(plan.validate(step))
        self.assertIsNone(plan.validate({"ops": [{"op": "scale", "factor": .75}], "points": [], "boxes": []}))
        self.assertEqual(plan.outputs(step), {"mask.png": {"type": "image", "deliver": True}})
        self.assertEqual(plan.outputs({"input": "fixture.png"}), {})
        self.assertEqual(plan.route(), {"required": ["input", "ops"]})
        missing = {key: value for key, value in step.items() if key != "mask"}
        with self.assertRaisesRegex(ValueError, "^fit content mask needs the mask input$"):
            plan.validate(missing)
        with self.assertRaises(ValueError):
            plan.validate(step | {"ops": [{"op": "unknown"}]})

    def test_bad_coordinate_types_lengths_and_finite_limits_are_rejected(self):
        from capabilities.transform import plan

        step = {"ops": [{"op": "flip", "axis": "x"}]}
        for field, length in [("points", 2), ("boxes", 4)]:
            for value in [False, "bad", [4], [[1]*(length-1)], [(1,)*length], [[True]*length],
                          [[float("inf")]*length], [[1]*(length+1)]]:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError) as raised:
                    plan.validate(step | {field: value})
                self.assertEqual(str(raised.exception),
                                 f"{field} is a list of {length}-number lists in continuous input coordinates")

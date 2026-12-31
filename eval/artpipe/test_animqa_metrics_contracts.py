"""Deterministic animation QA measurements on small synthetic sprites."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import animqa_metrics as qa


class AnimationMetricContracts(unittest.TestCase):
    def test_frame_uses_premultiplied_color_and_exact_alpha_contact_thresholds(self):
        source = Image.new("RGBA", (4, 3), (190, 23, 17, 0))
        source.putpixel((1, 1), (200, 100, 50, 128))
        source.putpixel((2, 2), (0, 0, 0, 255))
        contact = Image.new("RGB", source.size)
        contact.putpixel((2, 2), (128, 128, 128))
        frame = qa.Frame(source, contact, 128)
        self.assertEqual(frame.rgba[0, 0].tolist(), [0, 0, 0, 0])
        self.assertEqual(frame.rgba[1, 1].tolist(), [100, 50, 25, 128])
        self.assertEqual(frame.gray[0, 0], 0)
        self.assertEqual((frame.area, frame.center, frame.bottom), (2, (2., 2.), 2))
        np.testing.assert_array_equal(np.argwhere(frame.contact), [[2, 2]])
        rgba_contact = Image.new("RGBA", source.size, (0, 0, 0, 0))
        rgba_contact.putpixel((2, 2), (0, 0, 0, 128))
        frame = qa.Frame(source, rgba_contact, 128)
        np.testing.assert_array_equal(np.argwhere(frame.contact), [[2, 2]])
        frame.estimate_contact(2, 1)
        np.testing.assert_array_equal(np.argwhere(frame.contact), [[2, 2]])
        ground_zero = qa.Frame(Image.new("RGBA", (2, 1), (0, 0, 0, 255)), None, 128)
        ground_zero.estimate_contact(0, 1)
        np.testing.assert_array_equal(ground_zero.contact, [[True, True]])

    def test_flow_pads_small_inputs_on_bottom_and_right_and_keeps_native_axes(self):
        for h, w in ((4, 7), (32, 7), (4, 32), (32, 40)):
            a = np.full((h, w), 5, dtype=np.uint8)
            b = np.full((h, w), 9, dtype=np.uint8)

            def solve(first, second, initial):
                self.assertEqual((first.shape, second.shape, initial), ((max(h, 32), max(w, 32)), (max(h, 32), max(w, 32)), None))
                self.assertEqual(first[0, 0], 5)
                self.assertEqual(second[h - 1, w - 1], 9)
                self.assertEqual((first[h - 1, w - 1], first[-1, -1]), (5, 0 if min(h, w) < 32 else 5))
                return np.full((*first.shape, 2), [3., 4.], dtype=np.float32)

            fake = Mock(calc=Mock(side_effect=solve))
            actual = qa._flow(fake, SimpleNamespace(gray=a), SimpleNamespace(gray=b))
            self.assertEqual(actual.shape, (h, w, 2))
            np.testing.assert_array_equal(actual[0, 0], [3., 4.])
            zeros = qa._flow(fake, SimpleNamespace(gray=a), SimpleNamespace(gray=a))
            np.testing.assert_array_equal(zeros, np.zeros_like(actual))
            fake.calc.assert_called_once()

    def test_flow_change_and_plant_matching_use_advected_pixels(self):
        earlier = np.zeros((4, 5, 2), dtype=np.float32)
        current = earlier.copy()
        mask = np.zeros((4, 5), bool)
        mask[0, 0] = mask[3, 4] = True
        earlier[0, 0] = [1., 1.]
        earlier[3, 4] = [2., 2.]
        current[1, 1] = [4., 5.]
        current[3, 4] = [2., 2.]
        self.assertAlmostEqual(qa._change(earlier, current, mask), 4.5)
        self.assertEqual(qa._change(earlier, current, ~np.ones_like(mask)), 0.)
        left = np.zeros((6, 7), bool)
        right = left.copy()
        left[1, 1] = right[3, 2] = right[4, 5] = True
        flow = np.zeros((6, 7, 2), dtype=np.float32)
        flow[1, 1] = [1., 2.]
        self.assertEqual(qa._slide(left, right, flow, False), 1.)
        self.assertAlmostEqual(qa._slide(left, right, flow, True), np.sqrt(5))
        right[4, 5] = False
        self.assertAlmostEqual(qa._slide(left, right, flow, True), np.sqrt(5))

    def test_frame_delta_jitter_and_flow_diagnostic_values(self):
        first = np.array([[[64, 0, 0, 128], [0, 0, 0, 0]]], dtype=np.uint8)
        second = np.array([[[0, 0, 0, 128], [128, 0, 0, 128]]], dtype=np.uint8)
        self.assertAlmostEqual(qa.frame_delta(first, second), (64 + 128 + 128) / (255 * 8))
        points = [(1., 2.), (4., 8.), (5., 6.)]
        self.assertIsNone(qa._jitter(points, 0, False))
        self.assertIsNone(qa._jitter(points, 2, False))
        self.assertIsNone(qa._jitter(points[:2], 0, True))
        self.assertAlmostEqual(qa._jitter(points, 1, False), np.sqrt(17))
        self.assertEqual(qa._round(1.12345654), 1.12346)
        flow = np.array([[[2., 0.], [0., 4.], [-8., 0.], [0., 1.]]], dtype=np.float32)
        heatmap = qa._flow_image(flow, np.array([[True, True, True, False]]))
        self.assertEqual(heatmap.get_flattened_data(), ((127, 22, 22), (106, 180, 32), (45, 255, 255), (0, 0, 0)))

    def test_timing_retains_source_fps_and_checks_intended_holds(self):
        source = SimpleNamespace(fps=20)
        issues = Mock()
        data = qa._timing(source, {"fps": 25, "timing_tolerance_ms": 9.99}, [50, 40], None, issues)
        self.assertEqual(data, {"fps": 25, "source_fps": 20, "durations_ms": [50, 40],
                                "expected_ms": [40., 40.], "measured": True})
        self.assertEqual([call.args for call in issues.call_args_list],
                         [("fps_mismatch", None, 20, 25), ("timing_irregularity", 0, 50, 40.)])
        no_issues = Mock()
        self.assertEqual(qa._timing(source, {"timing_tolerance_ms": 0}, [40, 60], [40, 60], no_issues)["expected_ms"],
                         [40, 60])
        no_issues.assert_not_called()

    def test_spatial_thresholds_scale_at_256_1024_and_4096(self):
        import animqa
        t256 = animqa.scaled_thresholds((256, 256))
        t1024 = animqa.scaled_thresholds((1024, 1024))
        t4096 = animqa.scaled_thresholds((4096, 4096))
        self.assertEqual(t256, {"ground_band_px": 1, "max_slide_px": 1, "max_pivot_jitter_px": 1, "max_flow_jump_px": 1})
        self.assertEqual(t1024, {"ground_band_px": 2, "max_slide_px": 2, "max_pivot_jitter_px": 3, "max_flow_jump_px": 3})
        self.assertEqual(t4096, {"ground_band_px": 8, "max_slide_px": 8, "max_pivot_jitter_px": 12, "max_flow_jump_px": 12})
        # Explicit caller override is preserved at any size.
        self.assertEqual(animqa.scaled_thresholds((4096, 4096), {"max_slide_px": 5})["max_slide_px"], 5)

    def test_seam_uses_wrap_excess_and_both_velocity_joins(self):
        mask = np.ones((1, 1), bool)
        settings = {"max_seam_delta": .25, "max_flow_jump_px": 3.}
        issue = Mock()
        first, last = object(), object()
        with patch.object(qa, "_change", return_value=2.) as change:
            seam = qa._seam([.125, .375, .5], [.5, 1.5, 4.], first, last, mask, settings, issue)
        self.assertEqual(seam, {"delta": .5, "median_delta": .25, "excess_delta": .25, "flow_jump_px": 3.,
                                "flow_in_px": 4., "flow_out_px": 2., "median_flow_change_px": 1.})
        issue.assert_not_called()
        self.assertIs(change.call_args.args[0], last)
        self.assertIs(change.call_args.args[1], first)
        with patch.object(qa, "_change", return_value=5.):
            qa._seam([.125, .375, .75], [.5, 1.5, 4.], first, last, mask, settings, issue)
        self.assertEqual([call.args for call in issue.call_args_list],
                         [("loop_motion_jump", 2, .5, .25), ("loop_flow_jump", 2, 4., 3.)])

    def test_direction_reports_silhouette_and_contact_boundaries_without_false_alarms(self):
        size = (3, 2)
        limit = {"max_pivot_jitter_px": 100, "check_contacts": False, "min_iou": .5, "max_slide_px": 1.,
                 "max_pop": 1.}
        positions = [(0, 0), (3, 0), (6, 0)]
        sheets = [Image.new(mode, (9, 2)) for mode in ("L", "RGB", "RGB")]
        sprites = [Image.new("RGBA", size) for _ in range(3)]
        sprites[0].paste((10, 20, 30, 255), (0, 0, 2, 1))
        sprites[1].putpixel((0, 0), (10, 20, 30, 255))
        explicit = [Image.new("L", size, 255) for _ in range(3)]
        frames = [qa.Frame(im, contact, 128) for im, contact in zip(sprites, explicit)]
        issues = Mock()
        with patch.object(qa, "_flow", return_value=np.zeros((2, 3, 2), dtype=np.float32)), \
                patch.object(qa, "_slide", side_effect=[1., 1.25]), patch.object(qa, "_delta", side_effect=[.1, .5]):
            result = qa._direction(frames, [(1., 1.)] * 3, False, True, limit, issues, sheets, positions)
        self.assertEqual(result["transitions"], [
            {"from": 0, "to": 1, "iou": .5, "delta": .1, "slide_px": 1.},
            {"from": 1, "to": 2, "iou": 0., "delta": .5, "slide_px": 1.25},
        ])
        self.assertEqual((result["pop"], result["peak_frame"]), (.2, 2))
        self.assertEqual([row["centroid_px"] for row in result["frames"]], [(1., .5), (.5, .5), None])
        self.assertEqual([call.args for call in issues.call_args_list],
                         [("silhouette_pop", 1, 0., .5), ("foot_slide", 1, 1.25, 1.)])  # a clip may end on nothing
        self.assertEqual([sheets[2].getpixel(at) for at in [(0, 0), (3, 0), (6, 0)]],
                         [(32, 255, 151), (255, 76, 44), (32, 255, 151)])
        full = qa.Frame(Image.new("RGBA", size, (0, 0, 0, 255)), None, 128)
        with patch.object(qa, "_flow", return_value=np.zeros((2, 3, 2), dtype=np.float32)):
            qa._direction([full] * 3, None, False, False, limit, issues, sheets, positions)
        self.assertEqual(issues.call_args.args, ("full_frame_silhouette", None, 6, None))
        with patch.object(qa, "_flow", return_value=np.zeros((2, 3, 2), dtype=np.float32)), \
                patch.object(qa, "_delta", side_effect=[.125, .875, .5]), patch.object(qa, "_seam", return_value={}):
            looped = qa._direction([full] * 3, None, True, False, limit, issues, sheets, positions)
        self.assertEqual((looped["pop"], looped["peak_frame"]), (.375, 2))

    def test_atlas_pivot_tracks_split_by_direction_and_respect_page_width(self):
        size = (241, 2)
        source = SimpleNamespace(count=34, size=size, loop=False, fps=20, pivots=[(.25, .5)] * 34,
                                 durations=None, images=lambda: iter([Image.new("RGBA", size)] * 34))
        options = {"directions": 2, "alpha_threshold": 1, "timing_tolerance_ms": 0, "check_contacts": False,
                   "pivots": [(0., .5)] * 17 + [(1., .5)] * 17}
        received = []

        def direction(frames, pivots, loop, rendered, options, issue, sheets, positions):
            received.append((pivots, positions))
            issue("fixture", 1, .123456, .5)
            return {}

        with patch.object(qa, "_direction", side_effect=direction):
            report, sheets = qa.analyze(source, None, options)
        self.assertEqual((report["frames_per_direction"], report["rows_per_direction"], report["columns"], report["contacts"]),
                         (17, 2, 16, "off"))
        self.assertEqual([sheet.size for sheet in sheets], [(3856, 8)] * 3)
        self.assertEqual([r[0] for r in received], [[(0., 1.)] * 17, [(241., 1.)] * 17])
        self.assertEqual([r[1][-1] for r in received], [(0, 2), (0, 6)])
        self.assertEqual(report["issues"], [
            {"code": "fixture", "direction": 0, "frame": 1, "value": .12346, "limit": .5},
            {"code": "fixture", "direction": 1, "frame": 1, "value": .12346, "limit": .5},
        ])

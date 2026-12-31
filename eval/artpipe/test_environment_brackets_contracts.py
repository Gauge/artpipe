"""Linear bracket decoding, registration and orientation-aware stitching."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.environment import brackets


class EnvironmentBracketContracts(unittest.TestCase):
    def test_decoder_uses_srgb_channel_order_for_uint8_and_uint16(self):
        for dtype, white, dark in ((np.uint8, 255, 10), (np.uint16, 65535, 2650)):
            frame = np.array([[[white, dark, 0, white]]], dtype=dtype)
            with self.subTest(dtype=dtype), patch.object(cv2, "imread", return_value=frame) as read:
                result = brackets.decode(Path("fixture.png"))
                read.assert_called_once_with("fixture.png", cv2.IMREAD_UNCHANGED)
            np.testing.assert_allclose(result, [[[0., dark / white / 12.92, 1.]]], atol=1e-8)
            frame[0, 0, 3] = 0
            with patch.object(cv2, "imread", return_value=frame), self.assertRaisesRegex(ValueError, "^Use opaque brackets$"):
                brackets.decode("fixture.png")
        for frame in (None, np.zeros((2, 2), np.uint8), np.zeros((2, 2, 3), np.float32)):
            with self.subTest(frame=frame), patch.object(cv2, "imread", return_value=frame), \
                    self.assertRaisesRegex(ValueError, "^Use RGB 8 or 16-bit sRGB brackets$"):
                brackets.decode("fixture.png")

    def test_registration_normalizes_exposure_and_picks_nearest_tied_shift(self):
        h = w = 296
        ref = np.tile(np.linspace(.1, .9, w, dtype=np.float32)[None, :, None], (h, 1, 3))
        moving = .5 * ref
        scores = np.zeros((97, 97), dtype=np.float32)
        scores[44, 51] = scores[49, 46] = .75
        with patch.object(cv2, "GaussianBlur", side_effect=lambda gray, *_: np.zeros_like(gray)) as blur, \
                patch.object(cv2, "matchTemplate", return_value=scores) as match:
            dx, dy, score = brackets.translation(ref, moving, .5)
        self.assertEqual((dx, dy, score), (2, -1, .75))
        first, second, mode = match.call_args.args
        self.assertEqual((first.shape, second.shape, mode), ((296, 296), (200, 200), cv2.TM_CCOEFF_NORMED))
        np.testing.assert_allclose(first, np.sqrt(ref[..., 0]), atol=1e-7)
        np.testing.assert_allclose(second, np.sqrt(ref[48:248, 48:248, 0]), atol=1e-7)
        self.assertEqual([item.args[1:] for item in blur.call_args_list], [((0, 0), 1.5)] * 2)
        with patch.object(cv2, "matchTemplate", side_effect=AssertionError("no template when radius is zero")):
            self.assertEqual(brackets.translation(ref[:4, :4], moving[:4, :4], 2.), (0, 0, None))
        with patch.object(cv2, "matchTemplate", side_effect=AssertionError("no template for uniform reference")):
            self.assertEqual(brackets.translation(np.ones_like(ref), moving, 2.), (0, 0, None))
        # A stronger moving exposure is compared against the boosted reference.
        with patch.object(cv2, "GaussianBlur", side_effect=lambda gray, *_: np.zeros_like(gray)), \
                patch.object(cv2, "matchTemplate", return_value=scores) as match:
            self.assertEqual(brackets.translation(moving, ref, 2.)[:2], (2, -1))
        np.testing.assert_allclose(match.call_args.args[0], np.sqrt(ref[..., 0]), atol=1e-7)
        np.testing.assert_allclose(match.call_args.args[1], np.sqrt(ref[48:248, 48:248, 0]), atol=1e-7)
        small = ref[:12, :12]
        tie = np.zeros((5, 5), dtype=np.float32)
        tie[2, 0] = tie[2, 3] = .75
        with patch.object(cv2, "cvtColor", side_effect=[np.indices((12, 12))[1].astype(float)] * 2), \
                patch.object(cv2, "GaussianBlur", side_effect=lambda gray, *_: np.zeros_like(gray)), \
                patch.object(cv2, "matchTemplate", return_value=tie):
            self.assertEqual(brackets.translation(small, small, 1.), (-1, 0, .75))
        exact_detail = np.tile(np.array([-1e-5, 1e-5]), (6, 4))
        scores = np.zeros((3, 3), dtype=np.float32)
        scores[1, 1] = 1.
        with patch.object(cv2, "cvtColor", side_effect=[np.indices((6, 8))[1].astype(float), exact_detail]), \
                patch.object(cv2, "GaussianBlur", side_effect=lambda gray, *_: np.zeros_like(gray)), \
                patch.object(cv2, "matchTemplate", return_value=scores):
            self.assertEqual(brackets.translation(ref[:6, :8], moving[:6, :8], 1.), (0, 0, 1.))

    def test_merge_aligns_brackets_and_records_saturation_darkness_and_conflicts(self):
        h, w = 8, 16
        aligned = [np.full((h, w, 3), v, dtype=np.float32) for v in (.2, .45, .86)]
        for frame in aligned:
            frame[3, 4] = 1.
            frame[6, 6] = 0.
        for frame, v in zip(aligned, (.1, .9, .35)):
            frame[4, 5] = v
        frames = [np.roll(aligned[0], (-1, -1), axis=(0, 1)), aligned[1], np.roll(aligned[2], (1, 1), axis=(0, 1))]
        with patch.object(brackets, "translation", side_effect=[(1, 1, .5), (-1, -1, .75)]) as move:
            merged, mask, info = brackets.merge(frames, [-1., 0., 1.], True)
        self.assertEqual([c.args[2] for c in move.call_args_list], [.5, 2.])
        self.assertEqual(info, {"width": 16, "height": 8, "reference": 1, "frames": [
            {"ev": -1., "shift_px": [1, 1], "score": .5, "saturated_pixels": 1, "black_pixels": 1},
            {"ev": 0., "shift_px": [0, 0], "score": 1., "saturated_pixels": 1, "black_pixels": 1},
            {"ev": 1., "shift_px": [-1, -1], "score": .75, "saturated_pixels": 1, "black_pixels": 1},
        ]})
        self.assertEqual([np.argwhere(flag).tolist() for flag in mask.transpose(2, 0, 1)],
                         [[[3, 4]], [[4, 5]], [[6, 6]]])
        np.testing.assert_allclose(merged[[2, 3, 4, 6], [2, 4, 5, 6], 0], [.3427 / .79, 2., .9, 0.], atol=1e-7)
        np.testing.assert_allclose(merged[[0, 7], [0, 15], 0],
                                   [(.2025 + .0602) / .59, (.08 + .2025) / .65], atol=1e-7)
        with patch.object(brackets, "translation", side_effect=[(1, 1, .5), (-1, -1, .75)]):
            still, _, _ = brackets.merge(frames, [-1., 0., 1.], False)
        np.testing.assert_allclose(still[[2, 2, 2], [0, 1, 15], 0], [
            (.2025 + .0602) / .59, .3427 / .79, (.08 + .2025) / .65,
        ], atol=1e-7)
        with self.assertRaisesRegex(ValueError, "^Brackets must be at least 8x8$"):
            brackets.merge([frames[0][:7]], [0.], False)

    def test_merge_uses_half_stop_motion_gate_and_exact_interval_contact(self):
        low = np.full((8, 8, 3), .3, dtype=np.float32)
        high = np.full((8, 8, 3), .48, dtype=np.float32)
        low[0, 0] = low[0, 1] = 0.
        low[0, 2] = 1.
        low[1, 1] = .25
        interval = np.float32((np.float32(.25) + np.float32(.004)) * np.sqrt(2.))
        high[1, 1] = interval + np.float32(.004)
        with patch.object(brackets, "translation", return_value=(0, 0, 1.)):
            merged, mask, info = brackets.merge([low, high], [1., 1.], False)
        self.assertEqual((info["frames"][0]["black_pixels"], info["frames"][0]["saturated_pixels"]), (2, 1))
        self.assertTrue(mask[2, 2, 1])
        self.assertFalse(mask[1, 1, 1])
        np.testing.assert_allclose(merged[2, 2], [.15, .15, .15])

    def test_project_returns_continuous_pixel_centres_for_roll_and_rejects_back_rays(self):
        rays = np.array([[0., 0., -1.], [.8, 0., -1.], [0., .4, -1.], [0., 0., 1.], [0., 0., 0.]])
        u, v, weight = brackets.project(rays, [0., 0., 30., 90.], (8, 12))
        np.testing.assert_allclose(u, [5.5, 5.5 + 2.4 * np.sqrt(3), 4.3, 5.5, 5.5], atol=1e-6)
        np.testing.assert_allclose(v, [3.5, 1.1, 3.5 - 1.2 * np.sqrt(3), 3.5, 3.5], atol=1e-6)
        np.testing.assert_allclose(weight, [1., 1., 1., 0., 0.], atol=1e-6)
        _, _, near_edge = brackets.project(np.array([[.88, 0., -1.]]), [0., 0., 0., 90.], (8, 12))
        np.testing.assert_allclose(near_edge, [.6], atol=1e-6)
        _, _, near_edge = brackets.project(np.array([[0., .55, -1.]]), [0., 0., 0., 90.], (8, 12))
        np.testing.assert_allclose(near_edge, [.875], atol=1e-6)

    def test_stitch_prefers_unclipped_overlap_and_reports_disagreement_and_holes(self):
        width = 4
        shape = (2, width)
        y, x = np.indices(shape, dtype=np.float32)
        left = np.full((*shape, 3), .25, np.float32)
        right = np.full((*shape, 3), .4, np.float64)
        left[0, 0] = .8
        right[0, 1] = .05
        right[0, 2] = .25 * np.sqrt(2.) + .01
        flag_left = np.zeros(left.shape, bool)
        flag_right = np.zeros(left.shape, bool)
        flag_left[0, 0, 0] = True
        flag_left[1, 0, 0] = True
        flag_right[0, 1, 2] = True
        step = {"width": width, "exposures": [0.], "brackets": ["a.png", "b.png"],
                "directions": [[0., 0., 0., 90.], [90., 0., 0., 90.]]}
        data = [(left, flag_left, {"reference": 0}), (right, flag_right, {"reference": 0})]

        def map_pixels(rays, direction, size):
            weight = np.full(shape, .5 if direction[0] else .75, np.float32)
            if direction[0]:
                weight[1, 0] = 0.
            return x.ravel(), y.ravel(), weight.ravel()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(brackets, "decode", side_effect=lambda path: path.name) as decode, \
                    patch.object(brackets, "merge", side_effect=data), \
                    patch.object(brackets, "project", side_effect=map_pixels), \
                    np.errstate(divide="raise", invalid="raise"):
                actual, report = brackets.stitch(step, root, root.joinpath)
            self.assertEqual([call.args[0].name for call in decode.call_args_list], ["a.png", "b.png"])
            np.testing.assert_allclose(actual[0, :, 0],
                                       [.4, .25, (.1875 + .5 * right[0, 2, 0]) / 1.25, .31], atol=1e-7)
            self.assertEqual(report, {"stacks": [{"direction": d, "reference": 0} for d in step["directions"]],
                                      "ghost_pixels": 4, "highlight_pixels": 1, "shadow_pixels": 0})
            with Image.open(root / "ghost.png") as ghost:
                self.assertEqual(ghost.get_flattened_data(), (0, 0, 0, 255, 0, 255, 255, 255))
            with patch.object(brackets, "decode"), patch.object(brackets, "merge", side_effect=data), \
                    patch.object(brackets, "project", return_value=(x.ravel(), y.ravel(), np.zeros(8, np.float32))):
                with self.assertRaisesRegex(ValueError, "^8 panorama pixels uncovered"):
                    brackets.stitch(step, root, root.joinpath)

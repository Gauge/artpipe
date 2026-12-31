import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from eval.artpipe.blocks.cutout import rim_trial


class CutoutRimTrialTests(unittest.TestCase):
    def test_strands_crops_sparse_soft_pixels_with_context(self):
        from types import SimpleNamespace

        rgb = np.full((512, 512, 3), 100, np.uint8)
        alpha = np.zeros((512, 512), np.uint8)
        alpha[31:36, 30] = 128
        alpha[31:36, 31:40] = 255
        seen = []

        def estimate(pixels, guide):
            seen.append(pixels.shape)
            return np.full_like(pixels, .75)

        with patch("cutout.matting_library", return_value=SimpleNamespace(estimate_foreground_ml=estimate)):
            result = rim_trial.multilevel(rgb, alpha)
        self.assertEqual(seen, [(84, 79, 3)])
        self.assertEqual(int(np.sum(result[..., 0] == 191)), 5)
        np.testing.assert_array_equal(result[..., 3], alpha)

    def test_hidden_source_colour_is_never_used_as_ground(self):
        rgb = np.zeros((80, 96, 4), np.uint8)
        rgb[20:60, 20:60] = (90, 150, 30, 128)
        for hidden in ((0, 0, 0), (255, 0, 255)):
            rgb[rgb[..., 3] == 0, :3] = hidden
            with patch("cutout.matting_library") as library:
                result = rim_trial.multilevel(rgb, rgb[..., 3])
            library.assert_not_called()
            np.testing.assert_array_equal(result[20:60, 20:60], rgb[20:60, 20:60])
            self.assertFalse(result[0].any())

    def test_binary_matte_preserves_opaque_rgb_without_estimator(self):
        source = np.full((12, 16, 3), (170, 43, 16), np.uint8)
        alpha = np.zeros((12, 16), np.uint8)
        alpha[3:9, 3:13] = 255
        result = rim_trial.multilevel(source, alpha)
        np.testing.assert_array_equal(result[alpha == 255, :3], source[alpha == 255])
        np.testing.assert_array_equal(result[..., 3], alpha)
        self.assertFalse(result[alpha == 0].any())

    def test_plate_recovers_coverage_from_the_source_mixture(self):
        fg = np.full((12, 16, 3), (222, 140, 88), np.uint8)
        plate = np.full_like(fg, (10, 60, 130))
        alpha = np.zeros((12, 16), np.uint8)
        alpha[:, 4:12] = 255
        alpha[:, 3] = 160
        source = plate.copy()
        source[:, 4:12] = fg[:, 4:12]
        source[:, 3] = (116, 100, 109)
        with patch.object(rim_trial, "join", return_value=(Image.fromarray(plate), None, None, {})):
            result, _, _ = rim_trial.plate_fit(source, alpha, fg, plate)
        self.assertLessEqual(np.abs(result[:, 3, 3].astype(int) - 128).max(), 1)
        np.testing.assert_array_equal(result[alpha == 255, :3], fg[alpha == 255])
        self.assertFalse(result[alpha == 0].any())

    def test_cells_remove_backing_colour_without_changing_matching_subject(self):
        source = np.full((16, 20, 3), (38, 145, 33), np.uint8)
        alpha = np.zeros((16, 20), np.uint8)
        alpha[4:12, 4:16] = 255
        source[4:12, 5:16] = (172, 74, 20)
        source[7:9, 8:12] = (38, 145, 33)
        result = rim_trial.cell_candidate(source, alpha)
        self.assertFalse(result[4:12, 4].any())
        np.testing.assert_array_equal(result[7:9, 8:12, :3], source[7:9, 8:12])
        self.assertEqual({0, 255}, set(np.unique(result[..., 3])))

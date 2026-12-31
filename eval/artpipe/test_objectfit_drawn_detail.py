import unittest

import numpy as np

from capabilities.objectfit.wrap_module.drawn_detail import bleed, bury_ends, detail


class DrawnDetail(unittest.TestCase):
    def test_filter_margin_includes_four_pixels_and_preserves_seam(self):
        rgb = np.zeros((15, 15, 3), dtype=np.uint8)
        rgb[6:9, 6:9] = 100
        rgb[6] = np.where(rgb[6] > 0, 77, 0)
        mask = rgb[:, :, 0] > 0
        out = bleed(rgb, mask)
        np.testing.assert_array_equal(out[mask], rgb[mask])
        np.testing.assert_array_equal(out[2:7, 7], 77)
        self.assertEqual(out[1, 7, 0], 0)

    def test_detail_rejects_a_broad_cast_and_limits_displacement(self):
        rgb = np.full((80, 120, 3), 90.0, np.float32)
        rgb += np.arange(120, dtype=np.float32)[None, :, None]
        rgb[:, 58:63] -= 65
        paint, height = detail(rgb, np.ones(rgb.shape[:2], bool), 0.004)
        self.assertLess(abs(paint[20, 28, 0] - paint[20, 92, 0]), 1.0)
        self.assertGreater(paint[20, 45, 0] - paint[20, 60, 0], 45.0)
        self.assertLessEqual(np.max(abs(height)), 0.006001)
        self.assertLess(height[20, 60], 0)

    def test_arc_disappears_below_support_without_moving_center(self):
        q = np.zeros((21, 3))
        q[:, 0] = np.linspace(-0.3, 0.3, 21)
        out = bury_ends(q, 0.24, 0.022, 0.035)
        self.assertLess(abs(out[:, 0]).max(), 0.24)
        np.testing.assert_allclose(out[4:17], q[4:17])
        np.testing.assert_allclose(out[[0, -1], 2], -0.022)
        self.assertTrue(np.all(np.diff(out[:, 0]) > 0))

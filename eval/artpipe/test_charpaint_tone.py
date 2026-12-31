"""Continuity on a lit cylinder and protection at view changes."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.charpaint import palette  # noqa: E402


class ShadedPaint(unittest.TestCase):
    def test_soft_cylinder_gradient(self):
        x = np.arange(-100, 101, dtype="f")
        z = np.sqrt(130**2 - x**2)
        points = np.column_stack([x, x * 0, z])
        depth = np.full((1024, 1024), -1e5, "f")
        depth[:, 412:613] = z
        image = np.full((1024, 1024, 3), 128, np.uint8)
        image[:, 412:613] = (x + 128)[:, None]
        result, _ = palette.transfer(
            points, points / 130, points * 0 + 90, {0: (depth, image)}, False
        )
        # The drawing is smooth even across boundaries of the learned swatches.
        np.testing.assert_allclose(result[10:-10, 0], x[10:-10] + 128, atol=1)
        self.assertLess(np.diff(result[10:-10, 0]).max(), 1.5)

    def test_corner_shares_light_but_not_a_second_line(self):
        # The first camera wins a tie. The second sees a narrow dark stripe
        # beside this patch, and 20 levels more light across the fabric.
        p = np.array([[0, 0, 0]], "f")
        n = np.array([[1, 0, 1]], "f") / np.sqrt(np.float32(2))
        image = np.full((1024, 1024, 3), 110, np.uint8)
        depth = np.zeros((1024, 1024), "f")
        side = image + 20
        side[:, 514] = 0
        views = {0: (depth, image), 90: (depth, side)}
        tones = []
        weight, drawn, ink = palette.observations(p, n, views, tones=tones)
        result = drawn.copy()
        palette.shade(p, n, p, result, drawn, weight, ink < 0, tones)
        self.assertGreater(result[0, 0], 113)
        self.assertLess(result[0, 0], 121)

    def test_hidden_neighbour_smooths_shades_not_foreign_materials(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], "f")
        n = np.tile([0, 0, 1], (3, 1)).astype("f")
        result = np.repeat(np.array([[90], [110], [240]], "f"), 3, axis=1)
        palette.shade(p, n, p, result, p, np.zeros(3, "f"), np.zeros(3, bool), [])
        self.assertLess(result[1, 0] - result[0, 0], 8)
        self.assertAlmostEqual(result[2, 0], 240, places=3)


class Overlap(unittest.TestCase):
    def cylinder(self):
        side = np.full((1024, 1024), -1e5, "f")
        u = np.arange(-100, 101, dtype="f")
        d = np.sqrt(100**2 - u**2)
        side[112:912, 412:613] = d
        front = side.copy()
        image = np.full((*side.shape, 3), [32, 70, 160], np.uint8)
        points = np.column_stack([d, u * 0, -u])
        return side, front, image, points

    def test_shifted_sleeve(self):
        side, front, image, p = self.cylinder()
        front_image = image.copy()
        side[300:560, 480:544] = 190
        front[300:560, 662:702] = 32
        image[300:560, 493:557] = [240, 90, 20]
        front_image[300:560, 662:702] = [240, 90, 20]
        views = {0: (front, front_image), 90: (side, image)}
        # At 90 degrees the painted bar slips 13 pixels to the right
        # of the foreground bar. The exposed coat must stay blue.
        for flat in (False, True):
            got, _ = palette.transfer(p, p / 100, p * 0 + 90, views, flat)
            self.assertLess(got[:, 0].max(), 40)
        # The left edge of the hand now sees coat, and must abstain.
        hand = np.array([[190, 0, 30], [190, 0, 0]], "f")
        wt, _, _ = palette.observations(hand, np.array([[1, 0, 0]] * 2, "f"), views)
        np.testing.assert_equal(wt, [0, 1])

    def test_no_crossing_no_change(self):
        side, front, image, p = self.cylinder()
        self.assertIsNone(palette.crossing(side, front > -1e4, image))
        image[:, 512:] = [80, 90, 20]
        from unittest.mock import patch

        views = {0: (front, image), 90: (side, image)}
        actual, _ = palette.transfer(p, p / 100, p * 0 + 90, views, True)
        with patch.object(palette, "crossing", return_value=None):
            old, _ = palette.transfer(p, p / 100, p * 0 + 90, views, True)
        self.assertEqual(old.tobytes(), actual.tobytes())

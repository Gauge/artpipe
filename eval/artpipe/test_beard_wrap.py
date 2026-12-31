"""The beard stays tied to the skin it grows on."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from beard_wrap import on_skin, signed_clearance  # noqa: E402


class Wrap(unittest.TestCase):
    def test_each_hair_point_is_tied_to_the_triangle_below_it(self):
        skin = .01*np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .5], [1, 1, .5]])
        tri = np.array([[0, 1, 2], [1, 3, 2], [3, 4, 2]])
        points = np.array([skin[tri[0]].mean(0), skin[tri[1]].mean(0), skin[1]])
        ties = on_skin(skin, tri, points)
        np.testing.assert_allclose(np.asarray(ties.sum(1)).ravel(), 1)
        np.testing.assert_allclose(ties @ skin, points, atol=1e-9)
        # The hair goes where the skin below it goes.
        moved = skin+[0, .01, .02]
        np.testing.assert_allclose(ties @ moved, points+[0, .01, .02], atol=1e-9)
        with self.assertRaisesRegex(ValueError, "left the skin"):
            on_skin(skin, tri, points+[0, 0, .05])

    def test_clearance_is_signed(self):
        p = .01*np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        tri = np.array([[0, 1, 2], [1, 3, 2]])
        for h in (.003, -.001):
            gap, _ = signed_clearance(p, tri, p+[0, 0, h])
            np.testing.assert_allclose(gap, h)

    def test_patch_jump_ignores_uncovered_skin(self):
        from beard_proof import patch_jump
        image = np.full((64, 64, 4), 100., dtype=float)
        visible = np.ones((64, 64), bool)
        image[:, :16] = 200
        visible[:, :16] = False
        image[:, 32:] = 110
        self.assertEqual(patch_jump(image.reshape(-1, 4), visible.ravel(), 16), 10)

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import item_course as curve  # noqa: E402


class CourseTests(unittest.TestCase):
    def test_loop(self):
        p = np.array([[0, 0], [2, 0], [2, 1], [0, 1]])
        np.testing.assert_allclose(curve.perimeter(p), [0, 1 / 3, 1 / 2, 5 / 6])
        for n in (4, 5, 6):
            a = curve.basis([0, 1], n)
            np.testing.assert_allclose(a[0], a[1], atol=1e-12)

    def test_curved_rim_ignores_covering_edges(self):
        t = np.arange(180) / 180
        for unit in (1.0, 0.001):
            truth = unit * (13 * np.cos(2 * np.pi * t) - 6 * np.sin(4 * np.pi * t))
            y = truth.copy()
            y[::9] += 200 * unit
            w = np.ones_like(t)
            w[11:28] = 0
            c = curve.fit(t, y, w)
            np.testing.assert_allclose(curve.basis(t) @ c, truth, atol=0.6 * unit)

    def test_no_support(self):
        with self.assertRaises(ValueError):
            curve.fit([0, 0.2, 0.4, 0.8], [1, 2, 3, 4], [0] * 4)

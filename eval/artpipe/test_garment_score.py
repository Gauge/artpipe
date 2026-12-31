"""The measuring tool must see each fault it was made for, on shapes whose answer is known."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/dev"), str(ROOT / "tools/artpipe")]
import garment_score as tool


def tube(radius, low, high, start=0., stop=360., n=72, m=24):
    """An open tube around +Y; with less than 360 degrees it has a slit. Angle 0 is the +Z front."""
    ring = np.radians(np.linspace(start, stop, n + 1))
    y = np.linspace(low, high, m + 1)
    points = np.stack([np.tile(radius * np.sin(ring), m + 1), np.repeat(y, n + 1), np.tile(radius * np.cos(ring), m + 1)], 1)
    a = (np.arange(m)[:, None] * (n + 1) + np.arange(n)).ravel()
    tris = np.concatenate([np.stack([a, a + 1, a + n + 2], 1), np.stack([a, a + n + 2, a + n + 1], 1)])
    points, back = np.unique(np.round(points, 6), axis=0, return_inverse=True)
    return points, back.reshape(-1)[tris]


def both(a, b):
    return np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1] + len(a[0])])


class GarmentScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dummy = tube(.15, 0, 1.7)
        cls.coat = tube(.2, .5, 1.4, 25, 335)                # 50 degrees open in front

    def score(self, garment, truth=None):
        return tool.score(garment, self.dummy, truth or self.coat, size=200)

    def test_the_true_garment_has_no_fault(self):
        report = self.score(self.coat)
        self.assertEqual((report["outline_worst"], report["dummy_showing"], report["opening_kept"]), (1, 0, 1))
        self.assertEqual((report["pieces"], report["open_rims"], report["inside_dummy"]), (1, 1, 0))
        self.assertLess(max(report["extra_mm"] + report["missing_mm"]), 8)          # the spacing of the samples

    def test_a_coat_closed_in_front_keeps_its_outline_but_loses_its_opening(self):
        report = self.score(tube(.2, .5, 1.4))
        self.assertGreater(report["outline_worst"], .95)
        self.assertLess(report["opening_kept"], .1)
        self.assertGreater(report["extra_mm"][1], 20)
        self.assertEqual(report["open_rims"], 2)

    def test_cloth_inside_the_dummy_lets_the_dummy_show(self):
        report = self.score(tube(.145, .5, 1.4, 25, 335))
        self.assertGreater(report["dummy_showing"], .95)
        self.assertGreater(report["inside_dummy"], .95)

    def test_a_short_coat_and_loose_crumbs_are_named(self):
        report = self.score(both(tube(.2, .8, 1.4, 25, 335), tube(.004, 1.5, 1.51, n=6, m=1)))
        self.assertLess(report["outline_mean"], .75)
        self.assertGreater(report["missing_mm"][1], 100)
        self.assertEqual((report["pieces"], report["crumbs"]), (2, 1))

    def test_the_front_is_at_plus_z_and_the_nearest_surface_wins(self):
        patch = tube(.2, .9, 1.1, -20, 20)
        low, high = self.dummy[0].min(0), self.dummy[0].max(0)
        for yaw, seen in ((0, True), (180, False)):
            view = tool.View(yaw, low, high, 200)
            self.assertEqual(bool((view.depth(*patch)[0] > view.depth(*self.dummy)[0]).any()), seen)

    def test_drawn_outlines_score_without_a_known_shape(self):
        low, high = np.minimum(self.dummy[0].min(0), self.coat[0].min(0)), np.maximum(self.dummy[0].max(0), self.coat[0].max(0))
        view = tool.View(0, low, high, 200)
        drawn = view.depth(*self.coat)[0] > view.depth(*self.dummy)[0] + tool.NEAR
        report = tool.score(self.coat, self.dummy, masks={0: drawn}, size=200)
        self.assertEqual(report["angles"][0]["outline"], 1)
        self.assertNotIn("extra_mm", report)


if __name__ == "__main__":
    unittest.main()

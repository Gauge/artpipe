"""Exact distance weights used to continue photographed surface tone."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from workbench import frompicture  # noqa: E402


class PicturePerformance(unittest.TestCase):
    def test_tone_distance_stops_only_after_the_weight_is_exactly_one(self):
        points = np.column_stack(([0., .5, 2., 8.4, 9., 9.1, 35.], np.zeros((7, 2))))
        seen = points[:, 0] == 0
        distance = cKDTree(points[seen]).query(points)[0]
        expected = 1 - np.exp(-.5 * distance ** 2)
        actual = frompicture.away_from_seen(points, seen, 1., threads=1)
        np.testing.assert_array_equal(actual, expected)

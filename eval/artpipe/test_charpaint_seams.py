"""Surface ownership across neighbouring drawings of one piece of cloth."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.charpaint import seams  # noqa: E402


class DrawingBorders(unittest.TestCase):
    def setUp(self):
        x, y = np.indices((96, 160)).reshape(2, -1)
        self.p = np.column_stack([x, y, x * 0]).astype("f")
        self.n = np.zeros_like(self.p)
        self.n[:, 2] = 1
        # The side sees the same cloth a little brighter and bluer.
        front = (x < 48) & ~((abs(x - 21) <= 1) & (abs(y - 50) <= 1))
        self.rgb = np.where(front[:, None], [86, 111, 132], [104, 132, 159]).astype("f")
        self.tones = []
        for mask, val in [(front, [86, 111, 132]), (~front, [104, 132, 159])]:
            idx = np.flatnonzero(mask | (abs(x - 48) < 15))
            self.tones.append(
                (
                    idx,
                    mask[idx],
                    np.full(len(idx), 0.8),
                    None,
                    np.broadcast_to(val, (len(idx), 3)),
                )
            )
        self.tones.extend(
            [
                (
                    np.array([], int),
                    np.array([], bool),
                    np.array([]),
                    None,
                    np.empty((0, 3)),
                )
            ]
            * 2
        )
        self.line = x == 46
        self.rgb[self.line] = 10

    def test_light_matches_without_second_stripe_or_face_change(self):
        x, y, _ = self.p.T
        old = self.rgb.copy()
        seams.match(self.p, self.tones, self.rgb, self.line)
        mid = (y == 50) & (x == 47)
        side = (y == 50) & (x == 48)
        self.assertLess(np.linalg.norm(self.rgb[mid] - self.rgb[side]), 10)
        np.testing.assert_array_equal(self.rgb[y > 120], old[y > 120])
        np.testing.assert_array_equal(self.rgb[self.line], old[self.line])
        self.assertGreater(self.rgb[~self.line].min(), 70)

    def test_island_returns_to_neighbour_but_stripe_stays(self):
        x, y, _ = self.p.T
        old = self.rgb.copy()
        seams.feather(
            self.p, self.n, self.p * 0, self.rgb, np.ones(len(x)), self.tones, self.line
        )
        at = (x == 21) & (y == 50)
        self.assertLess(self.rgb[at, 0].item(), 100)
        np.testing.assert_array_equal(self.rgb[self.line], old[self.line])
        np.testing.assert_array_equal(self.rgb[y > 120], old[y > 120])


class GarmentLight(unittest.TestCase):
    def test_inner_wall_not_outer_shell(self):
        from capabilities.charpaint import lining
        from capabilities.charpaint.projection import SIZE

        # Two thin walls, each with opposite inner and outer normals.
        row = np.linspace(-120, 120, 256)
        p = np.column_stack([row, row * 0, row * 0 + 150]).astype("f")
        n = np.zeros_like(p)
        n[:, 2] = 1
        points = np.vstack([p, p - [0, 0, 6], -p, -p + [0, 0, 6]]).astype("f")
        normals = np.vstack([n, -n, -n, n])
        depth = np.full((SIZE, SIZE), 150, "f")
        alpha = lining.layers(
            points,
            normals,
            {0: (depth, None), 180: (depth, None)},
        )
        rgb = np.ones_like(points) * 195
        drawn = np.ones_like(rgb) * 61
        drawn[256:300] = 240
        lining.fill(rgb, alpha, drawn, np.ones(len(rgb)), np.zeros(len(rgb), bool))
        np.testing.assert_allclose(rgb[alpha == 1], 61)
        np.testing.assert_allclose(rgb[:256], 195)
        self.assertGreater((alpha == 1).sum(), 480)

    def test_separate_metal_and_leather(self):
        from capabilities.charpaint import lining

        light = np.repeat([155.0, 72.0], 256).astype("f")
        rgb = np.repeat(light[:, None], 3, axis=1)
        rgb[256:] += [30, -12, -18]
        bias = np.repeat([32.0, -16.0], 256)
        tones = []
        ids = np.arange(len(light))
        for i in range(4):
            shift = bias if i else bias * 0
            tones.append(
                (
                    ids,
                    np.full(len(ids), i == 0),
                    np.ones_like(light),
                    light + shift,
                    rgb + shift[:, None],
                )
            )
        lining.balance(tones, rgb.copy(), np.zeros_like(light))
        np.testing.assert_allclose(tones[1][-1], rgb, atol=0.1)

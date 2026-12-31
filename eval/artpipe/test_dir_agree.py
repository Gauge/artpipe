"""Rules every turntable keeps, on a lopsided solid seen from all sides."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import dir_agree

BOXES = [((-30, 26), (-8, 8), (0, 40), 90), ((18, 40), (-5, 5), (30, 62), 200), ((-34, -28), (-3, 12), (20, 30), 40)]


def view(turn, size=160):
    """Boxes as an orthographic camera sees them from a little above."""
    picture, depth = np.zeros((size, size, 4), np.uint8), np.full((size, size), -np.inf)
    points = []
    for (x0, x1), (y0, y1), (z0, z1), tone in BOXES:
        x, y, z = (a.ravel() for a in np.meshgrid(np.arange(x0, x1, .5), np.arange(y0, y1, .5), np.arange(z0, z1, .5)))
        points.append(np.stack([x, y, z, tone + y]))
    x, y, z, tone = np.concatenate(points, axis=1)
    c, s = np.cos(turn), np.sin(turn)
    across, away = x * c - y * s, x * s + y * c
    column, row = np.rint(size / 2 + across).astype(int), np.rint(size * .7 - z * .87 - away * .5).astype(int)
    order = np.argsort(-away)
    picture[row[order], column[order]] = np.stack([tone, tone / 2, 255 - tone, tone * 0 + 255], 1)[order].clip(0, 255)
    return picture


def measure(picture):
    ys, xs = np.nonzero(picture[..., 3])
    return dict(x=(xs.min() + xs.max() + 1) / 2, width=float(np.ptp(xs) + 1), height=float(np.ptp(ys) + 1), bottom=float(ys.max() + 1))


def codes(pictures, names=None):
    names = names or [f"dir_{i:02d}" for i in range(len(pictures))]
    return {p[0] for p in dir_agree.problems(names, [measure(p) for p in pictures], pictures)}


class AgreementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.views = [view(i * np.pi / 4) for i in range(8)]

    def changed(self, i, picture):
        return [picture if k == i else p for k, p in enumerate(self.views)]

    def test_true_views_agree_in_any_order_of_naming(self):
        self.assertEqual(codes(self.views), set())
        self.assertEqual(codes(self.views[::2]), set())
        down_left_right_up = [self.views[k] for k in (0, 2, 6, 4)]
        self.assertEqual(codes(down_left_right_up), set())
        self.assertEqual(codes(down_left_right_up, ["down", "left", "right", "up"]), set())

    def test_one_view_moved_narrowed_or_used_twice_is_named(self):
        side = self.views[1]
        self.assertIn("opposite_centre", codes(self.changed(1, np.roll(side, 11, 1))))
        narrow = np.zeros_like(side)
        narrow[:, 40:120] = side[:, ::2]
        self.assertIn("opposite_width", codes(self.changed(1, narrow)))
        self.assertIn("same_picture", codes(self.changed(1, self.views[3])))

    def test_height_and_ground_count_only_under_a_level_camera(self):
        def flat(x, w, h, bottom):
            return dict(x=x, width=w, height=h, bottom=bottom)
        level = [flat(80, 40, 60, 100), flat(80, 20, 60, 100), flat(80, 40, 60, 100), flat(80, 20, 60, 100)]
        names, pictures = list("abcd"), [np.random.default_rng(i).integers(1, 255, (8, 8, 4), np.uint8) for i in range(4)]
        found = lambda views: {p[0] for p in dir_agree.problems(names, views, pictures)}
        self.assertEqual(found(level), set())
        self.assertEqual(found([*level[:3], flat(80, 20, 60, 92)]), {"ground_alone"})
        self.assertEqual(found([*level[:3], flat(80, 20, 50, 100)]), {"height_alone"})
        tilted = [flat(80, 40, 61, 117), flat(80, 20, 89, 128), flat(80, 40, 61, 117), flat(80, 20, 63, 126)]
        self.assertEqual(found(tilted), set())

    def test_a_round_thing_may_look_alike_from_every_side(self):
        self.assertEqual(codes([self.views[0]] * 8) - {"opposite_centre"}, set())

    def test_opposites_come_from_the_names(self):
        self.assertEqual(dir_agree.pairings(["S", "SW", "W", "NW", "N", "NE", "E", "SE"]), [[(0, 4), (1, 5), (2, 6), (3, 7)]])
        self.assertEqual(dir_agree.pairings(["down", "left", "right", "up"]), [[(0, 3), (1, 2)]])
        self.assertEqual(len(dir_agree.pairings(["a", "b", "c", "d"])), 3)
        self.assertEqual(dir_agree.pairings(["a", "b", "c"]), [])


if __name__ == "__main__":
    unittest.main()

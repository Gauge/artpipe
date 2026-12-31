import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(Path(__file__).resolve().parent)]
try:
    import numpy as np
    import sewn
    import tailor
    from test_tailor import barrel
    MISSING = ""
except ImportError as error:
    MISSING = str(error)

THICK = .003


def round_about(points):
    return np.hypot(points[:, 0], points[:, 2])


@unittest.skipIf(MISSING, MISSING)
class Sewn(unittest.TestCase):
    """All parts on a round piece of cloth, 20 cm in radius and open at 0.5 m and 1.2 m."""

    @classmethod
    def setUpClass(cls):
        cls.points, cls.quads = barrel(.2, .5, 1.2, 60, 100)
        cls.base = sewn.Base(cls.points, cls.quads, THICK)

    def looks_out(self, points, quads):
        way = tailor.normals(points, quads) * points * [1, 0, 1]
        return (way.sum(1) > 0).mean()

    def test_a_waistband_has_its_width_and_lies_on_the_cloth(self):
        rim = sewn.edge(self.points, self.quads, np.array([0, 2., 0]))
        points, quads, cover = sewn.laid(self.base, rim, .046, closed=True)
        self.assertAlmostEqual(np.ptp(points[:, 1]), .046, delta=.002)
        self.assertGreater(round_about(points).min(), .2 + THICK - .0005)
        self.assertLess(round_about(points).max(), .2 + THICK + .002)
        self.assertEqual(self.looks_out(points, quads), 1)
        cut, left = sewn.cut_under(self.points, self.quads, cover, .010, True)
        self.assertAlmostEqual(cut[:, 1].max(), 1.2 - .046 + .010, delta=.003)          # nothing doubled below it
        self.assertEqual(len(tailor.rims(left)), 2)

    def test_a_rolled_cuff_is_doubled(self):
        rim = sewn.edge(self.points, self.quads, np.array([0, 0., 0]))
        points, quads, cover = sewn.turned(self.base, rim, .028, .070, height=.009, closed=True)
        out = round_about(points)
        self.assertAlmostEqual(points[out > .2 + .008, 1].max(), .570, delta=.004)      # the outer layer
        self.assertAlmostEqual(points[out < .2, 1].max(), .528, delta=.004)             # the inner one
        self.assertLess(out.min(), .2 - THICK + .0005)
        self.assertEqual(len(tailor.rims(quads)), 2)
        cut, _ = sewn.cut_under(self.points, self.quads, cover, closed=True)
        self.assertAlmostEqual(cut[:, 1].min(), .528, delta=.003)

    def test_a_collar_turns_down_outside_and_stays_open(self):
        turn = np.linspace(-np.pi / 2 + .3, 3 * np.pi / 2 - .3, 200) + np.pi          # open at the front
        line = np.stack([.2 * np.cos(turn), np.full(200, 1.2), .2 * np.sin(turn)], 1)
        points, quads, _ = sewn.turned(self.base, line, .035, [(0, .09), (.5, .046), (1, .09)])
        self.assertEqual(len(tailor.rims(quads)), 1)
        out = round_about(points) > .2 + .001
        self.assertAlmostEqual(1.2 - points[out, 1].min(), .09, delta=.012)             # the points
        back = out & (points[:, 2] * line[100, 2] > .19 * abs(line[100, 2]))
        self.assertAlmostEqual(1.2 - points[back, 1].min(), .046, delta=.006)

    def test_a_strip_with_a_button(self):
        line = np.stack([np.zeros(30), np.linspace(1.15, .6, 30), np.full(30, .2)], 1)
        points, quads, _ = sewn.laid(self.base, line, .038, towards=np.array([1., 0, 0]))
        self.assertAlmostEqual(np.ptp(np.arctan2(points[:, 0], points[:, 2])) * .2, .038, delta=.002)
        self.assertEqual(self.looks_out(points, quads), 1)
        points, quads = sewn.button(self.base, np.array([0, .9, .2]), .011, over=THICK + sewn.AIR)
        self.assertEqual(len(tailor.rims(quads)), 0)                                    # a closed solid
        self.assertAlmostEqual(points[:, 2].min(), .2 + THICK + sewn.AIR, delta=.0005)
        self.assertAlmostEqual(np.ptp(points[:, 1]), .011, delta=.0005)

    def test_a_front_is_cut_open_as_drawn(self):
        cam = tailor.Camera(0, [0, .85, 0], 400, 400)
        place = lambda x, y: (200 + 400 * x, 200 - 400 * (y - .85))      # noqa: E731
        points, quads = sewn.open_front(self.points, self.quads, cam, [place(-.06, 1.3), place(-.06, 1.2), place(0, 1.05), place(.06, 1.2), place(.06, 1.3)])
        front = points[points[:, 2] > .15]
        inside = (np.abs(front[:, 0]) < .06 * (front[:, 1] - 1.05) / .15 - .003) & (front[:, 1] > 1.05)
        self.assertFalse(inside.any())
        self.assertLess(np.linalg.norm(front - [0, 1.05, .2], axis=1).min(), .003)      # the point of the V
        self.assertAlmostEqual(points[points[:, 2] < -.1, 1].max(), 1.2, delta=1e-6)

    def test_a_hem_goes_to_its_line_over_what_is_worn_below(self):
        room = tailor.Room(*barrel(.1, 0, 1.4, 60, 40, caps=True))
        block, faces = barrel(.03, .3, .62, 20, 24, caps=True)
        block = block + [0, 0, .19]             # sticks out in front, higher than the hem
        self.assertGreater(room(np.array([[0, .5, .19]]))[0], .05)
        room.wear(block, faces)
        self.assertLess(room(np.array([[0, .5, .19]]))[0], 0)
        wanted = lambda p: p * [1, 0, 1] + np.stack([0 * p[:, 0], .56 + .3 * p[:, 2], 0 * p[:, 0]], 1)      # noqa: E731
        points = sewn.hang(self.points, self.quads, np.array([0, .5, 0]), wanted, 1., room, .005)
        rim = min(tailor.rims(self.quads), key=lambda r: self.points[r, 1].mean())
        self.assertGreater(points[rim[points[rim, 2].argmax()], 1], .6)
        self.assertLess(points[rim[points[rim, 2].argmin()], 1], .515)
        self.assertGreater(room(points).min(), .003)
        self.assertTrue(np.allclose(points[self.points[:, 1] > 1.], self.points[self.points[:, 1] > 1.]))


if __name__ == "__main__":
    unittest.main()

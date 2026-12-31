import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import surface  # noqa: E402


def mail(h=400, w=300):
    """a figure in grey mail with blue sleeves, a strap across it"""
    y, x = np.mgrid[:h, :w]
    a = np.full((h, w, 3), 180.)
    figure = (x > 50) & (x < 250) & (y > 10) & (y < 390)
    a[figure] = 95 + 35. * (((x // 4 + y // 4) % 2)[figure])[:, None]
    sleeve = figure & ((x < 85) | (x > 215))
    a[sleeve] = (40, 60, 95)
    off = figure & (np.abs(x - y * .5 - 50) < 14)
    b = a.copy()
    b[off] = (110, 65, 35)
    return a, b, figure, sleeve, off


class Surface(unittest.TestCase):
    def test_an_old_hem_is_measured_and_led_away(self):
        pic, cloth, old = np.full((400, 200, 3), 200.), np.zeros((400, 200), bool), np.zeros((400, 200), bool)
        cloth[80:380, 40:160], old[190:380, 40:160] = True, True
        pic[cloth] = 40
        new = cloth & (np.arange(400)[:, None] < 203)                    # the drawn edge lies below the edge of the label
        pic[cloth & ~new] = 85
        pic[201:204, 40:160] = 10
        pic[150:156, 60:140] = 8                                         # a fold above it
        self.assertGreater(surface.hem_seen(pic, cloth, old, new, 1), .9)
        out = surface.level_hem(surface.level_hem(pic, cloth, old, 40, new, 1), cloth, old, 40, new, 1)
        self.assertLess(surface.hem_seen(out, cloth, old, new, 1), .05)
        self.assertTrue((out[~cloth] == pic[~cloth]).all() and (out[215:] == pic[215:]).all())
        self.assertLess(np.abs(out[80:150] - pic[80:150]).max(), 6)
        self.assertLess(out[151:155, 60:140].mean(), 30)

    def test_even_cloth_has_no_hem(self):
        pic, cloth, old = np.full((400, 200, 3), 200.), np.zeros((400, 200), bool), np.zeros((400, 200), bool)
        cloth[80:380, 40:160], old[190:380, 40:160] = True, True
        pic[cloth] = 60
        self.assertEqual(surface.hem_seen(pic, cloth, old), 0)
        self.assertTrue((surface.level_hem(pic, cloth, old, 40) == pic).all())

    def setUp(self):
        self.true, self.cur, self.figure, self.sleeve, self.off = mail()
        self.beside = self.figure & ~surface.near(self.off, 3)

    def share(self, pic):
        return surface.strange(self.cur, pic, self.off, self.figure, self.beside)[0]

    def test_the_same_surface_is_no_stranger_another_colour_or_pattern_is(self):
        self.assertLess(self.share(self.true), .1)
        blue, quilt = self.cur.copy(), self.cur.copy()
        blue[self.off] = (40, 60, 190)
        y, x = np.mgrid[:400, :300]
        quilt[self.off] = (150, 140, 105)
        quilt[self.off & ((x + y) % 30 < 3)] = (90, 80, 60)
        self.assertGreater(self.share(blue), .8)
        self.assertGreater(self.share(quilt), .6)

    def test_a_new_thing_in_the_place_is_marked_and_filled_with_the_cloth_round_it(self):
        y, x = np.mgrid[:400, :300]
        plain = np.where(self.figure[..., None], np.float64((40, 60, 95)), 180.)
        cur, kinds = plain.copy(), self.figure * 1
        cur[self.off] = (110, 65, 35)
        self.assertFalse(surface.foreign(cur, plain, self.off, self.figure, self.beside, kinds)[0].any())
        clasp, pic = self.off & (y > 180) & (y < 200), plain.copy()
        pic[clasp] = (225, 220, 210)
        got = surface.foreign(cur, pic, self.off, self.figure, self.beside, kinds)[0]
        self.assertGreater(got[clasp].mean(), .7)
        self.assertEqual((got & ~surface.near(clasp, 8)).sum(), 0)
        filled, done = surface.calm(pic, surface.near(got, 4) & self.figure, self.figure, kinds)
        self.assertTrue(done[clasp].mean() > .9 and np.abs(filled - plain)[clasp].mean() < 6)
        self.assertFalse(surface.calm(self.cur, self.off, self.figure & ~self.sleeve, kinds)[1].any())      # mail is no plain cloth

    def test_a_colour_the_garment_has_elsewhere_is_no_new_thing(self):
        y, x = np.mgrid[:400, :300]
        cur, kinds = np.where(self.figure[..., None], np.float64((40, 60, 95)), 180.), self.figure * 1
        light = self.figure & (y > 300)                                 # far from the place the same coat is lit
        cur[light] = (85, 110, 150)
        pic, spot = cur.copy(), self.off & (y > 120) & (y < 160)
        cur[self.off] = (110, 65, 35)
        pic[spot] = (85, 110, 150)
        self.assertTrue(surface.foreign(cur, pic, self.off, self.figure, self.beside)[0].any())
        self.assertFalse(surface.foreign(cur, pic, self.off, self.figure, self.beside, kinds)[0].any())

    def test_what_was_never_seen_beside_it_is_not_judged(self):
        self.assertEqual(surface.strange(self.cur, self.true, self.off, self.figure, self.beside & False)[0], 0)

    def test_the_surface_runs_on_sharply_and_nothing_else_changes(self):
        got = surface.go_on(self.cur, surface.near(self.off, 2) & self.figure, self.beside, self.sleeve * 1)
        self.assertLess(self.share(got), .15)
        rest = ~surface.near(self.off, 2) | ~self.figure
        self.assertEqual(np.abs(got - self.cur)[rest].max(), 0)
        middle = self.off & ~surface.near(self.sleeve, 8)
        self.assertGreater(got[middle].std(), .7 * self.true[middle].std())
        self.assertGreater(got[self.off & self.sleeve][:, 2].mean(), got[self.off & self.sleeve][:, 0].mean() + 30)

    def test_without_anything_beside_it_there_is_nothing_to_continue(self):
        with self.assertRaises(ValueError):
            surface.go_on(self.cur, self.off, self.beside & False)


if __name__ == "__main__":
    unittest.main()

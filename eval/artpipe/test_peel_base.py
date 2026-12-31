"""The finished bald figure of peel.py: feet, back, throat, hands and waist."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import peel_base as pb  # noqa: E402
import peel_views  # noqa: E402

YY, XX = np.mgrid[:1000, :600].astype("float32")
GREY, GROUND, SKIN = np.float32((140, 141, 143)), np.full((1000, 600, 3), 200., "float32"), np.float32((205, 150, 125))
RAY = lambda m: pb.edge(m, False)


def side(back):
    """a figure that looks to the left, its back at back(y)"""
    return (XX > 250) & (XX <= back(YY)) & (YY >= 40) & (YY < 960)


class Feet(unittest.TestCase):
    def test_torn_toes_become_one_smooth_form_and_the_leg_stays(self):
        leg = (np.abs(XX - 300) < 30) & (YY > 40) & (YY < 950)
        foot = (XX > 200) & (XX < 331) & (YY > 915) & (YY < 950)
        torn = (leg | foot) & ~((XX < 240) & (np.abs((YY - 915) % 12 - 6) < 3))
        out, zone = pb.feet(torn, torn)
        self.assertTrue((out[:880] == torn[:880]).all())
        rows = out[922:943, 205:320]
        self.assertGreater(rows.mean(), .97)                         # no gap is left
        front = pb.edge(out, True)[922:943]
        self.assertLess(np.abs(np.diff(front)).max(), 4)
        self.assertLess(front.max() - 200, 12)                       # it keeps its length

    def test_two_feet_never_grow_together(self):
        both = (np.abs(np.abs(XX - 300) - 40) < 34) & (YY > 500) & (YY < 950) | (np.abs(XX - 300) < 74) & (YY > 40) & (YY < 500)
        out, _ = pb.feet(both, both)
        self.assertFalse(out[900:945, 298:302].any())


class Nape(unittest.TestCase):
    def test_a_nib_goes_and_a_plain_nape_stays(self):
        plain = side(lambda y: 380 + np.maximum(0, (y - 170) * .5))
        torn = plain | (np.abs(YY - 160) < 4) & (XX <= 385) & (XX > 300)
        out, zone = pb.nape(torn, 200, False)
        self.assertLess(np.abs(RAY(out) - RAY(plain))[125:200].max(), 3)
        self.assertTrue((out[200:] == torn[200:]).all())
        pic = np.where(torn[..., None], SKIN, GROUND)
        pic[156:165, 378:386] = 60                                   # a dark rest at the nib
        laid = pb.reskin(pic, out, zone, GROUND, torn & (pic[..., 0] > 100))
        self.assertTrue((laid[~out] == 200).all())
        self.assertLess(np.abs(laid[140:180][out[140:180]] - SKIN).max(), 3)
        same, none = pb.nape(plain, 200, False)
        self.assertTrue((same == plain).all())
        self.assertFalse(none.any())


class Back(unittest.TestCase):
    ROWS = 150, 480

    def cloth(self, gap):
        return side(lambda y: 400 + gap + 0 * y)

    def test_a_hump_and_a_dent_follow_the_even_line_of_the_shirt(self):
        body = side(lambda y: 394 + 14 * np.exp(-((y - 200) / 25) ** 2) - 14 * np.exp(-((y - 330) / 40) ** 2))
        gap = pb.back_gap(body, self.cloth(0), self.ROWS, False)
        out, _ = pb.back(body, self.cloth(0), self.ROWS, False, gap)
        self.assertGreater(np.ptp(RAY(body)[180:360]), 20)
        self.assertLess(np.ptp(RAY(out)[180:360]), 4)
        self.assertTrue((out[490:] == body[490:]).all())
        self.assertTrue((RAY(out)[180:360] < RAY(self.cloth(0))[180:360]).all())      # inside the cloth
        turned = pb.back(body[:, ::-1], self.cloth(0)[:, ::-1], self.ROWS, True, gap)[0]
        self.assertLess(np.abs(RAY(turned[:, ::-1]) - RAY(out))[180:360].max(), 2)

    def test_a_looser_shirt_makes_nobody_fatter(self):
        body = side(lambda y: 390 + 0 * y)
        gap = pb.back_gap(body, self.cloth(0), self.ROWS, False)
        self.assertLess(np.abs(RAY(pb.back(body, self.cloth(0), self.ROWS, False, gap)[0]) - RAY(body))[160:480].max(), 1.1)

    def test_a_robe_says_nothing_of_the_back(self):
        body = side(lambda y: 390 + 0 * y)
        robe = side(lambda y: 420 + 30 * np.sin(y / 60))
        out, zone = pb.back(body, robe, self.ROWS, False, pb.back_gap(body, robe, self.ROWS, False))
        self.assertTrue((out == body).all() and not zone.any())


class Throat(unittest.TestCase):
    def test_no_tube_below_the_line_and_the_jaw_stays(self):
        front = lambda y: np.where(y < 200, 300, np.maximum(200, 300 - (y - 200) * 1.5))
        body = (XX >= front(YY)) & (XX < 420) & (YY >= 40) & (YY < 960)      # straight down to 200, then out
        jaw = (XX > 230) & (XX < 330) & (YY > 100) & (YY < 185)
        out, _ = pb.throat(body | jaw, jaw, 170, True)
        self.assertTrue(out[jaw].all())
        line = pb.edge(out & ~jaw, True)[172:240]
        self.assertTrue((np.diff(line) <= .5).all())                 # always further out, never back
        self.assertLess(line[28], 296)                               # the tube is gone where it was longest
        self.assertTrue((out[250:] == body[250:]).all())


class Hands(unittest.TestCase):
    def test_what_the_hand_encloses_is_hand_and_a_cuff_beside_it_is_not(self):
        hand = (np.abs(XX - 300) < 30) & (np.abs(YY - 500) < 40)
        hole = (np.abs(XX - 300) < 6) & (np.abs(YY - 480) < 6)
        notch = (np.abs(XX - 315) < 5) & (YY > 459) & (YY < 472)
        flap = (np.abs(XX - 345) < 12) & (np.abs(YY - 470) < 5)
        out = pb.whole_hand(hand & ~hole & ~notch, hand | flap)
        self.assertTrue(out[hole].all() and out[notch & hand].all())
        self.assertFalse(out[flap & ~hand].any())

    def test_a_grey_hand_or_a_third_hand_is_refused_in_the_finished_base(self):
        trunk = (np.abs(XX - 300) < 60) & (YY > 100) & (YY < 700)
        one, two = ((np.abs(XX - x) < 14) & (YY > 500) & (YY < 560) for x in (150, 450))
        pic = np.where(trunk[..., None], GREY, GROUND)
        pic[one | two] = SKIN
        look = lambda p, h: pb.hands_wrong(h, peel_views.stub(p, h, trunk, GROUND))
        self.assertEqual(look(pic, one | two), [])
        grey = pic.copy()
        grey[(np.abs(XX - 174) < 7) & (YY > 515) & (YY < 550)] = GREY
        self.assertEqual(look(grey, one | two), ["a grey hand of the dummy shows beside the drawn one"])
        third = (np.abs(XX - 200) < 14) & (YY > 500) & (YY < 560)
        pic[third] = SKIN
        self.assertEqual(look(pic, one | two | third), ["3 hands show"])
        self.assertEqual(pb.hands_wrong(one & False, 0), [])


class Waist(unittest.TestCase):
    def test_a_lump_goes_and_the_arm_stays(self):
        trunk = (np.abs(XX - 300) < 60) & (YY > 100) & (YY < 900)
        arm = (np.abs(XX - 200) < 12) & (YY > 150) & (YY < 500) | (XX > 188) & (XX < 260) & (np.abs(YY - 160) < 12)
        hand = (np.abs(XX - 200) < 14) & (YY >= 500) & (YY < 560)
        lump = (np.abs(XX - 364) < 8) & (YY > 400) & (YY < 450)
        off = pb.lumps(trunk | arm | hand | lump, trunk, hand, trunk | arm | lump)
        self.assertGreater(off[lump & ~pb.near(trunk, 1.5)].mean(), .99)
        self.assertFalse(off[arm | hand | trunk].any())


class Paint(unittest.TestCase):
    def test_a_moved_outline_leaves_no_old_line(self):
        old = side(lambda y: 400 + 0 * y)
        new = side(lambda y: 400 + 12 * np.exp(-((y - 300) / 30) ** 2))
        rim = np.clip(1 - pb.nd.distance_transform_edt(old) / 2.6, 0, 1)[..., None] * .8
        pic = np.where(old[..., None], GREY * (1 - rim) + np.float32((34, 36, 42)) * rim, GROUND)
        out, m = pb.reform(pic, old, new, pb.near(new != old, 3), GROUND, old)
        self.assertTrue((m == new).all())
        self.assertLess(np.abs(out[300, 380:407] - GREY).max(), 6)   # even where the outline was
        self.assertLess(out[300, 409:413].mean(-1).min(), 95)                    # and the new one is drawn
        back, m = pb.reform(out, new, old, pb.near(new != old, 3), GROUND, new)
        self.assertGreater(back[300, 402:414].min(), 195)            # what goes becomes ground


if __name__ == "__main__":
    unittest.main()

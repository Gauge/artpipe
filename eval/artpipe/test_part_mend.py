"""A torn figure mask is mended where the picture shows cloth, and only there."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import part_mend

SKY, CLOTH = (120, 170, 220), (170, 30, 40)


class MendTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((300, 300, 3), SKY, np.uint8)
        self.rgb[40:260, 60:240] = CLOTH
        self.rgb[140:170, 90:98] = SKY                         # a real opening
        self.whole = np.all(self.rgb == CLOTH, axis=2)
        self.torn = self.whole.copy()
        self.torn[250:262, 100:106] = self.torn[200:210, 150:158] = self.torn[60:64, 200:230] = False

    def test_tears_close_and_real_openings_stay(self):
        self.torn[20:22, 20:22] = True                          # a crumb out in the sky
        out, facts = part_mend.mend(self.rgb, self.torn)
        self.assertGreater(out[self.whole].mean(), 0.999)
        self.assertEqual(int((out & ~self.whole).sum()), 0)
        self.assertEqual(facts["specks_px"], 4)
        self.assertGreater(facts["closed_px"], 250)

    def test_a_hole_that_looks_like_the_backdrop_stays_open_whatever_the_figure_wears(self):
        self.rgb[:] = CLOTH
        out, facts = part_mend.mend(self.rgb, self.torn)
        self.assertEqual((int((out != self.torn).sum()), facts["closed_px"]), (0, 0))

    def test_other_people_and_clear_pixels_are_never_taken(self):
        others = np.zeros(self.torn.shape, bool)
        others[200:210, 150:158] = True
        alpha = np.full(self.torn.shape, 255, np.uint8)
        alpha[60:64, 200:230] = 0
        out, _ = part_mend.mend(self.rgb, self.torn, others=others, alpha=alpha)
        self.assertFalse(out[200:210, 150:158].any() or out[60:64, 200:230].any())
        self.assertTrue(out[251:259, 101:105].all())

    def test_a_tear_closes_before_a_backdrop_of_nearly_the_same_colour(self):
        self.rgb[~self.whole] = (188, 50, 62)
        out, _ = part_mend.mend(self.rgb, self.torn)
        self.assertTrue(out[201:209, 151:157].all())

    def test_a_gap_behind_a_drawn_outline_stays_open(self):
        white = (250, 250, 250)                               # line art: white shirts before a wall that is white near them
        self.rgb[:] = (20, 20, 20)
        self.rgb[60:240, 100:200] = white
        mask = np.zeros(self.torn.shape, bool)
        mask[40:260, 60:140] = mask[40:260, 160:240] = mask[40:60, 60:240] = True
        self.rgb[mask] = white
        self.rgb[60:260, 137:140] = self.rgb[60:260, 160:163] = self.rgb[57:60, 137:163] = 0
        out, _ = part_mend.mend(self.rgb, mask)
        self.assertLess(out[70:230, 143:157].mean(), 0.02)

    def test_a_gap_with_ink_on_both_sides_stays_open_though_a_thing_like_the_cloth_shows_in_it(self):
        self.torn = self.whole.copy()
        self.torn[180:260, 146:154] = False                    # legs, and a red gate far behind them
        self.rgb[180:260, 146:154] = (140, 34, 44)
        out, _ = part_mend.mend(self.rgb, self.torn)
        self.assertTrue(out[184:240, 148:152].all())           # nothing drawn round it: a stain on the cloth
        self.rgb[177:260, 143:146] = self.rgb[177:260, 154:157] = self.rgb[177:180, 143:157] = 0
        out, _ = part_mend.mend(self.rgb, self.torn)
        self.assertFalse(out[184:240, 148:152].any())

    def test_an_empty_mask_and_a_whole_one_come_back_as_they_were(self):
        for mask in (np.zeros(self.torn.shape, bool), self.whole):
            out, _ = part_mend.mend(self.rgb, mask)
            self.assertTrue((out == mask).all())


if __name__ == "__main__":
    unittest.main()

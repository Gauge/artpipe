"""Along the border of what goes and what stays the draft decides; what the draft lost of the staying thing does not go."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import stay_rim  # noqa: E402

GROUND, COAT, RED = (150, 170, 190), (60, 110, 70), (200, 60, 50)


def scene():
    """A green coat (right) behind a red one (left); its outline reaches 5 px into the red. The draft shows the coat whole."""
    noise = np.random.default_rng(3).integers(-3, 4, (600, 800, 3))
    source = np.full((600, 800, 3), GROUND, int)
    source[100:, 300:] = COAT
    draft = source.copy()
    source[100:, 200:400] = RED
    goes, stays = np.zeros((2, 600, 800), bool)
    goes[100:, 200:395] = True
    stays[100:, 395:] = True
    return [np.clip(a + noise, 0, 255).astype(np.uint8) for a in (source, draft)] + [goes, stays]


class StayRimTest(unittest.TestCase):
    def test_the_rim_of_what_goes_leaves_the_staying_outline(self):
        source, draft, goes, stays = scene()
        free, held, _ = stay_rim.loose(source, draft, stays, goes)
        self.assertTrue(free[110:590, 395:400].all())
        self.assertFalse(free[:, 412:].any())           # there both agree
        self.assertFalse(held.any())

    def test_shade_that_it_threw_leaves_too(self):
        source, draft, goes, stays = scene()
        source[250:450, 400:520] = (source[250:450, 400:520] * .45).astype(np.uint8)
        free, held, _ = stay_rim.loose(source, draft, stays, goes)
        self.assertGreater(free[255:445, 400:515].mean(), .98)
        self.assertFalse(held.any())

    def test_a_line_that_both_show_a_little_apart_comes_from_one_side(self):
        source, draft, goes, stays = scene()
        for y in range(110, 590):                       # a light, slanting line at the border, 2 px further in the draft
            x = 397 + (y - 110) // 240
            source[y, x:x + 2] = 235
            draft[y, x + 2:x + 4] = 235
        free, _, lines = stay_rim.loose(source, draft, stays, goes)
        self.assertTrue(lines.any())
        for y in range(120, 580):
            x = 397 + (y - 110) // 240
            self.assertFalse(free[y, x:x + 4].any(), y)

    def test_a_strap_that_the_draft_lost_is_held(self):
        source, draft, goes, stays = scene()
        source[300:316, 250:400] = draft[300:316, 450:600]             # an arm's width of the coat over the red one
        draft[300:316, 200:300] = GROUND
        draft[300:316, 300:400] = GROUND
        goes[300:316, 250:395], stays[300:316, 250:395] = False, True
        free, held, _ = stay_rim.loose(source, draft, stays, goes)
        self.assertGreater(held[302:314, 255:385].mean(), .8)
        self.assertLess(free[302:314, 255:385].mean(), .2)

    def test_another_pattern_on_the_neighbour_is_held(self):
        source, draft, goes, stays = scene()
        source[250:400, 400:480] = (90, 150, 60)
        source[250:400, 560:640] = draft[250:400, 560:640] = (90, 150, 60)
        free, held, _ = stay_rim.loose(source, draft, stays, goes)
        self.assertGreater(held[260:390, 412:470].mean(), .9)

    def test_an_answer_that_it_stays_holds_to_its_last_pixel(self):
        source, draft, goes, stays = scene()
        source[250:450, 400:520] = (source[250:450, 400:520] * .45).astype(np.uint8)
        firm = np.zeros_like(stays)
        firm[250:450, 395:530] = True
        free, _, _ = stay_rim.loose(source, draft, stays, goes, firm=firm)
        self.assertFalse((free & firm).any())
        self.assertGreater(free[500:590, 395:399].mean(), .95)

    def test_a_neighbour_that_the_draft_lost_stays_whole(self):
        source, draft, goes, stays = scene()
        draft[100:, 300:] = GROUND
        for items in ((), [stays]):
            free, held, _ = stay_rim.loose(source, draft, stays, goes, items=items)
            self.assertFalse(free.any())
            self.assertGreater(held[110:590, 396:].mean(), .95)

    def test_a_thin_line_of_another_colour_at_the_border_is_no_rim(self):
        for width in (1, 2, 4):
            source, draft, goes, stays = scene()
            source[150:500, 395:395 + width] = (30, 34, 38)
            free, held, _ = stay_rim.loose(source, draft, stays, goes)
            self.assertFalse(free[152:498, 395:395 + width].any(), width)
            self.assertTrue(held[152:498, 395:395 + width].all(), width)

    def test_a_narrow_neighbour_without_a_place_where_both_agree_is_held(self):
        source, draft, goes, stays = scene()
        stays[:] = False
        stays[150:500, 395:403] = True
        source[150:500, 395:403], draft[150:500, 395:403] = (30, 34, 38), GROUND
        free, _, _ = stay_rim.loose(source, draft, stays, goes)
        self.assertFalse(free.any())


if __name__ == "__main__":
    unittest.main()

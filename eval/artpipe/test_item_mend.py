"""A fault is mended from the picture and cleared only by the check that found it."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import item_mend
import item_register


def piece(size=(120, 160), seed=3):
    """A cloth strip with grain, a buckle and a border. Returned in the picture's camera."""
    h, w = size
    y, x = np.indices(size)
    mask = (y >= 40) & (y < 80) & (x >= 10) & (x < 150)
    image = np.zeros((h, w, 4), np.uint8)
    grain = np.random.default_rng(seed).normal(0, 2, (h, w, 1))
    image[..., :3] = np.clip(np.array([60, 90, 130])+x[..., None]*.2+grain, 0, 255)
    buckle = (abs(x-80) < 9) & (abs(y-60) < 9)
    image[buckle, :3] = (70, 200, 230)
    image[~mask] = 0
    image[mask, 3] = 255
    return image, mask, buckle


class Canvas(unittest.TestCase):
    def test_a_fill_takes_no_paint_from_across_open_ground(self):
        image = np.zeros((90, 160, 4), np.uint8)
        image[10:80, 20:70] = (150, 160, 170, 255)
        image[10:80, 120:135] = (20, 25, 30, 255)          # another part, open ground between
        region = np.zeros(image.shape[:2], bool)
        region[30:60, 50:80] = True
        image[region] = 0
        filled = item_mend.fill(image, region)
        self.assertTrue((filled[region, 3] == 255).all())
        self.assertLess(np.abs(filled[region, :3].astype(int)-(150, 160, 170)).max(), 12)
        np.testing.assert_array_equal(filled[~region], image[~region])

    def test_white_left_by_the_model_is_found_and_painted(self):
        for seed in (1, 2, 3):
            whole, mask, _ = piece(seed=seed)
            source = whole.copy()
            source[:, 100:130] = 0
            drawn = whole.copy()
            drawn[45:75, 104:122, :3] = 255
            image, check, tried = item_mend.mend(drawn, lambda i: item_mend.check_unpainted(i, source),
                                                 [("paint", ("canvas",), lambda i: item_mend.paint_over(i, source))])
            self.assertIn("left white", check["first_faults"][0])
            self.assertEqual(check["status"], "pass")
            self.assertTrue((image[mask, 3] >= 128).all())
            seen = source[..., 3] > 0
            np.testing.assert_array_equal(image[seen], whole[seen])
        # A white piece is white where it is hidden, too.
        pale = whole.copy()
        pale[mask, :3] = 250
        shown = pale.copy()
        shown[:, 100:130] = 0
        self.assertEqual(item_mend.check_unpainted(pale, shown)["status"], "pass")

    def test_a_patch_that_touches_nothing_continues_nothing(self):
        seen, region = np.zeros((2, 60, 90), bool)
        seen[10:30, 10:60] = True
        region[10:30, 60:75] = True
        region[45:50, 10:60] = True
        kept = item_mend.attached(region, seen)
        self.assertTrue(kept[10:30, 60:75].all())
        self.assertFalse(kept[45:50].any())


class Covered(unittest.TestCase):
    """A whole drawing is checked where the picture shows nothing, patch by patch."""

    def setUp(self):
        import item_draw
        self.draw = item_draw
        self.whole, self.mask, _ = piece(seed=5)
        self.style = self.whole.copy()
        self.hole = np.zeros(self.mask.shape, bool)
        self.hole[48:72, 100:125] = True
        self.good = np.zeros(self.mask.shape, bool)
        self.good[48:72, 25:50] = True
        self.style[self.hole | self.good] = 0
        self.wrong = self.whole.copy()
        self.wrong[self.hole, :3] = 245

    def mend(self, outline, made):
        data = {}
        with patch.object(self.draw, "complete_masked_view", side_effect=made) as model:
            image = self.draw.mend_covered(None, {}, {}, "000", data, self.wrong, self.style, outline)
        return image, data, model

    def test_a_number_never_refuses_a_filled_patch_and_skin_asks_once_more(self):
        finish = self.draw.item_finish
        for fault, calls in ((ValueError("40% of a filled patch differs"), 1), (finish.SkinShown("Skin colour appears"), 2)):
            with self.subTest(fault=str(fault)), patch.object(self.draw, "complete_gap", side_effect=lambda *a, **k: (self.wrong, {})) as model, \
                    patch.object(finish, "fill_check", side_effect=[fault, {}]):
                made, said = self.draw.complete_masked_view(None, {}, {}, "000", self.style, self.hole)
            np.testing.assert_array_equal(made, self.wrong)
            self.assertEqual((model.call_count, said["look"]), (calls, "not looked at"))
            self.assertEqual(said.get("notes"), [str(fault)] if calls == 1 else None)

    def test_model_failure_fills_an_unproven_gap_and_says_so(self):
        source = self.whole.copy()
        hole = np.zeros(self.mask.shape, bool)
        hole[40:80, 150:157] = True
        data = {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(self.draw, "complete_masked_view", side_effect=ValueError("offline")):
            outline = source.copy()
            outline[hole, 3] = 255
            image = self.draw.gap_instead(Path(tmp), {"name": "strip"}, {}, "000", data, source, outline, "whole failed")
        np.testing.assert_array_equal(image[self.mask], source[self.mask])
        self.assertTrue((image[hole, 3] >= 128).all())
        self.assertIn("offline", data["drawing_reason"])
        self.assertEqual(data["unproven_pixels"], int(hole.sum()))
        self.assertIn("Nothing in the picture shows", data["faults"][0])

    def test_a_masked_edit_cannot_fill_a_partially_visible_source_pixel(self):
        hole = np.zeros(self.mask.shape, bool)
        hole[50, 140] = True
        source = self.whole.copy()
        source[hole, 3] = 103
        with patch.object(self.draw, "fill_runner") as model:
            completed, _ = self.draw.complete_gap(None, {"name": "strip"}, {}, "000", source, hole)
        np.testing.assert_array_equal(completed, source)
        model.assert_not_called()

    def test_only_the_wrong_patch_is_drawn_again(self):
        self.assertFalse(self.draw.covered_faults(self.whole, self.style)[0].any())
        image, data, _ = self.mend(self.whole, lambda *a, **k: (self.whole.copy(), {}))
        self.assertEqual(data["covered_check"]["status"], "pass")
        self.assertNotIn("faults", data)
        self.assertFalse(self.draw.covered_faults(image, self.style)[0].any())
        np.testing.assert_array_equal(image[self.good], self.whole[self.good])

    def test_a_patch_that_stays_wrong_is_named(self):
        image, data, _ = self.mend(self.whole, lambda *a, **k: (self.wrong.copy(), {}))
        self.assertEqual(data["covered_check"]["status"], "fail")
        self.assertIn("only continued", data["faults"][0])
        self.assertFalse(self.draw.covered_faults(image, self.style)[0].any())

    def test_paint_over_a_real_opening_is_taken_away(self):
        outline = self.whole.copy()
        outline[self.hole] = 0
        image, data, model = self.mend(outline, AssertionError("Nothing is left to draw"))
        model.assert_not_called()
        self.assertFalse((image[self.hole, 3] > 0).any())
        self.assertNotIn("faults", data)
        self.assertEqual(data["covered_check"]["status"], "removed")

    def test_a_repair_that_leaves_the_target_empty_fails(self):
        def incomplete(work, row, character, angle, kept, region, colours, state=None):
            return kept.copy(), {}

        _, data, _ = self.mend(self.whole, incomplete)
        self.assertEqual(data["covered_check"]["status"], "fail")
        self.assertIn("leaves covered pixels open", data["covered_check"]["reason"])


class Mend(unittest.TestCase):
    def test_a_lost_buckle_comes_back(self):
        for seed in (1, 2, 3):
            source, mask, buckle = piece(seed=seed)
            drawn = source.copy()
            drawn[buckle, :3] = (76, 106, 146)
            check = item_mend.check_detail(drawn, source)
            self.assertEqual(check["status"], "fail")
            self.assertGreater(check["seen"]["wrong_detail_pixels"], .7*buckle.sum())
            image, after, tried = item_mend.mend(drawn, lambda i: item_mend.check_detail(i, source),
                                                 [("put back", ("seen",), lambda i: item_mend.put_back(i, source))])
            self.assertEqual(after["status"], "pass")
            self.assertEqual([t["kept"] for t in tried], [True])
            np.testing.assert_array_equal(image[buckle], source[buckle])
            self.assertTrue(after["first_faults"])

    def test_broad_light_and_a_small_shift_are_no_other_detail(self):
        source, mask, _ = piece()
        lit = source.copy()
        lit[mask, :3] = np.clip(source[mask, :3].astype(int)+18, 0, 255)
        self.assertEqual(item_mend.check_detail(lit, source)["status"], "pass")
        moved = np.roll(source, 1, 1)
        self.assertEqual(item_mend.check_detail(moved, source)["status"], "pass")
        torn = source.copy()
        torn[:, 100:112] = 0
        self.assertEqual(item_mend.check_detail(torn, source)["status"], "fail")

    def test_the_best_try_is_kept_and_three_are_the_limit(self):
        image = np.zeros((4, 4, 4), np.uint8)
        sizes = iter((9., 12., 5., 7., 1.))

        def measure(_):
            return {"status": "fail", "rim": {"status": "fail", "delta_l_p95": next(sizes)}}

        moves = [(str(n), None, lambda i, n=n: np.full_like(i, n)) for n in range(1, 6)]
        best, check, tried = item_mend.mend(image, measure, moves)
        self.assertEqual((int(best[0, 0, 0]), len(tried)), (2, 3))
        self.assertEqual([t["kept"] for t in tried], [False, True, False])
        self.assertEqual(check["rim"]["delta_l_p95"], 5.)
        self.assertEqual(check["status"], "fail")

    def test_a_failing_move_costs_one_try_and_nothing_else(self):
        source, *_ = piece()
        measure = lambda i: {"status": "pass" if i[0, 0, 0] == 7 else "fail", "reason": "wrong"}

        def broken(image):
            raise ValueError("offline")

        def good(image):
            image[0, 0, 0] = 7
            return image

        image, check, tried = item_mend.mend(source, measure, [("a", None, broken), ("b", None, good), ("c", None, broken)])
        self.assertEqual((check["status"], len(tried), tried[0]["failed"]), ("pass", 2, "offline"))
        self.assertEqual(int(source[0, 0, 0]), 0)

    def test_the_outline_takes_seen_paint_first(self):
        source, mask, _ = piece()
        drawn = source.copy()
        drawn[:, 130:] = 0
        drawn[85:95, 20:40] = (9, 9, 9, 255)
        shown = source.copy()
        shown[:, 140:] = 0
        image = item_mend.outline(drawn, mask, source=shown)
        np.testing.assert_array_equal(image[..., 3] >= 128, mask)
        np.testing.assert_array_equal(image[40:80, 130:140], source[40:80, 130:140])
        rest = image[42:78, 141:149, :3].astype(int)-source[42:78, 141:149, :3]
        self.assertLess(abs(rest).max(), 24)

    def test_an_open_covered_span_is_found_and_filled(self):
        source, mask, _ = piece()
        gap = np.zeros_like(mask)
        gap[40:80, 100:116] = True
        torn = source.copy()
        torn[gap] = 0
        image, check, tried = item_mend.mend(torn, lambda i: item_mend.check_spans(i, gap),
                                             [("continued", ("open",), lambda i: item_mend.fill(i, gap))])
        self.assertIn("640 pixels", check["first_faults"][0])
        self.assertEqual((check["status"], check["open_pixels"], len(tried)), ("pass", 0, 1))
        np.testing.assert_array_equal(image[~gap], source[~gap])

    def test_only_a_band_of_its_own_is_trim(self):
        source, mask, _ = piece()
        y, x = np.indices(mask.shape)
        border, line = mask & (y < 43), mask & (y >= 79)
        source[border, :3] = (220, 220, 225)
        source[line, :3] = (240, 240, 240)
        trim = item_mend.own_trim(source)
        self.assertGreater(trim[border][20:-20].mean(), .9)
        self.assertLess(trim[line].mean(), .1)
        # The thin light line stays a fault for the rim check.
        light = source.copy()
        light[border, :3] = source[mask & (y == 50)][0, :3]
        light[mask & ((y >= 78) | (x < 12) | (x >= 148)), :3] = 250
        self.assertEqual(item_register.rim_check(light, item_mend.own_trim(light))["status"], "fail")


class Foreign(unittest.TestCase):
    """Paint of another thing in a made part is found by its paint, not by its width."""

    def cloths(self, n):
        y, x = np.mgrid[:n, :n].astype(np.float32)
        fold = 1+.15*np.sin(x*40/n+2*np.sin(y*12/n))
        yield "plain", np.array((70, 90, 150))*fold[..., None], (40, 40, 45)
        yield "dark", np.array((52, 48, 50))*fold[..., None], (120, 170, 215)
        stripes = np.where((x*30//n % 3 == 0)[..., None], (60, 50, 90), (200, 205, 210))
        yield "striped", stripes*fold[..., None], (60, 130, 60)

    def test_a_strap_of_any_width_is_found_and_folds_are_not(self):
        for n, one in ((200, 1.), (600, 3.)):
            for name, paint, other in self.cloths(n):
                paint = np.clip(paint, 0, 255).astype(np.uint8)
                image = np.dstack([paint, np.full((n, n), 255, np.uint8)])
                source = image.copy()
                hidden = np.zeros((n, n), bool)
                hidden[n//4:3*n//4, n//4:3*n//4] = True
                source[hidden] = 0
                with self.subTest(name=name, n=n):
                    self.assertLess(item_mend.foreign(image, source, hidden, one).sum(), .001*hidden.sum())
                    deep = image.copy()
                    deep[hidden, :3] = (deep[hidden, :3]*.8).astype(np.uint8)
                    self.assertLess(item_mend.foreign(deep, source, hidden, one).sum(), .02*hidden.sum())
                for wide in (2, 4, 9):
                    with self.subTest(name=name, n=n, wide=wide):
                        strap = np.zeros((n, n), bool)
                        strap[n//4:3*n//4, n//2:n//2+round(wide*one)] = True
                        wrong = image.copy()
                        wrong[strap, :3] = other
                        found = item_mend.foreign(wrong, source, hidden, one)
                        self.assertGreater((found & strap).sum(), .95*strap.sum())
                        self.assertLess((found & ~strap).sum(), .02*hidden.sum())

    def test_the_join_of_seen_and_made_cloth_is_solid_and_the_outside_stays_soft(self):
        for n, one in ((200, 1.), (600, 3.)):
            for name, paint, _ in self.cloths(n):
                with self.subTest(n=n, name=name):
                    image = np.dstack([np.clip(paint, 0, 255).astype(np.uint8), np.zeros((n, n), np.uint8)])
                    image[n//5:4*n//5, n//5:4*n//5, 3] = 255
                    image[n//5, n//5:4*n//5, 3] = 120                   # the outside edge
                    image[n//2, n//5+n//20:4*n//5-n//20] = 255, 255, 255, 90        # the soft edge of the old cut
                    image[7*n//10:7*n//10+3, n//2:n//2+20, 3] = 100     # a see-through place of its own
                    made = np.zeros((n, n), bool)
                    made[n//5:n//2, n//5:4*n//5] = True
                    new = item_mend.closed_join(image, made, one)
                    self.assertTrue((new[n//2, n//5+n//20:4*n//5-n//20, 3] == 255).all())
                    self.assertLess(new[n//2, n//2, :3].max(), 235)
                    np.testing.assert_array_equal(new[n//5], image[n//5])
                    np.testing.assert_array_equal(new[7*n//10+1], image[7*n//10+1])


if __name__ == "__main__":
    unittest.main()

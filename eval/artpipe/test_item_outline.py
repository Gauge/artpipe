"""Every covered place of a garment gets an outline, also with cloth on one side only."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import item_draw
import item_isolate
import item_outline


def box(n, y0, y1, x0, x1):
    mask = np.zeros((n, n), bool)
    mask[round(y0*n):round(y1*n), round(x0*n):round(x1*n)] = True
    return mask


def shape(n, *points):
    mask = np.zeros((n, n), np.uint8)
    cv.fillPoly(mask, [(np.array(points)*n).round().astype(np.int32)], 1)
    return mask > 0


def overlap(a, b):
    return (a & b).sum()/max(1, (a | b).sum())


class Outline(unittest.TestCase):
    def test_a_strap_seen_on_one_side_runs_on_under_its_cover(self):
        for n in (160, 320, 640, 1280):
            for turned in (False, True):
                with self.subTest(n=n, turned=turned):
                    strap, cover = box(n, .333, .417, .143, .857), box(n, .167, .6, .429, .857)
                    if turned:
                        strap, cover = strap.T, cover.T
                    hidden, parts, sure = item_outline.expect(strap & ~cover, cover)
                    self.assertFalse((strap & cover & ~hidden).any())
                    self.assertGreater(overlap(hidden, strap & cover), .93)
                    self.assertLess(sure, .5)

    def test_a_slanted_edge_keeps_its_slant(self):
        for n in (200, 500):
            skirt = shape(n, (.4, .2), (.6, .2), (.8, .9), (.2, .9))
            cover = box(n, .2, .36, .0, 1.)
            hidden, _, _ = item_outline.expect(skirt & ~cover, cover)
            wrong = hidden & ~skirt
            self.assertGreater((hidden & skirt).sum(), .9*(skirt & cover).sum())
            self.assertLess(wrong.sum(), .1*hidden.sum())

    def test_a_broad_piece_tucked_in_ends_soon(self):
        shirt, trousers = box(400, .1, .5, .3, .7), box(400, .45, .95, .28, .72)
        hidden, _, sure = item_outline.expect(shirt & ~trousers, trousers)
        self.assertTrue(hidden[190, 200])
        self.assertLess(np.flatnonzero(hidden.any(1)).max(), 260)
        self.assertLess(sure, .5)

    def test_what_lies_on_the_middle_is_filled_from_all_sides(self):
        yy, xx = np.mgrid[:300, :300]
        for cover in (np.hypot(yy-150, xx-150) < 50, np.hypot((yy-150)/2, xx-110) < 40, box(300, .3, .7, .0, .5)):
            garment = box(300, .1, .9, .2, .8)
            hidden, _, _ = item_outline.expect(garment & ~cover, cover)
            self.assertFalse((garment & cover & ~hidden).any())
            self.assertLess((hidden & ~garment).sum(), .02*garment.sum())

    def test_an_opening_stays_open(self):
        ring = box(300, .1, .9, .1, .9) & ~box(300, .1, .3, .4, .6)
        hidden, _, _ = item_outline.expect(ring, np.zeros_like(ring))
        self.assertFalse(hidden.any())

    def test_a_picture_without_the_cover_decides_before_the_form(self):
        n = 300
        shirt, trousers = box(n, .1, .7, .3, .7), box(n, .45, .95, .2, .8)
        hidden, parts, sure = item_outline.expect(shirt & ~trousers, trousers, [("state", shirt)])
        np.testing.assert_array_equal(hidden, shirt & trousers)
        self.assertEqual(list(parts), ["state"])
        self.assertGreater(sure, .8)
        # Another garment is no witness.
        hidden, parts, _ = item_outline.expect(shirt & ~trousers, trousers, [("state", box(n, .1, .3, .1, .3))])
        self.assertNotIn("state", parts)
        self.assertTrue(hidden.any())

    def test_a_witness_covered_in_the_same_place_leaves_it_to_the_form(self):
        for n in (200, 600):
            boot, leg = box(n, .5, .9, .4, .6), box(n, .1, .6, .35, .65)
            seen = boot & ~leg
            blind = item_outline.expect(seen, leg, [("opposite", seen, leg)])
            self.assertEqual(list(blind[1]), ["form"])
            self.assertTrue(blind[0].any())
            # One that saw the place and found nothing there is believed.
            self.assertFalse(item_outline.expect(seen, leg, [("opposite", seen, np.zeros_like(leg))])[0].any())

    def test_a_garment_covered_altogether_takes_the_outline_of_another_view(self):
        belt, cape = box(300, .45, .5, .3, .7), box(300, .1, .9, .2, .8)
        hidden, parts, _ = item_outline.expect(np.zeros_like(belt), cape, [("opposite", belt)])
        np.testing.assert_array_equal(hidden, belt)

    def test_the_opposite_view_is_laid_on_what_is_seen(self):
        for move in (0, 6, -9):
            coat = shape(300, (.35, .1), (.65, .1), (.8, .9), (.2, .9))
            bag = box(300, .5, .7, .5, .8)
            there = np.roll(coat, move, 1)
            placed = item_outline.register(coat & ~bag, there)
            hidden, _, _ = item_outline.expect(coat & ~bag, bag, [("opposite", placed)])
            self.assertGreater(overlap(hidden, coat & bag), .9)
        self.assertIsNone(item_outline.register(coat, box(300, .1, .2, .1, .2)))


def view(seen, covered, state=None, left=None):
    """One view as the isolation step measures it."""
    none = np.zeros_like(seen)
    sheet = dict(visible=seen, covered=covered, opening=none)
    return dict(visible=seen if state is None else state, covered=covered if state is None else none if left is None else left,
                opening=none, sheet_visible=seen, sheet_state=sheet,
                source_state="dressed sheet" if state is None else "coat")


class Around(unittest.TestCase):
    """What a piece does on the side of the figure that is covered, read off the other views."""

    def test_the_far_side_of_an_open_cape_covers_no_sleeve(self):
        for n in (200, 400, 800):
            # sleeve between the front of the cape and its lining, a shawl end, a coat tail behind a leg
            for own, front, lining in ((box(n, .4, .7, .2, .4), box(n, .2, .4, .2, .8), box(n, .45, .8, .4, .6)),
                                       (box(n, .3, .9, .5, .7), box(n, .1, .3, .3, .9), box(n, .5, .9, .7, .9)),
                                       (box(n, .5, .95, .3, .45), box(n, .3, .5, .1, .9), box(n, .55, .9, .45, .8))):
                with self.subTest(n=n):
                    depth = np.full((n, n), .1, np.float32)
                    depth[own], depth[front], depth[lining] = .5, .7, .3
                    behind = item_isolate.far_side(depth, own, [front | lining])
                    self.assertGreater(overlap(behind, lining), .97)
                    # The same thing with nothing of it in front stays a cover: the depth alone does not take it away.
                    self.assertFalse(item_isolate.far_side(depth, own, [lining]).any())

    def side(self, n, piece, cover=None):
        """A side view that looks to the left: the front of the figure is on the left."""
        none = np.zeros((n, n), bool)
        return {"visible": piece, "sheet_visible": piece, "covered": none if cover is None else cover,
                "figure": box(n, .1, .9, .4, .6), "sheet_state": {}}

    def test_a_tail_in_front_does_not_hang_behind_and_a_band_does(self):
        for n in (200, 400, 800):
            band, tail = box(n, .3, .36, .4, .6), box(n, .36, .7, .4, .44)
            with self.subTest(n=n):
                rows = item_isolate.goes_round("180", {"090": self.side(n, band | tail), "180": {"visible": band}})
                self.assertTrue(rows[round(.33*n)])
                self.assertFalse(rows[round(.5*n)])

    def test_a_band_that_ends_under_a_sleeve_may_go_on(self):
        for n in (200, 400, 800):
            band, sleeve = box(n, .3, .36, .4, .48), box(n, .2, .5, .48, .56)
            with self.subTest(n=n):
                known = {"090": self.side(n, band, sleeve), "180": {"visible": band}}
                self.assertTrue(item_isolate.goes_round("180", known)[round(.33*n)])
                bare = {"090": self.side(n, band), "180": {"visible": band}}
                self.assertFalse(item_isolate.goes_round("180", bare)[round(.33*n)])

    def test_a_cut_outline_keeps_its_main_rest_only(self):
        for n in (200, 800):
            whole = box(n, .3, .8, .4, .5) | box(n, .3, .4, .2, .8)
            rest = whole & ~box(n, .45, .6, 0, 1)
            kept = item_isolate.unbroken(whole, rest, np.zeros_like(whole))
            self.assertTrue(kept[round(.35*n), round(.25*n)])
            self.assertFalse(kept[round(.7*n), round(.45*n)])
            self.assertFalse(item_isolate.unbroken(whole, np.zeros_like(whole), np.zeros_like(whole)).any())
            # Two shoulders of a coat seen in the middle: both hold on to it.
            coat, seen = box(n, .2, .8, .2, .8), box(n, .4, .8, .2, .8)
            seen |= box(n, .2, .8, .45, .55)
            self.assertTrue((item_isolate.unbroken(coat, coat & ~seen, seen) == coat).all())


class Layer(unittest.TestCase):
    """The same through the layer step: nothing covered stays open, whatever the model does."""
    N = 400

    def things(self):
        n = self.N
        yield "sleeve", box(n, .4, .5, .1, .8), box(n, .3, .6, .45, .8), (60, 60, 150)
        yield "skirt", shape(n, (.4, .3), (.6, .3), (.8, .9), (.2, .9)), box(n, .2, .55, .3, .7), (40, 45, 40)
        yield "sash", box(n, .45, .55, .2, .8), box(n, .4, .6, .1, .65), (190, 200, 215)

    def test_the_place_comes_from_the_state_then_the_opposite_side_then_the_form(self):
        for name, whole, cover, _ in self.things():
            with self.subTest(name=name):
                seen = whole & ~cover
                measured = {"000": view(seen, cover, whole), "180": view(whole[:, ::-1], np.zeros_like(cover))}
                mask, found, sure = item_isolate.covered_place({"id": name}, "000", measured)
                np.testing.assert_array_equal(mask, whole & cover)
                self.assertEqual((list(found), sure), (["state"], .9))
                measured["000"] = view(seen, cover)
                mask, found, sure = item_isolate.covered_place({"id": name}, "000", measured)
                self.assertEqual(list(found)[0], "opposite")
                self.assertGreater(overlap(mask, whole & cover), .9)
                mask, found, less = item_isolate.covered_place({"id": name}, "000", {"000": view(seen, cover)})
                self.assertTrue(mask.any())
                self.assertLess(less, sure)

    def test_what_still_lies_on_it_in_the_last_picture_is_asked_again(self):
        for name, whole, cover, _ in self.things():
            with self.subTest(name=name):
                rows = np.arange(self.N)[:, None] > np.nonzero((whole & cover).any(1))[0].mean()
                left = cover & rows
                measured = {"000": view(whole & ~cover, cover, whole & ~left, left)}
                mask, found, sure = item_isolate.covered_place({"id": name}, "000", measured)
                self.assertFalse((whole & cover & ~left & ~mask).any())
                self.assertGreater((mask & left).sum(), 0)
                self.assertEqual(list(found)[0], "state")
                self.assertTrue(.3 < sure < .9)

    def test_an_end_that_another_view_shows_free_ends_the_piece_here_too(self):
        n = self.N
        for name, turn in (("low", False), ("high", True)):
            coat, cover = box(n, .1, .53, .3, .7), box(n, .5, .95, .2, .8)
            side = box(n, .1, .53, .4, .6)
            if turn:
                coat, cover, side = coat[::-1], cover[::-1], side[::-1]
            measured = {"000": view(coat & ~cover, cover), "090": view(side, np.zeros_like(cover))}
            sleeve = box(n, .2, .4, .75, .8)
            under = view((coat | sleeve) & ~cover, cover)
            self.assertIsNone(item_isolate.open_ends(under, 1.)[0 if turn else 1])
            with self.subTest(name=name):
                mask, _, _ = item_isolate.covered_place({"id": name}, "000", measured)
                self.assertFalse((coat & cover & ~mask).any())
                self.assertLess(np.ptp(np.flatnonzero((mask & ~coat).any(1))), .03*n)
                alone, _, _ = item_isolate.covered_place({"id": name}, "000", {"000": measured["000"]})
                self.assertGreater((alone & ~coat).sum(), (mask & ~coat).sum())

    def test_an_end_that_no_picture_shows_is_a_tuck_and_a_bite_still_closes(self):
        for n in (200, 600):
            # a shirt in a skirt, a stocking in a boot, a sleeve in a glove; a hand on the first
            for name, seen, end in (("shirt", box(n, .1, .5, .2, .8), box(n, .5, .9, .2, .8)), ("stocking", box(n, .1, .6, .4, .6), box(n, .6, .95, .4, .6)),
                                    ("sleeve", box(n, .4, .6, .1, .6), box(n, .4, .6, .6, .95))):
                with self.subTest(name=name, n=n), tempfile.TemporaryDirectory() as tmp:
                    work = Path(tmp)
                    y, x = (int(v.mean()) for v in np.nonzero(seen))
                    bite = np.zeros((n, n), bool)
                    bite[y-n//40:y+n//40, x-n//40:x+n//40] = True
                    image = np.dstack([np.full((n, n, 3), 120, np.uint8), (seen & ~bite).astype(np.uint8)*255])
                    cv.imwrite(str(work/"place_000.png"), (end | bite).astype(np.uint8)*255)
                    data = {"covered": {"outline_from": {"form": int(end.sum())}}}
                    item_draw.short_ends(work, "000", data, image)
                    left = cv.imread(str(work/"place_000.png"), 0) > 127
                    self.assertTrue(left[bite].all())
                    self.assertTrue(0 < (left & end).sum() < .3*end.sum(), (left & end).sum()/end.sum())
                    self.assertGreater(data["covered"]["not_continued_pixels"], 0)

    def test_the_rim_beside_a_cover_does_not_colour_what_is_made(self):
        for n in (300, 900):
            one = n/1000
            for name, paint, rim in (("trousers", (90, 85, 82), (40, 60, 120)), ("shirt", (205, 215, 220), (50, 70, 110)), ("cape", (150, 60, 50), (30, 160, 170))):
                with self.subTest(name=name, n=n), tempfile.TemporaryDirectory() as tmp:
                    work, whole, hand = Path(tmp), box(n, .1, .9, .2, .8), box(n, .4, .65, .4, .6)
                    halo = cv.dilate(hand.astype(np.uint8), np.ones((2*max(1, round(2*one))+1,)*2, np.uint8)) > 0
                    image = np.dstack([np.full((n, n, 3), paint, np.uint8), (whole & ~hand).astype(np.uint8)*255])
                    image[halo & ~hand, :3] = rim
                    cv.imwrite(str(work/"place_000.png"), hand.astype(np.uint8)*255)
                    cv.imwrite(str(work/"figure_000.png"), np.full((n, n), 255, np.uint8))
                    with mock.patch.object(item_draw, "complete_masked_view", side_effect=ValueError("no card")):
                        full = item_draw.finish_covered(work, {"id": name}, {}, "000", {}, image, None)
                    self.assertTrue((full[whole, 3] == 255).all())
                    self.assertLess(np.abs(full[hand, :3].astype(int)-np.array(paint)).max(), 12)

    def test_a_refused_drawing_leaves_no_hole(self):
        for name, whole, cover, colour in self.things():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                work, seen = Path(folder), whole & ~cover
                image = np.zeros((self.N, self.N, 4), np.uint8)
                image[seen] = *colour, 255
                cv.imwrite(str(work/"place_000.png"), (whole & cover).astype(np.uint8)*255)
                data = {}
                with mock.patch.object(item_draw, "complete_masked_view", side_effect=ValueError("refused")) as model:
                    full = item_draw.finish_covered(work, {"id": name}, {}, "000", data, image, image)
                model.assert_called_once()
                self.assertTrue((full[whole, 3] == 255).all())
                self.assertFalse(full[~whole].any())
                np.testing.assert_array_equal(full[seen], image[seen])
                self.assertLess(np.abs(full[whole][:, :3].astype(int)-colour).max(), 12)
                self.assertEqual(data["covered"]["refused"], "refused")

    def test_the_peeled_picture_gives_the_cloth_and_another_garment_is_offered_with_a_note(self):
        for name, whole, cover, colour in self.things():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root, seen = Path(folder), whole & ~cover
                out = root/name
                (out/"_work").mkdir(parents=True)
                (root/"coat").mkdir()
                state = np.full((self.N, self.N, 3), 210, np.uint8)
                state[whole] = colour
                sheet = state.copy()
                sheet[cover] = (30, 90, 40)
                cv.imwrite(str(root/"coat/without_000.png"), state)
                cv.imwrite(str(out/"_work/occluders_000.png"), cover.astype(np.uint8)*255)
                cut = lambda pic, m: np.dstack([np.where(m[..., None], pic, 0), m.astype(np.uint8)*255]).astype(np.uint8)
                data = dict(source_state="coat")
                with mock.patch.object(item_draw.item_profile, "sheet", return_value=sheet):
                    image = item_draw.from_state(out, {"id": name, "name": name}, {"seed": 1}, "000", data, cut(sheet, seen), cut(state, whole))
                    self.assertGreater(overlap(image[..., 3] >= 128, whole), .97)
                    wrong = state.copy()
                    wrong[whole] = 255-np.array(colour)
                    cv.imwrite(str(root/"coat/without_000.png"), wrong)
                    self.assertEqual(data["drafts"]["look"], "not looked at")
                    other = item_draw.from_state(out, {"id": name, "name": name}, {"seed": 1}, "000", data, cut(sheet, seen), cut(wrong, whole))
                    self.assertGreater(overlap(other[..., 3] >= 128, whole), .9)
                    self.assertTrue(any("agrees little" in note for note in data["state_join"]["notes"]))
                    self.assertTrue((out/data["drafts"]["sheet"]).is_file())
                    second = data["drafts"]["names"][1]
                    item_draw.from_state(out, {"id": name, "name": name, "take": {"000": second}}, {"seed": 1}, "000", data, cut(sheet, seen), cut(wrong, whole))
                    self.assertEqual((data["state_join"]["way"], data["drafts"]["look"]), (second, "taken by the caller"))


if __name__ == "__main__":
    unittest.main()

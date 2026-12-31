"""Which of two parts is in front at one place, from what is seen there."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import item_crossings as crossings
from occlusion_split import split_occlusion

INK = dict(low=(196, 60, 40), high=(40, 110, 190), board=(120, 120, 120))


def scene(size=(160, 200), half=8, turn=0, low=INK["low"], high=INK["high"]):
    """A strand under a wide one. Return the picture, both marks and the true crossing."""
    h, w = size
    y, x = np.indices(size)
    x, y = x-w//2, y-h//2
    if turn:
        a = np.radians(turn)
        x, y = np.cos(a)*x+np.sin(a)*y, np.cos(a)*y-np.sin(a)*x
    under = (abs(x) < half) & (abs(y) < 60)
    over = (abs(y) < half) & (abs(x) < 80)
    rgb = np.full((*size, 3), INK["board"], np.uint8)
    rgb[under] = low
    rgb[over] = high
    return rgb, under & ~over, over, under & over


def ask(rgb, one, two, depth=None, under=None):
    return crossings.compare(rgb, "one", one, "two", two, split=split_occlusion(rgb, one, two),
                             reverse=split_occlusion(rgb, two, one), depth=depth, under=under)


class Crossings(unittest.TestCase):
    def test_the_whole_strand_is_in_front_from_either_side(self):
        for options in ({}, dict(turn=30), dict(size=(240, 300), half=14), dict(low=(230, 220, 60), high=(60, 40, 90))):
            with self.subTest(options):
                rgb, low, high, _ = scene(**options)
                for rows, front in ((ask(rgb, low, high, under="one"), "two"), (ask(rgb, high, low, under="two"), "one")):
                    # The list says the opposite in both and is not followed.
                    self.assertEqual({r["front"] for r in rows}, {front})
                    self.assertTrue({r["by"] for r in rows} <= set(crossings.FIRM))

    def test_shared_marks_go_to_the_part_in_front(self):
        rgb, low, high, cross = scene()
        both = low | cross
        rows = ask(rgb, both, high)
        sheet = dict(visible=both.copy(), covered=np.zeros_like(low), opening=np.zeros_like(low), labelled=both)
        counts = crossings.apply(sheet, rows)
        self.assertEqual(counts["yielded_pixels"], int(cross.sum()))
        self.assertFalse((sheet["visible"] & cross).any())
        self.assertTrue(sheet["covered"][cross].all())
        # Read from the other row, a list that hid the front piece is overruled.
        back = dict(visible=high & ~cross, covered=cross.copy(), opening=np.zeros_like(low), labelled=high)
        self.assertEqual(crossings.apply(back, ask(rgb, high, both))["returned_pixels"], int(cross.sum()))
        self.assertTrue(back["visible"][cross].all())
        self.assertFalse(back["covered"].any())

    def test_a_shirt_in_an_open_coat_is_not_in_front(self):
        rgb = np.full((200, 200, 3), INK["board"], np.uint8)
        coat, shirt = np.zeros((2, 200, 200), bool)
        coat[20:180, 30:90] = coat[20:180, 115:170] = True
        shirt[30:150, 90:115] = True
        rgb[coat], rgb[shirt] = (60, 50, 40), (220, 215, 200)
        for row in ask(rgb, coat, shirt):
            self.assertNotIn("marks", row["said"])

    def test_a_broad_gap_needs_the_list_to_agree(self):
        rgb = np.full((300, 300, 3), INK["board"], np.uint8)
        robe, over = np.zeros((2, 300, 300), bool)
        robe[20:280, 60:88] = robe[20:280, 170:198] = True
        over[20:280, 88:170] = True
        rgb[robe], rgb[over] = (60, 50, 40), (220, 215, 200)
        said = lambda under: {s for r in ask(rgb, robe, over, under=under) for s in r["said"] if "marks" in s}
        self.assertEqual(said("one"), set())
        self.assertTrue(said("two"))

    def test_depth_answers_only_where_the_picture_leaves_a_doubt(self):
        rgb = np.full((160, 200, 3), 128, np.uint8)
        left, right = np.zeros((2, 160, 200), bool)
        left[:, :100], right[:, 100:] = True, True
        chart = np.where(right, .7, .3).astype(np.float32)
        asked = []

        def depth():
            asked.append(1)
            return chart

        rows = ask(rgb, left, right, depth, "one")
        self.assertEqual([(r["front"], r["by"], r["sure"]) for r in rows], [("two", "depth", "likely")])
        faint = np.where(right, .33, .3).astype(np.float32)
        self.assertEqual([(r["by"], r["sure"]) for r in ask(rgb, left, right, lambda: faint, "one")], [("faint depth", "guess")])
        rows = ask(rgb, left, right, lambda: None, "one")
        self.assertEqual([(r["front"], r["by"], r["sure"]) for r in rows], [("one", "under", "guess")])
        self.assertIn("a guess at 1 of 1", crossings.words("000", rows)[0])
        rows = ask(rgb, left, right)
        self.assertEqual([(r["front"], r["sure"]) for r in rows], [(None, "unknown")])
        self.assertEqual(len(asked), 1)

    def test_a_long_thin_bridge_joins_scraps_and_not_a_piece(self):
        for wide, gap, holds in ((60, 30, True), (12, 40, True), (12, 120, False), (24, 160, False), (90, 160, True)):
            with self.subTest(wide=wide, gap=gap):
                part, span = np.zeros((2, 240, 140), bool)
                part[10:40, 20:20+wide] = part[40+gap:min(240, 60+gap), 20:20+wide] = True
                span[40:40+gap, 20:20+wide] = True
                self.assertEqual(crossings.runs_on(span, part).any(), holds)

    def test_two_pieces_in_one_line_are_not_surely_one(self):
        rgb, low, high, cross = scene()
        gone = dict(visible=low.copy(), covered=np.zeros_like(low), opening=np.zeros_like(low), labelled=low)
        rows = [r for r in ask(rgb, low, high) if "interruption" in r["said"]]
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual((row["front"], row["sure"], row["one_piece_by"]), ("two", "guess", []))
            self.assertGreater(row["assumed_pixels"], 0)
        # It is still completed, as the best reading, and the caller is told.
        crossings.apply(gone, rows)
        self.assertTrue((gone["covered"] & cross).any())
        self.assertIn("Two separate pieces would look the same", crossings.words("000", rows)[0])
        # Both ends at one depth behind the other, or the list, is evidence.
        level = np.where(high, .7, .3).astype(np.float32)
        apart = np.where(high, .7, np.where(np.indices(high.shape)[0] < 80, .3, .5)).astype(np.float32)
        proof = lambda **more: [(r["sure"], r["one_piece_by"]) for r in ask(rgb, low, high, **more) if "interruption" in r["said"]]
        self.assertEqual(set(map(str, proof(depth=lambda: level))), {str(("sure", ["depth"]))})
        self.assertEqual(set(map(str, proof(depth=lambda: apart))), {str(("guess", []))})
        self.assertEqual(set(map(str, proof(under="two"))), {str(("sure", ["under"]))})

    def test_disagreeing_outline_does_not_certify_or_propagate_an_interruption(self):
        said = {"interruption": "two", "outline": "one"}
        conflicted = dict(peer="two", said=said, **crossings.settle(said))
        open_ = dict(peer="two", said={"under": "one"}, **crossings.settle({"under": "one"}))
        self.assertEqual(conflicted["sure"], "guess")
        crossings.join_views({"000": [conflicted], "090": [open_]})
        self.assertEqual((open_["front"], open_["by"]), ("one", "under"))

    def test_other_views_settle_an_open_place(self):
        firm = dict(peer="two", said=dict(outline="two"), **crossings.settle(dict(outline="two")))
        open_ = dict(peer="two", said=dict(under="one"), **crossings.settle(dict(under="one")))
        crossings.join_views({"000": [firm], "090": [open_]})
        self.assertEqual((open_["front"], open_["by"], open_["sure"]), ("two", "other views", "likely"))
        # Views that disagree settle nothing.
        other = dict(peer="two", said=dict(outline="one"), **crossings.settle(dict(outline="one")))
        left = dict(peer="two", said=dict(under="one"), **crossings.settle(dict(under="one")))
        crossings.join_views({"000": [firm], "180": [other], "090": [left]})
        self.assertEqual(left["by"], "under")

    def test_a_missing_depth_model_is_said_and_stops_nothing(self):
        with tempfile.TemporaryDirectory() as home:
            folder = Path(home)/"2-layers/one"
            sheet = Path(home)/"view.png"
            cv.imwrite(str(sheet), np.zeros((32, 32, 4), np.uint8))
            import layer_depth

            with patch.object(layer_depth, "estimate", side_effect=FileNotFoundError("The depth model is not installed")) as estimate:
                depth = crossings.Depth(folder, {"000": sheet})
                self.assertIsNone(depth.view("000"))
                self.assertIsNone(depth.view("000"))
            estimate.assert_called_once()
            self.assertIn("not installed", depth.fault)
            with patch.object(layer_depth, "estimate", return_value=[np.linspace(0, 1, 1024).reshape(32, 32)]) as estimate:
                first = crossings.Depth(folder, {"000": sheet}).view("000")
                second = crossings.Depth(folder, {"000": sheet}).view("000")
            estimate.assert_called_once()
            np.testing.assert_array_equal(first, second)

    def test_corrupt_depth_cache_rebuilds_without_losing_other_views(self):
        import layer_depth

        with tempfile.TemporaryDirectory() as home:
            folder = Path(home) / "2-layers/one"
            sheets = {angle: Path(home) / f"{angle}.png" for angle in ("000", "090")}
            for sheet in sheets.values():
                cv.imwrite(str(sheet), np.zeros((32, 32, 4), np.uint8))
            chart = np.linspace(0, 1, 1024).reshape(32, 32)
            first = crossings.Depth(folder, sheets)
            with patch.object(layer_depth, "estimate", return_value=[chart, chart]):
                first.view("000")
            next(first.store.glob("090-*.png")).write_bytes(b"partial PNG")
            repaired = crossings.Depth(folder, sheets)
            with patch.object(layer_depth, "estimate", return_value=[chart]) as estimate:
                np.testing.assert_array_equal(repaired.view("000"), first.view("000"))
                np.testing.assert_array_equal(repaired.view("090"), first.view("090"))
            estimate.assert_called_once_with([sheets["090"]], device="cpu")

    def test_a_separate_piece_with_two_names_is_said(self):
        import item_isolate
        import item_occlusion

        strap, belt = np.zeros((2, 120, 160), bool)
        strap[10:20, 10:150] = strap[90:100, 40:120] = True
        belt[90:100, 38:122] = True
        self.assertEqual(item_occlusion.shared_pieces(strap, belt), [[40, 90, 80, 10]])
        self.assertEqual(item_occlusion.shared_pieces(belt, strap), [])
        # A narrow end nobody named is found, a broad patch in the same paint is not.
        sheet = np.full((120, 160, 3), 120, np.uint8)
        named, end, patch_ = np.zeros((3, 120, 160), bool)
        named[50:60, 10:90], end[50:60, 90:130], patch_[60:110, 20:70] = True, True, True
        sheet[named | end] = (40, 80, 150)
        found = item_isolate.unowned_pieces(sheet, np.ones_like(named), named, named)
        self.assertGreater((found & end).sum(), .8*end.sum())
        sheet[patch_] = (40, 80, 150)
        self.assertFalse((item_isolate.unowned_pieces(sheet, named | patch_, named, named) & patch_).any())

    def test_identical_marks_leave_the_order_open(self):
        rgb, low, *_ = scene()
        for row in ask(rgb, low, low):
            self.assertIsNone(row["front"])


if __name__ == "__main__":
    unittest.main()

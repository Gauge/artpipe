"""A garment whose hidden part nobody knows is taken from a picture with the clothes over it drawn back."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest import mock

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import item_draw
import item_opened
import item_profile

ROW = {"id": "shoe", "name": "the black shoe", "form": "limb", "take_off": {"parts": {"shoe": "black shoe"}}}
OVER = {"id": "trousers", "name": "the grey trousers", "take_off": {"parts": {"leg": "grey trousers"}}}


def ellipse(n, x, y, a, b):
    mask = np.zeros((n, n), np.uint8)
    cv.ellipse(mask, (round(x*n), round(y*n)), (round(a*n), round(b*n)), 0, 0, 360, 1, -1)
    return mask > 0


class Opened(unittest.TestCase):
    def scene(self, n, paint, cloth):
        """A round piece whose upper part lies under a straight cloth."""
        whole = ellipse(n, .5, .7, .25, .15)
        lid = np.zeros((n, n), bool)
        lid[n//10:round(.68*n), n//5:4*n//5] = True
        y, x = np.mgrid[:n, :n]
        shade = 1-.3*np.hypot(x-n/2, y-.7*n)/(.3*n)
        free = np.full((n, n, 3), 205, np.uint8)
        free[whole] = np.clip(np.array(paint)*shade[whole][:, None], 0, 255)
        sheet = free.copy()
        sheet[lid] = cloth
        return whole, lid, free, sheet

    def test_only_a_guess_is_worth_a_picture(self):
        self.assertTrue(item_opened.guessed({"pixels": 100, "outline_from": {"form": 90}}, 1000, 90))
        self.assertTrue(item_opened.guessed({"pixels": 900, "outline_from": {"state": 800, "between": 100}}, 1000, 100))
        self.assertTrue(item_opened.guessed({"pixels": 100, "outline_from": {"opposite": 100}}, 1000, 100))
        self.assertFalse(item_opened.guessed({"pixels": 100, "outline_from": {"state": 100}}, 1000, 0))
        self.assertFalse(item_opened.guessed({"pixels": 5, "outline_from": {"form": 5}}, 1000, 5))
        self.assertFalse(item_opened.guessed(None, 1000, 0))

    def test_an_arm_goes_behind_the_back_and_a_garment_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            place = np.zeros((100, 100), bool)
            place[40:60, 40:60] = True
            cv.imwrite(f"{tmp}/hand.png", place.astype(np.uint8)*255)
            over = item_opened.covers([ROW, OVER], "shoe", tmp, place)
            self.assertEqual([r["id"] for r in over], ["arm"])
            for take in range(item_opened.TRIES):
                text = item_opened.words(ROW, over, "beside", take)
                self.assertIn("behind the back", text)
                self.assertIn("fully dressed", text)

    def test_what_lies_over_it_stays_on(self):
        for over in ([OVER], [OVER, {"id": "cape", "name": "the red cape"}]):
            for where, take in (("above", 0), ("above", 1), ("below", 0), ("beside", 0)):
                text = item_opened.words(ROW, over, where, take)
                with self.subTest(where=where, take=take, over=len(over)):
                    for row in over:
                        self.assertIn(row["name"], text)
                    self.assertRegex(text, r"stays? on\b")
                    self.assertIn("fully dressed", text)
                    self.assertNotRegex(text, r"(?i)without|taken off|remove|bare|naked")

    def test_the_words_follow_from_where_the_cover_lies_on_the_figure(self):
        def box(n, y0, y1, x0, x1):
            mask = np.zeros((n, n), bool)
            mask[round(y0*n):round(y1*n), round(x0*n):round(x1*n)] = True
            return mask
        for n in (100, 400):
            # shoes under trousers, also from the side where they stick out in front; a shirt in trousers; a waistcoat in an open coat
            for where, seen, cover in (("above", box(n, .9, .95, .4, .6), box(n, .5, .9, .4, .6)), ("above", box(n, .9, .95, .2, .45), box(n, .5, .93, .4, .7)),
                                       ("below", box(n, .2, .5, .3, .7), box(n, .5, .95, .35, .65)),
                                       ("beside", box(n, .25, .55, .45, .55), box(n, .2, .75, .3, .45) | box(n, .2, .75, .55, .7))):
                self.assertEqual(item_opened.side(seen, cover), where)

    def test_one_and_many_are_spoken_of_rightly_and_pale_cloth_is_not_clipped(self):
        for name, many in (("grey trousers", True), ("a long dress", False), ("a cape with tassels", False), ("a pair of boots", False), ("gloves", True)):
            self.assertEqual(item_opened.several(name), many)
            row, over = dict(id="under", name="a tunic"), [dict(id="over", name=name)]
            self.assertIn(" are much shorter" if many else " is much shorter", item_opened.words(row, over))
            marks = [s for s in item_opened.steps(row, over, "x.png", 1) if s["kind"] == "segment"]
            self.assertTrue(marks and all(s["clip_foreground"] == "none" for s in marks))

    def test_a_garment_hung_lower_sends_an_arm_that_crosses_it_behind_the_back(self):
        for n in (200, 800):
            cover, inside, outside = (np.zeros((n, n), bool) for _ in range(3))
            cover[n//2:, round(.3*n):round(.7*n)] = True
            inside[round(.45*n):round(.7*n), round(.5*n):round(.6*n)] = True
            outside[round(.45*n):round(.7*n), round(.1*n):round(.2*n)] = True
            self.assertTrue(item_opened.crossed(cover & ~inside, inside))
            self.assertFalse(item_opened.crossed(cover, outside))
            self.assertFalse(item_opened.crossed(cover, np.zeros_like(cover)))
        row, legs = dict(id="under", name="a tunic"), dict(id="over", name="wide trousers")
        self.assertIn("behind the back", item_opened.words(row, [legs, item_opened.ARM], "below"))
        self.assertNotIn("behind the back", item_opened.words(row, [legs], "below"))

    def test_the_third_take_keeps_what_is_worn_beneath_inside(self):
        row, over = dict(id="under", name="tall boots"), [dict(id="over", name="a skirt")]
        said = [item_opened.words(row, over, "above", k) for k in range(item_opened.TRIES)]
        self.assertEqual(len(set(said)), item_opened.TRIES)
        self.assertEqual(["goes down into it" in text for text in said], [False, False, True])

    def test_the_caller_says_how_a_garment_looks_whole_for_all_views_or_one(self):
        over = [dict(id="over", name="a long vest")]
        for name, said in (("a tunic", {"all": "it ends at the knee", "180": "the back is closed."}), ("wide trousers", {"180": "no pockets"}), ("a robe", "it has a train")):
            row = dict(id="under", name=name, seen_whole=said)
            for angle in ("000", "180"):
                text = item_opened.told(row, angle)
                self.assertEqual("closed" in text or "pockets" in text, angle == "180" and name != "a robe")
                for lies in (over, [item_opened.ARM]):
                    for where in ("above", "below", "beside"):
                        for take in range(item_opened.TRIES):
                            self.assertIn(text, item_opened.words(row, lies, where, take, text))
        self.assertEqual(item_opened.told(dict(id="x", name="a hat"), "000"), "")
        plain = item_opened.words(dict(id="x", name="a hat"), over)
        self.assertNotIn("  ", plain)

    def test_one_garment_ends_at_one_height_in_every_view(self):
        for n in (300, 900):
            figure = np.zeros((n, n), bool)
            figure[round(.1*n):round(.9*n), round(.3*n):round(.7*n)] = True
            def down_to(end):
                piece = figure.copy()
                piece[round(end*n):] = False
                return piece
            figures = {a: figure for a in ("000", "090", "180")}
            self.assertTrue(item_opened.lengths({a: down_to(e) for a, e in zip(figures, (.6, .61, .59))}, figures)[1])
            ends, same = item_opened.lengths({a: down_to(e) for a, e in zip(figures, (.6, .5, .6))}, figures)
            self.assertFalse(same)
            self.assertLess(ends["090"], ends["000"])

    def test_slits_in_a_mark_close_and_an_arm_stays_out(self):
        for n in (400, 1000):
            one = n/1000
            whole = ellipse(n, .5, .5, .3, .35)
            holed = whole.copy()
            holed[round(.3*n):round(.7*n), round(.5*n):round(.5*n)+max(1, round(6*one))] = False
            holed[round(.4*n):round(.43*n), round(.3*n):round(.35*n)] = False
            arm = np.zeros((n, n), bool)
            arm[round(.4*n):round(.8*n), round(.6*n):round(.68*n)] = True
            mark = item_opened.whole_mark(holed & ~arm, one)
            self.assertGreater((mark & whole & ~arm).sum()/(whole & ~arm).sum(), .995)
            self.assertLess((mark & arm).sum()/arm.sum(), .05)

    def test_the_garment_that_hides_it_is_named_and_hair_is_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            place = np.zeros((100, 100), bool)
            place[40:60, 40:60] = True
            for name, box in (("leg", np.s_[0:58]), ("shoe", np.s_[50:80]), ("mane", np.s_[0:100]), ("belt", np.s_[0:41])):
                mask = np.zeros((100, 100), np.uint8)
                mask[box] = 255
                cv.imwrite(f"{tmp}/{name}.png", mask)
            rows = [{"id": "mane", "name": "the mane", "kind": "hair"}, ROW, {"id": "belt", "name": "the belt"}, OVER]
            self.assertEqual([r["id"] for r in item_opened.covers(rows, "shoe", tmp, place)], ["trousers"])

    def test_the_picture_that_agrees_with_what_is_seen_wins(self):
        for n in (240, 720):
            for name, paint, cloth in (("shoe", (40, 36, 34), (110, 105, 100)), ("bag", (150, 160, 40), (60, 60, 170)), ("shirt", (215, 225, 230), (70, 90, 60))):
                with self.subTest(n=n, name=name):
                    whole, lid, free, sheet = self.scene(n, paint, cloth)
                    seen, none = whole & ~lid, np.zeros((n, n), bool)
                    other = ellipse(n, .5, .72, .12, .28)
                    wrong = np.full((n, n, 3), 205, np.uint8)
                    wrong[other] = 255-np.array(paint)
                    drafts, said, taken = item_opened.best(sheet, seen, lid, [(wrong, other, none, none), (free, whole, none, none), (None, None, none, none)])
                    self.assertEqual(taken, 1, said)
                    self.assertEqual([draft for draft, *_ in drafts], ["opened1", "opened0"])
                    image = drafts[0][1]
                    made = image[..., 3] >= 128
                    self.assertGreater((made & whole).sum()/(made | whole).sum(), .97)
                    inner = cv.erode((whole & lid).astype(np.uint8), np.ones((7, 7))) > 0
                    self.assertLess(np.abs(image[inner, :3].astype(int)-free[inner]).mean(), 6)
                    drafts, _, taken = item_opened.best(sheet, seen, lid, [(wrong, other, none, none)])
                    self.assertIsNone(taken)
                    self.assertTrue(drafts[0][2])       # offered, with what is odd about it

    def test_a_neighbour_that_was_to_stay_refuses_no_picture(self):
        for n in (400, 1000):
            whole = ellipse(n, .5, .5, .2, .35)
            arm = np.zeros((n, n), bool)
            arm[round(.35*n):round(.75*n), round(.58*n):round(.74*n)] = True
            sleeve = np.zeros((n, n), bool)
            sleeve[round(.1*n):round(.9*n), :round(.5*n)] = True
            sleeve &= ~whole
            free = np.full((n, n, 3), 225, np.uint8)
            free[whole] = (60, 80, 120)
            sheet = free.copy()
            sheet[arm] = (120, 160, 210)
            seen, none = whole & ~arm, np.zeros_like(arm)
            self.assertEqual(item_opened.best(sheet, seen, arm | sleeve, [(free, whole, sleeve, none)])[2], 0)
            self.assertIsNone(item_opened.best(sheet, seen, arm | sleeve, [(sheet, seen, sleeve | arm, arm | sleeve)])[2])
        over = [dict(id="arm", limb=True), dict(id="shirt")]
        self.assertEqual((item_opened.moved(over), item_opened.moved(over[::-1])), (["arm"], ["shirt"]))

    def test_a_garment_hung_over_its_cover_counts_by_how_far_it_runs_on(self):
        for n in (400, 1000):
            below = np.zeros((n, n), bool)
            below[round(.5*n):round(.95*n), round(.3*n):round(.7*n)] = True
            seen = np.zeros((n, n), bool)
            seen[round(.2*n):round(.5*n), round(.3*n):round(.7*n)] = True
            longer = seen.copy()
            longer[round(.5*n):round(.58*n), round(.3*n):round(.7*n)] = True
            free = np.full((n, n, 3), 225, np.uint8)
            free[below], free[longer] = (60, 60, 60), (150, 170, 190)
            sheet = np.where((below | seen)[..., None], free, 225).astype(np.uint8)
            sheet[below] = (60, 60, 60)
            for loose, shape, good in ((True, longer, True), (False, longer, False), (True, seen, False)):
                found = item_opened.best(sheet, seen, below, [(free, shape, below & ~shape, below & ~shape)], loose=loose)
                self.assertEqual(found[2] is not None, good, (n, loose, found[1]))

    def test_a_picture_in_which_nothing_was_drawn_back_is_not_taken_by_itself(self):
        for n in (240, 720):
            for paint, cloth in (((40, 36, 34), (110, 105, 100)), ((150, 160, 40), (60, 60, 170)), ((215, 225, 230), (70, 90, 60))):
                whole, lid, free, sheet = self.scene(n, paint, cloth)
                seen = whole & ~lid
                with self.subTest(n=n, paint=paint):
                    shifted = np.roll(lid, -n//40, 0)       # the cloth moved by a hair and still lies on it
                    drafts, said, taken = item_opened.best(sheet, seen, lid, [(sheet, seen, lid, lid), (sheet, whole & ~shifted, shifted, shifted)])
                    self.assertIsNone(taken, said)
                    self.assertEqual(len(drafts), 2)
                    self.assertTrue(all(s["still_covered"] > .5 for s in said), said)

    def test_the_layer_step_takes_it_and_says_what_it_rests_on(self):
        n = 240
        whole, lid, free, sheet = self.scene(n, (40, 36, 34), (110, 105, 100))
        seen = whole & ~lid
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, home = root/"2-layers/shoe", root/"home"
            for folder in (out/"_work", home/"m", root/"1-sheet", root/"2-layers/_work/00-dressed/labels/000"):
                folder.mkdir(parents=True)
            style = np.dstack([sheet, seen.astype(np.uint8)*255])
            for name, mask in (("place", lid & whole), ("occluders", lid), ("figure", lid | whole)):
                cv.imwrite(str(out/f"_work/{name}_000.png"), mask.astype(np.uint8)*255)
            cv.imwrite(str(root/"2-layers/_work/00-dressed/labels/000/leg.png"), lid.astype(np.uint8)*255)
            cv.imwrite(str(item_profile.sheet_path(out, "000")), sheet)
            cv.imwrite(str(home/"take.png"), free)
            cv.imwrite(str(home/"m/shoe.png"), whole.astype(np.uint8)*255)
            sent = []
            def run(job, stage, log, name="draw"):
                sent.append(job)
                log.mkdir(parents=True)
                files = {step["id"]: "take.png" if step["kind"] == "edit" else "m" for step in job["steps"]}
                (log/"result.json").write_text(json.dumps({"ok": True, "results": files}))
            size = int((lid & whole).sum())
            data = {"covered": {"pixels": size, "outline_from": {"form": size}, "sure": .3}}
            with mock.patch.object(item_draw, "run_drawing", run), mock.patch.object(item_draw, "resolve_runtime_home", lambda _: home), \
                    mock.patch.object(item_draw, "ROOT", root), mock.patch.object(item_draw, "drawing_step", lambda *a: a[-1]):
                new = item_draw.from_opened(out, ROW, {"seed": 5, "layers": [OVER, ROW]}, "000", data, style.copy(), style)
            self.assertIsNotNone(new, data)
            self.assertGreater(((new[..., 3] >= 128) & whole).sum(), .97*whole.sum())
            self.assertEqual((list(data["covered"]["outline_from"]), data["covered"]["sure"]), (["opened"], .8))
            # Each take waits in the queue on its own, with only its own marks behind it.
            self.assertEqual([[s["kind"] for s in job["steps"]] for job in sent], [["edit", "segment"]]*item_opened.TRIES)
            self.assertTrue(all(job["steps"][1]["input"] == "@"+job["steps"][0]["id"] for job in sent))


if __name__ == "__main__":
    unittest.main()

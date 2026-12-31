"""The first review page shows where the edge, solved once more, differs from the cutout. The cutout stays as it is."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import cutout
import cutout_look
import cutout_review
from capabilities.cutout import run

H, W = 240, 400
THING, GROUND = (52, 44, 60), (206, 196, 160)
STRIP, BITE = np.s_[180:186, 100:140], np.s_[60:66, 300:312]        # ground that was kept, and a part that is missing


def scene():
    """(source, the true thing, a cutout with a strip of ground under it and a bite out of it)"""
    true = np.zeros((H, W), bool)
    true[60:180, 60:340] = True
    kept = true.copy()
    kept[STRIP], kept[BITE] = True, False
    source = np.where(true[..., None], THING, GROUND).astype(np.uint8)
    return source, true, np.dstack((source, kept.astype(np.uint8) * 255))


class Look(unittest.TestCase):
    def setUp(self):
        self.source, self.true, self.cutout = scene()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        Image.fromarray(self.source).save(self.root / "source.png")
        Image.fromarray(self.cutout).save(self.root / "cutout.png")

    def solved(self, items, **kwargs):
        """The matte model that finds the true edge: a crop is found again by its place, which the test keeps at the whole picture."""
        for item in items:
            guide = np.asarray(Image.open(item["trimap"]))
            alpha = (np.abs(np.asarray(Image.open(item["input"]).convert("RGB")).astype(int) - THING).sum(axis=2) < 9) * 255
            Image.fromarray(np.where(guide == 128, alpha, guide).astype(np.uint8)).save(item["out_mask"])

    def step(self, name, matte=None, **step):
        (self.root / name).mkdir()
        with patch("layer_matte.vitmatte", side_effect=matte or self.solved):
            made = run.run({"kind": "cutout", "engine": "alpha", "opinion_source": "source.png", "rim_walk": True, "despill": False,
                            **step},
                           self.root / name, self.root.joinpath, None)
        note = json.loads((self.root / name / "cutout.json").read_text())
        return np.asarray(Image.open(made))[..., 3], note, " ".join(cutout.warnings(self.root / name, rim_walk=True))

    def number(self, note, kept):
        return next(row["id"] for row in note["look_first"] if row["kept"] == kept)

    def test_the_first_page_names_both_faults_and_changes_nothing(self):
        alpha, note, said = self.step("one", input="cutout.png")
        np.testing.assert_array_equal(alpha, self.cutout[..., 3])
        self.assertEqual({True, False}, {row["kept"] for row in note["look_first"]})
        for row in note["look_first"]:
            x0, y0, x1, y1 = row["box"]
            self.assertTrue(any(y0 < part[0].stop and y1 > part[0].start and x0 < part[1].stop and x1 > part[1].start for part in (STRIP, BITE)))
            self.assertIn("drop" if row["kept"] else "other", row["reason"])
        with Image.open(self.root / "one" / cutout_review.PAGES[0]) as page:
            self.assertGreater(page.width, 1300)
        self.assertTrue((self.root / "one" / cutout_review.PAGES[1]).is_file())
        self.assertIn("Look at rim-walk.png first", said)

    def test_drop_and_other_mend_by_number_alone(self):
        _, note, _ = self.step("one", input="cutout.png")
        out, note, _ = self.step("two", input="one/pass-01.png", places={self.number(note, True): "drop", self.number(note, False): "other"})
        self.assertLess((out[STRIP] > 12).mean(), .05)
        self.assertGreater((out[BITE] > 240).mean(), .95)
        self.assertFalse(note.get("look_first"))

    def test_keep_settles_a_place_and_all_leaves_them_alone(self):
        _, note, _ = self.step("one", input="cutout.png")
        strip = self.number(note, True)
        out, note, _ = self.step("two", input="one/pass-01.png", places={strip: "keep"})
        np.testing.assert_array_equal(out, self.cutout[..., 3])
        self.assertEqual([False], [row["kept"] for row in note["look_first"]])
        looks = {row["id"] for row in note["look_first"]}
        _, note, _ = self.step("three", input="two/pass-01.png", places={"ALL": "drop"})
        self.assertFalse(looks & {row["id"] for row in note["place_changes"]})

    def test_the_place_that_differs_most_comes_first(self):
        again = np.where(self.true, 255, 0).astype(np.uint8)
        found, _ = cutout_look.places(self.cutout[..., 3], {"edge": again})
        self.assertEqual([True, False], [row["kept"] for row in found])         # the strip is larger than the bite
        self.assertEqual([], cutout_look.places(again, {"edge": again})[0])
        self.assertEqual([], cutout_look.places(self.cutout[..., 3], {"edge": again}, np.ones((H, W), bool))[0])

    def test_places_share_no_pixel_and_hold_every_run_whole(self):
        again = np.where(self.true, 255, 0).astype(np.uint8)
        kept = self.true.copy()
        kept[180:186, 60:340] = True                                            # 280 px long, two and a half crops
        kept[54:60, 60:340:20] = kept[54:60, 61:340:20] = kept[54:60, 62:340:20] = True
        found, _ = cutout_look.places(np.where(kept, 255, 0).astype(np.uint8), {"edge": again, "second": again})
        self.assertEqual(1, sum(row["mask"].astype(int) for row in found).max())
        strip, = [row for row in found if row["mask"][183, 200]]
        self.assertTrue(strip["mask"][180:186, 60:340].all())
        self.assertIn("280 px long", strip["reason"])
        for run in range(60, 340, 20):
            self.assertEqual(1, sum(bool(row["mask"][54:60, run:run + 3].all()) for row in found))

    def test_a_place_that_fits_into_a_crop_is_shown_whole(self):
        again = np.where(self.true, 255, 0).astype(np.uint8)
        for wide in (100, 112, 113):
            with self.subTest(wide):
                kept = self.true.copy()
                kept[180:182, 100:100 + wide] = kept[180:196, 100:112] = True   # thick at the left end, where the difference is strongest
                place, = cutout_look.places(np.where(kept, 255, 0).astype(np.uint8), {"edge": again})[0]
                (x0, y0, x1, y1), (a0, b0, a1, b1) = place["box"], place["crop"]
                self.assertEqual(cutout_look.SPOT, (a1 - a0, b1 - b0))
                self.assertEqual(wide <= 112, a0 <= x0 and b0 <= y0 and x1 <= a1 and y1 <= b1)
                self.assertEqual(wide > 112, "px long" in place["reason"])

    def test_other_takes_the_matte_that_differs_there(self):
        edge = np.where(self.true, 255, 0).astype(np.uint8)
        alpha = edge.copy()
        alpha[BITE], alpha[60:66, 270:282] = 0, 0
        second = alpha.copy()
        second[60:66, 270:282], edge[60:66, 270:282] = 200, 0                   # each matte keeps one of two bites in one crop
        found, take = cutout_look.places(alpha, {"edge": edge, "second": second})
        self.assertEqual(1, len(found))
        self.assertEqual((255, 200), (take[62, 305], take[62, 275]))

    def test_another_thing_in_the_second_cutout_is_no_question(self):
        second = np.where(self.true, 255, 0).astype(np.uint8)
        alpha = second.copy()
        second[200:230, 200:260] = 255
        self.assertEqual([], cutout_look.places(alpha, {"edge": alpha, "second": second})[0])

    def test_a_number_is_given_once(self):
        _, one, _ = self.step("one", input="cutout.png")
        strip, bite = self.number(one, True), self.number(one, False)
        # Answering the strip leaves the bite its number, and the number of the strip is gone.
        _, two, _ = self.step("two", input="one/pass-01.png", places={strip: "drop"})
        self.assertEqual([bite], [row["id"] for row in two["look_first"]])
        # A step without a page keeps the open place too, and what comes new counts on.
        _, three, _ = self.step("three", input="two/pass-01.png", rim_walk=False, places=[{"drop": True, "box": [100, 100, 130, 120], "box_mode": "box"}])
        self.assertEqual([bite], [row["id"] for row in three["look_first"]])
        out, four, said = self.step("four", input="three/pass-01.png", places={strip: "drop", bite: "other"})
        self.assertGreater((out[BITE] > 240).mean(), .95)
        self.assertEqual(1, said.count(strip + " "))
        self.assertIn(f"{strip} is no open place any more", said)
        numbers = [int(row["id"][1:]) for note in (one, two, three, four) for row in [*note.get("offers", []), *note.get("look_first", [])]]
        self.assertGreater(four["last_number"], one["last_number"])
        self.assertEqual(four["last_number"], max(numbers))
        new = {row["id"] for row in [*four.get("offers", []), *four["look_first"]]} - {row["id"] for note in (one, two, three) for row in [*note.get("offers", []), *note["look_first"]]}
        self.assertTrue(all(int(oid[1:]) > three["last_number"] for oid in new))

    def test_a_place_on_both_pages_has_one_number_and_one_mask(self):
        second = np.where(self.true, 255, 0).astype(np.uint8)
        second[90:150, 60:120] = 0                                              # a place that only the second cutout leaves out
        Image.fromarray(np.dstack((self.source, second))).save(self.root / "second.png")
        shown, draw = [], cutout.render_pocket_offers_sheet
        with patch("cutout.render_pocket_offers_sheet", side_effect=lambda source, rgba, rows, *args, **kwargs: (
                shown.append([row["id"] for row in rows]), draw(source, rgba, rows, *args, **kwargs))):
            _, note, _ = self.step("one", input="cutout.png", second_opinion="second.png")
        self.assertEqual([row["id"] for row in note["offers"]], shown[-1])
        both = {row["id"] for row in note["offers"]} & {row["id"] for row in note["look_first"]}
        self.assertEqual(3, len(both))
        self.assertEqual(3, len({row["id"] for row in [*note["offers"], *note["look_first"]]}))
        sheet, first = (np.asarray(Image.open(self.root / "one" / name)) for name in ("offers-masks.png", cutout_look.MASKS))
        np.testing.assert_array_equal(sheet, first)
        strip = self.number(note, True)
        out, note, _ = self.step("two", input="one/pass-01.png", places={strip: "drop"})
        self.assertLess((out[STRIP] > 12).mean(), .05)
        self.assertEqual(both - {strip}, {row["id"] for row in note["offers"] if row["kind"] == "model difference"})
        _, note, _ = self.step("three", input="one/pass-01.png", rim_walk=False, places={strip: "drop"})
        self.assertEqual(both - {strip}, {row["id"] for row in note["look_first"]} & both)

    def test_a_place_on_both_pages_that_loses_pixels_to_a_later_one_still_has_one_mask(self):
        def place(kind, *where, **more):
            mask = np.zeros((H, W), bool)
            for part in where:
                mask[part] = True
            ys, xs = mask.nonzero()
            return {"kind": kind, "mask": mask, "pixels": int(mask.sum()), "reason": "",
                    "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], **more}

        whole = np.s_[60:100, 60:100]
        look = lambda: place(cutout_look.KIND, whole, by="edge", kept=True, crop=[40, 40, 152, 120])
        source = np.dstack((self.source, np.full((H, W), 255, np.uint8)))
        for piece in (np.s_[60:100, 90:110], np.s_[50:110, 50:110]):            # a part of the place goes with the piece, or all of it
            offers = [place("model difference", whole), place("detached piece", piece)]
            with self.subTest(piece=piece), patch("cutout_questions.openings", return_value=[]):
                rows, looks = run._review_questions(source, source, None, offers, self.root, {}, {}, {"last": 0, "places": []}, [look()],
                                                    np.zeros((H, W), np.uint8))
                self.assertEqual(1, sum(row["mask"] for row in rows).max())     # no pixel is asked twice
                for one in looks:
                    self.assertTrue(any(row["id"] == one["id"] and (row["mask"] == one["mask"]).all() for row in rows))

    def test_a_place_that_comes_back_has_its_old_number(self):
        def place(where):
            mask = np.zeros((H, W), bool)
            mask[where] = True
            return {"kind": "opening", "mask": mask, "box": [where[1].start, where[0].start, where[1].stop, where[0].stop], "pixels": int(mask.sum())}

        rows, last = cutout_look.number([place(STRIP), place(BITE)], {"last": 0, "places": []})
        stood = np.zeros((H, W), np.uint16)
        cutout_look.remember(self.root, rows, stood)
        known = {"last": last, "places": [], "stood": stood}                    # both were closed meanwhile
        rows, last = cutout_look.number([place(np.s_[100:110, 100:110]), place(BITE)], known)
        self.assertEqual((["P3", "P2"], 3), ([row["id"] for row in rows], last))

    def test_what_keep_settled_stays_settled_through_a_step_without_answers(self):
        _, note, _ = self.step("one", input="cutout.png")
        self.step("two", input="one/pass-01.png", rim_walk=False, places={self.number(note, True): "keep"})
        self.step("three", input="two/pass-01.png", rim_walk=False)
        _, note, _ = self.step("four", input="three/pass-01.png")
        self.assertEqual([False], [row["kept"] for row in note["look_first"]])

    def test_a_new_second_cutout_asks_its_own_places(self):
        _, one, _ = self.step("one", input="cutout.png")
        second = np.where(self.true, 255, 0).astype(np.uint8)
        second[90:150, 60:120] = 0
        Image.fromarray(np.dstack((self.source, second))).save(self.root / "second.png")
        for name, places in (("two", None), ("three", {self.number(one, True): "drop"})):
            with self.subTest(name):
                _, note, _ = self.step(name, input="one/pass-01.png", second_opinion="second.png", **({"places": places} if places else {}))
                found = [row for row in note["offers"] if row["kind"] == "model difference" and row["box"][1] == 90]
                self.assertEqual(1, len(found))
                self.assertGreater(found[0]["number"], one["last_number"])

    def test_without_the_original_the_result_says_why_there_is_no_page(self):
        _, note, said = self.step("one", input="cutout.png", opinion_source=None)
        self.assertNotIn("look_first", note)
        self.assertIn("set opinion_source to it", said)

    def test_a_small_picture_is_shown_whole(self):
        for size in ((64, 60), (20, 16), (8, 8), (127, 9)):
            with self.subTest(size):
                name = f"small{size[0]}"
                Image.fromarray(self.source[50:50 + size[1], 50:50 + size[0]]).save(self.root / "source.png")
                Image.fromarray(self.cutout[50:50 + size[1], 50:50 + size[0]]).save(self.root / "cutout.png")
                _, note, said = self.step(name, matte=AssertionError("no model for this"), input="cutout.png")
                if not np.ptp(self.cutout[50:50 + size[1], 50:50 + size[0], 3]):
                    continue                        # no edge, no page
                self.assertNotIn("look_first", note)
                self.assertIn("the whole picture enlarged", said)
                with Image.open(self.root / name / cutout_review.PAGES[0]) as page:
                    self.assertGreaterEqual(page.width, 480)

    def test_the_text_and_the_frame_stay_within_the_page(self):
        from PIL import ImageDraw

        put, seen = ImageDraw.ImageDraw.text, []

        def text(pen, at, words, *args, **kwargs):
            box = pen.multiline_textbbox(at, words, font=kwargs.get("font"))
            seen.append((box[2] <= pen.im.size[0], box[3] <= pen.im.size[1], words))
            return put(pen, at, words, *args, **kwargs)

        source, cut = (Image.fromarray(a).convert("RGBA") for a in (self.source, self.cutout))
        for count, size in ((1, (30, 20)), (2, (112, 80)), (3, (130, 10))):
            row = {"id": "P123", "crop": [0, 0, *size], "box": [0, 0, W, H], "reason": cutout_look.reason("edge", True, 1234)}
            with patch.object(ImageDraw.ImageDraw, "text", text):
                cutout_review.look_first(source, cut, (255, 0, 255), [row] * count)
        self.assertEqual([], [words for wide, high, words in seen if not (wide and high)])

    def test_without_a_card_the_old_walk_comes_alone(self):
        for name, device, matte in (("one", "cpu", AssertionError("not asked")), ("two", "auto", lambda items, **kwargs: self.assertTrue(kwargs["card_only"]))):
            with self.subTest(device):
                _, note, said = self.step(name, input="cutout.png", device=device, matte=matte)
                self.assertNotIn("look_first", note)
                self.assertIn("graphics card", said)
                self.assertTrue((self.root / name / cutout_review.PAGES[0]).is_file())

    def test_without_the_model_the_walk_is_as_before(self):
        def missing(items, **kwargs):
            raise FileNotFoundError("no weights")

        alpha, note, said = self.step("one", matte=missing, input="cutout.png")
        np.testing.assert_array_equal(alpha, self.cutout[..., 3])
        self.assertNotIn("look_first", note)
        self.assertIn("no weights", said)
        self.assertTrue((self.root / "one" / cutout_review.PAGES[0]).is_file())
        self.assertFalse((self.root / "one" / cutout_look.MASKS).exists())

    def test_a_drop_through_what_both_cutouts_hold_is_named_first(self):
        Image.fromarray(np.dstack((self.source, np.where(self.true, 255, 0).astype(np.uint8)))).save(self.root / "second.png")
        places = [{"drop": True, "box": [100, 180, 140, 186], "box_mode": "box"}, {"drop": True, "area": [[150, 90], [200, 90], [200, 130], [150, 130]]}]
        _, note, _ = self.step("one", input="cutout.png", second_opinion="second.png", places=places)
        ground, damage = note["place_changes"]
        self.assertNotIn("solid_in_both", ground)
        self.assertGreater(damage["solid_in_both"], 1500)
        said = cutout.warnings(self.root / "one")
        self.assertIn(f"N2 {damage['solid_in_both']} pixels", said[0])
        self.assertEqual(1, said[0].count(". ") + said[0].endswith("."))
        # What keep brings back in the same step is not gone.
        back = {"keep": True, "area": [[140, 80], [210, 80], [210, 140], [140, 140]]}
        _, note, _ = self.step("two", input="cutout.png", second_opinion="second.png", places=[*places, back])
        self.assertNotIn("solid_in_both", note["place_changes"][1])


if __name__ == "__main__":
    unittest.main()

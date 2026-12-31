"""An answer about a removal holds on every rejoin: words, boxes, numbered shade, dark things and specks."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))
import draft_specks  # noqa: E402
import ground_shade  # noqa: E402
import layer_fill_shared as lfs  # noqa: E402
import remove_shared  # noqa: E402

SHAPE = (300, 400)


def box(x0, y0, x1, y1, shape=SHAPE):
    mask = np.zeros(shape, bool)
    mask[y0:y1, x0:x1] = True
    return mask


def row(name, mask, number=None, **spec):
    return {"name": name, "mask": mask, "spec": {"name": name, **spec}, **({"saved_number": number} if number else {})}


class TestAnswersHold(unittest.TestCase):
    def _shade(self, folder, gone, unsure):
        lfs._save_shade(folder, gone, unsure)

    def test_shade_on_an_answered_place_or_in_a_box_gets_no_number(self):
        parts = box(40, 40, 80, 80) | box(200, 40, 260, 80) | box(40, 200, 90, 250)
        with tempfile.TemporaryDirectory() as tmp:
            self._shade(tmp, parts, parts)
            self.assertEqual(len(lfs._shade_places(tmp, SHAPE)), 3)
            answered = {"mark": "B1", "number": 1, "answer": "stays", "mask": box(195, 35, 262, 85), "box": [195, 35, 262, 85]}
            left = lfs._shade_places(tmp, SHAPE, [answered], boxes=[{"box": [30, 30, 90, 90]}])
            self.assertEqual([r["box"][:2] for r in left], [[40, 200]])
            open_one = {k: v for k, v in answered.items() if k != "answer"}
            self.assertEqual(len(lfs._shade_places(tmp, SHAPE, [open_one])), 3)

    def test_shade_that_a_dark_thing_holds_is_not_asked_again_on_a_rejoin(self):
        half, thing = box(100, 120, 130, 140), box(100, 100, 130, 140)
        with tempfile.TemporaryDirectory() as tmp:
            self._shade(tmp, half, half)
            lfs._save_optional_mask(Path(tmp) / "place_P1.png", thing)
            place = {"mark": "P1", "number": 1, "box": [100, 100, 130, 140], "dark": True}
            self.assertEqual([r["mark"] for r in lfs._old_places({"places": [place]}, [tmp], SHAPE)], ["P1"])
            self.assertEqual([r["mark"] for r in lfs._old_places({"places": [{**place, "dark": False}]}, [tmp], SHAPE)], ["P1", "S1"])

    def test_shade_too_small_for_a_number_is_not_kept(self):
        small, large = box(200, 100, 203, 108), box(40, 40, 80, 80)
        real, ground_shade.goes_with = ground_shade.goes_with, lambda *a, **k: (small | large, small | large)
        try:
            for answers, left in ((None, large), ((small, box(0, 0, 0, 0)), small | large)):
                with tempfile.TemporaryDirectory() as tmp:
                    gone, unsure = lfs._measure_shade(None, box(300, 200, 350, 280), [], stays=None, protect=None, goes_too=None, pixel_art=False, work_dir=tmp, answers=answers)
                np.testing.assert_array_equal(unsure, left)
                np.testing.assert_array_equal(gone, left)
        finally:
            ground_shade.goes_with = real

    def test_a_number_given_by_hand_beats_what_a_finder_saw(self):
        pole, man = box(100, 20, 130, 280), box(98, 22, 131, 280)
        goes, stays = [row("pole", pole, 2)], [row("stick", man)]
        notes = []
        spec = lambda rows: [r["spec"] for r in rows]  # noqa: E731
        got = remove_shared._given_wins({"goes_too": ["#2"], "stays": ["stick"]}, spec(goes), goes, spec(stays), stays, notes)
        self.assertEqual((got[1], got[2], got[3]), (goes, None, []))
        self.assertIn("#2 counts and it goes", notes[0])
        notes = []
        got = remove_shared._given_wins({"goes_too": ["stick"], "stays": ["#2"]}, spec(stays), stays, spec(goes), goes, notes)
        self.assertEqual((got[1], got[3]), ([], goes))
        with self.assertRaisesRegex(ValueError, r'pole #2 in `stays`.*pole #7 in `goes_too`.*"stays": \["#2"\] if it stays'):
            two = [row("pole", man, 7)]
            remove_shared._given_wins({"goes_too": ["#7"], "stays": ["#2"]}, spec(two), two, spec(goes), goes, [])
        # what a finder saw at P1, which stays, does not bring back what went before
        seen = [row("stay_1", man, place="P1")]
        got = remove_shared._given_wins({"stays": ["P1"]}, None, [], spec(seen), seen, notes, goes)
        self.assertEqual(got[3], [])
        apart = [row("man", box(120, 20, 300, 280))]                    # they only touch: `overlaps` decides
        self.assertEqual(remove_shared._given_wins({}, None, goes, None, apart, [])[1::2], [goes, apart])

    def test_the_join_names_both_sides_of_a_contradiction(self):
        pole = box(100, 20, 130, 280)
        with self.assertRaisesRegex(ValueError, r"Contradictory.*'stick #4' in `stays` and 'pole #2' in `goes_too`.*box_mode"):
            lfs.resolve_stay_go_overlap(pole, pole.astype(np.float32), nb_items=[("stick #4", pole)], go_items=[("pole #2", pole)])

    def _speck(self):
        rng = np.random.default_rng(1)
        wall = np.clip(np.full((*SHAPE, 3), 190.) + rng.normal(0, 3, (*SHAPE, 1)), 0, 255).astype(np.uint8)
        dirty = wall.copy()
        dirty[150:154, 200:205] = 40
        return wall, dirty, box(150, 80, 260, 240)

    def test_a_speck_is_found_and_the_ground_of_many_is_not(self):
        wall, dirty, free = self._speck()
        found, = draft_specks.find(dirty, free)
        self.assertEqual(found["box"], [200, 150, 205, 154])
        self.assertEqual(draft_specks.find(wall, free), [])
        self.assertEqual(draft_specks.find(dirty, box(10, 10, 100, 100)), [])
        gravel = wall.copy()
        for y in range(90, 240, 25):
            for x in range(155, 260, 25):
                gravel[y:y+4, x:x+4] = 40
        self.assertEqual(draft_specks.find(gravel, free), [])

    def test_the_filling_of_a_speck_ends_with_what_was_answered(self):
        wall, dirty, _ = self._speck()
        free = box(150, 80, 204, 240)                                   # the last column of the speck lies outside
        dirty[148:156, 206] = (67, 83, 108)                             # a stroke that stays
        for old, boxes in (([], [{"box": [198, 146, 208, 158]}]), ([{"mark": "D1", "number": 1, "box": [198, 148, 204, 156], "answer": "goes"}], [])):
            cand = {"id": "whole_1", "notes": [], "composite": {}, "patch_box": (0, 0, *SHAPE[::-1]), "patch": dirty.copy(), "patch_mask": free.astype(np.uint8) * 255}
            lfs._speck_places(wall, [cand], free, boxes, old)
            changed = (cand["patch"] != dirty).any(axis=2)
            self.assertGreaterEqual(int(changed.sum()), 16)
            self.assertFalse((changed & ~free).any())
            np.testing.assert_array_equal(cand["patch_mask"] > 0, free)

    def test_a_speck_is_asked_painted_over_or_left(self):
        wall, dirty, free = self._speck()
        source = wall.copy()
        source[free] = (20, 60, 160)

        def weigh(old=(), boxes=()):
            x0, y0, x1, y1 = 140, 70, 270, 250
            cand = {"id": "whole_1", "notes": [], "mode": "whole", "composite": {"fits": True}, "patch_box": (x0, y0, x1, y1),
                    "patch": dirty[y0:y1, x0:x1].copy(), "patch_mask": free[y0:y1, x0:x1].astype(np.uint8) * 255}
            return cand, lfs._weigh_places(source, [cand], free, "man", goes_boxes=boxes, vote=True, old=old, specks=free)

        cand, (place,) = weigh()
        self.assertEqual((place["mark"], place["drafts"]), ("D1", ["whole_1"]))
        self.assertIn('"goes_too": ["D1"]', place["say"])
        self.assertEqual(cand["composite"]["specks"][0]["number"], 1)
        old = {**place, "mask": box(200, 150, 205, 154)}
        for more, painted in (({"old": [{**old, "answer": "goes"}]}, True), ({"old": [{**old, "answer": "stays"}]}, False),
                              ({"boxes": [{"box": [194, 144, 212, 160]}]}, True), ({"boxes": [{"box": [150, 80, 260, 240]}]}, False)):
            cand, _ = weigh(**more)
            self.assertEqual(cand["patch"][80:84, 60:65].min() > 150, painted, more)
        self.assertNotIn("specks", weigh(old=[{**old, "answer": "stays"}])[0]["composite"])

    def test_a_black_thing_in_two_halves_is_one_place_and_a_thing(self):
        source = np.full((*SHAPE, 3), 200, np.uint8)
        source[100:140, 200:240] = 5
        upper, lower = box(200, 100, 240, 118), box(200, 120, 240, 140)
        with tempfile.TemporaryDirectory() as tmp:
            self._shade(tmp, lower, lower)
            finding = {"box": [200, 100, 240, 118], "mask": upper[100:118, 200:240].copy(), "pixels": 720, "dark": True}
            cand = {"id": "whole_1", "notes": [], "mode": "whole", "composite": {"fits": True, "also_gone": [finding]},
                    "patch_box": (0, 0, 400, 300), "patch": source.copy(), "patch_mask": np.zeros(SHAPE, np.uint8)}
            place, = lfs._weigh_places(source, [cand], box(20, 20, 120, 280), "man", vote=True, folder=tmp)
        self.assertEqual((place["mark"], place["box"]), ("P1", [200, 100, 240, 140]))
        self.assertIn("probably a thing", place["say"])


if __name__ == "__main__":
    unittest.main()

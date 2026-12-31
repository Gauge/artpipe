"""The hand that grips a thing comes whole from a draft once the thing leaves. Small drawn figures, dressed; colours stand for the finder."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(Path(__file__).resolve().parent)]

import layer_hands  # noqa: E402
import layer_motion  # noqa: E402,F401
import layer_paint  # noqa: E402
import layer_rounds  # noqa: E402
import layer_signs  # noqa: E402
from test_layer_rounds import H, W, Model, disc, thing, wall  # noqa: E402

SKIN, SLEEVE, COAT, STICK = (232, 176, 140), (70, 90, 170), (60, 110, 70), (120, 70, 30)


def box(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


BODY, ARM, POLE = box(260, 40, 350, 300), box(150, 150, 262, 184), box(118, 30, 134, 290)
OPEN = disc(128, 166, 30)                                     # the whole hand, as a good draft shows it
FIST = (box(106, 146, 118, 186) | box(134, 142, 152, 190)) & ~POLE        # what the picture shows of it round the pole
CUFF = ARM & ~FIST                                            # it stays the picture's, also where a drawn hand is a little larger


def flat(rgb, mask, colour):
    out = rgb.copy()
    out[mask] = colour
    return out


def figure(hand=None, arm=ARM):
    out = thing(flat(wall("brick"), arm, SLEEVE), BODY, COAT)
    return out if hand is None else flat(out, hand, SKIN)


SOURCE = thing(figure(FIST | OPEN & POLE), POLE, STICK)


class Eyes:
    """Finds skin and sleeve by their colour. A piece of a hand under a third of the whole one is one of which the finder is not sure."""

    def __init__(self):
        self.asked = 0

    def __call__(self, picture):
        return []

    def hands(self, pictures):
        self.asked += 1
        out = []
        for p in pictures:
            skin, sleeve = ((np.abs(p.astype(int) - c).max(axis=2) < 12) for c in (SKIN, SLEEVE))
            out.append([("hand", .9 if skin.sum() > OPEN.sum() / 3 else .5, skin)] * bool(skin.any()) + [("sleeve", .8, sleeve)] * bool(sleeve.any()))
        return out


def close(a, b):
    return np.abs(a.astype(int) - b).max(axis=-1) < 14


class Told(unittest.TestCase):
    def test_what_lies_on_a_person_keeps_the_pose_whether_marked_or_not(self):
        body, small = box(60, 20, 120, 200), box(70, 90, 110, 110)
        for thing, person, marked, keeps in ((small, True, None, True), (small, False, None, False), (box(100, 60, 200, 200), True, None, False), (box(100, 60, 200, 200), True, "free", True)):
            with self.subTest(person=person, marked=marked, at=int(thing.sum())):
                rest = [dict(name="wall", role="scene", mask=~body & ~thing), dict(name="body", role="object", mask=body & ~thing)]
                parts = [dict(name="wall", role="scene"), dict(name="body", role="object", person=person), dict(name="belt", role="item", worn=marked)]
                told = layer_rounds._told(["belt"], [thing], rest, {"parts": parts, "orders": [dict(front="belt", behind="body", by="outline", sure=.97)]}, [0, 0, W, H])
                self.assertEqual(keeps, told[0]["worn"])

    def test_the_drawing_hears_what_hangs_on_a_belt(self):
        parts = [dict(name="belt", role="item", found="caller"), *(dict(name=n, word=w, role="object", parent="belt", part=w, found="caller") for n, w in (("bag_1", "bag"), ("bag_2", "bag"), ("knife", "knife")))]
        told = layer_rounds._told(["belt"], [box(70, 90, 110, 110)], [], {"parts": parts, "orders": []}, [0, 0, W, H])
        self.assertEqual("belt with its 2 bags and the knife", told[0]["name"])


class Drafts(unittest.TestCase):
    GOOD, CUT, LOW = figure(OPEN), figure(OPEN & box(140, 0, W, H)), figure(np.roll(OPEN, 9, axis=0), np.roll(ARM, 9, axis=0))

    def grip(self, **drawn):
        return layer_hands.Grip(SOURCE, POLE, drawn, Eyes().hands)

    def test_a_whole_hand_with_its_arm_in_place_is_taken_and_no_other(self):
        grip = self.grip(good=self.GOOD, cut=self.CUT, low=self.LOW)
        self.assertEqual(len(grip.hands), 1)
        self.assertEqual([sorted(w) for w in grip.whole], [["good"]])
        self.assertEqual({n: grip.donors(n) for n in ("good", "cut", "low")}, dict.fromkeys(("good", "cut", "low"), ["good"]))
        self.assertGreater(grip.rank("good"), grip.rank("cut"))
        self.assertGreater(grip.rank("cut"), grip.rank("low"))

    def test_of_two_whole_hands_the_one_that_lies_as_in_the_picture_wins(self):
        turned, pale = figure(np.roll(OPEN, -5, axis=0)), self.GOOD.copy()
        pale[OPEN] = np.clip(pale[OPEN].astype(int) + 9, 0, 255)
        with mock.patch.object(layer_hands, "ALIKE", 5):
            grip = self.grip(turned=turned, pale=pale, good=self.GOOD)
        self.assertEqual([sorted(w) for w in grip.whole], [["good", "pale", "turned"]])
        self.assertEqual(max(grip.drawn, key=grip.rank), "good")
        self.assertEqual(grip.rank("pale")[1], 0)
        self.assertLess(grip.rank("turned")[1], grip.rank("good")[1])

    def test_the_hand_is_laid_whole_and_the_arm_beyond_the_wrist_stays_the_sources(self):
        for name in ("good", "cut"):
            with self.subTest(name):
                grip = self.grip(good=self.GOOD, cut=self.CUT)
                began = np.where(layer_paint.grown(POLE, .01)[..., None], grip.drawn[name], SOURCE)
                out, wrote = grip.lay(began, name)
                self.assertGreater(close(out, self.GOOD)[(OPEN | FIST) & ~CUFF].mean(), .97)
                self.assertFalse(wrote[:, 175:].any())
                np.testing.assert_array_equal(out[~wrote], began[~wrote])

    def test_no_second_hand_stays_beside_the_one_from_another_draft(self):
        apart = figure(np.roll(OPEN, -26, axis=1))
        grip = self.grip(good=self.GOOD, apart=apart)
        self.assertEqual(["good"], grip.donors("apart"))
        out, _ = grip.lay(np.where(layer_paint.grown(POLE | FIST, .08)[..., None], apart, SOURCE), "apart")
        self.assertLess((close(out, np.array(SKIN)) & ~layer_paint.grown(OPEN | FIST, .01)).sum(), 20)
        self.assertGreater(close(out, self.GOOD)[OPEN & ~CUFF].mean(), .97)

    def test_the_person_whose_arm_it_is_does_not_shut_the_hand_out(self):
        person = BODY | CUFF | FIST & box(0, 0, W, 162)         # their layer goes on beneath a hand that left before
        grip = layer_hands.Grip(SOURCE, POLE, {"good": self.GOOD}, Eyes().hands, [person])
        self.assertGreater(grip.lay(SOURCE, "good")[1][(OPEN | FIST) & ~CUFF].mean(), .97)     # else a seam runs across the hand

    def test_where_no_draft_shows_it_nothing_is_laid(self):
        grip = self.grip(cut=self.CUT, low=self.LOW)
        out, wrote = grip.lay(SOURCE, "cut")
        self.assertEqual(grip.donors("cut"), [None])
        self.assertFalse(wrote.any())
        np.testing.assert_array_equal(out, SOURCE)

    def look(self, *drafts, twice=False):
        """The finder as told: `drafts`, one (hand, arm) for each drawing."""
        said = lambda hand, arm: [("hand", .9, hand), ("sleeve", .9, arm)]  # noqa: E731
        return lambda pictures: [said(FIST, ARM) + [("hand", .8, FIST | box(118, 146, 134, 186))] * twice, *(said(*d) for d in drafts)]

    def test_a_hand_that_does_not_lie_on_the_one_of_the_picture_or_ends_elsewhere_does_not_count(self):
        beside, turned = box(118, 126, 134, 144), box(106, 120, 154, 180)      # near it, and on it but with the wrist elsewhere
        for name, hand, arm in (("beside", beside, ARM), ("other wrist", turned, ARM & ~box(150, 150, 190, 184) | box(140, 112, 160, 120)),
                                ("up the arm", OPEN | box(142, 150, 230, 184), ARM)):
            with self.subTest(name):
                grip = layer_hands.Grip(SOURCE, POLE, {"draft": self.GOOD}, self.look((hand, arm)))
                self.assertEqual([None], grip.donors("draft"))

    def test_one_hand_found_twice_is_one_hand(self):
        self.assertEqual(1, len(layer_hands.Grip(SOURCE, POLE, {"draft": self.GOOD}, self.look((OPEN, ARM), twice=True)).hands))

    def test_a_find_that_runs_up_the_arm_takes_no_sleeve(self):
        broad = OPEN | box(142, 150, 160, 184)
        painted = flat(self.GOOD, box(153, 157, 159, 177), (230, 25, 190))
        grip = layer_hands.Grip(SOURCE, POLE, {"draft": painted}, self.look((broad, ARM)))
        self.assertEqual(["draft"], grip.donors("draft"))
        out, wrote = grip.lay(SOURCE, "draft", pixel_art=True)
        self.assertFalse(wrote[ARM & ~FIST].any())
        self.assertTrue(wrote[OPEN & POLE].all())

    def test_what_stays_stays_beneath_the_leaving_thing_too_and_a_donor_gives_only_the_hand(self):
        face = box(121, 159, 128, 166)
        grip = layer_hands.Grip(SOURCE, POLE, {"draft": self.GOOD}, self.look((OPEN, ARM)), [face])
        self.assertFalse(grip.lay(SOURCE, "draft", pixel_art=True)[1][face].any())
        grip = layer_hands.Grip(SOURCE, POLE, {"good": self.GOOD, "cut": self.CUT}, self.look((OPEN, ARM), (box(0, 0, 4, 4), ARM)))
        self.assertEqual(["good"], grip.donors("cut"))
        wrote = grip.lay(self.CUT, "cut", pixel_art=True)[1]
        self.assertFalse(wrote[~layer_paint.grown(OPEN | FIST, .02)].any())

    def test_only_a_hand_that_touches_the_thing_is_drawn_anew(self):
        other, arm = box(135, 221, 152, 243), box(151, 222, 220, 242)       # a second hand one pixel beside the pole
        source = flat(flat(SOURCE, other, SKIN), arm, SLEEVE)
        draft = flat(flat(flat(self.GOOD, other, SKIN), arm, SLEEVE), other, (219, 60, 236))
        for hands, others, found in (([FIST, other], (), 1), ([FIST, other], (other | arm,), 1), ([other], (other | arm,), 0), ([other], (), 0)):
            marks = [*(("hand", .95, m) for m in hands), ("sleeve", .9, ARM | arm)]
            whole = [*(("hand", .95, OPEN if m is FIST else m) for m in hands), ("sleeve", .9, ARM | arm)]
            grip = layer_hands.Grip(source, POLE, {"draft": draft}, lambda _: [marks, whole], others=others)
            self.assertEqual((found, ["draft"] * found), (len(grip.hands), grip.donors("draft")))
            out, wrote = grip.lay(source, "draft", pixel_art=True)
            self.assertFalse(wrote[other].any())
            np.testing.assert_array_equal(out[other], source[other])
            self.assertEqual(bool(found), wrote.any())
        self.assertTrue(layer_hands.touches(box(134, 221, 152, 243), POLE))

    def test_in_a_soft_picture_a_hand_touches_where_a_passage_lies_between(self):
        from scipy import ndimage

        soft = lambda p: ndimage.gaussian_filter(p.astype(float), (3, 3, 0)).astype(np.uint8)  # noqa: E731
        hand, pole = box(138, 221, 170, 263), box(100, 30, 132, 290)
        apart = flat(flat(flat(np.zeros((H, W, 3), np.uint8), np.ones((H, W), bool), (40, 90, 200)), box(97, 27, 131, 293), STICK), box(139, 218, 173, 266), SKIN)
        meets = flat(apart, box(97, 27, 135, 293), STICK)
        meets = flat(meets, box(135, 218, 173, 266), SKIN)
        self.assertTrue(layer_hands.touches(hand, pole, soft(meets)) and not layer_hands.touches(hand, pole))
        self.assertFalse(layer_hands.touches(hand, pole, soft(apart)))
        even = flat(apart, box(131, 0, 139, H), tuple((np.array(SKIN) + STICK) // 2))
        self.assertFalse(layer_hands.touches(hand, pole, even))

    def test_what_stands_before_the_hand_is_not_painted_over(self):
        lamp = box(96, 170, 112, 230)
        grip = layer_hands.Grip(SOURCE, POLE, {"good": self.GOOD}, Eyes().hands, [lamp])
        self.assertFalse(grip.lay(SOURCE, "good")[1][lamp].any())


class Rounds(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def rows(self, named):
        man = BODY | ARM | FIST
        masks = [("wall", "scene", ~man & ~POLE, {}), ("man", "object", man & ~(FIST if named else POLE), {"person": True}),
                 ("pole", "object", POLE, {"gripped": True}), *([("hand", "item", FIST, {"hand": True, "worn": "free", "parent": "man"})] if named else [])]
        rows = [{"name": n, "word": n, "role": role, "mask": m, "parent": None, "depth": [.1, .2], "score": 1.0, **more} for n, role, m, more in masks]
        pairs = [("pole", "wall"), ("man", "wall"), ("pole", "man"), *([("hand", "pole"), ("hand", "man"), ("hand", "wall")] if named else [])]
        tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "questions": [], "signs": True,
                "parts": [{"over": [], "say": r["word"], **{k: v for k, v in r.items() if k not in ("mask", "score")}} for r in rows],
                "orders": [{"front": a, "behind": b, "at": [100, 140, 150, 190], "by": "test", "sure": .9} for a, b in pairs]}
        return rows, tree

    def ran(self, named, drawings, rows=None):
        eyes, model = Eyes(), Model(self.tmp.name, drawings)
        layers, tree = layer_rounds.run(SOURCE, *(rows or self.rows(named)), runner=model, look=eyes)
        np.testing.assert_allclose(layers.composite()[..., :3], SOURCE, atol=1)
        return layers, tree, model, eyes

    def without(self, layers, *names):
        """The picture once these things have moved away, with what rests on them."""
        out = layers.copy()
        gone = {*names, *(la.name for la in out.layers if out.rest_patch_carrier(la) in names)}
        out.layers = [la for la in out.layers if la.name not in gone and la.role != "shadow"]
        return out.composite()[..., :3]

    def test_the_man_keeps_a_whole_hand_when_the_pole_goes(self):
        good, empty = figure(OPEN), wall("brick")
        layers, tree, model, eyes = self.ran(False, [good, empty])
        self.assertEqual(eyes.asked, 1)
        self.assertIn(layer_hands.KEEP, model.asked[0]["prompt"])
        self.assertGreater(close(self.without(layers, "pole"), good)[(OPEN | FIST) & ~CUFF].mean(), .95)
        said = [o["say"] for p in tree["parts"] for o in p.get("open") or () if o["check"] == "hand"]
        self.assertTrue(said and "whole from the drawing" in said[0], said)

    def test_a_hand_that_lies_in_no_outline_is_no_thing_of_its_own(self):
        rows, tree = self.rows(False)
        for r in rows:
            r["mask"] = r["mask"] & ~FIST if r["name"] == "man" else r["mask"] | FIST if r["name"] == "wall" else r["mask"]
        large = disc(128, 166, 33)
        good = figure(large)
        layers, *_ = self.ran(False, [good, wall("brick")], (rows, tree))
        self.assertEqual([], [n for n in layers.names() if n.startswith("beside_")])
        self.assertGreater(close(self.without(layers, "pole"), good)[large & ~ARM].mean(), .95)

    def test_a_hand_that_was_named_stands_again_for_the_drawings_and_then_rests_on_the_pole(self):
        bare = thing(figure(), POLE, STICK)                     # the hand left first
        good, empty = figure(OPEN), wall("brick")
        layers, tree, model, _ = self.ran(True, [bare, good, empty])
        asked = next(s for s in model.asked if "Remove the pole" in s["prompt"])
        self.assertGreater(close(asked["view"], SOURCE)[FIST].mean(), .99)
        self.assertEqual(layers.rest_patch_carrier(layers.get("hand")), "pole")
        self.assertGreater(close(self.without(layers, "pole"), good)[(OPEN | FIST) & ~ARM].mean(), .95)    # the sleeve goes on over its edge

    def test_where_the_finder_sees_no_hand_on_it_a_note_says_so(self):
        good, empty = figure(OPEN), wall("brick")
        with mock.patch.object(layer_hands, "SURE", .95):
            layers, tree, *_ = self.ran(False, [good, empty])
        said = [o["say"] for p in tree["parts"] for o in p.get("open") or () if o["check"] == "hand"]
        self.assertTrue(said and "no hand is seen that touches pole" in said[0], said)

    def test_a_hand_that_no_drawing_shows_is_named_as_an_open_point(self):
        cut = figure(OPEN & box(140, 0, W, H))
        layers, tree, *_ = self.ran(False, [cut, wall("brick")])
        said = [o["say"] for p in tree["parts"] for o in p.get("open") or () if o["check"] == "hand"]
        self.assertTrue(said and "no drawing" in said[0], said)


class Known(unittest.TestCase):
    def test_what_a_hand_touches_is_gripped_and_a_named_hand_is_a_hand(self):
        rows, tree = Rounds.rows(None, True)
        rows, tree = [{k: v for k, v in r.items() if k not in ("gripped", "hand", "worn")} for r in rows], tree
        for p in tree["parts"]:
            for k in ("gripped", "hand", "worn"):
                p.pop(k, None)
        finds = [{"word": "person", "score": .9, "mask": BODY | ARM | FIST | POLE & OPEN}, {"word": "hand", "score": .9, "mask": FIST}]
        layer_signs.settle(SOURCE, rows, tree, finds)
        self.assertEqual({r["name"]: (r.get("gripped"), r.get("hand")) for r in rows},
                         {"wall": (None, None), "man": (None, None), "pole": (True, None), "hand": (None, True)})


if __name__ == "__main__":
    unittest.main()

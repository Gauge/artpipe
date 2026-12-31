"""Removals on busy pictures: tone of the drawing, scattered pieces, the first answer and lost neighbours."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import removal_alike  # noqa: E402
import removal_answers  # noqa: E402
import removal_tone  # noqa: E402


def ground(h=320, w=320, seed=5):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:h, :w]
    base = 110 + 30 * np.sin(x / 17) * np.cos(y / 23)
    return np.clip(base[..., None] + np.array([0, 8, 20]) + rng.normal(0, 3, (h, w, 1)), 0, 255).astype(np.uint8)


def box(x0, y0, x1, y1, shape=(320, 320)):
    out = np.zeros(shape, bool)
    out[y0:y1, x0:x1] = True
    return out


class Tone(unittest.TestCase):
    def setUp(self):
        self.source, self.thing = ground(), box(130, 130, 180, 180)
        self.source[self.thing] = (230, 40, 40)

    def test_a_drifted_half_returns_to_the_source(self):
        drawing = ground()
        drawing[200:] = np.clip(drawing[200:].astype(int) + (45, 45, 40), 0, 255)
        out, facts = removal_tone.fitted(self.source, drawing, self.thing)
        self.assertTrue(facts["fitted"])
        far = box(0, 230, 320, 320)
        self.assertGreater(np.abs(drawing.astype(int) - self.source)[far].mean(), 30)
        self.assertLess(np.abs(out.astype(int) - self.source)[far].mean(), 8)

    def test_an_equal_tone_leaves_the_drawing_untouched(self):
        out, facts = removal_tone.fitted(self.source, ground(), self.thing)
        self.assertEqual(facts, {})
        np.testing.assert_array_equal(out, ground())

    def test_the_glow_of_the_thing_is_no_drift(self):
        y, x = np.mgrid[:320, :320]
        glow = np.clip(1 - np.hypot(x - 155, y - 155) / 55, 0, 1)[..., None] * 90
        source = np.clip(ground().astype(float) + glow, 0, 255).astype(np.uint8)
        source[self.thing] = 250
        out, facts = removal_tone.fitted(source, ground(), self.thing)
        self.assertNotIn("fitted", facts)
        np.testing.assert_array_equal(out, ground())


class Alike(unittest.TestCase):
    def test_flecks_beyond_the_outline_go_and_what_stands_is_shown(self):
        plain = np.full((320, 320, 3), 25, np.uint8)
        source, asked = plain.copy(), np.zeros((320, 320), bool)
        spots = [(60 + 22 * i, 60 + 18 * j) for i in range(7) for j in range(4)]
        for n, (x, y) in enumerate(spots):
            source[y:y+4, x:x+4] = 235
            if n % 4 < 2:
                asked[y-1:y+5, x-1:x+5] = True
        stands = spots[7]
        drawing = plain.copy()
        drawing[stands[1]:stands[1]+4, stands[0]:stands[0]+4] = 235
        found = removal_alike.find(source, [(drawing, np.ones((320, 320), bool))], asked)
        self.assertTrue(found["flecks"])
        inside = lambda mask, spot: bool(mask[spot[1]:spot[1]+4, spot[0]:spot[0]+4].any())  # noqa: E731
        self.assertTrue(all(inside(found["goes"], spot) for n, spot in enumerate(spots) if n % 4 >= 2 and spot != stands))
        self.assertFalse(inside(found["goes"], stands))
        self.assertTrue(inside(found["left"], stands))

    def test_a_thing_that_still_stands_has_no_flecks(self):
        rng = np.random.default_rng(3)
        source, asked = np.full((320, 320, 3), 200, np.uint8), box(100, 100, 200, 220)
        for y in range(20, 300, 12):
            source[y:y+3, 20:300] = 40
        drawing = source.copy()
        for x, y in rng.integers(20, 296, (260, 2)):      # the same picture, redrawn a little everywhere
            drawing[y:y+3, x:x+3] = 255 - drawing[y:y+3, x:x+3]
        self.assertIsNone(removal_alike.find(source, [(drawing, np.ones((320, 320), bool))], asked))

    def test_one_plain_thing_asks_for_nothing_else(self):
        source, asked = ground(), box(130, 130, 180, 180)
        source[asked] = (120, 130, 150)
        self.assertFalse((removal_alike.find(source, [(ground(), np.ones((320, 320), bool))], asked) or {"goes": np.zeros(1)})["goes"].any())


def row(name, changed, lost, *, without=(), base="source", fitted=False, tight=False, remains=0.0):
    raw = "_".join(name.split("_")[:2])
    return {"id": name, "raw_draft": raw, "base": base, "without": list(without), "leaves": {"changed": changed, "lost": lost},
            "join_variant": "tight" if tight else "connected", "tone_drift": {"fitted": True} if fitted else None,
            "findings": {"thing_gone": {"ok": True, "remaining_share": remains}}, "notes": []}


class FirstAnswer(unittest.TestCase):
    def first(self, proposed, *rows):
        return removal_answers.first(list(rows), proposed)[0]

    def test_the_usual_choice_stands_when_it_keeps_the_picture(self):
        rows = row("whole_1", .02, .01), row("whole_2", 0, 0)
        self.assertEqual(removal_answers.first(list(rows), "whole_1"), ("whole_1", None))

    def test_a_draft_base_that_changes_the_picture_is_not_first(self):
        first, why = removal_answers.first([row("whole_1_draft_base", 23, 9, base="draft", without=["bag at [1, 2, 3, 4]"]),
                                            row("whole_1", .1, 0), row("whole_2", .1, 0)], "whole_1_draft_base")
        self.assertEqual(first, "whole_1")
        self.assertIn("bag", why)

    def test_the_answer_with_the_neighbour_comes_before_the_one_without(self):
        self.assertEqual(self.first("whole_2", row("whole_2", .3, .1, without=["cup"]), row("whole_1", .2, .1)), "whole_1")

    def test_an_answer_where_the_thing_stands_never_replaces_one_where_it_went(self):
        stands = row("whole_1", 0, 0, remains=.4)
        self.assertEqual(self.first("whole_2", row("whole_2", .5, .5, without=["cup"]), stands), "whole_2")

    def test_lost_detail_counts_before_the_same_drawing(self):
        rows = row("whole_2_tight_join", 2, 1.2, tight=True), row("whole_2", .6, .6), row("whole_1", .1, 0)
        self.assertEqual(self.first("whole_2_tight_join", *rows), "whole_1")

    def test_a_drawing_with_its_own_tone_comes_before_an_equal_fitted_one(self):
        self.assertEqual(self.first("whole_1", row("whole_1", 0, 0, fitted=True), row("whole_2", 0, 0)), "whole_2")
        self.assertEqual(self.first("whole_1", row("whole_1", 0, 0, fitted=True), row("whole_2", 6, 5)), "whole_1")


if __name__ == "__main__":
    unittest.main()

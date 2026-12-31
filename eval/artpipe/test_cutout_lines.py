"""A line thinner than two pixels comes out in its ink's colour, as opaque as it covers its paper."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from cutout_lines import own_ink

WHITE, BLACK, SKY, SILVER = (252, 252, 250), (12, 12, 14), (205, 214, 222), (214, 214, 216)


def drawing(ink, paper, *, wide=6, block=None):
    """(source, true cover, cutout as a matte leaves it) of two slanted lines, `wide` eighths of a pixel, on a block."""
    big = np.zeros((800, 960), np.uint8)
    cv2.line(big, (120, 60), (700, 600), 255, wide)
    cv2.line(big, (240, 560), (620, 90), 255, wide)
    solid = np.zeros_like(big)
    cv2.rectangle(solid, (640, 560), (900, 740), 255, -1)
    true, solid = (cv2.resize(part, (120, 100), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255
                   for part in (np.maximum(big, solid), solid))
    colour = np.where(solid > 0, np.array(block or ink, np.float32), np.array(ink, np.float32))
    source = np.rint(true * colour + (1 - true) * np.array(paper)).astype(np.uint8)
    cover = np.minimum(1.4 * true[..., 0], 1)
    matte = np.where(solid[..., 0] > .5, 1, np.maximum(cover, cv2.GaussianBlur(cover, (3, 3), .6)))
    alpha = np.rint(255 * matte).astype(np.uint8)
    cutout = np.dstack((source, alpha))
    cutout[alpha == 0] = 0
    return source, true[..., 0], cutout, solid[..., 0] > 0


def on(rgba, ground):
    share = rgba[..., 3:] / 255
    return rgba[..., :3] * share + (1 - share) * np.array(ground)


class ThinLines(unittest.TestCase):
    def test_a_line_shows_its_ink_and_no_paper_on_every_ground(self):
        for name, ink, paper in (("dark on white", BLACK, WHITE), ("light on dark", (244, 242, 236), (20, 22, 26)),
                                 ("dark brown on a pale sky", (52, 40, 34), SKY)):
            with self.subTest(name):
                source, true, cutout, solid = drawing(ink, paper)
                out = own_ink(source, cutout)
                line = (true > .15) & ~cv2.dilate(solid.astype(np.uint8), np.ones((5, 5))).astype(bool)
                for ground in ((255, 0, 255), (24, 24, 28), (236, 232, 220)):
                    wanted = true[..., None] * np.array(ink) + (1 - true[..., None]) * np.array(ground)
                    was, now = (np.abs(on(image, ground) - wanted)[line].mean() for image in (cutout, out))
                    self.assertLess(now, 15)        # what the matte calls opaque stays, so a line may be a little bolder
                    self.assertLess(now, was / 2)
                self.assertLess(np.abs(on(out, paper) - source)[line].mean(), 4)       # on its own paper it looks as before
                self.assertTrue(np.array_equal(own_ink(source, out), out))
                np.testing.assert_array_equal(out[solid & (true == 1)], cutout[solid & (true == 1)])

    def test_a_thin_thing_that_is_light_itself_stays(self):
        # A silver thread of three pixels beside something black: its middle already shows its own colour.
        source, true, cutout, solid = drawing(SILVER, WHITE, wide=24, block=BLACK)
        out = own_ink(source, cutout)
        middle = (true == 1) & ~solid
        self.assertLess(np.abs(out[middle, :3].astype(int) - SILVER).max(), 12)
        self.assertGreater((out[middle, 3].astype(int) - cutout[middle, 3]).min(), -12)

    def test_a_line_between_two_grounds_or_beside_the_thing_stays(self):
        source = np.full((60, 80, 3), WHITE, np.uint8)
        source[:, 40:] = (60, 120, 190)
        source[:, 39:41] = 90
        alpha = np.zeros((60, 80), np.uint8)
        alpha[:, 38:42] = 100, 220, 220, 100
        cutout = np.dstack((source, alpha))
        cutout[alpha == 0] = 0
        self.assertTrue(np.array_equal(own_ink(source, cutout), cutout))
        shirt = np.full((60, 80, 3), WHITE, np.uint8)       # a white shirt on white paper, held by its outline alone
        shirt[:, 39:41] = 90
        alpha = np.where(np.arange(80) >= 39, 255, 0).astype(np.uint8) * np.ones((60, 1), np.uint8)
        cutout = np.dstack((shirt, alpha))
        cutout[alpha == 0] = 0
        self.assertTrue(np.array_equal(own_ink(shirt, cutout), cutout))

    def test_wide_things_uneven_ground_and_painted_pixels_stay(self):
        source, true, cutout, _ = drawing(BLACK, WHITE, wide=120)
        self.assertTrue(np.array_equal(own_ink(source, cutout), cutout))
        source, true, cutout, _ = drawing(BLACK, WHITE)
        busy = np.random.default_rng(3).integers(0, 255, source.shape, np.uint8)
        busy = np.where(true[..., None] > .15, source, busy)
        cutout[..., :3] = np.where(cutout[..., 3:] > 0, busy, 0)
        self.assertTrue(np.array_equal(own_ink(busy, cutout), cutout))
        source, _, cutout, _ = drawing(BLACK, WHITE)
        cutout[cutout[..., 3] > 0, :3] = (200, 30, 30)
        self.assertTrue(np.array_equal(own_ink(source, cutout), cutout))

    def test_pale_strands_stay_as_they_are(self):
        source, _, cutout, _ = drawing((206, 208, 212), WHITE)       # a plume, nearly in the colour of its paper
        self.assertTrue(np.array_equal(own_ink(source, cutout), cutout))

    def test_what_the_matte_holds_for_opaque_stays_opaque(self):
        source = np.full((60, 140, 3), 30, np.uint8)
        source[30, 10:70], source[30, 70:130] = 220, 145
        cutout = np.dstack((source, np.zeros((60, 140), np.uint8)))
        cutout[30, 10:130, 3] = 255
        cutout[cutout[..., 3] == 0] = 0
        out = own_ink(source, cutout)
        self.assertTrue((out[30, 10:130, 3] == 255).all())
        self.assertLess(np.abs(out[30, 72:130, :3].astype(int) - 145).max(), 4)

    def test_a_line_that_would_come_apart_stays_whole(self):
        source, _, cutout, _ = drawing(BLACK, WHITE)
        for x in range(20, 60, 5):       # along one line the source pales to the paper, and only the matte holds it together
            source[(cutout[..., 3] > 0) & (np.indices(cutout.shape[:2])[1] == x)] = (222, 222, 220)
        cutout[..., :3] = np.where(cutout[..., 3:] > 0, source, 0)
        out = own_ink(source, cutout)
        for low in (12, 60):
            before, after = (cv2.connectedComponents((image[..., 3] > low).astype(np.uint8), connectivity=8)[0] for image in (cutout, out))
            self.assertLessEqual(after, before)

    def test_a_line_runs_on_past_marks_on_the_paper(self):
        source, true, cutout, solid = drawing(BLACK, WHITE)
        marks = np.zeros(true.shape, bool)
        for y in range(34, 50, 4):       # floor marks that the matte cleared, on both sides of the lines
            marks[y:y + 2, 4:70] = True
        source[marks & (cutout[..., 3] == 0)] = (120, 110, 60)
        out = own_ink(source, cutout)
        line = (true > .15) & ~cv2.dilate(solid.astype(np.uint8), np.ones((5, 5))).astype(bool)
        wanted = true[..., None] * np.array(BLACK) + (1 - true[..., None]) * np.array((24, 24, 28))
        self.assertLess(np.abs(on(out, (24, 24, 28)) - wanted)[line].mean(), 16)
        self.assertFalse((out[cutout[..., 3] == 0] != 0).any())

    def test_a_bar_about_as_wide_as_the_limit_gets_no_dotted_rim(self):
        source, _, cutout, _ = drawing((226, 226, 222), (18, 18, 18), wide=48)       # one row counts as a line, the next does not
        self.assertLess((own_ink(source, cutout) != cutout).any(axis=2).sum(), 20)

    def test_a_picture_smaller_than_a_line_is_wide_stays(self):
        tiny = np.array([[(0, 0, 0, 255), (0, 0, 0, 0)]] * 2, np.uint8)
        self.assertTrue(np.array_equal(own_ink(tiny, tiny), tiny))

    def test_places_that_rims_has_done_and_dropped_lines_stay(self):
        source, _, cutout, _ = drawing(BLACK, WHITE)
        done = np.zeros(cutout.shape[:2], bool)
        done[:, :60] = True
        out = own_ink(source, cutout, leave=done)
        np.testing.assert_array_equal(out[done], cutout[done])
        self.assertTrue((out[~done] != cutout[~done]).any())
        cutout[:, :60, 3] = np.where(cutout[:, :60, 3] > 0, 9, 0)
        out = own_ink(source, cutout)
        self.assertLessEqual(out[:, :60, 3].max(), 9)


class Word(unittest.TestCase):
    """Lines get their ink only where the caller asks for it."""

    def run_step(self, source, cutout, **options):
        from capabilities.cutout.run import _run

        with tempfile.TemporaryDirectory() as folder:
            here = Path(folder)
            Image.fromarray(source).save(here / "source.png")
            Image.fromarray(cutout).save(here / "in.png")
            (here / "out").mkdir()
            step = {"kind": "cutout", "engine": "alpha", "input": str(here / "in.png"),
                    "opinion_source": str(here / "source.png"), "device": "cpu", **options}
            path = _run(step, here / "out", Path, None, {})
            note = json.loads((here / "out" / "cutout.json").read_text())
            return np.asarray(Image.open(path).convert("RGBA")), note

    def test_the_default_leaves_every_line_alone(self):
        from cutout import finalize_rgba

        source, _, cutout, _ = drawing(BLACK, WHITE)
        keep = [{"keep": True, "area": [[82, 72], [90, 72], [90, 80], [82, 80]]}]
        out, _ = self.run_step(source, cutout, places=keep)
        np.testing.assert_array_equal(out, cutout)
        for options in ({}, {"step": {"kind": "cutout"}}, {"step": {"kind": "cutout", "despill": False}}):
            rgba = finalize_rgba(np.dstack((source, np.full(source.shape[:2], 255, np.uint8))), cutout[..., 3] / np.float32(255),
                                 engine="lucida", despill=False, clean_haze=False, close_interiors=False, **options)
            shown = rgba[..., 3] > 0
            np.testing.assert_array_equal(rgba[shown, :3], source[shown])

    def test_the_word_solves_lines_and_a_box_leaves_a_place_out(self):
        source, _, cutout, _ = drawing(BLACK, WHITE)
        out, note = self.run_step(source, cutout, lines="ink")
        np.testing.assert_array_equal(out, own_ink(source, cutout))
        self.assertGreater(note["lines"]["changed_px"], 0)
        out, _ = self.run_step(source, cutout, lines="ink", places=[{"despill": False, "box": [0, 0, 50, 100]}])
        np.testing.assert_array_equal(out[:, :50], cutout[:, :50])
        self.assertTrue((out[:, 50:] != cutout[:, 50:]).any())

    def test_pixel_art_stays_untouched(self):
        rng = np.random.default_rng(4)
        cells = np.full((48, 48, 3), (200, 230, 250), np.uint8)
        cells[14:34, 14:34] = np.array([(130, 50, 40), (200, 120, 90), (60, 30, 40)])[rng.integers(0, 3, (20, 20))]
        cells[4:14, 24] = (60, 30, 40)
        source = cells.repeat(4, 0).repeat(4, 1)
        alpha = np.where((source != (200, 230, 250)).any(axis=2), 255, 0).astype(np.uint8)
        cutout = np.dstack((source, alpha))
        cutout[alpha == 0] = 0
        out, note = self.run_step(source, cutout, lines="ink")
        np.testing.assert_array_equal(out, cutout)
        self.assertIn("pixel art", note["lines"]["note"])

    def test_the_word_belongs_on_a_follow_up_step(self):
        from capabilities.cutout.plan import validate

        for wrong in ({"engine": "birefnet"}, {"engine": "alpha", "hard_alpha": True}):
            with self.assertRaisesRegex(ValueError, "lines='ink'"):
                validate({"kind": "cutout", "input": "a.png", "lines": "ink", **wrong})


if __name__ == "__main__":
    unittest.main()

"""Standalone edge files, trimap anchors and straight foreground regression tests."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.layeredge.run import run
from checks.colour import linear_to_srgb, srgb_to_linear
from layer_cleanup import recover_foreground, recover_plate_edges
import layer_cleanup  # noqa: E402
from layer_matte import cpu_alpha, make_trimap, select_engine
from layerset import LayerSet


class LayerEdge(unittest.TestCase):
    def test_inside_outline_keeps_known_arm_paint_and_clips_outer_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = np.full((24, 32, 4), (78, 50, 60, 255), np.uint8)
            mask = np.zeros(source.shape[:2], np.uint8)
            mask[4:20, 6:26] = 255
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(mask).save(root / "mask.png")
            step = {"input": "source.png", "mask": "mask.png", "engine": "trimap_cpu", "inside_outline": True}
            dest = root / "edge"
            run(step, dest, lambda p: root / p, None)
            alpha = np.asarray(Image.open(dest / "cutout.png"))[..., 3]
            self.assertFalse(alpha[mask == 0].any())
            self.assertTrue(np.all(alpha[9:15, 11:21] == 255))

    @staticmethod
    def _member_on_ground(wide=14):
        """(picture, without the member, its true outline, a rough one with a strip of wall along it)"""
        rng = np.random.default_rng(3)
        wall = np.full((160, 160, 3), (190, 150, 90), np.int16)
        wall[:, ::12] = (150, 110, 60)
        wall[:, :70] = (30, 60, 140)                          # the coat, of the sleeve's own colour
        after = np.clip(wall + rng.integers(-3, 4, wall.shape), 0, 255).astype(np.uint8)
        true = np.zeros(wall.shape[:2], bool)
        true[30:130, 50:100] = True
        picture = after.copy()
        picture[true] = (30, 60, 140)
        rough = true.copy()
        rough[30:130, 100:100 + wide] = True
        return picture, after, true, rough

    def _lifted(self, picture, after, mask, **more):
        """(cutout RGBA, its facts) of `mask` lifted off `after`, without a card"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, image in (("source", picture), ("plate", after), ("mask", mask.astype(np.uint8) * 255)):
                Image.fromarray(image).save(root / f"{name}.png")
            run({"input": "source.png", "plate": "plate.png", "mask": "mask.png", "engine": "feynobg", "inside_outline": True, **more},
                root / "edge", lambda p: root / p, None)
            return np.asarray(Image.open(root / "edge/cutout.png")), json.loads((root / "edge/edges.json").read_text())["lift"]["subject"]

    def test_a_gap_in_a_lifted_thing_opens_only_on_the_answer_to_its_number(self):
        picture, after, true, _ = self._member_on_ground()
        after[:] = (190, 150, 90)
        picture = after.copy()
        picture[true] = (30, 60, 140)
        picture[70:92, 68:82] = after[70:92, 68:82]             # the wall shows through
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, image in (("source", picture), ("plate", after), ("mask", true.astype(np.uint8) * 255)):
                Image.fromarray(image).save(root / f"{name}.png")

            def lifted(take, **more):
                run({"input": "source.png", "plate": "plate.png", "mask": "mask.png", "engine": "feynobg", "inside_outline": True, **more},
                    root / take / "edge", lambda p: root / p, None)
                facts = json.loads((root / take / "edge/edges.json").read_text())
                return np.asarray(Image.open(root / take / "edge/cutout.png"))[74:88, 72:78, 3], facts

            alpha, facts = lifted("one")
            self.assertTrue((alpha == 255).all())
            sheet = json.loads((root / "one/edge/places/sheet.json").read_text())["sheet"]
            self.assertTrue((root / "one/edge/places/gaps.png").is_file())
            self.assertIn(f'"sheet": "{sheet}", "P1": "drop"', " ".join(facts["warnings"]))
            for take, said, high in (("two", "drop", 0), ("three", "keep", 255)):
                alpha, facts = lifted(take, places={"sheet": sheet, "P1": said})
                self.assertTrue((alpha == high).all())
                self.assertEqual((root / take / "edge/places/opened.png").is_file(), said == "drop")
                self.assertFalse(facts["lift"]["subject"]["open"])
            for wrong, word in (({"sheet": "00000000", "P1": "drop"}, "older sheet"), ({"sheet": sheet, "P9": "drop"}, "no place P9"),
                                ({"sheet": sheet, "P1": "other"}, "with drop"),
                                ({"sheet": sheet}, f'^Answer P1 from .*"sheet": "{sheet}"'), ({}, "^Answer P1 from")):
                with self.assertRaisesRegex(ValueError, word):
                    lifted("four", places=wrong)

    def test_a_thing_is_lifted_off_its_plate_with_a_whole_inside(self):
        picture, after, true, _ = self._member_on_ground()
        rgba, facts = self._lifted(picture, after, true)
        self.assertTrue((rgba[34:126, 54:96, 3] == 255).all())
        self.assertFalse(rgba[:, 108:, 3].any())
        self.assertFalse(rgba[:, :44, 3].any())                 # the coat of its own colour stays where it is
        self.assertLess(facts["added_px"], 200)

    def test_paint_that_the_draft_changed_farther_out_is_not_the_things(self):
        picture, after, true, _ = self._member_on_ground()
        after = after.copy()
        after[20:140, 20:46] = (200, 190, 170)                  # the draft has wall where the picture shows coat
        rgba, _ = self._lifted(picture, after, true)
        self.assertFalse(rgba[:, :44, 3].any())

    def test_the_drawn_line_goes_with_the_thing_in_whatever_colour(self):
        import layer_matte

        for ink, cloth in ((12, (60, 130, 140)), ((215, 140, 30), (247, 196, 107))):
            with self.subTest(ink=ink):
                picture = np.full((600, 400, 3), 235, np.uint8)
                picture[80:520, 40:204] = cloth                 # it lies on a coat of its own colour on one side
                picture[300:303, 200:400] = 15                  # a joint in the wall runs into the line
                picture[96:504, 96:204] = ink                   # the line, four pixels wide
                picture[100:500, 100:200] = cloth
                found = np.zeros((600, 400), bool)
                found[100:500, 100:200] = True
                line = layer_matte.own_line(picture, found)
                self.assertGreater(line[110:490, 200:203].mean(), 0.98)
                self.assertGreater(line[110:490, 97:100].mean(), 0.98)
                self.assertFalse(line[:, 208:].any())
                self.assertFalse(line[:, :92].any())

    def test_dark_cloth_beside_a_thing_and_texture_are_no_line(self):
        import layer_matte

        picture = np.full((600, 400, 3), 235, np.uint8)
        picture[100:300, 200:260] = 20                          # dark cloth along half of one side
        picture[100:500, 100:200] = (60, 130, 140)
        found = np.zeros((600, 400), bool)
        found[100:500, 100:200] = True
        self.assertFalse(layer_matte.own_line(picture, found).any())
        picture[96:504, 96:100] = 12
        rough = np.clip(picture + np.random.default_rng(2).integers(-20, 21, picture.shape), 0, 255).astype(np.uint8)
        self.assertTrue(layer_matte.own_line(picture, found).any())
        self.assertFalse(layer_matte.own_line(rough, found).any())

    def test_a_crack_between_two_found_parts_is_closed_and_a_gap_between_fingers_is_not(self):
        from segment import close_cracks

        sleeve, hand = np.zeros((300, 300), bool), np.zeros((300, 300), bool)
        sleeve[40:150, 100:180] = hand[153:240, 100:180] = True
        hand[180:240, 138:141] = False
        whole = close_cracks(sleeve | hand, [sleeve, hand])
        self.assertTrue(whole[150:153, 104:176].all())
        self.assertFalse(whole[185:240, 138:141].any())
        self.assertEqual(int((whole & ~(sleeve | hand)).sum()), int(whole[150:153].sum()))

    def test_two_answers_to_one_place_stop(self):
        from cutout import normalize_places
        from layer_steps import front_places

        for ask in (lambda: normalize_places({"P1": "keep", "1": "drop"}), lambda: front_places({"P1": "arm", "1": "coat"})):
            with self.assertRaisesRegex(ValueError, "P1 has two answers"):
                ask()
        self.assertEqual(front_places({"sheet": "ab", "P1": "arm", "1": "arm"}), ({"P1": "arm"}, "ab"))
        self.assertEqual(front_places({"P2": "arm", "P1-P3": "drop"}), ({"P1": "drop", "P2": "arm", "P3": "drop"}, None))

    def test_a_plate_shifted_by_a_pixel_or_two_is_laid_on_first(self):
        rng = np.random.default_rng(4)
        wall = np.repeat(np.repeat(rng.integers(60, 230, (40, 40, 3)), 8, 0), 8, 1).astype(np.uint8)
        picture, true = wall.copy(), np.zeros(wall.shape[:2], bool)
        true[80:260, 120:200] = True
        picture[true] = (30, 60, 140)
        rgba, report = self._lifted(picture, np.roll(wall, (1, 2), (0, 1)), true, pixel_art=False)
        self.assertIn("plate_moved", report)
        self.assertLess((rgba[85:255, 206:216, 3] > 0).mean(), 0.05)
        self.assertGreater((rgba[true][:, 3] > 200).mean(), 0.95)

    def test_grey16_mask_keeps_partial_coverage(self):
        from capabilities.layeredge.run import _map

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.png"
            Image.fromarray(np.array([[0, 128, 255]], dtype=np.uint16) * 257).save(path)
            self.assertEqual(_map(path).tolist(), [[0, 128, 255]])

    def learned(self, size, thing, gap, *, see=None, own=(200, 60, 50)):
        """What `learned_gaps` says of places in `gap` that the matte sees through and that show the ground."""
        import layer_matte

        behind = np.full((*size, 3), (100, 170, 240), np.uint8)
        picture = np.where((thing & ~gap)[..., None], np.uint8(own), behind)
        coverage = np.where(gap, 0., 1. if see is None else see).astype(np.float32)
        return layer_matte.learned_gaps(picture, behind, thing, coverage, gap)

    def test_a_gap_at_the_border_of_the_picture_is_offered_as_a_question(self):
        y, x = np.mgrid[:120, :120]
        legs = (x >= 30) & (x < 90) & (y >= 20)                          # cut off by the lower border
        for name, turn in (("below", lambda a: a), ("right", np.transpose)):
            with self.subTest(border=name):
                gap = turn((x >= 55) & (x < 65) & (y >= 60))
                opened, possible = self.learned((120, 120), turn(legs), gap)
                self.assertFalse(opened.any())
                np.testing.assert_array_equal(possible, gap)
        gap = (x >= 55) & (x < 65) & (y >= 60) & (y < 118)              # closed in: also left to the caller
        opened, possible = self.learned((120, 120), legs, gap)
        self.assertFalse(opened.any())
        np.testing.assert_array_equal(possible, gap)

    def test_a_gap_that_goes_on_over_corners_is_one_gap(self):
        y, x = np.mgrid[:100, :100]
        thing = (x >= 10) & (x < 90) & (y >= 10) & (y < 90)
        gap = np.zeros_like(thing)
        for k in range(8):                                             # steps that touch by their corners only, from the edge inwards
            gap[10+4*k:14+4*k, 40+4*k:44+4*k] = True
        opened, possible = self.learned((100, 100), thing, gap)
        self.assertFalse(opened.any())
        np.testing.assert_array_equal(possible, gap)

    def test_a_faint_thing_without_a_sure_part_is_left_to_the_caller(self):
        y, x = np.mgrid[:100, :100]
        thing = (x >= 30) & (x < 70) & (y >= 30) & (y < 70)
        opened, possible = self.learned((100, 100), thing, thing.copy())
        self.assertFalse(opened.any())
        np.testing.assert_array_equal(possible, thing)

    def test_three_hundred_gaps_at_4096_take_seconds(self):
        import time

        thing = np.zeros((4096, 4096), bool)
        thing[200:3900, 100:4000] = True
        gap = np.zeros_like(thing)
        for k in range(300):
            gap[3700:3900, 110 + 12 * k:114 + 12 * k] = True
        started = time.process_time()
        opened, possible = self.learned(thing.shape, thing, gap)
        self.assertLess(time.process_time() - started, 20)               # it was 291 s
        self.assertFalse(opened.any())
        np.testing.assert_array_equal(possible, gap)

    def test_against_offers_fringe_gaps_as_numbered_questions_and_keeps_a_missed_button(self):
        from layer_matte import against
        from scipy.ndimage import gaussian_filter

        grain = np.random.default_rng(5)
        ground = lambda: gaussian_filter(grain.normal(170, 60, (120, 160, 1)), (2, 2, 0))  # noqa: E731  one kind of stones, laid twice
        first, again = (np.clip(ground() + [8, 4, 0], 0, 255) for _ in range(2))
        y, x = np.indices((120, 160))
        body = (x >= 20) & (x < 140) & (y >= 10) & (y < 50)
        strands = (x >= 20) & (x < 140) & (y >= 50) & (y < 105) & ((x - 20) % 24 < 8)
        button = (x - 80) ** 2 + (y - 28) ** 2 < 49
        share = gaussian_filter((body | strands).astype(float), .7)
        cloth = np.where(button[..., None], [30, 40, 120], [185, 30, 40])
        picture = np.rint(cloth * share[..., None] + first * (1 - share[..., None])).astype(np.uint8)
        again[~(body | (y >= 50) & (y < 105) & (x >= 20) & (x < 140))] = first[~(body | (y >= 50) & (y < 105) & (x >= 20) & (x < 140))]
        mark = body | (x >= 20) & (x < 140) & (y >= 50) & (y < 105)          # the finder took the whole fringe as one piece
        told = np.zeros(mark.shape, np.uint8)
        alpha, _ = against(picture, np.rint(again).astype(np.uint8), mark, band=3, closed=mark, gaps=np.zeros_like(mark),
                           coverage=np.where(button, 0, share).astype(np.float32), gaps_out=told)
        gaps = mark & ~body & (share < .01) & (x >= 24) & (x < 136) & (y >= 54) & (y < 101)
        self.assertGreater(alpha[gaps].min(), .99)                           # nothing opens by itself; thing stays whole
        self.assertFalse((told == 1).any())
        self.assertTrue((told[gaps] == 2).all())                             # every gap is offered as a numbered question
        self.assertGreater(alpha[strands & (share > .99)].min(), .9)
        self.assertEqual(alpha[button].min(), 1)

    def gap(self, thing, first, again, hole, real):
        """(opacity, 2 named as possible opening, the middle of the hole) of a soft thing whose matte sees through `hole`."""
        from layer_matte import against
        from scipy.ndimage import gaussian_filter

        full = lambda c: np.broadcast_to(np.float32(c), (120, 160, 3))  # noqa: E731
        thing, first, again = full(thing), full(first), full(again)
        y, x = np.indices((120, 160))
        mark = (x >= 20) & (x < 140) & (y >= 10) & (y < 105)
        share = gaussian_filter((mark & ~hole if real else mark).astype(float), .7)[..., None]
        coverage = gaussian_filter((mark & ~hole).astype(np.float32), .7)
        picture = np.rint(thing * share + first * (1 - share)).astype(np.uint8)
        told = np.zeros(mark.shape, np.uint8)
        alpha, _ = against(picture, np.rint(np.where(mark[..., None], again, first)).astype(np.uint8), mark, band=3, closed=mark,
                           gaps=np.zeros_like(mark), coverage=coverage, gaps_out=told)
        inside = (x >= 24) & (x < 136) & (y >= 14)
        return alpha, told, hole & (coverage < .05) & inside

    def test_a_part_the_matte_left_out_stays_solid_though_the_ground_has_its_colours(self):
        from layer_matte import against

        rng, (y, x) = np.random.default_rng(4), np.indices((160, 160))
        leaves = (y >= 20) & (y < 90) & (x >= 30) & (x < 130)
        cases = {"brown pot over a brown shelf": ([115, 88, 66], [150, 145, 138], [112, 86, 65]),
                 "pale sleeve over a pale sill": ([205, 200, 190], [70, 90, 130], [208, 201, 188]),
                 "dark boot over a dark plinth": ([42, 40, 45], [170, 120, 90], [40, 40, 46])}
        for name, (part, wall, shelf) in cases.items():
            for real in (True, False):                   # the part is there, or the mark holds plain ground
                with self.subTest(name, real=real):
                    pot = (y >= 90) & (y < 130) & (x >= 55) & (x < 105)
                    ground = np.where((y >= 128)[..., None], shelf, wall) + rng.integers(-3, 4, (160, 160, 1))
                    picture = np.where(leaves[..., None], [40, 120, 40], ground)
                    picture = np.where((pot & real)[..., None], part, picture)
                    told = np.zeros(pot.shape, np.uint8)
                    alpha, _ = against(picture.astype(np.uint8), ground.astype(np.uint8), leaves | pot, band=2, closed=leaves | pot,
                                       gaps=np.zeros_like(pot), coverage=np.where(leaves, 1, .08 * pot).astype(np.float32), gaps_out=told)
                    inside = (y >= 94) & (y < 126) & (x >= 59) & (x < 101)
                    self.assertGreater(alpha[inside].min(), .99)
                    self.assertFalse((told == 1).any())
                    self.assertFalse((told[inside] == 2).any()) if real else self.assertTrue((told[inside] == 2).all())

    def test_a_likeness_to_the_ground_alone_opens_nothing_inside_or_across_a_thing(self):
        y, x = np.indices((120, 160))
        box = lambda a, b, c, d: (x >= a) & (x < c) & (y >= b) & (y < d)  # noqa: E731
        bars = lambda by: np.where((((x + by) // 10) % 2 == 0)[..., None], [220, 210, 190], [90, 80, 70])  # noqa: E731
        light, band = (x - 80) ** 2 + (y - 50) ** 2 < 62, box(20, 50, 140, 66)
        cases = {                                        # thing, ground, ground drawn anew, what the matte missed, named as perhaps open
            "pale on pale": ((225, 220, 210), (220, 215, 205), (220, 215, 205), box(70, 50, 86, 66), False),
            "a white light on a dark pot": (np.where(light[..., None], [250, 250, 248], [40, 45, 55]), (248, 248, 245), (248, 248, 245), light, True),
            "a stripe like the sky": (np.where(band[..., None], [62, 118, 178], [200, 60, 50]), (60, 120, 180), (60, 120, 180), band, True),
            "a pattern a little off": ((92, 82, 72), bars(0), bars(10), box(70, 40, 80, 70), False),
        }
        for name, (thing, first, again, hole, named) in cases.items():
            with self.subTest(name):
                alpha, told, middle = self.gap(thing, first, again, hole, real=False)
                self.assertGreater(alpha[middle].min(), .99)
                self.assertFalse((told == 1).any())
                self.assertEqual(bool((told[middle] == 2).all()), named)

    def test_an_opening_is_held_to_all_colours_of_the_ground_and_named_when_it_is_closed_in(self):
        from layer_matte import gap_mask, gap_places

        y, x = np.indices((120, 160))
        box = lambda a, b, c, d: (x >= a) & (x < c) & (y >= b) & (y < d)  # noqa: E731
        bars = lambda by: np.where((((x + by) // 10) % 2 == 0)[..., None], [220, 210, 190], [90, 80, 70])  # noqa: E731
        sky = lambda at: np.where((y < at)[..., None], [100, 170, 240], [30, 90, 40])  # noqa: E731
        for name, first, again, closed, out in (("horizon 3 px off", sky(61), sky(58), box(70, 50, 90, 70), box(120, 50, 140, 70)),
                                                ("pattern 8 px off", bars(0), bars(8), box(70, 40, 80, 70), box(70, 75, 80, 105))):
            with self.subTest(name):
                alpha, told, middle = self.gap((200, 60, 50), first, again, closed, real=True)
                self.assertGreater(alpha[middle].min(), .99)            # closed in: it stays, and the caller hears of it
                places = gap_places(told == 2)
                self.assertEqual([p["id"] for p in places], ["P1"])
                self.assertGreater((gap_mask(places[0], told.shape) & closed).sum(), .9 * closed.sum())
                alpha, told, middle = self.gap((200, 60, 50), first, again, out, real=True)
                self.assertGreater(alpha[middle].min(), .99)            # edge-reaching also stays solid until answered
                self.assertFalse((told == 1).any())
                self.assertTrue((told[middle] == 2).all())

    def test_the_mark_stays_as_it_was_when_the_photo_rim_gives_nothing_back(self):
        import unittest.mock
        import layer_matte

        y, x = np.indices((120, 160))
        gap = (x >= 75) & (x < 87) & (y >= 70) & (y < 105)
        seen = []
        plain = layer_matte.plate_alpha
        with unittest.mock.patch.object(layer_matte, "known_photo_edge", return_value=None), \
                unittest.mock.patch.object(layer_matte, "plate_alpha", lambda p, b, g, mark, **k: seen.append(mark.sum()) or plain(p, b, g, mark, **k)):
            alpha, told, middle = self.gap((200, 60, 50), (100, 170, 240), (110, 180, 245), gap, real=True)
        self.assertEqual(seen, [95 * 120])
        self.assertFalse((told == 1).any())                             # nothing was opened, so nothing is told as opened
        if alpha[middle].min() > .5:
            self.assertTrue((told[middle] == 2).all())

    def edge(self, folder, picture, plate, mark, **more):
        for name, pixels in (("p", picture), ("b", plate), ("m", (mark * 255).astype(np.uint8))):
            Image.fromarray(pixels).save(folder / f"{name}.png")
        step = dict(kind="layeredge", input=str(folder / "p.png"), plate=str(folder / "b.png"), mask=str(folder / "m.png"), **more)
        run(step, folder / "out", lambda ref: ref, None)
        return json.loads((folder / "out/edges.json").read_text())

    def test_layeredge_hands_over_what_the_edge_over_the_plate_lacks_at_rest(self):
        from scipy.ndimage import gaussian_filter

        y, x = np.indices((128, 128))
        share = gaussian_filter(((x - 64) ** 2 + (y - 60) ** 2 < 900).astype(float), 1.6)
        plate = np.dstack([120 + x // 2, 150 - y // 3, 90 + (x + y) // 4]).astype(np.uint8)
        picture = np.rint(np.array([190, 60, 40]) * share[..., None] + plate * (1 - share[..., None])).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            told = self.edge(Path(tmp), picture, plate, share >= .5, engine="outline_cpu")
            open_ = lambda name: np.asarray(Image.open(Path(tmp) / "out" / name)).astype(float)  # noqa: E731
            front, rest = open_("foreground/000.png"), open_(told["rest"]["subject"]["file"])
            self.assertEqual(told["files"]["subject"]["rest"], told["rest"]["subject"]["file"])
        over = lambda under, v: under * (1 - v[..., 3:] / 255) + v[..., :3] * (v[..., 3:] / 255)  # noqa: E731
        near = gaussian_filter(share, 1) > 1e-3
        before, after = (np.abs(np.rint(laid) - picture).max(axis=2)[near].max() for laid in (over(plate, front), over(over(plate, front), rest)))
        self.assertEqual(told["rest"]["subject"]["max_diff"], before)
        self.assertGreater(before, 1)
        self.assertLessEqual(after, 1)
        self.assertTrue(any("000_rest.png" in w for w in told["warnings"]))

    def test_layeredge_cuts_pixel_art_hard_without_being_told_unless_told_not_to(self):
        cells = np.random.default_rng(3).integers(0, 6, (32, 32))
        plate = np.array([[40, 60, 90], [60, 90, 120], [90, 120, 90], [130, 110, 80], [70, 50, 60], [150, 160, 170]], np.uint8)[cells]
        picture = plate.copy()
        picture[8:22, 9:25] = np.array([[220, 60, 40], [250, 200, 60]], np.uint8)[cells[8:22, 9:25] % 2]
        mark = np.zeros((32, 32), bool)
        mark[8:22, 9:25] = True
        picture, plate, mark = (np.kron(v, np.ones((4, 4, 1) if v.ndim == 3 else (4, 4), np.uint8)) for v in (picture, plate, mark.astype(np.uint8)))
        with tempfile.TemporaryDirectory() as tmp:
            told = self.edge(Path(tmp), picture, plate, mark > 0, engine="outline_cpu")
            alpha = np.asarray(Image.open(Path(tmp) / "out/foreground/000.png"))[..., 3]
            np.testing.assert_array_equal(alpha, mark * 255)
            self.assertEqual(told["engine"], "hard")
            self.assertNotIn("rest", told)
            self.assertEqual(self.edge(Path(tmp), picture, plate, mark > 0, engine="outline_cpu", pixel_art=False)["engine"], "outline_cpu")

    def test_ground_between_the_fingers_of_pixel_art_is_asked_for(self):
        plate = np.full((60, 60, 3), (40, 60, 110), np.uint8)
        picture, mark = plate.copy(), np.zeros((60, 60), np.uint8)
        picture[15:45, 15:45] = (230, 180, 150)
        mark[15:45, 15:45] = 1
        picture[16, 24:26] = plate[16, 24:26]                   # taken along with the hand
        picture, plate, mark = (np.kron(v, np.ones((4, 4, 1) if v.ndim == 3 else (4, 4), np.uint8)) for v in (picture, plate, mark))
        with tempfile.TemporaryDirectory() as tmp:
            asked = self.edge(Path(tmp), picture, plate, mark > 0, engine="feynobg", inside_outline=True)
            self.assertTrue(any("P1 on places/gaps.png" in said for said in asked["warnings"]), asked["warnings"])
            self.edge(Path(tmp), picture, plate, mark > 0, engine="feynobg", inside_outline=True, places={"P1": "drop"})
            alpha = np.asarray(Image.open(Path(tmp) / "out/foreground/000.png"))[..., 3]
            self.assertFalse(alpha[64:68, 96:104].any())
            self.assertEqual(int((alpha < 255)[60:180, 60:180].sum()), 32)

    def test_flat_limb_keeps_its_line_and_its_cloth_on_cloth_of_its_colour(self):
        from test_flat_edges import _aa_composite, _make_flat_scene

        plate = _make_flat_scene()
        plate[60:200, 120:230] = (142, 98, 66)                                  # the coat
        mark = np.zeros(plate.shape[:2], bool)
        mark[90:130, 60:200] = True
        picture = _aa_composite(plate, np.full_like(plate, (45, 30, 25)), mark)
        inner = np.zeros_like(mark)
        inner[92:128, 62:198] = True
        inner[:, 140:142] = inner[:, 176:178] = False                           # a cuff that lies wholly on the coat
        picture = _aa_composite(picture, np.full_like(plate, (142, 98, 66)), inner)
        with tempfile.TemporaryDirectory() as tmp:
            with patch("layer_matte._is_flat_art", return_value=True), patch("layer_matte.flat_against") as whole_areas:
                self.edge(Path(tmp), picture, plate, mark, engine="feynobg", inside_outline=True, limb=True)
            alpha = np.asarray(Image.open(Path(tmp) / "out/foreground/000.png"))[..., 3]
        whole_areas.assert_not_called()                                         # they would take the cuff for the coat
        self.assertGreaterEqual(int(alpha[92:128, 62:198].min()), 250)

    def test_only_a_limb_goes_without_whole_areas_of_one_colour(self):
        from capabilities.layeredge.plan import validate
        from test_flat_edges import _aa_composite, _make_flat_scene
        import layer_matte

        plate = _make_flat_scene()
        mark = np.zeros(plate.shape[:2], bool)
        mark[85:154, 66:169] = True                                             # a painted shelf
        picture = _aa_composite(plate, np.full_like(plate, (45, 25, 19)), mark)
        for more, calls in (({}, True), ({"limb": True}, False)):
            with self.subTest(more), tempfile.TemporaryDirectory() as tmp, patch("layer_matte._is_flat_art", return_value=True), \
                    patch("layer_matte.flat_against", wraps=layer_matte.flat_against) as whole_areas:
                self.edge(Path(tmp), picture, plate, mark, engine="feynobg", inside_outline=True, **more)
                self.assertEqual(whole_areas.called, calls)
        with self.assertRaisesRegex(ValueError, "limb"):
            validate(dict(input="p.png", mask="m.png", limb=True))

    def test_known_photo_edge_fits_a_shared_ramp_and_rejects_a_bad_sample(self):
        from layer_matte import known_photo_edge

        y, x = np.indices((48, 56))
        mark = (x >= 8) & (x < 46) & (y >= 4) & (y < 44)
        prior = np.where(mark, np.clip((x - 10) / 3, 0, 1), 0)
        plate = np.full((48, 56, 3), (70, 110, 190), np.uint8)
        foreground = np.array((230, 45, 11), np.uint8)
        source = np.rint(prior[..., None] * foreground + (1 - prior[..., None]) * plate).astype(np.uint8)
        source[:, 3] = (200, 32, 11)  # independent repaint well outside the rim
        source[24, 11] = plate[24, 11]  # a single bad sample must not cut a nick
        rgba = known_photo_edge(source, plate, mark, prior, 8)
        self.assertFalse(rgba[16:32, :8].any())
        self.assertTrue((rgba[16:32, 14:40, 3] == 255).all())
        expected = np.rint(prior[18:31, 11:13] * 255)
        np.testing.assert_allclose(rgba[18:31, 11:13, 3], expected, atol=10)
        np.testing.assert_array_equal(rgba[18:31, 11:13, :3], np.broadcast_to(foreground, (13, 2, 3)))

    def test_a_line_with_soft_sides_is_no_hard_step_and_a_hard_line_keeps_its_ink(self):
        import layer_matte

        grain = np.random.default_rng(3).integers(-7, 8, (200, 200, 1))
        y, x = np.indices((200, 200))
        far = np.hypot(y - 100, x - 100)
        plate = np.clip(np.array((150, 170, 110)) + grain, 0, 255).astype(np.uint8)
        paint = np.clip(np.array((60, 70, 120)) + grain, 0, 255)
        ink = (far >= 70) & (far < 73)
        hard = np.where((far < 73)[..., None], paint, plate).astype(np.uint8)
        hard[ink] = 5
        soft = (np.clip(73.5 - far, 0, 1)[..., None] * (paint * np.clip(70.5 - far, 0, 1)[..., None]) + plate * np.clip(far - 72.5, 0, 1)[..., None])
        self.assertFalse(layer_matte._hard_flat_or_pixel(np.rint(soft).astype(np.uint8), far < 71.5))
        self.assertTrue(layer_matte._hard_flat_or_pixel(hard, far < 70))
        cutout = np.clip((74.5 - far) / 3, 0, 1).astype(np.float32)               # it sees the line, softer than it is
        alpha, colour = layer_matte.against(hard, plate, far < 70, 2, coverage=cutout)
        self.assertGreater(((alpha > .5) & (colour.max(axis=2) < 40))[ink].mean(), .97)

    def test_a_strip_between_the_mask_and_the_line_belongs_to_the_thing(self):
        import layer_matte

        grain = np.random.default_rng(5).integers(-6, 7, (200, 200, 1))
        y, x = np.indices((200, 200))
        far = np.hypot(y - 100, x - 100)
        plate = np.clip(np.array((90, 120, 90)) + grain, 0, 255).astype(np.uint8)
        picture = np.where((far < 70)[..., None], np.clip(np.array((190, 110, 60)) + grain, 0, 255), plate).astype(np.uint8)
        ink = (far >= 67) & (far < 70)
        picture[ink | (far >= 63) & (far < 64)] = 8                              # the outline, and an inner line on which the mask ends
        silent = np.where(far < 64, 1, np.nan).astype(np.float32)
        grown = layer_matte.to_its_line(picture, plate, far < 64, silent)
        self.assertGreater(grown[far < 69].mean(), .99)
        self.assertFalse(grown[far >= 71].any())
        shaded = picture.copy()
        shaded[(far >= 70) & (far < 74)] //= 2                                  # where the outline has its line, a shadow beside it stays
        self.assertFalse(layer_matte.to_its_line(shaded, plate, far < 70, silent)[far >= 71].any())
        hand = plate.copy()                                                     # `after` shows the line too: it is that of a finger on the thing
        hand[ink] = 8
        self.assertFalse(layer_matte.to_its_line(picture, hand, far < 64, silent)[far >= 65].any())
        sees = np.where(far < 70, 1, 0).astype(np.float32)                      # what the cutout counts to it, but for the outline of what stays
        bare = np.where((far < 70)[..., None], np.array((190, 110, 60), np.uint8), plate)
        self.assertFalse(layer_matte.to_its_line(bare, plate, far < 60, sees)[far >= 60].any())          # no line there, nothing to go out to
        bare[ink] = 8
        self.assertGreater(layer_matte.to_its_line(bare, plate, far < 60, sees)[far < 69].mean(), .99)
        self.assertFalse(layer_matte.to_its_line(bare, plate, far < 60, sees, far >= 60)[far >= 61].any())
        denied = np.where(far < 64, 1, 0).astype(np.float32)
        self.assertFalse(layer_matte.to_its_line(picture, plate, far < 64, denied)[far >= 64].any())

    def test_paint_beyond_the_mark_waits_for_a_line_at_its_own_place_of_the_rim(self):
        import layer_matte

        y, x = np.indices((240, 240))
        far, half = np.hypot(y - 120, x - 120), x < 120
        plate = np.full((240, 240, 3), (150, 185, 200), np.uint8)
        picture = np.full_like(plate, (190, 215, 225))                          # the ground came back in another tone
        picture[far < 80] = (120, 75, 45)
        picture[(far >= 60) & (far < 80) & ~half] = (45, 38, 34)                # dark ends, as those of feathers, and no line
        picture[(far >= 77) & (far < 80) & half] = 8                            # on this side it is drawn
        sees = (far < 86).astype(np.float32)                                    # a coarse cutout, with ground in it
        grown = layer_matte.to_its_line(picture, plate, far < 72, sees)
        self.assertGreater(grown[(far < 79) & (x < 110)].mean(), .99)
        self.assertFalse(grown[(far >= 72) & (x > 130)].any())
        self.assertFalse(grown[far >= 81].any())

    @staticmethod
    def inked(ink=(12, 12, 16), line=3., step=3):
        """A pale round thing with an even soft line on blue ground: (picture, ground, mark that cuts through the line in stairs, cutout)."""
        y, x = np.indices((90, 90))
        far = 30 - np.hypot(y - 45, x - 45)                                     # how deep inside the outer edge of the line
        thing, paint = np.clip(far + .5, 0, 1), np.clip(far - line + .5, 0, 1)
        plate = np.full((90, 90, 3), (172, 214, 233), np.uint8)
        body = paint[..., None] * np.array((195, 179, 159)) + (1 - paint[..., None]) * np.array(ink)
        picture = np.rint(thing[..., None] * body + (1 - thing[..., None]) * plate).astype(np.uint8)
        steps = np.hypot(y // step * step + step // 2 - 45, x // step * step + step // 2 - 45)
        return picture, plate, steps < 30 - line / 2, thing.astype(np.float32)

    def test_a_drawn_line_belongs_to_the_thing_in_its_whole_width_and_as_soft_as_it_is(self):
        from layer_matte import known_photo_edge

        for ink in ((12, 12, 16), (96, 40, 30)):
            picture, plate, mark, cover = self.inked(ink)
            for told in (cover, np.where(mark, 1, np.nan).astype(np.float32)):   # also where the cutout says nothing beside the mark
                with self.subTest(ink=ink, told=bool(np.isfinite(told).all())):
                    rgba = known_photo_edge(picture, plate, mark, told, 3)
                    if np.isfinite(told).all():
                        self.assertLess(np.abs(rgba[..., 3] / 255 - cover).max(), .2)
                    line = mark & (cover >= 1)                                   # before, it was pale wherever it was not quite solid
                    self.assertGreater(rgba[line, 3].min(), 200)
                    self.assertLess(np.abs(rgba[line, :3].astype(int) - picture[line]).max(), 60)
                    outer = ~mark & (cover >= 1) & (rgba[..., 3] > 25)
                    self.assertGreater(outer.sum(), .6 * (~mark & (cover >= 1)).sum())
                    self.assertLess(np.abs(rgba[outer, :3].astype(int) - ink).max(), 60)

    def test_where_the_cutout_says_nothing_the_line_does_not_follow_the_stairs_of_the_mark(self):
        from layer_matte import against

        picture, plate, mark, cover = self.inked(line=5., step=5)
        alpha, _ = against(picture, plate, mark, coverage=np.full(mark.shape, np.nan, np.float32), pixel_art=False, independent=True)
        off = np.count_nonzero(np.abs(alpha - cover) > .35)
        self.assertLess(off, 150)                                              # 230 when the line ended at the mark's stairs

    def test_a_line_wider_than_the_band_is_read_section_by_section(self):
        from photo_rim import outer_line

        picture, plate, _, cover = self.inked(line=6.)
        y, x = np.indices(cover.shape)
        mark = np.hypot(y - 45, x - 45) < 24.5                                   # the finder left the line out
        picture[44:47, 76:] = (12, 12, 16)                                       # a joint of the wall runs into it
        plate[44:47, 76:] = (12, 12, 16)
        line = outer_line(picture, plate, mark, 8)
        self.assertGreater((line & (cover >= 1)).sum() / ((cover >= 1) & ~mark).sum(), .9)
        self.assertFalse(line[44:47, 78:].any())
        self.assertFalse(outer_line(picture, plate, mark, 8, least=7).any())      # the caller reaches as far
        shade = np.where(((cover > 0) & ~mark)[..., None], plate * .65, picture).astype(np.uint8)
        self.assertFalse(outer_line(shade, plate, mark, 8).any())                # a shade is the ground, only darker

    def test_a_line_beside_a_shadow_as_black_keeps_its_own_width(self):
        from layer_matte import known_photo_edge, without_corners
        from photo_rim import outer_line

        picture, plate, _, thing = self.inked(line=4.)
        y, x = np.indices(thing.shape)
        whole = np.hypot(y - 45, x - 45) < 30
        dark = ~whole & (x > 62) & (abs(y - 45) < 18) & (x < 45 + 38 - abs(y - 45) / 6)      # a shadow on the wall right behind the line
        picture[dark] = (12, 12, 16)
        self.assertLess(np.count_nonzero(outer_line(picture, plate, whole, 8) & dark), 40)
        short = np.where(x > 62, np.hypot(y - 45, x - 45) < 26, whole).astype(np.float32)   # the cutout ends inside the line there
        kept, = without_corners(picture, [whole], [(np.s_[:, :], short)])
        np.testing.assert_array_equal(kept, whole)
        alpha = known_photo_edge(picture, plate, whole, short, 3)[..., 3] / 255
        self.assertLess(np.count_nonzero((alpha > .5) & dark), 40)
        self.assertGreater(alpha[whole & (x > 62)].min(), .2)

    def test_a_line_about_as_wide_as_the_band_is_followed_whole_or_not_at_all(self):
        from photo_rim import _one_line

        width = np.where(np.arange(80) % 20 < 10, 3., 3.6)
        even = _one_line(width, 3, "wrap")
        self.assertGreater(even.min(), 2.9)
        self.assertLess(np.abs(np.diff(even)).max(), .2)
        self.assertFalse(_one_line(np.full(80, 3.), 3, "wrap").any())

    def test_a_rounded_corner_of_the_ground_leaves_the_mask_and_a_pale_sleeve_stays(self):
        from layer_matte import without_corners

        picture = np.full((160, 160, 3), (172, 214, 233), np.uint8)
        thing = np.zeros((160, 160), bool)
        thing[20:140, 20:70] = thing[90:140, 20:140] = True
        picture[thing] = (60, 50, 45)
        mask = thing.copy()
        for k in range(12):
            mask[78 + k, 70:70 + k + 1] = True                                   # the finder cuts the corner
        cover = thing.astype(np.float32)
        slim, = without_corners(picture, [mask], [(np.s_[:, :], cover)])
        np.testing.assert_array_equal(slim, thing)
        picture[mask & ~thing] = (235, 90, 60)                                   # paint of its own is no ground
        kept, = without_corners(picture, [mask], [(np.s_[:, :], cover)])
        np.testing.assert_array_equal(kept, mask)

    def test_a_strip_of_the_mark_with_its_own_edge_to_the_ground_stays(self):
        from layer_matte import beyond

        picture = np.full((200, 200, 3), (150, 150, 152), np.uint8)              # a grey roof, and grey hair before it
        mask = np.zeros((200, 200), bool)
        mask[40:180, 50:150] = True
        picture[37:180, 47:153] = 8
        picture[mask] = (156, 157, 160)
        cover = mask.astype(np.float32)
        cover[:80, 90:120] = 0                                                   # the cutout saw nothing of it here
        after = np.full_like(picture, (150, 150, 152))
        after[40:180, 50:150] = np.where(np.indices((140, 100))[:1].transpose(1, 2, 0) % 12 < 6, (40, 34, 30), (175, 170, 168))      # beams of a roof behind the head
        _, strip = beyond(picture, after, [mask], [(np.s_[:, :], cover)], np.zeros_like(mask))
        self.assertFalse(strip.any())

    def test_a_line_two_things_share_goes_to_the_front_one_without_a_slit(self):
        from layer_matte import shared_lines

        picture = np.full((120, 160, 3), (200, 180, 160), np.uint8)
        picture[:, 80:] = (110, 70, 40)
        picture[:, 78:83] = 6
        front, back = np.zeros((2, 120, 160), bool)
        front[10:110, 20:79] = back[10:110, 82:140] = True
        cover = np.zeros((120, 160), np.float32)
        cover[10:110, 20:140] = 1
        a, b = shared_lines(picture, [front, back], [(np.s_[:, :], cover)] * 2)
        self.assertTrue(a[20:100, 78:83].all())
        self.assertFalse((a & b).any())
        self.assertTrue((a | b)[20:100, 20:140].all())
        front[:, 77:], back[:, :83] = False, False                              # six px wide, and neither mask has any of it
        picture[:, 77:83] = 6
        a, b = shared_lines(picture, [front, back], [(np.s_[:, :], cover)] * 2)
        self.assertTrue(a[20:100, 77:83].all())
        self.assertFalse(b[20:100, 77:83].any())

    def test_known_photo_edge_declines_plate_with_copied_inner_patch(self):
        from layer_matte import known_photo_edge

        source = np.full((40, 40, 3), 110, np.uint8)
        source[:, ::2] += 25
        plate = np.full_like(source, 50)
        plate[13:27, 13:27] = source[13:27, 13:27]
        mark = np.zeros(source.shape[:2], bool)
        mark[6:34, 6:34] = True
        self.assertIsNone(known_photo_edge(source, plate, mark, mark.astype(np.float32), 4))

    def test_equal_dark_colours_keep_solid_shape_and_a_narrow_ramp(self):
        from layer_matte import known_photo_edge

        y, x = np.indices((32, 40))
        mark = (x >= 5 + y // 2) & (x < 32) & (y >= 4) & (y < 26)
        source = np.full((32, 40, 3), 21, np.uint8)
        coverage = np.where(mark, .55, 0).astype(np.float32)
        rgba = known_photo_edge(source, source, mark, coverage, 8)
        self.assertIsNotNone(rgba)
        self.assertTrue((rgba[12:20, 18:29, 3] == 255).all())
        self.assertTrue(((rgba[8:24, :, 3] > 0) & (rgba[8:24, :, 3] < 255)).any())
        from scipy.ndimage import binary_dilation
        self.assertFalse(rgba[~binary_dilation(mark, iterations=1)].any())

    def test_known_photo_edge_uses_local_width_on_two_sides_of_one_layer(self):
        from layer_matte import known_photo_edge

        y, x = np.indices((40, 60))
        mark = (y >= 4) & (y < 36) & (x >= 8) & (x < 52)
        actual = np.where(mark, np.clip((52 - x) / 8, 0, 1), 0)
        plate = np.full((40, 60, 3), 35, np.uint8)
        source = np.rint(35 + actual[..., None] * (np.array([105, 160, 205]) - 35)).astype(np.uint8)
        learned = np.where(mark & (x >= 8) & (x < 15), .6, actual)
        result = known_photo_edge(source, plate, mark, learned, 10)
        self.assertTrue((result[16:24, 10:15, 3] == 255).all())
        self.assertTrue(((result[16:24, 46:50, 3] > 0) & (result[16:24, 46:50, 3] < 255)).all())

    def test_known_photo_edge_keeps_learned_strand_and_respects_front(self):
        from layer_matte import known_photo_edge

        mark = np.zeros((40, 40), bool)
        mark[10:30, 18] = True
        learned = mark.astype(np.float32) * .7
        learned[12:28, 19] = .3
        plate = np.full((40, 40, 3), (20, 50, 100), np.uint8)
        red = np.array([220, 90, 40], np.uint8)
        source = np.rint(plate + learned[..., None] * (red.astype(float) - plate)).astype(np.uint8)
        guide = make_trimap(mark, 3)
        guide[20:24, 19] = 0
        result = known_photo_edge(source, plate, mark, learned, 3, guide=guide)
        np.testing.assert_array_equal(result[12:18, 18:20, 3], np.rint(learned[12:18, 18:20] * 255))
        self.assertFalse(result[20:24, 19].any())

    def test_known_photo_edge_plate_overrides_false_learned_halo_and_repaint_outside(self):
        from layer_matte import known_photo_edge

        plate = np.full((25, 32, 3), (70, 110, 190), np.uint8)
        source = plate.copy()
        mark = np.zeros(plate.shape[:2], bool)
        mark[4:21, 6:26] = True
        source[4:21, 8:26] = (230, 45, 11)
        source[4:21, 7] = (117, 91, 137)
        source[:, 3] = (200, 32, 11)  # independent repaint, outside the mark
        prior = np.full(mark.shape, 0.05, np.float32)
        prior[:, 6] = .45  # similarity to the plate overrides the learned halo
        rgba = known_photo_edge(source, plate, mark, prior, 3)
        self.assertFalse(rgba[7:18, :6].any())
        self.assertFalse(rgba[7:18, 6].any())
        self.assertTrue((rgba[9:16, 10:21, 3] == 255).all())
        self.assertTrue(((rgba[7:18, 7, 3] > 0) & (rgba[7:18, 7, 3] < 255)).all())

    def test_known_photo_edge_narrow_strap_end_does_not_restore_false_exterior_scrap(self):
        from layer_matte import known_photo_edge

        # 10-px-wide strap: normal rays cross to the far side where learned drops 1 -> 0.
        # That far-side exit must not trigger strand fallback and paste a false exterior scrap.
        h, w = 64, 64
        mark = np.zeros((h, w), bool)
        mark[14:54, 26:36] = True
        plate = np.full((h, w, 3), (120, 132, 108), np.uint8)
        source = plate.copy()
        source[mark] = (105, 58, 52)
        learned = mark.astype(np.float32)
        learned[14:32, 36:43] = 0.92  # false exterior vest scrap beside the narrow strap tip
        rgba = known_photo_edge(source, plate, mark, learned, 12)
        self.assertFalse(rgba[16:30, 37:44, 3].any())
        self.assertTrue((rgba[18:50, 28:34, 3] == 255).all())

    def test_known_photo_edge_cast_shadow_outside_mark_does_not_bulge(self):
        from layer_matte import known_photo_edge

        # Cast shadow on warm vest outside both mark and learned matte shares the foreground colour axis.
        h, w = 64, 72
        mark = np.zeros((h, w), bool)
        mark[10:54, 28:58] = True
        plate = np.full((h, w, 3), (145, 130, 105), np.uint8)
        fg = np.array([95, 48, 34], np.uint8)
        source = plate.copy()
        source[mark] = fg
        # Shadow 1..5 px outside left edge of mark (x=23..27) darkened toward fg
        for step, x in enumerate(range(23, 28)):
            t = 0.25 + 0.12 * step
            source[14:50, x] = np.rint(t * fg + (1 - t) * plate[14:50, x]).astype(np.uint8)
        learned = mark.astype(np.float32)
        rgba = known_photo_edge(source, plate, mark, learned, 12)
        self.assertFalse((rgba[18:46, 22:27, 3] > 20).any())
        self.assertTrue((rgba[18:46, 32:52, 3] == 255).all())

    def test_pixel_art_and_hard_flat_art_skip_photo_rim_and_second_matte(self):
        from layer_matte import against, cut_marked

        # 1. Measured 4x4 pixel art grid stays binary in against (both band=None and explicit band=4)
        rng = np.random.default_rng(7)
        pal = np.array([[40, 180, 60], [200, 50, 40], [30, 40, 120], [220, 200, 50]], np.uint8)
        px_bg = np.repeat(np.repeat(pal[rng.integers(0, len(pal), size=(32, 32))], 4, axis=0), 4, axis=1)
        px_src = px_bg.copy()
        px_mk = np.zeros((128, 128), bool)
        px_mk[32:96, 32:96] = True
        px_src[px_mk] = (200, 50, 40)
        for band in (None, 4):
            alpha, _ = against(px_src, px_bg, px_mk, band=band, coverage=px_mk.astype(np.float32))
            self.assertFalse(((alpha > 0) & (alpha < 1)).any())

        # 2. Hard flat art (1-px step) stays binary in against and spawns no second matte pass in cut_marked
        flat_bg = np.full((128, 128, 3), (60, 150, 220), np.uint8)
        flat_src = flat_bg.copy()
        flat_mk = np.zeros((128, 128), bool)
        flat_mk[30:98, 30:98] = True
        flat_src[flat_mk] = (230, 80, 40)
        a_flat, _ = against(flat_src, flat_bg, flat_mk, coverage=flat_mk.astype(np.float32))
        self.assertFalse(((a_flat > 0) & (a_flat < 1)).any())

        def fake_refine(jobs, *, engine, **options):
            for _, rows in jobs:
                for row in rows:
                    row["alpha"] = (row["mask"] >= 0.5).astype(np.float32)
                    row["matte"] = {"engine": "outline_cpu" if engine == "auto" else engine}

        for src, bg, mk in ((flat_src, flat_bg, flat_mk), (px_src, px_bg, px_mk)):
            with tempfile.TemporaryDirectory() as workdir, patch("layer_matte.refine", side_effect=fake_refine) as mref:
                res, = cut_marked([{"picture": src, "behind": bg, "mask": mk}], workdir=workdir, engine="auto")
            self.assertEqual(mref.call_count, 1)
            self.assertFalse(((res[..., 3] > 0) & (res[..., 3] < 255)).any())

    def test_known_photo_edge_guards_one_pixel_canvas_and_missing_coverage(self):
        from layer_matte import known_photo_edge

        for shape in ((1, 1), (1, 16), (16, 1)):
            s = np.full((*shape, 3), (200, 80, 40), np.uint8)
            p = np.full((*shape, 3), (40, 120, 200), np.uint8)
            m = np.ones(shape, bool)
            out = known_photo_edge(s, p, m, m.astype(np.float32), 4)
            self.assertEqual(out.shape, (*shape, 4))
            self.assertTrue((out[..., 3] == 255).all())
        s = np.full((32, 32, 3), (40, 120, 200), np.uint8)
        m = np.zeros((32, 32), bool)
        m[8:24, 8:24] = True
        s[m] = (200, 80, 40)
        out = known_photo_edge(s, np.full_like(s, (40, 120, 200)), m, None, 4)
        self.assertEqual(out.shape, (32, 32, 4))
        self.assertTrue((out[12:20, 12:20, 3] == 255).all())

    def test_marked_photo_refits_only_the_disputed_part_of_a_crisp_outline(self):
        import cv2
        from layer_matte import cut_marked

        mark = np.zeros((48, 48), bool)
        mark[8:40, 8:40] = True
        plate = np.full((48, 48, 3), 101, np.uint8)
        source = plate.copy()
        source[mark] = 183
        source = cv2.GaussianBlur(source, (3, 3), 0.7)  # photographic 1-px antialiased rim
        crisp = mark.copy()
        crisp[14:34, 40:42] = True
        crisp[20:22, 7] = True

        def refine(jobs, *, engine, **options):
            row = jobs[0][1][0]
            row["alpha"] = (crisp if engine == "auto" else mark).astype(np.float32)
            row["matte"] = {"engine": "outline_cpu" if engine == "auto" else engine}

        with tempfile.TemporaryDirectory() as workdir, \
                patch("layer_matte.refine", side_effect=refine), \
                patch("layer_matte.drawn", return_value=False), \
                patch("layer_matte.with_outline", side_effect=lambda _, body, *_args: body):
            result, = cut_marked([{"picture": source, "behind": plate, "mask": mark}], workdir=workdir)
        self.assertTrue((result[16:32, 40, 3] < 128).all())
        self.assertFalse(result[16:32, 41, 3].any())
        self.assertTrue((result[20:22, 7, 3] == 255).all())
        self.assertTrue((result[12:36, 12:36, 3] == 255).all())

    def test_plate_unmixes_fractional_colour_in_both_spaces(self):
        foreground = np.broadcast_to(np.array([55, 135, 215], np.uint8), (6, 9, 3))
        plate = np.broadcast_to(np.array([170, 54, 48], np.uint8), foreground.shape)
        alpha = np.broadcast_to(np.arange(9) * 32 / 255, foreground.shape[:2]).clip(0, 1)
        a = alpha[..., None]
        srgb_source = np.rint(foreground * a + plate * (1 - a)).astype(np.uint8)
        linear_source = linear_to_srgb(srgb_to_linear(foreground) * a + srgb_to_linear(plate) * (1 - a))
        for space, source in (("srgb", srgb_source), ("linear", linear_source)):
            with self.subTest(space=space):
                rgba, report = recover_foreground(source, alpha, plate=plate, blend_space=space)
                self.assertEqual(report["background"], "plate")
                np.testing.assert_array_equal(rgba[..., 3], np.rint(alpha * 255))
                self.assertLessEqual(np.abs(rgba[:, 3:, :3].astype(float) - foreground[:, 3:]).max(), 3)
                self.assertFalse(rgba[:, 0, :3].any())

    def test_cpu_trimap_preserves_anchors_and_line_recovers_opacity(self):
        a = np.ones((24, 24), np.float32)
        a[:, :9] = 0
        a[:, 9], a[:, 10] = 0.25, 0.75
        source = np.repeat(np.rint(255 * a)[..., None], 3, axis=2).astype(np.uint8)
        rough = a >= 0.5
        trimap = make_trimap(rough, 3)
        result = cpu_alpha(source, trimap, rough)
        np.testing.assert_array_equal(result[trimap == 0], 0)
        np.testing.assert_array_equal(result[trimap == 255], 1)
        np.testing.assert_allclose(result[4:-4, 9:11], a[4:-4, 9:11], atol=0.08)
        self.assertTrue((trimap[:, -1] == 255).all())

    def test_none_exports_supplied_coverage_without_refinement(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.new("RGB", (3, 1)).save(tmp / "source.png")
            mask = np.array([[0, 88, 255]], dtype=np.uint8)
            Image.fromarray(mask).save(tmp / "mask.png")
            step = {"input": "source.png", "mask": "mask.png", "engine": "none"}
            dest = tmp / "none"
            path = run(step, dest, lambda p: tmp / p, None)
            item = json.loads(path.read_text())["elements"][0]
            self.assertIn("alpha", item)
            with Image.open(dest / item["alpha"]) as image:
                np.testing.assert_array_equal(np.asarray(image), mask)
            self.assertNotIn("foreground", item)

    def test_mask_entrypoint_exports_alpha_and_cutout_for_hard_and_given(self):
        src = np.full((14, 20, 4), 255, np.uint8)
        src[..., :3] = (80, 140, 210)
        mask = np.zeros(src.shape[:2], np.uint8)
        mask[2:12, 7:12] = 255
        mask[2:12, 6] = 96
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.fromarray(src).save(tmp / "source.png")
            Image.fromarray(mask).save(tmp / "mask.png")
            for engine in ("hard", "given"):
                with self.subTest(engine=engine):
                    step = {"input": "source.png", "mask": "mask.png", "engine": engine}
                    dest = tmp / engine
                    path = run(step, dest, lambda p: tmp / p, None)
                    item = json.loads(path.read_text())["elements"][0]
                    expected = mask if engine == "given" else (mask >= 128).astype(np.uint8) * 255
                    with Image.open(dest / item["alpha"]) as im:
                        np.testing.assert_array_equal(np.asarray(im), expected)
                    with Image.open(dest / item["foreground"]) as im:
                        out = np.asarray(im)
                    np.testing.assert_array_equal(out[..., 3], expected)
                    np.testing.assert_array_equal(out[expected == 255, :3], src[expected == 255, :3])

    def test_pixel_art_refines_by_whole_source_cells(self):
        rng = np.random.default_rng(12)
        palette = np.array([(32, 60, 80), (200, 175, 130), (60, 80, 116), (220, 230, 210)], np.uint8)
        source = palette[rng.integers(len(palette), size=(28, 32))].repeat(4, axis=0).repeat(4, axis=1)
        mask = np.zeros(source.shape[:2], np.uint8)
        mask[9:20, 13:24] = 255  # Most of each cell is present, but the outline cuts through the edge cells.
        expected = np.zeros_like(mask)
        expected[8:20, 12:24] = 255
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.fromarray(source).save(tmp / "source.png")
            Image.fromarray(mask).save(tmp / "mask.png")
            dest = tmp / "edge"
            run({"input": "source.png", "mask": "mask.png", "pixel_art": True}, dest, lambda p: tmp / p, None)
            report = json.loads((dest / "edges.json").read_text())
            self.assertEqual(report["engine"], "hard")
            self.assertEqual(report["pixel_grid"]["grid_size"], 4)
            with Image.open(dest / "cutout.png") as image:
                np.testing.assert_array_equal(np.asarray(image.getchannel("A")), expected)

    def test_partial_source_keeps_straight_colour(self):
        source = np.full((3, 3, 4), (180, 90, 20, 127), np.uint8)
        rgba, facts = recover_foreground(source, source[..., 3] / 255)
        self.assertEqual(facts["background"], "unused")
        np.testing.assert_array_equal(rgba, source)

    def test_stack_unmixes_a_hard_cut_without_thinning_a_stroke(self):
        plate = np.full((20, 24, 4), (245, 245, 245, 255), np.uint8)
        source = plate.copy()
        source[4:16, 6:16, :3] = (45, 85, 125)
        source[4:16, 5, :3] = (145, 165, 185)
        source[10, 16:21, :3] = (45, 85, 125)
        cutout = source.copy()
        cutout[..., 3] = 0
        cutout[4:16, 5:16, 3] = 255
        cutout[10, 16:21, 3] = 255
        layers = LayerSet(24, 20)
        layers.add("plate", plate, role="background")
        body = layers.add("subject", cutout)
        self.assertGreater(recover_plate_edges(layers, source)["subject"], 0)
        np.testing.assert_allclose(body.alpha[6:14, 5], 128, atol=1)
        np.testing.assert_allclose(body.rgba[6:14, 5, :3], source[6:14, 6, :3], atol=2)
        np.testing.assert_array_equal(body.rgba[10, 17:21], cutout[10, 17:21])
        np.testing.assert_array_equal(body.alpha > 0, cutout[..., 3] > 0)
        self.assertLessEqual(np.abs(layers.composite().astype(int) - source).max(), 2)
        hard = LayerSet(24, 20)
        hard.add("plate", plate, role="background")
        hard.add("subject", cutout)
        import layer_steps
        for unmix in (True, False):                    # the single layerclean step does what layerise does
            out, report = layer_steps.clean(hard, source, unmix=unmix)
            self.assertEqual("plate_edges" in report, unmix)
            self.assertEqual(int(out.ordered()[1].alpha[10, 5]) < 255, unmix)

    def test_plate_edges_only_on_the_outer_edge_and_only_where_they_help(self):
        plate = np.full((20, 24, 4), (245, 245, 245, 255), np.uint8)
        source = plate.copy()
        source[4:16, 6:16, :3] = (45, 85, 125)
        source[4:16, 5, :3] = (145, 165, 185)          # a hard-cut rim mixed with the plate: recovered
        cutout = source.copy()
        cutout[..., 3] = 0
        cutout[4:16, 5:16, 3] = 255
        layers = LayerSet(24, 20)
        layers.add("plate", plate, role="background")
        body = layers.add("subject", cutout)
        facts = recover_plate_edges(layers, source)
        self.assertGreater(facts["subject"], 0)
        np.testing.assert_allclose(body.alpha[6:14, 5], 128, atol=1)
        new = cutout.copy()                            # what an estimator might propose:
        new[4:16, 5, 3] = 140                          # the rim, joined to the outside: taken
        new[9, 5, 3] = 20                              # a pinhole in it: kept as it was
        new[10, 10, 3] = 200                           # a lone pixel inside, not deep enough for a pinhole: kept
        out = layer_cleanup._outer_edge_only(cutout, new)
        self.assertEqual(int(out[6, 5, 3]), 140)
        self.assertEqual(int(out[9, 5, 3]), 255)
        self.assertEqual(int(out[10, 10, 3]), 255)
        dark = plate.copy()
        dark[..., :3] = 10
        source = dark.copy()
        source[4:16, 6:16, :3] = 200
        source[4:16, 5, :3] = 105                      # a darker rim: recovery makes nothing less pale
        cutout = source.copy()
        cutout[..., 3] = 0
        cutout[4:16, 5:16, 3] = 255
        layers = LayerSet(24, 20)
        layers.add("plate", dark, role="background")
        grey = layers.add("subject", cutout)
        facts = recover_plate_edges(layers, source)
        self.assertIn("subject", facts["skipped"])
        np.testing.assert_array_equal(grey.rgba, cutout)

    def test_known_pigment_recovers_translucent_interior(self):
        yy, xx = np.mgrid[:25, :31]
        alpha = np.clip(0.6 - np.hypot((xx - 15) / 18, (yy - 12) / 14), 0, 1).astype(np.float32)
        plate = np.stack((65 + xx, 126 + 2 * yy, 32 + xx), axis=-1).astype(np.uint8)
        pigment = [216, 228, 239]
        source = np.rint(plate * (1 - alpha[..., None]) + np.array(pigment) * alpha[..., None]).astype(np.uint8)
        support = alpha > 0
        trimap = np.where(support, 128, 0).astype(np.uint8)
        out = cpu_alpha(source, trimap, support, plate=plate, foreground_rgb=pigment)
        np.testing.assert_allclose(out, alpha, atol=0.005)

    def test_plate_engine_recovers_edge_over_textured_background(self):
        yy, xx = np.mgrid[:24, :28]
        plate = np.stack((44 + (xx * 53) % 130, 65 + (yy * 67) % 118, 70 + (xx * 37) % 140), axis=-1)
        alpha = np.where(xx >= 12, 1., 0.)
        alpha[:, 10:12] = (0.25, 0.75)
        source = np.rint(plate * (1 - alpha[..., None]) + np.array([221, 76, 37]) * alpha[..., None])
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.fromarray(source.astype(np.uint8)).save(tmp / "source.png")
            Image.fromarray(plate.astype(np.uint8)).save(tmp / "plate.png")
            Image.fromarray(np.where(xx >= 9, 255, 0).astype(np.uint8)).save(tmp / "rough.png")
            step = {"input": "source.png", "mask": "rough.png", "engine": "plate_cpu"}
            with self.assertRaisesRegex(ValueError, "aligned plate"):
                run(step, tmp / "missing", lambda p: tmp / p, None)
            step["plate"] = "plate.png"
            doc = run(step, tmp / "out", lambda p: tmp / p, None)
            item = json.loads(doc.read_text())["elements"][0]
            with Image.open(doc.parent / item["alpha"]) as out:
                np.testing.assert_allclose(np.asarray(out) / 255, alpha, atol=0.024)

    def test_the_default_never_depends_on_what_is_installed(self):
        import layer_matte

        self.assertEqual(select_engine(has_plate=True), "vitmatte_base")
        self.assertEqual(select_engine(), "vitmatte_base")
        with tempfile.TemporaryDirectory() as tmp, patch("segment.find_model_dir", side_effect=FileNotFoundError("none")):
            item = {"out_mask": str(Path(tmp) / "a.png")}
            with self.assertRaisesRegex(FileNotFoundError, "install --component vitmatte_base"):
                layer_matte.vitmatte([item], engine="vitmatte_base")
            for removed in ("vitmatte", "vitmatte_small", "vitmatte_360"):
                with self.assertRaisesRegex(ValueError, "was removed.*vitmatte_base"):
                    layer_matte.vitmatte([item], engine=removed)
                with self.assertRaisesRegex(ValueError, "was removed.*vitmatte_base"):
                    select_engine(removed)

    def test_a_large_crop_is_solved_in_small_tiles_without_a_seam(self):
        """Memory grows with the square of the crop, so no tile may exceed TILE, and only tiles with an edge count."""
        import layer_matte

        h, w = 700, 2600
        truth = np.linspace(0, 1, w, dtype=np.float32) * np.ones((h, 1), np.float32)
        tri = np.full((h, w), 128, np.uint8)
        sizes = []

        def solve(rgb, part):
            sizes.append(part.shape)
            return rgb[..., 0].astype(np.float32)

        rgb = np.repeat(truth[..., None], 3, axis=2)
        out = layer_matte.solve_tiled(solve, rgb, tri)
        self.assertLessEqual(max(max(s) for s in sizes), layer_matte.TILE)
        self.assertEqual(len(sizes), 3)
        np.testing.assert_allclose(out, truth, atol=1e-5)
        sizes.clear()
        tri[:, 900:] = 255
        layer_matte.solve_tiled(solve, rgb, tri)
        self.assertLess(len(sizes), 3)
        sizes.clear()
        layer_matte.solve_tiled(solve, rgb[:, :1000], tri[:, :1000])
        self.assertEqual(sizes, [(700, 1000)])

    def test_little_card_memory_means_smaller_tiles_then_the_processor(self):
        """A made-up limit: a tile larger than it runs short. No call may end there while the processor is left."""
        import layer_matte

        class Short(Exception):
            pass

        tri = np.full((700, 1500), 128, np.uint8)
        rgb = np.repeat(np.linspace(0, 1, 1500, dtype=np.float32)[None, :, None], 700, axis=0).repeat(3, axis=2)

        def card(limit):
            def solve(rgb, part):
                asked.append(max(part.shape))
                if max(part.shape) > limit:
                    raise Short
                return rgb[..., 0]
            return solve

        for limit, left in ((2000, 3), (600, 2), (100, 1)):
            asked, cleared = [], []
            ways = [("large", card(limit), layer_matte.TILE), ("small", card(limit), layer_matte.TILE // 2),
                    ("the processor", lambda rgb, part: rgb[..., 0], layer_matte.TILE)]
            with self.subTest(limit=limit), contextlib.redirect_stderr(io.StringIO()) as said:
                for _ in range(2):
                    out = layer_matte.solve_in_room(ways, rgb, tri, short=Short, clear=lambda: cleared.append(1))
                    np.testing.assert_allclose(out, rgb[..., 0], atol=1e-5)
                self.assertEqual((left, 3 - left), (len(ways), len(cleared)))
                self.assertEqual(3 - left, sum(size > limit for size in asked))     # what ran short is not tried again
                self.assertEqual(3 - left, said.getvalue().count("too little card memory"))
        with self.assertRaises(Short):
            layer_matte.solve_in_room([("the processor", card(100), layer_matte.TILE)], rgb, tri, short=Short, clear=lambda: None)

    def test_auto_gives_drawn_edges_one_clean_contour_and_keeps_soft_edges_soft(self):
        """A drawing on grainy paper must not fray into the grain; a glow must not be cut hard."""
        import layer_matte
        from scipy import ndimage

        rng = np.random.default_rng(3)
        yy, xx = np.mgrid[:240, :240]
        disc = np.hypot(yy - 120, xx - 120) < 70
        paper = np.array([206, 224, 238.]) + rng.normal(0, 7, (240, 240, 1)) + 9 * np.sin((xx + yy)[..., None] / 3)
        hatch = np.array([226, 222, 212.]) + rng.normal(0, 7, (240, 240, 1)) - 26 * ((xx - yy)[..., None] % 9 < 2)
        rough = np.clip(ndimage.gaussian_filter(disc.astype(float), 4), 0, 1).astype(np.float32)
        line = disc & ~ndimage.binary_erosion(disc, iterations=3)
        drawn = np.where(line[..., None], 70, np.where(disc[..., None], hatch, paper)).clip(0, 255).astype(np.uint8)
        glow = np.clip(ndimage.gaussian_filter(disc.astype(float), 7), 0, 1)[..., None]
        soft = np.rint(250 * glow + 30 * (1 - glow)).repeat(3, axis=2).astype(np.uint8)
        asked = []

        def model(items, *, engine, priority):          # stands in for the worker: only the engine it is asked for counts
            asked.append(engine)
            for item in items:
                Image.fromarray(np.rint(255 * rough).astype(np.uint8)).resize(
                    Image.open(item["trimap"]).size).save(item["out_mask"])

        with tempfile.TemporaryDirectory() as tmp, patch.object(layer_matte, "vitmatte", model):
            rows = [[{"name": "it", "role": "element", "mask": rough.copy()}] for _ in range(3)]
            notes = [layer_matte.refine([(src, row)], workdir=tmp, engine=engine)[0]["refined"][0]
                     for src, row, engine in zip((drawn, soft, drawn), rows, ("auto", "auto", "trimap_cpu"))]
        self.assertEqual([n["alpha_source"] for n in notes], ["outline_cpu", "vitmatte_base", "trimap_cpu"], notes)
        self.assertEqual(asked, ["vitmatte_base"])
        wrong = [float(np.abs(row[0]["alpha"] - disc).sum()) for row in rows]
        self.assertLess(wrong[0], 0.5 * wrong[2])
        self.assertLess(wrong[0] / disc.sum(), .02)

    def test_pixelmatte_no_background_guard_full_canvas_and_four_sides_with_hole(self):
        """A layer with no background around it stays unchanged without loading PixelMatte;
        one touching all four sides with an interior hole still runs PixelMatte."""
        import layer_matte

        # 1. Full-canvas opaque layer: bg_ring and ~possible are both empty
        h, w = 128, 128
        yy, xx = np.mgrid[:h, :w]
        src = np.stack(((40 + xx) % 256, (90 + yy) % 256, (160 + xx // 2) % 256, np.full((h, w), 255)), axis=-1).astype(np.uint8)
        full_mask = np.ones((h, w), dtype=np.float32)
        self.assertIsNone(layer_matte.soft_trimap(src, full_mask))

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(layer_matte, "pixelmatte_ram_fits", return_value=(True, 32768)), \
                patch("cutout.extract_batch") as mock_extract:
            tmp_p = Path(tmp)
            Image.fromarray(src).save(tmp_p / "src.png")
            Image.fromarray(np.full((h, w), 255, np.uint8)).save(tmp_p / "mask.png")
            doc = run({"input": "src.png", "mask": "mask.png", "engine": "pixelmatte"},
                      tmp_p / "out", lambda p: tmp_p / p, None)
            mock_extract.assert_not_called()
            edges = json.loads((tmp_p / "out/edges.json").read_text())
            self.assertEqual(len(edges["report"]["notes"]), 1)
            self.assertIn("no background", edges["report"]["notes"][0].lower())
            self.assertEqual(edges["report"]["refined"][0]["alpha_source"], "kept")
            item = json.loads(doc.read_text())["elements"][0]
            with Image.open(tmp_p / "out" / item["alpha"]) as im:
                np.testing.assert_array_equal(np.asarray(im), np.full((h, w), 255, np.uint8))
            with Image.open(tmp_p / "out" / item["foreground"]) as im:
                np.testing.assert_array_equal(np.asarray(im), src)

        # A picture that brings its own alpha keeps it, also under a full mask.
        own = src.copy()
        own[40:60, 40:60, 3] = 90
        with tempfile.TemporaryDirectory() as tmp, patch("cutout.extract_batch") as mock_extract:
            rows = [{"name": "sheet", "role": "element", "mask": full_mask.copy()}]
            layer_matte.refine([(own, rows)], workdir=tmp, engine="pixelmatte", foreground=True)
            mock_extract.assert_not_called()
        np.testing.assert_array_equal(rows[0]["foreground"], own)

        # 2. Layer touching all four sides with an interior hole: ~possible is non-empty inside the hole
        h2, w2 = 160, 160
        src2 = np.full((h2, w2, 4), (40, 110, 180, 255), dtype=np.uint8)
        hole_mask = np.ones((h2, w2), dtype=np.float32)
        hole_mask[56:104, 56:104] = 0.0
        src2[56:104, 56:104, :3] = (235, 220, 195)
        tri2 = layer_matte.soft_trimap(src2, hole_mask)
        self.assertIsNotNone(tri2)
        self.assertTrue((tri2 == 0).any() and (tri2 == 128).any() and (tri2 == 255).any())
        self.assertEqual(int(tri2[80, 80]), 0)

        asked = []

        def fake_extract(items, *, engine, priority):
            asked.append(engine)
            for it in items:
                tri = np.asarray(Image.open(it["trimap"]))
                Image.fromarray(np.where(tri == 128, 128, tri).astype(np.uint8)).save(it["out_mask"])

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(layer_matte, "pixelmatte_ram_fits", return_value=(True, 32768)), \
                patch("cutout.extract_batch", side_effect=fake_extract):
            rows = [{"name": "frame", "role": "element", "mask": hole_mask.copy()}]
            rep = layer_matte.refine([(src2, rows)], workdir=tmp, engine="pixelmatte", foreground=True)[0]
            self.assertEqual(asked, ["pixelmatte"])
            self.assertEqual(rep["refined"][0]["alpha_source"], "pixelmatte")
            self.assertEqual(rep["refined"][0]["background"], "nearest_regularized")
            self.assertNotIn("notes", rep)

    def test_pixelmatte_low_ram_reported_before_start_and_warns_if_fallback_runs(self):
        """Under 15 GiB free main RAM, plan/doctor report pixelmatte's need before starting;
        if low RAM still occurs at runtime, the warning names vitmatte_base."""
        import job_fit
        import layer_matte
        import main
        import steer
        from scipy import ndimage

        # 1. Pre-flight check in job_fit / plan / doctor for layeredge and layerise naming pixelmatte
        gpu = {"id": "cuda:0", "type": "cuda", "vendor": "nvidia", "name": "GPU", "vram_mib": 16384, "free_mib": 16384}
        low_free_hw = {"os": "linux", "arch": "x86_64", "ram_mib": 32768, "ram_available_mib": 10240,
                       "devices": [gpu], "device_resolution": {"device": gpu}}
        low_total_hw = {**low_free_hw, "ram_mib": 12288, "ram_available_mib": 10240}
        ample_hw = {**low_free_hw, "ram_available_mib": 24576}

        for step in (
            {"id": "edge", "kind": "layeredge", "input": "a.png", "mask": "m.png", "engine": "pixelmatte"},
            {"id": "split", "kind": "layerise", "input": "a.png", "matte": "pixelmatte"},
        ):
            with self.subTest(step=step["kind"]):
                row_low, = job_fit.rows([step], low_free_hw, [], steer.backend)
                self.assertEqual(row_low["verdict"], "here")
                process_ram = job_fit.layerise_process_mib(step["input"]) if step["kind"] == "layerise" else 0
                self.assertEqual(row_low["ram_mib"], 15360 + process_ram)
                self.assertIn("pixelmatte needs 15 GiB", row_low["reason"])
                self.assertIn("10240 MiB", row_low["reason"])

                row_small, = job_fit.rows([step], low_total_hw, [], steer.backend)
                self.assertEqual(row_small["verdict"], "never")
                self.assertIn("pixelmatte needs 15 GiB", row_small["reason"])

                # The need is said whatever else the row reports first, here a full card.
                full_card = {**gpu, "vram_mib": 2048, "free_mib": 0}
                busy = {**low_free_hw, "devices": [full_card], "device_resolution": {"device": full_card}}
                self.assertIn("only 10240 MiB is free", job_fit.pixelmatte_need(step, busy))
                self.assertIsNone(job_fit.pixelmatte_need(step, ample_hw))
                self.assertIsNone(job_fit.pixelmatte_need({"kind": step["kind"]}, low_free_hw))

                row_ok, = job_fit.rows([step], ample_hw, [], steer.backend)
                self.assertEqual(row_ok["verdict"], "now")

        # Standalone layeredge keeps its own budget. Layerise also holds the canvas during SAM3.
        from segment import SAM3_RAM_MIB

        self.assertEqual(job_fit.declarations({"kind": "layeredge", "engine": "auto"}, "python")[2], 4096)
        self.assertEqual(job_fit.declarations({"kind": "layerise"}, "comfy/klein")[2],
                         SAM3_RAM_MIB + job_fit.layerise_process_mib())

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(main, "ROOT", Path(tmp)), \
                patch.object(main, "diagnostic_hardware", return_value=low_free_hw):
            tmp_p = Path(tmp)
            Image.new("RGB", (32, 32)).save(tmp_p / "a.png")
            Image.new("L", (32, 32), 255).save(tmp_p / "m.png")
            for step in (
                {"id": "e", "kind": "layeredge", "input": "a.png", "mask": "m.png", "engine": "pixelmatte"},
                {"id": "l", "kind": "layerise", "input": "a.png", "matte": "pixelmatte", "fill": "cpu"},
            ):
                with self.subTest(plan_and_doctor=step["kind"]):
                    planned = main.plan({"steps": [step]})
                    self.assertEqual(planned["runnability"][0]["verdict"], "here")
                    self.assertIn("pixelmatte needs 15 GiB", planned["runnability"][0]["reason"])
                    self.assertTrue(any("pixelmatte needs 15 GiB" in w for w in planned.get("warnings", ())))
                    doc = main.doctor(False, [step])
                    self.assertEqual(doc["runnability"][0]["verdict"], "here")
                    self.assertIn("pixelmatte needs 15 GiB", doc["runnability"][0]["reason"])
                    self.assertTrue(any("pixelmatte needs 15 GiB" in w for w in doc.get("warnings", ())))

        # 2. Runtime fallback if low RAM still happens during execution: warning names vitmatte_base
        yy, xx = np.mgrid[:160, :160]
        disc = np.hypot(yy - 80, xx - 80) < 48
        glow = np.clip(ndimage.gaussian_filter(disc.astype(float), 7), 0, 1)[..., None]
        soft = np.rint(240 * glow + 30 * (1 - glow)).repeat(3, axis=2).astype(np.uint8)
        rough = disc.astype(np.float32)
        asked = []

        def fake_vitmatte(items, *, engine, priority):
            asked.append(engine)
            for item in items:
                with Image.open(item["trimap"]) as im:
                    tri = np.asarray(im)
                Image.fromarray(np.where(tri == 128, 128, tri).astype(np.uint8)).save(item["out_mask"])

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(layer_matte, "pixelmatte_ram_fits", return_value=(False, 8192)), \
                patch.object(layer_matte, "vitmatte", side_effect=fake_vitmatte):
            rows = [{"name": "it", "role": "element", "mask": rough.copy()}]
            rep = layer_matte.refine([(soft, rows)], workdir=tmp, engine="pixelmatte", foreground=True)[0]
            self.assertEqual(asked, ["vitmatte_base"])
            self.assertEqual(rep["refined"][0]["alpha_source"], "vitmatte_base")
            self.assertEqual(rep["refined"][0]["background"], "nearest")
            self.assertIn("vitmatte_base", rep["refined"][0]["fallback"])
            self.assertTrue(rep.get("warnings"))
            self.assertIn("vitmatte_base", rep["warnings"][0])
            self.assertIn("8192 MiB", rep["warnings"][0])

    def test_refine_hands_the_vitmatte_worker_three_paths_for_each_layer(self):
        """The whole way from `refine` to the written job file; only the worker and the look for its weights are replaced."""
        import layer_matte
        import segment
        import worker_run

        source = np.full((96, 96, 3), 30, np.uint8)
        source[24:72, 24:72] = 220
        mask = np.zeros((96, 96), np.float32)
        mask[24:72, 24:72] = 1
        for engine in ("vitmatte_base", "pixelmatte"):      # pixelmatte falls back when main memory is short
            jobs = []

            def worker(command, env, label):
                job = json.loads(Path(command[-1]).read_text())
                jobs.append(job)
                for item in job["items"]:
                    with Image.open(item["input"]) as im, Image.open(item["trimap"]) as tri:
                        self.assertEqual(im.size, tri.size)
                        tri.convert("L").save(item["out_mask"])

            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(layer_matte, "pixelmatte_ram_fits", return_value=(False, 1000)), \
                    patch.object(segment, "find_model_dir", return_value=Path(tmp)), \
                    patch.object(worker_run, "run", side_effect=worker):
                rows = [{"name": name, "role": "element", "mask": mask.copy()} for name in ("one", "two")]
                report, = layer_matte.refine([(source, rows)], workdir=tmp, engine=engine, band_px=3)
                job, = jobs
                self.assertEqual((job["engine"], len(job["items"])), ("vitmatte_base", 2))
                for item in job["items"]:
                    self.assertEqual(set(item), {"input", "trimap", "out_mask"})
                    self.assertTrue(all(Path(path).is_absolute() for path in item.values()))
                self.assertEqual([note["alpha_source"] for note in report["refined"]], ["vitmatte_base"] * 2)
                self.assertTrue(all(((row["alpha"] > 0) & (row["alpha"] < 1)).any() for row in rows))

    def test_soft_trimap_unlocks_interior_backdrop_pockets(self):
        """PixelMatte's soft_trimap leaves interior backdrop holes unlocked (128) rather than opaque (255)."""
        import layer_matte

        h, w = 240, 240
        yy, xx = np.mgrid[:h, :w]
        src = np.full((h, w, 3), (170, 70, 55), dtype=np.uint8)
        disc = np.hypot(yy - 120, xx - 120) < 80
        rings = ((np.abs(np.hypot(yy - 120, xx - 120) - 40) < 4)
                 | (np.abs(np.hypot(yy - 120, xx - 120) - 65) < 4)
                 | ((np.abs(yy - 120) < 3) & disc)
                 | ((np.abs(xx - 120) < 3) & disc))
        src[rings] = (245, 242, 236)
        tri = layer_matte.soft_trimap(src, disc.astype(np.float32))
        self.assertIsNotNone(tri)
        self.assertLess(float((tri[disc] == 255).mean()), 0.05)
        self.assertEqual(int(tri[0, 0]), 0)

    def test_recover_foreground_regularized_only_when_requested(self):
        """Default recover_foreground stays exact nearest; regularize=True suppresses low-alpha spikes."""
        h, w = 64, 64
        yy, xx = np.mgrid[:h, :w]
        bg = np.where((xx % 8) < 4, 20, 220)[..., None] * np.array([1, 0, 1], dtype=np.uint8)
        fg = np.full((h, w, 3), (180, 140, 90), dtype=np.uint8)
        alpha = np.clip((28.0 - np.hypot(yy - 32.0, xx - 32.0)) / 10.0, 0.0, 1.0).astype(np.float32)
        src = np.rint(alpha[..., None] * fg + (1.0 - alpha[..., None]) * bg).astype(np.uint8)
        _plain_rgba, plain_facts = recover_foreground(src, alpha)
        self.assertEqual(plain_facts["background"], "nearest")
        reg_rgba, reg_facts = recover_foreground(src, alpha, regularize=True)
        self.assertEqual(reg_facts["background"], "nearest_regularized")
        tiny = (alpha > 0.01) & (alpha < 0.15)
        self.assertGreater(float(reg_rgba[tiny, 1].mean()), 60.0)
        self.assertLess(float(reg_rgba[tiny, 1].mean()), 220.0)

    def test_visible_edge_reports_sparse_edge_failure(self):
        bench = Path(__file__).resolve().parent / "blocks/layeredge"
        a = np.zeros((60, 60), dtype=np.float32)
        a[12:48, 12:48] = 1
        white = np.full((60, 60, 3), 240, dtype=np.uint8)
        target = {"visible": a, "alpha": a, "rgb": white, "behind": 0 * white, "front": 0 * a}
        alpha = a.copy()
        alpha[15:18, 12:15] = 0
        with patch.object(sys, "path", [str(bench), *sys.path]):
            # Other benches also have a `suite`; one of them may be in sys.modules already.
            spec = importlib.util.spec_from_file_location("layeredge_suite", bench / "suite.py")
            suite = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(suite)
            facts = suite.score(white, {"element": target}, {"element": alpha}, {"element": white},
                          visible_seed=12)["per_target"]["element"]
        self.assertGreater(facts["visible_edge"], suite.VISIBLE_GATE["limit"])
        self.assertGreater(facts["visible_edge_over_limit_pixels"], 0)
        self.assertLess(facts["visible_edge_over_limit_share"], .10)
        self.assertEqual(facts["visible_edge_over_limit_share"],
                         facts["visible_edge_over_limit_pixels"] / facts["visible_edge_pixels"])

    def test_recover_plate_edge_reports_reason_when_unchanged(self):
        import layer_matte
        plate = np.full((32, 32, 4), (240, 240, 240, 255), np.uint8)
        source = plate.copy()
        source[15, 6:26, :3] = (40, 40, 40)
        cutout = np.zeros_like(plate)
        cutout[15, 6:26] = (40, 40, 40, 255)  # 1-px thin whisker
        editable = cutout[..., 3] > 0
        rep = {}
        out = layer_matte.recover_plate_edge(source, plate, cutout, editable, report=rep)
        np.testing.assert_array_equal(out, cutout)
        self.assertEqual(rep.get("reason"), "thin_or_unbacked")
        self.assertEqual(rep.get("changed_px"), 0)

    def test_segment_parts_json_picks_one_part_and_unions_multiple_parts(self):
        src = np.full((24, 32, 4), (220, 215, 210, 255), np.uint8)
        person = np.zeros((24, 32), np.uint8)
        person[4:20, 4:12] = 255
        frame = np.zeros((24, 32), np.uint8)
        frame[8:16, 11:18] = 255
        neighbour = np.zeros((24, 32), np.uint8)
        neighbour[4:20, 22:30] = 255
        src[person > 0, :3] = (50, 90, 140)
        src[frame > 0, :3] = (170, 120, 40)
        src[neighbour > 0, :3] = (80, 130, 70)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            Image.fromarray(src).save(tmp / "source.png")
            (tmp / "masks").mkdir()
            Image.fromarray(person).save(tmp / "masks/caster.png")
            Image.fromarray(frame).save(tmp / "masks/held_frame.png")
            Image.fromarray(neighbour).save(tmp / "masks/nb.png")
            parts = {
                "schema": "artpipe.segment/1", "size": [32, 24], "image": "source.png",
                "parts": [
                    {"name": "caster", "found": True, "mask": "masks/caster.png"},
                    {"name": "held_frame", "found": True, "mask": "masks/held_frame.png"},
                    {"name": "nb", "found": True, "mask": "masks/nb.png"},
                ],
            }
            (tmp / "parts.json").write_text(json.dumps(parts), encoding="utf-8")

            # Pick a single named part from parts.json
            dest_one = tmp / "one"
            out_one = run({"input": "source.png", "elements": "parts.json", "element": "caster", "engine": "hard"},
                          dest_one, lambda p: tmp / p, None)
            doc_one = json.loads(out_one.read_text())
            self.assertEqual([el["name"] for el in doc_one["elements"]], ["caster"])
            with Image.open(dest_one / doc_one["elements"][0]["alpha"]) as im:
                np.testing.assert_array_equal(np.asarray(im), person)

            # Union several named parts into one combined thing (person + held frame)
            dest_union = tmp / "union"
            out_union = run({"input": "source.png", "elements": "parts.json",
                             "element": ["caster", "held_frame"], "engine": "hard"},
                            dest_union, lambda p: tmp / p, None)
            doc_union = json.loads(out_union.read_text())
            self.assertEqual([el["name"] for el in doc_union["elements"]], ["caster"])
            with Image.open(dest_union / doc_union["elements"][0]["alpha"]) as im:
                np.testing.assert_array_equal(np.asarray(im), np.maximum(person, frame))

            # Unknown part name raises a clear error
            with self.assertRaisesRegex(ValueError, "not found in elements"):
                run({"input": "source.png", "elements": "parts.json", "element": "missing", "engine": "hard"},
                    tmp / "bad", lambda p: tmp / p, None)

    def test_against_closes_own_interior_hole_and_keeps_true_opening(self):
        import cv2
        from layer_matte import against

        h, w = 96, 128
        plate = np.full((h, w, 3), (70, 120, 180), np.uint8)
        source = plate.copy()
        obj = np.zeros((h, w), bool)
        obj[16:80, 16:112] = True
        # Striped cushion body
        source[obj] = (210, 185, 160)
        for y in range(20, 76, 6):
            source[y:y + 3, 20:108] = (175, 50, 45)
        # Real opening on the left (plate shows through -> delta == 0)
        real_open = np.zeros((h, w), bool)
        real_open[34:58, 28:48] = True
        source[real_open] = plate[real_open]
        # Photographic soft rim
        source = cv2.GaussianBlur(source, (3, 3), 0.7)

        # First outline missed a solid interior patch on the right (false SAM3 hole) AND excluded real_open
        false_hole = np.zeros((h, w), bool)
        false_hole[34:58, 72:96] = True
        mask = obj & ~real_open & ~false_hole

        # Cutout model sees the solid body + false_hole (with slight soft dips 0.75 on stripes) and 0 on real_open
        cov = np.where(obj & ~real_open, 1.0, 0.0).astype(np.float32)
        cov[40:50, 78:90] = 0.75

        alpha, _ = against(source, plate, mask, band=2, closed=mask, pixel_art=False,
                           gaps=np.zeros_like(mask), coverage=cov, independent=True)
        a_u8 = np.rint(alpha * 255).astype(np.uint8)
        # False interior hole must be closed completely opaque (255), with zero specks
        self.assertTrue((a_u8[false_hole] == 255).all(), f"min alpha in false hole: {a_u8[false_hole].min()}")
        # True opening where source == plate must stay open (0 inside core)
        self.assertTrue((a_u8[38:54, 32:44] == 0).all())

    def test_against_does_not_seed_far_fringe_from_faint_shadow_haze(self):
        import cv2
        from layer_matte import against

        h, w = 80, 96
        plate = np.full((h, w, 3), (85, 95, 75), np.uint8)
        source = plate.copy()
        mask = np.zeros((h, w), bool)
        mask[20:60, 24:72] = True
        source[mask] = (150, 105, 65)
        # Faint cast-shadow darkening 1..6 px below the bottom rail (y=60..66)
        source[60:66, 24:72] = (55, 62, 48)
        # Real loose tassel strand extending 6 px above the top edge (y=14..20, x=46..50)
        source[14:20, 46:50] = (210, 185, 130)
        source = cv2.GaussianBlur(source, (3, 3), 0.7)

        cov = mask.astype(np.float32)
        cov[60:66, 24:72] = 0.25   # faint cutout shadow haze (< 0.5)
        cov[14:20, 46:50] = 0.90   # real solid tassel strand (>= 0.5)

        alpha, _ = against(source, plate, mask, band=2, closed=mask, pixel_art=False,
                           gaps=np.zeros_like(mask), coverage=cov, independent=True)
        a_u8 = np.rint(alpha * 255).astype(np.uint8)
        # Faint shadow haze beyond radius (y=63..66) must NOT be seeded as a fringe strand
        self.assertEqual(int(a_u8[63:66, 30:66].max()), 0)
        # Real tassel strand beyond radius (y=14..17) MUST still be preserved
        self.assertGreater(int(a_u8[14:17, 47:49].min()), 180)

    def test_against_rejects_wide_solid_neighbour_body_while_keeping_thin_strand(self):
        import cv2
        from layer_matte import against

        h, w = 128, 128
        plate = np.full((h, w, 3), (60, 90, 60), np.uint8)
        source = plate.copy()
        hair = np.zeros((h, w), bool)
        hair[24:96, 18:56] = True
        skin = np.zeros((h, w), bool)
        skin[28:92, 56:104] = True  # wide solid neighbour (48x64) beside hair
        strand = np.zeros((h, w), bool)
        strand[96:112, 34:37] = True  # thin 3-px loose strand extending below hair
        source[hair] = (28, 22, 18)
        source[skin] = (195, 145, 110)
        source[strand] = (32, 26, 22)
        # Draft slightly shifted the skin colour (delta > 1) as Klein does when removing hair
        plate[skin] = (182, 134, 102)
        source = cv2.GaussianBlur(source, (3, 3), 0.7)
        plate = cv2.GaussianBlur(plate, (3, 3), 0.7)

        # Whole-person cutout coverage = 1 on hair + skin + thin strand
        cov = (hair | skin | strand).astype(np.float32)
        alpha, _ = against(source, plate, hair, band=2, closed=hair, pixel_art=False,
                           gaps=np.zeros_like(hair), coverage=cov, independent=True)
        a_u8 = np.rint(alpha * 255).astype(np.uint8)
        # Wide solid skin neighbour outside hair must NOT be pulled into hair
        self.assertEqual(int(a_u8[36:84, 62:96].max()), 0)
        # Thin loose strand beyond radius must stay
        self.assertGreater(int(a_u8[100:110, 35].min()), 180)

    def test_thin_bar_corners_and_open_places_require_ground_match(self):
        import cv2
        import layer_matte
        import layer_rounds
        import layer_steps
        import layerset

        # Part A: thin low-contrast bar crossing with rounded corner wedges where BOTH
        # cutout rejection and accepted rear-plate match hold -> wedges clear, bars stay intact.
        h, w = 160, 180
        wall = np.full((h, w, 3), (225, 220, 212), np.uint8)
        bar = np.zeros((h, w), bool)
        bar[72:82, 20:160] = True
        bar[20:140, 84:94] = True
        source = wall.copy()
        source[bar] = (196, 188, 182)  # pale sunlit bar (~28-30 levels contrast against cream wall)
        source = cv2.GaussianBlur(source, (3, 3), 0.7)
        mask = bar.copy()
        for k in range(12):
            mask[71 - k, 94:94 + 12 - k] = True
            mask[82 + k, 94:94 + 12 - k] = True
            mask[71 - k, 84 - (12 - k):84] = True
            mask[82 + k, 84 - (12 - k):84] = True
        cover = cv2.GaussianBlur(bar.astype(np.float32), (3, 3), 0.7)
        _, strip = layer_matte.beyond(source, wall, [mask], [(np.s_[:, :], cover)], np.zeros_like(mask))
        wedges = mask & ~bar & (cover < 0.05)
        self.assertGreater(strip[wedges].mean(), 0.75, "corner wedges confirmed by cutout and plate must be stripped")
        self.assertFalse(strip[bar & (cover >= 0.85)].any(), "solid thin bars must stay intact")

        # Part B: open_places evaluates is_ground on composited visible colour over solid pixels
        # and NEVER grows over pixels inside the opening that do not match the picture behind.
        oh, ow = 160, 200
        bg = np.full((oh, ow, 3), (120, 110, 100), np.uint8)
        thing = np.zeros((oh, ow), bool)
        thing[25:135, 35:165] = True
        hole = np.zeros((oh, ow), bool)
        hole[50:110, 65:135] = True
        # A near-tone non-ground strand (< GAP[1]=24 levels off behind, but different chroma so is_ground is False)
        near_strand = hole & (np.indices((oh, ow))[1] >= 88) & (np.indices((oh, ow))[1] < 96)
        twig = hole & (np.indices((oh, ow))[1] >= 115) & (np.indices((oh, ow))[1] < 120)
        pic = bg.copy()
        pic[thing] = (190, 50, 40)
        pic[hole] = (120, 110, 100)
        pic[near_strand] = (138, 104, 92)  # < 24 levels off bg, fails is_ground chroma ratio
        pic[twig] = (30, 140, 40)          # high-contrast foreign twig
        self.assertFalse(layer_matte.is_ground(pic[near_strand], bg[near_strand]).any())
        places = layer_matte.gap_places(hole, coverage=np.where(hole, 0.0, thing).astype(np.float32))
        ls = layerset.LayerSet(ow, oh)
        ls.add("wall", np.dstack([bg, np.full((oh, ow), 255, np.uint8)]), z=0, role="background")
        ls.add("railing", np.dstack([pic, thing.astype(np.uint8) * 255]), z=1, role="element")
        ls.tree = {"parts": [{"name": "wall", "role": "scene"},
                             {"name": "railing", "role": "object", "open": [layer_rounds.may_open(places, has_cutout=True)]}]}
        full = np.dstack([pic, np.full((oh, ow), 255, np.uint8)])
        with tempfile.TemporaryDirectory() as tmp:
            got, opened = layer_steps.open_places(full, ls, tmp)
        self.assertIn("P1", opened.get("railing", {}))
        a_out = got.get("railing").rgba[..., 3]
        pure_bg = hole & ~near_strand & ~twig
        self.assertLess(a_out[pure_bg].mean(), 20, "matching ground inside opening must open cleanly")
        mid_y = (np.indices((oh, ow))[0] > 56) & (np.indices((oh, ow))[0] < 104)
        self.assertGreater(a_out[near_strand & mid_y].mean(), 200, "non-ground near-tone strand must stay solid")
        self.assertGreater(a_out[twig & mid_y].mean(), 200, "real twig must stay solid")

    def test_beyond_offers_unconfirmed_exterior_lobes_without_stripping(self):
        import cv2
        import layer_matte

        h, w = 220, 220
        wall = np.full((h, w, 3), (235, 212, 200), np.uint8)
        pipe = np.zeros((h, w), bool)
        pipe[110:200, 70:115] = True

        # Case 3a: ochre watercolor wall patch redrawn to cream in draft (cutout rejected, does NOT match after):
        # must NOT be stripped automatically; instead stays on the thing and is reported in `offer`.
        patch_lobe = np.zeros((h, w), bool)
        patch_lobe[45:110, 45:88] = True
        src_b = wall.copy()
        soft_w = cv2.GaussianBlur(patch_lobe.astype(np.float32), (9, 9), 2.5)[..., None]
        src_b = np.clip(np.rint(src_b * (1 - soft_w) + np.array([180, 157, 117]) * soft_w), 0, 255).astype(np.uint8)
        src_b[pipe] = (120, 96, 70)
        aft_b = wall.copy()
        mask_b = pipe | patch_lobe
        cov_b = pipe.astype(np.float32)
        cov_b[patch_lobe] = 0.22
        cov_b[patch_lobe & (np.indices((h, w))[1] < 55)] = 0.0
        offer_b = np.zeros_like(mask_b)
        _, strip_b = layer_matte.beyond(src_b, aft_b, [mask_b], [(np.s_[:, :], cov_b)], np.zeros_like(mask_b), offer=offer_b)
        self.assertFalse(strip_b[patch_lobe].any(), "unconfirmed lobe without rear-plate match must NOT be stripped")
        self.assertGreater(offer_b[patch_lobe].mean(), 0.85, "unconfirmed exterior lobe must be offered as a numbered place")
        self.assertFalse(strip_b[pipe].any())

        # Protector: real dark object face missed by cutout (like a sewing box front, does NOT match bright wall behind)
        # must NEVER be stripped.
        src_box = wall.copy()
        src_box[pipe] = (135, 92, 62)
        src_box[patch_lobe] = (72, 46, 28)  # dark wood face
        cov_box = pipe.astype(np.float32)
        _, strip_box = layer_matte.beyond(src_box, wall, [mask_b], [(np.s_[:, :], cov_box)], np.zeros_like(mask_b))
        self.assertFalse(strip_box[patch_lobe].any(), "real object face missed by cutout must stay intact")

        # Protector: crisp contrasting solid protrusion must stay and not be stripped or offered
        src_c = wall.copy()
        src_c[pipe] = (120, 96, 70)
        src_c[patch_lobe] = (40, 150, 220)
        offer_c = np.zeros_like(mask_b)
        _, strip_c = layer_matte.beyond(src_c, wall, [mask_b], [(np.s_[:, :], cov_b)], np.zeros_like(mask_b), offer=offer_c)
        self.assertFalse(strip_c[patch_lobe].any(), "contrasting crisp object part must not be dropped")
        self.assertFalse(offer_c[patch_lobe].any(), "contrasting crisp object part must not be offered as wall")

    def test_unconfirmed_mixed_lobe_survives_default_round_and_opens_on_caller_answer(self):
        import json
        from unittest.mock import patch
        import cv2
        import layer_discover
        import layer_matte
        import layer_paint
        import layer_steps
        import layer_work
        import layerset

        h = w = 220
        wall = np.full((h, w, 3), (235, 212, 200), np.uint8)
        pipe = np.zeros((h, w), bool)
        pipe[110:200, 70:115] = True
        lobe = np.zeros((h, w), bool)
        lobe[45:110, 45:88] = True
        soft = cv2.GaussianBlur(lobe.astype(np.float32), (9, 9), 2.5)[..., None]
        source = np.rint(wall * (1 - soft) + np.array([180, 157, 117]) * soft).astype(np.uint8)
        source[pipe] = (120, 96, 70)
        mask = pipe | lobe
        cov = pipe.astype(np.float32)
        cov[lobe] = 0.27
        cov[lobe & (np.indices(mask.shape)[1] < 55)] = 0.0

        # Mixed accepted plate: 59.9% matches source (fails the 65% two-evidence strip rule,
        # but would pass a >50% majority check in open_places if not protected by ask_only).
        accepted = wall.copy()
        here = lobe & (np.indices(mask.shape)[1] < 66)
        accepted[here] = source[here]

        strip_offer = np.zeros_like(mask)
        _, strip = layer_matte.beyond(source, accepted, [mask], [(np.s_[:, :], cov)], np.zeros_like(mask), offer=strip_offer)
        self.assertEqual(int(strip.sum()), 0)
        self.assertEqual(int(strip_offer.sum()), int(lobe.sum()))

        rows = [dict(name=n, word=n, role=r, kind=r, mask=m, depth=[0.1, 0.2], score=1.0, parent=None)
                for n, r, m in (("riser", "object", mask), ("wall", "scene", ~mask))]
        tree = dict(schema="artpipe.parttree/1", width=w, height=h, questions=[], orders=[], parts=[
            {**{k: r[k] for k in ("name", "word", "role", "parent")}, "over": [], "say": r["name"]} for r in rows])

        original = layer_paint.hidden

        def fake_hidden(picture, things, *rest, **kwargs):
            _, rec = original(picture, things, *rest, **kwargs)
            rec.update(made=mask.astype(np.uint8), with_it=mask.copy(),
                       went=np.zeros_like(mask), mirrored=np.zeros_like(mask))
            return accepted.copy(), rec

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(source).save(root / "source.png")
            found = root / "found"
            found.mkdir()
            layer_discover.save_elements([{**r, "mask": r["mask"].astype(np.float32)} for r in rows],
                                         found, size=(w, h), source="source.png")
            (found / "tree.json").write_text(json.dumps(tree), encoding="utf-8")

            # Default round (no openings="ask"): automatic opening must NOT touch the unconfirmed lobe
            step = {"id": "r", "kind": "layerise", "input": "source.png", "tree": "found/tree.json",
                    "fill": "cpu", "look": False, "depth": False, "formats": ["png"], "rounds": 1}
            with patch("layer_signs.settle_rows", return_value=None), \
                    patch("layer_paint.hidden", side_effect=fake_hidden), \
                    patch("layer_matte.covers", return_value=[(np.s_[:, :], cov)]):
                layer_steps.run_layerise(step, root / "round", lambda p: root / p)

            layers = layerset.load(root / "round" / "layerset.json")
            report = json.loads((root / "round" / "report.json").read_text(encoding="utf-8"))
            self.assertFalse(report.get("opened"), "default open_places must not auto-open unconfirmed lobe offers")
            self.assertIn("riser", report.get("openings_sheets") or {})
            part = layer_work.row(layers.tree, "riser")
            self.assertTrue(part.get("openings_sheet"))
            places = layer_work._may_open(layers.tree, "riser")
            self.assertEqual(len(places), 1)
            place = places[0]
            self.assertEqual(place["id"], "P1")
            self.assertTrue(place.get("ask_only"))
            region = layer_matte.gap_mask(place, mask.shape)
            self.assertEqual(int((region & lobe).sum()), int(lobe.sum()))

            before = layers.get("riser").alpha
            self.assertEqual(int((before[region] >= 128).sum()), int(lobe.sum()),
                             "all lobe pixels must stay opaque and reach the caller whole")

            # Caller explicitly answers do=gaps with P1: drop -> clears the whole lobe cleanly
            with patch("layer_gaps.exact", side_effect=AssertionError("a model was called")):
                out, told = layer_work.run(
                    layers, source, "gaps", "riser",
                    places={"sheet": part["openings_sheet"]["sheet_id"], place["id"]: "drop"},
                    dest=root / "answer", pixel_art=False,
                )
            after = out.get("riser").alpha
            self.assertFalse(after[region].any(), "explicit caller drop must clear all pixels of the offered lobe")
            self.assertEqual(int(np.count_nonzero(after[pipe] != before[pipe])), 0, "pipe alpha must stay unchanged")
            self.assertLessEqual(told["rest"]["max"], 1)


if __name__ == "__main__":
    unittest.main()

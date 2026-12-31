"""A garment that a removal took off comes whole: its own paint, its loose pieces by number, and the cloth beneath what lay over it. Coloured shapes stand for cloth."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(Path(__file__).resolve().parent)]

import layer_garment  # noqa: E402
import layer_held  # noqa: E402
import remove_shared  # noqa: E402
from test_layer_held import ALONE, BEHIND, FINGERS, POLE, SOURCE, Drawer, Eyes, close  # noqa: E402

H, W = 240, 200
RED, BLUE, BLACK, WHITE = (170, 60, 50), (50, 80, 150), (12, 12, 14), (240, 238, 232)


def box(x0, y0, x1, y1):
    out = np.zeros((H, W), bool)
    out[y0:y1, x0:x1] = True
    return out


def flat(colour, *more):
    """A picture in one colour with (mask, colour) laid on it, and the grain of paint."""
    out = np.tile(np.uint8(colour), (H, W, 1))
    for mask, own in more:
        out[mask] = own
    return np.clip(out.astype(int) + np.random.default_rng(3).integers(-4, 5, (H, W, 1)), 0, 255).astype(np.uint8)


CLOTH = box(60, 60, 140, 200)
grown = lambda m, by: ndimage.binary_dilation(m, iterations=by)  # noqa: E731


class ItsPaint(unittest.TestCase):
    def test_the_strip_of_the_jacket_beside_it_goes_also_in_a_tone_the_drawing_has_not(self):
        shade = grown(CLOTH, 12) & ~CLOTH                               # the garment throws shade, and the drawing without it shows none
        before = flat(RED, (shade, (95, 30, 26)), (CLOTH, BLUE))
        out = layer_garment.to_its_paint(before, flat(RED), grown(CLOTH, 3))
        self.assertLess((out ^ CLOTH).sum(), .02 * CLOTH.sum())

    def test_the_black_of_its_line_goes_no_further_than_the_line_on_dark_ground(self):
        line = grown(CLOTH, 2) & ~CLOTH
        before = flat(BLACK, (CLOTH, WHITE), (line, BLACK))
        out = layer_garment.to_its_paint(before, flat(BLACK), grown(CLOTH, 4))
        self.assertGreater(out[CLOTH].mean(), .998)
        self.assertFalse((out & ~grown(CLOTH, layer_garment.LINE + 1)).any())

    def test_dark_cloth_on_dark_ground_stays_as_the_finder_saw_it(self):
        out = layer_garment.to_its_paint(flat(BLACK), flat(BLACK), CLOTH)
        self.assertGreater((out & CLOTH).sum(), .99 * CLOTH.sum())

    def test_a_thin_strap_stays(self):
        strap = box(80, 20, 87, 62)
        out = layer_garment.to_its_paint(flat(RED, (CLOTH | strap, BLUE)), flat(RED), CLOTH | strap)
        self.assertGreater((out & strap).sum(), .9 * strap.sum())


FOLDS = np.any([box(70 + 18 * k, 80, 73 + 18 * k, 180) for k in range(4)], axis=0)       # lines in the cloth: this art is drawn in lines


class Flecks(unittest.TestCase):
    def lifted(self, picture, after, solid, own, over=None):
        item = {"rgba": np.dstack([picture, solid.astype(np.uint8) * 255])}
        layer_garment.without_flecks(item, picture, after, own, over)
        return item, item["rgba"][..., 3] > 127

    def test_a_fleck_of_the_jacket_goes_and_the_drawn_line_stays(self):
        line, fleck = grown(CLOTH, 3) & ~CLOTH, box(143, 100, 148, 107)
        for folds in (FOLDS, FOLDS & False):
            item, out = self.lifted(flat(RED, (line, BLACK), (CLOTH, BLUE), (folds, BLACK)), flat(RED), CLOTH | line | fleck, CLOTH)
            self.assertFalse((out & fleck & ~grown(line, 1)).any())
            self.assertGreater(out[CLOTH | line].mean(), .98)
            self.assertTrue(item["matte_rim"][fleck & ~grown(line, 1)].all())

    def test_the_line_is_whole_and_as_wide_on_black_ground_as_elsewhere(self):
        line, dark, lump = grown(CLOTH, 3) & ~CLOTH, box(130, 90, 175, 130) & ~CLOTH, box(140, 100, 147, 112)
        torn = line & (np.indices((H, W)).sum(axis=0) % 7 > 3)                      # the cutout has it in dots
        _, out = self.lifted(flat(RED, (dark, BLACK), (line, BLACK), (CLOTH, WHITE), (FOLDS, BLACK)), flat(RED, (dark, BLACK)), CLOTH | torn | lump, CLOTH)
        self.assertLess((out & lump & ~grown(CLOTH, 5)).sum(), .1 * lump.sum())
        self.assertGreater(out[CLOTH | line].mean(), .98)

    def test_a_rim_that_the_picture_without_it_shows_too_leaves_as_a_whole(self):
        ground = flat((22, 24, 30))
        rim = grown(CLOTH, 3) & ~CLOTH & box(100, 120, 160, 210)
        dots = rim & (np.indices((H, W)).sum(axis=0) % 5 > 1)
        picture = np.where((rim & ~dots)[..., None], np.uint8([48, 40, 52]), ground)
        picture[CLOTH] = flat(WHITE)[CLOTH]
        _, out = self.lifted(picture, ground, CLOTH | rim, CLOTH)
        self.assertEqual(0, (out & ~grown(CLOTH, 1)).sum())
        self.assertGreater(out[CLOTH].mean(), .995)


class Shade(unittest.TestCase):
    def test_a_shade_down_to_black_leaves_nothing_shining_through(self):
        import layer_shadow

        before, after = flat(BLACK, (box(0, 0, 100, 240), (0, 0, 0))), flat(WHITE)
        shade = layer_shadow.multiply_rgba(before, after, np.ones((H, W), bool)).astype(float)
        a = shade[..., 3:] / 255
        self.assertLessEqual(np.abs(after * (1 - a) + after * shade[..., :3] / 255 * a - before).max(), 1)


class Facts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def removal(self):
        for name, mask in (("target", CLOTH), ("strap", box(80, 20, 90, 60)), ("belt", box(50, 110, 150, 124)), ("all", box(20, 10, 180, 230))):
            Image.fromarray(mask.astype(np.uint8) * 255).save(self.dir / f"{name}.png")
        (self.dir / "candidates").mkdir()
        (self.dir / "all.png").rename(self.dir / "candidates/whole_1-removed.png")
        (self.dir / "removal.json").write_text(json.dumps({"label": "blue apron", "target_mask": "target.png", "used_outlines": {"goes_too": [{"number": 3}]}, "outlines": [
            {"number": 1, "name": "blue apron", "role": "target", "mask": "target.png"}, {"number": 2, "name": "belt", "role": "stays", "mask": "belt.png", "touches_target": True},
            {"number": 3, "name": "strap", "role": "part", "mask": "strap.png", "touches_target": True}]}))
        return layer_garment.removal_facts(self.dir / "candidates/whole_1-removed.png", (H, W))

    def test_the_garment_is_its_outlines_and_not_all_that_changed(self):
        facts = self.removal()
        self.assertEqual("blue apron", facts["word"])
        np.testing.assert_array_equal(facts["outline"], CLOTH | box(80, 20, 90, 60))
        np.testing.assert_array_equal(facts["named"], box(80, 20, 90, 60) & ~CLOTH)
        self.assertEqual([2], [r["number"] for r in facts["stays"]])
        self.assertIsNone(layer_garment.removal_facts(self.dir / "nowhere/x.png", (H, W)))

    def test_what_lies_over_it_is_named_by_number_or_in_words(self):
        facts = self.removal()
        covers, notes = layer_garment.lies_over([2, "coat lapels"], facts, "apron")
        self.assertEqual([("belt", True), ("coat lapels", False)], [(w, m is not None) for w, m in covers])
        self.assertEqual([], notes)
        self.assertIn("#2 belt", layer_garment.lies_over(None, facts, "apron")[1][0])
        with self.assertRaisesRegex(ValueError, "#7"):
            layer_garment.lies_over([7], facts, "apron")

    def test_plan_checks_numbered_covers_on_the_saved_removal_sheet(self):
        from capabilities.layerise import plan

        self.removal()
        step = {"kind": "layerise", "input": "pending.png", "behind": "pending.png",
                "mask": "candidates/whole_1-removed.png", "layer": "apron"}

        def resolve(name):
            path = self.dir / name
            return path if path.is_file() else None

        plan.validate_tree_changes({**step, "over": [2, "shirt cuff"]}, resolve)
        for invalid in (3, " #7 ", -1):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "#2 belt"):
                plan.validate_tree_changes({**step, "over": [invalid]}, resolve)


class Pieces(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.buckle, self.shade, self.pouch = box(80, 110, 126, 156), box(60, 204, 140, 234), box(141, 100, 175, 140)
        self.before = flat(RED, (self.shade, (95, 34, 28)), (CLOTH, BLUE), (self.buckle, (40, 90, 60)), (self.pouch, (40, 90, 60)))
        self.facts = {"word": "apron", "outline": CLOTH & ~self.buckle, "stays": [], "named": CLOTH & False}

    def ran(self, answers=None):
        return layer_garment.garment_pieces(self.before, flat(RED), self.facts, answers, self.dir)

    def test_what_left_with_it_is_numbered_and_what_lies_in_it_is_taken(self):
        out, left, rows, notes = self.ran()
        self.assertGreater(out[self.buckle].mean(), .97)
        self.assertLess(out[self.shade].mean(), .05)
        self.assertLess(out[self.pouch].mean(), .05)
        self.assertEqual({True, False}, {r["taken"] for r in rows})
        self.assertTrue((self.dir / "questions/pieces.png").is_file())
        self.assertIn("goes_too", notes[0])

    def test_what_the_figure_still_wears_came_along_with_the_strap_by_mistake(self):
        strap, shirt, collar = box(80, 20, 92, 60), box(92, 20, 150, 58), box(70, 20, 84, 30)
        before = flat(RED, (CLOTH, BLUE), (strap, (150, 120, 60)), (collar, WHITE))
        facts = {"word": "apron", "outline": CLOTH | strap | shirt | collar, "named": strap | shirt | collar, "stays": [{"number": 2, "name": "collar", "mask": collar, "touches": True}]}
        out = layer_garment.garment_pieces(before, flat(RED, (collar, WHITE)), facts, None, self.dir)[0]
        self.assertGreater(out[strap & ~collar].mean(), .85)
        self.assertLess(out[shirt].mean(), .06)
        self.assertLess(out[collar].mean(), .02)
        np.testing.assert_array_equal(CLOTH | strap, layer_garment.what_left(before, flat(RED), CLOTH | strap, strap))

    def test_the_caller_drops_and_takes_by_number(self):
        rows = self.ran()[2]
        pouch, sign = next(r["id"] for r in rows if not r["taken"]), rows[0]["sheet"]
        out, left, rows, notes = self.ran({"sheet": sign, pouch: "take"})
        self.assertGreater(out[self.pouch].mean(), .8)
        self.assertIn(f'"pieces": {{"sheet": "{sign}"', notes[0])
        with self.assertRaisesRegex(ValueError, "N9"):
            self.ran({"sheet": sign, "N9": "drop"})

    def test_an_answer_to_the_sheet_of_another_draft_stops(self):
        """The same number stands for another piece there."""
        one, two = box(77, 78, 104, 106), box(77, 132, 104, 160)
        before = flat(RED, (CLOTH, BLUE), (one | two, (40, 90, 60)))
        facts = {"word": "coat", "outline": CLOTH & ~(one | two), "stays": [], "named": CLOTH & False}
        ran = lambda stays, answers=None: layer_garment.garment_pieces(before, np.where(stays[..., None], before, flat(RED)), facts, answers, self.dir)[2]  # noqa: E731
        first, then = ran(two), ran(one)
        self.assertEqual(["N1"], [r["id"] for r in first])
        self.assertEqual(["N1"], [r["id"] for r in then])
        self.assertFalse(ran(two, {"sheet": first[0]["sheet"], "N1": "drop"})[0]["taken"])
        for answers in ({"sheet": first[0]["sheet"], "N1": "drop"}, {"N1": "drop"}):
            with self.assertRaisesRegex(ValueError, then[0]["sheet"]):
                ran(one, answers)


BELT = POLE & np.roll(FINGERS, -60, axis=0) & ~FINGERS             # across the pole, away from the hand


def donor_cut(jobs, **kwargs):
    return [np.dstack([j["picture"], j["mask"].astype(np.uint8) * 255]) for j in jobs]


def apply_test_cover(source, item, record):
    from layerset import LayerSet

    source = np.dstack([source, np.full(source.shape[:2], 255, np.uint8)])
    name = item["name"]
    layers = LayerSet(source.shape[1], source.shape[0], tree={"parts": [{"name": name, "role": "object"}]})
    layers.add("background", source.copy(), z=0, role="background")
    layer = layers.add(name, item["rgba"].copy(), z=1)
    layer_held.apply_cover_paint(layers, source, record.get("cover_paint", ()))
    item.update(rgba=layer.rgba, made=layer.made)


class Uncovered(unittest.TestCase):
    """`complete` with what the caller says lies over the thing."""

    def setUp(self):
        import layer_matte

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        patch = mock.patch.object(layer_matte, "cut_marked", side_effect=donor_cut)
        patch.start()
        self.addCleanup(patch.stop)

    def ran(self, *drawings, covers=(("glove", FINGERS),), hands=FINGERS, source=SOURCE, pick=None):
        rec, drawer = {"edits": 0, "tries": [], "ways": []}, Drawer(self.dir, drawings)
        item = {"name": "pole", "rgba": np.dstack([source, (POLE & ~FINGERS).astype(np.uint8) * 255])}
        told = layer_held.complete(source, [item], hands, FINGERS & False, rec, drawer, Eyes().find, seed=5, number=1, words={"pole": "pole"}, covers={"pole": list(covers)}, again="run this step again", picks={("pole", "itself"): pick} if pick else None)
        apply_test_cover(source, item, rec)
        return item, told, rec, drawer

    def test_the_cloth_beneath_comes_from_the_drawing_without_them(self):
        item, told, rec, drawer = self.ran(ALONE)
        self.assertGreater((item["rgba"][..., 3] > 127)[POLE].mean(), .98)
        self.assertGreater(close(item["rgba"][..., :3], ALONE)[POLE].mean(), .97)
        self.assertEqual(2, len(drawer.asked))
        self.assertIn("run this step again", told["pole"]["say"])
        self.assertIn("the glove", told["pole"]["say"])

    def test_pixels_outside_the_named_cover_stay_even_when_a_line_touches_it(self):
        line = grown(FINGERS, 3) & ~FINGERS
        source = np.where(line[..., None], np.uint8([8, 8, 10]), SOURCE)
        item = self.ran(ALONE, source=source)[0]
        under = line & ndimage.binary_erosion(POLE, iterations=3)
        self.assertGreater(under.sum(), 20)
        np.testing.assert_array_equal(item["rgba"][under, :3], source[under])
        self.assertGreater((item["rgba"][..., 3])[under].min(), 250)

    def test_cover_tone_joins_the_same_folds_without_replacing_seen_paint(self):
        cover = box(80, 112, 125, 142)
        cloth = flat(WHITE, (CLOTH, BLUE), (FOLDS, (34, 62, 118)))
        source = np.where(cover[..., None], np.uint8(RED), cloth)
        donor = np.clip(cloth.astype(np.int16) + (14, 9, 8), 0, 255).astype(np.uint8)
        original = np.dstack([source, (CLOTH & ~cover).astype(np.uint8) * 255])
        rgba, made, _ = layer_held.laid(source, original, cover, donor, CLOTH, named_cover=True)
        self.assertTrue(made[cover].all())
        np.testing.assert_array_equal(rgba[~cover], original[~cover])
        delta = np.abs(rgba[..., :3].astype(np.int16) - cloth.astype(np.int16))
        self.assertLess(delta[cover].mean(), 5)
        self.assertLess(delta[cover & FOLDS].mean(), 5)

    def test_each_place_uses_the_draft_whose_neighboring_cloth_fits(self):
        upper = box(48, 80, 95, 109)
        lower = box(113, 146, 152, 178)
        covered = upper | lower
        cloth = flat(WHITE, (CLOTH, BLUE), (FOLDS, BLACK))
        picture = np.where(covered[..., None], np.uint8(RED), cloth)
        seen = CLOTH & ~covered
        rgba = np.dstack([picture, seen.astype(np.uint8) * 255])
        item = {"name": "coat", "rgba": rgba.copy()}
        record = {"ways": []}
        drafts = [
            {"id": f"alone_{i}", "shape": CLOTH & ~bad, "drawn": cloth, "finds": [],
             "cover": None, "way": {"engine": model}}
            for i, (bad, model) in enumerate(((grown(lower, 17), "klein-4b"),
                                             (grown(upper, 17), "flux3-klein")), 1)
        ]
        rows = layer_held._place_paint(picture, item, rgba, seen, seen, [("glove", upper), ("belt", lower)],
                                       np.s_[:, :], drafts, drafts[0], None, record, 0, False,
                                       Path(self.dir) / "sheet.png")
        self.assertEqual(["alone_1", "alone_2"], [row["take"] for row in rows])
        self.assertEqual(["Neighboring cloth moved"] * 2, [row["drafts"][1]["mark"] for row in rows])
        apply_test_cover(picture, item, record)
        self.assertEqual({1, 2}, set(np.unique(item["made"])) - {0})
        self.assertTrue((Path(self.dir) / "sheet.png").is_file())
        np.testing.assert_array_equal(item["rgba"][~covered], rgba[~covered])

        item["rgba"] = rgba.copy()
        record = {"ways": []}
        picked = layer_held._place_paint(picture, item, rgba, seen, seen, [("glove", upper), ("belt", lower)],
                                         np.s_[:, :], drafts, drafts[0], {"P1": "seen", "P2": "alone_2"},
                                         record, 0, False, None)
        self.assertEqual(["seen", "alone_2"], [row["take"] for row in picked])
        apply_test_cover(picture, item, record)
        np.testing.assert_array_equal(item["rgba"][upper], rgba[upper])

    def test_missing_place_and_wrong_size_stop_before_drawing(self):
        item = {"name": "pole", "rgba": np.dstack([SOURCE, (POLE & ~FINGERS).astype(np.uint8) * 255])}
        blocked = mock.Mock(side_effect=AssertionError("invalid input reached the renderer or finder"))
        options = {"seed": 5, "number": 1, "words": {"pole": "pole"}, "covers": {"pole": [("glove", FINGERS), ("belt", BELT)]}}
        key = ("pole", "itself")
        with self.assertRaisesRegex(ValueError, "Missing: P2"):
            layer_held.complete(SOURCE, [item], FINGERS, FINGERS & False, {"ways": []}, blocked, blocked,
                                **options, picks={key: {"P1": "alone_1"}})
        path = Path(self.dir) / "wrong.png"
        Image.new("RGB", (12, 12)).save(path)
        with self.assertRaisesRegex(ValueError, "cover_takes needs the original choice crop"):
            layer_held.complete(SOURCE, [item], FINGERS, FINGERS & False, {"ways": []}, blocked, blocked,
                                **options, drafts=[{"edit_model": "klein-4b"}],
                                cover_takes=[{"image": path, "edit_model": "klein-4b"}])
        layer_held.complete(SOURCE, [item], FINGERS, FINGERS & False, {"ways": []}, blocked, blocked,
                            **options, picks={key: {"P1": "seen", "P2": "seen"}})
        blocked.assert_not_called()

    def test_the_drawn_cloth_begins_beneath_the_seen_and_has_its_own_line(self):
        glove, side = box(110, 100, 190, 130), grown(CLOTH, 3) & ~CLOTH
        line = grown(glove, 3) & ~glove
        picture = flat(WHITE, (CLOTH, BLUE), (side, BLACK), (line, BLACK), (glove, RED))
        over, shape = layer_held._with_line(picture, glove, flat(WHITE, (CLOTH, BLUE), (side, BLACK)), CLOTH, 8)
        within = ndimage.binary_erosion(CLOTH, iterations=8)
        self.assertGreater(over[line & within].mean(), .98)
        self.assertGreater(over[grown(glove, 4) & within].mean(), .98)                    # and no row that shows both is left
        self.assertFalse(over[~grown(glove, 7)].any())
        self.assertGreater(shape[side & box(110, 106, 190, 124)].mean(), .95)
        self.assertFalse(shape[side & ~grown(glove, 6)].any())

    def test_a_drawing_that_is_not_there_is_not_swapped_for_another(self):
        with self.assertRaisesRegex(ValueError, "alone_4.*alone_1.*alone_2"):
            self.ran(ALONE, pick="alone_4")
        told = self.ran(ALONE, pick="alone_2")[1]["pole"]["say"]
        self.assertIn("drawing alone_2", told)
        said = json.loads(re.search(r'"picks": (\[.*?\])', told)[1])               # it can be copied
        self.assertEqual([{"round": 1, "thing": "pole", "take": "seen"}], said)

    def test_the_two_drawings_ask_for_the_hands_in_two_ways(self):
        one, two = [a["prompt"] for a in self.ran(ALONE, covers=(("glove", FINGERS), ("leather belt", BELT)))[3].asked]
        self.assertIn("Remove the glove and the leather belt. Both arms end at the sleeves", one)
        self.assertIn("Remove the leather belt. The person raises both arms high", two)

    def test_where_every_drawing_still_shows_one_it_goes_from_that_drawing_in_a_second_step(self):
        _, told, rec, drawer = self.ran(SOURCE, SOURCE, ALONE)
        self.assertEqual(4, len(drawer.asked))
        self.assertIn("again", Path(drawer.asked[2]["input"]).name)
        self.assertEqual([False, False, True, False], [t["taken"] for t in rec["tries"]])
        self.assertNotIn("may still lie", told["pole"]["say"])

    def test_one_of_two_gloves_left_is_not_off(self):
        left, right = np.zeros((40, 80), bool), np.zeros((40, 80), bool)
        left[10:30, 5:25], right[10:30, 50:70] = True, True
        self.assertEqual({"glove": 400}, layer_held.still_over([("glove", left | right)], [("hand", .9, right)]))
        self.assertEqual({}, layer_held.still_over([("glove", left | right), ("belt", None)], [("hand", .3, right)]))

    def test_a_cover_that_nothing_outlines_lies_where_the_drawing_shows_more(self):
        item, told, _, _ = self.ran(ALONE, covers=(("lapel", None),), hands=[])
        self.assertGreater((item["rgba"][..., 3] > 127)[POLE].mean(), .97)


class Asked(unittest.TestCase):
    def test_cover_models_determine_the_licence_and_renderer(self):
        from capabilities.layerise import plan

        step = {"kind": "layerise", "input": "in.png", "behind": "after.png", "mask": "removed.png", "over": [2]}
        saved = {**step, "cover_takes": [{"image": "choice.png", "edit_model": "flux3-klein"}]}
        self.assertEqual("FLUX Kommunity License v1.0", plan.licence(saved)["fill"]["license"])
        fresh = {**step, "drafts": [{"edit_model": "qwenedit"}]}
        self.assertEqual("comfy/qwenedit", plan.needs(fresh)["group"])
        skip = {**fresh, "picks": [{"thing": "coat", "places": {"P1": "seen"}}], "layer": "coat"}
        self.assertNotIn("fill", plan.licence(skip))

    def test_the_step_takes_numbers_and_words_and_says_what_it_needs(self):
        import block_needs
        from capabilities.layerise import plan

        step = {"kind": "layerise", "input": "a.png", "behind": "b.png", "mask": "m.png", "layer": "coat"}
        whole = {**step, "over": [2, "coat lapels"], "pieces": {"sheet": "1f3a90c2", "N1": "drop"}, "picks": [{"round": 1, "thing": "coat", "take": "alone_2"}]}
        plan.validate(whole)
        plan.validate({**whole, "picks": [{"round": 1, "thing": "coat", "places": {"P1": "alone_2", "P2": "seen"}}]})
        with self.assertRaisesRegex(ValueError, "unavailable drawing"):
            plan.validate({**whole, "picks": [{"round": 1, "thing": "coat", "places": {"P1": "alone_6"}}]})
        self.assertIn("sam3", block_needs.groups(whole))
        self.assertNotIn("sam3", block_needs.groups(step))
        self.assertIn("vitmatte_base", block_needs.groups(whole))
        self.assertNotIn("vitmatte_base", block_needs.groups({**whole, "pixel_art": True}))
        self.assertEqual("vitmatte_base", plan.licence(whole)["cover_edge"]["engine"])
        for wrong in ({"over": "belt"}, {"over": [True]}, {"pieces": {"sheet": "1f3a90c2", "N1": "away"}}, {"pieces": {"N1": "drop"}}, {"picks": [{"thing": "coat", "take": "alone_2"}]},
                      {"over": [2], "picks": [{"round": 1, "thing": "coat", "places": {"P0": "alone_6"}}]},
                      {"over": [2], "picks": [{"round": 1, "thing": "coat", "take": "seen", "places": {"P1": "alone_6"}}]},
                      {"over": [2], "picks": [{"round": 99, "thing": "coat", "take": "alone_2"}]},
                      {"over": [2], "picks": [{"round": 1, "thing": "coat", "take": "alone_1"}, {"round": 1, "thing": "coat", "take": "alone_2"}]}):
            with self.assertRaises(ValueError):
                plan.validate({**step, **wrong})
        with self.assertRaisesRegex(ValueError, "over"):
            plan.validate({"kind": "layerise", "input": "a.png", "rounds": 2, "over": [2]})

    def test_small_parts_beside_the_outline_get_a_number(self):
        strap, inside, far, sleeve = box(80, 20, 90, 62), box(90, 126, 110, 142), box(5, 5, 20, 20), box(10, 60, 62, 230)
        found = [("strap", strap), ("button", inside), ("buckle", far), ("sleeve", sleeve)]
        self.assertEqual(["strap"], [w for w, _ in remove_shared._offered(found, CLOTH, grown(CLOTH, 2), [sleeve])])


class Lifted(unittest.TestCase):
    def test_the_lift_gives_the_garment_whole_and_the_set_at_rest_stays_the_picture(self):
        import layer_fill_model
        import layer_matte
        import layer_steps
        import layerset

        with tempfile.TemporaryDirectory() as tmp:
            d, eyes = Path(tmp), Eyes()
            for name, mask in (("target", POLE & ~FINGERS), ("fingers", FINGERS), ("removed", POLE | FINGERS)):
                Image.fromarray(mask.astype(np.uint8) * 255).save(d / f"{name}.png")
            Image.fromarray(SOURCE).save(d / "before.png")
            Image.fromarray(np.where((POLE & ~FINGERS)[..., None], BEHIND, SOURCE)).save(d / "after.png")
            (d / "removal.json").write_text(json.dumps({"label": "pole", "target_mask": "target.png", "outlines": [
                {"number": 2, "name": "gloves", "role": "stays", "mask": "fingers.png", "touches_target": True}]}))
            step = {"kind": "layerise", "input": "before.png", "behind": "after.png", "mask": "removed.png", "layer": "pole",
                    "formats": [], "pixel_art": False, "over": [2], "seed": 5, "edit_model": "flux3-klein"}
            drawer = Drawer(d, [ALONE])
            with (
                mock.patch.object(layer_steps, "cutter", return_value=None),
                mock.patch.object(layer_matte, "cut_marked", side_effect=donor_cut) as cut,
                mock.patch.object(layer_steps, "_Eyes", return_value=eyes),
                mock.patch.object(layer_fill_model, "render_runner", return_value=drawer),
            ):
                made = layerset.load(layer_steps.run_layerise(step, d / "lift", lambda p: d / p, render=object()))
            self.assertEqual("vitmatte_base", cut.call_args.kwargs["engine"])
            self.assertEqual(2, len(cut.call_args.args[0]))
            report = json.loads((d / "lift/report.json").read_text())
            self.assertGreater((made.get("pole").alpha > 127)[POLE].mean(), .97)
            self.assertEqual(["gloves"], report["held"]["covers"])
            self.assertEqual([[905, 906]], [[s["seed"] for s in batch] for batch in drawer.batches])
            self.assertTrue(all(s["kind"] == "comfygraph" for s in drawer.asked))
            self.assertEqual("FLUX Kommunity License v1.0", report["licences"]["fill"]["license"])
            self.assertLessEqual(report["recomposite_max"], 1)
            layer_steps.assert_rest_exact(made, layer_steps.load_source(d / "before.png"), step_name="lift")
            self.assertTrue(list((d / "lift/steps/choice").glob("pole-alone_*.png")))
            self.assertTrue((d / "lift" / report["held"]["sheet"]).is_file())
            self.assertEqual(["P1"], [row["id"] for row in report["held"]["places"]])

            step["cover_takes"] = [{"image": "lift/steps/choice/pole-alone_1.png", "edit_model": "flux3-klein", "seed": 905}]
            step["picks"] = [{"round": 1, "thing": "pole", "places": {"P1": "alone_1"}}]
            blocked = mock.Mock(side_effect=AssertionError("saved takes must not draw"))
            with (
                mock.patch.object(layer_steps, "cutter", return_value=None),
                mock.patch.object(layer_matte, "cut_marked", side_effect=donor_cut),
                mock.patch.object(layer_steps, "_Eyes", return_value=eyes),
                mock.patch.object(layer_fill_model, "render_runner", return_value=blocked),
            ):
                replayed = layerset.load(layer_steps.run_layerise(step, d / "replay", lambda p: d / p, render=object()))
            np.testing.assert_array_equal(replayed.composite(), made.composite())
            blocked.assert_not_called()


if __name__ == "__main__":
    unittest.main()

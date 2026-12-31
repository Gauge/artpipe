"""The wand opens ground left in small openings, by colour, and leaves everything else alone."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import cutout_opinion
import cutout_wand

GROUND, THING = (206, 196, 160), (52, 44, 60)
FIRST, SECOND = np.s_[40:60, 50:60], np.s_[40:60, 64:74]


def picture():
    """A block with two pale openings."""
    source = np.full((140, 200, 3), GROUND, np.uint8)
    alpha = np.zeros(source.shape[:2], np.uint8)
    alpha[20:120, 30:170] = 255
    source[alpha > 0] = THING
    source[FIRST] = source[SECOND] = GROUND
    source[80:100, 100:140] = (236, 120, 40)
    grain = np.random.default_rng(3).integers(-2, 3, source.shape)
    return np.clip(source + grain, 0, 255).astype(np.uint8), alpha


def half(items, **kwargs):
    """Stands in for the matte model: known pixels stay, the rim comes out half covered."""
    for item in items:
        Image.open(item["trimap"]).save(item["out_mask"])


def lost(items, **kwargs):
    """The matte model lets every unknown pixel go."""
    for item in items:
        guide = np.asarray(Image.open(item["trimap"]))
        Image.fromarray(np.where(guide == 255, 255, 0).astype(np.uint8)).save(item["out_mask"])


def told_apart(items, **kwargs):
    """Like half, but the rim of a wand comes out at 77 and that of any other answer at 60."""
    for item in items:
        guide = np.asarray(Image.open(item["trimap"]))
        rim = 77 if "cutout-wand-" in item["trimap"] else 60
        Image.fromarray(np.where(guide == 128, rim, guide).astype(np.uint8)).save(item["out_mask"])


def answer(source, alpha, places):
    """The cutout and the finding records after a list of answers, as the step applies them."""
    from cutout_places import find

    with tempfile.TemporaryDirectory() as work, patch("layer_matte.vitmatte", side_effect=told_apart):
        named = find(source, places, out_dir=work, device="cpu")
        out, _, _ = cutout_opinion.repair(np.dstack((source, alpha)), source, None, [], {}, named=named, work_dir=work)
    return out[..., 3], [info for info, _ in named]


def pick(source, alpha, points, box=None):
    """What the wand takes, on the whole picture."""
    import cutout_wand

    (rect, patch), notes = cutout_wand.pick(source, alpha, points, box)
    whole = np.zeros(alpha.shape, bool)
    whole[rect] = patch
    return whole, notes


def said(infos):
    """The words of the result for these places."""
    import json
    from pathlib import Path
    from cutout import warnings

    rows = [{"id": i["id"], "action": "drop", "changed_pixels": i["changed_pixels"], "reason": i.get("reason", "")}
            for i in infos]
    with tempfile.TemporaryDirectory() as work:
        Path(work, "cutout.json").write_text(json.dumps({"named_places": infos, "place_changes": rows}))
        return "\n".join(warnings(work))


class Wand(unittest.TestCase):
    def test_a_point_takes_its_opening_and_a_box_every_patch_of_the_colour(self):
        source, alpha = picture()
        got, notes = pick(source, alpha, [[55, 50]])
        want = np.zeros_like(got)
        want[FIRST] = True
        np.testing.assert_array_equal(got, want)
        self.assertEqual(notes[0]["pixels"], 200)
        got, notes = pick(source, alpha, [[55, 50]], [45, 35, 150, 110])
        want[SECOND] = True
        np.testing.assert_array_equal(got, want)
        self.assertEqual(notes[0]["more_patches"], 1)

    def test_several_points_in_a_box_open_only_their_own_places(self):
        source, alpha = picture()
        got, notes = pick(source, alpha, [[55, 50], [35, 100]], [30, 35, 150, 110])
        self.assertTrue(got[FIRST].all())
        self.assertFalse(got[SECOND].any())
        self.assertNotIn("more_patches", notes[0])

    def test_a_point_with_a_box_on_the_thing_takes_nothing_and_says_so(self):
        source, alpha = picture()
        box = [32, 22, 168, 118]
        places = [{"drop": True, "box": box, "points": [[35, 100], [55, 50]]}, {"drop": True, "box": box, "points": [[35, 30]]}]
        out, infos = answer(source, alpha, places)
        self.assertFalse(out[FIRST].any())
        self.assertLess(np.count_nonzero(out < alpha), 400)                     # the opening and its rim
        self.assertEqual([True, False], [info["found"] for info in infos])
        for line in (f"N1 left a point shut: the clear ground has no such colour as {[[35, 100]]}", f"no such colour as {[[35, 30]]}"):
            self.assertIn(line, said(infos))
        hard, *_ = cutout_opinion.repair(np.dstack((source, alpha)), source, None, [], {}, hard=True, named=[({**places[0]}, None)])
        self.assertEqual(200, np.count_nonzero(hard[..., 3] < alpha))           # not even the pixel under the point
        _, notes = cutout_wand.pick(source, alpha, [[35, 100]], box, second=True)           # that matte tells afterwards
        self.assertGreater(notes[0]["pixels"], 5000)

    def test_a_box_opens_a_large_place_far_from_the_clear_ground_of_its_colour(self):
        source = np.full((700, 700, 3), GROUND, np.uint8)
        alpha = np.zeros((700, 700), np.uint8)
        alpha[20:680, 20:680] = 255
        source[alpha > 0] = THING
        source[250:450, 250:450] = GROUND
        got, _ = pick(source, alpha, [[350, 350]], [240, 240, 460, 460])
        self.assertEqual(200 * 200, np.count_nonzero(got & (alpha > 0)))

    def test_a_small_place_in_a_colour_the_clear_ground_lacks_opens_and_is_told(self):
        source, alpha = picture()
        out, infos = answer(source, alpha, [{"drop": True, "box": [95, 75, 145, 105], "points": [[110, 90]]}])
        self.assertFalse(out[85:95, 105:135].any())
        self.assertIn("N1 took a colour at [[110, 90]] that the clear ground does not have", said(infos))
        _, infos = answer(source, alpha, [{"drop": True, "box": [45, 35, 70, 110], "points": [[55, 50]]}])
        self.assertNotIn("does not have", said(infos))

    def test_a_bare_point_on_a_colour_the_clear_ground_lacks_opens_and_is_told(self):
        source, alpha = picture()
        out, infos = answer(source, alpha, [{"drop": True, "points": [[110, 90]]}])
        self.assertFalse(out[85:95, 105:135].any())
        self.assertIn("N1 took a colour at [[110, 90]] that the clear ground does not have. Check that it is not the subject.", said(infos))

    def test_a_point_with_a_second_matte_on_a_colour_the_clear_ground_lacks_opens_and_is_told(self):
        from cutout_places import find

        source, alpha = picture()
        box = [32, 22, 168, 118]
        with tempfile.TemporaryDirectory() as work, patch("layer_matte.vitmatte", side_effect=told_apart):
            named = find(source, [{"drop": True, "box": box, "points": [[35, 100]]}], out_dir=work, device="cpu")
            out, _, _ = cutout_opinion.repair(np.dstack((source, alpha)), source, alpha.copy(), [], {}, named=named, work_dir=work)
        infos = [info for info, _ in named]
        self.assertGreater(infos[0]["wand"][0]["pixels"], 5000)
        self.assertFalse(out[30, 35, 3])
        self.assertIn("N1 took a colour at [[35, 100]] that the clear ground does not have. Check that it is not the subject.", said(infos))

    def test_a_point_with_fewer_than_25_clear_ground_pixels_opens_and_says_no_clear_ground(self):
        source, alpha = picture()
        alpha[:] = 255
        alpha[:4, :5] = 0                                        # 20 clear pixels (< 25)
        for place, cleared in (
                ({"drop": True, "points": [[110, 90]]}, np.s_[85:95, 105:135]),
                ({"drop": True, "box": [32, 22, 168, 118], "points": [[35, 100]]}, np.s_[95:105, 32:42])):
            with self.subTest(place=place):
                out, infos = answer(source, alpha, [place])
                self.assertFalse(out[cleared].any())
                pt = place["points"]
                self.assertIn(f"N1 took a colour at {pt} with no clear ground to compare with. Check that it is not the subject.", said(infos))

    def test_refusal_warning_has_no_double_full_stop(self):
        source, alpha = picture()
        for place in (
                {"drop": True, "points": [[35, 100]]},
                {"drop": True, "box": [32, 22, 168, 118], "points": [[35, 100]]}):
            with self.subTest(place=place):
                _, infos = answer(source, alpha, [place])
                text = said(infos)
                self.assertIn("changed 0 pixels because", text)
                self.assertNotIn("..", text)

    def test_a_point_on_the_mixed_edge_of_a_narrow_gap_takes_the_ground_beside_it(self):
        ground, thing = np.array((232, 224, 214)), np.array((120, 80, 40))
        source = np.full((120, 160, 3), thing, np.uint8)
        alpha = np.full((120, 160), 255, np.uint8)
        source[:, 110:], alpha[:, 110:] = ground, 0
        source[40:80, 60:62] = ground
        source[40:80, 62] = (ground + thing) // 2                               # three pixels wide, the last one is a mix
        got, _ = pick(source, alpha, [[62, 60]])
        self.assertTrue(got[40:80, 60:62].all())
        self.assertFalse(got[:, 63:110].any())

    def test_a_box_leaves_out_what_runs_on_past_it(self):
        got, _ = pick(*picture(), [[55, 50]], [45, 35, 70, 110])
        self.assertTrue(got[FIRST].all())
        self.assertFalse(got[SECOND].any())

    def test_a_point_on_the_thing_opens_nothing_and_says_so(self):
        from cutout_places import find
        source, alpha = picture()
        got, notes = pick(source, alpha, [[35, 100], [55, 50]])
        self.assertTrue(got[FIRST].all())
        self.assertEqual(200, np.count_nonzero(got))
        self.assertGreater(notes[0]["too_large"], 1000)
        self.assertEqual([0, 200], [note["pixels"] for note in notes])
        with tempfile.TemporaryDirectory() as work:
            (info, region), = find(source, [{"drop": True, "points": [[35, 100]]}], out_dir=work, device="cpu")
            out, _, doc = cutout_opinion.repair(np.dstack((source, alpha)), source, None, [], {},
                                                named=[(info, region)], work_dir=work)
        self.assertIsNone(region)
        self.assertIn("[[35, 100]] runs on", info["reason"])
        np.testing.assert_array_equal(out[..., 3], alpha)
        boxed, _ = pick(source, alpha, [[35, 100]], [30, 90, 60, 110])     # a box says the size is meant, but not what the ground is
        self.assertFalse(boxed.any())

    def test_ground_with_several_colours_stops_at_the_thing(self):
        source, alpha = picture()
        moss = np.array([(96, 124, 60), (104, 132, 66), (112, 140, 72), (120, 148, 78)], np.uint8)
        texture = np.broadcast_to(moss[(np.arange(source.shape[1]) // 3) % 4], source.shape)
        source[alpha == 0] = texture[alpha == 0]
        source[FIRST] = texture[FIRST]
        got, _ = pick(source, alpha, [[55, 50]])
        self.assertTrue(got[FIRST].all())
        self.assertEqual(np.count_nonzero(got), 200)

    def test_pointed_drop_needs_no_finder_and_a_whole_thing_still_does(self):
        from cutout_places import find, uses_models

        point = {"drop": True, "points": [[55, 50]]}
        self.assertEqual((False, True), uses_models({"engine": "alpha", "places": [point]}))
        self.assertEqual((False, False), uses_models({"engine": "alpha", "hard_alpha": True, "places": [point]}))
        for whole in ({**point, "drop": "gate"}, {"keep": True, "points": [[55, 50]]}):
            self.assertEqual((True, True), uses_models({"engine": "alpha", "places": [whole]}))
        source, alpha = picture()
        image = np.dstack((source, alpha))
        with tempfile.TemporaryDirectory() as work, patch("part_split.split_many") as sam, \
                patch("layer_matte.vitmatte", side_effect=half) as matte:
            named = find(source, [point], out_dir=work, device="cpu")
            out, _, _ = cutout_opinion.repair(image, source, None, [], {}, named=named, work_dir=work)
        sam.assert_not_called()
        matte.assert_called_once()
        self.assertFalse(out[FIRST][..., 3].any())
        self.assertTrue((out[38:40, 50:60, 3] == 128).all())
        np.testing.assert_array_equal(out[:38], image[:38])
        self.assertTrue((out[SECOND][..., 3] == 255).all())
        self.assertGreater(named[0][0]["changed_pixels"], 200)

    def test_a_later_keep_holds_its_pixels_against_the_wand(self):
        source, alpha = picture()
        opened, notes = pick(source, alpha, [[55, 50]])
        bar = np.zeros_like(opened)
        bar[46:54, 50:60] = True
        named = [({"drop": True, "points": [[55, 50]], "wand": notes}, opened), ({"keep": "bar"}, bar)]
        with tempfile.TemporaryDirectory() as work, patch("layer_matte.vitmatte", side_effect=half):
            out, _, _ = cutout_opinion.repair(np.dstack((source, alpha)), source, None, [], {},
                                              named=named, work_dir=work)
        self.assertTrue((out[49:51, 53:57, 3] == 255).all())
        self.assertFalse(out[41:43, 51:59, 3].any())

    def test_questions_are_wand_patches_and_the_answer_opens_what_was_shown(self):
        from cutout_questions import MOST_OPENINGS, openings

        source, alpha = np.full((120, 160, 3), GROUND, np.uint8), np.zeros((120, 160), np.uint8)
        alpha[10:110, 10:150] = 255
        source[alpha > 0] = THING
        boxes = [(12 + 17*i, 16, 17 + 18*i, 26) for i in range(7)]
        boxes += [(x0, 40, x1, 51 + i) for i, (x0, _, x1, _) in enumerate(boxes)]
        for x0, y0, x1, y1 in boxes:
            source[y0:y1, x0:x1] = GROUND
        second = alpha.copy()
        second[60:80, 60:80] = 0                     # open there, but not in the colour of the ground
        before = alpha.copy()
        found = openings(source, alpha, second, None, unnumbered := [])
        np.testing.assert_array_equal(alpha, before)
        largest = sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
        self.assertEqual(12, MOST_OPENINGS)
        self.assertEqual([tuple(o["box"]) for o in found], largest[:12])
        self.assertEqual([tuple(box) for box in unnumbered], largest[12:])
        self.assertIn("Colour like clear ground", found[0]["reason"])
        image = np.dstack((source, alpha))
        with tempfile.TemporaryDirectory() as work, patch("layer_matte.vitmatte", side_effect=half):
            out, _, _ = cutout_opinion.repair(image, source, None, [{**found[0], "id": "P1"}], {"P1": "drop"},
                                              work_dir=work)
        x0, y0, x1, y1 = largest[0]
        self.assertFalse(out[y0:y1, x0:x1, 3].any())
        far = np.ones(alpha.shape, bool)
        far[y0-2:y1+2, x0-2:x1+2] = False
        np.testing.assert_array_equal(out[far], image[far])

    def test_openings_without_a_number_are_told_on_the_sheet_and_in_the_answer(self):
        from capabilities.cutout import run
        from cutout import warnings

        source, alpha = np.full((100, 200, 3), GROUND, np.uint8), np.zeros((100, 200), np.uint8)
        alpha[10:90, 10:190] = 255
        source[alpha > 0] = THING
        for i in range(15):
            source[20 + 25 * (i // 5):30 + 25 * (i // 5), 20 + 30 * (i % 5):26 + i + 30 * (i % 5)] = GROUND
        sizes = []
        for count in (15, 10):
            source[70:80, 20 + 30 * (count - 10):] = np.where(alpha[70:80, 20 + 30 * (count - 10):, None] > 0, THING, GROUND)
            with self.subTest(count=count), tempfile.TemporaryDirectory() as work:
                note = {}
                run._review_questions(np.dstack((source, np.full_like(alpha, 255))), np.dstack((source, alpha)), None, [], Path(work), note,
                                      {}, {"last": 0, "places": []}, [], None)
                (Path(work) / "cutout.json").write_text(json.dumps(note))
                self.assertEqual((min(12, count), max(0, count - 12)), (len(note["offers"]), len(note.get("more_openings", []))))
                said = [line for line in warnings(work) if "more_openings" in line]
                self.assertEqual(count > 12, bool(said) and said[0].startswith("3 more possible openings")
                                 and str(note["more_openings"][0]) in said[0])
                with Image.open(Path(work) / "pockets-preview.png") as sheet:
                    sizes.append((np.asarray(sheet) == (255, 128, 255)).all(axis=2).sum())
        self.assertGreater(sizes[0], 30)
        self.assertEqual(0, sizes[1])

    def test_the_search_asks_only_for_the_colours_that_can_matter(self):
        from scipy.spatial import cKDTree
        from cutout_questions import openings

        source, alpha = np.full((400, 400, 3), GROUND, np.uint8), np.zeros((400, 400), np.uint8)
        alpha[30:370, 30:370] = 255
        source[alpha > 0] = THING
        for i in range(12):
            source[40:52, 45 + 25 * i:55 + 25 * i] = GROUND
        asked = []

        class Counting(cKDTree):
            def query(self, points, **kwargs):
                asked.append(len(points))
                return super().query(points, **kwargs)

        with patch("scipy.spatial.cKDTree", Counting):
            self.assertEqual(12, len(openings(source, alpha, None)))
        self.assertLess(sum(asked), 12 * 2000)          # a window has 256 x 256 pixels

    def test_a_bit_of_ground_counts_by_itself_though_its_colour_runs_on(self):
        """Clear ground joins it to a long strip that leaves the search window."""
        from cutout_questions import openings

        source, alpha = np.full((400, 500, 3), GROUND, np.uint8), np.zeros((400, 500), np.uint8)
        alpha[60:380, 20:480] = 255
        source[alpha > 0] = THING
        source[60:68, 200:208] = GROUND                 # a notch at the edge that was kept
        source[60:63, 215:480] = GROUND                 # and a kept strip along the same edge
        self.assertIn((200, 60, 208, 68), [tuple(o["box"]) for o in openings(source, alpha, None)])

    def test_a_patch_in_a_colour_the_thing_has_everywhere_is_no_question(self):
        from cutout_questions import openings

        def boxes(wood):
            source, alpha = np.full((200, 260, 3), GROUND, np.uint8), np.zeros((200, 260), np.uint8)
            alpha[20:190, 10:250] = 255
            source[alpha > 0] = wood
            source[4:16, 10:250] = wood              # clear ground that happens to look like the thing
            source[24:40, 20:60] = source[24:40, 90:130] = (20, 20, 20)
            source[28:36, 24:56] = wood              # a board of the thing between dark lines
            source[28:36, 94:126] = GROUND           # a gap
            asked = openings(source, alpha, None, left_out := [])
            return [tuple(o["box"]) for o in asked], [tuple(box) for _, box in left_out]

        for wood in (THING, (190, 170, 150), (60, 90, 170)):
            self.assertEqual(([(94, 28, 126, 36)], [(24, 28, 56, 36)]), boxes(wood))

    def test_the_result_says_how_many_places_in_a_colour_of_the_thing_were_not_asked(self):
        from cutout import warnings

        with tempfile.TemporaryDirectory() as work:
            for boxes, start in (([[24, 28, 56, 36]], "1 place in the colour of the ground"),
                                 ([[24, 28, 56, 36], [1, 2, 9, 8]], "2 places in the colour of the ground")):
                (Path(work) / "cutout.json").write_text(json.dumps({"own_colour_places": boxes}))
                note, = warnings(work)
                self.assertTrue(note.startswith(start), note)
                self.assertIn("[24, 28, 56, 36]", note)

    def test_a_later_answer_keeps_its_rim_beside_an_earlier_wand(self):
        wand = {"drop": True, "points": [[52, 57]]}
        source, alpha = picture()
        got, _ = answer(source, alpha, [wand, {"keep": True, "line": [[45, 50], [65, 50]], "width": 2}])
        self.assertTrue((got[50:52, 48:62] == 255).all())
        self.assertEqual((60, 60, 0), (got[48, 55], got[53, 55], got[43, 55]))
        got, _ = answer(source, alpha, [wand, {"keep": True, "area": [[54, 45], [66, 45], [66, 55], [54, 55]]}])
        self.assertEqual((255, 60, 0), (got[50, 58], got[50, 53], got[50, 50]))
        got, _ = answer(source, alpha, [wand, {"drop": True, "area": [[55, 36], [66, 36], [66, 64], [55, 64]]}])
        self.assertEqual((60, 77), (got[39, 54], got[39, 51]))

    def test_a_later_wand_sees_what_an_earlier_keep_brought_back(self):
        source, alpha = picture()
        keep = {"keep": True, "area": [[15, 45], [40, 45], [40, 65], [15, 65]]}
        got, infos = answer(source, alpha, [keep, {"drop": True, "points": [[22, 55]]}])
        self.assertTrue(infos[1]["found"])
        self.assertGreater(infos[1]["opened"]["pixels"], 150)
        self.assertEqual((0, 255), (got[55, 22], got[55, 36]))
        # Its rim is its own, also where it lies on the earlier answer.
        beside = {"keep": True, "area": [[60, 38], [63, 38], [63, 62], [60, 62]]}
        source[42:58, 60:63], alpha[42:58, 60:63] = THING, 100
        got, _ = answer(source, alpha, [beside, {"drop": True, "points": [[55, 50]]}])
        self.assertEqual((0, 77, 77), (got[50, 55], got[50, 49], got[50, 60]))

    def test_a_strand_beside_a_half_open_opening_keeps_what_its_colour_shows(self):
        source, alpha = picture()
        strand = np.s_[40:60, 61]
        between = tuple(((np.array(GROUND) + THING) // 2).tolist())
        for met, colour, expected in ((60, THING, 200), (60, between, 117), (60, GROUND, 0), (255, THING, 77)):
            source[40:60, 60:64], alpha[40:60, 60:64] = GROUND, met
            alpha[FIRST] = met                       # the matte before had the opening half open, or not at all
            source[strand], alpha[strand] = colour, 200
            got, _ = answer(source, alpha, [{"drop": True, "points": [[55, 50]]}])
            with self.subTest(met=met, colour=colour):
                self.assertEqual(0, got[50, 55])
                self.assertLess(abs(int(got[50, 61]) - expected), 9)

    def strand(self, colour, *, thing=THING, ground=GROUND, met=200, solid=255, place=np.s_[40:60, 61], shade=None):
        """What stays of `place`, painted in `colour`, when the matte model lets the whole rim go."""
        source, alpha = np.full((100, 140, 3), ground, np.uint8), np.zeros((100, 140), np.uint8)
        alpha[10:90, 10:130] = solid
        source[alpha > 0] = thing
        if shade is not None:
            source[10:90, 70:130] = shade            # the other colour of the thing
        source[38:62, 48:66], alpha[38:62, 48:66] = ground, 60
        source[place], alpha[place] = colour, met
        opening = np.zeros(alpha.shape, bool)
        opening[38:62, 48:60] = True
        opening[place] = False
        unknown = ndi.binary_dilation(opening, np.ones((3, 3)), iterations=2) & ~opening
        with patch("layer_matte.vitmatte", side_effect=lost):
            return cutout_wand.solve(source, alpha, opening, unknown)[place][unknown[place]]

    def test_a_strand_in_either_colour_of_the_thing_stays(self):
        yellow, navy, grey = (230, 220, 60), (25, 30, 70), (130, 130, 130)
        for colour in (yellow, navy):
            with self.subTest(colour=colour):
                self.assertGreater(self.strand(colour, thing=yellow, shade=navy, ground=grey).min(), 190)

    def test_a_soft_shadow_along_the_thing_does_not_come_back(self):
        dark, pale, shadow = (30, 30, 35), (220, 215, 200), (120, 118, 110)
        for place in (np.s_[40:60, 60:66], np.s_[60:62, 48:66]):
            with self.subTest(place=place):
                self.assertFalse(self.strand(shadow, thing=dark, ground=pale, met=180, place=place).any())

    def test_where_colour_cannot_tell_the_matte_decides(self):
        pale = (220, 215, 200)
        for name, colour, scene in (
                ("a noisy ground pixel beside a thing in its colour", (192, 193, 172), {"thing": (200, 195, 165)}),
                ("a strand of a thing in the ground's colour", (200, 195, 165), {"thing": (200, 195, 165)}),
                ("ground beside a thing without a solid pixel", pale, {"ground": pale, "solid": 180, "met": 180}),
                ("a single dark dot", THING, {"place": np.s_[50:51, 61:62]})):
            with self.subTest(name):
                self.assertFalse(self.strand(colour, **scene).any())

    def test_a_point_in_an_open_opening_changes_nothing(self):
        source, alpha = picture()
        alpha[FIRST] = 0
        alpha[40, 50:60] = 5
        alpha[41, 50:60] = 60
        got, (info,) = answer(source, alpha, [{"drop": True, "points": [[55, 50]]}])
        np.testing.assert_array_equal(got, alpha)
        self.assertFalse(info["found"])
        self.assertIn("changed 0 pixels because nothing is left to open there", said([info]))

    def test_a_point_given_twice_counts_once(self):
        source, alpha = picture()
        for box in (None, [45, 35, 80, 65]):
            _, once = pick(source, alpha, [[55, 50]], box)
            _, twice = pick(source, alpha, [[55, 50], [55, 50], [55, 53]], box)
            self.assertEqual(sum(n["pixels"] for n in once), sum(n["pixels"] for n in twice))
            self.assertEqual(2, len(twice))

    def test_a_whole_thing_in_two_colours_is_told_to_be_named(self):
        source = np.full((140, 200, 3), GROUND, np.uint8)
        source[70:110, 80:120], source[70:110, 120:150] = (190, 40, 40), (40, 60, 190)
        alpha = np.zeros((140, 200), np.uint8)
        alpha[70:110, 80:150] = 255
        got, (info,) = answer(source, alpha, [{"drop": True, "box": [75, 65, 155, 115], "points": [[100, 90]]}])
        np.testing.assert_array_equal(got, alpha)
        self.assertIn('{"drop":"gate"', said([info]))
        _, (info,) = answer(source, alpha, [{"drop": True, "points": [[100, 90]]}])
        self.assertIn('{"drop":"gate"', said([info]))

    def test_the_limit_follows_the_size_of_the_thing_and_the_result_names_what_went(self):
        source = np.full((100, 100, 3), GROUND, np.uint8)
        alpha = np.zeros((100, 100), np.uint8)
        source[20:80, 20:80], source[30:60, 30:60], alpha[20:80, 20:80] = THING, (190, 40, 40), 255
        got, (info,) = answer(source, alpha, [{"drop": True, "points": [[45, 45]]}])
        np.testing.assert_array_equal(got, alpha)
        self.assertEqual(900, info["wand"][0]["too_large"])
        source, alpha = picture()
        _, infos = answer(source, alpha, [{"drop": True, "points": [[55, 50], [69, 50]]}])
        self.assertIn("opened 400 pixels in all, 2.9% of the cutout", said(infos))

    def test_a_box_says_when_the_search_ended_before_the_opening(self):
        source = np.full((120, 1500, 3), GROUND, np.uint8)
        alpha = np.zeros(source.shape[:2], np.uint8)
        source[10:110, 10:1490], alpha[10:110, 10:1490] = THING, 255
        source[50:70, 40:1460] = GROUND
        _, (note,) = pick(source, alpha, [[60, 60]], [30, 40, 1470, 80])
        self.assertTrue(note["cut_off"])
        _, (note,) = pick(source, alpha, [[60, 60]], [30, 40, 400, 80])
        self.assertNotIn("cut_off", note)              # it was read as far as the box goes

    def test_a_notch_changes_nothing_past_its_two_pixel_rim(self):
        source, alpha = picture()
        source[60:70, 30:50] = GROUND
        source[58:72, 26] = THING
        alpha[58:72, 26:28] = 5
        got, _ = answer(source, alpha, [{"drop": True, "points": [[40, 65]]}])
        self.assertFalse(got[62:68, 32:48].any())
        far = np.ones(alpha.shape, bool)
        far[58:72, 28:52] = False
        np.testing.assert_array_equal(got[far], alpha[far])


if __name__ == "__main__":
    unittest.main()

"""Answers are applied one after the other: each sees the cutout the one before it left, and is finished."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import cutout_opinion

GROUND, THING = (206, 196, 160), (52, 44, 60)


def picture(size=(100, 100), solid=(slice(10, 90), slice(10, 90)), ground=()):
    """A dark block on pale ground, with patches of the ground in it that are still kept."""
    source, alpha = np.full((*size, 3), GROUND, np.uint8), np.zeros(size, np.uint8)
    source[solid], alpha[solid] = THING, 255
    for place in ground:
        source[place] = GROUND
    return source, alpha


def box(x0, y0, x1, y1):
    """An area over exactly these pixels."""
    return [[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]]


def fitted(items, **kwargs):
    """Stands in for the matte model: known pixels stay, the edge of a wand is 77 and any other edge 210."""
    for item in items:
        with Image.open(item["trimap"]) as im:
            guide = np.asarray(im)
        edge = 77 if "cutout-wand-" in item["trimap"] else 210
        Image.fromarray(np.where(guide == 128, edge, guide).astype(np.uint8)).save(item["out_mask"])


def answer(source, alpha, places, second=None, offered=(), hard=False, matte=fitted, image=None):
    """(alpha, what each answer changed, evidence for the sheet)"""
    from cutout_places import answers, find, ordering

    numbered, named = answers(places)
    looks, changes = {}, []
    image = np.dstack((source, alpha)) if image is None else image
    with tempfile.TemporaryDirectory() as work, patch("layer_matte.vitmatte", side_effect=matte):
        found = find(source, named, out_dir=work, device="cpu")
        out, _, _ = cutout_opinion.repair(image, source, second, list(offered), numbered, named=found, hard=hard,
                                          work_dir=work, order=ordering(places), edit_report=changes, answer_look=looks)
    json.dumps([[info for info, _ in found], changes, looks["rows"]])           # all of it goes into cutout.json
    return out[..., 3], changes, looks


def shown(looks, number, size=(100, 100)):
    """What the two tiles of an answer show, on the whole picture."""
    (left, top), *directions = looks["moved"][number]
    result = []
    for part in directions:
        result.append(np.zeros(size, bool))
        result[-1][top:top + part.shape[0], left:left + part.shape[1]] = part
    return result


class InTurn(unittest.TestCase):
    def test_a_later_refused_wand_takes_nothing_from_an_earlier_drop(self):
        opening, bay = np.s_[30:50, 50:60], np.s_[30:70, 0:50]
        source, alpha = picture(ground=(opening, bay))
        alpha[bay] = 0
        got, changes, _ = answer(source, alpha, [
            {"drop": True, "area": box(50, 30, 60, 50)}, {"keep": True, "area": box(20, 30, 50, 70)},
            {"drop": True, "points": [[55, 40]]}])
        self.assertFalse(got[34:46, 54:57].any())
        self.assertGreater(changes[0]["changed_pixels"], 100)

    def test_the_corners_of_an_area_are_as_soft_as_its_sides(self):
        source, alpha = picture()
        for shape in (box(30, 30, 60, 60), [[45, 25], [65, 45], [45, 65], [25, 45]], [[30, 30], [60, 34], [55, 60], [28, 52]]):
            with self.subTest(shape):
                got, _, _ = answer(source, alpha, [{"drop": True, "area": shape}])
                deep = got == 0
                self.assertGreater(deep.sum(), 200)
                # No line of clear pixels runs out of the clear middle.
                middle = ndi.binary_opening(deep, iterations=2)
                self.assertFalse((deep & ~ndi.binary_dilation(middle, np.ones((3, 3)), iterations=2)).any())
        # Sharp corners, down to 10 degrees, and a star.
        turn = lambda radius, angle, at=(100, 100): [round(at[0] + radius * np.cos(angle)), round(at[1] + radius * np.sin(angle))]
        star = [turn(80 if i % 2 else 25, np.pi * i / 5 + .3) for i in range(10)]
        source, alpha = picture((200, 200), np.s_[5:195, 5:195])
        for shape in (star, *([turn(80, np.pi, (110, 100)), turn(80, half, (30, 100)), turn(80, -half, (30, 100))]
                              for half in np.radians((5, 7.5, 10, 15)))):
            with self.subTest(shape):
                got, _, _ = answer(source, alpha, [{"drop": True, "area": shape}])
                deep = got == 0
                self.assertGreater(deep.sum(), 40)
                middle = ndi.binary_opening(deep, iterations=1)
                self.assertFalse((deep & ~ndi.binary_dilation(middle, np.ones((3, 3)), iterations=3)).any())
        # A needle that is nowhere wide, and a thin arm, are asked for, so they still go to their end.
        got, _, _ = answer(source, alpha, [{"drop": True, "area": [[30, 100], [90, 98], [90, 102]]}])
        self.assertFalse(got[100, 34:84].any())
        source, alpha = picture()
        got, _, _ = answer(source, alpha, [{"drop": True, "area": [[30, 30], [50, 30], [50, 40], [70, 40], [70, 42], [50, 42], [50, 60], [30, 60]]}])
        self.assertFalse(got[41, 52:70].any())

    def test_a_wand_where_an_earlier_drop_was_finds_nothing_left(self):
        opening = np.s_[30:50, 50:60]
        source, alpha = picture(ground=(opening,))
        clean = lambda items, **kw: fitted(items) if "wand" in items[0]["trimap"] else [
            Image.fromarray(np.where(np.asarray(Image.open(i["trimap"])) == 255, 255, 0).astype(np.uint8)).save(i["out_mask"])
            for i in items]
        got, changes, _ = answer(source, alpha, [
            {"drop": True, "area": box(50, 30, 60, 50)}, {"drop": True, "points": [[55, 40]]}], matte=clean)
        self.assertFalse(got[opening].any())
        self.assertGreater(changes[0]["changed_pixels"], 199)
        self.assertEqual((0, "nothing is left to open there"), (changes[1]["changed_pixels"], changes[1]["reason"]))

    def test_a_drop_line_cuts_what_an_earlier_other_brought(self):
        source, alpha = picture(solid=np.s_[10:90, 40:90])
        second = alpha.copy()
        second[45:65, 15:35] = 255
        got, changes, _ = answer(source, alpha, [
            {"other": True, "box": [15, 45, 35, 65]}, {"drop": True, "line": [[18, 55], [28, 55]], "width": 2}], second)
        self.assertEqual(400, changes[0]["changed_pixels"])
        self.assertEqual((0, 255), (got[55, 22], got[48, 22]))

    def test_a_wand_fits_its_edge_also_in_what_an_earlier_other_set(self):
        source, alpha = picture(ground=(np.s_[40:60, 50:60],))
        got, _, _ = answer(source, alpha, [
            {"other": True, "box": [45, 40, 65, 60]}, {"drop": True, "points": [[55, 50]]}], np.full_like(alpha, 255))
        self.assertEqual((0, 77, 77, 255), (got[50, 55], got[39, 55], got[50, 49], got[50, 46]))

    def test_a_later_keep_line_counts_and_shows_what_it_brought_back(self):
        source, alpha = picture(size=(120, 120), solid=np.s_[10:110, 10:110], ground=(np.s_[80:100, 50:70],))
        places = [{"drop": True, "points": [[60, 90]]}, {"keep": True, "line": [[45, 90], [75, 90]], "width": 2}]
        got, changes, looks = answer(source, alpha, places, hard=True)
        self.assertEqual([400, 40], [row["changed_pixels"] for row in changes])
        self.assertEqual(["N1", "N2"], [row["id"] for row in looks["rows"]])
        self.assertEqual([400, 0, 0, 40], [int(m.sum()) for i in (0, 1) for m in shown(looks, i, (120, 120))])
        # The fitted edge of the line takes solid paint outside the opening away and brings some back in it.
        _, _, looks = answer(source, alpha, places)
        away, came = shown(looks, 1, (120, 120))
        self.assertTrue(away[87:93, 46:48].any() and came[88:92, 55:65].all())

    def test_each_tile_shows_the_whole_change_of_its_own_answer(self):
        source, alpha = picture()
        second = np.zeros_like(alpha)
        spot = {"drop": True, "area": box(30, 30, 50, 40)}
        _, changes, looks = answer(source, alpha, [spot, {"other": True, "box": [30, 30, 50, 40]}], second, hard=True)
        self.assertEqual([200, 0], [row["changed_pixels"] for row in changes])
        self.assertEqual("the cutout already had the requested alpha", changes[1]["reason"])
        self.assertEqual((1, 200), (len(looks["moved"]), int(shown(looks, 0)[0].sum())))
        _, _, looks = answer(source, alpha, [spot, {"drop": True, "area": box(40, 30, 60, 40)}], hard=True)
        self.assertEqual([200, 100], [int(shown(looks, i)[0].sum()) for i in (0, 1)])

    def test_a_strand_a_wand_brings_back_is_shown_as_come_in(self):
        source, alpha = picture(ground=(np.s_[40:60, 50:60],))
        source[40:60, 61] = THING                                # cut away between two parts of the opening
        source[40:60, 62:64] = GROUND
        alpha[40:60, 60:64] = 0
        _, _, looks = answer(source, alpha, [{"drop": True, "points": [[55, 50]]}])
        away, came = shown(looks, 0)
        self.assertTrue(away[42:58, 52:58].all())
        self.assertTrue(came[42:58, 61].any())
        self.assertFalse((away & came).any())

    def test_a_numbered_keep_brings_its_place_back_with_its_edge(self):
        source, alpha = picture()
        alpha[40:44, 40:60] = 90
        place = np.zeros(alpha.shape, bool)
        place[40:50, 40:60] = True
        thing = lambda items, **kw: [Image.fromarray(np.where(np.asarray(Image.open(i["trimap"])) == 128, soft, np.asarray(
            Image.open(i["trimap"]))).astype(np.uint8)).save(i["out_mask"]) for i in items]
        soft = 255
        offer = {"id": "P1", "kind": "opening", "mask": place}
        got, changes, _ = answer(source, alpha, [{"drop": True, "area": box(30, 30, 70, 60)}, {"P1": "keep"}],
                                 offered=[offer], matte=thing)
        np.testing.assert_array_equal(got[place], alpha[place])  # as it was when it was shown
        self.assertEqual((255, 0), (got[51, 50], got[55, 50]))
        self.assertGreaterEqual(changes[1]["changed_pixels"], 200)

    def test_the_crop_around_an_answer_does_not_change_the_result(self):
        source, alpha = picture((900, 920), np.s_[10:890, 10:900], (np.s_[200:220, 200:210], np.s_[120:125, 90:120]))
        source = np.clip(source + np.random.default_rng(4).integers(-3, 4, source.shape), 0, 255).astype(np.uint8)
        places = [{"drop": True, "points": [[205, 210]]}, {"drop": True, "area": box(90, 118, 120, 127)},
                  {"keep": True, "line": [[195, 205], [215, 205]], "width": 2}]
        around = cutout_opinion._around
        crops = []

        def whole(mask, margin):
            crops.append(margin)
            return around(mask, margin if margin == cutout_opinion.ROOM else 2000)

        got, _, _ = answer(source, alpha, places)
        with patch("cutout_opinion._around", side_effect=whole):
            same, _, _ = answer(source, alpha, places)
        self.assertGreater(max(crops), cutout_opinion.ROOM)
        np.testing.assert_array_equal(got, same)


class Sheet(unittest.TestCase):
    def test_a_very_large_answer_is_one_tile_that_says_its_scale(self):
        from cutout import _moved_tile

        source = np.random.default_rng(1).integers(0, 255, (2100, 2100, 3), np.uint8)
        moved = np.zeros((2100, 2100), bool)
        moved[50:2050, 50:2050] = True
        words, tile, _ = _moved_tile(source, (0, 0), moved, "Taken away")
        self.assertEqual("Taken away at 44,44 | 60%", words)
        self.assertLessEqual(max(tile.size), 1800)


class Questions(unittest.TestCase):
    def boxes(self, source, alpha):
        from cutout_questions import openings

        return [tuple(o["box"]) for o in openings(source, alpha, None)]

    def test_the_colour_of_the_thing_is_no_question_at_any_size(self):
        for n in (40, 200):
            with self.subTest(size=n):
                source, alpha = np.full((n + 80, n + 80, 3), GROUND, np.uint8), np.zeros((n + 80, n + 80), np.uint8)
                alpha[40:40 + n, 40:40 + n] = 255              # a pale thing
                source[52:63, 52:62] = THING                   # a dark ring in it
                source[55:60, 55:59] = GROUND                  # and what the ring encloses
                self.assertEqual([], self.boxes(source, alpha))

    def test_a_small_highlight_far_away_does_not_hide_an_opening(self):
        source, alpha = picture((2100, 2100), np.s_[50:2050, 50:2050], (np.s_[65:75, 65:75], np.s_[1000:1100, 1000:1100]))
        self.assertIn((65, 65, 75, 75), self.boxes(source, alpha))


class StayingMatte(unittest.TestCase):
    def test_one_worker_answers_every_question_of_a_list(self):
        import layer_matte
        import segment
        import worker_run

        starts, seen, sizes = [], [], []

        def worker(command, *args, **kwargs):
            starts.append(command)
            sizes.append(json.loads(Path(command[-1]).read_text()).get("pixels"))
            for item in layer_matte._questions(json.loads(Path(command[-1]).read_text())):
                seen.append(item["input"])
                Path(item["out_mask"]).touch()

        with tempfile.TemporaryDirectory() as work, patch.object(worker_run, "run", side_effect=worker), \
                patch.object(segment, "find_model_dir", return_value=Path(work)):
            jobs = [[{"input": f"{work}/{i}", "trimap": f"{work}/t", "out_mask": f"{work}/m{i}"}] for i in range(3)]
            with layer_matte.vitmatte_stays(12_000_000):
                for job in jobs:
                    layer_matte.vitmatte(job)
                    self.assertTrue(Path(job[0]["out_mask"]).exists())
            self.assertEqual((1, 3), (len(starts), len(seen)))
            self.assertEqual([12_000_000], sizes)       # memory for the largest crop, not for the first
            layer_matte.vitmatte(jobs[0])
            self.assertEqual(2, len(starts))
            with layer_matte.vitmatte_stays(), layer_matte.vitmatte_stays(5):
                layer_matte.vitmatte(jobs[0])
                with layer_matte.vitmatte_stays():
                    layer_matte.vitmatte(jobs[1])
                layer_matte.vitmatte(jobs[2])
            self.assertEqual((3, 5), (len(starts), sizes[-1]))      # a block inside another asks the same worker
            with patch.object(layer_matte, "STAY_SECONDS", 0), layer_matte.vitmatte_stays():
                for job in jobs:
                    layer_matte.vitmatte(job)          # a worker that ended meanwhile is started again
            self.assertEqual(10, len(seen))

    def test_the_memory_hint_counts_wands(self):
        import layer_matte

        source, alpha = picture((1200, 1200), np.s_[50:1150, 50:1150], (np.s_[600:620, 600:620], np.s_[100:103, 100:103]))
        stays, asked = layer_matte.vitmatte_stays, []
        drop = {"drop": True, "area": box(100, 100, 103, 103)}
        for wand, least in (({"drop": True, "points": [[610, 610]], "box": [300, 300, 900, 900]}, 600 * 600),
                            ({"drop": True, "points": [[610, 610]]}, alpha.size)):
            with self.subTest(wand=wand), patch("layer_matte.vitmatte_stays", side_effect=lambda pixels=0: (asked.append(pixels), stays(pixels))[1]):
                answer(source, alpha, [drop, wand])
            self.assertGreaterEqual(asked[-1], least)

    def test_a_narrow_drop_area_says_what_it_left_and_names_the_line(self):
        import cutout

        source, alpha = picture()
        alpha[10:90, 88:90] = 120
        for wide, told in ((6, True), (40, False)):
            place = {"drop": True, "area": box(90 - wide, 10, 90, 90)}
            from cutout_places import find

            with self.subTest(wide=wide), tempfile.TemporaryDirectory() as work, patch("layer_matte.vitmatte", side_effect=fitted):
                found = find(source, [place], out_dir=work, device="cpu")
                out, *_ = cutout_opinion.repair(np.dstack((source, alpha)), source, None, [], {}, named=found, work_dir=work,
                                                edit_report=(changes := []))
                left = int(np.count_nonzero(out[10:90, 90 - wide:90, 3]))
                self.assertGreater(left, 0)
                self.assertEqual(left if told else None, found[0][0].get("left_pixels"))
                Path(work, "cutout.json").write_text(json.dumps({"named_places": [found[0][0]], "place_changes": changes}))
                notes = " ".join(cutout.warnings(work))
            self.assertEqual(told, f"{left} pixels of this narrow area" in notes and "drop line" in notes)

    def test_a_soft_edge_beside_an_answer_is_unknown_to_the_matte_and_stays(self):
        source, alpha = np.full((100, 120, 3), 90, np.uint8), np.zeros((100, 120), np.uint8)
        alpha[:, 40:] = 255
        alpha[:, 30:35], alpha[:, 35:40] = 100, 160
        image, guides = np.dstack((source, alpha)), []

        def fit(items, **kwargs):
            for item in items:
                guides.append(np.asarray(Image.open(item["trimap"])))
                Image.fromarray(guides[-1]).save(item["out_mask"])

        area = np.zeros(alpha.shape, bool)
        area[30:60, 50:60] = True
        info = {"drop": True, "area": [[50, 30], [60, 30], [60, 60], [50, 60]], "found": True, "found_pixels": 300}
        with tempfile.TemporaryDirectory() as work, patch("layer_matte.vitmatte", side_effect=fit):
            out, _, _ = cutout_opinion.repair(image, source, None, [], {}, named=[(info, area)], work_dir=work)
        self.assertEqual((0, 128, 128, 255), tuple(guides[0][45, [20, 32, 37, 44]]))
        self.assertEqual((0, 100, 160, 255), tuple(out[45, [20, 32, 37, 44], 3]))

    def test_a_worker_that_fails_fails_its_caller(self):
        import layer_matte
        import segment
        import worker_run

        with tempfile.TemporaryDirectory() as work, patch.object(worker_run, "run", side_effect=RuntimeError("no card")), \
                patch.object(segment, "find_model_dir", return_value=Path(work)), \
                self.assertRaisesRegex(RuntimeError, "no card"), layer_matte.vitmatte_stays():
            layer_matte.vitmatte([{"input": "a", "trimap": "b", "out_mask": f"{work}/c"}])


if __name__ == "__main__":
    unittest.main()

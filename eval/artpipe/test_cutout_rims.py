"""`despill: "rims"` fits opacity and colour together at the rim and on thin parts of a finished cutout."""
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import cutout as cutout_module
import cutout_opinion
import layer_matte
from cutout_colour import hard_rims, rim_parts, rims


def scene(thing, ground):
    """(source, true opacity, cutout) of a block and a thin slanted bar. The cutout keeps the mixed rim as solid."""
    big = np.zeros((960, 1280), np.uint8)
    cv2.rectangle(big, (100, 300), (500, 800), 255, -1)
    cv2.line(big, (560, 120), (1160, 840), 255, 32)
    true = cv2.resize(big, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    source = np.rint(true[..., None] * thing + (1 - true[..., None]) * np.array(ground)).astype(np.uint8)
    cutout = np.dstack((source, np.where(true > .1, 255, 0).astype(np.uint8)))
    cutout[cutout[..., 3] == 0] = 0
    return source, true, cutout


@contextmanager
def network(answer, ground=(0, 0, 0)):
    """Stands in for the matte model, one opacity for every unknown pixel or a picture of it, and for PyMatting."""
    def solve(items, **kwargs):
        for item in items:
            guide = np.asarray(Image.open(item["trimap"]))
            Image.fromarray(np.where(guide == 128, answer, guide).astype(np.uint8)).save(item["out_mask"])

    def estimate(rgb, alpha):
        return (rgb - (1 - alpha[..., None]) * np.array(ground) / 255) / np.maximum(alpha[..., None], .02)

    with patch("layer_matte.vitmatte", side_effect=solve), \
            patch("cutout.matting_library", return_value=SimpleNamespace(estimate_foreground_ml=estimate)):
        yield


def fault(rgba, thing, true, colour):
    """Mean colour error of the cutout on a new ground, over the pixels that are a mix."""
    share = rgba[..., 3:] / 255
    seen = rgba[..., :3] * share + (1 - share) * np.array(colour)
    wanted = true[..., None] * thing + (1 - true[..., None]) * np.array(colour)
    return np.abs(seen - wanted)[(true > .02) & (true < .98)].mean()


PAIRS = [((150, 150, 160), (240, 200, 30)), ((70, 45, 35), (60, 160, 220)), ((235, 225, 205), (40, 110, 50))]


class RimsTests(unittest.TestCase):
    def test_the_ground_leaves_rims_and_thin_parts(self):
        for thing, ground in PAIRS:
            source, true, cutout = scene(thing, ground)
            with network(np.rint(true * 255), ground):
                out = rims(source, cutout)
            self.assertTrue((out[..., 3] <= cutout[..., 3]).all())
            for colour in ((30, 30, 30), (236, 232, 220), (255, 0, 255)):
                with self.subTest(thing=thing, colour=colour):
                    self.assertLess(fault(out, thing, true, colour), .4 * fault(cutout, thing, true, colour))
            sure = rim_parts(cutout[..., 3])[1]
            np.testing.assert_array_equal(out[sure], cutout[sure])

    def test_a_thin_part_in_its_own_colour_stays_when_the_network_loses_it(self):
        for thing, ground in PAIRS:
            source, true, cutout = scene(thing, ground)
            with network(0):
                out = rims(source, cutout)
            with self.subTest(thing=thing):
                self.assertGreater(out[..., 3][true == 1].min(), 235)
                self.assertLess(np.abs(out[..., 3] / 255 - true)[true > .1].mean(), .05)

    def test_a_ground_like_the_thing_and_hidden_source_colour_change_nothing(self):
        source, _, cutout = scene((120, 120, 120), (135, 135, 135))
        with network(0):
            np.testing.assert_array_equal(rims(source, cutout), cutout)
        source, _, cutout = scene(*PAIRS[0])
        hidden = np.dstack((source, np.where(cutout[..., 3] > 0, 255, 0).astype(np.uint8)))
        with network(0):
            np.testing.assert_array_equal(rims(hidden, cutout), cutout)

    def test_a_colour_that_no_mix_explains_keeps_its_opacity(self):
        thing, ground = PAIRS[0]
        source, true, cutout = scene(thing, ground)
        spot = np.zeros(true.shape, bool)
        spot[60:64, 12:15] = True                    # a red mark at the left edge of the block
        source[spot], cutout[spot] = (200, 20, 20), (200, 20, 20, 255)
        with network(0, ground):
            out = rims(source, cutout)
        self.assertTrue((out[spot][:, 3] == 255).all())

    def test_paint_the_source_does_not_have_stays_with_its_surroundings(self):
        thing, ground = PAIRS[0]
        source, true, cutout = scene(thing, ground)
        cutout[50:70, 12:18] = (*thing, 255)         # painted in over the mixed rim
        source[50:70, 12:18] = ground
        with network(0, ground):
            out = rims(source, cutout)
        np.testing.assert_array_equal(out[50:70, 12:18], cutout[50:70, 12:18])

    def test_it_follows_the_places_and_is_counted(self):
        thing, ground = PAIRS[1]
        source, true, cutout = scene(thing, ground)
        note, box = {}, np.zeros(true.shape, bool)
        box[60:, 60:] = True
        offer = {"id": "P1", "mask": box & (cutout[..., 3] > 0), "box": [60, 60, 160, 120], "pixels": 1,
                 "kind": "detached piece"}
        with network(np.rint(true * 255), ground):
            out, _, applied = cutout_opinion.repair(cutout, source, None, [offer], {"P1": "drop"}, despill="rims",
                                                    colour_report=note)
        self.assertEqual({"drop": ["P1"]}, applied)
        self.assertFalse(out[70:, 70:, 3].any())
        self.assertGreater(note["rims_thinned_pixels"], 100)
        self.assertTrue(((out[..., 3] > 0) & (out[..., 3] < 255))[:50, 60:].any())

    def test_the_step_runs_on_a_saved_cutout_with_its_source(self):
        from capabilities.cutout import run

        thing, ground = PAIRS[2]
        source, true, cutout = scene(thing, ground)
        with tempfile.TemporaryDirectory() as work, network(np.rint(true * 255), ground):
            root = Path(work)
            (root / "out").mkdir()
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(cutout).save(root / "cutout.png")
            step = {"engine": "alpha", "input": "cutout.png", "opinion_source": "source.png", "despill": "rims"}
            made = np.asarray(Image.open(run.run(step, root / "out", root.joinpath, None)))
            np.testing.assert_array_equal(made, rims(np.dstack((source, np.full(true.shape, 255, np.uint8))), cutout))
            with self.assertRaisesRegex(ValueError, "opinion_source"):
                run.run({**step, "opinion_source": None}, root / "out", root.joinpath, None)

    def outlined(self):
        """A bright body with a dark outline before dark ground: rims takes the outline for ground."""
        body = np.zeros((120, 160), np.uint8)
        cv2.rectangle(body, (30, 30), (120, 90), 255, -1)
        core = cv2.erode(body, np.ones((7, 7), np.uint8))
        source = np.full((120, 160, 3), 38, np.uint8)
        source[body > 0], source[core > 0] = 28, 180
        cutout = np.dstack((source, body))
        cutout[body == 0] = 0
        return source, body > 0, cutout

    def test_at_the_same_opacity_only_a_mix_with_the_ground_gets_a_new_colour(self):
        def veil(colour):
            """A dark dress with a half open veil of this colour beside it, before green ground."""
            alpha = np.zeros((120, 160), np.uint8)
            alpha[30:90, 30:70], alpha[30:90, 70:130] = 255, 120
            source = np.full((120, 160, 3), (60, 150, 60), np.uint8) + np.random.default_rng(0).integers(0, 4, (120, 160, 3), np.uint8)
            source[30:90, 30:70] = 30, 28, 34
            source[30:90, 70:130] = np.rint(.47 * np.array(colour) + .53 * source[30:90, 70:130])
            return source, np.dstack((source * (alpha > 0)[..., None], alpha))

        soft = np.s_[30:90, 74:130]
        for colour, kept in (((240, 240, 240), True), ((30, 28, 34), False)):
            source, cutout = veil(colour)
            with self.subTest(colour=colour), network(255, (60, 150, 60)):
                out = rims(source, cutout)
                np.testing.assert_array_equal(out[..., 3], cutout[..., 3])
                self.assertEqual(kept, np.array_equal(out[soft], cutout[soft]))
                asked = rims(source, cutout, named=np.ones(cutout.shape[:2], bool))
                self.assertFalse(np.array_equal(asked[soft], cutout[soft]))         # the caller has looked there

    def test_boxes_say_where_it_works_and_where_not(self):
        thing, ground = PAIRS[1]
        source, true, cutout = scene(thing, ground)
        left, answer = np.s_[:, :70], np.rint(true * 255)
        box = [0, 0, 70, 120]
        for despill, place, inside in (("rims", {"despill": False, "box": box}, False), (True, {"despill": "rims", "box": box}, True)):
            info, mask = {**place, "id": "N1"}, np.zeros(true.shape, bool)
            mask[left] = True
            changes = []
            with self.subTest(place=place), network(answer, ground):
                out, *_ = cutout_opinion.repair(cutout, source, None, [], {}, named=[(info, mask)], despill=despill, edit_report=changes)
                moved = (out != cutout).any(axis=2)
                self.assertEqual((inside, not inside), (moved[left].any(), moved[:, 70:].any()))
                self.assertEqual(int(moved[left].sum()), info["changed_pixels"])
                self.assertEqual([int(moved[left].sum())] if inside else [], [row["changed_pixels"] for row in changes])

    def test_of_two_boxes_that_overlap_the_later_wins(self):
        thing, ground = PAIRS[1]
        source, true, cutout = scene(thing, ground)
        rows = {}
        for works, box in ((False, (0, 80)), (True, (40, 160))):
            mask = np.zeros(true.shape, bool)
            mask[:, slice(*box)] = True
            rows[works] = ({"despill": "rims" if works else False, "box": [box[0], 0, box[1], 120]}, mask)
        for order, moves in (((False, True), True), ((True, False), False)):
            with self.subTest(order=order), network(np.rint(true * 255), ground):
                out, *_ = cutout_opinion.repair(cutout, source, None, [], {}, named=[({**rows[k][0]}, rows[k][1]) for k in order])
                changed = (out != cutout).any(axis=2)
                self.assertEqual((False, moves, True), tuple(bool(changed[:, a:b].any()) for a, b in ((0, 40), (40, 80), (80, 160))))

    def test_a_line_beside_the_cut_is_not_taken_for_ground(self):
        """The cut runs along the middle of a dark line between a grey thing and a ground of nearly the same grey."""
        rng = np.random.default_rng(4)
        source = (rng.integers(0, 6, (120, 160, 3)) + np.array((112, 104, 100))).astype(np.uint8)
        depth = np.arange(120)[:, None] - 60 - np.arange(160) * .2
        source[(depth > -2) & (depth < 4)] = (12, 10, 9)
        source[depth >= 4] -= 12
        cutout = np.dstack((source, np.where(depth < 1, 255, 0).astype(np.uint8)))
        cutout[depth >= 1] = 0
        with network(0, (12, 10, 9)):
            np.testing.assert_array_equal(rims(source, cutout), cutout)
            source[depth >= 4] = (12, 10, 9)                # now all the ground is dark, and the dark rim is ground
            self.assertGreater(np.count_nonzero(rims(source, cutout)[..., 3] < cutout[..., 3]), 200)

    def test_a_solid_stretch_it_takes_has_a_number_and_comes_back_exactly(self):
        from capabilities.cutout import run

        source, body, cutout = self.outlined()
        cutout[60, 30:34, 3] = 200
        with tempfile.TemporaryDirectory() as work, network(0, (38, 38, 38)):
            root = Path(work)
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(cutout).save(root / "cutout.png")
            step = {"engine": "alpha", "input": "cutout.png", "opinion_source": "source.png", "despill": "rims"}
            for name in ("one", "two"):
                (root / name).mkdir()
            first = np.asarray(Image.open(run.run(step, root / "one", root.joinpath, None)))
            note = json.loads((root / "one/cutout.json").read_text())
            taken = [o for o in note["offers"] if o["kind"] == cutout_opinion.TAKEN]
            self.assertFalse(first[31, 40:100, 3].any())
            self.assertTrue(taken and note["rims_taken"])
            self.assertTrue(any(taken[0]["id"] in line and "keep" in line for line in cutout_module.warnings(root / "one")))
            keep = {"engine": "alpha", "input": "one/pass-01.png", "places": {o["id"]: "keep" for o in taken}}
            back = np.asarray(Image.open(run.run(keep, root / "two", root.joinpath, None)))
            np.testing.assert_array_equal(back, cutout)

    def test_a_second_pass_changes_nothing_and_says_so(self):
        from capabilities.cutout import run

        thing, ground = PAIRS[0]
        source, true, cutout = scene(thing, ground)
        kept = cv2.dilate((true > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0      # a line of bare ground, which goes
        cutout = np.dstack((source * kept[..., None], kept.astype(np.uint8) * 255))
        with tempfile.TemporaryDirectory() as work, network(np.rint(true * 200), ground):
            root = Path(work)
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(cutout).save(root / "one.png")
            made, incoming = [], "one.png"
            for name in ("a", "b"):
                (root / name).mkdir()
                step = {"engine": "alpha", "input": incoming, "opinion_source": "source.png", "despill": "rims"}
                made.append(np.asarray(Image.open(run.run(step, root / name, root.joinpath, None))))
                incoming = f"{name}/pass-01.png"
            np.testing.assert_array_equal(*made)
            self.assertTrue(json.loads((root / "b/cutout.json").read_text())["rims_done_already"])
            self.assertTrue(any("already" in line for line in cutout_module.warnings(root / "b")))

    BANDS = {"shadow": ((180, 50, 45), (58, 52, 48), (205, 200, 190)), "blurred ground": ((60, 90, 170), (190, 150, 60), (60, 130, 60)),
             "glow": ((120, 40, 50), (250, 235, 160), (45, 45, 70)), "neighbour": ((190, 170, 140), (40, 70, 150), (120, 160, 110))}

    def banded(self, colours, rim=(.45, .45), extra=0):
        """(source, opacity, cutout) of a block with a soft rim before a 6 px band of another colour than the ground."""
        thing, band, ground = (np.array(colour, float) for colour in colours)
        core = np.zeros((128, 128), np.uint8)
        core[34:94, 34:94] = 1
        away = cv2.distanceTransform(1 - core, cv2.DIST_C, 3)
        true = core.astype(float)
        for i, share in enumerate(rim, 1):
            true[np.round(away) == i] = share
        behind = np.where((away <= len(rim) + 6)[..., None], band, ground)
        source = true[..., None] * thing + (1 - true[..., None]) * behind
        source = (source + np.random.default_rng(0).normal(0, 3, source.shape)).clip(0, 255).astype(np.uint8)
        cutout = np.dstack((source, np.where(away <= len(rim) + extra, 255, 0).astype(np.uint8)))
        cutout[cutout[..., 3] == 0] = 0
        return source, true, cutout

    def test_a_rim_that_is_a_mix_with_a_band_beside_it_is_fitted(self):
        for name, colours in self.BANDS.items():
            for rim in ((.45, .45), (.8, .5, .2)):
                source, true, cutout = self.banded(colours, rim)
                with self.subTest(name, rim=rim), network(np.rint(true * 255), colours[1]):
                    out = rims(source, cutout)[..., 3]
                    for share in rim:
                        self.assertLess(abs(np.median(out[true == share]) - share * 255), 4)

    def test_an_unmixed_line_the_thing_does_not_have_stays_with_a_number(self):
        for name, colours in self.BANDS.items():
            source, true, cutout = self.banded(colours, extra=2)
            with self.subTest(name), tempfile.TemporaryDirectory() as work, network(np.rint(true * 255), colours[1]):
                root = Path(work)
                Image.fromarray(source).save(root / "source.png")
                Image.fromarray(cutout).save(root / "cutout.png")
                out, note = self.ran(root, "one", {"input": "cutout.png", "despill": "rims"})
                left = [o["id"] for o in note["offers"] if o["kind"] == cutout_opinion.UNCLEAR]
                self.assertTrue(left and note["rims_unclear"])
                self.assertTrue(any(line.startswith(f"Rims left {left[0]}") for line in cutout_module.warnings(root / "one")))
                line = (true == 0) & (cutout[..., 3] > 0)
                self.assertGreater((out[..., 3][line] == 255).mean(), .9)
                gone, _ = self.ran(root, "two", {"input": "one/pass-01.png", "places": {oid: "drop" for oid in left}})
                self.assertLess((gone[..., 3][line] > 12).mean(), .1)

    def ran(self, root, name, step):
        from capabilities.cutout import run

        (root / name).mkdir()
        made = run.run({"engine": "alpha", "opinion_source": "source.png", **step}, root / name, root.joinpath, None)
        return np.asarray(Image.open(made)), json.loads((root / name / "cutout.json").read_text())

    def test_what_is_done_belongs_to_this_edge_and_this_cutout(self):
        from capabilities.transform import run as transform_run

        thing, ground = PAIRS[0]
        source, true, cutout = scene(thing, ground)
        source[34:47, 14:60] = ground                       # bare ground, which only a new edge brings to the rim
        cutout[..., :3][cutout[..., 3] > 0] = source[cutout[..., 3] > 0]
        with tempfile.TemporaryDirectory() as work, network(0, ground):
            root = Path(work)
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(cutout).save(root / "cutout.png")
            done, _ = self.ran(root, "one", {"input": "cutout.png", "despill": "rims"})
            cut, _ = self.ran(root, "two", {"input": "one/pass-01.png", "places": [{"drop": True, "box": [5, 30, 70, 44], "box_mode": "box"}]})
            again, note = self.ran(root, "three", {"input": "two/pass-01.png", "despill": "rims"})
            self.assertTrue(cut[45:47, 20:50, 3].all())
            self.assertFalse(again[45:47, 20:50, 3].any())
            self.assertNotIn("rims_done_already", note)
            np.testing.assert_array_equal(again[70:], done[70:])        # far from the new edge it stays done
            # Another layer of the same size beside the mark.
            moved = np.roll(cutout, 12, axis=1)
            Image.fromarray(moved).save(root / "one/other.png")
            Image.fromarray(np.roll(source, 12, axis=1)).save(root / "source.png")
            other, note = self.ran(root, "four", {"input": "one/other.png", "despill": "rims"})
            self.assertGreater(np.count_nonzero(other[..., 3] < moved[..., 3]), 200)
            self.assertNotIn("rims_done_already", note)
            # Twice the size: the work is still done.
            for size in (320, 200):
                (root / f"scaled{size}").mkdir()
                ops = [{"op": "scale", "size": [size, size * 3 // 4]}]
                transform_run.run({"input": "one/pass-01.png", "ops": ops}, root / f"scaled{size}", root.joinpath, None)
                Image.fromarray(source).resize((size, size * 3 // 4)).save(root / "source.png")
                same, note = self.ran(root, f"after{size}", {"input": f"scaled{size}/transformed.png", "despill": "rims"})
                np.testing.assert_array_equal(np.asarray(Image.open(root / f"scaled{size}/transformed.png"))[..., 3], same[..., 3])
                self.assertTrue(note["rims_done_already"])

    def test_what_other_brought_in_is_not_done_yet(self):
        thing, ground = PAIRS[0]
        source, true, _ = scene(thing, ground)
        kept = cv2.dilate((true > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        cutout = np.dstack((source * kept[..., None], kept.astype(np.uint8) * 255))
        rim = kept & (true == 0)                            # a line of bare ground
        with tempfile.TemporaryDirectory() as work, network(np.rint(true * 200), ground):
            root = Path(work)
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(cutout).save(root / "cutout.png")
            Image.fromarray(cutout).save(root / "matte.png")
            done, _ = self.ran(root, "one", {"input": "cutout.png", "despill": "rims"})
            self.assertLess((done[rim, 3] > 12).mean(), .02)
            whole = {"box": [0, 0, *cutout.shape[1::-1]], "box_mode": "box"}
            other, rims_too = {"other": True, **whole}, {"despill": "rims", **whole}
            back, _ = self.ran(root, "two", {"input": "one/pass-01.png", "second_opinion": "matte.png", "places": [other]})
            self.assertTrue(back[rim, 3].all())
            for name, step in (("later", {"input": "two/pass-01.png", "despill": "rims"}),
                               ("same", {"input": "one/pass-01.png", "second_opinion": "matte.png", "places": [other, rims_too]})):
                with self.subTest(name):
                    out, note = self.ran(root, name, step)
                    self.assertLess((out[rim, 3] > 12).mean(), .02)
                    self.assertNotIn("rims_done_already", note)
            # The same opacity with new colour is new too, also when rims ran in that step and left it.
            Image.fromarray(255 - source).save(root / "source.png")
            Image.fromarray(done).save(root / "matte.png")
            self.ran(root, "three", {"input": "one/pass-01.png", "second_opinion": "matte.png", "places": [other], "despill": "rims"})
            _, note = self.ran(root, "four", {"input": "three/pass-01.png", "despill": "rims"})
            self.assertNotIn("rims_done_already", note)

    def test_keep_leaves_what_a_later_answer_did_and_a_moved_edge_loses_its_number(self):
        source, body, cutout = self.outlined()
        box = {"drop": True, "box": [20, 20, 75, 45], "box_mode": "box"}
        with tempfile.TemporaryDirectory() as work, network(0, (38, 38, 38)):
            root = Path(work)
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(cutout).save(root / "cutout.png")
            first, note = self.ran(root, "one", {"input": "cutout.png", "despill": "rims"})
            taken = [o["id"] for o in note["offers"] if o["kind"] == cutout_opinion.TAKEN]
            both, _ = self.ran(root, "two", {"input": "one/pass-01.png", "places": [box, {taken[0]: "keep"}]})
            dropped, note = self.ran(root, "three", {"input": "one/pass-01.png", "places": [box]})
            changed = (dropped != first).any(axis=2)
            np.testing.assert_array_equal(both[changed], dropped[changed])
            self.assertTrue((both[31, 100:115] == cutout[31, 100:115]).all())
            self.assertFalse([o for o in note["offers"] if o["kind"] == cutout_opinion.TAKEN])

    def test_a_box_left_out_as_asked_gets_no_warning(self):
        thing, ground = PAIRS[1]
        source, true, cutout = scene(thing, ground)
        with tempfile.TemporaryDirectory() as work, network(np.rint(true * 255), ground):
            root = Path(work)
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(cutout).save(root / "cutout.png")
            self.ran(root, "one", {"input": "cutout.png", "despill": "rims", "places": [{"despill": False, "box": [0, 0, 70, 120]}]})
            self.assertFalse([line for line in cutout_module.warnings(root / "one") if "N1" in line])

    def test_what_an_answer_of_the_same_call_has_set_stays_and_one_worker_does_it_all(self):
        thing, ground = PAIRS[0]
        source, true, cutout = scene(thing, ground)
        second = cutout[..., 3].copy()
        second[:, :60][(true > .02)[:, :60]] = 160
        box = np.zeros(true.shape, bool)
        box[:, :60] = True
        line = np.zeros_like(box)
        line[100:103, 120:140] = True
        named = [({"other": True, "box": [0, 0, 60, 120]}, box), ({"drop": True, "line": [[120, 101], [140, 101]], "width": 3}, line)]
        stays, seen = layer_matte.vitmatte_stays, []

        @contextmanager
        def watched(pixels=0):
            with stays(pixels):
                seen.append(pixels)
                yield
                seen.append("closed")

        with network(np.rint(true * 255), ground), patch("layer_matte.vitmatte_stays", watched):
            solve = layer_matte.vitmatte.side_effect
            layer_matte.vitmatte.side_effect = lambda items, **kwargs: (seen.append("asked"), solve(items, **kwargs))
            out, *_ = cutout_opinion.repair(cutout, source, second, [], {}, named=named, despill="rims")
        np.testing.assert_array_equal(out[:, :60, 3], second[:, :60])
        self.assertTrue((out[:, 60:, 3] < cutout[:, 60:, 3]).any())
        self.assertEqual([true.size, "asked", "asked", "closed"], seen)

    def test_one_hidden_pixel_of_the_source_leaves_the_rest_to_rims(self):
        thing, ground = PAIRS[0]
        source, true, cutout = scene(thing, ground)
        source = np.dstack((source, np.full(true.shape, 255, np.uint8)))
        with network(np.rint(true * 255), ground):
            whole = rims(source, cutout)
            source[0, 0] = 0
            np.testing.assert_array_equal(rims(source, cutout), whole)

    def test_a_ground_of_two_colours_is_told_from_the_thing_along_the_whole_rim(self):
        source, true, cutout = scene((40, 30, 30), (240, 240, 240))
        bars = np.zeros(true.shape, bool)
        for at in np.random.default_rng(1).integers(-60, 160, 40):      # dark bars in a white window
            bars |= np.abs(np.arange(160) - at - np.arange(120)[:, None] * .37) < 1
        source[bars & (true == 0)] = (70, 40, 40)
        source = (source + np.random.default_rng(2).integers(0, 5, source.shape)).astype(np.uint8)      # no pixel art
        with network(np.rint(true * 255), (240, 240, 240)):
            out = rims(source, cutout)
        self.assertLess(out[..., 3][(true > .1) & (true < .3)].max(), 150)

    def test_pixel_art_is_refused_with_the_field_to_set(self):
        rng = np.random.default_rng(3)
        cells = np.zeros((40, 40, 3), np.uint8) + np.uint8([230, 230, 210])
        cells[8:32, 8:32] = np.uint8([[180, 40, 40], [40, 60, 150], [30, 30, 30], [220, 170, 40]])[rng.integers(0, 4, (24, 24))]
        source = cells.repeat(4, 0).repeat(4, 1)
        cutout = np.dstack((source, np.zeros((160, 160), np.uint8)))
        cutout[32:128, 32:128, 3] = 255
        with network(0), self.assertRaisesRegex(ValueError, "hard_alpha"):
            rims(source, cutout)

    def test_a_hard_edge_loses_its_pale_cells_and_keeps_the_outline(self):
        white, ink, red = (250, 250, 248), (10, 8, 12), (170, 40, 40)
        cells = np.full((40, 48, 3), white, np.uint8)
        cells[8:32, 10:30] = ink
        cells[9:31, 11:29] = np.uint8([red, (150, 60, 40), (190, 80, 30)])[np.random.default_rng(1).integers(0, 3, (22, 18))]
        cells[20:24, 30:38] = 244, 240, 232                     # a pale sleeve in nearly the colour of the ground, outside the outline
        thing = np.zeros((40, 48), bool)
        thing[8:32, 10:30] = thing[20:24, 30:38] = True
        rim = cv2.dilate(thing.astype(np.uint8), np.ones((3, 3))).astype(bool) & ~thing
        rim[17:27, 30:] = False
        for size, kind in ((6, "a measured grid"), (1, "no grid")):
            with self.subTest(kind):
                paint, kept, true, pale = (part.repeat(6, 0).repeat(6, 1) for part in (cells, thing | rim, thing, rim))
                if size == 1:                                   # cells of uneven width, and a rim of single pixels that mix
                    rows, columns = (np.sort(np.random.default_rng(axis).choice(6 * count, 5 * count, replace=False)) for axis, count in enumerate((40, 48)))
                    paint, true = paint[np.ix_(rows, columns)], true[np.ix_(rows, columns)]
                    pale = cv2.dilate(true.astype(np.uint8), np.ones((3, 3))).astype(bool) & ~true
                    pale[:, true[: true.shape[0] // 3].nonzero()[1].max() + 2:] = False
                    paint = np.where(pale[..., None], 200, paint).astype(np.uint8)
                    kept = true | pale
                    corner = cv2.dilate((true & (paint.min(axis=2) > 225)).astype(np.uint8), np.ones((3, 3))).astype(bool)
                    pale &= ~corner                             # a single pixel where rim, sleeve and outline meet may stay
                out = hard_rims(paint, np.dstack((paint, np.where(kept, 255, 0).astype(np.uint8))))
                self.assertEqual({0, 255}, set(np.unique(out[..., 3])))
                self.assertFalse(out[pale, 3].any())
                self.assertTrue(out[true, 3].all())
                box = np.zeros_like(true)
                box[:, :78] = True
                part = hard_rims(paint, np.dstack((paint, np.where(kept, 255, 0).astype(np.uint8))), region=box)
                self.assertFalse(part[pale & box, 3].any())
                self.assertTrue(part[pale & ~box, 3].all())

    def test_a_box_takes_cells_of_a_hard_edge_whole_or_not_at_all(self):
        white, ink = (250, 250, 248), (10, 8, 12)
        for size, off in ((3, 0), (5, 2), (8, 0)):
            with self.subTest(size=size, off=off):
                cells = np.full((40, 40, 3), white, np.uint8)
                cells[8:32, 8:32] = ink
                cells[9:31, 9:31] = np.uint8([(170, 40, 40), (40, 90, 160), (190, 150, 30)])[np.random.default_rng(1).integers(0, 3, (22, 22))]
                kept = np.zeros((40, 40), np.uint8)
                kept[7:33, 7:33] = 255
                paint, kept = (part.repeat(size, 0).repeat(size, 1)[off:, off:] for part in (cells, kept))
                cutout = np.dstack((paint, kept))
                x = 20 * size - off
                for more in range(size):                        # the side of the box runs through every column of a cell
                    box = np.zeros(kept.shape, bool)
                    box[:, :x + more] = True
                    out, *_ = cutout_opinion.repair(cutout, paint, None, [], {}, hard=True, named=[
                        ({"despill": "rims", "box": [0, 0, x + more, len(paint)]}, box)])
                    gone = (kept > 0) & (out[..., 3] == 0)
                    whole = np.pad(gone, ((off, 0), (off, 0)), mode="edge").reshape(40, size, 40, size).mean((1, 3))
                    self.assertEqual({0, 1}, set(np.unique(whole)))
                    self.assertEqual(3 * more >= size, whole[7, 20] == 1)

    def _six_px_grid_cutout(self):
        white, ink = (250, 250, 248), (10, 8, 12)
        size = 6
        cells = np.full((40, 40, 3), white, np.uint8)
        cells[8:32, 8:32] = ink
        cells[9:31, 9:31] = np.uint8([(170, 40, 40), (40, 90, 160), (190, 150, 30)])[
            np.random.default_rng(1).integers(0, 3, (22, 22))
        ]
        kept = np.zeros((40, 40), np.uint8)
        kept[7:33, 7:33] = 255
        paint, kept = (part.repeat(size, 0).repeat(size, 1) for part in (cells, kept))
        return paint, np.dstack((paint, kept)), 7 * size, 20 * size, size

    def test_full_rims_then_despill_false_over_half_a_cell_keeps_it(self):
        paint, cutout, y0, x0, size = self._six_px_grid_cutout()
        box = np.zeros(paint.shape[:2], bool)
        box[y0:y0 + size, x0 + size // 2:x0 + size] = True
        out, *_ = cutout_opinion.repair(cutout, paint, None, [], {}, hard=True, despill="rims", named=[
            ({"despill": False, "box": [x0 + size // 2, y0, x0 + size, y0 + size]}, box)])
        self.assertTrue((out[y0:y0 + size, x0:x0 + size, 3] == 255).all())

    def test_left_half_rims_then_right_half_despill_false_keeps_the_cell(self):
        paint, cutout, y0, x0, size = self._six_px_grid_cutout()
        left, right = np.zeros(paint.shape[:2], bool), np.zeros(paint.shape[:2], bool)
        left[y0:y0 + size, x0:x0 + size // 2] = True
        right[y0:y0 + size, x0 + size // 2:x0 + size] = True
        out, *_ = cutout_opinion.repair(cutout, paint, None, [], {}, hard=True, despill=False, named=[
            ({"despill": "rims", "box": [x0, y0, x0 + size // 2, y0 + size]}, left),
            ({"despill": False, "box": [x0 + size // 2, y0, x0 + size, y0 + size]}, right)])
        self.assertTrue((out[y0:y0 + size, x0:x0 + size, 3] == 255).all())

    def test_two_rims_boxes_of_a_sixth_each_do_not_take_the_cell(self):
        paint, cutout, y0, x0, size = self._six_px_grid_cutout()
        first, second = np.zeros(paint.shape[:2], bool), np.zeros(paint.shape[:2], bool)
        first[y0:y0 + size, x0:x0 + 1] = True
        second[y0:y0 + size, x0 + size - 1:x0 + size] = True
        out, *_ = cutout_opinion.repair(cutout, paint, None, [], {}, hard=True, despill=False, named=[
            ({"despill": "rims", "box": [x0, y0, x0 + 1, y0 + size]}, first),
            ({"despill": "rims", "box": [x0 + size - 1, y0, x0 + size, y0 + size]}, second)])
        self.assertTrue((out[y0:y0 + size, x0:x0 + size, 3] == 255).all())

    def test_hard_edges_need_no_model(self):
        from capabilities.cutout import plan
        import cutout_places

        step = {"engine": "alpha", "input": "x.png", "hard_alpha": True, "places": [{"despill": "rims", "box": [1, 1, 9, 9]}]}
        plan.validate(step)
        self.assertEqual((False, False), cutout_places.uses_models(step))

    def test_the_plan_names_its_model_and_refuses_what_does_not_fit(self):
        from capabilities.cutout import plan
        import cutout_places

        step = {"engine": "alpha", "input": "x.png", "despill": "rims"}
        plan.validate(step)
        self.assertEqual((False, True), cutout_places.uses_models(step))
        self.assertEqual("vitmatte_base", plan.licence(step)["edge"]["engine"])
        self.assertIn("torch", plan.needs(step)["packages"])
        for wrong in ({"engine": "birefnet"}, {"spill": "#00ff00"},
                      {"places": [{"despill": True, "box": [1, 1, 9, 9]}]},
                      {"despill": "strands", "places": [{"despill": "rims", "box": [1, 1, 9, 9]}]}):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "rims"):
                plan.validate({**step, **wrong})
        local = {"engine": "alpha", "input": "x.png", "places": [{"despill": "rims", "box": [1, 1, 9, 9]}]}
        for right in (local, {**step, "places": [{"despill": False, "box": [1, 1, 9, 9]}]}):
            plan.validate(right)
            self.assertEqual((False, True), cutout_places.uses_models(right))


if __name__ == "__main__":
    unittest.main()

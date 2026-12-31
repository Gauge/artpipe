"""An outline by name and a matte of its surroundings make one cutout: solid where both say so, thin parts kept, neighbours out."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import cutout
import named_cut
from capabilities.cutout import plan as cut_plan
from capabilities.cutout import run as cut_run

H, W = 300, 400


def box(x0, y0, x1, y1):
    mask = np.zeros((H, W), bool)
    mask[y0:y1, x0:x1] = True
    return mask


THING, HAND, ROPE = box(100, 80, 220, 220), box(100, 220, 220, 290), box(220, 100, 280, 102)


def picture(**paint):
    out = np.full((H, W, 3), (40, 90, 200), np.uint8)
    for mask, colour in paint.values():
        out[mask] = colour
    return out


RED = (200, 40, 30)
SCENE = picture(thing=(THING, RED), hand=(HAND, (210, 170, 140)), rope=(ROPE, (20, 20, 20)))


def matte(*masks):
    return np.any(masks, axis=0).astype(np.float32)


class Mend(unittest.TestCase):
    def test_a_hole_the_matte_holds_solid_is_filled_and_an_agreed_outline_stays(self):
        torn = THING & ~box(140, 120, 180, 170)
        want, trimap, places, facts = named_cut.mend(SCENE, torn, matte(THING))
        np.testing.assert_array_equal(want, THING)
        self.assertEqual((trimap[145, 160], trimap[10, 10], facts["filled_px"], places), (255, 0, 40 * 50, []))
        want, _, places, facts = named_cut.mend(SCENE, THING, matte(THING))
        np.testing.assert_array_equal(want, THING)
        self.assertEqual((facts["filled_px"], facts["added_px"], facts["opened_px"], places), (0, 0, 0, []))

    def test_a_thin_part_the_matte_holds_is_added_and_a_loose_one_is_not(self):
        loose = box(20, 20, 60, 22)
        want, trimap, _, _ = named_cut.mend(SCENE, THING, matte(THING, ROPE, loose))
        self.assertTrue(want[ROPE].all())
        self.assertTrue((trimap[ROPE] == 128).all())        # the edge model decides how much of each pixel is rope
        self.assertFalse(want[loose].any() or trimap[loose].any())

    def test_a_neighbour_stays_out_and_is_asked_about(self):
        want, _, places, _ = named_cut.mend(SCENE, THING, matte(THING, HAND))
        self.assertFalse(want[HAND].any())
        (mask, belongs, _), = places
        self.assertFalse(belongs)
        self.assertGreater((mask & HAND).sum(), .9 * HAND.sum())
        want, _, places, _ = named_cut.mend(SCENE, THING, matte(THING, HAND, ROPE), apart=[HAND])
        self.assertEqual((want[HAND].any(), want[ROPE].all(), places), (False, True, []))

    def test_a_bit_the_outline_missed_belongs_and_faint_hatching_does_not(self):
        foot = box(100, 220, 125, 238)
        want, _, places, _ = named_cut.mend(SCENE, THING, matte(THING, foot))
        self.assertTrue(want[foot].mean() > .95)
        self.assertEqual([now for _, now, _ in places], [True])             # it is in, and one answer takes it out
        want, _, places, _ = named_cut.mend(SCENE, THING, matte(THING, foot), agreed=matte(THING))
        self.assertEqual((want[foot][25:].any(), [now for _, now, _ in places]), (False, [False]))   # one model alone: a question
        rays = matte(THING)
        for y in range(90, 210, 8):
            rays[y:y + 2, 220:300] = .3
        want, _, _, _ = named_cut.mend(SCENE, THING, rays)
        self.assertFalse(want[:, 226:].any())

    def test_a_whisker_a_matte_only_hints_at_is_followed_and_a_scratch_of_the_ground_is_not(self):
        line, scene = box(220, 150, 270, 151), SCENE.copy()
        scene[line] = 0
        hint = np.where(line, .06, 0).astype(np.float32)
        want, trimap, _, facts = named_cut.mend(scene, THING, matte(THING), faint=hint)
        self.assertTrue(want[line].all() and (trimap[line][5:] == 128).all())
        self.assertLess(facts["line_px"], 120)
        self.assertFalse(named_cut.mend(scene, THING, matte(THING))[0][:, 225:].any())
        scene[130:172:4, 230:290] = 0                        # the ground is full of the same lines
        self.assertEqual(named_cut.mend(scene, THING, matte(THING), faint=hint)[3]["line_px"], 0)

    def test_a_gap_opens_only_where_the_ground_shows(self):
        gap = box(140, 120, 160, 150)
        ground = SCENE.copy()
        ground[gap] = (40, 90, 200)
        want, trimap, places, facts = named_cut.mend(ground, THING, matte(THING & ~gap))
        self.assertEqual((want[135, 150], trimap[135, 150], places), (False, 0, []))
        self.assertGreater(facts["opened_px"], 400)
        want, _, places, facts = named_cut.mend(SCENE, THING, matte(THING & ~gap))         # the thing's own paint: a question
        self.assertEqual((want[gap].all(), facts["opened_px"], [p[1] for p in places]), (True, 0, [True]))

    def test_a_matte_that_does_not_know_a_thing_takes_nothing_from_it(self):
        cup = box(300, 200, 340, 240)
        want, _, places, facts = named_cut.mend(SCENE, THING | cup, matte(THING), [THING, cup])
        np.testing.assert_array_equal(want, THING | cup)
        self.assertEqual((facts["unruled"], places), (True, []))

    def test_only_a_matte_that_holds_a_thing_counts_and_they_agree_on_the_least(self):
        def model(items, *, engine, **_):
            with Image.open(items[0]["input"]) as crop:
                x0, y0, _, _ = named_cut.box_round(THING)
                Image.fromarray(sees[engine][y0:y0 + crop.height, x0:x0 + crop.width].astype(np.uint8) * 255).save(items[0]["out_mask"])

        room = box(*named_cut.box_round(THING))
        for sees, most, least in (({"ben2": THING, "feynobg": HAND}, THING, THING),
                                  ({"ben2": THING | HAND, "feynobg": THING}, THING | HAND, THING)):
            with tempfile.TemporaryDirectory() as work, mock.patch.object(cutout, "extract_batch", model):
                found, faint, agreed, notes = named_cut.matte_of(SCENE, THING, [THING], work)
            np.testing.assert_array_equal(found, matte(most & room))
            np.testing.assert_array_equal(agreed, matte(least & room))
            np.testing.assert_array_equal(faint, matte((THING | HAND) & room))
            self.assertEqual([n["engine"] for n in notes], ["ben2", "feynobg"])


class Step(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        Image.fromarray(SCENE).save(self.dir / "in.png")

    def cut(self, found, *, edge_devices=None, **fields):
        import layer_matte
        import segment

        step = {"kind": "cutout", "input": str(self.dir / "in.png"), "things": ["crate", "rope"], "without": ["hand"], **fields}
        cutout.choose(step)
        cut_plan.validate(step)
        real, dest = segment.segment_batch, self.dir / "out"
        dest.mkdir(exist_ok=True)

        def finder(image, phrases):
            return [([.9], [found[p]]) if p in found else ([], []) for p in phrases]

        def model(items, **_):
            with Image.open(items[0]["input"]) as crop:
                size = crop.size
            x0, y0, _, _ = named_cut.box_round(found["crate"] | found.get("rope", False))
            held = (THING | HAND | ROPE)[y0:y0 + size[1], x0:x0 + size[0]]
            Image.fromarray(held.astype(np.uint8) * 255).save(items[0]["out_mask"])

        def edge(items, *, device="auto", **_):
            if edge_devices is not None:
                edge_devices.append(device)
            for item in items:
                with Image.open(item["trimap"]) as tri, Image.open(item["input"]) as im:
                    known, paint = np.asarray(tri), np.asarray(im.convert("RGB")).astype(int)
                clear = np.where(known == 128, np.abs(paint - (40, 90, 200)).max(axis=2) > 20, known > 0)
                Image.fromarray(clear.astype(np.uint8) * 255).save(item["out_mask"])

        with (mock.patch.object(segment, "segment_batch", lambda batch, **o: real(batch, predictor=finder, clip_foreground="none", return_metrics=True)),
              mock.patch.object(cutout, "extract_batch", model), mock.patch.object(layer_matte, "vitmatte", edge)):
            path = cut_run.run(step, dest, lambda value: Path(value), None)
        return np.asarray(Image.open(path)), json.loads((dest / "cutout.json").read_text()), dest

    def test_one_step_gives_the_named_things_in_source_paint(self):
        rgba, note, dest = self.cut({"crate": THING & ~box(140, 120, 180, 170), "rope": ROPE & box(220, 0, 260, H), "hand": HAND})
        away = ~box(98, 220, 222, 222)                       # the last pixel beside the hand is the edge model's
        np.testing.assert_array_equal((rgba[..., 3] == 255)[away], (THING | ROPE)[away])
        np.testing.assert_array_equal(rgba[THING | ROPE][:, :3], SCENE[THING | ROPE])
        self.assertEqual([(t["thing"], t["found"], t["belongs"]) for t in note["things"]], [("crate", True, True), ("rope", True, True), ("hand", True, False)])
        self.assertTrue((dest / "places-source.png").is_file())

    def test_a_thing_that_is_missing_stops_the_step_and_a_missing_neighbour_is_said(self):
        with self.assertRaisesRegex(ValueError, "did not find 'rope' of subject; it found 'crate'"):
            self.cut({"crate": THING, "hand": HAND})
        _, note, dest = self.cut({"crate": THING, "rope": ROPE})
        self.assertIn("'hand' was to be left out and was not found", note["warnings"][0])
        self.assertIn(note["warnings"][0], cutout.warnings(dest))

    def test_named_cutout_refines_its_soft_edge_on_the_requested_device(self):
        seen = []
        self.cut({"crate": THING, "rope": ROPE, "hand": HAND}, hard_alpha=False, device="cpu", edge_devices=seen)
        self.assertEqual(seen, ["cpu"])

    def test_named_cutout_rejects_disabled_edge_options_it_cannot_honour(self):
        for key in ("despill", "clean_haze"):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, f"engine=named.*{key}"):
                cut_plan.validate({"input": "x.png", "things": ["crate"], key: False})

    def test_the_plan_says_what_does_not_go_together(self):
        for step, said in (({"engine": "named"}, "needs things"), ({"things": ["a"], "engine": "feynobg"}, "needs engine=named"),
                           ({"things": ["a"], "places": {"P1": "drop"}}, "follow-up engine=alpha"), ({"things": []}, None),
                           ({"things": ["a"], "second_opinion": "auto"}, "second_opinion")):
            with self.subTest(step):
                if said is None:
                    cut_plan.validate({"input": "x.png", **step})
                else:
                    with self.assertRaisesRegex(ValueError, said):
                        cut_plan.validate({"input": "x.png", **step})


if __name__ == "__main__":
    unittest.main()

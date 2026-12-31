"""The fill check and the retry order. No model runs: a fake runner paints what a model would."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_fill  # noqa: E402
import layer_fill_check  # noqa: E402
import layer_fill_model  # noqa: E402
import layer_steps  # noqa: E402
import layerset  # noqa: E402

H, W = 160, 200


def stack():
    """A gently shaded backdrop with a striped red subject in front; both show only where they are visible."""
    yy, xx = np.mgrid[0:H, 0:W]
    back = np.dstack([120 + xx // 5, 150 + yy // 8, np.full((H, W), 170), np.full((H, W), 255)]).astype(np.uint8)
    subject = (yy - 80) ** 2 + (xx - 100) ** 2 < 45 ** 2
    front = np.zeros((H, W, 4), np.uint8)
    front[subject] = (200, 40, 30, 255)
    front[subject & (xx % 12 < 5)] = (40, 10, 90, 255)
    back[subject, :3] = 0
    back[subject, 3] = 0
    ls = layerset.LayerSet(W, H)
    ls.add("back", back, role="background")
    ls.add("subject", front, role="figure")
    return ls, subject


class CheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layers, cls.hole = stack()
        cls.source = cls.layers.composite()
        cls.filled, _ = layer_fill.fill_layers(cls.layers)

    def reasons(self, paint):
        rgba = self.filled.get("back").rgba.copy()
        paint(rgba)
        return layer_fill_check.problems(layer_fill_check.measure(rgba, self.hole, self.source))

    def test_a_smooth_continuation_passes(self):
        self.assertEqual(self.reasons(lambda rgba: None), [])

    def test_the_removed_subject_painted_again_is_a_copy(self):
        def paint(rgba):
            rgba[self.hole, :3] = self.source[self.hole, :3]
        self.assertIn("copy_of_removed", self.reasons(paint))

    def test_a_new_object_is_rejected(self):
        def paint(rgba):
            rgba[50:110, 80:115, :3] = (20, 20, 20)
        why = self.reasons(paint)
        self.assertIn("new_colours", why)
        self.assertIn("new_object_detail", why)

    def test_a_silhouette_in_a_known_colour_is_rejected(self):
        def paint(rgba):
            rgba[self.hole, :3] = rgba[5, 5, :3]
        self.assertIn("silhouette", self.reasons(paint))

    def test_a_found_face_counts_only_inside_a_detailed_fill(self):
        face = np.zeros_like(self.hole)
        face[70:90, 90:110] = True
        self.assertEqual(len(layer_fill_check.found_in({"head": face}, {"head": 0.9}, self.hole, 1.0)), 1)
        self.assertEqual(layer_fill_check.found_in({"head": face}, {"head": 0.9}, self.hole, 0.2), [])
        self.assertEqual(layer_fill_check.found_in({"head": ~self.hole}, {"head": 0.9}, self.hole, 1.0), [])


class KeptTests(unittest.TestCase):
    def test_a_piece_of_the_subject_left_standing_is_refused(self):
        import numpy as np
        import layer_fill_check as check
        noise = np.random.default_rng(3).integers(0, 2, (64, 64)).repeat(5, 0).repeat(5, 1)
        picture = np.full((320, 320, 3), 180, np.uint8)
        subject = np.zeros((320, 320), bool)
        subject[60:280, 60:260] = True
        picture[subject] = np.where(noise[subject][:, None], (200, 40, 40), (120, 10, 10))
        clean = np.full_like(picture, 180)
        berry = clean.copy()                               # the same colours, another pattern: scenery like the subject
        berry[180:260, 80:160] = np.where(noise[:80, 200:280][..., None], (200, 40, 40), (120, 10, 10))
        left = clean.copy()
        left[180:260, 80:160] = picture[180:260, 80:160] // 8 * 7 + 20                       # redrawn a little paler
        self.assertEqual(check.kept(clean, picture, subject), 0.0)
        self.assertLessEqual(check.kept(berry, picture, subject), check.KEPT)
        share = check.kept(left, picture, subject)
        self.assertGreater(share, 0.05)
        self.assertEqual(check.problems({"kept": share}), ["kept_subject"])
        self.assertEqual(check.kept(clean, picture, np.zeros_like(subject)), 0.0)


class CompareTests(unittest.TestCase):
    def test_the_drawing_with_more_in_it_than_its_siblings_loses(self):
        import numpy as np
        import layer_fill_check as check
        subject = np.zeros((320, 320), bool)
        subject[40:280, 40:280] = True
        plain = np.full((320, 320, 3), 180, np.uint8)
        berries = plain.copy()
        berries[100:220:12, 100:220] = berries[100:220, 100:220:12] = (120, 10, 10)
        self.assertGreater(check.points(berries, subject), check.BUSY * check.BUSY_FROM)
        self.assertLess(check.points(plain, subject), check.BUSY_FROM)
        rows = [{"detail": 0.7, "points": n} for n in (414, 22, 30)]
        check.compare(rows)
        self.assertEqual([check.problems(r) for r in rows], [["added_things"], [], []])
        rows = [{"detail": 0.7, "points": 414}, {"detail": 0.1, "points": 5}]      # a smear is no measure
        check.compare(rows)
        self.assertEqual([check.problems(r) for r in rows], [[], []])


class SceneLookTests(unittest.TestCase):
    """Three small black figures on a plain plate: the plate's overall detail is low, their outlines are sharp."""

    def setUp(self):
        import cv2
        self.hole = np.zeros((400, 600), bool)
        self.hole[40:360, 60:540] = True
        self.figures = np.zeros_like(self.hole)
        yy, xx = np.mgrid[0:400, 0:600]
        for x in (200, 260, 330):
            self.figures |= ((yy - 250) / 26) ** 2 + ((xx - x) / 13) ** 2 < 1
        plain = np.full((400, 600, 3), (214, 178, 140), np.uint8)
        plain[::8, :60] = plain[::8, 540:] = 90                # the visible part has texture
        self.source = plain.copy()
        self.sharp = plain.copy()
        self.sharp[self.figures] = 10
        self.smear = plain.copy()
        soft = cv2.GaussianBlur(self.figures.astype(np.float32), (0, 0), 12)[..., None]
        self.smear = np.rint(plain * (1 - 0.3 * soft)).astype(np.uint8)

    def test_small_figures_in_a_plain_plate_are_found(self):
        got = layer_fill_check.scene_found_in({"person": self.figures}, {"person": 0.9}, self.hole, self.sharp)
        self.assertEqual([g["name"] for g in got], ["person"])
        self.assertEqual(layer_fill_check.problems({"found": got}), ["found_person"])

    def test_a_smear_with_a_familiar_outline_is_not(self):
        self.assertEqual(layer_fill_check.scene_found_in({"animal": self.figures}, {"animal": 0.9}, self.hole, self.smear), [])

    def test_an_animal_the_picture_already_had_hides_nothing(self):
        flock = self.figures.copy()
        flock[5:35, 5:595] = True                              # far larger, outside the hole
        got = layer_fill_check.scene_found_in({"animal": flock}, {"animal": 0.9}, self.hole, self.sharp)
        self.assertEqual([g["name"] for g in got], ["animal"])
        only = flock & ~self.figures
        self.assertEqual(layer_fill_check.scene_found_in({"animal": only}, {"animal": 0.9}, self.hole, self.sharp), [])

    def test_a_new_thing_counts_when_it_is_large(self):
        found = lambda m, img: layer_fill_check.scene_found_in({"furniture": m}, {"furniture": 0.9}, self.hole, img)  # noqa: E731
        ys, xs = np.nonzero(self.hole)
        chair, cup = np.zeros_like(self.hole), np.zeros_like(self.hole)
        cy, cx = int(ys.mean()), int(xs.mean())
        chair[cy - 50:cy + 50, cx - 80:cx + 80] = True
        cup[cy - 6:cy + 6, cx - 6:cx + 6] = True
        chair &= self.hole
        drawn = self.source.copy()
        drawn[chair] = 10
        self.assertEqual(layer_fill_check.problems({"found": found(chair, drawn)}), ["found_furniture"])
        self.assertEqual(found(cup, drawn), [])
        named = lambda name, score: layer_fill_check.scene_found_in({name: chair}, {name: score}, self.hole, drawn)  # noqa: E731
        self.assertEqual([g["name"] for g in named("object", 0.2)], ["object"])      # SAM 3 is never sure of an "object"
        self.assertEqual(named("furniture", 0.2), [])
        kept = chair.copy()
        kept[:, cx:] = True                                    # it reaches far out of the hole: it was there before
        self.assertEqual(found(kept, drawn), [])

    def test_a_large_thing_may_run_into_what_stood_beside_the_hole(self):
        hole, thing = np.zeros((300, 300), bool), np.zeros((300, 300), bool)
        hole[50:250, 50:250] = True
        thing[100:200, 120:290] = True                         # three quarters inside
        img = np.where(thing[..., None], 10, 200).repeat(3, 2).astype(np.uint8)
        got = lambda name, score: len(layer_fill_check.scene_found_in({name: thing}, {name: score}, hole, img))  # noqa: E731
        self.assertEqual((got("furniture", 0.9), got("animal", 0.9)), (1, 0))

    def test_a_line_along_the_removed_outline_is_rejected(self):
        from scipy import ndimage
        yy, xx = np.mgrid[0:300, 0:300]
        cover = (yy - 150) ** 2 + (xx - 150) ** 2 < 80 ** 2
        rng = np.random.default_rng(1)
        rough = np.clip(rng.normal(130, 18, (300, 300, 3)), 0, 255).astype(np.uint8)       # texture is no line
        rough[:, :60] = 60                                                                  # nor is scenery beside it
        self.assertLess(layer_fill_check.outline(rough, cover), 0.1)
        line = ndimage.binary_dilation(cover, iterations=2) & ~cover
        traced = rough.copy()
        traced[line] = np.clip(traced[line].astype(int) + 60, 0, 255)
        self.assertGreater(layer_fill_check.outline(traced, cover), 0.8)
        self.assertEqual(layer_fill_check.problems({"outline": 0.8, "scene": True}), ["outline"])
        self.assertEqual(layer_fill_check.outline(rough, np.ones((300, 300), bool)), 0.0)

    def test_the_look_does_not_skip_a_plain_scene(self):
        import segment
        rgba = np.dstack([self.sharp, np.full(self.hole.shape, 255, np.uint8)])
        facts = layer_fill_check.measure(rgba, self.hole, self.source)
        self.assertLess(facts["detail"], layer_fill_check.FOUND_DETAIL)      # what let three figures through
        asked = {}

        def fake(jobs, folder, scores=None, priority=1):
            asked.update(jobs)
            cut = layer_fill_check.crop_view(rgba, self.hole)[1]
            for k in jobs:
                scores[k] = {"person": 0.9}
            return {k: {"person": self.figures[cut]} for k in jobs}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(segment, "segment_phrase_map", fake):
            scene, part = {**facts, "scene": True}, dict(facts)
            layer_fill_check.look({"plate": (rgba, self.hole, scene), "arm": (rgba, self.hole, part)}, tmp)
        self.assertEqual(layer_fill_check.problems(scene), ["found_person"])
        self.assertEqual(list(asked), ["plate"])
        self.assertIn("animal", asked["plate"][1])


class NotesOnlyTests(unittest.TestCase):
    def run_fill(self, good_when, **options):
        """fill() with a shared-fill stand-in that paints a smooth backdrop when good_when(step), else a black block."""
        layers, _ = stack()
        self.steps = []
        with tempfile.TemporaryDirectory() as tmp:
            def runner(steps, seed):
                reports, dirs = {}, {}
                for st in steps:
                    self.steps.append(st)
                    out = Path(tmp) / f"out{len(self.steps)}"
                    out.mkdir()
                    with Image.open(st["input"]) as im:
                        w, h = im.size
                    yy, xx = np.mgrid[0:h, 0:w]
                    rgb = np.dstack([120 + xx // 5, 150 + yy // 8, np.full((h, w), 170)]).clip(0, 255).astype(np.uint8)
                    if not good_when(st):
                        rgb[h // 4:3 * h // 4, w // 3:2 * w // 3] = 10
                    Image.fromarray(rgb).save(out / "pass-01.png")
                    reports[st["id"]], dirs[st["id"]] = {"state": "ok"}, out
                return reports, dirs
            options.setdefault("check", "pixels")
            out, report = layer_steps.fill(layers, layers.composite(), engine="shared", runner=runner, **options)
        return out, report["model"]["back"]

    def test_a_good_fill_runs_once_and_keeps_model_pixels(self):
        _, row = self.run_fill(lambda st: True)
        self.assertTrue(row["used"].startswith("klein"), row["used"])
        self.assertEqual((row["attempt"], row["why"]), ("first", ["ok"]))
        self.assertGreaterEqual(len(self.steps), 2)

    def test_flagged_fill_is_noted_not_refused_or_reverted_to_cpu(self):
        out, row = self.run_fill(lambda st: False)
        self.assertTrue(row["used"].startswith("klein"), row["used"])
        self.assertEqual(row["why"], ["ok"])
        self.assertTrue(row["notes"])
        cpu, _ = layer_steps.fill(stack()[0], stack()[0].composite(), engine="cpu")
        self.assertFalse(np.array_equal(out.get("back").rgba, cpu.get("back").rgba))

    def test_off_skips_advisory_checks(self):
        out, row = self.run_fill(lambda st: False, check="off")
        self.assertTrue(row["engine"].startswith("klein"), row["engine"])
        self.assertGreaterEqual(len(self.steps), 2)

    def test_engine_crash_still_stops_the_step(self):
        layers, _ = stack()

        def failing(steps, seed):
            raise ValueError("fill render failed")

        with self.assertRaisesRegex(RuntimeError, "fill engine shared failed at back.*fill render failed"):
            layer_steps.fill(layers, layers.composite(), engine="shared", runner=failing, check="pixels")

    def test_found_head_is_noted_not_refused_and_missing_finder_records_look_error(self):
        def head(fills, workdir):
            for _, _, facts in fills.values():
                facts["found"] = [{"name": "head", "score": 0.9, "share": 0.2}]
        with mock.patch.object(layer_fill_check, "look", head):
            _, row = self.run_fill(lambda st: True, check="look")
        self.assertTrue(row["used"].startswith("klein"), row["used"])
        self.assertIn("found_head", row["notes"])
        with mock.patch.object(layer_fill_check, "look", side_effect=RuntimeError("no weights")):
            _, row = self.run_fill(lambda st: True, check="look")
        self.assertTrue(row["used"].startswith("klein"), row["used"])
        self.assertIn("no weights", row["tried"][0]["facts"]["look_error"])

    def test_settle_eases_the_outline_and_keeps_the_middle(self):
        ls, hole = stack()
        filled, _ = layer_fill.fill_layers(ls)
        base = filled.get("back").rgba[..., :3]
        fill = base.copy()
        fill[hole] = 60
        out = layer_fill_model.settle(fill, base, hole, ~hole, 20)
        self.assertLess(abs(float(out[80, 57, 0]) - float(base[80, 57, 0])), 12)
        self.assertAlmostEqual(float(out[80, 100, 0]), 60, delta=1)
        np.testing.assert_array_equal(out[~hole], base[~hole])


class ReachTests(unittest.TestCase):
    def test_objects_get_a_band_and_backgrounds_everything(self):
        ls, hole = stack()
        bar = np.zeros((H, W, 4), np.uint8)
        bar[70:90, 20:180] = (30, 160, 60, 255)
        bar[hole] = 0
        ls.add("bar", bar, z=0.5)
        out, _ = layer_fill.fill_layers(ls, reach=10)
        self.assertTrue((out.get("back").alpha == 255).all())
        self.assertEqual(out.get("bar").alpha[80, 60], 255)
        self.assertEqual(out.get("bar").alpha[80, 100], 0)
        whole, _ = layer_fill.fill_layers(ls)
        self.assertEqual(whole.get("bar").alpha[80, 100], 255)

    def test_the_mixed_edge_is_not_smeared_into_the_fill(self):
        ls, hole = stack()
        from scipy import ndimage
        rim = ndimage.binary_dilation(hole, iterations=2) & ~hole
        ls.get("back").rgba[rim, :3] = (255, 0, 0)
        out, _ = layer_fill.fill_layers(ls, method="smooth")
        self.assertLess(int(out.get("back").rgba[hole, 0].max()), 175)

    def test_collinear_one_pixel_layer_extends_across_cover(self):
        ls = layerset.LayerSet(64, 64)
        mast = np.zeros((64, 64, 4), np.uint8)
        mast[5:25, 32] = (100, 80, 60, 255)
        mast[40:60, 32] = (100, 80, 60, 255)
        ls.add("p01", mast)
        cover = np.zeros((64, 64), bool); cover[25:40, 20:45] = True
        ext = layer_fill.extend(ls, ls.get("p01"), "hull", cover)
        self.assertEqual(int(((ext == 255) & cover).sum()), 15)
        self.assertTrue((ext[25:40, 32] == 255).all())

    def test_fill_sources_rim_scales_at_reference_and_double_size(self):
        shares = []
        for side in (1024, 2048):
            k = side // 16
            known = np.zeros((side, side), bool); known[k:2 * k, k:2 * k] = True
            hole = np.zeros((side, side), bool); hole[k:2 * k, 2 * k:3 * k] = True
            kept = layer_fill.sources(known, hole)
            shares.append(float(kept.sum()) / float(known.sum()))
        self.assertAlmostEqual(shares[0], shares[1], delta=0.01)


if __name__ == "__main__":
    unittest.main()

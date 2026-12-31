import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.copyreview import plan, run
from capabilities.copyreview import search
from capabilities.copyreview.search import rank


class CopyReviewTests(unittest.TestCase):
    def test_top_k_is_per_take_stable_and_finite(self):
        vectors = {"a": np.array([1., 0.]), "b": np.array([0., 1.]), "other": np.array([0., 1.])}
        result = rank(["a", "b"], ["other", "b", "a"], vectors, 1)
        self.assertEqual(result, {"a": [("a", 1.)], "b": [("other", 1.)]})
        vectors["b"][0] = np.nan
        with self.assertRaises(ValueError):
            rank(["a"], ["b"], vectors, 1)
        self.assertFalse(plan.weights({}, [{"group": "qwenembed"}]))
        with self.assertRaisesRegex(ValueError, "works"):
            plan.validate({"shortlist": 1, "logos": ["x"], "min_match": .9})

    def test_placement_and_thresholds(self):
        pixels = np.zeros((40, 60), np.uint8)
        pixels[16:22, 30:35] = 240
        patch = pixels[12:25, 25:38]
        match = run.best_match(run.edges(pixels), patch, [1])
        self.assertEqual(match["rect"], [25, 12, 13, 13])
        self.assertAlmostEqual(match["score"], 1, places=5)
        self.assertEqual(run.phash(pixels), run.phash(pixels.copy()))
        self.assertNotEqual(run.phash(pixels), run.phash(255 - pixels))
        with self.assertRaises(ValueError):
            run.best_match(run.edges(pixels), np.zeros_like(patch), [1])
        with self.assertRaises(ValueError):
            plan.validate({"works": ["x"], "scales": [1]})
        with self.assertRaises(ValueError):
            plan.validate({"logos": ["x"], "min_match": 0, "scales": [False]})


class CopyReviewArtifactTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.template = np.zeros((7, 8), np.uint8)
        self.template[2:5, 2:4] = 195
        self.template[4:6, 4:6] = 110
        self.template[1, 5] = 242
        self.a = np.zeros((18, 22), np.uint8)
        self.a[7:14, 10:18] = self.template
        self.b = np.zeros_like(self.a)
        self.b[3:10, 5:13] = self.template
        for name, array in [("a.png", self.a), ("b.png", self.b), ("work.png", self.a),
                            ("sign.png", self.template), ("logo.png", self.template), ("word.png", self.template),
                            ("uniform.png", np.zeros_like(self.template))]:
            Image.fromarray(array).save(self.root / name)

    def test_read_respects_exif_orientation_and_composites_partial_alpha_over_gray(self):
        image = Image.new("RGBA", (2, 3))
        image.putdata([(180, 44, 13, 0), (255, 255, 255, 128),
                       (0, 0, 0, 255), (210, 210, 210, 255),
                       (120, 120, 120, 128), (255, 255, 255, 255)])
        exif = Image.Exif()
        exif[274] = 6
        path = self.root / "rotated.png"
        image.save(path, exif=exif)
        np.testing.assert_array_equal(run.read(path), [[124, 0, 128], [255, 210, 192]])

    def test_perceptual_distance_and_edge_magnitude_have_exact_pixels(self):
        self.assertEqual(run.phash(self.template), 0x462631996D6DCD89)
        self.assertEqual(run.phash(self.a), 0x136C649B9B6492D9)
        self.assertEqual(run.phash(self.b), 0x4ECE313138C6C733)
        self.assertEqual(run.phash(np.full((5, 5), 128, np.uint8)), 0)
        np.testing.assert_array_equal(run.edges(np.array([[0, 0, 0], [0, 0, 255], [0, 255, 255]], np.uint8)),
                                      [[0, 128, 0], [128, 255, 255], [0, 255, 0]])

    def test_first_best_scale_ties_and_empty_windows_use_a_distinct_score(self):
        source = np.zeros((3, 3), np.uint8)
        source[0, 1] = 80
        source[1, 1] = 40
        candidate = run.edges(source)
        same = run.best_match(candidate, source, [.6, 1.0, 1.1, 2, 1.2])
        self.assertEqual((same["rect"], same["scale"]), ([0, 0, 3, 3], 1.))
        self.assertAlmostEqual(same["score"], 1.)
        self.assertEqual(run.best_match(np.zeros_like(candidate), source, [1]), {"rect": [0, 0, 3, 3], "score": -1., "scale": 1})
        wide = np.zeros((7, 12), dtype=np.uint8)
        wide[3:5, 5:8] = 65
        original = run.cv2.matchTemplate
        with patch.object(run.cv2, "matchTemplate", wraps=original) as match:
            chosen = run.best_match(wide, source, [3, .7, 2.])
        self.assertEqual((chosen["scale"], chosen["rect"][2:]), (2., [6, 6]))
        self.assertEqual(len(match.call_args_list), 1)
        with patch.object(run.cv2, "resize", wraps=run.cv2.resize) as resize:
            run.best_match(candidate, source, [.6, 1, 2, 1.5])
        self.assertEqual([call.args[1] for call in resize.call_args_list], [(3, 3)])
        with self.assertRaisesRegex(ValueError, "No usable template scale. Check size and contrast"):
            run.best_match(candidate, np.zeros_like(source), [1])

    def test_unoccupied_correlation_is_discarded_before_selecting_the_best_candidate(self):
        raster = np.zeros((5, 8), np.uint8)
        raster[2, 4] = 1
        raster[0, 0] = 1
        template = np.zeros((3, 3), np.uint8)
        template[0, 1] = 255
        scores = np.full((3, 6), -.1, dtype=np.float32)
        scores[2, 5] = 1
        scores[1, 3] = .75
        with patch.object(run.cv2, "matchTemplate", return_value=scores):
            self.assertEqual(run.best_match(raster, template, [1]), {"rect": [3, 1, 3, 3], "score": .75, "scale": 1})

    def test_report_keeps_take_order_pair_flags_scores_and_one_read_per_reference(self):
        step = {"takes": ["a.png", "b.png"], "works": ["work.png"], "max_distance": 32, "scales": [1],
                "signatures": ["sign.png"], "logos": ["logo.png"], "wordmarks": ["word.png"], "min_match": .96}
        resolve = Mock(side_effect=self.root.joinpath)
        path = run.run(step, self.root, resolve, None)
        self.assertEqual(path, self.root / "copyreview.json")
        self.assertEqual([c.args for c in resolve.call_args_list].count(("work.png",)), 1)
        raw = path.read_text()
        self.assertTrue(raw.startswith('{\n  "flags": 8,'))
        self.assertTrue(raw.endswith("}\n"))
        doc = json.loads(raw)
        self.assertEqual(run.measure(step, path), {"flags": 8})
        for row, name, phash, distance, how, rect, score in [
            (doc["takes"][0], "a.png", "136c649b9b6492d9", 0, "whole", [10, 7, 8, 7], .9654466509819031),
            (doc["takes"][1], "b.png", "4ece313138c6c733", 14, "part of the take", [5, 3, 8, 7], .9654468297958374),
        ]:
            self.assertEqual((row["input"], row["phash"]), (name, phash))
            self.assertEqual(row["comparisons"][0], {"collection": "works", "reference": "work.png", "distance": distance, "match": how, "flag": True})
            marks = row["comparisons"][1:]
            self.assertEqual([(mark["collection"], mark["reference"]) for mark in marks],
                             [("signatures", "sign.png"), ("logos", "logo.png"), ("wordmarks", "word.png")])
            for mark in marks:
                self.assertEqual((mark["rect"], mark["scale"], mark["flag"]), (rect, 1, True))
                self.assertAlmostEqual(mark["score"], score, places=6)

    def test_match_at_the_inclusive_threshold_is_flagged(self):
        step = {"takes": ["a.png"], "logos": ["logo.png"], "scales": [1], "min_match": .875}
        match = {"rect": [10, 7, 8, 7], "score": .875, "scale": 1}
        with patch.object(run, "best_match", return_value=match):
            path = run.run(step, self.root, self.root.joinpath, None)
        self.assertEqual(run.measure(step, path), {"flags": 1})

    def test_shortlist_records_cosines_and_match_errors_name_the_candidate_and_template(self):
        step = {"takes": ["a.png", "b.png"], "works": ["a.png", "work.png"], "shortlist": 1, "max_distance": 31}
        resolve = self.root.joinpath
        with patch.object(search, "shortlist", return_value={"a.png": [("work.png", .75)], "b.png": []}) as select:
            path = run.run(step, self.root, resolve, None)
        select.assert_called_once_with(step, ["a.png", "work.png"], resolve)
        self.assertEqual(json.loads(path.read_text()), {"flags": 1, "takes": [
            {"input": "a.png", "phash": "136c649b9b6492d9", "comparisons": [
                {"collection": "works", "reference": "work.png", "distance": 0, "match": "whole", "cosine": .75, "flag": True}]},
            {"input": "b.png", "phash": "4ece313138c6c733", "comparisons": []},
        ]})
        with self.assertRaisesRegex(ValueError, "^a.png vs uniform.png: No usable template scale"):
            run.run({"takes": ["a.png"], "logos": ["uniform.png"], "scales": [1], "min_match": .9}, self.root, resolve, None)


class PartialCopyTests(unittest.TestCase):
    @staticmethod
    def scene(seed):
        rng = np.random.default_rng(seed)
        small = rng.integers(0, 256, (9, 12), np.uint8)
        return cv2.resize(small, (480, 360), interpolation=cv2.INTER_CUBIC)

    def test_mirrored_cropped_and_framed_copies_are_found_and_other_pictures_are_not(self):
        work = self.scene(1)
        framed = np.full((460, 580), 255, np.uint8)
        framed[50:410, 50:530] = work
        copies = {"whole": work, "mirrored": work[:, ::-1], "crop": work[31:320, 77:459],
                  "mirrored crop": work[31:320, 77:459][:, ::-1], "part of the take": framed}
        known = run.prints(work)
        for name, copy in copies.items():
            with self.subTest(name):
                distance, how = run.nearest(run.prints(np.ascontiguousarray(copy)), known)
                self.assertLessEqual(distance, 10)
                self.assertEqual(how, name)
        for seed in range(2, 10):
            self.assertGreater(run.nearest(run.prints(self.scene(seed)), known)[0], 10)

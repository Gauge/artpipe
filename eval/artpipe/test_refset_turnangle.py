from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import design_views
import dircheck
import refset_turnangle as rotation


class TurnAngleTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.rgb = np.full((20, 12, 3), [220, 155, 132], dtype=np.uint8)
        self.fg = np.zeros((20, 12), dtype=bool)
        self.fg[2:19, 2:9] = True

    def test_skin_thresholds_use_lightness_warmth_and_strict_chroma_boundaries(self):
        lab = np.array([[[70, 12, 20], [45, 12, 20], [70, 4.8, 6.4], [70, 5, 23.],
                         [70, 6, 26], [70, 12, 21], [70, 3, 17], [70, 15, 3]]])
        fg = np.ones(lab.shape[:2], dtype=bool)
        fg[0, 5] = False
        with patch.object(rotation, "rgb2lab", return_value=lab):
            np.testing.assert_array_equal(rotation.skin_mask(np.zeros(lab.shape), fg),
                                          [[True, False, False, False, False, False, False, False]])
        lab = np.array([[[70., 24., 32.], [70., 12., 38.4]]])
        with patch.object(rotation, "rgb2lab", return_value=lab):
            self.assertFalse(rotation.skin_mask(np.zeros_like(lab), np.ones((1, 2), bool)).any())

    def test_foreground_preserves_the_given_matte(self):
        rgb = np.zeros((7, 7, 3), np.uint8)
        matte = np.zeros((7, 7), np.uint8)
        matte[1:6, 1:6] = 255
        matte[3, 3] = 0
        mask = rotation.foreground(rgb, matte)
        self.assertEqual((mask.dtype, int(mask.sum())), (np.dtype(bool), 24))
        self.assertFalse(mask[3, 3])
        self.assertFalse(mask[0, 0])

    def test_mirror_iou_uses_half_pixel_axes_and_keeps_the_original_midpoint_for_empty_masks(self):
        mask = np.zeros((3, 8), dtype=bool)
        mask[0, 2:6] = True
        mask[1, 3:5] = True
        self.assertEqual(rotation.mirror_iou(mask, 2, 5), (1., 3.5))
        self.assertEqual(rotation.mirror_iou(np.zeros_like(mask), 0, 3), (0., 1.5))

    def test_face_confidence_reads_only_face_landmarks_and_passes_exact_crop(self):
        confidence = np.full(95, .74, dtype=float)
        confidence[:23] = .1
        confidence[91:] = .01
        points = np.zeros((95, 2), dtype=float)
        points[0] = [6, 7]
        detector = Mock()
        detector.keypoints.side_effect = [(points, np.zeros_like(confidence)), (points, confidence)]
        self.assertAlmostEqual(rotation.face_confidence(self.rgb[:, ::-1], self.fg, detector), .74)
        first, second = detector.keypoints.call_args_list
        self.assertTrue(first.args[0].flags.c_contiguous)
        np.testing.assert_array_equal(first.args[1], [2, 2, 8, 18])
        np.testing.assert_allclose(second.args[1], [4.08, 5.08, 7.92, 8.536], rtol=1e-6)
        self.assertEqual(rotation.face_confidence(self.rgb, np.zeros_like(self.fg), detector), 0.)
        self.assertEqual(detector.keypoints.call_count, 2)

    def test_frontal_oblique_side_and_unmeasured_faces_keep_distinct_boundary_semantics(self):
        self.assertEqual(rotation.judge_face(248, .65), {"face": .65, "face_ok": None})
        self.assertEqual(rotation.judge_face(247.5, .6), {"face": .6, "face_ok": True, "face_why": None})
        self.assertFalse(rotation.judge_face(270, .5999)["face_ok"])
        self.assertEqual(rotation.symmetry(self.rgb, self.fg, 338)["class"], "frontal")
        b = rotation.symmetry(self.rgb, self.fg, 359.5)
        self.assertEqual((b["class"], b["torso_sym"], b["axis_x"], b["skin_px"]), ("frontal", 1., 5., 28))
        self.assertIs(b["ok"], True)
        self.assertEqual(rotation.symmetry(self.rgb, self.fg, 112.5)["class"], "oblique")
        self.assertIs(rotation.symmetry(self.rgb, self.fg, 90)["ok"], None)
        empty = rotation.symmetry(self.rgb, np.zeros_like(self.fg), 0)
        self.assertEqual(empty, {"yaw": 0, "skin_px": 0, "ok": None, "why": "empty foreground"})
        black = np.zeros_like(self.rgb)
        self.assertEqual(rotation.symmetry(black, self.fg, 112.75),
                         {"yaw": 112.75, "skin_px": 0, "ok": None, "why": "too little skin in the upper-body band to measure"})
        self.assertEqual(rotation.symmetry(black, self.fg, 111), {"yaw": 111, "skin_px": 0, "class": "side", "ok": None})
        with (
            patch.object(rotation, "foreground", return_value=self.fg),
            patch.object(rotation, "face_confidence", return_value=.5),
        ):
            bad = rotation.measure(self.rgb, 0, face=True)
            good = rotation.measure(self.rgb, 180, face=True)
        self.assertFalse(bad["ok"])
        self.assertIn("face not found", bad["why"])
        self.assertTrue(good["ok"])
        self.assertNotIn("why", good)

    def test_neighbour_lean_uses_both_embeddings_and_only_back_three_quarters(self):
        anchors = {180: [[1, 0], [1, 0]], 90: [[0, 1], [0, 1]], 270: [[0, 1], [0, 1]]}
        candidate = [[.3, .2], [.4, .9]]
        result = rotation.neighbour_lean(candidate, anchors, 90.5)
        self.assertEqual(result, {"lean": -.2, "figure": .1, "head": -.5, "neighbours": [90, 180],
                                  "limit": [-.4, .12], "ok": True, "why": None})
        self.assertEqual(rotation.neighbour_lean(candidate, anchors, 225)["neighbours"], [270, 180])
        for yaw in (0, 90, 180, 270, 315):
            self.assertIsNone(rotation.neighbour_lean(candidate, anchors, yaw))
        self.assertIsNone(rotation.neighbour_lean(candidate, {180: anchors[180]}, 135))
        far_back = rotation.neighbour_lean([[1, 0], [1, 0]], anchors, 135)
        self.assertFalse(far_back["ok"])
        self.assertIn("nearer 180", far_back["why"])
        profile = rotation.neighbour_lean([[0, 1], [0, 1]], anchors, 225)
        self.assertFalse(profile["ok"])
        self.assertIn("nearer 270", profile["why"])

    def test_embeddings_load_once_validate_available_weights_and_keep_each_crop_pair(self):
        path = self.root / "grayscale.png"
        Image.new("L", (4, 3), 77).save(path)
        with (
            patch.object(design_views, "extract_foreground", return_value=("cleaned", "mask", None)) as extract,
            patch.object(design_views, "_subject_crop_rgba", return_value="body"),
            patch.object(design_views, "_head_crop_rgba", return_value="head"),
        ):
            self.assertEqual(rotation._crops(path), ("body", "head"))
        np.testing.assert_array_equal(extract.call_args.args[0], np.tile([77, 77, 77, 255], (3, 4, 1)))
        with (
            patch.object(dircheck, "find_dinov3_weights", return_value=self.root / "fixture"),
            patch.object(dircheck, "_compute_dinov3_embeddings", return_value=(np.arange(8).reshape(4, 2), {})) as embed,
            patch.object(rotation, "_crops", side_effect=[("a-body", "a-head"), ("b-body", "b-head")]),
        ):
            pairs = rotation.embed_views(["a.png", "b.png"], device="cuda:1")
        embed.assert_called_once_with(["a-body", "b-body", "a-head", "b-head"], self.root / "fixture", device_pref="cuda:1")
        np.testing.assert_array_equal(pairs, [[[0, 1], [4, 5]], [[2, 3], [6, 7]]])
        with patch.object(dircheck, "find_dinov3_weights", return_value=None):
            with self.assertRaisesRegex(FileNotFoundError, "DINOv3 weights not found"):
                rotation.embed_views([path])

    def test_cli_parses_masks_anchors_and_return_status_with_offline_diagnostics(self):
        nested = self.root / "directory:with-colon"
        nested.mkdir()
        paths = [self.root / "view.png", nested / "mask.png", self.root / "second.png"]
        for path in paths:
            Image.new("L", (4, 3), 197).save(path)
        report = self.root / "actual.json"
        embeddings = [[[1, 0], [1, 0]], [[0, 1], [0, 1]], [[0, 1], [0, 1]], [[1, 0], [1, 0]]]
        stream = StringIO()
        with (
            patch.object(rotation, "_dwpose", return_value="detector"),
            patch.object(rotation, "measure", side_effect=[{"ok": False, "why": "silhouette"}, {"ok": None}]) as measure,
            patch.object(rotation, "embed_views", return_value=embeddings) as embed,
            redirect_stdout(stream),
        ):
            result = rotation.main([f"{paths[0]}:135", str(paths[1]), f"{paths[2]}:180", "--face",
                                    "--anchor", "450=side.png", "--anchor", "540=back.png", "--json", str(report)])
        self.assertEqual(result, 1)
        self.assertEqual(measure.call_count, 2)
        self.assertEqual(measure.call_args_list[0].args[1], 135)
        np.testing.assert_array_equal(measure.call_args_list[0].args[2], np.full((3, 4), 197))
        self.assertEqual(measure.call_args.args[1:], (180, None, "detector", True))
        self.assertEqual(stream.getvalue(), report.read_text())
        data = json.loads(stream.getvalue())
        self.assertNotIn(str(paths[1]), data)
        self.assertTrue(data[str(paths[0])]["why"].startswith("silhouette; leans toward the straight back"))
        self.assertFalse(data[str(paths[0])]["lean"]["ok"])
        self.assertNotIn("lean", data[str(paths[2])])
        self.assertNotIn("_yaw", data[str(paths[0])])
        embed.assert_called_once_with([str(paths[0]), str(paths[2]), "side.png", "back.png"])
        with patch.object(rotation, "measure", return_value={"ok": None}), redirect_stdout(StringIO()):
            self.assertEqual(rotation.main([f"{paths[0]}:0"]), 0)
        with redirect_stdout(StringIO()) as help_stream, self.assertRaises(SystemExit):
            rotation.main(["--help"])
        self.assertIn("YAW=PATH of an accepted neighbour view", help_stream.getvalue())

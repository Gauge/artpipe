"""Exact matte correction, optical flow scaling, spill removal and proof output."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import soft_matte as matte


class SoftMatteContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_controls_validate_parts_and_advertise_proofs_for_any_correction(self):
        for job in ({"spill": "#102030"}, {"edge_radius": 1}, {"correction": "key.png"}):
            self.assertEqual(matte.outputs(job), {"matte-preview": {"type": "directory", "deliver": False},
                                                  "matte.json": {"type": "json", "deliver": False}})
        self.assertEqual(matte.outputs({}), {})
        matte.validate({"parts": {"body": {}}, "corrections": ["key.png"]})
        for job, detail in (
            ({"edge_radius": -1}, "^edge_radius must be a nonnegative integer$"),
            ({"edge_radius": 1.5}, "^edge_radius must be a nonnegative integer$"),
            ({"correction_parts": []}, "^corrections needs a nonempty list"),
            ({"corrections": ["a"], "parts": {"body": {}, "head": {}}}, "^provide correction_parts for multiple parts$"),
            ({"corrections": ["a"], "parts": {"body": {}}, "correction_parts": "body"},
             "^provide one known part name per correction$"),
            ({"corrections": ["a"], "parts": {"b": {}}, "correction_parts": "b"},
             "^provide one known part name per correction$"),
            ({"corrections": ["a", "b"], "correction_frames": [0, 0]},
             "^supply a single correction image per frame and part$"),
        ):
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, detail):
                matte.validate(job)

    def test_key_strokes_distinguish_black_from_transparent_and_reject_wrong_size(self):
        path = self.root / "key.png"
        paint = Image.new("RGBA", (3, 1))
        paint.putpixel((0, 0), (0, 0, 0, 255))
        paint.putpixel((1, 0), (255, 255, 255, 128))
        paint.save(path)
        np.testing.assert_allclose(matte._read(path, (3, 1)), [[[0., 1.], [128 / 255, 128 / 255], [0., 0.]]])
        with self.assertRaisesRegex(ValueError, "^correction must match the source dimensions$"):
            matte._read(path, (3, 2))
        with self.assertRaisesRegex(ValueError, "^matte propagation needs equal-size frames$"):
            matte._gray(path, (3, 2))
        Image.new("RGBA", (3, 1)).save(path)
        with self.assertRaisesRegex(ValueError, "^empty correction, paint white foreground or black background$"):
            matte._read(path, (3, 1))

    def test_motion_downsamples_and_expands_displacements_back_to_source_pixels(self):
        def estimate(current, other, flow, scale, levels, size, iterations, neighborhood, sigma, flags):
            self.assertEqual((flow, scale, levels, size, iterations, neighborhood, sigma, flags),
                             (None, .5, 4, 19, 4, 5, 1.2, 0))
            return np.broadcast_to([2., -1.], (*current.shape, 2)).astype(np.float32).copy()

        with patch.object(cv2, "calcOpticalFlowFarneback", side_effect=estimate) as calc:
            with patch.object(cv2, "resize", wraps=cv2.resize) as resize:
                flow = matte._motion(np.zeros((2, 3), np.uint8), np.zeros((2, 3), np.uint8))
            resize.assert_not_called()
            self.assertEqual(calc.call_args.args[0].shape, (2, 3))
            np.testing.assert_array_equal(flow[1], [[2., 0.], [3., 0.], [4., 0.]])
            flow = matte._motion(np.zeros((1, 2048), np.uint8), np.zeros((1, 2048), np.uint8))
            self.assertEqual(calc.call_args.args[0].shape, (1, 1024))
            np.testing.assert_array_equal(flow[0, [0, 1024, 2047]], [[4., -1.], [1028., -1.], [2051., -1.]])
            flow = matte._motion(np.zeros((2048, 1), np.uint8), np.zeros((2048, 1), np.uint8))
            self.assertEqual(calc.call_args.args[0].shape, (1024, 1))
            np.testing.assert_array_equal(flow[[0, 1024, 2047], 0], [[2., -2.], [2., 1022.], [2., 2045.]])

    def test_edge_projection_and_chatter_use_visible_alpha_values(self):
        rgb = np.array([[[.02, .08, .11], [.20, .40, .60], [.8, .7, .55], [.95, .9, .8], [1., .98, .93]]],
                       dtype=np.float32)
        alpha = np.array([[0., .1, .55, .8, 1.]], dtype=np.float32)
        original = cv2.boxFilter
        with patch.object(cv2, "boxFilter", wraps=original) as box:
            edge = matte._edge(rgb, alpha, 1)
        self.assertEqual([(item.args[1], item.args[2]) for item in box.call_args_list], [(-1, (3, 3))] * 4)
        np.testing.assert_allclose(edge, [[0., .10648049, .61923826, .8252355, 1.]], atol=1e-7)
        self.assertAlmostEqual(matte._chatter(np.array([0., .25, 0., .5]), np.array([0., 0., .75, .5])), 1 / 3)
        self.assertEqual(matte._chatter(np.zeros(3), np.zeros(3)), 0.)

    def test_future_and_past_strokes_blend_at_exact_intermediate_frame(self):
        size = (3, 1)
        source = Image.new("RGB", size, (80, 100, 150))
        mask = Image.new("L", size, 64)
        paths = [self.root / f"{i}.png" for i in range(3)]
        for path in paths:
            source.save(path)
        past = Image.new("RGBA", size)
        past.putpixel((0, 0), (255, 255, 255, 255))
        past.save(self.root / "past.png")
        future = Image.new("RGBA", size)
        future.putpixel((1, 0), (0, 0, 0, 255))
        future.save(self.root / "future.png")
        job = {"corrections": ["past.png", "future.png"], "correction_frames": [0, 2]}
        original_load = np.load
        with patch.object(matte, "_motion", return_value=None), patch.object(matte, "_warp", side_effect=lambda field, flow: field), \
                patch.object(np, "load", wraps=original_load) as load:
            track = matte.Matte(job, paths, size, self.root.joinpath, self.root)
            self.assertEqual(track.future, {1: (2, self.root / "future-None-1.npy")})
            actual = [track.apply(i, source, mask) for i in range(3)]
        load.assert_called_once_with(self.root / "future-None-1.npy", allow_pickle=False)
        self.assertEqual([im.getchannel("A").get_flattened_data() for im in actual],
                         [(255, 64, 64), (160, 32, 64), (64, 0, 64)])
        self.assertEqual([(row["frame"], row["correction"], row["fractional_pixels"]) for row in track.rows],
                         [(0, True, 2), (1, False, 3), (2, True, 2)])
        self.assertEqual([row.get("before") for row in track.rows], [None, 0., 0.])
        with self.assertRaisesRegex(ValueError, "^expected source-sized matte and equal-size frames$"):
            track.apply(0, source, Image.new("L", (1, 1)))
        default = matte.Matte({"corrections": ["past.png"]}, paths, size, self.root.joinpath, self.root)
        self.assertEqual(default.keys, {0: self.root / "past.png"})

    def test_spill_and_additive_rules_preserve_rgb_and_alpha_endpoints(self):
        source = Image.new("RGBA", (4, 1), (100, 130, 200, 64))
        alpha = Image.new("L", (4, 1))
        alpha.putdata([0, 1, 128, 255])
        ordinary = matte.Matte({}, [], source.size, self.root.joinpath, self.root)
        result = ordinary.apply(0, source, alpha)
        self.assertEqual(result.getpixel((2, 0)), (100, 130, 200, 128))
        spill = matte.Matte({"spill": "#203040"}, [], source.size, self.root.joinpath, self.root)
        result = spill.apply(0, source, alpha)
        self.assertEqual(result.get_flattened_data(), ((0, 0, 0, 0), (255, 255, 255, 1),
                                                     (167, 211, 255, 128), (100, 130, 200, 255)))
        additive = ordinary.apply(0, source, alpha, additive=True)
        self.assertEqual(additive.getpixel((2, 0)), (50, 65, 100, 128))
        rgb = source.convert("RGB")
        additive_rgb = ordinary.apply(0, rgb, alpha, additive=True)
        self.assertEqual(additive_rgb.getpixel((2, 0)), (199, 255, 255, 128))
        dim = Image.new("RGBA", (1, 1), (1, 0, 0, 255))
        track = matte.Matte({}, [], dim.size, self.root.joinpath, self.root)
        self.assertEqual(track.apply(0, dim, Image.new("L", (1, 1), 1), additive=True).getpixel((0, 0)),
                         (255, 0, 0, 1))
        edge_track = matte.Matte({"edge_radius": 4}, [], rgb.size, self.root.joinpath, self.root)
        with patch.object(matte, "_edge", return_value=np.zeros((1, 4))) as edge:
            self.assertEqual(edge_track.apply(0, rgb, alpha).getchannel("A").get_flattened_data(), (0, 0, 0, 0))
        self.assertEqual(edge.call_args.args[2], 4)

    def test_preview_and_report_write_exact_proof_and_metric(self):
        source = Image.new("RGBA", (2, 1))
        source.putpixel((1, 0), (50, 100, 150, 128))
        matte.preview(self.root, source, 3, "part-")
        with Image.open(self.root / "matte-preview/part-0003.png") as proof:
            self.assertEqual((proof.size, proof.get_flattened_data()),
                             ((4, 1), ((0, 0, 0), (25, 50, 75), (255, 255, 255), (152, 177, 202))))
        rows = [{"frame": 0, "correction": False, "fractional_pixels": 1}]
        matte.report(self.root, {"part": Mock(rows=rows)})
        report = (self.root / "matte.json").read_text()
        self.assertTrue(report.endswith("\n"))
        self.assertEqual(json.loads(report), {"metric": "mean absolute alpha difference over visible union after optical flow, 0..1",
                                              "tracks": {"part": rows}})
        self.assertTrue(report.startswith('{\n  "metric"'))

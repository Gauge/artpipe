import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import numpy as np
from PIL import Image
from capabilities.stereorelief import plan, run
import registry


class StereoTests(unittest.TestCase):
    def test_visibility_depth_and_open_mesh(self):
        for d in (4, 8):
            a = np.random.default_rng(17).integers(0, 256, (40, 96+d, 3), dtype="uint8")
            step = dict(calibration=dict(focal_px=100, baseline_m=.08), disparities=16, block=3, tolerance=1)
            if d == 8:
                k = [[100, 0, 48], [0, 100, 20], [0, 0, 1]]
                step["calibration"] = dict(K1=k, K2=k, R=np.eye(3).tolist(), T=[-.08, 0, 0])
            plan.validate(step)
            pair, valid, c = run.rectify([a[:, :-d], a[:, d:]], step["calibration"])
            z, conf = run.match(pair, valid, c, step)
            self.assertAlmostEqual(np.median(z[z>0]), 8/d)
            self.assertFalse(conf[:, :16].any())
            self.assertTrue(np.array_equal(z == 0, conf == 0))
            xyz, faces, uv = run.geometry(z, c, None)
            self.assertTrue((xyz[:, 2] < 0).all())
            self.assertEqual(len(uv), len(xyz))
            self.assertTrue(((uv > 0) & (uv < 1)).all())
            a, b, c = xyz[faces].transpose(1, 0, 2)
            self.assertTrue((np.cross(b-a, c-a)[:, 2] > 0).all())


class StereoReliefExampleTests(unittest.TestCase):
    def test_example_writes_a_registered_eight_texel_shift_and_caller_relative_job(self):
        source = Path(plan.__file__).with_name("example.py")
        settings = json.loads(source.with_name("manifest.json").read_text())["example"]
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            prior = None
            for _ in range(2):
                output = subprocess.run([sys.executable, str(source)], cwd=root, capture_output=True, text=True, check=True)
                self.assertEqual(output.stderr, "")
                doc = json.loads(output.stdout)
                self.assertEqual(output.stdout, json.dumps(doc, separators=(",", ":")) + "\n")
                left, right = Path(doc["left"]), Path(doc["right"])
                self.assertEqual((left.parent.parent, right.parent.parent), (Path("data/artpipe/tmp"),)*2)
                self.assertEqual((left.name, right.name, left.parent), ("left.png", "right.png", right.parent))
                self.assertNotEqual(prior, left.parent)
                prior = left.parent
                self.assertEqual(doc, dict(goal="stereorelief", seed=17, **(settings | {"left": str(left), "right": str(right)})))
                self.assertIsNone(plan.validate(registry.normalize({"kind": "stereorelief", **doc})))
                expected = np.random.default_rng(17).integers(0, 256, (96, 168, 3), dtype=np.uint8)
                with Image.open(root / left) as a, Image.open(root / right) as b:
                    self.assertEqual((a.mode, b.mode, a.size, b.size), ("RGB", "RGB", (160, 96), (160, 96)))
                    np.testing.assert_array_equal(a, expected[:, :-8])
                    np.testing.assert_array_equal(b, expected[:, 8:])


class StereoExecutionContractTests(unittest.TestCase):
    def test_rectified_pair_defaults_and_overrides(self):
        pair = [np.zeros((5, 8, 3), dtype="uint8"), np.zeros((4, 6, 3), dtype="uint8")]
        settings = dict(focal_px=125, baseline_m=.08)
        images, masks, calibrated = run.rectify(pair, settings)
        self.assertIs(images, pair)
        self.assertEqual([m.shape for m in masks], [(5, 8), (5, 8)])
        self.assertTrue(all(m.dtype == bool and m.all() for m in masks))
        self.assertEqual(calibrated, dict(settings, cx=3.5, cy=2., cx_offset=0))
        override = dict(settings, cx=1.25, cy=2.5, cx_offset=.75)
        self.assertEqual(run.rectify(pair, override)[2], override)

    def test_calibration_projection_and_inclusive_map_bounds(self):
        from unittest.mock import patch

        pair = [np.zeros((2, 3, 3), dtype="uint8"), np.ones((2, 3, 3), dtype="uint8")]
        k = [[5, 0, .5], [0, 5, .75], [0, 0, 1]]
        settings = dict(K1=k, K2=k, R=np.eye(3), T=[-.2, 0, 0], D1=[.1, .2, 0, 0, .01])
        projection = np.array([[5., 0, .5, 0], [0, 5, .75, 0], [0, 0, 1, 0]])
        shifted = projection.copy()
        shifted[0, 3] = -1
        x = np.array([[0, 1, 2], [-.25, 2.25, 1]], dtype="float32")
        y = np.array([[0, 1, .5], [.5, .5, 1.25]], dtype="float32")
        with (patch.object(run.cv2, "stereoRectify", return_value=(np.eye(3), np.eye(3), projection, shifted)) as rectify,
              patch.object(run.cv2, "initUndistortRectifyMap", return_value=(x, y)) as sample_map):
            images, masks, calibrated = run.rectify(pair, settings)
            np.testing.assert_allclose(rectify.call_args.args[1], settings["D1"])
            np.testing.assert_array_equal(rectify.call_args.args[3], np.zeros(5))
            self.assertEqual(rectify.call_args.args[4], (3, 2))
            self.assertEqual(rectify.call_args.kwargs, {"flags": run.cv2.CALIB_ZERO_DISPARITY, "alpha": 0})
            self.assertEqual(sample_map.call_args.args[4:], ((3, 2), run.cv2.CV_32FC1))
            self.assertEqual(calibrated, {"focal_px": 5., "baseline_m": .2, "cx": .5, "cy": .75, "cx_offset": 0})
            self.assertEqual(len(images), 2)
            for mask in masks:
                np.testing.assert_array_equal(mask, [[True, True, True], [False, False, False]])
            for invalid_rotation in (np.diag([1., 1., -1.]), np.diag([1., 1., 1.001])):
                with self.subTest(rotation=invalid_rotation), self.assertRaisesRegex(ValueError, "^Invalid rotation$"):
                    run.rectify(pair, dict(settings, R=invalid_rotation))
            for zero_or_invalid in (0, 1, np.nan):
                shifted[0, 3] = zero_or_invalid
                with self.subTest(projection=zero_or_invalid):
                    with self.assertRaisesRegex(ValueError, "^Expected overlapping horizontal views$"):
                        run.rectify(pair, settings)
            shifted[0, 3] = -.5
            near_rotation = np.diag([1., 1., .9999995])
            self.assertEqual(run.rectify(pair, dict(settings, R=near_rotation))[2]["baseline_m"], .1)

    def test_match_search_bounds_and_confidence_quantization(self):
        from unittest.mock import Mock, patch

        options = dict(disparities=4, block=2, tolerance=.5)
        calibrated = {"focal_px": 10, "baseline_m": .2, "cx_offset": -.5}
        pair = [np.full((2, 9, 3), n, dtype="uint8") for n in (10, 20)]
        mask = np.ones((2, 9), dtype=bool)
        a = np.array([[0, 1, .5, 1, 1, 1, 1, 1, 1], [1, 1, 2, 1, 1, 1, 1, 1, 1]])
        b = np.array([[-1, -.5, -1, -.5, -2, -1, -4, 0, 0], [-2, -1, -1, -1, -1, -1, -1, -1, -1]])
        left, right = mask.copy(), mask.copy()
        left[1, 4:] = False
        right[1, 2] = False
        forward = Mock()
        reverse = Mock()
        forward.compute.return_value = (a * 16).astype("int16")
        reverse.compute.return_value = (b * 16).astype("int16")
        with patch.object(run.cv2, "StereoSGBM_create", side_effect=[forward, reverse]) as create:
            z, confidence = run.match(pair, [left, right], calibrated, options)
            self.assertEqual(create.call_args_list[0].kwargs,
                             dict(minDisparity=0, numDisparities=4, blockSize=2, P1=32, P2=128))
            self.assertEqual(create.call_args_list[1].kwargs["minDisparity"], -3)
            self.assertEqual([int(channel[0, 0]) for channel in forward.compute.call_args.args], [10, 20])
            self.assertEqual([int(channel[0, 0]) for channel in reverse.compute.call_args.args], [20, 10])
        np.testing.assert_array_equal(confidence, [[0, 255, 0, 255, 170, 0, 255, 0, 0],
                                                  [0, 0, 255, 0, 0, 0, 0, 0, 0]])
        np.testing.assert_allclose(z, [[0, 4, 0, 4, 4, 0, 4, 0, 0], [0, 0, 4 / 3, 0, 0, 0, 0, 0, 0]])
        for dimensions in ((2, 6, 3), (1, 9, 3)):
            pair = [np.zeros(dimensions, dtype="uint8")] * 2
            with self.subTest(dimensions=dimensions):
                with self.assertRaisesRegex(ValueError, "^Image too small for search width and block$"):
                    run.match(pair, [mask, mask], calibrated, options)

    def test_geometry_at_equal_limit_has_exact_axes_faces_and_uv(self):
        from unittest.mock import patch
        from PIL import Image

        calibrated = {"focal_px": 2, "cx": .25, "cy": .5}
        z = np.array([[1., 1., 0.], [1.5, 2., 0.]])
        xyz, indices, uv = run.geometry(z, calibrated, .5)
        np.testing.assert_allclose(xyz, [[-.125, .25, -1], [.375, .25, -1], [-.1875, -.375, -1.5]])
        np.testing.assert_array_equal(indices, [[0, 2, 1]])
        np.testing.assert_allclose(uv, [[1 / 6, .75], [.5, .75], [1 / 6, .25]])
        with self.assertRaisesRegex(ValueError, "^No connected stereo matches$"):
            run.geometry(z, calibrated, .25)
        texture = Image.new("RGB", (3, 2), (10, 20, 30))
        with patch("trimesh.Trimesh") as mesh:
            result = run.surface(z, calibrated, texture, .5)
            self.assertIs(result, mesh.return_value)
            args, kwargs = mesh.call_args
            np.testing.assert_array_equal(args[0], xyz)
            self.assertIs(kwargs["process"], False)
            self.assertIs(kwargs["visual"].material.baseColorTexture, texture)

    def test_an_object_is_not_tied_to_what_lies_behind_it(self):
        c = {"focal_px": 500, "baseline_m": .1, "cx": 20, "cy": 8}
        shift = np.full((16, 40), 12.)
        shift += np.arange(40) * .3  # a wall seen at an angle
        shift[:, 10:20] = 40  # a post in front of it
        xyz, faces, _ = run.geometry(50 / shift, c, None)
        post = np.isclose(xyz[:, 2], -50 / 40)
        self.assertEqual(len(faces), 2 * 15 * (9 + 9 + 19), "the wall on both sides and the post stay whole")
        self.assertTrue(np.isin(post[faces].sum(1), (0, 3)).all())

    def test_nothing_hangs_on_an_outline_or_on_nothing(self):
        c = {"focal_px": 500, "baseline_m": .1, "cx": 60, "cy": 40}
        shift = np.full((80, 120), 12.)
        left = np.random.default_rng(3).integers(0, 255, (80, 120, 3), "uint8")
        left[20:28, 90:98] = 128                    # an even patch in the middle of a surface is no fault
        shift[:, 30:60], left[:, 46:60] = 40, 200   # a post, and even sky beside it that took its depth
        shift[10:16, 112:118], shift[8:18, 108:112] = 30, 0
        shift[16:18, 108:], shift[8:10, 108:], shift[8:18, 118:] = 0, 0, 0
        depth = 50 / np.where(shift, shift, np.inf)
        kept, sure = run.outlines(depth, np.full(depth.shape, 200, "uint8"), left, c)
        self.assertTrue((kept[5:-5, 32:43] > 0).all(), "the post itself stays")
        self.assertFalse(kept[5:-5, 52:56].any(), "the sky beside it goes")
        self.assertTrue((kept[20:28, 90:98] > 0).all())
        np.testing.assert_array_equal(sure > 0, kept > 0)
        texture = object()
        with unittest.mock.patch("trimesh.visual.material.PBRMaterial"), unittest.mock.patch("trimesh.visual.TextureVisuals"):
            whole, clean = (run.surface(kept, c, texture, None, share) for share in (0, .01))
        self.assertEqual((whole.metadata["dropped"], clean.metadata["dropped"]), (0, 1))
        self.assertLess(len(clean.vertices), len(whole.vertices))

    def test_run_writes_exact_report_and_assets(self):
        import json
        import tempfile
        from unittest.mock import patch
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            colors = {"left": (32, 64, 96), "right": (75, 45, 15)}
            for key, color in colors.items():
                Image.new("RGB", (3, 2), color).save(dest / (key + "-input.png"))
            step = {"left": "left-input.png", "right": "right-input.png",
                    "calibration": {"focal_px": 2, "baseline_m": 1}, "max_step_m": .5, "min_piece": 0}
            z = np.array([[1., 1.5, 0.], [1., 1.5, 2.]], dtype="float32")
            confidence = (z * 50).astype("uint8")
            with patch.object(run, "match", return_value=(z, confidence)):
                result = run.run(step, dest, dest.joinpath, None)
            self.assertEqual(result, dest / "relief.glb")
            self.assertEqual(result.read_bytes()[:4], b"glTF")
            for key, color in colors.items():
                with Image.open(dest / (key + ".png")) as image:
                    self.assertEqual(image.getpixel((1, 1)), color)
            for filename, expected in [("depth.tif", z), ("confidence.png", confidence)]:
                with Image.open(dest / filename) as image:
                    np.testing.assert_array_equal(np.asarray(image), expected)
            self.assertEqual(json.loads((dest / "stereo.json").read_text()), {
                "rectified": {"focal_px": 2, "baseline_m": 1, "cx": 1., "cy": .5, "cx_offset": 0},
                "valid_fraction": 5 / 6, "units": "m", "median_depth": 1.5, "triangles": 2,
                "dropped_pieces": 0,
            })
            Image.new("L", (3, 2), 23).save(dest / step["right"])
            with patch.object(run, "match", return_value=(z, confidence)):
                run.run(step, dest, dest.joinpath, None)
            with Image.open(dest / "right.png") as image:
                self.assertEqual((image.mode, image.getpixel((1, 1))), ("RGB", (23, 23, 23)))
            Image.new("RGB", (2, 2)).save(dest / step["right"])
            with self.assertRaisesRegex(ValueError, "^Expected same-size images$"):
                run.run(step, dest, dest.joinpath, None)


    def test_match_rejects_search_sentinels_and_nonfinite_depth(self):
        from unittest.mock import Mock, patch

        options = dict(disparities=4, block=2, tolerance=.5)
        calibrated = {"focal_px": 10, "baseline_m": .2, "cx_offset": .5}
        pair = [np.zeros((2, 9, 3), dtype="uint8")] * 2
        masks = [np.ones((2, 9), dtype=bool)] * 2
        forward = np.zeros((2, 9), dtype="int16")
        reverse = np.zeros_like(forward)
        forward[0, 4] = 60
        forward[0, 8] = -16
        forward[1, 2] = 16
        reverse[0, 0] = -64
        reverse[1, 1] = -16
        matchers = [Mock(), Mock()]
        matchers[0].compute.return_value = forward
        matchers[1].compute.return_value = reverse
        with patch.object(run.cv2, "StereoSGBM_create", side_effect=matchers * 2):
            depth, confidence = run.match(pair, masks, calibrated, options)
            self.assertEqual(np.count_nonzero(confidence), 1)
            self.assertEqual(confidence[1, 2], 255)
            self.assertAlmostEqual(depth[1, 2], 4 / 3)
            with np.errstate(over="ignore"):
                with self.assertRaisesRegex(ValueError, "^Nonfinite depth$"):
                    run.match(pair, masks, dict(calibrated, focal_px=1e100), options)

"""Straight-alpha lighting texture values and output receipts on small fixtures."""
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
import litsprite

LIGHTS = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]


class LitSpriteContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_validation_checks_depth_photometry_and_exact_numeric_limits(self):
        self.assertEqual((litsprite.DEFAULTS["strength"], litsprite.DEFAULTS["ao_strength"]), (4, 2))
        self.assertEqual(litsprite.FIT_FILES, {"fit.json": "json", "residual.png": "image", "poor.png": "image"})
        litsprite.validate({"method": "depth", "resolution": 2520, "multiview": True})
        litsprite.validate({"method": "photometric", "lights": LIGHTS, "tolerance": 0, "max_poor_fraction": 1})
        litsprite.validate({"rim_width": 65536, "roughness": 1, "emissive_threshold": 0, "ao_radius": 0})
        for options, message in (
            ({"method": "depth", "resolution": "2520"}, "^depth resolution must be a multiple"),
            ({"method": "depth", "resolution": 2519}, "^depth resolution must be a multiple"),
            ({"method": "depth", "multiview": 1}, "^multiview must be boolean$"),
            ({"method": "photometric", "lights": LIGHTS, "tolerance": 1.01}, r"^tolerance must be in 0\.\.1$"),
            ({"method": "photometric", "lights": LIGHTS, "max_poor_fraction": -1}, r"^max_poor_fraction must be in 0\.\.1$"),
            ({"method": "photometric", "lights": [[1, 0], [1, 0, 1], [0, 1, 1]]}, "^photometric needs at least three"),
            ({"method": "photometric", "lights": [[0, 0, 0], [1, 0, 0], [0, 0, 1]]}, "^photometric needs at least three"),
            ({"method": "photometric", "lights": [0, [1, 0, 0], [0, 0, 1]]}, "^photometric needs at least three"),
            ({"method": "photometric", "lights": LIGHTS, "stability": 0},
             "^photometric solves normals directly without stability, kernel, strength or blur$"),
            ({"method": "photometric", "lights": LIGHTS, "input": ["a.png"]}, "^Supply one image per light$"),
            ({"tolerance": .2}, "^lights require method photometric$"),
            ({"ao_strength": -1}, r"^ao_strength must be in 0\.\.128$"),
            ({"rim_width": 65537}, r"^rim_width must be in 0\.\.65536$"),
            ({"stability": 1.01}, r"^stability must be in 0\.\.1$"),
            ({"emissive_threshold": 1.01}, r"^emissive_threshold must be in 0\.\.1$"),
            ({"preview": 1}, "^preview must be boolean$"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                litsprite.validate(options)

    def test_depth_grid_preserves_registration_at_exact_size_and_count_boundaries(self):
        cfg = {"model": "fixture-depth", "resolution": 700, "multiview": True}
        paths = [self.root / "a.png", self.root / "b.png"]
        atlas = self.root / "depth.png"
        image = Image.new("L", (64, 32), 60)
        image.paste(180, (32, 0, 64, 32))
        image.save(atlas)
        render = Mock(return_value=atlas)
        with patch("visual.depth_image", return_value=["fixture", 0]) as solve:
            maps = list(litsprite._depths(paths, (32, 32), cfg, self.root, render))
            self.assertEqual([m.shape for m in maps], [(32, 32)] * 2)
            np.testing.assert_allclose([m[0, 0] for m in maps], [60 / 255, 180 / 255], atol=1e-6)
            self.assertEqual(solve.call_args.kwargs, {"multiview": True})
            nodes = list(render.call_args.args[0].values())
            grid = next(node["inputs"] for node in nodes if node["class_type"] == "ImageGrid")
            self.assertEqual((grid["columns"], grid["cell_width"], grid["cell_height"]), (2, 32, 32))
            with self.assertRaisesRegex(ValueError, r"^multiview needs 2\.\.24"):
                list(litsprite._depths(paths * 12 + paths[:1], (32, 32), cfg, self.root, render))
            with self.assertRaisesRegex(ValueError, r"^multiview needs 2\.\.24"):
                list(litsprite._depths(paths, (31, 32), cfg, self.root, render))
            with self.assertRaisesRegex(ValueError, "^unexpected multiview depth grid size$"):
                list(litsprite._depths(paths, (33, 32), cfg, self.root, render))

    def test_stabilization_at_thirty_two_pixels_normalizes_warped_alpha(self):
        target = np.full((32, 32), .45, np.float32)
        prev = np.full_like(target, .5)
        alpha = np.ones_like(target)
        coverage = np.full_like(target, .5)
        guide = np.ones_like(target, dtype=np.uint8)
        last = np.zeros_like(guide)
        dis = Mock(calc=Mock(return_value=np.zeros((32, 32, 2), np.float32)))
        with patch.object(cv2, "DISOpticalFlow_create", return_value=dis):
            height = litsprite._stabilize(target, guide, alpha, (prev, last, coverage), .4)
        dis.calc.assert_called_once()
        np.testing.assert_allclose(height, .458, atol=1e-8)
        normals = np.tile([.3, .4, .7], (3, 5, 1)).astype(np.float32)
        visible = np.ones((3, 5), bool)
        visible[0, 0] = False
        integrated = litsprite._integrate(normals, visible)
        np.testing.assert_allclose(integrated[[0, 1, 2], [0, 2, 3]], [.62308395, .51979303, .60544986], atol=1e-6)

    def test_material_maps_preserve_alpha_and_exact_bevel_roughness_and_emissive(self):
        data = np.full((5, 5, 4), [40, 110, 190, 255], dtype=np.uint8)
        data[0, 0] = [210, 20, 150, 0]
        data[2, 2] = [130, 200, 220, 128]
        cfg = dict(litsprite.DEFAULTS, method="bevel", bevel=2., roughness_luma=.4, emissive_threshold=.3, stability=.4)
        actual, state = litsprite._frame(data, cfg, None, None)
        self.assertEqual([state[1][0, 2], state[1][2, 2]], [140, 102])
        np.testing.assert_array_equal(actual["albedo"], data)
        samples = {
            "normal": ([125, 215, 220, 255], [124, 131, 255, 128]),
            "height": ([169, 169, 169, 255], [255, 255, 255, 128]),
            "ao": ([242, 242, 242, 255], [255, 255, 255, 128]),
            "roughness": ([138, 138, 138, 255], [104, 104, 104, 128]),
            "emissive": ([35, 35, 35, 255], [157, 157, 157, 128]),
            "rim": ([191, 191, 191, 255], [0, 0, 0, 128]),
        }
        for name, expected in samples.items():
            np.testing.assert_array_equal(actual[name][[0, 2], [2, 2]], expected)
            self.assertEqual(actual[name][0, 0, 3], 0)
        fn = litsprite.normalmap.height_to_normals
        with patch.object(litsprite.normalmap, "height_to_normals", wraps=fn) as compute, \
                patch.object(litsprite, "_blur", wraps=litsprite._blur) as blur, np.errstate(divide="raise", invalid="raise"):
            values, _ = litsprite._frame(data, dict(litsprite.DEFAULTS, method="luminance", invert=True), None, None)
        self.assertEqual(compute.call_args.kwargs["tileable"], False)
        self.assertEqual(blur.call_args_list[0].args[2], .7)
        np.testing.assert_array_equal(values["emissive"][:, :, :3], 0)
        np.testing.assert_array_equal(values["height"][2, 2], [68, 68, 68, 128])
        with patch.object(litsprite.normalmap, "height_to_normals", wraps=fn) as compute:
            high, _ = litsprite._frame(data, dict(cfg, invert=True, roughness=1., roughness_luma=1.), None, None)
        self.assertEqual(compute.call_args.args[0][0, 0], 1.)
        np.testing.assert_array_equal(high["roughness"][0, 2], [255, 255, 255, 255])

    def test_photometric_solve_fit_and_preview_receipts_stay_registered(self):
        paths = []
        colors = [(10, 40, 80, 200), (20, 70, 130, 200), (90, 100, 210, 200)]
        for i, color in enumerate(colors):
            path = self.root / f"lamp-{i}.png"
            im = Image.new("RGBA", (3, 3), color)
            im.putpixel((0, 0), (0, 0, 0, 0))
            im.save(path)
            paths.append(path)
        albedo, normals, depth = litsprite._photometric(paths, LIGHTS)
        np.testing.assert_array_equal(albedo[1, 1], [90, 106, 216, 200])
        np.testing.assert_allclose(normals[1, 1], [.12551704, .35662255, .92577857], atol=1e-7)
        np.testing.assert_allclose(depth[1, 1], .47041154, atol=1e-6)
        render = Mock(side_effect=AssertionError("photometric lighting is CPU-only"))
        job = {"input": [p.name for p in paths], "method": "photometric", "lights": LIGHTS,
               "convention": "directx", "invert": True, "tolerance": .02, "preview": True}

        def preview(dest, script):
            self.assertEqual(script, "litsprite_scene.py")
            (dest / "light-left.png").touch()
            (dest / "light-right.png").touch()

        dest = self.root / "report"
        with patch("spatial.run_blender", side_effect=preview), patch("capacity.threads", return_value=6) as threads:
            report_path = litsprite.litsprite(job, dest, self.root.joinpath, render)
        threads.assert_called_once_with(8)
        actual = json.loads(report_path.read_text())
        self.assertEqual((actual["size"], actual["count"], actual["space"], actual["height"], actual["alpha"],
                          actual["physical_pbr"], actual["preview_threads"], actual["fit"]),
                         ([3, 3], 1, "tangent", "white is high", "straight", False, 6, "fit.json"))
        self.assertEqual(actual["frames"][0]["source"], [p.name for p in paths])
        self.assertEqual(actual["frames"][0]["maps"]["normal"], "normal/0000.png")
        with Image.open(dest / "normal/0000.png") as normal:
            self.assertEqual(normal.getpixel((1, 1)), (111, 173, 246, 200))
        fit = json.loads((dest / "fit.json").read_text())
        self.assertEqual((fit["visible"], fit["no_signal"], fit["poor_fraction"]), (8, 0, 0.))
        self.assertAlmostEqual(fit["rms"], .0139281880)
        np.testing.assert_allclose(fit["rms_by_light"], [.0077179526, .0215775128, .0075383983], atol=1e-8)
        with Image.open(dest / "residual.png") as residual:
            self.assertEqual(residual.getpixel((1, 1)), 4)

    def test_fit_counts_no_signal_and_nonphotometric_loads_rgb_as_opaque(self):
        source = self.root / "source.png"
        Image.new("RGB", (3, 3), (0, 0, 0)).save(source)
        dest = self.root / "result"
        lit = litsprite.litsprite({"input": "source.png", "method": "bevel"}, dest, self.root.joinpath, None)
        self.assertEqual(json.loads(lit.read_text())["frames"][0]["maps"]["normal"], "normal.png")
        with Image.open(dest / "normal.png") as image:
            self.assertEqual(image.getpixel((1, 1))[3], 255)
        albedo = np.full((3, 3, 4), [10, 10, 10, 255], np.uint8)
        normals = np.full_like(albedo, [128, 128, 255, 255])
        _, poor, rec = litsprite._residual([source] * 3, LIGHTS, albedo, normals, 1.)
        np.testing.assert_array_equal(poor, True)
        self.assertEqual((rec["no_signal"], rec["visible"], rec["poor_fraction"]), (9, 9, 1.))
        np.testing.assert_allclose(litsprite._linear(np.array([10, 128], dtype=np.uint8)),
                                   [10 / 255 / 12.92, .2158605], atol=1e-7)
        lit_dark = self.root / "low-light.png"
        Image.new("RGB", (3, 3), (10, 10, 10)).save(lit_dark)
        estimated, _, _ = litsprite._photometric([source, source, lit_dark], LIGHTS)
        np.testing.assert_array_equal(estimated[1, 1], [10, 10, 10, 255])

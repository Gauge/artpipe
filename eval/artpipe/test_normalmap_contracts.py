"""Height format decoding, exact tangent-space slopes and normal output receipts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import normalmap


class NormalMapContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_validation_preserves_exact_defaults_and_companion_formats(self):
        self.assertEqual(normalmap._parse({}), {"strength": 2., "form": 1., "convention": "opengl", "kernel": "scharr",
                                               "invert": False, "tileable": True, "preview": True, "quantize": 0})
        self.assertEqual(normalmap._parse({"quantize": 127})["quantize"], 127)
        for options, detail in (
            ([], "^normalmap job must be a mapping$"), ({"tileable": 1}, "^tileable must be a boolean$"),
            ({"preview": "yes"}, "^preview must be a boolean$"), ({"quantize": 128}, r"^quantize must be an integer in 0\.\.127$"),
            ({"ktx2": "fixture"}, "^ktx2 must be one of"), ({"image_formats": []}, "^image_formats must be a non-empty list"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, detail):
                normalmap.validate(options)

    def test_height_loader_distinguishes_gray_alpha_binary_and_numeric_tiff(self):
        samples = {
            "LA": (Image.new("LA", (3, 3), (73, 0)), 73 / 255),
            "1": (Image.new("1", (3, 3), 1), 1.),
            "I;16": (Image.fromarray(np.full((3, 3), 32768, np.uint16)), 32768 / 65535),
            "I": (Image.fromarray(np.tile(np.array([0, 32768, 65535], np.int32), (3, 1))), 32768 / 65535),
            "F": (Image.fromarray(np.tile(np.array([-.25, .375, 1.5], np.float32), (3, 1))), .375),
        }
        for mode, (image, expected) in samples.items():
            with self.subTest(mode=mode):
                path = self.root / "height.tiff"
                image.save(path)
                height, actual_mode, source = normalmap.load_height(path)
                self.assertEqual((actual_mode, source, height.shape), (mode, "grayscale", (3, 3)))
                self.assertAlmostEqual(height[1, 1], expected, places=10)
                if mode in ("I", "F"):
                    self.assertEqual((height[1, 0], height[1, 2]), (0., 1.))
        path = self.root / "rgb.png"
        Image.new("RGB", (3, 3), (0, 255, 0)).save(path)
        height, mode, kind = normalmap.load_height(path)
        self.assertEqual((mode, kind), ("RGB", "luminance_heuristic"))
        np.testing.assert_allclose(height, .7152)
        Image.new("L", (3, 2), 0).save(path)
        with self.assertRaisesRegex(ValueError, "^height image must be at least 3x3 pixels$"):
            normalmap.load_height(path)
        for data, detail in (
            (np.full((3, 3), -1, np.int32), r"^integer height image values must lie in \[0, 65535\]$"),
            (np.full((3, 3), np.nan, np.float32), "^float height image contains non-finite values$"),
        ):
            path = self.root / "invalid.tiff"
            Image.fromarray(data).save(path)
            with self.assertRaisesRegex(ValueError, detail):
                normalmap.load_height(path)

    def test_derivative_kernels_wrap_and_strength_conventions(self):
        field = np.array([[0., .2, .4], [.15, .45, .65], [.3, .8, 1.]])
        dx, dy = normalmap.gradients(field, "sobel", False)
        np.testing.assert_allclose(dx, [[.1125, .2125, .1], [.1625, .2625, .1], [.225, .325, .1]], atol=1e-12)
        np.testing.assert_allclose(dy, [[.0875, .1125, .125], [.1875, .2625, .3], [.1, .15, .175]], atol=1e-12)
        dx, dy = normalmap.gradients(field)
        np.testing.assert_allclose(dx[0], [-.1, .2375, -.1375], atol=1e-12)
        np.testing.assert_allclose(dy[:, 0], [-.1125, .20625, -.09375], atol=1e-12)
        nx, ny, nz = normalmap.height_to_normals(field, .5, "opengl", "sobel", tileable=False)[1, 1]
        np.testing.assert_allclose([nx, ny, nz], [-.12904581, .12904581, .98320616], atol=1e-8)
        np.testing.assert_allclose(normalmap.height_to_normals(field, convention="directx", kernel="sobel",
                                                               tileable=False)[1, 1],
                                   [-.42152021, -.42152021, .80289565], atol=1e-8)
        np.testing.assert_array_equal(normalmap.height_to_normals(field, strength=0)[1, 1], [0., 0., 1.])
        np.testing.assert_array_equal(normalmap.height_to_normals(field, strength=1e-320)[1, 1, 2:], [1.])
        low = np.tile(np.array([0., 2**-53, 2**-52]), (3, 1))
        n = normalmap.height_to_normals(low, strength=2**53, invert=True, kernel="sobel", tileable=False)
        np.testing.assert_allclose(n[1, 0], [1 / np.sqrt(5), 0., 2 / np.sqrt(5)], atol=1e-12)
        for data, kwargs, detail in (
            (np.zeros((2, 3)), {}, "^height field must be a 2D array of at least 3x3$"),
            (np.full((3, 3), np.nan), {}, "^height field must contain only finite values$"),
            (field, {"kernel": "bad"}, "^kernel must be 'scharr' or 'sobel'$"),
            (field, {"tileable": 1}, "^tileable must be a boolean$"),
        ):
            with self.subTest(kwargs=kwargs, shape=data.shape), self.assertRaisesRegex(ValueError, detail):
                normalmap.gradients(data, **kwargs)

    def test_encoder_rejects_bad_arrays_and_rounds_tangent_bytes(self):
        np.testing.assert_array_equal(normalmap.encode_normals(np.array([[[-1., 0., 1.], [.25, -.5, .75]]])),
                                      [[[0, 128, 255], [159, 64, 223]]])
        with self.assertRaisesRegex(ValueError, r"^normals must have shape \(H, W, 3\)$"):
            normalmap.encode_normals(np.zeros((3, 3, 2)))
        with self.assertRaisesRegex(ValueError, "^normals must be finite$"):
            normalmap.encode_normals(np.full((1, 1, 3), np.inf))

    def test_a_cutout_gets_a_round_body(self):
        rows, cols = np.mgrid[:96, :96] - 47.5
        disc = np.hypot(rows, cols) < 40
        rgba = np.full((96, 96, 4), 120, np.uint8)
        rgba[..., 3] = disc * 255
        Image.fromarray(rgba).save(self.root / "ball.png")
        Image.fromarray(np.where(disc[..., None], 120, 250).astype(np.uint8).repeat(3, 2)).save(self.root / "plain.png")
        noise = np.random.default_rng(3).integers(0, 255, (96, 96, 3), np.uint8)
        Image.fromarray(noise).save(self.root / "full.png")
        Image.fromarray(((cols + 48) * 2.6).astype(np.uint8)).save(self.root / "depth.png")

        def run(**job):
            path = normalmap.normalmap(job, self.root, self.root.joinpath, None)
            form = json.loads((self.root / "normalmap.json").read_text())["form"]
            return np.asarray(Image.open(path), float) / 127.5 - 1, form

        for name in ("ball.png", "plain.png"):  # +X right, +Y up
            with self.subTest(name=name):
                n, form = run(input=name)
                self.assertEqual(form, "silhouette")
                self.assertLess(n[48, 20, 0], -.3)
                self.assertGreater(n[48, 75, 0], .3)
                self.assertGreater(n[20, 48, 1], .3)
                self.assertGreater(n[48, 48, 2], .98)
                self.assertGreater(n[2, 2, 2], .98)
        for job in ({"form": 0}, {"tileable": True}):
            with self.subTest(job=job):
                n, form = run(input="ball.png", **job)
                self.assertEqual(form, "none")
                self.assertGreater(n[48, 20, 2], .98)
        self.assertEqual(run(input="full.png")[1], "none")
        self.assertEqual(run(input="full.png", depth="depth.png")[1], "depth")
        n, form = run(input="ball.png", depth="depth.png")
        self.assertEqual(form, "silhouette and depth")
        self.assertLess(n[48, 48, 0], -.1)  # the surface comes nearer to the right
        # Few grey steps inside the outline and a dark ground outside: no terraces, no rim lit from the wrong side.
        steps = np.where(disc, 200 + ((cols + 48) // 12), 10).astype(np.uint8)
        Image.fromarray(steps).save(self.root / "steps.png")
        n = run(input="ball.png", depth="steps.png")[0]
        self.assertLess(np.abs(np.diff(n[48, 24:72, 0])).max(), .3)
        self.assertGreater(n[48, 85, 0], .2)
        Image.new("L", (9, 9)).save(self.root / "small.png")
        with self.assertRaisesRegex(ValueError, "depth must have the size of input"):
            run(input="ball.png", depth="small.png")
        for form in (-1, 5, True, "1"):
            with self.subTest(form=form), self.assertRaisesRegex(ValueError, "form must be"):
                normalmap.validate({"input": "ball.png", "form": form})

    def test_entry_writes_repeat_check_and_linear_delivery_receipts(self):
        source = self.root / "source.png"
        Image.new("L", (513, 3), 96).save(source)
        folder = self.root / "output"
        folder.mkdir()
        job = {"input": source.name, "strength": .75, "convention": "directx", "image_formats": ["webp"]}
        with patch("webformats.emit_image_companions") as policy:
            path = normalmap.normalmap(job, folder, self.root.joinpath, None)
            policy.assert_called_once_with(job, path, color_space="linear", normal_mode=True)
        self.assertEqual(path.name, "normal.png")
        with Image.open(path) as image:
            self.assertEqual((image.size, image.getpixel((0, 0))), ((513, 3), (128, 128, 255)))
        with Image.open(folder / "repeat-check.png") as preview:
            self.assertEqual((preview.size, preview.getpixel((1023, 5))), ((1024, 6), (128, 128, 255)))
        meta = (folder / "normalmap.json").read_text()
        self.assertEqual(meta.splitlines()[1], '  "image": "normal.png",')
        self.assertEqual(json.loads(meta), {"image": "normal.png", "size": {"w": 513, "h": 3}, "source_mode": "L",
                                            "height_source": "grayscale", "physical_pbr": False, "space": "tangent",
                                            "convention": "directx", "y_axis": "+Y down", "form": "none", "strength": .75,
                                            "kernel": "scharr", "quantize": 0, "invert": False, "tileable": True,
                                            "note": "Derived from grayscale height values via finite-difference slopes."})

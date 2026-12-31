import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from PIL import Image
from capabilities.phototile import plan, run


class PhotoTileTests(unittest.TestCase):
    def test_srgb_and_rectification_roundtrip_preserve_dark_channels(self):
        inputs = np.array([0., 1., 10., .04045 * 255, 28., 255.], dtype=np.float32)
        result = run.linear(inputs)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, [0., .00030352698, .0030352698, .003130805,
                                            .011612245, 1.], atol=2e-9, rtol=0)
        self.assertEqual(result[3], np.float32(.04045) / np.float32(12.92))
        source = np.repeat(np.arange(12, dtype=np.uint8).reshape(3, 4)[..., None], 3, axis=-1)
        corners = [[0, 0], [3, 0], [3, 2], [0, 2]]
        np.testing.assert_array_equal(run.rectify(source, corners, (4, 3), np.ones(3)), source)
        for bad in ([[-1, 0], *corners[1:]], [[0, 0], [4, 0], *corners[2:]],
                    [[0, 0], corners[1], [3, 3], corners[3]]):
            with self.assertRaisesRegex(ValueError, "^Corner outside image$"):
                run.rectify(source, bad, (4, 3), np.ones(3))

    def test_uneven_light_is_taken_out_and_a_stain_stays(self):
        rng = np.random.default_rng(3)
        flat = np.full((96, 128, 3), (150, 120, 90), float) + rng.normal(0, 4, (96, 128, 1))
        flat[20:44, 90:114] = (60, 50, 45)
        x = np.linspace(1, .45, 128)[None, :, None]
        shown = 255 * np.clip(run.linear(flat) * x, 0, 1) ** (1 / 2.2)
        shown = shown.round().astype("uint8")
        even, fall = run.even_light(shown)
        apart = [np.abs(np.median(a[50:, :20], axis=(0, 1)) - np.median(a[50:, -20:], axis=(0, 1))).max() for a in (shown, even)]
        self.assertLess(apart[1], apart[0] / 5)
        self.assertLess(even[25:40, 95:110].mean(), .6 * even[60:].mean())
        self.assertAlmostEqual(fall, 1 / .45, delta=.35)

    def test_a_large_photo_is_averaged_not_skipped(self):
        fine = np.zeros((240, 240, 3), np.uint8)
        fine[:, ::2] = 255                                      # stripes far finer than the tile can show
        corners = [[0, 0], [239, 0], [239, 239], [0, 239]]
        self.assertLess(run.rectify(fine, corners, (50, 50), np.ones(3))[5:-5, 5:-5].std(), 25)

    def test_glare_threshold_crossed_registration_and_capture_asset(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = Image.new("RGBA", (5, 4), (10, 10, 10, 255))
            a.putpixel((1, 1), (255, 255, 255, 180))
            a.save(root / "input.png")
            b = Image.new("RGBA", (5, 4), (10, 10, 10, 255))
            b.putpixel((2, 1), (215, 215, 215, 9))
            b.save(root / "crossed.png")
            step = {"input": "input.png", "corners": [[0, 0], [3, 0], [3, 3], [0, 3]],
                    "metres": [.4, .4], "ppm": 10, "reference": [0, 0, 2, 1, 10, 10, 10]}
            for options, expected in (({}, (255, 255, 255)), (
                {"crossed": "crossed.png", "glare": 40, "crossed_corners": [[1, 0], [4, 0], [4, 3], [1, 3]]},
                (215, 215, 215),
            )):
                with self.subTest(options=options), patch.object(run.visual, "tile", return_value=root / "tile.png"):
                    path = run.run(dict(step, **options), root, root.joinpath, None)
                    self.assertEqual(path, root / "tile.png")
                    with Image.open(root / "glare.png") as mask, Image.open(root / "crop.png") as rgb:
                        self.assertEqual(mask.getbbox(), (1, 1, 2, 2))
                        self.assertEqual(rgb.getpixel((1, 1)), expected)
                        self.assertEqual(rgb.getpixel((3, 3)), (10, 10, 10))
                    self.assertEqual(json.loads((root / "capture.json").read_text()), {
                        "metres": [.4, .4], "pixels": [4, 4], "ppm": 10, "linear_gains": [1., 1., 1.],
                        "outside_rim_pixels": [0, 0, 0, 0], "glare_pixels": 1, "quadrant_luma_range": (expected[0] - 10) / 4,
                    })
            understated = Image.new("RGB", (5, 4), (10, 10, 10))
            understated.putpixel((3, 3), (106, 106, 106))
            understated.save(root / "input.png")
            with patch.object(run.visual, "tile", return_value=path):
                run.run(dict(step, glare=106), root, root.joinpath, None)
            self.assertEqual(json.loads((root / "capture.json").read_text())["quadrant_luma_range"], 24.)
            with Image.open(root / "glare.png") as mask:
                self.assertEqual(mask.getbbox(), (3, 3, 4, 4))
            self.assertEqual(run.asset(step, path, {"capture": "fixture"}), {
                "schema": run.asset25d.VERSION, "pixels_per_unit": 10, "pivot": None,
                "pages": [{"image": "tile.png", "size": [4, 4], "alpha": "opaque", "maps": {}}],
                "frames": [{"page": 0, "rect": [0, 0, 4, 4]}], "directions": [], "clips": [],
                "provenance": {"capture": "fixture"},
            })
            for reference in ([4, 3, 2, 2, 10, 10, 10], [0, 0, 1, 1, 10, 10, 10]):
                a.putpixel((0, 0), (0, 20, 30, 255))
                a.save(root / "input.png")
                with self.assertRaisesRegex(ValueError, "^Missing or black reference channel$"):
                    run.run(dict(step, reference=reference), root, root.joinpath, None)

    def test_lighting_capture_writes_normals_and_known_mask_and_rejects_nan(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (4, 4), (28, 35, 66)).save(root / "input.png")
            step = {"input": "input.png", "corners": [[0, 0], [3, 0], [3, 3], [0, 3]],
                    "metres": [.4, .4], "ppm": 10, "lights": [{"input": "light.png"}]}
            normal = np.broadcast_to(np.uint8([128, 128, 255]), (4, 4, 3))
            capture = {"sample_count": 3}

            def solve(actual_step, dest, resolve, rectify):
                self.assertEqual(actual_step, step)
                raw = np.broadcast_to(np.uint8([28, 35, 66]), (4, 4, 3))
                known = Image.new("L", (4, 4), 255)
                known.putpixel((3, 2), 0)
                known.save(dest / "known.png")
                np.testing.assert_array_equal(rectify(raw), raw)
                return raw, normal, None, capture

            with patch("surface_capture.solve", side_effect=solve), \
                    patch.object(run.visual, "tile", return_value=root / "tile.png"):
                run.run(step, root, root.joinpath, None)
                with Image.open(root / "normal.png") as normals, Image.open(root / "glare.png") as mask:
                    self.assertEqual(normals.getpixel((3, 2)), (128, 128, 255))
                    self.assertEqual(mask.getbbox(), (3, 2, 4, 3))
                report = json.loads((root / "capture.json").read_text())
                self.assertEqual((report["capture"], report["glare_pixels"]), (capture, 1))
                capture["bad"] = float("nan")
                with self.assertRaisesRegex(ValueError, "Out of range float values"):
                    run.run(step, root, root.joinpath, None)

    def test_repeat_checks_size_and_both_opposite_edges(self):
        step = {"metres": [.4, .3], "ppm": 10}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tile.png"
            for size, changed, expected in (
                ((4, 3), None, True), ((4, 4), None, False),
                ((4, 3), (1, 0), False), ((4, 3), (0, 1), False),
            ):
                bitmap = Image.new("RGB", size, (20, 40, 60))
                if changed:
                    bitmap.putpixel(changed, (2, 4, 6))
                bitmap.save(path)
                self.assertEqual(run.measure(step, path), {"repeat": expected})
            bitmap = Image.new("RGB", (4, 3), (20, 40, 60))
            bitmap.putpixel((2, 1), (2, 4, 6))
            bitmap.save(path)
            self.assertEqual(run.measure(step, path), {"repeat": True})

    def test_periodic_sine_is_repeatable_but_border_dots_are_not(self):
        step = {"metres": [6.4, 6.4], "ppm": 10}
        y, x = np.mgrid[:64, :64]
        gray = np.rint(127.5 + 127.5 * np.sin(2 * np.pi * x / 64) * np.cos(2 * np.pi * y / 64)).astype(np.uint8)
        periodic = Image.fromarray(np.repeat(gray[..., None], 3, axis=2))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tile.png"
            periodic.save(path)
            self.assertEqual(run.measure(step, path), {"repeat": True})
            for changed in ((32, 0), (0, 32)):
                with self.subTest(changed=changed):
                    seamy = Image.new("RGB", (64, 64), (20, 40, 60))
                    seamy.putpixel(changed, (200, 100, 50))
                    seamy.save(path)
                    self.assertEqual(run.measure(step, path), {"repeat": False})

    def test_visual_tile_output_is_accepted_by_repeat_measure(self):
        source = np.broadcast_to(
            np.linspace(120, 130, 64, dtype=np.uint8)[None, :, None], (48, 64, 3),
        ).copy()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(source).save(root / "input.png")
            path = run.visual.tile({"input": "input.png"}, root, root.joinpath)
            with Image.open(path) as image:
                step = {"metres": [image.width / 10, image.height / 10], "ppm": 10}
            self.assertEqual(run.measure(step, path), {"repeat": True})

    def test_the_ground_beyond_the_wall_does_not_come_back_at_every_repeat(self):
        """Corners a pixel or two outside the wall must not leave a line at the border of the tile."""
        rng = np.random.default_rng(5)
        wall = np.full((240, 320, 3), (190, 120, 90), np.uint8)
        wall[::40] = wall[1::40] = wall[2::40] = (215, 210, 200)
        wall = np.clip(wall + rng.normal(0, 5, wall.shape), 0, 255).astype(np.uint8)
        photo = np.full((280, 360, 3), (20, 60, 110), np.uint8)
        photo[20:260, 20:340] = wall
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            Image.fromarray(photo).save(dest / "photo.png")
            step = dict(input="photo.png", corners=[[18, 19], [341, 18], [342, 261], [19, 262]], metres=[1.6, 1.2], ppm=200)
            plan.validate(step)
            path = run.run(step, dest, dest.joinpath, None)
            with Image.open(path) as im:
                tile = np.asarray(im.convert("RGB")).astype(int)
        # Red leads blue on the wall, blue leads red on the ground.
        for edge in (tile[0], tile[-1], tile[:, 0], tile[:, -1]):
            self.assertGreater((edge[:, 0] - edge[:, 2]).min(), -10)

    @patch.dict(sys.modules, {"scipy.fft": None})
    def test_scale_gain_pair_and_seams(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            for w, h in [(15, 12), (8, 17)]:
                a = Image.new("RGB", (w, h), (100, 90, 80))
                a.save(dest / "cross.png")
                a.putpixel((3, 4), (255, 255, 255))
                a.save(dest / "photo.png")
                step = dict(input="photo.png", crossed="cross.png", glare=40,
                            corners=[[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]],
                            metres=[w/10, h/10], ppm=10, reference=[0, 0, 2, 2, 128, 128, 128])
                plan.validate(step)
                path = run.run(step, dest, dest.joinpath, None)
                self.assertTrue(run.measure(step, path)["repeat"])
                with Image.open(dest / "crop.png") as crop, Image.open(dest / "glare.png") as mask:
                    self.assertEqual(crop.getpixel((3, 4)), (128, 128, 128))
                    self.assertEqual(mask.getbbox(), (3, 4, 4, 5))
                with self.assertRaises(ValueError):
                    plan.validate(dict(step, corners=step["corners"][::-1]))


class PhotoTileExampleTests(unittest.TestCase):
    def test_example_prints_one_runnable_job_and_generates_the_exact_test_card(self):
        script = Path(plan.__file__).with_name("example.py")
        settings = json.loads(script.with_name("manifest.json").read_text())["example"]
        with TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            paths = []
            for _ in range(2):
                ran = subprocess.run([sys.executable, str(script)], cwd=scratch, text=True, capture_output=True, check=True)
                self.assertEqual(ran.stderr, "")
                doc = json.loads(ran.stdout)
                self.assertEqual(ran.stdout, json.dumps(doc, separators=(",", ":")) + "\n")
                relative = Path(doc["input"])
                self.assertEqual((relative.parent.parent, relative.name), (Path("data/artpipe/tmp"), "sample.png"))
                self.assertEqual(doc, dict(goal="phototile", seed=17, **(settings | {"input": str(relative)})))
                self.assertIsNone(plan.validate(doc))
                paths.append(relative)
                with Image.open(scratch / relative) as image:
                    self.assertEqual((image.mode, image.size), ("RGB", (128, 96)))
                    expected = np.random.default_rng(17).integers(64, 180, (96, 128, 3), dtype=np.uint8)
                    expected[:4, :4] = [130, 125, 110]
                    expected[42:46, 38:48] = 255
                    np.testing.assert_array_equal(image, expected)
            self.assertNotEqual(*paths)

    def test_manifest_declares_scipy_used_by_outside_rim(self):
        import registry

        self.assertIn("scipy", registry.PLUGINS["phototile"]["needs"]["packages"])
        self.assertIn("scipy", registry.needs({"kind": "phototile"})["packages"])

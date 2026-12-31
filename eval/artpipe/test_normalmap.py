"""Self-contained offline math and validation tests for tools/artpipe/normalmap.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import normalmap  # noqa: E402
import visual  # noqa: E402


class NormalmapValidationTests(unittest.TestCase):
    def test_module_contract_strings(self):
        self.assertIsInstance(normalmap.FIELDS, str)
        self.assertIsInstance(normalmap.REQUIRED, str)
        fields = set(normalmap.FIELDS.split())
        required = set(normalmap.REQUIRED.split())
        self.assertEqual(required, {"input"})
        self.assertTrue(required.issubset(fields))
        self.assertTrue({"input", "strength", "convention"}.issubset(fields))
        self.assertTrue(callable(normalmap.validate))
        self.assertTrue(callable(normalmap.normalmap))

    def test_valid_configs_and_lightweight_preflight(self):
        valid_jobs = [
            {"input": "@does_not_exist_yet"},
            {"id": "n1", "kind": "normalmap", "seed": 42, "input": "missing/path.png"},
            {"strength": 0},
            {"strength": 0.0, "convention": "opengl", "kernel": "scharr"},
            {"strength": 4.5, "convention": "directx", "kernel": "sobel"},
            {"invert": True, "tileable": False, "preview": False},
        ]
        for job in valid_jobs:
            with self.subTest(job=job):
                normalmap.validate(job)

    def test_invalid_strength_rejected(self):
        bad_strengths = [
            -0.001,
            -10,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            "2.0",
            None,
            [2.0],
        ]
        for strength in bad_strengths:
            with self.subTest(strength=strength):
                with self.assertRaises(ValueError):
                    normalmap.validate({"input": "h.png", "strength": strength})

    def test_invalid_options_rejected(self):
        bad_jobs = [
            "not-a-dict",
            {"input": "h.png", "convention": "vulkan"},
            {"input": "h.png", "convention": "OpenGL"},
            {"input": "h.png", "convention": 1},
            {"input": "h.png", "kernel": "prewitt"},
            {"input": "h.png", "invert": 1},
            {"input": "h.png", "tileable": "true"},
            {"input": "h.png", "preview": 0},
            {"input": "h.png", "unexpected_key": 123},
        ]
        for job in bad_jobs:
            with self.subTest(job=job):
                with self.assertRaises(ValueError):
                    normalmap.validate(job)

    def test_recipe_schema_and_luminance_heuristic_caveat(self):
        recipe_path = ROOT / "workflows/artpipe/normalmap.json"
        doc = json.loads(recipe_path.read_text())
        self.assertIsInstance(doc, dict)
        self.assertIsInstance(doc.get("steps"), list)
        desc = str(doc.get("description", "")).lower()
        self.assertIn("luminance", desc)
        self.assertIn("heuristic", desc)

        steps = doc["steps"]
        self.assertGreaterEqual(len(steps), 3)
        kinds = [s["kind"] for s in steps]
        self.assertIn("texture", kinds)
        self.assertIn("tile", kinds)
        self.assertIn("normalmap", kinds)

        by_id = {}
        for s in steps:
            self.assertNotIn(s["id"], by_id)
            by_id[s["id"]] = s

        tile_step = next(s for s in steps if s["kind"] == "tile")
        nm_step = next(s for s in steps if s["kind"] == "normalmap")
        self.assertTrue(tile_step["input"].startswith("@"))
        self.assertIn(tile_step["input"][1:], by_id)
        self.assertEqual(nm_step["input"], "@" + tile_step["id"])
        normalmap.validate(nm_step)


class NormalmapMathTests(unittest.TestCase):
    def _bump_height(self, size=64):
        y, x = np.mgrid[0:size, 0:size]
        cy = cx = (size - 1) / 2.0
        sigma = size / 6.0
        return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma**2))

    def test_flat_height_produces_canonical_flat_normal(self):
        flat = np.full((16, 16), 0.37, dtype=np.float64)
        for convention in ("opengl", "directx"):
            normals = normalmap.height_to_normals(
                flat, strength=3.0, convention=convention
            )
            rgb = normalmap.encode_normals(normals)
            self.assertTrue(np.all(rgb[:, :, 0] == 128))
            self.assertTrue(np.all(rgb[:, :, 1] == 128))
            self.assertTrue(np.all(rgb[:, :, 2] == 255))

    def test_zero_strength_produces_flat_normal(self):
        bump = self._bump_height(32)
        for convention in ("opengl", "directx"):
            rgb = normalmap.encode_normals(
                normalmap.height_to_normals(bump, strength=0.0, convention=convention)
            )
            self.assertTrue(np.all(rgb == np.array([128, 128, 255], dtype=np.uint8)))

    def test_bump_orientation_opengl_vs_directx(self):
        size = 65
        c = size // 2
        offset = 8
        bump = self._bump_height(size)

        gl = normalmap.height_to_normals(bump, strength=4.0, convention="opengl")
        dx = normalmap.height_to_normals(bump, strength=4.0, convention="directx")

        np.testing.assert_allclose(np.linalg.norm(gl, axis=-1), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(dx, axis=-1), 1.0, atol=1e-12)
        self.assertTrue(np.all(gl[:, :, 2] > 0.0))

        np.testing.assert_allclose(gl[:, :, 0], dx[:, :, 0], atol=1e-12)
        np.testing.assert_allclose(gl[:, :, 2], dx[:, :, 2], atol=1e-12)
        np.testing.assert_allclose(gl[:, :, 1], -dx[:, :, 1], atol=1e-12)
        np.testing.assert_allclose(gl[c, c], [0.0, 0.0, 1.0], atol=1e-12)

        self.assertLess(gl[c, c - offset, 0], -0.05)
        self.assertGreater(gl[c, c + offset, 0], 0.05)
        self.assertGreater(gl[c - offset, c, 1], 0.05)
        self.assertLess(dx[c - offset, c, 1], -0.05)
        self.assertLess(gl[c + offset, c, 1], -0.05)
        self.assertGreater(dx[c + offset, c, 1], 0.05)

        rgb_gl = normalmap.encode_normals(gl)
        rgb_dx = normalmap.encode_normals(dx)
        self.assertLess(int(rgb_gl[c, c - offset, 0]), 128)
        self.assertGreater(int(rgb_gl[c, c + offset, 0]), 128)
        self.assertGreater(int(rgb_gl[c - offset, c, 1]), 128)
        self.assertLess(int(rgb_dx[c - offset, c, 1]), 128)
        self.assertTrue(np.all(rgb_gl[:, :, 2] >= 128))
        self.assertTrue(np.all(rgb_dx[:, :, 2] >= 128))

    def test_exact_linear_ramp_derivative_scharr_and_sobel(self):
        y, x = np.mgrid[0:24, 0:24]
        ax, ay = 0.02, -0.015
        ramp = 0.5 + ax * (x - 12) + ay * (y - 12)
        strength = 3.5

        expected = np.array([-strength * ax, strength * ay, 1.0], dtype=np.float64)
        expected /= np.linalg.norm(expected)

        for kernel in ("scharr", "sobel"):
            with self.subTest(kernel=kernel):
                normals = normalmap.height_to_normals(
                    ramp,
                    strength=strength,
                    convention="opengl",
                    kernel=kernel,
                    tileable=False,
                )
                interior = normals[2:-2, 2:-2]
                np.testing.assert_allclose(
                    interior, np.broadcast_to(expected, interior.shape), atol=1e-12
                )

    def test_tileable_periodic_shift_equivariance(self):
        size = 48
        y, x = np.mgrid[0:size, 0:size]
        h = (
            0.5
            + 0.25 * np.sin(2.0 * np.pi * x / size)
            + 0.20 * np.cos(2.0 * np.pi * (2 * y - x) / size)
        )
        base = normalmap.encode_normals(
            normalmap.height_to_normals(h, strength=3.0, tileable=True)
        )
        for dy, dx in ((7, 13), (24, 0), (0, 31), (-5, 19)):
            rolled_h = np.roll(np.roll(h, dy, axis=0), dx, axis=1)
            rolled_n = normalmap.encode_normals(
                normalmap.height_to_normals(rolled_h, strength=3.0, tileable=True)
            )
            expected = np.roll(np.roll(base, dy, axis=0), dx, axis=1)
            self.assertTrue(np.array_equal(rolled_n, expected))

    def test_strength_monotonicity_and_extreme_finite_stability(self):
        bump = self._bump_height(33)
        n_low = normalmap.height_to_normals(bump, strength=0.5)
        n_mid = normalmap.height_to_normals(bump, strength=2.0)
        n_high = normalmap.height_to_normals(bump, strength=8.0)

        self.assertGreater(n_low[16, 12, 2], n_mid[16, 12, 2])
        self.assertGreater(n_mid[16, 12, 2], n_high[16, 12, 2])

        for extreme in (1e-150, 1e150, 1e300):
            n = normalmap.height_to_normals(bump, strength=extreme)
            self.assertTrue(np.all(np.isfinite(n)))
            np.testing.assert_allclose(np.linalg.norm(n, axis=-1), 1.0, atol=1e-12)

    def test_invert_flips_xy_preserves_z(self):
        bump = self._bump_height(33)
        n0 = normalmap.height_to_normals(bump, strength=2.5, invert=False)
        n1 = normalmap.height_to_normals(bump, strength=2.5, invert=True)
        np.testing.assert_allclose(n1[:, :, 0], -n0[:, :, 0], atol=1e-12)
        np.testing.assert_allclose(n1[:, :, 1], -n0[:, :, 1], atol=1e-12)
        np.testing.assert_allclose(n1[:, :, 2], n0[:, :, 2], atol=1e-12)


class NormalmapStepTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp")
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def test_step_runs_offline_on_grayscale_and_16bit_and_rgb_pngs(self):
        size = 32
        y, x = np.mgrid[0:size, 0:size]
        wave = 0.5 + 0.4 * np.sin(2.0 * np.pi * x / size) * np.cos(
            2.0 * np.pi * y / size
        )

        gray_path = self.work / "height8.png"
        gray_u8 = np.floor(wave * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(gray_u8, mode="L").save(gray_path)

        rgb_gray_path = self.work / "height8_rgb.png"
        Image.fromarray(np.stack([gray_u8] * 3, axis=-1), mode="RGB").save(
            rgb_gray_path
        )

        gray16_path = self.work / "height16.png"
        gray_u16 = np.floor(wave * 65535.0 + 0.5).astype(np.uint16)
        Image.fromarray(gray_u16).save(gray16_path)

        def no_render(*_args):
            raise AssertionError("normalmap must be pure CPU and never call render")

        dest8 = self.work / "out8"
        out8 = normalmap.normalmap(
            {"input": str(gray_path), "strength": 2.5, "convention": "opengl"},
            dest8,
            Path,
            no_render,
        )
        self.assertEqual(out8, dest8 / "normal.png")
        self.assertTrue(out8.is_file())
        self.assertTrue((dest8 / "repeat-check.png").is_file())
        meta8 = json.loads((dest8 / "normalmap.json").read_text())
        self.assertEqual(meta8["height_source"], "grayscale")
        self.assertFalse(meta8["physical_pbr"])
        self.assertEqual(meta8["convention"], "opengl")
        self.assertEqual(meta8["size"], {"w": size, "h": size})

        dest_rgb = self.work / "out_rgb"
        out_rgb = normalmap.normalmap(
            {
                "input": str(rgb_gray_path),
                "strength": 2.5,
                "convention": "opengl",
                "preview": False,
            },
            dest_rgb,
            Path,
            no_render,
        )
        self.assertFalse((dest_rgb / "repeat-check.png").exists())
        meta_rgb = json.loads((dest_rgb / "normalmap.json").read_text())
        self.assertEqual(meta_rgb["height_source"], "luminance_heuristic")
        self.assertFalse(meta_rgb["physical_pbr"])
        self.assertTrue(
            np.array_equal(
                np.asarray(Image.open(out8)), np.asarray(Image.open(out_rgb))
            )
        )

        dest16 = self.work / "out16"
        out16 = normalmap.normalmap(
            {"input": str(gray16_path), "strength": 2.5, "convention": "directx"},
            dest16,
            Path,
            no_render,
        )
        meta16 = json.loads((dest16 / "normalmap.json").read_text())
        self.assertEqual(meta16["height_source"], "grayscale")
        self.assertEqual(meta16["convention"], "directx")
        arr16 = np.asarray(Image.open(out16))
        self.assertEqual(arr16.shape, (size, size, 3))
        self.assertEqual(arr16.dtype, np.uint8)
        self.assertTrue(np.all(arr16[:, :, 2] >= 128))

    def test_too_small_image_rejected(self):
        tiny = self.work / "tiny.png"
        Image.new("L", (2, 2), 128).save(tiny)
        with self.assertRaises(ValueError):
            normalmap.normalmap(
                {"input": str(tiny)}, self.work / "out_tiny", Path, None
            )

    def test_synthetic_rgba_fixture(self):
        w, h = 24, 16
        y, x = np.mgrid[0:h, 0:w]
        rgba = np.stack(
            [
                np.clip(40 + 8 * x, 0, 255),
                np.clip(50 + 10 * y, 0, 255),
                np.clip(120 + 3 * (x - y), 0, 255),
                np.full((h, w), 200),
            ],
            axis=-1,
        ).astype(np.uint8)
        sample = self.work / "sample_rgba.png"
        Image.fromarray(rgba, mode="RGBA").save(sample)

        dest = self.work / "out_rgba"
        out = normalmap.normalmap(
            {"input": str(sample), "strength": 1.5, "convention": "opengl"},
            dest,
            Path,
            lambda *_a: (_ for _ in ()).throw(AssertionError("no render")),
        )
        meta = json.loads((dest / "normalmap.json").read_text())
        self.assertEqual(meta["source_mode"], "RGBA")
        self.assertEqual(meta["height_source"], "luminance_heuristic")
        self.assertFalse(meta["physical_pbr"])
        with Image.open(out) as im:
            self.assertEqual(im.mode, "RGB")
            self.assertEqual(im.size, (w, h))
            arr = np.asarray(im)
            self.assertTrue(np.all(arr[:, :, 2] >= 128))

    def test_tile_to_normalmap_offline_chain(self):
        size = 48
        y, x = np.mgrid[0:size, 0:size]
        r = np.clip(90 + 2 * x + 40 * np.sin(x / 5.0), 0, 255).astype(np.uint8)
        g = np.clip(80 + 2 * y + 35 * np.cos(y / 6.0), 0, 255).astype(np.uint8)
        b = np.clip(110 + (x + y) // 2, 0, 255).astype(np.uint8)
        src = self.work / "swatch.png"
        Image.fromarray(np.stack([r, g, b], axis=-1)).save(src)

        tile_dest = self.work / "seamless"
        tile_dest.mkdir()
        # The fixed-size path of materialset and phototile needs NumPy only. The search for whole periods needs SciPy.
        with mock.patch.dict(sys.modules, {"scipy.fft": None}):
            tiled = visual.tile({"kind": "tile", "input": str(src)}, tile_dest, Path, preserve_size=True)

        nm_dest = self.work / "normal"
        out = normalmap.normalmap(
            {
                "kind": "normalmap",
                "input": str(tiled),
                "strength": 2.0,
                "convention": "opengl",
            },
            nm_dest,
            Path,
            lambda *_a: (_ for _ in ()).throw(AssertionError("no render")),
        )
        self.assertEqual(out, nm_dest / "normal.png")
        self.assertTrue((nm_dest / "repeat-check.png").is_file())
        meta = json.loads((nm_dest / "normalmap.json").read_text())
        self.assertEqual(meta["height_source"], "luminance_heuristic")
        self.assertFalse(meta["physical_pbr"])
        with Image.open(out) as im:
            arr = np.asarray(im)
            self.assertEqual(arr.shape, (size, size, 3))
            self.assertTrue(np.all(arr[:, :, 2] >= 128))


if __name__ == "__main__":
    unittest.main()

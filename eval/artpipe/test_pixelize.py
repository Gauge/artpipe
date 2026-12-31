"""Self-contained offline tests for tools/artpipe/pixelize.py."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from picture_choice import KLEIN  # noqa: E402
import pixelize  # noqa: E402


def _no_render(*_args):
    raise AssertionError("pixelize must be pure CPU and never call render")


def _make_antialiased_sprite(path, canvas=(128, 128), halo_rgb=(255, 255, 255)):
    """Draw a synthetic anti-aliased multi-color RGBA sprite with a matted halo and stray dust."""
    w, h = canvas
    # Draw crisp high-res interior mask & colors at 2x then downsample with LANCZOS for true AA.
    hi_w, hi_h = w * 2, h * 2
    rgb_img = Image.new("RGB", (hi_w, hi_h), halo_rgb)
    alpha_img = Image.new("L", (hi_w, hi_h), 0)
    dr = ImageDraw.Draw(rgb_img)
    da = ImageDraw.Draw(alpha_img)

    # Outer shield body (crimson)
    pad_x, pad_y = hi_w // 5, hi_h // 6
    box = [pad_x, pad_y, hi_w - pad_x, hi_h - pad_y]
    dr.ellipse(box, fill=(210, 48, 56))
    da.ellipse(box, fill=255)

    # Upper inner band (cobalt blue)
    inner = [hi_w // 3, hi_h // 4, hi_w - hi_w // 3, hi_h // 2 + hi_h // 10]
    dr.rectangle(inner, fill=(44, 102, 206))
    da.rectangle(inner, fill=255)

    # Center emblem (warm gold)
    cx, cy = hi_w // 2, hi_h // 2
    rx, ry = hi_w // 10, hi_h // 10
    diamond = [(cx, cy - ry), (cx + rx, cy), (cx, cy + ry), (cx - rx, cy)]
    dr.polygon(diamond, fill=(242, 198, 58))
    da.polygon(diamond, fill=255)

    # Downsample with smooth filter and soft alpha feather to simulate anti-aliased cutout halo.
    rgb_aa = rgb_img.resize((w, h), Image.Resampling.LANCZOS)
    alpha_aa = alpha_img.resize((w, h), Image.Resampling.LANCZOS).filter(
        ImageFilter.GaussianBlur(radius=1.2)
    )

    rgb_arr = np.asarray(rgb_aa, dtype=np.float64)
    a_arr = np.asarray(alpha_aa, dtype=np.uint8)
    # Contaminate semi-transparent border pixels with halo_rgb (un-premultiplied cutout fringe).
    fringe = (a_arr > 0) & (a_arr < 250)
    t = a_arr[fringe].astype(np.float64)[:, None] / 255.0
    halo_vec = np.array(halo_rgb, dtype=np.float64)[None, :]
    rgb_arr[fringe] = np.clip(t * rgb_arr[fringe] + (1.0 - t) * halo_vec, 0, 255)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.floor(rgb_arr + 0.5).astype(np.uint8)
    rgba[:, :, 3] = a_arr

    # Inject dirty RGB under fully transparent pixels to confirm zero-RGB cleanup.
    rgba[0:6, 0:6, :3] = halo_rgb
    rgba[0:6, 0:6, 3] = 0

    # Inject detached semi-transparent cutout dust in a corner (no solid core nearby).
    rgba[4:10, w - 10 : w - 4, :3] = halo_rgb
    rgba[4:10, w - 10 : w - 4, 3] = 170

    Image.fromarray(rgba, mode="RGBA").save(path, format="PNG")
    return rgba


def _make_pixel_grid_sprite(path, grid=(32, 32), scale=4, shift=(0, 0), blur=0.0):
    """Build a synthetic pixel-art sprite scaled by an integer grid factor with optional shift/blur."""
    gw, gh = grid
    rng = np.random.default_rng(123)
    palette = np.array(
        [
            [32, 36, 58],
            [216, 68, 72],
            [64, 152, 224],
            [244, 204, 82],
        ],
        dtype=np.uint8,
    )
    base = np.zeros((gh, gw, 4), dtype=np.uint8)
    for y in range(4, gh - 4):
        for x in range(4, gw - 4):
            if (x - gw / 2) ** 2 + (y - gh / 2) ** 2 <= (min(gw, gh) * 0.36) ** 2:
                idx = int((x * 3 + y * 5 + int(rng.integers(0, 2))) % len(palette))
                base[y, x, :3] = palette[idx]
                base[y, x, 3] = 255

    up = np.repeat(np.repeat(base, scale, axis=0), scale, axis=1)
    sx, sy = shift
    if sx or sy:
        up = np.roll(np.roll(up, sy, axis=0), sx, axis=1)
    img = Image.fromarray(up, mode="RGBA")
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    img.save(path, format="PNG")
    return base


class PixelizeValidationTests(unittest.TestCase):
    def test_windows_palettes_keep_first_colour(self):
        with tempfile.TemporaryDirectory() as folder:
            for ext, data in (("hex", "112233"), ("gpl", "17 34 51"), ("json", '["#112233"]')):
                path = Path(folder) / ("palette." + ext)
                path.write_bytes((data + "\r\n").encode("utf-8-sig"))
                self.assertEqual(pixelize.load_palette_file(path), ["#112233"])

    def test_module_contract_strings(self):
        self.assertIsInstance(pixelize.FIELDS, str)
        self.assertIsInstance(pixelize.REQUIRED, str)
        fields = set(pixelize.FIELDS.split())
        required = set(pixelize.REQUIRED.split())
        self.assertEqual(required, {"input"})
        self.assertTrue(required.issubset(fields))
        self.assertTrue(
            {
                "input",
                "size",
                "sampler",
                "palette",
                "colors",
                "alpha_threshold",
                "defringe",
                "outline",
                "upscale",
            }.issubset(fields)
        )
        self.assertTrue(callable(pixelize.validate))
        self.assertTrue(callable(pixelize.pixelize))

    def test_valid_configs_and_lightweight_preflight(self):
        valid_jobs = [
            {"input": "@does_not_exist"},
            {"id": "p1", "kind": "pixelize", "seed": 7, "input": "missing/sprite.png"},
            {"input": "a.png", "size": 32, "sampler": "mode", "colors": 16},
            {"input": "a.png", "size": [48, 32], "sampler": "median", "upscale": 4},
            {"input": "a.png", "palette": ["#112233", "#AABBCC"], "outline": "#000000"},
            {"input": "a.png", "palette": "input/pal.hex", "alpha_threshold": 200, "defringe": False},
        ]
        for job in valid_jobs:
            with self.subTest(job=job):
                pixelize.validate(job)

    def test_invalid_configs_rejected(self):
        bad_jobs = [
            "not-a-dict",
            {"input": "a.png", "unexpected": 1},
            {"input": "a.png", "size": 0},
            {"input": "a.png", "size": -32},
            {"input": "a.png", "size": True},
            {"input": "a.png", "size": [32]},
            {"input": "a.png", "size": [32, 0]},
            {"input": "a.png", "size": [32.0, 32]},
            {"input": "a.png", "sampler": "bilinear"},
            {"input": "a.png", "palette": ["#112233"], "colors": 8},
            {"input": "a.png", "palette": []},
            {"input": "a.png", "palette": ["#123"]},
            {"input": "a.png", "palette": "   "},
            {"input": "a.png", "colors": 0},
            {"input": "a.png", "colors": 257},
            {"input": "a.png", "colors": True},
            {"input": "a.png", "colors": None},
            {"input": "a.png", "alpha_threshold": 0},
            {"input": "a.png", "alpha_threshold": 256},
            {"input": "a.png", "alpha_threshold": 0.5},
            {"input": "a.png", "defringe": 1},
            {"input": "a.png", "outline": "000000"},
            {"input": "a.png", "upscale": 0},
            {"input": "a.png", "upscale": 33},
            {"input": "a.png", "upscale": 2.0},
            {"input": "a.png", "seed": -1},
        ]
        for job in bad_jobs:
            with self.subTest(job=job):
                with self.assertRaises(ValueError):
                    pixelize.validate(job)


class PixelizeMathTests(unittest.TestCase):
    def test_oklab_srgb_roundtrip_exact(self):
        rng = np.random.default_rng(99)
        corners = np.array(
            [
                [0, 0, 0],
                [255, 255, 255],
                [255, 0, 0],
                [0, 255, 0],
                [0, 0, 255],
                [255, 255, 0],
                [0, 255, 255],
                [255, 0, 255],
                [128, 128, 128],
            ],
            dtype=np.uint8,
        )
        samples = np.vstack([corners, rng.integers(0, 256, size=(256, 3), dtype=np.uint8)])
        back = pixelize.oklab_to_srgb(pixelize.srgb_to_oklab(samples))
        self.assertTrue(np.array_equal(samples, back))

    def test_quantize_uses_oklab_nearest_neighbor(self):
        # Verify quantize_oklab selects the closest palette entry in Oklab space.
        # Target (110, 120, 40) vs two candidates chosen so Oklab and RGB Euclidean disagree.
        target = np.array([[[110, 120, 40, 255]]], dtype=np.uint8)
        pal = np.array([[150, 95, 40], [80, 130, 95]], dtype=np.uint8)
        d_lab = np.sum((pixelize.srgb_to_oklab(target[0, 0, :3]) - pixelize.srgb_to_oklab(pal)) ** 2, axis=1)
        expected_idx = int(np.argmin(d_lab))
        out = pixelize.quantize_oklab(target, pal)
        self.assertTrue(np.array_equal(out[0, 0, :3], pal[expected_idx]))

    def test_cell_sampler_mode_and_median_avoid_bilinear_blending(self):
        # 4x4 cell with 12 red pixels and 4 blue pixels must stay pure red (no purple blend).
        cell = np.zeros((4, 4, 4), dtype=np.uint8)
        cell[:, :, :3] = [220, 20, 20]
        cell[:, :, 3] = 255
        cell[0, :, :3] = [20, 20, 220]
        grid = pixelize.resolve_target_grid(cell, 1)
        for sampler in ("mode", "median"):
            with self.subTest(sampler=sampler):
                snapped = pixelize.downscale_grid(cell, grid, sampler=sampler)
                self.assertTrue(np.array_equal(snapped[0, 0], np.array([220, 20, 20, 255], dtype=np.uint8)))

    def test_grid_detection_recovers_crisp_blurred_and_shifted_grids(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as td:
            work = Path(td)
            for name, grid, scale, shift, blur in (
                ("crisp_32", (32, 32), 4, (0, 0), 0.0),
                ("crisp_48", (48, 32), 3, (0, 0), 0.0),
                ("shifted_32", (32, 32), 4, (2, 1), 0.0),
                ("blurred_32", (32, 32), 4, (0, 0), 0.6),
            ):
                with self.subTest(name=name):
                    p = work / f"{name}.png"
                    _make_pixel_grid_sprite(p, grid=grid, scale=scale, shift=shift, blur=blur)
                    rgba = np.asarray(Image.open(p).convert("RGBA"), dtype=np.uint8)
                    detected = pixelize.detect_grid(rgba)
                    self.assertTrue(detected["detected"])
                    self.assertEqual((detected["w"], detected["h"]), grid)
                    self.assertEqual(int(round(detected["cell_w"])), scale)
                    self.assertEqual(int(round(detected["cell_h"])), scale)

            # Smooth non-pixel-art sprite falls back gracefully to default 64px max side.
            smooth = work / "smooth.png"
            _make_antialiased_sprite(smooth, canvas=(160, 120), halo_rgb=(255, 255, 255))
            rgba_smooth = np.asarray(Image.open(smooth).convert("RGBA"), dtype=np.uint8)
            fallback = pixelize.detect_grid(rgba_smooth)
            self.assertFalse(fallback["detected"])
            self.assertEqual((fallback["w"], fallback["h"]), (64, 48))


class PixelizeStepTests(unittest.TestCase):
    def test_gray16_picture_and_palette_keep_midtones(self):
        src = self.work / "gris.png"
        pixels = np.full((16, 16), 32768, np.uint16)
        pixels[:, 8:] = 65535
        Image.fromarray(pixels).save(src)
        palette = ["#808080", "#ffffff"]
        with self.subTest("picture"):
            out = pixelize.pixelize({"input": src, "size": 16, "palette": palette}, self.work, Path, _no_render)
            with Image.open(out) as image:
                self.assertEqual(image.convert("L").getextrema(), (128, 255))
        with self.subTest("palette"):
            self.assertEqual(pixelize.load_palette_file(src), palette)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp")
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def _assert_clean_pixel_art(self, img_path, expected_size, allowed_hex_palette, forbidden_hex=()):
        with Image.open(img_path) as im:
            self.assertEqual(im.mode, "RGBA")
            self.assertEqual(im.size, expected_size)
            arr = np.asarray(im, dtype=np.uint8)

        alpha = arr[:, :, 3]
        unique_alpha = set(int(v) for v in np.unique(alpha))
        self.assertTrue(unique_alpha.issubset({0, 255}), f"non-binary alpha: {unique_alpha}")
        self.assertIn(255, unique_alpha, "output has no opaque pixels")

        # Zero hidden RGB bleed under transparent pixels.
        transparent = alpha == 0
        if np.any(transparent):
            self.assertTrue(np.all(arr[transparent, :3] == 0), "non-zero RGB under alpha=0")

        # Every opaque pixel must strictly belong to the allowed palette.
        opaque_rgb = arr[alpha == 255, :3]
        allowed_set = {c.lower() for c in allowed_hex_palette}
        forbidden_set = {c.lower() for c in forbidden_hex}
        seen = {f"#{int(r):02x}{int(g):02x}{int(b):02x}" for r, g, b in np.unique(opaque_rgb, axis=0)}
        self.assertTrue(
            seen.issubset(allowed_set),
            f"unexpected colors outside palette: {sorted(seen - allowed_set)}",
        )
        self.assertTrue(
            seen.isdisjoint(forbidden_set),
            f"halo/forbidden colors leaked into opaque pixels: {sorted(seen & forbidden_set)}",
        )
        return arr

    def test_antialiased_sprite_exact_sizes_fixed_palette_and_zero_halo(self):
        src = self.work / "shield_aa.png"
        # Use bright neon-green halo so any halo leakage would be unmistakable.
        _make_antialiased_sprite(src, canvas=(128, 128), halo_rgb=(0, 255, 0))
        fixed = ["#d23038", "#2c66ce", "#f2c63a", "#00ff00"]

        for label, size_arg, expected_wh, sampler in (
            ("square_32_mode", 32, (32, 32), "mode"),
            ("square_48_median", 48, (48, 48), "median"),
            ("rect_40x24_mode", [40, 24], (40, 24), "mode"),
        ):
            with self.subTest(label=label):
                dest = self.work / label
                out = pixelize.pixelize(
                    {
                        "input": str(src),
                        "size": size_arg,
                        "sampler": sampler,
                        "palette": fixed,
                        "alpha_threshold": 128,
                        "defringe": True,
                    },
                    dest,
                    Path,
                    _no_render,
                )
                self.assertEqual(out, dest / "pixel.png")
                self.assertFalse((dest / "preview.png").exists())
                # Even though #00ff00 is in the palette, defringe must prevent any halo pixel
                # from snapping to #00ff00 and must drop the detached corner dust.
                arr = self._assert_clean_pixel_art(
                    out,
                    expected_wh,
                    allowed_hex_palette=fixed,
                    forbidden_hex=("#00ff00",),
                )
                # Top-right corner had detached semi-transparent dust; must be fully transparent.
                self.assertTrue(np.all(arr[0:3, -3:, 3] == 0))
                meta = json.loads((dest / "pixelize.json").read_text())
                self.assertEqual(meta["size"], {"w": expected_wh[0], "h": expected_wh[1]})
                self.assertIsNone(meta["preview"])

    def test_a_small_coloured_thing_keeps_a_colour_of_its_own(self):
        grey = np.repeat(np.tile(np.linspace(20, 235, 32).astype(np.uint8), 32)[:, None], 3, 1)
        for size in (4, 6, 8, 12):
            pixels = grey.copy()
            pixels[:size] = (170, 70, 60)
            palette = np.asarray(pixelize.kmeans_oklab_palette(pixels, 6)).astype(int)
            self.assertGreater((palette[:, 0] - palette[:, 1]).max(), 60, size)

    def test_auto_oklab_kmeans_palette_and_determinism(self):
        src = self.work / "shield_white_halo.png"
        _make_antialiased_sprite(src, canvas=(160, 160), halo_rgb=(255, 255, 255))

        job = {
            "input": str(src),
            "size": 32,
            "colors": 3,
            "seed": 777,
            "upscale": 4,
        }
        dest_a = self.work / "det_a"
        dest_b = self.work / "det_b"
        out_a = pixelize.pixelize(job, dest_a, Path, _no_render)
        out_b = pixelize.pixelize(job, dest_b, Path, _no_render)

        # Exact byte-for-byte determinism across runs with the same seed.
        self.assertEqual(out_a.read_bytes(), out_b.read_bytes())
        self.assertEqual((dest_a / "preview.png").read_bytes(), (dest_b / "preview.png").read_bytes())
        self.assertEqual((dest_a / "pixelize.json").read_text(), (dest_b / "pixelize.json").read_text())

        meta = json.loads((dest_a / "pixelize.json").read_text())
        self.assertEqual(meta["palette_source"], "auto")
        self.assertLessEqual(len(meta["palette"]), 3)
        pixel_arr = self._assert_clean_pixel_art(
            out_a,
            (32, 32),
            allowed_hex_palette=meta["palette"],
            forbidden_hex=("#ffffff",),
        )

        # Verify exact 4x integer nearest-neighbor upscale in preview.png.
        preview_path = dest_a / "preview.png"
        self.assertTrue(preview_path.is_file())
        with Image.open(preview_path) as pim:
            self.assertEqual(pim.size, (128, 128))
            self.assertEqual(pim.mode, "RGBA")
            preview_arr = np.asarray(pim, dtype=np.uint8)
        expected_up = np.repeat(np.repeat(pixel_arr, 4, axis=0), 4, axis=1)
        self.assertTrue(np.array_equal(preview_arr, expected_up))
        self.assertEqual(meta["preview"], "preview.png")
        self.assertEqual(meta["preview_size"], {"w": 128, "h": 128})

    def test_palette_file_formats_hex_gpl_json_and_png(self):
        src = self.work / "sprite_pal.png"
        _make_antialiased_sprite(src, canvas=(96, 96), halo_rgb=(0, 0, 0))
        colors = ["#1b1b2f", "#d23038", "#2c66ce", "#f2c63a"]

        hex_file = self.work / "pal.hex"
        hex_file.write_text("; sample palette\n1b1b2f\n#D23038\n#2c66ce\nf2c63a\n", encoding="utf-8")

        gpl_file = self.work / "pal.gpl"
        gpl_file.write_text(
            "GIMP Palette\nName: Test\n# comment\n"
            "27 27 47 Dark\n210 48 56 Red\n44 102 206 Blue\n242 198 58 Gold\n",
            encoding="utf-8",
        )

        json_file = self.work / "pal.json"
        json_file.write_text(json.dumps({"palette": colors}), encoding="utf-8")

        png_file = self.work / "pal.png"
        swatch = np.array(
            [[[27, 27, 47, 255], [210, 48, 56, 255], [44, 102, 206, 255], [242, 198, 58, 255]]],
            dtype=np.uint8,
        )
        Image.fromarray(swatch, mode="RGBA").save(png_file, format="PNG")

        outputs = []
        for idx, pal_path in enumerate((hex_file, gpl_file, json_file, png_file)):
            with self.subTest(palette=pal_path.name):
                dest = self.work / f"pal_out_{idx}"
                out = pixelize.pixelize(
                    {"input": str(src), "size": 32, "palette": str(pal_path)},
                    dest,
                    Path,
                    _no_render,
                )
                arr = self._assert_clean_pixel_art(out, (32, 32), allowed_hex_palette=colors)
                outputs.append(arr)

        # All four palette formats represent the same colors and must yield identical pixels.
        for arr in outputs[1:]:
            self.assertTrue(np.array_equal(outputs[0], arr))

    def test_outline_on_an_opaque_picture_follows_the_subject_or_says_that_it_cannot(self):
        rgb = np.full((64, 64, 4), 255, np.uint8)
        rgb[..., :3] = (70, 155, 160)
        rgb[44:50, 30:64, :3] = (35, 78, 80)               # the subject's shadow on the backdrop
        rgb[20:44, 20:40, :3] = (200, 60, 60)
        busy = rgb.copy()
        busy[..., :3] = np.random.default_rng(1).integers(0, 255, (8, 8, 3)).repeat(8, 0).repeat(8, 1)
        for name, picture in (("plain", rgb), ("busy", busy)):
            Image.fromarray(picture).save(self.work / f"{name}.png")
            dest = self.work / name
            out = pixelize.pixelize({"input": str(self.work / f"{name}.png"), "size": 64, "outline": "#ff00ff"},
                                    dest, Path, _no_render)
            drawn = (np.asarray(Image.open(out))[..., :3] == (255, 0, 255)).all(-1)
            if name == "plain":
                want = np.zeros((64, 64), bool)
                want[19, 20:40] = want[44, 20:40] = want[20:44, 19] = want[20:44, 40] = True
                np.testing.assert_array_equal(drawn, want)
                self.assertEqual(pixelize.warnings(dest), [])
            else:
                self.assertFalse(drawn.any())
                self.assertIn("No outline", pixelize.warnings(dest)[0])

    def test_one_pixel_four_connected_outline_and_upscale(self):
        # 16x16 grid with a centered 4x4 opaque square.
        rgba = np.zeros((16, 16, 4), dtype=np.uint8)
        rgba[6:10, 6:10] = [200, 60, 60, 255]
        src = self.work / "square.png"
        Image.fromarray(rgba, mode="RGBA").save(src, format="PNG")

        dest = self.work / "outlined"
        outline_hex = "#141018"
        out = pixelize.pixelize(
            {
                "input": str(src),
                "size": 16,
                "palette": ["#c83c3c"],
                "outline": outline_hex,
                "upscale": 3,
            },
            dest,
            Path,
            _no_render,
        )
        arr = self._assert_clean_pixel_art(out, (16, 16), allowed_hex_palette=["#c83c3c", outline_hex])
        # Interior 4x4 stays crimson.
        self.assertTrue(np.all(arr[6:10, 6:10] == np.array([200, 60, 60, 255], dtype=np.uint8)))
        # Cardinal 1px border gets exact outline color.
        outline_rgba = np.array([20, 16, 24, 255], dtype=np.uint8)
        self.assertTrue(np.all(arr[5, 6:10] == outline_rgba))
        self.assertTrue(np.all(arr[10, 6:10] == outline_rgba))
        self.assertTrue(np.all(arr[6:10, 5] == outline_rgba))
        self.assertTrue(np.all(arr[6:10, 10] == outline_rgba))
        # Diagonal corners remain transparent (4-connected outline).
        for y, x in ((5, 5), (5, 10), (10, 5), (10, 10)):
            self.assertTrue(np.array_equal(arr[y, x], np.array([0, 0, 0, 0], dtype=np.uint8)))

        # Upscaled preview is exact 3x nearest neighbor (48x48).
        preview = np.asarray(Image.open(dest / "preview.png"), dtype=np.uint8)
        self.assertEqual(preview.shape, (48, 48, 4))
        self.assertTrue(np.array_equal(preview, np.repeat(np.repeat(arr, 3, axis=0), 3, axis=1)))

    def test_auto_grid_step_end_to_end_and_edge_cases(self):
        # End-to-end auto grid detection without specifying size.
        grid_src = self.work / "auto_grid.png"
        _make_pixel_grid_sprite(grid_src, grid=(32, 32), scale=4, blur=0.5)
        dest_auto = self.work / "out_auto"
        out_auto = pixelize.pixelize(
            {"input": str(grid_src), "colors": 4, "seed": 42},
            dest_auto,
            Path,
            _no_render,
        )
        meta = json.loads((dest_auto / "pixelize.json").read_text())
        self.assertTrue(meta["grid"]["detected"])
        self._assert_clean_pixel_art(out_auto, (32, 32), allowed_hex_palette=meta["palette"])

        # Opaque RGB input works cleanly.
        rgb_src = self.work / "opaque_rgb.png"
        Image.new("RGB", (64, 32), (90, 140, 190)).save(rgb_src, format="PNG")
        dest_rgb = self.work / "out_rgb"
        out_rgb = pixelize.pixelize(
            {"input": str(rgb_src), "size": 32, "colors": 4},
            dest_rgb,
            Path,
            _no_render,
        )
        arr_rgb = self._assert_clean_pixel_art(out_rgb, (32, 16), allowed_hex_palette=["#5a8cbe"])
        self.assertTrue(np.all(arr_rgb[:, :, 3] == 255))

        # Fully transparent input (or all alpha below threshold) fails cleanly.
        empty_src = self.work / "empty.png"
        Image.new("RGBA", (32, 32), (100, 100, 100, 60)).save(empty_src, format="PNG")
        with self.assertRaises(ValueError):
            pixelize.pixelize(
                {"input": str(empty_src), "size": 16, "alpha_threshold": 128},
                self.work / "out_empty",
                Path,
                _no_render,
            )

        # Higher alpha_threshold shrinks soft-edged silhouette cleanly.
        soft_src = self.work / "soft_thresh.png"
        _make_antialiased_sprite(soft_src, canvas=(128, 128), halo_rgb=(255, 255, 255))
        lo_out = pixelize.pixelize(
            {"input": str(soft_src), "size": 32, "alpha_threshold": 32, "colors": 4},
            self.work / "thresh_lo",
            Path,
            _no_render,
        )
        hi_out = pixelize.pixelize(
            {"input": str(soft_src), "size": 32, "alpha_threshold": 230, "colors": 4},
            self.work / "thresh_hi",
            Path,
            _no_render,
        )
        lo_opaque = int((np.asarray(Image.open(lo_out))[:, :, 3] == 255).sum())
        hi_opaque = int((np.asarray(Image.open(hi_out))[:, :, 3] == 255).sum())
        self.assertGreater(lo_opaque, hi_opaque)
        self.assertGreater(hi_opaque, 0)


class PixelizeRegistrationTests(unittest.TestCase):
    def test_cpu_dependencies(self):
        import steer

        self.assertEqual(steer.runtime_packages([{"kind": "pixelize"}]), ["PIL", "numpy"])

    def _cli(self, *args):
        import main
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["art.py", *args]), contextlib.redirect_stdout(out):
            self.assertEqual(main.cli(), 0, out.getvalue())
        result = json.loads(out.getvalue())
        self.assertEqual(out.getvalue(), json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
        return result

    def test_describe_route_and_recipe_plan(self):
        desc = self._cli("describe", "pixelize", "--full")
        self.assertTrue(desc["ok"])
        spec = desc["step_fields"]["pixelize"]
        self.assertEqual(spec["required"], ["input"])
        self.assertEqual(
            spec["fields"],
            [
                "input",
                "size",
                "sampler",
                "palette",
                "colors",
                "alpha_threshold",
                "defringe",
                "outline",
                "upscale",
                "indexed",
            ],
        )

        rt = self._cli("route", "pixel", "--full")
        self.assertTrue(rt["ok"])
        self.assertEqual(rt["steps"], ["prop"])
        self.assertEqual([n["goal"] for n in rt["next_steps"]], ["cutout", "pixelize"])
        self.assertEqual(rt["brief"]["engine"], "?")

        rt_single = self._cli("route", "pixelize", "--full")
        self.assertTrue(rt_single["ok"])
        self.assertEqual(rt_single["guides"], ["docs/artpipe/kinds/pixelize.md"])

        planned_recipe = self._cli("plan", "workflows/artpipe/pixel.json")
        self.assertTrue(planned_recipe["ok"])
        self.assertEqual([s["kind"] for s in planned_recipe["steps"]], ["prop", "cutout", "pixelize"])

        planned_goal = self._cli(
            "plan",
            json.dumps(
                {
                    "goal": "pixel",
                    "prompt": "A wooden shield with iron rim",
                    **KLEIN,
                }
            ),
        )
        self.assertTrue(planned_goal["ok"])
        self.assertEqual([s["kind"] for s in planned_goal["steps"]], ["prop"])
        self.assertEqual([n["goal"] for n in planned_goal["next_steps"]], ["cutout", "pixelize"])

    def test_palette_slot_binding_and_step_palette_chaining(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as td:
            work = Path(td)
            sprite = work / "sprite.png"
            pal = work / "pal.hex"
            _make_antialiased_sprite(sprite, canvas=(64, 64))
            pal.write_text("#1b1b2f\n#d23038\n#2c66ce\n#f2c63a\n", encoding="utf-8")

            rel_sprite = sprite.relative_to(ROOT).as_posix()
            rel_pal = pal.relative_to(ROOT).as_posix()

            # Template binding works for both $sprite and $pal, and chaining @p1/pixelize.json validates.
            job = {
                "steps": [
                    {"id": "p1", "kind": "pixelize", "input": "$sprite", "size": 32, "palette": "$pal"},
                    {
                        "id": "p2",
                        "kind": "pixelize",
                        "input": "$sprite",
                        "size": 32,
                        "palette": "@p1/pixelize.json",
                        "upscale": 2,
                    },
                ]
            }
            planned = self._cli(
                "plan",
                json.dumps(job),
                "--inputs",
                json.dumps({"sprite": rel_sprite, "pal": rel_pal}),
            )
            self.assertTrue(planned["ok"])
            self.assertEqual(planned["needs"], ["cpu"])
            self.assertEqual(planned["steps"][0]["palette"], rel_pal)
            self.assertEqual(planned["steps"][1]["palette"], "@p1/pixelize.json")


if __name__ == "__main__":
    unittest.main()

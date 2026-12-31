"""Tests for binomial-LLR pixel-grid detection in `layer_fill_flat_pixel.detect_fill_style`."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "artpipe"))

import layer_fill_flat_pixel as lffp  # noqa: E402


def _make_pixel_sprite(cw: int, ch: int, scale: int, *, banded: bool = False) -> np.ndarray:
    rng = np.random.default_rng(7)
    pal = np.array([[28, 36, 52], [92, 134, 178], [218, 178, 92], [184, 62, 54], [64, 148, 96]], dtype=np.uint8)
    if banded:
        # Horizontal-banded pixel scene (like sea/sky/planks): low rx, high ry, exact grid!
        grid = np.zeros((ch, cw, 3), dtype=np.uint8)
        for y in range(ch):
            grid[y, :] = pal[y % len(pal)]
        # Small foreground sprite in center so rx is nonzero (~4%)
        grid[ch // 3 : 2 * ch // 3, cw // 2 - 4 : cw // 2 + 4] = pal[3]
    else:
        idx = rng.integers(0, len(pal), size=(ch, cw))
        grid = pal[idx]
    return np.repeat(np.repeat(grid, scale, axis=0), scale, axis=1)


class GridDetectTests(unittest.TestCase):
    def test_banded_lossless_pixel_art_keeps_its_grid(self):
        img = _make_pixel_sprite(96, 72, scale=4, banded=True)
        st = lffp.detect_fill_style(img)
        self.assertEqual(st["style_mode"], "pixel_art", st)
        self.assertEqual(st["grid_size"], 4)
        self.assertEqual(st["grid_offset"], [0, 0])
        self.assertEqual(st["grid_clarity"], "clear")

    def test_upscaled_by_3_and_cropped_finds_exact_offset(self):
        img3 = _make_pixel_sprite(64, 64, scale=3)
        cropped = img3[1:, 2:]  # grid boundaries now lie at x % 3 == 1, y % 3 == 2
        st = lffp.detect_fill_style(cropped)
        self.assertEqual(st["style_mode"], "pixel_art", st)
        self.assertEqual(st["grid_size"], 3)
        self.assertEqual(st["grid_offset"], [1, 2])

    def test_jpeg_compressed_pixel_art_keeps_grid(self):
        img = _make_pixel_sprite(64, 64, scale=8)
        buf = io.BytesIO()
        Image.fromarray(img, "RGB").save(buf, format="JPEG", quality=75)
        buf.seek(0)
        jpg = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
        st = lffp.detect_fill_style(jpg)
        self.assertEqual(st["style_mode"], "pixel_art", st)
        self.assertEqual(st["grid_size"], 8)
        self.assertLessEqual(st["grid_evidence"]["off_grid_share"], lffp.GRID_OFF_SHARE_CLEAR_MAX)

    def test_woven_pattern_saved_as_jpeg_is_not_pixel_art(self):
        y, x = np.mgrid[:512, :512]
        fold = 0.85 + 0.15 * np.sin(x / 65.0 + y / 95.0)
        warp = np.array([155, 70, 60], dtype=np.float32)
        weft = np.array([215, 200, 175], dtype=np.float32)
        for period in (4, 6, 8):
            over = (((x // period) ^ (y // period)) & 1) == 0
            px = (x % period) / float(period)
            py = (y % period) / float(period)
            shade = 0.65 + 0.35 * np.sin(np.pi * np.where(over, px, py))
            weave = np.clip(np.where(over[..., None], warp, weft) * (shade * fold)[..., None], 0, 255).astype(np.uint8)
            for quality in (75, 90):
                buf = io.BytesIO()
                Image.fromarray(weave, "RGB").save(buf, format="JPEG", quality=quality)
                buf.seek(0)
                jpg = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
                st = lffp.detect_fill_style(jpg)
                self.assertNotEqual(st["style_mode"], "pixel_art", (period, quality, st))

    def test_native_1x_small_pixel_art_stays_on_small_canvas_rule(self):
        img1 = _make_pixel_sprite(96, 96, scale=1)
        st = lffp.detect_fill_style(img1)
        self.assertEqual(st["style_mode"], "pixel_art", st)
        self.assertEqual(st["grid_size"], 1)

    def test_hard_stripe_poster_and_vector_chessboard_and_aa_curves_not_pixel_art(self):
        # 1. Poster with 4 hard stripes (too few distinct change positions)
        poster = np.full((512, 512, 3), [245, 240, 225], dtype=np.uint8)
        poster[:, 64:144] = [210, 45, 45]
        poster[:, 208:288] = [30, 75, 160]
        poster[:, 352:432] = [235, 185, 30]
        st_p = lffp.detect_fill_style(poster)
        self.assertNotEqual(st_p["style_mode"], "pixel_art", st_p)

        # 2. Vector chessboard (8x8 squares at 64px each -> coarse period 64, only 8 cells across)
        chess = np.zeros((512, 512, 3), dtype=np.uint8)
        for ry in range(8):
            for rx in range(8):
                chess[ry * 64 : (ry + 1) * 64, rx * 64 : (rx + 1) * 64] = (
                    [240, 225, 195] if (rx + ry) % 2 == 0 else [60, 45, 35]
                )
        st_c = lffp.detect_fill_style(chess)
        self.assertNotEqual(st_c["style_mode"], "pixel_art", st_c)

        # 3. Antialiased circle + diagonal on flat poster
        aa = Image.new("RGB", (512, 512), (240, 238, 230))
        dr = ImageDraw.Draw(aa)
        dr.ellipse([80, 80, 430, 430], fill=(40, 90, 175))
        dr.line([(20, 490), (490, 20)], fill=(210, 50, 40), width=18)
        st_aa = lffp.detect_fill_style(np.asarray(aa.resize((256, 256), Image.Resampling.LANCZOS)))
        self.assertNotEqual(st_aa["style_mode"], "pixel_art", st_aa)

    def test_join_large_pixel_picture_is_measured_at_its_own_size(self):
        img = _make_pixel_sprite(256, 192, scale=8)          # 2048 x 1536: a smaller copy has no grid any more
        st = lffp.detect_fill_style(img)
        self.assertEqual((st["style_mode"], st["grid_size"]), ("pixel_art", 8), st)

    def test_join_game_screen_at_its_own_size_is_a_question(self):
        img = _make_pixel_sprite(320, 240, scale=1)          # no cells to measure, and a small poster looks the same
        st = lffp.detect_fill_style(img)
        self.assertNotEqual(st["style_mode"], "pixel_art", st)
        self.assertEqual(st["grid_clarity"], "unclear")
        self.assertIn("pixel_art=True/False", st["reason"])
        self.assertEqual(lffp.detect_fill_style(img, pixel_art=True)["grid_size"], 1)

    def test_caller_pixel_art_override_wins(self):
        poster = np.full((256, 256, 3), [245, 240, 225], dtype=np.uint8)
        poster[:, 64:128] = [210, 45, 45]
        st_yes = lffp.detect_fill_style(poster, pixel_art=True)
        self.assertEqual(st_yes["style_mode"], "pixel_art")
        self.assertEqual(st_yes["grid_clarity"], "caller_override")

        px = _make_pixel_sprite(64, 64, scale=4)
        st_no = lffp.detect_fill_style(px, pixel_art=False)
        self.assertNotEqual(st_no["style_mode"], "pixel_art")


if __name__ == "__main__":
    unittest.main()

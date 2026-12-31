"""Tests for whole-draft anisotropic size+shift alignment and border line-step verification."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "artpipe"))

import draft_join  # noqa: E402
import layer_fill_flat_pixel as lffp  # noqa: E402


def _brick_wall_scene(h: int = 512, w: int = 640) -> np.ndarray:
    """Rich brick-course + stripe scene with crisp horizontal and vertical lines."""
    img = np.full((h, w, 3), (218, 128, 86), dtype=np.uint8)
    # Horizontal mortar lines every 48 px and staggered vertical joints
    for row_idx, y in enumerate(range(24, h, 48)):
        img[max(0, y - 2):min(h, y + 2), :] = (92, 62, 46)
        off = 48 if (row_idx % 2) else 0
        for x in range(off, w, 96):
            img[y:min(h, y + 48), max(0, x - 1):min(w, x + 2)] = (92, 62, 46)
    # Two cream accent stripes across the whole wall
    img[96:116, :] = (242, 234, 200)
    img[336:356, :] = (242, 234, 200)
    return img


def _stretch_draft(img: np.ndarray, sx: float, sy: float, tx: float = 0.0, ty: float = 0.0) -> np.ndarray:
    """Simulate a Klein draft that came back scaled by `(sx, sy)` around center and shifted by `(tx, ty)`.

    Here `sx > 1` means the draft content is LARGER than source (feature at `cx + d` moves to `cx + sx*d + tx`).
    """
    h, w = img.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    xx = np.arange(w, dtype=np.float32)[None, :]
    yy = np.arange(h, dtype=np.float32)[:, None]
    # Inverse map: dst(x, y) samples src((x - tx - cx)/sx + cx, ...)
    mx = np.broadcast_to(((xx - tx - cx) / sx + cx).astype(np.float32), (h, w))
    my = np.broadcast_to(((yy - ty - cy) / sy + cy).astype(np.float32), (h, w))
    return cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


class TestWholeDraftSizeAlignment(unittest.TestCase):
    def test_unchanged_draft_stays_equal_to_the_pixel(self):
        src = _brick_wall_scene()
        aligned, facts = draft_join.align_thing(
            src, src.copy(), ground=False, local=False, whole_draft=True, pixel_art=False,
        )
        self.assertFalse(facts["used_global"])
        self.assertEqual(facts["draft_scale_x"], 1.0)
        self.assertEqual(facts["draft_scale_y"], 1.0)
        np.testing.assert_array_equal(aligned, src)

    def test_draft_1_5_percent_larger_and_anisotropic_comes_back_cleanly(self):
        bg = _brick_wall_scene(512, 640)
        src = bg.copy()
        # Place a red hydrant in the middle of the wall
        target = np.zeros((512, 640), dtype=bool)
        target[160:380, 250:390] = True
        src[target] = (195, 38, 36)

        # Draft removes the hydrant cleanly, BUT came back 1.5% wider and 1.2% taller + shifted
        draft = _stretch_draft(bg, sx=1.015, sy=1.012, tx=2.5, ty=-2.0)

        step_before, fits_before = draft_join.measure_border_line_step(src, draft, target)
        self.assertIsInstance(step_before, float)
        self.assertGreaterEqual(step_before, 2.0)
        self.assertFalse(fits_before)

        # 1. Unified whole-draft align_thing recovers exact anisotropic scale & brings lines back
        aligned, af = draft_join.align_thing(
            src, draft, exclude=target, ground=False, local=False, whole_draft=True, pixel_art=False,
        )
        self.assertTrue(af["used_global"])
        self.assertAlmostEqual(af["draft_scale_x"], 1.015, delta=0.003)
        self.assertAlmostEqual(af["draft_scale_y"], 1.012, delta=0.003)
        step_after, fits_after = draft_join.measure_border_line_step(src, aligned, target)
        self.assertIsInstance(step_after, float)
        self.assertLessEqual(step_after, 1.0)
        self.assertTrue(fits_after)

        # 2. Full draft_join.join uses it first and passes border-line check
        _, _, _, jf = draft_join.join(Image.fromarray(src), Image.fromarray(draft), exclude=target)
        self.assertTrue(jf["whole_draft_aligned"])
        self.assertAlmostEqual(jf["draft_scale_x"], 1.015, delta=0.003)
        self.assertTrue(jf["line_border_fits"])
        self.assertTrue(jf["fits"])

    def test_half_changed_picture_does_not_get_a_wrong_size(self):
        src = _brick_wall_scene(512, 640)
        # Replace the ENTIRE right half (x >= 320) with a completely different pattern, while left half is exact 1.0x
        draft = src.copy()
        yy, xx = np.mgrid[:512, :320].astype(np.float32)
        draft[:, 320:, 0] = np.clip(90 + 70 * np.sin(xx / 9.0 + yy / 11.0), 0, 255).astype(np.uint8)
        draft[:, 320:, 1] = np.clip(140 + 60 * np.cos(yy / 7.0), 0, 255).astype(np.uint8)
        draft[:, 320:, 2] = np.clip(190 + 50 * np.sin((xx - yy) / 13.0), 0, 255).astype(np.uint8)

        aligned, af = draft_join.align_thing(
            src, draft, ground=False, local=False, whole_draft=True, pixel_art=False,
        )
        self.assertFalse(af["used_global"])
        self.assertAlmostEqual(af["draft_scale_x"], 1.0, delta=0.002)
        self.assertAlmostEqual(af["draft_scale_y"], 1.0, delta=0.002)
        np.testing.assert_array_equal(aligned[:, :320], src[:, :320])

    def test_pixel_art_join_un_stretches_upscaled_draft_and_keeps_exact_palette(self):
        # 4x upscaled pixel art (512x640 with grid_size=4)
        small = _brick_wall_scene(128, 160)
        bg = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)
        src = bg.copy()
        target = np.zeros((512, 640), dtype=bool)
        target[160:352, 240:400] = True
        src[target] = (35, 95, 195)

        draft = _stretch_draft(bg, sx=1.016, sy=1.020, tx=-1.0, ty=1.0)
        st_info = {"style_mode": "pixel_art", "grid_size": 4, "grid_offset": [0, 0]}
        out_u8, _, stats = lffp.pixel_art_join(src, draft, target, st_info)
        self.assertTrue(stats["whole_draft_aligned"])
        self.assertAlmostEqual(stats["draft_scale_x"], 1.016, delta=0.004)
        self.assertAlmostEqual(stats["draft_scale_y"], 1.020, delta=0.004)
        self.assertTrue(stats["line_border_fits"])
        # Zero off-palette colours introduced
        src_pal = set(map(tuple, src[~target].reshape(-1, 3).tolist()))
        out_pal = set(map(tuple, out_u8[target].reshape(-1, 3).tolist()))
        self.assertTrue(out_pal.issubset(src_pal))

    def test_residual_border_step_above_1px_is_flagged_as_not_fitting(self):
        bg = _brick_wall_scene(512, 640)
        src = bg.copy()
        target = np.zeros((512, 640), dtype=bool)
        target[160:380, 240:400] = True
        src[target] = (195, 38, 36)

        # Draft aligns perfectly everywhere far from target, EXCEPT inside a local zone around target
        # the horizontal wall lines are shifted vertically by 4 px (so whole-draft align cannot fix it)
        draft = bg.copy()
        draft[130:410, 210:430] = np.roll(bg[130:410, 210:430], 4, axis=0)

        step, fits = draft_join.measure_border_line_step(src, draft, target)
        self.assertIsInstance(step, float)
        self.assertGreater(step, 2.0)
        self.assertFalse(fits)


if __name__ == "__main__":
    unittest.main()

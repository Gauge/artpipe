"""Unit tests for shared `draft_join.align_thing` across plain-ground, partly-hidden, and ground-ring drafts."""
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


class TestDraftAlignThing(unittest.TestCase):
    def test_plain_ground_shift_and_scale_recovers_lines_over_textured_source(self):
        """A lace/lattice draft on pure white or black shifted+scaled is aligned back to source by its own lines."""
        h, w = 220, 220
        yy, xx = np.mgrid[0:h, 0:w]
        src = np.stack([
            (35 + (xx * 3 + yy * 2) % 30).astype(np.uint8),
            (55 + (xx * 2 + yy * 4) % 30).astype(np.uint8),
            (40 + (xx * 5 + yy) % 25).astype(np.uint8),
        ], axis=-1)
        env = np.zeros((h, w), dtype=bool)
        env[45:175, 45:175] = True
        bars = env & ((((xx - 45) % 26) < 6) | (((yy - 45) % 26) < 6))
        src[bars] = [235, 225, 200]

        true_black = np.zeros_like(src)
        true_black[bars] = [235, 225, 200]
        cx, cy = 110.0, 110.0
        mx, my = draft_join._apply_scale_shift_map(h, w, cx, cy, 1.08, 0.94, 10.0, -8.0)
        drifted_black = cv2.remap(true_black, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

        aligned, facts = draft_join.align_thing(src, drifted_black, mask=env, ground="black")
        self.assertTrue(facts["plain_ground_detected"])
        self.assertTrue(facts["used_global"])
        self.assertLess(facts["edge_offset_after_px"], facts["edge_offset_before_px"])
        self.assertLessEqual(facts["edge_offset_after_px"], 2.0)
        self.assertGreater(facts["line_corr_after"], facts["line_corr_before"] + 0.30)
        al_bars = aligned.max(axis=-1) > 80
        iou = float((al_bars & bars).sum()) / max(1.0, float((al_bars | bars).sum()))
        self.assertGreater(iou, 0.85, f"aligned IoU too low: {iou}, facts={facts}")

    def test_partly_hidden_draft_aligns_on_visible_lines_and_bridges_cover_without_step(self):
        """A whole-thing emptied draft aligns using visible rim/spokes only and smoothly bridges the excluded cover."""
        h, w = 220, 220
        yy, xx = np.mgrid[0:h, 0:w]
        bg = np.stack([
            (195 + (xx * 2 + yy) % 20).astype(np.uint8),
            (185 + (xx + yy * 2) % 20).astype(np.uint8),
            (165 + (xx * 3 + yy) % 15).astype(np.uint8),
        ], axis=-1)
        r = np.hypot(xx - 110.0, yy - 110.0)
        ang = np.arctan2(yy - 110.0, xx - 110.0)
        rim = (r >= 62) & (r <= 74)
        hub = r <= 14
        spokes = (r <= 68) & (np.abs(np.sin(4.0 * ang)) < 0.14)
        wheel = rim | hub | spokes
        whole_true = bg.copy()
        whole_true[wheel] = [85, 55, 35]

        cover = (yy >= 120) & (yy <= 200) & (xx >= 25) & (xx <= 115)
        src = whole_true.copy()
        src[cover] = [205, 85, 35]
        vis_wheel = (r <= 78) & (~cover)

        mx, my = draft_join._apply_scale_shift_map(h, w, 110.0, 110.0, 1.04, 1.04, 5.0, 6.0)
        drifted_whole = cv2.remap(whole_true, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

        aligned, facts = draft_join.align_thing(src, drifted_whole, mask=vis_wheel, exclude=cover, ground=False)
        self.assertFalse(facts["plain_ground_detected"])
        self.assertTrue(facts["used_global"])
        self.assertLessEqual(facts["edge_offset_after_px"], 1.5)
        self.assertGreater(facts["line_corr_after"], 0.85)
        hidden_wheel_err = float(np.abs(aligned[cover & wheel].astype(np.float32) - whole_true[cover & wheel].astype(np.float32)).mean())
        raw_hidden_err = float(np.abs(drifted_whole[cover & wheel].astype(np.float32) - whole_true[cover & wheel].astype(np.float32)).mean())
        self.assertLess(hidden_wheel_err, raw_hidden_err * 0.45)

    def test_pil_input_and_extra_warping(self):
        """Accepts PIL Images and warps optional `extra` maps with the exact same warp field."""
        h, w = 128, 128
        src = np.full((h, w, 3), 40, dtype=np.uint8)
        src[32:96, 32:96] = 220
        dft = np.zeros((h, w, 3), dtype=np.uint8)
        dft[36:100, 38:102] = 220
        alpha_extra = (dft[..., 0] > 100).astype(np.uint8) * 255
        al_pil, extras, facts = draft_join.align_thing(
            Image.fromarray(src), Image.fromarray(dft), mask=(src[..., 0] > 100), ground="black", extra=[alpha_extra]
        )
        self.assertIsInstance(al_pil, Image.Image)
        self.assertEqual(len(extras), 1)
        self.assertEqual(extras[0].shape, (h, w))
        self.assertLessEqual(facts["edge_offset_after_px"], 2.0)

    def test_ground_ring_spatially_varying_bend_meets_lines_without_buckling(self):
        """A draft drawn wavy across a removal border bends smoothly onto source with harmonic carry."""
        h, w = 320, 360
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = np.full((h, w, 3), [210, 205, 195], dtype=np.uint8)
        # Crisp horizontal and vertical tile lines + a large circular arch crossing the hole
        grid = ((yy.astype(int) % 36) < 3) | ((xx.astype(int) % 44) < 3)
        bg[grid] = [75, 65, 58]
        r = np.hypot(xx - 180.0, yy - 180.0)
        arch = (r >= 98.0) & (r <= 112.0)
        bg[arch] = [120, 72, 42]

        # Thing sitting in the middle covering parts of both the arch and tile grid
        thing = (yy >= 75) & (yy <= 245) & (xx >= 135) & (xx <= 225)
        src = bg.copy()
        src[thing] = [30, 145, 95]

        # A drift that no size and no shift of the whole draft can undo: the sides go up while the middle goes down
        drift_x = 2.5 * np.cos(2 * np.pi * yy / h)
        drift_y = 5.0 * np.cos(2 * np.pi * (xx - w / 2.0) / w)
        mx = np.clip(xx + drift_x, 0, w - 1).astype(np.float32)
        my = np.clip(yy + drift_y, 0, h - 1).astype(np.float32)
        drifted_draft = cv2.remap(bg, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

        joined, _, _, facts = draft_join.join(
            Image.fromarray(src), Image.fromarray(drifted_draft), exclude=thing, follow_connected=True
        )
        self.assertTrue(facts["border_bend_used"], f"expected border bend, facts={facts}")
        self.assertFalse(facts["ring_nothing_in_common"])
        self.assertGreaterEqual(facts["border_bend_jacobian_min"], 0.55)
        self.assertLess(facts["border_bend_edge_after_px"], facts["border_bend_edge_before_px"])
        self.assertLessEqual(facts["border_bend_edge_after_px"], 1.8)
        # Inside the filled hole, the bent draft should closely match the un-drifted true background
        j_rgb = np.asarray(joined.convert("RGB"), dtype=np.float32)
        err_joined = float(np.abs(j_rgb[thing] - bg[thing].astype(np.float32)).mean())
        err_raw = float(np.abs(drifted_draft[thing].astype(np.float32) - bg[thing].astype(np.float32)).mean())
        self.assertLess(err_joined, err_raw * 0.7, f"joined hole err {err_joined:.2f} vs raw {err_raw:.2f}")

    def test_ground_ring_nothing_in_common_skips_bending_and_notes_it(self):
        """When the ring around the place shares nothing with source, align_thing skips bending and sets a note."""
        h, w = 240, 240
        yy, xx = np.mgrid[0:h, 0:w]
        # Source: bright warm horizontal stripes
        src = np.full((h, w, 3), [235, 210, 170], dtype=np.uint8)
        src[(yy % 24) < 8] = [180, 90, 50]
        # Draft: completely unrelated dark blue vertical checkerboard
        draft = np.full((h, w, 3), [18, 28, 65], dtype=np.uint8)
        draft[((xx // 20) + (yy // 20)) % 2 == 0] = [40, 85, 140]
        exclude = (yy >= 80) & (yy <= 160) & (xx >= 80) & (xx <= 160)

        aligned, facts = draft_join.align_thing(
            src, draft, exclude=exclude, ground=False, ring_width=48.0, local=True
        )
        self.assertTrue(facts["ring_nothing_in_common"], f"expected nothing_in_common, facts={facts}")
        self.assertFalse(facts["used_local"])
        self.assertFalse(facts["used_global"])
        np.testing.assert_array_equal(aligned, draft)


if __name__ == "__main__":
    unittest.main()

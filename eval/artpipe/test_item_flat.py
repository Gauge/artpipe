"""Rectified guides must follow each label independently."""

from pathlib import Path
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import item_flat as flat  # noqa: E402


class FlatTests(unittest.TestCase):
    def test_white_field_is_not_reduced_to_its_fastener(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rectified.json").write_text('{"aspect":1,"views":[0,90]}')
            mask = np.zeros((64, 64), np.uint8)
            mask[7:57, 2:62] = 255
            front = np.full((50, 60, 4), 255, np.uint8)
            for value in (250, 255):
                im = np.full((64, 64, 3), 255, np.uint8)
                im[mask > 0] = value
                if value < 255:
                    im[22:25, 30:33] = 190
                for j in range(2):
                    cv.imwrite(str(root / f"guide{j}.png"), im)
                    cv.imwrite(str(root / f"guide{j}-mask.png"), mask)
                self.assertEqual(flat.guide_pixels(root, 0).shape, (50, 60, 3))
                with patch("item_draw.cutout", return_value=front):
                    flat.complete(root, root / "guide0.png", 4)
                self.assertGreaterEqual(
                    cv.imread(str(root / "000.png"))[512, 512, 0], value - 2
                )

    def test_sheet_material_and_dull_fastener(self):
        rgb = np.full((100, 100, 3), (45, 30, 21), np.uint8)
        rgb[67:72, 42:47] = 255
        src = np.full_like(rgb, (92, 65, 45))
        src[67:72, 42:47] = 115
        src[90:, :10] = 220
        out = flat.sheet_grain(rgb, [src, src])
        self.assertEqual(out[69, 44].tolist(), [115] * 3)
        self.assertLess(out[97, 3].max(), 90)
        self.assertGreater(out[34, 37, 0], 75)

    def test_two_widest_in_their_own_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "1-sheet").mkdir()
            for a, width, tilt in [("000", 53, 13), ("045", 90, -10), ("090", 38, 5)]:
                mask = np.zeros((144, 180), np.uint8)
                cv.fillConvexPoly(
                    mask, cv.boxPoints(((90, 72), (width, 45), tilt)).astype(int), 255
                )
                image = np.full((*mask.shape, 3), 255, np.uint8)
                image[mask > 0] = [22, 51, 88]
                (root / a).mkdir()
                cv.imwrite(str(root / a / "tab.png"), mask)
                cv.imwrite(str(root / f"1-sheet/view_{a}.png"), image)
            report = flat.prepare(root, "tab", root / "out", root)
            self.assertEqual(report["views"], [45, 0])
            for i in range(2):
                tile = cv.imread(str(root / f"out/guide{i}.png"))
                self.assertTrue((tile[350:670, 160:860, 2] < 100).all())

    def test_need_two_marks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "two visible"):
                flat.prepare(root, "pin", root / "out", root)

    def test_ignore_small_disconnected_specks(self):
        mask = np.zeros((100, 100), bool)
        mask[30:60, 20:80] = True
        mask[1:3, 3:5] = True
        np.testing.assert_allclose(flat.size(flat.corners(mask)), [29, 59])

    def test_narrow_end_keeps_braid_as_band(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rectified.json").write_text('{"aspect":0.09,"views":[0,90]}')
            img = np.full((120, 40, 3), 255, np.uint8)
            img[10:110, 15:24] = [22, 55, 98]
            img[50:55, 15:24] = [130, 140, 185]
            cv.imwrite(str(root / "guide0.png"), img)
            self.assertTrue(flat.band(root))
            strip = cv.imread(str(root / "strip.png"))
            np.testing.assert_array_equal(
                strip, cv.rotate(img[10:110, 15:24], cv.ROTATE_90_COUNTERCLOCKWISE)
            )
            self.assertFalse((root / "shape.json").exists())

    def test_drop_only_tiny_detached_fragments(self):
        import trimesh

        body = trimesh.creation.box()
        crumb = trimesh.creation.box((0.01, 0.01, 0.01)).apply_translation([2, 0, 0])
        model = body + crumb
        self.assertEqual(flat.retain_body(model), len(crumb.faces))
        self.assertEqual(len(model.faces), len(body.faces))
        pair = body + body.copy().apply_translation([2, 0, 0])
        self.assertEqual(flat.retain_body(pair), 0)

    def test_plan_draw_and_shape_then_bake_in_one_call(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "trial"
            with (
                patch.object(
                    sys,
                    "argv",
                    ["item_flat.py", tmp, "case", str(out), "--seed", "5", "--run"],
                ),
                patch.object(flat, "prepare"),
                patch.object(flat, "band", return_value=False),
                patch.object(flat, "plan"),
                patch.object(flat, "complete") as build,
                patch.object(
                    flat,
                    "queued",
                    side_effect=[root / "picture.png", root / "take/asset/pass-01.glb"],
                ),
                patch.object(flat, "bake") as paint,
            ):
                flat.main()
                build.assert_called_once_with(out, root / "picture.png", 5)
                paint.assert_called_once_with(out, root / "take")

"""Thin profiles, openings, bevels and raised inlays."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import item_plate as plate  # noqa: E402


class Plates(unittest.TestCase):
    def test_pair_and_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            front = np.zeros((40, 180, 4), np.uint8)
            front[:, :50] = front[:, -50:] = 255
            cv.imwrite(str(folder/"object_000.png"), front)
            row = dict(kind="hard", pair=True)
            self.assertIsNone(plate.measure(folder, row))
            cv.imwrite(str(folder/"object_090.png"), front[:, :9])
            self.assertTrue(plate.measure(folder, row)["plate"])
            self.assertIsNone(plate.measure(folder, dict(kind="cloth")))
            cv.imwrite(str(folder/"object_270.png"), front[:, :10])
            self.assertFalse(plate.measure(folder, row)["plate"])

    def test_ring_and_relief(self):
        picture = np.full((100, 100, 4), 255, np.uint8)
        picture[30:70, 30:70, 3] = 0
        paint = np.zeros((100, 100), bool)
        paint[10:20, 20:80] = True
        solid = plate.mesh(picture, picture, 24, paint)
        self.assertTrue(solid.is_volume)
        self.assertEqual(solid.euler_number, 0)
        self.assertAlmostEqual(1000*solid.bounds[0, 2], -2.25, places=2)
        self.assertGreater(1000*solid.bounds[1, 2], 3.3)

    def test_fitting_width_and_partial_outline(self):
        import json
        from item_profile import fitting_widths, hard_outline
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder/"line.json").write_text(json.dumps(dict(
                fitting=dict(width_mm=50, height_mm=50, depth_mm=5))))
            pic = np.full((50, 50, 4), 255, np.uint8)
            cv.imwrite(str(folder/"fitting_000.png"), pic)
            cv.imwrite(str(folder/"fitting_090.png"), pic[:, :8])
            result = fitting_widths(folder)
            self.assertEqual(result["000"]["status"], "pass")
            self.assertEqual(result["090"]["status"], "fault")
            row = dict(id="badge", kind="hard")
            cv.imwrite(str(folder/"seen_000.png"), pic)
            mask = pic[..., 3] == 0
            self.assertEqual(hard_outline(folder, row, "000", mask)["status"], "fault")
            pic[2:, :, 3] = 0
            cv.imwrite(str(folder/"seen_000.png"), pic)
            self.assertIsNone(hard_outline(folder, row, "000", mask))

    def test_ribbon_samples_and_occlusion(self):
        from band_pixels import project_strip
        cam = dict(height_m=0, distance_m=1, views={"0":dict(
            axis_column=50, middle_row=50, focal_pixels=500, turn=0)})
        path = np.array([[-.06, 0, 0], [.06, 0, 0]])
        edges = path[:, None]+np.array([[0, -.02, 0], [0, .02, 0]])
        mask = np.zeros((100,100), bool)
        mask[40:61, 20:81] = True
        rgb = np.full((100,100,3), [60,40,30], np.uint8)
        cover = np.zeros_like(mask)
        cover[:, 45:57] = True
        rgb[cover | ~mask] = [0, 0, 240]
        image = project_strip(path, .04, cam, {"000":rgb}, {"000":mask},
                              edges=edges, covers={"000":cover})
        self.assertLessEqual(abs(image.astype(int)-[60,40,30]).max(), 1)
        self.assertLessEqual(abs(project_strip(
            path, .04, cam, {}, {}, edges=edges, donor=image).astype(int)-image).max(), 1)

    def test_covered_grain_preserves_edges_without_crossbars(self):
        from band_pixels import continue_grain
        source = np.full((24, 400, 3), 90., float)
        source[:3] -= 10
        source[:, ::12] -= 60
        visible = np.ones(source.shape[:2], bool)
        visible[:, 100:300] = False
        result = continue_grain(source, visible, .001, False)
        np.testing.assert_array_equal(result[visible], source[visible])
        middle = result[:, 130:270]
        self.assertLess(np.ptp(middle.mean(axis=0)), 3)
        self.assertGreater(middle[12].mean() - middle[1].mean(), 6)

    def test_shared_donor_keeps_local_chroma(self):
        from band_pixels import continue_grain
        source = np.full((24, 240, 3), [112, 89, 57], np.float32)
        source[0, :] = 1
        donor = np.full_like(source, [126, 62, 51])
        visible = np.ones(source.shape[:2], bool)
        visible[:, 60:180] = False
        result = continue_grain(source, visible, .001, False, donor)
        lab = cv.cvtColor(result.astype(np.uint8).astype(np.float32)/255, cv.COLOR_RGB2Lab)
        self.assertLessEqual(abs(lab[~visible, 1:] - lab[1, 0, 1:]).max(), 3)

"""Synthetic front details for a narrow waist band."""

import sys
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import band_detail as detail


class BandTest(unittest.TestCase):
    def test_rectangular_frame(self):
        im = np.zeros((120, 300, 4), np.uint8)
        im[50:74, 30:270] = [84, 44, 26, 255]
        for col in [91, 192]:
            im[50:74, col : col + 7] = [50, 47, 35, 255]
        cv.rectangle(im, (125, 49), (158, 74), (191, 163, 93, 255), 3)
        m = detail.waist(im, 600)
        self.assertAlmostEqual(m["width_mm"], 40, delta=4)
        self.assertLess(np.linalg.norm(np.array(m["buckle"]) - [141, 62]), 3)
        self.assertEqual(len(m["keepers"]), 2)
        self.assertFalse(m["open"])

    def test_blank(self):
        with self.assertRaisesRegex(ValueError, "hidden"):
            detail.waist(np.zeros((120, 150, 4), np.uint8), 600)

    def test_no_hardware(self):
        im = np.zeros((120, 300, 4), np.uint8)
        im[50:74, 30:270] = [84, 44, 26, 255]
        m = detail.waist(im, 600)
        self.assertTrue(m["open"])
        self.assertNotIn("buckle", m)


class EvidenceTest(unittest.TestCase):
    def test_loops(self):
        sheet = np.full((100, 100, 3), [105, 55, 40], np.uint8)
        sheet[25:, 22:30] = [61, 55, 39]
        info = dict(
            path=[[x, 40] for x in range(10, 90)],
            width_px=16,
            keepers=[[26, 40], [60, 40]],
            open=[],
        )
        data = detail.ownership(info, sheet)
        self.assertEqual([p["owner"] for p in data["loops"]], ["under", "band"])

    def test_label_colour_and_position(self):
        import band_edges

        for colour in [[8, 8, 8], [240, 240, 240], [210, 20, 40], [15, 30, 170]]:
            im = np.full((640, 480, 3), 120, np.uint8)
            mask = np.zeros(im.shape[:2], bool)
            mask[416:436, 32:221] = True
            im[mask] = colour
            result = band_edges.rails(im, mask)
            self.assertTrue(result, colour)
            self.assertLess(abs(result[0][3] - 20), 2)
            self.assertEqual(band_edges.rails(im, ~mask), [])

    def test_shadow(self):
        import band_edges

        im = np.full((1216, 832, 3), 45, np.uint8)
        im[460:656, 379:397] = [120, 78, 52]
        trace = band_edges.track(im, [80, 388, 550, 18, 90], 460)
        self.assertLess(abs(trace[-1][1] - 655), 4)


class SeatedRoute(unittest.TestCase):
    def test_tucked_end_follows_final_solid(self):
        from types import SimpleNamespace
        from band_build import seated_path

        rows = np.zeros((4, 28, 3))
        rows[:, :, 0] = np.arange(4)[:, None]
        rows[0, :, 2] = .021
        rows[:, 14:, 2] += .004
        route = dict(points=rows[:, 0].copy().tolist(), closed=False)
        route["points"][0][2] = 0
        seated_path(SimpleNamespace(vertices=rows.reshape(-1, 3)), route)
        self.assertEqual(route["max_seating_shift_mm"], 23)
        np.testing.assert_allclose(np.array(route["points"])[:, 2], [.023, .002, .002, .002])


class BackCrossing(unittest.TestCase):
    def test_join_across_occluded_rows_and_ignore_skirt(self):
        from band_back import traces

        mask = np.zeros((240, 200), np.uint8)
        for x in (44, 156):
            cv.line(mask, (x, 5), (200-x, 180), 1, 13)
        mask[177:190, 25:175] = 1
        mask[200:, 10:190] = 1
        paths, width = traces(mask)
        self.assertTrue(12 < width < 18)
        self.assertLess(paths[0][0, 0], paths[1][0, 0])
        self.assertGreater(paths[0][-1, 0], paths[1][-1, 0])
        self.assertEqual(paths[0][-1, 1], 176)
        with self.assertRaises(ValueError):
            traces(np.zeros_like(mask))

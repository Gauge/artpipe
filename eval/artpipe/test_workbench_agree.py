"""Small registered-camera controls for the reference agreement gate."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from workbench import agree
from workbench.sight import Sight


class AgreeTests(unittest.TestCase):
    def test_oblique_only_sheet_requests_one_axial_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            foreground = np.zeros((24, 24, 4), np.uint8)
            foreground[6:18, 6:18] = 255
            Image.fromarray(foreground).save(folder / "outline.png")
            entries = [{"name": str(yaw), "image": "outline.png", "yaw": yaw, "pitch": pitch,
                        "size": 24, "scale": 700, "centre": [.3, .2]}
                       for yaw, pitch in ((25, 20), (70, 30), (133, 37))]
            with patch.object(agree, "body", side_effect=AssertionError("started the hull")):
                result = agree.check({"height": .02, "views": entries}, folder)
            self.assertEqual(result["verdict"], "not checked")
            self.assertEqual(result["requested_view"], {"name": "top", "yaw": 0, "pitch": 90})
            self.assertIn("top", result["next"])
            self.assertNotIn("off_pct", result)

    def test_the_requested_axial_view_bounds_a_translated_hull(self):
        center = np.array([.3, -.2, .1])
        points = np.array(list(np.ndindex(2, 2, 2))) * .02 - .01 + center
        pictures = []
        for yaw, pitch in ((25, 20), (70, 30), (133, 37), (0, 90)):
            cam = Sight(yaw, pitch, 0, 1., center*1000, [32, 32], size=(64, 64))
            pic = agree.Picture.__new__(agree.Picture)
            pic.cam, pic.scale, pic.shift = cam, 1000., np.zeros(2)
            pic.zero = cam.project(np.zeros(3))[0]
            pic.rim = points @ np.stack((cam.right, cam.up)).T
            pic.far = np.zeros((64, 64))
            pictures.append(pic)
        with patch.object(agree, "CELLS", 12):
            hull, cell = agree.body(pictures)
        self.assertGreater(len(hull), 0)
        self.assertLess(np.linalg.norm(hull - center, axis=1).min(), cell)

    def test_nearby_angled_views_compare_only_the_common_axis(self):
        points = np.array(list(np.ndindex(2, 2, 2))) * [.01, .10, .02]
        pictures = []
        for yaw in (0, 8):
            cam = Sight(yaw, 0, 0, 1., [0, 0, 0], [16, 16])
            rim = points @ np.stack((cam.right, cam.up)).T
            pictures.append(SimpleNamespace(cam=cam, rim=rim))
        rows = agree.reaches(pictures)
        self.assertEqual(len(rows), 2)
        np.testing.assert_allclose([row[-1] for row in rows], 0., atol=1.e-12)

    def test_agreement_cannot_clear_three_copies_of_one_view(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            rgba = np.zeros((24, 24, 4), np.uint8)
            rgba[5:19, 5:19] = 255
            Image.fromarray(rgba).save(folder / "front.png")
            entries = [{"name": f"copy {i}", "image": "front.png", "yaw": 0, "pitch": 0,
                        "size": 24, "scale": 700, "centre": [0, 0]} for i in range(3)]
            with (patch.object(agree, "CELLS", 24),
                  self.assertRaisesRegex(ValueError, "another.*direction")):
                agree.check({"height": .02, "views": entries}, folder)

    def test_registered_rectangular_views_with_rolled_and_offset_cameras(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            entries = []
            for i, (yaw, pitch, roll, size, pixel) in enumerate([
                (0, 0, 90, (64, 48), (31, 20)),
                (90, 0, 0, (48, 64), (24, 28)),
                (0, 90, 0, (56, 48), (21, 24)),
            ]):
                camera = Sight(yaw, pitch, roll, 1., (10, -5, 20), pixel, size=size)
                xy, _ = camera.project(np.array([10, -5, 20]) + np.array(list(np.ndindex(2, 2, 2))) * 20 - 10)
                x0, y0 = xy.min(0).round().astype(int)
                x1, y1 = xy.max(0).round().astype(int)
                rgba = np.zeros((size[1], size[0], 4), np.uint8)
                rgba[y0:y1, x0:x1] = 255
                name = f"view {i}"
                Image.fromarray(rgba).save(folder / f"{name}.png")
                entries.append({"name": name, "image": f"{name}.png", "size": size, **camera.told()})
            with patch.object(agree, "CELLS", 24):
                result = agree.check({"height": .02, "views": entries}, folder)
            self.assertEqual(result["verdict"], "agree")

            entries[-1]["distance"] = .5
            with self.assertRaisesRegex(ValueError, "view 2.*orthographic"):
                agree.check({"height": .02, "views": entries}, folder)

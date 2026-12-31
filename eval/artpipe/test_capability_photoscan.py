import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import acceptance
import registry
from capabilities.photoscan import plan, run
from capabilities.photoscan.example import plane
from capabilities.photoscan.stereo import register


class PhotoScanTests(unittest.TestCase):
    def test_independent_view_scale_and_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            job = plane(dest)
            plan.validate(job)
            # Change only the held-out frame. This patch must never enter the texture.
            with Image.open(job["holdout"]) as image:
                target = image.copy()
            target.paste((255, 0, 255), (42, 38, 62, 58))
            target.save(job["holdout"])
            path = run.run(job, dest, Path, None)
            report = run.measure(job, path)
            self.assertTrue(report["distances_measured"])
            self.assertLess(report["distance_error_m"], .002)
            self.assertLess(report["reprojection_px"], .001)
            self.assertGreater(report["coverage"], .65)
            self.assertGreater(report["triangles"], 6000)
            self.assertGreater(report["mae"], .01)
            self.assertLess(report["mae"], .04)
            centers = [c["center_m"] for c in report["views"]]
            np.testing.assert_allclose(centers, [[-.15, 0, 1.5], [0, 0, 1.5], [.15, 0, 1.5]], atol=1e-5)
            with Image.open(dest / "confidence.png") as image:
                self.assertGreater(np.median(np.asarray(image)[:, :120]), 210)
            with Image.open(dest / "prediction.png") as image:
                self.assertEqual(image.getpixel((0, 0))[3], 0)
                self.assertEqual(image.getpixel((52, 48))[3], 255)
            spec = registry.PLUGINS["photoscan"]
            acceptance.Gates(dict(job, min_coverage=.6), {}).measure(spec, run, path)
            for limit in [dict(max_mae=.001), dict(max_distance_error_m=0), dict(min_coverage=.95)]:
                with self.assertRaises(acceptance.Rejected):
                    acceptance.Gates(dict(job, **limit), {}).measure(spec, run, path)
            with self.assertRaisesRegex(ValueError, "distinct"):
                run.run(dict(job, holdout=job["views"][0]), dest, Path, None)

    def test_missing_control_and_invalid_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = plane(Path(tmp))
        missing = [[None, *row[1:]] for row in job["pixels"]]
        for changes in (dict(views=job["views"][:2]), dict(intrinsics=[0, 1, 0, 0]),
                        dict(distances=[]), dict(distances=[[0, 0, 0, 0, 1]]),
                        dict(bounds=job["bounds"][::-1]), dict(pixels=missing)):
            with self.assertRaises(ValueError):
                plan.validate(dict(job, **changes))
        with self.assertRaisesRegex(ValueError, "noncollinear"):
            register(np.eye(3), [[i, 0, 1] for i in range(4)], job["pixels"][0], (128, 96))
        with self.assertRaisesRegex(ValueError, "outside"):
            register(np.eye(3), job["anchors"], job["pixels"][0], (32, 32))

"""Offline checks for measured geometry and holdout outputs."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.photoscan import run


class PhotoScanRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)

    def test_reads_opaque_rgb_and_rejects_even_one_nonopaque_pixel(self):
        photo = self.dest / "photo.png"
        source = Image.new("RGBA", (3, 2), (10, 39, 71, 255))
        source.save(photo)
        np.testing.assert_array_equal(run.read(photo), np.broadcast_to([10, 39, 71], (2, 3, 3)))
        source.putpixel((1, 0), (10, 39, 71, 254))
        source.save(photo)
        with self.assertRaisesRegex(ValueError, "^Supply opaque photographs$"):
            run.read(photo)

    def test_holdout_ignores_invalid_depth_and_measures_two_visible_endpoints(self):
        path = self.dest / "scan.glb"
        mesh = SimpleNamespace(faces=[0, 1], bounds=np.array([[0., 0., 0.], [3., 2., 1.]]))
        camera = SimpleNamespace(K=np.diag([2., 4., 1.]))
        target = np.broadcast_to(np.array([10, 12, 14], np.uint8), (2, 3, 3))
        rgb = np.broadcast_to(np.array([14, 12, 4], np.uint8), (2, 3, 3)).copy()
        depth = np.array([[1, 2, 0], [-1, 0, 2]], dtype=float)
        expected_distance = 2 ** .5
        with patch.object(run.trimesh, "load", return_value=mesh) as load, \
                patch.object(run, "render", return_value=(rgb, depth)) as render:
            result = run.verify({"distances": [[0, 0, 1, 0, 1.25]]}, self.dest, path, camera, target)
        load.assert_called_once_with(path, force="mesh", process=False)
        render.assert_called_once_with(mesh, camera, (3, 2))
        self.assertEqual(result, {
            "coverage": .5, "mae": (14 / 3) / 255, "triangles": 2,
            "mesh_bounds_m": [[0., 0., 0.], [3., 2., 1.]], "distances_measured": True,
            "distance_error_m": expected_distance - 1.25,
            "distances": [{"pixels": [0, 0, 1, 0], "expected_m": 1.25, "measured_m": expected_distance,
                           "error_m": expected_distance - 1.25}],
        })
        for name, pixel in (("prediction.png", (14, 12, 4, 255)), ("residual.png", (4, 0, 10, 255))):
            with Image.open(self.dest / name) as raster:
                self.assertEqual(raster.getpixel((0, 0)), pixel)
                self.assertEqual(raster.getpixel((2, 0)), (0, 0, 0, 0))
        with patch.object(run.trimesh, "load", return_value=mesh), \
                patch.object(run, "render", return_value=(rgb, depth)):
            bad = run.verify({"distances": [[0, 0, 2, 0, 1.25]]}, self.dest, path, camera, target)
            self.assertEqual(bad["distances"], [{"pixels": [0, 0, 2, 0], "expected_m": 1.25,
                                                "measured_m": None, "error_m": None}])
            self.assertEqual((bad["distances_measured"], bad["distance_error_m"]), (False, None))
        with patch.object(run.trimesh, "load", return_value=mesh), \
                patch.object(run, "render", return_value=(rgb, np.zeros_like(depth))):
            with self.assertRaisesRegex(ValueError, "^No visible mesh in holdout camera$"):
                run.verify({"distances": []}, self.dest, path, camera, target)

    def step(self):
        for i, label in enumerate(("a.png", "b.png", "hold.png")):
            Image.new("RGB", (4, 3), (2 * i, 11 * i, 23 * i)).save(self.dest / label)
        return {"views": ["a.png", "b.png"], "holdout": "hold.png",
                "distances": [[0, 0, 3, 2, 1]], "intrinsics": [8, 6, 2, 1.5], "anchors": [],
                "pixels": [[0], [1], [2]], "bounds": [[0, -1_000_000, 0], [1_000_000, -999_999, 1]]}

    def test_checks_view_sizes_and_entire_holdout_distance_domain(self):
        step = self.step()
        for x, y in ((4, 2), (3, 3), (4, 3)):
            with self.subTest(x=x, y=y), self.assertRaisesRegex(ValueError, "^Distance endpoint outside holdout$"):
                run.run(dict(step, distances=[[0, 0, x, y, 1]]), self.dest, self.dest.joinpath, None)
        Image.new("RGB", (3, 3)).save(self.dest / "a.png")
        with self.assertRaisesRegex(ValueError, "^Expected same-size views$"):
            run.run(step, self.dest, self.dest.joinpath, None)

    def test_registration_separation_and_report_identify_the_independent_holdout(self):
        step = self.step()
        cameras = [SimpleNamespace(center=np.array([x, 0., 0.]), error=np.array([e]),
                                   record=lambda i=i: {"view": i})
                   for i, (x, e) in enumerate(((2., .2), (3., .1), (0., .3)))]
        as_mesh = Mock()
        with patch.object(run, "register", side_effect=[cameras[0], cameras[0], cameras[2]]):
            with self.assertRaisesRegex(ValueError, "^Camera centres coincide, supply distinct viewpoints$"):
                run.run(step, self.dest, self.dest.joinpath, None)
        with patch.object(run, "register", side_effect=cameras), \
                patch.object(run, "fuse", return_value=([], [], [], .015)) as fuse, \
                patch.object(run, "texture", return_value=as_mesh), \
                patch.object(run, "verify", return_value={"triangles": 2}) as verify:
            path = run.run(step, self.dest, self.dest.joinpath, None)
        self.assertEqual(path, self.dest / "scan.glb")
        as_mesh.export.assert_called_once_with(path)
        self.assertEqual(fuse.call_args.args[1], cameras[:2])
        self.assertIs(verify.call_args.args[3], cameras[2])
        data = {"triangles": 2, "units": "m", "up": "+Y", "projection": "OpenCV world to camera: R @ xyz + t",
                "K": [[8., 0., 2.], [0., 6., 1.5], [0., 0., 1.]], "size": [4, 3],
                "views": [{"view": 0}, {"view": 1}], "holdout": {"view": 2}, "reprojection_px": .3,
                "support_band_m": .015, "bounds_m": step["bounds"]}
        self.assertEqual(path.with_suffix(".json").read_text(), json.dumps(data, indent=2))
        self.assertEqual(run.measure(step, path), data)

        with patch.object(run, "register", side_effect=cameras), \
                patch.object(run, "fuse", return_value=([], [], [], float("nan"))), \
                patch.object(run, "texture", return_value=as_mesh), \
                patch.object(run, "verify", return_value={"triangles": 2}):
            with self.assertRaisesRegex(ValueError, "Out of range float values"):
                run.run(step, self.dest, self.dest.joinpath, None)

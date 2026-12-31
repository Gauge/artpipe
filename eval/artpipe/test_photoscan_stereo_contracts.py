"""Metric stereo registration and fusion with synthetic cameras and cost planes."""
from types import SimpleNamespace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.photoscan import stereo


def camera(x=0., y=0., z=0.):
    return stereo.Camera(np.eye(3), np.eye(3), -np.array([x, y, z]), np.zeros(4))


class StereoContracts(unittest.TestCase):
    def test_registration_accepts_image_edges_and_reports_reprojection_exactly(self):
        matrix = np.diag([9., 9., 1.])
        xyz = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.], [1., 1., 1.], [.5, .5, 2.]])
        uv = np.array([[0., 0.], [9., 0.], [0., 9.], [9., 9.], [2.25, 2.25]])
        zero = np.zeros((3, 1))
        with patch.object(cv2, "solvePnP", return_value=(True, zero, zero)) as solve, \
                patch.object(cv2, "solvePnPRefineLM", return_value=(zero, zero)):
            result = stereo.register(matrix, xyz, uv, (10, 10))
        np.testing.assert_array_equal(solve.call_args.args[0], xyz)
        np.testing.assert_array_equal(solve.call_args.args[1], uv)
        self.assertEqual(result.record(), {"R": np.eye(3).tolist(), "t": [0., 0., 0.], "center_m": [0., 0., 0.],
                                          "anchor_errors_px": [0.] * 5})
        point, depth = result.project(np.array([[.5, .25, 2.]]))
        np.testing.assert_array_equal(point, [[2.25, 1.125]])
        np.testing.assert_array_equal(depth, [2.])
        with self.assertRaisesRegex(ValueError, "^Use at least four distinct, noncollinear anchor observations$"):
            stereo.register(matrix, xyz[[0, 1, 2, 2]], uv[[0, 1, 2, 2]], (10, 10))
        with patch.object(cv2, "solvePnP", return_value=(False, zero, zero)):
            with self.assertRaisesRegex(ValueError, "^Camera registration failed$"):
                stereo.register(matrix, xyz, uv, (10, 10))
        with patch.object(cv2, "solvePnP", side_effect=cv2.error("fixture")):
            with self.assertRaisesRegex(ValueError, "^Camera registration failed, check anchor geometry$"):
                stereo.register(matrix, xyz, uv, (10, 10))
        back = np.array([[0.], [0.], [-1.]])
        with patch.object(cv2, "solvePnP", return_value=(True, zero, back)), \
                patch.object(cv2, "solvePnPRefineLM", return_value=(zero, back)):
            with self.assertRaisesRegex(ValueError, "^Camera registration places anchors behind the camera$"):
                stereo.register(matrix, xyz, uv, (10, 10))
        inside = xyz.copy()
        inside[:, 2] += 1.5
        with patch.object(cv2, "solvePnP", return_value=(True, zero, zero)), \
                patch.object(cv2, "solvePnPRefineLM", return_value=(zero, zero)):
            self.assertEqual(stereo.register(matrix, inside / 3, uv, (10, 10)).error.shape, (5,))

    def test_plane_sweep_uses_three_nearest_views_robust_median_and_subplane_depth(self):
        ref = np.full((1, 3), 2., np.float32)
        images = [ref, *(np.full_like(ref, v) for v in range(3, 7))]
        cameras = [camera(2), camera(2.125), camera(1.75), camera(2.375), camera(1.4)]
        bounds = np.array([[-1., -2., 2.], [1., 2., 4.]])
        costs = [[10, 20, 22], [4, 8, 9], [6, 38, 39]]
        visits = []

        def warp(src, H, dims, *, borderValue, flags):
            self.assertEqual((dims, borderValue, flags), ((3, 1), -255, cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
            slot = int(src[0, 0] - 3)
            plane = len(visits) // 3
            visits.append(slot)
            self.assertAlmostEqual(H[0, 2], (2 - cameras[slot + 1].center[0]) * [.25, .375, .5][plane])
            return ref + [costs[plane][slot], [50, 40, 50][plane], [10, 4, 8][plane]]

        def blur(values, kernel):
            if kernel == (9, 9):
                return values
            self.assertEqual(kernel, (5, 5))
            return values + [[1., 2., 0.]] if np.array_equal(values, ref ** 2) else values

        with patch.object(cv2, "warpPerspective", side_effect=warp), patch.object(cv2, "blur", side_effect=blur), \
                patch.object(cv2, "medianBlur", side_effect=lambda depth, size: depth) as median:
            depth = stereo.depth_map(0, images, cameras, bounds, 3)
        self.assertEqual(visits, [0, 1, 2] * 3)
        self.assertEqual(median.call_args.args[1], 5)
        np.testing.assert_allclose(depth, [[1 / (.375 - .5 / 19 * .125), 1 / .375, 0.]], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "^Keep bounds in front of every camera$"):
            stereo.depth_map(0, images, cameras, np.array([[0., 0., 0.], [1., 1., 4.]]), 3)

    def test_plane_sweep_keeps_first_of_equal_local_minima_and_allows_oblique_neighbor(self):
        image = np.full((1, 1), 3., np.float32)
        cameras = [camera(), camera(z=.5)]
        corners = np.array([[-1., -1., .6], [1., 1., 1.4]])
        values = iter([10., 4., 6., 4., 12.])
        with patch.object(cv2, "warpPerspective", side_effect=lambda *args, **kwargs: image + next(values)), \
                patch.object(cv2, "blur", side_effect=lambda a, k: a + 2 if k == (5, 5) and a[0, 0] == 9 else a), \
                patch.object(cv2, "medianBlur", side_effect=lambda a, k: a):
            actual = stereo.depth_map(0, [image, image], cameras, corners, 5)
        inv = np.linspace(1 / 1.4, 1 / .6, 5)
        np.testing.assert_allclose(actual, [[1 / (inv[1] + .25 * (inv[1] - inv[0]))]], atol=1e-6)

    def test_sample_depth_measures_axis_distance_and_masks_invalid_pixels(self):
        depth = np.array([[2., .5, 7.], [4., 0., 6.]])
        uv = np.array([[0., 0.], [1., 0.], [0., 1.], [2., 1.], [1., 1.], [3., 0.], [0., 2.], [-1., 0.]])
        z = np.arange(1., 9.)
        fixture = SimpleNamespace(project=lambda xyz: (uv, z))
        np.testing.assert_array_equal(stereo.sample_depth(np.zeros((8, 3)), fixture, depth),
                                      [1., -1.5, 1., 2., np.inf, np.inf, np.inf, np.inf])

    def test_two_view_fusion_uses_metric_grid_band_and_average(self):
        step = {"bounds": [[-1., -1., 3.75], [1., 1., 5.75]], "resolution": 4, "planes": 3}
        images = [np.full((2, 2, 3), v, np.uint8) for v in (40, 80)]
        cameras = [camera(), camera(1.)]
        depths = [np.full((2, 2), v, np.float32) for v in (2., 3.)]
        real_mc = stereo.marching_cubes

        def march(field, *, level, allow_degenerate):
            self.assertEqual((field.shape, level, allow_degenerate), ((5, 5, 5), 0, False))
            np.testing.assert_allclose(field[0, 0], [-1.25, -.75, -.25, .25, .75], atol=1e-8)
            return real_mc(field, level=level, allow_degenerate=allow_degenerate)

        def samples(xyz, view, depth):
            self.assertEqual(float(xyz[0, 1]), -1.)
            self.assertIs(depth, depths[0] if view is cameras[0] else depths[1])
            return xyz[:, 2] - 5.

        with patch.object(stereo, "depth_map", side_effect=depths), \
                patch.object(stereo, "sample_depth", side_effect=samples), patch.object(stereo, "marching_cubes", side_effect=march):
            verts, faces, decoded, band = stereo.fuse(images, cameras, step)
        self.assertEqual((len(verts), len(faces), band), (25, 32, 1.25))
        self.assertEqual([id(value) for value in decoded], [id(value) for value in depths])
        np.testing.assert_allclose(verts[:, 2], 5.)
        np.testing.assert_allclose(verts[:, :2].min(axis=0), [-1., -1.])
        np.testing.assert_allclose(verts[:, :2].max(axis=0), [1., 1.])
        with patch.object(stereo, "depth_map", side_effect=depths), \
                patch.object(stereo, "sample_depth", side_effect=lambda xyz, *_: np.maximum(0., xyz[:, 2] - 5.)):
            with self.assertRaisesRegex(ValueError, "^No shared surface, check texture, bounds, calibration and overlap$"):
                stereo.fuse(images, cameras, step)
        with patch.object(stereo, "depth_map", side_effect=depths), \
                patch.object(stereo, "sample_depth", side_effect=lambda xyz, *_: np.where(xyz[:, 0] == -1., xyz[:, 2] - 5., np.inf)), \
                patch.object(stereo, "marching_cubes", return_value=(np.array([[2., 2., 2.], [2., 3., 2.], [3., 2., 2.]]),
                                                                      np.array([[0, 1, 2]]))):
            with self.assertRaisesRegex(ValueError, "^No connected surface shared by two views$"):
                stereo.fuse(images, cameras, step)

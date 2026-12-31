"""Visible edge decisions use the neighbouring layer, including blank labels."""

import unittest

import cv2
import numpy as np

from capabilities.garmentextract.projection import project
from capabilities.objectfit.wrap_module.grown_edges import edge_ownership, reconcile_readings, seen_corners
from capabilities.objectfit.wrap_module.plate_panels import camera_rays


class GrownEdgeTest(unittest.TestCase):
    def test_shifted_rolled_camera_rays_land_at_projected_points(self):
        camera = {"height_m": 1.4, "distance_m": 4.2}
        view = {"turn": 43., "tilt_down_degrees": 4., "focal_pixels": 2300.,
                "middle_row": 610., "axis_column": 420.,
                "image_adjustment": [11., -7., np.deg2rad(2.4), 415., 460.]}
        points = np.array([[-.13, 1.41, .04], [.08, 1.12, .13]])
        pixels, inverse = project(points, camera, view)
        eye, rays = camera_rays(pixels, camera, view)
        np.testing.assert_allclose(eye + rays / inverse[:, None], points, atol=1e-10)

    def test_disagreement_uses_the_coherent_neighbour_and_keeps_ambiguity(self):
        x = np.arange(32)[None, :]
        first = np.repeat(x >= 13, 20, axis=0).astype(int)
        second = np.repeat(x >= 19, 20, axis=0).astype(int)
        picture = np.zeros((20, 32, 3), dtype=np.uint8)
        picture[:] = [42, 56, 59]
        picture[:, 16:] = [201, 174, 123]
        result = reconcile_readings(picture, first, second, neighbourhood=5.)
        np.testing.assert_array_equal(result[:, 13:16], 0)
        np.testing.assert_array_equal(result[:, 16:19], 1)
        picture[:] = 128
        result = reconcile_readings(picture, first, second, neighbourhood=5.)
        np.testing.assert_array_equal(result[:, 13:19], -2)

    def test_above_under_background_and_unknown_are_distinct(self):
        foreground = np.zeros((12, 12), dtype=bool)
        foreground[1:10, 1:10] = True
        piece = np.zeros_like(foreground)
        piece[3:8, 1:8] = True
        top = np.zeros_like(piece)
        top[2:4, 3:6] = True
        below = np.zeros_like(piece)
        below[8:10, 3:6] = True
        edges = edge_ownership({"above": top, "panel": piece, "below": below},
                               ["above", "panel", "below"], "panel", foreground)
        self.assertFalse(edges.seen[3, 4])
        self.assertTrue(edges.hidden[4, 4])
        self.assertTrue(edges.own[7, 4])
        self.assertFalse(edges.silhouette[7, 4])
        self.assertTrue(edges.silhouette[5, 1])
        self.assertTrue(edges.unknown[5, 7])
        self.assertFalse(edges.own[5, 7])
        self.assertFalse(np.any(edges.hidden & edges.own))

    def test_an_observed_v_retains_its_point(self):
        mask = np.zeros((220, 180), dtype=np.uint8)
        path = np.array([[25, 25], [90, 94], [155, 25], [155, 195], [25, 195]], dtype=np.int32)
        cv2.fillPoly(mask, [path], 1)
        marks = edge_ownership({"panel": mask}, ["panel"], "panel", mask)
        corners = seen_corners(marks)
        self.assertLess(np.linalg.norm(corners - [90., 94.], axis=1).min(), 5.)

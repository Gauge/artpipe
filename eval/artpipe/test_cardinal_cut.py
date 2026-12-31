"""Check completion and the cardinal cut without asset-specific rules."""

import unittest

import numpy as np
import trimesh
from scipy.ndimage import binary_erosion

from capabilities.objectfit.wrap_module.cardinal_cut import (
    complete_outline,
    cut_cardinal,
)
from capabilities.objectfit.wrap_module.garment_shell import opening_loops


class CardinalCutTest(unittest.TestCase):
    def test_reflection_completes_the_covered_side(self):
        y, x = np.indices((140, 180)) + 0.5
        full = ((x - 90.0) / 61.0) ** 2 + ((y - 70.0) / 42.0) ** 2 <= 1.0
        occlusion = (x > 100.0) & (y < 80.0)
        visible = full & ~occlusion
        edge = full & ~binary_erosion(full) & ~occlusion
        result = complete_outline(visible, edge, 90.0)
        intersection = (result.mask & full).sum()
        self.assertGreater(intersection / (result.mask | full).sum(), 0.98)
        self.assertTrue(result.mirrored.any())
        self.assertFalse((result.mirrored & result.seen).any())

    def test_cut_with_matching_cardinal_drawings_produces_two_rims(self):
        y, x = np.indices((200, 200)) + 0.5
        shape = (abs(x - 100.0) <= 82.0) & (abs(y - 100.0) < 21.0)
        edge = shape & ~binary_erosion(shape)
        outline = complete_outline(shape, edge, 100.0)
        sheet_views = {
            f"{angle:03}": dict(
                turn=angle,
                tilt_down_degrees=0.0,
                focal_pixels=500.0,
                axis_column=100.0,
                middle_row=100.0,
            )
            for angle in (0, 180)
        }
        camera = dict(views=sheet_views, distance_m=2.0, height_m=0.0)
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.21)
        vertices, faces, rim, _ = cut_cardinal(
            mesh, camera, {"000": outline, "180": outline}, ridge_z=0.0
        )
        self.assertEqual(len(opening_loops(rim)), 2)
        self.assertLess(np.max(abs(vertices[:, 1])), 0.101)
        self.assertGreater(len(faces), 50)

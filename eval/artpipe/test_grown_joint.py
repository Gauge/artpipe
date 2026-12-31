"""Exercise the common field on a supported surface with incomplete marks."""

import unittest

import numpy as np
import trimesh
from scipy.ndimage import binary_erosion

from capabilities.garmentextract.projection import project
from capabilities.objectfit.wrap_module.grown_edges import EdgeEvidence
from capabilities.objectfit.wrap_module.grown_joint import fit_shape, separate_outline
from capabilities.retexture.raster import fill


class GrownJointTest(unittest.TestCase):
    def test_opening_edge_does_not_shrink_the_volume_section(self):
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=.17)
        view = dict(turn=0., tilt_down_degrees=0., focal_pixels=700.,
                    axis_column=85., middle_row=85.)
        camera = dict(views={"000": view}, distance_m=2., height_m=0.)
        xy, inverse = project(mesh.vertices, camera, view)
        raster, _, _, _ = fill(xy[mesh.faces], (170, 170), -inverse[mesh.faces])
        seen = raster >= 0
        seen[78:93, 125:] = False
        own = seen & ~binary_erosion(seen)
        empty = np.zeros_like(seen)
        mark = EdgeEvidence(seen, own, empty, own, empty, empty)
        read = separate_outline(mesh, camera, {"000": mark})["000"]
        self.assertTrue(read.own[84, 124])
        self.assertFalse(read.silhouette[84, 124])
        self.assertTrue(read.silhouette[84, :40].any())

    def test_profile_supplies_missing_depth_without_moving_front_width(self):
        base = trimesh.creation.icosphere(subdivisions=2, radius=0.17)
        drawn = base.copy()
        drawn.vertices[:, 2] *= 1.27
        views = {
            f"{angle:03}": dict(
                turn=angle,
                tilt_down_degrees=0.0,
                focal_pixels=700.0,
                axis_column=85.0,
                middle_row=85.0,
                figure_height_px=165.0,
            )
            for angle in (0, 90, 180, 270)
        }
        camera = dict(views=views, distance_m=2.0, height_m=0.0)
        evidence = {}
        for key, view in views.items():
            pixels, inverse = project(drawn.vertices, camera, view)
            ids, _, _, _ = fill(pixels[drawn.faces], (170, 170), -inverse[drawn.faces])
            seen = ids >= 0
            outline = seen & ~binary_erosion(seen)
            unknown = outline.copy() if key == "180" else np.zeros_like(seen)
            own = outline & ~unknown
            evidence[key] = EdgeEvidence(
                seen, own, np.zeros_like(seen), own, unknown, np.zeros_like(seen)
            )

        report = fit_shape(base, camera, evidence, steps=9)
        self.assertEqual(report["180"]["silhouette_samples"], 0)
        self.assertIsNone(report["180"]["silhouette_p95_mm"])
        self.assertLess(report["090"]["silhouette_p95_mm"], 8.0)
        self.assertGreater(np.ptp(base.vertices[:, 2]), 0.39)
        self.assertLess(abs(np.ptp(base.vertices[:, 0]) - 0.34), 0.015)

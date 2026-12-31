"""Exercise the body-grown plate's geometry without donors or figure marks."""

import unittest

import numpy as np
import trimesh

from capabilities.objectfit.wrap_module.grown_plate import _torso_openings, grow_torso_plate, support_gap, torso_uv
from capabilities.objectfit.wrap_module.garment_shell import opening_loops


def plate_inputs():
    body = trimesh.creation.cylinder(radius=.090, height=.34, sections=96)
    body.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    body.apply_translation([0, 1.35, 0])
    camera = {"height_m": 1.35, "distance_m": 3., "middle_row": 60., "image_size": [120, 120],
              "views": {f"{turn:03}": {"turn": turn, "tilt_down_degrees": 0.,
                                       "axis_column": 60., "middle_row": 60., "focal_pixels": 600.}
                        for turn in (0, 90, 180, 270)}}
    rgba = np.zeros((120, 120), dtype=bool)
    rgba[33:87, 35:85] = True
    return body, camera, {angle: rgba.copy() for angle in camera["views"]}


class GrownPlateTest(unittest.TestCase):
    def test_grown_plate_has_own_closed_wall_and_uv(self):
        body, camera, guides = plate_inputs()
        center = np.array([0., 1.35, 0.])
        shell = grow_torso_plate(body, camera, guides, guides, center, (1.17, 1.53), columns=64)
        self.assertEqual(len(opening_loops(shell.rim)), 2)
        solid = trimesh.Trimesh(shell.closed_vertices, shell.closed_triangles, process=False)
        self.assertTrue(solid.is_watertight and solid.is_winding_consistent)
        self.assertGreater(solid.volume, 0)
        count = len(shell.outer_vertices)
        wall = np.linalg.norm(shell.closed_vertices[:count] - shell.closed_vertices[count:count * 2], axis=1)
        np.testing.assert_allclose(wall, .0045)
        uv = torso_uv(shell.outer_vertices, shell.outer_triangles, center)
        self.assertEqual(uv.shape, (*shell.outer_triangles.shape, 2))
        self.assertTrue(np.all((uv > 0) & (uv < 1)))
        self.assertLess(np.max(np.ptp(uv[:, :, 0], axis=1)), .1)

    def test_grown_plate_requires_calibrated_profile_evidence(self):
        body, camera, guides = plate_inputs()
        del guides["270"]
        with self.assertRaisesRegex(ValueError, "four nonempty"):
            grow_torso_plate(body, camera, guides, guides, [0, 1.35, 0], (1.17, 1.53))

    def test_inner_wall_clears_a_cylindrical_support(self):
        body, camera, guides = plate_inputs()
        for guide in guides.values():
            guide[:, :43] = False
            guide[:, 77:] = False
        shell = grow_torso_plate(body, camera, guides, guides, [0, 1.35, 0], (1.17, 1.53),
                                 columns=64, clearance=.003)
        n = len(shell.outer_vertices)
        distance, _ = support_gap(body, shell.closed_vertices[n:2 * n])
        self.assertGreaterEqual(float(np.percentile(distance, 5)), .003)

    def test_bad_edge_votes_do_not_split_the_armholes(self):
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        field = np.ones((24, 18))
        field[:, :2] = field[:, -2:] = -1
        field[4:8, 7:11] = field[16:20, 7:11] = -1
        field[7, 13] = field[17, 13] = -1
        cut = _torso_openings(field, angles)
        self.assertTrue(np.all(cut[:, :2] < 0) and np.all(cut[:, -2:] < 0))
        self.assertTrue(np.all(cut[4:8, 7:11] < 0) and np.all(cut[16:20, 7:11] < 0))
        self.assertGreater(cut[7, 13], 0)
        self.assertGreater(cut[17, 13], 0)

"""Exercise the volume-based torso fitter and the two bind contracts."""

import unittest
from pathlib import Path

import numpy as np
import trimesh

from capabilities.objectfit.wrap_module.grown_surface import Opening, grow_panel
from capabilities.objectfit.wrap_module.garment_shell import opening_loops
from capabilities.objectfit.character import fit_kind, grown_settings


class GrownSurfaceTest(unittest.TestCase):
    def setUp(self):
        self.body = trimesh.creation.icosphere(subdivisions=3, radius=.17)
        self.openings = [Opening((.145, 0., 0.), (1., 0., 0.)),
                         Opening((-.145, 0., 0.), (-1., 0., 0.)),
                         Opening((0., .145, 0.), (0., 1., 0.)),
                         Opening((0., -.145, 0.), (0., -1., 0.), join=True)]

    def test_rigid_shell_has_four_openings_and_join_edge(self):
        panel = grow_panel(self.body, {}, {}, self.openings, thickness=.0045,
                           pitch=.007, binding="stiff", bone="chest")
        self.assertTrue(panel.mesh.is_watertight)
        self.assertEqual(panel.rigid_bone, "chest")
        self.assertIsNone(panel.anchors)
        self.assertEqual(len(opening_loops(panel.rim)), 4)
        self.assertGreater(len(panel.join_edges), 0)
        self.assertEqual(len(panel.join_chains()), 1)
        waist, = panel.join_chains()
        self.assertEqual(waist[0], waist[-1])
        np.testing.assert_allclose(panel.outer.vertices[panel.join_edges, 1], -.145, atol=.003)
        walls = np.linalg.norm(panel.outer.vertices - panel.lining.vertices, axis=1)
        np.testing.assert_allclose(walls, .0045)

    def test_soft_shell_has_body_anchors_for_every_vertex(self):
        panel = grow_panel(self.body, {}, {}, self.openings[2:], binding="soft", pitch=.009,
                           thickness=.0025)
        self.assertIsNone(panel.rigid_bone)
        self.assertEqual(panel.anchors.shape, panel.mesh.vertices.shape)
        np.testing.assert_allclose(panel.outer_anchors, panel.anchors[:len(panel.outer.vertices)])
        _, distance, _ = trimesh.proximity.closest_point(self.body, panel.anchors)
        self.assertLess(float(distance.max()), 1e-8)

    def test_objectfit_config_selects_anatomy_and_binding_without_a_donor(self):
        kind = fit_kind({"form": "grown_panel", "kind": "rigid"})
        self.assertEqual(kind, "wrap")
        settings = grown_settings({"coverage": "sleeveless_trunk", "binding": "stiff", "bone": "spine"},
                                  kind, Path.cwd(), "test")
        self.assertEqual(settings["bone"], "spine")
        self.assertEqual(settings["own_edges"], {})
        with self.assertRaisesRegex(ValueError, "stiff binding bone"):
            grown_settings({"coverage": "front_panel", "binding": "stiff"}, kind, Path.cwd(), "test")

    def test_front_gap_keeps_the_back_connected(self):
        view = {"turn": 0., "tilt_down_degrees": 0., "focal_pixels": 400.,
                "axis_column": 60., "middle_row": 60.}
        camera = {"views": {"000": view}, "height_m": 0., "distance_m": 2., "image_size": (120, 120)}
        mask = np.zeros((120, 120), dtype=bool)
        mask[32:89, 28:56] = mask[32:89, 64:92] = True
        panel = grow_panel(self.body, camera, {"000": mask}, self.openings[2:],
                           front_open=True, binding="stiff", bone="chest", pitch=.009)
        vertices = panel.outer.vertices
        self.assertTrue(panel.mesh.is_watertight)
        middle = (abs(vertices[:, 0]) < .012) & (abs(vertices[:, 1]) < .11)
        self.assertFalse((middle & (vertices[:, 2] > .09)).any())
        self.assertTrue(((abs(vertices[:, 0]) < .012) & (vertices[:, 2] < -.09)).any())

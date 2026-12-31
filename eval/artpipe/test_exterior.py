"""A leaking inner shell is removed without resampling the visible surface."""
from pathlib import Path
import sys
import unittest

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/dev"))
from exterior import solid


class ExteriorTests(unittest.TestCase):
    def test_leaky_double_wall(self):
        sphere = trimesh.creation.icosphere(subdivisions=4)
        n = len(sphere.vertices)
        faces = sphere.faces[1:]
        bridge = []
        for a, b in zip(sphere.faces[0], np.roll(sphere.faces[0], -1)):
            bridge.extend([[a, b, b+n], [a, b+n, a+n]])
        shell = trimesh.Trimesh(np.vstack([sphere.vertices, sphere.vertices * .9]),
                                np.vstack([faces, faces[:, ::-1]+n, bridge]), process=False)
        result = solid(shell)
        self.assertTrue(result.is_volume)
        self.assertAlmostEqual(result.volume, sphere.volume, delta=.01)
        self.assertLessEqual(len(result.vertices), n+4)
        self.assertTrue(set(map(tuple, sphere.vertices)) <= set(map(tuple, result.vertices)))

    def test_leave_solid_alone(self):
        mesh = trimesh.creation.icosphere()
        body = solid(mesh)
        np.testing.assert_array_equal(body.vertices, mesh.vertices)
        np.testing.assert_array_equal(body.faces, mesh.faces)

    def test_refuse_open_or_separate_parts(self):
        sphere = trimesh.creation.icosphere()
        with self.assertRaises(ValueError):
            solid(trimesh.util.concatenate([sphere, sphere.copy().apply_translation([3, 0, 0])]))
        sphere.update_faces(np.arange(len(sphere.faces)-1))
        with self.assertRaises(ValueError):
            solid(sphere)

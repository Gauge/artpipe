"""Verify STL shell and thickness metrics using synthetic triangles."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks

import mesh_physical


class MeshPhysicalTests(unittest.TestCase):
    def test_edge_connected_shells_and_boundaries(self):
        faces = [(0, 1, 2), (2, 1, 3), (4, 5, 6), (4, 7, 8)]
        shells, stats = mesh_physical.boundaries(faces)
        self.assertEqual(shells, [0, 0, 1, 2])
        self.assertEqual(stats, dict(shells=3, holes=1, branched_boundaries=1,
                                     open_edges=10, nonmanifold_edges=0))
        self.assertEqual(mesh_physical.boundaries([(0, 1, 2), (1, 0, 3), (0, 1, 4)])[1],
                         dict(shells=1, holes=0, branched_boundaries=1,
                              open_edges=6, nonmanifold_edges=1))

    def test_blender_ray_metrics(self):
        run_checks(__file__)


if __name__ == "__main__":
    import bpy
    import numpy as np

    class ThicknessChecks(unittest.TestCase):
        def test_rectangular_box_shortest_wall(self):
            bpy.ops.mesh.primitive_cube_add(size=2)
            mesh = bpy.context.object.data
            points = np.array([tuple(v.co) for v in mesh.vertices]) * [1, 2, 3]
            mesh.calc_loop_triangles()
            faces = np.array([tuple(f.vertices) for f in mesh.loop_triangles])
            report = mesh_physical.inspect(points, faces)
            self.assertEqual({k: report[k] for k in
                              ("triangles", "size_mm", "shells", "holes", "intersecting_shell_pairs",
                               "wall_samples", "wall_hits", "ray_offset_mm")},
                             {"triangles": 12, "size_mm": [2, 4, 6], "shells": 1, "holes": 0,
                              "intersecting_shell_pairs": 0, "wall_samples": 12,
                              "wall_hits": 12, "ray_offset_mm": 6e-6})
            self.assertAlmostEqual(report["minimum_wall_mm"], 2., places=5)
            self.assertAlmostEqual(abs(report["wall_location_mm"][0]), 1.)

    check_in_blender(ThicknessChecks)

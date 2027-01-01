"""Disassembly performance shortcuts against explicit reference calculations."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

from workbench import apart_check, triangle_tree


class ClearanceSpeed(unittest.TestCase):
    def test_radial_bounds_include_edge_and_interior_minima(self):
        triangles = np.array([
            [[1., -2., 0.], [1., 2., 0.], [3., 2., 1.]],
            [[-2., -1., 2.], [2., -1., 3.], [0., 3., -1.]],
            [[0., 2., 1.], [0., 2., 2.], [0., 2., 3.]],
        ])
        minimum, maximum = triangle_tree.annular_bounds(triangles).T
        np.testing.assert_allclose(minimum[:2], [1., 0.])
        self.assertLessEqual(minimum[2], 2.)
        np.testing.assert_allclose(maximum, [np.sqrt(13.), 3., 2.])

    def test_pose_bounds_agree_with_all_eight_corners(self):
        rng = np.random.default_rng(11)
        for _ in range(80):
            box = np.sort(rng.uniform(-20, 20, (2, 3)), axis=0)
            obstacle = np.sort(rng.uniform(-20, 20, (2, 3)), axis=0)
            margin = rng.uniform(0, 3, 3)
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
            matrix[:3, 3] = rng.uniform(-40, 40, 3)
            corners = np.array(list(product(*box.T))) @ matrix[:3, :3].T + matrix[:3, 3]
            expected = np.any(corners.max(0) + margin < obstacle[0]) or np.any(
                corners.min(0) - margin > obstacle[1]
            )
            got = triangle_tree.separated_bounds(
                box, matrix, abs(matrix[:3, :3]), *obstacle, margin
            )
            self.assertEqual(got, expected)

        unit = np.array([[0., 0., 0.], [1., 1., 1.]])
        self.assertFalse(triangle_tree.separated_bounds(
            unit, np.eye(4), np.eye(3), np.array([2., 0., 0.]),
            np.array([3., 1., 1.]), np.array([1., 0., 0.])
        ))

    def test_inward_nearest_face_hint_requires_closed_volume_confirmation(self):
        import trimesh

        tree = triangle_tree.TriangleTree(trimesh.creation.box(extents=(2, 2, 2)), .3)
        stack = np.empty(64, dtype=np.int64)
        for point, expected in (([1.5, 0., 0.], -.5), ([.5, 0., 0.], .5)):
            with self.subTest(point=point):
                depth = triangle_tree.signed_depth(np.asarray(point), tree.data, .25, 1, stack)
                self.assertAlmostEqual(depth, expected)

    def test_midpoint_probe_hit_keeps_witness_without_a_surface_scan(self):
        tree = SimpleNamespace(data=None, interior=None, annulus=None)
        path = apart_check.Removal({"move_mm": [1, 0, 0]})
        witness = np.array([0.4, 0., 0.])

        def probe(host, geometry, motion, limit):
            return (0., witness) if limit == .3 else (.4, witness)

        with (
            patch.object(apart_check, "may_cross", return_value=True),
            patch.object(apart_check, "probe_depth", side_effect=probe),
            patch.object(apart_check, "surface_depth", return_value=(0., witness)) as scan,
        ):
            depth, at, where, _, why = apart_check.triangle_path(
                tree, tree, path, (0., 1.), 0., .3
            )
        self.assertEqual(depth, .4)
        np.testing.assert_array_equal(at, witness)
        self.assertTrue(0. < where < 1.)
        self.assertIsNone(why)
        self.assertEqual(scan.call_count, 4)
        self.assertTrue(all(call.kwargs["witness_only"] for call in scan.call_args_list))

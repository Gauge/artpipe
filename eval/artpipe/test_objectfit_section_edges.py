import unittest

import numpy as np
import trimesh

from capabilities.objectfit.wrap_module.section_edges import (
    folded_leaf,
    turned_ring,
    fair_sides,
    soft_break,
)


class SectionEdges(unittest.TestCase):
    def test_folded_leaf_has_thickness_and_no_boundary(self):
        x, y = np.meshgrid(np.linspace(-0.1, 0.1, 9), np.linspace(0, 0.2, 12))
        m = folded_leaf(np.stack([x, y, x * y], axis=-1))
        self.assertTrue(m.is_watertight and m.is_winding_consistent)
        self.assertGreater(m.volume, 0.0)

    def test_planar_closed_turn(self):
        n = 60
        t = np.arange(n) * 2 * np.pi / n
        layers = np.linspace(-0.18, 0, 11)
        cloud = np.array(
            [
                np.column_stack(
                    [
                        0.4 + 0.07 * np.cos(t),
                        0.07 * np.sin(t),
                        z + 0.004 * np.sin(4 * t),
                    ]
                )
                for z in layers
            ]
        )
        from capabilities.objectfit.wrap_module.section_finish import grid_faces

        ids = np.pad(
            np.arange(cloud.size // 3).reshape(len(layers), n),
            ((0, 0), (0, 1)),
            mode="wrap",
        )
        m = trimesh.Trimesh(
            cloud.reshape(-1, 3), ids.ravel()[grid_faces(*ids.shape)], process=False
        )
        ring = turned_ring(m, ids[-1, :-1], np.array([0.0, 0.0, 1.0]), 0.03)
        self.assertTrue(ring.is_watertight and ring.is_winding_consistent)
        self.assertEqual(ring.euler_number, 0)
        self.assertLess(np.ptp(ring.vertices[:n, 2]), 0.0001)

    def test_returns_do_not_move_central_strip(self):
        x, y = np.meshgrid(np.linspace(-0.22, 0.22, 21), np.linspace(0, 1, 40))
        grid = np.stack((x, y, 0.25 - x * x), axis=-1)
        g = trimesh.creation.box([0.1, 0.1, 0.1])
        out = fair_sides(grid, 0.7, (0.22, 0.27), (0.02, -0.01), [g])
        np.testing.assert_allclose(grid[:, 9:12], out[:, 9:12])
        np.testing.assert_allclose(np.diff(out[:24, 0], n=2, axis=0), 0, atol=1e-8)
        self.assertEqual(np.ptp(out[0, :, 1]), 0)

    def test_break_respects_support(self):
        theta = np.arange(64) * np.pi / 32
        points = np.column_stack(
            [0.12 * np.cos(theta), np.zeros(64), 0.09 * np.sin(theta)]
        )
        rim = np.arange(64)
        support = points.copy()
        support[:, 1] = 0.021
        soft_break(points, rim, support)
        self.assertGreaterEqual(points[:, 1].min(), 0.02899)

    def test_level_rim_clears_raised_support_without_scalloping(self):
        from capabilities.objectfit.wrap_module.section_edges import level_rim
        from capabilities.objectfit.wrap_module.section_finish import grid_faces

        n = 120
        angle = np.arange(n) * 2 * np.pi / n
        h = np.linspace(0, 0.32, 32)[:, None]
        x = np.broadcast_to(0.1 * np.cos(angle), (len(h), n))
        z = np.broadcast_to(0.1 * np.sin(angle), x.shape)
        y = h + 0.008 * np.sin(4 * angle)
        vertices = np.stack([x, y, z], axis=2).reshape(-1, 3)
        ids = np.pad(
            np.arange(len(vertices)).reshape(-1, n), ((0, 0), (0, 1)), mode="wrap"
        )
        mesh = trimesh.Trimesh(
            vertices.copy(), ids.ravel()[grid_faces(*ids.shape)], process=False
        )
        level_rim(mesh, np.arange(n), np.array([[0.115, 0.028, 0]]), 0.015)
        np.testing.assert_allclose(mesh.vertices[:n, 1], 0.015)
        self.assertGreater(mesh.vertices[0, 0], 0.120)
        np.testing.assert_allclose(mesh.vertices[-n:], vertices[-n:])

    def test_return_hits_both_fasteners_on_a_faired_grid(self):
        from capabilities.objectfit.wrap_module.section_edges import (
            ease_join,
            return_path,
        )

        x, y = np.meshgrid(np.linspace(-0.2, 0.2, 31), np.linspace(0.4, 1.3, 41))
        grid = np.stack((x, y, 0.18 - x * x + 0.09 * (y > 0.9)), axis=2)
        result = ease_join(grid, 0.78, 1.02)
        self.assertLess(np.abs(np.diff(result[:, :, 2], axis=0)).max(), 0.02)
        anchors = np.array([[-0.23, 0.91, 0.11], [0.23, 0.91, 0.11]])
        line = return_path(result, np.full(31, 0.91), anchors, 0.009)
        np.testing.assert_allclose(line[[0, -1]], anchors)
        np.testing.assert_allclose(line[:, 1], 0.91)
        self.assertEqual(line.shape, (33, 3))

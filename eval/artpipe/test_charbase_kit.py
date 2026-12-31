"""Own pieces of a body: each grows out of the surface and leaves it closed, with weights and its own joints."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.charbase import dummy, kit, raster  # noqa: E402


def ball(n=16, size=.2):
    """A closed sphere of quads, made from a cube; all of it follows one joint."""
    u = np.linspace(-1, 1, n + 1)
    points, quads = [], []
    for axis in range(3):
        for side in (-1, 1):
            a, b = np.meshgrid(u, u, indexing="ij")
            p = np.zeros((n + 1, n + 1, 3))
            p[..., axis], p[..., (axis + 1) % 3], p[..., (axis + 2) % 3] = side, a, b
            i = len(points) * (n + 1) ** 2 + np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
            q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
            points.append(p.reshape(-1, 3))
            quads.append(q if side > 0 else q[:, ::-1])
    points, quads = np.concatenate(points), np.concatenate(quads)
    _, first, same = np.unique(points.round(6), axis=0, return_index=True, return_inverse=True)
    points = np.tan(points[first] * np.pi / 4)
    points *= size / np.linalg.norm(points, axis=1, keepdims=True)
    return kit.Mesh(points, same.ravel()[quads], np.ones((len(points), 1)), ["root"], [[0, 0, 0]], [-1])


class Kit(unittest.TestCase):
    def whole(self, m):
        m.tidy()
        self.assertEqual(kit.faults(m.quads), 0)
        self.assertEqual(len(dummy.cuts(m.points, raster.triangles(m.quads))), 0)
        np.testing.assert_allclose(m.weights.sum(1), 1, atol=1e-9)
        self.assertGreaterEqual(m.weights.min(), 0)
        t = m.points[raster.triangles(m.quads)]
        return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)  # over 0: outside is outside

    def tail(self, m):
        line = [[0, 0, -.19], [0, -.05, -.35], [.05, -.1, -.5], [.15, -.1, -.6]]
        joints = m.add_joints("tail", [line[0], line[1], line[2]], "root")
        kit.grow(m, line, [.06, .05, .03, .006], [0, 1., 0], joints=joints)
        return line, joints

    def test_ball_is_whole(self):
        self.assertAlmostEqual(self.whole(ball()), 4 / 3 * np.pi * .2 ** 3, delta=.0005)

    def test_tail_joins_as_one_surface_and_follows_its_joints(self):
        m = ball()
        before = self.whole(m)
        line, joints = self.tail(m)
        self.assertGreater(self.whole(m), before + .001)
        end = m.points[np.linalg.norm(m.points - line[-1], axis=1).argmin()]
        self.assertLess(np.linalg.norm(end - line[-1]), .01)
        self.assertEqual([m.parents[j] for j in joints], [0, *joints[:-1]])
        near = lambda p: m.weights[np.linalg.norm(m.points - p, axis=1).argmin()]
        self.assertGreater(near(line[-1])[joints[-1]], .99)
        self.assertGreater(near([0, 0, .2])[0], .99)

    def test_seated_horn_has_a_round_foot(self):
        m = ball(24)
        ring = kit.grow(m, [[0, .19, 0], [0, .3, 0], [0, .36, .03]], [.05, .03, .003], [0, 0, 1.], weight=[1.], seated=True, rounds=0)
        r = np.hypot(m.points[ring[0], 0], m.points[ring[0], 2])
        self.assertLess(np.ptp(r), .004)
        self.whole(m)

    def test_fan_gives_side_by_side_pieces(self):
        for parts in (1, 2, 3):
            with self.subTest(parts=parts):
                m = ball()
                drop = m.points[m.quads].mean(1)[:, 2] > .1
                patches, ring = kit.fan(m, drop, ([0, 0, .3], [.15, 0, 0], [0, .04, 0]), [1.], parts)
                self.assertEqual(len(patches), parts)
                places = [m.points[p].mean((0, 1)) for p in patches]
                self.assertTrue(np.all(np.diff([p[0] for p in places]) > 0))
                for p, faces in zip(places, patches):
                    wide = .13 / parts - .01  # one piece alone is a mitten
                    kit.grow(m, [p, p + [0, 0, .08], p + [0, 0, .16]], [(wide, .035), (wide * .9, .03), (.01, .008)], [0, 1., 0], faces=faces, weight=[1.], blend=1, rounds=4)
                kit.ease(m, ring, 2, 6)
                self.whole(m)
                self.assertAlmostEqual(m.points[:, 2].max(), .46, delta=.01)

    def test_vertical_horn_chooses_a_perpendicular_up(self):
        m = ball()
        kit.grow(m, [[0, .2, 0], [0, .4, 0]], [.05, .02], [0, 1, 0])
        self.assertTrue(np.isfinite(m.points).all())
        self.whole(m)

    def test_invalid_sections_leave_the_mesh_intact(self):
        m = ball()
        before = m.quads.copy()
        invalid = lambda a: np.full((len(a), 3), np.nan)
        with self.assertRaisesRegex(ValueError, "finite"):
            kit.replace_end(m, m.points[m.quads].mean(1)[:, 1] > .1, [invalid]*3, np.ones((3, 1)))
        np.testing.assert_array_equal(m.quads, before)
        with self.assertRaisesRegex(ValueError, "finite"):
            kit.grow(m, [[0, .2, 0], [0, .4, 0]], [.05, .02], [np.nan, 0, 1])
        np.testing.assert_array_equal(m.quads, before)

    def test_another_head(self):
        m = ball()
        ring = lambda y, r: lambda a: np.stack([r * np.cos(a), np.full(len(a), y), r * np.sin(a)], 1)
        kit.replace_end(m, m.points[m.quads].mean(1)[:, 1] > .1, [ring(.16, .15), ring(.25, .12), ring(.35, .06)], np.ones((3, 1)))
        self.whole(m)
        self.assertGreater(m.points[:, 1].max(), .36)

    def test_joints_go_to_their_parents(self):
        m = ball()
        self.tail(m)
        m.drop_joints(["tail_02"])
        self.assertEqual((m.names, m.parents, len(m.heads)), (["root", "tail_01", "tail_03"], [-1, 0, 1], 3))
        self.whole(m)

    def test_unclear_patches_are_refused(self):
        m = ball()
        z = m.points[m.quads].mean(1)[:, 2]
        with self.assertRaisesRegex(ValueError, "2 rims"):
            kit.open_at(m, np.abs(z) > .15)
        with self.assertRaisesRegex(ValueError, "too coarse"):
            kit.fan(m, z > .17, ([0, 0, .3], [.1, 0, 0], [0, .03, 0]), [1.], 9)


if __name__ == "__main__":
    unittest.main()

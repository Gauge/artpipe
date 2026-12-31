"""A clean body laid over a rough shape: it takes the forms, keeps what it is told to keep, and stays whole."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.charbase import dummy, kit, overlay, raster
from test_charbase_pieces import creature


class OverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = creature()
        cls.body.tidy()
        cls.faces = raster.triangles(cls.body.quads)
        cls.tall = np.ptp(cls.body.points[:, 1])
        cls.head = np.clip(cls.body.weights[:, cls.body.names.index("head")], 0, 1)

    def shape(self, size=.6, shift=(0, .1, .3), forward=0.):
        """The same creature with a muzzle and cheeks, in another size and place, with its head too far forward."""
        p = self.body.points.copy()
        muzzle = np.exp(-(p[:, 0] / .12) ** 2 - ((p[:, 1] - .95) / .1) ** 2) * (p[:, 2] > 0) * self.head
        cheeks = np.exp(-((np.abs(p[:, 0]) - .15) / .07) ** 2 - ((p[:, 1] - .93) / .08) ** 2) * (p[:, 2] > 0) * self.head
        p[:, 2] += .07 * muzzle + forward * self.head
        p[:, 0] += .04 * cheeks * np.sign(p[:, 0])
        self.told = p - np.outer(forward * self.head, [0, 0, 1])
        return p * size + shift

    def lay(self, shape, faces=None, **places):
        x, report = overlay.lay(self.body, shape, self.faces if faces is None else faces, **places)
        self.assertEqual(kit.faults(self.body.quads), 0)
        self.assertLess(report["self_cuts"], 30)
        return x, report

    def off(self, x, where):
        """Mean distance of these points from the surface they should lie on."""
        far, i = overlay.cKDTree(self.told).query(x[where])
        out = raster.normals(self.told, self.faces)[i]
        return np.abs(((x[where] - self.told[i]) * out).sum(1)).mean()

    def test_it_takes_the_forms_of_the_face_and_keeps_the_rest(self):
        keep = [{"joints": ["pelvis", "spine", "neck", "upperarm", "lowerarm", "hand"]}, {"joints": ["head"], "z": [None, -.05]}]
        face = (self.head > .9) & (self.body.points[:, 2] > .08)
        x, _ = self.lay(self.shape(), keep=keep, height=self.tall)
        before = self.off(self.body.points, face)
        self.assertGreater(before, .01)
        self.assertLess(self.off(x, face), .3 * before)
        hands = self.body.weights[:, [i for i, n in enumerate(self.body.names) if n.startswith("hand")]].sum(1) > .9
        self.assertLess(np.abs(x - self.body.points)[hands].max(), .004)
        self.assertLess(np.abs(x[face][:, 0].max() + x[face][:, 0].min()), .01)

    def test_a_head_that_the_shape_shows_too_far_forward_comes_back(self):
        shape = self.shape(forward=.12)
        keep = [{"joints": ["pelvis", "spine", "neck", "upperarm", "lowerarm", "hand"]}, {"joints": ["head"], "z": [None, -.05]}]
        face = (self.head > .9) & (self.body.points[:, 2] > .08)
        plain, _ = self.lay(shape, keep=keep, height=self.tall)
        x, report = self.lay(shape, keep=keep, height=self.tall, parts=[{"joints": ["head"]}])
        self.assertEqual(len(report["parts"]), 1)
        self.assertLess(self.off(x, face), .5 * self.off(plain, face))

    def test_a_hollow_shape_does_not_pull_the_body_inwards(self):
        shape = self.shape()
        inner = shape - .02 * self.tall * .6 * raster.normals(shape, self.faces)
        points, faces = np.concatenate([shape, inner]), np.concatenate([self.faces, self.faces[:, ::-1] + len(shape)])
        seen, filled = overlay.outermost(points, faces)
        self.assertLess(filled, overlay.SOLID)
        self.assertGreater(seen[:len(shape)].mean(), .85)
        self.assertLess(seen[len(shape):].mean(), .05)
        keep = [{"joints": ["pelvis", "spine", "neck", "upperarm", "lowerarm", "hand"]}, {"joints": ["head"], "z": [None, -.05]}]
        face = (self.head > .9) & (self.body.points[:, 2] > .08)
        solid, report = self.lay(shape, keep=keep, height=self.tall)
        self.assertFalse(report["hollow"])
        self.assertEqual(report["inner_points_left_out"], 0)
        hollow, report = self.lay(points, faces, keep=keep, height=self.tall)
        self.assertTrue(report["hollow"])
        self.assertLess(self.off(hollow, face), 1.05 * self.off(solid, face))

    def test_a_tail_to_one_side_does_not_move_the_figure(self):
        shape = self.shape()
        n = 12
        turn = np.arange(n) * 2 * np.pi / n
        rings = [np.c_[np.full(n, x), .12 + .03 * np.cos(turn), -.2 + .03 * np.sin(turn)] for x in np.linspace(0, 1.2, 40)]
        i = np.arange(40 * n).reshape(40, n)
        u, v = i[:-1], i[1:]
        quads = np.stack([u, np.roll(u, -1, 1), np.roll(v, -1, 1), v], -1).reshape(-1, 4)
        points = np.concatenate([shape, np.concatenate(rings) * .6 + [0, .1, .3]])
        faces = np.concatenate([self.faces, raster.triangles(quads) + len(shape)])
        _, report = self.lay(points, faces, height=self.tall)
        self.assertLess(abs(report["shift"][0]), .02)
        self.assertAlmostEqual(report["scale"], 1 / .6, delta=.09)

    def test_evening_leaves_the_net_on_the_shape(self):
        shape = self.shape()
        even = [{"joints": ["head"], "z": [.05, None]}]
        x, _ = self.lay(shape, keep=[{"joints": ["upperarm", "lowerarm", "hand"]}], even=even, height=self.tall)
        face = (self.head > .9) & (self.body.points[:, 2] > .1)
        self.assertLess(self.off(x, face), .3 * self.off(self.body.points, face))

    def test_wrong_places_are_named(self):
        shape = self.shape()
        for places, words in ((dict(keep=[{"joint": ["head"]}]), "joints, x, y and z"), (dict(keep=[{"joints": ["wing"]}]), "No joint begins"),
                              (dict(keep=[{"y": [None, 9]}]), "leave nothing"), (dict(keep=[{}]), "not nothing")):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, words):
                overlay.lay(self.body, shape, self.faces, **places)


if __name__ == "__main__":
    unittest.main()

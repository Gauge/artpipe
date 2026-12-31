"""Body from outlines: figures whose true shape is known, the levelling step and the step that opens self-cuts.

Needs the pinned MPFB2 archive for the body and skips those tests when it is not staged."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.charbase import base as basemesh
from capabilities.charbase import body as bodymod
from capabilities.charbase import build, dummy, outline, raster


def staged_archive():
    import body_archive
    if body_archive.STEPS:                                           # the long check reads the installed one too
        return body_archive.ARCHIVE
    try:
        path = basemesh.archive()
    except Exception:
        return None
    return path if Path(path).is_file() else None


def sheet(n=20, lift=lambda x, y: 0 * x):
    """A square sheet of n x n quads, one metre wide."""
    y, x = np.mgrid[0:n + 1, 0:n + 1] / n
    points = np.stack([x, y, lift(x, y)], -1).reshape(-1, 3)
    k = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    return points, np.stack([k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]], -1).reshape(-1, 4)


class OutlineInputTests(unittest.TestCase):
    def test_reset_modifier_reaches_the_body(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        key = outline.SLIDERS[0]
        fit = SimpleNamespace(macro={}, shape={key: .7}, sliders=[key], height=1.6, base=None)
        with patch.object(bodymod, "Body") as body, patch.object(build, "proportions"):
            outline.Fit.body(fit, np.array([.5, .5, .5, 0.]))
        self.assertEqual(body.call_args.args[2].get(key, 0.), 0.)

    def test_mask_encodings_and_tiny_figure(self):
        figure = np.zeros((100, 80), bool)
        figure[10:90, 20:60] = True
        ref = outline.View(0, figure)
        for m in (figure.astype(np.uint8)*255, figure.astype(float), figure.astype(np.int16)*300):
            v = outline.View(0, m, m)
            np.testing.assert_array_equal(v.figure, ref.figure)
            np.testing.assert_array_equal(v.seen, ref.seen)
        with self.assertRaisesRegex(ValueError, "45.*small"):
            outline.View(45, np.pad(np.ones((1, 1), bool), 1024))


class CutTests(unittest.TestCase):
    def test_finds_a_cut_and_leaves_neighbours_alone(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [.2, .2, -1], [.2, .2, 1], [.3, .9, 1.], [1, 1, .4]])
        self.assertEqual(dummy.cuts(points, np.array([[0, 1, 2], [3, 4, 5]])).tolist(), [[0, 1]])
        self.assertEqual(len(dummy.cuts(points, np.array([[0, 1, 2], [1, 6, 2]]))), 0)
        self.assertEqual(len(dummy.cuts(points + np.array([[0, 0, 0]] * 3 + [[3, 0, 0]] * 4), np.array([[0, 1, 2], [3, 4, 5]]))), 0)

    def test_a_large_face_through_many_small_ones_is_found(self):
        points, quads = sheet()
        small = raster.triangles(quads)
        points = np.concatenate([points, [[.52, -5, -5], [.52, 6, -5], [.52, .5, 6]]])
        found = dummy.cuts(points, np.concatenate([small, [[len(points) - 3, len(points) - 2, len(points) - 1]]]))
        self.assertGreaterEqual(len(np.unique(found[:, 0])), 20)
        self.assertTrue((found[:, 1] == len(small)).all())

    def test_opens_a_fold_and_keeps_the_rest(self):
        points, quads = sheet(60)
        # A small loop in the middle of the sheet runs through itself, like a crease in an armpit.
        turn = np.clip((points[:, 0] - .5) / .1, -1, 1) * np.pi
        near = np.exp(-((points[:, 1] - .5) / .1) ** 2) * (np.abs(points[:, 1] - .5) < .4)
        points[:, 0] -= .08 * near * np.sin(turn)
        points[:, 2] += .05 * near * (1 + np.cos(turn))
        tris = raster.triangles(quads)
        self.assertGreater(len(dummy.cuts(points, tris)), 0)
        out, before, left = dummy.part_cuts(points, tris, dummy.laplacian(len(points), dummy.edges(quads))[1])
        self.assertGreater(before, 0)
        self.assertEqual(left, 0)
        self.assertEqual(len(dummy.cuts(out, tris)), 0)
        far = np.abs(points[:, 1] - .5) > .45
        self.assertTrue((out[far] == points[far]).all())


class LevelTests(unittest.TestCase):
    def test_a_ledge_goes_and_a_wide_form_stays(self):
        wide = lambda x, y: .1 * np.sin(np.pi * y)
        points, quads = sheet(60, lambda x, y: wide(x, y) + .015 / (1 + np.exp(-(y - .5) / .004)))
        out = dummy.level(points, raster.triangles(quads), np.ones(len(points)), np.zeros(len(points)), 1.8)
        middle = np.abs(points[:, 0] - .5) < .01
        steep = lambda p: np.abs(np.diff(p[middle, 2], 2))[10:-10].max()
        self.assertLess(steep(out), .3 * steep(points))
        inner = (np.abs(points[:, 1] - .5) < .35) & (np.abs(points[:, 0] - .5) < .35)
        self.assertLess(np.abs(out - points)[inner].max(), .009)

    def test_what_is_not_trunk_or_seat_is_held(self):
        points, quads = sheet(40, lambda x, y: .015 * (y > .5))
        none = np.zeros(len(points))
        out = dummy.level(points, raster.triangles(quads), none, none, 1.8)
        self.assertLess(np.abs(out - points).max(), .001)


@unittest.skipUnless(staged_archive(), "MPFB2 archive not staged")
class BodyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = basemesh.load(staged_archive())
        cls.fit = outline.Fit(cls.base, [outline.View(0, np.ones((64, 40), bool))], 1.7, parts=dummy.DUMMY[:3])
        cls.points = cls.fit.points(cls.fit.value)
        cls.tris = raster.triangles(cls.fit.quads)

    def finish(self, points):
        body = self.fit.last
        return dummy.plain(points, self.fit.quads, build.soft(body)[self.fit.ids], body.names, self.fit.heads, 1.7)

    def bend(self, points, where):
        """How sharply the surface turns at the chosen points: distance to the mean of the neighbours."""
        return np.linalg.norm(self.fit.smooth.lap @ points, axis=1)[where]

    def test_the_last_step_levels_waist_and_seat_and_leaves_limbs(self):
        p, body = self.points, self.fit.last
        hip = self.fit.heads[body.index["thigh_l"]]
        waist = self.fit.heads[body.index["spine_01"]][1] + .05
        trunk = np.isin(self.fit.part, [list(outline.JOINTS).index(k) for k in ("chest", "belly", "hips")])
        ledge = p.copy()
        ledge[:, 2] -= .02 * trunk * (p[:, 2] < 0) / (1 + np.exp(-(p[:, 1] - waist) / .002))
        at_waist = trunk & (np.abs(p[:, 1] - waist) < .02) & (p[:, 2] < -.02)
        out, left = self.finish(ledge)
        self.assertEqual(left, 0)
        self.assertLess(self.bend(out, at_waist).max(), .5 * self.bend(ledge, at_waist).max())
        # Cleft: how far the middle of the seat lies in front of the seat beside it.
        def cleft(q):
            row = trunk & (np.abs(p[:, 1] - hip[1] + .03) < .03) & (p[:, 2] < hip[2])
            return q[row & (np.abs(p[:, 0]) < .008), 2].min() - q[row & (np.abs(p[:, 0]) > .04), 2].min()
        self.assertGreater(cleft(p), .01)
        self.assertLess(cleft(out), .6 * cleft(p))
        limbs = np.isin(self.fit.part, [list(outline.JOINTS).index(k) for k in ("head", "lower arms", "hands", "lower legs")])
        self.assertLess(np.abs(out - ledge)[limbs].max(), .004)

    def test_the_last_step_opens_legs_that_touch(self):
        thighs = self.fit.part == list(outline.JOINTS).index("thighs")
        p = self.points.copy()
        inner = np.abs(p[:, 0])[thighs & (p[:, 1] < .7)].min()
        p[:, 0] -= np.sign(p[:, 0]) * thighs * (inner + .003)
        self.assertGreater(len(dummy.cuts(p, self.tris)), 0)
        out, left = self.finish(p)
        self.assertEqual(left, 0)
        self.assertEqual(len(dummy.cuts(out, self.tris)), 0)
        self.assertEqual(len(dummy.cuts(out, raster.triangles(np.roll(self.fit.quads, 1, axis=1)))), 0)

    def test_the_surface_is_closed(self):
        e = np.sort(np.concatenate([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]]), 1)
        self.assertTrue((np.unique(e, axis=0, return_counts=True)[1] == 2).all())

    def known(self, height, macro, values, form=False, marks=False):
        """Draw a figure made by the base from 8 angles, fit a new body to the outlines, return it with its error in mm."""
        source = outline.Fit(self.base, [outline.View(0, np.ones((64, 40), bool))], height, macro=macro, parts=dummy.DUMMY[:3])
        value = source.start.copy()
        for name, v in values.items():
            value[source.names.index(name)] = v
        true = source.points(value)
        grow = height / true[:, 1].max()
        true, heads = true * grow, source.heads * grow
        if form:  # no slider knows it, so that only the outlines can tell it
            true[:, 2] += .02 * np.exp(-((true[:, 1] - 1.0) / .1) ** 2 - (true[:, 0] / .15) ** 2) * (true[:, 2] > 0)
        camera, place = outline.Camera(1 / 4, 1.3 * height / 1.7), np.array([600. * 1.7 / height, 420., 1130.])
        look = lambda points, yaw: camera.project(outline.rotate(points, yaw), place, 608)
        views = [outline.View(yaw, outline.silhouette(look(true, yaw), source.quads, (1216, 832))) for yaw in range(0, 360, 45)]
        spots = []
        for i, names in ((0, ("neck_01", "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r", "hand_l", "hand_r")),
                         (2, ("lowerarm_l", "hand_l"))) if marks else ():
            spots += [(i, n, *look(heads[source.last.index[n]][None], views[i].yaw)[0], .006 * height) for n in names]
        given = {k: v for k, v in macro.items() if k in ("gender", "age")}
        f = outline.Fit(self.base, views, height, macro=given, parts=dummy.DUMMY[:3], marks=spots,
                        camera=outline.Camera(1 / 6, .6 * height))
        f.solve(rounds=12)
        f.solved = f.residual()
        f.refine()
        points = f.points(f.value)
        # Off along the surface's own direction; where the figure stands in depth is free.
        for _ in range(5):
            points = points + (true[cKDTree(true).query(points)[1]] - points).mean(0) * [1, 0, 1]
        near = cKDTree(true).query(points)[1]
        off = 1000 * np.abs(((points - true[near]) * raster.normals(true, self.tris)[near]).sum(1))
        self.assertLess(abs(f.lens.height * f.lens.near - camera.height * camera.near), .03)
        return f, off

    def test_a_known_figure_comes_back_with_its_camera(self):
        f, off = self.known(1.7, {}, {"weight": .7, "muscle": .7, "thighs girth": 1.12, "upper arms girth": .9, "chest depth": 1.1,
                                      "lower legs length": 1.06, "head width": .92, "arm down": 48, "elbow": -22, "leg out": 4},
                            form=True)
        self.assertLess(off.mean(), 4.5)  # 3.6 when written
        self.assertLess(abs(1 / f.lens.near - 4), .8)

    def test_a_squat_broad_figure_comes_back(self):
        # An old, very broad man with short limbs. Arms this short are only found with marks for shoulder, elbow and wrist.
        f, off = self.known(1.3, {"gender": 1., "age": .85}, {
            "gender": 1., "weight": .75, "muscle": .9, "head height": 1.4, "head width": 1.35, "head depth": 1.35, "neck girth": 1.6,
            "neck length": .7, "shoulders length": 1.3, "chest width": 1.35, "chest depth": 1.35, "belly width": 1.35,
            "belly depth": 1.4, "hips width": 1.25, "upper arms length": .85, "lower arms length": .85, "upper arms girth": 1.6,
            "lower arms girth": 1.7, "hands size": 1.45, "thighs length": .5, "lower legs length": .5, "thighs girth": 1.3,
            "lower legs girth": 1.4, "feet length": 1.2, "feet width": 1.3, "arm down": 50, "leg out": 5}, marks=True)
        self.assertLess(off.mean(), 3.6)  # 2.6 when written
        self.assertLess(np.percentile(off, 90), 8)  # 5.7 when written
        # The free step after the parts hides parts that were held back, so look at the parts alone: .035, with limits .6 to 1.7 .061.
        self.assertLess(f.solved, .047)

    def test_a_large_chest_comes_back_and_the_best_round_is_kept(self):
        f, off = self.known(1.7, {"gender": 0., "cupsize": 1., "firmness": .7}, {
            "gender": 0., "weight": .55, "chest depth": 1.45, "chest width": 1.2, "belly width": .8, "belly depth": .85,
            "hips width": 1.15, "arm down": 50, "elbow": -15})
        self.assertLess(off.mean(), 3.2)  # 2.2 when written
        # Here the rounds do not get better one after the other: the last one is not the best.
        self.assertGreater(f.course[-1], min(f.course) + .002)
        self.assertAlmostEqual(f.solved, min(f.course), places=6)


if __name__ == "__main__":
    unittest.main()

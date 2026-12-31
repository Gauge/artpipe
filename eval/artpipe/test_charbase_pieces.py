"""Ready pieces on a body: every one leaves it closed, uncut, alike on both sides and on the right joints.

Needs the pinned MPFB2 archive for the body and skips those tests when it is not staged."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.charbase import base as basemesh
from capabilities.charbase import dummy, kit, outline, pieces, raster
from test_charbase_kit import ball
from test_charbase_outline import staged_archive


class PatchTests(unittest.TestCase):
    def test_a_patch_is_one_piece_without_holes(self):
        m = ball(20)
        middle = m.points[m.quads].mean(1)
        out = np.hypot(middle[:, 0], middle[:, 1])
        ring = (out < .12) & (out > .04) & (middle[:, 2] > 0)
        chosen = ring | (middle[:, 2] < -.18)  # a ring in front and a second patch behind
        first = np.flatnonzero(ring)[0]
        self.assertTrue(np.array_equal(kit.whole(m.quads, chosen, first), (out < .12) & (middle[:, 2] > 0)))

    def test_a_ray_that_meets_nothing_is_refused(self):
        self.assertAlmostEqual(pieces.surface(ball(), np.zeros(3), [0, 0, 2])[2], .2, delta=.002)
        with self.assertRaisesRegex(ValueError, "does not lie"):
            pieces.surface(ball(), np.array([0, 1., 0]), [0, 1, 0])


def creature():
    """A squat trunk with two arms close to its flanks: no human body, so these tests need no archive."""
    joints = [("root", None, (0, .1, 0)), ("pelvis", "root", (0, .25, 0)), ("spine_01", "pelvis", (0, .4, 0)),
              ("spine_02", "spine_01", (0, .55, 0)), ("neck_01", "spine_02", (0, .8, 0)), ("head", "neck_01", (0, .92, 0))]
    for s, x in (("l", 1), ("r", -1)):
        joints += [(f"upperarm_{s}", "spine_02", (.3 * x, .7, 0)), (f"lowerarm_{s}", f"upperarm_{s}", (.42 * x, .5, 0)),
                   (f"hand_{s}", f"lowerarm_{s}", (.47 * x, .3, 0))]
    m = pieces.trunk([(.1, .22, .2, -.2), (.3, .3, .28, -.28), (.55, .27, .25, -.25), (.8, .17, .16, -.17),
                      (.95, .22, .22, -.22), (1.15, .15, .15, -.17)], joints, n=72)
    for s, x in (("l", 1), ("r", -1)):
        root = pieces.surface(m, np.array([0, .7, 0]), [x, 0, 0])
        line = [root, [.33 * x, .66, 0], [.42 * x, .5, 0], [.47 * x, .3, 0], [.48 * x, .22, 0]]
        kit.grow(m, line, [.075, .07, .065, .06, .03], [0, 0, 1.], joints=[m.names.index(f"{n}_{s}") for n in ("upperarm", "lowerarm", "hand")])
    return m


class CreatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = creature()

    def body(self):
        m = self.first
        return kit.Mesh(m.points, m.quads, m.weights, m.names, m.heads, m.parents)

    def sound(self, m):
        pieces.settle(m)
        t = raster.triangles(m.quads)
        self.assertEqual(kit.faults(m.quads), 0)
        self.assertEqual(len(dummy.cuts(m.points, t)), 0)
        a, b, c = (m.points[t[:, k]] for k in range(3))
        self.assertGreater((np.cross(a, b) * c).sum(), 0)
        np.testing.assert_allclose(m.weights.sum(1), 1, atol=1e-6)

    def clear(self, part, *others):
        """The part is closed and touches nothing."""
        self.sound_part(part)
        t = raster.triangles(part.quads)
        for other in others:
            first = raster.triangles(other.quads)
            both = dummy.cuts(np.concatenate([other.points, part.points]), np.concatenate([first, t + len(other.points)]))
            self.assertEqual([p for p in both if (p[0] < len(first)) != (p[1] < len(first))], [])

    def sound_part(self, part):
        t = raster.triangles(part.quads)
        self.assertEqual(kit.faults(part.quads), 0)
        self.assertEqual(len(dummy.cuts(part.points, t)), 0)
        a, b, c = (part.points[t[:, k]] for k in range(3))
        self.assertGreater((np.cross(a, b) * c).sum(), 0)

    def test_a_trunk_is_closed_follows_its_joints_and_takes_limbs(self):
        m = self.body()
        self.sound(m)
        lead = [m.names[j] for j in m.weights.argmax(1)]
        for name, low, high in (("pelvis", 0, .45), ("head", .85, 1.4), ("hand_l", 0, .45)):
            y = m.points[[n == name for n in lead], 1]
            self.assertTrue(len(y) and y.min() >= low and y.max() <= high, (name, y.min(), y.max()))
        self.assertAlmostEqual(np.abs(m.points[np.abs(m.points[:, 1] - .3) < .02, 0]).min(), 0, delta=.05)
        with self.assertRaisesRegex(ValueError, "rising heights"):
            pieces.trunk([(0, 1, 1, -1), (0, 1, 1, -1), (1, 1, 1, -1)], [("pelvis", None, (0, 0, 0))])
        with self.assertRaisesRegex(ValueError, "before it"):
            pieces.trunk([(0, 1, 1, -1), (.5, 1, 1, -1), (1, 1, 1, -1)], [("pelvis", "root", (0, 0, 0))])
        with self.assertRaisesRegex(ValueError, "one joint"):
            pieces.trunk([(0, 1, 1, -1), (.5, 1, 1, -1), (1, 1, 1, -1)], [("root", None, (0, 0, 0))])

    def test_a_horn_bends_where_it_is_told_and_takes_a_ring(self):
        tips = {}
        for name, bend in (("in", (-1, .5, 0)), ("out", (1, .5, 0)), ("back", (0, .25, -1))):
            m = self.body()
            feet = pieces.horn(m, turn=75, lift=35, length=1., thick=.2, back=40, bend=bend)
            self.sound(m)
            self.assertEqual(len(feet), 2)
            rings = [pieces.ring(m, *f) for f in feet]
            for r, f in zip(rings, feet):
                self.clear(r, m)
                self.assertLess(np.linalg.norm(r.points.mean(0) - f[0]), 2 * f[2])
                self.assertLess(np.linalg.norm(r.points - f[0], axis=1).max(), 3.2 * f[2])  # it stays at the foot
            head = m.points[pieces.share(m, "head") > .9]
            left, right = head[head[:, 0] > 0], head[head[:, 0] < 0]
            far = lambda p: p[np.linalg.norm(p - [0, 1, 0], axis=1).argmax()]
            tips[name] = far(left)
            self.assertLess(np.linalg.norm(far(left) - far(right) * [-1, 1, 1]), .03)
        self.assertGreater(tips["out"][0], tips["in"][0] + .05)
        self.assertLess(tips["back"][2], min(tips["in"][2], tips["out"][2]) - .05)

    def test_a_shell_tilts_moves_and_takes_spikes_of_their_own_size_with_rings(self):
        m = self.body()
        own = [(0, .6, .3, .1), (0, 0, .6, .16), (.5, -.3, .2, .08)]
        plain, _ = pieces.shell(m, wide=1., high=.9, own=own)
        c, s = np.cos(np.radians(15)), np.sin(np.radians(15))
        for p in (m.points, m.heads):  # the same creature, bent forward
            p[:] = (p - [0, .52, 0]) @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) + [0, .52, 0]
        part, names = pieces.shell(m, wide=1., high=.9, own=own, tilt=15)
        self.clear(part, m)
        self.assertEqual(set(names), {"plate", "inside", "rim", "spike"})
        self.assertEqual([round(f[2] / part.feet[0][2], 2) for f in part.feet], [1, 1.6, .8])
        self.assertGreater(part.feet[2][0][0], .05)  # across counts to its own left
        lean = [np.subtract(q.feet[0][0], q.feet[1][0]) for q in (part, plain)]
        turned = np.degrees(np.arctan2(lean[0][2], lean[0][1]) - np.arctan2(lean[1][2], lean[1][1]))
        self.assertAlmostEqual(turned, 15, delta=3)
        higher, _ = pieces.shell(m, wide=1., high=.9, own=own, tilt=15, lift=.2)
        self.clear(higher, m)
        self.assertGreater(higher.points[:, 1].max(), part.points[:, 1].max() + .03)
        for foot in part.feet:
            self.clear(pieces.ring(part, *foot), part, m)
        with self.assertRaisesRegex(ValueError, "inside its rim"):
            pieces.shell(m, own=[(.9, .9, .3, .1)])

    def test_a_band_becomes_thin_beside_the_flank_and_a_collar_slants(self):
        m = self.body()
        part, _ = pieces.band(m, "upperarm_l", "lowerarm_l", at=.8, wide=.5, squeeze=True)
        self.clear(part, m)
        collar, _ = pieces.band(m, "neck_01", "head", at=.1, wide=.25, thick=.08, count=0, tilt=20)
        self.clear(collar, m)
        front, back = collar.points[collar.points[:, 2] > .1], collar.points[collar.points[:, 2] < -.1]
        self.assertLess(front[:, 1].mean(), back[:, 1].mean() - .03)
        with self.assertRaisesRegex(ValueError, "no room"):
            pieces.band(m, "upperarm_l", "lowerarm_l", at=.15, wide=.5, squeeze=True)


@unittest.skipUnless(staged_archive(), "MPFB2 archive not staged")
class PieceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = basemesh.load(staged_archive())
        cls.fit = outline.Fit(base, [outline.View(0, np.ones((64, 40), bool))], 1.7, parts=dummy.DUMMY[:3])
        full = np.zeros((len(base.rest), 3))
        full[cls.fit.ids] = cls.fit.points(cls.fit.value)
        cls.points = dummy.smoother(base)(full)[cls.fit.ids]

    def body(self, squat=False):
        b = self.fit.last
        m = kit.Mesh(self.points, self.fit.quads, b.weights[self.fit.ids], b.names, self.fit.heads, b.parents)
        if squat:  # short and wide: every piece has to take its size from the body
            m.points, m.heads = m.points * [.9, .6, .9], m.heads * [.9, .6, .9]
        m.tidy()
        return m

    def sound(self, m):
        before, left = pieces.settle(m)
        self.assertLess(before, 80)
        self.assertEqual(left, 0)
        self.assertEqual(kit.faults(m.quads), 0)
        self.assertEqual(len(dummy.cuts(m.points, raster.triangles(m.quads))), 0)
        np.testing.assert_allclose(m.weights.sum(1), 1, atol=1e-6)
        self.assertEqual(m.weights.shape[1], len(m.names))

    def furthest(self, m, joint, way):
        p = m.points[m.weights[:, m.names.index(joint)] > .9]
        return p[(p @ np.asarray(way, float)).argmax()]

    def test_all_pieces_together_on_a_tall_and_a_squat_body(self):
        for squat in (False, True):
            with self.subTest(squat=squat):
                m = self.body(squat)
                tall = np.ptp(m.points[:, 1])
                face, ground = self.furthest(m, "head", [0, 0, 1]), m.points[:, 1].min()
                pieces.hands(m, 3, claws=True)
                pieces.feet(m, 3)
                pieces.horn(m)
                pieces.snout(m)
                chain = pieces.tail(m, side=30)
                self.sound(m)
                self.assertGreater(self.furthest(m, "head", [0, 0, 1])[2], face[2] + .03 * tall)
                end = self.furthest(m, "tail_06", [0, 0, -1])
                self.assertLess(end[2], -.25 * tall)
                self.assertGreater(end[0], 0)  # to its own left
                self.assertGreater(m.points[:, 1].min(), ground - .01 * tall)  # nothing sinks into the ground
                self.assertEqual([m.parents[j] for j in chain], [m.names.index("pelvis"), *chain[:-1]])
                self.assertEqual([n for n in m.names if n.startswith("pinky")], [])

    def test_hands_with_one_to_four_fingers(self):
        for fingers in (1, 2, 3, 4):
            with self.subTest(fingers=fingers):
                m = self.body()
                pieces.hands(m, fingers, thumb=1.3 if fingers == 1 else 1)
                self.sound(m)
                left = [n for n in m.names if n.endswith("_03_l") and not n.startswith("thumb")]
                self.assertEqual(len(left), fingers)
                for name in left:
                    a, b = self.furthest(m, name, [1, -1, 0]), self.furthest(m, name[:-1] + "r", [-1, -1, 0])
                    self.assertLess(np.linalg.norm(a - b * [-1, 1, 1]), .012)
        with self.assertRaisesRegex(ValueError, "1 to 4"):
            pieces.hands(self.body(), 5)

    def test_feet_are_as_wide_as_asked(self):
        wide = []
        for share, toes, claws in ((1., 4, False), (1.5, 2, True)):
            m = self.body()
            pieces.feet(m, toes, wide=share, claws=claws, spread=0)
            self.sound(m)
            p = m.points[m.weights[:, m.names.index("ball_l")] > .9]
            wide.append(np.ptp(p[:, 0]))
        self.assertGreater(wide[1], 1.2 * wide[0])

    def test_an_ear_is_a_flat_horn_and_one_horn_may_stand_alone(self):
        m = self.body()
        pieces.horn(m, turn=90, lift=45, thick=.3, length=.7, flat=.35)
        pieces.horn(m, turn=0, lift=60, pair=False)
        self.sound(m)

    def girth(self, m, a, b, at=.5):
        """Mean distance of the surface from the line of a bone, at one place of its length."""
        start, end = pieces.joint(m, a), pieces.joint(m, b)
        q = m.points[m.weights[:, m.names.index(a)] > .7] - start
        t = q @ (end - start) / ((end - start) @ (end - start))
        q = (q - np.outer(t, end - start))[np.abs(t - at) < .08]
        return np.linalg.norm(q, axis=1).mean()

    def test_a_limb_takes_its_girth_along_its_length(self):
        m, plain = self.body(), self.body()
        pieces.limb(m, ((0, .9), (.5, .6), (.95, .8), (1.5, 2.1), (2, 1.1)))
        other = plain.weights[:, [i for i, n in enumerate(plain.names) if "arm" in n]].sum(1) < .005
        self.assertEqual(np.abs(m.points[other] - plain.points[other]).max(), 0)
        self.sound(m)
        for side in "lr":
            thin = self.girth(m, f"upperarm_{side}", f"lowerarm_{side}") / self.girth(plain, f"upperarm_{side}", f"lowerarm_{side}")
            thick = self.girth(m, f"lowerarm_{side}", f"hand_{side}") / self.girth(plain, f"lowerarm_{side}", f"hand_{side}")
            self.assertAlmostEqual(thin, .63, delta=.08)
            self.assertAlmostEqual(thick, 2.05, delta=.15)
        with self.assertRaisesRegex(ValueError, "rising"):
            pieces.limb(self.body(), ((1, 1), (.5, 2)))

    def test_the_jaw_comes_forward_and_the_skull_stays(self):
        m, plain = self.body(), self.body()
        middle, half = pieces.skull(plain)
        pieces.jaw(m, out=.4, drop=.1)
        self.sound(m)
        moved = np.linalg.norm(m.points - plain.points, axis=1)
        self.assertGreater(moved.max(), .25 * half[1])
        self.assertEqual(moved[plain.points[:, 1] > middle[1] + .2 * half[1]].max(), 0)

    def part_is_sound(self, part, names, kinds, body):
        self.assertEqual(set(names), set(kinds))
        self.assertEqual(len(names), len(part.quads))
        self.assertEqual(kit.faults(part.quads), 0)
        t = raster.triangles(part.quads)
        self.assertEqual(len(dummy.cuts(part.points, t)), 0)
        a, b, c = (part.points[t[:, k]] for k in range(3))
        self.assertGreater((np.cross(a, b) * c).sum(), 0)  # it faces outwards
        np.testing.assert_allclose(part.weights.sum(1), 1, atol=1e-6)
        first = raster.triangles(body.quads)
        both = dummy.cuts(np.concatenate([body.points, part.points]), np.concatenate([first, t + len(body.points)]))
        self.assertEqual([p for p in both if (p[0] < len(first)) != (p[1] < len(first))], [])

    def test_a_shell_lies_behind_a_tall_and_a_squat_body(self):
        for squat in (False, True):
            with self.subTest(squat=squat):
                m = self.body(squat)
                part, names = pieces.shell(m, rows=(1, 2))
                self.part_is_sound(part, names, ("plate", "inside", "rim", "spike"), m)
                back = m.points[m.weights[:, m.names.index("spine_02")] > .5][:, 2].min()
                self.assertLess(part.points[:, 2].min(), back)

    def test_bands_with_spikes_round_arm_and_neck(self):
        m = self.body()
        part, names = pieces.band(m, "lowerarm_l", "hand_l", at=.8)
        self.part_is_sound(part, names, ("band", "spike"), m)
        self.assertGreater(part.points[:, 0].min(), 0)
        part, names = pieces.band(m, "neck_01", "head", at=.3, wide=.4, count=8)
        self.part_is_sound(part, names, ("band", "spike"), m)
        behind, names = pieces.shell(m, worn=(part,))
        self.part_is_sound(behind, names, ("plate", "inside", "rim", "spike"), m)
        both = kit.Mesh(np.concatenate([m.points, part.points]), np.concatenate([m.quads, part.quads + len(m.points)]),
                        np.concatenate([m.weights, part.weights]), m.names, m.heads, m.parents)
        self.part_is_sound(behind, names, ("plate", "inside", "rim", "spike"), both)
        bare, names = pieces.band(m, "calf_r", "foot_r", count=0)
        self.part_is_sound(bare, names, ("band",), m)


if __name__ == "__main__":
    unittest.main()

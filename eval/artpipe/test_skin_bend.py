"""Check the test bend on two plain legs whose skin is bound right and wrong."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import skin_bend

BONES = [dict(name="hips", head=(0, 0, 1), tail=(0, 0, 1.2), parent=None),
         dict(name="left", head=(.15, 0, 1), tail=(.15, 0, 0), parent=0),
         dict(name="right", head=(-.15, 0, 1), tail=(-.15, 0, 0), parent=0)]


def legs(half=.1, rows=21):
    """Two square tubes, their points and triangles, and which leg each point belongs to."""
    points, triangles, side = [], [], []
    for bone, x in ((1, .15), (2, -.15)):
        for k in range(rows):
            first = len(points)
            points += [(x + a * half, b * half, k / (rows - 1)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            side += [bone] * 4
            if k:
                for i in range(4):
                    a, b, c, d = first - 4 + i, first - 4 + (i + 1) % 4, first + (i + 1) % 4, first + i
                    triangles += [(a, b, c), (a, c, d)]
    return np.array(points), np.array(triangles), np.array(side)


class SkinBendTests(unittest.TestCase):
    def test_right_skin_holds_and_a_patch_of_the_other_leg_tears(self):
        points, triangles, side = legs()
        weights = np.eye(3)[side]
        self.assertEqual(skin_bend.comes_apart(points, triangles, weights, BONES), {"share": 0., "joints": {}})
        patch = (side == 1) & (points[:, 2] > .3) & (points[:, 2] < .6) & (points[:, 1] < 0)
        weights[patch] = np.eye(3)[2]
        report = skin_bend.comes_apart(points, triangles, weights, BONES)
        self.assertGreater(min(report["joints"].values()), skin_bend.LIMIT)
        self.assertEqual(report["joints"].keys(), {"left", "right"})

    def test_a_stout_leg_far_from_its_bone_holds(self):
        points, triangles, side = legs(half=.14)
        points[:, 1] *= 4
        self.assertEqual(skin_bend.comes_apart(points, triangles, np.eye(3)[side], BONES)["share"], 0)

    def test_a_torn_arm_counts_against_the_arm_and_not_against_the_whole_figure(self):
        points, triangles, side = legs()
        weights = np.eye(3)[side]
        weights[(side == 1) & (points[:, 2] > .3) & (points[:, 2] < .6) & (points[:, 1] < 0)] = np.eye(3)[2]
        alone = skin_bend.comes_apart(points, triangles, weights, BONES)
        wall = np.array([(-3, 5, 0), (3, 5, 0), (3, 5, 2), (-3, 5, 2)])         # much skin on the hips, and size alike
        size = np.ptp(points, axis=0).max()
        wall = wall * (size / 6) + (0, 0, 0)
        n = len(points)
        both = skin_bend.comes_apart(np.r_[points, wall], np.r_[triangles, [(n, n + 1, n + 2), (n, n + 2, n + 3)]],
                                     np.r_[weights, np.eye(3)[[0] * 4]], BONES)
        self.assertLess(both["share"], alone["share"])
        self.assertGreaterEqual(both["joints"]["left"], .9 * alone["joints"]["left"])

    def test_copies_on_a_texture_seam_move_as_one(self):
        points, triangles, side = legs()
        apart = points[triangles].reshape(-1, 3)
        weights = np.eye(3)[side[triangles].reshape(-1)]
        report = skin_bend.comes_apart(apart, np.arange(len(apart)).reshape(-1, 3), weights, BONES)
        self.assertEqual(report["share"], 0)

    def test_nothing_to_bend(self):
        empty = {"share": 0., "joints": {}}
        self.assertEqual(skin_bend.comes_apart(np.zeros((0, 3)), [], np.zeros((0, 3)), BONES), empty)
        self.assertEqual(skin_bend.comes_apart(np.zeros((2, 3)), [], np.zeros((2, 3)), BONES), empty)


class SoftTransfer(unittest.TestCase):
    def test_smooth_weights_on_wrong_joint_and_on_nearby_elbow(self):
        # A five millimetre step changes the child weight by only four percent.
        points = np.array([[1., y, .005*i] for i in range(26) for y in (0., .005)])
        faces = [[2*i+j for j in k] for i in range(25) for k in ((0, 1, 2), (2, 1, 3))]
        share = points[:, 2] / .125
        weights = np.stack([1-share, share], 1)
        bones = [BONES[0], dict(name="arm", head=(0, 0, 0), tail=(0, 0, 1), parent=0)]
        self.assertGreater(skin_bend.comes_apart(points, faces, weights, bones)["joints"].get("arm", 0),
                           skin_bend.LIMIT)
        self.assertEqual(skin_bend.comes_apart(points - [1, 0, 0], faces, weights, bones)["joints"], {})


    def test_triangle_weights_do_not_need_a_dense_face_by_bone_table(self):
        import tracemalloc
        points = np.array([[x, y, 0.] for x in range(2048) for y in (0., 1.)])
        faces = np.array([[2*i+j for j in k] for i in range(2047) for k in ((0, 1, 2), (2, 1, 3))])
        weights = np.zeros((len(points), 128))
        weights[:, 0] = 1
        tracemalloc.start()
        try:
            skin_bend.comes_apart(points, faces, weights, [BONES[0]] + [BONES[1]]*127)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 18 * 1024**2)


if __name__ == "__main__":
    unittest.main()

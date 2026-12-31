"""Tests for `layer_fixture`: exact round trip, 3D wheel/door motion accuracy, twin alignment and pole crossings."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe"))

import layer_fixture  # noqa: E402
import layer_motion  # noqa: E402
import layer_tree  # noqa: E402
import layerset  # noqa: E402
import psd  # noqa: E402


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_fixture_validates_and_round_trips_exact(self):
        ls, source, _ = layer_fixture.build()
        self.assertEqual(ls.validate(), [])
        self.assertEqual(layer_tree.problems(ls.tree, ls), [])
        np.testing.assert_array_equal(ls.composite(), source)

        path = layer_fixture.write(self.tmp / "fixture")
        back = layerset.load(path)
        self.assertEqual(back.validate(), [])
        self.assertEqual(back.tree, ls.tree)
        self.assertEqual(len(back.layers), len(ls.layers))
        for a, b in zip(ls.ordered(), back.ordered()):
            self.assertEqual((a.name, a.group, a.z, a.blend, a.visible, a.role, a.side, a.ways),
                             (b.name, b.group, b.z, b.blend, b.visible, b.role, b.side, b.ways))
            np.testing.assert_array_equal(a.rgba, b.rgba)
            np.testing.assert_array_equal(a.depth, b.depth)
            if a.made is None:
                self.assertIsNone(b.made)
            else:
                np.testing.assert_array_equal(a.made, b.made)
                np.testing.assert_array_equal(a.completed, b.completed)
        np.testing.assert_array_equal(back.composite(), source)

    def test_door_and_tilted_wheel_match_3d_truth_within_subpixel(self):
        ls, _, truth = layer_fixture.build()
        # Door hinge across [-35, 115]: closes flush onto opening at -35, seen from behind at 115!
        for ang in (-35, -15, 0, 30, 60, 95, 115):
            gt_uv, gt_side = truth["door_3d"]["project"](ang)
            got_uv = layer_motion.points(ls.tree, "door", {"door": ang}, truth["door_3d"]["rest_uv"])
            err = float(np.max(np.linalg.norm(got_uv - gt_uv, axis=1)))
            self.assertLess(err, 0.01, f"door at {ang} deg error {err}")
            self.assertEqual(layer_motion.facing(ls.tree, "door", {"door": ang}), gt_side)
        # Door at -35 deg lands squarely on the doorway opening.
        closed = layer_motion.points(ls.tree, "door", {"door": -35}, truth["door_3d"]["rest_uv"])
        np.testing.assert_allclose(closed, truth["door_3d"]["opening_uv"], atol=0.01)

        # Tilted four-armed wheel across [-180, 180].
        for ang in (-180, -90, -45, 0, 45, 90, 135, 180):
            gt_uv = truth["wheel_3d"]["project"](ang)
            got_uv = layer_motion.points(ls.tree, "wheel_hub", {"wheel_hub": ang}, truth["wheel_3d"]["rest_uv"])
            err = float(np.max(np.linalg.norm(got_uv - gt_uv, axis=1)))
            self.assertLess(err, 0.01, f"wheel at {ang} deg error {err}")

        # Rotating wheel_hub by +90 deg maps wheel_arm_1 onto wheel_arm_2!
        M90 = layer_motion.matrix(ls.tree, "wheel_arm_1", {"wheel_hub": 90})
        a1 = (ls.get("wheel_arm_1").alpha >= 128).astype(np.uint8)
        a2 = ls.get("wheel_arm_2").alpha >= 128
        warped = cv2.warpPerspective(a1, M90, (ls.width, ls.height), flags=cv2.INTER_NEAREST) > 0
        iou = float((warped & a2).sum()) / float((warped | a2).sum())
        self.assertGreater(iou, 0.90, f"twin wheel arms IoU={iou:.3f}")

    def test_pole_crosses_figure_twice_and_has_true_hidden_pixels(self):
        ls, _, _ = layer_fixture.build()
        pf = ls.get("pole_front")
        pb = ls.get("pole_back")
        coat = ls.get("coat_trunk")
        sleeve_l = ls.get("coat_arm_l")
        # Crossing 1: pole_front overlaps coat_trunk in front (higher z), and coat_trunk has hidden made pixels under it.
        self.assertGreater(pf.z, coat.z)
        ov1 = (pf.alpha >= 128) & (coat.alpha >= 128)
        self.assertGreater(int(ov1.sum()), 30)
        self.assertTrue(coat.made[ov1].all())
        # Crossing 2: pole_back overlaps coat_arm_l from behind (lower z), and pole_back has hidden made pixels under it.
        self.assertLess(pb.z, sleeve_l.z)
        ov2 = (pb.alpha >= 128) & (sleeve_l.alpha >= 128)
        self.assertGreater(int(ov2.sum()), 20)
        self.assertTrue(pb.made[ov2].all())
        # Hidden faces have visible=False and made pixels covering their artwork.
        for fname in ("door_back", "door_edge"):
            fl = ls.get(fname)
            self.assertFalse(fl.visible)
            self.assertGreater(int((fl.made > 0).sum()), 50)

    def test_fixture_uncovered_and_psd_readback(self):
        ls, _, _ = layer_fixture.build()
        unc = layer_motion.uncovered(ls, ls.tree, step=30.0)
        self.assertTrue(unc["room_interior"].any())
        self.assertTrue(unc["wall"].any())
        self.assertTrue(unc["wheel_post"].any())
        self.assertTrue(unc["anna_trunk"].any())
        self.assertTrue(unc["coat_trunk"].any())

        out_psd = ls.export_psd(self.tmp / "fixture.psd")
        parsed = psd.read(out_psd)
        self.assertEqual([la["name"] for la in parsed["layers"]], [la.name for la in ls.ordered()])


if __name__ == "__main__":
    unittest.main()

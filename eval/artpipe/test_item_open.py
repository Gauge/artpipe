"""An open rim is not an open instep."""

from pathlib import Path
import sys
import unittest

from PIL import Image
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from item_open import repair_instep, paint_open  # noqa: E402


class OpenTests(unittest.TestCase):
    def setUp(self):
        self.block = trimesh.creation.box().subdivide().subdivide().subdivide()
        self.profile = Image.new("RGBA", (128, 128), "blue")

    def test_two_good_or_two_missing_leave_shape_alone(self):
        for mesh in (self.block, trimesh.creation.icosphere()):
            out, note = repair_instep(mesh, self.profile, self.profile)
            self.assertIs(out, mesh)
            self.assertNotIn("replaced", note)

    def test_mismatching_profiles_are_not_evidence(self):
        side = self.profile.crop((0, 0, 40, 128))
        self.assertLess(repair_instep(self.block, side, self.profile)[1]["mirror"], 0.8)

    def test_one_missing_wall_both_directions(self):
        for sign, angle in [(1, "090"), (-1, "270")]:
            m = self.block.copy()
            v = m.vertices
            v[
                (v[:, 0] * sign >= -0.125) & (abs(v[:, 2]) < 0.25) & (v[:, 1] > 0), 1
            ] *= 0.4
            out, note = repair_instep(m, self.profile, self.profile)
            self.assertEqual(note["replaced"], angle)
            self.assertTrue(out.is_volume)
            self.assertAlmostEqual(out.bounds[:, 0].sum(), 0, places=4)

    def test_inside_colour_does_not_reach_outer_rim(self):
        end = self.profile.copy()
        end.paste("red", (0, 0, 128, 32))
        paint = paint_open(self.block, [end, self.profile, end, self.profile])
        rim = paint[self.block.vertices[:, 1] > 0.4]
        self.assertLess(rim[:, 0].max(), 1)
        self.assertGreater(rim[:, 2].min(), 250)

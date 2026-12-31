"""Check action selection, frame sampling and root motion in the sprite scene."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks


class DirspriteSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import bpy
    import numpy as np

    import dirsprite_scene as scene

    class AnimationChecks(unittest.TestCase):
        def test_action_selection_restores_object_basis_and_uses_seconds(self):
            obj = bpy.data.objects.new("Animated", None)
            scene.scene.collection.objects.link(obj)
            for frame, x in [(0, 0), (120, 5)]:
                obj.location.x = x
                obj.keyframe_insert("location", frame=frame)
            animation = obj.animation_data
            action = animation.action
            animation.action = None
            track = animation.nla_tracks.new()
            track.name = "stride"
            track.strips.new("take", 0, action)
            obj.location = (2, 3, 4)
            bindings = list(scene.tracks([obj]))
            self.assertEqual(len(bindings), 1)
            obj.location = (8, 9, 10)
            self.assertEqual(scene.activate(bindings, "stride"), 1.0)
            self.assertEqual(tuple(obj.location), (2, 3, 4))
            self.assertEqual(animation.action, action)
            with self.assertRaisesRegex(ValueError, "No imported glTF action"):
                scene.activate(bindings, "unknown")
            self.assertEqual(scene.activate([], "static"), 0.)
            scene.sample({"start": 1, "stride": 2, "fps": 16}, 1)
            self.assertEqual((scene.scene.frame_current, scene.scene.frame_subframe), (22, .5))

        def test_in_place_removes_horizontal_root_motion_but_preserves_z(self):
            bpy.ops.mesh.primitive_cube_add(size=2)
            obj = bpy.context.object
            obj.name = "Motion root"
            for frame, position in [(0, (1, 1, 1)), (120, (3, 5, 7))]:
                obj.location = position
                obj.keyframe_insert("location", frame=frame)
            clip = {"root_motion": "in-place", "root": obj.name, "count": 2, "start": 0, "stride": 1, "fps": 1}
            transforms = scene.lock_motion([obj], clip)
            self.assertEqual(clip["root_motion_mode"], "in-place")
            np.testing.assert_allclose(clip["root_motion"], [[0, 0, 0, 0], [2, 4, 0, 0]], atol=1e-6)
            np.testing.assert_allclose(transforms[1].translation, [-2, -4, 0], atol=1e-6)
            points, = scene.pose([obj])
            np.testing.assert_allclose(points.min(axis=0), [2, 4, 6])
            np.testing.assert_allclose(points.max(axis=0), [4, 6, 8])
            with self.assertRaisesRegex(ValueError, "socket bone"):
                scene.motion_root([obj], "missing", bone_only=True)

    check_in_blender(AnimationChecks)

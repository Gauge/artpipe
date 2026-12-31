"""Check headless impostor atlas registration and padding using synthetic EXR data."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, intercept_render, run_checks

ROOT = Path(__file__).resolve().parents[2]


class ImpostorSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import json
    import math

    import bpy
    import numpy as np

    class AtlasChecks(unittest.TestCase):
        def test_two_registered_tiles_preserve_linear_colour_and_alpha(self):
            dest = Path(sys.argv[-1])
            source = dest / "cube.glb"
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=2, location=(2, 3, 4))
            bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
            (dest / "bake.json").write_text(json.dumps({
                "input": str(source), "seed": 9, "samples": 2, "threads": 1, "size": 6, "padding": 1,
                "grid": 2, "rows": 1, "passes": ["albedo"],
                "frames": [{"direction": [0, 0, 1]}, {"direction": [0, 0, -1]}],
            }))
            r = math.sqrt(3)

            def render(*, write_still):
                self.assertTrue(write_still)
                sc = bpy.context.scene
                self.assertEqual((sc.render.resolution_x, sc.render.resolution_y), (8, 4))
                self.assertEqual(sc.render.image_settings.file_format, "OPEN_EXR")
                self.assertEqual(sc.cycles.seed, 9)
                self.assertAlmostEqual(sc.camera.data.ortho_scale, 4*r, places=5)
                instances = [obj for obj in sc.objects if obj.instance_type == "COLLECTION"]
                np.testing.assert_allclose([tuple(o.matrix_world.translation) for o in instances],
                                           [(-r-2, -4, 3), (r+2, -4, -3)], atol=1e-6)
                image = bpy.data.images.new("Exposure", 8, 4, alpha=True, float_buffer=True)
                data = np.zeros((4, 8, 4), np.float32)
                data[:, :4, :] = (.25, 0., 0., 1.)
                data[:, 4:, :] = (0., .125, 0., 1.)
                image.pixels.foreach_set(data.ravel())
                image.save_render(sc.render.filepath, scene=sc)
                bpy.data.images.remove(image)

            intercept_render(ROOT / "tools/artpipe/impostor_scene.py", dest, render)
            atlas = np.load(dest / "albedo.npy")
            self.assertEqual(atlas.shape, (6, 12, 4))
            np.testing.assert_array_equal(atlas[2, 2], [137, 0, 0, 255])
            np.testing.assert_array_equal(atlas[2, 8], [0, 99, 0, 255])
            np.testing.assert_array_equal(atlas[0, 2], [137, 0, 0, 0])
            np.testing.assert_array_equal(atlas[0, 8], [0, 99, 0, 0])
            self.assertEqual(int((atlas[:, :, 3] != 0).sum()), 32)
            bounds = json.loads((dest / "impostor.json").read_text())
            self.assertEqual(bounds["pivot"], [2, 3, -3])
            self.assertEqual(bounds["bounding_sphere"]["center"], [2, 4, -3])
            self.assertAlmostEqual(bounds["bounding_sphere"]["radius"], r, places=5)
            self.assertFalse((dest / "frame.exr").exists())

        def test_a_rigged_model_is_measured_without_the_ball_that_draws_bones(self):
            dest = Path(sys.argv[-1]) / "rigged"
            dest.mkdir()
            source = dest / "rigged.glb"
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.object.armature_add(location=(0, 0, 0))
            rig = bpy.context.object
            bpy.ops.mesh.primitive_cube_add(size=.2)
            cube = bpy.context.object
            cube.vertex_groups.new(name="Bone").add(range(8), 1, "REPLACE")
            cube.parent = rig
            cube.modifiers.new("Rig", "ARMATURE").object = rig
            bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
            (dest / "bake.json").write_text(json.dumps({
                "input": str(source), "seed": 9, "samples": 1, "threads": 1, "size": 6, "padding": 1,
                "grid": 1, "rows": 1, "passes": [], "frames": [{"direction": [0, 0, 1]}]}))
            intercept_render(ROOT / "tools/artpipe/impostor_scene.py", dest, None)
            bounds = json.loads((dest / "impostor.json").read_text())
            self.assertAlmostEqual(bounds["bounding_sphere"]["radius"], math.sqrt(3) * .1, places=5)

    check_in_blender(AtlasChecks)

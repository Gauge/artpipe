"""Check directional sprite camera and light placement in Blender."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks


class DirspriteStudioTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import bpy
    from mathutils import Vector
    import numpy as np

    import dirsprite_studio as studio

    class StudioChecks(unittest.TestCase):
        def test_view_is_aligned_at_ordinary_and_pole_angles(self):
            for tilt, angle, expected in [(0, 0, [0, -1, 0]), (0, 90, [1, 0, 0]), (90, 42, [0, 0, 1]),
                                          (-90, 118, [0, 0, -1]), (30, 0, [0, -3**.5/2, .5])]:
                with self.subTest(tilt=tilt, angle=angle):
                    eye, rotation = studio.view(tilt, angle)
                    np.testing.assert_allclose(eye, expected, atol=1e-6)
                    np.testing.assert_allclose(rotation @ Vector((0, 0, -1)), -eye, atol=1e-6)

        def test_studio_uses_explicit_render_settings_and_scaled_lights(self):
            root = Path(sys.argv[-1])
            source = root / "asset.glb"
            bpy.ops.object.select_all(action="SELECT")
            bpy.ops.object.delete(use_global=True)
            bpy.ops.mesh.primitive_cube_add(size=2)
            bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
            objects, meshes = studio.setup({"input": str(source), "size": [24, 16], "fps": 18,
                                            "samples": 7, "threads": 1, "denoise": False})
            self.assertEqual([o.type for o in objects], ["MESH"])
            self.assertEqual(meshes, objects)
            render = studio.scene.render
            self.assertEqual((render.resolution_x, render.resolution_y, render.fps, render.fps_base), (24, 16, 18, 1.))
            self.assertEqual((render.image_settings.file_format, render.image_settings.color_mode,
                              render.image_settings.color_depth), ("PNG", "RGBA", "8"))
            self.assertEqual((render.threads_mode, render.threads, render.film_transparent), ("FIXED", 1, True))
            self.assertEqual((studio.scene.cycles.device, studio.scene.cycles.samples,
                              studio.scene.cycles.use_denoising), ("CPU", 7, False))
            studio.lights(Vector((1, 2, 3)), 2.)
            lights = {lamp.name: lamp for lamp in studio.scene.objects if lamp.type == "LIGHT"}
            self.assertEqual({name: lamp.data.energy for name, lamp in lights.items()},
                             {"Warm key": 580., "Cool fill": 192., "Edge": 660.})
            np.testing.assert_allclose(lights["Warm key"].location, [-2.4, -3, 9], atol=1e-6)
            self.assertEqual(lights["Edge"].data.size, 3.)
            with self.assertRaisesRegex(ValueError, "threads must be a positive integer"):
                studio.setup({"input": str(source), "size": 16, "fps": 18, "threads": 0})

    check_in_blender(StudioChecks)

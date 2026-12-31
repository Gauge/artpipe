"""Check the cropped camera move for a tiny diorama preview."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, intercept_render, run_checks

ROOT = Path(__file__).resolve().parents[2]


class DioramaSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import json
    import math

    import bpy

    class DioramaChecks(unittest.TestCase):
        def test_source_fov_crop_and_frame_endpoints(self):
            dest = Path(sys.argv[-1])
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.context.scene.world = bpy.data.worlds.new("Studio")
            bpy.ops.object.camera_add(location=(0, 0, 3))
            bpy.ops.export_scene.gltf(filepath=str(dest / "scene.glb"), export_format="GLB", export_cameras=True)
            (dest / "scene.json").write_text(json.dumps({
                "preview": {"threads": 1, "crop": .8, "travel_x": 1.5, "frames": 3},
                "camera": {"yfov": math.pi/3}, "layers": [{}, {}], "source_pixels": [24, 16],
            }))
            frames = []

            def render(*, write_still):
                scene = bpy.context.scene
                values = scene.render
                self.assertTrue(write_still)
                self.assertEqual(scene.camera.data.sensor_fit, "VERTICAL")
                self.assertEqual((values.resolution_x, values.resolution_y, values.resolution_percentage), (24, 16, 100))
                self.assertEqual((scene.cycles.device, scene.cycles.samples, scene.cycles.max_bounces,
                                  scene.cycles.transparent_max_bounces), ("CPU", 4, 1, 3))
                self.assertEqual((values.threads_mode, values.threads, values.film_transparent), ("FIXED", 1, True))
                self.assertEqual((values.image_settings.file_format, values.image_settings.color_mode,
                                  values.image_settings.color_depth), ("PNG", "RGBA", "8"))
                frames.append((Path(values.filepath).relative_to(dest).as_posix(), scene.camera.location.x,
                               scene.camera.data.lens / scene.camera.data.sensor_height))

            intercept_render(ROOT / "tools/artpipe/diorama_scene.py", dest, render)
            self.assertEqual([frame[:2] for frame in frames],
                             [("reference.png", 0.), ("frames/0000.png", -.75),
                              ("frames/0001.png", 0.), ("frames/0002.png", .75)])
            for i, (_, _, lens_ratio) in enumerate(frames):
                self.assertAlmostEqual(lens_ratio, (math.sqrt(3) / 2) / (.8 if i else 1.), places=5)

    check_in_blender(DioramaChecks)

"""Check showcase layout placement and orbit framing in a tiny Blender scene."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, intercept_render, run_checks

ROOT = Path(__file__).resolve().parents[2]


class ShowcaseOrbitTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import json
    import math

    import bpy
    import numpy as np

    class OrbitChecks(unittest.TestCase):
        def test_layout_converts_gltf_axes_and_fits_all_parts(self):
            dest = Path(sys.argv[-1])
            source = dest / "cube.glb"
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=2)
            bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
            spec = dest / "orbit.json"
            output = dest / "images"
            combined = dest / "layout.glb"
            spec.write_text(json.dumps({"size": 24, "samples": 2, "background": [.1, .2, .3], "jobs": [{
                "layout": [{"model": str(source), "at": [1, 2, 3], "turn": 90},
                           {"model": str(source), "at": [-1, 2, 3]}],
                "out": str(output), "export": str(combined), "prefix": "angle-",
                "lens": 35, "margin": 1.25, "elevation": 0, "yaws": [0, -90],
            }]}))
            views = []

            def render(*, write_still):
                sc = bpy.context.scene
                self.assertTrue(write_still)
                self.assertEqual((sc.render.resolution_x, sc.render.resolution_y, sc.cycles.samples), (24, 24, 2))
                self.assertEqual(sc.camera.data.lens, 35.)
                np.testing.assert_allclose(sc.world.color, [.1, .2, .3], atol=1e-6)
                pivots = [obj for obj in sc.objects if obj.name.startswith("place")]
                self.assertEqual([tuple(obj.location) for obj in pivots], [(1., -3., 2.), (-1., -3., 2.)])
                self.assertAlmostEqual(pivots[0].rotation_euler.z, math.pi/2, places=6)
                distance = math.sqrt(6) * 1.25 / math.sin(sc.camera.data.angle / 2)
                self.assertAlmostEqual(sc.camera.data.clip_start, .01 * distance, places=6)
                views.append((Path(sc.render.filepath).name, tuple(sc.camera.location), distance))

            intercept_render(ROOT / "tools/dev/showcase/orbitview.py", spec, render)
            self.assertEqual([v[0] for v in views], ["angle-000.png", "angle-270.png"])
            for (_, location, dist), direction in zip(views, [(0, -1, 0), (-1, 0, 0)]):
                np.testing.assert_allclose(location, np.array([0., -3., 2.]) + dist * np.array(direction), atol=2e-5)
            info = json.loads((output / "angle-info.json").read_text())
            self.assertEqual((info["model"], info["meshes"]), (str(combined), 2))
            np.testing.assert_allclose(info["center"], [0, -3, 2], atol=1e-6)
            np.testing.assert_allclose(info["size"], [4, 2, 2], atol=1e-6)
            self.assertGreater(combined.stat().st_size, 20)

    check_in_blender(OrbitChecks)

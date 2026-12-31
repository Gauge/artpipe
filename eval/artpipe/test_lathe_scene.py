"""Test lathe caps, scaled dimensions and editable material settings."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks

ROOT = Path(__file__).resolve().parents[2]


class LatheSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import json
    import runpy

    import bpy
    import numpy as np

    class LatheChecks(unittest.TestCase):
        def test_part_frames_preserve_local_geometry_and_ring_offsets(self):
            dest = Path(sys.argv[-1])
            rows = [
                dict(type="lathe", name="Spindle", profile=[[0, .04], [.6, .12]], axis=[2, 0, 0]),
                dict(type="band", name="Bead", r=.11, h=.02, z=.3, axis=[0, -1, 1]),
                dict(type="tube", name="Pin", points=[[0, 0, 0], [0, 0, .5]], radius=.02, axis=[0, 0, -1]),
                dict(type="bosses", name="Cap", z=.3, r=.12, count=3, size=.02, axis=[0, 1, 0]),
            ]
            for part in rows:
                part["at"] = [.15, -.1, .35]
            (dest / "lathe.json").write_text(json.dumps({"height": 2., "parts": rows}))
            runpy.run_path(str(ROOT / "tools/artpipe/lathe_scene.py"))
            bpy.context.view_layer.update()
            for part in rows:
                obj = bpy.data.objects[part["name"]]
                axis = np.asarray(part["axis"]) / np.linalg.norm(part["axis"])
                np.testing.assert_allclose(np.array(obj.matrix_world)[:3, 2], axis, atol=1e-6)
                offset = np.asarray(obj.location) - 2 * np.asarray(part["at"])
                self.assertAlmostEqual(offset @ axis, 0., places=5)
                self.assertAlmostEqual(np.linalg.norm(offset), .24 if part["type"] == "bosses" else 0., places=5)

        def test_profile_band_and_bent_tube_export_at_requested_height(self):
            dest = Path(sys.argv[-1])
            (dest / "lathe.json").write_text(json.dumps({
                "height": 2, "sides": 12,
                "materials": {"body": {"name": "Enamel", "color": "#408000", "metallic": .5,
                                       "roughness": .125, "emission": .25}},
                "parts": [
                    {"type": "lathe", "name": "Vessel", "profile": [[0, .5], [1, .5]], "sides": 8},
                    {"type": "band", "name": "Rim", "z": .5, "r": .75, "h": .1, "sides": 8, "smooth": False},
                    {"type": "tube", "name": "Handle", "points": [[0, 0, 0], [0, 1, 0], [1, 1, 0]],
                     "radius": .125, "material": "body"},
                ],
            }))
            runpy.run_path(str(ROOT / "tools/artpipe/lathe_scene.py"))
            vessel = bpy.data.objects["Vessel"]
            self.assertEqual(len(vessel.data.vertices), 16)
            self.assertEqual([len(poly.vertices) for poly in vessel.data.polygons], [4] * 8 + [8, 8])
            self.assertEqual([poly.use_smooth for poly in vessel.data.polygons], [True] * 8 + [False, False])
            points = np.array([tuple(v.co) for v in vessel.data.vertices])
            np.testing.assert_allclose(points.min(axis=0), [-1., -1., 0.])
            np.testing.assert_allclose(points.max(axis=0), [1., 1., 2.])
            band = bpy.data.objects["Rim"]
            self.assertEqual((len(band.data.vertices), len(band.data.polygons)), (40, 34))
            self.assertFalse(any(poly.use_smooth for poly in band.data.polygons))
            handle = bpy.data.objects["Handle"]
            self.assertEqual((len(handle.data.vertices), len(handle.data.polygons)), (3*158, 2*158+2))
            material = vessel.data.materials[0]
            self.assertEqual(material, handle.data.materials[0])
            self.assertEqual(material.name, "Enamel")
            shader = material.node_tree.nodes["Principled BSDF"].inputs
            for name, expected in (("Metallic", .5), ("Roughness", .125), ("Emission Strength", .25)):
                self.assertEqual(shader[name].default_value, expected)
            np.testing.assert_allclose(tuple(shader["Base Color"].default_value), [.05126946, .2158605, 0, 1], atol=1e-6)
            self.assertGreater((dest / "prop.blend").stat().st_size, 100)
            self.assertGreater((dest / "prop.glb").stat().st_size, 100)

    check_in_blender(LatheChecks)

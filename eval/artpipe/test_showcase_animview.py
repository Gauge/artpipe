"""Check toon material and expression framing through the showcase review scene."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, intercept_render, run_checks

ROOT = Path(__file__).resolve().parents[2]


class ShowcaseAnimTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import json

    import bpy
    import numpy as np

    class ReviewChecks(unittest.TestCase):
        def test_toon_material_expression_and_yaws_frame_the_deformed_geometry(self):
            dest = Path(sys.argv[-1])
            source = dest / "cube.glb"
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=2)
            box = bpy.context.object
            material = bpy.data.materials.new("Clay")
            box.data.materials.append(material)
            box.shape_key_add(name="Basis")
            morph = box.shape_key_add(name="Lift")
            for vertex in morph.data:
                if vertex.co.z > 0:
                    vertex.co.z += 2
            bpy.ops.export_scene.gltf(filepath=str(source), export_format="GLB")
            maps = {}
            for role in ("base", "shade", "face_shadow", "rim_mask", "rim_color", "specular_mask"):
                tex = bpy.data.images.new(role, 2, 2)
                tex.pixels[:] = [.5, .25, .125, 1.] * 4
                maps[role] = role + ".png"
                tex.filepath_raw = str(dest / maps[role])
                tex.file_format = "PNG"
                tex.save()
                bpy.data.images.remove(tex)
            (dest / "look.json").write_text(json.dumps({
                "materials": {"Clay": {"controls": {},
                                       "parameters": {"extensions": {"VRMC_materials_mtoon": {}}}, "maps": maps}},
                "expressions": {"raised": {"morphs": {"Lift": .5}}}, "atlases": {},
            }))
            spec = dest / "view.json"
            spec.write_text(json.dumps({
                "model": str(source), "look": str(dest), "out": str(dest / "frames"),
                "charlook_scene": str(ROOT / "tools/artpipe/capabilities/charlook/scene.py"),
                "target": "Clay", "expression": "raised", "outline": False, "margin": 1.25,
                "size": 24, "samples": 3, "transparent": True, "yaws": [0, 90], "prefix": "view-",
            }))
            views = []

            def render(*, write_still):
                self.assertTrue(write_still)
                sc = bpy.context.scene
                self.assertEqual((sc.render.fps, sc.render.resolution_x, sc.cycles.samples), (30, 24, 3))
                self.assertTrue(sc.render.film_transparent)
                self.assertEqual(sc.camera.data.ortho_scale, 3.75)
                self.assertEqual(sc.camera.data.type, "ORTHO")
                mesh, = [o for o in sc.objects if o.type == "MESH"]
                self.assertAlmostEqual(mesh.data.shape_keys.key_blocks["Lift"].value, .5)
                tree = mesh.data.materials[0].node_tree
                self.assertEqual(tree.get_output_node("ALL").inputs["Surface"].links[0].from_node.type, "EMISSION")
                views.append((Path(sc.render.filepath).name, tuple(sc.camera.location)))

            intercept_render(ROOT / "tools/dev/showcase/animview.py", spec, render)
            self.assertEqual([name for name, _ in views], ["view-raised-000.png", "view-raised-090.png"])
            np.testing.assert_allclose([pos for _, pos in views], [[0, -11.25, .5], [11.25, 0, .5]], atol=1e-6)
            self.assertEqual(json.loads((dest / "frames/view-info.json").read_text()),
                             {"center": [0., 0., .5], "ortho": 3.75, "frames": 1, "fps": 30})

    check_in_blender(ReviewChecks)

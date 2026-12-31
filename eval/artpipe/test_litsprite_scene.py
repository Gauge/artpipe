"""Verify tangent-map wiring and directional previews on a tiny sprite quad."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, intercept_render, run_checks

ROOT = Path(__file__).resolve().parents[2]


class LitspriteSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import json

    import bpy
    from mathutils import Vector
    import numpy as np

    class SpriteChecks(unittest.TestCase):
        def test_directx_normal_flip_and_rectangular_preview(self):
            dest = Path(sys.argv[-1])
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.context.scene.world = bpy.data.worlds.new("Studio")
            maps = {}
            for role in ("albedo", "roughness", "normal"):
                image = bpy.data.images.new(role, 2, 2)
                maps[role] = f"{role}.png"
                image.filepath_raw = str(dest / maps[role])
                image.file_format = "PNG"
                image.save()
                bpy.data.images.remove(image)
            (dest / "litsprite.json").write_text(json.dumps({
                "frames": [{"maps": maps}], "size": [24, 12], "preview_threads": 1,
                "settings": {"quantize": True, "convention": "directx"},
            }))
            rendered = []

            def render(*, write_still):
                self.assertTrue(write_still)
                sc = bpy.context.scene
                self.assertEqual((sc.render.resolution_x, sc.render.resolution_y, sc.render.threads), (24, 12, 1))
                self.assertEqual((sc.cycles.device, sc.cycles.samples, sc.cycles.use_denoising), ("CPU", 64, False))
                self.assertEqual((sc.camera.data.type, sc.camera.data.ortho_scale), ("ORTHO", 2.))
                quad, = [o for o in sc.objects if o.type == "MESH"]
                self.assertEqual(tuple(quad.scale), (1., .5, 1.))
                tree = quad.data.materials[0].node_tree
                bsdf = tree.nodes["Principled BSDF"]
                normal = bsdf.inputs["Normal"].links[0].from_node
                self.assertEqual((normal.type, normal.space), ("NORMAL_MAP", "TANGENT"))
                convert = normal.inputs["Color"].links[0].from_node
                self.assertEqual(convert.operation, "MULTIPLY_ADD")
                self.assertEqual(tuple(convert.inputs[1].default_value), (1., -1., 1.))
                self.assertEqual(tuple(convert.inputs[2].default_value), (0., 1., 0.))
                textures = {Path(node.image.filepath).stem: node for node in tree.nodes if node.type == "TEX_IMAGE"}
                self.assertEqual({role: (node.interpolation, node.image.colorspace_settings.name)
                                  for role, node in textures.items()},
                                 {"albedo": ("Closest", "sRGB"), "normal": ("Closest", "Non-Color"),
                                  "roughness": ("Closest", "Non-Color")})
                self.assertEqual(bsdf.inputs["Alpha"].links[0].from_socket.name, "Alpha")
                sun, = [o for o in sc.objects if o.type == "LIGHT"]
                self.assertEqual(sun.data.energy, 3.)
                direction = sun.rotation_euler.to_quaternion() @ Vector((0, 0, 1))
                rendered.append((Path(sc.render.filepath).name, tuple(direction)))

            intercept_render(ROOT / "tools/artpipe/litsprite_scene.py", dest, render)
            self.assertEqual([name for name, _ in rendered], ["light-left.png", "light-right.png"])
            np.testing.assert_allclose([direction for _, direction in rendered],
                                       [tuple(Vector((x, .35, .55)).normalized()) for x in (-1, 1)], atol=1e-6)

    check_in_blender(SpriteChecks)

"""Verify preview shader links, toon parameters and key-light directions."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks


class CharlookSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import bpy
    import math
    from mathutils import Vector
    import numpy as np
    from unittest.mock import patch

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
    from capabilities.charlook import scene

    class ShaderChecks(unittest.TestCase):
        def material(self):
            mat = bpy.data.materials.new("Preview")
            mat.use_nodes = True
            return mat

        def test_light_from_view_angles_and_default(self):
            for view, expected in [
                ({}, np.array([-.6, -.68, .45]) / math.sqrt(.6**2 + .68**2 + .45**2)),
                ({"light": [0, 30]}, [0, -math.sqrt(3)/2, .5]),
                ({"light": [90, 30]}, [math.sqrt(3)/2, 0, .5]),
                ({"light": [-90, -30]}, [-math.sqrt(3)/2, 0, -.5]),
            ]:
                np.testing.assert_allclose(tuple(scene.light_vector(view)), expected, atol=1e-7)

        def test_load_color_and_linear_mask_from_disk(self):
            dest = Path(sys.argv[-1])
            for filename, mask, color_space in [
                ("color.png", False, "sRGB"), ("mask.png", True, "Non-Color"),
            ]:
                source = bpy.data.images.new(filename, 2, 3)
                path = dest / filename
                source.filepath_raw = str(path)
                source.file_format = "PNG"
                source.save()
                bpy.data.images.remove(source)
                texture = scene.image(path, mask)
                self.assertEqual(tuple(texture.size), (2, 3))
                self.assertEqual(texture.colorspace_settings.name, color_space)
                self.assertEqual(scene.image(path, mask), texture)

        def test_ink_and_drawing_connect_mask_emission_and_transparency(self):
            mat = self.material()
            scene.ink(mat, (.125, .25, .5))
            tree = mat.node_tree
            self.assertEqual(sorted(n.type for n in tree.nodes),
                             ["BSDF_TRANSPARENT", "EMISSION", "MIX_SHADER", "NEW_GEOMETRY", "OUTPUT_MATERIAL"])
            mix = tree.get_output_node("ALL").inputs["Surface"].links[0].from_node
            self.assertEqual(mix.inputs[0].links[0].from_socket.name, "Backfacing")
            self.assertEqual(tuple(mix.inputs[1].links[0].from_node.inputs[0].default_value), (.125, .25, .5, 1))
            self.assertEqual(mix.inputs[2].links[0].from_node.type, "BSDF_TRANSPARENT")

            tex = bpy.data.images.new("Decal", 2, 2, alpha=True)
            with patch.object(scene, "image", return_value=tex) as load:
                scene.drawing(mat, Path("decal.png"))
            load.assert_called_once_with(Path("decal.png"))
            mix = tree.get_output_node("ALL").inputs["Surface"].links[0].from_node
            self.assertEqual(mix.inputs[0].links[0].from_socket.name, "Alpha")
            self.assertEqual(mix.inputs[1].links[0].from_node.type, "BSDF_TRANSPARENT")
            painted = mix.inputs[2].links[0].from_node
            self.assertEqual(painted.inputs[0].links[0].from_socket.name, "Color")
            texture = painted.inputs[0].links[0].from_node
            self.assertEqual(texture.extension, "EXTEND")
            self.assertEqual(texture.image, tex)

        def test_toon_graph_uses_threshold_channel_rim_and_specular(self):
            mat = self.material()
            maps = ["base", "shade", "rim_mask", "rim_color", "specular_mask",
                    "face_shadow", "threshold_map", "shading_shift", "matcap"]
            textures = {key: bpy.data.images.new(key, 2, 2) for key in maps}

            def image(path, mask=False):
                source = textures[path.stem]
                source.colorspace_settings.name = "Non-Color" if mask else "sRGB"
                return source

            record = {"controls": {"specular": .5, "ramp_softness": .25, "shadow_strength": .75},
                      "parameters": {"extensions": {"VRMC_materials_mtoon": {
                          "shadingShiftFactor": .125, "shadingShiftTexture": {"scale": .25},
                      }}}, "maps": {key: f"{key}.png" for key in maps}}
            for x, channel in [(1, "Red"), (-1, "Green"), (0, "Red")]:
                with self.subTest(x=x), patch.object(scene, "image", side_effect=image):
                    scene.toon(mat, Path("maps"), record, Vector((x, -1, 0)), threshold=True)
                    tree = mat.node_tree
                    self.assertEqual({n.image.name for n in tree.nodes if n.type == "TEX_IMAGE"},
                                     set(maps) - {"face_shadow"})
                    self.assertEqual({im.name for im in textures.values()
                                      if im.colorspace_settings.name == "Non-Color"},
                                     {"threshold_map", "shading_shift", "specular_mask"})
                    math_nodes = [n for n in tree.nodes if n.type == "MATH"]
                    threshold = next(n for n in math_nodes if n.inputs[0].is_linked
                                     and n.inputs[0].links[0].from_node.type == "SEPARATE_COLOR")
                    self.assertEqual(threshold.inputs[0].links[0].from_socket.name, channel)
                    self.assertAlmostEqual(threshold.inputs[1].default_value, .25 if x else 0)
                    outgoing = tree.links
                    threshold_scale = next(link.to_node for link in outgoing if link.from_node == threshold)
                    self.assertEqual(threshold_scale.operation, "MULTIPLY")
                    self.assertEqual(threshold_scale.inputs[1].default_value, 2)
                    ramp = next(n for n in math_nodes if n.operation == "ADD" and n.inputs[1].is_linked)
                    self.assertTrue(ramp.use_clamp)
                    self.assertAlmostEqual(ramp.inputs[0].default_value, .5)
                    diffuse_scale = ramp.inputs[1].links[0].from_node
                    self.assertAlmostEqual(diffuse_scale.inputs[1].default_value, 2.)
                    shift_factor = diffuse_scale.inputs[0].links[0].from_node
                    self.assertEqual(shift_factor.inputs[1].default_value, .125)
                    edge = next(n.inputs[0].links[0].from_node for n in math_nodes
                                if n.operation == "POWER" and n.inputs[1].default_value == 4)
                    self.assertTrue(edge.use_clamp)
                    self.assertEqual(edge.inputs[0].default_value, 1.)
                    transform = next(n for n in tree.nodes if n.type == "VECT_TRANSFORM")
                    self.assertEqual(transform.convert_to, "CAMERA")
                    uv = next(n for n in tree.nodes if n.type == "TEX_IMAGE" and n.image == textures["matcap"])
                    self.assertEqual(uv.extension, "EXTEND")
                    self.assertEqual(tuple(uv.inputs[0].links[0].from_node.inputs[1].default_value), (.5, .5, 0.))
                    self.assertEqual(sorted(n.inputs[1].default_value for n in math_nodes if n.operation == "POWER"),
                                     [4, 48])
                    shine = next(n for n in math_nodes if n.inputs[0].is_linked
                                 and getattr(n.inputs[0].links[0].from_node, "image", None) == textures["specular_mask"])
                    self.assertAlmostEqual(shine.inputs[1].default_value, .14)
                    self.assertEqual(tree.get_output_node("ALL").inputs["Surface"].links[0].from_node.type, "EMISSION")

            record["maps"].pop("shading_shift")
            record["maps"].pop("matcap")
            record["controls"].pop("ramp_softness")
            with patch.object(scene, "image", side_effect=image):
                scene.toon(mat, Path("maps"), record, Vector((0, -1, 0)))
            self.assertEqual({n.image.name for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"},
                             set(maps) - {"shading_shift", "matcap", "threshold_map"})
            tree = mat.node_tree
            ramp = next(n for n in tree.nodes if n.type == "MATH" and n.operation == "ADD" and n.use_clamp)
            self.assertAlmostEqual(ramp.inputs[1].links[0].from_node.inputs[1].default_value, .5)
            self.assertEqual(textures["face_shadow"].colorspace_settings.name, "Non-Color")

        def test_outline_displaces_only_selected_faces_by_uv_mask(self):
            from mathutils import Matrix

            bpy.ops.wm.read_factory_settings(use_empty=True)
            mesh = bpy.data.meshes.new("Panel")
            mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)],
                             [], [(0, 1, 2), (1, 3, 2)])
            main = bpy.data.materials.new("Edge")
            other = bpy.data.materials.new("Unchanged")
            mesh.materials.append(main)
            mesh.materials.append(other)
            mesh.polygons[1].material_index = 1
            layer = mesh.uv_layers.new()
            for loop, uv in zip(layer.data, [(0, 0), (.75, 0), (0, .75), (0, 0), (0, 0), (0, 0)]):
                loop.uv = uv
            obj = bpy.data.objects.new("Panel", mesh)
            bpy.context.scene.collection.objects.link(obj)
            obj.matrix_world = Matrix.Translation((1, 2, 3))
            bpy.context.view_layer.update()
            source = bpy.data.images.new("Mask", 2, 2, float_buffer=True)
            source.pixels[:] = [.25, 0, 0, 1, .5, 0, 0, 1, .75, 0, 0, 1, 1, 0, 0, 1]
            record = {"controls": {"outline_width": .5}, "maps": {"outline_mask": "outline.png"},
                      "parameters": {"extensions": {"VRMC_materials_mtoon": {"outlineColorFactor": [.25, .5, .75]}}}}
            with patch.object(scene, "image", return_value=source) as load:
                shells = list(scene.outline(bpy.context.scene, obj, Path("maps"), {"Edge": record}))
            load.assert_called_once_with(Path("maps/outline.png"), True)
            self.assertEqual(len(shells), 1)
            shell = shells[0]
            self.assertEqual(shell.name, "Review outline")
            self.assertEqual([tuple(p.vertices) for p in shell.data.polygons], [(0, 1, 2)])
            np.testing.assert_allclose([tuple(v.co) for v in shell.data.vertices],
                                       [(1, 2, 3.125), (2, 2, 3.25), (1, 3, 3.375)])
            tree = shell.data.materials[0].node_tree
            mix = tree.get_output_node("ALL").inputs["Surface"].links[0].from_node
            self.assertEqual(mix.inputs[1].links[0].from_node.type, "BSDF_TRANSPARENT")
            self.assertEqual(tuple(mix.inputs[2].links[0].from_node.inputs[0].default_value), (.25, .5, .75, 1))
            record["controls"].clear()
            self.assertEqual(list(scene.outline(bpy.context.scene, obj, Path("maps"), {"Edge": record})), [])

        def test_preview_frames_visible_target_and_writes_ordered_views(self):
            import json
            from types import SimpleNamespace

            dest = Path(sys.argv[-1])
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add(size=2, location=(2, 1, 4))
            material = self.material()
            material.name = "FrameTarget"
            bpy.context.object.data.materials.append(material)
            empty = bpy.data.objects.new("Locator", None)
            bpy.context.scene.collection.objects.link(empty)
            bpy.ops.export_scene.gltf(filepath=str(dest / "look.glb"), export_format="GLB")
            (dest / "look.json").write_text(json.dumps({
                "materials": {}, "hulls": {}, "expressions": {}, "atlases": {},
            }))
            settings = {"target": "FrameTarget", "seed": 2**31 + 17, "size": 64,
                        "views": [{"yaw": 0}, {"yaw": 90}]}
            (dest / "preview.json").write_text(json.dumps(settings))
            frames = []

            def render(*, write_still):
                self.assertTrue(write_still)
                current = bpy.context.scene
                self.assertEqual((current.render.resolution_x, current.render.resolution_y), (64, 64))
                self.assertEqual(current.render.resolution_percentage, 100)
                self.assertEqual(current.cycles.seed, 17)
                self.assertEqual(current.cycles.device, "CPU")
                self.assertEqual(current.camera.data.type, "ORTHO")
                self.assertAlmostEqual(current.camera.data.ortho_scale, 3.16, places=5)
                self.assertAlmostEqual(current.camera.data.clip_start, .0316, places=5)
                self.assertAlmostEqual(current.camera.data.clip_end, 63.2, places=4)
                self.assertEqual(current.cycles.max_bounces, 1)
                self.assertTrue(current.cycles.use_denoising)
                self.assertEqual(current.cycles.transparent_max_bounces, 16)
                self.assertAlmostEqual(current.world.color[2], .235)
                self.assertIn(current.camera.name, current.objects)
                self.assertEqual(sum(obj.type == "MESH" for obj in current.objects), 1)
                frames.append((current.render.filepath, tuple(current.camera.location)))

            seam = SimpleNamespace(context=bpy.context, data=bpy.data,
                                   ops=SimpleNamespace(wm=bpy.ops.wm, import_scene=bpy.ops.import_scene,
                                                       render=SimpleNamespace(render=render)))
            with patch.object(scene, "bpy", seam):
                scene.main(dest)
                settings["target"] = "Missing"
                (dest / "preview.json").write_text(json.dumps(settings))
                with self.assertRaisesRegex(ValueError, "target has no visible faces"):
                    scene.main(dest)
            self.assertEqual([path for path, _ in frames], [str(dest / "view0.png"), str(dest / "view1.png")])
            np.testing.assert_allclose([position for _, position in frames],
                                       [(2, -8.48, 4), (11.48, 1, 4)], atol=1e-5)

    check_in_blender(ShaderChecks)

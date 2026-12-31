"""Headless sprite scene adapter contracts with an in-memory Blender facade."""
import importlib.util
from math import radians
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch, sentinel

ROOT = Path(__file__).resolve().parents[2]


class Vector(tuple):
    def __sub__(self, other):
        return Vector(value - delta for value, delta in zip(self, other))

    def __neg__(self):
        return Vector(-value for value in self)

    def to_track_quat(self, track, up):
        return SimpleNamespace(to_euler=lambda: (tuple(self), track, up))


class LitSceneContracts(unittest.TestCase):
    def setUp(self):
        self.bpy = ModuleType("bpy")
        mathutils = ModuleType("mathutils")
        mathutils.Vector = Vector
        spec = importlib.util.spec_from_file_location("fixture_litscene", ROOT / "tools/artpipe/capabilities/litscene/scene.py")
        self.scene = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"bpy": self.bpy, "mathutils": mathutils}):
            spec.loader.exec_module(self.scene)

    def test_setup_applies_camera_axis_transform_and_exact_cycles_settings(self):
        scene = SimpleNamespace(render=SimpleNamespace(image_settings=SimpleNamespace()), cycles=SimpleNamespace(),
                                world=SimpleNamespace(), view_settings=SimpleNamespace())
        context = SimpleNamespace(scene=scene)
        self.bpy.context = context
        camera = SimpleNamespace(data=SimpleNamespace())
        light = SimpleNamespace(data=SimpleNamespace())

        def camera_add(*, location):
            context.object = camera
            camera.location = location

        def light_add(*, type, location):
            self.assertEqual(type, "SUN")
            context.object = light
            light.location = location

        bpy_objects = Mock(camera_add=Mock(side_effect=camera_add), light_add=Mock(side_effect=light_add))
        self.bpy.ops = SimpleNamespace(object=bpy_objects)
        settings = {"samples": 17, "seed": 2**30 + 7, "size": [40, 100], "ambient": .35, "span": 7.,
                    "camera": [2., 3., 5.], "target": [8., 9., 10.], "light": [6., 7., 8.], "energy": 2.4}
        self.assertIs(self.scene.setup(settings), scene)
        bpy_objects.select_all.assert_called_once_with(action="SELECT")
        bpy_objects.delete.assert_called_once_with(use_global=True)
        self.assertEqual(vars(scene.cycles), {"device": "CPU", "samples": 17, "seed": 7,
                                              "transparent_max_bounces": 32, "use_denoising": False, "max_bounces": 2})
        self.assertEqual(vars(scene.render), {
            "image_settings": SimpleNamespace(file_format="PNG", color_mode="RGBA"),
            "engine": "CYCLES", "threads_mode": "FIXED", "threads": 8,
            "resolution_percentage": 100, "resolution_x": 40, "resolution_y": 100, "film_transparent": True,
        })
        self.assertEqual((scene.view_settings.view_transform, vars(scene.world)),
                         ("Standard", {"use_nodes": False, "color": [.35, .35, .35]}))
        self.assertIs(scene.camera, camera)
        self.assertEqual((vars(camera.data), camera.location, camera.rotation_euler),
                         ({"type": "ORTHO", "ortho_scale": 17.5}, (2., -5., 3.), ((6., -5., 6.), "-Z", "Y")))
        self.assertEqual((light.data.energy, light.location, light.rotation_euler),
                         (2.4, (6., -8., 7.), ((-6., 8., -7.), "-Z", "Y")))
        self.scene.setup(dict(settings, size=[100, 40]))
        self.assertEqual(camera.data.ortho_scale, 7.)

    def test_material_graph_wires_cutout_and_normal_sockets_without_changing_data_space(self):
        def make(name):
            shader = SimpleNamespace(inputs={"Base Color": sentinel.base, "Alpha": sentinel.alpha, "Normal": sentinel.normal})
            base = SimpleNamespace(outputs={"Color": sentinel.texture_color, "Alpha": sentinel.texture_alpha})
            mask = SimpleNamespace(inputs=[sentinel.mask_input, SimpleNamespace()], outputs=[sentinel.mask_output])
            normal = SimpleNamespace(outputs={"Color": sentinel.normal_color})
            transform = SimpleNamespace(inputs={"Color": sentinel.normal_input}, outputs={"Normal": sentinel.normal_output})
            nodes = Mock()
            nodes.get.side_effect = {"Principled BSDF": shader}.__getitem__
            nodes.new.side_effect = [base, mask, normal, transform] if name == "sprite" else [base]
            tree = SimpleNamespace(nodes=nodes, links=Mock())
            return SimpleNamespace(node_tree=tree), (base, mask, normal)

        cutout, (base, mask, normal) = make("sprite")
        blend, _ = make("other")
        image = SimpleNamespace(colorspace_settings=SimpleNamespace())
        self.bpy.data = SimpleNamespace(materials=Mock(new=Mock(side_effect=[cutout, blend])),
                                       images=Mock(load=Mock(side_effect=[sentinel.texture, image, sentinel.texture])))
        self.assertIs(self.scene.material(Path("sprite.png"), cutoff=1., normal=Path("normal.png")), cutout)
        self.assertTrue(cutout.use_nodes)
        self.assertEqual((base.image, base.extension, normal.image, normal.extension, image.colorspace_settings.name),
                         (sentinel.texture, "EXTEND", image, "EXTEND", "Non-Color"))
        self.assertEqual((mask.operation, mask.inputs[1].default_value), ("GREATER_THAN", .99999))
        self.assertEqual([call.args for call in cutout.node_tree.nodes.new.call_args_list],
                         [("ShaderNodeTexImage",), ("ShaderNodeMath",), ("ShaderNodeTexImage",), ("ShaderNodeNormalMap",)])
        self.assertEqual([call.args for call in cutout.node_tree.links.new.call_args_list], [
            (sentinel.texture_color, sentinel.base), (sentinel.texture_alpha, sentinel.mask_input),
            (sentinel.mask_output, sentinel.alpha), (sentinel.normal_color, sentinel.normal_input),
            (sentinel.normal_output, sentinel.normal),
        ])
        self.assertIs(self.scene.material(Path("other.png")), blend)
        self.assertEqual(blend.surface_render_method, "BLENDED")
        self.assertEqual([call.args for call in blend.node_tree.links.new.call_args_list],
                         [(sentinel.texture_color, sentinel.base), (sentinel.texture_alpha, sentinel.alpha)])

    def test_quad_builds_vertex_order_backed_by_matching_uvs(self):
        loops = [SimpleNamespace() for _ in range(4)]
        mesh = Mock(uv_layers=Mock(new=Mock(return_value=SimpleNamespace(data=loops))), materials=[])
        objects = Mock(new=Mock(return_value=sentinel.quad))
        linked = Mock()
        self.bpy.data = SimpleNamespace(meshes=Mock(new=Mock(return_value=mesh)), objects=objects)
        self.bpy.context = SimpleNamespace(collection=SimpleNamespace(objects=linked))
        points = [(-3., -2., 0), (3., -2., 0), (3., 2., 0), (-3., 2., 0)]
        self.assertIs(self.scene.flat("ground", [6., 4.], sentinel.paint), sentinel.quad)
        mesh.from_pydata.assert_called_once_with(points, [], [(0, 1, 2, 3)])
        self.assertEqual([loop.uv for loop in loops], [(0, 0), (1, 0), (1, 1), (0, 1)])
        self.assertEqual(mesh.materials, [sentinel.paint])
        objects.new.assert_called_once_with("ground", mesh)
        linked.link.assert_called_once_with(sentinel.quad)

    def test_preview_renders_before_and_after_disabling_only_shadow_visibility(self):
        folder = Path("scene")
        card = {"texture": "sprite.png", "normal": "normal.png", "left": 3., "bottom": 5., "width": 9.,
                "height": 13., "yaw": 45.}
        job = {"card": card, "cutoff": .125, "span": 4.}
        actor = SimpleNamespace(rotation_euler=SimpleNamespace(), visible_shadow=True)
        receipts = []

        def render(scene, path):
            receipts.append((scene, path, actor.visible_diffuse, actor.visible_glossy, actor.visible_shadow))

        with patch.object(self.scene, "setup", return_value=sentinel.scene), patch.object(self.scene, "flat") as flat, \
                patch.object(self.scene, "material", return_value=sentinel.material) as material, \
                patch.object(self.scene, "quad", return_value=actor) as quad, patch.object(self.scene, "render", render):
            self.scene.preview(folder, job)
        flat.assert_called_once_with("Ground", [16., 16.])
        material.assert_called_once_with(folder / "sprite.png", .125, folder / "normal.png")
        quad.assert_called_once_with("Sprite", [(3., 0, 5.), (12., 0, 5.), (12., 0, 18.), (3., 0, 18.)], sentinel.material)
        self.assertEqual(actor.rotation_euler.z, radians(45.))
        self.assertEqual(receipts, [(sentinel.scene, folder / "lit.png", False, False, True),
                                    (sentinel.scene, folder / "unshadowed.png", False, False, False)])

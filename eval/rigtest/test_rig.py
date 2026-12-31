import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from rig import Renderer, affine, pose, positioned, resolve_parents, sine_warp
from stack import Layer, Stack, load_stack


class LoaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write_json(self, name, data):
        (self.root / name).write_text(json.dumps(data))

    def save(self, name, mode, value, size=(6, 5)):
        Image.new(mode, size, value).save(self.root / name)

    def test_flatlit_passes_reconstruct_from_srgb_layers(self):
        self.save("source.png", "RGBA", (120, 70, 35, 255))
        self.save("composite.png", "RGBA", (120, 70, 35, 255))
        self.save("color.png", "RGBA", (200, 100, 50, 255))
        self.save("plate.shading.png", "RGB", (128, 128, 128))
        self.save("plate.highlight.png", "RGB", (20, 20, 10))
        self.save("plate.normal.png", "RGB", (128, 128, 255))
        self.save("plate.depth.png", "I;16", 49151)
        self.save("plate.mask.png", "L", 255)
        self.write_json("flatlit.json", {
            "schema": "artpipe.flatlit/1",
            "layers": [{"name": "plate", "files": {"albedo": "color.png"},
                        "blend": {"albedo": "normal", "shading": "multiply", "highlight": "add"}}],
            "light": {"key": {"direction": [0, 0, 1]}, "ambient": [0.3, 0.2, 0.1], "fit": {"r2": 0.25}},
        })
        self.write_json("parts.json", {"parts": [{
            "name": "plate", "role": "element", "pivot": {"x": 1, "y": 3, "source": "base"},
        }]})
        stack = load_stack(self.root, 0)
        layer = stack.layers[0]
        self.assertEqual(layer.pivot, (1, 3))
        self.assertAlmostEqual(layer.depth, 0.75, places=4)
        self.assertEqual(stack.ambient, [0.3, 0.2, 0.1])
        self.assertEqual(stack.light["direction"], [0, 0, 1])
        self.assertEqual(stack.light_fit["r2"], 0.25)
        np.testing.assert_allclose(layer.normal[0, 0], [0, 0, 1], atol=0.005)
        renderer = Renderer(stack)
        self.assertEqual(renderer.render()[0].tobytes(), stack.source.tobytes())
        self.assertEqual(renderer.render(preset="flat")[0].getpixel((4, 2)), (200, 100, 50, 255))
        self.save("plate.depth.png", "L", 75)
        with self.assertRaisesRegex(ValueError, "16-bit"):
            load_stack(self.root)

    def test_flatlit_shadow_order_uses_z_over_caster_position(self):
        for index, name in enumerate(("floor", "tree", "caster")):
            self.save(f"{name}.albedo.png", "RGBA", (200, 100, 50, 255))
            self.save(f"{name}.shading.png", "RGB", (255, 255, 255))
            self.save(f"{name}.highlight.png", "RGB", (0, 0, 0))
            self.save(f"{name}.normal.png", "RGB", (128, 128, 255))
            self.save(f"{name}.depth.png", "I;16", index * 10000)
            self.save(f"{name}.mask.png", "L", 255)
        self.save("cast.png", "RGBA", (30, 30, 30, 255))
        self.write_json("flatlit.json", {
            "schema": "artpipe.flatlit/1", "canvas": {"width": 6, "height": 5},
            "layers": [{"name": name, "z": z} for name, z in (("floor", 0), ("tree", 2), ("caster", 3))],
            "shadows": [{"name": "cast", "file": "cast.png", "caster": "caster", "z": 1}],
        })
        stack = load_stack(self.root, 0)
        self.assertEqual([layer.name for layer in stack.layers], ["floor", "cast", "tree", "caster"])
        self.assertEqual(stack.layers[1].caster, "caster")

    def test_cropped_parts_merge_with_layerset_draw_order(self):
        self.save("face.png", "RGBA", (100, 0, 0, 255), (2, 2))
        self.save("body.png", "RGBA", (0, 100, 0, 255), (3, 3))
        self.save("body.completed.png", "L", 255, (3, 3))
        self.write_json("layerset.json", {"canvas": {"width": 6, "height": 5}, "layers": [
            {"name": "face", "file": "face.png", "z": 1},
            {"name": "body", "file": "body.png", "z": 0, "completed": "body.completed.png"},
        ]})
        self.write_json("parts.json", {"parts": [
            {"name": "face", "x": 2, "y": 1, "pivot": {"x": 3, "y": 2, "parent": "body"}},
            {"name": "body", "x": 1, "y": 0},
        ]})
        stack = load_stack(self.root, 0)
        self.assertEqual([layer.name for layer in stack.layers], ["body", "face"])
        self.assertEqual(stack.layers[1].origin, (2, 1))
        self.assertEqual(stack.layers[1].parent, "body")
        frame, completion = Renderer(stack).render(diagnostic=True)
        self.assertEqual(frame.getpixel((2, 1)), (100, 0, 0, 255))
        self.assertEqual(completion.fill.getpixel((2, 1)), 0)
        self.assertEqual(completion.fill.getpixel((1, 0)), 255)

    def test_completion_rgb_changes_reveal_even_with_unchanged_alpha(self):
        for folder in ("layers", "completed"):
            (self.root / folder).mkdir()
        self.save("layers/00_background.png", "RGBA", (0, 0, 100, 255))
        self.save("completed/00_background.png", "RGBA", (100, 0, 100, 255))
        self.save("layers/01_arm_l.png", "RGBA", (0, 100, 0, 255), (2, 5))
        self.write_json("parts.json", {"canvas": {"width": 6, "height": 5}, "parts": [
            {"name": "background", "role": "background", "draw_order": 0},
            {"name": "arm_l", "role": "part", "draw_order": 1, "pivot": {"x": 1, "y": 0}},
        ]})
        renderer = Renderer(load_stack(self.root, 0))
        _, at_rest = renderer.render(diagnostic=True)
        _, moved = renderer.render(clip="arm_wave", phase=0.5, diagnostic=True)
        self.assertEqual(at_rest.fill.getpixel((1, 3)), 0)
        self.assertGreater(moved.fill.getpixel((1, 3)), 127)


class RigMathTests(unittest.TestCase):
    def test_stress_reaches_and_exceeds_signed_joint_envelopes(self):
        image = Image.new("RGBA", (10, 10), "white")
        arm = Layer("arm_l", "part", (20, 20), None, (0, 0), image)
        head = Layer("head", "part", (30, 30), None, (0, 0), image)
        stack = Stack((100, 100), [arm, head])
        for phase, arm_angle, head_angle in ((0.125, 30, 15), (0.25, 42, 21),
                                             (0.625, -30, -15), (0.75, -42, -21)):
            matrices, _ = pose(stack, "stress", phase)
            np.testing.assert_allclose(matrices["arm_l"], affine(arm.pivot, arm_angle), atol=1e-12)
            np.testing.assert_allclose(matrices["head"], affine(head.pivot, head_angle), atol=1e-12)

    def test_edge_overlay_marks_planted_halo_and_layer_seam(self):
        plate = Image.new("RGBA", (8, 8), "white")
        edge = Image.new("RGBA", (8, 8))
        edge.paste((0, 0, 100, 255), (2, 2, 6, 6))
        edge.paste((240, 0, 0, 120), (1, 2, 2, 6))
        stack = Stack((8, 8), [Layer("plate", "element", (0, 0), None, (0, 0), plate),
                               Layer("edge", "element", (0, 0), None, (0, 0), edge)])
        _, checks = Renderer(stack).render(edges=True)
        self.assertEqual(checks.seam.getpixel((1, 3)), 255)
        self.assertEqual(checks.halo.getpixel((1, 3)), 255)
        self.assertEqual(checks.halo.getpixel((2, 3)), 0)

    def test_rotation_and_scale_hold_pivot_and_inherit_parent(self):
        root = affine((5, 3), degrees=90, scale=(2, 1))
        child = affine((7, 3), degrees=90)
        np.testing.assert_allclose(root @ (5, 3, 1), (5, 3, 1))
        world = resolve_parents({"child": child, "root": root}, {"child": "root"})
        np.testing.assert_allclose(world["child"] @ (7, 3, 1), (5, 7, 1))
        np.testing.assert_allclose(world["child"] @ (8, 3, 1), (4, 7, 1))

    def test_parent_cycle_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "cycle"):
            resolve_parents({"a": np.eye(3), "b": np.eye(3)}, {"a": "b", "b": "a"})

    def test_positioned_image_uses_forward_transform_and_clips(self):
        image = Image.new("RGBA", (3, 3), "red")
        transformed, (x, y) = positioned(image, (1, 1), affine((0, 0), shift=(-2, 2)), (6, 6))
        self.assertEqual(x, 0)
        self.assertEqual(transformed.getpixel((0, 3 - y)), (255, 0, 0, 255))
        self.assertEqual(transformed.getpixel((2, 3 - y)), (0, 0, 0, 0))

    def test_sway_keeps_anchored_row_and_moves_free_end(self):
        image = Image.new("RGBA", (12, 40))
        image.paste("red", (4, 0, 7, 40))
        warped, padding = sine_warp(image, (4, np.pi / 2, False))
        box = warped.crop((0, 0, warped.width, 1)).getbbox()
        self.assertEqual(box[0], 4 + padding)
        bottom = warped.crop((0, 39, warped.width, 40)).getbbox()
        self.assertLess(bottom[0], box[0] - 2)

    def test_opengl_y_normal_is_lit_from_above(self):
        image = Image.new("RGBA", (1, 1), "gray")
        layer = Layer("test", "element", (0, 0), None, (0, 0), image,
                      normal=np.array([[[0, 1, 0]]], dtype=np.float32))
        renderer = Renderer(Stack((1, 1), [layer]))
        up = (np.array((0, 1, 0)), (1, 1, 1), 1, (0, 0, 0), None)
        down = (np.array((0, -1, 0)), (1, 1, 1), 1, (0, 0, 0), None)
        self.assertGreater(renderer.illuminate(layer, np.eye(3), up, False).getpixel((0, 0))[0], 100)
        self.assertEqual(renderer.illuminate(layer, np.eye(3), down, False).getpixel((0, 0))[0], 0)

    def test_shadow_moves_away_from_key_and_flat_omits_it(self):
        ground = Layer("ground", "background", (0, 0), None, (0, 0),
                       Image.new("RGBA", (100, 100), "white"),
                       normal=np.broadcast_to(np.array([0, 0, 1], dtype=np.float32), (100, 100, 3)))
        shadow = Layer("shadow", "shadow", (50, 50), None, (45, 45),
                       Image.new("RGBA", (6, 6), "black"), blend="multiply")
        stack = Stack((100, 100), [ground, shadow], light={"direction": [0, 0, 1]})
        renderer = Renderer(stack)
        self.assertEqual(renderer.render()[0].getpixel((47, 47))[:3], (0, 0, 0))
        self.assertEqual(renderer.render(preset="flat")[0].getpixel((47, 47))[:3], (255, 255, 255))
        right_light = np.asarray(renderer.render(preset="moving", phase=0.25)[0])
        left_light = np.asarray(renderer.render(preset="moving", phase=0.75)[0])
        right_shadow = np.where(right_light[..., 0] == 0)[1].mean()
        left_shadow = np.where(left_light[..., 0] == 0)[1].mean()
        self.assertLess(right_shadow, 45)
        self.assertGreater(left_shadow, 50)


if __name__ == "__main__":
    unittest.main()

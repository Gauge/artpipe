import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
from capabilities.surfaceflow import plan, run


class SurfaceFlow(unittest.TestCase):
    def test_paint_alpha_and_arrow_strength_share_the_same_weight(self):
        paint = Image.new("RGBA", (7, 5))
        paint.putpixel((1, 1), (0, 255, 2, 128))
        mask = np.zeros((5, 7), bool)
        field = run.field({"arrows": [(1, 1, 2, 0)], "range_px": 4, "sigma": 0}, mask, paint)
        expected = np.zeros((5, 7, 2))
        expected[1, 1] = [-2 / 383, 512 / 383]
        np.testing.assert_allclose(field, expected, rtol=0, atol=1e-14)

    def test_rejects_out_of_bounds_and_fully_masked_brushes(self):
        mask = np.zeros((5, 7), bool)
        for x, y in ((7, 0), (0, 5), (7, 5)):
            with self.subTest(x=x, y=y), self.assertRaisesRegex(ValueError, "^Arrow anchor outside texture$"):
                run.field({"arrows": [(x, y, 1, 0)]}, mask, None)
        mask[2, 3] = True
        with self.assertRaisesRegex(ValueError, "^No brush marks outside obstacles$"):
            run.field({"arrows": [(3, 2, 1, 0)]}, mask, None)

    def test_wall_deflects_and_limits_wrapped_travel(self):
        mask = np.zeros((9, 13), bool)
        mask[3:6, 5:8] = True
        field = run.field({"arrows": [(1, 2, 2, -1), (10, 8, -1, 2)], "range_px": 3}, mask, None)
        np.testing.assert_array_equal(field[mask], np.zeros((9, 2)))
        np.testing.assert_allclose(field[4, 3], [0, np.sqrt(2) - 2], rtol=0, atol=1e-12)
        np.testing.assert_allclose(field[[1, 8, 0], [4, 12, 0]], [
            [0.63128127, -0.52624010],
            [-0.44409428, 0.99799334],
            [0.10900673, -0.24496599],
        ], rtol=0, atol=1e-8)

    def test_flow_outputs_preserve_alpha_and_encode_velocity_and_foam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.empty((5, 7, 4), dtype="uint8")
            for y, x in np.ndindex(pixels.shape[:2]):
                pixels[y, x] = [x * 36, y * 50, (x + y) * 20, 32 + 13 * x + 10 * y]
            Image.fromarray(pixels).save(root / "source.png")
            walls = np.zeros((5, 7), dtype="uint8")
            walls[0, 1] = 128
            Image.fromarray(walls).save(root / "wall.png")
            step = {"arrows": [(4, 2, 2, 1), (5, 4, -1, -2)], "range_px": 3,
                    "input": "source.png", "obstacles": "wall.png", "count": 4}
            path = run.run(step, root, root.joinpath, None)
            self.assertEqual(path, root / "atlas.png")
            self.assertEqual(json.loads((root / "flow.json").read_text()), {
                "range_px": 3, "axes": "right,down", "units": "px/loop",
                "border_mae_xy": {"velocity": [13.7, 41 / 7], "foam": [23.2, 431 / 7],
                                  "frames": [103.5, 80.0]},
                "leaked_samples": 0, "periodic": True,
            })
            self.assertEqual(run.measure(step, path), {"no_leaks": True, "periodic": True, "border": 103.5})
            for name, point, expected in (
                ("velocity.png", (5, 3), (137, 95, 0)),
                ("foam.png", (5, 3), 207),
                ("foam.png", (1, 0), 0),
                ("frames/0001.png", (1, 0), (36, 0, 20, 45)),
                ("frames/0001.png", (6, 4), (213, 169, 186, 140)),
                ("frames/0002.png", (6, 4), (210, 158, 180, 136)),
                ("frames/0003.png", (6, 4), (211, 178, 189, 141)),
            ):
                with self.subTest(name=name, point=point), Image.open(root / name) as image:
                    self.assertEqual(image.getpixel(point), expected)

            Image.new("L", (7, 4)).save(root / "wrong.png")
            with self.assertRaisesRegex(ValueError, "^obstacles must match the texture size$"):
                run.run(dict(step, obstacles="wrong.png"), root, root.joinpath, None)

    def test_uniform_frames_have_no_border_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGBA", (4, 3), (13, 26, 51, 96)).save(root / "source.png")
            step = {"arrows": [(1, 1, 1, 0)], "range_px": 4, "input": "source.png", "count": 3}
            run.run(step, root, root.joinpath, None)
            report = json.loads((root / "flow.json").read_text())
            self.assertEqual(report["border_mae_xy"]["frames"], [0.0, 0.0])
            with Image.open(root / "frames/0001.png") as frame:
                self.assertEqual(frame.getpixel((0, 0)), (13, 26, 51, 96))

    def test_reports_leaks_if_the_supplied_field_crosses_a_wall(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGBA", (5, 3), (13, 26, 51, 96)).save(root / "source.png")
            walls = Image.new("L", (5, 3))
            walls.putpixel((1, 1), 255)
            walls.save(root / "wall.png")
            step = {"range_px": 20, "input": "source.png", "obstacles": "wall.png", "count": 6}
            with patch.object(run, "field", return_value=np.broadcast_to([6, 0], (3, 5, 2))):
                path = run.run(step, root, root.joinpath, None)
            self.assertEqual(json.loads((root / "flow.json").read_text())["leaked_samples"], 14)
            self.assertFalse(run.measure(step, path)["no_leaks"])

    def test_recovers_rgb_for_a_very_low_alpha_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = Image.new("RGBA", (4, 3))
            image.putpixel((1, 1), (255, 0, 0, 1))
            image.save(root / "source.png")
            step = {"arrows": [(1, 1, 1, 0)], "range_px": 4, "input": "source.png", "count": 4}
            run.run(step, root, root.joinpath, None)
            with Image.open(root / "frames/0002.png") as frame:
                self.assertEqual(frame.getpixel((0, 1)), (255, 0, 0, 0))

    def test_wrap_and_obstacles(self):
        for w, h in [(17, 13), (22, 16)]:
            with self.subTest(w=w), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                pixels = np.zeros((h, w, 3), "uint8")
                pixels[:, 0, 0] = 255
                pixels[:, w // 2, 1] = 255
                Image.fromarray(pixels).save(root / "source.png")
                Image.fromarray(pixels[..., 1]).save(root / "wall.png")
                paint = Image.new("RGBA", (w, h))
                paint.putpixel((0, 0), (255, 128, 0, 255))
                paint.save(root / "paint.png")
                step = registry.normalize(dict(kind="surfaceflow", input="source.png", count=6,
                                               paint="paint.png", obstacles="wall.png", range_px=4))
                path = run.run(step, root, root.joinpath, None)
                result = run.measure(step, path)
                self.assertTrue(result["periodic"] and result["no_leaks"])
                self.assertGreater(result["border"], 0)
                for frame in (root / "frames").glob("*.png"):
                    np.testing.assert_array_equal(np.array(Image.open(frame))[..., 1], pixels[..., 1])
                self.assertEqual(np.array(Image.open(root / "velocity.png"))[0, w // 2, :2].tolist(), [128, 128])
                self.assertEqual(len(json.loads((root / "atlas.json").read_text())["frames"]), 6)


class SurfaceFlowPlanTests(unittest.TestCase):
    def test_arrow_positions_are_integer_and_displacements_are_finite(self):
        step = {"arrows": [[0, 0, -1.2, .5], [3, 6, 0., 1]], "fps": .5, "range_px": .25, "sigma": .75}
        self.assertIsNone(plan.validate(step))
        self.assertIsNone(plan.validate(step | {"arrows": [], "paint": "flow.png"}))
        self.assertIsNone(plan.validate({key: val for key, val in step.items() if key != "sigma"}))
        with self.assertRaisesRegex(ValueError, "^Supply arrows or a paint layer$"):
            plan.validate(step | {"arrows": []})
        for arrow in [(0, 1, 2, 3), [0, 1, 2], [0, 1, 2, 3, 4], [-1, 1, 2, 3], [0, -1, 2, 3],
                      [0., 1, 2, 3], [0, 1., 2, 3], [True, 1, 2, 3], [0, 1, float("nan"), 3], [0, 1, 2, "3"]]:
            with self.subTest(arrow=arrow), self.assertRaisesRegex(ValueError, r"^arrows need \[integer x, integer y, dx, dy\]$"):
                plan.validate(step | {"arrows": [arrow]})
        for key in ["fps", "range_px", "sigma"]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "^fps, range_px and sigma must be positive$"):
                plan.validate(step | {key: 0})

    def test_positive_only_options_declare_exclusive_min_in_schema(self):
        import registry

        strict_positive = {
            "surfaceflow": ("range_px", "sigma", "fps"),
            "branching": ("radius", "leaf_radius", "grid", "texels_per_meter"),
            "camfit": ("focal_px", "density"),
            "collision": ("threshold",),
            "meshimport": ("height", "scale"),
            "modular": ("width", "depth"),
            "splat": ("distance",),
            "vat": ("fps",),
        }
        for kind, opts in strict_positive.items():
            for opt in opts:
                rule = registry.PLUGINS[kind]["options"][opt]
                with self.subTest(kind=kind, opt=opt):
                    self.assertEqual(rule.get("min"), 0)
                    self.assertTrue(rule.get("exclusive_min"))
                    with self.assertRaises(ValueError):
                        registry._option(opt, 0, rule)
        self.assertFalse(registry.PLUGINS["modular"]["options"]["height"].get("exclusive_min"))
        base = {"kind": "surfaceflow", "input": "a.png", "arrows": [[0, 0, 1, 0]]}
        for key in ("fps", "range_px", "sigma"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                registry.validate(base | {key: 0})

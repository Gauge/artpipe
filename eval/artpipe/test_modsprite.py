import json
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.modsprite import run, plan


class ModularTests(unittest.TestCase):
    def test_stack_and_tint(self):
        step = {"items": {"x": {"slot": "a"}, "y": {"slot": "b"},
                          "z": {"slot": "c"}}, "order": ["a", "b", "c"]}
        self.assertEqual(plan.stack(step, {"items": ["y", "x", "z"]}), ["x", "y", "z"])
        for alpha in (0, 128, 255):
            image = Image.new("RGBA", (2, 1), (23, 34, 51, alpha))
            mask = Image.new("RGB", image.size)
            mask.putpixel((0, 0), (255, 255, 0))
            out = run.tint(image, mask, [(220, 0, 0), (0, 100, 0)])
            self.assertEqual(out.getpixel((0, 0)), (110, 50, 0, alpha))
            self.assertEqual(out.getpixel((1, 0)), image.getpixel((1, 0)))


    def test_a_tinted_part_keeps_its_folds_and_highlights(self):
        image = Image.new("RGBA", (30, 10), (150, 150, 150, 255))
        image.paste((75, 75, 75, 255), (0, 0, 5, 10))
        image.paste((230, 230, 230, 255), (25, 0, 30, 10))
        mask = Image.new("RGB", image.size, (255, 0, 0))
        out = run.tint(image, mask, [(200, 40, 40)])
        fold, middle, light = (out.getpixel((x, 5))[:3] for x in (2, 15, 27))
        self.assertEqual(middle, (200, 40, 40))
        self.assertEqual(fold, (100, 20, 20))
        self.assertGreater(min(light), 180)
        flat = Image.new("RGBA", image.size, (10, 200, 30, 255))
        self.assertEqual(run.tint(flat, mask, [(200, 40, 40)]).getcolors(), [(300, (200, 40, 40, 255))])


class ModularExportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dest = self.root / "out"
        self.dest.mkdir()
        self.job = dict(size=[24, 20], sockets={"origin": [7, 8], "fit": [9, 10], "pin": [13, 12], "mark": [17, 7]},
                        order=["body", "outfit", "pin", "mark"], palettes={
                            "bright": ["#cc1122", "#11bc33", "#4444ee"], "dim": ["#001122"],
                        }, images=["base.png", "coat.png", "pin.png", "mark.png"],
                        masks=["coat-mask.png", "pin-mask.png", "mark-mask.png"],
                        items={
                            "base": {"slot": "body", "socket": "origin", "image": 0},
                            "coat": {"slot": "outfit", "socket": "fit", "image": 1, "mask": 0, "anchor": [1, 1]},
                            "pin": {"slot": "pin", "socket": "pin", "image": 2, "mask": 1},
                            "mark": {"slot": "mark", "socket": "mark", "image": 3, "mask": 2},
                        }, looks={
                            "night": {"items": ["mark", "pin", "coat", "base"], "palette": "bright"},
                            "day": {"items": ["coat", "base"]},
                        })
        for name, size, color in (("base", (7, 6), (40, 60, 80, 255)), ("coat", (2, 2), (20, 30, 40, 255)),
                                  ("pin", (1, 1), (70, 80, 90, 255)), ("mark", (1, 1), (11, 12, 13, 128))):
            Image.new("RGBA", size, color).save(self.root / f"{name}.png")
        Image.new("L", (2, 2), 128).save(self.root / "coat-mask.png")
        Image.new("1", (1, 1), 1).save(self.root / "pin-mask.png")
        Image.new("RGBA", (1, 1), (0, 255, 255, 35)).save(self.root / "mark-mask.png")

    def read(self, owner, leaf, mode):
        with Image.open(owner / leaf) as im:
            self.assertEqual(im.mode, mode)
            return np.array(im)

    def test_export_writes_tint_weights_composites_sockets_and_asset(self):
        plan.validate(self.job)
        path = run.run(self.job, self.dest, self.root.__truediv__, None)
        record = json.loads(path.read_text())
        self.assertEqual(path, self.dest / "character.json")
        looks = {
            "night": dict(self.job["looks"]["night"], visible=["base", "coat", "pin", "mark"],
                          image="previews/night.png", sockets="previews/night-sockets.png"),
            "day": dict(self.job["looks"]["day"], visible=["base", "coat"], image="previews/day.png",
                        sockets="previews/day-sockets.png"),
        }
        expected_items = {
            "base": dict(slot="body", socket="origin", image="layers/base.png", anchor=[0, 0], offset=[7, 8]),
            "coat": dict(slot="outfit", socket="fit", image="layers/coat.png", mask="layers/coat-tint.png", tint_light=28.15,
                         anchor=[1, 1], offset=[8, 9]),
            "pin": dict(slot="pin", socket="pin", image="layers/pin.png", mask="layers/pin-tint.png", tint_light=78.15,
                        anchor=[0, 0], offset=[13, 12]),
            "mark": dict(slot="mark", socket="mark", image="layers/mark.png", mask="layers/mark-tint.png", tint_light=11.82,
                         anchor=[0, 0], offset=[17, 7]),
        }
        tables = {"bright": "palettes/bright.png", "dim": "palettes/dim.png"}
        self.assertEqual(record, {key: self.job[key] for key in ("size", "sockets", "order", "palettes")} |
                         {"looks": looks, "items": expected_items, "tables": tables})
        for name, expected in (
            ("bright", [[[204, 17, 34], [17, 188, 51], [68, 68, 238]]]),
            ("dim", [[[0, 17, 34]]]),
        ):
            np.testing.assert_array_equal(self.read(self.dest, tables[name], "RGB"), expected)
        for name, row in expected_items.items():
            np.testing.assert_array_equal(self.read(self.dest, row["image"], "RGBA"),
                                          self.read(self.root, f"{name}.png", "RGBA"))
        np.testing.assert_array_equal(self.read(self.dest, "layers/coat-tint.png", "RGB"), [[[128, 0, 0]] * 2] * 2)
        np.testing.assert_array_equal(self.read(self.dest, "layers/pin-tint.png", "RGB"), [[[255, 0, 0]]])
        np.testing.assert_array_equal(self.read(self.dest, "layers/mark-tint.png", "RGB"), [[[0, 255, 255]]])

        day = np.zeros((20, 24, 4), np.uint8)
        day[8:14, 7:14] = (40, 60, 80, 255)
        day[9:11, 8:10] = (20, 30, 40, 255)
        night = day.copy()
        night[9:11, 8:10] = (112, 23, 37, 255)
        night[12, 13] = (204, 17, 34, 255)
        night[7, 17] = (42, 128, 144, 128)
        for key, pixels in (("day", day), ("night", night)):
            np.testing.assert_array_equal(self.read(self.dest, looks[key]["image"], "RGBA"), pixels)
            expected = Image.fromarray(pixels)
            draw = ImageDraw.Draw(expected)
            for (left, top, right, bottom), (y, x) in (
                ((3, 4, 11, 12), (8, 7)), ((5, 6, 13, 14), (10, 9)),
                ((9, 8, 17, 16), (12, 13)), ((13, 3, 21, 11), (7, 17)),
            ):
                draw.ellipse((left, top, right, bottom), outline=(0, 0, 0, 255), width=2)
                draw.line((left + 1, y, right - 1, y), fill=(255, 255, 255, 255))
                draw.line((x, top + 1, x, bottom - 1), fill=(255, 255, 255, 255))
            np.testing.assert_array_equal(self.read(self.dest, looks[key]["sockets"], "RGBA"), expected)

        provenance = {"source": "fixture"}
        attachments = {
            "character": "character.json", "layer_base": "layers/base.png", "layer_coat": "layers/coat.png",
            "layer_pin": "layers/pin.png", "layer_mark": "layers/mark.png", "mask_coat": "layers/coat-tint.png",
            "mask_pin": "layers/pin-tint.png", "mask_mark": "layers/mark-tint.png",
            "table_bright": "palettes/bright.png", "table_dim": "palettes/dim.png",
            "sockets_day": "previews/day-sockets.png", "sockets_night": "previews/night-sockets.png",
        }
        self.assertEqual(run.asset(self.job, path, provenance), {
            "schema": "artpipe.25d.v1", "pages": [
                {"image": "previews/day.png", "size": [24, 20], "alpha": "straight", "maps": {}},
                {"image": "previews/night.png", "size": [24, 20], "alpha": "straight", "maps": {}},
            ], "frames": [{"page": 0, "rect": [0, 0, 24, 20]}, {"page": 1, "rect": [0, 0, 24, 20]}],
            "directions": [], "clips": [], "pivot": None, "pixels_per_unit": None,
            "attachments": attachments, "provenance": provenance,
        })

    def test_rejects_a_mask_with_different_dimensions(self):
        Image.new("L", (1, 2)).save(self.root / "coat-mask.png")
        with self.assertRaisesRegex(ValueError, "coat tint mask must match the layer"):
            run.run(self.job, self.dest, self.root.__truediv__, None)


class ModularPlanTests(unittest.TestCase):
    def setUp(self):
        self.step = {
            "size": [1, 3], "sockets": {"origin": [0, 0], "top": [0, 2]}, "order": ["body", "hat", "trim"],
            "images": ["body.png", "hat.png"], "masks": ["hat-mask.png"],
            "palettes": {"main": ["#fa1832", "#bbff99", "#111111"], "small": ["#ff0011"]},
            "items": {"base": {"slot": "body", "socket": "origin", "image": 0},
                      "hat": {"slot": "hat", "socket": "top", "image": 1, "mask": 0, "anchor": [-2, 1]}},
            "looks": {"outfit": {"items": ["hat", "base"], "palette": "main"}, "base": {"items": ["base"]}},
        }

    def test_valid_plan_draw_order_and_output_deliverables(self):
        self.assertIsNone(plan.validate(self.step))
        self.assertEqual(plan.stack(self.step, self.step["looks"]["outfit"]), ["base", "hat"])
        self.assertEqual(plan.stack(self.step, self.step["looks"]["base"]), ["base"])
        layer = {"type": "image", "deliver": False}
        self.assertEqual(plan.outputs(self.step),
                         {"layers/base.png": layer, "layers/hat.png": layer, "palettes": {"type": "directory", "deliver": True}})
        no_palette = {**self.step, "palettes": {}, "looks": {"base": {"items": ["base"]}}}
        self.assertIsNone(plan.validate(no_palette))
        self.assertEqual(plan.outputs(no_palette), {"layers/base.png": layer, "layers/hat.png": layer})

    def test_stack_requires_a_nonempty_list_of_known_unique_slots(self):
        for items, msg in (([], "Select items in each look"), ("hat", "Select items in each look"),
                           (["missing"], "Unknown item missing"), (["hat", "hat"], "Select only one item per slot")):
            with self.subTest(items=items), self.assertRaisesRegex(ValueError, msg):
                plan.stack(self.step, {"items": items})
        with self.assertRaisesRegex(ValueError, "Select items in each look"):
            plan.stack(self.step, {})

    def test_canvas_and_socket_coordinate_bounds(self):
        for size in ([0, 3], [-1, 3], [1], [1, 3, 7], (1, 3), [True, 5], [1., 3]):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "Supply positive canvas size"):
                plan.validate({**self.step, "size": size})
        self.assertTrue(plan.pair([0, -2]))
        self.assertFalse(plan.pair([0., -2]))
        for socket in ([1, 2], [-1, 0], [0, -1], [0, 3], [0, 1, 2], [False, 2]):
            with self.subTest(socket=socket), self.assertRaisesRegex(ValueError, "Each socket must be on the canvas"):
                plan.validate({**self.step, "sockets": {**self.step["sockets"], "origin": socket}})

    def test_group_and_slot_identifiers_and_palette_formats(self):
        for group in ("sockets", "looks", "items", "palettes"):
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, f"Use lowercase IDs for {group}"):
                plan.validate({**self.step, group: {"Invalid": None}})
        for group in ("sockets", "looks", "items"):
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, f"Use lowercase IDs for {group}"):
                plan.validate({**self.step, group: {}})
        for order in (["body", "body", "hat"], ["body", "Upper"]):
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "Order unique slots by lowercase ID"):
                plan.validate({**self.step, "order": order})
        for colors in ([], "#fa1832", ["#ffffff"] * 4, ["ffffff"], ["#zzzzzz"], ["#1515"], [3]):
            with self.subTest(colors=colors), self.assertRaisesRegex(ValueError, "Palette tables need one to three"):
                plan.validate({**self.step, "palettes": {"main": colors}})

    def test_items_check_roles_indices_and_known_slot_socket_anchor(self):
        hat = self.step["items"]["hat"]
        def with_hat(row):
            return {**self.step, "items": {**self.step["items"], "hat": row}}
        for field, value in (("slot", "new"), ("socket", "missing"), ("anchor", [0, False]),
                             ("anchor", [1, 2, 3]), ("extra", "x")):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "Use known slot, socket, image"):
                plan.validate(with_hat({**hat, field: value}))
        with self.assertRaisesRegex(ValueError, "Use known slot, socket, image"):
            plan.validate(with_hat({k: v for k, v in hat.items() if k != "image"}))
        for role, bound in (("image", 2), ("mask", 1)):
            for value in (bound, -1, False, "0", 0.):
                with self.subTest(role=role, value=value), self.assertRaisesRegex(ValueError, f"Invalid {role} index"):
                    plan.validate(with_hat({**hat, role: value}))

    def test_look_rejects_unknown_palette_and_extra_fields_before_stacking(self):
        for fixture, msg in (({"items": ["hat"], "palette": "unlisted"}, "Specify items and an optional known palette"),
                             ({"items": ["hat"], "other": 1}, "Specify items and an optional known palette"),
                             ({"items": ["missing"]}, "Unknown item missing"),
                             ({"items": ["base", "base"]}, "Select only one item per slot")):
            with self.subTest(fixture=fixture), self.assertRaisesRegex(ValueError, msg):
                plan.validate({**self.step, "looks": {"bad": fixture}})

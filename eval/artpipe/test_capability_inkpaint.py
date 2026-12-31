from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageColor, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import acceptance
import asset25d
import registry
from capabilities.inkpaint import plan, run


class InkpaintTests(unittest.TestCase):
    def test_key_registration_checks_dimensions_and_canvas_origins(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            key = np.array([[1, 1, 0], [1, 0, 0]], dtype=np.int32)
            target = np.zeros((6, 8), np.int32)
            ink = dest / "key.png"
            paint = dest / "paint.png"
            config = {"gap_px": 2}
            step = {"key_ink": ink, "key_paint": paint, "paper": None, "align": "canvas", "extract": config}
            wrong_size = Image.new("RGBA", (4, 2), "red")
            wrong_size.save(paint)
            with patch.object(run, "_regions", return_value=(None, key, (0, 0, 2, 2))) as regions:
                with self.assertRaisesRegex(ValueError, "^key_paint and key_ink must be registered$"):
                    run._register(step, Path, target, (1, 2, 6, 5))
                regions.assert_called_once_with(ink, None, config)
                Image.new("RGBA", (3, 2), "red").save(paint)
                canvas, colors, source, bounds = run._register(step, Path, target, (1, 2, 6, 5))
                np.testing.assert_array_equal(canvas[[0, 5], :], [[1, 1, 1, 1, 1, 0, 0, 0],
                                                                 [1, 1, 1, 0, 0, 0, 0, 0]])
                self.assertEqual((colors, source, bounds), ({1: [255, 0, 0, 255]}, (0, 0, 3, 2), (0, 0, 8, 6)))
                bounded, _, source, bounds = run._register(dict(step, align="bounds"), Path, target, (1, 2, 6, 5))
                self.assertEqual((source, bounds), ((0, 0, 2, 2), (1, 2, 6, 5)))
                self.assertEqual((bounded[2, 5], bounded[2, 6], bounded[4, 5], bounded[0, 0]), (1, 0, 0, 0))

    def test_partial_region_overlap_and_exact_layer_asset(self):
        for i, options in enumerate(({}, {"min_overlap": .8})):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as folder:
                dest = Path(folder)
                labels = np.array([[1, 1, 1, 0], [0, 0, 0, 0]], dtype=np.uint16)
                keyed = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=np.int32)
                blank = np.zeros((2, 4, 4), np.uint8)
                step = {"input": "ink.png", "paper": None, **options}
                with patch.object(run, "_regions", return_value=(blank, labels, (1, 0, 4, 2))), \
                        patch.object(run, "_register", return_value=(keyed, {1: [9, 20, 30, 255]}, None, (1, 0, 4, 2))):
                    path = run.run(step, dest, dest.joinpath, None)
                self.assertEqual(path, dest / "composite.png")
                self.assertFalse((dest / "fill.png").exists())
                text = (dest / "paint.json").read_text()
                report = json.loads(text)
                self.assertEqual(text, json.dumps(report, indent=2))
                self.assertEqual((report["size"], report["bounds"]), ([4, 2], [1, 0, 4, 2]))
                row, = report["regions"]
                self.assertEqual((row["id"], row["overlap"], row["rgba"]),
                                 (1, 2 / 3, None if i else [9, 20, 30, 255]))
                if i:
                    self.assertEqual(row["hole_reason"], "Key overlap is below min_overlap.")
                with Image.open(dest / "ids.png") as ids, Image.open(dest / "holes.png") as holes:
                    self.assertEqual((ids.getpixel((0, 0)), ids.getpixel((3, 0))), (1, 0))
                    self.assertEqual((holes.getpixel((0, 0)), holes.getpixel((3, 0))), (255 if i else 0, 0))
                provenance = {"source": "fixture.png"}
                self.assertEqual(run.asset(step, path, provenance), {
                    "schema": asset25d.VERSION, "pages": [{"image": "composite.png", "alpha": "straight", "size": [4, 2],
                        "maps": {"ids": {"path": "ids.png", "color_space": "linear"},
                                 "holes": {"path": "holes.png", "color_space": "linear"}}}],
                    "frames": [{"page": 0, "rect": [0, 0, 4, 2]}], "directions": [], "clips": [],
                    "pixels_per_unit": None, "pivot": None, "provenance": provenance,
                    "attachments": {"paint": "paint.json", "layers": "layers.ora"},
                })
                with zipfile.ZipFile(dest / "layers.ora") as layers:
                    stack = ElementTree.fromstring(layers.read("stack.xml"))
                    fill, = [layer for layer in stack.iter("layer") if layer.attrib["name"] == "fill"]
                    with Image.open(BytesIO(layers.read(fill.attrib["src"]))) as raster:
                        self.assertEqual(raster.getpixel((3, 0)), (0, 0, 0, 0))

    def test_a_painted_key_of_near_equal_colours_fills_its_parts(self):
        rng = np.random.default_rng(3)
        labels = np.repeat(np.arange(1, 5), 200).reshape(4, 200)
        paint = np.zeros((4, 200, 4), np.uint8)
        paint[0] = [[250, 230, 5, 255]] + rng.integers(-5, 6, (200, 4)) * [1, 1, 1, 0]  # uneven paint
        paint[1, :120], paint[1, 120:] = [90, 50, 20, 255], [40, 20, 10, 255]  # drawn shading
        paint[2, ::2], paint[2, 1::2] = [255, 0, 0, 255], [0, 0, 255, 255]  # two colours at par
        colors = run._colors(labels, paint)  # the last part is transparent
        self.assertEqual(sorted(colors), [1, 2])
        self.assertLessEqual(np.abs(np.array(colors[1]) - [250, 230, 5, 255]).max(), 2)
        self.assertEqual(colors[2], [90, 50, 20, 255])

    def test_parts_left_empty_are_said_only_when_a_key_was_given(self):
        with tempfile.TemporaryDirectory() as folder:
            faces = [dict(id=1, rgba=[1, 2, 3, 255], pixels=90), dict(id=2, rgba=None, pixels=10), dict(id=3, rgba=None, pixels=4, gap=True)]
            (Path(folder) / "paint.json").write_text(json.dumps({"regions": faces}))
            self.assertIn("1 of 2 closed parts (10% of the area)", run.warnings({"key_ink": "a"}, Path(folder))[0])
            self.assertEqual(run.warnings({}, Path(folder)), [])

    def test_measure_considers_low_alpha_ink(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            path = dest / "composite.png"
            ink = Image.new("RGBA", (2, 2))
            ink.putpixel((0, 0), (110, 81, 27, 1))
            ink.save(dest / "ink.png")
            (dest / "paint.json").write_text('{"regions":[]}')
            ink.save(path)
            self.assertEqual(run.measure({}, path), {"ink_preserved": True, "holes": 0})
            ink.putpixel((0, 0), (15, 6, 21, 1))
            ink.save(path)
            self.assertEqual(run.measure({}, path), {"ink_preserved": False, "holes": 0})

    def test_extract_keeps_a_tone_layer_and_reports_repairs(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            image = Image.new("RGB", (28, 24), "#fafafa")
            draw = ImageDraw.Draw(image)
            draw.rectangle((3, 4, 24, 20), outline="black")
            draw.point((8, 4), fill="white")
            draw.point((12, 12), fill="#cccccc")
            image.save(dest / "source.png")
            step = registry.normalize({"kind": "inkpaint", "input": "source.png",
                                       "extract": {"ink_min": 100, "paper_tolerance": 10, "gap_px": 2}})
            path = run.run(step, dest, dest.joinpath, None)
            report = json.loads((dest / "paint.json").read_text())
            self.assertEqual((report["correction_pixels"], report["unresolved"]), (1, [1]))
            with Image.open(path) as result:
                self.assertEqual(result.getpixel((12, 12)), (204, 204, 204, 255))
            with zipfile.ZipFile(dest / "layers.ora") as layers:
                self.assertIn("tone", layers.read("stack.xml").decode())

    def test_a_turned_drawing_keeps_the_colours_of_small_parts_and_a_new_part_stays_empty(self):
        key = Image.new("RGBA", (300, 300))
        draw = ImageDraw.Draw(key)
        parts = {"red": (90, 90, 210, 210), "green": (140, 20, 156, 50), "blue": (40, 60, 56, 90), "gold": (244, 60, 260, 90), "teal": (100, 230, 130, 280)}
        for colour, box in parts.items():
            draw.ellipse(box, fill=colour, outline="black", width=3)
        ink = np.asarray(key).copy()
        ink[(ink[..., :3] != 0).any(axis=2)] = 0
        lines = Image.fromarray(ink)
        turned = lines.rotate(6, Image.Resampling.NEAREST)
        ImageDraw.Draw(turned).ellipse((180, 236, 220, 266), outline="black", width=3)
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            for name, image in (("key.png", lines), ("paint.png", key), ("target.png", turned)):
                image.save(dest / name)
            step = registry.normalize(dict(kind="inkpaint", input="target.png", key_ink="key.png", key_paint="paint.png"))
            run.run(step, dest, dest.joinpath, None)
            with Image.open(dest / "composite.png") as image:
                got = image.convert("RGBA")
        where = Image.new("L", key.size)
        for colour, (x0, y0, x1, y1) in parts.items():
            where.paste(0, (0, 0, *key.size))
            where.putpixel(((x0 + x1) // 2, (y0 + y1) // 2), 255)
            spot = where.rotate(6, Image.Resampling.NEAREST).getbbox() or where.rotate(6, Image.Resampling.BICUBIC).getbbox()
            self.assertEqual(got.getpixel(spot[:2]), (*ImageColor.getrgb(colour), 255), colour)
        self.assertEqual(got.getpixel((200, 250))[3], 0)

    def test_a_gap_between_ink_pixels_takes_the_colour_beside_it_and_one_at_the_paper_stays_empty(self):
        ids, ink = np.zeros((40, 40), np.uint16), np.zeros((40, 40, 4), np.uint8)
        ink[5:35, 5:35, 3] = 255
        ink[12:28, 12:28, 3] = 0
        ids[12:28, 12:28] = 1
        for i, (y, x) in enumerate(((15, 10), (15, 6)), 2):  # one inside the line, one at its outer edge
            ids[y:y + 6, x], ink[y:y + 6, x, 3] = i, 0
        ids[31:34, 20:23], ink[31:34, 20:23, 3] = 4, 0  # small, but a part
        # The key covers the outer gap too, as after a turn. Its paint would stand outside the line.
        faces = run.recolour._assign_bipartite_regions(ids, np.isin(ids, (1, 3)).astype(np.int32), {1: [9, 8, 7, 255]}, 0)
        ink[20, 11, 3] = ink[20, 5, 3] = 20  # soft ink beside the paint and beside the paper
        fill = run._fill(ids, ink, faces)
        self.assertEqual([fill[at].tolist() for at in ((20, 11), (16, 10), (20, 5), (16, 6), (20, 8))], [[9, 8, 7, 255]] * 2 + [[0] * 4] * 3)
        self.assertEqual([bool(f["rgba"]) for f in faces], [True, True, False, False])
        self.assertEqual(["hole_reason" in f for f in faces], [False, False, True, True])
        self.assertEqual([bool(f.get("gap")) for f in faces], [False, True, True, False])

    def test_split_hole_and_ink(self):
        for size, paper in [((32, 24), None), ((45, 30), "white")]:
            with tempfile.TemporaryDirectory() as folder:
                dest = Path(folder)
                lines = Image.new("RGBA", size, paper)
                draw = ImageDraw.Draw(lines)
                draw.rectangle((1, 1, 14, 16), outline="navy")
                lines.save(dest / "key.png")
                Image.new("RGB", size, "red").save(dest / "paint.png")
                draw.line((8, 1, 8, 16), fill="navy")
                draw.rectangle((18, 1, 26, 12), outline="navy")
                lines.save(dest / "target.png")
                step = registry.normalize(dict(kind="inkpaint", key_ink="key.png", key_paint="paint.png",
                                               input="target.png", align="canvas"))
                path = run.run(step, dest, dest.joinpath, None)
                faces = json.loads((dest / "paint.json").read_text())["regions"]
                self.assertEqual(sum(r["split"] for r in faces), 2)
                self.assertEqual(sum(r["primary"] for r in faces), 1)
                hole, = [r for r in faces if "hole_reason" in r]
                self.assertIsNone(hole["rgba"])
                self.assertIn("New regions stay empty", hole["hole_reason"])
                self.assertEqual(run.measure(step, path), {"ink_preserved": True, "holes": 1})
                with Image.open(path) as painted, Image.open(dest / "holes.png") as holes:
                    self.assertEqual(painted.getpixel((8, 5)), lines.getpixel((8, 5)))
                    self.assertEqual(painted.getpixel((9, 5)), (255, 0, 0, 255))
                    self.assertTrue(holes.getpixel((20, 5)))
                    self.assertFalse(holes.getpixel((0, 0)))
                with self.assertRaises(acceptance.Rejected):
                    acceptance.Gates({"max_holes": 0}, {}).measure(registry.PLUGINS["inkpaint"], run, path)


class InkpaintPlanTests(unittest.TestCase):
    def test_route_and_dynamic_artifact_delivery_match_extraction_modes(self):
        step = dict(input="drawing.png", paper=[0, 255, 219])
        self.assertEqual(plan.route(), {"required": ["input", "extract or both key_ink and key_paint"]})
        keys = dict(key_ink="lines.png", key_paint="color.png")
        for change in [keys, {"extract": {"ink_min": 1}},
                       {"extract": dict(ink_min=255, paper_tolerance=254, gap_px=64)},
                       keys | {"extract": dict(ink_min=1, paper_tolerance=0, gap_px=0)}]:
            with self.subTest(change=change):
                self.assertIsNone(plan.validate(step | change))
        self.assertEqual(plan.outputs(step | keys), {})
        self.assertEqual(plan.outputs(step | {"extract": {"ink_min": 1}}), {
            "tone.png": {"type": "image", "deliver": True}, "corrections.png": {"type": "image", "deliver": True},
        })

    def test_partial_keys_are_rejected_even_in_extraction_mode(self):
        for change in [{}, {"key_ink": "lines.png"}, {"key_paint": "color.png"},
                       {"key_ink": "lines.png", "extract": {"ink_min": 1}}]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "^supply key_ink and key_paint together or use extract$"):
                plan.validate({"input": "drawing.png", "paper": [255]*3} | change)

    def test_extract_threshold_order_and_rgb_paper_bounds_are_exact(self):
        extract_message = "extract needs 0 <= paper_tolerance < ink_min <= 255 and gap_px in 0..64"
        for config in [
            {}, {"ink_min": 256}, {"ink_min": 80, "paper_tolerance": 80},
            {"ink_min": 80, "paper_tolerance": -1}, {"ink_min": 80, "gap_px": -1},
            {"ink_min": 80, "gap_px": 65}, {"ink_min": 80, "gap_px": True},
            {"ink_min": 80, "unknown": 1}, {"ink_min": 80.0},
        ]:
            with self.subTest(config=config), self.assertRaises(ValueError) as raised:
                plan.validate({"extract": config, "paper": [255]*3})
            self.assertEqual(str(raised.exception), extract_message)
        for paper in ([0, 1], [0, 1, 2, 3], [1, 1, -1], [1, 1, 256], [1, 1, True], [1, 1, 1.]):
            with self.subTest(paper=paper), self.assertRaisesRegex(ValueError, "^paper expects three bytes$"):
                plan.validate({"extract": {"ink_min": 1}, "paper": paper})

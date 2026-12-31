"""Small, deterministic checks for optional art deliveries."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import indexed
import optical
import registry
import runs
import steer
import visual
from capabilities.fontatlas import artwork
from capabilities.inkpaint import run as ink
from capabilities.trace import contours


class ArtworkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)

    def test_sizing(self):
        raw = self.dest / "pass-01.png"
        icon = Image.new("RGBA", (80, 40))
        draw = ImageDraw.Draw(icon)
        draw.rectangle((2, 5, 31, 34), fill="red")
        draw.rectangle((12, 15, 21, 24), fill=0)
        icon.save(raw)
        Image.new("L", (8, 8), 128).save(self.dest / "mask.png")
        brief = dict(goal="icon", input="source.png", optical_inputs=["mask.png"],
                     optical_sizes=[16, dict(size=32, inset=1, mask=1)])
        step = steer.expand(brief)["steps"][0]
        self.assertEqual(step["kind"], "uikit")
        self.assertIn("optical", runs.bundle_files([step])["asset"])
        generated = steer.expand(dict(brief, prompt="Square", input=None))["steps"][0]
        self.assertEqual(visual.visual(generated, self.dest, self.dest.joinpath, lambda g: raw), raw)
        rows = json.loads((self.dest / "optical/metrics.json").read_text())
        self.assertEqual(rows[0]["holes"], 1)
        self.assertEqual(rows[1]["bounds"], [1, 1, 31, 31])
        self.assertGreater(rows[1]["mask_clipped_px"], 0)
        with self.assertRaises(ValueError):
            optical.validate(dict(brief, optical_sizes=[16, 16]))

    def test_closed_path_contacts_and_pixels(self):
        square = [[0, 0], [4, 0], [4, 4], [0, 4]]
        self.assertEqual(contours.intersections([square]), 0)
        self.assertEqual(contours.intersections([[square[i] for i in (0, 2, 1, 3)]]), 1)
        for w in (1, 4, 7):
            mask = np.eye(w, dtype=bool)
            self.assertEqual(len(contours.rings(mask)), w)
        with self.assertRaisesRegex(ValueError, "dpi"):
            registry.validate(dict(kind="trace", contours={"offset_mm": .1}))

    def test_cluster_fallback(self):
        def mock_shape(args):
            text = args[2][7:]
            valid = {"a": ("a", " ", "a "), "b": ("مَ",)}
            return json.dumps([dict(g=int(text in valid[args[1]]), cl=0)])
        with patch.object(artwork, "command", mock_shape):
            items = list(artwork.runs("a مَ", ["a", "b"], [], "rtl", 32))
            self.assertEqual(items[0][:3], (1, 2, "مَ"))
            with self.assertRaisesRegex(ValueError, "Missing glyph"):
                list(artwork.runs("z", ["a"], [], "ltr", 32))

    def test_paper_and_short_gap(self):
        for gap in (1, 2, 3):
            folder = self.dest / str(gap)
            folder.mkdir()
            image = Image.new("RGB", (28, 24), "#fafafa")
            draw = ImageDraw.Draw(image)
            draw.rectangle((3, 4, 24, 20), outline="black")
            draw.line((8, 4, 7+gap, 4), fill="white")
            draw.point((12, 12), fill="#cccccc")
            image.save(folder / "in.png")
            step = registry.normalize(dict(kind="inkpaint", input="in.png",
                                           extract=dict(ink_min=100, paper_tolerance=10, gap_px=2)))
            path = ink.run(step, folder, folder.joinpath, None)
            self.assertEqual(ink.measure(step, path)["holes"], int(gap <= 2))
            report = json.loads((folder / "paint.json").read_text())
            self.assertEqual(report["unresolved"], [r["id"] for r in report["regions"]])
            for region in report["regions"]:
                self.assertIn("manual fill", region["hole_reason"])
            with Image.open(folder / "tone.png") as tone:
                self.assertEqual(tone.getpixel((12, 12))[3], 255)
                self.assertFalse(tone.getpixel((0, 0))[3])
            with Image.open(folder / "corrections.png") as mask:
                self.assertEqual(np.count_nonzero(mask), gap if gap <= 2 else 0)

    def test_slots_exposure_offsets(self):
        data = dict(kind="animmeta", indexed=dict(transparent=13, reserved={"24": "#0000ff"}))
        indexed.validate(data)
        page = Image.new("RGBA", (6, 4), "blue")
        page.putpixel((1, 1), (30, 15, 11, 0))
        page.putpixel((3, 1), (200, 150, 33, 112))
        page.save(self.dest / "sheet.png")
        frame = dict(rect=[0, 0, 3, 4], offset=[2, 3], source_size=[8, 8], pivot=[.5, .5])
        indexed.sheet(data, self.dest, dict(frames=[frame, dict(frame, rect=[3, 0, 3, 4], rotated=True)],
                      timeline=dict(durations_ms=[64, 150]), frameTags=[dict(name="test")]))
        folder = self.dest / "cels"
        with Image.open(folder / "0000.png") as first, Image.open(folder / "0001.png") as second:
            self.assertEqual(first.getpixel((0, 0)), 24)
            self.assertEqual(first.getpixel((1, 1)), 13)
            self.assertEqual(first.getpalette(), second.getpalette())
            self.assertEqual(second.size, (4, 3))
        meta = json.loads((folder / "timeline.json").read_text())
        self.assertEqual(meta["frames"][1]["duration_ms"], 150)
        self.assertEqual(meta["frames"][1]["offset"], [2, 3])
        with self.assertRaises(ValueError):
            indexed.validate(dict(data, indexed=dict(transparent=13, reserved={"13": "#0000ff"})))


class OpticalDeliveryContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)

    def test_optical_validation_requires_unambiguous_sizes_and_asset_indices(self):
        self.assertIsNone(optical.validate({}))
        assets = ["foreground.png", "background.png", "mask.png"]
        step = {"optical_sizes": [4, 2048, {"size": 11, "inset": 4, "offset": [10, -10],
                                           "foreground": 1, "background": 2, "mask": 3}],
                "optical_inputs": assets}
        self.assertIsNone(optical.validate(step))
        self.assertEqual(list(optical.boxes(step))[0], {"size": 4})
        for opts, error in (
            ({"optical_inputs": "input.png"}, "optical_inputs must list images"),
            ({"optical_inputs": [9]}, "optical_inputs must list images"),
            ({"optical_inputs": [""]}, "optical_inputs must list images"),
            ({"optical_sizes": []}, "needs a list"),
            ({"optical_sizes": "16"}, "needs a list"),
            ({"optical_sizes": [True]}, "expected optical size"),
            ({"optical_sizes": [{"size": 8, "extra": 1}]}, "expected optical size"),
            ({"optical_sizes": [3]}, "4..2048"),
            ({"optical_sizes": [2049]}, "4..2048"),
            ({"optical_sizes": [8, 8]}, "unique integers"),
            ({"optical_sizes": [{"size": 5, "inset": 3}]}, "inset must leave"),
            ({"optical_sizes": [{"size": 5, "inset": False}]}, "inset must leave"),
            ({"optical_sizes": [{"size": 5, "offset": [1, 2, 3]}]}, "two integer pixel shifts"),
            ({"optical_sizes": [{"size": 5, "offset": (1, 2)}]}, "two integer pixel shifts"),
            ({"optical_sizes": [{"size": 5, "offset": [False, 0]}]}, "two integer pixel shifts"),
            ({"optical_sizes": [{"size": 5, "offset": [0, -5]}]}, "two integer pixel shifts"),
            ({"optical_sizes": [{"size": 5, "foreground": 0}]}, "foreground must reference"),
            ({"optical_sizes": [{"size": 5, "background": 4}]}, "background must reference"),
            ({"optical_sizes": [{"size": 5, "mask": True}]}, "mask must reference"),
        ):
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, error):
                optical.validate(dict(step, **opts))
        with self.assertRaisesRegex(ValueError, "needs a list"):
            optical.validate({"optical_inputs": assets})

    def test_optical_companions_describe_delivered_directory_and_internal_layers(self):
        self.assertEqual(optical.outputs({}), {})
        step = {"optical_sizes": [9, {"size": 15, "mask": 1}]}
        files = {"optical": "directory", "optical/metrics.json": "metadata"}
        files.update({f"optical/{size}-{layer}.png": "image" for size in (9, 15)
                      for layer in ("icon", "foreground", "background")})
        files["optical/15-mask.png"] = "image"
        self.assertEqual(optical.outputs(step), files)
        self.assertEqual(optical.companions(step),
                         {k: {"type": v, "deliver": k == "optical"} for k, v in files.items()})

    def test_optical_metrics_include_closed_counters_stroke_and_alpha_weighted_anchor(self):
        image = Image.new("RGBA", (9, 9))
        draw = ImageDraw.Draw(image)
        draw.rectangle((2, 2, 7, 7), outline=(20, 50, 90, 255))
        image.putpixel((0, 0), (20, 50, 90, 128))
        self.assertEqual(optical.holes(np.asarray(image.getchannel("A")) >= 128), 1)
        metrics = optical.measure(image, 2)
        drift = (255 * 20 * .5 - 128 * 4) / (255 * 20 + 128)
        np.testing.assert_allclose(metrics.pop("anchor_drift_px"), [drift, drift], rtol=0, atol=1e-12)
        self.assertEqual(metrics, {"holes": 1, "lost_holes": 1, "minimum_stroke_px": 1., "bounds": (0, 0, 8, 8)})
        self.assertEqual(optical.measure(Image.new("RGBA", (8, 8)), 2),
                         {"holes": 0, "lost_holes": 2, "minimum_stroke_px": 0, "bounds": None,
                          "anchor_drift_px": None})

    def test_optical_export_persists_unmasked_foreground_and_exact_clipping(self):
        source = Image.new("RGBA", (3, 5), (210, 45, 90, 255))
        foreground = Image.new("RGBA", (2, 6), (34, 198, 50, 255))
        background = Image.new("RGBA", (8, 3), (19, 27, 110, 255))
        mask = Image.new("RGBA", (8, 8), (13, 20, 90, 255))
        alpha = np.full((8, 8), 255, np.uint8)
        alpha[:, 6:] = 0
        mask.putalpha(Image.fromarray(alpha))
        for name, art in (("fg", foreground), ("bg", background), ("mask", mask)):
            art.save(self.dest / f"{name}.png")
        large = {"size": 8, "offset": [3, -2], "inset": 1, "foreground": 1, "background": 2, "mask": 3}
        step = {"optical_inputs": ["fg.png", "bg.png", "mask.png"], "optical_sizes": [7, large]}
        optical.export(step, source, self.dest, self.dest.joinpath)
        folder = self.dest / "optical"
        text = (folder / "metrics.json").read_text()
        self.assertTrue(text.startswith('[\n  {\n    "size": 7'))
        self.assertEqual(json.loads(text), [
            {"size": 7, "source_holes": 0, "canvas_clipped_px": 0., "mask_clipped_px": 0., "holes": 0,
             "lost_holes": 0, "minimum_stroke_px": 3., "anchor_drift_px": [-.5, 0.], "bounds": [1, 0, 5, 7]},
            dict(large, source_holes=0, canvas_clipped_px=2., mask_clipped_px=10., holes=0,
                 lost_holes=0, minimum_stroke_px=0, anchor_drift_px=None, bounds=None),
        ])
        for file, bounds, pixel in (("8-icon.png", (0, 0, 6, 8), (34, 198, 50, 0)),
                                     ("8-background.png", (0, 0, 8, 8), (19, 27, 110, 255)),
                                     ("8-foreground.png", (6, 0, 8, 5), (34, 198, 50, 255))):
            with self.subTest(file=file), Image.open(folder / file) as png:
                self.assertEqual((png.getbbox(), png.getpixel((6, 0))), (bounds, pixel))
        with Image.open(folder / "8-mask.png") as rendered:
            np.testing.assert_array_equal(rendered, alpha)
        with self.assertRaisesRegex(ValueError, "foreground is empty"):
            optical.export({"optical_sizes": [8]}, Image.new("RGBA", (4, 4)), self.dest, self.dest.joinpath)

    def test_optical_preserves_transparent_payload_and_counts_partial_mask_loss(self):
        shape = Image.new("RGBA", (19, 19))
        draw = ImageDraw.Draw(shape)
        draw.rectangle((4, 4, 10, 10), fill="red")
        draw.rectangle((0, 4, 4, 12), fill="red")
        self.assertEqual(optical.measure(shape, 0)["minimum_stroke_px"], 5.)
        icon = Image.new("RGBA", (6, 6), (223, 120, 67, 255))
        icon.putpixel((3, 3), (17, 29, 31, 0))
        mask = Image.new("L", (6, 6), 128)
        mask.save(self.dest / "mask.png")
        step = {"optical_inputs": ["mask.png"], "optical_sizes": [{"size": 6, "mask": 1}]}
        optical.export(step, icon, self.dest, self.dest.joinpath)
        folder = self.dest / "optical"
        with Image.open(folder / "6-foreground.png") as foreground:
            self.assertEqual(foreground.getpixel((3, 3)), (17, 29, 31, 0))
            self.assertEqual(foreground.getpixel((0, 0)), (223, 120, 67, 255))
        row, = json.loads((folder / "metrics.json").read_text())
        self.assertAlmostEqual(row["mask_clipped_px"], 35 * 127 / 255, places=12)

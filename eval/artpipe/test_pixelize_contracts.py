"""Pixelize palette, sampling and indexed delivery contracts on tiny images."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import pixelize


class PixelizeContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_preflight_accepts_exact_size_and_seed_limits_and_validates_indexed_settings(self):
        self.assertEqual(pixelize._parse({})["colors"], 16)
        self.assertEqual(pixelize._parse({})["alpha_threshold"], 128)
        for size, expected in ((1, 1), (2048, 2048), ([1, 2048], (1, 2048))):
            with self.subTest(size=size):
                cfg = pixelize._parse({"size": size, "colors": 1, "seed": 0})
                self.assertEqual((cfg["size"], cfg["colors"], cfg["seed"]), (expected, 1, 0))
        self.assertEqual(pixelize._parse({"colors": 256, "seed": 2**63 - 1})["colors"], 256)
        for inp, reason in (
            ([], "pixelize job must be a mapping"),
            ({"seed": 2**63}, "seed must be a nonnegative 63-bit integer"),
            ({"size": 2049}, "size must be an integer in 1..2048 or [width, height]"),
            ({"size": [1, 1, 1]}, "size must be an integer in 1..2048 or [width, height]"),
            ({"palette": ["#000000"] * 1025}, "palette list must contain 1..1024 #rrggbb colors"),
            ({"palette": ["bad"]}, "palette entry must be a #rrggbb hex string"),
            ({"palette": 1}, "palette must be a nonempty list of #rrggbb colors or a file path"),
            ({"outline": "red"}, "outline must be a #rrggbb hex string"),
            ({"indexed": {"transparent": 256}}, "indexed needs a transparent byte and reserved slot map"),
        ):
            with self.subTest(inp=inp), self.assertRaises(ValueError) as caught:
                pixelize.validate(inp)
            self.assertEqual(str(caught.exception), reason)

    def test_palette_files_keep_order_deduplicate_and_reject_invalid_channels(self):
        source = self.root / "swatches.txt"
        source.write_text("# palette\n; note\nAA00FF\n#AA00ff\n010203\n")
        self.assertEqual(pixelize.load_palette_file(source), ["#aa00ff", "#010203"])
        gpl = self.root / "colors.gpl"
        gpl.write_text("GIMP Palette\nColumns: 3\nName: sample\n0 255 0 Green\n255 0 255 Magenta\n255 255 0 Yellow\n")
        self.assertEqual(pixelize.load_palette_file(gpl), ["#00ff00", "#ff00ff", "#ffff00"])
        for line in ("256 0 0", "0 0 256", "0 -1 0", "0 256 0"):
            gpl.write_text(f"GIMP Palette\n{line}\n")
            with self.subTest(line=line), self.assertRaises(ValueError) as caught:
                pixelize.load_palette_file(gpl)
            self.assertEqual(str(caught.exception), f"invalid RGB channel in GPL palette: {line!r}")
        too_many = self.root / "many.hex"
        too_many.write_text("\n".join(f"#{i:06x}" for i in range(1025)))
        with self.assertRaisesRegex(ValueError, "^palette file exceeds 1024 unique colors$"):
            pixelize.load_palette_file(too_many)
        wrong = self.root / "unsupported.csv"
        with self.assertRaisesRegex(ValueError, "^unsupported palette file format"):
            pixelize.load_palette_file(wrong)
        bad = self.root / "swatch.json"
        bad.write_text('{"unexpected": true}')
        with self.assertRaisesRegex(ValueError, "^JSON palette must be a list or an object with 'palette'/'colors'$"):
            pixelize.load_palette_file(bad)
        source.write_text("invalid line\n")
        with self.assertRaisesRegex(ValueError, "^invalid palette line: 'invalid line'$"):
            pixelize.load_palette_file(source)
        source.write_text("; comment only\n")
        with self.assertRaisesRegex(ValueError, r"^palette file contains no valid colors: swatches.txt$"):
            pixelize.load_palette_file(source)

    def test_png_palette_prefers_visible_colors_but_falls_back_for_all_transparent(self):
        path = self.root / "swatch.png"
        image = Image.new("RGBA", (3, 1), (10, 20, 30, 0))
        image.putpixel((1, 0), (40, 50, 60, 128))
        image.putpixel((2, 0), (40, 50, 60, 255))
        image.save(path)
        self.assertEqual(pixelize.load_palette_file(path), ["#28323c"])
        image.putalpha(Image.new("L", image.size, 0))
        image.save(path)
        self.assertEqual(pixelize.load_palette_file(path), ["#0a141e", "#28323c"])

    def test_default_sampling_refines_only_opaque_pixels_and_keeps_matte_pixels(self):
        rgba = np.array([[[101, 1, 3, 128], [33, 2, 7, 0]]], np.uint8)
        original = pixelize.downscale_grid
        with patch.object(pixelize, "downscale_grid", wraps=original) as down, \
                patch.object(pixelize, "kmeans_oklab_palette", return_value=np.array([[170, 1, 3]], np.uint8)) as fit:
            result, data = pixelize.pixelize_array(rgba, size=[2, 1])
        self.assertEqual(down.call_args.kwargs, {"sampler": "mode", "alpha_threshold": 128, "defringe": True})
        self.assertEqual((fit.call_args.args[1], fit.call_args.kwargs), (16, {"seed": 42}))
        np.testing.assert_array_equal(fit.call_args.args[0], [[101, 1, 3]])
        self.assertEqual(data["colors_used"], ["#aa0103"])
        np.testing.assert_array_equal(result, [[[170, 1, 3, 255], [0, 0, 0, 0]]])
        image = np.array([[[102, 100, 50, 128], [102, 100, 50, 255]]], np.uint8)
        result = pixelize.quantize_oklab(image, np.array([[0, 0, 0]], np.uint8))
        np.testing.assert_array_equal(result, [[[0, 0, 0, 0], [0, 0, 0, 255]]])
        with self.assertRaisesRegex(ValueError, r"^expected non-empty \(H, W, 4\) uint8 RGBA array$"):
            pixelize.pixelize_array(np.zeros((2, 4, 3), np.uint8))

    def test_entry_delivers_exact_palette_preview_and_indexed_pixels(self):
        data = np.zeros((3, 5, 4), np.uint8)
        data[1, 2] = [255, 0, 0, 255]
        Image.fromarray(data).save(self.root / "source.png")
        pal = self.root / "colors.txt"
        pal.write_text("#ff0000\n")
        job = {"input": "source.png", "palette": pal.name, "size": [5, 3], "outline": "#12ffff",
               "indexed": {"transparent": 7}, "upscale": 2, "seed": 11}
        dest = self.root / "output"
        dest.mkdir()
        path = pixelize.pixelize(job, dest, self.root.joinpath, None)
        self.assertEqual(path.name, "pixel.png")
        meta = json.loads((dest / "pixelize.json").read_text())
        self.assertEqual({key: meta[key] for key in (
            "image", "size", "source_size", "source_mode", "palette_source", "palette", "colors_used", "outline",
            "upscale", "preview", "preview_size", "seed",
        )}, {
            "image": "pixel.png", "size": {"w": 5, "h": 3}, "source_size": {"w": 5, "h": 3}, "source_mode": "RGBA",
            "palette_source": "colors.txt", "palette": ["#ff0000"], "colors_used": ["#12ffff", "#ff0000"], "outline": "#12ffff",
            "upscale": 2, "preview": "preview.png", "preview_size": {"w": 10, "h": 6}, "seed": 11,
        })
        original = Image.open(path)
        self.addCleanup(original.close)
        self.assertEqual([original.getpixel(at) for at in [(0, 0), (2, 0), (2, 1), (3, 2)]],
                         [(0, 0, 0, 0), (18, 255, 255, 255), (255, 0, 0, 255), (0, 0, 0, 0)])
        with Image.open(dest / "preview.png") as preview:
            self.assertEqual((preview.size, preview.getpixel((4, 2))), ((10, 6), (255, 0, 0, 255)))
        with Image.open(dest / "cels/0000.png") as indexed:
            self.assertEqual((indexed.mode, indexed.getpixel((0, 0))), ("P", 7))
            self.assertEqual(indexed.convert("RGBA").tobytes(), original.tobytes())
        receipt = json.loads((dest / "cels/timeline.json").read_text())
        self.assertEqual(receipt["palette"]["0"], [255, 0, 0, 255])
        self.assertEqual(receipt["palette"]["7"], [0, 0, 0, 0])

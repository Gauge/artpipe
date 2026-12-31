"""Exact packer placement, edge pixels and atlas delivery contracts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import atlaspack as atlas


def items(*sizes):
    return [{"index": i, "filename": f"{i}.png", "tw": w, "th": h} for i, (w, h) in enumerate(sizes)]


class AtlaspackContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_options_and_small_dimensions_include_exact_limits(self):
        self.assertEqual(atlas._parse_options({})["max_size"], (2048, 2048))
        self.assertTrue(atlas._is_pow2(1))
        self.assertFalse(atlas._is_pow2(0))
        self.assertEqual([atlas._next_pow2(n) for n in (0, 1, 2, 3, 17)], [1, 1, 2, 4, 32])
        self.assertEqual(atlas._parse_max_size([1, 2049]), (1, 2049))
        self.assertEqual(atlas._parse_max_size([3, 1]), (3, 1))
        for spec in ([0, 4], [4, 0], [16385, 4]):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "^max_size dimensions must be integers in 1..16384$"):
                atlas._parse_max_size(spec)
        for job, text in (
            ({"trim_alpha": 255}, "^trim_alpha must be an integer in 0..254$"),
            ({"max_size": [7, 6]}, "^max_size 7x6 is too small"),
            ({"max_size": [6, 7]}, "^max_size 6x7 is too small"),
        ):
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, text):
                atlas.validate(job)
        atlas.validate({"max_size": 7})
        for flag, value in (("texturepacker", "array"), ("ktx2", True), ("image_formats", ["webp"])):
            with patch("webformats.validate_delivery_options") as validate:
                atlas.validate({flag: value})
            validate.assert_called_once_with({flag: value})

    def test_maxrects_fit_rotation_and_remaining_strips(self):
        bin_ = atlas.MaxRectsBin(7, 5)
        self.assertIsNone(bin_.insert(5, 7))
        self.assertEqual(bin_.insert(4, 3), (0, 0, 4, 3, False))
        self.assertEqual(bin_.free_rects, [(4, 0, 3, 5), (0, 3, 7, 2)])
        self.assertEqual(bin_.insert(3, 5), (4, 0, 3, 5, False))
        self.assertEqual(bin_.free_rects, [(0, 3, 4, 2)])
        self.assertEqual(bin_.insert(4, 2), (0, 3, 4, 2, False))
        self.assertEqual(bin_.free_rects, [])
        self.assertEqual(atlas.MaxRectsBin(3, 8, allow_rotation=True).insert(8, 3), (0, 0, 3, 8, True))
        self.assertEqual(atlas.MaxRectsBin(1, 1).insert(1, 1), (0, 0, 1, 1, False))
        for w, h in ((0, 1), (1, 0)):
            with self.assertRaisesRegex(ValueError, "^bin dimensions must be positive$"):
                atlas.MaxRectsBin(w, h)

    def test_free_rectangles_are_pruned_sorted_and_keep_noncontained_rectangles(self):
        rects = [(5, 2, 5, 3), (0, 0, 8, 1), (0, 0, 8, 1), (2, 0, 2, 1),
                 (6, 2, 3, 3), (4, 4, 4, 2), (7, 1, 3, 3)]
        self.assertEqual(atlas._prune_free_rects(rects),
                         [(0, 0, 8, 1), (7, 1, 3, 3), (5, 2, 5, 3), (4, 4, 4, 2)])

    def test_page_placements_respect_padding_and_power_of_two_size(self):
        layout = atlas.pack_rects(items((5, 1), (1, 3)), max_size=(16, 16), extrude=1, padding=1,
                                  power_of_two=True, allow_rotation=True)
        self.assertEqual(layout, [{"page": 0, "w": 8, "h": 16, "placements": [
            {"index": 0, "ex": 1, "ey": 1, "fx": 2, "fy": 2, "fw": 1, "fh": 5, "rotated": True},
            {"index": 1, "ex": 1, "ey": 9, "fx": 2, "fy": 10, "fw": 1, "fh": 3, "rotated": False},
        ]}])
        with self.assertRaisesRegex(ValueError, r"^frame '0.png' \(index 0, trimmed 9x2, needs 9x2 with extrude=0 and padding=0\) exceeds max_size 4x4 even with rotation$"):
            atlas.pack_rects(items((9, 2)), max_size=(4, 4), extrude=0, padding=0, allow_rotation=True)
        self.assertEqual(atlas._page_filenames(1), ["atlas.png"])
        self.assertEqual(atlas._page_filenames(2), ["atlas-00.png", "atlas-01.png"])
        self.assertEqual(atlas._page_filenames(101)[0], "atlas-000.png")
        self.assertEqual(atlas._page_filenames(103)[-1], "atlas-102.png")
        rotation = atlas.pack_rects(items((6, 4)), max_size=(4, 6), extrude=0, padding=0, allow_rotation=True)
        self.assertEqual(rotation, [{"page": 0, "w": 4, "h": 6, "placements": [
            {"index": 0, "ex": 0, "ey": 0, "fx": 0, "fy": 0, "fw": 4, "fh": 6, "rotated": True},
        ]}])
        with self.assertRaisesRegex(ValueError, "exceeds max_size 2048x2048"):
            atlas.pack_rects(items((1, 2049)), extrude=0, padding=0)
        with self.assertRaisesRegex(ValueError, "^frames must be a list of image paths$"):
            atlas._load_paths({"frames": "source.png"}, Path)

    def test_page_shrinking_chooses_smallest_known_layouts(self):
        for sizes, cap, extrude, padding, rotate, expected in (
            ([(10, 3), (10, 5), (2, 5), (7, 6), (5, 2), (6, 5)], (24, 29), 2, 1, False, [(19, 29), (13, 19)]),
            ([(3, 11), (8, 2), (9, 12), (8, 1)], (25, 19), 1, 0, True, [(21, 19)]),
            ([(10, 6), (4, 9), (12, 9), (1, 5)], (35, 34), 1, 3, False, [(27, 31)]),
            ([(8, 5), (11, 6), (3, 9), (12, 9), (4, 8), (11, 1), (3, 12), (8, 10)],
             (30, 32), 1, 2, False, [(25, 31), (22, 25)]),
            ([(10, 12), (7, 1), (12, 9), (12, 5), (11, 2), (6, 6), (2, 8), (4, 4)],
             (21, 31), 1, 1, False, [(21, 28), (20, 30)]),
            ([(6, 4), (13, 8), (1, 8), (18, 10), (18, 5), (12, 19), (17, 11), (16, 3)],
             (74, 68), 2, 7, False, [(65, 59), (60, 26)]),
        ):
            with self.subTest(cap=cap):
                pages = atlas.pack_rects(items(*sizes), max_size=cap, extrude=extrude, padding=padding,
                                         allow_rotation=rotate)
                self.assertEqual([(page["w"], page["h"]) for page in pages], expected)
                self.assertEqual(sorted(row["index"] for page in pages for row in page["placements"]),
                                 list(range(len(sizes))))

    def test_rotation_scoring_and_tight_packing_select_exact_coordinates(self):
        pages = atlas.pack_rects(items((6, 7), (9, 3), (1, 4), (2, 1), (8, 7), (8, 2), (11, 12), (11, 5), (3, 8)),
                                 max_size=(32, 64), extrude=3, padding=0, power_of_two=True, allow_rotation=True)
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["placements"][0], {"index": 6, "ex": 0, "ey": 0, "fx": 3, "fy": 3,
                                                       "fw": 12, "fh": 11, "rotated": True})
        compact = atlas.pack_rects(items((12, 7), (8, 3), (12, 12), (9, 2), (12, 11), (7, 9)),
                                   max_size=(35, 21), extrude=1, padding=0)
        self.assertEqual(compact[0]["placements"][2], {"index": 3, "ex": 0, "ey": 14, "fx": 1, "fy": 15,
                                                         "fw": 9, "fh": 2, "rotated": False})

    def test_atlas_trims_exact_alpha_rotates_extrudes_and_dispatches_delivery(self):
        source = Image.new("RGBA", (8, 4))
        colors = [(140, 5, 6, 200), (70, 80, 9, 255), (4, 20, 230, 255), (31, 91, 75, 255)]
        for i, color in enumerate(colors):
            source.putpixel((i + 2, 1), color)
        source.putpixel((0, 0), (170, 90, 50, 127))
        source.save(self.root / "frame.png")
        empty = Image.new("RGBA", (1, 3), (12, 34, 56, 127))
        empty.save(self.root / "empty.png")
        step = {"frames": ["frame.png", "empty.png"], "max_size": [4, 7], "trim_alpha": 127,
                "extrude": 1, "padding": 0, "allow_rotation": True, "preview": False,
                "texturepacker": "array", "image_formats": ["webp"], "fps": 16}
        with patch("webformats.write_texturepacker") as texture, patch("webformats.emit_image_companions") as companions:
            path = atlas.atlaspack(step, self.root, self.root.joinpath, None)
        self.assertEqual(path, self.root / "atlas.json")
        text = path.read_text()
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        first, second = data["frames"]
        self.assertEqual(first, {"filename": "frame.png", "page": 0, "frame": {"x": 1, "y": 1, "w": 1, "h": 4},
                                 "spriteSourceSize": {"x": 2, "y": 1, "w": 4, "h": 1},
                                 "sourceSize": {"w": 8, "h": 4}, "sourceOffset": {"x": 2, "y": 1},
                                 "pivot": {"x": .5, "y": .5}, "duration": 62, "rotated": True, "trimmed": True})
        self.assertEqual(second["spriteSourceSize"], {"x": 0, "y": 0, "w": 1, "h": 1})
        self.assertEqual((second["trimmed"], second["duration"]), (True, 63))
        self.assertEqual((data["meta"]["trim_alpha"], data["meta"]["rotation"]), (127, "cw90"))
        self.assertEqual(texture.call_args.args, (data, self.root))
        texture.assert_called_once_with(data, self.root, primary_name="atlas.tp.json", array_name="atlas.tp-array.json",
                                        layout="array", clip_name=None)
        for page in data["meta"]["pages"]:
            companions.assert_any_call(step, self.root / page["image"], color_space="srgb")
        self.assertEqual(companions.call_count, len(data["meta"]["pages"]))
        with Image.open(self.root / data["meta"]["image"]) as image:
            pixels = np.asarray(image)
            np.testing.assert_array_equal(pixels[:6, 0], [colors[0], *colors, colors[-1]])
            np.testing.assert_array_equal(pixels[:6, 0], pixels[:6, 2])
        only_companions = {key: value for key, value in step.items() if key != "texturepacker"}
        with patch("webformats.emit_image_companions") as companions:
            atlas.atlaspack(only_companions, self.root, self.root.joinpath, None)
        self.assertGreater(companions.call_count, 0)

    def test_preview_pivot_untrimmed_origin_and_empty_single_pixel_frame(self):
        image = Image.new("RGBA", (2, 2), (170, 26, 0, 255))
        image.save(self.root / "small.png")
        sheet = Image.new("RGBA", (5, 4), (70, 90, 130, 255))
        sheet.save(self.root / "big.png")
        Image.new("RGBA", (1, 1)).save(self.root / "transparent.png")
        args = {"frames": ["small.png", "big.png", "transparent.png"], "pivot": [.75, .25],
                "extrude": 0, "padding": 0, "max_size": [9, 9], "loop": False,
                "durations_ms": [30, 60, 90]}
        saved = []
        original_save = Image.Image.save

        def save(image, path, *positional, **options):
            if Path(path).suffix == ".webp":
                saved.append(options)
            return original_save(image, path, *positional, **options)

        with patch.object(Image.Image, "save", save):
            path = atlas.atlaspack(args, self.root, self.root.joinpath, None)
        self.assertEqual((saved[0]["duration"], saved[0]["method"], saved[0]["lossless"]), ([30, 60, 90], 2, True))
        data = json.loads(path.read_text())
        self.assertEqual([row["trimmed"] for row in data["frames"]], [False, False, False])
        with Image.open(self.root / "preview.webp") as preview:
            self.assertEqual((preview.size, preview.info["loop"], preview.n_frames), ((5, 4), 1, 3))
            self.assertEqual(preview.getpixel((2, 0)), (170, 26, 0, 255))
            self.assertEqual(preview.getpixel((1, 0))[3], 0)
            self.assertEqual(preview.getpixel((2, 2))[3], 0)

    def test_initial_bins_do_not_spend_trailing_padding_twice(self):
        for size, cap in (((4, 6), (10, 8)), ((6, 4), (8, 10))):
            # The frames fit only on separate pages once both margins are charged.
            with self.subTest(cap=cap):
                pages = atlas.pack_rects(items(size, size), max_size=cap, extrude=0, padding=1)
                self.assertEqual(len(pages), 2)
                self.assertEqual([(page["w"], page["h"]) for page in pages],
                                 [(size[0] + 2, size[1] + 2)] * 2)

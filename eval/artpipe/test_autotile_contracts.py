"""Exact autotile masks, blend samples, packing and seam preview."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import autotile


class AutotileContracts(unittest.TestCase):
    def test_mask_validation_and_endpoint_options(self):
        for value in (-1, 256, False):
            with self.assertRaisesRegex(ValueError, r"^raw_mask must be an integer in 0\.\.255$"):
                autotile.gate_mask(value)
        with self.assertRaisesRegex(ValueError, "^autotile job must be a mapping$"):
            autotile.validate([])
        with self.assertRaisesRegex(ValueError, "^name must be a nonempty string$"):
            autotile.validate({"name": " "})
        with patch("autotile_edges.validate") as custom:
            autotile.validate({"edge_sources": {}})
            custom.assert_called_once_with({"edge_sources": {}})
            with self.assertRaisesRegex(ValueError, "^signatures need at least 5x5 to leave space between edge strips$"):
                autotile.validate({"mode": "custom", "tile_size": 4})
        self.assertEqual(autotile._parse({"tile_size": 2048})["tile_size"], (2048, 2048))

    def test_feather_and_mask_samples_preserve_exact_boundaries(self):
        full = autotile.tile_weight_mask(4, 4, 255)
        np.testing.assert_array_equal(full, np.ones((4, 4)))
        linear = autotile.tile_weight_mask(8, 8, 0, border=.5, corner_rule="round", feather="linear")
        np.testing.assert_allclose(linear[2, 2:6], [1 - np.sqrt(8) / 4, .5 - (np.sqrt(5) - 2) / 4,
                                                   .5 - (np.sqrt(5) - 2) / 4, 1 - np.sqrt(8) / 4])
        smooth = autotile.tile_weight_mask(8, 8, 0, border=.5, corner_rule="square")
        np.testing.assert_array_equal(smooth[2], [0, .15625, .5, .5, .5, .5, .15625, 0])
        hard = autotile.tile_weight_mask(8, 8, 0, border=.5, corner_rule="square", feather="hard")
        np.testing.assert_array_equal(hard[2], [0, 0, 1, 1, 1, 1, 0, 0])
        adjusted = autotile.tile_weight_mask(8, 8, 0, border=.5, corner_rule="square",
                                              feather="linear", custom_mask=np.full((8, 8), .75))
        np.testing.assert_array_equal(adjusted[2], [0, .375, .75, .75, .75, .75, .375, 0])
        clipped = autotile.tile_weight_mask(8, 8, 0, border=.5, corner_rule="square",
                                             feather="linear", custom_mask=np.full((8, 8), 2.))
        np.testing.assert_array_equal(clipped[1], [0, .5, .5, .5, .5, .5, .5, 0])
        with self.assertRaisesRegex(ValueError, "^unknown feather 'invalid'$"):
            autotile.tile_weight_mask(4, 4, 0, feather="invalid")
        with self.assertRaisesRegex(ValueError, "^custom mask dimensions must match tile dimensions$"):
            autotile.tile_weight_mask(4, 4, 0, custom_mask=np.zeros((3, 4)))

    def test_rgba_blending_and_mean_ignore_hidden_colors(self):
        base = np.array([[[250, 100, 0, 128], [200, 3, 7, 0], [160, 0, 0, 255]]], np.uint8)
        out = np.array([[[0, 25, 125, 64], [45, 93, 99, 0], [0, 0, 180, 255]]], np.uint8)
        blended = autotile._blend_rgba(base, out, np.array([[.5, .5, .25]]))
        np.testing.assert_array_equal(blended, [[[167, 75, 42, 96], [0, 0, 0, 0], [40, 0, 135, 255]]])
        self.assertEqual(autotile._mean_hex(base), "#cd3200")
        self.assertEqual(autotile._mean_hex(np.array([[[19, 39, 59, 0]]], np.uint8)), "#13273b")

    def test_preview_maps_expected_neighbour_bits_to_exact_cells(self):
        occupancy = [
            "00000000", "01011100", "00011110", "01110110", "01011100", "00000000",
        ]
        directions = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
        tiles = [Image.new("RGBA", (4, 5), (value, 0, 0, 255)) for value in range(256)]
        empty = Image.new("RGBA", (4, 5), (255, 0, 100, 255))
        preview = autotile._build_preview(tiles, empty, list(range(256)), "blob47")
        self.assertEqual(preview.size, (32, 30))
        for y, row in enumerate(occupancy):
            for x, active in enumerate(row):
                if active == "1":
                    mask = sum(1 << index for index, (dy, dx) in enumerate(directions)
                               if occupancy[y + dy][x + dx] == "1")
                    expected = (mask, 0, 0, 255)
                else:
                    expected = (255, 0, 100, 255)
                self.assertEqual(preview.getpixel((x * 4 + 1, y * 5 + 1)), expected)
        for size, expected in (((257, 2), (2048, 12)), ((2, 343), (16, 2048))):
            large = Image.new("RGBA", size, (10, 20, 30, 255))
            self.assertEqual(autotile._build_preview([large], large, [0] * 256, "blob47").size, expected)
        with patch.object(autotile, "_PREVIEW_GRID", ((1, 1), (1, 1))):
            border = autotile._build_preview(tiles, empty, list(range(256)), "blob47")
        self.assertEqual([border.getpixel(xy)[0] for xy in [(0, 0), (4, 0), (0, 5), (4, 5)]],
                         [28, 112, 7, 193])

    def test_packing_preserves_default_columns_margins_extrusion_and_budget(self):
        base = Image.new("RGBA", (4, 4), (10, 91, 81, 255))
        outside = Image.new("RGBA", (4, 4), (70, 31, 21, 255))
        result = autotile.compose_tileset(base, outside, mode="edge16", margin=2, spacing=4,
                                          extrude=True, preview=False)
        self.assertEqual(result["meta"]["columns"], 4)
        self.assertEqual(result["meta"]["extrude_px"], 2)
        self.assertEqual(result["sheet"].size, (32, 32))
        self.assertEqual(result["sheet"].getpixel((0, 0)), (70, 31, 21, 255))
        self.assertEqual(result["sheet"].getpixel((27, 27)), (10, 91, 81, 255))
        self.assertEqual(result["sheet"].getpixel((31, 31)), (70, 31, 21, 255))
        first = result["meta"]["tiles"][0]
        self.assertEqual(first["rect"], {"x": 2, "y": 2, "w": 4, "h": 4})
        cfg = {"mode": "edge16", "columns": None, "margin": 0, "spacing": 0,
               "name": "fixture", "border": .25, "feather": "linear", "extrude": False}
        with patch.object(Image, "new", return_value=Mock()) as create:
            autotile._assemble(cfg, (16384, 16384), 1, [])
        create.assert_called_once_with("RGBA", (16384, 16384), (0, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, "tileset 16385x16384 exceeds"):
            autotile._assemble(cfg, (16385, 16384), 1, [])
        single = autotile.compose_tileset(base, outside, mode="edge16", columns=1, margin=1,
                                          spacing=2, extrude=True, preview=False)
        self.assertEqual(single["meta"]["columns"], 1)
        self.assertEqual(single["meta"]["extrude_px"], 1)
        self.assertEqual(single["sheet"].getpixel((0, 0)), (70, 31, 21, 255))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base.save(root / "base.png")
            outside.save(root / "outside.png")
            path = autotile.autotile({"input": "base.png", "transition": "outside.png", "mode": "edge16",
                                      "preview": False}, root / "nested" / "output", root.joinpath, None)
            self.assertEqual(path.name, "tileset.png")
            self.assertEqual(json.loads(path.with_name("autotile.json").read_text())["tile_count"], 16)

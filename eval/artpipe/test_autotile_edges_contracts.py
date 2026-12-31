"""Named-edge autotile validation, materialization and legal-pair previews."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import autotile
import autotile_edges as edge


class NamedEdgeContracts(unittest.TestCase):
    def test_nested_paths_and_validation_report_precise_boundaries(self):
        edges = {"N": "road", "E": "base", "S": "road", "W": "transition"}
        job = {"edge_sources": {"road": {"input": "road.png"}},
               "signatures": [{"edges": edges, "mask": "stroke.png",
                               "variants": [{"transition": "alt.png"}, {"input": "base.png", "mask": "cutout.png"}]}]}
        self.assertEqual([(row[key], key) for row, key in edge.paths(job)], [
            ("road.png", "input"), ("stroke.png", "mask"), ("alt.png", "transition"),
            ("base.png", "input"), ("cutout.png", "mask"),
        ])
        for bad, detail in (
            ({"edge_sources": []}, "edge_sources maps labels to {input, side?}"),
            ({"edge_sources": {" ": {"input": "road.png"}}}, "Use nonempty edge labels other than base and transition"),
            ({"edge_sources": {"road": {"input": "road.png", "extra": True}}},
             "Each edge source needs input and optionally side N, E, S or W"),
            ({"signatures": [{"edges": edges, "extra": True}]}, "Use {edges, mask?, variants?} in signatures"),
            ({"signatures": [{"edges": dict(edges, N="missing")}]},
             "Supply N, E, S, W edges using base, transition or names in edge_sources"),
            ({"signatures": [{"edges": edges, "mask": False}]}, "Expected an image path for mask"),
            ({"signatures": [{"edges": edges, "variants": 0}]}, "variants must be a positive count or a nonempty list of overrides"),
            ({"signatures": [{"edges": edges, "variants": [{"mask": "cut.png"}]}], "edge_sources": {}},
             "Supply N, E, S, W edges using base, transition or names in edge_sources"),
            ({"signatures": [{"edges": edges, "variants": [{"transition": "alt.png"}]}]},
             "A variant transition needs a mask for the interior"),
        ):
            with self.subTest(bad=bad):
                edited = dict(job, **bad)
                with self.assertRaises(ValueError) as caught:
                    list(edge.paths(edited))
                self.assertEqual(str(caught.exception), detail)
        edge.validate({"signatures": [{"edges": dict.fromkeys("NESW", "base"), "variants": 1}]})

    def test_feather_keeps_two_exact_edge_rows_and_distinguishes_midpoint(self):
        size = 12
        strip = np.full((5, size, 4), [200, 40, 20, 255], dtype=np.uint8)
        base = np.full((size, size, 4), [100, 40, 20, 255], dtype=np.uint8)
        assignment = dict.fromkeys("NESW", "base")
        for kind, expected in (
            ("linear", [200, 200, 175, 150, 125, 100]),
            ("smooth", [200, 200, 184, 150, 116, 100]),
            ("hard", [200, 200, 200, 200, 100, 100]),
        ):
            with self.subTest(kind=kind):
                pixels = base.copy()
                edge._fit(pixels, assignment, {("horizontal", "base"): strip, ("vertical", "base"): strip}, kind)
                np.testing.assert_array_equal(pixels[:6, 6, 0], expected)
        strips = {("horizontal", "base"): strip.copy(), ("vertical", "base"): strip.copy()}
        self.assertEqual(edge._corners(strips, [{"edges": assignment}]), [])

    def test_preview_draws_ordered_pairs_and_caps_the_large_thumbnail(self):
        w, h = 6, 7
        tiles = [Image.new("RGBA", (w, h), (i, 50, 90, 255)) for i in range(16)]
        fallback = Image.new("RGBA", (1, 1), (17, 3, 6, 255))
        pairs = [{"sides": "EW" if i < 4 else "SN", "pairs": 1, "first": [i, i + 1], "second": [i + 2, i + 3]}
                 for i in range(9)]
        pairs.insert(0, {"sides": "EW", "pairs": 0, "first": [], "second": []})
        out = edge._preview(tiles, pairs, fallback)
        self.assertEqual(out.size, (40, 44))
        for i in range(4):
            self.assertEqual([out.getpixel((x, 2 + i * 11))[0] for x in (4, 10)], [i, i + 3])
        for i in range(4):
            self.assertEqual([out.getpixel((22 + i % 2 * 10, y))[0] for y in (4 + i // 2 * 22, 11 + i // 2 * 22)],
                             [4 + i, 7 + i])
        self.assertEqual(out.getpixel((3, 2)), (0, 0, 0, 0))
        self.assertEqual(edge._preview(tiles, [], fallback).getpixel((0, 0)), (17, 3, 6, 255))
        wide = Image.new("RGBA", (1030, 20), (1, 2, 3, 255))
        self.assertEqual(edge._preview([wide], [{"sides": "EW", "pairs": 1, "first": [0], "second": [0]}], fallback).size,
                         (2048, 24))

    def test_hard_preview_downscale_preserves_pixel_palette(self):
        yy, xx = np.mgrid[:16, :16]
        rgba = np.where(
            ((xx + yy) % 2)[..., None],
            np.array([200, 100, 50, 255], dtype=np.uint8),
            np.array([10, 20, 30, 255], dtype=np.uint8),
        ).astype(np.uint8)
        base = Image.fromarray(rgba)
        outer = Image.new("RGBA", (16, 16), (1, 2, 3, 255))
        job = {"signatures": [{"edges": dict.fromkeys("NESW", "base")}],
               "tile_size": 1030, "feather": "hard", "preview": True}
        with tempfile.TemporaryDirectory() as tmp:
            result = edge.compose(job, autotile._parse(job), base, outer, None, Path(tmp).joinpath)
        self.assertIsNotNone(result["preview"])
        colors = {tuple(pixel) for pixel in np.asarray(result["preview"]).reshape(-1, 4).tolist()
                  if tuple(pixel) != (0, 0, 0, 0)}
        self.assertTrue(colors <= {(10, 20, 30, 255), (200, 100, 50, 255)}, sorted(colors)[:8])

    def test_compose_materializes_exact_seeded_offsets_mask_overrides_and_pair_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            size = (12, 12)
            data = np.zeros((12, 12, 4), dtype=np.uint8)
            data[:, :, 0] = np.arange(144, dtype=np.uint8).reshape(12, 12)
            data[:, :, 3] = 255
            base = Image.fromarray(data)
            outer = Image.new("RGBA", size, (180, 30, 50, 255))
            donor = Image.new("RGBA", size, (200, 60, 70, 255))
            donor.save(root / "road.png")
            Image.new("RGBA", size, (210, 90, 110, 255)).save(root / "alt.png")
            mask = Image.new("L", size, 255)
            mask.putpixel((6, 6), 0)
            mask.save(root / "stencil.png")
            Image.new("L", size, 255).save(root / "variant-mask.png")
            edges = {"N": "road", "E": "base", "S": "road", "W": "base"}
            job = {"edge_sources": {"road": {"input": "road.png"}}, "signatures": [
                {"edges": edges, "variants": 4},
                {"edges": edges, "mask": "stencil.png", "variants": [{"transition": "alt.png"}, {"mask": "variant-mask.png"}]},
            ], "seed": 9, "border": .4, "preview": True}
            result = edge.compose(job, autotile._parse(job), base, outer, None, root.joinpath)
            meta = result["meta"]
            self.assertEqual((meta["edge_depth"], meta["locked_depth"], meta["edge_labels"]), (5, 2, ["road", "base"]))
            self.assertEqual([item["offset"] for item in meta["tiles"]], [[0, 0], [4, 10], [6, 11], [0, 5], [0, 0], [0, 0]])
            self.assertEqual([(item["signature"], item["variant"]) for item in meta["tiles"]],
                             [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)])
            self.assertEqual(meta["edge_checks"], {
                "full": (12, 12), "half": (6, 6), "filter": "BOX", "channels": "RGBA", "legal_pairs": 72,
                "groups": [{"sides": sides, "label": label, "first": list(range(6)), "second": list(range(6)),
                            "pairs": 36, "exact_both": 36} for sides, label in (("EW", "base"), ("SN", "road"))],
            })
            tiles = result["tiles"]
            self.assertEqual([tile.getpixel((6, 6))[0] for tile in tiles], [78, 98, 84, 18, 210, 78])
            self.assertEqual(tiles[0].getpixel((0, 6)), (72, 0, 0, 255))
            self.assertEqual(tiles[4].getpixel((5, 6)), (77, 0, 0, 255))
            self.assertEqual(result["preview"].size, (48, 32))
            small = {"signatures": [{"edges": dict.fromkeys("NESW", "base")}], "preview": False, "border": .1}
            cfg = autotile._parse(small)
            single = edge.compose(small, cfg, base, outer, None, root.joinpath)
            self.assertIsNone(single.get("preview"))
            self.assertEqual(single["meta"]["edge_depth"], 2)
            with self.assertRaisesRegex(ValueError, "^signatures need at least 5x5"):
                edge.compose(small, cfg, Image.new("RGBA", (4, 5)), outer, None, root.joinpath)
            with self.assertRaisesRegex(ValueError, "^Custom masks, variants and edge sources must match the swatches$"):
                edge.compose(small, cfg, base, Image.new("RGBA", (10, 11)), None, root.joinpath)
            too_many = dict(small, signatures=[{"edges": dict.fromkeys("NESW", "base"), "variants": 145}])
            with self.assertRaisesRegex(ValueError, "^More variants than distinct swatch offsets$"):
                edge.compose(too_many, cfg, base, outer, None, root.joinpath)
            reversed_side = dict(job, edge_sources={"road": {"input": "road.png", "side": "W"}})
            donor.resize((12, 10)).save(root / "road.png")
            with self.assertRaisesRegex(ValueError, "^Length of road does not fit the horizontal edge$"):
                edge.compose(reversed_side, autotile._parse(reversed_side), base.resize((12, 10)),
                             outer.resize((12, 10)), None, root.joinpath)

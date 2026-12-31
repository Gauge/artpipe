"""Registered tile geometry, exact overlap pixels and offline refinement receipts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import refine
import upscale
import visual


class RefineContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(visual.profiles, "loader", return_value=lambda role: ["fixture-model", 0]))

    def test_refinement_validation_accepts_exact_bounds(self):
        refine.validate({"tile_size": 64, "overlap": 32, "context": 0, "target": [1, 1], "batch_size": 1})
        for job, message in (
            ({"tile_size": 63}, "Registered refinement needs tile_size >= 64"),
            ({"tile_size": "64"}, "Registered refinement needs tile_size >= 64"),
            ({"target": [1, 1]}, "Registered refinement needs tile_size >= 64"),
            ({"tile_size": 64, "context": -.5}, "Use nonnegative context and overlap <= half tile_size"),
            ({"tile_size": 64, "context": -1}, "Use nonnegative context and overlap <= half tile_size"),
            ({"tile_size": 64, "overlap": 33}, "Use nonnegative context and overlap <= half tile_size"),
            ({"tile_size": 64, "target": [0, 2]}, "Use target [width,height] in positive pixels or scale"),
            ({"tile_size": 64, "target": [2, 2], "scale": 2}, "Use target [width,height] in positive pixels or scale"),
            ({"tile_size": 64, "batch_size": 2}, "Tiled refinement accepts a single take"),
        ):
            with self.subTest(job=job), self.assertRaises(ValueError) as caught:
                refine.validate(job)
            self.assertEqual(str(caught.exception), message)

    def test_spans_cover_touching_edges_with_single_rois_and_exact_ramps(self):
        self.assertEqual(list(refine.spans(91, 64, 13, 5)), [(0, 64, 0, 69), (51, 91, 46, 91)])
        self.assertEqual(list(refine.spans(106, 64, 8, 5, (25, 89))), [(25, 89, 20, 94)])
        self.assertEqual(list(refine.spans(106, 64, 8, 5, (4, 10))), [(0, 64, 0, 69)])
        self.assertEqual(list(refine.spans(106, 64, 8, 5, (80, 100))), [(42, 106, 37, 106)])
        for options, expected in (
            ((0, 5, 8, 1.5, 2, False), [1., 1., 1., 1., 7 / 8, 5 / 8, 3 / 8, 1 / 8]),
            ((3, 8, 8, 1.5, 2, False), [1 / 8, 3 / 8, 5 / 8, 7 / 8, 1., 1., 1., 1.]),
            ((3, 8, 8, 1.5, 2, True), [1.] * 8),
            ((3, 8, 8, 1.5, 0, False), [1.] * 8),
        ):
            with self.subTest(options=options):
                np.testing.assert_allclose(refine.ramp(*options), expected, atol=1e-7)

    def test_model_source_preserves_opaque_identity_and_restores_source_alpha_after_bleed(self):
        opaque = Image.new("RGBA", (2, 1), (80, 100, 200, 255))
        with patch.object(upscale, "bleed", side_effect=AssertionError("opaque pixels need no bleed")):
            self.assertIs(refine._model_source(opaque), opaque)
        opaque.putpixel((1, 0), (220, 60, 70, 0))
        bled = refine._model_source(opaque)
        self.assertEqual(bled.get_flattened_data(), ((80, 100, 200, 255), (80, 100, 200, 0)))

    def test_upscale_aligns_contextual_crops_and_preserves_protection_and_seams(self):
        source = Image.new("RGBA", (70, 66), (18, 33, 71, 170))
        source.save(self.root / "source.png")
        protect = Image.new("RGBA", source.size, (0, 0, 0, 255))
        protect.paste((255, 255, 255, 255), (0, 0, 6, 66))
        protect.save(self.root / "protect.png")
        original_resize = Image.Image.resize
        samples = []
        colors = iter([(110, 0, 30), (0, 100, 0), (30, 50, 160), (140, 150, 50)])

        def render(graph):
            load = next(n["inputs"]["image"] for n in graph.values() if n["class_type"] == "LoadImage")
            with Image.open(load) as tile:
                self.assertEqual(tile.mode, "RGB")
                rendered = self.root / "sample.png"
                Image.new("RGBA", (tile.width * 2, tile.height * 2), (*next(colors), 255)).save(rendered)
            return rendered

        def resize(im, size, resample=None, box=None, *args, **kwargs):
            if box is not None and im.mode == "RGB":
                samples.append((size, box))
            return original_resize(im, size, resample, box, *args, **kwargs)

        job = {"input": "source.png", "kind": "upscale", "tile_size": 64, "anchor": False, "overlap": 16,
               "context": 3, "target": [103, 91], "seed": 2**63 - 2, "protect": "protect.png"}
        with patch.object(Image.Image, "resize", resize):
            path = refine.refine(job, self.root, self.root.joinpath, render)
        self.assertEqual(path.name, "upscaled.png")
        self.assertEqual([size for size, _ in samples], [(94, 88), (32, 88), (94, 25), (32, 25)])
        np.testing.assert_allclose([box for _, box in samples], [
            (0, 0, 127.7669902913, 127.6483516484), (6.5048543689, 0, 50, 127.6483516484),
            (0, 5.7362637363, 127.7669902913, 42), (6.5048543689, 5.7362637363, 50, 42),
        ], atol=1e-9)
        tile_bnds = [
            ([0, 0, 67, 66], [0, 0, 94, 88]), ([45, 0, 70, 66], [71, 0, 103, 88]),
            ([0, 45, 67, 66], [0, 66, 94, 91]), ([45, 45, 70, 66], [71, 66, 103, 91]),
        ]
        contents = (self.root / "tiles.json").read_text()
        self.assertEqual(contents.splitlines()[1], '  "source": [')
        tiles = json.loads(contents)
        self.assertEqual(tiles, {
            "source": [70, 66], "grid": [70, 66], "target": [103, 91],
            "tiles": [{"source": src, "target": target, "seed": (2**63 - 2 + i) % 2**63, "file": "sample.png"}
                      for i, (src, target) in enumerate(tile_bnds)],
            "overlap_pixels": 3853, "max_disagreement": 159,
        })
        self.assertEqual(json.loads((self.root / "upscale.json").read_text()), {
            "engine": "esrgan", "requested": "auto", "source": [70, 66], "size": [103, 91],
            "scale": [103 / 70, 91 / 66], "alpha": True, "tiles": 4, "anchor": False, "variant": "upscale",
        })
        coords = [(0, 0), (75, 20), (20, 80), (97, 90), (80, 80), (93, 87)]
        with Image.open(path) as image:
            self.assertEqual([image.getpixel(at) for at in coords], [
                source.resize((103, 91), Image.Resampling.LANCZOS).getpixel((0, 0)),
                (88, 20, 24, 170), (57, 33, 116, 170), (140, 150, 50, 170), (72, 74, 82, 170), (135, 147, 51, 170),
            ])
        for name, expected in (("coverage.png", [1, 2, 2, 1, 4, 4]), ("seams.png", [0, 110, 130, 0, 142, 159])):
            with Image.open(self.root / name) as image:
                self.assertEqual([image.getpixel(at) for at in coords], expected)

    def test_small_repair_uses_local_context_coordinates_and_retains_untouched_pixels(self):
        source = Image.new("RGBA", (78, 72), (31, 75, 127, 190))
        source.save(self.root / "source.png")
        mask = Image.new("L", source.size)
        mask.paste(255, (65, 62, 69, 66))
        mask.save(self.root / "mask.png")
        rendered = self.root / "paint.png"
        colors = np.zeros((40, 40, 3), dtype=np.uint8)
        colors[:, :, 0] = np.arange(40)[None, :]
        colors[:, :, 1] = np.arange(40)[:, None]
        colors[:, :, 2] = 77
        Image.fromarray(colors).save(rendered)
        job = {"input": "source.png", "kind": "inpaint", "mask": "mask.png", "tile_size": 64, "context": 3,
               "seed": 17, "engine": "sdxl"}
        with patch.object(visual, "repair_graph", return_value={"fixture": True}) as graph, \
                patch.object(visual, "work_size", return_value=(64, 48)) as work, \
                patch.object(refine, "ramp", wraps=refine.ramp) as ramp:
            path = refine.refine(job, self.root, self.root.joinpath, Mock(return_value=rendered))
        self.assertEqual(path.name, "retouched.png")
        work.assert_called_once_with(dict(job), "inpaint", (80, 80))
        self.assertEqual(graph.call_args.args[2], .8)
        self.assertEqual([item.args[-1] for item in ramp.call_args_list], [True, True])
        self.assertEqual(json.loads((self.root / "tiles.json").read_text())["tiles"], [
            {"source": [11, 5, 78, 72], "target": [14, 8, 78, 72], "seed": 17, "file": "paint.png"},
        ])
        with Image.open(path) as image:
            expected = Image.fromarray(colors).resize((80, 80), Image.Resampling.LANCZOS).getpixel((54, 57))
            self.assertEqual(image.getpixel((65, 62)), (*expected, 190))
            self.assertEqual(image.getpixel((64, 62)), (31, 75, 127, 190))
        with Image.open(self.root / "coverage.png") as coverage:
            self.assertEqual((coverage.getpixel((13, 8)), coverage.getpixel((14, 8))), (0, 1))

    def test_opaque_scale_records_grain_and_rejects_inconsistent_protect_size(self):
        source = Image.new("RGB", (2, 2), (5, 30, 10))
        source.save(self.root / "source.png")
        Image.new("L", (3, 2)).save(self.root / "protect.png")
        sample = self.root / "sample.png"
        source.save(sample)
        render = Mock(return_value=sample)
        job = {"kind": "upscale", "tile_size": 64, "input": "source.png", "seed": 9, "scale": .5,
               "anchor": False, "grain_patches": 1}
        with self.assertRaisesRegex(ValueError, "^protect must match source size$"):
            refine.refine(dict(job, protect="protect.png"), self.root, self.root.joinpath, render)
        with self.assertRaisesRegex(ValueError, "^Empty refinement target$"):
            refine.refine(dict(job, scale=.1), self.root, self.root.joinpath, render)
        grain = Mock()
        grain.apply.return_value = Image.new("RGBA", (1, 1), (101, 103, 111, 255))
        with patch("grain.Matcher", return_value=grain) as match:
            path = refine.refine(job, self.root, self.root.joinpath, render)
        self.assertEqual(match.call_args.args[1].size, (1, 1))
        self.assertEqual(grain.apply.call_args.args[0].getpixel((0, 0)), (5, 30, 10, 255))
        self.assertEqual(grain.apply.call_args.args[1].getpixel((0, 0)), 255)
        grain.write.assert_called_once_with(self.root)
        self.assertFalse(json.loads((self.root / "upscale.json").read_text())["alpha"])
        with Image.open(path) as image:
            self.assertEqual((image.size, image.getpixel((0, 0))), ((1, 1), (101, 103, 111, 255)))

    def test_interior_crop_stops_at_core_edge_and_applies_anchor_after_recombination(self):
        source = Image.new("RGBA", (130, 130), (5, 30, 10, 255))
        source.putpixel((3, 2), (5, 30, 10, 127))
        source.save(self.root / "source.png")
        rendered = self.root / "sample.png"
        seen = []
        resize = Image.Image.resize

        def inspect_resize(im, size, resample=None, box=None, *args, **kwargs):
            if box is not None:
                seen.append(box)
            return resize(im, size, resample, box, *args, **kwargs)

        def render(graph):
            load = next(n["inputs"]["image"] for n in graph.values() if n["class_type"] == "LoadImage")
            with Image.open(load) as tile:
                Image.new("RGB", tile.size, (40, 50, 60)).save(rendered)
            return rendered

        job = {"input": "source.png", "kind": "upscale", "tile_size": 64, "overlap": 16, "context": 3,
               "scale": 1, "seed": 4, "anchor": True}
        anchored = Image.new("RGB", source.size, (11, 21, 31))
        with patch.object(upscale, "anchor", return_value=anchored) as anchor, \
                patch.object(Image.Image, "resize", inspect_resize):
            path = refine.refine(job, self.root, self.root.joinpath, render)
        self.assertEqual(seen[4], (3., 3., 67., 67.))
        self.assertEqual(anchor.call_args.args[0].getpixel((3, 2)), (40, 50, 60))
        with Image.open(path) as image:
            self.assertEqual(image.getpixel((3, 2)), (11, 21, 31, 127))
        self.assertTrue(json.loads((self.root / "upscale.json").read_text())["alpha"])
        job.pop("context")
        refine.refine(dict(job, anchor=False), self.root, self.root.joinpath, render)
        self.assertEqual(json.loads((self.root / "tiles.json").read_text())["tiles"][4]["source"], [48, 48, 112, 112])

    def test_any_nonzero_requested_coverage_requires_a_tile(self):
        source = Image.new("RGB", (2, 2), (5, 30, 10))
        source.save(self.root / "source.png")
        Image.new("L", source.size, 254).save(self.root / "protect.png")
        job = {"input": "source.png", "kind": "upscale", "tile_size": 64, "scale": 1, "anchor": False,
               "protect": "protect.png", "seed": 4}
        with patch.object(refine, "spans", return_value=[]), \
                self.assertRaisesRegex(ValueError, "^Missing tile coverage$"):
            refine.refine(job, self.root, self.root.joinpath, Mock())

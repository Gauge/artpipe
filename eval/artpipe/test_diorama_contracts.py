"""Known-answer depth, projection and preview tests on synthetic images."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import diorama
import spatial


class DioramaContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = Image.new("RGBA", (12, 8), (81, 130, 196, 255))
        self.image.save(self.root / "source.png")
        self.enterContext(patch("main.api", side_effect=AssertionError("no live endpoint")))

    def test_removed_auto_fill_names_both_replacements(self):
        with self.assertRaisesRegex(ValueError, "fill=auto.*fill=cpu.*fill=inpaint"):
            diorama.validate({"fill": "auto", "input": "source.png"})

    def test_defaults_option_help_and_output_files(self):
        self.assertEqual(diorama.DEFAULTS["prompt"], "Continue the surrounding background.")
        self.assertEqual(diorama.OPTIONS["fov"], "vertical degrees")
        self.assertIn("depth", diorama.OPTIONS)
        self.assertIn("cuts", diorama.OPTIONS)
        self.assertEqual(list(diorama.models({"mode": "projection"})), [])
        self.assertEqual(list(diorama.models({"masks": ["mask.png"]})), [])
        self.assertEqual(list(diorama.models({"fill": "inpaint"})), ["depth", "sdxl"])
        self.assertEqual(diorama.outputs({"mode": "projection", "preview": False}),
                         {"": "glb", "scene.glb": "glb", "scene.json": "scene", "layers": "directory",
                          "layers/00.png": "image"})
        self.assertNotIn("depth.png", diorama.outputs({"mode": "layers", "masks": ["mask.png"]}))
        self.assertIn("depth.png", diorama.outputs({"mode": "relief"}))

    def test_rejects_degenerate_projection_masks_and_unused_depth_options(self):
        for options, detail in (
            ({"near": 3, "far": 3}, "^expected distances 0 < near < far$"),
            ({"near": 0, "far": 3}, "^expected distances 0 < near < far$"),
            ({"mode": "projection", "proxies": [{"type": "card", "distance": .5, "rect": [0, 0, 1, 1]}],
              "count": 3}, "unused options.*count"),
            ({"mode": "projection", "proxies": [{"type": "card", "distance": 0}]},
             "^card needs positive distance and optional rect$"),
            ({"mode": "projection", "proxies": [{"type": "card", "distance": 3, "rect": [0, 0, 0, 1]}]},
             "^rect needs normalized"),
            ({"mode": "projection", "proxies": [{"type": "card", "distance": 3, "rect": [0, 0, 1, 1.1]}]},
             "^rect needs normalized"),
            ({"mode": "projection", "proxies": [{"type": "card", "distance": 3, "rect": [0, 0, 1.2, 1]}]},
             "^rect needs normalized"),
            ({"mode": "projection", "proxies": [{"type": "card", "distance": 3, "rect": [0, 0, 1]}]},
             "^rect needs normalized"),
            ({"mode": "projection", "proxies": [{"type": "card", "distance": 3, "rect": "zero"}]},
             "^rect needs normalized"),
            ({"masks": []}, "^Supply 1..31 back-to-front foreground masks$"),
            ({"masks": ["a"], "fill": "inpaint"}, "^Masks replace depth bands"),
            ({"masks": ["a"], "steps": 4}, "^Masks replace depth bands"),
            ({"masks": ["a"], "threshold": 0}, "^threshold must be an integer in 1..255$"),
            ({"invert": "no"}, "^invert must be boolean$"),
            ({"fill": "inpaint", "strength": 0}, "^strength must be in"),
            ({"strength": .5}, "^unused options.*strength.*fill=inpaint"),
            ({"dolly": 1.1}, "^absolute dolly must be between 0 and 1$"),
            ({"mode": "projection", "proxies": [{"type": "card", "distance": 3}], "resolution": 8},
             "unused options.*resolution"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, detail):
                diorama.validate(options)
        diorama.validate({"mode": "projection", "proxies": [{"type": "card", "distance": .5, "rect": [0, 0, 1, 1]}]})
        diorama.validate({"mode": "projection", "proxies": [{"type": "card", "distance": .5}]})
        diorama.validate({"masks": ["a"]})
        diorama.validate({"masks": ["mask"] * 31})

    def test_inpaint_repair_uses_exact_work_properties_and_feather_is_local(self):
        j = dict(diorama.DEFAULTS, fill="inpaint", seed=2**63 - 1, steps=7, feather=0)
        hidden = np.zeros((8, 12), bool)
        hidden[4, 6] = True
        result = self.root / "paint.png"
        Image.new("RGB", (12, 8), (55, 19, 30)).save(result)
        row = {}
        render = Mock()
        with patch("repaint.run_legacy_repair", return_value=result) as visual:
            image = diorama._repair(j, self.root, self.root / "source.png", self.image, hidden, row, 2, render)
        workspace = self.root / "repair-02"
        self.assertEqual(row["seed"], 1)
        self.assertEqual(image.getpixel((6, 4)), (55, 19, 30))
        visual.assert_called_once_with({
            "kind": "inpaint", "input": workspace / "start.png", "mask": workspace / "hidden.png",
            "engine": "sdxl", "prompt": "Continue the surrounding background.", "seed": 1, "steps": 7,
            "inpaint_latent": "noise_mask", "differential": 32, "denoise": .75,
        }, workspace, Path, unittest.mock.ANY)
        checked_render = visual.call_args.args[-1]
        self.image.save(workspace / "source.png")
        render.return_value = result
        self.assertEqual(checked_render({"graph": 1}), result)
        render.assert_called_once_with({"graph": 1})
        with Image.open(workspace / "start.png") as start, Image.open(workspace / "hidden.png") as mask:
            # The painting starts from the CPU fill, not from the object in front.
            self.assertEqual(start.tobytes(), diorama._cpu_fill(self.image.convert("RGB"), mask).tobytes())
        with patch("repaint.run_legacy_repair", return_value=result) as visual:
            diorama._repair(dict(j, strength=1), self.root, self.root / "source.png", self.image, hidden, {}, 5, render)
        self.assertEqual(visual.call_args[0][0]["input"], self.root / "source.png")
        self.assertEqual(visual.call_args[0][0]["inpaint_latent"], "vae_inpaint")
        with Image.open(workspace / "hidden.png") as mask:
            self.assertEqual(mask.getbbox(), (4, 2, 9, 7))
        with patch("repaint.run_legacy_repair", return_value=result):
            feather = diorama._repair(dict(j, feather=1), self.root, self.root / "source.png", self.image, hidden, {}, 3,
                                      render)
        self.assertEqual(feather.getpixel((0, 0)), (81, 130, 196))
        hidden[:, 6:] = True
        with patch("repaint.run_legacy_repair", return_value=result):
            feather = diorama._repair(dict(j, feather=1), self.root, self.root / "source.png", self.image, hidden, {}, 4,
                                      render)
        self.assertEqual(feather.getpixel((6, 3)), (78, 118, 178))

    def test_a_model_fill_keeps_nothing_of_the_object_in_front(self):
        image = Image.new("RGBA", (128, 128), (40, 90, 200, 255))
        image.paste((220, 20, 20, 255), (40, 40, 80, 90))
        image.save(self.root / "front.png")
        hidden = np.zeros((128, 128), bool)
        hidden[40:90, 40:80] = True

        def render(graph):
            with Image.open(self.root / "repair-01/source.png") as source:
                Image.new("RGB", source.size, (40, 90, 200)).save(self.root / "raw.png")
            return self.root / "raw.png"

        j = dict(diorama.DEFAULTS, fill="inpaint", seed=3, steps=7, feather=0)
        fill = np.asarray(diorama._repair(j, self.root, self.root / "front.png", image, hidden, {}, 1, render))
        self.assertLess(np.abs(fill[hidden].astype(int) - (40, 90, 200)).max(), 3)

    def test_lateral_coverage_preserves_the_top_edge_and_scales_offsets_by_distance(self):
        source = self.root / "source.png"
        original_resize = Image.Image.resize
        boxes = []

        def resize(image, size, resample, box, *extra):
            if image.mode == "RGBA":
                boxes.append(box)
            return original_resize(image, size, resample, box, *extra)

        with patch.object(Image.Image, "resize", resize):
            diorama._coverage([source, source], [8., 4.], .25)
        self.assertEqual(boxes, [(.75, 0, 9.75, 8), (0, 0, 9., 8), (2.25, 0, 11.25, 8), (3., 0, 12, 8)])
        image = self.image.copy()
        image.paste((0, 0, 0, 0), (0, 0, 12, 1))
        image.save(source)
        with self.assertRaisesRegex(ValueError, "^Uncovered pixels at exposed card edge$"):
            diorama._coverage([source], [8.], .25)

    def test_mask_threshold_boundary_and_depth_band_fill_counts(self):
        threshold = Image.new("L", self.image.size, 0)
        threshold.paste(128, (5, 1, 8, 7))
        threshold.save(self.root / "mask.png")
        j = dict(diorama.DEFAULTS, masks=["mask.png"], preview=False)
        parts, scene = diorama._masked_cards(j, self.root, self.image, self.root.joinpath)
        self.assertEqual(len(parts), 2)
        self.assertEqual(scene["coverage"], {"exposed_edges": "covered", "threshold": 128})
        self.assertEqual([(r["visible_pixels"], r["filled_pixels"], r["distance"]) for r in scene["layers"]],
                         [(78, 18, 9.), (18, 0, 3.)])
        with Image.open(self.root / "layers/01.png") as fg:
            self.assertEqual(fg.getbbox(), (5, 1, 8, 7))
        folder = self.root / "depth"
        folder.mkdir()
        values = np.broadcast_to(np.r_[np.full(3, .1), np.full(3, .5), np.full(6, .9)], (8, 12))
        j.pop("masks")
        j.update(fill="cpu", count=3, dolly=.2)
        parts, scene = diorama._layers(j, folder, self.root / "source.png", self.image, values, None)
        self.assertEqual(len(parts), 3)
        self.assertEqual(scene["fill"], "cpu")
        self.assertEqual([(r["visible_pixels"], r["filled_pixels"], r["distance"]) for r in scene["layers"]],
                         [(24, 72, 9.), (24, 32, 6.), (48, 0, 3.)])
        with Image.open(folder / "layers/01.png") as middle:
            # The clear edge has the colour of the fill, not of the object in front.
            self.assertEqual(middle.getpixel((10, 0)), (81, 130, 196, 0))
            self.assertEqual(middle.getpixel((11, 0)), (0, 0, 0, 0))
        paint_folder = self.root / "painted"
        paint_folder.mkdir()
        j.update(fill="inpaint", engine="sdxl", prompt="background", steps=7, feather=0)
        with patch.object(diorama, "_repair", return_value=self.image.convert("RGB")) as repair:
            _, painted = diorama._layers(j, paint_folder, self.root / "source.png", self.image, values, None)
        self.assertEqual(repair.call_count, 2)
        self.assertEqual(painted["repair"], {"engine": "sdxl", "prompt": "background", "steps": 7, "strength": .75, "feather": 0})

    def test_card_projection_geometry_planes_and_camera_metadata(self):
        rect = {"type": "card", "distance": 2., "rect": [.25, .25, .75, .75]}
        xyz, uv, face = diorama._project(rect, (1., .5), (12, 8))
        np.testing.assert_array_equal(xyz, [[-1., .5, -2.], [1., .5, -2.], [-1., -.5, -2.], [1., -.5, -2.]])
        np.testing.assert_array_equal(uv, [[.25, .25], [.75, .25], [.25, .75], [.75, .75]])
        np.testing.assert_array_equal(face, [[0, 2, 1], [1, 2, 3]])
        with self.assertRaisesRegex(ValueError, "^wall lies outside the source camera$"):
            diorama._project({"type": "wall", "x": 9., "near": 2., "far": 9.}, (1., .5), (12, 8))
        points, _, triangles = diorama._project({"type": "ground", "y": -.5, "near": 2., "far": 5.},
                                                 (1., .5), (12, 8))
        np.testing.assert_allclose(points[:, 1], -.5, atol=1e-12)
        self.assertEqual(len(triangles), 32)
        np.testing.assert_allclose(points[[0, 4], 0], [-5., 5.], atol=1e-12)

        j = {"input": "source.png", "mode": "projection", "proxies": [rect], "fov": 90., "preview": False}
        path = diorama.diorama(j, self.root, self.root.joinpath, None)
        self.assertEqual(path, self.root / "scene.glb")
        scene = json.loads((self.root / "scene.json").read_text())
        self.assertEqual(scene["proxies"], [rect])
        self.assertEqual(scene["camera_translation"], [0, 0, 0])
        self.assertEqual(scene["camera"], {"yfov": math.pi / 2, "aspectRatio": 1.5, "znear": .2, "zfar": 4.})
        self.assertEqual(scene["layers"], [{"name": "01 card", "file": "layers/00.png", "distances": [2., 2.], "triangles": 2}])
        Image.new("RGBA", (1, 1)).save(self.root / "empty.png")
        with self.assertRaisesRegex(ValueError, "^Empty backdrop$"):
            diorama.diorama(dict(j, input="empty.png"), self.root, self.root.joinpath, None)

    def test_relief_validates_exact_budget_and_continuous_edges(self):
        depth = np.array([[0., 1.], [.125, .875]], dtype=np.float32)
        j = dict(diorama.DEFAULTS, near=2., far=6., split=.25, max_triangles=4)
        xyz, uv, face = diorama._relief(j, depth, (1., 1.))
        self.assertEqual((len(xyz), len(uv), len(face)), (8, 8, 4))
        self.assertAlmostEqual(float(xyz[-1, 2]), -6.06)
        np.testing.assert_array_equal(face[-2:], [[4, 6, 5], [5, 6, 7]])
        j = dict(j, max_triangles=40, solid=True)
        xyz, _, face = diorama._relief(j, depth, (1., 1.))
        np.testing.assert_allclose(xyz[-1], [0., 0., -6.12], atol=1e-12)
        self.assertEqual((len(xyz), len(face)), (9, 14))

    def test_relief_keeps_cliff_depth_and_covers_uv_edges(self):
        depth = np.tile(np.array([0., .2, 1., .9], np.float32), (3, 1))
        j = dict(diorama.DEFAULTS, near=2., far=6., split=.25, solid=False)
        xyz, uv, face, shape = diorama._split_grid(depth, 4, 4, j, (1., 1.))
        self.assertEqual((shape, len(face)), ((8, 8), 32))
        seam = np.isclose(uv[:, 0], .25)
        np.testing.assert_allclose(np.unique(xyz[seam, 2]), [-6., -5.2], atol=1e-6)
        smooth = np.tile(np.array([0., .1, 1., .9], np.float32), (3, 1))
        xyz, uv, _, _ = diorama._split_grid(smooth, 4, 4, j, (1., 1.))
        np.testing.assert_allclose(np.unique(xyz[np.isclose(uv[:, 0], .25), 2]), [-5.8], atol=1e-6)
        _, uv, _, shape = diorama._split_grid(depth, 4, 4, dict(j, solid=True), (1., 1.))
        self.assertEqual(shape, (4, 4))
        np.testing.assert_allclose(uv[:4, 0], [0., .495, .505, 1.], atol=1e-12)
        depth = np.tile(np.arange(10) / 10, (6, 1))
        xyz, uv, face = diorama._relief(dict(j, max_triangles=60, solid=True, split=1), depth, (1., 1.))
        self.assertEqual((len(xyz), len(face)), (28, 52))
        np.testing.assert_allclose(uv[:5, 0], [0., .25, .5, .75, 1.], atol=1e-12)
        np.testing.assert_allclose(xyz[:5, 2], [-5.71428585, -5., -4.2, -3.4, -2.68571424], atol=1e-6)
        depth = np.tile(np.arange(10)[:, None] / 10, (1, 10))
        xyz, uv, face = diorama._relief(dict(j, max_triangles=45, solid=True, split=1), depth, (1., 1.))
        self.assertEqual((len(xyz), len(face)), (23, 42))
        np.testing.assert_allclose(uv[:12, 1], np.repeat([0., 1 / 3, 2 / 3, 1.], 3), atol=1e-12)
        np.testing.assert_allclose(xyz[:12:3, 2], [-5.6, -4.704, -3.696, -2.8], atol=1e-6)

    def test_preview_packages_existing_rgba_frames_without_blender(self):
        def render(dest, scene):
            folder = dest / "frames"
            folder.mkdir()
            for i, color in enumerate(((255, 0, 0, 255), (0, 0, 255, 255))):
                Image.new("RGBA", (3, 2), color).save(folder / f"{i:04d}.png")

        with patch.object(spatial, "run_blender", side_effect=render):
            diorama._preview(self.root, {"frames": 2, "fps": 8})
        with Image.open(self.root / "preview.webp") as preview:
            self.assertEqual((preview.size, preview.n_frames, preview.info["loop"]), ((3, 2), 2, 0))
            self.assertEqual(preview.convert("RGB").getpixel((0, 0)), (255, 0, 0))
            preview.seek(1)
            self.assertEqual(preview.convert("RGB").getpixel((0, 0)), (0, 0, 255))

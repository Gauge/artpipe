"""Analytic geometry, stability, material generation and pipeline contracts."""

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract
import depth_map
import litsprite
import main
import model_profiles
import normalmap
import runs
import steer
import visual


def sphere(radius=40):
    # White Lambertian sphere lit along the view axis. Luminance equals z.
    y, x = np.mgrid[-48:49, -56:57] / radius
    r = np.hypot(x, y)
    z = np.sqrt(np.maximum(0, 1 - r * r))
    alpha = np.clip((1 - r) * radius + 0.5, 0, 1)
    sprite = np.rint(np.dstack((z, z, z, alpha)) * 255).astype(np.uint8)
    return sprite, np.dstack((x, -y, z)), r


def pixels(path):
    with Image.open(path) as im:
        return np.asarray(im)


class LitSpriteTests(unittest.TestCase):
    def setUp(self):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.rgba, self.expected, self.radius = sphere()
        self.source = self.folder / "source.png"
        Image.fromarray(self.rgba).save(self.source)

    def make(self, name="lit", source=None, render=None, **options):
        src = source or self.source
        job = {"input": str(src), "materials": [], **options}
        return litsprite.litsprite(job, self.folder / name, Path,
                                   render or (lambda g: self.fail("unexpected render")))

    def test_sphere_angle_dimensions_alpha(self):
        for method, limit in (("luminance", 1), ("bevel", 3)):
            with self.subTest(method=method):
                args = {"bevel": 40} if method == "bevel" else {}
                out = self.make(method, method=method, strength=4 if method == "bevel" else 40, blur=1.2, **args)
                info = json.loads(out.read_text())
                self.assertEqual(info["size"], [113, 97])
                maps = info["frames"][0]["maps"]
                self.assertEqual(set(maps), set(litsprite.MAPS))
                for leaf in maps.values():
                    image = pixels(out.parent / leaf)
                    self.assertEqual(image.shape, self.rgba.shape)
                    np.testing.assert_array_equal(image[..., 3], self.rgba[..., 3])
                np.testing.assert_array_equal(pixels(out.parent / "albedo.png"), self.rgba)
                n = pixels(out.parent / "normal.png")[..., :3] / 127.5 - 1
                n /= np.linalg.norm(n, axis=-1, keepdims=True)
                dot = np.sum(n * self.expected, axis=-1)
                angle = np.degrees(np.arccos(np.clip(dot[self.radius < 0.9], -1, 1)))
                self.assertLess(angle.mean(), limit)
                self.assertLess(np.percentile(angle, 95), 3 * limit)

    def test_default_bevel_rounds_interior_without_flat_plateau(self):
        out = self.make("auto_bevel", method="bevel", blur=1.2)
        h = pixels(out.parent / "height.png")[..., 0]
        inside = self.rgba[..., 3] > 0
        self.assertLess(float((h[inside] == 255).mean()), 0.05)
        n = pixels(out.parent / "normal.png")[..., :3] / 127.5 - 1
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        dot = np.sum(n * self.expected, axis=-1)
        angle = np.degrees(np.arccos(np.clip(dot[self.radius < 0.9], -1, 1)))
        self.assertLess(angle.mean(), 3)

    def test_pixel_facets_hidden_rgb_and_masks(self):
        original = self.make(quantize=2, bevel=8, rim_width=4, emissive_threshold=0.7,
                             roughness_luma=0.6)
        # Neither painted outlines nor hidden colors should affect alpha bevels.
        repaint = self.rgba.copy()
        repaint[self.radius > 0.9, :3] = 0
        repaint[self.radius > 1.05, :3] = 255
        Image.fromarray(repaint).save(self.source)
        alt = self.make("other", quantize=2, bevel=8)
        for role in ("normal", "height", "ao"):
            np.testing.assert_array_equal(pixels(original.parent / f"{role}.png"),
                                          pixels(alt.parent / f"{role}.png"))
        n = pixels(original.parent / "normal.png")[..., :3]
        colors = np.unique(n.reshape(-1, 3), axis=0)
        self.assertTrue(4 < len(colors) <= 75)
        np.testing.assert_allclose(np.linalg.norm(colors / 127.5 - 1, axis=1), 1, atol=0.007)
        for role in ("emissive", "rim", "roughness", "ao"):
            active = pixels(original.parent / f"{role}.png")[self.radius < 1, 0]
            self.assertGreater(np.ptp(active), 0)
        repaint[self.rgba[..., 3] != 0, :3] = 105
        Image.fromarray(repaint).save(self.source)
        flat = self.make("flat", method="luminance", strength=20, blur=2)
        rgb = pixels(flat.parent / "normal.png")[..., :3]
        np.testing.assert_allclose(rgb.astype(float) - (128, 128, 255), 0, atol=1)

    def test_sequence_stability(self):
        # Measure all 11 frames without writing 154 PNGs. The bundle test
        # below covers sequence I/O and passes the same option through the CLI.
        frames = []
        rng = np.random.default_rng(17)
        for i in range(1, 12):
            frame = self.rgba.copy()
            noise = rng.normal(0, 3, frame.shape[:2])
            frame[..., :3] = np.clip(frame[..., :3] + noise[..., None], 0, 255)
            frame[44:50, 44:50, 3] = 255 if i % 2 else 0
            frames.append(frame)
        jitter = []
        for amount in (0, 0.8):
            cfg = dict(litsprite.DEFAULTS, method="luminance", strength=10, stability=amount)
            previous, normals = None, []
            for frame in frames:
                maps, previous = litsprite._frame(frame, cfg, None, previous)
                np.testing.assert_array_equal(maps["normal"][..., 3], frame[..., 3])
                normals.append(maps["normal"][..., :3])
            changes = np.diff(np.asarray(normals, float), axis=0)
            jitter.append(np.var(changes[:, self.radius < 0.9]))
        self.assertLess(jitter[1], jitter[0] * 0.6, jitter)

    def test_depth_strength_and_blur_scale_with_width_unless_overridden(self):
        for width in (57, 113):
            with self.subTest(width=width):
                src = self.folder / f"sprite{width}.png"
                Image.fromarray(self.rgba).resize((width, 97)).save(src)
                depth = pixels(src)[..., 0].astype(np.float32) / 255

                def normals(tag, **settings):
                    with patch.object(litsprite, "_depths", return_value=iter([depth])):
                        out = self.make(f"{tag}{width}", src, method="depth", **settings)
                    actual = json.loads(out.read_text())["settings"]
                    self.assertAlmostEqual(actual["strength"], settings.get("strength", 0.4 * width))
                    self.assertEqual(actual["blur"], settings.get("blur", 0 if "strength" in settings else width / 320))
                    return pixels(out.parent / "normal.png")

                default = normals("default")
                np.testing.assert_array_equal(default, normals("scaled", strength=0.4 * width, blur=width / 320))
                raw = normals("raw", blur=0)
                np.testing.assert_array_equal(raw, normals("preset", strength=0.4 * width))
                np.testing.assert_array_equal(normals("soft", blur=1.5),
                                              normals("both", strength=0.4 * width, blur=1.5))
                self.assertFalse(np.array_equal(default, normals("old", strength=4)))
                self.assertFalse(np.array_equal(default, normals("flat", strength=0)))

    def test_depth_delegates_and_multiview_preserves_order(self):
        sequence = self.folder / "sequence"
        sequence.mkdir()
        for i in (2, 10):
            Image.fromarray(self.rgba).save(sequence / f"{i}.png")
        depth = self.folder / "pass.png"
        raw = self.rgba[..., 0]

        def render(graph):
            nodes = {n["class_type"]: n["inputs"] for n in graph.values()}
            self.assertEqual(nodes["DA3Inference"]["resolution"], 504)
            self.assertEqual(nodes["DA3Render"]["output.normalization"], "min_max")
            self.assertEqual(nodes["LoadDA3Model"]["model_name"], model_profiles.BASE["depth"]["depth"])
            batch = "ImageGrid" in nodes
            self.assertEqual(nodes["DA3Inference"]["mode"], "multiview" if batch else "mono")
            if batch:
                self.assertIn("BatchImagesNode", nodes)
            if not batch:                      # a picture file would round the depth to 256 levels
                self.assertEqual(nodes[depth_map.RAW]["format"], "exr")
                return depth
            Image.fromarray(np.hstack((raw, 255 - raw))).save(depth)
            return depth

        options = {"method": "depth", "resolution": 504, "render": render, "blur": 0}  # compare raw heights
        with patch.object(depth_map, "read_raw", return_value=raw.astype(np.float32) / 255):
            out = self.make(**options)
        np.testing.assert_array_equal(pixels(out.parent / "height.png")[..., 0], raw)
        result = self.make("multi", sequence, multiview=True, **options)
        self.assertEqual([f["source"] for f in json.loads(result.read_text())["frames"]], ["2.png", "10.png"])
        self.assertAlmostEqual(int(pixels(result.parent / "height/0000.png")[48, 56, 0]), 255, delta=1)
        self.assertAlmostEqual(int(pixels(result.parent / "height/0001.png")[48, 56, 0]), 0, delta=1)

    def test_a_slow_slope_reaches_the_normals_without_terraces(self):
        height, width = self.rgba.shape[:2]
        slope = np.tile(np.linspace(.4, .44, width, dtype=np.float32), (height, 1))
        cfg = dict(litsprite.DEFAULTS, model="depth", resolution=504, multiview=False)
        with patch.object(depth_map, "read_raw", return_value=slope):
            depth, = litsprite._depths([self.folder / "any.png"], (width, height), cfg, self.folder, lambda graph: None)
        np.testing.assert_array_equal(depth, slope)
        with patch.object(depth_map, "read_raw", return_value=slope[1:]), self.assertRaisesRegex(ValueError, "dimensions"):
            list(litsprite._depths([self.folder / "any.png"], (width, height), cfg, self.folder, lambda graph: None))

    def test_only_a_single_picture_depth_asks_for_the_float_reader(self):
        for step, expected in (({"kind": "litsprite", "engine": "da3"}, True), ({"kind": "litsprite", "engine": "da3_mono"}, True),
                               ({"kind": "litsprite", "method": "depth"}, False), ({"kind": "litsprite"}, False),
                               ({"kind": "litsprite", "method": "bevel"}, False), ({"kind": "litsprite", "resolution": 504}, True),
                               ({"kind": "litsprite", "method": "depth", "multiview": True}, False),
                               ({"kind": "videodepth", "engine": "da3"}, True), ({"kind": "videodepth"}, False)):
            with self.subTest(step=step):
                self.assertIs(depth_map.raw(step), expected)

    def test_the_small_model_reads_the_frames_in_order_and_in_batches(self):
        folder = self.folder / "walk"
        folder.mkdir()
        for i in range(5):
            Image.fromarray(self.rgba).save(folder / f"{i}.png")
        asked = []

        def estimate(paths, clip):
            asked.append([p.name for p in paths])
            self.assertFalse(clip)
            return [np.tile(np.linspace(-0.2, 1.1 + int(p.stem), 113, dtype=np.float32), (97, 1)) for p in paths]

        with patch("layer_depth.estimate", side_effect=estimate), patch.object(litsprite, "BATCH", 2 * 113 * 97):
            out = self.make("walk_lit", folder)
        self.assertEqual(asked, [["0.png", "1.png"], ["2.png", "3.png"], ["4.png"]])
        frames = json.loads(out.read_text())["frames"]
        self.assertEqual([f["source"] for f in frames], [f"{i}.png" for i in range(5)])
        settings = json.loads(out.read_text())["settings"]
        self.assertEqual(settings["engine"], "da2_small")
        self.assertFalse({"model", "resolution", "multiview", "bevel"} & settings.keys())
        with patch("layer_depth.estimate", return_value=[np.zeros((3, 3), np.float32)]), self.assertRaisesRegex(ValueError, "dimensions"):
            self.make("wrong")

    def test_ordered_photometric_fit(self):
        lights = [[-1, 0, 1], [1, 0, 1], [0, 1, 1], [0, -1, 1]]
        paths = []
        for i in range(4):
            path = self.folder / f"view{i}.png"
            image = Image.new("RGB", (7, 5), (120,)*3)
            if i == 0:
                image.putpixel((4, 2), (255,)*3)
            image.save(path)
            paths.append(str(path))
        job = dict(input=paths, method="photometric", lights=lights)
        folder = self.folder / "fit"
        litsprite.litsprite(job, folder, Path, None)
        self.assertAlmostEqual(json.loads((folder / "fit.json").read_text())["poor_fraction"], 1/35)
        with Image.open(folder / "poor.png") as poor:
            self.assertEqual(poor.getpixel((4, 2)), 255)
        with self.assertRaisesRegex(ValueError, "max_poor_fraction"):
            litsprite.litsprite(dict(job, max_poor_fraction=0), self.folder / "reject", Path, None)

    def test_photometric_recovers_color_and_tilt(self):
        # Four calibrated Lambertian views of a tilted plane, saved as sRGB.
        lights = [(x, y, 1) for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        directions = np.array(lights) / np.sqrt(2)
        normal = np.array([0.4, 0.2, np.sqrt(0.8)])
        color = np.array([0.25, 0.5, 0.75])
        folder = self.folder / "lighting"
        folder.mkdir()
        for i, value in enumerate(directions @ normal):
            rgb = 1.055 * (color * value) ** (1 / 2.4) - 0.055
            tile = np.full((25, 21, 4), 208, dtype=np.uint8)
            tile[..., :3] = np.rint(rgb * 255)
            Image.fromarray(tile).save(folder / f"{i}.png")
        out = self.make(source=folder, method="photometric", lights=directions.tolist())
        self.assertEqual(json.loads(out.read_text())["count"], 1)
        rgba = pixels(out.parent / "albedo/0000.png")
        np.testing.assert_allclose(rgba[10, 10, :3] / 255, 1.055 * color ** (1 / 2.4) - 0.055, atol=0.01)
        self.assertTrue(np.all(rgba[..., 3] == 208))
        n = pixels(out.parent / "normal/0000.png")[10, 10, :3] / 127.5 - 1
        np.testing.assert_allclose(n, normal, atol=0.01)
        z = pixels(out.parent / "height/0000.png")[..., 0]
        self.assertGreater(z[12, 0], z[12, -1])
        self.assertGreater(z[-1, 10], z[0, 10])
        with self.assertRaisesRegex(ValueError, "span three dimensions"):
            self.make("degenerate", folder, method="photometric", lights=[[1, 0, 0]] * 4)

    def test_default_emits_neutral_maps_only(self):
        with patch("layer_depth.estimate", side_effect=lambda paths, clip: [np.zeros(self.rgba.shape[:2], np.float32) for _ in paths]):
            out = litsprite.litsprite({"input": str(self.source)}, self.folder / "default_lit", Path,
                                      lambda g: self.fail("unexpected render"))
        info = json.loads(out.read_text())
        self.assertEqual((info["settings"]["method"], info["settings"]["engine"]), ("depth", "da2_small"))
        self.assertNotIn("materials", info["settings"])
        self.assertNotIn("templates", info)
        desc = contract.describe()["litsprite"]
        self.assertNotIn("materials", desc["defaults"])

    def test_planning_and_dependencies(self):
        brief = {"goal": "litsprite", "input": str(self.source)}
        job = main.validate(brief)
        self.assertEqual(steer.resources(job["steps"]), ["cpu"])
        needs = steer.dependencies(job["steps"], main.locks())
        self.assertEqual({row["group"] for row in needs["files"]}, {"depth-v2-small"})
        self.assertFalse(needs["nodes"])
        for plain in ({"method": "bevel"}, {"bevel": 6}):
            needs_none = steer.dependencies(main.validate({**brief, **plain})["steps"], main.locks())
            self.assertFalse(needs_none["files"] or needs_none["nodes"])
        self.assertTrue({"PIL", "numpy", "cv2"}.issubset(needs["packages"]))
        for named, profile in (({"engine": "da3"}, "depth"), ({"engine": "da3_mono"}, "depth-mono"), ({"model": "depth-mono"}, "depth-mono")):
            job = main.validate({**brief, **named, "preview": True})
            self.assertEqual(steer.resources(job["steps"]), ["comfy/depth", "blender"])
            self.assertEqual(set(model_profiles.selected(job["steps"])), {profile})
            self.assertEqual(model_profiles.model_id(job["steps"][0]), profile)
            self.assertIn("DA3Render", steer.dependencies(job["steps"], main.locks())["nodes"])
        for bad in ({"blur": -1}, {"stability": True}, {"stability": 1}, {"bevel": 0},
                    {"quantize": 1.2}, {"materials": ["godot"]}, {"method": "bevel", "model": "depth"},
                    {"engine": "lotus"}, {"engine": "da2_small", "multiview": True}, {"method": "bevel", "engine": "da3"},
                    {"engine": "da3_mono", "model": "depth"}, {"method": "luminance", "bevel": 3},
                    {"method": "depth", "resolution": 1}, {"method": "depth", "model": "sdxl"},
                    {"method": "unknown"}, {"roughness": float("nan")}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                main.validate({**brief, **bad})
        self.assertEqual(set(contract.describe()["litsprite"]["fields"]), set(litsprite.FIELDS.split()))

    def test_run_bundle_sequence_and_atlas(self):
        # Keep all artifacts of the integration run inside the test folder.
        # This test checks the staged files, including tampering. The turntable
        # run already fingerprints every tool in the checkout.
        with (patch.object(main, "ROOT", self.folder), patch.object(main, "event"),
              patch("execution.fingerprint", return_value={}),
              patch.object(main, "OUT", self.folder / "output/artpipe")):
            doc = json.loads((ROOT / "workflows/artpipe/litsprite.json").read_text())
            doc["steps"][0].update(count=2, size=[32, 32], columns=2, preview=False)
            doc["steps"][2].update(columns=2)
            result = main.run(doc)
            run = runs.Run(self.folder, result["manifest"], home=self.folder)
            review = self.folder / run.bundle(["lit"])["review"]
            bundle = review.parent / "lit"
            meta = json.loads((bundle / "litsprite.json").read_text())
            for frame in meta["frames"]:
                for name in frame["maps"].values():
                    self.assertTrue((bundle / name).is_file())
            (run.folder / "lit/normal/0000.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                run.bundle(["lit"])

    def test_quantize_normalmap(self):
        p = normalmap.normalmap({"input": str(self.source), "quantize": 2, "strength": 40},
                                self.folder / "normalmap", Path, None)
        self.assertLessEqual(len(np.unique(pixels(p).reshape(-1, 3), axis=0)), 75)

    def test_relief_does_not_depend_on_the_sprite_size(self):
        tilt = []
        for scale in (1, 2, 4):
            path = self.folder / f"x{scale}.png"
            Image.fromarray(self.rgba).resize((113 * scale, 97 * scale), Image.LANCZOS).save(path)
            out = self.make(f"size{scale}", str(path), method="bevel")
            image = pixels(out.parent / "normal.png")
            tilt.append(np.abs(image[..., 0] / 127.5 - 1)[image[..., 3] > 127].mean())
            self.assertEqual(litsprite.warnings(out.parent), [])
        self.assertGreater(min(tilt), 0.3)
        self.assertLess(np.ptp(tilt), 0.04)

    def test_a_flat_result_says_so(self):
        out = self.make("faint", method="bevel", strength=0.2)
        self.assertIn("nearly flat", litsprite.warnings(out.parent)[0])

    def test_a_picture_with_a_background_says_so(self):
        path = self.folder / "whole.png"
        Image.fromarray(self.rgba[..., :3]).save(path)
        out = self.make("whole", str(path), method="bevel")
        self.assertIn("no transparent background", litsprite.warnings(out.parent)[0])
        self.assertEqual(litsprite.warnings(self.make("cut", method="bevel").parent), [])

    def test_a_body_that_touches_the_canvas_edge_is_round_up_to_it(self):
        path = self.folder / "tight.png"
        Image.fromarray(self.rgba[8:-8, 16:-16]).save(path)
        tilt = pixels(self.make("tight", str(path), method="bevel").parent / "normal.png")[40, :, 0] / 127.5 - 1
        self.assertLess(tilt[0], -0.9)
        self.assertGreater(tilt[-1], 0.9)


if __name__ == "__main__":
    unittest.main()

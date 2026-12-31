"""Offline outpaint and horizon checks with stand-in ComfyUI results."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import contract
from picture_choice import KLEIN  # noqa: E402
import main
import pose_lib
import steer
import visual


class VisualEdgeTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        self.image = self.dest / "original.png"
        self.raw = self.dest / "render.png"

    def test_edit_skeleton_is_last_reference(self):
        Image.new("RGB", (128, 192)).save(self.image)
        job = dict(kind="edit", input=str(self.image), prompt="Change the pose", seed=7,
                   references=["second.png"], width=96, height=160)
        control = self.dest / "control.png"

        def graph(step, dest=self.dest):
            return visual.visual(step, dest, Path, lambda g: g)

        plain = graph(job)
        self.assertNotIn("control.png", contract.outputs(job, {}))
        self.assertNotIn("cv2", steer.runtime_packages([job]))
        named = dict(job, pose="wave")
        preview = graph(named, None)
        self.assertFalse(control.exists())
        self.assertIn("cv2", steer.runtime_packages([named]))
        self.assertIn("control.png", contract.outputs(named, {}))
        generated = graph(named)
        with Image.open(control) as im:
            self.assertEqual(im.size, (96, 160))
        pixels = control.read_bytes()
        # The drawn skeleton is a guide over the result, so it equals a last reference marked as one, not a plain one.
        explicit = dict(job, references=["second.png", str(control)], _guide=True)
        self.assertEqual(generated, graph(explicit))
        self.assertNotEqual(generated, graph(dict(explicit, _guide=False)))
        self.assertEqual(preview, graph(dict(explicit, references=["second.png", "control.png"]), None))
        self.assertNotEqual(plain, generated)
        placed = pose_lib.on_canvas(pose_lib.POSES["wave"], 96, 160, 0.86)    # a named pose keeps its build on any canvas
        custom = dict(job, keypoints=[list(p) for p in placed], figure_scale=1)
        contract.settings(custom)
        self.assertEqual(graph(custom), generated)
        self.assertEqual(control.read_bytes(), pixels)
        graph(dict(custom, figure_scale=0.5))
        self.assertNotEqual(control.read_bytes(), pixels)
        for extra in (dict(figure_scale=1), dict(pose="unknown"), dict(keypoints=[]),
                      dict(keypoints=custom["keypoints"], pose="wave")):
            with self.assertRaises(ValueError):
                contract.settings(dict(job, **extra))

    def test_border_feather_and_protected_core(self):
        # Use both gradient signs in each column so the per-column mean
        # measures a seam rather than a single high-contrast vertical line.
        src = np.tile(np.array([[96, 102], [102, 96]], dtype=np.uint8), (32, 48))
        Image.fromarray(src).save(self.image)
        Image.new("RGB", (160, 64), (156,) * 3).save(self.raw)
        job = dict(kind="outpaint", input=str(self.image), prompt="extend", seed=7,
                   pad=[32, 0, 32, 0], feather=24)
        p95 = np.percentile(np.abs(np.diff(src.astype(float), axis=1)).mean(axis=0), 95)
        for overlap in (0, 8):
            with self.subTest(overlap=overlap):
                target = visual.repair(dict(job, overlap=overlap), self.dest, Path, lambda _: self.raw)
                with Image.open(target) as result:
                    out = np.array(result.convert("L"), dtype=float)
                edge = 32 + overlap
                np.testing.assert_array_equal(out[:, edge:-edge], src[:, overlap:96-overlap])
                jumps = np.abs(np.diff(out, axis=1)).mean(axis=0)
                self.assertLessEqual(max(jumps[31], jumps[127]), p95)
                self.assertLessEqual(max(jumps[:edge].max(), jumps[-edge:].max()), p95)
                self.assertEqual(out[0, 0], 156)
                self.assertEqual(out[0, -1], 156)

    def test_reflect_outpaint_keeps_context_in_latent_and_core(self):
        src = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
        Image.fromarray(src).save(self.image)
        job = dict(kind="outpaint", input=str(self.image), prompt="extend", seed=7,
                   pad=[16, 0, 32, 0], prefill="reflect", work_pixels=0)
        contract.settings(job)
        job["denoise"] = 0.85
        contract.settings(job)

        def render(graph):
            nodes = {node["class_type"] for node in graph.values()}
            self.assertIn("SetLatentNoiseMask", nodes)
            self.assertNotIn("VAEEncodeForInpaint", nodes)
            with Image.open(self.dest / "source.png") as encoded:
                np.testing.assert_array_equal(np.asarray(encoded)[..., 0], np.pad(src, ((0, 0), (16, 32)), "reflect"))
                Image.new("RGB", encoded.size, "white").save(self.raw)
            return self.raw

        with Image.open(visual.repair(job, self.dest, Path, render)) as result:
            np.testing.assert_array_equal(np.asarray(result)[:, 16:80, 0], src)
            self.assertEqual(result.getpixel((0, 0))[0], 255)

    def test_asymmetric_masks_and_limits(self):
        edit, blend = visual._outpaint_masks((12, 10), (0, 6, 8, 0), 2, 4)
        self.assertEqual(blend.size, (20, 16))
        self.assertEqual(blend.getpixel((0, 15)), 0)
        self.assertEqual(blend.getpixel((9, 8)), 0)
        self.assertEqual(edit.getpixel((10, 7)), 255)
        self.assertTrue(0 < blend.getpixel((10, 7)) < 255)
        for pad, overlap, feather in [((0, 8, 0, 8), 5, 0), ((0, 8, 0, 0), 0, 9)]:
            with self.assertRaises(ValueError):
                visual._outpaint_masks((12, 10), pad, overlap, feather)
        for key, value in (("overlap", -1), ("feather", True), ("feather", 0.5)):
            with self.assertRaises(ValueError):
                contract.settings({"kind": "outpaint", key: value})

    def test_known_horizon_and_native_clip(self):
        Image.new("RGB", (32, 24)).save(self.image)
        mask = self.dest / "sky.png"
        sky = Image.new("L", (32, 24), 0)
        sky.paste(255, (0, 0, 32, 8))
        sky.save(mask)
        depth = Image.new("L", sky.size, 205)
        depth.paste(25, (0, 8, 32, 16))
        depth.paste(243, (0, 16, 32, 24))
        depth.save(self.raw)
        job = dict(kind="depth", engine="da3", input=str(self.image))
        clips = []

        def render(graph):
            node = next(n for n in graph.values() if n["class_type"] == "DA3Render")
            clips.append(node["inputs"]["output.apply_sky_clip"])
            return self.raw

        self.assertEqual(visual.visual(job, self.dest, Path, render), self.raw)
        with patch.object(visual.profiles, "files", return_value={"depth": "mono.safetensors"}):
            visual.visual(dict(job, sky_clip=True), self.dest, Path, render)
        options = dict(sky_clip=True, mask=str(mask))
        plan = main.plan(dict(goal="backdrop", prompt="hills", depth=options, **KLEIN))
        self.assertEqual(plan["steps"][1]["mask"], str(mask))
        target = visual.visual(dict(job, **options), self.dest, Path, render)
        self.assertEqual(clips, [False, True, False])
        with Image.open(target) as result:
            np.testing.assert_array_equal(np.array(result)[::8, 0, 0], [0, 25, 243])
        for bad in (dict(sky_clip=1), dict(mask=str(mask)), dict(sky_clip=True)):
            with self.assertRaises(ValueError):
                contract.settings({**job, **bad})
        Image.new("L", (1, 1), 255).save(mask)
        with self.assertRaisesRegex(ValueError, "match"):
            visual.visual(dict(job, **options), self.dest, Path, render)

    def test_depth_uses_mono_only_when_the_caller_names_it(self):
        base = visual.profiles.files({"kind": "depth", "engine": "da3"})
        mono = visual.profiles.files({"kind": "depth", "variant": "depth-mono"})
        self.assertEqual(base["depth"], "depth_anything_3_base.safetensors")
        self.assertEqual(mono["depth"], "depth_anything_3_mono_large.safetensors")

    def test_texture_tiling_nodes_and_seam_verification(self):
        job = dict(kind="image", prompt="mossy stone", seed=11, width=64, height=64, tileable=True)
        contract.settings(job)
        contract.settings(dict(job, kind="texture"))
        contract.settings(dict(job, tileable=False))
        with self.assertRaises(ValueError):
            contract.settings(dict(job, tileable="yes"))

        # Seamless image passes unchanged; seamed image is repaired to seamless edges.
        x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        seamless = ((0.5 + 0.5 * np.sin(x))[None, :] * np.ones((64, 1)) * 255).astype(np.uint8)
        seamed = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
        for arr, expect_modified in ((seamless, False), (seamed, True)):
            Image.fromarray(arr).save(self.raw)
            seen = []

            def render(graph):
                seen.append({n["class_type"] for n in graph.values()})
                return self.raw

            out = visual.visual(job, self.dest, Path, render)
            self.assertTrue({"SeamlessTiling", "SeamlessTilingVAE"} <= seen[0])
            with Image.open(out) as result:
                metrics = visual.seam_metrics(result)
                self.assertFalse(visual._has_seam(metrics))
                if not expect_modified:
                    np.testing.assert_array_equal(np.asarray(result.convert("RGB"))[..., 0], arr)
        # Default (tileable omitted) and explicit tileable=False omit seamless nodes and leave seams untouched.
        for extra in ({}, {"tileable": False}):
            Image.fromarray(seamed).save(self.raw)
            seen = []
            test_job = {k: v for k, v in job.items() if k != "tileable"}
            visual.visual(dict(test_job, **extra), self.dest, Path, lambda g: seen.append(g) or self.raw)
            self.assertFalse({n["class_type"] for n in seen[0].values()} & {"SeamlessTiling", "SeamlessTilingVAE"})
            with Image.open(self.raw) as result:
                self.assertTrue(visual._has_seam(visual.seam_metrics(result)))

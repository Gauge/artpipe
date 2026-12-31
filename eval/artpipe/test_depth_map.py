"""The depth step's named choices, and every reader of a 16-bit map."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import block_needs
import contract
import depth_map
import diorama
import health
import model_profiles
import normalmap
from capabilities.relight import run as relight
import runs
import shadowproxy
import steer
import turn3d
import visual

FINE = np.tile(np.linspace(30000, 31000, 64).astype(np.uint16), (48, 1))       # 1001 levels that 8 bits would make 5


class Case(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        self.image = self.dest / "in.png"
        Image.new("RGB", (64, 48), (90, 120, 60)).save(self.image)
        self.job = {"id": "z", "kind": "depth", "engine": "da3", "input": str(self.image)}
        self.fine = self.dest / "fine.png"
        Image.fromarray(FINE).save(self.fine)


class Choices(Case):
    def make(self, far, **options):
        graphs = []

        def render(graph):
            graphs.append(graph)
            return self.dest / "raw.exr"

        with patch.object(depth_map, "read_raw", return_value=np.asarray(far, np.float32)):
            out = visual.visual({**self.job, **options}, self.dest, Path, render)
        with Image.open(out) as im:
            return np.asarray(im), im.info.get(depth_map.TAG), graphs

    def test_engine_da3_alone_keeps_the_old_graph_and_file(self):
        raw = self.dest / "raw.png"
        seen = []

        def render(graph):
            seen.append(graph)
            return raw
        for options in ({}, {"bits": 8}, {"bits": 8, "distance": "plain"}):
            contract.settings({**self.job, **options})
            self.assertEqual(visual.visual({**self.job, **options}, self.dest, Path, render), raw)
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0], seen[2])
        kinds = {n["class_type"]: n["inputs"] for n in seen[0].values()}
        self.assertEqual(kinds["DA3Render"]["output.normalization"], "min_max")
        self.assertIn("SaveImage", kinds)

    def test_sixteen_bits_and_inverse_distance(self):
        distance = np.tile(np.linspace(1, 9, 64), (48, 1))
        plain, tag, graphs = self.make(distance, bits=16)
        self.assertEqual(plain.dtype, np.uint16)
        self.assertEqual(json.loads(tag), {"engine": "da3", "distance": "plain", "bits": 16, "white": "near"})
        np.testing.assert_allclose(plain[0] / 65535, np.linspace(1, 0, 64), atol=2e-5)
        kinds = {n["class_type"]: n["inputs"] for n in graphs[0].values()}
        self.assertEqual(kinds["DA3Render"]["output.normalization"], "raw")
        self.assertEqual(kinds["SaveImageAdvanced"]["format.input_color_space"], "linear")
        inverse, tag, _ = self.make(distance, bits=16, distance="inverse")
        self.assertEqual(json.loads(tag)["distance"], "inverse")
        z = np.linspace(1, 9, 64)
        np.testing.assert_allclose(inverse[0] / 65535, (1 / z - 1 / 9) / (1 - 1 / 9), atol=2e-5)
        eight, tag, _ = self.make(distance, distance="inverse")
        self.assertEqual((eight.dtype, json.loads(tag)["bits"]), (np.uint8, 8))

    def test_the_float_file_beside_the_map_is_said_to_count_the_other_way(self):
        self.assertEqual(depth_map.warnings(self.dest), [])
        (self.dest / "pass-01.exr").touch()
        note, = depth_map.warnings(self.dest)
        self.assertIn("pass-01.exr beside depth.png holds the model's plain distances: a larger number is farther", note)

    def test_one_stray_near_pixel_does_not_darken_the_rest(self):
        distance = np.tile(np.linspace(1, 9, 640), (480, 1))
        clean = depth_map.near_white(distance, "inverse")
        distance[0, 0] = 1e-4
        self.assertLess(abs(depth_map.near_white(distance, "inverse") - clean)[1:].max(), .01)

    def test_small_engine_runs_without_comfyui_and_takes_a_sky_mask(self):
        mask = self.dest / "sky.png"
        sky = Image.new("L", (64, 48))
        sky.paste(255, (0, 0, 64, 10))
        sky.save(mask)
        found = np.tile(np.linspace(-.1, 1.1, 64, dtype=np.float32), (48, 1))
        job = {**self.job, "engine": "da2_small", "bits": 16, "sky_clip": True, "mask": str(mask)}
        contract.settings(job)
        with patch("layer_depth.estimate", return_value=[found]) as estimate:
            out = visual.visual(job, self.dest, Path, lambda graph: self.fail("ComfyUI was asked"))
        self.assertIs(estimate.call_args.kwargs["clip"], False)
        with Image.open(out) as im:
            got, tag = np.asarray(im), json.loads(im.info[depth_map.TAG])
        self.assertEqual((tag["engine"], tag["distance"]), ("da2_small", "inverse"))
        self.assertEqual(got[:10].max(), 0)
        self.assertEqual((got[20, 0], got[20, -1]), (0, 65535))
        self.assertEqual(len(np.unique(got[20])), 64)             # neither end is cut off flat

    def test_the_default_is_small_and_da3_where_only_da3_can(self):
        step = {"id": "z", "kind": "depth", "input": str(self.image)}
        self.assertEqual((depth_map.engine(step), depth_map.spacing(step)), ("da2_small", "inverse"))
        self.assertEqual((steer.backend(step), model_profiles.model_id(step)), ("cpu", None))
        self.assertIsNone(depth_map.choose(step, [step]))
        self.assertNotIn("engine", step)
        for options, said in (({"resolution": 512}, "resolution"), ({"variant": "depth-mono"}, "variant"), ({"distance": "plain"}, "plain"),
                              ({"sky_clip": True}, "sky_clip")):
            asked = {**step, **options}
            self.assertEqual((depth_map.engine(asked), depth_map.spacing(asked)), ("da3", "plain"), options)
            self.assertIn(said, depth_map.choose(asked, [asked]))
            self.assertEqual(asked["engine"], "da3")
        for mode, reads, want in (("relief", "@z", "da3"), ("relief", "@y", "da2_small"), ("layers", "@z", "da2_small")):
            asked = dict(step)
            depth_map.choose(asked, [asked, {"id": "d", "kind": "diorama", "mode": mode, "depth": reads}])
            self.assertEqual(depth_map.engine(asked), want)
        named = {**step, "engine": "da2_small"}         # a named engine is never exchanged
        self.assertIsNone(depth_map.choose(named, [named, {"id": "d", "kind": "diorama", "mode": "relief", "depth": "@z"}]))

    def test_what_each_choice_needs(self):
        small, exact = {**self.job, "engine": "da2_small"}, {**self.job, "bits": 16}
        self.assertEqual((steer.backend(small), steer.backend(exact), steer.backend(self.job)), ("cpu", "comfy/depth", "comfy/depth"))
        self.assertIsNone(model_profiles.model_id(small))
        self.assertEqual(model_profiles.model_id({**exact, "engine": "da3"}), "depth")
        self.assertEqual(model_profiles.model_id({**exact, "variant": "depth-mono"}), "depth-mono")
        for variant in ("depth", "depth-mono"):
            model_profiles.bind({**exact, "engine": "da3", "variant": variant})
        self.assertIn(block_needs.DEPTH, block_needs.groups(small))
        self.assertNotIn(block_needs.DEPTH, block_needs.groups(exact))
        self.assertEqual(runs._bundle_leaves(small, {}, None), ["depth.png"])
        self.assertEqual(runs._bundle_leaves(exact, {}, None), ["depth.png"])

    def test_small_depth_declares_card_memory_on_gpu_and_falls_back_on_cpu(self):
        import job_fit
        import layer_depth

        step = {"id": "z", "kind": "depth", "input": str(self.image)}
        gpu_host = {"devices": [{"name": "GPU", "type": "cuda", "vram_mib": 16384, "free_mib": 14000}],
                    "device_resolution": {"device": {"name": "GPU", "type": "cuda", "vram_mib": 16384, "free_mib": 14000}},
                    "ram_mib": 32768, "ram_available_mib": 16384}
        cpu_host = {"devices": [], "device_resolution": {}, "ram_mib": 32768, "ram_available_mib": 16384}
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"))      # hidden cards would mean the processor
        gpu_row = job_fit.rows([step], gpu_host, [], steer.backend)[0]
        cpu_row = job_fit.rows([step], cpu_host, [], steer.backend)[0]
        self.assertEqual(gpu_row["vram_mib"], layer_depth.VRAM_MIB)
        self.assertEqual(gpu_row["verdict"], "now")
        self.assertTrue(job_fit.needs_card(step, gpu_host))
        self.assertEqual(cpu_row["vram_mib"], 0)
        self.assertEqual(cpu_row["verdict"], "now")
        self.assertFalse(job_fit.needs_card(step, cpu_host))

    def test_choices_that_do_not_go_together(self):
        for bad in ({"engine": "da2"}, {"bits": 12}, {"bits": True}, {"distance": "metric"},
                    {"engine": "da2_small", "distance": "plain"}, {"engine": "da2_small", "variant": "depth-mono"},
                    {"engine": "da2_small", "resolution": 700}, {"engine": "da2_small", "sky_clip": True}):
            with self.assertRaises(ValueError, msg=bad):
                contract.settings({**self.job, **bad})
        contract.settings({**self.job, "variant": "depth-mono", "sky_clip": True, "bits": 16, "distance": "inverse"})

    def test_da3_base_sky_clip_error_does_not_describe_small_as_finding_sky(self):
        with self.assertRaises(ValueError) as caught:
            contract.settings({**self.job, "sky_clip": True})
        message = str(caught.exception)
        self.assertIn("Use mask or a Mono/Metric profile, or leave sky_clip out", message)
        self.assertNotIn("da2_small puts the sky behind everything by itself", message)


class Readers(Case):
    """Pillow's convert turns 16-bit grey above 255 white, so each reader has to take care of it."""

    def test_viewing_scales_instead_of_clipping(self):
        with Image.open(self.fine) as im:
            grey = np.asarray(depth_map.eight_bit(im).convert("RGB"))
        self.assertEqual((grey.min(), grey.max()), (117, 121))
        plain = Image.new("L", (4, 4), 9)
        self.assertIs(depth_map.eight_bit(plain), plain)
        path = self.dest / "clear.png"
        Image.fromarray(np.array([[0, 300, 65535]], np.uint16)).save(path, transparency=0)
        with Image.open(path) as im:        # the one see-through level stays see-through
            self.assertEqual(np.asarray(depth_map.eight_bit(im).convert("RGBA"))[0].tolist(),
                             [[0, 0, 0, 0], [1, 1, 1, 255], [255, 255, 255, 255]])

    def test_diorama_and_normalmap_keep_every_level(self):
        got = diorama._depth({"depth": str(self.fine), "invert": False}, self.dest, Path, None, (64, 48))
        np.testing.assert_allclose(got, FINE / 65535, atol=1e-6)
        np.testing.assert_allclose(normalmap.load_height(self.fine)[0], FINE / 65535, atol=1e-9)

    def test_shadowproxy_keeps_every_level_at_another_size(self):
        np.testing.assert_allclose(shadowproxy._load_scalar_map(self.fine), FINE / 65535, atol=1e-9)
        crop = shadowproxy._crop_proportional(Image.fromarray((FINE / 65535).astype(np.float32)), (0, 0, 16, 12), (32, 24))
        self.assertEqual(len(np.unique(np.asarray(crop))), 32)

    def test_relight_lights_a_fine_slope_without_steps(self):
        lit = {}
        for name, levels in (("16", FINE), ("8", np.rint(FINE / 257).astype(np.uint8))):
            depth = self.dest / f"d{name}.png"
            Image.fromarray(levels).save(depth)
            folder = self.dest / name
            folder.mkdir()
            relight.run({"input": str(self.image), "depth": str(depth), "ambient": [.2] * 3,
                              "lights": [{"direction": [-.8, 0, .6]}]}, folder, Path, None)
            with Image.open(folder / "relit.png") as im:
                lit[name] = np.asarray(im.convert("L"), float)[24, 8:-8]
        self.assertLess(np.abs(np.diff(lit["16"])).max(), np.abs(np.diff(lit["8"])).max())

    def test_turn3d_fits_any_number_of_levels(self):
        y, x = np.mgrid[-1:1:48j, -1:1:64j]
        figure = x ** 2 + y ** 2 < .8
        normals = np.dstack((x * .5, -y * .5, np.ones_like(x))).astype(np.float32)
        depth = np.rint((1 - x ** 2 - y ** 2).clip(0) * 255)
        eight, sixteen = (turn3d.solve_height(normals, d, figure)[0] for d in (depth, depth * 257))
        np.testing.assert_allclose(eight, sixteen, atol=1e-2)

    def test_a_repaint_guide_is_not_white(self):
        job = {"id": "r", "kind": "img2img", "engine": "zimage", "input": str(self.image), "prompt": "stones",
               "control": str(self.fine), "control_type": "depth", "seed": 1}

        def render(graph):
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            visual.visual(job, self.dest, Path, render)
        with Image.open(self.dest / "control.png") as im:
            self.assertLess(np.asarray(im).max(), 130)

    def test_guided_video_track_keeps_a_visible_depth_ramp(self):
        from capabilities.guidedvideo.run import guides

        track = self.dest / "track"
        track.mkdir()
        for i, levels in enumerate((FINE, FINE[:, ::-1], FINE + 2000)):
            Image.fromarray(levels).save(track / f"{i:04d}.png")
        frames, masks = guides({"frames": 3, "width": 64, "height": 48, "track": str(track), "loop": False}, Path)
        for i, (frame, levels) in enumerate(zip(frames, (FINE, FINE[:, ::-1], FINE + 2000))):
            expected = np.rint(levels / 257).astype(np.uint8)
            with self.subTest(frame=i):
                np.testing.assert_array_equal(np.asarray(frame), np.repeat(expected[..., None], 3, axis=2))
                self.assertEqual(masks[i].getextrema(), (255, 255))

    def test_picture_review_panels_keep_the_ramp(self):
        import visual_review

        overview, *corners = visual_review.panels(self.fine)
        expected = np.rint(FINE / 257).astype(np.uint8)
        np.testing.assert_array_equal(np.asarray(overview)[..., 0], expected)
        self.assertEqual([panel.getextrema()[0] for panel in corners], [(117, 117), (120, 121)] * 2)

    def test_sheet_load_keeps_the_ramp_and_opaque_alpha(self):
        import sheet

        image, path = sheet.load(self.fine.name, self.dest, None, None)
        self.assertEqual(path, str(self.fine))
        np.testing.assert_array_equal(np.asarray(image)[..., 0], np.rint(FINE / 257).astype(np.uint8))
        self.assertEqual(image.getchannel("A").getextrema(), (255, 255))

    def test_terrain_resizes_a_depth_ramp_without_clipping_or_banding(self):
        import registry
        from capabilities.terrain import run as terrain

        job = registry.normalize({"kind": "terrain", "id": "land", "seed": 17, "input": str(self.fine),
                                  "size": 33, "hydraulic_iterations": 0, "thermal_iterations": 0})
        terrain.run(job, self.dest, Path, None)
        with Image.open(self.dest / "heightmap.png") as heightmap:
            height = np.asarray(heightmap)
        self.assertEqual(height.shape, (33, 33))
        self.assertGreaterEqual(height.min(), 30000)
        self.assertLessEqual(height.max(), 31000)
        self.assertEqual(len(np.unique(height)), 33)
        self.assertTrue((np.diff(height.astype(np.int32), axis=1) > 0).all())

    def test_health_measures_the_map_and_not_white(self):
        wide = np.tile(np.linspace(0, 65535, 64).astype(np.uint16), (48, 1))
        rows = []
        for levels in (wide, np.rint(wide / 257).astype(np.uint8)):
            im = Image.fromarray(levels)
            rows.append(health.record(self.fine, {"kind": "depth"}, image=im, size=im.size)["metrics"])
        self.assertEqual(rows[0], rows[1])


if __name__ == "__main__":
    unittest.main()

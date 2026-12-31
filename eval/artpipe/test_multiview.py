"""Offline directional planning, camera conditioning and end-to-end compositing."""

import contextlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import main
import multiview
import mvadapter_worker as worker
import runs
import steer
import visual


class MultiviewTests(unittest.TestCase):
    def test_block_offload_budget_covers_four_view_reserved_peak(self):
        self.assertEqual(worker.BLOCK_OFFLOAD_VRAM_MIB, 11462 + 826)

    def setUp(self):
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "subject.png"
        image = Image.new("RGBA", (40, 80))
        image.paste("red", (15, 20, 35, 60))
        image.save(self.source)
        self.view = dict(id="views", kind="multiview", input=str(self.source), seed=17)

    def test_plan_standalone_and_profile(self):
        plan = main.plan(dict(goal="multiview", input=str(self.source), views=8,
                              elevation=15, seed=17, variants=2))
        self.assertEqual(plan["needs"], ["mvadapter"])
        self.assertEqual([step["seed"] for step in plan["steps"]], [17, 18])
        self.assertEqual(multiview.angles(plan["steps"][0]), list(range(0, 360, 45)))
        deps = steer.dependencies(plan["steps"], main.locks())
        self.assertFalse(deps["nodes"])
        self.assertEqual({row["group"] for row in deps["files"]}, {"sdxl", "multiview"})
        self.assertEqual(len(deps["files"]), 1 + len(multiview.weights()))
        registry = main.model_registry.Registry()
        direct, chain = registry.chain(deps["files"])
        self.assertEqual(len(direct), len({item["id"] for item in direct}))
        self.assertIn("sdxl.base", {item["id"] for item in chain})
        self.assertNotIn("unknown", {item["license"] for item in direct})
        self.assertIsNone(main.comfy_graphs.build(plan["steps"][0]))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            main.plan({"steps": [dict(self.view, model="klein")]})
        recipe = main.plan(main.read_job("workflows/artpipe/multiview.json"))
        self.assertEqual(recipe["needs"], ["comfy/klein", "comfy/cutout", "mvadapter", "cpu"])

    def test_angle_count_controls_references(self):
        job = {"steps": [dict(self.view, angles=[-90, 0, 120]),
                         dict(id="key", kind="cutout", engine="birefnet", input="@views/frames/0002.png"),
                         dict(id="sheet", kind="atlas", input="@views")]}
        self.assertEqual(main.plan(job)["needs"], ["mvadapter", "comfy/cutout", "cpu"])
        for ref in ("@views", "@views/frames", "@views/frames/0003.png", "@views/../image.png"):
            job["steps"][1]["input"] = ref
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                main.plan(job)

    def test_reject_bad_options_before_inference(self):
        for change in (dict(views=True), dict(views=1), dict(views=17), dict(angles=[]),
                       dict(angles=[0, 360]), dict(angles=[0, 90], views=4),
                       dict(angles=[0, float("nan")]), dict(elevation=90), dict(elevation=True),
                       dict(resolution=560), dict(resolution=2048), dict(strength=-0.01),
                       dict(cfg=0), dict(steps=0), dict(seed=-1), dict(offload="bad"),
                       dict(negative=[]), dict(prompt=17), dict(unload_idle=1), dict(references=["x.png"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                main.plan({"steps": [dict(self.view, **change)]})

    def test_orthographic_controls_and_reference(self):
        controls = worker.camera_channels([0, 90, 180, 270], 0)
        for row, pos in zip(controls, [(0,-1,0), (1,0,0), (0,1,0), (-1,0,0)]):
            for i, value in enumerate(pos):
                self.assertAlmostEqual(2 * row[i] - 1, -value)
                self.assertAlmostEqual(2 * row[i+3] - 1, value)
        raised = worker.camera_channels([90], 30)[0]
        self.assertAlmostEqual(raised[5], 0.75)
        self.assertAlmostEqual(raised[3], (1 + math.sqrt(0.75)) / 2)
        image = worker.reference_image(self.source, 100)
        self.assertEqual((image.mode, image.size), ("RGB", (100, 100)))
        self.assertEqual(image.getpixel((50, 10)), (255, 0, 0))
        self.assertEqual(image.getpixel((29, 50)), (127, 127, 127))
        opaque = self.root / "opaque_card.png"
        card = Image.new("RGB", (60, 90), (212, 214, 218))
        card.paste((40, 60, 120), (20, 15, 40, 75))
        card.save(opaque)
        stripped = worker.reference_image(opaque, 100)
        self.assertEqual(stripped.getpixel((5, 5)), (127, 127, 127))
        self.assertEqual(stripped.getpixel((50, 50)), (40, 60, 120))
        Image.new("RGBA", (8, 8)).save(self.source)
        with self.assertRaisesRegex(ValueError, "alpha"):
            worker.reference_image(self.source, 256)

    def test_varied_reference_shapes_and_camera_orbits(self):
        sizes = [(1, 1), (48, 48), (11, 41), (83, 21), (13, 7),
                 (16, 33), (85, 33), (35, 18), (1, 600), (900, 1)]
        for i, (w, h) in enumerate(sizes):
            with self.subTest(size=(w, h)):
                src = Image.new("RGBA", (w + i, h + 2))
                src.paste("red", (i, 1, w + i, h + 1))
                buf = io.BytesIO()
                src.save(buf, "PNG")
                image = worker.reference_image(buf, 64)
                left, top, right, bottom = image.getchannel("R").point(
                    lambda p: 255 if p > 127 else 0).getbbox()
                self.assertLessEqual(abs(left + right - 64), 1)
                self.assertLessEqual(abs(top + bottom - 64), 1)
                self.assertEqual(max(right - left, bottom - top), int(64 * 0.8))
                self.assertLessEqual(abs((right-left)*h - (bottom-top)*w), max(w,h))
                count = 16 if i == 9 else 2 + i
                elevation = -89 + 178 * i / 9
                orbit = multiview.angles({"views": count})
                controls = worker.camera_channels(orbit, elevation)
                self.assertEqual(len(set(map(tuple, controls))), count)
                for row in controls:
                    self.assertAlmostEqual(sum((2*x-1)**2 for x in row[3:]), 1)
                    self.assertAlmostEqual(2*row[5]-1, math.sin(math.radians(elevation)))
                    for a, b in zip(row, row[3:]):
                        self.assertAlmostEqual(a + b, 1)

    def test_joint_pass_uses_exact_brief_and_seed(self):
        options = dict(multiview.DEFAULTS, seed=73, angles=[0, 45, 90, 180], strength=0.8,
                       steps=22, cfg=4, resolution=512, prompt="One figure", negative="Text")
        pipe, torch = mock.Mock(), mock.MagicMock()
        pipe.return_value.images = [Image.new("RGB", (512, 512))] * 4
        torch.cuda.mem_get_info.return_value = (14 * 2**30, 16 * 2**30)
        with (mock.patch("render_lock.render_lock") as lock,
              mock.patch.object(worker, "load_pipeline", return_value=pipe) as load,
              mock.patch.object(worker, "configure"), mock.patch.object(sys, "path", sys.path.copy()),
              mock.patch.dict(sys.modules, torch=torch), contextlib.ExitStack() as stack):
            def check_lock():
                lock.return_value.__enter__.assert_called_once()
                lock.return_value.__exit__.assert_not_called()
                return True
            torch.cuda.is_available.side_effect = check_lock
            worker.generate(stack, options, self.source, self.root, self.root, self.root, "base")
        lock.return_value.__exit__.assert_called_once()
        load.assert_called_once_with("base", self.root, 4, torch)
        pipe.assert_called_once()
        args = pipe.call_args.kwargs
        self.assertEqual(args["num_images_per_prompt"], 4)
        self.assertEqual((args["width"], args["height"], args["num_inference_steps"]), (512,512,22))
        self.assertEqual((args["prompt"], args["negative_prompt"]), ("One figure", "Text"))
        self.assertEqual(args["reference_conditioning_scale"], 0.8)
        torch.Generator.return_value.manual_seed.assert_called_once_with(73)
        torch.tensor.assert_called_once_with(worker.camera_channels(options["angles"], 0))

    def test_device_transfer_preserves_reference_features(self):
        def transfer(data):
            # Both Accelerate and Diffusers rebuild nested mappings on transfer.
            return {k: transfer(v) for k, v in data.items()} if isinstance(data, dict) else data

        unet = mock.Mock()
        unet.attn_processors = {"self": mock.Mock(use_ref=True), "cross": mock.Mock(use_ref=False)}
        worker.preserve_reference_cache(unet)
        hook, = unet.register_forward_pre_hook.call_args.args
        self.assertTrue(unet.register_forward_pre_hook.call_args.kwargs["with_kwargs"])
        for count in (1, 2, 8):
            cache = {}
            args = {"cross_attention_kwargs": {"cache_hidden_states": cache}}
            hook(unet, (), args)
            for _ in range(count):
                args = transfer(args)
            writer = args["cross_attention_kwargs"]["cache_hidden_states"]
            writer["self"], writer["cross"] = count, -1
            self.assertEqual(cache, {"self": count})
            args = {"cross_attention_kwargs": {"ref_hidden_states": cache}}
            hook(unet, (), args)
            self.assertIs(args["cross_attention_kwargs"]["ref_hidden_states"], cache)

    def test_offline_subprocess_failure_is_visible(self):
        options = dict(multiview.DEFAULTS, model="sdxl", angles=[0, 90, 180, 270])
        with (mock.patch.object(multiview, "missing", return_value=[]),
              mock.patch.object(multiview, "weights", return_value=[]),
              mock.patch.object(multiview, "runtime_path", side_effect=lambda p: self.root / p),
              mock.patch.object(multiview.subprocess, "run") as run):
            def failing_worker(command, **kwargs):
                self.assertIn("packages/mvadapter", Path(command[0]).as_posix())
                self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
                self.assertEqual(json.loads(kwargs["input"])["reference"], str(self.source))
                kwargs["stderr"].write("test error")
                return mock.Mock(returncode=1)
            run.side_effect = failing_worker
            with self.assertRaisesRegex(RuntimeError, "test error"):
                multiview._generate(options, self.source, self.root)

    def test_matte_graph_atlas_and_bundle(self):
        self.enterContext(mock.patch.object(main.probe, "nvidia", return_value=[{"name": "GPU", "type": "cuda", "vram_mib": 16384}]))
        def synthesize(options, source, dest):
            self.assertEqual(source, self.source)
            self.assertEqual(options["angles"], [0, 90, 180, 270])
            self.assertEqual((options["prompt"], options["negative"]), ("", ""))
            (dest / "frames").mkdir()
            for i in range(4):
                frame = Image.new("RGBA", (256, 256), "white")
                frame.paste("red", (90, 20 + i, 150, 230 + i))
                frame.save(dest / "frames" / f"{i:04d}.png")
            return {"peak_allocated_mib": 512}

        def matte(graph, dest, report, checkpoint, *args, **kwargs):
            i = len(calls)
            path = dest.parent / "views/frames" / f"{i:04d}.png"
            expected = visual.visual({"kind": "cutout", "input": str(path)}, dest, Path, lambda g: g)
            self.assertEqual(graph, expected)
            calls.append(path)
            with Image.open(path) as rgb:
                rgb.putalpha(rgb.getchannel("G").point(lambda v: 255 - v))
                matte_path = dest / f"pass-{i+1:02d}.png"
                rgb.save(matte_path)
            return matte_path

        calls = []
        job = main.read_job("workflows/artpipe/multiview.json")
        job["steps"] = [dict(self.view, resolution=256), *job["steps"][2:]]
        with (mock.patch.object(main, "ROOT", self.root), mock.patch.object(main, "OUT", self.root / "output/artpipe"),
              mock.patch("installation.Plan.require"),
              mock.patch.object(main.comfy_graphs, "preflight", return_value={"ok": True}),
              mock.patch.object(main, "api", side_effect=AssertionError("live API")),
              mock.patch("execution.fingerprint", return_value={"fixture": "0" * 64}),
              mock.patch.object(main.model_registry.Verifier, "verify",
                                lambda verifier, rows: verifier.models.chain(rows)),
              mock.patch.object(multiview, "_generate", side_effect=synthesize),
              mock.patch.object(main, "execute", side_effect=matte)):
            result = main.run(job)
        self.assertEqual(len(calls), 4)
        meta = json.loads((self.root / result["results"]["views"]).read_text())
        self.assertEqual(meta["angles"], [0, 90, 180, 270])
        self.assertEqual(meta["generation"]["seed"], 17)
        sheet = self.root / result["results"]["sheet"]
        frames = json.loads(sheet.with_suffix(".json").read_text())["frames"]
        with Image.open(sheet) as image:
            heights = []
            for row in frames:
                cell = row["frame"]
                x, y = cell["x"], cell["y"]
                alpha = image.crop((x, y, x + cell["w"], y + cell["h"])).getchannel("A")
                _, top, _, bottom = alpha.getbbox()
                self.assertEqual(bottom, cell["h"] - 2)
                heights.append(bottom - top)
        self.assertEqual(len(heights), 4)
        self.assertLessEqual(max(heights), 1.1 * min(heights))
        run = runs.Run(self.root, result["manifest"], home=self.root)
        bundle = self.root / run.bundle(["views", "sheet"])["review"]
        self.assertTrue((bundle.parent / "views/frames/0003.png").is_file())
        calls[0].write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            run.bundle(["views"])


class MVAdapterWorkerContractTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_studio_backdrop_ignores_small_and_nonuniform_sources(self):
        for size in ((7, 11), (11, 7)):
            with self.subTest(size=size):
                tiny = Image.new("RGBA", size, "white")
                tiny.paste("red", (2, 2, 5, 6))
                self.assertIs(worker._strip_opaque_backdrop(tiny), tiny)
        colors = np.full((16, 16, 4), [190, 200, 210, 255], dtype=np.uint8)
        colors[1:-1, 1:-1] = [100, 10, 20, 255]
        source = Image.fromarray(colors)
        expected = np.full((16, 16), 255, dtype=np.uint8)
        expected[[0, -1], :] = 0
        expected[:, [0, -1]] = 0
        np.testing.assert_array_equal(np.asarray(worker._strip_opaque_backdrop(source))[..., 3], expected)
        with mock.patch.object(np, "percentile", return_value=24.5):
            self.assertIs(worker._strip_opaque_backdrop(source), source)

    def test_studio_backdrop_floods_each_border_but_preserves_enclosed_highlights(self):
        red = (30, 75, 100, 255)
        gray = (200, 200, 200, 255)
        source = Image.new("RGBA", (18, 18), gray)
        source.paste(red, (3, 3, 15, 15))
        paths = [
            [(5, y) for y in range(7)],
            [(12, y) for y in range(11, 18)],
            [(x, 9) for x in range(9)],
            [(x, 8) for x in range(11, 18)],
        ]
        for path in paths:
            for point in path:
                source.putpixel(point, gray)
        enclosed = (10, 10)
        source.putpixel(enclosed, gray)
        source.putpixel((5, 6), (220, 200, 200, 255))
        result = worker._strip_opaque_backdrop(source)
        alpha = np.asarray(result)[..., 3]
        expected = np.asarray(source)[..., 0] == 200
        expected[enclosed[1], enclosed[0]] = False
        expected_alpha = np.where(expected, 0, 255)
        expected_alpha[6, 5] = 14
        np.testing.assert_array_equal(alpha, expected_alpha)
        np.testing.assert_array_equal(np.asarray(result)[..., :3], np.asarray(source)[..., :3])
        with mock.patch.object(np, "percentile", return_value=(20 / .85 - 14) / 2.4):
            matte = worker._strip_opaque_backdrop(source)
        self.assertEqual(matte.getpixel((5, 6))[3], 0)
        source.putpixel((5, 6), (222, 200, 200, 255))
        matte = worker._strip_opaque_backdrop(source)
        self.assertEqual(matte.getpixel((5, 6))[3], 21)
        source.putpixel((5, 6), (226, 200, 200, 255))
        with mock.patch.object(np, "percentile", return_value=5.25):
            matte = worker._strip_opaque_backdrop(source)
        self.assertEqual(matte.getpixel((5, 6))[3], 19)


    def test_independent_backdrop_tunnels_start_at_each_outer_border(self):
        gray = (200, 200, 200, 255)
        red = (40, 50, 60, 255)
        source = Image.new("RGBA", (18, 18), gray)
        for box in ((1, 0, 10, 6), (9, 12, 17, 18), (0, 8, 6, 14), (13, 5, 18, 11)):
            source.paste(red, box)
        for points in (
            [(4, y) for y in range(4)] + [(5, 3)],
            [(12, y) for y in range(14, 18)] + [(13, 14)],
            [(x, 10) for x in range(4)] + [(3, 11)],
            [(x, 8) for x in range(14, 18)] + [(14, 9)],
            [(6, 0), (6, 1), (8, 0), (10, 16), (10, 17), (15, 17), (17, 6)],
        ):
            for point in points:
                source.putpixel(point, gray)
        with mock.patch.object(np, "percentile", return_value=0.):
            result = worker._strip_opaque_backdrop(source)
        np.testing.assert_array_equal(np.asarray(result)[..., 3],
                                      np.where(np.asarray(source)[..., 0] == 200, 0, 255))

    def test_backdrop_color_budget_reads_only_the_outer_sample_rows_and_columns(self):
        yy, xx = np.indices((20, 24))
        pixels = np.dstack((200 + xx % 9, 212 + yy % 4, 226 + (xx + yy) % 5,
                            np.full((20, 24), 255))).astype(np.uint8)
        pixels[5:-5, 5:-5, :3] = [70, 80, 90]
        edge = np.concatenate([pixels[0, :, :3], pixels[-1, :, :3], pixels[:, 0, :3], pixels[:, -1, :3]],
                              axis=0).astype(float)
        expected = np.linalg.norm(edge - np.median(edge, axis=0), axis=1)

        def percentile(distances, quantile):
            np.testing.assert_allclose(distances, expected)
            self.assertEqual(quantile, 90)
            return 5.
        with mock.patch.object(np, "percentile", side_effect=percentile):
            worker._strip_opaque_backdrop(Image.fromarray(pixels))

    def test_studio_matte_uses_strict_foreground_thresholds_on_closed_ranges(self):
        source = Image.new("RGBA", (40, 40), (200, 200, 200, 255))
        source.paste((10, 10, 10, 255), (1, 1, 39, 39))
        for point in ((1, 20), (2, 20), (3, 20), (4, 20)):
            source.putpixel(point, (200, 200, 200, 255))
        with mock.patch.object(np, "percentile", return_value=0.):
            alpha = np.asarray(worker._strip_opaque_backdrop(source))[..., 3]
        self.assertEqual(np.count_nonzero(alpha), 1440)

        path = self.root / "ref.png"
        for alpha, scrub in ((250, True), (249, False)):
            reference = Image.new("RGBA", (10, 12), (150, 160, 170, alpha))
            reference.save(path)
            with mock.patch.object(worker, "_strip_opaque_backdrop", side_effect=lambda im: im) as matte:
                worker.reference_image(path, 16)
            self.assertEqual(matte.called, scrub)
        mixed = Image.new("RGBA", (6, 8), "white")
        mixed.putpixel((0, 0), (0, 0, 0, 249))
        mixed.save(path)
        with mock.patch.object(worker, "_strip_opaque_backdrop") as matte:
            worker.reference_image(path, 16)
        matte.assert_not_called()
        tiny_alpha = Image.new("RGBA", (5, 5))
        tiny_alpha.putpixel((1, 1), (255, 0, 0, 16))
        tiny_alpha.putpixel((3, 3), (0, 255, 0, 16))
        tiny_alpha.putpixel((0, 0), (0, 0, 255, 1))
        tiny_alpha.save(path)
        crop = Image.Image.crop
        bounds = []
        def remember(image, box):
            bounds.append(box)
            return crop(image, box)
        with mock.patch.object(Image.Image, "crop", remember):
            worker.reference_image(path, 16)
        self.assertEqual(bounds, [(1, 1, 4, 4)])

    def test_pipeline_configuration_uses_only_staged_weights_and_keeps_required_devices(self):
        pipe = mock.Mock()
        original_scheduler = pipe.scheduler
        pipe.unet.attn_processors = {"cross": SimpleNamespace(use_ref=True)}
        cls = SimpleNamespace(from_single_file=mock.Mock(return_value=pipe))
        shifted = SimpleNamespace(from_scheduler=mock.Mock(return_value="shifted"))
        safetensors_load = mock.Mock(return_value={"stub adapter": 1})
        model_files = {
            "mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl": SimpleNamespace(MVAdapterI2MVSDXLPipeline=cls),
            "mvadapter.schedulers.scheduling_shift_snr": SimpleNamespace(ShiftSNRScheduler=shifted),
            "safetensors.torch": SimpleNamespace(load=safetensors_load),
        }
        adapter = self.root / "mvadapter_i2mv_sdxl.safetensors"
        adapter.write_bytes(b"synthetic weights")
        checkpoint = self.root / "base.safetensors"
        fake_torch = SimpleNamespace(float16="half")
        with mock.patch.dict(sys.modules, model_files):
            self.assertIs(worker.load_pipeline(checkpoint, self.root, 4, fake_torch), pipe)
        cls.from_single_file.assert_called_once_with(checkpoint, config=str(self.root / "sdxl"), local_files_only=True,
                                                    torch_dtype="half", add_watermarker=False, disable_mmap=True)
        shifted.from_scheduler.assert_called_once_with(original_scheduler, shift_mode="interpolated", shift_scale=8.)
        self.assertEqual(pipe.scheduler, "shifted")
        pipe.init_custom_adapter.assert_called_once_with(num_views=4, copy_attn_weights=False)
        safetensors_load.assert_called_once_with(b"synthetic weights")
        pipe.load_custom_adapter.assert_called_once_with({"stub adapter": 1}, weight_name=adapter.name)
        pipe.unet.register_forward_pre_hook.assert_called_once()
        pipe.unet.eval.return_value.to.assert_called_once_with(dtype="half")
        pipe.cond_encoder.eval.return_value.to.assert_called_once_with(dtype="half")
        pipe.vae.enable_slicing.assert_called_once_with()
        pipe.set_progress_bar_config.assert_called_once_with(disable=True)
        worker.configure(pipe, "model", "fixture-cuda")
        pipe.enable_model_cpu_offload.assert_called_once_with(device="fixture-cuda")
        pipe.cond_encoder.to.assert_called_once_with("fixture-cuda")
        accelerator = SimpleNamespace(cpu_offload=mock.Mock())
        with mock.patch.dict(sys.modules, {"accelerate": accelerator}):
            worker.configure(pipe, "block", "fixture-cuda")
        pipe.vae.to.assert_called_once_with("fixture-cuda")
        pipe.unet.enable_group_offload.assert_called_once_with(onload_device="fixture-cuda", num_blocks_per_group=1)
        self.assertEqual(accelerator.cpu_offload.call_args_list, [
            mock.call(module, execution_device="fixture-cuda") for module in
            (pipe.text_encoder, pipe.text_encoder_2, pipe.cond_encoder)
        ])

    def test_generation_makes_room_through_the_shared_check_and_writes_exactly_named_rgba_frames(self):
        import comfy_server
        import host_info
        import render_lock
        import setup_settings

        mib = 1048576
        device = "cuda:1"
        free = 3 * 700 + 9500
        gpu = mock.Mock(
            is_available=mock.Mock(return_value=True),
            device_count=mock.Mock(return_value=2),
            mem_get_info=mock.Mock(return_value=((free - 2) * mib, 24000 * mib)),
            max_memory_allocated=mock.Mock(return_value=100 * mib + 1),
            max_memory_reserved=mock.Mock(return_value=400 * mib + 1),
        )
        generator = mock.Mock()
        generator.manual_seed.return_value = generator
        controls = mock.Mock()
        conditioned = mock.Mock()
        controls.__getitem__ = mock.Mock(return_value=conditioned)
        torch = SimpleNamespace(cuda=gpu, device=mock.Mock(return_value=device),
                                manual_seed=mock.Mock(), tensor=mock.Mock(return_value=controls),
                                Generator=mock.Mock(return_value=generator), inference_mode=contextlib.nullcontext)
        options = {"views": 3, "resolution": 768, "unload_idle": True, "offload": "model", "seed": 134,
                   "angles": [0, 90, 180], "elevation": 10, "prompt": "widget", "negative": "blur",
                   "steps": 5, "cfg": 2., "strength": .6}
        pipe = mock.Mock(return_value=SimpleNamespace(images=[
            Image.new("RGB", (3, 4), "red"), Image.new("L", (3, 4), 45), Image.new("RGB", (3, 4), "blue"),
        ]))
        with (mock.patch.dict(sys.modules, {"torch": torch}), mock.patch.object(sys, "path", list(sys.path)),
              mock.patch.object(render_lock, "render_lock", return_value=contextlib.nullcontext()) as lock,
              mock.patch.object(worker, "reference_image", return_value="reference") as reference,
              mock.patch.object(worker, "load_pipeline", return_value=pipe) as load,
              mock.patch.object(worker, "configure") as configure,
              mock.patch.object(comfy_server, "make_room", return_value=free) as room,
              mock.patch.object(worker.time, "monotonic", side_effect=[10., 12.1234]),
              mock.patch.object(host_info, "resolve_runtime_device", return_value=(device, 1)) as resolve,
              mock.patch.object(setup_settings, "configured_gpu_device", return_value="gpu"),
              contextlib.ExitStack() as stack):
            stats = worker.generate(stack, options, "fixture", self.root, self.root, self.root, "checkpoint")
            self.assertEqual(sys.path[0], str(self.root / "source"))
        self.assertEqual(stats, {"offload": "model", "free_before_mib": free, "inference_seconds": 2.123,
                                 "peak_allocated_mib": 101, "peak_reserved_mib": 401})
        self.assertEqual([p.name for p in sorted((self.root / "frames").glob("*.png"))],
                         ["0000.png", "0001.png", "0002.png"])
        with Image.open(self.root / "frames/0001.png") as gray:
            self.assertEqual((gray.mode, gray.getpixel((0, 0))), ("RGBA", (45, 45, 45, 255)))
        self.assertEqual((room.call_args.args[0](), room.call_args.args[1]), (free - 2, free))
        room.assert_called_once()
        load.assert_called_once_with("checkpoint", self.root, 3, torch)
        reference.assert_called_once_with("fixture", 768, 0.8)
        lock.assert_called_once_with(vram_mib=11600)
        resolve.assert_called_once_with("cuda", cuda_count=2, configured="gpu", gpu_required=True)
        configure.assert_called_once_with(pipe, "model", device)
        torch.manual_seed.assert_called_once_with(134)
        conditioned.expand.assert_called_once_with(3, 6, 768, 768)
        self.assertIs(pipe.call_args.kwargs["control_image"], conditioned.expand.return_value)
        self.assertEqual((pipe.call_args.kwargs["guidance_scale"], pipe.call_args.kwargs["num_images_per_prompt"]),
                         (2., 3))

    def test_unload_idle_false_never_touches_the_server(self):
        import comfy_server

        self.assertTrue(multiview.DEFAULTS["unload_idle"])
        torch = SimpleNamespace(device=str, cuda=mock.Mock(
            is_available=mock.Mock(return_value=True), device_count=mock.Mock(return_value=1),
            mem_get_info=mock.Mock(return_value=(4208 * 2**20, 16000 * 2**20))))
        options = {"views": 4, "resolution": 768, "offload": "model", "unload_idle": False}
        with (mock.patch.dict(sys.modules, {"torch": torch}), mock.patch.object(sys, "path", list(sys.path)),
              mock.patch.object(worker, "reference_image"), mock.patch.object(worker, "load_pipeline"),
              mock.patch("render_lock.render_lock", return_value=contextlib.nullcontext()),
              mock.patch("host_info.resolve_runtime_device", return_value=("cuda", 0)),
              mock.patch.object(comfy_server, "make_room") as room,
              contextlib.ExitStack() as stack, self.assertRaisesRegex(RuntimeError, "12300 MiB free VRAM on cuda .4208")):
            worker.generate(stack, options, "x", self.root, self.root, self.root, "y")
        room.assert_not_called()

    def test_missing_cuda_reports_the_resolution_scaled_memory_target(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with (mock.patch.dict(sys.modules, {"torch": fake}), mock.patch.object(sys, "path", list(sys.path)),
              mock.patch.object(worker, "reference_image"), mock.patch.object(worker, "load_pipeline"),
              mock.patch("render_lock.render_lock", return_value=contextlib.nullcontext()),
              contextlib.ExitStack() as stack, self.assertRaisesRegex(RuntimeError, "estimates 12782 MiB")):
            worker.generate(stack, {"views": 3, "resolution": 960, "offload": "model"}, "x", self.root, self.root, self.root, "y")

    def test_block_offloading_starts_below_its_estimate(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with (mock.patch.dict(sys.modules, {"torch": fake}), mock.patch.object(sys, "path", list(sys.path)),
              mock.patch.object(worker, "reference_image"), mock.patch.object(worker, "load_pipeline"),
              mock.patch("render_lock.render_lock", return_value=contextlib.nullcontext()) as lock,
              contextlib.ExitStack() as stack, self.assertRaisesRegex(RuntimeError, "estimates 12782 MiB")):
            worker.generate(stack, {"views": 3, "resolution": 960, "offload": "block"}, "x", self.root, self.root, self.root, "y")
        lock.assert_called_once_with(vram_mib=worker.BLOCK_OFFLOAD_VRAM_MIB, starts_short=True)


if __name__ == "__main__":
    unittest.main()

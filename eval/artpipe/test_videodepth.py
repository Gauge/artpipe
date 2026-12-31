import builtins
from contextlib import contextmanager
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.videodepth import plan, run
import comfy_graphs
import depth_map
import job_fit
import registry
import steer


class VideoDepthTests(unittest.TestCase):
    def test_default_vram_budget_matches_the_depth_engine_measurement(self):
        spec = registry.PLUGINS["videodepth"]
        self.assertEqual(spec["options"]["engine"]["default"], "vda_small")
        self.assertEqual(spec["engines"]["da3"]["vram_mib"], 715 + 565)
        self.assertEqual(plan.vram_mib({"engine": "da3"}), 715 + 565)
        self.assertEqual(spec["engines"]["vda_small"]["vram_mib"], plan.card_mib(plan.patches(518)))
        self.assertEqual(plan.vram_mib({"device": "cpu"}), 0)
        for size, reserved in ((720, 1026), (1323, 1786), (2340, 3024), (4361, 5566)):     # measured at 832x458
            self.assertLess(reserved, plan.card_mib(size, 832 * 458))
            self.assertLess(plan.card_mib(size, 832 * 458), reserved + 900)

    def test_the_long_side_is_held_to_16_to_9(self):
        self.assertEqual(plan.patches(518, 832, 458), 36 * 65)
        self.assertEqual(plan.patches(518, 832, 832), 37 * 37)
        self.assertLessEqual(plan.patches(518, 2000, 400), plan.patches(518, 1777, 1000))

    @contextmanager
    def machine(self, room, size=(832, 458), count=12, hide="0"):
        """A card with this much usable memory and a clip of this size, whatever the test machine has."""
        import setup_settings

        with (patch.object(plan, "card_room", return_value=room), patch.object(plan, "clip", return_value=(count, size)),
              patch.object(setup_settings, "configured_gpu_device", return_value=None),
              patch.dict("os.environ", CUDA_VISIBLE_DEVICES=hide)):
            yield

    def test_time_counts_the_passes_and_where_it_runs(self):
        clip = {"kind": "videodepth", "engine": "vda_small", "resolution": 518, "device": "auto"}
        with self.machine(24000, count=44):
            card = plan.seconds(clip)
            slow = plan.seconds(clip | {"device": "cpu"})
        with self.machine(900, count=44):
            self.assertEqual(plan.seconds(clip), slow)
            self.assertEqual(plan.seconds(clip | {"device": "cuda"}), card)
        with self.machine(24000, count=44, hide=""):
            self.assertEqual(plan.seconds(clip), slow)
        with self.machine(None, count=44):
            self.assertEqual(plan.seconds(clip), (card[0], slow[1]))
        self.assertLess(card[1], 30)
        self.assertGreater(slow[0], 60)
        self.assertEqual(plan.cpu_seconds(2340, 22), (41, 100))
        self.assertGreater(plan.cpu_seconds(2340, 23)[0], 75)

    def test_the_place_follows_the_real_frame_size(self):
        for size, room, where in (((128, 128), 3000, "cuda"), ((832, 458), 3000, "cpu"), ((3840, 2160), 4400, "cpu"),
                                  ((832, 458), 4400, "cuda"), (None, 1500, "cpu"), (None, 4400, "either"), (None, 9000, "cuda")):
            with self.subTest(size=size, room=room), self.machine(room, size):
                self.assertEqual(plan.place({})[0], where)
                self.assertEqual(plan.place({}, size), plan.place({}))
        with self.machine(24000, hide=""):
            self.assertEqual(plan.place({})[0], "cpu")
            self.assertEqual(plan.vram_mib({}), 0)

    def test_times_of_the_card_and_the_processor_stay_apart(self):
        import step_measure

        step = registry.normalize({"kind": "videodepth", "id": "clip", "input": "in"})
        found = {}
        for room in (24000, 100):
            with self.machine(room):
                found[room] = next(iter(step_measure.identities([step], steer.backend, Path("/tmp"))))
        self.assertNotEqual(found[24000], found[100])
        for ran, kept in (("vda_small-cuda", 1), ("vda_small-cpu", 0)):       # it planned the card
            broker = Mock()
            with step_measure.record(broker, "scope", found[24000], {}) as observed:
                observed.ran = ran
            self.assertEqual(broker.record_step.call_count, kept)

    def test_multiview_without_an_engine_stays_with_da3(self):
        import main

        def job(**fields):
            return {"steps": [{"id": "clip", "kind": "videodepth", "input": "missing", "multiview": True, **fields}]}

        picked = {}
        with patch.object(main.contract, "step"), patch.object(main.contract, "declaration", return_value={}):
            step = main.validate(job(), picked=picked)["steps"][0]
            self.assertEqual(step["engine"], "da3")
            self.assertIn("multiview", picked["clip"])
            self.assertNotIn("engine", main.validate(job(multiview=False))["steps"][0])
            named = main.validate(job(engine="vda_small"))["steps"][0]
        plan.validate(registry.normalize(step))
        with self.assertRaisesRegex(ValueError, "set engine=da3"):
            plan.validate(registry.normalize(named))

    def test_a_strip_too_narrow_for_the_model_is_refused_with_a_way_out(self):
        with self.assertRaisesRegex(ValueError, "1024x16.*resolution to 294 or more"):
            plan.check_shape(140, 1024, 16)
        plan.check_shape(294, 1024, 16)
        with self.assertRaisesRegex(ValueError, "Pad the frames"):
            plan.check_shape(518, 9000, 3)
        with self.machine(24000, (1024, 16)), self.assertRaisesRegex(ValueError, "so narrow"):
            registry.normalize({"kind": "videodepth", "input": "in", "resolution": 140})
            plan.validate(registry.normalize({"kind": "videodepth", "input": "in", "resolution": 140}))

    def test_the_clip_is_counted_and_measured_where_it_exists(self):
        import paths

        with tempfile.TemporaryDirectory() as folder, patch.object(paths.Store, "local", side_effect=Path):
            for i in range(3):
                Image.new("RGB", (20, 10)).save(Path(folder) / f"{i}.png")
            self.assertEqual(plan.clip({"input": folder}), (3, (20, 10)))
        self.assertEqual(plan.clip({"input": "@take/frames"}), (plan.WINDOW, None))

    def test_doctor_names_the_place_that_the_run_takes(self):
        step = registry.normalize({"kind": "videodepth", "id": "clip", "input": "in"})
        host = {"ram_mib": 32000, "ram_available_mib": 30000, "hardware_probe": True, "devices": [{"type": "cuda"}],
                "device_resolution": {"ok": True, "device": {"vram_mib": 16000, "free_mib": 900}}}

        def row(**change):
            return job_fit.rows([step | change], host, [], steer.backend)[0]

        with self.machine(900):
            self.assertEqual((row()["verdict"], row()["vram_mib"]), ("now", 0))
            self.assertRegex(row()["reason"], "runs on the processor: It needs .* 900 MiB")
            self.assertEqual(row(device="cuda")["verdict"], "here")
            self.assertEqual(row(device="cpu")["vram_mib"], 0)
            missing = SimpleNamespace(problems=["x"], step_problems=lambda step: ["x"], model_needs=[])
            self.assertNotIn("GPU", job_fit.rows([step], host, [], steer.backend, inventory=missing)[0]["reason"])
        host["device_resolution"]["device"]["free_mib"] = 9000
        with self.machine(9000):
            self.assertNotIn("processor", row()["reason"])
        with self.machine(9000, hide=""):
            self.assertIn("No graphics card", row()["reason"])

    def test_shared_range(self):
        for h, w in ((3, 8), (17, 7), (1, 1)):
            clip = np.arange(4 * h * w, dtype=np.float32).reshape(4, h, w)
            depth = run.normalize(clip)
            self.assertEqual(depth.min(), 0)
            self.assertEqual(depth.max(), 1)
            self.assertTrue(np.all(depth[:-1] < depth[1:]))
            self.assertTrue(np.all(run.normalize(clip * 0) == 0))
        with self.assertRaises(ValueError):
            run.normalize(np.array([np.nan]))
        rows = plan.weights({"engine": "vda_small"}, [])
        self.assertEqual([r["group"] for r in rows if r["path"].startswith("models/")],
                         ["Video-Depth-Anything-Small"])

    def test_dynamic_batch_schema(self):
        template = {"prefix": "image", "min": 1, "max": 3, "input": {"required": {"image": ["IMAGE"]}}}
        schema = {"required": {"images": ["COMFY_AUTOGROW_V3", {"template": template}]}}
        fields = list(comfy_graphs._fields(schema, {}))
        self.assertEqual([name for name, _, required in fields if required], ["images.image0"])
        self.assertEqual(fields[-1][0], "images.image2")
        nodes = {"Batch": {"input": schema}, "Frame": {"output": ["IMAGE"]}}
        values = {"images.image0": ["1", 0]}
        graph = {"1": {"class_type": "Frame", "inputs": {}}, "2": {"class_type": "Batch", "inputs": values}}
        self.assertFalse(comfy_graphs.validate_graph(graph, nodes, "view"))
        values["images.image3"] = values.pop("images.image0")
        errors = comfy_graphs.validate_graph(graph, nodes, "view")
        self.assertEqual({e["cause"] for e in errors}, {"missing_input", "unknown_input"})

        names_tpl = {"names": ["image_1", "image_2"], "min": 0, "input": {"required": {"image": ["IMAGE"]}}}
        names_schema = {"required": {"images": ["COMFY_AUTOGROW_V3", {"template": names_tpl}]}}
        names_fields = list(comfy_graphs._fields(names_schema, {}))
        self.assertEqual([name for name, _, _ in names_fields], ["images.image_1", "images.image_2"])
        self.assertFalse(any(required for _, _, required in names_fields))
        names_nodes = {"Encode": {"input": names_schema}, "Frame": {"output": ["IMAGE"]}}
        self.assertFalse(comfy_graphs.validate_graph({"1": {"class_type": "Encode", "inputs": {}}}, names_nodes, "t2i"))
        self.assertFalse(comfy_graphs.validate_graph(
            {"1": {"class_type": "Frame", "inputs": {}}, "2": {"class_type": "Encode", "inputs": {"images.image_1": ["1", 0]}}},
            names_nodes,
            "edit",
        ))


class SteadyDepthTests(unittest.TestCase):
    def test_a_slow_slope_loses_its_eight_bit_terraces_and_edges_stay(self):
        slope = np.tile(np.linspace(.4, .45, 200, dtype=np.float32), (60, 1))
        slope[:, 120:] += .3
        steps = np.rint(slope * 255) / 255
        smooth = depth_map.unstep(steps.astype(np.float32))
        self.assertLessEqual(np.abs(smooth - steps).max(), .5 / 255 + 1e-6)
        bend = lambda d: np.abs(np.diff(d[30, 10:110], 2)).max()
        self.assertLess(bend(smooth), .2 * bend(steps))
        self.assertGreater(smooth[30, 120] - smooth[30, 119], .29)

    def test_a_still_background_keeps_its_depth_while_a_figure_walks_in(self):
        rng = np.random.default_rng(3)
        picture, figure = (rng.integers(0, 255, (h, w, 3), np.uint8) for h, w in ((60, 90), (40, 30)))
        scene = np.tile(np.linspace(.2, .7, 90, dtype=np.float32), (60, 1))
        frames, depths = [], []
        for i in range(40):                     # each frame is stretched to its own range, as the model does
            frame, depth = picture.copy(), scene.copy()
            frame[20:, i:i + 30], depth[20:, i:i + 30] = figure, 1 + .02 * i
            depth += rng.normal(0, .01, depth.shape)
            frames.append(frame)
            depths.append(run.normalize(depth).astype(np.float32))
        visible = [np.ones((60, 90), bool)] * 40
        still = np.s_[:20]
        spread = lambda clip: np.stack([d[still].mean() for d in clip]).std()
        steady = run.level(depths, visible, True, frames)
        self.assertLess(spread(steady), .4 * spread(run.level(depths, visible, True)))
        self.assertLess(spread(steady), .01)
        self.assertAlmostEqual(steady[-1][still].std() / steady[0][still].std(), 1, delta=.1)   # no shrinking over the clip


class VideoDepthRuntimeTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.seq = self.root / "frames"
        self.seq.mkdir()
        self.dest = self.root / "output"
        self.dest.mkdir()
        self.step = dict(input="frames", engine="da3", resolution=560, stability=.25, relief=.5)

    def frames(self):
        first = self.seq / "02.png"
        last = self.seq / "09.png"
        image = Image.new("RGB", (3, 4), (19, 89, 170))
        image.save(first)
        Image.new("RGBA", (3, 4), (225, 120, 90, 64)).save(last)
        return [first, last]

    def test_depth_range_subtracts_nonzero_minimum_and_rejects_nonfinite_values(self):
        values = np.array([[[-2., -1.], [0., 2.]], [[4., 5.], [6., 8.]]])
        np.testing.assert_allclose(run.normalize(values), [[[0., .1], [.2, .4]], [[.6, .7], [.8, 1.]]])
        np.testing.assert_array_equal(run.normalize(np.full((2, 3, 4), -13.)), np.zeros((2, 3, 4)))
        with self.assertRaisesRegex(ValueError, "^Non-finite video depth$"):
            run.normalize(np.array([.5, -np.inf]))

    def test_sequence_writes_depth_and_normals_at_minimum_registered_size(self):
        sequence = self.frames()
        arrays = np.stack([np.full((4, 3), .25), np.full((4, 3), .75)]).astype(np.float32)
        renderer = Mock()
        with patch.object(run.litsprite, "_depths", return_value=arrays) as model:
            path = run.run(self.step | {"stability": 0}, self.dest, self.root.joinpath, renderer)
        model.assert_called_once_with(sequence, (3, 4), self.step | {"stability": 0, "model": "depth"}, self.dest, renderer)
        self.assertEqual(path, self.dest / "clip.json")
        self.assertEqual(path.read_text(), json.dumps({
            "size": [3, 4], "frames": [
                {"source": f"{name}.png", "depth": f"depth/{i:04d}.png", "normal": f"normal/{i:04d}.png"}
                for i, name in enumerate(["02", "09"])
            ], "depth": "white is near", "normal": "opengl",
        }, indent=2))
        for i, (depth, alpha) in enumerate([(0, 255), (255, 64)]):
            with Image.open(self.dest / f"depth/{i:04d}.png") as image:
                self.assertEqual((image.mode, image.size, image.getpixel((1, 1))), ("RGBA", (3, 4), (depth, depth, depth, alpha)))
            with Image.open(self.dest / f"normal/{i:04d}.png") as image:
                self.assertEqual((image.mode, image.size, image.getpixel((1, 1))), ("RGBA", (3, 4), (128, 128, 255, alpha)))

    def test_temporal_selection_passes_frames_and_propagates_normal_stabilizer_state(self):
        self.frames()
        arrays = np.stack([np.full((4, 3), .125), np.full((4, 3), .625)])
        state = object()
        frame_calls = []
        masks = np.full((4, 3, 4), 73, dtype=np.uint8)
        normals = np.full((4, 3, 4), 119, dtype=np.uint8)

        def maps(frame, allowed, depth, previous):
            frame_calls.append(frame)
            self.assertEqual(allowed, run.litsprite.DEFAULTS | {"method": "depth", "stability": .25, "blur": 1.2, "strength": 1.5})
            np.testing.assert_allclose(depth, len(frame_calls)-1)
            self.assertIs(previous, state if len(frame_calls) > 1 else None)
            shape = (4, 3, 4)
            self.assertEqual(frame.shape, shape)
            return {"height": masks, "normal": normals}, state

        temporal = self.step | {"engine": "vda_small"}
        with (
            patch.object(run, "temporal", return_value=(arrays, {"device": "cpu", "reason": "card is full"})) as infer,
            patch.object(run.litsprite, "_depths", side_effect=AssertionError("wrong depth engine")),
            patch.object(run.litsprite, "_frame", side_effect=maps),
        ):
            run.run(temporal, self.dest, self.root.joinpath, None)
        self.assertEqual(infer.call_args.args[0], temporal)
        self.assertEqual(len(infer.call_args.args[1]), 2)
        self.assertEqual([frame[0, 0].tolist() for frame in infer.call_args.args[1]],
                         [[19, 89, 170, 255], [225, 120, 90, 64]])
        with Image.open(self.dest / "depth/0001.png") as depth, Image.open(self.dest / "normal/0001.png") as normal:
            np.testing.assert_array_equal(depth, masks)
            np.testing.assert_array_equal(normal, normals)
        self.assertEqual(json.loads((self.dest / "clip.json").read_text())["device"], "cpu")
        self.assertEqual(run.warnings(temporal, self.dest), ["card is full"])

    def test_auto_takes_the_card_and_falls_back_with_the_reason_and_the_time(self):
        frames, depth = [np.zeros((4, 3, 4), np.uint8)] * 2, np.ones((2, 4, 3))
        step = {"engine": "vda_small", "resolution": 518, "device": "auto"}
        reports = []

        def worker(command, env, name):
            folder = Path(command[-1])
            self.assertEqual(np.load(folder / "frames.npy").shape, (2, 4, 3, 3))
            np.save(folder / "depth.npy", depth)
            (folder / "report.json").write_text(json.dumps({"reason": reports[-1]}))

        with patch("worker_run.run", side_effect=worker), patch.object(run, "infer", return_value=depth * 0) as cpu:
            reports.append(None)
            result, ran = run.temporal(step, frames)
            np.testing.assert_array_equal(result, depth)
            self.assertEqual(ran, {"device": "cuda"})
            cpu.assert_not_called()
            reports.append("It needs 4250 MiB")
            result, ran = run.temporal(step, frames)
            cpu.assert_called_once_with(step, frames, "cpu")
            self.assertEqual(ran["device"], "cpu")
            self.assertRegex(ran["reason"], r"It needs 4250 MiB\. The processor .* about \d+ to \d+ s")

    def test_the_lean_attention_gives_the_same_picture_attention(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not in the test environment")

        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.num_heads, self.scale = 2, 4 ** -.5
                self.qkv, self.proj = torch.nn.Linear(8, 24), torch.nn.Linear(8, 8)

            def forward(self, x):
                b, n, c = x.shape
                q, k, v = self.qkv(x).reshape(b, n, 3, 2, 4).permute(2, 0, 3, 1, 4)
                return self.proj((((q * self.scale) @ k.transpose(-2, -1)).softmax(-1) @ v).transpose(1, 2).reshape(b, n, c))

        Attention.__module__ = "video_depth_anything.dinov2_layers.attention"
        net, x = torch.nn.Sequential(Attention()), torch.randn(2, 5, 8)
        before = net(x)
        run.lean(net)
        self.assertIn("forward", vars(net[0]))
        torch.testing.assert_close(net(x), before)

    def test_cutout_uses_the_whole_range_keeps_its_brightness_and_gets_shaped_normals(self):
        # The background of each frame is noise with another range, as DA3 gives for empty pixels.
        y, x = np.mgrid[:96, :80]
        ball = np.sqrt(np.clip(1 - ((x - 40) / 24) ** 2 - ((y - 48) / 24) ** 2, 0, None))
        depths = []
        for i, (offset, gain) in enumerate([(.42, .15), (.55, .1), (.3, .2), (.45, .12)]):
            rgba = np.zeros((96, 80, 4), np.uint8)
            rgba[ball > 0] = (90, 120, 60, 255)
            Image.fromarray(rgba).save(self.seq / f"{i}.png")
            noise = np.random.default_rng(i).random((96, 80))
            depths.append((np.rint(np.where(ball > 0, offset + gain * ball, noise) * 255) / 255).astype(np.float32))
        with patch.object(run.litsprite, "_depths", return_value=depths):
            run.run(self.step | {"stability": 0}, self.dest, self.root.joinpath, None)
        heights, normals = ([np.asarray(Image.open(self.dest / f"{kind}/{i:04d}.png"))[..., :3].astype(int) for i in range(4)]
                            for kind in ("depth", "normal"))
        for height, normal in zip(heights, normals):
            inside = height[..., 0][ball > .2]
            self.assertGreater(np.ptp(inside), 150)
            self.assertLess(abs(inside.mean() - heights[0][..., 0][ball > .2].mean()), 6)
            self.assertLess(normal[48, 22, 0], 90)                   # the left side looks left, the right side right
            self.assertGreater(normal[48, 58, 0], 165)

    def test_no_sequence_mismatched_dimensions_and_missing_frames_are_explicit_errors(self):
        with self.assertRaisesRegex(ValueError, "^Expected a PNG sequence$"):
            run.run(self.step, self.dest, self.root.joinpath, None)
        path, other = self.frames()
        Image.new("RGBA", (2, 4)).save(path)
        with self.assertRaisesRegex(ValueError, "^Use registered PNG frames of equal size, at least 3x3$"):
            run.run(self.step, self.dest, self.root.joinpath, None)
        Image.new("RGBA", (3, 4)).save(path)
        Image.new("RGBA", (4, 3)).save(other)
        with self.assertRaisesRegex(ValueError, "^Use registered PNG frames of equal size, at least 3x3$"):
            run.run(self.step, self.dest, self.root.joinpath, None)
        self.frames()
        with patch.object(run.litsprite, "_depths", return_value=[]):
            with self.assertRaisesRegex(ValueError, r"zip\(\) argument 2 is longer"):
                run.run(self.step, self.dest, self.root.joinpath, None)
        self.assertFalse((self.dest / "clip.json").exists())

    def test_temporal_loads_the_pinned_cpu_weights_and_removes_temporary_package_paths(self):
        events = []
        net = Mock()
        net.modules.return_value = []
        net.to.return_value = net
        raw = np.arange(24, dtype=np.float32).reshape(2, 4, 3) - 11
        net.infer_video_depth.return_value = (raw, {})
        factory = Mock(return_value=net)
        ext = SimpleNamespace(VideoDepthAnything=factory)
        initial = sys.path.copy()
        packages = [str(self.root / "packages/vda"), str(self.root / "fixtures/backbone.whl")]
        original_import = builtins.__import__

        def import_model(name, *args, **kwargs):
            if name == "video_depth_anything.video_depth":
                self.assertEqual(sys.path, packages + initial)
                return ext
            return original_import(name, *args, **kwargs)

        @contextmanager
        def mode():
            events.append("start")
            yield
            events.append("finish")

        torch = SimpleNamespace(load=Mock(return_value={"fixture": 7}), inference_mode=mode)
        frames = [np.ones((4, 3, 4), dtype=np.uint8)*ch for ch in [7, 12]]
        with (
            patch.object(sys, "path", initial.copy()),
            patch.object(builtins, "__import__", side_effect=import_model),
            patch.dict(sys.modules, {"torch": torch}),
            patch.object(run, "runtime_path", side_effect=self.root.joinpath),
            patch.object(run, "weights", return_value=[{"path": "models/checkpoint.pt"}, {"path": "fixtures/backbone.whl"}]),
        ):
            result = run.infer(self.step, frames, "cpu")
            self.assertEqual(sys.path, initial)
        factory.assert_called_once_with(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
        torch.load.assert_called_once_with(self.root / "models/checkpoint.pt", map_location="cpu", weights_only=True)
        net.load_state_dict.assert_called_once_with({"fixture": 7})
        net.eval.assert_called_once_with()
        np.testing.assert_array_equal(net.infer_video_depth.call_args.args[0], np.stack(frames)[..., :3])
        self.assertEqual(net.infer_video_depth.call_args.kwargs, dict(target_fps=None, input_size=560, device="cpu", fp32=True))
        self.assertEqual(events, ["start", "finish"])
        np.testing.assert_allclose(result, np.arange(24).reshape(2, 4, 3)/23)

    def test_vda_loader_enforces_weights_only_and_caches_verified_safetensors(self):
        import hashlib

        ckpt = self.root / "video_depth_anything_vits.pth"
        ckpt.write_text(json.dumps({"layer.weight": [1.0, -2.0]}), encoding="utf-8")
        calls = []

        def strict_torch_load(location, map_location=None, **kwargs):
            if kwargs.get("weights_only") is not True:
                raise AssertionError(f"torch.load missing weights_only=True: {kwargs!r}")
            calls.append((str(location), map_location, dict(kwargs)))
            return json.loads(Path(location).read_text(encoding="utf-8"))

        fake_st_torch = SimpleNamespace(
            save_file=lambda sd, path, metadata=None: Path(path).write_text(
                json.dumps({"tensors": sd, "metadata": metadata or {}}), encoding="utf-8"
            ),
            load_file=lambda path, device="cpu": json.loads(Path(path).read_text(encoding="utf-8"))["tensors"],
        )
        fake_st = SimpleNamespace(torch=fake_st_torch)
        fake_torch = SimpleNamespace(load=strict_torch_load)

        with patch.dict(sys.modules, {"torch": fake_torch, "safetensors": fake_st, "safetensors.torch": fake_st_torch}):
            first = run._safe_vda_state_dict(ckpt, home=self.root)
            self.assertEqual(first, {"layer.weight": [1.0, -2.0]})
            self.assertEqual(len(calls), 1)

            st_path = self.root / "data/artpipe/cache/vda/video_depth_anything_vits.safetensors"
            rec_path = self.root / "data/artpipe/cache/vda/video_depth_anything_vits.sha256"
            self.assertTrue(st_path.is_file() and rec_path.is_file())
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            self.assertEqual(rec["source_sha256"], hashlib.sha256(ckpt.read_bytes()).hexdigest())
            self.assertEqual(rec["safetensors_sha256"], hashlib.sha256(st_path.read_bytes()).hexdigest())

            second = run._safe_vda_state_dict(ckpt, home=self.root)
            self.assertEqual(second, first)
            self.assertEqual(len(calls), 1)

            st_path.write_bytes(b"bad")
            third = run._safe_vda_state_dict(ckpt, home=self.root)
            self.assertEqual(third, first)
            self.assertEqual(len(calls), 2)

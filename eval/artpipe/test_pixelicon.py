from contextlib import contextmanager
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.pixelicon import plan, run


class PixelIconTests(unittest.TestCase):
    def test_ode_and_binary_alpha(self):
        for n in (1, 4, 30):
            x = np.zeros((4, 32, 32), dtype=np.float32)
            x[3, 0] = 2
            sample = run.integrate(x, lambda state, t: np.ones_like(state), n)
            self.assertTrue(np.allclose(sample, x - 1))
            image = run.rgba(sample)
            self.assertTrue(np.all(image[0, :, 3] == 255))
            self.assertFalse(np.any(image[1:]))
        with self.assertRaises(ValueError):
            plan.validate({"engine": "nyx", "input": "image.png"})
        self.assertEqual(plan.weights({"engine": "pixelize"}, []), [])


class Wording(unittest.TestCase):
    def test_plain_words_get_the_opening_nyx_was_trained_on(self):
        self.assertEqual(run.wording("a red potion "), "pixel art icon of a red potion")
        self.assertEqual(run.wording("Pixel art icon of a key"), "Pixel art icon of a key")
        # Entry #29: caller can disable English prefix with prompt_prefix=""
        self.assertEqual(run.wording("roter Heiltrank", prompt_prefix=""), "roter Heiltrank")
        self.assertEqual(run.wording("赤いポーション", prompt_prefix=""), "赤いポーション")


class PixelIconRuntimeTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_text_conditioning_returns_exact_truncation_padding_and_optional_attention_mask(self):
        class Tensor:
            def __init__(self, data):
                self.data = np.asarray(data)

            def __getitem__(self, key):
                return Tensor(self.data[key])

            def __setitem__(self, key, value):
                self.data[key] = value

            def bool(self):
                return Tensor(self.data.astype(bool))

            def numpy(self):
                return self.data

        ids = Tensor(np.arange(128).reshape(2, 64))
        attention = Tensor(np.tile(np.arange(64) % 4 == 2, (2, 1)))
        pool = np.array([[.5, 2., 3.], [5., 6., 7.]])
        hidden = np.arange(384).reshape(2, 64, 3)
        token = Mock(return_value={"input_ids": ids, "attention_mask": attention})
        encode = Mock(return_value=SimpleNamespace(pooler_output=Tensor(pool), last_hidden_state=Tensor(hidden)))
        tokenizer = Mock()
        tokenizer.from_pretrained.return_value = token
        text_model = Mock()
        text_model.from_pretrained.return_value.eval.return_value = encode
        events = []

        @contextmanager
        def inference():
            events.append("enter")
            yield
            events.append("leave")

        torch = SimpleNamespace(inference_mode=inference, ones_like=Mock(return_value=Tensor(np.ones((2, 64), dtype=np.int32))))
        transformers = SimpleNamespace(SiglipTextModel=text_model, SiglipTokenizer=tokenizer)
        with (
            patch.dict(sys.modules, {"torch": torch, "transformers": transformers}),
            patch.object(run, "runtime_path", side_effect=self.root.joinpath) as location,
        ):
            first = run.condition("chalk mushroom")
            token.return_value = {"input_ids": ids}
            second = run.condition("chalk mushroom")
        self.assertEqual([call.args for call in location.call_args_list], [("models/siglip-base-patch16-224",)]*2)
        for cls in (tokenizer, text_model):
            self.assertEqual([call.args for call in cls.from_pretrained.call_args_list],
                             [(self.root / "models/siglip-base-patch16-224",)]*2)
            self.assertEqual([call.kwargs for call in cls.from_pretrained.call_args_list], [{"local_files_only": True}]*2)
        self.assertEqual(token.call_args.args, (["chalk mushroom", ""],))
        self.assertEqual(token.call_args.kwargs, dict(padding="max_length", max_length=64, truncation=True, return_tensors="pt"))
        self.assertEqual(events, ["enter", "leave"]*2)
        self.assertEqual(torch.ones_like.call_args.args, (ids,))
        self.assertEqual(set(first), {"text_pool", "text_tokens", "text_mask"})
        np.testing.assert_array_equal(first["text_pool"], pool)
        np.testing.assert_array_equal(first["text_tokens"], hidden[:, :32])
        expected = np.tile(np.arange(32) % 4 == 2, (2, 1))
        expected[:, 0] = True
        np.testing.assert_array_equal(first["text_mask"], expected)
        np.testing.assert_array_equal(second["text_mask"], np.ones((2, 32), dtype=bool))

    def test_integrator_samples_heun_provisional_state_and_final_euler_step(self):
        calls = []

        def vel(state, t):
            calls.append((float(state[0]), t))
            return state + 2*t

        np.testing.assert_array_equal(run.integrate(np.array([3.]), vel, 2), [.1875])
        self.assertEqual(calls, [(3., 1.), (.5, .5), (1.375, .5)])

    def test_rgba_cleans_hidden_channels_and_keeps_zero_alpha_logit_visible(self):
        channels = np.array([
            [[-.5, 0., 1.4], [-1.2, .5, 0.7]],
            [[1.2, -1., 0], [.5, -.5, .3]],
            [[0.2, 0.7, -1], [0, 0, -0.3]],
            [[0, -0.125, 1], [.5, .25, -1]],
        ])
        result = run.rgba(channels)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.tolist(), [
            [[64, 255, 153, 255], [0, 0, 0, 0], [255, 128, 0, 255]],
            [[0, 191, 128, 255], [191, 64, 128, 255], [0, 0, 0, 0]],
        ])
        channels[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "^Non-finite Nyx output$"):
            run.rgba(channels)

    def test_pixelize_dispatch_passes_the_native_square_and_original_input(self):
        import pixelize

        target = self.root / "pixels.png"
        source = self.root / "source.png"
        Image.new("RGBA", (40, 40), "red").save(source)
        resolver = Mock(return_value=source)
        renderer = Mock()
        with patch.object(pixelize, "pixelize", return_value=target) as delegate:
            self.assertEqual(run.run({"engine": "pixelize", "input": "source.png", "seed": 45},
                                     self.root, resolver, renderer), target)
        step, dest, resolve, render = delegate.call_args.args
        self.assertEqual(step, dict(kind="pixelize", input="source.png", seed=45, size=[32, 32]))
        self.assertEqual((dest, resolve("source.png"), render), (self.root, source, renderer))

    def test_square_preserves_16_bit_contrast_before_backdrop_removal(self):
        path = self.root / "grey.png"
        grey = np.full((48, 64), 55000, dtype=np.uint16)
        grey[16:32, 16:48] = 20000
        Image.fromarray(grey).save(path)
        with Image.open(run.square(path, self.root)) as icon:
            self.assertEqual(icon.size, (64, 64))
            self.assertEqual(icon.getpixel((32, 32)), (78, 78, 78, 255))
            self.assertEqual(icon.getpixel((1, 10))[-1], 0)

    def test_plan_calls_for_a_cutout_on_an_uneven_opaque_backdrop(self):
        step = dict(id="icon", engine="pixelize", input="source.png")
        image = Image.new("RGBA", (80, 80), "white")
        image.paste("ivory", (20, 20, 60, 60))
        with patch("paths.code_root", self.root):
            image.save(self.root / step["input"])
            self.assertFalse(plan.plan_notes(step))
            image.paste("blue", (1, 1, 79, 79))
            image.save(self.root / step["input"])
            self.assertIn("cutout", plan.plan_notes(step)[0])
            image.paste("blue", (0, 0, 30, 80))
            image.save(self.root / step["input"])
            self.assertIn("cutout", plan.plan_notes(step)[0])
            image.putalpha(0)
            image.paste("red", (12, 12, 60, 60))
            image.save(self.root / step["input"])
            self.assertFalse(plan.plan_notes(step))
            self.assertFalse(plan.plan_notes(dict(engine="nyx", prompt="flower")))

    def test_plan_checks_visible_paper_at_icon_size(self):
        step = dict(id="icon", engine="pixelize", input="paper.png")
        image = Image.new("RGB", (128, 128), "white")
        image.paste("brown", (40, 24, 88, 104))
        image.putpixel((0, 0), (244, 244, 244))
        with patch("paths.code_root", self.root):
            image.save(self.root / step["input"])
            self.assertFalse(plan.plan_notes(step))
            image.paste("yellow", (10, 10, 22, 22))
            image.save(self.root / step["input"])
            self.assertFalse(plan.plan_notes(step))
            image.paste((248, 248, 248), (0, 108, 16, 128))
            image.save(self.root / step["input"])
            self.assertIn("cutout", plan.plan_notes(step)[0])
            self.assertEqual(run.flat_backdrop(image.convert("RGBA")).getpixel((10, 116))[-1], 255)
            image = Image.new("RGB", (128, 128), "white")
            image.paste("gray", (5, 5, 123, 123))
            image.save(self.root / step["input"])
            self.assertIn("cutout", plan.plan_notes(step)[0])

    def test_flat_backdrop_is_removed_before_reducing_pale_subjects(self):
        cases = [
            ((96, 96), (253, 253, 253), (252, 253, 253), "rectangle"),
            ((97, 73), (252, 252, 251), (249, 248, 247), "ellipse"),
            ((80, 112), (239, 248, 254), (236, 246, 250), "rectangle"),
            ((96, 96), (251, 245, 235), (247, 243, 234), "ellipse"),
            ((108, 84), (241, 252, 244), (239, 249, 240), "rectangle"),
        ]
        for i, (size, backdrop, subject, shape) in enumerate(cases):
            with self.subTest(size=size, shape=shape):
                image = Image.new("RGB", size, backdrop)
                width, height = size
                getattr(ImageDraw.Draw(image), shape)((width // 4, height // 4,
                                                      width * 3 // 4, height * 3 // 4), fill=subject)
                source = self.root / f"source-{i}.png"
                image.save(source)
                dest = self.root / f"icon-{i}"
                dest.mkdir()
                result = run.run({"engine": "pixelize", "input": source.name, "seed": 29}, dest,
                                 self.root.joinpath, None)
                with Image.open(result) as icon:
                    self.assertEqual(icon.size, (32, 32))
                    self.assertEqual(icon.getpixel((16, 16)), (*subject, 255))
                    self.assertEqual(icon.getpixel((0, 0)), (0, 0, 0, 0))
                    coverage = np.asarray(icon)[..., 3].mean() / 255
                    self.assertGreater(coverage, .1)
                    self.assertLess(coverage, .3)

    def test_a_wide_or_tall_picture_keeps_its_proportions(self):
        for size in ((320, 160), (160, 320)):
            with self.subTest(size=size):
                image = Image.new("RGBA", size)
                disc = Image.new("RGBA", (160, 160))
                ImageDraw.Draw(disc).ellipse((8, 8, 152, 152), fill=(200, 60, 30, 255))
                image.paste(disc, ((size[0] - 160) // 2, (size[1] - 160) // 2))
                image.save(self.root / "source.png")
                dest = self.root / f"out-{size[0]}"
                dest.mkdir()
                path = run.run({"engine": "pixelize", "input": "source.png", "seed": 3}, dest,
                               lambda name: self.root / name, None)
                with Image.open(path) as icon:
                    self.assertEqual(icon.size, (32, 32))
                    left, top, right, bottom = icon.getchannel("A").getbbox()
                self.assertLessEqual(abs((right - left) - (bottom - top)), 1)
                self.assertEqual([p.name for p in dest.iterdir() if p.is_dir()], [])

    def test_nyx_cpu_session_receives_cfg_batches_at_and_after_the_exact_time_threshold(self):
        inputs = {"text_pool": np.array([[17, 4], [29, 8]]), "text_tokens": np.arange(24).reshape(2, 4, 3),
                  "text_mask": np.array([[True, True, False, False], [True, False, False, False]])}
        noise = np.zeros((4, 32, 32), dtype=np.float32)
        noise[..., 0, 0] = [.5, .45, -.4, .25]
        noise[3, 0, 1] = -.25
        noise[:, 1, 0] = [1., .4, -.3, .75]
        rng = Mock()
        rng.standard_normal.return_value = noise
        options = SimpleNamespace()
        session = Mock()
        session_options = Mock(return_value=options)

        def evaluate(outputs, data):
            self.assertIsNone(outputs)
            self.assertEqual(set(data), {*inputs, "x", "t"})
            count = len(data["t"])
            self.assertEqual((data["x"].shape, data["x"].dtype, data["t"].dtype),
                             ((count, 4, 32, 32), np.float32, np.float32))
            for key, probe in inputs.items():
                np.testing.assert_array_equal(data[key], probe[:count])
            velocity = np.empty_like(data["x"])
            velocity[0] = .25
            if count == 2:
                velocity[1] = -.125
            return (velocity,)

        session.run.side_effect = evaluate
        create = Mock(return_value=session)
        ort = SimpleNamespace(SessionOptions=session_options, InferenceSession=create)
        for cfg, shapes in [(1., [1]*7), (2., [1, 2, 2, 2, 2, 2, 2])]:
            session.run.reset_mock()
            with (
                self.subTest(cfg=cfg),
                patch.dict(sys.modules, {"onnxruntime": ort}),
                patch.object(run, "condition", return_value=inputs) as prompt,
                patch.object(run, "runtime_path", side_effect=self.root.joinpath) as location,
                patch.object(run.np.random, "default_rng", return_value=rng) as source,
            ):
                path = run.run({"engine": "nyx", "prompt": "chalk mushroom", "seed": 15, "iterations": 4, "cfg": cfg},
                               self.root, None, None)
            self.assertEqual(path, self.root / "pixel.png")
            self.assertEqual(options.intra_op_num_threads, 4)
            prompt.assert_called_once_with("pixel art icon of chalk mushroom")
            location.assert_called_once_with("models/nyx-image-36m/nyx-image-36m.onnx")
            source.assert_called_once_with(15)
            rng.standard_normal.assert_called_with((4, 32, 32), dtype=np.float32)
            self.assertEqual(create.call_args.args, (str(self.root / "models/nyx-image-36m/nyx-image-36m.onnx"), options))
            self.assertEqual(create.call_args.kwargs, {"providers": ["CPUExecutionProvider"]})
            times = [call.args[1]["t"].tolist() for call in session.run.call_args_list]
            self.assertEqual(times, [[t]*n for t, n in zip([1, .75, .75, .5, .5, .25, .25], shapes)])
            np.testing.assert_array_equal(session.run.call_args_list[0].args[1]["x"][0], noise)
            with Image.open(path) as image:
                self.assertEqual((image.mode, image.size), ("RGBA", (32, 32)))
                self.assertEqual(image.getpixel((0, 0)), (159, 153, 45, 255) if cfg == 1 else (0, 0, 0, 0))
                self.assertEqual(image.getpixel((1, 0)), (0, 0, 0, 0))
                self.assertEqual(image.getpixel((0, 1)), (223, 147, 57, 255) if cfg == 1 else (181, 105, 16, 255))

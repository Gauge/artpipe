"""Weight-free CPU checks of the cutout tensor and predictor contracts."""

from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

# Reference activations for the fixed seed and CPU inputs in the cases below.
SWIN_VALUES = [[1.615834, -0.327713, -1.118470, -0.169652],
               [-0.739106, -0.443780, -0.539297, 1.722183],
               [1.525725, -0.525218, -0.191292, -1.559135]]
BIREF_VALUES = [-0.153483, -0.060207, -0.062704, -0.121736]
BEN_VALUES = [-0.760903, -1.154963, 1.529914, 1.763123]
BEN_DECODE_VALUES = [[0.467829, 0.456503, 0.471977, 0.483573],
                     [0.521392, 0.526875, 0.398347, 0.683208]]
BIREF_FUSION_VALUES = [0, 0, 396.5, 410.75977, 805.5, 848.27930, 37.5, 80.27922]


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "torchvision", "safetensors")),
                     "cutout requires torch, torchvision and safetensors")
class CutoutModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import cutout_models

        cls.torch = torch
        cls.models = cutout_models

    def setUp(self):
        self.enterContext(self.torch.random.fork_rng(devices=[]))
        self.torch.manual_seed(41)
        self.enterContext(self.torch.inference_mode())

    def check(self, actual, values, *, atol=1e-5):
        self.torch.testing.assert_close(actual, self.torch.tensor(values, dtype=actual.dtype), atol=atol, rtol=0)

    def test_windows_and_ben_quadrants_keep_batch_and_spatial_order(self):
        t, m = self.torch, self.models
        x = t.arange(48).reshape(2, 4, 6, 1)
        w = m._window_partition(x, 2)
        self.assertEqual(w.shape, (12, 2, 2, 1))
        self.check(w[[0, 4, 6], :, :, 0], [[[0, 1], [6, 7]], [[14, 15], [20, 21]], [[24, 25], [30, 31]]])
        self.check(m._window_reverse(w, 2, 4, 6), x.tolist())
        quadrants = m._ben_img2patches(x.permute(0, 3, 1, 2).contiguous())
        self.check(quadrants[:, 0, 0, 0], [0, 24, 3, 27, 12, 36, 15, 39])
        self.check(m._ben_patches2img(quadrants), x.permute(0, 3, 1, 2).tolist())
        patches = m._BiRefDecoder._patches(x.permute(0, 3, 1, 2), t.zeros(2, 1, 2, 3))
        self.check(patches[:, :, 0, 0], [[0, 12, 3, 15], [24, 36, 27, 39]])

    def test_swin_shifted_windows_and_patch_merging_on_odd_grid(self):
        t, m = self.torch, self.models
        model = m.SwinBackbone(4, (2, 1), (2, 2), 2, include_stem=True).eval()
        x = (t.arange(3 * 9 * 13).reshape(1, 3, 9, 13) % 31).float() / 30
        attention = model.layers[0].blocks[1].attn
        with mock.patch.object(attention, "forward", wraps=attention.forward) as masked_attention:
            stem, first, last = model(x)
        mask = masked_attention.call_args.kwargs["mask"]
        self.check(mask[1], [[0, -100, 0, -100], [-100, 0, -100, 0],
                             [0, -100, 0, -100], [-100, 0, -100, 0]])
        self.assertEqual([tuple(feature.shape) for feature in (stem, first, last)],
                         [(1, 4, 3, 4), (1, 4, 3, 4), (1, 8, 2, 2)])
        self.check(t.stack((stem[0, :, 0, 0], first[0, :, 2, 3], last[0, :4, 1, 1])),
                   SWIN_VALUES, atol=2e-5)
        mlp = m._Mlp(3)
        self.assertEqual(tuple(mlp.fc2.weight.shape), (3, 3))
        self.assertEqual(tuple(m._Mlp(3, 5, 2)(t.ones(1, 3)).shape), (1, 2))

    def test_deformable_zero_offsets_match_ordinary_convolution(self):
        t, m = self.torch, self.models
        conv = m._DeformableConv2d(1, 1)
        self.assertIsNone(conv.regular_conv.bias)
        conv.offset_conv.weight.zero_()
        conv.offset_conv.bias.zero_()
        conv.modulator_conv.weight.zero_()
        conv.modulator_conv.bias.zero_()
        conv.regular_conv.weight.fill_(1)
        x = t.arange(1, 7, dtype=t.float32).view(1, 1, 2, 3)
        self.check(conv(x), [[[[12, 21, 16], [12, 21, 16]]]])

    def test_rectangular_attention_window_indexes_relative_offsets(self):
        attention = self.models._WindowAttention(4, (2, 3), 2)
        expected = [
            [7, 6, 5, 2, 1, 0],
            [8, 7, 6, 3, 2, 1],
            [9, 8, 7, 4, 3, 2],
            [12, 11, 10, 7, 6, 5],
            [13, 12, 11, 8, 7, 6],
            [14, 13, 12, 9, 8, 7],
        ]
        self.check(attention.relative_position_index, expected)

    def test_odd_window_and_patch_padding_keep_only_real_spatial_tokens(self):
        t, m = self.torch, self.models
        block = m._SwinBlock(4, 2, window_size=3)
        block.H, block.W = 4, 6
        for param in block.parameters():
            param.zero_()
        x = t.arange(4 * 6 * 4, dtype=t.float32).reshape(1, 24, 4)
        t.testing.assert_close(block(x, None), x)

        embed = m._PatchEmbed(4, 3, 4)
        embed.proj.weight.zero_()
        embed.proj.bias.zero_()
        padded = embed(t.ones(1, 3, 9, 11))
        t.testing.assert_close(padded, t.zeros(1, 4, 3, 3))

    def test_biref_checkpoint_shapes_and_decoder_output(self):
        t, m = self.torch, self.models
        with t.device("meta"):
            large = m.BiRefNetModel()
            lite = m.BiRefNetModel("swin_t")
            decoder_block = m._BiRefDecBlk()
        self.assertEqual([len(layer.blocks) for layer in large.bb.layers], [2, 2, 18, 2])
        self.assertEqual([layer.blocks[0].attn.num_heads for layer in lite.bb.layers], [3, 6, 12, 24])
        self.assertEqual(tuple(large.decoder.ipt_blk5.conv1.weight.shape), (64, 3072, 3, 3))
        self.assertEqual(tuple(lite.decoder.decoder_block4.conv_out.weight.shape), (768, 64, 3, 3))
        self.assertEqual(tuple(lite.decoder.gdt_convs_pred_4[0].weight.shape), (1, 16, 1, 1))
        self.assertEqual(tuple(decoder_block.conv_in.weight.shape), (64, 64, 3, 3))
        self.assertEqual(tuple(decoder_block.conv_out.weight.shape), (64, 64, 3, 3))
        model = m._BiRefDecoder([64, 32, 16, 8]).eval()
        features = [
            (t.arange(c * d * d).reshape(1, c, d, d) % 17).float() / 16
            for c, d in ((3, 32), (8, 8), (16, 4), (32, 2), (64, 1))
        ]
        alpha = model(features)
        self.assertEqual(alpha.shape, (1, 1, 32, 32))
        self.check(alpha[0, 0, [0, 7, 16, 31], [2, 9, 3, 31]], BIREF_VALUES, atol=2e-5)
        for gate in (model.gdt_convs_4, model.gdt_convs_3):
            conv = gate[0]
            conv.weight.zero_()
            conv.bias.zero_()
            conv.weight[:, 0, 1, 1] = 1
            grid = t.zeros(1, conv.in_channels, 2, 3)
            grid[0, 0] = t.tensor([[1, 2, 3], [4, 5, 6]])
            self.check(conv(grid)[0, 0], [[1, 2, 3], [4, 5, 6]])

    def test_sine_embedding_and_ben_confidence_refinement(self):
        t, m = self.torch, self.models
        embedding = m._PositionEmbeddingSine(4)(1, 2, 3, t.device("cpu"), t.float32)
        self.assertEqual(embedding.shape, (1, 8, 2, 3))
        self.check(embedding[0, :, 0, 1], [1, 0, 0.0157073, 0.999877, 0, -1, 0.0314108, 0.999507])
        x = (t.arange(5 * 8 * 8 * 10).reshape(5, 8, 8, 10) % 113).float() / 112
        merge = m._MCLM(8, 2).eval()
        self.assertEqual(merge.dropout1.p, 0.1)
        self.assertEqual(merge.dropout2.p, 0.1)
        fused = merge(x[:4], x[4:])
        refiner = m._MCRM(8, 2).eval()
        out, attention = refiner(fused)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(attention.shape, (1, 1, 16, 20))
        self.check(out[[0, 1, 3, 4], [0, 2, 3, 7], [0, 1, 2, 3], [0, 2, 4, 6]], BEN_VALUES, atol=3e-5)
        self.assertEqual(merge.pool_ratios, (1, 4, 8))
        self.assertEqual(refiner.pool_ratios, (2, 4, 8))

    def test_ben_decodes_each_image_with_its_own_quadrants(self):
        t, m = self.torch, self.models

        class FixtureBackbone(t.nn.Module):
            def forward(self, x):
                self.quadrant_starts = x[:, 0, 0, 0].tolist()
                return tuple(
                    t.nn.functional.interpolate(x[:, channel:channel + 1], size=(size, size), mode="bilinear",
                                                align_corners=False).expand(-1, channels, -1, -1)
                    for channel, channels, size in ((1, 128, 16), (0, 128, 16), (0, 256, 12),
                                                    (0, 512, 10), (0, 1024, 8))
                )

        fixture = FixtureBackbone()
        with mock.patch.object(m, "SwinBackbone", return_value=fixture) as backbone:
            model = m.BEN2Model().eval()
        backbone.assert_called_once_with(128, (2, 2, 18, 2), (4, 8, 16, 32),
                                        window_size=12, include_stem=True)
        self.assertEqual(tuple(model.sideout3[0].weight.shape), (1, 128, 3, 3))
        self.assertEqual(model.dec_blk3.pool_ratios, (2, 4, 8))
        x = (t.arange(2 * 3 * 16 * 16).reshape(2, 3, 16, 16) % 113).float() / 16
        alpha = model(x)
        self.assertEqual(fixture.quadrant_starts,
                         [0, .5, .9375, 1.4375, .53125, 5.625, 6.125, 6.5625, 0, 6.15625])
        self.assertEqual(alpha.shape, (2, 1, 128, 128))
        self.check(alpha[:, 0, [1, 15, 30, 63], [2, 22, 33, 62]], BEN_DECODE_VALUES, atol=3e-5)

    def test_biref_fuses_scaled_feature_maps_before_decoding(self):
        t, m = self.torch, self.models

        class FixtureBackbone(t.nn.Module):
            def forward(self, x):
                return tuple(
                    t.nn.functional.avg_pool2d(x[:, channel:channel + 1], step)
                    for channel, step in ((0, 1), (1, 2), (2, 4), (0, 4))
                )

        class FixtureDecoder(t.nn.Module):
            def forward(self, features):
                return features[-1]

        with t.device("meta"):
            model = m.BiRefNetModel("swin_t")
        model.bb = FixtureBackbone()
        model.squeeze_module = t.nn.Identity()
        model.decoder = FixtureDecoder()
        x = t.arange(3 * 16 * 24, dtype=t.float32).reshape(1, 3, 16, 24)
        alpha = model(x)
        self.assertEqual(alpha.shape, (1, 8, 4, 6))
        self.check(alpha[0, :, 0, 0], BIREF_FUSION_VALUES, atol=1e-4)

    def test_preprocess_keeps_rgb_channels_and_normalizes_resized_pixels(self):
        t, m = self.torch, self.models
        rgb = np.full((2, 3, 3), [0, 128, 255], dtype=np.uint8)
        for resolution in (2, 3):
            x = m._preprocess(rgb, resolution, t.device("cpu"), t.float64)
            self.assertEqual(x.dtype, t.float64)
            self.assertEqual(x.shape, (1, 3, resolution, resolution))
            expected = (np.array([0, 128, 255]) / 255 - [.485, .456, .406]) / [.229, .224, .225]
            np.testing.assert_allclose(x.numpy(), np.broadcast_to(expected[None, :, None, None], x.shape), atol=1e-6)

    def test_biref_and_ben_predictors_load_weights_and_return_alpha(self):
        t, m = self.torch, self.models
        path = Path("cutout.safetensors")
        rgb = np.zeros((2, 3, 3), dtype=np.uint8)
        logits = t.tensor([[[[-2., 0., 2.], [-2., 0., 2.]]]])
        for engine, model_name, expected in (
            ("birefnet", "BiRefNetModel", [0.11920292, 0.5, 0.880797]),
            ("ben2", "BEN2Model", [0., 0.5, 1.]),
        ):
            with self.subTest(engine=engine), mock.patch.object(m, model_name) as factory, mock.patch.object(m, "load_file") as load:
                load.return_value = {"fixture": t.ones(1)}
                model = factory.return_value
                model.load_state_dict.return_value = ([], ["extra"])
                model.to.return_value.eval.return_value = model
                model.return_value = logits
                predict, returned = m.load_predictor(engine, path, device="cpu", resolution=3)
                self.assertIs(returned, model)
                load.assert_called_once_with(str(path), device="cpu")
                model.load_state_dict.assert_called_once_with(load.return_value, strict=False)
                if engine == "birefnet":
                    factory.assert_called_once_with(variant="swin_l")
                alpha = predict(rgb)
                self.assertEqual(alpha.dtype, np.float32)
                np.testing.assert_allclose(alpha, [expected, expected], atol=1e-6)
                if engine == "ben2":
                    model.return_value = t.full((1, 1, 2, 3), 0.25)
                    np.testing.assert_array_equal(predict(rgb), np.full((2, 3), 0.25, np.float32))
                model.load_state_dict.return_value = ([f"missing{i}" for i in range(9)], [])
                with self.assertRaisesRegex(RuntimeError, "missing7") as error:
                    m.load_predictor(engine, path, device="cpu")
                self.assertNotIn("missing8", str(error.exception))

    def test_fey_uses_local_processor_and_converts_mask_to_float(self):
        rgb = np.zeros((2, 3, 3), dtype=np.uint8)
        lib = types.ModuleType("nobg")
        lib.BiRefNet = mock.Mock()
        lib.BiRefNetImageProcessor = mock.Mock()
        processor = lib.BiRefNetImageProcessor.from_pretrained.return_value
        processor.return_value = {"pixel_values": self.torch.zeros(1, 3, 2, 3)}
        processor.post_process_alpha_matting.return_value = [np.array([[0, 128, 255]] * 2, dtype=np.uint8)]
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, {"nobg": lib}), mock.patch.object(sys, "path", sys.path.copy()):
            predictor, _ = self.models.load_predictor("feynobg", Path(folder), device="cpu", altvisual_lib=Path(folder))
            self.assertIn(folder, sys.path)
            np.testing.assert_array_equal(predictor(rgb), np.array([[0, 128, 255]] * 2, dtype=np.float32) / 255)
            processor.post_process_alpha_matting.assert_called_once()
            self.assertEqual(processor.post_process_alpha_matting.call_args.args[1], [(2, 3)])
            lib.BiRefNet.from_pretrained.assert_called_once_with(folder, local_files_only=True)

    def test_cuda_fey_predictor_uses_float16_autocast_and_clips_tensor_alpha(self):
        t, m = self.torch, self.models
        lib = types.ModuleType("nobg")
        lib.BiRefNet = mock.Mock()
        lib.BiRefNetImageProcessor = mock.Mock()
        processor = lib.BiRefNetImageProcessor.from_pretrained.return_value
        processor.return_value = {"pixel_values": mock.Mock()}
        processor.post_process_alpha_matting.return_value = [t.tensor([[-0.1, 0.25, 1.1]])]
        with mock.patch.dict(sys.modules, {"nobg": lib}), mock.patch.object(t, "autocast", return_value=nullcontext()) as amp:
            predictor, _ = m.load_predictor("feynobg", Path("fixture"), device="cuda")
            np.testing.assert_array_equal(predictor(np.zeros((1, 3, 3), np.uint8)),
                                          np.array([[0, 0.25, 1]], np.float32))
        amp.assert_called_once_with("cuda", dtype=t.float16)

    def test_biref_autocast_is_only_used_for_cuda_matting(self):
        t, m = self.torch, self.models
        rgb = np.zeros((1, 1, 3), np.uint8)
        for engine, device, uses_amp in (("lucida", "cuda", True),
                                         ("birefnet", "cuda", False), ("lucida", "cpu", False)):
            with (
                self.subTest(engine=engine, device=device),
                mock.patch.object(m, "load_file"),
                mock.patch.object(m, "BiRefNetModel") as factory,
                mock.patch.object(m, "_preprocess", return_value=t.zeros(1, 3, 1, 1)),
                mock.patch.object(t, "autocast", return_value=nullcontext()) as amp,
            ):
                model = factory.return_value
                model.load_state_dict.return_value = ([], [])
                model.to.return_value.eval.return_value = model
                model.return_value = t.zeros(1, 1, 1, 1)
                predictor, _ = m.load_predictor(engine, Path("fixture"), device=device)
                np.testing.assert_array_equal(predictor(rgb), [[0.5]])
                if uses_amp:
                    amp.assert_called_once_with("cuda", dtype=t.float16)
                else:
                    amp.assert_not_called()

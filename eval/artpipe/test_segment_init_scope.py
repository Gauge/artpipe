"""SAM model initialization must stay confined to the loading thread."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import segment


class SegmentInitScope(unittest.TestCase):
    def test_nested_and_failed_load_leaves_other_threads_alone(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        init = torch.nn.init.uniform_

        def other_model():
            return torch.nn.init.uniform_(torch.zeros(3), a=2.0, b=3.0)

        with ThreadPoolExecutor() as worker:
            with segment.without_random_start():
                self.assertIs(torch.nn.init.uniform_, init)
                with self.assertRaisesRegex(RuntimeError, "failed load"):
                    with segment.without_random_start():
                        self.assertTrue(bool((worker.submit(other_model).result(timeout=10) >= 2).all()))
                        raise RuntimeError("failed load")
                self.assertIs(torch.nn.init.uniform_, init)
        self.assertIs(torch.nn.init.uniform_, init)
        self.assertTrue(bool((other_model() >= 2).all()))

    def test_half_checkpoint_preserves_model_dtype_and_missing_initializer(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        model = torch.nn.Linear(2, 1, dtype=torch.float32)
        saved_bias = model.bias.detach().clone()
        self.assertEqual(segment._load_sam3_checkpoint(model, {"weight": torch.ones((1, 2), dtype=torch.float16)}), ["bias"])
        self.assertEqual(model.weight.dtype, torch.float32)
        torch.testing.assert_close(model(torch.ones((1, 2))), 2 + saved_bias[None, :])

    def test_timm_shim_trunc_normal_skip_is_thread_local_and_restores(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        import tempfile
        orig_trunc = torch.nn.init.trunc_normal_
        with tempfile.TemporaryDirectory() as td:
            segment.install_sam3_shims(Path(td))
        timm_layers = sys.modules.get("timm.layers")
        if timm_layers is None or getattr(timm_layers.trunc_normal_, "__name__", "") != "_shim_trunc_normal_":
            self.skipTest("real timm package installed")

        def run_shim():
            t = torch.full((64,), 9.0)
            timm_layers.trunc_normal_(t, mean=0.0, std=0.1, a=-0.5, b=0.5)
            return t

        with ThreadPoolExecutor() as worker:
            with segment.without_random_start():
                self.assertIs(torch.nn.init.trunc_normal_, orig_trunc)
                # Loading thread skips rejection sampling: tensor stays untouched (9.0).
                self.assertTrue(bool((run_shim() == 9.0).all()))
                # Concurrent thread still runs normal trunc_normal_ inside [-0.5, 0.5].
                other = worker.submit(run_shim).result(timeout=10)
                self.assertTrue(bool(((other >= -0.5) & (other <= 0.5)).all()))
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    with segment.without_random_start():
                        self.assertTrue(bool((run_shim() == 9.0).all()))
                        raise RuntimeError("boom")
                # Outer context is still active after inner exception.
                self.assertTrue(bool((run_shim() == 9.0).all()))
        # Outside context, normal initialization is restored.
        after = run_shim()
        self.assertTrue(bool(((after >= -0.5) & (after <= 0.5)).all()))
        self.assertIs(torch.nn.init.trunc_normal_, orig_trunc)

    def test_xavier_skipped_but_trunc_normal_rejection_loops_never_hang(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        with segment.without_random_start():
            w = torch.full((8, 8), 7.0)
            torch.nn.init.xavier_uniform_(w)
            self.assertTrue(bool((w == 7.0).all()))
            # Both branches of _no_grad_trunc_normal_ (p > 0.3 normal loop and p <= 0.3 uniform loop) must terminate cleanly.
            t_hi = torch.full((64,), 100.0)
            torch.nn.init.trunc_normal_(t_hi, mean=0.0, std=1.0, a=-2.0, b=2.0)
            self.assertTrue(bool(((t_hi >= -2.0) & (t_hi <= 2.0)).all()))
            t_lo = torch.full((64,), 100.0)
            torch.nn.init.trunc_normal_(t_lo, mean=0.0, std=1.0, a=1.5, b=2.0)
            self.assertTrue(bool(((t_lo >= 1.5) & (t_lo <= 2.0)).all()))

    def test_sam3_fast_img_cache_matches_full_encoder_and_invalidates(self):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("requires torch")
        from types import SimpleNamespace

        torch.manual_seed(0)
        d = 16

        class _EncLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.pre_norm = True
                self.pos_enc_at_attn = True
                self.pos_enc_at_cross_attn_queries = True
                self.pos_enc_at_cross_attn_keys = False
                self.norm1 = nn.LayerNorm(d)
                self.norm2 = nn.LayerNorm(d)
                self.norm3 = nn.LayerNorm(d)
                self.self_attn = nn.MultiheadAttention(d, 2, batch_first=True)
                self.cross_attn_image = nn.MultiheadAttention(d, 2, batch_first=True)
                self.dropout = nn.Dropout(0.0)
                self.dropout1 = nn.Dropout(0.0)
                self.dropout2 = nn.Dropout(0.0)
                self.dropout3 = nn.Dropout(0.0)
                self.linear1 = nn.Linear(d, d * 2)
                self.linear2 = nn.Linear(d * 2, d)
                self.activation = nn.ReLU()

            def forward(self, tgt, memory, tgt_key_padding_mask=None, memory_key_padding_mask=None, query_pos=None):
                t2 = self.norm1(tgt)
                q = t2 + query_pos if self.pos_enc_at_attn else t2
                t2 = self.self_attn(q, q, value=t2, attn_mask=None, key_padding_mask=tgt_key_padding_mask)[0]
                tgt = tgt + self.dropout1(t2)
                t2 = self.norm2(tgt)
                q2 = t2 + query_pos if self.pos_enc_at_cross_attn_queries else t2
                t2 = self.cross_attn_image(query=q2, key=memory, value=memory, attn_mask=None, key_padding_mask=memory_key_padding_mask)[0]
                tgt = tgt + self.dropout2(t2)
                t2 = self.norm3(tgt)
                t2 = self.linear2(self.dropout(self.activation(self.linear1(t2))))
                return tgt + self.dropout3(t2)

        class _Enc(nn.Module):
            def __init__(self):
                super().__init__()
                self.add_pooled_text_to_img_feat = False
                self.num_feature_levels = 1
                self.layers = nn.ModuleList([_EncLayer(), _EncLayer()])

            def _prepare_multilevel_features(self, src, masks, pos):
                b, c, h, w = src[0].shape
                sf = src[0].flatten(2).transpose(1, 2)
                pf = pos[0].flatten(2).transpose(1, 2)
                return sf, None, pf, torch.tensor([0]), torch.ones((b, 1, 2)), torch.tensor([[h, w]])

            def forward_full(self, img_feats, img_pos, vis_sizes, prompt_t, prompt_mask):
                bs = img_feats[0].shape[1]
                src4 = [x.reshape(fh, fw, bs, -1).permute(2, 3, 0, 1) for x, (fh, fw) in zip(img_feats, vis_sizes)]
                pos4 = [x.reshape(fh, fw, bs, -1).permute(2, 3, 0, 1) for x, (fh, fw) in zip(img_pos, vis_sizes)]
                out, kpm, lp, ls, vr, ss = self._prepare_multilevel_features(src4, [None], pos4)
                mp = prompt_t.transpose(0, 1)
                for lay in self.layers:
                    out = lay(tgt=out, memory=mp, tgt_key_padding_mask=kpm, memory_key_padding_mask=prompt_mask, query_pos=lp)
                return out.transpose(0, 1)

        class _FakeModel:
            def __init__(self):
                self.geo_calls = 0
                self.enc_fallback_calls = 0
                self.transformer = SimpleNamespace(encoder=_Enc().eval())

            def _get_img_feats(self, bb, img_ids):
                feats = [bb["vision_features"].flatten(2).permute(2, 0, 1)]
                pos = [bb["vision_pos"].flatten(2).permute(2, 0, 1)]
                return bb, feats, pos, [(3, 4)]

            def _get_dummy_prompt(self):
                return "dummy"

            def geometry_encoder(self, geo_prompt, img_feats, img_sizes, img_pos_embeds):
                self.geo_calls += 1
                return torch.ones((1, 1, d)) * 0.25, torch.zeros((1, 1), dtype=torch.bool)

            def _run_encoder(self, bb, find_stage, prompt_t, prompt_mask):
                self.enc_fallback_calls += 1
                _, feats, pos, sizes = self._get_img_feats(bb, find_stage.img_ids)
                hs = self.transformer.encoder.forward_full(feats, pos, sizes, prompt_t, prompt_mask)
                return bb, {"encoder_hidden_states": hs}, None

        model = _FakeModel()
        proc = SimpleNamespace(find_stage=SimpleNamespace(img_ids=torch.tensor([0]), text_ids=torch.tensor([0])))
        vis1 = torch.randn(1, d, 3, 4)
        pos1 = torch.randn(1, d, 3, 4)
        state = {"backbone_out": {"vision_features": vis1, "vision_pos": pos1}}

        with torch.inference_mode():
            c1 = segment._build_sam3_img_fast_cache(model, proc, state)
            self.assertIsNotNone(c1["enc0"])
            self.assertEqual(model.geo_calls, 1)
            # Second build on same model + image hits cache (no extra geometry_encoder call).
            self.assertIs(segment._build_sam3_img_fast_cache(model, proc, state), c1)
            self.assertEqual(model.geo_calls, 1)

            for seed in (1, 2):
                torch.manual_seed(seed)
                txt_out = {
                    "language_features": torch.randn(5, 1, d),
                    "language_mask": torch.tensor([[False, False, False, True, True]]),
                }
                p_t, p_m, _, enc_out = segment._run_sam3_fast_encoder(model, proc, c1, txt_out)
                _, ref_enc, _ = model._run_encoder(state["backbone_out"], proc.find_stage, p_t, p_m)
                self.assertTrue(torch.equal(enc_out["encoder_hidden_states"], ref_enc["encoder_hidden_states"]))

            # Changing vision_features or model invalidates the cache.
            state["backbone_out"]["vision_features"] = torch.randn(1, d, 3, 4)
            c2 = segment._build_sam3_img_fast_cache(model, proc, state)
            self.assertIsNot(c2, c1)
            self.assertEqual(model.geo_calls, 2)

            # Unsupported encoder mode (add_pooled_text_to_img_feat=True) falls back to model._run_encoder.
            model.transformer.encoder.add_pooled_text_to_img_feat = True
            state.pop("_fast_img_cache", None)
            c3 = segment._build_sam3_img_fast_cache(model, proc, state)
            self.assertIsNone(c3["enc0"])
            before = model.enc_fallback_calls
            segment._run_sam3_fast_encoder(model, proc, c3, {
                "language_features": torch.randn(4, 1, d),
                "language_mask": torch.zeros((1, 4), dtype=torch.bool),
            })
            self.assertEqual(model.enc_fallback_calls, before + 1)




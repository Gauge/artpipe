"""Tests for layer-shape-based multi-part encoder selection and plan/doctor refusal."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "artpipe"))

import encoder_compat  # noqa: E402
import main as art_main  # noqa: E402
import model_profiles  # noqa: E402


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[int, ...]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        name: {"dtype": "BF16", "shape": list(shape), "data_offsets": [0, 0]}
        for name, shape in tensors.items()
    }
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
    return path


class EncoderCompatTests(unittest.TestCase):
    def test_denoiser_and_encoder_dims_come_from_layers_not_filenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            # Misleading filename says "4b" while layers are 9B (txt_in [4096, 12288] = 3x4096)
            den_9b = _write_fake_safetensors(tp / "looks_like_4b.safetensors", {"txt_in.weight": (4096, 12288)})
            den_4b = _write_fake_safetensors(tp / "looks_like_9b.safetensors", {"txt_in.weight": (3072, 7680)})
            den_zi = _write_fake_safetensors(tp / "mystery_z.safetensors", {"cap_embedder.1.weight": (3840, 2560)})
            den_an = _write_fake_safetensors(
                tp / "mystery_a.safetensors",
                {"model.diffusion_model.llm_adapter.blocks.0.cross_attn.k_proj.weight": (1024, 1024)},
            )
            den_qw = _write_fake_safetensors(tp / "mystery_q.safetensors", {"txt_in.weight": (3072, 3584)})
            den_wn = _write_fake_safetensors(tp / "mystery_w.safetensors", {"text_embedding.0.weight": (5120, 4096)})

            enc_2560 = _write_fake_safetensors(tp / "enc_a.safetensors", {"model.embed_tokens.weight": (151936, 2560)})
            enc_4096 = _write_fake_safetensors(tp / "enc_b.safetensors", {"model.norm.weight": (4096,)})
            enc_1024 = _write_fake_safetensors(tp / "enc_c.safetensors", {"model.embed_tokens.weight": (151936, 1024)})
            enc_3584 = _write_fake_safetensors(tp / "enc_d.safetensors", {"model.norm.weight": (3584,)})

            self.assertEqual(encoder_compat.denoiser_text_requirement(den_9b)["expected_encoder_dim"], 4096)
            self.assertEqual(encoder_compat.denoiser_text_requirement(den_9b)["layer_mult"], 3)
            self.assertEqual(encoder_compat.denoiser_text_requirement(den_4b)["expected_encoder_dim"], 2560)
            self.assertEqual(encoder_compat.denoiser_text_requirement(den_zi)["expected_encoder_dim"], 2560)
            self.assertEqual(encoder_compat.denoiser_text_requirement(den_an)["expected_encoder_dim"], 1024)
            self.assertEqual(encoder_compat.denoiser_text_requirement(den_qw)["expected_encoder_dim"], 3584)
            self.assertEqual(encoder_compat.denoiser_text_requirement(den_wn)["expected_encoder_dim"], 4096)

            self.assertEqual(encoder_compat.encoder_hidden_dim(enc_2560), 2560)
            self.assertEqual(encoder_compat.encoder_hidden_dim(enc_4096), 4096)
            self.assertEqual(encoder_compat.encoder_hidden_dim(enc_1024), 1024)
            self.assertEqual(encoder_compat.encoder_hidden_dim(enc_3584), 3584)

    def test_matching_encoder_selects_by_layer_size_and_check_refuses_mismatch_in_one_sentence(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            # Install 9B denoiser (misleadingly named), 4B encoder, and 8B encoder
            _write_fake_safetensors(
                home / "comfyui/models/diffusion_models/custom_4b_name.safetensors",
                {"txt_in.weight": (4096, 12288)},
            )
            _write_fake_safetensors(
                home / "comfyui/models/text_encoders/small_enc.safetensors",
                {"model.embed_tokens.weight": (151936, 2560)},
            )
            _write_fake_safetensors(
                home / "comfyui/models/text_encoders/large_enc.safetensors",
                {"model.embed_tokens.weight": (151936, 4096)},
            )
            bad_prof = {
                "family": "klein",
                "files": {
                    "denoiser": "custom_4b_name.safetensors",
                    "encoder": "small_enc.safetensors",
                    "vae": "flux2-vae.safetensors",
                },
            }
            err = encoder_compat.check_profile_pair("bad-klein", bad_prof, home=home)
            self.assertIsNotNone(err)
            self.assertIn("12288", err)
            self.assertIn("7680", err)
            # One plain sentence (no newlines, one trailing period)
            self.assertNotIn("\n", err)
            self.assertTrue(err.endswith("."))

            good_prof = {
                "family": "klein",
                "files": {
                    "denoiser": "custom_4b_name.safetensors",
                    "encoder": "large_enc.safetensors",
                    "vae": "flux2-vae.safetensors",
                },
            }
            self.assertIsNone(encoder_compat.check_profile_pair("good-klein", good_prof, home=home))

            # Auto-selection picks large_enc.safetensors strictly by layer dim, ignoring filename
            picked, _ = encoder_compat.matching_encoder_for_denoiser(
                home / "comfyui/models/diffusion_models/custom_4b_name.safetensors",
                "klein",
                home=home,
                fallback_encoder="small_enc.safetensors",
            )
            self.assertEqual(picked, "large_enc.safetensors")

    def test_unreadable_cut_or_false_files_are_unknown_and_never_an_error(self):
        def prefixed(raw, length=None):
            return struct.pack("<Q", len(raw) if length is None else length) + raw

        def gguf(body):
            return b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + struct.pack("<Q", 1) + b"a" + body

        good = b'{"txt_in.weight":{"shape":[4096,12288]}}'
        files = {
            "empty.safetensors": b"", "cut.safetensors": prefixed(good[:20], 500), "huge.safetensors": prefixed(b"{}", 2**63),
            "deep.safetensors": prefixed(b"[" * 200_000), "bool.safetensors": prefixed(b'{"txt_in.weight":{"shape":[true,true]}}'),
            "negative.safetensors": prefixed(b'{"txt_in.weight":{"shape":[-1,-7680]}}'),
            "cut.gguf": gguf(b"\x01"), "nested.gguf": gguf(struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 50_000),
            "endless.gguf": gguf(struct.pack("<IIQ", 9, 8, 2**60) + b"\0" * 4096),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, raw in files.items():
                path = Path(tmp) / name
                path.write_bytes(raw)
                with self.subTest(name):
                    self.assertIsNone(encoder_compat.denoiser_text_requirement(path))
                    self.assertIsNone(encoder_compat.encoder_hidden_dim(path))
            path = Path(tmp) / "locked.safetensors"
            path.write_bytes(prefixed(good))
            with patch.object(Path, "open", side_effect=PermissionError(13, "Permission denied")):
                self.assertIsNone(encoder_compat.denoiser_text_requirement(path))
            self.assertEqual(encoder_compat.denoiser_text_requirement(path)["expected_dim"], 12288)

    def test_packed_weights_and_undescribed_widths_are_not_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, shape in (("nf4", (4718592, 1)), ("new_stack", (4096, 10240))):
                path = _write_fake_safetensors(Path(tmp) / f"{name}.safetensors", {"txt_in.weight": shape})
                self.assertIsNone(encoder_compat.denoiser_text_requirement(path), name)

    def test_unchanged_header_is_read_once_and_a_changed_one_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_fake_safetensors(Path(tmp) / "a.safetensors", {"txt_in.weight": (3072, 7680)})
            with patch.object(encoder_compat, "_read_safetensors_shapes", wraps=encoder_compat._read_safetensors_shapes) as read:
                for _ in range(3):
                    self.assertEqual(encoder_compat.denoiser_text_requirement(path)["expected_dim"], 7680)
                self.assertEqual(read.call_count, 1)
                _write_fake_safetensors(path, {"txt_in.weight": (4096, 12288), "more": (1,)})
                self.assertEqual(encoder_compat.denoiser_text_requirement(path)["expected_dim"], 12288)

    def test_an_encoder_of_the_same_width_but_another_kind_is_not_chosen(self):
        qwen = {"model.layers.0.self_attn.q_norm.weight": (128,)}
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            store = home / "comfyui/models/text_encoders"
            den = _write_fake_safetensors(home / "comfyui/models/diffusion_models/d.safetensors", {"txt_in.weight": (4096, 12288)})
            _write_fake_safetensors(store / "small.safetensors", {**qwen, "model.norm.weight": (2560,)})
            _write_fake_safetensors(store / "a_t5.safetensors", {
                "encoder.block.0.layer.0.SelfAttention.q.weight": (4096, 4096), "encoder.final_layer_norm.weight": (4096,)})

            def pick():
                return encoder_compat.matching_encoder_for_denoiser(den, "klein", home=home, fallback_encoder="small.safetensors")[0]

            self.assertEqual(pick(), "small.safetensors")
            _write_fake_safetensors(store / "z_qwen.safetensors", {**qwen, "model.norm.weight": (4096,)})
            self.assertEqual(pick(), "z_qwen.safetensors")

    def test_plan_and_doctor_refuse_incompatible_pair_in_one_sentence(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            den = _write_fake_safetensors(
                home / "comfyui/models/diffusion_models/fake-9b.safetensors",
                {"txt_in.weight": (4096, 12288)},
            )
            enc = _write_fake_safetensors(
                home / "comfyui/models/text_encoders/fake-4b-enc.safetensors",
                {"model.embed_tokens.weight": (151936, 2560)},
            )
            bad_prof = {
                "family": "klein",
                "variant_of": "klein",
                "files": {
                    "denoiser": den.name,
                    "encoder": enc.name,
                    "vae": "klein-4b-vae.safetensors",
                },
                "pins": {
                    "denoiser": {"bytes": den.stat().st_size, "sha256": "0" * 64},
                    "encoder": {"bytes": enc.stat().st_size, "sha256": "0" * 64},
                },
            }
            fake_selected = {"klein": bad_prof}
            job = {"seed": 17, "steps": [{"id": "pic", "kind": "image", "engine": "klein", "prompt": "a tree", "width": 512, "height": 512, "steps": 4, "sampler": "euler", "scheduler": "flux2"}]}

            with patch.object(art_main, "runtime_home", home), \
                 patch.object(model_profiles, "selected", return_value=fake_selected), \
                 patch.object(model_profiles, "assignments", return_value=[(job["steps"][0], "klein")]):
                res = art_main.plan(job)
                self.assertFalse(res["ok"])
                self.assertIn("12288", res["error"])
                self.assertIn("7680", res["error"])
                self.assertNotIn("\n", res["error"])
                self.assertIn("klein", res["incompatible_models"])

                doc = art_main.doctor(False, steps=job["steps"])
                self.assertFalse(doc["ok"])
                self.assertTrue(any("12288" in m and "7680" in m for m in doc.get("not_ok") or ()))
                row = next(r for r in doc["runnability"] if r.get("id") == "pic")
                self.assertEqual(row["verdict"], "never")
                self.assertIn("12288", row["reason"])
                self.assertIn("7680", row["reason"])

    def test_register_auto_selects_encoder_from_denoiser_layers_and_refuses_explicit_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            _write_fake_safetensors(
                home / "comfyui/models/diffusion_models/my_tiny_name.safetensors",
                {"txt_in.weight": (4096, 12288)},
            )
            _write_fake_safetensors(
                home / "comfyui/models/text_encoders/qwen_3_4b_fp8_mixed.safetensors",
                {"model.embed_tokens.weight": (151936, 2560)},
            )
            _write_fake_safetensors(
                home / "comfyui/models/text_encoders/qwen_3_8b_fp8mixed.safetensors",
                {"model.embed_tokens.weight": (151936, 4096)},
            )
            with patch.object(model_profiles, "runtime_home", home):
                # Inheriting from klein (4B) while supplying a 9B denoiser auto-selects the 4096-dim encoder!
                out = model_profiles.register("custom-9b-auto", "klein", {"files": {"denoiser": "my_tiny_name.safetensors"}})
                self.assertTrue(out["ok"])
                self.assertEqual(out["encoder"], "qwen_3_8b_fp8mixed.safetensors")
                saved = model_profiles.metadata("custom-9b-auto")
                self.assertEqual(saved["files"]["encoder"], "qwen_3_8b_fp8mixed.safetensors")

                # Explicitly forcing the 2560-dim encoder with a 9B denoiser is refused in one sentence
                with self.assertRaises(ValueError) as ctx:
                    model_profiles.register(
                        "custom-9b-bad", "klein",
                        {"files": {"denoiser": "my_tiny_name.safetensors", "encoder": "qwen_3_4b_fp8_mixed.safetensors"}},
                    )
                self.assertIn("12288", str(ctx.exception))
                self.assertIn("7680", str(ctx.exception))

    def test_live_installed_profiles_validate_and_broken_9b_refused(self):
        """If the real host has klein-9b-fp8-denoiser paired with qwen_3_4b, check_profile_pair refuses it."""
        try:
            prof = model_profiles.metadata("klein-9b-fp8-denoiser")
        except Exception:  # noqa: BLE001
            self.skipTest("klein-9b-fp8-denoiser profile not installed")
        if prof["files"].get("encoder", "").startswith("qwen_3_4b"):
            err = encoder_compat.check_profile_pair("klein-9b-fp8-denoiser", prof)
            self.assertIsNotNone(err)
            self.assertIn("12288", err)
            self.assertIn("7680", err)
        # Meanwhile shipped klein and klein-9b (when installed) must both pass cleanly!
        for ok_name in ("klein", "klein-9b", "klein-base-4b"):
            try:
                p = model_profiles.metadata(ok_name)
            except Exception:  # noqa: BLE001
                continue
            self.assertIsNone(encoder_compat.check_profile_pair(ok_name, p), ok_name)


if __name__ == "__main__":
    unittest.main()

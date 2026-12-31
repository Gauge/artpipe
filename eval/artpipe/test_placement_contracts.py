"""Explicit placement requirements, graph loader inputs and benchmark cost receipts."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import placement


class PlacementContracts(unittest.TestCase):
    def test_graph_loaders_share_exact_node_types_and_inputs(self):
        profile = {"family": "klein", "files": {
            "denoiser": "fixture-model.safetensors", "encoder": "fixture-clip.safetensors",
            "checkpoint": "fixture-ckpt.safetensors", "vae": "fixture-vae.safetensors",
            "texture_vae": "fixture-texture.safetensors", "depth": "fixture-depth.safetensors",
            "matte": "fixture-alpha.safetensors", "distill": "fixture-distill.safetensors",
        }}
        expected = {
            "denoiser": ("UNETLoader", {"unet_name": "fixture-model.safetensors", "weight_dtype": "fp8_e5m2"}),
            "encoder": ("CLIPLoader", {"clip_name": "fixture-clip.safetensors", "type": "flux2", "device": "cpu"}),
            "checkpoint": ("CheckpointLoaderSimple", {"ckpt_name": "fixture-ckpt.safetensors"}),
            "vae": ("VAELoader", {"vae_name": "fixture-vae.safetensors"}),
            "texture_vae": ("VAELoader", {"vae_name": "fixture-texture.safetensors"}),
            "depth": ("LoadDA3Model", {"model_name": "fixture-depth.safetensors", "weight_dtype": "fp8_e5m2"}),
            "matte": ("LoadBackgroundRemovalModel", {"bg_removal_name": "fixture-alpha.safetensors"}),
            "distill": ("LoraLoaderModelOnly", {"lora_name": "fixture-distill.safetensors", "strength_model": 1.}),
        }
        job = {"offload": "encoder_cpu", "weight_dtype": "fp8_e5m2"}
        self.assertEqual(placement.loaders(profile, job), expected)
        self.assertEqual(placement.loaders(profile, dict(job, material="clay")),
                         {key: val for key, val in expected.items() if key != "texture_vae"})
        gguf = {"family": "anime", "files": {"denoiser": "den.gguf", "encoder": "clip.gguf"}}
        self.assertEqual(placement.loaders(gguf, {}), {"denoiser": ("UnetLoaderGGUF", {"unet_name": "den.gguf"}),
                                                       "encoder": ("CLIPLoaderGGUF", {"clip_name": "clip.gguf",
                                                                                     "type": "stable_diffusion"})})
        self.assertEqual(placement.GGUF, {"klein": {"denoiser", "encoder"}, "anime": {"denoiser", "encoder"}})
        methods, casts = placement.controls(profile)
        self.assertEqual(methods, ["default", "lowvram", "novram", "cpu", "cpu_vae", "dynamic", "server", "encoder_cpu"])
        self.assertEqual(casts, ("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"))
        self.assertEqual(placement.controls({"files": {"depth": "fixture"}})[1], ("default", "fp16", "bf16", "fp32"))
        methods, casts = placement.controls({"files": {"checkpoint": "fixture"}})
        self.assertIn("cpu_vae", methods)
        self.assertEqual(casts, ())

    def test_node_schema_recognizes_both_combo_encodings_and_exact_errors(self):
        nodes = {"Node": {"input": {"required": {"a": [["yes", "no"]], "b": ["COMBO", {"options": ["yes"]}]},
                                   "optional": {"text": ["STRING"]}}}}
        self.assertEqual(placement.input_errors([("Node", {"a": "no", "b": "yes", "text": "fixture"})], nodes), [])
        self.assertEqual(placement.input_errors([("Node", {"a": "maybe", "b": "no", "unknown": True})], nodes),
                         ["Node has no input unknown", "Node.a does not offer maybe", "Node.b does not offer no"])

    def test_flags_keep_zero_and_two_values_and_reject_conflicts(self):
        values = placement._flags(["--cache-ram=.5", "2", "--reserve-vram", "0", "--vram-headroom", "0.25",
                                   "--disable-smart-memory", "--force-non-blocking", "--disable-async-offload"])
        self.assertEqual(values, {"--cache-ram": [.5, 2.], "--reserve-vram": [0.], "--vram-headroom": [.25],
                                  "--disable-smart-memory": [], "--force-non-blocking": [], "--disable-async-offload": []})
        self.assertEqual(placement._flags(["--async-offload", "--cache-lru", "0", "--cache-lru=0"]),
                         {"--async-offload": [2], "--cache-lru": [0]})
        for flags, message in (
            ("--cpu", "^Expected a list of ComfyUI memory flags$"),
            (["--cache-ram", "1", "2", "3"], "^Unknown memory flag 3$"),
            (["--cache-ram", "--cache-lru", "2"], r"^Incompatible ComfyUI requirements \['--cache-lru', '--cache-ram'\]$"),
            (["--reserve-vram", "-1"], "^Invalid value for --reserve-vram$"),
            (["--cache-lru=2", "--cache-lru", "3"], "^Conflicting values for --cache-lru$"),
        ):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, message):
                placement._flags(flags)
        with self.assertRaises(ValueError):
            placement._flags(["--cache-lru", "1.5"])
        self.assertEqual(placement.requirements([
            {"kind": "multiview", "offload": "cpu"},
            {"kind": "image", "offload": {"method": "dynamic", "flags": ["--reserve-vram", "1"]}},
        ]), {"--enable-dynamic-vram": [], "--reserve-vram": [1.]})

    def test_server_errors_report_divergent_mode_and_required_arguments(self):
        def stats(*flags):
            return {"system": {"argv": ["main.py", "--port", "8188", *flags]}}
        required = {"--nvram": [], "--cache-lru": [2], "--cpu": []}
        self.assertEqual(placement.server_errors(required, stats("--highvram", "--cache-none", "--enable-dynamic-vram")), [
            "ComfyUI requires --nvram", "ComfyUI requires --cache-lru 2", "ComfyUI requires --cpu",
            "Conflicting ComfyUI flags ['--highvram']", "Conflicting ComfyUI flags ['--cache-none']",
            "ComfyUI dynamic VRAM conflicts with requested memory mode",
        ])
        self.assertEqual(placement.server_errors({"--enable-dynamic-vram": []}, stats("--cpu")), [
            "ComfyUI requires --enable-dynamic-vram", "ComfyUI memory mode conflicts with requested dynamic VRAM",
        ])
        for flags in ([], "not-list"):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "^offload.flags expects a nonempty list$"):
                placement.options({"offload": {"method": "server", "flags": flags}})

    def test_cost_provenance_accepts_zero_and_rejects_duplicate_effective_controls(self):
        profile = {"files": {"denoiser": "fixture.safetensors"}}
        cost = {"method": "default", "weight_dtype": "default", "vram_mib": 0, "ram_mib": 1,
                "disk_mib": 0, "seconds": None, "slowdown": 1.2, "estimated": False, "source": "fixture",
                "hardware": "fixture", "workload": {"width": 64, "seed": 17, "note": "synthetic", "scale": .5}}
        placement.validate_costs(dict(profile, costs=[cost, dict(cost, workload={"width": 32})]))
        second = {key: value for key, value in cost.items() if key != "weight_dtype"}
        with self.assertRaisesRegex(ValueError, "^Duplicate cost row$"):
            placement.validate_costs(dict(profile, costs=[cost, second]))
        for costs, detail in (
            ({}, "^costs must be a list$"),
            ([dict(cost, source="")], "^Invalid cost row or missing cost provenance$"),
            ([dict(cost, seconds=-1)], "^Invalid cost seconds$"),
            ([dict(cost, disk_mib=-1)], "^Invalid cost disk_mib$"),
            ([dict(cost, weight_dtype="unknown")], "^Unsupported weight_dtype for this loader"),
        ):
            with self.subTest(costs=costs), self.assertRaisesRegex(ValueError, detail):
                placement.validate_costs(dict(profile, costs=costs))

    def test_conflicting_offload_and_flag_mismatch_name_asset_and_field(self):
        with self.assertRaises(ValueError) as ctx:
            placement.requirements([
                {"id": "hero", "kind": "image", "offload": "dynamic"},
                {"id": "side", "kind": "image", "offload": "lowvram"},
            ])
        msg = str(ctx.exception)
        self.assertIn("side", msg)
        self.assertIn("hero", msg)
        self.assertIn("offload", msg)
        reason = placement.flag_mismatch_reason(
            [{"id": "hero", "kind": "image", "offload": "lowvram"}],
            {"system": {"argv": ["main.py", "--enable-dynamic-vram"]}},
        )
        self.assertIn("hero", reason)
        self.assertIn("offload", reason)

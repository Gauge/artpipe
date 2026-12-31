"""Offline device selection and ComfyUI memory sample receipts."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import comfy_memory as memory


class ComfyMemoryContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cpu = {"type": "CPU", "name": "fixture CPU"}
        self.gpu = {"type": "cuda", "name": "cuda:0 fixture", "vram_total": 16 * memory.MIB,
                    "vram_free": 8 * memory.MIB + 1, "torch_vram_total": 4 * memory.MIB,
                    "torch_vram_free": 3 * memory.MIB + 1}
        self.stats = {"system": {"ram_total": 32 * memory.MIB, "ram_free": 20 * memory.MIB - 1,
                                 "argv": ["main.py", "--cpu-vae"], "comfyui_version": "fixture-1"},
                      "devices": [self.cpu, self.gpu]}

    def test_device_stats_fallback_distinguishes_cpu_sole_gpu_and_ambiguous_gpu(self):
        self.assertEqual(memory.selected_stats_device([False, None]), {})
        for cfg, devices, expected in (
            (None, [self.cpu, self.gpu], self.gpu),
            (None, [self.cpu, self.gpu, dict(self.gpu, name="cuda:1 fixture")], {}),
            ("cpu", [self.gpu, self.cpu], self.cpu),
            ("cpu", [self.gpu], {}),
            ("missing", [self.gpu], self.gpu),
            ("missing", [self.gpu, self.cpu], {}),
        ):
            with self.subTest(cfg=cfg, devices=devices), \
                    patch.object(memory.setup_settings, "configured_gpu_device", return_value=cfg), \
                    patch.object(memory.host_info, "resolve_device", return_value={"device": None}):
                self.assertEqual(memory.selected_stats_device(devices, self.root), expected)
        with patch.object(memory.setup_settings, "configured_gpu_device", return_value="cuda:0"):
            self.assertIs(memory.selected_stats_device([self.cpu, self.gpu], self.root), self.gpu)

    def test_sample_records_initial_and_peak_usage_and_skips_shared_vram(self):
        entry = {}
        frozen = dict(self.stats["system"], ram_total=memory.MIB, ram_free=2 * memory.MIB)
        with patch.object(memory.setup_settings, "configured_gpu_device", return_value="cuda:0"):
            memory.sample(entry, dict(self.stats, system=frozen), self.root)
            self.assertEqual(entry["peak_ram_mib"], 0)
            busy = dict(self.gpu, vram_free=3 * memory.MIB)
            memory.sample(entry, dict(self.stats, devices=[self.cpu, busy]), self.root)
        self.assertEqual(entry, {"initial_ram_mib": 0, "peak_ram_mib": 13, "initial_vram_mib": 11, "peak_vram_mib": 17,
                                 "initial_torch_vram_mib": 1, "peak_torch_vram_mib": 1, "device": self.gpu["name"],
                                 "memory_samples": 2})
        for kind in ("cpu", "mps"):
            stats = dict(self.stats, devices=[dict(self.gpu, type=kind)])
            entry = {}
            with self.subTest(kind=kind), patch.object(memory, "selected_stats_device", return_value=stats["devices"][0]):
                memory.sample(entry, stats, self.root)
            self.assertEqual((entry["peak_vram_mib"], entry["peak_torch_vram_mib"], entry["peak_ram_mib"]), (None, None, 13))
        incomplete = {}
        memory.sample(incomplete, {"system": {"ram_total": 2 * memory.MIB}}, self.root)
        self.assertEqual(incomplete, {"peak_ram_mib": None, "peak_vram_mib": None, "peak_torch_vram_mib": None,
                                      "device": None, "memory_samples": 1})

    def test_cache_key_ignores_only_run_identity_and_updates_existing_receipt(self):
        step = {"kind": "prop", "id": "a", "seed": 123, "width": 128}
        profile = {"engine": "fixture"}
        scope = ["physical-vram-v1", {"kind": "prop", "width": 128, "batch_size": 1}, profile, self.gpu["name"],
                 ["main.py", "--cpu-vae"], "fixture-1"]
        digest = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
        receipt = self.root / "data/artpipe/cache/comfy-peaks" / f"{digest}.json"
        entry = {"prompt_id": "p1", "initial_ram_mib": 2, "peak_ram_mib": 4, "device": "ignored", "memory_samples": 1}
        with patch.object(memory.setup_settings, "configured_gpu_device", return_value="cuda:0"):
            self.assertEqual(memory._cache(self.root, step, profile, self.stats), receipt)
            self.assertEqual(memory._cache(self.root, dict(step, id="b", seed=99), profile, self.stats), receipt)
            self.assertNotEqual(memory._cache(self.root, dict(step, batch_size=2), profile, self.stats), receipt)
            memory.remember(self.root, step, profile, self.stats, entry, "first-manifest")
            self.assertFalse(receipt.exists())
            memory.remember(self.root, step, profile, self.stats, dict(entry, memory_samples=2), "second-manifest")
            memory.remember(self.root, step, profile, self.stats, dict(entry, memory_samples=2, peak_ram_mib=9), "third-manifest")
        self.assertEqual(list(receipt.parent.iterdir()), [receipt])
        self.assertEqual(json.loads(receipt.read_text()), {"manifest": "third-manifest", "prompt_id": "p1"})

    def test_batches_reports_minimum_cost_and_sampled_delta_for_the_matching_model(self):
        hardware = {"devices": [self.cpu, self.gpu], "ram_available_mib": 99, "os": "fixture-os", "arch": "fixture-arch"}
        step = {"kind": "prop", "id": "a"}
        profile = {"budget": {"min_vram_mib": 8, "min_ram_mib": 15}}
        resolution = {"ok": True, "device": {"id": "cuda:0", "name": self.gpu["name"], "free_mib": 8}}
        expected = {"id": "a", "batch_size": 1, "fits": True, "source": "profile_minimum", "device": "cuda:0",
                    "required_mib": {"vram": 8, "ram": 15}, "free_mib": {"vram": 8, "ram": 19}}
        with patch.object(memory.profiles, "model_id", return_value="fixture"), \
                patch.object(memory.setup_settings, "configured_gpu_device", return_value="cuda:0"), \
                patch.object(memory.host_info, "resolve_device", return_value=resolution) as select:
            self.assertEqual(memory.batches(self.root, [step, dict(step, transform={}), dict(step, cleanup={})],
                                             {"fixture": profile}, self.stats, hardware), [expected])
            self.assertEqual(select.call_args_list[0].kwargs, {"os_name": "fixture-os", "arch": "fixture-arch"})
            self.assertEqual(select.call_args_list[0].args, (hardware["devices"], "cuda:0"))
            self.assertEqual(memory.batches(self.root, [dict(step, batch_size=2)], {"fixture": profile}, self.stats,
                                             {"device_resolution": resolution}), [
                {"id": "a", "batch_size": 2, "fits": None, "source": "unknown", "device": "cuda:0"},
            ])
            rows = [{"id": "a", "model": "other", "vram_mib": 1}, {"id": "b", "model": "fixture", "vram_mib": 2},
                    {"id": "a", "model": "fixture", "vram_mib": 10, "ram_mib": 11}]
            actual = memory.batches(self.root, [step], {"fixture": profile}, self.stats, hardware, rows)
            self.assertEqual(actual, [dict(expected, fits=False, source="profile_cost", required_mib={"vram": 10, "ram": 11})])
            memory.remember(self.root, step, profile, self.stats,
                            {"prompt_id": "p", "memory_samples": 2, "cold_peak_mib": 3}, "mem-manifest")
            receipt = memory._cache(self.root, step, profile, self.stats)
            receipt.write_text(json.dumps(dict(json.loads(receipt.read_text()), peak_ram_mib=48000, initial_ram_mib=8000)))
            actual = memory.batches(self.root, [step], {"fixture": profile}, self.stats, hardware)
            self.assertEqual(actual, [dict(expected, source="sampled_delta", manifest="mem-manifest",
                                           required_mib={"vram": 3, "ram": 15})])
            select.reset_mock()
            self.assertEqual(memory.batches(self.root, [step], {"fixture": profile}, None, {})[0]["free_mib"],
                             {"vram": 8, "ram": None})
            self.assertEqual(select.call_args_list[0].kwargs, {"os_name": "linux", "arch": "x86_64"})

    def test_batches_reports_configured_cpu_and_undetermined_capacity(self):
        def report(resolution, vram):
            profile = {"budget": {"min_ram_mib": 5, "min_vram_mib": vram}}
            with patch.object(memory.profiles, "model_id", return_value="fixture"):
                return memory.batches(self.root, [{"kind": "prop", "id": "a"}], {"fixture": profile}, None,
                                      {"device_resolution": resolution, "ram_available_mib": 7})[0]

        for mode in ("configured_cpu", "cpu_only"):
            row = report({"ok": True, "mode": mode}, 8)
            self.assertEqual(row, {"id": "a", "source": "profile_minimum", "batch_size": 1, "fits": False,
                                  "free_mib": {"vram": None, "ram": 7}, "required_mib": {"vram": 8, "ram": 5}})
        unknown = report({"ok": True, "mode": "configured_gpu", "device": {"id": "cuda:2"}}, 8)
        self.assertIsNone(unknown["fits"])
        error = report({"ok": False, "code": "multiple-gpus"}, 0)
        self.assertEqual((error["device_error"], error["fits"]), ("multiple-gpus", False))

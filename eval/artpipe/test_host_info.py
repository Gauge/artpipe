"""Offline unit checks for tools/artpipe/host_info.py."""

import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import host_info  # noqa: E402


def _gib(n: float) -> int:
    return int(n * 2**30)


class HostInfoTests(unittest.TestCase):
    def test_inventory_live_host_no_stats(self):
        info = host_info.inventory(ROOT)
        self.assertEqual(
            set(info),
            {"os", "arch", "python", "cpu_threads", "ram_mib", "ram_available_mib", "disk_free_mib", "devices"},
        )
        # Must be strictly JSON-serializable without NaN/Inf.
        encoded = json.dumps(info, allow_nan=False)
        self.assertEqual(json.loads(encoded), info)
        self.assertIsInstance(info["os"], str)
        self.assertIsInstance(info["arch"], str)
        self.assertIsInstance(info["python"], str)
        self.assertGreater(info["cpu_threads"], 0)
        self.assertGreater(info["ram_mib"], 0)
        self.assertGreater(info["disk_free_mib"], 0)
        self.assertEqual(info["devices"], [])
        # Pure stdlib: must not pull in GPU/model or network packages.
        for forbidden in ("torch", "onnxruntime", "requests", "subprocess"):
            self.assertNotIn(forbidden, host_info.__dict__)

    def test_setup_guidance_leaves_multi_gpu_choice_to_the_caller(self):
        devices = [
            {"type": "cuda", "name": "First GPU", "vram_mib": 8192},
            {"type": "cuda", "name": "Second GPU", "vram_mib": 24576},
        ]
        for ordered in (devices, list(reversed(devices))):
            with self.subTest(devices=ordered):
                result = host_info.resolve_device(ordered)
                self.assertIsNone(result["device"])
                self.assertIn("choose", result["error"].lower())
                self.assertEqual(result["fix_cmd"], "./art setup --set gpu_device=... --by caller")

    def test_a_worker_takes_the_configured_card_or_says_that_there_is_none(self):
        import setup_settings

        def card(count, requested=None, configured=None, shown=None):
            torch = mock.Mock()
            torch.cuda.device_count.return_value = count
            env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"} | ({"CUDA_VISIBLE_DEVICES": shown} if shown is not None else {})
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(setup_settings, "configured_gpu_device", return_value=configured):
                return host_info.worker_card(torch, requested), os.environ.get("CUDA_VISIBLE_DEVICES")

        self.assertEqual(card(1), ("cuda", None))
        self.assertEqual(card(2, configured="cuda:1"), ("cuda", "1"))
        self.assertEqual(card(2, configured="cuda:1", shown="3,5"), ("cuda", "5"))
        self.assertEqual(card(2, "cpu", "cuda:1"), ("cpu", None))
        self.assertEqual(card(1, configured="cpu"), ("cpu", None))
        self.assertEqual(card(0), ("cpu", None))
        self.assertEqual(card(0, configured="cuda:0", shown=""), ("cpu", ""))      # hidden on purpose
        with self.assertRaises((RuntimeError, ValueError)):      # asked for by name: no silent change to the processor
            card(0, "cuda")

    def test_cpu_threads_affinity_aware(self):
        with mock.patch.object(os, "sched_getaffinity", return_value={0, 2, 4}, create=True):
            self.assertEqual(host_info._cpu_threads(), 3)
        with mock.patch.object(os, "sched_getaffinity", side_effect=OSError("unsupported"), create=True):
            with mock.patch.object(os, "cpu_count", return_value=12):
                self.assertEqual(host_info._cpu_threads(), 12)

    def test_parse_devices_discrete_vs_shared_and_malformed(self):
        stats = {
            "devices": [
                {"name": "cuda:0 NVIDIA GeForce RTX 4080 : cudaMallocAsync", "type": "cuda", "vram_total": _gib(16), "vram_free": _gib(14.5)},
                {"name": "AMD Radeon RX 7900 XTX", "type": "rocm", "vram_total": _gib(24), "vram_free": _gib(22)},
                {"name": "Intel(R) Arc(TM) A770 Graphics", "type": "xpu", "vram_total": _gib(16), "vram_free": _gib(15)},
                {"name": "mps", "type": "mps", "vram_total": _gib(32), "vram_free": _gib(20)},
                {"name": "cpu", "type": "cpu", "vram_total": _gib(64), "vram_free": _gib(40)},
                {"name": "AMD Radeon(TM) Graphics", "type": "directml", "vram_total": _gib(16), "vram_free": _gib(12)},
                {"name": "Intel(R) Iris(R) Xe Graphics", "type": "xpu", "vram_total": _gib(8), "vram_free": _gib(6)},
                {"name": "NVIDIA Tegra Orin", "type": "cuda", "vram_total": _gib(16), "vram_free": _gib(10)},
                {"name": "cuda:0 AMD Radeon 890M Graphics : native", "type": "cuda", "vram_total": _gib(118), "vram_free": _gib(63)},
                {"name": "broken", "type": "cuda", "vram_total": -5, "vram_free": True},
                "skip-non-dict",
            ]
        }
        devs = host_info.inventory(ROOT, stats)["devices"]
        self.assertEqual(len(devs), 10)
        by_name = {d["name"]: d for d in devs}
        self.assertFalse(by_name["cuda:0 NVIDIA GeForce RTX 4080 : cudaMallocAsync"]["shared_memory"])
        self.assertEqual(by_name["cuda:0 NVIDIA GeForce RTX 4080 : cudaMallocAsync"]["vram_mib"], 16384)
        self.assertEqual(by_name["cuda:0 NVIDIA GeForce RTX 4080 : cudaMallocAsync"]["free_mib"], 14848)
        self.assertFalse(by_name["AMD Radeon RX 7900 XTX"]["shared_memory"])
        self.assertFalse(by_name["Intel(R) Arc(TM) A770 Graphics"]["shared_memory"])
        for shared_name in (
            "mps", "cpu", "AMD Radeon(TM) Graphics", "Intel(R) Iris(R) Xe Graphics",
            "NVIDIA Tegra Orin", "cuda:0 AMD Radeon 890M Graphics : native",
        ):
            self.assertTrue(by_name[shared_name]["shared_memory"], shared_name)
        self.assertIsNone(by_name["broken"]["vram_mib"])
        self.assertIsNone(by_name["broken"]["free_mib"])

        self.assertEqual(host_info.inventory(ROOT, {"devices": "not-a-list"})["devices"], [])

    def test_budget_higher_and_lower_memory(self):
        profile = {"min_vram_mib": 12000, "min_ram_mib": 24000, "min_disk_mib": 20000}

        # Higher memory discrete host -> zero warnings
        high_host = {
            "ram_mib": 65536,
            "disk_free_mib": 120000,
            "devices": [{"name": "RTX 4080", "type": "cuda", "vram_mib": 16384, "free_mib": 15000, "shared_memory": False}],
        }
        self.assertEqual(host_info.budget(high_host, profile), [])

        # Lower VRAM, RAM, and disk -> three advisory warnings
        low_host = {
            "ram_mib": 16384,
            "disk_free_mib": 8000,
            "devices": [{"name": "RTX 4060", "type": "cuda", "vram_mib": 8192, "free_mib": 7000, "shared_memory": False}],
        }
        warns = host_info.budget(low_host, profile)
        self.assertEqual(len(warns), 3)
        self.assertTrue(any("8192 MiB VRAM" in w for w in warns))
        self.assertTrue(any("system RAM 16384 MiB" in w for w in warns))
        self.assertTrue(any("free disk 8000 MiB" in w for w in warns))

        # Sufficient total VRAM but low currently-free VRAM
        busy_host = {
            "ram_mib": 32768,
            "disk_free_mib": 50000,
            "devices": [{"name": "RTX 4080", "type": "cuda", "vram_mib": 16384, "free_mib": 4000, "shared_memory": False}],
        }
        busy_warns = host_info.budget(busy_host, {"min_vram_mib": 12000})
        self.assertEqual(len(busy_warns), 1)
        self.assertIn("free VRAM", busy_warns[0])

    def test_budget_best_single_device_not_aggregate_and_shared_memory(self):
        # Two 8 GiB GPUs (16 GiB total) must NOT satisfy 12 GiB single-device profile.
        dual_8g = {
            "ram_mib": 65536,
            "disk_free_mib": 100000,
            "devices": [
                {"name": "GPU 0", "type": "cuda", "vram_mib": 8192, "free_mib": 8000, "shared_memory": False},
                {"name": "GPU 1", "type": "cuda", "vram_mib": 8192, "free_mib": 8000, "shared_memory": False},
            ],
        }
        warns = host_info.budget(dual_8g, {"min_vram_mib": 12000})
        self.assertEqual(len(warns), 1)
        self.assertIn("best single device", warns[0])
        self.assertIn("8192 MiB VRAM", warns[0])

        # Dedicated GPU preferred over larger shared iGPU -> no shared-memory warning
        hybrid = {
            "ram_mib": 65536,
            "disk_free_mib": 100000,
            "devices": [
                {"name": "AMD Radeon(TM) Graphics", "type": "directml", "vram_mib": 32768, "free_mib": 24000, "shared_memory": True},
                {"name": "RTX 4080", "type": "cuda", "vram_mib": 16384, "free_mib": 15000, "shared_memory": False},
            ],
        }
        self.assertEqual(host_info.budget(hybrid, {"min_vram_mib": 12000}), [])

        # Shared/unified-only host (Apple MPS) warns about shared memory even when vram_mib >= target
        mac = {
            "ram_mib": 32768,
            "disk_free_mib": 100000,
            "devices": [{"name": "mps", "type": "mps", "vram_mib": 24576, "free_mib": 20000, "shared_memory": True}],
        }
        mac_warns = host_info.budget(mac, {"min_vram_mib": 16000})
        self.assertEqual(len(mac_warns), 1)
        self.assertIn("integrated/shared memory", mac_warns[0])

    def test_budget_absent_devices_and_unavailable_metrics(self):
        profile = {"min_vram_mib": 12000, "min_ram_mib": 16000, "min_disk_mib": 10000}

        # Empty devices, missing RAM and disk -> three unavailability warnings
        empty_host = {"ram_mib": None, "disk_free_mib": None, "devices": []}
        warns = host_info.budget(empty_host, profile)
        self.assertEqual(len(warns), 3)
        self.assertTrue(all("unavailable" in w for w in warns))

        # CPU-only ComfyUI device must NOT satisfy GPU VRAM budget
        cpu_only = {
            "ram_mib": 65536,
            "disk_free_mib": 100000,
            "devices": [{"name": "cpu", "type": "cpu", "vram_mib": 65536, "free_mib": 40000, "shared_memory": True}],
        }
        cpu_warns = host_info.budget(cpu_only, {"min_vram_mib": 8000})
        self.assertEqual(len(cpu_warns), 1)
        self.assertIn("only CPU device", cpu_warns[0])

        # GPU with missing vram_mib
        unknown_vram = {
            "ram_mib": 32768,
            "disk_free_mib": 50000,
            "devices": [{"name": "Mystery GPU", "type": "cuda", "vram_mib": None, "free_mib": None, "shared_memory": False}],
        }
        unk_warns = host_info.budget(unknown_vram, {"min_vram_mib": 8000})
        self.assertEqual(len(unk_warns), 1)
        self.assertIn("lack vram_mib", unk_warns[0])

        # Empty profile -> no warnings even if host is empty
        self.assertEqual(host_info.budget(empty_host, {}), [])

    def test_budget_rejects_invalid_profiles(self):
        host = {"ram_mib": 32768, "disk_free_mib": 50000, "devices": []}
        bad_profiles = [
            "not-a-dict",
            {"weights_mib": 8000},
            {"min_vram_mib": -1},
            {"min_vram_mib": True},
            {"min_ram_mib": "16000"},
            {"min_disk_mib": float("nan")},
            {"min_disk_mib": float("inf")},
            {"min_vram_mib": None},
        ]
        for bad in bad_profiles:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    host_info.budget(host, bad)
        with self.assertRaises(ValueError):
            host_info.budget("not-a-dict", {})
        profile = {"min_ram_mib": 4096, "min_vram_mib": 4096}
        self.assertEqual(host_info.budget({**host, "ram_available_mib": 4096}, profile, configured_device="cpu"), [
            "gpu_device is configured to 'cpu'; needs a GPU with at least 4096 MiB VRAM",
        ])
        self.assertEqual(host_info.budget({**host, "ram_available_mib": 4095}, profile, configured_device="cpu"), [
            "gpu_device is configured to 'cpu'; needs a GPU with at least 4096 MiB VRAM",
            "available system RAM 4095 MiB is below 4096 MiB",
        ])


if __name__ == "__main__":
    unittest.main()

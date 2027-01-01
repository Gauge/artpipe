"""Host inventory and selection behavior on synthetic inputs."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import host_info as host


class HostInfoContracts(unittest.TestCase):
    def test_inventory_reads_affinity_and_os_ram_sources(self):
        with patch.object(host.os, "sched_getaffinity", return_value={3, 7}, create=True) as affinity:
            self.assertEqual(host._cpu_threads(), 2)
        affinity.assert_called_once_with(0)
        with patch.object(Path, "read_text", return_value="MemFree: 123 kB\nMemTotal: 4194304 kB\nMemAvailable: 1048576 kB"):
            self.assertEqual(host._physical_ram_mib(), 4096)
            self.assertEqual(host._physical_ram_mib(available=True), 1024)
        with patch.object(Path, "read_text", side_effect=OSError), \
                patch.object(host.os, "sysconf", side_effect={"SC_PHYS_PAGES": 4096, "SC_AVPHYS_PAGES": 1536,
                                                            "SC_PAGE_SIZE": 4096}.__getitem__, create=True) as call:
            self.assertEqual(host._physical_ram_mib(), 16)
            self.assertEqual(host._physical_ram_mib(available=True), 6)
        self.assertEqual([item.args[0] for item in call.call_args_list],
                         ["SC_PHYS_PAGES", "SC_PAGE_SIZE", "SC_AVPHYS_PAGES", "SC_PAGE_SIZE"])

    def test_macos_and_windows_memory_fallbacks_return_distinct_counters(self):
        def sysctl(name, size, length, ignored, options):
            self.assertEqual(name, b"hw.memsize")
            size._obj.value = 128 * 2**20
            return 0

        def mem(ptr):
            ptr._obj.f0 = 512 * 2**20
            ptr._obj.f1 = 320 * 2**20
            return True

        with patch.object(Path, "read_text", side_effect=OSError), \
                patch.object(host.os, "sysconf", side_effect=OSError, create=True):
            with patch.object(host.sys, "platform", "darwin"), \
                    patch.object(host.ctypes, "CDLL", return_value=SimpleNamespace(sysctlbyname=sysctl)) as library, \
                    patch.dict(sys.modules, psutil=SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=48 * 2**20))):
                self.assertEqual(host._physical_ram_mib(), 128)
                self.assertEqual(host._physical_ram_mib(available=True), 48)
                with patch.dict(sys.modules, psutil=None):
                    self.assertIsNone(host._physical_ram_mib(available=True))
            library.assert_called_once_with("libc.dylib")
            with patch.object(host.sys, "platform", "win32"), \
                    patch.object(host.ctypes, "windll", SimpleNamespace(
                        kernel32=SimpleNamespace(GlobalMemoryStatusEx=mem)), create=True):
                self.assertEqual(host._physical_ram_mib(), 512)
                self.assertEqual(host._physical_ram_mib(available=True), 320)

    def test_parse_devices_and_return_generic_class_without_product_identifier(self):
        stats = {"devices": [{"name": "fixture GPU", "type": "HIP", "vram_total": 49152 * 2**20,
                              "vram_free": 9874 * 2**20, "shared_memory": 1}, "ignored"]}
        self.assertEqual(host._parse_devices(stats), [
            {"name": "fixture GPU", "type": "hip", "vram_mib": 49152, "free_mib": 9874, "shared_memory": True},
        ])
        rows = (
            ({"name": "xpu fixture", "type": "unknown", "vram_mib": 12288},
             {"vendor": "intel", "type": "xpu", "vram_gib": 12, "arch": None, "shared_memory": False}),
            ({"name": "AMD CPU fixture"}, {"vendor": "amd", "type": "cpu", "vram_gib": None,
                                           "arch": None, "shared_memory": True}),
            ({"name": "Intel CPU fixture"}, {"vendor": "intel", "type": "cpu", "vram_gib": None,
                                             "arch": None, "shared_memory": True}),
            ({"type": "rocm", "vram_mib": 16384, "gcn_arch": "gfx-fixture:option"},
             {"vendor": "amd", "type": "rocm", "vram_gib": 16, "arch": "gfx-fixture", "shared_memory": False}),
        )
        for device, expected in rows:
            with self.subTest(device=device):
                self.assertEqual(host.device_class(device), expected)
        base = {"type": "cuda", "vram_gib": 12, "arch": "sm_80", "shared_memory": True}
        self.assertEqual(host.describe_class(base), "cuda sm_80 12 GiB shared")
        self.assertTrue(host.same_class(base, dict(base, arch=None)))
        self.assertFalse(host.same_class(base, dict(base, arch="sm_90")))
        self.assertFalse(host.same_class({"type": "unknown"}, {"type": "unknown"}))
        self.assertFalse(host.same_class(None, base))
        unknown_vendor = {"name": "amd fixture", "type": "unknown"}
        invalid_kind = dict(unknown_vendor, type="xpu", vendor="amd")
        self.assertFalse(host.same_class(unknown_vendor, invalid_kind))
        self.assertEqual(host.parse_sm([8, 6]), (8, 6))
        self.assertIsNone(host.parse_sm([8, 6, 0]))
        self.assertEqual(host.device_class({}, fallback_name="Intel CPU fixture"), rows[2][1])

    def test_an_nvidia_driver_too_old_for_the_pinned_pytorch_is_told_in_one_sentence(self):
        card = {"type": "cuda", "driver": "575.64.03"}
        said = host.driver_note("numpy==2\ntorch==2.14.1+cu130\n", [card])
        self.assertIn("driver here is 575.64.03", said)
        self.assertIn("needs 580 or newer", said)
        self.assertEqual(said.count(". "), 0)
        for pins, device in (("torch==2.14.1+cu130\n", {**card, "driver": "580.95.05"}), ("torch==2.11.0+cu128\n", card),
                             ("torch==2.14.1+cu130\n", {"type": "cuda", "driver": None}), ("torch==2.14.1+cu130\n", {"type": "cpu"})):
            self.assertIsNone(host.driver_note(pins, [device]))

    def test_accelerator_support_and_flash_attention_report_exact_reasons(self):
        self.assertEqual(host.flash_attention_facts({"type": "cuda"}), {
            "capable": None, "min_sm": "8.0", "reason": "compute_capability not reported offline",
        })
        self.assertEqual(host.flash_attention_facts({"type": "cuda", "shared_memory": True}), {
            "capable": False, "min_sm": "8.0", "reason": "requires discrete CUDA GPU with compute capability >= 8.0",
        })
        self.assertEqual(host.flash_attention_facts({"type": "cuda", "compute_capability": "7.5"}), {
            "capable": False, "compute_capability": "7.5", "min_sm": "8.0",
            "reason": "SM 7.5 is below minimum SM 8.0; use SDPA",
        })
        self.assertEqual(host.device_support_level({"type": "cuda", "compute_capability": "8.0", "shared_memory": True}),
                         "untested")
        self.assertEqual(host.device_support_level({"type": "cuda", "name": "swiftshader"}), "unsupported")
        self.assertEqual(host.device_support_level({"type": "other"}), "unsupported")
        self.assertEqual(host.device_support_level({"type": "cuda"}, os_name="windows"), "untested")
        self.assertEqual(host.annotate_devices([{"name": "cuda:3 fixture", "type": "cuda"},
                                                {"name": "independent fixture", "type": "cuda"},
                                                {"name": "accel", "type": "xpu"}, {"name": "fixture"}])[0]["support_level"],
                         "tested")
        self.assertEqual([d["id"] for d in host.annotate_devices([
            {"name": "cuda:3 fixture", "type": "cuda"}, {"type": "cuda"}, {"type": "xpu"}, {"name": "fixture"},
        ])], ["cuda:3", "cuda:4", "xpu:0", "unknown:0"])
        self.assertEqual(host.support_facts({"os": "windows", "arch": "x86_64"}), {
            "os": "tested", "os_note": "Guided setup installs the ComfyUI templates on x86-64 Windows. Some other tools need manual setup.",
            "gpu": "cpu_only", "gpu_note": "No GPU accelerator detected; CPU capabilities work and GPU model steps report VRAM requirements.",
            "guide": "docs/artpipe/SETUP-WINDOWS.md",
        })
        self.assertEqual(host.support_facts({"arch": "fixture32"})["os_note"],
                         "Automatic setup is untested/unsupported on unknown/fixture32.")
        self.assertEqual(host.support_facts({"os": "fixture-os"})["os_note"],
                         "Automatic setup is untested/unsupported on fixture-os/unknown.")

    def test_device_resolution_distinguishes_name_ordinal_and_ambiguity(self):
        devices = [
            {"type": "cuda", "name": "cuda:0 fixture primary", "vram_mib": 16384},
            {"type": "cuda", "name": "cuda:1 fixture secondary", "vram_mib": 8192},
        ]
        annotated = host.annotate_devices(devices)
        ids = ["cuda:0", "cuda:1"]
        for request, ix in (("0", 0), ("1", 1), ("cuda:1", 1), ("secondary", 1)):
            with self.subTest(request=request):
                self.assertEqual(host.resolve_device(devices, request), {
                    "ok": True, "mode": "configured_gpu", "configured": request,
                    "device": annotated[ix], "available_devices": ids,
                })
        for request, mode, code in (
            ("auto", "error", "auto_device_forbidden"),
            ("fixture", "error", "configured_device_ambiguous"),
            ("remote", "error", "configured_device_missing"),
            (None, "error", "multi_gpu_unconfigured"),
        ):
            with self.subTest(request=request):
                result = host.resolve_device(devices, request)
                self.assertEqual((result["ok"], result["mode"], result["code"], result["configured"],
                                  result["device"], result["available_devices"], result["fix_cmd"]),
                                 (False, mode, code, request, None, ids, "./art setup --set gpu_device=... --by caller"))
                if request == "auto":
                    self.assertEqual(result["error"],
                                     "gpu_device='auto' is not allowed; configure an explicit device ID or 'cpu'.")
                else:
                    self.assertIn("cuda:0", result["error"])
                    self.assertIn("cuda:1", result["error"])
        self.assertEqual(host.resolve_device([], "missing")["error"],
                         "Configured gpu_device='missing' was not found on this host (available: ['cpu']).")
        self.assertEqual(host.resolve_device(devices[:1]), {
            "ok": True, "mode": "single_gpu", "configured": None, "device": annotated[0], "available_devices": ["cuda:0"],
        })
        self.assertEqual(host.resolve_device(devices, "cpu"), {
            "ok": True, "mode": "configured_cpu", "configured": "cpu", "device": None, "available_devices": ids,
        })
        self.assertEqual(host.resolve_device([]), {
            "ok": True, "mode": "cpu_only", "configured": None, "device": None, "available_devices": [],
        })
        conflict = [{"type": "cuda", "id": "cuda:1", "name": "fixture A"},
                    {"type": "rocm", "id": "rocm:0", "name": "fixture B"}]
        self.assertEqual(host.resolve_device(conflict, "1")["code"], "configured_device_missing")

    def test_runtime_selection_has_no_implicit_gpu_fallback(self):
        self.assertEqual(host.resolve_runtime_device("cuda:0", cuda_count=1), ("cuda:0", 0))
        self.assertEqual(host.resolve_runtime_device("auto", cuda_count=1), ("cuda:0", 0))
        self.assertEqual(host.resolve_runtime_device("auto", configured="cpu"), ("cpu", None))
        with self.assertRaisesRegex(RuntimeError, r"detected CUDA devices: \['none'\]"):
            host.resolve_runtime_device("auto", configured="cuda:0", cuda_count=0)
        for request, cfg, count, needed, message in (
            ("cuda:1", None, 1, False, "Requested device 'cuda:1' is unavailable"),
            ("auto", "auto", 1, False, "gpu_device='auto' is not allowed"),
            ("cuda", "cpu", 1, False, "CUDA execution requested"),
            ("auto", "cpu", 1, True, "CUDA execution requested"),
            ("auto", "cuda:1", 1, False, "Configured gpu_device='cuda:1' was not found"),
            ("cuda", None, 0, False, "CUDA GPU required"),
            ("auto", None, 0, True, "CUDA GPU required"),
        ):
            with self.subTest(request=request, cfg=cfg), self.assertRaisesRegex(RuntimeError, message):
                host.resolve_runtime_device(request, configured=cfg, cuda_count=count, gpu_required=needed)

    def test_host_fingerprint_and_capacity_advice_use_the_selected_device(self):
        device = {"name": "cuda:0 fixture : cudaMallocAsync", "type": "cuda", "vram_mib": 16384,
                  "compute_capability": "8.0", "driver": "fixture-driver"}
        data = {"os": "linux", "arch": "x86_64", "devices": [{"type": "cpu", "name": "fixture CPU"}, device]}
        payload = {"os": "linux", "arch": "x86_64", "gpu_name": "fixture", "gpu_type": "cuda",
                   "gpu_vram_gib": 16, "compute_capability": "8.0", "driver": "fixture-driver",
                   "comfyui": "fixture-ref"}
        expected = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
        self.assertEqual(host.host_fingerprint(data, comfyui="fixture-ref"), expected)
        payload.update(gpu_name="cpu", gpu_type="cpu", gpu_vram_gib=None, compute_capability=None, driver=None)
        expected = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
        self.assertEqual(host.host_fingerprint(dict(data, devices=[]), comfyui="fixture-ref"), expected)
        device.update(name="fixture", free_mib=1000)
        data.update(ram_mib=4096, ram_available_mib=1024)
        self.assertEqual(host.budget(data, {"min_vram_mib": 1200}, configured_device="cuda:0"),
                         ["configured device 'fixture' has 1000 MiB free VRAM, below 1200 MiB"])
        self.assertEqual(host.budget(data, {"min_vram_mib": 20000}),
                         ["best single device 'fixture' has 16384 MiB VRAM, below 20000 MiB (3616 MiB spill requires offload support)"])
        self.assertEqual(host.budget(data, {"min_ram_mib": 1024}), [])

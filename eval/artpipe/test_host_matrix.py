"""Simulated-host matrix tests for hardware-neutral discovery, configuration, and diagnostics.

Exercises `./art host`, `./art setup`, `./art doctor`, `./art models --tasks`, `./art plan`,
`comfy_memory`, `comfy_sandbox`, `comfy_canary`, `vlm_client`, and `registry` across simulated
single-machine hardware fixtures (H1-H8, H11-H14):
- H1/H3: Single NVIDIA GPUs (8, 12, 16, 24, 48 GB), smaller variants & offload options, no silent swaps,
  and SM capability-based FlashAttention gating (SM 7.5 vs 8.0/8.6/8.9/9.0/12.0).
- H2: CPU-only host (CPU steps clean; GPU models state required VRAM + explicit options).
- H4: Shared GPU with low free VRAM (24 GB total, 2 GB free -> insufficient_free_vram against free VRAM).
- H5: Multi-GPU host (unset -> multi_gpu_unconfigured error + fix_cmd; 'auto' rejected; missing ordinal
  -> configured_device_missing; explicit cuda:0 vs cuda:1 -> strict binding across doctor/memory/sandbox).
- H6: Unified memory (Linux sysfs GTT APU & Apple Silicon MPS -> shared_memory + untested support level).
- H7: AMD ROCm & Intel XPU discrete GPUs (offline discovery + untested support level).
- H8: Non-dev / tools-only deploy (missing eval/ fallback for vlm_client; no shipped bench; VLM MAX_SLOTS=1 default;
  no dev-root path leaks).
- H11: Low disk & model_storage_gb cap (fits_storage annotations + storage_error with fix_cmd).
- H12: Offline / air-gapped operation (ComfyUI unreachable, zero network access).
- H13: Changed host_fingerprint marks golden.json and tasks_2d.json stale with fix_cmd hints.
- H14: Windows & macOS OS support-level facts and dynamic platform archive selection in setup_tools.
"""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import capacity  # noqa: E402
import art_config  # noqa: E402
import comfy_canary  # noqa: E402
import comfy_memory  # noqa: E402
import comfy_sandbox  # noqa: E402
import hand_check  # noqa: E402
import host_info  # noqa: E402
import installation  # noqa: E402
import interpolate  # noqa: E402
from picture_choice import KLEIN, SETTINGS  # noqa: E402
import held  # noqa: E402
import main  # noqa: E402
import model_profiles as profiles  # noqa: E402
import model_tasks  # noqa: E402
import paths  # noqa: E402
import probe  # noqa: E402
import refpose  # noqa: E402
import registry  # noqa: E402
import setup_runtime  # noqa: E402
import setup_settings  # noqa: E402
import setup_tools  # noqa: E402
import vlm_client  # noqa: E402


FORBIDDEN_TOKENS = (
    "aigen-dev",
    "nvme-only",
    "nvme-mirror",
    "desktop-sandbox",
    ":18188",
    ":18189",
    ":18080",
    "~/.local/share/uv",
)


def _fake_cuda_device(
    ordinal: int,
    name: str,
    vram_mib: int,
    *,
    free_mib: int | None = None,
    cc: str = "8.6",
    driver: str = "570.124",
) -> dict:
    return {
        "id": f"cuda:{ordinal}",
        "name": name,
        "type": "cuda",
        "vendor": "NVIDIA",
        "vram_mib": vram_mib,
        "free_mib": vram_mib if free_mib is None else free_mib,
        "compute_capability": cc,
        "driver": driver,
        "shared_memory": False,
    }


def _fake_base_inventory(
    devices: list[dict],
    *,
    os_name: str = "linux",
    arch: str = "x86_64",
    ram_mib: int = 32768,
    ram_available_mib: int = 28672,
    disk_free_mib: int = 204800,
) -> dict:
    return {
        "os": os_name,
        "arch": arch,
        "python": "3.12.11",
        "cpu_threads": 16,
        "ram_mib": ram_mib,
        "ram_available_mib": ram_available_mib,
        "disk_free_mib": disk_free_mib,
        "devices": [dict(d) for d in devices],
    }


class SimulatedHostMatrixTests(unittest.TestCase):
    def setUp(self):
        tmp_base = ROOT / "data/artpipe/tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        self._tmp = tempfile.TemporaryDirectory(dir=tmp_base)
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name) / "home"
        self.home.mkdir(parents=True)
        (self.home / "models/checkpoints").mkdir(parents=True)

    def _assert_no_owner_leaks(self, payload, label: str = ""):
        # Normalize current checkout/worktree/temp roots before checking for host user paths.
        text = json.dumps(payload, sort_keys=True)
        for known, tag in (
            (str(self.home), "<TMP_HOME>"),
            (sys.executable, "<PYTHON>"),       # the one that runs this test, named by doctor when it lacks packages
            (str(ROOT), "<CODE_ROOT>"),
            (str(paths.runtime_home), "<RUNTIME_HOME>"),
            (str(paths.code_root), "<CODE_ROOT>"),
        ):
            text = text.replace(known, tag)
        for token in FORBIDDEN_TOKENS:
            self.assertNotIn(token, text, f"Forbidden token {token!r} leaked in {label}")
        self.assertNotIn("/home/", text, f"Host /home/ path leaked in {label}: {text[:400]}")

    def _run_host_and_doctor(self, inv: dict, steps: list[dict] | None = None):
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(main, "runtime_home", self.home))
            stack.enter_context(mock.patch.object(probe, "runtime_home", self.home))
            stack.enter_context(mock.patch.object(profiles, "runtime_home", self.home))
            stack.enter_context(mock.patch.object(interpolate, "runtime_home", self.home))  # RIFE tool paths
            stack.enter_context(mock.patch.object(main, "api", side_effect=ConnectionRefusedError("offline")))
            stack.enter_context(mock.patch.object(probe, "pcie", lambda devs: None))
            stack.enter_context(mock.patch.object(probe, "offline_devices", return_value=list(inv["devices"])))
            stack.enter_context(mock.patch.object(host_info, "inventory", side_effect=lambda *_a, **_kw: _fake_base_inventory(
                inv["devices"],
                os_name=inv["os"],
                arch=inv["arch"],
                ram_mib=inv["ram_mib"],
                ram_available_mib=inv["ram_available_mib"],
                disk_free_mib=inv["disk_free_mib"],
            )))
            hw = main.hardware_info(None)
            host_rep = probe.host_report(self.home, hw, {}, comfyui=False)
            doc_rep = main.doctor(False, steps)
            tasks_rep = model_tasks.query_tasks((), root=ROOT, home=self.home, host=hw)
        self._assert_no_owner_leaks(host_rep, "host")
        self._assert_no_owner_leaks(doc_rep, "doctor")
        self._assert_no_owner_leaks(tasks_rep, "models --tasks")
        return host_rep, doc_rep, tasks_rep

    def test_h1_h3_single_nvidia_vram_ladder_8_to_48gb_and_sm_capability_gating(self):
        # Verify SM capability-based FlashAttention gating across architectures (Turing -> Blackwell).
        sm_cases = [
            ("7.5", False),   # Turing
            ("8.0", True),    # Ampere A100
            ("8.6", True),    # Ampere GA102/104
            ("8.9", True),    # Ada Lovelace
            ("9.0", True),    # Hopper
            ("12.0", True),   # Blackwell
        ]
        for cc, expected in sm_cases:
            fa = host_info.flash_attention_facts({"type": "cuda", "vendor": "NVIDIA", "compute_capability": cc})
            self.assertEqual(fa["capable"], expected, f"cc={cc}")
            self.assertEqual(fa["min_sm"], "8.0")

        # Plan never silently swaps the requested model regardless of card size.
        klein_brief = main.plan({"goal": "image", "model": "klein", "prompt": "wooden lantern", "seed": 17, **SETTINGS}, brief=True)
        self.assertTrue(klein_brief["ok"])
        self._assert_no_owner_leaks(klein_brief, "plan --brief")
        klein_plan = main.plan({"goal": "image", "model": "klein", "prompt": "wooden lantern", "seed": 17, **SETTINGS})
        self.assertTrue(klein_plan["ok"])
        self.assertEqual(klein_plan["steps"][0]["engine"], "klein")
        self._assert_no_owner_leaks(klein_plan, "plan")

        klein_steps = klein_plan["steps"]
        # Without 3D only the picture is judged.
        mesh_steps = main.plan({"goal": "gameprop", "prompt": "iron anvil", "seed": 17, **KLEIN})["steps"] if held.on() else klein_steps

        # Single-GPU VRAM ladder: 8, 12, 16, 24, 48 GiB with gpu_device unset.
        fit_counts = []
        for idx, vram_mib in enumerate((8192, 12288, 16384, 24576, 49152)):
            inv = _fake_base_inventory([
                _fake_cuda_device(0, f"Generic CUDA Adapter {vram_mib // 1024}G", vram_mib, cc="8.9")
            ])
            host_rep, doc_klein, tasks_rep = self._run_host_and_doctor(inv, klein_steps)
            self.assertTrue(host_rep["ok"])
            self.assertIsNone(host_rep["configured_device"])
            self.assertEqual(host_rep["target_device"], "cuda:0")
            self.assertNotIn("device_error", host_rep)
            self.assertEqual(host_rep["support"]["os"], "tested")
            self.assertEqual(host_rep["support"]["gpu"], "tested")

            _, doc_mesh, _ = self._run_host_and_doctor(inv, mesh_steps)
            if vram_mib == 8192:
                # Default Klein and mesh ran on an 8 GiB card, so only the unproven variant gets fit_issues and options.
                self.assertNotIn("fit_issues", doc_klein)
                self.assertNotIn("fit_issues", doc_mesh)
                self.assertLessEqual(doc_klein["runnability"][0]["vram_mib"], 8192)
                big_steps = main.plan({"goal": "image", "model": "klein-bf16", "prompt": "lantern", "seed": 17, **SETTINGS})["steps"]
                _, doc_big, _ = self._run_host_and_doctor(inv, big_steps)
                big_issue = doc_big["fit_issues"][0]
                self.assertEqual(big_issue["reason"], "insufficient_vram")
                self.assertEqual(big_issue["device_vram_mib"], 8192)
                self.assertGreater(big_issue["required_vram_mib"], 8192)
                self.assertTrue(big_issue["options"]["offload"], "Expected offload options for 8 GiB GPU")
                self.assertIn(str(big_issue["required_vram_mib"]), big_issue["options"]["target_machine"])
                # A larger variant that does not fit names the smaller ones.
                smaller_ids = {v["variant"] for v in big_issue["options"]["smaller_variants"]}
                self.assertIn("klein", smaller_ids)
            elif vram_mib >= 24576:
                self.assertNotIn("fit_issues", doc_klein)
                self.assertNotIn("fit_issues", doc_mesh)

            fitting_models = sum(
                1
                for t in tasks_rep["tasks"].values()
                for m in t["models"]
                if m.get("fits_device") is True
            )
            fit_counts.append(fitting_models)

        # Monotonically non-decreasing model fit count from 8 GiB -> 48 GiB.
        self.assertEqual(fit_counts, sorted(fit_counts))
        self.assertLess(fit_counts[0], fit_counts[-1])

    def test_h2_cpu_only_host_and_explicit_cpu_configuration(self):
        inv = _fake_base_inventory([])
        klein_steps = main.plan({"goal": "image", "model": "klein", "prompt": "stone arch", "seed": 17, **SETTINGS})["steps"]
        host_rep, doc_rep, tasks_rep = self._run_host_and_doctor(inv, klein_steps)

        self.assertIsNone(host_rep["target_device"])
        self.assertEqual(host_rep["support"]["gpu"], "cpu_only")
        self.assertNotIn("device_error", doc_rep)
        self.assertIn("fit_issues", doc_rep)
        issue = doc_rep["fit_issues"][0]
        self.assertEqual(issue["reason"], "no_gpu")
        self.assertIn("Needs a GPU with at least", issue["message"])
        self.assertEqual([o["method"] for o in issue["options"]["offload"]], ["cpu"])

        # GPU task rows report fits_device=False on CPU-only host without crashing or auto-swapping.
        for task in tasks_rep["tasks"].values():
            for row in task["models"]:
                if row.get("peak_vram_mib"):
                    self.assertFalse(row["fits_device"])

        # CPU-only step produces zero GPU fit_issues.
        _, doc_cpu, _ = self._run_host_and_doctor(inv, [{"id": "sheet1", "kind": "sheet", "inputs": ["a.png"]}])
        self.assertNotIn("fit_issues", doc_cpu)

        # Explicit gpu_device=cpu configuration validates cleanly even when a GPU is present.
        setup_settings.store(["gpu_device=cpu"], home=self.home, by="agent")
        inv_with_gpu = _fake_base_inventory([_fake_cuda_device(0, "Generic CUDA 12G", 12288)])
        host_cpu, doc_explicit_cpu, _ = self._run_host_and_doctor(inv_with_gpu, klein_steps)
        self.assertEqual(host_cpu["configured_device"], "cpu")
        self.assertEqual(host_cpu["target_device"], "cpu")
        self.assertNotIn("device_error", doc_explicit_cpu)
        self.assertEqual(doc_explicit_cpu["fit_issues"][0]["reason"], "no_gpu")

    def test_h4_shared_gpu_checks_free_vram_at_job_time(self):
        # 24 GiB card where other processes hold 22 GiB, leaving 2 GiB free.
        inv = _fake_base_inventory([_fake_cuda_device(0, "Generic CUDA 24G", 24576, free_mib=2048)])
        klein_steps = main.plan({"goal": "image", "model": "klein", "prompt": " lantern", "seed": 17, **SETTINGS})["steps"]
        _, doc_rep, tasks_rep = self._run_host_and_doctor(inv, klein_steps)

        self.assertIn("fit_issues", doc_rep)
        issue = doc_rep["fit_issues"][0]
        self.assertEqual(issue["reason"], "insufficient_free_vram")
        self.assertEqual(issue["device_vram_mib"], 24576)
        self.assertEqual(issue["free_vram_mib"], 2048)

        # Shortlist distinguishes total capacity (fits_device=True) from current free memory (fits_free_vram=False).
        any_split = any(
            m.get("fits_device") is True and m.get("fits_free_vram") is False
            for t in tasks_rep["tasks"].values()
            for m in t["models"]
        )
        self.assertTrue(any_split, "Expected models that fit 24 GiB total but not 2 GiB free")

    def test_h5_multi_gpu_requires_agent_configuration_and_binds_strictly(self):
        two_gpus = [
            _fake_cuda_device(0, "Generic CUDA 8G", 8192, cc="8.6"),
            _fake_cuda_device(1, "Generic CUDA 24G", 24576, cc="8.9"),
        ]
        inv = _fake_base_inventory(two_gpus)
        klein_steps = main.plan({"goal": "image", "model": "klein", "prompt": "lantern", "seed": 17, **SETTINGS})["steps"]

        # 1. Unset on multi-GPU -> explicit configuration problem (never guesses or auto-selects cuda:1).
        host_unset, doc_unset, _ = self._run_host_and_doctor(inv, klein_steps)
        self.assertIn("device_error", host_unset)
        self.assertEqual(host_unset["device_error"]["code"], "multi_gpu_unconfigured")
        self.assertEqual(host_unset["device_error"]["available_devices"], ["cuda:0", "cuda:1"])
        self.assertFalse(doc_unset["ok"])
        self.assertIn("gpu_device", doc_unset["missing_or_changed"])
        self.assertEqual(doc_unset["device_error"]["code"], "multi_gpu_unconfigured")
        self.assertIn("gpu_device=...", doc_unset["device_error"]["fix_cmd"])

        # 2. 'auto' is rejected at setup time and at resolution time.
        with self.assertRaisesRegex(ValueError, "must name a specific device"):
            setup_settings.store(["gpu_device=auto"], home=self.home, by="agent")

        # 3. Missing ordinal -> configured_device_missing with fix_cmd.
        setup_settings.store(["gpu_device=cuda:9"], home=self.home, by="agent")
        _, doc_missing, _ = self._run_host_and_doctor(inv, klein_steps)
        self.assertFalse(doc_missing["ok"])
        self.assertEqual(doc_missing["device_error"]["code"], "configured_device_missing")
        self.assertIn("gpu_device=...", doc_missing["device_error"]["fix_cmd"])

        # 4. Explicit cuda:1 -> binds strictly to 24 GiB card across doctor, comfy_memory, and comfy_sandbox.
        setup_settings.store(["gpu_device=cuda:1"], home=self.home, by="agent")
        host_c1, doc_c1, _ = self._run_host_and_doctor(inv, klein_steps)
        self.assertEqual(host_c1["configured_device"], "cuda:1")
        self.assertEqual(host_c1["target_device"], "cuda:1")
        self.assertNotIn("device_error", doc_c1)
        self.assertNotIn("fit_issues", doc_c1)

        fake_stats = {
            "system": {"ram_total": 32 * 2**30, "ram_free": 24 * 2**30, "argv": [], "comfyui_version": "0.3.10"},
            "devices": [
                {"name": "cuda:0 Generic CUDA 8G", "type": "cuda", "vram_total": 8192 * 2**20, "vram_free": 7000 * 2**20},
                {"name": "cuda:1 Generic CUDA 24G", "type": "cuda", "vram_total": 24576 * 2**20, "vram_free": 18000 * 2**20},
            ],
        }
        chosen_raw = comfy_memory.selected_stats_device(fake_stats["devices"], home=self.home)
        self.assertIn("cuda:1", chosen_raw["name"])
        sample_entry: dict = {}
        comfy_memory.sample(sample_entry, fake_stats, home=self.home)
        self.assertIn("cuda:1", sample_entry["device"])
        self.assertEqual(sample_entry["peak_vram_mib"], 24576 - 18000)

        lane = comfy_sandbox.Lane(self.home)
        with mock.patch.object(comfy_sandbox, "api", side_effect=OSError("offline")), \
             mock.patch.object(host_info, "inventory", return_value=_fake_base_inventory(two_gpus)):
            self.assertEqual(lane._device_vram_mib(), 24576)

        # 5. Switching to cuda:0 binds strictly to the 8 GiB card (surfacing 8 GiB fit_issues).
        setup_settings.store(["gpu_device=cuda:0"], home=self.home, by="agent")
        big_steps = main.plan({"goal": "image", "model": "klein-bf16", "prompt": "lantern", "seed": 17, **SETTINGS})["steps"]
        _, doc_c0, _ = self._run_host_and_doctor(inv, big_steps)
        self.assertEqual(doc_c0["target_device"], "cuda:0")
        self.assertIn("fit_issues", doc_c0)
        self.assertEqual(doc_c0["fit_issues"][0]["device_vram_mib"], 8192)
        with mock.patch.object(comfy_sandbox, "api", side_effect=OSError("offline")), \
             mock.patch.object(host_info, "inventory", return_value=_fake_base_inventory(two_gpus)):
            self.assertEqual(lane._device_vram_mib(), 8192)

    def test_h6_h7_h14_unified_memory_amd_intel_and_cross_os_support_facts(self):
        # H6a: Linux sysfs unified-memory APU (512 MiB BIOS carve-out + 64 GiB GTT).
        fake_pci = self.home / "sys_pci"
        apu_dir = fake_pci / "0000:c5:00.0"
        apu_dir.mkdir(parents=True)
        (apu_dir / "class").write_text("0x030000\n")
        (apu_dir / "vendor").write_text("0x1002\n")
        (apu_dir / "mem_info_vram_total").write_text(str(512 * 2**20))
        (apu_dir / "mem_info_gtt_total").write_text(str(65536 * 2**20))
        (apu_dir / "mem_info_gtt_used").write_text(str(4096 * 2**20))

        pci_cards = probe.pci_gpus(fake_pci)
        self.assertEqual(len(pci_cards), 1)
        self.assertEqual(pci_cards[0]["id"], "rocm:0")
        self.assertTrue(pci_cards[0]["shared_memory"])
        self.assertEqual(pci_cards[0]["vram_mib"], 65536)
        self.assertEqual(pci_cards[0]["free_mib"], 61440)
        self.assertEqual(pci_cards[0]["carveout_vram_mib"], 512)

        with mock.patch.object(probe, "nvidia", return_value=[]):
            setup_hw = setup_runtime.hardware(self.home, fake_pci)
        setup_cards = setup_hw["devices"]
        self.assertEqual(setup_cards[0]["vram_mib"], 65536)
        self.assertTrue(setup_cards[0]["shared_memory"])

        apu_inv = _fake_base_inventory(pci_cards, ram_mib=65536)
        apu_host, _, _ = self._run_host_and_doctor(apu_inv)
        self.assertEqual(apu_host["support"]["gpu"], "untested")
        self.assertIn("shared-memory", apu_host["support"]["gpu_note"])
        self.assertTrue(apu_host["devices"][0]["shared_memory"])

        # H6b + H14: Apple Silicon macOS unified memory.
        with mock.patch.object(probe.sys, "platform", "darwin"), \
             mock.patch.object(probe.platform, "machine", return_value="arm64"), \
             mock.patch.object(host_info, "_physical_ram_mib", return_value=32768):
            mac_cards = probe.apple_silicon(ram_mib=32768)
        self.assertEqual(mac_cards[0]["id"], "mps:0")
        self.assertTrue(mac_cards[0]["shared_memory"])
        self.assertEqual(mac_cards[0]["vram_mib"], 32768)
        mac_inv = _fake_base_inventory(mac_cards, os_name="darwin", arch="arm64", ram_mib=32768)
        mac_host, _, _ = self._run_host_and_doctor(mac_inv)
        self.assertEqual(mac_host["support"]["os"], "unsupported")
        self.assertEqual(mac_host["support"]["gpu"], "untested")

        # H7: Discrete AMD ROCm & Intel XPU GPUs.
        for kind, vendor in (("rocm", "AMD"), ("xpu", "Intel")):
            disc = [{
                "id": f"{kind}:0",
                "name": f"{vendor} Discrete Adapter 16G",
                "type": kind,
                "vendor": vendor,
                "vram_mib": 16384,
                "free_mib": 16384,
                "shared_memory": False,
            }]
            h_rep, _, _ = self._run_host_and_doctor(_fake_base_inventory(disc))
            self.assertEqual(h_rep["support"]["gpu"], "untested")
            self.assertNotIn("flash_attention", h_rep["devices"][0])

        # H14: Windows host reports its tested setup, an untested card + SETUP-WINDOWS.md guide, and setup.lock.json carries platform metadata.
        win_inv = _fake_base_inventory([_fake_cuda_device(0, "Generic CUDA 16G", 16384)], os_name="windows", arch="x86_64")
        win_host, _, _ = self._run_host_and_doctor(win_inv)
        self.assertEqual((win_host["support"]["os"], win_host["support"]["gpu"]), ("tested", "untested"))
        self.assertEqual(win_host["support"]["guide"], "docs/artpipe/SETUP-WINDOWS.md")

        setup_lock = json.loads((ROOT / "setup.lock.json").read_text())
        self.assertEqual(setup_lock.get("platform"), "linux-x86_64")

    def test_h8_portable_deploys_without_eval_or_dev_root(self):
        # Conservative 1-slot VLM default, configurable via setup or env var.
        self.assertEqual(vlm_client.MAX_SLOTS, 1)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ARTPIPE_VLM_MAX_SLOTS", None)
            self.assertEqual(vlm_client.default_max_slots(home=self.home), 1)
            setup_settings.store(["vlm_max_slots=4"], home=self.home, by="agent")
            self.assertEqual(vlm_client.default_max_slots(home=self.home), 4)
            with mock.patch.dict(os.environ, {"ARTPIPE_VLM_MAX_SLOTS": "3"}):
                self.assertEqual(vlm_client.default_max_slots(home=self.home), 3)

        # The standard reviewer lives in the shipped Python modules.
        empty_deploy = self.home / "deploy_no_eval"
        empty_deploy.mkdir()
        import standard_reviewer
        with mock.patch.object(art_config, "resolve", return_value={"type": "openai"}):
            cls = vlm_client.load_reviewer_client()
        self.assertIs(cls, standard_reviewer.ReviewerClient)

        # The block bench is a developer command (tools/dev/art-dev bench), not part of the shipped CLI.
        with mock.patch.object(main, "ROOT", empty_deploy), \
             mock.patch.object(sys, "argv", ["art", "bench", "--list"]):
            with self.assertRaisesRegex(ValueError, "invalid choice: 'bench'"):
                main.main()

        # No dev-root fallbacks in hand_check, refpose, or installation.
        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch.object(paths, "runtime_home", empty_deploy), \
             mock.patch.object(paths, "code_root", empty_deploy):
            os.environ.pop("ARTPIPE_EXTRA_MODELS", None)
            self.assertEqual(hand_check.model_dirs(), [empty_deploy / "models"])
            with self.assertRaises(FileNotFoundError):
                refpose.find("nonexistent_fixture.onnx")
        self.assertNotIn("ARTPIPE_DEV_ROOT", Path(installation.__file__).read_text())

    def test_h11_storage_cap_and_low_disk_diagnostics(self):
        # Create 6 MiB of installed weights under models/checkpoints and set a tiny cap below 6 MiB.
        weight = self.home / "models/checkpoints/big.safetensors"
        weight.write_bytes(b"\x00" * (6 * 2**20))
        setup_file = self.home / "data/artpipe/setup.json"
        setup_file.parent.mkdir(parents=True, exist_ok=True)
        # 0.002 GiB (~2 MiB) cap < 6 MiB installed
        setup_file.write_text(json.dumps({
            "version": 1,
            "settings": {"downloads": "yes", "model_storage_gb": 0.002, "commercial_use": "unsure"},
        }))

        inv = _fake_base_inventory([_fake_cuda_device(0, "Generic CUDA 16G", 16384)], disk_free_mib=512)
        klein_steps = main.plan({"goal": "image", "model": "klein", "prompt": "lantern", "seed": 17, **SETTINGS})["steps"]
        _, doc_rep, tasks_rep = self._run_host_and_doctor(inv, klein_steps)

        self.assertFalse(doc_rep["ok"])
        self.assertIn("model_storage_gb", doc_rep["missing_or_changed"])
        self.assertEqual(doc_rep["storage_error"]["code"], "storage_cap_exceeded")
        self.assertGreaterEqual(doc_rep["storage_error"]["models_used_mib"], 6)
        self.assertEqual(doc_rep["storage_error"]["fix_cmd"], "./art setup")
        self.assertTrue(tasks_rep["storage"]["cap_exceeded"])
        self.assertEqual(tasks_rep["storage"]["disk_free_mib"], 512)

    def test_h13_host_fingerprint_staleness_and_measured_on_labels(self):
        # 1. Shared capability manifest schema accepts a device class (or a list), and rejects product names.
        cap_manifest_path = next(sorted((ROOT / "tools/artpipe/capabilities").glob("*/manifest.json")).__iter__())
        sample_manifest = json.loads(cap_manifest_path.read_text())
        sample_manifest["resources"]["measured_on"] = {"vendor": "nvidia", "type": "cuda", "vram_gib": 12, "arch": "sm_86", "shared_memory": False}
        registry._validate(sample_manifest, cap_manifest_path.parent.name)
        sample_manifest["resources"]["measured_on"] = [{"vendor": "nvidia", "type": "cuda", "vram_gib": 12, "arch": "sm_86", "shared_memory": False}, {"vendor": None, "type": "cpu", "vram_gib": None, "arch": "x86_64", "shared_memory": True}]
        registry._validate(sample_manifest, cap_manifest_path.parent.name)
        for bad in ("Generic GPU 12 GiB", {"name": "Generic GPU", "type": "cuda", "vram_mib": 12288, "shared_memory": False}):
            sample_manifest["resources"]["measured_on"] = bad
            with self.assertRaises(ValueError):
                registry._validate(sample_manifest, cap_manifest_path.parent.name)

        # 2. Record golden.json and tasks_2d.json on Host A (12 GiB GPU), then check on Host B (24 GiB GPU).
        host_a = _fake_base_inventory([_fake_cuda_device(0, "Generic GPU Alpha 12G", 12288, cc="8.6")])
        host_b = _fake_base_inventory([_fake_cuda_device(0, "Generic GPU Beta 24G", 24576, cc="8.9")])

        from PIL import Image
        import numpy as np
        canary_png = self.home / "canary.png"
        Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(canary_png)
        fp_img = comfy_canary.fingerprint(canary_png)
        renders = {fam: {"graph_sha256": "g-" + fam, "fingerprint": fp_img} for fam in comfy_canary.FAMILIES}

        with mock.patch.object(host_info, "inventory", return_value=host_a), \
             mock.patch.object(probe, "offline_devices", return_value=host_a["devices"]), \
             mock.patch.object(probe, "pcie", lambda devs: None), \
             mock.patch.object(profiles, "runtime_home", self.home):
            recorded_fams = comfy_canary.record(self.home, renders, "commit-a")
            self.assertEqual(set(recorded_fams), set(comfy_canary.FAMILIES))
            fp_a = comfy_canary.load(self.home).get("host_fingerprint")
            self.assertTrue(fp_a)
            sweep_path = model_tasks.record_sweep_results(
                "base_image",
                [{"id": "klein", "model": "klein", "pass_rate": 1.0, "tested": 2, "gpu_seconds": 4.2, "peak_vram_mib": 10240}],
                root=ROOT,
                home=self.home,
            )
            sweep_rec = json.loads(Path(sweep_path).read_text(encoding="utf-8"))
            self.assertEqual(sweep_rec["host_fingerprint"], fp_a)
            self.assertEqual(sweep_rec["measured_on"], {"vendor": "nvidia", "type": "cuda", "vram_gib": 12, "arch": "sm_86", "shared_memory": False})
            self.assertNotIn("Generic GPU", json.dumps(sweep_rec["measured_on"]))

            # Same host A -> not stale.
            eval_same = comfy_canary.evaluate(self.home, renders)
            self.assertTrue(eval_same["ok"])
            self.assertNotIn("stale_host", eval_same)

        # Switch to Host B -> fingerprint changes, canary & doctor & tasks report staleness + measured_on preserved.
        with mock.patch.object(host_info, "inventory", return_value=host_b), \
             mock.patch.object(probe, "offline_devices", return_value=host_b["devices"]), \
             mock.patch.object(probe, "pcie", lambda devs: None):
            eval_diff = comfy_canary.evaluate(self.home, renders)
            self.assertFalse(eval_diff["ok"])
            self.assertTrue(eval_diff.get("stale_host"))
            self.assertEqual(eval_diff["recorded_host_fingerprint"], fp_a)
            self.assertNotEqual(eval_diff["current_host_fingerprint"], fp_a)

        _, doc_b, tasks_b = self._run_host_and_doctor(host_b)
        self.assertIn("stale_host", doc_b)
        stale_artifacts = {item["artifact"] for item in doc_b["stale_host"]}
        self.assertIn("data/artpipe/comfy/golden.json", stale_artifacts)
        self.assertIn("data/artpipe/models/tasks_2d.json", stale_artifacts)
        self.assertTrue(tasks_b["stale_overlay"])
        base_models = {m["id"]: m for m in tasks_b["tasks"]["base_image"]["models"]}
        self.assertEqual(base_models["klein"]["measured_on"], {"vendor": "nvidia", "type": "cuda", "vram_gib": 12, "arch": "sm_86", "shared_memory": False})

    def test_wave2_resolve_runtime_device_and_no_auto_decisions(self):
        import multiview

        # 1 GPU unset -> deterministic cuda:0
        self.assertEqual(host_info.resolve_runtime_device(None, cuda_count=1, configured=None), ("cuda:0", 0))
        # 2 GPUs unset -> refuses to auto-pick
        with self.assertRaisesRegex(RuntimeError, "gpu_device=cuda:0"):
            host_info.resolve_runtime_device(None, cuda_count=2, configured=None)
        # 2 GPUs configured cuda:1 -> binds cuda:1
        self.assertEqual(host_info.resolve_runtime_device("cuda", cuda_count=2, configured="cuda:1"), ("cuda:1", 1))
        # Missing ordinal -> explicit error
        with self.assertRaisesRegex(RuntimeError, "was not found"):
            host_info.resolve_runtime_device(None, cuda_count=2, configured="cuda:3")
        # CPU-only host: CUDA-required step raises explicit error; CPU-capable step runs on cpu
        with self.assertRaisesRegex(RuntimeError, "no CUDA device"):
            host_info.resolve_runtime_device("cuda", cuda_count=0, configured=None)
        self.assertEqual(
            host_info.resolve_runtime_device(None, cuda_count=0, configured=None, gpu_required=False),
            ("cpu", None),
        )
        self.assertEqual(
            host_info.resolve_runtime_device(None, cuda_count=1, configured="cpu", gpu_required=False),
            ("cpu", None),
        )
        with self.assertRaisesRegex(RuntimeError, "requires a CUDA GPU"):
            host_info.resolve_runtime_device("cpu", cuda_count=1, configured=None, gpu_required=True)
        # Configured gpu_device='auto' rejected
        with self.assertRaisesRegex(RuntimeError, "auto"):
            host_info.resolve_runtime_device(None, cuda_count=1, configured="auto")

        # multiview defaults to explicit 'model' offload and rejects 'auto'
        self.assertEqual(multiview.DEFAULTS["offload"], "model")
        with self.assertRaisesRegex(ValueError, "offload"):
            multiview.validate({"input": "x.png", "prompt": "box", "offload": "auto"})

    def test_wave2_no_silent_cuda_fallbacks_and_sm_capability_gate(self):
        import contextlib
        import ace_edit
        import audioqa
        import mvadapter_worker
        import qwen_env

        fake_torch = mock.MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.device_count.return_value = 1
        fake_torch.cuda.mem_get_info.return_value = (4096 * 2**20, 16384 * 2**20)

        import io
        import types
        fake_comfy = types.ModuleType("comfy")
        fake_cli = types.ModuleType("comfy.cli_args")
        fake_cli.args = types.SimpleNamespace(cpu=False)
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "comfy": fake_comfy, "comfy.cli_args": fake_cli}), \
             mock.patch("setup_settings.configured_gpu_device", return_value="cuda:0"), \
             mock.patch.object(mvadapter_worker, "reference_image", return_value=object()), \
             mock.patch.object(mvadapter_worker, "load_pipeline", return_value=mock.MagicMock()), \
             mock.patch("render_lock.render_lock", return_value=contextlib.nullcontext()), \
             mock.patch.object(ace_edit, "render_lock", return_value=contextlib.nullcontext()):
            with self.assertRaisesRegex(RuntimeError, "offload='block'"):
                mvadapter_worker.generate(
                    contextlib.ExitStack(),
                    {"offload": "model", "views": 4, "resolution": 768, "unload_idle": False},
                    Path("a.png"),
                    self.home,
                    self.home,
                    self.home,
                    Path("ckpt.safetensors"),
                )
            with mock.patch.object(sys, "stdin", io.StringIO('{"device":"cuda","weights":{"checkpoint":"fixture.safetensors"}}')), \
                 mock.patch.object(sys, "argv", ["ace_edit.py", str(self.home)]):
                with self.assertRaisesRegex(RuntimeError, "device='cpu'"):
                    ace_edit.main()

        fake_torch.cuda.mem_get_info.return_value = (1024 * 2**20, 8192 * 2**20)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
             mock.patch("setup_settings.configured_gpu_device", return_value="cuda:0"):
            with self.assertRaisesRegex(RuntimeError, "device='cpu'"):
                audioqa._resolve_cuda_target("cuda", 2.0)

        # qwen_env FlashAttention staging verifies target architecture and publishes min_sm=8.0
        self.assertEqual(qwen_env.KERNEL_SPEC["min_sm"], "8.0")
        with mock.patch.object(qwen_env, "_get"), \
             mock.patch.object(qwen_env, "_sha", return_value=qwen_env.ARCHIVE), \
             mock.patch.object(qwen_env.platform, "machine", return_value="arm64"):
            cache_sox = self.home / "data/artpipe/cache/qwen-tools" / qwen_env.SOX
            cache_sox.mkdir(parents=True, exist_ok=True)
            (cache_sox / "sox").write_bytes(b"bin")
            (cache_sox / "COPYING.sox").write_text("GPL")
            (cache_sox / "sox.sha256").write_text(qwen_env.ARCHIVE)
            dest = self.home / "qwen-dest"
            dest.mkdir()
            with self.assertRaisesRegex(ValueError, "--sox-only"):
                qwen_env._prepare(self.home, dest, flash=True)

    def test_wave2_dark_and_cool_skin_pose_edits_and_hand_outline(self):
        import numpy as np
        import pose_edits
        import refset_poseagree

        joints = {"l_sho": (24.0, 18.0), "l_elb": (24.0, 24.0), "l_wri": (24.0, 30.0)}
        # 1. Pale skin (236, 196, 176) with dark reddish-brown outline (60, 40, 40): outline must NOT be marked skin.
        pale_canvas = np.zeros((48, 48, 3), dtype=np.uint8)
        pale_canvas[14:34, 18:30] = (60, 40, 40)
        pale_canvas[16:32, 20:28] = (236, 196, 176)
        tone_pale = pose_edits._sample_limb_tone(pale_canvas, joints, (0, 0, 0))
        sk_pale = pose_edits.skin(pale_canvas, ref_rgb=tone_pale)
        self.assertTrue(bool(sk_pale[24, 24]))
        self.assertFalse(bool(sk_pale[15, 19]))

        # 2. Deep brown skin (88, 56, 40) with darker outline (20, 14, 12): interior skin IS segmented, outline excluded.
        dark_canvas = np.zeros((48, 48, 3), dtype=np.uint8)
        dark_canvas[14:34, 18:30] = (20, 14, 12)
        dark_canvas[16:32, 20:28] = (88, 56, 40)
        tone_dark = pose_edits._sample_limb_tone(dark_canvas, joints, (0, 0, 0))
        self.assertIsNotNone(tone_dark)
        sk_dark = pose_edits.skin(dark_canvas, ref_rgb=tone_dark)
        self.assertTrue(bool(sk_dark[24, 24]))
        self.assertFalse(bool(sk_dark[15, 19]))

        # 3. refset_poseagree.hand_outline detects dark drawn outline on deep brown skin vs unoutlined deep brown hand.
        region = np.zeros((80, 80), dtype=bool)
        region[12:68, 16:64] = True
        outlined = np.full((80, 80, 3), (240, 240, 240), dtype=np.uint8)
        outlined[20:60, 24:56] = (16, 12, 10)
        outlined[23:57, 27:53] = (96, 62, 44)
        self.assertGreater(refset_poseagree.hand_outline(outlined, region), 0.35)

        unoutlined = np.full((80, 80, 3), (240, 240, 240), dtype=np.uint8)
        unoutlined[20:60, 24:56] = (96, 62, 44)
        self.assertLess(refset_poseagree.hand_outline(unoutlined, region), 0.15)

    def test_wave2_capability_manifests_measured_on_and_production_clean(self):
        plugins, errors = registry.discover()
        self.assertEqual(errors, {})
        labeled = 0
        for kind, spec in plugins.items():
            res = spec["resources"]
            if "untested" in spec:      # its figures are estimates: no machine to name yet
                continue
            if (res.get("vram_mib") or 0) > 0 or res.get("seconds") is not None or res.get("ram_mib") is not None:
                self.assertTrue(host_info.device_classes(res.get("measured_on")), f"{kind} missing resources.measured_on: {res}")
                self.assertEqual(host_info.device_classes(res["measured_on"]),
                                 res["measured_on"] if isinstance(res["measured_on"], list) else [res["measured_on"]])
                labeled += 1
        self.assertGreaterEqual(labeled, 50)

        banned = ('Path.home() / "aigen-dev"',)
        prod_paths = [
            ROOT / "AGENTS.md",
            ROOT / "art",
            ROOT / "art.py",
            ROOT / "comfyui.lock.json",
            *sorted((ROOT / "docs/artpipe").rglob("*.md")),
            *sorted((ROOT / "tools/artpipe").rglob("*.py")),
            *sorted((ROOT / "tools/artpipe").rglob("*.json")),
            *sorted((ROOT / "workflows/artpipe").rglob("*.json")),
        ]
        for path in prod_paths:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            for token in banned:
                self.assertNotIn(token, text, f"Found {token!r} in shipped file {path.relative_to(ROOT)}")


class OfflineProbeContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)

    def test_runtime_uses_checkout_and_runtime_home_separately(self):
        checkout = self.home / "checkout"
        home = self.home / "runtime"
        with (mock.patch.object(probe, "code_root", checkout), mock.patch.object(probe, "runtime_home", home)):
            target = home / "comfyui/main.py"
            self.assertEqual(probe.runtime_info(), {
                "code_root": str(checkout), "runtime_home": str(home), "comfyui_installed": False,
            })
            target.parent.mkdir(parents=True)
            target.touch()
            self.assertTrue(probe.runtime_info()["comfyui_installed"])

    def test_nvidia_command_reports_all_cards_and_handles_unavailable_cli(self):
        import subprocess

        with (mock.patch.object(probe.shutil, "which", return_value=None) as which,
              mock.patch.object(probe.subprocess, "check_output") as execute):
            self.assertEqual(probe.nvidia(), [])
            which.assert_called_once_with("nvidia-smi")
            execute.assert_not_called()
            which.return_value = "fixture-smi"
            execute.return_value = "0, GPU-a, NVIDIA Fixture, Wide, 12288, 8192, 8.6, 570.1\n1, GPU-b, NVIDIA Jetson Fixture, 8192, 4096, 8.7, 571.2\n"
            self.assertEqual(probe.nvidia(), [
                {"id": "cuda:0", "uuid": "GPU-a", "name": "NVIDIA Fixture, Wide", "type": "cuda", "vendor": "NVIDIA",
                 "vram_mib": 12288, "free_mib": 8192, "compute_capability": "8.6", "driver": "570.1",
                 "shared_memory": False},
                {"id": "cuda:1", "uuid": "GPU-b", "name": "NVIDIA Jetson Fixture", "type": "cuda", "vendor": "NVIDIA",
                 "vram_mib": 8192, "free_mib": 4096, "compute_capability": "8.7", "driver": "571.2",
                 "shared_memory": True},
            ])
            execute.assert_called_once_with([
                "fixture-smi", "--query-gpu=index,uuid,name,memory.total,memory.free,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ], text=True, stderr=subprocess.DEVNULL, timeout=8)
            execute.return_value = "invalid, not a memory size"
            self.assertEqual(probe.nvidia(), [])

    def test_pcie_matches_models_with_commas_and_leaves_ambiguous_names_alone(self):
        devices = [{"name": "AMD fixture"}, {"name": "NVIDIA Fixture, Wide adapter"}, {"name": "NVIDIA Duplicate"}]
        output = "NVIDIA Fixture, Wide, 3, 8, 4, 16\nNVIDIA Duplicate, 3, 4, 4, 16\nNVIDIA Duplicate, 2, 4, 3, 8\n"
        with (mock.patch.object(probe.shutil, "which", return_value="fixture-smi") as which,
              mock.patch.object(probe.subprocess, "check_output", return_value=output)):
            probe.pcie(devices[:1])
            which.assert_not_called()
            probe.pcie(devices)
        which.assert_called_once_with("nvidia-smi")
        self.assertEqual(devices, [
            {"name": "AMD fixture"},
            {"name": "NVIDIA Fixture, Wide adapter", "pcie": {"gen": 3, "lanes": 8, "max_gen": 4, "max_lanes": 16}},
            {"name": "NVIDIA Duplicate"},
        ])

    def add_pci(self, address, vendor, **memory):
        folder = self.home / address
        folder.mkdir()
        (folder / "class").write_text("0x030000\n")
        (folder / "vendor").write_text(vendor + "\n")
        for key, mib in memory.items():
            (folder / ("mem_info_" + key)).write_text(str(mib * 1048576))

    def test_sysfs_distinguishes_carveout_memory_from_discrete_and_integrated_cards(self):
        self.add_pci("0000:06:00.0", "0x1002", vram_total=1024, vram_used=384, gtt_total=2500, gtt_used=500)
        self.add_pci("0000:07:00.0", "0x1002", vram_total=4096, vram_used=4160, gtt_total=12000)
        self.add_pci("0000:08:00.0", "0x8086")
        self.add_pci("0000:09:00.0", "0x8086", vram_total=4096)
        self.add_pci("0000:0a:00.0", "0x10de", vram_total=10240)
        self.add_pci("0000:0b:00.0", "0x9999", vram_used=1024)
        self.add_pci("0000:0c:00.0", "0x1002", gtt_total=3072)
        self.add_pci("0000:0d:00.0", "0x1002", vram_total=2048, gtt_total=4096)
        self.assertEqual(probe.pci_gpus.__defaults__, (Path("/sys/bus/pci/devices"),))
        expected = [
            ("rocm:0", "AMD APU (0000:06:00.0)", "rocm", "AMD", 2500, 2000, True),
            ("rocm:1", "AMD GPU (0000:07:00.0)", "rocm", "AMD", 4096, 0, False),
            ("xpu:0", "Intel GPU (0000:08:00.0)", "xpu", "Intel", None, None, True),
            ("xpu:1", "Intel GPU (0000:09:00.0)", "xpu", "Intel", 4096, None, False),
            ("cuda:0", "NVIDIA GPU (0000:0a:00.0)", "cuda", "NVIDIA", 10240, None, False),
            ("pci:0", "0x9999 GPU (0000:0b:00.0)", "pci", "0x9999", None, None, False),
            ("rocm:2", "AMD APU (0000:0c:00.0)", "rocm", "AMD", 3072, None, True),
            ("rocm:3", "AMD GPU (0000:0d:00.0)", "rocm", "AMD", 2048, None, False),
        ]
        devices = probe.pci_gpus(self.home)
        fields = ("id", "name", "type", "vendor", "vram_mib", "free_mib", "shared_memory")
        self.assertEqual([tuple(row[field] for field in fields) for row in devices], expected)
        self.assertEqual((devices[0]["carveout_vram_mib"], devices[0]["gtt_mib"]), (1024, 2500))
        self.assertNotIn("carveout_vram_mib", devices[6])
        self.assertEqual(probe.pci_gpus(self.home, skip_nvidia=True), [d for d in devices if d["vendor"] != "NVIDIA"])

    def test_offline_order_and_apple_report_use_physical_ram_when_available(self):
        with (mock.patch.object(probe, "nvidia", return_value=[{"id": "cuda"}]) as nvidia,
              mock.patch.object(probe, "pci_gpus", return_value=[{"id": "rocm"}]) as pci,
              mock.patch.object(probe, "apple_silicon", return_value=[{"id": "mps"}]) as apple):
            self.assertEqual(probe.offline_devices(7680, self.home), [{"id": "cuda"}])
            pci.assert_not_called()
            apple.assert_not_called()
            nvidia.return_value = []
            self.assertEqual(probe.offline_devices(7680, self.home), [{"id": "rocm"}])
            pci.assert_called_once_with(pci=self.home)
            self.assertFalse(apple.called)
            pci.return_value = []
            self.assertEqual(probe.offline_devices(7680, self.home), [{"id": "mps"}])
            apple.assert_called_once_with(ram_mib=7680)

        with (mock.patch.object(probe.sys, "platform", "darwin"),
              mock.patch.object(probe.platform, "machine", return_value="x86_64") as machine,
              mock.patch.object(host_info, "_physical_ram_mib", side_effect=[16384, 4096]) as ram):
            self.assertEqual(probe.apple_silicon(), [])
            machine.return_value = "ARM64"
            self.assertEqual(probe.apple_silicon(), [{
                "id": "mps:0", "name": "Apple Silicon Unified Memory (MPS)", "type": "mps", "vendor": "Apple",
                "vram_mib": 16384, "free_mib": 4096, "shared_memory": True,
            }])
            self.assertEqual(ram.call_args_list, [mock.call(False), mock.call(True)])

    def test_live_cuda_merge_matches_by_name_then_ordinal_while_preserving_reported_facts(self):
        cards = [
            {"name": "NVIDIA First", "compute_capability": "8.5", "driver": "same-driver"},
            {"name": "NVIDIA Second", "compute_capability": "9.0", "driver": "other-driver"},
        ]
        devices = [
            {"name": "NVIDIA Second (live)", "type": "CUDA"},
            {"name": "Second renamed", "type": "cuda", "driver": "reported"},
            {"name": "Unmatched", "type": "cuda"},
            {"name": "MPS adapter", "type": "mps"},
        ]
        with mock.patch.object(probe, "nvidia", return_value=cards) as query:
            probe._merge_nvidia_facts([{"type": "cuda", "compute_capability": "8.0", "driver": "present"}])
            query.assert_not_called()
            probe._merge_nvidia_facts(devices)
            query.assert_called_once_with()
            query.return_value = []
            missing = {"type": "cuda"}
            probe._merge_nvidia_facts([missing])
            self.assertEqual(missing, {"type": "cuda"})
        self.assertEqual(devices, [
            {"name": "NVIDIA Second (live)", "type": "CUDA", "compute_capability": "9.0",
             "driver": "other-driver", "vendor": "NVIDIA"},
            {"name": "Second renamed", "type": "cuda", "compute_capability": "9.0",
             "driver": "reported", "vendor": "NVIDIA"},
            {"name": "Unmatched", "type": "cuda"},
            {"name": "MPS adapter", "type": "mps"},
        ])

    def test_live_cuda_merge_fills_explicitly_unreported_driver_and_capability(self):
        device = {"type": "cuda", "name": "NVIDIA Fixture", "compute_capability": None, "driver": ""}
        facts = {"name": "NVIDIA Fixture", "compute_capability": "8.6", "driver": "fixture-driver"}
        with mock.patch.object(probe, "nvidia", return_value=[facts]):
            probe._merge_nvidia_facts([device])
        self.assertEqual((device["compute_capability"], device["driver"]), ("8.6", "fixture-driver"))

    def test_enrich_adds_offline_devices_when_live_inventory_is_empty(self):
        info = {"devices": [], "ram_mib": 12288}
        device = {"type": "cuda", "id": "cuda:0"}
        with (mock.patch.object(probe, "offline_devices", return_value=[device]) as discover,
              mock.patch.object(probe, "pcie") as pcie,
              mock.patch.object(host_info, "annotate_devices", return_value=[device]),
              mock.patch.object(host_info, "resolve_device", return_value={"device": device}),
              mock.patch.object(host_info, "support_facts", return_value={}),
              mock.patch.object(host_info, "host_fingerprint", return_value="fixture"),
              mock.patch.object(setup_settings, "configured_gpu_device", return_value=None)):
            self.assertEqual(probe.enrich_hardware(self.home, info)["target_device"], "cuda:0")
        discover.assert_called_once_with(ram_mib=12288)
        pcie.assert_called_once_with([device])

    def test_enrich_defaults_and_report_preserve_device_resolution_and_lock_order(self):
        from contextlib import contextmanager

        device = {"id": "cuda:2", "type": "cuda", "name": "NVIDIA fixture"}
        info = {"devices": [device.copy()], "os": None, "arch": None}
        result = {"ok": True, "device": device, "configured": "cuda:2"}
        test_result = {"allocation_mib": 6}
        events = []

        @contextmanager
        def lock():
            events.append("lock")
            yield
            events.append("unlock")

        def test_memory(mib, device_index):
            self.assertEqual((mib, device_index), (6, 2))
            events.append("test")
            return test_result

        with (mock.patch.object(probe, "_merge_nvidia_facts") as merge, mock.patch.object(probe, "pcie"),
              mock.patch.object(host_info, "annotate_devices", return_value=[device]) as annotate,
              mock.patch.object(host_info, "resolve_device", return_value=result) as resolve,
              mock.patch.object(setup_settings, "configured_gpu_device", return_value="cuda:2"),
              mock.patch.object(host_info, "host_fingerprint", return_value="fixture") as fingerprint,
              mock.patch.object(host_info, "support_facts", return_value={}),
              mock.patch.object(host_info, "budget", return_value=["warning"]),
              mock.patch.object(probe, "runtime_info", return_value={"runtime_home": "fixture"}),
              mock.patch.object(probe, "test_memory", side_effect=test_memory)):
            enrich = probe.enrich_hardware(self.home, info)
            merge.assert_called_once_with([device])
            annotate.assert_called_once_with([device], os_name="linux", arch="x86_64")
            resolve.assert_called_once_with([device], "cuda:2", os_name="linux", arch="x86_64")
            fingerprint.assert_called_once_with(info, device=device)
            self.assertEqual((enrich["configured_device"], enrich["target_device"]), ("cuda:2", "cuda:2"))
            report = probe.host_report(self.home, enrich, {}, comfyui=True, cuda_mib=6, lock_fn=lock)
            self.assertEqual(events, ["lock", "test", "unlock"])
            self.assertEqual({k: report[k] for k in ("runtime_home", "ok", "comfyui", "warnings", "cuda_test")}, {
                "runtime_home": "fixture", "ok": True, "comfyui": True, "warnings": ["warning"],
                "cuda_test": test_result,
            })
            error = {"ok": False, "code": "pick_device", "error": "Choose a device",
                     "available_devices": ["cuda:2"], "fix_cmd": "art setup"}
            enrich["device_resolution"] = error
            report = probe.host_report(self.home, enrich, {})
            self.assertNotIn("device_resolution", report)
            self.assertEqual(report["device_error"], {k: error[k] for k in ("code", "error", "available_devices", "fix_cmd")})
            with self.assertRaisesRegex(ValueError, r"Choose a device \(art setup\)"):
                probe.host_report(self.home, enrich, {}, cuda_mib=6, lock_fn=lock)
        self.assertEqual(events, ["lock", "test", "unlock"])


class CudaSmokeProbeContractTests(unittest.TestCase):
    def driver(self, free, total, *, mismatch=False, fail_init=0):
        from types import SimpleNamespace

        fake = mock.Mock()
        device_index = 8
        ptr = 0x40000000

        def device_get(dest, index):
            self.assertEqual(index, device_index)
            dest._obj.value = 42
            return 0

        def context_retain(dest, device):
            self.assertEqual(device.value, 42)
            dest._obj.value = 9
            return 0

        def memory_info(dst_free, dst_total):
            dst_free._obj.value = free * 1048576
            dst_total._obj.value = total * 1048576
            return 0

        def malloc(dest, size):
            self.assertEqual(size.value % 1048576, 0)
            dest._obj.value = ptr
            return 0

        def copy_bytes(dest, source, length):
            self.assertEqual(length.value, 64)
            self.assertGreaterEqual(source.value, ptr)
            dest.raw = bytes([0 if mismatch else 165]) * 64
            return 0

        fake.cuInit.return_value = fail_init
        fake.cuDeviceGet.side_effect = device_get
        fake.cuDevicePrimaryCtxRetain.side_effect = context_retain
        fake.cuMemGetInfo_v2.side_effect = memory_info
        fake.cuMemAlloc_v2.side_effect = malloc
        fake.cuMemcpyDtoH_v2.side_effect = copy_bytes
        for name in ("cuCtxSetCurrent", "cuMemsetD8_v2", "cuMemFree_v2", "cuDevicePrimaryCtxRelease_v2"):
            getattr(fake, name).return_value = 0
        return SimpleNamespace(driver=fake, index=device_index, ptr=ptr)

    def test_cuda_smoke_reads_three_ranges_and_releases_resources_at_valid_boundaries(self):
        for size, free in ((1, 513), (1024, 4096)):
            with self.subTest(size=size):
                sample = self.driver(free, 8192)
                driver = sample.driver
                with (mock.patch.object(probe.sys, "platform", "win32"),
                      mock.patch.object(probe.ct, "WinDLL", create=True, return_value=driver) as load,
                      mock.patch.dict(os.environ)):
                    result = probe.test_memory(size, sample.index)
                    self.assertEqual(os.environ["CUDA_CACHE_DISABLE"], "1")
                load.assert_called_once_with("nvcuda.dll")
                driver.cuInit.assert_called_once_with(0)
                driver.cuDeviceGet.assert_called_once()
                self.assertEqual(driver.cuCtxSetCurrent.call_args.args[0].value, 9)
                size_bytes = size * 1048576
                self.assertEqual([arg.value for arg in driver.cuMemsetD8_v2.call_args.args], [sample.ptr, 165, size_bytes])
                self.assertEqual([args.args[1].value - sample.ptr for args in driver.cuMemcpyDtoH_v2.call_args_list],
                                 [0, size_bytes // 2, size_bytes - 64])
                self.assertEqual(result, {"device": sample.index, "allocation_mib": size, "free_before_mib": free,
                                          "total_mib": 8192, "samples_verified": 3})
                self.assertEqual([call[0] for call in driver.method_calls][-2:],
                                 ["cuMemFree_v2", "cuDevicePrimaryCtxRelease_v2"])
                self.assertEqual(driver.cuMemFree_v2.call_args.args[0].value, sample.ptr)
                self.assertEqual(driver.cuDevicePrimaryCtxRelease_v2.call_args.args[0].value, 42)

        sample = self.driver(520, 8192)
        with (mock.patch.object(probe.ct, "CDLL", return_value=sample.driver),
              mock.patch.object(probe.sys, "platform", "linux"),
              mock.patch.dict(os.environ)):
            sample.driver.cuDeviceGet.side_effect = lambda dest, idx: 0 if idx == 0 else 1
            sample.driver.cuDevicePrimaryCtxRetain.side_effect = lambda dest, device: 0
            self.assertEqual(probe.test_memory(1, 0)["device"], 0)

    def test_cuda_smoke_rejects_invalid_amounts_before_loading_and_reports_driver_errors(self):
        with mock.patch.object(probe.ct, "CDLL") as load:
            for size in (True, 0, 1025, 1.0):
                with self.subTest(size=size), self.assertRaisesRegex(ValueError, r"Use 1\.\.1024 MiB"):
                    probe.test_memory(size)
            for device in (True, -1, 1.0):
                with self.subTest(device=device), self.assertRaisesRegex(ValueError, "non-negative integer"):
                    probe.test_memory(1, device)
            load.assert_not_called()

        for size, free, mismatch, fail_init, expected in [
            (1024, 4095, False, 0, "Insufficient free GPU memory"),
            (1, 512, False, 0, "Insufficient free GPU memory"),
            (1, 600, True, 0, "CUDA memory readback mismatch"),
            (1, 600, False, 7, "CUDA cuInit returned 7"),
        ]:
            with self.subTest(size=size, free=free, mismatch=mismatch, fail_init=fail_init):
                sample = self.driver(free, 8192, mismatch=mismatch, fail_init=fail_init)
                driver = sample.driver
                with (mock.patch.object(probe.ct, "CDLL", return_value=driver) as load,
                      mock.patch.object(probe.sys, "platform", "linux"), mock.patch.dict(os.environ)):
                    with self.assertRaisesRegex((ValueError, RuntimeError), expected):
                        probe.test_memory(size, sample.index)
                load.assert_called_once_with("libcuda.so.1")
                self.assertEqual(driver.cuMemFree_v2.call_count, int(mismatch))
                self.assertEqual(driver.cuDevicePrimaryCtxRelease_v2.call_count, int(not fail_init))


if __name__ == "__main__":
    unittest.main()

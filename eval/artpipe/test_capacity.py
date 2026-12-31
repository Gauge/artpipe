"""Offline stubbed unit tests for CPU thread budgeting, Blender discovery and placement costs.

Run with:
  PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/data/artpipe/tmp" PYTHONPATH=tools/artpipe \
    comfyui/.venv/bin/python -B -m unittest discover -s eval/artpipe -p test_capacity.py
"""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import capacity
import main
import model_profiles as profiles
import sound
import spatial


class CapacityHelperTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)

    def test_available_cpus_prefers_affinity_then_fallbacks(self):
        with (
            mock.patch.object(os, "sched_getaffinity", return_value={0, 2, 4}, create=True),
            mock.patch.object(os, "cpu_count", return_value=16),
        ):
            self.assertEqual(capacity.available_cpus(), 3)

        with (
            mock.patch.object(os, "sched_getaffinity", side_effect=OSError("unsupported"), create=True),
            mock.patch.object(os, "process_cpu_count", None, create=True),
            mock.patch.object(os, "cpu_count", return_value=6),
        ):
            self.assertEqual(capacity.available_cpus(), 6)

        with (
            mock.patch.object(os, "sched_getaffinity", side_effect=OSError("unsupported"), create=True),
            mock.patch.object(os, "process_cpu_count", None, create=True),
            mock.patch.object(os, "cpu_count", return_value=None),
        ):
            self.assertEqual(capacity.available_cpus(), 1)

    def test_threads_default_and_override_capping(self):
        with mock.patch.object(capacity, "available_cpus", return_value=6):
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ARTPIPE_THREADS", None)
                self.assertEqual(capacity.threads(12), 6)
                self.assertEqual(capacity.threads(4), 4)
                self.assertEqual(capacity.threads(8), 6)

            with mock.patch.dict(os.environ, {"ARTPIPE_THREADS": "  "}, clear=False):
                self.assertEqual(capacity.threads(12), 6)

            with mock.patch.dict(os.environ, {"ARTPIPE_THREADS": "2"}, clear=False):
                self.assertEqual(capacity.threads(12), 2)
                self.assertEqual(capacity.threads(4), 2)

            with mock.patch.dict(os.environ, {"ARTPIPE_THREADS": "16"}, clear=False):
                self.assertEqual(capacity.threads(4), 6)

    def test_threads_rejects_invalid_inputs(self):
        for bad_default in (0, -2, True, False, 4.0, "4"):
            with self.assertRaises(ValueError):
                capacity.threads(bad_default)

        with mock.patch.object(capacity, "available_cpus", return_value=8):
            for bad_env in ("0", "-1", "2.5", "abc", "1_0", "++4"):
                with mock.patch.dict(os.environ, {"ARTPIPE_THREADS": bad_env}, clear=False):
                    with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_env!r}"):
                        capacity.threads(4)

    def test_blender_override_precedence_and_validation(self):
        fake_bin = self.tmp / "custom-blender"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

        non_exec = self.tmp / "not-executable"
        non_exec.write_text("plain text\n", encoding="utf-8")
        non_exec.chmod(0o644)

        with mock.patch("capacity.shutil.which", side_effect=lambda name: f"/usr/bin/{name}"):
            with mock.patch.dict(os.environ, {"ARTPIPE_BLENDER": str(fake_bin)}, clear=False):
                self.assertEqual(capacity.blender_command(), [str(fake_bin)])
                self.assertTrue(capacity.blender_available())

            # Invalid overrides must fail loud and never silently fall back to PATH
            for bad in (str(self.tmp / "missing-blender"), str(self.tmp)):
                with mock.patch.dict(os.environ, {"ARTPIPE_BLENDER": bad}, clear=False):
                    with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad}"):
                        capacity.blender_command()
                    self.assertFalse(capacity.blender_available())

            # Non-executable file check (mock os.access so test is portable across FUSE/NTFS mounts)
            with (
                mock.patch.dict(os.environ, {"ARTPIPE_BLENDER": str(non_exec)}, clear=False),
                mock.patch.object(capacity.os, "access", return_value=False),
            ):
                with self.assertRaises(ValueError):
                    capacity.blender_command()
                self.assertFalse(capacity.blender_available())

    def test_blender_path_flatpak_and_missing(self):
        with mock.patch.dict(os.environ, {"ARTPIPE_BLENDER": ""}, clear=False):
            with mock.patch("capacity.shutil.which", side_effect=lambda n: "/usr/bin/blender" if n == "blender" else None):
                self.assertEqual(capacity.blender_command(), ["/usr/bin/blender"])
                self.assertTrue(capacity.blender_available())

            with mock.patch("capacity.shutil.which", side_effect=lambda n: "/usr/bin/flatpak" if n == "flatpak" else None):
                cmd = capacity.blender_command(env={"OCIO": "/p/sprite.ocio"}, root=Path("/proj"))
                self.assertEqual(
                    cmd,
                    [
                        "/usr/bin/flatpak",
                        "run",
                        "--unshare=network",
                        "--filesystem=/proj",
                        "--env=OCIO=/p/sprite.ocio",
                        "org.blender.Blender",
                    ],
                )
                self.assertTrue(capacity.blender_available())

            with mock.patch("capacity.shutil.which", return_value=None):
                self.assertFalse(capacity.blender_available())
                with self.assertRaises(RuntimeError):
                    capacity.blender_command()


def cost_row(workload, **fields):
    """One priced placement: a single method and the workload it was measured for."""
    return {"method": "default", "vram_mib": 4096, "ram_mib": None, "slowdown": 1, "estimated": True,
            "source": "test", "hardware": "test", "workload": workload, **fields}


class CostScopeTests(unittest.TestCase):
    """A cost row prices exactly one placement: its method and every workload field must agree."""

    def test_a_repair_is_priced_only_with_an_explicit_canvas(self):
        rows = [cost_row({"batch": 1, "width": 512, "height": 512})]
        profile = {"family": "sdxl"}
        sized = capacity._cost({"kind": "img2img", "offload": "default", "width": 512, "height": 512},
                               profile, rows)
        self.assertEqual(sized["vram_mib"], 4096)
        # The repair source decides the canvas, so an unsized repair has no comparable price.
        self.assertIsNone(capacity._cost({"kind": "img2img", "offload": "default"}, profile, rows)["vram_mib"])

    def test_a_draw_kind_is_priced_on_its_own_default_canvas(self):
        profile = {"family": "sdxl"}
        job = {"kind": "background", "offload": "default"}
        native = capacity._cost(job, profile, [cost_row({"batch": 1, "width": 1536, "height": 864})])
        self.assertEqual(native["vram_mib"], 4096)
        square = capacity._cost(job, profile, [cost_row({"batch": 1, "width": 1024, "height": 1024})])
        self.assertIsNone(square["vram_mib"])

    def test_a_pose_is_priced_on_the_portrait_canvas(self):
        profile = {"family": "sdxl"}
        job = {"kind": "pose", "offload": "default"}
        portrait = capacity._cost(job, profile, [cost_row({"batch": 1, "width": 832, "height": 1216})])
        self.assertEqual(portrait["vram_mib"], 4096)
        wider = capacity._cost(job, profile, [cost_row({"batch": 1, "width": 833, "height": 1216})])
        self.assertIsNone(wider["vram_mib"])

    def test_another_step_count_keeps_the_memory_as_an_estimate(self):
        for family, steps in (("anime", 32), ("sdxl", 28)):
            with self.subTest(family=family):
                job = {"kind": "prop", "offload": "default"}
                profile = {"family": family}
                matched = capacity._cost(job, profile, [cost_row({"batch": 1, "steps": steps})])
                self.assertEqual(matched["vram_mib"], 4096)
                over = capacity._cost(job, profile, [{**cost_row({"batch": 1, "steps": steps + 1}), "seconds": 9}])
                self.assertEqual((over["vram_mib"], over["estimated"]), (4096, True))
                self.assertNotIn("seconds", over)


class EstimateReportTests(unittest.TestCase):
    """Budgets and warnings carry the measured figures, and never invent one."""

    def test_disk_need_raises_the_minimum_and_never_lowers_it(self):
        step = main.validate({"goal": "prop", "prompt": "A cup"})["steps"][0]

        def budgeted(disk_mib):
            costs = [{"method": "default", "vram_mib": 8000, "ram_mib": None, "disk_mib": disk_mib,
                      "slowdown": 1, "estimated": True, "workload": {"batch": 1}}]
            chosen = {"klein": {"family": "klein", "budget": {"min_disk_mib": 4}}}
            with mock.patch.object(profiles, "facts",
                                   return_value={"weights_mib": 9574, "installed": True, "costs": costs}):
                (_, budget), = capacity.selections([step], {}, chosen)
            return budget

        self.assertEqual(budgeted(100), {"min_vram_mib": 8000, "min_disk_mib": 100})
        self.assertEqual(budgeted(2), {"min_vram_mib": 8000, "min_disk_mib": 4})

    def test_a_placement_with_no_estimate_is_reported(self):
        self.assertEqual(capacity.assess({}, [({"id": "a", "model": "unpriced", "method": "default"}, {})]),
                         ["a unpriced (default): no matching memory estimate"])
        self.assertEqual(capacity.assess({}, [({"id": "a", "model": "krea2", "method": "encoder_cpu"}, {})],
                                         measured_peaks={"a": 12805}),
                         [])


class FitOptionTests(unittest.TestCase):
    """Non-fitting diagnostics name the shortfall and offer only real alternatives."""

    CARD = {"ram_available_mib": 60000,
            "device_resolution": {"ok": True, "configured": None,
                                   "device": {"id": "cuda:0", "name": "Test GPU", "type": "cuda",
                                              "vram_mib": 8192, "free_mib": 8192}}}

    def issues(self, host, row, selected):
        """The catalog is one unrelated family plus a smaller same-family variant named `tiny`."""
        tiny = {"family": "klein", "files": {}, "precision": {"denoiser": "q4_0"},
                "costs": [{"method": "default", "vram_mib": 512, "ram_mib": 2048}]}

        def facts(name, profile, locks, invalid=()):
            return {"weights_mib": 512, "installed": True, "costs": profile.get("costs", [])}

        def metadata(name):
            return tiny if name == "tiny" else {"family": "unrelated", "files": {}, "costs": []}

        with (mock.patch.object(profiles, "facts", side_effect=facts),
              mock.patch.object(profiles, "metadata", side_effect=metadata),
              mock.patch.object(profiles, "_profile_names", return_value=["tiny"])):
            return capacity.fit_options(host, [(row, {})], {}, selected=selected)

    def test_a_device_failure_reports_its_own_code(self):
        row = {"id": "s1", "model": "big", "method": "default", "vram_mib": 4096}
        selected = {"big": {"family": "klein"}}
        (issue,) = self.issues({"device_resolution": {"ok": False, "code": "gpu_device_missing",
                                                      "error": "no accelerator found",
                                                      "fix_cmd": "./art setup"}}, row, selected)
        self.assertEqual(issue["reason"], "gpu_device_missing")
        self.assertEqual(issue["error"], "no accelerator found")
        self.assertEqual(issue["fix_cmd"], "./art setup")
        (bare,) = self.issues({"device_resolution": {"ok": False}}, row, selected)
        self.assertEqual(bare["reason"], "device_config_error")

    def test_a_need_equal_to_the_card_is_not_a_shortfall(self):
        selected = {"big": {"family": "klein"}}
        fits = {"id": "s1", "model": "big", "method": "default", "vram_mib": 8192}
        self.assertEqual(self.issues(self.CARD, fits, selected), [])
        (issue,) = self.issues(self.CARD, dict(fits, vram_mib=8193), selected)
        self.assertEqual(issue["reason"], "insufficient_vram")

    def test_a_smaller_variant_reports_the_precision_that_shrank_it(self):
        row = {"id": "s1", "model": "big", "method": "default", "vram_mib": 16384}
        (issue,) = self.issues(self.CARD, row, {"big": {"family": "klein"}})
        (variant,) = issue["options"]["smaller_variants"]
        self.assertEqual(variant["variant"], "tiny")
        self.assertEqual(variant["precision"], {"denoiser": "q4_0"})

    def test_cpu_stays_an_option_when_the_host_has_no_gpu(self):
        host = {"device_resolution": {"ok": True, "configured": None, "device": None}}
        selected = {"big": {"family": "klein", "costs": [
            {"method": "cpu", "vram_mib": 20000, "ram_mib": 30000, "slowdown": 4, "estimated": True},
            {"method": "lowvram", "vram_mib": 100, "ram_mib": None, "slowdown": 2, "estimated": True}]}}
        row = {"id": "s1", "model": "big", "method": "default", "vram_mib": 4096}
        (issue,) = self.issues(host, row, selected)
        self.assertEqual(issue["reason"], "no_gpu")
        self.assertEqual(issue["options"]["offload"],
                         [{"method": "cpu", "vram_mib": 20000, "ram_mib": 30000, "slowdown": 4}])


class DownstreamIntegrationStubTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)

    def test_spatial_run_blender_uses_artpipe_blender(self):
        fake_bin = self.tmp / "blender-override"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)
        dest = self.tmp / "run_dest"
        dest.mkdir()
        seen = {}

        def fake_run(cmd, **kwargs):
            seen["cmd"] = cmd
            seen["env"] = kwargs["env"]
            return types.SimpleNamespace(returncode=0)

        with (
            mock.patch.dict(os.environ, {"ARTPIPE_BLENDER": str(fake_bin)}, clear=False),
            mock.patch.object(spatial, "ROOT", self.tmp),
            mock.patch.object(spatial.subprocess, "run", side_effect=fake_run),
        ):
            spatial.run_blender(dest, "dirsprite_scene.py")

        self.assertEqual(seen["cmd"][0], str(fake_bin))
        self.assertIn("-b", seen["cmd"])
        self.assertTrue(seen["cmd"][-1] == str(dest))
        # A Flatpak subprocess also needs access to its disposable runtime.
        home = self.tmp / "runtime"
        with (mock.patch.object(spatial, "runtime_home", home),
              mock.patch.object(capacity, "blender_command", return_value=["flatpak", "run", "org.blender.Blender"]),
              mock.patch.object(spatial.subprocess, "run", side_effect=fake_run)):
            spatial.run_blender(dest, "dirsprite_scene.py")
        self.assertEqual(seen["cmd"][2:4], [f"--filesystem={home}", "org.blender.Blender"])
        self.assertTrue(Path(seen["env"]["XDG_CACHE_HOME"]).is_relative_to(home))

    def test_kokoro_dialogue_uses_capacity_threads_4(self):
        dest = self.tmp / "kokoro_dest"
        dest.mkdir()
        captured_opts = []

        class FakeSessionOptions:
            def __init__(self):
                self.intra_op_num_threads = None

        class FakeInferenceSession:
            def __init__(self, _model_path, sess_options=None, providers=None):
                captured_opts.append(sess_options.intra_op_num_threads)

            def run(self, _outputs, _inputs):
                return [np.zeros((1, 128), dtype=np.float32)]

        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.disable_telemetry_events = lambda: None
        fake_ort.SessionOptions = FakeSessionOptions
        fake_ort.InferenceSession = FakeInferenceSession

        orig_read_text = Path.read_text

        def fake_read_text(path_obj, *args, **kwargs):
            if path_obj.name == "tokenizer.json":
                return json.dumps({"model": {"vocab": {"h": 1, "i": 2}}})
            return orig_read_text(path_obj, *args, **kwargs)

        with (
            mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}),
            mock.patch.object(capacity, "available_cpus", return_value=2),
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(Path, "read_text", fake_read_text),
            mock.patch.object(np, "fromfile", return_value=np.zeros(10 * 256, dtype=np.float32)),
            mock.patch.object(sound, "_phonemes", return_value="hi"),
            mock.patch.object(sound, "_decode", return_value=np.zeros((64, 1), dtype=np.float32)),
        ):
            os.environ.pop("ARTPIPE_THREADS", None)
            sound._dialogue({"text": "Hi.", "voice": "af_heart"}, dest)

        self.assertEqual(captured_opts, [2])

    def test_decode_and_export_short_loop(self):
        samples = np.sin(np.arange(144) / 4).astype("<f4")
        decoded = types.SimpleNamespace(stdout=samples.tobytes())
        with mock.patch.object(sound.subprocess, "run", return_value=decoded):
            audio = sound._decode(["-i", "pipe:0"], 1)
        self.assertEqual(audio.shape, (144, 1))
        output = sound._export(audio, {"kind": "sfx"}, self.tmp, length=128, blend=16)
        self.assertEqual(output.stat().st_size, 44 + 2 * 128)
        report = json.loads((self.tmp / "audio.json").read_text())
        self.assertEqual(report["loop_samples"], [0, 128])
        self.assertEqual(report["crossfade_samples"], 16)

    def test_qwen_acting_passes_artpipe_qwen_threads_env(self):
        dest = self.tmp / "qwen_dest"
        dest.mkdir()
        root = mock.patch.object(sound, "runtime_home", self.tmp)
        root.start()
        self.addCleanup(root.stop)
        seen_env = {}

        def fake_subproc(cmd, **kwargs):
            seen_env.update(kwargs["env"])
            return types.SimpleNamespace(returncode=0)

        with (
            mock.patch.object(capacity, "available_cpus", return_value=12),
            mock.patch.dict(os.environ, {"ARTPIPE_THREADS": "6"}, clear=False),
            mock.patch.object(Path, "is_file", return_value=True),
            mock.patch.object(sound.subprocess, "run", side_effect=fake_subproc),
            mock.patch.object(sound, "_decode", return_value=np.zeros((64, 1), dtype=np.float32)),
        ):
            sound._acting({"text": "Watch the water.", "voice": "Ryan"}, dest)

        self.assertEqual(seen_env["ARTPIPE_QWEN_THREADS"], "6")
        self.assertTrue(Path(seen_env["HOME"]).is_relative_to(self.tmp))

        seen_env.clear()
        with (
            mock.patch.object(capacity, "available_cpus", return_value=5),
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(Path, "is_file", return_value=True),
            mock.patch.object(sound.subprocess, "run", side_effect=fake_subproc),
            mock.patch.object(sound, "_decode", return_value=np.zeros((64, 1), dtype=np.float32)),
        ):
            os.environ.pop("ARTPIPE_THREADS", None)
            sound._acting({"text": "Watch the water.", "voice": "Ryan"}, dest)

        self.assertEqual(seen_env["ARTPIPE_QWEN_THREADS"], "5")


if __name__ == "__main__":
    unittest.main()

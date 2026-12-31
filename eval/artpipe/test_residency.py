"""Model mapping and read cost facts without real processes or weights."""

import io
import tempfile
import time
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import model_profiles
import residency


def runtime(folder):
    """A runtime home and a process table small enough to write by hand."""
    home, proc = Path(folder) / "home", Path(folder) / "proc"
    (home / "output").mkdir(parents=True)
    proc.mkdir()
    return home, proc


def server(home, proc, pid, *, port=8188, smaps=""):
    """Write the /proc entry of a server whose argv names this home's main.py."""
    folder = proc / str(pid)
    folder.mkdir()
    (folder / "cmdline").write_text("\0".join(["python", str(home / "comfyui/main.py"),
                                               "--port", str(port), ""]))
    (folder / "smaps").write_text(smaps)


def table(home, *rows):
    """Render one smaps mapping per (path under home, resident kibibytes) pair."""
    text, address = "", 0
    for name, kib in rows:
        text += f"{address:x}-{address + 4096:x} r--s 0 0 0 {home}/{name}\nRss: {kib} kB\n"
        address += 4096
    return text


class ResidencyTests(unittest.TestCase):
    def test_standalone_voice_models_include_tokenizer_and_start_cold(self):
        rows = [{"group": "qwen-voice", "path": k, "bytes": 1024} for k in (
            "model.safetensors", "tokenizer/model.safetensors", "config.json")]
        weights = residency.voice_weights("qwen", rows)
        self.assertEqual(sum(weights.values()), 2048)
        job = {"model": "qwen", "weights": weights, "transient": True}
        snapshot = {"source": "last_success_hint", "models": ["qwen"]}
        self.assertFalse(residency.cost(job, snapshot, {})["reuse"])

    def test_more_mapped_weights_never_increase_estimated_reads(self):
        for i in range(12):
            with self.subTest(case=i):
                weights = {str(j): 2 ** (i + j + 10) for j in range(1, 2 + i % 4)}
                job = {"model": "variant", "weights": weights}
                samples = {k: {"bytes": n, "seconds": n / (2**i * 4096)} for k, n in weights.items()}
                snapshot = {"source": "server_mappings", "models": [], "files": {}}
                previous = residency.cost(job, snapshot, samples)
                for key, size in weights.items():
                    snapshot["files"][key] = size // 2
                    current = residency.cost(job, snapshot, samples)
                    self.assertLessEqual(current["estimated_reload_seconds"], previous["estimated_reload_seconds"])
                    self.assertEqual(current["cold_read_seconds"], previous["cold_read_seconds"])
                    previous = current
                self.assertTrue(previous["reuse"])
                self.assertEqual(previous["estimated_reload_seconds"], 0)

    def test_verify_process_and_count_each_mapping_once(self):
        args = "\0".join(["python", str(ROOT / "comfyui/main.py"), "--port", "8188", ""]).encode()
        path = "models/checkpoints/" + model_profiles.BASE["sdxl"]["checkpoint"]
        text = (f"100-200 r--s 0 0 0 {ROOT}/comfyui/{path}\nRss: 128 kB\n"
                f"300-400 r--s 0 0 0 {ROOT}/{path}\nRss: 64 kB\n"
                "a00-b00 r--s 0 0 0 /other/models/private.safetensors\nRss: 128 kB\n")
        with (mock.patch.object(Path, "is_dir", return_value=True),
              mock.patch.object(Path, "read_text", return_value='{"pid":77}'),
              mock.patch.object(Path, "read_bytes", return_value=args),
              mock.patch.object(Path, "open", return_value=io.StringIO(text)) as stream):
            self.assertIsNone(residency.observe(ROOT, 8189))
            stream.assert_not_called()
            info = residency.observe(ROOT, 8188)
        self.assertEqual(info["models"], ["sdxl"])
        self.assertEqual(info["files"], {path: 128 * 1024})

    def test_partial_model_reports_remaining_weights_without_extrapolating_cache_hits(self):
        job = {"model": "a", "weights": {"shared": 2**20, "own": 3*2**20}}
        snapshot = {"source": "server_mappings", "models": ["a"], "files": {"shared": 2**19}}
        info = residency.cost(job, snapshot, {})
        self.assertFalse(info["reuse"])
        self.assertIsNone(info["estimated_reload_seconds"])
        self.assertEqual((info["mapped_rss_mib"], info["reload_mib"]), (.5, 3))
        measured = {"own": {"bytes": 3*2**20, "seconds": 12}}
        info = residency.cost(job, snapshot, measured)
        self.assertEqual((info["estimated_reload_seconds"], info["cold_read_seconds"]), (12, 16))
        self.assertEqual(info["timing"], "estimated_from_reads")

    def test_canonical_normalizes_separators_and_the_install_prefix(self):
        self.assertEqual(residency.canonical(Path("comfyui\\models\\checkpoints\\one.safetensors")),
                         "models/checkpoints/one.safetensors")

    def test_weights_reports_the_locked_size_under_each_canonical_path(self):
        profile = {"family": "sdxl", "files": {"checkpoint": "one.safetensors"}}
        locks = [{"path": "comfyui/models/checkpoints/one.safetensors", "bytes": 2 * 2**20,
                  "group": "sdxl", "sha256": "0" * 64}]
        self.assertEqual(residency.weights(profile, locks),
                         {"models/checkpoints/one.safetensors": 2 * 2**20})

    def test_voice_weights_reads_the_shipped_voice_lock_when_none_is_given(self):
        rows = [{"group": "wan-voice", "path": "tokenizer/model.safetensors", "bytes": 2048},
                {"group": "wan-voice", "path": "notes.txt", "bytes": 1}]
        with mock.patch("model_records.lock_rows", return_value=rows) as shipped:
            self.assertEqual(residency.voice_weights("wan"), {"tokenizer/model.safetensors": 2048})
        shipped.assert_called_once_with("workflows/artpipe/voice.lock.json")

    def test_observe_counts_only_weight_mappings_under_models(self):
        with tempfile.TemporaryDirectory() as folder:
            home, proc = runtime(folder)
            mappings = table(home, ("models/checkpoints/one.safetensors", 128),
                             ("models/checkpoints/two.ckpt", 256),
                             ("models/diffusion_models/three.gguf", 512),
                             ("models/vae/four.pt", 1024),
                             ("models/loras/five.pth", 2048),
                             ("models/checkpoints/idle.safetensors", 0),
                             ("models/checkpoints/notes.txt", 4096),
                             ("output/comfyui/cache.safetensors", 8192))
            server(home, proc, 4242, smaps=mappings)
            (home / "output" / "comfyui.lock").write_text('{"pid": 4242}')
            info = residency.observe(home, 8188, proc=proc)
        self.assertEqual(info["files"], {"models/checkpoints/one.safetensors": 128 * 1024,
                                         "models/checkpoints/two.ckpt": 256 * 1024,
                                         "models/diffusion_models/three.gguf": 512 * 1024,
                                         "models/vae/four.pt": 1024 * 1024,
                                         "models/loras/five.pth": 2048 * 1024,
                                         "models/checkpoints/idle.safetensors": 0})

    def test_observe_reads_a_mapping_table_that_is_not_valid_text(self):
        with tempfile.TemporaryDirectory() as folder:
            home, proc = runtime(folder)
            server(home, proc, 4242,
                   smaps=table(home, ("models/checkpoints/one.safetensors", 128)))
            smaps = proc / "4242" / "smaps"
            smaps.write_bytes(b"\xff\xfe not text\n" + smaps.read_bytes())
            (home / "output" / "comfyui.lock").write_text('{"pid": 4242}')
            info = residency.observe(home, 8188, proc=proc)
        self.assertEqual(info["files"], {"models/checkpoints/one.safetensors": 128 * 1024})

    def test_observe_records_the_server_it_measured(self):
        with tempfile.TemporaryDirectory() as folder:
            home, proc = runtime(folder)
            server(home, proc, 4242,
                   smaps=table(home, ("models/checkpoints/one.safetensors", 128)))
            (home / "output" / "comfyui.lock").write_text('{"pid": 4242}')
            before = time.time()
            info = residency.observe(home, 8188, proc=proc)
        self.assertEqual(set(info), {"source", "pid", "models", "files", "observed"})
        self.assertEqual(info["source"], "server_mappings")
        self.assertEqual(info["pid"], 4242)
        self.assertGreaterEqual(info["observed"], before)

    def test_observe_reads_the_record_named_for_its_port(self):
        with tempfile.TemporaryDirectory() as folder:
            home, proc = runtime(folder)
            server(home, proc, 4242)
            server(home, proc, 4343, port=8189)
            (home / "output" / "comfyui.lock").write_text('{"pid": 4242}')
            (home / "output" / "comfyui-8189.lock").write_text('{"pid": 4343}')
            self.assertEqual(residency.observe(home, 8188, proc=proc)["pid"], 4242)
            self.assertEqual(residency.observe(home, 8189, proc=proc)["pid"], 4343)

    def test_observe_accepts_a_record_that_is_only_a_pid(self):
        with tempfile.TemporaryDirectory() as folder:
            home, proc = runtime(folder)
            server(home, proc, 4343, port=8189)
            (home / "output" / "comfyui-8189.pid").write_text("4343")
            self.assertEqual(residency.observe(home, 8189, proc=proc)["pid"], 4343)

    def test_observe_skips_only_pids_that_cannot_name_a_process(self):
        # A zero pid never names a process; the first pid can, as a container entrypoint.
        with tempfile.TemporaryDirectory() as folder:
            home, proc = runtime(folder)
            server(home, proc, 0)
            server(home, proc, 1)
            record = home / "output" / "comfyui.lock"
            record.write_text('{"pid": 0}')
            self.assertIsNone(residency.observe(home, 8188, proc=proc))
            record.write_text('{"pid": 1}')
            self.assertEqual(residency.observe(home, 8188, proc=proc)["pid"], 1)

    def test_observe_inspects_the_process_table_by_default(self):
        with mock.patch.object(Path, "is_dir", autospec=True, return_value=False) as probe:
            self.assertIsNone(residency.observe(ROOT, 8188))
        self.assertEqual(probe.call_args_list, [mock.call(Path("/proc"))])

    def test_read_reports_the_whole_file_and_the_time_it_took(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.safetensors"
            path.write_bytes(bytes(64 * 1024))
            info = residency._read(path, False)
        self.assertEqual(info["bytes"], 64 * 1024)
        self.assertEqual(info["io"], "buffered")
        self.assertGreaterEqual(info["seconds"], 0)

    def test_a_job_whose_weights_are_all_mapped_needs_no_reload(self):
        job = {"model": "sdxl", "weights": {"one.safetensors": 2**20, "two.safetensors": 2**20}}
        snapshot = {"source": "server_mappings", "models": [],
                    "files": {"one.safetensors": 2**19, "two.safetensors": 2**19}}
        info = residency.cost(job, snapshot, {})
        self.assertTrue(info["reuse"])
        self.assertEqual(info["estimated_reload_seconds"], 0)

    def test_cost_names_how_it_produced_the_estimate(self):
        job = {"model": "sdxl", "weights": {"one.safetensors": 2**20}}
        snapshot = {"source": "server_mappings", "models": [], "files": {"one.safetensors": 2**20}}
        samples = {"one.safetensors": {"bytes": 2**20, "seconds": 2.0}}
        self.assertEqual(residency.cost(job, snapshot, samples)["timing"], "measured_files")

    def test_cost_reuses_a_measured_sample_only_for_the_same_file_size(self):
        job = {"model": "sdxl", "weights": {"big.safetensors": 2 * 2**20, "small.safetensors": 2**20}}
        snapshot = {"source": "last_success_hint", "models": [], "files": {}}
        samples = {"big.safetensors": {"bytes": 2**20, "seconds": 2.0},
                   "small.safetensors": {"bytes": 2**20, "seconds": 1.0}}
        info = residency.cost(job, snapshot, samples)
        self.assertEqual((info["estimated_reload_seconds"], info["cold_read_seconds"]), (4.0, 4.0))

    def test_cost_reports_sizes_in_mebibytes_and_times_in_seconds(self):
        job = {"model": "sdxl", "weights": {"one.safetensors": 1294532, "two.safetensors": 1294532}}
        snapshot = {"source": "last_success_hint", "models": [], "files": {"one.safetensors": 1294532}}
        samples = {"two.safetensors": {"bytes": 1294532, "seconds": 1.23456}}
        info = residency.cost(job, snapshot, samples)
        self.assertEqual((info["weights_mib"], info["reload_mib"], info["mapped_rss_mib"]),
                         (2.47, 1.23, 1.23))
        self.assertEqual((info["estimated_reload_seconds"], info["cold_read_seconds"]), (1.235, 2.469))

"""Fit evidence receipts and resource decision boundaries."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import fit_rule
import model_profiles


class FitRuleContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_flag_parser_drops_launch_only_arguments_without_swallowing_next_flag(self):
        flags = ["main.py", "--listen", "localhost", "--port=1234", "--disable-auto-launch", "--lowvram",
                 "--output-directory", "out", "--input-directory", "input", "--temp-directory", "temp",
                 "--extra-model-paths-config", "model-paths.yaml", "--user-directory", "user", "--verbose",
                 "DEBUG", "--log-stdout", "--enable-cors-header", "fixture.invalid", "--front-end-version",
                 "fixture-build", "--cache-none"]
        memory = ["--lowvram", "--cache-none"]
        self.assertEqual(fit_rule.server_flags(flags), memory)
        self.assertEqual(fit_rule.server_flags(tuple(flags)), memory)
        self.assertEqual(fit_rule.server_flags(["main.py", "--port", "1234", "--lowvram"]), ["--lowvram"])
        self.assertEqual(fit_rule.server_flags(["main.py", "--port=1234", "--lowvram"]), ["--lowvram"])
        self.assertEqual(fit_rule.server_flags("fixture"), [])
        self.assertEqual(fit_rule.flags_hash(flags), hashlib.sha256(json.dumps(memory).encode()).hexdigest()[:16])
        profile = {"files": {"z": "fixture-z", "a": "fixture-a"}}
        identity = hashlib.sha256(b'{"a": "fixture-a", "z": "fixture-z"}').hexdigest()[:16]
        self.assertEqual(fit_rule.files_id(profile), identity)
        self.assertEqual(fit_rule.files_id(None), hashlib.sha256(b"{}").hexdigest()[:16])

    def test_device_stats_normalize_units_and_distinguish_shared_memory(self):
        self.assertEqual(fit_rule.stats_device(None), {})
        for kind, shared in (("cuda", False), ("mps", True), ("cpu", True)):
            with self.subTest(kind=kind):
                self.assertEqual(fit_rule.stats_device({"devices": ["ignored", {"type": kind, "name": "fixture",
                                                                                "vram_total": 513 * 2**20 - 1}]}),
                                 {"name": "fixture", "type": kind, "vram_mib": 512, "shared_memory": shared})

    def test_record_sanitizes_model_directory_and_preserves_all_measurements(self):
        profile = {"files": {"weight": "fixture"}}
        argv = ["main.py", "--lowvram"]
        status = {"system": {"argv": argv}, "devices": [{"name": "fixture", "type": "cuda", "vram_total": 512 * 2**20}]}
        key_parts = [fit_rule.files_id(profile), "fixture", fit_rule.flags_hash(argv), "record-host", False]
        key = hashlib.sha256(json.dumps(key_parts).encode()).hexdigest()[:20]
        before_replace = Path.replace
        written = []

        def replace(source, target):
            written.append((source.name, target.name))
            return before_replace(source, target)

        with patch.object(fit_rule, "datetime") as clock, patch.object(Path, "replace", replace), \
                patch.object(fit_rule.secrets, "token_hex", return_value="aa00bb11") as token:
            clock.now.return_value = datetime(2001, 2, 3, 5, 6, 7, tzinfo=timezone.utc)
            file = fit_rule.record(self.root, "studio/large model", profile, status, ok=False,
                                   host_fingerprint="record-host", error="x" * 350, peak_vram_mib=505,
                                   initial_vram_mib=100, peak_ram_mib=4096, manifest="run/manifest.json")
            clock.now.assert_called_once_with(timezone.utc)
        token.assert_called_once_with(4)
        self.assertEqual(file.relative_to(self.root).as_posix(),
                         f"data/artpipe/cache/fit-evidence/studio_large_model/{key}.json")
        self.assertEqual(written, [(f"{key}.aa00bb11.tmp", f"{key}.json")])
        self.assertEqual(list(file.parent.iterdir()), [file])
        raw = file.read_text()
        self.assertEqual(raw.splitlines()[1], ' "schema": "artpipe.fit_evidence/1",')
        self.assertEqual(json.loads(raw), {
            "schema": "artpipe.fit_evidence/1", "model": "studio/large model", "ok": False,
            "files_id": key_parts[0], "measured_on": {"name": "fixture", "type": "cuda", "vram_mib": 512,
                                                    "shared_memory": False},
            "server_flags": ["--lowvram"], "server_flags_hash": key_parts[2], "host_fingerprint": "record-host",
            "peak_vram_mib": 505, "initial_vram_mib": 100, "peak_ram_mib": 4096,
            "manifest": "run/manifest.json", "error": "x" * 300, "date": "2001-02-03T05:06:07Z",
        })
        self.assertIsNone(fit_rule.record(self.root, "none", None, None, ok=True, host_fingerprint=None))

    def test_lookup_keeps_first_record_for_equal_dates_and_tracks_flag_verification(self):
        folder = self.root / "data/artpipe/cache/fit-evidence/fixture"
        folder.mkdir(parents=True)
        profile = {"files": {"weight": "fixture"}}
        argv = ["main.py", "--lowvram"]
        common = {"files_id": fit_rule.files_id(profile), "measured_on": {"name": "test-device"},
                  "host_fingerprint": "host-a", "server_flags_hash": fit_rule.flags_hash(argv)}
        items = [
            (folder / "f0.json", dict(common, ok=False, date="2001-01-01")),
            (folder / "f1.json", dict(common, ok=True, date="2001-02-01")),
            (folder / "f2.json", dict(common, ok=False, date="2001-02-01")),
        ]
        for path, value in items:
            path.write_text(json.dumps(value))
        with patch.object(Path, "glob", return_value=[path for path, _ in items]):
            self.assertEqual(fit_rule.lookup(self.root, "fixture", profile, host_fingerprint="host-a", argv=argv),
                             dict(items[1][1], flags_verified=True))
            self.assertEqual(fit_rule.lookup(self.root, "fixture", profile, host_fingerprint="host-a"),
                             dict(items[1][1], flags_verified=False))

    def test_decisions_preserve_measurement_provenance_and_exact_offload_limits(self):
        known = {"measured_on": {"name": "fixture"}, "manifest": "run.json", "date": "2001-01-02",
                 "server_flags_hash": "flags", "peak_vram_mib": 501, "flags_verified": False}
        expected = dict(known, required_vram_mib=600, device_vram_mib=512)
        actual = fit_rule.decide(600, 512, 88, evidence=dict(known, ok=True))
        self.assertEqual(actual, dict(expected, fits=True, fit_source="measured_run", stop=False))
        actual = fit_rule.decide(600, 512, 88, evidence=dict(known, ok=False))
        self.assertEqual(actual, dict(expected, fits=False, fit_source="measured_oom", stop=True,
                                      message="out of memory measured on this device, server flags and model files"))
        self.assertEqual(fit_rule.decide(512, 512), {"required_vram_mib": 512, "device_vram_mib": 512,
                                                   "fits": True, "fit_source": "estimate", "stop": False})
        self.assertEqual(fit_rule.decide(512, 512, device_type="cpu"),
                         {"required_vram_mib": 512, "device_vram_mib": 512, "fits": None,
                          "fit_source": "unknown", "stop": False})
        self.assertEqual(fit_rule.decide(600, 512, 88), {
            "required_vram_mib": 600, "device_vram_mib": 512, "fits": None, "fit_source": "estimate", "stop": False,
            "warning": "may not fit, unverified: static estimate exceeds VRAM; ComfyUI may offload part of the weights",
        })
        self.assertEqual(fit_rule.decide(601, 512, 88), {
            "required_vram_mib": 601, "device_vram_mib": 512, "fits": False, "fit_source": "exceeds_vram_plus_ram",
            "stop": True, "available_ram_mib": 88, "message": "needs more than VRAM plus available RAM; cannot run on this host",
        })

    def test_host_fingerprint_id_returns_configured_receipt_id(self):
        with patch.object(model_profiles, "configured_host_summary", return_value={"host_fingerprint": {"id": "fixture"}}) as summary:
            self.assertEqual(fit_rule.host_fingerprint_id(self.root), "fixture")
        summary.assert_called_once_with(self.root)
        with patch.object(model_profiles, "configured_host_summary", return_value={}):
            self.assertIsNone(fit_rule.host_fingerprint_id(self.root))

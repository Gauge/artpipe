"""Shared fit rule: measured runs outrank static estimates; only proof of failure stops."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import capacity
import fit_rule
import model_profiles as profiles

DEV = "cuda:0 Test GPU : cudaMallocAsync"
PROFILE = {"family": "qwenedit", "files": {"denoiser": "big_int8.safetensors", "encoder": "enc.safetensors"}}


def stats(argv=("main.py", "--listen", "127.0.0.1", "--port", "8188")):
    return {"system": {"argv": list(argv)},
            "devices": [{"name": DEV, "type": "cuda", "vram_total": 15902 * 2**20, "vram_free": 15000 * 2**20}]}


class DecideTests(unittest.TestCase):
    def test_estimate_over_vram_is_an_unverified_warning_not_a_stop(self):
        d = fit_rule.decide(31600, 15902, 60000)
        self.assertEqual((d["fits"], d["fit_source"], d["stop"]), (None, "estimate", False))
        self.assertIn("may not fit, unverified", d["warning"])

    def test_need_above_vram_plus_ram_is_impossible(self):
        d = fit_rule.decide(90000, 15902, 30000)
        self.assertEqual((d["fits"], d["fit_source"], d["stop"]), (False, "exceeds_vram_plus_ram", True))

    def test_estimate_within_vram_fits(self):
        self.assertTrue(fit_rule.decide(9000, 15902, 1000)["fits"])

    def test_server_flags_ignore_paths_and_ports(self):
        a = fit_rule.flags_hash(["main.py", "--listen", "127.0.0.1", "--port", "8188"])
        b = fit_rule.flags_hash(["other/main.py", "--port", "8190", "--disable-auto-launch"])
        c = fit_rule.flags_hash(["main.py", "--lowvram"])
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_oom_messages(self):
        self.assertTrue(fit_rule.is_oom("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB"))
        self.assertFalse(fit_rule.is_oom("Prompt outputs failed validation"))


class EvidenceTests(unittest.TestCase):
    def test_measured_run_proves_fit_until_fingerprint_or_flags_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit_rule.record(root, "qwenedit", PROFILE, stats(), ok=True, host_fingerprint="fp1",
                            peak_vram_mib=15100, manifest="output/artpipe/r1/manifest.json")
            ev = fit_rule.lookup(root, "qwenedit", PROFILE, host_fingerprint="fp1", device_name=DEV, argv=stats()["system"]["argv"])
            d = fit_rule.decide(31600, 15902, 60000, evidence=ev)
            self.assertEqual((d["fits"], d["fit_source"], d["stop"]), (True, "measured_run", False))
            self.assertEqual(d["peak_vram_mib"], 15100)
            self.assertIsNone(fit_rule.lookup(root, "qwenedit", PROFILE, host_fingerprint="fp2"))
            self.assertIsNone(fit_rule.lookup(root, "qwenedit", PROFILE, host_fingerprint="fp1", argv=["main.py", "--lowvram"]))
            other_files = {**PROFILE, "files": {"denoiser": "bf16.safetensors"}}
            self.assertIsNone(fit_rule.lookup(root, "qwenedit", other_files, host_fingerprint="fp1"))

    def test_measured_oom_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(fit_rule, "datetime") as dt:
                dt.now.return_value.strftime.return_value = "2026-12-18T01:00:00Z"
                fit_rule.record(root, "qwenedit", PROFILE, stats(), ok=True, host_fingerprint="fp1")
                dt.now.return_value.strftime.return_value = "2026-12-18T02:00:00Z"
                fit_rule.record(root, "qwenedit", PROFILE, stats(), ok=False, host_fingerprint="fp1",
                                error="CUDA out of memory")
            ev = fit_rule.lookup(root, "qwenedit", PROFILE, host_fingerprint="fp1")
            d = fit_rule.decide(31600, 15902, 60000, evidence=ev)
            self.assertEqual((d["fits"], d["fit_source"], d["stop"]), (False, "measured_oom", True))


class SharedRuleTests(unittest.TestCase):
    def host(self):
        return {"ram_available_mib": 60000, "device_resolution": {
            "ok": True, "configured": None, "device": {"id": "cuda:0", "name": DEV, "type": "cuda",
                                                         "vram_mib": 15902, "free_mib": 15000}}}

    def issues(self, root):
        rows = [({"id": "s1", "model": "qwenedit", "method": "default", "vram_mib": 31600}, {})]
        with mock.patch.object(fit_rule, "host_fingerprint_id", return_value="fp1"), \
                mock.patch.object(profiles, "facts", return_value={"costs": []}), \
                mock.patch.object(profiles, "_profile_names", return_value=[]):
            return capacity.fit_options(self.host(), rows, {}, selected={"qwenedit": PROFILE}, root=root, stats=stats())

    def test_doctor_estimate_over_vram_is_a_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.issues(Path(tmp)), [])        # a run on a card of this size is on record
            with mock.patch("model_records.small_card", return_value=None):
                (issue,) = self.issues(Path(tmp))
            self.assertEqual((issue["fit_source"], issue["severity"]), ("estimate", "warning"))

    def test_doctor_drops_issue_after_measured_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            fit_rule.record(Path(tmp), "qwenedit", PROFILE, stats(), ok=True, host_fingerprint="fp1", peak_vram_mib=15100)
            self.assertEqual(self.issues(Path(tmp)), [])

    def test_doctor_measured_oom_is_a_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            fit_rule.record(Path(tmp), "qwenedit", PROFILE, stats(), ok=False, host_fingerprint="fp1", error="out of memory")
            (issue,) = self.issues(Path(tmp))
            self.assertEqual((issue["fit_source"], issue["severity"]), ("measured_oom", "stop"))

    def test_model_facts_use_the_same_rule(self):
        hs = {"configured_device": {"name": DEV, "type": "cuda", "vram_mib": 15902}, "configured_placement": "default",
              "host": {"ram_mib": 94000, "ram_available_mib": 60000}, "host_fingerprint": {"id": "fp1"}}
        with tempfile.TemporaryDirectory() as tmp:
            est = profiles.device_fit_report(31600, home=Path(tmp), host_summary=hs, model_id="qwenedit", profile=PROFILE)
            self.assertEqual((est["fits_configured_device"], est["fit_source"], est["stop"]), (None, "estimate", False))
            fit_rule.record(Path(tmp), "qwenedit", PROFILE, stats(), ok=True, host_fingerprint="fp1")
            got = profiles.device_fit_report(31600, home=Path(tmp), host_summary=hs, model_id="qwenedit", profile=PROFILE)
            self.assertEqual((got["fits_configured_device"], got["fit_source"]), (True, "measured_run"))
            over = profiles.device_fit_report(200000, home=Path(tmp), host_summary=hs)
            self.assertEqual((over["fits_configured_device"], over["stop"]), (False, True))


class TunerFitTests(unittest.TestCase):
    def resolve(self, root):
        import model_tuner

        costs = [{"method": "default", "vram_mib": 31600, "ram_mib": 31600, "slowdown": 1}]
        host = {"devices": [{"name": DEV, "type": "cuda", "vram_mib": 15902, "free_mib": 15000}],
                "ram_mib": 94000, "ram_available_mib": 60000, "server_argv": stats()["system"]["argv"]}
        with mock.patch.object(profiles, "variants", return_value={"qwenedit": {"costs": costs}}), \
                mock.patch.object(profiles, "locks", return_value={}), \
                mock.patch.object(profiles, "load", return_value=PROFILE), \
                mock.patch.object(fit_rule, "host_fingerprint_id", return_value="fp1"):
            return model_tuner._resolve_model_vram("qwenedit", "qwenedit", home=root, host_doc=host)

    def test_tune_does_not_stop_on_estimate_and_accepts_measured_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            est = self.resolve(Path(tmp))
            self.assertEqual((est["fits_configured_device"], est["fit_source"], est["fit_stop"]), (None, "estimate", False))
            fit_rule.record(Path(tmp), "qwenedit", PROFILE, stats(), ok=True, host_fingerprint="fp1", peak_vram_mib=15100)
            got = self.resolve(Path(tmp))
            self.assertEqual((got["fits_configured_device"], got["fit_source"]), (True, "measured_run"))
            self.assertEqual(got["fit_evidence"]["peak_vram_mib"], 15100)

    def test_tune_stops_on_measured_oom(self):
        with tempfile.TemporaryDirectory() as tmp:
            fit_rule.record(Path(tmp), "qwenedit", PROFILE, stats(), ok=False, host_fingerprint="fp1", error="out of memory")
            self.assertTrue(self.resolve(Path(tmp))["fit_stop"])

    def test_job_fields_pass_through_unchanged(self):
        import model_tuner

        cands = [{"id": "a", "settings": {"steps": 4}}]
        model_tuner.apply_job_fields(cands, {"offload": "lowvram"})
        self.assertEqual(cands[0]["settings"], {"steps": 4, "offload": "lowvram"})
        with self.assertRaises(ValueError):
            model_tuner.apply_job_fields(cands, {"steps": 8})


if __name__ == "__main__":
    unittest.main()

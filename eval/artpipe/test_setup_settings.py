"""First-run questions (`./art setup` with no arguments) and the stored answers."""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import setup_settings as S


class SetupSettingsTests(unittest.TestCase):
    def test_unattended_records_provenance_and_preserves_existing_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            S.store(["commercial_use=yes"], home, by="user")
            with mock.patch.object(S.shutil, "disk_usage", return_value=mock.Mock(free=7 * 2**30)) as disk_usage:
                result = S.store((), home, unattended=True)
            disk_usage.assert_called_once_with(home)
            self.assertEqual(result["settings"], {"downloads": "yes", "model_storage_gb": 3.5, "commercial_use": "yes"})
            self.assertEqual(result["pending_owner_confirmation"], ["downloads", "model_storage_gb"])
            doc = S.path(home).read_text()
            self.assertEqual(json.loads(doc)["answers"]["downloads"]["by"], "caller")
            self.assertEqual(S.store((), home, unattended=True), result)
            self.assertEqual(S.path(home).read_text(), doc)
            result = S.store(["downloads=yes", "model_storage_gb=20"], home, by="user")
            self.assertNotIn("pending_owner_confirmation", result)
            doc = S.path(home).read_bytes()
            self.assertEqual(S.store((), home, by="user", unattended=True), result)
            self.assertEqual(S.path(home).read_bytes(), doc)

    def test_unattended_keeps_legacy_storage_limit_and_uses_caller_provenance(self):
        for legacy in ({"model_storage_gb": 0}, {"settings": {"model_storage_gb": 0}}):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                path = S.path(home)
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(legacy))
                with mock.patch.object(S, "storage_facts", side_effect=AssertionError("already set")):
                    S.store((), home, by="user", unattended=True)
                answers = json.loads(path.read_text())["answers"]
                self.assertEqual(answers["model_storage_gb"], {"value": 0})
                self.assertEqual(answers["downloads"]["by"], "caller")
                self.assertTrue(answers["downloads"]["pending_owner_confirmation"])

    def test_unattended_storage_allowance_uses_installed_size_and_half_free_space(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            weights = home / "models/stand-in"
            weights.mkdir(parents=True)
            with (weights / "model.safetensors").open("wb") as f:
                f.truncate(2**30 + 2**27)  # sparse: 1.125 GiB
            with mock.patch.object(S.shutil, "disk_usage", return_value=mock.Mock(free=11 * 2**29)) as disk_usage:
                result = S.store((), home, unattended=True)
            disk_usage.assert_called_once_with(home / "models")
            self.assertEqual(result["settings"], {"downloads": "yes", "model_storage_gb": 3.87, "commercial_use": "unsure"})

    def test_unattended_storage_allowance_keeps_installed_models_within_the_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            weights = home / "models"
            weights.mkdir()
            with (weights / "model.safetensors").open("wb") as f:
                f.truncate(2**30 + 1)  # sparse: 1 GiB and one byte
            with mock.patch.object(S.shutil, "disk_usage", side_effect=OSError):
                result = S.store((), home, unattended=True)
            self.assertEqual(result["settings"]["model_storage_gb"], 1.01)
            self.assertFalse(S.storage_facts(home)["cap_exceeded"])

    def test_story_10_cap_and_free_space_are_reported_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            free = 20_631_343_104
            model = 10_483_303_459
            with mock.patch.object(S.shutil, "disk_usage", return_value=mock.Mock(free=free)):
                result = S.store((), home, unattended=True)
                self.assertEqual(result["settings"]["model_storage_gb"], ((free // 2) * 100 // 2**30) / 100)
                storage = S.storage_facts(home)
                block = S.storage_block(storage, model)
            self.assertEqual(block["code"], "download_exceeds_storage_cap")
            self.assertEqual(block["additional_free_bytes"], 0)
            self.assertEqual(block["minimum_model_storage_gb"], 9.77)
            self.assertEqual(block["fix_cmd"], "./art setup")
            self.assertIn("blocks this download", block["detail"])
            self.assertIn("9.76 GiB", block["detail"])
            S.store(["model_storage_gb=9.77"], home)
            storage = S.storage_facts(home)
            self.assertIsNone(S.storage_block(storage, model, free_bytes=free))
            self.assertEqual(S.storage_block(storage, model, free_bytes=model - 23)["additional_free_bytes"], 23)

    def test_questions_then_answers_then_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "models/x").mkdir(parents=True)
            (home / "models/x/w.safetensors").write_bytes(b"0" * 1000)
            with mock.patch.dict(os.environ, {"ARTPIPE_SETUP_FILE": ""}):
                os.environ.pop("ARTPIPE_SETUP_FILE")
                first = S.status(home)
                self.assertFalse(first["complete"])
                self.assertEqual([q["id"] for q in first["ask"]], ["downloads", "model_storage_gb", "commercial_use"])
                storage = first["ask"][1]
                self.assertEqual(storage["unit"], "GiB")
                self.assertIn("free_gib", storage["facts"])
                self.assertTrue(first["ask"][2]["optional"])
                self.assertTrue(first["set"].startswith("./art setup --set downloads="))
                self.assertIn("./art brief intake", first["start"]["character reference images"])
                with self.assertRaises(ValueError):
                    S.store(["downloads=maybe"], home)
                with self.assertRaises(ValueError):
                    S.store(["model_storage_gb=-1"], home)
                half = S.store(["downloads=ask_each_time"], home)
                self.assertFalse(half["complete"])
                self.assertEqual([q["id"] for q in half["ask"]], ["model_storage_gb"])   # optional asked once
                done = S.store(["model_storage_gb=120"], home)
                self.assertTrue(done["complete"])
                self.assertNotIn("ask", done)
                self.assertEqual(done["start"], first["start"])   # the next step, answered or not
                self.assertEqual(done["settings"], {"downloads": "ask_each_time", "model_storage_gb": 120,
                                                    "commercial_use": "unsure"})
                self.assertEqual(S.get("model_storage_gb", home=home), 120)
                self.assertTrue((home / "data/artpipe/setup.json").is_file())

    def test_a_fresh_install_reports_ok_and_asks_every_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            first = S.status(home)
            self.assertTrue(first["ok"])
            self.assertEqual([q["id"] for q in first["ask"]], ["downloads", "model_storage_gb", "commercial_use"])
            self.assertTrue(all(item.get("question") for item in first["ask"]))

    def test_downloads_stays_required_until_it_is_answered(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            done = S.store(["model_storage_gb=120", "commercial_use=yes"], home)
            self.assertFalse(done["complete"])
            self.assertEqual([q["id"] for q in done["ask"]], ["downloads"])

    def test_typical_sizes_name_every_model_class_and_give_a_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            typical = S.status(home)["ask"][1]["facts"]["typical_gib"]
            self.assertTrue(typical)
            for kind, span in typical.items():
                self.assertTrue(kind.strip(), f"an unnamed model class: {span!r}")
                self.assertRegex(span, r"^\d+(?:\.\d+)?-\d+(?:\.\d+)?$")

    def test_a_legacy_answer_stored_as_a_bare_value_is_read_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            p = S.path(home)
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({"schema": "artpipe.setup/1",
                                     "answers": {"downloads": "yes", "model_storage_gb": 120}}))
            self.assertEqual(S.get("downloads", home=home), "yes")
            self.assertEqual(S.get("model_storage_gb", home=home), 120)

    def test_the_stored_device_is_the_fallback_when_the_config_layers_cannot_be_read(self):
        import art_config
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            S.store(["gpu_device=cuda:0"], home)
            with mock.patch.object(art_config, "load", side_effect=ValueError):
                self.assertEqual(S.configured_gpu_device(home), "cuda:0")

    def test_an_agent_setting_set_to_none_or_unset_is_cleared(self):
        for key, value in (("gpu_device", "cuda:0"), ("vlm_max_slots", "3")):
            for raw in ("none", "unset", ""):
                with tempfile.TemporaryDirectory() as tmp:
                    home = Path(tmp)
                    S.store([f"{key}={value}"], home)
                    S.store([f"{key}={raw}"], home)
                    self.assertIsNone(S.get(key, home=home))
                    self.assertNotIn(key, json.loads(S.path(home).read_text())["answers"])

    def test_vlm_max_slots_takes_a_positive_integer_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            S.store(["vlm_max_slots=1"], home)
            self.assertEqual(S.get("vlm_max_slots", home=home), 1)
            for bad in ("0", "-2", "many"):
                with self.subTest(raw=bad):
                    with self.assertRaises(ValueError):
                        S.store([f"vlm_max_slots={bad}"], home)

    def test_an_unknown_setting_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with self.assertRaises(ValueError) as caught:
                S.store(["colour=blue"], home)
            self.assertIn("colour", str(caught.exception))
            self.assertEqual(S.load(home), {})

    def test_a_pair_without_an_equals_sign_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with self.assertRaises(ValueError):
                S.store(["gpu_device"], home)

    def test_an_answered_agent_setting_is_reported_with_the_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            done = S.store(["downloads=no", "model_storage_gb=50", "vlm_max_slots=2"], home)
            self.assertEqual(done["settings"], {"downloads": "no", "model_storage_gb": 50,
                                                "commercial_use": "unsure", "vlm_max_slots": 2})

    def test_stored_answers_record_who_answered_and_when(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            S.store(["downloads=no"], home, by="user")
            entry = json.loads(S.path(home).read_text())["answers"]["downloads"]
            self.assertEqual(entry["value"], "no")
            self.assertEqual(entry["by"], "user")
            self.assertRegex(entry["at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_the_model_size_counts_the_models_tree_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "models/nested").mkdir(parents=True)
            with (home / "models/nested/model.safetensors").open("wb") as f:
                f.truncate(3 * 2**29)   # sparse: 1.5 GiB
            (home / "data/artpipe").mkdir(parents=True)
            (home / "data/artpipe/cache.bin").write_bytes(b"0" * 4096)   # outside models
            self.assertEqual(S.storage_facts(home)["models_used_bytes"], 3 * 2**29)
            self.assertEqual(S.facts(home)["models_gib"], 1.5)

    def test_a_symlinked_model_is_not_counted_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "models/shards").mkdir(parents=True)
            with (home / "models/shards/model.safetensors").open("wb") as f:
                f.truncate(2 * 10**8)   # sparse: 200 MB
            (home / "models/model.safetensors").symlink_to("shards/model.safetensors")
            self.assertEqual(S.storage_facts(home)["models_used_bytes"], 2 * 10**8)
            self.assertEqual(S._dir_bytes(home / "models")[0], 2 * 10**8)   # the walker behind the size facts

    def test_a_walk_that_outlives_its_budget_reports_a_lower_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "models/nested").mkdir(parents=True)
            with (home / "models/model.safetensors").open("wb") as f:
                f.truncate(int(1.2 * 2**30))   # sparse: 1.2 GiB
            ticks = [1000.0, 1001.0] + [9000.0] * 64   # the clock jumps past the budget
            with mock.patch.object(S.time, "time", side_effect=ticks):
                self.assertEqual(S.facts(home)["models_gib"], "1+")

    def test_used_mib_rounds_the_model_bytes_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "models").mkdir()
            with (home / "models/model.safetensors").open("wb") as f:
                f.truncate(2 * 2**20 - 1)   # one byte under 2 MiB
            facts = S.storage_facts(home)
            self.assertEqual(facts["models_used_bytes"], 2 * 2**20 - 1)
            self.assertEqual(facts["models_used_mib"], 2)

    def test_override_file_and_cli_installs_nothing(self):
        scratch = ROOT / "data/artpipe/tmp"   # the override must stay under the project
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            f = Path(tmp) / "answers.json"
            env = dict(os.environ, ARTPIPE_SETUP_FILE=str(f))
            out = subprocess.run([sys.executable, str(ROOT / "tools/artpipe/main.py"), "setup"], env=env,
                                 capture_output=True, text=True, timeout=120)
            doc = json.loads(out.stdout)
            self.assertFalse(doc["complete"])
            self.assertNotIn("stages", doc)   # questions only, no install
            out = subprocess.run([sys.executable, str(ROOT / "tools/artpipe/main.py"), "setup", "--set",
                                  "downloads=no", "model_storage_gb=0"], env=env, capture_output=True, text=True,
                                 timeout=120)
            self.assertTrue(json.loads(out.stdout)["complete"])
            self.assertEqual(json.loads(f.read_text())["answers"]["downloads"]["value"], "no")

    def test_setup_runs_when_python_omits_the_script_folder_from_imports(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch, prefix="portable café ") as folder:
            env = dict(os.environ, ARTPIPE_HOME=folder)
            actual = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "tools/artpipe/main.py"), "setup"],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(actual.returncode, 0, actual.stderr)
            self.assertFalse(json.loads(actual.stdout)["complete"])

    def test_unattended_rounds_storage_limit_and_facts_use_gib_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            # 1493 GB = 1390.46... GiB; half should round cleanly to 2 decimals, never 10
            free = 1_493_042_147_328
            with mock.patch.object(S.shutil, "disk_usage", return_value=mock.Mock(free=free)):
                ask = S.status(home)["ask"][1]
                self.assertEqual(ask["unit"], "GiB")
                self.assertEqual(ask["facts"]["free_gib"], round(free / 2**30))
                self.assertNotIn("free_gb", ask["facts"])
                result = S.store((), home, unattended=True)
            val = result["settings"]["model_storage_gb"]
            self.assertEqual(val, round(val, 2))
            self.assertEqual(result["unit"], "GiB")
            self.assertIn(f"model_storage_gb={val}", result["confirm"])


if __name__ == "__main__":
    unittest.main()

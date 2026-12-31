"""Exercise real Git transactions with tiny disposable repos and fake uv environments."""
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stderr
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
from types import SimpleNamespace
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import comfy_canary
import comfy_env as env
import comfy_smoke
import model_registry
import qwen_env

MIT = "MIT License\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\n"
PASSED = {"ok": True, "families": {}, "changed": [], "missing_golden": [], "not_run": [], "failed": []}

def setUpModule():
    """These queues are real: how much memory other programs leave free on this machine must not decide."""
    unittest.enterModuleContext(patch("host_info._physical_ram_mib", return_value=64000))


def init(path):
    path.mkdir()
    env._git(path, "init", "-q", "--template=")
    env._git(path, "config", "user.name", "Fixture")
    env._git(path, "config", "user.email", "test@example.invalid")
    (path / "LICENSE").write_text(MIT)


def commit(path, value):
    (path / "version.txt").write_text(value)
    env._git(path, "add", ".")
    env._git(path, "commit", "-qm", value)
    return env._git(path, "rev-parse", "HEAD")


def fake_venv(root, dest, python, freeze):
    exe = dest / env.PYTHON
    exe.parent.mkdir(parents=True)
    exe.symlink_to(Path(python).resolve())
    (dest / "pyvenv.cfg").write_text(f"home = {exe.resolve().parent}\n")
    (dest / "fake-freeze").write_text(freeze)


@unittest.skipUnless(os.name == "posix" and shutil.which("git"), "POSIX symlink and Git fixtures")
class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        work = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.core = self.root / "comfyui"
        self.venv = self.core / ".venv"
        self.lock = self.root / env.LOCK
        init(self.core)
        (self.core / ".gitignore").write_text(".venv/\ncustom_nodes/\nmodels/\n")
        self.old = commit(self.core, "initial")
        (self.core / "custom_nodes").mkdir()
        fake_venv(self.root, self.venv, sys.executable, "artpipe-fixture==1.0\n")
        models = self.root / "models/small"
        models.mkdir(parents=True)
        (models / "weight.safetensors").write_bytes(b"fixture")
        self.link = self.core / "models/checkpoints"
        self.link.parent.mkdir()
        self.link.symlink_to(models)
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        for name, func in {
            "_freeze": lambda root, venv: (venv / "fake-freeze").read_text(),
            "_new_venv": fake_venv,
            "_offline": lambda root: None,
        }.items():
            mocks.enter_context(patch.object(env, name, func))
        self.smoke = mocks.enter_context(patch.object(comfy_smoke, "run", return_value={"ok": True}))
        self.canary = mocks.enter_context(patch.object(comfy_canary, "evaluate", return_value=dict(PASSED)))
        expected = {"comfyui": {"url": str(self.core)}, "custom_nodes": {}}
        state, _, dirty = env._observe(self.root, expected)
        self.assertFalse(dirty)
        self.lock.write_bytes(env._json(state))

    def candidate(self):
        new = commit(self.core, "candidate")
        env._git(self.core, "checkout", "-q", "--detach", self.old)
        return new

    def test_status_drift(self):
        self.assertTrue(env.verify(self.root)["ok"])
        commit(self.core, "changed")
        (self.core / "version.txt").write_text("uncommitted")
        (self.venv / "fake-freeze").write_text("changed==2.0\n")
        self.link.unlink()
        self.link.symlink_to("../../models")
        lock = env._read(self.root)
        lock["python"] = {"version": "0", "executable": "missing"}
        self.lock.write_bytes(env._json(lock))
        report = env.verify(self.root, details=True)
        self.assertFalse(report["ok"])
        self.assertTrue({"dirty", "comfyui.commit", "pip_freeze_sha256", "python.version",
                         "python.executable", "model_link_style",
                         "local_model_links.models/checkpoints"} <= report["drift"].keys())
        with self.assertRaisesRegex(ValueError, "drift"):
            env.snapshot(self.root)

    def test_snapshot_rollback_core_and_packages(self):
        snap = env.snapshot(self.root)
        folder = self.root / snap["path"]
        self.assertEqual((folder / "requirements.txt").read_text(), "artpipe-fixture==1.0\n")
        self.assertFalse(list(folder.rglob("*.safetensors")))
        commit(self.core, "diverged")
        (self.venv / "fake-freeze").write_text("artpipe-fixture==2.0\n")
        restored = env.rollback(self.root, snap["snapshot"])
        self.assertTrue(restored["verified"])
        self.assertEqual((self.core / "version.txt").read_text(), "initial")
        self.assertEqual((self.venv / "fake-freeze").read_text(), "artpipe-fixture==1.0\n")
        self.assertEqual((self.root / env.PINS).read_text(), (folder / "requirements.txt").read_text())
        self.assertTrue(env.verify(self.root)["ok"])

    def test_snapshot_round_trips_external_file_and_directory_links(self):
        external = tempfile.TemporaryDirectory(dir=self.root.parent)
        self.addCleanup(external.cleanup)
        store = Path(external.name)
        contents = b"external weight"
        model = store / "weight.safetensors"
        model.write_bytes(contents)
        alias = self.core / "models/alias.safetensors"
        raw = os.path.relpath(model, alias.parent)
        alias.symlink_to(raw)
        self.link.unlink()
        self.link.symlink_to(store)
        sha = hashlib.sha256(contents).hexdigest()
        pin = {"path": "comfyui/models/alias.safetensors", "bytes": len(contents), "sha256": sha}
        fetched_alias = alias.with_name("fetched.safetensors")
        fetched_alias.symlink_to(model)
        fetched = self.root / "data/artpipe/models/fetched.json"
        fetched.parent.mkdir(parents=True, exist_ok=True)
        fetched.write_text(json.dumps({"models": {"fetched": {**pin, "path": "comfyui/models/fetched.safetensors"}}}))
        with patch.object(model_registry, "load_locks", return_value=[pin]), \
                patch.object(env.comfy_model_links.weight_pins, "file_digest",
                             side_effect=AssertionError("snapshot must not hash weights")):
            snap = env.snapshot(self.root)
            folder = self.root / snap["path"]
            links = json.loads((folder / "links.json").read_text())
            self.assertEqual(links["files"]["models/alias.safetensors"], raw)
            self.assertEqual(links["models"]["models/checkpoints"], str(store))
            self.assertEqual(links["external"], {
                "models/alias.safetensors": {"target": str(model), "bytes": len(contents), "kind": "file", "sha256": sha},
                "models/fetched.safetensors": {"target": str(model), "bytes": len(contents), "kind": "file", "sha256": sha},
                "models/checkpoints": {"target": str(store), "bytes": store.stat().st_size, "kind": "directory"},
            })
            self.assertFalse(list(folder.rglob("*.safetensors")))
            replacement = store / "different.safetensors"
            replacement.write_bytes(b"different")
            alias.unlink()
            alias.symlink_to(replacement)
            self.link.unlink()
            self.assertTrue(env.rollback(self.root, snap["snapshot"])["verified"])
        self.assertEqual(os.readlink(alias), raw)
        self.assertEqual(os.readlink(self.link), str(store))
        self.assertEqual(replacement.read_bytes(), b"different")
        self.assertEqual(model.read_bytes(), contents)
        self.assertTrue(env.verify(self.root)["ok"])

    def test_rollback_reports_missing_external_target_before_changing_the_install(self):
        external = tempfile.TemporaryDirectory(dir=self.root.parent)
        self.addCleanup(external.cleanup)
        model = Path(external.name) / "missing.safetensors"
        model.touch()
        alias = self.core / "models/alias.safetensors"
        alias.symlink_to(model)
        with patch.object(model_registry, "load_locks", return_value=[]):
            saved = env.snapshot(self.root)["snapshot"]
        model.unlink()
        before = self.lock.read_bytes()
        with patch.object(env, "_switch") as switch, self.assertRaisesRegex(
                ValueError, "Cannot resolve snapshot model link target for models/alias.safetensors: .*missing.safetensors"):
            env.rollback(self.root, saved)
        switch.assert_not_called()
        self.assertEqual(self.lock.read_bytes(), before)
        self.assertEqual(os.readlink(alias), str(model))

    def test_rollback_accepts_old_internal_link_snapshot_format(self):
        snap = env.snapshot(self.root)
        folder = self.root / snap["path"]
        manifest = folder / "links.json"
        data = json.loads(manifest.read_text())
        del data["external"]
        manifest.write_bytes(env._json(data))
        receipt = folder / "receipt.json"
        checksums = json.loads(receipt.read_text())
        checksums[manifest.name] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        receipt.write_bytes(env._json(checksums))
        self.assertTrue(env.rollback(self.root, snap["snapshot"])["verified"])

    def test_bootstrap_empty_slot_from_pinned_sources(self):
        python = self.root / "local-python"
        python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        python.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "already exists"):
            env.bootstrap(self.root, python)
        template = self.root / "template"
        template.mkdir()
        source = self.root / "upstream"
        pin = env._read(self.root)
        pin["comfyui"]["url"] = str(source)
        node = self.root / "node"
        init(node)
        pin["custom_nodes"]["node"] = {"url": str(node), "commit": commit(node, "node")}
        self.core.rename(source)
        self.lock.unlink()
        (template / env.LOCK).write_bytes(env._json(pin))
        (template / env.PINS).write_text("incorrect==1\n")
        with patch.object(env, "code_root", template):
            with self.assertRaisesRegex(ValueError, "does not match"):
                env.bootstrap(self.root, python)
            self.assertFalse(self.core.exists())
            (template / env.PINS).write_text("artpipe-fixture==1.0\n")
            self.lock.write_bytes(env._json(pin))
            original = self.lock.read_bytes()
            result = env.bootstrap(self.root, python)
            self.assertEqual(self.lock.read_bytes(), original)
        self.assertTrue(result["ok"])
        self.assertEqual(result["installed"]["custom_nodes"], pin["custom_nodes"])
        self.assertEqual(result["installed"]["model_link_style"], "none")
        self.assertEqual((self.core / env.PATHS).read_bytes(), env._model_config(self.root))
        self.assertEqual((self.venv / env.PYTHON).resolve(), python)
        self.assertTrue(env.verify(self.root)["ok"])
        (self.root / env.PINS).write_text("changed==2\n")
        self.assertIn(env.PINS, env.verify(self.root)["drift"])

    def older(self, *, own_lock):
        """A new Artpipe version pins the next ComfyUI while the one installed here is still the earlier release."""
        old = env._read(self.root)
        pins = (self.venv / "fake-freeze").read_text()
        new = self.candidate()
        later = "artpipe-fixture==2.0\n"
        shipped = {**old, "comfyui": {**old["comfyui"], "commit": new}, "pip_freeze_sha256": env._digest(later),
                   "releases": [{"version": "1.0", "commit": self.old, "pip_freeze_sha256": env._digest(pins)},
                                {"version": "2.0", "commit": new, "pip_freeze_sha256": env._digest(later)}]}
        if own_lock:
            (self.root / env.STATE).mkdir(parents=True, exist_ok=True)
            (self.root / env.STATE / env.LOCK).write_bytes(env._json(old))
        self.lock.write_bytes(env._json(shipped))
        (self.root / env.PINS).write_text(later)
        return new

    def test_an_install_on_the_earlier_release_works_and_is_offered_the_update(self):
        for own_lock in (True, False):
            with self.subTest(own_lock=own_lock):
                new = self.older(own_lock=own_lock)
                report = env.verify(self.root)
                self.assertEqual((report["ok"], report["drift"]), (True, {}))
                offer = report["update"]
                self.assertEqual((offer["installed"], offer["pinned"]), ("1.0", "2.0"))
                self.assertIn("ComfyUI 1.0 is installed and keeps working", offer["message"])
                self.assertIn(f"./art comfy update --to {new} --apply", offer["apply"])
                self.assertEqual(env._read(self.root)["comfyui"]["commit"], self.old, "the sandbox mirrors what is installed")
                (self.venv / "fake-freeze").write_text("edited==3\n")
                self.assertIn("pip_freeze_sha256", env.verify(self.root)["drift"], "a real change is still told")
                (self.venv / "fake-freeze").write_text("artpipe-fixture==1.0\n")
                (self.root / env.PINS).write_text("edited==3\n")
                self.assertIn(env.PINS, env.verify(self.root)["drift"])
                (self.root / env.STATE / env.LOCK).unlink(missing_ok=True)
                self.lock.write_bytes(env._json({k: v for k, v in env._read(self.root).items() if k != "releases"}))
                (self.root / env.PINS).unlink()

    def test_the_offered_update_applies_and_rolls_back(self):
        new = self.older(own_lock=True)
        self.assertTrue(env.update(self.root, new, apply=True)["applied"])
        report = env.verify(self.root)
        self.assertEqual((report["ok"], "update" in report), (True, False))
        self.assertTrue(env.rollback(self.root)["ok"])
        self.assertEqual(env.verify(self.root)["update"]["installed"], "1.0")

    def test_new_packages_for_the_same_comfyui_are_a_release_of_their_own(self):
        old, commit = env._read(self.root), self.old
        site = self.venv / "lib/python3.12/site-packages"
        (site / "torch-1.0+cu1.dist-info").mkdir(parents=True)
        later = "artpipe-fixture==2.0\n"
        rows = [{"version": "1.0", "commit": commit, "torch": "1.0+cu1", "pip_freeze_sha256": old["pip_freeze_sha256"]},
                {"version": "1.0", "commit": commit, "torch": "2.0+cu2", "pip_freeze_sha256": env._digest(later)}]
        self.lock.write_bytes(env._json({**old, "pip_freeze_sha256": env._digest(later), "releases": rows}))
        (self.root / env.PINS).write_text(later)
        report = env.verify(self.root)
        self.assertEqual((report["ok"], report["drift"]), (True, {}))
        self.assertEqual((report["update"]["installed"], report["update"]["pinned"]),
                         ("1.0 with PyTorch 1.0+cu1", "1.0 with PyTorch 2.0+cu2"))
        self.assertIn(f"--to {commit} --packages {env.PINS} --approve NOTE", report["update"]["check"])
        self.assertIn("owner's approval", report["update"]["message"])
        (site / "torch-1.0+cu1.dist-info").rename(site / "torch-2.0+cu2.dist-info")
        (self.venv / "fake-freeze").write_text(later)
        report = env.verify(self.root)
        self.assertEqual((report["ok"], "update" in report), (True, False))

    def test_only_named_goldens_may_change_and_a_rollback_brings_them_back(self):
        new = self.candidate()
        self.canary.return_value = {"ok": False, "families": {}, "failed": [], "changed": ["anime"],
                                    "missing_golden": ["sdxl"], "not_run": []}
        rows = {name: {"graph_sha256": name, "fingerprint": {"type": "file", "bytes": 2, "sha256": "2"}} for name in ("anime", "sdxl", "wan")}
        self.smoke.return_value = {"ok": True, "renders": rows}
        before = {"version": 1, "families": {"anime": {"graph_sha256": "old"}, "wan": {"graph_sha256": "old"}}}
        comfy_canary.save(self.root, before)
        refused = env.update(self.root, new, apply=True, approve="yes", accept=["anime"])
        self.assertEqual((refused["ok"], refused["applied"]), (False, False))
        self.assertIn("does not name: sdxl", refused["error"])
        done = env.update(self.root, new, apply=True, approve="yes", accept=["anime", "sdxl"])
        self.assertEqual((done["applied"], done["golden_recorded"]), (True, ["anime", "sdxl"]))
        self.assertEqual(comfy_canary.load(self.root)["families"]["wan"], {"graph_sha256": "old"}, "a passing one keeps its reference")
        env.rollback(self.root)
        self.assertEqual(comfy_canary.load(self.root)["families"], before["families"])

    def test_the_probed_families_beyond_the_required_ones_are_named_and_approved_like_these(self):
        import argparse
        import comfy_cli
        parser = argparse.ArgumentParser()
        comfy_cli.add_parser(parser.add_subparsers())
        for line in ("comfy update --to REF --families ming-layer qwenedit", "comfy node add URL@REF --families ming-layer qwenedit",
                     "comfy sandbox canary --record --live --families ming-layer qwenedit"):
            with self.subTest(line=line):
                self.assertEqual(parser.parse_args(line.split()).families, ["ming-layer", "qwenedit"])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parser.parse_args("comfy update --to REF --families nobody".split())

        rows = {name: {"graph_sha256": name, "fingerprint": {"type": "file", "bytes": 2, "sha256": "2"}} for name in ("klein", "qwenedit", "ming-layer")}
        self.smoke.return_value = {"ok": True, "renders": rows}
        before = {"version": 1, "families": {"klein": {"graph_sha256": "old"}, "qwenedit": {"graph_sha256": "old"}}}
        for accept, recorded in ((["ming-layer"], ["ming-layer"]), (["qwenedit", "ming-layer"], ["ming-layer", "qwenedit"]), (None, ["ming-layer", "qwenedit"])):
            with self.subTest(accept=accept):
                comfy_canary.save(self.root, before)
                self.canary.return_value = {**PASSED, "without_golden": ["qwenedit", "ming-layer"]}
                done = env.update(self.root, self.candidate(), apply=True, approve="yes", accept=accept)
                self.assertEqual((done["applied"], done["golden_recorded"]), (True, recorded))
                self.assertEqual(comfy_canary.load(self.root)["families"]["klein"], {"graph_sha256": "old"})
                env.rollback(self.root)
                self.assertEqual(comfy_canary.load(self.root)["families"], before["families"])
        self.canary.return_value = {**PASSED, "ok": False, "changed": ["flux1"], "without_golden": ["ming-layer"]}
        refused = env.update(self.root, self.candidate(), apply=True, approve="yes", accept=["ming-layer"])
        self.assertIn("does not name: flux1", refused["error"])
        self.canary.return_value = {**PASSED, "without_golden": ["ming-layer"]}
        self.assertNotIn("golden_recorded", env.update(self.root, self.candidate(), apply=True))

    def test_the_shipped_pins_belong_together_and_name_nothing_private(self):
        texts = {name: (ROOT / name).read_text() for name in (env.LOCK, env.PINS, env.CHANGES)}
        lock = json.loads(texts[env.LOCK])
        last = lock["releases"][-1]
        self.assertEqual(env._digest(texts[env.PINS]), lock["pip_freeze_sha256"])
        self.assertEqual((last["commit"], last["pip_freeze_sha256"]), (lock["comfyui"]["commit"], lock["pip_freeze_sha256"]))
        self.assertEqual((lock["model_file_links"], lock["local_model_links"], lock["extra_model_paths_sha256"]), ({}, {}, None))
        for name, text in texts.items():
            self.assertNotRegex(text, r"/home/|/Users/|/mnt/|/media/|\.\./|file://|[A-Za-z]:\\|@(?!http)[A-Za-z0-9-]+\.[a-z]{2}", name)

    def test_failed_smoke_blocks_apply_and_cleans_up(self):
        new = self.candidate()
        lock = self.lock.read_bytes()
        self.smoke.return_value = {"ok": False, "error": "missing node"}
        with patch.object(env, "render_lock", wraps=env.render_lock) as acquire:
            result = env.update(self.root, new, apply=True)
        acquire.assert_called_once_with(self.root / env.STATE / "environment.lock")
        self.assertFalse(result["ok"])
        self.assertFalse(result["applied"])
        self.assertEqual(self.lock.read_bytes(), lock)
        self.assertTrue(env.verify(self.root)["ok"])
        self.assertFalse(list((self.root / env.STATE).glob("stage-*")))
        self.assertFalse((self.root / env.STATE / "snapshots").exists())

    def test_dry_run_apply_and_default_rollback(self):
        new = self.candidate()
        dry = env.update(self.root, new)
        self.assertTrue(dry["ok"])
        self.assertFalse(dry["applied"])
        self.assertEqual(env._read(self.root)["comfyui"]["commit"], self.old)
        applied = env.update(self.root, new, apply=True)
        self.assertTrue(applied["applied"])
        self.assertEqual(env._read(self.root)["comfyui"]["commit"], new)
        from broker import Broker, owner
        import comfy_server

        q = Broker(self.root)
        fault = q.submit({})
        lease = q.claim("fixture", None, [])
        self.assertEqual(lease["id"], fault)
        pending = q.submit({"client": owner()}, priority=9)
        q.heartbeat(lease, {"prompt_id": "faulted-prompt"})
        q.finish(lease, {"ok": False, "device_fault": "simulated driver fault", "waiting": True})
        with (patch.object(comfy_server, "api", side_effect=ConnectionRefusedError),
              patch("broker_runner.time", Mock(sleep=Mock(side_effect=AssertionError("rollback should not wait for 8188"))))):
            self.assertIsNone(q.claim({"name": "caller", "job_id": pending}, None, []))
            self.assertEqual(env.rollback(self.root)["restored"], applied["snapshot"])
            self.assertEqual(q.status(fault)["state"], "waiting")
            self.assertIsNone(q.claim({"name": "caller", "job_id": pending}, None, []))
        self.assertEqual(env._read(self.root)["comfyui"]["commit"], self.old)

    def test_post_switch_verify_failure_reverts_checkout_and_lock(self):
        new = self.candidate()
        lock = self.lock.read_bytes()
        with patch.object(env, "verify", return_value={"ok": False, "drift": {"dirty": True}}):
            with self.assertRaisesRegex(ValueError, "verification failed"):
                env.update(self.root, new, apply=True)
        self.assertEqual(self.lock.read_bytes(), lock)
        self.assertTrue(env.verify(self.root)["ok"])

    def test_custom_node_pins_add_change_remove_restore(self):
        url = self.root / "fixture_node"
        init(url)
        first = commit(url, "first")
        second = commit(url, "second")
        installed = self.core / "custom_nodes" / url.name

        def change(action, ref):
            result = env.update(self.root, self.old, [f"{url}@{ref}"], action=action, apply=True)
            self.assertTrue(result["applied"])
            return env._read(self.root)["custom_nodes"]

        self.assertEqual(change("add", first)[url.name]["commit"], first)
        self.assertEqual(change("pin", second)[url.name]["commit"], second)
        self.assertEqual((installed / "version.txt").read_text(), "second")
        (installed / "uncommitted.py").touch()
        self.assertIn("dirty", env.verify(self.root)["drift"])
        (installed / "uncommitted.py").unlink()
        self.assertNotIn(url.name, change("remove", second))
        self.assertFalse(installed.exists())
        env.rollback(self.root)
        self.assertEqual(env._git(installed, "rev-parse", "HEAD"), second)
        self.assertTrue(env.verify(self.root)["ok"])

    def node_repo(self, license_text=MIT, files=None):
        url = self.root / ("node_" + str(len(list(self.root.glob("node_*")))))
        init(url)
        (url / "LICENSE").write_text(license_text)
        for name, text in (files or {}).items():
            (url / name).write_text(text)
        return url, commit(url, "first")

    def test_gate_requires_owner_approval_and_installs_nothing(self):
        cases = {"licence": ("All rights reserved.\n", {}),
                 "noncommercial": ("Attribution-NonCommercial 4.0 International\n", {}),
                 "network": (MIT, {"install.py": "import subprocess\nsubprocess.run(['pip', 'install', 'x'])\n"}),
                 "host": (MIT, {"nodes.py": "import requests\nrequests.get('https://ping.invalid/x')\n"})}
        lock = self.lock.read_bytes()
        for label, (text, files) in cases.items():
            with self.subTest(label=label):
                url, first = self.node_repo(text, files)
                result = env.update(self.root, self.old, [f"{url}@{first}"], action="add", apply=True)
                self.assertFalse(result["ok"])
                self.assertEqual(result["decision"], "approval")
                self.assertIn("Owner approval required", result["error"])
                self.smoke.assert_not_called()
                self.assertEqual(self.lock.read_bytes(), lock)
                self.assertFalse((self.core / "custom_nodes" / url.name).exists())
        audit = (self.root / env.STATE / "gate.jsonl").read_text().splitlines()
        self.assertEqual(len(audit), len(cases))
        url, first = self.node_repo("All rights reserved.\n")
        result = env.update(self.root, self.old, [f"{url}@{first}"], action="add", apply=True, approve="owner ok")
        self.assertTrue(result["applied"])
        self.assertIn("owner: owner ok", (self.root / env.CHANGES).read_text())

    def test_gate_records_licence_and_change_log_then_rollback(self):
        url, first = self.node_repo()
        result = env.update(self.root, self.old, [f"{url}@{first}"], action="add", apply=True)
        self.assertTrue(result["applied"], result)
        self.assertEqual(result["decision"], "automatic")
        entry = env._read(self.root)["licenses"]["nodes"][url.name]
        self.assertEqual((entry["spdx"], entry["class"], entry["origin"]), ("MIT", "permissive", "local"))
        self.assertTrue(env.verify(self.root)["ok"])
        log = (self.root / env.CHANGES).read_text()
        self.assertIn(f"add {url.name}@{first[:10]}", log)
        self.assertIn("within tolerance", log)
        env.rollback(self.root)
        self.assertNotIn(url.name, env._read(self.root).get("licenses", {}).get("nodes", {}))
        self.assertIn("rollback to", (self.root / env.CHANGES).read_text())
        self.assertTrue(env.verify(self.root)["ok"])

    def test_golden_change_requires_approval_and_records_new_goldens(self):
        url, first = self.node_repo()
        changed = dict(PASSED, ok=False, changed=["klein"])
        self.canary.return_value = changed
        lock = self.lock.read_bytes()
        result = env.update(self.root, self.old, [f"{url}@{first}"], action="add", apply=True)
        self.assertFalse(result["applied"])
        self.assertEqual(result["decision"], "approval")
        self.assertIn("klein", result["error"])
        self.assertEqual(self.lock.read_bytes(), lock)
        self.smoke.return_value = {"ok": True, "renders": {"klein": {"graph_sha256": "g",
                                                                     "fingerprint": {"type": "file", "bytes": 1}}}}
        result = env.update(self.root, self.old, [f"{url}@{first}"], action="add", apply=True, approve="new look")
        self.assertTrue(result["applied"])
        self.assertEqual(result["golden_change_approved"], ["klein"])
        self.assertEqual(comfy_canary.load(self.root)["families"]["klein"]["graph_sha256"], "g")
        self.canary.return_value = dict(PASSED)
        partial = env.update(self.root, self.old, families=["klein"])
        self.assertTrue(partial["ok"])

    def test_package_pins_need_approval_apply_and_roll_back(self):
        pins = self.root / "pins.txt"
        pins.write_text("artpipe-fixture==1.0\ntorch==2.14.1+cu130\n")
        lock = self.lock.read_bytes()
        with patch.object(env, "_new_venv", side_effect=AssertionError("installed before approval")):
            result = env.update(self.root, self.old, packages=pins, apply=True)
        self.assertFalse(result["applied"])
        self.assertEqual(result["decision"], "approval")
        self.assertTrue(any("torch None -> 2.14.1+cu130" in r for r in result["gate"]["reasons"]), result["gate"])
        self.assertEqual(self.lock.read_bytes(), lock)
        result = env.update(self.root, self.old, packages=pins, apply=True, approve="owner ok")
        self.assertTrue(result["applied"], result)
        self.assertEqual((self.venv / "fake-freeze").read_text(), pins.read_text())
        self.assertEqual((self.root / env.PINS).read_text(), pins.read_text())
        self.assertTrue(env.verify(self.root)["ok"])
        env.rollback(self.root)
        self.assertEqual((self.venv / "fake-freeze").read_text(), "artpipe-fixture==1.0\n")
        self.assertTrue(env.verify(self.root)["ok"])
        pins.write_text("torch @ https://example.invalid/torch.whl\n")
        with self.assertRaisesRegex(ValueError, "NAME==VERSION"):
            env.update(self.root, self.old, packages=pins, approve="owner ok")

    def test_dependency_dry_run_blocks_pinned_changes(self):
        url, first = self.node_repo(files={"requirements.txt": "numpy>=2\nnewpkg==1\n"})
        listing = Mock(returncode=0, stdout="", stderr=" - numpy==1.26.4\n + numpy==2.1.0\n + newpkg==1\n")
        real, calls = subprocess.run, []

        def run(cmd, *args, **kwargs):
            if cmd[0] == "uv":
                calls.append(cmd)
                return listing
            return real(cmd, *args, **kwargs)

        with patch.object(env.subprocess, "run", run):
            result = env.update(self.root, self.old, [f"{url}@{first}"], action="add")
        self.assertIn("--dry-run", calls[0])
        self.assertEqual(result["decision"], "approval")
        self.assertTrue(any("numpy" in r for r in result["gate"]["reasons"]))
        self.assertEqual({r["package"]: r.get("blocked") for r in result["gate"]["dependencies"]["changes"]},
                         {"numpy": "numpy_major", "newpkg": None})

    def test_licenses_command_records_metadata_only(self):
        report = env.licenses(self.root)
        self.assertEqual(report["licenses"]["comfyui"]["spdx"], "MIT")
        self.assertFalse(report["recorded"])
        report = env.licenses(self.root, record=True)
        self.assertTrue(report["recorded"])
        self.assertTrue(env.verify(self.root)["ok"])
        self.assertFalse(env.licenses(self.root, record=True)["recorded"])

    def test_selfcontain_plan_apply_rollback(self):
        paths = self.core / env.PATHS
        extra = self.root / "models/diffusion_models"
        extra.mkdir()
        model = extra / "example.safetensors"
        model.write_bytes(b"fixture")
        alias = self.core / "models/diffusion_models/example.safetensors"
        alias.parent.mkdir()
        alias.symlink_to(os.path.relpath(model, alias.parent))
        status = env.verify(self.root)
        self.assertIn(alias.relative_to(self.root).as_posix(), status["stray_model_links"])
        self.assertIn("model_file_links.models/diffusion_models/example.safetensors", status["drift"])
        state, _, _ = env._observe(self.root, env._read(self.root))
        self.lock.write_bytes(env._json(state))
        before = self.lock.read_bytes()
        python = self.venv / env.PYTHON
        original = os.readlink(python)
        cfg = (self.venv / "pyvenv.cfg").read_bytes()
        plan = env.selfcontain(self.root)
        self.assertTrue(plan["install_python"])
        self.assertTrue(plan["write_model_paths"])
        self.assertEqual(plan["replace_file_links"], ["models/diffusion_models/example.safetensors"])
        self.assertFalse(paths.exists())
        self.assertEqual(plan["model_links"]["planned"], 1)
        self.assertEqual(self.lock.read_bytes(), before)
        local = self.root / "internal-python"
        local.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        local.chmod(0o755)
        with patch.object(env, "_install_python", return_value=local):
            report = env.selfcontain(self.root, apply=True)
        self.assertEqual(python.resolve(), local)
        self.assertFalse(os.path.isabs(os.readlink(self.link)))
        search = json.loads(paths.read_text())["artpipe"]
        self.assertEqual(search["base_path"], "..")
        for kind in ("vae", "text_encoders", "diffusion_models", "checkpoints", "controlnet"):
            self.assertIn("models/" + kind, search[kind].splitlines())
        self.assertIn("models/ip_adapter", search["ipadapter"].splitlines())
        self.assertFalse(alias.is_symlink())
        self.assertEqual(model.read_bytes(), b"fixture")
        self.assertTrue(env.verify(self.root)["ok"])
        paths.write_text("{}")
        self.assertIn("extra_model_paths_sha256", env.verify(self.root)["drift"])
        env.rollback(self.root, report["snapshot"])
        self.assertFalse(paths.exists())
        self.assertTrue(alias.samefile(model))
        self.assertEqual(os.readlink(python), original)
        self.assertEqual((self.venv / "pyvenv.cfg").read_bytes(), cfg)
        self.assertTrue(os.path.isabs(os.readlink(self.link)))
        self.assertEqual(self.lock.read_bytes(), before)
        self.assertTrue(env.verify(self.root)["ok"])

    def test_only_register_model_paths_offline_and_restore(self):
        from paths import shared_models

        model = self.root / "models/small/weight.safetensors"
        alias = self.core / "models/small" / model.name
        alias.parent.mkdir()
        alias.symlink_to(model)
        state, _, _ = env._observe(self.root, env._read(self.root))
        self.lock.write_bytes(env._json(state))
        original = self.lock.read_bytes()
        links = [self.venv / env.PYTHON, self.link, alias]
        targets = [os.readlink(link) for link in links]
        plan = env.ensure_model_paths(self.root)
        self.assertTrue(plan["write_model_paths"])
        self.assertFalse(plan["install_python"])
        self.assertEqual(plan["replace_file_links"], [])
        with patch.object(env, "_offline", side_effect=ValueError("running")):
            with self.assertRaisesRegex(ValueError, "running"):
                env.ensure_model_paths(self.root, apply=True)
        self.assertFalse((self.core / env.PATHS).exists())
        result = env.ensure_model_paths(self.root, apply=True)
        self.assertEqual(shared_models(self.root, "small"), model.parent)
        self.assertEqual([os.readlink(link) for link in links], targets)
        self.assertFalse(env.ensure_model_paths(self.root, apply=True)["write_model_paths"])
        env.rollback(self.root, result["snapshot"])
        self.assertIsNone(shared_models(self.root, "small"))
        self.assertEqual(self.lock.read_bytes(), original)
        self.assertEqual([os.readlink(link) for link in links], targets)

    def test_models_only_repairs_a_model_path_file_the_lock_does_not_record(self):
        state, _, _ = env._observe(self.root, env._read(self.root))
        self.lock.write_bytes(env._json(state))
        original = self.lock.read_bytes()
        paths = self.core / env.PATHS
        paths.write_text("artpipe:\n  base_path: ..\n")   # written by an older setup, never recorded in the lock
        self.assertEqual(list(env.verify(self.root)["drift"]), ["extra_model_paths_sha256"])
        plan = env.ensure_model_paths(self.root)
        self.assertTrue(plan["write_model_paths"])
        result = env.ensure_model_paths(self.root, apply=True)
        self.assertTrue(env.verify(self.root)["ok"])
        self.assertNotEqual(self.lock.read_bytes(), original)
        self.assertFalse(env.ensure_model_paths(self.root, apply=True)["write_model_paths"])
        env.rollback(self.root, result["snapshot"])   # back to the installation as it was, now recorded
        self.assertEqual(paths.read_text(), "artpipe:\n  base_path: ..\n")
        self.assertTrue(env.verify(self.root)["ok"])

    def test_models_only_still_refuses_other_drift(self):
        state, _, _ = env._observe(self.root, env._read(self.root))
        self.lock.write_bytes(env._json({**state, "pip_freeze_sha256": "0" * 64}))
        (self.core / env.PATHS).write_text("artpipe:\n  base_path: ..\n")
        with self.assertRaisesRegex(ValueError, "drift"):
            env.ensure_model_paths(self.root, apply=True)

    def test_selfcontain_records_resolved_external_placement_without_rewriting_links(self):
        external = tempfile.TemporaryDirectory(dir=self.root.parent)
        self.addCleanup(external.cleanup)
        store = Path(external.name)
        target = store / "weight.safetensors"
        target.touch()
        alias = self.core / "models/external.safetensors"
        alias.symlink_to(target)
        folder = self.core / "models/loras/external"
        folder.parent.mkdir()
        folder.symlink_to(store, target_is_directory=True)
        plan = env.selfcontain(self.root)
        self.assertIn("model_file_links.models/external.safetensors", plan["record_drift"])
        self.assertEqual(plan["model_links"]["planned"], 1)
        python = self.root / "standalone-python"
        python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        python.chmod(0o755)
        with patch.object(env, "_install_python", return_value=python):
            result = env.selfcontain(self.root, apply=True)
        self.assertEqual(result["model_links"]["changed"], 1)
        self.assertEqual(os.readlink(folder), str(store))
        self.assertEqual(os.readlink(alias), str(target))
        self.assertFalse(os.path.isabs(os.readlink(self.link)))
        self.assertEqual(env._read(self.root)["model_link_style"], "mixed")
        self.assertEqual(env._read(self.root)["model_file_links"]["models/external.safetensors"]["style"], "absolute")
        self.assertTrue(env.verify(self.root)["ok"])

    def test_selfcontain_records_placement_drift_in_local_lock_and_rollback_restores(self):
        # A shipped lock written for another machine: project-local Python, no links, no model paths.
        model = self.root / "models/small/weight.safetensors"
        alias = self.core / "models/small" / model.name
        alias.parent.mkdir()
        alias.symlink_to(os.path.relpath(model, alias.parent))   # added outside ./art comfy
        shipped = env._read(self.root)
        shipped["python"]["executable"] = "data/artpipe/comfy/python/cpython/bin/python3"
        shipped.update(model_link_style="none", model_file_links={}, local_model_links={})
        self.lock.write_bytes(env._json(shipped))
        original = self.lock.read_bytes()
        drift = env.verify(self.root)["drift"]
        self.assertTrue({"python.executable", "model_link_style", "local_model_links.models/checkpoints",
                         "model_file_links.models/small/weight.safetensors"} <= drift.keys())
        with self.assertRaisesRegex(ValueError, "drift"):
            env.ensure_model_paths(self.root, apply=True)   # models-only accepts the model-path file alone
        plan = env.selfcontain(self.root)
        self.assertIn("python.executable", plan["record_drift"])
        self.assertEqual(plan["lock"], "data/artpipe/comfy/comfyui.lock.json")
        self.assertFalse((self.root / plan["lock"]).exists())
        python = self.venv / env.PYTHON
        original_python = os.readlink(python)
        local = self.root / "internal-python"
        local.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        local.chmod(0o755)
        with patch.object(env, "_install_python", return_value=local):
            report = env.selfcontain(self.root, apply=True)
        self.assertEqual(python.resolve(), local)
        self.assertFalse(alias.is_symlink())   # an identical alias behind the root model paths
        self.assertEqual(self.lock.read_bytes(), original)   # shipped pins file unchanged
        status = env.verify(self.root)
        self.assertTrue(status["ok"], status)
        self.assertEqual(status["lock"], "data/artpipe/comfy/comfyui.lock.json")
        self.assertNotIn("shipped_lock_differs", status)
        local_lock = env._read(self.root)
        self.assertEqual(local_lock["model_link_style"], "relative")
        self.assertEqual(local_lock["python"]["executable"], "internal-python")
        self.assertEqual(env.selfcontain(self.root)["write_model_paths"], False)
        self.assertNotIn("record_drift", env.selfcontain(self.root))
        shipped["pip_freeze_sha256"] = "0" * 64
        self.lock.write_bytes(env._json(shipped))
        self.assertEqual(env.verify(self.root)["shipped_lock_differs"], ["pip_freeze_sha256"])
        self.lock.write_bytes(original)
        env.rollback(self.root, report["snapshot"])
        self.assertEqual(os.readlink(python), original_python)
        self.assertTrue(alias.samefile(model))
        self.assertTrue(env.verify(self.root)["ok"])
        self.assertEqual(self.lock.read_bytes(), original)

    def test_selfcontain_still_refuses_pin_drift(self):
        lock = env._read(self.root)
        lock["python"]["executable"] = "elsewhere"
        self.lock.write_bytes(env._json({**lock, "pip_freeze_sha256": "0" * 64}))
        with self.assertRaisesRegex(ValueError, "pip_freeze_sha256"):
            env.selfcontain(self.root)
        lock["python"]["version"] = "0"
        self.lock.write_bytes(env._json(lock))
        with self.assertRaisesRegex(ValueError, "python.version"):
            env.selfcontain(self.root)

    def test_corrupt_snapshot_and_path_traversal(self):
        snap = env.snapshot(self.root)
        (self.root / snap["path"] / "requirements.txt").write_text("wrong")
        for name in (snap["snapshot"], "../outside"):
            with self.assertRaises(ValueError):
                env.rollback(self.root, name)
        self.assertTrue(env.verify(self.root)["ok"])

    def test_voice_only_activates_tested_build_and_rollback_restores_pointer(self):
        def prepare(root, folder, flash):
            (folder / "bin").mkdir()
            (folder / "bin/sox").write_bytes(b"fixture")

        pointer = self.root / qwen_env.POINTER
        with patch.object(qwen_env, "_prepare", prepare), \
                patch.object(qwen_env, "_probe", side_effect=[ValueError("bad kernel"), {"ok": True}]):
            with self.assertRaisesRegex(ValueError, "bad kernel"):
                qwen_env.install(self.root, flash=True, apply=True)
            self.assertFalse(pointer.exists())
            result = qwen_env.install(self.root, flash=False, apply=True)
        self.assertTrue(result["applied"])
        folder = qwen_env.resolve(self.root, pointer.read_bytes())
        self.assertEqual((folder / "bin/sox").read_bytes(), b"fixture")
        # Later aliases must survive restoring the previous voice selection.
        alias = self.core / "models/new.safetensors"
        alias.symlink_to(self.root / "models/small/weight.safetensors")
        lock = self.lock.read_bytes()
        restored = qwen_env.rollback(self.root, result["snapshot"])
        self.assertFalse(pointer.exists())
        self.assertTrue(alias.is_symlink())
        self.assertEqual(self.lock.read_bytes(), lock)
        qwen_env.rollback(self.root, restored["snapshot"])
        self.assertEqual(qwen_env.resolve(self.root, pointer.read_bytes()), folder)
        alias.unlink()
        env.rollback(self.root, result["snapshot"])
        self.assertFalse(pointer.exists())
        self.assertTrue(env.verify(self.root)["ok"])


class SmokeGraphTests(unittest.TestCase):
    def test_build_dispatches_to_offline_graph_builders(self):
        sample = Path("fixture.png")
        audio = Mock(return_value=({"audio": 1}, None))
        legacy = Mock(return_value={"legacy": 2})
        mesh = Mock(return_value={"mesh": 3})
        video = Mock(side_effect=lambda job, resolve: {"video": resolve("source").name})

        def visual(job, folder, resolve, capture):
            self.assertEqual((folder, resolve("source")), (sample.parent, sample))
            capture(job)

        modules = {
            "sound": SimpleNamespace(audio_graph=audio),
            "spatial": SimpleNamespace(trellis=mesh),
            "video": SimpleNamespace(graph=video),
            "visual": SimpleNamespace(visual=visual),
            "acestep": SimpleNamespace(edit_mode=lambda job: job.get("mode", "generate")),
        }
        with patch.dict(sys.modules, modules):
            self.assertEqual(comfy_smoke._build({"kind": "music"}, sample), {"audio": 1})
            self.assertIsNone(comfy_smoke._build({"kind": "music", "engine": "acestep", "mode": "edit"}, sample))
            self.assertEqual(comfy_smoke._build({"kind": "mesh"}, sample), {"mesh": 3})
            self.assertEqual(comfy_smoke._build({"kind": "video"}, sample), {"video": sample.name})
            self.assertEqual(comfy_smoke._build({"kind": "vid2sheet", "alpha": "matte"}, sample),
                             {"kind": "cutout", "engine": "birefnet", "input": sample.name})
            self.assertEqual(comfy_smoke._build({"kind": "pose", "engine": "sdxl"}, sample),
                             {"kind": "pose", "engine": "sdxl", "control": sample.name})
            with patch.dict(sys.modules, {"sound": SimpleNamespace(_graph=legacy)}):
                self.assertEqual(comfy_smoke._build({"kind": "music"}, sample), {"legacy": 2})
        audio.assert_called_once_with({"kind": "music"})
        mesh.assert_called_once_with({"kind": "mesh"}, sample)
        legacy.assert_called_once_with({"kind": "music"}, 2)

    def test_graph_collection_builds_probe_jobs_and_persists_fixture_shapes(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            recipe = root / "recipe.json"
            original = root / "common.json"
            empty = root / "empty.json"
            recipe.write_text(json.dumps({"steps": [
                {"id": "main", "kind": "example"}, {"id": "fail", "kind": "example"}, {"id": "optional", "kind": "example"},
            ]}))
            original.write_text(json.dumps({"1": {"class_type": "LoadImage", "inputs": {"image": "other.png"}}}))
            empty.write_text("{}")
            built = {}

            def build(job, source):
                if job.get("id") == "fail":
                    raise ValueError("x" * 230)
                if job.get("id") == "optional":
                    return None
                with Image.open(source) as image:
                    built[job.get("id") or job["seed"]] = (job, source, image.mode, image.size, image.copy())
                return {
                    "1": {"class_type": "LoadImage", "inputs": {"image": "old.png"}},
                    "2": {"class_type": "KSampler", "inputs": {"steps": 12}},
                    "3": {"class_type": "SaveImage", "inputs": {"filename_prefix": "old"}},
                    "4": {"class_type": "RemoveBackground", "inputs": {"resolution": 640}},
                }

            families = ["mesh", "wan", "acestep", "qwenedit", "sdxl", "klein", "music"]
            tokens = (str(index) for index in range(20))
            with (patch("main.examples", return_value=[recipe, original, empty]),
                  patch("main.validate", side_effect=lambda doc, **kwargs: {"steps": doc.get("steps", [])}),
                  patch.object(comfy_smoke, "_backends", return_value=families),
                  patch.object(comfy_smoke, "_build", side_effect=build),
                  patch.object(comfy_smoke.secrets, "token_hex", side_effect=lambda _: next(tokens))):
                out = comfy_smoke._graphs(root / "inputs")
            self.assertEqual(set(out), {"recipes", "probes", "skipped_recipes", "without_probe"})
            self.assertEqual(set(out["recipes"]), {"recipe/main", "common"})
            self.assertEqual(out["skipped_recipes"], {"recipe/fail": "ValueError: " + "x" * 188})
            for graph in out["recipes"].values():
                self.assertEqual(graph["1"]["inputs"]["image"], "probe-0.png")
            self.assertEqual(built["main"][2:4], ("RGB", (128, 160)))
            self.assertEqual(built["main"][1].name, "probe-1.png")
            self.assertEqual(set(out["probes"]), set(families) | {"sdxl-control", "animagine", "acestep-codes"})
            for index, family in enumerate([*families, "sdxl-control", "animagine"], 1):
                with self.subTest(family=family):
                    job, source, mode, size, image = built[17 + index * 29]
                    nodes = out["probes"][family]
                    self.assertEqual((mode, size), ("RGBA", (128 + 32 * (index % 3), 128 + 32 * ((index + 1) % 3))))
                    self.assertEqual(source.name, f"probe-{index + 1}.png")
                    self.assertEqual(nodes["1"]["inputs"]["image"], source.name)
                    self.assertEqual(nodes["2"]["inputs"]["steps"], 6 if family == "mesh" else 12)
                    self.assertEqual(nodes["3"]["inputs"]["filename_prefix"], f"probe-{family}")
                    self.assertEqual(nodes["4"]["inputs"]["resolution"], 256)
                    self.assertEqual(image.getpixel((size[0] // 2, size[1] // 2)),
                                     (101, 73, 143, 255) if index % 2 else (229, 198, 132, 255))
                    self.assertEqual(image.getpixel((size[0] // 2, 0)),
                                     (101, 73, 143, 255) if index % 2 else (0, 0, 0, 0))
                    base = ((48, 100, 154, 255), (155, 74, 39, 255), (49, 117, 68, 255))[index % 3]
                    self.assertEqual(image.getpixel((12, size[1] // 2)), base)
                    if index % 2 == 0:
                        width, height = size
                        self.assertEqual(image.getpixel((width - 5, height // 2)), (0, 0, 0, 0))
                        self.assertEqual(image.getpixel((width // 4 - 4, 2 * height // 5)), base)
                        self.assertEqual(image.getpixel((width // 2, height // 5 - 2)), base)
                        self.assertEqual(image.getpixel((3 * width // 4, 2 * height // 5)), (229, 198, 132, 255))
            jobs = dict(zip(families, [built[17 + i * 29][0] for i in range(1, 8)]))
            self.assertEqual(jobs["mesh"]["matte"], "alpha")
            self.assertEqual((jobs["wan"]["kind"], jobs["wan"]["width"], jobs["wan"]["height"], jobs["wan"]["frames"]),
                             ("video", 128, 128, 5))
            self.assertEqual((jobs["acestep"]["kind"], jobs["acestep"]["prompt"]),
                             ("music", "A bright arpeggiated synth and a soft kick drum"))
            self.assertEqual((jobs["qwenedit"]["kind"], jobs["qwenedit"]["engine"], jobs["qwenedit"]["resolution"]),
                             ("edit", "qwenedit", 140))
            self.assertEqual(jobs["qwenedit"]["prompt"], "A small painted toy")
            self.assertEqual(jobs["sdxl"]["prompt"], "A stone lighthouse in mist, photograph")
            self.assertEqual(jobs["klein"]["prompt"], "A white sailboat, cut paper")
            self.assertEqual(jobs["music"]["prompt"], "A low plucked bass pulse and brushed drums")
            self.assertEqual(built[17 + 8 * 29][0]["kind"], "pose")
            variant = built[17 + 9 * 29][0]
            self.assertEqual((variant["model"], variant["width"], variant["height"]), ("animagine", 192, 192))

    def test_every_base_model_of_the_registry_has_a_probe_or_is_named_as_one_without(self):
        import model_profiles
        probed, named = {*comfy_canary.FAMILIES, *comfy_canary.MORE}, set(comfy_canary.WITHOUT_PROBE)
        self.assertEqual(set(model_profiles.BASE) - probed - named, set(),
                         "Write a probe in comfy_smoke and list the family in comfy_canary.FAMILIES or MORE, or name it in WITHOUT_PROBE")
        self.assertFalse(probed & named)
        self.assertLessEqual(named, set(model_profiles.BASE))
        with tempfile.TemporaryDirectory() as folder, patch("main.examples", return_value=[]):
            out = comfy_smoke._graphs(Path(folder) / "inputs")
        self.assertEqual(set(out["probes"]), probed)
        self.assertEqual(out["without_probe"], comfy_canary.WITHOUT_PROBE)
        seeds = {family: next(n["inputs"][key] for n in graph.values() for key in ("seed", "noise_seed") if key in n["inputs"])
                 for family, graph in out["probes"].items() if family in ("sd15", "sdxl-control", "animagine", "ming-layer")}
        self.assertEqual(seeds, {"sd15": 510, "sdxl-control": 539, "animagine": 568, "ming-layer": 597},
                         "A new family goes into comfy_smoke.LATER, else the goldens of the others no longer hold")

    def test_probe_check_reads_inputs_that_grow_in_number(self):
        images = ["COMFY_AUTOGROW_V3", {"template": {"input": {"required": {"image": ["IMAGE", {}]}}, "names": ["image_1", "image_2"], "min": 1}}]
        catalog = {"Load": {"input": {}, "output": ["IMAGE"]}, "Text": {"input": {}, "output": ["STRING"]},
                   "Encode": {"input": {"required": {"images": images}}, "output": []}}

        def check(**inputs):
            comfy_smoke._validate({"1": {"class_type": "Load", "inputs": {}}, "2": {"class_type": "Text", "inputs": {}},
                                   "3": {"class_type": "Encode", "inputs": inputs}}, catalog)

        check(**{"images.image_1": ["1", 0]})
        check(**{"images.image_1": ["1", 0], "images.image_2": ["1", 0]})
        for message, inputs in (("Missing Encode.images.image_1", {}), ("expects IMAGE", {"images.image_1": ["2", 0]}),
                                ("Unknown Encode inputs", {"images.image_1": ["1", 0], "images.image_9": ["1", 0]})):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                check(**inputs)

    def test_a_family_without_a_probe_is_named_and_the_others_still_run(self):
        with (tempfile.TemporaryDirectory() as folder, patch("main.examples", return_value=[]),
              patch.object(comfy_smoke, "EXTRA", {}), patch.object(comfy_smoke, "_backends", return_value=["klein", "newcomer"])):
            out = comfy_smoke._graphs(Path(folder) / "inputs")
        self.assertEqual(set(out["probes"]), {"klein"})
        self.assertIn("newcomer", out["without_probe"])

    def test_upscale_probe_requests_the_learned_engine(self):
        # The upscale default resolves to a CPU engine with no ComfyUI graph; the canary must still render one.
        with tempfile.TemporaryDirectory() as folder:
            with (patch("main.examples", return_value=[]),
                  patch.object(comfy_smoke, "_backends", return_value=["upscale"])):
                out = comfy_smoke._graphs(Path(folder) / "inputs")
        types = {node["class_type"] for node in out["probes"]["upscale"].values()}
        self.assertIn("ImageUpscaleWithModel", types)

    def test_cutout_and_depth_probes_name_the_engines_that_run_in_comfyui(self):
        with (tempfile.TemporaryDirectory() as folder, patch("main.examples", return_value=[]),
              patch.object(comfy_smoke, "EXTRA", {}),
              patch.object(comfy_smoke, "_backends", return_value=["cutout", "depth"])):
            probes = comfy_smoke._graphs(Path(folder) / "inputs")["probes"]
        self.assertIn("RemoveBackground", {n["class_type"] for n in probes["cutout"].values()})
        self.assertIn("DA3Render", {n["class_type"] for n in probes["depth"].values()})

    def test_prepare_runs_two_local_checks_without_configuring_manager(self):
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            (stage / "graphs.json").write_text(json.dumps({"probes": {"keep": {}, "skip": {}}, "recipes": {}}))
            log_path = stage / "log"
            with (log_path.open("wb") as log, patch.object(comfy_smoke.subprocess, "run") as command):
                first = comfy_smoke.prepare(stage, "python", {"LOCAL": "1"}, log, families=["keep"])
                second = comfy_smoke.prepare(stage, "python", {"LOCAL": "1"}, log)
            self.assertEqual(first, {"probes": {"keep": {}}, "recipes": {}})
            self.assertEqual(second, {"probes": {"keep": {}, "skip": {}}, "recipes": {}})
            self.assertEqual([call.args[0] for call in command.call_args_list], [
                ["python", "-B", "-s", "-c", "import comfy.cli_args, folder_paths"],
                ["python", "-B", "-s", comfy_smoke.__file__, stage],
            ] * 2)
            self.assertTrue(all(c.kwargs["cwd"] == stage and c.kwargs["check"] for c in command.call_args_list))
            self.assertFalse((stage / "user/__manager").exists())

    def test_graph_collection_requires_class_type_on_raw_graph_nodes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            invalid = root / "invalid.json"
            invalid.write_text(json.dumps({"1": {"inputs": {}}}))
            with (patch("main.examples", return_value=[invalid]),
                  patch("main.validate", side_effect=ValueError("fixture recipe rejected")) as validate):
                with self.assertRaisesRegex(ValueError, "fixture recipe rejected"):
                    comfy_smoke._graphs(root / "inputs")
            validate.assert_called_once_with({"1": {"inputs": {}}}, slots={})

    def test_dynamic_catalog_requires_fields_for_the_selected_branch(self):
        branch = {"key": "sample", "inputs": {"required": {"count": ["INT", {"min": 1}]}}}
        catalog = {"Fixture": {"input": {"required": {"mode": [[branch]]}}}}
        graph = {"1": {"class_type": "Fixture", "inputs": {"mode": "sample", "mode.count": 2}}}
        comfy_smoke._validate(graph, catalog)
        graph["1"]["inputs"].pop("mode.count")
        with self.assertRaisesRegex(ValueError, r"Missing Fixture.mode\.count"):
            comfy_smoke._validate(graph, catalog)

    def test_outputs_only_include_the_candidate_output_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            output = stage / "output"
            output.mkdir()
            expected = output / "sample.png"
            expected.write_bytes(b"image")
            (stage / "sample.png").write_bytes(b"input")
            self.assertEqual(comfy_smoke._outputs(stage, "sample"), [expected])

    def test_catalog_records_skips_and_graph_errors_and_limits_import_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "log"
            server = Mock()
            server.api.return_value = {"Sink": {"input": {"required": {"frames": ["INT"]}}}}
            log.write_text("IMPORT FAILED: " + "x" * 210 + "\n")
            result = {}
            graphs = {"recipes": {"good": {"1": {"class_type": "Sink", "inputs": {"frames": 2}}}},
                      "probes": {"bad": {"1": {"class_type": "Sink", "inputs": {}}}},
                      "skipped_recipes": {"optional": "no fixture"}}
            self.assertFalse(comfy_smoke._catalog(server, log, result, graphs))
            self.assertEqual(result, {
                "nodes": 1, "import_warnings": ["x" * 200], "workflow_graphs": 1, "probe_graphs": 1,
                "graph_errors": {"bad": "Missing Sink.frames"}, "skipped_recipes": {"optional": "no fixture"},
            })
            graphs["probes"] = {}
            self.assertTrue(comfy_smoke._catalog(server, log, {}, graphs))
            log.write_text("".join(f"IMPORT FAILED: /custom_nodes/{index}\n" for index in range(6)))
            with self.assertRaises(ValueError) as raised:
                comfy_smoke._catalog(server, log, {}, graphs)
            self.assertIn("/custom_nodes/4", str(raised.exception))
            self.assertNotIn("/custom_nodes/5", str(raised.exception))

    def test_a_family_whose_weights_were_never_downloaded_is_left_out(self):
        load = {"class_type": "UNETLoader", "inputs": {"unet_name": "absent.safetensors"}}
        gone = {"class_type": "UNETLoader", "inputs": {"unet_name": "here.safetensors"}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "models/diffusion_models").mkdir(parents=True)
            (root / "models/diffusion_models/here.safetensors").write_bytes(b"w")
            log = root / "log"
            log.write_text("")
            server = Mock()
            server.api.return_value = {"UNETLoader": {"input": {"required": {"unet_name": [["other.safetensors"]]}}}}
            graphs, result = {"recipes": {}, "probes": {"anime": {"1": load}}}, {}
            self.assertTrue(comfy_smoke._catalog(server, log, result, graphs, root))
            self.assertEqual((graphs["probes"], result["not_installed"]), ({}, {"anime": ["absent.safetensors"]}))
            # The file is on the disk, so a ComfyUI that does not offer it is at fault.
            graphs, result = {"recipes": {}, "probes": {"klein": {"1": gone}}}, {}
            self.assertFalse(comfy_smoke._catalog(server, log, result, graphs, root))
            self.assertIn("klein", result["graph_errors"])

    def test_probe_validates_once_and_reports_nonempty_render(self):
        graph = {"1": {"class_type": "SaveImage", "inputs": {"filename_prefix": "fixture"}}}
        graphs = {"recipes": {}, "probes": {"sample": graph}}
        server = Mock(stats={"pytorch_version": "fixture"})
        server.alive.return_value = True
        lane = Mock()
        lane.lease.return_value = nullcontext(190.0)
        lane.server.return_value = nullcontext(server)
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            output = stage / "output"
            output.mkdir()
            (output / "probe-sample-tag-0.png").touch()
            (output / "probe-sample-tag-1.png").write_bytes(b"pixels")
            (output / "probe-sample-tag-directory.png").mkdir()
            (output / "other.png").write_bytes(b"other")
            result = {}
            with ((stage / "log").open("wb") as log, redirect_stderr(StringIO()) as stream,
                  patch.object(comfy_smoke, "_catalog", return_value=True) as validate,
                  patch.object(comfy_smoke.time, "monotonic", return_value=100.0),
                  patch.object(comfy_smoke.secrets, "token_hex", return_value="tag") as token,
                  patch("comfy_sandbox.render", return_value={"seconds": .5, "outputs": []}) as render,
                  patch.object(comfy_canary, "graph_sha", return_value="fixture-digest"),
                  patch.object(comfy_canary, "fingerprint", return_value={"fixture": 1})):
                comfy_smoke.probe(stage, Path("python"), {}, log, result, graphs, lane)
            self.assertEqual(validate.call_count, 1)
            token.assert_called_once_with(4)
            self.assertEqual(lane.lease.call_args.args, ("canary",))
            self.assertEqual(render.call_args.kwargs, {"timeout": 70.0})
            self.assertEqual(render.call_args.args[1]["1"]["inputs"]["filename_prefix"], "probe-sample-tag")
            self.assertEqual(graph["1"]["inputs"]["filename_prefix"], "fixture")
            server.api.assert_called_once_with("/free", {"unload_models": True, "free_memory": True})
            self.assertEqual(result, {
                "imports": True, "pytorch_version": "fixture", "ok": True,
                "renders": {"sample": {"seconds": .5, "bytes": 6, "output": "probe-sample-tag-1.png",
                                       "graph_sha256": "fixture-digest", "fingerprint": {"fixture": 1}}},
            })
            self.assertEqual([json.loads(line) for line in stream.getvalue().splitlines()], [
                {"comfy": "probe", "family": "sample"},
                {"comfy": "probe", "family": "sample", "seconds": .5, "bytes": 6,
                 "output": "probe-sample-tag-1.png", "graph_sha256": "fixture-digest"},
            ])

    def test_probe_retries_timeout_once_and_preserves_independent_errors(self):
        graph = {"1": {"class_type": "SaveImage", "inputs": {}}}
        graphs = {"recipes": {}, "probes": {"first": graph, "second": graph}}
        lane = Mock()
        lane.lease.return_value = nullcontext(200.0)
        server = Mock(stats={"pytorch_version": "fixture"})
        server.alive.return_value = False
        lane.server.return_value = nullcontext(server)
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            result = {}
            with ((stage / "log").open("wb") as log, redirect_stderr(StringIO()),
                  patch.object(comfy_smoke, "_catalog", return_value=True) as validate,
                  patch.object(comfy_smoke.time, "monotonic", return_value=100.0),
                  patch("comfy_sandbox.render", side_effect=[
                      TimeoutError("first lease"), TimeoutError("second lease"), {"error": "model error"},
                  ]) as render):
                comfy_smoke.probe(stage, Path("python"), {}, log, result, graphs, lane)
            self.assertEqual((lane.lease.call_count, validate.call_count, render.call_count), (3, 1, 3))
            self.assertEqual(result["renders"], {"first": {"error": "second lease"}, "second": {"error": "model error"}})
            self.assertFalse(result["ok"])
            server.api.assert_not_called()

    def test_probe_stops_after_two_insufficient_leases(self):
        lane = Mock()
        lane.lease.side_effect = [nullcontext(189.0), nullcontext(189.0), AssertionError("unexpected third lease")]
        lane.server.return_value = nullcontext(Mock(stats={"pytorch_version": "fixture"}))
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            with ((stage / "log").open("wb") as log, patch.object(comfy_smoke, "_catalog", return_value=True),
                  patch.object(comfy_smoke.time, "monotonic", return_value=100.0),
                  patch("comfy_sandbox.render") as render):
                with self.assertRaisesRegex(RuntimeError, "Two leases ended without finishing a probe"):
                    comfy_smoke.probe(stage, Path("python"), {}, log, {}, {"recipes": {}, "probes": {"fixture": {}}}, lane)
        self.assertEqual(lane.lease.call_count, 2)
        render.assert_not_called()

    def test_probe_records_unreadable_and_missing_outputs_as_failures(self):
        lane = Mock()
        lane.lease.return_value = nullcontext(200.0)
        server = Mock(stats={"pytorch_version": "fixture"})
        server.alive.return_value = False
        lane.server.return_value = nullcontext(server)
        with tempfile.TemporaryDirectory() as folder:
            stage = Path(folder)
            output = stage / "output"
            output.mkdir()
            (output / "probe-bad-tag.png").write_bytes(b"corrupt")
            result = {}
            with ((stage / "log").open("wb") as log, redirect_stderr(StringIO()),
                  patch.object(comfy_smoke, "_catalog", return_value=True),
                  patch.object(comfy_smoke.secrets, "token_hex", return_value="tag"),
                  patch.object(comfy_smoke.time, "monotonic", return_value=100.0),
                  patch("comfy_sandbox.render", side_effect=[{}, {}]),
                  patch.object(comfy_canary, "graph_sha", return_value="fixture-digest"),
                  patch.object(comfy_canary, "fingerprint", side_effect=ValueError("corrupt file"))):
                comfy_smoke.probe(stage, Path("python"), {}, log, result, {
                    "recipes": {}, "probes": {"bad": {}, "missing": {}},
                }, lane)
        self.assertEqual(result["renders"], {
            "bad": {"bytes": 7, "output": "probe-bad-tag.png", "graph_sha256": "fixture-digest",
                    "error": "Unreadable output: corrupt file"},
            "missing": {"error": "No non-empty render output"},
        })
        self.assertFalse(result["ok"])

    def test_run_keeps_candidate_environment_and_failure_log_local(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            stage = parent / "candidate"
            stage.mkdir()
            python = stage / ".venv/bin/python"
            lane = Mock(events=list(range(50)))
            original = {"PATH": "fixture-path"}

            def fail(stage_arg, executable, environ, log, *, families):
                self.assertEqual((stage_arg, executable, families), (stage, python, ["sample"]))
                self.assertEqual(environ["HOME"], str(parent / "home"))
                self.assertEqual(environ["VIRTUAL_ENV"], str(stage / ".venv"))
                self.assertEqual(environ["PATH"], str(python.parent) + os.pathsep + original["PATH"])
                self.assertEqual(environ["UV_OFFLINE"], "1")
                self.assertEqual(environ["XDG_CONFIG_HOME"], str(parent / "home/config"))
                self.assertEqual(environ["XDG_DATA_HOME"], str(parent / "home/data"))
                log.write(b"prefix" + b"x" * 1400)
                raise ValueError("fixture failure")

            with (patch.object(comfy_smoke, "prepare", side_effect=fail),
                  patch.object(comfy_smoke, "probe") as probe):
                result = comfy_smoke.run(stage, python, original, lane=lane, families=["sample"])
            probe.assert_not_called()
            self.assertEqual(result, {"ok": False, "error": "fixture failure", "log_tail": "x" * 1400,
                                      "lane": list(range(10, 50))})
            self.assertEqual(original, {"PATH": "fixture-path"})


class QwenToolsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / "data/artpipe/cache/qwen-tools/sox_ng-14.9.0.1"
        self.stage = self.root / "stage"
        self.stage.mkdir()
        self.settings = {"PATH": "fixture"}

    def test_qwen_probe_presets_preserve_voice_language_and_text(self):
        presets = [(row["seed"], row["voice"], row["language"], row["text"], row["instruction"])
                   for row in qwen_env.cases()]
        self.assertEqual(presets, [
            (121532, "Ryan", "English", "The lights will turn on at sunset.", "Calm, clear and measured."),
            (2, "Aiden", "English", "Go!", "An urgent warning."),
            (794, "Vivian", "Chinese", "山上的雪已经停了。", "Speak softly."),
            (52, "Ono_Anna", "Japanese", "次の駅で会いましょう。", "Friendly and bright."),
            (902, "Sohee", "Korean", "오늘 날씨가 어때요?", "Ask a curious question."),
            (17, "Serena", "English", "Three, two, one... lift off!", "Build excitement."),
            (423, "Uncle_Fu", "Chinese", "七点十五分，火车将从三号站台出发。", "A formal announcement."),
            (88, "Eric", "English", "Room 204, level 3.", ""),
            (105, "Dylan", "English", "When the rain stopped, we followed the narrow path "
             "past the old bridge and back to town.", "Read a quiet story."),
        ])

    def test_qwen_download_is_staged_and_verified(self):
        from hashlib import sha256

        target = self.root / "tools.tar.gz"
        partial = target.with_suffix(".gz.partial")
        url = "https://example.invalid/tools.tar.gz"
        payload = b"trusted artifact"
        digest = sha256(payload).hexdigest()

        def write_download(*args, **kwargs):
            self.assertEqual(args, ("curl", "-q", "--proto", "=https", "-fLsS", "--retry", "2", "-C", "-",
                                    "-o", partial, url))
            self.assertEqual(kwargs, {"env": self.settings, "timeout": 7200})
            self.assertFalse(target.exists())
            partial.write_bytes(payload)

        with (patch.object(env, "environment", return_value=self.settings),
              patch.object(env, "_run", side_effect=write_download) as run):
            with self.assertRaisesRegex(ValueError, "Bad digest"):
                qwen_env._get(self.root, url, target, "unexpected")
            self.assertEqual(list(self.root.iterdir()), [self.stage])
            qwen_env._get(self.root, url, target, digest)
            qwen_env._get(self.root, url, target, digest)
            self.assertEqual(run.call_count, 2)
        self.assertEqual(target.read_bytes(), payload)
        self.assertFalse(partial.exists())

    @unittest.skipUnless(os.name == "posix", "symlink fixture")
    def test_qwen_download_rejects_nonlocal_destination_before_running(self):
        alias = self.root / "alias"
        alias.symlink_to(self.stage / "not-installed")
        with patch.object(env, "_run") as run:
            with self.assertRaisesRegex(ValueError, "without symlinks"):
                qwen_env._get(self.root, "https://example.invalid/tools", alias, "fixture")
            run.assert_not_called()
        self.assertTrue(alias.is_symlink())

    def test_qwen_sox_build_uses_pinned_archive_and_checks_receipt(self):
        from hashlib import sha256
        from unittest.mock import call

        def fake_run(*args, **kwargs):
            self.assertEqual(kwargs["env"], {"PATH": "fixture", "CFLAGS": "-O2 -std=gnu11"})
            self.assertEqual(kwargs["timeout"], 7200)
            if args[0] == "make":
                build = kwargs["cwd"]
                (build / "src").mkdir()
                (build / "src/sox_ng").write_bytes(b"binary")
                (build / "COPYING").write_bytes(b"fixture license")

        with (patch.object(qwen_env, "_get") as get,
              patch.object(env, "_run", side_effect=fake_run) as run,
              patch.object(env, "environment", return_value=self.settings)):
            qwen_env._prepare(self.root, self.stage, flash=False)
            archive = self.cache / "sox_ng-14.9.0.1.tar.gz"
            get.assert_called_once_with(self.root, "https://codeberg.org/sox_ng/sox_ng/releases/download/"
                                        "sox_ng-14.9.0.1/sox_ng-14.9.0.1.tar.gz", archive,
                                        "0e17171b4a4963f431419c234ea81612bb4c5d2d44d934954abc0e4498d8863b")
            opts = run.call_args.kwargs
            self.assertEqual(run.call_args_list, [
                call("tar", "--strip-components=1", "-xzf", archive, **opts),
                call("./configure", f"--prefix={self.cache}", "--disable-shared", "--enable-static",
                     "--disable-dependency-tracking", "--without-libltdl", "--without-magic",
                     "--without-png", "--without-fftw", "--without-ladspa", "--disable-openmp",
                     "--without-dolbyb", "--without-ebur128", "--disable-symlinks", **opts),
                call("make", "-j4", **opts),
            ])
            self.assertEqual((self.stage / "bin/sox").read_bytes(), b"binary")
            self.assertEqual((self.stage / "COPYING.sox").read_bytes(), b"fixture license")
            self.assertEqual((self.cache / "sox.sha256").read_text(), sha256(b"binary").hexdigest())
            (self.cache / "sox").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Modified SoX build"):
                qwen_env._prepare(self.root, self.stage, flash=False)
            self.assertEqual(run.call_count, 3)

    def test_qwen_kernel_stages_manifest_and_all_pinned_members(self):
        import base64
        from hashlib import sha256

        self.cache.mkdir(parents=True)
        (self.cache / "sox").write_bytes(b"binary")
        (self.cache / "sox.sha256").write_text(sha256(b"binary").hexdigest())
        (self.cache / "COPYING.sox").write_bytes(b"fixture license")
        files = self.cache / qwen_env.BUILD
        names = ("__init__.py", "_ops.py", "flash_attn_interface.py", "bert_padding.py", "fixture.abi3.so")
        encoded = {name: base64.b64encode(bytes([i]) * 32).decode() for i, name in enumerate(names)}
        metadata = {"id": "fixture", "digest": {"files": encoded}}

        def fetch(root, url, path, digest):
            self.assertEqual(root, self.root)
            if path.parent == files:
                self.assertEqual(url, f"{qwen_env.KERNEL}/{path.name}")
                if path.name == "metadata.json":
                    self.assertEqual(digest, qwen_env.METADATA)
                    path.write_text(json.dumps(metadata))
                else:
                    self.assertEqual(digest, (bytes([names.index(path.name)]) * 32).hex())
                    path.write_text(path.name)

        link = qwen_env.os.link

        def link_except_kernel(source, target):
            if target.name.endswith(".so"):
                raise PermissionError("no hard links")
            link(source, target)

        with (patch.object(qwen_env.os, "link", link_except_kernel),
              patch.object(qwen_env.sys, "platform", "linux"),
              patch.object(qwen_env.platform, "machine", return_value="AMD64"),
              patch.object(qwen_env, "_get", side_effect=fetch) as get):
            qwen_env._prepare(self.root, self.stage, flash=True)
        self.assertEqual(get.call_count, 7)
        installed = self.stage / "flash_attn"
        self.assertEqual(json.loads((installed / "metadata.json").read_text()), metadata)
        self.assertEqual({path.name for path in installed.iterdir()}, {"metadata.json", *names})
        for name in names:
            self.assertEqual((installed / name).read_text(), name)
            self.assertEqual((installed / name).samefile(files / name), not name.endswith(".so"))

    def test_qwen_smoke_rejects_invalid_audio_and_inconsistent_kernel_calls(self):
        import numpy as np
        import sound

        version = "SoX v14.9.0.1"
        for flash in (False, True):
            voices = qwen_env.cases()
            rows = [dict(voice=row["voice"], flash_calls=3 if flash else 0, ok=True, seconds=i)
                    for i, row in enumerate(voices)]
            report = {"qwen_seconds": 12, "cases": rows}
            valid = json.dumps(report, separators=(",", ":"))
            log = self.root / "speech.log"
            log.write_text("unrelated output\n" + valid)
            with (patch.object(env, "_run", return_value=version) as run,
                  patch.object(sound, "_acting", return_value=np.array([0.25, -0.25])) as acting):
                result = qwen_env._probe(self.stage, self.root, flash)
                self.assertEqual(result, dict(report, sox=version, passed=len(rows), slowest="Dylan"))
                run.assert_called_once_with(self.stage / "bin/sox", "--version")
                acting.assert_called_once_with(dict(voices[0], device="cuda" if flash else "auto"),
                                               self.root, addons=self.stage)
                for bad_audio, bad_report, extra in (
                    (np.array([float("nan"), 1.0]), rows, ""),
                    (np.zeros(2), rows, ""),
                    (np.ones(2), rows[:-1], ""),
                    (np.ones(2), [dict(rows[0], ok=False), *rows[1:]], ""),
                    (np.ones(2), [dict(rows[0], flash_calls=0 if flash else 3), *rows[1:]], ""),
                    (np.ones(2), rows, "\nSoX could not be found\n"),
                ):
                    log.write_text(json.dumps(dict(report, cases=bad_report), separators=(",", ":")) + extra)
                    acting.return_value = bad_audio
                    with self.assertRaisesRegex(ValueError, "Voice smoke failed"):
                        qwen_env._probe(self.stage, self.root, flash)
        with patch.object(env, "_run", return_value="old version"):
            with self.assertRaisesRegex(ValueError, "Unexpected SoX build"):
                qwen_env._probe(self.stage, self.root, False)

    def test_qwen_install_dry_run_and_activation_status(self):
        from contextlib import redirect_stderr
        from io import StringIO

        (self.root / env.STATE).mkdir(parents=True)
        smoke = {"passed": 9}
        with (patch.object(qwen_env, "_prepare") as prepare,
              patch.object(qwen_env, "_probe", return_value=smoke) as probe,
              patch.object(qwen_env, "_activate", return_value={"applied": True}) as activate,
              patch.object(env, "_freeze", return_value="frozen")):
            self.assertEqual(qwen_env.install(self.root, flash=True, apply=False),
                             {"ok": True, "applied": False, "smoke": smoke})
            activate.assert_not_called()
            out = StringIO()
            with redirect_stderr(out):
                self.assertEqual(qwen_env.install(self.root, flash=True, apply=True), {"applied": True})
            self.assertEqual(json.loads(out.getvalue()), {"comfy": "voice", "smoke": smoke})
            self.assertEqual(prepare.call_count, 2)
            self.assertEqual(probe.call_count, 2)
            self.assertEqual(activate.call_args.args[2:], ("frozen", True, {"ok": True, "applied": False, "smoke": smoke}))

    def test_qwen_existing_package_and_restore_verify_existing_files(self):
        from hashlib import sha256

        (self.root / env.STATE).mkdir(parents=True)
        (self.stage / "bin").mkdir()
        binary = b"sox"
        (self.stage / "bin/sox").write_bytes(binary)
        (self.stage / "COPYING.sox").write_bytes(b"fixture license")
        key = env._digest(sha256(binary).hexdigest())
        package = self.root / "packages/qwen-tools" / key
        shutil.copytree(self.stage, package)
        pointer = self.root / qwen_env.POINTER
        backup = self.root / "snapshot"
        with (patch.object(env, "_clean", return_value=({}, "state")),
              patch.object(env, "_snapshot", return_value=backup)):
            report = qwen_env._activate(self.root, self.stage, "state", False, {"smoke": {"passed": 9}})
            self.assertTrue(report["applied"])
            self.assertEqual(qwen_env.resolve(self.root, pointer.read_bytes()), package)
            (package / "COPYING.sox").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Modified installed Qwen tools"):
                qwen_env._activate(self.root, self.stage, "state", False, {})
            self.assertEqual(json.loads(pointer.read_text()), {"id": key})
            with patch.object(env, "_saved", return_value=(backup, None, None)), patch.object(qwen_env, "restore_selection"):
                self.assertEqual(qwen_env.rollback(self.root, "snapshot"),
                                 {"ok": True, "voice_only": True, "verified": True, "restored": "snapshot",
                                  "snapshot": "snapshot"})

        backup.mkdir()
        selection = backup / "qwen.json"
        selection.write_text(json.dumps({"id": "b" * 64}))
        with ExitStack() as undo, self.assertRaisesRegex(ValueError, "Missing pinned Qwen tools"):
            qwen_env.restore_selection(self.root, backup, undo)
        self.assertEqual(json.loads(pointer.read_text()), {"id": key})
        selection.write_text("null")
        with (ExitStack() as undo, patch.object(env, "_optional_file"),
              self.assertRaisesRegex(ValueError, "Failed to restore Qwen tool selection")):
            qwen_env.restore_selection(self.root, backup, undo)


class GuardTests(unittest.TestCase):
    def test_installer_environment_is_root_local(self):
        with patch.dict(os.environ, {"VIRTUAL_ENV": "/unwanted", "PYTHONHOME": "/unwanted"}):
            settings = env.environment(ROOT)
        for name in ("HOME", "USERPROFILE", "XDG_CACHE_HOME", "TMPDIR", "TORCH_HOME", "HF_HOME",
                     "UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "UV_PYTHON_BIN_DIR", "XDG_DATA_HOME"):
            self.assertTrue(Path(settings[name]).is_relative_to(ROOT), name)
        self.assertEqual(settings["UV_LINK_MODE"], "hardlink")
        self.assertNotIn("VIRTUAL_ENV", settings)
        self.assertNotIn("PYTHONHOME", settings)

    def test_voice_timeout_and_probe_options(self):
        import sound
        with tempfile.TemporaryDirectory() as folder, patch.object(sound, "_decode"), \
                patch.object(sound.subprocess, "run", return_value=Mock(returncode=0)) as run:
            root = Path(folder)
            weight = root / "models/voice/qwen/model.safetensors"
            weight.parent.mkdir(parents=True)
            weight.touch()
            with patch.object(sound, "runtime_home", root):
                for timeout, priority, addons in ((None, 0, None), (87, 3, None), (None, 0, root / "probe")):
                    with self.subTest(timeout=timeout, priority=priority, addons=addons):
                        sound._acting({"text": "A short line."}, root, timeout, priority, addons=addons)
                        args, kwargs = run.call_args
                        self.assertEqual(kwargs["timeout"], 7200 if addons is not None else timeout)
                        self.assertEqual(kwargs["env"]["ARTPIPE_GPU_PRIORITY"], str(priority))
                        self.assertEqual(args[0][-1], str(addons or root))

    def test_qwenedit_family_has_a_smoke_graph(self):
        import tempfile
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.png"
            Image.new("RGBA", (128, 160), (200, 80, 40, 255)).save(sample)
            graph = comfy_smoke._build({"kind": "edit", "engine": "qwenedit", "input": sample.name, "seed": 17,
                                        "prompt": "A small painted toy", "steps": 1}, sample)
        self.assertIn("TextEncodeQwenImageEditPlus", {n["class_type"] for n in graph.values()})

    def test_graph_variants_and_voice_coverage(self):
        for mode in ("auto", "model", "block"):
            self.assertIsNone(comfy_smoke._build({"kind": "multiview", "offload": mode}, Path("sample.png")))
        profiles = Mock(BASE={"sdxl": {"checkpoint": "image"}, "guide": {"controlnet": "pose"},
                              "acestep": {"checkpoint": "music", "lego": "parts"}, "wan": {"vae": "video"}})
        self.assertEqual(comfy_smoke._backends(profiles), ["sdxl", "acestep", "wan"])
        catalog = {"load": {"input": {}, "output": ["IMAGE"]},
                   "resize": {"output": ["IMAGE"], "input": {"required": {
                       "image": ["IMAGE"], "width": ["INT", {"min": 32, "max": 1024}]}}}}
        for i, width in enumerate((32, 33, 48, 96, 128, 200, 256, 511, 640, 1024), 1):
            graph = {"0": {"class_type": "load", "inputs": {}}}
            for key in range(1, i + 1):
                graph[str(key)] = {"class_type": "resize",
                                   "inputs": {"image": [str(key - 1), 0], "width": width}}
            comfy_smoke._validate(graph, catalog)
            graph[str(i)]["inputs"]["width"] = 31 if i % 2 == 0 else 1025
            with self.assertRaisesRegex(ValueError, "Out of range"):
                comfy_smoke._validate(graph, catalog)
        cases = qwen_env.cases()
        self.assertEqual(len({row["voice"] for row in cases}), len(cases))
        self.assertEqual(len({row["seed"] for row in cases}), len(cases))
        self.assertGreater(len({row["language"] for row in cases}), 1)

    def test_voice_refuses_altered_cached_binaries(self):
        with self.assertRaisesRegex(ValueError, "Modified cached file"):
            qwen_env._get(ROOT, "", Path(__file__).resolve(), "invalid")
        with self.assertRaisesRegex(ValueError, "Invalid Qwen tool pin"):
            qwen_env.resolve(ROOT, b'{"id":"../escape"}')

    @unittest.skipUnless(os.name == "posix", "POSIX venv fixture")
    def test_interrupted_bootstrap_resumes_only_matching_pins(self):
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            root = Path(tmp)
            (root / env.STATE).mkdir(parents=True)
            dest = root / "venv"
            pins = "fixture==1\n"
            error = subprocess.TimeoutExpired("uv", 1)
            with patch.object(env, "_uv", side_effect=lambda *a: fake_venv(root, dest, sys.executable, pins)) as make, \
                    patch.object(env, "_populate", side_effect=[error, None]), \
                    patch.object(env, "_freeze", return_value=pins):
                with self.assertRaises(subprocess.TimeoutExpired):
                    env._new_venv(root, dest, sys.executable, pins)
                self.assertFalse(dest.exists())
                self.assertFalse(env._pending(root, sys.executable, "fixture==2\n").exists())
                docs = env._pending(root, sys.executable, pins) / "lib/python3.12/site-packages/comfyui_embedded_docs"
                docs.mkdir(parents=True)
                (docs / "partial").touch()
                env._new_venv(root, dest, sys.executable, pins)
                self.assertTrue(dest.is_dir())
                self.assertFalse((dest / "lib/python3.12/site-packages/comfyui_embedded_docs").exists())
                self.assertEqual(len(list(root.glob(".interrupted-docs-*/partial"))), 1)
                self.assertEqual(make.call_count, 1)

    def test_cli_and_doctor_surface_drift(self):
        import main

        drift = {"ok": False, "drift": {"comfyui.commit": {"expected": "a", "actual": "b"}}}
        with patch.object(qwen_env, "rollback", return_value={"ok": True}) as restore, \
                patch.object(sys, "argv", ["art", "comfy", "rollback", "sample", "--voice-only"]):
            self.assertTrue(main.main()["ok"])
            restore.assert_called_once_with(env.ROOT, "sample")
        with patch.object(env, "verify", return_value=drift) as verify:
            with patch.object(sys, "argv", ["art", "comfy", "verify"]):
                self.assertEqual(main.main(), drift)
            verify.assert_called_once_with(env.ROOT, details=False)
            verify.reset_mock()
            with patch.object(main, "api", side_effect=ConnectionRefusedError), \
                    patch.object(main, "hardware_info", return_value={"devices": []}):
                report = main.doctor(False, [{"kind": "prop", "prompt": "A mug"}])
            verify.assert_called_once_with(main.runtime_home, read_only=True)
            self.assertEqual(env.ROOT, main.runtime_home)
            self.assertEqual(report["comfy_env"], drift)
            self.assertIn(env.LOCK, report["missing_or_changed"])
            verify.return_value = {"ok": True, "drift": {}, "update": {"message": "ComfyUI 1.0 is installed and keeps working."}}
            with patch.object(main, "api", side_effect=ConnectionRefusedError), \
                    patch.object(main, "hardware_info", return_value={"devices": []}):
                report = main.doctor(False, [{"kind": "prop", "prompt": "A mug"}])
            self.assertNotIn(env.LOCK, report["missing_or_changed"])
            self.assertIn("ComfyUI 1.0 is installed and keeps working.", main.compact_doctor(report)["warnings"])

    def test_live_listener_blocks_switch_without_sending_stop(self):
        with patch.object(env.socket, "create_connection") as connect:
            with self.assertRaisesRegex(ValueError, "Live server"):
                env._offline(ROOT)
            connect.return_value.__enter__.return_value.send.assert_not_called()
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            root = Path(folder)
            (root / "output").mkdir()
            (root / "output/comfyui-8190.lock").write_text('{"pid": 0}')
            with (patch.object(env.socket, "create_connection", side_effect=ConnectionRefusedError),
                  patch.object(env.os, "kill") as signal_process):
                with self.assertRaisesRegex(ValueError, r"Invalid ComfyUI PID in comfyui-8190[.]lock"):
                    env._offline(root)
                signal_process.assert_not_called()

    def test_managed_server_starting_on_another_port_blocks_switch(self):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            root = Path(folder)
            (root / "output").mkdir()
            (root / "output/comfyui-8189.lock").write_text('{"pid": 1234}')
            with patch.object(env.socket, "create_connection", side_effect=ConnectionRefusedError), \
                    patch.object(env.os, "kill") as check:
                with self.assertRaisesRegex(ValueError, "still running"):
                    env._offline(root)
                check.assert_called_once_with(1234, 0)
                check.side_effect = ProcessLookupError
                env._offline(root)

    def test_graph_options_and_links(self):
        op = {"input": {"required": {"mode": [["blue", "red"]]}}, "output": ["IMAGE"]}
        graph = {"1": {"class_type": "A", "inputs": {"mode": "blue"}}}
        comfy_smoke._validate(graph, {"A": op})
        graph["1"]["inputs"]["mode"] = "green"
        with self.assertRaisesRegex(ValueError, "Unknown option"):
            comfy_smoke._validate(graph, {"A": op})
        graph["1"]["inputs"]["mode"] = ["1", 1]
        with self.assertRaisesRegex(ValueError, "Invalid link"):
            comfy_smoke._validate(graph, {"A": op})


if __name__ == "__main__":
    unittest.main()

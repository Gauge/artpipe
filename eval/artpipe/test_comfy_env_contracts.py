"""Offline tests of ComfyUI environment plans, guards and receipts."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import comfy_env as env


class ComfyEnvironmentContracts(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        (self.root / env.STATE).mkdir(parents=True)

    def state(self, commit="a"):
        return {"comfyui": {"commit": commit * 40, "url": "https://example.invalid/models"},
                "custom_nodes": {}, "pip_freeze_sha256": commit * 64,
                "local_model_links": {}, "model_file_links": {},
                "extra_model_paths_sha256": None, "python": {"version": "3.12.1", "executable": "python"}}

    def test_environment_roots_and_child_command_timeout(self):
        with patch.dict(os.environ, UV_PROJECT_ENVIRONMENT="outer"):
            child = env.environment(self.root)
        self.assertNotIn("UV_PROJECT_ENVIRONMENT", child)
        self.assertEqual(child["HOME"], str(self.root / env.STATE / "home"))
        self.assertEqual(child["HF_HOME"], str(self.root / "data/artpipe/cache/hf"))
        self.assertEqual(child["TMPDIR"], str(self.root / "data/artpipe/tmp"))
        self.assertTrue(Path(child["TMPDIR"]).is_dir())
        with patch.object(env, "_run", return_value=" output\n") as run:
            self.assertEqual(env._uv(self.root, "pip", "freeze"), " output\n")
            self.assertEqual(run.call_args.args, ("uv", "pip", "freeze"))
            self.assertEqual((run.call_args.kwargs["cwd"], run.call_args.kwargs["timeout"]), (self.root, 7200))
            self.assertEqual(env._git(self.root, "worktree", "list"), " output")
            self.assertIsNone(run.call_args.kwargs["timeout"])
        for stderr, stdout, message in (("first", "second", "first"), ("", "second", "second")):
            completed = subprocess.CompletedProcess([], 1, stdout=stdout, stderr=stderr)
            with patch.object(env.subprocess, "run", return_value=completed):
                with self.assertRaisesRegex(RuntimeError, "^fixture failed: " + message + "$"):
                    env._run("fixture")

    def test_local_paths_repository_source_and_pin_validation(self):
        folder = self.root / "repository"
        folder.mkdir()
        alias = self.root / "alias"
        alias.symlink_to(folder, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Expected a local path without symlinks"):
            env._local(alias)
        self.assertEqual(env._source(self.root, str(folder)), str(folder))
        self.assertEqual(env._source(self.root, "https://example.invalid/repository"), "https://example.invalid/repository")
        with self.assertRaisesRegex(ValueError, "^Repository has no URL. Use a local commit hash\\.$"):
            env._source(self.root, None)
        with self.assertRaisesRegex(ValueError, "^Use an HTTPS repository"):
            env._source(self.root, "http://example.invalid/repository")
        with self.assertRaisesRegex(ValueError, "^Expected a pinned Git commit$"):
            env._store(self.root, None, "branch")

    def test_repo_reports_changes_other_than_stock_model_placeholders(self):
        repo = self.root / "fixture"
        (repo / ".git").mkdir(parents=True)
        dirty = []
        with patch.object(env, "_git", side_effect=["", " D models/vae/put_models_here\n D version.txt", "a" * 40]):
            state = env._repo(repo, {"url": "local"}, dirty, links={"models/vae": "models/vae"})
        self.assertEqual(state, {"url": "local", "commit": "a" * 40})
        self.assertEqual(dirty, ["fixture:  D version.txt"])

    def test_checkout_verifies_local_ref_before_borrowing_objects(self):
        live = self.root / "live"
        scratch = self.root / "scratch"
        live.mkdir()
        scratch.mkdir()
        objects = live / "objects"
        objects.mkdir()
        checkout = scratch / "candidate"
        (scratch / "candidate.git/objects").mkdir(parents=True)
        pin = {"url": None}
        with patch.object(env, "_git", side_effect=[
            "", "a" * 40, f"{objects}\n{live / 'shallow'}", "",
        ]) as git:
            env._checkout(self.root, scratch, checkout, live, pin, "local")
        git.assert_any_call(live, "rev-parse", "--verify", "local^{commit}")
        self.assertEqual(pin["commit"], "a" * 40)
        self.assertEqual((scratch / "candidate.git/objects/info/alternates").read_text(), str(objects) + "\n")

    def test_clean_detects_package_pin_drift_but_snapshot_explicitly_allows_it(self):
        observed = self.state()
        (self.root / env.PINS).write_text("different==2\n")
        with patch.object(env, "_read", return_value=observed), \
                patch.object(env, "_observe", return_value=(observed, "original==1\n", [])), \
                patch.object(env, "_drift", return_value={}), \
                patch.object(env, "_snapshot", return_value=self.root / env.STATE / "saved"):
            with self.assertRaisesRegex(ValueError, "Refusing to change installation with drift:.*comfyui.requirements.txt"):
                env._clean(self.root)
            self.assertEqual(env.snapshot(self.root), {
                "ok": True, "snapshot": "saved", "path": (env.STATE / "saved").as_posix(),
                "pip_freeze_sha256": observed["pip_freeze_sha256"],
            })

    def test_venv_python_and_dependency_steps_are_dry_mocked_commands(self):
        python = self.root / env.STATE / "python" / "fixture"
        python.parent.mkdir()
        python.touch()
        dest = self.root / "new"
        with patch.object(env, "_uv", return_value=str(python) + "\n") as uv, \
                patch.object(env, "_populate") as populate, patch.object(env, "_freeze", return_value=""):
            self.assertEqual(env._install_python(self.root, "3.12.1"), python)
            uv.assert_any_call(self.root, "python", "find", "--managed-python", "--no-project", "3.12.1")
            uv.assert_any_call(self.root, "python", "install", "--install-dir", python.parent, "3.12.1")
            env._new_venv(self.root, dest, python, "")
            uv.assert_called_with(self.root, "venv", "--no-project", "--relocatable", "--python", python, dest)
            populate.assert_called_once_with(self.root, dest, "")
        requirements = self.root / "nodes" / "requirements.txt"
        failure = subprocess.CompletedProcess([], 1, stdout="", stderr="resolver fixture failure")
        with patch.object(env.subprocess, "run", return_value=failure) as run:
            result = env.dependency_dry_run(self.root, python, [requirements], "")
        self.assertEqual(result, {"requirements": ["nodes/requirements.txt"], "changes": [],
                                  "resolver": ["resolver fixture failure"],
                                  "reasons": ["dependency resolution failed: resolver fixture failure"]})
        self.assertIs(run.call_args.kwargs["capture_output"], True)
        self.assertIn("--dry-run", run.call_args.args[0])

    def test_bootstrap_publishes_pins_only_if_missing(self):
        template = self.root / "template"
        template.mkdir()
        python = self.root / "python"
        python.touch()
        freeze = "fixture==1\n"
        (template / env.PINS).write_text(freeze)
        checkout = self.state()
        checkout["pip_freeze_sha256"] = env._digest(freeze)
        for i in range(2):
            workspace = self.root / f"workspace{i}"
            (workspace / env.STATE).mkdir(parents=True)
            exe = workspace / "python"
            exe.touch()
            pins = workspace / env.PINS
            if i:
                pins.write_text(freeze)
            with patch.object(env, "code_root", template), \
                    patch.object(env, "_read", return_value=checkout.copy()), \
                    patch.object(env, "_run", return_value="3.12.1\n"), \
                    patch.object(env, "_init_repo", side_effect=lambda destination, *args: destination.mkdir()), \
                    patch.object(env, "_new_venv"), \
                    patch.object(env, "_model_config", return_value=b'{"artpipe":{}}'), \
                    patch.object(env, "verify", return_value={"ok": True, "installed": "fixture"}), \
                    patch.object(env, "_optional_file", wraps=env._optional_file) as optional:
                self.assertEqual(env.bootstrap(workspace, exe), {"ok": True, "installed": "fixture"})
            self.assertEqual(pins.read_text(), freeze)
            self.assertEqual([call.args[1] for call in optional.call_args_list],
                             [workspace / env.BOOTSTRAP_PLACEMENT] if i else [pins, workspace / env.BOOTSTRAP_PLACEMENT])

    def test_offline_guard_only_checks_valid_local_pids(self):
        output = self.root / "output"
        output.mkdir()
        path = output / "comfyui-8989.lock"
        with patch.object(env, "_configured_local_port", return_value=(8989,)), \
                patch.object(env.socket, "create_connection", side_effect=ConnectionRefusedError) as connect, \
                patch.object(env.os, "kill", side_effect=ProcessLookupError) as probe:
            for bad in (0, -1, "123"):
                path.write_text(json.dumps({"pid": bad}))
                with self.assertRaisesRegex(ValueError, "^Invalid ComfyUI PID in comfyui-8989.lock$"):
                    env._offline(self.root)
            probe.assert_not_called()
            path.write_text('{"pid":123}')
            env._offline(self.root)
        probe.assert_called_once_with(123, 0)
        self.assertEqual({call.args[0] for call in connect.call_args_list},
                         {("127.0.0.1", 8989)})

    def test_windows_offline_guard_checks_a_recorded_pid_without_signalling(self):
        import broker

        output = self.root / "output"
        output.mkdir()
        (output / "comfyui-8989.lock").write_text('{"pid":123}')
        kernel = Mock()
        kernel.OpenProcess.return_value = 10
        kernel.WaitForSingleObject.return_value = 258
        with (patch.object(env, "_configured_local_port", return_value=(8988,)),
              patch.object(env, "_running_from", return_value=[]),
              patch.object(env.socket, "create_connection", side_effect=ConnectionRefusedError),
              patch.object(env.os, "kill", side_effect=OSError("console-control failure")) as signal_process,
              patch.object(broker, "os", SimpleNamespace(name="nt")),
              patch.object(broker, "_windows_kernel", return_value=kernel)):
            with self.assertRaisesRegex(env.LiveServer, "process still running"):
                env._offline(self.root)
            kernel.OpenProcess.return_value = 0
            kernel.GetLastError.return_value = 87
            env._offline(self.root)
        signal_process.assert_not_called()
        kernel.WaitForSingleObject.assert_called_once_with(10, 0)
        kernel.CloseHandle.assert_called_once_with(10)

    def test_offline_guard_ignores_unrelated_8188_when_other_local_port_configured(self):
        def connect(addr, timeout=2):
            if addr == ("127.0.0.1", 8188):
                return nullcontext()
            raise ConnectionRefusedError()

        with patch.object(env, "_configured_local_port", return_value=(8290,)), \
                patch.object(env.socket, "create_connection", side_effect=connect):
            env._offline(self.root)

    def test_offline_guard_sees_an_unrecorded_server_of_this_installation_only(self):
        import subprocess
        import sys
        (self.root / "comfyui").mkdir(exist_ok=True)
        (self.root / "comfyui/main.py").write_text("import time; print(1, flush=True); time.sleep(60)")
        with patch.object(env, "_configured_local_port", return_value=(8290,)), \
                patch.object(env.socket, "create_connection", side_effect=ConnectionRefusedError()):
            for cmd in ([str(self.root / "comfyui/main.py")], ["main.py"]):
                with subprocess.Popen([sys.executable, *cmd], cwd=self.root / "comfyui", stdout=subprocess.PIPE) as child:
                    try:
                        child.stdout.readline()
                        with self.assertRaisesRegex(env.LiveServer, f"PID {child.pid}"):
                            env._offline(self.root)
                        self.assertIsNone(child.poll())
                        with self.subTest("another installation"):
                            self.assertEqual(env._running_from(self.root / "other"), [])
                    finally:
                        child.kill()
            env._offline(self.root)

    def test_verify_and_rollback_after_comfyui_removed_give_plain_message_and_next(self):
        (self.root / env.LOCK).write_text(json.dumps(self.state("a")))
        verified = env.verify(self.root)
        self.assertFalse(verified["ok"])
        self.assertIn("ComfyUI is not installed", verified.get("error", ""))
        self.assertEqual(verified.get("next"), "./art setup --tools --stage comfy")
        self.assertEqual(verified.get("fix_cmd"), "./art setup --tools --stage comfy")
        snap = self.root / env.STATE / "snapshots/snap1"
        snap.mkdir(parents=True)
        (snap / "links.json").write_text(json.dumps({"models": {}, "files": {}, "external": {}}))
        with patch.object(env, "_offline"), \
                patch.object(env, "_saved", return_value=(snap, self.state("a"), "")), \
                patch.object(env.comfy_model_links, "restore_targets", return_value=[]):
            with self.assertRaises(ValueError) as err:
                env._restore(self.root, None)
        self.assertIn("ComfyUI is not installed", str(err.exception))
        self.assertEqual(getattr(err.exception, "next", None), "./art setup --tools --stage comfy")
        self.assertEqual(getattr(err.exception, "fix_cmd", None), "./art setup --tools --stage comfy")

    def test_update_defaults_approval_and_publication_audit(self):
        state, target = self.state("a"), self.state("b")
        state["custom_nodes"] = {"name": {"commit": "c" * 40}, "keep": {"commit": "d" * 40}}
        target["custom_nodes"] = {"name": {"commit": "e" * 40}, "keep": {"commit": "d" * 40}}
        change = "core aaaaaaaaaa -> bbbbbbbbbb, pin name cccccccccc -> eeeeeeeeee, packages changed"
        self.assertEqual(env._describe(state, target), change)
        gate = {"decision": "approval", "reasons": ["first", "second"],
                "reviews": [{"name": "name", "license": {"spdx": "MIT"}},
                            {"name": "other", "license": {"spdx": "Apache-2.0"}}]}
        staged = self.root / "staged"
        backup = self.root / "snapshot"

        @contextmanager
        def transaction(*args):
            with ExitStack() as stack:
                yield stack, backup

        with patch.object(env, "render_lock", return_value=nullcontext()) as lock_guard, \
                patch.object(env, "_clean", return_value=(state, "fixture")) as clean, \
                patch.object(env, "_offline"), patch.object(env, "_stage", return_value=(staged, target, gate)) as stage, \
                patch.object(env, "_record") as record, patch.object(env, "_changelog") as changelog, \
                patch.object(env, "_transaction", transaction), patch.object(env, "_switch") as switch, \
                patch.object(env.comfy_canary, "evaluate", return_value={"ok": True}), \
                patch.object(env, "_smoke", return_value={"ok": True, "applied": False, "smoke": {}}) as smoke, \
                redirect_stderr(StringIO()):
            blocked = env.update(self.root, "candidate")
            self.assertEqual(blocked["error"], "Owner approval required. Nothing was installed: first; second")
            self.assertEqual((blocked["ok"], blocked["dry_run"], blocked["applied"]), (False, True, False))
            self.assertEqual(stage.call_args.args[-1], "update")
            smoke.assert_not_called()
            result = env.update(self.root, "candidate", apply=True, approve="approved fixture")
            self.assertEqual((result["change"], result["applied"], result["snapshot"]), (change, True, "snapshot"))
            self.assertIn(call(self.root / "data/artpipe/render.lock", comfy_maintenance=True),
                          lock_guard.call_args_list)
            self.assertEqual(record.call_args.args[2]["change"], change)
            switch.assert_called_once()
            changelog.assert_called_once_with(self.root, change, {"license": "name MIT, other Apache-2.0", "snapshot": "snapshot",
                "decision": "owner: approved fixture", "canary": "within tolerance"})
            clean.side_effect = [(state, ""), (target, "")]
            with self.assertRaisesRegex(ValueError, "^Live installation changed during staging$"):
                env.update(self.root, "candidate", apply=True, approve="approved fixture")
            clean.side_effect = None
            with patch.object(env.comfy_canary, "evaluate", return_value={
                "ok": False, "changed": ["a", "b"], "missing_golden": ["c"], "not_run": ["d"],
            }), patch.object(env.comfy_canary, "record", return_value={"change": "recorded"}):
                gate["decision"] = "automatic"
                result = env.update(self.root, "candidate")
                self.assertEqual(result["error"], "Canary differs from golden outputs beyond tolerance or has no golden: a, b, c, d")
                smoke.return_value = {"ok": True, "applied": False, "smoke": {"renders": {}}}
                (self.root / env.STATE / "snapshots/snapshot").mkdir(parents=True)
                applied = env.update(self.root, "candidate", apply=True, approve="approved fixture")
                self.assertEqual(applied["golden_recorded"], {"change": "recorded"})
                self.assertEqual(changelog.call_args.args[2]["canary"], "approved change: a, b, c")

    def test_transaction_refreshes_freeze_only_on_changed_or_stale_pins(self):
        state, target = self.state("a"), self.state("b")
        lock = self.root / env.LOCK
        lock.write_text("{}")
        with patch.object(env, "_offline"), patch.object(env, "_configured_local_port", return_value=(8989,)), \
                patch.object(env, "_snapshot", return_value=self.root / "backup"), \
                patch.object(env, "_pin_drift", return_value={}), \
                patch.object(env, "_freeze", return_value="new==1\n") as freeze, \
                patch.object(env, "verify", return_value={"ok": True}), \
                patch.object(env, "render_lock", side_effect=lambda path: nullcontext()) as lock_guard:
            with env._transaction(self.root, state, "", target):
                pass
            self.assertEqual((self.root / env.PINS).read_text(), "new==1\n")
            self.assertEqual(json.loads(lock.read_text()), target)
            with env._transaction(self.root, target, "", target):
                pass
        freeze.assert_called_once_with(self.root, self.root / "comfyui/.venv")
        self.assertEqual({call.args[0].name for call in lock_guard.call_args_list},
                         {"comfyui.guard", "comfyui-8989.guard"})

    def test_rollback_rejects_unmatched_alias_and_records_successful_restoration(self):
        state = self.state()
        backup = self.root / "backup"
        restore = self.root / "chosen"
        restore.mkdir()
        (restore / "links.json").write_text(json.dumps({"models": {}, "files": {}, "python": None}))

        @contextmanager
        def transaction(*args):
            with ExitStack() as undo:
                yield undo, backup

        def switch(root, state, target, stage, undo, backup, restoring):
            self.assertTrue(stage.is_dir())
            self.assertEqual(restoring, restore)

        with patch.object(env, "_offline") as guard, patch.object(env, "_transaction", transaction), \
                patch.object(env, "_saved", return_value=(restore, state.copy(), "")), \
                patch.object(env, "_clean", return_value=(state, "")), \
                patch.object(env, "_switch", side_effect=switch), patch.object(env, "_changelog") as changelog:
            self.assertEqual(env.rollback(self.root, "chosen"), {"ok": True, "restored": "chosen",
                                                                  "snapshot": "backup", "verified": True})
            guard.assert_called_once_with(self.root)
            changelog.assert_called_once_with(self.root, "rollback to chosen",
                                              {"decision": "rollback", "snapshot": "backup", "canary": "restored pins"})
            state["model_file_links"] = {"models/checkpoints/fixture": {"style": "absolute"}}
            with self.assertRaisesRegex(ValueError, "^Review new model aliases before rollback$"):
                env.rollback(self.root, "chosen")

    def test_models_only_and_licenses_have_exact_report_fields(self):
        state = self.state()
        config = b'{"artpipe":{"base_path":".."}}'
        with patch.object(env, "_clean", return_value=(state, "")), \
                patch.object(env, "_model_config", return_value=config), \
                patch.object(env.comfy_policy, "catalog", return_value={}) as catalog, \
                patch.object(env.comfy_policy, "classify_license", return_value={"spdx": "MIT", "class": "permissive"}), \
                patch.object(env.comfy_policy, "origin", return_value="local"), \
                patch.object(env.portable, "relink_models", side_effect=AssertionError("models-only")):
            self.assertEqual(env.selfcontain(self.root, models_only=True), {
                "ok": True, "dry_run": True, "python": state["python"], "install_python": False,
                "model_links": {"planned": 0, "changed": 0}, "write_model_paths": True,
                "model_paths": {"base_path": ".."}, "replace_file_links": [],
            })
            self.assertEqual(env.licenses(self.root), {
                "ok": True, "licenses": {"comfyui": {"spdx": "MIT", "class": "permissive", "origin": "local"},
                                         "nodes": {}},
                "needs_owner": [], "recorded": False, "changed": True,
            })
        catalog.assert_called_once_with(self.root / "comfyui")

    def test_cli_routes_commands_without_contacting_a_server(self):
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="comfy_command", required=True)
        env.add_commands(sub)
        self.assertIn("snapshot, switch offline and verify", sub.choices["update"].format_help())
        self.assertIn("write the findings into comfyui.lock.json", sub.choices["licenses"].format_help())
        qwen = SimpleNamespace(install=Mock(return_value={"ok": True, "voice": "fixture"}))
        state = self.state()
        with patch.object(env, "ROOT", self.root), patch.object(env, "_read", return_value=state), \
                patch.object(env, "update", return_value={"updated": True}) as update, \
                patch.object(env, "snapshot", return_value={"snap": "saved"}) as snapshot, \
                patch.object(env, "rollback", return_value={"restore": "saved"}) as rollback, \
                patch.object(env, "selfcontain", return_value={"paths": True}) as selfcontain, \
                patch.dict(sys.modules, {"qwen_env": qwen}):
            self.assertEqual(env.command(parser.parse_args(["snapshot"])), {"snap": "saved"})
            snapshot.assert_called_once_with(self.root)
            self.assertEqual(env.command(parser.parse_args(["rollback", "saved"])), {"restore": "saved"})
            rollback.assert_called_once_with(self.root, "saved", live=False)
            self.assertEqual(env.command(parser.parse_args(["selfcontain", "--models-only"])), {"paths": True})
            selfcontain.assert_called_once_with(self.root, apply=False, models_only=True)
            self.assertEqual(env.command(parser.parse_args(["voice", "--sox-only"])), {"ok": True, "voice": "fixture"})
            qwen.install.assert_called_once_with(self.root, flash=False, apply=False)
            self.assertEqual(env.command(parser.parse_args(["node", "pin", "fixture@old"])), {"updated": True})
            update.assert_called_with(self.root, state["comfyui"]["commit"], ["fixture@old"],
                                      action="pin", apply=False, approve=None, families=None)
            self.assertEqual(env.command(parser.parse_args(["update", "--to", "target", "--nodes", "fixture@old"])),
                             {"updated": True})
            update.assert_called_with(self.root, "target", ["fixture@old"], apply=False, approve=None, families=None, packages=None,
                                       live=False, accept=None)

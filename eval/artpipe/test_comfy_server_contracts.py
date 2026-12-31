"""ComfyUI client and management contracts with stubbed transport and processes."""
import argparse
from contextlib import nullcontext
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import comfy_server as server


class ComfyServerContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(server, "ROOT", self.root))
        self.enterContext(patch.object(server, "LOCK", self.root / "service.lock"))
        self.enterContext(patch.object(server, "LOG", self.root / "service.log"))
        self.enterContext(patch.object(server, "render_lock", return_value=nullcontext()))
        self.enterContext(patch.object(server.socket, "socket", side_effect=AssertionError("socket must be stubbed")))
        self.enterContext(patch.object(server, "HTTPConnection", side_effect=AssertionError("HTTP must be stubbed")))
        self.enterContext(patch.object(server, "HTTPSConnection", side_effect=AssertionError("HTTPS must be stubbed")))
        self.enterContext(patch.object(server, "_spawn", side_effect=AssertionError("spawn must be stubbed")))
        self.enterContext(patch.object(server.art_config, "read_key", side_effect=AssertionError("key access must be stubbed")))

    def _module_for(self, **settings):
        spec = importlib.util.spec_from_file_location("fixture_comfy_server", server.__file__)
        module = importlib.util.module_from_spec(spec)
        value = dict(server.COMFY, **settings)
        with patch.object(server.art_config, "comfy", return_value=value):
            spec.loader.exec_module(module)
        return module

    def test_config_import_normalizes_only_managed_loopback_and_keeps_distinct_ports(self):
        local = self._module_for(local=True, host="localhost", port=8188)
        self.assertEqual((local.HOST, local.PORT, local.BASE.name), ("127.0.0.1", 8188, "comfyui"))
        alt = self._module_for(local=True, host="127.0.0.2", port=8201)
        self.assertEqual((alt.HOST, alt.PORT, alt.BASE.name), ("127.0.0.2", 8201, "comfyui-8201"))
        external = self._module_for(local=False, host="fixture.invalid", port=8201)
        self.assertEqual(external.HOST, "127.0.0.1")
        self.assertEqual(server._launch_flags("default", {}), [])
        self.assertEqual(server._launch_flags("highvram", {}), ["--highvram"])
        self.assertEqual(server._launch_flags("lowvram", {}), ["--disable-dynamic-vram", "--lowvram"])

    def test_connect_uses_requested_port_or_exact_configured_endpoint(self):
        config = dict(server.COMFY, problem=None, host="fixture.invalid", scheme="https", prefix="/fixture",
                      key="key-fixture", name="synthetic")
        dummy = Mock()
        with patch.object(server, "COMFY", config), patch.object(server, "PORT", 9443), \
                patch.object(server, "HTTPSConnection", return_value=dummy) as secure, \
                patch.object(server, "HTTPConnection", return_value=dummy) as plain, \
                patch.object(server.art_config, "read_key", return_value="fixture-value") as key:
            self.assertEqual(server._connect(2, 8201), (dummy, "", {}))
            self.assertEqual(server._connect(3), (dummy, "/fixture", {"Authorization": "Bearer fixture-value"}))
            key.assert_called_once_with({"name": "synthetic", "key": "key-fixture"})
        plain.assert_called_once_with("127.0.0.1", 8201, timeout=2)
        secure.assert_called_once_with("fixture.invalid", 9443, timeout=3)
        with patch.object(server, "COMFY", dict(config, problem=RuntimeError("fixture disabled"))):
            with self.assertRaisesRegex(RuntimeError, "^fixture disabled$"):
                server._connect(3)

    def test_slow_hung_and_dead_reads(self):
        conn = Mock()
        self.enterContext(patch.object(server, "_connect", return_value=(conn, "", {})))
        self.enterContext(patch.object(server, "LOCAL", True))
        self.enterContext(patch.object(server, "_record", return_value={"pid": 99}))
        process = self.enterContext(patch.object(server, "_process"))
        pause = self.enterContext(patch.object(server.time, "sleep"))
        reply = io.BytesIO(b'{"ok":true}')
        reply.status = 200
        conn.getresponse.side_effect = [TimeoutError(), TimeoutError(), reply]
        self.assertTrue(server.api("/queue")["ok"])
        self.assertEqual(pause.call_count, 2)
        self.assertGreater(pause.call_args_list[1].args[0], pause.call_args_list[0].args[0])
        conn.getresponse.side_effect = TimeoutError()
        with self.assertRaisesRegex(TimeoutError, "ComfyUI.*history"):
            server.api("/history/test")
        self.assertLessEqual(conn.close.call_count, 8)
        process.return_value = None
        pause.reset_mock()
        with self.assertRaisesRegex(ConnectionError, "ComfyUI.*exited"):
            server.api("/system_stats")
        pause.assert_not_called()

    def test_repeated_view_preserves_a_changed_local_output(self):
        target = self.root / "saved.png"
        target.write_bytes(b"accepted")
        conn = Mock()
        reply = Mock(status=200, length=0)
        reply.read.side_effect = [b"accepted", b"", b"different", b""]
        conn.getresponse.return_value = reply
        with patch.object(server, "_connect", return_value=(conn, "", {})):
            server._download("same", target, 8)
            with self.assertRaisesRegex(FileExistsError, "saved.png"):
                server._download("different", target, 8)
        self.assertEqual(target.read_bytes(), b"accepted")
        self.assertFalse(target.with_name("saved.png.partial").exists())

    def test_the_rest_of_a_stopped_download_does_not_block_the_next_one(self):
        kept = self.root / "kept"
        kept.write_bytes(b"keep")
        target = self.root / "saved.png"
        for name, leave in (("file", lambda p: p.write_bytes(b"ha")), ("link", lambda p: p.symlink_to(kept))):
            target.unlink(missing_ok=True)
            leave(target.with_name("saved.png.partial"))
            conn = Mock()
            conn.getresponse.return_value = Mock(status=200, length=0, read=Mock(side_effect=[b"whole", b""]))
            with self.subTest(name), patch.object(server, "_connect", return_value=(conn, "", {})):
                server._download("q", target, 8)
                self.assertEqual((target.read_bytes(), kept.read_bytes()), (b"whole", b"keep"))
                self.assertFalse(target.with_name("saved.png.partial").exists())

    def test_interrupted_view(self):
        remote = {"p": {"outputs": {"1": {"images": [
            {"type": "output", "filename": "x.png", "subfolder": "take"}]}}}}
        conn = Mock()
        reply = Mock(status=200, length=0)
        reply.read.side_effect = [b"partial", TimeoutError(), b"complete", b""]
        conn.getresponse.return_value = reply
        self.enterContext(patch.object(server, "SHARED_FILES", False))
        self.enterContext(patch.object(server, "api", return_value=remote))
        self.enterContext(patch.object(server, "_connect", return_value=(conn, "", {})))
        self.enterContext(patch.object(server.time, "sleep"))
        self.assertEqual(server.mirror_outputs("p", "take"), 1)
        self.assertEqual((self.root / "comfyui/output/take/x.png").read_bytes(), b"complete")
        self.assertEqual(conn.close.call_count, 2)

    def test_api_preserves_status_error_text_and_closes_transport(self):
        bad_payload = io.BytesIO(b"z" * 500 + b"ignored")
        bad_payload.status = 503
        conn = Mock()
        conn.getresponse.return_value = bad_payload
        with patch.object(server, "_connect", return_value=(conn, "/fixture", {"X-Fixture": "yes"})) as connect:
            with self.assertRaises(RuntimeError) as caught:
                server.api("/queue")
        self.assertEqual(str(caught.exception), "/queue 503: " + "z" * 500)
        connect.assert_called_once_with(4, None)
        conn.request.assert_called_once_with("GET", "/fixture/queue", headers={"X-Fixture": "yes"})
        conn.close.assert_called_once_with()
        payload = {"error": {"message": "Invalid graph"}}
        self.assertEqual(str(server.PromptError(payload)), "Invalid graph")

    def test_mirror_copies_only_requested_outputs_through_a_partial_file(self):
        def output(name, folder="take"):
            return {"type": "output", "filename": name, "subfolder": folder}

        remote = {"job/id": {"outputs": {"1": {"images": [
            output("image a.png"), output(".ignored.png"), output("other.png", "unrelated"),
        ]}}}}
        conn = Mock()
        response = Mock(status=200)
        target = self.root / "comfyui/output/take/image a.png"
        partial = target.with_name("image a.png.partial")

        def read(size):
            self.assertEqual(size, 1 << 20)
            self.assertFalse(target.exists())
            self.assertTrue(partial.is_file())
            return next(chunks)

        chunks = iter([b"image ", b"data", b""])
        response.read.side_effect = read
        conn.getresponse.return_value = response
        with patch.object(server, "SHARED_FILES", False), patch.object(server, "api", return_value=remote) as api, \
                patch.object(server, "_connect", return_value=(conn, "/fixture", {})) as connect:
            self.assertEqual(server.mirror_outputs("job/id", "/take/", timeout=8), 1)
            conn.request.assert_called_once_with(
                "GET", "/fixture/view?filename=image%20a.png&subfolder=take&type=output", headers={},
            )
            connect.assert_called_once_with(8)
            api.assert_called_once_with("/history/job%2Fid")
            self.assertEqual(target.read_bytes(), b"image data")
            self.assertFalse(partial.exists())
            response.status = 502
            with self.assertRaisesRegex(RuntimeError, "^/view 502 for image a.png$"):
                server.mirror_outputs("job/id", "take")
        self.assertEqual(conn.close.call_count, 2)

    def test_health_reports_management_and_unavailable_reason(self):
        record = {"pid": 12, "owner": "fixture", "profile": "default", "flags": [], "idle_timeout": 10}
        with patch.object(server, "_record", return_value=record), patch.object(server, "_process", return_value=Mock()), \
                patch.object(server, "sys", SimpleNamespace(platform="linux")), \
                patch.object(server.comfy_unit, "owns", return_value=True) as owns, \
                patch.object(server, "LOCAL", True), patch.object(server, "HOST", "127.0.0.1"), \
                patch.object(server, "PORT", 8201), patch.object(server, "api", side_effect=[
                    {"Node": {}}, {"system": {"comfyui_version": "fixture"}}, {"queue_running": [], "queue_pending": [[]]},
                ]):
            self.assertEqual(server.health(), {
                "ok": True, "address": "127.0.0.1:8201", "managed": True, **record, "unit": server.comfy_unit.UNIT,
                "nodes": 1, "version": "fixture", "queue": {"running": 0, "pending": 1},
            })
            owns.assert_called_once_with(12)
        with patch.object(server, "LOCAL", False), patch.object(server, "URL", "https://fixture.invalid"), \
                patch.object(server, "api", return_value={}):
            self.assertEqual(server.health(), {
                "ok": False, "address": "https://fixture.invalid", "managed": False,
                "unmanaged": "configured address is not the local managed server (./art config)",
                "error": "Empty /object_info", "log_tail": [],
            })
            reply = server.start("default", 0)
        self.assertEqual((reply["ok"], reply["code"]), (False, "comfy_unmanaged"))
        self.assertTrue(reply["error"].startswith("Cannot start https://fixture.invalid:"))
        self.assertEqual(server.flag_errors({}, {}), [])

    def test_remote_health_does_not_claim_a_local_process_on_the_same_port(self):
        record = {"pid": 12, "owner": "fixture", "profile": "cpu", "flags": ["--cpu"], "idle_timeout": 0}
        with (patch.object(server, "LOCAL", False), patch.object(server, "URL", "https://fixture.invalid:8188"),
              patch.object(server, "_record", return_value=record) as local_record,
              patch.object(server, "_process", side_effect=lambda row: Mock() if row else None),
              patch.object(server, "api", side_effect=[
                  {"Node": {}}, {"system": {"comfyui_version": "fixture"}, "devices": [{"type": "cuda"}]},
                  {"queue_running": [], "queue_pending": []},
              ])):
            health = server.health()
        self.assertTrue(health["ok"], health)
        self.assertFalse(health["managed"])
        self.assertNotIn("pid", health)
        local_record.assert_not_called()

    def test_service_env_accepts_two_ancestor_path_and_existing_scratch(self):
        anchor = Path(self.root.anchor)
        tool = anchor / "fixture" / "tools"
        scratch = self.root / "scratch"
        scratch.mkdir()
        with patch.dict(os.environ, {"ARTPIPE_SERVICE_TOOLS": str(tool), "ARTPIPE_SERVICE_TMP": str(scratch)}):
            self.assertEqual(server._service_paths(), (tool, scratch))
            with patch.object(server.art_config, "scrub_env", return_value={"PYTHONPATH": str(self.root / "packages"),
                                                                           "PYTHONHOME": "/worker", "VIRTUAL_ENV": "/worker"}):
                env = server._service_env()
        result = {"ARTPIPE_HOME": str(self.root), "PWD": str(self.root), "TMPDIR": str(scratch),
                  "TEMP": str(scratch), "TMP": str(scratch),
                  "ARTPIPE_PYTHON": str(server.comfy_launch.interpreter(self.root / "comfyui"))}
        self.assertEqual({key: env[key] for key in result}, result)
        self.assertNotIn("PYTHONHOME", env)
        self.assertNotIn("VIRTUAL_ENV", env)
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], str(tool))

    def test_windows_spawn_uses_detached_flags_and_record_failure_is_propagated(self):
        fresh = self._module_for()
        fake_child = Mock(pid=17)
        args = ["fixture-python", "script.py"]
        with patch.object(fresh, "ROOT", self.root), patch.object(fresh, "LOG", self.root / "service.log"), \
                patch.object(fresh, "os", SimpleNamespace(name="nt")), patch.object(fresh, "_service_env", return_value={}), \
                patch.object(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, create=True), \
                patch.object(subprocess, "DETACHED_PROCESS", 0x8, create=True), \
                patch.object(subprocess, "Popen", return_value=fake_child) as spawn:
            self.assertIs(fresh._spawn(args), fake_child)
        self.assertEqual(spawn.call_args.args, (args,))
        self.assertEqual(spawn.call_args.kwargs["creationflags"], 0x208)
        fake_child.poll.return_value = None
        with patch.object(server, "_spawn", return_value=fake_child), \
                patch.object(psutil, "Process", side_effect=RuntimeError("fixture process exited")):
            with self.assertRaisesRegex(RuntimeError, "^fixture process exited$"):
                server._spawn_managed(self.root / "main.py", self.root / "python", "default", 0, [])
        fake_child.terminate.assert_called_once_with()

    def test_start_checks_exact_timeout_and_reuses_matching_listener_only(self):
        listener = Mock()
        listener.connect_ex.return_value = 0
        with patch.object(server, "LOCAL", True), patch.object(server.socket, "socket", return_value=nullcontext(listener)), \
                patch.object(server, "health", side_effect=lambda: {"ok": True, "idle_timeout": 9}), \
                patch.object(server, "api", return_value={"system": {"argv": ["--cpu"]}}), \
                patch.dict(os.environ, {server.comfy_unit.UNIT_FLAGS: '{"--cpu": []}'}), \
                patch.object(server, "requirements", return_value={}) as required:
            self.assertEqual(server.start("cpu", 9, startup_timeout=1),
                             {"ok": True, "idle_timeout": 9, "started": False})
            self.assertEqual(server.start("cpu", 10, startup_timeout=1),
                             {"ok": False, "idle_timeout": 9, "error": "Existing server has different launch settings",
                              "started": False})
            self.assertEqual(required.call_args.args, ([{"offload": {"method": "server", "flags": {"--cpu": []}}}],))
            with self.assertRaisesRegex(ValueError, "^--startup-timeout must be positive seconds$"):
                server.start("cpu", 9, startup_timeout=0)

    def test_start_waits_for_own_child_and_preserves_replaced_record(self):
        main = self.root / "comfyui/main.py"
        main.parent.mkdir()
        main.touch()
        record = {"pid": 17, "idle_timeout": 2}
        child = Mock(pid=17, returncode=7)
        listener = Mock()
        listener.connect_ex.side_effect = [1, 0, 0]
        health = Mock(side_effect=[{"ok": True, "pid": 99}, {"ok": True, "pid": 17}])
        with patch.object(server, "LOCAL", True), patch.object(server.socket, "socket", return_value=nullcontext(listener)), \
                patch.object(server, "health", health), patch.object(server.comfy_unit, "available", return_value=False), \
                patch.object(server, "_process", return_value=None), patch.object(server, "_record", return_value={}), \
                patch.object(server.comfy_launch, "check_python"), \
                patch.object(server, "_spawn_managed", return_value=(child, record)), \
                patch.object(server, "_spawn") as spawn, patch.object(server, "_service_paths", return_value=(self.root, None)), \
                patch.object(server.time, "sleep"):
            child.poll.return_value = None
            self.assertEqual(server.start("default", 2), {"ok": True, "pid": 17, "started": True})
            python = server.comfy_launch.interpreter(main.parent)
            spawn.assert_called_once_with([str(python), "-B", str(self.root / "comfy_server.py"), "17"])
        with patch.object(server, "LOCAL", True), patch.object(server.socket, "socket", return_value=nullcontext(listener)), \
                patch.object(server.comfy_unit, "available", return_value=False), patch.object(server, "_process", return_value=None), \
                patch.object(server.comfy_launch, "check_python"), \
                patch.object(server, "_record", return_value={"pid": 99}), \
                patch.object(server, "_spawn_managed", return_value=(child, record)):
            listener.connect_ex.side_effect = None
            listener.connect_ex.return_value = 1
            child.poll.return_value = 7
            server.LOCK.write_text("new fixture record")
            with self.assertRaisesRegex(RuntimeError, r"^ComfyUI exited before readiness \(exit 7\)"):
                server.start("default", 0)
            self.assertEqual(server.LOCK.read_text(), "new fixture record")

    def test_expired_start_reaps_owned_child_and_only_its_record(self):
        child = Mock(pid=17)
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("ComfyUI", 10), -9]
        record = {"pid": 17}
        server.LOCK.write_text(json.dumps(record))
        with patch.object(server.time, "monotonic", return_value=20), \
                self.assertRaisesRegex(TimeoutError, "readiness wait expired"):
            server._await_managed(child, record, 20)
        child.terminate.assert_called_once_with()
        child.kill.assert_called_once_with()
        self.assertEqual([call.kwargs for call in child.wait.call_args_list], [{"timeout": 10}, {"timeout": 5}])
        self.assertFalse(server.LOCK.exists())

    def test_stop_refuses_changed_record_and_records_simulated_wait_timeout(self):
        record = {"pid": 17}
        fake = Mock()
        fake.wait.side_effect = psutil.TimeoutExpired(15)
        with patch.object(server, "_record", return_value=record), \
                patch.object(server, "queue", return_value={"pending": 0, "running": 0}) as queue, \
                patch.object(server, "_process", return_value=fake):
            self.assertEqual(server._stop_idle({"pid": 18}), {"ok": False, "error": "Server changed"})
            queue.assert_not_called()
            self.assertEqual(server._stop_idle(record), {"ok": False, "error": "Timed out waiting for shutdown"})
            fake.terminate.assert_called_once_with()
            fake.wait.assert_called_once_with(timeout=15)

    def test_cli_help_and_start_forwarding(self):
        parser = argparse.ArgumentParser(prog="fixture")
        sub = parser.add_subparsers(dest="comfy_command")
        server.add_commands(sub)
        for help_text in ("start or reuse local ComfyUI", "readiness, ownership and queue depth",
                          "collect completed outputs after the runner exited"):
            self.assertIn(help_text, parser.format_help())
        start_help = sub.choices["start"].format_help()
        self.assertIn("apply this job's required launch flags", start_help)
        self.assertIn("idle seconds until stop (0 disables)", start_help)
        self.assertIn("JOB", sub.choices["preflight"].format_help())
        self.assertFalse(sub.choices["stop"].allow_abbrev)
        args = parser.parse_args(["start", "--profile", "cpu", "--job", "job.json", "--idle-timeout", "7",
                                  "--startup-timeout", "8"])
        self.assertEqual(args.comfy_job, "job.json")
        args.steps = [{"kind": "fixture"}]
        with patch.object(server, "start", return_value={"ok": True}) as start, patch.object(server, "api", return_value={}):
            self.assertEqual(server.command(args), {"ok": True})
        start.assert_called_once_with("cpu", 7, [{"kind": "fixture"}], 8)

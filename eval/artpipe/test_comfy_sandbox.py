"""Offline contracts for the lease-bound ComfyUI lane and persisted sandbox."""
import argparse
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import broker_runner
import comfy_sandbox as sandbox
import comfy_smoke
import model_registry
import paths
import supplied_graph as graph_api

_REAL_CONNECT = socket.create_connection
_REAL_POPEN = subprocess.Popen
_REAL_RUN = subprocess.run


class SandboxTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(mock.patch.object(sandbox.comfy_launch, "pack_flags", return_value=[]))
        self._forbid(sandbox, "HTTPConnection")
        self._forbid(sandbox.socket, "create_connection")
        self._forbid(sandbox.subprocess, "Popen")
        self._forbid(sandbox.subprocess, "run")
        self._forbid(sandbox.comfy_server, "queue")
        self._forbid(broker_runner, "gpu")
        self.enterContext(mock.patch.object(sandbox, "render_lock", return_value=nullcontext()))
        self.lock = dict(comfyui={"commit": "core-v1"}, custom_nodes={"sample": {"commit": "node-v1"}},
                         pip_freeze_sha256="locked")
        self.base = self.root / "data/artpipe/comfy/sandbox"
        self.comfy = self.base / "comfyui"

    def _forbid(self, obj, name):
        self.enterContext(mock.patch.object(obj, name, side_effect=AssertionError("unexpected live operation")))

    def test_private_process_reports_identity_and_is_reaped(self):
        # Exercise the actual startup handshake and teardown on an ephemeral port.
        self.comfy.mkdir(parents=True)
        (self.comfy / "main.py").write_text(
            "import json, sys\n"
            "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
            "class Server(BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        self.send_response(200)\n"
            "        self.end_headers()\n"
            "        self.wfile.write(json.dumps({'system': {'argv': sys.argv, "
            "'pytorch_version': 'stand-in'}}).encode())\n"
            "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
            "HTTPServer(('127.0.0.1', port), Server).serve_forever()\n",
            encoding="utf-8",
        )
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        from http.client import HTTPConnection
        import os
        import time

        # Stop the class-level network/process guards only for this private port.
        lane = sandbox.Lane(self.root, port=port)
        with ((self.root / "stand-in.log").open("wb") as log,
              mock.patch.object(sandbox, "listening", return_value=False),
              mock.patch.object(sandbox, "HTTPConnection", HTTPConnection),
              mock.patch.object(socket, "create_connection", _REAL_CONNECT),
              mock.patch.object(subprocess, "Popen", _REAL_POPEN)):
            with lane.server(self.comfy, sys.executable, os.environ, log, deadline=time.monotonic() + 6) as server:
                self.assertEqual(server.stats["pytorch_version"], "stand-in")
                self.assertTrue(server.alive())
            self.assertIsNotNone(server.proc.poll())

    def prepare_state(self, **fields):
        self.comfy.mkdir(parents=True, exist_ok=True)
        state = {"lock": self.lock, "nodes": {}, "runs": 0, **fields}
        (self.base / "state.json").write_text(json.dumps(state))
        return state

    def test_http_requests_and_timeout_defaults(self):
        for method, path, body, timeout, raw, expected in (
            ("GET", "/system_stats", None, 45, b'{"status":"ready"}', {"status": "ready"}),
            ("POST", "/free", {"free_memory": True}, 15, b"", {}),
            ("GET", "/object_info", None, 240, b"{}", {}),
        ):
            with self.subTest(path=path), mock.patch.object(sandbox, "HTTPConnection") as connect:
                conn = connect.return_value
                conn.getresponse.return_value = mock.Mock(status=200)
                conn.getresponse.return_value.read.return_value = raw
                self.assertEqual(sandbox.api(8189, path, body), expected)
                connect.assert_called_once_with("127.0.0.1", 8189, timeout=timeout)
                args = (method, path) if body is None else (
                    method, path, json.dumps(body).encode(), {"Content-Type": "application/json"})
                conn.request.assert_called_once_with(*args)
                conn.close.assert_called_once()
        with mock.patch.object(sandbox, "HTTPConnection") as connect:
            conn = connect.return_value
            conn.getresponse.return_value = mock.Mock(status=503)
            conn.getresponse.return_value.read.return_value = b"busy"
            with self.assertRaisesRegex(RuntimeError, r"/free 503: busy"):
                sandbox.api(8189, "/free", timeout=4)
            connect.assert_called_once_with("127.0.0.1", 8189, timeout=4)
            conn.close.assert_called_once()

    def test_quiesce_waits_for_idle_and_never_frees_busy_or_offline_server(self):
        lane = sandbox.Lane(self.root, drain=8)
        with (
            mock.patch.object(sandbox.comfy_server, "queue", side_effect=[{"running": 1}, {"running": 0}]),
            mock.patch.object(sandbox.time, "sleep") as nap,
            mock.patch.object(sandbox, "api") as api,
        ):
            self.assertEqual(lane._quiesce(), "freed")
        api.assert_called_once_with(sandbox.comfy_server.PORT, "/free", {"unload_models": True, "free_memory": True})
        nap.assert_called_once_with(2)
        with (
            mock.patch.object(sandbox.comfy_server, "queue", side_effect=ConnectionRefusedError),
            mock.patch.object(sandbox, "api") as api,
        ):
            self.assertEqual(lane._quiesce(), "offline")
        api.assert_not_called()
        with (
            mock.patch.object(sandbox.comfy_server, "queue", return_value={"running": 1}),
            mock.patch.object(sandbox.time, "monotonic", side_effect=[10., 19.]),
            mock.patch.object(sandbox, "api") as api,
        ):
            with self.assertRaisesRegex(RuntimeError, "stayed busy"):
                lane._quiesce()
        api.assert_not_called()

    def test_lease_uses_gpu_capacity_and_logs_release_even_on_failure(self):
        import host_info
        import setup_settings

        lane = sandbox.Lane(self.root, priority=1)
        with (
            mock.patch.object(sandbox, "api", return_value={"system": {}}) as api,
            mock.patch.object(host_info, "inventory", return_value={"devices": [{"name": "fixture"}]}),
            mock.patch.object(setup_settings, "configured_gpu_device", return_value="fixture"),
            mock.patch.object(host_info, "resolve_device", return_value={"device": {"vram_mib": 64}}),
            mock.patch.object(broker_runner, "gpu", return_value=nullcontext(({"id": "lease"}, None, None, None))) as gpu,
            mock.patch.object(lane, "_quiesce", return_value="freed"),
            mock.patch.object(sandbox.time, "monotonic", side_effect=[20., 21.26]),
            mock.patch.object(sandbox.time, "time", return_value=10.16),
        ):
            with self.assertRaisesRegex(RuntimeError, "fixture abort"), lane.lease("test") as deadline:
                self.assertEqual(deadline, 560.)
                raise RuntimeError("fixture abort")
        api.assert_called_once_with(sandbox.comfy_server.PORT, "/system_stats", timeout=3)
        self.assertEqual(gpu.call_args.args[:2], (
            {"model": "comfy-sandbox", "kind": "comfy-sandbox", "step": "test", "port": 8189,
             "resources": {"source": "sandbox_lane", "vram_mib": 64}, "weights": {}}, 1))
        self.assertEqual(lane.events, [
            dict(event="waiting", label="test", t=10.2),
            dict(event="leased", label="test", lease="lease", main="freed", t=10.2),
            dict(event="released", label="test", seconds=1.3, t=10.2),
        ])
        for invalid in (0, -1, None):
            with (
                mock.patch.object(sandbox, "api", return_value={}),
                mock.patch.object(host_info, "inventory", return_value={"devices": [{}]}),
                mock.patch.object(setup_settings, "configured_gpu_device"),
                mock.patch.object(host_info, "resolve_device", return_value={"device": {"vram_mib": invalid}}),
            ):
                self.assertIsNone(lane._device_vram_mib())

    def test_server_hands_off_matching_identity_and_stops_owned_process(self):
        lane = sandbox.Lane(self.root, port=8199)
        proc = mock.MagicMock(pid=47)
        proc.poll.return_value = None
        stats = {"argv": [str(self.comfy / "main.py")], "pytorch_version": "fixture"}
        environ = {"PATH": "fixture"}
        log = io.BytesIO()
        with (
            mock.patch.object(sandbox, "listening", return_value=False),
            mock.patch.object(sandbox.subprocess, "Popen", return_value=proc) as popen,
            mock.patch.object(sandbox, "api", side_effect=[ConnectionRefusedError(), {"system": stats}]) as api,
            mock.patch.object(sandbox.time, "sleep") as nap,
        ):
            with lane.server(self.comfy, self.root / "python", environ, log) as server:
                self.assertEqual((server.port, server.stats, server.alive()), (8199, stats, True))
                record = self.root / "data/artpipe/comfy/sandbox-server.json"
                self.assertEqual(json.loads(record.read_text())["pid"], 47)
        self.assertFalse(record.exists())
        popen.assert_called_once_with(
            [str(self.root / "python"), "-B", "-u", "-c", mock.ANY, str(self.comfy / "main.py"), "--listen", "127.0.0.1",
             "--port", "8199", "--offline", "--disable-auto-launch", "--cache-none", "--disable-smart-memory"],
            cwd=self.comfy, env={**environ, **sandbox.REPORTING_OFF}, stdin=subprocess.PIPE, stdout=log, stderr=log)
        self.assertEqual(api.call_args_list, [mock.call(8199, "/system_stats")] * 2)
        nap.assert_called_once_with(.5)
        proc.stdin.write.assert_called_once_with(b"1")
        proc.terminate.assert_called_once()
        proc.wait.assert_called_once_with(timeout=20)
        self.assertEqual([event["event"] for event in lane.events], ["started", "stopped"])
        proc.poll.return_value = 1
        self.assertFalse(server.alive())

    def test_child_is_registered_and_stopped_before_returning_the_lease(self):
        lane = sandbox.Lane(self.root)
        proc = mock.MagicMock(pid=47)
        proc.poll.return_value = None
        heartbeat = mock.Mock()

        @contextmanager
        def gpu(*_args, **_kwargs):
            yield {"id": "fixture"}, heartbeat, None, None
            stop.assert_called_once_with(proc)

        with (mock.patch.object(lane, "_device_vram_mib", return_value=8000),
              mock.patch.object(lane, "_quiesce", return_value="offline"),
              mock.patch.object(sandbox, "listening", return_value=False),
              mock.patch.object(sandbox.subprocess, "Popen", return_value=proc),
              mock.patch.object(sandbox, "api", return_value={"system": {
                  "argv": [str(self.comfy / "main.py")], "pytorch_version": "fixture"}}),
              mock.patch.object(sandbox, "stop") as stop,
              mock.patch.object(broker_runner, "gpu", side_effect=gpu),
              mock.patch("broker.owner", return_value={"pid": 123})):
            with lane.lease("fixture"), lane.server(self.comfy, self.root / "python", {}, io.BytesIO()):
                heartbeat.assert_any_call({"sandbox_child": {"pid": 123}})
                stop.assert_not_called()

    def test_server_rejects_invalid_startup_without_leaking_the_record(self):
        lane = sandbox.Lane(self.root)
        for poll, stats, error in (
            (2, {}, "exited during startup"), (None, {"argv": [], "pytorch_version": "fixture"}, "Unexpected sandbox server identity"),
            (None, {"argv": [str(self.comfy / "main.py")]}, "did not report a loaded PyTorch version"),
        ):
            proc = mock.MagicMock(pid=47, poll=mock.Mock(return_value=poll))
            with (
                self.subTest(error=error),
                mock.patch.object(sandbox, "listening", return_value=False),
                mock.patch.object(sandbox.subprocess, "Popen", return_value=proc),
                mock.patch.object(sandbox, "api", return_value={"system": stats}),
                self.assertRaisesRegex((ValueError, RuntimeError), error),
            ):
                with lane.server(self.comfy, "python", {}, io.BytesIO()):
                    self.fail("invalid startup yielded a server")
            self.assertFalse((self.root / "data/artpipe/comfy/sandbox-server.json").exists())

    def test_sandbox_recovers_lost_reply_and_retries_history(self):
        conn = mock.Mock()
        ids = []

        def request(method, path, *args):
            if method == "POST":
                ids.append(json.loads(args[0])["prompt_id"])

        def response():
            if conn.request.call_count in (1, 3):
                raise TimeoutError("busy")
            reply = mock.Mock(status=200)
            data = ({"queue_running": [[1, ids[0]]], "queue_pending": []} if conn.request.call_count == 2
                    else {ids[0]: {"status": {"status_str": "success"}}})
            reply.read.return_value = json.dumps(data).encode()
            return reply

        conn.request.side_effect = request
        conn.getresponse.side_effect = response
        server = sandbox.Server(8189, mock.Mock(), {})
        server.proc.poll.return_value = None
        with mock.patch.object(sandbox, "HTTPConnection", return_value=conn), mock.patch.object(sandbox.time, "sleep"):
            self.assertEqual(sandbox.render(server, {}, timeout=30)["outputs"], {})
        self.assertEqual(len(ids), 1)
        self.assertEqual(conn.close.call_count, 4)

    def test_render_records_success_execution_failure_and_timeout(self):
        for history, expected in (
            ({"status": {"status_str": "success"}, "outputs": {"9": {"images": ["fixture"]}}},
             {"seconds": 1.28, "outputs": {"9": {"images": ["fixture"]}}}),
            ({"status": {"status_str": "error", "messages": [["execution_error",
                                                           {"node_type": "Fixture", "exception_message": "failed"}]]}},
             {"error": "Fixture: failed"}),
        ):
            server = mock.Mock()
            server.api.side_effect = [{"prompt_id": "job"}, {"job": history}]
            with self.subTest(history=history), mock.patch.object(sandbox.time, "monotonic", side_effect=[10, 11, 11.28]):
                self.assertEqual(sandbox.render(server, {"graph": "fixture"}, timeout=5), expected)
            self.assertEqual(server.api.call_args_list, [mock.call("/prompt", {"prompt": {"graph": "fixture"}, "prompt_id": mock.ANY}),
                                                         mock.call("/history/job")])
        server = mock.Mock()
        server.api.return_value = {"prompt_id": "job"}
        with mock.patch.object(sandbox.time, "monotonic", side_effect=[10, 15]):
            with self.assertRaisesRegex(TimeoutError, "5 s"):
                sandbox.render(server, {}, timeout=5)

    def test_isolated_environment_uses_local_model_caches_without_manager(self):
        with mock.patch.object(sandbox.env, "environment", return_value={"PATH": "fixture-bin"}):
            interpreter, env = sandbox._environ(self.root, self.base, self.comfy)
        home = self.base / "home"
        self.assertEqual(interpreter, self.comfy / ".venv/bin/python")
        self.assertEqual(env, {"PATH": str(interpreter.parent) + sandbox.os.pathsep + "fixture-bin",
                               "HOME": str(home), "USERPROFILE": str(home), "VIRTUAL_ENV": str(self.comfy / ".venv"),
                               "UV_OFFLINE": "1", "CUDA_CACHE_PATH": str(home / "cuda"),
                               "TRITON_CACHE_DIR": str(home / "triton"),
                               "TORCHINDUCTOR_CACHE_DIR": str(home / "inductor")})
        self.assertFalse((self.comfy / "user/__manager").exists())

    def test_sandbox_allowlist_keeps_trial_nodes_and_excludes_manager(self):
        for name in ("ComfyUI-Manager", "experiment"):
            (self.comfy / "custom_nodes" / name).mkdir(parents=True)
        proc = mock.MagicMock()
        cmd = ["python", "-B", "-u", "main.py"]
        with mock.patch.object(sandbox.subprocess, "Popen", return_value=proc) as start:
            sandbox.start_child(cmd, self.comfy, {}, io.BytesIO(), lambda _pid: None)
            self.assertEqual(start.call_args.args[0][-3:],
                             ["--disable-all-custom-nodes", "--whitelist-custom-nodes", "experiment"])
            with self.assertRaisesRegex(ValueError, "Manager is disabled"):
                sandbox.start_child(cmd + ["--enable-manager"], self.comfy, {}, io.BytesIO(), lambda _pid: None)
            start.assert_called_once()

    def test_prepare_reuses_matching_state_and_rebuilds_only_when_idle(self):
        def checkout(_root, scratch, dest, live, pin, commit):
            self.assertEqual(scratch, self.base / "git")
            self.assertEqual(live, self.root / "comfyui" / dest.relative_to(self.comfy))
            self.assertEqual(commit, pin["commit"])
            dest.mkdir(parents=True, exist_ok=True)
            if dest == self.comfy:
                (dest / "custom_nodes").mkdir()

        with (
            mock.patch.object(sandbox.env, "_clean", return_value=(self.lock, "freeze")),
            mock.patch.object(sandbox.env, "_checkout", side_effect=checkout) as checkouts,
            mock.patch.object(sandbox.env, "_new_venv") as venv,
            mock.patch.object(sandbox.env, "_model_config", return_value=b"fixture"),
            mock.patch.object(sandbox.env, "_read", return_value=self.lock),
            mock.patch.object(sandbox, "listening", return_value=False) as listening,
            mock.patch.object(sandbox.time, "monotonic", side_effect=[10., 12.34, 12., 13.]),
        ):
            relative = "data/artpipe/comfy/sandbox"
            expected = {"ok": True, "sandbox": relative}
            self.assertEqual(sandbox.status(self.root), {"ok": True, "port": 8189, "listening": False, "prepared": False})
            self.assertEqual(sandbox.prepare(self.root), {**expected, "reused": False, "seconds": 2.3})
            venv.assert_called_once_with(self.root, self.comfy / ".venv",
                                         self.root / "comfyui/.venv/bin/python", "freeze")
            self.assertEqual(checkouts.call_count, 2)
            self.assertEqual((self.comfy / sandbox.env.PATHS).read_bytes(), b"fixture")
            self.assertEqual(sandbox.read_state(self.root)["runs"], 0)
            self.assertEqual(sandbox.prepare(self.root), {**expected, "reused": True, "experi" "mental": {}})
            self.assertEqual(checkouts.call_count, 2)
            self.assertEqual(sandbox.status(self.root), {"ok": True, "port": 8189, "listening": False, "prepared": True,
                                                        "experi" "mental": {}, "runs": 0, "matches_lock": True})
            listening.return_value = True
            with self.assertRaisesRegex(RuntimeError, "Stop the running sandbox before rebuilding"):
                sandbox.prepare(self.root, rebuild=True)
            listening.return_value = False
            self.assertEqual(sandbox.prepare(self.root, rebuild=True), {**expected, "reused": False, "seconds": 1.})
            self.assertEqual(sandbox.reset(self.root), {"ok": True, "removed": relative})
            self.assertFalse(self.base.exists())

    def test_prepare_with_other_packages_needs_approval_and_keeps_the_lock_apart(self):
        pins = self.root / "pins.txt"
        pins.write_text("torch==2.0\n")
        with (mock.patch.object(sandbox.env, "_clean", return_value=(self.lock, "torch==1.0\n")),
              mock.patch.object(sandbox.env, "_checkout", side_effect=lambda r, s, dest, *a: dest.mkdir(parents=True)),
              mock.patch.object(sandbox.env, "_new_venv") as venv,
              mock.patch.object(sandbox.env, "_model_config", return_value=b"fixture"),
              mock.patch.object(sandbox.env, "_read", return_value=self.lock),
              mock.patch.object(sandbox, "listening", return_value=False)):
            refused = sandbox.prepare(self.root, packages=pins)
            self.assertEqual((refused["ok"], refused["decision"]), (False, "approval"))
            venv.assert_not_called()
            self.assertTrue(sandbox.prepare(self.root, packages=pins, approve="owner ok")["ok"])
            self.assertEqual(venv.call_args.args[-1], "torch==2.0\n")
            self.assertFalse(sandbox.status(self.root)["matches_lock"])
            self.assertEqual(sandbox.read_state(self.root)["approved"], "owner ok")

    def test_a_named_sandbox_lives_beside_the_shared_one(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import comfy_sandbox; print(comfy_sandbox.SANDBOX.name)")
        for name, folder in (("", "sandbox"), ("cu130", "sandbox-cu130"), ("../x", None)):
            with self.subTest(name=name), mock.patch.object(subprocess, "Popen", _REAL_POPEN):
                out = _REAL_RUN([sys.executable, "-B", "-c", code, str(Path(sandbox.__file__).parent)], text=True,
                                capture_output=True, env={**os.environ, "ARTPIPE_SANDBOX": name})
                self.assertEqual(out.stdout.strip() if folder else out.returncode, folder or 1, out.stderr)

    def test_node_install_records_review_only_after_approval(self):
        self.prepare_state()
        git_dir = self.base / "git"
        git_dir.mkdir()
        (git_dir / "fixture.git").mkdir()
        (self.comfy / "custom_nodes").mkdir()
        url = "https://example.org/local-addon.git"
        dest = self.comfy / "custom_nodes/local-addon"
        python = self.comfy / ".venv/bin/python"

        def checkout(root, scratch, folder, live, pin, ref):
            self.assertEqual((root, scratch, folder, live, ref),
                             (self.root, git_dir, dest, self.root / "comfyui/custom_nodes/local-addon", "v1"))
            self.assertEqual(pin, {"url": url})
            pin["commit"] = "fixture-pin"
            folder.mkdir()
            (folder / "requirements.txt").write_text("fixture-package==1\n")

        with (
            mock.patch.object(sandbox, "listening", return_value=False),
            mock.patch.object(sandbox.env, "_source", side_effect=lambda _root, requested: requested),
            mock.patch.object(sandbox.env, "_checkout", side_effect=checkout),
            mock.patch.object(sandbox.env, "_freeze", return_value=["installed"]),
            mock.patch.object(sandbox.env, "review_repository", return_value={"license": "MIT", "origin": "fixture"}),
            mock.patch.object(sandbox.env, "dependency_dry_run", return_value={"changes": ["fixture"]}) as deps,
            mock.patch.object(sandbox.comfy_policy, "decide", return_value={"decision": "approval"}),
            mock.patch.object(sandbox.env, "_uv") as install,
            mock.patch.object(sandbox.subprocess, "run") as git,
        ):
            with self.assertRaisesRegex(ValueError, "Expected URL@REF"):
                sandbox.node(self.root, url)
            with self.assertRaisesRegex(ValueError, "already in the sandbox"):
                sandbox.node(self.root, "https://example.org/sample.git@v1")
            result = sandbox.node(self.root, f"{url}@v1")
            self.assertEqual(result, {"ok": False, "node": "local-addon", "commit": "fixture-pin",
                                      "review": {"license": "MIT", "origin": "fixture"},
                                      "dependencies": {"changes": ["fixture"]}, "decision": "approval",
                                      "error": "Owner approval required. Nothing was installed"})
            self.assertFalse(dest.exists())
            git.assert_called_once_with(["git", "-C", str(git_dir / "fixture.git"), "worktree", "prune"],
                                        capture_output=True)
            install.assert_not_called()
            recorded = sandbox.node(self.root, f"{url}@v1", approve="fixture permission")
            self.assertTrue(recorded["installed"])
            install.assert_called_once_with(self.root, "pip", "install", "--python", python, "-r", dest / "requirements.txt")
            self.assertEqual(deps.call_args.args, (self.root, python, [dest / "requirements.txt"], ["installed"]))
        state = sandbox.read_state(self.root)
        self.assertEqual(set(state["nodes"]["local-addon"]), {"url", "commit", "license", "origin", "approved", "added"})
        self.assertEqual(state["nodes"]["local-addon"]["url"], url)
        self.assertEqual(state["nodes"]["local-addon"]["license"], "MIT")
        self.assertEqual(state["nodes"]["local-addon"]["commit"], "fixture-pin")
        with mock.patch.object(sandbox.env, "_read", return_value=self.lock), mock.patch.object(sandbox.env, "update") as update:
            sandbox.promote(self.root, "local-addon", apply=False)
        update.assert_called_once_with(self.root, "core-v1", [f"{url}@fixture-pin"], action="add",
                                       apply=False, approve="fixture permission")

    def test_canary_records_goldens_only_for_the_locked_clean_sandbox(self):
        self.prepare_state(nodes={"extra": {}})
        with mock.patch.object(sandbox.env, "_read", return_value=self.lock):
            with self.assertRaisesRegex(ValueError, "without trial nodes"):
                sandbox.canary(self.root, record=True)
        self.prepare_state(lock={**self.lock, "pip_freeze_sha256": "other"})
        with mock.patch.object(sandbox.env, "_read", return_value=self.lock):
            with self.assertRaisesRegex(ValueError, "does not match comfyui.lock.json"):
                sandbox.canary(self.root, record=True)
        self.prepare_state()
        for record in (False, True):
            with (
                self.subTest(record=record),
                mock.patch.object(sandbox.env, "_read", return_value=self.lock),
                mock.patch.object(sandbox.env, "environment", return_value={"PATH": "fixture-bin"}),
                mock.patch.object(comfy_smoke, "run", return_value={"ok": True, "renders": {"probe": "result"}}),
                mock.patch.object(sandbox.comfy_canary, "evaluate", return_value={"ok": False, "not_run": ["video"]}),
                mock.patch.object(sandbox.comfy_canary, "record", return_value="golden") as write,
            ):
                found = sandbox.canary(self.root, families=["fixture"], **({"record": True} if record else {}))
            self.assertEqual(found["ok"], record)
            self.assertEqual(found["canary"]["not_run"], [])
            if record:
                self.assertEqual(found["recorded"], "golden")
                write.assert_called_once_with(self.root, {"probe": "result"}, "sandbox:core-v1")
            else:
                write.assert_not_called()

    def test_run_graph_binds_files_preserves_seeds_and_records_saved_outputs(self):
        state = self.prepare_state(nodes={"addon": {"license": "MIT"}})
        del state["runs"]
        (self.base / "state.json").write_text(json.dumps(state))
        work = self.root / "workflow.json"
        png = self.root / "source.png"
        Image.new("RGBA", (3, 2), (30, 80, 200, 255)).save(png)
        model_file = self.root / "fixture.glb"
        model_file.write_bytes(b"mock mesh")
        graph = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "unused.png"}},
            "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "old"}},
            "3": {"class_type": "KSampler", "inputs": {"noise_seed": 41}},
            "4": {"class_type": "Load3DAdvanced", "inputs": {"model_file": "unused.glb"}},
            "5": {"class_type": "FixtureMetadata", "inputs": {"image": str(png)}},
        }
        work.write_text(json.dumps(graph))
        step = {"kind": "comfygraph", "graph": work.name, "files": [png.name, model_file.name],
                "set": {"1.image": {"file": 0}, "4.model_file": {"file": 1}},
                "save": {"preview.png": "2"}}
        brief = self.root / "brief.json"
        brief.write_text(json.dumps({"steps": [{"kind": "other"}, step]}))
        server = mock.Mock()
        lane_factory = mock.Mock()
        lane = lane_factory.return_value
        locked = leased = False

        @contextmanager
        def file_lock(_path):
            nonlocal locked
            self.assertFalse(locked)
            locked = True
            try:
                yield
            finally:
                locked = False

        @contextmanager
        def take_lease(*_args, **_kwargs):
            nonlocal leased
            self.assertFalse(locked)
            leased = True
            try:
                yield 100.
            finally:
                leased = False

        @contextmanager
        def start_server(*_args):
            self.assertTrue(leased and locked)
            try:
                yield server
            finally:
                self.assertTrue(leased and locked)

        lane.lease.side_effect = take_lease
        lane.server.side_effect = start_server
        lane.attach_mock(server.api, "sandbox_api")
        lane.events = [{"event": "fixture"}]
        server.alive.return_value = True
        tag = sandbox.comfy_canary.sha(png)[:16] + ".png"
        model_tag = sandbox.comfy_canary.sha(model_file)[:16] + ".glb"
        model = {"path": "fixture.safetensors", "sha256": "fixture-digest", "license": "fixture-license"}

        def render(_server, bound, *, timeout):
            self.assertIs(_server, server)
            self.assertEqual(timeout, 30.)
            self.assertEqual(bound["1"]["inputs"]["image"], f"artpipe/{tag}")
            self.assertEqual((self.comfy / "input/artpipe" / tag).read_bytes(), png.read_bytes())
            self.assertEqual(bound["4"]["inputs"]["model_file"], f"artpipe/{model_tag}")
            self.assertEqual((self.comfy / "input/3d/artpipe" / model_tag).read_bytes(), model_file.read_bytes())
            self.assertEqual(bound["5"]["inputs"]["image"], str(png))
            prefix = bound["2"]["inputs"]["filename_prefix"]
            self.assertTrue(prefix.startswith("sandbox/"))
            target = self.comfy / "output" / (prefix + "_00000_.png")
            target.parent.mkdir(parents=True)
            target.write_bytes(png.read_bytes())
            (target.parent / (prefix.rsplit("/", 1)[1] + "_99999_.png")).write_bytes(b"ignored later file")
            self.assertEqual(bound["3"]["inputs"]["noise_seed"], 41)
            return {"seconds": .75, "outputs": {"Fixture": "ignored"}}

        with (
            mock.patch.object(paths, "code_root", self.root),
            mock.patch.object(sandbox.env, "environment", return_value={"PATH": "fixture-bin"}),
            mock.patch.object(sandbox, "Lane", lane_factory),
            mock.patch.object(sandbox, "render_lock", side_effect=file_lock),
            mock.patch.object(sandbox.time, "monotonic", return_value=55.),
            mock.patch.object(model_registry, "load_locks", return_value=[]),
            mock.patch.object(graph_api, "pinned", return_value=([model], [])),
            mock.patch.object(sandbox, "render", side_effect=render) as run_render,
        ):
            server.api.return_value = {node["class_type"]: {} for node in graph.values()}
            result = sandbox.run_graph(self.root, brief.name)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["render"], {"seconds": .75})
            self.assertEqual(result["seeds"], {"3.noise_seed": 41})
            out = self.root / result["run"]
            self.assertEqual((out / "preview.png").read_bytes(), png.read_bytes())
            self.assertEqual(result["outputs"], {"preview.png": {"node": "2", "sha256": sandbox.comfy_canary.sha(png),
                                                                 "size": [3, 2]}})
            record = json.loads((out / "graph.json").read_text())
            self.assertEqual(record["models"], [model])
            self.assertEqual(record["experi" "mental_nodes"], {"addon": {"license": "MIT"}})
            self.assertEqual(record["lane"], [{"event": "fixture"}])
            self.assertEqual(sandbox.read_state(self.root)["runs"], 1)
            lane.assert_has_calls([mock.call.lease("sandbox-run", warm_weights=(self.root / "fixture.safetensors",)),
                                   mock.call.server(self.comfy, mock.ANY, mock.ANY, mock.ANY),
                                   mock.call.sandbox_api("/object_info")])
            server.api.reset_mock()
            lane.lease.reset_mock()
            server.api.return_value = {node["class_type"]: {} for key, node in graph.items() if key != "2"}
            with mock.patch.object(sandbox.comfy_policy, "catalog", return_value={}) as catalog:
                missing = sandbox.run_graph(self.root, step)
            catalog.assert_called_once_with(self.root / "comfyui")
            self.assertEqual(missing, {"ok": False, "error": "Missing nodes in the sandbox", "requests": {
                "SaveImage": "No registry entry provides SaveImage. Find its repository, then ./art comfy sandbox node URL@COMMIT",
            }})
            server.api.assert_called_once_with("/object_info")
            lane.lease.assert_called_once()
            lane.lease.reset_mock()
            with mock.patch.object(graph_api, "pinned", return_value=([], [{"file": "fixture.safetensors"}])), (
                mock.patch.object(graph_api, "model_request", return_value="fixture request")
            ):
                missing = sandbox.run_graph(self.root, step)
            self.assertEqual(missing, {"ok": False, "error": "Unpinned models",
                                       "problems": [{"file": "fixture.safetensors", "request": "fixture request"}]})
            lane.lease.assert_not_called()
            # A graph without staged files still has an input directory and reports missing saves.

            shutil.rmtree(self.comfy / "input")
            no_file = self.root / "no-file.json"
            no_file.write_text(json.dumps({"2": {"class_type": "SaveImage", "inputs": {"filename_prefix": "fixture"}}}))
            server.api.return_value = {"SaveImage": {}}
            run_render.side_effect = None
            run_render.return_value = {"seconds": .3}
            missed = sandbox.run_graph(self.root, {"graph": no_file.name, "save": {"preview.png": "2"}})
            self.assertTrue((self.comfy / "input/artpipe").is_dir())
            self.assertFalse(missed["ok"])
            self.assertEqual(missed["render"], {"seconds": .3, "errors": ["Node 2 saved no files"]})

    def test_sandbox_cli_exposes_action_arguments_and_dispatches(self):
        parser = argparse.ArgumentParser()
        sandbox.add_commands(parser.add_subparsers(required=True))
        node_args = parser.parse_args(["sandbox", "node", "fixture@v1", "--approve", "permission"])
        self.assertEqual((node_args.spec, node_args.approve), ("fixture@v1", "permission"))
        help_ = parser._subparsers._group_actions[0].choices["sandbox"].format_help()
        self.assertIn("compare every engine family with golden outputs", help_)
        stdout = io.StringIO()
        with redirect_stdout(stdout), self.assertRaises(SystemExit):
            parser.parse_args(["sandbox", "node", "--help"])
        self.assertIn("URL@REF", stdout.getvalue())
        self.assertIn("--approve NOTE", stdout.getvalue())
        with mock.patch.object(sandbox, "node", return_value={"ok": True}) as add:
            self.assertEqual(sandbox.command(node_args), {"ok": True})
        add.assert_called_once_with(sandbox.ROOT, "fixture@v1", approve="permission")
        for action, tail, handler in (("status", [], "status"), ("canary", [], "canary"),
                                      ("run", ["brief.json"], "run_graph"), ("promote", ["fixture"], "promote"),
                                      ("reset", [], "reset")):
            with self.subTest(action=action), mock.patch.object(sandbox, handler, return_value={"ok": True}) as call:
                self.assertEqual(sandbox.command(parser.parse_args(["sandbox", action, *tail])), {"ok": True})
                call.assert_called_once()

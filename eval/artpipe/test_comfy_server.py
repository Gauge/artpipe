"""Offline runtime tests, plus two explicit opt-in loopback checks."""

import base64
import contextlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import comfy_env
import comfy_graphs
import comfy_memory
import comfy_server as server
import comfy_triage
import comfy_unit
import broker_runner
import main
import paths
from picture_choice import SDXL
from broker_runner import gpu as broker_gpu
from runs import Run

BRIEF = {"goal": "prop", **SDXL, "prompt": "A cup", "seed": 17, "finish": False}
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)

def setUpModule():
    """These queues are real: how much memory other programs leave free on this machine must not decide."""
    unittest.enterModuleContext(mock.patch("host_info._physical_ram_mib", return_value=64000))


def node(outputs, **fields):
    return {"output": outputs, "input": {"required": {k: [v] for k, v in fields.items()}}}


def catalog():
    nodes = {
        "CheckpointLoaderSimple": node(["MODEL", "CLIP", "VAE"], ckpt_name=["sd_xl_base_1.0.safetensors"]),
        "CLIPTextEncode": node(["CONDITIONING"], text="STRING", clip="CLIP"),
        "EmptyLatentImage": node(["LATENT"], width="INT", height="INT", batch_size="INT"),
        "KSampler": node(["LATENT"], model="MODEL", positive="CONDITIONING", negative="CONDITIONING",
                         latent_image="LATENT", seed="INT", steps="INT", cfg="FLOAT", denoise="FLOAT",
                         sampler_name=["dpmpp_2m"]),
        "VAEDecode": node(["IMAGE"], samples="LATENT", vae="VAE"),
        "SaveImage": node([], filename_prefix="STRING", images="IMAGE"),
    }
    nodes["KSampler"]["input"]["required"]["scheduler"] = ["COMBO", {"options": ["karras"]}]
    return nodes


def history(message=None, node_id="5", node_type="KSampler"):
    status = {"status_str": "success", "messages": []}
    if message:
        status = {"status_str": "error", "messages": [["execution_error", {
            "node_id": node_id, "node_type": node_type, "exception_type": "RuntimeError",
            "exception_message": message, "traceback": ["do not include this"],
        }]]}
    return {"status": status}


class Clock:
    now = 0

    def monotonic(self):
        return self.now

    def time(self):
        return 2_000_000_000 + self.now

    def sleep(self, seconds):
        self.now += seconds
        if self.now > 30:
            raise AssertionError("Unexpected wait in simulated time")


class Stub:
    """Substitute the HTTP transport. Exercise JSON encoding and real error handling."""

    def __init__(self, fixture):
        self.fixture = fixture

    def request(self, method, path, body=None, headers=None):
        self.path = path
        if method == "GET":
            self.get()
        else:
            assert (method, path) == ("POST", "/prompt")
            self.post(json.loads(body))

    def reply(self, body, status=200):
        self.response = io.BytesIO(json.dumps(body).encode())
        self.response.status = status

    def getresponse(self):
        return self.response

    def close(self):
        pass

    def get(self):
        fixture = self.fixture
        fixture.calls.append(self.path)
        if self.path.startswith("/history/"):
            key = self.path.split("/")[-1]
            self.reply({key: fixture.history[key]} if key in fixture.history else {})
        elif self.path == "/system_stats":
            free = 250 if fixture.posts else 500
            self.reply({"system": {"ram_total": 2000 << 20, "ram_free": free << 20,
                                   "comfyui_version": "test", "argv": fixture.argv},
                        "devices": [{"name": "GPU", "type": "cuda", "vram_total": 1000 << 20,
                                     "vram_free": free << 20, "torch_vram_total": 300 << 20,
                                     "torch_vram_free": 50 << 20}]})
        elif self.path == "/object_info":
            self.reply(fixture.nodes)
        elif self.path.startswith("/object_info/"):
            cls = self.path.split("/")[-1]
            self.reply({cls: fixture.nodes[cls]} if cls in fixture.nodes else {})
        elif self.path == "/queue":
            self.reply(fixture.queue)
        else:
            self.reply({}, 404)

    def post(self, data):
        fixture = self.fixture
        fixture.posts.append(self.path)
        if fixture.on_post:
            fixture.on_post()
        if fixture.reject:
            self.reply(fixture.reject, 400)
            return
        key = data["prompt_id"]
        if fixture.failure:
            fixture.history[key] = history(fixture.failure)
            self.reply({"prompt_id": key, "node_errors": {}})
            return
        graph = data["prompt"]
        prefix = next(n["inputs"]["filename_prefix"] for n in graph.values() if n["class_type"] == "SaveImage")
        path = fixture.root / "comfyui/output" / prefix
        path.parent.mkdir(parents=True)
        size = next(n["inputs"]["batch_size"] for n in graph.values() if n["class_type"] == "EmptyLatentImage")
        for i in range(size):
            path.with_name(path.name + f"_{i:05}_.png").write_bytes(PNG)
        if fixture.defer:
            fixture.queue["queue_running"] = [[1, key, graph]]
        else:
            fixture.history[key] = history()
        self.reply({"prompt_id": key, "node_errors": {}})


class Sandbox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(exist_ok=True, parents=True)
        sandbox = tempfile.TemporaryDirectory(dir=tmp)
        cls.addClassCleanup(sandbox.cleanup)
        cls.base = Path(sandbox.name)

    def setUp(self):
        # Only create files for tests that exercise manifests, locks or logs.
        self.root = self.base / self._testMethodName
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        enter = self.stack.enter_context
        # Bind the lazy CLI module explicitly so its first import cannot retain this fixture.
        enter(mock.patch.object(comfy_env, "ROOT", self.root))
        enter(mock.patch.object(paths, "runtime_home", self.root))
        enter(mock.patch.multiple(server, ROOT=self.root, code_root=self.root, PORT=58123,
                                  LOG=self.root / "test.log", GUARD=self.root / "guard", LOCK=self.root / "lock"))


class ServicePathsTests(Sandbox):
    def test_only_shared_outer_start_uses_a_compatible_user_manager(self):
        with (mock.patch.object(sys, "platform", "linux"),
              mock.patch.object(comfy_unit, "owns", return_value=False) as owns,
              mock.patch.object(comfy_unit.shutil, "which", return_value="/bin/tool") as which,
              mock.patch.object(comfy_unit.subprocess, "run") as run):
            self.assertFalse(comfy_unit.available(58123))
            with mock.patch.dict(os.environ, {comfy_unit.UNIT_FLAGS: "[]"}):
                self.assertFalse(comfy_unit.available(8188))
            owns.return_value = True
            self.assertFalse(comfy_unit.available(8188))
            owns.return_value = False
            which.return_value = None
            self.assertFalse(comfy_unit.available(8188))
            run.assert_not_called()
            which.return_value = "/bin/tool"
            for status, version, supported in ((1, "", False), (0, "249", False), (0, "262.2", True)):
                run.return_value = SimpleNamespace(returncode=status, stdout=version)
                self.assertEqual(comfy_unit.available(8188), supported)
                self.assertIn("--user", run.call_args.args[0])
            run.side_effect = OSError("no user manager")
            self.assertFalse(comfy_unit.available(8188))

    def test_unit_rebuilds_launcher_view_without_job_data_or_worker_paths(self):
        base = self.root / "staged"
        worker = base / "repo/.worktrees/repo/sample"
        script = self.root / "comfyui/main.py"
        script.parent.mkdir(parents=True)
        script.touch()
        steps = [{"prompt": "private brief", "offload": {"method": "cpu_vae", "flags": ["--reserve-vram=1.25"]}}]
        flags = ["--cache-none", "--cpu-vae", "--reserve-vram", "1.25"]
        info = {"ok": True, "managed": True, "unit": comfy_unit.UNIT, "flags": flags, "idle_timeout": 9}

        def launch(command, **kwargs):
            # The nested CLI takes the same guard before it can become ready.
            with server.render_lock(server.GUARD, blocking=False):
                return SimpleNamespace(returncode=0)

        with (mock.patch.object(server, "code_root", worker),
              mock.patch.dict(os.environ,
                              ARTPIPE_LAUNCHER=str(base / "custom-art"),
                              ARTPIPE_SERVICE_TOOLS=str(base / "repo/tools/artpipe"),
                              ARTPIPE_SERVICE_TMP=str(base / "tmp/comfyui"),
                              ARTPIPE_LAUNCHER_ENV=json.dumps({"CUSTOM_MODE": "0"})),
              mock.patch.object(server, "socket") as sockets,
              mock.patch.object(server, "health", return_value=info),
              mock.patch.object(server.comfy_launch, "check_python") as check_python,
              mock.patch.object(server, "_spawn") as direct,
              mock.patch.object(comfy_unit, "available", return_value=True),
              mock.patch.object(comfy_unit, "_loaded", return_value=False),
              mock.patch.object(comfy_unit.subprocess, "run", side_effect=launch) as run):
            sockets.socket.return_value.__enter__.return_value.connect_ex.return_value = 1
            self.assertTrue(server.start("cache-none", 9, steps, 30)["started"])
            self.assertEqual(check_python.call_args.args[0], self.root / "comfyui/.venv" / comfy_env.PYTHON)
            command = run.call_args.args[0]
            self.assertTrue(15 < run.call_args.kwargs["timeout"] <= 45)
            self.assertEqual(command[:2], ["systemd-run", "--user"])
            for part in ("--unit=artpipe-comfyui.service", "--collect", "--property=Type=forking",
                         "--property=ExitType=cgroup", "--property=TimeoutStopSec=15s",
                         f"--working-directory={base / 'repo'}", f"--setenv=ARTPIPE_HOME={self.root}",
                         f"--setenv=TMPDIR={base / 'tmp/comfyui'}", "--setenv=CUSTOM_MODE=0",
                         f"--setenv={comfy_unit.UNIT_FLAGS}={json.dumps(flags)}"):
                self.assertIn(part, command)
            self.assertEqual(command[-9:-1], [str(base / "custom-art"), "comfy", "start",
                                               "--profile", "cache-none", "--idle-timeout", "9", "--startup-timeout"])
            self.assertTrue(0 < int(command[-1]) <= 30)
            self.assertNotIn("private brief", str(command))
            self.assertNotIn(str(worker), str(command))
            info.pop("unit")
            with self.assertRaisesRegex(RuntimeError, "ownership"):
                server.start("cache-none", 9, steps)
            direct.assert_not_called()

    def test_unit_refusal_or_timeout_never_falls_back_to_a_second_process(self):
        tools = self.root / "tools/artpipe"
        args = (self.root, tools, self.root / "tmp", 8188, "default", 0, [], 2)
        with (mock.patch.object(comfy_unit, "_loaded", return_value=False),
              mock.patch.object(comfy_unit.subprocess, "run") as run):
            run.return_value = SimpleNamespace(returncode=1, stderr="already loaded")
            with self.assertRaisesRegex(RuntimeError, "already loaded"):
                comfy_unit.launch(*args)
            self.assertIn(str(self.root / "art"), run.call_args.args[0])
            run.side_effect = comfy_unit.subprocess.TimeoutExpired("systemd-run", 2)
            with self.assertRaises(TimeoutError):
                comfy_unit.launch(*args)
            self.assertEqual(run.call_count, 2)

    def test_restart_waits_for_old_watcher_without_replacing_a_live_unit(self):
        args = (self.root, self.root / "tools/artpipe", self.root / "tmp", 8188, "default", 0, [], 10)
        with (mock.patch.object(comfy_unit, "time", Clock()),
              mock.patch.object(comfy_unit.subprocess, "run") as run):
            loaded = SimpleNamespace(stdout="loaded\n")
            run.side_effect = [loaded, loaded, SimpleNamespace(stdout="not-found\n"), SimpleNamespace(returncode=0)]
            comfy_unit.launch(*args)
            self.assertEqual([c.args[0][0] for c in run.call_args_list], ["systemctl"] * 3 + ["systemd-run"])
            self.assertLess(run.call_args.kwargs["timeout"], 25)
            run.reset_mock()
            run.side_effect = None
            run.return_value = loaded
            with self.assertRaisesRegex(TimeoutError, "Previous"):
                comfy_unit.launch(*args)
            self.assertTrue(all(c.args[0][0] == "systemctl" for c in run.call_args_list))

    def test_inner_launch_revalidates_only_memory_flags(self):
        with mock.patch.dict(os.environ, {comfy_unit.UNIT_FLAGS: '["--listen"]'}):
            with self.assertRaisesRegex(ValueError, "Unknown memory flag"):
                server.start("default", 0)
            self.assertNotIn(comfy_unit.UNIT_FLAGS, server._service_env())

    def test_detached_process_uses_stable_service_paths(self):
        base = self.root / "staged"
        repo = base / "repo"
        worker = repo / ".worktrees/repo/sample"
        other = self.root / "shared"
        worker.mkdir(parents=True)
        with (mock.patch.object(server, "code_root", worker),
              mock.patch.dict(os.environ,
                              ARTPIPE_SERVICE_TOOLS=str(repo / "tools/artpipe"),
                              ARTPIPE_SERVICE_TMP=str(base / "tmp/comfyui"),
                              PWD=str(worker),
                              OLDPWD=str(worker), TMPDIR=str(worker), PYENV_DIR=str(worker),
                              PYTHONPATH=os.pathsep.join(map(str, [worker / "tools/artpipe", other]))),
              mock.patch.object(server.subprocess, "Popen") as spawn):
            server._spawn(["unused"])
            tools, scratch = server._service_paths()
        self.assertEqual(tools, repo / "tools/artpipe")
        self.assertEqual(scratch, base / "tmp/comfyui")
        self.assertTrue(scratch.is_dir())
        self.assertEqual(spawn.call_args.kwargs["cwd"], self.root)
        env = spawn.call_args.kwargs["env"]
        for name in ("TMPDIR", "TEMP", "TMP"):
            self.assertEqual(env[name], str(scratch))
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep), [str(tools), str(other)])
        self.assertEqual(env["ARTPIPE_HOME"], str(self.root))
        self.assertEqual(env["PWD"], str(self.root))
        self.assertNotIn("OLDPWD", env)
        self.assertNotIn("PYENV_DIR", env)

    def test_regular_checkout_uses_runtime_scratch(self):
        with mock.patch.dict(os.environ,
                             ARTPIPE_SERVICE_TOOLS=str(self.root / "unrelated/tools/artpipe"),
                             ARTPIPE_SERVICE_TMP=str(self.root / "unrelated/tmp")):
            self.assertEqual(server._service_paths(),
                             (self.root / "tools/artpipe", self.root / "data/artpipe/tmp/comfyui"))


class RuntimeTests(Sandbox):
    def setUp(self):
        super().setUp()
        self.nodes, self.history = catalog(), {}
        self.queue = {"queue_running": [], "queue_pending": []}
        self.calls, self.posts, self.argv = [], [], []
        self.reject, self.failure, self.defer = None, None, False
        self.on_post = None
        self.clock = Clock()
        enter = self.stack.enter_context
        enter(mock.patch.multiple(server, HTTPConnection=lambda *a, **kw: Stub(self), time=self.clock,
                                  _spawn=mock.Mock(side_effect=AssertionError("unexpected server launch")),
                                  render_lock=lambda *a, **kw: contextlib.nullcontext()))
        enter(mock.patch.dict(os.environ, COLUMNS="80", LINES="24"))  # Avoid terminal probes on redirected logs.
        enter(mock.patch.object(comfy_graphs, "time", self.clock))
        enter(mock.patch.object(main.profiles, "runtime_home", self.root))
        enter(mock.patch.object(main.probe, "runtime_home", self.root))
        self.cards = enter(mock.patch.object(main.probe, "nvidia", return_value=[{"name": "GPU", "type": "cuda", "vram_mib": 8192}]))
        weights = [{"group": "sdxl", "bytes": 128, "sha256": "0" * 64,
                    "path": "comfyui/models/checkpoints/sd_xl_base_1.0.safetensors"}]
        # Keep real output and manifest hashes. Image decoding belongs to asset tests.
        digest = main.sha

        def check_png(path, **kwargs):
            self.assertEqual(path.read_bytes(), PNG)
            return {"path": path.relative_to(self.root).as_posix(),
                    "sha256": digest(path), "bytes": len(PNG)}

        enter(mock.patch.multiple(main, ROOT=self.root, OUT=self.root / "output/artpipe", time=self.clock,
                                  __file__=str(self.root / "tools/artpipe/main.py"),
                                  locks=lambda: weights, render_lock=contextlib.nullcontext,
                                  missing_packages=lambda packages: [],
                                  sha=lambda p: "0" * 64 if p.name.endswith(".lock.json") else digest(p)))
        enter(mock.patch.object(main, "runtime_home", self.root))
        enter(mock.patch("installation.Plan.require"))
        enter(mock.patch("ways.warnings", return_value=[]))     # the lock list above has only one way's files
        enter(mock.patch("execution.fingerprint", return_value={"test": "fake-runtime"}))
        enter(mock.patch.object(main.model_registry.Verifier, "verify", return_value=([], [])))
        enter(mock.patch.object(main.acceptance.Gates, "inspect", side_effect=check_png))
        # These fixtures exercise the main lane after memory has been measured.
        enter(mock.patch.object(main.Broker, "graph_evidence",
                                return_value={"measured": True, "fault": None, "peak": 555}))
        # The broker has separate lease/lock tests. Keep prompt tests synchronous and disk-free.
        self.heartbeats = []

        @contextlib.contextmanager
        def gpu(job, priority, free, queued):
            queued("test-job")
            yield {"usage": {"free_vram_mib": free()}}, self.heartbeats.append, SimpleNamespace(is_set=lambda: False), {}

        enter(mock.patch.object(main.broker_runner, "gpu", gpu))
        enter(contextlib.redirect_stderr(io.StringIO()))

    def cli(self, *args):
        stdout = io.StringIO()
        with mock.patch.object(sys, "argv", ["art", *args]), contextlib.redirect_stdout(stdout):
            rc = main.cli()
        result = json.loads(stdout.getvalue())
        self.assertEqual(rc, 0 if result["ok"] else 1)
        return result

    def test_no_implicit_card_on_a_two_card_machine(self):
        self.cards.return_value = [{"name": "GPU", "type": "cuda", "vram_mib": 8192}] * 2
        with mock.patch.dict(os.environ, ARTPIPE_GPU_DEVICE="unset"):
            self.assertIn("gpu_device", main.doctor(False, main.validate(BRIEF)["steps"])["missing_or_changed"])
            with self.assertRaisesRegex(ValueError, "gpu_device"):
                main.run(BRIEF)
        self.assertFalse(self.posts)

    def test_health_requires_object_info_and_stop_refuses_busy_or_unowned(self):
        self.assertTrue(self.cli("comfy", "health")["ok"])
        self.nodes = {}
        self.assertFalse(self.cli("comfy", "health")["ok"])
        for key in ("queue_running", "queue_pending"):
            self.queue[key] = [[0, "other"]]
            self.assertIn("busy", self.cli("comfy", "stop")["error"])
            self.queue[key].clear()
        with mock.patch.object(server, "queue", side_effect=OSError("offline")), \
                mock.patch.object(server, "_process") as process:
            self.assertIn("empty queue", self.cli("comfy", "stop")["error"])
            process.assert_not_called()
        self.assertIn("verified", self.cli("comfy", "stop")["error"])
        self.assertEqual(self.posts, [])

    def test_managed_start_reuse_and_guarded_stop(self):
        script = self.root / "comfyui/main.py"
        script.parent.mkdir(parents=True)
        script.touch()
        child = mock.Mock(pid=42)
        child.poll.return_value = None
        child.create_time.return_value = 17
        child.username.return_value = "tester"
        child.cmdline.return_value = self.argv
        psutil = SimpleNamespace(Process=lambda pid: child, NoSuchProcess=ProcessLookupError)

        def spawn(argv):
            self.argv.extend(argv)
            return child

        with (mock.patch.dict(sys.modules, psutil=psutil),
              mock.patch.object(server, "socket") as sockets,
              mock.patch.object(server.comfy_launch, "check_python") as check_python,
              mock.patch.object(server, "_spawn", side_effect=spawn) as launch):
            probe = sockets.socket.return_value.__enter__.return_value
            probe.connect_ex.side_effect = [1, 1, 0, 0, 0]
            info = server.start("cache-none", 0)
            self.assertTrue(info["started"])
            self.assertGreater(self.clock.now, 0)
            record = server._record()
            self.assertEqual((info["pid"], info["owner"]), (child.pid, child.username()))
            reused = server.start("cache-none", 0)
            self.assertTrue(reused["ok"])
            self.assertFalse(reused["started"])
            self.assertFalse(server.start("cpu", 0)["ok"])
            launch.assert_called_once()
            python = self.root / "comfyui/.venv" / comfy_env.PYTHON
            self.assertEqual(launch.call_args.args[0][0], str(python))
            self.assertEqual(check_python.call_args.args[0], python)
            for change in ({"owner": "other"}, {"created": 1}, {"args": []}):
                self.assertIsNone(server._process({**record, **change}))
            for key in self.queue:
                for invalid in (None, {}, "unknown", [[1, "other"]]):
                    with self.subTest(key=key, value=invalid):
                        self.queue[key] = invalid
                        self.assertFalse(server.stop()["ok"])
                        child.terminate.assert_not_called()
                self.queue[key] = []
            self.assertTrue(server.stop()["ok"])
            child.terminate.assert_called_once()
            self.assertFalse(server.LOCK.exists())

    def test_start_without_installed_comfyui_returns_plain_message_and_fix_cmd(self):
        with mock.patch.object(server, "socket") as sockets:
            probe = sockets.socket.return_value.__enter__.return_value
            probe.connect_ex.return_value = 1
            with self.assertRaises(FileNotFoundError) as err:
                server.start("default", 0)
        self.assertIn("ComfyUI is not installed", str(err.exception))
        self.assertEqual(getattr(err.exception, "fix_cmd", None), "./art setup --tools --stage comfy")
        self.assertEqual(getattr(err.exception, "setup_fix_cmd", None), "./art setup --tools --stage comfy")

    def test_idle_timer_resets_for_busy_queue_and_recent_history(self):
        record = {"pid": 2, "idle_timeout": 1}
        with (mock.patch.object(server, "_record", return_value=record),
              mock.patch.object(server, "_process", return_value=True),
              mock.patch.object(server, "api", side_effect=[{}, {}, {"id": {}}, {"id": {}}, {"id": {}}]),
              mock.patch.object(server, "queue", side_effect=[{}, {"running": 1}, {}, {}, {}]),
              mock.patch.object(server, "stop", return_value={"ok": True}) as stop):
            server._idle(2)
            stop.assert_called_once_with(expected=record)
            self.assertEqual(self.clock.now, 2)

    def test_queue_and_history_agree_on_prompt_identity(self):
        for state in ("running", "pending", "success", "error", "unknown"):
            for position in (0, 2):
                with self.subTest(state=state, position=position):
                    self.queue = {"queue_" + k: [[0, "a"], [1, "b"]] for k in ("running", "pending")}
                    self.history = {"other": history()}
                    if state in ("running", "pending"):
                        self.queue["queue_" + state].insert(position, [3, "mine"])
                    elif state != "unknown":
                        self.history["mine"] = history("failed" if state == "error" else None)
                    actual, item = server.prompt_state("mine")
                    self.assertEqual(actual, state)
                    self.assertEqual(item, self.history.get("mine"))
        self.assertFalse(self.posts)

    def test_preflight_missing_node_model_and_enums_before_any_post(self):
        job = json.dumps(BRIEF)
        self.assertTrue(self.cli("comfy", "preflight", job)["ok"])
        del self.nodes["VAEDecode"]
        self.nodes["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"] = [[]]
        self.nodes["KSampler"]["input"]["required"]["scheduler"][1]["options"] = []
        for args in [("comfy", "preflight", job), ("run", job)]:
            result = self.cli(*args)
            self.assertFalse(result["ok"])
            self.assertEqual({e["cause"] for e in result["errors"]},
                             {"missing_node", "missing_model", "invalid_enum"})
        self.assertEqual(self.calls.count("/object_info/CLIPTextEncode"), 3)
        self.assertNotIn("/object_info", self.calls)
        self.assertEqual(self.posts, [])

    def test_link_literal_and_range_errors(self):
        graph = comfy_graphs.build(main.validate(BRIEF)["steps"][0])
        sampler = next(n["inputs"] for n in graph.values() if n["class_type"] == "KSampler")
        sampler.update(model=["1", 1], seed=True, negative=["2", 8])
        self.nodes["EmptyLatentImage"]["input"]["required"]["batch_size"] = ["INT", {"min": 2}]
        errors = comfy_graphs.validate_graph(graph, self.nodes, "asset")
        self.assertEqual({e["input"] for e in errors}, {"model", "seed", "negative", "batch_size"})
        mode = {"key": "depth", "inputs": {"required": {"normalize": [["min_max", "log"]]}}}
        nodes = {"Render": {"input": {"required": {"mode": ["COMFY_DYNAMICCOMBO_V3", {"options": [mode]}]}}}}
        graph = {"1": {"class_type": "Render", "inputs": {"mode": "depth", "mode.normalize": "bad"}}}
        error, = comfy_graphs.validate_graph(graph, nodes, "asset")
        self.assertEqual((error["cause"], error["input"]), ("invalid_enum", "mode.normalize"))
        nodes = {"ImageCropToMask": node(["IMAGE"], background="COLOR")}
        graph = {"1": {"class_type": "ImageCropToMask", "inputs": {"background": "#000000"}}}
        self.assertFalse(comfy_graphs.validate_graph(graph, nodes, "asset"))

    def test_full_catalog_fallback_and_profile_scope(self):
        with mock.patch.object(server, "api", side_effect=[server.RouteNotFound(), self.nodes]) as api:
            result = self.cli("comfy", "preflight", json.dumps(BRIEF))
        self.assertTrue(result["ok"], result)
        self.assertEqual(api.call_args_list[-1], mock.call("/object_info"))
        with mock.patch.object(main.profiles, "_read", wraps=main.profiles._read) as read:
            for _ in range(2):
                self.assertTrue(self.cli("comfy", "preflight", json.dumps(BRIEF))["ok"])
            self.assertEqual(read.call_count, 2)

    @unittest.skipUnless(os.name == "posix", "POSIX model path checks")
    def test_model_paths_still_resolve_nested_and_broken_symlinks(self):
        with mock.patch.object(main.profiles, "runtime_home", self.root):
            folder = self.root / "comfyui/models/checkpoints"
            lookup = main.profiles._file
            name = "nested/model.safetensors"
            self.assertEqual(lookup("checkpoint", name), "comfyui/models/checkpoints/" + name)
            folder.mkdir(parents=True)
            (folder / "nested").symlink_to(folder / "other", target_is_directory=True)
            self.assertEqual(lookup("checkpoint", name), "comfyui/models/checkpoints/" + name)
            (folder / "other").symlink_to(self.root / "elsewhere", target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "outside"):
                lookup("checkpoint", name)
            with self.assertRaises(ValueError):
                lookup("checkpoint", "../model.safetensors")

    def test_triage_history_and_bounded_log(self):
        self.root.mkdir()
        server.LOG.write_text(("old\n" * 20) + "last line\n")
        for index, (text, cause) in enumerate([
            ("CUDA out of memory. Tried to allocate 1 GiB", "cuda_oom"),
            ("Node 'CustomSampler' not found. The custom node may not be installed.", "missing_node"),
            ("expected scalar type Half but found Float", "dtype_mismatch"),
            ("mat1 and mat2 shapes cannot be multiplied", "shape_mismatch"),
            ("NaNs in decoded image", "nan_or_black"),
            ("model weights missing", "missing_model"),
            ("Timed out", "timeout"),
        ]):
            node_id = str(3 * index + 1)
            kind = ("KSampler", "VAEDecode", "UNETLoader")[index % 3]
            self.history["prompt"] = history(text, node_id, kind)
            result = comfy_triage.triage(self.root, "prompt")
            self.assertEqual((result["cause"], result["node_id"], result["class_type"]), (cause, node_id, kind))
            self.assertEqual(result["message"], text)
            self.assertTrue(result["options"])
            self.assertEqual(result["log_tail"][-1], "last line")
            self.assertNotIn("traceback", json.dumps(result))

    def test_lost_prompt_reply(self):
        original = Stub.getresponse

        def lose_reply(stub):
            if stub.path == "/prompt":
                raise TimeoutError("lost reply")
            return original(stub)

        with mock.patch.object(Stub, "getresponse", lose_reply):
            result = main.run(BRIEF)
        self.assertTrue(result["ok"], result)
        self.assertEqual(self.posts.count("/prompt"), 1)

    def test_unconfirmed_prompt_stays_identifiable_without_reposting(self):
        def lost(stub, data):
            self.posts.append(stub.path)
            raise TimeoutError("unknown outcome")

        with mock.patch.object(Stub, "post", lost):
            result = main.run(BRIEF)
        self.assertEqual(result["state"], "waiting")
        self.assertIn(result["prompt_id"], result["error"])
        self.assertIn("/history/" + result["prompt_id"], self.calls)
        self.assertEqual(self.posts.count("/prompt"), 1)

    def test_local_server_exits_after_accepting_prompt(self):
        original = Stub.get

        def gone(stub):
            if self.posts:
                raise ConnectionRefusedError("Connection refused")
            original(stub)

        with mock.patch.object(Stub, "get", gone), mock.patch.object(server, "LOCAL", True), \
                mock.patch.object(server, "_record", return_value=None):
            result = main.run(BRIEF)
            info = self.cli("status", result["manifest"], "--max-bytes", "8192")
            self.assertEqual(info["state"], "interrupted")
            self.assertEqual(info["diagnosis"]["cause"], "server_down")
            self.assertTrue(self.cli("recover", result["manifest"])["ok"])
            self.assertEqual(self.posts, ["/prompt"])

    def test_hanging_history_returns_waiting_after_bounded_attempts(self):
        original = Stub.getresponse

        def hang(stub):
            if stub.path.startswith("/history/"):
                raise TimeoutError("hung")
            return original(stub)

        with mock.patch.object(Stub, "getresponse", hang):
            result = main.run(BRIEF)
        self.assertEqual(result["state"], "waiting")
        self.assertIn("ComfyUI timed out reading /history/", result["error"])
        self.assertEqual(self.posts.count("/prompt"), 1)

    def test_echoed_key_stays_out_of_diagnostics_and_run_files(self):
        key = "fake-private-token"
        self.stack.enter_context(mock.patch.dict(server.COMFY, key={"env": "TEST_COMFY_KEY"}))
        self.stack.enter_context(mock.patch.dict(os.environ, TEST_COMFY_KEY=key))
        with mock.patch.object(Stub, "get", lambda stub: stub.reply("x" * 490 + key, 401)):
            doctor = self.cli("doctor", "--job", json.dumps(BRIEF))
            self.assertIn("401", doctor["server_error"])
            self.assertNotIn("fake-pr", json.dumps(doctor))
            self.assertNotIn("fake-pr", json.dumps(self.cli("plan", json.dumps(BRIEF))))
        self.reject = {"error": {"message": "refused " + key}, "node_errors": {}}
        for history_failure in (False, True):
            if history_failure:
                self.reject = None
                self.failure = "history " + key
            result = main.run(BRIEF)
            self.assertFalse(result["ok"])
            status = self.cli("status", result["manifest"])
            folder = (self.root / result["manifest"]).parent
            saved = [p.read_text(encoding="utf-8") for p in (folder / "manifest.json", folder / "error.log")]
            self.assertNotIn(key, json.dumps([result, status, saved]))
            self.assertIn("[REDACTED]", saved[0])

    def test_http_rejection_preserved_without_prompt_history(self):
        self.reject = {"error": {"type": "missing_node_type", "message": "Missing node",
                                "extra_info": {"node_id": "7", "class_type": "NewLoader"}}, "node_errors": {}}
        result = main.run(BRIEF)
        self.assertFalse(result["ok"])
        diagnosis = self.cli("status", result["manifest"], "--max-bytes", "8192")["diagnosis"]
        self.assertEqual(diagnosis["cause"], "missing_node")
        self.assertEqual(diagnosis["class_type"], "NewLoader")
        self.assertFalse(any(p.startswith("/history") for p in self.calls))
        payload = {"node_errors": {"2": {"class_type": "UNETLoader", "errors": [
            {"type": "value_not_in_list", "message": "Value not in list", "details": "unet_name: 'a' not in []"}]}}}
        self.assertEqual(comfy_triage.rejection(payload)["cause"], "missing_model")

    def test_status_diagnoses_failed_prompt_and_recover_checks_queue(self):
        self.failure = "CUDA out of memory"
        with mock.patch.object(main, "free_idle_comfy", return_value=False):
            result = main.run(BRIEF)
        self.assertFalse(result["ok"])
        info = self.cli("status", result["manifest"], "--max-bytes", "8192")
        self.assertEqual(info["diagnosis"]["cause"], "cuda_oom")
        self.assertEqual(info["prompt_status"], "error")
        self.assertTrue(self.cli("recover", result["manifest"])["ok"])
        self.assertEqual(self.posts, ["/prompt"])

    def test_orphan_status_and_recovery_preserve_live_and_queued_runs(self):
        import broker
        folder = self.root / "output/artpipe/lost"
        folder.mkdir(parents=True)
        path = folder / "manifest.json"
        manifest = path.relative_to(self.root).as_posix()
        steps = [dict(kind="particles", id=name, seed=17) for name in ("one", "two", "three")]
        state = dict(id="lost", manifest=manifest, state="running", job={"steps": steps},
                     steps=[dict(id="one", state="ok", result={"path": "a.png"}),
                            dict(id="two", state="running", graphs=[])])
        owner = broker.owner()
        for candidate in (owner, None, dict(owner, host="remote", pid=2**30)):
            main.write(path, dict(state, owner=candidate))
            self.assertEqual(self.cli("status", manifest)["state"], "running")
            self.assertFalse(self.cli("recover", manifest)["ok"])
        dead = dict(owner, pid=2**30)
        for candidate in [dead] + ([dict(owner, birth="old")] if owner["birth"] else []):
            main.write(path, dict(state, owner=candidate))
            before = path.read_bytes()
            for flags in ([], ["--full"]):
                info = self.cli("status", manifest, *flags)
                self.assertEqual((info["state"], info["ok"]), ("interrupted", False))
                self.assertNotIn("log", info)
            plan = self.cli("recover", manifest)
            self.assertEqual(plan["reused"], ["one"])
            self.assertEqual([step["id"] for step in plan["steps"]], ["two", "three"])
            self.assertEqual(path.read_bytes(), before)
        queue = broker.Broker(self.root)
        key = queue.submit({"client": owner})
        state["steps"][1]["graphs"].append({"queue_id": key})
        main.write(path, dict(state, owner=owner))
        self.assertEqual(self.cli("status", manifest)["state"], "queued")
        main.write(path, dict(state, owner=dead))
        self.assertEqual(self.cli("status", manifest)["state"], "interrupted")
        self.assertTrue(queue.queued(key))

    def test_recover_plans_while_the_local_server_is_stopped(self):
        import broker

        folder = self.root / "output/artpipe/lost"
        folder.mkdir(parents=True)
        path = folder / "manifest.json"
        manifest = path.relative_to(self.root).as_posix()
        steps = [dict(kind="image", id="asset", engine="sdxl", prompt="A cup", seed=17)]
        owner = dict(broker.owner(), pid=2**30)
        lock = self.root / "lock"
        with mock.patch.object(Stub, "request", side_effect=ConnectionRefusedError("refused")):
            for state, seen in (("running", "interrupted"), ("waiting", "interrupted"), ("failed", "failed")):
                with self.subTest(state=state):
                    main.write(path, dict(id="lost", manifest=manifest, state=state, job={"steps": steps}, owner=owner,
                                          steps=[dict(id="asset", state=state, graphs=[{"prompt_id": "gone"}])]))
                    info = self.cli("status", manifest)
                    self.assertEqual((info["state"], info["ok"]), (seen, False))
                    self.assertIn("./art recover " + manifest, info["next"])
                    before = path.read_bytes()
                    plan = self.cli("recover", manifest)
                    self.assertTrue(plan["ok"], plan)
                    self.assertEqual([(s["id"], s["seed"]) for s in plan["steps"]], [("asset", 17)])
                    self.assertEqual(path.read_bytes(), before)
                    self.assertFalse(self.cli("retry", manifest)["ok"])     # only a plan may replay the step
            # Our server process lives but does not listen yet, or the server is another computer's.
            lock.write_text("{}")
            with mock.patch.object(server, "_process", return_value=object()):
                self.assertIn("./art comfy health", self.cli("recover", manifest)["error"])
            lock.unlink()
            with mock.patch.object(server, "LOCAL", False):
                error = self.cli("recover", manifest)["error"]
            self.assertIn("Start it there, then repeat this command", error)
            self.assertIn("gone", error)
        with mock.patch.object(server, "prompt_state", side_effect=TimeoutError("busy")):
            self.assertFalse(self.cli("recover", manifest)["ok"])       # a busy server may still draw it
        self.assertEqual(self.posts, [])

    @unittest.skipUnless(os.name == "posix", "POSIX signals")
    def test_prompt_interruption_restores_handlers_and_blocks_duplicate_posts(self):
        import signal

        for sig in (signal.SIGINT, signal.SIGHUP):
            before = signal.getsignal(sig)
            self.on_post = lambda: signal.getsignal(sig)(sig, None)
            started = []
            with self.assertRaises(SystemExit) as caught:
                main.run(BRIEF, on_start=started.append)
            self.assertEqual(caught.exception.code, 128 + sig)
            self.assertIs(signal.getsignal(sig), before)
            manifest, = started
            state = self.cli("status", manifest, "--full")
            self.assertEqual(state["interruption"]["signal"], sig.name)
            key = state["steps"][0]["graphs"][0]["prompt_id"]
            self.queue["queue_running"] = [[1, key]]
            self.assertEqual(self.cli("status", manifest)["prompt_status"], "running")
            self.assertIn("running", self.cli("recover", manifest)["error"])
            self.queue["queue_running"].clear()
            self.history[key] = history()
            detailed = self.cli("status", manifest, "--max-bytes", "8192")
            self.assertIn("reconcile", detailed["collect"])
            self.assertEqual(self.cli("status", manifest)["next"], detailed["collect"])
            self.assertIn("succeeded", self.cli("recover", manifest)["error"])
        self.assertEqual(self.posts, ["/prompt", "/prompt"])

    def test_retry_collects_a_late_remote_success_without_redrawing(self):
        self.defer = True
        with mock.patch.object(server, "SHARED_FILES", False):
            result = main.run(BRIEF, timeout=.01)
            key = result["prompt_id"]
            self.queue["queue_running"].clear()
            self.history[key] = history()
            remote, = (self.root / "comfyui/output/artpipe").glob("*/*/*.png")
            payload = remote.read_bytes()
            remote.unlink()

            def mirror(prompt, folder):
                self.assertEqual(prompt, key)
                self.assertEqual(self.root / "comfyui/output" / folder, remote.parent)
                remote.write_bytes(payload)
                return 1

            with mock.patch.object(server, "mirror_outputs", mirror):
                retry = self.cli("retry", result["manifest"])
            self.assertTrue(retry["ok"], retry)
            self.assertEqual(self.posts, ["/prompt"])

    def test_timeout_does_not_duplicate_a_late_success(self):
        self.defer = True
        result = main.run(BRIEF, timeout=.01)
        self.assertEqual(result["state"], "waiting")
        self.assertGreaterEqual(self.clock.now, .01)
        key, manifest = result["prompt_id"], result["manifest"]
        self.assertEqual(self.cli("status", manifest)["prompt_status"], "running")
        for verb in ("recover", "retry"):
            self.assertIn("running", self.cli(verb, manifest)["error"])
        self.queue["queue_running"] = []
        self.queue["queue_pending"] = [[1, key]]
        self.assertIn("pending", self.cli("retry", manifest)["error"])
        self.queue["queue_pending"] = []
        self.assertIn("unknown", self.cli("retry", manifest)["error"])
        plan = self.cli("recover", manifest)
        self.assertTrue(plan["ok"], plan)
        self.assertEqual([(s["id"], s["seed"]) for s in plan["steps"]], [("asset", BRIEF["seed"])])
        self.assertEqual(self.posts, ["/prompt"])
        self.history[key] = {}
        self.assertIn("unknown", self.cli("recover", manifest)["error"])
        self.history[key] = history()
        self.assertEqual(self.cli("status", manifest)["state"], "ready")
        self.assertIn("succeeded", self.cli("recover", manifest)["error"])
        retry = self.cli("retry", manifest, "--full")
        self.assertTrue(retry["ok"], retry)
        self.assertTrue((self.root / retry["results"]["asset"]).is_file())
        self.assertEqual(self.posts, ["/prompt"])

    def test_a_second_retry_at_the_same_time_ends_and_names_the_first(self):
        tries, second = [], []

        def cpu(step, dest, resolve, render):
            tries.append(step["id"])
            if len(tries) == 1:
                raise ValueError("cpu broke")
            second.append(self.cli("retry", manifest))      # while the first retry draws
            path = dest / "atlas.png"
            path.write_bytes(PNG)
            return path

        self.stack.enter_context(mock.patch.dict(sys.modules, sprites=SimpleNamespace(sprites=cpu)))
        with self.assertRaisesRegex(RuntimeError, "cpu broke") as failed:
            main.run({"steps": [{"kind": "particles", "id": "cpu"}]})
        manifest = failed.exception.manifest
        first = self.cli("retry", manifest)
        self.assertTrue(first["ok"], first)
        self.assertEqual(tries, ["cpu", "cpu"])             # drawn once by the first retry, not again by the second
        new = Path(first["manifest"]).parent.name
        self.assertFalse(second[0]["ok"])
        self.assertIn(f"already making the missing steps of {Path(manifest).parent.name}, as run {new}", second[0]["error"])
        self.assertEqual(second[0]["next"], f"./art status {new} --wait")
        self.assertFalse((Path(self.root / manifest).parent / "retry.json").exists())

    def test_a_prompt_that_outlasts_the_wait_after_an_earlier_failure_is_collected_and_not_sent_again(self):
        self.defer = True
        job = {"steps": [{"kind": "particles", "id": "cpu"}, main.validate(BRIEF)["steps"][0]]}

        def cpu(step, dest, resolve, render):
            if self.posts == []:
                raise ValueError("cpu broke")
            path = dest / "atlas.png"
            path.write_bytes(PNG)
            return path

        self.stack.enter_context(mock.patch.dict(sys.modules, sprites=SimpleNamespace(sprites=cpu)))
        result = main.run(job, timeout=.01)
        manifest, key = result["manifest"], result["prompt_id"]
        self.assertEqual(result["state"], "waiting")
        self.assertIn("Before that cpu failed: cpu broke", result["error"])
        status = self.cli("status", manifest)
        self.assertEqual((status["step"], status["prompt_status"]), ("asset", "running"))
        for verb in ("recover", "retry"):
            self.assertIn("running", self.cli(verb, manifest)["error"])
        self.queue["queue_running"] = []
        self.history[key] = history()
        self.assertIn("succeeded", self.cli("recover", manifest)["error"])
        retry = self.cli("retry", manifest, "--full")
        self.assertTrue(retry["ok"], retry)
        self.assertEqual(set(retry["results"]), {"cpu", "asset"})
        self.assertEqual(self.posts, ["/prompt"])

    def test_reconcile_requires_dead_owner_idle_queue_and_exact_completed_prompt(self):
        self.defer = True
        result = main.run(BRIEF, timeout=.01)
        manifest, key = result["manifest"], result["prompt_id"]
        state = Run(self.root, manifest).state
        state["state"] = state["steps"][-1]["state"] = "running"
        main.write(self.root / manifest, state)

        def reconcile():
            return self.cli("comfy", "reconcile", manifest)

        self.assertIn("still active", reconcile()["error"])
        state["owner"]["pid"] = 2**30
        main.write(self.root / manifest, state)
        graph = self.queue["queue_running"][0][2]
        self.assertIn("busy", reconcile()["error"])
        self.queue["queue_running"].clear()
        self.assertIn("history", reconcile()["error"])
        run_id = state["id"]
        row = dict(filename="pass-01_00000_.png", type="output", subfolder=f"artpipe/{run_id}/asset")
        output_id = next(k for k, n in graph.items() if n["class_type"] == "SaveImage")
        self.history[key] = {"prompt": [1, key, graph, {"client_id": run_id}],
                             "status": {"status_str": "success", "completed": False},
                             "outputs": {output_id: {"images": [row]}}}
        self.assertIn("history", reconcile()["error"])
        self.history[key]["status"]["completed"] = True
        loader = next(n["inputs"] for n in graph.values() if n["class_type"] == "CheckpointLoaderSimple")
        original = loader["ckpt_name"]
        loader["ckpt_name"] = "mismatch"
        self.assertIn("history", reconcile()["error"])
        loader["ckpt_name"] = original
        row["subfolder"] = "unrelated"
        self.assertIn("path", reconcile()["error"])
        row["subfolder"] = f"artpipe/{run_id}/asset"
        state["state"] = state["steps"][-1]["state"] = "interrupted"
        main.write(self.root / manifest, state)
        restored = reconcile()
        self.assertTrue(restored["ok"], restored)
        self.assertEqual(Run(self.root, manifest).verified("asset").read_bytes(), PNG)
        from comfy_reconcile import reconcile as collect
        self.assertTrue(collect(self.root, manifest, prompt_id=key)["already_collected"])
        with self.assertRaisesRegex(ValueError, "broker prompt"):
            collect(self.root, manifest, prompt_id="wrong")
        self.assertEqual(self.cli("status", manifest)["state"], "ok")
        self.assertEqual(self.posts, ["/prompt"])

    def test_broken_progress_pipe_never_fails_a_render(self):
        stream = mock.Mock()
        stream.write.side_effect = BrokenPipeError()
        with mock.patch.object(sys, "stderr", stream):
            result = main.run(BRIEF)
        self.assertTrue(result["ok"], result)
        self.assertEqual(Run(self.root, result["manifest"]).summary()["state"], "ok")
        closed = io.StringIO()
        closed.close()
        with mock.patch.object(sys, "stderr", closed):
            main.event(step="done")
        reader, writer = os.pipe()
        os.close(reader)
        with os.fdopen(writer, "w", buffering=1) as pipe:
            with mock.patch.multiple(sys, stderr=pipe, __stderr__=pipe):
                main.event(step="done")
                pipe.flush()  # No failed write should remain buffered for exit.

    def test_batch_retains_outputs_and_measures_memory(self):
        job = {**BRIEF, "batch_size": 2}
        result = main.run(job)
        self.assertTrue(result["ok"], result)
        record = Run(self.root, result["manifest"], home=self.root)
        graph, = record.done["asset"]["graphs"]
        self.assertEqual((graph["peak_vram_mib"], graph["peak_ram_mib"]), (800, 1750))
        self.assertEqual(graph["peak_torch_vram_mib"], 250)
        self.assertTrue(any("peak_vram_mib" in usage for usage in self.heartbeats))
        self.assertFalse(any("peak_ram_mib" in usage for usage in self.heartbeats))
        self.assertEqual(len(result["batches"]["asset"]), 2)
        self.assertTrue(record.verified("asset", "batch/0002/pass-01.png").is_file())
        review = self.root / record.bundle(["asset"])["review"]
        self.assertTrue((review.parent / "asset/batch/0002/pass-01.png").is_file())
        report = self.cli("doctor", "--job", json.dumps(job), "--full")
        self.assertEqual(report["batches"][0]["source"], "unknown")
        self.assertIsNone(report["batches"][0]["fits"])
        # The fake server reports host RAM and has no verified clean VRAM peak.
        # A one-image profile estimate still exists.
        single = self.cli("doctor", "--job", json.dumps(BRIEF), "--full")["batches"][0]
        self.assertEqual(single["source"], "profile_cost")
        self.assertFalse(single["fits"])
        self.assertNotIn("manifest", single)
        triple = self.cli("doctor", "--job", json.dumps({**BRIEF, "batch_size": 3}), "--full")["batches"][0]
        self.assertEqual(triple["source"], "unknown")
        self.assertIsNone(triple["fits"])
        steps = main.validate(job)["steps"] + [{"kind": "cutout", "id": "second", "input": "@asset/batch/0002/pass-01.png"}]
        main.validate({"steps": steps})
        with self.assertRaises(ValueError):
            main.validate({**BRIEF, "batch_size": True})

    def test_cpu_overlap_only_with_ready_dependencies(self):
        job = {"kind": "pixelize", "input": "@image"}
        self.assertFalse(main.can_overlap(job, {}))
        self.assertTrue(main.can_overlap(job, {"image": Path("image.png")}))
        self.assertTrue(main.can_overlap({"kind": "meshprep", "input": "prop.glb"}, {}))
        self.assertFalse(main.can_overlap({"kind": "vid2sheet", "alpha": "matte"}, {}))
        self.assertFalse(main.can_overlap({"kind": "voice", "engine": "qwen", "device": "cuda"}, {}))

    def test_a_saved_jobs_worker_ticket_names_its_run_and_step(self):
        job_path = self.root / "depth-comparison.json"
        job_path.parent.mkdir(parents=True, exist_ok=True)
        job_path.write_text(json.dumps({"steps": [{"kind": "particles", "id": "sample"}]}))

        def particles(step, dest, resolve, render):
            with broker_gpu({"model": "fixture", "transient": True}, 1, None, home=self.root):
                path = dest / "atlas.png"
                path.write_bytes(PNG)
            return path

        with mock.patch.dict(sys.modules, sprites=SimpleNamespace(sprites=particles)):
            result = self.cli("run", str(job_path), "--priority", "7")
        self.assertTrue(result["ok"], result)
        record = Run(self.root, result["manifest"], home=self.root)
        ticket, = main.Broker(self.root).list(history=True)
        self.assertEqual(ticket["priority"], 7)
        job = ticket["job"]
        self.assertEqual((job["name"], job["step"], job["manifest"], job["owner"]),
                         ("depth-comparison", "sample", result["manifest"], record.state["owner"]))

    def test_cpu_and_prompt_overlap_but_checkpoint_order_is_stable(self):
        job = {"steps": [main.validate(BRIEF)["steps"][0], {"kind": "particles", "id": "cpu"}]}
        pending = []

        def schedule(fn, *args):
            # An early result() fails immediately instead of blocking the test.
            completed = []
            pending.append(lambda: completed.append(fn(*args)))
            return SimpleNamespace(result=lambda: completed.pop())

        def cpu(step, dest, resolve, render):
            path = dest / "atlas.png"
            path.write_bytes(PNG)
            return path

        def during_post():
            # Execute the already scheduled work inside the prompt's lifetime.
            self.assertEqual(len(pending), 1)
            pending.pop()()

        self.on_post = during_post
        with (mock.patch.dict(sys.modules, sprites=SimpleNamespace(sprites=cpu)),
              mock.patch("concurrent.futures.ThreadPoolExecutor") as pool):
            pool.return_value.__enter__.return_value.submit.side_effect = schedule
            result = main.run(job, overlap_cpu=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(list(Run(self.root, result["manifest"]).done), ["asset", "cpu"])
        with main.Broker(self.root)._db() as db:
            observations = db.execute(
                "SELECT kind,seconds,peak,fault FROM step_observations ORDER BY peak").fetchall()
        cpu, gpu = observations
        self.assertEqual(tuple(cpu)[2:], (None, None))
        # Without /free first, server allocation can include other cached models.
        self.assertEqual(tuple(gpu)[2:], (None, None))
        self.assertTrue(all(row["seconds"] > 0 for row in observations))

    def test_step_peak_needs_a_graph_started_after_free(self):
        self.defer = True
        baseline = main.api("/system_stats")

        def sleep(seconds):
            Clock.sleep(self.clock, seconds)
            key = self.queue["queue_running"][0][1]
            self.history[key] = history()
            self.queue["queue_running"].clear()

        with (mock.patch.object(main.Broker, "graph_evidence",
                                return_value={"measured": False, "fault": None, "peak": None}),
              mock.patch.object(main, "free_idle_comfy", return_value=baseline),
              mock.patch.object(self.clock, "sleep", side_effect=sleep)):
            result = main.run(BRIEF)
        self.assertTrue(result["ok"], result)
        with main.Broker(self.root)._db() as db:
            row, = db.execute("SELECT peak,fault FROM step_observations").fetchall()
        self.assertEqual(tuple(row), (250, None))

    # Graph construction must not need the audio or image processing stacks.
    @mock.patch.dict(sys.modules, numpy=SimpleNamespace(), PIL=SimpleNamespace(Image=None))
    def test_graph_builders_do_not_stage_or_render(self):
        kinds = ("pose", "edit", "img2img", "inpaint", "outpaint", "mesh", "sfx", "music", "prop")
        for seed, kind in enumerate(kinds):
            batch = 2 + seed % 3
            step = {"kind": kind, "prompt": "A cup", "input": "@image", "seed": seed, "batch_size": batch}
            if kind == "prop":
                del step["input"]
            graph = comfy_graphs.build(step)
            self.assertTrue(any(n["inputs"].get("batch_size", n["inputs"].get("amount")) == batch
                                for n in graph.values()), kind)
        self.assertEqual(self.calls, [])

    def test_cpu_only_preflight_and_no_device_data(self):
        self.assertTrue(self.cli("comfy", "preflight", '{"goal":"fx","preset":"burst"}')["ok"])
        self.assertFalse(self.calls)
        entry = {}
        comfy_memory.sample(entry, {"devices": [{"type": "cpu", "vram_total": 10, "vram_free": 1}]})
        self.assertIsNone(entry["peak_vram_mib"])

    def test_server_down_and_missing_history_are_distinct(self):
        result = self.cli("comfy", "triage", "missing")
        self.assertEqual(result["prompt_status"], "unknown")
        with mock.patch.object(server, "api", side_effect=ConnectionRefusedError("Connection refused")):
            self.assertEqual(self.cli("comfy", "triage", "missing")["cause"], "server_down")
            result = self.cli("comfy", "preflight", json.dumps(BRIEF))
            self.assertEqual(result["errors"][0]["cause"], "server_down")
            self.assertTrue(result["fix_cmd"].startswith("./art comfy start"))
            self.assertIn(result["fix_cmd"], result["error"])
        with mock.patch.object(server.art_config, "comfy", return_value={"local": False}):
            self.assertEqual(server.offline([]), {"error": "ComfyUI is not running"})

    def test_batch_fit_does_not_scale_unrelated_minimums(self):
        job = main.validate(BRIEF)["steps"][0]
        hardware = {"devices": [{"type": "cuda", "free_mib": 2000}]}
        selected = {"sdxl": {"budget": {"min_vram_mib": 3000}}}

        def assess(costs=()):
            return comfy_memory.batches(self.root, [job], selected, {}, hardware, costs)[0]

        self.assertFalse(assess()["fits"])
        job["batch_size"] = 4
        self.assertIsNone(assess()["fits"])
        facts = assess([{"id": "asset", "model": "sdxl", "vram_mib": 5000}])
        self.assertEqual(facts["source"], "profile_cost")
        self.assertFalse(facts["fits"])


LIVE_PORT = os.environ.get("ARTPIPE_TEST_COMFY_PORT")


@unittest.skipUnless(LIVE_PORT, "set ARTPIPE_TEST_COMFY_PORT to a separate loopback server")
class LiveServerTests(Sandbox):
    @classmethod
    def setUpClass(cls):
        if not LIVE_PORT.isdecimal() or not 1 <= int(LIVE_PORT) <= 65535 or int(LIVE_PORT) == 8188:
            raise ValueError("Use an isolated loopback port for live ComfyUI tests")
        super().setUpClass()

    def test_read_only_server_contract(self):
        server.PORT = int(LIVE_PORT)
        self.assertIn("SaveImage", server.api("/object_info/SaveImage"))
        self.assertIn("system", server.api("/system_stats"))
        self.assertTrue(all(count >= 0 for count in server.queue().values()))


class ManagedStubTests(Sandbox):
    """Start, second start and stop with a stand-in for ComfyUI that this test starts itself."""

    def test_a_started_server_is_used_again_and_stopped_once(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            server.PORT = probe.getsockname()[1]
        script = self.root / "comfyui/main.py"
        script.parent.mkdir(parents=True)
        script.write_text("""
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys, json
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        data = {"/object_info":{"A":{}}, "/system_stats":{"system":{"argv":sys.argv}},
                "/queue":{"queue_running":[],"queue_pending":[]}}[self.path]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
HTTPServer(("127.0.0.1",int(sys.argv[sys.argv.index("--port")+1])),Handler).serve_forever()
""")
        children = []
        spawn = server._spawn

        def start_stub(args):
            child = spawn(args)
            children.append(child)
            return child

        try:
            with (mock.patch.object(server, "_spawn", start_stub), mock.patch.object(server.comfy_launch, "check_python"),
                  mock.patch.object(server.comfy_launch, "interpreter", return_value=Path(sys.executable))):
                info = server.start("cache-none", 0, startup_timeout=30)
                self.assertTrue(info["started"])
                record = json.loads(server.LOCK.read_text())
                self.assertEqual((info["pid"], info["owner"]), (record["pid"], record["owner"]))
                self.assertFalse(server.start("cache-none", 0)["started"])
                self.assertFalse(server.start("cpu", 0)["ok"])
                self.assertEqual(len(children), 1)
                self.assertIsNone(server._process({**record, "created": 1}))
                self.assertTrue(server.stop()["ok"])
                self.assertFalse(server.LOCK.exists())
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=10)


class TriageEvidenceContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = {}

        class FixtureRun:
            def __init__(record, root, target):
                self.assertEqual(root, self.root)
                record.current, record.state = self.rows[target]

        self.record = FixtureRun
        self.enterContext(mock.patch.object(comfy_triage, "Run", FixtureRun))
        # A stopped local server, whatever server this computer or its shared home really has.
        self.enterContext(mock.patch.object(server, "LOCAL", True))
        self.enterContext(mock.patch.object(server, "_process", return_value=None))
        self.prompt = self.enterContext(mock.patch.object(server, "prompt_state", return_value=("running", None)))
        self.tail = self.enterContext(mock.patch.object(server, "tail", return_value=["fixture log line"]))

    def test_diagnosis_matches_categories_with_exact_actions_and_bounded_details(self):
        cases = [
            ("CUDA OutOfMemoryError", "cuda_oom",
             ["Reduce batch_size or resolution", "Check free VRAM with ./art host", "Use an offload profile"]),
            ("Unknown node", "missing_node",
             ["Check the node import log", "Install the supplying pack with ./art comfy node add"]),
            ("Model weights not found", "missing_model",
             ["Run ./art doctor --job JOB and the fix_cmd it names",
              "Check the loader filename with ./art models NAME --local"]),
            ("no complete .safetensors model directory found for 'florence-2-large-ft'", "missing_model",
             ["Run ./art doctor --job JOB and the fix_cmd it names",
              "Check the loader filename with ./art models NAME --local"]),
            ("Expected BFloat16 input", "dtype_mismatch",
             ["Check loader precision and device support", "Try a compatible weight dtype"]),
            ("Wrong tensor shape", "shape_mismatch",
             ["Check model, encoder and VAE compatibility", "Check input and mask dimensions"]),
            ("Non-finite value", "nan_or_black", ["Inspect the output", "Check model and VAE precision or try higher precision"]),
            ("Shared queue not cancelled", "timeout", ["Check this prompt in /queue and /history before retrying"]),
            ("Connection reset", "server_down",
             ["Check ./art comfy health and the startup log", "Start ComfyUI with ./art comfy start"]),
            ("Value not in list", "invalid_enum", ["Check the live choices in /object_info for this input"]),
            ("return_type_mismatch", "type_mismatch", ["Check link types and input values in /object_info"]),
            ("Execution interrupted", "interrupted", ["Check prompt history before resubmitting"]),
            ("Unknown reason", "unknown", ["Inspect error.log and the saved API graph"]),
        ]
        details = "_" * 499 + "x!" + "_" * 30
        for message, cause, actions in cases:
            with self.subTest(cause=cause):
                self.assertEqual(comfy_triage.diagnose(
                    message, kind="execution_error", node_id="3", class_type="ExampleNode", details=details,
                ), {"cause": cause, "node_id": "3", "class_type": "ExampleNode", "message": message,
                    "options": actions, "type": "execution_error", "details": "_" * 499 + "x"})
        self.assertEqual(comfy_triage.diagnose("unclassified", details="size mismatch")["cause"], "shape_mismatch")
        self.assertEqual(comfy_triage.diagnose("dtype problem", cause="explicit")["cause"], "explicit")

    def test_rejection_retains_first_specific_node_and_generic_message_fields(self):
        payload = {"node_errors": {
            "1": {"errors": [], "class_type": "PartialNode"},
            "3": {"errors": [
                {"message": "Select a valid item", "type": "value_not_in_list", "details": "actual=wrong"},
                {"message": "dtype mismatch"},
            ], "class_type": "FixtureLoader"},
        }}
        self.assertEqual(comfy_triage.rejection(payload), {
            "message": "Select a valid item", "cause": "invalid_enum", "type": "value_not_in_list",
            "node_id": "3", "class_type": "FixtureLoader", "details": "actual=wrong",
            "options": ["Check the live choices in /object_info for this input"],
        })
        self.assertEqual(comfy_triage.rejection({"error": "server down"})["cause"], "server_down")
        fallback = {"message": "Cannot use this input", "type": "invalid_input_type", "details": "expected image",
                    "extra_info": {"node_id": "8", "class_type": "Merge"}}
        result = comfy_triage.rejection({"error": fallback})
        self.assertEqual({k: result[k] for k in ("message", "type", "details", "node_id", "class_type", "cause")},
                         dict(message="Cannot use this input", type="invalid_input_type", details="expected image",
                              node_id="8", class_type="Merge", cause="type_mismatch"))
        self.assertEqual(comfy_triage.rejection({})["message"], "Prompt rejected")

    def test_history_reports_last_terminal_event_or_rejection(self):
        hist = {"status": {"messages": [
            ["execution_error", {"exception_message": "Bad dtype", "node_id": "1"}],
            ["execution_interrupted", {"node_id": "3", "node_type": "Worker"}],
            ["progress", {"node": "5"}],
        ]}}
        report = comfy_triage.history_error(hist)
        self.assertEqual((report["message"], report["cause"], report["type"], report["node_id"], report["class_type"]),
                         ("execution_interrupted", "interrupted", "execution_interrupted", "3", "Worker"))
        self.assertEqual(comfy_triage.history_error({"error": "Missing model"})["cause"], "missing_model")
        self.assertEqual(comfy_triage.history_error({"node_errors": {"1": {"errors": [{"message": "NaN"}]}}})["cause"],
                         "nan_or_black")
        self.assertIsNone(comfy_triage.history_error({"status": {"messages": [["progress", {}]]}}))

    def test_triage_uses_last_saved_graph_and_holdover_when_offline_or_unknown(self):
        run_path = "output/artpipe/run/manifest.json"
        saved = {"cause": "interrupted", "message": "saved diagnosis", "node_id": "7"}
        self.rows[run_path] = (None, {"steps": [{"graphs": [{"prompt_id": "first"}]},
                                               {"graphs": [{"prompt_id": "last", "diagnosis": saved}]}]})
        self.prompt.return_value = ("unknown", None)
        self.assertEqual(comfy_triage.triage(self.root, run_path), {
            "ok": True, "prompt_id": "last", "prompt_status": "unknown", **saved, "log_tail": ["fixture log line"],
        })
        self.prompt.assert_called_once_with("last")
        self.prompt.reset_mock()
        self.prompt.side_effect = ConnectionRefusedError("refused fixture")
        result = comfy_triage.triage(self.root, self.record(self.root, run_path))
        self.assertEqual(result, {"ok": True, "prompt_id": "last", **saved, "prompt_status": "unknown",
                                  "history_error": "refused fixture", "log_tail": ["fixture log line"]})
        self.prompt.assert_called_once_with("last")

        self.prompt.side_effect = None
        self.prompt.return_value = ("failed", {"error": "Tensor shape incompatible"})
        result = comfy_triage.triage(self.root, run_path)
        self.assertEqual((result["cause"], result["prompt_status"], result["message"]),
                         ("shape_mismatch", "failed", "Tensor shape incompatible"))

    def test_triage_prefers_current_then_first_saved_error_then_result_warning(self):
        name = "with-dir"
        (self.root / "output/artpipe" / name).mkdir(parents=True)
        row = {"errors": [
            {"message": "Skipped", "node_id": "5", "class_type": "Fixture", "cause": "timeout"},
            {"message": "Unrelated", "node_id": "6", "class_type": "Other", "cause": "missing_model"},
        ], "graphs": [], "result": {"warnings": ["black image"]}}
        state = {"steps": [{"graphs": [{"prompt_id": "old"}]}], "error": "CUDA OOM"}
        self.rows[name] = (row, state)
        result = comfy_triage.triage(self.root, name)
        self.assertEqual((result["cause"], result["message"], result["class_type"], result["node_id"]),
                         ("timeout", "Skipped", "Fixture", "5"))
        self.assertTrue(result["ok"])
        self.assertIsNone(result["prompt_id"])
        self.prompt.assert_not_called()

        row.pop("errors")
        self.assertEqual(comfy_triage.triage(self.root, name)["cause"], "cuda_oom")
        del state["error"]
        result = comfy_triage.triage(self.root, name)
        self.assertEqual((result["cause"], result["message"]), ("nan_or_black", "black image"))
        row["result"]["warnings"] = ["border"]
        self.assertEqual(comfy_triage.triage(self.root, name),
                         {"ok": True, "prompt_id": None, "cause": None, "log_tail": []})

        self.rows[name] = (None, {"steps": []})
        self.assertIsNone(comfy_triage.triage(self.root, name)["cause"])

    def test_triage_distinguishes_invalid_ids_empty_history_and_transport_errors(self):
        with self.assertRaisesRegex(ValueError, "Expected a run, manifest or prompt ID"):
            comfy_triage.triage(self.root, "invalid id!")
        self.prompt.assert_not_called()
        pending = comfy_triage.triage(self.root, "fixture")
        self.assertEqual(pending, {"ok": True, "prompt_id": "fixture", "prompt_status": "running",
                                   "cause": None, "log_tail": ["fixture log line"]})
        self.prompt.return_value = ("unknown", None)
        missing = comfy_triage.triage(self.root, "fixture")
        self.assertEqual((missing["ok"], missing["cause"], missing["message"]),
                         (False, "unknown", "No history for this prompt. Check /queue or the saved manifest."))
        for err, cause in [(TimeoutError("timed out"), "timeout"), (ConnectionRefusedError("refused"), "server_down")]:
            with self.subTest(cause=cause):
                self.prompt.side_effect = err
                result = comfy_triage.triage(self.root, "fixture")
                self.assertEqual((result["ok"], result["cause"], result["message"]), (False, cause, str(err)))


class StoppedWhileDrawn(unittest.TestCase):
    """ComfyUI answers a stop of the running prompt with a history that holds execution_interrupted (its execution.py)."""

    def wait(self, messages, *, ours):
        import threading

        key = "running"
        row = {"status": {"status_str": "error", "completed": False, "messages": messages}}

        def api(path, *_, **__):
            return {"/prompt": {"prompt_id": key}, "/history/" + key: {key: row}, "/system_stats": {}}[path]
        flag, entry, result = threading.Event(), {}, {}
        if ours:
            flag.set()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(main, "api", api), mock.patch.object(server, "LOCAL", False), \
                mock.patch.object(main, "render_lock", return_value=contextlib.nullcontext()):
            try:
                main.prompt_on({}, entry, Path(folder), lambda: None, None, lambda _: None, flag, result)
            finally:
                self.assertNotIn("waiting", entry)
                self.assertNotIn("waiting", result)
        self.fail("no error came")

    def test_a_stop_is_a_cancel_with_and_without_our_own_event(self):
        stop = ["execution_interrupted", {"prompt_id": "running", "node_id": "5", "node_type": "KSampler", "executed": ["1", "2"]}]
        for ours in (True, False):
            with self.subTest(ours=ours), self.assertRaisesRegex(broker_runner.Cancelled, "Prompt running cancelled while it was drawn"):
                self.wait([["execution_start", {}], stop], ours=ours)

    def follow(self, queue, history=lambda now: {}, *, timeout=60):
        """Wait for a prompt while `queue(now)` and `history(now)` answer. Time runs only in the pauses. Returns (error, the time it took)."""
        import threading

        now = [0.0]

        def api(path, *_, **__):
            if path == "/queue":
                return {"queue_running": [], "queue_pending": [[0, name] for name in queue(now[0])]}
            return {"/prompt": {"prompt_id": "p"}, "/system_stats": {}}.get(path) if path[:9] != "/history/" else history(now[0])
        clock = SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
        entry, result = {}, {}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(main, "api", api), mock.patch.object(server, "LOCAL", False), \
                mock.patch.object(main, "render_lock", return_value=contextlib.nullcontext()), mock.patch.object(main, "time", clock):
            try:
                main.prompt_on({}, entry, Path(folder), lambda: None, timeout, lambda _: None, threading.Event(), result)
            except Exception as exc:
                return exc, now[0]
        return None, now[0]

    def test_a_prompt_that_is_gone_counts_as_cancelled(self):
        error, took = self.follow(lambda now: ["p"] if now < 5 else ["other"])
        self.assertIsInstance(error, broker_runner.Cancelled)
        self.assertRegex(str(error), "Prompt p is gone: .* neither in its queue nor in its history")
        self.assertTrue(5 + main.GONE_AFTER <= took <= 5 + main.GONE_AFTER + 3 * main.GONE_LOOK, took)

    def test_a_short_gap_or_a_silent_server_is_no_cancel(self):
        done = {"p": {"status": {"status_str": "success"}}}

        def away(now):
            if now % 8 < 6:
                raise ConnectionResetError("away")
            return []
        for name, queue in (("a gap before the history", lambda now: ["p"] if now < 20 else []), ("the server is away in between", away)):
            with self.subTest(name):
                error, took = self.follow(queue, lambda now: done if now >= 27 else {})
                self.assertIsNone(error)
                self.assertGreaterEqual(took, 27)
        error, _ = self.follow(lambda now: ["p"], timeout=40)
        self.assertIsInstance(error, TimeoutError)                  # one that only waits keeps its time limit

    def test_an_execution_error_stays_an_ordinary_failure(self):
        with self.assertRaisesRegex(RuntimeError, "failed in KSampler out of memory") as error:
            self.wait(history("out of memory")["status"]["messages"], ours=False)
        self.assertFalse(broker_runner.cancelled(error.exception))


if __name__ == "__main__":
    unittest.main()

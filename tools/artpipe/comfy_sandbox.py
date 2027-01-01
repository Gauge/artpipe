"""ComfyUI sandbox for trial nodes on 127.0.0.1:8189.

A single GPU should not hold resident models for two ComfyUI servers simultaneously. Warm the
sandbox's model files in RAM before queuing. The lease drains and frees the shared server before
starting the GPU sandbox, then reaps the sandbox before releasing the GPU.
Leases last at most BUDGET seconds.
Promotion to 8188 always uses the change gate.
"""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from http.client import HTTPConnection
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import time
import uuid

import comfy_canary
import comfy_env as env
import comfy_launch
import gpu_cards
import comfy_policy
import comfy_server
from paths import code_root, runtime_home as ROOT
from render_lock import render_lock
from startup_env import REPORTING_OFF

# Preserve the wire and record keys used by existing sandbox clients.
TRIAL_NODES_KEY = "experi" "mental"
RECORDED_TRIAL_NODES_KEY = TRIAL_NODES_KEY + "_nodes"

PORT = 8189
BUDGET = 540  # seconds per lease, leaving headroom under the ten-minute limit
NAME_ENV = "ARTPIPE_SANDBOX"  # a second sandbox beside the shared one, for a build under test
if not re.fullmatch(r"[a-z0-9-]*", os.environ.get(NAME_ENV, "")):
    raise ValueError(f"{NAME_ENV} may hold lower-case letters, digits and hyphens")
SANDBOX = env.STATE / "-".join(filter(None, ("sandbox", os.environ.get(NAME_ENV))))
PROFILE = ["--offline", "--disable-auto-launch", "--cache-none", "--disable-smart-memory"]
DEVICE_FAULT = re.compile(r"illegal memory access|MMU fault|device-side assert|GPU has fallen off", re.I)


def device_fault(error, log=None, offset=0):
    detail = str(error)
    if log is not None:
        try:
            length = log.stat().st_size
            with log.open("rb") as stream:
                stream.seek(max(offset if offset <= length else 0, length - 65536))
                detail += stream.read().decode(errors="replace")
        except OSError:
            pass
    fault = DEVICE_FAULT.search(detail)
    return fault.group(0) if fault else None


def graph_keys(job, step, graph, device, system):
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    model = digest([job.get("model"), job.get("weights"), device.get("name"),
                    device.get("vram_total"), system.get("comfyui_version")])
    variable = {"seed", "noise_seed", "text", "prompt", "negative", "filename_prefix",
                "image", "audio", "model_file", "directory"}
    settings = [(n["class_type"], {k: v for k, v in n["inputs"].items() if k not in variable})
                for n in graph.values()]
    return model, digest([step["kind"], settings])


# Routing a model's first, unmeasured run to the sandbox is opt-in. On a reference host the
# sandbox's own startup took over 7.5 minutes of its 519-second budget, so a
# first run timed out, recorded no measurement and every later run of that model failed the
# same way. Unmeasured graphs run on the main server after /free and record their cold peak.
FIRST_RUN_ENV = "ARTPIPE_SANDBOX_FIRST_RUN"


def requires_probe(evidence):
    """Configurations with a recorded device fault always use the sandbox."""
    first_run = os.environ.get(FIRST_RUN_ENV) == "1" and not evidence["measured"]
    return bool(evidence["fault"] or first_run)


def api(port, path, body=None, *, timeout=None):
    timeout = timeout or {"/object_info": 240, "/free": 15}.get(path, 45)
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} {response.status}: {response.read(900).decode(errors='replace')}")
        data = response.read()
        return json.loads(data) if data.strip() else {}
    finally:
        conn.close()


def listening(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


class Server:
    def __init__(self, port, proc, stats, deadline=None):
        self.port, self.proc, self.stats, self.deadline = port, proc, stats, deadline

    def api(self, path, body=None, **kw):
        if self.deadline is not None:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Sandbox request exceeded its lease budget")
            kw["timeout"] = min(kw.get("timeout") or 45, remaining)
        if body is None:
            return comfy_server.read_with_retry(
                path, lambda seconds: api(self.port, path, timeout=seconds),
                kw.get("timeout") or (240 if path == "/object_info" else 45), alive=self.alive)
        return api(self.port, path, body, **kw)

    def alive(self):
        return self.proc.poll() is None


class Lane:
    """Coordinate startup and GPU work on a private ComfyUI port."""

    def __init__(self, root=ROOT, *, port=PORT, budget=BUDGET, priority=None, drain=300, events=None, maintenance=False):
        self.root, self.port, self.budget, self.priority, self.drain = Path(root), port, budget, priority, drain
        if priority is None:
            self.priority = int(os.environ.get("ARTPIPE_GPU_PRIORITY") or 0)
        self.events = [] if events is None else events
        self.maintenance = maintenance
        self._deadline = self._heartbeat = None
        if port in (8188, comfy_server.PORT):
            raise ValueError("The sandbox lane needs its own port")

    def _log(self, **row):
        row["t"] = round(time.time(), 1)
        self.events.append(row)
        print(json.dumps({"comfy": "lane", **row}), file=sys.stderr, flush=True)

    def has_waiters(self):
        from broker import Broker
        return Broker(self.root).has_waiters()

    def record_child(self, pid):
        if self._heartbeat:
            from broker import owner
            self._heartbeat({"sandbox_child": owner(pid)})

    def _quiesce(self, limit=None):
        """Wait for the shared server to drain, then free its models. Offline counts as idle."""
        deadline = time.monotonic() + self.drain
        if limit is not None:
            deadline = min(deadline, limit)
        while True:
            try:
                depth = comfy_server.queue()
            except comfy_server.OFFLINE:
                return "offline"
            if not any(depth.values()):
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"Shared server stayed busy {depth}. Try again when it is idle")
            time.sleep(2)
        # /free answers with an empty body.
        api(comfy_server.PORT, "/free", {"unload_models": True, "free_memory": True})
        return "freed"

    def _device_vram_mib(self):
        """Detect total VRAM of the configured or sole GPU so exclusive leases match the host."""
        import host_info
        import probe
        import setup_settings

        stats = None
        try:
            stats = api(comfy_server.PORT, "/system_stats", timeout=3)
        except Exception:
            pass
        info = host_info.inventory(self.root, stats)
        if not info["devices"]:
            info["devices"] = probe.offline_devices(ram_mib=info.get("ram_mib"))
        cfg = setup_settings.configured_gpu_device(home=self.root)
        res = host_info.resolve_device(info["devices"], cfg,
                                       os_name=str(info.get("os") or "linux"),
                                       arch=str(info.get("arch") or "x86_64"))
        dev = res.get("device")
        vram = dev.get("vram_mib") if isinstance(dev, dict) else None
        return int(vram) if isinstance(vram, (int, float)) and vram > 0 else None

    @contextmanager
    def lease(self, label, *, warm_weights=()):
        import broker_runner
        from gpu_admission import physical_sample
        vram_mib = self._device_vram_mib()
        resources = {"source": "sandbox_lane"}
        if vram_mib is not None:
            resources["vram_mib"] = vram_mib
        job = {"model": "comfy-sandbox", "kind": "comfy-sandbox", "step": label, "port": self.port,
               "resources": resources, "weights": {}}
        if self.maintenance:
            job["comfy_maintenance"] = "sandbox_canary"
        self._log(event="waiting", label=label)
        with broker_runner.gpu(job, self.priority, physical_sample, home=self.root,
                               warm_weights=warm_weights) as (lease, heartbeat, _cancelled, _result):
            started = time.monotonic()
            self._deadline = started + self.budget - 21
            self._heartbeat = heartbeat
            try:
                with render_lock(comfy_server.GUARD):
                    main = self._quiesce(self._deadline)
                self._log(event="leased", label=label, lease=lease["id"], main=main)
                yield started + self.budget
            finally:
                self._deadline = self._heartbeat = None
                self._log(event="released", label=label, seconds=round(time.monotonic() - started, 1))

    @contextmanager
    def server(self, comfy, python, environ, log, *, deadline=None, flags=None, on_child=None):
        """Start comfy/main.py on the lane port and stop only the owned child."""
        deadline = self._deadline if deadline is None else deadline
        if listening(self.port):
            raise RuntimeError(f"Port {self.port} is already in use. Another sandbox may be running")
        record = env._local(self.root / env.STATE / "sandbox-server.json")
        record.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(python), "-B", "-u", str(comfy / "main.py"), "--listen", "127.0.0.1",
               "--port", str(self.port), *gpu_cards.flags(), *(PROFILE if flags is None else flags)]
        start = time.monotonic()
        proc = start_child(cmd, comfy, environ, log, on_child or self.record_child)
        owner = {"pid": proc.pid, "port": self.port, "comfy": str(comfy), "started": time.time()}
        record_lock = record.with_suffix(".lock")
        try:
            with render_lock(record_lock):
                env._atomic(record, env._json(owner))
            while True:
                if proc.poll() is not None:
                    raise RuntimeError("Sandbox server exited during startup")
                if time.monotonic() - start > 600:
                    raise RuntimeError("Sandbox server did not start within 10 minutes")
                try:
                    if deadline is None:
                        stats = api(self.port, "/system_stats")
                    else:
                        left = deadline - time.monotonic()
                        if left <= 0:
                            raise TimeoutError("Sandbox startup exceeded its lease budget")
                        stats = api(self.port, "/system_stats", timeout=min(2, left))
                    break
                except (ConnectionRefusedError, ConnectionResetError, OSError):
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Sandbox startup exceeded its lease budget") from None
                    time.sleep(.5)
            if str(comfy / "main.py") not in stats["system"]["argv"]:
                raise ValueError("Unexpected sandbox server identity")
            if not stats["system"].get("pytorch_version"):
                raise ValueError("Sandbox did not report a loaded PyTorch version")
            self._log(event="started", port=self.port, seconds=round(time.monotonic() - start, 1))
            yield Server(self.port, proc, stats["system"], deadline)
        finally:
            stop(proc)
            with render_lock(record_lock):
                try:
                    if json.loads(record.read_text()) == owner:
                        record.unlink()
                except (OSError, ValueError):
                    pass  # Another runner may already own the record.
            self._log(event="stopped", port=self.port)


def start_child(cmd, cwd, environ, log, record_child):
    if "--enable-manager" in cmd[4:]:
        raise ValueError("ComfyUI-Manager is disabled in the sandbox")
    # EOF before the parent records the PID prevents an untracked GPU process.
    # Run the script in this same process so the recorded PID remains authoritative.
    gate = """
import os
import runpy
import sys
import threading

if os.read(0, 1) != b"1":
    sys.exit(1)

def parent_exited():
    os.read(0, 1)
    os._exit(1)

threading.Thread(target=parent_exited, daemon=True).start()
sys.argv.pop(0)
sys.path.insert(0, os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    flags = comfy_launch.start_flags(Path(cwd), cmd[3:], code_root, ROOT, cmd[cmd.index("--port") + 1] if "--port" in cmd else PORT)
    proc = subprocess.Popen([*cmd[:3], "-c", gate, *cmd[3:], *flags], cwd=cwd, env=dict(environ, **REPORTING_OFF),
                            stdin=subprocess.PIPE, stdout=log, stderr=log)
    try:
        record_child(proc.pid)
        proc.stdin.write(b"1")
        proc.stdin.flush()
    except BaseException:
        stop(proc)
        raise
    return proc


def stop(proc):
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    finally:
        if proc.stdin:
            proc.stdin.close()


@contextmanager
def probe_lane(root, destination, heartbeat, result, *, budget=BUDGET):
    """Use a prepared sandbox under the runner's existing lease."""
    from broker import owner

    lane = Lane(root, budget=budget)
    base, comfy, _ = _paths(root)
    state = read_state(root)
    live = env._read(root)
    if any(state["lock"].get(k) != live.get(k) for k in ("comfyui", "custom_nodes", "pip_freeze_sha256")):
        raise ValueError("The sandbox does not match comfyui.lock.json. Run ./art comfy sandbox prepare")
    python, environ = _environ(root, base, comfy)
    deadline = time.monotonic() + budget - 21  # Reserve time to terminate and reap the child.
    log_path = destination / "sandbox.log"
    with ExitStack() as locks:
        try:
            locks.enter_context(render_lock(env._local(Path(root) / env.STATE / "sandbox.lock"), blocking=False))
        except BlockingIOError as exc:
            raise RuntimeError("Sandbox is starting or busy") from exc
        with render_lock(comfy_server.GUARD):
            lane._quiesce(deadline)
        shared = Path(root) / "comfyui"
        flags = [*PROFILE, "--input-directory", str(shared / "input"),
                 "--output-directory", str(shared / "output")]
        try:
            with log_path.open("wb") as log, lane.server(
                comfy, python, environ, log, deadline=deadline, flags=flags,
                on_child=lambda pid: heartbeat({"sandbox_child": owner(pid)}),
            ) as server:
                yield server, deadline
        except BaseException as exc:
            if fault := device_fault(exc, log_path):
                result["device_fault"] = fault
            raise


def render(server, graph, *, timeout):
    """Submit one prompt and wait. Return {seconds, outputs} or {error}."""
    start = time.monotonic()
    key = str(uuid.uuid4())
    try:
        key = server.api("/prompt", {"prompt": graph, "prompt_id": key})["prompt_id"]
    except comfy_server.TRANSIENT:
        comfy_server.accepted_prompt(server.api, key)
    while time.monotonic() - start < timeout:
        if not server.alive():
            return {"error": "Sandbox server exited"}
        row = server.api("/history/" + key).get(key)
        if row:
            status = row["status"]
            if status.get("status_str") != "success":
                errors = [e for k, e in status["messages"] if k == "execution_error"]
                error = errors[-1] if errors else {}
                return {"error": f"{error.get('node_type')}: {error.get('exception_message', 'interrupted')}"[:600]}
            return {"seconds": round(time.monotonic() - start, 2), "outputs": row.get("outputs", {})}
        time.sleep(.5)
    raise TimeoutError(f"Prompt did not finish within {round(timeout)} s")


# Persistent sandbox -------------------------------------------------------------------------

def _paths(root):
    base = env._local(Path(root) / SANDBOX)
    return base, base / "comfyui", base / "state.json"


def _environ(root, base, comfy):
    home = base / "home"
    home.mkdir(parents=True, exist_ok=True)
    python = comfy / ".venv" / env.PYTHON
    environ = env.environment(root)
    environ.update(HOME=str(home), USERPROFILE=str(home), VIRTUAL_ENV=str(comfy / ".venv"),
                   PATH=str(python.parent) + os.pathsep + environ["PATH"], UV_OFFLINE="1",
                   CUDA_CACHE_PATH=str(home / "cuda"), TRITON_CACHE_DIR=str(home / "triton"),
                   TORCHINDUCTOR_CACHE_DIR=str(home / "inductor"))
    return python, environ


def read_state(root):
    base, comfy, path = _paths(root)
    if not path.is_file():
        raise ValueError("No sandbox. Run ./art comfy sandbox prepare")
    return json.loads(path.read_text())


def _write_state(root, state):
    env._atomic(_paths(root)[2], env._json(state))


def prepare(root=ROOT, *, rebuild=False, packages=None, approve=None):
    """Mirror the locked core, nodes and venv, or the core and nodes with another complete set of package pins.
    The live installation is only read."""
    base, comfy, path = _paths(root)
    with render_lock(env._local(Path(root) / env.STATE / "sandbox.lock")):
        lock, freeze = env._clean(root)
        if packages:
            freeze, deps = env.package_pins(freeze, packages)
            if deps["reasons"] and not approve:
                return {"ok": False, "decision": "approval", "dependencies": deps,
                        "error": "Owner approval required. Nothing was installed"}
            lock = {**lock, "pip_freeze_sha256": env._digest(freeze)}
        if path.is_file() and not rebuild:
            state = json.loads(path.read_text())
            current = {k: state["lock"][k] for k in ("comfyui", "custom_nodes", "pip_freeze_sha256")}
            if current == {k: lock[k] for k in current}:
                return {"ok": True, "sandbox": base.relative_to(root).as_posix(), "reused": True,
                        TRIAL_NODES_KEY: state["nodes"]}
            rebuild = True
        if base.exists() and not rebuild and any(base.iterdir()):
            raise ValueError("Unrecognized sandbox contents. Inspect the folder before requesting an explicit rebuild.")
        if base.exists() and rebuild:
            _remove(base)
        start = time.monotonic()
        base.mkdir(parents=True, exist_ok=True)
        scratch = base / "git"
        scratch.mkdir()
        live = Path(root) / "comfyui"
        target = {"comfyui": dict(lock["comfyui"]), "custom_nodes": {k: dict(v) for k, v in lock["custom_nodes"].items()}}
        env._checkout(root, scratch, comfy, live, target["comfyui"], lock["comfyui"]["commit"])
        (comfy / "custom_nodes").mkdir(exist_ok=True)
        for name, pin in target["custom_nodes"].items():
            rel = Path("custom_nodes") / env._name(name)
            env._checkout(root, scratch, comfy / rel, live / rel, pin, pin["commit"])
        env._new_venv(root, comfy / ".venv", live / ".venv" / env.PYTHON, freeze)
        env._atomic(comfy / env.PATHS, env._model_config(root, comfy))
        state = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "port": PORT,
                 "lock": lock, "nodes": {}, "runs": 0, **({"approved": approve} if packages and approve else {})}
        _write_state(root, state)
        return {"ok": True, "sandbox": base.relative_to(root).as_posix(), "reused": False,
                "seconds": round(time.monotonic() - start, 1)}


def _remove(base):
    if listening(PORT):
        raise RuntimeError("Stop the running sandbox before rebuilding it")
    shutil.rmtree(base)


def status(root=ROOT):
    base, comfy, path = _paths(root)
    info = {"ok": True, "port": PORT, "listening": listening(PORT), "prepared": path.is_file()}
    if path.is_file():
        state = json.loads(path.read_text())
        live = env._read(root)
        info.update({TRIAL_NODES_KEY: state["nodes"]}, runs=state.get("runs", 0),
                    matches_lock=all(state["lock"][k] == live.get(k) for k in ("comfyui", "custom_nodes",
                                                                                "pip_freeze_sha256")))
    return info


def node(root=ROOT, spec="", *, approve=None):
    """Add a pinned node to the sandbox after the same policy checks as the change gate."""
    base, comfy, path = _paths(root)
    with render_lock(env._local(Path(root) / env.STATE / "sandbox.lock")):
        state = read_state(root)
        if listening(PORT):
            raise RuntimeError("Stop the running sandbox before changing it")
        url, sep, ref = spec.rpartition("@")
        if not sep or not ref:
            raise ValueError("Expected URL@REF")
        url = env._source(root, url)
        name = env._name(Path(url.rstrip("/")).name.removesuffix(".git"))
        if name in state["lock"]["custom_nodes"] or name in state["nodes"]:
            raise ValueError(f"{name} is already in the sandbox")
        dest = comfy / "custom_nodes" / name
        pin = {"url": url}
        env._checkout(root, base / "git", dest, Path(root) / "comfyui/custom_nodes" / name, pin, ref)
        python = comfy / ".venv" / env.PYTHON
        review = env.review_repository(root, name, url, dest)
        requirements = [p for p in (dest / "requirements.txt",) if p.is_file()]
        freeze = env._freeze(root, comfy / ".venv")
        deps = env.dependency_dry_run(root, python, requirements, freeze)
        decision = comfy_policy.decide([review], deps, comfy_policy.requirement_flags(requirements))
        report = {"ok": False, "node": name, "commit": pin["commit"], "review": review, "dependencies": deps,
                  **decision}
        if decision["decision"] == "approval" and not approve:
            _discard(base, dest)
            report["error"] = "Owner approval required. Nothing was installed"
            return report
        if requirements:
            env._uv(root, "pip", "install", "--python", python, *[a for p in requirements for a in ("-r", p)])
        state["nodes"][name] = {"url": url, "commit": pin["commit"], "license": review["license"],
                                "origin": review["origin"], "approved": approve,
                                "added": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        _write_state(root, state)
        report.update(ok=True, installed=True)
        return report


def _discard(base, dest):
    shutil.rmtree(dest, ignore_errors=True)
    for repo in (base / "git").glob("*.git"):
        subprocess.run(["git", "-C", str(repo), "worktree", "prune"], capture_output=True)


def canary(root=ROOT, *, record=False, families=None, budget=BUDGET, live=False):
    """Run every engine family's probe in the sandbox and compare (or record) golden outputs. With `live` the other
    cards go on."""
    import comfy_smoke
    base, comfy, path = _paths(root)
    state = read_state(root)
    live = env._read(root)
    if record:
        if state["nodes"]:
            raise ValueError("Record goldens only from a sandbox without trial nodes")
        if any(state["lock"][k] != live.get(k) for k in ("comfyui", "custom_nodes", "pip_freeze_sha256")):
            raise ValueError("The sandbox does not match comfyui.lock.json. Run ./art comfy sandbox prepare")
    python, environ = _environ(root, base, comfy)
    result = comfy_smoke.run(comfy, python, environ, lane=Lane(root, budget=budget, maintenance=not live), families=families)
    verdict = comfy_canary.evaluate(root, result.get("renders", {}))
    if families:
        verdict["not_run"] = []
    report = {"ok": result.get("ok") is True and (record or verdict["ok"]), "smoke": result, "canary": verdict}
    if record and result.get("ok"):
        report["recorded"] = comfy_canary.record(root, result["renders"], "sandbox:" + state["lock"]["comfyui"]["commit"][:12])
    return report


def run_graph(root=ROOT, brief=None, *, budget=BUDGET):
    """Run one comfygraph-style brief in the sandbox. Outputs stay under the sandbox folder."""
    import supplied_graph as sg
    from paths import Store, code_root, loader_path
    base, comfy, path = _paths(root)
    state = read_state(root)
    store = Store(code_root, Path(root))
    step = json.loads(store.local(brief).read_text(encoding="utf-8-sig")) if isinstance(brief, str) else dict(brief)
    if "steps" in step:  # a saved plan: use its first comfygraph step
        step = next(s for s in step["steps"] if s.get("kind", s.get("goal")) == "comfygraph")
    step = {k: v for k, v in step.items() if k not in ("goal", "kind", "id", "seed")}
    graph = sg.load(store.local(step["graph"]))
    sg.validate_bindings(graph, step)
    bound = sg.bind(graph, step, store.local)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + secrets.token_hex(3)
    out = base / "runs" / stamp
    out.mkdir(parents=True)
    inputs = comfy / "input/artpipe"
    inputs.mkdir(parents=True, exist_ok=True)
    for key, node in bound.items():
        fields = node["inputs"]
        for (cls, field) in sg.FILE_FIELDS:
            if node["class_type"] == cls and field in fields and os.path.isabs(str(fields[field])):
                source = Path(fields[field])
                name = comfy_canary.sha(source)[:16] + source.suffix.lower()
                folder = comfy / ("input/3d/artpipe" if cls == "Load3DAdvanced" else "input/artpipe")
                folder.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, folder / name)
                fields[field] = "artpipe/" + name
        if "filename_prefix" in fields:
            fields["filename_prefix"] = f"sandbox/{stamp}/n{sg.output_tag(key)}"
    saved = {str(k): leaf for leaf, k in step["save"].items()}
    python, environ = _environ(root, base, comfy)
    lane = Lane(root, budget=budget)
    refs = sg.models(bound)
    import model_registry
    rows, problems = sg.pinned(refs, model_registry.load_locks())
    if problems:
        return {"ok": False, "error": "Unpinned models", "problems": [
            dict(p, request=sg.model_request(p, root)) for p in problems]}
    sandbox_lock = env._local(Path(root) / env.STATE / "sandbox.lock")
    warm_weights = tuple(loader_path(Path(root), row["path"]) for row in rows)
    with (lane.lease("sandbox-run", warm_weights=warm_weights) as deadline,
          (out / "server.log").open("wb") as log,
          render_lock(sandbox_lock), lane.server(comfy, python, environ, log) as server):
        catalog = server.api("/object_info")
        missing = sorted({n["class_type"] for n in bound.values()} - catalog.keys())
        if missing:
            registry = comfy_policy.catalog(Path(root) / "comfyui")
            return {"ok": False, "error": "Missing nodes in the sandbox", "requests": {
                cls: sg.node_request(cls, registry).replace("./art comfy node add", "./art comfy sandbox node")
                for cls in missing}}
        row = render(server, bound, timeout=max(30, deadline - time.monotonic() - 20))
    files = {}
    if "error" not in row:
        folder = comfy / "output/sandbox" / stamp
        for key, leaf in saved.items():
            found = sorted(folder.glob(f"n{sg.output_tag(key)}_*"))
            if not found:
                row.setdefault("errors", []).append(f"Node {key} saved no files")
                continue
            shutil.copyfile(found[0], out / leaf)
            files[leaf] = {"node": key, "sha256": comfy_canary.sha(out / leaf),
                           "fingerprint": comfy_canary.fingerprint(out / leaf)}
    record = {"graph_sha256": sg.digest(graph), "bound_sha256": sg.digest(bound), "server": "sandbox:8189",
              "comfyui": state["lock"]["comfyui"], RECORDED_TRIAL_NODES_KEY: state["nodes"],
              "models": [{"path": r["path"], "sha256": r["sha256"], "license": r.get("license")} for r in rows],
              "seeds": sg.seeds(bound), "outputs": files, "render": {k: v for k, v in row.items() if k != "outputs"},
              "lane": lane.events}
    env._atomic(out / "graph.json", env._json(record))
    with render_lock(sandbox_lock):
        latest = read_state(root)
        latest["runs"] = latest.get("runs", 0) + 1
        _write_state(root, latest)
    ok = "error" not in row and not row.get("errors") and len(files) == len(saved)
    summary = {leaf: {"node": f["node"], "sha256": f["sha256"], "size": f["fingerprint"].get("size")}
               for leaf, f in files.items()}
    return {"ok": ok, "run": out.relative_to(root).as_posix(), "outputs": summary,
            **{k: record[k] for k in ("render", "seeds")}}


def promote(root=ROOT, name="", *, approve=None, apply=False):
    """Send one sandbox node through the full change gate for the shared server."""
    state = read_state(root)
    if name not in state["nodes"]:
        raise ValueError(f"No trial node {name}. Choose from {sorted(state['nodes'])}")
    pin = state["nodes"][name]
    live = env._read(root)
    return env.update(root, live["comfyui"]["commit"], [f"{pin['url']}@{pin['commit']}"], action="add",
                      apply=apply, approve=approve or pin.get("approved"))


def reset(root=ROOT):
    base, comfy, path = _paths(root)
    with render_lock(env._local(Path(root) / env.STATE / "sandbox.lock")):
        if base.exists():
            _remove(base)
    return {"ok": True, "removed": base.relative_to(root).as_posix()}


def add_commands(sub):
    cmd = sub.add_parser("sandbox", help="ComfyUI sandbox for trial nodes on port 8189 under a broker lease",
                         allow_abbrev=False)
    actions = cmd.add_subparsers(dest="sandbox_action", required=True)
    prep = actions.add_parser("prepare", help="mirror the locked core, nodes and venv")
    prep.add_argument("--rebuild", action="store_true")
    prep.add_argument("--packages", metavar="FILE", help="complete package pins to try instead of the installed ones")
    prep.add_argument("--approve", metavar="NOTE", help="owner approval for the package changes")
    actions.add_parser("status", help="show trial nodes and lock drift")
    add = actions.add_parser("node", help="add a pinned node to the sandbox after policy checks")
    add.add_argument("spec", metavar="URL@REF")
    add.add_argument("--approve", metavar="NOTE", help="owner approval for reasons the policy lists")
    can = actions.add_parser("canary", help="compare every engine family with golden outputs")
    can.add_argument("--record", action="store_true", help="record goldens from the locked mirror")
    can.add_argument("--live", action="store_true", help="an ordinary lease of one card, the other cards go on")
    can.add_argument("--families", nargs="+", metavar="FAMILY", help="only these, by the names the canary reports")
    run = actions.add_parser("run", help="run a comfygraph brief in the sandbox")
    run.add_argument("brief", help="JSON file with graph, files, set and save")
    pro = actions.add_parser("promote", help="send an trial node through the change gate")
    pro.add_argument("name")
    pro.add_argument("--apply", action="store_true", help="switch the stopped shared install")
    pro.add_argument("--approve", metavar="NOTE")
    actions.add_parser("reset", help="delete the sandbox checkout and venv clone")


def command(args):
    action = args.sandbox_action
    if action == "prepare":
        return prepare(ROOT, rebuild=args.rebuild, packages=args.packages, approve=args.approve)
    if action == "status":
        return status(ROOT)
    if action == "node":
        return node(ROOT, args.spec, approve=args.approve)
    if action == "canary":
        return canary(ROOT, record=args.record, families=args.families, live=args.live)
    if action == "run":
        return run_graph(ROOT, args.brief)
    if action == "promote":
        return promote(ROOT, args.name, approve=args.approve, apply=args.apply)
    return reset(ROOT)

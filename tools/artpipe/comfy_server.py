"""Manage one loopback ComfyUI and inspect jobs without submitting probes."""

from contextlib import ExitStack, contextmanager, suppress
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from http.client import HTTPConnection, HTTPException, HTTPSConnection, IncompleteRead
from urllib.parse import quote

import art_config
from reply_text import preview, redact
import comfy_launch
import gpu_cards
import comfy_unit
from paths import publish_new, code_root, contained, resolve_runtime_home, runtime_home as ROOT
from render_lock import holder, idle_render_lock, render_lock

# One ComfyUI address for every caller (./art config: endpoints.comfy.url or the endpoint named by
# roles.generate; ARTPIPE_COMFY_URL and COMFY_PORT are aliases). Only a loopback http address is managed.
COMFY = art_config.comfy()
LOCAL = COMFY["local"]
HOST = COMFY["host"] if LOCAL and COMFY["host"] != "localhost" else "127.0.0.1"   # managed: loopback only
PORT = COMFY["port"]
URL = COMFY["url"]
SHARED_FILES = COMFY["shared_files"]
BASE = ROOT / "output" / ("comfyui" if PORT == 8188 else f"comfyui-{PORT}")
LOG = BASE.with_suffix(".log")
LOCK = BASE.with_suffix(".lock")
GUARD = BASE.with_suffix(".guard")
PROFILES = {
    "default": [], "cache-none": ["--cache-none"], "cpu": ["--cpu"],
    "highvram": ["--highvram"], "novram": ["--novram"],
    "lowvram": ["--disable-dynamic-vram", "--lowvram"],
}
OFFLINE = (OSError, HTTPException, ValueError, RuntimeError)


class PromptError(RuntimeError):
    def __init__(self, payload):
        self.payload = payload
        error = payload.get("error", {})
        super().__init__(error.get("message", "Prompt rejected") if isinstance(error, dict) else str(error))


class RouteNotFound(RuntimeError):
    pass


def _connect(timeout, port=None):
    """port selects another loopback ComfyUI, such as a lane reached through a tunnel."""
    if port:
        return HTTPConnection("127.0.0.1", port, timeout=timeout), "", {}
    if COMFY["problem"] is not None:
        raise COMFY["problem"]   # never fall back to another address
    headers = {}
    if COMFY["key"]:
        headers["Authorization"] = "Bearer " + art_config.read_key({"name": COMFY["name"], "key": COMFY["key"]})
    cls = HTTPSConnection if COMFY["scheme"] == "https" else HTTPConnection
    return cls(COMFY["host"], PORT, timeout=timeout), COMFY["prefix"], headers


TRANSIENT = (TimeoutError, ConnectionResetError, BrokenPipeError, ConnectionAbortedError, IncompleteRead)


def _can_retry():
    # An unmanaged endpoint has no local PID. A refused connection still fails immediately.
    record = _record() if LOCAL else None
    return not record or _process(record) is not None


def read_with_retry(path, fetch, timeout=None, *, alive=_can_retry):
    """Retry only idempotent reads. Share the caller's time limit across all attempts."""
    budget = timeout if timeout is not None else 60
    first = 45 if path.startswith("/object_info") else 15 if path == "/view" else 4
    end = time.monotonic() + budget
    left = budget
    for attempt in range(4):
        try:
            return fetch(min(left, first * 2 ** attempt))
        except ConnectionRefusedError as exc:
            raise ConnectionRefusedError(f"ComfyUI refused the connection for {path}") from exc
        except TRANSIENT as exc:
            if not alive():
                raise ConnectionError(f"ComfyUI process exited while reading {path}") from exc
            pause = .25 * 2 ** attempt
            if attempt == 3 or end - time.monotonic() <= pause:
                raise TimeoutError(f"ComfyUI timed out reading {path} after {attempt + 1} attempts") from exc
            time.sleep(pause)
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"ComfyUI timed out reading {path}") from exc


def accepted_prompt(request, key):
    """Resolve a lost POST reply by client UUID. Never post the graph a second time."""
    queue = request("/queue")
    if any(row[1] == key for state in ("queue_running", "queue_pending") for row in queue[state]):
        return {"prompt_id": key}
    if key in request("/history/" + quote(key, safe="")):
        return {"prompt_id": key}
    raise TimeoutError(f"ComfyUI did not confirm prompt {key}. Check its status before retrying.")


def api(path, body=None, *, timeout=None, content_type=None, port=None):
    """port selects another loopback ComfyUI, such as the sandbox lane."""
    if body is not None and not port and COMFY["problem"] is None:
        art_config.require_terms(COMFY["endpoint"])   # prompts and uploads send inputs to that server
    if body is None:
        return read_with_retry(path, lambda seconds: _request(path, None, seconds, None, port),
                               timeout, alive=(lambda: True) if port else _can_retry)
    return _request(path, body, timeout or 45, content_type, port)


def _request(path, body, timeout, content_type, port):
    conn, prefix, headers = _connect(timeout, port)
    key = headers.get("Authorization", "").removeprefix("Bearer ")
    try:
        if body is None:
            conn.request("GET", prefix + path, headers=headers)
        else:
            if content_type is None:
                body = json.dumps(body, allow_nan=False).encode()
                content_type = "application/json"
            conn.request("POST", prefix + path, body, {**headers, "Content-Type": content_type})
        response = conn.getresponse()
        if response.status == 404:
            raise RouteNotFound(path)
        if response.status == 400 and path == "/prompt":
            raise PromptError(redact(json.load(response), key))
        if response.status != 200:
            raise RuntimeError(f"{path} {response.status}: {preview(response, 500, key)}")
        if path == "/free":
            data = response.read()
            return json.loads(data) if data.strip() else {}
        reply = json.load(response)
        # A 200 can still carry an execution failure. Keep successful data verbatim,
        # even when the credential is an ordinary word like "none".
        if key and path.startswith("/history/") and isinstance(reply, dict):
            for row in reply.values():
                status = row.get("status") if isinstance(row, dict) else None
                if isinstance(status, dict) and status.get("status_str") == "error":
                    row["status"] = redact(status, key)
        if key and path == "/prompt" and isinstance(reply, dict) and reply.get("node_errors"):
            reply["node_errors"] = redact(reply["node_errors"], key)
        return reply
    finally:
        conn.close()


def mirror_outputs(prompt_id, subfolder, *, timeout=120):
    """Copy a finished prompt's files from a server that does not share this project's comfyui/output.

    Files land at the same comfyui/output/SUBFOLDER/NAME paths a local server would write, so output
    collection is identical. Returns the number of files copied (0 for a server that shares files)."""
    if SHARED_FILES:
        return 0
    history = api("/history/" + quote(prompt_id, safe="")).get(prompt_id) or {}
    target = contained(ROOT, "comfyui/output")
    want = Path(subfolder).as_posix().strip("/")
    count = 0
    for node in (history.get("outputs") or {}).values():
        for rows in node.values() if isinstance(node, dict) else ():
            for row in rows if isinstance(rows, list) else ():
                if not isinstance(row, dict) or row.get("type") != "output":
                    continue
                sub, name = str(row.get("subfolder", "")).strip("/"), str(row.get("filename", ""))
                if sub != want or not name or "/" in name or "\\" in name or name.startswith("."):
                    continue
                dest = contained(target, f"{sub}/{name}" if sub else name)
                query = "filename=" + quote(name) + "&subfolder=" + quote(sub) + "&type=output"
                read_with_retry("/view", lambda seconds: _download(query, dest, seconds), timeout)
                count += 1
    return count


def _download(query, dest, timeout):
    conn, prefix, headers = _connect(timeout)
    try:
        conn.request("GET", prefix + "/view?" + query, headers=headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"/view {response.status} for {dest.name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + ".partial")
        partial.unlink(missing_ok=True)   # A stopped run leaves its own. Unlink, so that a link is never followed.
        out = partial.open("xb")
        try:
            with out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
                if isinstance(response.length, int) and response.length > 0:
                    raise IncompleteRead(b"", response.length)
            try:
                publish_new(partial, dest)
            except FileExistsError:
                import filecmp
                if dest.is_symlink() or not filecmp.cmp(partial, dest, shallow=False):
                    raise FileExistsError(f"ComfyUI output differs from existing file {dest}. Local file preserved.")
        finally:
            partial.unlink(missing_ok=True)
    finally:
        conn.close()


def queue(port=None, *, timeout=None):
    options = {} if timeout is None else {"timeout": timeout}
    data = api("/queue", port=port, **options)
    keys = ("running", "pending")
    if any(not isinstance(data.get("queue_" + k), list) for k in keys):
        raise ValueError("Invalid ComfyUI queue response")
    return {k: len(data["queue_" + k]) for k in keys}


def free_idle(*, request=None, settle=None):
    """Request an unload under the caller's GPU lease or broker lock."""
    if not LOCAL:
        return False
    with render_lock(GUARD):
        if gpu_cards.flags():
            gpu_cards.check_server(api("/system_stats"))
        if any(queue().values()):
            return False
        (request or api)("/free", {"unload_models": True, "free_memory": True})
        return settle() if settle else True


def _own_gpu():
    """This process or a parent of it holds the GPU lock alone. A shared lease has no single holder."""
    pid = (holder(ROOT / "data/artpipe/render.lock") or {}).get("pid")
    if not pid:
        return False
    import psutil
    return pid == os.getpid() or pid in {p.pid for p in psutil.Process().parents()}


def unload_own(any_server=False):
    """Ask the server that Artpipe started, or any local one, to unload if it is idle. The caller holds the GPU or the broker lock."""
    try:
        return bool(LOCAL and (any_server or _process(_record())) and free_idle())
    except Exception as exc:  # noqa: BLE001 - a stopped server is a normal state, driver memory decides
        print(f"ComfyUI unload skipped ({type(exc).__name__}: {exc})", file=sys.stderr)
        return False


def releasable_ram_mib():
    """MiB of main memory the server Artpipe started keeps for models and gives back on demand. 0 when busy or unknown."""
    import comfy_memory
    try:
        process = _process(_record()) if LOCAL else None
        return comfy_memory.offloaded_mib(process.pid) if process and not any(queue(timeout=1).values()) else 0
    except Exception:  # noqa: BLE001 - a stopped or slow server gives nothing back
        return 0


def make_room(free_mib, need, *, sleep=time.sleep):
    """Free VRAM in MiB for a worker that already holds the GPU. When it is short, an idle server that Artpipe
    started unloads its models first. Never touches a busy server, another program's server or another job's lease."""
    free = free_mib()
    if free >= need:
        return free
    asked = _own_gpu() and unload_own()
    for _ in range(10 if asked else 0):
        sleep(.5)
        free = free_mib()
        if free >= need:
            break
    return free


def prompt_state(key, port=None):
    """Read the queue first so a completion during these requests is visible in history."""
    from diagnostics import remaining

    data = api("/queue", port=port, timeout=remaining(None))
    history = api("/history/" + quote(key, safe=""), port=port, timeout=remaining(None)).get(key)
    for state in ("running", "pending"):
        if any(row[1] == key for row in data["queue_" + state]):
            return state, None
    if history is not None:
        return history.get("status", {}).get("status_str", "unknown"), history
    return "unknown", None


def stopped(exc):
    """Whether this failed request shows that the local server is not running, so no prompt is queued or drawn there."""
    return LOCAL and isinstance(exc, ConnectionRefusedError) and not _process(_record())


def plan_prompt_state(key):
    """prompt_state for a plan. A stopped local server knows as little of the prompt as a restarted one."""
    try:
        return prompt_state(key)
    except ConnectionRefusedError as exc:
        if stopped(exc):
            return "unknown", None
        where = ("ComfyUI is starting or does not answer. Check ./art comfy health" if LOCAL else
                 "The configured ComfyUI is not running. Start it there")
        raise ConnectionRefusedError(f"{where}, then repeat this command. Only it knows whether prompt {key} finished.") from exc


def tail():
    try:
        with LOG.open("rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - 4096))
            lines = f.read().decode(errors="replace").splitlines()
            return [re.sub(r"\x1b\[[0-9;]*m", "", line)[:240] for line in lines[-6:]]
    except OSError:
        return []


def _record():
    if LOCK.is_file():
        return json.loads(LOCK.read_text())
    return {}


def server_pid(home, port):
    """PID of the server Artpipe started on any card's port, None when it is gone or the PID was reused."""
    base = Path(home) / "output" / ("comfyui" if port == 8188 else f"comfyui-{port}")
    try:
        record = json.loads(base.with_suffix(".lock").read_text())
        import psutil
        process = psutil.Process(record["pid"])
        return record["pid"] if process.create_time() == record["created"] else None
    except Exception:  # noqa: BLE001 - an unknown server is counted in full
        return None


def _empty_file(home, port):
    return Path(home) / "output" / ("comfyui.empty" if port == 8188 else f"comfyui-{port}.empty")


def _note_empty(pid):
    """What a server holds before its first prompt. Later nobody can tell that from what it kept."""
    import comfy_memory

    held = comfy_memory.held_mib(pid)
    with suppress(*OFFLINE):
        if held and not any(queue().values()) and not api("/history?max_items=1"):
            _empty_file(ROOT, PORT).write_text(json.dumps({"pid": pid, "created": _record().get("created"), "mib": held}))


def empty_mib(home, port, pid):
    """What this very server held right after its start, or None."""
    with suppress(OSError, ValueError, KeyError, TypeError):
        noted = json.loads(_empty_file(home, port).read_text())
        if noted["pid"] == pid == server_pid(home, port) and noted["created"] == json.loads(
                _empty_file(home, port).with_suffix(".lock").read_text())["created"]:
            return noted["mib"]


def _process(record):
    """Check PID reuse, owner and exact launch argv before allowing a signal."""
    if not record:
        return None
    import psutil  # ComfyUI dependency, unnecessary for planning and client-only operations
    try:
        proc = psutil.Process(record["pid"])
        if (proc.create_time() == record["created"] and proc.username() == record["owner"]
                and proc.cmdline()[1:] == record["args"]
                and str(ROOT / "comfyui/main.py") in record["args"]):
            return proc
    except psutil.NoSuchProcess:
        pass
    return None


def health(*, deadline=None):
    info = {"ok": False, "address": f"{HOST}:{PORT}" if LOCAL else URL, "managed": False}
    if not LOCAL:
        info["unmanaged"] = "configured address is not the local managed server (./art config)"
    try:
        record = _record()
        if _process(record):
            info.update(managed=True, **{k: record[k] for k in ("pid", "owner", "profile", "flags", "idle_timeout")})
            if sys.platform == "linux" and comfy_unit.owns(record["pid"]):
                info["unit"] = comfy_unit.UNIT
        request = api if deadline is None else lambda path: api(path, timeout=_startup_remaining(deadline))
        nodes = request("/object_info")
        if not isinstance(nodes, dict) or not nodes:
            raise ValueError("Empty /object_info")
        stats = request("/system_stats")
        if info.get("profile") == "cpu":
            if not stats.get("devices") or stats["devices"][0].get("type") != "cpu":
                raise ValueError("Expected a CPU ComfyUI server")
        elif LOCAL:
            gpu_cards.check_server(stats)
        depth = queue() if deadline is None else queue(timeout=_startup_remaining(deadline))
        info.update(ok=True, nodes=len(nodes), version=stats["system"].get("comfyui_version"), queue=depth)
    except OFFLINE as exc:
        info.update(ok=False, error=str(exc), log_tail=tail())
    return info


def requirements(steps):
    if steps and Path(__file__).with_name("placement.py").is_file():
        import placement
        return placement.requirements(steps)
    return {}


def start_command(steps, job="JOB"):
    """The command that starts the server these steps need, or None when it runs elsewhere."""
    if not art_config.comfy()["local"]:
        return None
    return "./art comfy start" + (f" --job {job}" if requirements(steps) else "")


def offline(steps):
    """What to tell a caller whose steps need a ComfyUI that is not running."""
    command = start_command(steps)
    return {"error": "ComfyUI is not running" + (f". Start it with {command}" if command else ""),
            **({"fix_cmd": command} if command else {})}


def flag_errors(required, stats):
    if required:
        import placement
        return placement.server_errors(required, stats)
    return []


def _launch_flags(profile, required):
    flags = list(PROFILES[profile])
    for name, values in required.items():
        if name not in flags:
            flags.extend([name, *map(str, values)])
    errors = flag_errors(required, {"system": {"argv": flags}})
    if errors:
        raise ValueError(", ".join(errors))
    return flags


def _service_paths():
    """Detached processes outlive the worktree that requested the start."""
    svc_tools = os.environ.get("ARTPIPE_SERVICE_TOOLS", "")
    svc_tmp = os.environ.get("ARTPIPE_SERVICE_TMP", "")
    if svc_tools and svc_tmp:
        t_path, s_path = Path(svc_tools), Path(svc_tmp)
        if t_path.is_absolute() and s_path.is_absolute() and len(t_path.parents) >= 2 and code_root.is_relative_to(t_path.parents[1]):
            return t_path, s_path
    tools = resolve_runtime_home(code_root, {}) / "tools/artpipe"
    return tools, contained(ROOT, "data/artpipe/tmp/comfyui")


def _service_env():
    tools, scratch = _service_paths()
    scratch.mkdir(parents=True, exist_ok=True)
    env = dict(art_config.scrub_env(os.environ), ARTPIPE_HOME=str(ROOT), PWD=str(ROOT),
               ARTPIPE_PYTHON=str(comfy_launch.interpreter(ROOT / "comfyui")),
               TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch))
    env.pop("OLDPWD", None)
    env.pop("PYENV_DIR", None)
    for key in ("PYTHONHOME", "VIRTUAL_ENV", comfy_unit.UNIT_FLAGS, comfy_launch.START_DEADLINE):
        env.pop(key, None)
    # art.py adds checkout-local imports. Preserve other configured search paths.
    entries = [str(tools)]
    for entry in env.get("PYTHONPATH", "").split(os.pathsep):
        if entry and entry not in entries and not Path(entry).is_relative_to(code_root):
            entries.append(entry)
    env["PYTHONPATH"] = os.pathsep.join(entries)
    return env


def _spawn(args):
    opts = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
            if os.name == "nt" else {"start_new_session": True})
    with LOG.open("ab") as log:
        return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, cwd=ROOT, env=_service_env(), **opts)


def _spawn_managed(main, python, profile, idle_timeout, flags):
    import psutil
    entry = [str(main)]
    if os.name == "nt" and (ROOT / "packages/msvc-runtime").is_dir():
        from setup_runtime import pins
        from setup_tools import ready

        local_runtime = contained(ROOT, "packages/msvc-runtime")
        if ready(local_runtime, pins()["archives"]["msvc-runtime"]["sha256"]):
            entry = [str(comfy_launch.checkout() / "tools/artpipe/comfy_launch_windows.py"), str(local_runtime), *entry]
    args = ["-B", "-u", *entry, "--disable-auto-launch", "--listen", HOST,
            "--port", str(PORT), *flags, *comfy_launch.start_flags(main.parent, flags, comfy_launch.checkout(), ROOT, PORT)]
    if profile != "cpu":
        args.extend(gpu_cards.flags())
    if gpu_cards.flags():
        user = BASE / "user"
        user.mkdir(parents=True, exist_ok=True)
        args.extend(["--user-directory", str(user), "--temp-directory", str(BASE / "temp")])
    child = _spawn([str(python), *args])
    try:
        proc = psutil.Process(child.pid)
        record = dict(pid=child.pid, owner=proc.username(), created=proc.create_time(), args=args,
                      profile=profile, flags=flags, idle_timeout=idle_timeout)
        tmp = LOCK.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(LOCK)
        return child, record
    except BaseException:
        _terminate_start(child)
        raise


def _unmanaged(action):
    return {"ok": False, "code": "comfy_unmanaged", "address": URL,
            "error": f"Cannot {action} {URL}: only the local loopback server is managed. "
                     "Manage that server where it runs, or ./art config --unset endpoints.comfy.url"}


def _startup_remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"ComfyUI readiness wait expired. See {LOG}")
    return remaining


@contextmanager
def _startup_guard(deadline):
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(render_lock(GUARD, blocking=False))
            except BlockingIOError:
                time.sleep(min(.2, _startup_remaining(deadline)))
            else:
                break
        yield


def _terminate_start(child):
    # Only signal the child created by this start. A different server may have won the port.
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)


def _await_managed(child, record, deadline):
    try:
        while child.poll() is None:
            remaining = _startup_remaining(deadline)
            with socket.socket() as probe:
                probe.settimeout(min(1, remaining))
                listening = probe.connect_ex((HOST, PORT)) == 0
            if listening:
                result = health(deadline=deadline)
                if result["ok"] and result.get("pid") == child.pid:
                    return result
            time.sleep(min(.5, _startup_remaining(deadline)))
        raise RuntimeError(f"ComfyUI exited before readiness (exit {child.returncode}). See {LOG}")
    except BaseException:
        try:
            _terminate_start(child)
        finally:
            with suppress(BlockingIOError), render_lock(GUARD, blocking=False):
                if _record() == record:
                    LOCK.unlink(missing_ok=True)
        raise


def start(profile, idle_timeout, steps=None, startup_timeout=None):
    if not LOCAL:
        return _unmanaged("start")
    if idle_timeout < 0:
        raise ValueError("--idle-timeout must be nonnegative seconds")
    if startup_timeout is not None and startup_timeout <= 0:
        raise ValueError("--startup-timeout must be positive seconds")
    deadline = time.monotonic() + (startup_timeout or comfy_launch.START_TIMEOUT)
    if inherited := os.environ.get(comfy_launch.START_DEADLINE):
        deadline = min(deadline, float(inherited))
    # Forward only normalized memory controls. Jobs may use stdin or a private
    # worktree, and their prompts and paths must never appear in a unit command.
    if forwarded := os.environ.get(comfy_unit.UNIT_FLAGS):
        controls = json.loads(forwarded)
        steps = [{"offload": {"method": "server", "flags": controls}}] if controls else []
    required = requirements(steps)
    flags = _launch_flags(profile, required)
    with _startup_guard(deadline):
        # Never take ownership of an existing listener, including a legacy shell launch.
        with socket.socket() as probe:
            probe.settimeout(1)
            occupied = probe.connect_ex((HOST, PORT)) == 0
        if occupied or _process(_record()):
            info = health()
            if info["ok"]:
                argv = api("/system_stats")["system"].get("argv", [])
                if (profile != "cpu" and info.get("profile") == "cpu"
                        or not set(PROFILES[profile]) <= set(argv)
                        or flag_errors(required, {"system": {"argv": argv}})
                        or (idle_timeout and idle_timeout != info.get("idle_timeout"))):
                    info.update(ok=False, error="Existing server has different launch settings")
            return {**info, "started": False}
        main = ROOT / "comfyui/main.py"
        if not main.is_file():
            err = FileNotFoundError(
                f"ComfyUI is not installed at {main}. Run ./art setup --tools --stage comfy first."
            )
            err.fix_cmd = "./art setup --tools --stage comfy"
            err.setup_fix_cmd = "./art setup --tools --stage comfy"
            raise err
        python = comfy_launch.interpreter(main.parent)
        comfy_launch.check_python(python, _startup_remaining(deadline))
        use_unit = comfy_unit.available(PORT)
        if not use_unit:
            child, record = _spawn_managed(main, python, profile, idle_timeout, flags)
    if use_unit:
        # Release the guard before the inner CLI repeats the listener and PID checks.
        comfy_unit.launch(ROOT, *_service_paths(), PORT, profile, idle_timeout, flags, deadline=deadline)
        info = health(deadline=deadline)
        if (not info["ok"] or not info["managed"] or info.get("unit") != comfy_unit.UNIT
                or info["flags"] != flags or info["idle_timeout"] != idle_timeout):
            raise RuntimeError(f"Cannot verify {comfy_unit.UNIT} ownership and launch flags. See {LOG}")
        return {**info, "started": True, **comfy_launch.pack_note()}
    result = _await_managed(child, record, deadline)
    _note_empty(child.pid)
    if idle_timeout:
        tools, _ = _service_paths()
        _spawn([str(python), "-B", str(tools / "comfy_server.py"), str(child.pid)])
    return {**result, "started": True, **comfy_launch.pack_note()}


def stop(*, expected=None):
    if not LOCAL:
        return _unmanaged("stop")
    if os.environ.get("ARTPIPE_BROKER_HELD") == "1":
        return _stop_idle(expected)     # the caller holds this card's lock already (comfy_window)
    # A worker can be between claim and POST while /queue is still empty.
    # Acquire in the same order as submission. Never wait behind a render.
    try:
        with idle_render_lock(ROOT / "data/artpipe/render.lock"):
            return _stop_idle(expected)
    except BlockingIOError:
        return {"ok": False, "error": "GPU render lock is busy"}


def _wrong_card(record):
    """Why this managed process may belong to another card, whose lock we do not hold."""
    if not gpu_cards.flags() or "--cpu" in record["args"]:
        return None
    stats = {"system": {"argv": record["args"]}, "devices": [{}]}
    if "--cuda-device" not in record["args"]:
        try:
            stats = api("/system_stats", timeout=5)
        except OFFLINE:
            return None     # it hangs and nothing names another card, so it can still be stopped
    try:
        gpu_cards.check_server(stats)
    except ValueError as exc:
        return str(exc)


def _stop_idle(expected):
    with render_lock(GUARD):
        record = _record()
        if expected and record != expected:
            return {"ok": False, "error": "Server changed"}
        try:
            counts = queue()
        except OFFLINE as exc:
            return {"ok": False, "error": f"Cannot confirm an empty queue: {exc}"}
        if any(counts.values()):
            return {"ok": False, "error": "ComfyUI is busy", "queue": counts}
        proc = _process(record)
        if not proc:
            return {"ok": False, "error": "No verified managed ComfyUI process"}
        if wrong := _wrong_card(record):
            return {"ok": False, "error": f"Not stopped. {wrong}"}
        import psutil
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except psutil.TimeoutExpired:
            return {"ok": False, "error": "Timed out waiting for shutdown"}
        LOCK.unlink()
        return {"ok": True, "stopped": record["pid"]}


def _idle(pid):
    record = _record()
    if record.get("pid") != pid or not record["idle_timeout"]:
        return
    delay = record["idle_timeout"]
    idle_since = time.monotonic()
    previous = None
    while record == _record() and _process(record):
        try:
            # Observe short prompts that started and finished between polls too.
            latest = list(api("/history?max_items=1"))
            if any(queue().values()) or latest != previous:
                idle_since = time.monotonic()
            previous = latest
            if time.monotonic() - idle_since >= delay and stop(expected=record)["ok"]:
                return
        except OFFLINE:
            idle_since = time.monotonic()
        time.sleep(min(5, delay / 2))


def _screens():
    """Links to the simple screens this server really offers. A start never fails over them."""
    import comfy_apps
    try:
        offered = api("/workflow_templates").get("Artpipe") or []
    except (OFFLINE, AttributeError):
        return {}
    links = {name: link for name, link in comfy_apps.links(PORT, HOST).items() if name.replace(" ", "-") in offered}
    return {"screens": links} if links else {}


def _default_profile():
    from paths import BOOTSTRAP_PLACEMENT

    receipt = ROOT / BOOTSTRAP_PLACEMENT
    if os.name == "nt" and receipt.is_file():
        with suppress(OSError, ValueError):
            if json.loads(receipt.read_text(encoding="utf-8")).get("windows_packages") == "cpu":
                return "cpu"
    return "default"


def add_commands(sub):
    launch = sub.add_parser("start", help="start or reuse local ComfyUI")
    launch.add_argument("--profile", choices=PROFILES, default=_default_profile())
    launch.add_argument("--job", dest="comfy_job", help="apply this job's required launch flags")
    launch.add_argument("--idle-timeout", type=int, default=0, help="idle seconds until stop (0 disables)")
    launch.add_argument("--startup-timeout", type=int,
                        help=f"readiness deadline in seconds (default {comfy_launch.START_TIMEOUT})")
    sub.add_parser("health", help="readiness, ownership and queue depth")
    sub.add_parser("stop", allow_abbrev=False, help="stop managed ComfyUI only when its queue is empty")
    sub.add_parser("preflight", help="validate graphs without enqueueing").add_argument("comfy_job", metavar="JOB")
    sub.add_parser("triage", help="explain a failure").add_argument("target", metavar="MANIFEST|PROMPT_ID")
    sub.add_parser("reconcile", help="collect completed outputs after the runner exited").add_argument("manifest")


def command(args):
    cmd = args.comfy_command
    if cmd == "start":
        info = start(args.profile, args.idle_timeout, getattr(args, "steps", None), args.startup_timeout)
        return {**info, **_screens()} if info["ok"] and LOCAL else info
    if cmd == "stop":
        return stop()
    if cmd == "health":
        return health()
    if cmd == "preflight":
        from comfy_graphs import preflight
        return preflight(args.steps)
    if cmd == "reconcile":
        from comfy_reconcile import reconcile
        return reconcile(code_root, args.manifest)
    from comfy_triage import triage
    return triage(code_root, args.target)


if __name__ == "__main__":
    _idle(int(sys.argv[1]))

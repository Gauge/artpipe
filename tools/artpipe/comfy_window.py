"""Hold every card's queue for a moment, stop the managed ComfyUI servers and start them again as they were.

A held `render.lock` lets the running step end and starts no other. Waiting jobs keep their tickets and go on when it is free."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time

from paths import cli_command, code_root
from startup_env import REPORTING_OFF
from render_lock import file_lock

HELD = "ARTPIPE_BROKER_HELD"
PATIENCE = 60      # seconds the first free card waits for the others before its queue goes on
REST = 20          # seconds the queues run between two attempts
LIMIT = 3600       # seconds until giving up
START_LIMIT = 180  # seconds for one server to answer


class Busy(ValueError):
    """The cards or the installation did not come free. Nothing was changed."""


def _say(**row):
    print(json.dumps({"comfy": "window", **row}), file=sys.stderr, flush=True)


def survey(root):
    """The running managed servers with what a like start needs."""
    import psutil
    rows = []
    for record in sorted((root / "output").glob("comfyui*.lock")):
        match = re.fullmatch(r"comfyui(?:-(\d+))?\.lock", record.name)
        if not match:
            continue
        try:
            data = json.loads(record.read_text())
            process = psutil.Process(data["pid"])
            if process.create_time() != data["created"]:
                continue
            env = process.environ()
        except (FileNotFoundError, psutil.NoSuchProcess):
            continue
        port = int(match[1] or 8188)
        profile = data["profile"]
        import comfy_server
        if data["flags"] != comfy_server.PROFILES[profile]:
            raise ValueError(f"The server on port {port} runs with flags of a job ({' '.join(data['flags'])}). "
                             "Start it with a plain profile first")
        rows.append({"port": port, "pid": data["pid"], "profile": profile, "idle_timeout": data["idle_timeout"],
                     "device": env.get("ARTPIPE_GPU_DEVICE")})
    return rows


def _queues(root):
    base = root / "data/artpipe"
    return [p.parent for p in (base / "broker.sqlite3", *sorted(base.glob("cuda-[0-9]*/broker.sqlite3")))
            if p.is_file()] or [base]


def _active(folder):
    """Jobs that still run although nobody holds the card. A worker that was killed leaves its record until the next job
    clears it. It does not count, and `stop` refuses while the server works on a prompt."""
    from broker import owner_exited
    path = folder / "broker.sqlite3"
    if not path.is_file():
        return 0
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
        rows = db.execute("SELECT process,usage FROM jobs WHERE state IN ('leased','running','waiting')").fetchall()
    children = [json.loads(usage or "{}").get("sandbox_child") for _, usage in rows]
    return sum(not owner_exited(json.loads(process or "null")) or bool(child and not owner_exited(child))
               for (process, _), child in zip(rows, children))


def _prompts(servers):
    """Ports that still work on a prompt. Somebody may have sent it past the queue, so the lock alone says nothing."""
    busy = []
    for server in servers:
        try:
            with closing(HTTPConnection("127.0.0.1", server["port"], timeout=5)) as con:
                con.request("GET", "/queue")
                if any(json.loads(con.getresponse().read()).values()):
                    busy.append(server["port"])
        except ConnectionRefusedError:
            continue
        except (OSError, ValueError):
            busy.append(server["port"])     # it does not say, so it may be working
    return busy


def torch_users(root, but=()):
    """Processes that still have the installed PyTorch loaded. Replacing its files under them would break them."""
    prefix, found = str(root / "comfyui/.venv") + "/", []
    for maps in Path("/proc").glob("[0-9]*/maps"):
        pid = int(maps.parent.name)
        if pid in but:
            continue
        try:
            text = maps.read_text(errors="replace")
        except OSError:
            continue        # it ended, or belongs to somebody else
        if prefix in text and "libtorch" in text:
            found.append(pid)
    return found


@contextmanager
def _cards(root, servers, *, patience=PATIENCE, limit=LIMIT):
    """All queues at once. The first free card waits only `patience` for the others, then its queue goes on."""
    folders, end, why = _queues(root), time.monotonic() + limit, "busy"
    while True:
        with ExitStack() as held:
            left, first, prompts = list(folders), None, []
            while left:
                for folder in list(left):
                    try:
                        held.enter_context(file_lock(folder / "render.lock", blocking=False))
                    except BlockingIOError:
                        continue
                    left.remove(folder)
                    first = first or time.monotonic()
                now = time.monotonic()
                if left and (now > end or first and now - first > patience):
                    break
                if left:
                    time.sleep(.01)     # a waiting job asks four times a second
            while not left and (prompts := _prompts(servers)) and time.monotonic() - first <= patience:
                time.sleep(.2)
            if left:
                why = "a step still runs on " + ", ".join(p.name for p in left)
            elif prompts:
                why = f"a server still works on a prompt: {prompts}"
            elif lost := [p.name for p in folders if _active(p)]:
                why = "a prompt is not finished on " + ", ".join(lost)
            elif users := torch_users(root, {row["pid"] for row in servers} | {os.getpid()}):
                why = f"other processes use the installed PyTorch: {users}"
            else:
                yield first
                return
        if time.monotonic() + REST > end:
            raise Busy(f"The cards did not come free together ({why}). Nothing was changed")
        _say(event="retry", why=why)
        time.sleep(REST)


@contextmanager
def _signals():
    """A stop request undoes the change instead of leaving the servers down. While undoing, it is ignored."""
    if threading.current_thread() is not threading.main_thread():
        yield lambda: None
        return
    calm = False

    def shield():
        nonlocal calm
        calm = True

    def react(number, _frame):
        if not calm:
            shield()
            raise SystemExit(128 + number)
    names = [getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n)]
    before = {n: signal.signal(n, react) for n in names}
    try:
        yield shield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def _service():
    return bool(shutil.which("systemd-run")) and subprocess.run(
        ["systemctl", "--user", "show", "-p", "Version", "--value"], capture_output=True).returncode == 0


class Window:
    def __init__(self, root, servers):
        self.root, self.servers, self.times, self.up = root, servers, {}, False

    def _env(self, server, **extra):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("ARTPIPE_") and k not in ("COMFY_PORT", "CUDA_VISIBLE_DEVICES", "PYTHONPATH")}
        env.update(ARTPIPE_HOME=str(self.root), COMFY_PORT=str(server["port"]), **extra)
        env.update(REPORTING_OFF)
        if server["device"]:
            env["ARTPIPE_GPU_DEVICE"] = server["device"]
        return env

    def _each(self, work, servers):
        if not servers:
            return []
        with ThreadPoolExecutor(len(servers)) as pool:
            return [error for error in pool.map(work, servers) if error]

    def stop(self):
        self.up = False
        running = {row["port"] for row in survey(self.root)}

        def one(server):
            done = subprocess.run(cli_command("comfy", "stop", root=code_root), cwd=code_root, capture_output=True,
                                  encoding="utf-8", env=self._env(server, **{HELD: "1"}), timeout=60)
            if done.returncode:
                return f"port {server['port']}: {(done.stdout + done.stderr).strip()[-300:]}"
        errors = self._each(one, [s for s in self.servers if s["port"] in running])
        if errors:
            raise Busy("A server did not stop. " + "; ".join(errors))

    def _command(self, server, env):
        home = self.root if (self.root / "art").is_file() else code_root
        command = cli_command("comfy", "start", "--profile", server["profile"],
                              "--idle-timeout", server["idle_timeout"], "--startup-timeout", START_LIMIT, root=home)
        if server["port"] == 8188 or not _service():     # 8188 starts its own unit
            return command, home
        # Otherwise the server would live and die with the terminal of this command.
        given = {k: env[k] for k in ("ARTPIPE_HOME", "COMFY_PORT", "ARTPIPE_GPU_DEVICE") if k in env}
        given.update(REPORTING_OFF)
        return ["systemd-run", "--user", "--quiet", "--collect",
                f"--unit=artpipe-comfyui-{server['port']}-{int(time.time())}", "--property=Type=forking",
                "--property=ExitType=cgroup", f"--property=TimeoutStartSec={START_LIMIT + 15}",
                "--property=TimeoutStopSec=15s", f"--working-directory={home}",
                *(f"--setenv={k}={v}" for k, v in given.items()), *command], home

    def start(self, torch=None):
        """Start what is down, as it was. Return one line for each server that does not answer, or not with `torch`."""
        def one(server):
            env = self._env(server)
            command, home = self._command(server, env)
            try:
                done = subprocess.run(command, cwd=home, env=env, capture_output=True, text=True, timeout=START_LIMIT + 30)
                if done.returncode:
                    return f"port {server['port']}: {(done.stdout + done.stderr).strip()[-300:]}"
                with closing(HTTPConnection("127.0.0.1", server["port"], timeout=20)) as con:
                    con.request("GET", "/system_stats")
                    found = json.loads(con.getresponse().read())["system"]["pytorch_version"]
            except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
                return f"port {server['port']}: {exc}"
            if torch and found != torch:
                return f"port {server['port']}: PyTorch {found} instead of {torch}"
        began = time.monotonic()
        errors = self._each(one, self.servers)
        self.up = not errors
        self.times["starting"] = round(self.times.get("starting", 0) + time.monotonic() - began, 1)
        return errors


@contextmanager
def hold(root, **limits):
    """The window: queues held, servers stopped. Whatever happens inside, the servers start again before the queues go on."""
    servers = survey(root)
    with _signals() as shield, _cards(root, servers, **limits) as first:
        began, window, before = time.monotonic(), Window(root, servers), os.environ.get(HELD)
        _say(event="held", servers=[s["port"] for s in servers], first_card_waited=round(began - first, 1))
        os.environ[HELD] = "1"
        try:
            try:
                window.stop()
                window.times["stopped"] = round(time.monotonic() - began, 1)
                yield window
            finally:
                shield()
                errors = [] if window.up else window.start()
        finally:
            if before is None:
                os.environ.pop(HELD, None)
            else:
                os.environ[HELD] = before
            window.times["seconds"] = round(time.monotonic() - began, 1)
            _say(event="released", **window.times)
    if errors:
        raise RuntimeError("The queues go on, but a server is down. ./art comfy start. " + "; ".join(errors))

"""Helpers that stay for a while, one per card for searches and one for cutouts: the model waits in main memory and holds the card only while it computes.

A search used to start a process each time, and most of the 23 to 26 s it kept the card went into building the model. A helper takes the
questions of all processes of this user on one card, one after the other, the higher priority first. The two kinds need two processes: a search
puts small stand-ins in the place of libraries that a cutout really needs. It ends by itself ten minutes after
the last question, after two when less than 1 GB of the card is free, at once when a job waits for the card
or was refused for lack of its memory or when less than 12 GB of main memory are free, and with the first fault, so nobody works on with a
damaged state. When the next question is already at the door then, it only gives its model back: building one takes about 2 s.
It also ends in the middle of its work when whoever asked is gone.
Whoever finds no helper, one of another version, or none on this system runs the step's own worker as before."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import callers  # noqa: E402
from broker_runner import Cancelled, WorkerNotAdmitted  # noqa: E402
from worker_run import report_stall, report_timeout  # noqa: E402

IDLE_SECONDS = 600          # after the last question: loading it again takes 25 s, and between two layers of one figure there are often more than two minutes
CROWDED_SECONDS = 120       # the same on a card with less than CARD_REST_MIB free
CARD_REST_MIB = 1024        # waiting it keeps about 0.7 GB of the card
RAM_LIMIT_MIB = 12288       # of a helper in a scope of its own
FIRST_SECONDS = 3           # a new helper waits so long for its first question, however short memory is
LOOK_SECONDS = 2            # between two looks into the queue of the card
RAM_IDLE_GRACE_SECONDS = 5
RAM_REST_MIB = 12288        # below this a helper gives its memory back after its answer, and an idle one ends: a figure that waits for memory would wait for its own helper
OFF = "ARTPIPE_WARM_WORKER"
CARD = ("CUDA_VISIBLE_DEVICES", "ARTPIPE_GPU_DEVICE", "ARTPIPE_CARD_UUID")
KINDS = ("segment", "cutout")


def version() -> str:
    """Two checkouts with the same workers share a helper, others do not."""
    files = ("warm_worker.py", "callers.py", "segment.py", "cutout.py", "cutout_models.py",
             "worker_run.py", "broker.py", "broker_runner.py", "lease_ram.py")
    return hashlib.sha256(b"".join((HERE / f).read_bytes() for f in files)).hexdigest()[:16]


def address(env, kind) -> str:
    """One name per user, home, card and kind. It vanishes with its process."""
    own = [kind, os.getuid(), version(), env.get("ARTPIPE_HOME"), env.get("ARTPIPE_EXTRA_MODELS"),
           *(env.get(k) for k in CARD)]
    return "\0artpipe-warm-" + hashlib.sha256(json.dumps(own).encode()).hexdigest()[:24]


def usable(env) -> bool:
    if not sys.platform.startswith("linux") or env.get(OFF) == "0" or env.get("ARTPIPE_BROKER_HELD") == "1":
        return False
    if env.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1") or env.get("ARTPIPE_GPU_DEVICE") == "cpu":
        return False
    from broker_runner import share_gpu
    from gpu_admission import physical_sample
    card_uuid = env.get("ARTPIPE_CARD_UUID")
    sample = physical_sample(uuid=card_uuid) if card_uuid and card_uuid != os.environ.get("ARTPIPE_CARD_UUID") else physical_sample()
    return not share_gpu.get() and bool(sample)          # a shared turn belongs to the process that shares it, and without a card nothing is gained


def _mine(peer) -> bool:
    import socket
    import struct
    return struct.unpack("3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1] == os.getuid()


def _connect(name, seconds=0.0, child=None):
    import socket
    until = time.monotonic() + seconds
    while True:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(name)
            if _mine(s):
                return s
        except OSError:
            pass
        s.close()
        if time.monotonic() >= until or child is not None and child.poll():      # it ended with a fault: nobody will open
            return None
        time.sleep(.1)


def _own_scope() -> list:
    """The words before the command that give the helper a systemd scope beside the asker's. Else everything it does for others would count against
    the memory limit of whoever asked first, and end with that job."""
    tool = shutil.which("systemd-run")
    try:
        place = Path("/proc/self/cgroup").read_text().rpartition("0::")[2].strip().split("/")
    except OSError:
        return []
    if not tool or f"user@{os.getuid()}.service" not in place or not place[-1].endswith((".scope", ".service")):
        return []
    group = next((p for p in reversed(place) if p.endswith(".slice")), "")
    return [tool, "--user", "--scope", "--quiet", "--collect", *([f"--slice={group}"] if group in place[place.index(f"user@{os.getuid()}.service"):] else []),
            "-p", f"MemoryMax={RAM_LIMIT_MIB}M", "-p", "MemorySwapMax=2G", "--"]


def _nice_service(before: list, env: dict, log: Path) -> list:
    """When a low-priority caller (`nice > 0`) spawns a helper, use a transient user service with `Nice=0` so the
    card holder is not CPU-starved (a `--scope` inherits the caller's nice value)."""
    if not before or "--scope" not in before or not sys.platform.startswith("linux"):
        return before
    try:
        if os.nice(0) <= 0:
            return before
    except OSError:
        return before
    from worker_run import memory_guard

    # Transform `[tool, --user, --scope, ..., --]` into a transient service running at Nice=0.
    args = [w for w in before if w not in ("--scope", "--")]
    args.extend([
        "--service-type=exec",
        "-p", "Nice=0", *memory_guard([], limit=False),         # its limit is among the words already
        f"--working-directory={HERE}",
        "-p", f"StandardOutput=file:{log}",
        "-p", f"StandardError=file:{log}",
    ])
    for k, v in env.items():
        if isinstance(k, str) and isinstance(v, str) and "\n" not in v and "\x00" not in v and "=" not in k:
            args.append(f"--setenv={k}")
    args.append("--")
    return args


def _start(name, env, before=()):
    log = Path(env["ARTPIPE_HOME"]) / "data/artpipe/tmp" / f"warm-{name[-24:]}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd_before = _nice_service(list(before), env, log) if before else []
    with log.open("w") as out:
        return subprocess.Popen([*cmd_before, _python(), "-I", str(Path(__file__).resolve()), name[1:]], env=env, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=out, start_new_session=True, cwd=str(HERE))


def _python() -> str:
    from cutout import ml_python
    return str(ml_python())


def ask(kind: str, job: dict, env: dict, name: str):
    """The answer of the helper on this card, or None when the step has to use its own worker. A fault is raised in the words of that worker."""
    with callers.watched():                                          # an asker that is itself a worker does not wait on for nobody
        return _ask(kind, job, env, name)


def _ask(kind, job, env, name):
    if not usable(env):
        return None
    import lease_ram
    from step_measure import environment

    lease_ram.trim_host_ram()
    env = environment(dict(env))
    where = address(env, kind)
    tries = 3
    while True:                                                     # admission retries at this door; a closing door retries before a job runs
        s = _connect(where)
        if s is None:
            for before in ([own], []) if (own := _own_scope()) else ([],):
                child = _start(where, env, *before)
                if (s := _connect(where, 60, child)) is not None:
                    break
                with contextlib.suppress(OSError):
                    child.kill()
                child.wait()
            if s is None:
                return None
        sent = False
        with s, s.makefile("rw", encoding="utf-8") as line:
            try:
                raw = line.readline()
                if not raw:
                    said = {}
                elif json.loads(raw).get("version") != version():
                    return None
                else:
                    own = {k: v for k, v in env.items() if k.startswith("ARTPIPE_")}
                    line.write(json.dumps({"kind": kind, "job": job, "env": own, "priority": _priority(job, env)}) + "\n")
                    line.flush()
                    sent = True
                    said = json.loads(line.readline() or "{}")
            except (OSError, ValueError):
                said = {}
        if "stalled" in said:
            print(f"warm_worker: {said['stalled']} Falling back once to a fresh process.", file=sys.stderr, flush=True)
            return None
        if "timeout" in said:
            raise TimeoutError(said["timeout"])
        if "cancelled" in said:
            raise Cancelled(said["cancelled"])
        if "fault" in said:
            raise RuntimeError(f"{name} worker exited 1: {said['fault'][:300]}")
        if "answer" in said:
            return said["answer"]
        if said.get("busy"):
            tries = 3
            time.sleep(.5)                                           # admission is retried at the door, without occupying the helper
        elif said.get("again"):
            tries = 3                                                # the helper stepped down before running this job; ask the next one
        elif not sent and tries > 0:
            tries -= 1                                               # the door closed without a word; try again, bounded
        else:
            return None                                              # the caller may start one dedicated worker


def _priority(job, env) -> int:
    from step_measure import RUN_LEASE
    with contextlib.suppress(TypeError, ValueError, KeyError):
        return int(json.loads(env[RUN_LEASE])["priority"])
    return int(job.get("priority", 1))


class Parked:
    """A model whose weights lie in main memory between two questions. Its own copy stays there, so going back takes no time."""

    def __init__(self, model):
        self.model = model
        self.rows = [(t, t.data if t.device.type == "cpu" else t.data.to("cpu")) for t in [*model.parameters(), *model.buffers()]]

    def up(self, device):
        for t, rest in self.rows:
            t.data = rest.to(device)

    def down(self):
        for t, rest in self.rows:
            t.data = rest


def _answer(ask_):
    with contextlib.suppress(OSError):
        Path("/proc/self/clear_refs").write_text("5")                # the memory peak told with an answer is that of this question, not of an earlier large one
    os.environ.update(ask_["env"])
    for k in [k for k in os.environ if k.startswith("ARTPIPE_") and k not in ask_["env"]]:
        del os.environ[k]
    if ask_["kind"] not in KINDS:
        raise ValueError(f"unknown kind {ask_['kind']!r}, use one of {KINDS}")
    return __import__(ask_["kind"]).worker_answer(ask_["job"])


def _short() -> bool:
    from host_info import _physical_ram_mib
    free = _physical_ram_mib(available=True)
    return free is not None and free < RAM_REST_MIB


def _crowded() -> bool:
    """Little of the card is free. The waiting model lies in main memory, but its process keeps about 0.7 GB of the card."""
    from gpu_admission import physical_sample
    now = physical_sample()
    return now is not None and now["free_vram_mib"] < CARD_REST_MIB


def _wanted(since) -> bool:
    """A job waits for this card, or was refused for lack of its memory after that time."""
    from broker import short_of_vram, waiting
    home = os.environ["ARTPIPE_HOME"]
    return bool(waiting(home)) or short_of_vram(home, since)


def _give_back(kind) -> None:
    """The loaded model goes, the process with its libraries stays."""
    import ctypes
    import gc

    __import__(kind).give_back()
    gc.collect()
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL(None).malloc_trim(0)                             # else the memory stays with this process


def _gone(peer) -> bool:
    import socket
    try:
        return peer.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except BlockingIOError:
        return False
    except OSError:
        return True


def serve(name: str, answer=_answer, idle: float = IDLE_SECONDS, short=_short, crowded=_crowded, least: float = CROWDED_SECONDS, wanted=_wanted,
          give_back=_give_back, leave=callers.leave) -> int:
    """Answer until nobody asks any more. The name can be taken once, so a card never has two of a kind.
    When whoever asked is gone while their answer is made, the process ends with it. Those at the door ask the next helper."""
    import select
    import socket

    own = version()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as door:
        try:
            door.bind("\0" + name)
        except OSError:
            return 0
        door.listen(64)
        waiting, quiet, count, looked = [], time.monotonic(), 0, 0.0
        asked, since, loaded = 0.0, time.time(), None

        def leave_door(code: int) -> int:
            door.close()                                             # free the name first so nobody knocks on a dying door
            for _, _, other, other_line, _ in waiting:               # accepted before leaving, never run: let them ask the next helper
                with contextlib.suppress(OSError), other, other_line:
                    other_line.write(json.dumps({"again": True}) + "\n")
                    other_line.flush()
            waiting.clear()
            return code

        while True:
            # everybody at the door comes in before the next one is answered, so the more urgent one goes first
            while select.select([door], [], [], 0 if waiting else 1)[0]:
                peer, _ = door.accept()
                if not _mine(peer):
                    peer.close()
                    continue
                peer.settimeout(5)
                line = peer.makefile("rw", encoding="utf-8")
                try:
                    line.write(json.dumps({"version": own}) + "\n")
                    line.flush()
                    said = json.loads(line.readline() or "null")
                    peer.settimeout(None)
                except (OSError, ValueError):
                    said = None
                if said:
                    count += 1
                    waiting.append((-said["priority"], count, peer, line, said))
                else:                                                # another version, or somebody who only looked
                    with contextlib.suppress(OSError), peer:         # who has left already cannot be told, and that ends no helper
                        line.close()
            if loaded and time.monotonic() - quiet >= RAM_IDLE_GRACE_SECONDS and (home := os.environ.get("ARTPIPE_HOME")):
                from broker import waiting_for_ram

                if waiting_for_ram(home):
                    return leave_door(0)
            if not waiting:
                now = time.monotonic()
                if not count and now - quiet < FIRST_SECONDS:        # whoever started it is on the way to the door
                    continue
                if now - quiet >= idle or short():
                    return 0
                if now - asked >= LOOK_SECONDS:
                    asked, before, since = now, since, time.time()   # also what was refused while it computed
                    if wanted(before):
                        return 0
                if now - quiet >= least and now - looked >= min(least, 10):
                    looked = now
                    if crowded():
                        return 0
                continue
            waiting.sort(key=lambda w: w[:2])
            _, _, peer, line, said = waiting.pop(0)
            fault = None
            ticket = said["job"].get("ticket")
            if loaded and (short() or (not ticket and wanted(since))):
                give_back(loaded)
                loaded = None
            busy = False
            with contextlib.suppress(OSError), peer, line:
                if not _gone(peer):
                    def timed_out(message):
                        line.write(json.dumps({"timeout": message}) + "\n")
                        line.flush()

                    def stalled(message):
                        line.write(json.dumps({"stalled": message}) + "\n")
                        line.flush()

                    timeout_reporter = report_timeout.set(timed_out)
                    stall_reporter = report_stall.set(stalled)
                    try:
                        with callers.watched(lambda: _gone(peer), leave):
                            out = {"answer": answer(said)}
                    except WorkerNotAdmitted:
                        busy = True
                        out = {"busy": True}
                    except BaseException as e:                       # also a SystemExit: whoever asked must hear why
                        fault = e
                        out = {"cancelled": str(e)} if isinstance(e, Cancelled) else {"fault": f"{type(e).__name__}: {e}"}
                    finally:
                        report_stall.reset(stall_reporter)
                        report_timeout.reset(timeout_reporter)
                    if fault is not None:
                        door.close()                                 # free the name before replying so the next caller never knocks on a dying door
                    line.write(json.dumps(out) + "\n")
                    line.flush()
            if fault is not None:
                code = leave_door(1)
                import traceback
                traceback.print_exception(fault)
                return code                                          # those who still wait see the door close and ask the next helper
            if busy:
                continue                                             # a queued request did no work and did not renew the idle time
            quiet, loaded = time.monotonic(), said["kind"]


if __name__ == "__main__":
    sys.exit(serve(sys.argv[1]))

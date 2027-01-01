"""Who a worker process computes for. A lease names them, and the worker ends when one of them is gone.

A model worker is a process of its own, and the warm helper even a session of its own. When its caller is killed nobody reads the
answer any more, but the worker would keep the card until its last picture. Every process that starts one adds itself to the chain in
the environment. A thread of the worker looks at the chain, so a long call into a library does not hold it up. A run that is
detached on purpose starts without the chain."""
from contextlib import contextmanager, suppress
import json
import os
import signal
import sys
import threading
import time

from startup_env import REPORTING_OFF

ENV = "ARTPIPE_CALLERS"
LOOK_SECONDS = 1
END_SECONDS = 3         # for a worker that tidies up on SIGTERM


def _space():
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def process(pid=None, command=None):
    """The identity of a process as the queue records it. The command is the bare file name, never its arguments."""
    from broker import owner
    from render_lock import _command

    row = dict(owner(pid), command=command or _command())
    return dict(row, space=space) if (space := _space()) else row


def chain(env=None):
    """The callers of this process, the outermost first."""
    try:
        rows = json.loads((os.environ if env is None else env).get(ENV) or "[]")
    except ValueError:
        return []
    if not isinstance(rows, list) or not all(isinstance(r, dict) and type(r.get("pid")) is int and isinstance(r.get("host"), str) for r in rows):
        return []
    return rows


def environment(env):
    """The environment of a worker that computes for this process."""
    me, before = process(), chain()
    if not before or before[-1]["pid"] != me["pid"] or before[-1].get("birth") != me["birth"]:
        before = [*before, me]
    return dict(env, **REPORTING_OFF, **{ENV: json.dumps(before, separators=(",", ":"))})


def detached(env):
    return {k: v for k, v in env.items() if k != ENV} | REPORTING_OFF


def exited(caller):
    """Only a certain exit counts. A PID of another namespace says nothing here."""
    from broker import owner_exited

    space = _space()
    return (isinstance(caller, dict) and type(caller.get("pid")) is int and caller["pid"] > 0
            and isinstance(caller.get("host"), str) and bool(caller.get("birth"))
            and caller.get("space") == space and (space is not None or not sys.platform.startswith("linux"))
            and owner_exited(caller))


def gone():
    return any(exited(caller) for caller in chain())


def leave():
    """End this process also while another of its threads computes. The system gives back its lock and the card's memory."""
    with suppress(OSError, ValueError):         # its output is often a pipe to the very caller that is gone
        print("The caller of this worker is gone, so it ends.", file=sys.stderr, flush=True)
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(END_SECONDS)
    os._exit(143)


@contextmanager
def watched(lost=None, leave=leave):
    """Look every second whether somebody still waits for the result."""
    if lost is None:
        if not chain():
            yield
            return
        lost = gone
    stopped = threading.Event()

    def look():
        while not stopped.wait(LOOK_SECONDS):
            if lost() and not stopped.is_set():
                leave()
                return

    thread = threading.Thread(target=look, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()

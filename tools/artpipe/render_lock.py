"""Cross-platform blocking file lock shared by ComfyUI renders and Qwen voice."""

import contextlib
from functools import lru_cache
import json
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

from paths import runtime_home

LOCK_PATH = runtime_home / "data/artpipe/render.lock"

def _acquire_posix(fh, blocking, shared=False):
    import fcntl

    mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    fcntl.flock(fh.fileno(), mode | (0 if blocking else fcntl.LOCK_NB))


def _release_posix(fh):
    import fcntl

    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


@lru_cache(maxsize=2)
def _windows_lock_function(name):
    import ctypes
    from ctypes import wintypes

    func = getattr(ctypes.WinDLL("kernel32", use_last_error=True), name)
    func.argtypes = [wintypes.HANDLE, *([wintypes.DWORD] * 4)]
    func.restype = wintypes.BOOL
    return func


def _windows_byte_lock(fh, *, lock):
    import ctypes
    import msvcrt

    handle = msvcrt.get_osfhandle(fh.fileno())
    function = _windows_lock_function("LockFile" if lock else "UnlockFile")
    if not function(handle, 0, 0, 1, 0):
        raise ctypes.WinError(ctypes.get_last_error())


def _acquire_windows(fh, poll_interval, sleep_fn, blocking):
    while True:
        try:
            _windows_byte_lock(fh, lock=True)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) != 33:  # ERROR_LOCK_VIOLATION
                raise
            if not blocking:
                raise BlockingIOError("File lock in use") from exc
            sleep_fn(poll_interval)


def _release_windows(fh):
    _windows_byte_lock(fh, lock=False)


def _is_windows():
    return os.name == "nt"


def _command():
    # Job arguments can include private briefs. Record only the command name.
    name = Path(sys.argv[0]).name if sys.argv else ""
    if name in ("main.py", "art.py", "art") and len(sys.argv) > 1:
        verb = sys.argv[1]
        if verb.isascii() and verb.isalpha() and len(verb) <= 24:
            name = "art " + verb
            if verb in ("comfy", "queue") and len(sys.argv) > 2:
                action = sys.argv[2]
                if action.isascii() and action.isalpha() and len(action) <= 24:
                    name += " " + action
    return name[:64] or "python"


@contextlib.contextmanager
def _owner_record(path):
    # Never replace the locked inode. Failure to write diagnostics must not
    # prevent work or stop the original lock from being released.
    owner = path.with_suffix(".lock.owner.json")
    tmp = None
    try:
        with contextlib.suppress(OSError):
            with tempfile.NamedTemporaryFile("w", dir=owner.parent, delete=False) as f:
                tmp = Path(f.name)
                json.dump(dict(pid=os.getpid(), command=_command(), since=time.monotonic()), f)
            tmp.replace(owner)
            tmp = None
        yield
    finally:
        for p in (tmp, owner):
            if p:
                with contextlib.suppress(OSError):
                    p.unlink()


def _recycled(process):
    """The PID now belongs to a later process than the one that took the lease (Linux; elsewhere unknown)."""
    try:
        born = Path(f"/proc/{int(process['pid'])}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except OSError:
        return False
    return bool(process.get("birth")) and born != process["birth"]


def _leased(path):
    """The one job that holds the card alone, from the queue. Workers in other environments ask, so no imports from here."""
    import sqlite3
    db = path.with_name("broker.sqlite3")
    if not db.is_file():
        return None
    now = time.time()
    with contextlib.closing(sqlite3.connect(db.absolute().as_uri() + "?mode=ro", uri=True, timeout=1)) as con:
        # Count expired leases and prompts still waited for too: beside one of those, no job has the card alone.
        rows = con.execute("SELECT state,deadline,process,claimed,usage FROM jobs "
                           "WHERE state IN ('leased','running','waiting')").fetchall()
    if len(rows) != 1:
        return None
    state, deadline, process, claimed, usage = rows[0]
    process, usage = json.loads(process), json.loads(usage or "{}")
    if (state == "waiting" or deadline is None or deadline <= now or usage.get("shared_gpu")
            or process["host"] != socket.gethostname() or _recycled(process)):
        return None
    return dict(held=True, pid=int(process["pid"]), command="queue job", held_s=max(0, int(now - claimed)))


def holder(path=None):
    """Snapshot only. Never wait for a renderer or run broker recovery."""
    path = Path(path or LOCK_PATH)
    if path.parts[-3:] == ("data", "artpipe", "render.lock"):
        import gpu_cards
        path = gpu_cards.folder(path.absolute().parents[2]) / "render.lock"
    if not path.is_file():
        return None
    try:
        with file_lock(path, blocking=False, track=False):
            return None  # Ignore stale records left by killed processes.
    except BlockingIOError:
        pass
    except OSError:
        return {"held": None}
    try:
        row = json.loads(path.with_suffix(".lock.owner.json").read_text())
        seconds = max(0, int(time.monotonic() - row["since"]))
        return dict(held=True, pid=int(row["pid"]), command=str(row["command"])[:64], held_s=seconds)
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
    # The record is only a note. A damaged disk can make it unreadable while the queue still knows the job.
    try:
        return _leased(path) or {"held": True}  # An older client, or a handoff in progress.
    except Exception:  # noqa: BLE001 - diagnostics only, a busy or older database is no error
        return {"held": True}


@contextlib.contextmanager
def file_lock(path, *, poll_interval=0.05, blocking=True, track=True, shared=False):
    """The shared OS primitive. The broker uses it before consulting SQLite."""
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")
    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    is_windows = _is_windows()
    if shared and is_windows:
        raise BlockingIOError("Shared GPU locks require POSIX flock")
    with lock_path.open("a+b") as fh:
        locked = False
        try:
            if is_windows:
                _acquire_windows(fh, poll_interval, time.sleep, blocking)
            else:
                _acquire_posix(fh, blocking, shared)
            locked = True
            if track and not shared and lock_path.name == "render.lock":
                with _owner_record(lock_path):
                    yield lock_path
            else:
                yield lock_path
        finally:
            if locked:
                if is_windows:
                    _release_windows(fh)
                else:
                    _release_posix(fh)


@contextlib.contextmanager
def idle_render_lock(path):
    """Fail-fast guard for idle server shutdown."""
    import gpu_cards
    home = path.absolute().parents[2]
    with file_lock(gpu_cards.folder(home) / "render.lock", blocking=False) as locked:
        if (locked.parent / "broker.sqlite3").is_file():
            from broker import Broker
            if not Broker(home).recover_locked():
                raise BlockingIOError("GPU prompt still active")
        yield locked


@contextlib.contextmanager
def render_lock(path=None, *, poll_interval=0.05, blocking=True, comfy_maintenance=False, warm_weights=(), vram_mib=None,
                starts_short=False):
    """Take a GPU ticket for the render lock, or an OS lock for other paths. With `vram_mib` the ticket waits until so much is free,
    with `starts_short` only for a while (see broker_runner)."""
    path = Path(path or LOCK_PATH)
    if path.parts[-3:] != ("data", "artpipe", "render.lock"):
        with file_lock(path, poll_interval=poll_interval, blocking=blocking) as locked:
            yield locked
        return
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")
    from broker import CALLER_PRIORITY
    from broker_runner import gpu
    job = {"kind": "direct", "step": _command(), "transient": True}
    if vram_mib:
        job["resources"] = {"vram_mib": vram_mib, "estimated": True}
        if starts_short:
            job["starts_short"] = True
    if comfy_maintenance:
        job["comfy_maintenance"] = "offline_install"
    priority = int(os.environ.get("ARTPIPE_GPU_PRIORITY") or CALLER_PRIORITY)
    with gpu(job, priority, None, home=path.absolute().parents[2], blocking=blocking,
             poll_interval=poll_interval, warm_weights=warm_weights) as (_lease, heartbeat, _cancelled, _result):
        heartbeat({})
        yield path

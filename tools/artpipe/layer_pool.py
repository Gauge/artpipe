"""Bounded parallel CPU worker pool for independent per-draft work.

Runs persistent child Python processes over binary stdin/stdout pipes so workers:
- never fork after OpenCV/NumPy/PyTorch threads exist,
- never re-execute an unguarded `__main__` script,
- start with single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`), and
- exit cleanly at EOF if the parent exits or is killed.
"""
from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import importlib
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import threading

_LOCK = threading.Lock()
_WORKERS: list[_Worker] = []
_ACTIVE_CALLS = 0
_RELEASE_WHEN_IDLE = False
_IN_WORKER = os.environ.get("ARTPIPE_CPU_POOL_WORKER") == "1"
_MAX_DEFAULT = 4
_HDR = struct.Struct("<Q")
MIN_PIXELS = 200_000
MIN_FREE_BYTES = 6 * 1024 ** 3


def _available_memory_bytes() -> int | None:
    """Available main memory in bytes (`MemAvailable` on Linux), or None if unreadable."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (OSError, ValueError, AttributeError):
        pass
    return None


def unpatched(*pairs) -> bool:
    """True when none of the given `(module, attr_name)` targets have been monkey-patched or mocked."""
    for mod, name in pairs:
        fn = getattr(mod, name, None)
        if fn is None or getattr(fn, "__module__", None) != mod.__name__:
            return False
    return True


def worker_limit(count: int) -> int:
    """How many worker processes to use for `count` independent tasks (at most 4, and 1 if <6 GB RAM is free)."""
    if count <= 1 or _IN_WORKER:
        return 1
    free = _available_memory_bytes()
    if free is not None and free < MIN_FREE_BYTES:
        return 1
    raw = os.environ.get("ARTPIPE_CPU_WORKERS", "").strip()
    if raw:
        try:
            cap = max(1, min(_MAX_DEFAULT, int(raw)))
        except ValueError:
            cap = 1
    else:
        cpus = os.cpu_count() or 1
        cap = 1 if cpus <= 2 else min(_MAX_DEFAULT, max(2, cpus // 2))
    return min(count, cap)


def _send(stream, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(_HDR.pack(len(data)))
    stream.write(data)
    stream.flush()


def _recv(stream):
    head = stream.read(_HDR.size)
    if not head:
        raise EOFError
    if len(head) < _HDR.size:
        raise EOFError("short header")
    (size,) = _HDR.unpack(head)
    buf = bytearray(size)
    view = memoryview(buf)
    got = 0
    while got < size:
        n = stream.readinto(view[got:])
        if not n:
            raise EOFError("short payload")
        got += n
    return pickle.loads(buf)


class _Worker:
    def __init__(self, tools_dir: str):
        from startup_env import REPORTING_OFF
        env = dict(os.environ, **REPORTING_OFF)
        env["ARTPIPE_CPU_POOL_WORKER"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = tools_dir if not prev else f"{tools_dir}{os.pathsep}{prev}"
        self.proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        self.lock = threading.Lock()

    def call(self, mod_name: str, fn_name: str, arg):
        with self.lock:
            _send(self.proc.stdin, (mod_name, fn_name, arg))
            ok, payload = _recv(self.proc.stdout)
        if not ok:
            raise payload
        return payload

    def close_stdin(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass

    def close(self) -> None:
        self.close_stdin()
        try:
            if self.proc.stdout:
                self.proc.stdout.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()
            try:
                self.proc.wait(timeout=1)
            except Exception:
                pass


def active_count() -> int:
    """Number of live persistent CPU worker processes currently held by this process."""
    with _LOCK:
        return sum(1 for w in _WORKERS if w.proc.poll() is None)


def release() -> None:
    """Give back all idle CPU worker processes so waiting runs do not hold main memory.

    If a `map_ordered` call is currently active on another thread, defer release until it ends."""
    global _RELEASE_WHEN_IDLE
    with _LOCK:
        if _ACTIVE_CALLS > 0:
            _RELEASE_WHEN_IDLE = True
            return
        _RELEASE_WHEN_IDLE = False
        workers = list(_WORKERS)
        _WORKERS.clear()
    for w in workers:
        w.close_stdin()
    for w in workers:
        w.close()


def _shutdown() -> None:
    with _LOCK:
        workers = list(_WORKERS)
        _WORKERS.clear()
    for w in workers:
        w.close_stdin()
    for w in workers:
        w.close()


atexit.register(_shutdown)


def _ensure_workers(need: int) -> list[_Worker]:
    tools_dir = str(Path(__file__).resolve().parent)
    with _LOCK:
        alive = [w for w in _WORKERS if w.proc.poll() is None]
        for w in _WORKERS:
            if w not in alive:
                w.close()
        _WORKERS[:] = alive
        while len(_WORKERS) < need:
            _WORKERS.append(_Worker(tools_dir))
        return list(_WORKERS[:need])


def map_ordered(fn, items):
    """Apply top-level function `fn` to each item in `items`, preserving exact order."""
    global _ACTIVE_CALLS, _RELEASE_WHEN_IDLE
    seq = list(items)
    n = worker_limit(len(seq))
    if n <= 1:
        return [fn(item) for item in seq]
    mod_name, fn_name = fn.__module__, fn.__name__
    with _LOCK:
        _ACTIVE_CALLS += 1
    try:
        workers = _ensure_workers(n)
        results = [None] * len(seq)
        next_idx = 0
        idx_lock = threading.Lock()
        first_err: list[BaseException] = []

        def run_worker(worker: _Worker) -> None:
            nonlocal next_idx
            while True:
                with idx_lock:
                    if first_err or next_idx >= len(seq):
                        return
                    i = next_idx
                    next_idx += 1
                try:
                    results[i] = worker.call(mod_name, fn_name, seq[i])
                except BaseException as exc:
                    with idx_lock:
                        if not first_err:
                            first_err.append(exc)
                    return

        with ThreadPoolExecutor(max_workers=len(workers)) as ex:
            list(ex.map(run_worker, workers))
        if first_err:
            raise first_err[0]
        return results
    finally:
        should_release = False
        with _LOCK:
            _ACTIVE_CALLS -= 1
            if _ACTIVE_CALLS == 0 and _RELEASE_WHEN_IDLE:
                should_release = True
        if should_release:
            release()


def _worker_main() -> None:
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from startup_env import disable_reporting
    disable_reporting()

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    # Redirect any stray prints inside worker functions to stderr so the binary stdout pipe stays clean.
    sys.stdout = sys.stderr
    cache: dict[tuple[str, str], object] = {}
    while True:
        try:
            mod_name, fn_name, arg = _recv(stdin)
        except EOFError:
            break
        try:
            key = (mod_name, fn_name)
            fn = cache.get(key)
            if fn is None:
                fn = getattr(importlib.import_module(mod_name), fn_name)
                cache[key] = fn
            res = fn(arg)
            _send(stdout, (True, res))
            del arg, res
        except BaseException as exc:
            _send(stdout, (False, exc))
            del arg


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker_main()

"""Run an isolated neural worker process and say why it failed.

The cutout and segment blocks run each model in a `python -I` worker. When one dies (a missing wheel or weight, a CUDA
error) the parent used to see only `CalledProcessError: ... returned non-zero exit status 1`, so a bench row or a job error
could not tell a missing file from a real fault. `run` forwards worker diagnostics to stderr and puts the last
error line in the exception, leaving the caller's stdout for the CLI result.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
import subprocess
import sys
import threading
import time

import callers


TIMEOUT_EXIT = 124
GPU_IDLE_PCT = 5
report_timeout = ContextVar("report_worker_timeout", default=None)
report_stall = ContextVar("report_worker_stall", default=None)
progress = ContextVar("worker_progress", default=lambda: None)
_gpu_phase = ContextVar("worker_gpu_phase", default=None)


def gpu_busy() -> bool | None:
    """Card-wide activity. Missing telemetry cannot establish that the card is idle."""
    try:
        import gpu_admission
        sample = gpu_admission.physical_sample()
        value = (sample or {}).get("utilization_pct")
        return value > GPU_IDLE_PCT if value is not None else None
    except Exception:  # noqa: BLE001
        return None


@contextmanager
def gpu_work():
    """A retry is permitted only inside the inference call, after load and before writes."""
    phase = _gpu_phase.get()
    if phase is not None:
        phase.set()
        progress.get()()
    try:
        yield
    finally:
        if phase is not None:
            phase.clear()
            progress.get()()


@contextmanager
def deadline(seconds, name, *, active=None, check_interval=None, exit_fn=os._exit):
    """End a dedicated worker when nothing in it gets done for `seconds`, even if native work never unwinds its lease.
    The work calls `progress.get()()` for each piece it finishes, so a long batch is not cut off.
    Only an admitted warm inference on an observably idle card can be retried.
    Card-wide activity can defer a timeout, but other jobs cannot keep it alive indefinitely."""
    report = report_stall.get() if active is not None else None
    fallback_report = report_timeout.get()
    finished = threading.Event()
    phase = threading.Event()
    last = [time.monotonic()]
    busy_at = [last[0]]
    step = check_interval if check_interval is not None else (min(10.0, max(0.05, seconds / 4.0)) if active is not None else None)

    def watch():
        handback = False
        while True:
            left = last[0] + seconds - time.monotonic()
            if left <= 0:
                busy = active() if active is not None and phase.is_set() else None
                handback = (report is not None and phase.is_set() and busy is False
                            and time.monotonic() - max(last[0], busy_at[0]) >= seconds)
                if phase.is_set() and busy is not None and not handback and time.monotonic() - last[0] < 2 * seconds:
                    if busy:
                        busy_at[0] = time.monotonic()
                    if finished.wait(step):
                        return
                    continue
                break
            wait = min(left, step) if step is not None else left
            if finished.wait(wait):
                return
            if active is not None and phase.is_set() and active():
                busy_at[0] = time.monotonic()
        if finished.is_set():
            return
        if handback:
            message = f"{name} worker made no progress and left the GPU idle for {seconds} s and was stopped."
        else:
            message = f"{name} worker exceeded its {seconds} s time limit without progress and was stopped."
        try:
            print(message, file=sys.stderr, flush=True)
            if handback:
                report(message)
            elif fallback_report is not None:
                fallback_report(message)
        finally:
            exit_fn(TIMEOUT_EXIT)

    watchdog = threading.Thread(target=watch, daemon=True)
    watchdog.start()
    beat = progress.set(lambda: last.__setitem__(0, time.monotonic()))
    stage = _gpu_phase.set(phase if active is not None else None)
    try:
        yield
    finally:
        _gpu_phase.reset(stage)
        progress.reset(beat)
        finished.set()
        watchdog.join()


def memory_guard(place: list[str], *, limit=True) -> list[str]:
    """The caller's own memory limit and its place in the order in which the system ends processes, for a service of its
    own: outside the caller's scope a worker would have neither."""
    from pathlib import Path

    out = []
    if limit:
        try:
            most = Path("/sys/fs/cgroup", *place, "memory.max").read_text().strip()
        except OSError:
            most = "max"
        if most.isdigit():
            out += ["-p", f"MemoryMax={most}", "-p", "MemorySwapMax=2G"]
    try:
        first = int(Path("/proc/self/oom_score_adj").read_text())
    except (OSError, ValueError):
        first = 0
    return [*out, "-p", f"OOMScoreAdjust={first}"] if first > 0 else out


def _nice_zero_prefix(cmd: list[str], env: dict) -> list[str] | None:
    """When a low-priority caller (`nice > 0`) launches a dedicated GPU worker, restore `Nice=0` via a transient user
    service so CPU dispatch does not stall the card."""
    import shutil
    from pathlib import Path

    if not sys.platform.startswith("linux"):
        return None
    try:
        if os.nice(0) <= 0:
            return None
    except OSError:
        return None
    tool = shutil.which("systemd-run")
    if not tool:
        return None
    try:
        place = Path("/proc/self/cgroup").read_text().rpartition("0::")[2].strip().split("/")
    except OSError:
        return None
    if not os.environ.get("XDG_RUNTIME_DIR") and not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        return None                 # the user's service manager cannot be reached from here
    if f"user@{os.getuid()}.service" not in place or not place[-1].endswith((".scope", ".service")):
        return None
    group = next((p for p in reversed(place) if p.endswith(".slice")), "")
    prefix = [tool, "--user", "--quiet", "--collect", "--wait", "--pipe", "-p", "Nice=0", "-p", "OOMPolicy=continue", *memory_guard(place),
              f"--working-directory={os.getcwd()}"]
    if group and group in place[place.index(f"user@{os.getuid()}.service"):]:
        prefix.append(f"--slice={group}")
    for k, v in env.items():
        if isinstance(k, str) and isinstance(v, str) and "\n" not in v and "\x00" not in v and "=" not in k:
            prefix.append(f"--setenv={k}")
    prefix.append("--")
    return prefix


def run(cmd: list[str], env: dict, name: str, *, quiet_errors=False) -> None:
    from broker_runner import Cancelled, SHARE_ENV, share_gpu
    import lease_ram
    from step_measure import environment

    lease_ram.trim_host_ram()
    env = dict(env)
    env.pop(SHARE_ENV, None)
    if share_gpu.get():
        env[SHARE_ENV] = "1"
    run_env = environment(env)
    full_cmd = cmd
    if prefix := _nice_zero_prefix(cmd, run_env):
        # The service manager answers 255 for every signal; the shell says which one ended the worker. `$` is written twice
        # because the service manager fills in names after it.
        full_cmd = [*prefix, *(w.replace("$", "$$") for w in ("/bin/sh", "-c", '"$@"; exit $?', "worker", *cmd))]
        # The start itself needs the way to the service manager. The worker gets only what `--setenv` names.
        run_env = {**{k: os.environ[k] for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if k in os.environ}, **run_env}
    with callers.watched():         # a worker's own worker: ends both when the first caller is gone
        proc = subprocess.run(full_cmd, env=run_env, capture_output=True, text=True, errors="replace")
    show = not (quiet_errors and proc.returncode)
    if proc.stdout and show:
        sys.stderr.write(proc.stdout)
    if proc.stderr and show:
        sys.stderr.write(proc.stderr)
    if proc.returncode:
        lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
        if proc.returncode == TIMEOUT_EXIT:
            raise TimeoutError(lines[-1] if lines else f"{name} worker exceeded its time limit")
        if proc.returncode in (-9, 137):      # ended from outside: its last line says nothing of why
            raise RuntimeError(f"{name} worker was ended from outside, most likely because the main memory was full. Finished steps are kept. "
                               "Wait until other work has ended or close other programs, then start the same command again")
        if lines and lines[-1].startswith(f"{Cancelled.__module__}.{Cancelled.__name__}:"):       # the type does not cross processes
            raise Cancelled(lines[-1].partition(": ")[2])
        raise RuntimeError(f"{name} worker exited {proc.returncode}: " + (lines[-1][:300] if lines else "no message"))

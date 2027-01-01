"""Own one external command and its descendants while holding a CPU-lane ticket."""

import argparse
from contextlib import suppress
import ctypes
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import broker
import broker_runner
import callers
import paths


def whole_tree():
    """Have the kernel reparent orphaned descendants to this supervisor."""
    if sys.platform != "linux":
        raise ValueError("room needs a Linux process supervisor")
    lib = ctypes.CDLL(None, use_errno=True)
    if lib.prctl(36, 1, 0, 0, 0):  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "could not supervise descendant processes")


def work(command, tool, size, ram):
    executable = str(Path(shutil.which(command[0]) or command[0]).resolve())
    name = Path(command[0]).name
    entry = None
    python = bool(re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", name))
    if python:
        args = iter(command[1:])
        for option in args:
            if option == "-m":
                entry = "-m " + next(args, "")
                break
            if option == "-c":
                break
            if not option.startswith("-"):
                entry = str(Path(option).resolve())
                break
    elif "--python" in command:
        index = command.index("--python") + 1
        if index < len(command):
            entry = str(Path(command[index]).resolve())
    label = tool or (Path(entry).name if entry else name)
    threads = [os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")]
    identity = [executable, entry, tool, threads]
    return {"kind": "room", "name": label, "model": "room:" + label,
            "cpu_work": [identity, size], "cpu_sized": size is not None and bool(tool or entry or not python),
            "resources": {"ram_mib": ram}}


class Interrupt:
    def __init__(self):
        self.number = None
        self.since = None
        self.said = None

    def request(self, number=signal.SIGTERM, _frame=None):
        if self.number is None:
            self.since = time.monotonic()
        self.number = number

    def waiting(self, queue, ticket):
        if self.number:
            raise InterruptedError
        row = queue.status(ticket)
        usage = row.get("usage") or {}
        category = usage.get("blocked_reason") or "queued"
        if self.said != category:
            reason = usage.get("reason") or "waiting for a CPU memory ticket"
            label = row["job"]["name"]
            print(f"room: {label}: {' '.join(reason.split())}", file=sys.stderr, flush=True)
            self.said = category


class ProgramFailed(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(f"program exited with status {code}")


def reap_adopted():
    """Return whether adopted descendants still live, after the main child exits."""
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return False
        if not pid:
            return True


def supervise(command, control):
    import psutil

    whole_tree()
    stop = Interrupt()
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, stop.request)
    if os.read(control, 1) != b"+":
        return 0
    os.set_blocking(control, False)
    root = psutil.Process()
    with subprocess.Popen(command) as child:
        sent = set()
        while True:
            code = child.poll()
            if code is not None and not reap_adopted():
                return 128 + stop.number if stop.number else code if code >= 0 else 128 - code
            with suppress(BlockingIOError):
                if os.read(control, 1) == b"" and not stop.number:
                    stop.request()
            if stop.number:
                number = signal.SIGKILL if time.monotonic() - stop.since >= broker.ORPHAN_SECONDS else stop.number
                for descendant in root.children(recursive=True):
                    if (descendant, number) not in sent:
                        sent.add((descendant, number))
                        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                            descendant.send_signal(number)
            time.sleep(.05)


def guarded(command, env, stop, heartbeat, cancelled):
    """The guardian cannot start work until its process identity is committed."""
    reader, writer = os.pipe()
    try:
        with subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(reader), *command],
                              env=env, pass_fds=(reader,)) as guardian:
            os.close(reader)
            reader = None
            try:
                heartbeat({"room_guardian": broker.owner(guardian.pid)})
                if stop.number or cancelled.is_set():
                    raise InterruptedError
                os.write(writer, b"+")
                sent = None
                while guardian.poll() is None:
                    if cancelled.is_set() and not stop.number:
                        stop.request()
                    if stop.number and sent != stop.number:
                        with suppress(ProcessLookupError):
                            guardian.send_signal(stop.number)
                        sent = stop.number
                    time.sleep(.05)
                return 128 + stop.number if stop.number else guardian.returncode if guardian.returncode >= 0 else 128 - guardian.returncode
            finally:
                os.close(writer)
                writer = None
    finally:
        for descriptor in (reader, writer):
            if descriptor is not None:
                os.close(descriptor)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="room", description="Wait for a shared main-memory ticket, then run a command.")
    parser.add_argument("--ram-mib", type=int, metavar="MIB", help="estimated peak of a new workload")
    parser.add_argument("--size", help="workload size for reuse of comparable readings")
    parser.add_argument("--tool", help="stable tool name when the command entrypoint is ambiguous")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.ram_mib is not None and args.ram_mib < 1:
        parser.error("supply a command and, if set, a positive RAM estimate")
    if any(value is not None and not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", value) for value in (args.tool, args.size)):
        parser.error("tool and size must be short labels using letters, digits, dots, hyphens or underscores")
    stop = Interrupt()
    handlers = {number: signal.signal(number, stop.request) for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        whole_tree()
        if broker_runner.inside_room(paths.runtime_home):
            raise ValueError("this command already has a room memory ticket")
        job = work(command, args.tool, args.size, args.ram_mib)
        with broker_runner.cpu(job, broker.CALLER_PRIORITY, waiting=stop.waiting, caller_exit=stop.request) as (lease, heartbeat, cancelled, result):
            if stop.number:
                raise InterruptedError
            env = dict(callers.environment(os.environ), **{broker_runner.CPU_ROOM: lease["id"]})
            code = guarded(command, env, stop, heartbeat, cancelled)
            result["program_exit"] = code
            if code:
                raise ProgramFailed(code)
        return code
    except ProgramFailed as error:
        return error.code
    except InterruptedError:
        return 128 + (stop.number or signal.SIGINT)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"room: {error}", file=sys.stderr)
        return 127 if isinstance(error, FileNotFoundError) else 1
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)


if __name__ == "__main__":
    control = int(sys.argv[1])
    try:
        sys.exit(supervise(sys.argv[2:], control))
    finally:
        os.close(control)

"""Start a run in its own session and answer as soon as it has a manifest.

The child is the ordinary foreground command. Its first progress event already names the manifest and the next command, so this only
waits for that line, at most START_SECONDS: a busy disk can hold the start longer than a caller's command may last. The
output goes to `runner.log` beside the manifest. A child that ends first (a refused job) answers for itself.
"""
import contextlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

import callers

MARK = "ARTPIPE_DETACHED"
POLL_SECONDS = 0.1
START_SECONDS = 60


def requested(args):
    """--detach, except in the child that carries out the run"""
    return bool(os.environ.pop(MARK, None) is None and getattr(args, "detach", False))


def rows(log):
    yield from json_rows(log.read_text(encoding="utf-8", errors="replace"))


def json_rows(text):
    for line in text.splitlines():
        with contextlib.suppress(ValueError):
            if isinstance(row := json.loads(line), dict):
                yield row


def startup_command(log):
    return shlex.join(["./art", "status", str(log), "--startup"])


def startup_status(folder, log):
    from paths import contained
    from runs import status_command

    path = contained(folder, log)
    if path.parent != folder or not re.fullmatch(r"\.starting-[A-Za-z0-9_]+\.log", path.name) or not path.is_file():
        raise ValueError("Use the startup log path returned by ./art run --detach")
    with path.open("rb") as stream:
        head = stream.read(65536)
        if stream.seek(0, os.SEEK_END) > len(head):
            stream.seek(-16384, os.SEEK_END)
            head += b"\n" + stream.read()
    text = head.decode("utf-8", errors="replace")
    found = list(json_rows(text))
    if found and found[-1].get("ok") is False:
        last = found[-1]
        if last.get("action") or last.get("manifest"):
            return last
        return {**last, "next": last.get("next") or last.get("fix_cmd") or "./art run --help"}
    if begun := next((row for row in reversed(found) if isinstance(row.get("manifest"), str)), None):
        return {"ok": True, "state": "started", "manifest": begun["manifest"],
                "next": status_command(begun["manifest"], wait="ok" not in begun)}
    return {"ok": True, "state": "starting", "log": str(path), "log_tail": text[-500:],
            "next": startup_command(path)}


def _new_log(folder):
    if os.name != "nt":
        fd, name = tempfile.mkstemp(prefix=".starting-", suffix=".log", dir=folder)
        return os.fdopen(fd, "wb"), Path(name)

    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    log = folder / f".starting-{uuid4().hex}.log"
    # GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_DELETE, CREATE_NEW, FILE_ATTRIBUTE_NORMAL.
    # The child inherits this handle. Delete sharing lets the parent rename the file as soon as the run exists.
    handle = create(str(log.resolve()), 0x40000000, 0x5, None, 1, 0x80, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY)
    except OSError:
        close(handle)
        log.unlink(missing_ok=True)
        raise
    return os.fdopen(fd, "wb"), log


def start(command, folder, *, cwd, stdin=None, patience=START_SECONDS):
    """(first manifest event or None, last JSON line or None, exit code or None)"""
    folder.mkdir(parents=True, exist_ok=True)
    stream, log = _new_log(folder)
    own = ({"start_new_session": True} if os.name == "posix" else
           {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS})
    try:
        with stream:
            child = subprocess.Popen(command, cwd=cwd, env={**callers.detached(os.environ), MARK: "1"}, stdout=stream, stderr=stream,
                                     stdin=subprocess.DEVNULL if stdin is None else subprocess.PIPE, **own)
    except OSError:
        log.unlink(missing_ok=True)
        raise
    if stdin is not None:
        with contextlib.suppress(BrokenPipeError), child.stdin:
            child.stdin.write(stdin.encode("utf-8"))
    until = time.monotonic() + patience
    while True:
        code = child.poll()     # before reading, so that the last lines of an ended child are seen
        found = list(rows(log))
        begun = next((row for row in found if "manifest" in row and "next" in row and "ok" not in row), None)
        if begun or code is not None:
            break
        if time.monotonic() > until:
            return None, {"ok": True, "detached": True, "state": "starting", "log": str(log), "pid": child.pid,
                          "next": startup_command(log),
                          "note": "The run is still starting. Follow next to find its manifest or startup error."}, None
        time.sleep(POLL_SECONDS)
    if begun:
        try:
            log.replace(folder / Path(begun["manifest"]).parent.name / "runner.log")
        except OSError:
            begun = {**begun, "log": str(log)}
        return begun, found[-1], code
    text = log.read_text(encoding="utf-8", errors="replace").strip()
    log.unlink(missing_ok=True)
    last = found[-1] if found and "ok" in found[-1] else {
        "ok": False, "code": "runner_failed", "error": f"The run ended with exit code {code} before it had a manifest: {text[-600:]}"}
    return None, last, code


def reply(args, folder, *, cwd, state):
    from runs import status_command

    text = sys.stdin.read() if "-" in (getattr(args, "file", None), getattr(args, "settings", None)) else None
    begun, last, _ = start([sys.executable, "-B", "-s", *sys.argv], folder, cwd=cwd, stdin=text)
    if begun is None:
        if last.get("state") == "starting":
            return {**last, "next": startup_command(last["log"])}
        if last.get("code") == "runner_failed":
            file = getattr(args, "file", None)
            return {**last, "next": shlex.join(["./art", "doctor", "--job", file]) if file and file != "-" else "./art run --help"}
        return last
    now = state(begun["manifest"])
    run_id = Path(begun["manifest"]).parent.name
    return {"ok": now["ok"], "detached": True, "manifest": begun["manifest"], "state": now["state"],
            **({"error": now["error"]} if now.get("error") else {}),
            **({"log": begun["log"]} if "log" in begun else {}),
            "next": now.get("next") or status_command(begun["manifest"], wait=now["state"] in ("queued", "running", "waiting")),
            "cancel": shlex.join(["./art", "cancel", run_id])}

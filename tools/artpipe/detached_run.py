"""Start a run in its own session and answer as soon as it has a manifest.

The child is the ordinary foreground command. Its first progress event already names the manifest and the next command, so this only
waits for that line, at most START_SECONDS: a busy disk can hold the start longer than a caller's command may last. The
output goes to `runner.log` beside the manifest. A child that ends first (a refused job) answers for itself.
"""
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import callers

MARK = "ARTPIPE_DETACHED"
POLL_SECONDS = 0.1
START_SECONDS = 60


def requested(args):
    """--detach, except in the child that carries out the run"""
    return bool(os.environ.pop(MARK, None) is None and getattr(args, "detach", False))


def rows(log):
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        with contextlib.suppress(ValueError):
            if isinstance(row := json.loads(line), dict):
                yield row


def start(command, folder, *, cwd, stdin=None, patience=START_SECONDS):
    """(first manifest event or None, last JSON line or None, exit code or None)"""
    folder.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".starting-", suffix=".log", dir=folder)
    log = Path(name)
    own = ({"start_new_session": True} if os.name == "posix" else
           {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS})
    with os.fdopen(fd, "wb") as stream:
        child = subprocess.Popen(command, cwd=cwd, env={**callers.detached(os.environ), MARK: "1"}, stdout=stream, stderr=stream,
                                 stdin=subprocess.DEVNULL if stdin is None else subprocess.PIPE, **own)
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
                          "note": "The run is still starting. Do not start it again. The log names its manifest soon, or says why it was refused."}, None
        time.sleep(POLL_SECONDS)
    if begun:
        with contextlib.suppress(OSError):      # Windows keeps an open log where it is
            log.replace(folder / Path(begun["manifest"]).parent.name / "runner.log")
        return begun, found[-1], code
    text = log.read_text(encoding="utf-8", errors="replace").strip()
    log.unlink(missing_ok=True)
    last = found[-1] if found and "ok" in found[-1] else {
        "ok": False, "code": "runner_failed", "error": f"The run ended with exit code {code} before it had a manifest: {text[-600:]}"}
    return None, last, code


def reply(args, folder, *, cwd, state):
    text = sys.stdin.read() if "-" in (getattr(args, "file", None), getattr(args, "settings", None)) else None
    begun, last, _ = start([sys.executable, "-B", "-s", *sys.argv], folder, cwd=cwd, stdin=text)
    if begun is None:
        return last
    now = state(begun["manifest"])
    run_id = Path(begun["manifest"]).parent.name
    return {"ok": now["ok"], "detached": True, "manifest": begun["manifest"], "state": now["state"],
            **({"error": now["error"]} if now.get("error") else {}),
            "next": now.get("next", f"./art status {run_id}"),
            "cancel": f"./art cancel {run_id}"}

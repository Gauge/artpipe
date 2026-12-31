"""Take back one run: end its own process, then its own tickets. Never a process that also does other work, never the server."""
import os
import signal
import time

import broker
from runs import Run

STOP_SECONDS = 5        # for a runner that writes its last checkpoint on SIGTERM
ASKED = "cancel_requested"      # lies in the run folder until the runner has read it, a signal alone does not say who sent it


def asked(folder):
    """Whether ./art cancel sent the signal that ends the run in this folder. Reading it takes the mark away."""
    try:
        (folder / ASKED).unlink()
    except OSError:
        return False
    return True


def _stop(process, folder):
    """End the process that the manifest names, after which it asks for no further ticket."""
    (folder / ASKED).touch()
    if not broker._stop_orphan(process, signal.SIGTERM):
        asked(folder)
        return False
    until = time.monotonic() + STOP_SECONDS
    while not broker.owner_exited(process) and time.monotonic() < until:
        time.sleep(.1)
    return True


def _settle(queue, tickets):
    """The server ends a drawing prompt a moment after it agreed to. Only a look after that closes the ticket."""
    until = time.monotonic() + STOP_SECONDS
    try:
        while any(row["id"] in tickets for row in queue.list()) and time.monotonic() < until:
            time.sleep(.2)
    except OSError:         # the server does not answer, the next look at the queue closes them
        pass


def cancel(record, inner=None):
    process = record.state.get("owner") or {}
    # A saved name of an inner run is believed only where the same process draws it, else its ticket is somebody else's.
    mine = inner and all((inner.state.get("owner") or {}).get(key) == process.get(key) for key in ("host", "pid", "birth"))
    runs = [record, *([inner] if mine else ())]
    stopped, note = False, None
    if record.observed()["state"] in ("ok", "failed", "interrupted"):
        note = "The run had ended before."
    elif record.runner()["alive"]:
        if process.get("alone") and process["pid"] != os.getpid():
            stopped = _stop(process, record.folder)
        else:
            note = (f"Process {process['pid']} also does other work, so it goes on and only this run's tickets are taken back. "
                    "A saved job may be tried again, see ./art queue status.")
    import gpu_cards

    taken, unconfirmed = [], []
    extra_devices = sorted({d for run in runs if (d := (run.state.get("config") or {}).get("small_gpu_device"))
                            and gpu_cards.index(d) is not None and d != run.state.get("card")})
    for root in {run.root for run in runs}:
        for device in (None, *extra_devices):
            queue = broker.Broker(root, device=device) if device is not None else broker.Broker(root)
            try:
                for row in queue.list():
                    scope = str(row["job"].get("step_scope") or "")
                    if row["id"] in [run.queue_id() for run in runs] or any(scope.startswith(run.state["id"] + "/") for run in runs):
                        try:
                            (taken if queue.cancel(row["id"]) else unconfirmed).append(row["id"])
                        except OSError:         # the server does not answer
                            unconfirmed.append(row["id"])
                _settle(queue, taken)
            finally:
                queue.close()
    now = Run(record.root, record.state["id"], record.store.home)
    if stopped and now.state["state"] in ("ok", "failed"):       # it ended by itself in the same moment
        asked(record.folder)
        stopped, note = False, "The run had ended before."
    return {"ok": True, "id": now.state["id"], "manifest": now.store.openable(now.root / now.manifest),
            "state": now.observed()["state"], "cancelled": bool(stopped or taken), "stopped": stopped, "cancelled_tickets": taken,
            **({"unconfirmed_tickets": unconfirmed} if unconfirmed else {}), **({"note": note} if note else {})}

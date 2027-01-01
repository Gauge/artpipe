"""Take back one run: end its own process, then its own tickets. Never a process that also does other work, never the server."""
from contextlib import ExitStack, closing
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


def _queues(runs):
    import gpu_cards

    extra_devices = sorted({d for run in runs if (d := (run.state.get("config") or {}).get("small_gpu_device"))
                            and gpu_cards.index(d) is not None and d != run.state.get("card")})
    for root in {run.root for run in runs}:
        devices = [None, *extra_devices]
        if (root / "data/artpipe/cpu/broker.sqlite3").is_file():
            devices.append("cpu")
        for device in devices:
            yield broker.Broker(root, device=device)


def _matches(runs, key, job):
    scope = str(job.get("step_scope") or "")
    return any(key == run.queue_id() or scope.startswith(run.state["id"] + "/") for run in runs)


def _same_process(process, other):
    return isinstance(other, dict) and all(other.get(key) == process.get(key) for key in ("host", "pid", "birth"))


def _owns_runner(process, runs, queues):
    # The runtime, even when it is itself a checkout, can hold another project's manifest.
    verified = process.get("checkout") == str(runs[0].store.root)
    if "checkout" in process and not verified:
        return False
    for queue in queues:
        for key, job in queue.unfinished_jobs():
            if not _matches(runs, key, job):
                continue
            if not broker._owns_ticket(job):
                return False
            # Older manifests lack a checkout. A matching scope alone doesn't identify the process.
            if _same_process(process, job.get("owner") or job.get("client")):
                verified = True
    return verified


def cancel(record, inner=None):
    process = record.state.get("owner") or {}
    # A saved name of an inner run is believed only where the same process draws it, else its ticket is somebody else's.
    mine = inner and _same_process(process, inner.state.get("owner"))
    runs = [record, *([inner] if mine else ())]
    stopped, note = False, None
    taken, unconfirmed = [], []
    with ExitStack() as stack:
        queues = [stack.enter_context(closing(queue)) for queue in _queues(runs)]
        if record.observed()["state"] in ("ok", "failed", "interrupted"):
            note = "The run had ended before."
        elif record.runner()["alive"]:
            if not process.get("alone") or process["pid"] == os.getpid():
                note = (f"Process {process['pid']} also does other work, so it goes on and only this run's tickets are taken back. "
                        "A saved job may be tried again, see ./art queue status.")
            elif _owns_runner(process, runs, queues):
                stopped = _stop(process, record.folder)
            else:
                note = (f"Runner ownership could not be verified. Use ./art cancel {record.state['id']} from the checkout "
                        "that started the run. Older runs need an active ticket that identifies the runner.")

        # The runner may have submitted one more ticket before stopping. Check each ticket again at cancellation.
        for queue in queues:
            for row in queue.list():
                if _matches(runs, row["id"], row["job"]):
                    try:
                        (taken if queue.cancel(row["id"]) else unconfirmed).append(row["id"])
                    except broker.TicketOwnershipError as error:
                        unconfirmed.append(row["id"])
                        note = f"{note} {error}" if note else str(error)
                    except OSError:         # the server does not answer
                        unconfirmed.append(row["id"])
            _settle(queue, taken)
    now = Run(record.root, record.state["id"], record.store.home)
    if stopped and now.state["state"] in ("ok", "failed"):       # it ended by itself in the same moment
        asked(record.folder)
        stopped, note = False, "The run had ended before."
    return {"ok": True, "id": now.state["id"], "manifest": now.store.openable(now.root / now.manifest),
            "state": now.observed()["state"], "cancelled": bool(stopped or taken), "stopped": stopped, "cancelled_tickets": taken,
            **({"unconfirmed_tickets": unconfirmed} if unconfirmed else {}), **({"note": note} if note else {})}

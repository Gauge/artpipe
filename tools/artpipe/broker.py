"""One durable queue per card. Claim and finish on the same Broker."""

import contextlib
import functools
import json
import math
import os
import re
from pathlib import Path
import signal
import socket
import sqlite3
import sys
import time
from urllib.parse import quote
import uuid

import callers
import comfy_server
import gpu_cards
import gpu_admission
import lease_eta
import lease_ram
import paths
import residency
from render_lock import file_lock, holder


AGE_FIRST = 180
# A resubmitted task keeps the queue time of the same host's abandoned, unstarted ticket
# only within this window, so an unrelated run days later cannot jump to the front.
REPLACE_WINDOW = 45 * 60
HANDOFF_SECONDS = 2
OOM_RETRY_SECONDS = 30
VRAM_NOTICE_SECONDS = 60
CALLER_PRIORITY = 2
ORPHAN_SECONDS = 5      # a worker whose caller is gone ends by itself within this time, else a waiting job ends it
OVERDUE = 3             # times the longest usual time, with an idle card, before a holder is reported
ACTIVE = ("leased", "running", "waiting")
KEEP_SECONDS = 10       # so long the card waits for the next step of the run that had it. Most follow within 8 s
KEEP_CARD_SECONDS = 180 # so much card time the steps of one run may take one after the other while others wait
WAIT_CARD = "waiting for the card"
WAIT_RAM = "waiting for main memory"
WAIT_PROMPT = "waiting for the submitted prompt"
RAM_ALONE_SECONDS = 60  # optional file-cache warmup expires after waiting this long alone
RAM_ALONE_SMALL_SECONDS = 10  # the same below 24 GiB, where that is the usual case; an idle helper gives its memory back within that time
RAM_GIVE_UP_SECONDS = 3600  # so long programs outside the queues may keep a job from its measured memory before it ends, with both numbers
RAM_LOOK_SECONDS = 5  # a longer gap between two looks at the memory was the turn of another job, and does not count as waiting alone
RAM_TURN_SECONDS = 180  # after a few minutes the jobs of every card let the longest RAM waiter go first
RAM_ASK_SECONDS = 60    # its turn ends when its program has not asked for so long: it lives, but nobody knows whether it still wants the card
RAM_START_SECONDS = 180 # and when it has not started so long after there was enough memory for it


def wait_label(state, blocked_reason=None):
    """Consistent human wording for why a queued, blocked, or waiting job has not finished."""
    if state == "blocked" and blocked_reason == "shared_ram":
        return WAIT_RAM
    if state in ("queued", "blocked", "parked"):
        return WAIT_CARD
    if state == "waiting":
        return WAIT_PROMPT
    return None


def _queue_entry(row, parked, now, *, position=None):
    job = json.loads(row["job"] or "{}")
    usage = json.loads(row["usage"] or "{}")
    state = "parked" if row["id"] in parked else (_blocked_state(usage) if row["state"] == "blocked" else row["state"])
    blocked_reason = "missed_handoff" if row["id"] in parked else usage.get("blocked_reason")
    entry = {"id": row["id"], "state": state}
    if label := wait_label(state, blocked_reason):
        entry["waiting_for"] = label
    if position is not None:
        entry["position"] = position
    for key in ("name", "step", "model", "kind"):
        if job.get(key):
            entry[key] = job[key]
    if row["state"] in ACTIVE and row["claimed"] is not None:
        entry["seconds"] = max(0, int(now - row["claimed"]))
    if blocked_reason:
        entry["blocked_reason"] = blocked_reason
    if usage.get("reason"):
        entry["reason"] = usage["reason"]
    return entry


def shared_status(home):
    """Read-only summary of every card's shared GPU queue: running, waiting for the card, waiting for main memory."""
    import host_info
    import probe
    from diagnostics import Budget

    base = Path(home or paths.runtime_home) / "data/artpipe"
    card_paths = {}
    if (base / "broker.sqlite3").is_file():
        card_paths["cuda:0"] = base / "broker.sqlite3"
    for path in sorted(base.glob("cuda-[0-9]*/broker.sqlite3")):
        card_paths[Broker._card(path.parent)] = path
    if (cpu := base / "cpu" / "broker.sqlite3").is_file():
        card_paths["cpu"] = cpu
    try:
        for dev in Budget(0.5).call(probe.nvidia):
            card_paths.setdefault(dev["id"], None)
    except Exception:
        pass
    if not card_paths:
        card_paths["cuda:0"] = None

    now = time.time()
    cards = {}
    totals = {"running": 0, WAIT_CARD: 0, WAIT_RAM: 0}
    ordered = sorted(card_paths, key=lambda c: (gpu_cards.index(c) if gpu_cards.index(c) is not None else 999, c))
    for card in ordered:
        path = card_paths[card]
        running, for_card, for_ram = [], [], []
        snapshot_error = None
        if path and path.is_file():
            try:
                with contextlib.closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
                    db.row_factory = sqlite3.Row
                    rows = db.execute("SELECT * FROM jobs WHERE finished IS NULL ORDER BY seq").fetchall()
                    parked = _parked(db)
            except sqlite3.Error as exc:
                rows, parked = [], set()
                snapshot_error = str(exc)
            pending = sorted(
                (row for row in rows if row["state"] in ("queued", "blocked") and row["id"] not in parked),
                key=lambda row: rank(row, now),
            )
            pos_by_id = {row["id"]: idx for idx, row in enumerate(pending, 1)}
            for row in rows:
                if row["state"] in ACTIVE:
                    running.append(_queue_entry(row, parked, now))
                else:
                    entry = _queue_entry(row, parked, now, position=pos_by_id.get(row["id"]))
                    if entry.get("waiting_for") == WAIT_RAM:
                        for_ram.append(entry)
                    else:
                        for_card.append(entry)
        counts = {"running": len(running), WAIT_CARD: len(for_card), WAIT_RAM: len(for_ram)}
        for k, v in counts.items():
            totals[k] += v
        cards[card] = {
            "running": running,
            "waiting_for_card": for_card,
            "waiting_for_ram": for_ram,
            "counts": counts,
            **({"snapshot_error": snapshot_error} if snapshot_error else {}),
        }
    available = host_info._physical_ram_mib(available=True)
    return {
        "counts": totals,
        **({"incomplete": True} if any("snapshot_error" in card for card in cards.values()) else {}),
        **({"ram_available_mib": available} if available is not None else {}),
        "ram_headroom_mib": lease_ram.headroom(host_info._physical_ram_mib(), home),
        "cards": cards,
    }


def ram_reservation(job):
    """Main RAM for sharing only, delegated to the single central table in lease_ram."""
    return lease_ram.reservation(job)


def _priority(row):
    priority = row["priority"] if "priority" in row.keys() else None
    # Old writers left the priority out of the job and used zero in the queue column.
    if priority == 0 and "job" in row.keys():
        priority = json.loads(row["job"]).get("priority")
    return CALLER_PRIORITY if priority is None else priority


def rank(row, now):
    """Ready order shared by dispatch and queue snapshots."""
    if now - row["submitted"] >= AGE_FIRST:
        return (0, row["submitted"], row["seq"])
    return (1, -_priority(row), row["submitted"], row["seq"])


def _kept(row, now):
    """Whether a queued ticket holds the place of a run between two of its steps: the place itself for KEEP_SECONDS, then the step that took it."""
    if '"kept"' not in row["job"]:
        return False
    job = json.loads(row["job"])
    return bool(job.get("kept")) and job["kept"].get("until", now + 1) > now and not owner_exited(job.get("client"))


_NO_ROOM = re.compile(r"out of memory|outofmemory|of GPU memory|MiB (?:is |VRAM )?free|GPU needs \d+ MiB", re.I)


def _alone_for(usage, now):
    """Seconds in which a job lacked memory although no other job held any. Only time between two close looks counts: while another job
    has the card nobody looks, and beside other jobs the count starts again."""
    gap = now - usage.get("ram_alone_seen", now)
    return usage.get("ram_alone_for", 0) + (gap if gap <= RAM_LOOK_SECONDS else 0)


def _turn_since(usage, now):
    """Since when a job waits for main memory as the turn counts it: from the start, or from the end of a turn it did not take."""
    return usage.get("ram_turn_since", usage.get("ram_blocked_since", now))


def _missing_table(exc, name):
    # A read-only status can open a database before the first new client migrates it.
    return f"no such table: {name}" in str(exc)


def _parked(db):
    """Tickets that missed a handoff keep state 'queued', which clients from before
    tickets existed read as still waiting. Only this table takes them out of dispatch."""
    try:
        return {row[0] for row in db.execute(
            "SELECT id FROM parked WHERE id IN (SELECT id FROM jobs WHERE state='queued')")}
    except sqlite3.OperationalError as exc:
        if not _missing_table(exc, "parked"):
            raise
        return set()


def _nomination(db, now):
    try:
        row = db.execute("""SELECT jobs.* FROM handoff JOIN jobs USING(id)
                            WHERE until > ? AND state='queued'""", (now,)).fetchone()
    except sqlite3.OperationalError as exc:
        if not _missing_table(exc, "handoff"):
            raise
        return None
    if row and '"kept"' in row["job"]:
        # A place falls to the others at once when its run is gone or something more urgent waits.
        parked = _parked(db)
        if not _kept(row, now) or any(_priority(other) > _priority(row) and other["id"] not in parked for other in db.execute(
                "SELECT id,job,priority FROM jobs WHERE state='queued'")):
            return None
    return row


def _ready(db, now):
    parked = _parked(db)
    rows = [row for row in db.execute("SELECT * FROM jobs WHERE state='queued'") if row["id"] not in parked]
    nomination = _nomination(db, now)
    chosen = nomination["id"] if nomination else None
    kept = {row["id"]: _priority(row) for row in rows if _kept(row, now)}
    urgent = max(kept.values(), default=None)
    return sorted(rows, key=lambda row: (row["id"] != chosen, bool(kept) and (
        1 if row["id"] in kept else 0 if _priority(row) > urgent else 2), rank(row, now)))


def _series_owner(row):
    """Use the recorded outer caller so sibling workers count as one series."""
    job = json.loads(row["job"])
    chain = job.get("callers")
    identities = [*(chain if isinstance(chain, list) else ()), job.get("client")]
    for client in identities:
        if (isinstance(client, dict) and isinstance(client.get("host"), str)
                and type(client.get("pid")) is int and client["pid"] > 0 and client.get("birth")):
            return (client["host"], client["pid"], client["birth"], client.get("boot"))
    return None


def _peer_turn(ready, completed):
    """Offer a peer at the leading priority a turn before continuing a series."""
    series = _series_owner(completed)
    if not series or not ready or (priority := _priority(ready[0])) != _priority(completed):
        return None
    for row in ready:
        if _priority(row) != priority or not (peer := _series_owner(row)):
            return None
        if peer != series:
            return row
    return None


def _wake_fitting_aged(db, now, capacity):
    """Give an aged waiter its place back as soon as physical headroom is observed."""
    if not isinstance(capacity, dict):
        capacity = {"free_vram_mib": capacity}
    free = capacity.get("free_vram_mib", capacity.get("available_vram_mib"))
    if free is None:
        return
    current = {"total_vram_mib": capacity.get("total_vram_mib"), "available_vram_mib": free}
    rows = db.execute("""SELECT id,job,submitted,seq FROM jobs WHERE state='blocked' AND submitted<=?
                         AND json_extract(usage,'$.blocked_reason')='insufficient_available_vram'""",
                      (now - AGE_FIRST,)).fetchall()
    for row in rows:
        if gpu_admission.fit(json.loads(row["job"]), current)["fits_vram"] is True:
            db.execute("UPDATE jobs SET state='queued' WHERE id=?", (row["id"],))
            db.execute("DELETE FROM parked WHERE id=?", (row["id"],))
            db.execute("""DELETE FROM handoff WHERE id IN
                          (SELECT id FROM jobs WHERE (submitted,seq)>(?,?))""",
                       (row["submitted"], row["seq"]))


class StaleLease(RuntimeError):
    """A previous attempt cannot heartbeat or publish a result."""


def _encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _stamp(pid):
    """Process birth identity distinguishes recycled PIDs."""
    if os.name == "nt":
        kernel = _windows_kernel()
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            return _windows_birth(handle)
        finally:
            kernel.CloseHandle(handle)
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return "dead" if fields[0] == "Z" else fields[19]
    except OSError:
        return None


def _windows_birth(handle):
    import ctypes
    from ctypes import wintypes

    created, exited, kernel, user = [wintypes.FILETIME() for _ in range(4)]
    args = [ctypes.byref(value) for value in (created, exited, kernel, user)]
    if ctypes.windll.kernel32.GetProcessTimes(handle, *args):
        return str((created.dwHighDateTime << 32) | created.dwLowDateTime)
    return None


def _windows_kernel():
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    return kernel


@functools.lru_cache(maxsize=1)
def _boot_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def owner(pid=None):
    pid = os.getpid() if pid is None else pid
    process = dict(host=socket.gethostname(), pid=pid, birth=_stamp(pid))
    if boot := _boot_id():
        process["boot"] = boot
    return process


def owner_exited(process):
    if not process or process["host"] != socket.gethostname():
        return False
    if process.get("boot") and _boot_id() and process["boot"] != _boot_id():
        return True
    pid = process["pid"]
    if os.name == "nt":
        # os.kill(pid, 0) on Windows would terminate that process.
        kernel = _windows_kernel()
        birth = process.get("birth")
        handle = kernel.OpenProcess(0x101000 if birth else 0x100000, False, pid)
        if not handle:
            return kernel.GetLastError() == 87
        try:
            if kernel.WaitForSingleObject(handle, 0) == 0:
                return True
            stamp = _windows_birth(handle) if birth else None
            return bool(stamp and stamp != birth)
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    stamp = _stamp(pid)
    return stamp == "dead" or bool(stamp and process.get("birth") and stamp != process["birth"])


def _lock_devices(path):
    """The device numbers /proc/locks may name for this file. Btrfs gives each subvolume a number of its own in stat, and
    the lock table names the file system's."""
    found = {path.stat().st_dev}
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        rows = Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()
    finally:
        os.close(fd)
    mount = next((row.split()[1] for row in rows if row.startswith("mnt_id:")), None)
    for row in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = row.split()
        if fields[0] == mount:
            found.add(os.makedev(*map(int, fields[2].split(":"))))
    return found


def _holds_flock(path, pid):
    """Use kernel ownership, since the diagnostic owner file can outlive a lease."""
    try:
        if Path(f"/proc/{pid}").stat().st_uid != os.geteuid():
            return False
        inode, devices = path.stat().st_ino, _lock_devices(path)
        for line in Path("/proc/locks").read_text().splitlines():
            fields = line.split()
            if len(fields) >= 6 and fields[1] == "FLOCK" and fields[4] == str(pid):
                major, minor, number = fields[5].split(":")
                if int(number) == inode and os.makedev(int(major, 16), int(minor, 16)) in devices:
                    return True
    except (OSError, ValueError, AttributeError):
        pass
    return False


def _stop_orphan(process, sig=None):
    """Signal only the recorded local process, even if its PID is recycled. True once it is signalled."""
    birth = process.get("birth")
    if not birth or process["host"] != socket.gethostname():
        return False
    pid = process["pid"]
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = _windows_kernel()
        kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        handle = kernel.OpenProcess(0x1001, False, pid)  # Query identity and terminate.
        if handle:
            try:
                if _windows_birth(handle) == birth:
                    return bool(kernel.TerminateProcess(handle, 1))
            finally:
                kernel.CloseHandle(handle)
    elif hasattr(os, "pidfd_open") or os.uname().sysname == "Linux":
        try:
            fd = _pidfd_open(pid)
            try:
                if _stamp(pid) == birth:
                    _pidfd_kill(fd, signal.SIGKILL if sig is None else sig)
                    return True
            finally:
                os.close(fd)
        except OSError:
            pass        # a lease stays fenced while its child could not be stopped
    return False


# Linux syscall numbers, shared by every architecture's unified table. Standalone Python
# builds (such as ComfyUI's uv venv) can lack os.pidfd_open on kernels that have it.
_SYS_PIDFD_SEND_SIGNAL, _SYS_PIDFD_OPEN = 424, 434


def _syscall(number, *args):
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(number), *args)
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def _pidfd_open(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    import ctypes
    return _syscall(_SYS_PIDFD_OPEN, ctypes.c_int(pid), ctypes.c_uint(0))


def _pidfd_kill(fd, sig):
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(fd, sig)
        return
    import ctypes
    _syscall(_SYS_PIDFD_SEND_SIGNAL, ctypes.c_int(fd), ctypes.c_int(sig), None, ctypes.c_uint(0))


def _wake_waiters(db, released):
    # A lease release can change available memory. Include these tickets in
    # handoff order again, keeping the last block until admission rechecks it.
    db.execute("""UPDATE jobs SET state='queued' WHERE state='blocked' AND id<>?
                  AND json_extract(usage,'$.blocked_reason')='insufficient_available_vram'""", (released,))
    db.execute("""UPDATE jobs SET usage=json_set(usage,'$.retry_after',0)
                  WHERE state='blocked' AND id<>?
                  AND json_extract(usage,'$.blocked_reason')='out_of_memory_after_retry'""", (released,))


def _vram_wait(row, usage, now):
    if usage.get("blocked_reason") != "insufficient_available_vram":
        return None
    if now - usage.get("vram_blocked_since", row["submitted"]) < VRAM_NOTICE_SECONDS:
        return None
    free = usage.get("free_vram_mib")
    return {"id": row["id"], "required_vram_mib": usage.get("required_vram_mib"),
            "free_vram_mib": free if free is not None else usage.get("available_vram_mib")}


def vram_waits(home, scopes):
    """Read blocked tickets for running steps without dispatch or an ETA scan."""
    if not scopes:
        return []
    folders = [gpu_cards.folder(home)]
    if small := gpu_cards.small_card_device(home):
        extra = gpu_cards.folder(home, device=small)
        if extra not in folders:
            folders.append(extra)
    now = time.time()
    params = ",".join("?" for _ in scopes)
    found = []
    for folder in folders:
        path = folder / "broker.sqlite3"
        if not path.is_file():
            continue
        card = Broker._card(folder) if folder != folders[0] else None
        try:
            with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
                db.row_factory = sqlite3.Row
                rows = db.execute(f"""SELECT id,submitted,usage,json_extract(job,'$.step_scope') AS scope FROM jobs
                                      WHERE state='blocked' AND json_extract(job,'$.step_scope') IN ({params})""",
                                  tuple(scopes))
                for row in rows:
                    if facts := _vram_wait(row, json.loads(row["usage"] or "{}"), now):
                        found.append((row["scope"], {**facts, **({"card": card} if card else {})}))
        except sqlite3.Error:
            continue
    return found


def short_of_vram(home, since):
    """Whether a job of this card waits for its memory now, or was refused for lack of it after `since`. False when unknown."""
    path = gpu_cards.folder(home) / "broker.sqlite3"
    try:
        with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            # A waiter that is asked again is 'queued' for a moment and keeps its reason until admission has looked.
            if db.execute("""SELECT 1 FROM jobs WHERE state IN ('blocked','queued') AND json_extract(usage,'$.blocked_reason')
                             IN ('insufficient_available_vram','out_of_memory_after_retry') LIMIT 1""").fetchone():
                return True
            return any(_NO_ROOM.search(row[0] or "") for row in db.execute("SELECT result FROM jobs WHERE state='failed' AND finished>?", (since,)))
    except (sqlite3.Error, OSError):
        return False


def at_work(home):
    """PIDs of the processes whose jobs have the card now. Empty when unknown."""
    path = gpu_cards.folder(home) / "broker.sqlite3"
    try:
        with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            rows = db.execute(f"SELECT process,json_extract(job,'$.client') FROM jobs WHERE state IN {ACTIVE}").fetchall()
    except (sqlite3.Error, OSError):
        return set()
    processes = [json.loads(text) for row in rows for text in row if text]
    return {process["pid"] for process in processes if process and not owner_exited(process)}


def waiting(home):
    """How many jobs wait for the card. 0 when unknown."""
    path = gpu_cards.folder(home) / "broker.sqlite3"
    try:
        with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            return db.execute("SELECT count(*) FROM jobs WHERE state='queued'").fetchone()[0]
    except (sqlite3.Error, OSError):
        return 0


@contextlib.contextmanager
def ram_readings(home, own):
    """The queues of all cards, opened to read, this card's first. Another that cannot be read is left out, without this card's there are none."""
    with contextlib.ExitStack() as opened:
        queues = []
        own = Path(own)
        for path in dict.fromkeys((own, *_ram_paths(home))):
            with contextlib.suppress(sqlite3.Error):
                if path.is_file():
                    db = opened.enter_context(contextlib.closing(
                        sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=2)))
                    db.execute("SELECT 1 FROM jobs LIMIT 1").fetchone()
                    queues.append(db)
            if path == own and not queues:
                break
        yield queues


def _ram_paths(home):
    root = Path(home) / "data/artpipe"
    return (root / "broker.sqlite3", *sorted(root.glob("cuda-[0-9]*/broker.sqlite3")), root / "cpu" / "broker.sqlite3")


def waiting_for_ram(home):
    """Whether any card has an admission blocked by current free RAM."""
    for path in _ram_paths(home):
        if not path.is_file():
            continue
        try:
            with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=.1)) as db:
                if db.execute("""SELECT 1 FROM jobs WHERE state='blocked'
                    AND json_extract(usage,'$.blocked_reason')='shared_ram'
                    AND json_extract(usage,'$.reason') LIKE '%main RAM is % MiB short%' LIMIT 1""").fetchone():
                    return True
        except sqlite3.Error:
            continue
    return False


def wanted(home=None):
    """Whether a job holds this card or waits for it. True when the queue cannot be read, False when there is none yet."""
    path = gpu_cards.folder(Path(home or paths.runtime_home)) / "broker.sqlite3"
    if not path.is_file():
        return False
    try:
        with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            return db.execute("SELECT 1 FROM jobs WHERE finished IS NULL LIMIT 1").fetchone() is not None
    except (sqlite3.Error, OSError):
        return True


def positions(home, keys, *, scopes=()):
    """Read the current card and CPU tickets without altering either queue."""
    result = _positions(gpu_cards.folder(home) / "broker.sqlite3", keys, scopes,
                        Path(home) / "data/artpipe/render.lock")
    cpu = Path(home) / "data/artpipe/cpu/broker.sqlite3"
    missing = {k for k in keys if result.get(k, {}).get("state") in (None, "unknown", "unavailable")}
    if cpu.is_file():
        other = _positions(cpu, missing, set(scopes) - result.keys(), cpu.with_name("render.lock"))
        result.update({k: v for k, v in other.items() if v["state"] not in ("unknown", "unavailable")})
    return result


def _positions(path, keys, scopes, lock_path):
    if not keys and not scopes:
        return {}
    now = time.time()
    try:
        with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            params = ",".join("?" for _ in keys)
            scope_params = ",".join("?" for _ in scopes)
            rows = db.execute(f"""SELECT * FROM jobs
                                  WHERE finished IS NULL OR id IN ({params})
                                  OR json_extract(job,'$.step_scope') IN ({scope_params}) ORDER BY seq""",
                              (*keys, *scopes)).fetchall()
            scope_ids = {}
            for row in reversed(rows):
                scope = json.loads(row["job"]).get("step_scope")
                if scope in scopes:
                    scope_ids.setdefault(scope, row["id"])
            keys = set(keys) | set(scope_ids.values())
            ready = _ready(db, now)
            parked = _parked(db)
            handoff = _nomination(db, now)
            targets = {row["id"] for row in ready if row["id"] in keys}
            samples = db.execute("""SELECT job,usage,claimed,finished FROM jobs
                                    WHERE state='succeeded' AND claimed IS NOT NULL
                                    AND json_extract(process,'$.host')=?
                                    ORDER BY finished DESC LIMIT 4096""",
                                 (socket.gethostname(),)).fetchall() if targets or any(
                                     row["id"] in keys and row["state"] == "blocked" for row in rows) else []
    except sqlite3.Error:
        return {key: {"id": key, "state": "unavailable"} for key in keys}
    result = {key: {"id": key, "state": "unknown"} for key in keys}
    active = [row for row in rows if row["state"] in ACTIVE]
    for row in rows:
        key = row["id"]
        if key in result:
            result[key]["state"] = "parked" if key in parked else row["state"]
            usage = json.loads(row["usage"] or "{}")
            for field in ("gpu_idle", "shared_gpu"):
                if usage.get(field) is not None:
                    result[key][field] = usage[field]
            if row["state"] == "blocked":
                result[key]["state"] = _blocked_state(usage)
                for field in ("blocked_reason", "required_vram_mib", "available_vram_mib", "vram_source"):
                    result[key][field] = usage.get(field)
                result[key]["wait"] = {"seconds": "unknown", "samples": 0}
                if usage.get("blocked_reason") in ("shared_ram", "insufficient_available_vram") and usage.get("reason"):
                    result[key]["reason"] = usage["reason"]
                if facts := _vram_wait(row, usage, now):
                    result[key]["vram_wait"] = facts
            if row["state"] == "cancelled" and json.loads(row["result"] or "{}").get("reason") == "client_exited":
                result[key]["reason"] = "client_exited"
            if key in parked:
                result[key]["blocked_reason"] = "missed_handoff"
            if label := wait_label(result[key]["state"], result[key].get("blocked_reason")):
                result[key]["waiting_for"] = label
    pending = sorted(
        (row for row in rows if row["state"] in ("queued", "blocked") and row["id"] not in parked),
        key=lambda row: rank(row, now),
    )
    for position, row in enumerate(pending, 1):
        key = row["id"]
        if row["state"] == "blocked" and key in result:
            result[key].update(position=position, queued=len(pending), active=len(active))
    history = lease_eta.History(samples)
    held = [_holding(row, history, now) for row in active]
    for holder_info in held:
        if holder_info["id"] in result and holder_info.get("gpu_idle_seconds"):
            result[holder_info["id"]].update(holder=holder_info, warning=holder_info["text"])
    if held:
        for row in rows:
            if row["id"] in result and (row["state"] == "blocked" or row["id"] in targets):
                info = result[row["id"]]
                info["holder"] = held[0] if len(held) == 1 else dict(held[0], also=held[1:])
                info.setdefault("reason", " ".join(h["text"] for h in held))
                if warnings := [h["text"] for h in held if h.get("gpu_idle_seconds")]:
                    info["warning"] = " ".join(warnings)
    if not targets:
        return {**result, **{scope: result[key] for scope, key in scope_ids.items()}}
    lock = holder(lock_path)
    current, elapsed = None, 0.0
    start = (0, 0, None, "dispatch") if not active and lock is None else None
    if len(active) == 1 and lock:
        candidate = active[0]
        process = json.loads(candidate["process"] or "{}")
        if (candidate["state"] != "waiting" and process.get("host") == socket.gethostname()
                and process.get("pid") == lock.get("pid") and not owner_exited(process)):
            current = candidate
            usage = json.loads(current["usage"] or "{}")
            elapsed = max(0, now - current["claimed"])
            current_job = json.loads(current["job"])
            warm = bool(usage.get("residency", {}).get("reuse")) and current_job.get("lane") != "sandbox"
            start = history.interval(current_job, warm, elapsed=elapsed)
    if current:
        current_model = json.loads(current["job"])
        prior = current_model.get("model") if current_model.get("lane") != "sandbox" else None
    else:
        prior = None
    nominated = handoff["id"] if handoff else None
    forecasts = []
    for bound in (0, 1):
        initial = (start[bound], start[2], {start[3]} - {"dispatch"}) if start else (None, None, set())
        forecasts.append(lease_eta.simulate(ready, history, now, rank, prior, initial, bound, targets, nominated))
    for position, row in enumerate(ready, 1):
        key = row["id"]
        if key not in targets:
            continue
        info = result[key]
        info.update(position=position, queued=len(ready), active=len(active), order="aged_fifo")
        resources = json.loads(row["job"]).get("resources", {})
        if resources.get("vram_mib") is not None:
            fit = gpu_admission.fit(json.loads(row["job"]), None)
            info.update(required_vram_mib=fit["required_vram_mib"], vram_source=fit["vram_source"])
        if current:
            info.update(lock_holder_job_id=current["id"], holder_elapsed_seconds=round(elapsed, 1))
        outcomes = [forecast[key] for forecast in forecasts]
        starts = [outcome[0] for outcome in outcomes if outcome[0] is not None]
        durations = [outcome[1] for outcome in outcomes if outcome[1] is not None]
        info["wait"] = {"seconds": "unknown", "samples": 0}
        if len(starts) == 2:
            seconds = sorted(round(item[0], 1) for item in starts)
            sources = set().union(*(item[2] for item in starts))
            info["wait"] = {"seconds": seconds, "samples": min(item[1] or 0 for item in starts),
                            "source": "+".join(sorted(sources)) or "dispatch"}
        info["duration"] = {"seconds": "unknown", "samples": 0}
        if len(durations) == 2:
            info["duration"] = lease_eta.public((min(d[0] for d in durations), max(d[1] for d in durations),
                                                 min(d[2] for d in durations),
                                                 "+".join(sorted({d[3] for d in durations}))))
    return {**result, **{scope: result[key] for scope, key in scope_ids.items()}}


def _holding(row, history, now):
    """Who has the card, for whom, for how long and whether it computes there. Nothing is ended on these grounds:
    loading, offloading and work on the processor leave the card idle too."""
    job, usage, process = (json.loads(row[field] or "{}") for field in ("job", "usage", "process"))
    seconds = max(0, int(now - (row["claimed"] or now)))
    name = job.get("model") or job.get("step") or job.get("kind") or "a job"
    info = {"id": row["id"], "name": name, "seconds": seconds}
    if row["state"] == "waiting":
        pending = f"Queue job {row['id']} ({name}) has been active for {seconds} s and is waiting for "
        if row["prompt_id"]:
            pending += f"the ComfyUI prompt. To request cancellation, use ./art queue cancel {row['id']}."
        else:
            pending += "the worker to finish."
        return dict(info, text=pending)
    info["pid"] = process.get("pid")
    text = f"{name} (queue job {row['id']}, PID {info['pid']}"
    if chain := job.get("callers"):
        info["callers"] = [{field: caller.get(field) for field in ("pid", "command")} for caller in chain]
        text += ", for " + ", for ".join(f"PID {caller['pid']} {caller['command']}" for caller in reversed(info["callers"]))
    text += f") has held the card for {seconds} s according to the queue."
    idle_sample = usage.get("gpu_idle") or {}
    if idle := idle_sample.get("sampled_seconds"):
        info["gpu_idle_seconds"] = idle
        pct = idle_sample.get("utilization_at_most_pct")
        if pct is not None:
            text += f" GPU utilization samples were at most {pct}% over {idle} s."
        else:
            text += f" Low GPU utilization was sampled over {idle} s."
        warm = bool(usage.get("residency", {}).get("reuse")) and job.get("lane") != "sandbox"
        if (usual := history.interval(job, warm)) and seconds > OVERDUE * usual[1]:
            info.update(overdue=True, usual_seconds=round(usual[1], 1))
            text += f" That is far beyond the {usual[1]:.0f} s such a job usually takes at most, so it may hang. Ask whoever started it."
    return dict(info, text=text)


def _blocked_state(usage):
    return "parked" if usage.get("blocked_reason") == "out_of_memory_after_retry" else "blocked"


def _public(row):
    data = dict(row)
    for key in ("token", "process", "seq", "endpoint"):
        data.pop(key, None)
    for key in ("job", "usage", "result"):
        if data[key] is not None:
            data[key] = json.loads(data[key])
    if data["state"] == "blocked":
        data["state"] = _blocked_state(data["usage"] or {})
    return {k: v for k, v in data.items() if v is not None}


def _last_success(db):
    prior = db.execute("""SELECT job FROM jobs WHERE state='succeeded'
                          ORDER BY finished DESC,seq DESC LIMIT 1""").fetchone()
    name = json.loads(prior["job"]).get("model") if prior else None
    return {"source": "last_success_hint", "models": [name] if name else []}


def _shared_view(rows):
    # Linux user namespaces can hide the server's smaps from some runners.
    # Bound clients must agree on who goes next or each can wait for the other.
    namespace = Path("/proc/self/ns/user")
    try:
        for row in rows:
            client = json.loads(row["job"]).get("client")
            if client and not namespace.samefile(f"/proc/{client['pid']}/ns/user"):
                return False
    except OSError:
        return False
    return True


def _interrupted(job, key, reason):
    if job.get("root") and job.get("manifest") and owner_exited(job.get("client")):
        from comfy_reconcile import interrupted
        try:
            interrupted(Path(job["root"]), job["manifest"], key, reason)
        except (OSError, RuntimeError, ValueError):
            # A missing or changed checkpoint must not pin the shared GPU.
            pass


class TicketOwnershipError(ValueError):
    """This checkout has no proof that it may cancel the ticket."""


def _owns_ticket(job):
    # Old graph jobs recorded their checkout as root. Manifests, including
    # relative ones, can belong to a shared runtime used by several projects.
    recorded = job.get("checkout", job.get("root"))
    return isinstance(recorded, str) and Path(recorded) == paths.code_root


def _confirm_cancel(key):
    """Get explicit consent before opening the cancellation transaction."""
    if not all(stream and stream.isatty() for stream in (sys.stdin, sys.stdout, sys.stderr)):
        raise ValueError(f"Cancelling ticket {key} with --other-project requires a local interactive terminal.")
    print(f"Cancel ticket {key} even if it belongs to another project? Type its full ID to confirm: ",
          file=sys.stderr, end="", flush=True)
    if sys.stdin.readline().rstrip("\r\n") != key:
        raise ValueError(f"Cancellation of ticket {key} was not confirmed.")


class Broker:
    def __init__(self, home=None, *, clock=time.time, ttl=90, server=comfy_server, device=None):
        self.home = Path(home or paths.runtime_home)
        self.folder = self.home / "data/artpipe/cpu" if device == "cpu" else gpu_cards.folder(self.home, device=device)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "broker.sqlite3"
        self.clock, self.ttl, self.server = clock, ttl, server
        self._lock = self._token = None
        self._over = frozenset()
        self._orphans = {}
        self._ram_asked = float("-inf")
        self._beside_asked = float("-inf")
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                seq INTEGER PRIMARY KEY, id TEXT UNIQUE, job TEXT, priority INTEGER,
                state TEXT, submitted REAL, attempts INTEGER DEFAULT 0,
                worker TEXT, process TEXT, token TEXT, deadline REAL, claimed REAL,
                prompt_id TEXT, usage TEXT, result TEXT, finished REAL,
                cancel_requested INTEGER DEFAULT 0)""")
            db.execute("CREATE INDEX IF NOT EXISTS by_state ON jobs(state,seq)")
            db.execute("""CREATE TABLE IF NOT EXISTS handoff (
                slot INTEGER PRIMARY KEY CHECK(slot=1), id TEXT, until REAL)""")
            db.execute("CREATE TABLE IF NOT EXISTS parked (id TEXT PRIMARY KEY)")
            db.execute("""CREATE TABLE IF NOT EXISTS gpu_facts (
                model TEXT, config TEXT, peak REAL, fault TEXT, PRIMARY KEY(model,config))""")
            db.execute("""CREATE TABLE IF NOT EXISTS gpu_pause (
                slot INTEGER PRIMARY KEY CHECK(slot=1), detail TEXT)""")
            db.execute("CREATE TABLE IF NOT EXISTS reads (path TEXT PRIMARY KEY, sample TEXT)")

            db.execute("""CREATE INDEX IF NOT EXISTS lease_ram_peak ON jobs(
                json_extract(job,'$.ram_profile'), finished DESC)
                WHERE state='succeeded' AND json_extract(result,'$.lease_ram_mib') IS NOT NULL""")
            db.execute(f"CREATE INDEX IF NOT EXISTS lease_ram_weights ON jobs({lease_ram.WEIGHT_FILES}, finished DESC) WHERE {lease_ram.READING}")
            db.execute("""CREATE INDEX IF NOT EXISTS host_ram_peak ON jobs(
                json_extract(job,'$.host_ram_profile'), finished DESC)
                WHERE state='succeeded' AND json_extract(result,'$.host_ram_peak_mib') IS NOT NULL""")
            db.execute("""CREATE TABLE IF NOT EXISTS worker_peaks (
                scope TEXT, worker TEXT, kind TEXT, model TEXT, config TEXT, input_class TEXT,
                peak REAL, PRIMARY KEY(scope,worker))""")
            db.execute("""CREATE INDEX IF NOT EXISTS worker_peak_cohort
                ON worker_peaks(kind,model,config,input_class)""")
            db.execute("""CREATE TABLE IF NOT EXISTS step_observations (
                scope TEXT PRIMARY KEY, kind TEXT, model TEXT, config TEXT, input_class TEXT,
                warm INTEGER, seconds REAL, peak REAL, fault TEXT)""")
            db.execute("""CREATE INDEX IF NOT EXISTS step_cohort
                ON step_observations(kind,model,config,input_class,warm) WHERE fault IS NULL""")
            db.execute("""CREATE INDEX IF NOT EXISTS by_step_scope ON jobs(json_extract(job,'$.step_scope'))
                WHERE json_extract(job,'$.step_scope') IS NOT NULL""")
            # Runs whose peak covers the whole process. Workers once recorded only torch's allocated memory, so an old
            # peak counts only when the queue shows that it is the driver's own reading of a ComfyUI graph.
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='whole_peaks'").fetchone():
                # SQLite otherwise commits the marker before importing any observations.
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS whole_peaks (scope TEXT PRIMARY KEY)")
                db.execute("""INSERT OR IGNORE INTO whole_peaks SELECT o.scope FROM step_observations o JOIN jobs j
                    ON json_extract(j.job,'$.step_scope')=o.scope AND json_extract(j.job,'$.step_scope') IS NOT NULL
                    WHERE o.peak IS NOT NULL AND json_extract(j.result,'$.cold_peak_mib')=o.peak""")

    def record_workers(self, scope, identity, peaks):
        with self._db(True) as db:
            db.executemany("INSERT OR REPLACE INTO worker_peaks VALUES(?,?,?,?,?,?,?)",
                           [(scope, worker, *identity, mib) for worker, mib in peaks.items()])

    def record_step(self, scope, identity, warm, seconds, peak, fault, *, peak_key=None):
        with self._db(True) as db:
            db.execute("INSERT OR IGNORE INTO step_observations VALUES(?,?,?,?,?,?,?,?,?)",
                       (scope, *identity, warm, seconds, peak, fault))
            if peak is not None:
                db.execute("INSERT OR IGNORE INTO whole_peaks VALUES(?)", (scope,))
                if peak_key is not None and fault is None:
                    db.execute("CREATE TABLE IF NOT EXISTS step_peaks "
                               "(scope TEXT PRIMARY KEY, kind TEXT, model TEXT, peak_key TEXT, peak REAL)")
                    db.execute("INSERT OR IGNORE INTO step_peaks VALUES(?,?,?,?,?)",
                               (scope, peak_key[0], peak_key[1], peak_key[2], peak))

    def step_leases(self, scope):
        with self._db() as db:
            return [json.loads(row["result"]) for row in db.execute(
                "SELECT result FROM jobs WHERE json_extract(job,'$.step_scope')=? AND result IS NOT NULL",
                (scope,))]

    def record_reads(self, samples):
        with self._db(True) as db:
            db.executemany("INSERT OR REPLACE INTO reads VALUES(?,?)",
                           [(path, _encode(sample)) for path, sample in samples.items()])

    def _snapshot(self, loaded=None):
        if self.folder.name == "cpu":
            return {"source": "cpu", "models": ()}, ()
        if loaded is None:
            snapshot = residency.observe(self.home, self.server.PORT)
        else:
            snapshot = {"source": "worker", "models": list(loaded)}
        with self._db() as db:
            if snapshot is None:
                snapshot = _last_success(db)
            samples = {row["path"]: json.loads(row["sample"]) for row in db.execute("SELECT * FROM reads")}
        return snapshot, samples

    @contextlib.contextmanager
    def _db(self, write=False):
        try:
            with contextlib.closing(sqlite3.connect(self.path, timeout=10)) as db, db:
                db.row_factory = sqlite3.Row
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        except sqlite3.DatabaseError as exc:
            if (getattr(exc, "sqlite_errorcode", 0) & 255) not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
                raise
            raise sqlite3.DatabaseError(
                f"Cannot read queue {self.path}: {exc}. Once all workers and servers are idle, "
                "restore a backup or move the database and its sidecars aside. "
                "Then ./art queue list creates an empty queue. Recover unfinished runs from their manifests."
            ) from exc

    def submit(self, job, priority=CALLER_PRIORITY):
        import host_info

        if lease_ram.queue_policy(self.home).get("state") == "paused":
            raise RuntimeError("Shared Artpipe queue is paused for maintenance. Try again after it reopens.")
        if type(priority) is not int:
            raise ValueError("priority must be an integer")
        if not isinstance(job, dict) or not isinstance(job.get("resources", {}), dict):
            raise ValueError("Job and resources must be JSON objects")
        job = {**job, "checkout": str(paths.code_root)}
        weights = job.get("weights", {})
        if not isinstance(weights, dict) or any(type(n) is not int or n <= 0 for n in weights.values()):
            raise ValueError("Expected model weight paths mapped to byte sizes")
        if "client" in job:
            client = job["client"]
            if (not isinstance(client, dict) or not isinstance(client.get("host"), str)
                    or type(client.get("pid")) is not int or client["pid"] <= 0):
                raise ValueError("Expected a local client with a host and PID")
        need = job.get("resources", {}).get("vram_mib")
        if need is not None and (type(need) not in (int, float) or not math.isfinite(need) or need < 0):
            raise ValueError("vram_mib must be a nonnegative number")
        ram = job.get("resources", {}).get("ram_mib")
        if ram is not None and (type(ram) not in (int, float) or not math.isfinite(ram) or ram < 0):
            raise ValueError("ram_mib must be a nonnegative number")
        fit = gpu_admission.fit(job, job.get("device_capacity"))
        if fit.get("blocked_reason") == "exceeds_total_vram":
            raise gpu_admission.InsufficientVRAM(fit, job["resources"])
        if priority == 0:
            job = dict(job, priority=priority)  # Distinguish an explicit zero from a legacy caller.
        self._leave_other_cards(job)
        key = uuid.uuid4().hex
        profile, less, more = lease_ram.profile(job), None, None
        learned = None
        total = host_info._physical_ram_mib()
        host_key, sized = lease_ram.host_profile(job)
        if not job.get("comfy_maintenance"):
            with contextlib.suppress(sqlite3.Error), ram_readings(self.home, self.path) as queues:
                learned = lease_ram.host_peak(queues, host_key)
                if not job.get("transient"):
                    less, more = lease_ram.lower(queues, job, profile), lease_ram.higher(queues, job, profile)
        with self._db(True) as db:
            if not job.get("comfy_maintenance"):
                job = dict(job, host_ram_profile=host_key, host_ram_mib=total, host_ram_sized=sized)
                measured = lease_ram.peak_for(db, profile) or 0
                resources = dict(job.get("resources", {}))
                beside, step = resources.pop("ram_beside_mib", None), resources.pop("ram_step_mib", 0)
                own = resources.pop("ram_own_mib", None) or 0
                floor = resources.pop("ram_floor_mib", None) or 0      # what this kind of step was itself measured to take
                if job.get("transient"):
                    # A transient worker is measured whole. Use the machine's corroborated reading
                    # for this profile when present; otherwise use the central estimate in lease_ram.
                    basis = lease_ram.MEASURED if measured > own else lease_ram.helper_basis(job)
                    own = max(own, measured, lease_ram.helper_mib(job) or 0)
                    if not own:
                        own = lease_ram.reservation(job)
                    if (ram or 0) > own:
                        basis = lease_ram.ESTIMATED
                    amount = max(ram or 0, own) + (beside or 0)
                else:       # a call inside a long step reserves its own need and what that step holds, else the whole step's figure
                    given = max(ram or 0, own) + beside if beside is not None and own else max(ram or 0, own, step) or ram_reservation(job)
                    less, more = ((found[0] + (beside or 0), found[1]) if found else None for found in (less, more))
                    amount, basis = lease_ram.settle(given, less, more, floor=floor)
                    if basis != lease_ram.ESTIMATED:
                        measured = amount - (beside or 0)       # memory that the server held, none of it file pages
                if job.get("port") and (from_file := lease_ram.file_mib(job, amount, measured + (beside or 0))):
                    resources["ram_file_mib"] = from_file
                if floor:
                    job["host_ram_floor_mib"] = floor
                if beside:
                    job["host_ram_beside_mib"] = beside
                job = lease_ram.use_host_peak(dict(job, resources=dict(resources, ram_mib=amount, ram_basis=basis)), learned)
                if version := lease_ram.WORK_VERSION.get(job.get("model")):
                    job["ram_version"] = version
                if profile is not None:
                    job["ram_profile"] = profile
                if place := self._take_place(db, job, priority):
                    return place
                if cannot := lease_ram.impossible(job, total):
                    raise lease_ram.InsufficientRAM(cannot)
            submitted = self.clock()
            task, host = job.get("task"), (job.get("client") or {}).get("host")
            if isinstance(task, str) and task and host:
                for row in db.execute("""SELECT job,state,submitted FROM jobs WHERE claimed IS NULL
                                         AND state IN ('queued','blocked','cancelled')
                                         AND submitted >= ? ORDER BY seq DESC""",
                                      (submitted - REPLACE_WINDOW,)):
                    old = json.loads(row["job"])
                    if (old.get("task") == task and (old.get("client") or {}).get("host") == host
                            and owner_exited(old.get("client"))):
                        submitted = min(submitted, row["submitted"])
            db.execute("""INSERT INTO jobs(id,job,priority,state,submitted)
                          VALUES(?,?,?,'queued',?)""", (key, _encode(job), priority, submitted))
        return key

    def _refresh_host_peak(self, db, row, job):
        key = job.get("host_ram_profile")
        if not key:
            return job
        with contextlib.suppress(sqlite3.Error), ram_readings(self.home, self.path) as queues:
            current = lease_ram.use_host_peak(job, lease_ram.host_peak(queues, key))
            if current != job:
                db.execute("UPDATE jobs SET job=? WHERE id=?", (_encode(current), row["id"]))
            return current
        return job

    def _keep_place(self, db, row, job, now):
        """Hold the card for the next step of a run whose lease just ended, as a ticket that this step takes over.

        Only while others wait, and only if a step as long as this one still fits into KEEP_CARD_SECONDS. Clients of older versions
        know the nomination and wait as well, at most until it ends."""
        seconds = now - row["claimed"]
        spent = (job.get("kept") or {}).get("spent", 0) + seconds
        if (not job.get("followed_by") or not job.get("client") or spent + seconds > KEEP_CARD_SECONDS or row["cancel_requested"]
                or not db.execute("SELECT 1 FROM jobs WHERE state IN ('queued','blocked') LIMIT 1").fetchone()):
            return
        # Without `root` nobody looks for this ticket in the manifest of the run.
        place = {field: job[field] for field in ("model", "weights", "ram_weights", "port", "shape", "name", "manifest", "owner", "client", "resources")
                 if field in job}
        place["checkout"] = job.get("checkout", job.get("root"))
        place.update(step=job["followed_by"], kept={"spent": spent, "last": seconds, "until": now + KEEP_SECONDS, "server": self._server(job)})
        key = uuid.uuid4().hex
        db.execute("INSERT INTO jobs(id,job,priority,state,submitted) VALUES(?,?,?,'queued',?)",
                   (key, _encode(place), row["priority"], row["submitted"]))
        first = _ready(db, now)[0]
        if first["id"] == key:
            db.execute("INSERT OR REPLACE INTO handoff VALUES(1,?,?)", (key, now + KEEP_SECONDS))

    def _take_place(self, db, job, priority):
        """Turn the place that was left for this very step into its ticket, or give it back. Returns the ticket or None.

        It may need no more main memory, which the cards share. Whether the video memory is enough is seen when it is claimed, as for
        every job: if not, it steps back and the others go on."""
        now = self.clock()
        for row in db.execute("SELECT * FROM jobs WHERE state='queued' AND json_extract(job,'$.kept.until') IS NOT NULL").fetchall():
            place = json.loads(row["job"])
            if place["client"] != job.get("client") or not _owns_ticket(place):
                continue
            more = job["resources"]["ram_mib"] - place["resources"]["ram_mib"]
            if (place["kept"]["until"] > now and row["priority"] == priority
                    and place["step"] == job.get("step") and self._same_work(place, job)
                    and more < lease_ram.ROUND_MIB      # estimates of the same work differ by a few MiB
                    and place["kept"]["spent"] + self._usual_seconds(db, job, place["kept"]["last"]) <= KEEP_CARD_SECONDS):
                db.execute("UPDATE jobs SET job=? WHERE id=?", (_encode(dict(job, kept={field: place["kept"].get(field) for field in ("spent", "server")})), row["id"]))
                db.execute("UPDATE handoff SET until=? WHERE id=?", (now + KEEP_SECONDS, row["id"]))   # its first claim may take seconds
                return row["id"]
            self._give_back(db, row["id"], now)
        return None

    @staticmethod
    def _usual_seconds(db, job, last):
        """How long such a step usually has the card, by earlier leases of this shape, else by its estimate, else as long as the one before."""
        rows = db.execute(f"""SELECT job,usage,claimed,finished FROM jobs WHERE {lease_ram.READING}
                              AND {lease_ram.WEIGHT_FILES}=json(?) ORDER BY finished DESC LIMIT 100""",
                          (json.dumps(lease_ram.weight_files(job) or {}, separators=(",", ":")),)).fetchall()
        history = lease_eta.History(rows)
        usual = history.interval(job, True) or history.interval(job, False)
        return usual[1] if usual else last

    @staticmethod
    def _same_work(before, job):
        """Whether both steps of a run load the same weight files. A file that is not pinned leaves that unknown, which counts as no."""
        files = lease_ram.weight_files(job)
        return bool(files) and files == lease_ram.weight_files(before) and all(
            before.get(field) == job.get(field) for field in ("manifest", "model", "weights", "port"))

    def _server(self, job):
        """The process that serves this job's port, with its start time, and the MiB it holds. None when it is unknown."""
        import comfy_memory

        pid = job.get("port") and comfy_server.server_pid(self.home, job["port"])
        held = pid and comfy_memory.held_mib(pid)
        return {"process": owner(pid), "mib": held} if held else None

    def _left_for(self, job):
        """MiB of this job's model that this card's server still holds from the step before. It needs them again, not once more: like for a
        running job, only what is missing up to its reserve has still to come free.

        Only when it is certain, else nothing: both steps ran on the main server, it is the same process, the prompt of the step before is the
        last one it ran, and it holds as much as then. The caller holds render.lock, so nobody else of the queue uses it. Asks the server."""
        import comfy_memory

        then = (job.get("kept") or {}).get("server")
        if not then or job.get("lane") != "main" or job["port"] != self.server.PORT:
            return 0
        with self._db() as db:
            before = db.execute("SELECT job,state,prompt_id FROM jobs WHERE claimed IS NOT NULL ORDER BY claimed DESC,seq DESC LIMIT 1").fetchone()
        last = json.loads(before["job"]) if before else {}
        if (not before or before["state"] != "succeeded" or not before["prompt_id"] or last.get("lane") != "main"
                or last.get("followed_by") != job.get("step") or not self._same_work(last, job)):
            return 0
        try:
            ran = list(self.server.api("/history?max_items=1", timeout=1))
        except Exception:  # noqa: BLE001 - a server that does not tell is counted in full
            return 0
        now = self._server(job)
        if ran != [before["prompt_id"]] or not now or now["process"] != then["process"] or now["mib"] < then["mib"] - lease_ram.ROUND_MIB:
            return 0
        return int(max(0, min(now["mib"] - comfy_memory.SERVER_REST_MIB, sum(lease_ram.weight_files(job).values()) / 2**20)))

    @staticmethod
    def _give_back(db, key, now, *, late=False):
        """End a place that nobody took. The row of a step that took it in the meantime has no `until` any more and stays."""
        db.execute("""UPDATE jobs SET state='cancelled',finished=?,result=? WHERE id=? AND state='queued'
                      AND json_extract(job,'$.kept.until') IS NOT NULL AND (NOT ? OR json_extract(job,'$.kept.until')<=?)""",
                   (now, _encode({"reason": "place_given_back"}), key, late, now))

    def leave_place(self, client, manifest=None):
        """Give back the place that this process, or any runner of this run, still holds on this card."""
        with self._db() as db:
            held = [row["id"] for row in db.execute("SELECT id,job FROM jobs WHERE state='queued' AND json_extract(job,'$.kept.until') IS NOT NULL")
                    if _owns_ticket(job := json.loads(row["job"]))
                    and (job["client"] == client or manifest and job.get("manifest") == manifest)]
        if held:
            with self._db(True) as db:
                for key in held:
                    self._give_back(db, key, self.clock())

    def _leave_other_cards(self, job):
        """A run that goes on with another card needs its place on the others no more."""
        root = self.home / "data/artpipe"
        for path in (root / "broker.sqlite3", *root.glob("cuda-[0-9]*/broker.sqlite3")) if job.get("client") else ():
            if path != self.path and path.is_file():
                other = Broker.__new__(Broker)
                other.path, other.clock = path, self.clock
                with contextlib.suppress(sqlite3.Error):
                    other.leave_place(job["client"], job.get("manifest"))

    @staticmethod
    def _row(db, key):
        row = db.execute("SELECT * FROM jobs WHERE id=?", (key,)).fetchone()
        if not row:
            raise ValueError(f"No such queue job {key}")
        return row

    def _try_lock(self, *, shared=False):
        if self._lock:
            return False
        lock = contextlib.ExitStack()
        try:
            options = {"shared": True} if shared else {}
            lock.enter_context(file_lock(self.folder / "render.lock", blocking=False, **options))
        except BlockingIOError:
            return False
        self._lock = lock
        return True

    def close(self):
        """Release the OS lock. Unfinished leases remain durable for reconciliation."""
        if self._lock:
            self._lock.close()
            self._lock = self._token = None

    def _refresh(self):
        self._prune()
        if self._try_lock():
            try:
                self.recover_locked()
            finally:
                self.close()

    def status(self, id):
        self._refresh()
        with self._db() as db:
            data = _public(self._row(db, id))
            if id in _parked(db):
                data["state"] = "parked"
        if data["state"] == "queued":
            data["usage"] = {"residency": residency.cost(data["job"], *self._snapshot())}
        return data

    def queued(self, id):
        """Cheap cancellation check while another process holds render.lock."""
        with self._db() as db:
            return self._row(db, id)["state"] in ("queued", "blocked")

    def spent(self, id):
        """Whether the turn of this ticket was taken already."""
        with self._db() as db:
            return self._row(db, id)["claimed"] is not None

    def unfinished_jobs(self):
        """Read ticket identities without pruning, recovering or interrupting workers."""
        with self._db() as db:
            return [(row["id"], json.loads(row["job"])) for row in db.execute(
                "SELECT id,job FROM jobs WHERE finished IS NULL")]

    def list(self, *, history=False):
        self._refresh()
        where = "" if history else "WHERE finished IS NULL"
        with self._db() as db:
            rows = [_public(row) for row in db.execute(
                f"SELECT * FROM jobs {where} ORDER BY priority DESC,seq")]
            parked = _parked(db)
        for row in rows:
            if row["id"] in parked:
                row["state"] = "parked"
        snapshot, samples = self._snapshot()
        self.residency = {k: v for k, v in snapshot.items() if k != "files"}
        if "files" in snapshot:
            self.residency["file_rss_mib"] = {k: round(v / 2**20, 2) for k, v in snapshot["files"].items()}
        for row in rows:
            if row["state"] == "queued":
                row["usage"] = {"residency": residency.cost(row["job"], snapshot, samples)}
        return rows

    def _prune(self):
        # Generic submissions may outlive their producer. Only local runners
        # that have to execute their own graph are tied to a waiting PID.
        with self._db() as db:
            expired = [r for r in db.execute("SELECT id,job FROM jobs WHERE state IN ('queued','blocked')")
                       if owner_exited(json.loads(r["job"]).get("client"))]
            late = [r["id"] for r in db.execute("SELECT id FROM jobs WHERE state='queued' AND json_extract(job,'$.kept.until')<=?", (self.clock(),))]
        if late:
            with self._db(True) as db:
                for key in late:
                    self._give_back(db, key, self.clock(), late=True)
        if expired:
            with self._db(True) as db:
                db.executemany("""UPDATE jobs SET state='cancelled',finished=?,result=?
                                  WHERE id=? AND state IN ('queued','blocked')""",
                               [(self.clock(), _encode({"reason": "client_exited"}), r["id"]) for r in expired])
            for row in expired:
                _interrupted(json.loads(row["job"]), row["id"], "Runner exited while queued")

    def recover_locked(self, *, offline_maintenance=False):
        """Called only while holding render.lock. No transaction spans an HTTP request."""
        with self._db() as db:
            active = db.execute("SELECT * FROM jobs WHERE state IN (?,?,?)", ACTIVE).fetchall()
        return all(self._recover(row, offline_maintenance) for row in active)

    def _end_orphans(self):
        """End a local worker only while its same lease and kernel lock still agree."""
        with self._db() as db:
            rows = db.execute("""SELECT id,token,job,process FROM jobs
                                 WHERE state IN ('leased','running') AND prompt_id IS NULL""").fetchall()
        seen, now = {}, time.monotonic()
        for row in rows:
            process = json.loads(row["process"] or "null")
            job = json.loads(row["job"])
            if (not process or not job.get("transient")
                    or job.get("lease_pid_space") != callers._space() or not job.get("lease_pid_space")
                    or not any(callers.exited(caller) for caller in job.get("callers", ()))
                    or owner_exited(process)):
                continue
            key = (row["id"], row["token"])
            seen[key] = self._orphans.get(key, now)
            if now - seen[key] < ORPHAN_SECONDS:
                continue
            # Before signaling, prevent a healthy helper from finishing or taking a new lease.
            with self._db(True) as db:
                current = self._row(db, row["id"])
                if (current["token"] == row["token"] and current["state"] in ("leased", "running")
                        and current["prompt_id"] is None and current["process"] == row["process"]
                        and _holds_flock(self.folder / "render.lock", process["pid"])):
                    _stop_orphan(process)
        self._orphans = seen

    def _recover(self, row, offline_maintenance):
        parent_exited = owner_exited(json.loads(row["process"]))
        if (row["state"] != "waiting" and row["deadline"] is not None and row["deadline"] > self.clock()
                and not parent_exited):
            return False
        job, prompt = json.loads(row["job"]), row["prompt_id"]
        guardian = json.loads(row["usage"] or "{}").get("room_guardian")
        if guardian and not owner_exited(guardian):
            return False
        child = json.loads(row["usage"] or "{}").get("sandbox_child")
        if child and not owner_exited(child):
            if parent_exited:
                _stop_orphan(child)
            if not owner_exited(child):
                return False
        if child:
            prompt = None  # The private process and its prompt are gone.
        state, result = "failed", {"error": "worker exited"}
        if any(callers.exited(caller) for caller in job.get("callers", ())):
            result = {"error": "caller exited"}
        if prompt:
            if "port" in job and job["port"] != self.server.PORT:
                return False
            try:
                status, _ = self.server.prompt_state(prompt)
                if status in ("running", "pending"):
                    if row["state"] != "waiting":
                        with self._db(True) as db:
                            db.execute("UPDATE jobs SET state='waiting',deadline=NULL WHERE id=? AND token=?",
                                       (row["id"], row["token"]))
                    return False
                if status == "success":
                    result = {"prompt_id": prompt, "reconciled": True}
                    shape = job.get("shape")
                    if job.get("manifest") and isinstance(shape, dict) and shape.get("kind") == "mesh":
                        # This ticket covers a single prompt. Never run another
                        # client's Blender under the card lock, or wait on its
                        # manifest guard while it collects the finished mesh.
                        result.update(reconciled=False, collect=job["manifest"])
                    elif job.get("manifest"):
                        if any(self.server.queue().values()):
                            return False
                        from comfy_reconcile import reconcile
                        try:
                            result.update(reconcile(Path(job.get("root", paths.code_root)),
                                                    job["manifest"], prompt_id=prompt))
                        except (ValueError, OSError, RuntimeError) as exc:
                            # A finished prompt is never resubmitted, even if the
                            # saved graph or output is missing or has changed.
                            result = {"prompt_id": prompt, "error": str(exc)}
                    state = "failed" if "error" in result else "succeeded"
                elif row["cancel_requested"]:
                    state, result = "cancelled", {"prompt_id": prompt}
                else:
                    state = "failed" if status == "error" else "unknown"
                    result = {"prompt_id": prompt, "prompt_status": status}
            except comfy_server.OFFLINE:
                # A stopped-server installation can repair the faulted endpoint. Keep its
                # prompt fenced for normal GPU work until the server can answer again.
                return offline_maintenance and row["state"] == "waiting"
        elif not job.get("client") and row["state"] == "leased":
            # Only an unstarted, unbound job can be claimed again.
            state, result = "queued", None
        if state in ("failed", "unknown", "cancelled"):
            _interrupted(job, row["id"], result.get("error", f"Prompt {prompt} is {state}"))
        with self._db(True) as db:
            db.execute("""UPDATE jobs SET state=?,result=?,finished=?,deadline=NULL,token=NULL
                          WHERE id=? AND token=?""",
                       (state, _encode(result), None if state == "queued" else self.clock(),
                        row["id"], row["token"]))
            _wake_waiters(db, row["id"])
        return True

    def previous_graph_prompt(self, job):
        """A matching immediately preceding main-server lease, without a liveness inference."""
        if (job.get("lane") != "main" or not job.get("weights")
                or not job.get("gpu_model_key") or not job.get("gpu_config_key")):
            return None
        with self._db() as db:
            row = db.execute("""SELECT job,state,prompt_id FROM jobs WHERE claimed IS NOT NULL
                                ORDER BY claimed DESC,seq DESC LIMIT 1""").fetchone()
        if not row or row["state"] != "succeeded" or not row["prompt_id"]:
            return None
        prior = json.loads(row["job"])
        fields = ("lane", "port", "gpu_model_key", "weights")
        if all(prior.get(field) == job.get(field) for field in fields):
            return row["prompt_id"]
        return None

    def graph_evidence(self, model, config, *, peak_config=None):
        with self._db() as db:
            seen = db.execute("SELECT 1 FROM gpu_facts WHERE model=? AND peak IS NOT NULL LIMIT 1",
                              (model,)).fetchone()
            row = db.execute("SELECT peak,fault FROM gpu_facts WHERE model=? AND config=?",
                             (model, config)).fetchone()
            peak = db.execute("SELECT peak FROM gpu_facts WHERE model=? AND config=?",
                              (model, peak_config or config)).fetchone()
        return {"measured": bool(seen), "peak": peak["peak"] if peak else None,
                "fault": row["fault"] if row else None}

    def graph_start_floor(self, config):
        """Least observed free VRAM at a successful start of this exact main-server graph."""
        with self._db() as db:
            return db.execute("""SELECT min(json_extract(usage,'$.free_vram_mib')) FROM jobs
                                 WHERE state='succeeded'
                                 AND json_extract(job,'$.gpu_config_key')=?
                                 AND json_extract(job,'$.lane')='main'
                                 AND coalesce(json_extract(result,'$.lane'),'main')='main'
                                 AND coalesce(json_extract(usage,'$.comfy_cache_credit_mib'),0)=0
                                 AND json_extract(usage,'$.free_vram_mib')>0""", (config,)).fetchone()[0]

    def _healthy_after_fault(self):
        with self._db() as db:
            paused = db.execute("SELECT detail FROM gpu_pause WHERE slot=1").fetchone()
        if not paused:
            return True
        try:
            stats = self.server.api("/system_stats", timeout=3)
            system = stats.get("system", {})
            identity = system.get("argv") or ()
            if (not identity or not system.get("pytorch_version") or not stats.get("devices")
                    or any(self.server.queue().values())):
                return False
        except comfy_server.OFFLINE:
            return False
        with self._db(True) as db:
            db.execute("DELETE FROM gpu_pause WHERE slot=1")
        return True

    def claim(self, worker, free_vram_mib, loaded_models):
        """Choose one job on the local GPU. Bound runners supply {name, job_id} to claim only their own."""
        import comfy_memory
        if lease_ram.queue_policy(self.home).get("state") == "paused":
            return None
        cpu = self.folder.name == "cpu"
        target = worker.get("job_id") if isinstance(worker, dict) else None
        name = worker["name"] if isinstance(worker, dict) else worker
        # Whoever was handed a ticket claims it for the client that waits for the answer, and may hold the model already.
        handed = isinstance(worker, dict) and worker.get("ticket")
        already = handed and comfy_memory.held_mib(os.getpid()) or 0
        with self._db() as db:
            handoff = _nomination(db, self.clock())
            stalled = self._row(db, target) if target else None
            parked = target in _parked(db)
            target_job = json.loads(stalled["job"]) if stalled else {}
            maintenance = target_job.get("comfy_maintenance")
            paused = db.execute("SELECT 1 FROM gpu_pause").fetchone()
        if parked:
            with self._db(True) as db:
                db.execute("DELETE FROM parked WHERE id=?", (target,))
        if stalled and stalled["state"] in ("blocked", "queued"):
            self._note_ask(target, target_job, json.loads(stalled["usage"] or "{}"))
        if self._token is not None:
            return None
        if target and handoff and handoff["id"] != target and not (maintenance and paused):
            # The nominated caller will check current headroom before granting a lease.
            return None
        if target and not paused and (budget := gpu_admission.shared_budget(target_job)):
            lease = self._claim_shared(name, target, target_job, budget)
            if lease:
                return lease
        if not self._try_lock():
            self._end_orphans()
            return None
        try:
            offline_maintenance = False
            if maintenance == "offline_install":
                with self._db() as db:
                    offline_maintenance = bool(db.execute("SELECT 1 FROM gpu_pause").fetchone())
            if not self.recover_locked(offline_maintenance=offline_maintenance):
                return None
            paused = not cpu and (offline_maintenance or not self._healthy_after_fault())
            if paused and target and not maintenance:
                return None
            self._prune()
            self._over = self._finished_prompts()
            if callable(free_vram_mib):
                if target and not paused:
                    with self._db(True) as db:
                        self._wake_shared_ram(db)
                        now = self.clock()
                        expired = db.execute("SELECT 1 FROM handoff WHERE until <= ?", (now,)).fetchone()
                        state = self._row(db, target)["state"]
                        if state == "blocked" or (state == "queued" and not expired):
                            ready = _ready(db, now)
                            if ready and ready[0]["id"] != target:
                                # An admission probe may unload ComfyUI. Let the selected job check fit.
                                self._nominate(db, ready[0], now)
                                return None
                free_vram_mib = free_vram_mib()
            if target and not paused and not cpu:
                asked = self._ram_asked
                self._release_ram(target_job, already or self._left_for(target_job))
                if not already and self._ram_asked == asked:    # else the server may just be giving the model back
                    already = self._left_for(target_job)
                if json.loads(stalled["usage"] or "{}").get("ram_alone_for", 0) >= RAM_ALONE_SMALL_SECONDS:
                    self._release_beside()
            snapshot, samples = self._snapshot(loaded_models)
            with self._admission() as db:
                if lease_ram.queue_policy(self.home).get("state") == "paused":
                    return None
                now = self.clock()
                blocked = db.execute(
                    "SELECT * FROM jobs WHERE state='blocked' AND (? IS NULL OR id=?)",
                    (target, target))
                for pending in blocked.fetchall():
                    job = json.loads(pending["job"])
                    if (target is None and job.get("client")) or (paused and not job.get("comfy_maintenance")):
                        continue
                    usage = json.loads(pending["usage"] or "{}")
                    if (usage.get("blocked_reason") == "out_of_memory_after_retry"
                            and now < usage.get("retry_after", 0)
                            and usage.get("retry_capacity") == gpu_admission.capacity_key(free_vram_mib)):
                        continue
                    db.execute("UPDATE jobs SET state='queued' WHERE id=?", (pending["id"],))
                db.execute("DELETE FROM parked WHERE id NOT IN (SELECT id FROM jobs WHERE state='queued')")
                expired = db.execute("SELECT id FROM handoff WHERE until <= ?", (now,)).fetchone()
                if expired:
                    db.execute("DELETE FROM handoff")
                    if expired["id"] != target:
                        db.execute("""INSERT OR IGNORE INTO parked SELECT id FROM jobs
                                      WHERE id=? AND state='queued'""", (expired["id"],))
                if target is None:
                    # Unbound submissions are serviced by any generic worker.
                    for pending in db.execute("""SELECT id,job FROM jobs WHERE state='queued'
                                                 AND id IN (SELECT id FROM parked)""").fetchall():
                        if not json.loads(pending["job"]).get("client"):
                            db.execute("DELETE FROM parked WHERE id=?", (pending["id"],))
                if not paused:
                    _wake_fitting_aged(db, now, free_vram_mib)
                    self._wake_shared_ram(db)
                ready = _ready(db, now)
                if paused:
                    allowed = ("offline_install",) if offline_maintenance else ("offline_install", "sandbox_canary")
                    ready = [row for row in ready if json.loads(row["job"]).get("comfy_maintenance") in allowed]
                if snapshot["source"] == "server_mappings" and not _shared_view(ready):
                    snapshot = _last_success(db)
                row = ready[0] if ready else None
                if not row:
                    return None
                if target and row["id"] != target:
                    self._nominate(db, row, now)
                    return None
                job = json.loads(row["job"])
                if job.get("client") and (not target or job["client"] != owner() and not handed):
                    return None
                job = self._refresh_host_peak(db, row, job)
                db.execute("DELETE FROM handoff")
                token, now = uuid.uuid4().hex, self.clock()
                usage = self._vram_fit(job, free_vram_mib)
                if usage.get("blocked_reason") == "exceeds_total_vram":
                    raise gpu_admission.InsufficientVRAM(usage, job["resources"])
                previous = json.loads(row["usage"] or "{}")
                if (previous.get("blocked_reason") == "insufficient_available_vram"
                        and usage["fits_vram"] is not True):
                    if usage["fits_vram"] is None:
                        usage = previous
                    usage["blocked_reason"] = "insufficient_available_vram"
                if usage.get("blocked_reason") == "insufficient_available_vram":
                    usage["vram_blocked_since"] = previous.get("vram_blocked_since", now)
                if usage.get("blocked_reason"):
                    for key in ("ram_blocked_since", "ram_turn_since", "ram_fits_since", "ram_asked"):
                        if key in previous:
                            usage[key] = previous[key]
                    db.execute("UPDATE jobs SET state='blocked',usage=? WHERE id=?",
                               (_encode(usage), row["id"]))
                    return None
                since = previous.get("ram_blocked_since", now)
                alone_for = _alone_for(previous, now)
                reason, alone, note = self._ram_check(job, waited=alone_for, already=already)
                if not reason and (reason := self._ram_turn(_turn_since(previous, now), now, job_id=row["id"])):
                    alone = False
                if reason:
                    if alone and alone_for >= RAM_GIVE_UP_SECONDS:
                        raise lease_ram.InsufficientRAM(f"This job waited alone for {RAM_GIVE_UP_SECONDS // 60} minutes without fitting. {reason}")
                    usage.update(blocked_reason="shared_ram", reason=reason, ram_blocked_since=since, ram_asked=now,
                                 **{k: previous[k] for k in ("ram_turn_since", "ram_fits_since") if k in previous})
                    if alone:
                        usage.update(ram_alone_for=alone_for, ram_alone_seen=now)
                    db.execute("UPDATE jobs SET state='blocked',usage=? WHERE id=?", (_encode(usage), row["id"]))
                    return None
                if note:
                    usage["ram_note"] = note
                if since < now:
                    usage["ram_waited_seconds"] = round(now - since, 1)
                usage["residency"] = residency.cost(job, snapshot, samples)
                lease = self._grant(db, row["id"], name, token, now, usage)
            self._token = token
            return lease
        finally:
            if self._token is None:
                self.close()

    @contextlib.contextmanager
    def _admission(self):
        # Serialize only the fit check and commit across cards, never the render.
        root = self.home / "data/artpipe"
        with file_lock(root / "admit.lock"), self._db(True) as db:
            yield db

    def _note_ask(self, key, job, usage):
        """Write down that a job which waits for main memory still asks, and since when it could start. A job whose turn has ended
        begins its RAM_TURN_SECONDS anew. This runs before the card is looked at, so a busy card does not make it look silent."""
        now = self.clock()
        asked, fits = usage.get("ram_asked"), usage.get("ram_fits_since")
        if usage.get("blocked_reason") != "shared_ram" or asked is not None and now - asked < RAM_LOOK_SECONDS:
            return
        change = {"ram_asked": now}
        if self._turn_over(usage, now):
            change.update(ram_turn_since=now, ram_fits_since=None)
        elif fits is None and now - _turn_since(usage, now) >= RAM_TURN_SECONDS:
            with self._db() as db:
                running = db.execute("SELECT * FROM jobs WHERE state IN (?,?,?)", ACTIVE).fetchall()
            if not self._ram_wait(job, running, waited=RAM_ALONE_SECONDS):
                change["ram_fits_since"] = now
        with self._db(True) as db:
            db.execute("UPDATE jobs SET usage=json_patch(usage,?) WHERE id=? AND state IN ('blocked','queued')",
                       (_encode(change), key))

    @staticmethod
    def _turn_over(usage, now):
        """Whether a waiting job lost its turn: its program is silent, or it did not start although there was enough memory."""
        asked, fits = usage.get("ram_asked"), usage.get("ram_fits_since")
        return asked is None or now - asked > RAM_ASK_SECONDS or fits is not None and now - fits > RAM_START_SECONDS

    def _ram_turn(self, since, now, *, job_id=None):
        """Why this job lets another one go first, on this card or another: one that has waited long for main memory would never get it
        while other jobs start one after the other. Across both cards together, the longest waiting one gets the next free window.

        Only a job that can start once the running ones have ended holds the others back. Where even that is not enough,
        because programs outside the queue hold the memory, waiting would help nobody and the others go on. The turn also has an end,
        so a program that lives but no longer asks cannot keep the cards idle (`_turn_over`)."""
        coming, best = None, None
        for row in self._peers(self.home, None, ("blocked", "queued")):
            if job_id is not None and row["id"] == job_id:
                continue
            usage = json.loads(row["usage"] or "{}")
            job = json.loads(row["job"])
            waits = _turn_since(usage, None)
            if (usage.get("blocked_reason") != "shared_ram" or waits is None or self._turn_over(usage, now)
                    or usage.get("ram_alone_for", 0) > RAM_ALONE_SECONDS + RAM_LOOK_SECONDS      # it had its turn: the memory is held outside
                    or now - waits < RAM_TURN_SECONDS or owner_exited(job.get("client"))):
                continue
            if waits > since or (waits == since and (job_id is None or row["id"] >= job_id)):
                continue
            coming = self._ram_coming() if coming is None else coming
            file_pages = (job.get("resources") or {}).get("ram_file_mib", 0)
            if ram_reservation(job) - file_pages > coming:
                continue
            cand = (waits, row["id"], row["card"], job.get("name") or job.get("step") or job.get("model") or row["id"])
            if best is None or cand[:2] < best[:2]:
                best = cand
        if best is None:
            return None
        _, _, card, name = best
        return (f"Waiting so that {name} on {card} gets its turn: it has waited for main RAM for more than "
                f"{RAM_TURN_SECONDS // 60} minutes.")

    def _ram_coming(self):
        """MiB of main RAM that are free once every running job of all cards has ended. Without a reading nothing speaks against it."""
        import host_info
        free = host_info._physical_ram_mib(available=True)
        if free is None:
            return float("inf")
        held = {}
        for row in self._peers(self.home, None):
            child = self._working_child(row)
            if row["id"] in self._over or not row["prompt_id"] and owner_exited(json.loads(row["process"])):
                if not child or owner_exited(child):
                    continue
            job = json.loads(row["job"])
            pid, taken = self._held_ram(self.home, row, job, child)
            held[pid] = max(held.get(pid, 0), taken or 0)       # two leases on one server hold its memory once
        # Admission holds the cross-card lock. Unloading idle servers is probed separately and may overlap this memory.
        return max(0, free + sum(held.values()) - lease_ram.headroom(host_info._physical_ram_mib(), self.home))

    @staticmethod
    def _peers(home, own, states=ACTIVE):
        """The active leases of the other cards, and the place that a run holds between two steps: its server still has the memory.
        Without `own` those of every card."""
        for path in _ram_paths(home):
            if path == own or not path.is_file():
                continue
            with contextlib.closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=10)) as other:
                other.row_factory = sqlite3.Row
                try:
                    card = Broker._card(path.parent)
                    place = " OR state='queued' AND json_extract(job,'$.kept.until')>?" if states == ACTIVE else ""
                    rows = other.execute(f"SELECT ? AS card,id,job,coalesce(process,json_extract(job,'$.client')) AS process,prompt_id,state,"
                                         f"usage FROM jobs WHERE state IN ({','.join('?' * len(states))}){place}",
                                         (card, *states, *([time.time()] if place else ()))).fetchall()
                except sqlite3.OperationalError as exc:
                    if not _missing_table(exc, "jobs"):     # the other card's first client is just creating it
                        raise
                    continue
            yield from rows

    def _finished_prompts(self):
        """Leases of other cards that nobody works on any more, although their prompt was never collected.

        Only a client of that card tidies its queue. Without this, a dead one would hold our jobs back for good.
        Called outside of transactions, because it asks the other server."""
        over = set()
        for row in self._peers(self.home, self.path):
            port = json.loads(row["job"]).get("port")
            if not row["prompt_id"] or not port or row["state"] != "waiting" and not owner_exited(json.loads(row["process"])):
                continue
            try:
                queue = self.server.api("/queue", port=port, timeout=1)
            except ConnectionRefusedError:
                over.add(row["id"])     # the server is gone and its memory with it
                continue
            except comfy_server.OFFLINE:
                continue
            if not any(item[1] == row["prompt_id"] for item in queue["queue_running"] + queue["queue_pending"]):
                over.add(row["id"])
        return frozenset(over)

    def _wake_shared_ram(self, db):
        """Give a job that waited for RAM its old place in the queue as soon as it fits."""
        for row in db.execute("""SELECT id,job,usage FROM jobs WHERE state='blocked'
                                 AND json_extract(usage,'$.blocked_reason')='shared_ram'""").fetchall():
            usage, now = json.loads(row["usage"]), self.clock()
            reason = (self._ram_wait(json.loads(row["job"]), waited=_alone_for(usage, now))
                      or self._ram_turn(_turn_since(usage, now), now, job_id=row["id"]))
            if not reason:
                db.execute("UPDATE jobs SET state='queued' WHERE id=?", (row["id"],))
            elif reason != usage.get("reason"):
                db.execute("UPDATE jobs SET usage=json_set(usage,'$.reason',?) WHERE id=?", (reason, row["id"]))

    @staticmethod
    def _card(folder):
        return folder.name.replace("-", ":") if folder.name.startswith("cuda-") or folder.name == "cpu" else "cuda:0"

    def _vram_fit(self, job, capacity):
        card = self._card(self.folder)
        sampled = capacity.get("card") if isinstance(capacity, dict) else None
        if card != "cpu" and sampled is not None and sampled != card:
            return {"fits_vram": False, "blocked_reason": "wrong_vram_card", "sampled_card": sampled,
                    "reason": f"Waiting for VRAM on {card}. The memory reading was for {sampled}."}
        return gpu_admission.fit(job, capacity)

    @staticmethod
    def _working_child(row):
        usage = json.loads(row["usage"] or "{}")
        return usage.get("room_guardian") or usage.get("sandbox_child")

    @staticmethod
    def _held_ram(home, row, job, child):
        """(process, MiB) that already left the available RAM for this lease. (None, None) counts in full."""
        import comfy_memory
        if child:
            measure = lease_ram.tree_mib if job.get("kind") == "room" else comfy_memory.held_mib
            return child["pid"], measure(child["pid"])
        if job.get("transient") and not job.get("port"):
            process = json.loads(row["process"])
            if process["host"] == socket.gethostname():
                pid = process["pid"]
                return pid, lease_ram.tree_mib(pid) if job.get("cpu_work") else comfy_memory.held_mib(pid)
            return None, None
        # A server's older cache belongs to nobody until this lease has sent its prompt.
        if not home or not (row["prompt_id"] or (job.get("kept") or {}).get("until")) or not job.get("port"):
            return None, None
        pid = comfy_server.server_pid(home, job["port"])
        held = comfy_memory.held_mib(pid) if pid else None
        if held and not row["prompt_id"]:       # a kept place: only the server its step ran on, and no more than it held then
            then = job["kept"].get("server")
            held = min(held, then["mib"]) if then and then["process"] == owner(pid) else 0
        return pid, max(0, held - comfy_memory.SERVER_REST_MIB) if held else held   # the server itself is no part of a job's need

    def _ram_check(self, job, local=(), *, waited=0, already=0):
        return self.ram_check(job, (*local, *self._peers(self.home, self.path)), self._over,
                              card=self._card(self.path.parent), home=self.home, waited=waited, already=already)

    def _ram_wait(self, job, local=(), *, waited=0, already=0):
        return self._ram_check(job, local, waited=waited, already=already)[0]

    def _release_ram(self, job, already=0):
        """Let this card's own idle ComfyUI give back its models when only they make a job wait for another card.

        Nothing is credited: the check that follows reads what is really free, so two cards cannot count the same
        memory. The caller holds render.lock."""
        def releasable(short):
            if time.monotonic() - self._ram_asked >= 5:
                self._ram_asked = time.monotonic()
                if callable(getattr(self.server, "releasable_ram_mib", None)) and self.server.releasable_ram_mib() >= short:
                    self.server.unload_own()
            return False

        self.ram_wait(job, self._peers(self.home, self.path), self._over, releasable=releasable, home=self.home,
                      already=already)

    def _release_beside(self):
        """Ask the idle ComfyUI of every other card to give back its models: only jobs of its own card do that otherwise, and what our own
        servers keep is no reason to end a job. Every other render.lock is held meanwhile, so no job there loses a model."""
        import comfy_memory

        if time.monotonic() - self._beside_asked < 30:
            return
        self._beside_asked = time.monotonic()
        root = self.home / "data/artpipe"
        others = [p for p in (root, *root.glob("cuda-[0-9]*")) if p != self.folder and (p / "broker.sqlite3").is_file()]
        with contextlib.ExitStack() as held:
            try:
                for folder in others:
                    held.enter_context(file_lock(folder / "render.lock", blocking=False))
            except BlockingIOError:
                return
            for record in (self.home / "output").glob("comfyui*.lock"):
                name = record.stem.removeprefix("comfyui").removeprefix("-") or "8188"
                if not name.isdigit() or (port := int(name)) == self.server.PORT:
                    continue
                pid = comfy_server.server_pid(self.home, port)
                if not pid or not comfy_memory.offloaded_mib(pid):
                    continue
                with contextlib.suppress(OSError, ValueError, KeyError, RuntimeError):
                    queue = self.server.api("/queue", port=port, timeout=1)
                    if not queue["queue_running"] and not queue["queue_pending"]:
                        self.server.api("/free", {"unload_models": True, "free_memory": True}, port=port, timeout=5)

    @staticmethod
    def ram_wait(job, peers, over=(), **options):
        return Broker.ram_check(job, peers, over, **options)[0]

    @staticmethod
    def ram_check(job, peers, over=(), *, card="this card", releasable=None, home=None, waited=0, already=0):
        """Explain the same shared RAM check for the broker and doctor: (why it waits or None, whether no other job holds memory,
        what to say when it starts with less than its figure).

        With `home`, a peer counts only with what it has not taken yet: what it holds is missing from the available RAM.
        `releasable(short)` tells whether an idle server would give back that many MiB before the job starts.
        `already` MiB of the need are in the process that will do the work, `waited` is how long it has waited with no other job.
        Beside others a job waits for its whole reservation. Alone it waits only a short time for more than what was measured."""
        import host_info
        reserved = pending = 0
        holders, held = [], {}
        for row in peers:
            prior = json.loads(row["job"])
            child = Broker._working_child(row)
            if row["id"] in over or not row["prompt_id"] and owner_exited(json.loads(row["process"])):
                if not child or owner_exited(child):
                    continue
            amount = lease_ram.peer_reservation(prior)
            peer = row["card"] if "card" in row.keys() else card
            name = prior.get("name") or prior.get("step") or prior.get("model") or row["id"]
            if prior.get("comfy_maintenance"):
                return f"Waiting for maintenance on {peer} to finish.", False, None
            pid, taken = Broker._held_ram(home, row, prior, child)
            taken = min(held.setdefault(pid, taken or 0), amount)  # two leases never count the same memory
            held[pid] -= taken
            holders.append(f"{name} on {peer} ({amount} MiB reserved{f', {taken} MiB of it in use' if taken else ''})")
            reserved += amount
            pending += amount - taken
        total = host_info._physical_ram_mib() or 0
        rest = lease_ram.headroom(total, home)
        own_reservation = ram_reservation(job)
        alone = not reserved
        from_file = ((job.get("resources") or {}).get("ram_file_mib") or 0) if alone else 0
        charge = max(0, own_reservation - from_file)
        need = max(0, charge - already)
        basis = (job.get("resources") or {}).get("ram_basis")
        said = f" ({basis})" if basis else ""
        available = host_info._physical_ram_mib(available=True)
        where = f" for {', '.join(holders)}" if holders else ""
        waiting = f"Waiting for main memory on {card}{where} because this step reserves {need} MiB of RAM{said}"
        if job.get("comfy_maintenance"):
            return (None, True, None) if alone else (f"Waiting for active work on {card}{where} before maintenance.", False, None)
        if total and reserved + charge + rest > total:
            return (f"{waiting} and leases plus headroom would reserve {reserved + charge + rest} MiB "
                    f"({total} MiB installed, {rest} MiB headroom)."), alone, None
        grace = RAM_ALONE_SECONDS if total >= 24576 else RAM_ALONE_SMALL_SECONDS
        warmup = lease_ram.minimum_available(job) if not alone or waited < grace else 0
        if available is None:
            return f"{waiting} and available main RAM is unknown.", alone, None
        short = pending + max(need + rest, warmup) - available
        if short > 0 and not (releasable and releasable(short)):
            return (f"{waiting} and main RAM is {short} MiB short ({available} MiB available, "
                    f"{rest} MiB headroom)."), alone, None
        note = f"{from_file} MiB of mapped weights can be reclaimed separately." if from_file and available < own_reservation else None
        return None, alone, note

    @staticmethod
    def ram_peers(home):
        """One snapshot for all the steps or alternatives in a single answer."""
        try:
            return list(Broker._peers(home, gpu_cards.folder(home) / "broker.sqlite3"))
        except sqlite3.Error:
            return []

    @staticmethod
    def mark_ram_waits(home, rows, *, peers=None):
        if peers is None:
            peers = Broker.ram_peers(home)
        card = Broker._card(gpu_cards.folder(home))
        spare = functools.cache(comfy_server.releasable_ram_mib)
        for row in rows:
            if row["verdict"] == "never":
                continue
            cpu = row["vram_mib"] == 0 and not row.get("uses_card")
            followup = row.get("own_model_followup")
            main_amount = (followup.get("main_drafts_ram_mib")
                           if isinstance(followup, dict) and followup.get("fits") and followup.get("main_drafts_ram_mib")
                           else row.get("ram_reservation_mib", row["ram_mib"]))
            if cpu and not main_amount:
                continue
            job = {"resources": {"ram_mib": main_amount, "vram_mib": row["vram_mib"], "ram_basis": row.get("ram_basis", lease_ram.ESTIMATED)}}
            if reason := Broker.ram_wait(job, peers, card="cpu" if cpu else card, home=home,
                                         releasable=None if cpu else lambda short: spare() >= short):
                if row["verdict"] == "here" and row.get("reason"):
                    if reason in row["reason"]:
                        continue
                    reason = row["reason"].rstrip(".") + ". " + reason
                row.update(verdict="here", reason=reason)
                continue
            if isinstance(followup, dict) and followup.get("fits") and followup.get("ram_mib") and row["verdict"] == "now":
                f_job = {"resources": {"ram_mib": followup["ram_mib"], "vram_mib": followup.get("vram_mib") or 0,
                                       "ram_file_mib": followup.get("ram_file_mib", 0),
                                       "ram_basis": lease_ram.ESTIMATED}}
                if f_reason := Broker.ram_wait(f_job, peers, card=card, home=home, releasable=lambda short: spare() >= short):
                    followup["fits"] = False
                    followup["reason"] = f_reason
                    if main_amount is not None:
                        row["ram_mib"] = main_amount
                        if "ram_reservation_mib" in row:
                            row["ram_reservation_mib"] = main_amount
                    note = (f"the pass with the picture's own model will be left out on this machine "
                            f"at this moment ({f_reason})")
                    row["reason"] = f"{row['reason']}; {note}" if row.get("reason") else note

    def _grant(self, db, key, name, token, now, usage):
        job = json.loads(self._row(db, key)["job"])
        job["lease_pid_space"] = callers._space()
        db.execute("""UPDATE jobs SET state='leased',attempts=attempts+1,worker=?,
                      process=?,token=?,deadline=?,claimed=?,usage=?,result=NULL,job=? WHERE id=?""",
                   (name, _encode(owner()), token, now + self.ttl, now, _encode(usage), _encode(job), key))
        return dict(_public(self._row(db, key)), token=token)

    def _claim_shared(self, name, target, job, budget):
        if job["client"] != owner() or not self._try_lock(shared=True):
            return None
        try:
            self._prune()
            # Skip the driver call when a different ready ticket is ahead.
            with self._db() as db:
                ready = _ready(db, self.clock())
                if not ready or ready[0]["id"] != target:
                    return None
                if db.execute("SELECT count(*) FROM jobs WHERE state IN (?,?,?)", ACTIVE).fetchone()[0] >= 2:
                    return None
            capacity = gpu_admission.physical_sample()
            if not capacity:
                return None
            if self._vram_fit(job, capacity).get("blocked_reason") == "wrong_vram_card":
                return None
            with self._admission() as db:
                if lease_ram.queue_policy(self.home).get("state") == "paused":
                    return None
                now = self.clock()
                _wake_fitting_aged(db, now, capacity)
                ready = _ready(db, now)
                if (not ready or ready[0]["id"] != target
                        or db.execute("SELECT 1 FROM gpu_pause").fetchone()):
                    return None
                active = db.execute("SELECT * FROM jobs WHERE state IN (?,?,?)", ACTIVE).fetchall()
                if len(active) >= 2:
                    return None
                reserved = 0
                if active:
                    prior = active[0]
                    process = json.loads(prior["process"])
                    usage = json.loads(prior["usage"] or "{}")
                    if (not usage.get("shared_gpu") or usage.get("shared_device") != capacity["device"]
                            or prior["state"] != "running" or (prior["deadline"] or 0) <= now
                            or prior["cancel_requested"] or process == owner() or owner_exited(process)):
                        return None
                    reserved = usage["shared_reserved_mib"]
                row = self._row(db, target)
                since = _turn_since(json.loads(row["usage"] or "{}"), now)
                job = self._refresh_host_peak(db, row, json.loads(row["job"]))
                if (not gpu_admission.shared_fit(budget, capacity, reserved) or self._ram_wait(job, active)
                        or self._ram_turn(since, now, job_id=target)):
                    return None
                db.execute("DELETE FROM handoff")
                usage = gpu_admission.fit(job, capacity)
                usage.update(shared_gpu=True, shared_device=capacity["device"], shared_reserved_mib=budget)
                if active:
                    usage["shared_peer"] = active[0]["id"]
                token = uuid.uuid4().hex
                lease = self._grant(db, target, name, token, now, usage)
            self._token = token
            return lease
        finally:
            if self._token is None:
                self.close()

    @staticmethod
    def _nominate(db, row, now):
        db.execute("""INSERT INTO handoff VALUES(1,?,?) ON CONFLICT(slot) DO UPDATE
                      SET id=excluded.id, until=excluded.until
                      WHERE handoff.until <= ? OR NOT EXISTS
                      (SELECT 1 FROM jobs WHERE id=handoff.id AND state='queued')""",
                   (row["id"], now + HANDOFF_SECONDS, now))

    def _check(self, db, lease):
        row = self._row(db, lease["id"])
        if (self._token != lease["token"] or row["token"] != self._token
                or row["deadline"] is None or row["deadline"] <= self.clock()
                or json.loads(row["process"]) != owner()):
            raise StaleLease("Stale GPU lease")
        return row

    def heartbeat(self, lease, usage):
        with self._db(True) as db:
            row = self._check(db, lease)
            data = json.loads(row["usage"])
            usage = dict(usage)
            if usage.pop("prompt_completed", False):
                data.pop("prompt_id", None)
                data.pop("client_prompt_id", None)
            for field in ("prompt_id", "client_prompt_id"):
                if field in usage and field in data and usage[field] != data[field]:
                    raise ValueError("Cannot replace a live prompt")
            data.update(usage)
            # Persist the intended ID before POST. Older servers may return
            # their own ID, which becomes authoritative on acknowledgement.
            prompt = data.get("prompt_id") or data.get("client_prompt_id")
            db.execute("""UPDATE jobs SET usage=?,prompt_id=?,state='running',deadline=? WHERE id=?""",
                       (_encode(data), prompt, self.clock()+self.ttl, row["id"]))
            return bool(row["cancel_requested"])

    def finish(self, lease, result):
        try:
            with self._db(True) as db:
                row = self._check(db, lease)
                state = "succeeded" if result.get("ok", True) else "failed"
                job = json.loads(row["job"])
                model, config = job.get("gpu_model_key"), job.get("gpu_config_key")
                peak = result.get("cold_peak_mib") if state == "succeeded" else None
                fault = result.get("device_fault")
                if model and config and peak is not None:
                    db.execute("""INSERT INTO gpu_facts VALUES(?,?,?,NULL)
                                  ON CONFLICT(model,config) DO UPDATE SET
                                  peak=max(excluded.peak,coalesce(gpu_facts.peak,0))""",
                               (model, job.get("gpu_peak_key", config), peak))
                if model and config and fault:
                    db.execute("""INSERT INTO gpu_facts VALUES(?,?,NULL,?)
                                  ON CONFLICT(model,config) DO UPDATE SET fault=excluded.fault""",
                               (model, config, fault))
                if fault:
                    db.execute("INSERT OR REPLACE INTO gpu_pause VALUES(1,?)", (fault,))
                if row["cancel_requested"] and state == "failed":
                    state = "cancelled"
                child = json.loads(row["usage"] or "{}").get("sandbox_child")
                waiting = (result.get("waiting") and row["prompt_id"]) or (child and not owner_exited(child))
                if waiting:
                    db.execute("UPDATE jobs SET state='waiting',deadline=NULL WHERE id=?",
                               (row["id"],))
                elif "retry_capacity" in result:
                    usage = json.loads(row["usage"])
                    usage.update(blocked_reason="out_of_memory_after_retry",
                                 retry_capacity=result["retry_capacity"],
                                 retry_after=self.clock() + OOM_RETRY_SECONDS)
                    db.execute("""UPDATE jobs SET state='blocked',usage=?,prompt_id=NULL,
                                  deadline=NULL,token=NULL WHERE id=?""", (_encode(usage), row["id"]))
                else:
                    if result.get("lane"):
                        job["lane"] = result["lane"]
                    db.execute("""UPDATE jobs SET state=?,job=?,result=?,finished=?,deadline=NULL,token=NULL
                                  WHERE id=?""", (state, _encode(job), _encode(result), self.clock(), row["id"]))
                if not waiting:
                    _wake_waiters(db, row["id"])
                    now = self.clock()
                    ready = _ready(db, now)
                    peer = _peer_turn(ready, row)
                    if peer is None and state == "succeeded":
                        self._keep_place(db, row, job, now)
                        ready = _ready(db, now)
                    if peer is not None or ready:
                        self._nominate(db, peer if peer is not None else ready[0], now)
        finally:
            if self._token == lease["token"]:
                self.close()

    def has_waiters(self):
        self._prune()
        with self._db() as db:
            return db.execute("SELECT 1 FROM jobs WHERE state='queued' LIMIT 1").fetchone() is not None

    def cancel(self, id, *, checkout=None, other_project=False):
        """An explicit checkout can narrow the request, never grant another project's authority."""
        if other_project:
            _confirm_cancel(id)
        with self._db(True) as db:
            row = self._row(db, id)
            job = json.loads(row["job"])
            if not other_project and (not _owns_ticket(job) or checkout is not None and Path(checkout) != paths.code_root):
                raise TicketOwnershipError(
                    f"Ticket ownership could not be verified for this checkout. To cancel this specific ticket manually, "
                    f"run ./art queue cancel {id} --other-project in a local terminal and type the full ticket ID.")
            if row["state"] in ("leased", "running") and json.loads(row["usage"] or "{}").get("shared_gpu"):
                # A direct worker acknowledges at its next safe boundary. Its lock and
                # reservation remain in force until it exits the operation.
                db.execute("UPDATE jobs SET cancel_requested=1 WHERE id=?", (id,))
                return False
            if row["state"] in ("queued", "blocked", "leased"):
                db.execute("UPDATE jobs SET state='cancelled',finished=?,token=NULL,deadline=NULL WHERE id=?",
                           (self.clock(), id))
                if row["state"] == "leased":
                    _wake_waiters(db, id)
                return True
            if row["finished"] is not None or not row["prompt_id"]:
                return False
        # The server performs the running/pending check and cancel by this
        # exact ID atomically. Never fall back to /interrupt or queue clear.
        if "port" in job and job["port"] != self.server.PORT:
            return False
        key = quote(row["prompt_id"], safe="")
        response = self.server.api("/api/jobs/" + key + "/cancel", {})
        if response.get("cancelled"):
            with self._db(True) as db:
                db.execute("UPDATE jobs SET cancel_requested=1 WHERE id=? AND token=?", (id, row["token"]))
            return True
        return False

"""Best-effort Linux file-cache warming for local model loaders."""

from contextlib import contextmanager
import ctypes
import errno
from functools import lru_cache
import json
import mmap
import os
from pathlib import Path
import socket
import stat
import sys
import time

from host_info import _physical_ram_mib

MIB = 2**20
BLOCK_BYTES = 16 * MIB
MERGE_GAP_BYTES = 2 * MIB
PRESSURE_CHECK_BYTES = 64 * MIB
REST_MIB = 4096
WEIGHT_SUFFIXES = {".safetensors", ".gguf", ".pth", ".ckpt", ".bin", ".onnx"}
_RESIDENT_BIT = bytes(1 if (i & 1) else 0 for i in range(256))


def available_mib():
    return (_physical_ram_mib(available=True) or 0) - REST_MIB


@lru_cache(maxsize=64)
def drive_identity(device, filesystem):
    """Use the parent block device for partitions, or the shared filesystem ID."""
    label = f"{os.major(device)}:{os.minor(device)}"
    sysfs = Path("/sys/dev/block")
    block = sysfs / label
    try:
        if not block.exists():
            # Btrfs can report a synthetic st_dev for a subvolume. Its mount
            # source still identifies the block device and is shared by binds.
            for row in Path("/proc/self/mountinfo").read_text().splitlines():
                location, _, mount = row.partition(" - ")
                source_path = mount.split()[1]
                if location.split()[2] != label or not source_path.startswith("/dev/"):
                    continue
                source = os.stat(source_path)
                if stat.S_ISBLK(source.st_mode):
                    block = sysfs / f"{os.major(source.st_rdev)}:{os.minor(source.st_rdev)}"
                    break
        disk = block.resolve(strict=True)
        return "disk-" + (disk.parent.name if (disk / "partition").is_file() else disk.name)
    except (OSError, IndexError, ValueError):
        return f"fs-{filesystem}"


@contextmanager
def drive_reader(file):
    """Serialize warming on the model drive across projects and bind views."""
    fd = file.fileno()
    identity = drive_identity(os.fstat(fd).st_dev, os.fstatvfs(fd).f_fsid)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as lock:
        address = f"\0artpipe-weight-cache-{identity}"
        while True:
            try:
                lock.bind(address)
                break
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                if available_mib() <= 0:
                    yield False
                    return
                time.sleep(.1)
        yield True


def _mincore_flags(file, size):
    """Return 1-byte-per-page flags (0 = missing, 1 = resident) without faulting pages."""
    pages = ctypes.create_string_buffer((size + mmap.PAGESIZE - 1) // mmap.PAGESIZE)
    with mmap.mmap(file.fileno(), size, access=mmap.ACCESS_COPY) as mapping:
        address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        mincore = ctypes.CDLL(None, use_errno=True).mincore
        if mincore(ctypes.c_void_p(address), ctypes.c_size_t(size), pages):
            raise OSError(ctypes.get_errno(), "mincore")
    return pages.raw.translate(_RESIDENT_BIT)


def uncached_runs(file, size, *, merge_gap=MERGE_GAP_BYTES):
    """Return coalesced `(start, end)` byte stretches of missing pages.

    Resident gaps smaller than `merge_gap` (default 2 MiB) are merged so nearby
    missing pages are warmed in larger sequential reads; resident stretches of
    `merge_gap` or more are skipped.
    """
    if size <= 0:
        return []
    flags = _mincore_flags(file, size)
    page_size = mmap.PAGESIZE
    n_pages = len(flags)
    runs = []
    pos = 0
    while True:
        start_p = flags.find(b"\x00", pos)
        if start_p < 0:
            break
        end_p = flags.find(b"\x01", start_p)
        if end_p < 0:
            end_p = n_pages
        start = start_p * page_size
        end = min(size, end_p * page_size)
        if runs and start - runs[-1][1] < merge_gap:
            runs[-1] = (runs[-1][0], end)
        else:
            runs.append((start, end))
        pos = end_p
    return runs


def uncached_bytes(file, size):
    """Inspect residency without faulting file pages into memory."""
    if size <= 0:
        return 0
    return min(size, _mincore_flags(file, size).count(b"\x00") * mmap.PAGESIZE)


def warm(locations):
    """Read only missing stretches of pinned weight files before a GPU lease."""
    if not sys.platform.startswith("linux"):
        return 0
    remaining = available_mib()
    if remaining <= 0:
        return 0
    paths = []
    for location in map(Path, locations):
        try:
            index = location / "model.safetensors.index.json"
            single = location / "model.safetensors"
            if single.is_file():
                paths.append(single)
            elif index.is_file():
                shards = json.loads(index.read_text())["weight_map"].values()
                paths.extend(location / name for name in sorted(shards)
                             if Path(name).name == name and name.endswith(".safetensors"))
            elif location.is_dir():
                paths.extend(sorted(location.glob("*.safetensors")))
            elif location.suffix in WEIGHT_SUFFIXES:
                paths.append(location)
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            continue
    read = 0
    buffer = None
    view = None
    for path in dict.fromkeys(paths):
        try:
            if not path.is_file():
                continue
            with path.open("rb", buffering=0) as file:
                size = os.fstat(file.fileno()).st_size
                missing = uncached_bytes(file, size) if size else 0
                if not missing or missing > remaining * MIB:
                    continue
                with drive_reader(file) as acquired:
                    if not acquired:
                        return read
                    missing = uncached_bytes(file, size)
                    if not missing or missing > min(remaining, available_mib()) * MIB:
                        continue
                    runs = uncached_runs(file, size) if missing < size else [(0, size)]
                    if not runs:
                        runs = [(0, size)]
                    remaining -= (missing + MIB - 1) // MIB
                    if buffer is None:
                        buffer = bytearray(BLOCK_BYTES)
                        view = memoryview(buffer)
                    check_after = read + PRESSURE_CHECK_BYTES
                    for start, end in runs:
                        file.seek(start)
                        left = end - start
                        while left > 0:
                            chunk = min(left, len(buffer))
                            count = file.readinto(view[:chunk])
                            if not count:
                                break
                            read += count
                            left -= count
                            if read >= check_after:
                                if available_mib() <= 0:
                                    return read
                                check_after = read + PRESSURE_CHECK_BYTES
        except MemoryError:
            return read
        except (OSError, AttributeError, ValueError, OverflowError):
            continue
    return read

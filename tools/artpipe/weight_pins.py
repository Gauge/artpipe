"""Share digest evidence for installed model files across commands and runs."""

from contextlib import ExitStack, suppress
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from paths import contained
from render_lock import file_lock
from step_cache import digest


_WINDOWS = os.name == "nt"


def _identity(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _open_identity(path, info):
    handle = _identity(info)
    name = _identity(path.stat())
    # Windows path stat can report creation time where fstat reports change
    # time. Keep both in the receipt, but compare device, file ID and revision
    # metadata when checking that the path still names the open file.
    if _WINDOWS and handle[:-1] == name[:-1]:
        return [*handle, name[-1]]
    if not _WINDOWS and handle == name:
        return handle
    raise ValueError(f"Model changed during verification: {path}")


def _observe(path):
    if _WINDOWS:
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            return info, _open_identity(path, info)
    info = path.stat()
    return info, _identity(info)


def _receipt(home, path):
    return contained(home, f"data/artpipe/cache/weight-pins/{digest(str(path))}.json")


def _read(home, path, receipt, identity, expected):
    try:
        saved, actual = json.loads(receipt.read_text(encoding="utf-8"))
        if saved == identity and isinstance(actual, str) and re.fullmatch(r"[0-9a-f]{64}", actual):
            return actual
    except (OSError, TypeError, ValueError):
        pass
    if expected is not None and not _WINDOWS:
        # Older install dry-runs recorded a successful digest by touching a file.
        legacy = digest([str(path), expected, *identity])
        if contained(home, f"data/artpipe/cache/install-pins/{legacy}").is_file():
            return expected
    return None


def _write(receipt, identity, actual):
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=receipt.parent, encoding="utf-8", delete=False) as stream:
            tmp = Path(stream.name)
            json.dump([identity, actual], stream)
        tmp.replace(receipt)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def has_pin(home, path, expected):
    """Check for current digest evidence without reading the model file."""
    try:
        path = path.resolve(strict=True)
        info, identity = _observe(path)
        return (stat.S_ISREG(info.st_mode)
                and _read(home, path, _receipt(home, path), identity, expected) == expected)
    except (OSError, ValueError):
        return False


def cached_digest(home, path):
    """Return a recorded digest for the current file identity without reading its content."""
    try:
        path = path.resolve(strict=True)
        info, identity = _observe(path)
        if stat.S_ISREG(info.st_mode):
            return _read(home, path, _receipt(home, path), identity, None)
    except (OSError, ValueError):
        pass
    return None


def file_digest(home, path, *, expected=None, force=False):
    """Return the digest and size for the current file revision.

    Callers still check their own expected digest and size. A failed cache write
    can cost a repeated read, but does not prevent verification.
    """
    path = path.resolve(strict=True)
    receipt = _receipt(home, path)
    if not force:
        info, before = _observe(path)
        if stat.S_ISREG(info.st_mode):
            actual = _read(home, path, receipt, before, expected)
            if actual is not None and _observe(path)[1] == before:
                return actual, info.st_size
    with ExitStack() as stack:
        # Each miss checks again under a per-path lock so overlapping runs can
        # share one full read. Read-only installations can still hash directly.
        with suppress(OSError):
            stack.enter_context(file_lock(receipt.with_suffix(".lock"), track=False))
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Expected a regular weight file: {path}")
            before = _open_identity(path, info) if _WINDOWS else _identity(info)
            actual = None if force else _read(home, path, receipt, before, expected)
            cached = actual is not None
            if not cached:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if _open_identity(path, os.fstat(stream.fileno())) != before:
                raise ValueError(f"Model changed during verification: {path}")
        if not cached:
            with suppress(OSError):
                _write(receipt, before, actual)
        return actual, info.st_size

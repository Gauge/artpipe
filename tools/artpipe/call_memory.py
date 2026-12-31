"""Small bounded in-memory lookup table keyed by the full content of inputs.

Never writes to disk, never grows past a shared byte budget (`SHARED_POOL`, 256 MB)
or per-memory entry limit, hashes the complete byte content of arrays/images and
scalar parameters, and clones mutable results on both store and lookup so callers
cannot corrupt cached entries.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import math
import struct
import sys
import threading
from typing import Any

_MISSING = object()
_PACK_LEN = struct.Struct("!Q").pack
_PACK_F64 = struct.Struct("!d").pack
_PACK_I64 = struct.Struct("!q").pack
DEFAULT_POOL_BYTES = 256 * 1024 * 1024


def _update_hash(h: hashlib._Hash, value: Any) -> None:
    if value is None:
        h.update(b"N")
        return
    t = type(value)
    if t is bool:
        h.update(b"B1" if value else b"B0")
        return
    if t is int:
        h.update(b"I")
        raw = str(value).encode("ascii")
        h.update(_PACK_LEN(len(raw)))
        h.update(raw)
        return
    if t is float:
        h.update(b"F")
        if math.isnan(value):
            h.update(b"nan")
        else:
            h.update(_PACK_F64(0.0 if value == 0.0 else value))
        return
    if t is str:
        raw = value.encode("utf-8")
        h.update(b"S")
        h.update(_PACK_LEN(len(raw)))
        h.update(raw)
        return
    if t is bytes or t is bytearray:
        h.update(b"Y")
        h.update(_PACK_LEN(len(value)))
        h.update(value)
        return
    if t is tuple or t is list:
        h.update(b"T" if t is tuple else b"L")
        h.update(_PACK_LEN(len(value)))
        for item in value:
            _update_hash(h, item)
        return
    if t is dict:
        h.update(b"D")
        h.update(_PACK_LEN(len(value)))
        for k in sorted(value.keys(), key=lambda x: (type(x).__qualname__, repr(x))):
            _update_hash(h, k)
            _update_hash(h, value[k])
        return
    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        if isinstance(value, np_mod.ndarray):
            if value.dtype.hasobject:
                raise TypeError("Object-dtype numpy arrays are not supported as content keys")
            arr = np_mod.ascontiguousarray(value)
            dtype_b = arr.dtype.str.encode("ascii")
            h.update(b"A")
            h.update(_PACK_LEN(len(dtype_b)))
            h.update(dtype_b)
            h.update(_PACK_LEN(arr.ndim))
            for dim in arr.shape:
                h.update(_PACK_I64(dim))
            if arr.size:
                h.update(memoryview(arr).cast("B"))
            return
        if isinstance(value, np_mod.generic):
            _update_hash(h, value.item())
            return
    pil_mod = sys.modules.get("PIL.Image")
    if pil_mod is not None and isinstance(value, pil_mod.Image):
        mode_b = value.mode.encode("ascii")
        h.update(b"P")
        h.update(_PACK_LEN(len(mode_b)))
        h.update(mode_b)
        h.update(_PACK_I64(value.width))
        h.update(_PACK_I64(value.height))
        h.update(value.tobytes())
        return
    raise TypeError(f"Unsupported key value type: {t.__module__}.{t.__qualname__}")


def content_key(*args: Any, **kwargs: Any) -> bytes:
    """Hash every byte of all positional and keyword arguments into a 32-byte digest."""
    h = hashlib.sha256()
    _update_hash(h, args)
    if kwargs:
        _update_hash(h, kwargs)
    return h.digest()


def _clone(value: Any) -> Any:
    if value is None or type(value) in (bool, int, float, str, bytes):
        return value
    t = type(value)
    if t is tuple:
        return tuple(_clone(v) for v in value)
    if t is list:
        return [_clone(v) for v in value]
    if t is dict:
        return {k: _clone(v) for k, v in value.items()}
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(value, np_mod.ndarray):
        return value.copy()
    pil_mod = sys.modules.get("PIL.Image")
    if pil_mod is not None and isinstance(value, pil_mod.Image):
        return value.copy()
    return value


def _nbytes(value: Any) -> int:
    if value is None or type(value) in (bool, int, float):
        return 32
    t = type(value)
    if t is str:
        return 48 + len(value)
    if t is bytes or t is bytearray:
        return 48 + len(value)
    if t is tuple or t is list:
        return 64 + sum(_nbytes(v) for v in value)
    if t is dict:
        return 128 + sum(_nbytes(k) + _nbytes(v) for k, v in value.items())
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(value, np_mod.ndarray):
        return 128 + int(value.nbytes)
    pil_mod = sys.modules.get("PIL.Image")
    if pil_mod is not None and isinstance(value, pil_mod.Image):
        return 256 + int(value.width) * int(value.height) * max(1, len(value.getbands()))
    return 128


class MemoryPool:
    """Thread-safe shared LRU pool across memories: oldest entry of any leaves first."""

    def __init__(self, max_bytes: int = DEFAULT_POOL_BYTES) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[int, bytes], tuple[BoundedMemory, Any, int]] = OrderedDict()
        self._bytes = 0

    def _get(self, owner: BoundedMemory, key: bytes) -> Any:
        full_key = (id(owner), key)
        with self._lock:
            entry = self._entries.get(full_key)
            if entry is None:
                owner._misses += 1
                return _MISSING
            self._entries.move_to_end(full_key)
            owner._hits += 1
            value = entry[1]
        return _clone(value)

    def _put(self, owner: BoundedMemory, key: bytes, value: Any) -> None:
        if owner.max_entries <= 0 or self.max_bytes <= 0:
            return
        stored = _clone(value)
        size = _nbytes(stored)
        if size > self.max_bytes:
            return
        full_key = (id(owner), key)
        with self._lock:
            old = self._entries.pop(full_key, None)
            if old is not None:
                self._bytes -= old[2]
                owner._count -= 1
                owner._bytes -= old[2]
            while owner._count >= owner.max_entries:
                for k, (ent_owner, _, ev_size) in list(self._entries.items()):
                    if ent_owner is owner:
                        del self._entries[k]
                        self._bytes -= ev_size
                        owner._count -= 1
                        owner._bytes -= ev_size
                        break
                else:
                    break
            while self._entries and self._bytes + size > self.max_bytes:
                _, (ev_owner, _, ev_size) = self._entries.popitem(last=False)
                self._bytes -= ev_size
                ev_owner._count -= 1
                ev_owner._bytes -= ev_size
            self._entries[full_key] = (owner, stored, size)
            self._bytes += size
            owner._count += 1
            owner._bytes += size

    def _clear_owner(self, owner: BoundedMemory) -> None:
        oid = id(owner)
        with self._lock:
            for k in [k for k in self._entries if k[0] == oid]:
                _, _, ev_size = self._entries.pop(k)
                self._bytes -= ev_size
            owner._count = 0
            owner._bytes = 0
            owner._hits = 0
            owner._misses = 0

    def clear(self) -> None:
        with self._lock:
            for owner, _, _ in self._entries.values():
                owner._count = 0
                owner._bytes = 0
            self._entries.clear()
            self._bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"entries": len(self._entries), "bytes": self._bytes, "max_bytes": self.max_bytes}


SHARED_POOL = MemoryPool(max_bytes=DEFAULT_POOL_BYTES)


class BoundedMemory:
    """Thread-safe LRU memory backed by a shared or private `MemoryPool`."""

    def __init__(
        self,
        max_entries: int = 16,
        max_bytes: int | None = None,
        *,
        pool: MemoryPool | None = None,
    ) -> None:
        self.max_entries = max(0, int(max_entries))
        if pool is not None:
            self.pool = pool
        elif max_bytes is not None:
            self.pool = MemoryPool(max_bytes=max_bytes)
        else:
            self.pool = SHARED_POOL
        self._count = 0
        self._bytes = 0
        self._hits = 0
        self._misses = 0

    def get(self, key: bytes) -> Any:
        return self.pool._get(self, key)

    def put(self, key: bytes, value: Any) -> None:
        self.pool._put(self, key, value)

    def clear(self) -> None:
        self.pool._clear_owner(self)

    def stats(self) -> dict[str, int]:
        with self.pool._lock:
            return {
                "entries": self._count,
                "bytes": self._bytes,
                "hits": self._hits,
                "misses": self._misses,
            }


def is_missing(value: Any) -> bool:
    return value is _MISSING

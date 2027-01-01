"""Opt-in snapshots for exact Workbench render and bake inputs."""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import shutil
from socket import gethostname
import struct
import tempfile

from render_lock import file_lock
from step_cache import Cache, _document, key, sha
from workbench import closed


def content_key(operation, models, scripts, options, threads):
    """Key only self-contained GLBs, including the renderer and its inputs."""
    configured = os.environ.get("ARTPIPE_WORKBENCH_CACHE")
    if not configured:
        return None, None
    try:
        inputs = {}
        for name, path in models.items():
            doc = _document(path)
            if not doc or any(row.get("uri") and not row["uri"].startswith("data:")
                              for section in ("buffers", "images") for row in doc.get(section, ())):
                return None, None
            inputs[name] = sha(path)
        blender = closed.blender()
        stat = blender.stat()
        backend = (gethostname(), str(blender), stat.st_ino,
                   stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, threads)
        code = {name: sha(closed.INSIDE / name) for name in scripts}
        cache = Cache(Path(configured).expanduser().resolve())
        return cache, key((operation, options), inputs, {}, code, backend)
    except (OSError, ValueError, TypeError, AttributeError, struct.error):
        return None, None


@contextmanager
def locked(cache, token):
    """Allow one producer for overlapping requests with the same inputs."""
    with ExitStack() as stack:
        if cache is not None:
            try:
                stack.enter_context(file_lock(cache.root / ".round-locks" / f"{token}.lock"))
            except OSError:
                cache = None
        yield cache


def restore(cache, token, targets):
    """Restore a complete snapshot, copying independent output files."""
    try:
        with tempfile.TemporaryDirectory(prefix=".restore-", dir=next(iter(targets.values())).parent) as temp:
            payload = Path(temp) / "payload"
            payload.mkdir()
            if not cache.restore(token, payload, next(iter(targets))):
                return False
            if any(not (payload / name).is_file() for name in targets):
                return False
            for name, path in targets.items():
                (payload / name).replace(path)
            return True
    except (OSError, ValueError):
        return False


def publish(cache, token, targets):
    """Cache a successful render or bake without changing its delivered files."""
    try:
        with tempfile.TemporaryDirectory(prefix=".store-", dir=next(iter(targets.values())).parent) as temp:
            payload = Path(temp)
            for name, path in targets.items():
                shutil.copyfile(path, payload / name)
            cache.publish(token, payload, next(iter(targets)), "workbench")
    except (OSError, ValueError):
        pass

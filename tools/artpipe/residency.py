"""Read-only ComfyUI file mapping evidence and opt-in weight read timings."""

import errno
import json
import mmap
import os
from pathlib import Path
import time

MIB = 2**20


def canonical(path):
    # The shared install also links comfyui/models/<category> into models/.
    return str(path).replace("\\", "/").removeprefix("comfyui/")


def weights(profile, locks):
    import model_profiles
    rows = model_profiles.weight_rows({"selected": profile}, locks)
    return {canonical(row["path"]): row["bytes"] for row in rows}


def voice_weights(name, locks=None):
    """Include the speech tokenizer when measuring a standalone voice worker."""
    if locks is None:
        from model_records import lock_rows
        locks = lock_rows("workflows/artpipe/voice.lock.json")
    return {row["path"]: row["bytes"] for row in locks
            if row["group"] == name + "-voice" and row["path"].endswith(".safetensors")}


def _mapped(stream, home):
    """Count a file once, even if the server mapped it more than once."""
    pages = {}
    key = None
    for line in stream:
        if line.startswith("Rss:") and key:
            pages[key] = max(pages[key], int(line.split()[1]) * 1024)
            key = None
        elif line[0] in "0123456789abcdef":
            key = None
            if not line.rstrip().endswith((".safetensors", ".ckpt", ".gguf", ".pt", ".pth")):
                continue
            path = Path(line.split(None, 5)[-1].strip())
            if path.is_relative_to(home):
                name = canonical(path.relative_to(home))
                if name.startswith("models/"):
                    key = name
                    pages.setdefault(key, 0)
    return pages


def observe(home, port, *, proc=Path("/proc")):
    """Verify an Artpipe-managed or shell-launched server before inspecting its mappings."""
    if not proc.is_dir():
        return None
    base = home / "output" / ("comfyui" if port == 8188 else f"comfyui-{port}")
    for suffix in (".lock", ".pid"):
        try:
            record = json.loads(base.with_suffix(suffix).read_text())
            pid = record["pid"] if suffix == ".lock" else record
            if type(pid) is not int or pid <= 0:
                continue
            folder = proc / str(pid)
            args = (folder / "cmdline").read_bytes().decode().strip("\0").split("\0")
            if (str(home / "comfyui/main.py") not in args
                    or args[args.index("--port") + 1] != str(port)):
                continue
            with (folder / "smaps").open(errors="replace") as stream:
                pages = _mapped(stream, home)
            import model_profiles as profiles
            models = []
            for model, files in profiles.BASE.items():
                names = {"models/" + profiles.FOLDERS[k] + "/" + value for k, value in files.items()}
                if names and names <= pages.keys():
                    models.append(model)
            return {"source": "server_mappings", "pid": pid, "models": models,
                    "files": pages, "observed": time.time()}
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
    return None


def _read(path, direct):
    flags = os.O_RDONLY | (os.O_DIRECT if direct else 0) | getattr(os, "O_BINARY", 0)
    start = time.perf_counter()
    fd = os.open(path, flags)
    try:
        size = os.fstat(fd).st_size
        total = 0
        with mmap.mmap(-1, 4*MIB) as buffer:
            while total < size:
                count = os.readv(fd, [buffer]) if direct else len(os.read(fd, len(buffer)))
                if not count:
                    raise OSError(f"Short read of {path}")
                total += count
        if not size or total != size:
            raise OSError(f"Invalid weight size {path}")
        return {"bytes": size, "seconds": time.perf_counter() - start,
                "io": "direct" if direct else "buffered", "measured": time.time()}
    finally:
        os.close(fd)


def measure(name, locks):
    """Time reads only on explicit request. Never evict pages or change server flags."""
    import model_profiles
    from paths import runtime_path
    paths = voice_weights(name, locks)
    if not paths:
        profile = model_profiles.load(name)
        paths = {r["path"]: r["bytes"] for r in model_profiles.weight_rows({name: profile}, locks)}
    samples = {}
    for key in paths:
        path = runtime_path(key)
        direct = hasattr(os, "O_DIRECT") and hasattr(os, "readv")
        try:
            sample = _read(path, direct)
        except OSError as exc:
            if not direct or exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS):
                raise
            sample = _read(path, False)
        samples[canonical(key)] = sample
    return samples


def cost(job, snapshot, samples):
    """Estimate sequential reads. Mapped files can still page in or move to the GPU."""
    weights = job.get("weights", {})
    files = snapshot.get("files", {})
    mapped = {k for k in weights if k in files}
    warm = bool(job.get("model") and job["model"] in snapshot["models"])
    if weights and snapshot["source"] == "server_mappings":
        warm = len(mapped) == len(weights)
    if job.get("transient"):
        warm, mapped = False, set()
    result = {"reuse": warm, "source": snapshot["source"], "estimated_reload_seconds": None}
    if not weights:
        return result
    size = sum(weights.values())
    missing = {} if warm else {k: n for k, n in weights.items() if k not in mapped}
    result.update(weights_mib=round(size/MIB, 2), reload_mib=round(sum(missing.values())/MIB, 2))
    if mapped:
        result["mapped_rss_mib"] = round(sum(files[k] for k in mapped)/MIB, 2)
    if not missing:
        result["estimated_reload_seconds"] = 0
    if samples:
        rate = sum(s["bytes"] for s in samples.values()) / sum(s["seconds"] for s in samples.values())
        times = {k: samples[k]["seconds"] if k in samples and samples[k]["bytes"] == n else n / rate
                 for k, n in weights.items()}
        result.update(estimated_reload_seconds=round(sum(times[k] for k in missing), 3),
                      cold_read_seconds=round(sum(times.values()), 3),
                      timing="measured_files" if all(k in samples and samples[k]["bytes"] == n
                                                    for k, n in weights.items()) else "estimated_from_reads")
    return result

"""Sample server-reported use. Values include resident models and other processes."""

import hashlib
import json
import math
import os
import secrets

import contract
import edit_memory
import host_info
import model_profiles as profiles
import setup_settings

MIB = 2**20


def selected_stats_device(devices, home=None) -> dict:
    """Return the stats entry matching the configured (or sole) GPU, without auto-picking across multi-GPU."""
    raw_list = [d for d in (devices or ()) if isinstance(d, dict)]
    if not raw_list:
        return {}
    if os.environ.get("ARTPIPE_CARD_UUID"):
        # A local server's first device is its active one. Torch ordinals are local to that process.
        return raw_list[0]
    cfg = setup_settings.configured_gpu_device(home=home)
    parsed = host_info._parse_devices({"devices": raw_list})
    res = host_info.resolve_device(parsed, cfg)
    chosen = res.get("device")
    if chosen:
        for raw in raw_list:
            if str(raw.get("name", "")).strip() == chosen["name"]:
                return raw
    gpus = [raw for raw in raw_list if str(raw.get("type", "")).lower() != "cpu"]
    if len(gpus) == 1 and cfg is None:
        return gpus[0]
    if cfg and cfg.lower() == "cpu":
        cpu = next((raw for raw in raw_list if str(raw.get("type", "")).lower() == "cpu"), None)
        return cpu or {}
    return raw_list[0] if len(raw_list) == 1 else {}


def sample(entry, stats, home=None):
    device = selected_stats_device((stats or {}).get("devices"), home=home)
    sampled_vram = False
    for name, row in (("ram", (stats or {}).get("system", {})), ("vram", device), ("torch_vram", device)):
        peak = "peak_" + name + "_mib"
        entry.setdefault(peak, None)
        if name != "ram" and device.get("type") in ("cpu", "mps"):
            continue
        total, free = row.get(name + "_total"), row.get(name + "_free")
        if isinstance(total, (int, float)) and isinstance(free, (int, float)):
            if name == "vram":
                # ComfyUI adds unused torch reserve to cudaMemGetInfo's free bytes.
                free -= row.get("torch_vram_free") or 0
                sampled_vram = True
            used = math.ceil(max(0, total - free) / MIB)
            entry.setdefault("initial_" + name + "_mib", used)
            entry[peak] = max(entry[peak] or 0, used)
    entry.update(device=device.get("name"), memory_samples=entry.get("memory_samples", 0) + 1)
    return sampled_vram


def _cache(root, step, profile, stats):
    # Avoid extrapolating to other resolutions, placements, batch sizes or hosts.
    settings = {k: v for k, v in step.items() if k not in ("id", "seed")}
    settings.setdefault("batch_size", 1)
    if canvas := edit_memory.shape(step):
        settings["canvas"] = canvas     # the same path can hold a picture of another size next time
    system = (stats or {}).get("system", {})
    dev = selected_stats_device((stats or {}).get("devices"), home=root)
    scope = ["physical-vram-v1", settings, profile, dev.get("name"),
             system.get("argv"), system.get("comfyui_version")]
    key = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
    return root / "data/artpipe/cache/comfy-peaks" / (key + ".json")


def remember(root, step, profile, stats, entry, manifest):
    if not stats or entry.get("memory_samples", 0) < 2:
        return
    path = _cache(root, step, profile, stats)
    data = {}   # System RAM samples in the manifest are host diagnostics, not this graph's reservation.
    peak = entry.get("cold_peak_mib")
    if peak is not None:
        data["cold_peak_mib"] = peak
    try:
        prior = json.loads(path.read_text())
    except (OSError, ValueError):
        prior = {}
    if prior.get("cold_peak_mib", 0) > (peak or 0):
        return  # Retain the larger verified capture and its provenance.
    data.update(manifest=manifest, prompt_id=entry["prompt_id"])
    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix("." + secrets.token_hex(6) + ".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(path)
    except OSError:
        pass  # The manifest remains authoritative if caching is unavailable.


def batches(root, steps, selected, stats, hardware, costs=()):
    res = hardware.get("device_resolution")
    if not isinstance(res, dict):
        cfg = setup_settings.configured_gpu_device(home=root)
        res = host_info.resolve_device(hardware.get("devices") or [], cfg,
                                       os_name=str(hardware.get("os") or "linux"),
                                       arch=str(hardware.get("arch") or "x86_64"))
    gpu = res.get("device") or {}
    free_ram = (stats or {}).get("system", {}).get("ram_free")
    ram_avail = free_ram // MIB if free_ram is not None else hardware.get("ram_available_mib")
    available = {"vram": gpu.get("free_mib"), "ram": ram_avail}
    rows = []
    for step in steps:
        if step["kind"] not in contract.BATCHED or {"recolor", "transform", "repose", "canvas", "cleanup"} & step.keys():
            continue
        if profiles.fixed_audio_engine(step):
            continue  # ACE-Step XL has no profile to size. The queue asks for its measured peak.
        batch = step.get("batch_size", 1)
        name = profiles.model_id(step)
        if name is None:
            continue  # A CPU-only repair has no model batch.
        profile = selected[name]
        row = dict(id=step.get("id"), batch_size=batch, fits=None, source="unknown")
        if gpu.get("id"):
            row["device"] = gpu["id"]
        elif not res.get("ok"):
            row["device_error"] = res.get("code")
        rows.append(row)
        try:
            measured = json.loads(_cache(root, step, profile, stats or {}).read_text())
        except (OSError, ValueError):
            measured = None
        cost = next((c for c in costs if c.get("id") == step.get("id") and c["model"] == name), {})
        need = {}
        for resource in available:
            key = resource + "_mib"
            if measured and resource == "vram" and measured.get("cold_peak_mib") is not None:
                row.update(source="sampled_delta", manifest=measured["manifest"])
                need[resource] = measured["cold_peak_mib"]
            elif cost.get(key) is not None:
                if "manifest" not in row:
                    row["source"] = "profile_cost"
                need[resource] = cost[key]
            elif batch == 1 and "min_" + key in profile.get("budget", {}):
                if row["source"] == "unknown":
                    row["source"] = "profile_minimum"
                need[resource] = profile["budget"]["min_" + key]
        if need:
            row.update(required_mib=need, free_mib=available)
            if not res.get("ok") or res.get("mode") in ("cpu_only", "configured_cpu") and need.get("vram"):
                row["fits"] = False
            elif any(available[k] is not None and available[k] < v for k, v in need.items()):
                row["fits"] = False
            elif all(available[k] is not None for k in need):
                row["fits"] = True
    return rows


# CUDA context and allocator slack that ComfyUI keeps after it unloads its models.
COMFY_RESIDUE_MIB = 1024


def cached_mib(stats, queue, *, run=None, read=None, includes_pool=True, expected_pid=None):
    """Reusable memory estimates for idle local ComfyUI graphs and workers, or None if unknown.

    ComfyUI's dynamic VRAM keeps models outside torch's reserved pool, so the server's own
    torch figures miss them. The driver's per-process figure is matched to the server's argv.
    """
    if not stats or not queue or queue.get("running") != 0 or queue.get("pending") != 0:
        return None
    match = _server_usage(stats, run=run, read=read)
    if match is None:
        return None
    pid, used = match
    if expected_pid is not None and pid != expected_pid:
        return None
    # In-process peaks already include the CUDA context. Other workers cannot reuse it.
    device = next(d for d in stats["devices"] if d.get("type", "").lower() == "cuda")
    # Only /system_stats adds free allocator blocks to reported free VRAM.
    if includes_pool:
        used -= math.ceil((device.get("torch_vram_free") or 0) / MIB)
    return {"vram": max(0, used), "worker": max(0, used - COMFY_RESIDUE_MIB),
            "ram": offloaded_mib(pid)}


def held_mib(pid):
    """Main RAM a process keeps for itself on Linux, None when unknown. Its file pages still count as available."""
    from pathlib import Path
    try:
        rows = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines() if ":" in line)
        return sum(int(rows[key].split()[0]) for key in ("RssAnon", "RssShmem")) // 1024
    except (OSError, KeyError, ValueError, IndexError):
        return None


SERVER_REST_MIB = 6144      # what a server keeps after it gave its models back: 4585 to 6184 MiB measured


def offloaded_mib(pid):
    """Estimate idle model RAM on Linux. File pages already count toward MemAvailable."""
    from pathlib import Path
    try:
        status = Path(f"/proc/{pid}/status").read_text()
        anon = next(int(line.split()[1]) // 1024 for line in status.splitlines() if line.startswith("RssAnon:"))
    except (OSError, StopIteration, ValueError, IndexError):
        return 0
    # The 8 GiB test used 3091 MiB system-wide before its first graph. Leave 4 GiB for non-model allocations.
    return max(0, anon - 4096)


def server_mib(stats, *, run=None, read=None, timeout=5):
    match = _server_usage(stats, run=run, read=read, timeout=timeout)
    return match[1] if match else None


def _server_usage(stats, *, run=None, read=None, timeout=5):
    """Driver memory for one unambiguous local ComfyUI process on one CUDA device."""
    import subprocess
    import gpu_admission
    from pathlib import Path
    from diagnostics import remaining

    argv = [str(a) for a in (stats.get("system") or {}).get("argv") or ()]
    devices = [d for d in stats.get("devices") or () if str(d.get("type", "")).lower() == "cuda"]
    if not argv or not devices or len(devices) != 1 and not os.environ.get("ARTPIPE_CARD_UUID"):
        return None
    run = run or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=remaining(timeout)).stdout)
    read = read or (lambda pid: Path(f"/proc/{pid}/cmdline").read_bytes())
    try:
        out = run(["nvidia-smi", *gpu_admission.device_filter(), "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
    except (OSError, subprocess.SubprocessError):
        return None
    matches = []
    for line in out.splitlines():
        pid, _, used = (part.strip() for part in line.partition(","))
        try:
            cmd = [part.decode(errors="replace") for part in read(int(pid)).split(b"\0") if part]
            used = int(used)
        except (OSError, ValueError):
            continue
        if cmd[-len(argv):] == argv:
            matches.append((int(pid), used))
    return matches[0] if len(matches) == 1 else None

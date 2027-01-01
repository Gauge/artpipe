"""GPU admission and physical memory checks."""

import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

MIB = 2**20
MEASURED_MARGIN_MIB = 256
SHARED_MARGIN_MIB = 1024


def device_filter(uuid=None):
    uuid = os.environ.get("ARTPIPE_CARD_UUID") if uuid is None else uuid
    return ["--id=" + uuid] if uuid else []


def physical_sample(*, uuid=None):
    """Require one unambiguous physical card."""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", *device_filter(uuid), "--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=2)
        if "\n" in output.strip():
            return None
        card, device, total, free, busy = output.strip().split(",")
        return dict(card=f"cuda:{int(card)}", device=device.strip(), total_vram_mib=int(total), free_vram_mib=int(free),
                    utilization_pct=int(busy))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


IDLE_SERVER_MIB = 512  # what a ComfyUI without models keeps, rounded up


def own_mib():
    """MiB of the card the driver counts for this process, its CUDA context included, or None when it does not say."""
    try:
        output = subprocess.check_output(["nvidia-smi", *device_filter(), "--query-compute-apps=pid,used_gpu_memory",
                                          "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        rows = [line.split(",") for line in output.splitlines() if line.strip()]
        return max((int(mib) for pid, mib in rows if int(pid) == os.getpid()), default=None)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


CONTEXT = """
import sys
sys.path.append(sys.argv[1])
import gpu_admission as g
import torch
before = g.physical_sample()
image = torch.ones(1, 3, 64, 64, device="cuda")
kept = [torch.nn.functional.conv2d(image, torch.ones(8, 3, 3, 3, device="cuda")), image.flatten(2) @ image.flatten(2).mT]
torch.cuda.synchronize()
after = g.physical_sample()
print(before["free_vram_mib"] - after["free_vram_mib"] - torch.cuda.memory_reserved() // g.MIB)
"""


def context_mib():
    """What a CUDA process holds on this card beside torch's own memory, for drivers that name no process, as on Windows.
    Measured once per card in a small process, then kept in data/artpipe/gpu_context.json. None when that fails."""
    import paths

    sample = physical_sample()
    if not sample:
        return None
    path = Path(paths.resolve_runtime_home()) / "data/artpipe/gpu_context.json"
    try:
        known = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}
    if type(known.get(sample["device"])) is int:
        return known[sample["device"]]
    try:
        low, found = sorted(int(subprocess.check_output(
            [sys.executable, "-I", "-B", "-c", CONTEXT, str(Path(__file__).parent)],
            text=True, stderr=subprocess.DEVNULL, timeout=120).split()[-1]) for _ in range(2))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
    if low < 32 or found > 2048 or found - low > 64:  # another program took or freed memory meanwhile: again next time
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**known, sample["device"]: found}), encoding="utf-8")
    except OSError:
        pass
    return found


def programs():
    """Compute programs on the only visible card as (MiB, is a ComfyUI server), or None when the driver does not say."""
    rows = processes()
    return rows and [(mib, server) for _, mib, server in rows]


def processes():
    """The same with their PIDs in front."""
    if platform.system() != "Linux" or "microsoft" in platform.release().lower():
        return None  # the Windows driver lists no memory per program
    try:
        output = subprocess.check_output(["nvidia-smi", *device_filter(), "--query-compute-apps=pid,used_gpu_memory",
                                          "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=2)
        rows = [tuple(map(int, line.split(","))) for line in output.splitlines() if line.strip()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None

    def server(pid):
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            return False
        return any(arg.endswith("/comfyui/main.py") and "/sandbox/" not in arg for arg in args)

    return [(pid, mib, server(pid)) for pid, mib in rows]


def reachable(sample, *, unloaded=False):
    """The most MiB that can come free while the ComfyUI server lives: every other compute program may leave, the desktop
    stays, and so does what an idle server keeps. `unloaded` says that the server has just let go of its models."""
    held = programs()
    if not sample or held is None:
        return None
    room = sample["free_vram_mib"] + sum(
        (0 if unloaded else max(0, mib - IDLE_SERVER_MIB)) if server else mib for mib, server in held)
    return min(sample["total_vram_mib"], room)


def shortfall(need, most, total, *, measured=False, worker=None, hard_limit=False):
    """Why this worker could never start, for doctor, or None. The queue decides by the same numbers."""
    enough = need - MEASURED_MARGIN_MIB if measured else need if hard_limit else min(need, total * .9)
    return str(UnreachableVRAM(need, most, total, worker, measured)) if most < enough else None


def worker_room(total, free, need):
    """Capacity for a worker with its own model process, decided on the driver's free memory. A budget near the size
    of the card is met when nine tenths are free: a desktop and an idle server always hold a little."""
    return {"total_vram_mib": total, "free_vram_mib": free, "available_vram_mib": free,
            "worker_fits": free >= min(need, total * .9)}


def shared_budget(job):
    resources = job.get("resources", {})
    measured = resources.get("measured_worker_mib")
    floor = resources.get("shared_floor_mib")
    # Direct workers have no prompt, children, server maintenance or graph retry.
    if (not job.get("share_gpu") or not job.get("client") or not job.get("transient")
            or job.get("port") is not None or job.get("comfy_maintenance")
            or resources.get("source") != "measured_step"
            or any(type(value) not in (float, int) or not (0 < value < math.inf)
                   for value in (measured, floor))):
        return None
    return max(measured, floor) + SHARED_MARGIN_MIB


def shared_fit(budget, capacity, reserved=0):
    # Keep the full earlier reservation charged even before its worker allocates.
    # Physical free memory also accounts for desktop applications and server cache.
    return (budget <= capacity["total_vram_mib"] / 2
            and budget + reserved <= capacity["free_vram_mib"])


def capacity_key(capacity):
    facts = capacity if isinstance(capacity, dict) else {}
    return [facts.get("total_vram_mib"), facts.get("available_vram_mib")]


def graph_capacity(device):
    """ComfyUI can evict its own cache. Driver and external usage stay charged."""
    total, free, cached = (device.get(k) for k in ("vram_total", "vram_free", "torch_vram_total"))
    if device.get("type") in ("cpu", "mps") or total is None or free is None:
        return {}
    torch_free = device.get("torch_vram_free") or 0
    physical_free = max(0, free - torch_free)
    # The async pool (and dynamic model allocations outside torch) is missing from
    # torch_vram_total. Use physical free space until the server actually unloads.
    if async_allocator(device):
        cached = 0
    return {"total_vram_mib": total // MIB, "free_vram_mib": physical_free // MIB,
            "available_vram_mib": min(total, physical_free + cached) // MIB if cached is not None else None}


def async_allocator(device):
    return "cudamallocasync" in str(device.get("name", "")).lower()


def fit(job, capacity):
    if not isinstance(capacity, dict):
        capacity = {"free_vram_mib": capacity}
    resources = job.get("resources", {})
    need = resources.get("vram_mib")
    source = resources.get("source", "unknown")
    measured = source in ("measured_cold", "measured_step")
    strict = measured or resources.get("hard_limit", False)
    total = capacity.get("total_vram_mib")
    floor = resources.get("vram_floor_mib")
    floor_applies = floor is not None and (total is None or floor <= total)
    if job.get("lane") == "main" and not job.get("transient"):
        peak = need if source == "measured_cold" else None
        need = resources.get("successful_start_mib")
        measured = strict = need is not None
        source = "successful_graph_start" if measured else "graph_offload"
        if floor_applies:
            need, measured, strict, source = floor, True, True, "vram_floor"
        if peak is not None:
            capacity = dict(capacity, observed_peak_mib=peak)
        empty = capacity.get("available_vram_mib") if capacity.get("cache_released") else None
        if need is not None and empty is not None and not floor_applies:
            need = min(need, empty)
        if need is not None and total is not None:
            need = min(need, total)
    elif floor_applies and not job.get("transient"):
        need = max(need or 0, floor) if need is not None and source in ("measured_cold", "measured_step") else floor
        measured = strict = True
        source = "vram_floor"
    elif measured and need is not None:
        need += MEASURED_MARGIN_MIB
        if total is not None and (source == "measured_step" or resources.get("observed_graph")):
            need = max(resources["vram_mib"], min(need, total))  # Drop headroom, never measured usage.
        if resources.get("observed_graph") and capacity.get("cache_released"):
            # Once we checked physical free memory after unload, headroom alone
            # must not keep a previously successful graph parked. ComfyUI also fills
            # a small card to the brim, so its peak moves with what else was open:
            # a gap below the margin is that, not a graph that is too large.
            peak, room = resources["vram_mib"], capacity["available_vram_mib"]
            if total is None or peak <= total:
                need = min(need, room) if peak - room <= MEASURED_MARGIN_MIB else peak
    available = capacity.get("available_vram_mib")
    free = capacity.get("free_vram_mib")
    comparison = available if available is not None else free
    gap = None if comparison is None or need is None else max(0, need - comparison)
    result = {**capacity, "required_vram_mib": need, "vram_source": source,
              "vram_measured": measured, "vram_gap_mib": gap,
              "fits_vram": None if gap is None else gap == 0}
    fits = result.pop("worker_fits", None)
    if fits is not None:
        result["fits_vram"] = fits
        if not fits:
            result["blocked_reason"] = "insufficient_available_vram"
            if need is not None and comparison is not None:
                result["reason"] = f"GPU needs {need} MiB free VRAM ({source}), only {comparison} MiB free"
        return result
    if strict and need is not None:
        # A graph may evict its own cache. A fixed budget or a direct worker
        # cannot use cache capacity that the sample did not report.
        check_mem = comparison if floor_applies or resources.get("hard_limit") or job.get("transient") else available
        if total is not None and need > total:
            result["blocked_reason"] = "exceeds_total_vram"
            result["reason"] = f"GPU needs {need} MiB VRAM ({source}), card has {total} MiB"
        elif check_mem is not None and need > check_mem:
            result["blocked_reason"] = "insufficient_available_vram"
            result["reason"] = f"GPU needs {need} MiB free VRAM ({source}), only {check_mem} MiB free"
    return result


REMEDY = "Free memory on this card, use a larger card, or check a smaller model or image size with ./art doctor --job JOB."


class InsufficientVRAM(RuntimeError):
    def __init__(self, fit, resources):
        message = (f"GPU needs {fit['required_vram_mib']} MiB VRAM, "
                   f"device has {fit['total_vram_mib']} MiB ({fit['vram_source']})")
        if resources.get("ram_mib"):
            message += (f". Selected configuration needs {resources['ram_mib']} MiB RAM. "
                        "Use ./art doctor --job to check available placements")
        else:
            message += f". {REMEDY}"
        super().__init__(message)


class UnreachableVRAM(InsufficientVRAM):
    """More than can ever come free on this card while the desktop and the resident server hold their part."""
    def __init__(self, need, most, total, worker=None, measured=False):
        RuntimeError.__init__(self, (
            f"{worker or 'This step'} needs {need:.0f} MiB of GPU memory ({'measured here' if measured else 'declared'}), but at most "
            f"{most:.0f} of {total:.0f} MiB can come free on this card. {REMEDY}"))

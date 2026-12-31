"""Model-free runtime and offline device checks."""

from contextvars import ContextVar
import ctypes as ct
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from paths import code_root, runtime_home

MIB = 2**20
_SHARED_GPU_RE = re.compile(r"\b(apu|radeon\s+\d{3,4}[ms]|apple\s+m\d|integrated|uhd\s+graphics|iris\s+xe|tegra|orin|jetson)\b", re.I)


def runtime_info():
    return {"code_root": str(code_root), "runtime_home": str(runtime_home),
            "comfyui_installed": (runtime_home / "comfyui/main.py").is_file()}


def pcie(devices):
    """Add negotiated link information only for unambiguous NVIDIA matches."""
    if not any("NVIDIA" in d.get("name", "") for d in devices):
        return
    cli = shutil.which("nvidia-smi")
    if not cli:
        return
    from diagnostics import remaining

    try:
        output = subprocess.check_output(
            [cli, "--query-gpu=name,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=remaining(8))
        cards = [line.rsplit(", ", 4) for line in output.splitlines()]
        for device in devices:
            matches = [row for row in cards if row[0] in device.get("name", "")]
            if len(matches) == 1:
                _, gen, width, max_gen, max_width = matches[0]
                device["pcie"] = dict(gen=int(gen), lanes=int(width), max_gen=int(max_gen), max_lanes=int(max_width))
    except (subprocess.SubprocessError, OSError, ValueError):
        pass


_nvidia_problem = ContextVar("nvidia_problem", default=None)


def nvidia_problem():
    """What went wrong with the last `nvidia()` call of this thread, or None. A missing command is not a problem by itself."""
    return _nvidia_problem.get()


def nvidia():
    """Fallback when ComfyUI isn't installed or running."""
    _nvidia_problem.set(None)
    cli = shutil.which("nvidia-smi")
    if not cli:
        return []
    from diagnostics import remaining

    timeout = remaining(8)  # outside the try: a spent budget is the caller's to handle
    try:
        rows = subprocess.check_output(
            [cli, "--query-gpu=index,uuid,name,memory.total,memory.free,compute_cap,driver_version",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=timeout)
        cards = []
        for line in rows.splitlines():
            name, total, free, cap, driver = line.rsplit(", ", 4)
            number, uuid, name = name.split(", ", 2)
            cards.append(dict(
                id=f"cuda:{number}", uuid=uuid,
                name=name,
                type="cuda",
                vendor="NVIDIA",
                vram_mib=int(total),
                free_mib=int(free),
                compute_capability=cap,
                driver=driver,
                shared_memory=bool(_SHARED_GPU_RE.search(name)),
            ))
        return cards
    except subprocess.TimeoutExpired:
        _nvidia_problem.set("nvidia-smi did not answer in time")
        remaining(None)  # Surface an exhausted diagnostic budget to its caller.
        return []
    except subprocess.CalledProcessError as error:
        _nvidia_problem.set(f"nvidia-smi failed with exit code {error.returncode}")
        return []
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        _nvidia_problem.set(f"nvidia-smi gave no usable answer ({type(error).__name__})")
        return []


def pci_gpus(pci=Path("/sys/bus/pci/devices"), *, skip_nvidia=False):
    """Offline Linux sysfs display-adapter discovery including unified-memory GTT."""
    if not pci.is_dir():
        return []
    cards = []
    counts = {}
    for device in sorted(pci.glob("*")):
        try:
            if not (device / "class").read_text().startswith("0x03"):
                continue
            ident = (device / "vendor").read_text().strip().lower()
            vendor = {"0x1002": "AMD", "0x8086": "Intel", "0x10de": "NVIDIA"}.get(ident, ident)
            if skip_nvidia and vendor == "NVIDIA":
                continue
            vram_path = device / "mem_info_vram_total"
            gtt_path = device / "mem_info_gtt_total"
            vram_used_path = device / "mem_info_vram_used"
            gtt_used_path = device / "mem_info_gtt_used"
            ded_mib = int(vram_path.read_text()) // MIB if vram_path.is_file() else None
            gtt_mib = int(gtt_path.read_text()) // MIB if gtt_path.is_file() else None
            # Unified-memory APUs expose a small BIOS carve-out in mem_info_vram_total and full
            # addressable unified pool in mem_info_gtt_total.
            unified = bool(gtt_mib and (ded_mib is None or (ded_mib <= 2048 and gtt_mib > ded_mib * 2)))
            total_mib = gtt_mib if unified else ded_mib
            free_mib = None
            if unified and gtt_used_path.is_file() and gtt_mib is not None:
                free_mib = max(0, gtt_mib - int(gtt_used_path.read_text()) // MIB)
            elif not unified and vram_used_path.is_file() and ded_mib is not None:
                free_mib = max(0, ded_mib - int(vram_used_path.read_text()) // MIB)
            kind = {"AMD": "rocm", "Intel": "xpu", "NVIDIA": "cuda"}.get(vendor, "pci")
            ordinal = counts.get(kind, 0)
            counts[kind] = ordinal + 1
            label = f"{vendor} {'APU' if unified else 'GPU'} ({device.name})"
            row = {
                "id": f"{kind}:{ordinal}",
                "name": label,
                "type": kind,
                "vendor": vendor,
                "vram_mib": total_mib,
                "free_mib": free_mib,
                "shared_memory": unified or vendor == "Intel" and total_mib is None,
            }
            if unified and ded_mib is not None:
                row["carveout_vram_mib"] = ded_mib
                row["gtt_mib"] = gtt_mib
            cards.append(row)
        except (ValueError, OSError):
            continue
    return cards


def apple_silicon(ram_mib=None):
    """Offline unified-memory device fact on Apple Silicon macOS hosts."""
    if sys.platform != "darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        return []
    import host_info
    total = ram_mib if ram_mib is not None else host_info._physical_ram_mib(False)
    avail = host_info._physical_ram_mib(True)
    return [{
        "id": "mps:0",
        "name": "Apple Silicon Unified Memory (MPS)",
        "type": "mps",
        "vendor": "Apple",
        "vram_mib": total,
        "free_mib": avail if avail is not None else total,
        "shared_memory": True,
    }]


def offline_devices(ram_mib=None, pci=Path("/sys/bus/pci/devices")):
    """Discover GPUs without starting ComfyUI (NVIDIA SMI, else Linux sysfs DRM, else Apple Silicon)."""
    nv = nvidia()
    if nv:
        return nv
    extra = pci_gpus(pci=pci)
    if extra:
        return extra
    return apple_silicon(ram_mib=ram_mib)


def _merge_nvidia_facts(devices):
    """Fill offline compute_capability and driver onto live ComfyUI CUDA device rows."""
    need = [d for d in devices if str(d.get("type") or "").lower() == "cuda"
            and (not d.get("compute_capability") or not d.get("driver"))]
    if not need:
        return
    nv_cards = nvidia()
    if not nv_cards:
        return
    for idx, d in enumerate(devices):
        if str(d.get("type") or "").lower() != "cuda":
            continue
        match = next((c for c in nv_cards if c["name"] in str(d.get("name") or "")), None)
        if match is None and idx < len(nv_cards):
            match = nv_cards[idx]
        if match:
            for key in ("compute_capability", "driver"):
                if not d.get(key):
                    d[key] = match.get(key)
            d.setdefault("vendor", "NVIDIA")
    return nv_cards


def enrich_hardware(root, info, stats=None, *, scan_nvidia=True):
    """Annotate host inventory with offline GPUs, PCIe, configured gpu_device, support, and fingerprint."""
    import host_info
    import setup_settings

    _nvidia_problem.set(None if scan_nvidia else "the hardware check ran out of time before nvidia-smi answered")
    if not info.get("devices"):
        ram = info.get("ram_mib")
        info["devices"] = (offline_devices(ram_mib=ram) if scan_nvidia else
                           pci_gpus() or apple_silicon(ram_mib=ram))
    elif scan_nvidia:
        # A UUID-pinned ComfyUI advertises just one local cuda:0, even on a multi-card host.
        cards = _merge_nvidia_facts(info["devices"])
        if cards and len(cards) > 1:
            info["devices"] = cards
    if scan_nvidia:
        pcie(info["devices"])
    os_name = str(info.get("os") or "linux")
    arch = str(info.get("arch") or "x86_64")
    info["devices"] = host_info.annotate_devices(info["devices"], os_name=os_name, arch=arch)
    cfg = setup_settings.configured_gpu_device(home=root)
    res = host_info.resolve_device(info["devices"], cfg, os_name=os_name, arch=arch)
    info["configured_device"] = res.get("configured")
    info["target_device"] = (res["device"]["id"] if isinstance(res.get("device"), dict)
                             else ("cpu" if res.get("mode") == "configured_cpu" else None))
    info["device_resolution"] = res
    info["support"] = host_info.support_facts(info)
    return host_info.identify(info, res, nvidia_problem())


def host_report(root, info, budget_spec, *, comfyui=False, cuda_mib=None, lock_fn=None):
    """Build `./art host` JSON report and run optional bounded CUDA test on the configured/sole GPU."""
    import host_info
    report = {k: v for k, v in info.items() if k not in ("device_resolution", "host_facts")}
    res = info.get("device_resolution")
    if isinstance(res, dict) and not res.get("ok"):
        report["device_error"] = {
            "code": res.get("code"),
            "error": res.get("error"),
            "available_devices": res.get("available_devices", []),
            "fix_cmd": res.get("fix_cmd"),
        }
    report.update(runtime_info())
    report.update(ok=True, comfyui=comfyui, warnings=host_info.budget(info, budget_spec))
    if cuda_mib is not None:
        if isinstance(res, dict) and not res.get("ok"):
            raise ValueError(f"{res['error']} ({res['fix_cmd']})")
        ordinal = host_info.cuda_ordinal(res.get("device") if isinstance(res, dict) else None)
        if os.environ.get("ARTPIPE_CARD_UUID"):
            ordinal = 0
        if lock_fn is not None:
            with lock_fn():
                report["cuda_test"] = test_memory(cuda_mib, device_index=ordinal)
        else:
            report["cuda_test"] = test_memory(cuda_mib, device_index=ordinal)
    return report


def test_memory(mib, device_index=0):
    """Touch and sample a bounded allocation on the selected CUDA ordinal, freeing even on failure."""
    if type(mib) is not int or not 1 <= mib <= 1024:
        raise ValueError("Use 1..1024 MiB for a bounded CUDA smoke test")
    if type(device_index) is not int or device_index < 0:
        raise ValueError("CUDA device_index must be a non-negative integer")
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    cuda = ct.WinDLL("nvcuda.dll") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")

    def call(symbol, *args):
        status = getattr(cuda, symbol)(*args)
        if status:
            raise RuntimeError(f"CUDA {symbol} returned {status}")

    device, ctx = ct.c_int(), ct.c_void_p()
    call("cuInit", 0)
    call("cuDeviceGet", ct.byref(device), device_index)
    call("cuDevicePrimaryCtxRetain", ct.byref(ctx), device)
    try:
        call("cuCtxSetCurrent", ctx)
        free, total, ptr = ct.c_size_t(), ct.c_size_t(), ct.c_uint64()
        call("cuMemGetInfo_v2", ct.byref(free), ct.byref(total))
        size = mib * MIB
        if size > free.value // 4 or free.value - size < 512 * MIB:
            raise ValueError("Insufficient free GPU memory for this check, try a smaller allocation")
        call("cuMemAlloc_v2", ct.byref(ptr), ct.c_size_t(size))
        try:
            call("cuMemsetD8_v2", ptr, ct.c_ubyte(165), ct.c_size_t(size))
            sample = ct.create_string_buffer(64)
            for offset in (0, size // 2, size - 64):
                call("cuMemcpyDtoH_v2", sample, ct.c_uint64(ptr.value + offset), ct.c_size_t(64))
                if sample.raw != bytes([165]) * 64:
                    raise RuntimeError("CUDA memory readback mismatch")
            return {"device": device_index, "allocation_mib": mib, "free_before_mib": free.value // MIB,
                    "total_mib": total.value // MIB, "samples_verified": 3}
        finally:
            call("cuMemFree_v2", ptr)
    finally:
        call("cuDevicePrimaryCtxRelease_v2", device)

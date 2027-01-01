"""Cross-platform host hardware inventory, explicit device resolution, and budget checks."""

import ctypes, hashlib, json, math, os, platform, re, shutil, sys
from pathlib import Path

_PROFILE_KEYS = frozenset(("min_vram_mib", "min_ram_mib", "min_disk_mib"))
_SHARED_RE = re.compile(
    r"\b(?:apple|uhd|hd\s+graphics|iris|integrated|shared|apu|tegra|orin|jetson|"
    r"llvmpipe|swiftshader|radeon(?:\(tm\))?\s+graphics|radeon\s+\d{3,4}[ms]|"
    r"vega\s+(?:3|6|7|8|9|10|11)|arc(?:\(tm\))?\s+(?:graphics|\d{3}v))\b",
    re.IGNORECASE,
)
_DEV_ID_RE = re.compile(r"^(cuda|rocm|xpu|mps|directml|pci):(\d+)\b", re.IGNORECASE)


def _cpu_threads() -> int | None:
    try:
        if hasattr(os, "sched_getaffinity"):
            return len(os.sched_getaffinity(0))
    except OSError:
        pass
    return os.cpu_count()


def _physical_ram_mib(available=False) -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:" if available else "MemTotal:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_AVPHYS_PAGES" if available else "SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return (pages * page_size) // 2**20
    except (OSError, ValueError):
        pass
    try:
        if sys.platform == "darwin" and not available:
            size, length = ctypes.c_uint64(0), ctypes.c_size_t(8)
            if ctypes.CDLL("libc.dylib").sysctlbyname(b"hw.memsize", ctypes.byref(size), ctypes.byref(length), None, 0) == 0:
                return int(size.value) // 2**20
        elif sys.platform == "win32":
            class _Mem(ctypes.Structure):
                _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint32)] + [(f"f{i}", ctypes.c_uint64) for i in range(7)]
            st = _Mem(a=ctypes.sizeof(_Mem))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.f1 if available else st.f0) // 2**20
    except (AttributeError, OSError):
        pass
    if available:
        try:
            import psutil
            return psutil.virtual_memory().available // 2**20
        except (ImportError, OSError, AttributeError):
            pass
    return None


def process_peak_mib() -> float | None:
    """Peak resident working set of this process, without its children's memory."""
    if sys.platform == "linux":
        try:
            for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
        except (OSError, ValueError, IndexError):
            pass
    elif sys.platform == "win32":
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                    "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile"
                )
            ]

        counters = MemoryCounters(size=ctypes.sizeof(MemoryCounters))
        current = ctypes.windll.kernel32.GetCurrentProcess
        current.restype = wintypes.HANDLE
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
        query.restype = wintypes.BOOL
        if query(current(), ctypes.byref(counters), counters.size):
            return counters.peak_working_set / 2**20
    elif sys.platform == "darwin":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return None


def _disk_free_mib(root: Path) -> int | None:
    try:
        target = Path(root).expanduser().resolve()
        while not target.exists() and target != target.parent:
            target = target.parent
        return shutil.disk_usage(target).free // 2**20
    except OSError:
        return None


def _num(val) -> float | None:
    return None if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0 else float(val)


def _parse_devices(stats: dict | None) -> list[dict]:
    if not isinstance(stats, dict) or not isinstance(stats.get("devices"), list):
        return []
    out = []
    for raw in stats["devices"]:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name", "")).strip() or "unknown"
        kind = str(raw.get("type", "")).strip().lower() or "unknown"
        vram, free = _num(raw.get("vram_total")), _num(raw.get("vram_free"))
        out.append({"name": name, "type": kind, "vram_mib": None if vram is None else round(vram / 2**20),
                    "free_mib": None if free is None else round(free / 2**20),
                    "shared_memory": kind in ("cpu", "mps") or bool(raw.get("shared_memory")) or bool(_SHARED_RE.search(name))})
    return out


def inventory(root: Path, stats: dict | None = None) -> dict:
    """Return JSONable host inventory and parsed ComfyUI /system_stats devices."""
    system = stats.get("system") if isinstance(stats, dict) else None

    def ram(key, available=False):
        value = _num(system.get(key)) if isinstance(system, dict) else None
        return _physical_ram_mib(available) if value is None else int(value / 2**20)

    return {"os": platform.system().lower() or sys.platform, "arch": platform.machine().lower() or "unknown",
            "python": platform.python_version(), "cpu_threads": _cpu_threads(), "ram_mib": ram("ram_total"),
            "ram_available_mib": ram("ram_free", True),
            "disk_free_mib": _disk_free_mib(root), "devices": _parse_devices(stats)}


DEVICE_CLASS_KEYS = ("vendor", "type", "vram_gib", "arch", "shared_memory")
_VENDOR_BY_TYPE = {"cuda": "nvidia", "rocm": "amd", "hip": "amd", "mps": "apple", "xpu": "intel"}


def device_class(raw, *, fallback_name: str | None = None) -> dict | None:
    """The one `measured_on` shape: a device class, never a product name.

    {vendor, type, vram_gib, arch, shared_memory}. `arch` is the compute capability (`sm_120`), a GPU
    ISA family (`gfx1151`) or, for CPUs, the machine architecture (`x86_64`); None when unknown.
    Accepts a class record, a detected device ({name, type, vram_mib, compute_capability, ...}) or a
    legacy name string, from which only the type and vendor are inferred and the name is dropped."""
    if raw is None and not fallback_name:
        return None
    if isinstance(raw, str):
        raw, fallback_name = {}, raw
    src = raw if isinstance(raw, dict) else {}
    name = str(src.get("name") or fallback_name or "").strip().lower()
    kind = str(src.get("type") or "").strip().lower()
    if not kind or kind == "unknown":
        if "cpu" in name or any(k in name for k in ("ryzen", "xeon", "epyc", "core(tm)", "threadripper")):
            kind = "cpu"
        elif "apple" in name or "mps" in name:
            kind = "mps"
        elif any(k in name for k in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")):
            kind = "cuda"
        elif any(k in name for k in ("radeon", "instinct", "rocm")):
            kind = "rocm"
        elif "arc" in name or "xpu" in name:
            kind = "xpu"
        else:
            kind = "unknown"
    vendor = str(src.get("vendor") or "").strip().lower() or _VENDOR_BY_TYPE.get(kind)
    if not vendor:
        vendor = next((v for k, v in (("amd", "amd"), ("ryzen", "amd"), ("intel", "intel"), ("apple", "apple"),
                                      ("nvidia", "nvidia")) if k in name), None)
    gib = src.get("vram_gib")
    if gib is None and _num(src.get("vram_mib")) is not None:
        gib = round(float(src["vram_mib"]) / 1024)
    gib = None if kind == "cpu" or _num(gib) is None else int(round(float(gib)))
    arch = str(src.get("arch") or "").strip().lower() or None
    if arch is None:
        sm = parse_sm(src.get("compute_capability"))
        if sm:
            arch = f"sm_{sm[0]}{sm[1]}"
        elif src.get("gcn_arch") or src.get("gfx"):
            arch = str(src.get("gcn_arch") or src.get("gfx")).split(":")[0].strip().lower() or None
    if isinstance(src.get("shared_memory"), bool):
        shared = src["shared_memory"]
    else:
        shared = kind in ("cpu", "mps") or bool(_SHARED_RE.search(name))
    return {"vendor": vendor, "type": kind, "vram_gib": gib, "arch": arch, "shared_memory": bool(shared)}


def device_classes(raw) -> list[dict]:
    """`measured_on` as a list of classes: one record, or several (a GPU and the CPU that fed it)."""
    items = raw if isinstance(raw, list) else [raw]
    return [c for c in (device_class(i) for i in items if i) if c]


def describe_class(cls) -> str:
    """Short text for a class record or list, e.g. `cuda sm_120 16 GiB`."""
    parts = []
    for c in device_classes(cls):
        bits = [c["type"]] + ([c["arch"]] if c.get("arch") else []) + ([f"{c['vram_gib']} GiB"] if c.get("vram_gib") else [])
        parts.append(" ".join(bits) + (" shared" if c.get("shared_memory") and c["type"] not in ("cpu", "mps") else ""))
    return " + ".join(parts)


def same_class(a, b) -> bool:
    """Same device class: type, vendor and VRAM equal, and arch equal when both are known."""
    ca, cb = device_class(a), device_class(b)
    if not ca or not cb or ca["type"] == "unknown" or cb["type"] == "unknown":
        return False
    if any(ca[k] != cb[k] for k in ("type", "vendor", "vram_gib")):
        return False
    return ca["arch"] is None or cb["arch"] is None or ca["arch"] == cb["arch"]


def parse_sm(compute_capability) -> tuple[int, int] | None:
    """Parse '8.9', (8, 9), or [12, 0] into (major, minor), or None if unknown."""
    if isinstance(compute_capability, (tuple, list)) and len(compute_capability) == 2:
        try:
            return int(compute_capability[0]), int(compute_capability[1])
        except (TypeError, ValueError):
            return None
    if isinstance(compute_capability, str):
        m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", compute_capability)
        if m:
            return int(m.group(1)), int(m.group(2))
    return None


def flash_attention_facts(device: dict | None) -> dict:
    """Capability-based FlashAttention support facts (any CUDA SM >= 8.0, never one fixed GPU)."""
    if not isinstance(device, dict) or device.get("type") != "cuda" or device.get("shared_memory"):
        return {"capable": False, "min_sm": "8.0", "reason": "requires discrete CUDA GPU with compute capability >= 8.0"}
    sm = parse_sm(device.get("compute_capability"))
    if sm is None:
        return {"capable": None, "min_sm": "8.0", "reason": "compute_capability not reported offline"}
    capable = sm >= (8, 0)
    return {
        "capable": capable,
        "compute_capability": f"{sm[0]}.{sm[1]}",
        "min_sm": "8.0",
        "reason": "supported (SM >= 8.0)" if capable else f"SM {sm[0]}.{sm[1]} is below minimum SM 8.0; use SDPA",
    }


def device_support_level(device: dict, *, os_name: str = "linux", arch: str = "x86_64") -> str:
    """Classify a single device's support level as 'tested', 'untested', or 'unsupported'."""
    kind = str(device.get("type") or "").lower()
    name = str(device.get("name") or "").lower()
    shared = bool(device.get("shared_memory"))
    if kind == "cpu":
        return "tested"
    if any(sw in name for sw in ("llvmpipe", "swiftshader")):
        return "unsupported"
    if kind == "cuda" and not shared and "amd" not in name and "radeon" not in name:
        return "tested" if (os_name, arch) in (("linux", "x86_64"), ("linux", "amd64")) else "untested"
    if kind in ("rocm", "mps", "xpu", "directml", "cuda") or shared:
        return "untested"
    return "unsupported"


def annotate_devices(devices: list[dict], *, os_name: str = "linux", arch: str = "x86_64") -> list[dict]:
    """Return copies of device dicts with stable `id`, `support_level`, and CUDA `flash_attention` facts."""
    counts: dict[str, int] = {}
    out = []
    for raw in devices or ():
        if not isinstance(raw, dict):
            continue
        d = dict(raw)
        kind = str(d.get("type") or "unknown").lower()
        name = str(d.get("name") or "unknown")
        if not isinstance(d.get("id"), str) or not d["id"]:
            m = _DEV_ID_RE.match(name)
            if m:
                dev_id = f"{m.group(1).lower()}:{m.group(2)}"
                idx = int(m.group(2))
                counts[m.group(1).lower()] = max(counts.get(m.group(1).lower(), 0), idx + 1)
            elif kind == "cpu":
                dev_id = "cpu"
            else:
                idx = counts.get(kind, 0)
                counts[kind] = idx + 1
                dev_id = f"{kind}:{idx}"
            d["id"] = dev_id
        d.setdefault("support_level", device_support_level(d, os_name=os_name, arch=arch))
        if kind == "cuda":
            d.setdefault("flash_attention", flash_attention_facts(d))
        out.append(d)
    return out


def support_facts(host: dict) -> dict:
    """Structured OS and accelerator support-level facts (H6, H7, H14)."""
    os_name = str(host.get("os") or "").lower()
    arch = str(host.get("arch") or "").lower()
    if os_name == "linux" and arch in ("x86_64", "amd64"):
        os_level, os_note, guide = "tested", "Automatic root-local setup supported on Linux x86_64 (glibc).", None
    elif os_name in ("windows", "win32", "nt"):
        os_level = "tested"
        os_note = "Guided setup installs the ComfyUI templates on x86-64 Windows. Some other tools need manual setup."
        guide = "docs/artpipe/SETUP-WINDOWS.md"
    elif os_name == "darwin":
        os_level = "unsupported"
        os_note = "Automatic setup does not cover macOS; CPU Python workflows require manual environment setup."
        guide = None
    else:
        os_level = "unsupported"
        os_note = f"Automatic setup is untested/unsupported on {os_name or 'unknown'}/{arch or 'unknown'}."
        guide = None

    devs = annotate_devices(host.get("devices") or [], os_name=os_name, arch=arch)
    gpus = [d for d in devs if d.get("type") != "cpu"]
    if not gpus:
        gpu_level = "cpu_only"
        gpu_note = "No GPU accelerator detected; CPU capabilities work and GPU model steps report VRAM requirements."
    else:
        levels = {d["support_level"] for d in gpus}
        if "tested" in levels:
            gpu_level = "tested"
            gpu_note = "Discrete NVIDIA CUDA GPU detected."
        elif "untested" in levels:
            shared = all(d.get("shared_memory") for d in gpus)
            gpu_level = "untested"
            gpu_note = (
                "Unified/shared-memory accelerator detected; memory is shared with host RAM and backend is untested."
                if shared else
                "Non-NVIDIA or non-Linux discrete GPU detected; matching PyTorch/driver stack required and untested."
            )
        else:
            gpu_level = "unsupported"
            gpu_note = "Detected display device is not a supported GPU compute backend."

    out = {"os": os_level, "os_note": os_note, "gpu": gpu_level, "gpu_note": gpu_note}
    if guide:
        out["guide"] = guide
    return out


def _device_setup_cmd(ids):
    if len(ids) > 1:
        return "./art setup --set gpu_device=... --by caller"
    device = ids[0] if ids else "cpu"
    return f"./art setup --set gpu_device={device} --by caller"


def resolve_device(devices: list[dict], configured: str | None = None, *, os_name: str = "linux", arch: str = "x86_64") -> dict:
    """Validate and resolve the target compute device without making autonomous multi-GPU choices."""
    annotated = annotate_devices(devices or [], os_name=os_name, arch=arch)
    gpus = [d for d in annotated if d.get("type") != "cpu"]
    avail_ids = [d["id"] for d in gpus]
    cfg = configured.strip() if isinstance(configured, str) and configured.strip() else None

    if cfg is not None and cfg.lower() == "auto":
        return {
            "ok": False,
            "code": "auto_device_forbidden",
            "mode": "error",
            "configured": cfg,
            "device": None,
            "available_devices": avail_ids,
            "error": "gpu_device='auto' is not allowed; configure an explicit device ID or 'cpu'.",
            "fix_cmd": _device_setup_cmd(avail_ids),
        }

    if cfg is not None and cfg.lower() == "cpu":
        return {
            "ok": True,
            "mode": "configured_cpu",
            "configured": "cpu",
            "device": None,
            "available_devices": avail_ids,
        }

    if cfg is None:
        if not gpus:
            return {
                "ok": True,
                "mode": "cpu_only",
                "configured": None,
                "device": None,
                "available_devices": [],
            }
        if len(gpus) == 1:
            return {
                "ok": True,
                "mode": "single_gpu",
                "configured": None,
                "device": gpus[0],
                "available_devices": avail_ids,
            }
        summary = ", ".join(f"{d['id']} ({d['name']}, {d.get('vram_mib')} MiB)" for d in gpus)
        return {
            "ok": False,
            "code": "multi_gpu_unconfigured",
            "mode": "error",
            "configured": None,
            "device": None,
            "available_devices": avail_ids,
            "error": f"Multiple GPUs detected ({summary}). Choose a device ID to configure gpu_device.",
            "fix_cmd": _device_setup_cmd(avail_ids),
        }

    # Explicit GPU device configured: match by exact id, integer ordinal, or unique name substring.
    low = cfg.lower()
    exact_id = [d for d in gpus if d["id"].lower() == low]
    if len(exact_id) == 1:
        return {"ok": True, "mode": "configured_gpu", "configured": cfg, "device": exact_id[0], "available_devices": avail_ids}
    if low.isdigit():
        idx = int(low)
        by_ord = [d for i, d in enumerate(gpus) if d["id"].endswith(f":{idx}") or i == idx]
        if len(by_ord) == 1:
            return {"ok": True, "mode": "configured_gpu", "configured": cfg, "device": by_ord[0], "available_devices": avail_ids}
    by_name = [d for d in gpus if d.get("name", "").lower() == low or low in d.get("name", "").lower()]
    if len(by_name) == 1:
        return {"ok": True, "mode": "configured_gpu", "configured": cfg, "device": by_name[0], "available_devices": avail_ids}
    if len(by_name) > 1:
        matching_ids = [d["id"] for d in by_name]
        return {
            "ok": False,
            "code": "configured_device_ambiguous",
            "mode": "error",
            "configured": cfg,
            "device": None,
            "available_devices": avail_ids,
            "error": f"Configured gpu_device={cfg!r} matches multiple GPUs ({', '.join(matching_ids)}). Choose a device ID.",
            "fix_cmd": _device_setup_cmd(matching_ids),
        }
    return {
        "ok": False,
        "code": "configured_device_missing",
        "mode": "error",
        "configured": cfg,
        "device": None,
        "available_devices": avail_ids,
        "error": f"Configured gpu_device={cfg!r} was not found on this host (available: {avail_ids or ['cpu']}).",
        "fix_cmd": _device_setup_cmd(avail_ids),
    }


def cuda_ordinal(device: dict | None) -> int:
    """Extract CUDA integer ordinal from a resolved device dict (default 0 for a sole unnamed CUDA GPU)."""
    if not isinstance(device, dict):
        return 0
    for field in ("id", "name"):
        m = re.search(r"\bcuda:(\d+)\b", str(device.get(field) or ""), re.IGNORECASE)
        if m:
            return int(m.group(1))
    return 0


def resolve_runtime_device(
    requested: str | None = "auto",
    *,
    cuda_count: int = 0,
    configured: str | None = None,
    gpu_required: bool = False,
) -> tuple[str, int | None]:
    """Resolve ('cpu', None) or ('cuda:N', N) for runtime workers without importing torch."""
    req = requested.strip().lower() if isinstance(requested, str) and requested.strip() else "auto"
    cfg = configured.strip() if isinstance(configured, str) and configured.strip() else None
    avail = [f"cuda:{i}" for i in range(max(0, int(cuda_count)))]

    if req == "cpu":
        if gpu_required:
            raise RuntimeError("This operation requires a CUDA GPU and does not support device='cpu'.")
        return "cpu", None

    uuid = os.environ.get("ARTPIPE_CARD_UUID")
    if uuid and cuda_count == 1 and uuid == os.environ.get("CUDA_VISIBLE_DEVICES"):
        if req not in ("cuda", "auto", cfg):
            raise RuntimeError(f"Requested {req} conflicts with gpu_device={cfg}")
        return "cuda:0", 0

    m_req = re.fullmatch(r"cuda:(\d+)", req)
    if m_req:
        idx = int(m_req.group(1))
        if 0 <= idx < cuda_count:
            return f"cuda:{idx}", idx
        fix = f"./art setup --set gpu_device={avail[0]} --by caller" if avail else "pass device='cpu' where supported"
        raise RuntimeError(f"Requested device 'cuda:{idx}' is unavailable (detected CUDA devices: {avail or ['none']}); {fix}.")

    if req not in ("auto", "cuda"):
        raise ValueError(f"Unsupported device {requested!r}; expected 'cuda', 'cuda:N', 'cpu', or 'auto'.")

    if cfg is not None:
        low_cfg = cfg.lower()
        if low_cfg == "auto":
            fix = f"./art setup --set gpu_device={avail[0]} --by caller" if avail else "./art setup --set gpu_device=cpu --by caller"
            raise RuntimeError(f"gpu_device='auto' is not allowed; configure an explicit device ({fix}).")
        if low_cfg == "cpu":
            if req == "cuda" or gpu_required:
                fix = f"./art setup --set gpu_device={avail[0]} --by caller" if avail else "run on a CUDA GPU host"
                raise RuntimeError(f"CUDA execution requested, but gpu_device is configured to 'cpu' ({fix}).")
            return "cpu", None
        m_cfg = re.fullmatch(r"cuda:(\d+)", low_cfg)
        if m_cfg:
            idx = int(m_cfg.group(1))
            if 0 <= idx < cuda_count:
                return f"cuda:{idx}", idx
            fix = f"./art setup --set gpu_device={avail[0]} --by caller" if avail else "./art setup --set gpu_device=cpu --by caller"
            raise RuntimeError(f"Configured gpu_device='cuda:{idx}' was not found (detected CUDA devices: {avail or ['none']}); fix: {fix}")
        fix = f"./art setup --set gpu_device={avail[0]} --by caller" if avail else "./art setup --set gpu_device=cpu --by caller"
        raise RuntimeError(f"Configured gpu_device={cfg!r} is not an active CUDA device (detected: {avail or ['none']}); fix: {fix}")

    if cuda_count == 1:
        return "cuda:0", 0
    if cuda_count > 1:
        raise RuntimeError(
            f"Multiple CUDA GPUs detected ({avail}) and gpu_device is not configured; "
            f"fix: ./art setup --set gpu_device={avail[0]} --by caller"
        )
    if req == "cuda" or gpu_required:
        raise RuntimeError("CUDA GPU required, but no CUDA device is available on this host.")
    return "cpu", None


def worker_card(torch, requested: str | None = None) -> str:
    """"cuda" or "cpu" for a worker with a process of its own, by `resolve_runtime_device`. Call it before anything else
    touches CUDA: on a machine with several cards it hides all but the configured one, so that plain "cuda" is that card."""
    import setup_settings

    asked = (requested or "auto").lower()
    hidden = os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1")
    if asked == "cpu" or hidden and asked == "auto":      # the caller hid the cards on purpose
        return "cpu"
    count = torch.cuda.device_count()      # asks the driver only, so a waiting worker stays off the card
    count = count if isinstance(count, int) else int(bool(torch.cuda.is_available()))
    _, ordinal = resolve_runtime_device(requested, cuda_count=count, configured=setup_settings.configured_gpu_device())
    if ordinal is None:
        return "cpu"
    if count > 1:
        shown = [part.strip() for part in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if part.strip()]
        os.environ["CUDA_VISIBLE_DEVICES"] = shown[ordinal] if ordinal < len(shown) else str(ordinal)
        os.environ["ARTPIPE_GPU_DEVICE"] = "cuda:0"      # what a process started from here has to call it
    return "cuda"


def host_facts(host: dict, *, comfyui: str | None = None, device: dict | None = None) -> dict:
    """The facts a host fingerprint is made from."""
    target = device
    if target is None:
        gpus = [d for d in annotate_devices(host.get("devices") or []) if d.get("type") != "cpu"]
        target = gpus[0] if len(gpus) == 1 else None
    clean_name = re.sub(r"^cuda:\d+\s+|\s*:\s*cudaMallocAsync$", "", str((target or {}).get("name") or "cpu")).strip()
    vram_raw = (target or {}).get("vram_mib")
    vram_gib = round(float(vram_raw) / 1024) if isinstance(vram_raw, (int, float)) and not isinstance(vram_raw, bool) else None
    payload = {
        "os": str(host.get("os") or ""),
        "arch": str(host.get("arch") or ""),
        "gpu_name": clean_name,
        "gpu_type": str((target or {}).get("type") or "cpu"),
        "gpu_vram_gib": vram_gib,
        "compute_capability": (target or {}).get("compute_capability"),
        "driver": (target or {}).get("driver"),
    }
    if comfyui:
        payload["comfyui"] = comfyui
    return payload


def facts_id(facts: dict) -> str:
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def host_fingerprint(host: dict, *, comfyui: str | None = None, device: dict | None = None) -> str:
    """Deterministic 16-hex host/GPU/driver fingerprint for staleness checks (H13)."""
    return facts_id(host_facts(host, comfyui=comfyui, device=device))


def host_gap(facts: dict, resolution: dict | None = None, why: str | None = None) -> str | None:
    """Why these facts do not identify the host, or None when they are complete. `why` is what went wrong with nvidia-smi."""
    resolution = resolution or {}
    if resolution.get("ok") is False:
        return why or resolution.get("error") or "no graphics card could be chosen"
    if resolution.get("mode") == "configured_cpu":
        return None
    if facts["gpu_type"] == "cuda":
        names = {"compute_capability": "compute capability", "driver": "driver version"}
        if missing := [text for key, text in names.items() if not facts.get(key)]:
            return f"{why or 'nvidia-smi is missing or did not list the card'}, so the card's {' and '.join(missing)} is unknown"
    elif facts["gpu_type"] == "cpu" and why:
        return f"{why}, so it is unknown which card is there"
    return None


def identify(host: dict, resolution: dict, why: str | None = None) -> dict:
    """Set `host_fingerprint`, `host_facts` and `host_unidentified` on an inventory. Incomplete facts give no fingerprint."""
    device = resolution.get("device")
    fingerprint = host_fingerprint(host, device=device)
    host["host_facts"] = host_facts(host, device=device)
    host["host_unidentified"] = host_gap(host["host_facts"], resolution, why)
    host["host_fingerprint"] = None if host["host_unidentified"] else fingerprint
    return host


def recorded_without_driver(recorded: str, facts: dict | None) -> bool:
    """True for an id that this same card gives when nvidia-smi reports nothing: it was recorded from incomplete facts."""
    return bool(facts and facts.get("gpu_type") == "cuda"
                and recorded == facts_id({**facts, "driver": None, "compute_capability": None}))


CUDA_DRIVER = {"cu130": 580}     # the oldest NVIDIA driver for a PyTorch build


def driver_note(pins: str, devices: list) -> str | None:
    """One sentence when the NVIDIA driver here is too old for the pinned PyTorch."""
    build = re.search(r"(?m)^torch==\S+\+(cu\d+)$", pins)
    need = build and CUDA_DRIVER.get(build[1])
    for device in devices if need else ():
        major = re.match(r"\d+", str(device.get("driver") or ""))
        if device.get("type") == "cuda" and major and int(major[0]) < need:
            return (f"The NVIDIA driver here is {device['driver']}, but the PyTorch of this Artpipe version needs {need} or newer: "
                    "update the driver before you install or update ComfyUI.")
    return None


def driver_change(recorded: str, recorded_facts: dict | None, facts: dict | None) -> tuple[str, str] | None:
    """(old, new) driver when that is the only difference and the recorded facts belong to the recorded id."""
    if not (isinstance(recorded_facts, dict) and facts and facts_id(recorded_facts) == recorded):
        return None
    old, new = recorded_facts.get("driver"), facts.get("driver")
    return (old, new) if old and new and old != new and {**recorded_facts, "driver": new} == facts else None


def _target(devices):
    sized = [d for d in devices if d.get("type") != "cpu" and _num(d.get("vram_mib")) is not None]
    return max(sized, key=lambda d: (not d.get("shared_memory", False), d["vram_mib"]), default=None)


def budget(host: dict, profile: dict, *, configured_device: str | None = None) -> list[str]:
    """Return advisory warnings comparing host inventory against an explicit profile dict."""
    if not isinstance(host, dict) or not isinstance(profile, dict):
        raise ValueError("host and profile must be JSON objects")
    extras = set(profile) - _PROFILE_KEYS
    if extras:
        raise ValueError(f"unsupported profile keys {sorted(extras)}")
    req = {}
    for k in profile:
        if (val := _num(profile[k])) is None:
            raise ValueError(f"profile {k} must be a non-negative finite number")
        req[k] = val
    warnings: list[str] = []
    res = host.get("device_resolution")
    if res is None and configured_device is not None:
        res = resolve_device(host.get("devices") or [], configured_device,
                             os_name=str(host.get("os") or "linux"), arch=str(host.get("arch") or "x86_64"))
    if req.get("min_vram_mib"):
        need = req["min_vram_mib"]
        if isinstance(res, dict):
            if not res["ok"]:
                warnings.append(f"{res['error']} (fix: {res['fix_cmd']})")
            elif res["mode"] == "configured_cpu":
                warnings.append(f"gpu_device is configured to 'cpu'; needs a GPU with at least {need:g} MiB VRAM")
            elif res["device"] is None:
                warnings.append(f"VRAM unavailable: no GPU accelerator; needs a GPU with at least {need:g} MiB VRAM")
            else:
                chosen = res["device"]
                label = f"configured device '{chosen['name']}'" if res["configured"] else f"device '{chosen['name']}'"
                if _num(chosen.get("vram_mib")) is None:
                    warnings.append(f"VRAM unavailable: {label} lacks vram_mib (profile min_vram_mib={need:g})")
                elif chosen["vram_mib"] < need:
                    deficit = need - chosen["vram_mib"]
                    warnings.append(f"{label} has {chosen['vram_mib']} MiB VRAM, below {need:g} MiB"
                                    f" ({deficit:g} MiB spill requires offload or smaller variant)")
                elif _num(chosen.get("free_mib")) is None:
                    warnings.append(f"free VRAM unavailable on {chosen['name']}")
                elif chosen["free_mib"] < need:
                    warnings.append(f"{label} has {chosen['free_mib']} MiB free VRAM, below {need:g} MiB")
                if chosen.get("shared_memory"):
                    warnings.append(f"{label} ({chosen['type']}) uses integrated/shared memory; usable VRAM shares host RAM")
        else:
            devs = [d for d in (host.get("devices") or []) if isinstance(d, dict)]
            gpus = [d for d in devs if d.get("type") != "cpu"]
            best = _target(gpus)
            if not devs:
                warnings.append(f"VRAM unavailable: no devices reported (profile min_vram_mib={need:g})")
            elif not gpus:
                warnings.append(f"VRAM unavailable: only CPU device reported, no GPU accelerator (profile min_vram_mib={need:g})")
            elif not best:
                warnings.append(f"VRAM unavailable: reported GPU devices lack vram_mib (profile min_vram_mib={need:g})")
            else:
                if best["vram_mib"] < need:
                    deficit = need - best["vram_mib"]
                    warnings.append(f"best single device '{best['name']}' has {best['vram_mib']} MiB VRAM, below {need:g} MiB"
                                    f" ({deficit:g} MiB spill requires offload support)")
                elif _num(best.get("free_mib")) is None:
                    warnings.append(f"free VRAM unavailable on {best['name']}")
                elif best["free_mib"] < need:
                    warnings.append(f"best single device '{best['name']}' has {best['free_mib']} MiB free VRAM, below {need:g} MiB")
                if best.get("shared_memory"):
                    warnings.append(f"best single device '{best['name']}' ({best['type']}) uses integrated/shared memory; usable VRAM shares host RAM")
    for label, hkey, pkey in (("system RAM", "ram_mib", "min_ram_mib"), ("free disk", "disk_free_mib", "min_disk_mib")):
        if req.get(pkey):
            if (have := _num(host.get(hkey))) is None:
                warnings.append(f"{label} unavailable (profile {pkey}={req[pkey]:g})")
            elif have < req[pkey]:
                warnings.append(f"{label} {int(have)} MiB is below {req[pkey]:g} MiB")
            elif hkey == "ram_mib" and "ram_available_mib" in host:
                free = _num(host["ram_available_mib"])
                if free is None:
                    warnings.append("available system RAM unknown")
                elif free < req[pkey]:
                    warnings.append(f"available system RAM {int(free)} MiB is below {req[pkey]:g} MiB")
    return warnings

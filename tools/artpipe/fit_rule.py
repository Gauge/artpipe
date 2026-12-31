"""One fit rule for plan, doctor, model facts and tune.

ComfyUI with its default flags manages memory itself and partly offloads weights, so a static VRAM
estimate above the card's size is not proof that a model cannot run. The rule, in order:

1. A measured successful run of the same model files on the same device, server flags and host
   fingerprint proves fit (`fit_source: measured_run`).
2. A measured out-of-memory failure on that configuration proves it does not fit (`measured_oom`, stop).
3. A need larger than VRAM plus available RAM is impossible (`exceeds_vram_plus_ram`, stop).
4. A static estimate above VRAM is a warning only (`estimate`, "may not fit, unverified").
5. Otherwise the estimate fits (`estimate`).

Evidence lives in `data/artpipe/cache/fit-evidence/<model>/<key>.json` under the runtime home and is
reused until the host fingerprint changes. Nothing here picks a device, placement or variant.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import secrets
from typing import Any

SCHEMA = "artpipe.fit_evidence/1"
_NOT_MEMORY_FLAGS = {"--listen": 1, "--port": 1, "--disable-auto-launch": 0, "--output-directory": 1,
                     "--input-directory": 1, "--temp-directory": 1, "--user-directory": 1,
                     "--extra-model-paths-config": 1, "--verbose": 1, "--log-stdout": 0,
                     "--enable-cors-header": 1, "--front-end-version": 1}
_OOM_RE = re.compile(r"out of memory|outofmemory|cuda error: out of memory|allocation on device|"
                     r"not enough memory|failed to allocate|hip out of memory|mps backend out of memory", re.I)


def server_flags(argv: Any) -> list[str]:
    """Memory-relevant ComfyUI launch flags (paths, ports and logging dropped)."""
    if not isinstance(argv, (list, tuple)):
        return []
    out, skip = [], 0
    for arg in list(argv)[1:]:
        if skip:
            skip -= 1
            continue
        name = str(arg).split("=", 1)[0]
        if name in _NOT_MEMORY_FLAGS:
            skip = _NOT_MEMORY_FLAGS[name] if "=" not in str(arg) else 0
            continue
        out.append(str(arg))
    return out


def flags_hash(argv: Any) -> str:
    return hashlib.sha256(json.dumps(server_flags(argv)).encode()).hexdigest()[:16]


def files_id(profile: dict | None) -> str:
    files = (profile or {}).get("files") or {}
    return hashlib.sha256(json.dumps(files, sort_keys=True, default=str).encode()).hexdigest()[:16]


def is_oom(message: Any) -> bool:
    return bool(_OOM_RE.search(str(message or "")))


def stats_device(stats: dict | None) -> dict:
    devs = [d for d in ((stats or {}).get("devices") or []) if isinstance(d, dict)]
    if not devs:
        return {}
    d = devs[0]
    total = d.get("vram_total")
    return {"name": d.get("name"), "type": d.get("type"),
            "vram_mib": int(total // 2**20) if isinstance(total, (int, float)) else None,
            "shared_memory": bool(d.get("type") in ("mps", "cpu"))}


def _dir(root: Path, model_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(model_id))
    return Path(root) / "data/artpipe/cache/fit-evidence" / safe


def record(root: Path, model_id: str, profile: dict | None, stats: dict | None, *, ok: bool,
           host_fingerprint: str | None, peak_vram_mib: Any = None, initial_vram_mib: Any = None,
           peak_ram_mib: Any = None, manifest: str | None = None, error: str | None = None) -> Path | None:
    """Store one measured outcome. Successful runs and OOM failures are both evidence."""
    dev = stats_device(stats)
    if not dev.get("name"):
        return None
    argv = ((stats or {}).get("system") or {}).get("argv")
    doc = {
        "schema": SCHEMA,
        "model": model_id,
        "ok": bool(ok),
        "files_id": files_id(profile),
        "measured_on": dev,
        "server_flags": server_flags(argv),
        "server_flags_hash": flags_hash(argv),
        "host_fingerprint": host_fingerprint,
        "peak_vram_mib": peak_vram_mib,
        "initial_vram_mib": initial_vram_mib,
        "peak_ram_mib": peak_ram_mib,
        "manifest": manifest,
        "error": (str(error)[:300] if error else None),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    key = hashlib.sha256(json.dumps([doc["files_id"], dev.get("name"), doc["server_flags_hash"],
                                     host_fingerprint, doc["ok"]]).encode()).hexdigest()[:20]
    path = _dir(root, model_id) / f"{key}.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{secrets.token_hex(4)}.tmp")
        tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        return None
    return path


def lookup(root: Path, model_id: str, profile: dict | None, *, host_fingerprint: str | None,
           device_name: str | None = None, argv: Any = None) -> dict | None:
    """Latest evidence for these model files on this host. Device and flags must match when known."""
    d = _dir(root, model_id)
    if not d.is_dir():
        return None
    fid = files_id(profile)
    fh = flags_hash(argv) if argv is not None else None
    best = None
    for p in d.glob("*.json"):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if doc.get("files_id") != fid or (host_fingerprint and doc.get("host_fingerprint") != host_fingerprint):
            continue
        if device_name and (doc.get("measured_on") or {}).get("name") != device_name:
            continue
        if fh and doc.get("server_flags_hash") != fh:
            continue
        doc["flags_verified"] = fh is not None
        # A later OOM on the same configuration outranks an older success and vice versa.
        if best is None or str(doc.get("date")) > str(best.get("date")):
            best = doc
    return best


def decide(required_vram_mib: Any, device_vram_mib: Any, available_ram_mib: Any = None, *,
           evidence: dict | None = None, device_type: str | None = "cuda") -> dict:
    """Apply the rule. `fits` is True, False or None (unverified); `stop` only on proof of failure."""
    out: dict[str, Any] = {"required_vram_mib": required_vram_mib, "device_vram_mib": device_vram_mib}
    if evidence:
        base = {"measured_on": evidence.get("measured_on"), "server_flags_hash": evidence.get("server_flags_hash"),
                "peak_vram_mib": evidence.get("peak_vram_mib"), "manifest": evidence.get("manifest"),
                "date": evidence.get("date"), "flags_verified": evidence.get("flags_verified", True)}
        if evidence.get("ok"):
            return {**out, **base, "fits": True, "fit_source": "measured_run", "stop": False}
        return {**out, **base, "fits": False, "fit_source": "measured_oom", "stop": True,
                "message": "out of memory measured on this device, server flags and model files"}
    if device_type == "cpu" or not isinstance(required_vram_mib, (int, float)) or not isinstance(device_vram_mib, (int, float)):
        return {**out, "fits": None, "fit_source": "unknown", "stop": False}
    if required_vram_mib <= device_vram_mib:
        return {**out, "fits": True, "fit_source": "estimate", "stop": False}
    if isinstance(available_ram_mib, (int, float)) and required_vram_mib > device_vram_mib + available_ram_mib:
        return {**out, "fits": False, "fit_source": "exceeds_vram_plus_ram", "stop": True,
                "available_ram_mib": available_ram_mib,
                "message": "needs more than VRAM plus available RAM; cannot run on this host"}
    return {**out, "fits": None, "fit_source": "estimate", "stop": False,
            "warning": "may not fit, unverified: static estimate exceeds VRAM; ComfyUI may offload part of the weights"}


def host_fingerprint_id(home: Path) -> str | None:
    try:
        import model_profiles as profiles

        return profiles.configured_host_summary(home)["host_fingerprint"]["id"]
    except Exception:
        return None

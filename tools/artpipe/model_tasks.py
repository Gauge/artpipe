"""Per-task tested model recommendations for 2D human character workflows.

Combines checked-in measurements (`workflows/artpipe/character2d/tasks.json`) with any
local sweep results (`data/artpipe/models/tasks_2d.json`) so an interfacing AI agent can
read tested models, pass rates, device-labeled GPU seconds and VRAM, configured-host fit
facts, storage-cap facts, licences and defaults in a single call (`./art models --tasks [TASK...]`).

Top-level imports stay stdlib-only.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

import paths

SCHEMA = "artpipe.character2d_tasks/1"
CHECKED_IN = "workflows/artpipe/character2d/tasks.json"
RUNTIME_OVERLAY = "data/artpipe/models/tasks_2d.json"
KNOWN_TASKS = ("base_image", "hand_repair", "crop_repair", "turn_step", "expression")
# Device class the checked-in table was measured on (host_info.device_class shape; no product names).
REFERENCE_BENCHMARK_DEVICE = {"vendor": "nvidia", "type": "cuda", "vram_gib": 16, "arch": "sm_120", "shared_memory": False}

TASK_DEFAULTS = {
    "base_image": {"description": "Base 2D character front view from a character brief", "kind": "character", "default": "klein"},
    "hand_repair": {"description": "Repair malformed hands on a 2D character crop or close-up", "kind": "edit", "default": "klein"},
    "crop_repair": {"description": "Local element, garment, ornament or seam crop repair in place", "kind": "edit", "default": "klein"},
    "turn_step": {"description": "Turnaround yaw step (45, 90, 135, 180 deg) from approved front/previous view", "kind": "edit", "default": "klein"},
    "expression": {"description": "2D character facial expression edits from approved neutral front or portrait", "kind": "edit", "default": "klein"},
}


def _code_root() -> Path:
    import model_profiles as profiles
    return Path(profiles.ROOT)


def _runtime_home() -> Path:
    import model_profiles as profiles
    return Path(profiles.runtime_home)


def _sort_key(entry: dict) -> tuple:
    tested = int(entry.get("tested") or 0)
    has_data = 1 if tested > 0 else 0
    is_general = 1 if (has_data and not entry.get("preliminary") and int(entry.get("cases_tested") or tested) >= 8) else 0
    pr = float(entry.get("pass_rate") or 0.0)
    rpr = float(entry["review_pass_rate"]) if entry.get("review_pass_rate") is not None else -1.0
    gpr = float(entry.get("gate_pass_rate") or 0.0)
    gpu_s = float(entry.get("gpu_seconds") or 9999.0)
    return (-has_data, -is_general, -pr, -rpr, -gpr, gpu_s, str(entry.get("id", "")))


def _label_measurements(entries: list[dict], default_device: dict | None) -> None:
    if not default_device:
        return
    for m in entries:
        if isinstance(m, dict) and (m.get("gpu_seconds") is not None or m.get("vram_mib") is not None):
            if not m.get("measured_on"):
                m["measured_on"] = dict(default_device)


def _merge_task(base_task: dict, overlay_task: dict) -> dict:
    merged = deepcopy(base_task)
    for k in ("description", "kind", "default", "tested_settings", "tuning_signals", "preliminary_note"):
        if overlay_task.get(k) is not None:
            merged[k] = deepcopy(overlay_task[k])
    by_id = {m["id"]: deepcopy(m) for m in merged.get("models", []) if isinstance(m, dict) and "id" in m}
    for m in overlay_task.get("models", []):
        if isinstance(m, dict) and "id" in m:
            by_id[m["id"]] = deepcopy(m)
    ordered = sorted(by_id.values(), key=_sort_key)
    merged["models"] = ordered
    passing = [m for m in ordered if (m.get("tested") or 0) > 0 and (m.get("pass_rate") or 0) > 0]
    if passing:
        merged["recommended"] = passing[0]["id"]
    elif overlay_task.get("recommended"):
        merged["recommended"] = overlay_task["recommended"]
    else:
        merged.setdefault("recommended", merged.get("default", "klein"))
    return merged


def load_tasks(*, root: Path | None = None, home: Path | None = None) -> dict:
    root = Path(root or _code_root())
    home = Path(home or _runtime_home())
    checked_path = root / CHECKED_IN
    doc = {"schema": SCHEMA, "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "tasks": {}}
    if checked_path.is_file():
        loaded = json.loads(checked_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("tasks"), dict):
            from model_records import vram_baselines

            doc = deepcopy(loaded)
            checked_device = doc.get("measured_on") or REFERENCE_BENCHMARK_DEVICE
            baselines = vram_baselines(root)
            for tdoc in doc["tasks"].values():
                if isinstance(tdoc, dict):
                    entries = tdoc.get("models", [])
                    for entry in entries:
                        if not isinstance(entry, dict):
                            continue
                        ref = entry.get("vram_baseline")
                        if isinstance(ref, str) and entry.get("vram_mib") is None and ref in baselines:
                            baseline = baselines[ref]
                            entry["vram_mib"] = baseline["value"]
                            entry.setdefault("measured_on", baseline.get("measured_on"))
                    _label_measurements(entries, checked_device)
    for tname, meta in TASK_DEFAULTS.items():
        doc["tasks"].setdefault(tname, {**meta, "recommended": meta["default"], "models": []})
    overlay_path = home / RUNTIME_OVERLAY
    if overlay_path.is_file():
        try:
            overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
            overlay_device = overlay.get("measured_on")
            if overlay.get("host_fingerprint"):
                doc["overlay_host_fingerprint"] = overlay["host_fingerprint"]
                doc["overlay_host_facts"] = overlay.get("host_facts")
            for tname, otask in (overlay.get("tasks") or {}).items():
                if isinstance(otask, dict):
                    otask_copy = deepcopy(otask)
                    _label_measurements(otask_copy.get("models", []), overlay_device)
                    base_task = doc["tasks"].get(tname, {
                        "description": otask_copy.get("description", tname),
                        "kind": otask_copy.get("kind", "image"),
                        "default": otask_copy.get("default", "klein"),
                        "models": [],
                    })
                    doc["tasks"][tname] = _merge_task(base_task, otask_copy)
            if overlay.get("updated"):
                doc["updated"] = max(str(doc.get("updated", "")), str(overlay["updated"]))
        except (OSError, ValueError):
            pass
    for tname, tdoc in doc["tasks"].items():
        tdoc["models"] = sorted(tdoc.get("models", []), key=_sort_key)
    return doc


def _detect_host(home: Path) -> dict:
    import host_info
    import probe
    import setup_settings

    info = host_info.inventory(home)
    if not info["devices"]:
        info["devices"] = probe.offline_devices(ram_mib=info.get("ram_mib"))
    info["devices"] = host_info.annotate_devices(
        info["devices"], os_name=str(info.get("os") or "linux"), arch=str(info.get("arch") or "x86_64")
    )
    cfg = setup_settings.configured_gpu_device(home=home)
    info["device_resolution"] = host_info.resolve_device(
        info["devices"], cfg, os_name=str(info.get("os") or "linux"), arch=str(info.get("arch") or "x86_64")
    )
    return host_info.identify(info, info["device_resolution"], probe.nvidia_problem())


def query_tasks(
    tasks: list[str] | tuple[str, ...] = (),
    *,
    root: Path | None = None,
    home: Path | None = None,
    host: dict | None = None,
) -> dict:
    home_resolved = Path(home or _runtime_home())
    root_resolved = Path(root or _code_root())
    doc = load_tasks(root=root_resolved, home=home_resolved)
    all_tasks = deepcopy(doc["tasks"])
    import host_info
    import model_fetch
    import model_profiles as profiles
    import model_registry
    import setup_settings
    from model_records import fits_card

    policy = model_fetch.load_setup_policy(home_resolved)
    comm_pref = policy.get("commercial_use")
    if comm_pref is True:
        comm_pref = "yes"
    elif comm_pref is False:
        comm_pref = "no"
    elif isinstance(comm_pref, str):
        comm_pref = comm_pref.strip().lower()
    else:
        comm_pref = None

    if comm_pref == "yes":
        for tdoc in all_tasks.values():
            passing_comm = [
                m for m in tdoc.get("models", [])
                if (m.get("tested") or 0) > 0 and (m.get("pass_rate") or 0) > 0 and m.get("commercial_use") == "yes"
            ]
            if passing_comm:
                if tdoc.get("recommended") and tdoc["recommended"] != passing_comm[0]["id"]:
                    tdoc["best_any_license"] = tdoc["recommended"]
                tdoc["recommended"] = passing_comm[0]["id"]

    if tasks:
        unknown = [t for t in tasks if t not in all_tasks]
        if unknown:
            raise ValueError(f"Unknown 2D character task {unknown}; available: {sorted(all_tasks)}")
        selected = {t: all_tasks[t] for t in tasks}
    else:
        selected = all_tasks

    host_doc = deepcopy(host) if isinstance(host, dict) else _detect_host(home_resolved)
    cfg_dev = setup_settings.configured_gpu_device(home=home_resolved)
    res = host_doc.get("device_resolution")
    if not isinstance(res, dict):
        res = host_info.resolve_device(
            host_doc.get("devices") or [],
            cfg_dev,
            os_name=str(host_doc.get("os") or "linux"),
            arch=str(host_doc.get("arch") or "x86_64"),
        )
    target_dev = res.get("device")
    dev_vram = target_dev.get("vram_mib") if isinstance(target_dev, dict) else None
    free_vram = target_dev.get("free_mib") if isinstance(target_dev, dict) else None
    if "host_fingerprint" not in host_doc:
        host_doc = host_info.identify(dict(host_doc), res)
    fp, facts, unknown = (host_doc.get(key) for key in ("host_fingerprint", "host_facts", "host_unidentified"))
    storage = setup_settings.storage_facts(home_resolved, free_mib_override=host_doc.get("disk_free_mib"))

    # Annotate each candidate with factual VRAM and storage fit without auto-swapping recommendations.
    try:
        all_profs = {}
        for pname in sorted(set(profiles.BASE) | set(profiles._profile_names())):
            try:
                all_profs[pname] = profiles.metadata(pname)
            except Exception:
                continue
        locks = profiles.locks()
    except Exception:
        all_profs, locks = {}, ()

    for tdoc in selected.values():
        for m in tdoc.get("models", []):
            mid = m.get("id")
            prof = all_profs.get(mid) if isinstance(mid, str) else None
            pfacts = profiles.facts(mid, prof, locks) if prof else {}
            req_vram = m.get("vram_mib")
            if req_vram is None and pfacts:
                default_cost = next((c for c in pfacts.get("costs", ()) if c.get("method") == "default"), {})
                req_vram = default_cost.get("vram_mib") or (prof.get("budget") or {}).get("min_vram_mib")
            if req_vram is not None and m.get("vram_mib") is None:
                m["vram_mib"] = req_vram
            if pfacts:
                m.setdefault("installed", pfacts.get("installed"))
                m.setdefault("weights_mib", pfacts.get("weights_mib"))

            if not res.get("ok"):
                m["fits_device"] = None
                m["fits_free_vram"] = None
            elif target_dev is None:
                m["fits_device"] = False if req_vram else True
                m["fits_free_vram"] = False if req_vram else True
            elif req_vram is not None:
                m["fits_device"] = fits_card(mid, req_vram, dev_vram) if dev_vram is not None else None
                m["fits_free_vram"] = (free_vram >= req_vram) if free_vram is not None else None
                if m["fits_device"] is False:
                    m["vram_deficit_mib"] = int(req_vram - dev_vram)

            missing_mib = pfacts.get("missing_mib") if pfacts else None
            if pfacts.get("installed", m.get("installed")) is True or missing_mib == 0:
                m["fits_storage"] = True
            elif missing_mib is not None:
                rem_cap = storage.get("remaining_cap_mib")
                free_disk = storage.get("disk_free_mib")
                cap_ok = True if rem_cap is None else (missing_mib <= rem_cap and not storage.get("cap_exceeded"))
                disk_ok = True if free_disk is None else (missing_mib <= free_disk)
                m["fits_storage"] = bool(cap_ok and disk_ok)

    host_summary = {
        "configured_device": res.get("configured"),
        "target_device": (target_dev["id"] if isinstance(target_dev, dict)
                          else ("cpu" if res.get("mode") == "configured_cpu" else None)),
        "device_name": target_dev.get("name") if isinstance(target_dev, dict) else None,
        "vram_mib": dev_vram,
        "free_mib": free_vram,
        "host_fingerprint": fp,
    }
    if not res.get("ok"):
        host_summary["device_error"] = {
            "code": res.get("code"),
            "error": res.get("error"),
            "available_devices": res.get("available_devices", []),
            "fix_cmd": res.get("fix_cmd"),
        }

    out = {
        "ok": True,
        "schema": SCHEMA,
        "updated": doc.get("updated"),
        "host": host_summary,
        "storage": storage,
        "tasks": selected,
    }
    overlay_fp = doc.get("overlay_host_fingerprint")
    if unknown:
        host_summary["host_unidentified"] = unknown
    elif overlay_fp and overlay_fp != fp and not host_info.recorded_without_driver(overlay_fp, facts):
        out["stale_overlay"] = {
            "recorded_host_fingerprint": overlay_fp,
            "current_host_fingerprint": fp,
            "fix_cmd": "Remove stale data/artpipe/models/tasks_2d.json, or re-measure on this host with tools/dev/art-dev sweep from a dev checkout",
        }
        if change := host_info.driver_change(overlay_fp, doc.get("overlay_host_facts"), facts):
            out["stale_overlay"]["driver"] = dict(zip(("recorded", "current"), change))
    if comm_pref in ("yes", "no", "unsure"):
        out["commercial_use"] = comm_pref
    return out


def _weaker_evidence(new: dict, old: dict) -> str | None:
    """Why `new` is weaker evidence than `old` for the same model, or None."""
    if new.get("preliminary") and not old.get("preliminary"):
        return "preliminary row would replace a non-preliminary one"
    n, o = new.get("cases_tested"), old.get("cases_tested")
    if isinstance(n, int) and isinstance(o, int) and n < o:
        return f"{n} cases tested would replace {o}"
    return None


def record_sweep_results(
    task: str,
    entries: list[dict],
    *,
    write_checked_in: bool = False,
    root: Path | None = None,
    home: Path | None = None,
    measured_on: dict | None = None,
    host_fingerprint: str | None = None,
    replace: bool = False,
    conflicts: list | None = None,
) -> Path:
    """Upsert measured sweep model summaries into the runtime overlay (or checked-in table).

    A row never silently replaces an existing row for the same model id. Weaker evidence (preliminary over
    non-preliminary, or fewer `cases_tested`) is not written unless `replace`; each skipped row is appended to
    `conflicts`. A written row that replaces another keeps it under `history` (newest first, at most 5)."""
    root = Path(root or _code_root())
    home = Path(home or _runtime_home())
    from render_lock import render_lock

    facts = None
    if measured_on is None or (not write_checked_in and host_fingerprint is None):
        host_doc = _detect_host(home)
        dev = (host_doc.get("device_resolution") or {}).get("device")
        if measured_on is None and isinstance(dev, dict):
            import host_info
            measured_on = host_info.device_class(dev)
        if not write_checked_in and host_fingerprint is None:
            host_fingerprint, facts = host_doc.get("host_fingerprint"), host_doc.get("host_facts")

    tagged_entries = deepcopy(entries)
    _label_measurements(tagged_entries, measured_on)

    lock_file = paths.contained(home, "data/artpipe/install.lock")
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with render_lock(lock_file):
        target = (root / CHECKED_IN) if write_checked_in else paths.contained(home, RUNTIME_OVERLAY)
        target.parent.mkdir(parents=True, exist_ok=True)
        current = {"schema": SCHEMA, "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "tasks": {}}
        if target.is_file():
            try:
                loaded = json.loads(target.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("tasks"), dict):
                    current = loaded
            except (OSError, ValueError):
                pass
        if measured_on:
            current["measured_on"] = measured_on
        if not write_checked_in and host_fingerprint:
            current["host_fingerprint"] = host_fingerprint
            current.pop("host_facts", None)
            if facts:
                current["host_facts"] = facts
        base_meta = TASK_DEFAULTS.get(task, {"description": task, "kind": "image", "default": "klein"})
        existing_task = current["tasks"].get(task, {**base_meta, "recommended": base_meta["default"], "models": []})
        old_rows = {m["id"]: m for m in existing_task.get("models", []) if isinstance(m, dict) and "id" in m}
        incoming = []
        for row in tagged_entries:
            old = old_rows.get(row.get("id")) if isinstance(row, dict) else None
            if old is None or old == row:
                incoming.append(row)
                continue
            if _weaker_evidence(row, old) and not replace:
                if conflicts is not None:
                    conflicts.append({"id": row["id"], "kept": "existing", "reason": _weaker_evidence(row, old),
                                      "fix": "rerun with more cases, or pass replace to overwrite (the old row is kept in history)"})
                continue
            prior = {k: v for k, v in old.items() if k != "history"}
            incoming.append({**row, "history": [prior, *old.get("history", [])][:5]})
        updated_task = _merge_task(existing_task, {"models": incoming})
        current["tasks"][task] = updated_task
        current["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(current, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(target)
        return target

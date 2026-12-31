"""Per-step placement budgets, CPU thread budgeting and Blender discovery."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

import host_info
import looklock
import model_profiles as profiles
import placement

_POS_INT_RE = re.compile(r"\+?[0-9]+")


def _cost(j, profile, rows):
    """Select only an exact method/argument and matching workload."""
    args = placement.options(j)
    matches = []
    for row in rows:
        if row["method"] != args["method"] or row.get("weight_dtype","default") != j.get("weight_dtype","default"):
            continue
        selection = {k:row[k] for k in ("method","flags") if k in row}
        if placement.requirements([{"offload":selection}]) != placement.requirements([j]):
            continue
        scope = row["workload"]
        # Avoid assuming an input-dependent canvas or an unpriced reference.
        if "width" in scope and j["kind"] in profiles.REPAIR + ["edit"]:
            if "width" not in j or "height" not in j:
                continue
        if j["kind"] in (*profiles.DRAW, "pose"):
            w, h = profiles.canvas_size(j, (832, 1216) if j["kind"] == "pose" else None)
        else:
            w, h = (1024, 1024)
        audio_sec = profiles.AUDIO_SECONDS.get(profiles.audio_mode(j)) if j["kind"] in profiles.AUDIO else None
        defaults = {"batch":j.get("batch_size",1), "width":w, "height":h, "resolution":512,
                    "material":"pbr", "texture_size":1024,
                    "steps":profiles.usual_steps(profile["family"]),
                    "seconds":audio_sec}
        # Steps run one after another, so their number changes a picture's time and not its memory.
        free = {"steps"} if j["kind"] in (*profiles.DRAW, "pose") else set()
        if all(j.get(k,defaults.get(k)) == v for k,v in scope.items() if k not in free):
            told = free & scope.keys() and j.get("steps", defaults["steps"]) != scope["steps"]
            matches.append({**{k: v for k, v in row.items() if k != "seconds"}, "estimated": True} if told else row)
    if matches:
        return max(matches, key=lambda row: len(row["workload"]))
    return {"vram_mib":None, "ram_mib":None, "slowdown":None, "estimated":None}


def selections(steps, locks, selected=None, invalid=()):
    """One row per use. Never collapse different placements of the same files."""
    from model_records import default_size
    if selected is None:
        selected = profiles.selected(steps)
    applied = list(profiles.assignments(steps))
    catalog = {name: profiles.facts(name, selected[name], locks, invalid)
               for name in dict.fromkeys(name for _, name in applied)}
    result = []
    for j,name in applied:
        profile = selected[name]
        info = catalog[name]
        cost = _cost(j,profile,info["costs"])
        row = {"id":j.get("id"), "model":name, **placement.options(j),
               **{k:v for k,v in info.items() if k!="costs"}, **cost}
        if not default_size(j):
            row["above_default_size"] = True
        if "weight_dtype" in j:
            row["weight_dtype"] = j["weight_dtype"]
        if profile.get("precision"):
            row["precision"] = profile["precision"]
        measured_on = cost.get("measured_on") or profile.get("measured_on")
        if measured_on:
            row["measured_on"] = measured_on
        # Different regional profiles can point to the same pinned weight.
        controls = {r.get("controlnet", profiles.DEFAULT_CONTROLNET) for r in profiles.controls(j)}
        guides = {control: selected[control] for control in controls}
        extra = sum(r["bytes"] for r in profiles.weight_rows(guides, locks)) if guides else 0
        if any(profiles.ip_references(j)):
            extra += sum(r["bytes"] for r in locks if r["group"] == "reference")
        for filename in {item["file"] for item in looklock.adapters(j) if not looklock.supplied(item)}:
            rec = looklock.fetched_lora(filename)
            rel_name = rec["slot_file"] if rec else filename
            path = profiles.loader_path(profiles.runtime_home, profiles.relative_file("lora", rel_name))
            if path.is_file() and path.resolve().is_relative_to(profiles.runtime_home):
                extra += path.stat().st_size
        if extra:
            row["aux_weights_mib"] = (extra + 2**20 - 1)//2**20
            row["weights_mib"] += row["aux_weights_mib"]
            for key in ("vram_mib","ram_mib"):
                if row.get(key):
                    row[key] += row["aux_weights_mib"]
                    row["estimated"] = True
        budget = dict(profile.get("budget",{}))
        explicit = row["method"]!="default" or "flags" in row or j.get("weight_dtype","default")!="default"
        for key in ("vram_mib","ram_mib"):
            if explicit:
                budget.pop("min_"+key,None)
            if row.get(key) is not None:
                budget.setdefault("min_"+key,row[key])
        if cost.get("disk_mib") is not None:
            budget["min_disk_mib"] = max(cost["disk_mib"],budget.get("min_disk_mib",0))
        result.append((row,budget))
    return result


def assess(host, selections, *, measured_peaks=None):
    from model_records import small_card, vram_baselines
    measured = vram_baselines()
    peaks = measured_peaks or {}
    total = ((host.get("device_resolution") or {}).get("device") or {}).get("vram_mib")
    warnings = []
    for row, budget in selections:
        label = f"{row['id'] or ''} {row['model']} ({row['method']})".strip()
        # A default placement with a measured model requirement is costed in runnability.
        has_peak = peaks.get(row.get("id")) is not None
        if not budget and row.get("vram_mib") is None and not has_peak and not (
                row["method"] == "default" and row["model"] in measured):
            warnings.append(f"{label}: no matching memory estimate")
        if total and budget.get("min_vram_mib", 0) > total and row["method"] == "default" and (
                not row.get("above_default_size") and small_card([row["model"]], total)):
            budget = {key: value for key, value in budget.items() if key != "min_vram_mib"}   # it ran on such a card
        warnings.extend(f"{label}: {warning}" for warning in host_info.budget(host,budget))
    return warnings


def fit_options(host, selections, locks, *, selected=None, root=None, stats=None):
    """Structured non-fitting diagnostics with smaller variants and offload options (H1-H5).

    The shared fit rule (fit_rule.py) decides severity: a measured run on this device, server
    flags and model files removes the issue, a measured OOM or a need above VRAM plus RAM stops,
    and a static estimate above VRAM is only a warning.
    """
    import fit_rule
    from model_records import small_card

    fp_id = fit_rule.host_fingerprint_id(root) if root is not None else None
    argv = ((stats or {}).get("system") or {}).get("argv") if stats else None
    res = host.get("device_resolution")
    if not isinstance(res, dict):
        import setup_settings
        cfg = setup_settings.configured_gpu_device()
        res = host_info.resolve_device(host.get("devices") or [], cfg,
                                       os_name=str(host.get("os") or "linux"),
                                       arch=str(host.get("arch") or "x86_64"))
    dev = res.get("device")
    dev_vram = dev.get("vram_mib") if isinstance(dev, dict) else None
    free_vram = dev.get("free_mib") if isinstance(dev, dict) else None
    all_profiles = None
    issues = []
    for row, budget in selections:
        need = row.get("vram_mib")
        if need is None:
            need = budget.get("min_vram_mib")
        if not need:
            continue
        need = int(need)
        reason = None
        if not res.get("ok"):
            reason = res.get("code") or "device_config_error"
        elif dev is None:
            reason = "no_gpu"
        elif dev_vram is not None and dev_vram < need:
            reason = "insufficient_vram"
        elif free_vram is not None and free_vram < need:
            reason = "insufficient_free_vram"
        if not reason:
            continue
        decision = None
        if reason in ("insufficient_vram", "insufficient_free_vram"):
            prof_row = (selected or {}).get(row["model"]) or {}
            evidence = fit_rule.lookup(root, row["model"], prof_row, host_fingerprint=fp_id,
                                       device_name=fit_rule.stats_device(stats).get("name") if stats else None,
                                       argv=argv) if root is not None and prof_row else None
            decision = fit_rule.decide(need, dev_vram if reason == "insufficient_vram" else free_vram,
                                       host.get("ram_available_mib"), evidence=evidence,
                                       device_type=dev.get("type") if isinstance(dev, dict) else None)
            if decision["fit_source"] == "measured_run":
                continue
            if (decision["fit_source"] != "measured_oom" and reason == "insufficient_vram"
                    and row.get("method") == "default" and not row.get("above_default_size")
                    and small_card([row["model"]], dev_vram)):
                continue

        if all_profiles is None:
            all_profiles = {}
            for pname in sorted(set(profiles.BASE) | set(profiles._profile_names())):
                try:
                    all_profiles[pname] = profiles.metadata(pname)
                except Exception:
                    continue
        model_name = row["model"]
        prof = (selected or all_profiles).get(model_name) or all_profiles.get(model_name) or {}
        family = prof.get("family")
        limit_mib = free_vram if reason == "insufficient_free_vram" else dev_vram

        smaller_variants = []
        if family:
            for cand_name, cand_prof in sorted(all_profiles.items()):
                if cand_name == model_name or cand_prof.get("family") != family:
                    continue
                cand_facts = profiles.facts(cand_name, cand_prof, locks)
                default_cost = next((c for c in cand_facts.get("costs", ()) if c.get("method") == "default"), {})
                cand_vram = default_cost.get("vram_mib") or (cand_prof.get("budget") or {}).get("min_vram_mib")
                if cand_vram is not None and cand_vram < need:
                    item = {
                        "variant": cand_name,
                        "weights_mib": cand_facts.get("weights_mib"),
                        "vram_mib": cand_vram,
                        "installed": cand_facts.get("installed"),
                    }
                    if cand_prof.get("precision"):
                        item["precision"] = cand_prof["precision"]
                    if limit_mib is not None:
                        item["fits_available_vram"] = cand_vram <= limit_mib
                    smaller_variants.append(item)

        offload_opts = []
        if prof:
            own_facts = profiles.facts(model_name, prof, locks)
            for c in own_facts.get("costs", ()):
                method = c.get("method")
                c_vram = c.get("vram_mib")
                if method in (None, "default"):
                    continue
                if reason == "no_gpu" and method != "cpu":
                    continue
                if reason != "no_gpu" and (c_vram is None or c_vram >= need):
                    continue
                opt = {
                    "method": method,
                    "vram_mib": c_vram,
                    "ram_mib": c.get("ram_mib"),
                    "slowdown": c.get("slowdown"),
                }
                if c.get("seconds") is not None:
                    opt["seconds"] = c["seconds"]
                if c.get("measured_on"):
                    opt["measured_on"] = c["measured_on"]
                if c.get("flags"):
                    opt["flags"] = c["flags"]
                if limit_mib is not None and c_vram is not None:
                    opt["fits_available_vram"] = c_vram <= limit_mib
                offload_opts.append(opt)

        entry = {
            "id": row.get("id"),
            "model": model_name,
            "method": row.get("method"),
            "reason": reason,
            "required_vram_mib": need,
            "device": dev.get("id") if isinstance(dev, dict) else None,
            "device_vram_mib": dev_vram,
            "free_vram_mib": free_vram,
            "options": {
                "smaller_variants": smaller_variants,
                "offload": offload_opts,
                "target_machine": f"Run on a machine with a GPU of at least {need} MiB VRAM",
            },
        }
        if decision is not None:
            entry.update(fit_source=decision["fit_source"], severity="stop" if decision["stop"] else "warning",
                         message=decision.get("message") or decision.get("warning"))
        if not res.get("ok"):
            entry["error"] = res.get("error")
            entry["fix_cmd"] = res.get("fix_cmd")
        elif reason == "no_gpu":
            entry["message"] = f"Needs a GPU with at least {need} MiB VRAM."
        issues.append(entry)
    return issues


def apply_doctor_checks(root, info, hardware, steps, estimates, problems, pinned, selected=None, stats=None):
    """Attach configured-device validation, host fingerprint staleness, storage cap, and fit options."""
    import comfy_canary
    import setup_settings

    res = hardware.get("device_resolution")
    if not isinstance(res, dict):
        cfg = setup_settings.configured_gpu_device(home=root)
        res = host_info.resolve_device(hardware.get("devices") or [], cfg,
                                       os_name=str(hardware.get("os") or "linux"),
                                       arch=str(hardware.get("arch") or "x86_64"))
        hardware["device_resolution"] = res

    info["configured_device"] = res.get("configured")
    info["target_device"] = (res["device"]["id"] if isinstance(res.get("device"), dict)
                             else ("cpu" if res.get("mode") == "configured_cpu" else None))
    info["support"] = hardware.get("support") or host_info.support_facts(hardware)
    if "host_fingerprint" not in hardware:
        host_info.identify(hardware, res)
    fp, facts, unknown = (hardware.get(key) for key in ("host_fingerprint", "host_facts", "host_unidentified"))
    info["host_fingerprint"] = fp
    if unknown:
        info["host_unidentified"] = unknown

    import job_fit
    if steps and not any(job_fit.needs_card(step, hardware) for step in steps):
        info["target_device"] = "cpu"
    elif not res.get("ok"):
        info["device_error"] = {
            "code": res.get("code"),
            "error": res.get("error"),
            "available_devices": res.get("available_devices", []),
            "fix_cmd": res.get("fix_cmd"),
        }
        if "gpu_device" not in problems:
            problems.append("gpu_device")
        info.setdefault("fix_cmd", res.get("fix_cmd"))

    if skipped := comfy_canary.uncompared(root, facts, unknown):
        info.setdefault("warnings", []).extend(skipped)
    stale = comfy_canary.check_host_staleness(root, fp, facts)
    if stale:
        info["stale_host"] = stale
        for item in stale:
            if "driver" in item:
                said = (f"was recorded with graphics driver {item['driver']['recorded']}. This host now has "
                        f"{item['driver']['current']}, nothing else changed")
            else:
                said = f"was recorded on host {item['recorded_host_fingerprint']} (current {fp})"
            info.setdefault("warnings", []).append(f"{item['artifact']} {said}; fix: {item['fix_cmd']}")
        info.setdefault("fix_cmd", stale[0]["fix_cmd"])

    storage = setup_settings.storage_facts(root, free_mib_override=hardware.get("disk_free_mib"))
    info["storage"] = storage
    plan = info.get("install_plan", {})
    download_bytes = plan.get("download_bytes", 0)
    if block := setup_settings.storage_block(storage, download_bytes,
                                             free_bytes=plan.get("free_bytes")):
        info["storage_error"] = block
        if "fix_cmd" in block:
            info["fix_cmd"] = block["fix_cmd"]
            if "model_storage_gb" not in problems:
                problems.append("model_storage_gb")
    elif download_bytes == 0 and storage["cap_exceeded"]:
        used = storage["models_used_bytes"] / 2**30
        label = setup_settings.storage_limit_label(storage["cap_set_by"])
        info["storage_notice"] = f"Installed models use {used:.2f} GiB. {label} applies to new downloads."

    if estimates:
        fit_issues = fit_options(hardware, estimates, pinned, selected=selected, root=root, stats=stats)
        if fit_issues:
            info["fit_issues"] = fit_issues


def brief(selections):
    return [{k:v for k,v in row.items() if k not in ("hardware","source","workload")}
            for row,_ in selections]


def estimated_seconds(selections):
    """Serial model time only. A partial sum would understate an unknown run."""
    values = [row.get("seconds") for row,_ in selections]
    if values and None not in values:
        return round(sum(values), 2)
    return None


def available_cpus() -> int:
    """Return affinity-aware logical CPU count available to this process (>= 1)."""
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = os.sched_getaffinity(0)
            if affinity:
                return max(1, len(affinity))
        except OSError:
            pass
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if callable(process_cpu_count):
        count = process_cpu_count()
        if isinstance(count, int) and count > 0:
            return count
    count = os.cpu_count()
    return count if isinstance(count, int) and count > 0 else 1


def threads(default: int) -> int:
    """Choose a portable CPU thread count capped by affinity-aware availability.

    Honors the ARTPIPE_THREADS environment variable (positive integer, capped by
    available_cpus()). When unset or blank, returns min(available_cpus(), default).
    """
    if type(default) is not int or default <= 0:
        raise ValueError("default thread count must be a positive integer")
    avail = available_cpus()
    raw = os.environ.get("ARTPIPE_THREADS")
    if raw is not None:
        stripped = raw.strip()
        if stripped:
            if not _POS_INT_RE.fullmatch(stripped):
                raise ValueError(
                    f"ARTPIPE_THREADS must be a positive integer, got {raw!r}"
                )
            override = int(stripped)
            if override <= 0:
                raise ValueError(
                    f"ARTPIPE_THREADS must be a positive integer, got {raw!r}"
                )
            return min(override, avail)
    return min(avail, default)


def blender_command(
    env: dict[str, str] | None = None,
    root: str | Path | None = None,
) -> list[str]:
    """Resolve the Blender launcher command.

    Selection order:
      1. ARTPIPE_BLENDER environment executable path override (validated).
      2. 'blender' executable on PATH.
      3. 'flatpak' launcher for org.blender.Blender (with optional root/env flags).
    """
    override = os.environ.get("ARTPIPE_BLENDER")
    if override is not None and override.strip():
        expanded = Path(override.strip()).expanduser()
        if not expanded.is_file() or not os.access(expanded, os.X_OK):
            raise ValueError(
                f"ARTPIPE_BLENDER must point to an executable file: {override.strip()}"
            )
        return [os.path.abspath(str(expanded))]

    blender = shutil.which("blender")
    if blender:
        return [blender]

    flatpak = shutil.which("flatpak")
    if flatpak:
        cmd = [flatpak, "run", "--unshare=network"]
        if root is not None:
            cmd.append(f"--filesystem={root}")
        if env:
            cmd.extend(f"--env={k}={v}" for k, v in env.items())
        cmd.append("org.blender.Blender")
        return cmd

    raise RuntimeError("Blender is required for this operation")


def blender_available() -> bool:
    """Return True if a valid Blender command can be resolved via ARTPIPE_BLENDER, PATH, or flatpak."""
    try:
        blender_command()
        return True
    except (RuntimeError, ValueError):
        return False

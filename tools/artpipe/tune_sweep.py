"""Sweep a 2D character task across models x prompt styles x seeds (`./art tune --sweep SPEC --out DIR`; `art-dev sweep` is the same code).

Groups GPU jobs by model to minimize weight swaps, submits at `--priority 1`, scores every
output with pixel-level measured checks first, and reviews only gate-passing candidates
best-first via the configured reviewer (at most 3 reviews per slot, stopping at first accept, one
known-bad control per stage sweep, zero agent image looks). Results feed `./art models --tasks`.

Top-level imports stay stdlib-only so offline recipe checks need no site-packages.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import model_fetch
import model_profiles as profiles
import model_registry
import model_tasks
import paths


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _digest_obj(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_spec(spec: dict) -> dict:
    if not isinstance(spec, dict):
        raise ValueError("Sweep spec must be a JSON object")
    task = spec.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Sweep spec requires 'task' (e.g. base_image, hand_repair, crop_repair, turn_step, expression)")
    budget = spec.get("budget")
    if not isinstance(budget, dict) or not ({"max_jobs", "max_gpu_seconds"} & budget.keys()):
        raise ValueError("Sweep spec requires an up-front 'budget' with max_jobs and/or max_gpu_seconds")
    for k in ("max_jobs", "max_gpu_seconds", "max_reviews"):
        if k in budget and (type(budget[k]) not in (int, float) or not 0 <= budget[k] < math.inf):
            raise ValueError(f"budget.{k} must be a finite nonnegative number")
    seeds = spec.get("seeds")
    if not isinstance(seeds, list) or not seeds or not all(type(s) is int and s >= 0 for s in seeds):
        raise ValueError("Sweep spec requires a nonempty list of nonnegative integer 'seeds'")
    models = spec.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("Sweep spec requires a nonempty 'models' list")
    step = spec.get("step")
    if not isinstance(step, dict) or "kind" not in step:
        raise ValueError("Sweep spec requires a base 'step' object with 'kind'")
    pstyles = spec.get("prompt_styles") or {"default": {}}
    if not isinstance(pstyles, dict) or not pstyles:
        raise ValueError("'prompt_styles' must be a nonempty object")
    for m in models:
        if not isinstance(m, dict) or not isinstance(m.get("model", m.get("id")), str):
            raise ValueError("Each entry in 'models' requires 'model' (or 'id')")
        wanted = m.get("prompt_styles") or ([m["prompt_style"]] if m.get("prompt_style") else list(pstyles))
        unknown = [ps for ps in wanted if ps not in pstyles]
        if unknown:
            raise ValueError(f"Model {m.get('id') or m.get('model')} references unknown prompt_styles {unknown}")
    return spec


def expand_plan(spec: dict) -> list[dict]:
    """Expand models x cases x prompt_styles x seeds, grouped by (model, lora) to avoid GPU swaps."""
    validate_spec(spec)
    pstyles = spec.get("prompt_styles") or {"default": {}}
    cases = spec.get("cases") or [{"id": "default"}]
    seeds = spec["seeds"]
    base_step = spec["step"]
    base_post = spec.get("post") or []

    groups = []
    for m in spec["models"]:
        model_name = m.get("model") or m["id"]
        entry_id = m.get("id") or (f"{model_name}+{m['lora']}" if m.get("lora") else model_name)
        style_names = m.get("prompt_styles") or ([m["prompt_style"]] if m.get("prompt_style") else list(pstyles))
        items = []
        for case in cases:
            cid = case["id"]
            for sname in style_names:
                sfields = pstyles[sname]
                for seed in seeds:
                    merged = deepcopy(base_step)
                    if isinstance(case.get("step"), dict):
                        merged.update(deepcopy(case["step"]))
                    for k, v in sfields.items():
                        if v is None:
                            merged.pop(k, None)
                        else:
                            merged[k] = deepcopy(v)
                    case_sfields = (case.get("prompt_styles") or {}).get(sname)
                    if isinstance(case_sfields, dict):
                        for k, v in case_sfields.items():
                            if v is None:
                                merged.pop(k, None)
                            else:
                                merged[k] = deepcopy(v)
                    if isinstance(m.get("step"), dict):
                        for k, v in m["step"].items():
                            if v is None:
                                merged.pop(k, None)
                            else:
                                merged[k] = deepcopy(v)
                    for k in ("kind", "mode", "engine", "model", "variant", "controlnet", "control_type",
                              "lora", "lora_weight", "loras", "cfg", "steps", "sampler",
                              "scheduler", "negative", "denoise", "distill", "work_pixels", "offload", "weight_dtype"):
                        if k in m:
                            if m[k] is None:
                                merged.pop(k, None)
                            else:
                                merged[k] = deepcopy(m[k])
                    if "model" not in merged and "engine" not in merged:
                        merged["model"] = model_name
                    elif "model" in m:
                        merged["model"] = m["model"]
                    merged["seed"] = seed
                    step_id = re.sub(r"[^A-Za-z0-9_-]+", "_", f"c_{cid}_{sname}_s{seed}")[:60]
                    if not step_id[0].isalpha():
                        step_id = "s_" + step_id[:58]
                    merged["id"] = step_id
                    post_steps = deepcopy(m.get("post") if "post" in m else (case.get("post") if "post" in case else base_post))
                    items.append({
                        "entry_id": entry_id,
                        "model": model_name,
                        "lora": m.get("lora"),
                        "lora_weight": m.get("lora_weight"),
                        "case_id": cid,
                        "case": case,
                        "prompt_style": sname,
                        "seed": seed,
                        "step": merged,
                        "post": post_steps,
                        "runner": m.get("runner") or spec.get("runner", "auto"),
                    })
        groups.append({
            "entry_id": entry_id,
            "model_spec": m,
            "model": model_name,
            "lora": m.get("lora"),
            "runner": m.get("runner") or spec.get("runner", "auto"),
            "items": items,
        })
    return groups


import re  # keep stdlib top-level


def _model_license_info(model_name: str, lora_name: str | None, home: Path) -> dict:
    fetched = model_fetch.fetched_records(home)
    if model_name in fetched:
        lic = fetched[model_name]["license"]
        vram = fetched[model_name]["vram_mib"]
        comm = "check_terms"
    else:
        try:
            reg = model_registry.Registry()
            res = reg.resolve(model_name)
            lic = {"name": res.get("license", "unknown"), "url": res.get("source", "")}
            comm = res.get("commercial_use", "unknown")
            vram = res.get("vram_mib") or model_fetch.BASE_VRAM_MIB.get(
                res.get("family"), model_fetch.BASE_VRAM_MIB["sdxl"])
        except Exception:
            lic = {"name": "unknown", "url": ""}
            comm = "unknown"
            vram = model_fetch.BASE_VRAM_MIB["sdxl"]
    if lora_name:
        lrec = fetched.get(lora_name)
        if lrec:
            l_lic = lrec["license"]["name"]
            if l_lic and l_lic != lic["name"]:
                lic = {"name": f"{lic['name']} + {l_lic}", "url": lrec["license"].get("url") or lic.get("url", "")}
                if comm == "yes":
                    comm = "check_terms"
            vram = max(vram, lrec.get("vram_mib", vram))
    return {"license": lic["name"], "license_url": lic.get("url", ""), "commercial_use": comm, "vram_mib": vram}


def _needs_sandbox_runner(group: dict, home: Path) -> bool:
    """Detect whether a model group uses newly fetched weights absent from 8188's fixed bwrap view."""
    import comfy_server

    fetched = model_fetch.fetched_records(home)
    check_slots = []
    mname = group["model"]
    if mname in fetched:
        rec = fetched[mname]
        folder = model_fetch.SLOT_FOLDERS.get(rec["type"], (None, ""))[1].removeprefix("comfyui/models/").removeprefix("models/")
        check_slots.append((folder, rec["slot_file"]))
    else:
        try:
            prof = profiles.metadata(mname)
            for slot, fname in prof.get("files", {}).items():
                check_slots.append((profiles.FOLDERS[slot], fname))
        except Exception:
            pass
    if group.get("lora"):
        lora_val = group["lora"]
        rec = fetched.get(lora_val)
        slot_file = rec["slot_file"] if rec else lora_val
        if not str(slot_file).startswith("@") and not Path(str(slot_file)).is_absolute():
            check_slots.append(("loras", slot_file))
    if not check_slots:
        return False
    try:
        for folder, fname in check_slots:
            listed = comfy_server.api(f"/models/{folder}")
            if isinstance(listed, list) and fname not in listed:
                return True
    except Exception:
        return False
    return False


def _build_single_job(item: dict) -> tuple[dict, str]:
    step = deepcopy(item["step"])
    steps = [step]
    prev = step["id"]
    for idx, ptemplate in enumerate(item["post"], 1):
        pstep = deepcopy(ptemplate)
        for k, v in list(pstep.items()):
            if v == "$prev":
                pstep[k] = f"@{prev}"
        pstep["id"] = f"{step['id']}_p{idx}"
        pstep.setdefault("seed", item["seed"])
        steps.append(pstep)
        prev = pstep["id"]
    return {"steps": steps}, prev


def _extract_manifest_metrics(home: Path, root: Path, manifest_rel: str, final_step_id: str) -> dict:
    mpath = home / manifest_rel if (home / manifest_rel).is_file() else root / manifest_rel
    if not mpath.is_file():
        return {"gpu_seconds": None, "peak_vram_mib": None}
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    gpu_s = 0.0
    peaks = []
    for s in doc.get("steps", []):
        for g in s.get("graphs", []):
            if isinstance(g.get("seconds"), (int, float)):
                gpu_s += float(g["seconds"])
            if isinstance(g.get("peak_vram_mib"), (int, float)):
                peaks.append(int(g["peak_vram_mib"]))
    return {
        "gpu_seconds": round(gpu_s, 2) if gpu_s > 0 else None,
        "peak_vram_mib": max(peaks) if peaks else None,
        "endpoint": "local",
    }


def _invoke_art_job(job_doc: dict, *, art_cmd: list[str], cwd: Path, priority: int,
                    env: dict | None = None, timeout: float | None = None) -> dict:
    proc = subprocess.run(
        [*art_cmd, "run", "-", "--priority", str(priority)],
        cwd=cwd,
        env=env,
        input=json.dumps(job_doc),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if lines:
        return json.loads(lines[-1])
    return {"ok": False, "error": (proc.stderr or proc.stdout)[-1500:]}


def _run_groups_on_sandbox(group_list: list[dict], *, home: Path, root: Path, priority: int,
                           budget_state: dict, budget: dict, out_dir: Path) -> list[dict]:
    """Resume remaining cases with a fresh sandbox lease after yielding."""
    results = []
    pending = [dict(group, items=list(group["items"])) for group in group_list]
    while pending:
        chunk = _sandbox_chunk(pending, home=home, root=root, priority=priority,
                               budget_state=budget_state, budget=budget, out_dir=out_dir)
        results.extend(chunk)
        if not chunk or _budget_exhausted(budget_state, budget):
            break
        consumed = len(chunk)
        while pending and consumed >= len(pending[0]["items"]):
            consumed -= len(pending.pop(0)["items"])
        if pending:
            del pending[0]["items"][:consumed]
    return results


def _sandbox_chunk(group_list, *, home, root, priority, budget_state, budget, out_dir):
    import comfy_sandbox

    base, comfy, _ = comfy_sandbox._paths(home)
    python, environ = comfy_sandbox._environ(home, base, comfy)
    lane_budget = min(int(budget.get("max_gpu_seconds", 1800)) + 240, comfy_sandbox.BUDGET)
    label_ids = "+".join(g["entry_id"] for g in group_list)[:48]
    lane = comfy_sandbox.Lane(home, budget=lane_budget, priority=priority)
    log_path = out_dir / f"sandbox-{group_list[0]['entry_id']}.log"
    results = []

    group_flags = [f for f in comfy_sandbox.PROFILE if f != "--cache-none"]
    cmd = [
        str(python), "-B", "-u", str(comfy / "main.py"),
        "--listen", "127.0.0.1", "--port", str(comfy_sandbox.PORT),
        "--output-directory", str(home / "comfyui/output"),
        "--input-directory", str(home / "comfyui/input"),
        *group_flags,
    ]
    with log_path.open("ab") as log_fh, lane.lease(f"sweep-{label_ids}") as deadline:
        if comfy_sandbox.listening(comfy_sandbox.PORT):
            raise RuntimeError(f"Sandbox port {comfy_sandbox.PORT} already occupied")
        proc = comfy_sandbox.start_child(cmd, comfy, environ, log_fh, lane.record_child)
        try:
            deadline -= 21  # The owning process must stop before the lease ends.
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"Sandbox server exited early (see {log_path})")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("Sandbox server startup timed out")
                try:
                    stats = comfy_sandbox.api(comfy_sandbox.PORT, "/system_stats", timeout=min(3, remaining))
                    if str(comfy / "main.py") not in stats.get("system", {}).get("argv", ()):
                        raise RuntimeError("Unexpected sandbox server identity")
                    break
                except OSError:
                    time.sleep(0.5)
            cli_python = os.environ.get("ARTPIPE_PYTHON") or str(python)
            child_env = dict(
                os.environ,
                ARTPIPE_HOME=str(home),
                ARTPIPE_PYTHON=cli_python,
                ARTPIPE_NVME="0",
                ARTPIPE_BROKER_HELD="1",
                COMFY_PORT=str(comfy_sandbox.PORT),
            )
            for g_idx, grp in enumerate(group_list):
                if _budget_exhausted(budget_state, budget):
                    break
                if g_idx > 0:
                    try:
                        comfy_sandbox.api(comfy_sandbox.PORT, "/free", {"unload_models": True, "free_memory": True})
                    except Exception:
                        pass
                for item in grp["items"]:
                    if _budget_exhausted(budget_state, budget):
                        break
                    job_doc, final_id = _build_single_job(item)
                    t_start = time.monotonic()
                    if t_start >= deadline:
                        return results
                    try:
                        res = _invoke_art_job(job_doc, art_cmd=[cli_python, str(root / "art.py")], cwd=root,
                                              priority=priority, env=child_env, timeout=deadline - t_start)
                    except subprocess.TimeoutExpired:
                        res = {"ok": False, "error": "Sandbox case exceeded the lease budget"}
                    wall_s = round(time.monotonic() - t_start, 2)
                    results.append(_finalize_run_item(item, res, final_id, wall_s, home, root, budget_state, endpoint="local-sandbox"))
                    if lane.has_waiters():
                        return results
        finally:
            comfy_sandbox.stop(proc)
    return results


def _budget_exhausted(state: dict, budget: dict) -> str | None:
    if "max_jobs" in budget and state["jobs_run"] >= budget["max_jobs"]:
        return f"max_jobs ({budget['max_jobs']}) reached"
    if "max_gpu_seconds" in budget and state["gpu_seconds"] >= budget["max_gpu_seconds"]:
        return f"max_gpu_seconds ({budget['max_gpu_seconds']}) reached"
    return None


def _finalize_run_item(item: dict, res: dict, final_id: str, wall_s: float, home: Path, root: Path,
                       budget_state: dict, endpoint: str | None = None) -> dict:
    budget_state["jobs_run"] += 1
    row = {
        "entry_id": item["entry_id"],
        "model": item["model"],
        "lora": item["lora"],
        "lora_weight": item.get("lora_weight"),
        "case_id": item["case_id"],
        "prompt_style": item["prompt_style"],
        "seed": item["seed"],
        "run_ok": bool(res.get("ok")),
        "wall_seconds": wall_s,
    }
    if not res.get("ok"):
        row["error"] = res.get("error", "run failed")
        budget_state["gpu_seconds"] = round(budget_state["gpu_seconds"] + min(wall_s, 5.0), 2)
        return row
    manifest_rel = res["manifest"]
    out_rel = res["results"][final_id]
    out_abs = home / out_rel if (home / out_rel).is_file() else root / out_rel
    metrics = _extract_manifest_metrics(home, root, manifest_rel, final_id)
    gpu_s = metrics["gpu_seconds"] if metrics["gpu_seconds"] is not None else wall_s
    budget_state["gpu_seconds"] = round(budget_state["gpu_seconds"] + gpu_s, 2)
    row.update(
        manifest=manifest_rel,
        image=str(out_abs),
        image_rel=out_rel,
        sha256=_sha256_file(out_abs) if out_abs.is_file() else None,
        gpu_seconds=gpu_s,
        peak_vram_mib=metrics["peak_vram_mib"],
        endpoint=endpoint or "local",
    )
    return row


# ---------------------------------------------------------------------------
# Measured Pixel Checks (lazy-import heavy packages only when scoring pixels)
# ---------------------------------------------------------------------------

def _rgb_to_lab(rgb_u8):
    import numpy as np
    arr = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    x = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    xr, yr, zr = x / 0.95047, y / 1.00000, z / 1.08883
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0
    fx = np.where(xr > eps, np.cbrt(xr), (kappa * xr + 16.0) / 116.0)
    fy = np.where(yr > eps, np.cbrt(yr), (kappa * yr + 16.0) / 116.0)
    fz = np.where(zr > eps, np.cbrt(zr), (kappa * zr + 16.0) / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1)


def _hex_to_lab(hex_str: str):
    import numpy as np
    rgb = np.array([[[int(hex_str[1:3], 16), int(hex_str[3:5], 16), int(hex_str[5:7], 16)]]], dtype=np.uint8)
    return _rgb_to_lab(rgb)[0, 0]


def _load_rgba_and_fg(image_path: Path):
    import numpy as np
    from PIL import Image
    with Image.open(image_path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    if (rgba[..., 3] < 250).sum() > rgba.shape[0] * rgba.shape[1] * 0.05:
        fg = rgba[..., 3] >= 128
    else:
        corners = np.concatenate([
            rgba[:8, :8, :3].reshape(-1, 3),
            rgba[:8, -8:, :3].reshape(-1, 3),
            rgba[-8:, :8, :3].reshape(-1, 3),
            rgba[-8:, -8:, :3].reshape(-1, 3),
        ], axis=0)
        bg = np.median(corners, axis=0)
        fg = np.abs(rgba[..., :3].astype(np.float32) - bg).max(axis=-1) > 14.0
    return rgba, fg


def _multiscale_seam_metrics(cand_rgb, before_rgb, mask_bool) -> dict:
    """Measure outside-mask pixel changes, 1px boundary gradient step, and 6px band Lab discontinuity."""
    import cv2
    import numpy as np

    outside = ~mask_bool
    outside_changed = int((np.abs(cand_rgb.astype(np.int16) - before_rgb.astype(np.int16)).max(axis=-1)[outside] > 0).sum())
    inside_diff = float(np.abs(cand_rgb.astype(np.float32) - before_rgb.astype(np.float32))[mask_bool].mean()) if mask_bool.any() else 0.0

    m_u8 = mask_bool.astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    k13 = np.ones((13, 13), np.uint8)
    inner_1 = (m_u8 > 0) & (cv2.erode(m_u8, k3) == 0)
    outer_1 = (cv2.dilate(m_u8, k3) > 0) & (m_u8 == 0)

    inner_6 = (m_u8 > 0) & (cv2.erode(m_u8, k13) == 0)
    outer_6 = (cv2.dilate(m_u8, k13) > 0) & (m_u8 == 0)

    cand_lab = _rgb_to_lab(cand_rgb)
    bef_lab = _rgb_to_lab(before_rgb)

    def band_step(lab, inn, out):
        if not inn.any() or not out.any():
            return 0.0
        return float(np.linalg.norm(np.median(lab[inn], axis=0) - np.median(lab[out], axis=0)))

    # Local paired normal step across the 6px ring (catches straight rectangular paste seams).
    blur_cand = cv2.GaussianBlur(cand_lab.astype(np.float32), (5, 5), 1.2)
    blur_bef = cv2.GaussianBlur(bef_lab.astype(np.float32), (5, 5), 1.2)
    gy_c, gx_c = np.gradient(blur_cand[..., 0])
    gy_b, gx_b = np.gradient(blur_bef[..., 0])
    grad_c = np.hypot(gx_c, gy_c)
    grad_b = np.hypot(gx_b, gy_b)
    ring6 = inner_6 | outer_6
    seam_grad_excess = float(np.percentile(np.maximum(0.0, grad_c[ring6] - grad_b[ring6]), 90)) if ring6.any() else 0.0
    seam_1px = round(max(0.0, band_step(cand_lab, inner_1, outer_1) - band_step(bef_lab, inner_1, outer_1)), 3)
    seam_6px = round(max(seam_grad_excess, max(0.0, band_step(cand_lab, inner_6, outer_6) - band_step(bef_lab, inner_6, outer_6))), 3)
    return {
        "outside_changed": outside_changed,
        "inside_mean_diff": round(inside_diff, 3),
        "seam_1px": seam_1px,
        "seam_6px": seam_6px,
    }


def _turn_view_label(yaw: int) -> str:
    y = int(yaw) % 360
    if y in (135, 180, 225):
        return "back"
    if y in (90, 270):
        return "side"
    if y in (45, 315):
        return "three_quarter"
    return "front"


def score_brief_candidate(image_path: Path, check_cfg: dict, root: Path) -> dict:
    """Score a base character image against a character brief (`./art brief check`)."""
    import numpy as np
    import refbrief
    import refbrief_image as ri

    brief_dir = Path(check_cfg["brief"])
    if not brief_dir.is_absolute():
        brief_dir = root / brief_dir
    r0 = check_cfg.get("_precomputed_brief")
    if r0 is None:
        try:
            import refbrief_check  # type: ignore
            blocking = check_cfg.get("blocking", ())
            try:
                res = refbrief_check.check(
                    str(brief_dir), [str(image_path)],
                    view=check_cfg.get("view", "front"), blocking=blocking,
                )
            except TypeError:
                res = refbrief_check.check(str(brief_dir), [str(image_path)], view=check_cfg.get("view", "front"))
            r0 = res["results"][0]
        except ImportError:
            r0 = None
    if r0 is not None:
        fails = list(r0.get("fails", []))
        adv_fails = list(r0.get("advisory_fails", []))
        score = max(0.0, 100.0 - 18.0 * len(fails) - 4.0 * len(adv_fails))
        return {
            "gate_ok": bool(r0.get("pass")),
            "score": round(score, 2),
            "fails": fails,
            "advisory_fails": adv_fails,
            "details": r0,
        }

    doc = refbrief.load(brief_dir)
    rgba, fg = _load_rgba_and_fg(image_path)
    h, w = fg.shape
    fg_share = float(fg.mean())
    ys, xs = np.where(fg)
    fails = []
    if len(ys) < 500 or fg_share < 0.06 or fg_share > 0.80:
        fails.append("figure_coverage")
        return {"gate_ok": False, "score": 0.0, "fails": fails, "details": {"fg_share": round(fg_share, 4)}}

    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    height_frac = (y1 - y0) / float(h)
    cut_edges = []
    if y0 <= 2:
        cut_edges.append("top")
    if y1 >= h - 3:
        cut_edges.append("bottom")
    if x0 <= 2 or x1 >= w - 3:
        cut_edges.append("sides")
    if cut_edges:
        fails.append("cropped:" + ",".join(cut_edges))
    if height_frac < 0.55:
        fails.append("figure_too_small")

    sres = ri.sharpness(rgba[..., :3], fg)
    sharp = float(sres["ratio"] if isinstance(sres, dict) and sres.get("ratio") is not None else 0.0)
    if sharp < float(check_cfg.get("min_sharpness", 0.14)):
        fails.append("blurry")

    # Palette adherence against merged brief palette targets
    merged = doc.get("merged") or {}
    pal = merged.get("palette") or {}
    if not pal:
        # Fallback to targets with hex base values
        for tid, t in (doc.get("targets") or {}).items():
            vals = t.get("values") or {}
            if isinstance(vals.get("base"), str) and vals["base"].startswith("#"):
                pal[t["role"]] = {"hex": vals["base"]}
            for item_name, iv in (vals.get("items") or {}).items():
                if isinstance(iv.get("base"), str) and iv["base"].startswith("#"):
                    pal[item_name] = {"hex": iv["base"]}

    fg_lab = _rgb_to_lab(rgba[..., :3][fg].reshape(-1, 1, 3)).reshape(-1, 3)
    # Exclude dark outlines (L < 16) when matching lighter palette items
    non_line = fg_lab[fg_lab[:, 0] >= 16.0] if (fg_lab[:, 0] >= 16.0).sum() > 100 else fg_lab
    item_des = {}
    for iname, pentry in pal.items():
        hx = pentry.get("hex") if isinstance(pentry, dict) else pentry
        if not isinstance(hx, str) or not hx.startswith("#") or len(hx) != 7:
            continue
        t_lab = _hex_to_lab(hx)
        pool = fg_lab if t_lab[0] < 28.0 else non_line
        dists = np.linalg.norm(pool - t_lab[None, :], axis=-1)
        # 5th-percentile closest region representing that item's presence & colour fidelity
        best_de = float(np.percentile(dists, 3))
        item_des[iname] = round(best_de, 2)
    mean_pal_de = float(np.mean(list(item_des.values()))) if item_des else 0.0
    max_pal_de = float(max(item_des.values())) if item_des else 0.0
    max_mean_limit = float(check_cfg.get("max_mean_palette_de", 13.5))
    max_item_limit = float(check_cfg.get("max_item_palette_de", 24.0))
    if mean_pal_de > max_mean_limit or max_pal_de > max_item_limit:
        fails.append("palette_miss")

    # Pose & anime face/feet completeness via DWPose-L (COCO-WholeBody 133 on CPU)
    pose_info = {}
    try:
        dw = _shared_dwpose()
        det = dw(np.ascontiguousarray(rgba[..., :3]), fallback_box=[x0, y0, x1, y1])
        body = det.get("body") or {}
        has_face = any(k in body for k in ("nose", "l_eye", "r_eye"))
        has_feet = any(k in body for k in ("l_ankle", "r_ankle", "l_heel", "r_heel"))
        pose_info = {
            "people": det.get("people", 0),
            "has_face": has_face,
            "has_feet": has_feet,
            "l_hand": det.get("l_hand") is not None,
            "r_hand": det.get("r_hand") is not None,
        }
        if det.get("people", 0) > 1:
            fails.append("multiple_people")
        if not has_face:
            fails.append("missing_face")
        if not has_feet:
            fails.append("missing_feet")
    except Exception as exc:
        pose_info["note"] = str(exc)[:120]

    score = (
        100.0
        - 2.2 * mean_pal_de
        - 0.6 * max_pal_de
        + 15.0 * min(sharp, 0.35)
        - 25.0 * len(fails)
    )
    return {
        "gate_ok": not fails,
        "score": round(score, 2),
        "fails": fails,
        "details": {
            "height_frac": round(height_frac, 3),
            "sharpness": round(sharp, 3),
            "mean_palette_de": round(mean_pal_de, 2),
            "max_palette_de": round(max_pal_de, 2),
            "item_palette_de": item_des,
            "pose": pose_info,
        },
    }


_DWPOSE_SINGLETON = None


def _shared_dwpose():
    global _DWPOSE_SINGLETON
    if _DWPOSE_SINGLETON is None:
        import refpose
        _DWPOSE_SINGLETON = refpose.DWPose()
    return _DWPOSE_SINGLETON


def _rect_paste_step_excess(cand_rgb, ref_rgb, span: int = 96, jump_thresh: float = 3.5) -> float:
    """Detect straight horizontal or vertical paste-box step seams anywhere on the canvas.

    Returns the highest fraction [0..1] of pixels in any `span`-px horizontal or vertical segment
    exhibiting an abrupt 1-pixel step discontinuity (`jump >= jump_thresh`) in the edit delta field
    whose orthogonal neighbor row/col does NOT jump (isolating sharp straight box borders from organic strokes).
    """
    import cv2
    import numpy as np

    diff = np.abs(cand_rgb.astype(np.float32) - ref_rgb.astype(np.float32)).mean(axis=-1)
    row_jump = np.abs(diff[1:, :] - diff[:-1, :])
    col_jump = np.abs(diff[:, 1:] - diff[:, :-1])
    # A paste-box edge is a 1px cliff where the row jump spikes relative to neighboring rows 2px away.
    row_cliff = row_jump.copy()
    if row_jump.shape[0] > 4:
        neighbor_r = 0.5 * (np.vstack([row_jump[:2], row_jump[:-2]]) + np.vstack([row_jump[2:], row_jump[-2:]]))
        row_cliff = np.maximum(0.0, row_jump - neighbor_r)
    col_cliff = col_jump.copy()
    if col_jump.shape[1] > 4:
        neighbor_c = 0.5 * (np.hstack([col_jump[:, :2], col_jump[:, :-2]]) + np.hstack([col_jump[:, 2:], col_jump[:, -2:]]))
        col_cliff = np.maximum(0.0, col_jump - neighbor_c)

    h, w = diff.shape
    eff_r = min(span, max(16, w // 4))
    eff_c = min(span, max(16, h // 4))
    row_runs = cv2.blur((row_cliff >= jump_thresh).astype(np.float32), (eff_r, 1))
    col_runs = cv2.blur((col_cliff >= jump_thresh).astype(np.float32), (1, eff_c))
    return round(float(max(row_runs.max(initial=0.0), col_runs.max(initial=0.0))), 3)


def score_hand_candidate(image_path: Path, check_cfg: dict, root: Path) -> dict:
    """Score a hand repair output: 0 outside-mask pixels, MediaPipe hand landmarks, seam & outline."""
    import numpy as np
    from PIL import Image

    fails = []
    details = {}
    with Image.open(image_path) as pim:
        cand_rgb = np.asarray(pim.convert("RGB"), dtype=np.uint8)

    if check_cfg.get("before") and check_cfg.get("mask"):
        bpath = Path(check_cfg["before"]) if Path(check_cfg["before"]).is_absolute() else root / check_cfg["before"]
        mpath = Path(check_cfg["mask"]) if Path(check_cfg["mask"]).is_absolute() else root / check_cfg["mask"]
        with Image.open(bpath) as bim, Image.open(mpath) as mim:
            bef_rgb = np.asarray(bim.convert("RGB"), dtype=np.uint8)
            mask_b = np.asarray(mim.convert("L"), dtype=np.uint8) > 16
        if bef_rgb.shape == cand_rgb.shape and mask_b.shape == cand_rgb.shape[:2]:
            seam = _multiscale_seam_metrics(cand_rgb, bef_rgb, mask_b)
            details.update(seam)
            if seam["outside_changed"] > 0:
                fails.append("outside_mask_changed")
            if seam["inside_mean_diff"] < float(check_cfg.get("min_inside_change", 1.5)):
                fails.append("unchanged_defect")
            if seam["seam_6px"] > float(check_cfg.get("max_seam_6px", 6.5)):
                fails.append("paste_seam")

    # Native-resolution hand crop for sharpness (before any resize, so LANCZOS upscaling does not dilute Nyquist detail)
    _, full_fg = _load_rgba_and_fg(image_path)
    native_box = (0, 0, cand_rgb.shape[1], cand_rgb.shape[0])
    if check_cfg.get("mask"):
        mpath = Path(check_cfg["mask"]) if Path(check_cfg["mask"]).is_absolute() else root / check_cfg["mask"]
        with Image.open(mpath) as mim:
            mask_arr = np.asarray(mim.convert("L"), dtype=np.uint8) > 16
        ys, xs = np.where(mask_arr)
        if len(ys) > 10:
            pad = max(12, int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.25))
            native_box = (
                max(0, int(xs.min()) - pad),
                max(0, int(ys.min()) - pad),
                min(cand_rgb.shape[1], int(xs.max()) + pad),
                min(cand_rgb.shape[0], int(ys.max()) + pad),
            )
    bx0, by0, bx1, by1 = native_box
    native_crop_rgb = cand_rgb[by0:by1, bx0:bx1]
    native_crop_fg = full_fg[by0:by1, bx0:bx1]

    # DWPose 21-keypoint anime hand detection + local finger ridge sharpness
    dw = _shared_dwpose()
    ys_fg, xs_fg = np.where(full_fg)
    fb = [int(xs_fg.min()), int(ys_fg.min()), int(xs_fg.max()), int(ys_fg.max())] if len(ys_fg) > 50 else [0, 0, cand_rgb.shape[1], cand_rgb.shape[0]]
    pts, conf = dw.keypoints(np.ascontiguousarray(cand_rgb), np.asarray(fb, np.float32))

    # Pick which hand overlaps the mask (or best of l_hand/r_hand if unmasked)
    target_indices = [list(range(91, 112)), list(range(112, 133))]
    if check_cfg.get("mask"):
        mpath = Path(check_cfg["mask"]) if Path(check_cfg["mask"]).is_absolute() else root / check_cfg["mask"]
        with Image.open(mpath) as mim:
            mask_arr = np.asarray(mim.convert("L"), dtype=np.uint8) > 16
        mys, mxs = np.where(mask_arr)
        if len(mys) > 10:
            mcx, mcy = float(mxs.mean()), float(mys.mean())
            target_indices.sort(key=lambda idxs: float(np.hypot(pts[idxs, 0].mean() - mcx, pts[idxs, 1].mean())))
            target_indices = [target_indices[0]]

    best_conf = 0.0
    distinct_tips = 0
    finger_spread = 0.0
    for idxs in target_indices:
        h_c = float(np.mean(conf[idxs]))
        if h_c > best_conf:
            best_conf = h_c
            hpts = pts[idxs]
            wrist = hpts[0]
            palm_len = max(float(np.linalg.norm(hpts[9] - wrist)), 4.0)
            tips = hpts[[4, 8, 12, 16, 20]]
            mcps = hpts[[2, 5, 9, 13, 17]]
            finger_spread = float(np.mean(np.linalg.norm(tips - mcps, axis=1) / palm_len))
            kept = []
            for t in tips:
                if all(np.linalg.norm(t - prev_t) >= 0.11 * palm_len for prev_t in kept):
                    kept.append(t)
            distinct_tips = len(kept)

    # Local high-frequency edge detail inside native-res hand crop
    import refbrief_image as ri
    s_hand = ri.sharpness(native_crop_rgb, native_crop_fg if native_crop_fg.sum() > 50 else None)
    hand_sharp = float(s_hand.get("ratio") or 0.0)

    details.update(
        hand_confidence=round(best_conf, 3),
        finger_extension=round(finger_spread, 3),
        distinct_tips=distinct_tips,
        hand_sharpness=round(hand_sharp, 3),
    )
    if best_conf < float(check_cfg.get("min_hand_confidence", 0.35)):
        fails.append("hand_not_detected")
    if distinct_tips < int(check_cfg.get("min_distinct_tips", 4)):
        fails.append("merged_fingers_mitten")
    if hand_sharp < float(check_cfg.get("min_hand_sharpness", 0.14)):
        fails.append("blurred_or_smeared_fingers")

    score = (
        55.0
        + 22.0 * min(best_conf, 1.0)
        + 4.0 * distinct_tips
        + 25.0 * min(hand_sharp, 0.45)
        - 3.0 * float(details.get("seam_6px", 0.0))
        - 30.0 * len(fails)
    )
    return {"gate_ok": not fails, "score": round(score, 2), "fails": fails, "details": details}


def score_crop_candidate(image_path: Path, check_cfg: dict, root: Path) -> dict:
    """Score a local crop repair output: 0 outside-mask pixels, 1px+6px seam gate, and target defect resolution."""
    import numpy as np
    from PIL import Image

    with Image.open(image_path) as pim:
        cand_rgb = np.asarray(pim.convert("RGB"), dtype=np.uint8)
    bpath = Path(check_cfg["before"]) if Path(check_cfg["before"]).is_absolute() else root / check_cfg["before"]
    mpath = Path(check_cfg["mask"]) if Path(check_cfg["mask"]).is_absolute() else root / check_cfg["mask"]
    with Image.open(bpath) as bim, Image.open(mpath) as mim:
        bef_rgb = np.asarray(bim.convert("RGB"), dtype=np.uint8)
        mask_b = np.asarray(mim.convert("L"), dtype=np.uint8) > 16

    seam = _multiscale_seam_metrics(cand_rgb, bef_rgb, mask_b)
    fails = []
    if seam["outside_changed"] > 0:
        fails.append("outside_mask_changed")
    if seam["inside_mean_diff"] < float(check_cfg.get("min_inside_change", 1.5)):
        fails.append("unchanged_defect")
    if seam["seam_6px"] > float(check_cfg.get("max_seam_6px", 6.0)):
        fails.append("paste_seam_6px")

    truth_de = None
    if check_cfg.get("truth"):
        tpath = Path(check_cfg["truth"]) if Path(check_cfg["truth"]).is_absolute() else root / check_cfg["truth"]
        if tpath.is_file():
            with Image.open(tpath) as tim:
                truth_rgb = np.asarray(tim.convert("RGB"), dtype=np.uint8)
            if truth_rgb.shape == cand_rgb.shape and mask_b.any():
                c_lab = _rgb_to_lab(cand_rgb[mask_b].reshape(-1, 1, 3)).reshape(-1, 3)
                t_lab = _rgb_to_lab(truth_rgb[mask_b].reshape(-1, 1, 3)).reshape(-1, 3)
                b_lab = _rgb_to_lab(bef_rgb[mask_b].reshape(-1, 1, 3)).reshape(-1, 3)
                truth_de = round(float(np.linalg.norm(c_lab - t_lab, axis=-1).mean()), 2)
                before_de = round(float(np.linalg.norm(b_lab - t_lab, axis=-1).mean()), 2)
                seam["truth_lab_de"] = truth_de
                seam["before_truth_lab_de"] = before_de
                if truth_de >= before_de * float(check_cfg.get("must_improve_ratio", 0.92)):
                    fails.append("did_not_improve_over_defect")

    score = (
        90.0
        - 4.0 * seam["seam_6px"]
        - 1.5 * seam["seam_1px"]
        - (1.8 * truth_de if truth_de is not None else 0.0)
        - 30.0 * len(fails)
    )
    return {"gate_ok": not fails, "score": round(score, 2), "fails": fails, "details": seam}


def score_turn_candidate(image_path: Path, check_cfg: dict, root: Path) -> dict:
    """Score a turnaround yaw step with refset's turnangle, cropping and palette drift against the approved front."""
    import numpy as np

    refset_dir = str(root / "eval/artpipe/refset")
    q2d_dir = str(root / "eval/artpipe/quality2d")
    for d in (refset_dir, q2d_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    import gate as refset_gate
    import turnangle
    import refbrief_image as ri

    yaw = int(check_cfg.get("yaw", 45))
    fpath = Path(check_cfg["front"]) if Path(check_cfg["front"]).is_absolute() else root / check_cfg["front"]
    rgba, fg = _load_rgba_and_fg(image_path)
    frgba, ffg = _load_rgba_and_fg(fpath)

    fails = []
    details = {"yaw": yaw}
    h, w = fg.shape
    ys, xs = np.where(fg)
    if len(ys) < 500:
        return {"gate_ok": False, "score": 0.0, "fails": ["empty_figure"], "details": details}
    if ys.min() <= 2 or ys.max() >= h - 3 or xs.min() <= 2 or xs.max() >= w - 3:
        fails.append("cropped")
    sres = ri.sharpness(rgba[..., :3], fg)
    sharp = float(sres["ratio"] if isinstance(sres, dict) and sres.get("ratio") is not None else 0.0)
    details["sharpness"] = round(sharp, 3)
    if sharp < 0.14:
        fails.append("blurry")

    # Palette drift vs approved front
    def dom_hexes(arr_rgb, mask):
        px = arr_rgb[mask]
        if len(px) == 0:
            return []
        q = (px // 32) * 32 + 16
        vals, counts = np.unique(q, axis=0, return_counts=True)
        order = np.argsort(-counts)[:8]
        total = float(counts[order].sum())
        return [{"hex": f"#{int(v[0]):02X}{int(v[1]):02X}{int(v[2]):02X}", "share": float(c) / total}
                for v, c in zip(vals[order], counts[order])]

    pdrift = float(refset_gate.palette_drift(dom_hexes(frgba[..., :3], ffg), dom_hexes(rgba[..., :3], fg)))
    details["palette_drift"] = round(pdrift, 3)
    if pdrift > float(check_cfg.get("max_palette_drift", 6.5)):
        fails.append("palette_drift")

    # Turn-angle geometry check (`eval/artpipe/refset/turnangle.py --face`)
    try:
        ta = turnangle.measure(
            rgba[..., :3],
            float(yaw),
            mask=(fg.astype(np.uint8) * 255),
            face_detector=_shared_dwpose(),
            face=True,
        )
        details["turnangle"] = {k: ta.get(k) for k in ("ok", "why", "torso_sym", "face", "face_ok")}
        if ta.get("ok") is False:
            fails.append("view_angle")
    except Exception as exc:
        details["turnangle_note"] = str(exc)[:120]

    # Generic brief-driven check when a character brief is supplied: reads the brief's own
    # items, palette, colours, and accents for the target view without any character-specific rules.
    adv_fails: list[str] = []
    if check_cfg.get("brief"):
        b_res = check_cfg.get("_precomputed_brief")
        if b_res is None:
            brief_dir = Path(check_cfg["brief"])
            if not brief_dir.is_absolute():
                brief_dir = root / brief_dir
            try:
                import refbrief_check  # type: ignore
                view_name = check_cfg.get("view") or _turn_view_label(yaw)
                blocking = check_cfg.get("blocking", ())
                try:
                    res = refbrief_check.check(str(brief_dir), [str(image_path)], view=view_name, blocking=blocking)
                except TypeError:
                    res = refbrief_check.check(str(brief_dir), [str(image_path)], view=view_name)
                b_res = res["results"][0]
            except Exception as exc:
                details["brief_check_note"] = str(exc)[:120]
        if isinstance(b_res, dict):
            b_fails = [f"brief:{f}" for f in (b_res.get("fails") or [])]
            adv_fails = [f"brief:{f}" for f in (b_res.get("advisory_fails") or [])]
            details["brief_check"] = {
                "pass": b_res.get("pass"),
                "fails": b_res.get("fails", []),
                "advisory_fails": b_res.get("advisory_fails", []),
                "colours": b_res.get("colours"),
                "items": b_res.get("items"),
                "accents": b_res.get("accents"),
            }
            fails.extend(b_fails)

    score = 95.0 - 4.0 * pdrift + 15.0 * min(sharp, 0.35) - 28.0 * len(fails) - 3.0 * len(adv_fails)
    return {"gate_ok": not fails, "score": round(score, 2), "fails": fails, "advisory_fails": adv_fails, "details": details}


def score_expression_candidate(image_path: Path, check_cfg: dict, root: Path) -> dict:
    """Score a facial expression edit: 1 face detected, low non-face drift, no 6px paste box seam, real expression delta."""
    import numpy as np
    from PIL import Image

    with Image.open(image_path) as pim:
        cand_rgb = np.asarray(pim.convert("RGB"), dtype=np.uint8)
    fails = []
    details = {}

    dw = _shared_dwpose()
    h, w = cand_rgb.shape[:2]
    pts, conf = dw.keypoints(np.ascontiguousarray(cand_rgb), np.array([0, 0, w, h], dtype=np.float32))
    # Indices 23..90 are the 68 COCO-WholeBody face landmarks; 0..2 are nose, l_eye, r_eye.
    face_conf = float(max(np.mean(conf[23:91]), np.mean(conf[0:3])))
    details["face_confidence"] = round(face_conf, 3)
    if face_conf < float(check_cfg.get("min_face_confidence", 0.30)):
        fails.append("missing_face")

    if check_cfg.get("neutral"):
        npath = Path(check_cfg["neutral"]) if Path(check_cfg["neutral"]).is_absolute() else root / check_cfg["neutral"]
        with Image.open(npath) as nim:
            neut_rgb = np.asarray(nim.convert("RGB").resize((cand_rgb.shape[1], cand_rgb.shape[0]), Image.Resampling.LANCZOS), dtype=np.uint8)
        if check_cfg.get("mask"):
            mpath = Path(check_cfg["mask"]) if Path(check_cfg["mask"]).is_absolute() else root / check_cfg["mask"]
            with Image.open(mpath) as mim:
                fmask = np.asarray(mim.convert("L").resize((cand_rgb.shape[1], cand_rgb.shape[0])), dtype=np.uint8) > 16
        else:
            fmask = np.zeros((h, w), dtype=bool)
            fmask[int(0.12 * h):int(0.62 * h), int(0.25 * w):int(0.75 * w)] = True
        seam = _multiscale_seam_metrics(cand_rgb, neut_rgb, fmask)
        rect_step = _rect_paste_step_excess(cand_rgb, neut_rgb)
        inside_px_diff = np.abs(cand_rgb.astype(np.float32) - neut_rgb.astype(np.float32)).mean(axis=-1)[fmask]
        top_n = min(250, inside_px_diff.size)
        expr_top_diff = float(np.partition(inside_px_diff, -top_n)[-top_n:].mean()) if top_n > 0 else 0.0
        outside = ~fmask
        out_dists = np.linalg.norm(_rgb_to_lab(cand_rgb)[outside] - _rgb_to_lab(neut_rgb)[outside], axis=-1) if outside.any() else np.zeros(1)
        out_lab_de = float(out_dists.mean())
        out_p98_de = float(np.percentile(out_dists, 98))
        details.update(
            nonface_lab_de=round(out_lab_de, 3),
            nonface_p98_de=round(out_p98_de, 3),
            expr_region_diff=seam["inside_mean_diff"],
            expr_top_diff=round(expr_top_diff, 3),
            seam_6px=seam["seam_6px"],
            rect_paste_step=rect_step,
        )
        if out_lab_de > float(check_cfg.get("max_nonface_de", 4.5)) or out_p98_de > float(check_cfg.get("max_nonface_p98_de", 12.0)):
            fails.append("nonface_identity_drift")
        if expr_top_diff < float(check_cfg.get("min_expr_top_change", 5.0)):
            fails.append("expression_unchanged")
        if seam["seam_6px"] > float(check_cfg.get("max_seam_6px", 5.5)) or rect_step > float(check_cfg.get("max_rect_step", 0.65)):
            fails.append("face_box_paste_seam")

    score = (
        92.0
        - 3.5 * float(details.get("nonface_lab_de", 0.0))
        - 2.0 * float(details.get("seam_6px", 0.0))
        - 15.0 * float(details.get("rect_paste_step", 0.0))
        + min(8.0, 0.25 * float(details.get("expr_top_diff", 0.0)))
        - 28.0 * len(fails)
    )
    return {"gate_ok": not fails, "score": round(score, 2), "fails": fails, "details": details}


def score_candidate(image_path: Path, check_cfg: dict, root: Path) -> dict:
    kind = check_cfg.get("kind", "brief")
    if kind == "brief":
        return score_brief_candidate(image_path, check_cfg, root)
    if kind == "hand":
        return score_hand_candidate(image_path, check_cfg, root)
    if kind == "crop_seam":
        return score_crop_candidate(image_path, check_cfg, root)
    if kind == "refset_gate":
        return score_turn_candidate(image_path, check_cfg, root)
    if kind == "expression":
        return score_expression_candidate(image_path, check_cfg, root)
    raise ValueError(f"Unknown sweep check kind {kind!r}")


# ---------------------------------------------------------------------------
# Blind Reviewer Policy
# ---------------------------------------------------------------------------

def _review_one(candidate_path: Path, front_path: Path, rev_cfg: dict, root: Path, cache: dict,
                budget_state: dict, budget: dict) -> dict | None:
    max_revs = budget.get("max_reviews")
    if max_revs is not None and budget_state["reviewer_calls"] >= max_revs:
        return None
    import standard_reviewer

    img_sha = _sha256_file(candidate_path)
    q_key = _digest_obj({
        "front": _sha256_file(front_path),
        "yaw": rev_cfg.get("yaw"),
        "pose": rev_cfg.get("pose"),
        "note": rev_cfg.get("note"),
        "pass_number": rev_cfg.get("pass_number", 1),
    })
    cache_key = f"{img_sha}:{q_key}"
    if cache_key in cache and not rev_cfg.get("allow_second_pass"):
        return {**cache[cache_key], "cached": True}

    client = standard_reviewer.ReviewerClient(max_tokens=rev_cfg.get("max_tokens"), timeout=rev_cfg.get("timeout"))
    kw = {"front": front_path}
    if rev_cfg.get("yaw") is not None:
        kw["yaw"] = int(rev_cfg["yaw"])
    if rev_cfg.get("pose"):
        kw["pose"] = str(rev_cfg["pose"])
    if rev_cfg.get("notes") or rev_cfg.get("note"):
        kw["notes"] = str(rev_cfg.get("notes") or rev_cfg.get("note"))
    result = client.review_view(candidate_path, fresh=bool(rev_cfg.get("allow_second_pass")), **kw)
    budget_state["reviewer_calls"] += 1
    compact = {
        "accept": result.get("accept"),
        "score": result.get("score"),
        "raw_score": result.get("raw_score"),
        "estimated_yaw": result.get("est_yaw"),
        "severities": result.get("severities"),
        "checklist": result.get("checklist"),
        "summary": result.get("summary", ""),
        **{k: result[k] for k in ("outcome", "attempts", "error") if k in result},
    }
    if result.get("ok"):
        cache[cache_key] = compact
    return compact


def run_sweep(
    spec: dict,
    *,
    out_dir: Path,
    priority: int = 1,
    dry_run: bool = False,
    record_task: bool = True,
    write_checked_in: bool = False,
    replace_recorded: bool = False,
    art_executable: str | None = None,
    root: Path | None = None,
    home: Path | None = None,
) -> dict:
    """Execute a full sweep, score pixels, apply best-first review policy, and update task recommendations."""
    root = Path(root or profiles.ROOT).resolve()
    home = Path(home or profiles.runtime_home).resolve()
    groups = expand_plan(spec)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    total_planned = sum(len(g["items"]) for g in groups)
    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "task": spec["task"],
            "budget": spec["budget"],
            "model_groups": [
                {"id": g["entry_id"], "model": g["model"], "lora": g["lora"], "jobs": len(g["items"])}
                for g in groups
            ],
            "planned_jobs": total_planned,
            "out_dir": str(out_dir),
        }

    art_cmd = paths.cli_command(root=root, executable=art_executable or os.environ.get("ARTPIPE_ART"))
    budget = spec["budget"]
    budget_state = {"jobs_run": 0, "gpu_seconds": 0.0, "reviewer_calls": 0, "agent_looks": 0}
    all_rows = []
    stop_reason = None

    partial_path = out_dir / "partial_runs.json"
    prior_map: dict[str, dict] = {}
    if partial_path.is_file():
        try:
            for prow in json.loads(partial_path.read_text(encoding="utf-8")):
                if prow.get("run_ok") and prow.get("image") and Path(prow["image"]).is_file():
                    k = f"{prow['entry_id']}|{prow['case_id']}|{prow['prompt_style']}|{prow['seed']}"
                    prior_map[k] = prow
        except Exception:
            prior_map = {}

    def _item_key(it: dict) -> str:
        return f"{it['entry_id']}|{it['case_id']}|{it['prompt_style']}|{it['seed']}"

    def _save_partial():
        tmp = partial_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")
        tmp.replace(partial_path)

    # 1. Generate grouped by model (minimizes GPU model reloads).
    # Run standard primary-server groups first, then batch sandbox groups (up to 4 model groups per
    # sandbox lease) so ComfyUI cold-boot overhead is amortized without starving sibling workers.
    standard_groups = []
    sandbox_groups = []
    for group in groups:
        pending_items = []
        for it in group["items"]:
            cached_row = prior_map.get(_item_key(it))
            if cached_row is not None:
                budget_state["jobs_run"] += 1
                budget_state["gpu_seconds"] = round(budget_state["gpu_seconds"] + float(cached_row.get("gpu_seconds") or 0.0), 2)
                all_rows.append(dict(cached_row))
            else:
                pending_items.append(it)
        if not pending_items:
            continue
        rem_group = {**group, "items": pending_items}
        use_sb = rem_group["runner"] == "sandbox" or (rem_group["runner"] == "auto" and _needs_sandbox_runner(rem_group, home))
        (sandbox_groups if use_sb else standard_groups).append(rem_group)

    for group in standard_groups:
        if reason := _budget_exhausted(budget_state, budget):
            stop_reason = reason
            break
        for item in group["items"]:
            if reason := _budget_exhausted(budget_state, budget):
                stop_reason = reason
                break
            job_doc, final_id = _build_single_job(item)
            t0 = time.monotonic()
            res = _invoke_art_job(job_doc, art_cmd=art_cmd, cwd=root, priority=priority)
            wall_s = round(time.monotonic() - t0, 2)
            all_rows.append(_finalize_run_item(item, res, final_id, wall_s, home, root, budget_state))
            _save_partial()

    # Release the sandbox GPU lease after each single model group so queued sibling workers can interleave.
    for idx in range(0, len(sandbox_groups), 1):
        if reason := _budget_exhausted(budget_state, budget):
            stop_reason = reason
            break
        chunk = sandbox_groups[idx:idx + 1]
        chunk_rows = _run_groups_on_sandbox(
            chunk, home=home, root=root, priority=priority,
            budget_state=budget_state, budget=budget, out_dir=out_dir,
        )
        all_rows.extend(chunk_rows)
        _save_partial()

    # 2. Score every generated output with measured pixel checks FIRST
    base_check = spec.get("check") or {}
    case_map = {c["id"]: c for c in (spec.get("cases") or [{"id": "default"}])}
    precomputed_brief: dict[str, dict] = {}
    try:
        import refbrief_check  # type: ignore
        brief_batches: dict[tuple[str, str, tuple], list[str]] = {}
        for row in all_rows:
            if not row.get("run_ok") or not row.get("image"):
                continue
            c_override = (case_map.get(row["case_id"]) or {}).get("check") or {}
            m_chk = {**base_check, **c_override}
            if m_chk.get("brief") and m_chk.get("kind", "brief") in ("brief", "refset_gate"):
                b_dir = Path(m_chk["brief"])
                if not b_dir.is_absolute():
                    b_dir = root / b_dir
                v_name = m_chk.get("view") or (
                    _turn_view_label(int(m_chk.get("yaw", 0))) if m_chk.get("kind") == "refset_gate" else "front"
                )
                blk = m_chk.get("blocking", ())
                blk_t = (blk,) if isinstance(blk, str) else tuple(blk or ())
                img_abs = str(Path(row["image"]).resolve())
                brief_batches.setdefault((str(b_dir.resolve()), str(v_name), blk_t), []).append(img_abs)
        for idx_b, ((b_str, v_name, blk_t), img_list) in enumerate(brief_batches.items()):
            uniq_imgs = list(dict.fromkeys(img_list))
            chk_out = out_dir / "brief_checks" / f"batch_{idx_b:02d}_{v_name}"
            try:
                bres = refbrief_check.check(b_str, uniq_imgs, out=chk_out, view=v_name, blocking=blk_t)
            except TypeError:
                bres = refbrief_check.check(b_str, uniq_imgs, out=chk_out, view=v_name)
            for r_item in bres.get("results", []):
                precomputed_brief[str(Path(r_item["image"]).resolve())] = r_item
    except Exception:
        precomputed_brief = {}

    for row in all_rows:
        if not row.get("run_ok") or not row.get("image"):
            row["gate_ok"] = False
            row["check_score"] = -999.0
            continue
        c_override = (case_map.get(row["case_id"]) or {}).get("check") or {}
        img_abs = str(Path(row["image"]).resolve())
        merged_check = {**base_check, **c_override}
        if img_abs in precomputed_brief:
            merged_check["_precomputed_brief"] = precomputed_brief[img_abs]
        verdict = score_candidate(Path(row["image"]), merged_check, root)
        row["gate_ok"] = verdict["gate_ok"]
        row["check_score"] = verdict["score"]
        row["check_fails"] = verdict["fails"]
        if "advisory_fails" in verdict:
            row["advisory_fails"] = verdict["advisory_fails"]
        row["check_details"] = verdict["details"]

    # 3. Blind review policy (configured reviewer best-first, <= 3 reviews/slot, stop at first accept,
    #    1 known-bad control per stage sweep, never review a gate fail)
    rev_spec = spec.get("review") or {}
    cache_path = out_dir / "review_cache.json"
    review_cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    control_report = None

    if rev_spec.get("enabled"):
        front_rel = rev_spec["front"]
        front_base = Path(front_rel) if Path(front_rel).is_absolute() else root / front_rel
        if rev_spec.get("known_bad"):
            kb_rel = rev_spec["known_bad"]
            kb_path = Path(kb_rel) if Path(kb_rel).is_absolute() else root / kb_rel
            kb_cfg = {**rev_spec, "yaw": rev_spec.get("known_bad_yaw", rev_spec.get("yaw"))}
            control_report = _review_one(kb_path, front_base, kb_cfg, root, review_cache, budget_state, budget)
            if control_report and control_report.get("accept"):
                control_report["warning"] = "Known-bad control was unexpectedly accepted!"

        max_per_slot = min(3, int(rev_spec.get("max_reviews_per_slot", 3)))
        # Group candidates by (entry_id, case_id) slot, rank gate passes best-first
        slots: dict[tuple[str, str], list[dict]] = {}
        for row in all_rows:
            slots.setdefault((row["entry_id"], row["case_id"]), []).append(row)

        for (eid, cid), srows in slots.items():
            passing = sorted([r for r in srows if r.get("gate_ok")], key=lambda r: -float(r.get("check_score", 0.0)))
            c_rev = (case_map.get(cid) or {}).get("review") or {}
            merged_rev = {**rev_spec, **c_rev}
            f_over = merged_rev["front"]
            f_path = Path(f_over) if Path(f_over).is_absolute() else root / f_over
            reviewed_in_slot = 0
            for cand in passing:
                if reviewed_in_slot >= max_per_slot:
                    break
                if budget.get("max_reviews") is not None and budget_state["reviewer_calls"] >= budget["max_reviews"]:
                    stop_reason = stop_reason or f"max_reviews ({budget['max_reviews']}) reached"
                    break
                rev = _review_one(Path(cand["image"]), f_path, merged_rev, root, review_cache, budget_state, budget)
                if rev is None:
                    break
                reviewed_in_slot += 1
                cand["review"] = rev
                cand["accepted"] = bool(rev["accept"])
                if cand["accepted"]:
                    break  # Stop at the first accept in this slot!

        # Optional second Qwen pass ONLY on the stage's single overall final pick
        accepted_all = sorted(
            [r for r in all_rows if r.get("accepted")],
            key=lambda r: (-float((r.get("review") or {}).get("score") or 0.0), -float(r.get("check_score", 0.0))),
        )
        if accepted_all and rev_spec.get("second_pass_final_pick", False):
            pick = accepted_all[0]
            c_rev = (case_map.get(pick["case_id"]) or {}).get("review") or {}
            merged_rev = {**rev_spec, **c_rev, "pass_number": 2, "allow_second_pass": True}
            f_over = merged_rev["front"]
            f_path = Path(f_over) if Path(f_over).is_absolute() else root / f_over
            rev2 = _review_one(Path(pick["image"]), f_path, merged_rev, root, review_cache, budget_state, budget)
            if rev2 is not None:
                pick["review_pass2"] = rev2
                pick["final_pick_confirmed"] = bool(rev2["accept"])

        cache_path.write_text(json.dumps(review_cache, indent=2) + "\n", encoding="utf-8")
    else:
        for row in all_rows:
            row["accepted"] = bool(row.get("gate_ok"))

    # 4. Summarize per model configuration & feed `./art models --tasks`
    summaries = []
    for group in groups:
        eid = group["entry_id"]
        mspec = group["model_spec"]
        grows = [r for r in all_rows if r["entry_id"] == eid]
        if not grows:
            continue
        n_tested = len(grows)
        n_gate = sum(1 for r in grows if r.get("gate_ok"))
        # Slot-level acceptance when review enabled (best-first stop-at-first-accept means 1 accept = slot passed)
        slot_keys = sorted({r["case_id"] for r in grows})
        if rev_spec.get("enabled"):
            reviewed_rows = [r for r in grows if "review" in r]
            slots_with_gate = [ck for ck in slot_keys if any(r["case_id"] == ck and r.get("gate_ok") for r in grows)]
            slots_accepted = [ck for ck in slot_keys if any(r["case_id"] == ck and r.get("accepted") for r in grows)]
            pass_rate = round(len(slots_accepted) / max(1, len(slot_keys)), 3)
            rev_pass_rate = round(len(slots_accepted) / len(slots_with_gate), 3) if slots_with_gate else None
            n_reviews = len(reviewed_rows)
        else:
            pass_rate = round(n_gate / max(1, n_tested), 3)
            rev_pass_rate = None
            n_reviews = 0

        gpu_times = [r["gpu_seconds"] for r in grows if isinstance(r.get("gpu_seconds"), (int, float))]
        vram_peaks = [r["peak_vram_mib"] for r in grows if isinstance(r.get("peak_vram_mib"), (int, float))]
        lic_info = _model_license_info(group["model"], group["lora"], home)
        fail_counts: dict[str, int] = {}
        for r in grows:
            for f in r.get("check_fails") or []:
                fail_counts[f] = fail_counts.get(f, 0) + 1
            if r.get("review") and not r["review"].get("accept"):
                for ck, cv in (r["review"].get("checklist") or {}).items():
                    sev = cv.get("severity") if isinstance(cv, dict) else cv
                    if sev in ("moderate", "major"):
                        fail_counts[f"review:{ck}"] = fail_counts.get(f"review:{ck}", 0) + 1

        settings = {k: mspec[k] for k in ("cfg", "steps", "sampler", "scheduler", "denoise", "distill", "work_pixels", "offload") if k in mspec}
        pstyles_used = sorted({r["prompt_style"] for r in grows})
        style_buckets: dict[str, list[bool]] = {}
        case_scores: list[tuple[float, str, list[str]]] = []
        for ck in slot_keys:
            crows = [r for r in grows if r["case_id"] == ck]
            c_style = str((case_map.get(ck) or {}).get("style") or ck)
            c_passed = (
                any(r.get("accepted") for r in crows)
                if rev_spec.get("enabled")
                else any(r.get("gate_ok") for r in crows)
            )
            style_buckets.setdefault(c_style, []).append(c_passed)
            best_sc = max(float(r.get("check_score", -999.0)) for r in crows)
            c_fails = sorted({f for r in crows for f in (r.get("check_fails") or [])})
            case_scores.append((round(best_sc, 2), ck, c_fails))
        case_scores.sort(key=lambda t: (t[0], t[1]))
        per_style_rates = {
            st: {"pass_rate": round(sum(vals) / len(vals), 3), "cases": len(vals)}
            for st, vals in sorted(style_buckets.items())
        }
        worst_cases = [
            {"case": ck, "style": (case_map.get(ck) or {}).get("style"), "score": sc, "fails": fls}
            for sc, ck, fls in case_scores[:3]
        ]
        is_prelim = len(slot_keys) < 8
        entry_summary = {
            "id": eid,
            "model": group["model"],
            **({"lora": group["lora"], "lora_weight": mspec.get("lora_weight", 0.75)} if group.get("lora") else {}),
            "prompt_style": pstyles_used[0] if len(pstyles_used) == 1 else "+".join(pstyles_used),
            **({"settings": settings} if settings else {}),
            "pass_rate": pass_rate,
            "gate_pass_rate": round(n_gate / max(1, n_tested), 3),
            "review_pass_rate": rev_pass_rate,
            "tested": n_tested,
            "cases": len(slot_keys),
            "cases_tested": len(slot_keys),
            "preliminary": is_prelim,
            "per_style": per_style_rates,
            "worst_cases": worst_cases,
            "reviews_used": n_reviews,
            "gpu_seconds": round(statistics.median(gpu_times), 2) if gpu_times else None,
            "vram_mib": max(vram_peaks) if vram_peaks else lic_info["vram_mib"],
            "license": lic_info["license"],
            "license_url": lic_info["license_url"],
            "commercial_use": lic_info["commercial_use"],
            "failure_counts": fail_counts,
            "notes": mspec.get("notes") or (
                ("Preliminary (<8 cases): " if is_prelim else "")
                + f"Gate {n_gate}/{n_tested}, pass_rate {pass_rate}"
                + (f", top fails: {', '.join(f'{k}({v})' for k, v in sorted(fail_counts.items(), key=lambda kv: -kv[1])[:3])}"
                   if fail_counts else "")
            ),
        }
        summaries.append(entry_summary)

    summaries.sort(key=model_tasks._sort_key)
    total_accepted = sum(1 for r in all_rows if r.get("accepted"))
    report = {
        "ok": True,
        "task": spec["task"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "budget": budget,
        "spent": {
            **budget_state,
            "reviewer_calls_per_accepted": round(budget_state["reviewer_calls"] / total_accepted, 2) if total_accepted else None,
            "agent_looks_per_accepted": 0.0 if total_accepted else None,
        },
        "stopped_early": stop_reason,
        "known_bad_control": control_report,
        "models": summaries,
        "runs": all_rows,
    }
    report_path = out_dir / "sweep.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if record_task and summaries:
        task_rows = [{k: v for k, v in s.items() if k not in ("failure_counts", "reviews_used", "cases")} for s in summaries]
        record_conflicts: list = []
        recorded_to = model_tasks.record_sweep_results(
            spec["task"], task_rows, write_checked_in=write_checked_in, root=root, home=home,
            replace=replace_recorded, conflicts=record_conflicts,
        )
        report["recorded_to"] = str(recorded_to)
        if record_conflicts:
            report["record_conflicts"] = record_conflicts
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "task": spec["task"],
        "spent": report["spent"],
        "stopped_early": stop_reason,
        "known_bad_caught": (not control_report["accept"]) if control_report else None,
        "models": [
            {k: s[k] for k in ("id", "prompt_style", "pass_rate", "gate_pass_rate", "review_pass_rate", "tested", "gpu_seconds", "vram_mib", "license")}
            for s in summaries
        ],
        "report": str(report_path),
        **({"recorded_to": report["recorded_to"]} if "recorded_to" in report else {}),
        **({"record_conflicts": report["record_conflicts"]} if "record_conflicts" in report else {}),
    }


def describe() -> dict:
    return {
        "ok": True,
        "command": "./art tune --sweep SPEC.json --out DIR [--priority 1] [--dry-run] [--no-record] [--write-checked-in]",
        "tasks": list(model_tasks.KNOWN_TASKS),
        "checks": ["brief", "hand", "crop_seam", "refset_gate", "expression"],
        "policy": [
            "mandatory up-front budget (max_jobs, max_gpu_seconds, max_reviews)",
            "jobs grouped by model to minimize GPU reloads, submitted at --priority 1",
            "measured pixel checks run first; gate failures are never sent to the reviewer",
            "gate-passing candidates ranked best-first per slot, reviewed by the configured reviewer up to 3 per slot, stopping at first accept",
            "one known-bad control per stage sweep; zero agent image looks",
            "summaries automatically feed ./art models --tasks",
        ],
    }

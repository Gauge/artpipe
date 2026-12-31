"""Civitai single-pass reproduction canary (`Step 3` and `./art tune --reproduce`).

For each installed text-to-image model family, selects clean single-pass SFW (`nsfw=None`) Civitai
reference images with complete metadata and no missing external LoRAs (preferring embedded ComfyUI
workflows plus a few A1111/Forge items to quantify cross-RNG seed-noise divergence), downloads only
those reference images into `data/artpipe/civitai/canary_refs/`, renders each exact seed alongside a
3-seed variation baseline in one warm grouped Artpipe job (`--priority 1`), and scores:
  - DINOv3 ViT-L/16 global cosine similarity (`dinov3_cosine`, higher is closer)
  - DINOv3 4-layer spatial patch perceptual distance (`dinov3_lpips`, lower is closer)
  - Multi-scale Oklab perceptual colour/layout distance (`ms_oklab_dist`, lower is closer)
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import time
from typing import Any
import urllib.request

import civitai_cache
import civitai_survey
import model_profiles as profiles
import model_tuner
import tune_metrics

SCHEMA = "artpipe.repro_canary/1"
# Rough per-render GPU seconds at about 1 MP on the reference card, only used to size broker leases.
SECONDS_HINT = {"klein": 5.0, "zimage": 12.0, "sdxl": 8.0}

# Exact Civitai modelVersionIds and filename markers matching our locally installed weights.
MODEL_TARGETS: dict[str, dict[str, Any]] = {
    "zimage": {
        "engine": "zimage",
        "model": "zimage",
        "distilled": True,
        "version_ids": [2442439, 3102528, 3096324],
        "family_id": "zimage_turbo",
        "model_tokens": ("z_image_turbo", "z-image-turbo", "zimage_turbo", "zimageturbo"),
        "exclude_tokens": ("bystable",),
        "vae_tokens": ("ae.safetensors", "flux_vae", "flux-vae", "z-image-turbo", "z_image_turbo", "zimage"),
        "default_clip_skip": 1,
    },
    "klein": {
        "engine": "klein",
        "model": "klein",
        "distilled": True,
        "version_ids": [2612557],
        "family_id": "klein_4b",
        "model_tokens": ("flux-2-klein-4b", "klein_4b", "klein4b", "klein-4b"),
        "exclude_tokens": ("base", "9b"),
        "vae_tokens": ("flux2-vae", "flux2_vae", "flux.2", "flux2"),
        "default_clip_skip": 1,
    },
    "klein-base-4b": {
        "engine": "klein",
        "model": "klein-base-4b",
        "distilled": False,
        "version_ids": [2612552, 2608316],
        "family_id": "klein_4b_base",
        "model_tokens": ("klein-base-4b", "4b-base", "4b_base", "klein_base_4b"),
        "exclude_tokens": ("9b",),
        "vae_tokens": ("flux2-vae", "flux2_vae", "flux.2", "flux2"),
        "default_clip_skip": 1,
    },
    "sdxl": {
        "engine": "sdxl",
        "model": "sdxl",
        "distilled": False,
        "version_ids": [128078, 126601],
        "family_id": "sdxl_base",
        "model_tokens": ("sd_xl_base_1.0", "sdxl_base_1.0", "sd_xl_base"),
        "exclude_tokens": ("refiner",),
        "vae_tokens": ("sdxl", "sd_xl"),
        "default_clip_skip": 1,
    },
    "animagine": {
        "engine": "sdxl",
        "model": "animagine",
        "distilled": False,
        "version_ids": [1408658, 1337429, 1409042],
        "family_id": "animagine",
        "model_tokens": ("animagine-xl-4.0", "animagine-xl-4", "animaginexl4", "animagine_xl_4"),
        "vae_tokens": ("sdxl", "sd_xl"),
        "default_clip_skip": 2,
    },
    "illustrious-xl-v11": {
        "engine": "sdxl",
        "model": "illustrious-xl-v11",
        "distilled": False,
        "version_ids": [1411690, 1389133, 889818],
        "family_id": "illustrious",
        "model_tokens": ("illustrious-xl-v1.1", "illustrious_xl_v1.1", "illustriousxl_v11", "illustrious-xl-v11", "illustriousxlv11"),
        "vae_tokens": ("sdxl", "sd_xl"),
        "default_clip_skip": 2,
    },
    "noobai-xl-v11": {
        "engine": "sdxl",
        "model": "noobai-xl-v11",
        "distilled": False,
        "version_ids": [1116447],
        "family_id": "noobai",
        "model_tokens": ("noobai-xl-v1.1", "noobai-xl-1.1", "noobaixl_v11", "noobai_xl_v1.1", "noobaixlnaixl_epsilonpred11version"),
        "exclude_tokens": ("vpred", "v-pred"),
        "vae_tokens": ("sdxl", "sd_xl"),
        "default_clip_skip": 2,
    },
}

_VALID_COMFY_SAMPLERS = frozenset({
    "euler", "euler_cfg_pp", "euler_ancestral", "euler_ancestral_cfg_pp", "heun", "heunpp2",
    "dpm_2", "dpm_2_ancestral", "lms", "dpm_fast", "dpm_adaptive", "dpmpp_2s_ancestral",
    "dpmpp_2s_ancestral_cfg_pp", "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_cfg_pp",
    "dpmpp_2m_sde", "dpmpp_2m_sde_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "ddpm", "lcm",
    "ipndm", "ipndm_v", "deis", "res_multistep", "res_multistep_cfg_pp", "res_multistep_ancestral",
    "res_2s", "er_sde", "gradient_estimation", "ddim", "uni_pc", "uni_pc_bh2",
})
_VALID_COMFY_SCHEDULERS = frozenset({
    "normal", "karras", "exponential", "sgm_uniform", "simple", "ddim_uniform", "beta",
    "linear_quadratic", "kl_optimal", "bong_tangent",
})


def _exact_dims_ok(w: Any, h: Any, *, max_side: int = 2048) -> bool:
    """True when the original latent size can be reproduced exactly (same noise tensor shape)."""
    return isinstance(w, int) and isinstance(h, int) and w % 16 == 0 and h % 16 == 0 and 512 <= min(w, h) and max(w, h) <= max_side


_NO_VAE = ("", "none", "automatic", "auto", "baked", "default", "null")


def name_matches_target(model_name: Any, spec: dict[str, Any]) -> bool:
    """True when a recorded checkpoint filename names this exact target (not a finetune or sibling)."""
    name = str(model_name or "").lower().replace("\\", "/").rsplit("/", 1)[-1]
    if not name:
        return False
    if any(tok in name for tok in spec.get("exclude_tokens", ())) or re.search(r"(^|[^a-z])(q[2-8]_[k0-9]|gguf|nf4)", name):
        return False
    return any(tok in name for tok in spec.get("model_tokens", ()))


def vae_matches_target(vae: Any, spec: dict[str, Any]) -> bool:
    """True when no external VAE is recorded or it is the family's stock VAE (custom finetuned VAEs fail)."""
    name = str(vae or "").strip().lower().replace("\\", "/").rsplit("/", 1)[-1]
    if name in _NO_VAE:
        return True
    if any(bad in name for bad in ("ultra", "anime", "detail", "custom", "kl-f8-anime", "blessed", "taesd")):
        return False
    return any(tok in name for tok in spec.get("vae_tokens", ()))


def _snap_dims(w: int, h: int, *, max_side: int = 1344, min_side: int = 512) -> tuple[int, int]:
    if _exact_dims_ok(w, h):
        return w, h
    scale = 1.0
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
    elif min(w, h) < min_side:
        scale = min_side / max(1, min(w, h))
    sw = max(64, int(round((w * scale) / 16.0) * 16))
    sh = max(64, int(round((h * scale) / 16.0) * 16))
    return sw, sh


def collect_model_canaries(
    model_id: str,
    *,
    limit: int = 18,
    a1111_quota: int = 4,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Collect clean single-pass no-LoRA SFW Civitai items for an installed checkpoint."""
    if model_id not in MODEL_TARGETS:
        raise ValueError(f"Unsupported canary model {model_id}; available: {sorted(MODEL_TARGETS)}")
    spec = MODEL_TARGETS[model_id]
    cdir = Path(cache_dir).resolve() if cache_dir else civitai_cache.default_cache_dir()

    candidates: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_renders: set[tuple[Any, str]] = set()

    def _consider(rec: dict[str, Any], source_tag: str) -> None:
        url = rec.get("url")
        if not isinstance(url, str) or not url.startswith("https://"):
            return
        if url in seen_urls:
            return
        # The same render is often posted as a showcase and as a community image.
        dedup = (rec.get("seed"), str(rec.get("prompt") or "").strip()[:200])
        if dedup in seen_renders:
            return
        if not rec.get("single_pass") or rec.get("uses_lora") or rec.get("needs_input_image"):
            return
        w, h = rec.get("width"), rec.get("height")
        if not (isinstance(w, int) and isinstance(h, int) and 384 <= w <= 2048 and 384 <= h <= 2048):
            return
        if not isinstance(rec.get("seed"), int) or rec["seed"] < 0:
            return
        if not vae_matches_target(rec.get("vae"), spec):
            return
        # Civitai links resources by hash or by the uploader's tag, and both can name a finetune or a
        # quantized sibling. A recorded checkpoint filename must name this exact target.
        if rec.get("model_name") and not name_matches_target(rec["model_name"], spec):
            return
        ckpt_ids = set(rec.get("checkpoint_version_ids") or [])
        if ckpt_ids and not ckpt_ids & set(spec["version_ids"]) and not name_matches_target(rec.get("model_name"), spec):
            return
        seen_urls.add(url)
        seen_renders.add(dedup)
        candidates.append({**rec, "source_tag": source_tag})

    # 1. Publisher showcase images on exact modelVersionIds
    for vid in spec["version_ids"]:
        try:
            mv = civitai_cache.fetch_json(f"/api/v1/model-versions/{vid}", cache_dir=cdir, sfw_only=True)
        except Exception:
            continue
        for idx, img in enumerate(mv.get("images") or []):
            if int(img.get("nsfwLevel") or 1) > 1 or img.get("type", "image") != "image":
                continue
            synthetic_id = int(vid) * 1000 + idx
            parsed = civitai_survey.parse_image_record({**img, "id": synthetic_id, "modelVersionIds": [vid]})
            _consider(parsed, f"showcase:{vid}")

    # 2. Top-reacted community images on exact modelVersionIds
    for vid in spec["version_ids"]:
        cursor = None
        for page_i in range(6):
            if page_i >= 2 and len(candidates) >= limit:
                break
            params: dict[str, Any] = {
                "limit": 100,
                "nsfw": "None",
                "sort": "Most Reactions",
                "period": "AllTime",
                "withMeta": True,
                "modelVersionId": vid,
            }
            if cursor:
                params["cursor"] = cursor
            try:
                doc = civitai_cache.fetch_json("/api/v1/images", params, cache_dir=cdir, sfw_only=True)
            except Exception:
                break
            for it in doc.get("items") or []:
                if it.get("nsfw") is True or str(it.get("nsfwLevel") or "None") not in ("None", "1", "PG"):
                    continue
                if it.get("type", "image") != "image":
                    continue
                _consider(civitai_survey.parse_image_record(it), f"version:{vid}")
            cursor = (doc.get("metadata") or {}).get("nextCursor")
            if not cursor:
                break

    # 3. Supplement with ComfyUI workflow items from the family survey matching model_tokens
    survey_jsonl = cdir / "survey_images.jsonl"
    if survey_jsonl.is_file():
        with survey_jsonl.open("r", encoding="utf-8") as sfh:
            for line in sfh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("family") != spec["family_id"]:
                    continue
                if name_matches_target(row.get("model_name"), spec):
                    _consider(row, f"family:{spec['family_id']}")

    # Exact latent size first: a resized copy cannot share the original's noise tensor.
    candidates.sort(key=lambda r: not _exact_dims_ok(r.get("width"), r.get("height")))
    # Prioritize ComfyUI workflows first, then hosted single-pass, plus a quota of A1111/Forge items
    comfy_pool = [r for r in candidates if r.get("comfy_workflow")]
    a1111_pool = [r for r in candidates if r.get("a1111_forge")]
    onsite_pool = [r for r in candidates if not r.get("comfy_workflow") and not r.get("a1111_forge")]

    selected: list[dict[str, Any]] = []
    selected.extend(comfy_pool[: max(0, limit - a1111_quota)])
    selected.extend(a1111_pool[: min(a1111_quota, limit - len(selected))])
    if len(selected) < limit:
        selected.extend(onsite_pool[: limit - len(selected)])
    if len(selected) < limit:
        rem = [r for r in (comfy_pool + a1111_pool) if r["url"] not in {s["url"] for s in selected}]
        selected.extend(rem[: limit - len(selected)])
    return selected[:limit]


def download_reference_images(records: list[dict[str, Any]], dest_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """Download reference images (no unpickling, Pillow-verified), returning `(ready_records, downloaded_bytes)`."""
    from io import BytesIO

    from PIL import Image

    dest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dest_dir / "manifest.json"
    existing: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file():
        try:
            for item in json.loads(manifest_path.read_text(encoding="utf-8")).get("images", []):
                existing[str(item["id"])] = item
        except (OSError, ValueError):
            pass

    ready: list[dict[str, Any]] = []
    downloaded_bytes = 0
    manifest_rows: list[dict[str, Any]] = []

    for rec in records:
        rid = str(rec["id"])
        prev = existing.get(rid)
        local_file = dest_dir / f"{rid}.png"
        if prev and local_file.is_file() and hashlib.sha256(local_file.read_bytes()).hexdigest() == prev.get("sha256"):
            ready.append({**rec, "ref_path": str(local_file), "ref_sha256": prev["sha256"]})
            manifest_rows.append(prev)
            continue

        req = urllib.request.Request(rec["url"], headers={"User-Agent": civitai_cache.USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            downloaded_bytes += len(raw)
            with Image.open(BytesIO(raw)) as im:
                rgb = im.convert("RGB")
                rgb.save(local_file, format="PNG")
            sha = hashlib.sha256(local_file.read_bytes()).hexdigest()
            mrow = {
                "id": rec["id"],
                "file": local_file.name,
                "sha256": sha,
                "bytes": local_file.stat().st_size,
                "source_url": rec["url"],
                "tool": rec.get("tool"),
                "license": "Civitai public SFW showcase/community image (local non-distributed reproduction benchmark only; untracked)",
            }
            manifest_rows.append(mrow)
            ready.append({**rec, "ref_path": str(local_file), "ref_sha256": sha})
        except Exception:
            continue

    manifest_path.write_text(
        json.dumps(
            {
                "schema": "artpipe.civitai_canary_refs/1",
                "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "images": manifest_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return ready, downloaded_bytes


def record_to_artpipe_step(
    model_id: str,
    rec: dict[str, Any],
    *,
    step_id: str,
    seed_override: int | None = None,
    apply_fixes: bool = True,
) -> dict[str, Any]:
    """Translate one parsed Civitai single-pass metadata record into an Artpipe `image` step."""
    spec = MODEL_TARGETS[model_id]
    engine = spec["engine"]
    distilled = bool(spec["distilled"])

    w, h = _snap_dims(int(rec["width"]), int(rec["height"]))
    prompt = tune_metrics.translate_civitai_prompt(rec.get("prompt")) if apply_fixes else str(rec.get("prompt") or "").strip()
    if not prompt:
        prompt = "illustration"
    negative = tune_metrics.translate_civitai_prompt(rec.get("negative")) if apply_fixes else str(rec.get("negative") or "")

    steps = max(1, min(60, int(rec.get("steps") or (4 if model_id == "klein" else 8 if model_id == "zimage" else 28))))
    seed = int(seed_override if seed_override is not None else rec["seed"]) % (2 ** 62)

    raw_samp = rec.get("sampler")
    raw_sched_val = rec.get("scheduler")
    if isinstance(raw_samp, str) and raw_samp not in _VALID_COMFY_SAMPLERS:
        nsamp, nsched = civitai_survey.normalize_sampler_scheduler(raw_samp, raw_sched_val)
        if nsamp:
            raw_samp = nsamp
        if nsched and (not raw_sched_val or raw_sched_val == "normal"):
            raw_sched_val = nsched
    samp = str(raw_samp or ("euler" if engine == "klein" else "res_multistep" if engine == "zimage" else "dpmpp_2m"))
    if samp not in _VALID_COMFY_SAMPLERS:
        samp = "euler" if engine in ("klein", "zimage") else "dpmpp_2m"
    sched = str(raw_sched_val or "normal")

    step: dict[str, Any] = {
        "id": step_id,
        "kind": "image",
        "engine": engine,
        "model": spec["model"],
        "prompt": prompt,
        "width": w,
        "height": h,
        "steps": steps,
        "seed": seed,
        "sampler": samp,
        "use_tuned_profile": False,
    }

    if engine == "klein":
        # FLUX.2 Klein uses Flux2Scheduler unless an embedded ComfyUI graph explicitly named a BasicScheduler
        if apply_fixes:
            raw_sched = str(rec.get("raw_scheduler") or "").strip().lower()
            if rec.get("comfy_workflow") and raw_sched in _VALID_COMFY_SCHEDULERS and raw_sched not in ("", "flux2"):
                step["scheduler"] = raw_sched
            else:
                step["scheduler"] = "flux2"
        else:
            step["scheduler"] = sched if sched in _VALID_COMFY_SCHEDULERS else "normal"
        if not distilled:
            cfg = float(rec.get("cfg") or 4.0)
            step["cfg"] = max(1.0, min(12.0, cfg))
            if negative:
                step["negative"] = negative
    elif engine == "zimage":
        step["scheduler"] = sched if sched in _VALID_COMFY_SCHEDULERS else "simple"
        cfg = float(rec.get("cfg") or 1.0)
        step["cfg"] = max(1.0, min(6.0, cfg))
        if negative and step["cfg"] > 1.05:
            step["negative"] = negative
        if isinstance(rec.get("shift"), (int, float)) and 0.5 <= float(rec["shift"]) <= 10.0:
            step["shift"] = float(rec["shift"])
    else:
        # SDXL / Animagine / Illustrious
        step["scheduler"] = sched if sched in _VALID_COMFY_SCHEDULERS else "normal"
        cfg = float(rec.get("cfg") or 6.0)
        step["cfg"] = max(1.0, min(15.0, cfg))
        if negative:
            step["negative"] = negative
        if apply_fixes:
            cs = rec.get("clip_skip")
            if not isinstance(cs, int) or cs < 1:
                cs = int(spec.get("default_clip_skip", 1))
            if cs > 1:
                step["clip_skip"] = min(12, cs)

    return step


def render_key(step: dict[str, Any]) -> str:
    """Content key of one render: the step JSON without its id."""
    body = {k: v for k, v in step.items() if k != "id"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:32]


def load_render_cache(wroot: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    path = wroot / "render_cache.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if Path(row.get("png", "")).is_file():
                out[row["key"]] = row
    return out


def record_run(manifest_path: Path, wroot: Path) -> int:
    """Append every finished render of an Artpipe run (complete or interrupted) to the render cache."""
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_dir = manifest_path.parent
    raw = doc.get("steps") or []
    state = {st.get("id"): st for st in (raw if isinstance(raw, list) else raw.values()) if isinstance(st, dict)}
    known = load_render_cache(wroot)
    added = 0
    with (wroot / "render_cache.jsonl").open("a", encoding="utf-8") as fh:
        for st in (doc.get("job") or {}).get("steps") or []:
            info = state.get(st.get("id")) or {}
            png = run_dir / st["id"] / "pass-01.png"
            key = render_key(st)
            if key in known or info.get("state") != "ok" or not png.is_file():
                continue
            secs = sum(float(g["seconds"]) for g in info.get("graphs") or [] if isinstance(g.get("seconds"), (int, float)))
            mods = (info.get("provenance") or {}).get("models") or []
            fh.write(json.dumps({
                "key": key, "png": str(png), "seconds": round(secs, 3), "run": doc.get("id"),
                "checkpoint_sha256": mods[0].get("sha256") if mods and isinstance(mods[0], dict) else None,
            }) + "\n")
            added += 1
    return added


def run_model_repro_canary(
    model_id: str,
    *,
    per_model: int = 16,
    baseline_seeds: int = 3,
    apply_fixes: bool = True,
    art_bin: str | None = None,
    work_root: Path | None = None,
    home: Path | None = None,
    priority: int = 1,
) -> dict[str, Any]:
    """Run the full reproduction canary for one model in a single warm grouped batch."""
    spec = MODEL_TARGETS[model_id]
    home_dir = Path(home or model_tuner._default_home()).resolve()
    abin = art_bin or model_tuner._default_art_bin()
    wroot = Path(work_root or (home_dir / "output/tuning/repro_canary")).resolve() / (model_id + ("" if apply_fixes else "_nofix"))
    wroot.mkdir(parents=True, exist_ok=True)

    summary_file = wroot / "summary.json"
    if summary_file.is_file():
        cached_doc = json.loads(summary_file.read_text(encoding="utf-8"))
        if cached_doc.get("ok") and len(cached_doc.get("items", [])) >= min(3, per_model):
            return {**cached_doc, "cached": True}

    records = collect_model_canaries(model_id, limit=per_model)
    ref_dir = home_dir / "data/artpipe/civitai/canary_refs" / model_id
    ready, dl_bytes = download_reference_images(records, ref_dir)
    if not ready:
        return {"ok": False, "model": model_id, "error": "no downloadable clean single-pass reference images"}

    steps: list[dict[str, Any]] = []
    step_map: list[tuple[dict[str, Any], str, list[str]]] = []
    for idx, rec in enumerate(ready):
        cid = f"c{idx:02d}_exact"
        steps.append(record_to_artpipe_step(model_id, rec, step_id=cid, apply_fixes=apply_fixes))
        b_ids = []
        base_seed = int(rec["seed"])
        for b_i, offset in enumerate((100003, 200009, 300017)[:baseline_seeds]):
            bid = f"c{idx:02d}_base{b_i + 1}"
            b_seed = (base_seed + offset) % (2 ** 31 - 1)
            steps.append(record_to_artpipe_step(model_id, rec, step_id=bid, seed_override=b_seed, apply_fixes=apply_fixes))
            b_ids.append(bid)
        step_map.append((rec, cid, b_ids))

    job_path = wroot / "job.json"
    job_path.write_text(json.dumps({"steps": steps}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cache = load_render_cache(wroot)
    todo = [st for st in steps if render_key(st) not in cache]
    wall_s = 0.0
    run_manifest = None
    per_step = SECONDS_HINT.get(spec["engine"], 15.0) * (1.0 if spec["distilled"] else 2.0)
    for c_idx, chunk in enumerate(model_tuner.lease_chunks(todo, per_step)):
        rel_job = model_tuner._stage_job_file({"steps": chunk}, f"repro_{model_id}_{'fix' if apply_fixes else 'nofix'}_{c_idx}.json")
        t0 = time.perf_counter()
        proc = model_tuner.run_art_job_leased(abin, rel_job, model_id=spec["model"], priority=priority,
                                              task=f"repro:{model_id}:{c_idx}")
        wall_s = round(wall_s + time.perf_counter() - t0, 2)
        try:
            run_res = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
        except ValueError:
            run_res = {}
        run_manifest = run_res.get("manifest")
        if run_manifest and (home_dir / run_manifest).is_file():
            record_run(home_dir / run_manifest, wroot)
        if proc.returncode != 0 or not run_res.get("ok"):
            return {
                "ok": False,
                "model": model_id,
                "wall_seconds": wall_s,
                "returncode": proc.returncode,
                "renders_cached": len(steps) - len(todo) + len(load_render_cache(wroot)) - len(cache),
                "resume": "rerun the same command; finished renders are reused from render_cache.jsonl",
                "stdout_tail": proc.stdout[-800:],
                "stderr_tail": proc.stderr[-800:],
            }
    if todo:
        cache = load_render_cache(wroot)
    by_id = {st["id"]: cache.get(render_key(st)) for st in steps}
    gpu_s = sum(float((by_id[st["id"]] or {}).get("seconds") or 0.0) for st in steps)
    manifest_rel = run_manifest

    def _find_step_png(sid: str) -> Path | None:
        rec_c = by_id.get(sid)
        return Path(rec_c["png"]) if rec_c and Path(rec_c["png"]).is_file() else None

    # Batch extract DINOv3 features on CPU across all originals + copies + baselines in ONE load
    all_paths: list[Path] = []
    valid_entries = []
    for rec, cid, bids in step_map:
        ref_p = Path(rec["ref_path"])
        copy_p = _find_step_png(cid)
        base_ps = [p for p in (_find_step_png(bid) for bid in bids) if p is not None]
        if ref_p.is_file() and copy_p is not None and len(base_ps) >= 1:
            valid_entries.append((rec, ref_p, copy_p, base_ps))
            all_paths.extend([ref_p, copy_p, *base_ps])

    feats = model_tuner._extract_features_subprocess(all_paths, home_dir)
    feat_by_path = {str(p): f for p, f in zip(all_paths, feats)}

    our_sha = next((str(r["checkpoint_sha256"]) for r in by_id.values() if r and r.get("checkpoint_sha256")), "")

    scored_items: list[dict[str, Any]] = []
    for rec, ref_p, copy_p, base_ps in valid_entries:
        f_ref = feat_by_path[str(ref_p)]
        f_copy = feat_by_path[str(copy_p)]
        f_bases = [feat_by_path[str(bp)] for bp in base_ps]

        c_cos = tune_metrics.dinov3_cosine(f_copy, f_ref)
        b_cos = [tune_metrics.dinov3_cosine(fb, f_ref) for fb in f_bases]
        c_lp = tune_metrics.dinov3_lpips(f_copy, f_ref)
        b_lp = [tune_metrics.dinov3_lpips(fb, f_ref) for fb in f_bases]
        c_ok = tune_metrics.ms_oklab_distance(copy_p, ref_p)
        b_ok = [tune_metrics.ms_oklab_distance(bp, ref_p) for bp in base_ps]
        health = tune_metrics.measure_render_health(copy_p)

        b_cos_mean = statistics.mean(b_cos)
        b_lp_mean = statistics.mean(b_lp)
        b_ok_mean = statistics.mean(b_ok)

        scored_items.append({
            "civitai_id": rec["id"],
            "tool": rec.get("tool"),
            "source_tag": rec.get("source_tag"),
            "model_name": rec.get("model_name"),
            "vae": rec.get("vae"),
            "model_hash": rec.get("model_hash"),
            "exact_weights": bool(rec.get("model_hash")) and bool(our_sha) and our_sha.startswith(str(rec["model_hash"])),
            "rng": rec.get("rng"),
            "emphasis_mode": rec.get("emphasis_mode"),
            "comfy_workflow": bool(rec.get("comfy_workflow")),
            "a1111_forge": bool(rec.get("a1111_forge")),
            "steps": rec.get("steps"),
            "cfg": rec.get("cfg"),
            "sampler": rec.get("sampler"),
            "scheduler": rec.get("scheduler"),
            "clip_skip": rec.get("clip_skip"),
            "size": [rec.get("width"), rec.get("height")],
            "exact_dims": _exact_dims_ok(rec.get("width"), rec.get("height")),
            "health_ok": health["ok"],
            "copy_dinov3_cosine": c_cos,
            "baseline_dinov3_cosine_mean": round(b_cos_mean, 5),
            "cosine_gain": round(c_cos - b_cos_mean, 5),
            "copy_dinov3_lpips": c_lp,
            "baseline_dinov3_lpips_mean": round(b_lp_mean, 5),
            "lpips_gain": round(b_lp_mean - c_lp, 5),
            "copy_oklab_dist": c_ok,
            "baseline_oklab_dist_mean": round(b_ok_mean, 5),
            "oklab_gain": round(b_ok_mean - c_ok, 5),
            "closer_than_seed_mean": (c_lp < b_lp_mean) and (c_cos > b_cos_mean),
            "beats_all_3_seeds_lpips": c_lp < min(b_lp),
            "ref_path": str(ref_p),
            "copy_path": str(copy_p),
        })

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        return {
            "n": len(subset),
            "health_pass_rate": round(sum(1 for r in subset if r["health_ok"]) / len(subset), 4),
            "mean_copy_cosine": round(statistics.mean(r["copy_dinov3_cosine"] for r in subset), 4),
            "mean_baseline_cosine": round(statistics.mean(r["baseline_dinov3_cosine_mean"] for r in subset), 4),
            "mean_cosine_gain": round(statistics.mean(r["cosine_gain"] for r in subset), 4),
            "mean_copy_lpips": round(statistics.mean(r["copy_dinov3_lpips"] for r in subset), 4),
            "mean_baseline_lpips": round(statistics.mean(r["baseline_dinov3_lpips_mean"] for r in subset), 4),
            "mean_lpips_gain": round(statistics.mean(r["lpips_gain"] for r in subset), 4),
            "mean_oklab_gain": round(statistics.mean(r["oklab_gain"] for r in subset), 4),
            "closer_than_seed_mean_rate": round(sum(1 for r in subset if r["closer_than_seed_mean"]) / len(subset), 4),
            "beats_all_3_seeds_rate": round(sum(1 for r in subset if r["beats_all_3_seeds_lpips"]) / len(subset), 4),
        }

    same_rng = [r for r in scored_items if not r["a1111_forge"]]
    comfy_only = [r for r in scored_items if r["comfy_workflow"]]
    a1111_only = [r for r in scored_items if r["a1111_forge"]]

    dev_info = model_tuner._configured_device(model_tuner._probe_host(home_dir), home_dir)
    out_doc = {
        "ok": True,
        "schema": SCHEMA,
        "model": model_id,
        "apply_fixes": apply_fixes,
        "run_manifest": manifest_rel,
        "render_cache": "render_cache.jsonl (step JSON hash -> PNG, GPU seconds, checkpoint SHA-256)",
        "renders": len(steps),
        "our_checkpoint_sha256": our_sha or None,
        "downloaded_bytes": dl_bytes,
        "measured_on_device": dev_info,
        "wall_seconds": wall_s,
        "gpu_seconds": round(gpu_s, 2),
        "gpu_seconds_note": "sum of per-render ComfyUI graph seconds, including renders reused from earlier interrupted runs",
        "seconds_per_render": round(gpu_s / max(1, len(steps)), 3),
        "overall": _agg(scored_items),
        "comfyui_embedded": _agg(comfy_only),
        "comfyui_and_hosted": _agg(same_rng),
        "a1111_forge_cross_rng": _agg(a1111_only),
        "items": scored_items,
    }
    summary_file.write_text(json.dumps(out_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_doc


# Re-renders of an unchanged pipeline measured 0.0-0.0012 DINOv3 patch distance from the stored copy
# (16 items, 7 models); seed variation is about 0.1. Sensitivity to small setting changes is not yet measured.
QUICK_MATCH_LPIPS = 0.005


def quick_check(
    model_id: str,
    *,
    n: int = 4,
    art_bin: str | None = None,
    home: Path | None = None,
    priority: int = 1,
) -> dict[str, Any]:
    """Minutes-scale reusable tuning check built from a stored full canary (`summary.json`).

    Re-renders only the exact-seed copies of up to `n` same-RNG items that the full run reproduced
    (copy closer than all 3 seed baselines), then re-scores each new copy against its original and
    the stored seed baselines. An item passes when the new copy still beats every baseline on the
    DINOv3 patch distance. Any setting, node, precision or ComfyUI change that moves the pipeline
    away from the community's results shows up as lost passes, at about n renders of GPU time.
    """
    home_dir = Path(home or model_tuner._default_home()).resolve()
    abin = art_bin or model_tuner._default_art_bin()
    wroot = home_dir / "output/tuning/repro_canary" / model_id
    summary_file = wroot / "summary.json"
    if not summary_file.is_file():
        return {"ok": False, "model": model_id, "error": "no stored full canary; run ./art tune MODEL --reproduce first"}
    full = json.loads(summary_file.read_text(encoding="utf-8"))
    job = json.loads((wroot / "job.json").read_text(encoding="utf-8"))
    # Resumed canaries mix renders from several runs, so run folder names do not match job.json step IDs.
    # Resolve each stored copy through the render cache (step content -> PNG) instead.
    cache = load_render_cache(wroot)
    job_steps = job.get("steps", [])
    png_of = {st["id"]: (cache.get(render_key(st)) or {}).get("png") for st in job_steps}
    step_of_png = {png: st for st in job_steps if (png := png_of[st["id"]])}
    pool = [it for it in full.get("items", []) if not it.get("a1111_forge") and it.get("beats_all_3_seeds_lpips")]
    pool.sort(key=lambda it: it["copy_dinov3_lpips"] - it["baseline_dinov3_lpips_mean"])
    chosen = []
    for it in pool:
        st = step_of_png.get(str(it["copy_path"]))
        if not st or not st["id"].endswith("_exact"):
            continue
        prefix = st["id"][: -len("_exact")] + "_base"
        bases = [Path(png_of[b["id"]]) for b in job_steps if b["id"].startswith(prefix) and png_of.get(b["id"])]
        if Path(it["ref_path"]).is_file() and bases:
            chosen.append((it, st, bases))
        if len(chosen) >= n:
            break
    if not chosen:
        return {"ok": False, "model": model_id, "error": "stored canary has no reproduced same-RNG items"}
    q_steps = [{**st, "id": f"q{i:02d}"} for i, (_, st, _) in enumerate(chosen)]
    rel_job = model_tuner._stage_job_file({"steps": q_steps}, f"repro_quick_{model_id}.json", audit_copy=wroot / "quick_job.json")
    t0 = time.perf_counter()
    proc = model_tuner.run_art_job_leased(abin, rel_job, model_id=MODEL_TARGETS[model_id]["model"], priority=priority,
                                          task=f"repro_quick:{model_id}")
    wall_s = round(time.perf_counter() - t0, 2)
    try:
        run_res = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
    except ValueError:
        run_res = {}
    if proc.returncode != 0 or not run_res.get("ok"):
        return {"ok": False, "model": model_id, "wall_seconds": wall_s, "stdout_tail": proc.stdout[-800:], "stderr_tail": proc.stderr[-800:]}
    run_dir = (home_dir / run_res["manifest"]).parent
    paths: list[Path] = []
    for i, (it, _, bases) in enumerate(chosen):
        paths.extend([Path(it["ref_path"]), run_dir / f"q{i:02d}" / "pass-01.png", Path(it["copy_path"]), *bases])
    feats = model_tuner._extract_features_subprocess(paths, home_dir)
    rows, k = [], 0
    for i, (it, _, bases) in enumerate(chosen):
        f_ref, f_new, f_old = feats[k], feats[k + 1], feats[k + 2]
        f_bases = feats[k + 3:k + 3 + len(bases)]
        k += 3 + len(bases)
        b_lp = [tune_metrics.dinov3_lpips(fb, f_ref) for fb in f_bases]
        b_cos = [tune_metrics.dinov3_cosine(fb, f_ref) for fb in f_bases]
        new_lp = tune_metrics.dinov3_lpips(f_new, f_ref)
        drift = tune_metrics.dinov3_lpips(f_new, f_old)
        rows.append({
            "civitai_id": it["civitai_id"],
            "new_copy_dinov3_lpips": new_lp,
            "stored_copy_dinov3_lpips": it["copy_dinov3_lpips"],
            "baseline_dinov3_lpips_min": round(min(b_lp), 5),
            "new_copy_dinov3_cosine": tune_metrics.dinov3_cosine(f_new, f_ref),
            "baseline_dinov3_cosine_mean": round(statistics.mean(b_cos), 5),
            "new_vs_stored_copy_dinov3_lpips": drift,
            "beats_all_baselines": new_lp < min(b_lp),
            "matches_stored_copy": drift <= QUICK_MATCH_LPIPS,
            "pass": new_lp < min(b_lp) or drift <= QUICK_MATCH_LPIPS,
        })
    passed = sum(r["pass"] for r in rows)
    out = {
        "ok": True,
        "schema": "artpipe.repro_quick_check/1",
        "model": model_id,
        "full_canary_run": full.get("run_manifest"),
        "renders": len(q_steps),
        "wall_seconds": wall_s,
        "measured_on_device": model_tuner._configured_device(model_tuner._probe_host(home_dir), home_dir),
        "passed": passed,
        "n": len(rows),
        "pass_rate": round(passed / len(rows), 4),
        "rule": (f"new copy DINOv3 patch distance to the original below all 3 stored seed baselines, or the new copy "
                 f"matches the stored validated copy within {QUICK_MATCH_LPIPS} (pipeline unchanged)"),
        "items": rows,
    }
    (wroot / "quick_check.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run Civitai single-pass reproduction canary.")
    ap.add_argument("--models", nargs="+", default=list(MODEL_TARGETS.keys()))
    ap.add_argument("--per-model", type=int, default=16)
    ap.add_argument("--no-fixes", action="store_true")
    ap.add_argument("--priority", type=int, default=1)
    args = ap.parse_args()

    results = {}
    for mid in args.models:
        res = run_model_repro_canary(mid, per_model=args.per_model, apply_fixes=not args.no_fixes, priority=args.priority)
        results[mid] = {k: v for k, v in res.items() if k != "items"}
        print(json.dumps({mid: results[mid]}), flush=True)

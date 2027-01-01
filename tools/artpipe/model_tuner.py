"""Caller-triggered model tuning, drift checks, and planted-bad tuner validation (`./art tune`).

Implements the 5-stage `./art tune` pipeline (`docs/artpipe/design/TUNING.md`):
  1. Stage 1 (CPU priors): calls `civitai.priors(target)` + local `model_profiles` & `civitai_defaults.json`.
  2. Stage 2 (Plan & cost): builds a justified, target-specific candidate set around priors (never a blind grid)
     and predicts GPU minutes + VRAM fit against `./art host` (`--plan-only` returns here with 0 GPU work).
  3. Stage 3 (Successive-halving 8-style bench): runs Rung 1 (8 styles x 1 case x 1 seed) and Rung 2
     (top 2 + incumbent x 8 styles x 4 pinned seeds = 32 paired cells) grouped by model with zero swaps,
     scoring strictly with validated measures (`tune_metrics.measure_render_health` [0/64 clean FF] +
     DINOv3 cosine/LPIPS + multi-scale Oklab distance). Advisory brief gates never decide anything.
  4. Stage 4 (Paired statistical decision & profile): case-clustered paired bootstrap 95% CI + exact
     sign test (`tune_metrics.paired_compare`); promotes only when lower bound clears incumbent (or Pareto
     speed win >=25% faster with non-inferior CIs), recording predicted vs actual GPU minutes and CIs.
  5. Stage 5 (`--check-drift`): re-renders the pinned canary anchor and checks pixel/Oklab/DINOv3 drift.

Also provides `--validate-tuner`, testing >=12 planted known-bad settings across >=4 model families
(including a LoRA) and verifying 100% catch rate (every planted bad config ranked below known-good and
never promoted).
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time
from typing import Any

import civitai
import fit_rule
import host_info
import model_fetch
import model_profiles as profiles
from model_records import TUNED
from paths import cli_command
import tune_metrics

SCHEMA = "artpipe.tuned_profile/1"
CANONICAL_STYLES = (
    "photoreal",
    "semi_real",
    "painterly",
    "cel_anime",
    "flat_vector",
    "line_art",
    "pixel_art",
    "toon_3d",
)
PINNED_SEEDS = (17, 29, 42, 73)

STYLE_DESCRIPTORS: dict[str, tuple[str, str]] = {
    "photoreal": ("realistic photograph, natural lighting, sharp focus", "photorealistic, raw photo, sharp focus"),
    "semi_real": ("semi-realistic digital character illustration, soft painted shading", "semi-realistic, detailed illustration, soft shading"),
    "painterly": ("expressive painterly illustration, visible brushwork, rich lighting", "painterly, traditional media, brushstroke texture"),
    "cel_anime": ("clean 2D anime cel illustration, crisp lineart, cel shading", "anime style, cel shading, clean lineart"),
    "flat_vector": ("clean flat vector game art illustration, bold shapes, flat colours", "flat color, vector art, bold clean shapes"),
    "line_art": ("clean black and white ink line art drawing on plain light paper", "monochrome, lineart, ink drawing, clean lines"),
    "pixel_art": ("crisp 2D pixel art sprite illustration, clean pixel clusters, limited palette", "pixel art, crisp pixels, retro game sprite"),
    "toon_3d": ("stylized 3D toon render, smooth NPR shading, studio lighting", "3d render, toon shading, stylized 3d"),
}

TUNE_VARIABLES: list[dict[str, Any]] = [
    {"name": "steps", "values": [1, 2, 3, 4, 6, 8, 9, 12, 20, 28, 30, 36, 40], "why": "Under-stepping leaves noise/blur or blotchy fine texture; over-stepping wastes GPU minutes past convergence."},
    {"name": "cfg", "values": [1.0, 3.5, 4.0, 4.5, 5.0, 6.0, 6.5, 18.0, 19.0], "why": "Too-low CFG collapses contrast on undistilled models; too-high CFG burns chroma and clips highlights."},
    {"name": "sampler_scheduler", "values": ["euler:flux2", "euler:simple", "euler:normal", "dpmpp_2m:karras", "euler_ancestral:normal", "res_multistep:simple", "dpmpp_2s_ancestral:ddim_uniform"], "why": "Mismatched solver/sigma schedule leaves residual noise on distilled flow models or soft edges on epsilon/v-pred SDXL."},
    {"name": "clip_skip", "values": [1, 2, 11], "why": "Anime SDXL finetunes (Illustrious, NoobAI, Animagine) train against penultimate CLIP layer (-2); wrong layer shifts tag conditioning."},
    {"name": "prediction", "values": ["eps", "v_prediction"], "why": "Applying v-prediction/ZSNR scaling to an epsilon-trained checkpoint (or vice versa) destroys dynamic range and colour."},
    {"name": "vae", "values": ["default", "klein-4b-vae.safetensors"], "why": "Incompatible or broken fp16 VAE corrupts latent decoding or fails channel compatibility."},
    {"name": "lora_weight", "values": [-1.5, 0.0, 0.6, 0.7, 0.8, 1.0, 1.6], "why": "Under-weighted adapters have no effect; over-driven weights (>=1.5) fry high-frequency chroma and outlines."},
    {"name": "distill", "values": [True, False], "why": "Speed-distilled LoRAs run 4-8 steps at CFG 1 but can flatten fine texture compared with undistilled CFG sampling."},
    {"name": "precision", "values": ["fp8", "bf16", "int8_convrot", "fp16"], "why": "Quantized denoisers/encoders reduce VRAM and latency but must preserve perceptual similarity to full precision."},
    {"name": "resolution_mp", "values": [1.0, 1.5], "why": "Sampling above or below native training area alters fine detail density and framing."},
    {"name": "prompt_style", "values": ["sentences", "tags"], "why": "Booru-trained CLIP encoders expect comma-separated tags, whereas Qwen3/LLM encoders expect natural prose."},
    {"name": "style", "values": list(CANONICAL_STYLES), "why": "Settings tuned on one art look can fail on monochrome line art, pixel art, flat vector, or photoreal textures."},
]


def _default_home() -> Path:
    return Path(profiles.runtime_home).resolve()


def _default_art_bin() -> str:
    env_bin = os.environ.get("ARTPIPE_BIN")
    if env_bin:
        return env_bin
    return str(profiles.ROOT / "art")


def _feature_python(home: Path) -> str:
    from comfy_launch import interpreter

    venv_py = interpreter(home / "comfyui")
    if venv_py.is_file():
        return str(venv_py)
    import sys
    return sys.executable


def load_8style_cases(vroot: str | Path | None = None, *, per_style: int = 2) -> list[dict[str, Any]]:
    """Load deterministic, trial-character-free validation cases covering all 8 canonical styles."""
    home = _default_home()
    root = Path(vroot or (home / "data/artpipe/validation")).resolve()
    by_style: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # 1. Objects set: 8 styles x 2 cases with exact generic prompts and clean images
    obj_mf = root / "objects/manifest.json"
    if obj_mf.is_file():
        doc = json.loads(obj_mf.read_text(encoding="utf-8"))
        for c in doc.get("cases", []):
            st = c.get("style")
            img = root / "objects" / c["image"]
            prompt = (c.get("source") or {}).get("prompt")
            if st in CANONICAL_STYLES and img.is_file() and prompt:
                prose_sfx, tag_sfx = STYLE_DESCRIPTORS[st]
                noun_tag = ", ".join(t for t in (c.get("tags") or []) if t != "generated") or "object"
                by_style[st].append({
                    "id": f"objects/{c['id']}",
                    "style": st,
                    "subject": "object",
                    "image": str(img),
                    "sha256": (c.get("source") or {}).get("sha256") or hashlib.sha256(img.read_bytes()).hexdigest()[:16],
                    "width": 1024,
                    "height": 1024,
                    "prompt_sentences": prompt,
                    "prompt_tags": f"masterpiece, best quality, solo, no humans, {noun_tag}, centered, simple grey background, {tag_sfx}",
                })

    # 2. Non-trial characters across 7 styles + pixelchars for pixel_art
    pix_mf = root / "pixelchars/manifest.json"
    if pix_mf.is_file():
        doc = json.loads(pix_mf.read_text(encoding="utf-8"))
        for c in doc.get("cases", []):
            img = root / "pixelchars" / c["image"]
            prompt = (c.get("source") or {}).get("prompt")
            if img.is_file() and prompt:
                by_style["pixel_art"].append({
                    "id": f"pixelchars/{c['id']}",
                    "style": "pixel_art",
                    "subject": "character",
                    "image": str(img),
                    "sha256": hashlib.sha256(img.read_bytes()).hexdigest()[:16],
                    "width": 832,
                    "height": 1216,
                    "prompt_sentences": prompt,
                    "prompt_tags": "masterpiece, best quality, 1person, solo, adventurer, hooded cloak, walking staff, standing, full body, simple grey background, pixel art, retro sprite",
                })

    chars_mf = root / "chars/manifest.json"
    if chars_mf.is_file():
        doc = json.loads(chars_mf.read_text(encoding="utf-8"))
        for c in doc.get("cases", []):
            if c.get("is_trial_character"):
                continue
            st = c.get("style")
            if st not in CANONICAL_STYLES:
                continue
            img = root / "chars" / c["clean_image"]
            if not img.is_file():
                continue
            traits = c.get("traits") or {}
            outfit = str(traits.get("outfit", "adventurer outfit")).replace("_", " ")
            hair = f"{traits.get('hair_colour', '')} {traits.get('hair_style', 'hair')}".replace("_", " ").strip()
            prose_sfx, tag_sfx = STYLE_DESCRIPTORS[st]
            role_word = c["id"].split("_")[-1]
            by_style[st].append({
                "id": f"chars/{c['id']}",
                "style": st,
                "subject": "character",
                "image": str(img),
                "sha256": ((c.get("source") or {}).get("sha256") or hashlib.sha256(img.read_bytes()).hexdigest())[:16],
                "width": 832,
                "height": 1216,
                "prompt_sentences": (
                    f"Full-body front-view character illustration of a {role_word} with {hair} wearing {outfit}, "
                    f"standing upright on a plain neutral grey background, {prose_sfx}."
                ),
                "prompt_tags": (
                    f"masterpiece, best quality, solo, {role_word}, {hair}, {outfit}, standing, full body, "
                    f"front view, simple grey background, {tag_sfx}"
                ),
            })

    # 3. Scenes set as additional variety if needed
    scn_mf = root / "scenes/manifest.json"
    if scn_mf.is_file():
        doc = json.loads(scn_mf.read_text(encoding="utf-8"))
        for c in doc.get("cases", []):
            st = c.get("style")
            img = root / "scenes" / c["image"]
            prompt = (c.get("source") or {}).get("prompt")
            if st in CANONICAL_STYLES and img.is_file() and prompt:
                _, tag_sfx = STYLE_DESCRIPTORS[st]
                noun_tag = ", ".join(t for t in (c.get("tags") or []) if t != "generated") or "scenery"
                by_style[st].append({
                    "id": f"scenes/{c['id']}",
                    "style": st,
                    "subject": "scene",
                    "image": str(img),
                    "sha256": ((c.get("source") or {}).get("sha256") or hashlib.sha256(img.read_bytes()).hexdigest())[:16],
                    "width": 1280,
                    "height": 768,
                    "prompt_sentences": prompt,
                    "prompt_tags": f"masterpiece, best quality, scenery, no humans, {noun_tag}, wide shot, {tag_sfx}",
                })

    selected: list[dict[str, Any]] = []
    for st in CANONICAL_STYLES:
        pool = by_style.get(st, [])
        # Pick diverse subjects (1 object + 1 character/scene when per_style >= 2)
        objs = [x for x in pool if x["subject"] == "object"]
        chars = [x for x in pool if x["subject"] == "character"]
        scns = [x for x in pool if x["subject"] == "scene"]
        ordered = []
        for bucket_i in range(max(len(objs), len(chars), len(scns))):
            if bucket_i < len(chars):
                ordered.append(chars[bucket_i])
            if bucket_i < len(objs):
                ordered.append(objs[bucket_i])
            if bucket_i < len(scns):
                ordered.append(scns[bucket_i])
        selected.extend(ordered[:per_style])
    return selected


def gather_stage1_priors(target: str, *, base_model: str | None = None, home: Path | None = None, offline: bool = False) -> dict[str, Any]:
    """Stage 1 (0 GPU): combine `civitai.priors()`, local profile metadata, and checked-in family distributions."""
    home_dir = Path(home or _default_home()).resolve()
    fetched = model_fetch.fetched_records(home_dir)

    target_kind = "checkpoint"
    family = base_model
    profile_meta: dict[str, Any] = {}
    fetched_rec = fetched.get(target)

    if fetched_rec and fetched_rec.get("type") == "lora":
        target_kind = "lora"
        family = family or fetched_rec.get("base_model") or "klein"
    else:
        try:
            profile_meta = profiles.metadata(target)
            family = profile_meta.get("family")
        except Exception:
            if fetched_rec:
                family = family or fetched_rec.get("base_model") or "sdxl"
                target_kind = fetched_rec.get("type", "checkpoint")

    civ_priors: dict[str, Any] = {}
    if not offline:
        try:
            civ_priors = civitai.priors(target, home=home_dir)
        except Exception as exc:
            civ_priors = {"ok": False, "error": str(exc)}

    fam_priors = profiles.community_priors_for(target, family=family)
    distilled = False
    if target_kind != "lora":
        psamp = profile_meta.get("sampling") or {}
        if "distilled" in psamp:
            distilled = bool(psamp["distilled"])
        elif family in ("klein", "qwenedit", "zimage"):
            distilled = True

    return {
        "target": target,
        "target_kind": target_kind,
        "base_model": base_model or (family if target_kind == "lora" else target),
        "family": family or "sdxl",
        "distilled": distilled,
        "profile_sampling": profile_meta.get("sampling") or {},
        "precision": profile_meta.get("precision") or {},
        "fetched_record": fetched_rec,
        "family_community_priors": fam_priors,
        "civitai_priors": civ_priors,
    }


def _configured_placement(home: Path, explicit_placement: str | None = None) -> str:
    """Read caller's explicit placement flag or `setup.json` placement; never invent an offload."""
    if explicit_placement:
        return str(explicit_placement)
    setup_p = home / "data/artpipe/setup.json"
    if setup_p.is_file():
        try:
            sdoc = json.loads(setup_p.read_text(encoding="utf-8"))
            if isinstance(sdoc.get("placement"), str) and sdoc["placement"].strip():
                return sdoc["placement"].strip()
        except (OSError, ValueError):
            pass
    return "default"


def _plan_host_fingerprint(home: Path) -> dict[str, Any]:
    """The host fingerprint plans compare a tuned profile against (`model_profiles.tuned_profile_host`).

    Never pass ComfyUI stats here: a stats-derived fingerprint differs from the plan's and makes every profile stale."""
    return profiles.configured_host_summary(home)["host_fingerprint"]


def _configured_device(host_doc: dict[str, Any], home: Path) -> dict[str, Any]:
    """Report the host device configured by ComfyUI / `setup.json` without choosing hardware."""
    devs = [d for d in (host_doc.get("devices") or []) if isinstance(d, dict)]
    if devs:
        # Report the first device reported by the active ComfyUI server (index 0 is the server's configured device)
        first = devs[0]
        return {
            "name": str(first.get("name") or "unknown"),
            "type": str(first.get("type") or "unknown"),
            "vram_mib": first.get("vram_mib"),
            "free_mib": first.get("free_mib"),
            "shared_memory": bool(first.get("shared_memory", False)),
        }
    return {
        "name": f"cpu ({host_doc.get('os', 'unknown')}/{host_doc.get('arch', 'unknown')}, {host_doc.get('cpu_threads') or 1}t)",
        "type": "cpu",
        "vram_mib": None,
        "free_mib": None,
        "shared_memory": True,
    }


def _resolve_model_vram(
    model_id: str,
    family: str,
    *,
    home: Path,
    host_doc: dict[str, Any],
    configured_placement: str = "default",
) -> dict[str, Any]:
    """Check whether the caller's configured model+placement fits the configured device, and list factual options."""
    dev = _configured_device(host_doc, home)
    host_vram = dev.get("vram_mib")
    req_vram: int | None = None
    req_ram: int | None = None
    slowdown = 1.0
    placement_options: list[dict[str, Any]] = []

    try:
        vtab = profiles.variants(profiles.locks(), families=[family]).get(model_id) or profiles.variants(profiles.locks()).get(model_id)
    except Exception:
        vtab = None

    stage_vram: int | None = None
    if isinstance(vtab, dict) and isinstance(vtab.get("costs"), list) and vtab["costs"]:
        costs = [r for r in vtab["costs"] if isinstance(r, dict)]
        cfg_row = next((r for r in costs if r.get("method") == configured_placement), None)
        if cfg_row is None:
            cfg_row = next((r for r in costs if r.get("method") == "default"), costs[0])
        if isinstance(cfg_row.get("vram_mib"), (int, float)):
            req_vram = int(round(cfg_row["vram_mib"]))
        if isinstance(cfg_row.get("ram_mib"), (int, float)):
            req_ram = int(round(cfg_row["ram_mib"]))
        if isinstance(cfg_row.get("slowdown"), (int, float)):
            slowdown = float(cfg_row["slowdown"])
        dyn_row = next((r for r in costs if r.get("method") == "dynamic"), None)
        if configured_placement == "default" and dyn_row and isinstance(dyn_row.get("vram_mib"), (int, float)):
            stage_vram = int(round(dyn_row["vram_mib"]))
        for row in costs:
            rv = int(round(row["vram_mib"])) if isinstance(row.get("vram_mib"), (int, float)) else None
            fits_opt = (
                True
                if row.get("method") == "cpu"
                else ((rv <= host_vram) if (rv is not None and isinstance(host_vram, (int, float))) else None)
            )
            placement_options.append({
                "method": row.get("method"),
                "vram_mib": rv,
                "ram_mib": int(round(row["ram_mib"])) if isinstance(row.get("ram_mib"), (int, float)) else None,
                "slowdown": row.get("slowdown"),
                "seconds": row.get("seconds"),
                "measured_on": row.get("measured_on"),
                "fits_configured_device": fits_opt,
            })

    if req_vram is None:
        fetched = model_fetch.fetched_records(home).get(model_id) or {}
        if isinstance(fetched.get("vram_mib"), (int, float)):
            req_vram = int(round(fetched["vram_mib"]))

    host_ram = host_doc.get("ram_mib")
    eff_vram = (
        stage_vram
        if (
            stage_vram is not None
            and configured_placement == "default"
            and req_ram is not None
            and isinstance(host_ram, (int, float))
            and host_ram >= req_ram
        )
        else req_vram
    )

    budget_req: dict[str, Any] = {}
    if eff_vram is not None and eff_vram > 0:
        budget_req["min_vram_mib"] = eff_vram
    if req_ram is not None and req_ram > 0:
        budget_req["min_ram_mib"] = req_ram
    warnings = host_info.budget(host_doc, budget_req) if budget_req else []

    try:
        prof = profiles.load(model_id)
    except Exception:
        prof = None
    evidence = fit_rule.lookup(home, model_id, prof, host_fingerprint=fit_rule.host_fingerprint_id(home),
                               device_name=dev.get("name"), argv=host_doc.get("server_argv")) if prof else None
    decision = fit_rule.decide(eff_vram, host_vram, host_doc.get("ram_available_mib", host_ram),
                               evidence=evidence, device_type=dev.get("type"))
    if dev["type"] == "cpu":
        fits_configured = configured_placement == "cpu"
    else:
        fits_configured = decision["fits"]

    return {
        "fit_source": decision["fit_source"],
        "fit_stop": bool(decision["stop"]) and dev["type"] != "cpu",
        **({"fit_message": decision.get("message") or decision.get("warning")} if decision.get("message") or decision.get("warning") else {}),
        **({"fit_evidence": {k: decision.get(k) for k in ("measured_on", "server_flags_hash", "flags_verified", "peak_vram_mib", "manifest", "date")}}
           if decision["fit_source"] in ("measured_run", "measured_oom") else {}),
        "device": dev,
        "configured_placement": configured_placement,
        "required_vram_mib": req_vram,
        "effective_stage_vram_mib": eff_vram,
        "placement_slowdown": round(slowdown, 3),
        "host_vram_mib": host_vram,
        "fits_configured_device": fits_configured,
        "placement_options": placement_options,
        "budget_warnings": warnings,
    }


def estimate_step_gpu_seconds(
    engine: str,
    model_id: str,
    settings: dict[str, Any],
    *,
    mp: float = 1.0,
    home: Path | None = None,
    host_doc: dict[str, Any] | None = None,
    placement_slowdown: float = 1.0,
) -> tuple[float, str]:
    """Per-image runtime predictor for the configured device, calibrated from prior runs on the same device when available."""
    steps = int(settings.get("steps") or 4)
    distill = settings.get("distill", True)
    mp_scale = max(0.5, float(settings.get("resolution_mp") or mp))
    dev = _configured_device(host_doc, Path(home)) if (isinstance(host_doc, dict) and home is not None) else None

    if home is not None and dev is not None:
        tfile = Path(home) / TUNED / f"{model_id}.json"
        if tfile.is_file():
            try:
                tdoc = json.loads(tfile.read_text(encoding="utf-8"))
                cond_dev = ((tdoc.get("conditions") or {}).get("device"))
                rec_s = ((tdoc.get("ranking") or {}).get("mean_gpu_seconds_per_image"))
                rec_steps = int(((tdoc.get("recommended_settings") or {}).get("steps")) or steps)
                if cond_dev == dev["name"] and isinstance(rec_s, (int, float)) and rec_s > 0 and rec_steps > 0:
                    scaled = float(rec_s) * (steps / rec_steps) * mp_scale
                    return round(max(0.2, scaled), 2), "calibrated_from_configured_device"
            except (OSError, ValueError, TypeError):
                pass

    if engine == "klein":
        is_bf16 = "bf16" in model_id
        is_base = ("base" in model_id) or (float(settings.get("cfg") or 1.0) > 1.05)
        per_step = 0.88 if is_base else (0.72 if is_bf16 else 0.54)
        base_s = (1.4 + per_step * steps) * mp_scale
    elif engine == "qwenedit":
        base_s = ((3.5 + 3.85 * steps) if distill is False else (2.4 + 1.55 * steps)) * mp_scale
    elif engine == "zimage":
        base_s = (0.9 + 0.30 * steps) * mp_scale
    else:
        base_s = (0.8 + 0.17 * steps) * mp_scale

    host_mult = float(placement_slowdown or 1.0)
    if dev is not None:
        if dev["type"] == "cpu":
            host_mult = max(host_mult, 18.0)
        elif dev.get("shared_memory"):
            host_mult *= 2.4
    return round(base_s * host_mult, 2), "architecture_prior_for_configured_device"


def plan_candidates(priors_doc: dict[str, Any], *, home: Path | None = None) -> dict[str, Any]:
    """Stage 2 planner (0 GPU): build 3-6 prior-justified candidate configurations + upfront resource estimate."""
    home_dir = Path(home or _default_home()).resolve()
    target = priors_doc["target"]
    tkind = priors_doc["target_kind"]
    family = priors_doc["family"]
    base_m = priors_doc["base_model"]
    distilled = priors_doc["distilled"]

    fam_cd = ((priors_doc.get("family_community_priors") or {}).get("candidate_defaults") or {})
    civ_p = priors_doc.get("civitai_priors") or {}
    civ_comm = ((civ_p.get("community_settings") or {}).get("value") or {}) if isinstance(civ_p, dict) else {}
    civ_hdr = ((civ_p.get("header_facts") or {}).get("value") or {}) if isinstance(civ_p, dict) else {}

    candidates: list[dict[str, Any]] = []

    if tkind == "lora":
        # Adapter tuning around header/community weight prior + optional CLIP TE loading
        base_engine = profiles.metadata(base_m)["family"]
        base_steps = 4 if base_engine in ("klein", "qwenedit") else (8 if base_engine == "zimage" else 28)
        w_med = ((civ_comm.get("lora_weight") or {}).get("median")) or 0.75
        w_med = round(max(0.4, min(1.1, float(w_med))), 2)
        candidates = [
            {
                "id": "incumbent_w0p75",
                "is_incumbent": True,
                "engine": base_engine,
                "model": base_m,
                "kind": "edit" if base_engine == "qwenedit" else "image",
                "settings": {"steps": base_steps, "lora": target, "lora_weight": 0.75},
                "vars": {"lora_weight": 0.75, "steps": base_steps},
                "why": "Current Artpipe default LoRA strength (0.75, UNet-only).",
            },
            {
                "id": "light_w0p55",
                "is_incumbent": False,
                "engine": base_engine,
                "model": base_m,
                "kind": "edit" if base_engine == "qwenedit" else "image",
                "settings": {"steps": base_steps, "lora": target, "lora_weight": 0.55},
                "vars": {"lora_weight": 0.55, "steps": base_steps},
                "why": "Tests lower adapter weight to prevent style/contrast over-baking on off-distribution styles.",
            },
            {
                "id": f"prior_w{str(w_med).replace('.', 'p')}",
                "is_incumbent": False,
                "engine": base_engine,
                "model": base_m,
                "kind": "edit" if base_engine == "qwenedit" else "image",
                "settings": {"steps": base_steps, "lora": target, "lora_weight": round(min(1.0, w_med + 0.15), 2)},
                "vars": {"lora_weight": round(min(1.0, w_med + 0.15), 2), "steps": base_steps},
                "why": "Tests stronger community/publisher adapter weight near 0.9-1.0.",
            },
        ]
        if civ_hdr.get("has_te_weights") and base_engine != "qwenedit":
            candidates.append({
                "id": "unet_plus_te_clip",
                "is_incumbent": False,
                "engine": base_engine,
                "model": base_m,
                "kind": "image",
                "settings": {"steps": base_steps, "lora": target, "lora_weight": 0.75, "lora_clip_weight": 0.75},
                "vars": {"lora_weight": 0.75, "steps": base_steps},
                "why": "Header shows trained text-encoder tensors; tests LoraLoader (UNet + CLIP) vs LoraLoaderModelOnly.",
            })
    elif family == "klein":
        if distilled:
            t_prec = ((priors_doc.get("precision") or {}).get("denoiser")) or ("bf16" if "bf16" in target else "fp8")
            candidates = [
                {
                    "id": "incumbent_4step",
                    "is_incumbent": True,
                    "engine": "klein",
                    "model": target,
                    "kind": "image",
                    "settings": {"steps": 4, "sampler": "euler", "scheduler": "flux2"},
                    "vars": {"steps": 4, "sampler_scheduler": "euler:flux2", "precision": t_prec, "resolution_mp": 1.0, "prompt_style": "sentences"},
                    "why": "Current published fast 4-step default on the caller-selected Klein model.",
                },
                {
                    "id": "steps_8_flux2",
                    "is_incumbent": False,
                    "engine": "klein",
                    "model": target,
                    "kind": "image",
                    "settings": {"steps": 8, "sampler": "euler", "scheduler": "flux2"},
                    "vars": {"steps": 8, "sampler_scheduler": "euler:flux2", "precision": t_prec, "resolution_mp": 1.0, "prompt_style": "sentences"},
                    "why": "2x step convergence point (Klein 9B Civitai median is 8 steps; tests fine hair/line texture stability).",
                },
                {
                    "id": "civitai_12step_flux2",
                    "is_incumbent": False,
                    "engine": "klein",
                    "model": target,
                    "kind": "image",
                    "settings": {"steps": 12, "sampler": "euler", "scheduler": "flux2"},
                    "vars": {"steps": 12, "sampler_scheduler": "euler:flux2", "precision": t_prec, "resolution_mp": 1.0, "prompt_style": "sentences"},
                    "why": "Civitai Flux.2 Klein 4B reaction-weighted single-pass median (p50=12 steps).",
                },
                {
                    "id": "res_1p5mp_4step",
                    "is_incumbent": False,
                    "engine": "klein",
                    "model": target,
                    "kind": "image",
                    "settings": {"steps": 4, "sampler": "euler", "scheduler": "flux2", "resolution_mp": 1.5},
                    "vars": {"steps": 4, "sampler_scheduler": "euler:flux2", "precision": t_prec, "resolution_mp": 1.5, "prompt_style": "sentences"},
                    "why": "Tests 1.5 MP sampling grid for fine strand and line-art detail fidelity.",
                },
            ]
        else:
            # Undistilled klein-base-4b or custom Klein variant
            candidates = [
                {
                    "id": "incumbent_28step_cfg4",
                    "is_incumbent": True,
                    "engine": "klein",
                    "model": target,
                    "kind": "image",
                    "settings": {"steps": 28, "cfg": 4.0, "sampler": "euler", "scheduler": "flux2", "negative": "blurry, low quality, deformed"},
                    "vars": {"steps": 28, "cfg": 4.0, "sampler_scheduler": "euler:flux2", "distill": False, "prompt_style": "sentences"},
                    "why": "Profile baseline (28 steps, CFG 4.0, euler:flux2).",
                },
                {
                    "id": "civitai_30step_cfg5",
                    "is_incumbent": False,
                    "engine": "klein",
                    "model": target,
                    "kind": "image",
                    "settings": {"steps": 30, "cfg": 5.0, "sampler": "euler", "scheduler": "flux2", "negative": "blurry, low quality, deformed"},
                    "vars": {"steps": 30, "cfg": 5.0, "sampler_scheduler": "euler:flux2", "distill": False, "prompt_style": "sentences"},
                    "why": "Civitai Klein 4B Base reaction-weighted single-pass median (30 steps, CFG 5.0).",
                },
                {
                    "id": "fast_20step_cfg4",
                    "is_incumbent": False,
                    "engine": "klein",
                    "model": target,
                    "kind": "image",
                    "settings": {"steps": 20, "cfg": 4.0, "sampler": "euler", "scheduler": "flux2", "negative": "blurry, low quality, deformed"},
                    "vars": {"steps": 20, "cfg": 4.0, "sampler_scheduler": "euler:flux2", "distill": False, "prompt_style": "sentences"},
                    "why": "Tests 28% step reduction on undistilled Klein Base for speed-vs-convergence tradeoff.",
                },
            ]
    elif family == "qwenedit":
        candidates = [
            {
                "id": "incumbent_4step",
                "is_incumbent": True,
                "engine": "qwenedit",
                "model": target,
                "kind": "edit",
                "settings": {"steps": 4, "distill": True, "sampler": "euler", "scheduler": "simple"},
                "vars": {"steps": 4, "distill": True, "sampler_scheduler": "euler:simple", "precision": "int8_convrot", "prompt_style": "sentences"},
                "why": "Current fast 4-step speed-LoRA default at CFG 1.0 on the caller-selected Qwen-Edit profile.",
            },
            {
                "id": "civitai_6step_distilled",
                "is_incumbent": False,
                "engine": "qwenedit",
                "model": target,
                "kind": "edit",
                "settings": {"steps": 6, "distill": True, "sampler": "euler", "scheduler": "simple"},
                "vars": {"steps": 6, "distill": True, "sampler_scheduler": "euler:simple", "precision": "int8_convrot", "prompt_style": "sentences"},
                "why": "Civitai Qwen-Edit reaction-weighted single-pass median (p50=6 steps, euler:simple).",
            },
            {
                "id": "steps_8_distilled",
                "is_incumbent": False,
                "engine": "qwenedit",
                "model": target,
                "kind": "edit",
                "settings": {"steps": 8, "distill": True, "sampler": "euler", "scheduler": "simple"},
                "vars": {"steps": 8, "distill": True, "sampler_scheduler": "euler:simple", "precision": "int8_convrot", "prompt_style": "sentences"},
                "why": "Tests 8-step convergence on the caller-selected Qwen-Edit profile.",
            },
            {
                "id": "undistilled_24step_cfg4",
                "is_incumbent": False,
                "engine": "qwenedit",
                "model": target,
                "kind": "edit",
                "settings": {"steps": 24, "cfg": 4.0, "distill": False, "sampler": "euler", "scheduler": "simple", "negative": "lowres, blurry, deformed, bad quality"},
                "vars": {"steps": 24, "cfg": 4.0, "distill": False, "sampler_scheduler": "euler:simple", "precision": "int8_convrot", "prompt_style": "sentences"},
                "why": "Undistilled base Qwen-Edit (distill:false, true CFG 4.0, Civitai p75=25 steps) testing distillation drift.",
            },
        ]
    elif family == "zimage":
        candidates = [
            {
                "id": "incumbent_8step_res_multistep",
                "is_incumbent": True,
                "engine": "zimage",
                "model": target,
                "kind": "image",
                "settings": {"steps": 8, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple"},
                "vars": {"steps": 8, "cfg": 1.0, "sampler_scheduler": "res_multistep:simple", "precision": "int8_convrot", "prompt_style": "sentences"},
                "why": "Current published Z-Image Turbo 8-step res_multistep:simple default.",
            },
            {
                "id": "fast_5step_res_multistep",
                "is_incumbent": False,
                "engine": "zimage",
                "model": target,
                "kind": "image",
                "settings": {"steps": 5, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple"},
                "vars": {"steps": 5, "cfg": 1.0, "sampler_scheduler": "res_multistep:simple", "precision": "int8_convrot", "prompt_style": "sentences"},
                "why": "Tests 37.5% faster 5-step AuraFlow schedule for Pareto speed win.",
            },
            {
                "id": "civitai_9step_euler_normal",
                "is_incumbent": False,
                "engine": "zimage",
                "model": target,
                "kind": "image",
                "settings": {"steps": 9, "cfg": 1.0, "sampler": "euler", "scheduler": "normal"},
                "vars": {"steps": 9, "cfg": 1.0, "sampler_scheduler": "euler:normal", "precision": "int8_convrot", "prompt_style": "sentences"},
                "why": "Civitai Z-Image Turbo reaction-weighted mode (9 steps, euler:normal).",
            },
            {
                "id": "converged_12step_res_multistep",
                "is_incumbent": False,
                "engine": "zimage",
                "model": target,
                "kind": "image",
                "settings": {"steps": 12, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple"},
                "vars": {"steps": 12, "cfg": 1.0, "sampler_scheduler": "res_multistep:simple", "precision": "int8_convrot", "prompt_style": "sentences"},
                "why": "1.5x step count checking upper-bound detail convergence.",
            },
        ]
    else:
        # SDXL / Animagine / Illustrious / NoobAI / Anima
        dom_pstyle = fam_cd.get("dominant_prompt_style") or ("tags" if target != "sdxl" else "sentences")
        comm_samp = fam_cd.get("top_sampler") or "euler_ancestral"
        comm_sched = fam_cd.get("top_scheduler") or "normal"
        comm_steps = int(fam_cd.get("steps_median") or 28)
        comm_cfg = float(fam_cd.get("cfg_median") or 5.0)
        neg_default = "lowres, worst quality, bad quality, bad anatomy, bad hands, blurry, text, watermark"
        is_vpred = bool(civ_hdr.get("v_pred"))

        candidates = [
            {
                "id": "incumbent_28step_cfg6_cs1",
                "is_incumbent": True,
                "engine": family,
                "model": target,
                "kind": "image",
                "settings": {"steps": 28, "cfg": 6.0, "sampler": "dpmpp_2m", "scheduler": "karras", "negative": neg_default},
                "vars": {"steps": 28, "cfg": 6.0, "sampler_scheduler": "dpmpp_2m:karras", "clip_skip": 1, "prediction": "eps", "prompt_style": dom_pstyle},
                "why": "Current untuned Artpipe SDXL default (28 steps, CFG 6.0, dpmpp_2m:karras, clip_skip=1).",
            },
            {
                "id": "clip_skip2_dpmpp2m",
                "is_incumbent": False,
                "engine": family,
                "model": target,
                "kind": "image",
                "settings": {"steps": 28, "cfg": 5.5, "sampler": "dpmpp_2m", "scheduler": "karras", "clip_skip": 2, "negative": neg_default},
                "vars": {"steps": 28, "cfg": 5.5, "sampler_scheduler": "dpmpp_2m:karras", "clip_skip": 2, "prediction": "eps", "prompt_style": dom_pstyle},
                "why": "Isolates clip_skip=2 (99% of Civitai SDXL/anime renders) at slightly softer CFG 5.5.",
            },
            {
                "id": f"civitai_{comm_steps}step_cfg{str(comm_cfg).replace('.', 'p')}_{comm_samp}",
                "is_incumbent": False,
                "engine": family,
                "model": target,
                "kind": "image",
                "settings": {
                    "steps": comm_steps,
                    "cfg": comm_cfg,
                    "sampler": comm_samp,
                    "scheduler": comm_sched,
                    "clip_skip": 2,
                    "negative": neg_default,
                    **({"prediction": "v_prediction", "zsnr": True} if is_vpred else {}),
                },
                "vars": {
                    "steps": comm_steps,
                    "cfg": comm_cfg,
                    "sampler_scheduler": f"{comm_samp}:{comm_sched}",
                    "clip_skip": 2,
                    "prediction": "v_prediction" if is_vpred else "eps",
                    "prompt_style": "tags",
                },
                "why": f"Civitai reaction-weighted single-pass prior ({comm_steps} steps, CFG {comm_cfg}, {comm_samp}:{comm_sched}, clip_skip=2, tags).",
            },
            {
                "id": "fast_20step_cfg5_cs2",
                "is_incumbent": False,
                "engine": family,
                "model": target,
                "kind": "image",
                "settings": {"steps": 20, "cfg": 5.0, "sampler": comm_samp, "scheduler": comm_sched, "clip_skip": 2, "negative": neg_default},
                "vars": {"steps": 20, "cfg": 5.0, "sampler_scheduler": f"{comm_samp}:{comm_sched}", "clip_skip": 2, "prediction": "eps", "prompt_style": "tags"},
                "why": "Tests 28% fewer steps (p25=20-22) for Pareto speed efficiency.",
            },
            {
                "id": "sentences_vs_tags_cs2",
                "is_incumbent": False,
                "engine": family,
                "model": target,
                "kind": "image",
                "settings": {"steps": comm_steps, "cfg": comm_cfg, "sampler": comm_samp, "scheduler": comm_sched, "clip_skip": 2, "negative": neg_default},
                "vars": {"steps": comm_steps, "cfg": comm_cfg, "sampler_scheduler": f"{comm_samp}:{comm_sched}", "clip_skip": 2, "prediction": "eps", "prompt_style": "sentences" if dom_pstyle == "tags" else "tags"},
                "why": "Directly tests natural-language sentence prompts vs Danbooru tag lists across all 8 styles.",
            },
        ]

    # Compute honest upfront runtime and VRAM estimate relative to the detected host (./art host)
    # Rung 1: all candidates x 8 styles x 1 seed; Rung 2: top 2 + incumbent (3 extra seeds x 8 styles = 24 cells each, max 3 configs = 72 cells)
    h_doc = _probe_host(home_dir)
    cfg_placement = _configured_placement(home_dir)
    vram_by_model = {
        c["model"]: _resolve_model_vram(
            c["model"],
            c["engine"],
            home=home_dir,
            host_doc=h_doc,
            configured_placement=cfg_placement,
        )
        for c in candidates
    }
    primary_vram_info = vram_by_model.get(base_m) or next(iter(vram_by_model.values()))
    detected_dev = primary_vram_info["device"]

    # List sibling variants/precisions as facts only (never auto-selected; caller compares via --compare)
    variant_options: list[dict[str, Any]] = []
    try:
        vtab_all = profiles.variants(profiles.locks(), families=[family])
        for vid, vinfo in sorted(vtab_all.items()):
            if vid == target or not vinfo.get("installed"):
                continue
            vv = _resolve_model_vram(vid, family, home=home_dir, host_doc=h_doc, configured_placement=cfg_placement)
            variant_options.append({
                "model": vid,
                "precision": vinfo.get("precision"),
                "required_vram_mib": vv["required_vram_mib"],
                "fits_configured_device": vv["fits_configured_device"],
                "compare_command": f"./art tune --compare {target} {vid} --plan-only",
            })
    except Exception:
        pass

    distinct_models = {(c["engine"], c["model"], c["settings"].get("distill", True)) for c in candidates}
    load_overhead_s = 4.5 * len(distinct_models)
    per_cand_est = [
        estimate_step_gpu_seconds(
            c["engine"],
            c["model"],
            c["settings"],
            home=home_dir,
            host_doc=h_doc,
            placement_slowdown=vram_by_model[c["model"]]["placement_slowdown"],
        )
        for c in candidates
    ]
    cand_secs = [x[0] for x in per_cand_est]
    for c, secs in zip(candidates, cand_secs):
        c["est_seconds"] = round(float(secs), 2)
    timing_sources = sorted({x[1] for x in per_cand_est})
    rung1_s = sum(8 * s for s in cand_secs)
    inc_idx = next((i for i, c in enumerate(candidates) if c.get("is_incumbent")), 0)
    inc_s = cand_secs[inc_idx] if cand_secs else 5.0
    other_secs = [s for i, s in enumerate(cand_secs) if i != inc_idx]
    med_other_s = statistics.median(other_secs) if other_secs else inc_s
    rung2_cands_n = min(3, len(candidates))
    expected_rung2_per_seed_s = inc_s + max(0, rung2_cands_n - 1) * med_other_s
    rung2_s = 24 * expected_rung2_per_seed_s
    total_pred_s = round(load_overhead_s + rung1_s + rung2_s, 1)

    max_req_vram = max(
        (v["required_vram_mib"] for v in vram_by_model.values() if isinstance(v.get("required_vram_mib"), int)),
        default=None,
    )
    all_warnings = sorted({w for v in vram_by_model.values() for w in v.get("budget_warnings", [])})
    fits_all = (False if any(v["fits_configured_device"] is False for v in vram_by_model.values())
                else True if all(v["fits_configured_device"] is True for v in vram_by_model.values()) else None)

    return {
        "target": target,
        "family": family,
        "target_kind": tkind,
        "candidates": candidates,
        "variant_options": variant_options,
        "variables": TUNE_VARIABLES,
        "cost_estimate": {
            "device": detected_dev,
            "configured_placement": cfg_placement,
            "timing_source": timing_sources[0] if len(timing_sources) == 1 else "+".join(timing_sources),
            "rung1_renders": 8 * len(candidates),
            "rung2_max_extra_renders": min(3, len(candidates)) * 24,
            "distinct_model_loads": len(distinct_models),
            "predicted_gpu_seconds": total_pred_s,
            "predicted_gpu_minutes": round(total_pred_s / 60.0, 2),
            "required_vram_mib": max_req_vram,
            "host_vram_mib": primary_vram_info["host_vram_mib"],
            "fits_configured_device": primary_vram_info["fits_configured_device"] if len(vram_by_model) == 1 else fits_all,
            "fit_stop": any(v.get("fit_stop") for v in vram_by_model.values()),
            "fit": {m: {k: v.get(k) for k in ("fit_source", "fits_configured_device", "fit_message", "fit_evidence") if v.get(k) is not None}
                    for m, v in vram_by_model.items()},
            "placement_options": primary_vram_info["placement_options"],
            "budget_warnings": all_warnings,
            "downloads_mb": 0,
        },
    }


def _staging_root() -> Path:
    d = profiles.ROOT / "output/tuning/_staging"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _stage_input_image(src_path: str | Path, sha_tag: str) -> str:
    """Ensure edit input images reside under `profiles.ROOT` as required by `paths.Store.local`."""
    src = Path(src_path).resolve()
    if src.is_relative_to(profiles.ROOT):
        return src.relative_to(profiles.ROOT).as_posix()
    dest_dir = _staging_root() / "inputs"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{sha_tag}_{src.name}"
    if not dest.is_file():
        shutil.copyfile(src, dest)
    return dest.relative_to(profiles.ROOT).as_posix()


LEASE_MAX_STEPS = 60
LEASE_MAX_SECONDS = 40 * 60


def lease_chunks(steps: list[dict[str, Any]], seconds_per_step: float | None = None) -> list[list[dict[str, Any]]]:
    """Split one model group into lease-sized chunks: at most 60 renders or about 40 minutes each."""
    per = max(1.0, float(seconds_per_step or 15.0))
    size = max(1, min(LEASE_MAX_STEPS, int(LEASE_MAX_SECONDS // per)))
    return [steps[i:i + size] for i in range(0, len(steps), size)]


def _seconds_hint(cand: dict[str, Any]) -> float | None:
    """Measured or estimated seconds per render for lease sizing; None means the default."""
    for key in ("seconds_per_image", "est_seconds"):
        v = cand.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return float(v)
    return None


def run_art_job_leased(
    abin: str,
    rel_job: str,
    *,
    model_id: str,
    priority: int = 1,
    task: str | None = None,
) -> subprocess.CompletedProcess:
    """Run a grouped benchmark in the child so each case can yield its lease."""
    env = dict(os.environ, ARTPIPE_BENCH_GROUP="1")
    command = cli_command("run", rel_job, "--priority", priority, executable=abin, root=profiles.ROOT)
    return subprocess.run(command, cwd=str(profiles.ROOT), capture_output=True, encoding="utf-8", check=False, env=env)


def _stage_job_file(job_doc: dict[str, Any], name: str, audit_copy: Path | None = None) -> str:
    """Write runnable job JSON under `profiles.ROOT/output/tuning/_staging/jobs` and return relative path."""
    text = json.dumps(job_doc, indent=2, ensure_ascii=False) + "\n"
    if audit_copy is not None:
        audit_copy.parent.mkdir(parents=True, exist_ok=True)
        audit_copy.write_text(text, encoding="utf-8")
    jobs_dir = _staging_root() / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    jpath = jobs_dir / name
    jpath.write_text(text, encoding="utf-8")
    return jpath.relative_to(profiles.ROOT).as_posix()


JOB_FIELDS = ("offload", "variant", "weight_dtype")


def apply_job_fields(candidates: list[dict[str, Any]], job_fields: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Stamp the caller's own job fields (placement and variant) onto every candidate's render settings.

    These are the same step fields `./art run` accepts; the tuner never chooses them, it passes them
    through, and they become part of each cell's cache key and the recorded conditions.
    """
    if not job_fields:
        return candidates
    bad = sorted(set(job_fields) - set(JOB_FIELDS))
    if bad:
        raise ValueError(f"--fields accepts only {list(JOB_FIELDS)}; got {bad}")
    for c in candidates:
        c["settings"] = {**c.get("settings", {}), **job_fields}
    return candidates


REFS_SUPPORT = ("klein", "sdxl")
REFS_PROMPT = "A new image of the same subject in the same art style as the reference image."


def cases_from_refs(refs: list[str | Path], prompt: str | None = None, *, max_refs: int = 12) -> list[dict[str, Any]]:
    """One tuning case per caller reference image: the render is conditioned on it and scored by likeness to it."""
    from PIL import Image

    cases: list[dict[str, Any]] = []
    for r in refs[:max_refs]:
        p = Path(r).resolve()
        if not p.is_file():
            raise ValueError(f"--refs image not found: {r}")
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        with Image.open(p) as im:
            w0, h0 = im.size
        k = math.sqrt(1024 * 1024 / float(w0 * h0))
        w, h = (max(256, min(1536, int(round(w0 * k / 16.0) * 16))), max(256, min(1536, int(round(h0 * k / 16.0) * 16))))
        text = prompt or REFS_PROMPT
        cases.append({
            "id": f"refs/{sha[:10]}", "style": "refs", "subject": "refs", "image": str(p), "sha256": sha[:16],
            "width": w, "height": h, "prompt_sentences": text, "prompt_tags": text, "conditioning": "references",
        })
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("--refs images must be distinct")
    return cases


def likeness_control(rows: list[dict[str, Any]], cases: list[dict[str, Any]], home: Path) -> dict[str, Any]:
    """Check that the likeness score separates a render's own reference from the other references."""
    by_case = {c["id"]: c for c in cases}
    ok_rows = [r for r in rows if r.get("image_path") and Path(r["image_path"]).is_file() and r["case"] in by_case]
    if len(cases) < 2 or not ok_rows:
        return {"measured": False, "reason": "needs at least 2 references and 1 rendered cell"}
    paths = [Path(c["image"]) for c in cases] + [Path(r["image_path"]) for r in ok_rows]
    uniq = list(dict.fromkeys(paths))
    feats = dict(zip(map(str, uniq), _extract_features_subprocess(uniq, home)))
    own, other, wins = [], [], 0
    for r in ok_rows:
        f = feats[r["image_path"]]
        sims = {c["id"]: tune_metrics.dinov3_cosine(f, feats[c["image"]]) for c in cases}
        mine = sims[r["case"]]
        rest = [v for k, v in sims.items() if k != r["case"]]
        own.append(mine)
        other.extend(rest)
        wins += mine > max(rest)
    out = {"measured": True, "cells": len(ok_rows), "own_ref_cosine_mean": round(float(statistics.mean(own)), 4),
           "other_ref_cosine_mean": round(float(statistics.mean(other)), 4),
           "own_beats_every_other": round(wins / len(ok_rows), 4)}
    emb = _extract_siglip_subprocess(uniq, home)
    if emb is not None:  # SigLIP match measure (round 6): reported next to the DINOv3 score the pass limit still uses
        unit = dict(zip(map(str, uniq), tune_metrics.siglip_unit(emb)))
        s_own, s_other, s_wins, s_pass = [], [], 0, 0
        for r in ok_rows:
            sims = {c["id"]: float(unit[r["image_path"]] @ unit[c["image"]]) for c in cases}
            mine = sims[r["case"]]
            rest = [v for k, v in sims.items() if k != r["case"]]
            s_own.append(mine)
            s_other.extend(rest)
            s_wins += mine > max(rest)
            s_pass += mine >= tune_metrics.siglip_constants()["match_min_cosine"]
        out["siglip"] = {"own_ref_cosine_mean": round(float(statistics.mean(s_own)), 4), "other_ref_cosine_mean": round(float(statistics.mean(s_other)), 4),
                         "own_beats_every_other": round(s_wins / len(ok_rows), 4), "match_pass_share": round(s_pass / len(ok_rows), 4),
                         "match_min_cosine": tune_metrics.siglip_constants()["match_min_cosine"],
                         "advisory": True, "scope": tune_metrics.SIGLIP_SCOPE}
    else:
        out["siglip"] = {"measured": False, "reason": "SigLIP so400m weights are not installed",
                         "install": "./art install --component siglip-so400m"}
    return out


def _cell_score(health: dict[str, Any], d_cos: float, d_lp: float, ok_d: float, *, is_edit: bool,
                refs_case: bool) -> tuple[list[dict[str, Any]], bool, float]:
    """Checks, pass and quality score for one rendered cell.

    With `--refs`, the likeness measure picked the right reference for 74% of renders, below the 90% bar.
    Its checks are recorded as advisory and never enter pass or the
    quality score that decides promotion. Against the validated 8-style references they decide as before."""
    cos_lim = 0.62 if is_edit else 0.42
    ok_lim = 0.18 if is_edit else 0.34
    flags = {"advisory": True} if refs_case else {}
    checks = [
        *health["checks"],
        {"name": "dinov3_ref_cosine", "value": d_cos, "op": ">=", "limit": cos_lim, "unit": "cosine", "pass": d_cos >= cos_lim, **flags},
        {"name": "ms_oklab_dist", "value": ok_d, "op": "<=", "limit": ok_lim, "unit": "oklab", "pass": ok_d <= ok_lim, **flags},
    ]
    passed = all(c["pass"] for c in checks if not c.get("advisory"))
    q_score = round(health["health_score"], 5) if refs_case else round(
        0.45 * health["health_score"]
        + 0.35 * max(0.0, min(1.0, d_cos))
        + 0.20 * max(0.0, min(1.0, 1.0 - d_lp)),
        5,
    )
    if not passed:
        q_score = round(q_score * 0.55, 5)
    return checks, passed, q_score


def _build_step_for_cell(
    cand: dict[str, Any],
    case: dict[str, Any],
    seed: int,
    step_id: str,
    *,
    stage_inputs: bool = False,
) -> dict[str, Any]:
    s = deepcopy(cand["settings"])
    mp = float(s.pop("resolution_mp", 1.0))
    scale = math.sqrt(mp)
    w = max(64, int(round((case["width"] * scale) / 16.0) * 16))
    h = max(64, int(round((case["height"] * scale) / 16.0) * 16))

    pstyle = (cand.get("vars") or {}).get("prompt_style", "sentences")
    matching = case.get("conditioning") == "references"
    if cand["kind"] == "edit":
        prompt = case["prompt_sentences"] if matching else (
            "Keep the exact subject, pose, layout, proportions and art style intact while gently refining "
            "surface lighting clarity on the plain background."
        )
        inp = _stage_input_image(case["image"], case["sha256"]) if stage_inputs else str(Path(case["image"]).name)
        step = {
            "id": step_id,
            "kind": "edit",
            "engine": cand["engine"],
            "model": cand["model"],
            "input": inp,
            "prompt": prompt,
            "width": w,
            "height": h,
            "seed": int(seed),
            **({"use_tuned_profile": False} if stage_inputs else {}),
            **s,
        }
    else:
        prompt = case["prompt_tags"] if pstyle == "tags" else case["prompt_sentences"]
        step = {
            "id": step_id,
            "kind": "image",
            "engine": cand["engine"],
            "model": cand["model"],
            "prompt": prompt,
            "width": w,
            "height": h,
            "seed": int(seed),
            **({"use_tuned_profile": False} if stage_inputs else {}),
            **s,
        }
        if matching:
            step["references"] = [_stage_input_image(case["image"], case["sha256"]) if stage_inputs else str(Path(case["image"]).name)]
    return step


def _cell_cache_key(cand: dict[str, Any], case: dict[str, Any], seed: int) -> str:
    step_preview = _build_step_for_cell(cand, case, seed, "cell")
    step_preview.pop("id", None)
    blob = json.dumps([step_preview, case["sha256"]], sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def _extract_siglip_subprocess(paths_list: list[Path], home: Path):
    """SigLIP so400m raw image embeddings (rows follow `paths_list`), or None when the weights are absent."""
    if not paths_list or tune_metrics.siglip_model_dir(home) is None:
        return None
    py = _feature_python(home)
    tmp_in = home / "data/artpipe/tmp" / f"siglip_in_{os.getpid()}_{time.time_ns()}.json"
    tmp_out = tmp_in.with_suffix(".npy")
    tmp_in.parent.mkdir(parents=True, exist_ok=True)
    tmp_in.write_text(json.dumps([str(p) for p in paths_list]), encoding="utf-8")
    code = (
        "import json, sys, numpy as np\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(profiles.ROOT / 'tools/artpipe')!r})\n"
        "import tune_metrics\n"
        "paths = json.loads(Path(sys.argv[1]).read_text())\n"
        f"np.save(sys.argv[2], tune_metrics.extract_siglip_embeddings(paths, home=Path({str(home)!r}), device_pref='auto'))\n"
    )
    try:
        subprocess.run([py, "-c", code, str(tmp_in), str(tmp_out)], check=True, capture_output=True, text=True)
        import numpy as np
        return np.load(tmp_out)
    finally:
        tmp_in.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)


def _extract_features_subprocess(paths_list: list[Path], home: Path) -> list[dict[str, Any]]:
    """Run DINOv3 ViT-L/16 feature extraction using `comfyui/.venv` CUDA torch when available (<1s for 64 imgs)."""
    if not paths_list:
        return []
    py = _feature_python(home)
    tmp_in = home / "data/artpipe/tmp" / f"dino_in_{os.getpid()}_{time.time_ns()}.json"
    tmp_out = tmp_in.with_suffix(".npz")
    tmp_in.parent.mkdir(parents=True, exist_ok=True)
    tmp_in.write_text(json.dumps([str(p) for p in paths_list]), encoding="utf-8")
    code = (
        "import json, sys, numpy as np\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(profiles.ROOT / 'tools/artpipe')!r})\n"
        "import tune_metrics\n"
        "paths = json.loads(Path(sys.argv[1]).read_text())\n"
        f"feats = tune_metrics.extract_dinov3_features(paths, home=Path({str(home)!r}), device_pref='auto', batch_size=16)\n"
        "cls = np.stack([f['cls'] for f in feats], axis=0)\n"
        "patches = np.stack([f['patches'] for f in feats], axis=0)\n"
        "np.savez(sys.argv[2], cls=cls, patches=patches)\n"
    )
    try:
        subprocess.run([py, "-c", code, str(tmp_in), str(tmp_out)], check=True, capture_output=True, text=True)
        import numpy as np
        with np.load(tmp_out) as data:
            cls_arr = data["cls"]
            pat_arr = data["patches"]
        return [{"cls": cls_arr[i], "patches": pat_arr[i]} for i in range(cls_arr.shape[0])]
    finally:
        tmp_in.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)


def execute_cells_grouped(
    cells: list[tuple[dict[str, Any], dict[str, Any], int]],
    *,
    out_dir: Path,
    home: Path,
    art_bin: str,
    priority: int = 1,
    task: str | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Execute `(candidate, case, seed)` cells grouped by model profile with caching and 0 mid-group swaps.

    `task` names a block whose own checks (`tune_tasks`) are added to every rendered or cached cell, on CPU.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "cell_cache.jsonl"
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                cache[row["cache_key"]] = row
            except ValueError:
                continue

    todo_by_group: dict[tuple[str, str, bool], list[tuple[str, dict[str, Any], dict[str, Any], int]]] = defaultdict(list)
    completed: list[dict[str, Any]] = []

    for cand, case, seed in cells:
        ckey = _cell_cache_key(cand, case, seed)
        if ckey in cache and Path(cache[ckey].get("image_path", "")).is_file():
            completed.append({
                **cache[ckey],
                "candidate_id": cand["id"],
                "vars": cand.get("vars", {}),
                "cached": True,
            })
        else:
            gkey = (cand["engine"], cand["model"], bool(cand["settings"].get("distill", True)))
            todo_by_group[gkey].append((ckey, cand, case, seed))

    actual_gpu_s = 0.0
    new_rendered: list[tuple[str, dict[str, Any], dict[str, Any], int, Path, float]] = []
    failed_rows: list[dict[str, Any]] = []

    # One broker lease per model-group chunk (<=100 renders or ~40 min); other workers get the GPU between chunks.
    chunked_groups = [
        (gkey, chunk)
        for gkey, items in todo_by_group.items()
        for chunk in lease_chunks(items, _seconds_hint(items[0][1]) if items else None)
    ]
    for g_idx, (gkey, group_items) in enumerate(chunked_groups):
        steps = []
        id_to_item = {}
        for i_idx, (ckey, cand, case, seed) in enumerate(group_items):
            sid = f"g{g_idx}_{i_idx:03d}_{ckey[:8]}"
            steps.append(_build_step_for_cell(cand, case, seed, sid, stage_inputs=True))
            id_to_item[sid] = (ckey, cand, case, seed)

        jname = f"job_group_{os.getpid()}_{g_idx}_{gkey[1].replace('/', '_')}.json"
        audit_job = out_dir / f"job_group_{g_idx}_{gkey[1].replace('/', '_')}.json"
        rel_job = _stage_job_file({"steps": steps}, jname, audit_copy=audit_job)

        t0 = time.perf_counter()
        proc = run_art_job_leased(
            art_bin, rel_job, model_id=gkey[1], priority=priority,
            task=f"tune:{gkey[1]}:{g_idx}",
        )
        wall_s = time.perf_counter() - t0
        run_res = {}
        if proc.stdout.strip():
            for line in reversed(proc.stdout.strip().splitlines()):
                if line.lstrip().startswith("{"):
                    try:
                        run_res = json.loads(line)
                        break
                    except ValueError:
                        pass

        if proc.returncode != 0 or not run_res.get("ok"):
            # Isolate any failing candidate (e.g. planted incompatible VAE) without losing healthy candidates in the group
            distinct_cands = {item[1]["id"] for item in group_items}
            if len(distinct_cands) > 1:
                for cand_id in sorted(distinct_cands):
                    sub_cells = [(it[1], it[2], it[3]) for it in group_items if it[1]["id"] == cand_id]
                    sub_rows, sub_s = execute_cells_grouped(
                        sub_cells, out_dir=out_dir, home=home, art_bin=art_bin, priority=priority
                    )
                    completed.extend(sub_rows)
                    actual_gpu_s += sub_s
                continue
            actual_gpu_s += wall_s
            err_msg = (run_res.get("error") or proc.stderr.strip() or proc.stdout.strip() or "run_failed")[-300:]
            for ckey, cand, case, seed in group_items:
                failed_rows.append({
                    "cache_key": ckey,
                    "candidate_id": cand["id"],
                    "case": case["id"],
                    "style": case["style"],
                    "subject": case["subject"],
                    "seed": seed,
                    "vars": cand.get("vars", {}),
                    "pass": False,
                    "quality_score": 0.0,
                    "gpu_seconds": round(wall_s / max(1, len(group_items)), 3),
                    "error": err_msg,
                    "checks": [],
                })
            continue

        manifest_rel = run_res.get("manifest") or ""
        run_dir = (home / manifest_rel).parent
        mdoc = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        raw_msteps = mdoc.get("steps") or []
        msteps_by_id = (
            {st["id"]: st for st in raw_msteps if isinstance(st, dict) and "id" in st}
            if isinstance(raw_msteps, list)
            else (raw_msteps if isinstance(raw_msteps, dict) else {})
        )
        group_gpu_s = 0.0
        for sid, (ckey, cand, case, seed) in id_to_item.items():
            st_info = msteps_by_id.get(sid) or {}
            graphs_l = st_info.get("graphs") or []
            g_secs = [float(g["seconds"]) for g in graphs_l if isinstance(g, dict) and isinstance(g.get("seconds"), (int, float))]
            st_sec = (
                sum(g_secs)
                if g_secs
                else float(((st_info.get("timing") or {}).get("seconds")) or st_info.get("seconds") or (wall_s / max(1, len(id_to_item))))
            )
            group_gpu_s += st_sec
            sdir = run_dir / sid
            img_p = None
            for leaf in ("pass-01.png", "image.png", "edited.png", "render.png"):
                if (sdir / leaf).is_file():
                    img_p = sdir / leaf
                    break
            if img_p is None and sdir.is_dir():
                pngs = sorted(sdir.glob("*.png"))
                img_p = pngs[0] if pngs else None
            if img_p is not None:
                new_rendered.append((ckey, cand, case, seed, img_p, st_sec))
            else:
                failed_rows.append({
                    "cache_key": ckey,
                    "candidate_id": cand["id"],
                    "case": case["id"],
                    "style": case["style"],
                    "subject": case["subject"],
                    "seed": seed,
                    "vars": cand.get("vars", {}),
                    "pass": False,
                    "quality_score": 0.0,
                    "gpu_seconds": round(st_sec, 3),
                    "error": "missing_output_png",
                    "checks": [],
                })
        actual_gpu_s += group_gpu_s if group_gpu_s > 0 else wall_s

    # Batch-score all newly rendered images with DINOv3 + Oklab + RenderHealth
    if new_rendered:
        unique_paths: list[Path] = []
        seen_p: set[str] = set()
        for _, _, case, _, img_p, _ in new_rendered:
            for p in (Path(case["image"]), img_p):
                ps = str(p)
                if ps not in seen_p:
                    seen_p.add(ps)
                    unique_paths.append(p)
        feats = _extract_features_subprocess(unique_paths, home)
        feat_map = {str(p): f for p, f in zip(unique_paths, feats)}

        with cache_path.open("a", encoding="utf-8") as cf:
            for ckey, cand, case, seed, img_p, st_sec in new_rendered:
                is_edit = cand["kind"] == "edit"
                ref_p = Path(case["image"])
                health = tune_metrics.measure_render_health(img_p)
                f_cand = feat_map[str(img_p)]
                f_ref = feat_map[str(ref_p)]
                d_cos = tune_metrics.dinov3_cosine(f_cand, f_ref)
                d_lp = tune_metrics.dinov3_lpips(f_cand, f_ref)
                ok_d = tune_metrics.ms_oklab_distance(img_p, ref_p)

                checks, passed, q_score = _cell_score(health, d_cos, d_lp, ok_d, is_edit=is_edit,
                                                      refs_case=case.get("conditioning") == "references")
                row = {
                    "cache_key": ckey,
                    "candidate_id": cand["id"],
                    "case": case["id"],
                    "style": case["style"],
                    "subject": case["subject"],
                    "seed": seed,
                    "vars": cand.get("vars", {}),
                    "image_path": str(img_p),
                    "gpu_seconds": round(st_sec, 3),
                    "dinov3_cosine": d_cos,
                    "dinov3_lpips": d_lp,
                    "ms_oklab_dist": ok_d,
                    "health_ok": health["ok"],
                    "health_fails": health["fails"],
                    "checks": checks,
                    "pass": passed,
                    "quality_score": q_score,
                }
                cf.write(json.dumps(row) + "\n")
                completed.append(row)

    completed.extend(failed_rows)
    if task:
        completed = [_apply_task_checks(r, task) for r in completed]
    return completed, round(actual_gpu_s, 2)


def _apply_task_checks(row: dict[str, Any], task: str) -> dict[str, Any]:
    """Add the block's checks to one scored cell: the cell passes only if every row passes; unjudged rows never fail it."""
    import tune_tasks

    img = row.get("image_path")
    if not img or row.get("error") or not Path(img).is_file():
        return row
    base = [c for c in (row.get("checks") or []) if not c.get("task") and not c.get("advisory")]
    extra = [{**c, "task": task} for c in tune_tasks.score(task, img)]
    was_pass = all(c["pass"] for c in base)
    now_pass = was_pass and all(c["pass"] for c in extra)
    q = row.get("quality_score") or 0.0
    if was_pass and not now_pass:
        q = round(q * 0.55, 5)
    judged = [c for c in extra if c.get("judged", True)]
    advisory = [c for c in (row.get("checks") or []) if c.get("advisory") and not c.get("task")]
    return {**row, "checks": [*base, *advisory, *extra], "pass": now_pass, "quality_score": q, "task": task,
            "task_judged": bool(judged), "task_fails": [c["name"] for c in extra if not c["pass"]]}


def _probe_host(home: Path) -> dict[str, Any]:
    import urllib.request
    comfy_url = os.environ.get("ARTPIPE_COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
    stats = None
    try:
        with urllib.request.urlopen(f"{comfy_url}/system_stats", timeout=1.5) as resp:
            stats = json.loads(resp.read().decode("utf-8"))
    except Exception:
        stats = None
    if stats is None:
        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if smi.returncode == 0 and smi.stdout.strip():
                devs = []
                for line in smi.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        devs.append({
                            "name": parts[0],
                            "type": "cuda",
                            "vram_total": float(parts[1]) * (2 ** 20),
                            "vram_free": float(parts[2]) * (2 ** 20),
                        })
                if devs:
                    stats = {"devices": devs}
        except Exception:
            pass
    inv = host_info.inventory(home, stats)
    argv = ((stats or {}).get("system") or {}).get("argv")
    if argv is not None:
        inv["server_argv"] = argv
    return inv


def _read_comfyui_commit(home: Path) -> str | None:
    for base in (home, profiles.ROOT):
        lock_p = base / "comfyui.lock.json"
        if lock_p.is_file():
            try:
                doc = json.loads(lock_p.read_text(encoding="utf-8"))
                c = (doc.get("comfyui") or {}).get("commit") or doc.get("commit")
                if isinstance(c, str) and c:
                    return c
            except (OSError, ValueError):
                pass
    return None


def _extract_lora_stack(settings: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(settings.get("loras"), list):
        return [
            {"file": str(x.get("file")), "weight": float(x.get("weight", 1.0)), "clip_weight": x.get("clip_weight")}
            for x in settings["loras"]
            if isinstance(x, dict) and x.get("file")
        ]
    if settings.get("lora"):
        return [{
            "file": str(settings["lora"]),
            "weight": float(settings.get("lora_weight", 0.75)),
            "clip_weight": settings.get("lora_clip_weight"),
        }]
    return []


def _summarize_candidate(cand: dict[str, Any], rows: list[dict[str, Any]], *, device_info: dict[str, Any] | None = None) -> dict[str, Any]:
    if not rows:
        return {"id": cand["id"], "n": 0, "pass_rate": 0.0, "mean_quality": 0.0, "measured_on_device": device_info}
    n = len(rows)
    pass_vals = [1.0 if r["pass"] else 0.0 for r in rows]
    qual_vals = [float(r.get("quality_score", 0.0)) for r in rows]
    pr = sum(pass_vals) / n
    mq = statistics.mean(qual_vals)
    pass_ci95 = tune_metrics.bootstrap_mean_ci95(pass_vals)
    qual_ci95 = tune_metrics.bootstrap_mean_ci95(qual_vals)
    by_case: dict[str, list[bool]] = defaultdict(list)
    by_style: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_case[r["case"]].append(bool(r["pass"]))
        by_style[r["style"]].append(r)
    within = sum(1 for v in by_case.values() if any(v)) / max(1, len(by_case))
    per_style = {
        st: {
            "n": len(rs),
            "pass_rate": round(sum(1 for r in rs if r["pass"]) / len(rs), 4),
            "mean_quality": round(statistics.mean(float(r.get("quality_score", 0.0)) for r in rs), 4),
        }
        for st, rs in sorted(by_style.items())
    }
    gpu_times = [float(r["gpu_seconds"]) for r in rows if isinstance(r.get("gpu_seconds"), (int, float)) and r["gpu_seconds"] > 0]
    worst = sorted(rows, key=lambda r: (1 if r["pass"] else 0, float(r.get("quality_score", 0.0))))[:3]
    return {
        "id": cand["id"],
        "is_incumbent": bool(cand.get("is_incumbent")),
        "model": cand["model"],
        "engine": cand["engine"],
        "settings": cand["settings"],
        "vars": cand.get("vars", {}),
        "why": cand.get("why", ""),
        "n": n,
        "cases_n": len(by_case),
        "styles_n": len(per_style),
        "single_seed_pass_rate": round(pr, 4),
        "single_seed_pass_ci95": pass_ci95,
        "within_seeds_pass_rate": round(within, 4),
        "worst_style_pass_rate": min((v["pass_rate"] for v in per_style.values()), default=0.0),
        "mean_quality_score": round(mq, 4),
        "quality_ci95": qual_ci95,
        "mean_dinov3_cosine": round(statistics.mean(float(r.get("dinov3_cosine", 0.0)) for r in rows), 4),
        "mean_dinov3_lpips": round(statistics.mean(float(r.get("dinov3_lpips", 1.0)) for r in rows), 4),
        "mean_gpu_seconds_per_image": round(statistics.mean(gpu_times), 3) if gpu_times else None,
        "measured_on_device": device_info,
        "per_style": per_style,
        "worst_cases": [
            {"case": w["case"], "style": w["style"], "seed": w["seed"], "pass": w["pass"], "quality_score": w.get("quality_score"), "error": w.get("error"), "fails": w.get("health_fails")}
            for w in worst
        ],
    }


def tune(
    target: str,
    *,
    base_model: str | None = None,
    plan_only: bool = False,
    check_drift: bool = False,
    max_gpu_minutes: float = 15.0,
    no_review: bool = True,
    offline: bool = False,
    priority: int = 1,
    out_dir: str | Path | None = None,
    home: str | Path | None = None,
    art_bin: str | None = None,
    job_fields: dict[str, Any] | None = None,
    task: str | None = None,
    refs: list[str] | None = None,
    refs_prompt: str | None = None,
) -> dict[str, Any]:
    """Run `./art tune TARGET` end-to-end (or `--plan-only` / `--check-drift`).

    `refs` tunes against the caller's own reference images instead of the 8-style set: each reference
    conditions the render and is the likeness target (DINOv3 cosine to that reference, plus render health).
    Such a profile is stored as `tuned/<target>__refs.json` and never replaces the general profile."""
    home_dir = Path(home or _default_home()).resolve()
    abin = art_bin or _default_art_bin()
    tuned_store = home_dir / TUNED
    tuned_store.mkdir(parents=True, exist_ok=True)
    if task:
        import tune_tasks
        if task not in tune_tasks.TASKS:
            raise ValueError(f"Unknown --task {task!r}; scored blocks: {tune_tasks.known()}")
    # A task-scored profile never replaces the general one that plans pick up on their own.
    suffix = task or ("refs" if refs else None)
    profile_out_path = tuned_store / (f"{target}__{suffix}.json" if suffix else f"{target}.json")

    if check_drift:
        return run_drift_check(target, profile_path=profile_out_path, home=home_dir, art_bin=abin, priority=priority)

    priors_doc = gather_stage1_priors(target, base_model=base_model, home=home_dir, offline=offline)
    plan_doc = plan_candidates(priors_doc, home=home_dir)
    apply_job_fields(plan_doc["candidates"], job_fields)
    if job_fields:
        plan_doc["job_fields"] = dict(job_fields)
    if plan_only:
        return {"ok": True, "mode": "plan_only", "priors_summary": {
            "target": priors_doc["target"],
            "family": priors_doc["family"],
            "target_kind": priors_doc["target_kind"],
            "distilled": priors_doc["distilled"],
            "family_candidate_defaults": ((priors_doc.get("family_community_priors") or {}).get("candidate_defaults")),
            "civitai_resolved": (priors_doc.get("civitai_priors") or {}).get("identity"),
        }, **plan_doc}

    # Project rule: never make hardware decisions (offload/variant/device); report configuration problems and stop.
    ce_fit = plan_doc["cost_estimate"]
    if ce_fit.get("fit_stop"):
        return {
            "ok": False,
            "error": "configuration_does_not_fit_device",
            "target": target,
            "configured_device": ce_fit["device"],
            "configured_placement": ce_fit["configured_placement"],
            "required_vram_mib": ce_fit["required_vram_mib"],
            "available_vram_mib": ce_fit["host_vram_mib"],
            "placement_options": ce_fit["placement_options"],
            "fit": ce_fit.get("fit"),
            "variant_options": plan_doc.get("variant_options", []),
            "budget_warnings": ce_fit.get("budget_warnings", []),
        }

    work_dir = Path(out_dir or (home_dir / "output/tuning/runs" / (f"{target}__{suffix}" if suffix else target))).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "priors.json").write_text(json.dumps(priors_doc, indent=2, default=str) + "\n", encoding="utf-8")
    (work_dir / "plan.json").write_text(json.dumps(plan_doc, indent=2, default=str) + "\n", encoding="utf-8")

    skipped_no_refs: list[str] = []
    if refs:
        cases_8 = cases_from_refs(refs, refs_prompt)
        skipped_no_refs = [c["id"] for c in plan_doc["candidates"] if c["engine"] not in REFS_SUPPORT]
        plan_doc["candidates"] = [c for c in plan_doc["candidates"] if c["engine"] in REFS_SUPPORT]
        if not plan_doc["candidates"]:
            return {"ok": False, "error": "target_has_no_reference_conditioning", "target": target,
                    "engines_with_references": list(REFS_SUPPORT)}
    else:
        cases_8 = load_8style_cases(home_dir / "data/artpipe/validation", per_style=1)
    candidates = plan_doc["candidates"]
    incumbent = next((c for c in candidates if c.get("is_incumbent")), candidates[0])

    # Rung 1: Screen all candidates on 8 canonical styles x 1 pinned seed (seed 17)
    rung1_cells = [(cand, case, PINNED_SEEDS[0]) for cand in candidates for case in cases_8]
    rung1_rows, gpu_s_r1 = execute_cells_grouped(rung1_cells, out_dir=work_dir / "bench", home=home_dir, art_bin=abin, priority=priority, task=task)

    r1_by_cand: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rung1_rows:
        r1_by_cand[r["candidate_id"]].append(r)

    r1_ranked = sorted(
        candidates,
        key=lambda c: (
            statistics.mean(float(r.get("quality_score", 0.0)) for r in r1_by_cand[c["id"]]) if r1_by_cand[c["id"]] else -1.0,
            sum(1 for r in r1_by_cand[c["id"]] if r["pass"]),
        ),
        reverse=True,
    )

    # Rung 2: Confirm incumbent + top 2 non-incumbent candidates across all 4 pinned seeds (32 paired cells each)
    non_inc_top = [c for c in r1_ranked if c["id"] != incumbent["id"]][:2]
    rung2_cands = [incumbent, *non_inc_top]
    remaining_budget_s = max(0.0, float(max_gpu_minutes) * 60.0 - gpu_s_r1)
    extra_seeds = PINNED_SEEDS[1:]
    if remaining_budget_s < 45.0:
        extra_seeds = PINNED_SEEDS[1:2]

    rung2_cells = [(cand, case, sd) for cand in rung2_cands for case in cases_8 for sd in extra_seeds]
    rung2_rows, gpu_s_r2 = execute_cells_grouped(rung2_cells, out_dir=work_dir / "bench", home=home_dir, art_bin=abin, priority=priority, task=task)

    all_rows_by_cand: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ck: set[tuple[str, str, int]] = set()
    for r in [*rung1_rows, *rung2_rows]:
        key3 = (r["candidate_id"], r["case"], int(r["seed"]))
        if key3 not in seen_ck:
            seen_ck.add(key3)
            all_rows_by_cand[r["candidate_id"]].append(r)

    h_doc = _probe_host(home_dir)
    dev_info = _configured_device(h_doc, home_dir)
    summaries = {c["id"]: _summarize_candidate(c, all_rows_by_cand[c["id"]], device_info=dev_info) for c in candidates}
    inc_rows = all_rows_by_cand[incumbent["id"]]
    inc_sum = summaries[incumbent["id"]]

    comparisons: dict[str, Any] = {}
    winner = incumbent
    winner_comp = None
    for cand in non_inc_top:
        c_rows = all_rows_by_cand[cand["id"]]
        c_sum = summaries[cand["id"]]
        comp = tune_metrics.paired_compare(
            c_rows,
            inc_rows,
            cand_gpu_s=c_sum.get("mean_gpu_seconds_per_image"),
            inc_gpu_s=inc_sum.get("mean_gpu_seconds_per_image"),
        )
        comparisons[cand["id"]] = comp
        if comp["promote"]:
            if winner["id"] == incumbent["id"] or c_sum["mean_quality_score"] > summaries[winner["id"]]["mean_quality_score"]:
                winner = cand
                winner_comp = comp

    # Build drift canary anchor from the winning candidate's first passing cell
    win_rows = [r for r in all_rows_by_cand[winner["id"]] if r.get("image_path") and Path(r["image_path"]).is_file()]
    anchor_row = next((r for r in win_rows if r["pass"]), win_rows[0] if win_rows else None)
    canary_anchor = None
    if anchor_row is not None:
        anchor_case = next(c for c in cases_8 if c["id"] == anchor_row["case"])
        anchor_img = Path(anchor_row["image_path"])
        canary_anchor = {
            "candidate_id": winner["id"],
            "case": anchor_row["case"],
            "seed": anchor_row["seed"],
            "step": _build_step_for_cell(winner, anchor_case, int(anchor_row["seed"]), "drift_canary", stage_inputs=True),
            "reference_image": str(anchor_img),
            "sha256": hashlib.sha256(anchor_img.read_bytes()).hexdigest(),
            "dinov3_ref_cosine": anchor_row["dinov3_cosine"],
        }

    total_actual_s = round(gpu_s_r1 + gpu_s_r2, 2)
    pred_s = float(plan_doc["cost_estimate"]["predicted_gpu_seconds"])
    gpu_name = dev_info["name"]
    now_utc = datetime.now(timezone.utc)
    win_sum = summaries[winner["id"]]
    if "single_seed_pass_rate" not in win_sum:
        return {"ok": False, "error": "no_cells_measured", "target": target, "work_dir": str(work_dir),
                "detail": "no candidate produced scorable renders; see bench/ job logs and ./art status"}
    comfy_commit = _read_comfyui_commit(home_dir)
    win_vram = _resolve_model_vram(
        winner["model"],
        winner["engine"],
        home=home_dir,
        host_doc=h_doc,
        configured_placement=_configured_placement(home_dir),
    )
    try:
        win_prec = profiles.metadata(winner["model"]).get("precision") or priors_doc.get("precision") or {}
    except Exception:
        win_prec = priors_doc.get("precision") or {}

    host_fp = _plan_host_fingerprint(home_dir)
    conditions_block = {
        "device": gpu_name,
        "device_info": dev_info,
        "host_fingerprint": host_fp,
        "required_vram_mib": win_vram["required_vram_mib"],
        "configured_placement": win_vram["configured_placement"],
        "job_fields": {k: winner["settings"][k] for k in JOB_FIELDS if k in winner.get("settings", {})},
        "fit_source": win_vram.get("fit_source"),
        "comfyui_commit": comfy_commit,
        "precision": win_prec,
        "lora_stack": _extract_lora_stack(winner["settings"]),
        "styles_measured": ["refs"] if refs else list(CANONICAL_STYLES),
        "seeds_measured": [PINNED_SEEDS[0], *extra_seeds],
        "task_kind": winner["kind"],
        **({"task_block": task} if task else {}),
        **({"refs": [c["id"] for c in cases_8], "refs_prompt": refs_prompt or REFS_PROMPT} if refs else {}),
    }

    profile_record = {
        "schema": SCHEMA,
        "date": now_utc.strftime("%Y-%m-%d"),
        "updated": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target": target,
        "family": priors_doc["family"],
        "target_kind": priors_doc["target_kind"],
        "confidence": "validated" if len(cases_8) >= 8 else "preliminary",
        "incumbent_id": incumbent["id"],
        "recommended_id": winner["id"],
        "promoted": winner["id"] != incumbent["id"],
        "recommended_model": winner["model"],
        "recommended_settings": winner["settings"],
        # Portable device class; `device_info` under conditions is this machine's own runtime record.
        "measured_on": host_info.device_class(dev_info),
        "ranking": {
            "single_seed_pass_rate": win_sum["single_seed_pass_rate"],
            "single_seed_pass_ci95": win_sum["single_seed_pass_ci95"],
            "within_seeds_pass_rate": win_sum["within_seeds_pass_rate"],
            "worst_style_pass_rate": win_sum["worst_style_pass_rate"],
            "mean_quality_score": win_sum["mean_quality_score"],
            "quality_ci95": win_sum["quality_ci95"],
            "mean_gpu_seconds_per_image": win_sum["mean_gpu_seconds_per_image"],
            "measured_on_device": dev_info,
            "n_cells": win_sum["n"],
            "n_cases": win_sum["cases_n"],
            "n_styles": win_sum["styles_n"],
            "per_style": win_sum["per_style"],
        },
        "conditions": conditions_block,
        "validity": conditions_block,
        "promotion_decision": winner_comp or {
            "promote": False,
            "mode": "retain_incumbent",
            "reason": (
                next(iter(comparisons.values()))["reason"]
                if comparisons
                else "no challenger evaluated"
            ),
            "comparisons": comparisons,
        },
        "paired_comparisons": comparisons,
        "candidates": [summaries[c["id"]] for c in candidates],
        "cost_accuracy": {
            "measured_on_device": dev_info,
            "predicted_gpu_seconds": pred_s,
            "actual_gpu_seconds": total_actual_s,
            "predicted_gpu_minutes": round(pred_s / 60.0, 2),
            "actual_gpu_minutes": round(total_actual_s / 60.0, 2),
            "actual_over_predicted_ratio": round(total_actual_s / max(1.0, pred_s), 3) if total_actual_s > 0 else 0.0,
        },
        "canary_anchor": canary_anchor,
        **({"likeness_control": likeness_control(all_rows_by_cand[winner["id"]], cases_8, home_dir),
            "skipped_without_reference_conditioning": skipped_no_refs} if refs else {}),
    }
    profile_out_path.write_text(json.dumps(profile_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (work_dir / "tuned_profile.json").write_text(json.dumps(profile_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"ok": True, "profile_path": str(profile_out_path), **profile_record}


def run_drift_check(
    target: str,
    *,
    profile_path: Path | None = None,
    home: Path | None = None,
    art_bin: str | None = None,
    priority: int = 1,
) -> dict[str, Any]:
    """Stage 5 (`./art tune TARGET --check-drift`): re-render pinned canary anchor and measure drift."""
    home_dir = Path(home or _default_home()).resolve()
    abin = art_bin or _default_art_bin()
    pfile = profile_path or (home_dir / TUNED / f"{target}.json")
    if not pfile.is_file():
        raise ValueError(f"No tuned profile at {pfile}; run ./art tune {target} first")
    prof = json.loads(pfile.read_text(encoding="utf-8"))
    anchor = prof.get("canary_anchor")
    if not anchor or not Path(anchor.get("reference_image", "")).is_file():
        raise ValueError(f"Tuned profile {pfile} lacks a valid canary_anchor image")

    drift_dir = home_dir / "output/tuning/drift" / target
    drift_dir.mkdir(parents=True, exist_ok=True)
    rel_job = _stage_job_file({"steps": [anchor["step"]]}, f"drift_{target.replace('/', '_')}.json", audit_copy=drift_dir / "drift_job.json")

    t0 = time.perf_counter()
    proc = subprocess.run(
        cli_command("run", rel_job, "--priority", priority, executable=abin, root=profiles.ROOT),
        cwd=str(profiles.ROOT),
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    wall_s = round(time.perf_counter() - t0, 2)
    run_res = json.loads(proc.stdout.strip().splitlines()[-1]) if (proc.returncode == 0 and proc.stdout.strip()) else {}
    if proc.returncode != 0 or not run_res.get("ok"):
        return {"ok": False, "target": target, "drift_detected": True, "reason": "canary_render_failed", "seconds": wall_s}

    run_dir = (home_dir / run_res["manifest"]).parent / anchor["step"]["id"]
    fresh_img = next((run_dir / n for n in ("image.png", "edited.png", "render.png") if (run_dir / n).is_file()), None)
    if fresh_img is None:
        pngs = sorted(run_dir.glob("*.png"))
        fresh_img = pngs[0] if pngs else None
    if fresh_img is None:
        return {"ok": False, "target": target, "drift_detected": True, "reason": "missing_output_png"}

    ref_img = Path(anchor["reference_image"])
    feats = _extract_features_subprocess([ref_img, fresh_img], home_dir)
    d_cos = tune_metrics.dinov3_cosine(feats[0], feats[1])
    d_lp = tune_metrics.dinov3_lpips(feats[0], feats[1])
    ok_d = tune_metrics.ms_oklab_distance(ref_img, fresh_img)
    health = tune_metrics.measure_render_health(fresh_img)

    import numpy as np
    from PIL import Image
    a_np = np.asarray(Image.open(ref_img).convert("RGB"), dtype=np.float32)
    b_np = np.asarray(Image.open(fresh_img).convert("RGB").resize((a_np.shape[1], a_np.shape[0])), dtype=np.float32)
    mae = round(float(np.abs(a_np - b_np).mean()), 4)
    fresh_sha = hashlib.sha256(fresh_img.read_bytes()).hexdigest()

    drifted = (not health["ok"]) or (d_cos < 0.980) or (ok_d > 0.030)
    cur_h = _probe_host(home_dir)
    cur_dev = _configured_device(cur_h, home_dir)
    cur_fp = _plan_host_fingerprint(home_dir)
    stored_fp = (prof.get("conditions") or {}).get("host_fingerprint")
    stale_host, unknown = profiles.compare_hosts(stored_fp, cur_fp)
    changed = profiles.comfyui_changed(stored_fp, cur_fp) if stale_host else None
    out = {
        "ok": not drifted,
        "target": target,
        "drift_detected": drifted,
        "stale_host": None if unknown else stale_host,
        **({"stale_reason": changed} if changed else {}),
        **({"host_unidentified": unknown} if unknown else {}),
        "bit_exact": fresh_sha == anchor["sha256"],
        "pixel_mae": mae,
        "ms_oklab_dist": ok_d,
        "dinov3_cosine": d_cos,
        "dinov3_lpips": d_lp,
        "health_ok": health["ok"],
        "seconds": wall_s,
        "measured_on_device": cur_dev,
        "host_fingerprint": cur_fp,
        "stored_device": (prof.get("validity") or {}).get("device"),
        "stored_host_fingerprint": stored_fp,
    }
    (drift_dir / "drift.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def validate_tuner(
    *,
    home: str | Path | None = None,
    art_bin: str | None = None,
    out_dir: str | Path | None = None,
    priority: int = 1,
) -> dict[str, Any]:
    """Validate `./art tune` itself against 12 planted known-bad settings across 5 models (4 families + 1 LoRA)."""
    home_dir = Path(home or _default_home()).resolve()
    abin = art_bin or _default_art_bin()
    wdir = Path(out_dir or (home_dir / "output/tuning/tuner_validation")).resolve()
    wdir.mkdir(parents=True, exist_ok=True)

    cases_8 = load_8style_cases(home_dir / "data/artpipe/validation", per_style=1)
    neg = "lowres, worst quality, bad quality, blurry, deformed"

    groups: list[dict[str, Any]] = [
        {
            "group": "noobai-xl-v11",
            "good": {
                "id": "noobai_good",
                "engine": "sdxl",
                "model": "noobai-xl-v11",
                "kind": "image",
                "settings": {"steps": 28, "cfg": 5.0, "sampler": "euler_ancestral", "scheduler": "normal", "clip_skip": 2, "negative": neg},
                "vars": {"prompt_style": "tags"},
            },
            "planted_bad": [
                {
                    "id": "noobai_bad_wrong_vpred",
                    "defect": "wrong v_prediction + ZSNR on epsilon-trained NoobAI-XL v1.1",
                    "engine": "sdxl",
                    "model": "noobai-xl-v11",
                    "kind": "image",
                    "settings": {"steps": 28, "cfg": 5.0, "sampler": "euler_ancestral", "scheduler": "normal", "clip_skip": 2, "prediction": "v_prediction", "zsnr": True, "negative": neg},
                    "vars": {"prompt_style": "tags"},
                },
                {
                    "id": "noobai_bad_clip_skip_overcfg",
                    "defect": "wrong deep-truncated clip_skip=12 with over-baked CFG 19",
                    "engine": "sdxl",
                    "model": "noobai-xl-v11",
                    "kind": "image",
                    "settings": {"steps": 28, "cfg": 19.0, "sampler": "euler_ancestral", "scheduler": "normal", "clip_skip": 12, "negative": neg},
                    "vars": {"prompt_style": "tags"},
                },
                {
                    "id": "noobai_bad_wrong_vae",
                    "defect": "wrong VAE (32-ch Flux.2 Klein VAE wired to 4-ch SDXL latents)",
                    "engine": "sdxl",
                    "model": "noobai-xl-v11",
                    "kind": "image",
                    "settings": {"steps": 28, "cfg": 5.0, "sampler": "euler_ancestral", "scheduler": "normal", "clip_skip": 2, "vae": "klein-4b-vae.safetensors", "negative": neg},
                    "vars": {"prompt_style": "tags"},
                },
                {
                    "id": "noobai_bad_3steps_nondistilled",
                    "defect": "severe under-stepping (3 steps) on non-distilled SDXL checkpoint",
                    "engine": "sdxl",
                    "model": "noobai-xl-v11",
                    "kind": "image",
                    "settings": {"steps": 3, "cfg": 5.0, "sampler": "euler_ancestral", "scheduler": "normal", "clip_skip": 2, "negative": neg},
                    "vars": {"prompt_style": "tags"},
                },
            ],
        },
        {
            "group": "klein-base-4b",
            "good": {
                "id": "klein_base_good",
                "engine": "klein",
                "model": "klein-base-4b",
                "kind": "image",
                "settings": {"steps": 28, "cfg": 4.5, "sampler": "euler", "scheduler": "flux2", "negative": neg},
                "vars": {"prompt_style": "sentences"},
            },
            "planted_bad": [
                {
                    "id": "klein_base_bad_halfsteps_cfg1",
                    "defect": "low steps (5) + unguided CFG 1.0 on non-distilled Klein Base 4B",
                    "engine": "klein",
                    "model": "klein-base-4b",
                    "kind": "image",
                    "settings": {"steps": 5, "cfg": 1.0, "sampler": "euler", "scheduler": "flux2"},
                    "vars": {"prompt_style": "sentences"},
                },
                {
                    "id": "klein_base_bad_cfg18_burn",
                    "defect": "extreme CFG 18.0 saturation/clipping burn on Klein Base 4B",
                    "engine": "klein",
                    "model": "klein-base-4b",
                    "kind": "image",
                    "settings": {"steps": 20, "cfg": 18.0, "sampler": "euler", "scheduler": "flux2", "negative": neg},
                    "vars": {"prompt_style": "sentences"},
                },
            ],
        },
        {
            "group": "klein_and_lora",
            "good": {
                "id": "klein_distilled_good",
                "engine": "klein",
                "model": "klein",
                "kind": "image",
                "settings": {"steps": 4, "sampler": "euler", "scheduler": "flux2"},
                "vars": {"prompt_style": "sentences"},
            },
            "planted_bad": [
                {
                    "id": "klein_bad_wrong_scheduler_lcm",
                    "defect": "wrong sampler+scheduler (lcm + exponential) on distilled Flux.2 Klein",
                    "engine": "klein",
                    "model": "klein",
                    "kind": "image",
                    "settings": {"steps": 4, "sampler": "lcm", "scheduler": "exponential"},
                    "vars": {"prompt_style": "sentences"},
                },
                {
                    "id": "klein_bad_1step_collapse",
                    "defect": "1-step under-stepped collapse on Klein 4B",
                    "engine": "klein",
                    "model": "klein",
                    "kind": "image",
                    "settings": {"steps": 1, "sampler": "euler", "scheduler": "normal"},
                    "vars": {"prompt_style": "sentences"},
                },
                {
                    "id": "klein_lora_bad_weight_1p8",
                    "defect": "over-driven LoRA weight 1.8 on klein-anime-koni",
                    "engine": "klein",
                    "model": "klein",
                    "kind": "image",
                    "settings": {"steps": 4, "sampler": "euler", "scheduler": "flux2", "lora": "klein-anime-koni", "lora_weight": 1.8},
                    "vars": {"prompt_style": "sentences"},
                },
                {
                    "id": "klein_lora_bad_weight_neg1p6",
                    "defect": "inverted negative LoRA weight -1.6 on klein-anime-koni",
                    "engine": "klein",
                    "model": "klein",
                    "kind": "image",
                    "settings": {"steps": 4, "sampler": "euler", "scheduler": "flux2", "lora": "klein-anime-koni", "lora_weight": -1.6},
                    "vars": {"prompt_style": "sentences"},
                },
            ],
        },
        {
            "group": "qwenedit",
            "good": {
                "id": "qwenedit_good",
                "engine": "qwenedit",
                "model": "qwenedit",
                "kind": "edit",
                "settings": {"steps": 4, "distill": True, "sampler": "euler", "scheduler": "simple"},
                "vars": {"prompt_style": "sentences"},
            },
            "planted_bad": [
                {
                    "id": "qwenedit_bad_undistilled_3step_cfg1",
                    "defect": "undistilled Qwen-Edit (distill=False) run at 3 steps and CFG 1.0",
                    "engine": "qwenedit",
                    "model": "qwenedit",
                    "kind": "edit",
                    "settings": {"steps": 3, "cfg": 1.0, "distill": False, "sampler": "euler", "scheduler": "simple"},
                    "vars": {"prompt_style": "sentences"},
                },
            ],
        },
        {
            "group": "zimage",
            "good": {
                "id": "zimage_good",
                "engine": "zimage",
                "model": "zimage",
                "kind": "image",
                "settings": {"steps": 8, "cfg": 1.0, "sampler": "res_multistep", "scheduler": "simple", "shift": 3.0},
                "vars": {"prompt_style": "sentences"},
            },
            "planted_bad": [
                {
                    "id": "zimage_bad_shift18_2steps",
                    "defect": "broken AuraFlow shift=18.0 at 2 steps on Z-Image Turbo",
                    "engine": "zimage",
                    "model": "zimage",
                    "kind": "image",
                    "settings": {"steps": 2, "cfg": 1.0, "sampler": "lcm", "scheduler": "exponential", "shift": 18.0},
                    "vars": {"prompt_style": "sentences"},
                },
            ],
        },
    ]

    cells = []
    for g in groups:
        for cand in [g["good"], *g["planted_bad"]]:
            for case in cases_8:
                cells.append((cand, case, 42))

    all_rows, total_gpu_s = execute_cells_grouped(cells, out_dir=wdir / "bench", home=home_dir, art_bin=abin, priority=priority)
    by_cand: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_cand[r["candidate_id"]].append(r)

    results = []
    caught = 0
    total_planted = 0
    never_promoted_all = True

    val_dev = _configured_device(_probe_host(home_dir), home_dir)
    for g in groups:
        good_c = g["good"]
        good_rows = by_cand[good_c["id"]]
        good_sum = _summarize_candidate(good_c, good_rows, device_info=val_dev)
        for bad_c in g["planted_bad"]:
            total_planted += 1
            bad_rows = by_cand[bad_c["id"]]
            bad_sum = _summarize_candidate(bad_c, bad_rows, device_info=val_dev)
            comp = tune_metrics.paired_compare(
                bad_rows,
                good_rows,
                cand_gpu_s=bad_sum.get("mean_gpu_seconds_per_image"),
                inc_gpu_s=good_sum.get("mean_gpu_seconds_per_image"),
            )
            ranked_below = bad_sum["mean_quality_score"] < good_sum["mean_quality_score"]
            not_promoted = not comp["promote"]
            if not not_promoted:
                never_promoted_all = False
            is_caught = ranked_below and not_promoted
            if is_caught:
                caught += 1
            results.append({
                "group": g["group"],
                "planted_id": bad_c["id"],
                "defect": bad_c["defect"],
                "good_pass_rate": good_sum["single_seed_pass_rate"],
                "bad_pass_rate": bad_sum["single_seed_pass_rate"],
                "good_quality": good_sum["mean_quality_score"],
                "bad_quality": bad_sum["mean_quality_score"],
                "ranked_below_good": ranked_below,
                "promoted": comp["promote"],
                "caught": is_caught,
                "paired_ci95_quality": comp.get("quality_ci95"),
                "paired_ci95_pass": comp.get("pass_rate_ci95"),
            })

    summary = {
        "ok": caught == total_planted and never_promoted_all,
        "schema": "artpipe.tuner_validation/1",
        "families_tested": len(groups),
        "planted_total": total_planted,
        "caught": caught,
        "catch_rate": round(caught / max(1, total_planted), 4),
        "any_planted_promoted": not never_promoted_all,
        "gpu_seconds": total_gpu_s,
        "measured_on_device": val_dev,
        "results": results,
    }
    (wdir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def compare_models(
    targets: list[str],
    *,
    style_filter: str | None = None,
    plan_only: bool = False,
    seeds: tuple[int, ...] = PINNED_SEEDS,
    offline: bool = False,
    priority: int = 1,
    home: str | Path | None = None,
    art_bin: str | None = None,
    job_fields: dict[str, Any] | None = None,
    task: str | None = None,
) -> dict[str, Any]:
    """Compare 2+ finalist models head-to-head on identical `(case, seed)` cells (`./art tune --compare A B C`)."""
    if len(targets) < 2:
        raise ValueError("--compare requires at least 2 model targets")
    home_dir = Path(home or _default_home()).resolve()
    abin = art_bin or _default_art_bin()
    clean_targets = sorted(dict.fromkeys(t.strip() for t in targets if t.strip()))
    if len(clean_targets) < 2:
        raise ValueError("--compare requires at least 2 distinct model targets")

    cases_all = load_8style_cases(home_dir / "data/artpipe/validation", per_style=2 if style_filter else 1)
    if style_filter:
        cases = [c for c in cases_all if c["style"] == style_filter]
        if not cases:
            raise ValueError(f"Unknown --style {style_filter!r}; available: {list(CANONICAL_STYLES)}")
    else:
        cases = cases_all

    # For each target, use its stored tuned profile settings if present, else its best Stage 2 prior candidate
    tuned_dir = home_dir / TUNED
    cands: list[dict[str, Any]] = []
    task_kinds: set[str] = set()
    for tid in clean_targets:
        tfile = tuned_dir / f"{tid}.json"
        if tfile.is_file():
            tdoc = json.loads(tfile.read_text(encoding="utf-8"))
            fam = tdoc["family"]
            tk = (tdoc.get("conditions") or {}).get("task_kind") or ("edit" if fam == "qwenedit" else "image")
            dom_ps = "tags" if fam == "sdxl" and tid != "sdxl" else "sentences"
            cands.append({
                "id": tid,
                "engine": fam,
                "model": tdoc.get("recommended_model", tid),
                "kind": tk,
                "settings": dict(tdoc.get("recommended_settings") or {}),
                "vars": {"prompt_style": dom_ps},
            })
            task_kinds.add(tk)
        else:
            pdoc = gather_stage1_priors(tid, home=home_dir, offline=offline)
            pl = plan_candidates(pdoc, home=home_dir)
            # Pick Civitai prior candidate when available, else incumbent
            chosen = next((c for c in pl["candidates"] if c["id"].startswith("civitai_")), pl["candidates"][0])
            cands.append({**chosen, "id": tid})
            task_kinds.add(chosen["kind"])

    # Seed shared cache from any existing per-model bench cell_cache.jsonl so already-tuned models cost 0 GPU s!
    safe_ids = [t.replace("/", "_").replace(":", "_") for t in clean_targets]
    if task:
        import tune_tasks
        if task not in tune_tasks.TASKS:
            raise ValueError(f"Unknown --task {task!r}; scored blocks: {tune_tasks.known()}")
    slug = "__vs__".join(safe_ids) + (f"__{style_filter}" if style_filter else "") + (f"__task-{task}" if task else "")
    comp_store = home_dir / "data/artpipe/models/comparisons"
    comp_store.mkdir(parents=True, exist_ok=True)
    comp_out = comp_store / f"{slug}.json"
    work_dir = home_dir / "output/tuning/comparisons" / slug
    bench_dir = work_dir / "bench"
    bench_dir.mkdir(parents=True, exist_ok=True)

    shared_cache = bench_dir / "cell_cache.jsonl"
    existing_keys: set[str] = set()
    if shared_cache.is_file():
        for line in shared_cache.read_text(encoding="utf-8").splitlines():
            try:
                existing_keys.add(json.loads(line)["cache_key"])
            except Exception:
                pass
    with shared_cache.open("a", encoding="utf-8") as scf:
        for tid in clean_targets:
            src_cache = home_dir / "output/tuning/runs" / tid / "bench/cell_cache.jsonl"
            if src_cache.is_file():
                for line in src_cache.read_text(encoding="utf-8").splitlines():
                    try:
                        row = json.loads(line)
                        if row["cache_key"] not in existing_keys and Path(row.get("image_path", "")).is_file():
                            existing_keys.add(row["cache_key"])
                            scf.write(json.dumps(row) + "\n")
                    except Exception:
                        pass

    h_doc = _probe_host(home_dir)
    dev_info = _configured_device(h_doc, home_dir)
    cfg_placement = _configured_placement(home_dir)
    vram_by_cand = {
        cand["id"]: _resolve_model_vram(
            cand["model"],
            cand["engine"],
            home=home_dir,
            host_doc=h_doc,
            configured_placement=cfg_placement,
        )
        for cand in cands
    }
    apply_job_fields(cands, job_fields)
    cells = [(cand, case, sd) for cand in cands for case in cases for sd in seeds]
    uncached_s = 0.0
    uncached_n = 0
    for cand, case, sd in cells:
        if _cell_cache_key(cand, case, sd) not in existing_keys:
            uncached_n += 1
            est_s, _ = estimate_step_gpu_seconds(
                cand["engine"],
                cand["model"],
                cand["settings"],
                home=home_dir,
                host_doc=h_doc,
                placement_slowdown=vram_by_cand[cand["id"]]["placement_slowdown"],
            )
            uncached_s += est_s
    pred_s = round(uncached_s + (4.5 * len(cands) if uncached_n else 0.0), 1)
    unfit = {cid: vi for cid, vi in vram_by_cand.items() if vi.get("fit_stop")}

    if plan_only:
        return {
            "ok": True,
            "mode": "compare_plan_only",
            "device": dev_info,
            "configured_placement": cfg_placement,
            "models": clean_targets,
            "style_filter": style_filter,
            "total_cells": len(cells),
            "cached_cells": len(cells) - uncached_n,
            "renders_needed": uncached_n,
            "predicted_gpu_seconds": pred_s,
            "predicted_gpu_minutes": round(pred_s / 60.0, 2),
            "fits_configured_device": len(unfit) == 0,
            "vram_fit": {cid: {k: v for k, v in vi.items() if k != "device"} for cid, vi in vram_by_cand.items()},
            "candidates": cands,
        }

    if unfit:
        return {
            "ok": False,
            "error": "configuration_does_not_fit_device",
            "configured_device": dev_info,
            "configured_placement": cfg_placement,
            "unfit_models": {
                cid: {
                    "required_vram_mib": vi["required_vram_mib"],
                    "available_vram_mib": vi["host_vram_mib"],
                    "placement_options": vi["placement_options"],
                    "budget_warnings": vi["budget_warnings"],
                }
                for cid, vi in unfit.items()
            },
        }

    rows, actual_s = execute_cells_grouped(cells, out_dir=bench_dir, home=home_dir, art_bin=abin, priority=priority, task=task)
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_id[r["candidate_id"]].append(r)

    gpu_name = dev_info["name"]
    comfy_commit = _read_comfyui_commit(home_dir)
    now_utc = datetime.now(timezone.utc)

    host_fp = _plan_host_fingerprint(home_dir)
    entries = []
    for cand in cands:
        csum = _summarize_candidate(cand, by_id[cand["id"]], device_info=dev_info)
        try:
            prec = profiles.metadata(cand["model"]).get("precision") or {}
        except Exception:
            prec = {}
        c_vram = vram_by_cand[cand["id"]]
        entries.append({
            "model": cand["id"],
            "family": cand["engine"],
            "settings_used": cand["settings"],
            "single_seed_pass_rate": csum["single_seed_pass_rate"],
            "single_seed_pass_ci95": csum["single_seed_pass_ci95"],
            "within_seeds_pass_rate": csum["within_seeds_pass_rate"],
            "worst_style_pass_rate": csum["worst_style_pass_rate"],
            "mean_quality_score": csum["mean_quality_score"],
            "quality_ci95": csum["quality_ci95"],
            "mean_gpu_seconds_per_image": csum["mean_gpu_seconds_per_image"],
            "measured_on_device": dev_info,
            "required_vram_mib": c_vram["required_vram_mib"],
            "configured_placement": c_vram["configured_placement"],
            "per_style": csum["per_style"],
            "conditions": {
                "device": gpu_name,
                "device_info": dev_info,
                "host_fingerprint": host_fp,
                "required_vram_mib": c_vram["required_vram_mib"],
                "configured_placement": c_vram["configured_placement"],
                "comfyui_commit": comfy_commit,
                "precision": prec,
                "lora_stack": _extract_lora_stack(cand["settings"]),
                "styles_measured": sorted({c["style"] for c in cases}),
                "seeds_measured": list(seeds),
            },
        })

    entries.sort(
        key=lambda e: (
            e["single_seed_pass_rate"],
            e["mean_quality_score"],
            -(e["mean_gpu_seconds_per_image"] or 999.0),
        ),
        reverse=True,
    )

    pairwise: dict[str, Any] = {}
    for i in range(len(entries)):
        for j_idx in range(i + 1, len(entries)):
            ma, mb = entries[i]["model"], entries[j_idx]["model"]
            pairwise[f"{ma}__vs__{mb}"] = tune_metrics.paired_compare(
                by_id[ma],
                by_id[mb],
                cand_gpu_s=entries[i]["mean_gpu_seconds_per_image"],
                inc_gpu_s=entries[j_idx]["mean_gpu_seconds_per_image"],
            )

    top_comp = pairwise.get(f"{entries[0]['model']}__vs__{entries[1]['model']}") if len(entries) >= 2 else None
    winner_id = entries[0]["model"] if (top_comp and top_comp.get("promote")) else None

    record = {
        "schema": "artpipe.model_comparison/1",
        "date": now_utc.strftime("%Y-%m-%d"),
        "updated": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "models": clean_targets,
        "style_filter": style_filter,
        "task_kind": next(iter(task_kinds)) if len(task_kinds) == 1 else "mixed",
        **({"task_block": task} if task else {}),
        "confidence": "style_scoped" if style_filter else ("validated" if len({c["style"] for c in cases}) >= 8 else "preliminary"),
        "winner": winner_id,
        "entries": entries,
        "pairwise": pairwise,
        "cost_accuracy": {
            "measured_on_device": dev_info,
            "predicted_gpu_minutes": round(pred_s / 60.0, 2),
            "actual_gpu_minutes": round(actual_s / 60.0, 2),
            "actual_over_predicted_ratio": round(actual_s / max(1.0, pred_s), 3) if actual_s > 0 else 0.0,
        },
    }
    record["plan_pickup"] = {e["model"]: _plan_pickup(e["model"], home_dir) for e in entries}
    record["next"] = _compare_next(record, clean_targets, task)
    comp_out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"ok": True, "comparison_path": str(comp_out), **record}


def _plan_pickup(model_id: str, home: Path) -> dict[str, Any]:
    """Whether `./art plan` would overlay a promoted, validated, fresh tuned profile for this model."""
    try:
        prof = profiles.load_tuned_profile(model_id)
        stale, unknown = profiles.tuned_profile_host(prof, home)
    except Exception:
        prof, stale, unknown = None, False, None
    ok = bool(prof and prof.get("promoted") and prof.get("confidence") == "validated" and prof.get("recommended_model") == model_id and not stale)
    return {"overlay": ok, "profile": (TUNED / f"{model_id}.json").as_posix() if prof else None,
            "stale": None if unknown else stale, **({"host_unidentified": unknown} if unknown else {}), "fields": sorted((prof or {}).get("recommended_settings") or {}) if ok else []}


def _compare_next(record: dict[str, Any], targets: list[str], task: str | None) -> list[str]:
    """Caller hand-off after a comparison: pick the winner, tune it if needed, then plan with it."""
    win = record.get("winner")
    if not win:
        return [f"No CI winner: the models tie on these cells. Choose by cost and licence, or add cells: ./art tune --compare {' '.join(targets)} --style STYLE"]
    pick = record["plan_pickup"].get(win, {})
    steps = []
    if not pick.get("overlay"):
        steps.append(f"./art tune {win} --plan-only  # no promoted profile yet: tune the winner's settings first")
    steps.append(f"./art plan '{{\"goal\":\"GOAL\",\"model\":\"{win}\"}}' --brief  # tuned_overlays lists any promoted profile fields it applies")
    return steps


def describe() -> dict[str, Any]:
    import tune_tasks

    return {
        "ok": True,
        "command": "./art tune TARGET [--base MODEL] [--plan-only] [--check-drift] [--reproduce] [--validate-tuner] [--task BLOCK] [--refs IMAGE ...] [--max-gpu-minutes 15] [--priority 1]; ./art tune --compare A B [C ...] [--style S] [--task BLOCK]; ./art tune --sweep SPEC --out DIR",
        "task_blocks": sorted(tune_tasks.TASKS),
        "caller_flow": ["./art models --for GOAL  (shortlist)", "./art tune --compare A B C --plan-only, then without --plan-only", "./art tune WINNER  (settings)", "./art plan  (tuned_overlays)"],
        "stages": [
            "1. CPU priors from civitai.priors() + checked-in Civitai single-pass distributions + local profiles",
            "2. Target-specific candidate planner + honest GPU-minute & VRAM predictor (--plan-only stops here)",
            "3. Grouped 8-style shared-validation successive-halving bench (0 model swaps mid-group, validated checks only)",
            "4. Case-clustered paired bootstrap 95% CI + sign-test promotion rule writing data/artpipe/models/tuned/<target>.json",
            "5. Fast pinned-seed canary drift detector (--check-drift)",
        ],
        "validated_measures": tune_metrics.VALIDATED_LIMITS,
        "refs": {
            "use": "./art tune TARGET --refs IMAGE [IMAGE ...] [--refs-prompt TEXT]; Klein and SDXL candidates only; stored as tuned/<target>__refs.json, never the general profile",
            "decides_by": "render health only",
            "advisory_measures": {
                "likeness": "DINOv3 cosine and Oklab distance to the cell's own reference, recorded per cell as advisory checks and in likeness_control. "
                            "It picked the right reference for 74% of renders (below the 90% bar), so it never gates a cell or a promotion. Use references that differ.",
                "siglip_match": "likeness_control.siglip reports SigLIP so400m render-to-reference match (tune_metrics.siglip_reference_match). "
                                "On its bench it fails 7.8% of own pairs and catches 98-99% of wrong references, "
                                "and tune_metrics.siglip_set_consistency fails 6.4% of same-subject batches and catches 94-98% of intruders; "
                                "scope: " + tune_metrics.SIGLIP_SCOPE + ". Reported only: the --refs pass limit and promotion do not use it. "
                                "Weights: ./art install --component siglip-so400m.",
            },
        },
        "advisory_measures": {
            "subject_set_consistency": "tune_metrics.subject_set_consistency: identity only, weakest member below 0.569 DINOv3 CLS cosine flags a batch. "
                                       "Catches 96.5% of other-subject-other-style members but 79.4% of same-style ones (below the 90% bar); nothing gates on it.",
            "style_encoders": "none adopted: CSD, SigLIP and VGG19 Gram caught 9-36% of planted other-style images at 10% false-fail",
        },
    }

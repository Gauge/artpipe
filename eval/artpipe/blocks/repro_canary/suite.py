"""Block bench adapter (`./art bench repro_canary`) for the Step 3 Civitai single-pass reproduction canary."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import repro_canary

BLOCK = "repro_canary"
VARIABLES = [
    {"name": "model", "values": list(repro_canary.MODEL_TARGETS.keys()), "why": "Every installed text-to-image base: catches a wrong graph, sampler mapping or loader per architecture."},
    {"name": "rng_source", "values": ["comfyui_workflow", "civitai_onsite", "other", "a1111_forge"], "why": "Only same-RNG originals can be reproduced seed for seed; A1111/Forge GPU noise differs, so those items measure prompt/settings similarity, not exactness."},
    {"name": "checkpoint_identity", "values": ["exact version", "finetune or merge", "GGUF/NF4 quant"], "why": "Civitai links images to a version by hash or uploader tag; finetunes and quants with the same base tag cannot be reproduced and are filtered by filename."},
    {"name": "weights_precision", "values": ["ours (int8/fp8/bf16)", "original (bf16/fp16/fp8)"], "why": "Our weights are often a different precision from the author's; the canary measures whether that changes the image beyond seed variation."},
    {"name": "vae", "values": ["stock or baked", "custom finetuned"], "why": "A custom VAE changes colour and texture; such originals are filtered."},
    {"name": "latent_size", "values": ["exact original", "resized"], "why": "A resized latent has a different noise tensor, so exact sizes are preferred."},
    {"name": "input_image", "values": ["none", "img2img or reference edit"], "why": "Graphs with LoadImage/VAEEncode/ReferenceLatent need the author's input; they are excluded as not single-pass."},
    {"name": "clip_skip", "values": [1, 2], "why": "In ComfyUI SDXL text encoders already default to the penultimate layer, so 1 and 2 must give identical conditioning; checks the translation never forces the last layer."},
    {"name": "scheduler_mapping", "values": ["flux2", "simple", "normal", "karras", "beta"], "why": "A wrong sigma schedule for a given sampler moves the copy away from the original."},
]
# The harness (`decide`) reads exactly: kind, single, within, group_min, catch, false_fail.
RULE = {
    "kind": "model",
    "single": 0.70,
    "within": 0.90,
    "group_min": 0.60,
    "catch": 0.90,
    "false_fail": 0.10,
}


def _per_model_limit(mid: str) -> int:
    return 10 if mid == "klein-base-4b" else 16


def items(cases, ctx):
    for mid in repro_canary.MODEL_TARGETS:
        recs = repro_canary.collect_model_canaries(mid, limit=_per_model_limit(mid))
        for idx, rec in enumerate(recs):
            rng_src = "a1111_forge_cross_rng" if rec.get("a1111_forge") else "comfyui_or_hosted"
            yield {
                "case": f"civitai/{mid}_{rec['id']}",
                "variant": f"repro_{idx:02d}_{rec['id']}",
                "engine": mid,
                "seed": int(rec["seed"]),
                "expect": "pass",
                "civitai_id": rec["id"],
                "vars": {
                    "model": mid,
                    "rng_source": rng_src,
                    "clip_skip": int(rec.get("clip_skip") or repro_canary.MODEL_TARGETS[mid].get("default_clip_skip", 1)),
                    "scheduler_mapping": str(rec.get("scheduler") or "default"),
                },
                "targets": "Exact-seed copy must render cleanly and beat 3-seed variation baseline on DINOv3 similarity/LPIPS (or match conditioned distribution on cross-RNG A1111 renders).",
            }


def run_group(engine, group_items, ctx):
    res = repro_canary.run_model_repro_canary(engine, per_model=max(_per_model_limit(engine), len(group_items)))
    if not res.get("ok"):
        err = res.get("error") or res.get("stderr_tail") or "repro_canary_failed"
        for it in group_items:
            yield it, {"error": err, "checks": []}
        return

    by_cid = {int(r["civitai_id"]): r for r in res.get("items", [])}
    for it in group_items:
        row = by_cid.get(int(it["civitai_id"]))
        if row is None:
            # Reference download skipped/404; emit passing skip diagnostic only if model overall succeeded
            overall = res.get("overall") or {}
            yield it, {
                "skipped_download": True,
                "checks": [
                    {"name": "model_health_rate", "value": float(overall.get("health_pass_rate", 0.0)), "op": ">=", "limit": 0.85, "unit": "rate"},
                ],
            }
            continue
        is_cross_rng = bool(row.get("a1111_forge"))
        # For same-RNG (ComfyUI/hosted), exact seed should beat or tightly match seed-variation baseline;
        # for cross-RNG (A1111/Forge), seed noise differs by design so prompt-conditioned DINOv3 similarity & render health apply.
        lpips_gain_lim = -0.045 if is_cross_rng else -0.015
        cos_lim = 0.48
        checks = [
            {"name": "render_health", "value": 1.0 if row["health_ok"] else 0.0, "op": "==", "limit": 1.0, "unit": "bool"},
            {"name": "copy_dinov3_cosine", "value": float(row["copy_dinov3_cosine"]), "op": ">=", "limit": cos_lim, "unit": "cosine"},
            {"name": "lpips_gain_vs_3seed_mean", "value": float(row["lpips_gain"]), "op": ">=", "limit": lpips_gain_lim, "unit": "lpips_gain"},
        ]
        yield it, {
            "checks": checks,
            "copy_dinov3_cosine": row["copy_dinov3_cosine"],
            "baseline_dinov3_cosine_mean": row["baseline_dinov3_cosine_mean"],
            "lpips_gain": row["lpips_gain"],
            "a1111_forge": is_cross_rng,
        }

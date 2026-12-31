"""Civitai public-API image survey and reaction-weighted settings mining (CPU only).

Reactions score = like + heart + 0.5 x laugh + 0.5 x cry (REACTION_WEIGHTS; comments, collections and tips are not counted).
Uses `civitai_cache` (`data/artpipe/civitai/`) to fetch top-reacted SFW (`nsfw=None`) images
across major 2D model families, storing only generation metadata, stats, image URLs and hashes
(zero image downloads). Parses both A1111/Forge/On-Site metadata and embedded ComfyUI node
graphs (`meta["comfy"]`) to measure:
  1. Metadata completeness, single-pass vs multi-pass (hires fix, ADetailer, upscalers,
     inpainting), generator tool share (ComfyUI embedded workflow vs A1111/Forge vs hosted),
     and LoRA prevalence.
  2. Reaction-weighted distributions of steps, CFG, normalized ComfyUI (sampler, scheduler),
     resolution, CLIP skip, VAE, LoRA count/weight, prompt style (tags vs sentences vs hybrid),
     prompt emphasis syntax, and negative prompt usage.

Note on seeds: A1111/Forge (CPU or custom RNG noise, normalized prompt emphasis) and ComfyUI
(GPU/CPU PyTorch `torch.randn` per latent tensor, unnormalized emphasis) produce completely
different initial noise tensors for identical numeric seeds.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import civitai_cache

SURVEY_SCHEMA = "artpipe.civitai_survey/1"
DEFAULTS_SCHEMA = "artpipe.civitai_mined_settings/1"

# Model families surveyed: either a Civitai `baseModels` filter or explicit `modelVersionId` list
# (because Civitai's `/api/v1/images?modelId=...` endpoint ignores `sort=Most Reactions`, whereas
# `baseModels=...` and `modelVersionId=...` sort properly by reaction count).
FAMILIES: list[dict[str, Any]] = [
    {
        "id": "sdxl_base",
        "label": "SDXL 1.0 Official Base",
        "artpipe_models": ["sdxl"],
        "query_kind": "modelVersionIds",
        "model_ids": [101055],
        "version_ids": [128078, 126601],  # SD XL v1.0 VAE fix, v1.0
        "target": 400,
    },
    {
        "id": "sdxl_ecosystem",
        "label": "SDXL 1.0 Community Checkpoints",
        "artpipe_models": ["sdxl"],
        "query_kind": "baseModels",
        "base_models": ["SDXL 1.0"],
        "target": 400,
    },
    {
        "id": "illustrious",
        "label": "Illustrious XL",
        "artpipe_models": ["illustrious-xl-v11", "hassaku-xl-illustrious-v34"],
        "query_kind": "baseModels",
        "base_models": ["Illustrious"],
        "target": 400,
    },
    {
        "id": "noobai",
        "label": "NoobAI XL",
        "artpipe_models": ["noobai-xl-v11"],
        "query_kind": "baseModels",
        "base_models": ["NoobAI"],
        "target": 400,
    },
    {
        "id": "pony",
        "label": "Pony Diffusion V6 XL",
        "artpipe_models": [],
        "query_kind": "baseModels",
        "base_models": ["Pony"],
        "target": 400,
    },
    {
        "id": "animagine",
        "label": "Animagine XL (v3.0/v3.1/v4.0)",
        "artpipe_models": ["animagine"],
        "query_kind": "modelVersionIds",
        "model_ids": [260267, 1188071],
        "version_ids": [403131, 293564, 1408658, 1337429, 1409042],
        "target": 400,
    },
    {
        "id": "flux1_dev",
        "label": "FLUX.1 Dev",
        "artpipe_models": ["flux1"],
        "query_kind": "baseModels",
        "base_models": ["Flux.1 D"],
        "target": 400,
    },
    {
        "id": "flux1_schnell",
        "label": "FLUX.1 Schnell",
        "artpipe_models": [],
        "query_kind": "baseModels",
        "base_models": ["Flux.1 S"],
        "target": 400,
    },
    {
        "id": "klein_4b",
        "label": "FLUX.2 Klein 4B (Distilled)",
        "artpipe_models": ["klein", "klein-bf16", "klein-bf16-local"],
        "query_kind": "baseModels",
        "base_models": ["Flux.2 Klein 4B"],
        "target": 400,
    },
    {
        "id": "klein_4b_base",
        "label": "FLUX.2 Klein 4B Base (Undistilled)",
        "artpipe_models": ["klein-base-4b"],
        "query_kind": "baseModels",
        "base_models": ["Flux.2 Klein 4B-base"],
        "target": 400,
    },
    {
        "id": "klein_9b",
        "label": "FLUX.2 Klein 9B (Distilled)",
        "artpipe_models": ["klein-9b"],
        "query_kind": "baseModels",
        "base_models": ["Flux.2 Klein 9B"],
        "target": 400,
    },
    {
        "id": "klein_9b_base",
        "label": "FLUX.2 Klein 9B Base (Undistilled)",
        "artpipe_models": [],
        "query_kind": "baseModels",
        "base_models": ["Flux.2 Klein 9B-base"],
        "target": 400,
    },
    {
        "id": "qwen_image",
        "label": "Qwen-Image (Text-to-Image)",
        "artpipe_models": [],
        "query_kind": "modelVersionIds",
        "model_ids": [1864281, 2268063],
        "version_ids": [2110043, 2113658, 2552908, 2552957],
        "target": 400,
    },
    {
        "id": "qwen_edit",
        "label": "Qwen-Image-Edit (incl. 2509 & 2511)",
        "artpipe_models": ["qwenedit", "qwenedit-lightning8"],
        "query_kind": "modelVersionIds",
        "model_ids": [1884704, 1981702, 2247803],
        "version_ids": [2133258, 2133537, 2246482, 2245830, 2532694, 2530417, 2558804],
        "is_edit_family": True,
        "target": 400,
    },
    {
        "id": "zimage_turbo",
        "label": "Z-Image Turbo",
        "artpipe_models": ["zimage"],
        "query_kind": "baseModels",
        "base_models": ["ZImageTurbo"],
        "target": 400,
    },
    {
        "id": "anima",
        "label": "Anima",
        "artpipe_models": ["anime"],
        "query_kind": "baseModels",
        "base_models": ["Anima"],
        "target": 400,
    },
    {
        "id": "krea2_turbo",
        "label": "Krea 2 Turbo",
        "artpipe_models": ["krea2"],
        "query_kind": "baseModels",
        "base_models": ["Krea 2 Turbo"],
        "target": 400,
    },
    {
        "id": "chroma",
        "label": "Chroma",
        "artpipe_models": ["chroma"],
        "query_kind": "baseModels",
        "base_models": ["Chroma"],
        "target": 400,
    },
    {
        "id": "sd15",
        "label": "SD 1.5",
        "artpipe_models": ["sd15"],
        "query_kind": "baseModels",
        "base_models": ["SD 1.5"],
        "target": 400,
    },
]

_LORA_TAG_RE = re.compile(r"<(?:lora|lyco):([^:>]+):([+-]?\d+(?:\.\d+)?)(?::[^>]+)?>", re.IGNORECASE)
_EMPHASIS_RE = re.compile(r"\([^()]+\s*:\s*\d+(?:\.\d+)?\)|\(\([^()]+\)\)|\[[^\[\]]+\]")
_SIZE_RE = re.compile(r"^\s*(\d{2,5})\s*x\s*(\d{2,5})\s*$", re.IGNORECASE)

# Map A1111/Forge/Civitai sampler + schedule strings to ComfyUI `(sampler_name, scheduler)`.
_SAMPLER_ALIASES: dict[str, tuple[str, str | None]] = {
    "euler a": ("euler_ancestral", "normal"),
    "euler_a": ("euler_ancestral", "normal"),
    "euler ancestral": ("euler_ancestral", "normal"),
    "euler_ancestral": ("euler_ancestral", None),
    "euler": ("euler", None),
    "euler cfg++": ("euler_cfg_pp", None),
    "euler_cfg_pp": ("euler_cfg_pp", None),
    "euler a cfg++": ("euler_ancestral_cfg_pp", None),
    "euler ancestral cfg++": ("euler_ancestral_cfg_pp", None),
    "euler_ancestral_cfg_pp": ("euler_ancestral_cfg_pp", None),
    "heun": ("heun", None),
    "heunpp2": ("heunpp2", None),
    "lms": ("lms", None),
    "dpm2": ("dpm_2", None),
    "dpm2 a": ("dpm_2_ancestral", None),
    "dpm++ 2s a": ("dpmpp_2s_ancestral", None),
    "dpm++ 2s ancestral": ("dpmpp_2s_ancestral", None),
    "dpmpp_2s_ancestral": ("dpmpp_2s_ancestral", None),
    "dpm++ 2s a cfg++": ("dpmpp_2s_ancestral_cfg_pp", None),
    "dpm++ 2s ancestral cfg++": ("dpmpp_2s_ancestral_cfg_pp", None),
    "dpmpp_2s_ancestral_cfg_pp": ("dpmpp_2s_ancestral_cfg_pp", None),
    "dpm++ 2m": ("dpmpp_2m", None),
    "dpm++ 2m trailing": ("dpmpp_2m", "sgm_uniform"),
    "dpmpp_2m": ("dpmpp_2m", None),
    "dpm++ 2m cfg++": ("dpmpp_2m_cfg_pp", None),
    "dpmpp_2m_cfg_pp": ("dpmpp_2m_cfg_pp", None),
    "dpm++ sde": ("dpmpp_sde", None),
    "dpmpp_sde": ("dpmpp_sde", None),
    "dpm++ sde gpu": ("dpmpp_sde_gpu", None),
    "dpmpp_sde_gpu": ("dpmpp_sde_gpu", None),
    "dpm++ 2m sde": ("dpmpp_2m_sde", None),
    "dpmpp_2m_sde": ("dpmpp_2m_sde", None),
    "dpm++ 2m sde gpu": ("dpmpp_2m_sde_gpu", None),
    "dpmpp_2m_sde_gpu": ("dpmpp_2m_sde_gpu", None),
    "dpm++ 2m sde heun": ("dpmpp_2m_sde", None),
    "dpm++ 3m sde": ("dpmpp_3m_sde", None),
    "dpmpp_3m_sde": ("dpmpp_3m_sde", None),
    "dpm++ 3m sde gpu": ("dpmpp_3m_sde_gpu", None),
    "ddim": ("ddim", None),
    "uni_pc": ("uni_pc", None),
    "unipc": ("uni_pc", None),
    "uni_pc_bh2": ("uni_pc_bh2", None),
    "lcm": ("lcm", "sgm_uniform"),
    "deis": ("deis", None),
    "ipndm": ("ipndm", None),
    "ipndm_v": ("ipndm_v", None),
    "res_multistep": ("res_multistep", None),
    "res_2s": ("res_2s", None),
    "er_sde": ("er_sde", None),
    "seeds_2": ("er_sde", None),
    "seeds_3": ("er_sde", None),
    "gradient_estimation": ("gradient_estimation", None),
}

_SCHEDULER_SUFFIXES: list[tuple[str, str]] = [
    ("exponential", "exponential"),
    ("sgm uniform", "sgm_uniform"),
    ("sgm_uniform", "sgm_uniform"),
    ("ddim_uniform", "ddim_uniform"),
    ("kl optimal", "kl_optimal"),
    ("kl_optimal", "kl_optimal"),
    ("align your steps", "ays"),
    ("karras", "karras"),
    ("simple", "simple"),
    ("normal", "normal"),
    ("uniform", "sgm_uniform"),
    ("bong_tangent", "bong_tangent"),
    ("beta", "beta"),
    ("linear_quadratic", "linear_quadratic"),
]

_SAMPLER_NODES = frozenset({
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "SamplerCustomAdvanced",
    "KSampler (Efficient)",
    "KSampler Adv. (Efficient)",
    "FaceDetailer",
    "DetailerForEach",
    "DetailerForEachPipe",
    "UltimateSDUpscale",
    "UltimateSDUpscaleNoUpscale",
})


# Owner-set weights: likes and hearts count fully, laughs and cries half; comments, collections and tips are not counted.
REACTION_WEIGHTS = {"likeCount": 1.0, "heartCount": 1.0, "laughCount": 0.5, "cryCount": 0.5}


def reaction_total(stats: dict[str, Any] | None) -> int:
    if not isinstance(stats, dict):
        return 0
    return int(round(sum(w * int(stats.get(k) or 0) for k, w in REACTION_WEIGHTS.items())))


def normalize_sampler_scheduler(raw_sampler: Any, raw_scheduler: Any = None) -> tuple[str | None, str | None]:
    """Translate A1111/Forge/ComfyUI sampler + schedule strings to ComfyUI `(sampler_name, scheduler)`."""
    if not raw_sampler or not isinstance(raw_sampler, str):
        return None, None
    s = raw_sampler.strip().lower()
    if s in ("undefined", "null", "none", "unknown", "n/a", ""):
        return None, None
    sched = raw_scheduler.strip().lower() if isinstance(raw_scheduler, str) and raw_scheduler.strip() else None
    if sched in ("automatic", "auto", "default", "none", "undefined", "null", "unknown", ""):
        sched = None
    if sched:
        for suf, mapped in _SCHEDULER_SUFFIXES:
            if sched == suf:
                sched = mapped
                break

    # Strip trailing scheduler suffix from combined A1111/ComfyUI names like "DPM++ 2M Karras",
    # "Euler beta", "res_multistep_simple", or "dpm++_2m_sgm_uniform".
    for suf, mapped_sched in _SCHEDULER_SUFFIXES:
        for sep in (" ", "_"):
            if s.endswith(sep + suf):
                s = s[: -(len(suf) + 1)].strip()
                if sched is None:
                    sched = mapped_sched
                break
        else:
            continue
        break

    s = re.sub(r"\s+", " ", s)
    s_spaced = re.sub(r"\s+", " ", s.replace("_", " ")).strip()
    for key in (s, s_spaced):
        if key in _SAMPLER_ALIASES:
            base_samp, implied_sched = _SAMPLER_ALIASES[key]
            return base_samp, sched or implied_sched or "normal"
    # Already a snake_case ComfyUI sampler
    cleaned = s.replace(" ", "_")
    return cleaned, sched or "normal"


def classify_prompt_style(prompt: str | None) -> str | None:
    """Classify a positive prompt into `'tags'`, `'sentences'`, or `'hybrid'`."""
    if not prompt or not isinstance(prompt, str):
        return None
    clean = _LORA_TAG_RE.sub(" ", prompt).strip()
    clean = re.sub(r"\s+", " ", clean)
    if not clean:
        return None

    booru_markers = bool(re.search(
        r"\b(1girl|1boy|2girls|solo|masterpiece|best quality|absurdres|very aesthetic|newest|highres|"
        r"looking_at_viewer|looking at viewer|simple_background|simple background|score_9|score_8_up)\b",
        clean,
        re.IGNORECASE,
    ))
    underscore_tags = len(re.findall(r"\b[a-z0-9]+_[a-z0-9_]+\b", clean.lower()))
    comma_parts = [p.strip() for p in clean.split(",") if p.strip()]
    words = clean.split()
    total_words = len(words)
    if total_words == 0:
        return None

    short_clauses = sum(1 for p in comma_parts if len(p.split()) <= 4)
    long_clauses = sum(1 for p in comma_parts if len(p.split()) >= 7)
    sentence_periods = len(re.findall(r"[A-Za-z]{3,}\.\s+[A-Z]", clean))
    function_words = len(re.findall(r"\b(the|a|an|with|wearing|standing|sitting|in|on|under|behind|through|while|her|his|their|is|are)\b", clean.lower()))
    fn_share = function_words / max(1, total_words)

    is_tag_heavy = (len(comma_parts) >= 5 and short_clauses / max(1, len(comma_parts)) >= 0.65) or underscore_tags >= 3 or (booru_markers and long_clauses == 0 and sentence_periods == 0)
    is_prose_heavy = sentence_periods >= 1 or (long_clauses >= 1 and fn_share >= 0.12) or (len(comma_parts) <= 3 and total_words >= 8 and fn_share >= 0.10)

    if is_tag_heavy and is_prose_heavy:
        return "hybrid"
    if is_tag_heavy:
        return "tags"
    if is_prose_heavy:
        return "sentences"
    # Fallback by mean words per comma segment
    mean_clause_words = total_words / max(1, len(comma_parts))
    return "tags" if (len(comma_parts) >= 4 and mean_clause_words <= 3.5) else "sentences"


def _unwrap_meta(raw_meta: Any) -> dict[str, Any] | None:
    if not isinstance(raw_meta, dict) or not raw_meta:
        return None
    inner = raw_meta.get("meta")
    if isinstance(inner, dict) and inner:
        return inner
    return raw_meta


def _parse_comfy_payload(comfy_val: Any) -> dict[str, Any] | None:
    if isinstance(comfy_val, str):
        text = comfy_val.strip()
        if not text.startswith("{"):
            return None
        try:
            comfy_val = json.loads(text)
        except ValueError:
            return None
    if not isinstance(comfy_val, dict):
        return None
    prompt_graph = comfy_val.get("prompt")
    if isinstance(prompt_graph, dict) and any(isinstance(v, dict) and "class_type" in v for v in prompt_graph.values()):
        return {"prompt": prompt_graph, "workflow": comfy_val.get("workflow")}
    if any(isinstance(v, dict) and "class_type" in v for v in comfy_val.values()):
        return {"prompt": comfy_val, "workflow": None}
    if isinstance(comfy_val.get("nodes"), list):
        return {"prompt": None, "workflow": comfy_val}
    return None


def _extract_from_comfy_graph(prompt_graph: dict[str, Any]) -> dict[str, Any]:
    """Extract sampling parameters, texts, models, LoRAs, CLIP skip, VAE, and multi-pass flags from a ComfyUI API prompt dict."""
    nodes = {str(k): v for k, v in prompt_graph.items() if isinstance(v, dict) and "class_type" in v}

    def resolve_scalar(val: Any, depth: int = 0) -> Any:
        if depth > 8:
            return None
        if isinstance(val, list) and len(val) == 2 and str(val[0]) in nodes:
            src = nodes[str(val[0])]
            inp = src.get("inputs") or {}
            ct = str(src.get("class_type", ""))
            for key in ("text", "string", "prompt", "value", "seed", "noise_seed", "steps", "cfg", "sampler_name", "scheduler", "width", "height"):
                if key in inp and not isinstance(inp[key], list):
                    return inp[key]
            for v in inp.values():
                if isinstance(v, (str, int, float)) and not isinstance(v, bool):
                    if "Text" in ct or "String" in ct or "Primitive" in ct or "Seed" in ct:
                        return v
            for v in inp.values():
                if isinstance(v, list):
                    got = resolve_scalar(v, depth + 1)
                    if got is not None:
                        return got
            return None
        return val

    sampler_nodes = []
    has_detailer = False
    has_upscaler = False
    has_inpaint = False
    has_ref_edit = False
    has_image_input = False
    has_vae_encode = False
    loras: list[tuple[str, float]] = []
    models: list[str] = []
    vaes: list[str] = []
    clip_skip: int | None = None
    shift: float | None = None
    latent_size: tuple[int, int] | None = None

    for nid, nd in nodes.items():
        ct = str(nd.get("class_type", ""))
        ctl = ct.lower()
        inp = nd.get("inputs") or {}
        if ct in _SAMPLER_NODES or ("sampler" in ctl and "select" not in ctl):
            sampler_nodes.append((nid, ct, inp))
        if "detailer" in ctl or "bboxdetector" in ctl or "ultralyticsdetector" in ctl:
            has_detailer = True
        if ("upscale" in ctl and "loader" not in ctl) or ct in ("UltimateSDUpscale", "LatentUpscale", "LatentUpscaleBy", "ImageUpscaleWithModel"):
            has_upscaler = True
        if "inpaint" in ctl or ct in ("SetLatentNoiseMask", "VAEEncodeForInpaint", "InpaintModelConditioning"):
            has_inpaint = True
        if ct in ("ReferenceLatent", "TextEncodeQwenImageEditPlus", "FluxKontextMultiReferenceLatentMethod"):
            has_ref_edit = True
        if ct in ("VAEEncode", "VAEEncodeTiled"):
            has_vae_encode = True
        if ct in ("LoadImage", "LoadImageMask", "LoadImageFromUrl", "Image Load", "LoadImageFromPath") or ct.startswith("LoadImage"):
            has_image_input = True
        if "loraloader" in ctl or "lora" in ctl:
            lname = inp.get("lora_name") or inp.get("lora")
            if isinstance(lname, str) and lname and lname.lower() != "none":
                w = inp.get("strength_model", inp.get("weight", 1.0))
                loras.append((lname, float(w) if isinstance(w, (int, float)) else 1.0))
            # rgthree Power Lora Loader stores lora_1, lora_2 dicts
            for k, v in inp.items():
                if k.startswith("lora_") and isinstance(v, dict) and v.get("on") and v.get("lora"):
                    loras.append((str(v["lora"]), float(v.get("strength", 1.0))))
        if ct in ("CheckpointLoaderSimple", "UNETLoader", "UnetLoaderGGUF", "DiffusionModelLoader"):
            mname = inp.get("ckpt_name") or inp.get("unet_name") or inp.get("model_name")
            if isinstance(mname, str) and mname:
                models.append(mname)
        if ct == "VAELoader" and isinstance(inp.get("vae_name"), str):
            vaes.append(inp["vae_name"])
        if ct == "CLIPSetLastLayer" and isinstance(inp.get("stop_at_clip_layer"), int):
            clip_skip = abs(int(inp["stop_at_clip_layer"]))
        if ct in ("ModelSamplingAuraFlow", "ModelSamplingSD3", "ModelSamplingFlux") and isinstance(inp.get("shift"), (int, float)):
            shift = float(inp["shift"])
        if "emptylatent" in ctl or "emptysd3latent" in ctl or "emptyflux2latent" in ctl or "emptyqwenimagelatent" in ctl:
            w, h = resolve_scalar(inp.get("width")), resolve_scalar(inp.get("height"))
            if isinstance(w, int) and isinstance(h, int) and w >= 64 and h >= 64:
                latent_size = (w, h)

    seed = steps = cfg = sampler = scheduler = pos_text = neg_text = denoise = None
    if sampler_nodes:
        # Pick primary base pass (first KSampler / SamplerCustomAdvanced with denoise == 1.0 or first overall)
        primary = sampler_nodes[0]
        for cand in sampler_nodes:
            d_val = cand[2].get("denoise")
            if d_val in (1, 1.0, None):
                primary = cand
                break
        _, pct, pinp = primary
        s_val = resolve_scalar(pinp.get("seed", pinp.get("noise_seed")))
        if isinstance(s_val, list) and len(s_val) == 2 and str(s_val[0]) in nodes:
            noise_nd = nodes[str(s_val[0])].get("inputs") or {}
            s_val = resolve_scalar(noise_nd.get("noise_seed", noise_nd.get("seed")))
        if "noise" in pinp and isinstance(pinp["noise"], list) and str(pinp["noise"][0]) in nodes:
            noise_nd = nodes[str(pinp["noise"][0])].get("inputs") or {}
            s_val = resolve_scalar(noise_nd.get("noise_seed", noise_nd.get("seed")))
        if isinstance(s_val, (int, float)) and not isinstance(s_val, bool):
            seed = int(s_val)

        st_val = resolve_scalar(pinp.get("steps"))
        if st_val is None and "sigmas" in pinp and isinstance(pinp["sigmas"], list) and str(pinp["sigmas"][0]) in nodes:
            sig_nd = nodes[str(pinp["sigmas"][0])]
            sig_inp = sig_nd.get("inputs") or {}
            st_val = resolve_scalar(sig_inp.get("steps"))
            if scheduler is None:
                scheduler = sig_inp.get("scheduler") or sig_nd.get("class_type", "").replace("Scheduler", "").lower()
        if isinstance(st_val, (int, float)) and int(st_val) > 0:
            steps = int(st_val)

        c_val = resolve_scalar(pinp.get("cfg"))
        if c_val is None and "guider" in pinp and isinstance(pinp["guider"], list) and str(pinp["guider"][0]) in nodes:
            g_nd = nodes[str(pinp["guider"][0])]
            g_inp = g_nd.get("inputs") or {}
            c_val = resolve_scalar(g_inp.get("cfg"))
            if c_val is None and g_nd.get("class_type") == "BasicGuider":
                c_val = 1.0
            if pos_text is None and "conditioning" in g_inp:
                pos_text = resolve_scalar(g_inp["conditioning"])
            if pos_text is None and "positive" in g_inp:
                pos_text = resolve_scalar(g_inp["positive"])
            if neg_text is None and "negative" in g_inp:
                neg_text = resolve_scalar(g_inp["negative"])
        if isinstance(c_val, (int, float)):
            cfg = float(c_val)

        samp_val = resolve_scalar(pinp.get("sampler_name"))
        if samp_val is None and "sampler" in pinp and isinstance(pinp["sampler"], list) and str(pinp["sampler"][0]) in nodes:
            ks_nd = nodes[str(pinp["sampler"][0])].get("inputs") or {}
            samp_val = resolve_scalar(ks_nd.get("sampler_name"))
        if isinstance(samp_val, str):
            sampler = samp_val

        sched_val = resolve_scalar(pinp.get("scheduler"))
        if isinstance(sched_val, str):
            scheduler = sched_val

        if pos_text is None and "positive" in pinp:
            pos_text = resolve_scalar(pinp["positive"])
        if neg_text is None and "negative" in pinp:
            neg_text = resolve_scalar(pinp["negative"])
        d_raw = resolve_scalar(pinp.get("denoise"))
        if isinstance(d_raw, (int, float)):
            denoise = float(d_raw)

    # A graph with several different guidance values does not say which one the first pass had.
    guided = {resolve_scalar((node.get("inputs") or {}).get("guidance")) for node in nodes.values()
              if node.get("class_type") in ("FluxGuidance", "CLIPTextEncodeFlux")}
    guided = {float(value) for value in guided if isinstance(value, (int, float)) and not isinstance(value, bool)}
    has_hires = len(sampler_nodes) > 1 and not has_detailer
    return {
        "guidance": guided.pop() if len(guided) == 1 else None,
        "sampler_passes": len(sampler_nodes),
        "seed": seed,
        "steps": steps,
        "cfg": cfg,
        "sampler": sampler,
        "scheduler": scheduler,
        "prompt": pos_text if isinstance(pos_text, str) else None,
        "negative": neg_text if isinstance(neg_text, str) else None,
        "denoise": denoise,
        "clip_skip": clip_skip,
        "shift": shift,
        "latent_size": latent_size,
        "models": models,
        "vaes": vaes,
        "loras": loras,
        "has_hires": has_hires,
        "has_detailer": has_detailer,
        "has_upscaler": has_upscaler,
        "has_inpaint": has_inpaint,
        "has_ref_edit": has_ref_edit,
        "has_image_input": has_image_input,
        "has_img2img": has_image_input and has_vae_encode,
    }


def _checkpoint_hash(meta: dict[str, Any], resources: list[dict[str, Any]]) -> str | None:
    """Short checkpoint hash (AutoV2, the first 10 hex digits of SHA-256) when the metadata records one."""
    cands = [meta.get("Model hash")]
    if isinstance(meta.get("hashes"), dict):
        cands.append(meta["hashes"].get("model"))
    cands.extend(r.get("hash") for r in resources if r.get("type") in ("model", "checkpoint"))
    for c in cands:
        if isinstance(c, str) and re.fullmatch(r"[0-9a-fA-F]{8,64}", c.strip()):
            return c.strip().lower()[:10]
    return None


def parse_image_record(item: dict[str, Any], *, is_edit_family: bool = False) -> dict[str, Any]:
    """Normalize one Civitai `/api/v1/images` item into structured survey and settings fields."""
    meta = _unwrap_meta(item.get("meta"))
    reactions = reaction_total(item.get("stats"))
    img_w = item.get("width")
    img_h = item.get("height")

    if not meta:
        return {
            "id": item.get("id"),
            "url": item.get("url"),
            "hash": item.get("hash"),
            "baseModel": item.get("baseModel"),
            "reactions": reactions,
            "has_meta": False,
            "complete_meta": False,
            "tool": "none",
            "comfy_workflow": False,
            "a1111_forge": False,
            "is_forge": False,
            "civitai_onsite": False,
            "single_pass": False,
            "has_hires": False,
            "has_adetailer": False,
            "has_upscaler": False,
            "has_inpaint": False,
            "uses_lora": False,
            "lora_count": 0,
            "loras": [],
            "all_resources": [],
        }

    comfy_parsed = _parse_comfy_payload(meta.get("comfy") or meta.get("extraMetadata") or meta.get("workflow"))
    comfy_info = (
        _extract_from_comfy_graph(comfy_parsed["prompt"])
        if (comfy_parsed and isinstance(comfy_parsed.get("prompt"), dict))
        else {}
    )
    has_comfy_workflow = comfy_parsed is not None

    version_str = str(meta.get("Version") or meta.get("Software") or meta.get("App") or "").strip()
    v_low = version_str.lower()
    is_forge = bool(re.match(r"^f\d", v_low)) or "forge" in v_low
    is_a1111_ver = bool(re.match(r"^v?\d+\.\d+", v_low)) or "automatic1111" in v_low or "sd.next" in v_low
    has_a1111_keys = any(
        k in meta
        for k in (
            "Schedule type", "Model hash", "Hires upscale", "Hires upscaler", "ADetailer model",
            "Mask blur", "RNG", "Diffusion in Low Bits", "Module 1", "Emphasis",
        )
    )
    is_onsite = (
        not has_comfy_workflow
        and not is_forge
        and not is_a1111_ver
        and not has_a1111_keys
        and ("ecosystem" in meta or ("civitaiResources" in meta and "Created Date" in meta and "Size" not in meta))
    )
    is_a1111_forge = (not has_comfy_workflow) and (is_forge or is_a1111_ver or (has_a1111_keys and not is_onsite))

    if has_comfy_workflow:
        tool = "comfyui_workflow"
    elif is_a1111_forge:
        tool = "forge" if is_forge else "a1111"
    elif is_onsite:
        tool = "civitai_onsite"
    else:
        tool = "other"

    # Extract core generation settings (meta top-level first, falling back to ComfyUI graph)
    prompt = meta.get("prompt") if isinstance(meta.get("prompt"), str) and meta.get("prompt").strip() else comfy_info.get("prompt")
    negative = meta.get("negativePrompt") if isinstance(meta.get("negativePrompt"), str) else comfy_info.get("negative")

    seed = meta.get("seed")
    if isinstance(seed, str) and seed.strip().lstrip("-").isdigit():
        seed = int(seed.strip())
    elif not isinstance(seed, int) or isinstance(seed, bool):
        seed = comfy_info.get("seed")

    steps = meta.get("steps")
    if isinstance(steps, str) and steps.strip().isdigit():
        steps = int(steps.strip())
    elif not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        steps = comfy_info.get("steps")

    cfg = meta.get("cfgScale", meta.get("cfg"))
    if isinstance(cfg, str):
        try:
            cfg = float(cfg.strip())
        except ValueError:
            cfg = None
    if not isinstance(cfg, (int, float)) or isinstance(cfg, bool) or not math.isfinite(float(cfg)):
        cfg = comfy_info.get("cfg")
    else:
        cfg = float(cfg)

    distilled_cfg = meta.get("Distilled CFG Scale")
    if isinstance(distilled_cfg, str):
        try:
            distilled_cfg = float(distilled_cfg.strip())
        except ValueError:
            distilled_cfg = None
    if distilled_cfg is None:
        distilled_cfg = comfy_info.get("guidance")

    raw_sampler = meta.get("sampler") or comfy_info.get("sampler")
    raw_scheduler = meta.get("Schedule type") or meta.get("scheduler") or comfy_info.get("scheduler")
    norm_sampler, norm_scheduler = normalize_sampler_scheduler(raw_sampler, raw_scheduler)

    # Generation size (before upscaling if Size / latent_size is recorded)
    gen_w, gen_h = None, None
    if isinstance(meta.get("Size"), str):
        m_sz = _SIZE_RE.match(meta["Size"])
        if m_sz:
            gen_w, gen_h = int(m_sz.group(1)), int(m_sz.group(2))
    if gen_w is None and isinstance(meta.get("width"), int) and isinstance(meta.get("height"), int):
        gen_w, gen_h = int(meta["width"]), int(meta["height"])
    if gen_w is None and comfy_info.get("latent_size"):
        gen_w, gen_h = comfy_info["latent_size"]
    if gen_w is None and isinstance(img_w, int) and isinstance(img_h, int):
        gen_w, gen_h = img_w, img_h

    # CLIP skip
    clip_skip = meta.get("clipSkip", meta.get("Clip skip"))
    if isinstance(clip_skip, str) and clip_skip.strip().lstrip("-").isdigit():
        clip_skip = abs(int(clip_skip.strip()))
    elif isinstance(clip_skip, int) and not isinstance(clip_skip, bool):
        clip_skip = abs(clip_skip)
    else:
        clip_skip = comfy_info.get("clip_skip")

    # VAE
    vae_name = meta.get("VAE")
    if not isinstance(vae_name, str) or not vae_name.strip():
        vaes_list = meta.get("vaes") or comfy_info.get("vaes") or []
        vae_name = vaes_list[0] if (isinstance(vaes_list, list) and vaes_list and isinstance(vaes_list[0], str)) else None

    # Model reference
    model_name = (
        meta.get("Model")
        or meta.get("Model hash")
        or ((meta.get("hashes") or {}).get("model") if isinstance(meta.get("hashes"), dict) else None)
        or (comfy_info.get("models") or [None])[0]
    )
    has_model_ref = bool(model_name) or bool(item.get("modelVersionIds")) or bool(meta.get("civitaiResources")) or bool(meta.get("resources"))

    # LoRA detection & weights (per-LoRA structured list + aggregate count/mean)
    lora_weights: list[float] = []
    lora_names: set[str] = set()
    lora_entries: list[dict[str, Any]] = []
    seen_lora_keys: set[str] = set()

    def _add_lora(name: str | None, weight: float | None = None, mvid: int | None = None, lhash: str | None = None) -> None:
        norm = Path(str(name)).stem.strip().lower() if name else (f"mvid:{mvid}" if mvid is not None else "")
        if not norm:
            return
        lora_names.add(norm)
        if isinstance(weight, (int, float)) and not isinstance(weight, bool) and math.isfinite(float(weight)):
            w_val: float | None = round(float(weight), 4)
            lora_weights.append(float(weight))
        else:
            w_val = None
        dedup_k = f"{mvid or ''}:{norm}"
        if dedup_k not in seen_lora_keys:
            seen_lora_keys.add(dedup_k)
            lora_entries.append({"name": norm, "modelVersionId": mvid, "hash": lhash, "weight": w_val})
        elif w_val is not None:
            for ent in lora_entries:
                if (ent["modelVersionId"] == mvid and mvid is not None) or ent["name"] == norm:
                    if ent["weight"] is None:
                        ent["weight"] = w_val

    hash_map = meta.get("hashes") if isinstance(meta.get("hashes"), dict) else {}
    if isinstance(prompt, str):
        for m_lora in _LORA_TAG_RE.finditer(prompt):
            lname = m_lora.group(1).strip()
            try:
                lw = float(m_lora.group(2))
            except ValueError:
                lw = None
            lh = hash_map.get(f"lora:{lname}") or hash_map.get(f"lora:{lname.lower()}")
            _add_lora(lname, lw, None, str(lh) if lh else None)
    all_resources: list[dict[str, Any]] = []
    seen_all_res: set[str] = set()
    for res_key in ("resources", "civitaiResources", "additionalResources"):
        res_list = meta.get(res_key)
        if isinstance(res_list, list):
            for r in res_list:
                if not isinstance(r, dict):
                    continue
                rtype = str(r.get("type") or "").lower()
                mvid = r.get("modelVersionId")
                mvid_i = int(mvid) if isinstance(mvid, int) and not isinstance(mvid, bool) else None
                rname = r.get("name") or r.get("modelName") or r.get("modelVersionName")
                w = r.get("weight", r.get("strength"))
                w_f = float(w) if isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(float(w)) else None
                rh = str(r.get("hash")) if r.get("hash") else None
                rk = f"{rtype}:{mvid_i or ''}:{str(rname or '').lower()}:{rh or ''}"
                if rk not in seen_all_res and (mvid_i is not None or rname or rh):
                    seen_all_res.add(rk)
                    all_resources.append({
                        "type": rtype or "unknown",
                        "name": str(rname) if rname else None,
                        "modelVersionId": mvid_i,
                        "hash": rh,
                        "weight": round(w_f, 4) if w_f is not None else None,
                    })
                if rtype in ("lora", "locon", "lycoris", "dora"):
                    _add_lora(str(rname) if rname else None, w_f, mvid_i, rh)
    for hk, hv in hash_map.items():
        if str(hk).lower().startswith(("lora:", "lyco:")):
            _add_lora(str(hk).split(":", 1)[1].strip(), None, None, str(hv) if hv else None)
    for k, v in meta.items():
        m_idx = re.match(r"^Lora_(\d+) Model name$", str(k))
        if m_idx and v:
            idx_s = m_idx.group(1)
            sw = meta.get(f"Lora_{idx_s} Strength model")
            lh = meta.get(f"Lora_{idx_s} Model hash")
            try:
                sw_f = float(sw) if sw is not None else None
            except (TypeError, ValueError):
                sw_f = None
            _add_lora(str(v), sw_f, None, str(lh) if lh else None)
        elif re.match(r"^AddNet Model \d+$", str(k)) and v:
            _add_lora(str(v), None, None, None)
    for cname, cw in comfy_info.get("loras") or []:
        _add_lora(cname, cw, None, None)

    uses_lora = len(lora_names) > 0

    # Multi-pass / Hires / ADetailer / Upscaler / Inpaint classification
    wf_tag = str(meta.get("workflow") or meta.get("process") or meta.get("Process") or "").lower()
    has_hires = (
        any(str(k).startswith("Hires ") for k in meta)
        or "hires" in wf_tag
        or bool(comfy_info.get("has_hires"))
    )
    has_adetailer = (
        any(str(k).startswith(("ADetailer", "Detailer", "Face restoration")) for k in meta)
        or bool(comfy_info.get("has_detailer"))
    )
    has_upscaler = (
        any(
            str(k) in ("Upscaler", "Ultimate SD upscale", "Postprocess upscale by", "Postprocess upscaler", "Tiled Diffusion")
            for k in meta
        )
        or "upscale" in wf_tag
        or bool(comfy_info.get("has_upscaler"))
        or (
            not has_hires
            and gen_w is not None
            and gen_h is not None
            and isinstance(img_w, int)
            and isinstance(img_h, int)
            and (img_w > gen_w * 1.15 or img_h > gen_h * 1.15)
        )
    )

    denoise_raw = meta.get("Denoising strength", meta.get("Denoise strength", meta.get("denoise", comfy_info.get("denoise"))))
    denoise_val: float | None = None
    if isinstance(denoise_raw, (int, float)) and not isinstance(denoise_raw, bool):
        denoise_val = float(denoise_raw)
    elif isinstance(denoise_raw, str):
        try:
            denoise_val = float(denoise_raw.strip())
        except ValueError:
            denoise_val = None

    has_inpaint = (
        any(str(k) in ("Mask blur", "Inpaint area", "Masked content", "Masked area padding", "Init image hash") for k in meta)
        or bool(meta.get("Img2Img"))
        or ("inpaint" in wf_tag)
        or ("img2img" in wf_tag and not is_edit_family)
        or bool(comfy_info.get("has_inpaint"))
        or ((bool(comfy_info.get("has_ref_edit")) or bool(comfy_info.get("has_img2img"))) and not is_edit_family)
        or (not has_hires and not has_upscaler and denoise_val is not None and denoise_val < 0.98)
    )

    complete_meta = bool(
        prompt
        and seed is not None
        and isinstance(steps, int)
        and steps > 0
        and cfg is not None
        and norm_sampler is not None
        and gen_w is not None
        and gen_h is not None
        and has_model_ref
    )
    single_pass = complete_meta and not (has_hires or has_adetailer or has_upscaler or has_inpaint)

    prompt_style = classify_prompt_style(prompt)
    uses_emphasis = bool(prompt and _EMPHASIS_RE.search(prompt))
    has_negative = bool(negative and negative.strip())

    return {
        "id": item.get("id"),
        "url": item.get("url"),
        "hash": item.get("hash"),
        "baseModel": item.get("baseModel"),
        "modelVersionIds": item.get("modelVersionIds") or [],
        "reactions": reactions,
        "has_meta": True,
        "complete_meta": complete_meta,
        "tool": tool,
        "comfy_workflow": has_comfy_workflow,
        "a1111_forge": is_a1111_forge,
        "is_forge": is_forge,
        "civitai_onsite": is_onsite,
        "single_pass": single_pass,
        "has_hires": has_hires,
        "has_adetailer": has_adetailer,
        "has_upscaler": has_upscaler,
        "has_inpaint": has_inpaint,
        "uses_lora": uses_lora,
        "lora_count": len(lora_names),
        "lora_names": sorted(lora_names)[:10],
        "loras": lora_entries,
        "all_resources": all_resources,
        "lora_mean_weight": round(sum(lora_weights) / len(lora_weights), 3) if lora_weights else None,
        "steps": steps,
        "cfg": round(float(cfg), 3) if cfg is not None else None,
        "distilled_cfg": round(float(distilled_cfg), 3) if isinstance(distilled_cfg, (int, float)) else None,
        "sampler": norm_sampler,
        "scheduler": norm_scheduler,
        "raw_sampler": raw_sampler,
        "raw_scheduler": raw_scheduler,
        "width": gen_w,
        "height": gen_h,
        "img_width": img_w,
        "img_height": img_h,
        "clip_skip": clip_skip,
        "vae": vae_name,
        "model_hash": _checkpoint_hash(meta, all_resources),
        "checkpoint_version_ids": sorted({
            r["modelVersionId"] for r in all_resources if r["type"] == "checkpoint" and r["modelVersionId"] is not None
        }),
        "needs_input_image": bool(comfy_info.get("has_ref_edit") or comfy_info.get("has_image_input")),
        "rng": str(meta["RNG"]).strip() if isinstance(meta.get("RNG"), str) else None,
        "emphasis_mode": str(meta["Emphasis"]).strip() if isinstance(meta.get("Emphasis"), str) else None,
        "shift": comfy_info.get("shift"),
        "model_name": str(model_name) if model_name else None,
        "prompt_style": prompt_style,
        "uses_emphasis": uses_emphasis,
        "has_negative": has_negative,
        "negative_words": len(negative.split()) if isinstance(negative, str) and negative.strip() else 0,
        "prompt_words": len(_LORA_TAG_RE.sub(" ", prompt).split()) if isinstance(prompt, str) else 0,
        "seed": seed,
        "prompt": prompt,
        "negative": negative,
        "has_comfy_api_graph": bool(comfy_parsed and isinstance(comfy_parsed.get("prompt"), dict)),
    }


def fetch_family_images(
    fam: dict[str, Any],
    *,
    cache_dir: Path | None = None,
    min_interval_s: float = 0.15,
) -> list[dict[str, Any]]:
    """Fetch top-reacted SFW (`nsfw=None`) images for one family definition via `civitai_cache`."""
    target = int(fam.get("target", 400))
    by_id: dict[int, dict[str, Any]] = {}

    def collect_stream(base_params: dict[str, Any], limit_target: int) -> None:
        cursor: str | None = None
        fetched = 0
        pages = 0
        max_pages = max(2, (limit_target + 99) // 100 + 2)
        while fetched < limit_target and pages < max_pages:
            params = {
                "limit": min(100, limit_target - fetched if pages == 0 and limit_target < 100 else 100),
                "nsfw": "None",
                "sort": "Most Reactions",
                "period": "AllTime",
                "withMeta": True,
                **base_params,
            }
            if cursor:
                params["cursor"] = cursor
            doc = civitai_cache.fetch_json("/api/v1/images", params, cache_dir=cache_dir, min_interval_s=min_interval_s, sfw_only=True)
            items = doc.get("items") or []
            if not items:
                break
            for it in items:
                # Enforce SFW filter defensively in case API ever leaks non-None nsfwLevel
                if it.get("nsfw") is True or str(it.get("nsfwLevel") or "None") not in ("None", "1", "PG"):
                    continue
                if it.get("type", "image") != "image":
                    continue
                iid = it.get("id")
                if isinstance(iid, int) and iid not in by_id:
                    by_id[iid] = it
                    fetched += 1
            cursor = (doc.get("metadata") or {}).get("nextCursor")
            pages += 1
            if not cursor:
                break

    if fam["query_kind"] == "baseModels":
        for bm in fam["base_models"]:
            collect_stream({"baseModels": bm}, target)
    elif fam["query_kind"] == "modelVersionIds":
        # Fetch top items from each primary version, merge & sort by total reactions
        per_ver = max(150, min(target, 300))
        for vid in fam["version_ids"]:
            collect_stream({"modelVersionId": vid}, per_ver)

    ordered = sorted(by_id.values(), key=lambda it: (-reaction_total(it.get("stats")), -int(it.get("id") or 0)))
    return ordered[:target]


def _weighted_quantiles(values_weights: list[tuple[float, float]], probs: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)) -> dict[str, float] | None:
    if not values_weights:
        return None
    ordered = sorted(values_weights, key=lambda vw: vw[0])
    total_w = sum(w for _, w in ordered)
    if total_w <= 0:
        return None
    out: dict[str, float] = {}
    cum = 0.0
    idx = 0
    for p in probs:
        thresh = p * total_w
        while idx + 1 < len(ordered) and cum + ordered[idx][1] < thresh:
            cum += ordered[idx][1]
            idx += 1
        val = ordered[idx][0]
        out[f"p{int(round(p * 100)):02d}"] = round(val, 3) if isinstance(val, float) and not val.is_integer() else (int(val) if float(val).is_integer() else round(val, 3))
    return out


def _weighted_top(items_weights: list[tuple[str, float]], top_k: int = 6) -> list[dict[str, Any]]:
    if not items_weights:
        return []
    buckets: dict[str, float] = defaultdict(float)
    counts: Counter[str] = Counter()
    total_w = 0.0
    for k, w in items_weights:
        buckets[k] += w
        counts[k] += 1
        total_w += w
    if total_w <= 0:
        return []
    ranked = sorted(buckets.items(), key=lambda kv: (-kv[1], -counts[kv[0]], kv[0]))[:top_k]
    return [
        {
            "value": k,
            "weight_share": round(w / total_w, 4),
            "count": counts[k],
            "count_share": round(counts[k] / sum(counts.values()), 4),
        }
        for k, w in ranked
    ]


def summarize_family(fam: dict[str, Any], parsed_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Step 1 survey shares and Step 2 reaction-weighted settings distributions."""
    n = len(parsed_rows)
    if n == 0:
        return {"id": fam["id"], "label": fam["label"], "count": 0}

    with_meta = [r for r in parsed_rows if r["has_meta"]]
    complete = [r for r in parsed_rows if r["complete_meta"]]
    single = [r for r in parsed_rows if r["single_pass"]]
    multipass = [r for r in complete if not r["single_pass"]]

    def share(num: int, den: int = n) -> float:
        return round(num / den, 4) if den > 0 else 0.0

    survey = {
        "n": n,
        "reactions_min": min(r["reactions"] for r in parsed_rows),
        "reactions_median": sorted(r["reactions"] for r in parsed_rows)[n // 2],
        "reactions_max": max(r["reactions"] for r in parsed_rows),
        "any_metadata_share": share(len(with_meta)),
        "complete_metadata_share": share(len(complete)),
        "complete_metadata_count": len(complete),
        "single_pass_share_of_total": share(len(single)),
        "single_pass_share_of_complete": share(len(single), len(complete)),
        "single_pass_count": len(single),
        "multipass_or_post_share_of_complete": share(len(multipass), len(complete)),
        "breakdown_of_has_meta": {
            "n_has_meta": len(with_meta),
            "hires_fix_share": share(sum(1 for r in with_meta if r["has_hires"]), len(with_meta)),
            "adetailer_share": share(sum(1 for r in with_meta if r["has_adetailer"]), len(with_meta)),
            "upscaler_share": share(sum(1 for r in with_meta if r["has_upscaler"]), len(with_meta)),
            "inpaint_or_img2img_share": share(sum(1 for r in with_meta if r["has_inpaint"]), len(with_meta)),
        },
        "generator_share_of_total": {
            "comfyui_embedded_workflow": share(sum(1 for r in parsed_rows if r["comfy_workflow"])),
            "a1111_or_forge": share(sum(1 for r in parsed_rows if r["a1111_forge"])),
            "a1111_only": share(sum(1 for r in parsed_rows if r["tool"] == "a1111")),
            "forge_only": share(sum(1 for r in parsed_rows if r["tool"] == "forge")),
            "civitai_onsite": share(sum(1 for r in parsed_rows if r["civitai_onsite"])),
            "other_or_no_meta": share(sum(1 for r in parsed_rows if r["tool"] in ("other", "none"))),
        },
        "generator_share_of_has_meta": {
            "comfyui_embedded_workflow": share(sum(1 for r in with_meta if r["comfy_workflow"]), len(with_meta)),
            "a1111_or_forge": share(sum(1 for r in with_meta if r["a1111_forge"]), len(with_meta)),
            "civitai_onsite": share(sum(1 for r in with_meta if r["civitai_onsite"]), len(with_meta)),
            "other": share(sum(1 for r in with_meta if r["tool"] == "other"), len(with_meta)),
        },
        "lora_share_of_total": share(sum(1 for r in parsed_rows if r["uses_lora"])),
        "lora_share_of_has_meta": share(sum(1 for r in with_meta if r["uses_lora"]), len(with_meta)),
    }

    # Mine settings primarily on clean single-pass images (fallback to complete if single < 15)
    pool = single if len(single) >= 15 else (complete if complete else with_meta)
    pool_kind = "single_pass" if pool is single else ("complete_meta" if pool is complete else "any_meta")

    def w_of(r: dict[str, Any]) -> float:
        return float(max(1, int(r.get("reactions") or 0)))

    steps_vw = [(float(r["steps"]), w_of(r)) for r in pool if isinstance(r.get("steps"), int) and 1 <= r["steps"] <= 150]
    cfg_vw = [(float(r["cfg"]), w_of(r)) for r in pool if isinstance(r.get("cfg"), (int, float)) and 0.5 <= r["cfg"] <= 30.0]
    samp_sched_iw = [
        (f"{r['sampler']}:{r['scheduler']}", w_of(r))
        for r in pool
        if r.get("sampler") and r.get("scheduler")
    ]
    samp_iw = [(str(r["sampler"]), w_of(r)) for r in pool if r.get("sampler")]
    sched_iw = [(str(r["scheduler"]), w_of(r)) for r in pool if r.get("scheduler")]
    res_iw = [
        (f"{r['width']}x{r['height']}", w_of(r))
        for r in pool
        if isinstance(r.get("width"), int) and isinstance(r.get("height"), int)
    ]
    mp_vw = [
        (round((r["width"] * r["height"]) / 1_000_000.0, 3), w_of(r))
        for r in pool
        if isinstance(r.get("width"), int) and isinstance(r.get("height"), int)
    ]
    clip_iw = [(str(r["clip_skip"]), w_of(r)) for r in pool if isinstance(r.get("clip_skip"), int)]
    vae_iw = [(str(r["vae"] or "baked_or_default"), w_of(r)) for r in pool]
    pstyle_iw = [(str(r["prompt_style"]), w_of(r)) for r in pool if r.get("prompt_style")]
    lora_cnt_iw = [(str(min(4, int(r.get("lora_count") or 0))) if int(r.get("lora_count") or 0) < 4 else "4+", w_of(r)) for r in pool]
    lora_w_vw = [(float(r["lora_mean_weight"]), w_of(r)) for r in pool if isinstance(r.get("lora_mean_weight"), (int, float))]

    total_pool_w = sum(w_of(r) for r in pool) or 1.0
    neg_w_share = round(sum(w_of(r) for r in pool if r.get("has_negative")) / total_pool_w, 4)
    lora_w_share = round(sum(w_of(r) for r in pool if r.get("uses_lora")) / total_pool_w, 4)
    emph_w_share = round(sum(w_of(r) for r in pool if r.get("uses_emphasis")) / total_pool_w, 4)

    # Top negative tokens weighted by reactions
    neg_token_w: dict[str, float] = defaultdict(float)
    for r in pool:
        neg = r.get("negative")
        if isinstance(neg, str) and neg.strip():
            w = w_of(r)
            seen_toks: set[str] = set()
            for part in neg.lower().split(","):
                tok = re.sub(r"[\(\)\[\]:0-9\.\s]+", " ", part).strip()
                if 2 <= len(tok) <= 32 and tok not in seen_toks:
                    seen_toks.add(tok)
                    neg_token_w[tok] += w
    top_neg_tokens = [
        {"token": tok, "weight_share": round(tw / total_pool_w, 4)}
        for tok, tw in sorted(neg_token_w.items(), key=lambda kv: -kv[1])[:8]
    ]

    steps_q = _weighted_quantiles(steps_vw)
    cfg_q = _weighted_quantiles(cfg_vw)
    top_ss = _weighted_top(samp_sched_iw, top_k=6)
    top_res = _weighted_top(res_iw, top_k=6)
    top_clip = _weighted_top(clip_iw, top_k=4)
    top_pstyle = _weighted_top(pstyle_iw, top_k=3)

    best_ss = top_ss[0]["value"].split(":", 1) if top_ss else [None, None]
    best_res = [int(x) for x in top_res[0]["value"].split("x", 1)] if top_res else None
    best_clip = int(top_clip[0]["value"]) if top_clip else None

    candidate_defaults = {
        "basis": f"reaction-weighted {pool_kind} (n={len(pool)})",
        "steps_median": steps_q["p50"] if steps_q else None,
        "steps_iqr": [steps_q["p25"], steps_q["p75"]] if steps_q else None,
        "cfg_median": cfg_q["p50"] if cfg_q else None,
        "cfg_iqr": [cfg_q["p25"], cfg_q["p75"]] if cfg_q else None,
        "top_sampler": best_ss[0],
        "top_scheduler": best_ss[1],
        "top_sampler_scheduler_share": top_ss[0]["weight_share"] if top_ss else None,
        "top_resolution": best_res,
        "clip_skip_mode": best_clip,
        "clip_skip_recorded_count": len(clip_iw),
        "dominant_prompt_style": top_pstyle[0]["value"] if top_pstyle else None,
        "negative_prompt_used_share": neg_w_share,
        "lora_used_share": lora_w_share,
        "emphasis_syntax_share": emph_w_share,
    }

    mined = {
        "pool": pool_kind,
        "pool_n": len(pool),
        "total_reaction_weight": int(total_pool_w),
        "steps": {"quantiles": steps_q, "top_values": _weighted_top([(str(int(v)), w) for v, w in steps_vw], top_k=6)},
        "cfg": {"quantiles": cfg_q, "top_values": _weighted_top([(f"{v:g}", w) for v, w in cfg_vw], top_k=6)},
        "sampler_scheduler": top_ss,
        "sampler": _weighted_top(samp_iw, top_k=6),
        "scheduler": _weighted_top(sched_iw, top_k=6),
        "resolution": {"top_sizes": top_res, "megapixels": _weighted_quantiles(mp_vw)},
        "clip_skip": {"recorded_n": len(clip_iw), "distribution": top_clip},
        "vae": _weighted_top(vae_iw, top_k=5),
        "lora": {
            "used_weight_share": lora_w_share,
            "count_distribution": _weighted_top(lora_cnt_iw, top_k=5),
            "weight_quantiles": _weighted_quantiles(lora_w_vw),
        },
        "prompt_style": top_pstyle,
        "emphasis_weight_share": emph_w_share,
        "negative_prompt": {
            "used_weight_share": neg_w_share,
            "top_tokens": top_neg_tokens,
        },
        "candidate_defaults": candidate_defaults,
    }

    return {
        "id": fam["id"],
        "label": fam["label"],
        "artpipe_models": fam.get("artpipe_models", []),
        "survey": survey,
        "mined": mined,
    }


def select_canary_candidates(parsed_rows: list[dict[str, Any]], *, limit: int = 24) -> list[dict[str, Any]]:
    """Select ~20 clean single-pass top images with complete metadata, preferring ComfyUI API graphs plus a few A1111/Forge."""
    single = [
        r for r in parsed_rows
        if r.get("single_pass")
        and isinstance(r.get("width"), int)
        and isinstance(r.get("height"), int)
        and 256 <= r["width"] <= 2048
        and 256 <= r["height"] <= 2048
    ]
    comfy_no_lora = [r for r in single if r.get("has_comfy_api_graph") and not r.get("uses_lora")]
    comfy_with_lora = [r for r in single if r.get("has_comfy_api_graph") and r.get("uses_lora")]
    a1111_no_lora = [r for r in single if r.get("a1111_forge") and not r.get("uses_lora")]
    a1111_with_lora = [r for r in single if r.get("a1111_forge") and r.get("uses_lora")]
    other_clean = [r for r in single if not r.get("has_comfy_api_graph") and not r.get("a1111_forge") and not r.get("uses_lora")]

    picked: list[dict[str, Any]] = []
    seen: set[int] = set()

    def take(bucket: list[dict[str, Any]], cap: int) -> None:
        added = 0
        for r in bucket:
            if added >= cap or len(picked) >= limit:
                break
            iid = r.get("id")
            if isinstance(iid, int) and iid not in seen:
                seen.add(iid)
                picked.append(r)
                added += 1

    # Prefer ComfyUI embedded graphs (no external LoRA first for exact base reproduction, then with LoRAs),
    # plus ~4 A1111/Forge rows to quantify the A1111 vs ComfyUI noise difference explicitly.
    take(comfy_no_lora, max(0, limit - 4))
    take(a1111_no_lora, 4)
    if len(picked) < limit:
        take(other_clean, limit - len(picked))
    if len(picked) < limit:
        take(comfy_with_lora, limit - len(picked))
    if len(picked) < limit:
        take(a1111_with_lora, limit - len(picked))
    return picked


def build_checked_in_defaults(family_summaries: list[dict[str, Any]], updated: str) -> dict[str, Any]:
    """Build compact checked-in `workflows/artpipe/tuning/civitai_defaults.json` for `./art models` and `./art describe`."""
    families_compact: dict[str, Any] = {}
    for fs in family_summaries:
        if not fs.get("survey"):
            continue
        fid = fs["id"]
        surv = fs["survey"]
        mined = fs["mined"]
        families_compact[fid] = {
            "label": fs["label"],
            "artpipe_models": fs.get("artpipe_models", []),
            "survey_n": surv["n"],
            "complete_metadata_share": surv["complete_metadata_share"],
            "single_pass_share_of_complete": surv["single_pass_share_of_complete"],
            "comfyui_workflow_share": surv["generator_share_of_total"]["comfyui_embedded_workflow"],
            "a1111_forge_share": surv["generator_share_of_total"]["a1111_or_forge"],
            "lora_share": surv["lora_share_of_has_meta"],
            "candidate_defaults": mined["candidate_defaults"],
            "distributions": {
                "steps": mined["steps"]["quantiles"],
                "cfg": mined["cfg"]["quantiles"],
                "sampler_scheduler": mined["sampler_scheduler"][:4],
                "resolution": mined["resolution"]["top_sizes"][:4],
                "megapixels": mined["resolution"]["megapixels"],
                "clip_skip": mined["clip_skip"],
                "vae": mined["vae"][:4],
                "lora": mined["lora"],
                "prompt_style": mined["prompt_style"],
                "emphasis_weight_share": mined["emphasis_weight_share"],
                "negative_prompt": {
                    "used_weight_share": mined["negative_prompt"]["used_weight_share"],
                    "top_tokens": mined["negative_prompt"]["top_tokens"][:6],
                },
            },
        }
    return {
        "schema": DEFAULTS_SCHEMA,
        "updated": updated,
        "seed_noise_note": (
            "A1111/Forge and ComfyUI numeric seeds produce different initial Gaussian noise tensors "
            "and treat prompt emphasis (word:w) normalization differently; exact pixel reproduction requires matching the generator RNG."
        ),
        "families": families_compact,
    }


def run_survey(
    *,
    cache_dir: Path | None = None,
    write_checked_in_path: Path | None = None,
    min_interval_s: float = 0.12,
) -> dict[str, Any]:
    cdir = Path(cache_dir).resolve() if cache_dir is not None else civitai_cache.default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    summaries: list[dict[str, Any]] = []
    canary_pool: dict[str, list[dict[str, Any]]] = {}
    images_jsonl_path = cdir / "survey_images.jsonl"

    with images_jsonl_path.open("w", encoding="utf-8") as jf:
        for fam in FAMILIES:
            raw_items = fetch_family_images(fam, cache_dir=cdir, min_interval_s=min_interval_s)
            parsed = [parse_image_record(it, is_edit_family=bool(fam.get("is_edit_family"))) for it in raw_items]
            for row in parsed:
                jf.write(json.dumps({"family": fam["id"], **row}, ensure_ascii=False) + "\n")
            summary = summarize_family(fam, parsed)
            summaries.append(summary)
            canary_pool[fam["id"]] = select_canary_candidates(parsed, limit=25)
            print(
                f"[survey] {fam['id']:16s} n={len(parsed):3d} complete={summary.get('survey', {}).get('complete_metadata_share', 0):.1%} "
                f"single/comp={summary.get('survey', {}).get('single_pass_share_of_complete', 0):.1%} "
                f"comfy={summary.get('survey', {}).get('generator_share_of_total', {}).get('comfyui_embedded_workflow', 0):.1%} "
                f"a1111={summary.get('survey', {}).get('generator_share_of_total', {}).get('a1111_or_forge', 0):.1%} "
                f"lora={summary.get('survey', {}).get('lora_share_of_has_meta', 0):.1%}",
                file=sys.stderr,
                flush=True,
            )

    full_doc = {
        "schema": SURVEY_SCHEMA,
        "updated": updated,
        "seed_noise_note": (
            "A1111/Forge and ComfyUI seeds produce different noise tensors even for identical seed integers."
        ),
        "families": summaries,
    }
    (cdir / "survey_summary.json").write_text(json.dumps(full_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (cdir / "canary_candidates.json").write_text(json.dumps(canary_pool, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    checked_in = build_checked_in_defaults(summaries, updated)
    if write_checked_in_path is not None:
        write_checked_in_path.parent.mkdir(parents=True, exist_ok=True)
        write_checked_in_path.write_text(json.dumps(checked_in, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return full_doc


BROAD_STYLES: tuple[str, ...] = ("photo", "anime", "painted", "3D look", "pixel", "other")

_CORPUS_TO_BROAD_STYLE: dict[str, str] = {
    "photoreal": "photo",
    "cel_anime": "anime",
    "manga_comic": "anime",
    "chibi_cute": "anime",
    "concept_painterly": "painted",
    "oil_painting": "painted",
    "watercolor": "painted",
    "ink_wash": "painted",
    "pencil_sketch": "painted",
    "line_art": "painted",
    "toon_3d": "3D look",
    "iso_lowpoly": "3D look",
    "craft_material": "3D look",
    "pixel_art": "pixel",
    "surreal_abstract": "other",
    "retro_vaporwave": "other",
    "typography_poster": "other",
    "flat_vector": "other",
    "stained_glass": "other",
    "pop_graphic": "other",
}

_BROAD_STYLE_PROMPT_PATS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pixel", re.compile(r"\b(?:pixel\s*art|pixelart|16[- ]bit|8[- ]bit|pixel\s+sprite|dot\s+art|pixelated)\b", re.I)),
    ("3D look", re.compile(
        r"\b(?:3d\s+(?:render|model|cartoon|style|icon|illustration|character|isometric)|pixar|octane\s+render|"
        r"blender|unreal\s+engine|\bcgi\b|isometric|low[- ]poly|voxel|claymation|clay\s+render|figurine|"
        r"vinyl\s+toy|diorama|papercraft|\b3d\b)\b", re.I)),
    ("anime", re.compile(
        r"\b(?:anime|manga|cel[- ]shad|chibi|1girl|1boy|2girls|score_9|score_8_up|screencap|waifu|kawaii)\b", re.I)),
    ("painted", re.compile(
        r"\b(?:digital\s+painting|oil\s+paint|water\s*colou?r|gouache|impasto|painterly|brush\s*strokes?|"
        r"concept\s+art|matte\s+painting|ink\s+wash|sumi[- ]e|ukiyo[- ]e|pencil|charcoal|sketch|"
        r"line\s*art|lineart|illustration|oil\s+on\s+canvas|acrylic\s+painting)\b", re.I)),
    ("photo", re.compile(
        r"\b(?:photo(?!shop)|photograph|photorealis|dslr|35mm|50mm|85mm|film\s+grain|kodak|fujifilm|"
        r"raw\s+photo|candid\s+photo|hyperreal|shot\s+on|bokeh|portrait\s+photography|cinematic\s+photo|"
        r"realistic\s+photo|documentary\s+photo|macro\s+photo|street\s+photo|analog\s+photo|film\s+photo)\b", re.I)),
)

_STREAM_TO_BROAD_STYLE: dict[str, str] = {
    "pixel art": "pixel", "pixelart": "pixel", "pixel_art": "pixel", "sprite": "pixel", "tileset": "pixel",
    "3d render": "3D look", "low poly": "3D look", "lowpoly": "3D look", "isometric": "3D look",
    "clay": "3D look", "toy": "3D look", "sculpture": "3D look", "statue": "3D look",
    "diorama": "3D look", "papercraft": "3D look", "miniature": "3D look",
    "anime": "anime", "manga": "anime", "comic": "anime", "chibi": "anime", "cartoon": "anime",
    "painting": "painted", "oil painting": "painted", "oil_painting": "painted", "watercolor": "painted",
    "gouache": "painted", "ink": "painted", "line art": "painted", "line_art": "painted", "sketch": "painted",
    "pencil": "painted", "charcoal": "painted", "drawing": "painted", "illustration": "painted",
    "concept_art": "painted", "ukiyoe": "painted", "impressionism": "painted", "storybook": "painted",
}

# Mapping from Civitai baseModel values to canonical family IDs in civitai_defaults.json.
POOL_BASE_MODEL_TO_FAMILY: dict[str, tuple[str, str, list[str]]] = {
    "SDXL 1.0": ("sdxl_ecosystem", "SDXL 1.0 Community Checkpoints", ["sdxl"]),
    "Illustrious": ("illustrious", "Illustrious XL", ["illustrious-xl-v11", "hassaku-xl-illustrious-v34"]),
    "NoobAI": ("noobai", "NoobAI XL", ["noobai-xl-v11"]),
    "Pony": ("pony", "Pony Diffusion V6 XL", []),
    "Flux.1 D": ("flux1_dev", "FLUX.1 Dev", ["flux1"]),
    "Flux.1 S": ("flux1_schnell", "FLUX.1 Schnell", []),
    "Flux.1 Krea": ("flux1_krea", "FLUX.1 Krea Dev", []),
    "Flux.2 D": ("flux2_dev", "FLUX.2 Dev", []),
    "Flux.2 Klein 4B": ("klein_4b", "FLUX.2 Klein 4B (Distilled)", ["klein", "klein-bf16", "klein-bf16-local"]),
    "Flux.2 Klein 4B-base": ("klein_4b_base", "FLUX.2 Klein 4B Base (Undistilled)", ["klein-base-4b"]),
    "Flux.2 Klein 9B": ("klein_9b", "FLUX.2 Klein 9B (Distilled)", ["klein-9b"]),
    "Flux.2 Klein 9B-base": ("klein_9b_base", "FLUX.2 Klein 9B Base (Undistilled)", []),
    "Qwen": ("qwen_image", "Qwen-Image (Text-to-Image)", []),
    "Qwen 2.1": ("qwen_21", "Qwen-Image 2.1", []),
    "ZImageTurbo": ("zimage_turbo", "Z-Image Turbo", ["zimage"]),
    "ZImageBase": ("zimage_base", "Z-Image Base", []),
    "Anima": ("anima", "Anima", ["anime"]),
    "Krea 2 Turbo": ("krea2_turbo", "Krea 2 Turbo", ["krea2"]),
    "Krea 2": ("krea2", "Krea 2", []),
    "SDXL Lightning": ("sdxl_lightning", "SDXL Lightning", []),
    "SDXL Turbo": ("sdxl_turbo", "SDXL Turbo", []),
    "SDXL Hyper": ("sdxl_hyper", "SDXL Hyper", []),
    "SD 1.5": ("sd15", "SD 1.5", ["sd15"]),
    "SD 2.1 768": ("sd21_768", "SD 2.1 768", []),
    "SD 3": ("sd3", "Stable Diffusion 3", []),
    "SD 3.5 Large": ("sd35_large", "Stable Diffusion 3.5 Large", []),
    "Chroma": ("chroma", "Chroma", ["chroma"]),
    "HiDream": ("hidream", "HiDream", []),
    "Ernie": ("ernie", "Ernie Image", []),
    "MOSS Image": ("moss_image", "MOSS Image", []),
    "Kolors": ("kolors", "Kolors", []),
    "MiniMax H3 Image": ("minimax_h3", "MiniMax H3 Image", []),
}

_SUBSET_FAMILIES: dict[str, tuple[str, list[str], frozenset[int], str]] = {
    "sdxl_base": ("SDXL 1.0 Official Base", ["sdxl"], frozenset({128078, 126601}), "sdxl_ecosystem"),
    "animagine": ("Animagine XL (v3.0/v3.1/v4.0)", ["animagine"], frozenset({403131, 293564, 1408658, 1337429, 1409042}), "sdxl_ecosystem"),
    "qwen_edit": ("Qwen-Image-Edit (incl. 2509 & 2511)", ["qwenedit", "qwenedit-lightning8"],
                  frozenset({2133258, 2133537, 2246482, 2245830, 2532694, 2530417, 2558804}), "qwen_image"),
}

_CLOSED_API_BASE_MODELS = frozenset({"OpenAI", "Nano Banana", "Seedream", "Imagen4", "Grok", "Ideogram 4.0"})


def classify_broad_style(row: dict[str, Any], corpus_style_map: dict[int, str] | None = None) -> str:
    """Classify one liked-pool record into one of the six broad styles."""
    iid = row.get("id")
    if corpus_style_map and isinstance(iid, int):
        c_raw = corpus_style_map.get(iid)
        if c_raw and c_raw in _CORPUS_TO_BROAD_STYLE:
            return _CORPUS_TO_BROAD_STYLE[c_raw]
    prompt = str(row.get("prompt") or "")
    for st, pat in _BROAD_STYLE_PROMPT_PATS:
        if pat.search(prompt):
            return st
    grp = str(row.get("group") or "").strip().lower()
    if grp in _STREAM_TO_BROAD_STYLE:
        return _STREAM_TO_BROAD_STYLE[grp]
    stream = str(row.get("stream") or "").lower()
    for tag, st in _STREAM_TO_BROAD_STYLE.items():
        if f":{tag}:" in stream or stream.endswith(f":{tag}"):
            return st
    return "other"


def _norm_ckpt_name(value: Any) -> str | None:
    if not value or not isinstance(value, str):
        return None
    s = re.split(r"[/\\]", value.strip())[-1]
    for suf in (".safetensors", ".ckpt", ".pt", ".gguf", ".sft"):
        if s.lower().endswith(suf):
            s = s[: -len(suf)]
    s = s.strip().lower()
    return s or None


def _quantiles_with_meta(
    values_weights: list[tuple[float, float]],
    *,
    min_n: int = 30,
) -> dict[str, Any]:
    n = len(values_weights)
    if n < min_n:
        return {}
    q = _weighted_quantiles(values_weights) or {}
    return {**q, "n": n}


def _weighted_top_compact(items_weights: list[tuple[str, float]], top_k: int = 4) -> list[dict[str, Any]]:
    if not items_weights:
        return []
    buckets: dict[str, float] = defaultdict(float)
    counts: Counter[str] = Counter()
    total_w = 0.0
    for k, w in items_weights:
        buckets[k] += w
        counts[k] += 1
        total_w += w
    if total_w <= 0:
        return []
    ranked = sorted(buckets.items(), key=lambda kv: (-kv[1], -counts[kv[0]], kv[0]))[:top_k]
    return [{"value": k, "weight_share": round(w / total_w, 4), "count": counts[k]} for k, w in ranked]


def _rare_categorical(items_weights: list[tuple[str, float]], *, max_share: float = 0.01, limit: int = 6) -> list[dict[str, Any]]:
    if not items_weights:
        return []
    buckets: dict[str, float] = defaultdict(float)
    counts: Counter[str] = Counter()
    total_w = 0.0
    for k, w in items_weights:
        buckets[k] += w
        counts[k] += 1
        total_w += w
    if total_w <= 0:
        return []
    rare = [
        {"value": k, "weight_share": round(w / total_w, 4), "count": counts[k]}
        for k, w in buckets.items()
        if (w / total_w) < max_share
    ]
    rare.sort(key=lambda x: (x["weight_share"], -x["count"], x["value"]))
    return rare[:limit]


def _normalize_chain_step_dict(step: dict[str, Any]) -> dict[str, Any]:
    """Normalize one step dict from `artpipe.flowsdata.chains/1`."""
    samp, sched = normalize_sampler_scheduler(step.get("sampler"), step.get("scheduler"))
    out: dict[str, Any] = {}
    if isinstance(step.get("steps"), int) and not isinstance(step.get("steps"), bool):
        out["steps"] = step["steps"]
    if isinstance(step.get("cfg"), (int, float)) and not isinstance(step.get("cfg"), bool):
        out["cfg"] = round(float(step["cfg"]), 3)
    if isinstance(step.get("distilled_cfg"), (int, float)) and not isinstance(step.get("distilled_cfg"), bool):
        out["distilled_cfg"] = round(float(step["distilled_cfg"]), 3)
    if isinstance(step.get("denoise"), (int, float)) and not isinstance(step.get("denoise"), bool):
        out["denoise"] = round(float(step["denoise"]), 4)
    if samp:
        out["sampler"] = samp
    if sched:
        out["scheduler"] = sched
    if isinstance(step.get("w"), int) and isinstance(step.get("h"), int):
        out["width"] = step["w"]
        out["height"] = step["h"]
    if step.get("kind"):
        out["kind"] = str(step["kind"])
    return out


def _classify_pass_role(
    parsed: dict[str, Any],
    chain_row: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Return `(pass_role, first_pass_settings, second_pass_settings, detail_pass_settings)`.

    Keeps first-pass, second-pass (`hires`, `tiled_upscale`, `latent_upscale`, `img2img`, `inpaint`,
    `refine`), and detail-pass (`detailer`) strictly apart.
    """
    if isinstance(chain_row, dict):
        # Primary schema: x10-flowsdata `artpipe.flowsdata.chains/1`
        if "top_level_role" in chain_row:
            tl_role = str(chain_row.get("top_level_role") or "").strip().lower()
            reason = str(chain_row.get("top_level_role_reason") or "").strip().lower()
            steps_list = [s for s in (chain_row.get("steps") or []) if isinstance(s, dict)]
            matched_idx = chain_row.get("top_level_matched_step")
            matched_step = next((s for s in steps_list if s.get("idx") == matched_idx), None) if isinstance(matched_idx, int) else None
            second_kinds = {"hires", "tiled_upscale", "latent_upscale", "refine", "img2img", "inpaint"}
            chain_kinds = [str(s.get("kind")) for s in steps_list if s.get("kind") and s.get("kind") != "txt2img"]
            second_steps = [
                _normalize_chain_step_dict(s)
                for s in steps_list
                if s.get("kind") in second_kinds and (s.get("steps") is not None or s.get("denoise") is not None)
            ]
            detail_steps = [
                _normalize_chain_step_dict(s)
                for s in steps_list
                if s.get("kind") == "detailer" and (s.get("steps") is not None or s.get("denoise") is not None)
            ]
            second_rec = second_steps[0] if second_steps else None
            detail_rec = detail_steps[0] if detail_steps else None

            if tl_role in ("only_pass", "first_pass"):
                fp_step = matched_step if (matched_step and matched_step.get("kind") == "txt2img") else next(
                    (s for s in steps_list if s.get("kind") == "txt2img"), matched_step
                )
                fp_norm = _normalize_chain_step_dict(fp_step) if isinstance(fp_step, dict) else {}
                # Defensive: if the traced first diffusion step itself ran with low denoise (<0.9), keep it out of first_pass.
                if fp_norm.get("denoise") is not None and fp_norm["denoise"] < 0.9:
                    return "later_pass_img2img", parsed, fp_norm, detail_rec
                w_val = fp_norm.get("width") or (chain_row.get("rec_w") if isinstance(chain_row.get("rec_w"), int) else None) or parsed.get("width")
                h_val = fp_norm.get("height") or (chain_row.get("rec_h") if isinstance(chain_row.get("rec_h"), int) else None) or parsed.get("height")
                merged = {
                    **parsed,
                    "steps": fp_norm.get("steps", parsed.get("steps")),
                    "cfg": fp_norm.get("cfg", parsed.get("cfg")),
                    "distilled_cfg": fp_norm.get("distilled_cfg", parsed.get("distilled_cfg")),
                    "sampler": fp_norm.get("sampler") or parsed.get("sampler"),
                    "scheduler": fp_norm.get("scheduler") or parsed.get("scheduler"),
                    "width": w_val,
                    "height": h_val,
                    "has_later_pass_chain": (tl_role == "first_pass") or bool(chain_kinds),
                    "chain_stages": chain_kinds,
                }
                return "first_pass", merged, second_rec, detail_rec

            if tl_role == "later_pass":
                l_step = _normalize_chain_step_dict(matched_step) if isinstance(matched_step, dict) else (second_rec or detail_rec or parsed)
                kind_hint = (l_step.get("kind") or "") + " " + reason + " " + " ".join(chain_kinds)
                if "detail" in (l_step.get("kind") or "") or ("detail" in reason and not second_rec):
                    return "later_pass_detailer", {**parsed, "chain_stages": chain_kinds}, second_rec, l_step
                if "hires" in kind_hint:
                    role_out = "later_pass_hires"
                elif "upscal" in kind_hint or "tile" in kind_hint:
                    role_out = "later_pass_upscale"
                else:
                    role_out = "later_pass_img2img"
                return role_out, {**parsed, "chain_stages": chain_kinds}, l_step, detail_rec

            return "unplaced", {**parsed, "chain_stages": chain_kinds}, second_rec, detail_rec

        # Secondary/test schema: explicit `pass_role` / `first_pass` / `later_pass` / `detail_pass` keys.
        role_raw = str(chain_row.get("recorded_pass") or chain_row.get("pass_role") or chain_row.get("role") or "").strip().lower()
        fp = chain_row.get("first_pass") if isinstance(chain_row.get("first_pass"), dict) else None
        lp_list = chain_row.get("later_passes") if isinstance(chain_row.get("later_passes"), list) else []
        second_rec = lp_list[0] if lp_list and isinstance(lp_list[0], dict) else (
            chain_row.get("later_pass") if isinstance(chain_row.get("later_pass"), dict) else None
        )
        detail_rec = chain_row.get("detail_pass") if isinstance(chain_row.get("detail_pass"), dict) else None
        if fp and fp.get("steps") and (fp.get("sampler") or parsed.get("sampler")):
            fsamp, fsched = normalize_sampler_scheduler(fp.get("sampler"), fp.get("scheduler"))
            merged = {
                **parsed,
                "steps": fp.get("steps", parsed.get("steps")),
                "cfg": fp.get("cfg", parsed.get("cfg")),
                "sampler": fsamp or parsed.get("sampler"),
                "scheduler": fsched or parsed.get("scheduler"),
                "width": fp.get("width", parsed.get("width")),
                "height": fp.get("height", parsed.get("height")),
                "clip_skip": fp.get("clip_skip", parsed.get("clip_skip")),
                "has_later_pass_chain": bool(lp_list or chain_row.get("has_later_pass") or chain_row.get("is_chain")),
                "chain_stages": list(chain_row.get("stages") or chain_row.get("chain_types") or []),
            }
            return "first_pass", merged, second_rec, detail_rec
        if role_raw in ("first_pass", "first", "single_pass"):
            return "first_pass", parsed, second_rec, detail_rec
        if "detail" in role_raw:
            return "later_pass_detailer", parsed, second_rec, detail_rec or parsed
        if "hires" in role_raw:
            return "later_pass_hires", parsed, second_rec or parsed, detail_rec
        if "upscal" in role_raw or "tile" in role_raw:
            return "later_pass_upscale", parsed, second_rec or parsed, detail_rec
        if "img2img" in role_raw or "inpaint" in role_raw or "later" in role_raw:
            return "later_pass_img2img", parsed, second_rec or parsed, detail_rec
        if role_raw in ("unplaced", "unknown", "ambiguous", "incomplete", "not_known"):
            return "unplaced", parsed, second_rec, detail_rec

    # Fallback when chains.json has no entry for this picture:
    if parsed.get("single_pass"):
        return "first_pass", parsed, None, None
    if parsed.get("complete_meta"):
        if parsed.get("has_inpaint"):
            return "later_pass_img2img", parsed, parsed, None
        if parsed.get("has_adetailer"):
            return "later_pass_detailer", parsed, None, parsed
        if parsed.get("has_hires"):
            return "later_pass_hires", parsed, parsed, None
        if parsed.get("has_upscaler"):
            return "later_pass_upscale", parsed, parsed, None
    return "unplaced", parsed, None, None


# Models with the guidance built in. Civitai's own generator and A1111 record that guidance as cfgScale; Forge keeps it
# apart as "Distilled CFG Scale" and ComfyUI in FluxGuidance, both beside the real cfg.
GUIDANCE_FAMILIES = frozenset({"flux1_dev", "flux1_krea", "flux2_dev"})


def split_guidance(settings: dict[str, Any] | None) -> dict[str, Any] | None:
    """The settings of a guidance model with `guidance` and the real `cfg` apart. A cfg above 1 without a guidance beside
    it is the guidance, and the real cfg stays unknown."""
    if not isinstance(settings, dict):
        return settings
    guidance, cfg = settings.get("distilled_cfg"), settings.get("cfg")
    if guidance is None and isinstance(cfg, (int, float)) and cfg > 1:
        guidance, cfg = cfg, None
    return {**settings, "guidance": guidance, "cfg": cfg}


def _summarize_bucket(
    rows: list[dict[str, Any]],
    *,
    min_stat_n: int = 30,
    lora_cache: dict[str, Any] | None = None,
    top_lora_limit: int = 10,
    include_by_style: bool = True,
    include_top_loras: bool = True,
    include_vae: bool = True,
    require_multi_style: bool = False,
) -> dict[str, Any]:
    """Summarize one family or checkpoint bucket, keeping first-pass strictly apart from later passes.

    Omits empty and `'too few'` sub-entries so the checked-in table stays compact and fast to load.
    """
    n = len(rows)
    if n == 0:
        return {
            "survey_n": 0,
            "status": "too few",
            "pass_breakdown": {"total": 0, "first_pass": 0, "later_pass": 0, "unplaced": 0},
        }

    def share(num: int, den: int = n) -> float:
        return round(num / den, 4) if den > 0 else 0.0

    with_meta = [r for r in rows if r["parsed"]["has_meta"]]
    complete = [r for r in rows if r["parsed"]["complete_meta"]]
    single = [r for r in rows if r["parsed"]["single_pass"]]

    first_rows = [r for r in rows if r["pass_role"] == "first_pass"]
    later_rows = [r for r in rows if r["pass_role"].startswith("later_pass_")]
    unplaced_rows = [r for r in rows if r["pass_role"] == "unplaced"]

    role_counts = Counter(r["pass_role"] for r in rows)
    total_w_all = sum(r["weight"] for r in rows) or 1.0
    total_w_meta = sum(r["weight"] for r in with_meta) or 1.0

    def _has_stage(r: dict[str, Any], kinds: tuple[str, ...], parsed_flag: str) -> bool:
        stages = r["first_settings"].get("chain_stages") or ()
        return bool(r["parsed"].get(parsed_flag)) or any(s in kinds for s in stages)

    second_pass: dict[str, Any] | None = None
    if len(with_meta) >= min_stat_n:
        second_pass = {
            "n": len(with_meta),
            "single_pass_share": round(
                sum(r["weight"] for r in with_meta if r["parsed"]["single_pass"] and not r["first_settings"].get("has_later_pass_chain")) / total_w_meta, 4
            ),
            "any_second_pass_share": round(
                sum(
                    r["weight"]
                    for r in with_meta
                    if r["parsed"]["has_hires"] or r["parsed"]["has_adetailer"] or r["parsed"]["has_upscaler"]
                    or r["parsed"]["has_inpaint"] or r["first_settings"].get("has_later_pass_chain")
                ) / total_w_meta, 4
            ),
            "hires_fix_share": round(sum(r["weight"] for r in with_meta if _has_stage(r, ("hires", "latent_upscale"), "has_hires")) / total_w_meta, 4),
            "adetailer_share": round(sum(r["weight"] for r in with_meta if _has_stage(r, ("detailer",), "has_adetailer")) / total_w_meta, 4),
            "upscaler_share": round(sum(r["weight"] for r in with_meta if _has_stage(r, ("pixel_upscale", "tiled_upscale"), "has_upscaler")) / total_w_meta, 4),
            "inpaint_or_img2img_share": round(sum(r["weight"] for r in with_meta if _has_stage(r, ("img2img", "inpaint", "refine"), "has_inpaint")) / total_w_meta, 4),
        }

    later_by_kind = {
        k: v
        for k, v in (
            ("hires", role_counts.get("later_pass_hires", 0)),
            ("img2img", role_counts.get("later_pass_img2img", 0)),
            ("detailer", role_counts.get("later_pass_detailer", 0)),
            ("upscale", role_counts.get("later_pass_upscale", 0)),
        )
        if v > 0
    }
    pass_breakdown: dict[str, Any] = {
        "total": n,
        "first_pass": len(first_rows),
        "first_pass_share": share(len(first_rows)),
        "later_pass": len(later_rows),
        "later_pass_share": share(len(later_rows)),
        "unplaced": len(unplaced_rows),
        "unplaced_share": share(len(unplaced_rows)),
    }
    if later_by_kind:
        pass_breakdown["later_pass_by_kind"] = later_by_kind

    # Strictly use ONLY confirmed first_pass rows for first-pass ranges!
    pool = first_rows
    pool_n = len(pool)
    pool_status = "ok" if pool_n >= min_stat_n else "too few"
    if pool_status != "ok":
        return {
            "survey_n": n,
            "status": "too few",
            "pass_breakdown": pass_breakdown,
        }

    total_pool_w = sum(r["weight"] for r in pool) or 1.0

    steps_vw = [
        (float(r["first_settings"]["steps"]), r["weight"])
        for r in pool
        if isinstance(r["first_settings"].get("steps"), int) and 1 <= r["first_settings"]["steps"] <= 150
    ]
    cfg_vw = [
        (float(r["first_settings"]["cfg"]), r["weight"])
        for r in pool
        if isinstance(r["first_settings"].get("cfg"), (int, float)) and 0.5 <= r["first_settings"]["cfg"] <= 30.0
    ]
    guidance_vw = [
        (float(r["first_settings"]["guidance"]), r["weight"])
        for r in pool
        if isinstance(r["first_settings"].get("guidance"), (int, float)) and 0.5 <= r["first_settings"]["guidance"] <= 30.0
    ]
    samp_sched_iw = [
        (f"{r['first_settings']['sampler']}:{r['first_settings']['scheduler']}", r["weight"])
        for r in pool
        if r["first_settings"].get("sampler") and r["first_settings"].get("scheduler")
    ]
    res_iw = [
        (f"{r['first_settings']['width']}x{r['first_settings']['height']}", r["weight"])
        for r in pool
        if isinstance(r["first_settings"].get("width"), int) and isinstance(r["first_settings"].get("height"), int)
    ]
    mp_vw = [
        (round((r["first_settings"]["width"] * r["first_settings"]["height"]) / 1_000_000.0, 3), r["weight"])
        for r in pool
        if isinstance(r["first_settings"].get("width"), int) and isinstance(r["first_settings"].get("height"), int)
    ]
    clip_iw = [
        (str(r["first_settings"]["clip_skip"]), r["weight"])
        for r in pool
        if isinstance(r["first_settings"].get("clip_skip"), int)
    ]
    vae_iw = [(str(r["parsed"]["vae"] or "baked_or_default"), r["weight"]) for r in pool]
    pstyle_iw = [(str(r["parsed"]["prompt_style"]), r["weight"]) for r in pool if r["parsed"].get("prompt_style")]
    lora_cnt_iw = [
        (str(min(4, int(r["parsed"].get("lora_count") or 0))) if int(r["parsed"].get("lora_count") or 0) < 4 else "4+", r["weight"])
        for r in pool
    ]
    lora_w_vw = [
        (float(r["parsed"]["lora_mean_weight"]), r["weight"])
        for r in pool
        if isinstance(r["parsed"].get("lora_mean_weight"), (int, float))
    ]
    neg_words_vw = [
        (float(r["parsed"]["negative_words"]), r["weight"])
        for r in pool
        if r["parsed"].get("has_negative") and isinstance(r["parsed"].get("negative_words"), int) and r["parsed"]["negative_words"] > 0
    ]

    neg_w_share = round(sum(r["weight"] for r in pool if r["parsed"].get("has_negative")) / total_pool_w, 4)
    lora_w_share = round(sum(r["weight"] for r in pool if r["parsed"].get("uses_lora")) / total_pool_w, 4)
    emph_w_share = round(sum(r["weight"] for r in pool if r["parsed"].get("uses_emphasis")) / total_pool_w, 4)

    neg_token_w: dict[str, float] = defaultdict(float)
    for r in pool:
        neg = r["parsed"].get("negative")
        if isinstance(neg, str) and neg.strip():
            w = r["weight"]
            seen_toks: set[str] = set()
            for part in neg.lower().split(","):
                tok = re.sub(r"[\(\)\[\]:0-9\.\s]+", " ", part).strip()
                if 2 <= len(tok) <= 32 and tok not in seen_toks:
                    seen_toks.add(tok)
                    neg_token_w[tok] += w
    top_neg_tokens = [
        {"token": tok, "weight_share": round(tw / total_pool_w, 4)}
        for tok, tw in sorted(neg_token_w.items(), key=lambda kv: -kv[1])[:6]
    ]

    # Most used LoRAs across all rows with metadata (emitted per family, omitted on individual checkpoints)
    top_loras = []
    if include_top_loras:
        lora_agg: dict[str, dict[str, Any]] = {}
        lvers = (lora_cache or {}).get("versions") or {}
        lhashes = (lora_cache or {}).get("hashes") or {}
        for r in with_meta:
            w = r["weight"]
            seen_l: set[str] = set()
            for lo in r["parsed"].get("loras") or []:
                mvid = lo.get("modelVersionId")
                lh = str(lo.get("hash") or "").strip().lower() or None
                if mvid is None and lh and lh in lhashes and isinstance(lhashes[lh], dict) and lhashes[lh].get("versionId"):
                    mvid = int(lhashes[lh]["versionId"])
                lname = lo.get("name")
                if mvid is not None and str(mvid) in lvers and isinstance(lvers[str(mvid)], dict) and "_error" not in lvers[str(mvid)]:
                    vi = lvers[str(mvid)]
                    disp = f"{vi.get('model_name')} ({vi.get('name')})" if vi.get("model_name") else (lname or f"mvid:{mvid}")
                elif lh and lh in lhashes and isinstance(lhashes[lh], dict) and lhashes[lh].get("model_name"):
                    hi = lhashes[lh]
                    disp = f"{hi.get('model_name')} ({hi.get('name')})"
                else:
                    disp = lname or (f"mvid:{mvid}" if mvid else (f"hash:{lh}" if lh else ""))
                if not disp:
                    continue
                key = f"ver:{mvid}" if mvid else (f"hash:{lh}" if lh else f"name:{disp.lower()}")
                if key in seen_l:
                    continue
                seen_l.add(key)
                ent = lora_agg.setdefault(key, {"name": disp, "model_version_id": mvid, "hash": lh, "count": 0, "weight": 0.0, "ws": []})
                ent["count"] += 1
                ent["weight"] += w
                if isinstance(lo.get("weight"), (int, float)):
                    ent["ws"].append((float(lo["weight"]), w))
        for ent in sorted(lora_agg.values(), key=lambda x: (-x["weight"], -x["count"], x["name"]))[:top_lora_limit]:
            if ent["count"] < 5:
                continue
            item: dict[str, Any] = {
                "name": ent["name"],
                "count": ent["count"],
                "weight_share": round(ent["weight"] / total_w_meta, 4),
            }
            if ent["model_version_id"] is not None:
                item["model_version_id"] = ent["model_version_id"]
            if ent["hash"]:
                item["hash"] = ent["hash"]
            wq = _quantiles_with_meta(ent["ws"], min_n=min_stat_n)
            if wq:
                item["weight_quantiles"] = wq
            top_loras.append(item)

    steps_q = _quantiles_with_meta(steps_vw, min_n=min_stat_n)
    cfg_q = _quantiles_with_meta(cfg_vw, min_n=min_stat_n)
    guidance_q = _quantiles_with_meta(guidance_vw, min_n=min_stat_n)
    mp_q = _quantiles_with_meta(mp_vw, min_n=min_stat_n)
    lora_wq = _quantiles_with_meta(lora_w_vw, min_n=min_stat_n)
    neg_wq = _quantiles_with_meta(neg_words_vw, min_n=min_stat_n)
    top_ss = _weighted_top_compact(samp_sched_iw, top_k=4)
    top_res = _weighted_top_compact(res_iw, top_k=4)
    top_clip = _weighted_top_compact(clip_iw, top_k=4)
    top_pstyle = _weighted_top_compact(pstyle_iw, top_k=3)

    best_ss = top_ss[0]["value"].split(":", 1) if top_ss else [None, None]
    best_res = [int(x) for x in top_res[0]["value"].split("x", 1)] if top_res else None
    best_clip = int(top_clip[0]["value"]) if top_clip else None

    # Edges: values liked pictures hardly ever use (omit empty/None subfields)
    edges: dict[str, Any] = {}
    if steps_q:
        edges["steps_outside_p10_p90"] = [steps_q["p10"], steps_q["p90"]]
    if cfg_q:
        edges["cfg_outside_p10_p90"] = [cfg_q["p10"], cfg_q["p90"]]
    if mp_q:
        edges["megapixels_outside_p10_p90"] = [mp_q["p10"], mp_q["p90"]]
    if lora_wq:
        edges["lora_weight_outside_p10_p90"] = [lora_wq["p10"], lora_wq["p90"]]
    rare_ss = _rare_categorical(samp_sched_iw, max_share=0.01, limit=5)
    if rare_ss:
        edges["sampler_scheduler_rare"] = rare_ss
    rare_clip = _rare_categorical(clip_iw, max_share=0.02, limit=4)
    if rare_clip:
        edges["clip_skip_rare"] = rare_clip

    candidate_defaults: dict[str, Any] = {
        "basis": f"reaction-weighted first_pass (n={pool_n})",
        "steps_median": steps_q.get("p50"),
        "steps_iqr": [steps_q["p25"], steps_q["p75"]] if "p25" in steps_q else None,
        "cfg_median": cfg_q.get("p50"),
        "cfg_iqr": [cfg_q["p25"], cfg_q["p75"]] if "p25" in cfg_q else None,
        **({"guidance_median": guidance_q["p50"], "guidance_iqr": [guidance_q["p25"], guidance_q["p75"]]} if guidance_q else {}),
        "top_sampler": best_ss[0],
        "top_scheduler": best_ss[1],
        "top_sampler_scheduler_share": top_ss[0]["weight_share"] if top_ss else None,
        "top_resolution": best_res,
        "clip_skip_mode": best_clip,
        "clip_skip_recorded_count": len(clip_iw) if clip_iw else None,
        "dominant_prompt_style": top_pstyle[0]["value"] if top_pstyle else None,
        "negative_prompt_used_share": neg_w_share,
        "lora_used_share": lora_w_share,
        "emphasis_syntax_share": emph_w_share,
    }
    candidate_defaults = {k: v for k, v in candidate_defaults.items() if v is not None}

    # Separate second-pass (hires/upscale/img2img/inpaint/refine) and detail-pass (detailer) distributions.
    # NEVER mixed with each other or into first-pass distributions; omitted when < min_stat_n ("too few").
    def _summarize_pass_samples(samples: list[tuple[dict[str, Any], float]]) -> dict[str, Any] | None:
        if len(samples) < min_stat_n:
            return None
        p_steps = [
            (float(ls["steps"]), w)
            for ls, w in samples
            if isinstance(ls.get("steps"), int) and 1 <= ls["steps"] <= 150
        ]
        p_cfg = [
            (float(ls["cfg"]), w)
            for ls, w in samples
            if isinstance(ls.get("cfg"), (int, float)) and 0.5 <= ls["cfg"] <= 30.0
        ]
        p_ss = [
            (f"{ls['sampler']}:{ls['scheduler']}", w)
            for ls, w in samples
            if ls.get("sampler") and ls.get("scheduler")
        ]
        p_den = [
            (float(ls["denoise"]), w)
            for ls, w in samples
            if isinstance(ls.get("denoise"), (int, float)) and 0.0 < float(ls["denoise"]) < 1.0
        ]
        out_p: dict[str, Any] = {"n": len(samples)}
        ps_q = _quantiles_with_meta(p_steps, min_n=min_stat_n)
        pc_q = _quantiles_with_meta(p_cfg, min_n=min_stat_n)
        pd_q = _quantiles_with_meta(p_den, min_n=min_stat_n)
        pss = _weighted_top_compact(p_ss, top_k=4)
        if ps_q:
            out_p["steps"] = ps_q
        if pc_q:
            out_p["cfg"] = pc_q
        if pd_q:
            out_p["denoise"] = pd_q
        if pss:
            out_p["sampler_scheduler"] = pss
        return out_p if len(out_p) > 1 else None

    second_pass_distributions = _summarize_pass_samples([
        (r["second_settings"], r["weight"])
        for r in rows
        if isinstance(r.get("second_settings"), dict)
    ])
    detail_pass_distributions = _summarize_pass_samples([
        (r["detail_settings"], r["weight"])
        for r in rows
        if isinstance(r.get("detail_settings"), dict)
    ])

    # Broad style split: keep ONLY styles with >= min_stat_n confirmed first_pass rows (omit empty / "too few").
    by_style: dict[str, Any] = {}
    if include_by_style:
        for st in BROAD_STYLES:
            st_all = [r for r in rows if r["broad_style"] == st]
            st_first = [r for r in st_all if r["pass_role"] == "first_pass"]
            if len(st_first) < min_stat_n:
                continue
            st_w = sum(r["weight"] for r in st_all)
            st_fw = sum(r["weight"] for r in st_first) or 1.0
            entry: dict[str, Any] = {
                "n": len(st_all),
                "first_pass_n": len(st_first),
                "reaction_share": round(st_w / total_w_all, 4),
            }
            sq = _quantiles_with_meta(
                [(float(r["first_settings"]["steps"]), r["weight"]) for r in st_first if isinstance(r["first_settings"].get("steps"), int)],
                min_n=min_stat_n,
            )
            cq = _quantiles_with_meta(
                [(float(r["first_settings"]["cfg"]), r["weight"]) for r in st_first if isinstance(r["first_settings"].get("cfg"), (int, float))],
                min_n=min_stat_n,
            )
            gq = _quantiles_with_meta(
                [(float(r["first_settings"]["guidance"]), r["weight"]) for r in st_first
                 if isinstance(r["first_settings"].get("guidance"), (int, float))],
                min_n=min_stat_n,
            )
            if sq:
                entry["steps"] = sq
            if cq:
                entry["cfg"] = cq
            if gq:
                entry["guidance"] = gq
            sss = _weighted_top_compact(
                [(f"{r['first_settings']['sampler']}:{r['first_settings']['scheduler']}", r["weight"])
                 for r in st_first if r["first_settings"].get("sampler") and r["first_settings"].get("scheduler")],
                top_k=3,
            )
            sres = _weighted_top_compact(
                [(f"{r['first_settings']['width']}x{r['first_settings']['height']}", r["weight"])
                 for r in st_first if isinstance(r["first_settings"].get("width"), int) and isinstance(r["first_settings"].get("height"), int)],
                top_k=3,
            )
            if sss:
                entry["sampler_scheduler"] = sss
            if sres:
                entry["resolution"] = sres
            entry["lora_used_share"] = round(sum(r["weight"] for r in st_first if r["parsed"].get("uses_lora")) / st_fw, 4)
            entry["negative_used_share"] = round(sum(r["weight"] for r in st_first if r["parsed"].get("has_negative")) / st_fw, 4)
            st_ps = _weighted_top_compact([(str(r["parsed"]["prompt_style"]), r["weight"]) for r in st_first if r["parsed"].get("prompt_style")], top_k=2)
            if st_ps:
                entry["prompt_style"] = st_ps[0]["value"]
            by_style[st] = entry
        if require_multi_style and len(by_style) < 2:
            by_style = {}

    # Compact distributions dict: omit empty and "too few" subfields.
    dists: dict[str, Any] = {"first_pass_n": pool_n}
    if steps_q:
        dists["steps"] = steps_q
    if cfg_q:
        dists["cfg"] = cfg_q
    if guidance_q:
        dists["guidance"] = guidance_q
    if top_ss:
        dists["sampler_scheduler"] = top_ss
        dists["sampler_scheduler_n"] = len(samp_sched_iw)
    if top_res:
        dists["resolution"] = top_res
        dists["resolution_n"] = len(res_iw)
    if mp_q:
        dists["megapixels"] = mp_q
    if len(clip_iw) >= min_stat_n:
        dists["clip_skip"] = {"recorded_n": len(clip_iw), "distribution": top_clip}
    if include_vae:
        top_vae = _weighted_top_compact(vae_iw, top_k=4)
        if top_vae:
            dists["vae"] = top_vae
    lora_dist: dict[str, Any] = {
        "n": pool_n,
        "used_weight_share": lora_w_share,
        "count_distribution": _weighted_top_compact(lora_cnt_iw, top_k=5),
    }
    if lora_wq:
        lora_dist["weight_quantiles"] = lora_wq
    if top_loras:
        lora_dist["top_loras"] = top_loras
    dists["lora"] = lora_dist
    if second_pass:
        dists["second_pass"] = second_pass
    if top_pstyle:
        dists["prompt_style"] = top_pstyle
        dists["prompt_style_n"] = len(pstyle_iw)
    dists["emphasis_weight_share"] = emph_w_share
    neg_dist: dict[str, Any] = {"n": pool_n, "used_weight_share": neg_w_share}
    if neg_wq:
        neg_dist["word_count_quantiles"] = neg_wq
    if top_neg_tokens:
        neg_dist["top_tokens"] = top_neg_tokens
    dists["negative_prompt"] = neg_dist
    if edges:
        dists["edges"] = edges

    out: dict[str, Any] = {
        "survey_n": n,
        "status": "ok",
        "complete_metadata_share": share(len(complete)),
        "single_pass_share_of_complete": share(len(single), len(complete)),
        "comfyui_workflow_share": share(sum(1 for r in rows if r["parsed"]["comfy_workflow"])),
        "a1111_forge_share": share(sum(1 for r in rows if r["parsed"]["a1111_forge"])),
        "lora_share": share(sum(1 for r in with_meta if r["parsed"]["uses_lora"]), len(with_meta)),
        "pass_breakdown": pass_breakdown,
        "candidate_defaults": candidate_defaults,
        "distributions": dists,
    }
    if second_pass_distributions:
        out["second_pass_distributions"] = second_pass_distributions
    if detail_pass_distributions:
        out["detail_pass_distributions"] = detail_pass_distributions
    if by_style:
        out["by_style"] = by_style
    return out


def _load_chains_index(chains_path: Path | None) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    if chains_path is None or not chains_path.is_file():
        return {}, {"used": False}
    doc = json.loads(chains_path.read_text(encoding="utf-8"))
    index: dict[int, dict[str, Any]] = {}
    rows = doc if isinstance(doc, list) else (
        doc.get("rows") or doc.get("images") or doc.get("chains") or (
            [{"id": int(k), **v} for k, v in doc.items() if str(k).isdigit() and isinstance(v, dict)]
            if isinstance(doc, dict) else []
        )
    )
    for row in rows:
        if isinstance(row, dict):
            iid = row.get("id", row.get("image_id"))
            if isinstance(iid, int):
                index[iid] = row
            elif isinstance(iid, str) and iid.isdigit():
                index[int(iid)] = row
    return index, {"used": True, "path": chains_path.name, "indexed_images": len(index)}


def build_from_liked_pool(
    pool_path: Path,
    *,
    corpus_path: Path | None = None,
    chains_path: Path | None = None,
    meta_cache_path: Path | None = None,
    lora_cache_path: Path | None = None,
    write_path: Path | None = None,
    earlier_path: Path | None = None,
    min_checkpoint_n: int = 50,
    min_stat_n: int = 30,
    updated: str | None = None,
) -> dict[str, Any]:
    """Rebuild `workflows/artpipe/tuning/civitai_defaults.json` from the rated-safe liked pool.

    Emits strictly aggregate distributions (no prompts, author names, image URLs or image IDs).
    Keeps first-pass settings apart from later passes and unplaced rows. A family with too few pictures in the pool keeps
    its row from the table at `earlier_path`, whose ranges are of single-pass pictures too.
    """
    updated = updated or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    corpus_style_map: dict[int, str] = {}
    if corpus_path and corpus_path.is_file():
        with corpus_path.open(encoding="utf-8") as cf:
            for line in cf:
                if line.strip():
                    d = json.loads(line)
                    if isinstance(d.get("id"), int) and d.get("style"):
                        corpus_style_map[d["id"]] = str(d["style"])

    chains_index, chains_info = _load_chains_index(chains_path)

    meta_cache = json.loads(meta_cache_path.read_text(encoding="utf-8")) if (meta_cache_path and meta_cache_path.is_file()) else {"versions": {}, "hashes": {}, "models": {}}
    lora_cache = json.loads(lora_cache_path.read_text(encoding="utf-8")) if (lora_cache_path and lora_cache_path.is_file()) else {"versions": {}, "hashes": {}}

    cache_hash_to_ver: dict[str, int] = {}
    for h, info in (meta_cache.get("hashes") or {}).items():
        if isinstance(info, dict) and info.get("versionId"):
            cache_hash_to_ver[str(h).lower()] = int(info["versionId"])
    for vk, vinfo in (meta_cache.get("versions") or {}).items():
        if isinstance(vinfo, dict) and vinfo.get("id"):
            for fi in vinfo.get("files") or []:
                if fi.get("autov2"):
                    cache_hash_to_ver.setdefault(str(fi["autov2"]).lower(), int(vinfo["id"]))
                if fi.get("sha256"):
                    cache_hash_to_ver.setdefault(str(fi["sha256"])[:10].lower(), int(vinfo["id"]))

    # Pass 1: parse pool.jsonl and collect co-occurring checkpoint aliases
    all_rows: list[dict[str, Any]] = []
    stream_prefix_counts: Counter[str] = Counter()
    closed_api_counts: dict[str, list[Any]] = defaultdict(lambda: [0, 0.0, 0, 0])  # total, weight, fam, tag
    hash_to_ver_local: dict[tuple[str, str], Counter[int]] = defaultdict(Counter)
    name_to_ver_local: dict[tuple[str, str], Counter[int]] = defaultdict(Counter)
    name_to_hash_local: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    total_images = 0
    total_weight = 0.0
    total_tag_images = 0
    total_tag_weight = 0.0

    with pool_path.open(encoding="utf-8") as pf:
        for line in pf:
            if not line.strip():
                continue
            d = json.loads(line)
            total_images += 1
            bm = str(d.get("base_model") or "")
            w = float(d.get("weight") or max(1, reaction_total(d.get("stats"))))
            total_weight += w
            stream_raw = str(d.get("stream") or "")
            st_prefix = stream_raw.split(":", 1)[0] if ":" in stream_raw else (stream_raw or "unknown")
            stream_prefix_counts[st_prefix] += 1
            is_tag_stream = st_prefix == "image-tag"
            if is_tag_stream:
                total_tag_images += 1
                total_tag_weight += w

            if bm in _CLOSED_API_BASE_MODELS:
                ca = closed_api_counts[bm]
                ca[0] += 1
                ca[1] += w
                if st_prefix == "fam":
                    ca[2] += 1
                elif is_tag_stream:
                    ca[3] += 1
                continue

            parsed = parse_image_record({**d, "baseModel": bm, "modelVersionIds": d.get("model_version_ids") or []})
            iid = d.get("id")
            chain_row = chains_index.get(int(iid)) if isinstance(iid, int) else None
            pass_role, first_settings, second_settings, detail_settings = _classify_pass_role(parsed, chain_row)
            if POOL_BASE_MODEL_TO_FAMILY.get(bm, ("",))[0] in GUIDANCE_FAMILIES:
                first_settings, second_settings, detail_settings = map(
                    split_guidance, (first_settings, second_settings, detail_settings))
            bstyle = classify_broad_style(d, corpus_style_map)

            # Resolve checkpoint identity
            cvids = parsed.get("checkpoint_version_ids") or []
            ver = cvids[0] if len(cvids) == 1 else None
            mname = parsed.get("model_name")
            if ver is None and isinstance(mname, str):
                m_urn = re.search(r"urn:air:[^:]+:checkpoint:civitai:\d+@(\d+)", mname)
                if m_urn:
                    ver = int(m_urn.group(1))
            res_name = None
            all_mvids = set(int(v) for v in (d.get("model_version_ids") or []) if isinstance(v, int))
            for r in parsed.get("all_resources") or []:
                if r.get("modelVersionId"):
                    all_mvids.add(int(r["modelVersionId"]))
                if r.get("type") in ("checkpoint", "model"):
                    if not res_name and r.get("name"):
                        res_name = str(r["name"])
                    if ver is None and r.get("modelVersionId"):
                        ver = int(r["modelVersionId"])
            mhash = parsed.get("model_hash")
            if ver is None and mhash and mhash in cache_hash_to_ver:
                ver = cache_hash_to_ver[mhash]
            disp_name = res_name or (mname if isinstance(mname, str) and not mname.startswith("urn:air:") else None)
            nkey = _norm_ckpt_name(disp_name)
            if ver and mhash:
                hash_to_ver_local[(bm, mhash)][ver] += 1
            if ver and nkey:
                name_to_ver_local[(bm, nkey)][ver] += 1
            if mhash and nkey:
                name_to_hash_local[(bm, nkey)][mhash] += 1

            all_rows.append({
                "bm": bm,
                "weight": w,
                "stream_prefix": st_prefix,
                "is_tag_stream": is_tag_stream,
                "broad_style": bstyle,
                "parsed": parsed,
                "pass_role": pass_role,
                "first_settings": first_settings,
                "second_settings": second_settings,
                "detail_settings": detail_settings,
                "ver": ver,
                "mhash": mhash,
                "nkey": nkey,
                "disp_name": disp_name,
                "all_mvids": all_mvids,
            })

    # Pass 2: group rows by family and canonical checkpoint
    fam_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        bm = row["bm"]
        if bm in POOL_BASE_MODEL_TO_FAMILY:
            fid = POOL_BASE_MODEL_TO_FAMILY[bm][0]
            fam_rows[fid].append(row)
        for sub_fid, (_, _, sub_vids, _) in _SUBSET_FAMILIES.items():
            if row["all_mvids"] & sub_vids:
                fam_rows[sub_fid].append(row)

    # Ensure all 16 original families + all mapped families with >= min_stat_n exist in output
    original_ids = [f["id"] for f in FAMILIES]
    fam_meta_map: dict[str, tuple[str, list[str], str | None]] = {}
    for _, (fid, label, amodels) in POOL_BASE_MODEL_TO_FAMILY.items():
        fam_meta_map[fid] = (label, amodels, None)
    for sub_fid, (label, amodels, _, parent_fid) in _SUBSET_FAMILIES.items():
        fam_meta_map[sub_fid] = (label, amodels, parent_fid)

    ordered_fids: list[str] = list(original_ids)
    for fid in sorted(fam_rows, key=lambda k: -len(fam_rows[k])):
        if fid not in ordered_fids and len(fam_rows[fid]) >= min_stat_n:
            ordered_fids.append(fid)

    versions_meta = meta_cache.get("versions") or {}
    models_meta = meta_cache.get("models") or {}

    families_out: dict[str, Any] = {}
    too_few_families: dict[str, Any] = {}
    for fid in ordered_fids:
        label, amodels, subset_of = fam_meta_map[fid]
        rows = fam_rows.get(fid, [])
        summ = _summarize_bucket(rows, min_stat_n=min_stat_n, lora_cache=lora_cache, top_lora_limit=10, include_by_style=True)
        if summ.get("status") != "ok":
            too_few_families[fid] = {
                "label": label,
                "images": len(rows),
                "first_pass": (summ.get("pass_breakdown") or {}).get("first_pass", 0),
                "status": "too few",
            }
            continue

        fam_n = len(rows)
        fam_w = sum(r["weight"] for r in rows)
        fam_quota_n = sum(1 for r in rows if r["stream_prefix"] == "fam")
        fam_tag_n = sum(1 for r in rows if r["is_tag_stream"])
        fam_tag_w = sum(r["weight"] for r in rows if r["is_tag_stream"])

        pool_share: dict[str, Any] = {
            "images": fam_n,
            "image_share": round(fam_n / total_images, 5) if total_images else 0.0,
            "reaction_weight": round(fam_w, 1),
            "reaction_share": round(fam_w / total_weight, 5) if total_weight else 0.0,
            "from_fam_quota": fam_quota_n,
            "from_tag_streams": fam_tag_n,
            "tag_stream_image_share": round(fam_tag_n / total_tag_images, 5) if total_tag_images else 0.0,
            "tag_stream_reaction_share": round(fam_tag_w / total_tag_weight, 5) if total_tag_weight else 0.0,
        }
        if subset_of:
            pool_share["subset_of"] = subset_of

        # Group popular checkpoints (>= min_checkpoint_n) within this family
        ck_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            bm = r["bm"]
            ver, mhash, nkey = r["ver"], r["mhash"], r["nkey"]
            if ver is None and mhash and hash_to_ver_local[(bm, mhash)]:
                ver = hash_to_ver_local[(bm, mhash)].most_common(1)[0][0]
            if ver is None and nkey and name_to_ver_local[(bm, nkey)]:
                ver = name_to_ver_local[(bm, nkey)].most_common(1)[0][0]
            if ver is None and mhash is None and nkey and name_to_hash_local[(bm, nkey)]:
                mhash = name_to_hash_local[(bm, nkey)].most_common(1)[0][0]
            ck_id = f"ver:{ver}" if ver else (f"hash:{mhash}" if mhash else (f"name:{nkey}" if nkey else None))
            if ck_id:
                ck_groups[ck_id].append(r)

        checkpoints_out: dict[str, Any] = {}
        too_few_ckpts = 0
        big_ckpts = [(ck_id, ck_rows) for ck_id, ck_rows in ck_groups.items() if len(ck_rows) >= min_checkpoint_n]
        big_ckpts.sort(key=lambda kv: (-sum(r["weight"] for r in kv[1]), -len(kv[1]), kv[0]))
        for ck_id, ck_rows in big_ckpts:
            ck_summ = _summarize_bucket(
                ck_rows,
                min_stat_n=min_stat_n,
                lora_cache=lora_cache,
                top_lora_limit=0,
                include_by_style=True,
                include_top_loras=False,
                include_vae=False,
                require_multi_style=True,
            )
            if ck_summ.get("status") != "ok":
                too_few_ckpts += 1
                continue
            ck_w = sum(r["weight"] for r in ck_rows)
            ck_n = len(ck_rows)
            ver_id = int(ck_id[4:]) if ck_id.startswith("ver:") else None
            vi = versions_meta.get(str(ver_id)) if ver_id is not None else None
            if not isinstance(vi, dict) or "_error" in vi:
                vi = None
            mid = vi.get("modelId") if vi else None
            mi = models_meta.get(str(mid)) if mid is not None else None
            if not isinstance(mi, dict) or "_error" in mi:
                mi = None

            if mi and vi and mi.get("name"):
                ck_name = f"{mi['name']} — {vi.get('name')}" if vi.get("name") else str(mi["name"])
            else:
                name_ctr = Counter(r["disp_name"] for r in ck_rows if r.get("disp_name"))
                ck_name = name_ctr.most_common(1)[0][0] if name_ctr else ck_id

            hashes = sorted({r["mhash"] for r in ck_rows if r.get("mhash") and r["mhash"] != "0000000000"})[:4]
            comm_use = mi.get("allowCommercialUse") if mi else None
            ck_entry: dict[str, Any] = {"name": ck_name}
            if mid is not None:
                ck_entry["model_id"] = mid
            if ver_id is not None:
                ck_entry["version_id"] = ver_id
            if hashes:
                ck_entry["hashes"] = hashes
            if vi and vi.get("publishedAt"):
                ck_entry["published_at"] = str(vi["publishedAt"])[:10]
            if comm_use is not None:
                ck_entry["civitai_commercial_use"] = comm_use
            ck_entry["share"] = {
                "images": ck_n,
                "reaction_weight": round(ck_w, 1),
                "share_of_family_images": round(ck_n / fam_n, 4) if fam_n else 0.0,
                "share_of_family_weight": round(ck_w / fam_w, 4) if fam_w else 0.0,
                "share_of_pool_images": round(ck_n / total_images, 5) if total_images else 0.0,
                "from_fam_quota": sum(1 for r in ck_rows if r["stream_prefix"] == "fam"),
                "from_tag_streams": sum(1 for r in ck_rows if r["is_tag_stream"]),
            }
            ck_entry["pass_breakdown"] = ck_summ["pass_breakdown"]
            ck_entry["candidate_defaults"] = ck_summ["candidate_defaults"]
            ck_entry["distributions"] = ck_summ["distributions"]
            if ck_summ.get("second_pass_distributions"):
                ck_entry["second_pass_distributions"] = ck_summ["second_pass_distributions"]
            if ck_summ.get("detail_pass_distributions"):
                ck_entry["detail_pass_distributions"] = ck_summ["detail_pass_distributions"]
            if ck_summ.get("by_style"):
                ck_entry["by_style"] = ck_summ["by_style"]
            checkpoints_out[ck_id] = ck_entry

        fam_entry: dict[str, Any] = {
            "label": label,
            "artpipe_models": amodels,
            "pool_share": pool_share,
            **summ,
        }
        if checkpoints_out:
            fam_entry["checkpoints"] = checkpoints_out
        if too_few_ckpts:
            fam_entry["too_few_checkpoints_omitted"] = too_few_ckpts
        families_out[fid] = fam_entry

    earlier = json.loads(earlier_path.read_text(encoding="utf-8")).get("families", {}) if earlier_path and earlier_path.is_file() else {}
    for fid in [fid for fid in too_few_families if (earlier.get(fid, {}).get("candidate_defaults") or {}).get("basis")]:
        families_out[fid] = {**earlier[fid], "source": "an earlier survey of up to 400 pictures; the pool has too few"}

    collection: dict[str, Any] = {
        "source": "data/artpipe/civitai/liked_pool/pool.jsonl",
        "total_images": total_images,
        "total_reaction_weight": round(total_weight, 1),
        "nsfw_filter": "None (rated-safe only)",
        "reaction_formula": "like + heart + 0.5*laugh + 0.5*cry",
        "streams_breakdown": dict(stream_prefix_counts.most_common()),
        "tag_stream_images": total_tag_images,
        "tag_stream_reaction_weight": round(total_tag_weight, 1),
        "quota_warning": (
            "Do not read pool image counts as raw global popularity: 18,428 images came from explicit per-family "
            "top-reaction quotas (stream prefix 'fam'), 1,462 from model-tag streams ('tag'), and 33,401 from "
            "cross-family style/subject tag streams ('image-tag'). Use tag_stream_image_share and "
            "tag_stream_reaction_share to compare organic share across tagged liked pictures; families with "
            "from_tag_streams=0 were reached only by explicit family quota."
        ),
        "pass_separation_note": (
            "First-pass (distributions), second-pass (second_pass_distributions: hires/upscale/img2img/inpaint/refine), "
            "and detail-pass (detail_pass_distributions: detailer/ADetailer) ranges are kept strictly apart; later_pass "
            "and unplaced rows never enter first-pass ranges. Empty and 'too few' (<30 rows) entries are omitted."
        ),
        "chains_trace": chains_info,
        "min_stat_n": min_stat_n,
        "min_checkpoint_n": min_checkpoint_n,
    }
    if too_few_families:
        collection["too_few_families"] = too_few_families
    if closed_api_counts:
        collection["closed_api_families"] = {
            bm: {
                "images": vals[0],
                "image_share": round(vals[0] / total_images, 5) if total_images else 0.0,
                "reaction_weight": round(vals[1], 1),
                "from_fam_quota": vals[2],
                "from_tag_streams": vals[3],
            }
            for bm, vals in sorted(closed_api_counts.items(), key=lambda kv: -kv[1][0])
        }

    doc = {
        "schema": DEFAULTS_SCHEMA,
        "updated": updated,
        "seed_noise_note": (
            "A1111/Forge and ComfyUI numeric seeds produce different initial Gaussian noise tensors "
            "and treat prompt emphasis (word:w) normalization differently; exact pixel reproduction requires matching the generator RNG."
        ),
        "collection": collection,
        "families": families_out,
    }

    if write_path is not None:
        write_path.parent.mkdir(parents=True, exist_ok=True)
        # Compact serialization: one compact JSON line per family for fast load and clean diffs.
        head_items = [
            f"{json.dumps(k, ensure_ascii=False)}:{json.dumps(doc[k], separators=(',', ':'), ensure_ascii=False)}"
            for k in ("schema", "updated", "seed_noise_note", "collection")
        ]
        fam_lines = [
            f"{json.dumps(fid, ensure_ascii=False)}:{json.dumps(fval, separators=(',', ':'), ensure_ascii=False)}"
            for fid, fval in families_out.items()
        ]
        payload = "{\n" + ",\n".join(head_items) + ',\n"families":{\n' + ",\n".join(fam_lines) + "\n}\n}\n"
        write_path.write_text(payload, encoding="utf-8")
    return doc


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Build Civitai mined settings defaults.")
    parser.add_argument("--from-liked-pool", action="store_true", help="Build from local rated-safe liked_pool/pool.jsonl")
    parser.add_argument("--pool", type=Path, default=root / "data/artpipe/civitai/liked_pool/pool.jsonl")
    parser.add_argument("--corpus", type=Path, default=root / "data/artpipe/civitai/liked_pool/corpus.jsonl")
    parser.add_argument("--chains", type=Path, default=None, help="Optional x10-flowsdata chains.json for graph-traced pass split")
    parser.add_argument("--meta-cache", type=Path, default=root / "output/x10/liked/checkpoint_meta_cache.json")
    parser.add_argument("--lora-cache", type=Path, default=root / "output/x10/liked/lora_meta_cache.json")
    parser.add_argument("--earlier", type=Path, default=root / "workflows/artpipe/tuning/civitai_defaults.json",
                        help="Table whose rows stay for families with too few pictures in the pool")
    parser.add_argument("--out", type=Path, default=root / "workflows/artpipe/tuning/civitai_defaults.json")
    args = parser.parse_args(argv)

    if args.from_liked_pool:
        doc = build_from_liked_pool(
            args.pool,
            corpus_path=args.corpus if args.corpus.is_file() else None,
            chains_path=args.chains if (args.chains and args.chains.is_file()) else None,
            meta_cache_path=args.meta_cache if args.meta_cache.is_file() else None,
            lora_cache_path=args.lora_cache if args.lora_cache.is_file() else None,
            write_path=args.out,
            earlier_path=args.earlier,
        )
        ckpts = sum(len(f.get("checkpoints") or {}) for f in doc["families"].values())
        print(json.dumps({"ok": True, "mode": "liked_pool", "families": len(doc["families"]), "checkpoints": ckpts,
                          "chains_used": bool(doc["collection"]["chains_trace"].get("used"))}))
        return 0

    doc = run_survey(write_checked_in_path=args.out)
    print(json.dumps({"ok": True, "families": len(doc["families"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

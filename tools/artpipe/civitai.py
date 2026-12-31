"""Public Civitai discovery, priors, safetensors header inspection, and compatibility checks.

Exposes factual, token-compact JSON for calling AI agents (`./art models --search`,
`./art models --priors`, `./art models civitai:ID`, `./art describe civitai`) and feeds
model-tuning priors (`civitai.priors(...)`) without accounts, hidden presets, or licence gates.

Rules enforced:
- Public REST v1 API only (`civitai_cache.fetch_json`), no login or token bypass.
- No content filter by default. `sfw_only=True` (or the `civitai_sfw` setting) is the opt-in filter: NSFW
  limited to `None` / `false` in queries and scrubbed before disk persistence.
- Image metadata parsed exclusively via shared `civitai_survey.parse_image_record`.
- Safetensors headers inspected exclusively in isolated `python -I -S -B` subprocesses
  (via local file read or 2-request HTTP 206 Range read; never unpickled).
- Top-level imports stay stdlib-only.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import threading
from typing import Any
import urllib.error
import zlib

import civitai_cache
import host_info
import civitai_survey
import model_fetch

PRIORS_SCHEMA = "artpipe.civitai_priors/1"
SEARCH_SCHEMA = "artpipe.civitai_search/1"
SHORTLIST_SCHEMA = "artpipe.model_shortlist/1"
TUNED_PROFILE_SCHEMA = "artpipe.tuned_profile/1"
MODEL_COMPARISON_SCHEMA = "artpipe.model_comparison/1"
HEADER_CACHE_SCHEMA = "artpipe.civitai_header_cache/2"     # 2: header and keys are compared
MIN_PRIOR_SAMPLE = 5
SINGLE_PASS_FALLBACK_MIN = 10
DEFAULT_SAMPLE_LIMIT = 100
MIB = 2**20
RIGHTS_ORDER = ("no", "unknown", "conditional", "yes")

FAMILY_TO_CIVITAI_BASES: dict[str, tuple[str, ...]] = {
    "sdxl": ("SDXL 1.0", "Illustrious", "NoobAI", "Pony", "SDXL Lightning", "SDXL Hyper", "SDXL Distilled"),
    "klein": ("Flux.2 Klein 4B", "Flux.2 Klein 4B-base", "Flux.2 Klein 9B", "Flux.2 Klein 9B-base"),
    "qwenedit": ("Qwen", "Qwen 2.1"),
    "zimage": ("ZImageTurbo", "ZImageBase"),
    "anime": ("Anima",),
}

CIVITAI_TYPE_TO_API: dict[str, str] = {
    "checkpoint": "Checkpoint",
    "lora": "LORA",
    "locon": "LoCon",
    "dora": "DoRA",
    "controlnet": "Controlnet",
    "vae": "VAE",
    "upscaler": "Upscaler",
}

QUALITY_PREFIX_TAGS = frozenset({
    "masterpiece", "best quality", "high quality", "amazing quality", "very aesthetic",
    "absurdres", "highres", "newest", "recent", "ultra-detailed", "extremely detailed",
    "score_9", "score_8_up", "score_7_up", "score_6_up", "source_anime",
})

GENERIC_CAPTION_FILLER = frozenset({
    "1girl", "1boy", "2girls", "solo", "looking at viewer", "simple background",
    "white background", "grey background", "black background", "no humans", "smile",
    "closed mouth", "open mouth", "upper body", "full body", "cowboy shot", "portrait",
    "standing", "sitting", "long hair", "short hair", "breasts", "blush", "shirt",
    "dress", "skirt", "pants", "male focus", "multiple girls", "day", "outdoors", "indoors",
    "all", "misc",
})

# Executed exclusively inside `[sys.executable, "-I", "-S", "-B", "-c", _ISOLATED_HEADER_INSPECTOR, mode, target]`.
_ISOLATED_HEADER_INSPECTOR = r'''
import json
import os
import stat
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request

VALID_DTYPES = {
    "BOOL", "U8", "I8", "F8_E5M2", "F8_E4M3", "F8_E8M0", "F4",
    "I16", "U16", "F16", "BF16", "I32", "U32", "F32", "F64", "I64", "U64",
}
DTYPE_LABELS = {
    "F16": "fp16", "BF16": "bf16", "F32": "fp32", "F64": "fp64",
    "F8_E4M3": "fp8", "F8_E5M2": "fp8", "I8": "int8", "U8": "int8",
}
FORBIDDEN_EXTS = (".ckpt", ".pt", ".pth", ".bin", ".pkl", ".pickle", ".zip")
UA = "artpipe-civitai-header/1.0"

mode = sys.argv[1]
target = sys.argv[2]

if mode == "file":
    st = os.lstat(target)
    if not stat.S_ISREG(st.st_mode):
        raise SystemExit("refused: not a regular file")
    if not target.lower().endswith(".safetensors"):
        raise SystemExit("refused: only .safetensors files are allowed")
    total_bytes = st.st_size
    if total_bytes < 16:
        raise SystemExit("refused: file too small for safetensors header")
    with open(target, "rb") as fh:
        head8 = fh.read(8)
        (hlen,) = struct.unpack("<Q", head8)
        if hlen <= 0 or hlen > 64 * 1024 * 1024 or 8 + hlen > total_bytes:
            raise SystemExit(f"refused: invalid safetensors header length {hlen}")
        raw_header = fh.read(hlen)
        if len(raw_header) != hlen:
            raise SystemExit("refused: truncated safetensors header")
    transport = "local_file"
elif mode == "url":
    parsed_u = urllib.parse.urlsplit(target)
    if parsed_u.scheme != "https":
        raise SystemExit("refused: remote header inspection requires https")

    def range_get(start, end):
        req = urllib.request.Request(
            target,
            headers={"User-Agent": UA, "Range": f"bytes={start}-{end}", "Accept": "*/*"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = int(getattr(resp, "status", 200) or 200)
                final_url = resp.geturl()
                url_path = urllib.parse.urlsplit(final_url).path.lower()
                disp = resp.headers.get("Content-Disposition") or ""
                if any(url_path.endswith(ext) for ext in FORBIDDEN_EXTS):
                    raise SystemExit(f"refused: redirected to non-safetensors file {url_path}")
                if "filename=" in disp.lower() and ".safetensors" not in disp.lower():
                    raise SystemExit(f"refused: Content-Disposition is not .safetensors ({disp[:100]})")
                cr = resp.headers.get("Content-Range") or resp.headers.get("content-range") or ""
                body = resp.read(end - start + 2)
                return status, cr, body
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                print(json.dumps({
                    "inspected": False,
                    "transport": "http_range",
                    "anonymous_download": False,
                    "http_status": int(exc.code),
                    "reason": f"login_required_http_{exc.code}",
                }))
                raise SystemExit(0)
            raise SystemExit(f"http_error_{exc.code}")

    st1, cr1, head8 = range_get(0, 7)
    if st1 != 206 or len(head8) != 8:
        raise SystemExit(f"range_unsupported: status={st1} len={len(head8)}")
    total_bytes = int(cr1.split("/")[-1]) if "/" in cr1 and cr1.split("/")[-1].isdigit() else None
    (hlen,) = struct.unpack("<Q", head8)
    if hlen <= 0 or hlen > 16 * 1024 * 1024:
        raise SystemExit(f"refused: invalid remote safetensors header length {hlen}")
    if total_bytes is not None and 8 + hlen > total_bytes:
        raise SystemExit("refused: header exceeds remote Content-Range size")
    st2, _, raw_header = range_get(8, 8 + hlen - 1)
    if st2 != 206 or len(raw_header) != hlen:
        raise SystemExit(f"truncated_header: status={st2} got={len(raw_header)} expected={hlen}")
    transport = "http_range_206"
else:
    raise SystemExit(f"unknown mode {mode}")

try:
    header = json.loads(raw_header.decode("utf-8"))
except Exception as exc:
    raise SystemExit(f"refused: malformed JSON header ({exc})")
if not isinstance(header, dict):
    raise SystemExit("refused: safetensors header must be a JSON object")

raw_meta = header.get("__metadata__")
if raw_meta is not None and not isinstance(raw_meta, dict):
    raise SystemExit("refused: __metadata__ must be an object")
raw_meta = raw_meta or {}

data_limit = (total_bytes - 8 - hlen) if total_bytes is not None else None
dtype_bytes = {}
all_keys = []
ranks = set()
hidden_dims = set()
has_dora = False
has_te_weights = False

for k, info in header.items():
    if k == "__metadata__":
        continue
    all_keys.append(k)
    if not isinstance(info, dict):
        raise SystemExit(f"refused: tensor entry {k!r} is not an object")
    dt = info.get("dtype")
    shape = info.get("shape")
    offs = info.get("data_offsets")
    if dt not in VALID_DTYPES:
        raise SystemExit(f"refused: unsupported tensor dtype {dt!r}")
    if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
        raise SystemExit(f"refused: invalid shape on {k!r}")
    if (not isinstance(offs, list) or len(offs) != 2
            or any(type(o) is not int for o in offs)
            or offs[0] < 0 or offs[1] < offs[0]
            or (data_limit is not None and offs[1] > data_limit)):
        raise SystemExit(f"refused: invalid data_offsets on {k!r}")
    dtype_bytes[dt] = dtype_bytes.get(dt, 0) + (offs[1] - offs[0])
    kl = k.lower()
    if "dora_scale" in kl:
        has_dora = True
    if (
        kl.startswith(("lora_te", "te_", "te1_", "te2_", "text_encoder", "text_encoders", "clip_l", "clip_g", "t5xxl"))
        or ".lora_te" in kl
        or ".text_encoder" in kl
    ):
        has_te_weights = True
    if any(tok in kl for tok in ("lora_down.weight", ".lora_a.weight", "lora_a.default.weight")) and len(shape) >= 2:
        if 0 < shape[0] <= 1024:
            ranks.add(int(shape[0]))
        if ("img_attn." in kl or "txt_attn." in kl or "img_attn_" in kl or "txt_attn_" in kl or "single_transformer_blocks." in kl) and shape[1] in (3072, 4096):
            hidden_dims.add(int(shape[1]))
    elif "hada_w1_b" in kl and len(shape) >= 2 and 0 < shape[0] <= 1024:
        ranks.add(int(shape[0]))
    elif ("double_blocks." in kl or "single_blocks." in kl) and "img_attn.qkv.weight" in kl and len(shape) == 2:
        hidden_dims.add(int(shape[1]))

if not all_keys:
    raise SystemExit("refused: safetensors contains zero tensors")

key_sample = " ".join(all_keys[:400]).lower()
has_lora = any(
    tok in key_sample
    for tok in ("lora_up", "lora_down", ".lora_a", ".lora_b", "lora_unet", "lora_te", "hada_w1", "lokr_w1")
)
has_control = any(
    tok in key_sample
    for tok in ("control_model.", "controlnet_", "input_hint_block", "zero_convs", "control_add_embedding")
)
has_sdxl_ckpt = (
    any(k.startswith("model.diffusion_model.") for k in all_keys)
    and any(k.startswith("conditioner.embedders.") for k in all_keys)
)
has_sd15_ckpt = (
    any(k.startswith("model.diffusion_model.") for k in all_keys)
    and any(k.startswith("cond_stage_model.") for k in all_keys)
)
has_vpred = "v_pred" in header
has_vae_only = (
    not has_sdxl_ckpt and not has_sd15_ckpt and not has_lora
    and any("decoder.conv_in" in k or "encoder.conv_in" in k for k in all_keys)
)
has_upscaler = (
    not has_lora and not has_sdxl_ckpt
    and any("rdb1" in k.lower() or "conv_first" in k.lower() or "rrdb" in k.lower() for k in all_keys)
)

if has_lora:
    mtype = "lora"
elif has_control:
    mtype = "controlnet"
elif has_sdxl_ckpt or has_sd15_ckpt:
    mtype = "checkpoint"
elif has_vae_only:
    mtype = "vae"
elif has_upscaler:
    mtype = "upscaler"
else:
    mtype = "denoiser"

meta_short = {str(k): str(v)[:1000] for k, v in raw_meta.items() if k != "ss_tag_frequency"}

import re as _re

def _max_block_index(keys, pat):
    best = -1
    rx = _re.compile(pat)
    for k in keys:
        m = rx.search(k.lower())
        if m:
            idx = int(m.group(1))
            if idx > best:
                best = idx
    return best

def _base_from_header_fields(meta, dims, vpred):
    parts = [str(meta.get(k) or "") for k in ("ss_base_model_version", "modelspec.architecture", "ss_network_module")]
    raw_ap = meta.get("artpipe")
    if isinstance(raw_ap, str) and raw_ap.strip().startswith("{"):
        try:
            ap = json.loads(raw_ap)
            if isinstance(ap, dict) and ap.get("base"):
                parts.append(str(ap["base"]))
        except Exception:
            pass
    fields = " ".join(parts).lower()
    if not fields.strip():
        return None, None
    if "klein" in fields or "flux.2" in fields or "flux2" in fields:
        sub = "klein_9b" if (4096 in dims and 3072 not in dims) or ("9b" in fields and "4b" not in fields) else ("klein_4b" if 3072 in dims or "4b" in fields else None)
        return "klein", sub
    if "krea2" in fields or "krea-2" in fields or "krea 2" in fields:
        return "krea2", "krea2"
    if "qwen" in fields:
        return "qwenedit", "qwenedit"
    if any(w in fields for w in ("z_image", "z-image", "zimage", "lumina")):
        return "zimage", "zimage"
    if "anima" in fields:
        return "anime", "anima"
    if any(w in fields for w in ("flux1", "flux-1", "flux.1", "lora_flux", "flux-dev")):
        return "flux1", "flux1"
    if any(w in fields for w in ("sdxl", "illustrious", "noob", "pony", "animagine")):
        return "sdxl", ("sdxl_vpred" if vpred else "sdxl_eps")
    if any(w in fields for w in ("sd_1.5", "sd1.5", "sd15", "sd_1.4", "stable-diffusion-v1")):
        return "sd15", "sd15"
    return None, None

def _base_from_keys(keys, sample, dims, vpred, sdxl_ckpt, sd15_ckpt):
    if sdxl_ckpt or "lora_te2_" in sample:
        return "sdxl", ("sdxl_vpred" if vpred else "sdxl_eps")
    if sd15_ckpt:
        return "sd15", "sd15"
    low_keys = [k.lower() for k in keys]
    has_dit = any(("double_blocks" in k or "single_blocks" in k or "single_transformer_blocks" in k) for k in low_keys[:250])
    if has_dit:
        if 4096 in dims and 3072 not in dims:
            return "klein", "klein_9b"
        max_double = _max_block_index(low_keys, r"double_blocks[._](\d+)")
        max_single = _max_block_index(low_keys, r"single_(?:transformer_)?blocks[._](\d+)")
        if max_double >= 5 or max_single >= 20:
            return "flux1", "flux1"
        if (max_double == 4 or max_single == 19) and max_double <= 4 and max_single <= 19:
            return "klein", ("klein_4b" if 3072 in dims or max_single == 19 else None)
        return None, None
    if any(("transformer_blocks." in k or "transformer_blocks_" in k) and ("add_k_proj" in k or "img_mlp" in k or "txt_mlp" in k) for k in low_keys[:250]):
        return "qwenedit", "qwenedit"
    if any("adaln_modulation_cross_attn" in k or ("blocks" in k and ("cross_attn_k_proj" in k or "cross_attn.k_proj" in k)) for k in low_keys[:250]):
        return "anime", "anima"
    if any("attn.gate." in k for k in low_keys[:250]) and any("attn.wk." in k for k in low_keys[:250]):
        return "krea2", "krea2"
    if any("layers." in k and "adaln_modulation" in k for k in low_keys[:250]) and any("attention.to_k" in k for k in low_keys[:250]):
        return "zimage", "zimage"
    if ("lora_unet_input_blocks_" in sample or "lora_unet_down_blocks_" in sample):
        if _max_block_index(low_keys, r"transformer_blocks[._](\d+)") >= 2 or "label_emb" in sample or "add_emb" in sample:
            return "sdxl", ("sdxl_vpred" if vpred else "sdxl_eps")
        if "lora_te_" in sample:
            return "sd15", "sd15"
    return None, None

hdr_base, hdr_sub = _base_from_header_fields(raw_meta, hidden_dims, has_vpred)
key_base, key_sub = _base_from_keys(all_keys, key_sample, hidden_dims, has_vpred, has_sdxl_ckpt, has_sd15_ckpt)
header_keys_disagree = bool(hdr_base is not None and key_base is not None and hdr_base != key_base and not (has_sdxl_ckpt or has_sd15_ckpt))
if has_sdxl_ckpt or has_sd15_ckpt:
    base, sub_arch = key_base, key_sub
elif header_keys_disagree:
    base, sub_arch = None, None
elif hdr_base is not None:
    base, sub_arch = hdr_base, (hdr_sub or key_sub)
else:
    base, sub_arch = key_base, key_sub

dominant_dt = max(dtype_bytes.items(), key=lambda kv: kv[1])[0] if dtype_bytes else "F16"
precision = DTYPE_LABELS.get(dominant_dt, dominant_dt.lower())

raw_dim = raw_meta.get("ss_network_dim")
net_dim = int(raw_dim) if isinstance(raw_dim, str) and raw_dim.isdigit() else (max(ranks) if ranks else None)
raw_alpha = raw_meta.get("ss_network_alpha")
try:
    net_alpha = float(raw_alpha) if raw_alpha not in (None, "", "None") else None
except ValueError:
    net_alpha = None

train_res = None
raw_res = raw_meta.get("ss_resolution")
if isinstance(raw_res, str):
    nums = [int(x) for x in raw_res.strip("()[] ").split(",") if x.strip().isdigit()]
    if len(nums) == 2:
        train_res = nums
if train_res is None and isinstance(raw_meta.get("ss_bucket_info"), str):
    try:
        binfo = json.loads(raw_meta["ss_bucket_info"])
        buckets = (binfo.get("buckets") or {}).values() if isinstance(binfo, dict) else ()
        best_b = max(
            (b for b in buckets if isinstance(b, dict) and isinstance(b.get("resolution"), list) and len(b["resolution"]) == 2),
            key=lambda b: int(b.get("count") or 0),
            default=None,
        )
        if best_b:
            train_res = [int(best_b["resolution"][0]), int(best_b["resolution"][1])]
    except Exception:
        pass

top_tags = []
tf_raw = raw_meta.get("ss_tag_frequency")
if isinstance(tf_raw, str) and len(tf_raw) <= 4 * 1024 * 1024:
    try:
        tf = json.loads(tf_raw)
        counts = {}
        if isinstance(tf, dict):
            for ds in tf.values():
                if isinstance(ds, dict):
                    for tag, cnt in ds.items():
                        if isinstance(cnt, (int, float)) and not isinstance(cnt, bool):
                            clean_t = str(tag).strip()
                            if clean_t:
                                counts[clean_t] = counts.get(clean_t, 0) + int(cnt)
        top_tags = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:40]
    except Exception:
        pass

raw_clip = raw_meta.get("ss_clip_skip")
clip_skip = int(raw_clip) if isinstance(raw_clip, str) and raw_clip.isdigit() else None
net_mod = raw_meta.get("ss_network_module") or ("dora" if has_dora else ("networks.lora" if has_lora else None))

out = {
    "inspected": True,
    "transport": transport,
    "anonymous_download": True if mode == "url" else None,
    "http_status": 206 if mode == "url" else None,
    "bytes": total_bytes,
    "header_bytes": hlen,
    "tensor_count": len(all_keys),
    "precision": precision,
    "prediction_type": "v_prediction" if has_vpred else ("epsilon" if has_sdxl_ckpt else None),
    "detected_type": mtype,
    "detected_base": base,
    "header_base": hdr_base,
    "keys_base": key_base,
    "header_keys_disagree": header_keys_disagree,
    "sub_arch": sub_arch,
    "has_te_weights": bool(has_te_weights) if has_lora else False,
    "network_dim": net_dim,
    "inferred_ranks": sorted(ranks)[:8],
    "network_alpha": net_alpha,
    "alpha_over_dim": round(net_alpha / net_dim, 4) if (net_alpha is not None and net_dim) else None,
    "network_module": net_mod,
    "has_dora": has_dora,
    "training_resolution": train_res,
    "ss_base_model_version": raw_meta.get("ss_base_model_version"),
    "clip_skip": clip_skip,
    "modelspec": {
        k.removeprefix("modelspec."): str(v)[:300]
        for k, v in meta_short.items()
        if k.startswith("modelspec.")
    },
    "top_training_tags": top_tags,
}
print(json.dumps(out))
'''


def normalize_base_family(raw_base: str | None) -> tuple[str | None, str | None]:
    """Map an upstream baseModel string to `(artpipe_family, sub_arch)`."""
    if not raw_base:
        return None, None
    low = str(raw_base).strip().lower()
    if "klein" in low or "flux.2" in low or "flux2" in low:
        sub = "klein_9b" if "9b" in low else ("klein_4b" if "4b" in low else None)
        return "klein", sub
    if "krea2" in low or "krea-2" in low or "krea 2" in low:
        return "krea2", "krea2"
    if "qwen" in low:
        return "qwenedit", "qwenedit"
    if any(k in low for k in ("illustrious", "noob", "pony", "animagine")):
        tag = next(k for k in ("illustrious", "noob", "pony", "animagine") if k in low)
        return "sdxl", f"sdxl_{tag}"
    if "sdxl" in low:
        if any(k in low for k in ("lightning", "hyper", "turbo", "distill")):
            return "sdxl", "sdxl_distilled"
        return "sdxl", "sdxl_base"
    if any(k in low for k in ("z-image", "z_image", "zimage", "lumina")):
        return "zimage", "zimage"
    if "anima" in low:
        return "anime", "anima"
    if any(k in low for k in ("sd 1.5", "sd1.5", "sd15", "sd 1.4", "sd1.4")):
        return "sd15", "sd15"
    if "flux" in low:
        return "flux1", "flux1"
    return None, None


def split_trigger_words(raw_words: Sequence[Any] | None) -> list[str]:
    """Split and deduplicate Civitai `trainedWords`, handling comma-blobbed entries cleanly."""
    if not raw_words:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for entry in raw_words:
        if not isinstance(entry, str):
            continue
        parts = [p.strip().strip(",") for p in entry.split(",")] if entry.count(",") >= 1 else [entry.strip()]
        for part in parts:
            clean = re.sub(r"\s+", " ", part).strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                out.append(clean)
    return out


def extract_concept_tags(top_training_tags: Sequence[Sequence[Any]]) -> list[list[Any]]:
    """Filter `ss_tag_frequency` top tags to non-filler concept/style tags."""
    concepts: list[list[Any]] = []
    for pair in top_training_tags:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        tag, count = str(pair[0]).strip(), int(pair[1])
        low = tag.lower().replace("_", " ")
        if low in GENERIC_CAPTION_FILLER or low in QUALITY_PREFIX_TAGS or len(low) <= 1:
            continue
        concepts.append([tag, count])
    return concepts[:15]


def _weighted_summary(
    values_weights: Sequence[tuple[float, float]],
    *,
    min_n: int = MIN_PRIOR_SAMPLE,
    ndigits: int = 3,
) -> dict[str, Any]:
    """Reaction-weighted quantiles (`p25`, `median`, `p75`, `mode`) returning `null` when `n < min_n`."""
    clean = [
        (float(v), float(w))
        for v, w in values_weights
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and w > 0
    ]
    n = len(clean)
    if n < min_n:
        vals = sorted(v for v, _ in clean)
        return {
            "n": n,
            "p25": None,
            "median": None,
            "p75": None,
            "mode": None,
            "min": round(vals[0], ndigits) if vals else None,
            "max": round(vals[-1], ndigits) if vals else None,
            "insufficient_sample": True,
        }
    quant = civitai_survey._weighted_quantiles(clean, probs=(0.25, 0.50, 0.75)) or {}
    buckets: dict[float, float] = defaultdict(float)
    all_int = all(float(v).is_integer() for v, _ in clean)
    for v, w in clean:
        key = float(int(v)) if all_int else round(v, min(2, ndigits))
        buckets[key] += w
    best_mode = max(buckets.items(), key=lambda kv: kv[1])[0]
    vals = [v for v, _ in clean]
    if all_int:
        return {
            "n": n,
            "p25": quant.get("p25"),
            "median": quant.get("p50"),
            "p75": quant.get("p75"),
            "mode": int(best_mode),
            "min": int(min(vals)),
            "max": int(max(vals)),
            "insufficient_sample": False,
        }
    return {
        "n": n,
        "p25": round(float(quant["p25"]), ndigits) if quant.get("p25") is not None else None,
        "median": round(float(quant["p50"]), ndigits) if quant.get("p50") is not None else None,
        "p75": round(float(quant["p75"]), ndigits) if quant.get("p75") is not None else None,
        "mode": best_mode,
        "min": round(min(vals), ndigits),
        "max": round(max(vals), ndigits),
        "insufficient_sample": False,
    }


def parse_publisher_settings(description_html: str | None, version_description_html: str | None = None) -> dict[str, Any]:
    """Extract author-stated recommended settings from model and version HTML descriptions."""
    text = model_fetch._strip_html((description_html or "") + "\n" + (version_description_html or ""))
    if not text:
        return {"value": {}, "source": "civitai:description", "reliability": "none"}

    found: dict[str, Any] = {}

    m_range = re.search(
        r"(?:lora\s*)?(?:weight|strength)s?\s*(?:is|of|:|=|~|around)?\s*([+-]?\d?\.\d+)\s*(?:-|~|to|–)\s*([+-]?\d(?:\.\d+)?)",
        text,
        flags=re.I,
    )
    m_single = re.search(
        r"(?:recommended\s+(?:lora\s*)?(?:weight|strength)|(?:lora\s+)?(?:weight|strength)\s*[:=])\s*~?\s*([+-]?\d(?:\.\d+)?)(?!\s*(?:-|~|to|–)\s*[+-]?\d)",
        text,
        flags=re.I,
    )
    m_tag = re.search(r"<lora:[^:>]+:([+-]?\d(?:\.\d+)?)>", text, flags=re.I)
    if m_range:
        lo, hi = sorted((float(m_range.group(1)), float(m_range.group(2))))
        if -3.0 <= lo <= hi <= 3.0:
            rec = float(m_single.group(1)) if m_single and lo <= float(m_single.group(1)) <= hi else round((lo + hi) / 2.0, 2)
            found["lora_weight"] = {"recommended": rec, "range": [round(lo, 2), round(hi, 2)]}
    elif m_single:
        val = float(m_single.group(1))
        if -3.0 <= val <= 3.0:
            found["lora_weight"] = {"recommended": round(val, 2), "range": None}
    elif m_tag:
        val = float(m_tag.group(1))
        if -3.0 <= val <= 3.0:
            found["lora_weight"] = {"recommended": round(val, 2), "range": None}

    m_steps_r = re.search(r"\bsteps?\s*[:=]?\s*(\d{1,3})\s*(?:-|~|to|–)\s*(\d{1,3})\b", text, flags=re.I)
    m_steps_s = re.search(r"\bsteps?\s*[:=]\s*(\d{1,3})\b", text, flags=re.I)
    if m_steps_r:
        s0, s1 = sorted((int(m_steps_r.group(1)), int(m_steps_r.group(2))))
        if 1 <= s0 <= s1 <= 150:
            found["steps"] = [s0, s1]
    elif m_steps_s:
        s0 = int(m_steps_s.group(1))
        if 1 <= s0 <= 150:
            found["steps"] = [s0, s0]

    m_cfg_r = re.search(r"\bcfg(?:\s*scale)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:-|~|to|–)\s*(\d+(?:\.\d+)?)\b", text, flags=re.I)
    m_cfg_s = re.search(r"\bcfg(?:\s*scale)?\s*[:=]\s*(\d+(?:\.\d+)?)\b", text, flags=re.I)
    if m_cfg_r:
        c0, c1 = sorted((float(m_cfg_r.group(1)), float(m_cfg_r.group(2))))
        if 0.5 <= c0 <= c1 <= 30.0:
            found["cfg"] = [round(c0, 2), round(c1, 2)]
    elif m_cfg_s:
        c0 = float(m_cfg_s.group(1))
        if 0.5 <= c0 <= 30.0:
            found["cfg"] = [round(c0, 2), round(c0, 2)]

    m_clip = re.search(r"\bclip\s*skip\s*[:=]?\s*([1-4])\b", text, flags=re.I)
    if m_clip:
        found["clip_skip"] = int(m_clip.group(1))

    m_shift = re.search(r"\bshift\s*[:=]\s*(\d+(?:\.\d+)?)\b", text, flags=re.I)
    if m_shift:
        sv = float(m_shift.group(1))
        if 0.1 <= sv <= 20.0:
            found["shift"] = round(sv, 2)

    m_vae = re.search(r"\bvae\s*[:=]\s*([A-Za-z0-9_.-]{3,48})", text, flags=re.I)
    if m_vae:
        found["vae"] = m_vae.group(1)

    if re.search(r"\b(?:baked\s+vae|vae\s+baked)\b", text, flags=re.I):
        found.setdefault("vae", "baked")

    if re.search(r"\b(?:distilled|turbo|lightning|hyper|4[- ]steps?)\b", text, flags=re.I):
        found["distilled_hint"] = True

    # Normalize publisher sampler/scheduler mentions through shared civitai_survey normalizer
    m_samp_line = re.search(r"\bsamplers?\s*[:=]\s*([^\n.;]{3,60})", text, flags=re.I)
    if m_samp_line:
        samplers_out: list[str] = []
        scheds_out: list[str] = []
        pairs_out: list[str] = []
        for chunk in re.split(r"[,/]|(?:\s+or\s+)", m_samp_line.group(1)):
            ns, nsch = civitai_survey.normalize_sampler_scheduler(chunk.strip())
            if ns and re.fullmatch(r"[a-z0-9_]+", ns):
                if ns not in samplers_out:
                    samplers_out.append(ns)
                if nsch and nsch not in scheds_out:
                    scheds_out.append(nsch)
                pair = f"{ns}:{nsch or 'normal'}"
                if pair not in pairs_out:
                    pairs_out.append(pair)
        if samplers_out:
            found["sampler"] = samplers_out[:3]
            found["scheduler"] = scheds_out[:3]
            found["sampler_scheduler"] = pairs_out[:3]

    return {
        "value": found,
        "source": "civitai:model_description+version_description",
        "reliability": "low_unstructured_text" if found else "none",
    }


def inspect_safetensors_header(
    target: str | Path,
    *,
    expected_sha256: str | None = None,
    cache_dir: str | Path | None = None,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Inspect a local `.safetensors` file or remote public `.safetensors` URL inside `python -I -S -B`."""
    cdir = Path(cache_dir).resolve() if cache_dir is not None else civitai_cache.default_cache_dir()
    is_url = isinstance(target, str) and target.startswith(("https://", "http://"))

    if is_url:
        cache_key = (
            expected_sha256.lower()
            if (expected_sha256 and re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256))
            else hashlib.sha256(str(target).encode("utf-8")).hexdigest()
        )
        hdr_path = cdir / "headers" / cache_key[:2] / f"{cache_key}.json"
        if hdr_path.is_file():
            try:
                cached_doc = json.loads(hdr_path.read_text(encoding="utf-8"))
                hdr_inner = (cached_doc.get("header") or {}) if isinstance(cached_doc, dict) else {}
                if (
                    isinstance(cached_doc, dict)
                    and cached_doc.get("schema") == HEADER_CACHE_SCHEMA
                    and ("has_te_weights" in hdr_inner or hdr_inner.get("anonymous_download") is False)
                ):
                    return {**hdr_inner, "cached": True}
            except (OSError, ValueError):
                pass
        if not allow_network:
            return {"inspected": False, "reason": "network_disabled"}
        mode = "url"
        arg = str(target)
    else:
        p = Path(target)
        if not p.is_file():
            return {"inspected": False, "reason": "file_not_found"}
        mode = "file"
        arg = str(p)

    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", _ISOLATED_HEADER_INSPECTOR, mode, arg],
        env={},
        capture_output=True,
        text=True,
        timeout=45,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()[-1] if (proc.stderr or proc.stdout).strip() else "header_inspection_failed"
        return {"inspected": False, "reason": detail[:240]}

    info = json.loads(proc.stdout)
    info["concept_tags"] = extract_concept_tags(info.get("top_training_tags") or [])

    if is_url:
        hdr_path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "schema": HEADER_CACHE_SCHEMA,
            "key": cache_key,
            "url": re.sub(r"([?&](?:token|api_key|apikey)=)[^&]+", r"\1REDACTED", str(target), flags=re.I),
            "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "header": info,
        }
        tmp = hdr_path.parent / f".{cache_key}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            tmp.write_text(json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
            os.replace(tmp, hdr_path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    return {**info, "cached": False}


def _choose_primary_file(files: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    safe_files = [
        dict(f) for f in files
        if isinstance(f, Mapping)
        and (str(f.get("name") or "").lower().endswith(".safetensors")
             or (f.get("metadata") or {}).get("format") == "SafeTensor")
    ]
    if safe_files:
        chosen = next((f for f in safe_files if f.get("primary")), safe_files[0])
        return chosen, safe_files
    any_files = [dict(f) for f in files if isinstance(f, Mapping)]
    chosen = next((f for f in any_files if f.get("primary")), any_files[0] if any_files else None)
    return chosen, []


def analyze_license_and_safety(
    model_meta: Mapping[str, Any],
    version_meta: Mapping[str, Any],
    files: Sequence[Mapping[str, Any]],
    header_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract factual license flags, inherited base-model restrictions, format safety, and scan warnings."""
    raw_comm = model_meta.get("allowCommercialUse")
    if isinstance(raw_comm, list):
        comm_list = [str(x) for x in raw_comm if x and str(x).lower() != "none"]
    elif isinstance(raw_comm, str) and raw_comm.lower() not in ("none", "false", ""):
        comm_list = [raw_comm]
    elif raw_comm is True:
        comm_list = ["Image"]
    else:
        comm_list = []

    allow_deriv = model_meta.get("allowDerivatives")
    allow_no_credit = model_meta.get("allowNoCredit")
    allow_diff_lic = model_meta.get("allowDifferentLicense")

    desc = model_fetch._strip_html((model_meta.get("description") or "") + " " + (version_meta.get("description") or ""))
    lic_match = re.search(
        r"(Fair AI Public License[^.;,\n]{0,30}|FAIPL[^.;,\n]{0,20}|CreativeML Open\s*RAIL[^.;,\n]{0,20}|"
        r"Apache[- ]2\.0|MIT License|CC[- ]BY(?:-[A-Z]{2})*[- ]\d\.\d|CC0[- ]1\.0)",
        desc,
        flags=re.I,
    )
    explicit_lic = lic_match.group(1).strip() if lic_match else None

    raw_base = str(version_meta.get("baseModel") or "").lower()
    inherited_restriction: str | None = None
    inherited_noncommercial = False
    if "anima" in raw_base:
        inherited_restriction = "Anima base weights are restricted to non-commercial, non-production use."
        inherited_noncommercial = True
    elif "klein" in raw_base and "9b" in raw_base:
        inherited_restriction = "FLUX.2 Klein 9B base uses flux-non-commercial-license."
        inherited_noncommercial = True
    elif any(k in raw_base for k in ("illustrious", "noob")):
        inherited_restriction = "Illustrious/NoobAI base uses Fair AI Public License 1.0-SD (derivative weights must share source/terms)."
    elif explicit_lic and "nc" in explicit_lic.lower():
        inherited_noncommercial = True

    commercial_images = ("Image" in comm_list) and not inherited_noncommercial
    chosen, safe_files = _choose_primary_file(files)
    pickle_only = bool(files) and not safe_files
    fmt = ((chosen or {}).get("metadata") or {}).get("format") or (
        "SafeTensor" if safe_files else ("PickleTensor" if pickle_only else "unknown")
    )
    pickle_scan = (chosen or {}).get("pickleScanResult")
    virus_scan = (chosen or {}).get("virusScanResult")

    early_or_paid = bool(
        model_meta.get("hasActivePaidAccess")
        or version_meta.get("paidAccess")
        or version_meta.get("earlyAccessEndsAt")
        or (model_meta.get("availability") not in (None, "Public"))
        or (version_meta.get("availability") not in (None, "Public"))
        or (version_meta.get("usageControl") not in (None, "download", "allow_all"))
    )

    warnings: list[str] = []
    if pickle_only:
        warnings.append("pickle_only: version publishes no .safetensors file (refused by Artpipe safety rules)")
    if pickle_scan and pickle_scan != "Success":
        warnings.append(f"pickle_scan={pickle_scan}: file pickle scan did not report Success")
    if virus_scan and virus_scan != "Success":
        warnings.append(f"virus_scan={virus_scan}: file virus scan did not report Success")
    if early_or_paid:
        warnings.append("early_access_or_gated: download may require payment, early access, or on-site generation only")
    if comm_list and "Image" not in comm_list:
        warnings.append(f"non_commercial_images: allowCommercialUse={comm_list} excludes commercial generated images")
    elif not comm_list and raw_comm is not None:
        warnings.append("non_commercial: creator disallows commercial use")
    if inherited_restriction:
        warnings.append(f"inherited_license: {inherited_restriction}")

    anon_dl = header_info.get("anonymous_download") if isinstance(header_info, Mapping) else None
    if anon_dl is False:
        warnings.append(
            f"login_required_for_download: Civitai returned HTTP {header_info.get('http_status', 401)} without login despite availability=Public"
        )

    return {
        "value": {
            "commercial_images": commercial_images,
            "allow_commercial_use": comm_list,
            "allow_derivatives": allow_deriv,
            "allow_no_credit": allow_no_credit,
            "allow_different_license": allow_diff_lic,
            "explicit_license": explicit_lic,
            "inherited_restriction": inherited_restriction,
            "format": fmt,
            "safetensors_available": bool(safe_files),
            "pickle_only": pickle_only,
            "pickle_scan": pickle_scan,
            "virus_scan": virus_scan,
            "early_access_or_paid": early_or_paid,
            "anonymous_download": anon_dl,
            "warnings": warnings,
        },
        "source": "civitai:model_permissions+file_scans+base_license_rules",
        "reliability": "medium_uploader_flags_high_format_and_base_rules",
    }


def _display_rel_path(raw: Any, base_home: Path | None = None, code_root: Path | None = None) -> str:
    """Format a local path as root-relative (or basename when outside the project) so host paths never leak."""
    txt = str(raw)
    if txt.startswith(("civitai:", "sha256:", "http://", "https://", "@")):
        return txt
    p = Path(txt).expanduser()
    if not p.is_absolute():
        return p.as_posix()
    resolved = p.resolve()
    for anchor in (base_home, code_root):
        if anchor is not None:
            anc = Path(anchor).resolve()
            if resolved.is_relative_to(anc):
                return resolved.relative_to(anc).as_posix()
    return p.name


def _compute_vram_fit(
    req_vram_mib: int | float | None,
    *,
    configured_device: Mapping[str, Any] | None,
    host_vram_mib: int | None,
) -> bool | None:
    if req_vram_mib is None or isinstance(req_vram_mib, bool):
        return None
    req = int(round(float(req_vram_mib)))
    if configured_device is not None and str(configured_device.get("type") or "").lower() == "cpu":
        return False if req > 0 else True
    if host_vram_mib is not None:
        return req <= int(host_vram_mib)
    return None


def _host_vram_limit_mib(home: Path | None = None) -> int | None:
    """Return the configured device's VRAM in MiB (never auto-choosing among multiple GPUs), or `None`."""
    resolved = model_fetch.resolve_configured_device(home)
    cdev = resolved.get("device")
    if isinstance(cdev, Mapping) and isinstance(cdev.get("vram_mib"), int):
        return int(cdev["vram_mib"])
    return None


def analyze_compatibility(
    model_meta: Mapping[str, Any],
    version_meta: Mapping[str, Any],
    chosen_file: Mapping[str, Any] | None,
    header_info: Mapping[str, Any] | None = None,
    *,
    host_vram_mib: int | None = None,
    home: Path | None = None,
) -> dict[str, Any]:
    """Determine Artpipe engine compatibility, host-relative VRAM fit, and tensor/base mismatch warnings."""
    raw_base = version_meta.get("baseModel")
    api_family, api_sub = normalize_base_family(raw_base)
    raw_type = model_meta.get("type") or (version_meta.get("model") or {}).get("type")
    norm_type = model_fetch._normalize_civitai_type(raw_type) or "lora"

    hdr = header_info if isinstance(header_info, Mapping) and header_info.get("inspected") else None
    hdr_base = hdr.get("detected_base") if hdr else None
    hdr_sub = hdr.get("sub_arch") if hdr else None

    header_agrees: bool | None = None
    warnings: list[str] = []
    if hdr_base:
        if api_family and hdr_base != api_family:
            header_agrees = False
            warnings.append(
                f"base_mismatch: Civitai lists baseModel={raw_base!r} ({api_family}) but safetensors tensors match {hdr_base!r}"
            )
        else:
            header_agrees = True

    effective_family = hdr_base or api_family
    effective_sub = hdr_sub or api_sub
    supported_families = ("sdxl", "klein", "qwenedit", "zimage", "anime")
    artpipe_family = effective_family if effective_family in supported_families else None
    compatible_engines = [artpipe_family] if artpipe_family else []

    if effective_family in ("sd15", "flux1") or (raw_base and not artpipe_family):
        warnings.append(
            f"unsupported_base: {raw_base or effective_family!r} is incompatible with Artpipe 2D engines ({', '.join(supported_families)})"
        )
    if effective_sub == "klein_9b" and norm_type == "lora":
        warnings.append("sub_arch_klein_9b: 9B LoRA (hidden dim 4096) requires a Klein 9B denoiser profile, incompatible with default 4B klein")
    if (hdr and hdr.get("prediction_type") == "v_prediction") or (raw_base and "v-pred" in str(raw_base).lower()):
        warnings.append("v_prediction: model uses v-prediction/zero-SNR sampling")
    if api_sub == "sdxl_distilled":
        warnings.append("distilled_sdxl: expects low-step distilled sampling (4-8 steps, CFG 1-2)")
    if hdr and hdr.get("has_dora"):
        warnings.append("dora_tensors: contains DoRA dora_scale tensors; verify loader support")

    file_bytes = 0
    if hdr and isinstance(hdr.get("bytes"), int) and hdr["bytes"] > 0:
        file_bytes = int(hdr["bytes"])
    elif chosen_file and isinstance(chosen_file.get("sizeKB"), (int, float)) and chosen_file["sizeKB"] > 0:
        file_bytes = int(round(float(chosen_file["sizeKB"]) * 1024))

    vram_mib = model_fetch.estimate_vram_mib(norm_type, artpipe_family or "sdxl", file_bytes) if file_bytes else None
    measured_on = dict(model_fetch.BASELINE_MEASURED_ON) if vram_mib is not None else None
    resolved_dev = model_fetch.resolve_configured_device(home)
    cdev = resolved_dev.get("device")
    limit_mib = (
        host_vram_mib
        if host_vram_mib is not None
        else (int(cdev["vram_mib"]) if isinstance(cdev, Mapping) and isinstance(cdev.get("vram_mib"), int) else None)
    )
    fits_host_vram = _compute_vram_fit(
        vram_mib,
        configured_device=cdev if host_vram_mib is None else None,
        host_vram_mib=limit_mib,
    )
    if resolved_dev.get("selection_status") == "unconfigured_multi_gpu" and host_vram_mib is None:
        warnings.append("unconfigured_multi_gpu: multiple GPUs detected without gpu_device in data/artpipe/setup.json")
    elif fits_host_vram is False:
        if cdev and str(cdev.get("type") or "").lower() == "cpu" and host_vram_mib is None:
            warnings.append(f"cpu_only_device: estimated {vram_mib} MiB GPU VRAM requires offload=cpu on configured CPU device")
        else:
            warnings.append(f"vram_exceeds_host: estimated {vram_mib} MiB exceeds configured {limit_mib} MiB GPU without offload")

    return {
        "value": {
            "artpipe_family": artpipe_family,
            "detected_base": effective_family,
            "sub_arch": effective_sub,
            "upstream_base_model": raw_base,
            "header_agrees": header_agrees,
            "compatible_engines": compatible_engines,
            "weights_mib": math.ceil(file_bytes / (2**20)) if file_bytes else None,
            "vram_mib": vram_mib,
            "vram_estimated": True if vram_mib is not None else None,
            "measured_on": measured_on,
            "configured_device": cdev,
            "device_selection_status": resolved_dev.get("selection_status"),
            "host_vram_mib": limit_mib,
            "fits_configured_device": fits_host_vram,
            "fits_host_vram": fits_host_vram,
            "warnings": warnings,
        },
        "source": "civitai:version.baseModel+safetensors:tensor_keys" if hdr else "civitai:version.baseModel",
        "reliability": "exact_when_header_inspected" if hdr else "medium_declared_base_model",
    }


def _is_target_lora_entry(
    entry: Mapping[str, Any],
    *,
    version_id: int | None,
    file_stem: str | None,
    autov2: str | None,
    sha256: str | None,
) -> bool:
    """Return True iff a `record['loras']` item matches the target LoRA version, hash, or stem."""
    if version_id is not None and entry.get("modelVersionId") == version_id:
        return True
    ehash = str(entry.get("hash") or "").strip().upper()
    if ehash:
        if autov2 and ehash == autov2.upper():
            return True
        if sha256 and (ehash == sha256.upper() or ehash == sha256[:10].upper() or ehash == sha256[:12].upper()):
            return True
    ename = Path(str(entry.get("name") or "")).stem.strip().lower()
    stem_low = (file_stem or "").strip().lower()
    if stem_low and ename and ename == stem_low:
        return True
    return False


def _match_target_lora_weight(
    record: Mapping[str, Any],
    *,
    version_id: int | None,
    file_stem: str | None,
    autov2: str | None,
    sha256: str | None,
) -> float | None:
    """Extract the weight of ONLY the target LoRA from `record['loras']` (never co-used LoRAs)."""
    for ent in record.get("loras") or []:
        if not isinstance(ent, Mapping):
            continue
        if _is_target_lora_entry(ent, version_id=version_id, file_stem=file_stem, autov2=autov2, sha256=sha256):
            w = ent.get("weight")
            if isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(float(w)) and -4.0 <= float(w) <= 4.0:
                return float(w)
    return None


def _count_extra_loras(
    record: Mapping[str, Any],
    *,
    is_lora_target: bool,
    version_id: int | None,
    file_stem: str | None,
    autov2: str | None,
    sha256: str | None,
) -> int:
    entries = [e for e in (record.get("loras") or []) if isinstance(e, Mapping)]
    if not is_lora_target:
        return max(int(record.get("lora_count") or 0), len(entries))
    return sum(
        1
        for ent in entries
        if not _is_target_lora_entry(ent, version_id=version_id, file_stem=file_stem, autov2=autov2, sha256=sha256)
    )


def _fetch_version_images(
    vid: int,
    *,
    sample_limit: int = DEFAULT_SAMPLE_LIMIT,
    cache_dir: str | Path | None = None,
    allow_network: bool = True,
    sfw_only: bool | None = None,
) -> list[dict[str, Any]]:
    """Fetch top-reacted images strictly by `modelVersionId` (`withMeta=true`, `sort=Most Reactions`, `period=AllTime`)."""
    sfw = civitai_cache.sfw_enabled(sfw_only)
    target = max(1, int(sample_limit))
    by_id: dict[Any, dict[str, Any]] = {}
    cursor: str | None = None
    pages = 0
    max_pages = max(1, (target + 99) // 100 + 1)

    while len(by_id) < target and pages < max_pages:
        page_limit = min(100, target) if pages == 0 and target <= 100 else 100
        params: dict[str, Any] = {
            "modelVersionId": vid,
            "withMeta": True,
            "sort": "Most Reactions",
            "period": "AllTime",
            "limit": page_limit,
        }
        if sfw:
            params["nsfw"] = "None"
        if cursor:
            params["cursor"] = cursor
        if allow_network:
            try:
                doc = civitai_cache.fetch_json("/api/v1/images", params, cache_dir=cache_dir, sfw_only=sfw)
            except (OSError, urllib.error.URLError, ValueError):
                break
        else:
            doc = civitai_cache.get_cached("/api/v1/images", params, cache_dir=cache_dir)
        if not isinstance(doc, dict):
            break
        items = doc.get("items") or []
        if not items:
            break
        for im in items:
            if not isinstance(im, dict) or (sfw and not civitai_cache.is_sfw_image(im)):
                continue
            if im.get("type", "image") != "image":
                continue
            k = im.get("id") or im.get("url")
            if k is not None and k not in by_id:
                by_id[k] = im
                if len(by_id) >= target:
                    break
        cursor = (doc.get("metadata") or {}).get("nextCursor")
        pages += 1
        if not cursor or target <= 100:
            break
    return list(by_id.values())


def mine_version_community(
    version_meta: Mapping[str, Any],
    *,
    chosen_file: Mapping[str, Any] | None = None,
    is_lora_target: bool = False,
    is_edit_family: bool = False,
    sha256: str | None = None,
    sample_limit: int = DEFAULT_SAMPLE_LIMIT,
    cache_dir: str | Path | None = None,
    allow_network: bool = True,
    sfw_only: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Mine reaction-weighted `single_pass=True` community priors + up to 5 `reference_canaries` via `civitai_survey`."""
    sfw = civitai_cache.sfw_enabled(sfw_only)
    vid = version_meta.get("id")
    raw_images: list[dict[str, Any]] = []
    seen_keys: set[Any] = set()

    if isinstance(vid, int) and sample_limit > 0:
        for im in _fetch_version_images(vid, sample_limit=sample_limit, cache_dir=cache_dir, allow_network=allow_network, sfw_only=sfw):
            k = im.get("id") or im.get("url")
            if k not in seen_keys:
                seen_keys.add(k)
                raw_images.append(im)

    for im in (version_meta.get("images") or []):
        if isinstance(im, dict) and (not sfw or civitai_cache.is_sfw_image(im)) and im.get("type", "image") == "image":
            k = im.get("id") or im.get("url")
            if k not in seen_keys:
                seen_keys.add(k)
                raw_images.append(im)

    file_stem = Path(str((chosen_file or {}).get("name") or "")).stem or None
    autov2 = str(((chosen_file or {}).get("hashes") or {}).get("AutoV2") or "").upper() or (
        sha256[:10].upper() if sha256 else None
    )
    vid_int = vid if isinstance(vid, int) else None

    parsed_rows = [civitai_survey.parse_image_record(im, is_edit_family=is_edit_family) for im in raw_images]
    has_meta_rows = [r for r in parsed_rows if r.get("has_meta")]
    complete_rows = [r for r in parsed_rows if r.get("complete_meta")]
    single_rows = [r for r in parsed_rows if r.get("single_pass")]

    if len(single_rows) >= SINGLE_PASS_FALLBACK_MIN:
        pool = single_rows
        pool_kind = "single_pass"
    elif complete_rows:
        pool = complete_rows
        pool_kind = "complete_meta_fallback"
    else:
        pool = has_meta_rows
        pool_kind = "has_meta_fallback"

    def w_of(r: Mapping[str, Any]) -> float:
        return float(max(1, int(r.get("reactions") or 0)))

    steps_vw = [(float(r["steps"]), w_of(r)) for r in pool if isinstance(r.get("steps"), int) and 1 <= r["steps"] <= 150]
    cfg_vw = [(float(r["cfg"]), w_of(r)) for r in pool if isinstance(r.get("cfg"), (int, float)) and 0.5 <= r["cfg"] <= 30.0]
    shift_vw = [(float(r["shift"]), w_of(r)) for r in pool if isinstance(r.get("shift"), (int, float)) and 0.1 <= r["shift"] <= 20.0]

    samp_sched_iw = [(f"{r['sampler']}:{r['scheduler']}", w_of(r)) for r in pool if r.get("sampler") and r.get("scheduler")]
    samp_iw = [(str(r["sampler"]), w_of(r)) for r in pool if r.get("sampler")]
    sched_iw = [(str(r["scheduler"]), w_of(r)) for r in pool if r.get("scheduler")]
    size_iw = [(f"{r['width']}x{r['height']}", w_of(r)) for r in pool if isinstance(r.get("width"), int) and isinstance(r.get("height"), int)]
    clip_iw = [(str(r["clip_skip"]), w_of(r)) for r in pool if isinstance(r.get("clip_skip"), int)]
    vae_iw = [(str(r["vae"] or "baked_or_default"), w_of(r)) for r in pool]
    pstyle_iw = [(str(r["prompt_style"]), w_of(r)) for r in pool if r.get("prompt_style")]

    target_lora_vw: list[tuple[float, float]] = []
    if is_lora_target:
        for r in pool:
            lw = _match_target_lora_weight(r, version_id=vid_int, file_stem=file_stem, autov2=autov2, sha256=sha256)
            if lw is not None:
                target_lora_vw.append((lw, w_of(r)))

    total_pool_w = sum(w_of(r) for r in pool) or 1.0
    distilled_w = sum(
        w_of(r)
        for r in pool
        if (isinstance(r.get("steps"), int) and r["steps"] <= 12)
        or (isinstance(r.get("cfg"), (int, float)) and r["cfg"] <= 2.0)
        or r.get("distilled_cfg") is not None
    )
    distilled_share = round(distilled_w / total_pool_w, 4) if len(pool) >= MIN_PRIOR_SAMPLE else None
    is_distilled_empirical = (distilled_share >= 0.5) if distilled_share is not None else None

    # Quality tags, negative tokens, clean prompt examples, and co-used resources (weighted by max(1, reactions))
    quality_w: dict[str, float] = defaultdict(float)
    neg_w: dict[str, float] = defaultdict(float)
    examples: list[str] = []
    co_map: dict[Any, dict[str, Any]] = {}

    for r in sorted(pool, key=lambda x: -int(x.get("reactions") or 0)):
        w = w_of(r)
        pr = str(r.get("prompt") or "").strip()
        if pr:
            clean_pr = re.sub(r"\s+", " ", civitai_survey._LORA_TAG_RE.sub(" ", pr)).strip()
            low_pr = clean_pr.lower()
            for qt in QUALITY_PREFIX_TAGS:
                if re.search(rf"\b{re.escape(qt)}\b", low_pr):
                    quality_w[qt] += w
            if len(examples) < 2 and len(clean_pr) >= 16:
                examples.append(clean_pr[:180])
        neg = str(r.get("negative") or "").strip()
        if neg:
            seen_nt: set[str] = set()
            for part in neg.lower().split(","):
                tok = re.sub(r"[\(\)\[\]:0-9\.\s]+", " ", part).strip()
                if 2 <= len(tok) <= 32 and tok not in seen_nt:
                    seen_nt.add(tok)
                    neg_w[tok] += w

        for res in (r.get("all_resources") or []):
            rvid = res.get("modelVersionId")
            rname = res.get("name")
            rtype = res.get("type")
            if rvid is not None and rvid == vid_int:
                continue
            if rtype in ("lora", "locon", "lycoris", "dora") and _is_target_lora_entry(
                res, version_id=vid_int, file_stem=file_stem, autov2=autov2, sha256=sha256
            ):
                continue
            ckey = ("vid", rvid) if rvid else ("name", str(rname or "").lower(), rtype)
            if not rvid and not rname:
                continue
            slot = co_map.setdefault(ckey, {
                "version_id": rvid,
                "name": rname,
                "type": rtype,
                "hash": res.get("hash"),
                "count": 0,
                "reaction_weight": 0.0,
                "weights_vw": [],
            })
            slot["count"] += 1
            slot["reaction_weight"] += w
            if isinstance(res.get("weight"), (int, float)):
                slot["weights_vw"].append((float(res["weight"]), w))

    co_list = []
    for slot in sorted(co_map.values(), key=lambda s: (-s["reaction_weight"], -s["count"], str(s.get("name") or "")))[:6]:
        w_sum = _weighted_summary(slot["weights_vw"], min_n=MIN_PRIOR_SAMPLE, ndigits=2)
        co_list.append({
            "version_id": slot["version_id"],
            "name": slot["name"],
            "type": slot["type"],
            "hash": slot["hash"],
            "count": slot["count"],
            "weight_median": w_sum["median"],
            "weight_n": w_sum["n"],
        })

    top_pstyle = civitai_survey._weighted_top(pstyle_iw, top_k=3) if len(pstyle_iw) >= MIN_PRIOR_SAMPLE else None
    dominant_pstyle = top_pstyle[0]["value"] if top_pstyle else None
    tags_share = next((row["weight_share"] for row in (top_pstyle or []) if row["value"] == "tags"), 0.0) if top_pstyle else None

    community_out = {
        "n": len(complete_rows),
        "single_pass_n": len(single_rows),
        "pool": pool_kind,
        "pool_n": len(pool),
        "has_meta_n": len(has_meta_rows),
        "images_checked": len(raw_images),
        "min_sample_rule": MIN_PRIOR_SAMPLE,
        "single_pass_fallback_min": SINGLE_PASS_FALLBACK_MIN,
        "value": {
            "steps": _weighted_summary(steps_vw),
            "cfg": _weighted_summary(cfg_vw, ndigits=2),
            "sampler_scheduler": {
                "n": len(samp_sched_iw),
                "top": civitai_survey._weighted_top(samp_sched_iw, top_k=6) if len(samp_sched_iw) >= MIN_PRIOR_SAMPLE else None,
            },
            "samplers": {
                "n": len(samp_iw),
                "top": civitai_survey._weighted_top(samp_iw, top_k=5) if len(samp_iw) >= MIN_PRIOR_SAMPLE else None,
            },
            "schedulers": {
                "n": len(sched_iw),
                "top": civitai_survey._weighted_top(sched_iw, top_k=5) if len(sched_iw) >= MIN_PRIOR_SAMPLE else None,
            },
            "shift": {
                **_weighted_summary(shift_vw, ndigits=2),
                "top": civitai_survey._weighted_top([(f"{v:g}", w) for v, w in shift_vw], top_k=4) if len(shift_vw) >= MIN_PRIOR_SAMPLE else None,
            },
            "distilled": {
                "n": len(pool),
                "value": is_distilled_empirical,
                "low_cfg_or_fast_steps_share": distilled_share,
            },
            "clip_skip": {
                "n": len(clip_iw),
                "top": civitai_survey._weighted_top(clip_iw, top_k=4) if len(clip_iw) >= MIN_PRIOR_SAMPLE else None,
            },
            "vae": {
                "n": len(vae_iw),
                "top": civitai_survey._weighted_top(vae_iw, top_k=4) if len(vae_iw) >= MIN_PRIOR_SAMPLE else None,
            },
            "lora_weight": _weighted_summary(target_lora_vw, ndigits=2),
            "sizes": {
                "n": len(size_iw),
                "top": civitai_survey._weighted_top(size_iw, top_k=5) if len(size_iw) >= MIN_PRIOR_SAMPLE else None,
            },
            "prompt_style": {
                "n": len(pstyle_iw),
                "dominant": dominant_pstyle,
                "tags_weight_share": tags_share,
                "distribution": top_pstyle,
                "quality_tags": [qt for qt, _ in sorted(quality_w.items(), key=lambda kv: -kv[1])[:6]],
                "negative_common": [nt for nt, _ in sorted(neg_w.items(), key=lambda kv: -kv[1])[:8]],
                "examples": examples,
            },
            "co_resources": co_list,
        },
        "source": "civitai:images_api(by=modelVersionId,withMeta=true,sort=Most Reactions,period=AllTime)",
        "reliability": (
            "medium_reaction_weighted_single_pass"
            if (pool_kind == "single_pass" and len(pool) >= MIN_PRIOR_SAMPLE)
            else ("low_multipass_fallback" if len(pool) >= MIN_PRIOR_SAMPLE else "insufficient_sample_under_5")
        ),
    }

    # Build up to 5 reference_canaries: single_pass=True, valid dimensions, preferring has_comfy_api_graph=True and 0 extra LoRAs.
    eligible_canaries: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for r in single_rows:
        w_px, h_px = r.get("width"), r.get("height")
        if not (isinstance(w_px, int) and isinstance(h_px, int) and 256 <= w_px <= 2048 and 256 <= h_px <= 2048):
            continue
        if is_lora_target and _match_target_lora_weight(
            r, version_id=vid_int, file_stem=file_stem, autov2=autov2, sha256=sha256
        ) is None and vid_int not in (r.get("modelVersionIds") or []):
            continue
        extra_loras = _count_extra_loras(
            r, is_lora_target=is_lora_target, version_id=vid_int, file_stem=file_stem, autov2=autov2, sha256=sha256
        )
        has_comfy = bool(r.get("has_comfy_api_graph"))
        rx = int(r.get("reactions") or 0)
        rank_key = (
            0 if (has_comfy and extra_loras == 0) else (1 if extra_loras == 0 else (2 if has_comfy else 3)),
            extra_loras,
            -rx,
            -int(r.get("id") or 0),
        )
        canary_row = {
            "id": r.get("id"),
            "url": r.get("url"),
            "hash": r.get("hash"),
            "tool": r.get("tool"),
            "has_comfy_api_graph": has_comfy,
            "reactions": rx,
            "prompt": r.get("prompt"),
            "negative": r.get("negative"),
            "seed": r.get("seed"),
            "steps": r.get("steps"),
            "cfg": r.get("cfg"),
            "distilled_cfg": r.get("distilled_cfg"),
            "sampler": r.get("sampler"),
            "scheduler": r.get("scheduler"),
            "clip_skip": r.get("clip_skip"),
            "shift": r.get("shift"),
            "vae": r.get("vae"),
            "width": w_px,
            "height": h_px,
            "loras": r.get("loras") or [],
            "extra_lora_count": extra_loras,
        }
        eligible_canaries.append((rank_key, canary_row))

    eligible_canaries.sort(key=lambda pair: pair[0])
    picked_canaries = [row for _, row in eligible_canaries[:5]]
    canaries_out = {
        "count": len(picked_canaries),
        "comfy_graph_count": sum(1 for c in picked_canaries if c["has_comfy_api_graph"]),
        "zero_extra_lora_count": sum(1 for c in picked_canaries if c["extra_lora_count"] == 0),
        "value": picked_canaries,
        "source": "civitai:single_pass_version_images",
        "reliability": (
            "high_comfy_api_graph"
            if any(c["has_comfy_api_graph"] and c["extra_lora_count"] == 0 for c in picked_canaries)
            else ("medium_a1111_rng_differs" if picked_canaries else "none")
        ),
    }

    return community_out, canaries_out


def _file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(fh, "sha256").hexdigest()
        h = hashlib.sha256()
        while chunk := fh.read(4 * 1024 * 1024):
            h.update(chunk)
        return h.hexdigest()


def resolve_by_hash(
    file_or_hash: str | Path,
    *,
    cache_dir: str | Path | None = None,
    allow_network: bool = True,
    sfw_only: bool | None = None,
) -> dict[str, Any]:
    """Identify a local `.safetensors` file or SHA-256 / AutoV2 hash via `/api/v1/model-versions/by-hash/<hash>`."""
    sfw = civitai_cache.sfw_enabled(sfw_only)
    local_path: Path | None = None
    if isinstance(file_or_hash, Path) or (isinstance(file_or_hash, str) and Path(file_or_hash).is_file()):
        local_path = Path(file_or_hash)
        digest = _file_sha256(local_path)
    else:
        raw = str(file_or_hash).strip()
        if raw.lower().startswith("sha256:"):
            raw = raw.split(":", 1)[1].strip()
        if not re.fullmatch(r"[0-9a-fA-F]{10}|[0-9a-fA-F]{64}", raw):
            raise ValueError(f"Expected 64-char SHA-256, 10-char AutoV2 hash, or existing file path; got {file_or_hash!r}")
        digest = raw.upper() if len(raw) == 10 else raw.lower()

    ep = f"/api/v1/model-versions/by-hash/{digest}"
    if allow_network:
        version_meta = civitai_cache.fetch_json(ep, cache_dir=cache_dir, sfw_only=sfw)
    else:
        version_meta = civitai_cache.get_cached(ep, cache_dir=cache_dir)
        if version_meta is None:
            raise LookupError(f"Hash {digest} not in local Civitai cache and allow_network=False")

    if not isinstance(version_meta, dict) or (sfw and version_meta.get("filtered_nsfw")):
        raise ValueError(f"Civitai hash {digest} resolved to an NSFW-rated record excluded by the SFW filter, or an invalid record")

    mid = version_meta.get("modelId")
    model_meta: dict[str, Any] = version_meta.get("model") if isinstance(version_meta.get("model"), dict) else {}
    if isinstance(mid, int):
        m_ep = f"/api/v1/models/{mid}"
        full_m = (
            civitai_cache.fetch_json(m_ep, cache_dir=cache_dir, sfw_only=sfw)
            if allow_network
            else civitai_cache.get_cached(m_ep, cache_dir=cache_dir)
        )
        if isinstance(full_m, dict) and not (sfw and full_m.get("filtered_nsfw")):
            model_meta = full_m
    return {"hash": digest, "local_path": local_path, "model_meta": model_meta, "version_meta": version_meta}


def _fetch_civitai_model_and_version(
    parsed: Mapping[str, Any],
    *,
    cache_dir: str | Path | None = None,
    allow_network: bool = True,
    sfw_only: bool | None = None,
) -> dict[str, Any]:
    sfw = civitai_cache.sfw_enabled(sfw_only)

    def get_doc(ep: str) -> dict[str, Any]:
        doc = civitai_cache.fetch_json(ep, cache_dir=cache_dir, sfw_only=sfw) if allow_network else civitai_cache.get_cached(ep, cache_dir=cache_dir)
        if not isinstance(doc, dict):
            raise LookupError(f"Missing Civitai response for {ep}")
        if sfw and doc.get("filtered_nsfw"):
            raise ValueError(f"Civitai resource at {ep} is NSFW-rated and excluded by the SFW filter")
        return doc

    model_meta: dict[str, Any] = {}
    version_meta: dict[str, Any] = {}
    if "version_id" in parsed and "model_id" not in parsed:
        vid = int(parsed["version_id"])
        version_meta = get_doc(f"/api/v1/model-versions/{vid}")
        mid = version_meta.get("modelId")
        if isinstance(mid, int):
            try:
                model_meta = get_doc(f"/api/v1/models/{mid}")
            except (OSError, urllib.error.URLError, LookupError):
                model_meta = version_meta.get("model") or {}
    else:
        mid = int(parsed["model_id"])
        model_meta = get_doc(f"/api/v1/models/{mid}")
        versions = model_meta.get("modelVersions") or []
        if "version_id" in parsed:
            vid = int(parsed["version_id"])
            found = next((v for v in versions if isinstance(v, dict) and v.get("id") == vid), None)
            version_meta = found if found is not None else get_doc(f"/api/v1/model-versions/{vid}")
        else:
            if not versions:
                raise ValueError(f"Civitai model {mid} has no published versions")
            version_meta = versions[0]
    return {"model_meta": model_meta, "version_meta": version_meta}


def _resolve_target_for_priors(
    target: str | int | Path,
    *,
    version_id: int | None = None,
    cache_dir: str | Path | None = None,
    home: Path | None = None,
    allow_network: bool = True,
    sfw_only: bool | None = None,
) -> dict[str, Any]:
    """Resolve any model/version ID, Civitai URL, hash, local `.safetensors` file, or Artpipe model ID."""
    base_home = Path(home).resolve() if home is not None else model_fetch._home().resolve()

    if isinstance(target, Path) or (
        isinstance(target, str)
        and not target.startswith(("http://", "https://", "civitai:", "sha256:"))
        and Path(target).is_file()
    ):
        lp = Path(target).resolve()
        sha = _file_sha256(lp)
        try:
            hit = resolve_by_hash(sha, cache_dir=cache_dir, allow_network=allow_network, sfw_only=sfw_only)
            return {**hit, "resolved_via": "local_file", "local_path": lp, "sha256": sha}
        except (urllib.error.HTTPError, LookupError, OSError):
            return {"resolved_via": "local_file_unlisted", "local_path": lp, "sha256": sha, "model_meta": {}, "version_meta": {}}

    if isinstance(target, int) and not isinstance(target, bool):
        target = f"civitai:{target}"

    raw = str(target).strip()

    clean_hex = raw.split(":", 1)[1].strip() if raw.lower().startswith("sha256:") else raw
    if re.fullmatch(r"[0-9a-fA-F]{64}|[0-9a-fA-F]{10}", clean_hex) and not clean_hex.isdigit():
        hit = resolve_by_hash(clean_hex, cache_dir=cache_dir, allow_network=allow_network, sfw_only=sfw_only)
        return {**hit, "resolved_via": "by_hash", "sha256": clean_hex.lower() if len(clean_hex) == 64 else None}

    if not raw.lower().startswith(("civitai:", "http://", "https://")) and "/" not in raw and not raw.isdigit():
        fetched = model_fetch.fetched_records(base_home).get(raw)
        if fetched:
            lp = base_home / fetched["path"]
            local_p = lp if lp.is_file() else None
            if fetched.get("source") == "civitai" and fetched.get("source_url"):
                parsed = model_fetch.parse_reference(fetched["source_url"])
                resolved = _fetch_civitai_model_and_version(parsed, cache_dir=cache_dir, allow_network=allow_network, sfw_only=sfw_only)
                return {**resolved, "resolved_via": "fetched_id", "local_path": local_p, "sha256": fetched.get("sha256")}
            if fetched.get("sha256"):
                try:
                    hit = resolve_by_hash(fetched["sha256"], cache_dir=cache_dir, allow_network=allow_network, sfw_only=sfw_only)
                    return {**hit, "resolved_via": "fetched_id", "local_path": local_p, "sha256": fetched["sha256"]}
                except (urllib.error.HTTPError, LookupError, OSError):
                    return {
                        "resolved_via": "fetched_id_non_civitai",
                        "local_path": local_p,
                        "sha256": fetched.get("sha256"),
                        "fetched_record": fetched,
                        "model_meta": {"name": fetched.get("title"), "type": fetched.get("type")},
                        "version_meta": {
                            "baseModel": fetched.get("upstream_base_model") or fetched.get("base_model"),
                            "trainedWords": fetched.get("trigger_words") or [],
                        },
                    }
        # Also support locked Artpipe profile IDs via their primary slot SHA-256
        try:
            import model_profiles as profiles
            prof = profiles.metadata(raw)
            rows = profiles.weight_rows({raw: prof}, profiles.locks())
            primary_slot = "checkpoint" if "checkpoint" in prof["files"] else ("denoiser" if "denoiser" in prof["files"] else next(iter(prof["files"])))
            rel_slot = profiles.relative_file(primary_slot, prof["files"][primary_slot], prof["family"])
            row = next((r for r in rows if r["path"] == rel_slot), rows[0] if rows else None)
            if row and row.get("sha256"):
                lp_cand = profiles.loader_path(base_home, row["path"])
                local_p = lp_cand if lp_cand.is_file() else None
                try:
                    hit = resolve_by_hash(row["sha256"], cache_dir=cache_dir, allow_network=allow_network, sfw_only=sfw_only)
                    return {**hit, "resolved_via": "lock_hash", "local_path": local_p, "sha256": row["sha256"]}
                except (urllib.error.HTTPError, LookupError, OSError):
                    return {
                        "resolved_via": "lock_unlisted",
                        "local_path": local_p,
                        "sha256": row["sha256"],
                        "model_meta": {"name": raw, "type": primary_slot},
                        "version_meta": {"baseModel": prof["family"]},
                    }
        except Exception:
            pass

    civitai_ref = f"civitai:{raw}" if raw.isdigit() else raw
    parsed = model_fetch.parse_reference(civitai_ref)
    if parsed.get("provider") != "civitai":
        raise ValueError(f"civitai.priors expects a Civitai ref/URL, hash, local .safetensors file, or model ID (got {target!r})")
    if version_id is not None:
        parsed["version_id"] = int(version_id)
    resolved = _fetch_civitai_model_and_version(parsed, cache_dir=cache_dir, allow_network=allow_network, sfw_only=sfw_only)
    via = "version_id" if ("version_id" in parsed and "model_id" not in parsed) else "model_id"
    return {**resolved, "resolved_via": via, "local_path": None, "sha256": None}


def priors(
    target: str | int | Path,
    *,
    version_id: int | None = None,
    inspect_header: bool = True,
    sample_limit: int = DEFAULT_SAMPLE_LIMIT,
    cache_dir: str | Path | None = None,
    home: str | Path | None = None,
    allow_network: bool = True,
    sfw_only: bool | None = None,
) -> dict[str, Any]:
    """Return compact, source-tagged tuning and caller priors (`artpipe.civitai_priors/1`)."""
    base_home = Path(home).resolve() if home is not None else model_fetch._home().resolve()
    resolved = _resolve_target_for_priors(
        target, version_id=version_id, cache_dir=cache_dir, home=base_home, allow_network=allow_network,
        sfw_only=sfw_only,
    )
    model_meta = resolved.get("model_meta") or {}
    version_meta = resolved.get("version_meta") or {}
    files = version_meta.get("files") or []
    chosen_file, _ = _choose_primary_file(files)

    hashes = (chosen_file or {}).get("hashes") or {}
    sha256 = resolved.get("sha256") or (str(hashes["SHA256"]).lower() if hashes.get("SHA256") else None)
    autov2 = str(hashes["AutoV2"]).upper() if hashes.get("AutoV2") else (sha256[:10].upper() if sha256 else None)

    local_path: Path | None = resolved.get("local_path")
    if local_path is None and sha256:
        for rec in model_fetch.fetched_records(base_home).values():
            if rec.get("sha256") == sha256 and (base_home / rec["path"]).is_file():
                local_path = base_home / rec["path"]
                break

    header_info: dict[str, Any] = {"inspected": False, "reason": "skipped"}
    if inspect_header:
        if local_path is not None and local_path.is_file():
            header_info = inspect_safetensors_header(local_path, expected_sha256=sha256, cache_dir=cache_dir, allow_network=False)
        elif chosen_file and chosen_file.get("downloadUrl") and str(chosen_file.get("name") or "").lower().endswith(".safetensors"):
            header_info = inspect_safetensors_header(
                chosen_file["downloadUrl"],
                expected_sha256=sha256,
                cache_dir=cache_dir,
                allow_network=allow_network,
            )
        else:
            header_info = {"inspected": False, "reason": "no_safetensors_download_url"}

    raw_type = model_meta.get("type") or (version_meta.get("model") or {}).get("type")
    norm_type = model_fetch._normalize_civitai_type(raw_type) or header_info.get("detected_type") or "unknown"
    compat = analyze_compatibility(model_meta, version_meta, chosen_file, header_info, home=base_home)
    artpipe_family = compat["value"].get("artpipe_family")
    is_lora_target = norm_type == "lora"
    is_edit_family = artpipe_family == "qwenedit"

    pub_settings = parse_publisher_settings(model_meta.get("description"), version_meta.get("description"))
    if version_meta.get("id"):
        comm_settings, ref_canaries = mine_version_community(
            version_meta,
            chosen_file=chosen_file,
            is_lora_target=is_lora_target,
            is_edit_family=is_edit_family,
            sha256=sha256,
            sample_limit=sample_limit,
            cache_dir=cache_dir,
            allow_network=allow_network,
            sfw_only=sfw_only,
        )
    else:
        comm_settings = {
            "n": 0,
            "single_pass_n": 0,
            "pool": "none",
            "pool_n": 0,
            "has_meta_n": 0,
            "images_checked": 0,
            "min_sample_rule": MIN_PRIOR_SAMPLE,
            "single_pass_fallback_min": SINGLE_PASS_FALLBACK_MIN,
            "value": {},
            "source": "none",
            "reliability": "unlisted_on_civitai",
        }
        ref_canaries = {"count": 0, "comfy_graph_count": 0, "zero_extra_lora_count": 0, "value": [], "source": "none", "reliability": "none"}

    api_words = split_trigger_words(version_meta.get("trainedWords"))
    hdr_concepts = header_info.get("concept_tags") or []
    modelspec_trig = ((header_info.get("modelspec") or {}).get("trigger_phrase") or "").strip()
    merged_triggers = list(api_words)
    if modelspec_trig and modelspec_trig.lower() not in {w.lower() for w in merged_triggers}:
        merged_triggers.append(modelspec_trig)

    trig_rel = (
        "high_corroborated_by_header"
        if (merged_triggers and hdr_concepts)
        else ("medium_api_trained_words" if merged_triggers else ("medium_header_tag_frequency_only" if hdr_concepts else "none"))
    )

    lic_safety = analyze_license_and_safety(model_meta, version_meta, files, header_info)

    mid = model_meta.get("id") or version_meta.get("modelId")
    vid = version_meta.get("id")
    file_bytes = (
        header_info.get("bytes")
        if isinstance(header_info.get("bytes"), int)
        else (int(round(float(chosen_file["sizeKB"]) * 1024)) if chosen_file and isinstance(chosen_file.get("sizeKB"), (int, float)) else None)
    )
    source_url = (
        f"https://civitai.com/models/{mid}?modelVersionId={vid}"
        if (mid and vid)
        else (f"https://civitai.com/model-versions/{vid}" if vid else None)
    )

    rec_weight = None
    rec_weight_source = None
    pub_lw = (pub_settings["value"].get("lora_weight") or {}).get("recommended")
    comm_lw_obj = (comm_settings.get("value") or {}).get("lora_weight") or {}
    comm_lw = comm_lw_obj.get("median")
    if comm_lw is not None:
        rec_weight = comm_lw
        rec_weight_source = f"community_target_lora_median(n={comm_lw_obj.get('n')})"
    elif pub_lw is not None:
        rec_weight = pub_lw
        rec_weight_source = "publisher_description"

    return {
        "ok": True,
        "schema": PRIORS_SCHEMA,
        "query": _display_rel_path(target, base_home),
        "resolved_via": resolved["resolved_via"],
        "identity": {
            "model_id": mid,
            "version_id": vid,
            "name": model_meta.get("name") or (version_meta.get("model") or {}).get("name") or (local_path.stem if local_path else None),
            "version_name": version_meta.get("name"),
            "type": norm_type,
            "upstream_type": raw_type,
            "air": version_meta.get("air"),
            "filename": (chosen_file or {}).get("name") or (local_path.name if local_path else None),
            "sha256": sha256,
            "autov2": autov2,
            "bytes": file_bytes,
            "source_url": source_url,
        },
        "recommended_lora_weight": {
            "value": rec_weight,
            "source": rec_weight_source or "none",
            "reliability": "medium_empirical" if comm_lw is not None else ("low_publisher_text" if pub_lw is not None else "none"),
        },
        "publisher_settings": pub_settings,
        "community_settings": comm_settings,
        "trigger_words": {
            "value": merged_triggers,
            "trained_words_api": api_words,
            "header_concept_tags": hdr_concepts[:10],
            "source": "civitai:version.trainedWords+safetensors:ss_tag_frequency",
            "reliability": trig_rel,
        },
        "header_facts": {
            "value": {k: v for k, v in header_info.items() if k != "top_training_tags"},
            "source": "safetensors:python_isolated_header",
            "reliability": "exact_tensors_medium_training_tags" if header_info.get("inspected") else "uninspected",
        },
        "compatibility": compat,
        "license_and_scans": lic_safety,
        "reference_canaries": ref_canaries,
    }


def search_models(
    query: str = "",
    *,
    model_type: str | None = None,
    base: str | None = None,
    tag: str | None = None,
    sort: str = "Highest Rated",
    commercial_only: bool = False,
    max_vram_mib: int | None = None,
    limit: int = 8,
    inspect_headers: bool = False,
    cache_dir: str | Path | None = None,
    home: str | Path | None = None,
    allow_network: bool = True,
    sfw_only: bool | None = None,
) -> dict[str, Any]:
    """Token-compact public Civitai model/LoRA search for the calling AI (`./art models --search`)."""
    limit = max(1, min(50, int(limit)))
    sfw = civitai_cache.sfw_enabled(sfw_only)
    params: list[tuple[str, Any]] = [("sort", sort), ("limit", min(100, max(20, limit * 3)))]
    if sfw:
        params.append(("nsfw", "false"))
    if query and query.strip():
        params.append(("query", query.strip()))
    if tag and tag.strip():
        params.append(("tag", tag.strip()))
    if model_type:
        api_t = CIVITAI_TYPE_TO_API.get(model_type.lower())
        if not api_t:
            raise ValueError(f"Unsupported --type {model_type!r}; choose from {sorted(CIVITAI_TYPE_TO_API)}")
        params.append(("types", api_t))
        if model_type.lower() == "lora":
            params.append(("types", "LoCon"))
            params.append(("types", "DoRA"))

    norm_base = None
    if base:
        norm_base = base.strip().lower()
        if norm_base not in FAMILY_TO_CIVITAI_BASES:
            raise ValueError(f"Unsupported --base {base!r}; choose from {sorted(FAMILY_TO_CIVITAI_BASES)}")
        for cb in FAMILY_TO_CIVITAI_BASES[norm_base]:
            params.append(("baseModels", cb))

    if allow_network:
        doc = civitai_cache.fetch_json("/api/v1/models", params, cache_dir=cache_dir, sfw_only=sfw)
    else:
        doc = civitai_cache.get_cached("/api/v1/models", params, cache_dir=cache_dir)
        if doc is None:
            want_sig = sorted((k, str(v)) for k, v in params if k != "limit")
            for ent in civitai_cache.iter_entries(resource="models", cache_dir=cache_dir):
                if ent.get("endpoint") != "/api/v1/models" or not isinstance(ent.get("response"), dict):
                    continue
                ep_params = ent.get("params") or []
                pairs = ep_params.items() if isinstance(ep_params, Mapping) else ep_params
                ent_sig = sorted(
                    (str(k), str(val).lower() if isinstance(val, bool) else str(val))
                    for k, raw_v in pairs
                    if str(k) != "limit"
                    for val in (raw_v if isinstance(raw_v, (list, tuple)) else (raw_v,))
                )
                if ent_sig == want_sig:
                    doc = ent["response"]
                    break
        if doc is None:
            doc = {"items": []}

    base_home = Path(home).resolve() if home is not None else model_fetch._home().resolve()
    vram_cap = max_vram_mib if max_vram_mib is not None else _host_vram_limit_mib(base_home)
    results: list[dict[str, Any]] = []

    for m in (doc.get("items") or []):
        if not isinstance(m, dict) or (sfw and m.get("nsfw") is True):
            continue
        versions = m.get("modelVersions") or []
        if not versions:
            continue
        chosen_v = None
        for v in versions:
            if not isinstance(v, dict):
                continue
            vfam, _ = normalize_base_family(v.get("baseModel"))
            if norm_base is None or vfam == norm_base:
                chosen_v = v
                break
        if chosen_v is None:
            continue

        files = chosen_v.get("files") or []
        chosen_file, _ = _choose_primary_file(files)
        hdr = None
        if inspect_headers and chosen_file and chosen_file.get("downloadUrl") and str(chosen_file.get("name") or "").lower().endswith(".safetensors"):
            sha = str(((chosen_file.get("hashes") or {}).get("SHA256")) or "").lower() or None
            hdr = inspect_safetensors_header(
                chosen_file["downloadUrl"], expected_sha256=sha, cache_dir=cache_dir, allow_network=allow_network
            )

        compat = analyze_compatibility(m, chosen_v, chosen_file, hdr, host_vram_mib=vram_cap, home=base_home)["value"]
        lic = analyze_license_and_safety(m, chosen_v, files, hdr)["value"]
        if commercial_only and not lic["commercial_images"]:
            continue
        if max_vram_mib is not None and compat["vram_mib"] is not None and compat["vram_mib"] > max_vram_mib:
            continue

        pub = parse_publisher_settings(m.get("description"), chosen_v.get("description"))["value"]
        rec_w = (pub.get("lora_weight") or {}).get("recommended")
        triggers = split_trigger_words(chosen_v.get("trainedWords"))[:5]
        recency = _compute_recency_metrics(m, chosen_v)

        mid, vid = m.get("id"), chosen_v.get("id")
        all_warnings = [*compat["warnings"], *lic["warnings"]]
        row: dict[str, Any] = {
            "ref": f"civitai:{mid}@{vid}",
            "name": m.get("name"),
            "version": chosen_v.get("name"),
            "type": model_fetch._normalize_civitai_type(m.get("type")) or str(m.get("type") or "").lower(),
            "base_model": compat["artpipe_family"] or compat["detected_base"],
            "upstream_base": chosen_v.get("baseModel"),
            "weights_mib": compat["weights_mib"],
            "vram_mib": compat["vram_mib"],
            "vram_estimated": compat["vram_estimated"],
            "measured_on": compat["measured_on"],
            "fits_configured_device": compat["fits_configured_device"],
            "fits_host_vram": compat["fits_host_vram"],
            "safetensors": lic["safetensors_available"],
            "anonymous_download": lic["anonymous_download"],
            "commercial_images": lic["commercial_images"],
            "allow_commercial_use": lic["allow_commercial_use"],
            "explicit_license": lic["explicit_license"],
            "trigger_words": triggers,
            "recommended_weight": rec_w,
            "published_at": recency["published_at"],
            "age_months": recency["age_months"],
            "downloads": recency["downloads"],
            "downloads_per_month": recency["downloads_per_month"],
            "thumbs_up": recency["thumbs_up"],
            "thumbs_up_per_month": recency["thumbs_up_per_month"],
            "approval_ratio": recency["approval_ratio"],
            "tags": (m.get("tags") or [])[:6],
            "warnings": all_warnings,
        }
        if isinstance(m.get("nsfw"), bool):
            row["nsfw"] = m["nsfw"]
        if hdr and hdr.get("inspected"):
            row["header"] = {
                "precision": hdr.get("precision"),
                "network_dim": hdr.get("network_dim"),
                "has_te_weights": hdr.get("has_te_weights"),
                "concept_tags": [t for t, _ in (hdr.get("concept_tags") or [])[:5]],
            }
        results.append(row)
        if len(results) >= limit:
            break

    return {
        "ok": True,
        "schema": SEARCH_SCHEMA,
        "query": query,
        "filters": {"type": model_type, "base": norm_base, "tag": tag, "sort": sort, "commercial_only": commercial_only,
                    "sfw_only": sfw},
        "count": len(results),
        "models": results,
    }


def check_lora_compatibility(
    lora: str | Path | Mapping[str, Any],
    target_engine: str,
    *,
    target_model: str | None = None,
    explicit_base: str | None = None,
    inspect_header: bool = False,
    home: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Check whether a LoRA (fetched ID, relative slot path, local file, or record) matches `target_engine`."""
    base_home = Path(home).resolve() if home is not None else model_fetch._home().resolve()
    engine = target_engine.strip().lower()
    model_low = (target_model or engine).strip().lower()

    rec: dict[str, Any] | None = None
    local_file: Path | None = None
    label = str(lora.get("id") or lora.get("file")) if isinstance(lora, Mapping) else str(lora)

    if isinstance(lora, Mapping):
        rec = dict(lora)
        rel_p = rec.get("path")
        if isinstance(rel_p, str) and rel_p:
            if (base_home / rel_p).is_file():
                local_file = base_home / rel_p
            elif Path(rel_p).is_file():
                local_file = Path(rel_p)
    elif isinstance(lora, Path) or (isinstance(lora, str) and Path(lora).is_file()):
        local_file = Path(lora)
    elif isinstance(lora, str):
        fetched = model_fetch.fetched_records(base_home)
        if lora in fetched:
            rec = fetched[lora]
        else:
            rec = next((r for r in fetched.values() if r.get("slot_file") == lora or r.get("path") == lora), None)
        if rec and (base_home / rec["path"]).is_file():
            local_file = base_home / rec["path"]
        elif not lora.startswith("@"):
            cand = base_home / "comfyui/models/loras" / lora
            if cand.is_file():
                local_file = cand

    download_base = rec.get("base_model") if rec else None
    sub_arch = rec.get("sub_arch") if rec else None
    upstream_base = rec.get("upstream_base_model") if rec else None
    if not sub_arch and upstream_base:
        _, sub_arch = normalize_base_family(upstream_base)

    explicit_fam, explicit_sub = (None, None)
    if explicit_base is not None and str(explicit_base).strip():
        explicit_fam, explicit_sub = normalize_base_family(str(explicit_base))
        if explicit_fam is None:
            explicit_fam = str(explicit_base).strip().lower()

    hdr = None
    if (inspect_header or not download_base or explicit_fam) and local_file is not None and local_file.is_file():
        hdr = inspect_safetensors_header(local_file, cache_dir=cache_dir, allow_network=False)

    reasons: list[str] = []
    warnings: list[str] = []
    hdr_ok = bool(hdr and hdr.get("inspected"))
    hdr_keys_base = (hdr.get("keys_base") or hdr.get("detected_base")) if hdr_ok else None

    if explicit_fam:
        lora_base = explicit_fam
        sub_arch = explicit_sub or (hdr.get("sub_arch") if hdr_ok else None) or sub_arch
        if hdr_keys_base and hdr_keys_base != explicit_fam:
            warnings.append(
                f"LoRA {label!r}: using explicit family {explicit_fam!r}, though safetensors keys match {hdr_keys_base!r}"
            )
    elif download_base:
        lora_base = download_base
        if hdr_ok:
            if hdr_keys_base and hdr_keys_base != download_base:
                warnings.append(
                    f"LoRA {label!r}: download page states {download_base!r}, though safetensors keys match {hdr_keys_base!r}"
                )
            sub_arch = sub_arch or hdr.get("sub_arch")
    elif hdr_ok:
        lora_base = hdr.get("detected_base")
        sub_arch = hdr.get("sub_arch") or sub_arch
        if lora_base is None:
            if hdr.get("header_keys_disagree"):
                reasons.append(
                    f"LoRA {label!r} family is unknown: header says {hdr.get('header_base')!r} "
                    f"but keys match {hdr.get('keys_base')!r}; set family on the LoRA entry if it matches {engine!r}"
                )
            else:
                reasons.append(
                    f"LoRA {label!r} family is unknown (header and keys do not identify a base model); "
                    f"set family on the LoRA entry if it matches {engine!r}"
                )
    else:
        lora_base = None

    if lora_base and lora_base != engine:
        reasons.append(f"LoRA {label!r} targets base_model {lora_base!r}, incompatible with engine {engine!r}")
    if engine == "klein" and sub_arch:
        target_is_9b = "9b" in model_low
        if sub_arch == "klein_9b" and not target_is_9b:
            reasons.append(f"LoRA {label!r} is FLUX.2 Klein 9B (hidden dim 4096), incompatible with 4B profile {model_low!r}")
        elif sub_arch == "klein_4b" and target_is_9b:
            reasons.append(f"LoRA {label!r} is FLUX.2 Klein 4B (hidden dim 3072), incompatible with 9B profile {model_low!r}")
    if engine == "sdxl" and sub_arch in ("sdxl_pony", "sdxl_illustrious", "sdxl_noob") and model_low in ("sdxl", "animagine"):
        warnings.append(f"LoRA {label!r} was trained on {upstream_base or sub_arch}; works best with matching Illustrious/NoobAI/Pony checkpoint")

    return {
        "ok": not reasons,
        "compatible": not reasons,
        "lora": label,
        "lora_base": lora_base,
        "sub_arch": sub_arch,
        "has_te_weights": hdr.get("has_te_weights") if (hdr and hdr.get("inspected")) else None,
        "target_engine": engine,
        "target_model": target_model or engine,
        "errors": reasons,
        "warnings": warnings,
    }


def _parse_iso_dt(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    txt = raw.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(txt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _compute_recency_metrics(
    model_meta: Mapping[str, Any],
    version_meta: Mapping[str, Any],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute recency-adjusted approval and downloads/month to correct cumulative age bias."""
    ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    v_stats = version_meta.get("stats") if isinstance(version_meta.get("stats"), Mapping) else {}
    m_stats = model_meta.get("stats") if isinstance(model_meta.get("stats"), Mapping) else {}

    v_pub_raw = version_meta.get("publishedAt") or version_meta.get("createdAt")
    m_pub_raw = model_meta.get("publishedAt") or model_meta.get("createdAt")
    if not m_pub_raw and isinstance(model_meta.get("modelVersions"), list):
        v_dates = [
            dt for v in model_meta["modelVersions"]
            if isinstance(v, Mapping) and (dt := _parse_iso_dt(v.get("publishedAt") or v.get("createdAt"))) is not None
        ]
        if v_dates:
            m_pub_raw = min(v_dates).strftime("%Y-%m-%dT%H:%M:%SZ")

    use_version_stats = bool(v_stats and (v_stats.get("downloadCount") or v_stats.get("thumbsUpCount")) and v_pub_raw)
    stats_src = v_stats if use_version_stats else (m_stats or v_stats)
    pub_raw = v_pub_raw if use_version_stats else (m_pub_raw or v_pub_raw)
    pub_dt = _parse_iso_dt(pub_raw)

    dl = int(stats_src.get("downloadCount") or m_stats.get("downloadCount") or 0)
    up = int(stats_src.get("thumbsUpCount") or m_stats.get("thumbsUpCount") or 0)
    down = int(stats_src.get("thumbsDownCount") or m_stats.get("thumbsDownCount") or 0)
    approval = round(up / (up + down), 4) if (up + down) > 0 else None

    age_months: float | None = None
    dl_per_month: float | None = None
    up_per_month: float | None = None
    if pub_dt is not None:
        elapsed_days = max(0.0, (ref_now - pub_dt).total_seconds() / 86400.0)
        age_months = round(max(0.5, elapsed_days / 30.4375), 2)
        dl_per_month = round(dl / age_months, 1)
        up_per_month = round(up / age_months, 1)

    return {
        "published_at": pub_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if pub_dt is not None else None,
        "age_months": age_months,
        "stats_scope": "version" if use_version_stats else "model",
        "downloads": dl,
        "downloads_per_month": dl_per_month,
        "thumbs_up": up,
        "thumbs_up_per_month": up_per_month,
        "approval_ratio": approval,
    }


def _within_family_community_rank_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Rank remote Civitai candidates strictly within one base-model family by recency-adjusted rate."""
    safe_ok = 1 if (row.get("safetensors") is not False and row.get("anonymous_download") is not False) else 0
    fits_hw = 1 if row.get("fits_host_vram") is not False else 0
    approval = float(row["approval_ratio"]) if isinstance(row.get("approval_ratio"), (int, float)) else 0.95
    up_pm = float(row["thumbs_up_per_month"]) if isinstance(row.get("thumbs_up_per_month"), (int, float)) else -1.0
    dl_pm = float(row["downloads_per_month"]) if isinstance(row.get("downloads_per_month"), (int, float)) else -1.0
    eff_up_rate = round(up_pm * approval, 3) if up_pm >= 0 else -1.0
    return (
        -safe_ok,
        -fits_hw,
        -eff_up_rate,
        -dl_pm,
        -approval,
        -int(row.get("thumbs_up") or 0),
        str(row.get("ref") or ""),
    )


def _extract_measured_on(
    doc: Mapping[str, Any] | None,
    *,
    ranking: Mapping[str, Any] | None = None,
    conditions: Mapping[str, Any] | None = None,
    fallback_name: str | None = None,
) -> dict[str, Any] | None:
    """Normalize any record's device provenance to the `measured_on` device class (host_info.device_class)."""
    for src in (ranking, doc, conditions):
        if not isinstance(src, Mapping):
            continue
        for key in ("measured_on", "measured_on_device", "device_info"):
            val = src.get(key)
            if isinstance(val, Mapping):
                return host_info.device_class(dict(val), fallback_name=fallback_name)
    if fallback_name:
        return host_info.device_class(None, fallback_name=fallback_name)
    return None


def _current_host_environment(code_root: Path, base_home: Path | None = None) -> dict[str, Any]:
    """Return configured host device and fingerprint without assuming or auto-choosing hardware."""
    fp = model_fetch.build_host_fingerprint(base_home, code_root=code_root)
    resolved = model_fetch.resolve_configured_device(base_home)
    cdev = resolved.get("device")
    gpu_name = cdev.get("name") if isinstance(cdev, Mapping) else None
    vram_mib = cdev.get("vram_mib") if isinstance(cdev, Mapping) and isinstance(cdev.get("vram_mib"), int) else None
    detected_list = resolved.get("detected_devices") or []
    return {
        "device": gpu_name,
        "configured_device": cdev,
        "configured_selector": resolved.get("configured_selector"),
        "selection_status": resolved.get("selection_status"),
        "vram_mib": vram_mib,
        "free_vram_mib": resolved.get("free_vram_mib"),
        "ram_mib": resolved.get("ram_mib"),
        "devices": [d.get("name") for d in detected_list if isinstance(d, Mapping) and d.get("name")],
        "detected_devices": detected_list,
        "comfyui_commit": fp.get("comfyui_commit"),
        "host_fingerprint": fp,
    }


def _same_device(measured_dev: Any, host_dev: str | None) -> bool:
    if not isinstance(measured_dev, str) or not measured_dev.strip() or not isinstance(host_dev, str) or not host_dev.strip():
        return False
    return measured_dev.strip().lower() == host_dev.strip().lower()


def _expected_seconds_on_host(measured: Mapping[str, Any] | None, host_device: str | None,
                              host_class: Mapping[str, Any] | None = None) -> float | None:
    """Return measured seconds ONLY when the record was measured on the configured host's device class
    (`measured_on` against `host_class`), or, for local records without a class, the same device name."""
    if not isinstance(measured, Mapping):
        return None
    sec = _num_or_none(measured.get("mean_gpu_seconds_per_image"))
    mon = measured.get("measured_on")
    classes = [c for c in host_info.device_classes(mon) if c["type"] != "unknown"] if isinstance(mon, (Mapping, list)) else []
    if sec is not None and host_class is not None and classes:
        return sec if any(host_info.same_class(c, dict(host_class)) for c in classes) else None
    mdev = (
        mon.get("name")
        if isinstance(mon, Mapping) and mon.get("name")
        else (measured.get("measured_on_device") or (measured.get("conditions") or {}).get("device"))
    )
    if sec is not None and _same_device(mdev, host_device):
        return sec
    return None


def _check_conditions_staleness(
    conditions: Mapping[str, Any] | None,
    *,
    host_device: str | None,
    host_comfyui_commit: str | None,
) -> tuple[bool, list[str]]:
    cond = conditions if isinstance(conditions, Mapping) else {}
    reasons: list[str] = []
    rec_dev = cond.get("device")
    if isinstance(rec_dev, str) and rec_dev.strip() and isinstance(host_device, str) and host_device.strip():
        if rec_dev.strip().lower() != host_device.strip().lower():
            reasons.append(f"device={rec_dev.strip()!r} differs from host {host_device.strip()!r}")
    rec_commit = cond.get("comfyui_commit")
    if isinstance(rec_commit, str) and rec_commit.strip() and isinstance(host_comfyui_commit, str) and host_comfyui_commit.strip():
        rc = rec_commit.strip().lower()
        hc = host_comfyui_commit.strip().lower()
        same_commit = (rc == hc) or (min(len(rc), len(hc)) >= 7 and (hc.startswith(rc) or rc.startswith(hc)))
        if not same_commit:
            reasons.append(f"comfyui_commit={rec_commit.strip()[:12]!r} differs from host lock {host_comfyui_commit.strip()[:12]!r}")
    return bool(reasons), reasons


def _num_or_none(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _ci95_pair(raw: Any) -> list[float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        lo, hi = _num_or_none(raw[0]), _num_or_none(raw[1])
        if lo is not None and hi is not None:
            return [round(lo, 4), round(hi, 4)]
    return None


def _measured_rank_key(measured: Mapping[str, Any] | None) -> tuple[Any, ...]:
    """Rank strictly by `single_seed_pass_ci95` low bound, then `worst_style_pass_rate` (descending)."""
    if not isinstance(measured, Mapping):
        return (1, 1.0, 1.0, 1.0, 1.0, 9999.0)
    ci = _ci95_pair(measured.get("single_seed_pass_ci95"))
    ss_rate = _num_or_none(measured.get("single_seed_pass_rate"))
    ci_lo = ci[0] if ci is not None else (ss_rate if ss_rate is not None else -1.0)
    worst_style = _num_or_none(measured.get("worst_style_pass_rate"))
    within_seeds = _num_or_none(measured.get("within_seeds_pass_rate"))
    mean_q = _num_or_none(measured.get("mean_quality_score"))
    gpu_s = _num_or_none(measured.get("mean_gpu_seconds_per_image"))
    has_tuned = 0 if measured.get("source_schema") in (TUNED_PROFILE_SCHEMA, MODEL_COMPARISON_SCHEMA) else 1
    return (
        has_tuned,
        -ci_lo,
        -(worst_style if worst_style is not None else -1.0),
        -(ss_rate if ss_rate is not None else -1.0),
        -(within_seeds if within_seeds is not None else -1.0),
        -(mean_q if mean_q is not None else -1.0),
        gpu_s if gpu_s is not None else 9999.0,
    )


def load_tuning_evidence(
    home: str | Path | None = None,
    *,
    root: str | Path | None = None,
    style: str | None = None,
    task_kind: str | None = None,
    artpipe_task: str | None = None,
    host_device: str | None = None,
    host_comfyui_commit: str | None = None,
) -> dict[str, Any]:
    """Single isolated loader for `artpipe.tuned_profile/1` and `artpipe.model_comparison/1` records.

    Treats unknown fields as optional and `family` values as open (future families supported).
    Flags records whose `conditions.device` or `conditions.comfyui_commit` differ from the host.
    """
    import paths as art_paths
    from model_records import TUNED

    base_home = Path(home).resolve() if home is not None else model_fetch._home().resolve()
    code_root = Path(root).resolve() if root is not None else Path(art_paths.code_root).resolve()
    host_env = _current_host_environment(code_root, base_home)
    eff_device = host_env["device"] if host_device is None else host_device
    eff_commit = host_env["comfyui_commit"] if host_comfyui_commit is None else host_comfyui_commit
    norm_style = style.strip().lower().replace("-", "_").replace(" ", "_") if isinstance(style, str) and style.strip() else None

    by_model: dict[str, dict[str, Any]] = {}
    tuned_dir = base_home / TUNED
    if tuned_dir.is_dir():
        for p in sorted(tuned_dir.glob("*.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(doc, dict) or doc.get("schema") not in (None, TUNED_PROFILE_SCHEMA):
                continue
            cond = doc.get("conditions") if isinstance(doc.get("conditions"), Mapping) else {}
            rank_obj = doc.get("ranking") if isinstance(doc.get("ranking"), Mapping) else {}
            rec_task_kind = cond.get("task_kind") or doc.get("task_kind")
            if task_kind and rec_task_kind and str(rec_task_kind).lower() != task_kind.lower():
                continue
            stale, stale_reasons = _check_conditions_staleness(
                cond, host_device=eff_device, host_comfyui_commit=eff_commit
            )
            raw_ps = doc.get("per_style") if isinstance(doc.get("per_style"), Mapping) else rank_obj.get("per_style")
            per_style = raw_ps if isinstance(raw_ps, Mapping) else {}
            style_slice = None
            if norm_style and per_style:
                for sk, sv in per_style.items():
                    if str(sk).strip().lower().replace("-", "_").replace(" ", "_") == norm_style and isinstance(sv, Mapping):
                        style_slice = {
                            "style": str(sk),
                            "n": sv.get("n"),
                            "pass_rate": _num_or_none(sv.get("pass_rate")),
                            "mean_quality": _num_or_none(sv.get("mean_quality")),
                        }
                        break

            def _rk(field: str) -> Any:
                return doc.get(field) if doc.get(field) is not None else rank_obj.get(field)

            rec_device = cond.get("device") if isinstance(cond.get("device"), str) and cond["device"].strip() else None
            rec_measured_on = _extract_measured_on(doc, ranking=rank_obj, conditions=cond, fallback_name=rec_device)
            if rec_device is None and rec_measured_on is not None:
                rec_device = rec_measured_on.get("name")
            summary = {
                "source_schema": doc.get("schema") or TUNED_PROFILE_SCHEMA,
                "record_path": _display_rel_path(p, base_home, code_root),
                "target": str(doc.get("target") or p.stem),
                "family": str(doc["family"]).strip() if isinstance(doc.get("family"), str) and doc["family"].strip() else None,
                "target_kind": doc.get("target_kind"),
                "confidence": doc.get("confidence") or "preliminary",
                "promoted": doc.get("promoted"),
                "recommended_id": doc.get("recommended_id"),
                "recommended_model": doc.get("recommended_model"),
                "recommended_settings": doc.get("recommended_settings"),
                "single_seed_pass_rate": _num_or_none(_rk("single_seed_pass_rate")),
                "single_seed_pass_ci95": _ci95_pair(_rk("single_seed_pass_ci95")),
                "within_seeds_pass_rate": _num_or_none(_rk("within_seeds_pass_rate")),
                "worst_style_pass_rate": _num_or_none(_rk("worst_style_pass_rate")),
                "mean_quality_score": _num_or_none(_rk("mean_quality_score")),
                "quality_ci95": _ci95_pair(_rk("quality_ci95")),
                "mean_gpu_seconds_per_image": _num_or_none(_rk("mean_gpu_seconds_per_image")),
                "measured_on": rec_measured_on,
                "measured_on_device": rec_device,
                "n_cells": _rk("n_cells"),
                "n_cases": _rk("n_cases"),
                "n_styles": _rk("n_styles"),
                "style_match": style_slice,
                "conditions": dict(cond),
                "possibly_stale": stale,
                "stale_reasons": stale_reasons,
                "updated": doc.get("updated") or doc.get("date"),
            }
            keys = {p.stem, summary["target"]}
            for alias_k in ("recommended_id", "recommended_model"):
                if isinstance(doc.get(alias_k), str) and doc[alias_k].strip():
                    keys.add(doc[alias_k].strip())
            for k in keys:
                prev = by_model.get(k)
                if prev is None or _measured_rank_key(summary) < _measured_rank_key(prev):
                    by_model[k] = summary

    comparisons: list[dict[str, Any]] = []
    comp_dir = base_home / "data/artpipe/models/comparisons"
    if comp_dir.is_dir():
        for p in sorted(comp_dir.glob("*.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(doc, dict) or doc.get("schema") not in (None, MODEL_COMPARISON_SCHEMA):
                continue
            rec_tk = doc.get("task_kind")
            if task_kind and rec_tk and str(rec_tk).lower() != task_kind.lower():
                continue
            rec_sf = doc.get("style_filter")
            if rec_sf and norm_style and str(rec_sf).strip().lower().replace("-", "_").replace(" ", "_") != norm_style:
                continue

            entries_out: list[dict[str, Any]] = []
            comp_stale = False
            comp_stale_reasons: list[str] = []
            for ent in (doc.get("entries") or []):
                if not isinstance(ent, Mapping):
                    continue
                e_cond = ent.get("conditions") if isinstance(ent.get("conditions"), Mapping) else {}
                e_dev = e_cond.get("device") if isinstance(e_cond.get("device"), str) and e_cond["device"].strip() else None
                e_mon = _extract_measured_on(ent, conditions=e_cond, fallback_name=e_dev)
                if e_dev is None and e_mon is not None:
                    e_dev = e_mon.get("name")
                e_stale, e_reasons = _check_conditions_staleness(
                    e_cond, host_device=eff_device, host_comfyui_commit=eff_commit
                )
                if e_stale:
                    comp_stale = True
                    for r in e_reasons:
                        if r not in comp_stale_reasons:
                            comp_stale_reasons.append(r)
                ent_summary = {
                    "model": ent.get("model"),
                    "family": str(ent["family"]).strip() if isinstance(ent.get("family"), str) and ent["family"].strip() else None,
                    "settings_used": ent.get("settings_used"),
                    "single_seed_pass_rate": _num_or_none(ent.get("single_seed_pass_rate")),
                    "single_seed_pass_ci95": _ci95_pair(ent.get("single_seed_pass_ci95")),
                    "within_seeds_pass_rate": _num_or_none(ent.get("within_seeds_pass_rate")),
                    "worst_style_pass_rate": _num_or_none(ent.get("worst_style_pass_rate")),
                    "mean_quality_score": _num_or_none(ent.get("mean_quality_score")),
                    "quality_ci95": _ci95_pair(ent.get("quality_ci95")),
                    "mean_gpu_seconds_per_image": _num_or_none(ent.get("mean_gpu_seconds_per_image")),
                    "measured_on": e_mon,
                    "measured_on_device": e_dev,
                    "conditions": dict(e_cond),
                    "possibly_stale": e_stale,
                    "stale_reasons": e_reasons,
                }
                entries_out.append(ent_summary)
                m_id = ent.get("model")
                if isinstance(m_id, str) and m_id.strip() and m_id not in by_model:
                    by_model[m_id] = {
                        "source_schema": MODEL_COMPARISON_SCHEMA,
                        "record_path": _display_rel_path(p, base_home, code_root),
                        "target": m_id,
                        "family": ent_summary["family"],
                        "target_kind": "profile",
                        "confidence": doc.get("confidence") or "preliminary",
                        "promoted": doc.get("winner") == m_id if doc.get("winner") else None,
                        "recommended_id": None,
                        "recommended_model": m_id,
                        "recommended_settings": ent.get("settings_used"),
                        "single_seed_pass_rate": ent_summary["single_seed_pass_rate"],
                        "single_seed_pass_ci95": ent_summary["single_seed_pass_ci95"],
                        "within_seeds_pass_rate": ent_summary["within_seeds_pass_rate"],
                        "worst_style_pass_rate": ent_summary["worst_style_pass_rate"],
                        "mean_quality_score": ent_summary["mean_quality_score"],
                        "quality_ci95": ent_summary["quality_ci95"],
                        "mean_gpu_seconds_per_image": ent_summary["mean_gpu_seconds_per_image"],
                        "measured_on": e_mon,
                        "measured_on_device": e_dev,
                        "n_cells": None,
                        "n_cases": None,
                        "n_styles": None,
                        "style_match": None,
                        "conditions": dict(e_cond),
                        "possibly_stale": e_stale,
                        "stale_reasons": e_reasons,
                        "updated": doc.get("updated") or doc.get("date"),
                    }

            entries_out.sort(key=_measured_rank_key)
            winner = doc.get("winner") if isinstance(doc.get("winner"), str) and doc["winner"].strip() else None
            is_tie = winner is None
            comp_row: dict[str, Any] = {
                "slug": p.stem,
                "record_path": _display_rel_path(p, base_home, code_root),
                "models": list(doc.get("models") or [e.get("model") for e in entries_out if e.get("model")]),
                "style_filter": rec_sf,
                "task_kind": rec_tk,
                "confidence": doc.get("confidence") or "preliminary",
                "winner": winner,
                "statistical_tie": is_tie,
                "possibly_stale": comp_stale,
                "stale_reasons": comp_stale_reasons,
                "entries": entries_out,
                "pairwise": doc.get("pairwise") if isinstance(doc.get("pairwise"), Mapping) else {},
                "updated": doc.get("updated") or doc.get("date"),
            }
            if is_tie:
                comp_row["tie_note"] = "Statistical tie (winner is null); choose by speed, VRAM, and licence facts."
            comparisons.append(comp_row)

    # Fallback task sweep measurements (`workflows/artpipe/character2d/tasks.json` + runtime `tasks_2d.json`)
    try:
        import model_tasks
        tasks_doc = model_tasks.load_tasks(root=code_root, home=base_home)
        target_task = artpipe_task or ("hand_repair" if task_kind in ("edit", "repair") else "base_image")
        tdoc = (tasks_doc.get("tasks") or {}).get(target_task) or {}
        for row in (tdoc.get("models") or []):
            if not isinstance(row, Mapping) or not row.get("id") or not int(row.get("tested") or 0):
                continue
            mid = str(row["id"])
            if mid in by_model:
                continue
            pr = _num_or_none(row.get("pass_rate"))
            r_dev = row.get("device") if isinstance(row.get("device"), str) and row["device"].strip() else None
            r_mon = _extract_measured_on(row, fallback_name=r_dev)
            if r_dev is None and r_mon is not None:
                r_dev = r_mon.get("name")
            r_cond = {"task": target_task, "device": r_dev, "note": row.get("notes") or row.get("note")}
            r_stale, r_reasons = _check_conditions_staleness(r_cond, host_device=eff_device, host_comfyui_commit=eff_commit)
            by_model[mid] = {
                "source_schema": model_tasks.SCHEMA,
                "record_path": model_tasks.CHECKED_IN,
                "target": mid,
                "family": str(row["family"]).strip() if isinstance(row.get("family"), str) else None,
                "target_kind": "profile",
                "confidence": "preliminary" if row.get("preliminary", True) else "validated",
                "promoted": None,
                "recommended_id": None,
                "recommended_model": mid,
                "recommended_settings": row.get("settings"),
                "single_seed_pass_rate": pr,
                "single_seed_pass_ci95": None,
                "within_seeds_pass_rate": None,
                "worst_style_pass_rate": None,
                "mean_quality_score": _num_or_none(row.get("review_pass_rate")),
                "quality_ci95": None,
                "mean_gpu_seconds_per_image": _num_or_none(row.get("gpu_seconds")),
                "measured_on": r_mon,
                "measured_on_device": r_dev,
                "n_cells": row.get("tested"),
                "n_cases": row.get("cases_tested") or row.get("tested"),
                "n_styles": None,
                "style_match": None,
                "conditions": r_cond,
                "possibly_stale": r_stale,
                "stale_reasons": r_reasons,
                "updated": tasks_doc.get("updated"),
            }
    except Exception:
        pass

    by_family: dict[str, dict[str, Any]] = {}
    for mid, ev in by_model.items():
        fam = ev.get("family")
        if not isinstance(fam, str) or not fam:
            continue
        cur = by_family.get(fam)
        if cur is None or _measured_rank_key(ev) < _measured_rank_key(cur):
            by_family[fam] = {**ev, "best_model": mid}

    return {
        "host_device": eff_device,
        "host_comfyui_commit": eff_commit,
        "by_model": by_model,
        "by_family": by_family,
        "comparisons": comparisons,
    }


def _load_civitai_defaults(code_root: Path) -> dict[str, Any]:
    from model_profiles import load_civitai_defaults
    return load_civitai_defaults(code_root)


def _prompt_style_facts(name: str, family: str | None, defaults_doc: Mapping[str, Any]) -> dict[str, Any]:
    import model_profiles as profiles

    by_m = defaults_doc.get("by_artpipe_model") or {}
    fam_key = by_m.get(name) or (by_m.get(family) if family else None)
    fam_doc = ((defaults_doc.get("families") or {}).get(fam_key) or {}) if fam_key else {}
    cand = fam_doc.get("candidate_defaults") or {}
    guide = profiles.PROMPT_FACTS.get(name) or (profiles.PROMPT_FACTS.get(family) if family else None)
    return {
        "dominant_style": cand.get("dominant_prompt_style") or (
            "tags" if family in ("sdxl", "anime") and name in ("animagine", "illustrious-xl-v11", "noobai-xl-v11", "anime") else (
                "sentences" if family in ("klein", "qwenedit", "zimage") else None
            )
        ),
        "negative_used_share": cand.get("negative_prompt_used_share"),
        "recommended_sampler": (
            f"{cand['top_sampler']}:{cand['top_scheduler']}"
            if cand.get("top_sampler") and cand.get("top_scheduler")
            else None
        ),
        "steps_median": cand.get("steps_median"),
        "cfg_median": cand.get("cfg_median"),
        "guide": guide,
    }


def _older_model_fit_reasons(
    family: str | None,
    *,
    step_kind: str,
    vram_mib: int | None,
    host_vram_mib: int | None,
    max_eligible_vram_mib: int | None,
    matching_local_loras: Sequence[str],
    matching_remote_loras: int,
) -> list[str]:
    reasons: list[str] = []
    if (
        vram_mib is not None
        and max_eligible_vram_mib is not None
        and vram_mib + 1500 <= max_eligible_vram_mib
    ):
        host_note = (
            f"; fits host {host_vram_mib} MiB GPU without offload"
            if (host_vram_mib is not None and vram_mib <= host_vram_mib)
            else ""
        )
        reasons.append(
            f"lower_vram: requires ~{vram_mib} MiB vs up to ~{max_eligible_vram_mib} MiB on larger eligible families{host_note}"
        )
    if family == "sdxl":
        reasons.append("conditioning_coverage: native ControlNet (pose, depth, canny), IP-Adapter reference, regional boxes/masks, and dedicated inpaint/outpaint")
        if step_kind == "pose":
            reasons.append("only_supported_pose_family: ControlNet skeleton/depth/canny pose requires SDXL")
    elif family == "anime":
        reasons.append("regional_and_repair_support: supports negative prompts, box regions, and masked repair")
    if matching_local_loras:
        reasons.append(f"local_style_loras: {len(matching_local_loras)} installed compatible LoRA(s) ({', '.join(matching_local_loras[:3])})")
    elif matching_remote_loras > 0:
        reasons.append(f"civitai_style_loras: {matching_remote_loras} matching public LoRA candidate(s) available for this family")
    return reasons


def _classify_commercial_right(license_str: str | None, commercial_flag: bool | None = None, raw_right: str | None = None) -> str:
    if isinstance(raw_right, str) and raw_right in RIGHTS_ORDER:
        if raw_right == "yes" and commercial_flag is False:
            return "no"
        return raw_right
    low = (license_str or "").strip().lower()
    if commercial_flag is False or any(
        tok in low for tok in ("non-commercial", "noncommercial", "-nc", "local_eval_only", "cc-by-nc", "research-only")
    ):
        return "no"
    if commercial_flag is True:
        if any(tok in low for tok in ("openrail", "fair ai", "faipl", "cc-by-sa")):
            return "conditional"
        return "yes"
    if any(tok in low for tok in ("apache-2.0", "apache 2.0", "mit", "cc0", "bsd-3-clause", "public domain", "cc-by-4.0")):
        return "yes"
    if any(tok in low for tok in ("openrail", "fair ai", "faipl", "cc-by-sa", "conditional")):
        return "conditional"
    return "unknown"


def _read_png_metadata_and_ihdr(path: Path) -> tuple[tuple[int, int, bool] | None, dict[str, str]]:
    """Pure-stdlib PNG IHDR + tEXt/zTXt/iTXt reader (skips IDAT payload bytes without decoding pixels)."""
    meta: dict[str, str] = {}
    ihdr: tuple[int, int, bool] | None = None
    try:
        with path.open("rb") as fh:
            if fh.read(8) != b"\x89PNG\r\n\x1a\n":
                return None, meta
            while True:
                hdr = fh.read(8)
                if len(hdr) < 8:
                    break
                length, ctype = struct.unpack(">I4s", hdr)
                if length > 32 * 1024 * 1024:
                    break
                if ctype == b"IDAT":
                    fh.seek(length + 4, os.SEEK_CUR)
                    continue
                data = fh.read(length)
                fh.seek(4, os.SEEK_CUR)  # CRC
                if len(data) != length:
                    break
                if ctype == b"IHDR" and length >= 10:
                    w, h, _bd, color_type = struct.unpack(">IIBB", data[:10])
                    ihdr = (int(w), int(h), color_type in (4, 6))
                elif ctype == b"tEXt":
                    k, sep, v = data.partition(b"\x00")
                    if sep:
                        meta[k.decode("latin-1", errors="replace")] = v.decode("utf-8", errors="replace")
                elif ctype == b"zTXt":
                    k, sep, rest = data.partition(b"\x00")
                    if sep and rest[:1] == b"\x00":
                        try:
                            meta[k.decode("latin-1", errors="replace")] = zlib.decompress(rest[1:]).decode("utf-8", errors="replace")
                        except zlib.error:
                            pass
                elif ctype == b"iTXt":
                    k, sep, rest = data.partition(b"\x00")
                    if sep and len(rest) >= 2:
                        comp_flag = rest[0]
                        after_flags = rest[2:]
                        _lang, s1, rem1 = after_flags.partition(b"\x00")
                        _tkey, s2, payload = rem1.partition(b"\x00") if s1 else (b"", b"", b"")
                        if s2:
                            try:
                                raw_txt = zlib.decompress(payload) if comp_flag == 1 else payload
                                meta[k.decode("latin-1", errors="replace")] = raw_txt.decode("utf-8", errors="replace")
                            except zlib.error:
                                pass
                elif ctype == b"IEND":
                    break
    except OSError:
        pass
    return ihdr, meta


def _infer_text_style_and_subject(text: str) -> tuple[str | None, str | None]:
    low = text.lower()
    style: str | None = None
    if any(k in low for k in ("pixel art", "pixel_art", "16-bit", "8-bit", "pixelated")):
        style = "pixel_art"
    elif any(k in low for k in ("lineart", "line art", "monochrome", "ink sketch", "pen and ink")):
        style = "line_art"
    elif any(k in low for k in ("chibi", "super deformed")):
        style = "chibi"
    elif any(k in low for k in ("flat vector", "vector art", "flat color", "svg")):
        style = "flat_vector"
    elif any(k in low for k in ("3d", "blender", "octane", "unreal engine", "toon 3d")):
        style = "toon_3d"
    elif any(k in low for k in ("watercolor", "oil painting", "impasto", "gouache", "painterly", "brushstroke")):
        style = "painterly"
    elif any(k in low for k in ("photoreal", "raw photo", "dslr", "35mm", "photograph")):
        style = "photoreal"
    elif any(k in low for k in ("anime", "cel shad", "1girl", "1boy", "manga")):
        style = "cel_anime"
    elif any(k in low for k in ("semi-real", "semi_real", "digital painting", "concept art")):
        style = "semi_real"

    subject: str | None = None
    if re.search(r"\b(?:1girl|1boy|2girls|woman|man|warrior|knight|character|portrait|girl|boy)\b", low):
        subject = "character"
    elif re.search(r"\b(?:potion|sword|chest|lantern|chair|mug|bottle|weapon|prop|icon|item|single object)\b", low):
        subject = "object"
    elif "no humans" in low or re.search(r"\b(?:landscape|scenery|interior|forest|castle|cityscape|environment|room|backdrop)\b", low):
        subject = "scene"
    return style, subject


def _cheap_pixel_hints(path: Path, ihdr: tuple[int, int, bool] | None) -> dict[str, Any]:
    """Fast CPU-only numeric image statistics (`<=256x256` subsample; never invokes GPU or VLM)."""
    width, height, has_alpha = ihdr if ihdr is not None else (None, None, False)
    try:
        from PIL import Image
        import numpy as np

        with Image.open(path) as im:
            width, height = im.size
            rgba = im.convert("RGBA")
            scale = min(1.0, 256.0 / max(1, max(width, height)))
            if scale < 1.0:
                sub = rgba.resize((max(8, int(round(width * scale))), max(8, int(round(height * scale)))), Image.Resampling.NEAREST)
            else:
                sub = rgba
            arr = np.asarray(sub, dtype=np.uint8)
        alpha = arr[:, :, 3]
        rgb = arr[:, :, :3].astype(np.int16)
        transparent_share = float((alpha < 128).mean())
        opaque_mask = alpha >= 128
        opaque_rgb = rgb[opaque_mask] if int(opaque_mask.sum()) >= 16 else rgb.reshape(-1, 3)

        quant5 = ((opaque_rgb[:, 0] >> 3) << 10) | ((opaque_rgb[:, 1] >> 3) << 5) | (opaque_rgb[:, 2] >> 3)
        u5 = int(np.unique(quant5).size)

        cmax = opaque_rgb.max(axis=1).astype(np.float32)
        cmin = opaque_rgb.min(axis=1).astype(np.float32)
        sat_mean = float(np.mean((cmax - cmin) / np.maximum(1.0, cmax)))
        luma = 0.299 * opaque_rgb[:, 0] + 0.587 * opaque_rgb[:, 1] + 0.114 * opaque_rgb[:, 2]
        bimodal = float(np.mean((luma <= 48.0) | (luma >= 215.0)))

        dx = np.abs(rgb[:, 1:, :] - rgb[:, :-1, :]).max(axis=2)
        dy = np.abs(rgb[1:, :, :] - rgb[:-1, :, :]).max(axis=2)
        exact_zero = float(0.5 * ((dx == 0).mean() + (dy == 0).mean()))
        flat_step = float(0.5 * ((dx <= 3).mean() + (dy <= 3).mean()))

        if u5 <= 40 and (exact_zero >= 0.45 or max(width, height) <= 256):
            st = "pixel_art"
            st_why = f"pixel_statistics(unique_5bit_colors={u5}, exact_neighbor_repeat={exact_zero:.2f}, size={width}x{height})"
        elif sat_mean < 0.08 and bimodal >= 0.68:
            st = "line_art"
            st_why = f"pixel_statistics(saturation_mean={sat_mean:.3f}, bimodal_ink_paper={bimodal:.2f})"
        elif u5 <= 64 and flat_step >= 0.62:
            st = "flat_vector"
            st_why = f"pixel_statistics(unique_5bit_colors={u5}, flat_step_ratio={flat_step:.2f})"
        elif u5 <= 150 and flat_step >= 0.45:
            st = "cel_anime"
            st_why = f"pixel_statistics(unique_5bit_colors={u5}, flat_step_ratio={flat_step:.2f})"
        elif sat_mean >= 0.22 and flat_step < 0.45:
            st = "painterly"
            st_why = f"pixel_statistics(continuous_gradients, flat_step_ratio={flat_step:.2f}, saturation_mean={sat_mean:.2f})"
        else:
            st = "semi_real"
            st_why = f"pixel_statistics(continuous_tonal_range, unique_5bit_colors={u5}, flat_step_ratio={flat_step:.2f})"

        aspect_hw = height / max(1.0, float(width))
        if 0.05 <= transparent_share <= 0.92 and aspect_hw >= 1.18:
            subj = "character"
            subj_why = f"pixel_statistics(alpha_cutout_share={transparent_share:.2f}, portrait_aspect={width}x{height})"
        elif 0.05 <= transparent_share <= 0.92:
            subj = "object"
            subj_why = f"pixel_statistics(alpha_cutout_share={transparent_share:.2f}, compact_aspect={width}x{height})"
        elif (width / max(1.0, float(height))) >= 1.30:
            subj = "scene"
            subj_why = f"pixel_statistics(opaque_landscape_aspect={width}x{height})"
        elif aspect_hw >= 1.18:
            subj = "character"
            subj_why = f"pixel_statistics(portrait_aspect={width}x{height})"
        else:
            subj = "object"
            subj_why = f"pixel_statistics(square_aspect={width}x{height})"

        return {
            "size": [width, height],
            "has_alpha": transparent_share >= 0.01,
            "style_hint": st,
            "style_derived_from": st_why,
            "subject_hint": subj,
            "subject_derived_from": subj_why,
        }
    except Exception:
        if width and height:
            aspect_hw = height / max(1.0, float(width))
            subj = "scene" if (width / max(1.0, float(height))) >= 1.30 else ("character" if aspect_hw >= 1.18 else "object")
            st = "pixel_art" if max(width, height) <= 128 else None
            return {
                "size": [width, height],
                "has_alpha": bool(has_alpha),
                "style_hint": st,
                "style_derived_from": f"image_header(size={width}x{height})" if st else None,
                "subject_hint": subj,
                "subject_derived_from": f"image_header(aspect={width}x{height}, has_alpha={bool(has_alpha)})",
            }
        return {"size": None, "has_alpha": False, "style_hint": None, "style_derived_from": None, "subject_hint": None, "subject_derived_from": None}


def _reference_capable_families(step_kind: str, eligible_families: Sequence[str]) -> list[str]:
    import model_profiles as profiles

    if step_kind in profiles.DRAW:
        non_ref = {"zimage", "anime"}
    elif step_kind in profiles.REPAIR:
        non_ref = {"zimage", "anime"}
    else:
        non_ref = {"zimage"}
    return [f for f in eligible_families if f not in non_ref]


def derive_reference_hints(
    refs: Sequence[str | Path],
    *,
    step_kind: str,
    eligible_families: Sequence[str],
    text_style: str | None = None,
    base_home: Path,
    code_root: Path,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Derive cheap, data-only style, subject, base-family, and licence facts from `--ref IMAGE...`."""
    per_ref: list[dict[str, Any]] = []
    style_votes: list[tuple[str, str]] = []
    subject_votes: list[tuple[str, str]] = []
    family_votes: list[tuple[str, str]] = []

    for raw_ref in refs:
        cand = Path(raw_ref).expanduser()
        if not cand.is_absolute():
            for root_p in (Path.cwd(), base_home, code_root):
                if (root_p / cand).is_file():
                    cand = (root_p / cand).resolve()
                    break
        if not cand.is_file():
            raise FileNotFoundError(f"Reference image not found: {_display_rel_path(raw_ref, base_home, code_root)}")

        lic_str = "unknown"
        lic_from = "unrecorded_reference_file"
        comm_flag: bool | None = None
        sidecar_style: str | None = None
        sidecar_style_from: str | None = None
        sidecar_subj: str | None = None
        sidecar_subj_from: str | None = None
        sidecar_fam: str | None = None
        sidecar_fam_from: str | None = None

        # 1. Check nearby brief.json / image sidecar / manifest.json
        for brief_cand in (cand.parent / "brief.json", cand.parent.parent / "brief.json"):
            if brief_cand.is_file():
                try:
                    bdoc = json.loads(brief_cand.read_text(encoding="utf-8"))
                    for rrec in (bdoc.get("references") or {}).values():
                        if isinstance(rrec, Mapping) and Path(str(rrec.get("file") or "")).name == cand.name:
                            if rrec.get("licence"):
                                lic_str = str(rrec["licence"])
                                lic_from = f"character_brief:{brief_cand.name}"
                            st_n, sb_n = _infer_text_style_and_subject(str(rrec.get("note") or ""))
                            if st_n:
                                sidecar_style, sidecar_style_from = st_n, f"character_brief:{brief_cand.name}:note"
                            if sb_n:
                                sidecar_subj, sidecar_subj_from = sb_n, f"character_brief:{brief_cand.name}:note"
                            break
                except (OSError, ValueError):
                    pass

        for sc_cand in (cand.with_suffix(".json"), Path(str(cand) + ".json")):
            if sc_cand.is_file():
                try:
                    sdoc = json.loads(sc_cand.read_text(encoding="utf-8"))
                    if isinstance(sdoc, Mapping):
                        if sdoc.get("license") or sdoc.get("licence"):
                            lic_str = str(sdoc.get("license") or sdoc.get("licence"))
                            lic_from = f"sidecar:{sc_cand.name}"
                        if isinstance(sdoc.get("commercial_images"), bool):
                            comm_flag = sdoc["commercial_images"]
                        if sdoc.get("style"):
                            sidecar_style, sidecar_style_from = str(sdoc["style"]), f"sidecar:{sc_cand.name}:style"
                        if sdoc.get("subject"):
                            sidecar_subj, sidecar_subj_from = str(sdoc["subject"]), f"sidecar:{sc_cand.name}:subject"
                        if sdoc.get("family") or sdoc.get("base_model"):
                            nf, _ = normalize_base_family(str(sdoc.get("family") or sdoc.get("base_model")))
                            sidecar_fam = nf or str(sdoc.get("family") or sdoc.get("base_model"))
                            sidecar_fam_from = f"sidecar:{sc_cand.name}:family"
                except (OSError, ValueError):
                    pass

        for man_cand in (cand.parent / "manifest.json", cand.parent.parent / "manifest.json"):
            if man_cand.is_file():
                try:
                    mdoc = json.loads(man_cand.read_text(encoding="utf-8"))
                    if isinstance(mdoc, Mapping):
                        for ex in (mdoc.get("exemplars") or []):
                            if isinstance(ex, Mapping) and Path(str(ex.get("local_path") or "")).name == cand.name:
                                r_obj = ex.get("rights") if isinstance(ex.get("rights"), Mapping) else {}
                                if r_obj.get("usage_scope") == "local_eval_only" or r_obj.get("commercial_images") is False:
                                    lic_str = str(r_obj.get("explicit_license") or "local_eval_only")
                                    comm_flag = False
                                    lic_from = f"manifest:{man_cand.name}:rights"
                                if ex.get("style") and not sidecar_style:
                                    sidecar_style, sidecar_style_from = str(ex["style"]), f"manifest:{man_cand.name}:style"
                                if ex.get("base_model") and not sidecar_fam:
                                    nf, _ = normalize_base_family(str(ex["base_model"]))
                                    if nf:
                                        sidecar_fam, sidecar_fam_from = nf, f"manifest:{man_cand.name}:base_model"
                                break
                except (OSError, ValueError):
                    pass

        # 2. Embedded PNG metadata chunks
        ihdr, png_meta = _read_png_metadata_and_ihdr(cand)
        if lic_str == "unknown":
            for lk in ("License", "license", "Copyright", "copyright"):
                if png_meta.get(lk):
                    lic_str = png_meta[lk][:120]
                    lic_from = f"embedded_png_metadata:{lk}"
                    break

        emb_style = emb_style_from = None
        emb_subj = emb_subj_from = None
        emb_fam = emb_fam_from = None
        raw_params = png_meta.get("parameters") or ""
        raw_comfy_prompt = png_meta.get("prompt") or ""
        if raw_params or raw_comfy_prompt:
            fake_meta: dict[str, Any] = {}
            if raw_params:
                fake_meta["prompt"] = raw_params.splitlines()[0]
                m_mod = re.search(r"Model:\s*([^,\n]+)", raw_params)
                m_hash = re.search(r"Model hash:\s*([0-9a-fA-F]{10})", raw_params)
                if m_mod:
                    fake_meta["Model"] = m_mod.group(1).strip()
                if m_hash:
                    fake_meta["Model hash"] = m_hash.group(1).strip().upper()
            if raw_comfy_prompt:
                try:
                    cgraph = json.loads(raw_comfy_prompt)
                    if isinstance(cgraph, dict):
                        fake_meta["comfy"] = {"prompt": cgraph}
                except ValueError:
                    pass
            parsed_rec = civitai_survey.parse_image_record({"id": 0, "meta": fake_meta})
            pr_txt = str(parsed_rec.get("prompt") or raw_params)
            st_e, sb_e = _infer_text_style_and_subject(pr_txt)
            if st_e:
                emb_style, emb_style_from = st_e, "embedded_png_metadata:generation_prompt"
            if sb_e:
                emb_subj, emb_subj_from = sb_e, "embedded_png_metadata:generation_prompt"
            mod_name = parsed_rec.get("model") or fake_meta.get("Model")
            if mod_name:
                nf, _ = normalize_base_family(str(mod_name))
                if nf:
                    emb_fam, emb_fam_from = nf, f"embedded_png_metadata:model_name({mod_name})"
            if not emb_fam and fake_meta.get("Model hash"):
                h10 = fake_meta["Model hash"]
                cached_v = civitai_cache.get_cached(f"/api/v1/model-versions/by-hash/{h10}", cache_dir=cache_dir)
                if isinstance(cached_v, Mapping) and cached_v.get("baseModel"):
                    nf, _ = normalize_base_family(str(cached_v["baseModel"]))
                    if nf:
                        emb_fam, emb_fam_from = nf, f"embedded_png_metadata:model_hash({h10})->civitai_cache"

        # 3. Cheap numeric pixel statistics fallback
        px = _cheap_pixel_hints(cand, ihdr)

        chosen_style = sidecar_style or emb_style or px.get("style_hint")
        chosen_style_from = sidecar_style_from or emb_style_from or px.get("style_derived_from")
        chosen_subj = sidecar_subj or emb_subj or px.get("subject_hint")
        chosen_subj_from = sidecar_subj_from or emb_subj_from or px.get("subject_derived_from")
        chosen_fam = sidecar_fam or emb_fam
        chosen_fam_from = sidecar_fam_from or emb_fam_from

        if chosen_style and chosen_style_from:
            style_votes.append((chosen_style, chosen_style_from))
        if chosen_subj and chosen_subj_from:
            subject_votes.append((chosen_subj, chosen_subj_from))
        if chosen_fam and chosen_fam_from:
            family_votes.append((chosen_fam, chosen_fam_from))

        comm_right = _classify_commercial_right(lic_str, comm_flag)
        per_ref.append({
            "path": _display_rel_path(cand, base_home, code_root),
            "size": px.get("size"),
            "has_alpha": px.get("has_alpha"),
            "style_hint": chosen_style,
            "style_derived_from": chosen_style_from,
            "subject_hint": chosen_subj,
            "subject_derived_from": chosen_subj_from,
            "source_family_hint": chosen_fam,
            "source_family_derived_from": chosen_fam_from,
            "license": lic_str,
            "license_derived_from": lic_from,
            "commercial": comm_right,
        })

    def _pick_vote(votes: Sequence[tuple[str, str]]) -> tuple[str | None, str | None]:
        if not votes:
            return None, None
        counts = Counter(v for v, _ in votes)
        winner_val = max(counts.items(), key=lambda kv: kv[1])[0]
        sources = list(dict.fromkeys(src for v, src in votes if v == winner_val))
        return winner_val, "; ".join(sources)

    primary_style, style_src = _pick_vote(style_votes)
    subj_hint, subj_src = _pick_vote(subject_votes)
    src_fam, src_fam_src = _pick_vote(family_votes)
    ref_capable = _reference_capable_families(step_kind, eligible_families)

    return {
        "active": True,
        "style_precedence": "reference_primary_text_secondary",
        "primary_style": primary_style,
        "primary_style_derived_from": style_src,
        "secondary_text_style": text_style if (text_style and text_style.strip()) else None,
        "subject_hint": subj_hint,
        "subject_derived_from": subj_src,
        "detected_source_family": src_fam,
        "source_family_derived_from": src_fam_src,
        "reference_capable_families": ref_capable,
        "reference_capability_derived_from": f"Artpipe step {step_kind!r} graph inputs (ReferenceLatent / FluxKontext / IPAdapter support)",
        "references": per_ref,
    }


def _resolve_goal_to_model_step(goal: str, code_root: Path) -> dict[str, Any]:
    """Map a brief goal, step kind, or 2D character task name to its model-bearing step and eligible families."""
    import choice
    import contract
    import model_profiles as profiles
    import steer

    clean_goal = str(goal or "").strip()
    task_alias_map = {
        "base_image": ("character", "base_image"),
        "hand_repair": ("edit", "hand_repair"),
        "crop_repair": ("edit", "crop_repair"),
        "turn_step": ("edit", "turn_step"),
        "expression": ("edit", "expression"),
    }
    artpipe_task: str | None = None
    if clean_goal in task_alias_map:
        step_kind, artpipe_task = task_alias_map[clean_goal]
        chain = [step_kind]
        fixed: dict[str, Any] = {}
    elif clean_goal in steer.FLOWS:
        first, fixed, follow = steer.FLOWS[clean_goal]
        chain = [first] + [k for k, _, _ in follow]
        step_kind = next((k for k in chain if k in profiles.FAMILIES), first)
    elif clean_goal in contract.FIELDS:
        chain = [clean_goal]
        fixed = {}
        step_kind = clean_goal
    else:
        raise steer.unknown_goal(clean_goal)

    if step_kind in profiles.DRAW:
        task_kind = "image"
        artpipe_task = artpipe_task or ("base_image" if step_kind in ("character", "portrait") else None)
    elif step_kind == "edit":
        task_kind = "edit"
        artpipe_task = artpipe_task or "crop_repair"
    elif step_kind in profiles.REPAIR:
        task_kind = "repair"
    elif step_kind == "pose":
        task_kind = "pose"
    else:
        task_kind = step_kind

    base_families = list(profiles.FAMILIES.get(step_kind, ()))
    if fixed.get("engine") and fixed["engine"] in base_families:
        default_family = fixed["engine"]
    elif clean_goal == "identity" or step_kind in choice.KINDS:
        default_family = None
    else:
        default_family = base_families[0] if base_families else None
    return {
        "goal": clean_goal,
        "chain": chain,
        "target_step": step_kind,
        "task_kind": task_kind,
        "artpipe_task": artpipe_task if artpipe_task in task_alias_map else None,
        "fixed": fixed,
        "base_families": base_families,
        "default_family": default_family,
    }


@contextlib.contextmanager
def _override_runtime_home(profiles_mod: Any, target_home: Path):
    prev = profiles_mod.runtime_home
    if Path(prev).resolve() == target_home:
        yield
        return
    profiles_mod.runtime_home = target_home
    try:
        yield
    finally:
        profiles_mod.runtime_home = prev


def _build_chain_license(
    base_id: str,
    base_license: str | None,
    base_comm_flag: bool | None,
    base_raw_right: str | None,
    *,
    lora_links: Sequence[Mapping[str, Any]],
    ref_links: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute commercial rights across the whole chain (base model + LoRAs + reference images)."""
    links: list[dict[str, Any]] = [
        {
            "role": "base",
            "id": base_id,
            "license": base_license or "unknown",
            "commercial": _classify_commercial_right(base_license, base_comm_flag, base_raw_right),
        },
        *[dict(x) for x in lora_links],
        *[dict(x) for x in ref_links],
    ]
    overall = min((lnk["commercial"] for lnk in links), key=RIGHTS_ORDER.index, default="unknown")
    blockers = [
        f"{lnk['role']}:{lnk['id']} ({lnk['license']} -> commercial={lnk['commercial']})"
        for lnk in links
        if lnk["commercial"] in ("no", "unknown")
    ]
    return {
        "commercial_status": overall,
        "commercial_ok": overall == "yes",
        "links": links,
        "blockers": blockers,
    }


def shortlist_models(
    goal: str,
    *,
    style: str | None = None,
    family: str | None = None,
    model: str | None = None,
    model_type: str | None = None,
    refs: Sequence[str | Path] | None = None,
    commercial_only: bool = False,
    limit: int = 6,
    inspect_headers: bool = False,
    cache_dir: str | Path | None = None,
    home: str | Path | None = None,
    root: str | Path | None = None,
    host_vram_mib: int | None = None,
    host_device: str | None = None,
    allow_network: bool = True,
    sfw_only: bool | None = None,
) -> dict[str, Any]:
    """Step 1 caller UX (`./art models --for GOAL`): data-only shortlist with host-relative facts and reference steering."""
    import model_profiles as profiles
    import model_registry
    import paths as art_paths

    base_home = Path(home).resolve() if home is not None else model_fetch._home().resolve()
    code_root = Path(root).resolve() if root is not None else Path(art_paths.code_root).resolve()
    limit = max(1, min(30, int(limit)))

    goal_info = _resolve_goal_to_model_step(goal, code_root)
    step_kind = goal_info["target_step"]
    task_kind = goal_info["task_kind"]

    host_env = _current_host_environment(code_root, base_home)
    eff_host_device = host_env["device"] if host_device is None else host_device
    eff_host_vram_mib = host_env["vram_mib"] if host_vram_mib is None else host_vram_mib
    eff_configured_device = (
        model_fetch.format_device_record(
            {"name": eff_host_device or "configured_host_gpu", "vram_mib": eff_host_vram_mib},
            fallback_name=eff_host_device or "configured_host_gpu",
        )
        if (host_device is not None or host_vram_mib is not None)
        else host_env["configured_device"]
    )
    eff_selection_status = (
        "configured"
        if (host_device is not None or host_vram_mib is not None)
        else host_env["selection_status"]
    )
    host_commit = host_env["comfyui_commit"]

    try:
        free_disk_bytes = shutil.disk_usage(base_home).free
    except OSError:
        free_disk_bytes = 0
    free_disk_mib = int(free_disk_bytes // MIB)
    usable_free_disk_mib = max(0, int((free_disk_bytes - model_fetch.DEFAULT_RESERVE_BYTES) // MIB))

    policy = model_fetch.load_setup_policy(base_home)
    dl_policy = model_fetch._normalize_downloads_answer(policy.get("downloads"))
    raw_cap_gb = policy.get("model_storage_gb")
    storage_cap_gb = (
        float(raw_cap_gb)
        if type(raw_cap_gb) in (int, float) and math.isfinite(float(raw_cap_gb)) and float(raw_cap_gb) >= 0
        else None
    )
    used_models_bytes = model_fetch.count_models_bytes(base_home)
    used_models_mib = int(math.ceil(used_models_bytes / MIB))
    remaining_cap_mib = (
        max(0, int((storage_cap_gb * model_fetch.GIB - used_models_bytes) // MIB))
        if storage_cap_gb is not None
        else None
    )
    policy_comm = policy.get("commercial_use")
    effective_commercial = bool(
        commercial_only or policy_comm is True or (isinstance(policy_comm, str) and policy_comm.strip().lower() == "yes")
    )

    # First-pass reference steering (if --ref IMAGE... was given, reference hints drive style; text --style is secondary)
    prelim_families = list(goal_info["base_families"])
    ref_steering: dict[str, Any] | None = None
    if refs:
        ref_steering = derive_reference_hints(
            refs,
            step_kind=step_kind,
            eligible_families=prelim_families,
            text_style=style,
            base_home=base_home,
            code_root=code_root,
            cache_dir=cache_dir,
        )
    primary_style = (ref_steering.get("primary_style") if ref_steering else None) or (style.strip() if isinstance(style, str) and style.strip() else None)
    secondary_style = (
        style.strip()
        if (ref_steering and ref_steering.get("primary_style") and isinstance(style, str) and style.strip() and style.strip().lower() != str(ref_steering["primary_style"]).lower())
        else None
    )

    evidence = load_tuning_evidence(
        base_home,
        root=code_root,
        style=primary_style,
        task_kind=task_kind if task_kind in ("image", "edit") else None,
        artpipe_task=goal_info["artpipe_task"],
        host_device=eff_host_device,
        host_comfyui_commit=host_commit,
    )
    defaults_doc = _load_civitai_defaults(code_root)

    # Open family set: step's built-in families + any open family in tuned records for this task_kind.
    eligible_families: list[str] = list(goal_info["base_families"])
    for open_fam, fev in evidence["by_family"].items():
        ev_tk = (fev.get("conditions") or {}).get("task_kind")
        if open_fam not in eligible_families and (ev_tk is None or str(ev_tk).lower() == task_kind.lower()):
            eligible_families.append(open_fam)
    if ref_steering is not None:
        ref_steering["reference_capable_families"] = _reference_capable_families(step_kind, eligible_families)

    ref_capable_set = set(ref_steering["reference_capable_families"]) if ref_steering else set(eligible_families)
    ref_license_links = [
        {
            "role": "reference",
            "id": Path(str(r["path"])).name,
            "license": r["license"],
            "commercial": r["commercial"],
        }
        for r in (ref_steering.get("references") or [])
    ] if ref_steering else []

    requested_family = family.strip().lower() if isinstance(family, str) and family.strip() else None
    family_warnings: list[str] = []
    if eff_selection_status == "unconfigured_multi_gpu":
        det_labels = [
            f"{idx}:{d['name']} ({d['vram_mib']} MiB)"
            for idx, d in enumerate(host_env.get("detected_devices") or [])
            if isinstance(d, Mapping) and d.get("type") != "cpu"
        ]
        family_warnings.append(
            f"unconfigured_multi_gpu: multiple GPUs detected ({', '.join(det_labels)}) without gpu_device in data/artpipe/setup.json; "
            "set gpu_device explicitly instead of auto-choosing."
        )
    elif eff_selection_status in ("configured_device_missing", "ambiguous_configured_device"):
        family_warnings.append(
            f"{eff_selection_status}: configured gpu_device={host_env.get('configured_selector')!r} did not resolve uniquely among detected devices."
        )
    if requested_family and eligible_families and requested_family not in eligible_families:
        family_warnings.append(
            f"Family {requested_family!r} cannot run step {step_kind!r} (supported families: {', '.join(eligible_families)})."
        )
    if effective_commercial and any(lnk["commercial"] == "no" for lnk in ref_license_links):
        bad_refs = [lnk["id"] for lnk in ref_license_links if lnk["commercial"] == "no"]
        family_warnings.append(
            f"non_commercial_reference: supplied --ref {bad_refs} forbids commercial output across the whole chain."
        )

    active_families = (
        [requested_family]
        if (requested_family and (not eligible_families or requested_family in eligible_families))
        else list(eligible_families)
    )

    max_eligible_vram_mib = max(
        (model_fetch.BASE_VRAM_MIB[f] for f in eligible_families if f in model_fetch.BASE_VRAM_MIB),
        default=None,
    )

    reg = model_registry.Registry()
    lock_rows = model_registry.load_locks(code_root / "workflows/artpipe")
    fetched = model_fetch.fetched_records(base_home)

    primary_tokens = [tok for tok in re.findall(r"[a-z0-9]+", (primary_style or "").lower()) if len(tok) >= 2]
    secondary_tokens = [tok for tok in re.findall(r"[a-z0-9]+", (secondary_style or "").lower()) if len(tok) >= 2]
    all_style_tokens = list(dict.fromkeys([*primary_tokens, *secondary_tokens]))

    def _matches_style_text(blob: str) -> bool:
        if not all_style_tokens:
            return True
        low_b = blob.lower()
        return any(tok in low_b for tok in all_style_tokens)

    local_loras_by_fam: dict[str, list[str]] = defaultdict(list)
    local_lora_links_by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fid, frec in sorted(fetched.items()):
        if frec.get("type") == "lora" and frec.get("base_model"):
            blob = " ".join([
                fid,
                str(frec.get("title") or ""),
                " ".join(str(t) for t in (frec.get("trigger_words") or [])),
                str(frec.get("use") or ""),
            ])
            if _matches_style_text(blob):
                bfam = str(frec["base_model"])
                local_loras_by_fam[bfam].append(fid)
                l_obj = frec.get("license") if isinstance(frec.get("license"), Mapping) else {}
                l_name = str(l_obj.get("name") or "unknown")
                perms = l_obj.get("civitai_permissions") if isinstance(l_obj.get("civitai_permissions"), Mapping) else {}
                rcu = perms.get("allowCommercialUse")
                l_comm_bool = ("Image" in rcu) if isinstance(rcu, list) else None
                local_lora_links_by_fam[bfam].append({
                    "role": "lora",
                    "id": fid,
                    "license": l_name,
                    "commercial": _classify_commercial_right(l_name, l_comm_bool),
                })

    profile_facts_cache: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

    def _get_profile_facts(prof_name: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        if prof_name in profile_facts_cache:
            return profile_facts_cache[prof_name]
        try:
            pmeta = profiles.metadata(prof_name)
        except ValueError:
            return None
        with _override_runtime_home(profiles, base_home):
            pfacts = profiles.facts(prof_name, pmeta, lock_rows)
        profile_facts_cache[prof_name] = (pmeta, pfacts)
        return pmeta, pfacts

    def _lora_links_from_evidence(ev: Mapping[str, Any] | None) -> list[dict[str, Any]]:
        if not isinstance(ev, Mapping):
            return []
        stack = (ev.get("conditions") or {}).get("lora_stack")
        if not isinstance(stack, list):
            return []
        out_links: list[dict[str, Any]] = []
        for item in stack:
            if not isinstance(item, Mapping) or not item.get("file"):
                continue
            lf = str(item["file"])
            fhit = fetched.get(lf) or next(
                (r for r in fetched.values() if r.get("slot_file") == lf or r.get("path") == lf or Path(str(r.get("path") or "")).name == Path(lf).name),
                None,
            )
            if fhit:
                lo = fhit.get("license") if isinstance(fhit.get("license"), Mapping) else {}
                ln = str(lo.get("name") or "unknown")
                perms = lo.get("civitai_permissions") if isinstance(lo.get("civitai_permissions"), Mapping) else {}
                rcu = perms.get("allowCommercialUse")
                cbool = ("Image" in rcu) if isinstance(rcu, list) else None
                out_links.append({"role": "lora", "id": fhit.get("id") or lf, "license": ln, "commercial": _classify_commercial_right(ln, cbool)})
            else:
                out_links.append({"role": "lora", "id": lf, "license": "unknown", "commercial": "unknown"})
        return out_links

    def _build_profile_entry(prof_name: str) -> dict[str, Any] | None:
        pair = _get_profile_facts(prof_name)
        if pair is None:
            return None
        pmeta, pfacts = pair
        pfam = pmeta.get("family")
        default_cost = next((c for c in (pfacts.get("costs") or []) if c.get("method") == "default"), None)
        vram_est = (
            (pmeta.get("budget") or {}).get("min_vram_mib")
            or (default_cost.get("vram_mib") if isinstance(default_cost, Mapping) else None)
            or model_fetch.BASE_VRAM_MIB.get(pfam or "")
        )
        try:
            usage = reg.usage(prof_name)
        except Exception:
            usage = {"license": pmeta.get("license", "unknown"), "commercial_use": "unknown", "commercial_outputs": "unknown"}
        lic_str = usage.get("license") or pmeta.get("license") or "unknown"
        comm_out = usage.get("commercial_outputs")
        comm_use = usage.get("commercial_use")
        comm_ok = (comm_out == "yes" or (comm_out in (None, "unknown") and comm_use == "yes"))
        if pfam == "anime" or "non-commercial" in lic_str.lower():
            comm_ok = False

        missing_mib = int(pfacts.get("missing_mib") or 0)
        installed = bool(pfacts.get("installed"))
        fits_host = _compute_vram_fit(
            vram_est,
            configured_device=eff_configured_device,
            host_vram_mib=eff_host_vram_mib,
        )
        fits_disk = True if installed else (missing_mib <= usable_free_disk_mib)
        fits_cap = True if installed else ((missing_mib <= remaining_cap_mib) if remaining_cap_mib is not None else None)
        ev = evidence["by_model"].get(prof_name)
        supports_ref = (pfam in ref_capable_set) if ref_steering else True
        vram_mon = dict(model_fetch.BASELINE_MEASURED_ON) if vram_est is not None else None
        ev_mon = ev.get("measured_on") if isinstance(ev, Mapping) else None

        chain_lic = _build_chain_license(
            prof_name,
            lic_str,
            comm_ok,
            comm_out if comm_out in RIGHTS_ORDER else None,
            lora_links=_lora_links_from_evidence(ev),
            ref_links=ref_license_links,
        )

        entry_warnings: list[str] = []
        if ev and ev.get("possibly_stale"):
            entry_warnings.append("stale_tuning_record: " + "; ".join(ev["stale_reasons"]))
        if fits_host is False:
            if eff_configured_device and eff_configured_device.get("type") == "cpu":
                entry_warnings.append(f"cpu_only_device: requires ~{vram_est} MiB GPU VRAM; CPU execution requires offload=cpu")
            else:
                entry_warnings.append(f"vram_exceeds_host: requires ~{vram_est} MiB > host {eff_host_vram_mib} MiB without offload")
        if not installed and not fits_disk:
            entry_warnings.append(f"insufficient_free_disk: needs {missing_mib} MiB > {usable_free_disk_mib} MiB usable")
        if not installed and fits_cap is False:
            entry_warnings.append(f"exceeds_setup_storage_cap: needs {missing_mib} MiB > {remaining_cap_mib} MiB remaining cap")
        if ref_steering and not supports_ref:
            entry_warnings.append(f"cannot_consume_reference_images: family {pfam!r} accepts text prompts only on step {step_kind!r}")
        if effective_commercial and chain_lic["commercial_status"] in ("no", "unknown"):
            entry_warnings.append("license_chain_restricted: " + "; ".join(chain_lic["blockers"]))

        return {
            "id": prof_name,
            "kind": "profile",
            "type": "checkpoint" if "checkpoint" in (pmeta.get("files") or {}) else "denoiser",
            "family": pfam,
            "precision": pmeta.get("precision") or {},
            "installed": installed,
            "weights_mib": pfacts.get("weights_mib"),
            "missing_mib": missing_mib,
            "vram_mib": vram_est,
            "vram_measured_on": vram_mon,
            "fits_configured_device": fits_host,
            "fits_host_vram": fits_host,
            "fits_free_disk": fits_disk,
            "fits_storage_cap": fits_cap,
            "supports_reference_input": supports_ref,
            "license": lic_str,
            "commercial_images": comm_ok,
            "commercial_outputs": comm_out,
            "license_chain": chain_lic,
            "prompt_style": _prompt_style_facts(prof_name, pfam, defaults_doc),
            "measured": ev,
            "measured_gpu_seconds": ev.get("mean_gpu_seconds_per_image") if ev else None,
            "measured_on": ev_mon or vram_mon,
            "measured_on_device": ev.get("measured_on_device") if ev else None,
            "expected_seconds_on_host": _expected_seconds_on_host(ev, eff_host_device, eff_configured_device),
            "older_model_fit_reasons": _older_model_fit_reasons(
                pfam,
                step_kind=step_kind,
                vram_mib=int(vram_est) if isinstance(vram_est, (int, float)) else None,
                host_vram_mib=eff_host_vram_mib,
                max_eligible_vram_mib=max_eligible_vram_mib,
                matching_local_loras=local_loras_by_fam.get(pfam or "", ()),
                matching_remote_loras=0,
            ),
            "warnings": entry_warnings,
        }

    def _build_fetched_entry(fid: str, frec: Mapping[str, Any]) -> dict[str, Any]:
        pfam = frec.get("base_model")
        ftype = frec.get("type") or "lora"
        w_mib = int(frec.get("weights_mib") or 0)
        v_mib = frec.get("vram_mib")
        is_present = (base_home / str(frec.get("path") or "")).is_file()
        lic_obj = frec.get("license") if isinstance(frec.get("license"), Mapping) else {}
        lic_name = str(lic_obj.get("name") or "unknown")
        perms = lic_obj.get("civitai_permissions") if isinstance(lic_obj.get("civitai_permissions"), Mapping) else {}
        raw_cu = perms.get("allowCommercialUse")
        if isinstance(raw_cu, list):
            comm_ok: bool | None = "Image" in raw_cu
        elif isinstance(raw_cu, str):
            comm_ok = "image" in raw_cu.lower()
        else:
            comm_ok = True if any(k in lic_name.lower() for k in ("apache", "mit", "cc0", "cc-by-4", "openrail", "fair-ai")) else None
        if pfam == "anime" or "non-commercial" in lic_name.lower() or "-nc" in lic_name.lower():
            comm_ok = False
        fits_host = _compute_vram_fit(
            v_mib,
            configured_device=eff_configured_device,
            host_vram_mib=eff_host_vram_mib,
        )
        ev = evidence["by_model"].get(fid)
        supports_ref = (pfam in ref_capable_set) if ref_steering else True
        vram_mon = (
            host_info.device_class(dict(frec["measured_on"]))
            if isinstance(frec.get("measured_on"), Mapping)
            else (dict(model_fetch.BASELINE_MEASURED_ON) if v_mib is not None else None)
        )
        ev_mon = ev.get("measured_on") if isinstance(ev, Mapping) else None

        if ftype == "lora" and pfam in profiles.BASE:
            base_usage = reg.usage(pfam)
            chain_lic = _build_chain_license(
                pfam,
                base_usage.get("license"),
                base_usage.get("commercial_outputs") == "yes",
                base_usage.get("commercial_outputs"),
                lora_links=[{"role": "lora", "id": fid, "license": lic_name, "commercial": _classify_commercial_right(lic_name, comm_ok)}],
                ref_links=ref_license_links,
            )
        else:
            chain_lic = _build_chain_license(
                fid,
                lic_name,
                comm_ok,
                None,
                lora_links=_lora_links_from_evidence(ev),
                ref_links=ref_license_links,
            )

        warns: list[str] = []
        if ev and ev.get("possibly_stale"):
            warns.append("stale_tuning_record: " + "; ".join(ev["stale_reasons"]))
        if fits_host is False:
            warns.append(f"vram_exceeds_host: ~{v_mib} MiB > host {eff_host_vram_mib} MiB")
        if ref_steering and not supports_ref:
            warns.append(f"cannot_consume_reference_images: family {pfam!r} accepts text prompts only on step {step_kind!r}")
        if effective_commercial and chain_lic["commercial_status"] in ("no", "unknown"):
            warns.append("license_chain_restricted: " + "; ".join(chain_lic["blockers"]))
        return {
            "id": fid,
            "kind": "fetched",
            "type": ftype,
            "family": pfam,
            "installed": is_present,
            "weights_mib": w_mib,
            "missing_mib": 0 if is_present else w_mib,
            "vram_mib": v_mib,
            "vram_measured_on": vram_mon,
            "fits_configured_device": fits_host,
            "fits_host_vram": fits_host,
            "fits_free_disk": True if is_present else (w_mib <= usable_free_disk_mib),
            "fits_storage_cap": True if is_present else ((w_mib <= remaining_cap_mib) if remaining_cap_mib is not None else None),
            "supports_reference_input": supports_ref,
            "license": lic_name,
            "commercial_images": bool(comm_ok),
            "license_chain": chain_lic,
            "trigger_words": list(frec.get("trigger_words") or [])[:5],
            "source_url": frec.get("source_url"),
            "prompt_style": _prompt_style_facts(fid, pfam, defaults_doc),
            "measured": ev,
            "measured_gpu_seconds": ev.get("mean_gpu_seconds_per_image") if ev else None,
            "measured_on": ev_mon or vram_mon,
            "measured_on_device": ev.get("measured_on_device") if ev else None,
            "expected_seconds_on_host": _expected_seconds_on_host(ev, eff_host_device, eff_configured_device),
            "warnings": warns,
        }

    import model_records
    shipped_names = sorted(model_records.profile_names(local=False), key=lambda name: name + ".json")
    local_names = sorted(model_records.profile_names(base_home), key=lambda name: name + ".json")
    all_profile_names = list(dict.fromkeys([*profiles.BASE, *shipped_names, *local_names]))

    local_candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    want_type = model_type.strip().lower() if isinstance(model_type, str) and model_type.strip() else None

    for pname in all_profile_names:
        entry = _build_profile_entry(pname)
        if entry is None:
            continue
        if entry["family"] not in active_families:
            continue
        if want_type and want_type == "lora":
            continue
        if want_type and want_type not in (entry["type"], "checkpoint", "denoiser"):
            continue
        if effective_commercial and not entry["commercial_images"]:
            continue
        seen_ids.add(pname)
        local_candidates.append(entry)

    for fid, frec in sorted(fetched.items()):
        if fid in seen_ids:
            continue
        pfam = frec.get("base_model")
        ftype = str(frec.get("type") or "").lower()
        if pfam not in active_families:
            continue
        if want_type and ftype != want_type:
            continue
        if not want_type and ftype == "lora" and all_style_tokens:
            blob = " ".join([fid, str(frec.get("title") or ""), " ".join(str(t) for t in (frec.get("trigger_words") or []))])
            if not _matches_style_text(blob):
                continue
        fentry = _build_fetched_entry(fid, frec)
        if effective_commercial and not fentry["commercial_images"]:
            continue
        seen_ids.add(fid)
        local_candidates.append(fentry)

    # Include any open-family tuned_profile/1 records in active_families
    for mid, ev in sorted(evidence["by_model"].items()):
        if mid in seen_ids:
            continue
        efam = ev.get("family")
        if efam not in active_families:
            continue
        tkind = str(ev.get("target_kind") or "profile").lower()
        if want_type and want_type == "lora" and tkind != "lora":
            continue
        seen_ids.add(mid)
        est_v = model_fetch.BASE_VRAM_MIB.get(efam or "")
        fits_h = _compute_vram_fit(
            est_v,
            configured_device=eff_configured_device,
            host_vram_mib=eff_host_vram_mib,
        )
        vram_mon = dict(model_fetch.BASELINE_MEASURED_ON) if est_v is not None else None
        supports_ref = (efam in ref_capable_set) if ref_steering else True
        chain_lic = _build_chain_license(
            mid, "unknown", None, None, lora_links=_lora_links_from_evidence(ev), ref_links=ref_license_links
        )
        local_candidates.append({
            "id": mid,
            "kind": "tuned_record",
            "type": tkind,
            "family": efam,
            "installed": False,
            "weights_mib": None,
            "missing_mib": None,
            "vram_mib": est_v,
            "vram_measured_on": vram_mon,
            "fits_configured_device": fits_h,
            "fits_host_vram": fits_h,
            "fits_free_disk": None,
            "fits_storage_cap": None,
            "supports_reference_input": supports_ref,
            "license": "unknown",
            "commercial_images": None,
            "license_chain": chain_lic,
            "prompt_style": _prompt_style_facts(mid, efam, defaults_doc),
            "measured": ev,
            "measured_gpu_seconds": ev.get("mean_gpu_seconds_per_image"),
            "measured_on": ev.get("measured_on") or vram_mon,
            "measured_on_device": ev.get("measured_on_device"),
            "expected_seconds_on_host": _expected_seconds_on_host(ev, eff_host_device, eff_configured_device),
            "warnings": (["stale_tuning_record: " + "; ".join(ev["stale_reasons"])] if ev.get("possibly_stale") else []),
        })

    ref_detected_fam = ref_steering.get("detected_source_family") if ref_steering else None

    # Rank local candidates across families strictly by measured bench results, never by Civitai popularity!
    def _local_sort_key(c: Mapping[str, Any]) -> tuple[Any, ...]:
        ev = c.get("measured")
        has_ev = 0 if isinstance(ev, Mapping) else 1
        ref_ok = 0 if c.get("supports_reference_input") is not False else 1
        fits_ok = 0 if c.get("fits_host_vram") is not False else 1
        ref_fam_bonus = 0 if (ref_detected_fam and c.get("family") == ref_detected_fam) else 1
        is_inst = 0 if c.get("installed") else 1
        is_default_fam = 0 if c.get("family") == goal_info["default_family"] else 1
        return (has_ev, *_measured_rank_key(ev), ref_ok, fits_ok, is_inst, ref_fam_bonus, is_default_fam, str(c.get("id") or ""))

    local_candidates.sort(key=_local_sort_key)

    family_order = sorted(
        active_families,
        key=lambda f: (
            0 if f in evidence["by_family"] else 1,
            *_measured_rank_key(evidence["by_family"].get(f)),
            0 if (not ref_steering or f in ref_capable_set) else 1,
            0 if (ref_detected_fam and f == ref_detected_fam) else 1,
            0 if f == goal_info["default_family"] else 1,
            eligible_families.index(f) if f in eligible_families else 99,
        ),
    )

    # Remote Civitai download candidates: primary style (reference-derived when --ref given) first, secondary text style second!
    download_by_family: dict[str, list[dict[str, Any]]] = {}
    search_queries = [q.replace("_", " ") for q in (primary_style, secondary_style) if q] or [""]
    remote_types = [want_type] if want_type else (["lora", "checkpoint"] if search_queries[0] else ["checkpoint"])
    if dl_policy != "no":
        for fam in family_order:
            if fam not in FAMILY_TO_CIVITAI_BASES:
                continue
            fam_rows: list[dict[str, Any]] = []
            seen_refs: set[str] = set()
            for q_idx, sq in enumerate(search_queries):
                if q_idx > 0 and len(fam_rows) >= limit:
                    break
                for rtype in remote_types:
                    try:
                        s_res = search_models(
                            sq,
                            model_type=rtype,
                            base=fam,
                            sort="Highest Rated",
                            commercial_only=effective_commercial,
                            max_vram_mib=None,
                            limit=max(limit * 2, 8),
                            inspect_headers=inspect_headers,
                            cache_dir=cache_dir,
                            home=base_home,
                            allow_network=allow_network,
                            sfw_only=sfw_only,
                        )
                        raw_models = s_res.get("models") or []
                    except Exception:
                        raw_models = []
                    for row in raw_models:
                        ref = row.get("ref")
                        if not ref or ref in seen_refs:
                            continue
                        seen_refs.add(ref)
                        wmib = row.get("weights_mib")
                        vmib = row.get("vram_mib")
                        fits_h = _compute_vram_fit(
                            vmib,
                            configured_device=eff_configured_device,
                            host_vram_mib=eff_host_vram_mib,
                        )
                        fits_disk = (int(wmib) <= usable_free_disk_mib) if isinstance(wmib, int) else None
                        fits_cap = (
                            (int(wmib) <= remaining_cap_mib)
                            if (isinstance(wmib, int) and remaining_cap_mib is not None)
                            else None
                        )
                        r_warns = [w for w in (row.get("warnings") or []) if not w.startswith(("vram_exceeds_host:", "cpu_only_device:"))]
                        if fits_h is False:
                            if eff_configured_device and eff_configured_device.get("type") == "cpu":
                                r_warns.append(f"cpu_only_device: estimated {vmib} MiB GPU VRAM requires offload=cpu")
                            else:
                                r_warns.append(f"vram_exceeds_host: estimated {vmib} MiB exceeds host {eff_host_vram_mib} MiB GPU without offload")
                        if fits_disk is False:
                            r_warns.append(f"insufficient_free_disk: {wmib} MiB > {usable_free_disk_mib} MiB usable")
                        if fits_cap is False:
                            r_warns.append(f"exceeds_setup_storage_cap: {wmib} MiB > {remaining_cap_mib} MiB remaining cap")
                        r_lic = row.get("explicit_license") or ("civitai_commercial_image" if row.get("commercial_images") else "civitai_non_commercial")
                        if row.get("type") == "lora" and fam in profiles.BASE:
                            bu = reg.usage(fam)
                            r_chain = _build_chain_license(
                                fam, bu.get("license"), bu.get("commercial_outputs") == "yes", bu.get("commercial_outputs"),
                                lora_links=[{"role": "lora", "id": ref, "license": r_lic, "commercial": _classify_commercial_right(r_lic, row.get("commercial_images"))}],
                                ref_links=ref_license_links,
                            )
                        else:
                            r_chain = _build_chain_license(ref, r_lic, row.get("commercial_images"), None, lora_links=(), ref_links=ref_license_links)
                        enriched = {
                            **row,
                            "measured_on": row.get("measured_on") or (dict(model_fetch.BASELINE_MEASURED_ON) if vmib is not None else None),
                            "fits_configured_device": fits_h,
                            "fits_host_vram": fits_h,
                            "fits_free_disk": fits_disk,
                            "fits_storage_cap": fits_cap,
                            "matched_query_tier": "primary_reference" if (ref_steering and q_idx == 0) else ("secondary_text" if q_idx > 0 else "text"),
                            "prompt_style": _prompt_style_facts(row.get("name") or "", fam, defaults_doc)["dominant_style"],
                            "license_chain": r_chain,
                            "warnings": r_warns,
                        }
                        fam_rows.append(enriched)
            fam_rows.sort(key=lambda r: (0 if r.get("matched_query_tier") != "secondary_text" else 1, *_within_family_community_rank_key(r)))
            if fam_rows:
                download_by_family[fam] = fam_rows[:limit]

    for cand in local_candidates:
        cfam = cand.get("family")
        remote_lora_cnt = sum(1 for r in download_by_family.get(cfam or "", ()) if r.get("type") == "lora")
        if remote_lora_cnt > 0 and "older_model_fit_reasons" in cand:
            cand["older_model_fit_reasons"] = _older_model_fit_reasons(
                cfam,
                step_kind=step_kind,
                vram_mib=cand.get("vram_mib"),
                host_vram_mib=eff_host_vram_mib,
                max_eligible_vram_mib=max_eligible_vram_mib,
                matching_local_loras=local_loras_by_fam.get(cfam or "", ()),
                matching_remote_loras=remote_lora_cnt,
            )

    families_summary = []
    for fam in family_order:
        fev = evidence["by_family"].get(fam)
        fam_base_vram = model_fetch.BASE_VRAM_MIB.get(fam)
        families_summary.append({
            "family": fam,
            "supports_reference_input": (fam in ref_capable_set) if ref_steering else True,
            "measured_best_model": fev.get("best_model") if fev else None,
            "single_seed_pass_ci95": fev.get("single_seed_pass_ci95") if fev else None,
            "single_seed_pass_rate": fev.get("single_seed_pass_rate") if fev else None,
            "worst_style_pass_rate": fev.get("worst_style_pass_rate") if fev else None,
            "measured_gpu_seconds": fev.get("mean_gpu_seconds_per_image") if fev else None,
            "measured_on": (fev.get("measured_on") if fev and fev.get("measured_on") else (dict(model_fetch.BASELINE_MEASURED_ON) if fam_base_vram is not None else None)),
            "measured_on_device": fev.get("measured_on_device") if fev else None,
            "expected_seconds_on_host": _expected_seconds_on_host(fev, eff_host_device, eff_configured_device),
            "confidence": fev.get("confidence") if fev else None,
            "possibly_stale": fev.get("possibly_stale") if fev else None,
            "prompt_style": _prompt_style_facts(fam, fam, defaults_doc),
            "older_model_fit_reasons": _older_model_fit_reasons(
                fam,
                step_kind=step_kind,
                vram_mib=model_fetch.BASE_VRAM_MIB.get(fam),
                host_vram_mib=eff_host_vram_mib,
                max_eligible_vram_mib=max_eligible_vram_mib,
                matching_local_loras=local_loras_by_fam.get(fam, ()),
                matching_remote_loras=sum(1 for r in download_by_family.get(fam, ()) if r.get("type") == "lora"),
            ),
        })

    # Enrich comparisons with speed, host-relative VRAM, device, and licence facts when winner is null (statistical tie).
    cand_lookup = {c["id"]: c for c in local_candidates}
    comparisons_out: list[dict[str, Any]] = []
    for comp in evidence["comparisons"]:
        if active_families and not any(
            (e.get("family") in active_families) or (e.get("model") in cand_lookup)
            for e in comp.get("entries", ())
        ):
            continue
        c_copy = dict(comp)
        if c_copy.get("statistical_tie"):
            tie_facts = []
            for ent in c_copy.get("entries", ()):
                mid = str(ent.get("model") or "")
                efam = ent.get("family")
                cinfo = cand_lookup.get(mid) or (_build_profile_entry(mid) if mid else None) or {}
                vm = cinfo.get("vram_mib") or model_fetch.BASE_VRAM_MIB.get(str(efam or ""))
                tie_fit = (
                    cinfo["fits_host_vram"]
                    if "fits_host_vram" in cinfo
                    else _compute_vram_fit(vm, configured_device=eff_configured_device, host_vram_mib=eff_host_vram_mib)
                )
                tie_facts.append({
                    "model": mid,
                    "family": efam or cinfo.get("family"),
                    "mean_gpu_seconds_per_image": ent.get("mean_gpu_seconds_per_image"),
                    "measured_on": ent.get("measured_on") or (dict(model_fetch.BASELINE_MEASURED_ON) if vm is not None else None),
                    "measured_on_device": ent.get("measured_on_device"),
                    "expected_seconds_on_host": _expected_seconds_on_host(ent, eff_host_device, eff_configured_device),
                    "vram_mib": vm,
                    "vram_measured_on": dict(model_fetch.BASELINE_MEASURED_ON) if vm is not None else None,
                    "fits_configured_device": tie_fit,
                    "fits_host_vram": tie_fit,
                    "license": cinfo.get("license") or "unknown",
                    "commercial_images": cinfo.get("commercial_images"),
                })
            c_copy["tie_break_facts"] = tie_facts
        comparisons_out.append(c_copy)

    # S2: Named model handling — ALWAYS honoured; warnings & alternatives ONLY when it cannot perform the task!
    honoured_model: dict[str, Any] | None = None
    if isinstance(model, str) and model.strip():
        req_m = model.strip()
        named_entry = next((c for c in local_candidates if c["id"] == req_m), None)
        if named_entry is None:
            named_entry = _build_profile_entry(req_m)
        if named_entry is None and req_m in fetched:
            named_entry = _build_fetched_entry(req_m, fetched[req_m])
        if named_entry is None and req_m in evidence["by_model"]:
            ev_m = evidence["by_model"][req_m]
            vm_m = model_fetch.BASE_VRAM_MIB.get(str(ev_m.get("family") or ""))
            fit_m = _compute_vram_fit(vm_m, configured_device=eff_configured_device, host_vram_mib=eff_host_vram_mib)
            vmon_m = dict(model_fetch.BASELINE_MEASURED_ON) if vm_m is not None else None
            named_entry = {
                "id": req_m,
                "kind": "tuned_record",
                "type": ev_m.get("target_kind") or "profile",
                "family": ev_m.get("family"),
                "installed": False,
                "vram_mib": vm_m,
                "vram_measured_on": vmon_m,
                "fits_configured_device": fit_m,
                "fits_host_vram": fit_m,
                "fits_free_disk": True,
                "fits_storage_cap": True,
                "supports_reference_input": (ev_m.get("family") in ref_capable_set) if ref_steering else True,
                "license": "unknown",
                "commercial_images": None,
                "license_chain": _build_chain_license(req_m, "unknown", None, None, lora_links=_lora_links_from_evidence(ev_m), ref_links=ref_license_links),
                "measured": ev_m,
                "measured_gpu_seconds": ev_m.get("mean_gpu_seconds_per_image"),
                "measured_on": ev_m.get("measured_on") or vmon_m,
                "measured_on_device": ev_m.get("measured_on_device"),
                "expected_seconds_on_host": _expected_seconds_on_host(ev_m, eff_host_device, eff_configured_device),
                "warnings": [],
            }
        if named_entry is None and (
            req_m.lower().startswith(("civitai:", "https://civitai.com/", "http://civitai.com/", "sha256:"))
            or req_m.isdigit()
        ):
            pr_m = priors(req_m, inspect_header=inspect_headers, sample_limit=25, cache_dir=cache_dir, home=base_home, allow_network=allow_network)
            comp_m = pr_m["compatibility"]["value"]
            lic_m = pr_m["license_and_scans"]["value"]
            wmib = comp_m.get("weights_mib")
            vmib = comp_m.get("vram_mib")
            fit_c = _compute_vram_fit(vmib, configured_device=eff_configured_device, host_vram_mib=eff_host_vram_mib)
            vmon_c = comp_m.get("measured_on") or (dict(model_fetch.BASELINE_MEASURED_ON) if vmib is not None else None)
            nfam_c = comp_m.get("artpipe_family") or comp_m.get("detected_base")
            l_str = lic_m.get("explicit_license") or ("civitai_commercial_image" if lic_m.get("commercial_images") else "civitai_non_commercial")
            named_entry = {
                "id": req_m,
                "kind": "civitai_ref",
                "type": pr_m["identity"].get("type"),
                "family": nfam_c,
                "installed": False,
                "weights_mib": wmib,
                "missing_mib": wmib,
                "vram_mib": vmib,
                "vram_measured_on": vmon_c,
                "fits_configured_device": fit_c,
                "fits_host_vram": fit_c,
                "fits_free_disk": (int(wmib) <= usable_free_disk_mib) if isinstance(wmib, int) else None,
                "fits_storage_cap": ((int(wmib) <= remaining_cap_mib) if (isinstance(wmib, int) and remaining_cap_mib is not None) else None),
                "supports_reference_input": (nfam_c in ref_capable_set) if ref_steering else True,
                "license": l_str,
                "commercial_images": lic_m.get("commercial_images"),
                "license_chain": _build_chain_license(req_m, l_str, lic_m.get("commercial_images"), None, lora_links=(), ref_links=ref_license_links),
                "trigger_words": pr_m["trigger_words"]["value"][:5],
                "recommended_weight": pr_m["recommended_lora_weight"]["value"],
                "measured": None,
                "measured_gpu_seconds": None,
                "measured_on": vmon_c,
                "measured_on_device": None,
                "expected_seconds_on_host": None,
                "warnings": [*comp_m.get("warnings", ()), *lic_m.get("warnings", ())],
            }

        blocking_reasons: list[str] = []
        if named_entry is None:
            blocking_reasons.append(f"Unknown model {req_m!r}; not found in installed profiles, fetched weights, or Civitai reference format.")
            can_do = False
        else:
            nfam = named_entry.get("family")
            if eligible_families and nfam not in eligible_families:
                blocking_reasons.append(
                    f"Model {req_m!r} uses family {nfam!r}, which cannot execute step {step_kind!r} (supported families: {', '.join(eligible_families)})."
                )
            if ref_steering and named_entry.get("supports_reference_input") is False:
                blocking_reasons.append(
                    f"Model {req_m!r} (family {nfam!r}) cannot consume supplied --ref images on step {step_kind!r}."
                )
            if named_entry.get("fits_host_vram") is False:
                blocking_reasons.append(
                    f"Model {req_m!r} requires ~{named_entry.get('vram_mib')} MiB VRAM, exceeding host {eff_host_vram_mib} MiB without offload."
                )
            if not named_entry.get("installed") and named_entry.get("fits_free_disk") is False:
                blocking_reasons.append(
                    f"Model {req_m!r} needs {named_entry.get('missing_mib')} MiB download, exceeding {usable_free_disk_mib} MiB usable free disk."
                )
            if not named_entry.get("installed") and named_entry.get("fits_storage_cap") is False:
                blocking_reasons.append(
                    f"Model {req_m!r} needs {named_entry.get('missing_mib')} MiB download, exceeding {remaining_cap_mib} MiB setup.json storage cap."
                )
            if effective_commercial and (named_entry.get("commercial_images") is False or (named_entry.get("license_chain") or {}).get("commercial_status") == "no"):
                blocking_reasons.append(
                    f"Model/chain for {req_m!r} does not permit commercial generated images: {(named_entry.get('license_chain') or {}).get('blockers')}"
                )
            for w in (named_entry.get("warnings") or []):
                if any(k in w for k in ("pickle_only", "login_required_for_download", "unsupported_base")):
                    blocking_reasons.append(w)
            can_do = not blocking_reasons

        honoured_model = {
            "requested": req_m,
            "honoured": True,
            "can_perform_task": can_do,
            "candidate": named_entry,
            "warnings": blocking_reasons if not can_do else list((named_entry or {}).get("warnings") or []),
            "alternatives": (
                [c for c in local_candidates if c["id"] != req_m and c.get("fits_host_vram") is not False and c.get("supports_reference_input") is not False][:3]
                if not can_do
                else []
            ),
        }
        if named_entry is not None:
            local_candidates = [named_entry, *[c for c in local_candidates if c["id"] != named_entry["id"]]]

    # Practical-limit facts: VRAM needed per model, smaller quantized variants, offload modes, and lower resolutions when nothing fits!
    fitting_local = [
        c for c in local_candidates
        if c.get("fits_host_vram") is True
        and c.get("fits_free_disk") is not False
        and c.get("fits_storage_cap") is not False
        and (not effective_commercial or (c.get("license_chain") or {}).get("commercial_status") not in ("no",))
    ]
    any_fits_host: bool | None = (
        True if fitting_local else (False if (eff_host_vram_mib is not None or any(c.get("fits_free_disk") is False or c.get("fits_storage_cap") is False for c in local_candidates)) else None)
    )

    vram_needed_rows: list[dict[str, Any]] = []
    offload_options: list[dict[str, Any]] = []
    smaller_quantized: list[dict[str, Any]] = []
    for pname in all_profile_names:
        pair = _get_profile_facts(pname)
        if pair is None:
            continue
        pmeta, pfacts = pair
        pfam = pmeta.get("family")
        if pfam not in active_families:
            continue
        costs = [c for c in (pfacts.get("costs") or []) if isinstance(c, Mapping)]
        def_c = next((c for c in costs if c.get("method") == "default"), None)
        def_v = (pmeta.get("budget") or {}).get("min_vram_mib") or (def_c.get("vram_mib") if def_c else None) or model_fetch.BASE_VRAM_MIB.get(pfam or "")
        def_fit = _compute_vram_fit(def_v, configured_device=eff_configured_device, host_vram_mib=eff_host_vram_mib)
        non_cpu_offloads = [c for c in costs if c.get("method") not in ("default", "cpu") and isinstance(c.get("vram_mib"), (int, float))]
        min_off = min(non_cpu_offloads, key=lambda c: c["vram_mib"], default=None)
        min_off_fit = (
            _compute_vram_fit(min_off["vram_mib"], configured_device=eff_configured_device, host_vram_mib=eff_host_vram_mib)
            if min_off
            else None
        )
        vram_needed_rows.append({
            "model": pname,
            "family": pfam,
            "default_vram_mib": def_v,
            "measured_on": dict(model_fetch.BASELINE_MEASURED_ON) if def_v is not None else None,
            "fits_configured_device": def_fit,
            "fits_host_vram": def_fit,
            "min_offload_vram_mib": int(min_off["vram_mib"]) if min_off else None,
            "min_offload_method": min_off.get("method") if min_off else None,
            "fits_host_with_offload": min_off_fit,
        })
        prec = pmeta.get("precision") or {}
        is_quant = pname != pfam and any(
            any(q in str(v).lower() for q in ("fp4", "nvfp4", "q4", "q8", "int8", "fp8", "gguf"))
            for v in prec.values()
        )
        if is_quant:
            smaller_quantized.append({
                "model": pname,
                "family": pfam,
                "precision": prec,
                "weights_mib": pfacts.get("weights_mib"),
                "vram_mib": def_v,
                "measured_on": dict(model_fetch.BASELINE_MEASURED_ON) if def_v is not None else None,
                "fits_configured_device": def_fit,
                "fits_host_vram": def_fit,
                "installed": bool(pfacts.get("installed")),
            })
        if pname in profiles.BASE and non_cpu_offloads:
            for oc in sorted(non_cpu_offloads, key=lambda c: c["vram_mib"])[:3]:
                oc_fit = _compute_vram_fit(oc["vram_mib"], configured_device=eff_configured_device, host_vram_mib=eff_host_vram_mib)
                offload_options.append({
                    "model": pname,
                    "method": oc.get("method"),
                    "vram_mib": int(oc["vram_mib"]),
                    "measured_on": dict(model_fetch.BASELINE_MEASURED_ON),
                    "fits_configured_device": oc_fit,
                    "fits_host_vram": oc_fit,
                    "estimated_slowdown": oc.get("slowdown"),
                })

    smaller_quantized.sort(key=lambda r: (r["vram_mib"] if isinstance(r.get("vram_mib"), (int, float)) else 999999, r["model"]))
    when_nothing_fits: dict[str, Any] | None = None
    if any_fits_host is not True:
        when_nothing_fits = {
            "reason": (
                "host_vram_unknown_or_no_gpu_detected"
                if eff_host_vram_mib is None
                else f"no_default_candidate_fits_host_limits(host_vram_mib={eff_host_vram_mib}, usable_free_disk_mib={usable_free_disk_mib}, remaining_storage_cap_mib={remaining_cap_mib})"
            ),
            "vram_needed_by_model": vram_needed_rows[:8],
            "smaller_quantized_variants": smaller_quantized[:6],
            "offload_options": offload_options[:6],
            "lower_resolution_options": [
                {
                    "size": [768, 768],
                    "megapixels": 0.59,
                    "note": "Cuts activation memory ~44% vs 1024x1024; supported on klein/zimage, may soften small faces on 1MP-trained SDXL.",
                },
                {
                    "size": [512, 512],
                    "megapixels": 0.26,
                    "note": "Cuts activation memory ~75% vs 1024x1024; suitable for icons, props, or pixelize pre-renders.",
                },
            ],
        }

    compare_ids = [c["id"] for c in local_candidates if c.get("type") != "lora"][:3]
    compare_cmd = (
        f"./art tune --compare {' '.join(compare_ids)}"
        + (f" --style {primary_style}" if primary_style else "")
        + " --plan-only"
        if len(compare_ids) >= 2
        else None
    )

    return {
        "ok": True,
        "schema": SHORTLIST_SCHEMA,
        "goal": goal_info["goal"],
        "steps": goal_info["chain"],
        "target_step": step_kind,
        "task_kind": task_kind,
        "filters": {
            "style": style,
            "effective_primary_style": primary_style,
            "secondary_text_style": secondary_style,
            "family": requested_family,
            "model": model,
            "type": want_type,
            "refs": [_display_rel_path(r, base_home, code_root) for r in refs] if refs else [],
            "commercial_only": effective_commercial,
        },
        "host": {
            "device": eff_host_device,
            "configured_device": eff_configured_device,
            "selection_status": eff_selection_status,
            "devices": host_env["devices"],
            "detected_devices": host_env["detected_devices"],
            "host_vram_mib": eff_host_vram_mib,
            "host_free_vram_mib": host_env["free_vram_mib"],
            "ram_mib": host_env["ram_mib"],
            "comfyui_commit": host_commit,
            "host_fingerprint": host_env["host_fingerprint"],
            "free_disk_mib": free_disk_mib,
            "usable_free_disk_mib": usable_free_disk_mib,
            "downloads_policy": dl_policy,
            "model_storage_gb": storage_cap_gb,
            "used_models_mib": used_models_mib,
            "remaining_storage_cap_mib": remaining_cap_mib,
        },
        "reference_steering": ref_steering,
        "practical_limits": {
            "any_candidate_fits_host": any_fits_host,
            "fitting_local_count": len(fitting_local),
            "vram_needed_by_model": vram_needed_rows[:8],
            "smaller_quantized_variants": smaller_quantized[:6],
            "when_nothing_fits": when_nothing_fits,
        },
        "honoured_model": honoured_model,
        "families": families_summary,
        "installed_and_registered": local_candidates[: max(limit, 8)],
        "download_candidates_by_family": download_by_family,
        "comparisons": comparisons_out,
        "warnings": family_warnings,
        "next_steps": {
            "compare": compare_cmd,
            "route": f"./art route {goal_info['goal']}",
            "plan": f'./art plan \'{{"goal":"{goal_info["goal"]}","seed":17}}\' --brief',
        },
    }


def describe() -> dict[str, Any]:
    return {
        "ok": True,
        "commands": {
            "shortlist": "./art models --for GOAL [--ref IMAGE...] [--style STYLE] [--family FAMILY] [--model MODEL] [--type lora|checkpoint] [--commercial] [--offline]",
            "search": "./art models --search [QUERY] [--type lora|checkpoint|controlnet|upscaler|vae] [--base sdxl|klein|qwenedit|zimage|anime] [--tag TAG] [--commercial] [--limit N] [--inspect-headers]",
            "priors": "./art models --priors REF_OR_HASH_OR_PATH",
            "lookup": "./art models civitai:MODEL_ID[@VERSION_ID]",
            "fetch": "./art fetch civitai:MODEL_ID[@VERSION_ID] [--user-confirmed | --dev]",
        },
        "priors_targets": [
            "civitai:MODEL_ID or civitai:MODEL_ID@VERSION_ID or civitai:version/VERSION_ID",
            "64-char SHA-256 or 10-char AutoV2 hash (uses /api/v1/model-versions/by-hash/<hash>)",
            "local .safetensors path or registered Artpipe model/fetched ID",
        ],
        "facts_returned": [
            "shortlist (--for): data-only installed + Civitai download candidates ranked across families strictly by measured single_seed_pass_ci95 low bound + worst_style_pass_rate (carrying measured_on_device and expected_seconds_on_host), and within each family by recency-adjusted thumbs_up_per_month & downloads_per_month",
            "reference steering (--ref IMAGE...): cheap data-only style, subject, source-family, and reference-capability hints with derivation provenance; text --style becomes secondary",
            "practical_limits & license_chain: host-relative fits_host_vram (from ./art host, never assuming fixed hardware), whole-chain commercial check (base + LoRAs + references), and quantized/offload/lower-res facts when nothing fits",
            "community_settings on single_pass=True records weighted by max(1, reactions) (n, single_pass_n; fallback to complete_meta when single_pass_n<10; null medians when n<5)",
            "normalised ComfyUI sampler_scheduler pairs, shift, distilled flag, and target-only lora_weight",
            "community prompt_style (tags vs sentences vs hybrid, quality_tags, negative_common, examples) and co_resources",
            "trigger_words from API trainedWords cross-checked with safetensors ss_tag_frequency concept_tags",
            "header_facts via isolated python -I (local file or 2-request HTTP 206 Range read; includes has_te_weights and anonymous_download)",
            "reference_canaries (up to 5 clean single_pass records preferring has_comfy_api_graph=True and 0 extra LoRAs)",
            "compatibility (base family, Klein 4B vs 9B sub_arch, v_prediction, fits_host_vram) and license_and_scans",
        ],
        "cache": "Shared timestamped cache under data/artpipe/civitai/ (untracked). No content filter unless `--sfw`, `sfw_only=True` or the `civitai_sfw` setting asks for SFW-rated entries only.",
    }


def _cli(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="civitai", description="Public Civitai search, priors, and header inspection.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("search", help="Search public Civitai models and LoRAs")
    p_s.add_argument("query", nargs="?", default="")
    p_s.add_argument("--type", dest="model_type")
    p_s.add_argument("--base")
    p_s.add_argument("--tag")
    p_s.add_argument("--sort", default="Highest Rated")
    p_s.add_argument("--commercial", action="store_true")
    p_s.add_argument("--limit", type=int, default=8)
    p_s.add_argument("--inspect-headers", action="store_true")
    p_s.add_argument("--sfw", action="store_true", default=None, help="opt-in: SFW-rated entries only")

    p_p = sub.add_parser("priors", help="Extract tuning and caller priors for a model/version/hash/file")
    p_p.add_argument("target")
    p_p.add_argument("--version-id", type=int)
    p_p.add_argument("--no-header", action="store_true")
    p_p.add_argument("--sample-limit", type=int, default=DEFAULT_SAMPLE_LIMIT)

    p_h = sub.add_parser("header", help="Inspect local or ranged-HTTP safetensors header in python -I")
    p_h.add_argument("target")

    args = ap.parse_args(argv)
    if args.cmd == "search":
        res = search_models(
            args.query,
            model_type=args.model_type,
            base=args.base,
            tag=args.tag,
            sort=args.sort,
            commercial_only=args.commercial,
            limit=args.limit,
            inspect_headers=args.inspect_headers,
            sfw_only=args.sfw,
        )
    elif args.cmd == "priors":
        res = priors(args.target, version_id=args.version_id, inspect_header=not args.no_header, sample_limit=args.sample_limit)
    else:
        res = inspect_safetensors_header(args.target)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_cli())

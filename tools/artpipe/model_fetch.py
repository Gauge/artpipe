"""Fetch public or token-gated .safetensors weights by Hugging Face or Civitai reference.

Resolves the exact upstream revision/version, verifies free disk space, downloads into a
brand-new empty folder, inspects the .safetensors header and SHA-256 in an isolated
`python -I` subprocess (never unpickling), and records factual provenance and licence terms
in the local model registry without any licence gate.

Top-level imports stay stdlib-only so CLI parsing and offline checks need no site-packages.
"""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import paths
from startup_env import REPORTING_OFF
from reply_text import redact
import model_records
from render_lock import render_lock

MIB = 2**20
GIB = 2**30
DEFAULT_RESERVE_BYTES = 512 * MIB
USER_AGENT = "artpipe-model-fetch/1.0"
DEFAULT_SETTINGS = "data/artpipe/fetch_settings.json"
SETUP_SETTINGS = "data/artpipe/setup.json"
DOWNLOAD_LOG = "data/artpipe/downloads.jsonl"


class FetchPolicyError(PermissionError):
    """Structured refusal when user download permission or model storage budget prevents a fetch."""

    def __init__(self, message: str, *, code: str, **extra):
        super().__init__(message)
        self.code = code
        for k, v in extra.items():
            if v is not None:
                setattr(self, k, v)

SLOT_FOLDERS = {
    "checkpoint": ("checkpoint", "models/checkpoints"),
    "lora": ("lora", "comfyui/models/loras"),
    "controlnet": ("controlnet", "models/controlnet"),
    "denoiser": ("denoiser", "models/diffusion_models"),
    "encoder": ("encoder", "models/text_encoders"),
    "vae": ("vae", "models/vae"),
    "upscaler": ("upscaler", "comfyui/models/upscale_models"),
}

_VRAM = model_records.vram_baselines()
BASE_VRAM_MIB = {name: row["value"] for name, row in _VRAM.items()}

# Device class the VRAM estimates were measured on (host_info.device_class shape; no product names).
BASELINE_MEASURED_ON = _VRAM["sdxl"]["measured_on"]

KNOWN_LICENSE_URLS = {
    "apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0",
    "mit": "https://opensource.org/licenses/MIT",
    "cc0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "cc-by-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "cc-by-sa-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "cc-by-nc-4.0": "https://creativecommons.org/licenses/by-nc/4.0/",
    "cc-by-nc-sa-4.0": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "creativeml-openrail-m": "https://huggingface.co/spaces/CompVis/stable-diffusion-license",
    "openrail++": "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md",
    "creativeml open rail++-m": "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md",
    "fair-ai-public-license-1.0-sd": "https://freedevproject.org/faipl-1.0-sd/",
    "faipl-1.0-sd": "https://freedevproject.org/faipl-1.0-sd/",
    "bsd-3-clause": "https://opensource.org/licenses/BSD-3-Clause",
    "flux-non-commercial-license": "https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/blob/main/LICENSE.md",
}

# Executed exclusively inside `[sys.executable, "-I", "-S", "-B", "-c", _ISOLATED_INSPECTOR, path]`.
_ISOLATED_INSPECTOR = r'''
import hashlib
import json
import os
import stat
import struct
import sys

DTYPE_BITS = {
    "F4": 4,
    "BOOL": 8, "U8": 8, "I8": 8, "F8_E5M2": 8, "F8_E4M3": 8, "F8_E8M0": 8,
    "I16": 16, "U16": 16, "F16": 16, "BF16": 16, "I32": 32, "U32": 32, "F32": 32,
    "F64": 64, "I64": 64, "U64": 64,
}
DTYPE_LABELS = {
    "F16": "fp16", "BF16": "bf16", "F32": "fp32", "F64": "fp64",
    "F8_E4M3": "fp8", "F8_E5M2": "fp8", "I8": "int8", "U8": "int8",
}

path = sys.argv[1]
st = os.lstat(path)
if not stat.S_ISREG(st.st_mode):
    raise SystemExit("refused: not a regular file")
if not path.lower().endswith(".safetensors"):
    raise SystemExit("refused: only .safetensors files are allowed")
size = st.st_size
if size < 16:
    raise SystemExit("refused: file too small for safetensors header")

h = hashlib.sha256()
with open(path, "rb") as f:
    head8 = f.read(8)
    h.update(head8)
    (hlen,) = struct.unpack("<Q", head8)
    if hlen <= 0 or hlen > 100 * 1024 * 1024 or 8 + hlen > size:
        raise SystemExit(f"refused: invalid safetensors header length {hlen}")
    raw_header = f.read(hlen)
    if len(raw_header) != hlen:
        raise SystemExit("refused: truncated safetensors header")
    h.update(raw_header)
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except Exception as exc:
        raise SystemExit(f"refused: malformed JSON header ({exc})")
    if not isinstance(header, dict):
        raise SystemExit("refused: safetensors header must be a JSON object")
    while True:
        chunk = f.read(4 * 1024 * 1024)
        if not chunk:
            break
        h.update(chunk)

meta = header.get("__metadata__", {})
if meta is not None and not isinstance(meta, dict):
    raise SystemExit("refused: __metadata__ must be an object")
meta = {str(k): str(v)[:1000] for k, v in (meta or {}).items()}

data_limit = size - 8 - hlen
dtype_bytes = {}
spans = []
keys = []
tensor_count = 0
for k, info in header.items():
    if k == "__metadata__":
        continue
    tensor_count += 1
    if len(keys) < 400:
        keys.append(k)
    if not isinstance(info, dict):
        raise SystemExit(f"refused: tensor entry {k!r} is not an object")
    dt = info.get("dtype")
    shape = info.get("shape")
    offs = info.get("data_offsets")
    if dt not in DTYPE_BITS:
        raise SystemExit(f"refused: unsupported tensor dtype {dt!r}")
    if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
        raise SystemExit(f"refused: invalid shape on {k!r}")
    if (not isinstance(offs, list) or len(offs) != 2
            or any(type(o) is not int for o in offs)
            or offs[0] < 0 or offs[1] < offs[0] or offs[1] > data_limit):
        raise SystemExit(f"refused: invalid data_offsets on {k!r}")
    length = offs[1] - offs[0]
    bits = DTYPE_BITS[dt]
    empty = 0 in shape
    limit = (1 << (8 * struct.calcsize("P"))) - 1 if empty else length * 8
    for dim in shape:
        bits *= dim or 1
        if bits > limit:
            raise SystemExit(f"refused: invalid tensor byte count on {k!r}")
    if (0 if empty else bits) != length * 8:
        raise SystemExit(f"refused: invalid tensor byte count on {k!r}")
    spans.append(tuple(offs))
    dtype_bytes[dt] = dtype_bytes.get(dt, 0) + length

if tensor_count == 0:
    raise SystemExit("refused: safetensors contains zero tensors")

end = 0
for start, stop in sorted(spans):
    if start != end:
        raise SystemExit("refused: invalid data_offsets (gap or overlap)")
    end = stop
if end != data_limit:
    raise SystemExit("refused: invalid data_offsets (incomplete payload coverage)")

all_keys = [k for k in header if k != "__metadata__"]
key_sample = " ".join(all_keys[:300]).lower()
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

meta_blob = " ".join(f"{k}={v}" for k, v in meta.items()).lower()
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

base = None
if has_sdxl_ckpt:
    base = "sdxl"
elif has_sd15_ckpt:
    base = "sd15"
elif "klein" in meta_blob or "flux.2" in meta_blob or "flux2" in meta_blob:
    base = "klein"
elif "qwen" in meta_blob or any("img_mlp" in k or "txt_mlp" in k for k in all_keys[:200]):
    base = "qwenedit"
elif "sdxl" in meta_blob or "illustrious" in meta_blob or "noob" in meta_blob or "pony" in meta_blob or "lora_te2_" in key_sample:
    base = "sdxl"
elif "z_image" in meta_blob or "z-image" in meta_blob or "lumina" in meta_blob:
    base = "zimage"
elif any("double_blocks" in k or "single_blocks" in k or "single_transformer_blocks" in k for k in all_keys[:200]):
    base = "klein"

dominant_dt = max(dtype_bytes.items(), key=lambda kv: kv[1])[0] if dtype_bytes else "F16"
precision = DTYPE_LABELS.get(dominant_dt, dominant_dt.lower())

out = {
    "bytes": size,
    "sha256": h.hexdigest(),
    "tensors": tensor_count,
    "detected_type": mtype,
    "detected_base": base,
    "precision": precision,
    "prediction_type": "v_prediction" if has_vpred else ("epsilon" if has_sdxl_ckpt else None),
    "metadata": {
        k: meta[k] for k in sorted(meta)
        if any(w in k.lower() for w in ("model", "arch", "license", "author", "title", "trigger", "tag", "base", "version"))
    },
}
print(json.dumps(out))
'''


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow HTTP redirects while stripping Authorization across different hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        orig_host = urllib.parse.urlsplit(req.full_url).hostname
        new_host = urllib.parse.urlsplit(newurl).hostname
        if orig_host != new_host:
            new_req.headers.pop("Authorization", None)
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def _opener():
    return urllib.request.build_opener(_SafeRedirectHandler())


def _home() -> Path:
    import model_profiles as profiles
    return Path(profiles.runtime_home)


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", text.lower()).strip("-_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = "m-" + cleaned
    cleaned = re.sub(r"-{2,}", "-", cleaned)[:62].rstrip("-_")
    if cleaned == "base":
        cleaned = "m-base"
    return cleaned


def _safe_filename(name: str) -> str:
    leaf = Path(name).name
    if (not leaf.lower().endswith(".safetensors")
            or leaf in ("", ".", "..")
            or any(c in leaf for c in ("/", "\\", ":", "\0"))):
        raise ValueError(f"Technical safety check failed: expected a .safetensors filename, got {name!r}")
    return leaf


def _read_settings_doc(settings_file: str | Path | None = None, *, home: Path | None = None) -> dict:
    base = Path(home or _home()).resolve()
    chosen = settings_file or os.environ.get("ARTPIPE_FETCH_SETTINGS")
    if chosen:
        path = Path(chosen).expanduser()
        if not path.is_file():
            rel_label = path.resolve().relative_to(base).as_posix() if path.is_absolute() and path.resolve().is_relative_to(base) else path.name
            raise ValueError(f"Token settings file not found: {rel_label}")
    else:
        path = base / DEFAULT_SETTINGS
        if not path.is_file():
            return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def read_token(provider: str, settings_file: str | Path | None = None, token_path: str | None = None,
               *, home: Path | None = None) -> str:
    """Read an optional user token from a JSON settings file; never from CLI flags or logs."""
    data = _read_settings_doc(settings_file, home=home)
    if not data:
        return ""
    if token_path:
        cur = data
        for part in token_path.split("."):
            if part:
                cur = cur[part]
        return str(cur).strip()
    if isinstance(data, dict):
        for key in (provider, f"{provider}_token", "token"):
            if isinstance(data.get(key), str) and data[key].strip():
                return data[key].strip()
            if isinstance(data.get(key), dict) and isinstance(data[key].get("token"), str):
                return data[key]["token"].strip()
    return ""


def load_setup_policy(home: Path | None = None) -> dict:
    """Read user download permission and storage cap from setup_settings or data/artpipe/setup.json."""
    base = Path(home or _home()).resolve()
    try:
        import setup_settings  # built by the caller intake module when present
        try:
            loaded = setup_settings.load(base)
        except TypeError:
            loaded = setup_settings.load() if base == _home().resolve() else None
        if isinstance(loaded, dict) and loaded:
            return loaded
    except Exception:
        pass
    override = os.environ.get("ARTPIPE_SETUP_FILE")
    if override:
        cand = Path(override).expanduser().resolve()
        if not any(cand.is_relative_to(root) for root in (base, paths.code_root)):
            return {}
        path = cand
    else:
        path = paths.contained(base, SETUP_SETTINGS)
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return {}
        if isinstance(doc.get("answers"), dict):
            return {
                k: v["value"] if isinstance(v, dict) and "value" in v else v
                for k, v in doc["answers"].items()
            }
        return doc
    except (OSError, ValueError):
        return {}


def count_models_bytes(home: Path | None = None) -> int:
    """Sum stored weight bytes across models/ and comfyui/models/, deduplicating shared inodes."""
    base = Path(home or _home()).resolve()
    seen_inodes: set[tuple[int, int]] = set()
    total = 0
    for rel in ("models", "comfyui/models"):
        root_dir = base / rel
        if not root_dir.is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(root_dir):
            for fname in filenames:
                fpath = Path(dirpath) / fname
                try:
                    resolved = fpath.resolve()
                    if not resolved.is_relative_to(base):
                        continue
                    st = resolved.stat()
                except OSError:
                    continue
                if not os.path.isfile(resolved):
                    continue
                ident = (st.st_dev, st.st_ino)
                if ident not in seen_inodes:
                    seen_inodes.add(ident)
                    total += st.st_size
    return total


def _normalize_downloads_answer(raw) -> str | None:
    if raw is True:
        return "yes"
    if raw is False:
        return "no"
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in ("yes", "no", "ask_each_time"):
            return val
    return None


def check_download_policy(
    ref: str,
    *,
    home: Path,
    needed_bytes: int | None = 0,
    user_confirmed: bool = False,
    dev: bool = False,
    settings_doc: dict | None = None,
) -> dict:
    """Check permission and space. None skips the cap check for metadata lookup."""
    is_dev = bool(
        dev
        or os.environ.get("ARTPIPE_DEV_DOWNLOADS") == "1"
        or (isinstance(settings_doc, dict) and settings_doc.get("dev_downloads") is True)
    )
    used_bytes = count_models_bytes(home)
    used_gb = round(used_bytes / GIB, 3)
    if is_dev:
        return {
            "allowed": True,
            "mode": "dev",
            "current_models_bytes": used_bytes,
            "current_models_gb": used_gb,
            "model_storage_gb": None,
            "limit_bytes": None,
        }

    policy = load_setup_policy(home)
    downloads = _normalize_downloads_answer(policy.get("downloads"))
    raw_limit = policy.get("model_storage_gb")
    valid_limit = (
        type(raw_limit) in (int, float)
        and not math.isnan(float(raw_limit))
        and not math.isinf(float(raw_limit))
        and float(raw_limit) >= 0
    )

    if downloads is None:
        missing = ["downloads"]
        if not valid_limit:
            missing.append("model_storage_gb")
        raise FetchPolicyError(
            "Download permission is not configured; ask your user: run ./art setup",
            code="setup_required",
            action="ask_user",
            missing=missing,
            fix_cmd="./art setup",
            current_models_bytes=used_bytes,
            current_models_gb=used_gb,
        )

    if downloads == "no":
        raise FetchPolicyError(
            "Model downloads are disabled in data/artpipe/setup.json (downloads=no); ask your user: run ./art setup",
            code="downloads_disabled",
            action="ask_user",
            fix_cmd="./art setup",
            current_models_bytes=used_bytes,
            current_models_gb=used_gb,
        )

    if not valid_limit:
        raise FetchPolicyError(
            "Model storage limit (model_storage_gb) is not configured; ask your user: run ./art setup",
            code="setup_required",
            action="ask_user",
            missing=["model_storage_gb"],
            fix_cmd="./art setup",
            current_models_bytes=used_bytes,
            current_models_gb=used_gb,
        )

    storage_gb = float(raw_limit)
    limit_bytes = int(storage_gb * GIB)

    if downloads == "ask_each_time" and not user_confirmed:
        size_note = f", ~{round(needed_bytes / GIB, 2)} GiB" if needed_bytes else ""
        raise FetchPolicyError(
            f"Download permission is ask_each_time: ask your user to confirm downloading {ref}"
            f" ({used_gb} / {storage_gb:g} GiB used{size_note}), then re-run with --user-confirmed",
            code="confirm_download",
            action="confirm_with_user",
            confirm_flag="--user-confirmed",
            fix_cmd=f"./art fetch {ref} --user-confirmed",
            current_models_bytes=used_bytes,
            current_models_gb=used_gb,
            model_storage_gb=storage_gb,
            limit_bytes=limit_bytes,
            download_bytes=int(needed_bytes) if needed_bytes else None,
        )

    if needed_bytes is not None and used_bytes + max(1, needed_bytes) > limit_bytes:
        import setup_settings

        _, by = setup_settings.storage_limit(home)
        required = used_bytes + max(1, needed_bytes)
        minimum_cap = -(-required * 100 // GIB) / 100
        size_note = (f"The download needs {needed_bytes / GIB:.3g} GiB." if needed_bytes
                     else "The download size is unknown and the limit has no allowance left.")
        raise FetchPolicyError(
            f"{setup_settings.storage_limit_label(by)} ({storage_gb:g} GiB) blocks this download. "
            f"Installed models use {used_gb} GiB. {size_note} "
            f"Ask the owner before raising model_storage_gb to at least {minimum_cap:g}.",
            code="storage_limit_exceeded",
            action="ask_user",
            fix_cmd="./art setup",
            current_models_bytes=used_bytes,
            current_models_gb=used_gb,
            model_storage_gb=storage_gb,
            limit_bytes=limit_bytes,
            cap_set_by=by,
            download_bytes=needed_bytes or None,
            download_gib=needed_bytes / GIB if needed_bytes else None,
            additional_cap_bytes=required - limit_bytes if needed_bytes else None,
            additional_cap_gib=(required - limit_bytes) / GIB if needed_bytes else None,
        )

    return {
        "allowed": True,
        "mode": downloads,
        "current_models_bytes": used_bytes,
        "current_models_gb": used_gb,
        "model_storage_gb": storage_gb,
        "limit_bytes": limit_bytes,
    }


def _http_json(url: str, token: str = "", *, timeout: int = 45):
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with _opener().open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        exc.msg = redact(exc.msg, token)
        raise


def _http_text_head(url: str, token: str = "", *, max_bytes: int = 16384, timeout: int = 30) -> str:
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with _opener().open(req, timeout=timeout) as resp:
            return resp.read(max_bytes).decode("utf-8", errors="replace")
    except (OSError, urllib.error.URLError):
        return ""


def _strip_html(raw: str) -> str:
    if not raw:
        return ""
    text = re.sub(r"<br\s*/?>|</p>|</li>", "\n", raw, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_base(raw_base: str | None) -> str | None:
    if not raw_base:
        return None
    low = str(raw_base).lower()
    if "klein" in low or "flux.2" in low or "flux2" in low:
        return "klein"
    if "qwen" in low:
        return "qwenedit"
    if any(k in low for k in ("sdxl", "illustrious", "noob", "pony", "animagine")):
        return "sdxl"
    if "z-image" in low or "z_image" in low or "zimage" in low or "lumina" in low:
        return "zimage"
    if "anima" in low:
        return "anime"
    if "sd 1.5" in low or "sd1.5" in low or "sd15" in low:
        return "sd15"
    if "flux" in low:
        return "flux1"
    return None


def _normalize_civitai_type(raw_type: str | None) -> str | None:
    if not raw_type:
        return None
    low = raw_type.lower()
    if low == "checkpoint":
        return "checkpoint"
    if low in ("lora", "locon", "dora"):
        return "lora"
    if low == "controlnet":
        return "controlnet"
    if low == "vae":
        return "vae"
    if "upscal" in low:
        return "upscaler"
    return None


def parse_reference(ref: str) -> dict:
    """Parse a Hugging Face or Civitai reference string or URL."""
    ref = ref.strip()
    if not ref:
        raise ValueError("Empty model reference")

    # Civitai URLs
    if ref.startswith(("https://civitai.com/", "http://civitai.com/")):
        parsed = urllib.parse.urlsplit(ref)
        qs = urllib.parse.parse_qs(parsed.query)
        parts = [p for p in parsed.path.split("/") if p]
        if parts[:3] == ["api", "download", "models"] and len(parts) >= 4 and parts[3].isdigit():
            return {"provider": "civitai", "version_id": int(parts[3])}
        if parts[:1] == ["model-versions"] and len(parts) >= 2 and parts[1].isdigit():
            return {"provider": "civitai", "version_id": int(parts[1])}
        if parts[:1] == ["models"] and len(parts) >= 2 and parts[1].isdigit():
            out = {"provider": "civitai", "model_id": int(parts[1])}
            if qs.get("modelVersionId") and qs["modelVersionId"][0].isdigit():
                out["version_id"] = int(qs["modelVersionId"][0])
            return out
        raise ValueError(f"Unsupported Civitai URL format: {ref}")

    # Civitai shorthand: civitai:12345, civitai:version/67890, civitai:12345@67890
    if ref.lower().startswith("civitai:"):
        body = ref.split(":", 1)[1].strip().strip("/")
        if body.startswith(("version/", "v/", "model-versions/")):
            vid = body.split("/", 1)[1]
            if vid.isdigit():
                return {"provider": "civitai", "version_id": int(vid)}
        if body.startswith("model/"):
            body = body.split("/", 1)[1]
        if "@" in body:
            mid, vid = body.split("@", 1)
            if mid.isdigit() and vid.isdigit():
                return {"provider": "civitai", "model_id": int(mid), "version_id": int(vid)}
        if body.isdigit():
            return {"provider": "civitai", "model_id": int(body)}
        raise ValueError(f"Expected civitai:<model_id> or civitai:version/<version_id>, got {ref}")

    # Hugging Face URLs
    if ref.startswith(("https://huggingface.co/", "http://huggingface.co/")):
        parsed = urllib.parse.urlsplit(ref)
        parts = [urllib.parse.unquote(p) for p in parsed.path.split("/") if p]
        if len(parts) >= 5 and parts[2] in ("resolve", "blob"):
            return {
                "provider": "huggingface",
                "repo": f"{parts[0]}/{parts[1]}",
                "revision": parts[3],
                "filename": "/".join(parts[4:]),
            }
        if len(parts) == 2:
            return {"provider": "huggingface", "repo": f"{parts[0]}/{parts[1]}", "revision": "main", "filename": None}
        if len(parts) >= 4 and parts[2] == "tree":
            return {"provider": "huggingface", "repo": f"{parts[0]}/{parts[1]}", "revision": parts[3], "filename": None}
        raise ValueError(f"Unsupported Hugging Face URL format: {ref}")

    # Hugging Face shorthand: [hf:]ORG/REPO[@REV][/PATH/TO/FILE.safetensors]
    body = ref[3:].strip() if ref.lower().startswith("hf:") else ref
    if body.startswith(("http://", "https://")):
        raise ValueError(f"Unsupported download host (use Hugging Face or Civitai): {ref}")
    parts = [p for p in body.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Expected ORG/REPO[/FILE.safetensors] or civitai:ID, got {ref}")
    org, repo_rev = parts[0], parts[1]
    repo, _, rev = repo_rev.partition("@")
    revision = rev or "main"
    filename = "/".join(parts[2:]) if len(parts) > 2 else None
    if filename and "@" in filename and not rev:
        filename, _, rev2 = filename.rpartition("@")
        if rev2:
            revision = rev2
    return {"provider": "huggingface", "repo": f"{org}/{repo}", "revision": revision, "filename": filename}


def _asks_for(ref: str, record: dict) -> bool:
    """Whether a reference names the source of a fetched file, without asking the network."""
    asked = parse_reference(ref)
    try:
        made = parse_reference(record.get("source_url") or "")
    except ValueError:
        return False
    if asked.get("filename", "") is None:       # the repository's only weight file
        asked.pop("filename")
    if asked.get("revision") == "main":     # the record names the commit that main was then
        asked.pop("revision")
    return all(made.get(key) == value for key, value in asked.items())


def _extract_hf_license(meta: dict, repo: str, sha: str, siblings: set[str], token: str) -> dict:
    card = meta.get("cardData") or {}
    tags = meta.get("tags") or []
    tag_lic = next((t.split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")), None)
    lic_id = card.get("license") or tag_lic
    lic_name = card.get("license_name") or lic_id or "unlisted"
    lic_link = card.get("license_link")
    if lic_name == "unlisted" and any(k in f"{repo} {card.get('base_model', '')}".lower() for k in ("klein-9b", "klein_9b")):
        lic_name = "flux-non-commercial-license"
        lic_link = lic_link or KNOWN_LICENSE_URLS["flux-non-commercial-license"]
    repo_url = f"https://huggingface.co/{repo}/tree/{sha}"
    lic_url = None
    if isinstance(lic_link, str) and lic_link.strip():
        if lic_link.startswith(("http://", "https://")):
            lic_url = lic_link.strip()
        else:
            lic_url = f"https://huggingface.co/{repo}/blob/{sha}/{lic_link.lstrip('/')}"
    if not lic_url:
        for candidate in ("LICENSE", "LICENSE.md", "LICENSE.txt"):
            if candidate in siblings:
                lic_url = f"https://huggingface.co/{repo}/blob/{sha}/{candidate}"
                break
    if not lic_url and str(lic_name).lower() in KNOWN_LICENSE_URLS:
        lic_url = KNOWN_LICENSE_URLS[str(lic_name).lower()]
    if not lic_url:
        lic_url = f"{repo_url}#license"

    summary_parts = []
    for doc_file in ("LICENSE.md", "LICENSE", "LICENSE.txt", "README.md"):
        if doc_file in siblings:
            raw_url = f"https://huggingface.co/{repo}/resolve/{sha}/{urllib.parse.quote(doc_file)}"
            snippet = _http_text_head(raw_url, token=token, max_bytes=12000)
            if not snippet:
                continue
            if doc_file.startswith("LICENSE"):
                lines = [ln.strip() for ln in snippet.splitlines() if ln.strip()]
                summary_parts.append(" ".join(lines[:6])[:500])
                break
            # Look for a License heading in README.md
            m = re.search(r"(?im)^#+\s*licen[cs]e[^\n]*\n+(.{1,600})", snippet, flags=re.S)
            if m:
                block = re.split(r"(?m)^#+\s+", m.group(1))[0]
                clean = " ".join(ln.strip() for ln in block.splitlines() if ln.strip())
                if clean:
                    summary_parts.append(clean[:500])
                    break
    summary = summary_parts[0] if summary_parts else f"Published on Hugging Face ({repo}@{sha[:12]}) with license tag {lic_name!r}."
    return {"name": str(lic_name), "url": lic_url, "summary": summary}


def resolve_huggingface(parsed: dict, token: str = "") -> dict:
    repo = parsed["repo"]
    rev = urllib.parse.quote(parsed["revision"], safe="")
    api_url = f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
    meta = _http_json(api_url, token=token)
    sha = meta.get("sha")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"Hugging Face did not return an exact 40-char commit SHA for {repo}@{parsed['revision']}")
    siblings = meta.get("siblings") or []
    by_name = {s["rfilename"]: s for s in siblings if isinstance(s, dict) and isinstance(s.get("rfilename"), str)}
    filename = parsed.get("filename")
    if not filename:
        safes = [name for name in sorted(by_name) if name.lower().endswith(".safetensors")]
        if len(safes) != 1:
            raise ValueError(
                f"Specify a .safetensors file in {repo} (available: {safes[:12]})"
                if safes else f"No .safetensors files published in {repo}@{sha[:12]}"
            )
        filename = safes[0]
    _safe_filename(filename)
    if filename not in by_name:
        safes = [name for name in sorted(by_name) if name.lower().endswith(".safetensors")]
        raise ValueError(f"{filename!r} not found in {repo}@{sha[:12]} (available .safetensors: {safes[:12]})")
    entry = by_name[filename]
    lfs = entry.get("lfs") or {}
    expected_bytes = lfs.get("size") if isinstance(lfs.get("size"), int) else entry.get("size")
    expected_sha256 = lfs.get("sha256") if isinstance(lfs.get("sha256"), str) else None
    if expected_sha256:
        expected_sha256 = expected_sha256.lower()
    card = meta.get("cardData") or {}
    tags = meta.get("tags") or []
    raw_base = card.get("base_model")
    if isinstance(raw_base, list):
        raw_base = raw_base[0] if raw_base else None
    if not raw_base:
        raw_base = next((t.split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("base_model:")), None)
    hinted_type = "lora" if ("lora" in tags or "lora" in filename.lower()) else (
        "controlnet" if ("controlnet" in tags or "controlnet" in filename.lower()) else None
    )
    quoted_path = "/".join(urllib.parse.quote(p, safe="") for p in filename.split("/"))
    download_url = f"https://huggingface.co/{repo}/resolve/{sha}/{quoted_path}"
    source_url = f"https://huggingface.co/{repo}/blob/{sha}/{quoted_path}"
    lic = _extract_hf_license(meta, repo, sha, set(by_name), token)
    return {
        "provider": "huggingface",
        "title": f"{repo}/{filename}",
        "source_url": source_url,
        "download_url": download_url,
        "version": sha,
        "leaf_name": _safe_filename(filename),
        "expected_bytes": expected_bytes if isinstance(expected_bytes, int) and expected_bytes > 0 else None,
        "expected_sha256": expected_sha256 if expected_sha256 and re.fullmatch(r"[0-9a-f]{64}", expected_sha256) else None,
        "upstream_base_model": str(raw_base) if raw_base else None,
        "hinted_base": _normalize_base(str(raw_base) if raw_base else repo),
        "hinted_type": hinted_type,
        "trigger_words": list(card.get("instance_prompt", [])) if isinstance(card.get("instance_prompt"), list)
        else ([card["instance_prompt"]] if isinstance(card.get("instance_prompt"), str) else []),
        "license": lic,
        "suggested_id": _slug(Path(filename).stem if Path(filename).stem.lower() not in ("model", "diffusion_pytorch_model") else repo.split("/")[-1]),
    }


def _civitai_json(endpoint: str, token: str = "", *, home: Path | None = None) -> dict:
    """Read from the shared civitai_cache on hit; fetch via _http_json and cache when public."""
    import civitai_cache

    cdir = (Path(home).resolve() / "data/artpipe/civitai") if home is not None else civitai_cache.default_cache_dir()
    sfw = civitai_cache.sfw_enabled(home=home)
    if not token:
        cached = civitai_cache.get_cached(endpoint, cache_dir=cdir)
        if isinstance(cached, dict) and not (sfw and cached.get("filtered_nsfw")):
            return cached
    url = endpoint if endpoint.startswith("https://") else f"https://civitai.com{endpoint}"
    doc = _http_json(url, token=token)
    if not token and isinstance(doc, dict):
        if sfw and (doc.get("nsfw") is True or (isinstance(doc.get("model"), dict) and doc["model"].get("nsfw") is True)):
            raise ValueError(f"Civitai model at {endpoint} is NSFW-rated and excluded by the civitai_sfw setting")
        civitai_cache.write_entry(endpoint, None, doc, cache_dir=cdir, sfw_only=sfw)
    return doc


def resolve_civitai(parsed: dict, token: str = "", *, home: Path | None = None) -> dict:
    import civitai

    model_meta = {}
    version_meta = {}
    if "version_id" in parsed and "model_id" not in parsed:
        vid = parsed["version_id"]
        version_meta = _civitai_json(f"/api/v1/model-versions/{vid}", token=token, home=home)
        mid = version_meta.get("modelId")
        if isinstance(mid, int):
            try:
                model_meta = _civitai_json(f"/api/v1/models/{mid}", token=token, home=home)
            except (OSError, urllib.error.URLError, ValueError):
                model_meta = version_meta.get("model") or {}
    else:
        mid = parsed["model_id"]
        model_meta = _civitai_json(f"/api/v1/models/{mid}", token=token, home=home)
        versions = model_meta.get("modelVersions") or []
        if "version_id" in parsed:
            vid = parsed["version_id"]
            version_meta = next((v for v in versions if v.get("id") == vid), None) or _civitai_json(
                f"/api/v1/model-versions/{vid}", token=token, home=home
            )
        else:
            if not versions:
                raise ValueError(f"Civitai model {mid} has no published versions")
            version_meta = versions[0]
            vid = version_meta["id"]

    files = version_meta.get("files") or []
    safe_files = [
        f for f in files
        if isinstance(f, dict)
        and (str(f.get("name", "")).lower().endswith(".safetensors")
             or (f.get("metadata") or {}).get("format") == "SafeTensor")
    ]
    if not safe_files:
        formats = [f.get("name") for f in files if isinstance(f, dict)]
        raise ValueError(f"Technical safety check failed: Civitai version {vid} publishes no .safetensors file (found {formats})")
    chosen = next((f for f in safe_files if f.get("primary")), safe_files[0])
    leaf = _safe_filename(chosen.get("name") or f"civitai_{vid}.safetensors")
    hashes = chosen.get("hashes") or {}
    sha256 = str(hashes.get("SHA256") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        sha256 = None
    size_kb = chosen.get("sizeKB")
    approx_bytes = int(round(float(size_kb) * 1024)) if isinstance(size_kb, (int, float)) and size_kb > 0 else None
    download_url = chosen.get("downloadUrl") or version_meta.get("downloadUrl") or f"https://civitai.com/api/download/models/{vid}"
    mid = model_meta.get("id") or version_meta.get("modelId")
    source_url = f"https://civitai.com/models/{mid}?modelVersionId={vid}" if mid else f"https://civitai.com/model-versions/{vid}"

    # Extract factual published Civitai permissions & any explicit license text in descriptions
    comm = model_meta.get("allowCommercialUse")
    if isinstance(comm, list):
        comm_str = ",".join(str(x) for x in comm)
    else:
        comm_str = str(comm) if comm is not None else "unspecified"
    no_credit = model_meta.get("allowNoCredit")
    deriv = model_meta.get("allowDerivatives")
    diff_lic = model_meta.get("allowDifferentLicense")
    desc = _strip_html((model_meta.get("description") or "") + " " + (version_meta.get("description") or ""))
    lic_match = re.search(
        r"(Fair AI Public License[^.;,\n]{0,30}|FAIPL[^.;,\n]{0,20}|CreativeML Open\s*RAIL[^.;,\n]{0,20}|"
        r"Apache[- ]2\.0|MIT License|CC[- ]BY(?:-[A-Z]{2})*[- ]\d\.\d|CC0[- ]1\.0)",
        desc,
        flags=re.I,
    )
    url_match = re.search(r"https?://(?:freedevproject\.org|creativecommons\.org|opensource\.org|spdx\.org)[^\s\"'<>)]+", desc)
    if any(k in str(version_meta.get("baseModel", "")).lower() for k in ("illustrious", "noob")) and not lic_match:
        inherited_note = f"Base model {version_meta.get('baseModel')} (check Fair AI Public License 1.0-SD derivative terms)."
    else:
        inherited_note = ""
    lic_name = lic_match.group(1).strip() if lic_match else f"Civitai Creators License (Commercial: {comm_str})"
    lic_url = (
        url_match.group(0)
        if url_match
        else KNOWN_LICENSE_URLS.get(lic_name.lower(), source_url)
    )
    perm_summary = (
        f"Published on Civitai (model {mid}, version {vid} {version_meta.get('name', '')!r}): "
        f"allowCommercialUse={comm_str}, allowNoCredit={no_credit}, "
        f"allowDerivatives={deriv}, allowDifferentLicense={diff_lic}."
    )
    if inherited_note:
        perm_summary += " " + inherited_note
    raw_type = (model_meta.get("type") or (version_meta.get("model") or {}).get("type"))
    raw_base = version_meta.get("baseModel")
    model_title = model_meta.get("name") or (version_meta.get("model") or {}).get("name") or Path(leaf).stem
    pub_settings = civitai.parse_publisher_settings(model_meta.get("description"), version_meta.get("description"))["value"]
    lic_safety = civitai.analyze_license_and_safety(model_meta, version_meta, files)["value"]
    _, sub_arch = civitai.normalize_base_family(raw_base)
    rec_weight = (pub_settings.get("lora_weight") or {}).get("recommended")
    return {
        "provider": "civitai",
        "title": f"{model_title} ({version_meta.get('name') or vid})",
        "source_url": source_url,
        "download_url": download_url,
        "version": f"{vid}" + (f" ({version_meta['name']})" if version_meta.get("name") else ""),
        "version_id": vid,
        "model_id": mid,
        "leaf_name": leaf,
        "expected_bytes": None,  # Civitai sizeKB is float KiB; exact bytes come from Content-Length & stream
        "approx_bytes": approx_bytes,
        "expected_sha256": sha256,
        "upstream_base_model": str(raw_base) if raw_base else None,
        "hinted_base": _normalize_base(raw_base),
        "sub_arch": sub_arch,
        "hinted_type": _normalize_civitai_type(raw_type),
        "trigger_words": civitai.split_trigger_words(version_meta.get("trainedWords")),
        "recommended_weight": rec_weight,
        "commercial_images": lic_safety["commercial_images"],
        "warnings": lic_safety["warnings"],
        "license": {"name": lic_name, "url": lic_url, "summary": perm_summary[:600]},
        "suggested_id": _slug(f"{model_title}-{version_meta.get('name') or vid}"),
    }


def resolve_reference(ref: str, *, settings_file: str | Path | None = None, token_path: str | None = None,
                      home: Path | None = None) -> tuple[dict, str]:
    parsed = parse_reference(ref)
    token = read_token(parsed["provider"], settings_file, token_path, home=home)
    if parsed["provider"] == "huggingface":
        return resolve_huggingface(parsed, token=token), token
    return resolve_civitai(parsed, token=token, home=home), token


def inspect_safetensors_isolated(file_path: str | Path) -> dict:
    """Validate and inspect a .safetensors file inside an isolated `python -I -S -B` process."""
    p = Path(file_path)
    try:
        size = p.stat().st_size
    except OSError:
        size = 0
    timeout_s = max(300, int(size // (10 * MIB)) + 180)
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", _ISOLATED_INSPECTOR, str(p)],
        env=REPORTING_OFF.copy(),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()[-1] if (proc.stderr or proc.stdout).strip() else "invalid safetensors"
        raise ValueError(f"Isolated safetensors inspection failed: {detail}")
    return json.loads(proc.stdout)


def format_device_record(raw: dict | None, *, fallback_name: str | None = None) -> dict | None:
    """Normalize a detected device to `name`, `type`, `vram_mib`, `shared_memory` (local records only;
    `measured_on` labels use host_info.device_class, which carries no product name)."""
    if raw is None and not fallback_name:
        return None
    src = raw if isinstance(raw, dict) else {}
    name = str(src.get("name") or fallback_name or "unknown").strip() or "unknown"
    raw_type = str(src.get("type") or "").strip().lower()
    if not raw_type or raw_type == "unknown":
        low = name.lower()
        if "cpu" in low:
            raw_type = "cpu"
        elif "apple" in low or "mps" in low:
            raw_type = "mps"
        elif any(k in low for k in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla", "h100", "a100", "l40")):
            raw_type = "cuda"
        elif any(k in low for k in ("radeon", "amd", "instinct", "rocm")):
            raw_type = "rocm"
        elif "arc" in low or "xpu" in low:
            raw_type = "xpu"
        else:
            raw_type = "unknown"
    vm = src.get("vram_mib")
    vram_int = (
        int(round(float(vm)))
        if isinstance(vm, (int, float)) and not isinstance(vm, bool) and math.isfinite(float(vm)) and float(vm) >= 0
        else None
    )
    if "shared_memory" in src and isinstance(src["shared_memory"], bool):
        shared = src["shared_memory"]
    else:
        try:
            import host_info
            shared = raw_type in ("cpu", "mps") or bool(host_info._SHARED_RE.search(name))
        except Exception:
            shared = raw_type in ("cpu", "mps")
    return {
        "name": name,
        "type": raw_type,
        "vram_mib": vram_int,
        "shared_memory": bool(shared),
    }


def _configured_gpu_selector(home: Path | None = None) -> str | None:
    env_sel = os.environ.get("ARTPIPE_GPU_DEVICE")
    if isinstance(env_sel, str) and env_sel.strip():
        return env_sel.strip()
    policy = load_setup_policy(home)
    for key in ("gpu_device", "device"):
        val = policy.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return str(val)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def resolve_configured_device(home: Path | None = None, *, devices: list[dict] | None = None) -> dict:
    """Resolve the configured target device without ever auto-choosing among multiple GPUs."""
    base = Path(home or _home()).resolve()
    selector = _configured_gpu_selector(base)
    os_name = "unknown"
    arch_name = "unknown"
    py_ver = "unknown"
    cpu_threads: int | None = None
    ram_mib: int | None = None
    raw_list: list[dict] = []

    try:
        import host_info
        import probe

        inv = host_info.inventory(base, None)
        os_name = str(inv.get("os") or "unknown")
        arch_name = str(inv.get("arch") or "unknown")
        py_ver = str(inv.get("python") or "unknown")
        cpu_threads = inv.get("cpu_threads")
        ram_mib = inv.get("ram_mib")
        if devices is not None:
            raw_list = [dict(d) for d in devices if isinstance(d, dict)]
        else:
            probed = inv.get("devices") or probe.nvidia()
            raw_list = [dict(d) for d in probed if isinstance(d, dict)]
    except Exception:
        if devices is not None:
            raw_list = [dict(d) for d in devices if isinstance(d, dict)]

    formatted_all = [format_device_record(d) for d in raw_list]
    detected_devices = [d for d in formatted_all if d is not None]
    non_cpu_pairs = [
        (raw_d, fmt_d)
        for raw_d, fmt_d in zip(raw_list, formatted_all)
        if fmt_d is not None and fmt_d["type"] != "cpu"
    ]

    chosen_dev: dict | None = None
    free_mib: int | None = None
    status = "no_device_reported"

    def _extract_free(raw_d: dict) -> int | None:
        fm = raw_d.get("free_mib")
        if isinstance(fm, (int, float)) and not isinstance(fm, bool) and math.isfinite(float(fm)):
            return int(round(float(fm)))
        return None

    if selector is not None:
        sel_low = selector.lower()
        matches: list[tuple[dict, dict]] = []
        if sel_low == "cpu":
            cpu_hit = next(
                ((rd, fd) for rd, fd in zip(raw_list, formatted_all) if fd is not None and fd["type"] == "cpu"),
                None,
            )
            if cpu_hit:
                matches = [cpu_hit]
            else:
                cpu_rec = {"name": f"cpu ({os_name}/{arch_name})", "type": "cpu", "vram_mib": None, "shared_memory": True}
                matches = [(cpu_rec, cpu_rec)]
        elif sel_low.isdigit():
            idx = int(sel_low)
            if 0 <= idx < len(non_cpu_pairs):
                matches = [non_cpu_pairs[idx]]
        elif ":" in sel_low and sel_low.split(":", 1)[1].isdigit():
            want_t, idx_s = sel_low.split(":", 1)
            idx = int(idx_s)
            typed = [(rd, fd) for rd, fd in non_cpu_pairs if fd["type"] == want_t]
            if 0 <= idx < len(typed):
                matches = [typed[idx]]
        if not matches:
            exact = [
                (rd, fd)
                for rd, fd in zip(raw_list, formatted_all)
                if fd is not None and (fd["name"].lower() == sel_low or fd["type"].lower() == sel_low)
            ]
            if exact:
                matches = exact
            else:
                matches = [
                    (rd, fd)
                    for rd, fd in zip(raw_list, formatted_all)
                    if fd is not None and sel_low in fd["name"].lower()
                ]
        if len(matches) == 1:
            status = "configured"
            chosen_dev = matches[0][1]
            free_mib = _extract_free(matches[0][0])
        elif len(matches) > 1:
            status = "ambiguous_configured_device"
        else:
            status = "configured_device_missing"
    else:
        if len(non_cpu_pairs) == 1:
            status = "single_detected_device"
            chosen_dev = non_cpu_pairs[0][1]
            free_mib = _extract_free(non_cpu_pairs[0][0])
        elif len(non_cpu_pairs) > 1:
            status = "unconfigured_multi_gpu"
            chosen_dev = None
            free_mib = None
        elif detected_devices:
            status = "cpu_only"
            chosen_dev = detected_devices[0]
            free_mib = None
        else:
            status = "no_device_reported"

    return {
        "os": os_name,
        "arch": arch_name,
        "python": py_ver,
        "cpu_threads": cpu_threads,
        "ram_mib": ram_mib,
        "configured_selector": selector,
        "selection_status": status,
        "device": chosen_dev,
        "free_vram_mib": free_mib,
        "detected_devices": detected_devices,
    }


def check_configured_device_fit(
    required_vram_mib: int | float | None,
    *,
    measured_on: dict | None = None,
    home: Path | None = None,
    devices: list[dict] | None = None,
) -> dict:
    """Compare a model's VRAM requirement against the configured device without auto-picking hardware."""
    req = (
        int(round(float(required_vram_mib)))
        if isinstance(required_vram_mib, (int, float)) and not isinstance(required_vram_mib, bool)
        else None
    )
    import host_info
    ref_dev = host_info.device_class(measured_on or BASELINE_MEASURED_ON)
    resolved = resolve_configured_device(home, devices=devices)
    cdev = resolved["device"]
    status = resolved["selection_status"]
    cvram = cdev.get("vram_mib") if isinstance(cdev, dict) else None
    warnings: list[str] = []

    if status == "unconfigured_multi_gpu":
        fits: bool | None = None
        names = [f"{i}:{d['name']} ({d['vram_mib']} MiB)" for i, d in enumerate(resolved["detected_devices"]) if d["type"] != "cpu"]
        warnings.append(
            f"unconfigured_multi_gpu: {len(names)} GPUs detected ({', '.join(names)}) without gpu_device in data/artpipe/setup.json; "
            "set gpu_device explicitly instead of auto-picking."
        )
    elif status == "configured_device_missing":
        fits = None
        warnings.append(
            f"configured_device_missing: configured gpu_device={resolved['configured_selector']!r} not found among detected devices."
        )
    elif status == "ambiguous_configured_device":
        fits = None
        warnings.append(
            f"ambiguous_configured_device: gpu_device={resolved['configured_selector']!r} matched multiple devices; use cuda:INDEX."
        )
    elif cdev is None:
        fits = None
    elif cdev["type"] == "cpu":
        fits = False if (req is not None and req > 0) else True
        if fits is False:
            warnings.append(f"cpu_only_device: model requires ~{req} MiB GPU VRAM; CPU execution requires explicit offload=cpu.")
    elif req is not None and isinstance(cvram, int):
        fits = req <= cvram
        if not fits:
            warnings.append(
                f"vram_exceeds_configured_device: requires ~{req} MiB > configured {cdev['name']} ({cvram} MiB) without offload."
            )
        if cdev.get("shared_memory"):
            warnings.append(
                f"shared_memory_device: {cdev['name']} ({cdev['type']}) shares unified RAM with the host OS."
            )
    else:
        fits = None

    return {
        "required_vram_mib": req,
        "measured_on": ref_dev,
        "configured_selector": resolved["configured_selector"],
        "selection_status": status,
        "configured_device": cdev,
        "configured_vram_mib": cvram,
        "free_vram_mib": resolved["free_vram_mib"],
        "fits_configured_device": fits,
        "detected_devices": resolved["detected_devices"],
        "warnings": warnings,
    }


def build_host_fingerprint(
    home: Path | None = None,
    *,
    code_root: Path | None = None,
    devices: list[dict] | None = None,
) -> dict:
    """Return a path-free host fingerprint for provenance and staleness checks."""
    resolved = resolve_configured_device(home, devices=devices)
    root_dir = Path(code_root or paths.code_root).resolve()
    comfy_commit: str | None = None
    lock_path = root_dir / "comfyui.lock.json"
    if lock_path.is_file():
        try:
            lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
            raw_c = (lock_doc.get("comfyui") or {}).get("commit") if isinstance(lock_doc, dict) else None
            if isinstance(raw_c, str) and raw_c.strip():
                comfy_commit = raw_c.strip()
        except (OSError, ValueError):
            pass
    return {
        "os": resolved["os"],
        "arch": resolved["arch"],
        "python": resolved["python"],
        "cpu_threads": resolved["cpu_threads"],
        "ram_mib": resolved["ram_mib"],
        "configured_selector": resolved["configured_selector"],
        "selection_status": resolved["selection_status"],
        "configured_device": resolved["device"],
        "detected_devices": resolved["detected_devices"],
        "comfyui_commit": comfy_commit,
    }


def estimate_vram_mib(model_type: str, base_model: str | None, file_bytes: int) -> int:
    weights_mib = math.ceil(file_bytes / MIB)
    if model_type == "checkpoint":
        return 2048 + weights_mib
    if model_type == "denoiser":
        extra = {"klein": 5690, "qwenedit": 8500, "zimage": 5690, "anime": 1800}.get(base_model or "", 2048)
        return 2048 + weights_mib + extra
    if model_type in ("controlnet", "lora"):
        return BASE_VRAM_MIB.get(base_model, BASE_VRAM_MIB["sdxl"]) + weights_mib
    return 2048 + weights_mib


def _sanitize_fetched_record(rec: dict) -> dict:
    clean = {k: v for k, v in rec.items() if k != "abs_path"}
    if isinstance(clean.get("vram_mib"), (int, float)):
        clean.setdefault("vram_estimated", True)
        import host_info
        clean["measured_on"] = host_info.device_class(clean.get("measured_on") or BASELINE_MEASURED_ON)
    use_obj = clean.get("use")
    if isinstance(use_obj, dict) and "supplied_path" in use_obj and isinstance(clean.get("path"), str):
        clean["use"] = {**use_obj, "supplied_path": clean["path"]}
    return clean


def fetched_records(home: Path | None = None) -> dict:
    return {mid: _sanitize_fetched_record(rec) for mid, rec in model_records.fetched_records(home or _home()).items()}


def _parent_profile_id(requested_base: str | None, family: str) -> str | None:
    """`--base` may name an existing profile of the same family; the new profile then inherits its sampling."""
    import model_profiles as profiles

    if not requested_base or requested_base == family:
        return None
    try:
        prof = profiles.metadata(requested_base)
    except (ValueError, KeyError, OSError):
        return None
    return requested_base if prof.get("family") == family else None


def _runtime_profile(model_id: str, record: dict) -> dict | None:
    """Create a drop-in runtime model profile when the fetched file fills a known profile slot."""
    import model_profiles as profiles

    mtype = record["type"]
    base = record["base_model"]
    slot_and_parent = None
    if mtype == "checkpoint" and base == "sdxl":
        slot_and_parent = ("checkpoint", "sdxl")
    elif mtype == "controlnet" and base == "sdxl":
        slot_and_parent = ("controlnet", "xinsir-union")
    elif mtype == "denoiser" and base in ("klein", "qwenedit", "zimage", "anime"):
        slot_and_parent = ("denoiser", base)
    if not slot_and_parent:
        return None
    slot, parent = slot_and_parent
    parent = record.get("parent_profile") or parent
    parent_prof = profiles.metadata(parent)
    prof = {
        "family": parent_prof["family"],
        "variant_of": parent_prof["family"],
        "files": {**parent_prof["files"], slot: record["slot_file"]},
        "precision": {
            **{k: v for k, v in parent_prof.get("precision", {}).items() if k != slot},
            slot: record["precision"],
        },
        **({"sampling": dict(parent_prof["sampling"])} if isinstance(parent_prof.get("sampling"), dict) else {}),
        "source": record["download_url"],
        "license": record["license"]["name"],
        "pins": {
            **dict(parent_prof.get("pins", {})),
            slot: {"bytes": record["bytes"], "sha256": record["sha256"]},
        },
    }
    if slot == "denoiser" and "encoder" in prof["files"]:
        import encoder_compat
        den_p = Path(record.get("path") or "")
        if not den_p.is_file():
            den_p = profiles.runtime_home / record.get("path", "")
        if den_p.is_file():
            matched_enc, enc_extra = encoder_compat.matching_encoder_for_denoiser(
                den_p, prof["family"], home=profiles.runtime_home, fallback_encoder=prof["files"]["encoder"],
            )
            if matched_enc and matched_enc != prof["files"]["encoder"]:
                prof["files"]["encoder"] = matched_enc
                if "precision" in enc_extra:
                    prof["precision"]["encoder"] = enc_extra["precision"]
                else:
                    prof["precision"].pop("encoder", None)
                if "pin" in enc_extra:
                    prof["pins"]["encoder"] = enc_extra["pin"]
                else:
                    prof["pins"].pop("encoder", None)
    return model_records.profile_record(model_id, profiles._validate(prof), profiles.relative_file)


def _tune_hint(model_id: str, record: dict) -> dict:
    if record.get("type") in ("checkpoint", "denoiser", "lora"):
        return {"next": f"./art tune {model_id} --plan-only"}
    return {}


def _use_hint(model_id: str, record: dict) -> dict:
    if record["type"] == "lora":
        w = record.get("recommended_weight")
        out = {
            "step_fields": {"lora": model_id, "lora_weight": float(w) if isinstance(w, (int, float)) else 0.8},
            "supplied_path": record["path"],
            "base_model": record["base_model"],
        }
        if record.get("trigger_words"):
            out["trigger_words"] = record["trigger_words"][:5]
        if record.get("warnings"):
            out["warnings"] = record["warnings"][:5]
        return out
    if record["type"] == "controlnet":
        return {"step_fields": {"kind": "pose", "controlnet": model_id}, "derive_cmd": f"./art derive JOB --model {model_id}"}
    if record.get("profile"):
        return {"step_fields": {"model": model_id}, "derive_cmd": f"./art derive JOB --model {model_id}"}
    return {"path": record["path"], "base_model": record["base_model"]}


def append_license_log(doc_path: Path, record: dict) -> bool:
    """Append a verified fetched model row to docs/artpipe/LICENSES.md if its SHA-256 is not yet logged."""
    from download_licenses import write_document

    text = doc_path.read_text(encoding="utf-8")
    if record["sha256"] in text:
        return False
    heading = "## Fetched 2D character evaluation models"
    lic = record["license"]
    lic_cell = f"[{lic['name']}]({lic['url']})" if lic.get("url") else lic["name"]
    row = (
        f"| [{record['path']}]({record['source_url']}) (`{record['id']}`, version `{record['version']}`) "
        f"| {lic_cell} | {record['bytes']:,} | `{record['sha256']}` |"
    )
    columns = "| Local path and pinned source | License | Bytes | SHA-256 |\n|---|---|---:|---|\n"
    section = re.search(rf"(?m)^{re.escape(heading)}$", text)
    if section is None:
        block = (
            f"\n{heading}\n\n"
            "Verified `.safetensors` weights fetched and inspected via `./art fetch` (`python -I` header and SHA-256 check). "
            "No licence gate is applied at fetch time; the calling agent reviews the recorded terms before commercial delivery.\n\n"
            f"{columns}{row}\n"
        )
        write_document(doc_path, text.rstrip() + "\n" + block)
    else:
        body = text[section.end():].partition("\n## ")[0]
        table = re.search(r"(?m)^\|.+$(?:\n^\|.+$)+", body)
        end = section.end() + (table.end() if table else len(body.rstrip()))
        if table is None:
            row = f"\n{columns}{row}"
        write_document(doc_path, text[:end] + "\n" + row + text[end:])
    return True


def fetch(
    ref: str,
    *,
    model_id: str | None = None,
    model_type: str | None = None,
    base_model: str | None = None,
    settings_file: str | Path | None = None,
    token_path: str | None = None,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
    max_download_bytes: int | None = None,
    write_license: bool = False,
    user_confirmed: bool = False,
    dev: bool = False,
    home: Path | None = None,
    license_doc_path: Path | None = None,
) -> dict:
    """Resolve, safely download into a new empty folder, verify with `python -I`, and register."""
    import model_profiles as profiles

    home = Path(home or _home()).resolve()
    if model_type and model_type not in SLOT_FOLDERS:
        raise ValueError(f"--type must be one of {sorted(SLOT_FOLDERS)}")

    lock_file = paths.contained(home, "data/artpipe/install.lock")
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    if model_id:
        early_id = profiles._name(model_id)
        with render_lock(lock_file):
            existing_early = fetched_records(home).get(early_id)
            if (existing_early and _asks_for(ref, existing_early)
                    and (home / existing_early["path"]).is_file()):
                inspected = inspect_safetensors_isolated(home / existing_early["path"])
                if inspected["sha256"] == existing_early["sha256"] and inspected["bytes"] == existing_early["bytes"]:
                    if write_license:
                        append_license_log(license_doc_path or (paths.code_root / "docs/artpipe/LICENSES.md"), existing_early)
                    return {
                        "ok": True,
                        "reused": True,
                        "model": existing_early,
                        "fit": check_configured_device_fit(
                            existing_early.get("vram_mib"),
                            measured_on=existing_early.get("measured_on"),
                            home=home,
                        ),
                        "host_fingerprint": build_host_fingerprint(home),
                        **_tune_hint(existing_early["id"], existing_early),
                    }

    settings_doc = _read_settings_doc(settings_file, home=home)
    # Enforce setup.json permission BEFORE opening any network connection.
    check_download_policy(
        ref, home=home, needed_bytes=None, user_confirmed=user_confirmed, dev=dev, settings_doc=settings_doc
    )

    try:
        resolved, token = resolve_reference(ref, settings_file=settings_file, token_path=token_path, home=home)
    except urllib.error.URLError as net_exc:
        if isinstance(net_exc, urllib.error.HTTPError):
            raise
        raise FetchPolicyError(
            f"Network offline while resolving {ref!r} ({net_exc.reason}); browse cached models with ./art models --for character --offline or register a local .safetensors file verified by SHA-256 via ./art register",
            code="network_offline",
            action="register_local_or_retry_online",
            fix_cmd="./art models --for character --offline",
        ) from None
    chosen_id = profiles._name(model_id or resolved["suggested_id"])
    leaf = _safe_filename(resolved["leaf_name"])

    with render_lock(lock_file):
        existing = fetched_records(home).get(chosen_id)
        if existing:
            existing_file = home / existing["path"]
            expected = resolved["expected_sha256"]
            same_file = (existing["sha256"] == expected if expected
                         else existing.get("download_url") == resolved["download_url"])
            if existing_file.is_file() and same_file:
                inspected = inspect_safetensors_isolated(existing_file)
                if inspected["sha256"] == existing["sha256"] and inspected["bytes"] == existing["bytes"]:
                    if write_license:
                        append_license_log(license_doc_path or (paths.code_root / "docs/artpipe/LICENSES.md"), existing)
                    return {
                        "ok": True,
                        "reused": True,
                        "model": existing,
                        "fit": check_configured_device_fit(
                            existing.get("vram_mib"),
                            measured_on=existing.get("measured_on"),
                            home=home,
                        ),
                        "host_fingerprint": build_host_fingerprint(home),
                        **_tune_hint(chosen_id, existing),
                    }
            raise ValueError(f"Model ID {chosen_id!r} already exists with different files; pass --as NEW_ID")

    # Check disk capacity and model_storage_gb cap BEFORE opening any download stream.
    probe_dir = next(p for p in (home / "models", home, *home.parents) if p.is_dir())
    free_bytes = shutil.disk_usage(probe_dir).free
    known_need = resolved.get("expected_bytes") or resolved.get("approx_bytes") or 0
    policy_info = check_download_policy(
        ref, home=home, needed_bytes=known_need, user_confirmed=user_confirmed, dev=dev, settings_doc=settings_doc
    )
    if max_download_bytes is not None and known_need > max_download_bytes:
        raise ValueError(f"Refusing download ({known_need} bytes exceeds --max-bytes {max_download_bytes})")
    if known_need and known_need + reserve_bytes > free_bytes:
        raise RuntimeError(
            f"Disk space insufficient: download needs {known_need} bytes (+ {reserve_bytes} reserve), "
            f"only {free_bytes} bytes free"
        )

    # Stage download inside a brand-new empty directory first, then move atomically to its
    # dedicated new empty slot directory once type/header/hash verification succeeds.
    staging_root = paths.contained(home, "data/artpipe/models/staging")
    staging_root.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f"fetch-{chosen_id}-", dir=staging_root))
    if list(stage_dir.iterdir()):
        raise RuntimeError("Staging download folder was not empty")
    part_path = stage_dir / (leaf + ".partial")
    final_stage = stage_dir / leaf

    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(resolved["download_url"], headers=headers)
    downloaded = 0
    log_record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "id": chosen_id,
        "source": resolved["source_url"],
        "version": resolved["version"],
        "license": resolved["license"]["name"],
        "status": "failed",
    }
    try:
        hard_cap = free_bytes - reserve_bytes
        if max_download_bytes is not None:
            hard_cap = min(hard_cap, max_download_bytes)
        if hard_cap <= 0:
            raise RuntimeError("Disk space insufficient: free space below reserve threshold")
        storage_budget_rem: int | None = None
        if policy_info.get("limit_bytes") is not None:
            storage_budget_rem = int(policy_info["limit_bytes"]) - int(policy_info["current_models_bytes"])

        total_expected: int | None = resolved.get("expected_bytes")
        with part_path.open("xb") as out:
            for attempt in range(6):
                req_headers = dict(headers)
                if downloaded > 0:
                    req_headers["Range"] = f"bytes={downloaded}-"
                req = urllib.request.Request(resolved["download_url"], headers=req_headers)
                try:
                    with _opener().open(req, timeout=120) as resp:
                        status = getattr(resp, "status", 200) or 200
                        final_url = resp.geturl()
                        url_path = urllib.parse.urlsplit(final_url).path
                        disp = resp.headers.get("Content-Disposition") or ""
                        if any(url_path.lower().endswith(ext) for ext in (".ckpt", ".pt", ".pth", ".bin", ".pkl", ".pickle", ".zip")):
                            raise ValueError(f"Technical safety check failed: upstream redirected to non-safetensors file {redact(url_path, token)}")
                        if "filename=" in disp.lower() and ".safetensors" not in disp.lower():
                            raise ValueError(f"Technical safety check failed: Content-Disposition is not .safetensors ({redact(disp, token)[:120]})")
                        if downloaded > 0 and status != 206:
                            out.seek(0)
                            out.truncate(0)
                            downloaded = 0
                        cl = resp.headers.get("Content-Length")
                        content_len = int(cl) if cl and cl.isdigit() else None
                        if status == 200 and content_len is not None:
                            if resolved.get("expected_bytes") and content_len != resolved["expected_bytes"]:
                                raise ValueError(
                                    f"Content-Length {content_len} disagrees with expected {resolved['expected_bytes']} bytes"
                                )
                            total_expected = content_len
                        need = total_expected or known_need
                        if storage_budget_rem is not None and need and need > storage_budget_rem:
                            check_download_policy(
                                ref, home=home, needed_bytes=need,
                                user_confirmed=user_confirmed, dev=dev, settings_doc=settings_doc,
                            )
                        if max_download_bytes is not None and need and need > max_download_bytes:
                            raise ValueError(f"Refusing download ({need} bytes exceeds --max-bytes {max_download_bytes})")
                        if need and need > hard_cap:
                            raise RuntimeError(
                                f"Disk space insufficient: file requires {need} bytes, available cap is {max(0, hard_cap)} bytes"
                            )
                        while True:
                            chunk = resp.read(4 * MIB)
                            if not chunk:
                                break
                            downloaded += len(chunk)
                            if storage_budget_rem is not None and downloaded > storage_budget_rem:
                                check_download_policy(
                                    ref, home=home, needed_bytes=downloaded,
                                    user_confirmed=user_confirmed, dev=dev, settings_doc=settings_doc,
                                )
                            if downloaded > hard_cap:
                                raise RuntimeError(f"Download exceeded disk/budget cap ({hard_cap} bytes), aborted")
                            out.write(chunk)
                except urllib.error.HTTPError as http_exc:
                    if http_exc.code in (401, 403):
                        prov = resolved["provider"]
                        tkey = "civitai_token" if prov == "civitai" else "hf_token"
                        raise PermissionError(
                            f"Gated file on {prov} (HTTP {http_exc.code} on {resolved['source_url']}): "
                            f"upstream requires authentication; configure '{tkey}' in --settings JSON or use a public model"
                        ) from None
                    raise RuntimeError(
                        f"Download HTTP {http_exc.code} from {resolved['download_url']}: {redact(http_exc.reason, token)}"
                    ) from None
                except (OSError, TimeoutError, urllib.error.URLError) as net_exc:
                    if isinstance(net_exc, urllib.error.URLError) and not isinstance(net_exc, urllib.error.HTTPError) and downloaded == 0:
                        sha_note = f" (expected SHA-256: {resolved['expected_sha256']})" if resolved.get("expected_sha256") else ""
                        parent_fam = resolved.get("hinted_base") or base_model or "sdxl"
                        raise FetchPolicyError(
                            f"Network offline while downloading {leaf!r}{sha_note}: {redact(str(net_exc.reason), token)}. "
                            f"Verify SHA-256 of any local copy and register via ./art register {chosen_id} {parent_fam} '{{\"files\":...}}', or retry when online.",
                            code="network_offline",
                            action="register_local_or_retry_online",
                            fix_cmd=f"./art register {chosen_id} {parent_fam} '{{\"files\":{{\"checkpoint\":{json.dumps(leaf)}}}}}'",
                            download_bytes=total_expected or known_need or None,
                        ) from None
                    if isinstance(net_exc, (RuntimeError, PermissionError, ValueError)) or attempt >= 5 or not total_expected:
                        raise
                    time.sleep(min(8, 1 + attempt * 2))
                    continue

                if total_expected is None or downloaded == total_expected:
                    break
                if downloaded > total_expected:
                    raise ValueError(f"Size mismatch: expected {total_expected}, got {downloaded}")
                if attempt < 5:
                    time.sleep(min(8, 1 + attempt * 2))

            out.flush()
            os.fsync(out.fileno())

        if total_expected is not None and downloaded != total_expected:
            raise OSError(f"Incomplete download ({downloaded}/{total_expected} bytes)")
        if resolved.get("expected_bytes") and downloaded != resolved["expected_bytes"]:
            raise ValueError(f"Size mismatch: expected {resolved['expected_bytes']}, got {downloaded}")

        part_path.replace(final_stage)
        inspected = inspect_safetensors_isolated(final_stage)
        if resolved.get("expected_sha256") and inspected["sha256"] != resolved["expected_sha256"]:
            raise ValueError(
                f"SHA-256 mismatch: expected {resolved['expected_sha256']}, got {inspected['sha256']}"
            )

        with render_lock(lock_file), ExitStack() as undo:
            if model_records.has_profile(chosen_id, home) or chosen_id in fetched_records(home):
                raise ValueError(f"Model ID {chosen_id!r} already exists; pass --as NEW_ID")
            final_type = model_type or resolved.get("hinted_type") or inspected["detected_type"]
            if final_type not in SLOT_FOLDERS:
                final_type = inspected["detected_type"]
            final_base = (
                _normalize_base(base_model)
                or base_model
                or resolved.get("hinted_base")
                or inspected.get("detected_base")
                or "sdxl"
            )
            _, rel_slot_root = SLOT_FOLDERS[final_type]
            dest_parent = paths.contained(home, rel_slot_root)
            dest_parent.mkdir(parents=True, exist_ok=True)
            dest_dir = dest_parent / chosen_id
            if dest_dir.exists():
                raise ValueError(f"Target model folder already exists: {dest_dir.relative_to(home)}")
            # Create a brand-new empty destination directory and verify emptiness before placing weight.
            dest_dir.mkdir(parents=False, exist_ok=False)
            undo.callback(dest_dir.rmdir)
            if list(dest_dir.iterdir()):
                raise RuntimeError(f"Destination folder was not empty: {dest_dir}")
            dest_file = dest_dir / leaf
            undo.callback(dest_file.unlink, missing_ok=True)
            shutil.move(str(final_stage), str(dest_file))

            # If weight landed under models/<slot> while comfyui/models/<slot> is a separate real directory,
            # mirror a relative link in comfyui/models/<slot>/<chosen_id>/<leaf> so ComfyUI loaders see it.
            if rel_slot_root.startswith("models/"):
                slot_leaf_dir = rel_slot_root.removeprefix("models/")
                comfy_slot_root = home / "comfyui/models" / slot_leaf_dir
                if (comfy_slot_root.is_dir() and comfy_slot_root.resolve() != dest_parent
                        and paths.shared_models(home, slot_leaf_dir) != dest_parent):
                    comfy_sub = comfy_slot_root.resolve() / chosen_id  # may be linked to another drive
                    try:
                        comfy_sub.mkdir()
                    except FileExistsError:
                        if not comfy_sub.is_dir():
                            raise
                    else:
                        undo.callback(comfy_sub.rmdir)
                    comfy_link = comfy_sub / leaf
                    if not comfy_link.exists():
                        rel_target = os.path.relpath(dest_file, comfy_sub)
                        comfy_link.symlink_to(rel_target)
                        undo.callback(comfy_link.unlink, missing_ok=True)

            rel_path = dest_file.relative_to(home).as_posix()
            slot_file = f"{chosen_id}/{leaf}"
            vram_mib = estimate_vram_mib(final_type, final_base, inspected["bytes"])
            measured_on = dict(BASELINE_MEASURED_ON)
            record = {
                "id": chosen_id,
                "title": resolved["title"],
                "source": resolved["provider"],
                "source_url": resolved["source_url"],
                "download_url": resolved["download_url"],
                "version": resolved["version"],
                "type": final_type,
                "base_model": final_base,
                "upstream_base_model": resolved.get("upstream_base_model"),
                "path": rel_path,
                "slot_file": slot_file,
                "bytes": inspected["bytes"],
                "weights_mib": math.ceil(inspected["bytes"] / MIB),
                "vram_mib": vram_mib,
                "vram_estimated": True,
                "measured_on": measured_on,
                "sha256": inspected["sha256"],
                "precision": inspected["precision"],
                "tensors": inspected["tensors"],
                "prediction_type": inspected.get("prediction_type"),
                "trigger_words": resolved.get("trigger_words") or [],
                "license": resolved["license"],
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
            for opt_key in ("sub_arch", "recommended_weight", "commercial_images", "warnings"):
                if resolved.get(opt_key) is not None:
                    record[opt_key] = resolved[opt_key]
            parent_profile = _parent_profile_id(base_model, final_base)
            if parent_profile:
                record["parent_profile"] = parent_profile
            registered = _runtime_profile(chosen_id, record)
            if registered:
                record["profile"] = f"{model_records.LOCAL}/{chosen_id}.json"
            if record.get("prediction_type") == "v_prediction":
                record["compatibility_note"] = (
                    "Checkpoint contains v_pred key (v-prediction/zero-SNR); verify ComfyUI model_sampling before production runs."
                )
            record["use"] = _use_hint(chosen_id, record)
            if registered is None:
                registered = {"schema": model_records.SCHEMA, "record": "model", "id": chosen_id,
                              "origin": "fetched"}
            model_records.save(home, model_records.with_fetch(registered, _sanitize_fetched_record(record)))
            undo.pop_all()

            log_record.update(
                sha256=record["sha256"],
                bytes=record["bytes"],
                downloaded_bytes=downloaded,
                path=rel_path,
                status="verified",
            )
            if write_license:
                record["license_logged"] = append_license_log(
                    license_doc_path or (paths.code_root / "docs/artpipe/LICENSES.md"), record
                )
            return {
                "ok": True,
                "reused": False,
                "downloaded_bytes": downloaded,
                "model": record,
                "fit": check_configured_device_fit(vram_mib, measured_on=measured_on, home=home),
                "host_fingerprint": build_host_fingerprint(home),
                **_tune_hint(chosen_id, record),
            }
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        with render_lock(lock_file):
            log_path = paths.contained(home, DOWNLOAD_LOG)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as log_fh:
                log_fh.write(json.dumps(log_record, separators=(",", ":")) + "\n")


def describe() -> dict:
    return {
        "ok": True,
        "command": "./art fetch REF [--as ID] [--type checkpoint|lora|controlnet|denoiser|encoder|vae|upscaler] [--base sdxl|klein|qwenedit|zimage] [--user-confirmed] [--settings FILE] [--write-license] [--dev]",
        "alias": "./art models --fetch REF ...",
        "setup": "Requires data/artpipe/setup.json (downloads: yes|no|ask_each_time, model_storage_gb) from ./art setup; missing answers return 'ask your user: run ./art setup'.",
        "references": [
            "ORG/REPO/FILE.safetensors",
            "hf:ORG/REPO[@REV][/FILE.safetensors]",
            "https://huggingface.co/ORG/REPO/blob/MAIN/FILE.safetensors",
            "civitai:MODEL_ID",
            "civitai:version/VERSION_ID",
            "https://civitai.com/models/MODEL_ID?modelVersionId=VERSION_ID",
        ],
        "safety": [
            ".safetensors only (verified in isolated python -I subprocess, never unpickled)",
            "each download created in a brand-new empty directory",
            "free disk space checked before and enforced during transfer",
            "optional token read only from JSON settings file (default data/artpipe/fetch_settings.json)",
            "factual licence metadata recorded with no licence gate",
        ],
    }

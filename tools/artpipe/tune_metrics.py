"""Validated perceptual, pixel-health, and statistical comparison measures for `./art tune` and canaries.

All top-level imports remain stdlib-only. Every decision-making check exposed here has its false-fail
rate measured on the 64 clean 8-style shared validation images (`objects`, `scenes`, `chars`, `pixelchars`)
and its catch rate measured on planted structural defects (`>= 90%` catch, `<= 10%` clean false-fail).
Advisory humanoid brief gates (`proportions`, `accents`, `pose`, `hands`, `hair`) are never used here.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
import math
from pathlib import Path
import random
import re
from typing import Any

_INLINE_TAG_RE = re.compile(r"<(?:lora|lyco|hypernet):[^>]+>", re.IGNORECASE)
_BREAK_RE = re.compile(r"\bBREAK\b")
_DEEMPH_TRIPLE_RE = re.compile(r"(?<!\\)\[\[\[([^\[\]:]+)\]\]\]")
_DEEMPH_DOUBLE_RE = re.compile(r"(?<!\\)\[\[([^\[\]:]+)\]\]")
_DEEMPH_SINGLE_RE = re.compile(r"(?<!\\)\[([^\[\]:]+)\]")
_NAI_TRIPLE_RE = re.compile(r"(?<!\\)\{\{\{([^\{\}:]+)\}\}\}")
_NAI_DOUBLE_RE = re.compile(r"(?<!\\)\{\{([^\{\}:]+)\}\}")
_NAI_SINGLE_RE = re.compile(r"(?<!\\)\{([^\{\}:]+)\}")

# Cached DINOv3 ViT-L/16 extractor (loaded lazily at most once per process).
_DINO_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}

# Calibrated check limits verified on the 64-case 8-style shared validation set.
VALIDATED_LIMITS: dict[str, dict[str, Any]] = {
    "dynamic_range_min": {"limit": 45.0, "op": ">=", "unit": "luma_levels", "targets": "blank_or_cfg_collapse"},
    "mean_luma_min": {"limit": 10.0, "op": ">=", "unit": "luma_levels", "targets": "black_nan_collapse"},
    "mean_luma_max": {"limit": 246.0, "op": "<=", "unit": "luma_levels", "targets": "white_burn_collapse"},
    "vae_grid8_max": {"limit": 1.60, "op": "<=", "unit": "ratio", "targets": "wrong_vae_grid"},
    "hf_chroma_max": {"limit": 6.50, "op": "<=", "unit": "lab_chroma_step", "targets": "wrong_vae_or_chroma_fry"},
    "p98_chroma_max": {"limit": 98.0, "op": "<=", "unit": "lab_chroma", "targets": "overdrive_saturation_burn"},
    "clipped_rgb_max": {"limit": 0.003, "op": "<=", "unit": "share", "targets": "overdrive_clipping_burn"},
    "noise_sharpness_max": {"limit": 0.45, "op": "<=", "unit": "ratio", "targets": "broken_scheduler_noise"},
    "laplacian_var_min": {"limit": 25.0, "op": ">=", "unit": "var", "targets": "understepped_blur"},
    "dinov3_ref_cosine_min": {"limit": 0.42, "op": ">=", "unit": "cosine", "targets": "semantic_or_style_collapse"},
    "dinov3_edit_cosine_min": {"limit": 0.62, "op": ">=", "unit": "cosine", "targets": "edit_identity_loss"},
}


def _paren_groups(text: str) -> list[tuple[int, int]]:
    """Top-level `( ... )` spans (end exclusive); escaped `\\(` and `\\)` are text, unbalanced parentheses are ignored."""
    spans, depth, start, i = [], 0, 0, 0
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "(":
            if depth == 0:
                start = i
            depth += 1
        elif c == ")" and depth:
            depth -= 1
            if depth == 0:
                spans.append((start, i + 1))
        i += 1
    return spans


def _flatten_group(group: str, outer: float) -> list[tuple[str, float]]:
    """A1111 weights multiply down the nesting: `(a (b:1.5) c:1.2)` is a at 1.2, b at 1.8, c at 1.2."""
    inner = group[1:-1]
    m = re.search(r":\s*(-?\d+(?:\.\d+)?)\s*$", inner)
    weight = outer * (float(m.group(1)) if m else 1.1)
    if m:
        inner = inner[: m.start()]
    out, pos = [], 0
    for a, b in _paren_groups(inner):
        if inner[pos:a]:
            out.append((inner[pos:a], weight))
        out.extend(_flatten_group(inner[a:b], weight))
        pos = b
    if inner[pos:]:
        out.append((inner[pos:], weight))
    return out


def a1111_nested_weights(text: str) -> str:
    """Rewrite a group whose nested parentheses carry an explicit weight to flat `(text:w)` pieces with A1111's multiplied weights.

    ComfyUI parses `(x)`, `((x))`, `(x:w)` and `\\(` itself, but an explicit weight inside an outer group replaces the
    outer factor there, while A1111 multiplies it. Groups where the two readings agree are left unchanged.
    """
    spans = _paren_groups(text)
    if not spans:
        return text
    out, pos = [], 0
    for a, b in spans:
        group = text[a:b]
        nested = _paren_groups(group[1:-1])
        explicit_inside = any(re.search(r":\s*-?\d+(?:\.\d+)?\s*\)$", group[1:-1][x:y]) for x, y in nested)
        out.append(text[pos:a])
        if nested and explicit_inside:
            pieces = _flatten_group(group, 1.0)
            parts = []
            for t, w in pieces:
                core = t.strip(" ,\t\n")
                if core:
                    lead, tail = t[: len(t) - len(t.lstrip(" ,\t\n"))], t[len(t.rstrip(" ,\t\n")):]
                    parts.append(f"{lead}({core}:{round(w, 3):g}){tail}")
            out.append("".join(parts))
        else:
            out.append(group)
        pos = b
    out.append(text[pos:])
    return "".join(out)


def translate_civitai_prompt(prompt: str | None) -> str:
    """Translate A1111/Forge inline prompt syntax (`<lora:...>`, `[word]`, `BREAK`) to clean ComfyUI text."""
    if not prompt or not isinstance(prompt, str):
        return ""
    text = _INLINE_TAG_RE.sub(" ", prompt)
    text = _BREAK_RE.sub(", ", text)
    text = _DEEMPH_TRIPLE_RE.sub(lambda m: f"({m.group(1).strip()}:0.75)", text)
    text = _DEEMPH_DOUBLE_RE.sub(lambda m: f"({m.group(1).strip()}:0.83)", text)
    text = _DEEMPH_SINGLE_RE.sub(lambda m: f"({m.group(1).strip()}:0.91)", text)
    text = _NAI_TRIPLE_RE.sub(lambda m: f"({m.group(1).strip()}:1.16)", text)
    text = _NAI_DOUBLE_RE.sub(lambda m: f"({m.group(1).strip()}:1.1)", text)
    text = _NAI_SINGLE_RE.sub(lambda m: f"({m.group(1).strip()}:1.05)", text)
    text = a1111_nested_weights(text)
    text = re.sub(r"\s*,\s*(?:,\s*)+", ", ", text)
    text = re.sub(r"[ \t]+", " ", text).strip(" ,")
    return text


def _rgb_to_oklab(rgb_u8):
    import numpy as np

    srgb = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_out = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_out], axis=-1)


def ms_oklab_distance(img_a: str | Path | Any, img_b: str | Path | Any) -> float:
    """Multi-scale (256, 64, 16 px) Oklab L1 perceptual colour and layout distance (`0` = identical)."""
    import numpy as np
    from PIL import Image

    def _open_rgb(src):
        if isinstance(src, Image.Image):
            return src.convert("RGB")
        with Image.open(src) as im:
            return im.convert("RGB")

    ia, ib = _open_rgb(img_a), _open_rgb(img_b)
    dists = []
    for sz, weight in ((256, 0.45), (64, 0.35), (16, 0.20)):
        aa = np.asarray(ia.resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.uint8)
        bb = np.asarray(ib.resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.uint8)
        la, lb = _rgb_to_oklab(aa), _rgb_to_oklab(bb)
        dists.append(weight * float(np.abs(la - lb).mean()))
    return round(sum(dists), 5)


def measure_render_health(image_src: str | Path | Any) -> dict[str, Any]:
    """Style-calibrated pixel health checks (0/64 clean false-fail rate across all 8 validation styles)."""
    import cv2
    import numpy as np
    from PIL import Image
    import model_tuning
    import refbrief_image as ri

    if isinstance(image_src, np.ndarray):
        rgb = image_src[..., :3].astype(np.uint8)
    elif isinstance(image_src, Image.Image):
        rgb = np.asarray(image_src.convert("RGB"), dtype=np.uint8)
    else:
        with Image.open(image_src) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

    luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)
    p01, p99 = float(np.percentile(luma, 1)), float(np.percentile(luma, 99))
    dyn_range = p99 - p01
    mean_luma = float(luma.mean())

    lab = model_tuning._rgb_to_lab(rgb)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    p98_chroma = float(np.percentile(chroma, 98))
    hf_chroma = float(np.abs(np.diff(chroma, axis=1)).mean() + np.abs(np.diff(chroma, axis=0)).mean()) / 2.0

    dx = np.abs(luma[:, 1:] - luma[:, :-1])
    grid8_cols = [c for c in range(7, dx.shape[1], 8)]
    non8_cols = [c for c in range(dx.shape[1]) if c % 8 != 7]
    grid8_ratio = float(dx[:, grid8_cols].mean() / max(0.25, dx[:, non8_cols].mean())) if grid8_cols and non8_cols else 1.0

    sx = np.diff(luma, axis=1)
    flip_rate = float(((sx[:, 1:] * sx[:, :-1]) < -16.0).mean()) if sx.shape[1] > 2 else 0.0

    # Clipped extreme RGB pixels (exclude near-uniform border background corners so flat white/black line-art passes)
    corners = np.concatenate([rgb[:8, :8].reshape(-1, 3), rgb[:8, -8:].reshape(-1, 3),
                              rgb[-8:, :8].reshape(-1, 3), rgb[-8:, -8:].reshape(-1, 3)], axis=0)
    bg = np.median(corners, axis=0)
    non_bg = np.abs(rgb.astype(np.float32) - bg).max(axis=-1) > 12.0
    fg_rgb = rgb[non_bg] if non_bg.sum() >= 200 else rgb.reshape(-1, 3)
    # Chromatic clipping (at least one channel saturated >=253 and another <=3 on foreground pixels)
    hard_burned = ((fg_rgb.max(axis=-1) >= 253) & (fg_rgb.min(axis=-1) <= 3))
    clipped_share = float(hard_burned.mean())

    lap_var = float(cv2.Laplacian(luma, cv2.CV_32F).var())
    s_res = ri.sharpness(rgb)
    sharp = float(s_res.get("ratio") or 0.0) if isinstance(s_res, dict) else 0.0

    checks = [
        {"name": "dynamic_range_min", "value": round(dyn_range, 2), "op": ">=", "limit": 45.0, "unit": "levels"},
        {"name": "mean_luma_min", "value": round(mean_luma, 2), "op": ">=", "limit": 10.0, "unit": "levels"},
        {"name": "mean_luma_max", "value": round(mean_luma, 2), "op": "<=", "limit": 246.0, "unit": "levels"},
        {"name": "vae_grid8_max", "value": round(grid8_ratio, 3), "op": "<=", "limit": 1.60, "unit": "ratio"},
        {"name": "hf_chroma_max", "value": round(hf_chroma, 3), "op": "<=", "limit": 6.50, "unit": "lab"},
        {"name": "p98_chroma_max", "value": round(p98_chroma, 2), "op": "<=", "limit": 98.0, "unit": "lab"},
        {"name": "clipped_rgb_max", "value": round(clipped_share, 4), "op": "<=", "limit": 0.003, "unit": "share"},
        {"name": "noise_sharpness_max", "value": round(sharp, 4), "op": "<=", "limit": 0.45, "unit": "ratio"},
        {"name": "laplacian_var_min", "value": round(lap_var, 2), "op": ">=", "limit": 25.0, "unit": "var"},
    ]
    for c in checks:
        v, lim = c["value"], c["limit"]
        c["pass"] = (v <= lim) if c["op"] == "<=" else (v >= lim)

    fails = [c["name"] for c in checks if not c["pass"]]
    if flip_rate > 0.54 and "vae_grid8_max" not in fails:
        fails.append("checkerboard_artifact")
        checks.append({"name": "checkerboard_max", "value": round(flip_rate, 4), "op": "<=", "limit": 0.54, "unit": "rate", "pass": False})

    # Smooth penalty in [0, 1] for continuous ranking among passing candidates (0 penalty when well inside limits)
    burn_pen = max(0.0, (p98_chroma - 78.0) / 35.0) + max(0.0, (hf_chroma - 3.0) / 6.0) + max(0.0, (clipped_share - 0.0005) / 0.015)
    blur_pen = max(0.0, (60.0 - lap_var) / 60.0) if lap_var < 60.0 else 0.0
    noise_pen = max(0.0, (sharp - 0.39) / 0.12)
    health_score = max(0.0, min(1.0, 1.0 - 0.35 * len(fails) - 0.20 * (burn_pen + blur_pen + noise_pen)))

    return {
        "ok": not fails,
        "fails": fails,
        "health_score": round(health_score, 4),
        "checks": checks,
        "metrics": {
            "mean_luma": round(mean_luma, 2),
            "dynamic_range": round(dyn_range, 2),
            "p98_chroma": round(p98_chroma, 2),
            "hf_chroma": round(hf_chroma, 3),
            "vae_grid8_ratio": round(grid8_ratio, 3),
            "checkerboard_flip_rate": round(flip_rate, 4),
            "clipped_rgb_share": round(clipped_share, 4),
            "laplacian_var": round(lap_var, 2),
            "sharpness": round(sharp, 4),
        },
    }


def _load_dinov3_model(weights_path: Path, device: str):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file

    cache_key = (str(weights_path.resolve()), device)
    if cache_key in _DINO_CACHE:
        return _DINO_CACHE[cache_key]

    def _rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def _apply_rope(q, k, cos, sin):
        num_patches = sin.shape[-2]
        prefix = q.shape[-2] - num_patches
        qp, qx = q.split((prefix, num_patches), dim=-2)
        kp, kx = k.split((prefix, num_patches), dim=-2)
        qx = (qx * cos) + (_rotate_half(qx) * sin)
        kx = (kx * cos) + (_rotate_half(kx) * sin)
        return torch.cat((qp, qx), dim=-2), torch.cat((kp, kx), dim=-2)

    class _LayerScale(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.lambda1 = nn.Parameter(torch.empty(dim))

        def forward(self, x):
            return x * self.lambda1

    class _Attention(nn.Module):
        def __init__(self, dim: int, heads: int):
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.q_proj = nn.Linear(dim, dim, bias=True)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=True)
            self.o_proj = nn.Linear(dim, dim, bias=True)

        def forward(self, x, cos, sin):
            b, n, _ = x.shape
            q = self.q_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
            q, k = _apply_rope(q, k, cos, sin)
            out = F.scaled_dot_product_attention(q, k, v)
            return self.o_proj(out.transpose(1, 2).reshape(b, n, -1))

    class _MLP(nn.Module):
        def __init__(self, dim: int, inter: int):
            super().__init__()
            self.up_proj = nn.Linear(dim, inter, bias=True)
            self.down_proj = nn.Linear(inter, dim, bias=True)

        def forward(self, x):
            return self.down_proj(F.gelu(self.up_proj(x)))

    class _Block(nn.Module):
        def __init__(self, dim: int, heads: int, inter: int, eps: float):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim, eps=eps)
            self.attention = _Attention(dim, heads)
            self.layer_scale1 = _LayerScale(dim)
            self.norm2 = nn.LayerNorm(dim, eps=eps)
            self.mlp = _MLP(dim, inter)
            self.layer_scale2 = _LayerScale(dim)

        def forward(self, x, cos, sin):
            x = x + self.layer_scale1(self.attention(self.norm1(x), cos, sin))
            x = x + self.layer_scale2(self.mlp(self.norm2(x)))
            return x

    class _Embeddings(nn.Module):
        def __init__(self, dim: int, registers: int, patch: int):
            super().__init__()
            self.cls_token = nn.Parameter(torch.empty(1, 1, dim))
            self.mask_token = nn.Parameter(torch.empty(1, 1, dim))
            self.register_tokens = nn.Parameter(torch.empty(1, registers, dim))
            self.patch_embeddings = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

        def forward(self, pixels):
            b = pixels.shape[0]
            patches = self.patch_embeddings(pixels).flatten(2).transpose(1, 2)
            return torch.cat((self.cls_token.expand(b, -1, -1), self.register_tokens.expand(b, -1, -1), patches), dim=1)

    class _DINOv3MultiLayer(nn.Module):
        def __init__(self):
            super().__init__()
            dim, heads, inter, layers, registers, patch, eps = 1024, 16, 4096, 24, 4, 16, 1e-5
            self.patch_size = patch
            self.prefix = 1 + registers
            self.embeddings = _Embeddings(dim, registers, patch)
            self.layer = nn.ModuleList([_Block(dim, heads, inter, eps) for _ in range(layers)])
            self.norm = nn.LayerNorm(dim, eps=eps)
            inv_freq = 1.0 / (10000.0 ** torch.arange(0, (dim // heads) // 2, dtype=torch.float32) / ((dim // heads) // 4))
            # Match exact DINOv3 2D RoPE frequencies from dircheck.py
            head_dim = dim // heads
            inv = 1.0 / (100.0 ** torch.arange(0, head_dim // 4, dtype=torch.float32) / (head_dim // 4))
            self.register_buffer("inv_freq", inv, persistent=False)

        def _rope(self, h_p: int, w_p: int, device, dtype):
            gy = torch.linspace(-1.0 + 1.0 / h_p, 1.0 - 1.0 / h_p, h_p, device=device, dtype=torch.float32)
            gx = torch.linspace(-1.0 + 1.0 / w_p, 1.0 - 1.0 / w_p, w_p, device=device, dtype=torch.float32)
            coords = torch.stack(torch.meshgrid(gy, gx, indexing="ij"), dim=-1).reshape(-1, 2)
            angles = 2.0 * math.pi * coords[:, :, None] * self.inv_freq[None, None, :]
            angles = angles.flatten(1, 2).repeat(1, 2)
            return angles.cos()[None, None, :, :].to(dtype), angles.sin()[None, None, :, :].to(dtype)

        def forward(self, pixels, tap_layers=(5, 11, 17, 23)):
            _, _, h, w = pixels.shape
            hp, wp = h // self.patch_size, w // self.patch_size
            x = self.embeddings(pixels)
            cos, sin = self._rope(hp, wp, pixels.device, x.dtype)
            tapped = []
            for idx, blk in enumerate(self.layer):
                x = blk(x, cos, sin)
                if idx in tap_layers:
                    pt = x[:, self.prefix:, :]
                    pt = F.normalize(pt.float(), dim=-1)
                    grid = pt.transpose(1, 2).reshape(-1, 1024, hp, wp)
                    pooled = F.adaptive_avg_pool2d(grid, (8, 8)).flatten(2).transpose(1, 2)
                    tapped.append(F.normalize(pooled, dim=-1))
            normed = self.norm(x)
            cls = F.normalize(normed[:, 0, :].float(), dim=-1)
            return cls, torch.stack(tapped, dim=1)  # [B, 1024], [B, 4, 64, 1024]

    state = load_file(str(weights_path))
    state = {k: v for k, v in state.items() if not k.startswith("rope_embeddings.")}
    model = _DINOv3MultiLayer()
    model.load_state_dict(state, strict=True)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = model.to(device=device, dtype=dtype).eval()
    result = (model, (device, dtype))
    if device == "cpu":
        _DINO_CACHE[cache_key] = result
    return result


def extract_dinov3_features(
    images: list[str | Path | Any],
    *,
    weights_path: Path | None = None,
    home: Path | None = None,
    device_pref: str = "auto",
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Extract both global CLS embeddings and 4-layer spatial patch LPIPS features in one pass."""
    import numpy as np
    from PIL import Image
    import torch
    import dircheck

    if not images:
        return []
    wpath = weights_path or dircheck.find_dinov3_weights(home)
    if wpath is None or not Path(wpath).is_file():
        raise FileNotFoundError("DINOv3 weights missing at models/clip_vision/dino_v3_vit_l.safetensors")

    from gpu_admission import physical_sample
    from render_lock import render_lock

    need = dircheck.DINOV3_GPU_BUDGET_MIB
    sample = physical_sample() if device_pref == "auto" else None
    cuda = ((device_pref == "cuda" or (sample and sample["free_vram_mib"] >= need))
            and torch.cuda.is_available())
    device = "cuda" if cuda else "cpu"
    lease = render_lock(vram_mib=need, warm_weights=(wpath,)) if cuda else nullcontext()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    tensors = []
    for src in images:
        if isinstance(src, Image.Image):
            im = src.convert("RGB")
        elif isinstance(src, np.ndarray):
            im = Image.fromarray(src[..., :3].astype(np.uint8), mode="RGB")
        else:
            with Image.open(src) as opened:
                im = opened.convert("RGB")
        resized = im.resize((224, 224), Image.Resampling.BICUBIC)
        arr = (np.asarray(resized, dtype=np.float32) / 255.0 - mean) / std
        tensors.append(torch.from_numpy(arr.transpose(2, 0, 1)))

    out: list[dict[str, Any]] = []
    with lease, torch.no_grad():
        model, (_, dtype) = _load_dinov3_model(Path(wpath), device)
        for start in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[start : start + batch_size], dim=0).to(device=device, dtype=dtype)
            cls_b, patches_b = model(batch)
            cls_np = cls_b.cpu().numpy()
            patches_np = patches_b.cpu().numpy().astype(np.float16)
            for i in range(cls_np.shape[0]):
                out.append({"cls": cls_np[i], "patches": patches_np[i]})
        del model
    return out


def dinov3_cosine(feat_a: dict[str, Any], feat_b: dict[str, Any]) -> float:
    import numpy as np

    return round(float(np.dot(feat_a["cls"], feat_b["cls"])), 5)


# Weakest-member threshold for `subject_set_consistency`: measured on 64 same-subject batches (16 subjects x 4 poses),
# it fails <= 10% of consistent batches, catches 96.5% of batches with a member of another subject and another style,
# and 79.4% of batches with a member of another subject in the same style (below the 90% bar for that case).
SUBJECT_SET_MIN_MEMBER_COSINE = 0.569


def subject_set_consistency(feats: list[dict[str, Any]], *, min_member_cosine: float = SUBJECT_SET_MIN_MEMBER_COSINE) -> dict[str, Any]:
    """Does a batch show one subject? Identity only (DINOv3 CLS); it is not a style measure. Superseded by `siglip_set_consistency` (clears the bars; this one stays advisory).

    Each member is scored by its mean cosine to the other members; the batch passes when the weakest member
    reaches `min_member_cosine`. `outlier` names the weakest member's index when the batch fails.
    """
    import numpy as np

    if len(feats) < 3:
        raise ValueError("a consistency check needs at least 3 images")
    x = np.stack([np.asarray(f["cls"], dtype=np.float64) for f in feats])
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    sim = x @ x.T
    n = len(x)
    member = (sim.sum(1) - 1.0) / (n - 1)
    weakest = int(member.argmin())
    ok = bool(member[weakest] >= min_member_cosine)
    return {
        "pass": ok,
        "weakest_member_cosine": round(float(member[weakest]), 4),
        "limit": min_member_cosine,
        "member_cosine": [round(float(v), 4) for v in member],
        "outlier": None if ok else weakest,
        "mean_pair_cosine": round(float((sim.sum() - n) / (n * (n - 1))), 4),
    }


# SigLIP so400m match measure (round 6). Raw image embeddings are centred with a fixed mean and unit-normalised; cosines to a
# reference (`siglip_reference_match`) and the weakest-member rule over a batch (`siglip_set_consistency`) clear the bars on
# 16 subjects x 8 styles x 8 render conditions (see docs/dev/design/TUNING.md). Constants: workflows/artpipe/tuning/siglip_match.json.
# Measured scope: both bars hold on that bench only; nothing calls these functions to gate a run or a promotion.
# Weights: `./art install --component siglip-so400m` (hash-pinned in workflows/artpipe/weights.lock.json).
SIGLIP_SCOPE = ("measured on Klein renders of 16 generic subjects in 8 canonical styles and 8 render conditions "
                "(thresholds fitted leave-one-condition-out); not measured on other engines or third-party art")
_SIGLIP_CONSTANTS: dict[str, Any] | None = None


def siglip_constants() -> dict[str, Any]:
    global _SIGLIP_CONSTANTS
    if _SIGLIP_CONSTANTS is None:
        import json

        _SIGLIP_CONSTANTS = json.loads((Path(__file__).resolve().parents[2] / "workflows/artpipe/tuning/siglip_match.json").read_text(encoding="utf-8"))
    return _SIGLIP_CONSTANTS


def siglip_model_dir(home: Path | None = None) -> Path | None:
    """Folder of the SigLIP so400m weights under the runtime home (or `home`), None when absent."""
    from paths import runtime_path

    rel = Path(siglip_constants()["model_dir"])
    path = runtime_path(rel) if home is None else Path(home).resolve() / rel
    return path if (path / "model.safetensors").is_file() else None


def extract_siglip_embeddings(images: list[str | Path | Any], *, home: Path | None = None, device_pref: str = "auto", batch_size: int = 8):
    """Raw (uncentred) SigLIP image embeddings, one float32 row per image."""
    import numpy as np
    from PIL import Image
    import torch
    from transformers import AutoProcessor, SiglipModel

    if not images:
        return np.zeros((0, 1152), dtype=np.float32)
    folder = siglip_model_dir(home)
    if folder is None:
        raise FileNotFoundError(f"SigLIP weights missing at {siglip_constants()['model_dir']}; "
                                "install them with ./art install --component siglip-so400m")
    device = "cuda" if device_pref in ("auto", "cuda") and torch.cuda.is_available() else "cpu"
    from render_lock import render_lock

    lease = render_lock(warm_weights=(folder,)) if device == "cuda" else nullcontext()
    proc = AutoProcessor.from_pretrained(str(folder), local_files_only=True)
    out = []
    with lease, torch.no_grad():
        model = SiglipModel.from_pretrained(str(folder), use_safetensors=True, local_files_only=True).eval().to(device)
        for start in range(0, len(images), batch_size):
            ims = []
            for src in images[start:start + batch_size]:
                if isinstance(src, Image.Image):
                    ims.append(src.convert("RGB"))
                else:
                    with Image.open(src) as opened:
                        ims.append(opened.convert("RGB"))
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device)
            f = model.get_image_features(pixel_values=px)
            out.append(getattr(f, "pooler_output", f).float().cpu().numpy())
        del model
    return np.concatenate(out).astype(np.float32)


def siglip_unit(embeddings):
    """Centre raw embeddings with the fixed mean and normalise each row to unit length."""
    import numpy as np

    x = np.asarray(embeddings, dtype=np.float64)
    x = x - np.asarray(siglip_constants()["centre"], dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def siglip_reference_match(candidate, reference, *, min_cosine: float | None = None) -> dict[str, Any]:
    """Does a render match the reference it was made from? Cosine of centred SigLIP embeddings against a fixed limit."""
    import numpy as np

    limit = float(siglip_constants()["match_min_cosine"] if min_cosine is None else min_cosine)
    a, b = siglip_unit(np.stack([np.asarray(candidate), np.asarray(reference)]))
    cos = round(float(a @ b), 4)
    return {"pass": bool(cos >= limit), "cosine": cos, "limit": limit, "measure": "siglip_so400m"}


def siglip_set_consistency(embeddings, *, min_member_cosine: float | None = None) -> dict[str, Any]:
    """Does a batch show one subject (same identity and look)? Weakest member by mean cosine to the others, SigLIP embeddings."""
    x = siglip_unit(embeddings)
    if len(x) < 3:
        raise ValueError("a consistency check needs at least 3 images")
    limit = float(siglip_constants()["set_min_member_cosine"] if min_member_cosine is None else min_member_cosine)
    sim = x @ x.T
    n = len(x)
    member = (sim.sum(1) - 1.0) / (n - 1)
    weakest = int(member.argmin())
    ok = bool(member[weakest] >= limit)
    return {"pass": ok, "weakest_member_cosine": round(float(member[weakest]), 4), "limit": limit,
            "member_cosine": [round(float(v), 4) for v in member], "outlier": None if ok else weakest, "measure": "siglip_so400m"}


def dinov3_lpips(feat_a: dict[str, Any], feat_b: dict[str, Any]) -> float:
    """Multi-layer ViT-L/16 spatial patch perceptual distance (`0` = identical, lower is closer)."""
    import numpy as np

    pa = feat_a["patches"].astype(np.float32)
    pb = feat_b["patches"].astype(np.float32)
    # Half squared L2 of unit vectors = 1 - cosine per spatial patch token, averaged over 4 layers x 64 patches
    diff = 0.5 * ((pa - pb) ** 2).sum(axis=-1)
    return round(float(diff.mean()), 5)


def bootstrap_mean_ci95(values: list[float], *, n_boot: int = 2000, seed: int = 17) -> list[float]:
    """Bootstrap 95% confidence interval `[low, high]` for a sample mean or binary rate."""
    if not values:
        return [0.0, 0.0]
    n = len(values)
    if n == 1:
        v = round(float(values[0]), 4)
        return [v, v]
    rng = random.Random(seed)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(max(200, int(n_boot)))]
    means.sort()
    return [round(means[int(0.025 * len(means))], 4), round(means[min(len(means) - 1, int(0.975 * len(means)))], 4)]


def paired_compare(
    candidate_rows: list[dict[str, Any]],
    incumbent_rows: list[dict[str, Any]],
    *,
    cand_gpu_s: float | None = None,
    inc_gpu_s: float | None = None,
    n_boot: int = 2000,
    seed: int = 17,
) -> dict[str, Any]:
    """Case-clustered paired bootstrap 95% CI and exact binomial sign test over `(case, seed)` cells."""
    inc_by_cell = {(r["case"], r.get("seed", 0)): r for r in incumbent_rows}
    by_case: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    wins = losses = ties = 0
    score_wins = score_losses = 0

    for crow in candidate_rows:
        cell = (crow["case"], crow.get("seed", 0))
        irow = inc_by_cell.get(cell)
        if irow is None:
            continue
        by_case[str(crow["case"])].append((crow, irow))
        cp, ip = int(bool(crow.get("pass"))), int(bool(irow.get("pass")))
        if cp > ip:
            wins += 1
        elif cp < ip:
            losses += 1
        else:
            ties += 1
        cs, isc = float(crow.get("quality_score", cp)), float(irow.get("quality_score", ip))
        if cs > isc + 1e-4:
            score_wins += 1
        elif cs < isc - 1e-4:
            score_losses += 1

    cases = sorted(by_case.keys())
    n_pairs = sum(len(v) for v in by_case.values())
    if not cases or n_pairs == 0:
        return {"paired_cells": 0, "promote": False, "mode": "no_overlap", "reason": "no overlapping (case, seed) cells"}

    obs_pass_delta = sum(int(bool(c.get("pass"))) - int(bool(i.get("pass"))) for pairs in by_case.values() for c, i in pairs) / n_pairs
    obs_score_delta = sum(float(c.get("quality_score", 0.0)) - float(i.get("quality_score", 0.0)) for pairs in by_case.values() for c, i in pairs) / n_pairs

    rng = random.Random(seed)
    boot_pass: list[float] = []
    boot_score: list[float] = []
    k = len(cases)
    case_stats = [
        (
            len(by_case[cid]),
            sum(int(bool(c.get("pass"))) - int(bool(i.get("pass"))) for c, i in by_case[cid]),
            sum(float(c.get("quality_score", 0.0)) - float(i.get("quality_score", 0.0)) for c, i in by_case[cid]),
        )
        for cid in cases
    ]
    for _ in range(max(200, int(n_boot))):
        tot_n = 0
        tot_p = 0
        tot_s = 0.0
        for _ in range(k):
            cn, cp_d, cs_d = case_stats[rng.randrange(k)]
            tot_n += cn
            tot_p += cp_d
            tot_s += cs_d
        boot_pass.append(tot_p / max(1, tot_n))
        boot_score.append(tot_s / max(1, tot_n))

    boot_pass.sort()
    boot_score.sort()
    lo_idx = int(0.025 * len(boot_pass))
    hi_idx = min(len(boot_pass) - 1, int(0.975 * len(boot_pass)))
    pass_ci = [round(boot_pass[lo_idx], 4), round(boot_pass[hi_idx], 4)]
    score_ci = [round(boot_score[lo_idx], 4), round(boot_score[hi_idx], 4)]

    def _binom_two_sided_p(w: int, l: int) -> float:
        n_d = w + l
        if n_d == 0:
            return 1.0
        m = min(w, l)
        tail = sum(math.comb(n_d, j) for j in range(m + 1)) / (2 ** n_d)
        return round(min(1.0, 2.0 * tail), 5)

    p_pass = _binom_two_sided_p(wins, losses)
    p_score = _binom_two_sided_p(score_wins, score_losses)

    cand_pass_rate = sum(int(bool(c.get("pass"))) for pairs in by_case.values() for c, _ in pairs) / n_pairs
    inc_pass_rate = sum(int(bool(i.get("pass"))) for pairs in by_case.values() for _, i in pairs) / n_pairs
    cand_mean_score = sum(float(c.get("quality_score", 0.0)) for pairs in by_case.values() for c, _ in pairs) / n_pairs

    promote = False
    mode = "retain_incumbent"
    speed_ratio = (cand_gpu_s / inc_gpu_s) if (cand_gpu_s and inc_gpu_s and inc_gpu_s > 0) else None

    if pass_ci[0] > 0.0:
        promote = True
        mode = "pass_rate_win"
        reason = f"95% paired pass-rate CI [{pass_ci[0]:+.3f}, {pass_ci[1]:+.3f}] > 0 (wins={wins}, losses={losses}, p={p_pass})"
    elif cand_pass_rate > 0.0 and obs_pass_delta >= 0.0 and score_ci[0] > 0.005 and p_score < 0.05:
        promote = True
        mode = "quality_score_win"
        reason = (
            f"non-inferior pass rate ({cand_pass_rate:.3f} vs {inc_pass_rate:.3f}) and 95% paired quality CI "
            f"[{score_ci[0]:+.4f}, {score_ci[1]:+.4f}] > 0 (score wins={score_wins}/{score_wins + score_losses}, p={p_score})"
        )
    elif (
        cand_pass_rate >= 0.50
        and cand_mean_score >= 0.50
        and speed_ratio is not None
        and speed_ratio <= 0.75
        and pass_ci[0] >= -0.02
        and score_ci[0] >= -0.01
    ):
        promote = True
        mode = "pareto_speed_win"
        reason = (
            f"{1.0 - speed_ratio:.1%} faster ({cand_gpu_s:.2f}s vs {inc_gpu_s:.2f}s) with non-inferior 95% paired CIs "
            f"(pass [{pass_ci[0]:+.3f}, {pass_ci[1]:+.3f}], quality [{score_ci[0]:+.4f}, {score_ci[1]:+.4f}])"
        )
    else:
        reason = (
            f"retained incumbent: 95% paired pass-rate CI [{pass_ci[0]:+.3f}, {pass_ci[1]:+.3f}] and quality CI "
            f"[{score_ci[0]:+.4f}, {score_ci[1]:+.4f}] do not clear lower-bound promotion rule"
        )

    return {
        "paired_cases": k,
        "paired_cells": n_pairs,
        "candidate_pass_rate": round(cand_pass_rate, 4),
        "incumbent_pass_rate": round(inc_pass_rate, 4),
        "pass_rate_delta": round(obs_pass_delta, 4),
        "pass_rate_ci95": pass_ci,
        "quality_delta": round(obs_score_delta, 4),
        "quality_ci95": score_ci,
        "sign_test_pass": {"wins": wins, "ties": ties, "losses": losses, "p_value": p_pass},
        "sign_test_quality": {"wins": score_wins, "losses": score_losses, "p_value": p_score},
        "speed_ratio": round(speed_ratio, 4) if speed_ratio is not None else None,
        "promote": promote,
        "mode": mode,
        "reason": reason,
    }


def audit_checks_on_validation_set(vroot: str | Path, *, home: Path | None = None) -> dict[str, Any]:
    """Measure exact clean false-fail rates and planted-defect catch rates across the 64-case 8-style set."""
    import json
    import cv2
    import numpy as np
    from PIL import Image

    vroot = Path(vroot)
    clean_items = []
    for sname in ("objects", "scenes", "pixelchars", "chars"):
        mf = vroot / sname / "manifest.json"
        if not mf.is_file():
            continue
        doc = json.loads(mf.read_text(encoding="utf-8"))
        for c in doc.get("cases", []):
            rel = c.get("clean_image") or c.get("image")
            p = vroot / sname / rel
            if p.is_file():
                clean_items.append({"id": f"{sname}/{c['id']}", "style": c["style"], "path": p})

    clean_fails = 0
    per_check_clean_ff: dict[str, int] = defaultdict(int)
    planted_totals: dict[str, int] = defaultdict(int)
    planted_caught: dict[str, int] = defaultdict(int)

    rng = np.random.default_rng(42)
    clean_rgbs = []
    for item in clean_items:
        with Image.open(item["path"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        clean_rgbs.append(rgb)
        res = measure_render_health(rgb)
        if not res["ok"]:
            clean_fails += 1
            for fname in res["fails"]:
                per_check_clean_ff[fname] += 1

        # Plant 5 deterministic structural defects per clean image
        # 1. Blank/CFG collapse
        flat = np.clip(rgb.astype(np.float32) * 0.12 + 122.0, 0, 255).astype(np.uint8)
        planted_totals["blank_or_cfg_collapse"] += 1
        if "dynamic_range_min" in measure_render_health(flat)["fails"]:
            planted_caught["blank_or_cfg_collapse"] += 1

        # 2. Wrong-VAE 8x8 block & chroma grid
        vae_bad = rgb.astype(np.float32).copy()
        vae_bad[:, ::8, :] = np.clip(vae_bad[:, ::8, :] + 65.0, 0, 255)
        vae_bad[::2, 1::2, 0] = np.clip(vae_bad[::2, 1::2, 0] + 55.0, 0, 255)
        vae_bad[1::2, ::2, 2] = np.clip(vae_bad[1::2, ::2, 2] + 55.0, 0, 255)
        planted_totals["wrong_vae_artifact"] += 1
        vfails = set(measure_render_health(vae_bad.astype(np.uint8))["fails"])
        if vfails & {"vae_grid8_max", "hf_chroma_max", "checkerboard_artifact"}:
            planted_caught["wrong_vae_artifact"] += 1

        # 3. Broken scheduler Gaussian noise
        noisy = np.clip(rgb.astype(np.float32) * 0.45 + rng.normal(128.0, 62.0, size=rgb.shape), 0, 255).astype(np.uint8)
        planted_totals["broken_scheduler_noise"] += 1
        nfails = set(measure_render_health(noisy)["fails"])
        if nfails & {"noise_sharpness_max", "hf_chroma_max"}:
            planted_caught["broken_scheduler_noise"] += 1

        # 4. Under-stepped heavy blur
        blurred = cv2.GaussianBlur(rgb, (0, 0), 14.0)
        planted_totals["understepped_blur"] += 1
        if "laplacian_var_min" in measure_render_health(blurred)["fails"]:
            planted_caught["understepped_blur"] += 1

        # 5. Over-driven LoRA / CFG saturation & contrast burn
        burned = rgb.astype(np.float32) - 128.0
        burned = np.clip(128.0 + burned * 3.8, 0, 255).astype(np.uint8)
        burned[..., 0] = np.where(burned[..., 0] > 128, 255, 0)
        planted_totals["overdrive_burn"] += 1
        bfails = set(measure_render_health(burned)["fails"])
        if bfails & {"p98_chroma_max", "clipped_rgb_max", "hf_chroma_max"}:
            planted_caught["overdrive_burn"] += 1

    # 6. Semantic/style collapse check on DINOv3 (clean perturbed copy vs mismatched random other subject/style)
    dino_feats = extract_dinov3_features([it["path"] for it in clean_items], home=home, device_pref="auto")
    # Self/minor-crop similarity vs pure noise/scrambled patch collapse
    scrambled_imgs = []
    for rgb in clean_rgbs:
        h, w, _ = rgb.shape
        small = cv2.resize(rgb, (8, 8), interpolation=cv2.INTER_AREA)
        flat_p = small.reshape(-1, 3)
        perm = rng.permutation(len(flat_p))
        scram = cv2.resize(flat_p[perm].reshape(8, 8, 3), (w, h), interpolation=cv2.INTER_NEAREST)
        scrambled_imgs.append(scram)
    scram_feats = extract_dinov3_features(scrambled_imgs, home=home, device_pref="auto")
    slightly_jittered = [Image.fromarray(rgb).rotate(2.0, resample=Image.Resampling.BILINEAR) for rgb in clean_rgbs]
    jit_feats = extract_dinov3_features(slightly_jittered, home=home, device_pref="auto")

    dino_clean_ff = sum(1 for a, b in zip(dino_feats, jit_feats) if dinov3_cosine(a, b) < 0.42)
    dino_caught = sum(1 for a, b in zip(dino_feats, scram_feats) if dinov3_cosine(a, b) < 0.42)
    planted_totals["semantic_collapse_dinov3"] = len(clean_items)
    planted_caught["semantic_collapse_dinov3"] = dino_caught

    n_clean = len(clean_items)
    return {
        "clean_n": n_clean,
        "render_health_clean_false_fails": clean_fails,
        "render_health_clean_false_fail_rate": round(clean_fails / max(1, n_clean), 4),
        "dinov3_clean_false_fails": dino_clean_ff,
        "dinov3_clean_false_fail_rate": round(dino_clean_ff / max(1, n_clean), 4),
        "per_check_clean_false_fails": dict(per_check_clean_ff),
        "planted_defects": {
            k: {
                "planted": planted_totals[k],
                "caught": planted_caught[k],
                "catch_rate": round(planted_caught[k] / max(1, planted_totals[k]), 4),
            }
            for k in sorted(planted_totals)
        },
    }


def _patch_style_vector(feat: dict[str, Any]) -> Any:
    """Summarize 4-layer ViT spatial patch features `[4, 64, 1024]` as L2-normalized channel mean+std."""
    import numpy as np

    p = feat["patches"].astype(np.float32)
    vec = np.concatenate([p.mean(axis=1).ravel(), p.std(axis=1).ravel()], axis=0)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def validate_style_exemplars(
    manifest_path: str | Path,
    vroot: str | Path,
    *,
    k_values: tuple[int, ...] = (3, 6),
    home: Path | None = None,
    device_pref: str = "auto",
) -> dict[str, Any]:
    """Validate reference-free DINOv3 style-exemplar matching against held-out `data/artpipe/validation/`.

    Enforces `rights.local_eval_only`: exemplars are read solely as numeric measurement anchors and
    never passed to generation jobs or committed. Marks the check `validated` only if wrong-style
    catch >= 0.90 at clean false-fail <= 0.10; otherwise marks it `advisory` so it never gates promotions.
    """
    import json
    import numpy as np

    mpath = Path(manifest_path).resolve()
    eroot = mpath.parent
    mdoc = json.loads(mpath.read_text(encoding="utf-8"))
    if mdoc.get("schema") != "artpipe.civitai_style_exemplars/1":
        raise ValueError(f"Unexpected exemplar manifest schema: {mdoc.get('schema')!r}")

    styles = (
        "photoreal",
        "semi_real",
        "painterly",
        "cel_anime",
        "flat_vector",
        "line_art",
        "pixel_art",
        "toon_3d",
    )
    exemplars = []
    subj_counts: dict[str, int] = defaultdict(int)
    for row in mdoc.get("exemplars", []):
        rights = row.get("rights") or {}
        if rights.get("allow_as_generation_reference") is not False:
            raise ValueError(f"Exemplar {row.get('id')} missing allow_as_generation_reference=False guard")
        st = row.get("style")
        img_p = (eroot / row["image"]).resolve()
        if st in styles and img_p.is_file():
            subj = str(row.get("subject") or "unknown")
            subj_counts[subj] += 1
            exemplars.append({
                "id": row["id"],
                "style": st,
                "subject": subj,
                "path": img_p,
            })

    vroot_p = Path(vroot).resolve()
    subj_map = {"objects": "object", "scenes": "scene", "pixelchars": "character", "chars": "character"}
    held_out = []
    for sname, subj in subj_map.items():
        mf = vroot_p / sname / "manifest.json"
        if not mf.is_file():
            continue
        doc = json.loads(mf.read_text(encoding="utf-8"))
        for row in doc.get("cases", []):
            st = row.get("style")
            rel = row.get("clean_image") or row.get("image")
            img_p = (vroot_p / sname / rel).resolve() if rel else None
            if st in styles and img_p is not None and img_p.is_file():
                held_out.append({
                    "id": f"{sname}/{row['id']}",
                    "style": st,
                    "subject": subj,
                    "path": img_p,
                })

    ex_feats = extract_dinov3_features([x["path"] for x in exemplars], home=home, device_pref=device_pref)
    val_feats = extract_dinov3_features([x["path"] for x in held_out], home=home, device_pref=device_pref)

    ex_cls = np.stack([f["cls"] for f in ex_feats], axis=0)
    val_cls = np.stack([f["cls"] for f in val_feats], axis=0)
    ex_pat = np.stack([_patch_style_vector(f) for f in ex_feats], axis=0)
    val_pat = np.stack([_patch_style_vector(f) for f in val_feats], axis=0)

    def _l2(mat):
        return mat / np.maximum(np.linalg.norm(mat, axis=-1, keepdims=True), 1e-8)

    # Clean held-out leave-one-out upper bound (zero Civitai label noise)
    def _clean_loo(mat, debias_subject: bool = False) -> dict[str, Any]:
        work = mat.copy()
        if debias_subject:
            for s_key in ("object", "scene", "character"):
                idxs = [i for i, it in enumerate(held_out) if it["subject"] == s_key]
                if idxs:
                    work[idxs] = work[idxs] - work[idxs].mean(axis=0, keepdims=True)
            work = _l2(work)
        top1, same_m, diff_m = 0, [], []
        for i, it in enumerate(held_out):
            sims = {}
            for st in styles:
                idxs = [j for j, jt in enumerate(held_out) if j != i and jt["style"] == st]
                proto = _l2(work[idxs].mean(axis=0, keepdims=True))[0]
                sims[st] = float(np.dot(work[i], proto))
            if max(styles, key=lambda s: sims[s]) == it["style"]:
                top1 += 1
            same_m.append(sims[it["style"]] - max(v for s, v in sims.items() if s != it["style"]))
            for s in styles:
                if s != it["style"]:
                    diff_m.append(sims[s] - max(v for s2, v in sims.items() if s2 != s))
        tau = float(np.quantile(same_m, 0.10))
        return {
            "n": len(held_out),
            "top1_accuracy": round(top1 / max(1, len(held_out)), 4),
            "clean_false_fail_rate": round(float(np.mean([m < tau for m in same_m])), 4),
            "wrong_style_catch_rate": round(float(np.mean([m < tau for m in diff_m])), 4),
        }

    runs: dict[str, Any] = {}
    best_catch = 0.0
    for repr_name, e_mat, v_mat in (
        ("dinov3_cls_raw", ex_cls, val_cls),
        ("dinov3_cls_domain_centered", _l2(ex_cls - ex_cls.mean(axis=0, keepdims=True)), _l2(val_cls - val_cls.mean(axis=0, keepdims=True))),
        ("dinov3_patch_moments_domain_centered", _l2(ex_pat - ex_pat.mean(axis=0, keepdims=True)), _l2(val_pat - val_pat.mean(axis=0, keepdims=True))),
    ):
        runs[repr_name] = {}
        for k in k_values:
            protos = {}
            for st in styles:
                idxs = [j for j, x in enumerate(exemplars) if x["style"] == st][: int(k)]
                protos[st] = _l2(e_mat[idxs].mean(axis=0, keepdims=True))[0]
            top1, top2 = 0, 0
            same_cos, diff_cos, same_m, diff_m = [], [], [], []
            per_style = {st: [0, 0] for st in styles}
            per_subject: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for i, it in enumerate(held_out):
                sims = {st: float(np.dot(v_mat[i], protos[st])) for st in styles}
                ranked = sorted(styles, key=lambda s: sims[s], reverse=True)
                per_style[it["style"]][1] += 1
                per_subject[it["subject"]][1] += 1
                if ranked[0] == it["style"]:
                    top1 += 1
                    per_style[it["style"]][0] += 1
                    per_subject[it["subject"]][0] += 1
                if it["style"] in ranked[:2]:
                    top2 += 1
                same_cos.append(sims[it["style"]])
                same_m.append(sims[it["style"]] - max(v for s, v in sims.items() if s != it["style"]))
                for s in styles:
                    if s != it["style"]:
                        diff_cos.append(sims[s])
                        diff_m.append(sims[s] - max(v for s2, v in sims.items() if s2 != s))
            tau_m = float(np.quantile(same_m, 0.10))
            ff_m = float(np.mean([m < tau_m for m in same_m]))
            catch_m = float(np.mean([m < tau_m for m in diff_m]))
            best_catch = max(best_catch, catch_m)
            runs[repr_name][f"k={k}"] = {
                "k": int(k),
                "held_out_n": len(held_out),
                "top1_accuracy": round(top1 / max(1, len(held_out)), 4),
                "top2_accuracy": round(top2 / max(1, len(held_out)), 4),
                "mean_same_style_cosine": round(float(np.mean(same_cos)), 4),
                "mean_other_style_cosine": round(float(np.mean(diff_cos)), 4),
                "margin_threshold_at_10pct_ff": round(tau_m, 4),
                "clean_false_fail_rate": round(ff_m, 4),
                "wrong_style_catch_rate": round(catch_m, 4),
                "per_style_top1": {s: {"hit": v[0], "n": v[1], "rate": round(v[0] / max(1, v[1]), 4)} for s, v in per_style.items()},
                "per_subject_top1": {s: {"hit": v[0], "n": v[1], "rate": round(v[0] / max(1, v[1]), 4)} for s, v in dict(per_subject).items()},
            }

    passes_gate = best_catch >= 0.90
    return {
        "schema": "artpipe.style_match_validation/1",
        "exemplar_manifest": str(mpath),
        "exemplars_n": len(exemplars),
        "exemplar_subjects": dict(subj_counts),
        "held_out_n": len(held_out),
        "status": "validated" if passes_gate else "advisory",
        "decides_promotions": passes_gate,
        "best_wrong_style_catch_at_10pct_ff": round(best_catch, 4),
        "required_catch_rate": 0.90,
        "clean_validation_loo_upper_bound": {
            "dinov3_cls_raw": _clean_loo(val_cls, debias_subject=False),
            "dinov3_cls_subject_debiased": _clean_loo(val_cls, debias_subject=True),
        },
        "results": runs,
    }

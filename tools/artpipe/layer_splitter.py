"""Whole-picture and character RGBA layer splitting via Ming-Image-0.2-Design-Layer.

One entry point for builders:

    from layer_splitter import split
    layers = split(picture, {"hair": "front hair", "head": "head and neck", "bg": "background"})

Returns a front-to-back list (`SplitResult`, a `list` subclass) of dicts on the picture's canvas:

    {"name", "rgba", "box", "engine", "seed", "facts"}

When no splitting model is installed, returns an empty `SplitResult` (`layers == []`) with a plain
reason in `layers.reason`.

Invariants:
- Seen pixels always come from the source picture; the model supplies the mask, soft alpha edge,
  and hidden pixels covered by layers above. Where see-through layers lie over each other, the one that
  shows most takes the colour that makes the stack the picture again; the others keep theirs.
- Runs as a normal `comfygraph` step through Artpipe's broker (`leased_run` / caller `runner`),
  with hash-pinned weights and declared VRAM/RAM requirements.
- Pure stdlib at import time so CLI discovery and `./art check` need no ML packages.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import tempfile

ENGINE = "ming_0.2_layer"
COMPONENT_GROUP = "minglayer"
DEFAULT_SEED = 17
STEPS = 12
CFG = 2.0
SAMPLER = "euler"
SCHEDULER = "simple"
MAX_SHIFT = 1.15
BASE_SHIFT = 0.5
ATTENTION_BACKEND = "comfy kitchen attention"
CUTOUT_PLATE_RGB = (225, 225, 225)

# Relative paths inside ComfyUI model directories (pinned in workflows/artpipe/weights.lock.json).
UNET_NAME = "ming-image-0.2-design-layer/ming_image_0.2_design_layer_int8_convrot.safetensors"
CLIP_NAME = "ming-image-0.2-design-layer/ming_image_0.2_ling_mini_2.0_layer_w4a8.safetensors"
VAE_NAME = "ming-image-0.2-design-layer/ming_image_vae_bf16.safetensors"
MING_FILES = (
    f"comfyui/models/diffusion_models/{UNET_NAME}",
    f"comfyui/models/text_encoders/{CLIP_NAME}",
    f"comfyui/models/vae/{VAE_NAME}",
)

# Measured resource requirements (24 GB card; 16 GB card uses ComfyUI dynamic VRAM offload).
RESOURCES = {
    "vram_24gb": {
        "vram_mib": 23052,
        "ram_mib": 19500,
        "default_bucket": 512,
        "scene_bucket": 640,
        "box_bucket": 768,
        "steady_seconds": 105,
        "measured": True,
        "notes": "24 GB card holds DiT + active TE chunks with 512-768 buckets (21.8-24.0 GiB peak).",
    },
    "vram_16gb": {
        "vram_mib": 14441,
        "ram_mib": 24000,
        "default_bucket": 384,
        "scene_bucket": 512,
        "box_bucket": 512,
        "steady_seconds": 18,
        "measured": True,
        "notes": "Measured on a 16 GB card (bucket 512, 2 layers: 14,441 MiB peak VRAM, 17.7s active). ComfyUI dynamic VRAM stages the 12.8 GB W4A8 text encoder in host RAM (24 GB host RAM reservation; use bucket 384-512).",
    },
}

LICENCE = {
    "engine": ENGINE,
    "license": "MIT",
    "commercial_use": "yes",
    "commercial_outputs": "yes",
    "upstream": "https://huggingface.co/inclusionAI/Ming-Image-0.2-Design-Layer",
    "packed": "https://huggingface.co/Comfy-Org/Ming-Image/tree/6d403d8d73dc",
    "weights": ["ming-image.layer-dit-int8", "ming-image.layer-te-w4a8", "ming-image.vae-bf16"],
}

BACKDROP_SHARE = 0.5    # of the ground outside a cut-out, or of a picture's border: a backdrop fills it, a part does not


class SplitResult(list):
    """Front-to-back list of layer dicts, carrying `.reason` (when empty) and `.facts`."""

    def __init__(self, items=(), *, reason: str = "", facts: dict | None = None):
        super().__init__(items)
        self.reason = str(reason or "")
        self.facts = dict(facts or {})


def card_plan(vram_gib: float | None = None, *, n_layers: int = 6, box_mode: bool = False) -> dict:
    """Recommend a bucket and budgets from reference runs, not measurements of the current graph."""
    if vram_gib is None:
        try:
            import comfy_memory
            import comfy_server
            import paths as art_paths

            stats = comfy_server.api("/system_stats", timeout=1)
            dev = comfy_memory.selected_stats_device((stats or {}).get("devices"), home=art_paths.runtime_home)
            total_b = dev.get("vram_total")
            if total_b:
                vram_gib = float(total_b) / (1024.0 ** 3)
        except Exception:  # noqa: BLE001
            vram_gib = None
    if vram_gib is not None and vram_gib < 20.0:
        tier = RESOURCES["vram_16gb"]
        bucket = tier["box_bucket"] if box_mode else (tier["scene_bucket"] if n_layers <= 4 else tier["default_bucket"])
        return {**tier, "tier": "16gb_offload", "bucket": bucket}
    tier = RESOURCES["vram_24gb"]
    if box_mode:
        bucket = tier["box_bucket"]
    elif n_layers <= 5:
        bucket = tier["scene_bucket"]
    else:
        bucket = tier["default_bucket"]
    return {**tier, "tier": "24gb", "bucket": bucket}


def missing_files(home: Path | None = None) -> list[str]:
    """Return any required Ming-Image-0.2-Design-Layer weight paths missing on disk."""
    import paths as art_paths

    if home is None:
        return [rel for rel in MING_FILES if not art_paths.runtime_path(rel).is_file()]
    return [rel for rel in MING_FILES if not art_paths.loader_path(Path(home).resolve(), rel).is_file()]


def installed(home: Path | None = None) -> tuple[bool, str]:
    """Check whether all 3 pinned Ming-Image-0.2-Design-Layer files exist locally."""
    miss = missing_files(home)
    if miss:
        return (
            False,
            f"Ming-Image-0.2-Design-Layer weights are not installed (missing {', '.join(miss)}). "
            f"Install with: ./art install --component {COMPONENT_GROUP}",
        )
    return True, ""


def normalize_asks(asks) -> list[tuple[str, str]]:
    """Normalize `asks` (dict, list of (name, desc), list of dicts, or list of names) to [(name, desc)]."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    if isinstance(asks, dict):
        items = list(asks.items())
    elif isinstance(asks, (list, tuple)):
        items = list(asks)
    else:
        raise ValueError("asks must be a dict {name: description} or a list of (name, description) / dicts")

    for entry in items:
        if isinstance(entry, str):
            name, desc = entry.strip(), entry.strip().replace("_", " ")
        elif isinstance(entry, dict):
            name = str(entry.get("name") or entry.get("id") or "").strip()
            desc = str(entry.get("description") or entry.get("desc") or entry.get("prompt") or name.replace("_", " ")).strip()
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            name, desc = str(entry[0]).strip(), str(entry[1]).strip()
        else:
            raise ValueError(f"Unsupported ask entry: {entry!r}")
        if not name:
            raise ValueError("Each ask needs a non-empty name")
        if name in seen:
            raise ValueError(f"Duplicate ask name {name!r}")
        seen.add(name)
        out.append((name, desc or name.replace("_", " ")))
    if not out:
        raise ValueError("asks must contain at least one layer")
    return out


def _is_backdrop(alpha, fg_alpha, last: bool) -> bool:
    """The rearmost drawing is a backdrop when it fills what lies outside the cut-out, or in a whole
    picture its border. Its name says nothing: a `chest_plate` is a part."""
    import numpy as np
    from PIL import Image

    if not last:
        return False
    if fg_alpha is None:
        around = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    else:
        size = (alpha.shape[1], alpha.shape[0])
        around = alpha[np.asarray(Image.fromarray(fg_alpha).resize(size, Image.NEAREST)) < 16]
    return bool(around.size and (around >= 128).mean() >= BACKDROP_SHARE)


def _normalize_box(box, width: int, height: int) -> list[int]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"box must be [x0, y0, x1, y1], got {box!r}")
    x0, y0, x1, y1 = [float(v) for v in box]
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0:
        x0, y0, x1, y1 = x0 * width, y0 * height, x1 * width, y1 * height
    if not (0.0 <= x0 < x1 <= width and 0.0 <= y0 < y1 <= height):
        raise ValueError(f"box {box!r} is outside canvas {width}x{height} or inverted")
    # Keep a nonempty model-space box even if both edges round to the same bin.
    left = min(998, round(x0 * 1000 / width))
    top = min(998, round(y0 * 1000 / height))
    right = max(left + 1, min(999, round(x1 * 1000 / width)))
    bottom = max(top + 1, min(999, round(y1 * 1000 / height)))
    return [left, top, right, bottom]


def build_prompt(asks: list[tuple[str, str]], *, box=None, canvas_size: tuple[int, int] | None = None,
                 is_cutout: bool = False, backdrop_names=()) -> tuple[str, list[str]]:
    """Build Ming-Image-0.2-Design-Layer decomposition prompt; sanitize declared backdrop layers on cutouts."""
    notes: list[str] = []
    if box is not None:
        if canvas_size is None:
            raise ValueError("canvas_size is required when box is set")
        nb = _normalize_box(box, canvas_size[0], canvas_size[1])
        _, target_desc = asks[0]
        bg_desc = asks[1][1] if len(asks) > 1 else "The remaining background."
        if is_cutout:
            bg_desc = "Plain uniform neutral light grey studio background."
            notes.append("cutout_background_sanitized")
        prompt = (
            "Decompose this image into 2 layers with the following specifications:\n\n"
            "Number of layers: 2\n"
            f"Layer 1: The foreground element at bbox [{nb[0]}, {nb[1]}, {nb[2]}, {nb[3]}] "
            f"(normalized 0-999 coordinates on a 1000x1000 scale, xyxy); target: {target_desc}.\n"
            f"Layer 2: {bg_desc}"
        )
        return prompt, notes

    lines = [
        f"Decompose this image into {len(asks)} layers with the following specifications:",
        "",
        f"Number of layers: {len(asks)}",
    ]
    bg_set = set(backdrop_names or ())
    for i, (name, desc) in enumerate(asks, 1):
        clean_desc = desc
        if is_cutout and i == len(asks) and name in bg_set:
            clean_desc = "Plain uniform neutral light grey studio background behind the cutout."
            notes.append(f"cutout_background_sanitized:{name}")
        lines.append(f"Layer {i}: {clean_desc}")
    return "\n".join(lines), notes


def snap_work_size(width: int, height: int, bucket: int) -> tuple[int, int]:
    """Aspect-preserving working size near `bucket` (sqrt area), multiples of 16."""
    scale = float(bucket) / math.sqrt(max(1, width * height))
    rw = max(256, int(round(width * scale / 16.0)) * 16)
    rh = max(256, int(round(height * scale / 16.0)) * 16)
    return rw, rh


def ming_graph(image_name: str, prompt: str, n_layers: int, work_w: int, work_h: int, seed: int = DEFAULT_SEED,
               *, attention: str = ATTENTION_BACKEND) -> dict:
    """ComfyUI 0.50 API graph for Ming-Image-0.2-Design-Layer stitching N RGBA layers left-to-right."""
    n = int(n_layers)
    if n < 1:
        raise ValueError("n_layers must be >= 1")
    graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET_NAME, "weight_dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP_NAME, "type": "qwen_image", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_NAME}},
        "5": {"class_type": "TextEncodeMingImageEdit",
              "inputs": {"clip": ["3", 0], "vae": ["4", 0], "prompt": prompt, "images.image_1": ["1", 0]}},
        "6": {"class_type": "TextEncodeMingImageEdit",
              "inputs": {"clip": ["3", 0], "vae": ["4", 0], "prompt": "", "images.image_1": ["1", 0]}},
        "7": {"class_type": "EmptyQwenImageLayeredLatentImage",
              "inputs": {"width": int(work_w), "height": int(work_h), "layers": n, "batch_size": 1}},
        "8": {"class_type": "ModelSamplingFlux",
              "inputs": {"model": ["2", 0], "max_shift": MAX_SHIFT, "base_shift": BASE_SHIFT,
                         "width": int(work_w), "height": int(work_h)}},
        "10": {"class_type": "BasicScheduler",
               "inputs": {"model": ["8b", 0] if attention else ["8", 0], "scheduler": SCHEDULER, "steps": STEPS, "denoise": 1.0}},
        "11": {"class_type": "CFGGuider",
               "inputs": {"model": ["8b", 0] if attention else ["8", 0], "positive": ["5", 0], "negative": ["6", 0], "cfg": CFG}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": SAMPLER}},
        "13": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "14": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["13", 0], "guider": ["11", 0], "sampler": ["12", 0],
                          "sigmas": ["10", 0], "latent_image": ["7", 0]}},
        "15": {"class_type": "LatentCut", "inputs": {"samples": ["14", 0], "dim": "t", "index": 1, "amount": 16384}},
        "16": {"class_type": "LatentCutToBatch", "inputs": {"samples": ["15", 0], "dim": "t", "slice_size": 1}},
        "17": {"class_type": "VAEDecode", "inputs": {"samples": ["16", 0], "vae": ["4", 0]}},
    }
    if attention:
        graph["8b"] = {"class_type": "ModelAttentionBackend", "inputs": {"model": ["8", 0], "attention": attention}}
    last = None
    for i in range(n):
        graph[f"20{i}"] = {"class_type": "ImageFromBatch", "inputs": {"image": ["17", 0], "batch_index": i, "length": 1}}
        if last is None:
            last = f"20{i}"
            continue
        graph[f"30{i}"] = {
            "class_type": "ImageStitch",
            "inputs": {"image1": [last, 0], "image2": [f"20{i}", 0], "direction": "right",
                       "match_image_size": False, "spacing_width": 0, "spacing_color": "white"},
        }
        last = f"30{i}"
    graph["9"] = {"class_type": "SaveImage", "inputs": {"images": [last, 0], "filename_prefix": "ming_split"}}
    return graph


def _unstitch(stitched, n_layers: int) -> list:
    w = stitched.shape[1] // int(n_layers)
    return [stitched[:, i * w:(i + 1) * w] for i in range(int(n_layers))]


def _upsize_premul(rgba, width: int, height: int):
    """Resize straight RGBA via premultiplied alpha so transparent pixels never bleed into soft edges."""
    import numpy as np
    from PIL import Image

    if rgba.shape[1] == width and rgba.shape[0] == height:
        return rgba.astype(np.uint8, copy=True)
    f = rgba.astype(np.float32)
    a = f[..., 3:4] / 255.0
    pm = np.concatenate([f[..., :3] * a, f[..., 3:4]], axis=2)
    chans = [np.asarray(Image.fromarray(pm[..., c]).resize((width, height), Image.BICUBIC)) for c in range(4)]
    pm = np.clip(np.stack(chans, axis=2), 0.0, 255.0)
    alpha = pm[..., 3:4]
    rgb = np.where(alpha > 1e-3, pm[..., :3] * 255.0 / np.maximum(alpha, 1e-3), 0.0)
    return np.concatenate([np.clip(rgb, 0.0, 255.0), alpha], axis=2).astype(np.uint8)


def _load_picture(picture, alpha=None):
    """Load `picture` -> (src_rgb_u8, fg_alpha_u8_or_None, is_cutout)."""
    import numpy as np
    from PIL import Image

    if isinstance(picture, (str, Path)):
        with Image.open(picture) as im:
            arr = np.asarray(im.convert("RGBA"))
    elif hasattr(picture, "convert"):
        arr = np.asarray(picture.convert("RGBA"))
    else:
        arr = np.asarray(picture)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(f"picture must be (H, W, 3|4), got {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0) + 0.5, 0, 255).astype(np.uint8)
        if arr.shape[2] == 3:
            arr = np.dstack([arr, np.full(arr.shape[:2], 255, dtype=np.uint8)])

    h, w = arr.shape[:2]
    fg_alpha = None
    if alpha is not None:
        a = np.asarray(alpha)
        if a.ndim == 3:
            a = a[..., 0]
        if a.shape != (h, w):
            raise ValueError(f"alpha shape {a.shape} does not match picture {(h, w)}")
        unit_alpha = a.dtype.kind == "b" or (a.dtype.kind == "f" and a.max() <= 1.0)
        fg_alpha = np.clip(a * (255.0 if unit_alpha else 1.0) + 0.5, 0, 255).astype(np.uint8)
    elif (arr[..., 3] < 255).any():
        fg_alpha = arr[..., 3].copy()

    is_cutout = fg_alpha is not None and float((fg_alpha < 250).mean()) >= 0.01
    return arr[..., :3].copy(), fg_alpha, is_cutout


def _tight_box(alpha_u8, threshold: int = 16) -> list[int] | None:
    import numpy as np

    ys, xs = np.nonzero(alpha_u8 >= threshold)
    if len(ys) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _remove_low_alpha_floor(rgba):
    """Trim faint model alpha away from a supported foreground edge at decode resolution."""
    import numpy as np
    from PIL import Image, ImageFilter

    alpha = rgba[..., 3]
    support = alpha >= 20
    if not support.any():
        return rgba, 0
    near_support = np.asarray(Image.fromarray(support.astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) != 0
    remove = (alpha > 0) & ~near_support
    count = int(remove.sum())
    if count:
        rgba = rgba.copy()
        rgba[remove] = 0
    return rgba, count


_NEARER_COVER_ALPHA = 8  # nearer alpha above this (out of 255) hides the layer behind; 1..8 blends at the rim
_SEEN_THROUGH = 0.9      # nearer layers up to this alpha let a rim behind them show enough to solve its colour


def _soft_rim_mask(alpha_u8, radius: int = 5):
    """Pixels with partial alpha (1..254) near a layer boundary (0 or >=240), not deep inside a wide veil."""
    import numpy as np
    from PIL import Image, ImageFilter

    partial = (alpha_u8 > 0) & (alpha_u8 < 255)
    if not partial.any():
        return partial
    boundary = (alpha_u8 == 0) | (alpha_u8 >= 240)
    near_boundary = np.asarray(
        Image.fromarray(boundary.astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * radius + 1))
    ) != 0
    return partial & near_boundary


def fit_to_source(src_rgb, model_layers: list, names: list[str], *, fg_alpha=None, is_cutout: bool = False,
                  seed: int = DEFAULT_SEED, engine: str = ENGINE, parts_meta: dict | None = None) -> list[dict]:
    """Fit front-to-back model layers to the source and append unclaimed areas."""
    import numpy as np

    h, w = src_rgb.shape[:2]
    src_f = src_rgb.astype(np.float32)
    fg_mask = (fg_alpha >= 128) if (is_cutout and fg_alpha is not None) else np.ones((h, w), dtype=bool)
    fg_px = max(1, int(fg_mask.sum()))
    min_seen_px = max(24, int(round(0.0005 * fg_px)))

    has_source_colour = fg_alpha > 0 if fg_alpha is not None else np.ones((h, w), dtype=bool)
    remaining_vis = np.ones((h, w), dtype=np.float32)
    nearer_rim_cover = np.zeros((h, w), dtype=bool)
    rim_limit = _NEARER_COVER_ALPHA / 255.0
    raw_opaque_masks: list[tuple[str, np.ndarray, bool]] = []
    results: list[dict] = []

    for i, (name, raw) in enumerate(zip(names, model_layers), 1):
        is_bg = _is_backdrop(raw[..., 3], fg_alpha if is_cutout else None, 1 < i == len(names))
        raw, removed = (raw, 0) if is_bg else _remove_low_alpha_floor(raw)
        lay = _upsize_premul(raw, w, h)
        alpha_u8 = lay[..., 3].copy()

        # On cutouts, clip stray specks outside the cutout silhouette on foreground layers
        if not is_bg and fg_alpha is not None:
            alpha_u8 = np.minimum(alpha_u8, fg_alpha)

        a_f = alpha_u8.astype(np.float32) / 255.0
        opaque = alpha_u8 >= 128
        soft_edge = (alpha_u8 >= 16) & (~opaque)
        covered_f = 1.0 - remaining_vis
        # Any pixel where a nearer layer has alpha above a few levels never counts as seen for a layer behind.
        visible = (covered_f <= rim_limit) & has_source_colour
        seen_mask = opaque & visible
        hidden_mask = opaque & (~seen_mask)
        seen_w = a_f * remaining_vis

        # Uncovered pixels keep exact straight source RGB; covered pixels keep the split's colour,
        # smoothly blended across the thin rim (nearer alpha 1.._NEARER_COVER_ALPHA) so no dark outline stamps behind.
        rim_weight = np.where(has_source_colour, np.clip(1.0 - covered_f / rim_limit, 0.0, 1.0), 0.0)
        lay_f = lay[..., :3].astype(np.float32)
        out_rgb = np.where(
            (covered_f <= 0.0)[..., None] & has_source_colour[..., None],
            src_rgb,
            np.rint(rim_weight[..., None] * src_f + (1.0 - rim_weight[..., None]) * lay_f).astype(np.uint8),
        )
        out_rgb[alpha_u8 == 0] = 0
        out_rgba = np.dstack([out_rgb, alpha_u8])

        total_px = int(opaque.sum())
        seen_px = int(seen_mask.sum())
        hidden_px = int(hidden_mask.sum())
        soft_px = int(soft_edge.sum())
        share_seen = round(float(seen_px) / max(1, total_px), 4) if total_px > 0 else 0.0

        w_sum = float(seen_w[seen_mask].sum()) if seen_px > 0 else 0.0
        if w_sum > 1e-4:
            per_px_mae = np.abs(lay[..., :3].astype(np.float32) - src_f).mean(axis=2)
            mae = float((per_px_mae[seen_mask] * seen_w[seen_mask]).sum() / w_sum)
            source_mae = round(mae, 2)
            agreement = round(max(0.0, 1.0 - mae / 255.0), 4)
        else:
            source_mae = None
            agreement = 0.0

        issues: list[str] = []
        if total_px == 0:
            source_match = False
            issues.append("empty_slot")
        else:
            source_match = bool(seen_px >= min_seen_px and share_seen >= 0.05 and source_mae is not None and source_mae <= 65.0)
            if not source_match:
                issues.append("phantom_slot")

        # Failure kind 4: cutout background hallucinating non-neutral scenery into transparent area
        if is_cutout and is_bg and fg_alpha is not None:
            outside = (fg_alpha < 16) & opaque
            if int(outside.sum()) >= 64:
                plate = np.array(CUTOUT_PLATE_RGB, dtype=np.float32)
                bg_mae = float(np.abs(lay[outside, :3].astype(np.float32) - plate).mean())
                if bg_mae > 18.0:
                    issues.append("cutout_background_hallucination")

        raw_opaque_masks.append((name, opaque, is_bg))
        results.append({
            "name": name,
            "rgba": out_rgba,
            "box": _tight_box(alpha_u8),
            "engine": engine,
            "seed": int(seed),
            "facts": {
                "share_seen": share_seen,
                "seen_px": seen_px,
                "hidden_px": hidden_px,
                "total_px": total_px,
                "soft_edge_px": soft_px,
                "isolated_low_alpha_px_removed": removed,
                "source_mae_255": source_mae,
                "source_agreement": agreement,
                # Pixel agreement supports a candidate mask, not the requested object identity.
                "source_match": source_match,
                "exists_in_source": None,
                "existence_status": "unverified" if source_match else "unsupported",
                "issues": issues,
            },
        })
        remaining_vis = remaining_vis * (1.0 - a_f)
        if not is_bg:
            nearer_rim_cover |= _soft_rim_mask(alpha_u8)

    # Cross-layer diagnostics: Failure kind 2 (undersized/merged limb vs body via explicit `part` field) & duplicate pair
    backdrop = {nm for nm, _, bg in raw_opaque_masks if bg}
    parts_meta = parts_meta or {}
    body_seen = max((r["facts"]["seen_px"] for r in results if parts_meta.get(r["name"]) == "body"), default=0)
    for r in results:
        if parts_meta.get(r["name"]) == "limb" and r["name"] not in backdrop:
            sp = r["facts"]["seen_px"]
            if body_seen >= 200 and 0 < sp < 0.15 * body_seen:
                r["facts"]["issues"].append("undersized_or_merged")

    non_bg = [(idx, nm, m) for idx, (nm, m, bg) in enumerate(raw_opaque_masks) if not bg and m.any()]
    for a_pos in range(len(non_bg)):
        ia, na, ma = non_bg[a_pos]
        for b_pos in range(a_pos + 1, len(non_bg)):
            ib, nb, mb = non_bg[b_pos]
            inter = int((ma & mb).sum())
            if inter == 0:
                continue
            area_a, area_b = int(ma.sum()), int(mb.sum())
            union = int((ma | mb).sum())
            iou = inter / max(1, union)
            min_cover = inter / max(1, min(area_a, area_b))
            area_ratio = max(area_a, area_b) / max(1, min(area_a, area_b))
            if iou >= 0.30 or (min_cover >= 0.60 and area_ratio <= 2.5):
                results[ia]["facts"]["issues"].append(f"duplicate_pair:{nb}")
                results[ib]["facts"]["issues"].append(f"duplicate_pair:{na}")
                results[ia]["facts"]["existence_status"] = "ambiguous_duplicate"
                results[ib]["facts"]["existence_status"] = "ambiguous_duplicate"

    _settle(results, src_rgb, fg_alpha, backdrop, is_cutout=is_cutout, rim_mask=nearer_rim_cover)
    return results


def _solve_front_rim(stack: list[dict], src_rgb, limit, rim_mask) -> None:
    """At soft edges of nearer layers, keep layers behind locked to their clean split colour and solve
    the front layer's RGB (raising its alpha only to the minimum physically valid value when needed)
    so the stack composites to the source at rest without stamping foreground ghosts onto the backdrop."""
    import numpy as np
    import layer_cleanup

    if len(stack) < 2 or rim_mask is None or not rim_mask.any():
        return
    h, w = src_rgb.shape[:2]
    src_f = src_rgb.astype(np.float32)
    # Build back-to-front composite of all layers underneath each layer i
    under_rgb = np.zeros((h, w, 3), dtype=np.float32)
    under_a = np.zeros((h, w), dtype=np.float32)
    under_stack = []
    for r in reversed(stack):
        under_stack.append((under_rgb.copy(), under_a.copy()))
        ra = r["rgba"][..., 3].astype(np.float32) / 255.0
        rc = r["rgba"][..., :3].astype(np.float32)
        out_a = ra + under_a * (1.0 - ra)
        safe = np.maximum(out_a, 1e-6)
        under_rgb = (rc * ra[..., None] + under_rgb * (under_a * (1.0 - ra))[..., None]) / safe[..., None]
        under_a = out_a
    under_stack.reverse()

    above_a = np.zeros((h, w), dtype=np.float32)
    above_rgb = np.zeros((h, w, 3), dtype=np.float32)     # premultiplied
    for r, (bg_rgb, bg_a) in zip(stack, under_stack):
        a_u8 = r["rgba"][..., 3]
        a_f = a_u8.astype(np.float32) / 255.0
        # Solve a layer's own soft rim over an opaque lower stack on an opaque source pixel. Under a see-through
        # layer the rim has to show what is left of the picture once that layer's share is taken off.
        own_rim = rim_mask & _soft_rim_mask(a_u8) & (above_a <= _SEEN_THROUGH) & (bg_a >= 0.98) & (limit >= 253)
        want = src_f
        if own_rim.any():
            want = (src_f - above_rgb) / np.maximum(1.0 - above_a, 1e-3)[..., None]
            own_rim &= ((want >= -1.0) & (want <= 256.0)).all(axis=2)     # else `restore_exact` settles it
            want = np.clip(want, 0, 255)
        if own_rim.any():
            # Minimum alpha so (want - (1 - a) * bg) / a stays within [0, 255] without altering bg
            need_lo = np.where(want < bg_rgb, (bg_rgb - want) / np.maximum(bg_rgb, 1.0), 0.0)
            need_hi = np.where(want > bg_rgb, (want - bg_rgb) / np.maximum(255.0 - bg_rgb, 1.0), 0.0)
            a_min = np.maximum(need_lo, need_hi).max(axis=2)
            a_new = np.where(own_rim, np.maximum(a_f, a_min), a_f)
            a_new_u8 = np.clip(np.rint(a_new * 255.0), 0, 255).astype(np.uint8)
            a_eff = a_new_u8.astype(np.float32) / 255.0
            solved = np.clip(
                np.rint(layer_cleanup.front_colour(want, a_eff, bg_rgb)),
                0, 255,
            ).astype(np.uint8)
            rgba = r["rgba"].copy()
            rgba[own_rim, :3] = solved[own_rim]
            rgba[own_rim, 3] = a_new_u8[own_rim]
            rgba[rgba[..., 3] == 0] = 0
            r["rgba"] = rgba
            a_f = rgba[..., 3].astype(np.float32) / 255.0
        above_rgb += ((1.0 - above_a) * a_f)[..., None] * r["rgba"][..., :3]
        above_a = 1.0 - (1.0 - above_a) * (1.0 - a_f)


def _give_crumbs(stack, src_rgb, limit, unowned):
    """Give a small or thin fragment to one neighbour only when its edge and colour agree."""
    import numpy as np
    from scipy import ndimage as ndi

    if not unowned.any():
        return unowned, [], None

    owner = np.full(limit.shape, -1, np.int32)
    strongest = np.zeros(limit.shape, np.float32)
    clear = np.ones_like(strongest)
    for index, row in enumerate(stack):
        alpha = row["rgba"][..., 3].astype(np.float32) / 255
        contribution = clear * alpha
        better = contribution > strongest
        owner[better] = index
        strongest[better] = contribution[better]
        clear *= 1 - alpha
        row["rgba"][unowned] = 0
    owner[unowned | (limit == 0)] = -1
    del strongest, clear

    cross = ndi.generate_binary_structure(2, 1)
    labels, _ = ndi.label(unowned, structure=cross)
    unnamed = unowned.copy()
    regions = []
    h, w = limit.shape
    for label, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        box = [xs.start, ys.start, xs.stop, ys.stop]
        crop = np.s_[max(0, ys.start - 1):min(h, ys.stop + 1), max(0, xs.start - 1):min(w, xs.stop + 1)]
        fragment = labels[crop] == label
        size = int(fragment.sum())
        boundary = ndi.binary_dilation(fragment, structure=cross) & ~fragment
        adjacent = owner[crop][boundary]
        neighbours, counts = np.unique(adjacent[adjacent >= 0], return_counts=True)
        colour = src_rgb[crop].astype(np.int16)
        matches = []
        for index in neighbours:
            edge = boundary & (owner[crop] == index)
            distance, nearest = ndi.distance_transform_edt(~edge, return_indices=True)
            # A two-pixel rim is close along its whole length. A speck can be
            # a little rounder, but no pixel can lie more than three pixels away.
            reach = 3 if size <= 8 else 2
            if np.any(distance[fragment] > reach):
                continue
            y, x = nearest[:, fragment]
            if np.abs(colour[fragment] - colour[y, x]).max() <= 24:
                matches.append(index)

        if len(matches) == 1:
            rgba = stack[matches[0]]["rgba"][crop]
            rgba[fragment, :3] = src_rgb[crop][fragment]
            rgba[fragment, 3] = limit[crop][fragment]
            unnamed[crop][fragment] = False
            owner[crop][fragment] = matches[0]
        else:
            touches = {int(i): int(n) for i, n in zip(neighbours, counts)}
            regions.append((crop, fragment, {"box": box, "pixels": size, "touches": touches}))
    return unnamed, regions, owner


def _source_alpha_specks(alpha):
    """Isolated traces in the supplied alpha, independent of the model."""
    import numpy as np
    from scipy import ndimage as ndi

    if not (alpha >= 128).any():
        return None, None
    labels, count = ndi.label(alpha > 0)
    peaks = np.zeros(count + 1, np.uint8)
    np.maximum.at(peaks, labels, alpha)
    # Below the splitter's visible-cover threshold, a detached trace cannot
    # describe a substantial silhouette, even if it stretches a long way.
    faint = (peaks > 0) & (peaks <= _NEARER_COVER_ALPHA)
    if not faint.any():
        return None, None
    sizes = np.bincount(labels.ravel())[faint]
    return faint[labels], {"regions": int(faint.sum()), "pixels": int(sizes.sum()),
                           "largest_region_pixels": int(sizes.max()), "max_alpha": int(peaks[faint].max())}


def _organize_unnamed(regions, owner, limit, faint):
    """Keep substantial regions separate and gather the rest by the nearest named part."""
    from collections import Counter
    import numpy as np
    from scipy import ndimage as ndi

    if not regions:
        return []

    core = limit >= 128
    if not core.any():
        core = limit > 0
    ys = np.flatnonzero(core.any(axis=1))
    xs = np.flatnonzero(core.any(axis=0))
    length = max(ys[-1] - ys[0] + 1, xs[-1] - xs[0] + 1)
    min_area = .005 * core.sum()
    min_length = .05 * length
    near_limit = .08 * length
    has_owner = (owner >= 0).any()
    nearest = None

    def near(region):
        nonlocal nearest
        crop, fragment, info = region
        touches = info["touches"]
        if touches:
            return max(touches, key=lambda i: (touches[i], -i))
        if not has_owner:
            return None
        if nearest is None:
            nearest = ndi.distance_transform_edt(owner < 0, return_indices=True)
        distances, positions = nearest
        local_distance = distances[crop][fragment]
        closest = local_distance.argmin()
        if local_distance[closest] > near_limit:
            return None
        y, x = positions[(slice(None), *crop)][:, fragment][:, closest]
        return int(owner[y, x])

    large, small = [], {}
    for region in regions:
        crop, fragment, info = region
        x0, y0, x1, y1 = info["box"]
        stray = faint is not None and faint[crop][fragment].all()
        if not stray and info["pixels"] >= min_area and max(x1 - x0, y1 - y0) >= min_length:
            large.append(region)
        else:
            small.setdefault(near(region), []).append(region)
    large.sort(key=lambda region: -region[2]["pixels"])
    # Reserve one report line for possible stray opacity from the source.
    while large and len(large) + len(small) > 11:
        region = large.pop()
        small.setdefault(near(region), []).append(region)

    groups = [(None, [region], False) for region in large]
    groups.extend((index, small[index], True) for index in sorted(i for i in small if i is not None))
    if None in small:
        groups.append((None, small[None], True))

    organized = []
    for index, members, gathered in groups:
        boxes = [r[2]["box"] for r in members]
        box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        contacts = Counter()
        for _, _, info in members:
            contacts.update(info["touches"])
        organized.append((index, members, gathered, {
            "box": box, "pixels": sum(r[2]["pixels"] for r in members),
            "regions": len(members), "touches": dict(sorted(contacts.items())),
        }))

    return organized


def _exact_opacity(stack, limit):
    """Correct rounding in the alpha shares, touching only pixels whose composite alpha is off."""
    import numpy as np

    clear = np.ones(limit.shape)
    for row in stack:
        clear *= 1 - row["rgba"][..., 3] / 255.0
    at = np.nonzero(np.rint((1 - clear) * 255) != limit)
    if not len(at[0]):
        return
    want = limit[at]
    underneath = np.ones((len(stack) + 1, len(want)))
    for i in range(len(stack) - 1, -1, -1):
        underneath[i] = underneath[i + 1] * (1 - stack[i]["rgba"][..., 3][at] / 255.0)

    pending = np.ones(len(want), bool)
    for i, row in enumerate(stack):
        alpha = row["rgba"][..., 3]
        here = pending & (alpha[at] > 0)
        if not here.any():
            continue
        below = underneath[i + 1, here]
        new = np.rint(255 * (1 - (1 - want[here] / 255.0) / np.maximum(below, 1e-12))).clip(0, 255)
        alpha[at[0][here], at[1][here]] = new.astype(np.uint8)
        pending[here] = np.rint(255 * (1 - below * (1 - new / 255.0))) != want[here]


def _settle(results: list[dict], src_rgb, fg_alpha, backdrop: set, *, is_cutout=False, rim_mask=None) -> None:
    """Return an exact rest stack with unclaimed areas retained for review."""
    import mmap
    import numpy as np
    import layer_cleanup
    import layerset

    height, width = src_rgb.shape[:2]
    limit = np.full((height, width), 255, np.uint8) if fg_alpha is None else fg_alpha
    stack = []
    for row in results:
        if is_cutout and row["name"] in backdrop:
            # Keep the requested slot and its diagnostic, but a hallucinated
            # backdrop is not part of the transparent source.
            row["rgba"].fill(0)
            row["facts"]["excluded_backdrop"] = True
        else:
            stack.append(row)
    old = [row["rgba"][..., 3].copy() for row in stack]
    alphas, _ = layer_cleanup.share_alpha(old, limit)
    alphas, _, unowned = layer_cleanup.fill_alpha(alphas, limit)
    for row, alpha in zip(stack, alphas):
        row["rgba"][..., 3] = alpha

    unnamed, regions, owner = _give_crumbs(stack, src_rgb, limit, unowned)
    faint, specks = _source_alpha_specks(limit) if is_cutout else (None, None)
    groups = _organize_unnamed(regions, owner, limit, faint)
    _solve_front_rim(stack, src_rgb, limit, rim_mask)
    _exact_opacity(stack, np.where(unnamed, 0, limit))

    # These cutouts have disjoint footprints. Score their union as one plate
    # to avoid walking the whole canvas once for every unnamed speck.
    layers = layerset.LayerSet(width, height)
    names = {r["name"] for r in results}
    spare_name = next(f"unnamed rest {i}" for i in range(1, len(names) + 2) if f"unnamed rest {i}" not in names)
    if regions:
        remainder = np.zeros((height, width, 4), np.uint8)
        remainder[unnamed, :3] = src_rgb[unnamed]
        remainder[unnamed, 3] = limit[unnamed]
        layers.add(spare_name, remainder)
    for row, was in reversed(list(zip(stack, old))):
        rgba = row["rgba"]
        new = (was == 0) & (rgba[..., 3] > 0)
        rgba[new, :3] = src_rgb[new]
        rgba[rgba[..., 3] == 0] = 0
        layers.add(row["name"], rgba)

    source = np.dstack([src_rgb, limit])
    layer_cleanup.restore_exact(layers, source, tolerance=.5)
    rest = layer_cleanup.rest_error(layers, source)
    if not rest["ok"]:
        # Continuous colour correction can still miss a channel at whole
        # levels. Only those pixels need the visible source colour as a last resort.
        got = layers.composite().astype(np.float64)
        want = source.astype(np.float64)
        def on_ground(px, ground):
            a = px[..., 3:] / 255
            return np.rint(px[..., :3] * a + ground * (1 - a))
        bad = np.zeros(limit.shape, bool)
        for ground in (0, 255):
            bad |= (np.abs(on_ground(got, ground) - on_ground(want, ground)) > layer_cleanup.REST).any(2)
        clear = bad.copy()
        for row in stack:
            rgba = row["rgba"]
            shows = clear & (rgba[..., 3] > 0)
            rgba[shows, :3] = src_rgb[shows]
            clear &= rgba[..., 3] < 255
        rest = layer_cleanup.rest_error(layers, source)

    for row, was in zip(stack, old):
        alpha = row["rgba"][..., 3]
        row["facts"].update(alpha_given_px=int((alpha < was).sum()),
                            alpha_filled_px=int((alpha > was).sum()))

    descriptions = []
    next_id = 1
    for index, members, gathered, info in groups:
        near = stack[index]["name"] if index is not None else None
        if gathered:
            # A layer's name may hold neither blanks nor commas and has 63 letters at most.
            base = "unnamed_near_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", near)[:44] if near else "unnamed_apart"
            name = base
            suffix = 2
            while name in names:
                name = f"{base}_{suffix}"
                suffix += 1
        else:
            while True:
                name = "unnamed" if next_id == 1 else f"unnamed_{next_id}"
                next_id += 1
                if name not in names:
                    break
        names.add(name)
        # Keep a writable full-canvas array without committing a physical
        # canvas for every sparse group.
        canvas = mmap.mmap(-1, source.nbytes, access=mmap.ACCESS_COPY)
        rgba = np.ndarray(source.shape, dtype=np.uint8, buffer=canvas)
        for crop, fragment, _ in members:
            rgba[crop][fragment] = source[crop][fragment]
        touches = [{"name": stack[i]["name"], "border_pixels": count} for i, count in info["touches"].items()]
        x0, y0, x1, y1 = info["box"]
        neighbours = ", ".join(t["name"] for t in touches) or "no named part"
        if gathered:
            words = f"{name}: {info['regions']} regions, {info['pixels']} pixels."
        else:
            words = (f"{name} has {info['pixels']} pixels, from x {x0} to {x1 - 1}, y {y0} to {y1 - 1}, "
                     f"and touches {neighbours}.")
        details = {**info, "touches": touches, "near": near, "gathered": gathered, "description": words}
        results.append({"name": name, "rgba": rgba, "box": info["box"],
                        "engine": "source", "seed": results[0]["seed"] if results else DEFAULT_SEED,
                        "facts": {"kind": "unnamed", **details}})
        descriptions.append({"name": name, **details})

    missing = int(unowned.sum())
    left = int(unnamed.sum())
    facts = {"unowned_px": missing, "assigned_crumb_px": missing - left, "unnamed_px": left, "rest": rest}
    for row in results:
        if row["facts"].get("kind") != "unnamed":
            row["box"] = _tight_box(row["rgba"][..., 3])
        row["facts"].update(facts)
    if results:
        lines = [entry["description"] for entry in descriptions]
        if len(lines) > 11:
            lines[10:] = [" ".join(lines[10:])]
        if specks is not None:
            lines.append(f"The supplied cutout has {specks['regions']} isolated faint areas "
                         f"covering {specks['pixels']} pixels at opacity up to {specks['max_alpha']} out of 255. "
                         f"The largest covers {specks['largest_region_pixels']} pixels.")
        results[0]["facts"].update(unnamed=descriptions, unnamed_report=lines, source_opacity_specks=specks)


def _default_runner(steps, seed):
    """Run comfygraph steps through Artpipe's normal brokered runner at priority 2."""
    import broker_runner
    import main as art_main
    import paths as art_paths

    with broker_runner.group():
        try:
            res = art_main.run({"seed": int(seed), "steps": steps}, priority=2)
        except ConnectionRefusedError as exc:
            raise RuntimeError(
                "ComfyUI is not running (connection refused): start the shared server with "
                "./art comfy start, then run again"
            ) from exc
    rel = res.get("manifest")
    if not rel:
        raise RuntimeError(f"layer_splitter run failed: {str(res.get('error') or res)[:300]}")
    manifest = art_paths.runtime_home / rel
    if not manifest.is_file():
        manifest = art_paths.code_root / rel
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    reports, dirs = {}, {}
    for st in doc.get("steps", []):
        if st.get("state") != "ok" and not st.get("error"):
            error = doc.get("error") or res.get("error")
            if error:
                st = {**st, "error": error}
        reports[st["id"]] = st
        dirs[st["id"]] = manifest.parent / st["id"]
    return reports, dirs


def split(picture, asks, *, alpha=None, box=None, runner=None, seed=DEFAULT_SEED, bucket=None) -> SplitResult:
    """Split `picture` into front-to-back RGBA layers matching `asks` on the picture's canvas.

    Parameters
    ----------
    picture : str | Path | PIL.Image | np.ndarray
        Source RGB or RGBA image.
    asks : dict[str, str] | list[tuple[str, str]] | list[dict]
        Ordered front-to-back layer names with a short description each.
    alpha : np.ndarray | None
        Optional foreground alpha mask for cutouts (inferred automatically from RGBA pictures).
    box : list[float] | None
        Optional [x0, y0, x1, y1] (pixels or 0..1 normalized) for 2-layer box extraction.
    runner : callable | None
        Optional `runner(steps, seed) -> (reports, dirs)` (defaults to Artpipe's brokered comfygraph runner).
    seed : int
        Random seed (default 17).
    bucket : int | None
        Working resolution bucket (sqrt area, snapped to 16). Auto-chosen from card VRAM if None.

    Returns
    -------
    SplitResult (list of {"name", "rgba", "box", "engine", "seed", "facts"}).
    Empty list with `.reason` when the model is unavailable or fails. A candidate's `source_match`
    reports photometric support only. `exists_in_source` stays unknown until verified independently.
    Unclaimed areas follow the named slots as `unnamed` layers. Small areas are grouped
    by the named part they touch or are nearest to. `.facts["unnamed"]` gives their pixel
    counts, boxes and touching named parts, and `.facts["unnamed_report"]` gives plain summaries. Boxes use the original canvas
    and exclude their right and bottom edges. `unowned_px` counts omissions before repair.
    """
    import numpy as np
    from PIL import Image
    import paths as art_paths

    norm_asks = normalize_asks(asks)
    if box is not None and len(norm_asks) == 1:
        norm_asks.append(("background", "The remaining background."))
    elif box is not None and len(norm_asks) > 2:
        raise ValueError("box mode takes 1 target ask (plus an optional background ask)")

    if runner is None:
        ok, reason = installed()
        if not ok:
            return SplitResult([], reason=reason, facts={"engine": ENGINE, "installed": False})

    src_rgb, fg_alpha, is_cutout = _load_picture(picture, alpha=alpha)
    h, w = src_rgb.shape[:2]
    n_layers = len(norm_asks)
    plan = card_plan(vram_gib=24.0 if runner is not None else None, n_layers=n_layers, box_mode=box is not None)
    eff_bucket = int(bucket) if bucket is not None else int(plan["bucket"])
    work_w, work_h = snap_work_size(w, h, eff_bucket)
    parts_meta = (
        {str(e.get("name") or e.get("id") or "").strip(): e.get("part") for e in asks
         if isinstance(e, dict) and e.get("part")}
        if isinstance(asks, (list, tuple)) else {}
    )
    backdrop_names = (
        {str(e.get("name") or e.get("id") or "").strip() for e in asks
         if isinstance(e, dict) and e.get("role") in ("background", "scene")}
        if isinstance(asks, (list, tuple)) else set()
    )
    prompt, prompt_notes = build_prompt(norm_asks, box=box, canvas_size=(w, h), is_cutout=is_cutout,
                                        backdrop_names=backdrop_names)

    staging_root = art_paths.code_root / "data/artpipe/tmp/layer_splitter"
    staging_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=staging_root))
    try:
        img_path = stage / "input.png"
        model_rgb = src_rgb
        if fg_alpha is not None:
            weight = fg_alpha[..., None].astype(np.float32) / 255.0
            model_rgb = np.rint(src_rgb * weight + np.asarray(CUTOUT_PLATE_RGB) * (1.0 - weight)).astype(np.uint8)
        Image.fromarray(model_rgb).resize((work_w, work_h), Image.LANCZOS).save(img_path)
        graph_path = stage / "ming_split_graph.json"
        graph = ming_graph(img_path.name, prompt, n_layers, work_w, work_h, seed=int(seed))
        graph_path.write_text(json.dumps(graph), encoding="utf-8")
        step = {
            "id": "ming_split",
            "kind": "comfygraph",
            "graph": str(graph_path),
            "files": [str(img_path)],
            "set": {"1.image": {"file": 0}},
            "save": {"layered.png": "9"},
            "seed": int(seed),
        }
        exec_fn = runner or _default_runner
        try:
            reports, dirs = exec_fn([step], int(seed))
        except (OSError, RuntimeError, ValueError, MemoryError) as exc:
            err = str(exc)[:300] or type(exc).__name__
            return SplitResult([], reason=f"Ming-Image-0.2-Design-Layer run failed: {err}",
                               facts={"engine": ENGINE, "error": err, "work_size": [work_w, work_h]})
        rep = reports.get("ming_split", {})
        png = Path(dirs.get("ming_split", "/nonexistent")) / "layered.png"
        if rep.get("state") != "ok" or not png.is_file():
            err = str(rep.get("error") or rep.get("state") or "missing layered.png")[:300]
            return SplitResult([], reason=f"Ming-Image-0.2-Design-Layer run failed: {err}",
                               facts={"engine": ENGINE, "error": err, "work_size": [work_w, work_h]})
        try:
            with Image.open(png) as im:
                expected = (n_layers * work_w, work_h)
                if (im.mode != "RGBA" or im.width < n_layers or im.width % n_layers
                        or (runner is None and im.size != expected)):
                    err = f"invalid layered.png layout: {im.mode} {im.width}x{im.height}, expected {n_layers} RGBA tiles"
                    if runner is None:
                        err += f" at {expected[0]}x{expected[1]} total"
                    return SplitResult([], reason=err, facts={"engine": ENGINE, "error": err})
                stitched = np.asarray(im)
        except OSError as exc:
            err = f"could not decode layered.png: {exc}"
            return SplitResult([], reason=err, facts={"engine": ENGINE, "error": err})
        raw_layers = _unstitch(stitched, n_layers)
        names = [nm for nm, _ in norm_asks]
        fitted = fit_to_source(src_rgb, raw_layers, names, fg_alpha=fg_alpha, is_cutout=is_cutout, seed=int(seed),
                               parts_meta=parts_meta)
        return SplitResult(
            fitted,
            reason="",
            facts={
                "engine": ENGINE,
                "seed": int(seed),
                "bucket": eff_bucket,
                "work_size": [work_w, work_h],
                "is_cutout": is_cutout,
                "prompt_notes": prompt_notes,
                "tier": plan["tier"],
                **({key: fitted[0]["facts"][key] for key in ("unowned_px", "assigned_crumb_px", "unnamed_px",
                                                           "unnamed", "unnamed_report", "source_opacity_specks",
                                                           "rest")} if fitted else {}),
            },
        )
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def outline_takes(source, asks, dest, *, runner=None, seeds=(17, 29)):
    """Ask Ming for two takes in one job and return only boolean outlines."""
    import cv2
    import numpy as np
    from PIL import Image

    rgb, alpha, cutout = _load_picture(source)
    height, width = rgb.shape[:2]
    bucket = card_plan(n_layers=len(asks))["bucket"]
    size = snap_work_size(width, height, bucket)
    prompt, _ = build_prompt(normalize_asks(asks), is_cutout=cutout,
                             backdrop_names=[a["name"] for a in asks if a.get("role") == "scene"])
    if alpha is not None:
        mix = alpha[..., None].astype(np.float32) / 255
        rgb = np.rint(rgb * mix + np.asarray(CUTOUT_PLATE_RGB) * (1 - mix)).astype(np.uint8)
    with tempfile.TemporaryDirectory(prefix="ming-outlines-", dir=dest) as stage:
        stage = Path(stage)
        image = stage / "input.png"
        Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS).save(image)
        steps = []
        for tag, seed in zip(("A", "B"), seeds):
            graph = stage / f"{tag}.json"
            graph.write_text(json.dumps(ming_graph(image.name, prompt, len(asks), *size, seed)))
            steps.append({"id": tag, "kind": "comfygraph", "graph": str(graph), "files": [str(image)],
                          "set": {"1.image": {"file": 0}}, "save": {"layered.png": "9"}, "seed": seed})
        reports, dirs = (runner or _default_runner)(steps, seeds[0])
        result = {}
        for tag in ("A", "B"):
            if reports.get(tag, {}).get("state") != "ok":
                raise RuntimeError(f"Ming take {tag} failed: {reports.get(tag, {}).get('error') or 'no draft'}")
            with Image.open(Path(dirs[tag]) / "layered.png") as draft:
                if draft.mode != "RGBA" or draft.size != (len(asks) * size[0], size[1]):
                    raise ValueError(f"Ming take {tag} has the wrong RGBA layout")
                strips = _unstitch(np.asarray(draft.getchannel("A")), len(asks))
            result[tag] = [cv2.resize(strip, (width, height), interpolation=cv2.INTER_LINEAR) >= 128
                           for strip in strips]
    return result

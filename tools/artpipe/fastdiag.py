"""Fast diagnostics: CPU-only facts about blatant image defects and the settings they are associated with.

`./art inspect IMAGE... --diag [GROUP,...]` (docs/dev/map/vision-review.md). Tier 0 is numpy, SciPy and PIL
arithmetic; nothing loads a model or touches the network. Every metric is returned with the normal range of
clean images of the same style (workflows/artpipe/tuning/fastdiag_ranges.json) and the settings it is
associated with. `outside` says only that a value lies outside that range; nothing here passes or fails.

Top-level imports stay stdlib-only so `--list` and `./art check` load at once.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from mask_distance import precise_distance

RANGES_REL = "workflows/artpipe/tuning/fastdiag_ranges.json"   # reported relative to the project root
RANGES = Path(__file__).resolve().parents[2] / RANGES_REL
RANGES_SCHEMA = "artpipe.fastdiag_ranges/1"
WORK_SIDE = 1024          # long side of the working copy for global statistics
NATIVE_CROP = 1024        # native-resolution crop for noise, blocking, grid and octave measures
MIN_ROW = 6               # a style row needs this many clean images, else the coarse class, then "all"

STYLES = {
    "photoreal": "rendered", "semi_real": "rendered", "painterly": "rendered", "toon_3d": "rendered",
    "cinematic_dark": "rendered",
    "cel_anime": "flat", "flat_vector": "flat", "chibi": "flat", "line_art": "line_art", "pixel_art": "pixel_art",
}
BUCKET_ASPECT_MAX = 2.4    # widest SDXL training bucket (1536x640); later 1 MP families train on the same range
COARSE = ("rendered", "flat", "line_art", "pixel_art")
# Native training area per model family (model cards); used only to report the ratio.
NATIVE_MP = {"sdxl": 1.05, "animagine": 1.05, "anime": 1.05, "klein": 1.05, "zimage": 1.05, "sd15": 0.26}

# group -> what it answers, tier, and per metric the settings it is known to move.
GROUPS: dict[str, dict] = {
    "file": {
        "what": "Size against requested, aspect, mode, bit depth, alpha present and used, truncation, ICC profile, "
                "embedded generation parameters, JPEG quality, format unsuited to the style.",
        "metrics": {"jpeg_quality": ["format"]},
    },
    "catastrophic": {
        "what": "Blank or uniform, black safety frame, magenta decode failure, pure noise, latent-grid or "
                "checkerboard artifacts, straight tile seams.",
        "metrics": {"lum_std": ["vae", "model"], "flat_share": ["vae", "model"], "black_share": ["model"],
                    "magenta_share": ["vae"], "autocorr": ["steps", "vae"], "grid_peak": ["vae", "upscale"],
                    "checker": ["vae", "upscale"], "seam_peak": ["tile_size", "overlap", "upscale"],
                    "seam_pitch_ratio": ["tile_size", "overlap", "upscale"],
                    "seam_count": ["tile_size", "overlap", "upscale"]},
    },
    "noise": {
        "what": "Residual noise left by too few steps, and waxy over-smoothing.",
        "metrics": {"noise_sigma": ["steps", "sampler", "scheduler"], "hf_mf": ["steps", "sampler", "scheduler"]},
    },
    "guidance": {
        "what": "Guidance burn (saturation clipping, harsh contrast, spiky histogram) and washed-out images "
                "(low chroma, flat contrast, cast).",
        "metrics": {"sat_clip": ["cfg", "lora_weight", "vae"], "chroma_p95": ["cfg", "lora_weight", "vae"],
                    "l_spread": ["cfg", "vae"], "spiky": ["cfg", "vae"], "cast": ["cfg", "vae"]},
    },
    "resolution": {
        "what": "Size against the model's native area and buckets, and duplicated subjects (autocorrelation).",
        "metrics": {"native_ratio": ["width", "height", "model"], "aspect_log": ["width", "height", "model"],
                    "dup_peak": ["width", "height"]},
    },
    "tone": {
        "what": "Shadow and highlight clipping, banding on gentle gradients, JPEG blocking.",
        "metrics": {"clip_black": ["cfg", "vae"], "clip_white": ["cfg", "vae"], "band_step": ["vae", "format"],
                    "blockiness": ["format"]},
    },
    "sharpness": {
        "what": "Global sharpness, subject against background, and upscale softness (missing top octave).",
        "metrics": {"lap_var": ["steps", "upscale"], "subject_bg": ["steps"], "octave": ["upscale", "width", "height"]},
    },
    "framing": {
        "what": "Subject box, edge contact, subject size, figure count and tilt on a flat or transparent background.",
        "metrics": {"area_share": ["width", "height", "prompt"], "max_contact": ["width", "height", "prompt"],
                    "figures": ["width", "height", "prompt"], "tilt": ["prompt"], "scene_tilt": ["prompt"]},
    },
    "matte": {
        "what": "Halo, fringe, specks, holes and partial alpha on transparent images; background spread on opaque ones.",
        "metrics": {"halo": ["cutout"], "fringe": ["cutout"], "specks": ["cutout"], "holes": ["cutout"],
                    "partial_share": ["cutout"], "bg_spread": ["prompt"],
                    **{metric: ["cutout", "model", "matte"] for metric in
                       ("speck_area_share", "stray_holes", "fringe_contrast", "edge_alpha_profile")}},
    },
    "style": {
        "what": "Pixel-art grid, palette and off-grid pixels; flat colour count and gradients; line-art purity; "
                "tile wrap seam.",
        "metrics": {"grid_strength": ["style", "lora_weight"], "off_grid": ["style", "lora_weight"],
                    "colours_95": ["style", "lora_weight"], "rare_share": ["style", "vae"],
                    "gradient_share": ["style"], "mid_share": ["style"], "wrap_seam": ["tileable"],
                    "aa_share": ["style", "lora_weight", "upscale"],
                    "scale_mix": ["style", "lora_weight", "upscale"],
                    "palette_cells": ["style", "lora_weight", "upscale"],
                    **{metric: ["style", "cfg", "lora_weight", "upscale"] for metric in
                       ("stroke_width_cv", "stroke_width_px", "stray_marks", "paper_purity", "grey_fill_share")}},
    },
    "sheet": {
        "what": "Sprite-sheet grid, baseline, scale, centre and occupied cells.",
        "metrics": {metric: ["columns", "rows", "size", "prompt"] for metric in
                    ("grid_regular", "baseline_spread", "baseline_share", "scale_spread",
                     "centre_spread", "empty_cells", "bleeding_cells")},
    },
    "text": {
        "what": "Glyph-like lines, corner marks, repeating watermarks and optional OCR.",
        "metrics": {metric: ["prompt", "negative", "lora", "lora_weight"] for metric in
                    ("text_components", "text_area_share", "corner_mark", "tile_watermark", "ocr_confidence", "gibberish")},
    },
    "hands": {
        "what": "Detected hands, native hand spans and visible digit counts.",
        "metrics": {metric: ["steps", "cfg", "model", "size"] for metric in
                    ("hands_found", "hands_not_judgeable")},
    },
    "body": {
        "what": "Detected people and faces, visible limb counts and unexplained foreground near the torso.",
        "metrics": {metric: ["steps", "cfg", "model", "prompt"] for metric in
                    ("people", "faces", "faces_per_person", "unexplained_limb_components")},
    },
    "prompt": {
        "what": "Image similarity to prompt phrases and the declared style.",
        "metrics": {metric: ["prompt", "cfg", "steps", "lora_weight"] for metric in
                    ("prompt_score", "style_score", "style_rank")},
    },
    "quality": {
        "what": "No-reference natural-image quality (NIQE).",
        "metrics": {"niqe": ["steps", "cfg", "upscale", "format"]},
    },
    "safety": {
        "what": "Offline image-safety classifier and its class probabilities.",
        "metrics": {"explicit_score": ["prompt", "negative", "model", "lora"]},
    },
    "input": {
        "what": "Similarity to the --init image against the requested denoise (copy-through or ignored input).",
        "metrics": {"init_corr": ["denoise"], "init_de": ["denoise"]},
    },
    "batch": {
        "what": "Near-duplicate pairs and diversity across the images of one call.",
        "metrics": {"max_pair_corr": ["seed", "cfg"], "mean_pair_corr": ["seed", "cfg"]},
    },
}
for _g in GROUPS.values():
    _g["tier"] = 0
GROUPS["text"]["tier"] = 1
GROUPS["hands"].update(tier=1, advisory_ranges=True)
GROUPS["body"].update(tier=1, advisory_ranges=True)
GROUPS["prompt"].update(tier=1, advisory_ranges=True)
GROUPS["safety"].update(tier=1, advisory_ranges=True)
GROUPS["quality"]["advisory_ranges"] = True
GROUPS["text"]["advisory_ranges"] = True
GROUPS["framing"]["advisory_metrics"] = {"scene_tilt"}
GROUPS["matte"]["advisory_metrics"] = {"specks", "holes", "fringe_contrast", "partial_share", "bg_spread"}
GROUPS["style"]["advisory_metrics"] = {"aa_share", "scale_mix", "palette_cells",
                                       "stroke_width_cv", "stroke_width_px", "stray_marks", "paper_purity"}
LINE_ART_METRICS = ("stroke_width_cv", "stroke_width_px", "stray_marks", "paper_purity", "grey_fill_share")
# Smallest difference that means anything for a metric: a normal range is never narrower than this on
# either side, so a style whose clean images all read 0 does not flag 0.001.
RESOLUTION = {
    "catastrophic.flat_share": 0.02, "catastrophic.black_share": 0.01, "catastrophic.magenta_share": 0.01,
    "catastrophic.seam_pitch_ratio": 0.1, "catastrophic.seam_count": 0.5, "framing.scene_tilt": 0.5,
    "catastrophic.autocorr": 0.01, "catastrophic.checker": 0.02, "catastrophic.seam_peak": 0.15,
    "catastrophic.grid_peak": 0.05, "guidance.sat_clip": 0.01, "guidance.chroma_p95": 0.005, "guidance.cast": 0.005,
    "guidance.l_spread": 0.02, "tone.clip_black": 0.01, "tone.clip_white": 0.01, "tone.band_step": 0.1,
    "tone.blockiness": 0.03, "framing.max_contact": 0.02, "framing.area_share": 0.02, "framing.tilt": 2.0,
    "matte.bg_spread": 0.01, "matte.partial_share": 0.01, "style.off_grid": 0.01, "style.rare_share": 0.01,
    "style.gradient_share": 0.02, "style.mid_share": 0.02, "style.wrap_seam": 0.1, "resolution.dup_peak": 0.03,
    "batch.max_pair_corr": 0.01, "batch.mean_pair_corr": 0.01,
    "input.init_corr": 0.01, "input.init_de": 0.005, "noise.noise_sigma": 0.1, "noise.hf_mf": 0.02,
    "sharpness.lap_var": 1.0, "sharpness.octave": 0.02, "sharpness.subject_bg": 0.1, "style.colours_95": 2,
    "style.grid_strength": 0.02, "resolution.native_ratio": 0.02, "resolution.aspect_log": 0.02,
    "guidance.spiky": 0.01, "file.jpeg_quality": 2.0, "matte.halo": 0.005, "matte.fringe": 0.01, "matte.specks": 1,
    "matte.speck_area_share": 0.00002, "matte.stray_holes": 0.5,
    "matte.fringe_contrast": 0.01, "matte.edge_alpha_profile": 0.2,
    "matte.holes": 1, "catastrophic.lum_std": 0.01, "framing.figures": 0.5,
    "sheet.grid_regular": 0.01, "sheet.baseline_spread": 1, "sheet.baseline_share": 0.01,
    "sheet.scale_spread": 0.02, "sheet.centre_spread": 0.01, "sheet.empty_cells": 0.5, "sheet.bleeding_cells": 0.5,
    "style.stroke_width_cv": 0.02, "style.stroke_width_px": 0.5, "style.stray_marks": 1,
    "style.paper_purity": 0.005, "style.grey_fill_share": 0.005,
    "style.aa_share": 0.01, "style.scale_mix": 0.01, "style.palette_cells": 2,
    "safety.explicit_score": 0.01,
    "quality.niqe": 0.5,
    "prompt.prompt_score": 0.01, "prompt.style_score": 0.01, "prompt.style_rank": 0.5,
    "body.people": 0.5, "body.faces": 0.5, "body.faces_per_person": 0.25,
    "body.unexplained_limb_components": 0.5,
    "hands.hands_found": 0.5, "hands.hands_not_judgeable": 0.5,
    "text.text_components": 0.5, "text.text_area_share": 0.005, "text.corner_mark": 0.2,
    "text.tile_watermark": 0.02, "text.ocr_confidence": 0.05, "text.gibberish": 0.1,
}
# Spreads and shares bounded by 0 and 1 whose clean values sit mid-range: their normal ranges are fitted in
# logit space, so an upper fence stays below 1 and a value pressed against 1 (a burnt full-range image) can lie
# outside. Shares that are mostly 0 stay linear: in logit space their tail would make the fence explode.
BOUNDED = {"guidance.l_spread", "resolution.dup_peak", "framing.area_share", "style.gradient_share", "style.mid_share",
           "input.init_corr", "catastrophic.autocorr", "batch.max_pair_corr", "batch.mean_pair_corr"}
DEFAULT_GROUPS = [g for g, spec in GROUPS.items() if spec["tier"] == 0 and g not in ("input", "batch", "quality")]


def catalogue() -> dict:
    return {name: {"tier": g["tier"], "what": g["what"], "metrics": sorted(g["metrics"]),
                   "associated": g["metrics"]} for name, g in GROUPS.items()}


def parse_groups(spec) -> list[str]:
    flat = [p.strip() for part in (spec or []) for p in str(part).split(",") if p.strip()]
    if not flat or flat == ["all"]:
        return list(GROUPS) if flat == ["all"] else list(DEFAULT_GROUPS)
    unknown = [g for g in flat if g not in GROUPS]
    if unknown:
        raise ValueError(f"Unknown diag groups {unknown}; known: {sorted(GROUPS)}")
    return list(dict.fromkeys(flat))


# ---------------------------------------------------------------- settings


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _embedded_prompt(graph):
    def text_from(link, seen):
        if not isinstance(link, list) or not link or not isinstance(link[0], (str, int)):
            return None
        key = str(link[0])
        if key in seen or len(seen) >= 32:
            return None
        seen.add(key)
        node = graph.get(key)
        if not isinstance(node, dict) or not isinstance(inputs := node.get("inputs"), dict):
            return None
        if isinstance(inputs.get("text"), str) and inputs["text"].strip():
            return inputs["text"]
        for name, value in inputs.items():
            if name.startswith(("conditioning", "positive")) and (text := text_from(value, seen)):
                return text
        return None

    for node in graph.values():
        if not isinstance(node, dict) or not isinstance(inputs := node.get("inputs"), dict):
            continue
        kind = str(node.get("class_type", ""))
        if kind.startswith(("KSampler", "SamplerCustom")) or kind.endswith("Guider"):
            if text := text_from(inputs.get("positive") or inputs.get("conditioning"), set()):
                return text
    return None


def embedded_settings(info: dict) -> dict:
    """Generation settings from a ComfyUI `prompt` chunk or an A1111 `parameters` chunk (empty when absent)."""
    out: dict = {}
    raw = info.get("prompt")
    if isinstance(raw, (str, bytes)):
        try:
            graph = json.loads(raw)
        except ValueError:
            graph = None
        if isinstance(graph, dict):
            out["source"] = "comfyui"
            if prompt := _embedded_prompt(graph):
                out["prompt"] = prompt
            for node in graph.values():
                if not isinstance(node, dict):
                    continue
                cls, inp = str(node.get("class_type", "")), node.get("inputs") or {}
                if cls.startswith("KSampler") or cls in ("SamplerCustom", "SamplerCustomAdvanced"):
                    for k in ("steps", "cfg", "sampler_name", "scheduler", "denoise", "seed", "noise_seed"):
                        if k in inp and not isinstance(inp[k], list):
                            out[{"sampler_name": "sampler", "noise_seed": "seed"}.get(k, k)] = inp[k]
                elif cls in ("BasicScheduler", "Flux2Scheduler") and not isinstance(inp.get("steps"), list):
                    out.setdefault("steps", inp.get("steps"))
                    if "scheduler" in inp:
                        out.setdefault("scheduler", inp["scheduler"])
                elif cls in ("CFGGuider",) and not isinstance(inp.get("cfg"), list):
                    out.setdefault("cfg", inp.get("cfg"))
                elif cls == "KSamplerSelect":
                    out.setdefault("sampler", inp.get("sampler_name"))
                elif cls.startswith("EmptyLatent") or cls.startswith("EmptySD3") or cls.startswith("EmptyFlux"):
                    for k in ("width", "height"):
                        if not isinstance(inp.get(k), list):
                            out[k] = inp.get(k)
                elif cls == "CheckpointLoaderSimple":
                    out["model"] = inp.get("ckpt_name")
                elif cls == "UNETLoader":
                    out["model"] = inp.get("unet_name")
                elif cls == "VAELoader":
                    out["vae"] = inp.get("vae_name")
                elif cls.startswith("LoraLoader"):
                    out.setdefault("loras", []).append({"name": inp.get("lora_name"), "weight": inp.get("strength_model")})
    raw = info.get("parameters")
    if isinstance(raw, str) and "Steps:" in raw:
        out["source"] = "a1111"
        head, _, tail = raw.rpartition("\n")
        if prompt := head.split("Negative prompt:", 1)[0].strip():
            out["prompt"] = prompt
        for part in tail.split(","):
            if ":" in part:
                k, v = (s.strip() for s in part.split(":", 1))
                key = {"Steps": "steps", "CFG scale": "cfg", "Sampler": "sampler", "Schedule type": "scheduler",
                       "Denoising strength": "denoise", "Seed": "seed", "Model": "model", "VAE": "vae"}.get(k)
                if key:
                    out[key] = _num(v) if key in ("steps", "cfg", "denoise", "seed") else v
                elif k == "Size" and "x" in v:
                    w, h = v.split("x", 1)
                    out["width"], out["height"] = _num(w), _num(h)
    return out


def _family(settings: dict) -> str | None:
    name = " ".join(str(settings.get(k) or "") for k in ("engine", "model")).lower()
    for key, fam in (("klein", "klein"), ("flux", "klein"), ("anima", "anime"), ("animagine", "animagine"),
                     ("xl", "sdxl"), ("sdxl", "sdxl"), ("zimage", "zimage"), ("z_image", "zimage"),
                     ("v1-5", "sd15"), ("sd15", "sd15")):
        if key in name:
            return fam
    return None


# ---------------------------------------------------------------- image preparation


_LIN_LUT = None


def oklab_u8(rgb):
    """`checks.colour.srgb_to_oklab` for uint8 sRGB through a 256-entry linearisation table, in float32."""
    import cv2
    import numpy as np
    from checks import colour

    global _LIN_LUT
    if _LIN_LUT is None:
        _LIN_LUT = colour.srgb_to_linear(np.arange(256, dtype=np.uint8), scale="byte").astype(np.float32)
    shape = rgb.shape
    pixels = np.asarray(rgb, dtype=np.uint8).reshape(-1, shape[-2], 3)
    linear = cv2.LUT(pixels, _LIN_LUT)
    lms = cv2.transform(linear, colour._OKLAB_M1.astype(np.float32))
    np.cbrt(lms, out=lms)
    return cv2.transform(lms, colour._OKLAB_M2.astype(np.float32)).reshape(shape)


class _Img:
    """Decoded image plus lazily derived arrays shared by the groups."""

    def __init__(self, path: str | Path):
        import numpy as np
        from PIL import Image, ImageFile, ImageOps

        self.path = str(path)
        self.facts: dict = {}
        self.truncated = False
        with Image.open(path) as src:
            self.format = src.format
            self.mode = src.mode
            self.info = dict(src.info)
            self.bits = {"1": 1, "I;16": 16, "I;16B": 16, "I": 32, "F": 32}.get(src.mode, 8)
            self.has_icc = bool(src.info.get("icc_profile"))
            self.quant = getattr(src, "quantization", None)
            try:
                src.load()
            except OSError as exc:
                self.truncated = True
                self.facts["truncated"] = str(exc)[:120]
                ImageFile.LOAD_TRUNCATED_IMAGES = True
                try:
                    src.load()
                finally:
                    ImageFile.LOAD_TRUNCATED_IMAGES = False
            im = ImageOps.exif_transpose(src)
            self.alpha_channel = "A" in im.getbands() or "transparency" in im.info
            rgba = im.convert("RGBA")
        self.rgba = np.asarray(rgba, dtype=np.uint8)
        self.h, self.w = self.rgba.shape[:2]
        alpha = self.rgba[..., 3]
        self.alpha_used = float((alpha < 250).mean()) if self.alpha_channel else 0.0
        self.transparent = self.alpha_used > 0.001 and bool((alpha >= 128).any())
        if self.transparent:
            a = alpha[..., None].astype(np.float32) / 255.0
            self.rgb = (self.rgba[..., :3] * a + 230.0 * (1 - a)).round().astype(np.uint8)
        else:
            self.rgb = self.rgba[..., :3]
        self._cache: dict = {}

    def get(self, name):
        if name not in self._cache:
            self._cache[name] = getattr(self, "_" + name)()
        return self._cache[name]

    def _detected_style(self):
        return detect_style(self)

    def _work(self):
        """RGB copy at most WORK_SIDE on the long side (box filter)."""
        import numpy as np
        from PIL import Image

        side = max(self.w, self.h)
        if side <= WORK_SIDE:
            return self.rgb
        f = WORK_SIDE / side
        size = (max(1, round(self.w * f)), max(1, round(self.h * f)))
        return np.asarray(Image.fromarray(self.rgb).resize(size, Image.Resampling.BOX))

    def _grey(self):
        import numpy as np

        return self.get("work").astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)

    def _oklab(self):
        return oklab_u8(self.get("work"))

    def _native_grey(self):
        """Native-resolution grey, centre crop at most NATIVE_CROP square."""
        import numpy as np

        if max(self.w, self.h) <= min(NATIVE_CROP, WORK_SIDE):
            return self.get("grey")
        y0 = max(0, (self.h - NATIVE_CROP) // 2)
        x0 = max(0, (self.w - NATIVE_CROP) // 2)
        crop = self.rgb[y0:y0 + NATIVE_CROP, x0:x0 + NATIVE_CROP]
        return crop.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)

    def _native_profiles(self):
        import numpy as np

        grey = self.get("native_grey")
        return tuple(np.abs(np.diff(grey, axis=axis)).mean(1 - axis) for axis in (1, 0))

    def _visible(self):
        """Visible-pixel mask on the working copy."""
        import numpy as np
        from PIL import Image

        if not self.transparent:
            return None
        g = self.get("work")
        a = Image.fromarray(self.rgba[..., 3]).resize((g.shape[1], g.shape[0]), Image.Resampling.BOX)
        return np.asarray(a) >= 128

    def _qcounts(self):
        """Counts of 5-bit-per-channel colours over visible working pixels, largest first."""
        import numpy as np

        g = self.get("work")
        vis = self.get("visible")
        px = g[vis] if vis is not None else g.reshape(-1, 3)
        q = (px >> 3).astype(np.int32)
        packed = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
        counts = np.bincount(packed, minlength=1 << 15)
        counts = np.sort(counts[counts > 0])[::-1]
        return counts

    def _fg(self):
        """(foreground mask, background kind) on a copy at most 512 px, or (None, None) on a busy background."""
        import numpy as np
        from PIL import Image
        from checks import figure

        side = max(self.w, self.h)
        f = min(1.0, 512 / side)
        size = (max(1, round(self.w * f)), max(1, round(self.h * f)))
        small = np.asarray(Image.fromarray(self.rgba).resize(size, Image.Resampling.BOX))
        try:
            mask, bg = figure.foreground(small)
        except (ValueError, IndexError):
            return None, None
        if mask is None or (bg is None and not self.transparent):
            return None, None
        return np.asarray(mask, bool), ("transparent" if self.transparent else "flat")


def _r(v, nd=4):
    if v is None:
        return None
    v = float(v)
    return round(v, nd) if math.isfinite(v) else None


def _box_mean(x, k):
    import cv2

    if x.ndim == 1:
        return cv2.blur(x[None], (k, 1), borderType=cv2.BORDER_REFLECT)[0]
    return cv2.blur(x, (k, k), borderType=cv2.BORDER_REFLECT)


def _channel_extrema(rgb):
    import numpy as np

    r, g, b = np.moveaxis(rgb, -1, 0)
    return np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)


def _colour_steps(rgb, axis):
    import numpy as np

    d = np.abs(np.diff(rgb, axis=axis))
    return np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2])


def _phase_ratio(profile, period):
    """Mean of the strongest phase of a 1-D difference profile against the median phase."""
    import numpy as np

    n = (len(profile) // period) * period
    if n < period * 4:
        return None
    ph = profile[:n].reshape(-1, period).mean(0)
    med = float(np.median(ph))
    return float(ph.max() / med) if med > 1e-6 else None


# ---------------------------------------------------------------- groups


# The standard JPEG luminance table (ITU T.81 annex K), in the zigzag order PIL reports.
_JPEG_LUMA = (16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40, 26, 24, 22, 22, 24, 49, 35, 37, 29,
              40, 58, 51, 61, 60, 57, 51, 56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56, 80, 109, 81, 87, 95,
              98, 103, 104, 103, 62, 77, 113, 121, 112, 100, 120, 92, 101, 103, 99)


def sorted_std(n):
    return _JPEG_LUMA[:n]


def g_file(img: _Img, settings: dict, style: str | None) -> dict:
    out = {"size": [img.w, img.h], "aspect": _r(img.w / img.h), "format": img.format, "mode": img.mode,
           "bit_depth": img.bits, "alpha_present": img.alpha_channel, "alpha_used": _r(img.alpha_used),
           "icc_profile": img.has_icc, "truncated": img.truncated}
    req_w, req_h = _num(settings.get("width")), _num(settings.get("height"))
    if req_w and req_h:
        out["requested"] = [int(req_w), int(req_h)]
        out["size_matches"] = [img.w, img.h] == [int(req_w), int(req_h)]
        out["requested_aspect"] = _r(req_w / req_h)
    if img.quant:
        # libjpeg scales the standard luminance table by S percent; S = 200 - 2Q above Q 50, else 5000 / Q.
        t0 = list(img.quant.get(0) or next(iter(img.quant.values())))
        ratios = sorted(q * 100.0 / s for q, s in zip(t0, sorted_std(len(t0))))
        scale = ratios[len(ratios) // 2]
        q = (200.0 - scale) / 2.0 if scale <= 100 else 5000.0 / scale
        out["jpeg_quality"] = _r(max(1.0, min(100.0, q)), 1)
    if isinstance(settings.get("sheet"), dict):
        for key in ("columns", "rows"):
            if key in settings["sheet"]:
                settings.setdefault(key, settings["sheet"][key])
    emb = embedded_settings(img.info)
    if emb:
        out["embedded"] = emb
    if img.format == "JPEG" and STYLES.get(style, style) in ("pixel_art", "line_art", "flat"):
        img.facts["format_unsuited"] = f"JPEG for {style}: lossy blocks and ringing on hard edges"
    if img.alpha_channel and img.alpha_used == 0.0:
        img.facts["alpha_unused"] = "alpha channel present, every pixel opaque"
    if "size_matches" in out and not out["size_matches"]:
        img.facts["size_mismatch"] = f"{img.w}x{img.h} against requested {out['requested'][0]}x{out['requested'][1]}"
    return out


def _periodic_seams(img: _Img) -> dict:
    import cv2
    import numpy as np
    from scipy.ndimage import median_filter

    grey = cv2.cvtColor(img.rgb, cv2.COLOR_RGB2GRAY)
    best = (1.0, None, 0, None)
    for axis, source in (("x", grey), ("y", grey.T)):
        h, w = source.shape
        if w < 193 or h < 2:
            continue
        bands = []
        rank = 0.4 * (h - 1)
        lo, hi = int(rank), math.ceil(rank)
        for x in range(0, w - 1, 256):
            band = np.ascontiguousarray(source[:, x:min(w, x + 257)].T, dtype=np.int16)
            steps = np.abs(np.diff(band, axis=0))
            steps.partition((lo, hi), axis=1)
            bands.append(steps[:, lo] + (rank - lo) * (steps[:, hi] - steps[:, lo]))
        profile = np.concatenate(bands)
        hp = profile - median_filter(profile, size=33, mode="nearest")
        floor = max(0.5, float(np.median(profile)))
        sigma = float(np.median(np.abs(hp - np.median(hp))))
        for pitch in range(64, min(1024, (w - 1) // 3) + 1, 8):
            centre = np.arange(pitch - 1, w - 2, pitch)
            peaks = np.maximum.reduce([hp[centre - 1], hp[centre], hp[centre + 1]])
            count = int(np.count_nonzero(peaks > max(3 * sigma, 1.5)))
            if count < 3:
                continue
            # A subharmonic can contain all real seams plus quiet positions. Average over both.
            ratio = 1 + float(peaks.mean()) / floor
            if ratio > best[0]:
                best = (ratio, pitch, count, axis)
    ratio, pitch, count, axis = best
    return {"seam_pitch": pitch, "seam_pitch_ratio": _r(ratio), "seam_count": count, "seam_axis": axis}


def _scene_angle(img: _Img) -> dict:
    import cv2
    import numpy as np

    g = img.get("grey")
    scale = min(1.0, 512 / max(g.shape))
    w, h = max(1, round(g.shape[1] * scale)), max(1, round(g.shape[0] * scale))
    work = cv2.resize(np.uint8(g), (w, h), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(work, 40, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, max(10, round(0.06 * w)),
                            minLineLength=max(4, round(0.15 * w)), maxLineGap=max(1, round(0.02 * w)))
    if lines is None:
        return {"scene_tilt": None, "scene_lines": 0}
    end = lines.reshape(-1, 4)
    dx, dy = end[:, 2] - end[:, 0], end[:, 3] - end[:, 1]
    angle = (np.degrees(np.arctan2(-dy, dx)) + 45) % 90 - 45
    length = np.hypot(dx, dy)
    keep = np.abs(angle) < 20
    angle, length = angle[keep], length[keep]
    if not len(angle):
        return {"scene_tilt": None, "scene_lines": 0}
    order = np.argsort(angle)
    median = angle[order][np.searchsorted(length[order].cumsum(), 0.5 * length.sum())]
    return {"scene_tilt": _r(float(median)), "scene_lines": len(angle)}


def g_catastrophic(img: _Img, settings: dict, style: str | None) -> dict:
    import cv2
    import numpy as np

    g = img.get("grey")
    w = img.get("work")
    grey_std = float(g.std())
    std = grey_std / 255.0
    counts = img.get("qcounts")
    flat = float(counts[0] / counts.sum()) if len(counts) else 1.0
    black = float(((w[..., 0] < 10) & (w[..., 1] < 10) & (w[..., 2] < 10)).mean())
    magenta = float(((w[..., 0] > 200) & (w[..., 2] > 200) & (w[..., 1] < 60)).mean())
    if grey_std < 1e-3:
        ac = 1.0
    else:
        a = []
        for x, y in ((g[:, :-1], g[:, 1:]), (g[:-1], g[1:])):
            xs, ys = x - x.mean(), y - y.mean()
            den = float(np.sqrt((xs * xs).sum() * (ys * ys).sum()))
            a.append(float((xs * ys).sum()) / den if den > 0 else 1.0)
        ac = float(np.mean(a))
    ng = img.get("native_grey")
    gp = []
    for prof in img.get("native_profiles"):
        for period in (16, 32):
            v = _phase_ratio(prof, period)
            if v is not None:
                gp.append(v)
    chk = np.abs(ng[:-1, :-1] - ng[1:, :-1] - ng[:-1, 1:] + ng[1:, 1:]).mean() / 4.0
    grad = 0.5 * (np.abs(np.diff(ng, axis=0)).mean() + np.abs(np.diff(ng, axis=1)).mean())
    # Straight seam: a column (or row) whose step, averaged along the line over 1/8 of its length, persists over at
    # least 60 % of the line. Content edges change sign and position from line to line and average out; a
    # brightness offset between two tiles is the same step on every line.
    from scipy import ndimage

    sp = []
    for axis in (1, 0):
        d = np.diff(g, axis=axis)
        if axis == 0:
            d = d.T
        n = d.shape[1]
        if n < 64 or d.shape[0] < 32:
            continue
        ds = cv2.blur(d, (1, max(3, d.shape[0] // 8)), borderType=cv2.BORDER_REPLICATE)
        transitions = np.ascontiguousarray(np.abs(ds[::2]).T)
        prof = np.percentile(transitions, 40, axis=1, overwrite_input=True)
        base = ndimage.median_filter(prof, size=17, mode="nearest")
        lo, hi = int(0.03 * n), int(0.97 * n)
        sp.append(float(((prof + 0.5) / (base + 0.5))[lo:hi].max()))
    if std < 0.01:
        img.facts["uniform"] = f"luminance std {std:.4f}: blank or single colour"
    if black > 0.97:
        img.facts["black_frame"] = f"{black:.3f} of pixels black (safety-filter or failed decode frame)"
    if magenta > 0.5:
        img.facts["magenta_frame"] = f"{magenta:.3f} of pixels magenta (decode failure colour)"
    return {"lum_std": _r(std), "flat_share": _r(flat), "black_share": _r(black), "magenta_share": _r(magenta),
            "autocorr": _r(ac), "grid_peak": _r(max(gp)) if gp else None,
            "checker": _r(chk / grad) if grad > 1e-6 else None, "seam_peak": _r(max(sp)) if sp else None,
            **_periodic_seams(img)}


def g_noise(img: _Img, settings: dict, style: str | None) -> dict:
    import cv2
    import numpy as np

    ng = img.get("native_grey")
    if min(ng.shape) < 16:
        return {"noise_sigma": None, "hf_mf": None}
    # Immerkaer (1996) fast noise estimate per 32 px block; the noise floor is the 10th percentile over blocks,
    # so texture and edges (which raise only some blocks) do not count, while added noise raises every block.
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    resp = np.abs(cv2.filter2D(ng, -1, k, borderType=cv2.BORDER_REFLECT))[1:-1, 1:-1]
    bs = 32 if min(resp.shape) >= 128 else 8
    bh, bw = resp.shape[0] // bs, resp.shape[1] // bs
    blocks = resp[:bh * bs, :bw * bs].reshape(bh, bs, bw, bs).mean((1, 3)).ravel()
    sigma = float(math.sqrt(math.pi / 2.0) * np.percentile(blocks, 10) / 6.0) if blocks.size else None
    b1 = _box_mean(ng, 3)
    b4 = _box_mean(ng, 9)
    hf = float(((ng - b1) ** 2).mean())
    mf = float(((b1 - b4) ** 2).mean())
    return {"noise_sigma": _r(sigma, 3), "hf_mf": _r(hf / mf) if mf > 1e-6 else None}


def g_guidance(img: _Img, settings: dict, style: str | None) -> dict:
    import numpy as np

    w = img.get("work")
    lab = img.get("oklab")
    vis = img.get("visible")
    sel = vis if vis is not None else np.ones(w.shape[:2], bool)
    mx, mn = _channel_extrema(w)
    clipped = ((mx == 255) | (mn == 0)) & ((mx - mn) > 64)
    sel = sel.copy()
    sel[1::2] = False                               # every other row: percentiles on half the pixels
    L, a, b = lab[sel].T
    chroma = np.hypot(a, b)
    g = img.get("grey")[sel].astype(np.int32).clip(0, 255)
    hist = np.bincount(g, minlength=256).astype(np.float64)
    from scipy import ndimage

    smooth = ndimage.median_filter(hist, size=5, mode="nearest")
    spiky = float(np.abs(hist - smooth).sum() / max(1.0, hist.sum()))
    neutral = (chroma < 0.04) & (L > 0.5)
    if neutral.mean() > 0.01:
        ca, cb = float(a[neutral].mean()), float(b[neutral].mean())
    else:
        ca, cb = float(a.mean()), float(b.mean())
    return {"sat_clip": _r(float(clipped[sel].mean())), "chroma_p95": _r(float(np.percentile(chroma, 95))),
            "l_spread": _r(float(np.ptp(np.percentile(L, (1, 99))))), "spiky": _r(spiky),
            "cast": _r(math.hypot(ca, cb)), "cast_ab": [_r(ca), _r(cb)]}


def g_resolution(img: _Img, settings: dict, style: str | None) -> dict:
    import numpy as np
    from PIL import Image

    mp = img.w * img.h / 1e6
    fam = _family(settings)
    mult = next((m for m in (64, 32, 16, 8) if img.w % m == 0 and img.h % m == 0), 1)
    out = {"megapixels": _r(mp, 3), "family": fam, "multiple_of": mult, "aspect_log": _r(abs(math.log(img.w / img.h))),
           "native_ratio": _r(mp / NATIVE_MP[fam], 3) if fam in NATIVE_MP else None}
    # Secondary autocorrelation peak of an edge map: a duplicated subject repeats its edges at one shift.
    g = img.get("grey")
    f = 256 / max(g.shape)
    small = np.asarray(Image.fromarray(g.astype(np.uint8)).resize(
        (max(8, round(g.shape[1] * f)), max(8, round(g.shape[0] * f))), Image.Resampling.BOX), np.float32)
    e = np.hypot(np.diff(small, axis=1)[:-1], np.diff(small, axis=0)[:, :-1])
    e = e - e.mean()
    if float((e * e).sum()) <= 1e-6:
        out.update(dup_peak=None, dup_shift=None)
        return out
    H, W = e.shape
    from scipy import fft

    F = fft.rfft2(e, s=(2 * H, 2 * W))
    ac = fft.irfft2(F * np.conj(F), s=(2 * H, 2 * W))
    ac = fft.fftshift(ac) / ac[0, 0]
    cy, cx = H, W
    ys, xs = np.ogrid[-cy:cy, -cx:cx]
    # Normalise by overlap so long shifts are not penalised, and drop the central lobe and tiny overlaps.
    overlap = (H - np.abs(ys)).clip(1) * (W - np.abs(xs)).clip(1) / float(H * W)
    acn = ac / overlap
    keep = ((np.abs(xs) > 0.15 * W) | (np.abs(ys) > 0.15 * H)) & (overlap > 0.35)
    acn = np.where(keep, acn, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(acn)), acn.shape)
    out["dup_peak"] = _r(float(acn[iy, ix]))
    out["dup_shift"] = [_r((ix - cx) / W, 3), _r((iy - cy) / H, 3)]
    if fam in NATIVE_MP and abs(math.log(img.w / img.h)) > math.log(BUCKET_ASPECT_MAX):
        img.facts["off_bucket_aspect"] = (f"aspect {img.w / img.h:.2f} beyond the widest training buckets "
                                          f"(about {BUCKET_ASPECT_MAX}:1) for {fam}")
    if fam in NATIVE_MP and not 0.55 <= mp / NATIVE_MP[fam] <= 1.6:
        img.facts["off_native_area"] = f"{mp:.2f} MP against about {NATIVE_MP[fam]} MP native for {fam}"
    return out


def g_tone(img: _Img, settings: dict, style: str | None) -> dict:
    if "tone_group" in img._cache:
        return dict(img._cache["tone_group"])
    out = _tone(img)
    img._cache["tone_group"] = dict(out)
    return out


def _tone(img: _Img) -> dict:
    import numpy as np

    g = img.get("grey")
    vis = img.get("visible")
    sel = vis if vis is not None else np.ones(g.shape, bool)
    gs = g[sel]
    out = {"clip_black": _r(float((gs <= 2).mean())), "clip_white": _r(float((gs >= 253).mean()))}
    # Banding: on gentle gradients (mean slope 0.2..2.5 levels/px over 9x9), the height of the non-zero steps.
    gi = np.round(g)
    dx = np.abs(np.diff(gi, axis=1))[:-1]
    dy = np.abs(np.diff(gi, axis=0))[:, :-1]
    slope = _box_mean(dx + dy, 9)
    gentle = (slope >= 0.2) & (slope <= 2.5) & sel[:-1, :-1]
    share = float(gentle.mean())
    steps = np.concatenate([dx[gentle], dy[gentle]])
    steps = steps[steps > 0]
    out["gradient_share"] = _r(share)
    out["band_step"] = _r(float(steps.mean()), 3) if share > 0.02 and steps.size > 200 else None
    vals = []
    for prof in img.get("native_profiles"):
        n = (len(prof) // 8) * 8
        if n >= 64:
            ph = prof[:n].reshape(-1, 8).mean(0)
            med = float(np.median(ph))
            if med > 1e-6:
                vals.append(float(ph[7] / med))
    out["blockiness"] = _r(float(np.mean(vals))) if vals else None
    return out


def g_sharpness(img: _Img, settings: dict, style: str | None) -> dict:
    import cv2
    import numpy as np
    from PIL import Image

    g = img.get("grey")
    lap = cv2.Laplacian(g, -1, ksize=1, borderType=cv2.BORDER_REFLECT)
    out = {"lap_var": _r(float(lap.var()), 2)}
    fg, _ = img.get("fg")
    if fg is not None and 0.02 < fg.mean() < 0.95:
        m = np.asarray(Image.fromarray(fg.astype(np.uint8) * 255).resize((g.shape[1], g.shape[0]),
                                                                        Image.Resampling.NEAREST)) > 0
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        inner = cv2.erode(m.astype(np.uint8), cross, iterations=3, borderValue=0).astype(bool)
        outer = cv2.erode((~m).astype(np.uint8), cross, iterations=3, borderValue=0).astype(bool)
        if inner.sum() > 200 and outer.sum() > 200:
            vb = float(lap[outer].var())
            out["subject_bg"] = _r(math.log10((float(lap[inner].var()) + 1.0) / (vb + 1.0)), 3)
    ng = img.get("native_grey")
    h, w = ng.shape
    if min(h, w) >= 64:
        h2, w2 = h // 2 * 2, w // 2 * 2
        x = ng[:h2, :w2]
        down = x.reshape(h2 // 2, 2, w2 // 2, 2).mean((1, 3))
        up = np.asarray(Image.fromarray(down).resize((w2, h2), Image.Resampling.BICUBIC), np.float32)
        grad = 0.5 * (np.abs(np.diff(x, axis=0)).mean() + np.abs(np.diff(x, axis=1)).mean())
        out["octave"] = _r(float(np.abs(x - up).mean()) / grad, 4) if grad > 1e-6 else None
    return out


def g_framing(img: _Img, settings: dict, style: str | None) -> dict:
    import numpy as np

    fg, bg = img.get("fg")
    if fg is None or not fg.any():
        return {"background": "busy", "area_share": None, "max_contact": None, "figures": None, "tilt": None, **_scene_angle(img)}
    h, w = fg.shape
    ys, xs = np.nonzero(fg)
    box = [_r(xs.min() / w, 3), _r(ys.min() / h, 3), _r((xs.max() + 1) / w, 3), _r((ys.max() + 1) / h, 3)]
    contact = {"top": _r(float(fg[0].mean()), 3), "bottom": _r(float(fg[-1].mean()), 3),
               "left": _r(float(fg[:, 0].mean()), 3), "right": _r(float(fg[:, -1].mean()), 3)}
    import refbrief_image as ri

    try:
        figs = len(ri.split_figures(fg)["figures"])
    except (ValueError, IndexError):
        figs = None
    tilt = None
    cy, cx = ys.mean(), xs.mean()
    cov = np.cov(np.stack([xs - cx, ys - cy]))
    ev, evec = np.linalg.eigh(cov)
    if ev[0] > 0 and ev[1] / ev[0] > 2.0:
        vx, vy = evec[:, 1]
        ang = math.degrees(math.atan2(vx, vy))
        ang = (ang + 90) % 180 - 90
        tilt = _r(ang if abs(ang) <= 45 else (ang - math.copysign(90, ang)), 2)
    return {"background": bg, "box": box, "area_share": _r(float(fg.mean())), "contact": contact,
            "max_contact": _r(max(contact.values())), "figures": figs, "tilt": tilt}


def _matte_shape(img: _Img, solid) -> dict:
    import cv2
    import numpy as np
    from scipy import ndimage

    alpha = img.rgba[..., 3]
    h, w = alpha.shape
    if not solid.any():
        return {"speck_area_share": None, "stray_holes": None, "fringe_contrast": None, "edge_alpha_profile": None}
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(solid), connectivity=8)
    sizes = stats[:, cv2.CC_STAT_AREA]
    largest = int(np.argmax(sizes[1:]) + 1)
    body = labels == largest
    body_area = int(sizes[largest])
    tiny = np.flatnonzero((sizes > 0) & (sizes < 0.0005 * alpha.size))
    tiny = tiny[(tiny > 0) & (tiny != largest)]
    speck_area = 0
    if len(tiny):
        dist = precise_distance(body)
        far = ndimage.minimum(dist, labels, index=tiny) > 0.02 * math.hypot(h, w)
        speck_area = int(sizes[tiny[far]].sum())

    enclosed = ndimage.binary_fill_holes(body) & ~solid
    _, _, hole_stats, _ = cv2.connectedComponentsWithStats(np.uint8(enclosed), connectivity=4)
    _, _, hw, hh, area = hole_stats[1:].T
    compact = ((area < 0.005 * body_area) & (area >= 4) & (area > 0.6 * hw * hh)
               & (np.maximum(hw, hh) <= 3.5 * np.minimum(hw, hh)))

    edge = (alpha >= 16) & (alpha <= 240)
    yy, xx = np.nonzero(edge)
    unmatched = np.arange(len(yy))
    halo_edges, interiors = [], []
    offsets = sorted((dy * dy + dx * dx, dy, dx) for dy in range(-3, 4) for dx in range(-3, 4)
                     if 0 < dy * dy + dx * dx <= 9)
    for _, dy, dx in offsets:
        if not unmatched.size:
            break
        py = yy[unmatched] + dy
        px = xx[unmatched] + dx
        inside = (py >= 0) & (py < h) & (px >= 0) & (px < w)
        keep = inside & (alpha[py.clip(0, h - 1), px.clip(0, w - 1)] >= 241)
        if keep.any():
            picked = unmatched[keep]
            halo_edges.append(img.rgba[yy[picked], xx[picked], :3])
            interiors.append(img.rgba[py[keep], px[keep], :3])
            unmatched = unmatched[~keep]
    contrast = None
    if halo_edges:
        edge_lab = oklab_u8(np.concatenate(halo_edges))
        core_lab = oklab_u8(np.concatenate(interiors))
        contrast = _r(float(np.percentile(np.linalg.norm(edge_lab - core_lab, axis=1), 90)))
    outlines, _ = cv2.findContours(np.uint8(solid), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in outlines)
    ramp_area = np.count_nonzero((alpha >= 26) & (alpha <= 229))
    return {"speck_area_share": _r(speck_area / body_area, 6), "stray_holes": int(compact.sum()),
            "fringe_contrast": contrast, "edge_alpha_profile": _r(ramp_area / perimeter) if perimeter else None}


def g_matte(img: _Img, settings: dict, style: str | None) -> dict:
    import numpy as np
    from scipy import ndimage

    if not img.transparent:
        from checks import figure

        _, spread = figure.border_colour(img.get("work"), width=4, return_spread=True)
        return {"transparent": False, "bg_spread": _r(float(spread) / 255.0)}
    import qacheck

    a = img.rgba[..., 3]
    vis = a > 0
    solid = a >= 128
    out = {"transparent": True, "halo": _r(qacheck._halo(img.rgba)),
           "partial_share": _r(float(((a > 0) & (a < 255)).sum() / max(1, vis.sum())))}
    lab, n = ndimage.label(solid)
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        tiny = sizes < max(4, 0.0005 * a.size)
        out["specks"] = int(tiny.sum()) if len(sizes) > 1 else 0
    else:
        out["specks"] = 0
    holes = ndimage.binary_fill_holes(solid) & ~solid
    hl, hn = ndimage.label(holes)
    hs = np.bincount(hl.ravel())[1:] if hn else np.array([])
    out["holes"] = int((hs >= max(4, 0.0001 * a.size)).sum())
    edge = (a >= 16) & (a <= 240)
    core = ndimage.binary_erosion(a == 255, iterations=1)
    near = ndimage.binary_dilation(edge, iterations=3) & core
    if edge.sum() > 50 and near.sum() > 50:
        lum = img.rgba[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        out["fringe"] = _r(abs(float(lum[edge].mean()) - float(lum[near].mean())) / 255.0)
    else:
        out["fringe"] = None
    out.update(_matte_shape(img, solid))
    return out


def _grid(ng, profiles=None):
    """(period, strength): the lag in 3..32 where the high-passed difference profiles best repeat."""
    import numpy as np

    scores = np.zeros(33)
    used = 0
    if profiles is None:
        profiles = (np.abs(np.diff(ng, axis=1)).mean(0), np.abs(np.diff(ng, axis=0)).mean(1))
    for p in profiles:
        if len(p) < 96:
            continue
        p = p - _box_mean(p.astype(np.float32), 65)
        den = float((p * p).sum())
        if den <= 1e-9:
            continue
        used += 1
        for lag in range(3, 33):
            scores[lag] += float((p[:-lag] * p[lag:]).sum()) / den
    if not used:
        return None, 0.0
    scores /= used
    lag = int(np.argmax(scores[3:])) + 3
    if scores[lag] <= 0:
        return None, 0.0
    # Prefer the fundamental: a smaller lag that divides this one and scores nearly as high.
    for d in range(3, lag):
        if lag % d == 0 and scores[d] >= 0.8 * scores[lag]:
            lag = d
            break
    return lag, float(scores[lag])


def _exact_grid(rgb, ng) -> int:
    """Cell size of an exact pixel grid (nearest-neighbour upscaled sprite), 0 when there is none.

    The largest step in 2..16 where at least 90 % of the colour steps (grey change above 8 levels) fall on one
    phase of the step, in both axes, and at least 80 % of the cells are a single colour."""
    import numpy as np

    rgb = rgb[:NATIVE_CROP, :NATIVE_CROP]
    ng = ng[: rgb.shape[0], : rgb.shape[1]] if ng.shape[:2] != rgb.shape[:2] else ng
    import cv2
    profiles = [(np.abs(np.diff(ng, axis=axis)) > 8.0).sum(1 - axis) for axis in (1, 0)]
    for step in (16, 12, 10, 8, 6, 5, 4, 3, 2):
        ok = True
        phases = []
        for prof in profiles:
            n = (len(prof) // step) * step
            if n < 4 * step:
                ok = False
                break
            ph = prof[:n].reshape(-1, step).sum(0)
            total = ph.sum()
            if total >= 20 and ph.max() < 0.9 * total:
                ok = False
                break
            phases.append((int(np.argmax(ph)) + 1) % step if total else 0)
        if not ok:
            continue
        ox, oy = phases
        h, w = rgb.shape[:2]
        th, tw = (h - oy) // step, (w - ox) // step
        if th < 4 or tw < 4:
            continue
        crop = rgb[oy:oy + th * step, ox:ox + tw * step]
        span = cv2.morphologyEx(crop, cv2.MORPH_GRADIENT, np.ones((step, step), np.uint8), anchor=(0, 0))
        uniform = _channel_extrema(span[::step, ::step])[0] <= 6
        if float(uniform.mean()) >= 0.8:
            return step
    return 0


def _off_grid(ng, period, profiles=None):
    """Share of pixels that differ by more than 8 grey levels from their grid cell's median."""
    import numpy as np

    phase = []
    if profiles is None:
        profiles = (np.abs(np.diff(ng, axis=1)).mean(0), np.abs(np.diff(ng, axis=0)).mean(1))
    for prof in profiles:
        n = (len(prof) // period) * period
        phase.append((int(np.argmax(prof[:n].reshape(-1, period).mean(0))) + 1) % period)
    ox, oy = phase
    h, w = ng.shape
    th, tw = (h - oy) // period, (w - ox) // period
    if th < 4 or tw < 4:
        return None
    c = ng[oy:oy + th * period, ox:ox + tw * period].reshape(th, period, tw, period)
    ordered = c.transpose(0, 2, 1, 3).copy().reshape(th, tw, -1)
    med = np.median(ordered, axis=-1, overwrite_input=True)
    return float((np.abs(c - med[:, None, :, None]) > 8.0).mean())


def _pixel_pitch(rgb, known):
    """Use colour-step phase on both axes, including softened steps."""
    import numpy as np

    profiles = [_colour_steps(rgb.astype(np.int16), axis).mean(1 - axis)
                for axis in (1, 0)]
    scores = {}
    for pitch in range(2, min(33, min(rgb.shape[:2]) // 5 + 1)):
        evidence = []
        for p in profiles:
            n = len(p) // pitch * pitch
            phase = p[:n].reshape(-1, pitch).mean(0)
            phase -= phase.mean()
            sinusoid = np.exp(-2j * np.pi * np.arange(pitch) / pitch)
            evidence.append(abs(phase @ sinusoid) / max(1, pitch * p.mean()))
        score = min(evidence)
        scores[pitch] = score
    peak = max(scores.values(), default=0.0)
    if peak < 0.04:
        return known
    return max(pitch for pitch, score in scores.items() if score >= peak * (0.65 if peak > 0.4 else 0.85))


def _cell_palette_size(medians, lab) -> int:
    """Count representative cell colours with an Oklab radius of 0.02."""
    import numpy as np
    from scipy.spatial import cKDTree

    rgb = medians.reshape(-1, 3).astype(np.int32)
    packed = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    _, index, frequency = np.unique(packed, return_index=True, return_counts=True)
    colours = lab.reshape(-1, 3)[index]
    tree = cKDTree(colours)
    seen = np.zeros(len(index), dtype=bool)
    count = 0
    for i in np.argsort(-frequency, kind="stable"):
        if not seen[i]:
            seen[tree.query_ball_point(colours[i], 0.02)] = True
            count += 1
    return count


def _pixel_extras(img: _Img, ng, known) -> dict:
    from itertools import combinations

    import numpy as np

    y0, x0 = max(0, (img.h - NATIVE_CROP) // 2), max(0, (img.w - NATIVE_CROP) // 2)
    rgb = img.rgb[y0:y0 + ng.shape[0], x0:x0 + ng.shape[1]]
    pitch = _pixel_pitch(rgb, known)
    if not pitch:
        return {"aa_share": None, "scale_mix": None, "cells": None, "palette_cells": None}
    phases = []
    for axis in (1, 0):
        profile = np.abs(np.diff(ng, axis=axis)).mean(1 - axis)
        n = len(profile) // pitch * pitch
        if n == 0:
            return {"aa_share": None, "scale_mix": None, "cells": None, "palette_cells": None}
        phase = profile[:n].reshape(-1, pitch).mean(0)
        angles = 2 * np.pi * np.arange(pitch) / pitch
        peak = np.angle(phase @ np.exp(1j * angles)) * pitch / (2 * np.pi)
        phases.append((round(peak) + 1) % pitch)
    ox, oy = phases
    h, w = ng.shape
    nh, nw = (h - oy) // pitch, (w - ox) // pitch
    if min(nh, nw) < 3:
        return {"aa_share": None, "scale_mix": None, "cells": None, "palette_cells": None}
    block = rgb[oy:oy + nh * pitch, ox:ox + nw * pitch].reshape(nh, pitch, nw, pitch, 3)
    med = np.median(block, axis=(1, 3)).astype(np.uint8)
    labs = oklab_u8(med)
    colour_bins = np.rint(labs / 0.02).astype(np.int16)
    _, idx, counts = np.unique(colour_bins.reshape(-1, 3), axis=0, return_inverse=True, return_counts=True)
    rare = (counts[idx] < max(2, 0.005 * nh * nw)).reshape(nh, nw)
    rare_inner = rare[1:-1, 1:-1]
    inner = labs[1:-1, 1:-1][rare_inner]
    blend = np.zeros(len(inner), dtype=bool)
    neighbours = [labs[y:y + nh - 2, x:x + nw - 2][rare_inner]
                  for y in range(3) for x in range(3) if (x, y) != (1, 1)]
    for first, last in combinations(neighbours, 2):
        v = last - first
        span = np.sum(v * v, axis=-1)
        t = np.sum((inner - first) * v, axis=-1) / np.maximum(1e-8, span)
        err = np.linalg.norm(inner - first - t[..., None] * v, axis=-1)
        blend |= (t > 0.1) & (t < 0.9) & (err <= 0.03)
    aa = blend.sum() / (nh * nw)

    valid = mixed = 0
    for sample in (rgb, rgb.transpose(1, 0, 2)):
        changes = np.any(sample[:, 1:] != sample[:, :-1], axis=-1)
        row, x = np.nonzero(changes)
        lengths = np.diff(x)[np.diff(row) == 0]
        if lengths.size:
            mod = lengths % pitch
            mixed += int(np.count_nonzero(np.minimum(mod, pitch - mod) > 1))
            valid += lengths.size
    return {"aa_share": _r(aa), "scale_mix": _r(mixed / valid) if valid else None,
            "cells": [round(img.w / pitch), round(img.h / pitch)], "palette_cells": _cell_palette_size(med, labs)}


def _thin_ink(ink):
    """Zhang–Suen thinning with each subiteration encoded as an eight-neighbour lookup."""
    import cv2
    import numpy as np

    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(ink * 255) != 0
    weights = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.float32)
    neighbours = (np.arange(256)[:, None] >> np.arange(8)) & 1
    ring = np.roll(neighbours, -1, axis=1)
    count = neighbours.sum(1)
    stable = (count >= 2) & (count <= 6) & (np.sum((neighbours == 0) & (ring == 1), axis=1) == 1)
    tables = [stable & ~(neighbours[:, idx].prod(1).astype(bool) | neighbours[:, jdx].prod(1).astype(bool))
              for idx, jdx in [((0, 2, 4), (2, 4, 6)), ((0, 2, 6), (0, 4, 6))]]
    out = ink.copy()
    while True:
        changed = False
        for table in tables:
            code = cv2.filter2D(out, -1, weights, borderType=cv2.BORDER_CONSTANT)
            erase = table[code] & (out != 0)
            if erase.any():
                out[erase] = 0
                changed = True
        if not changed:
            return out != 0


def _line_art_extras(img: _Img) -> dict:
    import cv2
    import numpy as np
    from scipy import ndimage

    rgb = img.get("work")
    scale = min(1.0, 512 / max(rgb.shape[:2]))
    size = tuple(max(1, round(s * scale)) for s in (rgb.shape[1], rgb.shape[0]))
    lab = oklab_u8(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA))
    light = np.uint8(np.clip(lab[..., 0] * 255, 0, 255))
    histogram = np.bincount(light.ravel(), minlength=256)
    threshold, _ = cv2.threshold(light, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    split = int(threshold) + 1
    paper = split + histogram[split:].argmax() if split < 256 else 255
    dark = histogram[:split].argmax()
    gap = paper - dark
    if gap < 12:
        return {"stroke_width_cv": None, "stroke_width_px": None, "stray_marks": None,
                "paper_purity": None, "grey_fill_share": None}
    ink = np.uint8(light < (dark + paper) / 2)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    sizes = stats[:, cv2.CC_STAT_AREA]
    tiny = sizes < 0.0002 * ink.size
    tiny[0] = False
    main = (labels > 0) & ~tiny[labels]
    stray = None
    if main.any():
        distance = cv2.distanceTransform(np.uint8(~main), cv2.DIST_L2, 5)
        indexes = np.flatnonzero(tiny)
        far = ndimage.minimum(distance, labels, index=indexes) > 0.02 * math.hypot(*ink.shape)
        stray = int(np.count_nonzero(far))
    # Width statistics describe primary strokes. Isolated dots are represented separately.
    primary = main.astype(np.uint8)
    dist = cv2.distanceTransform(primary, cv2.DIST_L2, 5)
    width = 2 * dist[_thin_ink(primary)] / (min(1.0, 512 / max(img.w, img.h)))
    paper_rgb = lab[np.abs(light.astype(np.int16) - paper) <= 2]
    reference = np.median(paper_rgb, axis=0)
    difference = np.linalg.norm(lab[ink == 0] - reference, axis=-1)
    return {"stroke_width_cv": _r(float(width.std() / width.mean())) if width.size else None,
            "stroke_width_px": _r(float(np.median(width))) if width.size else None,
            "stray_marks": stray, "paper_purity": _r(float((difference <= 0.02).mean())),
            "grey_fill_share": _r(float(((light > dark + 0.25 * gap) & (light < paper - 0.25 * gap)).mean()))}


def g_style(img: _Img, settings: dict, style: str | None) -> dict:
    import numpy as np

    counts = img.get("qcounts")
    total = float(counts.sum()) or 1.0
    cum = np.cumsum(counts) / total
    out = {"colours_95": int(np.searchsorted(cum, 0.95) + 1) if len(counts) else 0,
           "rare_share": _r(float(counts[counts < 0.001 * total].sum() / total))}
    out["gradient_share"] = g_tone(img, settings, style).get("gradient_share")
    lab = img.get("oklab")
    L = lab[..., 0]
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    paper = float(np.median(L))
    ink = L < 0.45
    paper_like = np.abs(L - paper) < 0.06
    out["ink_share"] = _r(float(ink.mean()))
    out["mid_share"] = _r(float((~ink & ~paper_like).mean()))
    out["chroma_mean"] = _r(float(chroma.mean()))
    ng = img.get("native_grey")
    profiles = img.get("native_profiles")
    period, strength = _grid(ng, profiles)
    out["grid_period"] = period
    out["grid_strength"] = _r(strength)
    out["off_grid"] = _r(_off_grid(ng, period, profiles)) if period else None
    out["exact_grid"] = _exact_grid(img.rgb, ng) if out["colours_95"] <= 64 else 0
    det = img.get("detected_style")
    if style == "pixel_art" or (style is None and det["class"] == "pixel_art" and det["confidence"] == "high"):
        out.update(_pixel_extras(img, ng, out["exact_grid"] or period))
    if style == "line_art":
        out.update(_line_art_extras(img))
    import qacheck

    g = img.get("grey")
    seams = []
    for a_, b_, inner in ((g[:, 0], g[:, -1], np.abs(np.diff(g, axis=1))), (g[0], g[-1], np.abs(np.diff(g, axis=0)))):
        base = float(inner.mean())
        seams.append((float(np.abs(a_ - b_).mean()) + 1.0) / (base + 1.0))
    out["wrap_seam"] = _r(max(seams))
    out["wrap_seam_raw"] = _r(qacheck.image_metrics(_pil(img), {"alpha_threshold": 0.05})[0]["seam"])
    return out


def _pil(img: _Img):
    from PIL import Image

    return Image.fromarray(img.rgba, "RGBA")


def _sheet_axis(centres, object_side):
    import numpy as np

    centers = sorted(centres)
    groups = [[centers[0]]]
    for centre in centers[1:]:
        if centre - groups[-1][-1] <= 0.4 * object_side:
            groups[-1].append(centre)
        else:
            groups.append([centre])
    means = np.array([np.mean(group) for group in groups])
    gaps = np.diff(means)
    if len(gaps) == 0:
        return 1, 0.0
    pitch = float(np.median(gaps))
    steps = np.maximum(1, np.rint(gaps / pitch)).astype(int)
    regularity = float(np.std(gaps / steps) / pitch)
    return int(steps.sum() + 1), regularity


def g_sheet(img: _Img, settings: dict, style: str | None) -> dict:
    import cv2
    import numpy as np

    requested = settings.get("sheet")
    empty_result = dict.fromkeys(("grid", "cell_size", "grid_regular", "baseline_spread",
                                 "baseline_share", "scale_spread", "centre_spread", "empty_cells", "bleeding_cells"))
    mask, _ = img.get("fg")
    if mask is None:
        return empty_result
    h, w = mask.shape
    if isinstance(requested, dict):
        columns, rows = requested.get("columns"), requested.get("rows")
        if not (type(columns) is int and type(rows) is int and 1 <= columns <= w and 1 <= rows <= h):
            return empty_result
        regular = None
    else:
        if not mask.any():
            return empty_result
        _, _, boxes, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        wx, hy, areas = boxes[1:, 2], boxes[1:, 3], boxes[1:, 4]
        good = areas >= max(4, 0.001 * mask.size)
        if good.sum() < 3:
            return empty_result
        ww, hh = np.median(wx[good]), np.median(hy[good])
        similar = good & (wx >= 0.6 * ww) & (wx <= 1.6 * ww) & (hy >= 0.6 * hh) & (hy <= 1.6 * hh)
        if similar.sum() < 3 or similar.sum() < 0.8 * good.sum():
            return empty_result
        points = centres[1:][similar]
        columns, jitter_x = _sheet_axis(points[:, 0], ww)
        rows, jitter_y = _sheet_axis(points[:, 1], hh)
        regular = max(jitter_x, jitter_y)
        if regular > 0.13 or not len(points) <= columns * rows <= 2 * len(points):
            return empty_result

    x_edges = np.rint(np.linspace(0, w, columns + 1)).astype(int)
    y_edges = np.rint(np.linspace(0, h, rows + 1)).astype(int)
    bottoms, heights, shifts = [], [], []
    empty = bleeding = 0
    for y0, y1 in zip(y_edges[:-1], y_edges[1:]):
        for x0, x1 in zip(x_edges[:-1], x_edges[1:]):
            cell = mask[y0:y1, x0:x1]
            yy, xx = np.nonzero(cell)
            if yy.size == 0:
                empty += 1
                continue
            bottom = int(yy.max()) + 1
            bottoms.append(bottom / cell.shape[0])
            heights.append((bottom - int(yy.min())) / cell.shape[0])
            shifts.append(abs((float(xx.mean()) + 0.5) / cell.shape[1] - 0.5))
            bleeding += bool(cell[0].any() or cell[-1].any() or cell[:, 0].any() or cell[:, -1].any())
    baseline = max(bottoms) - min(bottoms) if bottoms else None
    return {"grid": [columns, rows], "cell_size": [_r(img.w / columns), _r(img.h / rows)],
            "grid_regular": _r(regular), "baseline_spread": _r(baseline * img.h / rows) if bottoms else None,
            "baseline_share": _r(baseline),
            "scale_spread": _r(float(np.ptp(heights) / np.median(heights))) if heights else None,
            "centre_spread": _r(max(shifts)) if shifts else None, "empty_cells": empty, "bleeding_cells": bleeding}


def g_text(img: _Img, settings: dict, style: str | None) -> dict:
    import cv2
    import numpy as np
    from scipy import fft
    from fastdiag_ocr import read_text, unknown_share

    rgb = img.get("work")
    h, w = rgb.shape[:2]
    scale = min(1.0, 512 / max(w, h))
    grey = cv2.cvtColor(cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                                  interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    h, w = grey.shape
    highpass = grey.astype(np.float32) - cv2.blur(grey.astype(np.float32), (31, 31))
    marks = np.uint8(np.abs(highpass) > 6)
    # Keep the two polarities separate so the two sides of an edge cannot join a component.
    glyphs = []
    for mask in (highpass > 6, highpass < -6):
        _, _, boxes, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for (_, _, width, height, area), (cx, cy) in zip(boxes[1:], centres[1:]):
            if 0.0005 * h * h <= area <= 0.02 * h * h and 0.15 <= width / height <= 3:
                glyphs.append((cy, cx, height, area))
    lines = []
    for cy, cx, height, area in sorted(glyphs):
        if not lines or cy - lines[-1][0][0] > 0.7 * min(height, lines[-1][0][2]):
            lines.append([])
        lines[-1].append((cy, cx, height, area))
    line_count = line_area = 0
    for line in lines:
        run = []
        for glyph in sorted(line, key=lambda g: g[1]):
            if run and (glyph[1] - run[-1][1] > 3 * max(glyph[2], run[-1][2]) or
                        max(glyph[2], run[-1][2]) > 2 * min(glyph[2], run[-1][2])):
                if len(run) >= 3:
                    line_count += 1
                    line_area += sum(g[3] for g in run)
                run = []
            run.append(glyph)
        if len(run) >= 3:
            line_count += 1
            line_area += sum(g[3] for g in run)

    thin = marks.astype(bool) & (cv2.distanceTransform(marks, cv2.DIST_L2, 3) < max(1.1, 0.03 * h))
    ch, cw = max(1, round(0.15 * h)), max(1, round(0.15 * w))
    cy, cx = (h - ch) // 2, (w - cw) // 2
    centre = thin[cy:cy + ch, cx:cx + cw].mean()
    corners = {"tl": thin[:ch, :cw], "tr": thin[:ch, -cw:], "bl": thin[-ch:, :cw], "br": thin[-ch:, -cw:]}
    corner, density = max(((key, float(v.mean())) for key, v in corners.items()), key=lambda kv: kv[1])
    # Clipping suppresses dominant image edges. Zero padding prevents wrap-around correlation.
    layer = grey.astype(np.float32)
    layer = np.clip(layer - cv2.blur(layer, (9, 9)), -6, 6)
    layer -= layer.mean()
    watermark = None
    if np.any(layer):
        dims = (fft.next_fast_len(2 * h - 1), fft.next_fast_len(2 * w - 1))
        spectrum = fft.rfft2(layer, s=dims)
        corr = fft.irfft2(spectrum * spectrum.conj(), s=dims)
        y, x = np.ogrid[0:dims[0], 0:dims[1]]
        y, x = np.minimum(y, dims[0] - y), np.minimum(x, dims[1] - x)
        usable = ((y > 0.1 * h) | (x > 0.1 * w)) & (y < 0.55 * h) & (x < 0.55 * w)
        if usable.any():
            watermark = _r(float(corr[usable].max() / corr[0, 0]))

    tokens = read_text(rgb)
    text = " ".join(t for t, _ in tokens) if tokens else None
    confidence = _r(sum(c for _, c in tokens) / len(tokens)) if tokens else None
    if tokens and any(len(token.strip()) >= 3 for token, _ in tokens):
        img.facts["text_present"] = f"PP-OCRv4 read {len(tokens)} region(s), mean recognition {confidence:.3f}"
    return {"text_components": line_count, "text_area_share": _r(line_area / (h * w)),
            "corner_mark": _r(density / max(float(centre), 0.002)), "corner": corner,
            "tile_watermark": watermark, "ocr_text": text, "ocr_confidence": confidence,
            "gibberish": unknown_share(text)}


def _hand_detector():
    from fastdiag_hands import load

    return load()


def g_hands(img: _Img, settings: dict, style: str | None) -> dict:
    import numpy as np
    from hand_check import DEFAULTS, measure as measure_hand

    detector = _hand_detector()
    if detector is None:
        return {"available": False, "hands_found": None, "hands": [], "digit_counts": [],
                "hands_not_judgeable": None}
    work = img.get("work")
    scale = np.array([img.w / work.shape[1], img.h / work.shape[0]])
    hands = []
    counts = []
    for hit in detector.detect_padded(work):
        points = np.asarray(hit["keypoints"], dtype=float) * scale
        lo, hi = points.min(0), points.max(0)
        span = float(max(hi - lo))
        pad = max(2, round(0.25 * span))
        x0, y0 = np.maximum(0, np.floor(lo).astype(int) - pad)
        x1, y1 = np.minimum([img.w, img.h], np.ceil(hi).astype(int) + pad)
        digits = None
        judgeable = False
        if span >= DEFAULTS["min_hand_span_px"] and x1 > x0 and y1 > y0:
            crop = img.rgb[y0:y1, x0:x1]
            evaluated = measure_hand(crop, detector=detector)
            if not evaluated.get("cannot_judge", True) and evaluated.get("keypoints"):
                # The contour estimate can count an extra digit beyond the 21-point hand topology.
                digits = max(evaluated["finger_count"], evaluated["second_finger_count"])
                judgeable = True
                counts.append(digits)
        hands.append({"box": [int(x0), int(y0), int(x1), int(y1)], "handedness": hit.get("handedness"),
                      "score": _r(float(hit["confidence"])), "digits": digits, "span_px": _r(span, 1),
                      "judgeable": judgeable})
    return {"available": True, "hands_found": len(hands), "hands": hands, "digit_counts": counts,
            "hands_not_judgeable": len(hands) - len(counts)}


def g_body(img: _Img, settings: dict, style: str | None) -> dict:
    from fastdiag_body import faces, poses, unexplained

    detected = poses(img)
    face_boxes = faces(img)
    person_count = len(detected) if detected is not None else None
    face_count = len(face_boxes) if face_boxes is not None else None
    arms = ((11, 13, 15), (12, 14, 16))
    legs = ((23, 25, 27), (24, 26, 28))
    limbs = []
    for _, visible in detected or ():
        minimum = [min(float(visible[j]) for j in chain) for chain in arms + legs]
        limbs.append({"arms": sum(v >= 0.5 for v in minimum[:2]), "legs": sum(v >= 0.5 for v in minimum[2:]),
                      "limb_conf_min": _r(min(minimum))})
    return {"people": person_count, "faces": face_count, "face_boxes": face_boxes, "limbs": limbs,
            "faces_per_person": _r(face_count / max(1, person_count))
            if face_count is not None and person_count is not None else None,
            "unexplained_limb_components": unexplained(img, detected)}


def g_prompt(img: _Img, settings: dict, style: str | None) -> dict:
    from fastdiag_prompt import scores, style_descriptions

    empty = {"prompt_score": None, "phrase_scores": [], "weakest_phrase": None,
             "style_score": None, "style_rank": None}
    prompt = settings.get("prompt")
    prompt = prompt.strip() if isinstance(prompt, str) else ""
    phrases = [p.strip() for p in prompt.split(",") if p.strip()][:32]
    styles = style_descriptions() if style else {}
    style_keys = list(styles) if style in styles else []
    requests = [prompt, *phrases] if prompt else []
    requests += [styles[name] for name in style_keys]
    if not requests or (values := scores(img.get("work"), requests)) is None:
        return empty
    if prompt:
        ranked = [{"phrase": phrase, "score": _r(score)} for phrase, score in zip(phrases, values[1:])]
        empty.update(prompt_score=_r(values[0]), phrase_scores=ranked,
                     weakest_phrase=min(ranked, key=lambda row: row["score"])["phrase"] if ranked else None)
    if style_keys:
        by_style = dict(zip(style_keys, values[-len(style_keys):]))
        rank = sorted(by_style, key=lambda key: -by_style[key]).index(style) + 1
        empty.update(style_score=_r(by_style[style]), style_rank=rank)
    return empty


def g_quality(img: _Img, settings: dict, style: str | None) -> dict:
    from fastdiag_niqe import niqe

    return {"niqe": _r(niqe(img.get("grey"))), "brisque": None}


def g_safety(img: _Img, settings: dict, style: str | None) -> dict:
    from fastdiag_safety import CUTOFF, MODEL, REVISION, SOURCE, classify

    classes = classify(img.get("work"))
    score = classes.get("nsfw") if classes else None
    if score is not None and score > CUTOFF:
        img.facts["explicit"] = f"Falconsai classified the image NSFW at {score:.3f}, above its {CUTOFF:.1f} binary argmax point"
    return {"explicit_score": _r(score), "classes": {k: _r(v) for k, v in classes.items()} if classes else None,
            "model": {"id": MODEL, "revision": REVISION}, "operating_point": {"score": CUTOFF, "source": SOURCE}}


def g_input(img: _Img, settings: dict, style: str | None, init: _Img | None = None) -> dict:
    import numpy as np
    from PIL import Image

    if init is None:
        return {"init_corr": None, "init_de": None, "why": "no --init image"}
    size = (256, max(8, round(256 * img.h / img.w))) if img.w >= img.h else (max(8, round(256 * img.w / img.h)), 256)
    a = np.asarray(Image.fromarray(img.rgb).resize(size, Image.Resampling.BOX))
    b = np.asarray(Image.fromarray(init.rgb).resize(size, Image.Resampling.BOX))
    ga, gb = (x.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) for x in (a, b))
    ga, gb = ga - ga.mean(), gb - gb.mean()
    den = float(np.sqrt((ga * ga).sum() * (gb * gb).sum()))
    la, lb = oklab_u8(a), oklab_u8(b)
    return {"init_corr": _r(float((ga * gb).sum()) / den) if den > 0 else None,
            "init_de": _r(float(np.linalg.norm(la - lb, axis=-1).mean())),
            "init_aspect_matches": abs(img.w / img.h - init.w / init.h) < 0.01,
            "denoise": _num(settings.get("denoise"))}


GROUP_FUNCS = {"file": g_file, "catastrophic": g_catastrophic, "noise": g_noise, "guidance": g_guidance,
               "resolution": g_resolution, "tone": g_tone, "sharpness": g_sharpness, "framing": g_framing,
               "matte": g_matte, "style": g_style, "text": g_text, "sheet": g_sheet, "hands": g_hands, "body": g_body, "prompt": g_prompt, "quality": g_quality, "safety": g_safety}


# ---------------------------------------------------------------- style detection and ranges


def _style_grid(edges) -> int:
    """Require actual colour steps on a common cell pitch in both axes."""
    import numpy as np

    profiles = [(edges[0] > 8).sum(0), (edges[1] > 8).sum(1)]
    best = 0
    for period in range(2, 33):
        for profile in profiles:
            phases = np.bincount(np.arange(len(profile)) % period, profile, minlength=period)
            on_grid = profile[int(phases.argmax())::period]
            if np.count_nonzero(on_grid) < 4 or phases.max() < 0.82 * max(50, profile.sum()):
                break
        else:
            best = period
    return best


def detect_style(img: _Img) -> dict:
    """Return a coarse style and ordinal confidence from bounded pixel samples."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import sobel

    # Keep native pixels for cell boundaries, and use a common scale for the other cues.
    y, x = max(0, (img.h - 512) // 2), max(0, (img.w - 512) // 2)
    native = img.rgb[y:y + 512, x:x + 512].astype(np.int16)
    edges = [_colour_steps(native, axis) for axis in (1, 0)]
    grid = _style_grid(edges)
    native_steps = sum(np.count_nonzero(edge > 2) for edge in edges)
    native_sharp = sum(np.count_nonzero(edge > 32) for edge in edges) / max(1, native_steps)
    exact_share = sum(np.count_nonzero(edge == 0) for edge in edges) / max(1, sum(edge.size for edge in edges))

    scale = min(1.0, 384 / max(img.w, img.h))
    size = (max(1, round(img.w * scale)), max(1, round(img.h * scale)))
    thumb = np.asarray(Image.fromarray(img.rgb).resize(size, Image.Resampling.BOX)).astype(np.int16)
    light = thumb.mean(-1, dtype=np.float32)
    maximum, minimum = _channel_extrema(thumb)
    saturation = float(np.percentile(maximum - minimum, 95))
    paper_share = float((light > 220).mean())
    edges = [_colour_steps(thumb, axis) for axis in (1, 0)]
    steps = sum(np.count_nonzero(edge > 2) for edge in edges)
    sharp = sum(np.count_nonzero(edge > 32) for edge in edges) / max(1, steps)
    flat = 1 - steps / max(1, sum(edge.size for edge in edges))
    dx, dy = (np.abs(sobel(light, axis=axis)) for axis in (1, 0))
    major, minor = np.maximum(dx, dy), np.minimum(dx, dy)
    strong = major > 100
    aligned = np.count_nonzero(strong & (minor <= 0.22 * major)) / max(1, np.count_nonzero(strong))
    rgb5 = (thumb >> 3).astype(np.int32)
    colours = (rgb5[..., 0] << 10) | (rgb5[..., 1] << 5) | rgb5[..., 2]
    counts = np.sort(np.bincount(colours.ravel()))[::-1]
    c95 = int(np.searchsorted(counts.cumsum(), 0.95 * colours.size) + 1)

    confidence = "low"
    if grid and exact_share >= 0.7:
        cls, confidence = "pixel_art", "high"
    elif aligned > 0.61 and sharp > 0.20 and native_sharp > 0.11 and saturation > 18:
        cls = "pixel_art"
    elif saturation < 29 and paper_share > 0.25 and sharp > 0.3:
        cls = "line_art"
    elif flat > 0.50 and sharp > 0.28 and exact_share > 0.08:
        # Dark photographic scenes can also have a small quantized palette.
        cls = "flat"
    else:
        cls = "rendered"
    return {"class": cls, "confidence": confidence,
            "measures": {"colours_95": c95, "saturation_p95": _r(saturation),
                         "grid_period": grid or None, "exact_neighbour_share": _r(exact_share),
                         "flat_share": _r(flat), "sharp_edge_share": _r(sharp),
                         "native_sharp_edge_share": _r(native_sharp),
                         "axis_edge_share": _r(aligned), "paper_share": _r(paper_share)}}


def load_ranges(path: str | Path | None = None) -> dict:
    p = Path(path) if path else RANGES
    if not p.is_file():
        return {}
    doc = json.loads(p.read_text(encoding="utf-8"))
    return doc if doc.get("schema") == RANGES_SCHEMA else {}


def _range_row(metric_rows: dict, style: str | None, coarse: str | None, denoise=None):
    amount = _num(denoise)
    bands = []
    if amount is not None:
        for key, row in metric_rows.items():
            if isinstance(key, str) and key.startswith("denoise:") and row.get("n", 0) >= MIN_ROW:
                if (point := _num(key.split(":", 1)[1])) is not None:
                    bands.append((round(abs(point - amount), 10), point, key, row))
    if bands:
        _, _, key, row = min(bands)
        return key, row
    for key in (style, coarse, "all"):
        row = metric_rows.get(key) if key else None
        if row and row.get("n", 0) >= MIN_ROW:
            return key, row
    return None, None


def _attach(groups: dict, ranges: dict, style: str | None, coarse: str | None, settings: dict) -> list[dict]:
    """Wrap scalar metrics with their range and associated settings; return findings furthest first."""
    findings = []
    table = (ranges or {}).get("metrics", {})
    for gname, vals in groups.items():
        group = GROUPS.get(gname, {})
        assoc = group.get("metrics", {})
        for mname in list(vals):
            v = vals[mname]
            if mname not in assoc:
                continue
            rec = {"value": v, "range": None, "range_of": None, "outside": None,
                   "clean_outside": None, "associated": {s: settings.get(s) for s in assoc[mname]}}
            denoise = settings.get("denoise") if gname == "input" else None
            key, row = _range_row(table.get(f"{gname}.{mname}", {}), style, coarse, denoise)
            if row and isinstance(v, (int, float)):
                lo, hi = row["lo"], row["hi"]
                rec["range"] = [lo, hi]
                rec["range_of"] = f"{key} (n={row['n']})"
                rec["clean_outside"] = row.get("clean_outside")
                if v < lo:
                    rec["outside"], distance = "low", lo - v
                elif v > hi:
                    rec["outside"], distance = "high", v - hi
                advisory = group.get("advisory_ranges") or mname in group.get("advisory_metrics", ())
                if rec["outside"] and not advisory:
                    findings.append({"kind": "outside_range", "metric": f"{gname}.{mname}", "value": v,
                                     "outside": rec["outside"], "range": [lo, hi],
                                     "distance": round(distance / max(hi - lo, 1e-6), 3), "associated": assoc[mname]})
            vals[mname] = rec
    findings.sort(key=lambda f: -f["distance"])
    return findings


# ---------------------------------------------------------------- entry points


def measure(path: str | Path, groups: list[str] | None = None, *, style: str | None = None,
            settings: dict | None = None, init: str | Path | None = None, timing: bool = False) -> dict:
    """Raw diagnostic values for one image (no ranges). Used by diagnose() and by the bench."""
    t0 = time.perf_counter()
    chosen = parse_groups(groups)
    try:
        img = _Img(path)
    except Exception as exc:  # any decoder error is the fact
        return {"image": str(path), "decode_error": f"{type(exc).__name__}: {str(exc)[:160]}",
                "groups": {}, "facts": {"decode_error": "file could not be decoded"}}
    settings = dict(settings or {})
    emb = embedded_settings(img.info)
    for k, v in emb.items():
        settings.setdefault(k, v)
    det = img.get("detected_style")
    # Only declared style can supply context for a fact.
    out_groups: dict = {}
    times: dict = {}
    for name in chosen:
        t1 = time.perf_counter()
        try:
            if name == "input":
                out_groups[name] = g_input(img, settings, style, _Img(init) if init else None)
            elif name == "batch":
                continue
            else:
                out_groups[name] = GROUP_FUNCS[name](img, settings, style)
        except Exception as exc:  # report, never crash the whole call
            out_groups[name] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
        times[name] = round(time.perf_counter() - t1, 4)
    res = {"image": str(path), "size": [img.w, img.h], "style": {"declared": style, "detected": det["class"],
                                                                "confidence": det["confidence"],
                                                                "measures": det["measures"]},
           "settings": settings, "groups": out_groups, "facts": dict(img.facts)}
    if timing:
        res["seconds"] = round(time.perf_counter() - t0, 4)
        res["group_seconds"] = times
    return res


def _thumb(path):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as src:
        g = ImageOps.exif_transpose(src).convert("L").resize((32, 32), Image.Resampling.BOX)
    x = np.asarray(g, np.float32).ravel()
    x = x - x.mean()
    n = float(np.linalg.norm(x))
    return x / n if n > 0 else x


def batch_group(paths: list[str]) -> dict:
    import numpy as np

    if len(paths) < 2:
        return {"max_pair_corr": None, "mean_pair_corr": None, "pairs": []}
    T = np.stack([_thumb(p) for p in paths])
    C = T @ T.T
    iu = np.triu_indices(len(paths), 1)
    vals = C[iu]
    order = np.argsort(-vals)[:5]
    pairs = [{"a": paths[iu[0][i]], "b": paths[iu[1][i]], "corr": _r(float(vals[i]))} for i in order]
    return {"max_pair_corr": _r(float(vals.max())), "mean_pair_corr": _r(float(vals.mean())), "pairs": pairs}


def diagnose(paths: list[str | Path], groups=None, *, style: str | None = None, settings: dict | None = None,
             init: str | Path | None = None, ranges: dict | None = None) -> dict:
    """Fast diagnostics for one or more images: per image `diag` blocks plus a batch block for 2+ images."""
    chosen = parse_groups(groups)
    if "input" in chosen and init is None:
        raise ValueError("diag group 'input' needs --init IMAGE")
    if init is not None and "input" not in chosen:
        chosen.append("input")
    rng = load_ranges() if ranges is None else ranges
    t0 = time.perf_counter()
    rows = []
    for p in paths:
        m = measure(p, chosen, style=style, settings=settings, init=init, timing=True)
        info = m.get("style", {})
        coarse = STYLES.get(style) or (style if style in COARSE else None)
        if style is None and info.get("confidence") == "high":
            coarse = info["detected"]
        if info:
            info["range_preference"] = style or coarse or "all"
        findings = _attach(m["groups"], rng, style, coarse, m.get("settings", {})) if m["groups"] else []
        _, clean_row = _range_row(rng.get("clean_outside", {}), style, coarse)
        m["clean_outside"] = clean_row.get("rate") if clean_row and m["groups"] else None
        facts = m.get("facts", {})
        m["findings"] = [{"kind": "fact", "fact": k, "detail": v} for k, v in facts.items()] + findings
        m.pop("facts", None)
        rows.append(m)
    out: dict = {"ok": True, "ranges": {"file": RANGES_REL, "commit": rng.get("commit"),
                                        "measured_on": rng.get("measured_on")} if rng else None}
    if len(rows) > 1 or "batch" in chosen:
        batch = batch_group([str(p) for p in paths])
        metrics = {key: batch[key] for key in GROUPS["batch"]["metrics"]}
        coarse = STYLES.get(style) or (style if style in COARSE else None)
        findings = _attach({"batch": metrics}, rng, style, coarse, settings or {})
        out["batch"] = {**batch, "metrics": metrics, "findings": findings}
    out["results"] = rows
    out["cost"] = {"seconds": round(time.perf_counter() - t0, 3), "vlm_calls": 0, "gpu_s": 0.0}
    return out

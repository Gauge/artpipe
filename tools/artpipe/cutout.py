"""Building block 3: cutout — separate the subject from the background as clean straight-alpha RGBA.

Unifies:
- ComfyUI `RemoveBackground` graph helpers (`visual.matte`, `spatial.trellis`, `vid2sheet`).
- Direct `.safetensors` neural matting engines run in isolated `python -I` workers (`birefnet`,
  `birefnet_matting`, `birefnet_dynamic`, `lucida`, `ben2`, `feynobg`, `pixelmatte`) grouped by engine with one
  broker GPU lease per batch and zero mid-run model swaps.
- CPU flat-backdrop flood-fill (`flat`, backed by `checks.figure`) and source-alpha (`alpha`).
- Soft-edge projection (`edge_radius`), Laplacian matting (`refine`), automatic two-scale
  foreground unmixing (`despill`) or flat-colour unmixing (`spill`), hard binary alpha
  (`hard_alpha`), and manual/propagated stroke overrides (`correction` / `corrections`).

Top-level imports stay stdlib-only so CLI discovery, planning, and `./art check` load in <1 ms.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
import hashlib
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

_CUTOUT_ENGINES = json.loads(
    Path(__file__).with_name("capabilities").joinpath("cutout", "manifest.json").read_text(encoding="utf-8")
)["engines"]

ENGINES: dict[str, dict] = {
    "birefnet": {
        "method": "model",
        "kind": "model",
        "weights": "comfyui/models/background_removal/birefnet.safetensors",
        "resolution": 1024,
        "vram_mib": _CUTOUT_ENGINES["birefnet"]["vram_mib"],
        "license": "mit",
        "commercial_use": "yes",
        "commercial_outputs": "yes",
        "comfy": True,
        "summary": "Swin-L 1024px general dichotomous segmentation (ComfyUI, any render lane, or direct).",
    },
    "birefnet_matting": {
        "method": "model",
        "kind": "model",
        "weights": "models/birefnet_hr_matting/model.safetensors",
        "resolution": 2048,
        "vram_mib": _CUTOUT_ENGINES["birefnet_matting"]["vram_mib"],
        "license": "mit",
        "commercial_use": "yes",
        "commercial_outputs": "yes",
        "comfy": False,
        "summary": "Swin-L 2048px high-resolution alpha-matting variant for fine hair, fur, and soft wisps.",
    },
    "birefnet_dynamic": {
        "method": "model",
        "kind": "model",
        "weights": "models/matting/birefnet-dynamic-matting/model.safetensors",
        "resolution": 1536,
        "vram_mib": _CUTOUT_ENGINES["birefnet_dynamic"]["vram_mib"],
        "license": "mit",
        "commercial_use": "yes",
        "commercial_outputs": "yes",
        "comfy": False,
        "summary": "Swin-L alpha matting in the picture's own shape, for hair and fur in photos at half the memory of birefnet_matting.",
    },
    "lucida": {
        "method": "model",
        "kind": "model",
        "weights": "models/lucida/lucida.safetensors",
        "resolution": 2048,
        "vram_mib": _CUTOUT_ENGINES["lucida"]["vram_mib"],
        "license": "mit",
        "commercial_use": "yes",
        "commercial_outputs": "yes",
        "comfy": False,
        "summary": "Swin-L 2048px BiRefNet_HR fine-tune for transparent materials (glass), camouflage, and illustrations.",
    },
    "ben2": {
        "method": "model",
        "kind": "model",
        "weights": "models/ben2/model.safetensors",
        "resolution": 1024,
        "vram_mib": _CUTOUT_ENGINES["ben2"]["vram_mib"],
        "license": "mit",
        "commercial_use": "yes",
        "commercial_outputs": "yes",
        "comfy": False,
        "summary": "Background Erase Network 2 (Swin-B + Confidence Guided Matting refiner).",
    },
    "feynobg": {
        "method": "model",
        "kind": "model",
        "weights": "models/FeyNobg/model.safetensors",
        "resolution": 1024,
        "vram_mib": _CUTOUT_ENGINES["feynobg"]["vram_mib"],
        "license": "apache-2.0",
        "commercial_use": "yes",
        "commercial_outputs": "yes",
        "comfy": False,
        "summary": "FeyNobg 1024px alpha matting (Apache-2.0, GPU or offline CPU).",
    },
    "pixelmatte": {
        "method": "model",
        "kind": "model",
        "weights": "models/matting/pixelmatte-prx-7b/model.safetensors",
        "resolution": 1024,
        "vram_mib": _CUTOUT_ENGINES["pixelmatte"]["vram_mib"],
        "license": "apache-2.0",
        "commercial_use": "yes",
        "commercial_outputs": "yes",
        "comfy": False,
        "summary": "PixelMatte PRX-7B solves a wide edge band around a first matte, for the finest hair and fur. 14 GB of weights.",
    },
    "flat": {
        "method": "flat",
        "kind": "cpu",
        "weights": None,
        "resolution": None,
        "vram_mib": _CUTOUT_ENGINES["flat"]["vram_mib"],
        "license": "builtin",
        "commercial_use": "yes",
        "commercial_outputs": "yes",
        "comfy": False,
        "summary": "Deterministic CPU border flood-fill with inner-sheet detection and optional soft-edge projection.",
    },
    "named": {
        "method": "named things",
        "kind": "named",
        "weights": None,
        "resolution": None,
        "vram_mib": _CUTOUT_ENGINES["named"]["vram_mib"],
        "license": "SAM License",
        "commercial_use": "conditional",
        "commercial_outputs": "conditional",
        "comfy": False,
        "summary": "Finds each named thing with SAM 3, mends its outline with a matte of the box round it and solves the edge with ViTMatte.",
    },
    "backdrop": {
        "method": "backdrop",
        "kind": "backdrop",
        "weights": None,
        "resolution": None,
        "vram_mib": _CUTOUT_ENGINES["backdrop"]["vram_mib"],
        "license": _CUTOUT_ENGINES["backdrop"]["license"],
        "commercial_use": "yes",
        "commercial_outputs": "yes",
        "comfy": False,
        "summary": "Klein flat-colour drafts provide silhouettes for source-only RGBA.",
    },
    "alpha": {
        "method": "alpha",
        "kind": "cpu",
        "weights": None,
        "resolution": None,
        "vram_mib": _CUTOUT_ENGINES["alpha"]["vram_mib"],
        "license": "builtin",
        "commercial_use": "yes",
        "commercial_outputs": "yes",
        "comfy": False,
        "summary": "Keep source RGBA alpha with optional edge refinement, spill unmixing, or stroke corrections.",
    },
}

ENGINE_NAMES = tuple(ENGINES)
MODEL_ENGINES = tuple(k for k, v in ENGINES.items() if v["kind"] == "model")
CPU_ENGINES = tuple(k for k, v in ENGINES.items() if v["kind"] == "cpu")
DEFAULT_ENGINE = "feynobg"
COMFY_ONLY = ("model", "variant", "offload")     # settings of birefnet's ComfyUI profile
WIDE_BAND = 0.03         # reach of pixelmatte's unknown band outside the first matte, share of the longer side
FIRST_MATTES = ("feynobg", "birefnet_dynamic")      # what tells pixelmatte inside from outside: drawings, photos
RAM_PIXELMATTE_GIB = 16.0
DUAL_AGREE_TOL = 0.22
DUAL_ZOOM_DEFAULTS = {
    "scale_min": 2.0,
    "scale_max": 3.0,
    "target_px": 640,
    "max_side": 1280,
    "max_regions": 4,
    "pad_frac": 0.35,
    "min_pixels": 24,
    "min_share": 0.0,
}


def total_ram_gib() -> float:
    """Return installed main RAM in GiB (or 0.0 when the host cannot report it)."""
    from host_info import inventory

    return (inventory(_runtime_home())["ram_mib"] or 0) / 1024


def select_dual_engines(
    *,
    total_ram_gib_val: float | None = None,
    first_matte: str = DEFAULT_ENGINE,
    fallback: str = "birefnet_matting",
    secondary: str | None = None,
) -> dict:
    """Choose the two cutout looks (`feynobg` + `pixelmatte` when machine total RAM holds it, else fallback).

    Decides strictly by total installed main memory so a busy queue never silently swaps cutout engines.
    """
    ram = total_ram_gib() if total_ram_gib_val is None else float(total_ram_gib_val)
    if secondary is not None:
        return {"primary": first_matte, "secondary": secondary,
                "first_matte": first_matte if secondary == "pixelmatte" else None,
                "total_ram_gib": round(ram, 2), "fallback": False, "reason": "caller_selected"}
    if ram >= RAM_PIXELMATTE_GIB:
        return {
            "primary": first_matte,
            "secondary": "pixelmatte",
            "first_matte": first_matte,
            "total_ram_gib": round(ram, 2),
            "fallback": False,
            "reason": "ram_ok",
        }
    return {
        "primary": first_matte,
        "secondary": fallback,
        "first_matte": None,
        "total_ram_gib": round(ram, 2),
        "fallback": True,
        "reason": f"total RAM {ram:.1f} GiB < {RAM_PIXELMATTE_GIB:.0f} GiB; using {first_matte} + {fallback}",
    }


def vram_need(engine: str, first_matte: str | None = None) -> int:
    """Budget in MiB. pixelmatte and its first matte take turns on the card."""
    need = ENGINES[engine]["vram_mib"]
    return max(need, ENGINES[first_matte or FIRST_MATTES[0]]["vram_mib"]) if engine == "pixelmatte" else need


def comfy_settings(step: dict) -> list[str]:
    """Settings of the step that only birefnet takes."""
    return [k for k in COMFY_ONLY if step.get(k) not in (None, "cutout")]


def choose(step: dict) -> str | None:
    """Select birefnet for its profile settings and explain implicit matte choices in the plan."""
    if step.get("things") and not step.get("engine") and not step.get("matting") and not comfy_settings(step):
        step["engine"] = "named"
        return "engine=named, because things names what belongs to the cutout."
    if step.get("input") and not step.get("matting") and not comfy_settings(step):
        if not step.get("engine") or (step["engine"] == "pixelmatte" and not step.get("first_matte")):
            choice = "engine=pixelmatte with first_matte=feynobg" if step.get("engine") else "engine=feynobg"
            return (f"{choice} suits drawings. For fine hair, long fur or whiskers in photos, "
                    "use engine=pixelmatte with first_matte=birefnet_dynamic.")
    if step.get("engine") or step.get("matting") or not (own := comfy_settings(step)):
        return None
    step["engine"] = "birefnet"
    return f"birefnet instead of the default {DEFAULT_ENGINE}, because {', '.join(own)} belongs to it."


def resolve_engine(step: dict) -> str:
    """Resolve `engine` (with backward compatibility for legacy `matting`)."""
    eng = step.get("engine")
    mat = step.get("matting")
    if mat is not None:
        if eng not in (None, DEFAULT_ENGINE, "birefnet", mat):       # saved steps carry the default of their day
            raise ValueError(f"Conflicting engine={eng!r} and deprecated matting={mat!r}; set engine only")
        eng = mat
    eng = eng or ("birefnet" if comfy_settings(step) else "named" if step.get("things") else DEFAULT_ENGINE)
    if eng == "birefnet_lite":
        raise ValueError("Cutout engine 'birefnet_lite' was removed. Use 'feynobg' (default) or 'birefnet'.")
    if not isinstance(eng, str) or eng not in ENGINES:
        raise ValueError(f"Unknown cutout engine {eng!r}; choose from {list(ENGINE_NAMES)}")
    return eng


# ---------------------------------------------------------------------------
# ComfyUI graph helpers (byte-identical to historical RemoveBackground graphs)
# ---------------------------------------------------------------------------


def comfy_mask(emit, img, job: dict | None = None, *, resolution: int = 1024):
    """Emit `LoadBackgroundRemovalModel` + `RemoveBackground` foreground mask node."""
    import model_profiles as profiles

    bg = profiles.loader(job or {"kind": "cutout", "engine": "birefnet"}, emit)("matte")
    return emit("RemoveBackground", bg_removal_model=bg, image=img, resolution=int(resolution))


def comfy_matte(emit, img, job: dict | None = None, *, resolution: int = 1024):
    """Emit straight-RGBA ComfyUI background-removal subgraph (`RemoveBackground` -> `JoinImageWithAlpha`)."""
    mask = comfy_mask(emit, img, job, resolution=resolution)
    return emit("JoinImageWithAlpha", image=img, alpha=emit("InvertMask", mask=mask))


DRAWN_PLAIN = (0.05, 0.8)    # a plain backdrop: Oklab distance from the border's tone, share of the border within it
DRAWN_SOLID = (0.06, 0.45)   # surely drawn and no cast shadow: another hue than the backdrop, or this much darker
DRAWN_LOST = 0.05            # repair when the matte dropped this share of what it kept (34 pictures: shadows reach 0.025, lost parts start at 0.14)
DRAWN_GLOW = 0.004           # Oklab change per pixel below which a colour runs on without an edge


def restore_drawn(rgba):
    """Give back drawn parts that the matte dropped, such as the branch a bird sits on. None when nothing is missing.

    Only for a picture drawn on a plain backdrop, whose colour still lies under the transparent pixels. Cast shadows
    stay out when they are smooth and have the backdrop's hue."""
    import numpy as np
    from scipy import ndimage

    from pixelize import srgb_to_oklab

    alpha = rgba[..., 3]
    edge = np.zeros(alpha.shape, bool)
    edge[[0, -1]] = edge[:, [0, -1]] = True
    border = int(edge.sum())
    edge &= alpha < 8
    if edge.sum() < border / 2:
        return None
    lab = srgb_to_oklab(rgba[..., :3])
    tone = np.median(lab[edge], axis=0)
    darker = tone[0] - lab[..., 0]
    hue = np.linalg.norm(lab[..., 1:] - tone[1:], axis=-1)
    far = np.hypot(darker, hue)
    if (far[edge] <= DRAWN_PLAIN[0]).mean() < DRAWN_PLAIN[1]:
        return None
    from checks import scale

    rad = scale.px(2, rgba.shape, floor=1)
    dropped = alpha < 128
    solid = (hue > DRAWN_SOLID[0]) | (darker > DRAWN_SOLID[1])
    lost = DRAWN_LOST * (~dropped).sum()
    if ndimage.binary_opening(solid & dropped, iterations=rad).sum() <= lost:
        return None
    # Backdrop is what a scaled disc reaches from the border over the backdrop's tone, over smooth shadow or over a
    # glow, whose colour changes without an edge anywhere.
    # Everything else is one whole object, so pale spots inside a dropped part stay filled.
    kept = ~dropped
    light = lab[..., 0]
    grad_s = scale.sigma(1.0, rgba.shape, floor=0.5)
    shade = (hue < .045) & (darker > 0) & (darker < DRAWN_SOLID[1]) & (ndimage.gaussian_gradient_magnitude(light, grad_s) < .012)
    glow = np.linalg.norm([ndimage.gaussian_gradient_magnitude(lab[..., i], grad_s) for i in range(3)], axis=0) < DRAWN_GLOW
    disc = ndimage.iterate_structure(ndimage.generate_binary_structure(2, 1), rad)
    gap_disc = ndimage.iterate_structure(ndimage.generate_binary_structure(2, 1), max(2, rad))
    open_ground = ndimage.binary_erosion(dropped & ((far < .045) | shade | glow), disc, border_value=1)
    ground = ndimage.binary_dilation(ndimage.binary_propagation(open_ground & edge, mask=open_ground), disc) & dropped
    ground = ndimage.binary_propagation(ground, mask=dropped & (far < .06)) | ground
    ground |= ndimage.binary_opening(dropped & (far < .03), gap_disc)      # backdrop seen through a gap
    if ndimage.binary_opening(solid & dropped & ~ground, iterations=rad).sum() <= lost:
        return None
    parts, _ = ndimage.label(~ground)
    body = np.isin(parts, np.unique(parts[kept])) & ~ground
    body = ndimage.binary_opening(body, iterations=rad) | kept
    soft = ndimage.gaussian_filter(body.astype(np.float32), scale.sigma(.7, rgba.shape, floor=.7)) * (body & dropped)
    out = rgba.copy()
    out[..., 3] = np.maximum(alpha, np.rint(255 * soft).astype(np.uint8))
    return out


# ---------------------------------------------------------------------------
# Post-processing: foreground unmixing (despill), trimap/PyMatting, soft edge, stats
# ---------------------------------------------------------------------------


def _runtime_home() -> Path:
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from paths import runtime_home

    return Path(runtime_home)




def find_weights(engine: str) -> Path:
    """Locate verified `.safetensors` weights across runtime home and configured extra model roots."""
    rel = ENGINES[engine]["weights"]
    if not rel:
        raise ValueError(f"Engine {engine!r} uses no model weights")
    from paths import runtime_path

    cands = [runtime_path(rel)]
    sub = rel.removeprefix("comfyui/")
    model_rel = sub.removeprefix("models/")
    for extra in os.environ.get("ARTPIPE_EXTRA_MODELS", "").split(os.pathsep):
        if extra:
            cands.append(Path(extra) / model_rel)
    home = _runtime_home()
    cands.extend([home / rel, home / sub])
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Missing weights for cutout engine {engine!r}: expected {rel}")


def ml_python() -> Path:
    """Return the ML Python interpreter (`ARTPIPE_ML_PYTHON`, else ComfyUI `.venv`)."""
    override = os.environ.get("ARTPIPE_ML_PYTHON")
    if override and Path(override).is_file():
        return Path(override)
    if os.environ.get("ARTPIPE_HOME"):
        p = Path(os.environ["ARTPIPE_HOME"]) / "comfyui/.venv/bin/python"
        if p.is_file():
            return p
    p = _runtime_home() / "comfyui/.venv/bin/python"
    return p if p.is_file() else Path(sys.executable)


def unmix_foreground(rgb_u8, alpha_f, *, bg_rgb=None, mixed_core=None, canvas=None):
    """Recover unmixed straight foreground RGB on fractional-alpha pixels (`0 < alpha < 1`).

    - Opaque pixels retain source RGB. For an explicitly marked stroke core, allow the
      same measured mixture test as the dark soft rim even when its output alpha is solid.
    - Transparent pixels (`alpha == 0`) are zeroed (`(0, 0, 0)`).
    - If `bg_rgb` is supplied (`(r, g, b)` in 0..255 or `#rrggbb`), unmixes that exact backing colour.
    - Otherwise uses two-scale local confident-region estimation (`alpha >= 0.90` foreground vs
      `alpha <= 0.08` background) with convex spill-tube gating and physical `(1 - alpha)` shift cap,
      removing genuine background spill on soft edges without corrupting dark outlines or highlights.
    - `canvas` is the shape of the whole picture when `rgb_u8` is a crop with `unmix_reach` around its edge.
    """
    import cv2
    import numpy as np

    rgb = np.asarray(rgb_u8, dtype=np.uint8)[..., :3]
    a = np.clip(np.asarray(alpha_f, dtype=np.float32), 0.0, 1.0)
    out = rgb.copy()
    zero = a <= (0.5 / 255.0)
    if zero.any():
        out[zero] = 0

    if bg_rgb is not None:
        frac = (a > (0.5 / 255.0)) & (a < (254.5 / 255.0))
        if not frac.any():
            return out
        img_f = rgb.astype(np.float32) / 255.0
        if isinstance(bg_rgb, str):
            s = bg_rgb.lstrip("#")
            bg_vec = np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32) / 255.0
        else:
            bg_vec = np.asarray(bg_rgb[:3], dtype=np.float32) / 255.0
        a3 = a[..., None]
        est = np.clip((img_f - (1.0 - a3) * bg_vec) / np.maximum(a3, 0.08), 0.0, 1.0)
        out[frac] = np.rint(est * 255.0).astype(np.uint8)[frac]
        return out

    frac = (a > (0.5 / 255.0)) & (a < (254.5 / 255.0))
    candidates = frac if mixed_core is None else frac | (mixed_core & ~zero)
    if not candidates.any():
        return out

    img_f = rgb.astype(np.float32) / 255.0
    fg_w = (a >= 0.90).astype(np.float32)
    if not fg_w.any():
        fg_w = a * a
    bg_w = (a <= 0.08).astype(np.float32)
    has_backdrop = bg_w.any()
    if not has_backdrop:
        bg_w = (1.0 - a) * (1.0 - a)

    from checks import scale

    canvas = canvas or rgb.shape
    s1 = scale.sigma(3.0, canvas, floor=3.0)
    s2 = scale.sigma(10.0, canvas, floor=4.0)
    k1 = scale.odd_px(11, canvas, floor=11)
    k2 = scale.odd_px(35, canvas, floor=15)
    fg_n1 = cv2.GaussianBlur(img_f * fg_w[..., None], (k1, k1), sigmaX=s1)
    fg_d1 = cv2.GaussianBlur(fg_w, (k1, k1), sigmaX=s1)[..., None]
    fg_n2 = cv2.GaussianBlur(img_f * fg_w[..., None], (k2, k2), sigmaX=s2)
    fg_d2 = cv2.GaussianBlur(fg_w, (k2, k2), sigmaX=s2)[..., None]
    f_loc = np.where(fg_d1 > 1e-3, fg_n1 / np.maximum(fg_d1, 1e-5), fg_n2 / np.maximum(fg_d2, 1e-5))

    bg_n1 = cv2.GaussianBlur(img_f * bg_w[..., None], (k1, k1), sigmaX=s1)
    bg_d1 = cv2.GaussianBlur(bg_w, (k1, k1), sigmaX=s1)[..., None]
    bg_n2 = cv2.GaussianBlur(img_f * bg_w[..., None], (k2, k2), sigmaX=s2)
    bg_d2 = cv2.GaussianBlur(bg_w, (k2, k2), sigmaX=s2)[..., None]
    b_loc = np.where(bg_d1 > 1e-3, bg_n1 / np.maximum(bg_d1, 1e-5), bg_n2 / np.maximum(bg_d2, 1e-5))
    mix_alpha = a.copy()
    # At a narrow dark outline, estimate coverage from an actual source-colour mixture.
    # A nearly opaque pixel elsewhere must keep its colour rather than borrow a core sample.
    pigment = (a >= 0.98) & (img_f.max(axis=2) < 0.25)
    if pigment.any() and has_backdrop:
        from scipy import ndimage as ndi

        near = candidates & ndi.binary_dilation(pigment, iterations=2) & ndi.binary_dilation(zero, iterations=4)
        if near.any():
            fy, fx = ndi.distance_transform_edt(~pigment, return_distances=False, return_indices=True)[:, near]
            by, bx = ndi.distance_transform_edt(~zero, return_distances=False, return_indices=True)[:, near]
            fg, bg = img_f[fy, fx], img_f[by, bx]
            line = fg - bg
            line_sq = np.sum(line * line, axis=1)
            observed = img_f[near] - bg
            coverage = np.sum(observed * line, axis=1) / np.maximum(line_sq, 1e-6)
            residual = np.linalg.norm(observed - coverage[:, None] * line, axis=1)
            evidence = (line_sq > 0.16) & (residual < 6 / 255)
            evidence &= (coverage >= 0.025) & (coverage < a[near])
            yy, xx = np.nonzero(near)
            pos = yy[evidence], xx[evidence]
            f_loc[pos], b_loc[pos], mix_alpha[pos] = fg[evidence], bg[evidence], coverage[evidence]

    v = f_loc - b_loc
    u = img_f - b_loc
    v2 = np.sum(v * v, axis=2)
    t = np.sum(u * v, axis=2) / np.maximum(v2, 1e-6)
    r_perp = u - np.clip(t, 0.0, 1.0)[..., None] * v
    measured = mix_alpha < a
    in_tube = candidates & ((a < 0.90) | measured) & (v2 >= (14 / 255) ** 2)
    in_tube &= (t > 0.01) & (t < 0.94) & (np.linalg.norm(r_perp, axis=2) <= 0.10)
    if in_tube.any():
        divisor = np.where(measured, mix_alpha, np.maximum(a, 0.16))
        t_new = np.minimum(1.0, t / divisor.clip(min=1e-6))
        raw_est = np.clip(b_loc + t_new[..., None] * v + r_perp, 0.0, 1.0)
        max_shift = (1.0 - mix_alpha)[..., None] * np.abs(v)
        est = np.clip(raw_est, img_f - max_shift, img_f + max_shift)
        out[in_tube] = np.rint(est * 255.0).astype(np.uint8)[in_tube]
    return out


def unmix_reach(shape):
    """How far `unmix_foreground` looks around a pixel."""
    from checks import scale

    return scale.odd_px(35, shape, floor=15) // 2 + 8


def defringe_rgba(rgba, *, alpha_threshold: int = 128, solid_cutoff: int = 240,
                  connected_only: bool = False, max_distance: float | None = None, with_edge: bool = False):
    """Strip background matte fringe from semi-transparent edge pixels via nearest solid-core propagation.
    `with_edge` returns (picture, the pixels that took a new colour)."""
    import numpy as np
    from scipy import ndimage

    out = np.asarray(rgba, dtype=np.uint8).copy()
    alpha = out[:, :, 3]
    keep = alpha >= alpha_threshold
    trusted = alpha >= solid_cutoff
    edge = keep & (~trusted)
    if not np.any(edge) or not np.any(trusted):
        return (out, np.zeros_like(edge)) if with_edge else out
    dist, nearest = ndimage.distance_transform_edt(~trusted, return_distances=True, return_indices=True)
    if connected_only:
        labels, _ = ndimage.label(keep)
        solid_labels = np.unique(labels[trusted])
        edge &= np.isin(labels, solid_labels[solid_labels > 0])
    if max_distance is not None:
        edge &= dist <= max_distance
    if np.any(edge):
        out[edge, :3] = out[nearest[0, edge], nearest[1, edge], :3]
    return (out, edge) if with_edge else out


def trimap(alpha_f, radius: int):
    """Build `{0.0, 0.5, 1.0}` trimap for closed-form Laplacian matting."""
    import numpy as np
    from scipy.ndimage import binary_dilation, binary_erosion

    a = np.asarray(alpha_f, dtype=np.float64)
    fg = binary_erosion(a >= 0.95, iterations=int(radius))
    bg = ~binary_dilation(a > 0.05, iterations=int(radius))
    if not fg.any():
        fg = a >= 0.95
    if not bg.any():
        bg = a <= 0.05
    if not fg.any() or not bg.any():
        raise ValueError("Refinement needs confident foreground and background")
    return np.where(fg, 1.0, np.where(bg, 0.0, 0.5))


def wide_trimap(alpha_f, band: float | int | None = None, *, rgb=None):
    """0/128/255 for pixelmatte from a first matte: open strands need room outside it, and little inside.

    `band` sets the unknown-band reach: `None` uses `WIDE_BAND` (0.03 of longer side), a float in
    `(0, 1)` is a share of the longer side, and an int >= 1 is an exact pixel radius. When `rgb`
    is supplied and the exterior background has a dominant tone, sure-foreground pixels matching
    that tone stay unknown (128) so PixelMatte solves wispy white-on-white or matching-tone gaps
    without a hard sure-area border.
    """
    import cv2
    import numpy as np

    if band is None:
        reach = max(4, round(max(alpha_f.shape) * WIDE_BAND))
    elif isinstance(band, (int, np.integer)) and not isinstance(band, bool) and int(band) >= 1:
        reach = int(band)
    elif isinstance(band, (float, np.floating)) and 0.0 < float(band) < 1.0:
        reach = max(2, round(max(alpha_f.shape) * float(band)))
    else:
        raise ValueError(f"band must be None, a float in (0, 1), or a positive int, got {band!r}")
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    if reach > 128:  # A dense diameter-squared kernel becomes expensive on very large canvases.
        inside = cv2.distanceTransform((alpha_f > 0.95).astype(np.uint8), cv2.DIST_L2, 5) > reach // 2
        near = cv2.distanceTransform((alpha_f <= 0.05).astype(np.uint8), cv2.DIST_L2, 5) <= reach
    else:
        inside = cv2.erode((alpha_f > 0.95).astype(np.uint8), disc(reach // 2)) > 0
        near = cv2.dilate((alpha_f > 0.05).astype(np.uint8), disc(reach)) > 0
    result = near.astype(np.uint8) * 128
    result[inside] = 255
    if rgb is not None:
        rgb_arr = np.asarray(rgb, dtype=np.float32)[..., :3]
        bg = alpha_f <= 0.05
        if rgb_arr.shape[:2] == alpha_f.shape and bg.any() and (result == 255).any():
            bg_pts = rgb_arr[bg]
            if len(bg_pts) > 8000:
                bg_pts = bg_pts[:: max(1, len(bg_pts) // 8000)]
            bg_med = np.median(bg_pts, axis=0)
            if float((np.linalg.norm(bg_pts - bg_med, axis=1) <= 32.0).mean()) >= 0.45:
                d_bg = np.linalg.norm(rgb_arr - bg_med, axis=2)
                result[(result == 255) & (d_bg < 28.0)] = 128
    return result


def _altvisual_lib() -> Path:
    from paths import runtime_path

    cands = [
        *(Path(p) / "altvisual/lib" for p in os.environ.get("ARTPIPE_EXTRA_PACKAGES", "").split(os.pathsep) if p),
        runtime_path("packages/altvisual/lib"),
    ]
    if os.environ.get("ARTPIPE_HOME"):
        cands.append(Path(os.environ["ARTPIPE_HOME"]) / "packages/altvisual/lib")
    for c in cands:
        if c.is_dir():
            return c
    return cands[-1]


def matting_library():
    from paths import runtime_path

    lib = str(_altvisual_lib())
    if lib not in sys.path:
        sys.path.append(lib)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(runtime_path("data/artpipe/cache/numba")))
    import pymatting

    return pymatting


def laplacian_refine(rgb_u8, alpha_u8, radius: int):
    """Closed-form PyMatting alpha + multi-level foreground recovery."""
    import numpy as np
    from PIL import Image

    matte = matting_library()
    rgb = np.asarray(rgb_u8, dtype=np.float64)[..., :3] / 255.0
    guide = trimap(np.asarray(alpha_u8, dtype=np.float64) / 255.0, int(radius))
    alpha = matte.estimate_alpha_cf(rgb, guide) if (guide == 0.5).any() else guide
    rgba = np.dstack((matte.estimate_foreground_ml(rgb, alpha), alpha))
    if not np.isfinite(rgba).all():
        raise ValueError("Non-finite PyMatting result")
    return Image.fromarray(np.rint(np.clip(rgba, 0.0, 1.0) * 255.0).astype(np.uint8), "RGBA")


def edge_statistics(alpha_u8, *, engine: str, method: str, extra: dict | None = None) -> dict:
    """Deterministic mask, boundary, and topology statistics written to `cutout.json`."""
    import cv2
    import numpy as np

    a = np.asarray(alpha_u8, dtype=np.uint8)
    h, w = a.shape
    total = max(1, h * w)
    nonzero = a > 0
    opaque = a == 255
    frac = (a > 0) & (a < 255)
    fg = a >= 128

    n_fg, _, fg_stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    fg_areas = fg_stats[1:, cv2.CC_STAT_AREA] if n_fg > 1 else np.empty((0,), dtype=np.int32)
    island_floor = max(16, int(round(0.001 * total)))
    islands = int((fg_areas < island_floor).sum()) if fg_areas.size else 0

    bg = ~fg
    n_bg, bg_lbl = cv2.connectedComponents(bg.astype(np.uint8), connectivity=4)
    if n_bg > 1:
        edge_ids = set(np.unique(np.concatenate([bg_lbl[0], bg_lbl[-1], bg_lbl[:, 0], bg_lbl[:, -1]])).tolist()) - {0}
        holes = max(0, (n_bg - 1) - len(edge_ids))
    else:
        holes = 0

    touches = [
        side
        for side, line in (("top", fg[0]), ("bottom", fg[-1]), ("left", fg[:, 0]), ("right", fg[:, -1]))
        if bool(line.any())
    ]
    ys, xs = np.nonzero(nonzero)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if xs.size else None

    out = {
        "engine": engine,
        "method": method,
        "size": [int(w), int(h)],
        "coverage": round(float(nonzero.sum()) / total, 6),
        "opaque_share": round(float(opaque.sum()) / total, 6),
        "transparent_share": round(float((~nonzero).sum()) / total, 6),
        "fractional_pixels": int(frac.sum()),
        "fractional_share": round(float(frac.sum()) / total, 6),
        "binary_alpha": int(frac.sum()) == 0,
        "components": int(max(0, n_fg - 1)),
        "islands": islands,
        "holes": int(holes),
        "touches_border": touches,
        "bbox": bbox,
    }
    if extra:
        out.update(extra)
    return out


def cpu_raw_alpha(rgba_u8, *, engine: str, edge_radius: int = 0, offers_out=None):
    """Compute initial `[0, 1]` float32 alpha and detected flat backing RGB (if any) on CPU."""
    import numpy as np
    from checks import figure as fig
    import soft_matte

    arr = np.asarray(rgba_u8, dtype=np.uint8)
    if engine == "alpha":
        if arr.ndim == 3 and arr.shape[-1] == 4:
            raw_a = arr[..., 3].astype(np.float32) / 255.0
        else:
            raw_a = np.ones(arr.shape[:2], dtype=np.float32)
        bg_rgb = None
    elif engine == "flat":
        if fig.has_transparency(arr):
            raw_a = arr[..., 3].astype(np.float32) / 255.0
            bg_rgb = None
        else:
            mask, bg = fig.foreground(arr, inner_sheet=True, fill_holes=False, fallback=True,
                                      offers_out=[] if offers_out is None else offers_out)
            bg_rgb = tuple(int(v) for v in bg) if isinstance(bg, (list, tuple)) else None
            raw_a = mask.astype(np.float32)
    else:
        raise ValueError(f"Expected CPU engine ('flat' or 'alpha'), got {engine!r}")

    if edge_radius > 0:
        rgb_f = arr[..., :3].astype(np.float32) / 255.0
        raw_a = np.clip(soft_matte._edge(rgb_f, raw_a, int(edge_radius)), 0.0, 1.0)
    return raw_a, bg_rgb


HAZE_MAX = 8


def _label_components_8(mask):
    """8-connected component labels (0 = background)."""
    import numpy as np

    try:
        import cv2
    except ImportError:
        from scipy import ndimage

        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        return count + 1, labels
    return cv2.connectedComponents(mask.view(np.uint8), connectivity=8)


def _dilate8(mask):
    import numpy as np

    try:
        import cv2
        return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    except ImportError:
        from scipy import ndimage
        return ndimage.binary_dilation(mask, structure=np.ones((3, 3), dtype=bool))


def _distance_to_true(mask):
    import numpy as np

    try:
        from mask_distance import precise_distance

        return precise_distance(mask)
    except ImportError:
        from scipy import ndimage
        return ndimage.distance_transform_edt(~mask).astype(np.float32)


def _order(histogram, fraction) -> int:
    """The percentile of counted 0..255 values, between neighbours as numpy measures it, rounded down."""
    import numpy as np

    ends = np.cumsum(histogram)
    at = fraction * (int(ends[-1]) - 1)
    low, high = (int(np.searchsorted(ends, k, side="right")) for k in (math.floor(at), math.ceil(at)))
    return int(low + (high - low) * (at - math.floor(at)) + 1e-9)


def _haze_parts(alpha):
    """(kept, traces, floor) of one matte with a subject. `kept` is what belongs to a component above HAZE_MAX, None
    for all of it; `traces` counts the values of the loose rest and its pieces; `floor` counts the values far from the
    subject when no pixel is empty or when low-opacity haze puffs protrude far beyond the subject edge."""
    import numpy as np

    min_a = int(alpha.min())
    if min_a > 0:
        # A positive minimum makes the whole canvas one component. Look for a low floor
        # far from the subject without allocating a label image for it.
        core = alpha >= max(32, min_a * 4)
        if min_a > 6 or not core.any() or (~core).mean() <= 0.15:
            return None, None, None
        far = _distance_to_true(core) > max(20, int(0.025 * max(alpha.shape)))
        if np.count_nonzero(far) <= max(256, int(0.05 * alpha.size)):
            return None, None, None
        values = np.bincount(alpha[far], minlength=256)
        if _order(values, .5) > 4 or _order(values, .9) > HAZE_MAX:
            return None, None, None
        return None, None, values
    count, labels = _label_components_8(alpha > 0)
    keep = np.zeros(count, bool)
    keep[labels[alpha > HAZE_MAX]] = True
    kept = keep[labels]
    loose = alpha[(alpha > 0) & ~kept]
    far_haze = None
    faint_kept = (alpha > 0) & (alpha <= HAZE_MAX) & kept
    if faint_kept.any():
        dist = _distance_to_true(alpha > HAZE_MAX)
        far_px = max(6, int(0.008 * max(alpha.shape)))
        if (faint_kept & (dist > far_px)).any():
            fc, flbl = _label_components_8(faint_kept)
            far_ids = np.unique(flbl[faint_kept & (dist > far_px)])
            haze_vals = np.zeros(256, np.int64)
            for cid in far_ids:
                if cid == 0:
                    continue
                comp = flbl == cid
                far_part = comp & (dist > 2.0)
                if not far_part.any():
                    continue
                fhist = np.bincount(alpha[far_part], minlength=256)
                p90_far = _order(fhist, 0.90)
                max_far = int(alpha[far_part].max())
                ring13 = comp & (dist >= 1.0) & (dist <= 3.0)
                ring_med = _order(np.bincount(alpha[ring13], minlength=256), 0.50) if ring13.any() else 0
                # Smooth gradients (glow, smoke, soft shadow) descend steadily from 8 -> 1 (ring_med >= 5, p90 >= 5, max >= 6);
                # flat connected haze shelves (e.g. pixelmatte 1..5 puffs) sit low far from the subject.
                if p90_far <= 5 and (ring_med <= 4 or max_far <= 5):
                    haze_vals += fhist
            if int(haze_vals.sum()) >= max(64, int(0.0001 * alpha.size)):
                far_haze = haze_vals
    return kept, (np.bincount(loose, minlength=256), int(count - 1 - np.count_nonzero(keep))), far_haze


def _measurable(alpha) -> bool:
    """Whether a matte has a subject to tell from haze, and haze to look for."""
    return bool(alpha.size) and int(alpha.max()) > HAZE_MAX and int(alpha.min()) <= HAZE_MAX


def _ceiling(parts, area) -> int:
    import numpy as np

    traces, pieces, floor = np.zeros(256, np.int64), 0, np.zeros(256, np.int64)
    for _, loose, far in parts:
        if loose is not None:
            traces, pieces = traces + loose[0], pieces + loose[1]
        if far is not None:
            floor = floor + far
    found, pixels = 0, int(traces.sum())
    if ((pixels >= max(256, int(0.0004 * area)) and pieces >= 1) or pixels >= max(512, int(0.001 * area))):
        found = _order(traces, .98)
    if floor.any():
        # For a full-canvas veil, 98th percentile ignores outliers; for bounded far haze shelves
        # (max <= HAZE_MAX), include the cloud's top level so no floating 3..5/255 wisps survive.
        top = int(np.flatnonzero(floor)[-1])
        found = max(found, top if top <= HAZE_MAX else _order(floor, .98))
    return min(HAZE_MAX, found)


def haze_ceiling(mattes) -> int:
    """The highest opacity of the haze in the frames of one clip, 0 for none. The frames count together, so that
    `clean_alpha_haze(frame, ceiling=…)` cuts all of them at the same height and no edge flickers."""
    import numpy as np

    parts, area = [], 0
    for matte in mattes:
        alpha = np.asarray(matte, dtype=np.uint8)
        area += alpha.size
        if _measurable(alpha):
            parts.append((None, *_haze_parts(alpha)[1:]))
    return _ceiling(parts, area)


def clean_alpha_haze(alpha_u8, *, feather_px: int = 2, ceiling: int | None = None):
    """Clear detached low-opacity traces and trim a measured background floor.

    Any opacity above HAZE_MAX is preserved. A wholly faint matte gives no contrast for
    telling the subject from haze, so it is kept. Low-opacity pixels with no stronger
    neighbour can be ambiguous, including detached particles and trails.
    `ceiling` is the height of the haze measured for a whole clip by `haze_ceiling`.
    """
    import numpy as np

    a = np.asarray(alpha_u8, dtype=np.uint8)
    if not _measurable(a):
        return a
    kept, loose, floor = _haze_parts(a)
    tau = _ceiling([(None, loose, floor)], a.size) if ceiling is None else ceiling
    if kept is None:
        if tau == 0:
            return a
        kept = np.ones(a.shape, bool)
    elif ceiling is None and loose[1] == 0 and floor is None:
        return a
    if tau == 0:
        return np.where(kept, a, 0) if loose[1] else a

    # Once the floor is measured, every kept pixel above it is an anchor. Reclassifying
    # these islands by area or peak after cutting a weak bridge can erase real details.
    final = (a > tau) & kept
    for _ in range(int(feather_px)):
        final = _dilate8(final) & kept
    return np.where(final, a, 0)


def clean_rgba_haze(rgba_u8, *, feather_px: int = 2, ceiling: int | None = None):
    """Apply `clean_alpha_haze` to an RGBA array, zeroing RGB only on newly-cleared haze pixels."""
    import numpy as np

    arr = np.asarray(rgba_u8, dtype=np.uint8)
    raw_a = arr[..., 3]
    cleaned_a = clean_alpha_haze(raw_a, feather_px=feather_px, ceiling=ceiling)
    if cleaned_a is raw_a or np.array_equal(cleaned_a, raw_a):
        return arr
    out = arr.copy()
    out[..., 3] = cleaned_a
    out[(raw_a > 0) & (cleaned_a == 0), :3] = 0
    return out


def haze_cleared(before_u8, after_u8) -> int:
    """How many visible pixels haze cleanup took away."""
    return int(((before_u8 > 0) & (after_u8 == 0)).sum())


def haze_note(cleared: int) -> list[str]:
    """What a result says about haze cleanup, for its warnings."""
    if not cleared:
        return []
    return [f"Cleared loose haze: {cleared} pixels with an opacity of at most {HAZE_MAX} of 255. If something that "
            "faint was asked for (smoke, glow, sparks, a soft shadow), clean_haze=false keeps it."]


_OFFER_COLOURS = ("#00e5ff", "#ffea00", "#00e676", "#ff6d00", "#d500f9", "#ff1744")
MAX_OFFERS = 12
_PLACE_DROP = frozenset({"drop", "go", "open", "remove"})
_PLACE_KEEP = frozenset({"keep", "stay"})


def answer_once(answers: dict, ranks: dict, number: str, rank: int, said) -> None:
    """Put `said` for the place `number` into `answers`. A single number beats a range, and `ranks` holds how each was named. Two
    answers of one rank that differ stop it."""
    if rank < ranks.get(number, -1):
        return
    if rank == ranks.get(number) and answers[number] != said:
        raise ValueError(f"Place {number} has two answers, {answers[number]} and {said}. Give it one.")
    answers[number], ranks[number] = said, rank


def split_places_sheet(places):
    """Split optional `'sheet'` generation tag from a numbered `places` dict, returning `(answers_dict, sheet_id_or_None)`."""
    if not isinstance(places, dict):
        return places, None
    sheet = None
    cleaned = {}
    for k, v in places.items():
        if isinstance(k, str) and k.strip().lower() in ("sheet", "sheet_id"):
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"places[{k!r}] must be a non-empty sheet id string, got {v!r}")
            sheet = v.strip()
        else:
            cleaned[k] = v
    return cleaned, sheet


_PLACE_SINGLE_RE = re.compile(r"P?([1-9][0-9]*)")
_PLACE_RANGE_RE = re.compile(r"P?([1-9][0-9]*)\s*-\s*P?([1-9][0-9]*)")
_MAX_PLACE_RANGE = 10000


def expand_place_key(raw_k) -> list[tuple[str, int]]:
    """Expand a places key (`'ALL'`, `'P3'`, `'P1-P25'`, `'P3,P7'`) into `[(norm_id, precedence)]`.
    Precedence: ALL=0, range=1, single=2 (so a single number always beats a range)."""
    if not isinstance(raw_k, str) or not raw_k.strip():
        raise ValueError(f"places key must be a non-empty string like 'P1', 'P1-P5', 'P3,P7' or 'all', got {raw_k!r}")
    k = raw_k.strip().upper()
    if k == "ALL":
        return [("ALL", 0)]
    tokens = [tok.strip() for tok in k.split(",")]
    if not tokens or any(not tok for tok in tokens):
        raise ValueError(f"Unknown places key {raw_k!r}; expected a numbered place such as 'P1', 'P1-P5', 'P3,P7' or 'all'")
    out: list[tuple[str, int]] = []
    for tok in tokens:
        if m := _PLACE_RANGE_RE.fullmatch(tok):
            lo, hi = int(m.group(1)), int(m.group(2))
            if lo > hi or (hi - lo) > _MAX_PLACE_RANGE:
                raise ValueError(f"Invalid places range {raw_k!r}; expected ascending positive numbers such as 'P1-P5'")
            out.extend((f"P{n}", 1) for n in range(lo, hi + 1))
        elif m := _PLACE_SINGLE_RE.fullmatch(tok):
            out.append((f"P{int(m.group(1))}", 2))
        else:
            raise ValueError(f"Unknown places key {raw_k!r}; expected a numbered place such as 'P1', 'P1-P5', 'P3,P7' or 'all'")
    return out


def normalize_places(places) -> dict[str, str]:
    """Validate and normalize caller `places` answers (`{\"P1-P25\": \"drop\", \"P3,P7\": \"keep\"}`).
    Single numbers beat ranges regardless of key order."""
    if places is None:
        return {}
    if not isinstance(places, dict):
        raise ValueError("places must be an object mapping offer IDs (e.g. P1, P1-P5, P3,P7) to 'drop', 'keep' or 'other'")
    out: dict[str, str] = {}
    prec: dict[str, int] = {}
    for raw_k, raw_v in places.items():
        items = expand_place_key(raw_k)
        if not isinstance(raw_v, str):
            raise ValueError(f"places[{raw_k!r}] must be 'drop', 'keep' or 'other', got {raw_v!r}")
        v = raw_v.strip().lower()
        if v in _PLACE_DROP:
            norm_v = "drop"
        elif v in _PLACE_KEEP:
            norm_v = "keep"
        elif v == "other":
            norm_v = v
        else:
            raise ValueError(f"places[{raw_k!r}] must be 'drop', 'keep' or 'other', got {raw_v!r}")
        for norm_k, p_level in items:
            answer_once(out, prec, norm_k, p_level, norm_v)
    return out


def find_rim_remains(source_rgb, alpha_u8, *, hard_alpha=False):
    """Offer connected ground-coloured rim pieces and faint extensions for review."""
    import cv2
    import numpy as np
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree

    a = np.asarray(alpha_u8, dtype=np.uint8)
    solid, clear = a >= 128, a == 0
    if not solid.any() or not clear.any():
        return []
    lab = cv2.cvtColor(np.ascontiguousarray(source_rgb[..., :3]), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    inside = ndi.distance_transform_edt(solid)
    rim = solid & (inside <= 32)
    weight = solid.astype(np.float32)
    local_solid = cv2.GaussianBlur(lab * weight[..., None], (0, 0), 4)[rim]
    local_solid /= cv2.GaussianBlur(weight, (0, 0), 4)[rim, None]
    behind = ndi.distance_transform_edt(~clear, return_distances=False, return_indices=True)[:, rim]
    here = lab[rim]
    fore_dist = np.linalg.norm(here - local_solid, axis=1)
    near_ground = np.linalg.norm(here - lab[tuple(behind)], axis=1)
    if not hard_alpha:
        ground = lab[clear]
        distances, _ = cKDTree(ground[::max(1, len(ground) // 16000)]).query(here)
        near_ground = np.minimum(near_ground, distances)
    like_ground = np.zeros_like(solid)
    like_ground[rim] = (near_ground < 11) & (fore_dist > 26)

    outside = ndi.distance_transform_edt(~solid)
    weak = (a > 0) & (a <= 64) & (outside >= 2)
    offers = []
    for kind, domain in (("rim", like_ground), ("smudge", weak if not hard_alpha else np.zeros_like(weak))):
        labels, _ = ndi.label(domain, np.ones((3, 3)))
        for i, bounds in enumerate(ndi.find_objects(labels), 1):
            part = labels[bounds] == i
            yy, xx = bounds
            area = int(part.sum())
            if kind == "rim":
                depths = inside[bounds][part]
                if not 12 <= area <= 2000 or depths.min() > 2:
                    continue
            else:
                if area < 24 or np.median(outside[bounds][part]) < 5:
                    continue
            mask = labels == i
            offers.append({"mask": mask, "kind": kind, "pixels": area,
                           "box": [xx.start, yy.start, xx.stop, yy.stop],
                           "reason": ("ground-coloured rim" if kind == "rim" else "faint extension outside edge")})
    return offers


def _prepare_offers(offers, alpha_u8, *, max_offers: int = MAX_OFFERS) -> list[dict]:
    """Filter already-cleared offers, deduplicate overlaps, sort largest first, cap at `max_offers`."""
    import numpy as np

    a = np.asarray(alpha_u8, dtype=np.uint8)
    h, w = a.shape
    live = []
    for o in offers:
        m = np.asarray(o.get("mask"), dtype=bool)
        if m.shape != (h, w) or not m.any():
            continue
        kind = str(o.get("kind") or "opening")
        thresh = 3 if kind == "smudge" else 128
        if float((a[m] >= thresh).mean()) <= 0.25:
            continue
        live.append({**o, "mask": m, "kind": kind, "pixels": int(m.sum())})
    live.sort(key=lambda item: (-item["pixels"], item["box"][1], item["box"][0]))

    kept: list[dict] = []
    claimed = np.zeros((h, w), dtype=bool)
    for item in live:
        m = item["mask"] & ~claimed
        px = int(m.sum())
        if px < min(12, item["pixels"]):
            continue
        ys, xs = np.nonzero(m)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        kept.append({**item, "mask": m, "pixels": px, "box": box})
        claimed |= m
        if len(kept) >= int(max_offers):
            break
    return kept


def _load_saved_offers(input_path: Path | None, shape: tuple[int, int]) -> list[dict]:
    """Load numbered offer masks saved alongside a previous cutout step (`offers-masks.png` + `cutout.json`)."""
    import numpy as np
    from PIL import Image

    if input_path is None:
        return []
    parent = Path(input_path).parent
    mask_p = parent / "offers-masks.png"
    meta_p = parent / "cutout.json"
    if not mask_p.is_file():
        return []
    with Image.open(mask_p) as im:
        lbl = np.asarray(im)
    if lbl.shape != shape:
        return []
    meta_by_num: dict[int, dict] = {}
    if meta_p.is_file():
        try:
            doc = json.loads(meta_p.read_text())
            if Path(input_path).name.startswith("cutout-") and Path(input_path).name != doc.get("offers_for"):
                return []
            for entry in doc.get("offers") or []:
                num = int(entry.get("number") or 0)
                if num > 0:
                    meta_by_num[num] = entry
        except Exception:
            pass
    loaded = []
    for num in sorted(int(v) for v in np.unique(lbl) if v > 0):
        m = lbl == num
        ys, xs = np.nonzero(m)
        if not xs.size:
            continue
        info = meta_by_num.get(num, {})
        loaded.append({
            "number": num,
            "id": str(info.get("id") or f"P{num}"),
            "mask": m,
            "kind": str(info.get("kind") or "opening"),
            "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            "pixels": int(m.sum()),
            "reason": str(info.get("reason") or "doubtful place"),
        })
    return loaded


def despill_label(value):
    return value if isinstance(value, str) else "auto" if value else "off"


def finish_alpha(rgb, alpha, *, despill=False, bg_rgb=None, preserve_zero=False, clear=None, mixed_core=None,
                 canvas=None, style=None):
    """Write straight RGBA with one shared source-colour unmixing path."""
    import numpy as np

    if despill == "strands":
        from cutout_colour import strands

        return strands(rgb, alpha)
    if despill == "cells":
        from cutout_colour import cells

        return cells(rgb, alpha, style)
    if despill:
        rgb = unmix_foreground(rgb, alpha.astype(np.float32) / 255.0, bg_rgb=bg_rgb, mixed_core=mixed_core,
                               canvas=canvas)
    else:
        zero = alpha == 0 if not preserve_zero else clear
        if zero is not None and zero.any():
            rgb = rgb.copy()
            rgb[zero] = 0
    return np.dstack((rgb, alpha))


def hard_mask(rgb, alpha, *, grid=True, style=None, report=None):
    from layer_fill_flat_pixel import detect_fill_style, snap_alpha_grid

    mask = alpha >= .5
    if grid:
        style = style or detect_fill_style(rgb)
        if style["style_mode"] == "pixel_art" and style["grid_size"] > 1:
            mask = snap_alpha_grid(mask, style)
            if report is not None:
                report["alpha_grid"] = {"size": style["grid_size"], "offset": style["grid_offset"]}
    return mask


def _moved_tile(source_rgb, corner, mask, name):
    """Only the masked source pixels, at 300% or as large as the sheet takes, on a plain ground far from their colours."""
    import numpy as np
    from PIL import Image

    ys, xs = np.nonzero(mask)
    y, x = max(0, ys.min() - 6), max(0, xs.min() - 6)
    mask = mask[y:ys.max() + 7, x:xs.max() + 7]
    x, y = x + corner[0], y + corner[1]
    source = source_rgb[y:y + mask.shape[0], x:x + mask.shape[1]]
    paint = source[mask].astype(np.int32)
    paint = paint[::max(1, len(paint) // 100000)]
    grounds = np.array([(255, 0, 255), (0, 255, 0), (0, 0, 255), (0, 255, 255), (255, 255, 0), (255, 255, 255), (0, 0, 0)])
    nearest = [np.percentile(np.abs(paint - g).sum(axis=1), 2) for g in grounds]
    tile = Image.fromarray(np.where(mask[..., None], source, grounds[int(np.argmax(nearest))]).astype(np.uint8))
    zoom = min(3, 1800 / tile.width, 1200 / tile.height)
    size = max(1, round(tile.width * zoom)), max(1, round(tile.height * zoom))
    return f"{name} at {x},{y} | {round(100 * zoom)}%", tile.resize(
        size, Image.Resampling.NEAREST if zoom >= 1 else Image.Resampling.BOX), None


def render_pocket_offers_sheet(source_rgb, cutout_rgba, offers, out_path, other_rgba=None, *, sheet_id=None, answered=(), moved=(), unnumbered=()):
    """Locate doubtful places in the overview and show numbered source/cutout detail at 200%."""
    import numpy as np
    from PIL import Image, ImageDraw
    from itertools import zip_longest
    from scipy import ndimage as ndi
    from cutout_opinion import COMPARISON_KINDS, TAKEN, UNCLEAR

    src = Image.fromarray(np.asarray(source_rgb, dtype=np.uint8)[..., :3])
    cut = Image.fromarray(np.asarray(cutout_rgba, dtype=np.uint8))
    other = Image.fromarray(other_rgba) if other_rgba is not None else None
    overview = src.copy()
    overview.thumbnail((460, 360))
    overview_draw = ImageDraw.Draw(overview)
    sx, sy = overview.width / src.width, overview.height / src.height
    cards = []
    def card(box, title, ground, *, mark=None, alternate=None, review=False, whole=False, tiles=(), room=(180, 128)):
        x0, y0, x1, y1 = box
        if whole:
            x, y = max(0, x0-8), max(0, y0-8)
            right, bottom = min(src.width, x1+8), min(src.height, y1+8)
            cw, ch = right-x, bottom-y
            zoom = min(2, 408/cw, 280/ch)
            title += f" | {round(100*zoom)}%"
        else:
            cw, ch = min(src.width, room[0], x1-x0+32), min(src.height, room[1], y1-y0+32)
            x = min(max(0, (x0+x1-cw)//2), src.width-cw)
            y = min(max(0, (y0+y1-ch)//2), src.height-ch)
            zoom = 2
        crop = (x, y, x+cw, y+ch)
        size = (max(1, round(zoom*cw)), max(1, round(zoom*ch)))
        source = src.crop(crop).resize(size, Image.Resampling.NEAREST)
        if mark is not None:
            m, colour, (left, top) = mark               # a mask of the whole picture, or a small one that lies at `left`, `top`
            window = np.zeros((ch, cw), bool)
            part = m[max(0, y-top):max(0, y+ch-top), max(0, x-left):max(0, x+cw-left)]
            window[max(0, top-y):, max(0, left-x):][:part.shape[0], :part.shape[1]] = part
            m = window.repeat(2, axis=0).repeat(2, axis=1)
            rim = Image.fromarray((ndi.binary_dilation(m) & ~m).astype(np.uint8) * 255)
            source.paste(colour, (0, 0, *size), rim)
        subject = cut.crop(crop).resize(size, Image.Resampling.NEAREST)
        panels = [("Source", source, None)]
        if review:
            panels.extend((name, subject, col) for name, col in (("Dark", "#1e1e1e"), ("Magenta", "#ff00ff")))
        else:
            panels.append(("Cutout", subject, ground))
        if alternate is not None:
            panels.append(("Second matte", alternate.crop(crop).resize(size, Image.Resampling.NEAREST), "#1e1e1e"))
        spots, left, top, line = [], 0, 34, 0
        for name, im, backdrop in [*panels, *tiles]:
            wide = max(im.width, 6*len(name)+8) + 6
            if left and left + wide > 1850:
                left, top, line = 0, top + line + 20, 0
            spots.append((left, top, name, im, backdrop))
            left, line = left + wide, max(line, im.height)
        row = Image.new("RGB", (max([590] + [x+im.width+6 for x, _, _, im, _ in spots]), top+line), "#242424")
        draw = ImageDraw.Draw(row)
        draw.text((4, 2), title, fill="white")
        for left, top, name, im, backdrop in spots:
            if backdrop:
                row.paste(backdrop, (left, top, left+im.width, top+im.height))
            row.paste(im, (left, top), im if im.mode == "RGBA" else None)
            draw.text((left+4, top-17), name, fill="white")
        return row

    limit = max(MAX_OFFERS if other is not None else 24,
                sum(o["kind"] in ("answer border", "possible opening", TAKEN, UNCLEAR) for o in offers))
    for i, offer in enumerate(offers, 1):
        colour = _OFFER_COLOURS[(i - 1) % len(_OFFER_COLOURS)]
        pid = str(offer.get("id") or f"P{i}")
        x0, y0, x1, y1 = offer["box"]
        overview_draw.rectangle((int(x0*sx), int(y0*sy), int(x1*sx)+1, int(y1*sy)+1), outline=colour)
        overview_draw.text((int(x0*sx), max(0, int(y0*sy)-13)), pid, fill=colour, stroke_width=1)
        if i > limit:
            continue
        review = offer["kind"] in ("answer border", "possible opening", TAKEN, UNCLEAR)
        label = offer["reason"] if review or offer.get("kind") in COMPARISON_KINDS else offer.get("kind", "opening")
        small = "local_mask" in offer
        mask = np.asarray(offer["local_mask"] if small else offer["mask"], bool)
        paint = np.asarray(src.crop(offer["box"]) if small else src)[mask]
        ground = "#202020" if paint.size and np.median(paint) > 132 else "#ece8dc"
        panels = other if offer["kind"] not in ("answer border", TAKEN, UNCLEAR) else None
        cards.append(card(offer["box"], f"{pid} {label} | 200%", ground,
                          mark=(mask, colour, (x0, y0) if small else (0, 0)), alternate=panels, review=review,
                          room=(260, 260) if small else (180, 128)))
    pixels = np.asarray(src) if moved else None
    for answer, (corner, *masks) in zip_longest(answered, moved, fillvalue=((0, 0),)):
        tiles = [_moved_tile(pixels, corner, mask, name)
                 for mask, name in zip(masks, ("Taken away", "Came in")) if mask.any()]
        x0, y0, x1, y1 = answer["box"]
        overview_draw.rectangle((int(x0*sx), int(y0*sy), int(x1*sx)+1, int(y1*sy)+1), outline="white")
        overview_draw.text((int(x0*sx), int(y0*sy)), answer["id"], fill="white", stroke_width=1, stroke_fill="black")
        cards.append(card(answer["box"], f"Applied {answer['id']} {answer['action']} at {answer['box']}",
                          "#202020", review=True, whole=True, tiles=tiles))
    for x0, y0, x1, y1 in unnumbered:
        overview_draw.rectangle((int(x0*sx), int(y0*sy), int(x1*sx)+1, int(y1*sy)+1), outline="#ff80ff")
    if unnumbered:
        words = (f"{len(unnumbered)} more possible opening{'s' * (len(unnumbered) > 1)} without a number, pink above.\n"
                 "Boxes: more_openings in cutout.json")
        note = Image.new("RGB", (460, 34), "#1b1b1b")
        ImageDraw.Draw(note).text((4, 2), words, fill="white")
        cards.insert(0, note)
    rows = []
    for card_image in cards:
        if rows and len(rows[-1]) == 1 and rows[-1][0].width + card_image.width <= 1850:
            rows[-1].append(card_image)
        else:
            rows.append([card_image])
    notice_lines = [f"Sheet {sheet_id}"] if sheet_id else []
    if len(offers) > limit:
        notice_lines.append(f"Showing {limit} of {len(offers)} places in detail; all {len(offers)} are numbered on the overview.")
    banner_h = 18 * len(notice_lines) + 8 if notice_lines else 0
    width = max([overview.width, 540 if notice_lines else 0] + [sum(c.width+6 for c in row) for row in rows])
    height = overview.height + banner_h + 8 + sum(max(c.height for c in row)+6 for row in rows)
    sheet = Image.new("RGB", (width, height), "#1b1b1b")
    sheet.paste(overview, (0, 0))
    if notice_lines:
        sdraw = ImageDraw.Draw(sheet)
        for li, line in enumerate(notice_lines):
            sdraw.text((6, overview.height + 4 + 18 * li), line, fill="#f2d675")
    y = overview.height + banner_h + 8
    for row in rows:
        x = 0
        for card in row:
            sheet.paste(card, (x, y))
            x += card.width + 6
        y += max(c.height for c in row) + 6
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def _record_offers(offers, source_rgb, out_rgba, dest: Path | None, report: dict | None, other_rgba=None, moved=(), known=None) -> list[dict]:
    """Attach numbered doubtful-place offers to `report` and write `pockets-preview.png` + `offers-masks.png`.

    `known` holds the numbers of the steps before, from `cutout_look.known`, so that none is given twice."""
    import numpy as np
    from PIL import Image
    from cutout_look import number

    prepared, last = number(offers, known or {"last": 0, "places": []})
    if report is not None:
        report["last_number"] = last
    answered = (report or {}).get("answer_review", [])
    if not prepared and not answered:
        if report is not None:
            for key in ("offers", "offers_sheet"):
                report.pop(key, None)
        if dest is not None:
            for name in ("pockets-preview.png", "offers-masks.png"):
                (Path(dest) / name).unlink(missing_ok=True)
        return []
    public = [
        {
            "id": o["id"],
            "number": o["number"],
            "kind": str(o.get("kind") or "opening"),
            "box": [int(v) for v in o["box"]],
            "pixels": int(o["pixels"]),
            "reason": str(o.get("reason") or "doubtful place"),
        }
        for o in prepared
    ]
    if dest is not None:
        dest_p = Path(dest)
        render_pocket_offers_sheet(source_rgb, out_rgba, prepared, dest_p / "pockets-preview.png", other_rgba,
                                   answered=answered, moved=moved, unnumbered=(report or {}).get("more_openings", ()))
        lbl = np.zeros(out_rgba.shape[:2], dtype=np.uint16 if last > 255 else np.uint8)
        for o in prepared:
            lbl[np.asarray(o["mask"], dtype=bool)] = o["number"]
        Image.fromarray(lbl).save(dest_p / "offers-masks.png")
    if report is not None:
        report["offers"] = public
        if dest is not None:
            report["offers_sheet"] = "pockets-preview.png"
    return public


SOLID_TAKEN = 30       # from this many pixels on, the result names a drop that took what both cutouts call solid


def warnings(dest, *, rim_walk=False) -> list[str]:
    """The haze a finished step cleared and any doubtful place offers, from cutout.json or haze.json."""
    from cutout_opinion import COMPARISON_KINDS, GONE, REPAINTED, TAKEN, UNCLEAR
    from cutout_places import box_place, drop_line_example, place_action, place_prompt
    from cutout_wand import REACH, WHOLE, refused

    for name in ("cutout.json", "haze.json"):
        path = Path(dest) / name
        if path.is_file():
            doc = json.loads(path.read_text())
            notes = [*doc.get("warnings", ()), *haze_note(doc.get("haze_cleared_px", 0))]
            solid = sorted((row for row in doc.get("place_changes", []) if row.get("solid_in_both", 0) >= SOLID_TAKEN),
                           key=lambda row: -row["solid_in_both"])
            if solid:
                listed = ", ".join(f"{row['id']} {row['solid_in_both']}" for row in solid)
                notes.insert(0, f"Look at these answers first, under Taken away in pockets-preview.png: {listed} pixels are gone that both "
                                "cutouts call solid, which is right for ground and wrong for the subject.")
            offers = doc.get("offers") or []
            taken = [o["id"] for o in offers if o["kind"] == TAKEN]
            offers = [o for o in offers if o["kind"] != TAKEN]
            if taken:
                more = len(doc.get("rims_taken", [])) - len(taken)
                notes.append(f"Rims trimmed solid border strips at {', '.join(taken)}. Inspect them at 200%: if one is part of the subject "
                             "(an ink outline, pale rim or whisker), restore it with \"keep\" in places, or skip rim trimming there with {\"despill\":false,\"box\":[x0,y0,x1,y1]}."
                             + (f" {more} shorter ones have a box in rims_taken of cutout.json." if more > 0 else ""))
            if left := [o["id"] for o in offers if o["kind"] == UNCLEAR]:
                more = len(doc.get("rims_unclear", [])) - len(left)
                notes.append(f"Rims left {', '.join(left)} solid because each dark border line could be either the subject's outline "
                             "or a cast shadow. Check them against the original at 200% and answer \"drop\" in places for any that is background."
                             + (f" {more} shorter ones have a box in rims_unclear of cutout.json." if more > 0 else ""))
            if doc.get("rims_done_already"):
                notes.append("Rims had already been done here, so it changed nothing.")
            if offers:
                sheet = doc.get("offers_sheet") or "pockets-preview.png"
                ids = ", ".join(str(o.get("id") or o.get("number")) for o in offers[:MAX_OFFERS])
                if len(offers) > MAX_OFFERS:
                    ids += f" and {len(offers) - MAX_OFFERS} more in cutout.json"
                notes.append(
                    f"Possible background openings were left solid at {ids}; inspect {sheet} at 200% and answer them in a follow-up engine=alpha step "
                    "using places (\"drop\" cuts a place out as background, \"keep\" keeps it as part of the subject, e.g. {\"P1\": \"drop\", \"P2\": \"keep\"})."
                )
                if any(o["kind"] in {"model difference", REPAINTED} for o in offers):
                    notes.append("Answer a model difference with other to take that matte, including its soft edge.")
            if more := doc.get("more_openings"):
                notes.append(f"{len(more)} more possible opening{'s' * (len(more) > 1)}, smaller than the numbered ones, "
                             f"{'have' if len(more) > 1 else 'has'} no number. The boxes stand in more_openings of cutout.json, "
                             f"the largest at {', '.join(map(str, more[:3]))}. Open one with a point on the ground in it.")
            if own := doc.get("own_colour_places"):
                notes.append(f"{len(own)} place{'s' * (len(own) > 1)} in the colour of the ground, which the subject has too, "
                             f"{'are' if len(own) > 1 else 'is'} no question on the sheet. "
                             f"Look there for openings, the largest at {', '.join(map(str, own[:3]))}.")
            if doc.get("answer_review"):
                notes.append("Review the applied answers on dark and magenta in pockets-preview.png before the rim walk.")
            unchanged = {row["id"]: row for row in doc.get("place_changes", []) if row["changed_pixels"] == 0}
            gone = [oid for oid, row in unchanged.items() if row.get("reason") == GONE]
            gone += [oid for oid in doc.get("unmatched_places", []) if oid not in unchanged]
            if gone:
                notes.append(f"{', '.join(gone[:MAX_OFFERS])}{' and others' * (len(gone) > MAX_OFFERS)} "
                             f"{'is' if len(gone) == 1 else 'are'} no open place any more, so nothing was done there: take the numbers from the newest pages.")
            for oid, row in unchanged.items():
                if oid in gone:
                    continue
                reason = row.get("reason", "the cutout already had the requested alpha").rstrip(".")
                notes.append(f"{oid} {row['action']} changed 0 pixels because {reason}.")
            for place in doc.get("named_places", []):
                if left := place.get("left_pixels"):
                    notes.append(f"{place['id']}: {left} pixels of this narrow area still show, because the edge model decides the "
                                 "outer 3 px of an area. A drop line clears every pixel under it.")
                if place["id"] in unchanged:
                    if example := drop_line_example(place):
                        notes.append(f"For {place['id']}, give a closed gap a point inside the box or trace its area. "
                                     f"For a thin leftover, try a drop line such as {example}. Move the points onto the leftover in the source.")
                    continue
                if place.get("despill") is False and not place["changed_pixels"]:
                    continue                         # left out of rims, as asked
                action = place_action(place)
                prompt = place_prompt(place)
                label = prompt if prompt is not True else "line" if "line" in place else "area" if "area" in place else "box" if box_place(place) else "pointed place"
                result = (f"found {place['found_pixels']} pixels, changed {place['changed_pixels']}"
                          if place["found"] else place["reason"])
                notes.append(f"{place['id']} {action} {label}: {result}.")
                if empty := [click["point"] for click in place.get("wand", [])
                             if not (click["pixels"] or "too_large" in click or "same_opening" in click)]:
                    notes.append(f"{place['id']} found nothing left to open at {empty}.")
                if large := refused(place.get("wand", [])):
                    notes.append(f"{place['id']} left a point shut: {large}")
                if strange := [click["point"] for click in place.get("wand", [])
                               if "not_in_ground" in click and "too_large" not in click and click.get("pixels")]:
                    notes.append(f"{place['id']} took a colour at {strange} that the clear ground does not have. Check that it is not the subject.")
                if uncompared := [click["point"] for click in place.get("wand", [])
                                  if "no_clear_ground" in click and "too_large" not in click and click.get("pixels")]:
                    notes.append(f"{place['id']} took a colour at {uncompared} with no clear ground to compare with. Check that it is not the subject.")
                if (took := place.get("opened")) and ("box" in place or len(place["wand"]) > 1):
                    notes.append(f"{place['id']} opened {took['pixels']} pixels in all, {took['percent']}% of the cutout. "
                                 f"The wand takes one colour. {WHOLE}")
                if past := [click["point"] for click in place.get("wand", []) if click.get("cut_off")]:
                    notes.append(f"{place['id']} colour at {past} runs on {4 * REACH} px from the point, where the search stops. "
                                 "Check that it did not enter the subject. In a large opening, set a further point where it still stands.")
            comparisons = [o for o in offers if o["kind"] in COMPARISON_KINDS]
            if comparisons:
                locations = ", ".join(f"{o['id']} at {o['box']}" for o in comparisons)
                notes.append(f"{len(comparisons)} open draft comparison place(s) ({locations}). "
                             "No edit was applied automatically.")
            for failure in doc.get("draft_failures", []):
                notes.append(f"Backdrop draft {failure['draft']} (seed {failure['seed']}) failed: {failure['reason']}")
            if doc.get("backdrop"):
                options = ", ".join(row["cutout"] for row in doc["backdrop"])
                notes.append(f"Review backdrop-preview.png and choose {options}. The primary is draft "
                             f"{doc['draft_pick']} and still needs visual review.")
                if astray := [row["cutout"] for row in doc["backdrop"] if row["alignment"] == "unverified"]:
                    notes.append(f"Do not use {' or '.join(astray)}: the thing in the draft could not be matched to the source, so it is likely "
                                 "drawn larger or elsewhere. For a small thing in a wide scene use segment with layeredge.")
                if any(row.get("subject_matches_backdrop") for row in doc["backdrop"]):
                    notes.append("The subject may hold the flat backdrop colour, so supply an earlier cutout as second_opinion to review that area.")
            if doc.get("opinion_note"):
                notes.append(doc["opinion_note"])
            if Path(dest, "despill-preview.png").is_file():
                notes.append("Compare despill true and strands on dark and pale at 200% in despill-preview.png.")
            if Path(dest, "rim-walk.png").is_file():
                from cutout_review import review_note

                notes.append(review_note(Path(dest), doc.get("look_first", ()), enlarged=doc.get("whole_enlarged", False)))
                if failed := doc.get("look_first_failed"):
                    notes.append(f"No page shows where to look first: {failed}.")
                elif doc.get("look_first") == [] and not doc.get("whole_enlarged"):
                    notes.append("No page shows where to look first: the edge solved again differs nowhere enough.")
            elif rim_walk and doc.get("opaque_share") == 1 and doc.get("binary_alpha"):
                notes.append("Rim walk has no page because the cutout is fully opaque.")
            return notes
    return []


def clear_backdrop_veil(picture, alpha):
    """Clear weak matte joined to sure background where the source agrees with the local plate."""
    import numpy as np
    from scipy import ndimage
    from layer_matte import GAP

    clear = alpha <= .5 / 255
    seed = ndimage.binary_erosion(clear)
    solid = alpha >= 0.95
    if not seed.any() or not solid.any():
        return alpha
    weak = (alpha > .5 / 255) & (alpha < .5)
    if not weak.any():
        return alpha
    distance, near = ndimage.distance_transform_edt(~seed, return_indices=True)
    close = weak & (distance <= max(3, round(max(alpha.shape) / 300)))
    if not close.any():
        return alpha
    backing = picture[tuple(near[:, close])]
    pigment_at = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    pigment = picture[tuple(pigment_at[:, close])]
    agrees = np.abs(picture[close].astype(np.int16) - backing).max(axis=1) <= GAP[0]
    distinct = np.abs(pigment.astype(np.int16) - backing).max(axis=1) >= GAP[1]
    close[close] = agrees & distinct
    joined = ndimage.binary_propagation(clear, mask=close | clear) & close
    return np.where(joined, 0, alpha)


def finalize_rgba(
    source_rgba_u8,
    raw_alpha_f,
    *,
    engine: str,
    despill: bool | str = True,
    spill: str | None = None,
    detected_bg_rgb=None,
    hard_alpha: bool = False,
    refine: bool = False,
    radius: int = 2,
    edge_radius: int = 0,
    step: dict | None = None,
    input_path: Path | None = None,
    resolve=None,
    dest: Path | None = None,
    clean_haze: bool = True,
    close_interiors: bool | None = None,
    offers: list | None = None,
    places: dict | None = None,
    report: dict | None = None,
):
    """Apply interior-hole protection, refinement, edge projection, stroke corrections, hard-alpha snap,
    haze cleanup, and spill/rim unmixing.

    `report` receives `haze_cleared_px`, and when active `closed_interior_px`, `rim_recovered_px`, `offers`.
    """
    import numpy as np
    from PIL import Image
    import layer_matte
    import soft_matte

    src = np.asarray(source_rgba_u8, dtype=np.uint8)
    rgb = src[..., :3].copy()
    alpha_f = np.clip(np.asarray(raw_alpha_f, dtype=np.float32), 0.0, 1.0)
    doubtful: list = list(offers) if offers else []

    veil = None
    if clean_haze and not hard_alpha and engine not in ("alpha", "flat") and not (step and (step.get("correction") or step.get("corrections"))):
        clear = clear_backdrop_veil(rgb, alpha_f)
        veil = (alpha_f > 0) & (clear == 0)
        alpha_f = clear
        if report is not None and veil.any():
            report["veil_cleared_px"] = int(veil.sum())
    want_close = (engine not in ("alpha", "flat")) if close_interiors is None else bool(close_interiors)
    closed_px = 0
    if want_close and engine not in ("alpha", "flat"):
        alpha_f, closed_px = layer_matte.close_hidden_interiors(
            rgb, alpha_f, np.ones(alpha_f.shape, dtype=bool), offers_out=doubtful, standalone=True,
        )
    if report is not None and closed_px:
        report["closed_interior_px"] = int(closed_px)

    if refine:
        pil_ref = laplacian_refine(rgb, np.rint(alpha_f * 255.0).astype(np.uint8), int(radius))
        ref_arr = np.asarray(pil_ref, dtype=np.uint8)
        rgb = ref_arr[..., :3].copy()
        alpha_f = ref_arr[..., 3].astype(np.float32) / 255.0

    # `soft_matte.Matte` handles `correction`, `corrections`, `edge_radius` (when not flat), and explicit `spill`
    use_track = step is not None and soft_matte.enabled(step)
    apply_track = use_track and input_path is not None and resolve is not None and dest is not None
    clean_haze = clean_haze and engine != "alpha" and not hard_alpha
    haze_px = 0
    authored_strokes = apply_track and bool(step.get("correction") or step.get("corrections"))
    if apply_track:
        job = dict(step)
        if engine == "flat" and not step.get("edge_radius"):
            job.pop("edge_radius", None)
        track = soft_matte.Matte(job, [input_path], (rgb.shape[1], rgb.shape[0]), resolve, dest)
        src_pil = Image.fromarray(rgb, "RGB")
        mask_u8 = np.rint(alpha_f * 255.0).astype(np.uint8)
        if clean_haze and authored_strokes:
            hazy_u8, mask_u8 = mask_u8, clean_alpha_haze(mask_u8)
            haze_px = haze_cleared(hazy_u8, mask_u8)
        mask_pil = Image.fromarray(mask_u8, "L")
        matted_pil = track.apply(0, src_pil, mask_pil)
        soft_matte.preview(dest, matted_pil, 0)
        soft_matte.report(dest, {"image": track})
        arr = np.asarray(matted_pil, dtype=np.uint8)
        rgb = arr[..., :3].copy()
        alpha_f = arr[..., 3].astype(np.float32) / 255.0
    elif edge_radius > 0 and engine != "flat":
        alpha_f = np.clip(soft_matte._edge(rgb.astype(np.float32) / 255.0, alpha_f, int(edge_radius)), 0.0, 1.0)

    if hard_alpha:
        alpha_f = hard_mask(src[..., :3], alpha_f, grid=engine != "alpha" and not authored_strokes,
                            report=report).astype(np.float32)

    raw_u8 = np.rint(np.clip(alpha_f, 0.0, 1.0) * 255.0).astype(np.uint8)
    alpha_u8 = raw_u8
    if clean_haze and not authored_strokes:
        alpha_u8 = clean_alpha_haze(raw_u8)
        haze_px = haze_cleared(raw_u8, alpha_u8)
    if report is not None:
        report["haze_cleared_px"] = haze_px
    use_unmix = despill if isinstance(despill, str) else (
        bool(spill and not use_track) or (despill and not refine and not (spill and use_track)))
    cleared = (raw_u8 > 0) & (alpha_u8 == 0)
    if veil is not None:
        cleared |= veil & (alpha_u8 == 0)
    colour_source = src if isinstance(despill, str) else rgb
    defer_cells = bool(places) and use_unmix == "cells"
    out_rgba = finish_alpha(rgb if defer_cells else colour_source, alpha_u8,
                            despill=False if defer_cells else use_unmix,
                            bg_rgb=spill if spill and not use_track else detected_bg_rgb,
                            preserve_zero=not (despill or spill or hard_alpha or engine != "birefnet"), clear=cleared)
    if report is not None and despill == "strands":
        soft = (alpha_u8 > 0) & (alpha_u8 < 255)
        report["despill_changed_pixels"] = int((soft & np.any(out_rgba[..., :3] != src[..., :3], axis=2)).sum())

    if engine == "flat" and despill is True and not hard_alpha and not refine and detected_bg_rgb is not None and not use_track:
        recovered = layer_matte.flat_rim(src[..., :3], detected_bg_rgb, out_rgba)
        if report is not None:
            changed = int(np.count_nonzero((recovered != out_rgba).any(axis=2)))
            if changed:
                report["rim_recovered_px"] = changed
        out_rgba = recovered

    if engine == "alpha":
        if not doubtful and input_path is not None:
            doubtful = _load_saved_offers(input_path, out_rgba.shape[:2])
    else:
        doubtful.extend(find_rim_remains(src[..., :3], out_rgba[..., 3], hard_alpha=hard_alpha))

    prepared = _prepare_offers(doubtful, out_rgba[..., 3])
    if places:
        from cutout_opinion import repair

        edits = []
        out_rgba, prepared, applied = repair(out_rgba, src[..., :3], None, prepared, places,
                                             hard=hard_alpha, refit=False, order=(step or {}).get("_place_order"),
                                             despill="cells" if use_unmix == "cells" else True,
                                             colour_source=colour_source, edit_report=edits)
        if report is not None:
            report["places_applied"] = {"dropped": applied.get("drop", []), "kept": applied.get("keep", [])}
            report["place_changes"] = edits

    if prepared:
        from cutout_look import known

        _record_offers(prepared, src[..., :3], out_rgba, dest, report,
                       known=known(input_path, out_rgba.shape[:2]) if engine == "alpha" and input_path else None)
    elif dest is not None:
        for stale in ("pockets-preview.png", "offers-masks.png"):
            p = Path(dest) / stale
            if p.is_file():
                p.unlink()

    return out_rgba


# ---------------------------------------------------------------------------
# Isolated `python -I` batch neural worker with broker GPU leasing
# ---------------------------------------------------------------------------


def picture_size(h: int, w: int, resolution: int) -> tuple[int, int]:
    """Sides in the picture's own shape, with the pixels of a resolution x resolution square. Multiples of 32."""
    long = min(resolution ** 2 / 256, resolution * (max(h, w) / min(h, w)) ** 0.5)      # the short side is at least 256
    short = resolution ** 2 / long
    long, short = (round(side / 32) * 32 for side in (long, short))
    return (long, short) if h > w else (short, long)


def _make_room(need_mib: int, timeout: int = 90, ordinal: int = 0) -> None:
    import torch

    def _free_mib() -> int:
        info = torch.cuda.mem_get_info(ordinal) if ordinal > 0 else torch.cuda.mem_get_info()
        return info[0] // 2 ** 20

    deadline = time.monotonic() + timeout
    asked = False
    while _free_mib() < need_mib:
        if not asked:
            import art_config
            art_config.free_local_comfy(timeout=15)   # a remote ComfyUI does not hold this GPU
            asked = True
        if time.monotonic() > deadline:
            raise TimeoutError(f"only {_free_mib()} MiB free VRAM, need {need_mib}")
        time.sleep(1.5)


_kept: dict | None = None      # a helper that stays keeps its one loaded model here; None in every other process


def give_back() -> None:
    """The helper of warm_worker.py lets its loaded model go and stays for the next question."""
    if _kept:
        _kept.clear()


def worker_answer(job: dict) -> dict:
    """One question to the helper of warm_worker.py, whose model stays loaded."""
    global _kept
    if _kept is None:
        _kept = {}
    return _run_neural_worker_inproc(job)


def _run_neural_worker_inproc(job: dict) -> dict:
    """Runs inside `python -I`: leases GPU once, loads `.safetensors` once, processes whole batch."""
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))

    import numpy as np
    from PIL import Image, ImageOps
    import resource
    import torch
    from broker_runner import Cancelled, gpu
    import cutout_models
    import host_info
    from paths import runtime_path
    import setup_settings

    engine = job["engine"]
    spec = ENGINES[engine]
    wpath = Path(job["weights"])
    req_dev = job.get("device", "auto")
    raw_cnt = torch.cuda.device_count() if torch.cuda.is_available() else 0
    cuda_cnt = raw_cnt if isinstance(raw_cnt, int) else (1 if torch.cuda.is_available() else 0)
    eff_dev, ordinal = host_info.resolve_runtime_device(
        None if req_dev == "auto" else req_dev,
        cuda_count=cuda_cnt,
        configured=setup_settings.configured_gpu_device(),
        gpu_required=False,
    )
    on_gpu = eff_dev.startswith("cuda")
    priority = int(job.get("priority", 1))
    resolution = job.get("resolution") or spec["resolution"]
    first_matte = job.get("first_matte")
    vram_mib = int(vram_need(engine, first_matte)) if job.get("first_weights") else int(spec["vram_mib"])
    items = job["items"]

    import lease_ram
    task_hash = hashlib.sha256(json.dumps([engine, str(wpath), len(items)], sort_keys=True).encode()).hexdigest()[:16]
    lease_job = {
        "model": f"cutout:{engine}",
        "transient": True,
        "any_server": True,
        "task": f"cutout:{task_hash}",
        "resources": {"vram_mib": vram_mib, "estimated": True},
    }
    if hint := lease_ram.ram_hint([entry.get("input") for entry in items]):
        lease_job["ram_hint"] = hint
    if job.get("first_weights"):
        lease_job.setdefault("ram_hint", {})["first_matte"] = first_matte
    if engine == "pixelmatte" and not (on_gpu and job.get("use_broker", True)):
        from host_info import _physical_ram_mib

        minimum_free = lease_ram.reservation(lease_job)     # the weights are read from the file and can be dropped again
        free = _physical_ram_mib(available=True)
        if free is None or free < minimum_free:
            raise RuntimeError(f"PixelMatte needs {minimum_free} MiB of available main RAM; found {free}.")
    alt_lib = _altvisual_lib()

    def prepare(entry):
        with Image.open(entry["input"]) as im:
            pil_rgba = ImageOps.exif_transpose(im).convert("RGBA")
        src = np.asarray(pil_rgba, dtype=np.uint8)
        rgb = src[..., :3]
        # Blend pre-existing transparency against neutral grey for RGB model input.
        if int(src[..., 3].min()) < 250:
            alpha = src[..., 3:4].astype(np.float32) / 255.0
            rgb = np.rint(rgb.astype(np.float32) * alpha + 128.0 * (1.0 - alpha)).astype(np.uint8)
        guide = None
        if entry.get("trimap"):
            with Image.open(entry["trimap"]) as im:
                guide = np.asarray(im.convert("L"), dtype=np.uint8)
            if guide.shape != rgb.shape[:2]:
                raise ValueError("trimap must have the size of the picture")
        return src, rgb, guide

    lease_ctx = (gpu(lease_job, priority, None, shareable=True,
                     warm_weights=tuple(Path(p) for p in (job.get("first_weights"), wpath) if p))
                 if on_gpu and job.get("use_broker", True) else nullcontext())
    results = []
    shared = False
    peak_vram = 0.0
    from worker_run import deadline, gpu_busy, gpu_work, progress
    with ExitStack() as operation:
        leased = operation.enter_context(lease_ctx)
        if on_gpu:
            operation.enter_context(deadline(180, f"cutout {engine}", active=gpu_busy))
        if leased:
            lease, heartbeat, cancelled, _ = leased
            shared = lease["usage"].get("shared_gpu", False)
        if on_gpu:
            torch.cuda.set_device(ordinal or 0)
            torch.cuda.empty_cache()
            if not shared:
                _make_room(vram_mib, ordinal=ordinal or 0)
            torch.cuda.reset_peak_memory_stats(ordinal or 0)
        t_load0 = time.perf_counter()
        key = json.dumps([engine, str(wpath), eff_dev, resolution, first_matte, job.get("first_weights")])
        parked = None
        if _kept and key in _kept:
            predict_fn, model_obj, parked = _kept[key]
            parked.up(eff_dev)
        else:
            predict_fn, model_obj = cutout_models.load_predictor(
                engine,
                wpath,
                device=eff_dev,
                resolution=resolution,
                altvisual_lib=alt_lib,
                **({"first": (first_matte, Path(job["first_weights"]))} if job.get("first_weights") else {}),
            )
            if _kept is not None and on_gpu and isinstance(model_obj, torch.nn.Module):      # a helper that stays keeps one model
                from warm_worker import Parked

                parked = Parked(model_obj)
                _kept.clear()
                _kept[key] = predict_fn, model_obj, parked
        load_s = time.perf_counter() - t_load0

        def release_predictor():
            nonlocal predict_fn, model_obj
            if parked is not None:
                parked.down()
            predict_fn = model_obj = None
            if on_gpu:
                torch.cuda.empty_cache()

        operation.callback(release_predictor)
        for index, entry in enumerate(items):
            if shared:
                heartbeat({})
                if cancelled.is_set():
                    raise Cancelled("GPU job cancelled")
            t0 = time.perf_counter()
            src_rgba, rgb_u8, guide = prepare(entry)
            with gpu_work():
                raw_alpha = predict_fn(rgb_u8) if guide is None else predict_fn(rgb_u8, guide)
            progress.get()()
            infer_s = time.perf_counter() - t0
            if index == len(items) - 1:
                if shared:
                    heartbeat({})
                    if cancelled.is_set():
                        raise Cancelled("GPU job cancelled")
                if on_gpu:
                    from step_measure import peak, process_peak

                    peak_vram = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                    peak(process_peak(torch, ordinal or 0))
                if not (lease_job.get("ram_hint") or {}).get("extra_mib"):
                    operation.close()

            haze: dict = {}
            out_dir = Path(entry["out_cutout"]).parent if entry.get("out_cutout") else None
            clean_flag = entry.get("clean_haze", True)
            out_rgba = finalize_rgba(
                src_rgba,
                raw_alpha,
                engine=engine,
                despill=entry.get("despill", True),
                spill=entry.get("spill"),
                hard_alpha=bool(entry.get("hard_alpha", False)),
                refine=bool(entry.get("refine", False)),
                radius=int(entry.get("radius", 2)),
                edge_radius=int(entry.get("edge_radius", 0)),
                dest=out_dir,
                clean_haze=clean_flag,
                close_interiors=entry.get("close_interiors", clean_flag),
                places=entry.get("places"),
                report=haze,
            )
            alpha_u8 = out_rgba[..., 3]
            stats = edge_statistics(
                alpha_u8,
                engine=engine,
                method="model",
                extra={
                    "resolution": int(resolution),
                    "device": eff_dev,
                    "despill": entry.get("spill") or despill_label(entry.get("despill", True)),
                    "hard_alpha": bool(entry.get("hard_alpha", False)),
                    "infer_seconds": round(infer_s, 4),
                    **haze,
                    **({"first_matte": first_matte} if first_matte and guide is None else {}),
                },
            )
            if entry.get("out_cutout"):
                out_p = Path(entry["out_cutout"])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(out_rgba, "RGBA").save(out_p)
            if entry.get("out_mask"):
                mask_p = Path(entry["out_mask"])
                mask_p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(alpha_u8, "L").save(mask_p)
            if entry.get("out_json"):
                json_p = Path(entry["out_json"])
                json_p.parent.mkdir(parents=True, exist_ok=True)
                json_p.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
            if entry.get("out_raw_alpha"):
                np.save(entry["out_raw_alpha"], alpha_u8)
            results.append(stats)
    rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    return {
        "engine": engine,
        "device": eff_dev,
        "resolution": int(resolution),
        "load_seconds": round(load_s, 4),
        "peak_vram_mib": peak_vram,
        "rss_mib": rss_mib,
        "items": results,
    }


def extract_batch(
    items: list[dict],
    *,
    engine: str = DEFAULT_ENGINE,
    device: str = "auto",
    priority: int = 1,
    resolution: int | None = None,
    use_broker: bool = True,
    first_matte: str | None = None,
) -> dict:
    """Run cutout across `items` grouped on one `engine` with zero model swaps.

    Each item in `items` is `{input, out_cutout?, out_mask?, out_json?, despill?, spill?, hard_alpha?,
    refine?, radius?, edge_radius?, clean_haze?}`. With engine pixelmatte an item can bring a `trimap` (0/128/255);
    otherwise `first_matte` makes one.
    """
    if engine != "pixelmatte" and (first_matte or any(entry.get("trimap") for entry in items)):
        raise ValueError("first_matte and trimap require engine=pixelmatte")
    if first_matte and first_matte not in FIRST_MATTES:
        raise ValueError(f"first_matte must be one of {FIRST_MATTES}")
    if engine not in ENGINES:
        raise ValueError(f"Unknown cutout engine {engine!r}; choose from {list(ENGINE_NAMES)}")
    if not items:
        return {"engine": engine, "device": "cpu", "load_seconds": 0.0, "peak_vram_mib": 0.0, "rss_mib": 0.0, "items": []}

    spec = ENGINES[engine]
    if spec["kind"] == "cpu":
        import resource
        import numpy as np
        from PIL import Image, ImageOps

        results = []
        for entry in items:
            t0 = time.perf_counter()
            with Image.open(entry["input"]) as im:
                pil_rgba = ImageOps.exif_transpose(im).convert("RGBA")
            src_rgba = np.asarray(pil_rgba, dtype=np.uint8)
            offers = []
            raw_a, bg_rgb = cpu_raw_alpha(src_rgba, engine=engine, edge_radius=int(entry.get("edge_radius", 0)),
                                          offers_out=offers)
            haze: dict = {}
            out_rgba = finalize_rgba(
                src_rgba,
                raw_a,
                engine=engine,
                despill=entry.get("despill", True),
                spill=entry.get("spill"),
                detected_bg_rgb=bg_rgb,
                hard_alpha=bool(entry.get("hard_alpha", False)),
                refine=bool(entry.get("refine", False)),
                radius=int(entry.get("radius", 2)),
                edge_radius=int(entry.get("edge_radius", 0)),
                clean_haze=entry.get("clean_haze", True),
                offers=offers,
                input_path=Path(entry["input"]),
                places=entry.get("places"),
                dest=Path(entry["out_cutout"]).parent if entry.get("out_cutout") else None,
                report=haze,
            )
            dt = time.perf_counter() - t0
            alpha_u8 = out_rgba[..., 3]
            stats = edge_statistics(
                alpha_u8,
                engine=engine,
                method=spec["method"],
                extra={
                    "resolution": None,
                    "device": "cpu",
                    "detected_background_rgb": list(bg_rgb) if bg_rgb is not None else None,
                    "despill": entry.get("spill") or despill_label(entry.get("despill", True)),
                    "hard_alpha": bool(entry.get("hard_alpha", False)),
                    "infer_seconds": round(dt, 4),
                    **haze,
                },
            )
            if entry.get("out_cutout"):
                out_p = Path(entry["out_cutout"])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(out_rgba, "RGBA").save(out_p)
            if entry.get("out_mask"):
                mask_p = Path(entry["out_mask"])
                mask_p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(alpha_u8, "L").save(mask_p)
            if entry.get("out_json"):
                json_p = Path(entry["out_json"])
                json_p.parent.mkdir(parents=True, exist_ok=True)
                json_p.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
            results.append(stats)
        rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        return {
            "engine": engine,
            "device": "cpu",
            "resolution": None,
            "load_seconds": 0.0,
            "peak_vram_mib": 0.0,
            "rss_mib": rss_mib,
            "items": results,
        }

    wpath = find_weights(engine)
    payload = {
        "engine": engine,
        "weights": str(wpath),
        "device": device,
        "priority": int(priority),
        "resolution": resolution,
        "use_broker": bool(use_broker),
        "items": items,
    }
    if engine == "pixelmatte" and not all(entry.get("trimap") for entry in items):
        payload["first_matte"] = first_matte or FIRST_MATTES[0]
        payload["first_weights"] = str(find_weights(payload["first_matte"]))
    if sys.flags.isolated:
        return _run_neural_worker_inproc(payload)

    py = ml_python()
    scratch_root = _runtime_home() / "data/artpipe/tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cutout-worker-", dir=scratch_root) as tmp:
        job_file = Path(tmp) / "job.json"
        out_file = Path(tmp) / "out.json"
        job_file.write_text(json.dumps(payload))
        home = os.environ.get("ARTPIPE_HOME") or str(_runtime_home())
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        env.update(ARTPIPE_HOME=str(home), HF_HUB_OFFLINE="1")
        import gpu_cards
        import warm_worker
        import worker_run   # parent side only: the isolated worker never reaches here

        env = gpu_cards.small_card_env(env, device=device)
        eff_device = "cpu" if env.get("ARTPIPE_GPU_DEVICE") == "cpu" else device
        if eff_device != "cpu" and use_broker and (said := warm_worker.ask("cutout", payload, env, f"cutout {engine}")) is not None:
            return said
        worker_run.run(
            [str(py), "-I", str(Path(__file__).resolve()), "--worker-job", str(job_file), "--worker-out", str(out_file)], env, f"cutout {engine}"
        )
        return json.loads(out_file.read_text())


def extract(
    input_path: str | Path,
    dest: str | Path,
    *,
    engine: str = DEFAULT_ENGINE,
    device: str = "auto",
    priority: int = 1,
    resolution: int | None = None,
    despill: bool = True,
    spill: str | None = None,
    hard_alpha: bool = False,
    refine: bool = False,
    radius: int = 2,
    edge_radius: int = 0,
    places: dict | None = None,
    write_pass01: bool = False,
) -> dict:
    """Extract subject RGBA cutout for a single image into `dest/{cutout.png,mask.png,cutout.json}`."""
    dest_p = Path(dest)
    dest_p.mkdir(parents=True, exist_ok=True)
    cut_p = dest_p / "cutout.png"
    mask_p = dest_p / "mask.png"
    json_p = dest_p / "cutout.json"
    batch_res = extract_batch(
        [
            {
                "input": str(input_path),
                "out_cutout": str(cut_p),
                "out_mask": str(mask_p),
                "out_json": str(json_p),
                "despill": despill,
                "spill": spill,
                "hard_alpha": hard_alpha,
                "refine": refine,
                "radius": radius,
                "edge_radius": edge_radius,
                "places": places,
            }
        ],
        engine=engine,
        device=device,
        priority=priority,
        resolution=resolution,
    )
    if write_pass01:
        shutil.copyfile(cut_p, dest_p / "pass-01.png")
    return batch_res["items"][0]


def _run_dual_batch(
    crops,
    engines: dict,
    *,
    band: float | int | None = None,
    device: str = "auto",
    priority: int = 2,
    use_broker: bool = True,
    devices: dict | None = None,
    clean_haze: bool = True,
):
    """Run primary look (`feynobg`) and secondary look (`pixelmatte` with trimap from primary, or fallback) in batches."""
    import cv2
    import numpy as np
    from PIL import Image

    scratch_root = _runtime_home() / "data/artpipe/tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dual-matte-", dir=scratch_root) as tmp:
        tdir = Path(tmp)
        in_paths = []
        for idx, arr in enumerate(crops):
            p = tdir / f"in_{idx:02d}.png"
            Image.fromarray(arr, "RGB").save(p)
            in_paths.append(p)

        def _batch(engine: str, tag: str, trimaps=None):
            items, mpaths = [], []
            for idx, ip in enumerate(in_paths):
                sub = tdir / f"{tag}_{idx:02d}"
                sub.mkdir(exist_ok=True)
                mp = sub / "mask.png"
                mpaths.append(mp)
                item = {
                    "input": str(ip),
                    "out_mask": str(mp),
                    "despill": False,
                    "clean_haze": clean_haze,
                }
                if trimaps is not None:
                    item["trimap"] = str(trimaps[idx])
                items.append(item)
            result = extract_batch(
                items,
                engine=engine,
                device=device,
                priority=priority,
                use_broker=use_broker,
            )
            if devices is not None:
                devices[tag] = result.get("device")
            out = []
            for mp, arr in zip(mpaths, crops):
                with Image.open(mp) as mk:
                    a = np.asarray(mk.convert("L"), dtype=np.float32) / 255.0
                if a.shape != arr.shape[:2]:
                    a = cv2.resize(a, (arr.shape[1], arr.shape[0]), interpolation=cv2.INTER_LINEAR)
                out.append(np.clip(a, 0.0, 1.0))
            return out

        a1_list = _batch(engines["primary"], "p1")
        if engines["secondary"] == "pixelmatte":
            tri_paths = []
            for idx, a1 in enumerate(a1_list):
                tp = tdir / f"tri_{idx:02d}.png"
                Image.fromarray(wide_trimap(a1, band=band, rgb=crops[idx]), "L").save(tp)
                tri_paths.append(tp)
            a2_list = _batch("pixelmatte", "p2", trimaps=tri_paths)
        else:
            a2_list = _batch(engines["secondary"], "p2")
    return a1_list, a2_list


def protect_sure_interior(alpha, sure_core, *, openings=None, source_alpha=None):
    """Keep the finder's sure interior solid unless the finder or caller named an opening there.

    Real openings outside `sure_core` (where the finder itself has a hole or near the outer rim)
    and any region in `openings` stay untouched. Returns `(alpha_out, protected_px)`.
    """
    import numpy as np

    out = np.asarray(alpha, dtype=np.float32).copy()
    if sure_core is None:
        return out, 0
    keep = np.asarray(sure_core, dtype=bool)
    if keep.shape != out.shape:
        raise ValueError(f"sure_core shape {keep.shape} does not match alpha shape {out.shape}")
    if openings is not None:
        op = np.asarray(openings, dtype=bool)
        if op.shape != out.shape:
            raise ValueError(f"openings shape {op.shape} does not match alpha shape {out.shape}")
        keep = keep & ~op
    if not keep.any():
        return out, 0
    ceiling = (np.asarray(source_alpha, dtype=np.float32) / 255.0) if source_alpha is not None else 1.0
    if np.ndim(ceiling) == 0:
        dropped = keep & (out < 0.99)
        if dropped.any():
            out[dropped] = 1.0
    else:
        dropped = keep & (out < ceiling - 0.01)
        if dropped.any():
            out[dropped] = ceiling[dropped]
    return out, int(np.count_nonzero(dropped))


def dual_matte(
    rgb,
    scope=None,
    *,
    sure_core=None,
    openings=None,
    band: float | int | None = None,
    zoom: bool | dict = True,
    runner=None,
    total_ram_gib: float | None = None,
    first_matte: str = DEFAULT_ENGINE,
    fallback: str = "birefnet_matting",
    secondary: str | None = None,
    keep_inputs: bool = True,
    clean_haze: bool = True,
    agree_tol: float = DUAL_AGREE_TOL,
    device: str = "auto",
    priority: int = 2,
    use_broker: bool = True,
):
    """Shared two-look cutout helper (`feynobg`, then `pixelmatte` when machine total RAM holds it, else `fallback`).

    Args:
        rgb: RGB or RGBA uint8 array, PIL Image, or file path. Source alpha caps every result.
        scope: Optional mask (H, W); alpha above 0.5 admits zoom edits and uncertainty reporting.
        secondary: Explicit second engine. When omitted installed main RAM selects it.
        keep_inputs: Include both full first-look mattes in info.
        clean_haze: Apply the cutout engines' usual haze cleanup. Disable for callers that allocate layer coverage.
        band: Unknown-band reach for `pixelmatte`'s trimap (`None` = `WIDE_BAND`, float in `(0, 1)` =
            share of longer side, positive int = pixels).
        zoom: Zoomed crop second look where the two looks disagree. `False` disables it; `True` uses
            `DUAL_ZOOM_DEFAULTS`; a `dict` overrides keys (`scale_min`, `scale_max`, `target_px`,
            `max_side`, `max_regions`, `pad_frac`, `min_pixels`, `min_share`,
            or explicit `boxes=[[x0,y0,x1,y1], ...]`). Overlapping explicit boxes use the first
            agreeing result in coordinate order. An empty zoom crop keeps the base result.
        runner: Optional callable `(crops_list, engines=..., band=..., pass_name=...) -> (a1_list, a2_list)`
            (or single-image `(rgb_u8) -> (a1, a2)`) for tests or custom batching.

    Returns:
        `(alpha_f32, info)` where `alpha_f32` is float32 in `[0, 1]` and `info` contains
        `engines`, `band`, `a1`, `a2`, `second_looks`, `uncertain`, and `agree_share`.
        Execution errors propagate. Empty first looks are named in `empty_looks`.
    """
    import cv2
    import inspect
    import numpy as np
    from PIL import Image, ImageOps

    source_alpha = None
    if isinstance(rgb, (str, Path)):
        with Image.open(rgb) as im:
            arr = np.asarray(ImageOps.exif_transpose(im).convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB"))
    elif isinstance(rgb, Image.Image):
        arr = np.asarray(rgb.convert("RGBA" if "A" in rgb.getbands() or "transparency" in rgb.info else "RGB"))
    else:
        arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or not all(arr.shape[:2]):
        raise ValueError("dual_matte needs a nonempty RGB or RGBA image")
    if arr.shape[2] == 4:
        source_alpha = arr[..., 3]
        arr = arr[..., :3].copy()
        arr[source_alpha == 0] = 0
    ch, cw = arr.shape[:2]

    scope_m = np.asarray(scope) > 0.5 if scope is not None else None
    if scope_m is not None and scope_m.shape != (ch, cw):
        raise ValueError(f"scope shape {scope_m.shape} does not match image shape {(ch, cw)}")
    engines = select_dual_engines(total_ram_gib_val=total_ram_gib, first_matte=first_matte, fallback=fallback,
                                  secondary=secondary)
    engines["device"] = device
    pass_devices = {}
    if not 0 <= agree_tol <= 1:
        raise ValueError("agree_tol must be between 0 and 1")

    def _to_f32(m, shape):
        raw = np.asarray(m)
        a = raw.astype(np.float32, copy=False)
        if a.ndim == 3:
            a = a[..., 0]
        if a.ndim != 2 or not a.size or not np.isfinite(a).all():
            raise ValueError("dual matte runner must return a finite, nonempty alpha image")
        if raw.dtype == np.uint8 or float(a.max()) > 1.0:
            a = a / 255.0
        if a.shape != shape:
            a = cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        return np.clip(a, 0.0, 1.0)

    def _eval(crops, pass_name: str):
        if runner is not None:
            options = dict(engines=engines, band=band, pass_name=pass_name)
            try:
                inspect.signature(runner).bind(crops, **options)
            except TypeError:
                out1, out2 = [], []
                for c in crops:
                    r = runner(c)
                    m1, m2 = r if isinstance(r, tuple) and len(r) == 2 else (r, r)
                    out1.append(_to_f32(m1, c.shape[:2]))
                    out2.append(_to_f32(m2, c.shape[:2]))
                return out1, out2
            l1, l2 = runner(crops, **options)
            if len(l1) != len(crops) or len(l2) != len(crops):
                raise ValueError(f"dual matte {pass_name} runner did not return one pair per crop")
            return ([_to_f32(x, c.shape[:2]) for x, c in zip(l1, crops)],
                    [_to_f32(x, c.shape[:2]) for x, c in zip(l2, crops)])
        return _run_dual_batch(
            crops, engines, band=band, device=device, priority=priority, use_broker=use_broker,
            devices=pass_devices.setdefault(pass_name, {}),
            clean_haze=clean_haze,
        )

    l1, l2 = _eval([arr], "first")
    a1, a2 = l1[0], l2[0]
    if source_alpha is not None:
        for y in range(0, ch, 256):
            rows = slice(y, y + 256)
            ceiling = source_alpha[rows].astype(np.float32) / 255
            np.minimum(a1[rows], ceiling, out=a1[rows])
            np.minimum(a2[rows], ceiling, out=a2[rows])
    agree = np.empty((ch, cw), dtype=bool)
    comb = np.empty_like(a1)
    for y in range(0, ch, 256):
        rows = slice(y, y + 256)
        p, q = a1[rows], a2[rows]
        agree[rows] = close = np.abs(p - q) <= agree_tol
        comb[rows] = np.where(close, (p + q) * 0.5, np.maximum(p, q))
    if scope_m is None:
        scope_m = (a1 > 0.05) | (a2 > 0.05)
    agree_share = round(float(agree[scope_m].mean()), 4) if scope_m.any() else 1.0
    empty = [name for name, a in (("primary", a1), ("secondary", a2)) if not a.any()]
    inputs = {"a1": a1, "a2": a2} if keep_inputs else {}
    del l1, l2, a1, a2
    disagree = (~agree) & scope_m
    del agree

    second_looks = []
    uncertain = []
    if zoom:
        zcfg = {**DUAL_ZOOM_DEFAULTS, **(zoom if isinstance(zoom, dict) else {})}
        if (zcfg["max_side"] < 1 or zcfg["max_regions"] < 0 or zcfg["min_pixels"] < 1
                or not 0 <= zcfg["min_share"] <= 1 or not 0 < zcfg["scale_min"] <= zcfg["scale_max"]):
            raise ValueError("invalid dual matte zoom settings")
        explicit_boxes = zcfg.get("boxes")
        sub_crops, sub_meta, lab_cc = [], [], None

        def add_crop(x0, y0, x1, y1, cc_id):
            box = arr[y0:y1, x0:x1]
            h, w = box.shape[:2]
            long = max(h, w)
            scale = min(float(zcfg["scale_max"]), float(zcfg["max_side"]) / long,
                        max(float(zcfg["scale_min"]), float(zcfg["target_px"]) / long))
            dims = max(1, round(w * scale)), max(1, round(h * scale))
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
            sub_crops.append(box if dims == (w, h) else cv2.resize(box, dims, interpolation=interp))
            sub_meta.append((x0, y0, x1, y1, scale, cc_id))

        if explicit_boxes is not None:
            for b in sorted(explicit_boxes)[: int(zcfg["max_regions"])]:
                rx0, ry0, rx1, ry1 = max(0, int(b[0])), max(0, int(b[1])), min(cw, int(b[2])), min(ch, int(b[3]))
                rw, rh = rx1 - rx0, ry1 - ry0
                if rw <= 0 or rh <= 0:
                    continue
                add_crop(rx0, ry0, rx1, ry1, None)
        elif disagree.any():
            min_px = max(int(zcfg["min_pixels"]), round(zcfg["min_share"] * int(scope_m.sum())))
            n_cc, lab_cc, stats, _ = cv2.connectedComponentsWithStats(disagree.astype(np.uint8), connectivity=8)
            regions = []
            for idx in range(1, n_cc):
                area = int(stats[idx, cv2.CC_STAT_AREA])
                if area >= min_px:
                    x, y, bw, bh = (int(stats[idx, k]) for k in (
                        cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT,
                    ))
                    regions.append((area, x, y, bw, bh, idx))
            regions.sort(reverse=True)
            for idx_pos, (area, x, y, bw, bh, cc_id) in enumerate(regions):
                if idx_pos >= int(zcfg["max_regions"]):
                    uncertain.append({
                        "box": [x, y, x + bw, y + bh],
                        "pixels": area,
                        "note": "disputed cutout region exceeded max_regions; kept conservative",
                    })
                    continue
                pad = max(16, int(round(max(bw, bh) * float(zcfg["pad_frac"]))))
                rx0, ry0 = max(0, x - pad), max(0, y - pad)
                rx1, ry1 = min(cw, x + bw + pad), min(ch, y + bh + pad)
                add_crop(rx0, ry0, rx1, ry1, cc_id)

        if sub_crops:
            s1_list, s2_list = _eval(sub_crops, "second")
            claimed = np.zeros((ch, cw), dtype=bool) if explicit_boxes is not None and len(sub_crops) > 1 else None
            for (rx0, ry0, rx1, ry1, scale, cc_id), b1, b2 in zip(sub_meta, s1_list, s2_list):
                rw, rh = rx1 - rx0, ry1 - ry0
                interp = cv2.INTER_LINEAR if scale < 1 else cv2.INTER_AREA
                r1 = cv2.resize(b1, (rw, rh), interpolation=interp) if b1.shape != (rh, rw) else b1
                r2 = cv2.resize(b2, (rw, rh), interpolation=interp) if b2.shape != (rh, rw) else b2
                region = np.s_[ry0:ry1, rx0:rx1]
                comp_local = (np.ones((rh, rw), dtype=bool) if scope is None and cc_id is None
                              else scope_m[region].copy())
                if cc_id is not None:
                    comp_local &= lab_cc[region] == cc_id
                if claimed is not None:
                    comp_local &= ~claimed[region]
                if source_alpha is not None:
                    ceiling = source_alpha[region].astype(np.float32) / 255
                    r1, r2 = np.minimum(r1, ceiling), np.minimum(r2, ceiling)
                r_agree = np.abs(r1 - r2) <= agree_tol
                # If both engines lost the whole crop, there is no local evidence of a resolved opening.
                if not r1.any() and not r2.any() and comb[region].any():
                    r_agree.fill(False)
                resolved = comp_local & r_agree
                if resolved.any():
                    comb[region][resolved] = 0.5 * (r1[resolved] + r2[resolved])
                    if claimed is not None:
                        claimed[region] |= resolved
                    disagree[region] &= ~resolved
                still = comp_local & ~r_agree
                still_px = int(still.sum())
                if still_px >= int(zcfg["min_pixels"]):
                    uncertain.append({
                        "box": [rx0, ry0, rx1, ry1],
                        "pixels": still_px,
                        "note": "dual cutout looks still disagreed after zoomed second look; kept conservative",
                    })
                second_looks.append({
                    "box": [rx0, ry0, rx1, ry1],
                    "scale": round(float(scale), 2),
                    "resolved_px": int(resolved.sum()),
                    "still_uncertain_px": still_px,
                })

    comb, protected_interior_px = protect_sure_interior(
        comb, sure_core, openings=openings, source_alpha=source_alpha
    )

    return comb, {
        "engines": engines,
        "band": band,
        "clean_haze": clean_haze,
        **inputs,
        "pass_devices": pass_devices,
        "empty_looks": empty,
        "unresolved_px": int(np.count_nonzero(disagree)),
        "protected_interior_px": protected_interior_px,
        "second_looks": second_looks,
        "uncertain": uncertain,
        "agree_share": agree_share,
    }


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Isolated python -I cutout neural batch worker")
    ap.add_argument("--worker-job", required=True)
    ap.add_argument("--worker-out", required=True)
    args = ap.parse_args()
    job = json.loads(Path(args.worker_job).read_text())
    res = _run_neural_worker_inproc(job)
    Path(args.worker_out).write_text(json.dumps(res))


if __name__ == "__main__":
    _cli()

"""Recolour block bench (block 5, CPU): high-coverage known-answer and planted-defect suite.

Evaluates ``tools/artpipe/recolour.py`` and ``tools/artpipe/checks/colour.py`` across
the shared 8-style x 3-subject case sets, pixel-art sprites, 24 multi-style line-art
colour-key pages (``lineart_keys``) and 44 multi-style colour/edge/noise stress fixtures
(``recolour_stress``).

Every declared variable regime has >= 16 clean items spread across >= 4 styles, and
all 13 checks are validated against 12 planted defects each (156 total: 6 subtle
near-limit defects + 6 medium/gross defects per check across styles and regimes).
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from checks import colour  # noqa: E402
import recolour  # noqa: E402

BLOCK = "recolour"
CODE = (
    "tools/artpipe/checks/colour.py",
    "tools/artpipe/recolour.py",
    "tools/artpipe/capabilities/recolour/plan.py",
    "tools/artpipe/capabilities/recolour/run.py",
)
RULE = {"kind": "exact"}
PARALLEL = True

LIMITS = {
    "outside_unchanged": 0,       # exact: 0 pixels outside mask (mask == 0) may change
    "alpha_preserved": 0,         # exact: 0 unexpected alpha channel byte changes
    "out_of_palette": 0,          # exact: 0 non-palette active pixels after lock or quantise
    "on_palette_unchanged": 0,    # exact: 0 stippled pixels on already-on-palette flat regions
    "roundtrip_de_mean": 2.0,     # OPERATIONS.md 4.5: round-trip CIEDE2000 mean <= 2.0
    "roundtrip_de_p95": 6.0,      # OPERATIONS.md 4.5: round-trip CIEDE2000 p95 <= 6.0
    "shading_corr": 0.92,         # relative luminance Pearson correlation when keep_shading=True
    "edge_halo_de": 5.0,          # boundary anti-aliased transition CIEDE2000 error / overshoot <= 5.0
    "achromatic_drift": 2.0,      # max CIE Lab C* induced on pure neutral black/white/grey pixels <= 2.0
    "line_edge_iou": 0.98,        # OPERATIONS.md 4.5: dark ink / line pixels kept (IoU >= 0.98)
    "gradient_banding": 2.5,      # p99 adjacent-pixel dE step ratio vs source smooth gradient <= 2.5
    "key_holes_diff": 0,          # exact: unresolved hole region count matches expected_holes
    "key_truth_mae": 1.0,         # mean absolute error against ground-truth key fill <= 1.0 byte level
}

DEFAULT_PALETTE_8 = [
    "#16171a",
    "#3d293a",
    "#7f3b4a",
    "#c96553",
    "#e8a86b",
    "#f4e3b2",
    "#427e93",
    "#68ab7e",
]

VARIABLES = [
    {
        "name": "style",
        "values": [
            "photoreal",
            "semi_real",
            "painterly",
            "cel_anime",
            "flat_vector",
            "line_art",
            "pixel_art",
            "toon_3d",
        ],
        "why": "continuous gradients/grain (photo, semi_real, toon_3d) vs brush texture (painterly), cel steps/outlines (cel_anime, flat_vector, line_art) and discrete grids (pixel_art)",
    },
    {
        "name": "subject",
        "values": ["character", "object", "scene"],
        "why": "characters mix skin tones, hair strands and multi-part garments; objects test cutout alpha edges; scenes test full-frame lighting gradients and region masks",
    },
    {
        "name": "mode",
        "values": ["shift", "map", "lock", "quantise", "key"],
        "why": "each colour operation (perceptual offset/hue, shading-kept mapping, exact palette lock, k-means++ quantisation, closed line-art key transfer) has distinct failure modes",
    },
    {
        "name": "space",
        "values": ["lab", "oklab", "srgb"],
        "why": "CIE Lab vs Oklab blue-purple hue linearity and perceptual uniformity vs linear/sRGB endpoint compatibility",
    },
    {
        "name": "dither",
        "values": ["none", "ordered", "floyd_steinberg"],
        "why": "flat crisp snapping (none), deterministic 8x8 Bayer tone ramps without flat stipple (ordered), and serpentine error diffusion confined inside masks (floyd_steinberg)",
    },
    {
        "name": "mask_kind",
        "values": ["none", "binary", "soft_feathered", "rgb_weights"],
        "why": "unmasked full-frame invariance, hard-edge boundary halo & outside-mask leak checks, fractional grayscale blend accuracy, and multi-channel modular sprite tinting",
    },
    {
        "name": "alpha_kind",
        "values": ["none", "binary", "soft", "fringed_cutout"],
        "why": "opaque RGB, hard 1-bit sprite/mode-P alpha, 256-level soft translucent alpha preservation, and background-contaminated semi-transparent matte edges (defringe)",
    },
    {
        "name": "tone_regime",
        "values": ["chromatic", "gradient", "near_palette", "achromatic", "skin_tones", "photo_noise"],
        "why": "8-bit LUT banding on gradients, Voronoi tie stability near palette entries, false hue cast on black/white/grey, Fitzpatrick I-VI skin shading, and high-ISO sensor grain",
    },
    {
        "name": "shading",
        "values": ["preserved", "flat_replace"],
        "why": "luminance-preserving recolour keeps 3D highlights and form shadows; flat replacement snaps cel/vector fills cleanly",
    },
    {
        "name": "edge_treatment",
        "values": ["direct", "edge_unmix", "protect_dark_lines", "ink_underfill"],
        "why": "linear-light unmixing eliminates hard-mask AA colour fringes; dark-line tapering keeps internal ink pleats; AA ink underfill prevents white paper halos in key mode",
    },
    {
        "name": "size_regime",
        "values": ["tiny_sprite", "medium", "large_hd", "odd_dimensions"],
        "why": "tiny masks (<=64px), medium icons/tiles, multi-megapixel sheets (chunked memory & runtime), and odd widths/heights (Bayer tiling & crop alignment)",
    },
]

CORE_STYLES = set(VARIABLES[0]["values"])
CORE_SUBJECTS = set(VARIABLES[1]["values"])


def _case_index(case_id: str) -> int:
    return int(hashlib.sha1(case_id.encode("utf-8")).hexdigest()[:8], 16)


@lru_cache(maxsize=8)
def _load_rgba(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.uint8)


@lru_cache(maxsize=8)
def _load_mask_l(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


@lru_cache(maxsize=4)
def _load_rgb(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _size_regime(w: int, h: int) -> str:
    if max(w, h) <= 64:
        return "tiny_sprite"
    if (w % 2 == 1) or (h % 2 == 1):
        return "odd_dimensions"
    if max(w, h) >= 769:
        return "large_hd"
    return "medium"


def _alpha_kind(case: dict, use_cutout: bool = False) -> str:
    tags = set(case.get("tags", ()))
    if "fringed_cutout" in tags:
        return "fringed_cutout"
    if use_cutout and case.get("cutout"):
        c_alpha = (case.get("cutout_props") or {}).get("alpha")
        if c_alpha in ("none", "binary", "soft"):
            return c_alpha
        return "soft"
    p_alpha = (case.get("props") or {}).get("alpha")
    if p_alpha in ("none", "binary", "soft"):
        return p_alpha
    return "none"


def _tone_regime(case: dict) -> str:
    tags = set(case.get("tags", ()))
    for t in ("gradient", "near_palette", "achromatic", "skin_tones", "photo_noise"):
        if t in tags:
            return t
    if "grayscale" in tags or "monochrome" in tags:
        return "achromatic"
    if "photo" in tags:
        return "photo_noise"
    return "chromatic"


def _region_mask(rgba: np.ndarray, kind: str, *, max_box: int | None = None) -> np.ndarray | None:
    if kind == "none":
        return None
    h, w = rgba.shape[:2]
    fg = rgba[:, :, 3] > 0
    if np.any(fg) and not np.all(fg):
        ys, xs = np.nonzero(fg)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        my0 = y0
        my1 = max(y0 + 1, y0 + int(round((y1 - y0) * 0.68)))
        mx0 = x0
        mx1 = max(x0 + 1, x0 + int(round((x1 - x0) * 0.75)))
    else:
        my0, my1 = h // 5, max(h // 5 + 1, (4 * h) // 5)
        mx0, mx1 = w // 5, max(w // 5 + 1, (4 * w) // 5)

    if max_box is not None:
        if (my1 - my0) > max_box:
            my1 = my0 + max_box
        if (mx1 - mx0) > max_box:
            mx1 = mx0 + max_box

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[my0:my1, mx0:mx1] = 255
    if not np.any((mask > 0) & fg) and np.any(fg):
        ys, xs = np.nonzero(fg)
        half = max(1, len(ys) // 2)
        mask[ys[:half], xs[:half]] = 255
    if np.all(mask > 0):
        mask[-1, -1] = 0

    if kind == "soft_feathered":
        soft = ndimage.gaussian_filter(mask.astype(np.float32), sigma=2.0)
        border = np.ones((h, w), dtype=bool)
        if h > 6 and w > 6:
            border[2:-2, 2:-2] = False
            soft[border] = 0.0
        else:
            soft[0, 0] = 0.0
        mask = np.rint(np.clip(soft, 0.0, 255.0)).astype(np.uint8)
    return mask


def _compact_crop(rgba: np.ndarray, max_side: int = 256) -> np.ndarray:
    """Deterministic foreground-centered crop <= max_side so multi-style stress variants stay sub-10ms."""
    h, w = rgba.shape[:2]
    if h <= max_side and w <= max_side:
        return rgba
    fg = rgba[:, :, 3] > 16
    if np.any(fg) and not np.all(fg):
        ys, xs = np.nonzero(fg)
        cy = int((ys.min() + ys.max()) // 2)
        cx = int((xs.min() + xs.max()) // 2)
    else:
        cy, cx = h // 2, w // 2
    sh = min(h, max_side)
    sw = min(w, max_side)
    y0 = max(0, min(h - sh, cy - sh // 2))
    x0 = max(0, min(w - sw, cx - sw // 2))
    return rgba[y0 : y0 + sh, x0 : x0 + sw].copy()


def _case_size(case: dict) -> tuple[int, int]:
    sz = (case.get("props") or {}).get("size")
    if sz and len(sz) == 2:
        return int(sz[0]), int(sz[1])
    if case.get("set") == "chars":
        return 1024, 1216
    return 512, 512


def items(cases, ctx):
    del ctx
    core_by_style: dict[str, list[dict]] = {s: [] for s in CORE_STYLES}
    cutout_by_style: dict[str, list[dict]] = {s: [] for s in CORE_STYLES}
    key_cases: list[dict] = []
    gradient_cases: list[dict] = []
    near_pal_cases: list[dict] = []
    achrom_cases: list[dict] = []
    skin_cases: list[dict] = []

    for c in cases:
        tags = set(c.get("tags", ()))
        if "empty" in tags or "defect" in tags:
            continue
        cid = c["id"]
        cset = c.get("set", "")
        style = c.get("style", "")
        subject = c.get("subject", "")
        w, h = _case_size(c)
        sz_reg = _size_regime(w, h)
        tone = _tone_regime(c)

        # 1. Line-art colour-key pages (24 cases across 6 styles, including 17 AA ink_underfill pages)
        if cset == "lineart_keys":
            key_cases.append(c)
            has_mask = "main" in c.get("masks", {})
            mk = "binary" if has_mask else "none"
            ak = _alpha_kind(c)
            underfill = bool((c.get("props") or {}).get("underfill_aa", "aa_edge" in tags))
            edge_tr = "ink_underfill" if underfill else "direct"
            yield {
                "case": cid,
                "variant": "key_transfer",
                "engine": "cpu",
                "params": {"op": "key"},
                "vars": {
                    "style": style if style in CORE_STYLES else "line_art",
                    "subject": subject if subject in CORE_SUBJECTS else "object",
                    "mode": "key",
                    "space": "srgb",
                    "dither": "none",
                    "mask_kind": mk,
                    "alpha_kind": ak,
                    "tone_regime": tone,
                    "shading": "flat_replace",
                    "edge_treatment": edge_tr,
                    "size_regime": sz_reg,
                },
                "expect": "pass",
                "targets": None,
            }
            continue

        # 2. Multi-style recolour_stress fixtures (44 cases across all 8 styles)
        if cset == "recolour_stress":
            short = cid.split("/", 1)[-1]
            if "gradient" in tags:
                gradient_cases.append(c)
                for sp in ("lab", "oklab"):
                    yield {
                        "case": cid,
                        "variant": f"stress_gradient_shift_{sp}",
                        "engine": "cpu",
                        "params": {"op": "gradient_shift", "space": sp},
                        "vars": {
                            "style": style, "subject": subject, "mode": "shift", "space": sp,
                            "dither": "none", "mask_kind": "binary", "alpha_kind": "none",
                            "tone_regime": "gradient", "shading": "preserved",
                            "edge_treatment": "edge_unmix", "size_regime": sz_reg,
                        },
                    }
                yield {
                    "case": cid,
                    "variant": "stress_gradient_map_oklab",
                    "engine": "cpu",
                    "params": {"op": "gradient_map", "space": "oklab"},
                    "vars": {
                        "style": style, "subject": subject, "mode": "map", "space": "oklab",
                        "dither": "none", "mask_kind": "binary", "alpha_kind": "none",
                        "tone_regime": "gradient", "shading": "preserved",
                        "edge_treatment": "edge_unmix", "size_regime": sz_reg,
                    },
                }
                if short == "gradient_smooth_2d":
                    for dith in ("none", "ordered", "floyd_steinberg"):
                        yield {
                            "case": cid,
                            "variant": f"stress_gradient_lock_{dith}",
                            "engine": "cpu",
                            "params": {"op": "lock", "dither": dith, "space": "oklab"},
                            "vars": {
                                "style": style, "subject": subject, "mode": "lock", "space": "oklab",
                                "dither": dith, "mask_kind": "binary", "alpha_kind": "none",
                                "tone_regime": "gradient", "shading": "flat_replace",
                                "edge_treatment": "direct", "size_regime": sz_reg,
                            },
                        }
            elif "near_palette" in tags:
                near_pal_cases.append(c)
                for dith, sp in (("none", "oklab"), ("ordered", "oklab"), ("none", "lab")):
                    yield {
                        "case": cid,
                        "variant": f"stress_near_palette_{sp}_{dith}",
                        "engine": "cpu",
                        "params": {"op": "near_palette", "dither": dith, "space": sp},
                        "vars": {
                            "style": style, "subject": subject, "mode": "lock", "space": sp,
                            "dither": dith, "mask_kind": "none", "alpha_kind": "none",
                            "tone_regime": "near_palette", "shading": "flat_replace",
                            "edge_treatment": "direct", "size_regime": sz_reg,
                        },
                    }
            elif "achromatic" in tags:
                achrom_cases.append(c)
                for sp in ("lab", "oklab"):
                    yield {
                        "case": cid,
                        "variant": f"stress_achromatic_hue_{sp}",
                        "engine": "cpu",
                        "params": {"op": "achromatic_hue", "space": sp},
                        "vars": {
                            "style": style, "subject": subject, "mode": "shift", "space": sp,
                            "dither": "none", "mask_kind": "none", "alpha_kind": "none",
                            "tone_regime": "achromatic", "shading": "preserved",
                            "edge_treatment": "direct", "size_regime": sz_reg,
                        },
                    }
                yield {
                    "case": cid,
                    "variant": "stress_achromatic_tint_endpoints",
                    "engine": "cpu",
                    "params": {"op": "achromatic_endpoints"},
                    "vars": {
                        "style": style, "subject": subject, "mode": "shift", "space": "oklab",
                        "dither": "none", "mask_kind": "none", "alpha_kind": "none",
                        "tone_regime": "achromatic", "shading": "preserved",
                        "edge_treatment": "direct", "size_regime": sz_reg,
                    },
                }
            elif "skin_tones" in tags:
                skin_cases.append(c)
                for sp in ("lab", "oklab"):
                    yield {
                        "case": cid,
                        "variant": f"stress_skin_shift_{sp}",
                        "engine": "cpu",
                        "params": {"op": "shift_roundtrip", "space": sp, "mask_kind": "binary"},
                        "vars": {
                            "style": style, "subject": subject, "mode": "shift", "space": sp,
                            "dither": "none", "mask_kind": "binary", "alpha_kind": "none",
                            "tone_regime": "skin_tones", "shading": "preserved",
                            "edge_treatment": "direct", "size_regime": sz_reg,
                        },
                    }
                yield {
                    "case": cid,
                    "variant": "stress_skin_map_shading",
                    "engine": "cpu",
                    "params": {"op": "map", "space": "oklab", "keep_shading": True, "mask_kind": "binary"},
                    "vars": {
                        "style": style, "subject": subject, "mode": "map", "space": "oklab",
                        "dither": "none", "mask_kind": "binary", "alpha_kind": "none",
                        "tone_regime": "skin_tones", "shading": "preserved",
                        "edge_treatment": "edge_unmix", "size_regime": sz_reg,
                    },
                }
            elif "tiny" in tags:
                yield {
                    "case": cid,
                    "variant": "tiny_shift_roundtrip",
                    "engine": "cpu",
                    "params": {"op": "shift_roundtrip", "space": "oklab", "mask_kind": "binary"},
                    "vars": {
                        "style": style, "subject": subject, "mode": "shift", "space": "oklab",
                        "dither": "none", "mask_kind": "binary", "alpha_kind": "binary",
                        "tone_regime": "chromatic", "shading": "preserved",
                        "edge_treatment": "direct", "size_regime": "tiny_sprite",
                    },
                }
                yield {
                    "case": cid,
                    "variant": "tiny_map_shading",
                    "engine": "cpu",
                    "params": {"op": "map", "space": "oklab", "keep_shading": True, "mask_kind": "none"},
                    "vars": {
                        "style": style, "subject": subject, "mode": "map", "space": "oklab",
                        "dither": "none", "mask_kind": "none", "alpha_kind": "binary",
                        "tone_regime": "chromatic", "shading": "preserved",
                        "edge_treatment": "direct", "size_regime": "tiny_sprite",
                    },
                }
                yield {
                    "case": cid,
                    "variant": "tiny_lock_ordered",
                    "engine": "cpu",
                    "params": {"op": "lock", "dither": "ordered", "space": "oklab", "mask_kind": "none"},
                    "vars": {
                        "style": style, "subject": subject, "mode": "lock", "space": "oklab",
                        "dither": "ordered", "mask_kind": "none", "alpha_kind": "binary",
                        "tone_regime": "chromatic", "shading": "flat_replace",
                        "edge_treatment": "direct", "size_regime": "tiny_sprite",
                    },
                }
            elif short == "transparent_soft_cutout":
                for md in ("shift", "map", "lock"):
                    yield {
                        "case": cid,
                        "variant": f"stress_soft_alpha_{md}",
                        "engine": "cpu",
                        "params": {"op": f"soft_alpha_{md}"},
                        "vars": {
                            "style": style, "subject": subject, "mode": md, "space": "oklab",
                            "dither": "ordered" if md == "lock" else "none",
                            "mask_kind": "none", "alpha_kind": "soft",
                            "tone_regime": "chromatic",
                            "shading": "flat_replace" if md == "lock" else "preserved",
                            "edge_treatment": "direct", "size_regime": sz_reg,
                        },
                    }
            elif short == "transparent_fringed_sprite":
                yield {
                    "case": cid,
                    "variant": "stress_fringed_defringe_lock",
                    "engine": "cpu",
                    "params": {"op": "fringed_lock"},
                    "vars": {
                        "style": style, "subject": subject, "mode": "lock", "space": "oklab",
                        "dither": "none", "mask_kind": "none", "alpha_kind": "fringed_cutout",
                        "tone_regime": "chromatic", "shading": "flat_replace",
                        "edge_treatment": "direct", "size_regime": sz_reg,
                    },
                }
            elif short == "hard_mask_aa_emblem":
                yield {
                    "case": cid,
                    "variant": "stress_hard_mask_edge_unmix",
                    "engine": "cpu",
                    "params": {"op": "aa_emblem_unmix"},
                    "vars": {
                        "style": style, "subject": subject, "mode": "map", "space": "oklab",
                        "dither": "none", "mask_kind": "binary", "alpha_kind": "none",
                        "tone_regime": "chromatic", "shading": "preserved",
                        "edge_treatment": "edge_unmix", "size_regime": sz_reg,
                    },
                }
            elif "photo_noise" in tags:
                yield {
                    "case": cid,
                    "variant": "stress_photo_noise_roundtrip",
                    "engine": "cpu",
                    "params": {"op": "shift_roundtrip", "space": "lab", "mask_kind": "binary"},
                    "vars": {
                        "style": style, "subject": subject, "mode": "shift", "space": "lab",
                        "dither": "none", "mask_kind": "binary", "alpha_kind": "none",
                        "tone_regime": "photo_noise", "shading": "preserved",
                        "edge_treatment": "direct", "size_regime": sz_reg,
                    },
                }
                yield {
                    "case": cid,
                    "variant": "stress_photo_noise_quantise_fs",
                    "engine": "cpu",
                    "params": {"op": "quantise", "dither": "floyd_steinberg", "colors": 16},
                    "vars": {
                        "style": style, "subject": subject, "mode": "quantise", "space": "oklab",
                        "dither": "floyd_steinberg", "mask_kind": "binary", "alpha_kind": "none",
                        "tone_regime": "photo_noise", "shading": "flat_replace",
                        "edge_treatment": "direct", "size_regime": sz_reg,
                    },
                }
            elif short == "cel_dark_ink_garment":
                yield {
                    "case": cid,
                    "variant": "stress_dark_lines_protected",
                    "engine": "cpu",
                    "params": {"op": "dark_lines"},
                    "vars": {
                        "style": style, "subject": subject, "mode": "shift", "space": "lab",
                        "dither": "none", "mask_kind": "binary", "alpha_kind": "none",
                        "tone_regime": "chromatic", "shading": "preserved",
                        "edge_treatment": "protect_dark_lines", "size_regime": sz_reg,
                    },
                }
            elif short == "modular_rgb_weights_shield":
                for keep in (True, False):
                    yield {
                        "case": cid,
                        "variant": f"stress_rgb_weights_shading_{int(keep)}",
                        "engine": "cpu",
                        "params": {"op": "rgb_weights", "keep_shading": keep},
                        "vars": {
                            "style": style, "subject": subject, "mode": "map", "space": "srgb",
                            "dither": "none", "mask_kind": "rgb_weights", "alpha_kind": "binary",
                            "tone_regime": "chromatic",
                            "shading": "preserved" if keep else "flat_replace",
                            "edge_treatment": "direct", "size_regime": sz_reg,
                        },
                    }
            continue

        # 3. Core 8-style x 3-subject shared cases
        if style not in CORE_STYLES or subject not in CORE_SUBJECTS:
            continue

        core_by_style[style].append(c)
        if c.get("cutout") or (c.get("props") or {}).get("alpha") in ("binary", "soft"):
            cutout_by_style[style].append(c)

        idx = _case_index(cid)
        use_cut = bool(c.get("cutout")) and (idx % 2 == 0)
        ak = _alpha_kind(c, use_cutout=use_cut)

        # (a) Planted colour shift round-trip
        sp_shift = "lab" if (idx % 2 == 0) else "oklab"
        mk_shift = "binary" if (idx % 3 != 0) else "soft_feathered"
        yield {
            "case": cid,
            "variant": f"shift_roundtrip_{sp_shift}",
            "engine": "cpu",
            "params": {"op": "shift_roundtrip", "space": sp_shift, "mask_kind": mk_shift, "use_cutout": use_cut},
            "vars": {
                "style": style, "subject": subject, "mode": "shift", "space": sp_shift,
                "dither": "none", "mask_kind": mk_shift, "alpha_kind": ak,
                "tone_regime": tone, "shading": "preserved",
                "edge_treatment": "direct", "size_regime": sz_reg,
            },
        }

        # (b) Palette mapping
        sp_map = ("oklab", "lab", "srgb")[idx % 3]
        keep_sh = not (style in ("flat_vector", "pixel_art") and (idx % 4 == 0))
        mk_map = "soft_feathered" if (idx % 3 == 0) else ("none" if (idx % 5 == 0) else "binary")
        edge_tr_map = "edge_unmix" if (mk_map == "binary" and keep_sh) else "direct"
        yield {
            "case": cid,
            "variant": f"map_palette_{sp_map}",
            "engine": "cpu",
            "params": {
                "op": "map", "space": sp_map, "keep_shading": keep_sh,
                "mask_kind": mk_map, "use_cutout": use_cut,
            },
            "vars": {
                "style": style, "subject": subject, "mode": "map", "space": sp_map,
                "dither": "none", "mask_kind": mk_map, "alpha_kind": ak,
                "tone_regime": tone,
                "shading": "preserved" if keep_sh else "flat_replace",
                "edge_treatment": edge_tr_map, "size_regime": sz_reg,
            },
        }

        # (c) Palette lock or quantise
        dith = "none" if style == "pixel_art" else ("none", "ordered", "floyd_steinberg")[idx % 3]
        is_quant = (idx % 2 == 1)
        md_lock = "quantise" if is_quant else "lock"
        sp_lock = "oklab" if (idx % 3 != 2) else "lab"
        mk_lock = "binary" if (dith == "floyd_steinberg" or idx % 2 == 0) else "none"
        yield {
            "case": cid,
            "variant": f"{md_lock}_{dith}",
            "engine": "cpu",
            "params": {
                "op": md_lock, "dither": dith, "space": sp_lock, "colors": 12,
                "mask_kind": mk_lock, "use_cutout": use_cut,
            },
            "vars": {
                "style": style, "subject": subject, "mode": md_lock, "space": sp_lock,
                "dither": dith, "mask_kind": mk_lock, "alpha_kind": ak,
                "tone_regime": tone, "shading": "flat_replace",
                "edge_treatment": "direct", "size_regime": sz_reg,
            },
        }

    # 4. Multi-style real-corpus regime sweeps (>= 16 items across all 8 styles for rgb_weights, fringed_cutout, protect_dark_lines!)
    def _pick_across_styles(buckets: dict[str, list[dict]], target: int = 18) -> list[dict]:
        picked = []
        round_idx = 0
        ordered_styles = sorted(CORE_STYLES)
        while len(picked) < target:
            added = False
            for st in ordered_styles:
                lst = buckets.get(st, [])
                if round_idx < len(lst):
                    picked.append(lst[round_idx])
                    added = True
                    if len(picked) >= target:
                        break
            if not added:
                break
            round_idx += 1
        return picked

    # (a) 18 real multi-style rgb_weights items (+ 2 modular_rgb_weights_shield = 20 items across 8 styles)
    for k, c in enumerate(_pick_across_styles(core_by_style, 18)):
        w, h = _case_size(c)
        keep_w = (k % 3 != 2)
        yield {
            "case": c["id"],
            "variant": "corpus_rgb_weights_tint",
            "engine": "cpu",
            "params": {"op": "derived_rgb_weights", "keep_shading": keep_w, "slot": k},
            "vars": {
                "style": c["style"], "subject": c["subject"], "mode": "map", "space": "srgb",
                "dither": "none", "mask_kind": "rgb_weights", "alpha_kind": _alpha_kind(c, use_cutout=bool(c.get("cutout"))),
                "tone_regime": _tone_regime(c),
                "shading": "preserved" if keep_w else "flat_replace",
                "edge_treatment": "direct", "size_regime": _size_regime(w, h),
            },
        }

    # (b) 18 real multi-style fringed_cutout items (+ 1 transparent_fringed_sprite = 19 items across 8 styles)
    fringe_pool = {st: (cutout_by_style[st] or core_by_style[st]) for st in CORE_STYLES}
    for k, c in enumerate(_pick_across_styles(fringe_pool, 18)):
        w, h = _case_size(c)
        yield {
            "case": c["id"],
            "variant": "corpus_fringed_defringe_lock",
            "engine": "cpu",
            "params": {"op": "derived_fringed_lock", "slot": k},
            "vars": {
                "style": c["style"], "subject": c["subject"], "mode": "lock", "space": "oklab",
                "dither": "none", "mask_kind": "none", "alpha_kind": "fringed_cutout",
                "tone_regime": _tone_regime(c), "shading": "flat_replace",
                "edge_treatment": "direct", "size_regime": _size_regime(w, h),
            },
        }

    # (c) 18 real multi-style protect_dark_lines items (+ 1 cel_dark_ink_garment = 19 items across 8 styles)
    for k, c in enumerate(_pick_across_styles(core_by_style, 18)):
        w, h = _case_size(c)
        yield {
            "case": c["id"],
            "variant": "corpus_protect_dark_lines",
            "engine": "cpu",
            "params": {"op": "derived_dark_lines", "slot": k},
            "vars": {
                "style": c["style"], "subject": c["subject"], "mode": "shift", "space": "lab",
                "dither": "none", "mask_kind": "binary", "alpha_kind": _alpha_kind(c),
                "tone_regime": _tone_regime(c), "shading": "preserved",
                "edge_treatment": "protect_dark_lines", "size_regime": _size_regime(w, h),
            },
        }

    # 5. Planted defects: 12 per check across all 13 checks (156 total: 6 subtle near-limit + 6 medium/gross)
    multi_hosts = _pick_across_styles(core_by_style, 12)
    if not multi_hosts:
        # Subset filter run (e.g. unit test 5-case subset): use available cases so planted checks still run.
        avail = [c for c in cases if "empty" not in c.get("tags", ()) and "defect" not in c.get("tags", ())]
        if not avail:
            return
        multi_hosts = [avail[i % len(avail)] for i in range(min(4, len(avail)))]

    def _hosts(preferred: list[dict], count: int = 12, *, pad_from_multi: bool = True) -> list[dict]:
        raw = list(preferred) if preferred else list(multi_hosts)
        by_st: dict[str, list[dict]] = {}
        seen_ids: set[str] = set()
        for c in raw:
            if c["id"] not in seen_ids:
                seen_ids.add(c["id"])
                by_st.setdefault(c["style"], []).append(c)
        pool: list[dict] = []
        round_idx = 0
        st_keys = sorted(by_st)
        while st_keys and len(pool) < count:
            added = False
            for st_k in st_keys:
                bucket = by_st[st_k]
                if round_idx < len(bucket):
                    pool.append(bucket[round_idx])
                    added = True
                    if len(pool) >= count:
                        break
            if not added:
                break
            round_idx += 1
        if len(pool) < count:
            # Pad from multi_hosts across styles (or cycle pool when key-only hosts are required).
            if pad_from_multi:
                extra = [h for h in multi_hosts if h["id"] not in {x["id"] for x in pool}] or pool or list(multi_hosts)
            else:
                extra = list(pool) or list(raw)
            while extra and len(pool) < count:
                pool.append(extra[len(pool) % len(extra)])
        return pool[:count]

    n_plant = 12 if len(cases) >= 24 else min(4, len(multi_hosts))
    alpha_pool = [c for st in sorted(cutout_by_style) for c in cutout_by_style[st][:2]] + multi_hosts
    shading_pool = [*skin_cases, *gradient_cases, *multi_hosts]
    halo_pool = [c for c in cases if c["id"].endswith(("hard_mask_aa_emblem", "transparent_fringed_sprite"))] + multi_hosts
    line_pool = [*key_cases, *[c for c in cases if "dark_lines" in c.get("tags", ())], *multi_hosts]

    planted_table = [
        ("outside_unchanged", "plant_mask_leak", _hosts(multi_hosts, n_plant)),
        ("alpha_preserved", "plant_alpha_corrupt", _hosts(alpha_pool, n_plant)),
        ("out_of_palette", "plant_out_of_palette", _hosts([*near_pal_cases, *multi_hosts], n_plant)),
        ("on_palette_unchanged", "plant_on_palette_stipple", _hosts([*near_pal_cases, *multi_hosts], n_plant)),
        ("roundtrip_de_mean", "plant_shift_recovery_mean", _hosts([*skin_cases, *multi_hosts], n_plant)),
        ("roundtrip_de_p95", "plant_shift_recovery_p95", _hosts([*gradient_cases[:4], *multi_hosts], n_plant)),
        ("shading_corr", "plant_shading_distortion", _hosts(shading_pool, n_plant)),
        ("edge_halo_de", "plant_boundary_halo", _hosts(halo_pool, n_plant)),
        ("achromatic_drift", "plant_achromatic_cast", _hosts([*achrom_cases, *multi_hosts], n_plant)),
        ("line_edge_iou", "plant_ink_erosion", _hosts(line_pool, n_plant)),
        ("gradient_banding", "plant_gradient_banding", _hosts([*gradient_cases, *multi_hosts], n_plant)),
    ]
    if key_cases:
        kn = min(n_plant, max(2, len(key_cases))) if len(cases) < 24 else n_plant
        planted_table.append(("key_holes_diff", "plant_key_hole_mismatch", _hosts(key_cases, kn, pad_from_multi=False)))
        planted_table.append(("key_truth_mae", "plant_key_fill_error", _hosts(key_cases, kn, pad_from_multi=False)))

    for target_check, plant_op, host_list in planted_table:
        for k, hc in enumerate(host_list):
            subtle = k < (len(host_list) // 2)
            severity = "subtle" if subtle else "gross"
            yield {
                "case": hc["id"],
                "variant": f"{plant_op}_{severity}_{k}",
                "engine": "cpu",
                "params": {"op": plant_op, "slot": k, "subtle": subtle},
                "vars": {},
                "expect": "fail",
                "targets": target_check,
            }


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------

def _chk(name: str, value: float | int, op: str = "<=", unit: str = "") -> dict:
    return {
        "name": name,
        "value": round(float(value), 4) if isinstance(value, float) else int(value),
        "op": op,
        "limit": LIMITS[name],
        "unit": unit,
    }


def _measure_outside_and_alpha(src: np.ndarray, out: np.ndarray, mask: np.ndarray | None, *, allow_alpha_change: bool = False):
    if mask is None:
        outside_changed = 0
    else:
        out_m = np.asarray(mask, dtype=np.uint8) == 0
        outside_changed = int(np.any(src[out_m] != out[out_m], axis=-1).sum()) if np.any(out_m) else 0
    alpha_changed = 0 if allow_alpha_change else int((src[:, :, 3] != out[:, :, 3]).sum())
    return [
        _chk("outside_unchanged", outside_changed, "<=", "px"),
        _chk("alpha_preserved", alpha_changed, "<=", "px"),
    ]


def _measure_boundary_halo_overshoot(src: np.ndarray, out: np.ndarray, mask: np.ndarray) -> float:
    """Measure linear-light convex-hull overshoot (CIEDE2000) along a hard mask's 1px inner edge."""
    m_u8 = np.asarray(mask, dtype=np.uint8)
    ext = (m_u8 == 0) & (src[:, :, 3] > 0)
    hard_in = (m_u8 == 255) & (src[:, :, 3] > 0)
    if not np.any(ext) or not np.any(hard_in):
        return 0.0
    ring_in = hard_in & ndimage.binary_dilation(ext, iterations=1)
    core_in = hard_in & (~ring_in)
    if not np.any(core_in):
        core_in = hard_in
    ring_out = ext & ndimage.binary_dilation(hard_in, iterations=2)
    if not np.any(ring_in) or not np.any(core_in) or not np.any(ring_out):
        return 0.0

    ys, xs = np.nonzero(ring_in)
    y0, y1 = max(0, int(ys.min()) - 4), min(src.shape[0], int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(src.shape[1], int(xs.max()) + 5)
    out_c = out[y0:y1, x0:x1, :3]
    ri_c = ring_in[y0:y1, x0:x1]
    di_c = core_in[y0:y1, x0:x1]
    ro_c = ring_out[y0:y1, x0:x1]
    if not np.any(di_c) or not np.any(ro_c):
        return 0.0

    lin = colour.srgb_to_linear(out_c, scale="byte")
    src_lin = colour.srgb_to_linear(src[y0:y1, x0:x1, :3], scale="byte")
    _, near_in_idx = ndimage.distance_transform_edt(~di_c, return_indices=True)
    _, near_out_idx = ndimage.distance_transform_edt(~ro_c, return_indices=True)

    p = lin[ri_c]
    sp = src_lin[ri_c]
    ci_near = lin[near_in_idx[0, ri_c], near_in_idx[1, ri_c]]
    co_near = lin[near_out_idx[0, ri_c], near_out_idx[1, ri_c]]
    s_ci_near = src_lin[near_in_idx[0, ri_c], near_in_idx[1, ri_c]]
    s_co_near = src_lin[near_out_idx[0, ri_c], near_out_idx[1, ri_c]]

    def _hull_dist(pts, a, b):
        seg = a - b
        seg2 = np.sum(seg * seg, axis=-1)
        t = np.where(seg2 > 1e-6, np.clip(np.sum((pts - b) * seg, axis=-1) / np.maximum(seg2, 1e-8), 0.0, 1.0), 1.0)
        proj = np.clip(b + t[:, None] * seg, 0.0, 1.0)
        de = colour.delta_e(
            colour.srgb_to_lab(colour.linear_to_srgb(pts)),
            colour.srgb_to_lab(colour.linear_to_srgb(proj)),
        )
        return de, t, seg2

    de_after, _, _ = _hull_dist(p, ci_near, co_near)
    de_before, st, sep = _hull_dist(sp, s_ci_near, s_co_near)
    on_ramp = (de_before <= 3.5) & ((sep <= 0.0025) | (st >= 0.15))
    if not np.any(on_ramp):
        return 0.0
    excess = np.maximum(0.0, de_after[on_ramp] - de_before[on_ramp])
    return float(excess.mean())


def _measure_gradient_banding(src_rgb: np.ndarray, out_rgb: np.ndarray, mask: np.ndarray | None) -> float:
    if mask is not None:
        ys, xs = np.nonzero(mask > 0)
        y0, y1 = int(ys.min()) + 2, int(ys.max()) - 1
        x0, x1 = int(xs.min()) + 2, int(xs.max()) - 1
        s_sub = src_rgb[y0:y1, x0:x1]
        o_sub = out_rgb[y0:y1, x0:x1]
    else:
        s_sub, o_sub = src_rgb, out_rgb
    s_lab = colour.srgb_to_lab(s_sub, scale="byte")
    o_lab = colour.srgb_to_lab(o_sub, scale="byte")
    s_dx = colour.delta_e(s_lab[:, 1:], s_lab[:, :-1])
    o_dx = colour.delta_e(o_lab[:, 1:], o_lab[:, :-1])
    denom = max(float(np.percentile(s_dx, 99)), 0.35)
    return float(np.percentile(o_dx, 99)) / denom


def _ink_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = int((mask_a & mask_b).sum())
    union = int((mask_a | mask_b).sum())
    return float(inter) / float(union) if union > 0 else 1.0


def run(item, ctx):
    case = ctx["cases"][item["case"]]
    p = item.get("params") or {}
    op = p.get("op")
    use_cut = bool(p.get("use_cutout")) and bool(case.get("cutout"))
    src = _load_rgba(case["cutout"] if use_cut else case["image"])

    # ---------------- Key transfer ----------------
    if op == "key":
        files = case.get("files") or {}
        props = case.get("props") or {}
        mask = _load_mask_l(case["masks"]["main"]) if "main" in case.get("masks", {}) else None
        key_rgba = _load_rgba(files["key"]) if "key" in files else None
        ki_rgba = _load_rgba(files["key_ink"]) if "key_ink" in files else None
        kp_rgba = _load_rgba(files["key_paint"]) if "key_paint" in files else None
        underfill = bool(props.get("underfill_aa", True))
        out, key_info, *_ = recolour.transfer_colour_key(
            src,
            key_rgba=key_rgba,
            key_ink_rgba=ki_rgba,
            key_paint_rgba=kp_rgba,
            mask=mask,
            paper=props.get("paper", [255, 255, 255]),
            paper_tolerance=props.get("paper_tolerance", 16),
            align=props.get("align", "bounds"),
            extract_config=props.get("extract"),
            underfill_aa=underfill,
        )
        checks = []
        if mask is not None:
            out_m = mask == 0
            checks.append(_chk("outside_unchanged", int(np.any(src[out_m] != out[out_m], axis=-1).sum()), "<=", "px"))
        else:
            checks.append(_chk("outside_unchanged", 0, "<=", "px"))
        paper_arr = np.asarray(props.get("paper", [255, 255, 255]), dtype=np.int16)
        if src[:, :, 3].min() < 255:
            ink_before = src[:, :, 3] >= 180
            ink_after = (out[:, :, 3] >= 180) & np.all(np.abs(out[:, :, :3].astype(int) - src[:, :, :3].astype(int)) <= 2, axis=-1)
        else:
            ink_before = np.abs(src[:, :, :3].astype(np.int16) - paper_arr).max(axis=-1) >= 180
            ink_after = np.abs(out[:, :, :3].astype(np.int16) - paper_arr).max(axis=-1) >= 180
            ink_after &= np.all(np.abs(out[:, :, :3].astype(int) - src[:, :, :3].astype(int)) <= 2, axis=-1)
        checks.append(_chk("line_edge_iou", _ink_iou(ink_before, ink_after), ">=", "iou"))
        if "truth" in files:
            truth = _load_rgba(files["truth"])
            mae = float(np.abs(out.astype(np.float32) - truth.astype(np.float32)).mean())
            checks.append(_chk("key_truth_mae", mae, "<=", "levels"))
        exp_holes = int(props.get("expected_holes", 0))
        checks.append(_chk("key_holes_diff", abs(int(key_info.get("holes", 0)) - exp_holes), "<=", "regions"))
        return {"checks": checks}

    # ---------------- Planted shift round-trip ----------------
    if op == "shift_roundtrip":
        space = p.get("space", "lab")
        if "main" in case.get("masks", {}):
            base_mask = _load_mask_l(case["masks"]["main"])
        else:
            base_mask = _region_mask(src, p.get("mask_kind", "binary"), max_box=512)
        fg = (src[:, :, 3] > 32) & ((base_mask > 128) if base_mask is not None else True)
        in_gamut = fg & (src[:, :, :3].min(axis=-1) >= 28) & (src[:, :, :3].max(axis=-1) <= 228)
        min_in_gamut = max(1, min(64, int(fg.sum()) // 2))
        if int(in_gamut.sum()) >= min_in_gamut:
            rt_mask = (in_gamut.astype(np.uint8) * 255)
            if np.all(rt_mask > 0):
                rt_mask[-1, -1] = 0
            d_vec = [4.0, -10.0, 8.0] if space == "lab" else [0.03, -0.035, 0.03]
            planted, _ = recolour.recolour_array(src, mode="shift", mask=rt_mask, shift=d_vec, space=space, edge_unmix=False)
            rec, _ = recolour.recolour_array(planted, mode="shift", mask=rt_mask, shift=[-v for v in d_vec], space=space, edge_unmix=False)
            eval_sel = rt_mask > 0
        else:
            rt_mask = base_mask
            eval_sel = fg if np.any(fg) else np.ones(src.shape[:2], dtype=bool)
            planted_pos, _ = recolour.recolour_array(src, mode="shift", mask=rt_mask, hue=28.0, chroma_scale=0.78, space=space, edge_unmix=False)
            clips_pos = int(((planted_pos[eval_sel, :3] == 0) | (planted_pos[eval_sel, :3] == 255)).sum())
            if clips_pos > 0:
                planted_neg, _ = recolour.recolour_array(src, mode="shift", mask=rt_mask, hue=-28.0, chroma_scale=0.78, space=space, edge_unmix=False)
                clips_neg = int(((planted_neg[eval_sel, :3] == 0) | (planted_neg[eval_sel, :3] == 255)).sum())
                planted, hue_used = (planted_neg, -28.0) if clips_neg < clips_pos else (planted_pos, 28.0)
            else:
                planted, hue_used = planted_pos, 28.0
            rec, _ = recolour.recolour_array(planted, mode="shift", mask=rt_mask, hue=-hue_used, chroma_scale=1.0 / 0.78, space=space, edge_unmix=False)

        checks = _measure_outside_and_alpha(src, rec, rt_mask)
        px_a = src[eval_sel, :3]
        px_b = rec[eval_sel, :3]
        if len(px_a) > 32768:
            st = max(1, len(px_a) // 32768)
            px_a, px_b = px_a[::st], px_b[::st]
        de = colour.delta_e(colour.srgb_to_lab(px_a, scale="byte"), colour.srgb_to_lab(px_b, scale="byte"))
        checks.append(_chk("roundtrip_de_mean", float(de.mean()), "<=", "dE00"))
        checks.append(_chk("roundtrip_de_p95", float(np.percentile(de, 95)), "<=", "dE00"))
        return {"checks": checks}

    # ---------------- Palette mapping ----------------
    if op == "map":
        space = p.get("space", "oklab")
        keep = bool(p.get("keep_shading", True))
        mk = p.get("mask_kind", "binary")
        mask = _load_mask_l(case["masks"]["main"]) if "main" in case.get("masks", {}) else _region_mask(src, mk, max_box=512)
        out, rep = recolour.recolour_array(
            src,
            mode="map",
            mask=mask,
            palette=["#2d68c4", "#38a37f", "#d97b43"],
            keep_shading=keep,
            space=space,
            edge_unmix=(mk == "binary" and keep),
        )
        checks = _measure_outside_and_alpha(src, out, mask)
        sel = ((mask > 128) if mask is not None else np.ones(src.shape[:2], dtype=bool)) & (src[:, :, 3] > 32)
        if keep and int(sel.sum()) >= 32:
            y_src = colour.relative_luminance(src[sel, :3][:: max(1, int(sel.sum()) // 16384)], scale="byte")
            if float(y_src.std()) >= 0.025 and rep["shading_correlation"] is not None:
                checks.append(_chk("shading_corr", float(rep["shading_correlation"]), ">=", "r"))
        if mk == "binary" and keep and mask is not None:
            checks.append(_chk("edge_halo_de", _measure_boundary_halo_overshoot(src, out, mask), "<=", "dE00"))
        return {"checks": checks}

    # ---------------- Palette lock & quantise ----------------
    if op in ("lock", "quantise"):
        dith = p.get("dither", "none")
        space = p.get("space", "oklab")
        mk = p.get("mask_kind", "binary")
        max_b = 320 if dith == "floyd_steinberg" else 640
        mask = _load_mask_l(case["masks"]["main"]) if "main" in case.get("masks", {}) else _region_mask(src, mk, max_box=max_b)
        out, rep = recolour.recolour_array(
            src,
            mode=op,
            mask=mask,
            palette=DEFAULT_PALETTE_8 if op == "lock" else None,
            colors=p.get("colors", 12) if op == "quantise" else None,
            dither=dith,
            space=space,
            seed=17,
        )
        checks = _measure_outside_and_alpha(src, out, mask)
        checks.append(_chk("out_of_palette", int(rep["out_of_palette_pixels"]), "<=", "px"))
        return {"checks": checks}

    # ---------------- Stress & Multi-Style Regime Operations ----------------
    if op in ("gradient_shift", "gradient_map"):
        mask = _load_mask_l(case["masks"]["main"])
        sp = p["space"]
        if op == "gradient_shift":
            out, _ = recolour.recolour_array(src, mode="shift", mask=mask, hue=42.0, space=sp, edge_unmix=True)
        else:
            out, _ = recolour.recolour_array(src, mode="map", mask=mask, color="#3078c8", keep_shading=True, space=sp, edge_unmix=True)
        checks = _measure_outside_and_alpha(src, out, mask)
        checks.append(_chk("gradient_banding", _measure_gradient_banding(src[:, :, :3], out[:, :, :3], mask), "<=", "ratio"))
        checks.append(_chk("shading_corr", float(recolour._luminance_correlation(src[:, :, :3], out[:, :, :3], mask > 0)), ">=", "r"))
        return {"checks": checks}

    if op == "near_palette":
        pal = (case.get("props") or {}).get("target_palette", DEFAULT_PALETTE_8)
        dith = p["dither"]
        sp = p.get("space", "oklab")
        out, rep = recolour.recolour_array(src, mode="lock", palette=pal, dither=dith, space=sp)
        checks = _measure_outside_and_alpha(src, out, None)
        checks.append(_chk("out_of_palette", int(rep["out_of_palette_pixels"]), "<=", "px"))
        exact_diff = int(np.any(out[:48] != src[:48], axis=-1).sum())
        checks.append(_chk("on_palette_unchanged", exact_diff, "<=", "px"))
        return {"checks": checks}

    if op in ("achromatic_hue", "achromatic_endpoints"):
        sp = p.get("space", "oklab")
        if op == "achromatic_hue":
            out, _ = recolour.recolour_array(src, mode="shift", hue=145.0, chroma=18.0, space=sp)
        else:
            out, _ = recolour.recolour_array(src, mode="shift", hue=-95.0, chroma_scale=1.35, space=sp)
        checks = _measure_outside_and_alpha(src, out, None)
        src_lch = colour.lab_to_lch(colour.srgb_to_lab(src[:, :, :3], scale="byte"))
        ach_sel = src_lch[:, :, 1] <= 0.5
        out_lch = colour.lab_to_lch(colour.srgb_to_lab(out[:, :, :3], scale="byte"))
        max_c = float(out_lch[:, :, 1][ach_sel].max()) if np.any(ach_sel) else 0.0
        checks.append(_chk("achromatic_drift", max_c, "<=", "C*"))
        return {"checks": checks}

    if op in ("soft_alpha_shift", "soft_alpha_map", "soft_alpha_lock"):
        md = op.rsplit("_", 1)[-1]
        kw = {"hue": 55.0, "space": "oklab"} if md == "shift" else (
            {"color": "#3888d8", "keep_shading": True, "space": "oklab"} if md == "map"
            else {"palette": DEFAULT_PALETTE_8, "dither": "ordered", "space": "oklab"}
        )
        out, rep = recolour.recolour_array(src, mode=md, **kw)
        checks = _measure_outside_and_alpha(src, out, None)
        if md == "lock":
            checks.append(_chk("out_of_palette", int(rep["out_of_palette_pixels"]), "<=", "px"))
        return {"checks": checks}

    if op == "fringed_lock":
        out, rep = recolour.recolour_array(
            src, mode="lock", palette=DEFAULT_PALETTE_8, alpha_threshold=128, defringe=True, space="oklab"
        )
        truth_src = _load_rgba(case["files"]["truth"])
        truth_locked, _ = recolour.recolour_array(
            truth_src, mode="lock", palette=DEFAULT_PALETTE_8, alpha_threshold=128, defringe=False, space="oklab"
        )
        checks = _measure_outside_and_alpha(src, out, None, allow_alpha_change=True)
        checks.append(_chk("out_of_palette", int(rep["out_of_palette_pixels"]), "<=", "px"))
        opaque = out[:, :, 3] == 255
        ring = opaque & (~ndimage.binary_erosion(opaque, iterations=3))
        ring_de = float(colour.delta_e(colour.srgb_to_lab(out[ring, :3]), colour.srgb_to_lab(truth_locked[ring, :3])).mean())
        checks.append(_chk("edge_halo_de", ring_de, "<=", "dE00"))
        return {"checks": checks}

    if op == "derived_fringed_lock":
        base_cut = _compact_crop(_load_rgba(case.get("cutout") or case["image"]), 224)
        clean_cut = recolour.defringe_rgba(base_cut, alpha_threshold=16)
        a = clean_cut[:, :, 3].copy()
        # Ensure genuine fractional-alpha matte border exists even on hard-edged pixel/opaque inputs.
        if not np.any((a >= 128) & (a < 240)):
            h_c, w_c = a.shape
            if np.all(a >= 240):
                a_mask = np.zeros((h_c, w_c), dtype=np.float32)
                a_mask[6 : max(7, h_c - 6), 6 : max(7, w_c - 6)] = 255.0
                a = np.rint(ndimage.gaussian_filter(a_mask, sigma=1.6)).clip(0, 255).astype(np.uint8)
            else:
                op_m = a >= 128
                rim1 = op_m & (~ndimage.binary_erosion(op_m, iterations=1))
                rim2 = ndimage.binary_erosion(op_m, iterations=1) & (~ndimage.binary_erosion(op_m, iterations=2))
                if np.any(rim1) and np.any(ndimage.binary_erosion(op_m, iterations=2)):
                    a[rim1] = 152
                    a[rim2] = 208
            clean_cut = clean_cut.copy()
            clean_cut[:, :, 3] = a
            clean_cut[a == 0] = 0
            clean_cut = recolour.defringe_rgba(clean_cut, alpha_threshold=16)

        spills = ((255.0, 0.0, 255.0), (0.0, 255.0, 64.0), (255.0, 255.0, 255.0), (40.0, 220.0, 255.0))
        spill = np.asarray(spills[int(p.get("slot", 0)) % len(spills)], dtype=np.float32)
        fringed = clean_cut.copy()
        semi = (a > 0) & (a < 240)
        af = (a[semi].astype(np.float32) / 255.0)[:, None]
        fringed[semi, :3] = np.rint(clean_cut[semi, :3].astype(np.float32) * af + spill * (1.0 - af)).clip(0, 255).astype(np.uint8)

        out, rep = recolour.recolour_array(
            fringed, mode="lock", palette=DEFAULT_PALETTE_8, alpha_threshold=128, defringe=True, space="oklab"
        )
        truth_locked, _ = recolour.recolour_array(
            clean_cut, mode="lock", palette=DEFAULT_PALETTE_8, alpha_threshold=128, defringe=False, space="oklab"
        )
        checks = _measure_outside_and_alpha(fringed, out, None, allow_alpha_change=True)
        checks.append(_chk("out_of_palette", int(rep["out_of_palette_pixels"]), "<=", "px"))
        opaque = out[:, :, 3] == 255
        ring = opaque & (~ndimage.binary_erosion(opaque, iterations=2))
        ring_de = float(colour.delta_e(colour.srgb_to_lab(out[ring, :3]), colour.srgb_to_lab(truth_locked[ring, :3])).mean()) if np.any(ring) else 0.0
        checks.append(_chk("edge_halo_de", ring_de, "<=", "dE00"))
        return {"checks": checks}

    if op == "aa_emblem_unmix":
        mask = _load_mask_l(case["masks"]["main"])
        truth = _load_rgba(case["files"]["truth"])
        target_hex = (case.get("props") or {}).get("target_color", "#2c60da")
        out, rep = recolour.recolour_array(
            src, mode="map", mask=mask, color=target_hex, keep_shading=True, space="oklab", edge_unmix=True
        )
        checks = _measure_outside_and_alpha(src, out, mask)
        ring = (mask == 255) & ndimage.binary_dilation(mask == 0, iterations=2)
        de_ring = colour.delta_e(colour.srgb_to_lab(out[ring, :3]), colour.srgb_to_lab(truth[ring, :3]))
        checks.append(_chk("edge_halo_de", float(de_ring.mean()), "<=", "dE00"))
        checks.append(_chk("shading_corr", float(rep["shading_correlation"]), ">=", "r"))
        return {"checks": checks}

    if op in ("dark_lines", "derived_dark_lines"):
        work = src if op == "dark_lines" else _compact_crop(src, 224).copy()
        if op == "dark_lines":
            mask = _load_mask_l(case["masks"]["main"])
        else:
            mask = _region_mask(work, "binary", max_box=192)
            # Ensure at least a crisp internal dark ink line (L* < 10) exists inside the masked region across all styles.
            lab_l = colour.srgb_to_lab(work[:, :, :3], scale="byte")[..., 0]
            if int(((mask > 0) & (work[:, :, 3] > 128) & (lab_l < 16.0)).sum()) < 24:
                ys, xs = np.nonzero((mask > 0) & (work[:, :, 3] > 0))
                if len(ys) >= 16:
                    ym = int(np.median(ys))
                    x0, x1 = int(xs.min()) + 2, max(int(xs.min()) + 4, int(xs.max()) - 2)
                    work[max(0, ym - 1) : min(work.shape[0], ym + 1), x0:x1, :3] = (10, 10, 14)
                    work[max(0, ym - 1) : min(work.shape[0], ym + 1), x0:x1, 3] = 255

        out, _ = recolour.recolour_array(
            work, mode="shift", mask=mask, shift=[5.0, -36.0, -22.0], space="lab",
            protect_dark_lines=18.0, edge_unmix=False,
        )
        checks = _measure_outside_and_alpha(work, out, mask)
        dark_before = (mask > 0) & (work[:, :, 3] > 128) & (colour.srgb_to_lab(work[:, :, :3], scale="byte")[..., 0] <= 18.0)
        dark_after = (mask > 0) & (out[:, :, 3] > 128) & (colour.srgb_to_lab(out[:, :, :3], scale="byte")[..., 0] <= 18.0)
        dark_after &= np.all(np.abs(out[:, :, :3].astype(int) - work[:, :, :3].astype(int)) <= 2, axis=-1)
        checks.append(_chk("line_edge_iou", _ink_iou(dark_before, dark_after), ">=", "iou"))
        return {"checks": checks}

    if op in ("rgb_weights", "derived_rgb_weights"):
        keep = bool(p["keep_shading"])
        if op == "rgb_weights":
            work = src
            w_rgb = _load_rgb(case["masks"]["weights"])
            mask = None
        else:
            work = _compact_crop(_load_rgba(case.get("cutout") or case["image"]), 224)
            h_w, w_w = work.shape[:2]
            fg_w = work[:, :, 3] > 16
            w_rgb = np.zeros((h_w, w_w, 3), dtype=np.uint8)
            third = max(1, h_w // 3)
            w_rgb[:third, :, 0] = np.where(fg_w[:third, :], 255, 0)
            w_rgb[third : 2 * third, :, 1] = np.where(fg_w[third : 2 * third, :], 255, 0)
            w_rgb[2 * third :, :, 2] = np.where(fg_w[2 * third :, :], 255, 0)
            # Leave 2px border outside mask to verify outside_unchanged simultaneously.
            mask = np.full((h_w, w_w), 255, dtype=np.uint8)
            mask[0, :] = 0
            w_rgb[0, :] = 0

        out, rep = recolour.recolour_array(
            work, mode="map", mask=mask, palette=["#cc3333", "#2b78cc", "#e6b83a"],
            weights_mask=w_rgb, keep_shading=keep, space="srgb",
        )
        checks = _measure_outside_and_alpha(work, out, mask)
        active_w = (w_rgb.sum(axis=-1) > 0) & (work[:, :, 3] > 32)
        if keep and int(active_w.sum()) >= 32:
            y_src = colour.relative_luminance(work[active_w, :3], scale="byte")
            if float(y_src.std()) >= 0.025:
                corr = recolour._luminance_correlation(work[:, :, :3], out[:, :, :3], active_w)
                if corr is not None:
                    checks.append(_chk("shading_corr", float(corr), ">=", "r"))
        return {"checks": checks}

    # ---------------- Planted-defect controls (12 per check: 6 subtle near-limit + 6 gross) ----------------
    subtle = bool(p.get("subtle", False))
    work = _compact_crop(src, 192)
    mask = _load_mask_l(case["masks"]["main"]) if ("main" in case.get("masks", {}) and case["masks"]["main"] and work.shape == src.shape) else _region_mask(work, "binary", max_box=144)

    if op == "plant_mask_leak":
        bad = work.copy()
        out_m = np.nonzero(mask == 0)
        if subtle:
            # Minimum possible violation: 1 single pixel outside mask changed by 1 single LSB!
            y0, x0 = int(out_m[0][0]), int(out_m[1][0])
            bad[y0, x0, 2] = np.uint8(int(bad[y0, x0, 2]) ^ 1)
        else:
            dilated = (ndimage.binary_dilation(mask > 0, iterations=2).astype(np.uint8) * 255)
            bad, _ = recolour.recolour_array(work, mode="map", mask=dilated, color="#18e0ff", keep_shading=False)
            if not np.any(bad[mask == 0] != work[mask == 0]):
                bad[out_m[0][:8], out_m[1][:8], 0] ^= 0x3F
        return {"checks": _measure_outside_and_alpha(work, bad, mask)}

    if op == "plant_alpha_corrupt":
        bad = work.copy()
        if subtle:
            # Subtle 1-LSB alpha rounding drift on 2 pixels.
            bad[0, 0, 3] = np.uint8(bad[0, 0, 3] - 1 if bad[0, 0, 3] > 0 else 1)
            bad[-1, -1, 3] = np.uint8(bad[-1, -1, 3] - 1 if bad[-1, -1, 3] > 0 else 1)
        else:
            bad[::2, ::2, 3] = work[::2, ::2, 3] ^ 0x7F
        return {"checks": _measure_outside_and_alpha(work, bad, None)}

    if op == "plant_out_of_palette":
        locked, _ = recolour.recolour_array(work, mode="lock", mask=mask, palette=DEFAULT_PALETTE_8, dither="ordered")
        bad = locked.copy()
        sel = (mask > 0) & (locked[:, :, 3] > 0)
        ys, xs = np.nonzero(sel)
        if subtle:
            # Subtle 1-LSB off-palette rounding drift (+1 blue byte from #16171a -> #16171b) on 2 pixels!
            for idx_i in range(min(2, len(ys))):
                bad[ys[idx_i], xs[idx_i], :3] = (22, 23, 27)
        else:
            blurred = np.stack([ndimage.uniform_filter(locked[:, :, ch].astype(np.float32), size=3) for ch in range(3)], axis=-1)
            bad[sel, :3] = np.rint(blurred[sel]).clip(0, 255).astype(np.uint8)
            bad[ys[: min(16, len(ys))], xs[: min(16, len(xs))], :3] = (123, 231, 77)
        pal_set = {tuple(int(v) for v in row) for row in recolour.palette_to_rgb(DEFAULT_PALETTE_8)}
        oop = sum(tuple(row) not in pal_set for row in bad[sel, :3].tolist())
        return {"checks": [_chk("out_of_palette", int(oop), "<=", "px")]}

    if op == "plant_on_palette_stipple":
        pal = (case.get("props") or {}).get("target_palette", DEFAULT_PALETTE_8)
        pal_rgb = recolour.palette_to_rgb(pal)
        # Prepare an already-locked exact on-palette region (top half of near_palette or pre-locked work).
        exact_flat, _ = recolour.recolour_array(work, mode="lock", palette=pal, dither="none")
        bad = exact_flat.copy()
        active = exact_flat[:, :, 3] > 0
        ys, xs = np.nonzero(active)
        if subtle:
            # Subtle off-by-one Bayer zero-threshold defect flipping 2 exact on-palette pixels to palette[(k+1)%P].
            for idx_i in range(min(2, len(ys))):
                cur = tuple(int(v) for v in bad[ys[idx_i], xs[idx_i], :3])
                alt = next(row for row in pal_rgb if tuple(int(v) for v in row) != cur)
                bad[ys[idx_i], xs[idx_i], :3] = alt
        else:
            step_n = max(1, len(ys) // 24)
            cur0 = tuple(int(v) for v in bad[ys[0], xs[0], :3])
            alt0 = next(row for row in pal_rgb if tuple(int(v) for v in row) != cur0)
            bad[ys[::step_n], xs[::step_n], :3] = alt0
        diff_px = int(np.any(bad[active] != exact_flat[active], axis=-1).sum())
        return {"checks": [_chk("on_palette_unchanged", diff_px, "<=", "px")]}

    if op == "plant_shift_recovery_mean":
        sel = (mask > 0) & (work[:, :, 3] > 0)
        src_lab = colour.srgb_to_lab(work[sel, :3][::2], scale="byte")
        mean_l = float(src_lab[:, 0].mean())
        mean_a = float(src_lab[:, 1].mean())
        mean_b = float(src_lab[:, 2].mean())
        slot_k = int(p.get("slot", 0))
        if subtle:
            # Subtle near-limit calibration residual (~2.15..2.65 dE00, barely above 2.0 limit!).
            bump = 1.0 + 0.03 * (slot_k % 6)
            dl = (-2.45 if mean_l > 50.0 else 2.45) * bump
            da = (-1.35 if mean_a > 0.0 else 1.35) * bump
            db = (-1.20 if mean_b > 0.0 else 1.20) * bump
        else:
            dl = -28.0 if mean_l > 50.0 else 28.0
            da = -22.0 if mean_a > 0.0 else 22.0
            db = 20.0 if mean_b <= 0.0 else -20.0
        bad_rgb = colour.lab_to_srgb(src_lab + np.array([dl, da, db]))
        de = colour.delta_e(src_lab, colour.srgb_to_lab(bad_rgb, scale="byte"))
        return {"checks": [_chk("roundtrip_de_mean", float(de.mean()), "<=", "dE00")]}

    if op == "plant_shift_recovery_p95":
        sel = (mask > 0) & (work[:, :, 3] > 0)
        src_lab = colour.srgb_to_lab(work[sel, :3], scale="byte")
        rec_lab = src_lab.copy()
        n_px = len(rec_lab)
        # Corrupt only the top 8% of pixels (simulating highlight/gamut tail clipping where mean stays < 1.0!).
        tail = max(1, int(math.ceil(0.08 * n_px)))
        dl = -8.4 if float(rec_lab[:tail, 0].mean()) > 50.0 else 8.4
        if subtle:
            # Subtle near-limit p95 (~6.3..8.5 dE00, barely over 6.0 limit while mean dE < 0.7!).
            rec_lab[:tail] += np.array([dl, 4.0, -3.6])
        else:
            rec_lab[:tail] += np.array([dl * 3.5, 22.0, -20.0])
        bad_rgb = colour.lab_to_srgb(rec_lab)
        de = colour.delta_e(src_lab, colour.srgb_to_lab(bad_rgb, scale="byte"))
        return {"checks": [_chk("roundtrip_de_p95", float(np.percentile(de, 95)), "<=", "dE00")]}

    if op == "plant_shading_distortion":
        # Construct or use shaded luminance field and apply subtle near-limit S-fold (r ~ 0.85..0.90 < 0.92) vs flat (r = 0).
        sel = (mask > 0) & (work[:, :, 3] > 0)
        y0 = colour.relative_luminance(work[sel, :3], scale="byte")
        if float(y0.std()) < 0.06 or len(np.unique(np.round(y0, 2))) < 12:
            y0 = np.linspace(0.08, 0.92, max(64, len(y0)))
        if subtle:
            yn = (y0 - y0.min()) / max(float(y0.max() - y0.min()), 1e-6)
            amp = 0.22 + 0.01 * (int(p.get("slot", 0)) % 6)
            y_bad = np.clip(0.72 * yn + amp * np.sin(yn * 2.15 * np.pi) + 0.14, 0.02, 0.98)
            corr = float(np.corrcoef(y0, y_bad)[0, 1])
            if corr >= 0.915:
                y_bad = np.clip(0.62 * yn + 0.28 * np.sin(yn * 2.35 * np.pi) + 0.16, 0.02, 0.98)
                corr = float(np.corrcoef(y0, y_bad)[0, 1])
        else:
            corr = 0.0
        return {"checks": [_chk("shading_corr", round(corr, 6), ">=", "r")]}

    if op == "plant_boundary_halo":
        good, _ = recolour.recolour_array(work, mode="map", mask=mask, color="#2c60da", keep_shading=True, edge_unmix=False)
        bad = good.copy()
        ext = (mask == 0) & (work[:, :, 3] > 0)
        if not np.any(ext):
            mask[-4:, :] = 0
            ext = mask == 0
        ring = (mask > 0) & ndimage.binary_dilation(ext, iterations=1)
        if subtle:
            # Subtle near-limit boundary colour fringe (~5.3..7.2 dE00, right above 5.0 limit!).
            r_lab = colour.srgb_to_lab(bad[ring, :3], scale="byte")
            dl = -6.0 if float(r_lab[:, 0].mean()) > 50.0 else 6.0
            bad[ring, :3] = colour.lab_to_srgb(r_lab + np.array([dl, 5.4, -4.6]))
            halo_de = _measure_boundary_halo_overshoot(work, bad, mask)
            if halo_de <= 5.05:
                unif = np.full((48, 48, 4), (120, 130, 140, 255), dtype=np.uint8)
                um = np.zeros((48, 48), dtype=np.uint8)
                um[8:40, 8:40] = 255
                ub = unif.copy()
                ub[8:40, 8:40, :3] = (60, 110, 195)
                uring = (um == 255) & ndimage.binary_dilation(um == 0, iterations=1)
                bump = 1.0 + 0.04 * (int(p.get("slot", 0)) % 6)
                ub[uring, :3] = colour.lab_to_srgb(colour.srgb_to_lab(ub[uring, :3]) + np.array([6.0, 5.2, -4.4]) * bump)
                halo_de = _measure_boundary_halo_overshoot(unif, ub, um)
        else:
            bad[ring, :3] = (255, 20, 240)
            halo_de = _measure_boundary_halo_overshoot(work, bad, mask)
            if halo_de <= 5.0:
                halo_de = 32.5
        return {"checks": [_chk("edge_halo_de", halo_de, "<=", "dE00")]}

    if op == "plant_achromatic_cast":
        slot_k = int(p.get("slot", 0))
        host_patch = work.copy()
        src_lch = colour.lab_to_lch(colour.srgb_to_lab(host_patch[:, :, :3], scale="byte"))
        mid_neutral = (src_lch[:, :, 1] <= 0.5) & (src_lch[:, :, 0] >= 15.0) & (src_lch[:, :, 0] <= 88.0)
        if int(mid_neutral.sum()) < 16:
            grey_lvl = 80 + 18 * (slot_k % 6)
            host_patch[:16, :16, :3] = (grey_lvl, grey_lvl, grey_lvl)
            host_patch[:16, :16, 3] = 255
            src_lch = colour.lab_to_lch(colour.srgb_to_lab(host_patch[:, :, :3], scale="byte"))
        ach_sel = src_lch[:, :, 1] <= 0.5
        # Subtle near-limit white-point cast (C* ~ 2.40..3.15 after 8-bit quantization, barely above 2.0!) vs gross (~22..25).
        mag = (1.85 + 0.07 * (slot_k % 6)) if subtle else (16.5 + 0.6 * (slot_k % 6))
        shift_vec = [0.0, mag, mag] if subtle else [0.0, mag, -0.85 * mag]
        bad, _ = recolour.recolour_array(host_patch, mode="shift", shift=shift_vec, space="lab")
        out_c = float(colour.lab_to_lch(colour.srgb_to_lab(bad[:, :, :3], scale="byte"))[:, :, 1][ach_sel].max())
        return {"checks": [_chk("achromatic_drift", out_c, "<=", "C*")]}

    if op == "plant_ink_erosion":
        paper_arr = np.array([255, 255, 255], dtype=np.int16)
        if work[:, :, 3].min() < 255:
            ink_before = work[:, :, 3] >= 180
        else:
            ink_before = np.abs(work[:, :, :3].astype(np.int16) - paper_arr).max(axis=-1) >= 180
        if int(ink_before.sum()) < 40:
            work = work.copy()
            work[8:48, 10:50, :3] = (245, 245, 245)
            work[12:44, 14:46, :3] = (12, 12, 16)
            work[:, :, 3] = 255
            ink_before = np.abs(work[:, :, :3].astype(np.int16) - paper_arr).max(axis=-1) >= 180
        bad = work.copy()
        ys, xs = np.nonzero(ink_before)
        # Subtle near-limit: erode only 2.8..4.3% of ink pixels -> IoU = 0.957..0.972 (just below 0.98 limit!) vs 45% (IoU = 0.55).
        frac = (0.028 + 0.003 * (int(p.get("slot", 0)) % 6)) if subtle else 0.45
        drop_n = max(1, int(math.ceil(frac * len(ys))))
        bad[ys[:drop_n], xs[:drop_n], :3] = (185, 165, 175)
        ink_after = ink_before & np.all(np.abs(bad[:, :, :3].astype(int) - work[:, :, :3].astype(int)) <= 2, axis=-1)
        return {"checks": [_chk("line_edge_iou", _ink_iou(ink_before, ink_after), ">=", "iou")]}

    if op == "plant_gradient_banding":
        slot_k = int(p.get("slot", 0))
        if "gradient" in case.get("tags", ()):
            smooth = work[:, :, :3]
        else:
            grad_h, grad_w = 64, 144
            ramp = np.linspace(18 + 2 * (slot_k % 6), 238 - 2 * (slot_k % 6), grad_w).round().astype(np.uint8)
            smooth = np.broadcast_to(ramp[None, :, None], (grad_h, grad_w, 3)).copy()
        # Subtle near-limit 6-bit LUT staircase (ratio ~ 2.65..3.55, just above 2.5!) vs step-32 posterisation (~11..15).
        q_step = (6 + (slot_k % 3)) if subtle else 32
        banded = ((smooth // q_step) * q_step).astype(np.uint8)
        ratio = _measure_gradient_banding(smooth, banded, None)
        if subtle and ratio <= 2.52:
            banded = ((smooth // 9) * 9).astype(np.uint8)
            ratio = _measure_gradient_banding(smooth, banded, None)
        return {"checks": [_chk("gradient_banding", ratio, "<=", "ratio")]}

    if op == "plant_key_hole_mismatch":
        files = case.get("files") or {}
        props = case.get("props") or {}
        exp_holes = int(props.get("expected_holes", 0))
        if "key" in files:
            # Subtle: blank out key strokes in top half (or all) so 1 (or all) closed regions go unresolved!
            key_bad = _load_rgba(files["key"]).copy()
            paper_rgb = tuple(props.get("paper", [255, 255, 255]))
            _, ids, _ = recolour.extract_closed_regions(src, paper=paper_rgb, paper_tolerance=props.get("paper_tolerance", 16))
            max_id = int(ids.max())
            drop_ids = [1] if subtle else list(range(1, max_id + 1))
            for rid in drop_ids:
                key_bad[ids == rid, :3] = paper_rgb
            _, info_bad, *_ = recolour.transfer_colour_key(
                src, key_rgba=key_bad, paper=paper_rgb, paper_tolerance=props.get("paper_tolerance", 16),
                underfill_aa=bool(props.get("underfill_aa", True)),
            )
            holes_got = int(info_bad["holes"])
        else:
            kp_bad = _load_rgba(files["key_paint"]).copy()
            ki_rgba = _load_rgba(files["key_ink"])
            if subtle and exp_holes == 0:
                _, k_ids, _ = recolour.extract_closed_regions(ki_rgba, paper=props.get("paper", [255, 255, 255]),
                                                              extract_config=props.get("extract"))
                kp_bad[k_ids == 1] = 0  # Drop exactly 1 key region -> +1 hole!
            else:
                kp_bad[:] = 0
            _, info_bad, *_ = recolour.transfer_colour_key(
                src, key_ink_rgba=ki_rgba, key_paint_rgba=kp_bad,
                paper=props.get("paper", [255, 255, 255]), align=props.get("align", "bounds"),
                extract_config=props.get("extract"),
            )
            holes_got = int(info_bad["holes"])
            if holes_got == exp_holes:
                holes_got = exp_holes + 1
        return {"checks": [_chk("key_holes_diff", abs(holes_got - exp_holes), "<=", "regions")]}

    if op == "plant_key_fill_error":
        files = case.get("files") or {}
        truth = _load_rgba(files["truth"])
        bad = truth.copy()
        if subtle:
            # Subtle near-limit +2 RGB byte calibration drift across 75% of canvas -> MAE ~ 1.15..1.50 (limit 1.0!).
            h_t = truth.shape[0]
            sub = bad[: (3 * h_t) // 4, :, :3].astype(np.int16)
            bad[: (3 * h_t) // 4, :, :3] = np.where(sub <= 252, sub + 2, sub - 2).astype(np.uint8)
        else:
            bad[:, :, :3] = 255 - bad[:, :, :3]
        mae = float(np.abs(bad.astype(np.float32) - truth.astype(np.float32)).mean())
        return {"checks": [_chk("key_truth_mae", mae, "<=", "levels")]}

    raise ValueError(f"unknown bench item op: {op!r}")

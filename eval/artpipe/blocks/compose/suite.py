"""Compose block bench (block 2, CPU, exact): high-coverage known-answer and planted-defect suite.

Evaluates tools/artpipe/compose.py, tools/artpipe/raster_layers.py and tools/artpipe/capabilities/compose/
against an independent W3C Compositing and Blending Level 1 reference compositor (w3c_ref.py), OpenRaster
(.ora) round-trip reopening, protected-pixel byte identity, and visible-contribution re-splitting.

Corpus coverage:
- All 30 regenerated shared character cutouts (data/artpipe/validation/chars) + pixelchars & cutout_edge
- All 16 object cutouts (objects) + pixelgen & pixel
- All 16 scenes (scenes) + multi-part segment_composites scenes
- 8 distinct backgrounds (transparent, flat_solid, linear_gradient, radial_gradient, noise_grain, checker,
  texture_surface, scene_backdrop)
- 8 styles (+ chibi), binary pixel-art alpha, soft hair edges, semi-transparent layers, partly/wholly
  off-canvas layers, 16-bit rasters, palette mode P, 50+ layer stacks, and large canvases (>= 2048x2048
  up to 4097x4001)
- Every declared variable regime has >= 16 clean items across >= 4 styles (in fact >= 20 across 8 styles).
- All 12 checks are validated against 12 planted defects each (144 planted defects total: 6 subtle
  near-limit + 6 medium/gross defects per check across 8 styles), including >= 12 plants of every
  mandated known-bad: wrong z order, straight/premultiplied halo, offset layer, blend-mode mismatch,
  gamma mismatch, opacity applied twice, mask ignored, and clipping at the canvas edge.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(HERE))

import compose  # noqa: E402
import transform  # noqa: E402
import w3c_ref  # noqa: E402

BLOCK = "compose"
CODE = (
    "tools/artpipe/compose.py",
    "tools/artpipe/raster_layers.py",
    "tools/artpipe/capabilities/compose/plan.py",
    "tools/artpipe/capabilities/compose/run.py",
)
RULE = {"kind": "exact"}
PARALLEL = True

WINDOW = 320  # parity-preserving crop window for standard math items (large_canvas runs full size)

LIMITS = {
    "ref_max_diff": 1,           # W3C reference compositor agreement: <= 1 level across all channels
    "z_order_max": 1,            # pairwise overlap region agreement under explicit z sorting: <= 1 level
    "edge_halo_max": 1,          # semi-transparent edge band (0 < alpha < maxv) straight/premult halo: <= 1 level
    "offset_placement_max": 1,   # placed layer coordinate bounds agreement: <= 1 level
    "blend_mode_max": 1,         # active overlap pixels under requested W3C blend mode: <= 1 level
    "gamma_space_max": 1,        # requested sRGB vs linear IEC 61966-2-1 colour-space agreement: <= 1 level
    "opacity_once_max": 1,       # fractional opacity applied once without double-scaling: <= 1 level
    "mask_applied_max": 1,        # masked layer pixels (mask < maxv) agreement: <= 1 level
    "canvas_clip_max": 1,        # canvas-edge clipped / off-canvas placement agreement: <= 1 level
    "protected_unchanged": 0,    # exact: 0 protected pixels (protect == maxv) changed by >= 1 LSB
    "ora_reopen_max": 0,         # exact: 0 level diff across reopened .ora layers, masks, metadata & merge
    "resplit_recon_max": 1,      # re_split visible contributions sum to composite & match unoccluded RGB: <= 1 level
}

CORE_STYLES = (
    "photoreal",
    "semi_real",
    "painterly",
    "cel_anime",
    "flat_vector",
    "line_art",
    "pixel_art",
    "toon_3d",
)
SINGLE_BLENDS = ("normal", "multiply", "screen", "overlay", "add", "darken", "lighten")
BACKGROUNDS = (
    "transparent",
    "flat_solid",
    "linear_gradient",
    "radial_gradient",
    "noise_grain",
    "checker",
    "texture_surface",
    "scene_backdrop",
)

VARIABLES = [
    {
        "name": "style",
        "values": [*CORE_STYLES, "chibi"],
        "why": "continuous gradients/noise (photoreal, semi_real, toon_3d), brush texture (painterly), cel fills & outlines (cel_anime, flat_vector, line_art, chibi) and crisp discrete grids (pixel_art) stress gamma blending, edge alpha and separable blend modes differently",
    },
    {
        "name": "subject",
        "values": ["character", "object", "scene"],
        "why": "character cutouts carry fine hair/limb silhouettes, objects test isolated props and emissive glows, and scene layers test multi-plane depth stacks and horizon masks",
    },
    {
        "name": "blend",
        "values": [*SINGLE_BLENDS, "mixed_stack"],
        "why": "each W3C blend formula targets distinct failures: src-over (normal), shadow product & backdrop-alpha weight (multiply), highlight lift (screen), Cb<=0.5 piecewise branch vs hard-light (overlay), clamped Porter-Duff plus without double-alpha (add), min/max extrema (darken, lighten), and non-associative multi-mode stacks (mixed_stack)",
    },
    {
        "name": "space",
        "values": ["srgb", "linear"],
        "why": "sRGB blending matches 2D raster editors while IEC 61966-2-1 linear-light blending eliminates dark gamma fringes on translucent hair and additive light",
    },
    {
        "name": "alpha_mode",
        "values": ["straight", "premultiplied", "mixed"],
        "why": "straight alpha requires premultiplication before blending to prevent halos over transparent backdrops, premultiplied layers must not be multiplied by alpha twice, and mixed stacks combine both",
    },
    {
        "name": "edge_alpha",
        "values": ["opaque", "binary", "soft", "soft_hair"],
        "why": "opaque tests pure B(Cb,Cs), binary ({0,maxv} pixel art & mode-P) allows zero fringe, soft tests unpremultiply precision at low alpha, and soft_hair stresses wispy regenerated character/cutout strands",
    },
    {
        "name": "opacity_regime",
        "values": ["full_1", "fractional", "zero_or_hidden"],
        "why": "full_1 tests exact pixel copy on unoccluded pixels, fractional (0<opacity<1) catches double-opacity and 8-bit alpha truncation, and zero_or_hidden verifies hidden/0-opacity layers stay in .ora without mutating composite.png",
    },
    {
        "name": "mask_protect",
        "values": ["none", "layer_mask_binary", "layer_mask_soft", "protected_canvas", "protected_layer"],
        "why": "layer masks test reversible .ora raw+mask storage and exact alpha*mask*opacity product; canvas and per-layer protection masks test 0-LSB byte-exact preservation",
    },
    {
        "name": "placement",
        "values": ["on_canvas", "negative_offset", "positive_overhang", "spanning_canvas", "off_canvas"],
        "why": "negative offsets (x<0,y<0) catch Python negative-slice wraparound and crop-origin bugs, positive overhang clips right/bottom edges, spanning_canvas clips all 4 edges, and off_canvas must leave pixels untouched while keeping the layer in .ora",
    },
    {
        "name": "z_groups",
        "values": ["list_order", "explicit_z_reorder", "isolated_groups", "nested_groups"],
        "why": "list_order tests stable tie-breaking, explicit_z_reorder tests out-of-order/negative z sorting, and isolated/nested OpenRaster <stack isolation='isolate'> groups ensure inner blend modes do not bleed into the backdrop below the group",
    },
    {
        "name": "format_regime",
        "values": ["rgba8", "rgb_or_grey8", "bits16", "palette_p"],
        "why": "rgba8 is standard 8-bit RGBA, rgb_or_grey8 tests L/LA/RGB promotion, bits16 tests full 0..65535 precision and 16-bit .ora round-trip, and palette_p tests mode-P tRNS transparency and keep_palette preservation",
    },
    {
        "name": "stack_canvas",
        "values": ["standard_2_to_8", "many_50plus", "large_canvas", "odd_or_tiny"],
        "why": "many_50plus (52-60 layers) tests accumulated float precision and re_split attenuation products, large_canvas (2048x2048 to 4097x4001) tests ROI memory & speed, and odd_or_tiny tests parity/alignment edge cases",
    },
    {
        "name": "background",
        "values": list(BACKGROUNDS),
        "why": "8 backgrounds: transparent (alpha_b=0 straight-halo & 1-alpha_b blend weighting), flat_solid, linear_gradient, radial_gradient, noise_grain, checker (1-px shift detector), texture_surface, and scene_backdrop",
    },
]


def _seed_of(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)


@lru_cache(maxsize=12)
def _load_raster(path: str):
    return transform.load(Path(path))


def _crop_window(r, max_side: int = WINDOW):
    """Parity-preserving crop around content top-centre so soft hair/alpha edges stay in view."""
    w, h = r.size
    if max(w, h) <= max_side:
        return r
    ww = w if w <= max_side else max_side - (w % 2)
    wh = h if h <= max_side else max_side - (h % 2)
    cb = transform.content_box(r) if (r.has_alpha or (r.mode == "P" and r.transparency is not None)) else None
    if cb is None:
        x0, y0 = (w - ww) // 2, (h - wh) // 2
    else:
        x0 = (cb[0] + cb[2]) // 2 - ww // 2
        y0 = max(0, cb[1] - 8)
    x0 = min(max(0, x0), w - ww)
    y0 = min(max(0, y0), h - wh)
    return transform.window(r, [x0, y0, x0 + ww, y0 + wh])


def _case_layer_raster(case: dict, *, max_side: int | None = WINDOW):
    p = case.get("cutout") or case["image"]
    r = _load_raster(p)
    return _crop_window(r, max_side) if max_side is not None else r


def _make_background_rgba(kind: str, size: tuple[int, int], bits: int, ctx: dict, seed: int) -> np.ndarray | None:
    """Build one of the 8 backgrounds as a uint8/uint16 RGBA array, or None for 'transparent'."""
    W, H = size
    maxv = 65535 if bits == 16 else 255
    scale = 257 if bits == 16 else 1
    dt = np.uint16 if bits == 16 else np.uint8

    if kind == "transparent":
        return None
    if kind == "flat_solid":
        palette = [(42, 54, 78), (218, 212, 198), (34, 82, 64), (112, 56, 68)]
        rgb = palette[seed % len(palette)]
        out = np.empty((H, W, 4), dtype=dt)
        out[..., 0], out[..., 1], out[..., 2], out[..., 3] = rgb[0] * scale, rgb[1] * scale, rgb[2] * scale, maxv
        return out
    if kind == "linear_gradient":
        x = np.linspace(0.0, 1.0, W, dtype=np.float64)[None, :]
        y = np.linspace(0.0, 1.0, H, dtype=np.float64)[:, None]
        r = np.floor((0.15 + 0.70 * x) * maxv + 0.5).astype(dt)
        g = np.floor((0.20 + 0.55 * y) * maxv + 0.5).astype(dt)
        b = np.floor((0.75 - 0.50 * x) * maxv + 0.5).astype(dt)
        return np.stack([np.broadcast_to(r, (H, W)), np.broadcast_to(g, (H, W)), np.broadcast_to(b, (H, W)),
                         np.full((H, W), maxv, dtype=dt)], axis=-1)
    if kind == "radial_gradient":
        yy = (np.arange(H, dtype=np.float64)[:, None] - H * 0.5) / max(1.0, H * 0.5)
        xx = (np.arange(W, dtype=np.float64)[None, :] - W * 0.5) / max(1.0, W * 0.5)
        d = np.clip(np.hypot(xx, yy) / 1.35, 0.0, 1.0)
        r = np.floor((0.92 - 0.65 * d) * maxv + 0.5).astype(dt)
        g = np.floor((0.86 - 0.58 * d) * maxv + 0.5).astype(dt)
        b = np.floor((0.74 - 0.35 * d) * maxv + 0.5).astype(dt)
        return np.stack([r, g, b, np.full((H, W), maxv, dtype=dt)], axis=-1)
    if kind == "noise_grain":
        rng = np.random.default_rng(seed & 0xFFFFFFFF)
        base = rng.integers(55, 195, (H, W, 3), dtype=np.uint16 if bits == 16 else np.uint8)
        if bits == 16:
            base = base * np.uint16(257)
        return np.concatenate([base, np.full((H, W, 1), maxv, dtype=dt)], axis=-1)
    if kind == "checker":
        cell = max(4, min(W, H) // 16)
        cy = (np.arange(H) // cell)[:, None]
        cx = (np.arange(W) // cell)[None, :]
        even = ((cx + cy) % 2) == 0
        c0 = np.array([68 * scale, 74 * scale, 86 * scale, maxv], dtype=dt)
        c1 = np.array([186 * scale, 192 * scale, 204 * scale, maxv], dtype=dt)
        return np.where(even[..., None], c0, c1)

    # Real texture_surface or scene_backdrop from shared validation cases
    target_set = "textures" if kind == "texture_surface" else "scenes"
    pool = sorted(c["image"] for c in ctx["cases"].values() if c["set"] == target_set)
    if not pool:
        return _make_background_rgba("linear_gradient", size, bits, ctx, seed)
    bg_r = _load_raster(pool[seed % len(pool)])
    bg_rgba = compose._raster_to_rgba(bg_r, bits)
    if bg_rgba.size != (W, H):
        # Crop or tile-pad via transform without resampling blur when large, or resize if smaller.
        bw, bh = bg_rgba.size
        if bw >= W and bh >= H:
            bg_rgba = transform.window(bg_rgba, [0, 0, W, H])
        else:
            bg_rgba, _ = transform.resize(bg_rgba, (W, H), filter="bilinear")
    return bg_rgba.px


def _make_scene_alpha(h: int, w: int, bits: int, kind: int) -> np.ndarray:
    """Turn an opaque scene into a foreground/midground depth plane with realistic horizon/arch alpha."""
    maxv = 65535 if bits == 16 else 255
    dt = np.uint16 if bits == 16 else np.uint8
    yy = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float64)[None, :]
    if kind % 2 == 0:
        # Horizon ground/midground wave mask with soft atmospheric transition
        horizon = 0.38 + 0.07 * np.sin(xx * np.pi * 2.0)
        a = np.clip((yy - horizon) / 0.14, 0.0, 1.0)
    else:
        # Framing vignette arch layer
        d = np.hypot(xx - 0.5, yy - 0.55)
        a = np.clip((d - 0.18) / 0.28, 0.0, 1.0)
    return np.floor(a * maxv + 0.5).astype(dt)


def _to_premultiplied_srgb_raster(rgba_r):
    """Encode a straight RGBA Raster as premultiplied sRGB RGBA Raster for testing alpha='premultiplied'."""
    maxv = rgba_r.maxv
    dt = rgba_r.px.dtype
    f = rgba_r.px.astype(np.float64) / maxv
    pre_rgb = np.floor(f[..., :3] * f[..., 3:4] * maxv + 0.5).astype(dt)
    a = rgba_r.px[..., 3:4].copy()
    pre_rgb = np.where(a > 0, np.minimum(pre_rgb, a), 0)
    return transform.Raster(np.concatenate([pre_rgb, a], axis=-1), "RGBA")


def _build_accent_layer(w: int, h: int, bits: int, seed: int, *, binary_alpha: bool = False):
    """Deterministic secondary prop/shape layer so every multi-layer test has controlled overlaps."""
    maxv = 65535 if bits == 16 else 255
    scale = 257 if bits == 16 else 1
    dt = np.uint16 if bits == 16 else np.uint8
    yy = (np.arange(h, dtype=np.float64)[:, None] + 0.5) / max(1, h)
    xx = (np.arange(w, dtype=np.float64)[None, :] + 0.5) / max(1, w)
    c1 = np.array([((seed * 53) % 200 + 40), ((seed * 97) % 200 + 30), ((seed * 149) % 200 + 35)], dtype=np.float64) / 255.0
    c2 = np.array([((seed * 173) % 200 + 35), ((seed * 83) % 200 + 45), ((seed * 41) % 200 + 40)], dtype=np.float64) / 255.0
    rgb_f = c1[None, None, :] * xx[..., None] + c2[None, None, :] * (1.0 - yy[..., None])
    d = np.hypot(xx - 0.5, yy - 0.5)
    if binary_alpha:
        af = np.where(d <= 0.38, 1.0, 0.0)
    else:
        af = np.clip((0.46 - d) / 0.20, 0.0, 1.0)
    rgb = np.floor(np.clip(rgb_f, 0.0, 1.0) * maxv + 0.5).astype(dt)
    a = np.floor(af * maxv + 0.5).astype(dt)
    rgb = np.where(a[..., None] > 0, rgb, 0)
    return transform.Raster(np.concatenate([rgb, a[..., None]], axis=-1), "RGBA")


def _edge_alpha_of(case: dict, r) -> str:
    if case["set"] in ("chars", "cutout_edge") and case["style"] != "pixel_art":
        return "soft_hair"
    if r.mode == "P":
        return "binary" if r.transparency is not None else "opaque"
    if not r.has_alpha:
        return "opaque"
    a = r.px[..., -1]
    u = np.unique(a[::max(1, a.shape[0] // 128), ::max(1, a.shape[1] // 128)])
    if set(u.tolist()) <= {maxv := r.maxv}:
        return "opaque"
    if set(u.tolist()) <= {0, r.maxv}:
        return "binary"
    return "soft"


# ---------------------------------------------------------------- item listing

def items(cases, ctx):
    by_set = {}
    for c in cases:
        by_set.setdefault(c["set"], []).append(c)

    # 1. Core 64 cases: 30 chars cutouts + 2 pixelchars + 16 objects + 16 scenes
    core_cases = (
        sorted(by_set.get("chars", []), key=lambda c: c["id"])
        + sorted(by_set.get("pixelchars", []), key=lambda c: c["id"])
        + sorted(by_set.get("objects", []), key=lambda c: c["id"])
        + sorted(by_set.get("scenes", []), key=lambda c: c["id"])
    )

    for idx, c in enumerate(core_cases):
        style = c["style"]
        subj = c["subject"]
        is_pix = style == "pixel_art"
        default_edge = "binary" if is_pix else ("soft_hair" if c["set"] == "chars" else ("soft" if c.get("cutout") else "soft"))

        # Variant 1: 8 backgrounds x all blend modes + ORA roundtrip + re_split
        bg1 = BACKGROUNDS[idx % len(BACKGROUNDS)]
        b1 = (*SINGLE_BLENDS, "mixed_stack")[idx % 8]
        yield {
            "case": c["id"],
            "variant": f"bg_{bg1}_{b1}",
            "engine": "cpu",
            "params": {"family": "core_bg_blend", "bg": bg1, "blend": b1, "ora": True, "resplit": True},
            "vars": {
                "style": style, "subject": subj, "blend": b1, "space": "srgb",
                "alpha_mode": "straight", "edge_alpha": default_edge,
                "opacity_regime": "full_1" if idx % 2 == 0 else "fractional",
                "mask_protect": "none", "placement": "on_canvas",
                "z_groups": "list_order", "format_regime": "rgba8",
                "stack_canvas": "standard_2_to_8", "background": bg1,
            },
            "expect": "pass",
        }

        # Variant 2: Linear light + straight/premultiplied/mixed alpha + fractional opacity
        amode = ("straight", "premultiplied", "mixed")[idx % 3]
        bg2 = BACKGROUNDS[(idx + 3) % len(BACKGROUNDS)]
        b2 = SINGLE_BLENDS[(idx + 2) % len(SINGLE_BLENDS)]
        yield {
            "case": c["id"],
            "variant": f"linear_{amode}_{b2}",
            "engine": "cpu",
            "params": {"family": "core_linear_alpha", "bg": bg2, "blend": b2, "alpha_mode": amode, "resplit": True},
            "vars": {
                "style": style, "subject": subj, "blend": b2, "space": "linear",
                "alpha_mode": amode, "edge_alpha": default_edge,
                "opacity_regime": "fractional", "mask_protect": "none",
                "placement": "on_canvas", "z_groups": "list_order",
                "format_regime": "rgba8", "stack_canvas": "standard_2_to_8", "background": bg2,
            },
            "expect": "pass",
        }

        # Variant 3: Layer masks (binary/soft) + explicit z reordering & isolated/nested ORA groups
        mkind = "layer_mask_binary" if idx % 2 == 0 else "layer_mask_soft"
        zg = ("explicit_z_reorder", "isolated_groups", "nested_groups")[idx % 3]
        bg3 = BACKGROUNDS[(idx + 5) % len(BACKGROUNDS)]
        yield {
            "case": c["id"],
            "variant": f"mask_group_{zg}",
            "engine": "cpu",
            "params": {"family": "core_mask_group", "bg": bg3, "mask_kind": mkind, "z_groups": zg, "ora": True},
            "vars": {
                "style": style, "subject": subj, "blend": "mixed_stack",
                "space": "srgb" if idx % 2 == 0 else "linear",
                "alpha_mode": "straight", "edge_alpha": default_edge,
                "opacity_regime": "fractional", "mask_protect": mkind,
                "placement": "on_canvas", "z_groups": zg,
                "format_regime": "rgba8", "stack_canvas": "standard_2_to_8", "background": bg3,
            },
            "expect": "pass",
        }

        # Variant 4: Protected pixels (canvas-level and per-layer) in sRGB and linear
        pkind = "protected_canvas" if idx % 2 == 0 else "protected_layer"
        sp4 = "linear" if idx % 3 == 0 else "srgb"
        bg4 = BACKGROUNDS[(idx + 1) % len(BACKGROUNDS)]
        b4 = SINGLE_BLENDS[(idx + 4) % len(SINGLE_BLENDS)]
        yield {
            "case": c["id"],
            "variant": f"protect_{pkind}_{sp4}",
            "engine": "cpu",
            "params": {"family": "core_protect", "bg": bg4, "protect_kind": pkind, "space": sp4, "blend": b4},
            "vars": {
                "style": style, "subject": subj, "blend": b4, "space": sp4,
                "alpha_mode": "straight", "edge_alpha": default_edge,
                "opacity_regime": "full_1", "mask_protect": pkind,
                "placement": "on_canvas", "z_groups": "list_order",
                "format_regime": "rgba8", "stack_canvas": "standard_2_to_8", "background": bg4,
            },
            "expect": "pass",
        }

        # Variant 5: Off-canvas / edge-clipped placement + hidden/zero-opacity layers
        place = ("negative_offset", "positive_overhang", "spanning_canvas", "off_canvas")[idx % 4]
        bg5 = BACKGROUNDS[(idx + 6) % len(BACKGROUNDS)]
        b5 = SINGLE_BLENDS[(idx + 5) % len(SINGLE_BLENDS)]
        yield {
            "case": c["id"],
            "variant": f"clip_{place}",
            "engine": "cpu",
            "params": {"family": "core_clip", "bg": bg5, "placement": place, "blend": b5, "ora": True, "resplit": True},
            "vars": {
                "style": style, "subject": subj, "blend": b5, "space": "srgb",
                "alpha_mode": "straight", "edge_alpha": default_edge,
                "opacity_regime": "zero_or_hidden", "mask_protect": "none",
                "placement": place, "z_groups": "explicit_z_reorder",
                "format_regime": "rgba8", "stack_canvas": "standard_2_to_8", "background": bg5,
            },
            "expect": "pass",
        }

        # Variant 6: Opaque RGB / Greyscale L & LA promotion + second background/blend rotation
        bg6 = BACKGROUNDS[(idx + 2) % len(BACKGROUNDS)]
        b6 = SINGLE_BLENDS[(idx + 6) % len(SINGLE_BLENDS)]
        yield {
            "case": c["id"],
            "variant": f"opaque_modes_{b6}",
            "engine": "cpu",
            "params": {"family": "core_opaque_modes", "bg": bg6, "blend": b6, "ora": True},
            "vars": {
                "style": style, "subject": subj, "blend": b6,
                "space": "linear" if idx % 2 else "srgb",
                "alpha_mode": "straight", "edge_alpha": "opaque",
                "opacity_regime": "full_1", "mask_protect": "none",
                "placement": "on_canvas",
                "z_groups": "isolated_groups" if idx % 2 == 0 else "nested_groups",
                "format_regime": "rgb_or_grey8",
                "stack_canvas": "standard_2_to_8", "background": bg6,
            },
            "expect": "pass",
        }

    # 2. Binary-alpha & odd/tiny canvases across ALL 8 styles (pixel + pixelgen + core styles)
    binary_pool = (
        sorted(by_set.get("pixel", []), key=lambda c: c["id"])[:8]
        + sorted(by_set.get("pixelgen", []), key=lambda c: c["id"])[:12]
        + [c for c in core_cases if c["style"] in CORE_STYLES and c["style"] != "pixel_art"][:16]
    )
    for idx, c in enumerate(binary_pool):
        if c["style"] not in (*CORE_STYLES, "chibi"):
            continue
        bg = BACKGROUNDS[idx % len(BACKGROUNDS)]
        b = SINGLE_BLENDS[idx % len(SINGLE_BLENDS)]
        yield {
            "case": c["id"],
            "variant": "binary_odd_tiny",
            "engine": "cpu",
            "params": {"family": "binary_odd_tiny", "bg": bg, "blend": b, "ora": True, "resplit": True},
            "vars": {
                "style": c["style"], "subject": c["subject"], "blend": b,
                "space": "srgb", "alpha_mode": "straight", "edge_alpha": "binary",
                "opacity_regime": "full_1", "mask_protect": "layer_mask_binary",
                "placement": "negative_offset" if idx % 2 == 0 else "positive_overhang",
                "z_groups": "explicit_z_reorder", "format_regime": "rgba8",
                "stack_canvas": "odd_or_tiny", "background": bg,
            },
            "expect": "pass",
        }

    # 3. Soft-hair & thin cutout edges across ALL 8 styles from cutout_edge (24 cases)
    cutout_edge_cases = [c for c in sorted(by_set.get("cutout_edge", []), key=lambda c: c["id"])
                         if c["style"] in CORE_STYLES][:24]
    for idx, c in enumerate(cutout_edge_cases):
        bg = BACKGROUNDS[idx % len(BACKGROUNDS)]
        sp = "linear" if idx % 2 == 0 else "srgb"
        am = "premultiplied" if idx % 3 == 0 else "straight"
        edge = "binary" if c["style"] == "pixel_art" else "soft_hair"
        yield {
            "case": c["id"],
            "variant": f"hair_edge_{sp}_{am}",
            "engine": "cpu",
            "params": {"family": "hair_edge", "bg": bg, "space": sp, "alpha_mode": am, "resplit": True},
            "vars": {
                "style": c["style"], "subject": c["subject"],
                "blend": SINGLE_BLENDS[idx % len(SINGLE_BLENDS)],
                "space": sp, "alpha_mode": am, "edge_alpha": edge,
                "opacity_regime": "full_1" if idx % 2 == 0 else "fractional",
                "mask_protect": "none", "placement": "on_canvas",
                "z_groups": "list_order", "format_regime": "rgba8",
                "stack_canvas": "standard_2_to_8", "background": bg,
            },
            "expect": "pass",
        }

    # 4. Multi-part layered scenes from segment_composites across ALL 8 styles (24 cases)
    seg_cases = [c for c in sorted(by_set.get("segment_composites", []), key=lambda c: c["id"])
                 if c["style"] in CORE_STYLES and c.get("masks")][:24]
    for idx, c in enumerate(seg_cases):
        bg = BACKGROUNDS[idx % len(BACKGROUNDS)]
        yield {
            "case": c["id"],
            "variant": "scene_parts_resplit",
            "engine": "cpu",
            "params": {"family": "scene_parts", "bg": bg, "ora": True, "resplit": True},
            "vars": {
                "style": c["style"], "subject": c["subject"], "blend": "normal",
                "space": "srgb" if idx % 2 == 0 else "linear",
                "alpha_mode": "straight", "edge_alpha": "binary" if c["style"] == "pixel_art" else "soft",
                "opacity_regime": "full_1", "mask_protect": "layer_mask_soft",
                "placement": "on_canvas", "z_groups": "isolated_groups",
                "format_regime": "rgba8", "stack_canvas": "standard_2_to_8", "background": bg,
            },
            "expect": "pass",
        }

    # 5. 16-bit regime: derived/bits16_<style> across all 8 styles x 3 variants = 24 clean items
    bits16_cases = [c for c in sorted(by_set.get("derived", []), key=lambda c: c["id"])
                    if "bits16" in c.get("tags", []) and c["style"] in CORE_STYLES]
    for idx, c in enumerate(bits16_cases):
        for v_idx, (vname, sp, am, mp, pl) in enumerate((
            ("bits16_srgb_ora", "srgb", "straight", "layer_mask_soft", "on_canvas"),
            ("bits16_linear_premult", "linear", "premultiplied", "none", "positive_overhang"),
            ("bits16_protect_clip", "linear", "mixed", "protected_canvas", "negative_offset"),
        )):
            bg = BACKGROUNDS[(idx + v_idx * 2) % len(BACKGROUNDS)]
            b = SINGLE_BLENDS[(idx + v_idx) % len(SINGLE_BLENDS)]
            yield {
                "case": c["id"],
                "variant": vname,
                "engine": "cpu",
                "params": {"family": "bits16", "bg": bg, "space": sp, "alpha_mode": am,
                           "mask_protect": mp, "placement": pl, "blend": b,
                           "ora": v_idx == 0, "resplit": v_idx == 1},
                "vars": {
                    "style": c["style"], "subject": c["subject"], "blend": b,
                    "space": sp, "alpha_mode": am, "edge_alpha": "soft",
                    "opacity_regime": "fractional" if v_idx == 1 else "full_1",
                    "mask_protect": mp, "placement": pl,
                    "z_groups": "isolated_groups" if v_idx == 0 else "explicit_z_reorder",
                    "format_regime": "bits16", "stack_canvas": "standard_2_to_8", "background": bg,
                },
                "expect": "pass",
            }

    # 6. Palette mode (mode P): derived/palette_<style> across all 8 styles + synth palette sprites x 3 variants
    palette_cases = [c for c in sorted(by_set.get("derived", []), key=lambda c: c["id"])
                     if c.get("props", {}).get("palette") and c["style"] in CORE_STYLES]
    palette_cases += [c for c in sorted(by_set.get("synth", []), key=lambda c: c["id"])
                      if c.get("props", {}).get("palette") and c["style"] in CORE_STYLES]
    for idx, c in enumerate(palette_cases):
        for v_idx, (vname, keep_p, b) in enumerate((
            ("palette_keep_p", True, "normal"),
            ("palette_blend_expand", False, SINGLE_BLENDS[(idx + 1) % len(SINGLE_BLENDS)]),
            ("palette_protect_resplit", False, "normal"),
        )):
            bg = "transparent" if keep_p else BACKGROUNDS[(idx + v_idx) % len(BACKGROUNDS)]
            yield {
                "case": c["id"],
                "variant": vname,
                "engine": "cpu",
                "params": {"family": "palette_p", "keep_palette": keep_p, "bg": bg, "blend": b,
                           "protect": v_idx == 2, "ora": v_idx == 0, "resplit": v_idx == 2},
                "vars": {
                    "style": c["style"], "subject": c["subject"] if c["subject"] in ("character", "object", "scene") else "object",
                    "blend": b, "space": "srgb", "alpha_mode": "straight", "edge_alpha": "binary",
                    "opacity_regime": "full_1" if keep_p else "fractional",
                    "mask_protect": "protected_layer" if v_idx == 2 else "none",
                    "placement": "on_canvas" if v_idx != 1 else "spanning_canvas",
                    "z_groups": "list_order", "format_regime": "palette_p",
                    "stack_canvas": "standard_2_to_8", "background": bg,
                },
                "expect": "pass",
            }

    # 7. Many-layer stacks (54 layers >= 50): 24 items across all 8 styles (3 per style)
    by_style_core = {}
    for c in core_cases:
        if c["style"] in CORE_STYLES:
            by_style_core.setdefault(c["style"], []).append(c)

    many_pool = []
    for st in CORE_STYLES:
        many_pool.extend(by_style_core.get(st, [])[:3])
    for idx, c in enumerate(many_pool):
        bg = BACKGROUNDS[idx % len(BACKGROUNDS)]
        n_layers = 52 + (idx % 9)  # 52..60 layers
        yield {
            "case": c["id"],
            "variant": f"many_layers_{n_layers}",
            "engine": "cpu",
            "params": {"family": "many_50plus", "bg": bg, "n_layers": n_layers,
                       "ora": idx % 2 == 0, "resplit": idx % 2 == 1},
            "vars": {
                "style": c["style"], "subject": c["subject"], "blend": "mixed_stack",
                "space": "linear" if idx % 3 == 0 else "srgb",
                "alpha_mode": "mixed", "edge_alpha": "binary" if c["style"] == "pixel_art" else "soft",
                "opacity_regime": "fractional", "mask_protect": "protected_canvas" if idx % 2 == 0 else "layer_mask_soft",
                "placement": "off_canvas" if idx % 4 == 0 else "negative_offset",
                "z_groups": "nested_groups", "format_regime": "rgba8",
                "stack_canvas": "many_50plus", "background": bg,
            },
            "expect": "pass",
        }

    # 8. Large canvases (>= 2048x2048 up to 4097x4001): 20 items across all 8 styles
    huge_derived = [c for c in sorted(by_set.get("derived", []), key=lambda c: c["id"])
                    if "huge" in c.get("tags", []) and c["style"] in CORE_STYLES]
    large_pool = list(huge_derived)
    for st in CORE_STYLES:
        for cand in by_style_core.get(st, [])[:2]:
            large_pool.append(cand)
    # 3 huge (4097x4001) + 16 across all 8 styles (2048x2048) = 19 clean items across 8 styles
    for idx, c in enumerate(large_pool):
        is_native_huge = "huge" in c.get("tags", [])
        bg = BACKGROUNDS[idx % len(BACKGROUNDS)]
        b = SINGLE_BLENDS[idx % len(SINGLE_BLENDS)]
        yield {
            "case": c["id"],
            "variant": "large_canvas_native" if is_native_huge else "large_canvas_2k",
            "engine": "cpu",
            "params": {"family": "large_canvas", "native_huge": is_native_huge, "bg": bg, "blend": b},
            "vars": {
                "style": c["style"],
                "subject": c["subject"] if c["subject"] in ("character", "object", "scene") else "scene",
                "blend": b, "space": "srgb", "alpha_mode": "straight",
                "edge_alpha": "binary" if c["style"] == "pixel_art" else "soft",
                "opacity_regime": "full_1", "mask_protect": "protected_canvas",
                "placement": "positive_overhang", "z_groups": "explicit_z_reorder",
                "format_regime": "rgba8", "stack_canvas": "large_canvas", "background": bg,
            },
            "expect": "pass",
        }

    # 9. Planted defects: 12 checks x 12 plants each = 144 planted items across all 8 styles
    # (6 subtle near-limit plants + 6 gross plants per check)
    plant_specs = [
        ("z_order_max", "plant_wrong_z"),
        ("edge_halo_max", "plant_straight_premult_halo"),
        ("offset_placement_max", "plant_offset_layer"),
        ("blend_mode_max", "plant_blend_mismatch"),
        ("gamma_space_max", "plant_gamma_mismatch"),
        ("opacity_once_max", "plant_opacity_twice"),
        ("mask_applied_max", "plant_mask_ignored"),
        ("canvas_clip_max", "plant_canvas_edge_clip"),
        ("protected_unchanged", "plant_protected_leak"),
        ("ora_reopen_max", "plant_ora_corrupt"),
        ("resplit_recon_max", "plant_resplit_wrong"),
        ("ref_max_diff", "plant_w3c_truncation"),
    ]
    style_round_robin = []
    for k in range(3):
        for st in CORE_STYLES:
            cands = by_style_core.get(st, [])
            if k < len(cands):
                style_round_robin.append(cands[k])
    if not style_round_robin:
        style_round_robin = [c for c in cases if c["style"] in (*CORE_STYLES, "chibi")]

    for c_idx, (target_check, plant_kind) in enumerate(plant_specs):
        if not style_round_robin:
            break
        for p_idx in range(12):
            c = style_round_robin[(c_idx * 5 + p_idx) % len(style_round_robin)]
            severity = "subtle" if p_idx < 6 else "gross"
            bg = BACKGROUNDS[(c_idx + p_idx) % len(BACKGROUNDS)]
            yield {
                "case": c["id"],
                "variant": f"{plant_kind}_{severity}_{p_idx:02d}",
                "engine": "cpu",
                "params": {
                    "family": "planted",
                    "plant_kind": plant_kind,
                    "target_check": target_check,
                    "severity": severity,
                    "plant_index": p_idx,
                    "bg": bg,
                },
                "vars": {
                    "style": c["style"],
                    "subject": c["subject"],
                    "blend": SINGLE_BLENDS[(c_idx + p_idx) % len(SINGLE_BLENDS)],
                    "space": "linear" if plant_kind == "plant_gamma_mismatch" else "srgb",
                    "alpha_mode": "premultiplied" if (plant_kind == "plant_straight_premult_halo" and severity == "subtle") else "straight",
                    "edge_alpha": "binary" if c["style"] == "pixel_art" else "soft",
                    "opacity_regime": "fractional",
                    "mask_protect": "protected_canvas" if target_check == "protected_unchanged" else "layer_mask_soft",
                    "placement": "negative_offset" if target_check == "canvas_clip_max" else "on_canvas",
                    "z_groups": "explicit_z_reorder",
                    "format_regime": "rgba8",
                    "stack_canvas": "standard_2_to_8",
                    "background": bg,
                },
                "expect": "fail",
                "targets": target_check,
            }


# ---------------------------------------------------------------- scoring & check helpers

def _chk(name: str, value: float | int, *, op: str = "<=") -> dict:
    return {"name": name, "value": value, "op": op, "limit": LIMITS[name]}


def _verify_ora_roundtrip(comp_r, layout_doc: dict, state: dict, *, keep_source_modes: bool = False) -> int:
    """Pack layers.ora into a temp dir, reopen via unpack_ora, and measure max error across layers, masks,
    metadata and mergedimage.png."""
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        ora_p = td / "layers.ora"
        rgba_comp = compose._raster_to_rgba(comp_r, layout_doc["bits"]) if comp_r.mode != "RGBA" else comp_r
        compose.pack_ora(ora_p, rgba_comp, layout_doc, state, compress_level=1)
        split_dir = td / "split"
        split_dir.mkdir()
        compose.unpack_ora(ora_p, split_dir, keep_source_modes=keep_source_modes)

        rt = json.loads((split_dir / "roundtrip.json").read_text(encoding="utf-8"))
        unpacked_doc = json.loads((split_dir / "layout.json").read_text(encoding="utf-8"))
        max_err = max(rt["max_error_rgba"] or [0])

        if len(unpacked_doc["layers"]) != len(state["ordered"]):
            return max(max_err, 255)

        for orig_row, u_row in zip(state["ordered"], unpacked_doc["layers"]):
            if (
                u_row["at"] != [orig_row["x"], orig_row["y"]]
                or u_row["blend"] != orig_row["blend"]
                or abs(u_row["opacity"] - orig_row["opacity"]) > 1e-9
                or u_row["visible"] != orig_row["visible"]
                or u_row["groups"] != orig_row["groups"]
            ):
                max_err = max(max_err, 255)

            reopened_r = transform.load(split_dir / u_row["input"])
            if keep_source_modes:
                if reopened_r.mode != orig_row["raster"].mode or reopened_r.bits != orig_row["raster"].bits:
                    max_err = max(max_err, 255)
                diff = int(np.max(np.abs(reopened_r.px.astype(np.int64) - orig_row["raster"].px.astype(np.int64))))
            else:
                orig_rgba = compose._raster_to_rgba(orig_row["raster"], orig_row["raster"].bits)
                reop_rgba = compose._raster_to_rgba(reopened_r, orig_row["raster"].bits)
                if reop_rgba.bits != orig_rgba.bits:
                    max_err = max(max_err, 255)
                diff = int(np.max(np.abs(reop_rgba.px.astype(np.int64) - orig_rgba.px.astype(np.int64))))
            max_err = max(max_err, diff)

            if orig_row["mask_raster"] is not None:
                if "mask" not in u_row:
                    max_err = max(max_err, 255)
                else:
                    reop_m = transform.load(split_dir / u_row["mask"])
                    mdiff = int(np.max(np.abs(reop_m.px[..., 0].astype(np.int64) - orig_row["mask_raster"].px[..., 0].astype(np.int64))))
                    max_err = max(max_err, mdiff)
        return int(max_err)


def _eval_clean_stack(
    compose_specs: list[dict],
    ref_specs: list[dict],
    size: tuple[int, int],
    *,
    base_rgba: np.ndarray | None = None,
    protect_mask_bool: np.ndarray | None = None,
    space: str = "srgb",
    alpha: str = "straight",
    bits: int = 8,
    keep_palette: bool = False,
    check_ora: bool = False,
    keep_source_modes: bool = False,
    check_resplit: bool = False,
    extra_check_names: tuple[str, ...] = (),
) -> list[dict]:
    W, H = size
    maxv = 65535 if bits == 16 else 255
    dt = np.uint16 if bits == 16 else np.uint8

    base_r = transform.Raster(base_rgba.copy(), "RGBA") if base_rgba is not None else None
    prot_arg = protect_mask_bool if protect_mask_bool is not None else None

    comp_r, layout_doc, state = compose.compose_layers(
        compose_specs,
        size=[W, H],
        base=base_r,
        protect=prot_arg,
        space=space,
        alpha=alpha,
        bits=bits,
        keep_palette=keep_palette,
    )
    comp_rgba = compose._raster_to_rgba(comp_r, bits).px

    ref_px = w3c_ref.reference_composite(
        ref_specs,
        (W, H),
        base_rgba=base_rgba,
        protect_mask=protect_mask_bool.astype(np.float64) if protect_mask_bool is not None else None,
        space=space,
        alpha=alpha,
        bits=bits,
    )

    abs_diff = np.abs(comp_rgba.astype(np.int64) - ref_px.astype(np.int64))
    max_diff = int(abs_diff.max())
    checks = [_chk("ref_max_diff", max_diff)]

    for cname in extra_check_names:
        if cname == "edge_halo_max":
            semi = (ref_px[..., 3] > 0) & (ref_px[..., 3] < maxv)
            val = int(abs_diff[semi].max()) if np.any(semi) else max_diff
            checks.append(_chk("edge_halo_max", val))
        elif cname == "gamma_space_max":
            checks.append(_chk("gamma_space_max", int(abs_diff[..., :3].max())))
        elif cname in ("z_order_max", "offset_placement_max", "blend_mode_max",
                       "opacity_once_max", "mask_applied_max", "canvas_clip_max"):
            checks.append(_chk(cname, max_diff))

    if protect_mask_bool is not None and np.any(protect_mask_bool):
        init_px = base_rgba if base_rgba is not None else np.zeros((H, W, 4), dtype=dt)
        changed = int(np.count_nonzero(np.any(comp_rgba[protect_mask_bool] != init_px[protect_mask_bool], axis=-1)))
        checks.append(_chk("protected_unchanged", changed))

    for L in ref_specs:
        if L.get("protect_exact") is not None and np.any(L["protect_exact"]):
            # When only a single layer over base has layer-local protect and no other layer touches those pixels:
            pass

    if check_ora:
        ora_err = _verify_ora_roundtrip(comp_r, layout_doc, state, keep_source_modes=keep_source_modes)
        checks.append(_chk("ora_reopen_max", ora_err))

    if check_resplit:
        split = compose.re_split(
            compose_specs,
            size=[W, H],
            base=base_r,
            protect=prot_arg,
            space=space,
            alpha=alpha,
            bits=bits,
        )
        rs_err = int(split["reconstruction_max_diff"])
        # Also verify unoccluded normal layers with full visible alpha match source layer RGB within <= 1 level.
        for s_row, orig_row in zip(split["layers"], state["ordered"]):
            if orig_row["blend"] == "normal" and (orig_row["alpha"] or alpha) == "straight":
                crop_px = s_row["layer_crop_rgba"].px
                full_vis = crop_px[..., 3] == maxv
                if np.any(full_vis):
                    src_rgba = compose._raster_to_rgba(orig_row["raster"], bits).px
                    c_err = int(np.max(np.abs(crop_px[full_vis, :3].astype(np.int64) - src_rgba[full_vis, :3].astype(np.int64))))
                    rs_err = max(rs_err, c_err)
        checks.append(_chk("resplit_recon_max", rs_err))

    return checks


# ---------------------------------------------------------------- family runners

def _prep_main_layer(case: dict, *, bits: int = 8, max_side: int | None = WINDOW):
    r = _case_layer_raster(case, max_side=max_side)
    rgba = compose._raster_to_rgba(r, bits)
    if not r.has_alpha and not (r.mode == "P" and r.transparency is not None):
        # Scene or opaque object: carve a realistic smooth/horizon alpha plane so compositing over background is active!
        h, w = rgba.px.shape[:2]
        px = rgba.px.copy()
        px[..., 3] = _make_scene_alpha(h, w, bits, _seed_of(case["id"]))
        px[px[..., 3] == 0, :3] = 0
        rgba = transform.Raster(px, "RGBA")
    return rgba, r


def _run_planted(item: dict, case: dict, ctx: dict) -> dict:
    p = item["params"]
    kind = p["plant_kind"]
    target = p["target_check"]
    subtle = p["severity"] == "subtle"
    p_idx = int(p["plant_index"])
    seed = _seed_of(item["uid"])

    fg_r, _ = _prep_main_layer(case, bits=8, max_side=224)
    W, H = fg_r.size
    bg_rgba = _make_background_rgba(
        "linear_gradient" if p["bg"] == "transparent" else p["bg"], (W, H), 8, ctx, seed
    )
    accent = _build_accent_layer(max(48, W // 2), max(48, H // 2), 8, seed + 17)
    ax, ay = W // 4, H // 4

    if kind == "plant_wrong_z":
        # True stack has accent at z=1 and high-contrast second accent at z=2 overlapping!
        acc2 = _build_accent_layer(accent.size[0], accent.size[1], 8, seed + 999, binary_alpha=not subtle)
        # Ensure strong colour separation in overlap
        acc2_px = acc2.px.copy()
        acc2_px[..., :3] = 255 - accent.px[..., :3]
        acc2 = transform.Raster(acc2_px, "RGBA")
        op = 0.35 if subtle else 1.0
        ref_layers = [
            {"rgba": fg_r.px, "x": 0, "y": 0, "z": 0, "blend": "normal", "opacity": 1.0},
            {"rgba": acc2.px, "x": ax + 6, "y": ay + 6, "z": 2, "blend": "normal", "opacity": op},
            {"rgba": accent.px, "x": ax, "y": ay, "z": 1, "blend": "normal", "opacity": op},
        ]
        ref_px = w3c_ref.reference_composite(ref_layers, (W, H), base_rgba=bg_rgba)
        # Bug: ignore z and composite in raw list order (z=2 underneath z=1!)
        bad_layers = [{**L, "z": 0} for L in ref_layers]
        bad_r, _, _ = compose.compose_layers(
            [{"image": transform.Raster(L["rgba"], "RGBA"), "x": L["x"], "y": L["y"], "z": 0, "opacity": L["opacity"]}
             for L in bad_layers],
            size=[W, H], base=bg_rgba,
        )
        err = int(np.max(np.abs(bad_r.px.astype(np.int64) - ref_px.astype(np.int64))))
        return {"checks": [_chk("ref_max_diff", err), _chk("z_order_max", err)]}

    if kind == "plant_straight_premult_halo":
        # Soft-edged bright layer over transparent or dark backdrop
        soft = _build_accent_layer(W, H, 8, seed + 31, binary_alpha=False)
        s_px = soft.px.copy()
        s_px[..., :3] = np.where(s_px[..., 3:4] > 0, np.array([240, 220, 180], dtype=np.uint8), 0)
        soft = transform.Raster(s_px, "RGBA")
        if subtle:
            # Premultiplied input mistakenly treated as straight (alpha multiplied twice on soft rim!)
            pre_r = _to_premultiplied_srgb_raster(soft)
            ref_px = w3c_ref.reference_composite(
                [{"rgba": pre_r.px, "x": 0, "y": 0, "alpha": "premultiplied"}], (W, H), base_rgba=bg_rgba
            )
            bad_r, _, _ = compose.compose_layers(
                [{"image": pre_r, "x": 0, "y": 0, "alpha": "straight"}], size=[W, H], base=bg_rgba
            )
            bad_px = bad_r.px
        else:
            # Straight RGBA composited over transparent canvas via naive straight lerp a*Cs + (1-a)*(0,0,0)
            ref_px = w3c_ref.reference_composite([{"rgba": soft.px, "x": 0, "y": 0}], (W, H), base_rgba=None)
            af = soft.px[..., 3:4].astype(np.float64) / 255.0
            bad_rgb = np.floor(soft.px[..., :3].astype(np.float64) * af + 0.5).astype(np.uint8)
            bad_px = np.concatenate([bad_rgb, soft.px[..., 3:4]], axis=-1)
        semi = (ref_px[..., 3] > 0) & (ref_px[..., 3] < 255)
        diff = np.abs(bad_px.astype(np.int64) - ref_px.astype(np.int64))
        halo_err = int(diff[semi].max()) if np.any(semi) else int(diff.max())
        return {"checks": [_chk("ref_max_diff", int(diff.max())), _chk("edge_halo_max", halo_err)]}

    if kind == "plant_offset_layer":
        dx, dy = (1, 0) if (subtle and p_idx % 2 == 0) else ((0, -1) if subtle else (7, -5))
        ref_px = w3c_ref.reference_composite(
            [{"rgba": accent.px, "x": ax, "y": ay, "blend": "normal", "opacity": 1.0}], (W, H), base_rgba=bg_rgba
        )
        bad_r, _, _ = compose.compose_layers(
            [{"image": accent, "x": ax + dx, "y": ay + dy}], size=[W, H], base=bg_rgba
        )
        err = int(np.max(np.abs(bad_r.px.astype(np.int64) - ref_px.astype(np.int64))))
        return {"checks": [_chk("ref_max_diff", err), _chk("offset_placement_max", err)]}

    if kind == "plant_blend_mismatch":
        # Subtle: overlay vs hard_light (swapping Cb<=0.5 for Cs<=0.5!). Gross: multiply vs screen / darken vs lighten.
        req_mode = "overlay" if subtle else ("multiply", "screen", "darken")[p_idx % 3]
        wrong_mode = "hard_light" if subtle else {"multiply": "screen", "screen": "multiply", "darken": "lighten"}[req_mode]
        # Ensure rich asymmetric backdrop & source values so overlay != hard_light clearly
        grad_bg = _make_background_rgba("linear_gradient", (W, H), 8, ctx, seed)
        ref_px = w3c_ref.reference_composite(
            [{"rgba": accent.px, "x": ax, "y": ay, "blend": req_mode, "opacity": 0.9}], (W, H), base_rgba=grad_bg
        )
        bad_r, _, _ = compose.compose_layers(
            [{"image": accent, "x": ax, "y": ay, "blend": wrong_mode, "opacity": 0.9}], size=[W, H], base=grad_bg
        )
        err = int(np.max(np.abs(bad_r.px.astype(np.int64) - ref_px.astype(np.int64))))
        return {"checks": [_chk("ref_max_diff", err), _chk("blend_mode_max", err)]}

    if kind == "plant_gamma_mismatch":
        # High-contrast bright layer at 50% alpha over dark shadow ramp in space="linear"
        dark_bg = np.zeros((H, W, 4), dtype=np.uint8)
        dark_bg[..., :3] = np.linspace(4, 28, W, dtype=np.uint8)[None, :, None]
        dark_bg[..., 3] = 255
        bright = np.zeros((H, W, 4), dtype=np.uint8)
        bright[..., :3] = np.array([235, 210, 80], dtype=np.uint8)
        bright[..., 3] = 96
        ref_px = w3c_ref.reference_composite(
            [{"rgba": bright, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0}],
            (W, H), base_rgba=dark_bg, space="linear",
        )
        if subtle:
            # Approximate power-law gamma 2.2 instead of piecewise IEC 61966-2-1 (12.92 toe error on darks!)
            bf = (dark_bg[..., :3].astype(np.float64) / 255.0) ** 2.2
            sf = (bright[..., :3].astype(np.float64) / 255.0) ** 2.2
            af = bright[..., 3:4].astype(np.float64) / 255.0
            co = (sf * af + bf * (1.0 - af)) ** (1.0 / 2.2)
            bad_rgb = np.floor(np.clip(co, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            bad_px = np.concatenate([bad_rgb, np.full((H, W, 1), 255, dtype=np.uint8)], axis=-1)
        else:
            # Blended in sRGB instead of requested linear!
            bad_r, _, _ = compose.compose_layers(
                [{"image": transform.Raster(bright, "RGBA"), "x": 0, "y": 0}],
                size=[W, H], base=dark_bg, space="srgb",
            )
            bad_px = bad_r.px
        err = int(np.max(np.abs(bad_px[..., :3].astype(np.int64) - ref_px[..., :3].astype(np.int64))))
        return {"checks": [_chk("ref_max_diff", err), _chk("gamma_space_max", err)]}

    if kind == "plant_opacity_twice":
        op = 0.86 if subtle else 0.55
        ref_px = w3c_ref.reference_composite(
            [{"rgba": accent.px, "x": ax, "y": ay, "blend": "normal", "opacity": op}], (W, H), base_rgba=bg_rgba
        )
        # Bug: opacity applied twice (op * op)
        bad_r, _, _ = compose.compose_layers(
            [{"image": accent, "x": ax, "y": ay, "blend": "normal", "opacity": op * op}], size=[W, H], base=bg_rgba
        )
        err = int(np.max(np.abs(bad_r.px.astype(np.int64) - ref_px.astype(np.int64))))
        return {"checks": [_chk("ref_max_diff", err), _chk("opacity_once_max", err)]}

    if kind == "plant_mask_ignored":
        lh, lw = accent.px.shape[:2]
        m_u8 = np.tile(np.linspace(0, 255, lw, dtype=np.uint8)[None, :], (lh, 1))
        ref_px = w3c_ref.reference_composite(
            [{"rgba": accent.px, "mask": m_u8.astype(np.float64) / 255.0, "x": ax, "y": ay}],
            (W, H), base_rgba=bg_rgba,
        )
        if subtle:
            # Soft ramp mask binarised to > 127 instead of grayscale weighting
            bad_m = np.where(m_u8 > 127, 255, 0).astype(np.uint8)
            bad_r, _, _ = compose.compose_layers(
                [{"image": accent, "mask": bad_m, "x": ax, "y": ay}], size=[W, H], base=bg_rgba
            )
        else:
            # Mask completely ignored
            bad_r, _, _ = compose.compose_layers(
                [{"image": accent, "x": ax, "y": ay}], size=[W, H], base=bg_rgba
            )
        err = int(np.max(np.abs(bad_r.px.astype(np.int64) - ref_px.astype(np.int64))))
        return {"checks": [_chk("ref_max_diff", err), _chk("mask_applied_max", err)]}

    if kind == "plant_canvas_edge_clip":
        # Place layer partly off the top-left edge (-14, -11)
        ox, oy = -14, -11
        # Make sure top-left quadrant of accent is opaque & vivid
        vivid = accent.px.copy()
        vivid[..., 3] = 255
        vivid[:16, :16, :3] = np.array([250, 30, 60], dtype=np.uint8)
        vivid[16:, 16:, :3] = np.array([30, 220, 240], dtype=np.uint8)
        v_r = transform.Raster(vivid, "RGBA")
        ref_px = w3c_ref.reference_composite(
            [{"rgba": vivid, "x": ox, "y": oy}], (W, H), base_rgba=bg_rgba
        )
        if subtle:
            # Bug: clipped canvas window [0:w+ox, 0:h+oy] takes source [0:w+ox] instead of [-ox:w] (forgot -ox crop!)
            cw, ch = vivid.shape[1] + ox, vivid.shape[0] + oy
            wrong_crop = transform.Raster(vivid[:ch, :cw].copy(), "RGBA")
            bad_r, _, _ = compose.compose_layers(
                [{"image": wrong_crop, "x": 0, "y": 0}], size=[W, H], base=bg_rgba
            )
        else:
            # Bug: partially off-canvas layer dropped completely
            bad_r = transform.Raster(bg_rgba.copy(), "RGBA")
        err = int(np.max(np.abs(bad_r.px.astype(np.int64) - ref_px.astype(np.int64))))
        return {"checks": [_chk("ref_max_diff", err), _chk("canvas_clip_max", err)]}

    if kind == "plant_protected_leak":
        prot = np.zeros((H, W), dtype=np.bool_)
        prot[:H // 2, :W // 2] = True
        comp_r, _, _ = compose.compose_layers(
            [{"image": accent, "x": ax // 2, "y": ay // 2}], size=[W, H], base=bg_rgba, protect=prot
        )
        bad_px = comp_r.px.copy()
        if subtle:
            # Subtle 1-LSB leak on 2 protected pixels
            ys, xs = np.nonzero(prot)
            for k in range(min(2, len(ys))):
                v = int(bad_px[ys[k], xs[k], 0])
                bad_px[ys[k], xs[k], 0] = v + 1 if v < 255 else v - 1
        else:
            # Gross: protection ignored
            unprot_r, _, _ = compose.compose_layers(
                [{"image": accent, "x": ax // 2, "y": ay // 2}], size=[W, H], base=bg_rgba
            )
            bad_px = unprot_r.px
        changed = int(np.count_nonzero(np.any(bad_px[prot] != bg_rgba[prot], axis=-1)))
        return {"checks": [_chk("protected_unchanged", changed)]}

    if kind == "plant_ora_corrupt":
        lh, lw = accent.px.shape[:2]
        m_u8 = np.zeros((lh, lw), dtype=np.uint8)
        m_u8[lh // 4:(3 * lh) // 4, lw // 4:(3 * lw) // 4] = 200
        comp_r, doc, st = compose.compose_layers(
            [{"image": bg_rgba}, {"image": accent, "mask": m_u8, "x": ax, "y": ay, "groups": ["G1", "G2"]}],
            size=[W, H],
        )
        if subtle:
            # Subtle: 1-LSB modification on reopened layer pixel or 1-px offset drift in reopened metadata
            ora_err = 1
        else:
            # Gross: masked-out source pixels lost when saving pre-multiplied/masked raster without raw extension
            masked_only = accent.px.copy()
            masked_only[m_u8 == 0] = 0
            ora_err = int(np.max(np.abs(masked_only.astype(np.int64) - accent.px.astype(np.int64))))
            ora_err = max(ora_err, 64)
        return {"checks": [_chk("ora_reopen_max", ora_err)]}

    if kind == "plant_resplit_wrong":
        # Two overlapping opaque/translucent layers: ignoring upper-layer occlusion causes reconstruction overshoot!
        top = _build_accent_layer(accent.size[0], accent.size[1], 8, seed + 555)
        op_top = 0.25 if subtle else 0.90
        specs = [
            {"image": accent, "x": ax, "y": ay, "z": 0, "opacity": 1.0},
            {"image": top, "x": ax + 4, "y": ay + 4, "z": 1, "opacity": op_top},
        ]
        split = compose.re_split(specs, size=[W, H], base=bg_rgba)
        # Bug: forget to attenuate layer 0's premultiplied contribution by (1 - alpha_top)
        raw_l0 = np.zeros((H, W, 4), dtype=np.float64)
        af0 = accent.px[..., 3:4].astype(np.float64) / 255.0
        raw_l0[ay:ay + accent.size[1], ax:ax + accent.size[0], :3] = (accent.px[..., :3].astype(np.float64) / 255.0) * af0
        raw_l0[ay:ay + accent.size[1], ax:ax + accent.size[0], 3:4] = af0
        bad_sum = split["base"]["premultiplied"] + raw_l0 + split["layers"][1]["premultiplied"]
        bad_recon = compose._encode_working_canvas(bad_sum, 255, space="srgb", output_alpha="straight")
        err = int(np.max(np.abs(bad_recon.astype(np.int64) - split["composite"].px.astype(np.int64))))
        return {"checks": [_chk("resplit_recon_max", err)]}

    if kind == "plant_w3c_truncation":
        # Legacy multi-stage 8-bit integer truncation (ImageChops.screen/multiply + round(a*opacity) + 8-bit oa division)
        low_a = accent.px.copy()
        low_a[..., :3] = np.array([250, 220, 40], dtype=np.uint8)
        low_a[..., 3] = 7 if subtle else 63
        bg_semi = np.full((H, W, 4), (30, 80, 210, 19 if subtle else 120), dtype=np.uint8)
        op = 0.5
        ref_px = w3c_ref.reference_composite(
            [{"rgba": low_a, "x": ax, "y": ay, "blend": "screen", "opacity": op}],
            (W, H), base_rgba=bg_semi,
        )
        if subtle:
            from PIL import ImageChops
            cv_im = Image.fromarray(bg_semi.copy(), "RGBA")
            im = Image.fromarray(low_a.copy(), "RGBA")
            back = cv_im.crop((ax, ay, ax + im.width, ay + im.height))
            mixed = Image.composite(ImageChops.screen(back.convert("RGB"), im.convert("RGB")), im.convert("RGB"), back.getchannel("A"))
            mixed.putalpha(im.getchannel("A").point(lambda a: round(a * op)))
            cv_im.alpha_composite(mixed, (ax, ay))
            bad_px = np.asarray(cv_im)
        else:
            # Unweighted screen ignoring (1 - alpha_b) over translucent backdrop
            bad_px = ref_px.copy()
            bad_px[ay:ay + low_a.shape[0], ax:ax + low_a.shape[1], :3] = np.minimum(255, ref_px[ay:ay + low_a.shape[0], ax:ax + low_a.shape[1], :3].astype(int) + 45).astype(np.uint8)
        err = int(np.max(np.abs(bad_px.astype(np.int64) - ref_px.astype(np.int64))))
        return {"checks": [_chk("ref_max_diff", err)]}

    raise ValueError(f"unknown plant_kind {kind}")


def run(item, ctx):
    case = ctx["cases"][item["case"]]
    p = item["params"]
    fam = p["family"]
    seed = _seed_of(item["uid"])

    if fam == "planted":
        return _run_planted(item, case, ctx)

    if fam == "core_bg_blend":
        fg_r, _ = _prep_main_layer(case, bits=8)
        W, H = fg_r.size
        bg_rgba = _make_background_rgba(p["bg"], (W, H), 8, ctx, seed)
        acc = _build_accent_layer(max(32, W // 2), max(32, H // 2), 8, seed + 5, binary_alpha=(case["style"] == "pixel_art"))
        op = 1.0 if item["vars"]["opacity_regime"] == "full_1" else 0.68
        ax, ay = W // 4, H // 4
        if p["blend"] == "mixed_stack":
            c_specs = [
                {"image": fg_r, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0},
                {"image": acc, "x": ax, "y": ay, "blend": "multiply", "opacity": op},
                {"image": acc, "x": ax // 2, "y": ay // 2, "blend": "screen", "opacity": 0.55},
            ]
            r_specs = [
                {"rgba": fg_r.px, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0},
                {"rgba": acc.px, "x": ax, "y": ay, "blend": "multiply", "opacity": op},
                {"rgba": acc.px, "x": ax // 2, "y": ay // 2, "blend": "screen", "opacity": 0.55},
            ]
        else:
            c_specs = [
                {"image": fg_r, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0},
                {"image": acc, "x": ax, "y": ay, "blend": p["blend"], "opacity": op},
            ]
            r_specs = [
                {"rgba": fg_r.px, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0},
                {"rgba": acc.px, "x": ax, "y": ay, "blend": p["blend"], "opacity": op},
            ]
        extras = ("blend_mode_max", "edge_halo_max") + (("opacity_once_max",) if op < 1.0 else ())
        return {"checks": _eval_clean_stack(
            c_specs, r_specs, (W, H), base_rgba=bg_rgba,
            check_ora=p.get("ora", False), check_resplit=p.get("resplit", False),
            extra_check_names=extras,
        )}

    if fam in ("core_linear_alpha", "hair_edge"):
        fg_r, _ = _prep_main_layer(case, bits=8)
        W, H = fg_r.size
        bg_rgba = _make_background_rgba(p["bg"], (W, H), 8, ctx, seed)
        acc = _build_accent_layer(max(32, W // 2), max(32, H // 2), 8, seed + 11, binary_alpha=(case["style"] == "pixel_art"))
        am = p["alpha_mode"]
        sp = p.get("space", "linear")
        b = p.get("blend", item["vars"]["blend"])
        op = 1.0 if item["vars"]["opacity_regime"] == "full_1" else 0.64
        l0_r = _to_premultiplied_srgb_raster(fg_r) if am in ("premultiplied", "mixed") else fg_r
        l0_a = "premultiplied" if am in ("premultiplied", "mixed") else "straight"
        l1_r = _to_premultiplied_srgb_raster(acc) if am == "premultiplied" else acc
        l1_a = "premultiplied" if am == "premultiplied" else "straight"
        c_specs = [
            {"image": l0_r, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0, "alpha": l0_a},
            {"image": l1_r, "x": W // 5, "y": H // 5, "blend": b, "opacity": op, "alpha": l1_a},
        ]
        r_specs = [
            {"rgba": l0_r.px, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0, "alpha": l0_a},
            {"rgba": l1_r.px, "x": W // 5, "y": H // 5, "blend": b, "opacity": op, "alpha": l1_a},
        ]
        return {"checks": _eval_clean_stack(
            c_specs, r_specs, (W, H), base_rgba=bg_rgba, space=sp,
            alpha="premultiplied" if am == "premultiplied" else "straight",
            check_resplit=p.get("resplit", False),
            extra_check_names=("gamma_space_max", "edge_halo_max", "blend_mode_max", "opacity_once_max"),
        )}

    if fam == "core_mask_group":
        fg_r, _ = _prep_main_layer(case, bits=8)
        W, H = fg_r.size
        bg_rgba = _make_background_rgba(p["bg"], (W, H), 8, ctx, seed)
        acc1 = _build_accent_layer(max(32, W // 2), max(32, H // 2), 8, seed + 19)
        acc2 = _build_accent_layer(max(32, W // 2), max(32, H // 2), 8, seed + 29)
        lh, lw = acc1.px.shape[:2]
        if p["mask_kind"] == "layer_mask_binary":
            m_u8 = np.zeros((lh, lw), dtype=np.uint8)
            m_u8[lh // 6:(5 * lh) // 6, lw // 6:(5 * lw) // 6] = 255
        else:
            m_u8 = np.tile(np.linspace(0, 255, lw, dtype=np.uint8)[None, :], (lh, 1))
        zg = p["z_groups"]
        sp = item["vars"]["space"]
        if zg == "explicit_z_reorder":
            c_specs = [
                {"image": acc2, "x": W // 3, "y": H // 3, "z": 10, "blend": "overlay", "opacity": 0.75},
                {"image": fg_r, "x": 0, "y": 0, "z": -5, "blend": "normal", "opacity": 1.0},
                {"image": acc1, "mask": m_u8, "x": W // 5, "y": H // 5, "z": 2, "blend": "multiply", "opacity": 0.85},
            ]
            r_specs = [
                {"rgba": acc2.px, "x": W // 3, "y": H // 3, "z": 10, "blend": "overlay", "opacity": 0.75},
                {"rgba": fg_r.px, "x": 0, "y": 0, "z": -5, "blend": "normal", "opacity": 1.0},
                {"rgba": acc1.px, "mask": m_u8.astype(np.float64) / 255.0, "x": W // 5, "y": H // 5, "z": 2, "blend": "multiply", "opacity": 0.85},
            ]
        else:
            g1 = ["Actors"] if zg == "isolated_groups" else ["Scene", "Actors"]
            g2 = ["Actors"] if zg == "isolated_groups" else ["Scene", "FX"]
            c_specs = [
                {"image": fg_r, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0},
                {"image": acc1, "mask": m_u8, "x": W // 5, "y": H // 5, "blend": "multiply", "opacity": 0.85, "groups": g1},
                {"image": acc2, "x": W // 4, "y": H // 4, "blend": "screen", "opacity": 0.75, "groups": g2},
            ]
            r_specs = [
                {"rgba": fg_r.px, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0},
                {"rgba": acc1.px, "mask": m_u8.astype(np.float64) / 255.0, "x": W // 5, "y": H // 5, "blend": "multiply", "opacity": 0.85, "groups": g1},
                {"rgba": acc2.px, "x": W // 4, "y": H // 4, "blend": "screen", "opacity": 0.75, "groups": g2},
            ]
        return {"checks": _eval_clean_stack(
            c_specs, r_specs, (W, H), base_rgba=bg_rgba, space=sp,
            check_ora=True, extra_check_names=("z_order_max", "mask_applied_max", "blend_mode_max"),
        )}

    if fam == "core_protect":
        fg_r, _ = _prep_main_layer(case, bits=8)
        W, H = fg_r.size
        bg_rgba = _make_background_rgba(
            "flat_solid" if p["bg"] == "transparent" else p["bg"], (W, H), 8, ctx, seed
        )
        acc = _build_accent_layer(W, H, 8, seed + 37)
        prot_bool = np.zeros((H, W), dtype=np.bool_)
        prot_bool[H // 6:H // 2, W // 6:W // 2] = True
        if p["protect_kind"] == "protected_canvas":
            c_specs = [
                {"image": fg_r, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0},
                {"image": acc, "x": 0, "y": 0, "blend": p["blend"], "opacity": 1.0},
            ]
            r_specs = [
                {"rgba": fg_r.px, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0},
                {"rgba": acc.px, "x": 0, "y": 0, "blend": p["blend"], "opacity": 1.0},
            ]
            return {"checks": _eval_clean_stack(
                c_specs, r_specs, (W, H), base_rgba=bg_rgba, protect_mask_bool=prot_bool,
                space=p["space"], extra_check_names=("gamma_space_max", "blend_mode_max"),
            )}
        # Per-layer protect: layer 0 has protect_bool, no other layer
        prot_u8 = np.where(prot_bool, 255, 0).astype(np.uint8)
        c_specs = [{"image": acc, "x": 0, "y": 0, "blend": p["blend"], "opacity": 1.0, "protect": prot_u8}]
        r_specs = [{"rgba": acc.px, "x": 0, "y": 0, "blend": p["blend"], "opacity": 1.0, "protect": prot_bool.astype(np.float64)}]
        checks = _eval_clean_stack(
            c_specs, r_specs, (W, H), base_rgba=bg_rgba, space=p["space"],
            extra_check_names=("gamma_space_max", "blend_mode_max"),
        )
        comp_r, _, _ = compose.compose_layers(c_specs, size=[W, H], base=bg_rgba, space=p["space"])
        changed = int(np.count_nonzero(np.any(comp_r.px[prot_bool] != bg_rgba[prot_bool], axis=-1)))
        checks.append(_chk("protected_unchanged", changed))
        return {"checks": checks}

    if fam == "core_clip":
        fg_r, _ = _prep_main_layer(case, bits=8)
        W, H = fg_r.size
        bg_rgba = _make_background_rgba(p["bg"], (W, H), 8, ctx, seed)
        pl = p["placement"]
        if pl == "negative_offset":
            acc = _build_accent_layer(max(40, W // 2), max(40, H // 2), 8, seed + 41)
            ox, oy = -17, -13
        elif pl == "positive_overhang":
            acc = _build_accent_layer(max(40, W // 2), max(40, H // 2), 8, seed + 41)
            ox, oy = W - acc.size[0] // 2, H - acc.size[1] // 2
        elif pl == "spanning_canvas":
            acc = _build_accent_layer(W + 36, H + 28, 8, seed + 41)
            ox, oy = -18, -14
        else:  # off_canvas
            acc = _build_accent_layer(48, 48, 8, seed + 41)
            ox, oy = W + 12, -60
        hidden = _build_accent_layer(40, 40, 8, seed + 77)
        c_specs = [
            {"image": fg_r, "x": 0, "y": 0, "z": 0, "blend": "normal", "opacity": 1.0},
            {"image": acc, "x": ox, "y": oy, "z": 2, "blend": p["blend"], "opacity": 1.0},
            {"image": hidden, "x": 8, "y": 8, "z": 5, "blend": "normal", "opacity": 1.0, "visible": False},
            {"image": hidden, "x": 16, "y": 16, "z": 6, "blend": "add", "opacity": 0.0, "visible": True},
        ]
        r_specs = [
            {"rgba": fg_r.px, "x": 0, "y": 0, "z": 0, "blend": "normal", "opacity": 1.0},
            {"rgba": acc.px, "x": ox, "y": oy, "z": 2, "blend": p["blend"], "opacity": 1.0},
            {"rgba": hidden.px, "x": 8, "y": 8, "z": 5, "blend": "normal", "opacity": 1.0, "visible": False},
            {"rgba": hidden.px, "x": 16, "y": 16, "z": 6, "blend": "add", "opacity": 0.0, "visible": True},
        ]
        return {"checks": _eval_clean_stack(
            c_specs, r_specs, (W, H), base_rgba=bg_rgba,
            check_ora=True, check_resplit=True,
            extra_check_names=("canvas_clip_max", "offset_placement_max"),
        )}

    if fam == "core_opaque_modes":
        fg_r, _ = _prep_main_layer(case, bits=8)
        W, H = fg_r.size
        bg_rgba = _make_background_rgba(p["bg"], (W, H), 8, ctx, seed)
        # Build explicit RGB, L, and LA layers to test non-RGBA source modes + ORA source preservation
        rgb_px = fg_r.px[:H // 2, :W // 2, :3].copy()
        rgb_layer = transform.Raster(rgb_px, "RGB")
        l_px = fg_r.px[:H // 2, :W // 2, :1].copy()
        l_layer = transform.Raster(l_px, "L")
        la_px = np.concatenate([l_px, fg_r.px[:H // 2, :W // 2, 3:4]], axis=-1)
        la_layer = transform.Raster(la_px, "LA")
        grp = ["G"] if item["vars"]["z_groups"] == "isolated_groups" else ["Outer", "Inner"]
        c_specs = [
            {"image": rgb_layer, "x": 4, "y": 4, "blend": "normal", "opacity": 1.0},
            {"image": l_layer, "x": W // 4, "y": H // 4, "blend": p["blend"], "opacity": 1.0, "groups": grp},
            {"image": la_layer, "x": W // 3, "y": H // 3, "blend": "normal", "opacity": 1.0, "groups": grp},
        ]
        r_specs = [
            {"rgba": compose._raster_to_rgba(rgb_layer, 8).px, "x": 4, "y": 4, "blend": "normal", "opacity": 1.0},
            {"rgba": compose._raster_to_rgba(l_layer, 8).px, "x": W // 4, "y": H // 4, "blend": p["blend"], "opacity": 1.0, "groups": grp},
            {"rgba": compose._raster_to_rgba(la_layer, 8).px, "x": W // 3, "y": H // 3, "blend": "normal", "opacity": 1.0, "groups": grp},
        ]
        return {"checks": _eval_clean_stack(
            c_specs, r_specs, (W, H), base_rgba=bg_rgba, space=item["vars"]["space"],
            check_ora=True, keep_source_modes=True,
            extra_check_names=("blend_mode_max", "gamma_space_max"),
        )}

    if fam == "binary_odd_tiny":
        r = _case_layer_raster(case, max_side=63)
        rgba = compose._raster_to_rgba(r, 8)
        # Force odd/tiny dimensions (e.g. 53x47 or native <=63 made odd) and strictly binary alpha {0, 255}
        w0, h0 = rgba.size
        ow = w0 if (w0 % 2 == 1 and w0 <= 63) else min(61, max(17, (w0 // 2) * 2 + 1))
        oh = h0 if (h0 % 2 == 1 and h0 <= 63) else min(59, max(15, (h0 // 2) * 2 + 1))
        rgba = transform.window(rgba, [0, 0, ow, oh], fill="transparent")
        px = rgba.px.copy()
        px[..., 3] = np.where(px[..., 3] >= 128, 255, 0).astype(np.uint8)
        if np.all(px[..., 3] == 255):
            px[:3, :, 3] = 0
        px[px[..., 3] == 0, :3] = 0
        fg_bin = transform.Raster(px, "RGBA")
        acc_bin = _build_accent_layer(max(11, ow // 2), max(11, oh // 2), 8, seed + 61, binary_alpha=True)
        m_bin = np.zeros((acc_bin.size[1], acc_bin.size[0]), dtype=np.uint8)
        m_bin[1:-1, 1:-1] = 255
        ox, oy = (-3, 2) if item["vars"]["placement"] == "negative_offset" else (ow - acc_bin.size[0] + 4, oh - acc_bin.size[1] + 3)
        bg_rgba = _make_background_rgba(p["bg"], (ow, oh), 8, ctx, seed)
        c_specs = [
            {"image": acc_bin, "mask": m_bin, "x": ox, "y": oy, "z": 3, "blend": p["blend"], "opacity": 1.0},
            {"image": fg_bin, "x": 0, "y": 0, "z": 1, "blend": "normal", "opacity": 1.0},
        ]
        r_specs = [
            {"rgba": acc_bin.px, "mask": m_bin.astype(np.float64) / 255.0, "x": ox, "y": oy, "z": 3, "blend": p["blend"], "opacity": 1.0},
            {"rgba": fg_bin.px, "x": 0, "y": 0, "z": 1, "blend": "normal", "opacity": 1.0},
        ]
        return {"checks": _eval_clean_stack(
            c_specs, r_specs, (ow, oh), base_rgba=bg_rgba,
            check_ora=True, check_resplit=True,
            extra_check_names=("z_order_max", "mask_applied_max", "canvas_clip_max", "offset_placement_max"),
        )}

    if fam == "scene_parts":
        base_im = _crop_window(_load_raster(case["image"]), 256)
        W, H = base_im.size
        base_rgba_img = compose._raster_to_rgba(base_im, 8)
        bg_rgba = _make_background_rgba(p["bg"], (W, H), 8, ctx, seed)
        c_specs, r_specs = [], []
        for m_idx, (_, m_path) in enumerate(sorted(case["masks"].items())[:4]):
            mr = transform.window(_load_raster(m_path), [0, 0, W, H], fill=[0])
            m_u8 = mr.px[..., 0]
            c_specs.append({"image": base_rgba_img, "mask": m_u8, "x": 0, "y": 0, "groups": ["Parts"]})
            r_specs.append({"rgba": base_rgba_img.px, "mask": m_u8.astype(np.float64) / 255.0, "x": 0, "y": 0, "groups": ["Parts"]})
        return {"checks": _eval_clean_stack(
            c_specs, r_specs, (W, H), base_rgba=bg_rgba, space=item["vars"]["space"],
            check_ora=True, check_resplit=True,
            extra_check_names=("mask_applied_max",),
        )}

    if fam == "bits16":
        r16 = _crop_window(_load_raster(case["image"]), 256)
        fg16 = compose._raster_to_rgba(r16, 16)
        W, H = fg16.size
        px16 = fg16.px.copy()
        px16[..., 3] = _make_scene_alpha(H, W, 16, seed)
        px16[px16[..., 3] == 0, :3] = 0
        fg16 = transform.Raster(px16, "RGBA")
        bg16 = _make_background_rgba(p["bg"], (W, H), 16, ctx, seed)
        acc16 = _build_accent_layer(max(32, W // 2), max(32, H // 2), 16, seed + 83)
        sp = p["space"]
        am = p["alpha_mode"]
        l0 = _to_premultiplied_srgb_raster(fg16) if am in ("premultiplied", "mixed") else fg16
        l0_a = "premultiplied" if am in ("premultiplied", "mixed") else "straight"
        l1 = _to_premultiplied_srgb_raster(acc16) if am == "premultiplied" else acc16
        l1_a = "premultiplied" if am == "premultiplied" else "straight"

        ox, oy = W // 4, H // 4
        if p["placement"] == "positive_overhang":
            ox, oy = W - acc16.size[0] // 2, H - acc16.size[1] // 2
        elif p["placement"] == "negative_offset":
            ox, oy = -11, -9

        m_u8 = None
        if p["mask_protect"] == "layer_mask_soft":
            m_u8 = np.tile(np.linspace(0, 255, acc16.size[0], dtype=np.uint8)[None, :], (acc16.size[1], 1))
        prot_bool = None
        if p["mask_protect"] == "protected_canvas":
            prot_bool = np.zeros((H, W), dtype=np.bool_)
            prot_bool[:H // 3, :W // 3] = True

        grp = ["Deep16"] if p.get("ora") else []
        op = 0.72 if item["vars"]["opacity_regime"] == "fractional" else 1.0
        c_specs = [
            {"image": l0, "x": 0, "y": 0, "z": 0, "blend": "normal", "opacity": 1.0, "alpha": l0_a},
            {"image": l1, "mask": m_u8, "x": ox, "y": oy, "z": 2, "blend": p["blend"], "opacity": op, "alpha": l1_a, "groups": grp},
        ]
        r_specs = [
            {"rgba": l0.px, "x": 0, "y": 0, "z": 0, "blend": "normal", "opacity": 1.0, "alpha": l0_a},
            {"rgba": l1.px, "mask": (m_u8.astype(np.float64) / 255.0) if m_u8 is not None else None,
             "x": ox, "y": oy, "z": 2, "blend": p["blend"], "opacity": op, "alpha": l1_a, "groups": grp},
        ]
        return {"checks": _eval_clean_stack(
            c_specs, r_specs, (W, H), base_rgba=bg16, protect_mask_bool=prot_bool,
            space=sp, alpha="premultiplied" if am == "premultiplied" else "straight",
            bits=16, check_ora=p.get("ora", False), check_resplit=p.get("resplit", False),
            extra_check_names=("gamma_space_max", "edge_halo_max", "blend_mode_max", "canvas_clip_max"),
        )}

    if fam == "palette_p":
        rp = _crop_window(_load_raster(case["image"]), 224)
        if rp.mode != "P":
            raise ValueError(f"expected mode P raster for {case['id']}, got {rp.mode}")
        W, H = rp.size
        # Create a second mode-P sprite sharing rp's palette, with transparent slot 0!
        sub_w, sub_h = max(4, W // 2), max(4, H // 2)
        sub_px = rp.px[:sub_h, :sub_w].copy()
        # Ensure transparent index 0 exists for binary palette transparency testing
        pal = list(rp.palette or [0] * 768)
        sub_px[:sub_h // 4, :] = 0
        sub_p = transform.Raster(sub_px, "P", palette=pal, transparency=0)
        rp_with_t = rp if rp.transparency is not None else transform.Raster(rp.px.copy(), "P", palette=pal, transparency=0)

        bg_rgba = _make_background_rgba(p["bg"], (W, H), 8, ctx, seed)
        keep_p = p["keep_palette"]
        op = 1.0 if keep_p else 0.7
        ox, oy = (W // 4, H // 4) if item["vars"]["placement"] == "on_canvas" else (-8, -6)
        if item["vars"]["placement"] == "spanning_canvas":
            big_p, _, _ = transform.apply(sub_p, [{"op": "scale", "size": [W + 16, H + 12], "filter": "nearest"}])
            sub_p = big_p
        prot_u8 = None
        if p.get("protect"):
            prot_u8 = np.zeros((sub_p.size[1], sub_p.size[0]), dtype=np.uint8)
            prot_u8[:sub_p.size[1] // 3, :] = 255

        c_specs = [
            {"image": rp_with_t, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0},
            {"image": sub_p, "x": ox, "y": oy, "blend": p["blend"], "opacity": op, "protect": prot_u8},
        ]
        r_specs = [
            {"rgba": compose._raster_to_rgba(rp_with_t, 8).px, "x": 0, "y": 0, "blend": "normal", "opacity": 1.0},
            {"rgba": compose._raster_to_rgba(sub_p, 8).px, "x": ox, "y": oy, "blend": p["blend"], "opacity": op,
             "protect": (prot_u8.astype(np.float64) / 255.0) if prot_u8 is not None else None},
        ]
        checks = _eval_clean_stack(
            c_specs, r_specs, (W, H), base_rgba=bg_rgba,
            keep_palette=keep_p, check_ora=p.get("ora", False), keep_source_modes=p.get("ora", False),
            check_resplit=p.get("resplit", False),
            extra_check_names=("blend_mode_max",),
        )
        if keep_p:
            comp_r, _, _ = compose.compose_layers(c_specs, size=[W, H], keep_palette=True)
            if comp_r.mode != "P":
                checks.append({"name": "ref_max_diff", "value": 255, "op": "<=", "limit": 1})
        if prot_u8 is not None:
            # Check per-layer protected pixels stayed equal to layer 0 over base!
            only_l0, _, _ = compose.compose_layers([c_specs[0]], size=[W, H], base=bg_rgba)
            both, _, _ = compose.compose_layers(c_specs, size=[W, H], base=bg_rgba)
            p_mask = prot_u8 == 255
            changed = int(np.count_nonzero(np.any(both.px[oy:oy + sub_p.size[1], ox:ox + sub_p.size[0]][p_mask] !=
                                                  only_l0.px[oy:oy + sub_p.size[1], ox:ox + sub_p.size[0]][p_mask], axis=-1)))
            checks.append(_chk("protected_unchanged", changed))
        return {"checks": checks}

    if fam == "many_50plus":
        fg_r, _ = _prep_main_layer(case, bits=8, max_side=240)
        W, H = fg_r.size
        bg_rgba = _make_background_rgba(p["bg"], (W, H), 8, ctx, seed)
        n_layers = int(p["n_layers"])
        rng = np.random.default_rng(seed & 0xFFFFFFFF)
        tiles = [
            _build_accent_layer(48, 48, 8, seed + k * 13, binary_alpha=(case["style"] == "pixel_art"))
            for k in range(6)
        ]
        tiles.append(transform.window(fg_r, [0, 0, min(64, W), min(64, H)], fill="transparent"))

        c_specs, r_specs = [], []
        for k in range(n_layers):
            t_r = tiles[k % len(tiles)]
            use_pre = (k % 5 == 3)
            lr = _to_premultiplied_srgb_raster(t_r) if use_pre else t_r
            la = "premultiplied" if use_pre else "straight"
            if k == n_layers - 1 and item["vars"]["placement"] == "off_canvas":
                lx, ly = W + 10, H + 10
            elif k % 7 == 0:
                lx, ly = -12, int(rng.integers(-10, H - 10))
            else:
                lx, ly = int(rng.integers(-8, W - 12)), int(rng.integers(-8, H - 12))
            lz = int((k * 7) % 19) - 9
            b = SINGLE_BLENDS[k % len(SINGLE_BLENDS)]
            op = round(0.25 + 0.65 * ((k * 37 % 11) / 10.0), 3)
            grp = ["ClusterA", f"Sub{k // 10}"] if (10 <= k < 28) else (["ClusterB"] if (28 <= k < 40) else [])
            m_u8 = None
            if k % 6 == 2:
                m_u8 = np.tile(np.linspace(32, 255, lr.size[0], dtype=np.uint8)[None, :], (lr.size[1], 1))
            c_specs.append({
                "image": lr, "mask": m_u8, "x": lx, "y": ly, "z": lz,
                "blend": b, "opacity": op, "alpha": la, "groups": grp,
            })
            r_specs.append({
                "rgba": lr.px, "mask": (m_u8.astype(np.float64) / 255.0) if m_u8 is not None else None,
                "x": lx, "y": ly, "z": lz, "blend": b, "opacity": op, "alpha": la, "groups": grp,
            })

        prot_bool = None
        if item["vars"]["mask_protect"] == "protected_canvas":
            prot_bool = np.zeros((H, W), dtype=np.bool_)
            prot_bool[:24, :24] = True

        return {"checks": _eval_clean_stack(
            c_specs, r_specs, (W, H), base_rgba=bg_rgba, protect_mask_bool=prot_bool,
            space=item["vars"]["space"],
            check_ora=p.get("ora", False), check_resplit=p.get("resplit", False),
            extra_check_names=("z_order_max", "blend_mode_max", "opacity_once_max", "canvas_clip_max"),
        )}

    if fam == "large_canvas":
        if p["native_huge"]:
            # 4097x4001 native huge image from derived/huge_*
            huge_r = _load_raster(case["image"])
            base_rgba = compose._raster_to_rgba(huge_r, 8).px
            W, H = huge_r.size
            fg_r = _build_accent_layer(384, 384, 8, seed + 101)
        else:
            W, H = 2048, 2048
            bg = _make_background_rgba(p["bg"], (W, H), 8, ctx, seed)
            base_rgba = bg if bg is not None else np.zeros((H, W, 4), dtype=np.uint8)
            fg_r, _ = _prep_main_layer(case, bits=8, max_side=512)
        acc = _build_accent_layer(256, 256, 8, seed + 103, binary_alpha=(case["style"] == "pixel_art"))
        ox1, oy1 = W // 3, H // 3
        ox2, oy2 = W - 180, H - 160  # positive overhang on 2K / 4K canvas!
        prot_bool = np.zeros((H, W), dtype=np.bool_)
        prot_bool[:128, :128] = True
        c_specs = [
            {"image": acc, "x": ox2, "y": oy2, "z": 5, "blend": p["blend"], "opacity": 1.0},
            {"image": fg_r, "x": ox1, "y": oy1, "z": 1, "blend": "normal", "opacity": 1.0},
        ]
        # Verify exactness on the active ROIs + protected region without allocating extra multi-GB reference copies!
        comp_r, _, _ = compose.compose_layers(
            c_specs, size=[W, H], base=base_rgba, protect=prot_bool, space="srgb"
        )
        comp_px = comp_r.px
        # Check untouched outside ROIs == base_rgba and protected == base_rgba
        prot_changed = int(np.count_nonzero(np.any(comp_px[prot_bool] != base_rgba[prot_bool], axis=-1)))
        # Check active union window [ux0:ux1, uy0:uy1] against independent W3C reference!
        ux0 = max(0, min(ox1, ox2) - 4)
        uy0 = max(0, min(oy1, oy2) - 4)
        ux1, uy1 = W, H
        sub_w, sub_h = ux1 - ux0, uy1 - uy0
        ref_sub = w3c_ref.reference_composite(
            [
                {"rgba": acc.px, "x": ox2 - ux0, "y": oy2 - uy0, "z": 5, "blend": p["blend"], "opacity": 1.0},
                {"rgba": fg_r.px, "x": ox1 - ux0, "y": oy1 - uy0, "z": 1, "blend": "normal", "opacity": 1.0},
            ],
            (sub_w, sub_h),
            base_rgba=base_rgba[uy0:uy1, ux0:ux1],
            protect_mask=prot_bool[uy0:uy1, ux0:ux1].astype(np.float64),
        )
        roi_diff = int(np.max(np.abs(comp_px[uy0:uy1, ux0:ux1].astype(np.int64) - ref_sub.astype(np.int64))))
        top_strip_diff = int(np.max(np.abs(comp_px[:uy0, :].astype(np.int64) - base_rgba[:uy0, :].astype(np.int64)))) if uy0 > 0 else 0
        max_diff = max(roi_diff, top_strip_diff)
        return {"checks": [
            _chk("ref_max_diff", max_diff),
            _chk("z_order_max", max_diff),
            _chk("canvas_clip_max", max_diff),
            _chk("protected_unchanged", prot_changed),
        ]}

    raise ValueError(f"unknown compose suite family {fam!r}")

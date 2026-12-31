"""Exact answer-key set `layer_soft` for soft, translucent, thin and difficult edges.

Every element has exact unmixed straight foreground colour `F` (`uint8 (eh, ew, 3)`) and exact
opacity `alpha` (`uint8 (eh, ew)`), never estimated by a cutout model. Each element is placed at a
known integer position `[x, y, ew, eh]` over three backgrounds (`plain`, `busy`, `close`), so
`picture = round((alpha * foreground + (255 - alpha) * background) / 255)` holds with zero pixel error
across every pixel of `source.png` and matches `LayerSet.composite()` bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for p in (HERE, HERE.parent, ROOT / "tools/artpipe"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from checks import colour  # noqa: E402
import layerset  # noqa: E402
import soft_blender  # noqa: E402
import soft_elements  # noqa: E402

SET = "layer_soft"
CANVAS_SIZE = (512, 512)
EDGE_TYPES = (
    "hair_fur",
    "stems_wires",
    "lace_netting",
    "glass_liquid",
    "smoke_glow",
    "motion_blur",
    "soft_brush",
    "vector_aa",
    "pixel_art",
    "hard_outline",
)
STYLES = ("cel_anime", "painterly", "flat_vector", "pixel_art", "line_art", "toon_3d", "photoreal")
STYLE_SHORT = {
    "cel_anime": "cel",
    "painterly": "painterly",
    "flat_vector": "flat_vector",
    "pixel_art": "pixel_art",
    "line_art": "line_art",
    "toon_3d": "3d",
    "photoreal": "photo",
}
BACKGROUNDS = ("plain", "busy", "close")
BLOCKS = ["layers", "layerfill", "layerise", "layerfind", "layeredge", "layershadow", "layerorder", "cutout"]

LICENCE_PROCEDURAL = "CC0-1.0 (project procedural soft-edge answer key, eval/artpipe/blocks/layers/soft_elements.py)"
LICENCE_3D_PROC = "CC0-1.0 (project 3D Cycles transparent-film render; HDRI lighting from Poly Haven CC0-1.0)"
LICENCE_3D_KAYKIT = "CC0-1.0 (KayKit Adventurers Knight.glb / Mage.glb by Kay Lousberg, CC0 1.0, rendered with true 3D alpha)"
LICENCE_AKA = "CC BY 4.0 (Aka by seagetch, Inochi2D example models; https://github.com/Inochi2D/example-models)"
LICENCE_MIDORI = "CC BY 4.0 (Midori by seagetch, Inochi2D example models; https://github.com/Inochi2D/example-models)"


@dataclass(frozen=True)
class ElementSpec:
    id: str
    edge_type: str
    style: str
    source_kind: str          # "procedural" | "render_3d" | "licensed_transparent"
    builder: str
    seed: int
    holdout: bool
    subject: str = "object"
    params: tuple = ()
    licence: str = LICENCE_PROCEDURAL
    source_url: str = ""


# First 20 elements span ALL 10 edge types (2 each), ALL 7 styles, and ALL 3 source tiers.
# Full list has 66 elements (22 holdout = 33.3%), producing 66 x 3 = 198 composed test cases.
ELEMENT_SPECS: tuple[ElementSpec, ...] = (
    # ---- Batch 1: First 20 elements (60 cases) ----
    ElementSpec("e01_cel_hair_lock", "hair_fur", "cel_anime", "procedural", "hair_lock", 101, False),
    ElementSpec("e02_ccby_aka_hair", "hair_fur", "cel_anime", "licensed_transparent", "psd", 102, True,
                params=("aka_inochi2d/Aka.psd", ("Side Hair L", "Side Hair R", "Front Hair L2", "Front Hair R2",
                                                 "Front Hair L1", "Front Hair R1", "Front Hair C", "Front Hair C Light")),
                licence=LICENCE_AKA, source_url="https://github.com/Inochi2D/example-models/tree/cd95dd00ddff63b1f7d2b84a19914c3c70d05945"),
    ElementSpec("e03_line_fern_stems", "stems_wires", "line_art", "procedural", "botanical_stems", 103, False),
    ElementSpec("e04_vec_spoke_wheel", "stems_wires", "flat_vector", "procedural", "spoke_wheel_svg", 104, True),
    ElementSpec("e05_vec_floral_lace", "lace_netting", "flat_vector", "procedural", "floral_lace_svg", 105, False),
    ElementSpec("e06_line_hex_netting", "lace_netting", "line_art", "procedural", "woven_netting", 106, True),
    ElementSpec("e07_cel_potion_vial", "glass_liquid", "cel_anime", "procedural", "glass_vessel", 107, False),
    ElementSpec("e08_b3d_glass_goblet", "glass_liquid", "photoreal", "render_3d", "photo_glass_goblet", 108, False,
                licence=LICENCE_3D_PROC),
    ElementSpec("e09_paint_incense_smoke", "smoke_glow", "painterly", "procedural", "smoke_plume", 109, False),
    ElementSpec("e10_cel_arcane_flame", "smoke_glow", "cel_anime", "procedural", "smoke_plume", 110, True),
    ElementSpec("e11_cel_swing_blade", "motion_blur", "cel_anime", "procedural", "motion_swing_blade", 111, False),
    ElementSpec("e12_vec_spinning_prop", "motion_blur", "flat_vector", "procedural", "motion_spinning_prop", 112, True),
    ElementSpec("e13_paint_peony_bloom", "soft_brush", "painterly", "procedural", "brush_watercolour", 113, False),
    ElementSpec("e14_ccby_aka_soft_locks", "soft_brush", "cel_anime", "licensed_transparent", "psd", 114, False,
                params=("aka_inochi2d/Aka.psd", ("Back Side Hair", "Back Side Hair L1", "Back Side Hair R1")),
                licence=LICENCE_AKA, source_url="https://github.com/Inochi2D/example-models/tree/cd95dd00ddff63b1f7d2b84a19914c3c70d05945"),
    ElementSpec("e15_vec_compass_crest", "vector_aa", "flat_vector", "procedural", "svg_compass_crest", 115, False),
    ElementSpec("e16_vec_monstera_badge", "vector_aa", "flat_vector", "procedural", "svg_monstera_emblem", 116, True),
    ElementSpec("e17_pix_lantern", "pixel_art", "pixel_art", "procedural", "pix_alchemist_lantern", 117, False),
    ElementSpec("e18_pix_adult_ranger", "pixel_art", "pixel_art", "procedural", "pix_adult_ranger", 118, True, subject="character"),
    ElementSpec("e19_b3d_knight_hard", "hard_outline", "toon_3d", "render_3d", "toon_knight_hard", 119, False,
                subject="character", params=("harden_binary",), licence=LICENCE_3D_KAYKIT,
                source_url="https://kaylousberg.itch.io/kaykit-adventurers"),
    ElementSpec("e20_cel_adult_scholar_hard", "hard_outline", "cel_anime", "procedural", "hard_adult_scholar", 120, True, subject="character"),

    # ---- Batch 2: Remaining 46 elements (total 66 elements = 198 cases) ----
    # hair_fur (+5 -> 7)
    ElementSpec("e21_paint_fur_tail", "hair_fur", "painterly", "procedural", "fur_tail", 121, False),
    ElementSpec("e22_line_mane_tresses", "hair_fur", "line_art", "procedural", "hair_lock", 122, False),
    ElementSpec("e23_ccby_midori_ears_fur", "hair_fur", "painterly", "licensed_transparent", "psd", 123, False,
                params=("midori_inochi2d/Midori.psd", ("Tanuki: Ear L", "Tanuki: Ear R", "Back Side Hair L1", "Back Side Hair R1")),
                licence=LICENCE_MIDORI, source_url="https://github.com/Inochi2D/example-models/tree/cd95dd00ddff63b1f7d2b84a19914c3c70d05945"),
    ElementSpec("e24_b3d_photo_hair_tress", "hair_fur", "photoreal", "render_3d", "photo_hair_tress", 124, True,
                licence=LICENCE_3D_PROC),
    ElementSpec("e25_b3d_toon_plume_crest", "hair_fur", "toon_3d", "render_3d", "toon_plume_crest", 125, False,
                licence=LICENCE_3D_PROC),
    ElementSpec("e26_b3d_photo_fur_tuft", "hair_fur", "photoreal", "render_3d", "photo_fur_tuft", 126, False,
                licence=LICENCE_3D_PROC),

    # stems_wires (+5 -> 7)
    ElementSpec("e27_paint_berry_twigs", "stems_wires", "painterly", "procedural", "botanical_stems", 127, False),
    ElementSpec("e28_cel_antenna_mast", "stems_wires", "cel_anime", "procedural", "antenna_or_coil", 128, False),
    ElementSpec("e29_photo_copper_coil", "stems_wires", "photoreal", "procedural", "antenna_or_coil", 129, True),
    ElementSpec("e30_b3d_photo_pine_sprig", "stems_wires", "photoreal", "render_3d", "photo_pine_sprig", 130, False,
                licence=LICENCE_3D_PROC),
    ElementSpec("e31_b3d_toon_lantern_cage", "stems_wires", "toon_3d", "render_3d", "toon_lantern_cage", 131, False,
                licence=LICENCE_3D_PROC),

    # lace_netting (+5 -> 7)
    ElementSpec("e32_cel_gothic_collar", "lace_netting", "cel_anime", "procedural", "woven_netting", 132, False),
    ElementSpec("e33_paint_veil_drape", "lace_netting", "painterly", "procedural", "woven_netting", 133, False),
    ElementSpec("e34_photo_woven_sieve", "lace_netting", "photoreal", "procedural", "woven_netting", 134, False),
    ElementSpec("e35_b3d_photo_lace_fabric", "lace_netting", "photoreal", "render_3d", "photo_lace_fabric", 135, True,
                licence=LICENCE_3D_PROC),
    ElementSpec("e36_b3d_toon_lattice_buckler", "lace_netting", "toon_3d", "render_3d", "toon_lattice_buckler", 136, False,
                licence=LICENCE_3D_PROC),

    # glass_liquid (+5 -> 7)
    ElementSpec("e37_paint_water_splash", "glass_liquid", "painterly", "procedural", "glass_vessel", 137, False),
    ElementSpec("e38_vec_prism_beaker", "glass_liquid", "flat_vector", "procedural", "glass_vessel", 138, False),
    ElementSpec("e39_photo_soap_bubbles", "glass_liquid", "photoreal", "procedural", "glass_vessel", 139, True),
    ElementSpec("e40_line_ink_wash_jar", "glass_liquid", "line_art", "procedural", "glass_vessel", 140, True),
    ElementSpec("e41_b3d_toon_crystal_flask", "glass_liquid", "toon_3d", "render_3d", "toon_crystal_flask", 141, False,
                licence=LICENCE_3D_PROC),

    # smoke_glow (+5 -> 7)
    ElementSpec("e42_photo_campfire_plume", "smoke_glow", "photoreal", "procedural", "smoke_plume", 142, False),
    ElementSpec("e43_vec_neon_beacon", "smoke_glow", "flat_vector", "procedural", "neon_beacon", 143, False),
    ElementSpec("e44_paint_biolum_jelly", "smoke_glow", "painterly", "procedural", "jellyfish", 144, False),
    ElementSpec("e45_b3d_photo_volume_plume", "smoke_glow", "photoreal", "render_3d", "photo_volume_plume", 145, False,
                licence=LICENCE_3D_PROC),
    ElementSpec("e46_b3d_toon_mage_orb", "smoke_glow", "toon_3d", "render_3d", "toon_mage_orb", 146, True,
                subject="character", licence=LICENCE_3D_KAYKIT, source_url="https://kaylousberg.itch.io/kaykit-adventurers"),

    # motion_blur (+4 -> 6)
    ElementSpec("e47_paint_flying_arrow", "motion_blur", "painterly", "procedural", "motion_flying_arrow", 147, False),
    ElementSpec("e48_line_pendulum_clock", "motion_blur", "line_art", "procedural", "motion_pendulum", 148, False),
    ElementSpec("e49_b3d_photo_motion_gyro", "motion_blur", "photoreal", "render_3d", "photo_motion_gyro", 149, True,
                licence=LICENCE_3D_PROC),
    ElementSpec("e50_b3d_toon_spin_shuriken", "motion_blur", "toon_3d", "render_3d", "toon_spin_shuriken", 150, False,
                licence=LICENCE_3D_PROC),

    # soft_brush (+5 -> 7)
    ElementSpec("e51_paint_impasto_cloud", "soft_brush", "painterly", "procedural", "brush_impasto_cloud", 151, True),
    ElementSpec("e52_line_sumi_bamboo", "soft_brush", "line_art", "procedural", "brush_sumi_bamboo", 152, False),
    ElementSpec("e53_ccby_aka_foxtail", "soft_brush", "painterly", "licensed_transparent", "psd", 153, False,
                params=("aka_inochi2d/Aka.psd", ("Fox: Tail",)),
                licence=LICENCE_AKA, source_url="https://github.com/Inochi2D/example-models/tree/cd95dd00ddff63b1f7d2b84a19914c3c70d05945"),
    ElementSpec("e54_b3d_photo_feather_plume", "soft_brush", "photoreal", "render_3d", "photo_feather_plume", 154, False,
                licence=LICENCE_3D_PROC),
    ElementSpec("e55_b3d_toon_cloud_cluster", "soft_brush", "toon_3d", "render_3d", "toon_cloud_cluster", 155, True,
                licence=LICENCE_3D_PROC),

    # vector_aa (+4 -> 6)
    ElementSpec("e56_cel_clockwork_gear", "vector_aa", "cel_anime", "procedural", "svg_clockwork_gear", 156, False),
    ElementSpec("e57_line_artnouveau_tile", "vector_aa", "line_art", "procedural", "svg_artnouveau_tile", 157, False),
    ElementSpec("e58_ccby_aka_frill_ribbon", "vector_aa", "cel_anime", "licensed_transparent", "psd", 158, False,
                params=("aka_inochi2d/Aka.psd", ("Fox: Skirt Frill", "Fox: Ribbon")),
                licence=LICENCE_AKA, source_url="https://github.com/Inochi2D/example-models/tree/cd95dd00ddff63b1f7d2b84a19914c3c70d05945"),
    ElementSpec("e59_vec_adult_courier", "vector_aa", "flat_vector", "procedural", "svg_adult_courier", 159, True, subject="character"),

    # pixel_art (+4 -> 6)
    ElementSpec("e60_pix_crystal_cluster", "pixel_art", "pixel_art", "procedural", "pix_crystal_cluster", 160, False),
    ElementSpec("e61_pix_bonsai_tree", "pixel_art", "pixel_art", "procedural", "pix_bonsai_tree", 161, False),
    ElementSpec("e62_pix_feathered_wing", "pixel_art", "pixel_art", "procedural", "pix_feathered_wing", 162, False),
    ElementSpec("e63_pix_dither_cloak", "pixel_art", "pixel_art", "procedural", "pix_dither_cloak", 163, True),

    # hard_outline (+3 -> 5; let's include 4 -> 6 so every category has >= 6!)
    ElementSpec("e64_line_teapot_hard", "hard_outline", "line_art", "procedural", "hard_teapot", 164, False),
    ElementSpec("e65_vec_shield_hard", "hard_outline", "flat_vector", "procedural", "hard_heraldic_shield", 165, True),
    ElementSpec("e66_paint_amphora_hard", "hard_outline", "painterly", "procedural", "hard_amphora", 166, False),
    ElementSpec("e67_ccby_midori_collar_hard", "hard_outline", "cel_anime", "licensed_transparent", "psd_hard", 167, True,
                params=("midori_inochi2d/Midori.psd", ("Collar2", "Ribbon", "Collar Ribbon", "Collar")),
                licence=LICENCE_MIDORI, source_url="https://github.com/Inochi2D/example-models/tree/cd95dd00ddff63b1f7d2b84a19914c3c70d05945"),
)


# ---------------------------------------------------------------- EXACT COMPOSITING & RECOMPOSITION

def recompose_exact(fg_rgb: np.ndarray, alpha: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    """Exact 8-bit straight-alpha over opaque background:
    `picture = round((alpha * foreground + (255 - alpha) * background) / 255)` (uint8 HxWx3).
    Proven identical across all 256^3 triplets to W3C float64 `LayerSet.composite()`."""
    a = alpha.astype(np.uint32)[..., None]
    f = fg_rgb.astype(np.uint32)
    b = bg_rgb.astype(np.uint32)
    return ((a * f + (255 - a) * b + 127) // 255).astype(np.uint8)


def place_on_canvas(elem_fg: np.ndarray, elem_alpha: np.ndarray, position: list[int] | tuple[int, ...],
                    canvas_size: tuple[int, int] = CANVAS_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Place trimmed `(eh, ew)` element at `position = [x, y, ew, eh]` on a `(W, H)` canvas."""
    w, h = canvas_size
    x, y, ew, eh = (int(v) for v in position)
    if elem_alpha.shape != (eh, ew) or elem_fg.shape != (eh, ew, 3):
        raise ValueError(f"element shape {elem_fg.shape}/{elem_alpha.shape} != position {[x, y, ew, eh]}")
    if x < 0 or y < 0 or x + ew > w or y + eh > h:
        raise ValueError(f"position {[x, y, ew, eh]} out of canvas {[w, h]}")
    alpha_c = np.zeros((h, w), dtype=np.uint8)
    fg_c = np.zeros((h, w, 3), dtype=np.uint8)
    alpha_c[y:y + eh, x:x + ew] = elem_alpha
    fg_c[y:y + eh, x:x + ew] = elem_fg
    fg_c = soft_elements.bleed_rgb(fg_c, alpha_c)
    return fg_c, alpha_c


# ---------------------------------------------------------------- ELEMENT DISPATCH

def generate_element(spec: ElementSpec, *, cache_3d: Path, assets_home: Path | None = None,
                     rendered_3d: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return `(fg_rgb, alpha)` trimmed uint8 arrays for `spec`."""
    b = spec.builder
    if spec.source_kind == "render_3d":
        if rendered_3d and spec.id in rendered_3d:
            return rendered_3d[spec.id]
        job = {"id": spec.id, "kind": b, "seed": spec.seed, "harden_binary": "harden_binary" in spec.params}
        res = soft_blender.render_3d_batch([job], cache_3d, assets_home=assets_home)
        return res[spec.id]

    if spec.source_kind == "licensed_transparent":
        if assets_home is None:
            raise FileNotFoundError(f"{spec.id} requires --assets-home with data/artpipe/answer_keys")
        rig_file, layer_names = spec.params
        return soft_elements.extract_psd_element(
            rig_file, list(layer_names), assets_home=assets_home, max_side=352, harden_binary=(b == "psd_hard")
        )

    # Procedural 2D / SVG / shutter-integrated elements
    if b == "hair_lock":
        return soft_elements.build_hair_lock(spec.seed, spec.style)
    if b == "fur_tail":
        return soft_elements.build_fur_tail(spec.seed)
    if b == "botanical_stems":
        return soft_elements.build_botanical_stems(spec.seed, spec.style)
    if b == "spoke_wheel_svg":
        return soft_elements.build_spoke_wheel_svg(assets_home=assets_home)
    if b == "antenna_or_coil":
        return soft_elements.build_antenna_or_coil(spec.seed, spec.style)
    if b == "floral_lace_svg":
        return soft_elements.build_floral_lace_svg(assets_home=assets_home)
    if b == "woven_netting":
        return soft_elements.build_woven_netting(spec.seed, spec.style)
    if b == "glass_vessel":
        return soft_elements.build_glass_vessel(spec.seed, spec.style)
    if b == "smoke_plume":
        return soft_elements.build_smoke_or_glow(spec.seed, spec.style, "plume")
    if b == "neon_beacon":
        return soft_elements.build_smoke_or_glow(spec.seed, spec.style, "neon_beacon")
    if b == "jellyfish":
        return soft_elements.build_smoke_or_glow(spec.seed, spec.style, "jellyfish")
    if b.startswith("motion_"):
        return soft_elements.build_motion_blur(spec.seed, b.removeprefix("motion_"))
    if b == "brush_watercolour":
        return soft_elements.build_soft_brush(spec.seed, "watercolour_bloom")
    if b == "brush_impasto_cloud":
        return soft_elements.build_soft_brush(spec.seed, "impasto_cloud")
    if b == "brush_sumi_bamboo":
        return soft_elements.build_soft_brush(spec.seed, "sumi_bamboo")
    if b.startswith("svg_"):
        return soft_elements.build_vector_svg(b.removeprefix("svg_"), assets_home=assets_home)
    if b.startswith("pix_"):
        return soft_elements.build_pixel_art(spec.seed, b.removeprefix("pix_"))
    if b.startswith("hard_"):
        return soft_elements.build_hard_outline(spec.seed, b.removeprefix("hard_"))
    raise ValueError(f"unknown element builder {b!r}")


# ---------------------------------------------------------------- BACKGROUNDS (PLAIN, BUSY, CLOSE)

_BG_SOURCE_CACHE: dict[str, np.ndarray] = {}


def _load_real_bg_pool(style: str, assets_home: Path | None) -> list[tuple[np.ndarray, str]]:
    """Load real CC0 photographic HDRIs or CC0 Met Open Access landscapes when staged locally."""
    if assets_home is None:
        return []
    home = Path(assets_home)
    out = []
    if style == "photoreal":
        for hdr_name in ("kiara_1_dawn.hdr", "venice_sunset.hdr"):
            key = f"hdr:{home / hdr_name}"
            p = home / "data/artpipe/corpus/sources" / hdr_name
            if key not in _BG_SOURCE_CACHE and p.is_file():
                bgr = cv2.imread(str(p), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = np.maximum(bgr[..., ::-1], 0.0)
                    mapped = rgb / (1.0 + 0.65 * rgb)
                    srgb = np.where(mapped <= 0.0031308, 12.92 * mapped, 1.055 * np.power(np.maximum(mapped, 1e-12), 1.0 / 2.4) - 0.055)
                    _BG_SOURCE_CACHE[key] = np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)
            if key in _BG_SOURCE_CACHE:
                out.append((_BG_SOURCE_CACHE[key], f"Poly Haven CC0-1.0 ({hdr_name})"))
    elif style in ("painterly", "line_art"):
        pairs = (
            [("painterly_met435684/DP-23285-001.jpg", "Met Open Access CC0 (435684)"),
             ("painterly_met435737/DP-409-001.jpg", "Met Open Access CC0 (435737)")]
            if style == "painterly" else
            [("line_art_met348461/DP875191.jpg", "Met Open Access CC0 (348461)"),
             ("line_art_met368204/DP824236.jpg", "Met Open Access CC0 (368204)")]
        )
        for rel, label in pairs:
            key = f"met:{home / rel}"
            p = home / "data/artpipe/shipset_fetch" / rel
            if key not in _BG_SOURCE_CACHE and p.is_file():
                with Image.open(p) as im:
                    im_s = im.convert("RGB")
                    scale = 1024.0 / max(im_s.size)
                    im_s = im_s.resize((max(520, round(im_s.width * scale)), max(520, round(im_s.height * scale))),
                                       Image.Resampling.LANCZOS)
                    _BG_SOURCE_CACHE[key] = np.asarray(im_s, dtype=np.uint8)
            if key in _BG_SOURCE_CACHE:
                out.append((_BG_SOURCE_CACHE[key], label))
    return out


def _edge_foreground_colours(elem_fg: np.ndarray, elem_alpha: np.ndarray) -> np.ndarray:
    """Sample foreground RGB along the element's fractional or outer boundary band."""
    frac = (elem_alpha > 0) & (elem_alpha < 255)
    if frac.sum() >= 32:
        return elem_fg[frac]
    solid = elem_alpha > 0
    rim = solid & ~ndimage.binary_erosion(solid, iterations=2, border_value=0)
    if rim.any():
        return elem_fg[rim]
    return elem_fg[solid]


def make_background(kind: str, style: str, elem_fg: np.ndarray, elem_alpha: np.ndarray,
                    position: list[int], canvas_size: tuple[int, int], seed: int,
                    *, assets_home: Path | None = None) -> tuple[np.ndarray, dict]:
    """Build `(bg_rgb, meta)` of shape `(H, W, 3)` uint8 for `kind in ('plain', 'busy', 'close')`."""
    rng = np.random.default_rng(seed)
    w, h = canvas_size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    edge_cols = _edge_foreground_colours(elem_fg, elem_alpha).astype(np.float64)
    mean_fg = edge_cols.mean(axis=0)
    luma_fg = 0.299 * mean_fg[0] + 0.587 * mean_fg[1] + 0.114 * mean_fg[2]

    if kind == "plain":
        # High-contrast complementary studio/paper backdrop so edge halos & unmixing errors stand out clearly
        comp = 255.0 - mean_fg
        if abs((0.299 * comp[0] + 0.587 * comp[1] + 0.114 * comp[2]) - luma_fg) < 85.0:
            target = np.array([236.0, 234.0, 228.0]) if luma_fg < 128.0 else np.array([34.0, 38.0, 48.0])
            base = 0.35 * comp + 0.65 * target
        else:
            base = 0.55 * comp + (np.array([105.0, 104.0, 100.0]) if luma_fg < 128 else np.array([18.0, 20.0, 26.0]))
        base = np.clip(base, 18.0, 242.0)
        if style == "pixel_art":
            bg = np.broadcast_to(np.rint(base).astype(np.uint8)[None, None, :], (h, w, 3)).copy()
        else:
            vig = 1.0 - 0.04 * (((xx - w * 0.5) / (w * 0.6)) ** 2 + ((yy - h * 0.45) / (h * 0.6)) ** 2)
            grad = (yy / max(h - 1, 1) - 0.5) * 6.0
            bg = np.clip(np.rint(base[None, None, :] * vig[..., None] + grad[..., None]), 0, 255).astype(np.uint8)
        return bg, {"kind": "plain", "source": "procedural_studio"}

    if kind == "close":
        # Camouflage backdrop close in hue and lightness to the element's edge foreground (~14-24 levels away)
        n1 = soft_elements.fbm_noise(h, w, rng, octaves=4, base_scale=36)
        n2 = soft_elements.fbm_noise(h, w, rng, octaves=3, base_scale=14)
        # Ensure nonzero signed offset so F != B at edge pixels while keeping ΔE small (~5-12)
        direction = np.where(mean_fg > 136.0, -1.0, 1.0)
        shift_a = mean_fg + direction * np.array([15.0, 18.0, 14.0])
        shift_b = mean_fg + direction * np.array([26.0, 11.0, 22.0])
        mix = 0.55 * n1 + 0.45 * n2
        rgb = shift_a[None, None, :] * (1.0 - mix[..., None]) + shift_b[None, None, :] * mix[..., None]
        if style == "pixel_art":
            g = 4
            small = rgb[g // 2::g, g // 2::g]
            q = np.rint(small / 12.0) * 12.0
            rgb = np.repeat(np.repeat(q, g, axis=0), g, axis=1)[:h, :w]
        elif style == "line_art":
            hatch = (((xx + yy) % 9) < 2).astype(np.float64) * 14.0 * direction[0]
            rgb = rgb + hatch[..., None]
        bg = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        return bg, {"kind": "close", "source": "procedural_camouflage"}

    # kind == "busy": high-frequency cluttered scene matched to style
    pool = _load_real_bg_pool(style, assets_home)
    if pool:
        src_img, src_label = pool[seed % len(pool)]
        sh, sw = src_img.shape[:2]
        if sh >= h and sw >= w:
            oy = int(rng.integers(0, max(1, sh - h + 1)))
            ox = int(rng.integers(0, max(1, sw - w + 1)))
            crop = src_img[oy:oy + h, ox:ox + w].copy()
        else:
            crop = np.asarray(Image.fromarray(src_img).resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
        return crop, {"kind": "busy", "source": src_label}

    if style == "pixel_art":
        g = 4
        sh, sw = h // g, w // g
        sy, sx = np.mgrid[0:sh, 0:sw]
        sky = sy < sh // 3
        row = sy // 6
        mortar = ((sy % 6) == 0) | (((sx + (row % 2) * 6) % 12) == 0)
        checker = ((sx + sy) % 2) == 0
        small = np.zeros((sh, sw, 3), dtype=np.uint8)
        small[:] = (108, 96, 88)
        small[checker] = (122, 108, 98)
        small[mortar] = (72, 64, 60)
        small[sky] = (118, 174, 218)
        foliage = (sy >= sh // 3 - 4) & (sy <= sh // 3 + 10) & ((np.sin(sx * 0.45 + seed) * 4 + sy - sh // 3) < 6)
        small[foliage] = (58, 134, 72)
        small[foliage & checker] = (82, 162, 86)
        bg = np.repeat(np.repeat(small, g, axis=0), g, axis=1)
        return bg, {"kind": "busy", "source": "procedural_pixel_courtyard"}

    if style == "line_art":
        im = Image.new("RGB", (w, h), (246, 242, 234))
        d = ImageDraw.Draw(im)
        for x in range(0, w, 16):
            d.line([(x, 0), (x, h)], fill=(182, 176, 166), width=1)
        for y in range(0, h, 20):
            d.line([(0, y), (w, y)], fill=(172, 166, 156), width=1)
        for k in range(18):
            x0 = int(rng.integers(-40, w - 20))
            y0 = int(rng.integers(-20, h - 20))
            r = int(rng.integers(24, 92))
            d.arc([x0, y0, x0 + 2 * r, y0 + 2 * r], 0, 270, fill=(68, 62, 66), width=2)
        for diag in range(-h, w, 11):
            d.line([(diag, 0), (diag + h, h)], fill=(198, 192, 182), width=1)
        return np.asarray(im, dtype=np.uint8), {"kind": "busy", "source": "procedural_line_architecture"}

    if style == "flat_vector":
        im = Image.new("RGB", (w, h), (228, 238, 246))
        d = ImageDraw.Draw(im)
        pal = [(66, 126, 176), (234, 176, 78), (88, 168, 124), (206, 94, 86), (118, 98, 168), (244, 224, 186)]
        # Crisp geometric vector stripes & architectural shapes
        for i in range(-h, w + h, 36):
            d.polygon([(i, 0), (i + 18, 0), (i + 18 - h // 2, h), (i - h // 2, h)], fill=pal[(i // 36) % len(pal)])
        for k in range(14):
            cx, cy = int(rng.integers(30, w - 30)), int(rng.integers(30, h - 30))
            rr = int(rng.integers(24, 72))
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=pal[(k + seed) % len(pal)], outline=(36, 44, 58), width=3)
        return np.asarray(im, dtype=np.uint8), {"kind": "busy", "source": "procedural_vector_plaza"}

    # cel_anime, painterly, toon_3d, or photoreal procedural fallback: layered foliage/courtyard tiles & dappled light
    n1 = soft_elements.fbm_noise(h, w, rng, octaves=5, base_scale=42)
    n2 = soft_elements.fbm_noise(h, w, rng, octaves=4, base_scale=16)
    horizon = h * 0.44 + 14.0 * np.sin(xx / 48.0 + seed)
    is_ground = yy >= horizon
    tile = ((np.floor((xx - w * 0.5) / 34.0 + (yy - horizon) / 48.0) + np.floor((yy - horizon) / 26.0)) % 2 == 0)
    sky_c = (np.array([122.0, 182.0, 236.0])[None, None, :] * (1.0 - 0.35 * (yy / h)[..., None])
             + np.array([232.0, 212.0, 178.0])[None, None, :] * (0.35 * (yy / h)[..., None]))
    foliage_band = np.abs(yy - horizon) < (36.0 + 28.0 * n1)
    fol_c = np.where((n2 > 0.52)[..., None], np.array([84.0, 158.0, 78.0]), np.array([46.0, 104.0, 58.0]))
    gnd_c = np.where(tile[..., None], np.array([186.0, 166.0, 142.0]), np.array([138.0, 122.0, 106.0]))
    if style in ("painterly", "photoreal"):
        gnd_c = gnd_c * (0.80 + 0.38 * n2[..., None])
        fol_c = fol_c * (0.78 + 0.42 * n1[..., None])
    rgb = np.where(is_ground[..., None], gnd_c, sky_c)
    rgb = np.where(foliage_band[..., None], fol_c, rgb)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), {"kind": "busy", "source": f"procedural_{style}_courtyard"}


# ---------------------------------------------------------------- CASE BUILDING & SAVING

def choose_position(elem_shape: tuple[int, int], bg_index: int, seed: int, *, style: str,
                    canvas_size: tuple[int, int] = CANVAS_SIZE) -> list[int]:
    """Deterministic integer `[x, y, ew, eh]` offset inside `canvas_size` (varied per background)."""
    eh, ew = elem_shape
    w, h = canvas_size
    rng = np.random.default_rng(seed * 31 + bg_index * 7)
    max_x = max(0, w - ew)
    max_y = max(0, h - eh)
    anchors = ((0.50, 0.50), (0.28, 0.34), (0.72, 0.66))
    ax, ay = anchors[bg_index % len(anchors)]
    jx = float(rng.uniform(-0.06, 0.06)) * max_x
    jy = float(rng.uniform(-0.06, 0.06)) * max_y
    x = int(np.clip(round(ax * max_x + jx), 0, max_x))
    y = int(np.clip(round(ay * max_y + jy), 0, max_y))
    if style == "pixel_art":
        g = 4
        x = min(max_x, (x // g) * g)
        y = min(max_y, (y // g) * g)
    return [x, y, ew, eh]


def save_element_master(spec: ElementSpec, elem_fg: np.ndarray, elem_alpha: np.ndarray, set_dir: Path) -> dict:
    """Save canonical unplaced trimmed element master under `<set_dir>/elements/<spec.id>/`."""
    edir = set_dir / "elements" / spec.id
    edir.mkdir(parents=True, exist_ok=True)
    rgba = np.dstack([elem_fg, elem_alpha])
    Image.fromarray(rgba, "RGBA").save(edir / "rgba.png", compress_level=6)
    Image.fromarray(elem_fg, "RGB").save(edir / "foreground.png", compress_level=6)
    Image.fromarray(elem_alpha, "L").save(edir / "alpha.png", compress_level=6)

    nz = int((elem_alpha > 0).sum())
    frac = int(((elem_alpha > 0) & (elem_alpha < 255)).sum())
    solid = int((elem_alpha >= 128).sum())
    meta = {
        "id": spec.id,
        "edge_type": spec.edge_type,
        "style": spec.style,
        "style_short": STYLE_SHORT[spec.style],
        "subject": spec.subject,
        "source_kind": spec.source_kind,
        "builder": spec.builder,
        "seed": spec.seed,
        "holdout": spec.holdout,
        "size": [int(elem_alpha.shape[1]), int(elem_alpha.shape[0])],
        "nonzero_pixels": nz,
        "solid_pixels": solid,
        "fractional_pixels": frac,
        "fractional_share": round(frac / max(1, nz), 4),
        "licence": spec.licence,
        **({"source_url": spec.source_url} if spec.source_url else {}),
    }
    (edir / "element.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def write_soft_case(spec: ElementSpec, bg_kind: str, bg_index: int, elem_fg: np.ndarray, elem_alpha: np.ndarray,
                    set_dir: Path, *, assets_home: Path | None = None) -> dict:
    """Compose and write one `(element, background)` case and return its `artpipe.block_cases/1` row."""
    w, h = CANVAS_SIZE
    eh, ew = elem_alpha.shape
    if ew > w or eh > h:
        elem_fg, elem_alpha = soft_elements.scale_straight_rgba(elem_fg, elem_alpha, max_side=min(w, h) - 16)
        elem_fg, elem_alpha = soft_elements.trim_and_clean(elem_fg, elem_alpha)
        eh, ew = elem_alpha.shape

    pos = choose_position((eh, ew), bg_index, spec.seed, style=spec.style, canvas_size=CANVAS_SIZE)
    bg_rgb, bg_meta = make_background(bg_kind, spec.style, elem_fg, elem_alpha, pos, CANVAS_SIZE,
                                      spec.seed * 13 + bg_index + 1, assets_home=assets_home)
    fg_canvas, alpha_canvas = place_on_canvas(elem_fg, elem_alpha, pos, CANVAS_SIZE)
    comp_rgb = recompose_exact(fg_canvas, alpha_canvas, bg_rgb)
    source_rgba = np.dstack([comp_rgb, np.full((h, w), 255, dtype=np.uint8)])

    case_id = f"{spec.id}_{bg_kind}"
    rel = Path("cases") / case_id
    dest = set_dir / rel
    dest.mkdir(parents=True, exist_ok=True)

    bg_rgba = np.dstack([bg_rgb, np.full((h, w), 255, dtype=np.uint8)])
    fg_rgba = layerset.bleed_colour(np.dstack([fg_canvas, alpha_canvas]), 2)
    layer_name = "figure" if spec.subject == "character" else "element"
    layer_role = "figure" if spec.subject == "character" else "element"

    truth = layerset.LayerSet(w, h, profile="coarse",
                              source={"name": case_id, "kind": spec.source_kind, "seed": spec.seed})
    truth.add("background", bg_rgba, z=0.0, role="background",
              source={"kind": "answer_key", "background": bg_kind, **bg_meta})
    truth.add(layer_name, fg_rgba, z=1.0, role=layer_role,
              source={"kind": spec.source_kind, "element_id": spec.id, "builder": spec.builder, "seed": spec.seed},
              extra={"element_id": spec.id, "edge_type": spec.edge_type, "position": pos})
    hidden = truth.hidden_masks()
    for la in truth.layers:
        la.completed = hidden[la.name]

    truth.save(dest)
    truth.export_parts(dest, pad=2)
    Image.fromarray(source_rgba, "RGBA").save(dest / "source.png", compress_level=6)
    Image.fromarray(alpha_canvas, "L").save(dest / "alpha.png", compress_level=6)
    Image.fromarray(fg_canvas, "RGB").save(dest / "foreground.png", compress_level=6)
    Image.fromarray(bg_rgb, "RGB").save(dest / "background.png", compress_level=6)

    # Measure actual edge-to-background CIEDE2000 for diagnostic provenance
    edge_mask = ((alpha_canvas > 0) & (alpha_canvas < 255))
    if edge_mask.sum() < 16:
        solid = alpha_canvas > 0
        edge_mask = solid & ~ndimage.binary_erosion(solid, iterations=2, border_value=0)
    if edge_mask.any():
        de_vals = colour.delta_e(
            colour.srgb_to_lab(fg_canvas[edge_mask], scale="byte"),
            colour.srgb_to_lab(bg_rgb[edge_mask], scale="byte"),
        )
        edge_de = round(float(np.mean(de_vals)), 2)
    else:
        edge_de = 0.0

    is_binary = spec.edge_type in ("pixel_art", "hard_outline")
    split = "holdout" if spec.holdout else "dev"
    tags = [
        f"edge_{spec.edge_type}",
        spec.edge_type,
        f"style_{spec.style}",
        f"style_{STYLE_SHORT[spec.style]}",
        f"bg_{bg_kind}",
        f"source_{spec.source_kind}",
        split,
    ]
    if spec.holdout:
        tags.append("held_out")

    return {
        "id": case_id,
        "style": spec.style,
        "subject": spec.subject,
        "holdout": spec.holdout,
        "image": str(rel / "source.png"),
        "cutout": str(rel / f"layers/001_{layer_name}.png"),
        "files": {
            "layerset": str(rel / "layerset.json"),
            "parts": str(rel / "parts.json"),
            "alpha": str(rel / "alpha.png"),
            "foreground": str(rel / "foreground.png"),
            "background": str(rel / "background.png"),
            "element_rgba": f"elements/{spec.id}/rgba.png",
            "element_alpha": f"elements/{spec.id}/alpha.png",
            "element_foreground": f"elements/{spec.id}/foreground.png",
            "element_meta": f"elements/{spec.id}/element.json",
        },
        "props": {
            "size": [w, h],
            "mode": "RGBA",
            "bit_depth": 8,
            "alpha": "binary" if is_binary else "soft",
            "layers": 2,
            "profile": "coarse",
            "element_id": spec.id,
            "edge_type": spec.edge_type,
            "style_short": STYLE_SHORT[spec.style],
            "background_kind": bg_kind,
            "position": pos,
            "holdout": spec.holdout,
            "edge_bg_de_mean": edge_de,
        },
        "tags": tags,
        "vars": {
            "style": spec.style,
            "style_short": STYLE_SHORT[spec.style],
            "subject": spec.subject,
            "background": bg_kind,
            "edge": spec.edge_type,
            "source_kind": spec.source_kind,
            "split": split,
        },
        "source": {
            "kind": spec.source_kind,
            "builder": "eval/artpipe/blocks/layers/build_soft.py",
            "element_builder": spec.builder,
            "seed": spec.seed,
            "background": bg_meta,
            **({"url": spec.source_url} if spec.source_url else {}),
        },
        "licence": spec.licence,
    }


# ---------------------------------------------------------------- EXACT VERIFICATION & PLANTED-ERROR PROOF

def verify_case(case_row: dict, set_dir: Path) -> dict:
    """Recompose `source.png` from its saved parts (both full-canvas and trimmed+position) and fail on any mismatch."""
    set_dir = Path(set_dir)
    failures = []

    req_paths = {
        "image": set_dir / case_row["image"],
        "cutout": set_dir / case_row["cutout"],
        **{k: set_dir / v for k, v in case_row["files"].items()},
    }
    for key, p in req_paths.items():
        if not p.is_file():
            failures.append(f"missing file {key}: {p}")
    if failures:
        return {"ok": False, "id": case_row["id"], "failures": failures, "max_abs_diff": 255, "mismatch_pixels": -1}

    with Image.open(req_paths["image"]) as im:
        src = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    with Image.open(req_paths["alpha"]) as im:
        alpha = np.asarray(im.convert("L"), dtype=np.uint8)
    with Image.open(req_paths["foreground"]) as im:
        fg = np.asarray(im.convert("RGB"), dtype=np.uint8)
    with Image.open(req_paths["background"]) as im:
        bg = np.asarray(im.convert("RGB"), dtype=np.uint8)
    with Image.open(req_paths["element_alpha"]) as im:
        e_alpha = np.asarray(im.convert("L"), dtype=np.uint8)
    with Image.open(req_paths["element_foreground"]) as im:
        e_fg = np.asarray(im.convert("RGB"), dtype=np.uint8)

    if not np.all(src[..., 3] == 255):
        failures.append("source.png alpha channel is not opaque 255 everywhere")

    # 1. Recompose from full-canvas parts: picture = alpha * foreground + (1 - alpha) * background
    rec_full = recompose_exact(fg, alpha, bg)
    diff_full = np.abs(src[..., :3].astype(np.int32) - rec_full.astype(np.int32))
    max_diff_full = int(diff_full.max())
    mis_full = int(np.any(diff_full > 0, axis=-1).sum())
    if max_diff_full > 0:
        failures.append(f"full-canvas recomposition mismatch: max_diff={max_diff_full}, pixels={mis_full}")

    # 2. Recompose from trimmed element master placed at recorded position [x, y, ew, eh] over background
    pos = case_row["props"]["position"]
    try:
        p_fg, p_alpha = place_on_canvas(e_fg, e_alpha, pos, (src.shape[1], src.shape[0]))
        if not np.array_equal(p_alpha, alpha):
            failures.append("placed element_alpha does not match full-canvas alpha.png")
        active = alpha > 0
        if active.any() and not np.array_equal(p_fg[active], fg[active]):
            failures.append("placed element_foreground does not match full-canvas foreground.png on alpha > 0")
        rec_placed = recompose_exact(p_fg, p_alpha, bg)
        diff_placed = np.abs(src[..., :3].astype(np.int32) - rec_placed.astype(np.int32))
        max_diff_placed = int(diff_placed.max())
        mis_placed = int(np.any(diff_placed > 0, axis=-1).sum())
        if max_diff_placed > 0:
            failures.append(f"placed-element recomposition mismatch: max_diff={max_diff_placed}, pixels={mis_placed}")
    except Exception as exc:
        max_diff_placed, mis_placed = 255, -1
        failures.append(f"placement error: {exc}")

    ls = None
    # 3. Verify LayerSet structural validity, export lint and W3C LayerSet.composite()
    try:
        ls = layerset.load(req_paths["layerset"])
        val_err = ls.validate()
        lint_err = ls.lint()
        if val_err:
            failures.append(f"layerset.validate: {val_err}")
        if lint_err:
            failures.append(f"layerset.lint: {lint_err}")
        ls_comp = ls.composite()
        if not np.array_equal(ls_comp, src):
            d_ls = int(np.abs(ls_comp.astype(np.int32) - src.astype(np.int32)).max())
            failures.append(f"LayerSet.composite() differs from source.png by {d_ls}")
    except Exception as exc:
        failures.append(f"layerset load/check failed: {exc}")

    # 4. Tags & category binary/soft invariant
    tags = set(case_row.get("tags", []))
    edge_t = case_row["props"]["edge_type"]
    style_t = case_row["style"]
    if f"edge_{edge_t}" not in tags or f"style_{style_t}" not in tags:
        failures.append(f"missing required style or edge tag in {sorted(tags)}")
    if edge_t in ("pixel_art", "hard_outline"):
        uniq = set(np.unique(alpha).tolist())
        if not (uniq <= {0, 255}):
            failures.append(f"binary edge_type {edge_t} has fractional alpha values")
    else:
        if not np.any((alpha > 0) & (alpha < 255)):
            failures.append(f"soft edge_type {edge_t} has zero fractional alpha pixels")

    # 5. The other files and labels a block may read must say the same as the checked ones
    with Image.open(req_paths["element_rgba"]) as im:
        if not np.array_equal(np.asarray(im.convert("RGBA")), np.dstack([e_fg, e_alpha])):
            failures.append("element rgba.png is not element foreground + alpha")
    meta = json.loads(req_paths["element_meta"].read_text(encoding="utf-8"))
    spec = {"edge_type": edge_t, "style": style_t, "id": case_row["props"]["element_id"],
            "holdout": bool(case_row.get("holdout"))}
    failures += [f"element.json {k} is {meta.get(k)!r}, the case says {v!r}" for k, v in spec.items() if meta.get(k) != v]
    if ls is not None:
        kind = (ls.get("background").source or {}).get("background")
        if kind != case_row["props"]["background_kind"]:
            failures.append(f"background_kind is {case_row['props']['background_kind']!r}, the layer set says {kind!r}")
        failures += _parts_failures(ls, req_paths["parts"])

    return {
        "ok": not failures,
        "id": case_row["id"],
        "failures": failures,
        "max_abs_diff": max(max_diff_full, max_diff_placed),
        "mismatch_pixels": max(mis_full, mis_placed),
    }


def _parts_failures(ls, parts_path: Path) -> list[str]:
    """Trimmed parts that, put back at their recorded place, do not give the layer they came from."""
    out = []
    rows = {r["name"]: r for r in json.loads(parts_path.read_text(encoding="utf-8"))["parts"]}
    for layer in ls.ordered():
        row = rows.get(layer.name)
        if row is None or not (parts_path.parent / row["image"]).is_file():
            out.append(f"parts.json has no part image for {layer.name}")
            continue
        with Image.open(parts_path.parent / row["image"]) as im:
            crop = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        x, y, (h, w) = row["x"], row["y"], crop.shape[:2]
        outside = layer.alpha.copy()
        outside[y:y + h, x:x + w] = 0
        if outside.any() or not np.array_equal(layer.rgba[y:y + h, x:x + w], crop):
            out.append(f"part {layer.name} does not match its layer at ({x}, {y})")
    return out


def prove_planted_errors(case_row: dict, set_dir: Path) -> dict:
    """Copy a verified soft-edge case into a temp directory, plant 8 distinct errors, and prove `verify_case` fails on every one."""
    set_dir = Path(set_dir)
    base_res = verify_case(case_row, set_dir)
    if not base_res["ok"]:
        raise AssertionError(f"clean case {case_row['id']} must pass before planting errors: {base_res}")

    plants = ("composite_pixel", "alpha_pixel", "foreground_pixel", "background_pixel",
              "position_shift", "premultiplied_foreground", "element_rgba_alpha", "part_offset")
    own_check = {"element_rgba_alpha": "element rgba.png", "part_offset": "part "}
    results = {}
    with tempfile.TemporaryDirectory(prefix="softkeys-plant-") as td:
        td_p = Path(td)
        # Copy only this case's folder + its element folder
        eid = case_row["props"]["element_id"]
        shutil.copytree(set_dir / "elements" / eid, td_p / "elements" / eid)
        case_rel = Path("cases") / case_row["id"]

        for kind in plants:
            if (td_p / case_rel).exists():
                shutil.rmtree(td_p / case_rel)
            shutil.copytree(set_dir / case_rel, td_p / case_rel)
            row = json.loads(json.dumps(case_row))

            with Image.open(td_p / row["files"]["alpha"]) as im:
                a = np.asarray(im.convert("L"), dtype=np.uint8).copy()
            with Image.open(td_p / row["files"]["foreground"]) as im:
                fg = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
            with Image.open(td_p / row["files"]["background"]) as im:
                bg = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
            with Image.open(td_p / row["image"]) as im:
                src = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()

            if kind == "composite_pixel":
                y, x = int(a.shape[0] // 2), int(a.shape[1] // 2)
                src[y, x, 0] = np.uint8(254 if src[y, x, 0] == 255 else src[y, x, 0] + 1)
                Image.fromarray(src, "RGBA").save(td_p / row["image"])
            elif kind == "alpha_pixel":
                diff_fb = np.abs(fg.astype(np.int32) - bg.astype(np.int32)).max(axis=-1)
                ys, xs = np.nonzero((a > 10) & (a < 245) & (diff_fb >= 20))
                if not len(xs):
                    ys, xs = np.nonzero((a > 0) & (diff_fb >= 12))
                y, x = int(ys[0]), int(xs[0])
                a[y, x] = np.uint8(max(0, int(a[y, x]) - 35) if a[y, x] > 128 else min(255, int(a[y, x]) + 35))
                Image.fromarray(a, "L").save(td_p / row["files"]["alpha"])
            elif kind == "foreground_pixel":
                ys, xs = np.nonzero(a >= 180)
                y, x = int(ys[0]), int(xs[0])
                fg[y, x, 1] = np.uint8(fg[y, x, 1] - 25 if fg[y, x, 1] > 128 else fg[y, x, 1] + 25)
                Image.fromarray(fg, "RGB").save(td_p / row["files"]["foreground"])
            elif kind == "background_pixel":
                ys, xs = np.nonzero(a == 0)
                y, x = int(ys[0]), int(xs[0])
                bg[y, x, 2] = np.uint8(bg[y, x, 2] - 10 if bg[y, x, 2] > 128 else bg[y, x, 2] + 10)
                Image.fromarray(bg, "RGB").save(td_p / row["files"]["background"])
            elif kind == "position_shift":
                pos = list(row["props"]["position"])
                pos[0] = pos[0] + 1 if pos[0] + pos[2] < src.shape[1] else max(0, pos[0] - 1)
                row["props"]["position"] = pos
            elif kind == "premultiplied_foreground":
                # Classic matting bug: saving premultiplied RGB instead of straight RGB on fractional edge pixels
                pm_fg = ((fg.astype(np.uint32) * a.astype(np.uint32)[..., None] + 127) // 255).astype(np.uint8)
                Image.fromarray(pm_fg, "RGB").save(td_p / row["files"]["foreground"])
            elif kind == "element_rgba_alpha":
                path = td_p / row["files"]["element_rgba"]
                original = path.read_bytes()
                with Image.open(path) as im:
                    e_rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
                e_rgba[..., 3] //= 2
                Image.fromarray(e_rgba, "RGBA").save(path)
            elif kind == "part_offset":
                path = td_p / row["files"]["parts"]
                parts = json.loads(path.read_text(encoding="utf-8"))
                parts["parts"][-1]["x"] += 5
                path.write_text(json.dumps(parts), encoding="utf-8")

            res = verify_case(row, td_p)
            if kind == "element_rgba_alpha":         # the element folder is shared by the plants
                path.write_bytes(original)
            results[kind] = {"caught": any(own_check.get(kind, "") in f for f in res["failures"]), "failures": res["failures"], "max_abs_diff": res["max_abs_diff"]}

    all_caught = all(v["caught"] for v in results.values())
    return {"ok": all_caught, "case": case_row["id"], "planted": len(plants),
            "caught": sum(v["caught"] for v in results.values()), "details": results}


def verify_manifest(manifest_path: Path) -> dict:
    """Verify every case in `manifest.json` plus planted-error detection and split/category coverage."""
    manifest_path = Path(manifest_path)
    set_dir = manifest_path.parent
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = doc["cases"]
    per_case = [verify_case(c, set_dir) for c in cases]
    failed = [r for r in per_case if not r["ok"]]

    soft_case = next((c for c in cases if c["props"]["alpha"] == "soft"), cases[0])
    planted = prove_planted_errors(soft_case, set_dir)

    holdout_n = sum(1 for c in cases if c.get("holdout") or "holdout" in c.get("tags", []))
    by_edge = {}
    by_style = {}
    by_source = {}
    elements = {c["props"]["element_id"] for c in cases}
    for c in cases:
        et = c["props"]["edge_type"]
        by_edge[et] = by_edge.get(et, 0) + 1
        by_style[c["style"]] = by_style.get(c["style"], 0) + 1
        sk = c["source"]["kind"]
        by_source[sk] = by_source.get(sk, 0) + 1

    return {
        "ok": (len(failed) == 0) and planted["ok"] and len(cases) > 0,
        "manifest": str(manifest_path),
        "elements": len(elements),
        "cases": len(cases),
        "passed": len(cases) - len(failed),
        "failed": failed,
        "holdout_cases": holdout_n,
        "holdout_share": round(holdout_n / max(1, len(cases)), 4),
        "by_edge_cases": dict(sorted(by_edge.items())),
        "by_style_cases": dict(sorted(by_style.items())),
        "by_source_cases": dict(sorted(by_source.items())),
        "planted_proof": planted,
    }


# ---------------------------------------------------------------- CONTACT SHEETS (OVERVIEW + 1:1 FULL-SIZE CROPS)

def _checkerboard(h: int, w: int, cell: int = 12) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    even = ((xx // cell + yy // cell) % 2) == 0
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[even] = (224, 224, 228)
    out[~even] = (172, 172, 178)
    return out


def write_contact_sheets(manifest_path: Path, out_dir: Path | None = None) -> dict:
    """Write `contact_sheet.png` (all elements x 5 panels) and `edge_crops_1to1.png` (unscaled 1:1 pixel crops)."""
    manifest_path = Path(manifest_path)
    set_dir = manifest_path.parent
    out_dir = Path(out_dir or set_dir.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = doc["cases"]

    by_elem: dict[str, dict[str, dict]] = {}
    elem_order: list[str] = []
    for c in cases:
        eid = c["props"]["element_id"]
        if eid not in by_elem:
            by_elem[eid] = {}
            elem_order.append(eid)
        by_elem[eid][c["props"]["background_kind"]] = c

    font = ImageFont.load_default()
    thumb = 124
    cols_per_elem = 5  # checker cutout, alpha, plain, busy, close
    elem_w = cols_per_elem * (thumb + 4) + 12
    elem_h = thumb + 28
    grid_cols = 2
    grid_rows = math.ceil(len(elem_order) / grid_cols)
    sheet_w = grid_cols * elem_w + 16
    sheet_h = grid_rows * elem_h + 44
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 26, 32))
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 12), f"layer_soft contact sheet -- {len(elem_order)} elements, {len(cases)} cases "
                        f"(columns: cutout | alpha | plain | busy | close)", fill=(238, 240, 246), font=font)

    for idx, eid in enumerate(elem_order):
        group = by_elem[eid]
        sample = next(iter(group.values()))
        gx = 10 + (idx % grid_cols) * elem_w
        gy = 38 + (idx // grid_cols) * elem_h

        emeta = json.loads((set_dir / sample["files"]["element_meta"]).read_text(encoding="utf-8"))
        hold = " [HOLDOUT]" if sample.get("holdout") else ""
        label = (f"{eid} | {sample['props']['edge_type']} | {sample['style']} | "
                 f"{sample['source']['kind']} | frac={emeta['fractional_share']:.0%}{hold}")
        draw.text((gx + 2, gy), label[:92], fill=(214, 224, 238) if not sample.get("holdout") else (250, 210, 132), font=font)

        with Image.open(set_dir / sample["files"]["alpha"]) as im:
            a_full = np.asarray(im.convert("L"), dtype=np.uint8)
        with Image.open(set_dir / sample["files"]["foreground"]) as im:
            fg_full = np.asarray(im.convert("RGB"), dtype=np.uint8)
        chk = recompose_exact(fg_full, a_full, _checkerboard(a_full.shape[0], a_full.shape[1], 16))

        panels = [
            Image.fromarray(chk, "RGB"),
            Image.fromarray(np.repeat(a_full[..., None], 3, axis=-1), "RGB"),
        ]
        for bk in ("plain", "busy", "close"):
            if bk in group:
                with Image.open(set_dir / group[bk]["image"]) as im:
                    panels.append(im.convert("RGB"))
        for pi, pim in enumerate(panels):
            t_im = pim.resize((thumb, thumb), Image.Resampling.NEAREST if sample["style"] == "pixel_art" else Image.Resampling.LANCZOS)
            sheet.paste(t_im, (gx + pi * (thumb + 4), gy + 16))

    sheet_path = out_dir / "contact_sheet.png"
    sheet.save(sheet_path, compress_level=6)

    # 2. Full-resolution 1:1 unscaled edge crops (one representative per edge_type + 3D/CC-BY highlights)
    seen_edges = {}
    picks = []
    for eid in elem_order:
        sample = next(iter(by_elem[eid].values()))
        et = sample["props"]["edge_type"]
        if et not in seen_edges:
            seen_edges[et] = eid
            picks.append(eid)
        elif sample["source"]["kind"] in ("render_3d", "licensed_transparent") and len(picks) < 16:
            picks.append(eid)

    crop_sz = 192
    c_w = 5 * (crop_sz + 6) + 20
    c_h = len(picks) * (crop_sz + 28) + 40
    crops_im = Image.new("RGB", (c_w, c_h), (20, 22, 28))
    cdraw = ImageDraw.Draw(crops_im)
    cdraw.text((12, 10), "layer_soft 1:1 FULL-RESOLUTION edge crops (192x192 native px: foreground | alpha | plain | busy | close)",
               fill=(242, 244, 248), font=font)

    for ri, eid in enumerate(picks):
        group = by_elem[eid]
        sample = next(iter(group.values()))
        with Image.open(set_dir / sample["files"]["alpha"]) as im:
            a_full = np.asarray(im.convert("L"), dtype=np.uint8)
        with Image.open(set_dir / sample["files"]["foreground"]) as im:
            fg_full = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = a_full.shape
        # Pick 192x192 window maximizing fractional/boundary edge pixels
        edge_map = ((a_full > 0) & (a_full < 255)).astype(np.float32)
        if edge_map.sum() < 16:
            solid = a_full > 0
            edge_map = (solid ^ ndimage.binary_erosion(solid, border_value=0)).astype(np.float32)
        score_map = ndimage.uniform_filter(edge_map, size=crop_sz // 2)
        cy, cx = np.unravel_index(int(np.argmax(score_map)), score_map.shape)
        x0 = int(np.clip(cx - crop_sz // 2, 0, w - crop_sz))
        y0 = int(np.clip(cy - crop_sz // 2, 0, h - crop_sz))

        ry = 34 + ri * (crop_sz + 28)
        cdraw.text((12, ry), f"{eid} ({sample['props']['edge_type']} / {sample['style']} / {sample['source']['kind']}) "
                             f"1:1 crop @ [{x0}:{x0+crop_sz}, {y0}:{y0+crop_sz}]", fill=(224, 232, 244), font=font)
        p_imgs = [
            Image.fromarray(fg_full[y0:y0 + crop_sz, x0:x0 + crop_sz], "RGB"),
            Image.fromarray(np.repeat(a_full[y0:y0 + crop_sz, x0:x0 + crop_sz, None], 3, axis=-1), "RGB"),
        ]
        for bk in ("plain", "busy", "close"):
            if bk in group:
                with Image.open(set_dir / group[bk]["image"]) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                    p_imgs.append(Image.fromarray(arr[y0:y0 + crop_sz, x0:x0 + crop_sz], "RGB"))
        for pi, pim in enumerate(p_imgs):
            crops_im.paste(pim, (12 + pi * (crop_sz + 6), ry + 16))

    crops_path = out_dir / "edge_crops_1to1.png"
    crops_im.save(crops_path, compress_level=6)
    return {"contact_sheet": str(sheet_path), "edge_crops_1to1": str(crops_path), "elements_shown": len(elem_order)}

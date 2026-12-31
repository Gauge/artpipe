"""Build local CPU known-answer case sets for the recolour block bench.

Writes two shared sets under ``data/artpipe/validation/`` (schema ``artpipe.block_cases/1``):
- ``lineart_keys`` (24 cases across 6 styles): 8 crisp/cel-pair pages plus 16 anti-aliased
  multi-style contour pages on varied paper stocks testing ``ink_underfill`` and closed-region
  colour-key transfer with exact ground-truth ``truth.png`` and expected hole counts.
- ``recolour_stress`` (38 cases across all 8 styles): multi-style smooth 2D gradients (8),
  near-palette / exact-palette Voronoi boundary sheets (8), pure achromatic ramps with
  chromatic accents (8), shaded Fitzpatrick I-VI skin-tone studies (7), tiny <=48px multi-style
  icons/badges (6), plus soft alpha, magenta-fringed cutout, hard-mask AA emblem, high-ISO
  sensor noise, dark-ink cel garment and 3-channel RGB weight-mask fixtures.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from checks import colour  # noqa: E402
import harness  # noqa: E402
import recolour  # noqa: E402

LICENCE = "CC0-1.0 (project procedural known-answer fixture, eval/artpipe/blocks/recolour/build_cases.py)"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_rgba(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), "RGBA").save(path)


def _save_l(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), "L").save(path)


def _save_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), "RGB").save(path)


def _props(arr: np.ndarray) -> dict:
    h, w = arr.shape[:2]
    if arr.shape[2] == 3:
        alpha = "none"
        mode = "RGB"
    else:
        mode = "RGBA"
        a = arr[:, :, 3]
        u = set(map(int, np.unique(a)))
        if u == {255}:
            alpha = "none"
        elif u <= {0, 255}:
            alpha = "binary"
        else:
            alpha = "soft"
    return {"size": [int(w), int(h)], "mode": mode, "bit_depth": 8, "palette": False, "alpha": alpha, "format": "PNG"}


def build_lineart_keys(val_root: Path) -> Path:
    set_dir = val_root / "lineart_keys"
    cases = []

    # 1. Clean opaque line art with 3 closed regions + single stroke key
    cdir = set_dir / "cases/icon_three_panels"
    line = np.full((96, 128, 4), (255, 255, 255, 255), dtype=np.uint8)
    im = Image.fromarray(line, "RGBA")
    d = ImageDraw.Draw(im)
    d.rectangle((10, 12, 58, 84), outline=(18, 18, 24, 255), width=2)
    d.rectangle((66, 12, 116, 46), outline=(18, 18, 24, 255), width=2)
    d.rectangle((66, 52, 116, 84), outline=(18, 18, 24, 255), width=2)
    line = np.asarray(im, dtype=np.uint8)
    key = line.copy()
    key[40:52, 28:40, :3] = (212, 64, 56)
    key[25:33, 86:98, :3] = (52, 148, 208)
    key[64:72, 86:98, :3] = (232, 184, 62)
    truth, *_ = recolour.transfer_colour_key(line, key_rgba=key, underfill_aa=False)
    _save_rgba(cdir / "image.png", line)
    _save_rgba(cdir / "key.png", key)
    _save_rgba(cdir / "truth.png", truth)
    cases.append({
        "id": "icon_three_panels",
        "style": "line_art",
        "subject": "object",
        "image": "cases/icon_three_panels/image.png",
        "files": {"key": "cases/icon_three_panels/key.png", "truth": "cases/icon_three_panels/truth.png"},
        "props": {**_props(line), "key_kind": "strokes", "underfill_aa": False, "expected_holes": 0},
        "tags": ["line_art_key", "opaque", "strokes"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    # 2. Transparent cel outlines + registered (key_ink, key_paint) pair with shifted bounds
    cdir = set_dir / "cases/cel_shifted_bounds"
    k_ink = np.zeros((96, 96, 4), dtype=np.uint8)
    im_ki = Image.fromarray(k_ink, "RGBA")
    d = ImageDraw.Draw(im_ki)
    d.ellipse((12, 14, 56, 58), outline=(12, 12, 16, 255), width=2)
    d.rectangle((36, 58, 76, 86), outline=(12, 12, 16, 255), width=2)
    k_ink = np.asarray(im_ki, dtype=np.uint8)
    _, k_ids, _ = recolour.extract_closed_regions(k_ink)
    k_paint = np.zeros_like(k_ink)
    k_paint[k_ids == 1] = (236, 118, 92, 255)
    k_paint[k_ids == 2] = (68, 122, 196, 255)
    t_ink = np.zeros_like(k_ink)
    t_ink[4:, 8:] = k_ink[:-4, :-8]
    truth, *_ = recolour.transfer_colour_key(t_ink, key_ink_rgba=k_ink, key_paint_rgba=k_paint, align="bounds")
    _save_rgba(cdir / "image.png", t_ink)
    _save_rgba(cdir / "key_ink.png", k_ink)
    _save_rgba(cdir / "key_paint.png", k_paint)
    _save_rgba(cdir / "truth.png", truth)
    cases.append({
        "id": "cel_shifted_bounds",
        "style": "cel_anime",
        "subject": "character",
        "image": "cases/cel_shifted_bounds/image.png",
        "files": {
            "key_ink": "cases/cel_shifted_bounds/key_ink.png",
            "key_paint": "cases/cel_shifted_bounds/key_paint.png",
            "truth": "cases/cel_shifted_bounds/truth.png",
        },
        "props": {**_props(t_ink), "key_kind": "pair", "align": "bounds", "expected_holes": 0},
        "tags": ["line_art_key", "transparent", "cel_pair"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    # 3. Split child region in target cel
    cdir = set_dir / "cases/cel_split_children"
    k_ink = np.zeros((88, 88, 4), dtype=np.uint8)
    im_ki = Image.fromarray(k_ink, "RGBA")
    ImageDraw.Draw(im_ki).rectangle((14, 14, 74, 74), outline=(10, 10, 14, 255), width=2)
    k_ink = np.asarray(im_ki, dtype=np.uint8)
    _, k_ids, _ = recolour.extract_closed_regions(k_ink)
    k_paint = np.zeros_like(k_ink)
    k_paint[k_ids == 1] = (142, 92, 204, 255)
    t_ink = k_ink.copy()
    t_ink[43:45, 14:75] = (10, 10, 14, 255)
    truth, *_ = recolour.transfer_colour_key(t_ink, key_ink_rgba=k_ink, key_paint_rgba=k_paint, align="canvas")
    _save_rgba(cdir / "image.png", t_ink)
    _save_rgba(cdir / "key_ink.png", k_ink)
    _save_rgba(cdir / "key_paint.png", k_paint)
    _save_rgba(cdir / "truth.png", truth)
    cases.append({
        "id": "cel_split_children",
        "style": "cel_anime",
        "subject": "object",
        "image": "cases/cel_split_children/image.png",
        "files": {
            "key_ink": "cases/cel_split_children/key_ink.png",
            "key_paint": "cases/cel_split_children/key_paint.png",
            "truth": "cases/cel_split_children/truth.png",
        },
        "props": {**_props(t_ink), "key_kind": "pair", "align": "canvas", "expected_holes": 0},
        "tags": ["line_art_key", "transparent", "cel_pair"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    # 4. Newly opened region absent from key (explicit hole == 1)
    cdir = set_dir / "cases/cel_new_hole_region"
    k_ink = np.zeros((96, 96, 4), dtype=np.uint8)
    im_ki = Image.fromarray(k_ink, "RGBA")
    ImageDraw.Draw(im_ki).rectangle((12, 12, 52, 80), outline=(15, 15, 18, 255), width=2)
    k_ink = np.asarray(im_ki, dtype=np.uint8)
    _, k_ids, _ = recolour.extract_closed_regions(k_ink)
    k_paint = np.zeros_like(k_ink)
    k_paint[k_ids == 1] = (76, 172, 118, 255)
    t_ink = k_ink.copy()
    im_ti = Image.fromarray(t_ink, "RGBA")
    ImageDraw.Draw(im_ti).ellipse((60, 28, 88, 60), outline=(15, 15, 18, 255), width=2)
    t_ink = np.asarray(im_ti, dtype=np.uint8)
    truth, *_ = recolour.transfer_colour_key(t_ink, key_ink_rgba=k_ink, key_paint_rgba=k_paint, align="canvas")
    _save_rgba(cdir / "image.png", t_ink)
    _save_rgba(cdir / "key_ink.png", k_ink)
    _save_rgba(cdir / "key_paint.png", k_paint)
    _save_rgba(cdir / "truth.png", truth)
    cases.append({
        "id": "cel_new_hole_region",
        "style": "cel_anime",
        "subject": "character",
        "image": "cases/cel_new_hole_region/image.png",
        "files": {
            "key_ink": "cases/cel_new_hole_region/key_ink.png",
            "key_paint": "cases/cel_new_hole_region/key_paint.png",
            "truth": "cases/cel_new_hole_region/truth.png",
        },
        "props": {**_props(t_ink), "key_kind": "pair", "align": "canvas", "expected_holes": 1},
        "tags": ["line_art_key", "transparent", "cel_pair", "hole_detection"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    # 5. Line art with a 2px ink break bridged by extract={ink_min:140, paper_tolerance:12, gap_px:3}
    cdir = set_dir / "cases/gapped_ink_extract"
    k_ink = np.full((88, 96, 4), (255, 255, 255, 255), dtype=np.uint8)
    k_ink[14:74, [16, 80], :3] = (16, 16, 20)
    k_ink[[14, 73], 16:81, :3] = (16, 16, 20)
    extract_cfg = {"ink_min": 140, "paper_tolerance": 12, "gap_px": 3}
    _, k_ids, _ = recolour.extract_closed_regions(k_ink, paper=[255, 255, 255], extract_config=extract_cfg)
    k_paint = np.zeros_like(k_ink)
    k_paint[k_ids == 1] = (224, 152, 68, 255)
    t_ink = k_ink.copy()
    t_ink[40:42, 80, :3] = (255, 255, 255)
    truth, *_ = recolour.transfer_colour_key(
        t_ink, key_ink_rgba=k_ink, key_paint_rgba=k_paint, align="canvas", extract_config=extract_cfg
    )
    _save_rgba(cdir / "image.png", t_ink)
    _save_rgba(cdir / "key_ink.png", k_ink)
    _save_rgba(cdir / "key_paint.png", k_paint)
    _save_rgba(cdir / "truth.png", truth)
    cases.append({
        "id": "gapped_ink_extract",
        "style": "line_art",
        "subject": "object",
        "image": "cases/gapped_ink_extract/image.png",
        "files": {
            "key_ink": "cases/gapped_ink_extract/key_ink.png",
            "key_paint": "cases/gapped_ink_extract/key_paint.png",
            "truth": "cases/gapped_ink_extract/truth.png",
        },
        "props": {**_props(t_ink), "key_kind": "pair", "align": "canvas", "extract": extract_cfg, "expected_holes": 0},
        "tags": ["line_art_key", "opaque", "gap_bridge"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    # 6. Multi-region architectural scene line art with partial selection mask
    cdir = set_dir / "cases/scene_facade_masked"
    line = np.full((96, 129, 4), (255, 255, 255, 255), dtype=np.uint8)
    im = Image.fromarray(line, "RGBA")
    d = ImageDraw.Draw(im)
    d.polygon([(14, 38), (64, 10), (114, 38)], outline=(20, 20, 24, 255))
    d.rectangle((20, 38, 108, 86), outline=(20, 20, 24, 255), width=2)
    d.rectangle((54, 56, 74, 86), outline=(20, 20, 24, 255), width=2)
    d.rectangle((28, 48, 44, 64), outline=(20, 20, 24, 255), width=2)
    d.rectangle((84, 48, 100, 64), outline=(20, 20, 24, 255), width=2)
    line = np.asarray(im, dtype=np.uint8)
    key = line.copy()
    key[26:32, 60:68, :3] = (178, 72, 56)
    key[44:50, 60:68, :3] = (232, 214, 184)
    key[68:76, 60:68, :3] = (96, 64, 48)
    key[53:59, 33:39, :3] = (132, 188, 224)
    key[53:59, 89:95, :3] = (132, 188, 224)
    mask = np.zeros(line.shape[:2], dtype=np.uint8)
    mask[:, :80] = 255
    truth, *_ = recolour.transfer_colour_key(line, key_rgba=key, mask=mask, underfill_aa=False)
    _save_rgba(cdir / "image.png", line)
    _save_rgba(cdir / "key.png", key)
    _save_l(cdir / "mask.png", mask)
    _save_rgba(cdir / "truth.png", truth)
    cases.append({
        "id": "scene_facade_masked",
        "style": "line_art",
        "subject": "scene",
        "image": "cases/scene_facade_masked/image.png",
        "masks": {"main": "cases/scene_facade_masked/mask.png"},
        "files": {"key": "cases/scene_facade_masked/key.png", "truth": "cases/scene_facade_masked/truth.png"},
        "props": {**_props(line), "key_kind": "strokes", "underfill_aa": False, "expected_holes": 0},
        "tags": ["line_art_key", "opaque", "masked", "odd_size"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    # 7. Nested concentric character emblem regions
    cdir = set_dir / "cases/nested_character_emblem"
    line = np.full((112, 96, 4), (255, 255, 255, 255), dtype=np.uint8)
    im = Image.fromarray(line, "RGBA")
    d = ImageDraw.Draw(im)
    d.ellipse((24, 10, 72, 54), outline=(14, 14, 18, 255), width=2)
    d.ellipse((34, 24, 44, 34), outline=(14, 14, 18, 255), width=2)
    d.ellipse((52, 24, 62, 34), outline=(14, 14, 18, 255), width=2)
    d.rectangle((22, 56, 74, 102), outline=(14, 14, 18, 255), width=2)
    d.ellipse((42, 70, 54, 82), outline=(14, 14, 18, 255), width=2)
    line = np.asarray(im, dtype=np.uint8)
    key = line.copy()
    key[42:47, 45:51, :3] = (242, 202, 176)
    key[28:31, 38:41, :3] = (46, 118, 186)
    key[28:31, 56:59, :3] = (46, 118, 186)
    key[90:96, 30:40, :3] = (54, 82, 136)
    key[75:78, 47:50, :3] = (232, 188, 64)
    truth, *_ = recolour.transfer_colour_key(line, key_rgba=key, underfill_aa=False)
    _save_rgba(cdir / "image.png", line)
    _save_rgba(cdir / "key.png", key)
    _save_rgba(cdir / "truth.png", truth)
    cases.append({
        "id": "nested_character_emblem",
        "style": "line_art",
        "subject": "character",
        "image": "cases/nested_character_emblem/image.png",
        "files": {"key": "cases/nested_character_emblem/key.png", "truth": "cases/nested_character_emblem/truth.png"},
        "props": {**_props(line), "key_kind": "strokes", "underfill_aa": False, "expected_holes": 0},
        "tags": ["line_art_key", "opaque", "nested"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    # 8..24: 17 anti-aliased multi-style contour pages testing ink_underfill across 6 styles!
    aa_specs = [
        ("aa_cream_paper_emblem", "line_art", "object", (250, 246, 238), (22, 20, 26), [(188, 68, 82), (58, 146, 134)], "circle_bisect"),
        ("aa_line_botanical", "line_art", "object", (252, 250, 245), (18, 22, 18), [(84, 158, 76), (196, 142, 64), (134, 88, 56)], "triptych"),
        ("aa_line_archway", "line_art", "scene", (246, 246, 250), (20, 20, 28), [(126, 168, 212), (214, 186, 152)], "arch"),
        ("aa_line_character_bust", "line_art", "character", (255, 252, 246), (16, 14, 20), [(236, 194, 168), (64, 98, 164)], "bust"),
        ("aa_cel_magical_crest", "cel_anime", "object", (254, 250, 252), (24, 16, 28), [(228, 92, 138), (244, 204, 82), (96, 162, 226)], "crest"),
        ("aa_cel_ribbon_collar", "cel_anime", "character", (250, 252, 255), (18, 18, 26), [(214, 58, 74), (82, 126, 208)], "circle_bisect"),
        ("aa_cel_classroom_window", "cel_anime", "scene", (248, 250, 252), (20, 22, 28), [(146, 204, 242), (182, 134, 92), (96, 164, 118)], "triptych"),
        ("aa_cel_potion_vial", "cel_anime", "object", (252, 248, 244), (22, 18, 24), [(138, 76, 208), (216, 178, 96)], "arch"),
        ("aa_vector_badge_shield", "flat_vector", "object", (255, 255, 255), (15, 18, 24), [(46, 116, 204), (238, 176, 48), (218, 68, 56)], "crest"),
        ("aa_vector_city_skyline", "flat_vector", "scene", (248, 248, 252), (18, 20, 26), [(92, 136, 196), (226, 146, 86), (76, 98, 124)], "triptych"),
        ("aa_vector_mascot_head", "flat_vector", "character", (255, 253, 248), (16, 16, 20), [(244, 186, 74), (62, 152, 136)], "bust"),
        ("aa_painterly_storybook_leaf", "painterly", "object", (246, 240, 228), (28, 22, 18), [(116, 158, 74), (188, 104, 58)], "circle_bisect"),
        ("aa_painterly_cottage_hill", "painterly", "scene", (248, 242, 232), (26, 22, 20), [(142, 178, 204), (124, 156, 88), (186, 118, 78)], "triptych"),
        ("aa_painterly_cloak_figure", "painterly", "character", (248, 244, 236), (24, 20, 22), [(158, 58, 64), (228, 188, 156)], "bust"),
        ("aa_semireal_helm_plate", "semi_real", "character", (248, 248, 248), (20, 20, 22), [(154, 164, 178), (196, 154, 76)], "arch"),
        ("aa_semireal_lantern_lamp", "semi_real", "object", (250, 246, 240), (22, 20, 18), [(244, 196, 92), (78, 86, 98), (164, 108, 62)], "crest"),
        ("aa_toon3d_toy_capsule", "toon_3d", "object", (252, 252, 255), (18, 20, 26), [(236, 82, 96), (72, 176, 224)], "circle_bisect"),
    ]
    for cid_name, st, sb, paper, ink_rgb, cols, layout in aa_specs:
        cdir = set_dir / "cases" / cid_name
        hi = Image.new("RGB", (384, 384), paper)
        hd = ImageDraw.Draw(hi)
        if layout == "circle_bisect":
            hd.ellipse((48, 48, 336, 336), outline=ink_rgb, width=10)
            hd.line((48, 192, 336, 192), fill=ink_rgb, width=10)
            pts = [(26, 48), (68, 48)]
        elif layout == "triptych":
            hd.rectangle((36, 44, 348, 340), outline=ink_rgb, width=10)
            hd.line((140, 44, 140, 340), fill=ink_rgb, width=10)
            hd.line((244, 44, 244, 340), fill=ink_rgb, width=10)
            pts = [(48, 22), (48, 48), (48, 74)]
        elif layout == "arch":
            hd.pieslice((56, 40, 328, 240), start=180, end=360, outline=ink_rgb, width=10)
            hd.rectangle((56, 140, 328, 344), outline=ink_rgb, width=10)
            pts = [(24, 48), (64, 48)]
        elif layout == "bust":
            hd.ellipse((104, 36, 280, 196), outline=ink_rgb, width=10)
            hd.rectangle((68, 204, 316, 348), outline=ink_rgb, width=10)
            pts = [(28, 48), (68, 48)]
        else:  # crest
            hd.polygon([(192, 32), (340, 128), (288, 344), (96, 344), (44, 128)], outline=ink_rgb, width=10)
            hd.line((192, 32, 192, 344), fill=ink_rgb, width=10)
            hd.ellipse((136, 148, 248, 252), outline=ink_rgb, width=10)
            pts = [(42, 30), (42, 66), (50, 48)]

        aa_line = np.dstack([
            np.asarray(hi.resize((96, 96), Image.Resampling.BOX), dtype=np.uint8),
            np.full((96, 96), 255, dtype=np.uint8),
        ])
        key = aa_line.copy()
        for (py, px), col_rgb in zip(pts, cols):
            key[py - 3 : py + 4, px - 3 : px + 4, :3] = col_rgb
        truth, *_ = recolour.transfer_colour_key(
            aa_line, key_rgba=key, paper=paper, paper_tolerance=20, underfill_aa=True
        )
        _save_rgba(cdir / "image.png", aa_line)
        _save_rgba(cdir / "key.png", key)
        _save_rgba(cdir / "truth.png", truth)
        cases.append({
            "id": cid_name,
            "style": st,
            "subject": sb,
            "image": f"cases/{cid_name}/image.png",
            "files": {"key": f"cases/{cid_name}/key.png", "truth": f"cases/{cid_name}/truth.png"},
            "props": {
                **_props(aa_line),
                "key_kind": "strokes",
                "paper": list(paper),
                "paper_tolerance": 20,
                "underfill_aa": True,
                "expected_holes": 0,
            },
            "tags": ["line_art_key", "aa_edge", "opaque"],
            "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
            "licence": LICENCE,
        })

    manifest = {
        "schema": harness.SCHEMA,
        "set": "lineart_keys",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "builder": "eval/artpipe/blocks/recolour/build_cases.py",
        "cases": cases,
    }
    m_path = set_dir / "manifest.json"
    m_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return m_path


def build_recolour_stress(val_root: Path) -> Path:
    set_dir = val_root / "recolour_stress"
    cases = []

    # A. 8 Multi-style smooth 2D chromatic + luminance gradients (across 6 styles)
    grad_specs = [
        ("gradient_smooth_2d", "painterly", "scene", (0.82, 0.14), (0.38, 0.24), (0.22, 0.52)),
        ("gradient_photo_dusk", "photoreal", "scene", (0.76, 0.18), (0.44, 0.20), (0.30, 0.48)),
        ("gradient_semireal_portrait_bg", "semi_real", "character", (0.68, 0.20), (0.50, 0.16), (0.42, 0.34)),
        ("gradient_cel_sky_dome", "cel_anime", "scene", (0.34, 0.26), (0.56, 0.28), (0.84, 0.12)),
        ("gradient_vector_ui_banner", "flat_vector", "object", (0.28, 0.46), (0.62, 0.22), (0.74, 0.18)),
        ("gradient_toon3d_sphere_glow", "toon_3d", "object", (0.74, 0.16), (0.32, 0.42), (0.58, 0.26)),
        ("gradient_painterly_ocean", "painterly", "scene", (0.20, 0.22), (0.58, 0.26), (0.70, 0.22)),
        ("gradient_photoreal_studio_sweep", "photoreal", "object", (0.62, 0.22), (0.54, 0.20), (0.46, 0.28)),
    ]
    for cid_name, st, sb, rc, gc, bc in grad_specs:
        cdir = set_dir / "cases" / cid_name
        h, w = 128, 192
        yy = np.linspace(0.10, 0.92, h)[:, None]
        xx = np.linspace(0.0, 1.0, w)[None, :]
        r = np.clip((rc[0] * yy + rc[1] * np.cos(xx * np.pi)) * 255.0, 0, 255).astype(np.uint8)
        g = np.clip((gc[0] * yy + gc[1] * xx) * 255.0, 0, 255).astype(np.uint8)
        b = np.clip((bc[0] * yy + bc[1] * (1.0 - xx)) * 255.0, 0, 255).astype(np.uint8)
        grad = np.dstack([r, g, b, np.full((h, w), 255, dtype=np.uint8)])
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[12:116, 16:176] = 255
        _save_rgba(cdir / "image.png", grad)
        _save_l(cdir / "mask.png", mask)
        cases.append({
            "id": cid_name,
            "style": st,
            "subject": sb,
            "image": f"cases/{cid_name}/image.png",
            "masks": {"main": f"cases/{cid_name}/mask.png"},
            "props": _props(grad),
            "tags": ["gradient", "smooth_ramp", "stress"],
            "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
            "licence": LICENCE,
        })

    # B. 8 Multi-style near-palette & exact-palette Voronoi boundary sheets (across 6 styles)
    near_specs = [
        ("near_palette_patches", "pixel_art", "object", ["#1d2b53", "#7e2553", "#008751", "#ab5236", "#ff77a8", "#ffccaa"]),
        ("near_palette_pixel_hero", "pixel_art", "character", ["#1a1c2c", "#5d275d", "#b13e53", "#ef7d57", "#ffcd75", "#38b764"]),
        ("near_palette_vector_badges", "flat_vector", "object", ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#e0fbfc"]),
        ("near_palette_vector_hud", "flat_vector", "scene", ["#0f172a", "#1e3a8a", "#3b82f6", "#93c5fd", "#f59e0b", "#fef3c7"]),
        ("near_palette_cel_outfit", "cel_anime", "character", ["#222034", "#45283c", "#663931", "#8f563b", "#df7126", "#d9a066"]),
        ("near_palette_line_diagram", "line_art", "object", ["#18181b", "#52525b", "#a1a1aa", "#f4f4f5", "#dc2626", "#2563eb"]),
        ("near_palette_toon3d_blocks", "toon_3d", "object", ["#312e81", "#4f46e5", "#ec4899", "#f43f5e", "#facc15", "#22c55e"]),
        ("near_palette_painterly_swatches", "painterly", "scene", ["#2c1810", "#6b3e26", "#a86c44", "#d9ad7c", "#486b5c", "#8ab09e"]),
    ]
    for cid_name, st, sb, pal in near_specs:
        cdir = set_dir / "cases" / cid_name
        pal_rgb = [colour.hex_to_rgb(c) for c in pal]
        near = np.zeros((96, 144, 4), dtype=np.uint8)
        for idx, base in enumerate(pal_rgb):
            x0, x1 = idx * 24, (idx + 1) * 24
            near[:48, x0:x1] = (*base, 255)
            perturbed = tuple(int(np.clip(v + (3 if (i + idx) % 2 == 0 else -3), 0, 255)) for i, v in enumerate(base))
            near[48:, x0:x1] = (*perturbed, 255)
        _save_rgba(cdir / "image.png", near)
        cases.append({
            "id": cid_name,
            "style": st,
            "subject": sb,
            "image": f"cases/{cid_name}/image.png",
            "props": {**_props(near), "target_palette": pal},
            "tags": ["near_palette", "stress"],
            "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
            "licence": LICENCE,
        })

    # C. 8 Multi-style pure achromatic (black/white/grey) + chromatic accent studies (across all 8 styles)
    ach_specs = [
        ("achromatic_ramp_with_accent", "flat_vector", "object", (204, 58, 48)),
        ("achromatic_photo_silverware", "photoreal", "object", (48, 132, 204)),
        ("achromatic_semireal_charcoal", "semi_real", "character", (188, 74, 128)),
        ("achromatic_painterly_grisaille", "painterly", "scene", (208, 152, 54)),
        ("achromatic_cel_manga_accent", "cel_anime", "character", (218, 52, 78)),
        ("achromatic_line_ink_wash", "line_art", "scene", (54, 156, 134)),
        ("achromatic_pixel_gameboy_mono", "pixel_art", "object", (136, 84, 212)),
        ("achromatic_toon3d_clay_render", "toon_3d", "character", (64, 168, 92)),
    ]
    for k, (cid_name, st, sb, accent_rgb) in enumerate(ach_specs):
        cdir = set_dir / "cases" / cid_name
        ach = np.zeros((96, 128, 4), dtype=np.uint8)
        levels = np.linspace(0, 255, 128).round().astype(np.uint8)[None, :]
        if k % 2 == 1:
            levels = ((levels // 16) * 17).astype(np.uint8)
        ach[:64, :, 0] = levels
        ach[:64, :, 1] = levels
        ach[:64, :, 2] = levels
        ach[:64, :, 3] = 255
        ach[64:, :48] = (0, 0, 0, 255)
        ach[64:, 48:96] = (255, 255, 255, 255)
        ach[64:, 96:] = (*accent_rgb, 255)
        _save_rgba(cdir / "image.png", ach)
        cases.append({
            "id": cid_name,
            "style": st,
            "subject": sb,
            "image": f"cases/{cid_name}/image.png",
            "props": _props(ach),
            "tags": ["achromatic", "stress"],
            "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
            "licence": LICENCE,
        })

    # D. 7 Multi-style shaded Fitzpatrick I-VI skin-tone studies (across 7 styles)
    skin_bases = [
        (248, 216, 194),
        (236, 192, 162),
        (214, 162, 126),
        (182, 126, 90),
        (134, 86, 58),
        (82, 50, 36),
    ]
    skin_specs = [
        ("skin_tones_fitzpatrick", "semi_real", "smooth"),
        ("skin_tones_photoreal_keylight", "photoreal", "smooth"),
        ("skin_tones_painterly_warm", "painterly", "brush"),
        ("skin_tones_cel_twotone", "cel_anime", "cel2"),
        ("skin_tones_vector_flat3", "flat_vector", "cel3"),
        ("skin_tones_toon3d_rim", "toon_3d", "smooth"),
        ("skin_tones_pixel_clusters", "pixel_art", "pixel"),
    ]
    gy, gx = np.mgrid[-16:16, -16:16]
    rad2 = (gx / 14.0) ** 2 + (gy / 14.0) ** 2
    inside = rad2 <= 1.0
    nz = np.sqrt(np.maximum(0.0, 1.0 - rad2))
    raw_shade = np.clip(0.25 + 0.75 * np.maximum(0.0, -0.35 * (gx / 14.0) - 0.45 * (gy / 14.0) + 0.82 * nz), 0.14, 1.06)
    for cid_name, st, mode_sh in skin_specs:
        cdir = set_dir / "cases" / cid_name
        skin_img = np.full((96, 192, 4), (38, 42, 48, 255), dtype=np.uint8)
        skin_mask = np.zeros((96, 192), dtype=np.uint8)
        if mode_sh == "cel2":
            shade = np.where(raw_shade >= 0.58, 0.96, 0.52)
        elif mode_sh == "cel3":
            shade = np.where(raw_shade >= 0.78, 1.02, np.where(raw_shade >= 0.45, 0.76, 0.44))
        elif mode_sh == "pixel":
            q_sh = (np.round(raw_shade[::2, ::2] * 5.0) / 5.0)
            shade = np.repeat(np.repeat(q_sh, 2, axis=0), 2, axis=1)
        elif mode_sh == "brush":
            rng_b = np.random.default_rng(77)
            shade = np.clip(raw_shade + rng_b.normal(0.0, 0.03, size=raw_shade.shape), 0.14, 1.06)
        else:
            shade = raw_shade
        for idx, base_rgb in enumerate(skin_bases):
            cx, cy = 16 + idx * 32, 48
            base_lin = colour.srgb_to_linear(np.array(base_rgb, dtype=np.uint8), scale="byte")
            lit_lin = np.clip(base_lin[None, None, :] * shade[..., None], 0.0, 1.0)
            patch = skin_img[cy - 16 : cy + 16, cx - 16 : cx + 16, :3]
            patch[inside] = colour.linear_to_srgb(lit_lin)[inside]
            m_patch = skin_mask[cy - 16 : cy + 16, cx - 16 : cx + 16]
            m_patch[inside] = 255
        _save_rgba(cdir / "image.png", skin_img)
        _save_l(cdir / "mask.png", skin_mask)
        cases.append({
            "id": cid_name,
            "style": st,
            "subject": "character",
            "image": f"cases/{cid_name}/image.png",
            "masks": {"main": f"cases/{cid_name}/mask.png"},
            "props": _props(skin_img),
            "tags": ["skin_tones", "shaded", "stress"],
            "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
            "licence": LICENCE,
        })

    # E. 6 Tiny <=48px multi-style sprite/icon badges (bringing tiny_sprite >= 16 items across 6 styles!)
    tiny_specs = [
        ("tiny_pixel_gem_24", "pixel_art", "object", 24, (214, 62, 88)),
        ("tiny_vector_coin_32", "flat_vector", "object", 32, (232, 182, 54)),
        ("tiny_cel_slime_36", "cel_anime", "character", 36, (72, 174, 218)),
        ("tiny_line_rune_40", "line_art", "object", 40, (142, 98, 198)),
        ("tiny_toon3d_orb_44", "toon_3d", "object", 44, (74, 188, 122)),
        ("tiny_painterly_charm_48", "painterly", "object", 48, (198, 112, 62)),
    ]
    for cid_name, st, sb, dim, rgb0 in tiny_specs:
        cdir = set_dir / "cases" / cid_name
        yy_t, xx_t = np.mgrid[0:dim, 0:dim]
        c_mid = (dim - 1) / 2.0
        r_norm = np.hypot(xx_t - c_mid, yy_t - c_mid) / (dim * 0.40)
        in_t = r_norm <= 1.0
        sh_t = np.clip(1.05 - 0.55 * r_norm, 0.35, 1.05)
        arr_t = np.zeros((dim, dim, 4), dtype=np.uint8)
        for ch_i, v0 in enumerate(rgb0):
            arr_t[..., ch_i] = np.where(in_t, np.clip(v0 * sh_t, 0, 255).round(), 0).astype(np.uint8)
        arr_t[..., 3] = np.where(in_t, 255, 0).astype(np.uint8)
        _save_rgba(cdir / "image.png", arr_t)
        cases.append({
            "id": cid_name,
            "style": st,
            "subject": sb,
            "image": f"cases/{cid_name}/image.png",
            "cutout": f"cases/{cid_name}/image.png",
            "props": _props(arr_t),
            "tags": ["tiny", "sprite", "stress"],
            "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
            "licence": LICENCE,
        })

    # F. Soft cutout, fringed sprite, hard-mask AA emblem, ISO sensor noise (3 styles), dark-ink cel, RGB weight mask
    cdir = set_dir / "cases/transparent_soft_cutout"
    yy, xx = np.mgrid[0:96, 0:96]
    dist = np.hypot(xx - 48.0, yy - 48.0)
    alpha = np.clip((40.0 - dist) / 8.0, 0.0, 1.0)
    alpha_u8 = np.rint(alpha * 255.0).astype(np.uint8)
    rgb_c = np.zeros((96, 96, 3), dtype=np.uint8)
    rgb_c[..., 0] = np.clip(190 - dist * 1.8, 0, 255).astype(np.uint8)
    rgb_c[..., 1] = np.clip(75 + (96 - yy) * 0.9, 0, 255).astype(np.uint8)
    rgb_c[..., 2] = 110
    rgb_c[alpha_u8 == 0] = 0
    soft_cut = np.dstack([rgb_c, alpha_u8])
    _save_rgba(cdir / "image.png", soft_cut)
    cases.append({
        "id": "transparent_soft_cutout",
        "style": "toon_3d",
        "subject": "object",
        "image": "cases/transparent_soft_cutout/image.png",
        "cutout": "cases/transparent_soft_cutout/image.png",
        "props": _props(soft_cut),
        "tags": ["transparent_edges", "soft_alpha", "stress"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    cdir = set_dir / "cases/transparent_fringed_sprite"
    fringe = soft_cut.copy()
    semi = (alpha_u8 > 0) & (alpha_u8 < 240)
    af = (alpha_u8[semi].astype(np.float32) / 255.0)[:, None]
    fringe[semi, :3] = np.rint(fringe[semi, :3] * af + np.array([255.0, 0.0, 255.0]) * (1.0 - af)).clip(0, 255).astype(np.uint8)
    _save_rgba(cdir / "image.png", fringe)
    _save_rgba(cdir / "truth.png", soft_cut)
    cases.append({
        "id": "transparent_fringed_sprite",
        "style": "pixel_art",
        "subject": "character",
        "image": "cases/transparent_fringed_sprite/image.png",
        "files": {"truth": "cases/transparent_fringed_sprite/truth.png"},
        "props": _props(fringe),
        "tags": ["transparent_edges", "fringed_cutout", "stress"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    cdir = set_dir / "cases/hard_mask_aa_emblem"
    hi_m = Image.new("L", (384, 384), 0)
    ImageDraw.Draw(hi_m).ellipse((64, 56, 320, 328), fill=255)
    aa_cov = np.asarray(hi_m.resize((96, 96), Image.Resampling.BOX), dtype=np.float64) / 255.0
    yy96, xx96 = np.mgrid[0:96, 0:96]
    shade96 = np.clip(0.45 + 0.55 * ((96 - yy96) / 96.0 * 0.6 + (96 - xx96) / 96.0 * 0.4), 0.3, 1.0)[..., None]
    fg_red_lin = colour.srgb_to_linear(np.array([218, 44, 48], dtype=np.uint8), scale="byte") * shade96
    fg_blue_lin = colour.srgb_to_linear(np.array([44, 96, 218], dtype=np.uint8), scale="byte") * shade96
    bg_green_lin = np.broadcast_to(
        colour.srgb_to_linear(np.array([42, 152, 68], dtype=np.uint8), scale="byte"), (96, 96, 3)
    )
    src_aa = np.dstack([
        colour.linear_to_srgb(aa_cov[..., None] * fg_red_lin + (1.0 - aa_cov[..., None]) * bg_green_lin),
        np.full((96, 96), 255, dtype=np.uint8),
    ])
    truth_aa = np.dstack([
        colour.linear_to_srgb(aa_cov[..., None] * fg_blue_lin + (1.0 - aa_cov[..., None]) * bg_green_lin),
        np.full((96, 96), 255, dtype=np.uint8),
    ])
    hard_m = np.where(aa_cov >= 0.30, 255, 0).astype(np.uint8)
    _save_rgba(cdir / "image.png", src_aa)
    _save_l(cdir / "mask.png", hard_m)
    _save_rgba(cdir / "truth.png", truth_aa)
    cases.append({
        "id": "hard_mask_aa_emblem",
        "style": "flat_vector",
        "subject": "object",
        "image": "cases/hard_mask_aa_emblem/image.png",
        "masks": {"main": "cases/hard_mask_aa_emblem/mask.png"},
        "files": {"truth": "cases/hard_mask_aa_emblem/truth.png"},
        "props": {**_props(src_aa), "target_color": "#2c60da"},
        "tags": ["aa_edge", "hard_mask", "stress"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    noise_specs = [
        ("photo_iso_sensor_noise", "photoreal", "scene", 9.5, 20261217),
        ("semireal_film_grain_portrait", "semi_real", "character", 8.0, 20261218),
        ("painterly_canvas_grain", "painterly", "scene", 8.5, 20261219),
        ("toon3d_path_trace_noise", "toon_3d", "object", 7.5, 20261220),
    ]
    for cid_name, st, sb, sigma, rseed in noise_specs:
        cdir = set_dir / "cases" / cid_name
        rng = np.random.default_rng(rseed)
        yy_n = np.linspace(0.22, 0.82, 97)[:, None]
        xx_n = np.linspace(0.18, 0.86, 131)[None, :]
        clean_r = 155.0 * yy_n + 42.0 * xx_n
        clean_g = 112.0 * yy_n + 52.0 * (1.0 - xx_n)
        clean_b = 86.0 * yy_n + 68.0 * xx_n
        noisy_rgb = np.clip(
            np.stack([clean_r, clean_g, clean_b], axis=-1) + rng.normal(0.0, sigma, size=(97, 131, 3)),
            0,
            255,
        ).round().astype(np.uint8)
        noisy_rgba = np.dstack([noisy_rgb, np.full((97, 131), 255, dtype=np.uint8)])
        n_mask = np.zeros((97, 131), dtype=np.uint8)
        n_mask[12:85, 15:116] = 255
        _save_rgba(cdir / "image.png", noisy_rgba)
        _save_l(cdir / "mask.png", n_mask)
        cases.append({
            "id": cid_name,
            "style": st,
            "subject": sb,
            "image": f"cases/{cid_name}/image.png",
            "masks": {"main": f"cases/{cid_name}/mask.png"},
            "props": _props(noisy_rgba),
            "tags": ["photo_noise", "odd_size", "stress"],
            "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
            "licence": LICENCE,
        })

    cdir = set_dir / "cases/cel_dark_ink_garment"
    cel = np.full((112, 96, 4), (242, 244, 248, 255), dtype=np.uint8)
    cel[18:96, 18:48, :3] = (196, 68, 72)
    cel[18:96, 48:78, :3] = (142, 42, 48)
    cel[18:96, [18, 19, 77, 78], :3] = (12, 12, 16)
    cel[[18, 19, 94, 95], 18:79, :3] = (12, 12, 16)
    cel[32:82, 47:49, :3] = (12, 12, 16)
    c_mask = np.zeros((112, 96), dtype=np.uint8)
    c_mask[18:96, 18:79] = 255
    _save_rgba(cdir / "image.png", cel)
    _save_l(cdir / "mask.png", c_mask)
    cases.append({
        "id": "cel_dark_ink_garment",
        "style": "cel_anime",
        "subject": "character",
        "image": "cases/cel_dark_ink_garment/image.png",
        "masks": {"main": "cases/cel_dark_ink_garment/mask.png"},
        "props": _props(cel),
        "tags": ["dark_lines", "stress"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    cdir = set_dir / "cases/modular_rgb_weights_shield"
    yy_s, xx_s = np.mgrid[0:96, 0:96]
    sh = np.clip(180 - (yy_s - 20) * 1.1, 70, 220).astype(np.uint8)
    shield = np.zeros((96, 96, 4), dtype=np.uint8)
    in_shield = (np.abs(xx_s - 48) <= 30) & (yy_s >= 14) & (yy_s <= 82)
    shield[in_shield, 0] = sh[in_shield]
    shield[in_shield, 1] = sh[in_shield]
    shield[in_shield, 2] = sh[in_shield]
    shield[in_shield, 3] = 255
    w_rgb = np.zeros((96, 96, 3), dtype=np.uint8)
    w_rgb[in_shield & (xx_s < 48), 0] = 255
    w_rgb[in_shield & (xx_s >= 48), 1] = 255
    boss = in_shield & (np.hypot(xx_s - 48, yy_s - 48) <= 11)
    w_rgb[boss] = (0, 0, 255)
    _save_rgba(cdir / "image.png", shield)
    _save_rgb(cdir / "weights.png", w_rgb)
    cases.append({
        "id": "modular_rgb_weights_shield",
        "style": "toon_3d",
        "subject": "object",
        "image": "cases/modular_rgb_weights_shield/image.png",
        "masks": {"weights": "cases/modular_rgb_weights_shield/weights.png"},
        "props": _props(shield),
        "tags": ["tint_mask", "stress"],
        "source": {"kind": "procedural", "sha256": _sha(cdir / "image.png")},
        "licence": LICENCE,
    })

    manifest = {
        "schema": harness.SCHEMA,
        "set": "recolour_stress",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "builder": "eval/artpipe/blocks/recolour/build_cases.py",
        "cases": cases,
    }
    m_path = set_dir / "manifest.json"
    m_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return m_path


def build_all(val_root: Path | None = None) -> dict:
    root = Path(val_root) if val_root else harness.validation_root()
    p1 = build_lineart_keys(root)
    p2 = build_recolour_stress(root)
    return {"ok": True, "root": str(root), "manifests": [str(p1), str(p2)]}


if __name__ == "__main__":
    print(json.dumps(build_all()))

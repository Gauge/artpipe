"""Deterministic builder for data/artpipe/validation/vectorise_corpus (local validation fixtures).

Generates 80 procedural cases (icons, logos with SIL OFL 1.1 lettering and enclosed counters,
1-2 px thin-stroke drawings including uneven-paper adaptive-threshold pages, 8-14 px tiny-text UI
chips, and smooth axial/radial/conic gradient graphics), each with recorded licences and ground-truth
reference masks/palettes where exact vector shapes exist prior to anti-aliasing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_REL = {
    "lato": "lato.ttf",
    "serif": "librebaskerville.ttf",
    "pixel": "pressstart2p.ttf",
}

OFL_LICENCE = "SIL-OFL-1.1 (Google Fonts Lato / Libre Baskerville / Press Start 2P; validation only, see docs/artpipe/LICENSES.md)"
BUILDER_VERSION = 10
PROC_LICENCE = "Artpipe internal procedural validation fixture (CC0-1.0 / project-owned)"


def _fonts_dir(validation_root: Path) -> Path:
    return validation_root.parent / "battery/fonts"


def _star_points(cx: float, cy: float, r_outer: float, r_inner: float, n: int = 5, phase: float = -math.pi / 2):
    pts = []
    for i in range(2 * n):
        r = r_outer if i % 2 == 0 else r_inner
        ang = phase + i * math.pi / n
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _reg_poly(cx: float, cy: float, r: float, n: int, phase: float = -math.pi / 2):
    return [(cx + r * math.cos(phase + 2 * math.pi * i / n), cy + r * math.sin(phase + 2 * math.pi * i / n)) for i in range(n)]


def _supersample_pair(size: tuple[int, int], scale: int, draw_fn, palette_rgba: list[tuple[int, int, int, int]], *, transparent: bool = True):
    """Draw at scale*size; image.png is the area box average, truth.png the area-plurality palette label."""
    w, h = size
    W, H = w * scale, h * scale
    bg = (0, 0, 0, 0) if transparent else palette_rgba[0]
    hi = Image.new("RGBA", (W, H), bg)
    draw_fn(hi, scale)

    hi_arr = np.asarray(hi, dtype=np.float32)
    # Premultiplied area box filter for physically accurate anti-aliased rasterisation
    a = hi_arr[..., 3:4] / 255.0
    pm = hi_arr[..., :3] * a
    pm_blk = pm.reshape(h, scale, w, scale, 3).mean(axis=(1, 3))
    a_blk = a.reshape(h, scale, w, scale, 1).mean(axis=(1, 3))
    out_rgb = np.where(a_blk > 1e-6, pm_blk / np.maximum(a_blk, 1e-6), 0.0)
    aa_arr = np.concatenate([np.clip(np.rint(out_rgb), 0, 255), np.clip(np.rint(a_blk * 255.0), 0, 255)], axis=-1).astype(np.uint8)
    aa_arr[aa_arr[..., 3] == 0, :3] = 0

    # Ground truth: the area-plurality label of each pixel (transparent counts), snapped to palette_rgba.
    # A centre sample would contradict the box-filtered input wherever the centre label covers under half.
    import derive
    hi_np = np.asarray(hi, dtype=np.uint8)
    pal_rgb = np.asarray([p[:3] for p in palette_rgba if p[3] >= 128], dtype=np.int32)
    opaque = hi_np[..., 3] > 0
    lab = np.full((H, W), -1, np.int32)
    if np.any(opaque) and len(pal_rgb):
        d2 = np.sum((hi_np[opaque, :3].astype(np.int32)[:, None, :] - pal_rgb[None, :, :]) ** 2, axis=-1)
        lab[opaque] = np.argmin(d2, axis=-1)
    t_idx = derive.plurality(lab, scale, alpha=hi_np[..., 3] / 255.0)
    gt_arr = np.zeros((h, w, 4), dtype=np.uint8)
    gt_arr[t_idx >= 0, :3] = pal_rgb[t_idx[t_idx >= 0]].astype(np.uint8)
    gt_arr[t_idx >= 0, 3] = 255

    return Image.fromarray(aa_arr, mode="RGBA"), Image.fromarray(gt_arr, mode="RGBA")


def build_vectorise_corpus(validation_root: Path, *, force: bool = False) -> Path:
    dest = Path(validation_root) / "vectorise_corpus"
    manifest_path = dest / "manifest.json"
    if manifest_path.is_file() and not force:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        if doc.get("builder_version") == BUILDER_VERSION:
            return manifest_path

    img_dir = dest / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    fdir = _fonts_dir(Path(validation_root))
    f_lato = str(fdir / FONT_REL["lato"])
    f_serif = str(fdir / FONT_REL["serif"])
    f_pixel = str(fdir / FONT_REL["pixel"])

    cases: list[dict] = []

    # ------------------------------------------------------------------
    # 1. 16 Multi-style Icons (including White+Black+Grey AA fringe traps & small shapes)
    # ------------------------------------------------------------------
    icon_specs = [
        ("icon_00_shield_wbg", "flat_vector", "object", [(14, 16, 22, 255), (244, 245, 248, 255), (128, 130, 134, 255), (224, 60, 52, 255)], "shield"),
        ("icon_01_compass_gold", "flat_vector", "object", [(22, 38, 68, 255), (246, 202, 68, 255), (242, 246, 252, 255), (214, 72, 56, 255)], "compass"),
        ("icon_02_cel_potion", "cel_anime", "object", [(26, 20, 42, 255), (76, 204, 232, 255), (244, 248, 252, 255), (236, 108, 164, 255), (146, 134, 162, 255)], "potion"),
        ("icon_03_cel_wings_crest", "cel_anime", "object", [(18, 22, 34, 255), (248, 248, 252, 255), (132, 136, 146, 255), (84, 152, 240, 255)], "crest"),
        ("icon_04_cel_star_wand", "cel_anime", "object", [(34, 22, 48, 255), (250, 214, 74, 255), (242, 112, 148, 255), (250, 248, 255, 255)], "wand"),
        ("icon_05_line_monogram_ring", "line_art", "object", [(20, 22, 26, 255), (246, 244, 238, 255), (133, 132, 129, 255)], "ring"),
        ("icon_06_line_lantern_seal", "line_art", "object", [(24, 26, 32, 255), (248, 246, 240, 255), (196, 76, 56, 255)], "seal"),
        ("icon_07_line_key_emblem", "line_art", "object", [(16, 18, 22, 255), (242, 242, 244, 255), (129, 130, 133, 255)], "key"),
        ("icon_08_toon_gem_badge", "toon_3d", "object", [(28, 34, 54, 255), (56, 196, 142, 255), (152, 244, 202, 255), (246, 250, 252, 255)], "gem"),
        ("icon_09_toon_crown_coin", "toon_3d", "object", [(48, 32, 18, 255), (244, 184, 44, 255), (252, 234, 136, 255), (216, 62, 58, 255)], "crown"),
        ("icon_10_toon_bolt_hex", "toon_3d", "object", [(18, 24, 38, 255), (246, 248, 252, 255), (132, 136, 144, 255), (250, 196, 46, 255)], "bolt"),
        ("icon_11_paint_sun_medallion", "painterly", "object", [(44, 30, 28, 255), (218, 124, 54, 255), (244, 214, 132, 255), (84, 138, 146, 255)], "sun"),
        ("icon_12_paint_leaf_sigil", "painterly", "object", [(28, 42, 34, 255), (86, 162, 96, 255), (206, 228, 168, 255), (222, 152, 76, 255)], "leaf"),
        ("icon_13_pixel_sword_shield", "pixel_art", "object", [(20, 22, 32, 255), (236, 240, 246, 255), (132, 140, 156, 255), (220, 64, 56, 255)], "pix_sword"),
        ("icon_14_pixel_chest_key", "pixel_art", "object", [(32, 20, 16, 255), (168, 96, 44, 255), (244, 204, 68, 255), (248, 246, 236, 255)], "pix_chest"),
        ("icon_15_flat_gear_meter", "flat_vector", "object", [(16, 18, 24, 255), (244, 246, 250, 255), (130, 132, 137, 255), (52, 152, 236, 255), (238, 92, 66, 255)], "gear"),
    ]

    for cid, style, subject, pal, kind in icon_specs:
        is_pix = style == "pixel_art"
        sz = (48, 48) if is_pix else (192, 192)
        sc = 1 if is_pix else 4

        def _draw_icon(im: Image.Image, s: int, pal=pal, kind=kind):
            d = ImageDraw.Draw(im)
            W, H = im.size
            cx, cy = W / 2.0, H / 2.0
            r = min(W, H) * 0.42
            # Outer polygon/circle
            if kind in ("shield", "bolt", "gem", "pix_sword"):
                d.polygon(_reg_poly(cx, cy, r, 6), fill=pal[0])
            elif kind in ("compass", "ring", "gear", "sun", "crown"):
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=pal[0])
            else:
                d.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=int(r * 0.28), fill=pal[0])

            # Inner contrasting shape (creates sharp step edge + enclosed ring)
            r2 = r * 0.74
            d.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], fill=pal[1])
            # Distinct third-colour side bars / accents (e.g. Grey next to White/Black edge)
            bw = max(2 * s, int(r * 0.16))
            d.rectangle([int(cx - r * 0.92), int(cy - bw), int(cx - r * 0.56), int(cy + bw)], fill=pal[2])
            d.rectangle([int(cx + r * 0.56), int(cy - bw), int(cx + r * 0.92), int(cy + bw)], fill=pal[2])

            # Central motif + counter hole
            c_acc = pal[3] if len(pal) > 3 else pal[0]
            d.polygon(_star_points(cx, cy, r * 0.48, r * 0.22, 5), fill=c_acc)
            rh = max(2 * s, r * 0.13)
            d.ellipse([cx - rh, cy - rh, cx + rh, cy + rh], fill=(0, 0, 0, 0))

            # Four small corner rivets / stars (>= 9 px at native scale: tests small-shape retention!)
            c_rivet = pal[4] if len(pal) > 4 else c_acc
            dr = max(1.5 * s, r * 0.075)
            for dx, dy in ((-0.54, -0.54), (0.54, -0.54), (-0.54, 0.54), (0.54, 0.54)):
                px, py = cx + dx * r, cy + dy * r
                d.ellipse([px - dr, py - dr, px + dr, py + dr], fill=c_rivet)

        aa_im, gt_im = _supersample_pair(sz, sc, _draw_icon, pal, transparent=True)
        rel_img = f"images/{cid}.png"
        rel_gt = f"images/{cid}_truth.png"
        aa_im.save(dest / rel_img)
        gt_im.save(dest / rel_gt)
        hex_pal = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b, a in pal if a >= 128]
        cases.append({
            "id": cid,
            "style": style,
            "subject": subject,
            "image": rel_img,
            "files": {"truth": rel_gt},
            "licence": PROC_LICENCE,
            "source": "procedural:vectorise_corpus/icons",
            "tags": ["icon", "flat_truth", "has_holes", "small_shapes"],
            "props": {"colors": len(hex_pal), "palette": hex_pal, "category": "icons"},
        })

    # ------------------------------------------------------------------
    # 2. 20 Multi-style Logos with Lettering & Enclosed Counters (SIL OFL 1.1 fonts)
    # ------------------------------------------------------------------
    logo_specs = [
        ("logo_00_orbit80", "flat_vector", f_lato, 40, "ORBIT 80", [(20, 28, 48, 255), (246, 248, 252, 255), (234, 84, 60, 255)]),
        ("logo_01_apex_pro", "flat_vector", f_lato, 38, "APEX PRO", [(248, 248, 250, 255), (18, 20, 26, 255), (129, 131, 136, 255), (46, 134, 228, 255)]),
        ("logo_02_quadra69", "flat_vector", f_lato, 38, "QUADRA 69", [(26, 44, 40, 255), (242, 214, 92, 255), (244, 248, 246, 255)]),
        ("logo_03_decode04", "flat_vector", f_lato, 38, "DECODE 04", [(32, 22, 52, 255), (92, 220, 184, 255), (248, 246, 252, 255)]),
        ("logo_04_pebble_co", "flat_vector", f_serif, 36, "pebble & co", [(244, 240, 232, 255), (32, 28, 26, 255), (198, 92, 64, 255)]),
        ("logo_05_boreal40", "cel_anime", f_lato, 40, "BOREAL 40", [(22, 26, 54, 255), (104, 212, 248, 255), (250, 250, 255, 255), (244, 108, 164, 255)]),
        ("logo_06_sakura98", "cel_anime", f_serif, 36, "adora 98", [(42, 20, 38, 255), (250, 188, 212, 255), (252, 248, 250, 255)]),
        ("logo_07_aero_gear", "cel_anime", f_lato, 38, "AERO 68", [(16, 20, 32, 255), (246, 248, 252, 255), (132, 136, 144, 255), (248, 198, 56, 255)]),
        ("logo_08_nova_opera", "cel_anime", f_serif, 36, "OPERA 06", [(26, 30, 58, 255), (248, 222, 104, 255), (244, 246, 254, 255)]),
        ("logo_09_line_atelier", "line_art", f_serif, 38, "gilded 80", [(250, 248, 242, 255), (20, 20, 24, 255)]),
        ("logo_10_line_press", "line_art", f_serif, 38, "BROAD 49", [(248, 248, 248, 255), (16, 18, 22, 255)]),
        ("logo_11_line_studio", "line_art", f_lato, 40, "RODEO 08", [(246, 246, 244, 255), (22, 24, 28, 255), (184, 58, 48, 255)]),
        ("logo_12_line_folio", "line_art", f_serif, 36, "pagoda 64", [(250, 248, 244, 255), (18, 20, 24, 255)]),
        ("logo_13_toon_turbo", "toon_3d", f_lato, 40, "TURBO 88", [(32, 24, 56, 255), (250, 196, 48, 255), (248, 250, 255, 255), (232, 72, 96, 255)]),
        ("logo_14_toon_badge", "toon_3d", f_lato, 38, "DROP 60", [(20, 44, 66, 255), (84, 218, 162, 255), (246, 250, 252, 255)]),
        ("logo_15_toon_board", "toon_3d", f_serif, 36, "abode 90", [(48, 30, 24, 255), (244, 174, 72, 255), (250, 244, 232, 255)]),
        ("logo_16_pix_arcade", "pixel_art", f_pixel, 16, "ARCADE 80", [(18, 20, 34, 255), (248, 212, 64, 255), (236, 68, 84, 255)]),
        ("logo_17_pix_quest", "pixel_art", f_pixel, 16, "POD 6940", [(24, 38, 32, 255), (116, 232, 136, 255), (244, 248, 242, 255)]),
        ("logo_18_pix_robo", "pixel_art", f_pixel, 16, "ROBO 08", [(28, 28, 44, 255), (96, 184, 248, 255), (248, 248, 252, 255)]),
        ("logo_19_pix_gold", "pixel_art", f_pixel, 16, "GOLD 46", [(40, 24, 20, 255), (246, 188, 52, 255), (250, 244, 224, 255)]),
    ]

    for cid, style, font_path, fsize, label, pal in logo_specs:
        is_pix = style == "pixel_art"
        sz = (192, 64) if is_pix else (320, 112)
        sc = 1 if is_pix else 3

        def _draw_logo(im: Image.Image, s: int, font_path=font_path, fsize=fsize, label=label, pal=pal):
            d = ImageDraw.Draw(im)
            W, H = im.size
            pad = 6 * s
            d.rounded_rectangle([pad, pad, W - pad, H - pad], radius=10 * s, fill=pal[0])
            # Emblem mark on left with counter hole
            er = H * 0.28
            ecx, ecy = pad + er + 10 * s, H / 2.0
            c_acc = pal[2] if len(pal) > 2 else pal[1]
            d.ellipse([ecx - er, ecy - er, ecx + er, ecy + er], fill=c_acc)
            ir = er * 0.44
            d.ellipse([ecx - ir, ecy - ir, ecx + ir, ecy + ir], fill=pal[0])
            if len(pal) > 3:
                d.rectangle([W - pad - 18 * s, pad + 8 * s, W - pad - 8 * s, H - pad - 8 * s], fill=pal[3])
                c_txt = pal[1]
            else:
                c_txt = pal[1]
            font = ImageFont.truetype(font_path, fsize * s)
            tx = int(ecx + er + 10 * s)
            bbox = d.textbbox((0, 0), label, font=font)
            ty = int((H - (bbox[3] - bbox[1])) / 2.0 - bbox[1])
            d.text((tx, ty), label, fill=c_txt, font=font)

        aa_im, gt_im = _supersample_pair(sz, sc, _draw_logo, pal, transparent=True)
        rel_img = f"images/{cid}.png"
        rel_gt = f"images/{cid}_truth.png"
        aa_im.save(dest / rel_img)
        gt_im.save(dest / rel_gt)
        hex_pal = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b, a in pal if a >= 128]
        cases.append({
            "id": cid,
            "style": style,
            "subject": "object",
            "image": rel_img,
            "files": {"truth": rel_gt},
            "licence": OFL_LICENCE,
            "source": "procedural+fonts:vectorise_corpus/logos",
            "tags": ["logo", "lettering", "counters", "flat_truth"],
            "props": {"colors": len(hex_pal), "palette": hex_pal, "text": label, "category": "logos_lettering"},
        })

    # ------------------------------------------------------------------
    # 3. 16 Hard-Case Thin-Stroke Drawings (1-2 px strokes + uneven paper lighting)
    # ------------------------------------------------------------------
    thin_styles = [
        ("thin_00_compass_rose", "line_art", False),
        ("thin_01_botanical_veins", "line_art", False),
        ("thin_02_arch_grid_uneven", "line_art", True),
        ("thin_03_filigree_uneven", "line_art", True),
        ("thin_04_cel_hair_wisps", "cel_anime", False),
        ("thin_05_cel_magic_circle", "cel_anime", False),
        ("thin_06_cel_crest_uneven", "cel_anime", True),
        ("thin_07_flat_circuit", "flat_vector", False),
        ("thin_08_flat_iso_wire", "flat_vector", False),
        ("thin_09_flat_contour_map", "flat_vector", True),
        ("thin_10_paint_etching", "painterly", False),
        ("thin_11_paint_crosshatch", "painterly", True),
        ("thin_12_paint_quill_scroll", "painterly", False),
        ("thin_13_semi_astrolabe", "semi_real", False),
        ("thin_14_semi_mechanical", "semi_real", True),
        ("thin_15_semi_pendulum", "semi_real", False),
    ]

    for idx, (cid, style, uneven_paper) in enumerate(thin_styles):
        W, H = 224, 224
        # Build crisp ground-truth ink mask at 3x supersampling with 1.3-2.0 px native stroke width
        sc = 3
        hi = Image.new("L", (W * sc, H * sc), 255)
        dh = ImageDraw.Draw(hi)
        sw = max(4, (4 + (idx % 2)))  # 4/3 = 1.33 px or 5/3 = 1.67 px native thin stroke!
        cx, cy = W * sc / 2.0, H * sc / 2.0
        for ring_r in (0.16, 0.28, 0.40):
            rr = W * sc * ring_r
            dh.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=0, width=sw)
        spokes = 8 + (idx % 5) * 2
        for k in range(spokes):
            ang = 2 * math.pi * k / spokes + idx * 0.1
            r0 = W * sc * 0.08
            r1 = W * sc * 0.43
            dh.line([(cx + r0 * math.cos(ang), cy + r0 * math.sin(ang)),
                     (cx + r1 * math.cos(ang), cy + r1 * math.sin(ang))], fill=0, width=sw)
        # Small enclosed corner eyelets (tests counter preservation on thin strokes!)
        er = W * sc * 0.045
        for dx, dy in ((-0.34, -0.34), (0.34, -0.34), (-0.34, 0.34), (0.34, 0.34)):
            dh.ellipse([cx + dx * W * sc - er, cy + dy * H * sc - er,
                        cx + dx * W * sc + er, cy + dy * H * sc + er], outline=0, width=sw)

        hi_arr = np.asarray(hi, dtype=np.float32).reshape(H, sc, W, sc).mean(axis=(1, 3))
        ink_cov = 1.0 - (hi_arr / 255.0)  # 0..1 ink coverage
        gt_mask = ink_cov >= 0.5  # area plurality: ink covers at least half the pixel

        if uneven_paper:
            # Smooth illumination vignette from 248 (top-left) down to 164 (bottom-right) so global threshold=128 fails without adaptive=True or clean paper margin!
            yy, xx = np.linspace(0, 1, H)[:, None], np.linspace(0, 1, W)[None, :]
            paper_luma = 246.0 - 74.0 * (0.55 * xx + 0.45 * yy)
            ink_luma = 24.0
            luma = paper_luma * (1.0 - ink_cov) + ink_luma * ink_cov
            rgb = np.stack([luma, luma * 0.98, luma * 0.94], axis=-1)
            rgba = np.concatenate([np.clip(np.rint(rgb), 0, 255), np.full((H, W, 1), 255.0)], axis=-1).astype(np.uint8)
        else:
            alpha = np.clip(np.rint(ink_cov * 255.0), 0, 255).astype(np.uint8)
            rgba = np.zeros((H, W, 4), dtype=np.uint8)
            rgba[..., :3] = (20, 24, 32)
            rgba[..., 3] = alpha
            rgba[rgba[..., 3] == 0, :3] = 0

        gt_rgba = np.zeros((H, W, 4), dtype=np.uint8)
        gt_rgba[gt_mask] = (20, 24, 32, 255)

        rel_img = f"images/{cid}.png"
        rel_gt = f"images/{cid}_truth.png"
        Image.fromarray(rgba, mode="RGBA").save(dest / rel_img)
        Image.fromarray(gt_rgba, mode="RGBA").save(dest / rel_gt)
        cases.append({
            "id": cid,
            "style": style,
            "subject": "object",
            "image": rel_img,
            "files": {"truth": rel_gt},
            "licence": PROC_LICENCE,
            "source": "procedural:vectorise_corpus/thin_strokes",
            "tags": ["thin_strokes", "hard_case", *(["uneven_paper"] if uneven_paper else ["transparent_ink"])],
            "props": {"adaptive": uneven_paper, "threshold": 112, "category": "hard_thin_strokes"},
        })

    # ------------------------------------------------------------------
    # 4. 16 Hard-Case Tiny-Text UI Chips & Stamps (8-14 px glyphs, SIL OFL 1.1)
    # ------------------------------------------------------------------
    tiny_specs = [
        ("tinytext_00_pix_hp80", "pixel_art", f_pixel, 8, "HP 80/80", [(18, 22, 34, 255), (246, 248, 252, 255)]),
        ("tinytext_01_pix_lv09", "pixel_art", f_pixel, 8, "LV.09 PRO", [(28, 20, 44, 255), (250, 214, 72, 255)]),
        ("tinytext_02_pix_atk14", "pixel_art", f_pixel, 8, "ATK+14 B", [(40, 18, 22, 255), (248, 236, 228, 255)]),
        ("tinytext_03_pix_key06", "pixel_art", f_pixel, 8, "KEY #068", [(16, 36, 32, 255), (124, 240, 168, 255)]),
        ("tinytext_04_flat_beta08", "flat_vector", f_lato, 13, "BETA 08", [(22, 30, 48, 255), (246, 248, 252, 255)]),
        ("tinytext_05_flat_v240", "flat_vector", f_lato, 13, "v2.40 PRO", [(246, 248, 250, 255), (20, 24, 32, 255)]),
        ("tinytext_06_flat_node68", "flat_vector", f_lato, 14, "NODE 68", [(26, 46, 42, 255), (244, 222, 96, 255)]),
        ("tinytext_07_flat_area09", "flat_vector", f_lato, 14, "AREA 09", [(44, 24, 54, 255), (248, 244, 252, 255)]),
        ("tinytext_08_cel_ep04", "cel_anime", f_lato, 13, "EP.04 HD", [(20, 24, 52, 255), (112, 218, 250, 255)]),
        ("tinytext_09_cel_rank90", "cel_anime", f_lato, 14, "RANK 90", [(46, 18, 36, 255), (252, 202, 224, 255)]),
        ("tinytext_10_cel_mode86", "cel_anime", f_serif, 14, "MODE 86", [(22, 26, 42, 255), (250, 246, 255, 255)]),
        ("tinytext_11_line_fig08", "line_art", f_serif, 14, "Fig. 08B", [(250, 248, 244, 255), (18, 20, 24, 255)]),
        ("tinytext_12_line_no46", "line_art", f_serif, 14, "No. 469", [(248, 248, 246, 255), (20, 20, 24, 255)]),
        ("tinytext_13_line_sec90", "line_art", f_lato, 13, "SEC 90A", [(248, 246, 242, 255), (22, 24, 28, 255)]),
        ("tinytext_14_toon_xp800", "toon_3d", f_lato, 14, "XP +800", [(32, 24, 58, 255), (250, 204, 56, 255)]),
        ("tinytext_15_toon_go64", "toon_3d", f_lato, 14, "GO! 64", [(18, 44, 62, 255), (116, 238, 188, 255)]),
    ]

    for cid, style, font_path, fsize, label, pal in tiny_specs:
        is_pix = style == "pixel_art"
        sz = (104, 24) if is_pix else (112, 32)
        sc = 1 if is_pix else 4
        probe = ImageDraw.Draw(Image.new("RGBA", sz))
        bbox = probe.textbbox((0, 0), label, font=ImageFont.truetype(font_path, fsize))
        tx = max(4, (sz[0] - (bbox[2] - bbox[0])) // 2 - bbox[0])
        ty = max(2, (sz[1] - (bbox[3] - bbox[1])) // 2 - bbox[1])

        # Glyphs drawn at sc x size: the input is the box-filtered drawing, the truth its centre sample.
        def _draw_text(im: Image.Image, s: int, font_path=font_path, fsize=fsize, label=label, pal=pal, tx=tx, ty=ty):
            ImageDraw.Draw(im).text((tx * s, ty * s), label, fill=pal[1], font=ImageFont.truetype(font_path, fsize * s))

        aa_im, gt_im = _supersample_pair(sz, sc, _draw_text, [pal[1]], transparent=True)
        if is_pix:
            arr = np.asarray(aa_im, dtype=np.uint8).copy()
            fg = arr[..., 3] >= 128
            arr[~fg] = 0
            arr[fg, :3] = pal[1][:3]
            arr[fg, 3] = 255
            aa_im = gt_im = Image.fromarray(arr, mode="RGBA")

        rel_img = f"images/{cid}.png"
        rel_gt = f"images/{cid}_truth.png"
        aa_im.save(dest / rel_img)
        gt_im.save(dest / rel_gt)
        cases.append({
            "id": cid,
            "style": style,
            "subject": "object",
            "image": rel_img,
            "files": {"truth": rel_gt},
            "licence": OFL_LICENCE,
            "source": "procedural+fonts:vectorise_corpus/tiny_text",
            "tags": ["tiny_text", "lettering", "counters", "hard_case"],
            "props": {"font_px": fsize, "text": label, "category": "hard_tiny_text", "colors": 1},
        })

    # ------------------------------------------------------------------
    # 5. 12 Multi-style Smooth Gradient Graphics (paired with 8 recolour_stress gradients = 20 total)
    # ------------------------------------------------------------------
    grad_specs = [
        ("grad_00_flat_sunset_pill", "flat_vector", "object", (244, 92, 68), (56, 36, 118), "axial"),
        ("grad_01_flat_mint_orb", "flat_vector", "object", (96, 236, 188), (22, 84, 136), "radial"),
        ("grad_02_cel_twilight_sky", "cel_anime", "scene", (250, 168, 124), (38, 48, 124), "axial"),
        ("grad_03_cel_aura_sphere", "cel_anime", "object", (132, 228, 252), (62, 34, 132), "radial"),
        ("grad_04_toon_gloss_button", "toon_3d", "object", (252, 216, 84), (196, 78, 32), "radial"),
        ("grad_05_toon_prism_sweep", "toon_3d", "object", (84, 212, 244), (228, 76, 162), "conic"),
        ("grad_06_paint_horizon_wash", "painterly", "scene", (236, 194, 132), (48, 86, 112), "axial"),
        ("grad_07_paint_ember_glow", "painterly", "object", (248, 188, 76), (72, 22, 28), "radial"),
        ("grad_08_semi_vignette_dome", "semi_real", "scene", (218, 228, 240), (34, 44, 62), "radial"),
        ("grad_09_semi_copper_ sheen", "semi_real", "object".strip(), (238, 168, 118), (68, 36, 26), "conic"),
        ("grad_10_photo_sky_ramp", "photoreal", "scene", (184, 218, 248), (24, 58, 112), "axial"),
        ("grad_11_photo_studio_falloff", "photoreal", "object", (236, 238, 242), (38, 40, 48), "radial"),
    ]

    for cid, style, subject, c0, c1, gkind in grad_specs:
        cid_clean = cid.replace(" ", "")
        W, H = 160, 160
        yy, xx = np.linspace(0.0, 1.0, H)[:, None], np.linspace(0.0, 1.0, W)[None, :]
        if gkind == "axial":
            t = np.clip(0.65 * yy + 0.35 * xx, 0.0, 1.0)
        elif gkind == "radial":
            t = np.clip(np.hypot(xx - 0.42, yy - 0.38) * 1.45, 0.0, 1.0)
        else:
            t = (np.arctan2(yy - 0.5, xx - 0.5) + math.pi) / (2.0 * math.pi)
        rgb = np.clip(
            np.rint((1.0 - t)[..., None] * np.asarray(c0, dtype=np.float32) + t[..., None] * np.asarray(c1, dtype=np.float32)),
            0,
            255,
        ).astype(np.uint8)
        if subject == "object":
            dist = np.hypot(xx - 0.5, yy - 0.5)
            fg = dist <= 0.43
            alpha = np.where(fg, 255, 0).astype(np.uint8)
            rgb[~fg] = 0
        else:
            alpha = np.full((H, W), 255, dtype=np.uint8)
        rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
        rel_img = f"images/{cid_clean}.png"
        Image.fromarray(rgba, mode="RGBA").save(dest / rel_img)
        cases.append({
            "id": cid_clean,
            "style": style,
            "subject": subject,
            "image": rel_img,
            "files": {},
            "licence": PROC_LICENCE,
            "source": "procedural:vectorise_corpus/gradients",
            "tags": ["gradient", "smooth_ramp", "hard_case"],
            "props": {"gradient_kind": gkind, "category": "hard_gradients"},
        })

    import derive
    for c in cases:
        # Facts every case carries: size, alpha kind and the exact truth palette.
        img = np.asarray(Image.open(dest / c["image"]).convert("RGBA"))
        a = img[..., 3]
        c["props"]["size"] = [int(img.shape[1]), int(img.shape[0])]
        c["props"]["alpha"] = "none" if a.min() == 255 else ("binary" if np.isin(a, (0, 255)).all() else "soft")
        if c["files"].get("truth"):
            t = np.asarray(Image.open(dest / c["files"]["truth"]).convert("RGBA"))
            c["props"]["truth_palette"] = derive._palette_of(t)
    cases.extend(derive.build_derived(Path(validation_root), dest))

    manifest = {
        "schema": "artpipe.block_cases/1",
        "builder": "eval/artpipe/blocks/vectorise/build_corpus.py",
        "builder_version": BUILDER_VERSION,
        "name": "vectorise_corpus",
        "blocks": ["vectorise"],
        "description": "Vectorise known-answer corpus: procedural icons, SIL OFL 1.1 logos with lettering counters, 1-2 px thin strokes, 8-14 px tiny text and gradients, plus derived flat characters, generated cel/flat images, line-art pages, pixel sprites and soft-alpha cutouts (derive.py).",
        "cases": cases,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/artpipe"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blocks import harness
    out = build_vectorise_corpus(harness.validation_root(), force=True)
    doc = json.loads(out.read_text(encoding="utf-8"))
    print(f"Built {len(doc['cases'])} cases at {out}")

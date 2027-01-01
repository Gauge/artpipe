"""Build the `textblock_cases` exact answer-key set for the `textblock` bench.

Renders known text (6 scripts, 3 sizes, 5 colour regimes, straight/rotated/curved_arc/curved_wave/multi_region
geometries, 3 outline regimes, and all 5 measurable coarse kinds plus ambiguous floating text) over known
clean pictures across `cel_anime`, `painterly`, `flat_vector`, `pixel_art` and `photoreal` styles, so the
exact tight letter mask (`truth_mask.png`), the exact hidden background pixels (`truth_clean.png`) and the
exact transparent text layer (`truth_text_layer.png`) are known by construction. Also includes 10 untouched
no-text pictures and 10 pictures carrying deliberate text-like non-text patterns (brickwork, picket fences,
window lattices, awning stripes, circuit traces, staff lines, geometric friezes, checkerboards, cross-hatch
and dashed borders).

    "$PY" eval/artpipe/blocks/textblock/build_cases.py [--root DIR] [--sources DIR]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / "tools" / "artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "artpipe"))
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SET = "textblock_cases"
STYLES = ("cel_anime", "painterly", "flat_vector", "pixel_art", "photoreal")
LICENCE = "CC0-1.0 / Apache-2.0 project known-answer textblock fixture (eval/artpipe/blocks/textblock/build_cases.py)"

FONT_PATHS = {
    "latin": (
        "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
        "/usr/share/fonts/redhat/RedHatDisplay-SemiBold.otf",
        "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf",
    ),
    "cyrillic": (
        "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
        "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf",
    ),
    "cjk": (
        "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc",
        "/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf",
    ),
    "japanese_kana": (
        "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc",
        "/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf",
    ),
    "korean": (
        "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc",
        "/usr/share/fonts/google-noto-sans-mono-cjk-vf-fonts/NotoSansMonoCJK-VF.ttc",
    ),
    "arabic": (
        "/usr/share/fonts/google-droid-sans-fonts/DroidKufi-Bold.ttf",
        "/usr/share/fonts/paktype-naskh-basic-fonts/PakTypeNaskhBasic.ttf",
        "/usr/share/fonts/google-noto-vf/NotoNaskhArabic[wght].ttf",
    ),
}

SCRIPT_STRINGS = {
    "latin": ("NORTH EXIT", "STAGE 04", "OPEN 24H", "STARLIGHT", "HARBOR", "CHAPTER 2", "SAMPLE 2026", "CAFE LUNA"),
    "cjk": ("東京車站", "欢迎光临", "第一章出发", "北口案内"),
    "japanese_kana": ("あたらしい冒険", "スタート画面", "まほうの森"),
    "korean": ("새로운 모험", "출입금지 구역", "별빛 상점"),
    "cyrillic": ("СЕВЕРНЫЙ", "ОТКРЫТО 24", "ГЛАВА ТРИ"),
    "arabic": ("الطريق الشمالي", "مرحبا بكم", "المخرج الشرقي"),
}

PATTERNS = (
    "brick_wall",
    "picket_fence",
    "window_lattice",
    "awning_stripes",
    "circuit_traces",
    "staff_lines",
    "wave_frieze",
    "checker_band",
    "cross_hatch",
    "dashed_border",
)


def _pick_font_path(script: str) -> str:
    for p in FONT_PATHS.get(script, FONT_PATHS["latin"]):
        if Path(p).is_file():
            return p
    for p in FONT_PATHS["latin"]:
        if Path(p).is_file():
            return p
    raise FileNotFoundError(f"No system TTF/OTF font found for script {script!r}")


def _font(script: str, px: int):
    path = _pick_font_path(script)
    ttc_idx = {"japanese_kana": 0, "korean": 1, "cjk": 2}.get(script, 0) if path.endswith(".ttc") else 0
    f = ImageFont.truetype(path, max(9, int(px)), index=ttc_idx)
    try:
        axes = f.get_variation_axes()
        if axes and axes[0].get("default", 400) < 400:
            vals = [650 if i == 0 else ax.get("default", 400) for i, ax in enumerate(axes)]
            f.set_variation_by_axes(vals)
    except (OSError, ValueError, AttributeError):
        pass
    return f


def _procedural_base(style: str, subject: str, seed: int, size=(640, 480)) -> Image.Image:
    """Fallback procedural multi-style base plate when no validation image folder is present."""
    from scipy import ndimage as ndi

    rng = np.random.default_rng(seed)
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if style == "flat_vector":
        im = Image.new("RGB", (w, h), (68, 122, 168))
        d = ImageDraw.Draw(im)
        d.polygon([(0, int(h * 0.65)), (w, int(h * 0.58)), (w, h), (0, h)], fill=(78, 148, 102))
        d.ellipse([int(w * 0.65), int(h * 0.12), int(w * 0.84), int(h * 0.36)], fill=(246, 212, 118))
        d.rectangle([int(w * 0.14), int(h * 0.38), int(w * 0.38), int(h * 0.72)], fill=(196, 104, 82))
        return im

    if style == "cel_anime":
        sky = np.stack(
            [
                105 + 70 * (yy / h),
                155 + 55 * (yy / h),
                225 - 25 * (yy / h),
            ],
            axis=-1,
        )
        im = Image.fromarray(np.clip(np.rint(sky), 0, 255).astype(np.uint8), "RGB")
        d = ImageDraw.Draw(im)
        d.ellipse([int(w * 0.25), int(h * 0.22), int(w * 0.72), int(h * 0.88)], fill=(228, 185, 165), outline=(28, 22, 32), width=3)
        d.polygon([(0, int(h * 0.74)), (w, int(h * 0.70)), (w, h), (0, h)], fill=(92, 158, 112), outline=(28, 22, 32))
        return im

    if style == "pixel_art":
        factor = 4
        sw, sh = w // factor, h // factor
        sm = Image.new("RGB", (sw, sh), (56, 84, 138))
        ds = ImageDraw.Draw(sm)
        ds.rectangle([0, int(sh * 0.68), sw, sh], fill=(74, 132, 78))
        ds.rectangle([int(sw * 0.20), int(sh * 0.36), int(sw * 0.46), int(sh * 0.68)], fill=(168, 102, 74))
        ds.ellipse([int(sw * 0.60), int(sh * 0.25), int(sw * 0.82), int(sh * 0.68)], fill=(98, 164, 92))
        return sm.resize((w, h), Image.Resampling.NEAREST)

    # Painterly or photoreal smooth multi-octave natural field
    n1 = ndi.zoom(rng.standard_normal((16, 20)).astype(np.float32), (h / 16.0, w / 20.0), order=3)[:h, :w]
    n2 = ndi.zoom(rng.standard_normal((48, 64)).astype(np.float32), (h / 48.0, w / 64.0), order=2)[:h, :w]
    n3 = rng.standard_normal((h, w)).astype(np.float32) * (1.8 if style == "photoreal" else 4.5)
    if style == "painterly":
        n2 = np.round(n2 * 2.5) / 2.5
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 95 + 55 * (yy / h) + 22 * n1 + 12 * n2 + n3
    base[..., 1] = 112 + 35 * (1.0 - yy / h) + 18 * n1 + 11 * n2 + n3
    base[..., 2] = 108 + 50 * (xx / w) - 16 * n1 + 10 * n2 + n3
    return Image.fromarray(np.clip(np.rint(base), 0, 255).astype(np.uint8), "RGB")


def _collect_clean_sources(sources_roots: list[Path]) -> dict[str, list[tuple[Path, str]]]:
    """Gather clean non-text pictures `(path, subject)` per style from validation/shipset folders."""
    import textblock

    by_style: dict[str, list[tuple[Path, str]]] = {s: [] for s in STYLES}
    preferred_sets = ("layer_real", "pose_scenes", "line_scenes", "scenes", "objects", "chars", "pixelgen")

    candidates: dict[str, list[tuple[Path, str]]] = {s: [] for s in STYLES}
    for sroot in sources_roots:
        if not sroot.is_dir():
            continue
        for sname in preferred_sets:
            mf = sroot / sname / "manifest.json"
            if not mf.is_file():
                continue
            doc = json.loads(mf.read_text(encoding="utf-8"))
            for c in doc.get("cases", []):
                st = c.get("style")
                if st not in by_style:
                    continue
                rel = c.get("image") or c.get("clean_image")
                if not rel:
                    continue
                p = sroot / sname / rel
                if p.is_file():
                    subj = c.get("subject") or ("character" if sname in ("chars", "pixelchars", "pose_scenes") else "scene")
                    candidates[st].append((p, subj))

    for st in STYLES:
        for p, subj in candidates[st]:
            if len(by_style[st]) >= 4:
                break
            with Image.open(p) as im:
                w, h = im.size
                min_req = 96 if st == "pixel_art" else 360
                if min(w, h) < min_req:
                    continue
                prep = _prepare_canvas(im.copy(), st)
            # Verify resized base picture has zero pre-existing detected text
            if textblock.find_text(prep)["count"] == 0:
                by_style[st].append((p, subj))
    return by_style


def _prepare_canvas(base_im: Image.Image, style: str, target_max: int = 768) -> Image.Image:
    im = base_im.convert("RGB")
    w, h = im.size
    if style == "pixel_art" and max(w, h) < 420:
        factor = max(2, int(round(480.0 / max(w, h))))
        return im.resize((w * factor, h * factor), Image.Resampling.NEAREST)
    if min(w, h) < 384 and style != "pixel_art":
        scale = 480.0 / float(min(w, h))
        return im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
    if max(w, h) > target_max:
        scale = target_max / float(max(w, h))
        nw, nh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        filt = Image.Resampling.NEAREST if style == "pixel_art" else Image.Resampling.LANCZOS
        return im.resize((nw, nh), filt)
    return im


def _shape_arabic_bitmap(text: str, font_path: str, font_px: int, fill_rgb: tuple[int, int, int, int], stroke_w: int, stroke_rgb: tuple[int, int, int, int]) -> Image.Image | None:
    """Render shaped RTL Arabic via `hb-view` when available, falling back to Pillow."""
    hb = shutil.which("hb-view")
    if not hb:
        return None
    import tempfile as tf

    with tf.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "hb.png"
        cmd = [
            hb,
            "--font-file",
            font_path,
            "--font-size",
            str(int(font_px)),
            "--direction=rtl",
            "--language=ar",
            "--margin=10",
            "--background=#00000000",
            "--foreground=#ffffff",
            "--output-format=png",
            f"--output-file={out_png}",
            text,
        ]
        done = subprocess.run(cmd, capture_output=True, check=False)
        if done.returncode != 0 or not out_png.is_file():
            return None
        mask_a = np.asarray(Image.open(out_png).convert("RGBA"), dtype=np.uint8)[..., 3]
    if not np.any(mask_a > 0):
        return None
    from scipy import ndimage as ndi

    h, w = mask_a.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    a_fill = mask_a.astype(np.float32) / 255.0
    if stroke_w > 0:
        dil = ndi.grey_dilation(mask_a, size=(2 * stroke_w + 1, 2 * stroke_w + 1)).astype(np.float32) / 255.0
        a_out = np.maximum(dil, a_fill) * (fill_rgb[3] / 255.0)
        # Composite fill over stroke
        s_rgb = np.asarray(stroke_rgb[:3], dtype=np.float32)
        f_rgb = np.asarray(fill_rgb[:3], dtype=np.float32)
        blend_t = np.where(a_out > 1e-3, a_fill / np.maximum(dil, 1e-3), 0.0)[..., None]
        rgb = np.clip(np.rint(f_rgb * blend_t + s_rgb * (1.0 - blend_t)), 0, 255).astype(np.uint8)
        out[..., :3] = rgb
        out[..., 3] = np.clip(np.rint(a_out * 255.0), 0, 255).astype(np.uint8)
    else:
        out[..., :3] = fill_rgb[:3]
        out[..., 3] = np.clip(np.rint(a_fill * fill_rgb[3]), 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def _render_word_stamp(
    text: str,
    *,
    script: str,
    font_px: int,
    fill_rgba: tuple[int, int, int, int],
    stroke_w: int = 0,
    stroke_rgba: tuple[int, int, int, int] = (20, 18, 26, 255),
    geometry: str = "straight",
    angle: float = 0.0,
    pixel_grid: int = 0,
) -> Image.Image:
    """Render one styled text stamp onto a tight padded RGBA canvas."""
    if pixel_grid >= 2:
        # Render at native pixel-art grid resolution with binary alpha, then upscale nearest!
        small_px = max(10, int(round(font_px / float(pixel_grid))))
        small_sw = max(1, stroke_w // pixel_grid) if stroke_w > 0 else 0
        f = _font(script, small_px)
        dummy = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
        bb = dummy.textbbox((0, 0), text, font=f, stroke_width=small_sw)
        sw = max(8, bb[2] - bb[0] + 8)
        sh = max(8, bb[3] - bb[1] + 8)
        can = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        ImageDraw.Draw(can).text(
            (4 - bb[0], 4 - bb[1]),
            text,
            font=f,
            fill=fill_rgba,
            stroke_width=small_sw,
            stroke_fill=(stroke_rgba[:3] + (fill_rgba[3],)) if small_sw > 0 else None,
        )
        arr = np.asarray(can).copy()
        a_thr = max(24, min(104, int(round(0.45 * fill_rgba[3]))))
        arr[..., 3] = np.where(arr[..., 3] >= a_thr, fill_rgba[3], 0)
        arr[arr[..., 3] == 0, :3] = 0
        return Image.fromarray(arr, "RGBA").resize((sw * pixel_grid, sh * pixel_grid), Image.Resampling.NEAREST)

    if script == "arabic" and geometry in ("straight", "rotated"):
        shaped = _shape_arabic_bitmap(text, _pick_font_path("arabic"), font_px, fill_rgba, stroke_w, stroke_rgba)
        if shaped is not None:
            if abs(angle) > 0.5:
                shaped = shaped.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
            return shaped

    f = _font(script, font_px)
    eff_stroke = (stroke_rgba[:3] + (fill_rgba[3],)) if stroke_w > 0 else None

    if geometry in ("curved_arc", "curved_wave"):
        # Measure character advances so characters curve smoothly along an arc or wave
        dummy = ImageDraw.Draw(Image.new("RGBA", (16, 16)))
        advances = [max(font_px * 0.35, dummy.textlength(ch, font=f)) for ch in text]
        total_w = sum(advances)
        cw = int(total_w + font_px * 3.0)
        ch = int(font_px * 4.0)
        can = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        cursor = -0.5 * total_w
        radius = max(total_w * 0.85, font_px * 3.2)
        for ch_str, adv in zip(text, advances):
            mid_x = cursor + 0.5 * adv
            cursor += adv
            if not ch_str.strip():
                continue
            glyph_im = Image.new("RGBA", (int(font_px * 2.4), int(font_px * 2.4)), (0, 0, 0, 0))
            gd = ImageDraw.Draw(glyph_im)
            gbb = gd.textbbox((0, 0), ch_str, font=f, stroke_width=stroke_w)
            gx = (glyph_im.width - (gbb[2] - gbb[0])) // 2 - gbb[0]
            gy = (glyph_im.height - (gbb[3] - gbb[1])) // 2 - gbb[1]
            gd.text((gx, gy), ch_str, font=f, fill=fill_rgba, stroke_width=stroke_w, stroke_fill=eff_stroke)
            if geometry == "curved_arc":
                theta = mid_x / radius
                px = int(round(cw * 0.5 + radius * math.sin(theta)))
                py = int(round(ch * 0.36 + radius * (1.0 - math.cos(theta))))
                rot_deg = -math.degrees(theta)
            else:
                amp = font_px * 0.34
                freq = 2.0 * math.pi / max(total_w, 100.0)
                px = int(round(cw * 0.5 + mid_x))
                py = int(round(ch * 0.5 + amp * math.sin(freq * mid_x)))
                slope = amp * freq * math.cos(freq * mid_x)
                rot_deg = -math.degrees(math.atan(slope))
            g_rot = glyph_im.rotate(rot_deg, resample=Image.Resampling.BICUBIC, expand=True)
            can.paste(g_rot, (px - g_rot.width // 2, py - g_rot.height // 2), g_rot)
        bb = can.getbbox()
        return can.crop(bb) if bb else can

    dummy = ImageDraw.Draw(Image.new("RGBA", (16, 16)))
    bb = dummy.textbbox((0, 0), text, font=f, stroke_width=stroke_w)
    tw = max(12, bb[2] - bb[0] + 16)
    th = max(12, bb[3] - bb[1] + 16)
    can = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ImageDraw.Draw(can).text(
        (8 - bb[0], 8 - bb[1]),
        text,
        font=f,
        fill=fill_rgba,
        stroke_width=stroke_w,
        stroke_fill=eff_stroke,
    )
    if abs(angle) > 0.5:
        can = can.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    cbb = can.getbbox()
    return can.crop(cbb) if cbb else can


def _draw_non_text_pattern(im: Image.Image, pattern: str, seed: int) -> Image.Image:
    """Draw deliberate text-like geometric patterns (0 actual letters) onto `im`."""
    out = im.copy().convert("RGBA")
    w, h = out.size
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    if pattern == "brick_wall":
        y_top, y_bot = int(h * 0.55), int(h * 0.90)
        d.rectangle([int(w * 0.12), y_top, int(w * 0.88), y_bot], fill=(176, 118, 96, 235))
        for r_i, y in enumerate(range(y_top, y_bot, 22)):
            off = 22 if r_i % 2 else 0
            for x in range(int(w * 0.12) - off, int(w * 0.88), 44):
                x0, x1 = max(int(w * 0.12), x), min(int(w * 0.88), x + 42)
                if x1 > x0:
                    d.rectangle([x0, y, x1, min(y_bot, y + 20)], outline=(96, 62, 48, 255), width=2)
    elif pattern == "picket_fence":
        for x in range(int(w * 0.10), int(w * 0.90), 22):
            d.rectangle([x, int(h * 0.62), x + 11, int(h * 0.92)], fill=(238, 236, 228, 245), outline=(75, 72, 68, 255), width=2)
        d.rectangle([int(w * 0.08), int(h * 0.70), int(w * 0.92), int(h * 0.74)], fill=(225, 222, 214, 245), outline=(75, 72, 68, 255))
    elif pattern == "window_lattice":
        bx0, by0, bx1, by1 = int(w * 0.22), int(h * 0.18), int(w * 0.78), int(h * 0.56)
        d.rectangle([bx0, by0, bx1, by1], fill=(52, 72, 94, 230), outline=(230, 228, 220, 255), width=4)
        for x in range(bx0, bx1, 36):
            d.line([(x, by0), (x, by1)], fill=(230, 228, 220, 255), width=3)
        for y in range(by0, by1, 32):
            d.line([(bx0, y), (bx1, y)], fill=(230, 228, 220, 255), width=3)
    elif pattern == "awning_stripes":
        for i, x in enumerate(range(int(w * 0.12), int(w * 0.88), 26)):
            col = (215, 62, 58, 240) if i % 2 == 0 else (245, 242, 235, 240)
            d.rectangle([x, int(h * 0.12), x + 26, int(h * 0.28)], fill=col)
    elif pattern == "circuit_traces":
        for i in range(6):
            y = int(h * 0.25) + i * 24
            d.line([(int(w * 0.18), y), (int(w * 0.65), y), (int(w * 0.72), y + 14)], fill=(65, 205, 145, 230), width=3)
            d.ellipse([int(w * 0.16), y - 5, int(w * 0.16) + 10, y + 5], fill=(220, 195, 75, 245))
    elif pattern == "staff_lines":
        for i in range(5):
            y = int(h * 0.18) + i * 10
            d.line([(int(w * 0.10), y), (int(w * 0.90), y)], fill=(35, 32, 40, 220), width=2)
    elif pattern == "wave_frieze":
        pts = [(x, int(h * 0.84 + 10 * math.sin(x / 12.0))) for x in range(int(w * 0.12), int(w * 0.88), 4)]
        d.line(pts, fill=(240, 210, 95, 235), width=4)
    elif pattern == "checker_band":
        for r_i in range(3):
            for c_i, x in enumerate(range(int(w * 0.14), int(w * 0.86), 20)):
                col = (34, 34, 40, 240) if (r_i + c_i) % 2 == 0 else (240, 240, 235, 240)
                y = int(h * 0.78) + r_i * 20
                d.rectangle([x, y, x + 20, y + 20], fill=col)
    elif pattern == "cross_hatch":
        for off in range(-120, 280, 16):
            d.line([(int(w * 0.25) + off, int(h * 0.25)), (int(w * 0.25) + off + 90, int(h * 0.48))], fill=(42, 38, 46, 190), width=2)
            d.line([(int(w * 0.25) + off + 90, int(h * 0.25)), (int(w * 0.25) + off, int(h * 0.48))], fill=(42, 38, 46, 190), width=2)
    else:  # dashed_border
        for x in range(24, w - 36, 28):
            d.rectangle([x, 18, x + 16, 24], fill=(240, 235, 220, 225))
            d.rectangle([x, h - 24, x + 16, h - 18], fill=(240, 235, 220, 225))

    return Image.alpha_composite(out, ov).convert("RGB")


# 9 positive blueprints per style -> 5 styles * 9 = 45 positive cases + 20 negative = 65 cases
POSITIVE_SPECS = (
    # 0: Speech bubble (flat white interior + dark border)
    {"tag": "speech_bubble", "kind": "speech_bubble", "script": "latin", "size_band": "medium",
     "colour": "dark_on_light", "geometry": "straight", "outline": "none"},
    # 1: Caption bar (bottom frame-spanning banner, CJK)
    {"tag": "caption_bar", "kind": "caption", "script": "cjk", "size_band": "medium",
     "colour": "light_on_dark", "geometry": "straight", "outline": "thin_stroke"},
    # 2: Rotated in-scene signboard
    {"tag": "rotated_sign", "kind": "sign", "script": "latin", "size_band": "medium",
     "colour": "light_on_dark", "geometry": "rotated", "outline": "none"},
    # 3: Semi-transparent corner watermark
    {"tag": "corner_watermark", "kind": "watermark", "script": "latin", "size_band": "small",
     "colour": "low_contrast_translucent", "geometry": "straight", "outline": "none"},
    # 4: Curved arc display logo with thick outline
    {"tag": "curved_logo", "kind": "logo", "script": "latin", "size_band": "large",
     "colour": "chromatic_accent", "geometry": "curved_arc", "outline": "thick_stroke"},
    # 5: Curved sine-wave multilingual banner
    {"tag": "wave_multilingual", "kind": "logo", "script": "rotate_wave", "size_band": "medium",
     "colour": "chromatic_accent", "geometry": "curved_wave", "outline": "thin_stroke"},
    # 6: Non-Latin / OOV scripts on signboard (Japanese Kana, Korean Hangul, Arabic, CJK)
    {"tag": "script_oov", "kind": "sign", "script": "rotate_oov", "size_band": "medium",
     "colour": "light_on_dark", "geometry": "straight", "outline": "none"},
    # 7: Multi-region scene (top outlined caption + mid-scene signboard)
    {"tag": "multi_region", "kind": "caption", "script": "latin", "size_band": "small",
     "colour": "light_on_dark", "geometry": "multi_region", "outline": "thick_stroke"},
    # 8: Ambiguous floating mid-canvas text (no bubble, board, bar, corner watermark, or curve -> kind must be None)
    {"tag": "plain_floating", "kind": None, "script": "latin", "size_band": "medium",
     "colour": "light_on_dark", "geometry": "straight", "outline": "none"},
)


def _render_positive_case(
    base_rgb: Image.Image,
    *,
    style: str,
    subject: str,
    spec_idx: int,
    style_idx: int,
    seed: int,
) -> dict:
    spec = POSITIVE_SPECS[spec_idx]
    w, h = base_rgb.size
    short = min(w, h)
    pixel_grid = 3 if style == "pixel_art" else 0

    script = spec["script"]
    if script == "rotate_wave":
        script = ("cyrillic", "latin", "cjk", "latin", "cyrillic")[style_idx % 5]
    elif script == "rotate_oov":
        script = ("japanese_kana", "korean", "arabic", "cjk", "arabic")[style_idx % 5]
    if pixel_grid >= 2 and script in ("arabic", "korean", "japanese_kana"):
        # Keep pixel-art glyphs legible at block resolution
        script = "latin" if spec_idx != 1 else "cjk"

    size_band = spec["size_band"]
    px_map = {"small": max(18, int(short * 0.044)), "medium": max(26, int(short * 0.064)), "large": max(38, int(short * 0.090))}
    if pixel_grid >= 2:
        px_map = {"small": 33, "medium": 39, "large": 48}
    font_px = px_map[size_band]

    outline_mode = spec["outline"]
    stroke_w = {"none": 0, "thin_stroke": 2, "thick_stroke": 4}[outline_mode]
    if pixel_grid >= 2 and stroke_w > 0:
        stroke_w = pixel_grid

    strings = SCRIPT_STRINGS[script]
    text_str = strings[(style_idx * 3 + spec_idx) % len(strings)]
    if spec["kind"] == "watermark":
        text_str = "SAMPLE 2026"

    clean_plate = base_rgb.copy().convert("RGBA")
    plate_draw = ImageDraw.Draw(clean_plate)
    text_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    fill_Map = {
        "dark_on_light": (24, 22, 30, 255),
        "light_on_dark": (248, 246, 238, 255),
        "chromatic_accent": (252, 208, 56, 255),
        "low_contrast_translucent": (250, 250, 252, 96),
    }
    fill_rgba = fill_Map[spec["colour"]]
    stroke_rgba = (22, 18, 28, 255) if fill_rgba[0] > 128 else (248, 246, 240, 255)

    truth_regions = []
    geom = spec["geometry"]
    expected_kind = spec["kind"]

    def _place_stamp(stamp: Image.Image, cx: int, cy: int, reg_text: str, reg_kind: str | None, reg_angle: float, reg_curved: bool, flat_bg: bool):
        sx = max(4, min(w - stamp.width - 4, cx - stamp.width // 2))
        sy = max(4, min(h - stamp.height - 4, cy - stamp.height // 2))
        reg_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        reg_layer.paste(stamp, (sx, sy))
        nonlocal text_layer
        text_layer = Image.alpha_composite(text_layer, reg_layer)
        ra = np.asarray(reg_layer)[..., 3]
        ys, xs = np.nonzero(ra > 0)
        if len(ys):
            truth_regions.append(
                {
                    "text": reg_text,
                    "script": script,
                    "ppocr_readable": script in ("latin", "cjk") and fill_rgba[3] >= 75,
                    "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                    "kind": reg_kind,
                    "angle": reg_angle,
                    "curved": reg_curved,
                    "flat_bg": flat_bg,
                }
            )

    if expected_kind == "speech_bubble":
        stamp = _render_word_stamp(text_str, script=script, font_px=font_px, fill_rgba=fill_rgba, stroke_w=0, pixel_grid=pixel_grid)
        bw_p = int(stamp.width * 1.48 + 36)
        bh_p = int(stamp.height * 2.15 + 28)
        cx, cy = int(w * 0.52), int(h * 0.28)
        bx0, by0 = max(12, cx - bw_p // 2), max(12, cy - bh_p // 2)
        bx1, by1 = min(w - 12, bx0 + bw_p), min(h - 12, by0 + bh_p)
        plate_draw.ellipse([bx0, by0, bx1, by1], fill=(252, 252, 250, 255), outline=(22, 20, 28, 255), width=max(3, pixel_grid))
        _place_stamp(stamp, (bx0 + bx1) // 2, (by0 + by1) // 2, text_str, "speech_bubble", 0.0, False, True)

    elif expected_kind == "caption" and geom != "multi_region":
        # Use a visible accent stroke rather than black-on-black so every stroke pixel in truth_mask is visible
        cap_stroke = (44, 112, 214, 255)
        stamp = _render_word_stamp(
            text_str, script=script, font_px=font_px, fill_rgba=fill_rgba, stroke_w=stroke_w, stroke_rgba=cap_stroke, pixel_grid=pixel_grid
        )
        bar_h = max(int(h * 0.15), stamp.height + 24)
        plate_draw.rectangle([0, h - bar_h, w, h], fill=(18, 20, 26, 255))
        _place_stamp(stamp, w // 2, h - bar_h // 2, text_str, "caption", 0.0, False, True)

    elif expected_kind == "sign":
        ang = 16.0 if geom == "rotated" else 0.0
        if pixel_grid >= 2:
            ang = 0.0
        raw_stamp = _render_word_stamp(text_str, script=script, font_px=font_px, fill_rgba=fill_rgba, stroke_w=0, pixel_grid=pixel_grid)
        pad_x, pad_y = 26, 18
        board_w, board_h = raw_stamp.width + 2 * pad_x, raw_stamp.height + 2 * pad_y
        board_im = Image.new("RGBA", (board_w, board_h), (0, 0, 0, 0))
        bd = ImageDraw.Draw(board_im)
        bd.rectangle([2, 2, board_w - 3, board_h - 3], fill=(32, 82, 56, 255), outline=(232, 228, 212, 255), width=3)
        txt_on_board = Image.new("RGBA", (board_w, board_h), (0, 0, 0, 0))
        txt_on_board.paste(raw_stamp, (pad_x, pad_y), raw_stamp)
        if abs(ang) > 0.5:
            board_im = board_im.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True)
            txt_on_board = txt_on_board.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True)
        cx, cy = int(w * 0.48), int(h * 0.46)
        sx = max(8, min(w - board_im.width - 8, cx - board_im.width // 2))
        sy = max(8, min(h - board_im.height - 8, cy - board_im.height // 2))
        clean_plate.paste(board_im, (sx, sy), board_im)
        _place_stamp(txt_on_board, sx + txt_on_board.width // 2, sy + txt_on_board.height // 2, text_str, "sign", -ang, False, True)

    elif expected_kind == "watermark":
        # Semi-transparent corner watermark (~48% opacity) contrasting against the exact corner footprint underneath
        wm_alpha = 122
        tmp_s = _render_word_stamp(text_str, script="latin", font_px=font_px, fill_rgba=(252, 252, 255, wm_alpha), stroke_w=0, pixel_grid=pixel_grid)
        y_lo = max(0, h - tmp_s.height - 20)
        x_lo = max(0, w - tmp_s.width - 22)
        corner_patch = np.asarray(clean_plate)[y_lo : h - 12, x_lo : w - 14, :3]
        if corner_patch.size > 0 and float(np.median(corner_patch)) > 128.0:
            wm_col = (12, 14, 20, wm_alpha)
        else:
            wm_col = (252, 252, 255, wm_alpha)
        stamp = _render_word_stamp(text_str, script="latin", font_px=font_px, fill_rgba=wm_col, stroke_w=0, pixel_grid=pixel_grid)
        _place_stamp(stamp, w - stamp.width // 2 - 18, h - stamp.height // 2 - 16, text_str, "watermark", 0.0, False, False)

    elif spec["tag"] == "curved_logo":
        geom_use = "curved_arc" if pixel_grid == 0 else "straight"
        stamp = _render_word_stamp(
            text_str,
            script="latin",
            font_px=font_px,
            fill_rgba=(252, 204, 48, 255),
            stroke_w=max(3, stroke_w),
            stroke_rgba=(26, 20, 38, 255),
            geometry=geom_use,
            pixel_grid=pixel_grid,
        )
        cx = w // 2 if geom_use == "curved_arc" else (w - stamp.width // 2 - 20)
        cy = int(h * 0.24) if geom_use == "curved_arc" else (stamp.height // 2 + 18)
        _place_stamp(stamp, cx, cy, text_str, "logo", 0.0, geom_use == "curved_arc", False)

    elif geom == "multi_region":
        # Two regions in one image: top outlined subtitle caption + mid-scene tilted sign
        s1 = _render_word_stamp(
            "CHAPTER TWO",
            script="latin",
            font_px=font_px,
            fill_rgba=(250, 248, 240, 255),
            stroke_w=max(3, stroke_w),
            stroke_rgba=(20, 18, 26, 255),
            pixel_grid=pixel_grid,
        )
        _place_stamp(s1, w // 2, max(s1.height // 2 + 14, int(h * 0.10)), "CHAPTER TWO", "caption", 0.0, False, False)

        s2_raw = _render_word_stamp("CAFE LUNA", script="latin", font_px=font_px, fill_rgba=(248, 244, 232, 255), stroke_w=0, pixel_grid=pixel_grid)
        bw2, bh2 = s2_raw.width + 44, s2_raw.height + 30
        b2 = Image.new("RGBA", (bw2, bh2), (0, 0, 0, 0))
        ImageDraw.Draw(b2).rectangle([2, 2, bw2 - 3, bh2 - 3], fill=(92, 46, 36, 255), outline=(238, 224, 195, 255), width=3)
        sx2 = int(w * 0.56) - bw2 // 2
        sy2 = int(h * 0.62) - bh2 // 2
        clean_plate.paste(b2, (sx2, sy2), b2)
        _place_stamp(s2_raw, sx2 + bw2 // 2, sy2 + bh2 // 2, "CAFE LUNA", "sign", 0.0, False, True)

    elif spec["tag"] == "wave_multilingual":
        geom_use = "curved_wave" if pixel_grid == 0 else "straight"
        exp_k = "logo" if geom_use == "curved_wave" else None
        expected_kind = exp_k
        stamp = _render_word_stamp(
            text_str,
            script=script,
            font_px=font_px,
            fill_rgba=fill_rgba,
            stroke_w=stroke_w,
            stroke_rgba=stroke_rgba,
            geometry=geom_use,
            pixel_grid=pixel_grid,
        )
        _place_stamp(stamp, w // 2, int(h * 0.48), text_str, exp_k, 0.0, geom_use == "curved_wave", False)

    else:
        # Ambiguous plain straight mid-canvas text without plate, corner, bar or curve -> kind must be None
        expected_kind = None
        # Pick dark or light ink contrasting with local center background without any outline or backing plate
        center_patch = np.asarray(clean_plate)[int(h * 0.40) : int(h * 0.60), int(w * 0.30) : int(w * 0.70), :3]
        ink = (24, 22, 28, 255) if float(center_patch.mean()) > 135.0 else (246, 244, 238, 255)
        stamp = _render_word_stamp(
            text_str,
            script=script,
            font_px=font_px,
            fill_rgba=ink,
            stroke_w=0,
            geometry="straight",
            pixel_grid=pixel_grid,
        )
        _place_stamp(stamp, w // 2, int(h * 0.50), text_str, None, 0.0, False, False)

    composite = Image.alpha_composite(clean_plate, text_layer).convert("RGB")
    truth_mask = np.asarray(text_layer, dtype=np.uint8)[..., 3]

    return {
        "image": composite,
        "truth_clean": clean_plate.convert("RGB"),
        "truth_text_layer": text_layer,
        "truth_mask": Image.fromarray(truth_mask, "L"),
        "meta": {
            "has_text": True,
            "negative_regime": "none",
            "script": script,
            "size_band": size_band,
            "colour_contrast": spec["colour"],
            "geometry": "straight" if (pixel_grid >= 2 and geom in ("curved_arc", "curved_wave", "rotated")) else geom,
            "outline": outline_mode,
            "coarse_kind": expected_kind or "unclassified",
            "regions": truth_regions,
            "any_nonflat": any(not r["flat_bg"] for r in truth_regions),
        },
    }


def build(root: Path, *, sources_roots: list[Path] | None = None) -> Path:
    if sources_roots is None:
        dev = os.environ.get("ARTPIPE_DEV_ROOT")
        sources_roots = []
        if dev:
            sources_roots.extend(
                [
                    Path(dev) / "repo/data/artpipe/validation",
                    Path(dev) / "repo/data/artpipe/shipset",
                ]
            )
        sources_roots.append(root)

    clean_by_style = _collect_clean_sources(sources_roots)
    set_dir = Path(root) / SET
    if (set_dir / "cases").exists():
        shutil.rmtree(set_dir / "cases")
    (set_dir / "cases").mkdir(parents=True, exist_ok=True)

    rows = []
    seed = 500

    for si, style in enumerate(STYLES):
        pool = clean_by_style.get(style) or []

        def _base_for(k: int) -> tuple[Image.Image, str]:
            if pool:
                p, subj = pool[k % len(pool)]
                with Image.open(p) as im:
                    return _prepare_canvas(im.copy(), style), subj
            subj = ("scene", "character", "object")[k % 3]
            return _procedural_base(style, subj, seed + k), subj

        # 8 positive text cases for this style
        for pi in range(len(POSITIVE_SPECS)):
            base_im, subj = _base_for(pi)
            rendered = _render_positive_case(
                base_im, style=style, subject=subj, spec_idx=pi, style_idx=si, seed=seed
            )
            seed += 1
            cid = f"{style}_pos_{pi:02d}_{POSITIVE_SPECS[pi]['tag']}"
            cdir = set_dir / "cases" / cid
            cdir.mkdir(parents=True, exist_ok=True)
            rendered["image"].save(cdir / "image.png")
            rendered["truth_clean"].save(cdir / "truth_clean.png")
            rendered["truth_mask"].save(cdir / "truth_mask.png")
            rendered["truth_text_layer"].save(cdir / "truth_text_layer.png")
            (cdir / "truth.json").write_text(
                json.dumps(rendered["meta"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            w, h = rendered["image"].size
            rows.append(
                {
                    "id": cid,
                    "style": style,
                    "subject": subj,
                    "image": f"cases/{cid}/image.png",
                    "masks": {"truth": f"cases/{cid}/truth_mask.png"},
                    "files": {
                        "truth_clean": f"cases/{cid}/truth_clean.png",
                        "truth_text_layer": f"cases/{cid}/truth_text_layer.png",
                        "truth_meta": f"cases/{cid}/truth.json",
                    },
                    "props": {"size": [w, h], "mode": "RGB", **rendered["meta"]},
                    "tags": ["positive", POSITIVE_SPECS[pi]["tag"], f"script_{rendered['meta']['script']}"],
                    "licence": LICENCE,
                }
            )

        # 2 untouched no-text negative cases for this style
        for ni in range(2):
            base_im, subj = _base_for(len(POSITIVE_SPECS) + ni)
            seed += 1
            cid = f"{style}_neg_clean_{ni:02d}"
            cdir = set_dir / "cases" / cid
            cdir.mkdir(parents=True, exist_ok=True)
            w, h = base_im.size
            base_im.save(cdir / "image.png")
            base_im.save(cdir / "truth_clean.png")
            Image.new("L", (w, h), 0).save(cdir / "truth_mask.png")
            Image.new("RGBA", (w, h), (0, 0, 0, 0)).save(cdir / "truth_text_layer.png")
            meta = {
                "has_text": False,
                "negative_regime": "clean_picture",
                "script": "none",
                "size_band": "none",
                "colour_contrast": "none",
                "geometry": "none",
                "outline": "none",
                "coarse_kind": "no_text",
                "regions": [],
                "any_nonflat": False,
            }
            (cdir / "truth.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            rows.append(
                {
                    "id": cid,
                    "style": style,
                    "subject": subj,
                    "image": f"cases/{cid}/image.png",
                    "masks": {"truth": f"cases/{cid}/truth_mask.png"},
                    "files": {
                        "truth_clean": f"cases/{cid}/truth_clean.png",
                        "truth_text_layer": f"cases/{cid}/truth_text_layer.png",
                        "truth_meta": f"cases/{cid}/truth.json",
                    },
                    "props": {"size": [w, h], "mode": "RGB", **meta},
                    "tags": ["negative", "clean_picture"],
                    "licence": LICENCE,
                }
            )

        # 2 text-like non-text pattern cases for this style (all 10 patterns exercised across the 5 styles)
        for pi_pat in range(2):
            pat_name = PATTERNS[(si * 2 + pi_pat) % len(PATTERNS)]
            base_im, subj = _base_for(len(POSITIVE_SPECS) + 2 + pi_pat)
            pat_im = _draw_non_text_pattern(base_im, pat_name, seed)
            seed += 1
            cid = f"{style}_neg_pattern_{pat_name}"
            cdir = set_dir / "cases" / cid
            cdir.mkdir(parents=True, exist_ok=True)
            w, h = pat_im.size
            pat_im.save(cdir / "image.png")
            pat_im.save(cdir / "truth_clean.png")
            Image.new("L", (w, h), 0).save(cdir / "truth_mask.png")
            Image.new("RGBA", (w, h), (0, 0, 0, 0)).save(cdir / "truth_text_layer.png")
            meta = {
                "has_text": False,
                "negative_regime": "text_like_pattern",
                "pattern": pat_name,
                "script": "none",
                "size_band": "none",
                "colour_contrast": "none",
                "geometry": "none",
                "outline": "none",
                "coarse_kind": "no_text",
                "regions": [],
                "any_nonflat": False,
            }
            (cdir / "truth.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            rows.append(
                {
                    "id": cid,
                    "style": style,
                    "subject": subj,
                    "image": f"cases/{cid}/image.png",
                    "masks": {"truth": f"cases/{cid}/truth_mask.png"},
                    "files": {
                        "truth_clean": f"cases/{cid}/truth_clean.png",
                        "truth_text_layer": f"cases/{cid}/truth_text_layer.png",
                        "truth_meta": f"cases/{cid}/truth.json",
                    },
                    "props": {"size": [w, h], "mode": "RGB", **meta},
                    "tags": ["negative", "text_like_pattern", pat_name],
                    "licence": LICENCE,
                }
            )

    doc = {
        "schema": "artpipe.block_cases/1",
        "set": SET,
        "blocks": ["textblock"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder": "eval/artpipe/blocks/textblock/build_cases.py",
        "cases": rows,
    }
    mf_path = set_dir / "manifest.json"
    mf_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return mf_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, help="destination validation root")
    ap.add_argument("--sources", type=Path, action="append", help="clean source validation root(s)")
    args = ap.parse_args(argv)
    if args.root:
        dest_root = args.root
    else:
        import harness

        dest_root = harness.validation_root()
    mf = build(dest_root, sources_roots=args.sources)
    doc = json.loads(mf.read_text(encoding="utf-8"))
    print(json.dumps({"ok": True, "manifest": str(mf), "cases": len(doc["cases"])}))


if __name__ == "__main__":
    main()

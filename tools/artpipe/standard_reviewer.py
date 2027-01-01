"""Standard blind visual reviewer client for character reference views and turnarounds.

Builds a side-by-side full-figure comparison with native detail up to the endpoint budget plus
zoomed small-part inspection sheets (head/ornaments, shoulders/arms/hands/waist,
lower garment/back/hair-tips, hem/ankles/feet) against an approved front view, queries the
configured OpenAI-compatible vision endpoint (`vlm_client`: ARTPIPE_VLM_URL, ARTPIPE_VLM_MODEL, key
from the settings file only, never printed or logged) with a fixed defect checklist, and computes a
deterministic severity-based score. Requests share vlm_client's machine-wide slots.

  python eval/artpipe/refset/reviewer.py CANDIDATE.png --front FRONT.png --yaw 135 --out review.json
  python eval/artpipe/refset/reviewer.py CANDIDATE.png --front FRONT.png --pose "T-pose, arms horizontal, hands open and flat"
  python eval/artpipe/refset/reviewer.py --batch jobs.json --concurrency 6 --out reviews.json
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import re
import threading

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import art_config
import reviewlog
import vlm_client
import vision_detail

DEFAULT_MAX_SLOTS = int(os.environ.get("ARTPIPE_VLM_MAX_SLOTS") or 6)
DEFAULT_MAX_TOKENS = art_config.VLM_DEFAULTS["max_tokens"]
DEFAULT_REASONING_EFFORT = "default"

CHECKLIST_KEYS = (
    "angle",
    "dress_front_on_back",
    "colour",
    "hands",
    "hair",
    "ornaments",
    "seams",
    "feet",
)
SEVERITIES = ("none", "minor", "moderate", "major")

# Calibrated severity deductions from 10.0 and caps (fitted on calibration split only).
DEFAULT_SCORING = {
    "deduct": {"none": 0.0, "minor": 0.6, "moderate": 1.8, "major": 3.0},
    "cap": {"none": 10.0, "minor": 9.6, "moderate": 7.2, "major": 5.5},
    "two_major_cap": 3.5,
    "two_moderate_cap": 6.5,
    "yaw_moderate_deg": 14.0,
    "yaw_major_deg": 20.0,
    "raw_blend": 0.35,
    "pass_score": 7.5,
    "fob_min_sev": "minor",
}

MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}
HEADER_H = 26
PAD = 10
PANEL_BG = (38, 42, 48)
LABEL_INK = (242, 244, 248)
GUIDE_INK = (110, 120, 135)


default_lock_dir = vlm_client.lock_dir
acquire_review_slot = vlm_client.slot


def angdiff(a: float, b: float) -> float:
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def encode_image(image_or_path: str | Path | bytes | Image.Image) -> str:
    if isinstance(image_or_path, Image.Image):
        buf = io.BytesIO()
        image_or_path.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    if isinstance(image_or_path, (bytes, bytearray)):
        b64 = base64.b64encode(bytes(image_or_path)).decode("ascii")
        return f"data:image/png;base64,{b64}"
    p = Path(image_or_path)
    mime = MIME_BY_SUFFIX.get(p.suffix.lower(), "image/png")
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _open_rgb(path: str | Path | Image.Image) -> Image.Image:
    im = vision_detail.open_image(path)
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", im.size, (200, 200, 200))
        rgba = im.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return im.convert("RGB")


def figure_geometry(im: Image.Image) -> dict:
    """Foreground bounding box and torso centerline against the border backdrop."""
    rgb = np.asarray(im)
    h, w = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(float)
    bg = np.median(border, axis=0)
    fg = np.abs(rgb.astype(float) - bg).sum(axis=2) > 18.0
    row_hits = np.flatnonzero(fg.sum(axis=1) >= 3)
    col_hits = np.flatnonzero(fg.sum(axis=0) >= 3)
    if len(row_hits) < 8 or len(col_hits) < 8:
        return {"box": (0, 0, w, h), "cx": w / 2.0, "fg": fg, "bg": tuple(int(round(x)) for x in bg)}
    y0, y1 = int(row_hits[0]), int(row_hits[-1]) + 1
    x0, x1 = int(col_hits[0]), int(col_hits[-1]) + 1
    fh = max(1, y1 - y0)
    ty0 = min(h - 1, int(y0 + 0.35 * fh))
    ty1 = min(h, max(ty0 + 1, int(y0 + 0.75 * fh)))
    torso_xs = np.flatnonzero(fg[ty0:ty1].any(axis=0))
    cx = float(np.median(torso_xs)) if len(torso_xs) else 0.5 * (x0 + x1)
    return {"box": (x0, y0, x1, y1), "cx": cx, "fg": fg, "bg": tuple(int(round(x)) for x in bg)}


def _crop_clamped(im: Image.Image, box: tuple[float, float, float, float], fill=(200, 200, 200)) -> Image.Image:
    w, h = im.size
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if x1 <= x0 + 4:
        x1 = x0 + 8
    if y1 <= y0 + 4:
        y1 = y0 + 8
    out = Image.new("RGB", (x1 - x0, y1 - y0), fill)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out.paste(im.crop((sx0, sy0, sx1, sy1)), (sx0 - x0, sy0 - y0))
    return out


def _fit_height(im: Image.Image, target_h: int | None, max_w: int = 960) -> Image.Image:
    if target_h is None:
        return im
    w, h = im.size
    scale = min(1.0, target_h / max(1, h))
    if w * scale > max_w:
        scale = max_w / max(1, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def _font(size: int = 14):
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def _titled_tile(im: Image.Image, title: str) -> Image.Image:
    w, h = im.size
    tile = Image.new("RGB", (w, h + HEADER_H), PANEL_BG)
    draw = ImageDraw.Draw(tile)
    draw.text((8, 5), title, fill=LABEL_INK, font=_font(14))
    tile.paste(im, (0, HEADER_H))
    return tile


def _hstack(tiles: list[Image.Image], gap: int = PAD, guides: bool = False) -> Image.Image:
    max_h = max(t.height for t in tiles)
    total_w = sum(t.width for t in tiles) + gap * (len(tiles) + 1)
    canvas = Image.new("RGB", (total_w, max_h + 2 * PAD), PANEL_BG)
    draw = ImageDraw.Draw(canvas)
    x = gap
    for idx, t in enumerate(tiles):
        canvas.paste(t, (x, PAD))
        if guides and idx < len(tiles) - 1:
            gx0 = x + t.width + 2
            gx1 = x + t.width + gap - 2
            body_h = t.height - HEADER_H
            for frac in (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0):
                gy = PAD + HEADER_H + int(round(frac * body_h))
                draw.line([(gx0, gy), (gx1, gy)], fill=GUIDE_INK, width=1)
        x += t.width + gap
    return canvas


def _vstack(rows: list[Image.Image], gap: int = PAD) -> Image.Image:
    max_w = max(r.width for r in rows)
    total_h = sum(r.height for r in rows) + gap * (len(rows) - 1)
    canvas = Image.new("RGB", (max_w, total_h), PANEL_BG)
    y = 0
    for r in rows:
        canvas.paste(r, ((max_w - r.width) // 2, y))
        y += r.height + gap
    return canvas


def build_single_review_sheet(
    candidate: str | Path | Image.Image,
    front: str | Path | Image.Image | None = None,
    *,
    max_size: int | None = None,
) -> Image.Image:
    """Pack side-by-side full view plus zoomed head, limbs/lower garment, and feet crops into ONE combined image."""
    cand_im = _open_rgb(candidate)
    front_im = _open_rgb(front) if front is not None else None
    cg = figure_geometry(cand_im)
    cx0, cy0, cx1, cy1 = cg["box"]
    ch = max(1, cy1 - cy0)
    ccx = cg["cx"]
    wide_arms = (cx1 - cx0) > 0.62 * ch

    row_h = min(285, max(180, (max_size - 90) // 3)) if max_size else None
    c_head = _crop_clamped(
        cand_im,
        (ccx - 0.34 * ch, cy0 - 0.03 * ch, ccx + 0.34 * ch, cy0 + 0.30 * ch),
        cg["bg"],
    )
    c_feet = _crop_clamped(
        cand_im,
        (ccx - 0.28 * ch, cy0 + 0.77 * ch, ccx + 0.28 * ch, cy1 + 0.03 * ch),
        cg["bg"],
    )

    if front_im is not None:
        fg = figure_geometry(front_im)
        fx0, fy0, fx1, fy1 = fg["box"]
        fh = max(1, fy1 - fy0)
        fcx = fg["cx"]
        f_head = _crop_clamped(
            front_im,
            (fcx - 0.34 * fh, fy0 - 0.03 * fh, fcx + 0.34 * fh, fy0 + 0.30 * fh),
            fg["bg"],
        )
        f_feet = _crop_clamped(
            front_im,
            (fcx - 0.28 * fh, fy0 + 0.77 * fh, fcx + 0.28 * fh, fy1 + 0.03 * fh),
            fg["bg"],
        )
        r1 = _hstack([
            _titled_tile(_fit_height(f_head, row_h, 320), "REF HEAD & CROWN"),
            _titled_tile(_fit_height(c_head, row_h, 320), "CAND HEAD & CROWN"),
        ], gap=8)
        r3 = _hstack([
            _titled_tile(_fit_height(f_feet, row_h, 320), "REF HEM & SHOES"),
            _titled_tile(_fit_height(c_feet, row_h, 320), "CAND HEM & SHOES"),
        ], gap=8)
    else:
        fg = None
        r1 = _hstack([_titled_tile(_fit_height(c_head, row_h, 480), "CAND HEAD & CROWN")], gap=8)
        r3 = _hstack([_titled_tile(_fit_height(c_feet, row_h, 480), "CAND HEM & SHOES")], gap=8)

    if wide_arms:
        arm_band_y0 = int(max(0, cy0 + 0.12 * ch))
        arm_band_y1 = int(min(cand_im.height, cy0 + 0.62 * ch))
        arm_fg = cg["fg"][arm_band_y0:arm_band_y1]

        lx_end = max(cx0 + 50, int(round(ccx - 0.04 * ch)))
        lx_tip = min(lx_end, cx0 + max(28, int(round(0.09 * ch))))
        l_rows = np.flatnonzero(arm_fg[:, max(0, cx0):min(cand_im.width, lx_tip)].any(axis=1))
        if not len(l_rows):
            l_rows = np.flatnonzero(arm_fg[:, max(0, cx0):min(cand_im.width, lx_end)].any(axis=1))
        ly0 = min(int(cy0 + 0.17 * ch), (arm_band_y0 + int(l_rows[0]) - int(0.05 * ch)) if len(l_rows) else int(cy0 + 0.17 * ch))
        ly1 = (arm_band_y0 + int(l_rows[-1]) + int(0.05 * ch)) if len(l_rows) else int(cy0 + 0.50 * ch)
        if ly1 - ly0 < int(0.16 * ch):
            ly1 = ly0 + int(0.16 * ch)
        c_larm = _crop_clamped(cand_im, (cx0 - 16, ly0, lx_end + 10, ly1), cg["bg"])

        rx_start = min(cx1 - 50, int(round(ccx + 0.04 * ch)))
        rx_tip = max(rx_start, cx1 - max(28, int(round(0.09 * ch))))
        r_rows = np.flatnonzero(arm_fg[:, max(0, rx_tip):min(cand_im.width, cx1)].any(axis=1))
        if not len(r_rows):
            r_rows = np.flatnonzero(arm_fg[:, max(0, rx_start):min(cand_im.width, cx1)].any(axis=1))
        ry0 = min(int(cy0 + 0.17 * ch), (arm_band_y0 + int(r_rows[0]) - int(0.05 * ch)) if len(r_rows) else int(cy0 + 0.17 * ch))
        ry1 = (arm_band_y0 + int(r_rows[-1]) + int(0.05 * ch)) if len(r_rows) else int(cy0 + 0.50 * ch)
        if ry1 - ry0 < int(0.16 * ch):
            ry1 = ry0 + int(0.16 * ch)
        c_rarm = _crop_clamped(cand_im, (rx_start - 10, ry0, cx1 + 16, ry1), cg["bg"])

        r2 = _hstack([
            _titled_tile(_fit_height(c_larm, row_h, 330), "CAND LEFT ARM & HAND"),
            _titled_tile(_fit_height(c_rarm, row_h, 330), "CAND RIGHT ARM & HAND"),
        ], gap=8)
    else:
        c_mid = _crop_clamped(
            cand_im,
            (ccx - 0.36 * ch, cy0 + 0.24 * ch, ccx + 0.36 * ch, cy0 + 0.80 * ch),
            cg["bg"],
        )
        if front_im is not None and fg is not None:
            fx0, fy0, fx1, fy1 = fg["box"]
            fh = max(1, fy1 - fy0)
            fcx = fg["cx"]
            f_mid = _crop_clamped(
                front_im,
                (fcx - 0.36 * fh, fy0 + 0.24 * fh, fcx + 0.36 * fh, fy0 + 0.80 * fh),
                fg["bg"],
            )
            r2 = _hstack([
                _titled_tile(_fit_height(f_mid, row_h, 320), "REF TORSO & LOWER GARMENT"),
                _titled_tile(_fit_height(c_mid, row_h, 320), "CAND TORSO, BACK & LOWER GARMENT"),
            ], gap=8)
        else:
            r2 = _hstack([_titled_tile(_fit_height(c_mid, row_h, 480), "CAND TORSO & LOWER GARMENT")], gap=8)

    right_col = _vstack([r1, r2, r3], gap=6)
    full_h = max(320, min(max_size - HEADER_H - 2 * PAD, right_col.height - HEADER_H - 2 * PAD)) if max_size else None
    cand_disp = _fit_height(cand_im, full_h, 460)
    if front_im is not None:
        front_disp = _fit_height(front_im, full_h, 460)
        left_col = _hstack([
            _titled_tile(front_disp, "REF FRONT (YAW 0)"),
            _titled_tile(cand_disp, "CANDIDATE VIEW"),
        ], gap=12, guides=front_disp.height == cand_disp.height)
    else:
        left_col = _hstack([_titled_tile(cand_disp, "CANDIDATE VIEW")], gap=8)

    return _hstack([left_col, right_col], gap=10)


def build_review_panels(
    candidate: str | Path | Image.Image,
    front: str | Path | Image.Image | None = None,
    *,
    max_size: int | None = None,
    include_crops: bool = True,
    panel_mode: str = "three",
) -> list[Image.Image]:
    """Build inspection panels according to `panel_mode` ('single', 'three', or 'pair')."""
    if not include_crops or panel_mode == "pair":
        panel_mode = "pair"
    if panel_mode == "single":
        return [build_single_review_sheet(candidate, front, max_size=max_size)]
    cand_im = _open_rgb(candidate)
    cg = figure_geometry(cand_im)
    cx0, cy0, cx1, cy1 = cg["box"]
    ch = max(1, cy1 - cy0)
    ccx = cg["cx"]

    # Panel 1 keeps both source views, with an optional caller size limit.
    cand_disp = vision_detail.fit(cand_im, None, max_size)
    front_im = _open_rgb(front) if front is not None else None
    if front_im is not None:
        front_disp = vision_detail.fit(front_im, None, max_size)
        panel_full = _hstack(
            [
                _titled_tile(front_disp, "APPROVED FRONT (REFERENCE, YAW 0)"),
                _titled_tile(cand_disp, "CANDIDATE VIEW (UNDER REVIEW)"),
            ],
            gap=16,
            guides=front_disp.height == cand_disp.height,
        )
    else:
        panel_full = _hstack([_titled_tile(cand_disp, "CANDIDATE VIEW (UNDER REVIEW)")])

    if panel_mode == "pair":
        return [panel_full]

    crop_h = min(460, max(240, max_size // 2 - 40)) if max_size else None
    wide_arms = (cx1 - cx0) > 0.62 * ch

    if wide_arms:
        # Row 1: Head, shoulders, underarms, bodice and waist side-by-side with reference so shoulder seams
        # and old-limb removal artifacts on the torso/waist/hair are directly comparable.
        c_upper = _crop_clamped(
            cand_im,
            (ccx - 0.34 * ch, cy0 - 0.02 * ch, ccx + 0.34 * ch, cy0 + 0.56 * ch),
            cg["bg"],
        )
        if front_im is not None:
            fg = figure_geometry(front_im)
            fx0, fy0, fx1, fy1 = fg["box"]
            fh = max(1, fy1 - fy0)
            fcx = fg["cx"]
            f_upper = _crop_clamped(
                front_im,
                (fcx - 0.34 * fh, fy0 - 0.02 * fh, fcx + 0.34 * fh, fy0 + 0.56 * fh),
                fg["bg"],
            )
            top_row = _hstack([
                _titled_tile(_fit_height(f_upper, crop_h, 520), "REF ZOOM: HEAD, SHOULDERS & WAIST"),
                _titled_tile(_fit_height(c_upper, crop_h, 520), "CAND ZOOM: HEAD, SHOULDERS & WAIST"),
            ])
        else:
            fg = None
            top_row = _hstack([_titled_tile(_fit_height(c_upper, crop_h, 640), "CAND ZOOM: HEAD, SHOULDERS & WAIST")])

        # Row 2: Two wide crops covering each arm continuously from collarbone/shoulder all the way to fingertips.
        arm_band_y0 = int(max(0, cy0 + 0.12 * ch))
        arm_band_y1 = int(min(cand_im.height, cy0 + 0.62 * ch))
        arm_fg = cg["fg"][arm_band_y0:arm_band_y1]

        lx_end = max(cx0 + 50, int(round(ccx - 0.04 * ch)))
        lx_tip_end = min(lx_end, cx0 + max(28, int(round(0.09 * ch))))
        l_rows = np.flatnonzero(arm_fg[:, max(0, cx0):min(cand_im.width, lx_tip_end)].any(axis=1))
        if not len(l_rows):
            l_rows = np.flatnonzero(arm_fg[:, max(0, cx0):min(cand_im.width, lx_end)].any(axis=1))
        ly0 = min(int(cy0 + 0.17 * ch), (arm_band_y0 + int(l_rows[0]) - int(0.06 * ch)) if len(l_rows) else int(cy0 + 0.17 * ch))
        ly1 = (arm_band_y0 + int(l_rows[-1]) + int(0.06 * ch)) if len(l_rows) else int(cy0 + 0.50 * ch)
        if ly1 - ly0 < int(0.16 * ch):
            ly1 = ly0 + int(0.16 * ch)
        c_left_arm = _crop_clamped(cand_im, (cx0 - 18, ly0, lx_end + 12, ly1), cg["bg"])

        rx_start = min(cx1 - 50, int(round(ccx + 0.04 * ch)))
        rx_tip_start = max(rx_start, cx1 - max(28, int(round(0.09 * ch))))
        r_rows = np.flatnonzero(arm_fg[:, max(0, rx_tip_start):min(cand_im.width, cx1)].any(axis=1))
        if not len(r_rows):
            r_rows = np.flatnonzero(arm_fg[:, max(0, rx_start):min(cand_im.width, cx1)].any(axis=1))
        ry0 = min(int(cy0 + 0.17 * ch), (arm_band_y0 + int(r_rows[0]) - int(0.06 * ch)) if len(r_rows) else int(cy0 + 0.17 * ch))
        ry1 = (arm_band_y0 + int(r_rows[-1]) + int(0.06 * ch)) if len(r_rows) else int(cy0 + 0.50 * ch)
        if ry1 - ry0 < int(0.16 * ch):
            ry1 = ry0 + int(0.16 * ch)
        c_right_arm = _crop_clamped(cand_im, (rx_start - 12, ry0, cx1 + 18, ry1), cg["bg"])

        mid_row = _hstack([
            _titled_tile(_fit_height(c_left_arm, crop_h, 540), "CAND ZOOM: FULL LEFT SHOULDER, ARM & HAND"),
            _titled_tile(_fit_height(c_right_arm, crop_h, 540), "CAND ZOOM: FULL RIGHT SHOULDER, ARM & HAND"),
        ])
        panel_upper = _vstack([top_row, mid_row])
    else:
        c_head = _crop_clamped(
            cand_im,
            (ccx - 0.34 * ch, cy0 - 0.03 * ch, ccx + 0.34 * ch, cy0 + 0.30 * ch),
            cg["bg"],
        )
        c_torso = _crop_clamped(
            cand_im,
            (cx0 - 0.04 * ch, cy0 + 0.19 * ch, cx1 + 0.04 * ch, cy0 + 0.58 * ch),
            cg["bg"],
        )
        if front_im is not None:
            fg = figure_geometry(front_im)
            fx0, fy0, fx1, fy1 = fg["box"]
            fh = max(1, fy1 - fy0)
            fcx = fg["cx"]
            f_head = _crop_clamped(
                front_im,
                (fcx - 0.34 * fh, fy0 - 0.03 * fh, fcx + 0.34 * fh, fy0 + 0.30 * fh),
                fg["bg"],
            )
            f_torso = _crop_clamped(
                front_im,
                (fx0 - 0.04 * fh, fy0 + 0.19 * fh, fx1 + 0.04 * fh, fy0 + 0.58 * fh),
                fg["bg"],
            )
            head_row = _hstack([
                _titled_tile(_fit_height(f_head, crop_h, 480), "REF ZOOM: HEAD & ORNAMENTS"),
                _titled_tile(_fit_height(c_head, crop_h, 480), "CAND ZOOM: HEAD & ORNAMENTS"),
            ])
            mid_row = _hstack([
                _titled_tile(_fit_height(f_torso, crop_h, 480), "REF ZOOM: TORSO, ARMS & WAIST"),
                _titled_tile(_fit_height(c_torso, crop_h, 480), "CAND ZOOM: TORSO, ARMS & WAIST"),
            ])
        else:
            fg = None
            head_row = _hstack([_titled_tile(_fit_height(c_head, crop_h, 640), "CAND ZOOM: HEAD & ORNAMENTS")])
            mid_row = _hstack([_titled_tile(_fit_height(c_torso, crop_h, 640), "CAND ZOOM: TORSO, ARMS & WAIST")])
        panel_upper = _vstack([head_row, mid_row])

    # Panel 3: lower garment / back panel / hair tips + hem / ankles / shoes.
    c_skirt = _crop_clamped(
        cand_im,
        (ccx - 0.36 * ch, cy0 + 0.40 * ch, ccx + 0.36 * ch, cy0 + 0.84 * ch),
        cg["bg"],
    )
    c_feet = _crop_clamped(
        cand_im,
        (ccx - 0.30 * ch, cy0 + 0.76 * ch, ccx + 0.30 * ch, cy1 + 0.03 * ch),
        cg["bg"],
    )
    if front_im is not None and fg is not None:
        fx0, fy0, fx1, fy1 = fg["box"]
        fh = max(1, fy1 - fy0)
        fcx = fg["cx"]
        f_skirt = _crop_clamped(
            front_im,
            (fcx - 0.36 * fh, fy0 + 0.40 * fh, fcx + 0.36 * fh, fy0 + 0.84 * fh),
            fg["bg"],
        )
        f_feet = _crop_clamped(
            front_im,
            (fcx - 0.30 * fh, fy0 + 0.76 * fh, fcx + 0.30 * fh, fy1 + 0.03 * fh),
            fg["bg"],
        )
        skirt_row = _hstack([
            _titled_tile(_fit_height(f_skirt, crop_h, 480), "REF ZOOM: LOWER GARMENT & HAIR TIPS"),
            _titled_tile(_fit_height(c_skirt, crop_h, 480), "CAND ZOOM: LOWER GARMENT, BACK & HAIR TIPS"),
        ])
        feet_row = _hstack([
            _titled_tile(_fit_height(f_feet, crop_h, 480), "REF ZOOM: HEM, ANKLES & SHOES"),
            _titled_tile(_fit_height(c_feet, crop_h, 480), "CAND ZOOM: HEM, ANKLES & SHOES"),
        ])
    else:
        skirt_row = _hstack([_titled_tile(_fit_height(c_skirt, crop_h, 640), "CAND ZOOM: LOWER GARMENT & HAIR TIPS")])
        feet_row = _hstack([_titled_tile(_fit_height(c_feet, crop_h, 640), "CAND ZOOM: HEM, ANKLES & SHOES")])

    panel_lower = _vstack([skirt_row, feet_row])
    return [panel_full, panel_upper, panel_lower]


def measure_pair_facts(
    cand_im: Image.Image,
    front_im: Image.Image | None = None,
) -> str:
    """Generic pixel-level canvas, silhouette, and backdrop measurements to anchor visual review."""
    cg = figure_geometry(cand_im)
    cx0, cy0, cx1, cy1 = cg["box"]
    ch = max(1, cy1 - cy0)
    rgb = np.asarray(cand_im).astype(float)
    bg = np.asarray(cg["bg"], dtype=float)
    # Check backdrop flatness outside a small margin around foreground pixels (>18 sum diff).
    from PIL import ImageFilter
    fg_u8 = Image.fromarray(cg["fg"].astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(13))
    bg_mask = np.asarray(fg_u8) == 0
    if bg_mask.any():
        bg_diff = np.abs(rgb[bg_mask] - bg).max(axis=1)
        bg_max = int(round(float(bg_diff.max())))
        bg_pct = round(100.0 * float((bg_diff >= 2.0).mean()), 2)
    else:
        bg_max, bg_pct = 0, 0.0

    lines = [
        f"- Candidate canvas {cand_im.width}x{cand_im.height}, figure span x={cx0}..{cx1} ({cx1 - cx0} px), "
        f"y={cy0}..{cy1} ({ch} px); backdrop RGB~{cg['bg']} (max off-backdrop delta={bg_max} RGB levels, "
        f"non-flat area >=2 levels={bg_pct}%)."
    ]
    if front_im is not None:
        fg = figure_geometry(front_im)
        fx0, fy0, fx1, fy1 = fg["box"]
        fh = max(1, fy1 - fy0)
        lines.append(
            f"- Reference canvas {front_im.width}x{front_im.height}, figure span x={fx0}..{fx1} ({fx1 - fx0} px), "
            f"y={fy0}..{fy1} ({fh} px)."
        )
    return "\n".join(lines)


def build_checklist_prompt(
    *,
    yaw: int | None = None,
    pose: str | None = None,
    has_front: bool = True,
    has_crops: bool = True,
    panel_mode: str = "three",
    checklist_mode: str = "full",
    notes: str | None = None,
    measured_facts: str | None = None,
) -> str:
    """Build the generic structured blind-review prompt for character reference views."""
    panels_desc = []
    if panel_mode == "single" and has_crops:
        panels_desc.append(
            "- Image 1: Combined inspection sheet — LEFT side shows full-figure APPROVED FRONT reference beside "
            "CANDIDATE view (with horizontal height alignment ticks); RIGHT side shows zoomed crops of head/crown "
            "ornaments, arms/hands or torso/back/lower garment, and hem/ankles/shoes."
        )
    else:
        if has_front:
            panels_desc.append(
                "- Image 1: Full-figure side-by-side comparison (APPROVED FRONT reference on the left, "
                "CANDIDATE view under review on the right)."
            )
        else:
            panels_desc.append("- Image 1: Full-figure CANDIDATE view under review.")
        if has_crops and panel_mode != "pair":
            panels_desc.append(
                "- Image 2: Zoomed upper-body inspection sheet (head, face, hair roots and ornaments side by side with "
                "the reference; plus zoomed shoulders, underarms, full arms from shoulder to fingertips, hands and waist)."
            )
            panels_desc.append(
                "- Image 3: Zoomed lower-body inspection sheet (waist, lower garment panels and hair tips side by side; "
                "plus lower hem, ankles/legwear and shoes/feet side by side)."
            )

    target_lines = [
        "Yaw convention: yaw turns counter-clockwise seen from above. Yaw 0 faces the viewer. "
        "Yaw 90 shows the character's LEFT side, figure facing image-left. Yaw 180 is a straight back view. "
        "Yaw 270 shows their RIGHT side, facing image-right. 45 = between viewer and image-left; "
        "135 = facing away and towards image-left (mostly back, some left side); "
        "225 = facing away and towards image-right (mostly back, some right side); "
        "315 = between viewer and image-right."
    ]
    if yaw is not None:
        target_lines.append(f"Target yaw for CANDIDATE: {int(yaw)} degrees.")
    if pose:
        target_lines.append(
            f"Target pose for CANDIDATE: {pose}. Everything other than the posed limbs must match the approved front."
        )
    if notes:
        target_lines.append(f"Additional brief notes: {notes}")
    if measured_facts:
        target_lines.append("Measured canvas & silhouette facts:\n" + measured_facts)

    back_view = yaw is not None and 90 < (int(yaw) % 360) < 270
    fob_rule = (
        "On this back-facing view (yaw between 90 and 270 exclusive), check whether ANY front-only garment "
        "feature of the approved front (closures, bows, openings, front panels or layers, front prints or motifs) "
        "appears on the back where the garment should be plain or closed, including features peeking at the "
        "silhouette edge or hanging below the back hem. (A clearly visible front-only feature across the back is "
        "'major', 'moderate' if partial at the edge; only a flat 2-3 px plain fabric edge is 'minor'.)"
        if back_view
        else "Only applies to back-facing views (yaw 90..270 exclusive); set severity to 'none' on front or profile views."
    )

    if checklist_mode == "compact":
        fob_short = (
            "back view (90<yaw<270): front-only garment features (closures, bows, openings, front layers or "
            "prints) shown on the back panel or below the back hem = moderate/major. (A thin edge of a front "
            "feature right at the outer silhouette at 135/225 is plausible = 'none' or 'minor'.)"
            if back_view
            else "front/profile view: set 'none'."
        )
        return (
            "Strict blind visual QA of a 3D-modelling character reference. Judge ONLY visible pixels; never excuse "
            "discrepancies unless a moved limb covers that exact spot.\n\n"
            + "\n".join(panels_desc)
            + "\n\n"
            + "\n".join(target_lines)
            + "\n\n"
            "First estimate `est_yaw` (0-359) from torso symmetry, shoulders, head and feet BEFORE checking target yaw "
            "(symmetric back with NO side chest contour and feet pointing straight away = ~175-180 straight "
            "back even if target is 135/225; asymmetric back showing one side flank = ~135 or ~225; full side profile = "
            "~90 or ~270). Score each checklist key as `"
            'none"` (clean), `"minor"` (1-2px softness, slight tint nuance, detail hidden behind moved arm or far '
            'head turn at 135/225, thin silhouette edge at 135/225, yaw <=10 deg off), `"moderate"` (yaw 14-19 deg off, '
            "clear garment/hair/accessory colour shift, an ornament missing where the view should show it, "
            "curled/drooping fingers or 4 digits, floating hair specks, faint seam or non-flat background patches "
            '>=2 RGB levels, a layer protruding below the hem), or `"major"` (yaw >=20 deg off/straight-back-for-135-or-225/'
            "wrong way/twist; front-only garment features on the back; <5/fused/mitten digits or missing/truncated/"
            "extra arm; hard paste seam/tone step across skin, garment or hair; erased-arm flaps; smeared/glitched "
            "patches; grey ghost hair strands or blunt cut-off hair; invented straps, bows, accessories or side swaps; "
            "footwear or legwear different from the front, missing feet, or legs showing through opaque garments).\n"
            f"- `dress_front_on_back`: {fob_short}\n\n"
            "Reply with ONLY JSON:\n"
            '{"est_yaw": 0, "checklist": {"angle": "none", "dress_front_on_back": "none", "colour": "none", '
            '"hands": "none", "hair": "none", "ornaments": "none", "seams": "none", "feet": "none"}, '
            '"raw_score": 10, "summary": "short defect summary or none"}'
        )

    return (
        "You are a strict, adversarial blind visual QA reviewer of a character reference image for 3D modelling. "
        "Judge ONLY what is visible in the provided images. Never excuse visible discrepancies as lighting or "
        "plausible occlusion unless a moved limb physically covers that exact spot. Keep your internal reasoning "
        "brief and direct (one pass over the 8 checklist items, no repetition), then output the JSON.\n\n"
        + "\n".join(panels_desc)
        + "\n\n"
        + "\n".join(target_lines)
        + "\n\n"
        "First estimate `est_yaw` (0-359 degrees) of the CANDIDATE from its feet direction, torso symmetry, "
        "shoulders and head BEFORE comparing to the target yaw.\n\n"
        "Then inspect every zoomed panel carefully and score this fixed 8-item defect checklist, assigning each "
        'item `"none"`, `"minor"`, `"moderate"`, or `"major"` plus a concrete `note`:\n'
        "- Severity rules:\n"
        '  * `"none"`: clean, exact match to the approved front at the target view/pose.\n'
        '  * `"minor"`: tiny 1-2 px edge softness, a detail cleanly hidden directly behind a moved arm in a '
        "re-posed view, or yaw within ~10 deg; still usable for 3D modelling without edits.\n"
        '  * `"moderate"`: clear defect that hurts modelling accuracy and prevents as-is acceptance (e.g. yaw '
        "~14-19 deg off; noticeable garment, hair or accessory colour or brightness shift; an ornament missing "
        "where this view should show it; a front-only feature peeking at the silhouette edge on a back view; "
        "curled/drooping fingers when flat open hands are requested or only 4 distinct fingers; small detached "
        "floating hair islands; faint paste line or subtle background halo; a layer protruding below the hem).\n"
        '  * `"major"`: severe/disqualifying defect (e.g. yaw >=20 deg off, turned wrong way, or head/body twist; '
        "front-only garment features on the back; fused mitten/paddle hands, spidery/malformed digits, "
        "missing/truncated forearm or extra limb/stump; vertical or horizontal cut-and-paste seams or colour steps "
        "across skin, garments or hair; leftover flaps where old arms sat; rectangular/smeared patches, glitched "
        "streaks, or non-flat background blotches; semi-transparent grey ghost hair strands, blunt cut-off/smeared "
        "hair behind moved hands, or clearly wrong hair length; invented straps, bows or accessories, or "
        "ornaments swapped to the wrong side; footwear, legwear or hem length different from the front, missing "
        "feet, or legs visible through an opaque garment).\n\n"
        "Checklist items (inspect the matching zoomed panel for each):\n"
        "1. `angle`: actual yaw vs target yaw, head-vs-body alignment, and arm straightness/levelness/equal reach if posed.\n"
        f"2. `dress_front_on_back`: {fob_rule}\n"
        "3. `colour`: compare side-by-side against the approved front: hue, saturation and brightness of each "
        "garment, hair, ornament, trim and legwear (washed-out, greyed, darkened or hue-shifted areas).\n"
        "4. `hands`: inspect zoomed hands and arms — count distinct digits on each visible hand (5 required; <5 or "
        "fused = major; curled/clawed/drooping when flat open hands are required = moderate or major), check wrist "
        "anatomy, and verify neither forearm/hand is missing, truncated, or duplicated.\n"
        "5. `hair`: inspect zoomed head, waist and backdrop beside hair — check for semi-transparent grey ghost "
        "strands, detached floating hair specks, blunt cut-off or brush-smeared hair ends where arms moved, "
        "webbed/ladder loops, fused tips, or hair length different from the front.\n"
        "6. `ornaments`: compare zoomed head and torso against the reference — every hair ornament, accessory and "
        "garment detail must appear where this view should show it (on back views, ornaments at the top or back of "
        "the head are visible; one missing = at least 'moderate'). Also check behind hair and under the arms for "
        "invented straps, bows or accessories, or ornaments swapped to the other side ('major').\n"
        "7. `seams`: inspect zoomed upper arms near shoulders, torso sides, waist and lower garment — look closely "
        "for vertical brightness/colour steps where arms join shoulders or cross hair, spurious flaps/notches on "
        "the torso sides or hips where old arms were erased, horizontal/vertical paste seams, pattern-free smeared "
        "patches, jagged cutout edges, or circular background grey halos.\n"
        "8. `feet`: compare `CAND ZOOM: HEM, ANKLES & SHOES` against `REF ZOOM` — footwear type and heel height, "
        "legwear, and hem length must match the front (e.g. skin showing where the front has legwear = major); "
        "also check for missing/malformed feet or shoes, layers protruding below the hem, or leg shapes showing "
        "through an opaque garment.\n\n"
        "Finally give `raw_score` (0-10, where 8-10 means usable as a 3D modelling reference without edits) and a one-line `summary`.\n\n"
        "Reply with ONLY a JSON object in this exact shape:\n"
        "{\n"
        '  "est_yaw": 0,\n'
        '  "checklist": {\n'
        '    "angle": {"severity": "none", "note": ""},\n'
        '    "dress_front_on_back": {"severity": "none", "note": ""},\n'
        '    "colour": {"severity": "none", "note": ""},\n'
        '    "hands": {"severity": "none", "note": ""},\n'
        '    "hair": {"severity": "none", "note": ""},\n'
        '    "ornaments": {"severity": "none", "note": ""},\n'
        '    "seams": {"severity": "none", "note": ""},\n'
        '    "feet": {"severity": "none", "note": ""}\n'
        "  },\n"
        '  "raw_score": 10,\n'
        '  "summary": "none"\n'
        "}"
    )


def parse_json_object(text: str | None) -> dict | None:
    """Extract a top-level JSON object from model output, ignoring thinking blocks and code fences."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    decoder = json.JSONDecoder()
    top_dicts: list[dict] = []
    pos = 0
    while True:
        match = re.search(r"\{", cleaned[pos:])
        if not match:
            break
        start = pos + match.start()
        try:
            obj, end = decoder.raw_decode(cleaned, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            if start == 0:
                return obj
            top_dicts.append(obj)
            pos = max(start + 1, end)
        else:
            pos = start + 1
    for obj in reversed(top_dicts):
        if "checklist" in obj or "raw_score" in obj:
            return obj
    return top_dicts[-1] if top_dicts else None


def _norm_sev(val) -> str:
    s = str(val or "none").strip().lower()
    if s in SEVERITIES:
        return s
    if s in ("high", "severe", "critical", "fail", "bad", "3"):
        return "major"
    if s in ("medium", "med", "2"):
        return "moderate"
    if s in ("low", "slight", "1"):
        return "minor"
    return "none"


def score_checklist(
    parsed: dict,
    *,
    yaw: int | None = None,
    scoring: dict | None = None,
) -> dict:
    """Compute deterministic severity-based score, accept flag, and defect flags from a parsed response."""
    cfg = {**DEFAULT_SCORING, **(scoring or {})}
    deduct_map = {**DEFAULT_SCORING["deduct"], **(cfg.get("deduct") or {})}
    cap_map = {**DEFAULT_SCORING["cap"], **(cfg.get("cap") or {})}

    est_yaw = parsed.get("est_yaw")
    try:
        est_yaw_f = float(est_yaw) if est_yaw is not None else None
    except (TypeError, ValueError):
        est_yaw_f = None

    yaw_err = round(angdiff(est_yaw_f, yaw), 1) if (est_yaw_f is not None and yaw is not None) else None

    raw_cl = parsed.get("checklist")
    if not isinstance(raw_cl, dict):
        # Backwards-compatible pass-through when caller used a custom non-checklist prompt.
        raw_sc = float(parsed.get("score", parsed.get("raw_score", 0.0)))
        return {
            "score": round(raw_sc, 2),
            "raw_score": raw_sc,
            "accept": raw_sc >= float(cfg["pass_score"]),
            "est_yaw": est_yaw_f,
            "yaw_err": yaw_err,
            "angle_error": bool(yaw_err is not None and yaw_err >= float(cfg["yaw_major_deg"])),
            "dress_front_on_back": bool(parsed.get("pleats_on_back") or parsed.get("dress_front_on_back")),
            "severities": {},
            "defects": parsed.get("defects") or parsed.get("summary") or "",
        }

    back_view = yaw is not None and 90 < (int(yaw) % 360) < 270
    severities: dict[str, str] = {}
    notes: dict[str, str] = {}
    for key in CHECKLIST_KEYS:
        entry = raw_cl.get(key)
        if isinstance(entry, dict):
            sev = _norm_sev(entry.get("severity"))
            note = str(entry.get("note") or "").strip()
        elif isinstance(entry, str):
            sev = _norm_sev(entry)
            note = ""
        else:
            sev = "none"
            note = ""
        if key == "dress_front_on_back" and yaw is not None and not back_view:
            sev = "none"
        severities[key] = sev
        if note:
            notes[key] = note

    # Upgrade angle severity deterministically when numeric yaw_err exceeds thresholds.
    if yaw_err is not None:
        rank = {s: i for i, s in enumerate(SEVERITIES)}
        if yaw_err >= float(cfg["yaw_major_deg"]) and rank[severities["angle"]] < rank["major"]:
            severities["angle"] = "major"
        elif yaw_err >= float(cfg["yaw_moderate_deg"]) and rank[severities["angle"]] < rank["moderate"]:
            severities["angle"] = "moderate"

    total_deduct = sum(float(deduct_map[s]) for s in severities.values())
    cap = min((float(cap_map[s]) for s in severities.values()), default=10.0)
    n_major = sum(1 for s in severities.values() if s == "major")
    n_mod_plus = sum(1 for s in severities.values() if s in ("moderate", "major"))
    if n_major >= 2:
        cap = min(cap, float(cfg["two_major_cap"]))
    elif n_mod_plus >= 2 and n_major == 0:
        cap = min(cap, float(cfg["two_moderate_cap"]))

    sev_score = max(1.0, min(10.0, min(cap, 10.0 - total_deduct)))
    raw_val = parsed.get("raw_score", parsed.get("score"))
    blend = float(cfg.get("raw_blend", 0.0))
    if raw_val is not None and blend > 0.0:
        try:
            rf = max(0.0, min(10.0, float(raw_val)))
            sev_score = min(cap, (1.0 - blend) * sev_score + blend * rf)
        except (TypeError, ValueError):
            pass

    score = round(sev_score, 2)
    defect_items = [
        f"{k} ({severities[k]}): {notes.get(k, '')}".rstrip(": ")
        for k in CHECKLIST_KEYS
        if severities[k] != "none"
    ]
    rank = {s: i for i, s in enumerate(SEVERITIES)}
    angle_err = severities["angle"] in ("moderate", "major") or bool(
        yaw_err is not None and yaw_err >= float(cfg["yaw_major_deg"])
    )
    fob_min = _norm_sev(cfg.get("fob_min_sev", "minor"))
    if fob_min == "none":
        fob_min = "minor"
    fob_err = bool(back_view and rank[severities["dress_front_on_back"]] >= rank[fob_min])

    return {
        "score": score,
        "raw_score": raw_val,
        "accept": score >= float(cfg["pass_score"]),
        "est_yaw": est_yaw_f,
        "yaw_err": yaw_err,
        "angle_error": angle_err,
        "dress_front_on_back": fob_err,
        "severities": severities,
        "checklist": {k: {"severity": severities[k], "note": notes.get(k, "")} for k in CHECKLIST_KEYS},
        "defects": defect_items,
        "summary": str(parsed.get("summary") or ("; ".join(defect_items) if defect_items else "none")),
    }


class ReviewerClient:
    """OpenAI-compatible blind visual reviewer client with crops, checklist, and machine-wide slot cap."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        api_key: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
        concurrency: int = DEFAULT_MAX_SLOTS,
        max_slots: int | None = DEFAULT_MAX_SLOTS,
        lock_dir: str | Path | None = None,
        retries: int = 4,
        retry_delay: float = 3.0,
        max_size: int | None = None,
        panel_mode: str = "three",
        checklist_mode: str = "full",
        reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
        scoring: dict | None = None,
        log="auto",
    ):
        """log: the review log and cache ("auto": the project log; None: no log; a path or ReviewLog)."""
        settings = art_config.VLM_DEFAULTS
        if not base_url or not model:
            ep = vlm_client._endpoint_for()
            if (not base_url or base_url.rstrip("/") == ep["url"].rstrip("/")) and (not model or model == ep["model"]):
                settings = ep
            base_url, model = base_url or ep["url"], model or ep["model"]
        if not str(base_url).strip():
            raise ValueError("base_url is required")
        if not model or not str(model).strip():
            raise ValueError("model is required")
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if max_slots is not None and max_slots < 1:
            raise ValueError("max_slots must be at least 1 or None")
        self.base_url = str(base_url).rstrip("/")
        self.model = str(model).strip()
        self._api_key = api_key if api_key is not None else (vlm_client.key() or None)
        self.max_tokens = settings["max_tokens"] if max_tokens is None else art_config.parse("endpoints.env.max_tokens", max_tokens)
        self.temperature = settings["temperature"] if temperature is None else art_config.parse("endpoints.env.temperature", temperature)
        self.timeout = settings["timeout"] if timeout is None else art_config.parse("endpoints.env.timeout", timeout)
        self.retry_temperature = settings["retry_temperature"]
        self.thinking_control = settings.get("thinking_control")
        self.concurrency = int(concurrency)
        self.max_slots = None if max_slots is None else int(max_slots)
        self.lock_dir = vlm_client.lock_dir(lock_dir)
        self.retries = max(0, int(retries))
        self.retry_delay = max(0.0, float(retry_delay))
        self.max_size = int(max_size) if max_size is not None else None
        self.endpoint_profile = {**settings, "url": self.base_url, "model": self.model, "type": "openai"}
        if panel_mode not in ("single", "three", "pair"):
            raise ValueError(f"Unsupported panel_mode: {panel_mode!r}")
        if checklist_mode not in ("compact", "full"):
            raise ValueError(f"Unsupported checklist_mode: {checklist_mode!r}")
        self.panel_mode = panel_mode
        self.checklist_mode = checklist_mode
        self.reasoning_effort = None if reasoning_effort in (None, "default", "server") else reasoning_effort
        self.scoring = scoring
        self.log = (reviewlog.ReviewLog() if log == "auto" else
                    log if log is None or isinstance(log, reviewlog.ReviewLog) else reviewlog.ReviewLog(log))

    def __repr__(self) -> str:
        return (
            f"ReviewerClient(base_url={self.base_url!r}, model={self.model!r}, "
            f"max_tokens={self.max_tokens}, concurrency={self.concurrency}, max_slots={self.max_slots})"
        )

    def _build_payload(
        self,
        prompt: str,
        images: list | tuple,
        *,
        system: str | None,
        max_tokens: int,
        temperature: float | None,
    ) -> dict:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        content: list[dict] = [{"type": "text", "text": prompt}]
        for img in images:
            content.append({"type": "image_url", "image_url": {"url": encode_image(img)}})
        messages.append({"role": "user", "content": content})
        body: dict = {
            "model": self.model,
            "max_tokens": int(max_tokens),
            "messages": messages,
        }
        if temperature is not None:
            body["temperature"] = float(temperature)
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = str(self.reasoning_effort)
        return body

    def review(
        self,
        prompt: str,
        images: list | tuple = (),
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> dict:
        tokens = self.max_tokens if max_tokens is None else art_config.parse("endpoints.env.max_tokens", max_tokens)
        temp = self.temperature if temperature is None else art_config.parse("endpoints.env.temperature", temperature)
        limit = self.timeout if timeout is None else art_config.parse("endpoints.env.timeout", timeout)
        cap, cap_source = vlm_client.image_profile(self.endpoint_profile, api_key=self._api_key or "") if images else (None, None)
        if cap is not None:
            prompt, images = vision_detail.prepare(prompt, images, cap)
        body = self._build_payload(prompt, images, system=system, max_tokens=tokens, temperature=temp)
        result = vlm_client.complete(self.base_url, self._api_key, body, timeout=limit,
                                     retry_temperature=self.retry_temperature, lock_folder=self.lock_dir,
                                     max_slots=self.max_slots, use_slots=self.max_slots is not None,
                                     retries=self.retries, retry_delay=self.retry_delay, parse=parse_json_object,
                                     thinking=self.reasoning_effort not in (None, "none", "off"),
                                     thinking_control=self.thinking_control)
        if images:
            result.update(image_max_pixels=cap, image_cap_source=cap_source)
        result["content"] = result.pop("text")
        result.setdefault("parsed", None)
        return result

    def review_image(self, candidate, *, mode="accurate"):
        """Run the whole-image checklist using this reviewer's endpoint and slots."""
        from visual_review import review_image

        def ask(prompt, images, *, thinking, max_side, parse):
            content = [vlm_client.image_part(image, max_side) for image in images]
            content.append({"type": "text", "text": prompt})
            body = {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                    "messages": [{"role": "user", "content": content}]}
            return vlm_client.complete(
                self.base_url, self._api_key, body, timeout=self.timeout, retry_temperature=self.retry_temperature,
                lock_folder=self.lock_dir, max_slots=self.max_slots, use_slots=self.max_slots is not None,
                retries=self.retries, retry_delay=self.retry_delay, parse=parse, thinking=thinking,
                thinking_control=self.thinking_control)

        profile = vlm_client.image_profile(self.endpoint_profile, api_key=self._api_key or "")
        return review_image(candidate, mode, ask=ask, profile=profile)

    def review_view(
        self,
        candidate: str | Path,
        *,
        front: str | Path | None = None,
        yaw: int | None = None,
        pose: str | None = None,
        notes: str | None = None,
        include_crops: bool = True,
        panel_mode: str | None = None,
        checklist_mode: str | None = None,
        save_panels_dir: str | Path | None = None,
        checks: dict | None = None,
        fresh: bool = False,
        meta: dict | None = None,
    ) -> dict:
        """Review one candidate view using side-by-side + zoomed crops, fixed checklist, and severity score.

        With a review log, an identical request (same candidate and front pixels, prompt, settings and
        model) returns the stored answer marked "cached"; `fresh` skips the lookup (controls). `checks`
        (the measured values at this time) and `meta` (group, run, path ...) are stored with the review."""
        req = self.view_request(candidate, front=front, yaw=yaw, pose=pose, notes=notes, include_crops=include_crops,
                                panel_mode=panel_mode, checklist_mode=checklist_mode)
        cand_im, front_im, pmode = req["candidate"], req["front"], req["panel_mode"]

        def panels():
            out = build_review_panels(cand_im, front_im, max_size=self.max_size, include_crops=include_crops,
                                      panel_mode=pmode)
            cap, _ = vlm_client.image_profile(self.endpoint_profile, api_key=self._api_key or "")
            prompt, out = vision_detail.prepare(req["prompt"], out, cap)
            if save_panels_dir is not None:
                out_dir = Path(save_panels_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                for idx, panel in enumerate(out, 1):
                    panel.save(out_dir / f"panel_{idx}.png")
            return prompt, out

        def call():
            prompt, images = panels()
            res = self.review(prompt, images)
            if res.get("ok") and isinstance(res.get("parsed"), dict):
                res.update(score_checklist(res["parsed"], yaw=yaw, scoring=self.scoring))
            return res

        key = req["key"]
        if self.log is None:
            return {**call(), "image_hash": key["image"]}
        info = {"path": str(candidate) if not isinstance(candidate, Image.Image) else None, **(meta or {})}
        res, _ = reviewlog.cached_call(self.log, call=call, checks=checks, fresh=fresh, meta=info, **key)
        if res.get("cached") and isinstance(res.get("parsed"), dict):
            res.update(score_checklist(res["parsed"], yaw=yaw, scoring=self.scoring))
        return {**res, "image_hash": key["image"]}

    def view_request(self, candidate, *, front=None, yaw=None, pose=None, notes=None, include_crops=True,
                     panel_mode=None, checklist_mode=None) -> dict:
        """The prompt and review-log key of one view review, without sending it (also used to import labels).

        key: candidate and front pixel hashes, question, prompt version (prompt text plus settings), model."""
        cand_im = _open_rgb(candidate)
        front_im = _open_rgb(front) if front is not None else None
        pmode = "pair" if not include_crops else (panel_mode or self.panel_mode)
        cmode = checklist_mode or self.checklist_mode
        prompt = build_checklist_prompt(
            yaw=yaw,
            pose=pose,
            has_front=(front_im is not None),
            has_crops=(pmode != "pair"),
            panel_mode=pmode,
            checklist_mode=cmode,
            notes=notes,
            measured_facts=measure_pair_facts(cand_im, front_im),
        )
        settings = {"panel_mode": pmode, "checklist_mode": cmode, "max_size": self.max_size,
                    "reasoning_effort": self.reasoning_effort, "temperature": self.temperature,
                    "url": self.base_url, "max_tokens": self.max_tokens,
                    "retry_temperature": self.retry_temperature, "native_panels": vision_detail.profile(self.endpoint_profile)}
        key = {"image": reviewlog.pixel_hash(cand_im),
               "refs": [reviewlog.pixel_hash(front_im)] if front_im is not None else [],
               "question": "checklist view review", "model": self.model,
               "prompt_version": reviewlog.text_hash(prompt + json.dumps(settings, sort_keys=True))}
        return {"key": key, "prompt": prompt, "candidate": cand_im, "front": front_im, "panel_mode": pmode}

    def review_batch(self, items: list[dict], *, default_prompt: str | None = None, on_item=None) -> list[dict]:
        """Run items concurrently (at most `self.concurrency` in flight), returning results in input order.

        Each item supports either:
        - Structured view review: `{"id": ..., "candidate": PATH, "front"?: PATH, "yaw"?: INT, "pose"?: STR,
          "checks"?: DICT, "fresh"?: BOOL, "group"?/"run"?/"slot"?: STR}` (logged and cached)
        - Raw prompt review: `{"id": ..., "prompt": STR, "images": [PATH, ...]}`
        """
        if not items:
            return []
        results: list[dict | None] = [None] * len(items)
        cb_lock = threading.Lock()

        def _work(idx: int, item: dict) -> tuple[int, dict]:
            if "candidate" in item and not item.get("prompt"):
                res = self.review_view(
                    item["candidate"],
                    front=item.get("front"),
                    yaw=item.get("yaw"),
                    pose=item.get("pose"),
                    notes=item.get("notes"),
                    include_crops=item.get("include_crops", True),
                    checks=item.get("checks"),
                    fresh=bool(item.get("fresh")),
                    meta={k: item[k] for k in ("group", "run", "slot") if k in item},
                )
            else:
                prompt = item.get("prompt") or default_prompt
                if not prompt:
                    raise ValueError(f"Item {idx} ({item.get('id', idx)}) has no prompt or candidate")
                res = self.review(
                    prompt,
                    item.get("images") or (),
                    system=item.get("system"),
                    max_tokens=item.get("max_tokens"),
                    temperature=item.get("temperature"),
                    timeout=item.get("timeout"),
                )
                if res.get("ok") and isinstance(res.get("parsed"), dict) and "checklist" in res["parsed"]:
                    res.update(score_checklist(res["parsed"], yaw=item.get("yaw"), scoring=self.scoring))
            if "id" in item:
                res = {"id": item["id"], **res}
            return idx, res

        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futs = {pool.submit(_work, i, item): i for i, item in enumerate(items)}
            for fut in as_completed(futs):
                idx, res = fut.result()
                results[idx] = res
                if on_item is not None:
                    with cb_lock:
                        on_item(idx, res)
        return [r for r in results if r is not None]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", nargs="*", help="candidate image path (or multiple raw images with --prompt)")
    ap.add_argument("--front", help="approved front view placed beside the candidate for consistency")
    ap.add_argument("--yaw", type=int, default=None, help="target yaw in degrees (0-359)")
    ap.add_argument("--pose", help="target pose description when reviewing a re-posed view")
    ap.add_argument("--notes", help="optional extra brief constraints")
    ap.add_argument("--max-size", type=int, help="optional maximum full-view pixel dimension")
    ap.add_argument(
        "--panel-mode",
        choices=("single", "three", "pair"),
        default="three",
        help="image layout: 'single' combined sheet, 'three' panels, or 'pair' without crops",
    )
    ap.add_argument(
        "--checklist-mode",
        choices=("compact", "full"),
        default="full",
        help="checklist prompt/response style: 'compact' severities or 'full' per-item notes",
    )
    ap.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "default"),
        default=DEFAULT_REASONING_EFFORT,
        help=f"reasoning budget control supported by the endpoint (default {DEFAULT_REASONING_EFFORT})",
    )
    ap.add_argument("--no-crops", action="store_true", help="omit zoomed small-part inspection panels")
    ap.add_argument("--save-panels", help="optional directory to save the generated inspection panels")
    ap.add_argument(
        "--pass-score",
        type=float,
        default=DEFAULT_SCORING["pass_score"],
        help=f"accept threshold (default {DEFAULT_SCORING['pass_score']})",
    )
    ap.add_argument(
        "--base-url",
        help="OpenAI-compatible API base URL (default ARTPIPE_VLM_URL)",
    )
    ap.add_argument(
        "--model",
        help="exact model name to request (default ARTPIPE_VLM_MODEL)",
    )
    ap.add_argument("--max-tokens", type=int, help=f"completion token budget (endpoint default, otherwise {DEFAULT_MAX_TOKENS})")
    ap.add_argument("--temperature", type=float, default=None, help="optional sampling temperature")
    ap.add_argument("--timeout", type=float, help="wall-clock limit in seconds per attempt (endpoint default, otherwise the larger of 1200 and max tokens / 25)")
    ap.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_MAX_SLOTS,
        help=f"maximum concurrent requests in this worker (default {DEFAULT_MAX_SLOTS})",
    )
    ap.add_argument(
        "--max-slots",
        type=int,
        default=DEFAULT_MAX_SLOTS,
        help=f"machine-wide slot limit across all workers under data/artpipe/locks/ (default {DEFAULT_MAX_SLOTS})",
    )
    ap.add_argument("--lock-dir", help="slot lock folder under the project (default data/artpipe/locks/)")
    ap.add_argument("--retries", type=int, default=4, help="retry attempts on connection or reload errors")
    ap.add_argument("--prompt", help="custom prompt string (bypasses built-in checklist prompt)")
    ap.add_argument("--prompt-file", help="file containing custom prompt text")
    ap.add_argument("--system", help="optional system message")
    ap.add_argument("--batch", help="JSON file containing a list of review items")
    ap.add_argument("--no-log", action="store_true", help="neither read nor write the review log (no cache)")
    ap.add_argument("--fresh", action="store_true", help="skip the cache lookup (known-bad controls); still logged")
    ap.add_argument("--checks", help="JSON file of the candidate's measured checks, stored with the review")
    ap.add_argument("--out", help="write JSON result(s) to this path")
    args = ap.parse_args(argv)
    if args.save_panels:
        from owned_paths import empty_folder
        empty_folder(args.save_panels)
    from owned_paths import new_text, unused
    if args.out:
        unused(args.out)

    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8-sig")

    scoring = {"pass_score": args.pass_score}
    client = ReviewerClient(
        args.base_url,
        args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout=args.timeout,
        concurrency=args.concurrency,
        max_slots=args.max_slots,
        lock_dir=args.lock_dir,
        retries=args.retries,
        max_size=args.max_size,
        panel_mode="pair" if args.no_crops else args.panel_mode,
        checklist_mode=args.checklist_mode,
        reasoning_effort=args.reasoning_effort,
        scoring=scoring,
        log=None if args.no_log else "auto",
    )

    if args.batch:
        items = json.loads(Path(args.batch).read_text(encoding="utf-8-sig"))
        results = client.review_batch(items, default_prompt=prompt)
        ok = all(r.get("ok") for r in results)
        out_obj = {"ok": ok, "results": results}
    elif prompt:
        out_obj = client.review(prompt, args.images, system=args.system)
        ok = bool(out_obj.get("ok"))
    else:
        if len(args.images) != 1:
            ap.error("Provide exactly one candidate image (or use --batch / --prompt)")
        out_obj = client.review_view(
            args.images[0],
            front=args.front,
            yaw=args.yaw,
            pose=args.pose,
            notes=args.notes,
            include_crops=not args.no_crops,
            save_panels_dir=args.save_panels,
            checks=json.loads(Path(args.checks).read_text(encoding="utf-8-sig")) if args.checks else None,
            fresh=args.fresh,
        )
        ok = bool(out_obj.get("ok"))

    text = json.dumps(out_obj, indent=2, ensure_ascii=False)
    if args.out:
        new_text(args.out, text + "\n")
        print(json.dumps({"ok": ok, "out": args.out}))
    else:
        print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        raise SystemExit(1) from None

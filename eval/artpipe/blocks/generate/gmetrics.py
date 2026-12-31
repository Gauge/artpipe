"""Measured checks on a generated image against its brief (pixels only; no model, no reviewer).

Every function reads the final RGB output. A check is `{"name", "value", "op", "limit"}`; `applicable(brief)` names the checks a
brief carries (a plain-background check needs a brief that asks for one; a pixel-grid check a pixel-art brief). Limits are in `LIMITS`;
they were placed on synthetic extremes and the planted defects (`gplants.py`), not on any engine's pass rate, and the report prints
each one's measured catch and false-fail rate.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

WORK = 256       # long side for region measures (background, subject mask, hue)
EDGE_WORK = 512  # long side for the sharpness measure
HUES = (("red", 345, 15, 0), ("orange", 15, 40, 28), ("yellow", 40, 70, 55), ("green", 70, 160, 120),
        ("cyan", 160, 205, 185), ("blue", 205, 255, 225), ("purple", 255, 300, 280), ("pink", 300, 345, 325))
HUE_CENTRE = {n: c for n, _, _, c in HUES}
HIT_HALF = 35           # degrees either side of the named hue that count as that colour
SAT_MIN, VAL_MIN = 0.22, 0.10

# name: (op, limit). Placed before any pass rate was read; see the block doc for how each was set.
LIMITS = {
    "size_exact": ("==", 0),
    "blank": (">=", 14.0),            # luma standard deviation, levels
    "blur": (">=", 20.0),             # 95th percentile Sobel gradient over edge pixels of the luma at 512 px, levels per pixel
    "grain": ("<=", 3.5),             # mean luma std of the flattest quarter of 8x8 blocks, levels
    "plain_bg": (">=", 0.90),         # share of the border ring within 12 CIELAB units of its median
    "light_bg": (">=", 60.0),         # CIELAB L* of the ring median
    "dark_bg": ("<=", 40.0),          # the same, for a plain dark backdrop (dark_moody briefs)
    "framed": (">=", 0.012),          # smallest gap between the subject box and the edge, share of that side
    "subject_share": ("between", (0.04, 0.85)),
    "single_subject": (">=", 0.85),   # largest connected piece, share of the subject area
    "colour_hit": (">=", 0.30),       # share of chromatic subject pixels within HIT_HALF of the named hue
    "pixel_grid": (">=", 0.60),       # share of colour transitions on one lattice, above chance
    "pixel_palette": ("<=", 48),      # colours holding at least 0.1% of the pixels (4 bits per channel)
    "line_paper": (">=", 0.50),       # share of paper (light, uncoloured) pixels
    "line_colour": ("<=", 8.0),       # mean CIELAB chroma
    "line_ink": (">=", 0.004),        # share of dark ink pixels
    "line_tones": ("<=", 0.12),       # share of mid tones (neither ink nor paper): shading
    "flat_regions": (">=", 0.55),     # share of pixels whose 5x5 window has std at most 2 levels
    "flat_colours": ("<=", 40),       # colours holding at least 0.2% of the pixels (4 bits per channel)
    "mono_chroma": ("<=", 16.0),      # mean CIELAB chroma of a pencil or ink picture (paper tint allowed)
}
# which brief kinds carry a check: (brief flag or None, styles or None (any), styles it skips)
NEEDS = {
    "plain_bg": ("isolated", None, ()), "light_bg": ("isolated", None, ("dark_moody",)), "dark_bg": ("isolated", ("dark_moody",), ()),
    "framed": ("isolated", None, ()), "subject_share": ("isolated", None, ()), "single_subject": ("single", None, ()),
    "pixel_grid": (None, ("pixel_art",), ()), "pixel_palette": (None, ("pixel_art",), ()),
    "line_paper": (None, ("line_art",), ()), "line_colour": (None, ("line_art",), ()), "line_ink": (None, ("line_art",), ()),
    "line_tones": (None, ("line_art",), ()),
    "flat_regions": (None, ("flat_vector",), ()), "flat_colours": (None, ("flat_vector",), ()),
    "mono_chroma": (None, ("pencil_sketch", "ink_wash"), ()),
}
# A bust crop touches the bottom edge by definition, so a head-and-shoulders portrait is not asked to leave a gap there.
SKIP_SUBJECT = {"framed": ("portrait",)}
CHECKS = tuple(LIMITS)
THIN = ("line_art", "pencil_sketch", "ink_wash")  # thin-stroke styles: the subject mask joins strokes before it is measured


def applicable(brief: dict) -> list[str]:
    out = []
    for name in CHECKS:
        flag, styles, skip = NEEDS.get(name, (None, None, ()))
        if brief.get("subject") in SKIP_SUBJECT.get(name, ()):
            continue
        if (flag is None or brief.get(flag)) and (styles is None or brief["style"] in styles) and brief["style"] not in skip:
            if name == "colour_hit" and not brief.get("colour"):
                continue
            out.append(name)
    return out


def small(rgb: np.ndarray, side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    k = side / max(h, w)
    return rgb if k >= 1 else cv2.resize(rgb, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)


def lab(rgb: np.ndarray) -> np.ndarray:
    x = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    x[..., 0] *= 100.0 / 255.0
    x[..., 1:] -= 128.0
    return x


def luma(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)


def ring(h: int, w: int, frac: float = 0.03) -> np.ndarray:
    t = max(3, int(frac * min(h, w)))
    m = np.zeros((h, w), bool)
    m[:t] = m[-t:] = True
    m[:, :t] = m[:, -t:] = True
    return m


def backdrop(rgb: np.ndarray, thick: bool = False) -> dict:
    """The border ring's median colour, how much of the ring is that colour, and the subject mask (everything unlike it)."""
    s = small(rgb, WORK)
    L = lab(s)
    r = ring(*s.shape[:2])
    med = np.median(L[r], axis=0)
    dist = np.sqrt(((L - med) ** 2).sum(-1))
    flat = float((dist[r] <= 12.0).mean())
    mask = dist > (10.0 if thick else 14.0)
    # Thin strokes (line art) leave a fragmented mask of strokes only: keep every stroke, close the gaps between strokes at a larger
    # scale and fill what the outline encloses, so the drawing is one blob. Painted subjects drop specks with an opening instead.
    k = max(3, int(round(min(s.shape[:2]) * (0.05 if thick else 0.012))) | 1)
    m8 = mask.astype(np.uint8)
    if not thick:
        m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    if thick:
        pad = np.pad(1 - m8, 1, constant_values=1)  # background connected to the border; everything else is subject
        flood = pad.copy()
        cv2.floodFill(flood, None, (0, 0), 2)
        m8 = (flood[1:-1, 1:-1] != 2).astype(np.uint8)
    mask = m8
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area = mask.shape[0] * mask.shape[1]
    keep = np.zeros(n, bool)
    for i in range(1, n):
        keep[i] = stats[i, cv2.CC_STAT_AREA] >= 0.002 * area
    mask = keep[labels]
    return {"ring_flat": flat, "ring_L": float(med[0]), "mask": mask, "labels": labels, "stats": stats, "keep": keep}


def hue_deg(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV_FULL)[..., 0].astype(np.float32) * (360.0 / 255.0)


def hsv(rgb: np.ndarray):
    h = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    return h[..., 0] * (360.0 / 255.0), h[..., 1] / 255.0, h[..., 2] / 255.0


def hue_dist(h: np.ndarray, centre: float) -> np.ndarray:
    d = np.abs(h - centre)
    return np.minimum(d, 360.0 - d)


# ---------------------------------------------------------------- measures

def m_blank(rgb):
    return float(luma(rgb).std())


def m_blur(rgb):
    g = luma(small(rgb, EDGE_WORK))
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    edge = mag[mag >= 2.0]  # pixels on an edge at all; a blurred edge is wide and shallow, a sharp one is steep
    return float(np.percentile(edge, 95.0)) if edge.size >= 200 else 0.0


def m_grain(rgb):
    g = luma(rgb)
    h, w = (g.shape[0] // 8) * 8, (g.shape[1] // 8) * 8
    b = g[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    s = np.sort(b.std(1))
    return float(s[: max(1, len(s) // 4)].mean())


def m_colour_hit(rgb, colour, mask=None):
    h, s, v = hsv(small(rgb, WORK))
    chroma = (s >= SAT_MIN) & (v >= VAL_MIN)
    if mask is not None and mask.shape == chroma.shape:
        chroma &= mask
    if chroma.mean() < 0.005:
        return 0.0
    return float((hue_dist(h, HUE_CENTRE[colour]) <= HIT_HALF)[chroma].mean())


def m_pixel_grid(rgb, sizes=(4, 5, 6, 8, 10, 12, 16, 20, 24, 32), thr=10.0):
    """Share of colour transitions that sit on one lattice, above chance: for each cell size s, the strongest residue of the edge
    columns and rows modulo s, as (share - 1/s) / (1 - 1/s). A pixel-art picture upscaled by s scores about 1; a smooth or
    soft-pixel picture scores near 0 whatever its content."""
    g = luma(rgb)
    dx = np.abs(np.diff(g, axis=1)) >= thr   # a transition between column x and x + 1
    dy = np.abs(np.diff(g, axis=0)) >= thr
    cols, rows = dx.sum(0), dy.sum(1)        # transitions per column gap, per row gap
    if cols.sum() + rows.sum() < 200:
        return 0.0
    best = 0.0
    for s in sizes:
        hc = np.bincount(np.arange(len(cols)) % s, weights=cols, minlength=s)
        hr = np.bincount(np.arange(len(rows)) % s, weights=rows, minlength=s)
        total = hc.sum() + hr.sum()
        peak = max(hc[o] + hr[o2] for o in range(s) for o2 in [o]) if total else 0.0  # same offset on both axes
        best = max(best, (peak / total - 1.0 / s) / (1.0 - 1.0 / s))
    return float(best)


def _palette(rgb, share, bits=4):
    q = (small(rgb, 512) >> (8 - bits)).reshape(-1, 3).astype(np.int32)
    code = (q[:, 0] << (2 * bits)) | (q[:, 1] << bits) | q[:, 2]
    _, cnt = np.unique(code, return_counts=True)
    return int((cnt >= share * len(code)).sum())


def m_line(rgb):
    L = lab(small(rgb, EDGE_WORK))
    chroma = np.hypot(L[..., 1], L[..., 2])
    paper = float(((L[..., 0] >= 80) & (chroma <= 12)).mean())
    tones = float(((L[..., 0] > 25) & (L[..., 0] < 75)).mean())
    return {"line_paper": paper, "line_colour": float(chroma.mean()), "line_ink": float((L[..., 0] <= 45).mean()), "line_tones": tones}


def m_flat(rgb):
    g = luma(small(rgb, EDGE_WORK))
    mean = cv2.blur(g, (5, 5))
    var = np.maximum(cv2.blur(g * g, (5, 5)) - mean * mean, 0)
    return {"flat_regions": float((np.sqrt(var) <= 2.0).mean()), "flat_colours": _palette(rgb, 0.002)}


def measure(rgb: np.ndarray, brief: dict) -> dict:
    """Raw values of every check the brief carries, by name."""
    need = set(applicable(brief))
    v = {"size_exact": 0.0 if list(rgb.shape[1::-1]) == list(brief["size"]) else 1.0, "blank": m_blank(rgb),
         "blur": m_blur(rgb), "grain": m_grain(rgb)}
    if need & {"plain_bg", "light_bg", "dark_bg", "framed", "subject_share", "single_subject"} or brief.get("colour"):
        bd = backdrop(rgb, thick=brief["style"] in THIN)
        mask = bd["mask"]
        if "plain_bg" in need:
            v["plain_bg"] = bd["ring_flat"]
            v["light_bg"] = v["dark_bg"] = bd["ring_L"]
        if "framed" in need:
            ys, xs = np.nonzero(mask)
            if len(xs):
                h, w = mask.shape
                v["framed"] = float(min(xs.min() / w, ys.min() / h, (w - 1 - xs.max()) / w, (h - 1 - ys.max()) / h))
            else:
                v["framed"] = 0.0
            v["subject_share"] = float(mask.mean())
            sizes = bd["stats"][1:, 4][bd["keep"][1:]] if len(bd["stats"]) > 1 else np.zeros(0)
            v["single_subject"] = float(sizes.max() / sizes.sum()) if len(sizes) else 0.0
        if brief.get("colour"):
            v["colour_hit"] = m_colour_hit(rgb, brief["colour"], mask if brief.get("isolated") else None)
    if "pixel_grid" in need:
        v["pixel_grid"] = m_pixel_grid(rgb)
        v["pixel_palette"] = float(_palette(rgb, 0.001))
    if "line_paper" in need:
        v.update(m_line(rgb))
    if "flat_regions" in need:
        v.update(m_flat(rgb))
    if "mono_chroma" in need:
        L = lab(small(rgb, EDGE_WORK))
        v["mono_chroma"] = float(np.hypot(L[..., 1], L[..., 2]).mean())
    return {k: v[k] for k in v if k in need or k in ("size_exact", "blank", "blur", "grain")}


def passes(name: str, value: float) -> bool:
    op, lim = LIMITS[name]
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if op == "between":
        return lim[0] <= value <= lim[1]
    return {"<=": value <= lim, ">=": value >= lim, "==": value == lim}[op]


def checks(values: dict) -> list[dict]:
    out = []
    for name, value in values.items():
        op, lim = LIMITS[name]
        c = {"name": name, "value": round(float(value), 5), "op": "<=" if op == "between" else op,
             "limit": lim if op != "between" else lim[1], "pass": passes(name, value)}
        if op == "between":
            c["limit_lo"] = lim[0]
            c["margin"] = round(min(value - lim[0], lim[1] - value) / max(lim[1], 1e-9), 4)
        out.append(c)
    return out


def score(rgb: np.ndarray, brief: dict) -> list[dict]:
    return checks(measure(rgb, brief))

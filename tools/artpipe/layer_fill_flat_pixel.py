"""Measured style routing and exact pixel-art join for shared behind-fill.

Stdlib-only at import time so `./art check` and CLI discovery load zero heavy libraries.

- `detect_fill_style(src_rgb)` measures pixel grid (`flat_pixel.py` + `transform_grid.py` + native 1x check)
  to route each picture to `"pixel_art"` or `"general"`.
- `pixel_art_upscale` / `pixel_art_join`: edits nearest-neighbor upscaled to a whole integer multiple near
  1 MP, resamples back onto the picture's exact pixel grid and palette, and joins pixel-by-pixel with
  zero soft border.
- `build_choice_sheet`: builds a 1:1 contact sheet around the target place (source crop + every fitted
  candidate with index, ID, and advisory notes) so the calling agent can look and choose.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


PIXEL_TARGET_PIXELS = 1_000_000


def _as_rgb_u8(image) -> Any:
    import numpy as np
    from PIL import Image

    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.clip(arr, 0, 255).astype(np.uint8)


def _as_mask_bool(mask, shape: tuple[int, int]) -> Any:
    import numpy as np
    from PIL import Image

    h, w = shape
    if isinstance(mask, (str, Path)):
        with Image.open(mask) as im:
            arr = np.asarray(im.convert("L"), dtype=np.uint8)
    elif isinstance(mask, Image.Image):
        arr = np.asarray(mask.convert("L"), dtype=np.uint8)
    else:
        arr = np.asarray(mask)
        if arr.ndim == 3:
            arr = arr[..., -1]
    if arr.shape[:2] != (h, w):
        pil = Image.fromarray((arr > 0).astype(np.uint8) * 255, "L").resize((w, h), Image.Resampling.NEAREST)
        arr = np.asarray(pil, dtype=np.uint8)
    return arr > (0 if arr.dtype == bool else 127)


def _extract_exact_or_dominant_palette(rgb, mask_include=None, *, max_exact: int = 128, max_centroids: int = 48):
    """Return exact unique RGB colours if compact, else Lab-merged dominant centroids."""
    import numpy as np
    from checks import colour

    pix = rgb[mask_include] if mask_include is not None and bool(mask_include.any()) else rgb.reshape(-1, 3)
    if len(pix) == 0:
        return np.zeros((0, 3), dtype=np.uint8), False
    codes = (
        (pix[:, 0].astype(np.int32) << 16)
        | (pix[:, 1].astype(np.int32) << 8)
        | pix[:, 2].astype(np.int32)
    )
    uniq, cnt = np.unique(codes, return_counts=True)
    order = np.argsort(cnt)[::-1]
    uniq = uniq[order]
    cnt = cnt[order]
    if len(uniq) <= max_exact:
        pal = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], axis=-1).astype(np.uint8)
        return pal, True

    # Quantize to 5-bit bins and take exact medians, merged in Lab
    q = (pix >> 3).astype(np.int32)
    qcodes = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    _, inv, qcnt = np.unique(qcodes, return_inverse=True, return_counts=True)
    qord = np.argsort(qcnt)[::-1]
    min_cnt = max(4, int(0.0008 * len(pix)))
    cands = []
    for idx in qord[: max_centroids * 3]:
        if qcnt[idx] < min_cnt and len(cands) >= 8:
            break
        pts = pix[inv == idx]
        cands.append(np.clip(np.rint(np.median(pts, axis=0)), 0, 255).astype(np.uint8))
    if not cands:
        return np.clip(np.rint(np.median(pix, axis=0, keepdims=True)), 0, 255).astype(np.uint8), False
    arr = np.asarray(cands, dtype=np.uint8)
    lab = colour.srgb_to_lab(arr[None], scale="byte")[0].astype(np.float32)
    kept: list[int] = []
    for i in range(len(arr)):
        if len(kept) >= max_centroids:
            break
        if kept and float(np.linalg.norm(lab[kept] - lab[i], axis=-1).min()) < 4.5:
            continue
        kept.append(i)
    return arr[kept], False


def _best_integer_upscale(w: int, h: int, *, target_pixels: int = PIXEL_TARGET_PIXELS) -> int:
    """Whole integer scale k >= 1 whose area (w*k)*(h*k) is closest to ~1 MP (capped at 16x)."""
    area = max(1, w * h)
    if area >= target_pixels:
        return 1
    k_lo = max(1, int(math.floor(math.sqrt(target_pixels / float(area)))))
    k_hi = min(16, k_lo + 1)
    best_k = k_lo
    best_err = abs(math.log(max(1.0, (w * k_lo) * (h * k_lo)) / float(target_pixels)))
    for k in (k_lo, k_hi):
        if k < 1 or k > 16:
            continue
        # Avoid exceeding 1.75 MP which models downsample anyway
        if (w * k) * (h * k) > 1_750_000 and k > 1:
            continue
        err = abs(math.log(max(1.0, (w * k) * (h * k)) / float(target_pixels)))
        if err < best_err:
            best_err = err
            best_k = k
    return best_k


GRID_OFF_SHARE_CLEAR_MAX = 0.30   # allow up to 30% off-grid change positions (JPEG/VAE ringing)
GRID_LLR_CLEAR_MIN = 40.0         # >= 40 bits (~1 in 10^12 by chance under uniform null)
GRID_LLR_UNCLEAR_MIN = 20.0       # 20..40 bits or >30% off-grid -> report unclear, caller pixel_art decides
GRID_MIN_POSITIONS = 12           # at least 12 distinct on-grid change positions across x+y
GRID_MIN_CELLS_LONG = 24          # at least 24 cells along the long edge (excludes coarse 8x8 vector boards)
GRID_MAX_CELL_SIZE = 16
CELLS_PLAIN, CELL_NOISE = 0.9, 32   # this share of the cells of pixel art changes by no more than this inside (saved as JPEG too)
# A cell of 2.5 or 3.3 pixels fits more ways than a whole one, so it needs more evidence. In 311 pictures of the open pool
# without one, no other step reached 180 bits or fell below 42 % off the grid; pixel art enlarged so has 170 to 830 and at most 20 %.
BROKEN_LLR_MIN, BROKEN_OFF_SHARE_MAX, BROKEN_RAW_ON = 120.0, 0.25, 1.1
NATIVE_MAX_SIDE, NATIVE_MAX_COLOURS = 256, 128        # a pixel picture at its own size (1x) that is clear
NATIVE_ASK_SIDE, NATIVE_ASK_COLOURS = 512, 256        # up to a whole game screen; a shrunken poster looks the same, so it is a question


def _binom_llr_bits(k_on: int, k_off: int, s: int) -> float:
    """Exact binomial log-likelihood ratio (bits) of `k_on` on-grid vs `k_off` off-grid positions against null 1/s.

    When `k_off == 0`, reduces exactly to `k_on * log2(s)`.
    """
    n = k_on + k_off
    if n == 0 or s < 2:
        return 0.0
    p = k_on / float(n)
    p0 = 1.0 / float(s)
    if p <= p0:
        return 0.0
    llr = 0.0
    if k_on > 0:
        llr += k_on * math.log2(p / p0)
    if k_off > 0:
        llr += k_off * math.log2((1.0 - p) / (1.0 - p0))
    return llr


def _edge_positions(rgb):
    """Edge energy over x and y, the places where it peaks, and the plain steps: (ex, px, wx, ey, py, wy, (x, y))."""
    import numpy as np

    arr = rgb.astype(np.int16)
    dx = np.abs(arr[:, 1:, :] - arr[:, :-1, :]).max(axis=-1)
    dy = np.abs(arr[1:, :, :] - arr[:-1, :, :]).max(axis=-1)

    thr = 12
    ex = np.where(dx >= thr, dx - thr + 1, 0).mean(axis=0).astype(np.float64)
    ey = np.where(dy >= thr, dy - thr + 1, 0).mean(axis=1).astype(np.float64)
    cx = (dx >= thr).mean(axis=0)
    cy = (dy >= thr).mean(axis=1)

    def _active_positions(e, c):
        if len(e) < 3:
            return np.array([], dtype=int), np.array([], dtype=np.float64)
        nz = e[e > 0]
        if len(nz) == 0:
            return np.array([], dtype=int), np.array([], dtype=np.float64)
        e_floor = max(0.08, 0.04 * float(np.percentile(nz, 90)))
        c_floor = 0.005
        pos, wts = [], []
        for i in range(len(e)):
            if e[i] < e_floor or c[i] < c_floor:
                continue
            left = e[i - 1] if i > 0 else 0.0
            right = e[i + 1] if i + 1 < len(e) else 0.0
            if e[i] >= left and e[i] >= right and (e[i] > left or e[i] > right or (left == 0.0 and right == 0.0)):
                pos.append(i + 1)
                wts.append(e[i])
        return np.asarray(pos, dtype=int), np.asarray(wts, dtype=np.float64)

    px, wx = _active_positions(ex, cx)
    py, wy = _active_positions(ey, cy)
    return ex, px, wx, ey, py, wy, (dx.mean(axis=0), dy.mean(axis=1))


def _measure_grid_positions(rgb, edges=None) -> dict:
    """Count distinct x and y colour-change positions over the whole image and test alignment to every cell size s."""
    import numpy as np

    h, w = rgb.shape[:2]
    ex, px, wx, ey, py, wy, _ = edges or _edge_positions(rgb)
    all_e = float(ex.sum() + ey.sum())
    xs_idx = np.arange(1, w)
    ys_idx = np.arange(1, h)

    # Search past GRID_MAX_CELL_SIZE up to 64 so coarse geometric grids (e.g. 64px vector chessboards)
    # expose their true coarse period instead of aliasing onto s=16.
    max_s = min(64, max(GRID_MAX_CELL_SIZE, min(h, w) // 4))
    best: dict | None = None
    rows: dict = {}
    for s in range(2, max_s + 1):
        best_ox, on_x, e_on_x = 0, 0, 0.0
        if len(px) > 0:
            rem_x = px % s
            for ox in range(s):
                m = rem_x == ox
                k = int(m.sum())
                if k > on_x or (k == on_x and float(wx[m].sum()) > e_on_x):
                    best_ox, on_x, e_on_x = ox, k, float(wx[m].sum())
        best_oy, on_y, e_on_y = 0, 0, 0.0
        if len(py) > 0:
            rem_y = py % s
            for oy in range(s):
                m = rem_y == oy
                k = int(m.sum())
                if k > on_y or (k == on_y and float(wy[m].sum()) > e_on_y):
                    best_oy, on_y, e_on_y = oy, k, float(wy[m].sum())

        off_x = int(len(px) - on_x)
        off_y = int(len(py) - on_y)
        k_on = on_x + on_y
        k_off = off_x + off_y
        llr = _binom_llr_bits(k_on, k_off, s)
        grid_ex = float(ex[(xs_idx % s) == best_ox].sum()) if w > 1 else 0.0
        grid_ey = float(ey[(ys_idx % s) == best_oy].sum()) if h > 1 else 0.0
        raw_on = (grid_ex + grid_ey) / max(1e-9, all_e)
        off_share = k_off / float(max(1, k_on + k_off))
        row = {
            "cell_size": s,
            "offset": [best_ox, best_oy],
            "on_x": on_x,
            "off_x": off_x,
            "on_y": on_y,
            "off_y": off_y,
            "k_on": k_on,
            "k_off": k_off,
            "llr_bits": round(llr, 2),
            "off_grid_share": round(off_share, 4),
            "raw_on_share": round(raw_on, 4),
            "cells_long": max(w // s, h // s),
            "allowed_off_grid_share": GRID_OFF_SHARE_CLEAR_MAX,
        }
        rows[s] = row
        if best is None or row["llr_bits"] > best["llr_bits"] or (
            row["llr_bits"] == best["llr_bits"] and row["raw_on_share"] > best["raw_on_share"]
        ):
            best = row
    if best:
        # Noise adds change positions on every second pixel, so half a cell can count more: the edges themselves
        # lie on the whole cell then.
        for times in (4, 3, 2):
            whole = rows.get(best["cell_size"] * times)
            if (whole and whole["raw_on_share"] >= 0.8 * best["raw_on_share"] and whole["llr_bits"] >= GRID_LLR_CLEAR_MIN
                    and whole["off_grid_share"] <= GRID_OFF_SHARE_CLEAR_MAX):
                best = whole
                break
    return best or {
        "cell_size": 0, "offset": [0, 0], "on_x": 0, "off_x": 0, "on_y": 0, "off_y": 0,
        "k_on": 0, "k_off": 0, "llr_bits": 0.0, "off_grid_share": 1.0, "raw_on_share": 0.0,
        "cells_long": 0, "allowed_off_grid_share": GRID_OFF_SHARE_CLEAR_MAX,
    }


def cell_starts(style, shape) -> tuple[Any, Any]:
    """(ys, xs): first pixel of every cell row and column of a measured picture, 0 always the first."""
    import numpy as np

    if style.get("cell_cuts"):                          # a cell of 2.5 pixels: 2 and 3 in turn, as the picture shows them
        return tuple(np.asarray(k, int) for k in style["cell_cuts"])
    size = max(1, int(style.get("grid_size") or 1))
    ox, oy = (int(v) % size for v in style.get("grid_offset", [0, 0]))
    return tuple(np.r_[0, np.arange(first or size, length, size)] for first, length in ((oy, shape[0]), (ox, shape[1])))


def _cell_spread(image, ys, xs, y0, y1, x0, x1):
    """Greatest minus least inside each sampled cell, over channels if any."""
    import numpy as np

    low = high = None
    for dy in range(int((y1 - y0).max()) + 1):
        ry = ys + np.minimum(y0 + dy, y1)
        for dx in range(int((x1 - x0).max()) + 1):
            at = image[np.ix_(ry, xs + np.minimum(x0 + dx, x1))]
            low, high = (at, at) if low is None else (np.minimum(low, at), np.maximum(high, at))
    spread = high - low
    return spread.max(axis=2) if spread.ndim == 3 else spread


def _plain_cells(rgb, starts):
    """The share of the cells that are one colour, but for the noise of a saved picture. Of a large picture 65,536 cells, evenly spread.

    JPEG keeps brightness at full resolution and halves colour, so brightness is measured over the whole cell
    and colour over its middle where the cell is wide enough for one (4 px or more)."""
    import cv2
    import numpy as np

    sizes = [np.diff(np.r_[line, length]) for line, length in zip(starts, rgb.shape)]
    picked = [np.linspace(0, len(line) - 1, min(len(line), 256)).round().astype(int) for line in starts]
    (ys, xs), (tall, wide) = ([v[k] for v, k in zip(lines, picked)] for lines in (starts, sizes))
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.int16)
    zero_y, zero_x = np.zeros_like(tall), np.zeros_like(wide)
    luma_ok = _cell_spread(ycc[..., 0], ys, xs, zero_y, tall - 1, zero_x, wide - 1) <= CELL_NOISE
    ins_y = np.minimum(2, np.maximum(0, (tall - 2) // 2))
    ins_x = np.minimum(2, np.maximum(0, (wide - 2) // 2))
    has_mid = (tall[:, None] >= 4) & (wide[None, :] >= 4)
    chroma_ok = _cell_spread(ycc[..., 1:], ys, xs, ins_y, tall - 1 - ins_y, ins_x, wide - 1 - ins_x) <= CELL_NOISE
    return float((luma_ok & (~has_mid | chroma_ok)).mean())


def _broken_steps(positions, length, steps):
    """How many change positions lie on cuts ceil(k * step + offset - 0.5), for every step: (counts, offsets)."""
    import numpy as np

    counts, offsets = np.zeros(len(steps), int), np.zeros(len(steps))
    for i, step in enumerate(steps):
        phase = np.sort(positions % step)
        ring = np.r_[phase, phase + step]
        held = np.searchsorted(ring, phase + 1.0 - 1e-9) - np.arange(len(phase))
        j = int(held.argmax())
        counts[i] = held[j]
        # any offset between the last and the first member of the window gives the same cuts: the middle one
        offsets[i] = ((phase[j] + ring[j + held[j] - 1]) / 2.0) % step
    return counts, offsets


def _measure_broken_grid(shape, edges) -> dict | None:
    """The same test for a cell that is no whole number of pixels (pixel art enlarged by 2.5 or 3.3)."""
    import numpy as np

    h, w = shape
    ex, px, _, ey, py, _, plain = edges
    if min(len(px), len(py)) < 8:
        return None
    longest = max(h, w)
    steps = 1.0 / np.arange(1.0 / GRID_MAX_CELL_SIZE, 1.0 / 2.2, 1.0 / (6.0 * longest))
    nx, _ = _broken_steps(px, w, steps)
    ny, _ = _broken_steps(py, h, steps)
    total = len(px) + len(py)
    score = np.array([_binom_llr_bits(int(k), int(total - k), float(f)) for k, f in zip(nx + ny, steps)])
    step = float(steps[int(score.argmax())])
    found = []
    for pos, length, energy, step_at in ((px, w, ex, plain[0]), (py, h, ey, plain[1])):
        near = 1.0 / np.linspace(1.0 / step - 1.0 / (2.0 * length), 1.0 / step + 1.0 / (2.0 * length), 241)
        n, off = _broken_steps(pos, length, near)
        best = np.flatnonzero(n == n.max())
        i = int(best[len(best) // 2])
        k = np.arange(-1, int(length / near[i]) + 2)
        cuts = np.ceil(k * near[i] + off[i] - 0.5).astype(int)
        cuts = cuts[(cuts > 0) & (cuts < length)]
        on, held = int(np.isin(pos, cuts).sum()), float(energy[cuts - 1].sum())     # the evidence, before any border gives way
        # Where two pixels lie equally near, one enlarger takes the left and another the right: the edge itself says which.
        size = np.r_[0.0, step_at, 0.0]                 # how much changes from pixel c - 1 to c
        left, right = size[cuts - 1], size[np.minimum(cuts + 1, length)]
        cuts = cuts + np.where(size[cuts] < 0.6 * np.maximum(left, right), np.where(left > right, -1, 1), 0)
        cuts = np.unique(cuts[(cuts > 0) & (cuts < length)])
        found.append((float(near[i]), on, held, [0, *cuts.tolist()]))
    (fx, on_x, e_x, xs), (fy, on_y, e_y, ys) = found
    on = on_x + on_y
    return {
        "cell": [round(fx, 3), round(fy, 3)], "cuts": [ys, xs],
        "on_x": on_x, "off_x": len(px) - on_x, "on_y": on_y, "off_y": len(py) - on_y, "k_on": on, "k_off": total - on,
        "llr_bits": round(_binom_llr_bits(on, total - on, (fx + fy) / 2), 2),
        "off_grid_share": round((total - on) / float(total), 4),
        "raw_on_share": round((e_x + e_y) / max(1e-9, float(ex.sum() + ey.sum())), 4),
        "cells_long": int(max(w / fx, h / fy)),
    }


_MEASURED: dict = {}                # the last pictures' measures by content: every step of one job asks for the same source


def detect_fill_style(source_rgb, *, pixel_art=None) -> dict:
    """The one measure of whether a picture is pixel art, how large a cell is and where the first one begins (`_measure_style`).

    `pixel_art`: True or False is the caller's word and wins. A measure handed on (what this returned for the source picture)
    comes back as it is for every picture of that size, so a half-made picture is never measured in its place."""
    import copy
    import hashlib

    rgb = _as_rgb_u8(source_rgb)
    size = [int(rgb.shape[1]), int(rgb.shape[0])]
    if isinstance(pixel_art, dict):
        if pixel_art.get("size") == size:
            return pixel_art
        pixel_art = pixel_art["style_mode"] == "pixel_art"
    key = (hashlib.sha1(rgb.tobytes()).hexdigest(), *size, pixel_art)
    if key not in _MEASURED:
        found = _measure_style(rgb, pixel_art=pixel_art)
        while len(_MEASURED) >= 8:
            _MEASURED.pop(next(iter(_MEASURED)), None)
        _MEASURED[key] = {**found, "size": size}
    return copy.deepcopy(_MEASURED[key])


def _measure_style(source_rgb, *, pixel_art: bool | None = None) -> dict:
    """Measure pixel grid evidence and flat-colour compactness to classify as `'pixel_art'`, `'flat_vector'`, or `'general'`.

    Multi-pixel grids (`s >= 2`) are detected strictly from how many distinct x and y colour-change
    positions lie on one periodic grid (`k_on * log2(s)` binomial log-likelihood ratio against uniform
    chance, allowing up to 30% off-grid positions for JPEG/VAE ringing). Native 1x small pixel art
    stays on the small-canvas palette/sharpness rule. Ambiguous cases report `grid_clarity="unclear"`,
    and an explicit `pixel_art=True|False` caller override always decides.
    """
    import numpy as np
    import flat_pixel

    rgb = _as_rgb_u8(source_rgb)
    h, w = rgb.shape[:2]
    # On very large canvases (>1536 px), analyze on a bounded strided view so 4000x4000 stays fast & <8 GB
    if max(h, w) > 1536:
        import cv2
        sc = 1024.0 / float(max(h, w))
        rgb_a = cv2.resize(rgb, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
    else:
        rgb_a = rgb
    fp = flat_pixel.analyze_style(rgb_a)

    codes = (
        (rgb_a[..., 0].astype(np.int32) << 16)
        | (rgb_a[..., 1].astype(np.int32) << 8)
        | rgb_a[..., 2].astype(np.int32)
    )
    unique_colours = int(len(np.unique(codes)))

    style_mode = "general"
    reason = "continuous tone or painterly surface"
    grid_size = 0
    grid_offset = [0, 0]
    exact_grid = False
    grid_clarity = "clear"
    edges = _edge_positions(rgb)            # the picture itself: a smaller copy of a large one has no grid any more
    ev = _measure_grid_positions(rgb, edges)
    broken = None

    cand_s = int(ev["cell_size"])
    valid_cell = (2 <= cand_s <= GRID_MAX_CELL_SIZE) and (int(ev["cells_long"]) >= GRID_MIN_CELLS_LONG)
    raw_min_clear = 0.72 if cand_s == 2 else max(0.50, 2.5 / max(2, cand_s))
    raw_min_unclear = 0.62 if cand_s == 2 else max(0.28, 2.0 / max(2, cand_s))

    native_look = (
        max(h, w) <= NATIVE_ASK_SIDE
        and unique_colours <= NATIVE_ASK_COLOURS
        and float(fp.get("flat_share") or 0.0) < 0.80
        and float(fp.get("edge_steepness") or 0.0) >= 0.90
        and float(fp.get("bimodal_step_share") or 0.0) >= 0.85
    )
    native_1x = native_look and max(h, w) <= NATIVE_MAX_SIDE and unique_colours <= NATIVE_MAX_COLOURS

    whole_grid = (
        valid_cell
        and int(ev["k_on"]) >= GRID_MIN_POSITIONS
        and float(ev["llr_bits"]) >= GRID_LLR_CLEAR_MIN
        and float(ev["off_grid_share"]) <= GRID_OFF_SHARE_CLEAR_MAX
        and float(ev["raw_on_share"]) >= raw_min_clear
    )
    if pixel_art is not False and not whole_grid:
        broken = _measure_broken_grid((h, w), edges)
        if broken is not None and not (
            min(broken["on_x"], broken["on_y"]) >= 8
            and broken["cells_long"] >= GRID_MIN_CELLS_LONG
            and broken["llr_bits"] >= BROKEN_LLR_MIN
            and broken["off_grid_share"] <= BROKEN_OFF_SHARE_MAX
            and broken["raw_on_share"] >= BROKEN_RAW_ON * 2 / sum(broken["cell"])
        ):
            broken = None

    if broken is not None:
        style_mode = "pixel_art"
        grid_size = max(2, int(round(sum(broken["cell"]) / 2)))
        ev = broken
        grid_clarity = "clear" if pixel_art is None else "caller_override"
        reason = (f"pixel grid of {broken['cell'][0]} x {broken['cell'][1]} px found (on={ev['on_x']}+{ev['on_y']}, "
                  f"off={ev['off_x']}+{ev['off_y']}, llr={ev['llr_bits']} bits)")
    elif pixel_art is True:
        style_mode = "pixel_art"
        if valid_cell and float(ev["llr_bits"]) >= GRID_LLR_UNCLEAR_MIN:
            grid_size = cand_s
            grid_offset = list(ev["offset"])
            exact_grid = float(ev["off_grid_share"]) <= 0.05
        else:
            grid_size = 1
            grid_offset = [0, 0]
            exact_grid = True
        grid_clarity = "caller_override"
        reason = f"caller set pixel_art=True (grid={grid_size}x, offset={grid_offset})"
    elif pixel_art is not False:
        # 1. Clear multi-pixel grid: strong binomial LLR across distinct x+y change positions,
        #    low off-grid share (<= 30%), and genuine edge-energy concentration on the grid.
        if whole_grid:
            style_mode = "pixel_art"
            grid_size = cand_s
            grid_offset = list(ev["offset"])
            exact_grid = float(ev["off_grid_share"]) <= 0.05
            grid_clarity = "clear"
            reason = (
                f"{grid_size}x pixel grid found (offset={grid_offset}, on={ev['on_x']}+{ev['on_y']}, "
                f"off={ev['off_x']}+{ev['off_y']}, llr={ev['llr_bits']} bits, raw_on={ev['raw_on_share']})"
            )
        # 2. Native 1x small pixel art (no multi-pixel period exists; small canvas, compact palette, crisp 1px steps)
        elif native_1x:
            style_mode = "pixel_art"
            grid_size = 1
            grid_offset = [0, 0]
            exact_grid = True
            grid_clarity = "clear"
            reason = f"native 1x pixel grid found ({w}x{h}, {unique_colours} unique colours)"
        # 3. Unclear periodic grid (real periodicity but >30% off-grid noise or borderline LLR):
        #    report unclear so the caller's `pixel_art` field can decide.
        elif (
            valid_cell
            and int(ev["k_on"]) >= GRID_MIN_POSITIONS
            and float(ev["llr_bits"]) >= GRID_LLR_UNCLEAR_MIN
            and float(ev["raw_on_share"]) >= raw_min_unclear
        ):
            grid_clarity = "unclear"
            reason = (
                f"unclear {cand_s}x grid (on={ev['on_x']}+{ev['on_y']}, off={ev['off_x']}+{ev['off_y']}, "
                f"off_share={ev['off_grid_share']}, llr={ev['llr_bits']} bits); set pixel_art=True/False to decide"
            )
        # 4. Small, few colours, hard steps, no cells: a game screen at its own size or a shrunken flat picture.
        elif native_look:
            grid_clarity = "unclear"
            reason = (
                f"unclear whether this is pixel art at its own size ({w}x{h}, {unique_colours} colours) or a small flat "
                f"picture; set pixel_art=True/False to decide"
            )

    if style_mode == "pixel_art" and pixel_art is None and grid_size > 1:
        # Pixel art says that every cell is one colour. A printed screen and a woven one have the same period, but not that.
        plain = _plain_cells(rgb, cell_starts({"grid_size": grid_size, "grid_offset": grid_offset, **({"cell_cuts": broken["cuts"]} if broken else {})}, (h, w)))
        if plain < CELLS_PLAIN:
            reason = f"a pattern repeats every {broken['cell'] if broken else grid_size} px, but only {plain:.0%} of its cells are one colour, so this is no pixel art"
            ev.pop("cuts", None)
            style_mode, grid_size, grid_offset, exact_grid, broken = "general", 0, [0, 0], False, None

    upscale_factor = _best_integer_upscale(w, h) if style_mode == "pixel_art" else 1
    pal_rgb, pal_exact = _extract_exact_or_dominant_palette(rgb_a)

    return {
        "style_mode": style_mode,
        "reason": reason,
        "grid_size": int(grid_size),
        "grid_offset": grid_offset,
        **({"cell": broken["cell"], "cell_cuts": broken.pop("cuts")} if broken else {}),
        "exact_grid": bool(exact_grid),
        "grid_clarity": grid_clarity,
        "grid_unclear": grid_clarity == "unclear",
        "grid_evidence": ev,
        "upscale_factor": int(upscale_factor),
        "work_size": [int(w * upscale_factor), int(h * upscale_factor)],
        "unique_colours": unique_colours,
        "n_colours_92": int(fp.get("n_colours_92") or 0),
        "flat_share": float(fp.get("flat_share") or 0.0),
        "bimodal_step_share": float(fp.get("bimodal_step_share") or 0.0),
        "ortho_edge_share": float(fp.get("ortho_edge_share") or 0.0),
        "edge_steepness": float(fp.get("edge_steepness") or 0.0),
        "palette_count": int(len(pal_rgb)),
        "palette_exact": bool(pal_exact),
        "palette_rgb": pal_rgb.tolist(),
    }


def pixel_art_upscale(source_rgb, style_info: dict) -> tuple[Any, int]:
    """Enlarge pixel art without smoothing (exact nearest-neighbor) by whole integer factor near 1 MP."""
    import numpy as np
    from PIL import Image

    rgb = _as_rgb_u8(source_rgb)
    h, w = rgb.shape[:2]
    k = max(1, int(style_info.get("upscale_factor") or _best_integer_upscale(w, h)))
    if k == 1:
        return rgb.copy(), 1
    up = Image.fromarray(rgb, "RGB").resize((w * k, h * k), Image.Resampling.NEAREST)
    return np.asarray(up, dtype=np.uint8), k


def _align_draft_whole(src_rgb, draft_rgb, exclude_mask) -> tuple[Any, dict]:
    """Align whole draft anisotropic size + shift on unchanged pixels via shared `draft_join.align_thing`."""
    import numpy as np
    import draft_join

    h, w = src_rgb.shape[:2]
    if draft_rgb.shape[:2] != (h, w):
        from PIL import Image
        draft_rgb = np.asarray(Image.fromarray(draft_rgb, "RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
    aligned, facts = draft_join.align_thing(
        src_rgb,
        draft_rgb,
        exclude=exclude_mask,
        ground=False,
        local=False,
        whole_draft=True,
        max_scale_delta=0.06,
        max_shift_frac=0.06,
        pixel_art=False,
    )
    return aligned, facts


def _cell_block_reduce_mean(arr, ys, xs, row_h, col_w):
    """Vectorized mean of 2D/3D array inside each cell defined by (ys, xs) starts."""
    import numpy as np

    s0 = np.add.reduceat(arr.astype(np.float32), ys, axis=0)
    s1 = np.add.reduceat(s0, xs, axis=1)
    area = (row_h[:, None] * col_w[None, :]).astype(np.float32)
    return s1 / (area[..., None] if s1.ndim == 3 else area)


def _cell_block_median(rgb, ys, xs, row_h, col_w, margin: int = 0):
    """Fast per-cell median RGB (vectorized on regular cells, fallback on edge/irregular cells)."""
    import numpy as np

    h, w = rgb.shape[:2]
    gh, gw = len(ys), len(xs)
    out = np.empty((gh, gw, 3), dtype=np.uint8)
    # Fast vectorized path for all cells with the dominant regular (sh, sw) size (typically >98% of cells)
    sh = int(np.median(row_h)) if gh else 1
    sw = int(np.median(col_w)) if gw else 1
    reg_y = (row_h == sh)
    reg_x = (col_w == sw)
    if reg_y.any() and reg_x.any():
        ry = np.flatnonzero(reg_y)
        rx = np.flatnonzero(reg_x)
        # Check if regular cells form a contiguous span (always true for regular grid_size/grid_offset)
        if len(ry) == ry[-1] - ry[0] + 1 and len(rx) == rx[-1] - rx[0] + 1:
            y_lo, y_hi = int(ys[ry[0]]), int(ys[ry[-1]]) + sh
            x_lo, x_hi = int(xs[rx[0]]), int(xs[rx[-1]]) + sw
            my = margin if sh > 2 * margin else 0
            mx = margin if sw > 2 * margin else 0
            blk = rgb[y_lo:y_hi, x_lo:x_hi].reshape(len(ry), sh, len(rx), sw, 3)
            blk = blk[:, my:sh - my, :, mx:sw - mx, :].transpose(0, 2, 1, 3, 4).reshape(len(ry), len(rx), -1, 3)
            if blk.shape[2] == 1:
                med = blk[:, :, 0, :]
            elif blk.shape[2] <= 16:
                med = np.rint(np.median(blk, axis=2)).astype(np.uint8)
            else:
                med = np.rint(np.median(blk, axis=2)).astype(np.uint8)
            out[ry[0]:ry[-1] + 1, rx[0]:rx[-1] + 1] = med
            if reg_y.all() and reg_x.all():
                return out
            # Fill only the few irregular border rows/cols
            irreg_y = np.flatnonzero(~reg_y)
            irreg_x = np.flatnonzero(~reg_x)
            for gy in irreg_y:
                y0, y1 = int(ys[gy]), int(ys[gy] + row_h[gy])
                iy0 = y0 + margin if (y1 - y0) > 2 * margin else y0
                iy1 = y1 - margin if (y1 - y0) > 2 * margin else y1
                for gx in range(gw):
                    x0, x1 = int(xs[gx]), int(xs[gx] + col_w[gx])
                    ix0 = x0 + margin if (x1 - x0) > 2 * margin else x0
                    ix1 = x1 - margin if (x1 - x0) > 2 * margin else x1
                    out[gy, gx] = np.clip(np.rint(np.median(rgb[iy0:iy1, ix0:ix1].reshape(-1, 3), axis=0)), 0, 255).astype(np.uint8)
            for gy in ry:
                y0, y1 = int(ys[gy]), int(ys[gy] + row_h[gy])
                iy0 = y0 + margin if (y1 - y0) > 2 * margin else y0
                iy1 = y1 - margin if (y1 - y0) > 2 * margin else y1
                for gx in irreg_x:
                    x0, x1 = int(xs[gx]), int(xs[gx] + col_w[gx])
                    ix0 = x0 + margin if (x1 - x0) > 2 * margin else x0
                    ix1 = x1 - margin if (x1 - x0) > 2 * margin else x1
                    out[gy, gx] = np.clip(np.rint(np.median(rgb[iy0:iy1, ix0:ix1].reshape(-1, 3), axis=0)), 0, 255).astype(np.uint8)
            return out
    for gy in range(gh):
        y0, y1 = int(ys[gy]), int(ys[gy] + row_h[gy])
        iy0 = y0 + margin if (y1 - y0) > 2 * margin else y0
        iy1 = y1 - margin if (y1 - y0) > 2 * margin else y1
        for gx in range(gw):
            x0, x1 = int(xs[gx]), int(xs[gx] + col_w[gx])
            ix0 = x0 + margin if (x1 - x0) > 2 * margin else x0
            ix1 = x1 - margin if (x1 - x0) > 2 * margin else x1
            out[gy, gx] = np.clip(np.rint(np.median(rgb[iy0:iy1, ix0:ix1].reshape(-1, 3), axis=0)), 0, 255).astype(np.uint8)
    return out


def _expand_cells(cell_arr, row_h, col_w):
    """Expand a (gh, gw, ...) cell array to (h, w, ...) via NumPy repeat."""
    import numpy as np

    return np.repeat(np.repeat(cell_arr, row_h, axis=0), col_w, axis=1)


def _gridded_ground_cells(src, y_starts, x_starts, exclude_cells, pal_exact: bool):
    """bool (gh, gw): where the ground around each cell actually lies on the (y_starts, x_starts) grid."""
    import numpy as np
    from scipy import ndimage

    h, w = src.shape[:2]
    ys = np.asarray(y_starts, dtype=np.intp)
    xs = np.asarray(x_starts, dtype=np.intp)
    gh, gw = len(ys), len(xs)
    if gh == h and gw == w:
        return np.zeros((gh, gw), dtype=bool)
    row_h = np.diff(np.r_[ys, h])
    col_w = np.diff(np.r_[xs, w])

    arr = src.astype(np.float32)
    dx = np.abs(arr[:, 1:] - arr[:, :-1]).max(axis=2) if w > 1 else np.zeros((h, 0), np.float32)
    dy = np.abs(arr[1:, :] - arr[:-1, :]).max(axis=2) if h > 1 else np.zeros((0, w), np.float32)

    # Vectorized boundary step per side (top, bottom, left, right), masking out borders touching exclude_cells
    sides = np.full((4, gh, gw), np.nan, dtype=np.float32)
    if gh > 1:
        dy_col = np.add.reduceat(dy[ys[1:] - 1, :], xs, axis=1) / col_w[None, :]
        ok_top = ~exclude_cells[:-1, :]
        ok_bot = ~exclude_cells[1:, :]
        sides[0, 1:, :] = np.where(ok_top, dy_col, np.nan)
        sides[1, :-1, :] = np.where(ok_bot, dy_col, np.nan)
    if gw > 1:
        dx_row = np.add.reduceat(dx[:, xs[1:] - 1], ys, axis=0) / row_h[:, None]
        ok_left = ~exclude_cells[:, :-1]
        ok_right = ~exclude_cells[:, 1:]
        sides[2, :, 1:] = np.where(ok_left, dx_row, np.nan)
        sides[3, :, :-1] = np.where(ok_right, dx_row, np.nan)
    on_g = np.zeros((gh, gw), dtype=np.float32)
    has_side = np.isfinite(sides).any(axis=0)
    if has_side.any():
        on_g[has_side] = np.nanmax(sides[:, has_side], axis=0)

    # Vectorized interior step & coherent directional drift per cell (real smooth gradients drift
    # monotonically across a cell; JPEG/VAE noise inside a flat pixel-art cell oscillates and cancels).
    in_sum = np.zeros((gh, gw), dtype=np.float32)
    in_cnt = np.zeros((gh, gw), dtype=np.float32)
    dr_sum = np.zeros((gh, gw), dtype=np.float32)
    dr_cnt = np.zeros((gh, gw), dtype=np.float32)
    y_ends = np.r_[ys[1:], h]
    x_ends = np.r_[xs[1:], w]
    if h > 1:
        dy_pad = np.zeros((h, w), dtype=np.float32)
        dy_pad[:-1, :] = dy
        dy_pad[ys[1:] - 1, :] = 0.0  # exclude cell bottom borders
        dy_cell = np.add.reduceat(np.add.reduceat(dy_pad, ys, axis=0), xs, axis=1)
        has_y = row_h > 1
        in_sum[has_y, :] += dy_cell[has_y, :] / np.maximum((row_h[has_y, None] - 1) * col_w[None, :], 1)
        in_cnt[has_y, :] += 1.0
        span_y = np.abs(arr[y_ends - 1, :] - arr[ys, :]).max(axis=2)
        span_y_cell = np.add.reduceat(span_y, xs, axis=1) / col_w[None, :]
        dr_sum[has_y, :] += span_y_cell[has_y, :] / np.maximum(row_h[has_y, None] - 1, 1)
        dr_cnt[has_y, :] += 1.0
    if w > 1:
        dx_pad = np.zeros((h, w), dtype=np.float32)
        dx_pad[:, :-1] = dx
        dx_pad[:, xs[1:] - 1] = 0.0  # exclude cell right borders
        dx_cell = np.add.reduceat(np.add.reduceat(dx_pad, ys, axis=0), xs, axis=1)
        has_x = col_w > 1
        in_sum[:, has_x] += dx_cell[:, has_x] / np.maximum(row_h[:, None] * (col_w[None, has_x] - 1), 1)
        in_cnt[:, has_x] += 1.0
        span_x = np.abs(arr[:, x_ends - 1] - arr[:, xs]).max(axis=2)
        span_x_cell = np.add.reduceat(span_x, ys, axis=0) / row_h[:, None]
        dr_sum[:, has_x] += span_x_cell[:, has_x] / np.maximum(col_w[None, has_x] - 1, 1)
        dr_cnt[:, has_x] += 1.0
    in_g = np.where(in_cnt > 0, in_sum / np.maximum(in_cnt, 1.0), 0.0)
    drift_g = np.where(dr_cnt > 0, dr_sum / np.maximum(dr_cnt, 1.0), 0.0)

    gnd = ~exclude_cells
    if not gnd.any():
        return np.ones((gh, gw), dtype=bool)
    cell_grid = gnd & (on_g > 2.0 * in_g + 2.0)
    cell_smooth = gnd & (drift_g > 0.45) & (drift_g >= 0.75 * in_g) & (on_g <= 1.35 * in_g + 0.15)
    known = cell_grid | cell_smooth
    if not known.any():
        return np.full((gh, gw), bool(pal_exact), dtype=bool)
    if known.all():
        return cell_grid
    _, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
    return cell_grid[iy, ix]


def even_pixel_or_smooth(src, draft_rgb, paint, seen, matched=None, *, style_info=None):
    """Even tone of `paint` against `seen`: cell by cell on the measured grid where the ground has one, else pixel by pixel."""
    import numpy as np
    import draft_join

    reference = src.copy()
    reference[paint] = draft_rgb[paint]
    if not paint.any() or not seen.any():
        return reference
    h, w = src.shape[:2]
    info = style_info if style_info is not None else detect_fill_style(src, pixel_art=None)
    s = max(1, int(info.get("grid_size") or 1)) if info.get("style_mode") == "pixel_art" else 1
    if s <= 1:
        return draft_join.evened(reference, paint, matched, seen=seen)

    y_starts, x_starts = (k.tolist() for k in cell_starts(info, (h, w)))
    gh, gw = len(y_starts), len(x_starts)
    pal_exact = bool(info.get("palette_exact"))
    paint_cells = np.zeros((gh, gw), bool)
    seen_cells = np.zeros((gh, gw), bool)
    ref_cells = np.zeros((gh, gw, 3), np.uint8)
    mat_cells = np.zeros((gh, gw, 3), np.uint8) if matched is not None else None
    mat_rgb = matched[..., :3] if matched is not None else None
    for gy, y0 in enumerate(y_starts):
        y1 = min(h, y_starts[gy + 1] if gy + 1 < gh else h)
        for gx, x0 in enumerate(x_starts):
            x1 = min(w, x_starts[gx + 1] if gx + 1 < gw else w)
            paint_cells[gy, gx] = bool(paint[y0:y1, x0:x1].mean() >= 0.5)
            seen_cells[gy, gx] = bool(seen[y0:y1, x0:x1].mean() >= 0.5)
            ref_cells[gy, gx] = np.clip(np.rint(np.median(reference[y0:y1, x0:x1].reshape(-1, 3), axis=0)), 0, 255).astype(np.uint8)
            if mat_cells is not None:
                mat_cells[gy, gx] = np.clip(np.rint(np.median(mat_rgb[y0:y1, x0:x1].reshape(-1, 3), axis=0)), 0, 255).astype(np.uint8)

    gridded = _gridded_ground_cells(src, y_starts, x_starts, paint_cells, pal_exact)
    gridded_px = np.zeros((h, w), bool)
    out = reference.copy()
    if (paint_cells & gridded).any() and (seen_cells & gridded).any():
        ev_cells = draft_join.evened(ref_cells, paint_cells & gridded, mat_cells, seen=seen_cells & gridded)
    else:
        ev_cells = ref_cells
    for gy, y0 in enumerate(y_starts):
        y1 = min(h, y_starts[gy + 1] if gy + 1 < gh else h)
        for gx, x0 in enumerate(x_starts):
            x1 = min(w, x_starts[gx + 1] if gx + 1 < gw else w)
            if gridded[gy, gx]:
                gridded_px[y0:y1, x0:x1] = True
                if paint_cells[gy, gx]:
                    out[y0:y1, x0:x1] = ev_cells[gy, gx]
    smooth_paint = paint & ~gridded_px
    smooth_seen = seen & ~gridded_px
    if smooth_paint.any() and smooth_seen.any():
        ev_smooth = draft_join.evened(reference, smooth_paint, matched, seen=smooth_seen)
        out[smooth_paint] = ev_smooth[smooth_paint]
    return out


def pixel_art_join(
    source_rgb,
    draft_rgb,
    thing_mask,
    style_info: dict,
    *,
    protect=None,
    neighbours=None,
    goes_too=None,
    goes_too_boxes=None,
    shared_cut=None,
    more_colours=None,
    return_removed_mask=False,
) -> tuple[Any, Any, dict]:
    """Bring an edited pixel-art draft back to the picture's exact grid and palette, then join pixel-by-pixel.

    - Zero soft border (`edit_mask_u8` is strictly 0 or 255 on exact grid cells).
    - 100% byte-exact source pixels everywhere outside the changed connected cell component.
    - Tone-matches even shifts before cutting, and evens painted ground cell by cell on a measured grid or
      without a grid where the ground has none (mixed pixel-art + smooth scenes).
    - `goes_too` masks always go (plus connected changed cells around them); `goes_too_boxes` take
      changed cells inside each box; `neighbours`/`protect` guard whole grid cells without splitting them.
    """
    import numpy as np
    from scipy import ndimage
    from checks import colour
    import draft_join
    import seam_cut

    src = _as_rgb_u8(source_rgb)
    h, w = src.shape[:2]
    thing = ndimage.binary_fill_holes(_as_mask_bool(thing_mask, (h, w)))
    go_mask = _as_mask_bool(goes_too, (h, w)) if goes_too is not None else None
    prot = _as_mask_bool(protect, (h, w)) if protect is not None else None
    if shared_cut and neighbours is not None:
        from layer_fill_shared import _as_mask_alpha

        nb = _as_mask_alpha(neighbours, (h, w))
    else:
        nb = _as_mask_bool(neighbours, (h, w)) if neighbours is not None else None

    s = max(1, int(style_info.get("grid_size") or 1))
    ox, oy = (int(v) % s for v in style_info.get("grid_offset", [0, 0]))

    # Work at the upscaled resolution if draft_rgb is an exact integer multiple of src
    draft = _as_rgb_u8(draft_rgb)
    dh, dw = draft.shape[:2]
    align_excl = (thing | go_mask) if go_mask is not None else thing
    if dw >= w and dh >= h and dw % w == 0 and dh % h == 0 and (dw // w) == (dh // h):
        k = dw // w
        src_up = np.repeat(np.repeat(src, k, axis=0), k, axis=1)
        excl_up = np.repeat(np.repeat(align_excl, k, axis=0), k, axis=1)
    else:
        k = 1
        src_up = src
        excl_up = align_excl
        if (dh, dw) != (h, w):
            from PIL import Image
            draft = np.asarray(Image.fromarray(draft, "RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)

    # Align whole-draft anisotropic size + shift in the upscaled edit before grid-cell sampling
    aligned_up, align_facts = _align_draft_whole(src_up, draft, excl_up)
    dx_up, dy_up = (float(v) for v in align_facts.get("shift_xy_px", [0.0, 0.0]))

    stay_px = prot.copy() if prot is not None else np.zeros((h, w), dtype=bool)
    if nb is not None:
        stay_px |= nb >= .5

    # Bring the registered draft to source resolution and tone-match even shifts on unchanged ground
    if k == 1:
        draft_px_raw = aligned_up
    else:
        # Take exact median inside each k x k pixel block
        draft_px_raw = np.clip(
            np.rint(np.median(aligned_up.reshape(h, k, w, k, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, k * k, 3), axis=2)),
            0, 255,
        ).astype(np.uint8)
    tone_seen = ~align_excl & ~stay_px
    if int(tone_seen.sum()) < 24:
        tone_seen = ~align_excl
    matched_px, tone_info = seam_cut.match_tone(src, draft_px_raw, align_excl, tone_seen, pixel_art=False)

    # Extract source palette strictly from outside the removed object & goes_too so object-only colours cannot leak back
    outside_px = ~ndimage.binary_dilation(align_excl, iterations=max(2, s))
    pal_rgb, pal_exact = _extract_exact_or_dominant_palette(src, outside_px, max_exact=128, max_centroids=64)
    if len(pal_rgb) == 0:
        pal_rgb, pal_exact = _extract_exact_or_dominant_palette(src, None, max_exact=128, max_centroids=64)
    if more_colours is not None and len(more_colours):
        pal_rgb = np.concatenate([pal_rgb, more_colours]).astype(np.uint8)

    # Build grid cell bounds covering the full image (vectorized via reduceat/repeat for speed on 2 px cells at 1024 px)
    ys_arr, xs_arr = cell_starts(style_info, (h, w))
    gh, gw = len(ys_arr), len(xs_arr)
    row_h = np.diff(np.r_[ys_arr, h])
    col_w = np.diff(np.r_[xs_arr, w])
    cell_area = (row_h[:, None] * col_w[None, :]).astype(np.float32)

    go_box_px = np.zeros((h, w), dtype=bool)
    for item in (goes_too_boxes or ()):
        b = item.get("box") if isinstance(item, dict) else item
        if isinstance(b, (list, tuple)) and len(b) == 4:
            bx0, by0 = max(0, min(w, int(b[0]))), max(0, min(h, int(b[1])))
            bx1, by1 = max(0, min(w, int(b[2]))), max(0, min(h, int(b[3])))
            if bx1 > bx0 and by1 > by0:
                go_box_px[by0:by1, bx0:bx1] = True

    eff_cell = s
    margin = 1 if eff_cell >= 4 else 0
    if eff_cell >= 8:
        margin = max(1, eff_cell // 5)

    def _cell_any(m):
        return np.logical_or.reduceat(np.logical_or.reduceat(m, ys_arr, axis=0), xs_arr, axis=1)

    if s == 1 and gh == h and gw == w:
        src_cells = src
        draft_cells_raw = matched_px
        core_cells = thing
        go_cells = go_mask if go_mask is not None else np.zeros((h, w), dtype=bool)
        prot_cells = prot if prot is not None else np.zeros((h, w), dtype=bool)
        nb_cells = (nb >= 0.5) if nb is not None else np.zeros((h, w), dtype=bool)
        go_box_cells = go_box_px
    else:
        src_cells = _cell_block_median(src, ys_arr, xs_arr, row_h, col_w, margin=0)
        draft_cells_raw = _cell_block_median(matched_px, ys_arr, xs_arr, row_h, col_w, margin=margin)
        core_cells = _cell_any(thing)
        go_cells = _cell_any(go_mask) if go_mask is not None else np.zeros((gh, gw), dtype=bool)
        prot_cells = _cell_any(prot) if prot is not None else np.zeros((gh, gw), dtype=bool)
        if nb is not None:
            if shared_cut:
                nb_sum = np.add.reduceat(np.add.reduceat(nb.astype(np.float32), ys_arr, axis=0), xs_arr, axis=1)
                nb_cells = nb_sum >= 0.5 * cell_area
            else:
                nb_cells = _cell_any(nb >= 0.5)
        else:
            nb_cells = np.zeros((gh, gw), dtype=bool)
        go_box_cells = _cell_any(go_box_px) if go_box_px.any() else np.zeros((gh, gw), dtype=bool)

    # Whole-cell neighbour protection: never split a pixel-art cell at a staying neighbour edge
    stay_cells = prot_cells | nb_cells
    eff_core = core_cells & ~nb_cells
    eff_go = go_cells & ~stay_cells

    # Measure where the ground actually has the pixel grid s > 1 (mixed pictures can have grid in part and smooth ground elsewhere)
    gridded_cells = _gridded_ground_cells(src, ys_arr, xs_arr, core_cells | go_cells, pal_exact) if s > 1 else np.zeros((gh, gw), dtype=bool)
    all_gridded = bool(s > 1 and gridded_cells.all())
    any_gridded = bool(s > 1 and gridded_cells.any())

    # Snap draft cells to the exact source palette ONLY when the source ground truly has an exact compact palette
    # (never posterize a smooth painted floor into a handful of k-means centroids).
    import pixel_layers

    gridded_px = _expand_cells(gridded_cells, row_h, col_w) if any_gridded else np.zeros((h, w), dtype=bool)
    if pal_exact:
        draft_cells = pixel_layers.near_palette(draft_cells_raw, {"palette_rgb": pal_rgb})
    elif any_gridded:
        gpal, gpal_exact = _extract_exact_or_dominant_palette(src, outside_px & gridded_px, max_exact=128, max_centroids=64)
        draft_cells = draft_cells_raw.copy()
        if gpal_exact and len(gpal):
            snapped_g = pixel_layers.near_palette(draft_cells_raw, {"palette_rgb": gpal})
            draft_cells[gridded_cells] = snapped_g[gridded_cells]
    else:
        draft_cells = draft_cells_raw.copy()

    # Exact cell-by-cell connected removal mask (bounded around target; goes_too masks & boxes take all their changes)
    src_lab = colour.srgb_to_lab(src_cells, scale="byte").astype(np.float32)
    qdr_lab = colour.srgb_to_lab(draft_cells, scale="byte").astype(np.float32)
    cell_de = np.linalg.norm(qdr_lab - src_lab, axis=-1)
    changed_cells = cell_de > 4.0

    # Bounding region around core: generous enough for shadow/contact, tight enough to protect distant scene
    cy_idx, cx_idx = np.nonzero(eff_core)
    if len(cy_idx) > 0:
        span = max(int(cy_idx.max() - cy_idx.min() + 1), int(cx_idx.max() - cx_idx.min() + 1))
        rad = max(3, int(round(0.45 * span)))
        allowed = ndimage.binary_dilation(eff_core, iterations=rad)
    else:
        allowed = eff_core.copy()

    seed_cells = (eff_core | eff_go | (changed_cells & go_box_cells)) & ~stay_cells

    # Build combined matched plate (cell-snapped on gridded ground, pixel-smooth where ground has no grid)
    if all_gridded:
        matched_full = _expand_cells(draft_cells, row_h, col_w)
    elif any_gridded:
        matched_full = np.where(gridded_px[..., None], _expand_cells(draft_cells, row_h, col_w), matched_px)
    elif pal_exact and s == 1:
        matched_full = draft_cells.copy()
    else:
        matched_full = matched_px.copy()

    seed_px = ((thing | (go_mask if go_mask is not None else False)) & ~stay_px)
    if go_box_px.any():
        px_diff = np.linalg.norm(matched_full.astype(np.float32) - src.astype(np.float32), axis=2) > 8.0
        seed_px |= go_box_px & px_diff & ~stay_px
    if any_gridded:
        seed_px = np.where(gridded_px, _expand_cells(seed_cells, row_h, col_w), seed_px)

    if shared_cut:
        if all_gridded:
            cut = seam_cut.find_seam(
                src_cells, draft_cells, seed_cells, protect=stay_cells,
                mode="under", pixel_art=True,
                seam="off" if shared_cut == "tight" else "auto", joined=True,
            )
            edit_cells = cut["take_draft"]
            edit_mask = _expand_cells(edit_cells, row_h, col_w)
        else:
            cut = seam_cut.find_seam(
                src, matched_full, seed_px, protect=stay_px,
                mode="under", pixel_art=bool(pal_exact),
                seam="off" if shared_cut == "tight" else "auto", joined=True,
            )
            edit_mask = cut["take_draft"] & ~stay_px
            if any_gridded:
                # Keep whole cells on the gridded portion of a mixed picture
                edit_mask = np.where(gridded_px, snap_alpha_grid(edit_mask, style_info, affected=gridded_px), edit_mask)
                edit_mask &= ~stay_px
            if s == 1 and gh == h and gw == w:
                edit_cells = edit_mask
            else:
                em_sum = np.add.reduceat(np.add.reduceat(edit_mask.astype(np.int32), ys_arr, axis=0), xs_arr, axis=1)
                edit_cells = em_sum * 2 >= (row_h[:, None] * col_w[None, :])
    else:
        # Palette snapping for add and replace still uses the legacy cell selection.
        # Keep core cells plus changed cells connected to core inside the allowed bound (never stepping into stay_cells)
        cand_cells = (eff_core | (changed_cells & allowed)) & (~stay_cells | eff_core)
        lbl, _ = ndimage.label(cand_cells, structure=np.ones((3, 3), dtype=int))
        touch_labels = set(np.unique(lbl[eff_core]).tolist()) - {0}
        edit_cells = eff_core.copy()
        if touch_labels:
            edit_cells |= np.isin(lbl, list(touch_labels))
        edit_cells = ndimage.binary_fill_holes(edit_cells)

        # goes_too masks: always taken from draft, plus connected changed cells around each goes_too region
        if eff_go.any():
            gy_idx, gx_idx = np.nonzero(eff_go)
            go_span = max(int(gy_idx.max() - gy_idx.min() + 1), int(gx_idx.max() - gx_idx.min() + 1))
            go_allow = ndimage.binary_dilation(eff_go, iterations=max(2, int(round(0.35 * go_span))))
            go_cand = (eff_go | (changed_cells & go_allow)) & ~stay_cells
            glbl, _ = ndimage.label(go_cand, structure=np.ones((3, 3), dtype=int))
            gtouch = set(np.unique(glbl[eff_go]).tolist()) - {0}
            go_edit = eff_go.copy()
            if gtouch:
                go_edit |= np.isin(glbl, list(gtouch))
            edit_cells |= ndimage.binary_fill_holes(go_edit)

        # goes_too_boxes: box says where — take changed draft cells inside each box (never forcing unchanged cells)
        if go_box_cells.any():
            box_edit = changed_cells & go_box_cells & ~stay_cells
            edit_cells |= box_edit

        if stay_cells.any():
            edit_cells &= (~stay_cells | eff_core | eff_go)
        if nb_cells.any():
            edit_cells &= ~nb_cells
        edit_mask = _expand_cells(edit_cells, row_h, col_w)

    # Even painted tone against surrounding ground: cell by cell on gridded ground, pixel by pixel without a grid
    out_u8 = src.copy()
    if edit_mask.any():
        if any_gridded and (edit_cells & gridded_cells).any():
            seen_g = ~edit_cells & ~stay_cells & gridded_cells
            if seen_g.any():
                ref_cells = src_cells.copy()
                ref_cells[edit_cells & gridded_cells] = draft_cells[edit_cells & gridded_cells]
                ev_cells = draft_join.evened(ref_cells, edit_cells & gridded_cells, draft_cells, seen=seen_g)
                if pal_exact:
                    ev_cells = pixel_layers.near_palette(ev_cells, {"palette_rgb": pal_rgb})
            else:
                ev_cells = draft_cells
            g_edit_px = edit_mask & gridded_px
            out_u8 = np.where(g_edit_px[..., None], _expand_cells(ev_cells, row_h, col_w), out_u8)
        smooth_edit = edit_mask & ~gridded_px
        if smooth_edit.any():
            out_u8[smooth_edit] = matched_full[smooth_edit]
            seen_s = ~edit_mask & ~stay_px & ~gridded_px
            if seen_s.any() and not pal_exact:
                ev_s = draft_join.evened(out_u8, smooth_edit, matched_full, seen=seen_s)
                out_u8[smooth_edit] = ev_s[smooth_edit]
    edit_mask_u8 = (edit_mask.astype(np.uint8) * 255)

    # Measure border fit: check whether lines crossing the join border stay aligned (step <= ~1 px)
    border_step_px, line_border_fits = draft_join.measure_border_line_step(
        src, matched_full, edit_mask, ignore=stay_px if stay_px.any() else None,
    )
    outside_changed = int(np.count_nonzero((edit_mask_u8 == 0) & np.any(out_u8 != src, axis=-1)))
    far_changed = changed_cells & ~allowed & ~eff_go & ~go_box_cells
    left_out_cells = int(far_changed.sum())
    fits = bool(line_border_fits)
    stats = {
        "join": "pixel_art_exact",
        "style_mode": "pixel_art",
        "grid_size": s,
        "grid_offset": [ox, oy],
        "upscale_factor": k,
        "palette_size": int(len(pal_rgb)),
        "palette_exact": bool(pal_exact),
        "gridded_ground_share": round(float(gridded_px.mean()), 4),
        "tone": tone_info,
        "dx": round(dx_up / max(1, k), 3),
        "dy": round(dy_up / max(1, k), 3),
        "shift_px": round(math.hypot(dx_up, dy_up) / max(1, k), 2),
        "whole_draft_aligned": bool(align_facts.get("used_global")),
        "draft_scale_x": float(align_facts.get("draft_scale_x", 1.0)),
        "draft_scale_y": float(align_facts.get("draft_scale_y", 1.0)),
        "registration_used": bool(align_facts.get("used_global")),
        "wide_frac": round(float((edit_mask_u8 == 255).mean()), 4),
        "thing_frac": round(float(thing.mean()), 4),
        "goes_too_pixels": int(eff_go.sum() * s * s),
        "edit_cells": int(edit_cells.sum()),
        "total_cells": int(gh * gw),
        "outside_changed": outside_changed,
        "left_out_pixels": int(left_out_cells * s * s),
        "line_border_fits": bool(line_border_fits),
        "line_border_error_px": border_step_px,
        "border_line_step_px": border_step_px,
        "fits": fits,
        "soft_border": False,
        "matched_draft": matched_full,
    }
    if return_removed_mask:
        stats["_removed_mask"] = edit_mask_u8.copy()
    return out_u8, edit_mask_u8, stats


def snap_alpha_grid(mask, style, *, affected=None, minimum=None):
    """Take or drop whole source cells by majority, including partial border cells."""
    import numpy as np

    size = max(1, int(style.get("grid_size") or 1))
    if size == 1:
        return mask
    h, w = mask.shape
    ys, xs = cell_starts(style, (h, w))
    rows, cols = np.diff(np.r_[ys, h]), np.diff(np.r_[xs, w])
    count = np.add.reduceat(np.add.reduceat(mask, ys, axis=0, dtype=np.int32), xs, axis=1)
    area = rows[:, None] * cols
    take = count * 2 >= area if minimum is None else (count > 0) & (count >= minimum * area)
    binary = np.repeat(np.repeat(take, rows, axis=0), cols, axis=1)
    if affected is not None:
        active = np.logical_or.reduceat(np.logical_or.reduceat(affected, ys, axis=0), xs, axis=1)
        binary = np.where(np.repeat(np.repeat(active, rows, axis=0), cols, axis=1), binary, mask)
    return binary


NEW_COLOUR = 14.0      # Lab distance from every colour of the source at which paint was meant to have another colour
NEW_COLOURS = 8
NEAR_COLOURS = 12      # the same where an unnamed change may be a colour close to the old one
SMALL_CHANGE = 4.0     # Lab distance up to which a cell counts as unchanged


def _new_colours(src, painted, pmask):
    """The few main colours of the paint that the source has nothing like, such as the red of a door that was blue."""
    import numpy as np
    from checks import colour

    palette, _ = _extract_exact_or_dominant_palette(src, None, max_exact=128, max_centroids=64)
    paint = colour.srgb_to_lab(painted[pmask][None], scale="byte")[0].astype(np.float32)
    known = colour.srgb_to_lab(palette[None], scale="byte")[0].astype(np.float32)
    far = np.min([np.linalg.norm(paint - row, axis=1) for row in known], axis=0) > NEW_COLOUR
    if far.mean() < .05:       # stray edge pixels
        return None
    mask = np.zeros(pmask.shape, bool)
    mask[pmask] = far
    return _extract_exact_or_dominant_palette(painted, mask, max_exact=NEW_COLOURS, max_centroids=NEW_COLOURS)[0]


def _near_colours(src, painted, pmask):
    """All colours of the source, and the few main ones of the paint that it lacks, also close to an old one.

    A blue that only became lighter lies near the old one. It counts as new when the nearest colour would undo half of the change.
    That needs paint in the brightness of the source, or the drift of the draft would bring colours of its own."""
    import numpy as np
    from checks import colour

    palette, _ = _extract_exact_or_dominant_palette(src, None, max_exact=128, max_centroids=64)
    paint = colour.srgb_to_lab(painted[pmask][None], scale="byte")[0].astype(np.float32)
    known = colour.srgb_to_lab(palette[None], scale="byte")[0].astype(np.float32)
    change = np.linalg.norm(paint - colour.srgb_to_lab(src[pmask][None], scale="byte")[0], axis=1)
    limit = np.clip(.5 * change, SMALL_CHANGE, NEW_COLOUR)
    far = np.min([np.linalg.norm(paint - row, axis=1) for row in known], axis=0) > limit
    if far.mean() < .05:       # stray edge pixels
        return palette
    pixels = painted[pmask][far]
    exact = np.unique(pixels, axis=0)
    if len(exact) <= NEAR_COLOURS:
        return np.concatenate([palette, exact])
    # Each time the colour that brings the paint closest. Squared, so that a small tie counts beside a large coat: by size alone it gets specks.
    bins, group, count = np.unique(pixels >> 3, axis=0, return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    order = np.argsort(group, kind="stable")
    middle = np.array([np.median(part, axis=0) for part in np.split(pixels[order], np.cumsum(count)[:-1])])
    middle = np.rint(middle).astype(np.uint8)
    lab = colour.srgb_to_lab(middle[None], scale="byte")[0].astype(np.float32)
    if len(lab) > 2048:
        return np.concatenate([palette, _extract_exact_or_dominant_palette(pixels[None], None, max_exact=NEAR_COLOURS, max_centroids=NEAR_COLOURS)[0]])
    apart = np.linalg.norm(lab[:, None] - lab[None], axis=2) ** 2
    old = np.min([np.linalg.norm(lab - row, axis=1) for row in known], axis=0) ** 2
    able = np.flatnonzero(count >= 4)
    chosen = []
    while len(able) and len(chosen) < NEAR_COLOURS:
        rest = apart[chosen].min(axis=0, initial=np.inf)
        gain = np.maximum(np.minimum(rest, old)[:, None] - apart[:, able], 0).T @ count
        chosen.append(int(able[np.argmax(gain)]))
    for _ in range(8 if chosen else 0):      # the first ones were a compromise; each moves to the middle of what it covers
        owner = np.where(apart[chosen].min(axis=0) < old, apart[chosen].argmin(axis=0), -1)
        moved = [int(able[np.argmin(apart[able][:, owner == n] @ count[owner == n])]) if (owner == n).any() else i for n, i in enumerate(chosen)]
        if moved == chosen:
            break
        chosen = moved
    return np.concatenate([palette, middle[np.unique(chosen).astype(int)]])


def snap_painted_pixel_art(
    source_rgb,
    painted_rgb,
    painted_mask,
    *,
    alpha=None,
    exclude_mask=None,
    pixel_art: bool | None = None,
    style_info: dict | None = None,
    new_colours: bool = False,
    near_colours: bool = False,
):
    """Snap newly painted pixels (and optional alpha) onto the source pixel-art grid and palette.

    With `new_colours`, paint that the source has no colour near keeps a few of its own: an edit may ask for one.
    `near_colours` counts one close to the old colour too.
    Uses `detect_fill_style` and `pixel_art_join` directly so `whole` and `rounds` share one
    exact pixel-art grid + source-tone snapping path with fills.
    Returns `(snapped_rgb, snapped_alpha_or_None, info)`.
    """
    import numpy as np

    src = _as_rgb_u8(source_rgb)
    pnt = _as_rgb_u8(painted_rgb)
    h, w = src.shape[:2]
    pmask = _as_mask_bool(painted_mask, (h, w))
    info = style_info if style_info is not None else detect_fill_style(src, pixel_art=pixel_art)
    if info.get("style_mode") != "pixel_art" or not pmask.any():
        return pnt, alpha, {"applied": False, "style_mode": info.get("style_mode")}

    s = max(1, int(info.get("grid_size") or 1))
    ox, oy = (int(v) % s for v in info.get("grid_offset", [0, 0]))
    excl = _as_mask_bool(exclude_mask, (h, w)) if exclude_mask is not None else pmask
    more = (_near_colours if near_colours else _new_colours)(src, pnt, pmask) if new_colours else None
    joined, _, jfacts = pixel_art_join(src, pnt, excl, info, more_colours=more)
    out_rgb = pnt.copy()
    out_rgb[pmask] = joined[pmask]

    out_alpha = alpha
    if alpha is not None:
        a_arr = np.asarray(alpha)
        is_float = np.issubdtype(a_arr.dtype, np.floating)
        a_bin = (a_arr >= 0.5) if is_float else (a_arr >= 128)
        a_bin = snap_alpha_grid(a_bin, info, affected=pmask)
        out_alpha = a_bin.astype(np.float32) if is_float else (a_bin.astype(np.uint8) * 255)

    return out_rgb, out_alpha, {
        "applied": True,
        "grid_size": s,
        "grid_offset": [ox, oy],
        "palette_count": jfacts.get("palette_count"),
        "palette_exact": jfacts.get("palette_exact"),
        "snapped_px": int(pmask.sum()),
    }


def build_choice_sheet(
    source_rgb,
    thing_mask,
    candidates: list[dict],
    out_path: str | Path,
    *,
    pad_frac: float = 0.45,
) -> str:
    """Save one 1:1 contact sheet around the removed place: source crop + every fitted candidate with number & notes."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    src = _as_rgb_u8(source_rgb)
    h, w = src.shape[:2]
    mask = _as_mask_bool(thing_mask, (h, w))
    ys, xs = np.nonzero(mask)
    if len(ys) > 0:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        bw, bh = max(96, x1 - x0), max(96, y1 - y0)
        pad_x = max(32, int(round(bw * pad_frac)))
        pad_y = max(32, int(round(bh * pad_frac)))
        cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        cx1, cy1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
    else:
        cx0, cy0, cx1, cy1 = 0, 0, w, h

    # Draw thin magenta outline of target on the source crop
    marked = src.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(marked, contours, -1, (255, 20, 200), 2)

    font_hd = ImageFont.load_default()
    font_sm = ImageFont.load_default()
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    ):
        if Path(fp).exists():
            font_hd = ImageFont.truetype(fp, 17)
            font_sm = ImageFont.truetype(fp, 13)
            break

    def _crop_cand(cand):
        if cand.get("image") is not None:
            return cand["image"][cy0:cy1, cx0:cx1]
        pb = cand.get("patch_box")
        p = cand.get("patch")
        if p is not None and pb is not None:
            px0, py0, px1, py1 = (int(v) for v in pb)
            tile = src[cy0:cy1, cx0:cx1].copy()
            ix0, iy0 = max(cx0, px0), max(cy0, py0)
            ix1, iy1 = min(cx1, px1), min(cy1, py1)
            if ix1 > ix0 and iy1 > iy0:
                tile[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0] = p[iy0 - py0:iy1 - py0, ix0 - px0:ix1 - px0]
            return tile
        return src[cy0:cy1, cx0:cx1]

    def _tile(crop_rgb, title: str, sub: str):
        crop = Image.fromarray(crop_rgb, "RGB")
        # 1:1 pixels (for tiny native pixel-art crops < 180px, nearest upscale by integer so labels fit cleanly)
        cw, ch = crop.size
        if max(cw, ch) < 180:
            mult = max(2, int(math.ceil(200.0 / max(1, max(cw, ch)))))
            crop = crop.resize((cw * mult, ch * mult), Image.Resampling.NEAREST)
        bar_h = 46
        canvas = Image.new("RGB", (max(crop.width, 220), crop.height + bar_h), (24, 26, 32))
        dr = ImageDraw.Draw(canvas)
        dr.text((8, 6), title[:48], fill=(242, 245, 248), font=font_hd)
        dr.text((8, 26), sub[:56], fill=(185, 195, 210), font=font_sm)
        canvas.paste(crop, (0, bar_h))
        return canvas

    def _crop_mask(cand):
        if cand.get("mask") is not None:
            return cand["mask"][cy0:cy1, cx0:cx1]
        pb = cand.get("patch_box")
        pm = cand.get("patch_mask")
        if pm is not None and pb is not None:
            px0, py0, px1, py1 = (int(v) for v in pb)
            tile = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
            ix0, iy0 = max(cx0, px0), max(cy0, py0)
            ix1, iy1 = min(cx1, px1), min(cy1, py1)
            if ix1 > ix0 and iy1 > iy0:
                tile[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0] = pm[iy0 - py0:iy1 - py0, ix0 - px0:ix1 - px0]
            return tile
        return np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)

    tiles = [_tile(marked[cy0:cy1, cx0:cx1], "0: Source (1:1)", f"crop=({cx0},{cy0})-({cx1},{cy1})")]
    if candidates:
        import layer_fill_shared as _lfs
        first_c = candidates[0]
        taken_vis = _lfs.build_taken_overlay(src[cy0:cy1, cx0:cx1], mask[cy0:cy1, cx0:cx1], _crop_mask(first_c))
        tiles.append(_tile(taken_vis, f"Taken: {first_c['id']}", "magenta=thing, cyan=extra taken"))
    for idx, c in enumerate(candidates, 1):
        notes = c.get("notes") or c.get("issues") or []
        sub = ", ".join(notes) if notes else "no warnings"
        tiles.append(_tile(_crop_cand(c), f"{idx}: {c['id']} ({c.get('way', c.get('mode', ''))})", sub))

    gap = 12
    cols = min(3, len(tiles))
    rows_im = []
    for r0 in range(0, len(tiles), cols):
        chunk = tiles[r0 : r0 + cols]
        rw = sum(t.width for t in chunk) + gap * max(0, len(chunk) - 1)
        rh = max(t.height for t in chunk)
        row_im = Image.new("RGB", (rw, rh), (16, 18, 22))
        x = 0
        for t in chunk:
            row_im.paste(t, (x, 0))
            x += t.width + gap
        rows_im.append(row_im)

    tot_w = max(r.width for r in rows_im)
    tot_h = sum(r.height for r in rows_im) + gap * max(0, len(rows_im) - 1)
    sheet = Image.new("RGB", (tot_w, tot_h), (16, 18, 22))
    y = 0
    for r in rows_im:
        sheet.paste(r, (0, y))
        y += r.height + gap
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return str(out)

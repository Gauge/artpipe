"""Split a picture or layer into a transparent line-art layer and a line-free colour layer (`line_split`).

`split(rgba)` returns a `LineSplit`: `lines` (straight RGBA, each stroke in its own colour), `color` (RGBA with the
pixels under the strokes filled) and `facts`. Stacking `lines` over `color` with the normal blend gives back the
input's colour and alpha exactly at 8 bits (`stack`, `recomposite`).

1. Support (`find_lines`): morphological closing at the stroke scale lifts thin dark structures, so the residue is the
   line contrast. The most common core colours are the inks. A stroke is a thin structure that reaches an ink, a
   hairline, or a faint stretch connected to either (`_linked`). `lines="light"` inverts the picture first. Wide
   ink-coloured areas stay colour (`solids="color"`) or join the lines (`solids="line"`). Pixel art runs on its own
   cell grid. A caller may supply the support instead (`support=`, 0..1).
   Slivers between strokes that are only ink mixed with the colour around them count as ink (`_ink_specks`).
2. Fill: pixels under a stroke take the nearest line-free colour, so two fills meet under the middle of the stroke;
   other fills come from `layer_fill.fill_pixels`.
3. Ink: the stroke's core gives the ink colour K, and `I = a*K + (1-a)*C` gives the coverage a.
4. Storage: from the stored a and C the line colour is solved again, which makes the stack exact.

`facts["has_line_art"]` says whether the strokes found behave like drawn line art (`LIMITS`). When they do not, the
line layer is empty and the colour layer is the input, unless `force` is set.
"""

from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "artpipe.linesplit/1"
LINES = ("dark", "light")
SOLIDS = ("color", "line")
FILLS = ("auto", "nearest", "pushpull", "telea", "ns")
STRONG = 44          # closing residue (0..255) that starts a stroke
WEAK = 10            # residue a stroke needs where its colour already matches the ink
LUMA = (0.299, 0.587, 0.114)
INK_RATIO = 0.5      # an ink is at most this bright against the colour around it; shading bands are brighter
INK_TOL = 36         # largest channel difference between a stroke's core and its ink colour
SPECK_INK, SPECK_OFF = 0.15, 40      # a sliver between strokes with this much ink, this close to the mix, is ink
# has_line_art: most colour edges carry a stroke, and the strokes reuse exact inks (tight spread or high focus).
LIMITS = {"edge_share": 0.6, "ink_spread": 8.0, "ink_focus": 0.85, "ink_focus_min": 0.3, "coverage": 0.002}


class LineSplit:
    __slots__ = ("lines", "color", "facts", "support")

    def __init__(self, lines, color, facts, support):
        self.lines, self.color, self.facts, self.support = lines, color, facts, support


# -- compositing ----------------------------------------------------------------------------------
def stack(lines, color):
    """`lines` over `color`, straight RGBA uint8, normal blend, rounded to nearest."""
    import numpy as np

    la, ca = lines[..., 3:4] / 255.0, color[..., 3:4] / 255.0
    out_a = la + ca * (1 - la)
    pm = lines[..., :3] * la + color[..., :3] * ca * (1 - la)
    rgb = np.where(out_a > 0, pm / np.maximum(out_a, 1e-9), 0)
    return np.concatenate([np.rint(rgb), np.rint(out_a * 255)], -1).clip(0, 255).astype(np.uint8)


def recomposite_error(lines, color, source):
    """Largest and mean 8-bit error of the stack where the source is visible, and the largest alpha error."""
    import numpy as np

    got = stack(lines, color).astype(int)
    src = source.astype(int)
    seen = source[..., 3] > 0
    diff = np.abs(got[..., :3] - src[..., :3]).max(-1)[seen]
    return {"max": int(diff.max(initial=0)), "mean": round(float(diff.mean()) if diff.size else 0.0, 4),
            "alpha_max": int(np.abs(got[..., 3] - src[..., 3]).max(initial=0))}


# -- support --------------------------------------------------------------------------------------
def _disk(width):
    import cv2

    k = int(width) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _residue(rgb, width):
    """Line contrast: how much closing at `width` lifts each pixel (largest channel), where it lifts luminance too."""
    import cv2
    import numpy as np

    pad = width + 2
    img = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    lum = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kernel = _disk(width)
    per = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel).astype(np.int16) - img
    lift = cv2.morphologyEx(lum, cv2.MORPH_CLOSE, kernel).astype(np.int16) - lum
    out = per.max(-1)
    out[lift < 0.35 * out] = 0
    return out[pad:-pad, pad:-pad].astype(np.float32)


def _local_max(values, size):
    import cv2
    import numpy as np

    return cv2.dilate(values.astype(np.float32), np.ones((int(size) | 1,) * 2, np.uint8))


def stroke_width(support):
    """Median stroke width in pixels, from the distance transform's ridge."""
    import cv2
    import numpy as np

    if not support.any():
        return 0.0
    dist = cv2.distanceTransform(np.pad(support, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridge = support & (dist >= _local_max(dist, 3) - 1e-3)
    return float(max(1.0, 2 * np.median(dist[ridge]) - 1))


def find_inks(rgb, cores, residue, *, most=4):
    """Main ink colours: medians of the most common core colours that are much darker than what surrounds them,
    each at least 8 % of the core pixels. Rows are (colour, share of the core pixels)."""
    import cv2
    import numpy as np

    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)[cores]
    around = lum + residue[cores]

    left = rgb[cores].astype(np.float32)
    total, out = len(left), []
    while len(left) and len(out) < most:
        q = (left // 32).astype(int)
        codes, inverse, counts = np.unique(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], return_inverse=True, return_counts=True)
        ink = np.median(left[inverse.ravel() == int(counts.argmax())], axis=0)
        mine = np.abs(left - ink).max(-1) <= INK_TOL
        if mine.sum() < 0.08 * total:
            break
        if float(np.median(lum[mine] / np.maximum(around[mine], 1))) <= INK_RATIO:
            out.append((ink, float(mine.sum()) / total))
        left, lum, around = left[~mine], lum[~mine], around[~mine]
    out.sort(key=lambda row: -row[1])
    if not out or out[0][1] >= 0.7:      # one ink dominates: other thin dark shapes are shading, not strokes
        return out[:1]
    main = cv2.dilate((_near_ink(rgb, out[:1]) & (residue >= WEAK)).astype(np.uint8), _disk(7)) > 0
    keep = out[:1]
    for ink, share in out[1:]:           # a band that runs along the main ink is that shape's shading
        mine = cores & _near_ink(rgb, [(ink, share)])
        if mine.any() and main[mine].mean() < 0.5 and concentration(rgb[mine]) >= 0.8:
            keep.append((ink, share))
    return keep


def _near_ink(rgb, inks, tol=INK_TOL):
    import numpy as np

    near = np.zeros(rgb.shape[:2], bool)
    for ink, _ in inks:
        near |= np.abs(rgb.astype(np.float32) - ink).max(-1) <= tol
    return near


def concentration(colours, *, reach=8, common=0.05):
    """Share of the core colours that sit in a tight, common group (within `reach` levels of `common` of all cores).
    Drawn strokes reuse a few exact inks; dark texture and shading spread over many colours."""
    import numpy as np
    from scipy import ndimage

    if not len(colours):
        return 0.0
    q = np.minimum(colours.astype(int) // 4, 63)
    grid = np.zeros((64, 64, 64), np.float32)
    np.add.at(grid, (q[:, 0], q[:, 1], q[:, 2]), 1)
    near = ndimage.uniform_filter(grid, 2 * (reach // 4) + 1, mode="constant") * (2 * (reach // 4) + 1) ** 3
    return float((near[q[:, 0], q[:, 1], q[:, 2]] >= common * len(colours)).mean())


def _solid_ink(near, width):
    """(large, small) ink-coloured areas wider than a stroke. Small ones are junctions, pupils and dots."""
    import cv2
    import numpy as np
    from scipy import ndimage

    wide = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, _disk(width))
    labels, n = ndimage.label(wide)
    if not n:
        return wide > 0, wide > 0
    big = np.bincount(labels.ravel(), minlength=n + 1) >= (3 * width) ** 2
    big[0] = False
    return big[labels], (labels > 0) & ~big[labels]


def _linked(seed, thin, share=0.12):
    """Faint stretches of a thin stroke: thin pixels in one connected piece with seeds that make up `share` of it.
    A hairline that falls between pixels loses contrast there and would otherwise come out dashed."""
    import numpy as np
    from scipy import ndimage

    labels, n = ndimage.label(seed | thin, np.ones((3, 3)))
    if not n:
        return seed
    size = np.bincount(labels.ravel(), minlength=n + 1)
    held = np.bincount(labels[seed], minlength=n + 1) >= share * size
    held[0] = False
    return thin & held[labels]


def find_lines(rgb, *, max_width=None, strong=STRONG, weak=WEAK):
    """Dark lines on an opaque RGB picture: dict of support, residue, solid, inks, max_width and agreement.

    Strokes with strong contrast name the ink colours. A stroke is then anything thin whose core reaches an ink
    colour, however weak its contrast (black on navy), or a hairline too thin to reach it. `agreement` is the share
    of strong thin dark structures that pass this test."""
    import cv2
    import numpy as np

    h, w = rgb.shape[:2]
    probe = int(np.clip(round(0.03 * min(h, w)), 5, 41)) if max_width is None else int(max_width)
    residue = _residue(rgb, probe + 2)
    peak = _local_max(residue, 5)
    top = (residue >= strong) & (residue >= 0.95 * peak)
    inks = find_inks(rgb, top, residue)
    near = _near_ink(rgb, inks)
    reach = [np.abs(rgb[top & near].astype(np.float32) - ink).max(-1) for ink, _ in inks]
    spread = float(np.median(np.min(reach, axis=0))) if reach and len(reach[0]) else 99.0
    # Count off-ink cores only once. Focus is the share both near an ink and concentrated there.
    focus = concentration(rgb[top & near]) * float((top & near).sum()) / max(1, int(top.sum()))
    firm = _near_ink(rgb, inks, float(np.clip(4 * spread + 12, 12, INK_TOL)))
    width = stroke_width(near & (residue >= weak))
    if max_width is None:
        max_width = int(np.clip(np.ceil(2.5 * width + 1), 3, 2 * probe)) if width else probe
    solid, blobs = _solid_ink(firm, int(max_width) + 2)
    if int(max_width) != probe:
        residue = np.maximum(_residue(rgb, int(max_width) + 2), residue * (near & ~solid))
        peak = _local_max(residue, 5)
        top = (residue >= strong) & (residue >= 0.95 * peak)
    band = (residue >= np.maximum(weak, 0.3 * peak)) & ~solid
    thick = cv2.distanceTransform(np.pad(band, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    hair = top & (_local_max(thick, 5) <= 1.2)
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ink_lum = np.min([ink @ LUMA for ink, _ in inks]) if inks else 0.0
    full = residue >= 0.7 * np.maximum(lum + residue - ink_lum, 1)      # nearly solid ink against its surroundings
    seed = (near & band & full) | (hair & ~solid) | (near & blobs)
    firm_pixels = (residue >= strong) | ((residue >= 2 * weak) & (lum <= ink_lum + 45))     # or as dark as the ink
    seed |= _linked(seed, band & firm_pixels & (_local_max(thick, 3) <= max(2.1, 0.5 * width + 1)))
    reach = cv2.dilate(seed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    seed_peak = _local_max(residue * seed, 5)
    support = seed | (reach & ~solid & (residue >= np.maximum(weak, 0.08 * seed_peak)))
    agreement = float((top & seed).sum()) / max(1, int((top & ~solid).sum()))
    return {"support": support, "residue": residue, "solid": solid, "inks": inks, "max_width": int(max_width),
            "agreement": agreement, "spread": spread,
            "focus": focus}


# -- colour under the lines, ink and coverage -----------------------------------------------------
def _nearest(rgb, known, hole):
    """Nearest line-free colour, taken from a masked 3x3 mean so one noisy pixel does not streak."""
    import cv2
    import numpy as np

    weight = known.astype(np.float32)
    total = cv2.blur(weight, (3, 3))
    mean = cv2.blur(rgb.astype(np.float32) * weight[..., None], (3, 3)) / np.maximum(total, 1e-6)[..., None]
    close = np.abs(mean - rgb).max(-1, keepdims=True) <= 24        # never average across a colour edge
    calm = np.where(close, np.rint(mean), rgb).astype(np.uint8)
    out = rgb.copy()
    iy, ix = nearest_index(known)
    out[hole] = calm[iy[hole], ix[hole]]
    return out


def nearest_index(known):
    """(rows, columns) of the nearest True pixel, for every pixel."""
    import cv2
    import numpy as np

    _, labels = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(known)
    table = np.zeros(int(labels.max()) + 1, np.int64)
    table[labels[ys, xs]] = np.arange(len(ys))
    return ys[table[labels]], xs[table[labels]]


def _clear(support, visible):
    """Visible pixels at least one pixel away from every stroke."""
    import cv2
    import numpy as np

    return visible & ~support & (cv2.dilate(support.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)


def _ink_specks(rgb, support, visible, residue):
    """Slivers between strokes that are only ink mixed with the colour around them: they belong to the strokes. As
    colour they would show as dark specks and the fill would spread them. A sliver in a colour of its own stays."""
    import numpy as np
    from scipy import ndimage

    clear = _clear(support, visible)
    free = visible & ~support
    labels, n = ndimage.label(free)
    if not n or not clear.any() or not support.any():
        return np.zeros_like(support)
    inside = np.zeros(n + 1, bool)
    inside[np.unique(labels[clear])] = True
    inside[0] = True
    pocket = free & ~inside[labels]
    ink, _ = _ink(rgb, support, residue, stroke_width(support))
    iy, ix = nearest_index(clear)
    src, base = rgb.astype(np.float32), rgb[iy, ix].astype(np.float32)
    ray = ink - base
    a = ((src - base) * ray).sum(-1) / np.maximum((ray ** 2).sum(-1), 1.0)
    off = np.abs(src - base - a[..., None] * ray).max(-1)
    return pocket & (a >= SPECK_INK) & (off <= SPECK_OFF)


def _known(support, visible):
    """Line-free pixels to fill from: one pixel clear of the strokes, except in areas too small to have any."""
    import numpy as np
    from scipy import ndimage

    free = visible & ~support
    clear = _clear(support, visible)
    labels, n = ndimage.label(free)
    if n:
        has = np.zeros(n + 1, bool)
        has[np.unique(labels[clear])] = True
        has[0] = True
        clear |= free & ~has[labels]
    return clear


def _ink(rgb, support, residue, width):
    """Ink colour per support pixel: the colour of the nearest core pixel of the stroke."""
    import numpy as np

    size = int(2 * max(1, round(width)) + 3)
    core = support & (residue >= 0.92 * _local_max(residue * support, size))
    if not core.any():
        return rgb.astype(np.float32), core
    iy, ix = nearest_index(core)
    return rgb[iy, ix].astype(np.float32), core


def _solve(rgb, alpha, color):
    """Stored (alpha uint8, line rgb uint8) so that the stack over opaque `color` returns `rgb` exactly."""
    import numpy as np

    src, base = rgb.astype(np.float64), color.astype(np.float64)
    up = np.where(src > base, (src - base) / np.maximum(255 - base, 1e-9), 0)
    down = np.where(src < base, (base - src) / np.maximum(base, 1e-9), 0)
    need = np.maximum(up, down).max(-1)
    a8 = np.ceil(np.maximum(np.clip(alpha, 0, 1), need) * 255 - 1e-9).clip(0, 255)
    a = np.maximum(a8, 1)[..., None] / 255
    line = np.rint((src - (1 - a) * base) / a).clip(0, 255)
    line[a8 == 0] = 0
    return a8.astype(np.uint8), line.astype(np.uint8)


def _separate(rgb, visible, support, residue, solid, *, fill, solids):
    """Opaque separation: (line rgb, line alpha 0..255, colour rgb, core mask, fill method)."""
    import cv2
    import numpy as np
    import layer_fill

    width = stroke_width(support)
    ring = visible & ~support & ~solid & (cv2.dilate(support.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    hole = support | ring | (solid if solids == "line" else False)
    known = _known(hole if solids == "line" else support, visible)
    if not known.any():
        known = visible & ~support
    if not hole.any() or not known.any():
        filled, method = rgb.copy(), "none"
    elif fill == "auto":
        filled, method = _nearest(rgb, known, hole), "nearest"
    else:
        filled, method = layer_fill.fill_pixels(rgb, known, hole, fill)
    ink, core = _ink(rgb, support, residue, width)
    src, base = rgb.astype(np.float32), filled.astype(np.float32)
    ray = ink - base
    a = ((src - base) * ray).sum(-1) / np.maximum((ray ** 2).sum(-1), 1.0)
    off = np.abs(src - base - np.clip(a, 0, 1)[..., None] * ray).max(-1)
    alpha = np.where(support, np.clip(a, 0, 1), 0)
    alpha[core] = 1.0
    alpha[support & (a > 0.96)] = 1.0
    halo = ring & (a > 0.02) & (off < 12)            # the faint outer edge of an anti-aliased stroke
    alpha[halo] = np.clip(a[halo], 0, 1)
    if solids == "line":
        alpha[solid] = 1.0
    color = filled.copy()
    rest = ~(support | halo | (solid if solids == "line" else False))
    color[rest] = rgb[rest]
    a8, line = _solve(rgb, alpha, color)
    return line, a8, color, core, method


# -- facts ----------------------------------------------------------------------------------------
def _facts(visible, alpha, color, found, core, width):
    import cv2
    import numpy as np

    support, residue = found["support"], found["residue"]
    area = int(visible.sum()) or 1
    lab = cv2.cvtColor(color.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    edge = np.zeros(support.shape, np.float32)
    edge[:, 1:-1] = np.linalg.norm(lab[:, 2:] - lab[:, :-2], axis=-1)
    edge[1:-1] = np.maximum(edge[1:-1], np.linalg.norm(lab[2:] - lab[:-2], axis=-1))
    edge *= visible
    ridge = (edge >= 14) & (edge >= _local_max(edge, 3) - 1e-3)
    under = cv2.dilate(support.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    length = float(support.sum()) / max(width, 1.0)
    bare = int((ridge & ~under).sum())
    return {"coverage": round(float(alpha.sum()) / 255 / area, 5), "stroke_width": round(width, 2),
            "stroke_length": int(length), "stroke_reach": round(length / area ** 0.5, 2), "edge_share": round(length / max(length + bare, 1.0), 4),
            "ink_agreement": round(found["agreement"], 4), "ink_spread": round(found["spread"], 2),
            "ink_focus": round(found["focus"], 4),
            "contrast": round(float(np.median(residue[core])) if core.any() else 0.0, 1),
            "inks": [{"color": "#%02x%02x%02x" % tuple(int(v) for v in ink), "share": round(share, 3)}
                     for ink, share in found["inks"]]}


def judge(facts):
    """(has_line_art, reasons against it) from measured facts."""
    reasons = [f"{key} {facts[key]} below {LIMITS[key]}" for key in ("edge_share", "coverage") if facts[key] < LIMITS[key]]
    if facts["ink_spread"] > LIMITS["ink_spread"] and facts["ink_focus"] < LIMITS["ink_focus"]:
        reasons.append(f"ink_spread {facts['ink_spread']} above {LIMITS['ink_spread']} and ink_focus "
                       f"{facts['ink_focus']} below {LIMITS['ink_focus']}")
    if facts["ink_focus"] < LIMITS["ink_focus_min"]:
        reasons.append(f"ink_focus {facts['ink_focus']} below {LIMITS['ink_focus_min']}")
    return not reasons, reasons


# -- entry ----------------------------------------------------------------------------------------
def _grid(rgba):
    """Whole-number pixel-art cell and offset, or None."""
    import transform_grid

    found = transform_grid.detect_grid(rgba)
    cell = found["cell_w"]
    if not found["detected"] or found["cell_h"] != cell or cell != int(cell) or not 2 <= cell <= 32:
        return None
    k, ox, oy = int(cell), int(found["offset_x"]) % int(cell), int(found["offset_y"]) % int(cell)
    h, w = rgba.shape[:2]
    if ox or oy or h % k or w % k:
        return None
    small = rgba[k // 2::k, k // 2::k]
    import numpy as np
    big = np.repeat(np.repeat(small, k, 0), k, 1)
    return (k, small) if np.array_equal(big, rgba) else None


def split(rgba, *, lines="dark", max_width=None, support=None, solids="color", fill="auto", force=False):
    """Split straight RGBA uint8 into `LineSplit(lines, color, facts, support)`."""
    import numpy as np

    if lines not in LINES or solids not in SOLIDS or fill not in FILLS:
        raise ValueError(f"lines must be one of {LINES}, solids one of {SOLIDS}, fill one of {FILLS}")
    rgba = np.asarray(rgba, np.uint8)
    cell = _grid(rgba) if support is None else None
    if cell:
        k, small = cell
        width = None if max_width is None else max(1, round(max_width / k))
        part = split(small, lines=lines, max_width=width, solids=solids, fill=fill, force=force)
        up = lambda a: np.repeat(np.repeat(a, k, 0), k, 1)  # noqa: E731
        facts = {**part.facts, "cell": k, "size": [rgba.shape[1], rgba.shape[0]], "line_pixels": part.facts["line_pixels"] * k * k, "stroke_width": part.facts["stroke_width"] * k,
                 "max_width": part.facts["max_width"] * k, "stroke_length": part.facts["stroke_length"] * k}
        return LineSplit(up(part.lines), up(part.color), facts, up(part.support))
    visible = rgba[..., 3] > 0
    work = rgba[..., :3].copy()
    if lines == "light":
        work = 255 - work
    work[~visible] = 255          # outside a layer counts as the light side of its outline
    if support is None:
        found = find_lines(work, max_width=max_width)
    else:
        given = np.asarray(support, np.float32)
        if given.shape != visible.shape:
            raise ValueError("support must have the picture's size")
        found = find_lines(work, max_width=max_width)
        found.update(support=given >= 0.5, solid=np.zeros(visible.shape, bool),
                     residue=np.maximum(found["residue"], given))
    mask, solid, residue = found["support"], found["solid"], found["residue"]
    mask &= visible
    solid &= visible
    if support is None:
        mask |= _ink_specks(work, mask | solid, visible, residue) & ~solid
    line, a8, color, core, method = _separate(work, visible, mask, residue, solid, fill=fill, solids=solids)
    if lines == "light":
        line, color = 255 - line, 255 - color
    out_line = np.dstack([line, a8])
    out_color = np.dstack([color, rgba[..., 3]])
    _soft_alpha(rgba, mask, out_line, out_color)
    width = stroke_width(mask)
    facts = {"schema": SCHEMA, "size": [rgba.shape[1], rgba.shape[0]], "lines": lines, "max_width": found["max_width"],
             **_facts(visible, a8, out_color[..., :3], found, core, width), "fill": method}
    if lines == "light":
        for row in facts["inks"]:
            row["color"] = "#%06x" % (0xFFFFFF - int(row["color"][1:], 16))
    facts["has_line_art"], facts["reasons"] = judge(facts)
    facts["split"] = bool(facts["has_line_art"] or force)
    if not facts["split"]:
        out_line, out_color = np.zeros_like(rgba), rgba.copy()
    out_line[out_line[..., 3] == 0] = 0
    facts["line_pixels"] = int(np.count_nonzero(out_line[..., 3]))
    facts["recomposite"] = recomposite_error(out_line, out_color, rgba)
    return LineSplit(out_line, out_color, facts, mask)


def _soft_alpha(rgba, mask, line, color):
    """Source transparency: a stroke owns the soft edge it draws, and the colour's edge hides under the stroke."""
    import cv2
    import numpy as np

    soft = (rgba[..., 3] < 255) & (rgba[..., 3] > 0)
    own = soft & mask
    line[own, :3], line[own, 3], color[own, 3] = rgba[own, :3], rgba[own, 3], 0
    faint = soft & ~mask
    line[faint] = 0
    color[faint] = rgba[faint]
    line[rgba[..., 3] == 0] = 0
    inner = cv2.blur(color[..., 3], (3, 3))
    free = (line[..., 3] == 255) & (color[..., 3] > 0)
    color[free, 3] = np.minimum(color[free, 3], inner[free])


def preview(source, result):
    """Sheet: input, lines on grey, colour layer."""
    import numpy as np

    def flat(rgba, back):
        a = rgba[..., 3:4] / 255.0
        return np.rint(rgba[..., :3] * a + back * (1 - a)).astype(np.uint8)
    return np.concatenate([flat(source, 255), flat(result.lines, 200), flat(result.color, 255)], axis=1)


def run_step(step, dest, resolve):
    """File wrapper used by the `line_split` capability."""
    import numpy as np
    from PIL import Image
    import layer_steps

    dest = Path(dest)
    source = layer_steps.load_source(resolve(step["input"]))
    support = None
    if step.get("support"):
        with Image.open(resolve(step["support"])) as im:
            support = np.asarray(im.convert("L"), np.float32) / 255.0
    got = split(source, lines=step.get("lines", "dark"), max_width=step.get("max_width"), support=support,
                solids=step.get("solids", "color"), fill=step.get("fill", "auto"), force=step.get("force", False))
    Image.fromarray(got.lines).save(dest / "lines.png")
    Image.fromarray(got.color).save(dest / "color.png")
    Image.fromarray(preview(source, got)).save(dest / "preview.png")
    (dest / "lines.json").write_text(json.dumps(got.facts, indent=1) + "\n", encoding="utf-8")
    return dest / "lines.png"

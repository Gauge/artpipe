"""Pixel measurements for reference intake (`./art brief`).

Everything here works on numpy arrays and needs no model weights: CIE Lab colour, CIEDE2000,
foreground and figure splitting of multi-view sheets, text and logo components, cut-off parts,
colour cast, sharpness and Lab swatches. Model-backed steps (pose points, SAM 3 masks) live in
refbrief_steps and pass their results in here.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- colour


from checks.colour import delta_e, hex_of, lab_to_srgb, srgb_to_lab
from checks.figure import figure_box, sample


def swatches(rgb, mask, k: int = 4, min_share: float = 0.08, max_samples: int = 20000, seed: int = 0) -> list[dict]:
    """Lab colour clusters inside `mask`, largest share first.

    Each swatch: lab [L, a, b], hex, share of the masked pixels, and the L* spread inside the
    cluster. Clusters under `min_share` are dropped (anti-aliasing and line pixels)."""
    rgb = np.asarray(rgb)[..., :3]
    sel = np.asarray(mask, bool)
    pix = rgb[sel]
    if len(pix) == 0:
        return []
    rng = np.random.default_rng(seed)
    if len(pix) > max_samples:
        pix = pix[rng.choice(len(pix), max_samples, replace=False)]
    lab = srgb_to_lab(pix)
    k = max(1, min(k, len(lab)))
    # k-means++ seeding, then Lloyd iterations; deterministic for a given seed.
    centres = [lab[rng.integers(len(lab))]]
    for _ in range(1, k):
        d = np.min(((lab[:, None] - np.array(centres)[None]) ** 2).sum(-1), 1)
        if d.sum() <= 0:
            break
        centres.append(lab[rng.choice(len(lab), p=d / d.sum())])
    centres = np.array(centres)
    for _ in range(30):
        lbl = ((lab[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
        new = np.array([lab[lbl == i].mean(0) if (lbl == i).any() else centres[i] for i in range(len(centres))])
        if np.allclose(new, centres, atol=1e-3):
            break
        centres = new
    out = []
    for i in range(len(centres)):
        members = lab[lbl == i]
        share = len(members) / len(lab)
        if share < min_share:
            continue
        med = np.median(members, 0)
        out.append({"lab": [round(float(v), 1) for v in med], "hex": hex_of(lab_to_srgb(med)),
                    "share": round(share, 3), "l_spread": round(float(np.percentile(members[:, 0], 90)
                                                                       - np.percentile(members[:, 0], 10)), 1)})
    return sorted(out, key=lambda s: -s["share"])


def base_colour(sw: list[dict]):
    """The dominant swatch (largest share), or None."""
    return sw[0] if sw else None


# ---------------------------------------------------------------- foreground and splitting


def foreground(rgba, _mat=True):
    """(mask, background) for an RGBA array: alpha when present, else border flood fill.

    background is "transparent", an [r, g, b] flat colour, or None when the border is not flat
    (a photo or painted backdrop that needs a matting model). A flat sheet inside a margin of another
    colour (a scanned print on its paper, a mat) is background too: when the whole ring just inside the
    first fill's bounding box is foreground, the fill runs again from that ring."""
    from checks import figure as fig

    return fig.foreground(rgba, inner_sheet=bool(_mat), fill_holes=False, fallback=False)


def labels(mask, join_px: int):
    """(label image, stats) of the foreground after joining gaps up to `join_px`.

    Labels are assigned to foreground pixels only; the joining dilation never adds pixels."""
    import cv2

    fg = np.asarray(mask, bool)
    m = fg.astype(np.uint8)
    if join_px > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * join_px + 1, 2 * join_px + 1)))
    n, lab = cv2.connectedComponents(m, connectivity=8)
    lab[~fg] = 0
    return lab, n


def _areas(lab, n: int, mask=None):
    """Pixels per label, counted row by row: bincount alone would copy the label image to 64 bits."""
    out = np.zeros(n, np.int64)
    for y in range(0, len(lab), 256):
        band = lab[y : y + 256]
        out += np.bincount((band if mask is None else band[mask[y : y + 256]]).ravel(), minlength=n)
    return out


class Part(dict):
    """One part of a sheet: `ids`, `box`, `area`. Its full-size `mask` is drawn from the shared label image
    on each request, so a sheet of many parts holds one label image and not a mask per part."""

    def __init__(self, lab, label: int, box, area: int, **extra):
        super().__init__(ids=[label], box=box, area=area, **extra)
        self.lab = lab

    def crop(self):
        """The mask inside the part's own box."""
        x0, y0, x1, y1 = self["box"]
        return self.lab[y0:y1, x0:x1] == self["ids"][0]

    def __missing__(self, key):
        if key != "mask":
            raise KeyError(key)
        x0, y0, x1, y1 = self["box"]
        full = np.zeros(self.lab.shape, bool)
        full[y0:y1, x0:x1] = self.crop()
        return full


def _valley_cut(sel, min_part_h: float, depth: float):
    """Column inside `sel` (a part's own mask, cropped to its box) where the foreground nearly
    vanishes between two tall halves, or None."""
    h, w = sel.shape
    cols = np.count_nonzero(sel, axis=0)
    # Height of everything left of, and right of, each column.
    top = np.where(cols > 0, sel.argmax(0), h)
    bottom = np.where(cols > 0, h - 1 - sel[::-1].argmax(0), -1)
    left = np.maximum.accumulate(bottom) - np.minimum.accumulate(top) + 1
    right = (np.maximum.accumulate(bottom[::-1]) - np.minimum.accumulate(top[::-1]) + 1)[::-1]
    best = None
    for c in range(max(1, int(0.15 * w)), min(w - 1, int(0.85 * w))):
        if cols[c] > depth * h or (best is not None and cols[c] >= cols[best]):
            continue
        if left[c - 1] >= min_part_h and right[c + 1] >= min_part_h:
            best = c
    return best


def split_figures(mask, *, join: float = 0.006, min_height: float = 0.45, valley: float = 0.04,
                  repair: bool = True) -> dict:
    """Split a sheet's foreground into figures and other parts (text, logos, callouts).

    A part is a figure when its height is at least `min_height` of the tallest part. Each figure
    keeps its own pixels (`mask`), because neighbouring views' boxes often overlap (an outstretched
    arm). With `repair`, a figure part that holds two tall figures joined by a thin bridge
    (touching hands, a hair tip) is cut at the column where the foreground is thinnest (under
    `valley` of the height). Figures are returned left to right."""
    from scipy.ndimage import find_objects

    fg = np.asarray(mask, bool)
    h, w = fg.shape
    lab, n = labels(fg, max(1, int(round(join * max(h, w)))))
    areas = _areas(lab, n)
    parts = [Part(lab, i, [s[1].start, s[0].start, s[1].stop, s[0].stop], int(areas[i]))
             for i, s in enumerate(find_objects(lab, n - 1) if n > 1 else [], 1) if s is not None]
    if not parts:
        return {"figures": [], "others": []}
    tallest = max(p["box"][3] - p["box"][1] for p in parts)
    figures, others = [], []
    for p in parts:
        (figures if p["box"][3] - p["box"][1] >= min_height * tallest else others).append(p)
    if repair:
        queue, figures = figures, []
        while queue:
            p = queue.pop()
            x0, y0, x1, y1 = p["box"]
            sel = p.crop()
            cut = _valley_cut(sel, min_height * tallest, valley)
            if cut is None:
                figures.append(p)
                continue
            for start, half in ((x0, sel[:, :cut]), (x0 + cut + 1, sel[:, cut + 1:])):
                a, b, c, d = bbox(half)
                queue.append(Part(lab, p["ids"][0], [start + a, y0 + b, start + c, y0 + d], int(half.sum()), cut=x0 + cut))
    figures.sort(key=lambda p: p["box"][0])
    return {"figures": figures, "others": sorted(others, key=lambda p: (p["box"][1], p["box"][0]))}


def box_masks(mask, boxes):
    """Per-view masks for a box-only split: the foreground inside each box."""
    fg = np.asarray(mask, bool)
    out = []
    for x0, y0, x1, y1 in boxes:
        m = np.zeros_like(fg)
        m[y0:y1, x0:x1] = fg[y0:y1, x0:x1]
        out.append(m)
    return out


def split_checks(mask, views: list, people: list | None = None, *, join: float = 0.006,
                 max_height_spread: float = 0.12, max_aspect: float = 1.0, min_kept: float = 0.9,
                 min_cut_share: float = 0.03) -> list[dict]:
    """Problems with a proposed split, measured on the sheet's pixels. Empty list = the split holds.

    `views` are per-view boolean masks from any splitter (see `box_masks` for boxes), or its `Part`s. Checks:
    - people: a pose detector's person count per view must be exactly 1 (when given).
    - height_spread: views on one sheet share a scale, so figure heights agree.
    - aspect: a whole standing figure is not wider than tall (two joined figures are).
    - cut: a view must not cut a connected part: at least `min_kept` of each part it holds must
      be inside it, unless that part is under `min_cut_share` of the view."""
    fg = np.asarray(mask, bool)
    h, w = fg.shape
    if not views:
        return [{"check": "figures", "detail": "no figure found"}]
    lab, n = labels(fg, max(1, int(round(join * max(h, w)))))
    area = _areas(lab, n)
    problems = []
    boxes = [v["box"] if isinstance(v, Part) else bbox(v) or [0, 0, 1, 1] for v in views]
    heights = [b[3] - b[1] for b in boxes]
    if len(views) > 1 and (max(heights) - min(heights)) / max(heights) > max_height_spread:
        problems.append({"check": "height_spread", "value": round((max(heights) - min(heights)) / max(heights), 3),
                         "limit": max_height_spread, "detail": "figure heights differ more than one sheet scale allows"})
    for i, (view, (x0, y0, x1, y1)) in enumerate(zip(views, boxes)):
        view = np.asarray(view["mask"] if isinstance(view, Part) else view, bool)
        aspect = (x1 - x0) / max(1, y1 - y0)
        # A cropped close-up is not a standing figure; the aspect rule only holds for whole figures.
        if aspect > max_aspect and not cut_off(view):
            problems.append({"check": "aspect", "figure": i, "value": round(aspect, 3), "limit": max_aspect,
                             "detail": "wider than tall: probably two figures"})
        inside = _areas(lab, n, view)
        total_in = max(1, int(inside[1:].sum()))
        for j in np.nonzero(inside[1:])[0] + 1:
            kept = inside[j] / max(1, area[j])
            if inside[j] / total_in >= min_cut_share and kept < min_kept:
                problems.append({"check": "cut", "figure": i, "value": round(float(kept), 3), "limit": min_kept,
                                 "detail": "the view cuts a connected part: %.0f%% of it falls outside" % (100 * (1 - kept))})
                break
        if people is not None and i < len(people) and people[i] != 1:
            problems.append({"check": "people", "figure": i, "value": people[i], "limit": 1,
                             "detail": "pose detector found %d people" % people[i]})
    return problems


def text_like(mask, box, *, join: float = 0.35) -> dict:
    """Glyph statistics for a non-figure part: small blobs of similar height in rows read as text."""
    import cv2

    x0, y0, x1, y1 = box
    sub = np.asarray(np.asarray(mask)[y0:y1, x0:x1], np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    hs = stats[1:, cv2.CC_STAT_HEIGHT] if n > 1 else np.array([])
    big = hs[hs >= 3]
    glyphs = int(len(big))
    if glyphs == 0:
        return {"glyphs": 0, "text": False}
    med = float(np.median(big))
    similar = float(np.mean(np.abs(big - med) <= join * med + 1))
    wide = (x1 - x0) / max(1, y1 - y0)
    return {"glyphs": glyphs, "glyph_height": med, "similar": round(similar, 2), "aspect": round(wide, 2),
            "text": bool(glyphs >= 3 and similar >= 0.6 and wide >= 1.5)}


# ---------------------------------------------------------------- flags


def cut_off(mask, *, margin: int = 1) -> list[str]:
    """Image edges the figure touches (top, bottom, left, right): parts beyond them are cut off."""
    m = np.asarray(mask, bool)
    out = []
    for name, line in (("top", m[:margin]), ("bottom", m[-margin:]), ("left", m[:, :margin]), ("right", m[:, -margin:])):
        if line.any() and float(line.mean()) > 0.002:
            out.append(name)
    return out


def colour_cast(rgb, mask, *, max_chroma: float = 14.0, min_l: float = 55.0, min_pixels: int = 200,
                steps: int = 3, light_pct: float = 90.0) -> dict:
    """Median a*, b* of the near-neutral lightest pixels inside the figure (top 10% by L*).

    A neutral (white or grey) surface should sit at a*=b*=0; a cast shifts all of them the same
    way. The selection window (chroma under `max_chroma` around the estimate) is re-centred
    `steps` times so a strong cast does not push the whites out of it. Returns {cast: [a, b],
    magnitude, pixels} or {cast: None} without enough neutral pixels."""
    rgb = np.asarray(rgb)[..., :3]
    pix = rgb[np.asarray(mask, bool)]
    if len(pix) == 0:
        return {"cast": None, "pixels": 0}
    lab = srgb_to_lab(sample(pix))
    each = len(pix) / len(lab)   # a very large figure is measured on an even spread of its pixels
    # Whites and highlights are the lightest pixels; pale skin is a little darker and chromatic.
    lab = lab[lab[:, 0] >= max(min_l, float(np.percentile(lab[:, 0], light_pct)))]
    centre = np.zeros(2)
    if int((np.hypot(lab[:, 1], lab[:, 2]) <= max_chroma).sum()) < min_pixels and len(lab) >= min_pixels:
        centre = np.median(lab[:, 1:], 0)   # a strong cast moved every light pixel out of the neutral window
    sel = None
    for _ in range(max(1, steps)):
        sel = np.hypot(lab[:, 1] - centre[0], lab[:, 2] - centre[1]) <= max_chroma
        if int(sel.sum()) < min_pixels:
            return {"cast": None, "pixels": round(int(sel.sum()) * each)}
        new = np.median(lab[sel, 1:], 0)
        if np.allclose(new, centre, atol=0.05):
            break
        centre = new
    return {"cast": [round(float(centre[0]), 2), round(float(centre[1]), 2)],
            "magnitude": round(float(np.hypot(*centre)), 2), "pixels": round(int(sel.sum()) * each)}


def correct_cast(rgb, mask, cast_ab) -> np.ndarray:
    """Shift a*, b* of every pixel by -cast (a white-balance correction in Lab)."""
    rgb = np.asarray(rgb)
    lab = srgb_to_lab(rgb[..., :3])
    lab[..., 1] -= cast_ab[0]
    lab[..., 2] -= cast_ab[1]
    out = rgb.copy()
    out[..., :3] = lab_to_srgb(lab)
    return out


def sharpness(rgb, mask=None) -> dict:
    """Detail that survives a 2x down-and-up round trip, relative to the edge strength.

    Sharp line art loses a lot in the round trip (ratio near 0.3-0.6); a blurred or naively
    enlarged image loses little (ratio near 0). Measured on the strongest 10% of edges in the
    region so flat colour areas do not dilute it."""
    import cv2

    g = cv2.cvtColor(np.ascontiguousarray(np.asarray(rgb)[..., :3]), cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    if min(h, w) < 16:
        return {"ratio": None}
    # Each full-size float map is reused in place: this runs on whole pictures.
    grad = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    np.hypot(grad, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3), out=grad)
    small = cv2.resize(g, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    lost = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    np.abs(np.subtract(g, lost, out=lost), out=lost)
    del g, small
    sel = np.ones((h, w), bool) if mask is None else np.asarray(mask, bool)
    if sel.sum() < 64:
        return {"ratio": None}
    cut = np.percentile(grad[sel], 90, overwrite_input=True)
    edges = sel & (grad >= max(cut, 1e-3))
    if edges.sum() < 16:
        return {"ratio": None}
    return {"ratio": round(float(lost[edges].mean() / (grad[edges].mean() / 4 + 1e-6)), 3)}


def row_widths(mask, rows: dict, exclude=None) -> dict:
    """Silhouette width at named rows (pixels), optionally without `exclude` pixels (hair)."""
    m = np.asarray(mask, bool)
    if exclude is not None:
        m = m & ~np.asarray(exclude, bool)
    out = {}
    for name, y in rows.items():
        y = int(round(y))
        if 0 <= y < m.shape[0]:
            xs = np.nonzero(m[y])[0]
            if len(xs):
                # The run that holds the body centre: widest run near the median column.
                runs = np.split(xs, np.nonzero(np.diff(xs) > 1)[0] + 1)
                mid = np.median(xs)
                run = min(runs, key=lambda r: 0 if r[0] <= mid <= r[-1] else min(abs(r[0] - mid), abs(r[-1] - mid)))
                out[name] = int(run[-1] - run[0] + 1)
    return out


def bbox(mask):
    box = figure_box(mask)
    return None if box is None else list(box)

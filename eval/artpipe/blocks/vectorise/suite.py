"""vectorise bench: known-answer rasterise-and-compare over the frozen vectorise corpus.

Every item runs the block, rasterises out.svg with the pinned resvg-py and compares it with the case's
truth raster through `vectorise.compare_svg` (no reviewer). Planted items take the clean SVG of the
same configuration, apply one realistic tracer failure to the SVG, and go through the same checks, so
catch rates and clean false fails describe the checks that clean items are judged by.

Corpus: data/artpipe/validation/vectorise_corpus (build_corpus.py + derive.py), 10 regimes:
icons, logos_lettering, lineart_pages, flat_characters, pixel_sprites, generated_cel_flat, and the hard
cases hard_thin_strokes, hard_tiny_text, hard_soft_hair, hard_gradients. Raw generated images (no truth)
run with truth-free checks only.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import shutil
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for p in (ROOT / "tools/artpipe", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_corpus  # noqa: E402
import vectorise  # noqa: E402

BLOCK = "vectorise"
CODE = (
    "tools/artpipe/vectorise.py",
    "tools/artpipe/planar.py",
    "tools/artpipe/recolour.py",
    "tools/artpipe/checks/colour.py",
    "eval/artpipe/blocks/vectorise/suite.py",
)
RULE = {"kind": "model", "single": 0.90, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10}
PARALLEL = True
SET = "vectorise_corpus"

# Limits. "initial" ones were set once from the first bench's clean and planted distributions
# (2026-12-18, see output/blocks/vectorise/REPORT.md) and are frozen; they change only with a new bench entry.
LIMITS = {
    "color_iou_flat": (">=", 0.95),     # spec: every colour's rasterised IoU vs truth (layered, flat regimes)
    "color_iou_line": (">=", 0.90),     # spec: ink IoU vs truth (lineart and silhouette)
    "gaps_over_1px": ("<=", 0),         # spec: no uncovered region wider than 1 px at a shared colour edge
    "color_count_drift": ("<=", 0),     # spec: SVG fill colours == requested count
    "extra_colors": ("<=", 2),          # initial, calibrated: without a count, swatches beyond max(8, own); clean max 2
    "lost_colors": ("<=", 0),           # without a count: flat colours the block promises to keep that no swatch shows
    "lost_shapes": ("<=", 0),           # truth shapes >= min_area whose colour covers < 50% in the SVG
    "lost_counters": ("<=", 0),         # enclosed counters (letter holes) the SVG filled in
    "edge_slivers": ("<=", 4),          # initial, calibrated: clean max 13 on dense cel scenes, p95 <= 4; plants 5+
    "occluded_share": ("<=", 0.002),    # initial: interior pixels whose own colour layer is hidden by another
    "node_bloat": ("<=", 2.0),          # initial, calibrated: clean max 1.64, planted x3 splits >= 2.89
    "half_covered_error": ("<=", 0.3),  # share of a pixel a colour's borders are off where the overlap does not judge; clean p95 .29
    "smoothing_node_share": ("<=", 0.9),  # nodes with smoothing 1.0 / nodes at the default tolerance (knob honoured)
    "gradient_fact": ("==", 1),         # gradient_status matches the known input (none, banded or unsupported)
}

LAYERED_REGIMES = ("icons", "logos_lettering", "flat_characters", "generated_cel_flat", "pixel_sprites")
LINE_REGIMES = ("lineart_pages", "hard_thin_strokes", "hard_tiny_text")

VARIABLES = [
    {"name": "regime", "values": ["icons", "logos_lettering", "lineart_pages", "flat_characters", "pixel_sprites",
                                  "generated_cel_flat", "hard_thin_strokes", "hard_tiny_text", "hard_soft_hair",
                                  "hard_gradients", "raw_generated"],
     "why": "each input family breaks tracing differently: icons (small rivets, AA fringes between 3+ colours), logos "
            "(letter counters), line-art pages (thin ink, paper tone), flat characters (many small regions, curved "
            "shared edges), pixel sprites (exact grid corners), generated cel/flat (dense palettes, opaque scenes), "
            "thin strokes (1-2 px lines), tiny text (8-14 px glyph counters), soft hair (partial alpha), gradients "
            "(no flat answer: must be reported) and raw generated images (no truth: colour count and gaps only)"},
    {"name": "style", "values": ["flat_vector", "cel_anime", "line_art", "toon_3d", "painterly", "semi_real",
                                 "photoreal", "pixel_art", "chibi"],
     "why": "source style sets edge sharpness, region size and palette spread; every regime spans at least 4 styles"},
    {"name": "mode", "values": ["layered", "lineart", "silhouette"],
     "why": "layered tests palette fit, stacking and shared edges; lineart tests ink extraction from paper or alpha; "
            "silhouette tests alpha or luma foreground extraction"},
    {"name": "colors", "values": ["1", "2-4", "5-8", "9-16", "as_needed"],
     "why": "more colours mean more shared edges, smaller regions and closer swatches that can merge or drift"},
    {"name": "request", "values": ["truth_count", "explicit_palette", "fewer_than_truth", "more_than_truth", "no_count"],
     "why": "the colour count must equal the request when the input has that many flat colours (fewer: merge "
            "the closest); above the input's own count it must lie between that count and the request (no colour "
            "lost, none beyond the request); an explicit palette tests caller swatches; no count is the default, where "
            "the block takes 8 to 32: no flat colour of the input may be lost, and few of them must not become many"},
    {"name": "layering", "values": ["stacked", "cutout", "n/a"],
     "why": "stacked overlaps lower fills (no seams, but order matters); cutout makes a disjoint mosaic where any "
            "boundary erosion opens a gap"},
    {"name": "curve_mode", "values": ["spline", "polygon", "pixel"],
     "why": "spline smoothing can cut corners and drop thin parts; polygon keeps corners but adds nodes; pixel must "
            "reproduce grid edges exactly"},
    {"name": "smoothing", "values": ["default", "high"],
     "why": "the default fit tolerance follows the measured stroke width; a caller's 1 px tolerance must cut nodes "
            "(smoothing_node_share) without opening gaps, adding slivers or changing the colour count, while its "
            "shape loss on thin strokes and small counters is reported as a fact, not a defect"},
    {"name": "alpha", "values": ["none", "binary", "soft"],
     "why": "opaque inputs need the background traced as a colour; binary alpha is exact; soft alpha (AA edges, "
            "hair) tests the foreground threshold and matte fringes"},
    {"name": "format", "values": ["rgba8", "rgb_opaque", "rgba16", "indexed"],
     "why": "16-bit and palette PNGs go through a different decode path; an opaque copy on a background colour tests "
            "background as a traced colour"},
    {"name": "paper", "values": ["white", "tinted", "uneven", "transparent", "n/a"],
     "why": "line art on tinted or unevenly lit paper needs the right threshold (adaptive for uneven); transparent "
            "ink uses alpha"},
    {"name": "size", "values": ["tiny_<64", "small_64-255", "medium_256-511", "large_512+"],
     "why": "tiny inputs stress 1 px features and counters; large inputs stress node counts and runtime"},
]


def _limit(name):
    op, lim = LIMITS[name]
    return {"op": op, "limit": lim}


def _check(name, value, limit_name=None):
    return {"name": name, "value": value, **_limit(limit_name or name)}


def _size_bucket(w, h):
    s = max(w, h)
    return "tiny_<64" if s < 64 else "small_64-255" if s < 256 else "medium_256-511" if s < 512 else "large_512+"


def _colors_bucket(k):
    return "1" if k <= 1 else "2-4" if k <= 4 else "5-8" if k <= 8 else "9-16"


def _uid_seed(text):
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- items

def _base_params(case):
    """Block options that reproduce the known answer for a case (mode and colour count as facts)."""
    p = case["props"]
    cat = p["category"]
    k = len(p.get("truth_palette") or []) or int(p.get("colors") or 1)
    if cat in LAYERED_REGIMES:
        params = {"mode": "layered", "colors": k}
        if cat == "pixel_sprites":
            params["curve_mode"] = "pixel"
        return params
    if cat in LINE_REGIMES:
        params = {"mode": "lineart"}
        if p.get("paper"):
            params["paper"] = p["paper"]
        if p.get("uneven") or "uneven_paper" in case["tags"]:
            params["adaptive"] = True
        return params
    if cat == "hard_soft_hair":
        return {"mode": "silhouette", "input_source": "alpha"}
    return {"mode": "layered", "colors": 6}


def _vars(case, params, *, request="truth_count", fmt="rgba8"):
    p = case["props"]
    w, h = p.get("size") or Image.open(case["image"]).size
    k = len(p.get("truth_palette") or []) or 1
    paper = "n/a"
    if params["mode"] == "lineart":
        pp = p.get("paper")
        paper = "transparent" if not pp and "transparent_ink" in case["tags"] else "uneven" if params.get("adaptive") else (
            "white" if not pp or min(pp) >= 248 else "tinted")
    return {"regime": p["category"], "style": case["style"], "mode": params["mode"],
            "colors": "as_needed" if request == "no_count" else _colors_bucket(params.get("colors") or (len(params.get("palette") or []) or k)),
            "request": request, "layering": params.get("layering", "stacked") if params["mode"] == "layered" else "n/a",
            "curve_mode": params.get("curve_mode", "spline"), "smoothing": "high" if params.get("smoothing") else "default",
            "alpha": p.get("alpha") or "binary", "format": fmt, "paper": paper, "size": _size_bucket(w, h)}


def _item(case, variant, params, *, request="truth_count", fmt="rgba8", expect="pass", targets=None, plant=None, truth=True):
    return {"case": case["id"], "variant": variant, "engine": "cpu", "params": params,
            "fmt": fmt, "truth": truth, "plant": plant, "expect": expect, "targets": targets,
            "vars": _vars(case, params, request=request, fmt=fmt)}


def items(cases, ctx):
    root = Path(ctx["root"])
    if not (root / SET / "manifest.json").is_file():
        # First run on this machine: build the frozen corpus, then read it like any other set.
        build_corpus.build_vectorise_corpus(root)
        import harness   # the harness that is running this suite; `blocks` is not a package on its path
        loaded = harness.load_cases(root, sets={SET})
        ctx["cases"].update({c["id"]: c for c in loaded})
        cases = loaded + list(cases)
    vc = sorted((c for c in cases if c.get("set") == SET), key=lambda c: c["id"])
    out = []
    by_cat = {}
    for c in vc:
        by_cat.setdefault(c["props"]["category"], []).append(c)

    for cat, group in sorted(by_cat.items()):
        for i, c in enumerate(group):
            if cat == "hard_gradients":
                out.append(_item(c, "gradient_layered6", {"mode": "layered", "colors": 6}, truth=False))
                out.append(_item(c, "gradient_silhouette", {"mode": "silhouette"}, truth=False))
                continue
            base = _base_params(c)
            out.append(_item(c, "default", base))
            k = base.get("colors", 1)
            # One rotated variant per case so every option value meets several regimes and styles.
            if cat in LAYERED_REGIMES:
                rot = i % 6
                if cat == "pixel_sprites":
                    v = [("spline", dict(base, curve_mode="spline"), "truth_count", "rgba8"),
                         ("cutout_pixel", dict(base, layering="cutout"), "truth_count", "rgba8"),
                         ("indexed", base, "truth_count", "indexed"),
                         ("explicit_palette", {**{x: y for x, y in base.items() if x != "colors"},
                                               "palette": c["props"]["truth_palette"]}, "explicit_palette", "rgba8"),
                         ("polygon", dict(base, curve_mode="polygon"), "truth_count", "rgba8"),
                         ("rgb_opaque", base, "truth_count", "rgb_opaque")][rot]
                else:
                    v = [("cutout", dict(base, layering="cutout"), "truth_count", "rgba8"),
                         ("polygon", dict(base, curve_mode="polygon", corner_threshold=100), "truth_count", "rgba8"),
                         ("explicit_palette", {**{x: y for x, y in base.items() if x != "colors"},
                                               "palette": c["props"]["truth_palette"]}, "explicit_palette", "rgba8"),
                         ("rgba16", base, "truth_count", "rgba16"),
                         ("smooth_high", dict(base, smoothing=1.0), "truth_count", "rgba8"),
                         ("rgb_opaque", base, "truth_count", "rgb_opaque")][rot]
                name, params, req, fmt = v
                out.append(_item(c, name, params, request=req, fmt=fmt))
                if i % 4 == 1 and k >= 3:
                    # Colour request differs from the input's count: no shape answer, count must still match.
                    out.append(_item(c, "fewer_colors", dict(base, colors=k - 1, curve_mode="spline"),
                                     request="fewer_than_truth", truth=False))
                if i % 4 == 3 and k <= 10:
                    out.append(_item(c, "more_colors", dict(base, colors=k + 2, curve_mode="spline"),
                                     request="more_than_truth", truth=False))
                if i % 4 in (0, 2):
                    # The default: the block chooses the count. All other items name theirs.
                    out.append(_item(c, "no_count", {x: y for x, y in base.items() if x != "colors"},
                                     request="no_count", truth=False))
            elif cat in LINE_REGIMES:
                rot = i % 3
                v = [("polygon", dict(base, curve_mode="polygon")),
                     ("smooth_high", dict(base, smoothing=1.0)),
                     ("silhouette", {"mode": "silhouette", **({"input_source": "alpha"} if c["props"].get("alpha") != "none" else {})})][rot]
                out.append(_item(c, v[0], v[1]))
            elif cat == "hard_soft_hair":
                out.append(_item(c, "polygon", dict(base, curve_mode="polygon")))

    # Raw generated images (no flat truth): colour count and the block's own gap measure only.
    raw = sorted((c for c in cases if c.get("set") in ("objects", "scenes")), key=lambda c: c["id"])
    for i, c in enumerate(raw[::2]):
        params = {"mode": "layered", "colors": (6, 8, 10, 12)[i % 4], "layering": ("stacked", "cutout")[i % 2]}
        side = None if i in (0, 5) else 384  # two at full size (runtime fact), the rest at 384 px
        it = {"case": c["id"], "variant": f"raw_k{params['colors']}_{params['layering']}", "engine": "cpu", "params": params,
              "fmt": "rgba8" if side is None else f"max{side}", "truth": False, "raw": True, "plant": None, "expect": "pass", "targets": None,
              "vars": {"regime": "raw_generated", "style": c["style"], "mode": "layered", "colors": _colors_bucket(params["colors"]),
                       "request": "truth_count", "layering": params["layering"], "curve_mode": "spline", "smoothing": "default",
                       "alpha": "none", "format": "rgb_opaque", "paper": "n/a", "size": "large_512+" if side is None else "medium_256-511"}}
        out.append(it)

    out.extend(_plant_items(vc, by_cat))
    return out


PLANTS = {
    # target check -> (eligible regimes, extra base params, description)
    "gaps_over_1px": (LAYERED_REGIMES, {"layering": "cutout"}, "one cutout colour layer shifted 1.5-2.5 px, opening a gap on one side"),
    "lost_shapes": (LAYERED_REGIMES + LINE_REGIMES, {}, "the smallest traced shape (>= 2x min_area) deleted"),
    "color_count_drift": (LAYERED_REGIMES, {}, "one path recoloured to a near-duplicate swatch (+1) or a colour merged into its neighbour (-1)"),
    "node_bloat": (LAYERED_REGIMES + LINE_REGIMES, {}, "every segment split into 3 (same geometry, 3x the nodes)"),
    "occluded_share": (LAYERED_REGIMES, {}, "stacking order broken: the lower (or upper) layer whose move to the top repaints the most moved there"),
    "color_iou_min": (LAYERED_REGIMES + LINE_REGIMES, {}, "the largest colour layer shrunk 6% about the drawing centre (edges move several px; shapes keep their topology)"),
    "lost_counters": (("logos_lettering", "hard_tiny_text", "icons"), {}, "counter subpaths (letter holes) removed so glyphs fill solid"),
    "smoothing_node_share": (LAYERED_REGIMES + LINE_REGIMES, {"smoothing": 1.0}, "smoothing 1.0 requested but ignored (the default-tolerance SVG returned)"),
    "edge_slivers": (("icons", "logos_lettering", "flat_characters", "generated_cel_flat"), {}, "3-4 thin 1 px slivers of a third palette colour added along shared edges, like traced AA ramps"),
    "half_covered_error": (("icons", "logos_lettering", "flat_characters", "generated_cel_flat") + LINE_REGIMES, {},
                           "the drawing or one colour layer shifted by 1 px, or the thinnest colour made 1 px thicker or thinner"),
}


def _plant_items(vc, by_cat):
    out = []
    for target, (regimes, extra, _why) in PLANTS.items():
        pool = []
        for cat in regimes:
            pool.append([c for c in by_cat.get(cat, []) if c["files"].get("truth")])
        picked = []
        i = 0
        while len(picked) < ({"occluded_share": 60, "half_covered_error": 56}.get(target, 24)) and any(pool):
            g = pool[i % len(pool)]
            if g:
                c = g.pop(len(g) // 2 if i % 2 else 0)
                k = len(c["props"].get("truth_palette") or [])
                ok = True
                if target in ("gaps_over_1px", "occluded_share", "color_count_drift") and k < 2:
                    ok = False
                if target == "edge_slivers" and k < 3:
                    ok = False
                if ok:
                    picked.append(c)
            i += 1
        for j, c in enumerate(picked):
            base = dict(_base_params(c), **extra)
            if target == "occluded_share":
                base["layering"] = "stacked"
            if c["props"]["category"] == "pixel_sprites" and target in ("gaps_over_1px",):
                base["curve_mode"] = "spline"
            out.append(_item(c, f"plant_{target}_{j}", base, expect="fail", targets=target, plant={"kind": target, "index": j}))
    return out


# ---------------------------------------------------------------- inputs

HALF = (0.3, 0.7)        # share of its own colour at which a border pixel could go to either side
HALF_LEAST = 16          # fewer such pixels say nothing about the borders


def _cover(rgba):
    rgba = np.asarray(rgba, np.float32)
    return np.concatenate([rgba[..., :3] * rgba[..., 3:] / 255.0, rgba[..., 3:]], -1)


AROUND = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, -1), (-1, 1))


def _between(source, truth):
    """For each pixel and neighbour, the way between their colours, its length and the source's share of the own colour."""
    solid = truth[..., 3:] >= 128
    src, own = _cover(source), _cover(np.where(solid, truth, 0) | solid * np.uint8([0, 0, 0, 255]))
    h, w = own.shape[:2]
    pad = np.pad(own, ((1, 1), (1, 1), (0, 0)), mode="edge")
    for dy, dx in AROUND:
        way = own - pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        long = (way * way).sum(-1)
        yield dy, dx, way, long, 1 + ((src - own) * way).sum(-1) / np.maximum(long, 1)


def half_covered(source, truth):
    """Truth pixels whose source colour is about half way to a neighbour's colour (or to nothing)."""
    half = np.zeros(truth.shape[:2], bool)
    for _dy, _dx, _way, long, share in _between(source, truth):
        half |= (long > 0) & (share > HALF[0]) & (share < HALF[1])
    return half


def half_covered_error(svg, source, truth, fine=4, *, raster=None):
    """How far the drawing is from the source, in shares of a pixel, where `half_covered` keeps the overlap from judging.

    The worst colour counts, over all its borders or by how much those on one side of it lie too far out or in. The
    drawing is averaged from a larger one: smoothed edges of two areas side by side would let the ground through.
    Colours that can hardly be told apart are left out."""
    h, w = truth.shape[:2]
    if raster is None:
        raster = vectorise.rasterise_svg(Path(svg), w * fine, h * fine, crisp_edges=True)
    drawn = _cover(raster).reshape(h, fine, w, fine, 4).mean((1, 3))
    src = _cover(source)
    _, own = np.unique(np.where(truth[..., 3:] >= 128, truth | np.uint8([0, 0, 0, 255]), 0).reshape(-1, 4), axis=0, return_inverse=True)
    own = np.pad(own.reshape(h, w), 1, mode="edge")
    most, other, side = np.zeros((h, w), np.float32), np.zeros((h, w), int), np.zeros((h, w), int)
    out, away = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for k, (dy, dx, way, long, share) in enumerate(_between(source, truth)):
        use = (long > np.maximum(most, vectorise.EDGE_STEP ** 2)) & (share > HALF[0]) & (share < HALF[1])
        most[use], other[use], side[use] = long[use], own[1 + dy:1 + dy + h, 1 + dx:1 + dx + w][use], k % 4
        out[use] = (((drawn - src) * way).sum(-1) / np.maximum(long, 1))[use]
        away[use] = (np.linalg.norm(drawn - src, axis=-1) / np.sqrt(np.maximum(long, 1)))[use]
    half = most > 0
    if half.sum() < HALF_LEAST:
        return None
    own, other, side, out, away = own[1:-1, 1:-1][half], other[half], side[half], out[half].clip(-1, 1), away[half].clip(0, 1)
    worst = 0.0
    for c in range(own.max() + 1):
        a, b = own == c, other == c
        if a.sum() + b.sum() >= HALF_LEAST:
            worst = max(worst, float(np.r_[away[a], away[b]].mean()))
        for k in range(4):
            shift = np.r_[out[a & (side == k)], -out[b & ((side + 2) % 4 == k)]]
            if len(shift) >= HALF_LEAST:
                worst = max(worst, abs(float(shift.mean())))
    return round(worst, 4)


def outline_roughness(alpha, fine=4):
    """Short-scale jitter along exterior contours, measured in source pixels.

    Sample along arc length. Compare a trace smoothed just past the render grid with
    one smoothed over a source pixel, then pool the displacement in three-pixel windows.
    Enclosed holes have their own counter check and do not enter the exterior measure.
    """
    import cv2

    mask = alpha >= 128
    if not mask.any() or mask.all():
        return None
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    samples = []
    for contour in contours:
        xy = contour[:, 0].astype(float) / fine
        closed = np.vstack((xy, xy[0]))
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
        if length[-1] < 8:
            continue
        at = np.arange(0, length[-1], .25)
        points = np.column_stack([np.interp(at, length, axis) for axis in closed.T])
        fine_curve = ndimage.gaussian_filter1d(points, 1.25, axis=0, mode="wrap")
        broad_curve = ndimage.gaussian_filter1d(points, 4, axis=0, mode="wrap")
        delta = np.linalg.norm(fine_curve - broad_curve, axis=1)
        samples.append(ndimage.uniform_filter1d(delta, 12, mode="wrap"))
    return round(float(np.percentile(np.concatenate(samples), 80)), 5) if samples else None


def _ignore_soft_alpha_counters(svg, source, truth, *, min_area, cmp):
    """Exclude transparent truth counters whose source pixels are all ambiguously covered."""
    alpha = source[..., 3]
    soft = (alpha > HALF[0] * 255) & (alpha < HALF[1] * 255)
    if not cmp["counters"] or not (soft & (truth[..., 3] < 128)).any():
        return
    labels, _ = vectorise._label_image(truth)
    ambiguous = [(sl, comp) for lab, sl, comp, kind in vectorise.truth_regions(labels, max(int(min_area), 3))
                 if lab == -1 and kind == "counter" and soft[sl][comp].all()]
    if not ambiguous:
        return
    cmp["counters"] -= len(ambiguous)
    if cmp["lost_counters"]:
        h, w = labels.shape
        clear = vectorise.rasterise_svg(svg, w, h, crisp_edges=True)[..., 3] < 128
        cmp["lost_counters"] -= sum(2 * np.count_nonzero(clear[sl][comp]) < comp.sum() for sl, comp in ambiguous)


def _prepare_input(case, fmt, tmp):
    src = Path(case["image"])
    truth = None
    if case["files"].get("truth"):
        with Image.open(case["files"]["truth"]) as im:
            truth = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
    if fmt == "rgba8":
        return src, truth
    if fmt.startswith("max"):
        with Image.open(src) as im:
            im = im.convert("RGBA")
            im.thumbnail((int(fmt[3:]), int(fmt[3:])), Image.LANCZOS)
            out = tmp / "input_small.png"
            im.save(out)
        return out, truth
    with Image.open(src) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
    out = tmp / f"input_{fmt}.png"
    if fmt == "rgb_opaque":
        # Composite onto an off-palette backdrop; the backdrop becomes one more truth colour.
        bg = np.array([236, 240, 246], np.float32)
        a = rgba[..., 3:4].astype(np.float32) / 255.0
        rgb = np.clip(np.rint(rgba[..., :3] * a + bg * (1 - a)), 0, 255).astype(np.uint8)
        Image.fromarray(rgb, "RGB").save(out)
        if truth is not None:
            truth = truth.copy()
            truth[truth[..., 3] < 128] = (236, 240, 246, 255)
        return out, truth
    if fmt == "rgba16":
        import cv2
        cv2.imwrite(str(out), (rgba.astype(np.uint16) * 257)[..., [2, 1, 0, 3]])
        return out, truth
    if fmt == "indexed":
        import recolour
        recolour.export_indexed_png(out, rgba)
        return out, truth
    raise ValueError(fmt)


# ---------------------------------------------------------------- SVG plants

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def _shapes(root):
    return [e for e in root.iter() if e.tag.split("}")[-1] == "path"]


def _path_area(svg_text, elem, w, h):
    root = ET.fromstring(svg_text)
    keep = _shapes(root)
    target_d = elem.get("d")
    for e in keep:
        if e.get("d") != target_d:
            e.set("fill", "none")
    r = vectorise.rasterise_svg(ET.tostring(root, encoding="unicode"), w, h, crisp_edges=True)
    return int((r[..., 3] >= 128).sum())


def _write(root, path):
    path.write_text(ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n", encoding="utf-8")


def _emit(sp, split=1):
    """Absolute d string of one parsed subpath; split > 1 cuts every segment into equal-parameter pieces."""
    x0, y0 = sp["start"]
    parts = [f"M{x0:.3f},{y0:.3f}"]
    for kind, p0, p1, c1, c2 in sp["segments"]:
        if kind == "C":
            pts = [np.array(p0, float), np.array(c1, float), np.array(c2, float), np.array(p1, float)]
            for piece in range(split - 1):
                t = 1.0 / (split - piece)
                a = pts[0] + (pts[1] - pts[0]) * t
                b = pts[1] + (pts[2] - pts[1]) * t
                cc = pts[2] + (pts[3] - pts[2]) * t
                ab = a + (b - a) * t
                bc = b + (cc - b) * t
                m = ab + (bc - ab) * t
                parts.append("C" + " ".join(f"{q[0]:.3f},{q[1]:.3f}" for q in (a, ab, m)))
                pts = [m, bc, cc, pts[3]]
            parts.append("C" + " ".join(f"{q[0]:.3f},{q[1]:.3f}" for q in pts[1:]))
        else:
            a, b = np.array(p0, float), np.array(p1, float)
            for piece in range(1, split + 1):
                q = a + (b - a) * piece / split
                parts.append(f"L{q[0]:.3f},{q[1]:.3f}")
    if sp["closed"]:
        parts.append("Z")
    return " ".join(parts)


def _subdivide_d(d):
    """Split every segment into 3 with exact de Casteljau subdivision (same geometry, 3x nodes)."""
    return " ".join(_emit(sp, split=3) for sp in vectorise._path_to_subpaths_abs(d))


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


def _counter_boxes(truth):
    idx, _pal = vectorise._label_image(truth)
    return [(sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
            for _lab, sl, _comp, kind in vectorise.truth_regions(idx) if kind == "counter"]


def apply_plant(kind, index, svg_path, truth, min_area=4):
    """Mutate out.svg in place with one known tracer failure. Returns a short description or None if n/a."""
    text = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(text)
    h, w = truth.shape[:2]
    paths = _shapes(root)
    if not paths:
        return None
    parent = {c: p for p in root.iter() for c in p}
    if kind == "gaps_over_1px":
        # Shift the colour layer with the most paths sharing edges: pick the second-largest colour by area.
        fills = {}
        for e in paths:
            fills.setdefault(e.get("fill"), []).append(e)
        if len(fills) < 2:
            return None
        areas = sorted(((sum(_path_area(text, e, w, h) for e in es), f) for f, es in fills.items()), reverse=True)
        fill = areas[1][1] if index % 2 else areas[0][1]
        dx = (1.5, 2.0, 2.5)[index % 3]
        for e in fills[fill]:
            e.set("transform", f"translate({dx} {dx / 2})")
        _write(root, svg_path)
        return f"{fill} layer shifted {dx} px"
    if kind == "lost_shapes":
        # Delete the smallest island subpath (bbox not inside another subpath's bbox) of >= 8 px.
        cands = []
        for e in paths:
            sps = vectorise._path_to_subpaths_abs(e.get("d", ""))
            boxes = []
            for sp in sps:
                pts = [sp["start"]] + [seg[2] for seg in sp["segments"]]
                xs, ys = [q[0] for q in pts], [q[1] for q in pts]
                boxes.append((min(xs), min(ys), max(xs), max(ys)))
            for n, b in enumerate(boxes):
                inside = any(m != n and o[0] <= b[0] and o[1] <= b[1] and o[2] >= b[2] and o[3] >= b[3] for m, o in enumerate(boxes))
                area = (b[2] - b[0]) * (b[3] - b[1])
                if not inside and area >= 8:
                    cands.append((area, id(e), e, n, sps))
        # The deletion must erase at least half of one truth shape (as the check counts shapes): under
        # stacked layers a lower path can repaint the spot, and one shape can be traced as several islands.
        regions = vectorise.truth_regions(vectorise._label_image(truth)[0], max(int(min_area), 3))
        before = vectorise.rasterise_svg(text, w, h, crisp_edges=True)
        for area, _, e, n, sps in sorted(cands, key=lambda t: t[0])[:20]:
            old_d = e.get("d")
            keep = [sp for m, sp in enumerate(sps) if m != n]
            e.set("d", " ".join(_emit(sp) for sp in keep) if keep else "M0,0")
            after = vectorise.rasterise_svg(ET.tostring(root, encoding="unicode"), w, h, crisp_edges=True)
            changed = np.any(after != before, axis=-1)
            if any(kind_ == "shape" and changed[sl][comp].mean() >= 0.5 for _l, sl, comp, kind_ in regions):
                if not keep:
                    parent[e].remove(e)
                _write(root, svg_path)
                return f"deleted island of bbox {area:.0f} px"
            e.set("d", old_d)
        return None
    if kind == "color_count_drift":
        fills = {}
        for e in paths:
            fills.setdefault(e.get("fill"), []).append(e)
        multi = [e for e in paths if len(fills[e.get("fill")]) >= 2]
        if (index % 2 == 0 and multi) or len(fills) < 2:
            e = max(multi or paths, key=lambda e: len(e.get("d", "")))
            rgb = np.array([int(e.get("fill")[i:i + 2], 16) for i in (1, 3, 5)])
            e.set("fill", _hex(np.clip(rgb + np.where(rgb < 128, 10, -10), 0, 255)))
            desc = "near-duplicate swatch added"
        else:
            src = min(fills, key=lambda f: len(fills[f]))
            others = [f for f in fills if f != src]
            rgb = lambda f: np.array([int(f[i:i + 2], 16) for i in (1, 3, 5)])
            dst = min(others, key=lambda f: float(((rgb(f) - rgb(src)) ** 2).sum()))
            for e in fills[src]:
                e.set("fill", dst)
            desc = f"{src} merged into {dst}"
        _write(root, svg_path)
        return desc
    if kind == "color_iou_min":
        fills = {}
        for e in paths:
            fills.setdefault(e.get("fill"), []).append(e)
        fill = max(fills, key=lambda f: sum(_path_area(text, e, w, h) for e in fills[f]))
        for e in fills[fill]:
            e.set("transform", f"translate({w / 2:g} {h / 2:g}) scale(0.94) translate({-w / 2:g} {-h / 2:g})")
        _write(root, svg_path)
        return f"{fill} layer shrunk 6%"
    if kind == "half_covered_error":
        fills = {}
        for e in paths:
            fills.setdefault(e.get("fill"), []).append(e)
        way = ("translate(1 0)", "translate(0 1)", "translate(-1 0)", "translate(0 -1)")[index // 4 % 4]
        if index % 4 < 2:
            most = max(fills, key=lambda f: sum(_path_area(text, e, w, h) for e in fills[f]))
            for e in paths if index % 4 == 0 else fills[most]:
                e.set("transform", way)
            _write(root, svg_path)
            return f"{'the drawing' if index % 4 == 0 else most + ' layer'} shifted by 1 px"
        k = 8                                                # the outline moves by half a pixel on each side
        layers = {f: vectorise.rasterise_svg(vectorise._svg_color_subset(text, f), w, h, crisp_edges=True)[..., 3] >= 128 for f in fills}
        thin = min(fills, key=lambda f: float(ndimage.distance_transform_edt(np.pad(layers[f], 1))[1:-1, 1:-1][layers[f]].mean())
                   if layers[f].any() else np.inf)
        for e in fills[thin]:
            big = f'<svg xmlns="{SVG_NS}" width="{w * k}" height="{h * k}" viewBox="0 0 {w} {h}"><path d="{e.get("d")}" fill="#000000" fill-rule="{e.get("fill-rule", "nonzero")}"/></svg>'
            mask = np.pad(vectorise.rasterise_svg(big, w * k, h * k)[..., 3] >= 128, k)
            grown = ndimage.distance_transform_edt(~mask) <= k / 2 if index % 4 == 2 else ndimage.distance_transform_edt(mask) > k / 2
            e.set("d", vectorise._mask_to_pixel_d(grown[k:-k, k:-k]) or "M0,0")
            e.set("transform", f"scale({1 / k})")
        _write(root, svg_path)
        return f"{thin} made 1 px {'thicker' if index % 4 == 2 else 'thinner'}"
    if kind == "node_bloat":
        for e in paths:
            e.set("d", _subdivide_d(e.get("d", "")))
        _write(root, svg_path)
        return "segments split x3"
    if kind == "occluded_share":
        if len(paths) < 2:
            return None
        # The path whose move to the top repaints the most pixels, from the lower half (even plants) or
        # the upper half (odd plants) of the drawing order.
        half = max(1, len(paths) // 2)
        pool = paths[:half] if index % 2 == 0 else paths[half:-1]
        before = vectorise.rasterise_svg(text, w, h, crisp_edges=True)
        best, e = -1, None
        for cand in pool[:16]:
            p_ = parent[cand]
            pos = list(p_).index(cand)
            p_.remove(cand)
            root.append(cand)
            after = vectorise.rasterise_svg(ET.tostring(root, encoding="unicode"), w, h, crisp_edges=True)
            changed = int(np.any(after != before, axis=-1).sum())
            root.remove(cand)
            p_.insert(pos, cand)
            if changed > best:
                best, e = changed, cand
        if e is None or best < max(4, 0.005 * w * h):  # below the check's own 0.2% resolution it proves nothing
            return None
        parent[e].remove(e)
        root.append(e)
        _write(root, svg_path)
        return f"{'lower' if index % 2 == 0 else 'upper'} layer moved to top ({best} px repainted)"
    if kind == "lost_counters":
        # The first subpath of a path is its outline; later ones inside a truth counter are holes. A whole
        # path inside a counter is a counter drawn as its own shape (opaque background over a stacked glyph).
        boxes = _counter_boxes(truth)
        removed = 0
        for e in paths:
            sps = vectorise._path_to_subpaths_abs(e.get("d", ""))
            keep = []
            for n, sp in enumerate(sps):
                pts = [sp["start"]] + [seg[2] for seg in sp["segments"]]
                xs, ys = [q[0] for q in pts], [q[1] for q in pts]
                inside = any(min(xs) >= bx0 - 1.5 and max(xs) <= bx1 + 1.5 and min(ys) >= by0 - 1.5 and max(ys) <= by1 + 1.5
                             for bx0, by0, bx1, by1 in boxes)
                if inside and (n > 0 or len(sps) == 1):
                    removed += 1
                else:
                    keep.append(sp)
            if len(keep) != len(sps):
                if keep:
                    e.set("d", " ".join(_emit(sp) for sp in keep))
                else:
                    parent[e].remove(e)
        if not removed:
            return None
        _write(root, svg_path)
        return f"{removed} counter subpaths removed"
    if kind == "edge_slivers":
        idx, pal = vectorise._label_image(truth)
        if len(pal) < 3:
            return None
        rng = np.random.default_rng(index)
        added = 0
        pairs = []
        for a in range(len(pal)):
            for b in range(a + 1, len(pal)):
                m = (idx == a) & ndimage.binary_dilation(idx == b)
                if m.sum() >= 12:
                    pairs.append((int(m.sum()), a, b, m))
        pairs.sort(key=lambda t: -t[0])
        for _n, a, b, m in pairs[:4]:
            mid = (pal[a] + pal[b]) / 2.0
            others = [c for c in range(len(pal)) if c not in (a, b)]
            cidx = min(others, key=lambda c: float(((pal[c] - mid) ** 2).sum()))
            # Place the sliver where the third colour is absent within 3 px (a fringe, not a shifted edge).
            m = m & ~ndimage.binary_dilation(idx == cidx, iterations=3)
            if m.sum() < 10:
                continue
            lbl, n = ndimage.label(m, structure=np.ones((3, 3), bool))
            big = int(np.argmax(np.bincount(lbl.ravel())[1:])) + 1
            ys, xs = np.nonzero(lbl == big)
            order = np.argsort(xs * 10000 + ys)
            start = int(rng.integers(0, max(1, len(order) - 10)))
            sel = np.zeros_like(m)
            sel[ys[order[start:start + 10]], xs[order[start:start + 10]]] = True
            d = vectorise._mask_to_pixel_d(sel)
            if not d:
                continue
            el = ET.SubElement(root, f"{{{SVG_NS}}}path", {"d": d, "fill": _hex(pal[cidx])})
            del el
            added += 1
        if not added:
            return None
        _write(root, svg_path)
        return f"{added} edge slivers added"
    raise ValueError(kind)


# ---------------------------------------------------------------- run

def lost_colors(case, fills):
    """Flat colours of the input with the share the block promises a swatch, but visibly far from every fill."""
    import recolour

    with Image.open(case["image"]) as image:
        rgba = np.asarray(image.convert("RGBA"))
    rgb = lambda colours: np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colours], np.uint8)
    seen, own, there = (recolour._to_space(a, "oklab") for a in (
        rgba[rgba[..., 3] >= 128][:, :3], rgb(case["props"]["truth_palette"]), rgb(fills)))
    nearest = np.linalg.norm(seen[:, None] - own[None], axis=-1).argmin(1)
    share = np.bincount(nearest, minlength=len(own)) / max(1, len(seen))
    away = np.linalg.norm(own[:, None] - there[None], axis=-1).min(1)
    return int(((share >= vectorise.LOST_SHARE) & (away > vectorise.OFF_COLOR)).sum())


def _checks_for(item, case, meta, cmp):
    params = item["params"]
    mode = params["mode"]
    checks = []
    smooth = item.get("default_nodes") is not None
    if smooth:
        # A caller-chosen 1 px tolerance trades fidelity for fewer nodes by design: shape and IoU become
        # facts; the check is that the knob takes effect. Structure (gaps, colours, slivers) is still checked.
        checks.append(_check("smoothing_node_share", round(meta["svg"]["node_count"] / max(1, item["default_nodes"]), 4)))
    if cmp is not None:
        if smooth:
            pass
        elif mode == "layered":
            checks.append(_check("color_iou_min", cmp["min_color_iou"], "color_iou_flat"))
            if params.get("layering", "stacked") == "stacked":
                checks.append(_check("occluded_share", cmp["occluded_share"]))
        else:
            checks.append(_check("color_iou_min", cmp["min_color_iou"], "color_iou_line"))
        if mode == "layered":
            checks.append(_check("gaps_over_1px", cmp["gaps_over_1px"]))
            checks.append(_check("edge_slivers", cmp["edge_slivers"]))
        if not smooth:
            # Loose hair fades out over many pixels: there is no border to be off.
            if cmp.get("half_covered_error") is not None and item["vars"]["regime"] != "hard_soft_hair":
                checks.append(_check("half_covered_error", cmp["half_covered_error"]))
            checks.append(_check("lost_shapes", cmp["lost_shapes"]))
            if cmp["counters"]:
                checks.append(_check("lost_counters", cmp["lost_counters"]))
        checks.append(_check("node_bloat", cmp["node_bloat"]))
    if mode == "layered":
        own = len(case["props"].get("truth_palette") or []) + (1 if item.get("fmt") == "rgb_opaque" else 0)
        want = len(params["palette"]) if params.get("palette") else params.get("colors")
        got = int(meta["svg"]["color_count"])
        if item["vars"].get("request") == "no_count":
            # The block picks the count. Two flat colours nobody can tell apart may share a swatch, so the test is that
            # none is visibly lost, and that a picture of few colours does not become one of many.
            checks.append(_check("lost_colors", lost_colors(case, meta["svg"]["fills"])))
            drift = max(0, got - max(vectorise.AUTO_COLORS[0], own))
        elif item["vars"].get("request") == "more_than_truth":
            # More swatches than the input has flat colours: an extra swatch can hold only an anti-aliased band
            # or a thin line in a blend colour, which colour alone cannot tell apart. The answer lies between the
            # input's own count and the request (blend shapes are measured by edge_slivers on truth items).
            drift = 0 if own <= got <= int(want) else min(abs(got - own), abs(got - int(want)))
        else:
            drift = abs(got - int(want))
        checks.append(_check("color_count_drift", drift, "extra_colors" if want is None else None))
        if cmp is None:
            # No truth: the block's own SVG-vs-traced-target gap measure.
            checks.append(_check("gaps_over_1px", meta["metrics"]["gaps_over_1px"]))
    if not item.get("raw") and case["props"]["category"] != "hard_soft_hair":
        # Known answers: procedural and derived flat cases have none; gradient cases have one.
        cat = case["props"]["category"]
        expected = ("banded" if mode == "layered" else "unsupported") if cat == "hard_gradients" else "none"
        checks.append(_check("gradient_fact", int(meta["input_facts"]["gradient_status"] == expected)))
    return checks


def run(item, ctx):
    case = ctx["cases"][item["case"]]
    params = dict(item["params"])
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src, truth = _prepare_input(case, item.get("fmt", "rgba8"), tmp)
        if item.get("fmt") == "rgb_opaque" and params.get("mode") == "layered":
            # The backdrop is one more flat colour the caller asks for.
            if params.get("palette"):
                params["palette"] = list(params["palette"]) + ["#ecf0f6"]
            elif "colors" in params:
                params["colors"] = int(params["colors"]) + 1
        out = tmp / "out"
        meta = vectorise.vectorise_image(src, out, write_previews=False, seed=_uid_seed(item["case"]), **params)
        svg = out / "out.svg"
        plant_desc = None
        kind = (item.get("plant") or {}).get("kind")
        if item["variant"] == "smooth_high" or kind == "smoothing_node_share":
            base = {k: v for k, v in params.items() if k != "smoothing"}
            d_meta = vectorise.vectorise_image(src, tmp / "def", write_previews=False, seed=_uid_seed(item["case"]), **base)
            item = dict(item, default_nodes=d_meta["svg"]["node_count"])
            if kind == "smoothing_node_share":
                shutil.copyfile(tmp / "def" / "out.svg", svg)
                meta["svg"] = vectorise.inspect_svg(svg)
                plant_desc = "default-tolerance SVG returned for smoothing 1.0"
        if item.get("plant") and kind != "smoothing_node_share":
            plant_desc = apply_plant(item["plant"]["kind"], item["plant"]["index"], svg, truth, meta["settings"]["min_area"])
            if plant_desc is None:
                return {"checks": [], "skipped": "plant not applicable"}
            meta["svg"] = vectorise.inspect_svg(svg)
        cmp = None
        roughness = None
        if item.get("truth") and truth is not None:
            with Image.open(src) as im:
                seen = np.asarray(im.convert("RGBA"), np.uint8)
            cmp = vectorise.compare_svg(svg, truth, unsure=half_covered(seen, truth) if seen.shape == truth.shape else None,
                                        min_area=meta["settings"]["min_area"], tolerance=meta["settings"].get("smoothing") or 0.0,
                                        curve_mode=params.get("curve_mode", "spline"))
            if seen.shape == truth.shape:
                _ignore_soft_alpha_counters(svg, seen, truth, min_area=meta["settings"]["min_area"], cmp=cmp)
                h, w = seen.shape[:2]
                fine = vectorise.rasterise_svg(svg, w * 4, h * 4, crisp_edges=True)
                roughness = outline_roughness(fine[..., 3])
                cmp["half_covered_error"] = half_covered_error(svg, seen, truth, raster=fine)
            else:
                cmp["half_covered_error"] = None
            if kind == "half_covered_error" and cmp["half_covered_error"] is None:
                return {"checks": [], "skipped": "no border pixel is left out, so the overlap judges them all"}
        elif params["mode"] != "layered" or meta["source"]["has_transparency"]:
            w, h = meta["source"]["size"]["w"], meta["source"]["size"]["h"]
            fine = vectorise.rasterise_svg(svg, w * 4, h * 4, crisp_edges=True)
            roughness = outline_roughness(fine[..., 3])
        item_eff = dict(item, params=params)
        checks = _checks_for(item_eff, case, meta, cmp)
        if item.get("plant"):
            checks = [c for c in checks if c["name"] == item["targets"]] or checks
        facts = {k: cmp[k] for k in ("min_color_iou", "weighted_color_iou", "silhouette_iou", "per_color_iou",
                                      "gap_max_px", "aa_seam_px", "lost_shape_areas", "shapes", "counters",
                                      "nodes", "reference_nodes", "node_ratio", "needed_nodes", "matched_color_delta_e_max")} if cmp else {}
        return {"checks": checks, "plant": plant_desc, "outline_roughness": roughness, "color_count": meta["svg"]["color_count"],
                "recovered": meta["svg"].get("recovered_components", 0), "palette_swaps": meta["svg"].get("palette_swaps", 0),
                "node_count": meta["svg"]["node_count"], "gradient_status": meta["input_facts"]["gradient_status"],
                "settings": {k: meta["settings"].get(k) for k in ("subpixel", "smoothing", "min_area")},
                "self_gaps": meta["metrics"]["gaps_over_1px"], **facts}

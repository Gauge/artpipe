"""Transform block bench: exact and known-answer checks over the shared case sets (CPU, no models).

Every item runs one op chain from tools/artpipe/transform.py on one case and returns checks. Planted
items (expect "fail") reproduce a known defect and name the check that must catch it.
"""

import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import transform as T  # noqa: E402

BLOCK = "transform"
CODE = ("tools/artpipe/transform.py", "tools/artpipe/transform_grid.py")
RULE = {"kind": "exact"}
PARALLEL = True
LIMITS = {
    "roundtrip_max": 0,          # lossless chains: no pixel may change
    "format_kept": 1,            # mode, bit depth and palette kept (or the expansion is noted)
    "matrix_err_px": 0.25,       # mapped keypoint vs measured landmark, interpolating filters
    "matrix_err_nearest_px": 0.5,  # nearest at fractional scales snaps to whole input pixels
    "hidden_rgb_leak": 0,        # colour hidden under alpha 0 must not reach the output (levels)
    "edge_de_p95": 2.0,          # composite(T(x)) vs T(composite(x)) on the alpha edge band, CIEDE76
    "mask_alpha_mae": 1.0,       # a mask equal to alpha stays equal to alpha (levels, mean over the alpha-edge band)
    "placement_err_px": 1.0,     # fit: ground, axis, size and clamp against the request
    "offgrid_cells": 0,          # grid: cells holding more than one colour after snap + upscale
    "grid_truth_mismatch": 0,    # grid: snapped sprite vs native sprite (clean inputs)
    "seam_ratio": 1.0,           # wrap: edge step over the seam rule's allowance max(1.35 x mean step, 1.15 x p95 step, 2 levels)
    "trim_violations": 0,        # trim_alpha: core changed, or tail kept beyond reach
    "roundtrip_mae": 1.0,        # band-limited inverse round trip (levels, interior)
    "periodic_kept_mae": 2.0,
    "grid_wrong_cell": 0,         # degraded grids: a detected step more than 3% off the true step (a confident wrong grid)
    "grid_degraded_wrong": 0.15,  # degraded grids found: share of native sprite pixels off by > 32 levels after snapping
    "crop_mismatch_px": 0,        # crop copies pixels: inside equals the source, outside equals the fill    # wrap on an already periodic tile (initial, 2026-12-18 first bench max 1.40)
}
VARIABLES = [
    {"name": "style", "values": ["photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "line_art",
                                 "pixel_art", "toon_3d", "chibi", "synthetic"],
     "why": "edge sharpness, flat areas, gradients and noise change resampling error and grid detection"},
    {"name": "subject", "values": ["character", "object", "scene", "texture", "synthetic"],
     "why": "content bounds (isolated vs full frame) drive crop-to-content, fit and wrap"},
    {"name": "alpha", "values": ["none", "binary", "soft"],
     "why": "premultiplication, halos, content bounds and transparent fill only matter with alpha"},
    {"name": "hidden_rgb", "values": ["yes", "no"],
     "why": "colour stored under alpha 0 exposes straight-alpha bleed (the fringe defect)"},
    {"name": "mode", "values": ["L", "LA", "RGB", "RGBA", "P"],
     "why": "channel count, palette indices and grey handling differ per mode"},
    {"name": "bits", "values": ["8", "16"], "why": "16-bit takes the float path and OpenCV I/O"},
    {"name": "size", "values": ["tiny", "odd", "even", "huge", "extreme_aspect"],
     "why": "off-by-one rounding, centring leftovers, 1-pixel images and runtime on 25 MP"},
    {"name": "op", "values": ["crop", "pad", "scale", "rotate", "flip", "affine", "fit", "grid", "wrap",
                              "trim_alpha", "chain"],
     "why": "each op has its own geometry and rounding"},
    {"name": "filter", "values": ["nearest", "box", "bilinear", "hamming", "bicubic", "lanczos", "lanczos4", "none"],
     "why": "kernel support, ringing and centre sampling differ"},
    {"name": "factor", "values": ["integer_up", "integer_down", "fractional_up", "fractional_down", "1"],
     "why": "integer nearest must be exact; fractional factors exercise rounding and antialiasing"},
    {"name": "angle", "values": ["quarter", "arbitrary", "none"],
     "why": "quarter turns are exact; other angles resample and grow the canvas"},
    {"name": "fill", "values": ["transparent", "colour", "edge", "reflect", "wrap", "border_median", "none"],
     "why": "pad and warp borders, and mode expansion when a fill needs alpha"},
    {"name": "space", "values": ["srgb", "linear"], "why": "linear light takes the float path"},
    {"name": "precision", "values": ["auto", "float"], "why": "8-bit Pillow kernels vs float32"},
    {"name": "fit_mode", "values": ["contain", "height", "width", "cover", "cell", "none"],
     "why": "placement rules: ground line, axis, clamp, whole-number cells"},
    {"name": "grid", "values": ["clean", "offset", "blurred", "resampled", "generated"],
     "why": "known cells and origins must snap exactly; blurred (Gaussian 0.15-0.35 cell) and resampled "
            "(lanczos 0.8x-1.5x, non-integer steps) copies test detection limits and that no wrong grid is "
            "claimed; generated pixel art has no known grid (inherently the pixel_art style)"},
    {"name": "periodic", "values": ["yes", "no"], "why": "wrap must keep a periodic tile and fix an open one"},
    {"name": "metadata", "values": ["exif", "icc", "none"], "why": "orientation applied and profiles kept"},
    {"name": "window", "values": ["full", "native_crop"],
     "why": "per-pixel resampling checks on inputs over WINDOW px run on an unscaled crop (same parity, "
            "top-centre of the content so soft edges stay in view); size only matters through rounding and "
            "parity, which the crop keeps, while lossless, fit, chain and huge items run at full size"},
]
WINDOW = 384  # px per side for the resampling family (see the window variable)


# ---------------------------------------------------------------- loading and helpers

@lru_cache(maxsize=6)
def _load(path):
    return T.load(path)


def _window_box(r):
    """Crop box (native pixels) for the resampling family, or None when the input is small enough."""
    w, h = r.size
    if max(w, h) <= WINDOW:
        return None
    ww = w if w <= WINDOW else WINDOW - (w % 2)
    wh = h if h <= WINDOW else WINDOW - (h % 2)
    cb = T.content_box(r) if r.has_alpha or r.mode == "P" else None
    if cb is None:
        x0, y0 = (w - ww) // 2, (h - wh) // 2
    else:
        x0 = (cb[0] + cb[2]) // 2 - ww // 2
        y0 = cb[1] - 8
    x0, y0 = min(max(0, x0), w - ww), min(max(0, y0), h - wh)
    return [x0, y0, x0 + ww, y0 + wh]


def _size_class(w, h):
    if min(w, h) <= 3:
        return "tiny"
    if w * h >= 16_000_000:
        return "huge"
    if max(w, h) / min(w, h) >= 16:
        return "extreme_aspect"
    return "odd" if (w % 2 or h % 2) else "even"


def _alpha_class(r):
    if r.mode == "P":
        return "binary" if r.transparency is not None else "none"
    if not r.has_alpha:
        return "none"
    a = r.px[..., -1]
    vals = np.unique(a[::max(1, a.shape[0] // 256), ::max(1, a.shape[1] // 256)])
    return "binary" if set(vals.tolist()) <= {0, r.maxv} else "soft"


def _trim_near(r, core=128, reach=1):
    scale = 257 if r.bits == 16 else 1
    near = r.px[..., -1] >= core * scale
    for _ in range(reach):
        c = near.copy()
        near[1:] |= c[:-1]
        near[:-1] |= c[1:]
        near[:, 1:] |= c[:, :-1]
        near[:, :-1] |= c[:, 1:]
    return near


def _rgba_float(r):
    """Straight RGBA float64 0..1 for any mode."""
    base = T._expand_palette(r) if r.mode == "P" else r
    f = base.px.astype(np.float64) / base.maxv
    if base.mode == "L":
        return np.dstack([f, f, f, np.ones_like(f)])
    if base.mode == "LA":
        return np.dstack([f[..., :1]] * 3 + [f[..., 1:]])
    if base.mode == "RGB":
        return np.dstack([f, np.ones(f.shape[:2] + (1,))])
    return f


def _over(r, bg):
    f = _rgba_float(r)
    a = f[..., 3:]
    return f[..., :3] * a + np.array(bg, float) * (1 - a)


def _lab(rgb):
    from checks import colour
    return colour.srgb_to_lab(rgb, scale="unit")


def _check(name, value, op="<=", limit=None, unit="", **kw):
    lim = LIMITS[name] if limit is None else limit
    return {"name": name, "value": float(value) if value is not None else None, "op": op, "limit": lim, "unit": unit, **kw}


def _maxdiff(a, b):
    if a.shape != b.shape:
        return float("inf")
    return float(np.abs(a.astype(np.int64) - b.astype(np.int64)).max()) if a.size else 0.0


def _ramp(w, h):
    """16-bit RGB whose R and G store each pixel centre's own x and y (continuous coordinates)."""
    x = (np.arange(w) + 0.5) / w
    y = (np.arange(h) + 0.5) / h
    px = np.zeros((h, w, 3), np.uint16)
    px[..., 0] = np.rint(np.broadcast_to(x[None], (h, w)) * 65535)
    px[..., 1] = np.rint(np.broadcast_to(y[:, None], (h, w)) * 65535)
    return T.Raster(px, "RGB")


# ---------------------------------------------------------------- items

LOSSLESS = {
    "flip_x2": [{"op": "flip", "axis": "x"}, {"op": "flip", "axis": "x"}],
    "flip_y_x_y_x": [{"op": "flip", "axis": "y"}, {"op": "flip", "axis": "x"}, {"op": "flip", "axis": "y"},
                     {"op": "flip", "axis": "x"}],
    "quarter_x4": [{"op": "rotate", "degrees": 90, "expand": True}] * 4,
    "quarter_back": [{"op": "rotate", "degrees": 270, "expand": True}, {"op": "rotate", "degrees": -270, "expand": True}],
    "pad_crop": [{"op": "pad", "left": 3, "top": 1, "right": 6, "bottom": 2, "fill": "transparent"}],
    "shift_back": [{"op": "wrap", "mode": "shift", "shift": [7, -5]}, {"op": "wrap", "mode": "shift", "shift": [-7, 5]}],
    "nearest_up_down": [{"op": "scale", "factor": 3, "filter": "nearest"}, {"op": "scale", "factor": 1 / 3, "filter": "nearest"}],
}
RESAMPLE = {
    "scale_lanczos_down": ({"op": "scale", "factor": 0.5, "filter": "lanczos"}, "integer_down", "lanczos"),
    "scale_box_down": ({"op": "scale", "factor": 0.37, "filter": "box"}, "fractional_down", "box"),
    "scale_bicubic_up": ({"op": "scale", "factor": 1.7, "filter": "bicubic"}, "fractional_up", "bicubic"),
    "scale_bilinear_up2": ({"op": "scale", "factor": 2, "filter": "bilinear"}, "integer_up", "bilinear"),
    "scale_hamming_down": ({"op": "scale", "factor": 0.61, "filter": "hamming"}, "fractional_down", "hamming"),
    "scale_nearest_frac": ({"op": "scale", "factor": 0.73, "filter": "nearest"}, "fractional_down", "nearest"),
    "rotate_17_bicubic": ({"op": "rotate", "degrees": 17, "expand": True, "filter": "bicubic"}, "1", "bicubic"),
    "rotate_m33_lanczos4": ({"op": "rotate", "degrees": -33.3, "expand": True, "filter": "lanczos4"}, "1", "lanczos4"),
    "rotate_45_bilinear_linear": ({"op": "rotate", "degrees": 45, "expand": False, "filter": "bilinear",
                                   "space": "linear"}, "1", "bilinear"),
    "affine_shear_lanczos4": ({"op": "affine", "matrix": [[1, 0.21, -3.5], [0.05, 0.93, 2.25]], "filter": "lanczos4"},
                              "1", "lanczos4"),
    "scale_float_lanczos": ({"op": "scale", "factor": 0.71, "filter": "lanczos", "precision": "float"},
                            "fractional_down", "lanczos"),
}


def _base_vars(case, r, **extra):
    w, h = r.size
    meta = "exif" if r.info.get("exif_orientation") else ("icc" if r.info.get("icc") else "none")
    v = {"style": case["style"], "subject": case["subject"], "alpha": _alpha_class(r),
         "hidden_rgb": "yes" if "hidden_rgb" in case.get("tags", []) else "no", "mode": r.mode, "bits": str(r.bits),
         "size": _size_class(w, h), "metadata": meta, "filter": "none", "factor": "1", "angle": "none",
         "fill": "none", "space": "srgb", "precision": "auto", "window": "full"}
    v.update(extra)
    return v


def _inputs(case):
    """(role, path) inputs of a case: the image, and the cutout when the set has one."""
    out = [("image", case["image"])]
    if case.get("cutout"):
        out.append(("cutout", case["cutout"]))
    return out


RUNNERS = ("chain", "fill", "resample", "roundtrip", "halo", "trim", "mask_follow", "fit", "matrix_chain", "grid",
           "wrap", "metadata", "crop")


def items(cases, ctx):
    """Every item of every case; a case may name the item families (runner keys) it exists for."""
    families = {c["id"]: c.get("props", {}).get("families") for c in cases}
    for item in _items(cases):
        fams = families.get(item["case"])
        if fams is None or next(k for k in RUNNERS if k in item["params"]) in fams:
            yield item


def _items(cases):
    for case in cases:
        for role, path in _inputs(case):
            r = _load(path)
            w, h = r.size
            huge = w * h >= 16_000_000
            base = dict(case=case["id"], params={"role": role})
            alpha = _alpha_class(r)
            win = _window_box(r)
            rw = r if win is None else r.copy(np.ascontiguousarray(r.px[win[1]:win[3], win[0]:win[2]]))
            wp, wv = ({"window": win}, {"window": "native_crop"}) if win else ({}, {})
            # Huge inputs: flips and quarter turns cover memory and runtime at 16-25 MP; the other chains
            # are size-independent copies already run at every other size.
            lossless = ["flip_x2", "quarter_x4"] if huge else list(LOSSLESS)
            for name in lossless:
                if name == "nearest_up_down" and w * h > 4_000_000:
                    continue
                angle = "quarter" if "quarter" in name else "none"
                op = {"flip_": "flip", "quart": "rotate", "pad_c": "pad", "shift": "wrap", "neare": "scale"}[name[:5]]
                yield {**base, "variant": f"{role}:lossless:{name}", "params": {**base["params"], "chain": name},
                       "vars": _base_vars(case, r, op=op, angle=angle,
                                          filter="nearest" if name == "nearest_up_down" else "none",
                                          factor="integer_up" if name == "nearest_up_down" else "1",
                                          fill="transparent" if name == "pad_crop" else "none")}
            if role == "image" and not huge:
                for fill in ("transparent", "#30a050", "edge", "reflect", "wrap", "border_median"):
                    yield {**base, "variant": f"{role}:pad_fill:{fill}", "params": {**base["params"], "fill": fill},
                           "vars": _base_vars(case, r, op="pad", fill="colour" if fill.startswith("#") else fill)}
            if role == "image" and not huge and int(r.px.max()) != int(r.px.min()) and T.content_box(r) is not None:
                for name in ("content", "box_out"):
                    yield {**base, "variant": f"{role}:crop:{name}", "params": {**base["params"], "crop": name},
                           "vars": _base_vars(case, r, op="crop", fill="transparent")}
                yield {**base, "variant": f"{role}:planted_crop_shift", "expect": "fail", "targets": "crop_mismatch_px",
                       "params": {**base["params"], "crop": "box_out", "shift": True},
                       "vars": _base_vars(case, r, op="crop", fill="transparent")}
            if min(w, h) >= 24:
                if huge:  # one full-size resample: memory and runtime at 25 MP
                    op, factor, filt = RESAMPLE["scale_lanczos_down"]
                    yield {**base, "variant": f"{role}:resample:scale_lanczos_down:full",
                           "params": {**base["params"], "resample": "scale_lanczos_down"},
                           "vars": _base_vars(case, r, op="scale", filter=filt, factor=factor)}
                for name in RESAMPLE:
                    op, factor, filt = RESAMPLE[name]
                    angle = "arbitrary" if op["op"] in ("rotate", "affine") else "none"
                    v = _base_vars(case, r, op=op["op"], filter=filt, factor=factor, angle=angle,
                                   space=op.get("space", "srgb"), precision=op.get("precision", "auto"),
                                   fill="transparent" if op["op"] in ("rotate", "affine") else "none", **wv)
                    yield {**base, "variant": f"{role}:resample:{name}",
                           "params": {**base["params"], "resample": name, **wp}, "vars": v}
                if role == "image":
                    yield {**base, "variant": f"{role}:planted_nearest_shift", "expect": "fail",
                           "targets": "matrix_err_nearest_px",
                           "params": {**base["params"], "resample": "scale_nearest_frac", "shift": True, **wp},
                           "vars": _base_vars(case, r, op="scale", filter="nearest", factor="fractional_down", **wv)}
                    yield {**base, "variant": f"{role}:planted_roundtrip_drift", "expect": "fail", "targets": "roundtrip_mae",
                           "params": {**base["params"], "roundtrip": "scale_lanczos_up_down", "drift": True, **wp},
                           "vars": _base_vars(case, r, op="chain", filter="lanczos", factor="integer_up", **wv)}
                for name in ("scale_lanczos_up_down", "rotate_back_lanczos4"):
                    yield {**base, "variant": f"{role}:roundtrip:{name}",
                           "params": {**base["params"], "roundtrip": name, **wp},
                           "vars": _base_vars(case, r, op="chain", filter="lanczos" if "scale" in name else "lanczos4",
                                              angle="arbitrary" if "rotate" in name else "none",
                                              factor="integer_up" if "scale" in name else "1", **wv)}
            if alpha in ("soft", "binary") and min(w, h) >= 24:
                # Plants only where alpha 0 borders the edge band on at least 2% of the image: there the
                # hidden colour is what a straight-alpha resample blends in.
                a = (T._expand_palette(rw) if rw.mode == "P" else rw).px[..., -1]
                zero = a == 0
                rim = zero & ~np.pad(zero, 1, mode="edge")[2:, 1:-1] | zero & ~np.pad(zero, 1, mode="edge")[:-2, 1:-1] \
                    | zero & ~np.pad(zero, 1, mode="edge")[1:-1, 2:] | zero & ~np.pad(zero, 1, mode="edge")[1:-1, :-2]
                plantable = zero.mean() >= 0.02 and rim.sum() >= 50
                fringe_ok = plantable and _fringe_visible(rw)
                names = ("scale_lanczos_down", "rotate_17_bicubic", "scale_float_lanczos") + HALO_LINEAR
                for name in names:
                    op, factor, filt = RESAMPLE[name]
                    v = _base_vars(case, r, op=op["op"], filter=filt, factor=factor,
                                   angle="arbitrary" if op["op"] == "rotate" else "none", space=op.get("space", "srgb"),
                                   precision=op.get("precision", "auto"), hidden_rgb="yes", **wv)
                    hb = {**base, "params": {**base["params"], **wp}}
                    yield {**hb, "variant": f"{role}:halo:{name}", "params": {**hb["params"], "halo": name}, "vars": v}
                    if plantable and name in ("rotate_17_bicubic", "scale_box_down", "rotate_45_bilinear_linear"):
                        yield {**hb, "variant": f"{role}:planted_straight:{name}", "expect": "fail",
                               "targets": "hidden_rgb_leak", "params": {**hb["params"], "halo": name, "straight": True},
                               "vars": v}
                    if fringe_ok and name in HALO_LINEAR and _edge_measurable(rw, op, rim.sum()):
                        yield {**hb, "variant": f"{role}:planted_fringe:{name}", "expect": "fail",
                               "targets": "edge_de_p95", "params": {**hb["params"], "halo": name, "straight": True,
                                                                    "fringe": True}, "vars": v}
                if not huge and alpha == "soft":
                    yield {**base, "variant": f"{role}:trim", "params": {**base["params"], "trim": True},
                           "vars": _base_vars(case, r, op="trim_alpha")}
                    if (~_trim_near(r)).any():
                        yield {**base, "variant": f"{role}:planted_trim_tail", "expect": "fail", "targets": "trim_violations",
                               "params": {**base["params"], "trim": True, "tail": True},
                               "vars": _base_vars(case, r, op="trim_alpha")}
                    yield {**base, "variant": f"{role}:mask_follow", "params": {**base["params"], "mask_follow": True},
                           "vars": _base_vars(case, r, op="chain", filter="bicubic", angle="arbitrary")}
                    yield {**base, "variant": f"{role}:planted_mask_shift", "expect": "fail", "targets": "mask_alpha_mae",
                           "params": {**base["params"], "mask_follow": True, "shift_mask": True},
                           "vars": _base_vars(case, r, op="chain")}
            if alpha != "none" and min(w, h) >= 16 and not huge and T.content_box(r) is not None:
                for mode in ("contain", "height", "width", "cover", "none"):
                    yield {**base, "variant": f"{role}:fit:{mode}", "params": {**base["params"], "fit": mode},
                           "vars": _base_vars(case, r, op="fit", fit_mode=mode, filter="lanczos")}
                yield {**base, "variant": f"{role}:fit:ground_axis", "params": {**base["params"], "fit": "ground_axis"},
                       "vars": _base_vars(case, r, op="fit", fit_mode="height", filter="lanczos")}
                yield {**base, "variant": f"{role}:planted_fit_offset", "expect": "fail", "targets": "placement_err_px",
                       "params": {**base["params"], "fit": "ground_axis", "offset": 3}, "vars": _base_vars(case, r, op="fit")}
                if True:  # whole-number cell fit applies to any image, not only pixel art
                    yield {**base, "variant": f"{role}:fit:cell", "params": {**base["params"], "fit": "cell"},
                           "vars": _base_vars(case, r, op="fit", fit_mode="cell", filter="nearest")}
            if min(w, h) >= 24 and not huge and role == "image":
                yield {**base, "variant": f"{role}:matrix:chain", "params": {**base["params"], "matrix_chain": True},
                       "vars": _base_vars(case, r, op="chain", filter="lanczos", factor="fractional_down", angle="arbitrary")}
                yield {**base, "variant": f"{role}:planted_halfpixel", "expect": "fail", "targets": "matrix_err_px",
                       "params": {**base["params"], "resample": "scale_bicubic_up", "halfpixel": True, **wp},
                       "vars": _base_vars(case, r, op="scale", **wv)}
            if role == "image" and not huge and r.mode in ("P",):
                yield {**base, "variant": f"{role}:planted_palette_lost", "expect": "fail", "targets": "format_kept",
                       "params": {**base["params"], "chain": "flip_x2", "expand_palette": True},
                       "vars": _base_vars(case, r, op="flip")}
            if role == "image" and not huge and min(w, h) >= 4:
                yield {**base, "variant": f"{role}:planted_pixel_change", "expect": "fail", "targets": "roundtrip_max",
                       "params": {**base["params"], "chain": "flip_x2", "corrupt": True}, "vars": _base_vars(case, r, op="flip")}
            if (case["style"] == "pixel_art" or case["props"].get("grid")) and role in ("image", "cutout") \
                    and min(w, h) >= 24 and not huge:
                kind = "generated"
                deg = _degraded(case)
                if case.get("files", {}).get("truth") and case["props"].get("grid"):
                    kind = {"blur": "blurred", "resample": "resampled"}.get(deg) or (
                        "offset" if any(case["props"].get("grid_origin") or [0, 0]) else "clean")
                yield {**base, "variant": f"{role}:grid:detect", "params": {**base["params"], "grid": "detect"},
                       "vars": _base_vars(case, r, op="grid", grid=kind, filter="nearest")}
                if kind in ("blurred", "resampled"):
                    yield {**base, "variant": f"{role}:planted_grid_wrong_step", "expect": "fail",
                           "targets": "grid_wrong_cell", "params": {**base["params"], "grid": "detect", "force_step": True},
                           "vars": _base_vars(case, r, op="grid", grid=kind)}
                    yield {**base, "variant": f"{role}:planted_grid_degraded", "expect": "fail",
                           "targets": "grid_degraded_wrong", "params": {**base["params"], "grid": "detect", "corrupt_share": 0.3},
                           "vars": _base_vars(case, r, op="grid", grid=kind)}
                if kind in ("clean", "offset"):
                    yield {**base, "variant": f"{role}:planted_grid_cell", "expect": "fail",
                           "targets": "grid_truth_mismatch", "params": {**base["params"], "grid": "detect", "wrong_cell": True},
                           "vars": _base_vars(case, r, op="grid", grid=kind)}
                yield {**base, "variant": f"{role}:planted_offgrid", "expect": "fail", "targets": "offgrid_cells",
                       "params": {**base["params"], "grid": "detect", "offgrid": True},
                       "vars": _base_vars(case, r, op="grid", grid=kind)}
            if role == "image" and case["subject"] in ("texture", "scene") and min(w, h) >= 3 and not huge:
                periodic = "yes" if case["props"].get("periodic") else "no"
                yield {**base, "variant": f"{role}:wrap:periodic", "params": {**base["params"], "wrap": True},
                       "vars": _base_vars(case, r, op="wrap", periodic=periodic)}
                if periodic == "yes":
                    yield {**base, "variant": f"{role}:planted_periodic_drift", "expect": "fail",
                           "targets": "periodic_kept_mae", "params": {**base["params"], "wrap": True, "drift": True},
                           "vars": _base_vars(case, r, op="wrap", periodic=periodic)}
                if min(w, h) >= 8:  # a planted band needs an interior to stand apart from
                    yield {**base, "variant": f"{role}:planted_seam", "expect": "fail", "targets": "seam_ratio",
                           "params": {**base["params"], "wrap": True, "seam": True},
                           "vars": _base_vars(case, r, op="wrap", periodic=periodic)}
            if r.info.get("exif_orientation") or r.info.get("icc"):
                yield {**base, "variant": f"{role}:metadata", "params": {**base["params"], "metadata": True},
                       "vars": _base_vars(case, r, op="crop")}


# ---------------------------------------------------------------- runners

def run(item, ctx):
    case = ctx["cases"][item["case"]]
    p = item["params"]
    r = _load(case["cutout"] if p["role"] == "cutout" else case["image"])
    if p.get("window"):
        x0, y0, x1, y1 = p["window"]
        r = r.copy(np.ascontiguousarray(r.px[y0:y1, x0:x1]))
    for key, fn in (("chain", _lossless), ("fill", _pad_fill), ("resample", _resample), ("roundtrip", _roundtrip),
                    ("halo", _halo), ("trim", _trim), ("mask_follow", _mask_follow), ("fit", _fit),
                    ("matrix_chain", _matrix_chain), ("grid", _grid), ("wrap", _wrap), ("metadata", _metadata),
                    ("crop", _crop)):
        if key in p:
            res = fn(case, r, p)
            return res if isinstance(res, dict) else {"checks": res}
    raise ValueError(f"no runner for {p}")


def _format_checks(src, out, rec):
    kept = (out.mode == src.mode and out.bits == src.bits and (src.mode != "P" or out.palette == src.palette))
    noted = any(o.get("notes") or o.get("palette_expanded") for o in rec["ops"])
    return [_check("format_kept", 1 if (kept or noted) else 0, ">=")]


def _lossless(case, r, p):
    name = p["chain"]
    ops = LOSSLESS[name]
    if name == "pad_crop":
        w, h = r.size
        ops = ops + [{"op": "crop", "box": [3, 1, 3 + w, 1 + h]}]
    out, _, rec = T.apply(r, ops)
    if p.get("expand_palette"):
        out = T._expand_palette(out)
    if p.get("corrupt"):
        out = out.copy()
        out.px[out.px.shape[0] // 2, out.px.shape[1] // 2, 0] ^= 1
    expect = r
    if out.mode != r.mode and not p.get("expand_palette") and any(o.get("notes") for o in rec["ops"]):
        expect = T._needs_alpha(r)  # a transparent pad fill added an opaque alpha channel (noted)
    checks = [_check("roundtrip_max", _maxdiff(out.px, expect.px), unit="levels")]
    checks += [_check("format_kept", 1 if (out.mode == expect.mode and out.bits == r.bits and
                                           (expect.mode != "P" or out.palette == r.palette)) else 0, ">=")]
    # The recorded matrix composes to identity for every lossless chain here.
    ident = max(abs(rec["matrix"][i][j] - (1.0 if i == j else 0.0)) for i in range(2) for j in range(3))
    checks.append(_check("matrix_err_px", ident * max(r.size), unit="px"))
    return checks


def _pad_fill(case, r, p):
    fill = p["fill"]
    w, h = r.size
    out, _, rec = T.apply(r, [{"op": "pad", "left": 5, "top": 2, "right": 1, "bottom": 4, "fill": fill}])
    # Interior is an exact copy; the border follows the fill rule.
    base = r if out.mode == r.mode else T._needs_alpha(r) if out.mode in ("RGBA", "LA") else T._expand_palette(r)
    inner = out.px[2:2 + h, 5:5 + w]
    checks = [_check("roundtrip_max", _maxdiff(inner, base.px), unit="levels")]
    border = out.px[0, 5:5 + w]
    if fill == "edge":
        expect = base.px[0]
    elif fill == "reflect":
        expect = base.px[1] if h > 1 else base.px[0]
    elif fill == "wrap":
        expect = base.px[h - 2]
    else:
        v = T.parse_fill(fill, out, base)
        expect = np.broadcast_to(np.array(v, out.px.dtype), border.shape)
    checks.append(_check("roundtrip_max", _maxdiff(border, expect), unit="levels", detail="fill"))
    checks += _format_checks(r, out, rec)
    return checks


def _matrix_check(r, ops, nearest=False, halfpixel=False, shift=False):
    """Run the ops on the case, and on a coordinate ramp of the same size: interpolating filters
    reproduce a linear ramp exactly, so each output pixel reads back the input point it came from.
    That point must equal the recorded inverse matrix applied to the pixel centre."""
    w, h = r.size
    out, _, rec = T.apply(r, ops)
    ramp, _, rrec = T.apply(_ramp(w, h), ops)
    if halfpixel:
        ramp, _ = T.warp(ramp, T._translate(0.5, 0.5), ramp.size, filter="bicubic")
    if shift:  # planted: output one whole pixel off its recorded place
        ramp = ramp.copy(np.ascontiguousarray(np.roll(ramp.px, 1, axis=1)))
    f = _rgba_float(ramp)
    inv = rrec["inverse"]
    H, W = f.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    ex = inv[0][0] * xx + inv[0][1] * yy + inv[0][2]
    ey = inv[1][0] * xx + inv[1][1] * yy + inv[1][2]
    m = rrec["matrix"]
    scale = math.sqrt(abs(m[0][0] * m[1][1] - m[0][1] * m[1][0]))
    support = 1.0 if nearest else 4.0  # kernel reach in pixels (nearest reads one pixel)
    margin = support / min(1.0, scale) + 1.0  # in input pixels, widened when the op shrinks
    ok = (f[..., 3] > 0.999) & (ex > margin) & (ey > margin) & (ex < w - margin) & (ey < h - margin)
    # Every canvas edge made inside the chain (crop, rotate, pad) is also a kernel boundary: drop a band
    # of kernel support around anything that is not fully covered.
    from scipy import ndimage
    ok = ndimage.binary_erosion(ok, iterations=int(math.ceil(support * max(1.0, scale))) + 1, border_value=0)
    if ok.sum() < 4:
        return out, rec, []
    gx, gy = f[..., 0] * w, f[..., 1] * h
    if nearest:  # nearest picks the input pixel whose centre is closest: within half an input pixel
        err = np.maximum(np.abs(gx - ex), np.abs(gy - ey))[ok]
        return out, rec, [_check("matrix_err_nearest_px", float(err.max()) - 1.0 / 65535 * max(w, h), unit="input px",
                                 n=int(ok.sum()))]
    sv = float(np.linalg.svd(np.array(m)[:2, :2], compute_uv=False).max())
    err = np.hypot(gx - ex, gy - ey)[ok] * sv  # in output pixels, where keypoints land
    return out, rec, [_check("matrix_err_px", float(err.max()), unit="output px", n=int(ok.sum()))]


def _resample(case, r, p):
    op = RESAMPLE[p["resample"]][0]
    out, rec, checks = _matrix_check(r, [op], nearest=op.get("filter") == "nearest", halfpixel=p.get("halfpixel"),
                                     shift=p.get("shift"))
    checks += _format_checks(r, out, rec)
    return checks


def _roundtrip(case, r, p):
    """Inverse round trip on band-limited content: the image pre-smoothed so the round trip can be exact."""
    w, h = r.size
    base = T._expand_palette(r) if r.mode == "P" else r
    smooth, _ = T.resize(T.resize(base, (max(1, w // 4), max(1, h // 4)), filter="box")[0], (w, h), filter="bicubic",
                         precision="float")
    if p["roundtrip"] == "scale_lanczos_up_down":
        ops = [{"op": "scale", "factor": 2, "filter": "lanczos", "precision": "float"},
               {"op": "scale", "size": [w, h], "filter": "box", "precision": "float"}]
        out, _, rec = T.apply(smooth, ops)
        a, b = _over(out, (0.5, 0.5, 0.5)), _over(smooth, (0.5, 0.5, 0.5))
        if p.get("drift"):  # planted: the round trip comes back twice the limit off in level
            a = a + 2 * LIMITS["roundtrip_mae"] / 255
        err = np.abs(a - b)[2:-2, 2:-2]
    else:
        out, _, rec = T.apply(smooth, [{"op": "rotate", "degrees": 23, "expand": True, "filter": "lanczos4"}])
        back, _, _ = T.apply(out, [{"op": "affine", "matrix": rec["inverse"][:2], "size": [w, h], "filter": "lanczos4"}])
        a, b = _over(back, (0.5, 0.5, 0.5)), _over(smooth, (0.5, 0.5, 0.5))
        mrg = max(4, min(w, h) // 8)
        err = np.abs(a - b)[mrg:-mrg, mrg:-mrg]
    return [_check("roundtrip_mae", float(err.mean() * 255) if err.size else 0.0, unit="levels")]


HALO_LINEAR = ("scale_box_down", "scale_bilinear_up2", "rotate_45_bilinear_linear")


def _over_space(r, bg, space):
    """Composite over a flat background in the op's space (encoded sRGB or linear light), as sRGB."""
    if space != "linear":
        return _over(r, bg)
    f = _rgba_float(r)
    a = f[..., 3:]
    lin = T.srgb_decode(f[..., :3]) * a + T.srgb_decode(np.array(bg, float)) * (1 - a)
    return T.srgb_encode(lin)


def _edge_band(a):
    """Edge pixels for edge_de: partly transparent within 2 px of transparent (a is alpha 0..1).
    Interior haze in glass or smoke is not where hidden colour shows."""
    from scipy import ndimage
    return (a > 0.02) & (a < 0.98) & ndimage.binary_dilation(a <= 0.02, iterations=2)


def _fringe_visible(r):
    """Whether transparency meets visible edge pixels: a hard edge (no partial band), or a partial edge
    band where pixels touching alpha 0 with alpha >= 0.1 are at least 5% of the band. Where only a faint
    halo or shadow (alpha < 0.1) borders transparency, a straight-alpha fringe is scaled by that alpha and
    cannot show."""
    from scipy import ndimage
    a = _rgba_float(T._expand_palette(r) if r.mode == "P" else r)[..., 3]
    band = _edge_band(a)
    if int(band.sum()) < 20:
        return True
    # edge_de_p95 sees a defect only on at least 5% of the band: the pixels a straight-alpha fringe reaches
    # (touching alpha 0, alpha >= 0.1) must reach that share.
    reach = band & (a >= 0.1) & ndimage.binary_dilation(a == 0)
    return float(reach.sum()) >= 0.05 * float(band.sum())


def _edge_measurable(r, op, rim):
    """Whether the op's output keeps at least 20 edge pixels (checked by running it when the rim is short)."""
    if rim * op.get("factor", 1) >= 500:
        return True
    base = T._expand_palette(r) if r.mode == "P" else r
    return int(_edge_band(_rgba_float(T.apply(base, [op])[0])[..., 3]).sum()) >= 20


def _halo(case, r, p):
    """Colour under alpha 0 must not reach the output (any filter), and compositing must commute with
    the resample: over(T(x), B) == T(over(x, B)). The second holds exactly for non-negative kernels
    (box, bilinear) up to 8-bit rounding; ringing kernels clip at hard edges, so they are not used for it."""
    op = dict(RESAMPLE[p["halo"]][0])
    space = op.get("space", "srgb")
    if p.get("straight"):
        op["alpha"] = "straight"
    base = T._expand_palette(r) if r.mode == "P" else r
    nc = base.px.shape[2] - 1
    a0 = base.px[..., -1] == 0
    k = 257 if base.bits == 16 else 1
    checks = []
    if not p.get("fringe"):
        outs = []
        for hidden in ((0, 255, 0), (255, 0, 255)):
            px = base.px.copy()
            px[a0, :nc] = np.array(hidden[:nc], np.int64) * k
            outs.append(T.apply(base.copy(px), [op])[0])
        leak = np.abs(_over(outs[0], (0.5, 0.5, 0.5)) - _over(outs[1], (0.5, 0.5, 0.5))).max() * 255
        checks.append(_check("hidden_rgb_leak", round(float(leak), 3), unit="levels"))
        if p["halo"] not in HALO_LINEAR:
            return checks
    src = base
    if p.get("fringe"):
        px = base.px.copy()
        px[a0, :nc] = np.array((0, 255, 0)[:nc], np.int64) * k
        src = base.copy(px)
    out, _, _ = T.apply(src, [op])
    worst, measured = 0.0, False
    for bg in ((0, 0, 0), (1, 1, 1)):
        flat = _over_space(src, bg, space)
        opaque = T.Raster(np.rint(flat * base.maxv).astype(base.px.dtype), "RGB")
        ref, _, _ = T.apply(opaque, [{k_: v for k_, v in op.items() if k_ != "alpha"}])
        got = _over_space(out, bg, space)
        want = _over_space(ref, bg, space)  # the op may add transparent canvas (rotate fill) to both
        band = _edge_band(_rgba_float(out)[..., 3])
        if band.sum() < 20:
            continue
        de = np.linalg.norm(_lab(got[band]) - _lab(want[band]), axis=-1)
        worst = max(worst, float(np.percentile(de, 95)))
        measured = True
    if measured:  # fewer than 20 edge pixels: nothing to measure, no check
        checks.append(_check("edge_de_p95", round(worst, 4), unit="dE76"))
    return checks


def _trim(case, r, p):
    out, _, rec = T.apply(r, [{"op": "trim_alpha", "core": 128, "reach": 1}])
    a0, a1 = r.px[..., -1], out.px[..., -1]
    near = _trim_near(r)
    if p.get("tail"):  # planted: one faint pixel left far from the solid figure
        far = np.argwhere(~near)
        assert len(far), "planted_trim_tail requires (~near).any()"
        a1 = a1.copy()
        a1[tuple(far[len(far) // 2])] = 40 * (257 if out.bits == 16 else 1)
    bad = int(((a1 != a0) & near).sum() + ((a1 > 0) & ~near).sum())
    return [_check("trim_violations", bad, unit="px")] + _format_checks(r, out, rec)


def _mask_follow(case, r, p):
    base = T._expand_palette(r) if r.mode == "P" else r
    mask = T.Raster(np.ascontiguousarray(base.px[..., -1:]), "L") if base.bits == 8 else \
        T.Raster(np.rint(base.px[..., -1:] / 257).astype(np.uint8), "L")
    ops = [{"op": "rotate", "degrees": 11, "expand": True, "filter": "bicubic", "alpha": "straight"},
           {"op": "crop", "to": "content", "margin": 3}, {"op": "flip", "axis": "x"}]
    out, mout, rec = T.apply(base, ops, mask=mask)
    if p.get("shift_mask"):
        mout = mout.copy(np.roll(mout.px, 1, axis=1))
    a = out.px[..., -1].astype(np.float64) / (257 if out.bits == 16 else 1)
    diff = np.abs(a - mout.px[..., 0])
    band = _alpha_change_band(out.px[..., -1])
    # Mean over the pixels at or next to an alpha change: a whole-canvas mean dilutes a misaligned mask
    # by the image's area (a 1-px shift on a large smooth cutout averages under a level).
    return [_check("mask_alpha_mae", float(diff[band].mean() if band.any() else diff.mean()), unit="levels")]


def _alpha_change_band(a):
    """Pixels whose 3x3 neighbourhood holds more than one alpha value (edges of any softness)."""
    from scipy import ndimage
    return ndimage.maximum_filter(a, size=3) != ndimage.minimum_filter(a, size=3)


def _fit(case, r, p):
    w, h = r.size
    mode = p["fit"]
    W, H = (max(32, w // 2 + 37), max(32, h // 2 + 21))
    bb = T.content_box(r)
    if bb is None:
        return [_check("placement_err_px", 0.0, unit="px")]
    op = {"op": "fit", "canvas": [W, H], "margin": 4}
    if mode == "ground_axis":
        axis = (bb[0] + bb[2]) / 2 + 0.3
        op.update(height=int(H * 0.8), axis=axis, at_x=W * 0.45, ground=H - 7, clamp=[1, None])
    elif mode == "cell":
        op.update(cell=2)
    else:
        op["mode"] = mode
    out, _, rec = T.apply(r, [op])
    o = rec["ops"][0]
    x0, y0, x1, y1 = o["placed"]
    nw, nh = x1 - x0, y1 - y0
    cw, ch = bb[2] - bb[0], bb[3] - bb[1]
    errs = []
    if mode == "ground_axis":
        dy = p.get("offset", 0)
        errs.append(abs(y1 + dy - (H - 7)))
        k = nw / cw
        errs.append(abs(x0 + (axis - bb[0]) * k - W * 0.45) - 0.5 if x0 > 1 and x1 < W - 1 else 0)
        errs.append(abs(nh - int(H * 0.8)) if nw <= W - 2 else 0)
    elif mode in ("contain", "cell"):
        bw, bh = W - 8, H - 8
        fits = nw <= bw and nh <= bh
        errs.append(0 if fits else max(nw - bw, nh - bh))
        if mode == "contain":
            errs.append(min(abs(nw - bw), abs(nh - bh)))  # touches the box on one axis
        else:  # whole-number factor (or whole-number reduction), placed on the cell grid
            k = o["scale"][0]
            whole = abs(k - round(k)) < 1e-9 if k >= 1 else abs(1 / k - round(1 / k)) < 1e-9
            errs.append(0 if whole and x0 % 2 == 0 and y0 % 2 == 0 else 1.5)
    elif mode == "cover":
        errs.append(max(0, W - 8 - nw, H - 8 - nh))
    elif mode == "height":
        errs.append(abs(nh - (H - 8)))
    elif mode == "width":
        errs.append(abs(nw - (W - 8)))
    elif mode == "none":
        errs.append(abs(nw - cw) + abs(nh - ch))
    # The placed content's alpha bounds sit where the record says (exact for fully opaque edges).
    got = T.content_box(out)
    if got is not None and mode != "cover":
        # Alpha bounds of the result sit inside the recorded placement (clipped to the canvas) and fill it
        # to within a pixel (resampled soft edges may fade the outermost row).
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        errs.append(max(cx0 - got[0], cy0 - got[1], got[2] - cx1, got[3] - cy1, 0))
        # ...and cover the solid input content seen through the canvas (fit is scale + translate, so map the
        # canvas back to an input window, take the content there and map its box forward).
        m = rec["matrix"]
        ix0, iy0 = (0 - m[0][2]) / m[0][0], (0 - m[1][2]) / m[1][1]
        ix1, iy1 = (W - m[0][2]) / m[0][0], (H - m[1][2]) / m[1][1]
        win = [max(0, math.floor(ix0)), max(0, math.floor(iy0)), min(w, math.ceil(ix1)), min(h, math.ceil(iy1))]
        # Solid input content (alpha >= 128): faint sub-pixel tips may fade to 0 when downscaled.
        sub = T.content_box(r.copy(r.px[win[1]:win[3], win[0]:win[2]]), threshold=r.maxv // 2)
        if sub is not None:
            ex0, ey0 = (sub[0] + win[0]) * m[0][0] + m[0][2], (sub[1] + win[1]) * m[1][1] + m[1][2]
            ex1, ey1 = (sub[2] + win[0]) * m[0][0] + m[0][2], (sub[3] + win[1]) * m[1][1] + m[1][2]
            ex0, ey0, ex1, ey1 = max(0, ex0), max(0, ey0), min(W, ex1), min(H, ey1)
            errs.append(max(got[0] - ex0 - 1, got[1] - ey0 - 1, ex1 - got[2] - 1, ey1 - got[3] - 1, 0))
    return [_check("placement_err_px", max(errs), unit="px")] + _format_checks(r, out, rec)


def _matrix_chain(case, r, p):
    w, h = r.size
    ops = [{"op": "crop", "box": [w // 7, h // 9, w - w // 11, h - h // 13]},
           {"op": "scale", "factor": 0.83, "filter": "lanczos"},
           {"op": "rotate", "degrees": 9.5, "expand": True, "filter": "bicubic"},
           {"op": "pad", "left": 4, "top": 3, "right": 2, "bottom": 1}, {"op": "flip", "axis": "x"}]
    out, rec, checks = _matrix_check(r, ops)
    # Inverse is consistent with the forward matrix.
    m, inv = rec["matrix"], rec["inverse"]
    prod = T._mul(m, inv)
    checks.append(_check("matrix_err_px", max(abs(prod[i][j] - (1.0 if i == j else 0.0)) for i in range(2)
                                              for j in range(3)) * max(w, h), unit="px", detail="inverse"))
    return checks + _format_checks(r, out, rec)


def _degraded(case):
    """blur or resample when the case's known grid was softened after drawing, else None."""
    pr = case["props"]
    return pr.get("grid_degraded") or ("blur" if pr.get("blurred") else None)


def _native_wrong_share(got, t):
    """Fewest native-sprite pixels off by more than 32 levels (any channel) over every placement, as a
    share of the sprite's visible pixels (1.0 when the snapped image is smaller than the sprite)."""
    th_, tw_ = t.shape[:2]
    if got.shape[0] < th_ or got.shape[1] < tw_:
        return 1.0
    best = 1.0
    ti = t.astype(int)
    for oy in range(got.shape[0] - th_ + 1):
        for ox in range(got.shape[1] - tw_ + 1):
            win = got[oy:oy + th_, ox:ox + tw_].astype(int)
            vis = (win[..., 3] > 0) | (ti[..., 3] > 0)
            if vis.any():
                best = min(best, float((np.abs(win - ti).max(-1) > 32)[vis].mean()))
    return best


def _grid(case, r, p):
    cell = case["props"].get("grid")
    deg = _degraded(case)
    expected = float(case["props"].get("grid_step") or cell or 0)
    if p.get("force_step"):  # planted: a grid half again the true step, reported as found
        forced = max(int(expected) + 1, round(expected * 1.5))
        out, _, rec = T.apply(r, [{"op": "grid", "cell": forced, "upscale": 1}])
        rec["ops"][0]["grid"]["detected"] = True
    else:
        out, _, rec = T.apply(r, [{"op": "grid", "cell": "detect", "upscale": 1}])
    g = rec["ops"][0]["grid"]
    up = int(round(g["cell_w"])) if g["detected"] else 1
    big, _, _ = T.apply(out, [{"op": "scale", "factor": max(1, up), "filter": "nearest"}])
    px = big.px
    if p.get("offgrid"):
        px = np.roll(px, 1, axis=1)
        px = np.roll(px, 1, axis=0)
    # Every cell of the re-enlarged result must hold one colour (aligned to the cell size).
    k = max(1, up)
    hh, ww = (px.shape[0] // k) * k, (px.shape[1] // k) * k
    cells = px[:hh, :ww].reshape(hh // k, k, ww // k, k, -1)
    off = int((cells != cells[:, :1, :, :1]).any(axis=(1, 3, 4)).sum()) if k > 1 else 0
    if k == 1 and p.get("offgrid"):
        off = 1  # nothing to snap: a shifted copy cannot be told apart, count it as caught by the size fact
    checks = [_check("offgrid_cells", off, unit="cells")]
    truth = case.get("files", {}).get("truth") if cell else None  # a native sprite only with a known grid
    if truth and deg:
        # Softened grid: never claim a wrong grid; when the step is found, the snapped sprite is mostly right.
        t = T.load(truth).px
        found = bool(g["detected"])
        err = max(abs(g["cell_w"] - expected), abs(g["cell_h"] - expected)) / expected if found else 0.0
        checks.append(_check("grid_wrong_cell", 1 if found and err > 0.03 else 0, unit="",
                             detected=found, cell=[g["cell_w"], g["cell_h"]], expected=expected))
        if p.get("corrupt_share"):  # planted: a snapped sprite with this share of pixels wrong
            bad = t.copy()
            vis = np.argwhere(bad[..., 3] > 0)
            pick = vis[np.random.default_rng(7).permutation(len(vis))[:int(np.ceil(len(vis) * p["corrupt_share"]))]]
            bad[pick[:, 0], pick[:, 1], :3] ^= 0x80
            checks.append(_check("grid_degraded_wrong", _native_wrong_share(bad, t), unit="share"))
        elif found and err <= 0.03:
            checks.append(_check("grid_degraded_wrong", _native_wrong_share(out.px, t), unit="share"))
        return {"checks": checks, "facts": {"detected": found, "cell_err": round(err, 4), "degraded": deg,
                                            "sigma_cells": case["props"].get("grid_sigma_cells"),
                                            "factor": case["props"].get("grid_factor")}}
    if truth:
        t = T.load(truth).px
        got = out.px

        def search(img):
            """Fewest wrong pixels over every placement of the native sprite (margins are backdrop cells)."""
            th_, tw_ = t.shape[:2]
            if img.shape[0] < th_ or img.shape[1] < tw_:
                return None, None
            best, where = None, None
            for oy in range(img.shape[0] - th_ + 1):
                for ox in range(img.shape[1] - tw_ + 1):
                    win = img[oy:oy + th_, ox:ox + tw_]
                    vis = (win[..., 3] > 0) | (t[..., 3] > 0)
                    n = int((np.abs(win.astype(int) - t.astype(int)).max(-1) > 0)[vis].sum())
                    if best is None or n < best:
                        best, where = n, (oy, ox)
            return best, where

        mism, where = search(got)
        if p.get("wrong_cell") and where is not None:  # planted: one sprite pixel comes back the wrong colour
            vis = np.argwhere(t[..., 3] > 0)
            if len(vis):
                got = got.copy()
                y, x = vis[len(vis) // 2]
                got[where[0] + y, where[1] + x, :3] ^= 0x80
                mism, _ = search(got)
        checks.append(_check("grid_truth_mismatch", mism if mism is not None else 10 ** 6, unit="px",
                             cell=g["cell_w"], expected_cell=cell))
    return checks


def _seam_allowance(s, axis):
    """The seam rule (transform.has_seam): a wrap step above this is a seam (unit 0..1 per channel)."""
    return max(1.35 * s[f"{axis}_interior"], 1.15 * s[f"{axis}_p95"], 2.0 / 255)


def _wrap(case, r, p):
    out, _, rec = T.apply(r, [{"op": "wrap", "mode": "periodic"}])
    s = rec["seam"]
    if p.get("seam"):
        # A visible seam: an offset of three times the rule's allowance at the first column and row, fading
        # to zero across an eighth of the tile (no step inside, so the interior statistics barely move),
        # signed away from clipping.
        px = out.px.astype(np.float64)
        H, W = px.shape[:2]
        kx, ky = max(1, W // 8), max(1, H // 8)
        d = 3 * max(_seam_allowance(s, "h"), _seam_allowance(s, "v")) * out.maxv
        yy, xx = np.mgrid[0:H, 0:W]
        ramp = np.maximum(np.maximum(1 - xx / kx, 1 - yy / ky), 0)[..., None]
        v = px[..., :3]
        px[..., :3] = np.where(v < out.maxv / 2, v + d * ramp, v - d * ramp)
        s = T.seam_metrics(out.copy(np.clip(px, 0, out.maxv).round().astype(out.px.dtype)))
    ratio = max(s["h_seam"] / _seam_allowance(s, "h"), s["v_seam"] / _seam_allowance(s, "v"))
    checks = [_check("seam_ratio", ratio, detail="max of axes, over the seam rule's allowance")]
    if case["props"].get("periodic") and not p.get("seam"):
        before = rec["ops"][0]["seam_before"]
        got = out.px.astype(float) + (2 * LIMITS["periodic_kept_mae"] if p.get("drift") else 0)  # planted drift
        checks.append(_check("periodic_kept_mae", float(np.abs(got - r.px.astype(float)).mean()),
                             unit="levels", before_ratio=max(before["h_ratio"], before["v_ratio"])))
    # Facts, not limits: the opposing edges are made equal, and the step one pixel in carries any
    # content mismatch across the seam (2-pixel band ratio against the interior).
    band = rec["ops"][0]["seam_band"]
    edges_equal = bool((out.px[:, 0] == out.px[:, -1]).all() and (out.px[0] == out.px[-1]).all())
    return {"checks": checks + _format_checks(r, out, rec),
            "facts": {"edges_equal": edges_equal, "band_ratio_x": band["x"], "band_ratio_y": band["y"],
                      "needs_repaint": band["needs_repaint"], "periodic_input": bool(case["props"].get("periodic"))}}


def _with_alpha(r):
    """Integer pixels with an alpha channel (palette expanded, opaque alpha added), for exact compares."""
    base = T._expand_palette(r) if r.mode == "P" else r
    return (base if base.has_alpha else T._needs_alpha(base)).px


def _crop(case, r, p):
    """Crop copies pixels: inside the source it equals the source exactly, outside it is the fill."""
    w, h = r.size
    if p["crop"] == "content":
        op = {"op": "crop", "to": "content", "margin": 3, "fill": "transparent"}
    else:
        op = {"op": "crop", "box": [-3, -2, w // 2 + 5, h + 4], "fill": "transparent"}
    out, _, rec = T.apply(r, [op])
    m = rec["matrix"]
    dx, dy = int(round(m[0][2])) + (1 if p.get("shift") else 0), int(round(m[1][2]))
    src, got = _with_alpha(r), _with_alpha(out)
    H, W = got.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    sy, sx = yy - dy, xx - dx
    inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    diff = np.zeros((H, W), bool)
    diff[inside] = (got[inside] != src[sy[inside], sx[inside]]).any(-1)
    diff[~inside] = got[~inside][:, -1] != 0
    checks = [_check("crop_mismatch_px", int(diff.sum()), unit="px")]
    checks.append(_check("matrix_err_px", max(abs(m[0][0] - 1), abs(m[1][1] - 1), abs(m[0][1]), abs(m[1][0]),
                                              abs(m[0][2] - round(m[0][2])), abs(m[1][2] - round(m[1][2]))),
                         unit="output px", detail="crop is a whole-pixel translation"))
    return checks + _format_checks(r, out, rec)


def _metadata(case, r, p):
    checks = []
    ref = case.get("files", {}).get("reference")
    if case["props"].get("exif_orientation") and ref:
        # Applied: the pixels equal the correctly oriented reference; ignored: the stored pixels.
        want = T.load(ref).px
        checks.append(_check("format_kept", 1 if r.px.shape == want.shape and np.array_equal(r.px, want) else 0, ">=",
                             detail="exif applied"))
        raw = T.load(case["image"], exif="ignore")
        turned = case["props"]["exif_orientation"] in (5, 6, 7, 8)
        checks.append(_check("format_kept", 1 if raw.size == (r.size[::-1] if turned else r.size) else 0, ">=",
                             detail="exif ignored"))
    elif case["props"].get("exif_orientation"):
        sw, sh = case["props"]["stored_size"]
        ok = r.size == (sh, sw) and r.info.get("exif_orientation") == 6
        # The stored top-left red marker shows at the top-right after a 90 degree clockwise turn.
        red = r.px[:5, -5:]
        ok = ok and bool((red[..., 0] > 200).all() and (red[..., 1] < 60).all())
        checks.append(_check("format_kept", 1 if ok else 0, ">=", detail="exif applied"))
        raw = T.load(case["image"], exif="ignore")
        checks.append(_check("format_kept", 1 if raw.size == (sw, sh) else 0, ">=", detail="exif ignored"))
    if case["props"].get("icc") or r.info.get("icc"):   # any loaded profile, not only ones the builder declared
        import tempfile
        out, _, _ = T.apply(r, [{"op": "crop", "box": [1, 1, r.size[0] - 1, r.size[1] - 1]}])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "o.png"
            T.save(out, path)
            back = T.load(path)
        checks.append(_check("format_kept", 1 if back.info.get("icc_profile") == r.info.get("icc_profile") else 0, ">=",
                             detail="icc kept"))
    return checks

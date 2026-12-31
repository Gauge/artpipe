"""Planted defects for the edit bench: a known-bad edit of the clean control, made so one check should catch it.

Each plant takes the control (the ideal CPU edit of an input), damages one thing the contract promises (size, alpha,
what stays outside the named region, the instruction itself) and returns the damaged RGBA array. Severity is graded:
the mild plants sit just past what a person would reject, and the report names any check that cannot see them.
Benign variants (`BENIGN`) are not defects: they are the small differences a faithful regeneration may carry.
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

import ecases

# check -> (needs, [(name, args), ...]). `needs`: which items the plant makes sense on.
PLANTS: dict[str, list] = {
    "size_exact": [("crop_right", {"px": 6}), ("round16", {}), ("scale", {"f": 0.75}), ("crop_bottom", {"px": 17}),
                   ("pad", {"px": 9})],
    "alpha_error": [("hole", {"frac": 0.05}), ("hole", {"frac": 0.03}), ("opaque", {}), ("erode", {"px": 3}),
                    ("blur", {"sigma": 3.0})],
    "outside_changed": [("blob", {"frac": 0.05, "mode": "invert"}), ("blob", {"frac": 0.03, "mode": "shade"}),
                        ("blob", {"frac": 0.08, "mode": "invert"}), ("blob", {"frac": 0.03, "mode": "invert"}),
                        ("whole_hue", {"deg": 140})],
    "backdrop_change": [("tint", {"dl": 10, "da": 0, "db": 0}), ("tint", {"dl": 0, "da": 9, "db": -9}),
                        ("gradient", {"dl": 26}), ("noise", {"sigma": 14}), ("tint", {"dl": -9, "da": 4, "db": 4})],
    "subject_change": [("tint", {"dl": 9, "da": 0, "db": 0}), ("tint", {"dl": 0, "da": 8, "db": 8}),
                       ("tint", {"dl": -9, "da": -4, "db": 6}), ("tint", {"dl": 6, "da": 6, "db": -6}),
                       ("tint", {"dl": 0, "da": -9, "db": 9})],
    "structure_loss": [("shift", {"dx": 3, "dy": 2}), ("blur", {"sigma": 1.5}), ("smooth", {}),
                       ("warp", {"amp": 3.0}), ("shift", {"dx": 2, "dy": 0})],
    "palette_drift": [("sat", {"f": 1.45}), ("sat", {"f": 0.55}), ("posterise", {"levels": 6}),
                      ("hue_rot", {"deg": 20}), ("gamma", {"g": 1.5})],
    "edge_energy_dev": [("blur", {"sigma": 1.2}), ("sharpen", {"amount": 2.0}), ("blur", {"sigma": 1.8}),
                        ("sharpen", {"amount": 3.0}), ("blur", {"sigma": 1.0})],
    "line_weight_dev": [("thicken", {}), ("thin", {}), ("thicken", {}), ("thin", {}), ("thicken", {})],
    "flat_noise": [("gauss", {"sigma": 5.0}), ("speckle", {"frac": 0.02}), ("gauss", {"sigma": 6.0}),
                   ("mono", {"sigma": 5.0}), ("gauss", {"sigma": 8.0})],
    "blockiness": [("jpeg", {"q": 6}), ("blocks", {"amp": 5}), ("jpeg", {"q": 10}), ("blocks", {"amp": 7}),
                   ("jpeg", {"q": 14})],
    "recolour_hit": [("ignored", {}), ("half", {}), ("wrong_colour", {}), ("faint", {"w": 0.3}), ("half", {})],
    "backdrop_hit": [("ignored", {}), ("half", {}), ("wrong_colour", {}), ("faint", {"w": 0.3}), ("half", {})],
    "backdrop_flat": [("gradient", {"dl": 28}), ("noise", {"sigma": 18}), ("stripes", {}),
                      ("gradient", {"dl": 40}), ("noise", {"sigma": 28})],
}

# What a faithful regeneration may carry: faint grain and a lossy re-encode. Not a defect, so a clean control.
BENIGN = ("noise1", "jpeg92")
# A harsher round trip, reported as a sensitivity fact and kept out of the clean pool.
STRESS = ("resample90",)
# A plant must really change the pixels it targets: mean absolute RGB change over its region of at least this many
# levels, else the plant says nothing (flat areas, monochrome images) and is skipped.
MIN_DAMAGE = 3.0


def _rgb(a):
    return a[..., :3].astype(np.float32)


def _put(out, rgb, where=None):
    res = out.copy()
    v = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    if where is None:
        res[..., :3] = v
    else:
        res[..., :3][where] = v[where]
    return res


def _visible(out, region):
    return region & (out[..., 3] > 8)


def _centre(mask, rng):
    ys, xs = np.nonzero(mask)
    i = int(rng.integers(len(ys)))
    return int(xs[i]), int(ys[i])


def _disc(shape, cx, cy, area):
    r = np.sqrt(max(area, 1.0) / np.pi)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r


def _lab_shift(out, where, dl, da, db):
    lab = cv2.cvtColor(np.clip(_rgb(out) / 255.0, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
    lab[..., 0] += dl
    lab[..., 1] += da
    lab[..., 2] += db
    rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255.0
    return _put(out, rgb, where)


def _hue_rotate(out, where, deg):
    hsv = cv2.cvtColor(np.ascontiguousarray(out[..., :3]), cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + deg * 255.0 / 360.0) % 255.0
    rgb = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB_FULL)
    return _put(out, rgb.astype(np.float32), where)


def _fn_tonal(out, fn):
    """Apply fn to the colour of every visible pixel."""
    return _put(out, fn(_rgb(out)))


def benign(name: str, out: np.ndarray, rng) -> np.ndarray:
    """A clean variant of the control."""
    if name == "noise1":
        n = rng.normal(0, 1.0, out.shape[:2]).astype(np.float32)
        return _put(out, _rgb(out) + n[..., None])
    if name == "jpeg92":
        return _jpeg(out, 92)
    if name == "resample90":
        h, w = out.shape[:2]
        small = cv2.resize(out, (max(8, round(w * 0.9)), max(8, round(h * 0.9))), interpolation=cv2.INTER_AREA)
        back = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        back[..., 3] = out[..., 3]
        return back
    raise KeyError(name)


def _jpeg(out, q):
    buf = io.BytesIO()
    Image.fromarray(out[..., :3]).save(buf, "JPEG", quality=q)
    dec = np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    res = out.copy()
    res[..., :3] = dec
    return res


def _region(check: str, prep: dict, out: np.ndarray):
    reg = prep["regions"]
    vis = out[..., 3] > 8
    return {"backdrop_change": reg["backdrop_out"], "subject_change": reg["subject_out"],
            "structure_loss": reg["subject_out"]}.get(check, reg["outside"]) & vis


def apply(check: str, name: str, args: dict, out: np.ndarray, prep: dict, rng, ideal_fn=None):
    """-> (the control with one planted defect, whether the plant really changed what it targets).

    `ideal_fn(prep)` re-makes the ideal edit (for a wrong colour). A plant that changes its region by less than
    MIN_DAMAGE levels on average is reported as ineffective: such a plant says nothing about the check."""
    res = _apply(check, name, args, out, prep, rng, ideal_fn)
    if check in ("size_exact", "recolour_hit", "backdrop_hit", "backdrop_flat", "alpha_error"):
        return res, True
    region = _region(check, prep, out)
    if res.shape != out.shape or region.sum() < 100:
        return res, False
    if check == "outside_changed" and name == "blob":
        d = np.abs(res[..., :3].astype(np.float32) - out[..., :3].astype(np.float32)).max(-1)
        return res, bool((d > 48).sum() >= 0.4 * args["frac"] * region.sum())
    if check == "structure_loss" and name in ("blur", "smooth"):
        # Detail removed: a quarter of the fine-detail energy (mean |Laplacian| of the luma) must be gone.
        def detail(x):
            y = (x[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32))
            return float(np.abs(cv2.Laplacian(y, cv2.CV_32F))[region].mean())
        before = detail(out)
        return res, bool(before > 0.5 and detail(res) <= 0.75 * before)
    d = np.abs(res[..., :3].astype(np.float32) - out[..., :3].astype(np.float32)).mean(-1)
    return res, bool(d[region].mean() >= MIN_DAMAGE)


def _apply(check: str, name: str, args: dict, out: np.ndarray, prep: dict, rng, ideal_fn=None) -> np.ndarray:
    reg = prep["regions"]
    src = prep["src"]
    h, w = out.shape[:2]
    outside = _visible(out, reg["outside"])
    if check == "size_exact":
        if name == "crop_right":
            return np.ascontiguousarray(out[:, :-args["px"]])
        if name == "crop_bottom":
            return np.ascontiguousarray(out[:-args["px"]])
        if name == "pad":
            return np.pad(out, ((0, args["px"]), (0, 0), (0, 0)), mode="edge")
        if name == "scale":
            return cv2.resize(out, (round(w * args["f"]), round(h * args["f"])), interpolation=cv2.INTER_AREA)
        if name == "round16":
            nw, nh = round(w / 16) * 16, round(h / 16) * 16
            if (nw, nh) == (w, h):
                nw -= 16
            return cv2.resize(out, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    if check == "alpha_error":
        res = out.copy()
        if name == "hole":
            cx, cy = _centre(np.ones((h, w), bool), rng)
            res[..., 3][_disc((h, w), cx, cy, args["frac"] * h * w)] = 0
        elif name == "opaque":
            if (out[..., 3] == 255).all():
                cx, cy = _centre(np.ones((h, w), bool), rng)
                res[..., 3][_disc((h, w), cx, cy, 0.04 * h * w)] = 0
            else:
                res[..., 3] = 255
        elif name == "erode":
            if (out[..., 3] == 255).all():
                res[..., 3][: max(3, h // 40)] = 0
            else:
                res[..., 3] = cv2.erode(out[..., 3], ecases._disc(args["px"]))
        elif name == "blur":
            if (out[..., 3] == 255).all():
                res[..., 3][:, : max(3, w // 40)] = 128
            else:
                res[..., 3] = cv2.GaussianBlur(out[..., 3], (0, 0), args["sigma"])
        return res
    if check == "outside_changed":
        if name == "whole_hue":
            return _hue_rotate(out, outside, args["deg"])
        n_out = int(outside.sum())
        best = None
        for _ in range(12):  # a blob over flat mid-tone changes nothing: try other centres
            cx, cy = _centre(outside, rng)
            blob = _disc((h, w), cx, cy, args["frac"] * n_out) & outside
            new = 255.0 - _rgb(out) if args["mode"] == "invert" else _rgb(out) + np.where(_rgb(out).mean(-1, keepdims=True) > 128, -90.0, 90.0)
            gain = float(np.abs(new - _rgb(out)).max(-1)[blob].mean()) if blob.any() else 0.0
            if best is None or gain > best[0]:
                best = (gain, blob, new)
            if gain >= 90:
                break
        return _put(out, best[2], best[1])
    if check == "backdrop_change":
        back = reg["backdrop_out"]
        if name == "tint":
            return _lab_shift(out, back, args["dl"], args["da"], args["db"])
        if name == "gradient":
            ramp = np.linspace(-args["dl"] / 2, args["dl"] / 2, w, dtype=np.float32)[None, :].repeat(h, 0)
            lab = cv2.cvtColor(np.clip(_rgb(out) / 255.0, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
            lab[..., 0] += ramp
            return _put(out, cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255.0, back)
        if name == "noise":
            n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3.0)
            n = n / max(float(n.std()), 1e-6) * args["sigma"]
            return _put(out, _rgb(out) + n[..., None], back)
    if check == "subject_change":
        sub = reg["subject_out"] & (out[..., 3] > 8)
        if name == "tint":
            return _lab_shift(out, sub, args["dl"], args["da"], args["db"])
        if name == "hue":
            return _hue_rotate(out, sub, args["deg"])
    if check == "structure_loss":
        if name == "shift":
            m = np.float32([[1, 0, args["dx"]], [0, 1, args["dy"]]])
            res = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            res[..., 3] = out[..., 3]
            return res
        if name == "blur":
            return _put(out, cv2.GaussianBlur(_rgb(out), (0, 0), args["sigma"]))
        if name == "smooth":
            sm = cv2.bilateralFilter(np.ascontiguousarray(out[..., :3]), 9, 60, 9)
            return _put(out, cv2.bilateralFilter(sm, 9, 60, 9).astype(np.float32))
        if name == "warp":
            yy, xx = np.mgrid[:h, :w].astype(np.float32)
            period = max(24.0, min(h, w) / 6)
            dx = args["amp"] * np.sin(2 * np.pi * yy / period)
            dy = args["amp"] * np.sin(2 * np.pi * xx / period)
            res = cv2.remap(out, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            res[..., 3] = out[..., 3]
            return res
    if check == "palette_drift":
        if name == "sat":
            hsv = cv2.cvtColor(np.ascontiguousarray(out[..., :3]), cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * args["f"], 0, 255)
            return _put(out, cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB_FULL).astype(np.float32))
        if name == "posterise":
            step = 255.0 / (args["levels"] - 1)
            return _put(out, np.rint(_rgb(out) / step) * step)
        if name == "hue_rot":
            return _hue_rotate(out, None, args["deg"])
        if name == "gamma":
            return _put(out, 255.0 * (_rgb(out) / 255.0) ** args["g"])
    if check == "line_weight_dev":
        if name in ("thicken", "thin"):
            k = np.ones((3, 3), np.uint8)
            op = cv2.erode if name == "thicken" else cv2.dilate
            res = out.copy()
            res[..., :3] = op(np.ascontiguousarray(out[..., :3]), k)
            return res
    if check == "edge_energy_dev":
        if name == "blur":
            return _put(out, cv2.GaussianBlur(_rgb(out), (0, 0), args["sigma"]))
        if name == "sharpen":
            blur = cv2.GaussianBlur(_rgb(out), (0, 0), 1.2)
            return _put(out, _rgb(out) + args["amount"] * (_rgb(out) - blur))
    if check == "flat_noise":
        if name == "gauss":
            return _put(out, _rgb(out) + rng.normal(0, args["sigma"], (h, w, 3)).astype(np.float32))
        if name == "mono":
            return _put(out, _rgb(out) + rng.normal(0, args["sigma"], (h, w, 1)).astype(np.float32))
        if name == "speckle":
            m = rng.random((h, w)) < args["frac"]
            sign = np.where(rng.random((h, w)) < 0.5, -70.0, 70.0).astype(np.float32)
            return _put(out, _rgb(out) + sign[..., None], m)
    if check == "blockiness":
        if name == "jpeg":
            return _jpeg(out, args["q"])
        if name == "blocks":
            gy, gx = (h + 7) // 8, (w + 7) // 8
            off = rng.integers(-args["amp"], args["amp"] + 1, (gy, gx)).astype(np.float32)
            big = np.kron(off, np.ones((8, 8), np.float32))[:h, :w]
            return _put(out, _rgb(out) + big[..., None])
    if check in ("recolour_hit", "backdrop_hit"):
        t = reg["target"]
        if name == "ignored":
            return src.copy()
        if name == "half":
            if check == "backdrop_hit":  # left half of the backdrop edited, the right half left as it was
                cut = np.arange(w)[None, :] < w // 2
            else:
                xs = np.nonzero(t)[1]
                cut = np.arange(w)[None, :] < int(np.median(xs))
            res = src.copy()
            res[cut.repeat(h, 0)] = out[cut.repeat(h, 0)]
            return res
        if name == "faint":
            return _put(out, args["w"] * _rgb(out) + (1 - args["w"]) * _rgb(src))
        if name == "wrong_colour":
            alt = {**prep, "colour": _far_colour(prep["colour"])}
            return ideal_fn(alt)
    if check == "backdrop_flat":
        t = reg["target"]
        if name == "gradient":
            ramp = np.linspace(-args["dl"] / 2, args["dl"] / 2, w, dtype=np.float32)[None, :].repeat(h, 0)
            lab = cv2.cvtColor(np.clip(_rgb(out) / 255.0, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
            lab[..., 0] += ramp
            return _put(out, cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255.0, t)
        if name == "noise":
            n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2.0)
            n = n / max(float(n.std()), 1e-6) * args["sigma"]
            return _put(out, _rgb(out) + n[..., None], t)
        if name == "stripes":
            yy = np.arange(h)[:, None]
            band = ((yy // max(8, h // 12)) % 2).astype(np.float32) * 70.0 - 35.0
            return _put(out, _rgb(out) + np.broadcast_to(band[..., None], (h, w, 1)), t)
    raise KeyError((check, name))


def _far_colour(name: str) -> str:
    """A target colour well away from the requested hue."""
    centre = ecases.HUE_CENTRE[name]
    far = [(abs(((c - centre + 180) % 360) - 180), n) for n, c in ecases.HUE_CENTRE.items()]
    far.sort(reverse=True)
    return far[0][1]

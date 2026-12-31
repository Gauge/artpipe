"""Rendered relight answer keys: reads the `lightkeys` cases (`rendered` set) and compares a relight with their
four full re-renders each. Lights convert from the renderer's units (3.16 world units per canvas height)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

import flatlit
import light_split

WORLD = 3.16
DEPTH_UNITS = 8.0          # truth depth 0..1 spans z -4..4


def load(folder):
    """(truth Split, source RGB, [(lights, ambient, reference RGB)], relief)."""
    folder = Path(folder)
    doc = json.loads((folder / "truth.json").read_text())
    fl = json.loads((folder / "flatlit.json").read_text())
    layers = []
    exact = np.load(folder / "normals.npz")          # the maps' 8-bit normals tip cel steps over their edge
    for row in fl["layers"]:
        m = {**flatlit.load_maps(folder, row["name"]), "normal": exact[row["name"]].astype(np.float64)}
        layers.append(light_split.LayerSplit(row["name"], m["alpha"], m["albedo"], m["shading"], m["highlight"], m["normal"],
                                             m["depth"], m["residual"], None, role=row["role"], z=row["z"]))
    w, h = fl["canvas"]["width"], fl["canvas"]["height"]
    split = light_split.Split(w, h, layers, [], doc["light"], {"engine": "truth"})
    src = np.asarray(Image.open(folder / "source.png").convert("RGB"))
    px = h / WORLD
    relief = DEPTH_UNITS * px / math.hypot(w, h)
    cases = []
    for r in doc["relights"]:
        p, k = r["point"], r["key"]
        x, y, z = p["position"]
        lights = [{"direction": k["direction"], "colour": k["colour"], "intensity": k["intensity"]},
                  {"position": [x * px + w / 2, h / 2 - y * px, (z + 4) * px], "colour": p["colour"],
                   "intensity": p["intensity"], "radius": px / math.sqrt(p["falloff"]), "shadow": False}]
        cases.append((lights, r["ambient"], np.asarray(Image.open(folder / r["reference"]).convert("RGB"))))
    return split, src, cases, relief


def composite(lits):
    """Relit layers over each other, back to front, as RGB."""
    out = None
    for lit in lits:
        a = lit.rgba[..., 3:4] / 255.0
        rgb = lit.rgba[..., :3].astype(np.float64)
        out = rgb * a if out is None else rgb * a + out * (1 - a)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def de(a, b):
    from checks import colour

    return np.linalg.norm(colour.srgb_to_lab(a, scale="byte") - colour.srgb_to_lab(b, scale="byte"), axis=-1)


def colour_filter(src, ref):
    """The best a tint can do: one gain and offset per channel, fitted to the answer itself."""
    out = np.empty(src.shape)
    for c in range(3):
        k, b = np.polyfit(src[..., c].ravel().astype(float), ref[..., c].ravel().astype(float), 1)
        out[..., c] = src[..., c] * k + b
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def flip(light, split):
    """The same light from the opposite side of the picture."""
    if "direction" in light:
        x, y, z = light["direction"]
        return {**light, "direction": [-x, -y, z]}
    x, y, z = light["position"]
    return {**light, "position": [split.width - x, split.height - y, z]}


def load_case(case):
    """`load` for either family of a `relight_keys` case; the light steps come from the case."""
    folder = Path(case["files"]["truth_json"]).parent
    split, src, rows, relief = (load if case["props"]["family"] == "rendered" else load_analytic)(folder)
    bands = case["props"]["bands"]
    if bands:                                      # the renderer steps the directional light only
        rows = [([{**li, "bands": bands} if "direction" in li else li for li in lights], amb, ref)
                for lights, amb, ref in rows]
    return split, src, rows, relief


def load_analytic(folder):
    doc = json.loads((folder / "truth.json").read_text())
    data = np.load(folder / "truth.npz")
    layers = []
    for row in doc["layers"]:
        a = {k: data[f"{row['name']}|{k}"] for k in ("alpha", "albedo", "shading", "highlight", "normal")}
        h, w = a["alpha"].shape
        layers.append(light_split.LayerSplit(row["name"], a["alpha"], a["albedo"], a["shading"], a["highlight"],
                                             a["normal"].astype(np.float64), np.zeros((h, w)), np.zeros((h, w, 3)), None,
                                             role=row["role"], z=row["z"]))
    split = light_split.Split(w, h, layers, [], doc["light"], {"engine": "truth"})
    rows = [([{**r["key"], "shadow": False}], r["ambient"], np.asarray(Image.open(folder / r["reference"]).convert("RGB")))
            for r in doc["relights"]]
    return split, np.asarray(Image.open(folder / "source.png").convert("RGB")), rows, 0.0


def streaked(split, cancel=True):
    """The split with diagonal streaks in every shading map. The highlight makes up for them, so the picture is the
    same to rounding; `cancel=False` leaves them in, which is real painted darkness."""
    import copy

    out = copy.deepcopy(split)
    for l in out.layers:
        yy, xx = np.mgrid[0:split.height, 0:split.width]
        whole = light_split.recompose(l.albedo, l.shading, l.highlight).astype(np.float64)
        l.shading = np.where((((xx + yy // 3) // 9) % 3 == 0)[..., None], l.shading * 0.45, l.shading).astype(np.uint8)
        if cancel:
            l.highlight = np.clip(np.rint(whole - l.albedo * (l.shading / 255.0)), 0, 255).astype(np.uint8)
    return out


def recompose_gap(split, lits):
    """Worst step between a relit layer and albedo x shading x shadow + highlight."""
    worst = 0
    for x, l in zip(lits, split.layers):
        made = l.albedo.astype(np.float64) * (x.shading / 255.0) * (x.shadow / 255.0) + x.highlight
        gap = np.abs(np.clip(np.rint(made), 0, 255) - x.rgba[..., :3]).max(-1)[l.alpha > 0]
        worst = max(worst, int(gap.max()) if gap.size else 0)
    return worst


def _flat(split, field):
    out = None
    for l in split.layers:
        a = l.alpha[..., None] / 255.0
        v = np.asarray(getattr(l, field), np.float64)
        out = v if out is None else v * a + out * (1 - a)
    return out


def darker(picture, open_picture, share=0.97):
    lum = [light_split.luminance(light_split.to_linear(p)) for p in (picture, open_picture)]
    return lum[0] < share * lum[1]


def ground_shadow(split, picture, open_picture):
    """Ground pixels a cast shadow darkens: visible backdrop facing up, under 0.8 of its unshadowed light."""
    ground = split.layers[0].normal[..., 1] > 0.3
    for l in split.layers[1:]:
        ground &= l.alpha == 0
    lum = [light_split.luminance(light_split.to_linear(p)) for p in (picture, open_picture)]
    return ground & (lum[0] < 0.8 * lum[1])


def plain_light(split, lights, ambient):
    """(all light, directional light) per pixel, linear luminance of the front layer without shadows or gloss.
    Written against the renderer's formulas and `light_split.shade`, not `relight`, so it can judge relight."""
    h, w = split.height, split.width
    total, key = np.zeros((h, w)), np.zeros((h, w))
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    relief = DEPTH_UNITS * h / WORLD
    for l in split.layers:
        light, main = np.broadcast_to(np.asarray(ambient, np.float64), (h, w, 3)).copy(), np.zeros((h, w))
        for li in lights:
            col = np.asarray(li["colour"], np.float64)
            if "direction" in li:
                part = light_split.shade(l.normal, {"key": li, "ambient": [0, 0, 0]}, bands=li.get("bands", 0))
                main += light_split.luminance(part)
            else:
                v = np.dstack([li["position"][0] - xx, yy - li["position"][1], li["position"][2] - l.depth * relief])
                d2 = (v * v).sum(-1)
                lambert = np.clip((l.normal * v).sum(-1) / np.sqrt(d2), 0, 1)
                part = (li["intensity"] * lambert / (1 + d2 / li["radius"] ** 2))[..., None] * col
            light += part
        on = l.alpha > 127
        total, key = np.where(on, light_split.luminance(light), total), np.where(on, main, key)
    return total, key


def unjudged(split, ref, shaded, open_picture, lights, ambient):
    """Pixels where the reference shows what relight is not asked for: gloss and rim (brighter than `plain_light`
    allows), and pixels off the backdrop in a relit cast shadow, which the renderer traces on the backdrop only."""
    lum = [light_split.luminance(light_split.to_linear(p)) for p in (shaded, open_picture, ref)]
    paint = np.maximum(light_split.luminance(light_split.to_linear(_flat(split, "albedo"))), 1e-3)
    gloss = lum[2] / paint > np.minimum(plain_light(split, lights, ambient)[0], 1) * 1.08 + 0.03
    return gloss | (np.any([l.alpha > 0 for l in split.layers[1:]], axis=0) & (lum[0] < 0.97 * lum[1]))


def measure(split, src, ref, out, lits=None, open_picture=None, skip=None, shadow=None):
    """The suite's check values for `out`; `lits` adds the exact map checks, `open_picture` the shadow check.
    `skip`: pixels the reference cannot judge. `shadow`: pixels in a cast shadow, relit or true."""
    judged = np.ones(ref.shape[:2], bool) if skip is None else ~skip
    error = float(de(out, ref)[judged].mean())
    tint = float(de(colour_filter(src, ref), ref)[judged].mean())
    paint = light_split.luminance(light_split.to_linear(_flat(split, "albedo")))
    use = (paint > 0.03) & judged                    # light only; `shadow_iou` judges cast shadows
    if shadow is not None:
        use &= ~shadow
    light = [np.log(light_split.luminance(light_split.to_linear(p))[use] / paint[use] + 0.02) for p in (out, ref)]
    flat = min(float(light[0].std()), float(light[1].std())) < 1e-6
    # Signed so that a tie keeps the unshifted answer.
    cut = (slice(2, -2), slice(2, -2))
    b = ref.astype(np.float64)
    at = {(dx, dy): np.abs(np.roll(out, (dy, dx), (0, 1)).astype(np.float64) - b)[cut].mean()
          for dx in range(-2, 3) for dy in range(-2, 3)}
    best = min(at, key=lambda k: (round(at[k], 6), abs(k[0]) + abs(k[1])))
    values = {"error": round(error, 3), "vs_tint": round(error / max(tint, 1e-6), 3),
              "light_map": 0.0 if flat else round(float(np.corrcoef(*light)[0, 1]), 4),
              "drift_px": max(abs(best[0]), abs(best[1]))}
    if open_picture is not None:
        mine, true = ground_shadow(split, out, open_picture), ground_shadow(split, ref, open_picture)
        values["shadow_iou"] = round(float((mine & true).sum() / max(int((mine | true).sum()), 1)), 4)
    if lits is not None:
        values["alpha_changed"] = int(sum((x.rgba[..., 3] != l.alpha).sum() for x, l in zip(lits, split.layers)))
        values["recompose"] = recompose_gap(split, lits)
    return values

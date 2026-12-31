"""Light-split measures against lit answer keys, planted defects and the answer-key prediction.

Measured on each lit layer's visible pixels (visible share >= 0.5; effects and shadows excluded), weighted
by pixel count:

- `albedo_de`: CIEDE2000 between predicted and true albedo after one gain per layer (linear least squares,
  0.25..4): a single image cannot fix albedo scale. `albedo_de_raw` is without the gain.
- `leak`: shading left in the albedo. Slope of log(predicted / true albedo luminance) against log true
  shading luminance per layer (0 = none, 1 = the albedo still carries all the shading). Layers whose true
  shading barely varies are skipped.
- `relight_de`: (not the backdrop) relight both the answer key and the prediction (each with its own albedo and normals) under
  the fixed `RELIGHTS` lights (diffuse, stored-value model of `light_split.relight`) and compare.
- `source_relight_de`: the prediction relit with its own estimated source light, plus its highlight,
  against the source layer (split, relight with the source light, compare to source).
- `recomposite_mean`, `recomposite_p99_interior`: the flat-lit stack against the source, 0..255.
- `normal_skill`: (not the backdrop) 1 - relight error with the predicted normals / with flat normals, both
  with the true albedo: above 0 the normals beat a flat card, 1 is perfect.
- `light_deg`: angle between the estimated and true key light direction.
- `normal_deg` (advisory): mean angle between predicted and true normals.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import flatlit  # noqa: E402
import light_split  # noqa: E402

LIMITS = {
    "recomposite_mean": ("<=", 1.0),
    "recomposite_p99_interior": ("<=", 3.0),
    "albedo_de": ("<=", 6.0),
    "leak": ("<=", 0.35),
    "relight_de": ("<=", 8.0),
    "light_deg": ("<=", 35.0),
    "normal_skill": (">=", 0.05),
}
ADVISORY = ("normal_deg", "albedo_de_raw", "source_relight_de")
PLANTS = {"no_split": "leak", "albedo_tint": "albedo_de", "normal_invert": "normal_skill",
          "light_flip": "light_deg", "broken_stack": "recomposite_mean"}


def _de(a8, b8):
    from checks import colour

    return colour.delta_e(colour.srgb_to_lab(a8, scale="byte"), colour.srgb_to_lab(b8, scale="byte"))


def _wmean(rows, key):
    vals = [(r[key], r["px"]) for r in rows if r.get(key) is not None]
    if not vals:
        return None
    w = sum(p for _, p in vals)
    return round(float(sum(v * p for v, p in vals) / w), 4)


def score(keys, truth_doc, pred, source):
    """keys: answer-key maps per layer; pred: light_split.Split; source: (H, W, 4) uint8."""
    by_name = {ls.name: ls for ls in pred.layers}
    rows = []
    for name, k in keys.items():
        if truth_doc["roles"].get(name) in ("effect", "shadow") or name not in by_name:
            continue
        p = by_name[name]
        sel = (k["visible"] >= 0.5) & (k["alpha"] > 0)
        px = int(sel.sum())
        if px < 30:
            continue
        a_t, a_p = k["albedo"][sel], p.albedo[sel]
        lt, lp = light_split.to_linear(a_t), light_split.to_linear(a_p)
        g = float(np.clip((lt * lp).sum() / max((lp * lp).sum(), 1e-9), 0.25, 4.0))
        a_g = np.clip(np.rint(light_split.encode(np.clip(lp * g, 0, 1)) * 255), 0, 255).astype(np.uint8)
        row = {"layer": name, "px": px, "albedo_de": float(_de(a_g, a_t).mean()),
               "albedo_de_raw": float(_de(a_p, a_t).mean())}
        s_t = light_split.luminance(light_split.decode(k["shading"][sel] / 255.0))
        ls_t = np.log(np.maximum(s_t, 1e-3))
        if ls_t.std() > 0.05:
            ratio = np.log(np.maximum(light_split.luminance(lp), 1e-4) / np.maximum(light_split.luminance(lt), 1e-4))
            dark = light_split.luminance(lt) > 0.01
            if dark.sum() > 20 and ls_t[dark].std() > 0.05:
                c = np.cov(ls_t[dark], ratio[dark])
                row["leak"] = float(np.clip(c[0, 1] / max(c[0, 0], 1e-9), -0.5, 1.5))
        if truth_doc["roles"].get(name) == "background":
            rows.append(row)       # a flat backdrop has no shape to relight
            continue
        des = []
        for lr in truth_doc["relights"]:
            t_img = light_split.relight(k["albedo"], k["normal"], lr)
            p_img = light_split.relight(p.albedo, p.normal, lr)
            des.append(_de(p_img[sel], t_img[sel]).mean())
        row["relight_de"] = float(np.mean(des))
        # Geometry alone: the true albedo relit with predicted normals, against flat normals.
        flat = np.zeros_like(k["normal"])
        flat[..., 2] = 1.0
        e_p, e_f = [], []
        for lr in truth_doc["relights"]:
            t_img = light_split.relight(k["albedo"], k["normal"], lr)
            e_p.append(_de(light_split.relight(k["albedo"], p.normal, lr)[sel], t_img[sel]).mean())
            e_f.append(_de(light_split.relight(k["albedo"], flat, lr)[sel], t_img[sel]).mean())
        # A flat card that is already near exact (a box face) is a floor of 1 ΔE, not a near-zero divisor.
        row["normal_skill"] = float(1 - np.mean(e_p) / max(np.mean(e_f), 1.0))
        src_layer = light_split.relight(p.albedo, p.normal, pred.light)
        src_layer = np.clip(src_layer.astype(np.float64) + p.highlight, 0, 255).astype(np.uint8)
        lit_t = light_split.recompose(k["albedo"], k["shading"], k["highlight"])
        row["source_relight_de"] = float(_de(src_layer[sel], lit_t[sel]).mean())
        dots = np.clip((p.normal[sel] * k["normal"][sel]).sum(-1), -1, 1)
        row["normal_deg"] = float(np.degrees(np.arccos(dots)).mean())
        rows.append(row)
    comp = flatlit.stack(pred).composite()
    err = flatlit.recomposite_error(comp, source, [ls.alpha for ls in pred.layers])
    lt_dir = light_split.unit(truth_doc["light"]["key"]["direction"])
    lp_dir = light_split.unit(pred.light["key"]["direction"])
    metrics = {key: _wmean(rows, key) for key in ("albedo_de", "albedo_de_raw", "leak", "relight_de",
                                                   "source_relight_de", "normal_deg", "normal_skill")}
    if metrics["leak"] is None:
        metrics["leak"] = 0.0
    metrics.update({"recomposite_mean": err["mean"], "recomposite_p99_interior": err["p99_interior"],
                    "light_deg": round(float(np.degrees(np.arccos(np.clip(lt_dir @ lp_dir, -1, 1)))), 2),
                    "per_layer": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]})
    return metrics


def checks(metrics):
    out = [{"name": n, "value": metrics[n], "op": op, "limit": lim} for n, (op, lim) in LIMITS.items()]
    out += [{"name": n, "value": metrics.get(n), "advisory": True, "pass": True} for n in ADVISORY]
    return out


def answer_key_split(lit, keys, truth_doc):
    """The answer key as a light_split.Split (the control)."""
    layers = []
    for layer in lit.ordered():
        if layer.name not in keys:
            continue
        k = keys[layer.name]
        n = k["normal"].astype(np.float64)
        model = np.minimum(light_split.shade(n, truth_doc["light"]), 1.0)
        res = k["shading"] / 255.0 - light_split.encode(model)
        layers.append(light_split.LayerSplit(layer.name, layer.alpha.copy(), k["albedo"], k["shading"], k["highlight"],
                                             n, np.zeros(n.shape[:2]), res, np.zeros(n.shape[:2], np.int16),
                                             group=tuple(layer.group), role=layer.role, z=layer.z))
    effects = [layer for layer in lit.ordered() if layer.blend == "normal" and layer.name not in keys]
    for layer in effects:   # unlit effect layers (glass) pass through as albedo with shading 1
        layers.append(light_split.LayerSplit(layer.name, layer.alpha.copy(), layer.rgba[..., :3].copy(),
                                             np.full(layer.rgba.shape[:2] + (3,), 255, np.uint8),
                                             np.zeros(layer.rgba.shape[:2] + (3,), np.uint8),
                                             np.dstack([np.zeros(layer.alpha.shape)] * 2 + [np.ones(layer.alpha.shape)]),
                                             np.zeros(layer.alpha.shape), np.zeros(layer.rgba.shape[:2] + (3,)),
                                             np.zeros(layer.alpha.shape, np.int16), group=tuple(layer.group),
                                             role=layer.role, z=layer.z))
    layers.sort(key=lambda ls: ls.z)
    shadows = [{"name": l.name, "rgba": l.rgba.copy(), "z": l.z, "caster": None, "opacity": l.opacity}
               for l in lit.ordered() if l.blend == "multiply"]
    return light_split.Split(lit.width, lit.height, layers, shadows, dict(truth_doc["light"]), {"engine": "answer_key"})


def plant(split, kind):
    """A copy of a Split with one defect (see PLANTS for the check that must catch it)."""
    import copy

    out = copy.deepcopy(split)
    if kind == "no_split":
        for ls in out.layers:
            lit = light_split.recompose(ls.albedo, ls.shading, ls.highlight)
            ls.albedo, ls.shading, ls.highlight = lit, np.full_like(lit, 255), np.zeros_like(lit)
    elif kind == "albedo_tint":
        from checks import colour

        for ls in out.layers:
            lit = light_split.recompose(ls.albedo, ls.shading, ls.highlight)
            lab = colour.srgb_to_lab(ls.albedo, scale="byte")
            lab[..., 1] += 14
            lab[..., 2] -= 10
            alb = colour.lab_to_srgb(lab)
            ls.albedo, ls.shading, ls.highlight = light_split.exact_split(
                lit, light_split.to_linear(alb), light_split.decode(ls.shading / 255.0))
    elif kind == "normal_invert":     # inverted relief (height read upside down): dents for bumps
        for ls in out.layers:
            ls.normal = ls.normal.copy()
            ls.normal[..., :2] *= -1
    elif kind == "light_flip":
        d = out.light["key"]["direction"]
        out.light = dict(out.light, key=dict(out.light["key"], direction=[-d[0], -d[1], d[2]]))
    elif kind == "broken_stack":
        for ls in out.layers:
            ls.shading = np.clip(ls.shading.astype(int) + 18, 0, 255).astype(np.uint8)
    else:
        raise ValueError(kind)
    return out

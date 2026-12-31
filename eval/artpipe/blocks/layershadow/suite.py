"""Cast-shadow bench (CPU): given the true shadow region, does `layershadow` split it into a Multiply layer and
a lightened background that match the answer key?

Inputs come from the answer key, so no other block's errors count here: the layer set is the answer key with its
Multiply layers flattened into the background (what `layerorder` produces when the shadow is not split), and the
support is provided separately for each caster. Cases use the original opacity (`soft`), a hard mask of
every pixel the true shadow touches (`hard`), or that mask grown by 2 px (`grown2`).

Checks: `factor_err` (mean |k_pred - k_true| over the shadow region, k = 1 - a + a * tint per channel: how much
the shadow darkens, <= 0.05), `under_de` (CIEDE2000 of the lightened layers under the shadow, the background and
any element behind the figure, against the answer key in the shadow region, <= 3.0) and `recomposite_max` (<= 3).
Mode `remove` is scored on `under_de` alone.
The answer key is the control; plants (background left dark, shadow spread 4 px past its edge) prove the
checks fire.
"""

from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))

import layerset  # noqa: E402

BLOCK = "layershadow"
CODE = ("tools/artpipe/layer_shadow.py", "tools/artpipe/layer_fill.py", "tools/artpipe/layerset.py")
RULE = {"kind": "model", "single": 0.70, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10}
PARALLEL = True
SETS = ("layer_real", "layer_artist", "layer_oov", "layer_shadow_real")
INPUTS = ("soft", "hard", "grown2")
LIMITS = {"factor_err": ("<=", 0.05), "under_de": ("<=", 3.0), "recomposite_max": ("<=", 3)}
PLANTS = {"dark_background": "under_de", "spread": "factor_err"}

VARIABLES = [
    {"name": "style", "values": ["cel_anime", "chibi", "flat_vector", "line_art", "painterly", "photoreal",
                                 "semi_real", "toon_3d"],
     "why": "flat grounds versus textured and photographic ones change how well the lit ground can be guessed"},
    {"name": "input", "values": list(INPUTS), "why": "optical opacity, binary support or 2 px oversegmentation"},
]


def _has_shadow(case):
    import json
    doc = json.loads(Path(case["files"]["layerset"]).read_text())
    return any(l.get("blend") == "multiply" for l in doc["layers"])


def items(cases, ctx):
    for case in cases:
        if case.get("set") not in SETS or not _has_shadow(case):
            continue
        base = {"case": case["id"], "vars": {"style": case.get("style"), "input": "hard"}}
        yield {**base, "variant": "answer_key", "engine": "cpu", "expect": "pass", "role": "control"}
        for kind, target in PLANTS.items():
            yield {**base, "variant": f"plant_{kind}", "engine": "cpu", "expect": "fail", "targets": target,
                   "params": {"plant": kind}}
        for inp in INPUTS:
            b = {**base, "vars": {**base["vars"], "input": inp}}
            for mode in ("layer", "remove"):
                yield {**b, "variant": f"{mode}_{inp}", "engine": "cpu", "expect": "pass",
                       "params": {"input": inp, "mode": mode}}


def flattened(truth):
    """The answer key with each Multiply layer applied to the layers below it, and the shadow alpha. Multiply
    distributes over normal blending, so the result still recomposites to the source."""
    import numpy as np

    shadows = [l for l in truth.ordered() if l.blend == "multiply"]
    out = truth.copy()
    for s in shadows:
        a = s.alpha[..., None] / 255.0 * s.opacity
        k = 1 - a + a * s.rgba[..., :3] / 255.0
        for l in out.layers:
            if l.blend == "normal" and l.z < s.z:
                l.rgba[..., :3] = np.clip(np.rint(l.rgba[..., :3] * k), 0, 255).astype(np.uint8)
    out.layers = [l for l in out.layers if l.blend != "multiply"]
    alpha = np.max([l.alpha / 255.0 for l in shadows], axis=0)
    return out, alpha


def factor(layers):
    """Per-pixel Multiply factor of all shadow layers (1 = no darkening)."""
    import numpy as np

    k = np.ones((layers.height, layers.width, 3))
    for l in layers.layers:
        if l.blend == "multiply":
            a = l.alpha[..., None] / 255.0 * l.opacity
            k *= 1 - a + a * l.rgba[..., :3] / 255.0
    return k


def score(truth, pred, source, mode):
    import numpy as np
    from layer_scoring import _de

    shadows = [l for l in truth.layers if l.blend == "multiply"]
    t_alpha = np.max([l.alpha for l in shadows], axis=0) > 0
    p_alpha = np.zeros_like(t_alpha)
    for l in pred.layers:
        if l.blend == "multiply":
            p_alpha |= l.alpha > 0
    top = max(l.z for l in shadows)
    vis = truth.visible_masks()
    under = [l for l in truth.layers if l.blend == "normal" and l.z < top]
    under_vis = np.sum([vis[l.name] for l in under], axis=0) > 0.5
    region = (t_alpha | p_alpha) & under_vis
    kt, kp = factor(truth), factor(pred)
    des = []
    for l in under:
        m = t_alpha & (vis[l.name] > 0.5)
        if m.any():
            des.append(_de(pred.get(l.name).rgba[..., :3][m], l.rgba[..., :3][m]))
    m = {"factor_err": round(float(np.abs(kt - kp)[region].mean()), 4) if region.any() else 0.0,
         "under_de": round(float(np.concatenate(des).mean()), 3) if des else 0.0,
         "recomposite_max": int(np.abs(pred.composite()[..., :3].astype(int) - source[..., :3].astype(int)).max()),
         "shadow_pixels": int(t_alpha.sum()), "pred_pixels": int(p_alpha.sum()),
         "under": [l.name for l in under]}
    if mode == "remove":
        m["factor_err"] = 0.0           # not a target: the shadow is meant to go
        m["recomposite_max"] = 0
    return m


def checks(metrics):
    return [{"name": k, "value": metrics[k], "op": op, "limit": lim} for k, (op, lim) in LIMITS.items()]


def plant(truth, kind):
    import numpy as np

    pred = truth.copy()
    if kind == "dark_background":
        flat, _ = flattened(truth)
        for l in flat.layers:
            pred.get(l.name).rgba[..., :3] = l.rgba[..., :3]
    else:
        from scipy import ndimage
        for l in pred.layers:
            if l.blend == "multiply":
                grown = ndimage.grey_dilation(l.alpha, size=(9, 9))
                tint = np.median(l.rgba[l.alpha > 0, :3], axis=0)
                l.rgba[(grown > 0) & (l.alpha == 0), :3] = np.rint(tint).astype(np.uint8)
                l.rgba[..., 3] = grown
    return pred


def run(item, ctx):
    import numpy as np
    from PIL import Image
    import layer_shadow

    case = ctx["cases"][item["case"]]
    truth = layerset.load(case["files"]["layerset"])
    with Image.open(case["image"]) as im:
        src = np.asarray(im.convert("RGBA"))
    if item["variant"] == "answer_key":
        m = score(truth, truth, src, "layer")
    elif item["variant"].startswith("plant_"):
        m = score(truth, plant(truth, item["params"]["plant"]), src, "layer")
    else:
        layers, _ = flattened(truth)
        from scipy import ndimage

        supports = []
        for layer in truth.ordered():
            if layer.blend != "multiply":
                continue
            kind = item["params"]["input"]
            mask = layer.alpha / 255.0 if kind == "soft" else layer.alpha > 0
            if kind == "grown2":
                mask = ndimage.binary_dilation(mask, iterations=2)
            supports.append({"name": layer.name, "role": "shadow", "mask": mask.astype(np.float32),
                             "caster": layer.source.get("caster"),
                             "mask_kind": "opacity" if kind == "soft" else "support"})
        pred, report = layer_shadow.split(layers, src, supports, mode=item["params"]["mode"])
        m = score(truth, pred, src, item["params"]["mode"])
        m["report"] = report
    return {"checks": checks(m), "metrics": m}

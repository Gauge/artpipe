"""Light-split bench (model rule): split lit answer-key stacks into albedo, shading, highlight, normals and
a source light, and score against the known truth (`scoring`).

Cases come from `light_scenes` (built by `build_cases.py`): the layering is the answer key's own stack, so
this bench measures the light split alone, not discovery or fill. The answer key is the control; each
planted defect (`scoring.PLANTS`) must fail its target check.

Engines: `cpu` runs `anchored` and `retinex` with bevel normals; `marigold` runs Marigold IID Lighting with
Marigold normals, and the anchored split with Marigold normals, in one model load per batch.
"""

from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(HERE))

import light_scenes  # noqa: E402
import scoring  # noqa: E402

BLOCK = "lightsplit"
CODE = (
    "tools/artpipe/light_split.py",
    "tools/artpipe/light_models.py",
    "tools/artpipe/flatlit.py",
    "tools/artpipe/layerset.py",
    "tools/artpipe/compose.py",
    "eval/artpipe/blocks/lightsplit/scoring.py",
    "eval/artpipe/blocks/lightsplit/light_scenes.py",
)
RULE = {"kind": "model", "single": 0.70, "group_min": 0.50, "catch": 0.90, "false_fail": 0.10}
PARALLEL = ("cpu",)
SETS = ("light_scenes", "rendered")   # rendered: 3D answer keys (lightkeys build_cases.py)
# variant -> (engine group, light_split options)
VARIANTS = {
    "anchored_bevel": ("cpu", {"engine": "anchored", "normals": "bevel"}),
    "retinex_bevel": ("cpu", {"engine": "retinex", "normals": "bevel"}),
    "marigold_mnormals": ("marigold", {"engine": "marigold", "normals": "map"}),
    "anchored_mnormals": ("marigold", {"engine": "anchored", "normals": "map"}),
}
ENGINES = ("cpu", "marigold")

VARIABLES = [
    {"name": "style", "values": list(light_scenes.STYLES),
     "why": "flat fills anchor exactly; texture, pixel grids and white line art blur albedo against shading"},
    {"name": "shading", "values": list(light_scenes.SHADING),
     "why": "soft gradients versus hard cel bands that an edge-aware split may keep as albedo"},
    {"name": "subject", "values": ["scene", "character"],
     "why": "large backdrops and props versus many small rig parts"},
]


def items(cases, ctx):
    for case in cases:
        if case.get("set") not in SETS:
            continue
        vars_ = {k: case.get("vars", {}).get(k) for k in ("style", "shading", "subject")}
        base = {"case": case["id"], "vars": vars_}
        yield {**base, "variant": "answer_key", "engine": "cpu", "expect": "pass", "role": "control"}
        for kind, target in scoring.PLANTS.items():
            yield {**base, "variant": f"plant_{kind}", "engine": "cpu", "expect": "fail", "targets": target,
                   "params": {"plant": kind}}
        for variant, (engine, _) in VARIANTS.items():
            yield {**base, "variant": variant, "engine": engine, "expect": "pass", "params": {"variant": variant}}


def _load(case):
    import numpy as np
    from PIL import Image
    import layerset

    lit = layerset.load(case["files"]["layerset"])
    keys, doc = light_scenes.load_truth(case["files"])
    with Image.open(case["image"]) as im:
        src = np.asarray(im.convert("RGBA"))
    return lit, keys, doc, src


def _result(keys, doc, pred, src):
    m = scoring.score(keys, doc, pred, src)
    return {"checks": scoring.checks(m), "metrics": {k: v for k, v in m.items() if k != "per_layer"},
            "per_layer": m["per_layer"], "light": pred.light}


def run(item, ctx):
    import light_split

    lit, keys, doc, src = _load(ctx["cases"][item["case"]])
    params = item.get("params", {})
    if item["variant"] == "answer_key":
        return _result(keys, doc, scoring.answer_key_split(lit, keys, doc), src)
    if "plant" in params:
        return _result(keys, doc, scoring.plant(scoring.answer_key_split(lit, keys, doc), params["plant"]), src)
    _, opts = VARIANTS[params["variant"]]
    pred = light_split.split(src, lit, **opts)
    return _result(keys, doc, pred, src)


def run_group(engine, items, ctx):
    if engine == "cpu":
        for item in items:
            yield item, run(item, ctx)
        return
    import light_models
    import light_split

    cases = sorted({i["case"] for i in items})
    images = [ctx["cases"][c]["image"] for c in cases]
    iid = dict(zip(cases, light_models.intrinsics(images)))
    nrm = dict(zip(cases, light_models.normals(images)))
    for item in items:
        lit, keys, doc, src = _load(ctx["cases"][item["case"]])
        _, opts = VARIANTS[item["params"]["variant"]]
        extra = {"normal_map": nrm[item["case"]]}
        if opts["engine"] == "marigold":
            extra["albedo"] = iid[item["case"]]["albedo"]
        pred = light_split.split(src, lit, **opts, **extra)
        yield item, _result(keys, doc, pred, src)

"""Layerise bench (model rule): decompose a flat picture into layers and score against the answer key.

Cases come from `layer_real` (real generated art composed into exact stacks: scene, cast shadow, figure,
object). Each engine item runs discovery on the GPU for the whole group in one model load (`run_group`),
then builds the layer set on the CPU (`layer_build.build`: order, partition, shadows, fill, cleanup) and
scores it with `layer_scoring` after `merge_to_truth`, so splitting the backdrop or the figure more finely
than the answer key is not penalised. Variants switch one stage at a time.

The answer key is the control; the plants of `layer_scoring` prove each check fires on these cases.
"""

from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))

import layer_scoring  # noqa: E402
import layerset  # noqa: E402

BLOCK = "layerise"
CODE = (
    "tools/artpipe/layerset.py",
    "tools/artpipe/layer_discover.py",
    "tools/artpipe/layer_build.py",
    "tools/artpipe/layer_depth.py",
    "tools/artpipe/layer_matte.py",
    "tools/artpipe/cutout.py",
    "tools/artpipe/layer_fill.py",
    "tools/artpipe/layer_cleanup.py",
    "tools/artpipe/segment.py",
    "tools/artpipe/compose.py",
    "eval/artpipe/blocks/layers/layer_scoring.py",
)
RULE = {"kind": "model", "single": 0.70, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10}
PARALLEL = ("cpu",)
SETS = ("layer_real", "layer_artist")
ENGINES = ("sam3",)
# variant -> layer_build options
VARIANTS = {
    "coarse": {"profile": "coarse", "shadows": "layer", "fill_method": "auto", "extent": "hull", "depth": True},
    "coarse_segment_order": {"profile": "coarse", "shadows": "layer", "fill_method": "auto", "extent": "hull",
                             "depth": False},
    "coarse_matte": {"profile": "coarse", "shadows": "layer", "fill_method": "auto", "extent": "hull",
                     "depth": True, "matte": "birefnet_matting"},
    "coarse_matte_feynobg": {"profile": "coarse", "shadows": "layer", "fill_method": "auto", "extent": "hull",
                             "depth": True, "matte": "feynobg"},
}
PLANTS = ("halo", "z_swap", "missing_fill", "occluder_fill", "shift", "merge", "erode", "fill_offset")

VARIABLES = [
    {"name": "style", "values": ["cel_anime", "chibi", "flat_vector", "line_art", "painterly", "photoreal",
                                 "semi_real", "toon_3d"],
     "why": "outlines, soft shading, texture and photographic detail move edges, fills and discovery differently"},
    {"name": "object", "values": ["front", "behind"],
     "why": "an object in front hides part of the figure (figure fill); behind, the figure hides the object"},
]


def items(cases, ctx):
    for case in cases:
        if case.get("set") not in SETS:
            continue
        vars_ = {"style": case.get("style"), "object": case.get("vars", {}).get("object")}
        base = {"case": case["id"], "vars": vars_}
        yield {**base, "variant": "answer_key", "engine": "cpu", "expect": "pass", "role": "control"}
        for kind in PLANTS:
            yield {**base, "variant": f"plant_{kind}", "engine": "cpu", "expect": "fail",
                   "targets": layer_scoring.PLANTS[kind], "params": {"plant": kind}}
        for engine in ENGINES:
            for variant in VARIANTS:
                yield {**base, "variant": variant, "engine": engine, "expect": "pass", "params": {"variant": variant}}


def _result(truth, pred, extra=None):
    metrics = layer_scoring.score(truth, pred, recolour=False)
    return {"checks": layer_scoring.checks(metrics),
            "metrics": {k: v for k, v in metrics.items() if k not in ("worst", "per_layer")},
            "worst": metrics["worst"], "per_layer": metrics["per_layer"], **(extra or {})}


def run(item, ctx):
    truth = layerset.load(ctx["cases"][item["case"]]["files"]["layerset"])
    if item["variant"] == "answer_key":
        return _result(truth, truth)
    pred, _ = layer_scoring.plant(truth, item["params"]["plant"])
    return _result(truth, pred)


def run_group(engine, items, ctx):
    if engine == "cpu":
        for item in items:
            yield item, run(item, ctx)
        return
    import tempfile
    import numpy as np
    from PIL import Image
    import layer_build
    import layer_discover

    cases = sorted({i["case"] for i in items})
    images = [ctx["cases"][c]["image"] for c in cases]
    import layer_depth

    with tempfile.TemporaryDirectory(prefix="layerise-bench-") as tmp:
        found = layer_discover.discover(images, profile="coarse", out_root=tmp, engine=engine, priority=1)
    depths = dict(zip(cases, layer_depth.estimate(images, priority=1)))
    by_case = dict(zip(cases, found))
    sources = {}
    for c in cases:
        with Image.open(ctx["cases"][c]["image"]) as im:
            sources[c] = np.asarray(im.convert("RGBA"))
    # One matting pass per engine over every case (one model load each).
    matted = {}
    import layer_matte
    for engine_m in sorted({VARIANTS[i["params"]["variant"]].get("matte") for i in items} - {None}):
        jobs = [(sources[c], [dict(r) for r in by_case[c]["elements"]]) for c in cases]
        with tempfile.TemporaryDirectory(prefix="layerise-matte-") as tmp:
            layer_matte.refine(jobs, engine=engine_m, workdir=tmp, priority=1)
        matted[engine_m] = {c: rows for c, (_, rows) in zip(cases, jobs)}
    for item in items:
        case = ctx["cases"][item["case"]]
        opts = dict(VARIANTS[item["params"]["variant"]])
        opts["depth"] = depths[item["case"]] if opts["depth"] else None
        engine_m = opts.pop("matte", None)
        elements = matted[engine_m][item["case"]] if engine_m else by_case[item["case"]]["elements"]
        truth = layerset.load(case["files"]["layerset"])
        with Image.open(case["image"]) as im:
            src = np.asarray(im.convert("RGBA"))
        pred, report = layer_build.build(src, elements, **opts)
        merged = layer_scoring.merge_to_truth(truth, pred)
        yield item, _result(truth, merged, {"layers": len(pred.layers), "restored_pixels": report["restored_pixels"],
                                            "pred_lint": len(pred.lint()), "pred_validate": pred.validate()[:3]})

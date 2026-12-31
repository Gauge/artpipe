"""Hidden-fill bench (model rule): complete the hidden parts of answer-key layers, engine against engine.

Each `layer_scenes` case is stripped to what a decomposer sees (`layer_fill.strip_hidden`: hidden pixels lose
their colour, and with extent `hull` their alpha too). An engine then fills it, and the fill measures of
`layer_scoring` judge the result against the answer key: hidden_coverage_min (extent), hidden_de (colour),
seam_de (what moving an occluder reveals) and recomposite_max (visible pixels untouched), plus the faults seen on
real pictures (`fill_checks`: an invented object, colours off the surroundings, the occluder's colour leaking in,
straight box borders). Every fill ends with
`layer_cleanup.restore_exact` against the composite, as decomposition does against its source, so partly
visible pixels keep their exact colour. hidden_detail is a fact (texture kept versus blurred), not a check.

Engines: `cpu` runs every `layer_fill` method. The shared generative engine (`layer_fill_model`: shared) starts
from the CPU `given_auto` fill and redraw the fully hidden pixels, on `layer_real` and `layer_artist` (the
synthetic flat styles are exact on the CPU). Model outputs are kept in a render store
(`output/blocks/layerfill/renders`, keyed by step content), so a matching change re-scores without rendering. The answer key is the control; three plants (missing fill,
occluder colour, offset fill) and one per fault check prove the checks fire.
"""

from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))
sys.path.insert(0, str(HERE))

import fill_checks  # noqa: E402
import layer_fill  # noqa: E402
import layer_scoring  # noqa: E402
import layerset  # noqa: E402

BLOCK = "layerfill"
CODE = (
    "tools/artpipe/layerset.py",
    "tools/artpipe/layer_fill.py",
    "tools/artpipe/layer_fill_model.py",
    "tools/artpipe/layer_build.py",
    "tools/artpipe/compose.py",
    "eval/artpipe/blocks/layers/layer_scoring.py",
    "eval/artpipe/blocks/layerfill/fill_checks.py",
)
RULE = {"kind": "model", "single": 0.70, "group_min": 0.50, "catch": 0.90, "false_fail": 0.10}
PARALLEL = ("cpu",)
SETS = ("layer_scenes", "layer_real", "layer_artist", "layer_oov", "layer_subjects")
CHECKS = ("recomposite_max", "hidden_coverage_min", "hidden_de", "seam_de", "structure")
CPU_RUNS = [("given", m) for m in ("auto", "nearest", "pushpull", "telea")] + [("hull", "auto")]
PLANTS = ("missing_fill", "occluder_fill", "fill_offset")
ENGINES = ("shared",)
MODEL_SETS = ("layer_real", "layer_artist")
SEED = 17

VARIABLES = [
    {"name": "style", "values": ["flat", "cel", "soft", "line_art", "pixel_art", "textured"],
     "why": "flat fills continue exactly under an occluder; gradients, ink and texture do not"},
    {"name": "subject", "values": ["scene", "character"],
     "why": "large backdrops versus small rig parts hidden almost entirely (ears, torso under clothing)"},
    {"name": "background", "values": ["flat", "gradient", "noise", "stripes"],
     "why": "the backdrop is the largest hidden region; stripes and noise show smears and seams"},
]


def items(cases, ctx):
    for case in cases:
        if case.get("set") not in SETS:
            continue
        vars_ = {k: case.get("vars", {}).get(k) for k in ("style", "subject", "background")}
        base = {"case": case["id"], "vars": vars_}
        yield {**base, "variant": "answer_key", "engine": "cpu", "expect": "pass", "role": "control"}
        for extent, method in CPU_RUNS:
            yield {**base, "variant": f"{extent}_{method}", "engine": "cpu", "expect": "pass",
                   "params": {"extent": extent, "method": method}}
        if case.get("set") in MODEL_SETS:
            for engine in ENGINES:
                yield {**base, "variant": f"given_auto_{engine}", "engine": engine, "expect": "pass",
                       "params": {"extent": "given", "method": "auto", "fill": engine}}
        for kind in PLANTS:
            yield {**base, "variant": f"plant_{kind}", "engine": "cpu", "expect": "fail",
                   "targets": layer_scoring.PLANTS[kind], "params": {"plant": kind}}
        for kind, target in fill_checks.PLANTS.items():
            yield {**base, "variant": f"plant_fill_{kind}", "engine": "cpu", "expect": "fail",
                   "targets": target, "params": {"fill_plant": kind}}


def hidden_detail(truth, pred):
    """Fact, not a check: Laplacian energy of the filled hidden pixels over the true hidden pixels (median over
    layers). ΔE to the answer key favours smooth guesses; a ratio well below 1 shows a blurred fill."""
    import numpy as np
    from scipy import ndimage

    ratios = []
    hid = truth.hidden_masks()
    for t in truth.ordered():
        mask = hid[t.name]
        if t.blend != "normal" or mask.sum() < 64 or t.name not in {la.name for la in pred.layers}:
            continue
        def energy(rgba):
            grey = rgba[..., :3].astype(np.float64).mean(axis=2)
            return float(np.abs(ndimage.laplace(grey))[mask].mean())
        e_t = energy(t.rgba)
        if e_t > 0.5:
            ratios.append(energy(pred.get(t.name).rgba) / e_t)
    return round(float(np.median(ratios)), 3) if ratios else None


def _result(truth, pred):
    metrics = layer_scoring.score(truth, pred, recolour=False)
    faults = fill_checks.faults(truth, pred)
    checks = [c for c in layer_scoring.checks(metrics) if c["name"] in CHECKS] + fill_checks.checks(faults)
    keep = {k: metrics[k] for k in CHECKS}
    keep.update({k: faults[k] for k in fill_checks.LIMITS}, fault_layers=faults["fault_layers"])
    keep["hidden_detail"] = hidden_detail(truth, pred)
    return {"checks": checks, "metrics": keep, "worst": metrics["worst"], "per_layer": metrics["per_layer"]}


def _cpu_fill(truth, params):
    """Strip, fill, then restore visible pixels exactly from the composite, as layer_build does with its source."""
    import layer_cleanup

    start = layer_fill.strip_hidden(truth, keep_extent=params["extent"] == "given")
    pred, _ = layer_fill.fill_layers(start, method=params["method"], extent=params["extent"])
    layer_cleanup.restore_exact(pred, truth.composite())
    return pred


def run(item, ctx):
    truth = layerset.load(ctx["cases"][item["case"]]["files"]["layerset"])
    params = item.get("params", {})
    if item["variant"] == "answer_key":
        pred = truth
    elif "plant" in params:
        pred, _ = layer_scoring.plant(truth, params["plant"])
    elif "fill_plant" in params:
        pred = fill_checks.plant(truth, params["fill_plant"])
    else:
        pred = _cpu_fill(truth, params)
    return _result(truth, pred)


def run_group(engine, items, ctx):
    if engine == "cpu":
        for item in items:
            yield item, run(item, ctx)
        return
    import numpy as np
    from PIL import Image
    import layer_fill_model
    import paths as art_paths

    jobs = []
    for item in items:
        case = ctx["cases"][item["case"]]
        truth = layerset.load(case["files"]["layerset"])
        with Image.open(case["image"]) as im:
            src = np.asarray(im.convert("RGBA"))
        jobs.append({"item": item, "truth": truth, "layers": _cpu_fill(truth, item["params"]), "source": src})
    cache = art_paths.runtime_home / "output/blocks/layerfill/renders" / engine
    layer_fill_model.refine(jobs, engine=engine, seed=SEED,
                            runner=layer_fill_model.cached_runner(layer_fill_model._run, cache))
    for job in jobs:
        out = _result(job["truth"], job["layers"])
        out.update(targets={k: int(v.sum()) for k, v in job["targets"].items()}, fill=job["report"])
        yield job["item"], out

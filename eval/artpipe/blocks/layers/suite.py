"""Layering bench (CPU, exact): answer-key layer sets and planted defects.

Cases come from `layer_scenes` (built by `build_cases.py`): procedural scenes and rig-schema
characters with exact layers, hidden regions and draw order. The clean items score the answer key
itself and `layer_cleanup.clean` run on the answer key, on a naive cut (edge colours taken from the
picture) and on a speck plant; each planted item copies the answer key with one realistic defect,
which its targeted check must catch. Model decomposers join this suite as
further engines that predict a layer set from `source.png`.
"""

from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(HERE))

import layer_cleanup  # noqa: E402
import layer_scoring  # noqa: E402
import layerset  # noqa: E402

BLOCK = "layers"
CODE = (
    "tools/artpipe/layerset.py",
    "tools/artpipe/layer_cleanup.py",
    "tools/artpipe/recolour.py",
    "tools/artpipe/compose.py",
)
RULE = {"kind": "exact"}
PARALLEL = True

VARIABLES = [
    {"name": "style", "values": ["flat", "cel", "soft", "line_art", "pixel_art", "textured"],
     "why": "flat fills, cel shading, gradients, ink outlines, binary pixel alpha and texture fail fills and edges differently"},
    {"name": "subject", "values": ["scene", "character"],
     "why": "few large overlapping elements versus forty small nested rig parts"},
    {"name": "background", "values": ["flat", "gradient", "noise", "stripes"],
     "why": "stripes and noise make a wrong or blurred hidden fill measurable; flat hides it"},
    {"name": "edge", "values": ["hard", "antialiased", "hair", "semi"],
     "why": "binary, anti-aliased, strand and translucent edges are where halos and fringes appear"},
]


def items(cases, ctx):
    for case in cases:
        if case.get("set") not in ("layer_scenes", "layer_real", "layer_artist", "layer_oov"):
            continue
        vars_ = {k: case.get("vars", {}).get(k) for k in ("style", "subject", "background", "edge")}
        yield {"case": case["id"], "variant": "oracle", "engine": "cpu", "vars": vars_, "expect": "pass"}
        # Cleanup outputs are block outputs and must pass like the answer key.
        for start in ("oracle", "naive_cut", "island"):
            yield {"case": case["id"], "variant": f"cleanup_{start}", "engine": "cpu", "vars": vars_,
                   "expect": "pass", "params": {"start": start}}
        for kind, target in layer_scoring.PLANTS.items():
            yield {"case": case["id"], "variant": f"plant_{kind}", "engine": "cpu", "vars": vars_,
                   "expect": "fail", "targets": target, "params": {"plant": kind}}


def run(item, ctx):
    case = ctx["cases"][item["case"]]
    truth = layerset.load(case["files"]["layerset"])
    if item["variant"] == "oracle":
        pred = truth
    elif item["variant"].startswith("cleanup_"):
        start = item["params"]["start"]
        begin = {"oracle": lambda: truth, "naive_cut": lambda: layer_scoring.naive_cut(truth),
                 "island": lambda: layer_scoring.plant(truth, "island")[0]}[start]()
        pred, _ = layer_cleanup.clean(begin, truth.composite())
    else:
        pred, _ = layer_scoring.plant(truth, item["params"]["plant"])
    metrics = layer_scoring.score(truth, pred)
    return {"checks": layer_scoring.checks(metrics), "metrics": {k: v for k, v in metrics.items() if k != "worst"},
            "worst": metrics["worst"]}

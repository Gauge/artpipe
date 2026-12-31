"""keypoints bench (model rule): posed clothed bodies, animals and shapes with known points (`pose_scenes`).

Needs onnxruntime and the pose weights (`ARTPIPE_EXTRA_MODELS` may name extra model folders); the CPU runs both.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(HERE))

import pose_scenes  # noqa: E402
import scoring  # noqa: E402

BLOCK = "keypoints"
CODE = ("tools/artpipe/keypoints.py", "tools/artpipe/refpose.py")
RULE = {"kind": "model", "single": 0.70, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10}
PARALLEL = ("cpu",)
SETS = ("pose_scenes",)
VARIABLES = [
    {"name": "style", "values": list(pose_scenes.STYLES), "why": "pose models are trained on photographs"},
    {"name": "kind", "values": ["person", "animal", "object"], "why": "each kind has its own point set and model"},
    {"name": "pose", "values": list(pose_scenes.POSES), "why": "side and back views hide joints and confuse left and right"},
    {"name": "proportions", "values": ["adult", "big_head"], "why": "stylised bodies escape the person detector"},
    {"name": "backdrop", "values": ["flat", "photo", "none"], "why": "a busy backdrop gives no silhouette to fall back on"},
]
_ESTIMATOR = None


def items(cases, ctx):
    for case in cases:
        if case.get("set") not in SETS:
            continue
        kind = case["vars"]["kind"]
        base = {"case": case["id"], "engine": "cpu", "vars": {"style": case["style"], **case["vars"]}}
        yield {**base, "variant": "answer_key", "expect": "pass", "role": "control"}
        values = scoring.checks(_score(scoring.perfect(case["answer"], kind, case["size_px"]), case))
        for plant, target in scoring.PLANTS.items():
            if target in {c["name"] for c in values}:
                yield {**base, "variant": f"plant_{plant}", "expect": "fail", "targets": target, "params": {"plant": plant}}
        yield {**base, "variant": "auto", "expect": "pass"}


def _score(document, case):
    kind = case["vars"]["kind"]
    return scoring.shape(document, case["answer"]) if kind == "object" else scoring.person(document, case["answer"], kind, case["size_px"])


def run(item, ctx):
    global _ESTIMATOR
    import cv2
    import numpy as np
    from PIL import Image
    import keypoints

    cv2.setNumThreads(1)
    case = ctx["cases"][item["case"]]
    if item["variant"] == "auto":
        _ESTIMATOR = _ESTIMATOR or keypoints.Estimator(threads=2)
        with Image.open(case["image"]) as im:
            document = keypoints.detect(np.asarray(im.convert("RGBA")), estimator=_ESTIMATOR)
        facts = {"mask": document["mask"], "subjects": [{k: s[k] for k in ("kind", "found_by", "score", "body_confidence", "side_agreement")}
                                                        for s in document["subjects"]]}
    else:
        document = scoring.perfect(json.loads(json.dumps(case["answer"])), case["vars"]["kind"], case["size_px"])
        facts = {}
        if "params" in item:
            document = scoring.plant(item["params"]["plant"], document, case["size_px"])
    return {"checks": scoring.checks(_score(document, case)), "facts": facts}

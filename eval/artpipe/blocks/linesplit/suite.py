"""line_split bench (model rule): split pictures with known line and colour layers (`line_scenes`) and score both
layers, the exact stack and the `has_line_art` fact (`scoring`). Line-free pictures score the decision alone.
"""

from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(HERE))

import line_scenes  # noqa: E402
import scoring  # noqa: E402

BLOCK = "linesplit"
CODE = ("tools/artpipe/line_split.py", "tools/artpipe/layer_fill.py", "tools/artpipe/transform_grid.py")
RULE = {"kind": "model", "single": 0.70, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10}
PARALLEL = ("cpu",)
SETS = ("line_scenes",)
VARIABLES = [
    {"name": "style", "values": list(line_scenes.STYLES), "why": "texture and shading imitate thin dark strokes"},
    {"name": "ink", "values": list(line_scenes.INKS), "why": "coloured ink and black on dark fills have weak contrast"},
    {"name": "width", "values": [*line_scenes.WIDTHS, 4, 8], "why": "hairlines never reach the ink colour; thick strokes look like fills"},
    {"name": "layer", "values": [True, False], "why": "outlines on a transparent edge have no colour outside them"},
    {"name": "source", "values": ["drawn", "drawing", "picture"], "why": "real drawings have broken, tapered and crossing strokes"},
]


def items(cases, ctx):
    for case in cases:
        if case.get("set") not in SETS:
            continue
        v = case.get("vars", {})
        base = {"case": case["id"], "engine": "cpu", "vars": {"style": case["style"], **{k: v.get(k) for k in ("ink", "width", "layer", "source")}}}
        if case.get("files"):
            yield {**base, "variant": "answer_key", "expect": "pass", "role": "control"}
            for kind, target in scoring.PLANTS.items():
                yield {**base, "variant": f"plant_{kind}", "expect": "fail", "targets": target, "params": {"plant": kind}}
        yield {**base, "variant": "cpu", "expect": "pass"}


def _open(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def run(item, ctx):
    import cv2
    import line_split

    cv2.setNumThreads(1)
    case = ctx["cases"][item["case"]]
    image = _open(case["image"])
    truth = [_open(case["files"][k]) for k in ("lines", "color")] if case.get("files") else None
    facts = {}
    if item["variant"] == "answer_key":
        lines, color, said = *truth, True
    elif "plant" in item.get("params", {}):
        lines, color, said = scoring.plant(item["params"]["plant"], *truth)
    else:
        got = line_split.split(image, force=truth is not None)
        lines, color, said, facts = got.lines, got.color, got.facts["has_line_art"], got.facts
    values = {}
    if truth:
        cell = slice(2, None, 4) if case["style"] == "pixel_art" else slice(None)    # one sample per 4 px cell
        values = scoring.measure(*(a[cell, cell] for a in (lines, color, image, *truth)))
    values["recomposite"] = line_split.recomposite_error(lines, color, image)["max"]
    values["decision"] = int(bool(said) == bool(case["has_line_art"]))
    return {"checks": scoring.checks(values), "facts": facts}

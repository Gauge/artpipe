"""Part split bench (model rule): named sub-parts of a known parent element against exact masks (`part_keys`;
`part_touch` for repeated parts that are apart or touching; `part_far` for a small element of a large picture).

One item is one part name of one picture. The parent mask is the answer key's, so the bench measures the part split
alone. Variants share one model load:
- `crop`: `part_split` as shipped (crop around the parent with its surroundings, enlarged to the segmenter's input);
- `crop_tight`: the same with a margin of 0.1, close around the parent;
- `canvas`: the whole picture asked for the part names, then clipped to the parent. This is what `layerfind` did.
The answer key is the control. Plants prove that each check fires.
"""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import part_split  # noqa: E402

BLOCK = "partsplit"
CODE = ("tools/artpipe/part_split.py", "tools/artpipe/segment.py")
RULE = {"kind": "model", "single": 0.70, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10}
PARALLEL = ("cpu",)
SETS = ("part_keys", "part_touch", "part_far")
ENGINES = ("sam3",)
VARIANTS = {"crop": {}, "crop_tight": {"margin": 0.1}, "canvas": {"margin": 100.0, "work_side": 0}}
if os.environ.get("PARTSPLIT_VARIANTS"):
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in os.environ["PARTSPLIT_VARIANTS"].split(",")}
# Set before any model ran: a part is usable when it overlaps the truth by half and every instance is there.
LIMITS = {"iou": (">=", 0.5), "instances_off": ("<=", 0)}
PLANTS = {"whole_parent": "iou", "shifted": "iou", "lost_instance": "instances_off"}
VARIABLES = [
    {"name": "group", "values": ["objects", "clothing", "scenery", "animals", "faces"],
     "why": "the block must not depend on the subject"},
    {"name": "part_size", "values": ["tiny", "small", "large"],
     "why": "small parts vanish at the segmenter's input size when the whole canvas is asked"},
    {"name": "spacing", "values": ["as_drawn", "apart", "touching"],
     "why": "`segment` returns one mask per name, so instances are told apart only by gaps"},
]


@lru_cache(maxsize=24)
def _mask(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), np.float32) / 255


@lru_cache(maxsize=24)
def _pieces(path):
    return part_split.instances(_mask(path), join=1)


def true_pieces(case, part):
    """The part's true instances: drawn one by one when the case has them, else separated by the gaps in its mask."""
    single = [p for k, p in sorted(case["files"].items()) if k.startswith(f"one_{part}_")]
    return [_mask(p) > 0.5 for p in single] or _pieces(case["masks"][part])


def _size(mask):
    share = float((mask > 0.5).mean())
    return "tiny" if share < 0.001 else "small" if share < 0.01 else "large"


def items(cases, ctx):
    for case in cases:
        if case.get("set") not in SETS:
            continue
        parent = float((_mask(case["files"]["parent"]) > 0.5).sum())
        for part, path in case["masks"].items():
            share = float((_mask(path) > 0.5).sum()) / parent
            count = case["vars"]["instances"][part]
            base = {"case": case["id"], "params": {"part": part},
                    "vars": {"group": case["vars"]["group"], "part_size": _size(_mask(path)),
                             "spacing": case["vars"].get("spacing", "as_drawn")}}
            yield {**base, "variant": f"answer_key_{part}", "engine": "cpu", "expect": "pass", "role": "control"}
            for plant, target in PLANTS.items():
                if (plant == "lost_instance" and count[0] < 2) or (plant == "whole_parent" and share > 0.4):
                    continue            # no instance to lose; the parent is nearly the part
                yield {**base, "variant": f"plant_{plant}_{part}", "engine": "cpu", "expect": "fail", "targets": target,
                       "params": {"part": part, "plant": plant}}
            for engine in ENGINES:
                for variant in VARIANTS:
                    yield {**base, "variant": f"{variant}_{part}", "engine": engine, "expect": "pass",
                           "params": {"part": part, "variant": variant}}


def score(rows, truth, count):
    """Checks of the rows found for one part name against its true mask and [fewest, most] right instances."""
    import numpy as np

    want = truth > 0.5
    got = np.max([r["mask"] for r in rows], 0) > 0.5 if rows else np.zeros(want.shape, bool)
    either = int((want | got).sum())
    off = max(0, count[0] - len(rows), len(rows) - count[1])
    values = {"iou": round(float((want & got).sum()) / either, 4) if either else 0.0, "instances_off": off}
    checks = [{"name": k, "value": values[k], "op": op, "limit": lim,
               "ok": values[k] >= lim if op == ">=" else values[k] <= lim} for k, (op, lim) in LIMITS.items()]
    return {"checks": checks, "found": len(rows), "score": max([r.get("score", 0) for r in rows], default=0),
            "clipped": max([r["clipped"]["share"] for r in rows if r.get("clipped")], default=0)}


def run(item, ctx):
    import numpy as np

    case, part = ctx["cases"][item["case"]], item["params"]["part"]
    truth = _mask(case["masks"][part])
    pieces = [m.astype(np.float32) for m in true_pieces(case, part)]
    count = len(pieces)
    plant = item["params"].get("plant")
    if plant == "whole_parent":
        pieces = [_mask(case["files"]["parent"])]
        if count > 1:      # keep the count right, so only the overlap is wrong
            half = pieces[0].copy()
            half[:, :half.shape[1] // 2] = 0
            pieces = [half] * count
    elif plant == "shifted":
        ys, xs = np.nonzero(truth > 0.5)
        pieces = [np.roll(m, (max(4, int(np.ptp(ys))), max(4, int(np.ptp(xs)))), (0, 1)) for m in pieces]
    elif plant == "lost_instance":
        pieces = pieces[1:]
    return score([{"mask": m} for m in pieces], truth, case["vars"]["instances"][part])


def run_group(engine, items, ctx):
    if engine == "cpu":
        for item in items:
            yield item, run(item, ctx)
        return
    import tempfile

    asked = {}
    for i in items:
        asked.setdefault((i["case"], i["params"]["variant"]), []).append(i["params"]["part"])
    jobs = []
    for (c, variant), parts in asked.items():       # every variant in one call: one model load, one lease
        case = ctx["cases"][c]
        jobs.append({"image": case["image"], "parts": sorted(set(parts)), **VARIANTS[variant],
                     "elements": [{"name": case["vars"]["parent"], "role": "element", "mask": _mask(case["files"]["parent"])}]})
    with tempfile.TemporaryDirectory(prefix="partsplit-bench-") as tmp:
        found = dict(zip(asked, part_split.split_many(jobs, out_root=tmp, engine=engine)))
    for item in items:
        case, part = ctx["cases"][item["case"]], item["params"]["part"]
        rows, report = found[(item["case"], item["params"]["variant"])]
        seen = max([j["detections"] for j in report["joined"] if j["part"] == part], default=0)
        yield item, {**score([r for r in rows if r["key"] == f"p.{part}"], _mask(case["masks"][part]),
                             case["vars"]["instances"][part]), "joined_detections": seen}

"""Element discovery bench (model rule): does `layerfind` find every element of a picture, with a usable mask?

The input is the picture alone, so no other block's errors reach this one. Targets come from the answer key: each
normal layer that is not the background is one target; a rig made only of parts (`layer_artist`) is one `figure`
target, the union of its parts, and strata of one element (`extra.stratum_of`) are one target. Each found row (mask > 0.5) joins the target, or the background, that it overlaps
most; finer splits (a figure found as parts, a backdrop cut into buildings) are allowed. A target's IoU is taken
against its visible pixels, and pixels of another foreground target are left out of the union, because
overlapping masks are for `layerorder` to resolve.

Checks: `found_share` (targets with IoU >= 0.5; all of them), `mask_iou_min` (the worst target's IoU, >= 0.85: the
edge step refines a band, not a wrong shape) and, on cases tagged `animal`, `human_parts_on_animal` (parts on the
animal named hand, arm or hair; none). Facts, not checks: `shadow_iou` (the cast shadow is `layershadow`'s
to get right), `part_iou_median` (rig parts against the coarse profile's parts), the source of each row.
`coarse` is layerfind's default (built-in words, fallback and instances on); `coarse_vocab_only` drops the rows
the fallback added, which is what `fallback: off` returns, from the same model pass. `coarse_prompt_words` adds the
nouns of the picture's own generation prompt (`case_prompt`, from provenance; cases without one are skipped) and
`coarse_caller_words` the exact target names (`caller_words`): the ceiling, which tells a missing word from a miss
by the segmenter itself. The answer key, as rows, is the control;
plants (a target dropped, a mask eroded, two targets merged into one row) prove the checks fire.
"""

from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))

import layerset  # noqa: E402

BLOCK = "layerfind"
CODE = (
    "tools/artpipe/layer_discover.py",
    "tools/artpipe/segment.py",
    "tools/artpipe/cutout.py",
)
RULE = {"kind": "model", "single": 0.70, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10}
PARALLEL = ("cpu",)
SETS = ("layer_real", "layer_artist", "layer_oov", "layer_subjects")
ENGINES = ("sam3",)
LIMITS = {"found_share": (">=", 1.0), "mask_iou_min": (">=", 0.85), "human_parts_on_animal": ("<=", 0)}
HUMAN_ONLY = ("hand", "arm", "hair")
FOUND_IOU = 0.5
VARIANTS = ("coarse", "coarse_vocab_only", "coarse_prompt_words", "coarse_caller_words")
STYLE_WORDS = {"anime", "photo", "flat", "cel", "paint", "vec", "toon", "pixel"}
FALLBACK_SOURCES = ("generic", "saliency")
PLANTS = {"drop": "found_share", "erode": "mask_iou_min", "merge": "found_share",
          "human_part": "human_parts_on_animal"}

VARIABLES = [
    {"name": "style", "values": ["cel_anime", "chibi", "flat_vector", "line_art", "painterly", "photoreal",
                                 "semi_real", "toon_3d"],
     "why": "outlines, soft shading, texture and photographic detail change what a text-prompted segmenter sees"},
    {"name": "subject", "values": ["scene", "character"],
     "why": "a figure and a prop in a scene versus one rigged character on a flat backdrop"},
    {"name": "vocabulary", "values": ["in", "out"],
     "why": "a subject the scene vocabulary names versus one it has no word for (the fallback's case)"},
]


def items(cases, ctx):
    for case in cases:
        if case.get("set") not in SETS:
            continue
        vars_ = {"style": case.get("style"), "subject": case.get("subject"),
                 "vocabulary": "out" if "out_of_vocabulary" in case.get("tags", []) else "in"}
        base = {"case": case["id"], "vars": vars_}
        yield {**base, "variant": "answer_key", "engine": "cpu", "expect": "pass", "role": "control"}
        for kind, target in PLANTS.items():
            if kind == "human_part" and not _animal({"cases": {case["id"]: case}}, case["id"]):
                continue
            yield {**base, "variant": f"plant_{kind}", "engine": "cpu", "expect": "fail", "targets": target,
                   "params": {"plant": kind}}
        for engine in ENGINES:
            for variant in VARIANTS:
                if variant == "coarse_prompt_words" and not case_prompt(case, ctx):
                    continue                    # no generation prompt known for this picture
                yield {**base, "variant": variant, "engine": engine, "expect": "pass", "params": {"variant": variant}}


_PROMPTS = {}


def case_prompt(case, ctx):
    """The picture's own generation prompt, from its provenance: the prompts of the generated pieces it is made of
    (`scenes/`, `chars/`, `objects/` cases, or `RUN:step` Artpipe runs, following edit inputs back to the prompt).
    Empty when none is recorded (rendered 3D scenes, drawn rigs)."""
    import json
    import os

    if case["id"] in _PROMPTS:
        return _PROMPTS[case["id"]]
    roots = [Path(ctx.get("root", ""))] + [Path(os.environ[k]) / "data/artpipe/validation"
                                           for k in ("ARTPIPE_CANONICAL", "ARTPIPE_HOME") if os.environ.get(k)]
    homes = [Path(os.environ[k]) for k in ("ARTPIPE_HOME", "ARTPIPE_CANONICAL") if os.environ.get(k)]
    texts = []
    for ref in (case.get("source") or {}).get("inputs") or []:
        text = None
        if ":" in ref:
            run, step = ref.split(":", 1)
            for home in homes:
                path = home / "output/artpipe" / run / "manifest.json"
                if path.is_file():
                    steps = {s.get("id"): s for s in json.loads(path.read_text())["job"].get("steps", [])}
                    while step in steps and not steps[step].get("prompt") and str(steps[step].get("input", "")).startswith("@"):
                        step = steps[step]["input"][1:]
                    text = (steps.get(step) or {}).get("prompt")
                    break
        elif "/" in ref:
            kind, cid = ref.split("/", 1)
            for root in roots:
                path = root / kind / "manifest.json"
                if path.is_file():
                    rows = {c["id"]: c for c in json.loads(path.read_text())["cases"]}
                    src = (rows.get(cid) or {}).get("source") or {}
                    text = src.get("prompt") if isinstance(src, dict) else None
                    break
        if text:
            texts.append(text)
    _PROMPTS[case["id"]] = ", ".join(texts)
    return _PROMPTS[case["id"]]


def caller_words(truth):
    """What a caller who knows the picture would ask for: each target's plain name (or its layer name in words)."""
    out = []
    for la in truth.ordered():
        if la.blend != "normal" or la.role in ("background", "part", "shadow"):
            continue
        extra = la.extra or {}
        words = extra.get("plain_name") or " ".join(w for w in (extra.get("stratum_of") or la.name).split("_")
                                                    if w not in STYLE_WORDS and not w.isdigit())
        if words and words not in out:
            out.append(words)
    return out or ["character"]           # a rig made only of parts is one character


def targets(truth):
    """(targets, background, shadow, parts): visible masks (bool) from the answer key."""
    import numpy as np

    vis = {k: v > 0.5 for k, v in truth.visible_masks().items()}
    normal = [l for l in truth.layers if l.blend == "normal"]
    background = np.zeros((truth.height, truth.width), bool)
    for l in normal:
        if l.role == "background":
            background |= vis[l.name]
    fg = [l for l in normal if l.role != "background"]
    parts = {}
    if fg and all(l.role == "part" for l in fg):
        parts = {l.name: vis[l.name] for l in fg}
        out = {"figure": np.any([vis[l.name] for l in fg], axis=0)}
    else:
        out = {}
        for l in fg:      # strata of one element (`extra.stratum_of`) are one target
            name = (l.extra or {}).get("stratum_of") or l.name
            out[name] = out[name] | vis[l.name] if name in out else vis[l.name]
    shadow = None
    for l in truth.layers:
        if l.blend == "multiply":
            m = l.alpha > 0
            shadow = m if shadow is None else shadow | m
    return out, background, shadow, parts


def _iou(a, b):
    union = int((a | b).sum())
    return 1.0 if union == 0 else int((a & b).sum()) / union


def _stem(name):
    import re
    return re.sub(r"(_[lr])?(_\d+)?$", "", name).rsplit("_", 1)[-1] if "_" in name else name


def score(truth, rows, animal=False):
    """Metrics for found rows against the answer key. animal: the case's figure is an animal, so no part found
    on it may carry a person's part name (hand, arm, hair)."""
    import numpy as np

    tg, background, shadow, parts = targets(truth)
    names = list(tg)
    joined = {n: np.zeros_like(background) for n in names}
    sources = {}
    shadow_pred = np.zeros_like(background)
    for r in rows:
        m = np.asarray(r["mask"]) > 0.5
        sources[r["name"]] = r.get("source", "vocabulary")
        if r.get("role") == "shadow":
            shadow_pred |= m
            continue
        if not m.any():
            continue
        over = {n: int((m & tg[n]).sum()) for n in names}
        best = max(over, key=over.get) if over else None
        if best is None or over[best] <= int((m & background).sum()):
            continue                             # a piece of the backdrop: allowed, not scored
        joined[best] |= m
    per = {}
    for n in names:
        others = np.zeros_like(background)
        for o in names:
            if o != n:
                others |= tg[o]
        per[n] = round(_iou(joined[n] & ~others, tg[n]), 4)
    found = [n for n in names if per[n] >= FOUND_IOU]
    metrics = {"found_share": round(len(found) / len(names), 4) if names else 1.0,
               "mask_iou_min": min(per.values()) if per else 1.0,
               "targets": per, "missing": [n for n in names if n not in found], "rows": len(rows),
               "sources": sources}
    wrong = []
    if animal:
        for r in rows:
            m = np.asarray(r["mask"]) > 0.5
            if r.get("role") == "part" and _stem(r["name"]) in HUMAN_ONLY and m.any() and \
                    max(int((m & t).sum()) for t in tg.values()) > 0.5 * m.sum():
                wrong.append(r["name"])
    metrics["human_parts_on_animal"] = len(wrong)
    metrics["human_part_names"] = wrong
    if shadow is not None:
        metrics["shadow_iou"] = round(_iou(shadow_pred, shadow), 4)
    if parts:
        part_rows = [np.asarray(r["mask"]) > 0.5 for r in rows if r.get("role") == "part"]
        best = [max([_iou(p, m) for p in part_rows] or [0.0]) for m in parts.values()]
        metrics["part_iou_median"] = round(float(np.median(best)), 4)
    return metrics


def checks(metrics):
    return [{"name": k, "value": metrics[k], "op": op, "limit": lim} for k, (op, lim) in LIMITS.items()]


def truth_rows(truth):
    tg, _, shadow, _ = targets(truth)
    rows = [{"name": n, "role": "element", "mask": m.astype("float32")} for n, m in tg.items()]
    if shadow is not None:
        rows.append({"name": "cast_shadow", "role": "shadow", "mask": shadow.astype("float32")})
    return rows


def plant(truth, kind):
    import numpy as np
    from scipy.ndimage import binary_erosion

    rows = truth_rows(truth)
    fg = sorted([r for r in rows if r["role"] != "shadow"], key=lambda r: -r["mask"].sum())
    if kind == "drop":
        rows.remove(fg[-1])
    elif kind == "erode":
        m = fg[-1]["mask"] > 0.5
        area, it = m.sum(), 1
        while (binary_erosion(m, iterations=it).sum() > 0.75 * area) and it < 64:
            it += 1
        fg[-1]["mask"] = binary_erosion(m, iterations=it).astype("float32")
    elif kind == "human_part":
        m = fg[0]["mask"] > 0.5
        ys, xs = np.nonzero(m)
        hand = np.zeros_like(fg[0]["mask"])
        hand[ys.max() - 8:ys.max(), xs.min():xs.min() + 8] = 1
        rows.append({"name": "hand_l", "role": "part", "mask": hand * m})
    elif kind == "merge":
        if len(fg) < 2:                      # one target: merging it into the backdrop loses it all the same
            fg[0]["mask"] = fg[0]["mask"] * 0
        else:
            fg[0]["mask"] = ((fg[0]["mask"] > 0.5) | (fg[1]["mask"] > 0.5)).astype("float32")
            rows.remove(fg[1])
    return rows


def _result(metrics, extra=None):
    return {"checks": checks(metrics), "metrics": metrics, **(extra or {})}


def _animal(ctx, case_id):
    """Cases whose figures are animals: tagged `animal`, or (`layer_subjects`) with animals and no people."""
    tags = ctx["cases"][case_id].get("tags", [])
    return "animal" in tags or ("cat_animal" in tags and "cat_person" not in tags)


def run(item, ctx):
    truth = layerset.load(ctx["cases"][item["case"]]["files"]["layerset"])
    animal = _animal(ctx, item["case"])
    if item["variant"] == "answer_key":
        return _result(score(truth, truth_rows(truth), animal))
    return _result(score(truth, plant(truth, item["params"]["plant"]), animal))


def run_group(engine, items, ctx):
    if engine == "cpu":
        for item in items:
            yield item, run(item, ctx)
        return
    import tempfile
    import layer_discover

    def run_pass(variant, **kw):
        cases = sorted({i["case"] for i in items if i["params"]["variant"] in variant})
        if not cases:
            return {}
        images = [ctx["cases"][c]["image"] for c in cases]
        with tempfile.TemporaryDirectory(prefix="layerfind-bench-") as tmp:
            return dict(zip(cases, layer_discover.discover(
                images, profile="coarse", out_root=tmp, engine=engine, priority=1, fallback="auto", instances=True,
                **{k: (v(cases) if callable(v) else v) for k, v in kw.items()})))

    found = {"coarse": run_pass(("coarse", "coarse_vocab_only"))}
    found["coarse_vocab_only"] = found["coarse"]
    found["coarse_prompt_words"] = run_pass(("coarse_prompt_words",),
                                            prompts=lambda cs: [case_prompt(ctx["cases"][c], ctx) for c in cs])
    found["coarse_caller_words"] = run_pass(("coarse_caller_words",), image_elements=lambda cs: [
        caller_words(layerset.load(ctx["cases"][c]["files"]["layerset"])) for c in cs])
    for item in items:
        variant = item["params"]["variant"]
        truth = layerset.load(ctx["cases"][item["case"]]["files"]["layerset"])
        res = found[variant][item["case"]]
        rows = res["elements"]
        if variant == "coarse_vocab_only":
            rows = [r for r in rows if r.get("source") not in FALLBACK_SOURCES]
        yield item, _result(score(truth, rows, _animal(ctx, item["case"])), {"discovery": res.get("discovery")})

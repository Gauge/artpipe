"""Draw-order bench (model rule): given exact element masks, does `layerorder` put each overlapping pair in the
right order and give every element its visible pixels?

Inputs come from the answer key, so no other block's errors count here: each target (a normal layer that is not
the background; a rig made only of parts is one `figure`) arrives as its whole (amodal) shape, hard, so an element
behind another overlaps it exactly where it is hidden, and only the order decides who keeps those pixels.

Checks: `z_order` (share of overlapping truth pairs, weighted by the pixels they share, drawn in the true order;
>= 0.95) and `contested_share` (pixels two input masks claim that go to their true owner; >= 0.90). Engines: `cpu`
orders without depth (`segment_order`: the segmenter's layer, then larger behind; `colour_order`, `edge_order` and
`both_order` add region votes by that cue, and strata), `depth` with Depth Anything V2 Small and strata, alone or
with cue `both`. An element keyed as strata (`extra.stratum_of`: a band behind and in front of a figure) arrives
as one whole shape; a pair it sits on both sides of is scored by its contested pixels only. The answer key is the
control; plants prove the checks fire: the two layers sharing the most pixels swapped; the back element grown
over its neighbours until it holds `BLEED` of the contested pixels; on strata cases, the element drawn whole in
front of the other (one draw order, `collapse`) instead of a swap.
"""

from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))

import layerset  # noqa: E402

BLOCK = "layerorder"
CODE = ("tools/artpipe/layer_build.py", "tools/artpipe/layer_depth.py")
RULE = {"kind": "model", "single": 0.70, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10}
PARALLEL = ("cpu",)
SETS = ("layer_real", "layer_artist", "layer_oov", "layer_subjects")
ENGINES = ("depth",)
MIN_SHARED = 12
LIMITS = {"z_order": (">=", 0.95), "contested_share": (">=", 0.90)}
PLANTS = {"swap": "z_order", "bleed": "contested_share", "collapse": "contested_share"}
BLEED = 0.15          # share of the contested pixels the bleed plant gives to the wrong owner

VARIABLES = [
    {"name": "style", "values": ["cel_anime", "chibi", "flat_vector", "line_art", "painterly", "photoreal",
                                 "semi_real", "toon_3d"],
     "why": "depth estimates differ between flat cel art and shaded or photographic pictures"},
    {"name": "object", "values": ["front", "behind", "none"],
     "why": "a prop in front of the figure versus behind it is the order to get right"},
]


def items(cases, ctx):
    for case in cases:
        if case.get("set") not in SETS:
            continue
        obj = case.get("vars", {}).get("object")
        base = {"case": case["id"], "vars": {"style": case.get("style"),
                                             "object": obj if obj in ("front", "behind") else "none"}}
        yield {**base, "variant": "answer_key", "engine": "cpu", "expect": "pass", "role": "control"}
        count, strata = _count(case)
        for kind, target in PLANTS.items():
            if count < 2:
                continue                        # one target: no order to get wrong, no pixel to contest
            if (kind == "swap" and strata) or (kind == "collapse" and not strata):
                continue                        # a pair drawn on both sides has no single order to swap
            yield {**base, "variant": f"plant_{kind}", "engine": "cpu", "expect": "fail", "targets": target,
                   "params": {"plant": kind}}
        yield {**base, "variant": "segment_order", "engine": "cpu", "expect": "pass"}
        yield {**base, "variant": "colour_order", "engine": "cpu", "expect": "pass"}
        yield {**base, "variant": "edge_order", "engine": "cpu", "expect": "pass"}
        yield {**base, "variant": "both_order", "engine": "cpu", "expect": "pass"}
        for engine in ENGINES:
            yield {**base, "variant": f"{engine}_order", "engine": engine, "expect": "pass"}
            yield {**base, "variant": f"{engine}_both_order", "engine": engine, "expect": "pass"}


def _count(case):
    import json
    doc = json.loads(Path(case["files"]["layerset"]).read_text())
    fg = [l for l in doc["layers"] if l.get("blend", "normal") == "normal" and l.get("role") != "background"]
    if fg and all(l.get("role") == "part" for l in fg):
        return 1, False
    return len({_element(l) for l in fg}), any((l.get("extra") or {}).get("stratum_of") for l in fg)


def _element(layer):
    """The element a layer belongs to: its `extra.stratum_of`, else its own name (works on docs and Layers)."""
    extra = layer.get("extra") if isinstance(layer, dict) else layer.extra
    name = layer.get("name") if isinstance(layer, dict) else layer.name
    return (extra or {}).get("stratum_of") or name


def targets(truth):
    """[(name, role, own alpha (amodal, 0..1), visible mask (0..1))] back to front; strata join their element."""
    import numpy as np
    from layer_scoring import fast_composite

    vis = truth.visible_masks()
    fg = [l for l in truth.ordered() if l.blend == "normal" and l.role != "background"]
    if fg and all(l.role == "part" for l in fg):
        _, alpha = fast_composite([(l.rgba, l.blend, l.opacity) for l in fg])
        return [("figure", "figure", alpha, np.sum([vis[l.name] for l in fg], axis=0))]
    out = {}
    for l in fg:
        name = _element(l)
        if name in out:
            _, role, a, v = out[name]
            out[name] = (name, role, np.maximum(a, l.alpha / 255.0), v + vis[l.name])
        else:
            out[name] = (name, "figure" if l.role == "figure" else "element", l.alpha / 255.0, vis[l.name])
    return list(out.values())


def _both_sides(truth):
    """Element pairs the key draws one element on both sides of: {(element, other)} (order-free)."""
    fg = [l for l in truth.ordered() if l.blend == "normal" and l.role != "background"]
    names = [_element(l) for l in fg]
    out = set()
    for e in set(names):
        idx = [i for i, n in enumerate(names) if n == e]
        for i, n in enumerate(names):
            if n != e and min(idx) < i < max(idx):
                out |= {(e, n), (n, e)}
    return out


def _most_shared(tg):
    best, pair = -1, (len(tg) - 2, len(tg) - 1)
    for i in range(len(tg)):
        for j in range(i + 1, len(tg)):
            shared = int(((tg[i][2] > 0) & (tg[j][2] > 0)).sum())
            if shared > best:
                best, pair = shared, (i, j)
    return pair


def input_rows(truth):
    import numpy as np

    rows = []
    for name, role, alpha, _ in targets(truth):
        m = alpha > 0.5
        ys, xs = np.nonzero(m)
        if len(xs):
            rows.append({"name": name, "role": role, "kind": "scene", "mask": m.astype(np.float32), "score": 0.9,
                         "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
    return rows


def score(truth, order, visible):
    """order: target names back to front; visible: name -> predicted visible mask (0..1)."""
    import numpy as np

    tg = targets(truth)
    pos = {}
    for i, n in enumerate(order):
        pos.setdefault(n, i)          # an element split into strata counts at its back stratum
    both = _both_sides(truth)
    good = total = 0.0
    for i, (a, _, aa, _) in enumerate(tg):
        for b, _, ab, _ in tg[i + 1:]:
            shared = float(((aa > 0) & (ab > 0)).sum())
            if shared < MIN_SHARED or (a, b) in both:
                continue
            total += shared
            if a in pos and b in pos and pos[a] < pos[b]:
                good += shared
    # Pixels two input masks claim: the order decides who keeps them.
    claims = np.sum([r["mask"] > 0.5 for r in input_rows(truth)], axis=0)
    names = [n for n, *_ in tg]
    tv = np.stack([v for *_, v in tg])
    pv = np.stack([np.asarray(visible.get(n, np.zeros(tv.shape[1:]))) for n in names])
    contested = (claims >= 2) & (tv.max(0) > 0.5)
    right = (pv.argmax(0) == tv.argmax(0)) & (pv.max(0) > 0.5)
    return {"z_order": round(good / total, 4) if total else 1.0, "pairs_px": int(total),
            "contested_share": round(float(right[contested].mean()), 4) if contested.any() else 1.0,
            "contested_px": int(contested.sum()), "order": order}


def checks(metrics):
    return [{"name": k, "value": metrics[k], "op": op, "limit": lim} for k, (op, lim) in LIMITS.items()]


def _load(ctx, case_id):
    import numpy as np
    from PIL import Image

    case = ctx["cases"][case_id]
    truth = layerset.load(case["files"]["layerset"])
    with Image.open(case["image"]) as im:
        src = np.asarray(im.convert("RGBA"))
    return case, truth, src


def predicted(truth, src, depth, *, cue=None, strata=False):
    import numpy as np
    import layer_build

    layers, report = layer_build.assemble(src, input_rows(truth), depth=depth, cue=cue, strata=strata)
    vis = layers.visible_masks()
    merged = {}
    for la in layers.ordered():
        if la.name != "background":
            e = _element(la)
            merged[e] = merged.get(e, 0) + np.asarray(vis[la.name])
    m = score(truth, [_element(la) for la in layers.ordered() if la.name != "background"], merged)
    m["strata"] = [f"{st['element']}/{st['over']}" for st in report.get("strata", [])]
    return m


def run(item, ctx):
    import numpy as np
    from scipy import ndimage

    _, truth, src = _load(ctx, item["case"])
    tg = targets(truth)
    order = [n for n, *_ in tg]
    visible = {n: v for n, _, _, v in tg}
    if item["variant"] == "segment_order":
        m = predicted(truth, src, None)
    elif item["variant"] == "colour_order":
        m = predicted(truth, src, None, cue="colour", strata=True)
    elif item["variant"] in ("edge_order", "both_order"):
        m = predicted(truth, src, None, cue=item["variant"].split("_")[0], strata=True)
    else:
        if item["variant"] == "plant_swap":        # the overlapping pair that shares the most pixels
            i, j = _most_shared(tg)
            order[i], order[j] = order[j], order[i]
        elif item["variant"] == "plant_bleed":
            name = order[0]
            claims = np.sum([r["mask"] > 0.5 for r in input_rows(truth)], axis=0) >= 2
            own = visible[name] > 0.5
            target = BLEED * (claims & (np.max([v for v in visible.values()], axis=0) > 0.5)).sum()
            grown = own
            while (grown & ~own & claims).sum() < target:
                nxt = ndimage.binary_dilation(grown) & (claims | own)
                if nxt.sum() == grown.sum():
                    break
                grown = nxt
            visible = {n: (np.where(grown, 0.0, v) if n != name else grown.astype(float)) for n, v in visible.items()}
        elif item["variant"] == "plant_collapse":
            name = next(n for n, _ in _both_sides(truth))
            whole = next(a for n, _, a, _ in tg if n == name) > 0.5
            visible = {n: (np.where(whole, 0.0, v) if n != name else whole.astype(float)) for n, v in visible.items()}
        m = score(truth, order, visible)
    return {"checks": checks(m), "metrics": m}


def run_group(engine, items, ctx):
    if engine == "cpu":
        for item in items:
            yield item, run(item, ctx)
        return
    import layer_depth

    cases = sorted({i["case"] for i in items})
    loaded = {c: _load(ctx, c) for c in cases}
    depths = dict(zip(cases, layer_depth.estimate([loaded[c][0]["image"] for c in cases], priority=1)))
    for item in items:
        _, truth, src = loaded[item["case"]]
        m = predicted(truth, src, depths[item["case"]], strata=True, cue="both" if "both" in item["variant"] else None)
        yield item, {"checks": checks(m), "metrics": m}

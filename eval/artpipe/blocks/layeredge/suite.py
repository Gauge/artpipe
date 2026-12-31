"""Edge bench (model rule): given an exact element mask, does `layeredge` give the element an edge alpha that
leaves no halo?

Inputs come from the answer key, so no other block's errors count here: each target (a normal layer that is not
the background; a rig made only of parts is one `figure`) arrives as a hard mask, its visible pixels at alpha
>= 0.5, either exact (`exact`) or grown by 2 px as a loose segmenter gives it (`grown2`). Layers in front and the
picture behind the target are taken from the answer key as well: the visible alpha is the predicted alpha under
the true occluders, and the edge colour is unmixed against the true picture behind (F = (I - (1 - a) B) / a), so
that reference-plate score isolates alpha error. The production score uses
the returned foreground colour. Band pixels under an occluder are left out.

Checks, per target and worst over targets: `halo_de` (mean CIEDE2000 of the edge band composited over black and
white, <= 2.0), `boundary_f_min` (alpha >= 0.5 against the truth at 2 px, >= 0.90), and `visible_edge` (the
frozen normal-art peak colour error). Facts:
`alpha_sad` (mean |alpha error| in a 4 px band) and `halo_raw_de` (edge colour taken from the picture, no unmix).
Engines: `cpu` keeps the input mask as alpha (the baseline); `trimap_cpu` and the model engines refine it.
The answer key is the control; plants (alpha grown by 2 px, alpha shifted by 3 px) prove the checks fire.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layerfind"))

import layerset  # noqa: E402

BLOCK = "layeredge"
CODE = (
    "tools/artpipe/layer_matte.py",
    "tools/artpipe/layer_cleanup.py",
    "tools/artpipe/cutout.py",
    "eval/artpipe/blocks/layers/layer_scoring.py",
    "eval/artpipe/blocks/layeredge/calibrate_visible.py",
    "eval/artpipe/blocks/layeredge/visible_gate.json",
)
RULE = {"kind": "model", "single": 0.70, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10}
PARALLEL = ("cpu", "trimap_cpu")
SETS = ("layer_real", "layer_artist", "layer_oov", "layer_scenes", "layeredge_faults", "layer_soft")
ENGINES = ("trimap_cpu", "feynobg", "birefnet_matting", "birefnet_dynamic", "pixelmatte", "vitmatte_base")
INPUTS = {"exact": 0, "grown2": 2}
LIMITS = {"halo_de": ("<=", 2.0), "boundary_f_min": (">=", 0.90)}
VISIBLE_GATE = json.loads((HERE / "visible_gate.json").read_text())
PLANTS = {"grow": "halo_de", "shift": "boundary_f_min", "visible_fringe": "visible_edge"}
CLEAR = 0.01            # front alpha below which a band pixel is scored

VARIABLES = [
    {"name": "style", "values": ["cel_anime", "chibi", "flat_vector", "line_art", "painterly", "photoreal",
                                 "semi_real", "toon_3d", "pixel_art"],
     "why": "ink outlines, soft painted edges and photographic hair give different edge profiles"},
    {"name": "input", "values": list(INPUTS),
     "why": "an exact mask versus one 2 px too large, as a segmenter returns it"},
]


def items(cases, ctx):
    for case in cases:
        if case.get("set") not in SETS:
            continue
        tags = case.get("vars", {})
        base = {"case": case["id"], "vars": {"style": case.get("style"), "input": "exact",
                                            "edge": tags.get("edge_type", tags.get("edge")),
                                            "holdout": bool(case.get("holdout", tags.get("heldout", False)))}}
        yield {**base, "variant": "answer_key", "engine": "cpu", "expect": "pass", "role": "control"}
        yield {**base, "variant": "exact_alpha", "engine": "cpu", "expect": "pass"}
        for kind, target in PLANTS.items():
            yield {**base, "variant": f"plant_{kind}", "engine": "cpu", "expect": "fail", "targets": target,
                   "params": {"plant": kind}}
        for inp in INPUTS:
            b = {**base, "vars": {**base["vars"], "input": inp}}
            yield {**b, "variant": f"mask_{inp}", "engine": "cpu", "expect": "pass", "params": {"input": inp}}
            for engine in ENGINES:
                yield {**b, "variant": f"{engine}_{inp}", "engine": engine, "expect": "pass",
                       "params": {"input": inp}}


def groups(truth):
    """[(name, member layers)] in draw order: each non-background normal layer, or one figure of all parts."""
    fg = [l for l in truth.ordered() if l.blend == "normal" and l.role != "background"]
    if fg and all(l.role == "part" for l in fg):
        return [("figure", fg)]
    return [(l.name, [l]) for l in fg]


def references(truth):
    """Per target: truth colour and alpha, the true picture behind it and the alpha of what is in front."""
    import numpy as np
    from layer_scoring import fast_composite

    order = truth.ordered()
    out = {}
    for name, members in groups(truth):
        ids = {id(m) for m in members}
        lo = min(order.index(m) for m in members)
        hi = max(order.index(m) for m in members)
        rgb, alpha = fast_composite([(m.rgba, m.blend, m.opacity) for m in members])
        behind = [(l.rgba, l.blend, l.opacity) for l in order[:lo] if id(l) not in ids]
        front = [(l.rgba, l.blend, l.opacity) for l in order[hi + 1:] if id(l) not in ids]
        b_rgb = fast_composite(behind)[0] if behind else np.zeros_like(rgb)
        a_front = fast_composite(front)[1] if front else np.zeros(alpha.shape)
        out[name] = {"rgb": rgb, "alpha": alpha, "behind": b_rgb, "front": a_front,
                     "visible": alpha * (1 - a_front)}
    return out


def input_rows(truth, refs, grow=0):
    import numpy as np
    from scipy import ndimage

    rows = []
    for name, members in groups(truth):
        m = refs[name]["visible"] >= 0.5
        if not m.any():
            # A fully translucent target still has a rough support mask.
            m = refs[name]["visible"] > 0
        if grow:
            m = ndimage.binary_dilation(m, iterations=grow)
        ys, xs = np.nonzero(m)
        if not len(xs):
            continue
        role = "figure" if name == "figure" or members[0].role == "figure" else "element"
        rows.append({"name": name, "role": role, "mask": m.astype(np.float32),
                     "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
    return rows


def score(source, refs, alphas, colours=None, *, visible_seed=None):
    """Score explicit alphas and straight colours; report the true-plate alpha comparison."""
    import numpy as np
    from scipy import ndimage
    import segment
    from layer_scoring import _de
    from calibrate_visible import inspect_metrics

    src = source[..., :3]
    halos, raws, plates, oracles, bfs, sads, support_maes, colour_backdrops = {}, {}, {}, {}, {}, {}, {}, {}
    visibility = {}
    for name, ref in refs.items():
        tv = ref["visible"]
        if (tv > 0).sum() < 24:
            continue
        pa = np.clip(alphas.get(name, np.zeros_like(tv)), 0, 1)
        pv = pa * (1 - ref["front"])
        clear = ref["front"] < CLEAR
        tb = tv >= 0.5
        no_opaque = not tb.any()
        if no_opaque:
            tb = tv > 0
        edge = tb ^ ndimage.binary_erosion(tb, border_value=0)
        band = ndimage.binary_dilation(edge, iterations=1) & ((tv > 0) | (pv > 0)) & clear
        wide = ndimage.binary_dilation(edge, iterations=4) & clear
        pb = pv > 0 if no_opaque else pv >= 0.5
        bfs[name] = round(float(segment.boundary_f_score(pb, tb, tol=2)), 4)
        sads[name] = round(float(np.abs(pv - tv)[wide].mean()) if wide.any() else 0.0, 4)
        support = ((tv > 0) | (pv > 0)) & clear
        support_maes[name] = round(float(np.abs(pv - tv)[support].mean()) if support.any() else 0.0, 4)
        if not band.any():
            continue
        a = pa[band, None]
        visible = tv[band, None]
        predicted_visible = pv[band, None]
        true_rgb = ref["rgb"][band]
        raw = src[band]
        unmixed = np.clip((raw - (1 - a) * ref["behind"][band]) / np.maximum(a, 1e-3), 0, 255)
        predicted = colours.get(name, src)[band] if colours is not None else unmixed
        worst = {"halo": 0.0, "raw": 0.0, "plate": 0.0, "oracle": 0.0}
        for bg in (0.0, 255.0):
            tc = np.clip(np.rint(true_rgb * visible + bg * (1 - visible)), 0, 255).astype(np.uint8)
            for key, colour in (("halo", predicted), ("raw", raw), ("plate", unmixed), ("oracle", true_rgb)):
                pc = np.clip(np.rint(colour * predicted_visible + bg * (1 - predicted_visible)), 0, 255).astype(np.uint8)
                worst[key] = max(worst[key], float(_de(pc, tc).mean()))
        bg = 255 - np.median(true_rgb, axis=0)
        tc = np.rint(true_rgb * visible + bg * (1 - visible)).astype(np.uint8)
        pc = np.rint(predicted * predicted_visible + bg * (1 - predicted_visible)).astype(np.uint8)
        colour_backdrops[name] = round(float(_de(pc, tc).mean()), 3)
        halos[name], raws[name] = round(worst["halo"], 3), round(worst["raw"], 3)
        plates[name], oracles[name] = round(worst["plate"], 3), round(worst["oracle"], 3)
        if visible_seed is not None:
            if colours is None:
                a = pa[..., None]
                full_rgb = np.clip((src - (1 - a) * ref["behind"]) / np.maximum(a, 1e-3), 0, 255)
            else:
                full_rgb = colours.get(name, src)
            measures, _, _ = inspect_metrics(full_rgb, pa * clear, ref["rgb"], ref["alpha"] * clear,
                                             visible_seed, normal_only=True, edge_limit=VISIBLE_GATE["limit"])
            visibility[name] = {
                "visible_edge": measures[VISIBLE_GATE["measure"]],
                "visible_edge_pixels": measures["edge_pixels"],
                "visible_edge_over_limit_pixels": measures["edge_over_limit_pixels"],
                "visible_edge_over_limit_share": measures["edge_over_limit_share"],
            }
    result = {"halo_de": max(halos.values()) if halos else 0.0,
            "boundary_f_min": min(bfs.values()) if bfs else 1.0,
            "alpha_sad": max(sads.values()) if sads else 0.0,
            "halo_raw_de": max(raws.values()) if raws else 0.0,
            "halo_plate_de": max(plates.values()) if plates else 0.0,
            "halo_complement_de": max(colour_backdrops.values(), default=0.0),
            "alpha_support_mae": max(support_maes.values(), default=0.0),
            "per_target": {n: {"halo_de": halos.get(n), "boundary_f": bfs.get(n), "alpha_sad": sads.get(n),
                               "halo_raw_de": raws.get(n), "halo_plate_de": plates.get(n),
                               "halo_true_rgb_de": oracles.get(n),
                               "halo_complement_de": colour_backdrops.get(n),
                               "alpha_support_mae": support_maes.get(n)} for n in refs}}
    if visible_seed is not None:
        result["visible_edge"] = max((r["visible_edge"] for r in visibility.values()), default=0.0)
        for n, facts in visibility.items():
            result["per_target"][n].update(facts)
    return result


def checks(metrics):
    rows = [{"name": k, "value": metrics[k], "op": op, "limit": lim} for k, (op, lim) in LIMITS.items()]
    if "visible_edge" in metrics:
        rows.append({"name": "visible_edge", "value": metrics["visible_edge"],
                     "op": VISIBLE_GATE["op"], "limit": VISIBLE_GATE["limit"]})
    return rows


def _load(ctx, case_id):
    import numpy as np
    from PIL import Image

    case = ctx["cases"][case_id]
    truth = layerset.load(case["files"]["layerset"])
    with Image.open(case["image"]) as im:
        src = np.asarray(im.convert("RGBA"))
    return truth, src, references(truth)


def plant(refs, kind):
    import numpy as np
    from scipy import ndimage

    out = {}
    for name, ref in refs.items():
        a = ref["alpha"]
        if kind == "grow":
            out[name] = np.maximum(a, ndimage.binary_dilation(a > 0, iterations=2).astype(np.float64))
        elif kind == "visible_fringe":
            out[name] = np.maximum(a, .6 * ndimage.binary_dilation(a > 0, iterations=2))
        else:
            out[name] = np.roll(a, 3, axis=1)
    return out


def run(item, ctx):
    import layer_cleanup

    truth, src, refs = _load(ctx, item["case"])
    if item["variant"] in ("answer_key", "exact_alpha"):
        alphas = {n: r["alpha"] for n, r in refs.items()}
    elif item["variant"].startswith("plant_"):
        alphas = plant(refs, item["params"]["plant"])
    else:
        rows = input_rows(truth, refs, INPUTS[item["params"]["input"]])
        alphas = {r["name"]: r["mask"] for r in rows}
    if item["variant"] == "answer_key":
        colours = {n: r["rgb"] for n, r in refs.items()}
    else:
        colours = {n: layer_cleanup.recover_foreground(src, a)[0][..., :3] for n, a in alphas.items()}
    m = score(src, refs, alphas, colours, visible_seed=zlib.crc32(item["case"].encode()))
    return {"checks": checks(m), "metrics": m}


def run_group(engine, items, ctx):
    if engine == "cpu":
        for item in items:
            yield item, run(item, ctx)
        return
    import tempfile
    import layer_matte

    keys = sorted({(i["case"], i["params"]["input"]) for i in items})
    loaded = {c: _load(ctx, c) for c in sorted({k[0] for k in keys})}
    jobs = []
    for case_id, inp in keys:
        truth, src, refs = loaded[case_id]
        jobs.append((src, input_rows(truth, refs, INPUTS[inp])))
    with tempfile.TemporaryDirectory(prefix="layeredge-bench-") as tmp:
        reports = layer_matte.refine(jobs, engine=engine, workdir=tmp, priority=1, foreground=True)
    done = {}
    for key, (src, rows), report in zip(keys, jobs, reports):
        _, _, refs = loaded[key[0]]
        alphas = {r["name"]: r.get("alpha", r["mask"]) for r in rows}
        colours = {r["name"]: r["foreground"][..., :3] for r in rows if "foreground" in r}
        m = score(src, refs, alphas, colours, visible_seed=zlib.crc32(key[0].encode()))
        done[key] = {"checks": checks(m), "metrics": m, "matte": report}
    for item in items:
        yield item, done[(item["case"], item["params"]["input"])]

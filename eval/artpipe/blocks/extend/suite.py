"""Extend bench (model rule): `repaint` with `alpha: "extend"` and with `loop`, on `extend_layers`.

Every render is one repaint step from a case's `props.step`. Checks (`checks_of`), from `extend_layer.facts`:
- `outside_changed`: source pixels changed outside `overlap`, hidden colour and alpha included (0);
- `join`: the largest step where new pixels meet the source, colour or alpha, over the layer's own steps nearby;
- `wrap`: the same measure across the wrap of each looped axis;
- `backdrop_share`: new solid pixels that still show the key backdrop (transparent layers only).
- `tint`: share of new solid pixels in the key backdrop's own hue, beyond the source's share: paint that took the
  backdrop's colour, such as pink leaves on magenta (coloured backdrops only);
- `blank_join`: widest band of nearly empty lines within 24 pixels of a join, over the widest the source has, in
  pixels: white next to white has no step, yet the drawing stops (loops and full-width pads);
- `side_reach`: share of the new area's border solid on sides the layer never touched: a painted floor or shadow
  runs out to them, a continued silhouette does not (transparent layers, sides that do not grow).
`alpha_iou` (new silhouette against the known one) is a fact: a silhouette has more than one right continuation.

Controls are known answers: the uncropped layer, and layers looped by mirroring, which wrap exactly. Plants:
`cut_wrap` (pads filled without closing the loop), `join_colour`, `join_alpha` (opaque padding on a transparent
layer), `tinted` (a tenth of the new paint in the backdrop's hue), `blank` (12 empty lines at a join), `floor` (a
ground painted under the figure), `spill` (backdrop left solid) and `moved` (source shifted by one pixel).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(HERE)]

import extend_layer  # noqa: E402
import paths as art_paths  # noqa: E402
import repaint  # noqa: E402

BLOCK = "extend"
CODE = ("tools/artpipe/extend_layer.py", "eval/artpipe/blocks/extend/suite.py")
RULE = {"kind": "model", "single": 0.70, "within": 0.95, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10}
PARALLEL = ("cpu",)
SETS = ("extend_layers",)
ENGINES = ("sdxl", "klein")
SEEDS = (17, 29, 41, 53)
RENDER_VERSION = 1
JOBS_PER_RUN = 24
LIMITS = {"outside_changed": 0, "join": 1.5, "wrap": 1.5, "backdrop_share": 0.03, "side_reach": 0.02, "tint": 0.02,
          "blank_join": 6}
BARE = 0.15                                        # a line with under this share of the median detail is empty
PLANTS = {"cut_wrap": "wrap", "join_colour": "join", "join_alpha": "join", "spill": "backdrop_share",
          "floor": "side_reach", "tinted": "tint", "blank": "blank_join", "moved": "outside_changed"}
VARIABLES = [
    {"name": "style", "values": ["photoreal", "semi_real", "painterly", "cel_anime", "flat_vector", "line_art",
                                 "pixel_art", "toon_3d"],
     "why": "flat fills and line art show any step; texture hides steps and backdrop spill"},
    {"name": "subject", "values": ["object", "character", "scene"], "why": "one cut silhouette versus full-width strips"},
    {"name": "kind", "values": ["subject_side", "subject_foot", "strip_side", "strip_loop_x", "scene_loop_x",
                                "strip_loop_y", "texture_loop_xy"],
     "why": "alpha or opaque, one side or a closed loop, either axis or both"},
]




def items(cases, ctx):
    for c in cases:
        if c.get("set") not in SETS:
            continue
        p = c["props"]
        loop, keyed = p["step"].get("loop"), p["alpha"] == "layer"
        base = {"case": c["id"], "vars": {"style": c["style"], "subject": c["subject"], "kind": p["kind"]}}
        yield {**base, "variant": "control", "engine": "cpu", "expect": "pass", "role": "control"}
        for plant, target in PLANTS.items():
            if plant == "blank" and not (_spans(p) and loop):
                continue
            if plant == "floor" and not (keyed and p["kind"].startswith("subject")):
                continue
            if (plant == "cut_wrap" and (not loop or not any(p["step"]["pad"]))) or (
                    plant in ("join_alpha", "spill", "tinted") and not keyed):
                continue
            yield {**base, "variant": f"plant_{plant}", "engine": "cpu", "expect": "fail", "targets": target,
                   "params": {"plant": plant}}
        for eng in ENGINES:
            for rank, seed in enumerate(SEEDS):
                row = {**base, "variant": eng, "engine": eng, "seed": seed, "expect": "pass", "params": {"seed": seed}}
                yield {**row, "retry": rank} if rank else row


# -- measures --------------------------------------------------------------------------------------
def _rgba(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA")).copy()


def _active(case, source):
    pad, loop = case["props"]["step"]["pad"], case["props"]["step"].get("loop") or ""
    overlap = case["props"]["step"].get("overlap", 0)
    reach = extend_layer.touches(source[..., 3])
    names = ("left", "top", "right", "bottom")
    return [n for n, p, r, ax in zip(names, pad, reach, "xyxy") if r and (p or (ax in loop and overlap))]


def _quiet_sides(props, source):
    """Sides that neither grow nor touch the layer, but border new pixels: [(side, first, last)] along the frame."""
    pad, reach = props["step"]["pad"], extend_layer.touches(source[..., 3])
    h, w = source.shape[:2]
    left, top, right, bottom = pad
    out = []
    for side in range(4):
        if pad[side] or reach[side]:
            continue
        lead, tail, size = (top, bottom, h) if side % 2 == 0 else (left, right, w)
        out += [(side, a, b) for a, b in ((0, lead), (lead + size, lead + size + tail)) if b > a]
    return out


def side_reach(props, source, out):
    """Largest solid share of such a stretch of border; None when the layer has none."""
    a = out[..., 3] > 25
    lines = (a[:, 0], a[0], a[:, -1], a[-1])
    return max((round(float(lines[s][i:j].mean()), 4) for s, i, j in _quiet_sides(props, source)), default=None)


def tint_share(source, out, new, backdrop):
    """New solid pixels within 20 degrees of the backdrop's hue at chroma 20 or more, less the source's own share.
    None for a neutral backdrop, which has no hue."""
    import numpy as np

    lab = extend_layer._lab(np.array([[backdrop]], np.uint8))[0, 0]
    if np.hypot(lab[1], lab[2]) < 20:
        return None

    def share(rgba, area):
        px = extend_layer._lab(rgba[..., :3])[area]
        if not len(px):
            return 0.0
        turn = np.degrees(np.arctan2(px[:, 2], px[:, 1]) - np.arctan2(lab[2], lab[1]))
        near = np.abs((turn + 180) % 360 - 180) < 20
        return float((near & (np.hypot(px[:, 1], px[:, 2]) >= 20)).mean())

    return round(max(0.0, share(out, new & (out[..., 3] > 127)) - share(source, source[..., 3] > 127)), 4)


def _spans(props):
    """Cases whose joins cross the whole layer, so a line along the join has drawing in it."""
    return props["kind"].startswith(("strip", "scene", "texture"))


def _line_detail(rgba, axis):
    """Mean local contrast of each line across `axis` (1: columns), over its solid pixels; NaN where too few."""
    import numpy as np

    lum = extend_layer._lab(rgba[..., :3])[..., 0]
    a = rgba[..., 3] > 127
    step = np.abs(np.diff(lum, axis=0, prepend=lum[:1])) + np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    inner = a & np.roll(a, 1, 0) & np.roll(a, 1, 1)
    n = inner.sum(1 - axis)
    return np.where(n > 0.05 * a.shape[1 - axis], (step * inner).sum(1 - axis) / np.maximum(n, 1), np.nan)


def _widest(empty):
    best = run = 0
    for e in empty:
        run = run + 1 if e else 0
        best = max(best, run)
    return best


def blank_join(case, source, out):
    """Widest band of lines near a join with under `BARE` of the source's median detail, less the source's widest."""
    import numpy as np

    step, worst = case["props"]["step"], 0
    x, y = case["props"]["offset"]
    loop = step.get("loop") or ""
    for axis, lead, size, name in ((1, x, source.shape[1], "x"), (0, y, source.shape[0], "y")):
        pads = (step["pad"][0], step["pad"][2]) if axis == 1 else (step["pad"][1], step["pad"][3])
        if not (name in loop or any(pads)):
            continue
        have, made = _line_detail(source, axis), _line_detail(out, axis)
        limit = BARE * np.nanmedian(have)
        for at in (lead, lead + size):
            around = made[np.arange(at - 24, at + 24) % len(made)] if name in loop else made[max(0, at - 24): at + 24]
            worst = max(worst, _widest(around < limit) - _widest(have < limit))
    return max(0, worst)


def _new_area(case, source, out):
    import numpy as np

    x, y = case["props"]["offset"]
    o = case["props"]["step"].get("overlap", 0)
    new = np.ones(out.shape[:2], bool)
    new[y + o:y + source.shape[0] - o, x + o:x + source.shape[1] - o] = False
    return new


def score(case, out, backdrop=None):
    source = _rgba(case["image"])
    step = case["props"]["step"]
    f = extend_layer.facts(out, source, case["props"]["offset"], step.get("overlap", 0), loop=step.get("loop") or "",
                           backdrop=backdrop, active=_active(case, source), pad=step["pad"])
    values = {"outside_changed": f["outside_changed"], "join": max(f["joins"].values(), default=0.0)}
    if step.get("loop"):
        values["wrap"] = max(f["wrap"].values())
    if backdrop is not None:
        values["backdrop_share"] = f["backdrop_share"]
        tint = tint_share(source, out, _new_area(case, source, out), backdrop)
        if tint is not None:
            values["tint"] = tint
    if _spans(case["props"]):
        values["blank_join"] = blank_join(case, source, out)
    reach = side_reach(case["props"], source, out) if case["props"]["alpha"] == "layer" else None
    if reach is not None:
        values["side_reach"] = reach
    checks = [{"name": k, "value": v, "op": "<=", "limit": LIMITS[k]} for k, v in values.items()]
    truth = case["files"].get("truth")
    if truth:
        import numpy as np

        t = _rgba(truth)[..., 3] > 127
        x, y = case["props"]["offset"]
        new = np.ones(t.shape, bool)
        new[y:y + source.shape[0], x:x + source.shape[1]] = False
        a = out[..., 3] > 127
        f["alpha_iou"] = round(float((a & t & new).sum() / max(int(((a | t) & new).sum()), 1)), 4)
    return {"checks": checks, "metrics": f}


# -- controls and plants ---------------------------------------------------------------------------
def mirrored(case, source):
    """The layer looped by mirroring inside its pads: exact source pixels, no step at a join or the wrap."""
    import numpy as np

    left, top, right, bottom = case["props"]["step"]["pad"]
    if any((left, top, right, bottom)):
        out = np.pad(source, ((top, bottom), (left, right), (0, 0)), mode="symmetric")
        for axis, lead, tail in ((1, left, right), (0, top, bottom)):
            if lead + tail:                        # both halves of the gap run into each other smoothly
                canvas, start = extend_layer.ring(source, axis, lead + tail)
                gap = np.moveaxis(canvas, axis, 0)[start:start + lead + tail]
                view = np.moveaxis(out, axis, 0)
                view[view.shape[0] - tail:] = gap[:tail]
                view[:lead] = gap[tail:]
        return out
    n = case["props"]["step"]["overlap"]           # overlap only: fade each end into the wrapped mean
    out = source.astype(np.float64)
    for axis in (1, 0):
        a = np.moveaxis(out, axis, 0)
        t = ((np.arange(n) + 0.5) / n).reshape((-1, 1, 1))
        first, last = a[:n].copy(), a[-n:].copy()
        a[:n] = first * (0.5 + t / 2) + last[::-1] * (0.5 - t / 2)
        a[-n:] = last * (1 - t / 2) + first[::-1] * (t / 2)
    return np.rint(out).astype(np.uint8)


def control(case):
    truth = case["files"].get("truth")
    return _rgba(truth) if truth else mirrored(case, _rgba(case["image"]))


def plant(case, kind):
    import numpy as np

    source, out = _rgba(case["image"]), control(case)
    step = case["props"]["step"]
    left, top, right, bottom = step["pad"]
    x, y = case["props"]["offset"]
    h, w = source.shape[:2]
    H, W = out.shape[:2]
    new = np.ones((H, W), bool)
    o = step.get("overlap", 0)
    new[y + o:y + h - o, x + o:x + w - o] = False
    if kind == "cut_wrap":
        # Each pad continues its own end, as a plain extension does: the ends do not meet.
        lead, tail, ax = (left, right, 1) if "x" in step["loop"] else (top, bottom, 0)
        grad = np.linspace(0, 1, lead)[:, None, None]
        view = np.moveaxis(out, ax, 0)
        view[..., :3][:lead] = np.clip(view[..., :3][lead] * 0.55 + (view[..., :3][lead] * 0.45) * grad, 0, 255)
        view[:lead, :, 3] = view[lead, :, 3]
        view[view.shape[0] - tail:] = view[view.shape[0] - tail - 1]
        return out, None
    if kind == "join_colour":
        lift = -28 if out[..., :3][out[..., 3] > 127].mean() > 128 else 28       # one tone shift, as models make
        out[..., :3] = np.where(new[..., None], np.clip(out[..., :3].astype(int) + lift, 0, 255), out[..., :3])
        return out, None
    name, rgb = extend_layer.pick_backdrop(source)
    if kind == "join_alpha":
        out[..., :3] = np.where((new & (out[..., 3] < 128))[..., None], 0, out[..., :3])
        out[new, 3] = 255
        return out, rgb
    if kind == "blank":
        axis = 1 if "x" in step["loop"] else 0
        view = np.moveaxis(out, axis, 0)
        at = np.arange(12) + ((x if axis else y) - 12)
        view[at % len(view), :, :3] = 255
        return out, None
    if kind == "tinted":                           # against a coloured backdrop, whatever the case would pick
        rgb = extend_layer.BACKDROPS["magenta"]
        ys, xs = np.nonzero(new & (out[..., 3] > 127))
        pick = np.arange(len(ys)) % 10 == 0
        out[ys[pick], xs[pick], :3] = (170, 50, 150)
        return out, rgb
    if kind == "floor":
        ys = np.nonzero(new.any(1))[0]
        low = np.zeros_like(new)
        low[ys[len(ys) // 2]:] = True
        ground = new & low & (out[..., 3] < 128)
        out[ground] = (150, 140, 150, 255)
        return out, rgb
    if kind == "spill":
        ys, xs = np.nonzero(new & (out[..., 3] > 127)) if (new & (out[..., 3] > 127)).any() else np.nonzero(new)
        pick = xs < np.percentile(xs, 12)
        out[ys[pick], xs[pick]] = (*rgb, 255)
        return out, rgb
    if kind == "moved":
        out[y:y + h, x:x + w] = np.roll(source, 1, axis=1)
        return out, None
    raise ValueError(kind)


def run(item, ctx):
    case = ctx["cases"][item["case"]]
    if item["variant"] == "control":
        return score(case, control(case))
    return score(case, *plant(case, item["params"]["plant"]))


# -- renders ---------------------------------------------------------------------------------------
def render_root():
    return art_paths.runtime_home / "output/blocks/extend/renders"


def _step(case, engine, seed):
    p = case["props"]
    return {"kind": "repaint", "engine": engine, "seed": seed, "prompt": p["prompt"], **p["step"]}


def _store(case, engine, seed):
    step = {**_step(case, engine, seed), "input": hashlib.sha256(Path(case["image"]).read_bytes()).hexdigest(),
            "defaults": repaint.block_defaults(_step(case, engine, seed), engine)}
    code = hashlib.sha256((ROOT / "tools/artpipe/extend_layer.py").read_bytes()).hexdigest()
    blob = json.dumps([RENDER_VERSION, code, step], sort_keys=True)
    return render_root() / engine / hashlib.sha256(blob.encode()).hexdigest()[:20]


def _render(engine, wave):
    """Render (case, seed, store) rows in Artpipe runs; returns {store name: error}."""
    import leased_run
    import main as art_main

    errors = {}
    stage = art_paths.code_root / f"data/artpipe/tmp/bench_extend/{os.getpid()}"
    try:
        for at in range(0, len(wave), JOBS_PER_RUN):
            steps, where = [], {}
            for i, (case, seed, store) in enumerate(wave[at:at + JOBS_PER_RUN]):
                sid = f"ex_{at + i:03d}"
                stage.mkdir(parents=True, exist_ok=True)
                local = stage / f"{sid}.png"
                shutil.copyfile(case["image"], local)
                steps.append({"id": sid, **_step(case, engine, seed),
                              "input": str(local.relative_to(art_paths.code_root))})
                where[sid] = store
            res = leased_run.run(art_main, {"seed": SEEDS[0], "steps": steps})
            manifest = art_paths.runtime_home / res["manifest"] if res.get("manifest") else None
            doc = json.loads(manifest.read_text()) if manifest and manifest.is_file() else {}
            reports = {s["id"]: s for s in doc.get("steps", [])}
            for sid, store in where.items():
                src = manifest.parent / sid if manifest else None
                if not src or not (src / "retouched.png").is_file() or reports.get(sid, {}).get("state") != "ok":
                    errors[store.name] = str(reports.get(sid, {}).get("error") or res.get("error") or "no output")[:400]
                    continue
                store.mkdir(parents=True, exist_ok=True)
                for leaf in ("retouched.png", "mask.png", "paste.json", "inputs.json"):
                    shutil.copyfile(src / leaf, store / leaf)
                (store / "run.json").write_text(json.dumps({"manifest": res["manifest"], "step": sid, "seed": SEEDS[0],
                                                            "seconds": reports[sid].get("seconds")}) + "\n")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return errors


def loops(case):
    """Sort key: pads and holes use different models, so drawing one kind after the other saves reloads."""
    return bool(case["props"]["step"].get("loop"))


def score_stored(case, store):
    paste = json.loads((store / "paste.json").read_text())
    return score(case, _rgba(store / "retouched.png"), extend_layer.BACKDROPS.get(paste.get("backdrop")))


def passes(result):
    return all(c["value"] <= c["limit"] for c in result["checks"])


def run_group(engine, items_, ctx):
    if engine == "cpu":
        for item in items_:
            yield item, run(item, ctx)
        return
    ranks = {}
    for item in items_:
        ranks.setdefault(item.get("retry", 0), []).append(item)
    passed = {}
    top = int(os.environ.get("EXTEND_SEEDS", len(SEEDS)))
    for rank in sorted(ranks):
        if rank >= top:
            break
        live = [i for i in ranks[rank] if not passed.get(i["case"])]
        rows = [(i, ctx["cases"][i["case"]]) for i in live]
        stores = {i["case"]: _store(c, engine, i["seed"]) for i, c in rows}
        todo = [(c, i["seed"], stores[i["case"]]) for i, c in rows if not (stores[i["case"]] / "retouched.png").is_file()]
        todo.sort(key=lambda t: loops(t[0]))
        if os.environ.get("EXTEND_CACHE_ONLY") == "1":                 # held.py drew before: never touch the GPU
            errors = {store.name: "not drawn" for _, _, store in todo}
        else:
            errors = _render(engine, todo) if todo else {}
        for item, case in rows:
            store = stores[item["case"]]
            if store.name in errors:
                yield item, {"checks": [], "error": errors[store.name]}
                continue
            res = score_stored(case, store)
            res["output"] = str(store / "retouched.png")
            res["seconds"] = json.loads((store / "run.json").read_text()).get("seconds")
            passed[item["case"]] = passes(res)
            yield item, res

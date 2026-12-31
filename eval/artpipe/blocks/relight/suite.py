"""Relight bench (model rule): `relight.relight` alone, on exact albedo, normals and depth (`relight_keys`).

Nothing here estimates a map, so a failure belongs to the light model and not to `light_split`. Cases are either
3D renders re-rendered under four other rigs (`rendered`, with true cast shadows) or procedural layer stacks lit
through `light_split.shade` (`analytic`, no cast shadows). Every item is one case under one new light. Checks:
- `error`: mean colour difference (Lab) from the reference;
- `vs_tint`: that error over the error of the best colour filter, which is fitted to the reference itself;
- `light_map`: correlation of light over albedo with the reference's, outside cast shadows, so light sits on the
  right side;
- `shadow_iou`: cast shadow on the ground against the traced one (references with at least 0.5% shadow);
- `drift_px`: shift, up to 2 pixels, at which the result matches the reference best (0);
- `alpha_changed`: pixels whose coverage changed (0);
- `false_crease`: 99th percentile colour change when the split's maps carry streaks that cancel out in the picture
  (`streaked` items): shading a split invented must not come back as detail (2.3, one just noticeable step);
- `unlit_changed`: worst change of a source colour inside an area marked `unlit` (`unlit` items; 1, rounding);
- `unlit_leak`: pixels outside that area that the mark changed (0);
- `recompose`: worst step between the result and albedo x shading x shadow + highlight (1, rounding).

Two things in a render are not relight's to match, and those pixels are left out of `error`, `vs_tint` and
`light_map` (`unjudged` reports their share): gloss and rim light, which are not inputs, and relit cast shadows on
other layers, because the renderer casts on the backdrop only. It also paints a fixed-strength shadow on ground
the light hardly reaches: those references are not in `props.shadowed`, and their shadow is left out too.

The reference is the control. Plants: `tint`, `flipped` light, `no_shadow`, `shifted`, `halo`, `lost_map`,
`shading_as_detail` (the shading map taken at its word) and `unlit_ignored` (the marked area lit like a surface).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "eval/artpipe"), str(HERE)]

import keys  # noqa: E402
import relight  # noqa: E402

BLOCK = "relight"
CODE = ("tools/artpipe/relight.py", "tools/artpipe/light_split.py", "eval/artpipe/blocks/relight/keys.py",
        "eval/artpipe/blocks/relight/suite.py")
RULE = {"kind": "model", "single": 0.70, "group_min": 0.75, "catch": 0.90, "false_fail": 0.10}
PARALLEL = ("cpu",)
SETS = ("relight_keys",)
ENGINES = ("cpu",)
LIMITS = {"error": ("<=", 5.0), "vs_tint": ("<=", 0.7), "light_map": (">=", 0.85), "shadow_iou": (">=", 0.4),
          "drift_px": ("<=", 0), "alpha_changed": ("<=", 0), "recompose": ("<=", 1), "false_crease": ("<=", 2.3),
          "unlit_changed": ("<=", 1), "unlit_leak": ("<=", 0)}
PLANTS = {"tint": "vs_tint", "flipped": "light_map", "no_shadow": "shadow_iou", "shifted": "drift_px",
          "halo": "alpha_changed", "lost_map": "recompose"}
AREA_PLANTS = {"streaked": ("shading_as_detail", "false_crease"), "unlit": ("unlit_ignored", "unlit_changed")}
VARIABLES = [
    {"name": "style", "values": ["cel_anime", "painterly", "flat_vector", "pixel_art", "line_art"],
     "why": "stepped or smooth light, flat or textured albedo, hard pixel edges"},
    {"name": "subject", "values": ["object", "character", "scene"],
     "why": "one solid, many small parts, or a wide ground that catches shadows"},
    {"name": "family", "values": ["rendered", "analytic"], "why": "independent 3D renderer versus the shared light equation"},
]


def items(cases, ctx):
    for c in cases:
        if c.get("set") not in SETS:
            continue
        for j in range(c["props"]["relights"]):
            base = {"case": c["id"], "engine": "cpu",
                    "vars": {"style": c["style"], "subject": c["subject"], "family": c["props"]["family"]}}
            yield {**base, "variant": f"control_{j}", "expect": "pass", "role": "control", "params": {"light": j}}
            for plant, target in PLANTS.items() if j % 2 == 0 else ():
                if plant == "no_shadow" and j not in c["props"]["shadowed"]:
                    continue
                yield {**base, "variant": f"plant_{plant}_{j}", "expect": "fail", "targets": target,
                       "params": {"light": j, "plant": plant}}
            yield {**base, "variant": f"relight_{j}", "expect": "pass", "params": {"light": j}}
            for test, (plant, target) in AREA_PLANTS.items():
                if c["props"]["family"] != "analytic" or (test == "streaked" and c["props"]["bands"]):
                    continue                              # streaks need a source whose own shading leaves no crease
                yield {**base, "variant": f"{test}_{j}", "expect": "pass", "params": {"light": j, "test": test}}
                yield {**base, "variant": f"plant_{plant}_{j}", "expect": "fail", "targets": target,
                       "params": {"light": j, "test": test, "plant": plant}}


def _relit(split, lights, ambient, relief):
    return relight.relight(split, lights, ambient=ambient, relief=relief, detail=0.0)[0]


@lru_cache(2)
def _case(folder, family, bands):
    return keys.load_case({"files": {"truth_json": folder}, "props": {"family": family, "bands": bands}})


@lru_cache(8)
def _made(folder, family, bands, j, shadow):
    """Composite of case light `j`; the items of one case and light share it."""
    split, _, rows, relief = _case(folder, family, bands)
    lights, ambient, _ = rows[j]
    lits = _relit(split, lights if shadow else [{**li, "shadow": False} for li in lights], ambient, relief)
    return keys.composite(lits), lits


def run_area(split, lights, ambient, relief, params):
    """`streaked` and `unlit` items: checks on what the source maps or a marked area may do to the result."""
    import copy

    import numpy as np

    plant, values = params.get("plant"), {}
    if params["test"] == "streaked":
        good, bad = copy.deepcopy(split), keys.streaked(split, cancel=not plant)
        for l in good.layers + bad.layers:                # as `from_picture` prepares a split
            relight.restore_colour(l, keys.light_split.recompose(l.albedo, l.shading, l.highlight))
        clean = keys.composite(relight.relight(good, lights, ambient=ambient, relief=relief)[0])
        made = relight.relight(bad, lights, ambient=ambient, relief=relief)[0]
        values["false_crease"] = round(float(np.percentile(keys.de(keys.composite(made), clean), 99)), 3)
    else:
        back = split.layers[0]
        area = np.zeros(back.alpha.shape)
        area[: area.shape[0] // 2] = 1.0
        source = {l.name: keys.light_split.recompose(l.albedo, l.shading, l.highlight) for l in split.layers}
        plain = _relit(split, lights, ambient, relief)
        made = plain if plant else relight.relight(split, lights, ambient=ambient, relief=relief, detail=0.0,
                                                   source_rgb=source, unlit=[{"mask": area, "layer": back.name}])[0]
        on = (area > 0) & (back.alpha > 0)
        gap = np.abs(made[0].rgba[..., :3].astype(int) - source[back.name]).max(-1)
        values["unlit_changed"] = int(gap[on].max())
        values["unlit_leak"] = int(sum((a.rgba != b.rgba).any(-1)[~on if i == 0 else slice(None)].sum()
                                       for i, (a, b) in enumerate(zip(made, plain))))
    values["recompose"] = keys.recompose_gap(split if params["test"] == "unlit" else bad, made)
    return values


def run(item, ctx):
    import copy
    import numpy as np

    case = ctx["cases"][item["case"]]
    j, plant = item["params"]["light"], item["params"].get("plant")
    key = (case["files"]["truth_json"], case["props"]["family"], case["props"]["bands"])
    split, src, rows, relief = _case(*key)
    lights, ambient, ref = rows[j]
    if item["params"].get("test"):
        return _result(run_area(split, lights, ambient, relief, item["params"]))
    lits = None
    if item["variant"].startswith("relight_") or plant in ("halo", "lost_map"):
        out, lits = _made(*key, j, True)
        lits = copy.deepcopy(lits) if plant else lits
    elif plant == "tint":
        out = keys.colour_filter(src, ref)
    elif plant == "flipped":
        out = keys.composite(_relit(split, [keys.flip(li, split) for li in lights], ambient, relief))
    elif plant == "no_shadow":
        out = _made(*key, j, False)[0]
    else:
        out = np.roll(ref, 1, axis=1) if plant == "shifted" else ref
    if plant == "halo":
        for lit in lits:
            a = lit.rgba[..., 3]
            lit.rgba[..., 3] = np.maximum(a, np.roll(a, 1, axis=1))
    if plant == "lost_map":
        for lit in lits:
            lit.shading[:] = 255
    open_ = skip = shadow = None
    shadowed = j in case["props"]["shadowed"]
    if case["props"]["family"] == "rendered":
        open_ = _made(*key, j, False)[0]
        skip = keys.unjudged(split, ref, _made(*key, j, True)[0], open_, lights, ambient)
        mine = _made(*key, j, True)[0]
        shadow = keys.ground_shadow(split, ref, open_) | keys.darker(mine, open_)
        if not shadowed:
            skip |= keys.ground_shadow(split, ref, open_)
    values = keys.measure(split, src, ref, out, lits, open_ if shadowed else None, skip, shadow)
    return _result(values, unjudged=round(float(skip.mean()), 4) if skip is not None else 0.0)


def _result(values, **facts):
    checks = [{"name": k, "value": v, "op": LIMITS[k][0], "limit": LIMITS[k][1]} for k, v in values.items()]
    return {"checks": checks, "metrics": {**values, **facts}}

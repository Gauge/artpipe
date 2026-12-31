"""Calibration table for repaint paste checks from bench results.jsonl files: for every measure, the clean
distribution (controls: the known answer pasted; and model outputs the known answer rates good) against the
planted distribution of its target defect, with the catch and false-fail rates at the current limit and the
limit range that meets catch >= 90% and false fails <= 10%. Also compares the main-branch paste_check.

python eval/artpipe/blocks/repaint/calibrate.py RESULTS.jsonl [...] [--json OUT]
"""

import json
import sys
from collections import defaultdict

import numpy as np

# Legacy measure -> the bench check it maps to, and its limit on main (element_crop.PASTE_LIMITS).
LEGACY = {"seam_score": (("seam_mean", 8.0), ("seam_arc", 0.50), ("boundary_grad_p90", 8.5)),
          "backdrop_patch_share": (("backdrop_patch_share", 0.025), ("backdrop_patch_px", 900)),
          "detached_island_px": (("detached_island_px", 900),),
          "foreign_share": (("foreign_share", 0.055),),
          "detail_surge": (("detail_surge", 1.80),)}


def load(paths):
    rows = []
    for p in paths:
        rows += [json.loads(line) for line in open(p) if line.strip()]
    return [r for r in rows if not r.get("skip") and not r.get("error")]


def _val(r, name):
    for c in r["checks"]:
        if c["name"] == name:
            return c["value"], c["op"], c["limit"]
    return None


def _legacy_fail(r, name):
    lg = r.get("legacy")
    if not lg or name not in LEGACY:
        return None
    return any(lg.get(k, 0) > lim for k, lim in LEGACY[name])


def table(rows, good_cos=None):
    controls = [r for r in rows if r.get("role") == "control"]
    planted = [r for r in rows if r["expect"] == "fail"]
    model = [r for r in rows if r["expect"] == "pass" and r.get("role") != "control"]
    good = [r for r in model if good_cos is not None and (_val(r, "restoration_cosine") or (0,))[0] >= good_cos]
    names = sorted({c["name"] for r in rows for c in r["checks"]})
    out = {}
    for name in names:
        hit = [r for r in planted if r.get("targets") == name]
        cl = [r for r in controls if _val(r, name)]
        gd = [r for r in good if _val(r, name)]
        md = [r for r in model if _val(r, name)]
        if not cl and not md:
            continue
        op, lim = (_val(cl[0] if cl else md[0], name))[1:]
        bad = lambda r: not {"<=": lambda v, l: v <= l, ">=": lambda v, l: v >= l, "==": lambda v, l: v == l}[op](_val(r, name)[0], lim)
        vals = lambda rs: [float(_val(r, name)[0]) for r in rs]
        rec = {"op": op, "limit": lim,
               "catch": f"{sum(bad(r) for r in hit)}/{len(hit)}",
               "control_false": f"{sum(bad(r) for r in cl)}/{len(cl)}",
               "good_model_fail": f"{sum(bad(r) for r in gd)}/{len(gd)}",
               "model_fail": f"{sum(bad(r) for r in md)}/{len(md)}"}
        cv, pv = vals(cl + gd), vals(hit)
        if cv:
            rec["clean_p50_p90_max"] = [round(float(np.percentile(cv, q)), 4) for q in (50, 90, 100)]
        if pv:
            rec["planted_min_p10_p50"] = [round(float(np.percentile(pv, q)), 4) for q in (0, 10, 50)]
        if cv and pv and op in ("<=", ">="):
            # Limits meeting catch >= 90% and clean false fails <= 10% (clean = controls + good model outputs).
            lo_ok = float(np.percentile(cv, 90)) if op == "<=" else float(np.percentile(pv, 90))
            hi_ok = float(np.percentile(pv, 10)) if op == "<=" else float(np.percentile(cv, 10))
            rec["feasible_limit_range"] = [round(lo_ok, 4), round(hi_ok, 4)] if lo_ok <= hi_ok else None
        lf = [_legacy_fail(r, name) for r in hit]
        if any(v is not None for v in lf):
            rec["legacy_catch"] = f"{sum(bool(v) for v in lf)}/{sum(v is not None for v in lf)}"
            lc = [_legacy_fail(r, name) for r in cl + gd]
            rec["legacy_clean_false"] = f"{sum(bool(v) for v in lc)}/{sum(v is not None for v in lc)}"
        out[name] = rec
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    good = 0.85
    res = table(load(args), good_cos=good)
    print(json.dumps(res, indent=1))

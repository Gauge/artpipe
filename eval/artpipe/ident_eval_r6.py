"""Round 6 identity set-consistency: per-feature and combined weakest-member rules on the 64 pose renders.

Batches of 3: clean = 3 renders of one subject (64); planted = 2 of one subject + 1 of another subject, split
into other-style and same-style intruders. Rule: catch >= 0.90 at clean false-fail <= 0.10. The threshold is
fitted leave-one-pair-out (without the clean batches of the batch's own subject and the intruder's subject)
so the false-fail and catch are not fitted to the batches they score. Prints per same-style subject pair catch.

Usage: python -I eval/artpipe/ident_eval_r6.py --home HOME [--cache NAME]
"""
from __future__ import annotations

import argparse, itertools, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_lib_r6 as L  # noqa: E402


def load(home, name="ident"):
    meta = json.loads((Path(home) / "output/tuning/r5/consistency/meta.json").read_text())
    feats = {}
    for f in sorted((Path(home) / "output/tuning/r6/cache").glob(f"{name}_*.npz")):
        with np.load(f) as z:
            for k in z.files:
                feats[k[2:]] = z[k]
    return meta, feats


def sim_matrix(x, center=True):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 3:  # crops: mean over crops
        x = x.mean(1)
    if center:
        x = x - x.mean(0)
    x = L.unit(x)
    return x @ x.T


def batches(meta, size=3):
    subj = sorted({m["subject"] for m in meta})
    idx = {s: [i for i, m in enumerate(meta) if m["subject"] == s] for s in subj}
    sty = {m["subject"]: m["style"] for m in meta}
    clean = [(s, tuple(c)) for s in subj for c in itertools.combinations(idx[s], 3)]
    pl = {"other": [], "same": []}
    for a in subj:
        for b in subj:
            if a != b:
                for pair in itertools.combinations(idx[a], 2):
                    for j in idx[b]:
                        pl["same" if sty[a] == sty[b] else "other"].append(((a, b), (*pair, j)))
    return clean, pl


def weakest_from_sim(sim, ids):
    ids = list(ids); s = sim[np.ix_(ids, ids)]; n = len(ids)
    return float(((s.sum(1) - n * 0 - np.diag(s)) .sum() * 0 + ((s.sum(1) - np.diag(s)) / (n - 1)).min()))


def evaluate(sim, meta, ff=0.10):
    clean, pl = batches(meta)
    cs = np.array([weakest_from_sim(sim, c) for _, c in clean]); csub = np.array([s for s, _ in clean])
    out = {}
    thr_all = float(np.quantile(cs, ff))
    out["thr"] = round(thr_all, 4); out["clean_ff_resub"] = round(float(np.mean(cs < thr_all)), 3)
    # leave-subject-out false fail
    ff_hits = []
    for s in sorted(set(csub)):
        thr = float(np.quantile(cs[csub != s], ff)); ff_hits += list(cs[csub == s] < thr)
    out["clean_ff_loso"] = round(float(np.mean(ff_hits)), 3)
    pair_catch = {}
    for kind, sets in pl.items():
        hits = []
        for (a, b), ids in sets:
            keep = (csub != a) & (csub != b)
            thr = float(np.quantile(cs[keep], ff))
            h = weakest_from_sim(sim, ids) < thr; hits.append(h)
            pair_catch.setdefault((kind, tuple(sorted((a, b)))), []).append(h)
        out[f"catch_{kind}"] = round(float(np.mean(hits)), 3)
    out["same_style_pair_catch"] = {"|".join(k[1]): round(float(np.mean(v)), 2) for k, v in pair_catch.items() if k[0] == "same"}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--cache", default="ident")
    a = ap.parse_args()
    meta, feats = load(a.home, a.cache)
    res = {}
    for name, x in feats.items():
        if name.endswith("content") and False:
            continue
        for c in (False, True):
            res[f"{name}{'+ctr' if c else ''}"] = evaluate(sim_matrix(x, c), meta)
    # combos of centred sims
    sims = {k: sim_matrix(x, True) for k, x in feats.items()}
    names = list(sims)
    for r in (2, 3):
        for combo in itertools.combinations(names, r):
            s = sum(sims[k] for k in combo) / r
            res["+".join(combo)] = evaluate(s, meta)
    p = Path(a.home) / "output/tuning/r6/ident_eval.json"; p.write_text(json.dumps(res, indent=1))
    ranked = sorted(res.items(), key=lambda kv: -min(kv[1]["catch_other"], kv[1]["catch_same"]))
    for k, v in ranked[:25]:
        print(f"{k:60s} ff {v['clean_ff_loso']:.2f} other {v['catch_other']:.2f} same {v['catch_same']:.2f}")
    print("\nbaseline"); 
    for k in ("dinov3_cls", "dinov3_cls+ctr"):
        v = res[k]; print(k, v["clean_ff_loso"], v["catch_other"], v["catch_same"], v["same_style_pair_catch"])


if __name__ == "__main__":
    main()

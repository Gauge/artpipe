"""Round 6 "match this": does a render match the reference it was made from?

64 renders (16 subjects x 4 poses, Klein `references` conditioning) against the 16 references.
- top-1: the own reference is the most similar of all 16 (and of the same-style pair).
- pair rule: threshold rejecting 10% of (render, own reference) pairs, fitted leave-subject-out; catch = share of
  (render, wrong reference) pairs below it, split by wrong reference of another style / the same style.
Features are centred with the mean of the 186 style-exemplar and probe images (unlabelled, fixed constant).
Usage: python -I eval/artpipe/refmatch_eval_r6.py --home HOME
"""
from __future__ import annotations

import argparse, itertools, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_lib_r6 as L  # noqa: E402
import ident_eval_r6 as I  # noqa: E402


def load_refs(home, meta):
    names = sorted(p.stem for p in (Path(home) / "output/tuning/r5/consistency/inputs").glob("*.png"))
    _, f = I.load(home, "refs")
    return names, f


def prep(x, mu=None):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 3:
        x = x.mean(1)
    if mu is not None:
        x = x - (mu.mean(0) if mu.ndim == 3 else mu)
    return L.unit(x)


def evaluate(sr, subj_r, subj_ref, sty, ff=0.10):
    """sr: renders x refs similarity."""
    n, m = sr.shape
    own = np.array([subj_ref.index(s) for s in subj_r])
    top1 = float(np.mean(sr.argmax(1) == own))
    same_ok = []
    for i in range(n):
        sib = [j for j in range(m) if sty[subj_ref[j]] == sty[subj_r[i]]]
        same_ok.append(sr[i, own[i]] >= max(sr[i, j] for j in sib if j != own[i]))
    own_s = sr[np.arange(n), own]
    out = {"top1": round(top1, 3), "top1_vs_same_style_ref": round(float(np.mean(same_ok)), 3)}
    res = {"other": [], "same": []}; ffh = []
    for s in sorted(set(subj_r)):
        keep = np.array([x != s for x in subj_r])
        # also exclude renders whose subject is the wrong ref when judging that pair -> fit on remaining own pairs
        for j, t in enumerate(subj_ref):
            if t == s:
                continue
            k2 = keep & np.array([x != t for x in subj_r])
            thr = float(np.quantile(own_s[k2], ff))
            for i in np.where(~keep)[0]:
                res["same" if sty[t] == sty[s] else "other"].append(sr[i, j] < thr)
        thr = float(np.quantile(own_s[keep], ff)); ffh += list(own_s[~keep] < thr)
    out["clean_ff_loso"] = round(float(np.mean(ffh)), 3)
    for k, v in res.items():
        out[f"catch_{k}"] = round(float(np.mean(v)), 3); out[f"n_{k}"] = len(v)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); a = ap.parse_args()
    home = Path(a.home)
    meta, rf = I.load(home, "ident")
    names, ff = load_refs(home, meta)
    subj_r = [m["subject"] for m in meta]; sty = {m["subject"]: m["style"] for m in meta}
    assert set(names) == set(sty), (names, sorted(sty))
    rows, h_rows, big = L.load(home)
    mus = {k: v for k, v in big.items()}
    res = {}
    sims = {}
    for k in rf:
        mu = mus.get(k) if k in mus else None
        if k.startswith("csdcrops"):
            mu = np.concatenate([rf[k].reshape(-1, rf[k].shape[-1])]).mean(0)  # crops: own-set mean (no 186 crop cache)
        sims[k] = prep(rf[k] if True else None, mu if mu is None else (mu if mu.ndim == 1 else mu.mean(0))) @ prep(ff[k], mu if mu is None else (mu if mu.ndim == 1 else mu.mean(0))).T
        res[k] = evaluate(sims[k], subj_r, names, sty)
    keys = list(sims)
    for r in (2, 3):
        for combo in itertools.combinations(keys, r):
            res["+".join(combo)] = evaluate(sum(sims[c] for c in combo) / r, subj_r, names, sty)
    p = home / "output/tuning/r6/refmatch_eval.json"; p.write_text(json.dumps(res, indent=1))
    for k, v in sorted(res.items(), key=lambda kv: -min(kv[1]["catch_other"], kv[1]["catch_same"]))[:20]:
        print(f"{k:55s} top1 {v['top1']:.2f} vsSame {v['top1_vs_same_style_ref']:.2f} ff {v['clean_ff_loso']:.2f} other {v['catch_other']:.2f} same {v['catch_same']:.2f}")
    print("singles")
    for k in rf:
        v = res[k]; print(f"{k:25s} top1 {v['top1']:.2f} vsSame {v['top1_vs_same_style_ref']:.2f} ff {v['clean_ff_loso']:.2f} other {v['catch_other']:.2f} same {v['catch_same']:.2f}")


if __name__ == "__main__":
    main()

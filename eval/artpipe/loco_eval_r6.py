"""Round 6 leave-one-condition-out evaluation of the render-vs-reference match check.

Conditions = the 8 prompts (4 plain poses of set 1, close-up/forest/back/run of set 2; 16 renders each). For each
held-out condition the threshold is the `q` quantile of own-reference similarities of the other 7 conditions.
Reports false-fail on the held-out own pairs and catch on the held-out (render, wrong reference) pairs, split into
other-style / same-style wrong references; plus the same for batch consistency (weakest member of 3 renders of one subject,
clean batches inside one condition pool: 3 renders of a subject from 3 different conditions; planted: 2 + 1 foreign).
Usage: python -I eval/artpipe/loco_eval_r6.py --home HOME [--q 0.10] [--encoders a,b]
"""
from __future__ import annotations

import argparse, itertools, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_lib_r6 as L  # noqa: E402
import confirm_eval_r6 as Cx  # noqa: E402


def run(home, q, names=None, seed=3, extra=None, center=True, mu_fixed=None):
    home = Path(home)
    meta1 = json.loads((home / "output/tuning/r5/consistency/meta.json").read_text())
    meta2 = json.loads((home / "output/tuning/r6/meta_confirm.json").read_text())
    refs = sorted(p.stem for p in (home / "output/tuning/r5/consistency/inputs").glob("*.png"))
    f1, fr, f2 = Cx.cache(home, "ident"), Cx.cache(home, "refs"), Cx.cache(home, "confirm")
    meta = meta1 + meta2
    subj = [m["subject"] for m in meta]; cond = np.array([m["prompt"] for m in meta]); sty = {m["subject"]: m["style"] for m in meta1}
    own = np.array([refs.index(s) for s in subj])
    out = {}
    for k in (names or [k for k in f1 if k in f2 and k in fr]):
        mu = np.concatenate([Cx.prep(f1[k], 0)[:0], (f1[k].mean(1) if f1[k].ndim == 3 else f1[k]), (fr[k].mean(1) if fr[k].ndim == 3 else fr[k])]).mean(0)
        mu = mu if center else 0 * mu
        if mu_fixed is not None and k in mu_fixed:
            mu = mu_fixed[k]
        R = np.concatenate([Cx.prep(f1[k], mu), Cx.prep(f2[k], mu)]); RF = Cx.prep(fr[k], mu)
        m = R @ RF.T
        o = m[np.arange(len(R)), own]
        same_style = np.array([[sty[refs[j]] == sty[s] for j in range(len(refs))] for s in subj])
        res = {"ff": [], "other": [], "same": []}
        for c in sorted(set(cond)):
            tr, te = cond != c, cond == c
            thr = float(np.quantile(o[tr], q))
            res["ff"] += list(o[te] < thr)
            for i in np.where(te)[0]:
                for j in range(len(refs)):
                    if j != own[i]:
                        res["same" if same_style[i, j] else "other"].append(m[i, j] < thr)
        # batches: weakest member, batches of 3 renders of one subject from different conditions
        S = R @ R.T; subjects = sorted(set(subj))
        idx = {s: [i for i, x in enumerate(subj) if x == s] for s in subjects}

        def wm(ids):
            mm = S[np.ix_(ids, ids)]; return float(((mm.sum(1) - np.diag(mm)) / (len(ids) - 1)).min())
        rng = np.random.default_rng(seed)
        clean = [(wm(list(c)), set(cond[list(c)])) for s in subjects for c in itertools.combinations(idx[s], 3) if len(set(cond[list(c)])) == 3]
        cs = np.array([v for v, _ in clean])
        bf, bo, bsame = [], [], []
        # leave-one-condition-out for batches: thr from clean batches that do not contain the held-out condition
        planted = []
        for a_ in subjects:
            for b_ in subjects:
                if a_ == b_:
                    continue
                for _ in range(6):
                    pair = rng.choice(idx[a_], 2, replace=False); j = int(rng.choice(idx[b_]))
                    if len(set(cond[list(pair)] if False else [cond[pair[0]], cond[pair[1]]])) == 2:
                        planted.append(((*map(int, pair), j), sty[a_] == sty[b_]))
        for c in sorted(set(cond)):
            keep = np.array([c not in cc for _, cc in clean]); thr = float(np.quantile(cs[keep], q))
            bf += [v < thr for v, cc in clean if c in cc]
            for ids, same in planted:
                if cond[ids[0]] == c or cond[ids[1]] == c or cond[ids[2]] == c:
                    (bsame if same else bo).append(wm(list(ids)) < thr)
        res_o = {"match_ff": round(float(np.mean(res["ff"])), 3), "match_catch_other": round(float(np.mean(res["other"])), 4), "match_catch_same": round(float(np.mean(res["same"])), 4),
                 "n_own": len(res["ff"]), "n_wrong_other": len(res["other"]), "n_wrong_same": len(res["same"]),
                 "batch_ff": round(float(np.mean(bf)), 3), "batch_catch_other": round(float(np.mean(bo)), 4), "batch_catch_same": round(float(np.mean(bsame)), 4),
                 "n_batch_clean": len(bf), "n_batch_other": len(bo), "n_batch_same": len(bsame),
                 "own_auc_vs_wrong": round(float(np.mean(o[:, None] > m[np.arange(len(R))[:, None], np.array([[j for j in range(len(refs))]])].ravel()[None, :][:, :2000])), 4)}
        out[k] = res_o
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--q", type=float, default=0.10); ap.add_argument("--encoders"); ap.add_argument("--nocenter", action="store_true"); ap.add_argument("--centre-from", help="cache name whose mean is the fixed centre (e.g. style)")
    a = ap.parse_args()
    fixed = None
    if a.centre_from:
        fixed = {k: (v.mean(1) if v.ndim == 3 else v).mean(0) for k, v in Cx.cache(Path(a.home), a.centre_from).items()}
    out = run(a.home, a.q, a.encoders.split(",") if a.encoders else None, center=not a.nocenter, mu_fixed=fixed)
    p = Path(a.home) / f"output/tuning/r6/loco_eval_q{int(a.q * 100):02d}{'_raw' if a.nocenter else ''}.json"; p.write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k:22s} match ff {v['match_ff']:.3f} catch other {v['match_catch_other']:.4f} same {v['match_catch_same']:.4f} | batch ff {v['batch_ff']:.3f} catch other {v['batch_catch_other']:.3f} same {v['batch_catch_same']:.3f}  (n {v['n_own']}/{v['n_wrong_same']}/{v['n_batch_clean']}/{v['n_batch_same']})")


if __name__ == "__main__":
    main()

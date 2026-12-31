"""Round 6 confirmation: thresholds frozen on set 1 (4 plain poses, seed 17) applied to set 2 (close-up, forest,
back view, running; seed 42; square and landscape frames), same 16 subjects and references.

Two checks per encoder (centred with the mean of set-1 renders and references, frozen):
- match: similarity of a render to a reference. Threshold = 10% quantile of set-1 own (render, own reference) pairs.
  On set 2: clean false-fail = own pairs below it; catch = (render, wrong reference) pairs below it, split into
  wrong reference of another style and of the same style.
- batch: weakest-member rule on batches of 3 renders. Threshold = 10% quantile of set-1 clean batches. On set 2
  (renders only), and on mixed batches drawn from set 1 + set 2 renders of one subject.
Usage: python -I eval/artpipe/confirm_eval_r6.py --home HOME
"""
from __future__ import annotations

import argparse, itertools, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_lib_r6 as L  # noqa: E402
import ident_eval_r6 as I  # noqa: E402


def cache(home, name):
    f = {}
    for p in sorted((Path(home) / "output/tuning/r6/cache").glob(f"{name}_*.npz")):
        with np.load(p) as z:
            f.update({k[2:]: z[k] for k in z.files})
    return f


def prep(x, mu):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 3:
        x = x.mean(1)
    return L.unit(x - mu)


def wm(s, ids):
    m = s[np.ix_(ids, ids)]; k = len(ids)
    return float(((m.sum(1) - np.diag(m)) / (k - 1)).min())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--ff", type=float, default=0.10); ap.add_argument("--maxfoil", type=int, default=0, help="with --foils: subtract the k-th highest foil similarity instead of z-scoring"); ap.add_argument("--foils", action="store_true", help="score against the foil panel (128 unrelated exemplar images)")
    a = ap.parse_args(); home = Path(a.home)
    meta1 = json.loads((home / "output/tuning/r5/consistency/meta.json").read_text())
    meta2 = json.loads((home / "output/tuning/r6/meta_confirm.json").read_text())
    refs_names = sorted(p.stem for p in (home / "output/tuning/r5/consistency/inputs").glob("*.png"))
    f1, fr, f2 = cache(home, "ident"), cache(home, "refs"), cache(home, "confirm")
    sty = {m["subject"]: m["style"] for m in meta1}
    s1 = [m["subject"] for m in meta1]; s2 = [m["subject"] for m in meta2]
    own1 = np.array([refs_names.index(s) for s in s1]); own2 = np.array([refs_names.index(s) for s in s2])
    names = [k for k in f1 if k in f2 and k in fr]
    foil_all = {}
    for p_ in sorted((home / "output/tuning/output_dummy").glob("*")) if False else sorted((home / "output/tuning/style_encoder_cache").glob("*_186.npz")):
        with np.load(p_) as z:
            foil_all.update({k[2:]: z[k][:128] for k in z.files if k.startswith("f_")})
    res = {}
    rng = np.random.default_rng(5)
    subjects = sorted(set(s1))
    for k in names:
        mu = np.concatenate([f1[k].mean(1) if f1[k].ndim == 3 else f1[k], fr[k].mean(1) if fr[k].ndim == 3 else fr[k]]).mean(0)
        R1, RF, R2 = prep(f1[k], mu), prep(fr[k], mu), prep(f2[k], mu)
        if a.foils:
            if k not in foil_all:
                continue
            FO = prep(foil_all[k], mu)

            def zs(Rr, Rt):  # z-score of each render-target similarity against that render's similarities to the foil panel
                sf = Rr @ FO.T
                if a.maxfoil:
                    return Rr @ Rt.T - np.sort(sf, axis=1)[:, -a.maxfoil][:, None]
                return (Rr @ Rt.T - sf.mean(1, keepdims=True)) / sf.std(1, keepdims=True)

            m1, m2 = zs(R1, RF), zs(R2, RF)
        else:
            m1, m2 = R1 @ RF.T, R2 @ RF.T
        thr = float(np.quantile(m1[np.arange(len(s1)), own1], a.ff))
        o2 = m2[np.arange(len(s2)), own2]
        r = {"match_thr": round(thr, 4), "match_ff_set1": round(float(np.mean(m1[np.arange(len(s1)), own1] < thr)), 3), "match_ff_set2": round(float(np.mean(o2 < thr)), 3)}
        wrong = {"other": [], "same": []}
        for i, s in enumerate(s2):
            for j, t in enumerate(refs_names):
                if t != s:
                    wrong["same" if sty[t] == sty[s] else "other"].append(m2[i, j] < thr)
        for kk, v in wrong.items():
            r[f"match_catch_{kk}"] = round(float(np.mean(v)), 3); r[f"match_n_{kk}"] = len(v)
        r["match_top1_set2"] = round(float(np.mean(m2.argmax(1) == own2)), 3)
        # batches
        if a.foils:
            def zsym(X):
                z = zs(X, X); return (z + z.T) / 2
            S1, S2 = zsym(R1), zsym(R2)
            allx = np.concatenate([R1, R2]); SA = zsym(allx); sa = s1 + s2
        else:
            S1, S2 = R1 @ R1.T, R2 @ R2.T
            allx = np.concatenate([R1, R2]); SA = allx @ allx.T; sa = s1 + s2
        idx1 = {s: [i for i, x in enumerate(s1) if x == s] for s in subjects}
        idx2 = {s: [i for i, x in enumerate(s2) if x == s] for s in subjects}
        c1 = [wm(S1, list(c)) for s in subjects for c in itertools.combinations(idx1[s], 3)]
        bthr = float(np.quantile(c1, a.ff)); r["batch_thr"] = round(bthr, 4)
        c2 = [wm(S2, list(c)) for s in subjects for c in itertools.combinations(idx2[s], 3)]
        r["batch_ff_set2"] = round(float(np.mean(np.array(c2) < bthr)), 3)
        mixed_c = []; pl = {"other": [], "same": []}
        for s in subjects:
            ids = [i for i, x in enumerate(sa) if x == s]
            for c in itertools.combinations(ids, 3):
                if len({i >= len(s1) for i in c}) == 2:
                    mixed_c.append(wm(SA, list(c)))
        r["batch_ff_mixed"] = round(float(np.mean(np.array(mixed_c) < bthr)), 3); r["n_clean_mixed"] = len(mixed_c)
        for a_ in subjects:
            ia = [i for i, x in enumerate(sa) if x == a_]
            for b_ in subjects:
                if a_ == b_:
                    continue
                ib = [i for i, x in enumerate(sa) if x == b_]
                for pair in itertools.combinations(ia, 2):
                    for j in rng.choice(ib, 3, replace=False):
                        if len({i >= len(s1) for i in (*pair, j)}) == 2:
                            pl["same" if sty[a_] == sty[b_] else "other"].append(wm(SA, [*pair, int(j)]) < bthr)
        for kk, v in pl.items():
            r[f"batch_catch_{kk}"] = round(float(np.mean(v)), 3); r[f"batch_n_{kk}"] = len(v)
        res[k] = r
    (home / ("output/tuning/r6/confirm_eval_foils.json" if a.foils else "output/tuning/r6/confirm_eval.json")).write_text(json.dumps(res, indent=1))
    for k, r in res.items():
        print(f"{k:22s} match ff1 {r['match_ff_set1']:.2f} ff2 {r['match_ff_set2']:.2f} catch other {r['match_catch_other']:.3f} same {r['match_catch_same']:.3f} top1 {r['match_top1_set2']:.2f} | batch ff2 {r['batch_ff_set2']:.2f} mixedff {r['batch_ff_mixed']:.2f} catch other {r['batch_catch_other']:.3f} same {r['batch_catch_same']:.3f}")


if __name__ == "__main__":
    main()

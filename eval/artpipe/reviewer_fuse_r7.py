"""Round 7: per-kind catch of each local measure, and a fused rule, with a held-out half (split by character).

Reads the rows written by reviewer_tools_r7.py. For each planted kind (gate): the best single measure and its catch at a threshold that
false-fails <= FF on clean variants (threshold fitted on one half of the characters, scored on the other half, both ways).
Fusion: one logistic regression per kind (kind vs clean), thresholded at a per-kind false-fail budget so the union stays <= 10%.
Usage: python -I reviewer_fuse_r7.py ROWS.json [--first 10] [--ff 0.10]
"""
from __future__ import annotations

import argparse, json, sys, warnings
import numpy as np
warnings.filterwarnings('ignore')

SKIP = {"id", "case", "case_idx", "style", "label", "gate", "severity"}


def thr_at(clean, ff):
    return float(np.quantile(clean, 1 - ff)) if len(clean) else 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("rows"); ap.add_argument("--first", type=int, default=0); ap.add_argument("--ff", type=float, default=0.10); ap.add_argument("--scale", type=float, default=1.0, help="per-kind false-fail budget factor (declare before looking at held-out results)"); ap.add_argument("--vlm", action="append", default=[], help="crop-question JSONL (reviewer_crops_r7) to OR with the union"); a = ap.parse_args()
    rows = json.loads(open(a.rows).read())
    if a.first:
        rows = [r for r in rows if r["case_idx"] < a.first or r["label"] == "clean" and r["case_idx"] < a.first]
    feats = sorted(k for k in rows[0] if k not in SKIP and isinstance(rows[0][k], (int, float)))
    gates = sorted({r["gate"] for r in rows if r["label"] == "bad"})
    X = np.array([[r[k] for k in feats] for r in rows], float); idx = np.array([r["case_idx"] for r in rows])
    lab = np.array([r["label"] == "bad" for r in rows]); gate = np.array([r["gate"] for r in rows])
    halves = [idx % 2 == 0, idx % 2 == 1]
    print(f"rows {len(rows)}: plants {lab.sum()} clean {(~lab).sum()} chars {len(set(idx))}")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    out = {}
    total_caught = total = 0; ff_hits = ff_n = 0
    per_gate_budget = a.scale * a.ff / len(gates)
    print(f"\n{'kind':12s} {'best single measure (held-out catch @ ff)':58s} fused(held-out catch)")
    for g in gates:
        res_single = {}
        for fi, f in enumerate(feats):
            c = n = 0; ffh = ffn = 0
            for fit, test in (halves, halves[::-1]):
                clean_fit = X[fit & ~lab, fi]; th = thr_at(clean_fit, per_gate_budget * 1.0)
                pl = test & lab & (gate == g); cl = test & ~lab
                c += int((X[pl, fi] > th).sum()); n += int(pl.sum()); ffh += int((X[cl, fi] > th).sum()); ffn += int(cl.sum())
            res_single[f] = (c / max(1, n), ffh / max(1, ffn))
        best = max(res_single, key=lambda f: res_single[f][0] - 3 * max(0, res_single[f][1] - per_gate_budget * 2))
        # fused logistic
        c = n = 0; ffh = ffn = 0
        for fit, test in (halves, halves[::-1]):
            sel = fit & (lab & (gate == g) | ~lab); sc = StandardScaler().fit(X[sel]); m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(sc.transform(X[sel]), lab[sel])
            sfit = m.decision_function(sc.transform(X[fit & ~lab])); th = thr_at(sfit, per_gate_budget)
            s_t = m.decision_function(sc.transform(X[test])); pl = (lab & (gate == g))[test]; cl = (~lab)[test]
            c += int((s_t[pl] > th).sum()); n += int(pl.sum()); ffh += int((s_t[cl] > th).sum()); ffn += int(cl.sum())
        out[g] = dict(best=best, single=res_single[best], fused=(c / max(1, n), ffh / max(1, ffn)))
        total_caught += c; total += n
        print(f"{g:12s} {best:16s} catch {res_single[best][0]:.2f} ff {res_single[best][1]:.2f}  ({'; '.join(f'{f} {v[0]:.2f}' for f, v in sorted(res_single.items(), key=lambda kv: -kv[1][0])[:3])})   fused {c / max(1, n):.2f} ff {ffh / max(1, ffn):.2f}")
    # union: any per-kind fused detector fires (cross-fit), false-fail of the union on clean
    hit = np.zeros(len(rows), bool)
    for fit, test in (halves, halves[::-1]):
        any_t = np.zeros(len(rows), bool)
        for g in gates:
            sel = fit & (lab & (gate == g) | ~lab); sc = StandardScaler().fit(X[sel]); m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(sc.transform(X[sel]), lab[sel])
            th = thr_at(m.decision_function(sc.transform(X[fit & ~lab])), per_gate_budget)
            any_t |= (m.decision_function(sc.transform(X)) > th)
        hit[test] = any_t[test]
    print(f"\nUNION (kind detectors OR-ed, held-out): plants caught {hit[lab].mean():.3f} ({int(hit[lab].sum())}/{int(lab.sum())}), clean false-fail {hit[~lab].mean():.3f} ({int(hit[~lab].sum())}/{int((~lab).sum())})")
    for g in gates:
        print(f"   {g:12s} {hit[lab & (gate == g)].mean():.3f}")
    ids = [r["id"] for r in rows]
    for vf in a.vlm:
        v = {}
        for l in open(vf):
            r = json.loads(l); v[r["id"]] = r["flag"]
        m = np.array([i in v and v[i] is not None for i in ids])
        vf_flag = np.array([bool(v.get(i)) for i in ids])
        for name, h in (("VLM crop questions alone", vf_flag), ("local union OR VLM crops", hit | vf_flag)):
            print(f"{name} ({vf.split('/')[-1]}; {int((m & lab).sum())} plants, {int((m & ~lab).sum())} clean): caught {h[m & lab].mean():.3f}, false-fail {h[m & ~lab].mean():.3f}")
            for g in gates:
                print(f"   {g:12s} {h[m & lab & (gate == g)].mean():.3f}")
    # same, but the fused rule must work without the aligned features (pose-agnostic subset)
    agn = [i for i, f in enumerate(feats) if not f.startswith(("tile", "head_de", "head_var", "head_dl", "hand_de", "hand_var", "sil_iou", "kp_"))]
    hit2 = np.zeros(len(rows), bool)
    for fit, test in (halves, halves[::-1]):
        any_t = np.zeros(len(rows), bool)
        for g in gates:
            sel = fit & (lab & (gate == g) | ~lab); sc = StandardScaler().fit(X[sel][:, agn]); m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(sc.transform(X[sel][:, agn]), lab[sel])
            th = thr_at(m.decision_function(sc.transform(X[fit & ~lab][:, agn])), per_gate_budget)
            any_t |= (m.decision_function(sc.transform(X[:, agn])) > th)
        hit2[test] = any_t[test]
    print(f"UNION with pose-agnostic measures only ({[feats[i] for i in agn]}): plants {hit2[lab].mean():.3f}, clean false-fail {hit2[~lab].mean():.3f}")
    for g in gates:
        print(f"   {g:12s} {hit2[lab & (gate == g)].mean():.3f}")


if __name__ == "__main__":
    main()

"""Round 6 supervised ceiling: if style labels are used to learn the metric, how well do style batches separate?

Fits a regularised LDA (shrinkage) on the 128 labelled Civitai exemplars, then checks on the 58 held-out
validation probes (labels by construction, subjects differ): 8-way accuracy and the weakest-member set rule
(threshold fitted on exemplar batches, applied to probe batches). Also leave-style-out: the LDA is fitted on 6
styles and batches are formed from the 2 unseen styles (does the metric transfer to a style it never saw?).
Needs sklearn (ComfyUI venv python).
Usage: python -I eval/artpipe/style_probe_r6.py --home HOME
"""
from __future__ import annotations

import argparse, itertools, json, sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_lib_r6 as L  # noqa: E402
import set_consistency as sc  # noqa: E402


def sets_rule(zf, lab_f, zt, lab_t, n=600, seed=17, size=4, ff=0.10):
    """Threshold from batches of the fit domain, applied to batches of the test domain."""
    cf, pf = sc.make_sets(lab_f, size, n, seed)
    thr = float(np.quantile([sc.weakest_member(zf[i]) for i in cf], ff))
    ct, pt = sc.make_sets(lab_t, size, n, seed + 1)
    c = np.array([sc.weakest_member(zt[i]) for i in ct]); p = np.array([sc.weakest_member(zt[i]) for i in pt])
    return {"clean_ff": round(float(np.mean(c < thr)), 3), "catch": round(float(np.mean(p < thr)), 3), "n_clean": len(ct), "n_plant": len(pt)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); a = ap.parse_args()
    rows, h_rows, feats = L.load(a.home); n = len(rows)
    ys = np.array([r["style"] for r in rows]); yh = np.array([r["style"] for r in h_rows])
    out = {}
    names = ["siglip_so400m", "clip_vith", "csd_style", "csd_content", "dinov3_cls", "dinov3_patch_stats", "gram_vgg19", "pixel_stats"]
    combos = [(k,) for k in names] + [("siglip_so400m", "csd_style"), ("siglip_so400m", "clip_vith", "csd_style"), ("siglip_so400m", "clip_vith", "csd_style", "dinov3_patch_stats", "gram_vgg19")]
    for combo in combos:
        def z(x):
            x = x - x[:n].mean(0)
            return x / (np.linalg.norm(x[:n], axis=1).mean() + 1e-9)
        X = np.concatenate([z(feats[k].astype(np.float64)) if feats[k].shape[1] < 3000 else PCA(64, random_state=0).fit(z(feats[k].astype(np.float64))[:n]).transform(z(feats[k].astype(np.float64))) for k in combo], axis=1)
        Xe, Xh = X[:n], X[n:]
        r = {}
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xe, ys); r["lr_probe_acc"] = round(float(np.mean(lr.predict(Xh) == yh)), 3)
        lda = LDA(solver="eigen", shrinkage="auto").fit(Xe, ys); r["lda_probe_acc"] = round(float(np.mean(lda.predict(Xh) == yh)), 3)
        ze, zh = lda.transform(Xe), lda.transform(Xh)
        r["lda_sets_exemplars_to_probes"] = sets_rule(ze, ys, zh, yh)
        r["lda_sets_probes_selffit_resub"] = sets_rule(zh, yh, zh, yh)
        # leave-two-styles-out
        sty = sorted(set(ys)); hits = []
        for held in itertools.combinations(sty, 2):
            keep = ~np.isin(ys, held)
            lda2 = LDA(solver="eigen", shrinkage="auto").fit(Xe[keep], ys[keep])
            mh = np.isin(yh, held)
            if mh.sum() < 8:
                continue
            ctrl = sets_rule(lda2.transform(Xe[keep]), ys[keep], lda2.transform(Xh[mh]), yh[mh], n=200, size=3)
            hits.append(ctrl)
        r["unseen_style_pairs"] = {"n_pairs": len(hits), "mean_catch": round(float(np.mean([h["catch"] for h in hits])), 3), "mean_ff": round(float(np.mean([h["clean_ff"] for h in hits])), 3)} if hits else None
        out["+".join(combo)] = r
        print("+".join(combo), r["lr_probe_acc"], r["lda_probe_acc"], r["lda_sets_exemplars_to_probes"], r["unseen_style_pairs"])
    (Path(a.home) / "output/tuning/r6/style_probe.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

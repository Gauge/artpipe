"""Round 6: a learned style metric on the controlled set, with an honest three-way split by subject.

Subjects 0-3 of each class train the projection (shrinkage LDA on PCA-reduced, z-scored features); subjects 4-7 test (no subject
shared). Too few subjects remain to calibrate a threshold on unseen subjects, so the catch is reported at the threshold that fails exactly
10% of the test-domain clean batches (oracle: the ceiling of the score, not an adoptable calibration). Batches of 4 as in `style_set_eval_r6.py`.
Also leave-two-styles-out: the projection is trained without two styles, calibration and test use only those two styles
plus the rest (planted members come from the unseen styles), to see whether a learned metric transfers to a style it never saw.
Needs sklearn (ComfyUI venv python).  Usage: python -I eval/artpipe/style_lda_r6.py --home HOME
"""
from __future__ import annotations

import argparse, re, itertools, json, sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_lib_r6 as L  # noqa: E402
import style_set_eval_r6 as S  # noqa: E402


def build(feats, names, tr):
    parts = []
    for k in names:
        x = feats[k].astype(np.float64)
        x = x.mean(1) if x.ndim == 3 else x
        mu, sd = x[tr].mean(0), np.maximum(x[tr].std(0), 1e-6)
        x = (x - mu) / sd
        if x.shape[1] > 256:
            x = PCA(64, random_state=0).fit(x[tr]).transform(x)
        parts.append(x / np.sqrt(x.shape[1]))
    return np.concatenate(parts, 1)


def score(sim, meta, mix, calib, test, n=800, ff=0.10, exclude_styles=()):
    def w(ids):
        s = sim[np.ix_(ids, ids)]; k = len(ids); return float(((s.sum(1) - np.diag(s)) / (k - 1)).min())
    ct, pt = S.make_batches(meta, test, mix, n, 2)
    c = np.array([w(b) for b, _ in ct]); p = np.array([w(b) for b, _ in pt])
    return {"oracle_catch": round(float(np.mean(p < np.quantile(c, ff))), 3), "n_clean": len(c), "n_plant": len(p)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); a = ap.parse_args()
    meta, feats = S.load(a.home, "style")
    sub = np.array([int(re.search(r"(\d+)$", m["subject"]).group(1)) for m in meta]); sty = np.array([m["style"] for m in meta])
    tr = np.where(sub <= 3)[0]; calib = []; test = list(np.where(sub >= 4)[0])
    sets = {"csd_style": ["csd_style"], "csd+siglip": ["csd_style", "siglip_so400m"], "csd+clip+siglip": ["csd_style", "clip_vith", "siglip_so400m"],
            "csd+csdcrops+siglipcrops": ["csd_style", "csdcrops_style", "siglipcrops"], "all_semantic+gram+lowlevel": ["csd_style", "clip_vith", "siglip_so400m", "siglipcrops", "dinov3_patch_stats", "gram_vgg19", "lowlevel"]}
    out = {}
    for nm, names in sets.items():
        X = build(feats, names, tr)
        lda = LDA(solver="eigen", shrinkage="auto").fit(X[tr], sty[tr]); Z = lda.transform(X)
        Zu = L.unit(Z); sim = Zu @ Zu.T
        r = {"probe_acc_test": round(float(np.mean(lda.predict(X[test]) == sty[test])), 3)}
        for mix in ("within", "any"):
            r[mix] = score(sim, meta, mix, calib, test)
        # leave-two-styles-out on a few pairs: projection never saw them
        styles = sorted(set(sty)); res = {"within": [], "any": []}
        for held in [("cel_anime", "flat_vector"), ("painterly", "pixel_art"), ("photoreal", "toon_3d"), ("line_art", "semi_real")]:
            keep = tr[~np.isin(sty[tr], held)]
            lda2 = LDA(solver="eigen", shrinkage="auto").fit(X[keep], sty[keep]); Z2 = L.unit(lda2.transform(X)); sim2 = Z2 @ Z2.T
            # planted/clean batches built only from the held-out styles, so every style in the batch is unseen
            sel = lambda idx: [i for i in idx if sty[i] in held]
            for mix in ("within", "any"):
                try:
                    res[mix].append(score(sim2, meta, mix, [], sel(test), n=300))
                except Exception as e:  # too few images per style for batches of 4
                    res[mix].append({"error": str(e)[:60]})
        r["unseen_styles"] = {k: [{kk: vv for kk, vv in x.items() if kk in ("oracle_catch",)} for x in v] for k, v in res.items()}
        out[nm] = r
        print(nm, r["probe_acc_test"], "within", r["within"], "any", r["any"], "\n   unseen", r["unseen_styles"]["within"][:2])
    (Path(a.home) / "output/tuning/r6/style_lda.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

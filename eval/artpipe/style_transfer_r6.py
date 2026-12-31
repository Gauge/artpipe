"""Round 6: does the learned style metric (LDA on CSD + crop encoders, fitted on the 384 controlled images) transfer to other images?

Applies the projection to the 58 held-out validation probes (same generator and style phrases, other subjects) and to the 128 Civitai
exemplars (real third-party art, noisy tag labels): 8-way accuracy and the batch rule (4 images) at the oracle 10%-false-fail
threshold of each target set. Needs sklearn.  Usage: python -I eval/artpipe/style_transfer_r6.py --home HOME
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_lib_r6 as L  # noqa: E402
import style_final_r6 as F  # noqa: E402
import set_consistency as sc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); a = ap.parse_args(); home = Path(a.home)
    meta, feats = F.load_all(home)
    sty = np.array([m["style"] for m in meta])
    rows, h_rows, _ = L.load(home); n = len(rows)
    t = {}
    for nm in ("csdcrops", "siglipcrops"):
        with np.load(home / f"output/tuning/r6/cache/s186_{nm}.npz") as z:
            t.update({k[2:]: z[k] for k in z.files})
    with np.load(home / "output/tuning/style_encoder_cache/csd_186.npz") as z:
        t["csd_style"] = z["f_csd_style"]
    out = {}
    for nm, names in {"csd": ["csd_style"], "csd+csdcrops+siglipcrops": ["csd_style", "csdcrops_style", "siglipcrops"]}.items():
        fit = np.arange(len(meta)); parts_fit, parts_t = [], []
        for k in names:
            x = feats[k].astype(np.float64); x = x.mean(1) if x.ndim == 3 else x
            y = t[k].astype(np.float64); y = y.mean(1) if y.ndim == 3 else y
            mu, sd = x.mean(0), np.maximum(x.std(0), 1e-6); x = (x - mu) / sd; y = (y - mu) / sd
            if x.shape[1] > 256:
                pca = PCA(64, random_state=0).fit(x); x, y = pca.transform(x), pca.transform(y)
            parts_fit.append(x / np.sqrt(x.shape[1])); parts_t.append(y / np.sqrt(x.shape[1]))
        X, Y = np.concatenate(parts_fit, 1), np.concatenate(parts_t, 1)
        lda = LDA(solver="eigen", shrinkage="auto").fit(X, sty); Z = lda.transform(Y)
        r = {}
        for dom, sl, labs in (("probes", slice(n, None), [h["style"] for h in h_rows]), ("civitai_exemplars", slice(0, n), [e["style"] for e in rows])):
            pred = lda.predict(Y[sl]); acc = float(np.mean(pred == np.array(labs)))
            c, p = sc.make_sets(labs, 4, 800, 17)
            dec = sc.decide(Z[sl], c, p)
            r[dom] = {"acc8": round(acc, 3), "oracle_catch_at_10pct_ff": dec["catch"], "clean_ff": dec["clean_false_fail"]}
        out[nm] = r; print(nm, r)
    (home / "output/tuning/r6/style_transfer.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

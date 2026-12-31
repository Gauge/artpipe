"""Round 6 style set-consistency, final protocol on 48 subjects (16 objects, 16 scenes, 16 characters) x 8 styles = 384 images.

Per class: subjects 0-7 fit (projection), 8-11 calibrate (threshold + choice of rule), 12-15 test. No subject is shared.
Rules: weakest member of a batch of 4 (3 of one style + 1 of another for planted; 4 of one style for clean), over
(a) the cosine of single centred encoders and (b) a shrinkage LDA on z-scored, PCA-reduced encoder sets fitted on the fit subjects.
The rule is chosen by its calibration-domain catch at a calibration threshold failing 10% of clean batches; only that rule is then
scored on the test subjects with the calibration threshold: clean false-fail, catch, per planted style pair.
`within` = batches inside one subject class, `any` = across classes. Bar: catch >= 0.90 at false-fail <= 0.10 (test domain).
Needs sklearn (ComfyUI venv python).  Usage: python -I eval/artpipe/style_final_r6.py --home HOME
"""
from __future__ import annotations

import argparse, json, re, sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_lib_r6 as L  # noqa: E402
import style_set_eval_r6 as S  # noqa: E402


def load_all(home):
    home = Path(home)
    m1 = json.loads((home / "output/tuning/r6/meta_style.json").read_text()); m2 = json.loads((home / "output/tuning/r6/meta_style2.json").read_text())
    f1, f2 = S.load(home, "style")[1], S.load(home, "style2")[1]
    feats = {k: np.concatenate([f1[k], f2[k]]) for k in f1 if k in f2}
    return m1 + m2, feats


def sidx(m):
    return int(re.search(r"(\d+)$", m["subject"]).group(1))


def build(feats, names, fit):
    parts = []
    for k in names:
        x = feats[k].astype(np.float64); x = x.mean(1) if x.ndim == 3 else x
        mu, sd = x[fit].mean(0), np.maximum(x[fit].std(0), 1e-6); x = (x - mu) / sd
        if x.shape[1] > 256:
            x = PCA(64, random_state=0).fit(x[fit]).transform(x)
        parts.append(x / np.sqrt(x.shape[1]))
    return np.concatenate(parts, 1)


def wm(sim, ids):
    s = sim[np.ix_(ids, ids)]; k = len(ids); return float(((s.sum(1) - np.diag(s)) / (k - 1)).min())


def calibrated(sim, meta, mix, calib, test, n=1500, ff=0.10, only=None, q=None):
    cc, pc = S.make_batches(meta, calib, mix, n, 1, only=only)
    c0 = np.array([wm(sim, b) for b, _ in cc]); p0 = np.array([wm(sim, b) for b, _ in pc])
    thr = float(np.quantile(c0, ff if q is None else q))
    ct, pt = S.make_batches(meta, test, mix, n, 2, only=only)
    c1 = np.array([wm(sim, b) for b, _ in ct]); p1 = np.array([wm(sim, b) for b, _ in pt])
    pair = {}
    for (b, (s, t)), v in zip(pt, p1):
        pair.setdefault(f"{s}>{t}", []).append(v < thr)
    return {"calib_catch": round(float(np.mean(p0 < thr)), 3), "test_ff": round(float(np.mean(c1 < thr)), 3), "test_catch": round(float(np.mean(p1 < thr)), 3),
            "test_oracle_catch": round(float(np.mean(p1 < np.quantile(c1, ff))), 3), "n_test_clean": len(c1), "n_test_plant": len(p1),
            "weakest_style_pairs": dict(sorted(((k, round(float(np.mean(v)), 2)) for k, v in pair.items() if len(v) >= 8), key=lambda kv: kv[1])[:5])}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); a = ap.parse_args()
    meta, feats = load_all(a.home)
    sub = np.array([sidx(m) for m in meta]); sty = np.array([m["style"] for m in meta])
    fit = np.where(sub <= 7)[0]; calib = list(np.where((sub >= 8) & (sub <= 11))[0]); test = list(np.where(sub >= 12)[0])
    cands = {}
    for k in ("csd_style", "csd_content", "clip_vith", "siglip_so400m", "siglip2_so400m", "siglipcrops", "csdcrops_style", "csdcrops_content", "dinov3_patch_stats", "gram_vgg19", "lowlevel"):
        if k in feats:
            x = feats[k].astype(np.float64); x = x.mean(1) if x.ndim == 3 else x; x = x - x[fit].mean(0)
            if k == "lowlevel":
                x = x / np.maximum(x[fit].std(0), 1e-6) if False else x / np.maximum(feats[k][fit].std(0), 1e-6)
            u = L.unit(x); cands[f"cos:{k}"] = u @ u.T
    sets = {"csd": ["csd_style"], "csd+csdcrops+siglipcrops": ["csd_style", "csdcrops_style", "siglipcrops"], "csd+clip+siglip": ["csd_style", "clip_vith", "siglip_so400m"],
            "csd+siglip": ["csd_style", "siglip_so400m"], "semantic+local": ["csd_style", "clip_vith", "siglip_so400m", "siglipcrops", "dinov3_patch_stats", "gram_vgg19", "lowlevel"]}
    accs = {}
    for nm, names in sets.items():
        names = [k for k in names if k in feats]
        X = build(feats, names, fit)
        lda = LDA(solver="eigen", shrinkage="auto").fit(X[fit], sty[fit]); Z = L.unit(lda.transform(X)); cands[f"lda:{nm}"] = Z @ Z.T
        accs[nm] = {"fit_acc": round(float(np.mean(lda.predict(X[fit]) == sty[fit])), 3), "test_acc": round(float(np.mean(lda.predict(X[test]) == sty[test])), 3)}
    unseen = {}
    for nm in ("csd", "csd+csdcrops+siglipcrops", "csd+clip+siglip"):
        names = [k for k in sets[nm] if k in feats]
        for mix in ("within", "any"):
            rows = []
            for held in [("cel_anime", "flat_vector"), ("painterly", "pixel_art"), ("photoreal", "toon_3d"), ("line_art", "semi_real")]:
                keep = fit[~np.isin(sty[fit], held)]
                X = build(feats, names, keep)
                lda2 = LDA(solver="eigen", shrinkage="auto").fit(X[keep], sty[keep]); Z2 = L.unit(lda2.transform(X))
                rows.append({"held": "|".join(held), **calibrated(Z2 @ Z2.T, meta, mix, calib, test, n=800, only=list(held))})
            unseen[f"{nm}:{mix}"] = {"mean_test_ff": round(float(np.mean([r["test_ff"] for r in rows])), 3), "mean_test_catch": round(float(np.mean([r["test_catch"] for r in rows])), 3),
                                     "mean_oracle_catch": round(float(np.mean([r["test_oracle_catch"] for r in rows])), 3), "pairs": [{k: r[k] for k in ("held", "test_ff", "test_catch", "test_oracle_catch")} for r in rows]}
            print("unseen", nm, mix, {k: v for k, v in unseen[f"{nm}:{mix}"].items() if k != "pairs"})
    out = {"unseen_styles": unseen, "n_images": len(meta), "split": {"fit": len(fit), "calib": len(calib), "test": len(test)}, "lda_accuracy": accs, "rules": {}, "chosen": {}}
    for mix in ("within", "any"):
        res = {k: calibrated(sim, meta, mix, calib, test) for k, sim in cands.items()}
        out["rules"][mix] = res
        best = max(res, key=lambda k: res[k]["calib_catch"])
        out["chosen"][mix] = {"rule": best, **res[best]}
        print(mix, "chosen", best, {k: v for k, v in res[best].items() if k != "weakest_style_pairs"}, res[best]["weakest_style_pairs"])
        for k, v in sorted(res.items(), key=lambda kv: -kv[1]["test_catch"])[:6]:
            print("   ", f"{k:34s} calib {v['calib_catch']:.2f} | test ff {v['test_ff']:.2f} catch {v['test_catch']:.2f} oracle {v['test_oracle_catch']:.2f}")
    (Path(a.home) / "output/tuning/r6/style_final.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

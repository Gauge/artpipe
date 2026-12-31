"""Round 8: per-kind fusion of the independent checks (and Swift's whole-image verdict) on the aligned and the unaligned set.

Cross-fit by character: fit on the even-indexed characters, score the odd ones, and the reverse; every number below is held out.
Per kind: logistic regression (kind vs clean) on standardised features (missing values imputed with the fit-half median, plus a missing flag);
threshold = quantile of the fit half's clean scores. The union ORs the five kind detectors. The per-kind false-fail budget is set so the
union's false-fail on the fit half is about --target (declared up front, not tuned on the held-out half).
Feature groups can be switched: --groups palette,region_embedding,... ; --swift FILE adds Swift's verdict as a feature and as an OR rule.
Usage: python -I reviewer_fuse_r8.py --checks ROWS.json --set aligned|unaligned [--groups ...] [--verdict swift=FILE ...] [--join florence_rows.json] [--extra tools_all.json]
"""
from __future__ import annotations

import argparse, json, warnings
import numpy as np
warnings.filterwarnings("ignore")

GROUPS = {
    "palette": ["pal_l1", "pal_max"],
    "region_embedding": ["emb_whole", "emb_head", "emb_hand"],
    "quality": ["q_sharp", "q_clean", "q_anatomy", "qd_sharp", "qd_clean", "qd_anatomy"],
    "body_ratios": ["ratio_max", "ratio_mean", "ratio_n", "r_leg_torso", "r_upper_fore", "r_arm_torso", "r_thigh_shin", "r_shoulder_torso"],
    "hair_surface": ["hair_cellvar_c", "hair_de", "hair_dab", "hair_cellvar_d"],
    "hand_state": ["hand_n_c", "hand_n_r", "hand_lost", "hand_kp_c", "hand_de", "hand_tex"],
    "tag_shift": ["tag_miss", "tag_miss_col", "tag_new_col", "tag_cos"],
    "silhouette_shape": ["sil_h", "sil_area"],
}
EXTRA = ["kp_max", "kp_mean", "seg_ratio_max", "seg_ratio_mean", "leg_torso", "tile_max", "tile_p90", "hand_de", "hand_var", "head_de", "head_var", "head_dl", "head_cellvar", "sil_iou", "sil_w", "sil_area"]


def load_verdicts(files):
    """NAME=FILE (JSON lines with id and flag) -> {name: {id: 0/1}}; a repeated file for one name is merged."""
    out = {}
    for spec in files:
        name, f = spec.split("=", 1); d = out.setdefault(name, {})
        for l in open(f):
            r = json.loads(l)
            if r.get("flag") is not None:
                d[r["id"]] = 1.0 if r["flag"] else 0.0
    return out


def matrix(rows, feats, fit_mask):
    X = np.array([[r.get(f, np.nan) if r.get(f) is not None else np.nan for f in feats] for r in rows], float)
    X[~np.isfinite(X)] = np.nan
    miss = np.isnan(X); med = np.nanmedian(np.where(fit_mask[:, None], X, np.nan), 0); med = np.where(np.isnan(med), 0, med)
    X = np.where(miss, med, X)
    keep = miss.any(0); return np.hstack([X, miss[:, keep].astype(float)])


def run(rows, feats, verdicts, scale, label, show=True, C=0.3):
    """Stage 1 (all rows): per-kind local detectors, cross-fit by character; each row gets a held-out margin per kind (score - threshold).
    Stage 2 (rows that have every verdict): per-kind logistic over [margin, verdicts], again cross-fit; also plain OR rules."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    idx = np.array([r["case_idx"] for r in rows]); lab = np.array([r["label"] == "bad" for r in rows]); gate = np.array([r["gate"] for r in rows])
    gates = sorted({g for g in gate[lab]}); halves = [idx % 2 == 0, idx % 2 == 1]
    budget = scale * 0.10 / len(gates); M = np.zeros((len(rows), len(gates))); hit = np.zeros(len(rows), bool)
    for fit, test in (halves, halves[::-1]):
        base = matrix(rows, feats, fit)
        for k, g in enumerate(gates):
            sel = fit & (lab & (gate == g) | ~lab)
            if (lab & (gate == g) & fit).sum() < 3:
                M[test, k] = -9.0; continue
            sc = StandardScaler().fit(base[sel]); m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(base[sel]), lab[sel])
            sco = m.decision_function(sc.transform(base)); th = np.quantile(sco[fit & ~lab], 1 - budget)
            M[test, k] = (sco - th)[test]; hit[test] |= (sco > th)[test]
    out = {}
    def rep(name, h, use):
        o = {"catch": float(h[lab & use].mean()), "ff": float(h[~lab & use].mean()), "n_bad": int((lab & use).sum()), "n_clean": int((~lab & use).sum()), "by_kind": {g: float(h[lab & use & (gate == g)].mean()) for g in gates}}
        out[name] = o
        real = np.array([bool(r.get("real")) for r in rows])
        if real.any():
            o["real_caught"] = float(h[real & use].mean()); o["n_real"] = int((real & use).sum())
        if show:
            print(f"  {label:20s} {name:36s} catch {o['catch']:.3f} ff {o['ff']:.3f} (n {o['n_bad']}/{o['n_clean']})  " + " ".join(f"{g[:4]} {v:.2f}" for g, v in o["by_kind"].items()) + (f"  | real-defect renders caught {o['real_caught']:.2f} (n {o['n_real']})" if "real_caught" in o else ""))
    allrows = np.ones(len(rows), bool); rep("local checks (all rows)", hit, allrows)
    if verdicts:
        names = list(verdicts); V = np.array([[verdicts[n].get(r["id"], np.nan) for n in names] for r in rows]); use = ~np.isnan(V).any(1)
        rep("local checks (verdict rows)", hit, use)
        for k, n in enumerate(names):
            rep(f"{n} alone", np.nan_to_num(V[:, k]) > 0.5, use); rep(f"local OR {n}", hit | (np.nan_to_num(V[:, k]) > 0.5), use)
        if len(names) > 1:
            anyv = (np.nan_to_num(V) > 0.5).any(1); rep("local OR any verdict", hit | anyv, use)
        # stage 2
        fz = np.zeros(len(rows), bool)
        for fit, test in (halves, halves[::-1]):
            fit, test = fit & use, test & use
            for k, g in enumerate(gates):
                X = np.hstack([M[:, [k]], np.nan_to_num(V)]); sel = fit & (lab & (gate == g) | ~lab)
                if (lab & (gate == g) & fit).sum() < 3 or (~lab & fit).sum() < 5:
                    continue
                sc = StandardScaler().fit(X[sel]); m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X[sel]), lab[sel])
                sco = m.decision_function(sc.transform(X)); th = np.quantile(sco[fit & ~lab], 1 - budget); fz[test] |= (sco > th)[test]
        rep("fused (margin + " + "+".join(names) + ")", fz, use)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checks", required=True); ap.add_argument("--set", required=True); ap.add_argument("--groups", default="all")
    ap.add_argument("--verdict", action="append", default=[], help="NAME=FILE.jsonl (id, flag)"); ap.add_argument("--join", action="append", default=[], help="extra feature rows JSON (id + numeric columns)"); ap.add_argument("--extra"); ap.add_argument("--scale", type=float, default=0.5); ap.add_argument("--per-group", action="store_true"); a = ap.parse_args()
    blob = json.loads(open(a.checks).read()); rows = [r for r in blob["rows"] if r["set"] == a.set]
    names = list(GROUPS) if a.groups == "all" else a.groups.split(",")
    feats = [f for n in names for f in GROUPS[n]]
    if a.extra:
        ex = {r["id"]: r for r in json.loads(open(a.extra).read())}
        for r in rows:
            e = ex.get(r["id"])
            if e:
                r.update({"x_" + k: e[k] for k in EXTRA if k in e})
        feats += ["x_" + k for k in EXTRA]
    verdicts = load_verdicts(a.verdict) if a.verdict else None
    for jf in a.join:
        jr = {r["id"]: r for r in json.loads(open(jf).read())}
        cols = sorted({k for r in jr.values() for k in r if k != "id"})
        rows = [r for r in rows if r["id"] in jr]   # only rows that have the joined features (a missing-flag would leak the label)
        for r in rows:
            r.update(jr[r["id"]])
        feats += cols
    print(f"set {a.set}: rows {len(rows)} ({sum(r['label'] == 'bad' for r in rows)} plants, {sum(r['label'] == 'clean' for r in rows)} clean); groups {names}{' + aligned extras' if a.extra else ''}")
    run(rows, feats, verdicts, a.scale, "all selected groups")
    if a.per_group:
        for n in names:
            run(rows, GROUPS[n], None, a.scale, f"group {n}")


if __name__ == "__main__":
    main()

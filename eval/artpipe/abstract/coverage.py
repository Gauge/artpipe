"""Experiment 1: how much of an image can a reviewer skip? Coverage of labelled flaw boxes by priority orderings.

For each ordering (a priority map from maps.py, or a combination) the image area is ranked; for a budget b (share of image area)
a finding counts as covered when at least half of its box lies in the top-b area. Two selections:
  pixel   the top-b pixels (an ideal mask)
  tile    an 8x8 grid of tiles ranked by mean priority, top ceil(64 b) tiles (what a crop-based reviewer can actually send)
Findings are split into local (box area <= 25% of the image) and global (larger: whole-image softness, washes), and by severity.
The learned combination is a logistic model on per-pixel percentile ranks of the maps, fitted with whole design families held out
(6 folds by family), so no image's own boxes, nor its family's, are in its fit.

Usage: python -I coverage.py --labels LABELS.jsonl --maps MAPS_DIR --out OUT_DIR
"""
from __future__ import annotations

import argparse, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np

BUDGETS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
SHOW = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9]
SINGLE = ["depth", "subject", "sal_sr", "sal_fg", "edges", "lap", "parts", "pose", "centre"]
GRID = 8
LOCAL_MAX = 0.25


def pct_rank(a):
    """Per-image percentile rank in [0, 1]; ties broken by a tiny centre prior added by the caller."""
    flat = a.ravel()
    order = np.argsort(flat, kind="stable")
    r = np.empty(flat.size, np.float32); r[order] = np.arange(flat.size, dtype=np.float32) / max(1, flat.size - 1)
    return r.reshape(a.shape)


def load_maps(path):
    z = np.load(path)
    m = {k: z[k].astype(np.float32) for k in SINGLE if k in z.files}
    if "pose" not in m:
        m["pose"] = np.zeros_like(m["depth"])
    tie = 1e-3 * m["centre"]
    ranks = {k: pct_rank(v + tie) for k, v in m.items()}
    return m, ranks, bool(m["pose"].max() > 0)


def combos(m, r):
    """Combined orderings, all from percentile ranks except where a mask gate is the point."""
    subj = (m["subject"] > 0.5).astype(np.float32)
    near = (r["depth"] > 0.5).astype(np.float32)
    return {
        "subject>depth": subj + 0.999 * r["depth"],          # subject first, front to back inside it
        "subject>edges": subj + 0.999 * r["edges"],
        "subject>parts": subj + 0.999 * r["parts"],
        "depth>edges": near + 0.999 * r["edges"],            # nearer half first, detail order inside each half
        "mean(depth,edges)": (r["depth"] + r["edges"]) / 2,
        "mean(subject,edges)": (r["subject"] + r["edges"]) / 2,
        "mean(subject,depth,edges,parts)": (r["subject"] + r["depth"] + r["edges"] + r["parts"]) / 4,
        "mean(sal_fg,edges)": (r["sal_fg"] + r["edges"]) / 2,
        "pose|subject>edges": np.maximum(r["pose"] * (m["pose"] > 0.05), 0) * 2 + subj + 0.999 * r["edges"],
    }


def feats(r, m):
    keys = SINGLE
    base = [r[k] for k in keys]
    subj = (m["subject"] > 0.5).astype(np.float32)
    inter = [r["edges"] * r["subject"], r["depth"] * r["edges"], r["parts"] * r["subject"], r["lap"] * r["subject"], subj]
    return np.stack(base + inter, -1)


def box_px(box, h, w):
    x0, y0, x1, y1 = box
    return (int(math.floor(y0 * h)), int(math.ceil(y1 * h)), int(math.floor(x0 * w)), int(math.ceil(x1 * w)))


def tile_score(prio):
    h, w = prio.shape
    ys = np.linspace(0, h, GRID + 1).astype(int); xs = np.linspace(0, w, GRID + 1).astype(int)
    t = np.array([[prio[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean() for j in range(GRID)] for i in range(GRID)])
    return t, ys, xs


def masks_for(prio):
    """Top-b pixel masks and tile masks for every budget."""
    h, w = prio.shape
    flat = np.sort(prio.ravel())[::-1]
    pix = {}
    for b in BUDGETS:
        k = max(1, int(round(b * flat.size)))
        pix[b] = prio >= flat[k - 1]
    t, ys, xs = tile_score(prio)
    order = np.argsort(-t.ravel(), kind="stable")
    til = {}
    for b in BUDGETS:
        k = max(1, int(math.ceil(b * GRID * GRID - 1e-9)))
        sel = np.zeros(GRID * GRID, bool); sel[order[:k]] = True
        mk = np.zeros((h, w), bool)
        for idx in np.nonzero(sel)[0]:
            i, j = divmod(idx, GRID); mk[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = True
        til[b] = mk
    return pix, til


def covered(mask, box):
    h, w = mask.shape
    y0, y1, x0, x1 = box_px(box, h, w)
    sub = mask[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
    return float(sub.mean()) if sub.size else 0.0


def fit_learned(rows, data, folds=6, seed=17):
    """Logistic model per pixel, family-held-out. Returns {id: priority map}."""
    from sklearn.linear_model import LogisticRegression
    fams = sorted({r["family"] for r in rows})
    rng = np.random.default_rng(seed); rng.shuffle(fams)
    fold_of = {f: i % folds for i, f in enumerate(fams)}
    samples = {}
    for r in rows:
        m, rk, _ = data[r["id"]]
        F = feats(rk, m); h, w = F.shape[:2]
        y = np.zeros((h, w), np.float32); wt = np.zeros((h, w), np.float32)
        for f in r["findings"]:
            y0, y1, x0, x1 = box_px(f["box"], h, w)
            if (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]) > LOCAL_MAX:
                continue
            area = max(1, (y1 - y0) * (x1 - x0))
            y[y0:y1, x0:x1] = 1; wt[y0:y1, x0:x1] += (2.0 if f["severity"] == "major" else 1.0) / area
        sub = rng.random((h, w)) < 0.08
        pos = y > 0
        wt[~pos] = (wt[pos].sum() / max(1, (~pos).sum())) if pos.any() else 0
        keep = sub | pos
        samples[r["id"]] = (F[keep], y[keep], wt[keep])
    out = {}
    for k in range(folds):
        tr = [r["id"] for r in rows if fold_of[r["family"]] != k and samples[r["id"]][0].size]
        X = np.concatenate([samples[i][0] for i in tr]); Y = np.concatenate([samples[i][1] for i in tr]); W = np.concatenate([samples[i][2] for i in tr])
        ok = W > 0
        clf = LogisticRegression(max_iter=500, C=1.0).fit(X[ok], Y[ok], sample_weight=W[ok] / W[ok].mean())
        for r in rows:
            if fold_of[r["family"]] == k:
                m, rk, _ = data[r["id"]]
                F = feats(rk, m)
                out[r["id"]] = clf.decision_function(F.reshape(-1, F.shape[-1])).reshape(F.shape[:2]).astype(np.float32)
    coef = LogisticRegression(max_iter=500).fit(
        np.concatenate([s[0] for s in samples.values() if s[0].size])[::3], np.concatenate([s[1] for s in samples.values() if s[0].size])[::3],
        sample_weight=np.concatenate([s[2] for s in samples.values() if s[0].size])[::3] + 1e-9).coef_[0]
    names = SINGLE + ["edges*subject", "depth*edges", "parts*subject", "lap*subject", "subject_mask"]
    return out, dict(zip(names, np.round(coef, 3).tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--maps", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.labels)]
    rows = [r for r in rows if (Path(a.maps) / f"{r['id']}.npz").exists()]
    data = {r["id"]: load_maps(Path(a.maps) / f"{r['id']}.npz") for r in rows}
    learned, coef = fit_learned(rows, data)
    rng = np.random.default_rng(17)
    recs = []   # one per (finding, ordering, selection, budget): fraction covered
    img_recs = []
    for r in rows:
        m, rk, has_pose = data[r["id"]]
        orders = {k: rk[k] for k in SINGLE}
        orders.update(combos(m, rk))
        orders["learned"] = learned[r["id"]]
        orders["random"] = rng.random(rk["depth"].shape).astype(np.float32)
        for name, prio in orders.items():
            pix, til = masks_for(prio)
            for sel, mk in (("pixel", pix), ("tile", til)):
                for b in BUDGETS:
                    fr = [covered(mk[b], f["box"]) for f in r["findings"]]
                    for f, c in zip(r["findings"], fr):
                        area = (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1])
                        recs.append((r["id"], r["style"], r["group"], r["role"], f["severity"], f["kind"], "local" if area <= LOCAL_MAX else "global",
                                     name, sel, b, c))
        img_recs.append({"id": r["id"], "style": r["style"], "group": r["group"], "has_pose": has_pose, "n_findings": len(r["findings"])})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "style", "group", "role", "severity", "kind", "extent", "order", "sel", "budget", "frac"]
    with open(out / "coverage_rows.jsonl", "w") as fh:
        for rec in recs:
            fh.write(json.dumps(dict(zip(cols, rec))) + "\n")
    summary = summarise(recs)
    summary["learned_coef"] = coef
    summary["images"] = len(rows); summary["with_pose"] = sum(i["has_pose"] for i in img_recs)
    (out / "coverage_summary.json").write_text(json.dumps(summary, indent=1))
    print(render(summary))
    (out / "coverage_tables.md").write_text(render(summary))


def summarise(recs):
    agg = defaultdict(lambda: [0, 0, 0.0])
    for (iid, style, group, role, sev, kind, ext, name, sel, b, c) in recs:
        for subset in ("all", f"sev:{sev}", f"ext:{ext}", f"ext:{ext}|sev:{sev}", f"style:{style}|ext:{ext}", f"group:{group}|ext:{ext}", f"kind:{kind}|ext:{ext}"):
            k = (subset, name, sel, b)
            agg[k][0] += 1; agg[k][1] += c >= 0.5; agg[k][2] += c
    res = defaultdict(dict)
    for (subset, name, sel, b), (n, hit, fsum) in agg.items():
        res[f"{subset}|{sel}"].setdefault(name, {})[str(b)] = {"n": n, "covered": round(hit / n, 4), "mean_frac": round(fsum / n, 4)}
    return {"curves": res}


def render(s):
    lines = []
    cur = s["curves"]
    for subset in ("all|pixel", "sev:major|pixel", "ext:local|pixel", "ext:local|sev:major|pixel", "ext:global|pixel",
                   "all|tile", "sev:major|tile", "ext:local|tile", "ext:local|sev:major|tile"):
        if subset not in cur:
            continue
        d = cur[subset]
        n = next(iter(d.values()))["0.1"]["n"]
        lines.append(f"\n### {subset} (n={n} findings): share with >= 50% of the box in the top b of area\n")
        lines.append("| ordering | " + " | ".join(f"{int(b*100)}%" for b in SHOW) + " | AUC |")
        lines.append("|---|" + "---|" * (len(SHOW) + 1))
        rows = []
        for name, c in d.items():
            ys = [c[str(b)]["covered"] for b in BUDGETS]
            auc = float(np.trapz([0] + ys, [0] + BUDGETS))
            rows.append((auc, name, ys))
        for auc, name, ys in sorted(rows, reverse=True):
            lines.append(f"| {name} | " + " | ".join(f"{y*100:.0f}" for y, b in zip(ys, BUDGETS) if b in SHOW) + f" | {auc:.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()

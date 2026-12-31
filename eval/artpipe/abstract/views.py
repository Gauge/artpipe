"""Experiment 2: compare a reference and a render in abstraction views that drop nuisance variables.

The pair is unaligned (other pose, view or crop), so every measure is a distribution or shape statistic, never a pixel difference.
Views (subject pixels from the BiRefNet-lite mask of maps.py; whole image when the mask is under 2% of the frame):
  colour raw       Oklab of subject pixels against the reference palette (k=8): histogram total variation, share of new colours
  colour norm      the same after a grey-world illuminant correction, with lightness down-weighted (x0.25): lighting shifts are not flaws
  palette          flat palette quantisation of each image (k=6) and a symmetric chamfer distance between palettes (raw and normalised)
  parts (colour)   each reference palette cluster is a design part; its area share in the render against the reference (normalised colour)
  parts (pose)     DWPose regions (head, torso, arms, legs, hands): normalised-colour histogram distance per region, worst region
  silhouette       Hu moments, solidity, holes and components of the mask
  edges            edge density inside the subject (scale-free: edge pixels / sqrt(area)) and edge orientation histogram
  skeleton         DWPose bone lengths relative to the torso (pose-agnostic log ratios), hand keypoint counts
  depth            Depth Anything V2 Small: share of strong depth steps inside the subject and the subject's depth spread

Usage: python -I views.py --truth TRUTH.json --maps MAPS_DIR [--ref-maps DIR] --set NAME --out ROWS.json
       python -I views.py --eval ROWS.json [--labels LABELS.jsonl] --out REPORT_PART.md
TRUTH.json rows carry id, style, subject, cond, ref, cand, defect, kinds (r12 set or r8 truth format).
"""
from __future__ import annotations

import argparse, json, math, os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

WORK = 384
BONES = {"upper_arm": (5, 7, 6, 8), "fore_arm": (7, 9, 8, 10), "thigh": (11, 13, 12, 14), "shin": (13, 15, 14, 16)}
REGIONS = {"head": [0, 1, 2, 3, 4], "torso": [5, 6, 11, 12], "l_arm": [5, 7, 9], "r_arm": [6, 8, 10], "l_leg": [11, 13, 15], "r_leg": [12, 14, 16],
           "l_hand": list(range(91, 112)), "r_hand": list(range(112, 133))}
CONF = 0.3


# ---------------------------------------------------------------- colour helpers
def srgb_to_oklab(rgb):
    c = rgb.astype(np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
    M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
    lms = np.cbrt(np.maximum(c @ M1.T, 0))
    return lms @ M2.T


def greyworld(rgb, mask=None):
    """Von Kries scaling so the image's mean colour is neutral (illuminant correction), on all pixels."""
    f = rgb.reshape(-1, 3).astype(np.float32)
    mean = f.mean(0) + 1e-3
    return np.clip(rgb.astype(np.float32) * (mean.mean() / mean), 0, 255)


def norm_space(lab):
    out = lab.copy(); out[..., 0] *= 0.25
    return out


def kmeans(x, k, seed=17):
    import cv2
    x = np.ascontiguousarray(x, np.float32)
    k = max(1, min(k, len(x)))
    cv2.setRNGSeed(seed)
    _, lbl, cen = cv2.kmeans(x, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4), 3, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(lbl.ravel(), minlength=k).astype(np.float32); w /= w.sum()
    return cen, w


def assign(x, cen):
    d = ((x[:, None, :] - cen[None]) ** 2).sum(-1)
    return d.argmin(1), np.sqrt(d.min(1))


def sub(x, n=6000, seed=0):
    if len(x) <= n:
        return x
    return x[np.random.default_rng(seed).choice(len(x), n, replace=False)]


# ---------------------------------------------------------------- per-image features
def image_feats(path, npz):
    import cv2
    z = np.load(npz)
    subj = z["subject"]; h, w = subj.shape
    rgb = np.asarray(Image.open(path).convert("RGB").resize((w, h), Image.LANCZOS))
    w0, h0 = [int(v) for v in z["orig"]]
    m = subj > 0.5
    if m.mean() < 0.02:
        m = np.ones_like(m)
    lab = srgb_to_oklab(rgb)
    labn = norm_space(srgb_to_oklab(greyworld(rgb)))
    kps = json.loads(str(z["keypoints"]))
    kp = None
    if kps:   # largest figure by keypoint spread
        arrs = [np.array(k, np.float32) for k in kps]
        arrs = [a for a in arrs if (a[:17, 2] > CONF).sum() >= 4]
        if arrs:
            a = max(arrs, key=lambda a: np.ptp(a[a[:, 2] > CONF, 1]) if (a[:, 2] > CONF).any() else 0)
            a = a.copy(); a[:, 0] *= w / w0; a[:, 1] *= h / h0
            kp = a
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(grey, (3, 3), 0), 60, 140) > 0
    gx, gy = cv2.Sobel(grey.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(grey.astype(np.float32), cv2.CV_32F, 0, 1)
    return {"rgb": rgb, "mask": m, "lab": lab, "labn": labn, "kp": kp, "edges": edges, "ang": np.arctan2(gy, gx), "depth": z["depth"]}


def sil_stats(m):
    import cv2
    mu8 = m.astype(np.uint8)
    hu = cv2.HuMoments(cv2.moments(mu8, binaryImage=True)).ravel()[:4]
    loghu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    cnts, hier = cv2.findContours(mu8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    outer = [c for c, hh in zip(cnts, hier[0]) if hh[3] < 0] if cnts else []
    holes = sum(1 for c, hh in zip(cnts, hier[0]) if hh[3] >= 0 and cv2.contourArea(c) > 0.0005 * m.size) if cnts else 0
    big = [c for c in outer if cv2.contourArea(c) > 0.002 * m.size]
    area = float(m.sum())
    hull = cv2.convexHull(np.concatenate(big)) if big else None
    solidity = area / max(1.0, cv2.contourArea(hull)) if hull is not None else 1.0
    return loghu, solidity, holes, len(big)


def region_masks(kp, shape):
    h, w = shape
    out = {}
    if kp is None:
        return out
    scale = max(np.ptp(kp[kp[:, 2] > CONF, 1]) if (kp[:, 2] > CONF).any() else 0, 1)
    for name, idx in REGIONS.items():
        pts = kp[idx]; pts = pts[pts[:, 2] > CONF]
        if len(pts) < (3 if "hand" in name else 2):
            continue
        pad = 0.06 * scale if name != "head" else 0.1 * scale
        x0, y0 = np.clip(pts[:, :2].min(0) - pad, 0, [w - 1, h - 1]).astype(int)
        x1, y1 = np.clip(pts[:, :2].max(0) + pad, 0, [w - 1, h - 1]).astype(int)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        mk = np.zeros(shape, bool); mk[y0:y1 + 1, x0:x1 + 1] = True
        out[name] = mk
    return out


def bone_ratios(kp):
    if kp is None:
        return {}
    def L(i, j):
        if kp[i, 2] > CONF and kp[j, 2] > CONF:
            return float(np.hypot(*(kp[i, :2] - kp[j, :2])))
        return None
    tor = [x for x in (L(5, 11), L(6, 12)) if x]
    if not tor:
        return {}
    T = max(tor); out = {}
    for name, (a, b, c, d) in BONES.items():
        v = [x for x in (L(a, b), L(c, d)) if x]
        if v:
            out[name] = max(v) / T
    sh = L(5, 6)
    if sh:
        out["shoulders"] = sh / T
    return out


# ---------------------------------------------------------------- pair measures
def tv(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def hist_over(x, cen):
    lbl, _ = assign(x, cen)
    hst = np.bincount(lbl, minlength=len(cen)).astype(np.float32)
    return hst / max(1, hst.sum())


def chamfer(c1, w1, c2, w2):
    d = np.sqrt(((c1[:, None] - c2[None]) ** 2).sum(-1))
    return float((d.min(1) * w1).sum() + (d.min(0) * w2).sum()) / 2


def pair_measures(R, C):
    out = {}
    rx, cx = sub(R["lab"][R["mask"]]), sub(C["lab"][C["mask"]])
    rn, cn = sub(R["labn"][R["mask"]]), sub(C["labn"][C["mask"]])
    for tag, a, b, tau in (("raw", rx, cx, 0.08), ("norm", rn, cn, 0.05)):
        cen, wr = kmeans(a, 8)
        hr, hc = hist_over(a, cen), hist_over(b, cen)
        out[f"colour_{tag}_tv"] = tv(hr, hc)
        _, dist = assign(b, cen)
        out[f"colour_{tag}_new"] = float((dist > tau).mean())
        c1, w1 = kmeans(a, 6); c2, w2 = kmeans(b, 6)
        out[f"palette_{tag}"] = chamfer(c1, w1, c2, w2)
        if tag == "norm":
            # parts by colour: every reference cluster with >= 2% share
            ratios = [abs(math.log((hc[i] + 0.005) / (hr[i] + 0.005))) for i in range(len(hr)) if hr[i] >= 0.02]
            out["parts_colour_max"] = max(ratios) if ratios else 0.0
            out["parts_colour_missing"] = float(sum(hr[i] for i in range(len(hr)) if hr[i] >= 0.02 and hc[i] < 0.25 * hr[i]))
            ncen = cen
    # parts by pose regions (normalised colour against the reference palette)
    rr, cr = region_masks(R["kp"], R["mask"].shape), region_masks(C["kp"], C["mask"].shape)
    swap = {"l_arm": "r_arm", "r_arm": "l_arm", "l_leg": "r_leg", "r_leg": "l_leg", "l_hand": "r_hand", "r_hand": "l_hand"}
    dists = {}
    for name in rr:
        best = None
        for other in {name, swap.get(name, name)}:
            if other not in cr:
                continue
            a = R["labn"][rr[name] & R["mask"]]; b = C["labn"][cr[other] & C["mask"]]
            if len(a) < 30 or len(b) < 30:
                continue
            d = tv(hist_over(sub(a, 3000), ncen), hist_over(sub(b, 3000), ncen))
            best = d if best is None else min(best, d)
        if best is not None:
            dists[name] = best
    out["parts_pose_max"] = max(dists.values()) if dists else None
    out["parts_pose_hands"] = max([v for k, v in dists.items() if "hand" in k], default=None)
    out["parts_pose_head"] = dists.get("head")
    # silhouette
    hr_, sr_, hor, ncr = sil_stats(R["mask"]); hc_, sc_, hoc, ncc = sil_stats(C["mask"])
    out["sil_hu"] = float(np.abs(hr_ - hc_).sum())
    out["sil_solidity"] = abs(sr_ - sc_)
    out["sil_holes"] = abs(hor - hoc) + abs(ncr - ncc)
    # edges
    def ed(F):
        m = F["mask"]; e = F["edges"] & m
        return e.sum() / max(1.0, math.sqrt(m.sum())), np.histogram(F["ang"][e] % np.pi, bins=8, range=(0, np.pi))[0].astype(np.float32)
    er, hr8 = ed(R); ec, hc8 = ed(C)
    out["edge_density"] = abs(math.log((ec + 1e-3) / (er + 1e-3)))
    out["edge_orient"] = tv(hr8 / max(1, hr8.sum()), hc8 / max(1, hc8.sum()))
    # skeleton
    br, bc = bone_ratios(R["kp"]), bone_ratios(C["kp"])
    common = [k for k in br if k in bc]
    out["skeleton_bones"] = max(abs(math.log(bc[k] / br[k])) for k in common) if common else None
    if R["kp"] is not None and C["kp"] is not None:
        hk = lambda kp: int((kp[91:133, 2] > CONF).sum())
        out["skeleton_hand_kp"] = abs(hk(R["kp"]) - hk(C["kp"])) / 42.0
    else:
        out["skeleton_hand_kp"] = None
    # depth
    def dstats(F):
        import cv2
        d = F["depth"]; m = F["mask"] & (F["mask"].mean() < 0.98)
        if m.sum() < 50:
            m = np.ones_like(F["mask"])
        g = np.hypot(cv2.Sobel(d, cv2.CV_32F, 1, 0), cv2.Sobel(d, cv2.CV_32F, 0, 1))
        vals = d[m]
        return float((g[m] > 0.15).mean()), float(np.percentile(vals, 95) - np.percentile(vals, 5))
    sr2, spr = dstats(R); sc2, spc = dstats(C)
    out["depth_steps"] = abs(math.log((sc2 + 1e-3) / (sr2 + 1e-3)))
    out["depth_spread"] = abs(spc - spr)
    return out


MEASURES = ["colour_raw_tv", "colour_raw_new", "palette_raw", "colour_norm_tv", "colour_norm_new", "palette_norm",
            "parts_colour_max", "parts_colour_missing", "parts_pose_max", "parts_pose_hands", "parts_pose_head",
            "sil_hu", "sil_solidity", "sil_holes", "edge_density", "edge_orient", "skeleton_bones", "skeleton_hand_kp", "depth_steps", "depth_spread"]
VIEW_OF = {"colour_raw_tv": "colour raw", "colour_raw_new": "colour raw", "palette_raw": "palette raw",
           "colour_norm_tv": "colour normalised", "colour_norm_new": "colour normalised", "palette_norm": "palette normalised",
           "parts_colour_max": "parts by colour", "parts_colour_missing": "parts by colour", "parts_pose_max": "parts by pose region",
           "parts_pose_hands": "parts by pose region", "parts_pose_head": "parts by pose region", "sil_hu": "silhouette", "sil_solidity": "silhouette",
           "sil_holes": "silhouette", "edge_density": "edges", "edge_orient": "edges", "skeleton_bones": "skeleton", "skeleton_hand_kp": "skeleton",
           "depth_steps": "depth", "depth_spread": "depth"}


def build(a):
    truth = json.loads(Path(a.truth).read_text())
    maps = Path(a.maps)
    cache = {}
    def feats(key, path):
        if key not in cache:
            cache[key] = image_feats(path, maps / f"{key}.npz")
        return cache[key]
    rows = []
    for i, t in enumerate(truth):
        if a.set == "r12":
            rk, ck = Path(t["ref"]).stem, t["id"]
        else:
            rk, ck = "r8ref__" + Path(t["ref"]).stem, "r8__" + t["id"].replace(":", "__")
        if not (maps / f"{rk}.npz").exists() or not (maps / f"{ck}.npz").exists():
            continue
        m = pair_measures(feats(rk, t["ref"]), feats(ck, t["cand"]))
        rows.append({k: t[k] for k in ("id", "style", "subject", "cond", "defect", "kinds", "gate", "plant")} | {"m": m})
        if len(cache) > 120:
            cache.clear()
        if i % 25 == 0:
            print(i, len(truth), flush=True)
    Path(a.out).write_text(json.dumps(rows))
    print("rows", len(rows))


# ---------------------------------------------------------------- evaluation
def group_of(subject, labels_groups):
    return labels_groups.get(subject, "character")


def evaluate(rows, measures, target=0.10, family_key="subject"):
    """Per measure: threshold at the clean (1-target) quantile, in-sample and with each family's clean renders held out."""
    res = {}
    fams = sorted({r[family_key] for r in rows})
    for k in measures:
        vals = [(r["m"].get(k), r) for r in rows]
        app = [(v, r) for v, r in vals if v is not None]
        clean = np.array([v for v, r in app if not r["defect"]]); bad = [(v, r) for v, r in app if r["defect"]]
        if len(clean) < 5 or not bad:
            continue
        thr = float(np.quantile(clean, 1 - target))
        caught = [v > thr for v, r in bad]
        # family-held-out: the threshold for a row comes from clean rows of other families
        ho_c, ho_b = [], []
        for f in fams:
            cl = np.array([v for v, r in app if not r["defect"] and r[family_key] != f])
            if len(cl) < 5:
                continue
            t2 = float(np.quantile(cl, 1 - target))
            ho_c += [v > t2 for v, r in app if not r["defect"] and r[family_key] == f]
            ho_b += [v > t2 for v, r in app if r["defect"] and r[family_key] == f]
        auc = auc_of(clean, np.array([v for v, r in bad]))
        res[k] = {"applies": len(app), "n_clean": len(clean), "n_defect": len(bad), "thr": thr, "caught": float(np.mean(caught)),
                  "ff_in": float(np.mean(clean > thr)), "caught_ho": float(np.mean(ho_b)) if ho_b else None, "ff_ho": float(np.mean(ho_c)) if ho_c else None,
                  "auc": auc, "rows": {r["id"]: bool(v > thr) for v, r in app}}
    return res


def auc_of(neg, pos):
    if not len(neg) or not len(pos):
        return None
    from scipy.stats import rankdata
    allv = np.concatenate([neg, pos]); ranks = rankdata(allv)      # average ranks: ties count half
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def fused(rows, measures, target=0.10, family_key="subject", folds=6, seed=17):
    """Logistic fusion of all measures (missing -> clean median, plus a missing flag), family-held-out scores, threshold
    from out-of-fold clean scores."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    fams = sorted({r[family_key] for r in rows}); rng = np.random.default_rng(seed); rng.shuffle(fams)
    fold = {f: i % folds for i, f in enumerate(fams)}
    med = {k: float(np.nanmedian([r["m"][k] for r in rows if not r["defect"] and r["m"].get(k) is not None] or [0])) for k in measures}
    X = np.array([[r["m"][k] if r["m"].get(k) is not None else med[k] for k in measures] + [float(r["m"].get(k) is None) for k in measures] for r in rows])
    y = np.array([r["defect"] for r in rows], int)
    s = np.zeros(len(rows))
    for f in range(folds):
        te = np.array([fold[r[family_key]] == f for r in rows]); tr = ~te
        if y[tr].min() == y[tr].max():
            continue
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=0.3, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        s[te] = clf.decision_function(sc.transform(X[te]))
    thr = float(np.quantile(s[y == 0], 1 - target))
    return s, thr


def run_eval(a):
    rows = None
    for f in a.eval.split(","):
        part = json.loads(Path(f).read_text())
        if rows is None:
            rows = part
        else:
            by = {r["id"]: r for r in part}
            for r in rows:
                r["m"].update(by.get(r["id"], {}).get("m", {}))
    measures = [k for k in dict.fromkeys(k for r in rows for k in r["m"]) if k != "part_n"]
    if a.only:
        measures = [k for k in measures if any(k.startswith(p) for p in a.only.split(","))]
    groups = {}
    if a.labels:
        for l in open(a.labels):
            r = json.loads(l)
            groups[r["family"]] = r["group"]
    for r in rows:
        r["group"] = groups.get(r["subject"], groups.get(f"{r['style']}_{r['subject']}", "character"))
    ev = evaluate(rows, measures)
    lines = [f"rows {len(rows)}: {sum(r['defect'] for r in rows)} defect, {sum(not r['defect'] for r in rows)} clean", "",
             "| view | measure | applies | caught at 10% clean FF (in-sample) | caught / FF, family held out | AUC |", "|---|---|---|---|---|---|"]
    for k, v in sorted(ev.items(), key=lambda kv: -kv[1]["caught"]):
        ho = f"{v['caught_ho']*100:.0f} / {v['ff_ho']*100:.0f}" if v["caught_ho"] is not None else "-"
        lines.append(f"| {VIEW_OF.get(k, 'parts (CLIPSeg items)')} | {k} | {v['applies']} | {v['caught']*100:.0f} (FF {v['ff_in']*100:.0f}) | {ho} | {v['auc']:.2f} |")
    s, thr = fused(rows, measures)
    y = np.array([r["defect"] for r in rows])
    lines += ["", f"Fused (logistic, all measures, family held out): caught {np.mean(s[y] > thr)*100:.0f}% at {np.mean(s[~y] > thr)*100:.0f}% FF; AUC {auc_of(s[~y], s[y]):.2f}"]
    # per style / group / kind for the fused score and the best two single measures
    best = sorted(ev, key=lambda k: -ev[k]["caught"])[:3]
    for key in ("style", "group", "kind"):
        lines += ["", f"By {key} (caught % / false fail %, at the pooled thresholds)", "",
                  f"| {key} | n defect / clean | fused | " + " | ".join(best) + " |", "|---|---|---|" + "---|" * len(best)]
        cats = defaultdict(list)
        for i, r in enumerate(rows):
            ks = ([kk for kk in r["kinds"]] or ["clean"]) if key == "kind" else [r[key]]
            for c in ks:
                cats[c].append(i)
        for c, idx in sorted(cats.items()):
            d = [i for i in idx if rows[i]["defect"]]; cl = [i for i in idx if not rows[i]["defect"]]
            def rate(ii, fn):
                return f"{np.mean([fn(i) for i in ii])*100:.0f}" if ii else "-"
            cells = [f"{rate(d, lambda i: s[i] > thr)} / {rate(cl, lambda i: s[i] > thr)}"]
            for k in best:
                f = lambda i, k=k: ev[k]["rows"].get(rows[i]["id"], False)
                cells.append(f"{rate(d, f)} / {rate(cl, f)}")
            lines.append(f"| {c} | {len(d)} / {len(cl)} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines)
    Path(a.out).write_text(txt)
    Path(a.out).with_suffix(".json").write_text(json.dumps({"measures": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in ev.items()},
                                                             "fused": {"caught": float(np.mean(s[y] > thr)), "ff": float(np.mean(s[~y] > thr)), "auc": auc_of(s[~y], s[y])},
                                                             "scores": {r["id"]: float(v) for r, v in zip(rows, s)}, "thr": thr}, indent=1))
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth"); ap.add_argument("--maps"); ap.add_argument("--set", default="r12"); ap.add_argument("--out", required=True)
    ap.add_argument("--eval", help="rows file, or several joined by commas (measures merged by id)"); ap.add_argument("--labels")
    ap.add_argument("--only", help="comma-separated measure prefixes to keep")
    a = ap.parse_args()
    if a.eval:
        run_eval(a)
    else:
        build(a)


if __name__ == "__main__":
    main()

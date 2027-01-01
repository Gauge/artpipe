"""Round 12 specialist checks that need no general judge, on the unaligned (reference, render) pairs.

Specialists (each returns facts per pair, or None when it does not apply):
  pose    DWPose keypoints of reference and render: bone lengths, hand size and keypoint counts relative to the torso, as log ratios (pose-agnostic).
  face    head crop (DWPose nose/eyes/ears/chin box): DINOv2 CLS cosine, head crop colour shift, hair-side colour shift.
  part    DINOv2 patch features: reference foreground patches are clustered into parts (k=6 and k=12); a part is matched when its patches
          find a close patch in the render. Facts: weakest part score, mean score, share of unmatched parts, colour shift of the best-matching patches.
  ocr     (separate command) text read from both images and compared; only for items that carry text.
Truth, subjects, styles and kinds come from the r8 unaligned jobs (989 planted defects, 128 clean renders) and the labels (adjudicated, else agent).
Usage:
  python -I reviewer_specialists_r12.py rows --home HOME --out ROWS.json [--limit N]        (GPU DINOv2, CPU DWPose with 8 threads)
  python -I reviewer_specialists_r12.py eval --rows ROWS.json [--subset TRUTH.json] [--target 0.10]
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
import reviewer_tools_r7 as T  # noqa: E402

SIDE = 448
BONES = {"upper_arm": ("shoulder", "elbow"), "fore_arm": ("elbow", "wrist"), "thigh": ("hip", "knee"), "shin": ("knee", "ankle")}


def full_rows(home: Path):
    t = home / "output/tuning/r8"
    jobs = [j for j in json.loads((t / "all_jobs.json").read_text()) if j.get("set") == "unaligned"]
    lab = {l["id"]: l for l in json.loads((t / "labels_claude.json").read_text())["labels"]}
    for i, v in json.loads((t / "labels_adjudicated.json").read_text())["labels"].items():
        lab[i]["verdict"] = v["verdict"]
    rows = []
    for j in jobs:
        plant = j["label"] == "bad"
        rows.append({"id": j["id"], "subject": j["subject"], "style": j["style"], "cond": j["cond"], "plant": plant, "gate": j["gate"] if plant else "clean",
                     "defect": bool(plant or lab.get(j["id"], {}).get("verdict") == "fail"), "ref": j["ref"], "cand": j["cand"],
                     "kinds": [j["gate"]] if plant else lab.get(j["id"], {}).get("kinds", [])})
    for r in rows:
        for k in ("ref", "cand"):
            p = Path(r[k]); r[k] = str(p if p.is_absolute() else home / p)
    return rows


# ------------------------------------------------------------------ pose
def seg(b, p, q):
    return math.hypot(b[p][0] - b[q][0], b[p][1] - b[q][1]) if p in b and q in b else None


def pose_facts(det, rgb):
    p = det(rgb, fallback_box=None); b = p["body"] if p["people"] else {}
    f = {"n_kp": len(b), "people": int(p["people"])}
    tor = [x for x in (seg(b, f"{s}_shoulder", f"{s}_hip") for s in "lr") if x]
    T0 = max(tor) if tor else None
    f["torso"] = T0
    for name, (a, c) in BONES.items():
        v = [x for x in (seg(b, f"{s}_{a}", f"{s}_{c}") for s in "lr") if x]
        f[name] = max(v) if v else None
    sh = seg(b, "l_shoulder", "r_shoulder"); f["shoulder_w"] = sh
    ea = seg(b, "l_ear", "r_ear") or (2.2 * seg(b, "l_eye", "r_eye") if seg(b, "l_eye", "r_eye") else None); f["head_w"] = ea
    hs = []
    for side in ("l_hand", "r_hand"):
        h = p.get(side)
        if h:
            pts = np.array(h); hs.append(float(np.linalg.norm(pts[0] - pts[9])))   # wrist to middle-finger MCP
    f["hand"] = max(hs) if hs else None; f["n_hands"] = len(hs)
    f["scale"] = T0
    return f, (p.get("chin"), b)


def pose_pair(fr, fc):
    out = {}
    if not fr["scale"] or not fc["scale"] or fr["n_kp"] < 8 or fc["n_kp"] < 8:
        return None
    for k in list(BONES) + ["shoulder_w", "head_w", "hand"]:
        if fr[k] and fc[k]:
            out[f"lr_{k}"] = math.log((fc[k] / fc["scale"]) / (fr[k] / fr["scale"]))
    if "lr_upper_arm" in out and "lr_fore_arm" in out:
        out["lr_arm"] = math.log(((fc["upper_arm"] + fc["fore_arm"]) / fc["scale"]) / ((fr["upper_arm"] + fr["fore_arm"]) / fr["scale"]))
    if "lr_thigh" in out and "lr_shin" in out:
        out["lr_leg"] = math.log(((fc["thigh"] + fc["shin"]) / fc["scale"]) / ((fr["thigh"] + fr["shin"]) / fr["scale"]))
    out["d_kp"] = fc["n_kp"] - fr["n_kp"]; out["d_hands"] = fc["n_hands"] - fr["n_hands"]
    return out


# ------------------------------------------------------------------ DINOv2 features
class Dino:
    def __init__(self, home: Path):
        import torch
        from transformers import AutoModel
        self.torch = torch
        d = home / "models/r12-dinov2-reg-large"
        self.m = AutoModel.from_pretrained(str(d), use_safetensors=True, local_files_only=True, torch_dtype=torch.float16).eval().cuda()
        self.n_reg = 4

    def square(self, rgb, size=SIDE):
        h, w = rgb.shape[:2]; s = max(h, w); pad = np.median(np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]), axis=0).astype(np.uint8)
        canvas = np.empty((s, s, 3), np.uint8); canvas[:] = pad; y0, x0 = (s - h) // 2, (s - w) // 2; canvas[y0:y0 + h, x0:x0 + w] = rgb
        return np.asarray(Image.fromarray(canvas).resize((size, size), Image.BICUBIC)), (y0, x0, s)

    def feats(self, rgb):
        torch = self.torch; sq, geo = self.square(rgb)
        x = (sq.astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        x = torch.from_numpy(x.transpose(2, 0, 1)[None]).half().cuda()
        with torch.no_grad():
            h = self.m(pixel_values=x).last_hidden_state[0].float()
        cls = torch.nn.functional.normalize(h[0], dim=-1).cpu().numpy(); n = SIDE // 14
        patch = torch.nn.functional.normalize(h[1 + self.n_reg:], dim=-1).cpu().numpy()
        assert patch.shape[0] == n * n, patch.shape
        return cls, patch, sq, n

    def crop_cls(self, rgb, box):
        x0, y0, x1, y1 = box
        return self.feats(rgb[y0:y1, x0:x1])[0]


def kmeans(X, k, seed=0, iters=15):
    rng = np.random.default_rng(seed); C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        for j in range(k):
            m = a == j
            if m.any():
                c = X[m].mean(0); C[j] = c / (np.linalg.norm(c) + 1e-9)
    return (X @ C.T).argmax(1)


def part_pair(R, Cn, rgb_r, rgb_c):
    """R, Cn: (cls, patch, square rgb, n). Reference foreground patches vs all render patches."""
    _, pr, sqr, n = R; _, pc, sqc, _ = Cn
    mask = T.figure_mask(sqr).astype(np.float32)
    cell = mask.reshape(n, 14, n, 14).mean((1, 3)).reshape(-1) > 0.5
    if cell.sum() < 30:
        return None
    X = pr[cell]; S = X @ pc.T; best = S.max(1); arg = S.argmax(1)
    labr = T.oklab(sqr).reshape(n, 14, n, 14, 3).mean((1, 3)).reshape(-1, 3); labc = T.oklab(sqc).reshape(n, 14, n, 14, 3).mean((1, 3)).reshape(-1, 3)
    dcol = np.linalg.norm(labr[cell] - labc[arg], axis=1)
    out = {"mean_best": float(best.mean()), "p10_best": float(np.percentile(best, 10)), "p25_best": float(np.percentile(best, 25)), "col_mean": float(dcol.mean()), "col_p90": float(np.percentile(dcol, 90))}
    for k in (6, 12):
        a = kmeans(X, k)
        sc, cs = [], []
        for j in range(k):
            m = a == j
            if m.sum() >= max(3, 0.03 * len(X)):
                sc.append(float(best[m].mean())); cs.append(float(np.percentile(dcol[m], 75)))
        sc = np.sort(np.array(sc)); cs = np.sort(np.array(cs))[::-1]
        out[f"part{k}_min"] = float(sc[0]); out[f"part{k}_min2"] = float(sc[min(1, len(sc) - 1)]); out[f"part{k}_unmatched"] = float((sc < 0.55).mean())
        out[f"part{k}_col_max"] = float(cs[0])
    return out


def head_box(chin, b, shape):
    pts = [b[k] for k in ("nose", "l_eye", "r_eye", "l_ear", "r_ear") if k in b]
    if chin:
        pts.append(chin)
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; s = max(max(xs) - min(xs), max(ys) - min(ys), 24)
    return T.box_around(pts, 0.6 * s, shape)


def face_pair(dino, rr, rc, hr, hc):
    if not hr or not hc:
        return None
    a, c = dino.crop_cls(rr, hr), dino.crop_cls(rc, hc)
    lr = T.oklab(rr[hr[1]:hr[3], hr[0]:hr[2]]).reshape(-1, 3); lc = T.oklab(rc[hc[1]:hc[3], hc[0]:hc[2]]).reshape(-1, 3)
    def top(lab):   # the upper third of the head crop is hair for most figures
        n = len(lab) // 3; return lab[:n].mean(0)
    return {"head_cos": float(a @ c), "head_col": float(np.linalg.norm(lr.mean(0) - lc.mean(0))), "hair_col": float(np.linalg.norm(top(lr) - top(lc))),
            "head_ratio": math.log(((hc[2] - hc[0]) * (hc[3] - hc[1])) / (((hr[2] - hr[0]) * (hr[3] - hr[1])) + 1e-9) + 1e-9)}


def cmd_rows(a):
    import refpose
    home = Path(a.home); rows = (json.loads(Path(a.jobs).read_text()) if a.jobs else full_rows(home))[: a.limit or None]
    det = refpose.DWPose(threads=8); dino = Dino(home); cache = {}
    def prep(path):
        if path not in cache:
            rgb = np.asarray(Image.open(path).convert("RGB")); pf, (chin, b) = pose_facts(det, rgb)
            cache[path] = {"rgb": rgb, "pose": pf, "hb": head_box(chin, b, rgb.shape), "dino": dino.feats(rgb)}
            if len(cache) > 300:
                cache.pop(next(k for k in cache if k not in {r["ref"] for r in rows[:1]}))
        return cache[path]
    out = {}
    for i, r in enumerate(rows):
        P, Q = prep(r["ref"]), prep(r["cand"])
        out[r["id"]] = {"pose": pose_pair(P["pose"], Q["pose"]), "face": face_pair(dino, P["rgb"], Q["rgb"], P["hb"], Q["hb"]), "part": part_pair(P["dino"], Q["dino"], P["rgb"], Q["rgb"])}
        if i % 50 == 0:
            print(i, len(rows), flush=True)
    Path(a.out).write_text(json.dumps({"truth": rows, "feats": out}))


# ------------------------------------------------------------------ evaluation (cross-fit by subject, thresholds from out-of-fold clean)
def matrix(feats, ids, keys):
    X = np.zeros((len(ids), 2 * len(keys)), np.float32)
    for i, id_ in enumerate(ids):
        f = feats[id_]
        for j, k in enumerate(keys):
            v = f.get(k)
            if v is None or not np.isfinite(v):
                X[i, 2 * j + 1] = 1.0
            else:
                X[i, 2 * j] = v
    return X


def crossfit(X, y, groups, target, folds=4, C=0.3, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    subj = sorted(set(groups)); rng = np.random.default_rng(seed); rng.shuffle(subj)
    fold = {s: i % folds for i, s in enumerate(subj)}; f = np.array([fold[g] for g in groups]); flag = np.zeros(len(y), bool); score = np.zeros(len(y))
    def fit(tr):
        sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr]); return lambda Z: m.decision_function(sc.transform(Z))
    for k in range(folds):
        te = f == k; tr = ~te
        # threshold: the (1 - target) quantile of out-of-fold clean scores inside the training folds
        g_in = np.array(groups)[tr]; ins = sorted(set(g_in)); inner = {s: i % 3 for i, s in enumerate(ins)}; fi = np.array([inner[g] for g in g_in]); idx = np.nonzero(tr)[0]; oof = np.zeros(len(idx))
        for q in range(3):
            a_, b_ = idx[fi != q], idx[fi == q]
            oof[fi == q] = fit(a_)(X[b_])
        neg = oof[~y[idx]]; thr = np.quantile(neg, 1 - target) if len(neg) else 0.0
        s = fit(tr)(X[te]); score[te] = s; flag[te] = s > thr
    return flag, score


def cmd_eval(a):
    d = json.loads(Path(a.rows).read_text()); T_ = d["truth"]; F = d["feats"]
    if a.subset:
        keep = {r["id"] for r in json.loads(Path(a.subset).read_text())}; T_ = [r for r in T_ if r["id"] in keep]
    ids = [r["id"] for r in T_]; y = np.array([r["defect"] for r in T_]); groups = [r["subject"] for r in T_]
    suites = {}
    for sp in ("pose", "face", "part"):
        keys = sorted({k for i in ids if F[i][sp] for k in F[i][sp]}); suites[sp] = [(sp, k) for k in keys]
    def feat(i, keysets):
        o = {}
        for sp, k in keysets:
            v = (F[i][sp] or {}).get(k); o[f"{sp}.{k}"] = v
        return o
    combos = {"pose": ["pose"], "face": ["face"], "part": ["part"], "pose+face": ["pose", "face"], "pose+part": ["pose", "part"], "face+part": ["face", "part"], "pose+face+part": ["pose", "face", "part"]}
    applies = {sp: np.array([F[i][sp] is not None for i in ids]) for sp in suites}
    print(f"items {len(ids)}: defect {int(y.sum())} (planted {sum(r['plant'] for r in T_)}, real {sum(r['defect'] and not r['plant'] for r in T_)}), clean {int((~y).sum())}; target false fail {a.target}")
    print("applies (share of items):", {sp: round(float(v.mean()), 3) for sp, v in applies.items()})
    res = {}
    for name, sps in combos.items():
        ks = [x for sp in sps for x in suites[sp]]; fd = {i: feat(i, ks) for i in ids}; keys = [f"{sp}.{k}" for sp, k in ks]
        X = matrix(fd, ids, keys); flag, score = crossfit(X, y, groups, a.target)
        res[name] = flag
        k_, n_ = int((flag & y).sum()), int(y.sum()); f_, m_ = int((flag & ~y).sum()), int((~y).sum())
        print(f"\n== {name}: caught {k_}/{n_} = {k_ / n_:.3f}  false fail {f_}/{m_} = {f_ / m_:.3f}")
        for field in ("gate", "style"):
            vals = sorted({r[field] for r in T_ if r[field] != "clean"} if field == "gate" else {r["style"] for r in T_})
            parts = []
            for v in vals:
                g = np.array([r[field] == v for r in T_]); pos = g & y; neg = g & ~y
                parts.append(f"{v} {int((flag & pos).sum())}/{int(pos.sum())}" + (f" ff {int((flag & neg).sum())}/{int(neg.sum())}" if neg.sum() else ""))
            print(f"   by {field}: " + "; ".join(parts))
        real = np.array([r["defect"] and not r["plant"] for r in T_]); print(f"   real-defect renders {int((flag & real).sum())}/{int(real.sum())}")
    Path(a.out or a.rows).with_suffix(".eval.json").write_text(json.dumps({k: [bool(x) for x in v] for k, v in res.items()} | {"ids": ids}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows"); r.add_argument("--home", required=True); r.add_argument("--out", required=True); r.add_argument("--limit", type=int, default=0); r.add_argument("--jobs", help="rows file (set_truth.json of the broad set) instead of the r8 unaligned rows")
    e = sub.add_parser("eval"); e.add_argument("--rows", required=True); e.add_argument("--subset"); e.add_argument("--target", type=float, default=0.10); e.add_argument("--out")
    a = ap.parse_args(); {"rows": cmd_rows, "eval": cmd_eval}[a.cmd](a)

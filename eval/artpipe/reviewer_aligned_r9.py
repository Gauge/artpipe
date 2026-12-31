"""Round 9: aligned review mode (the candidate is an edit of a source image: repaint, edit, recolour, upscale, transform).

Generic, subject-agnostic measures, all CPU: per-tile colour, gradient-energy, local-variance and structure change on two tile grids,
global palette and colour change; the candidate is resized to the source's size and a small global shift is undone first.
Sources: the validation corpora (characters, objects, scenes, pixel art; 8 styles). Candidates:
  clean  = the source through ~40 harmless changes (encodes, sub-pixel and pixel shifts, rescale round trips, up/down-scales, noise, tone, blur/sharpen, colour);
  planted = six generic local defects at two sizes (recolour, removal, blur, mottle, displaced patch, stretched band), anywhere in the picture,
            plus the characters' own 330 planted defects (pose, proportions, hands, hair, accents).
One pooled detector (logistic on standardised features) is fitted on three folds of sources and scored on the fourth (4-fold, by source), the
threshold being a clean-score quantile of the fit folds (declared before looking at held-out numbers).
Usage: python -I reviewer_aligned_r9.py features --home HOME --out ROWS.json [--procs N]
       python -I reviewer_aligned_r9.py report --rows ROWS.json [--ff 0.05] [--model logistic|hgb]
       python -I reviewer_aligned_r9.py export --rows ROWS.json --out workflows/artpipe/tuning/aligned_review.json
"""
from __future__ import annotations

import argparse, io, json, math, sys, zlib
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
MAXSIDE = 1024


def oklab(rgb):
    import reviewer_tools_r7 as T
    return T.oklab(rgb)


def from_oklab(lab):
    import reviewer_unaligned_r8 as U
    return U.from_oklab(lab)


def load_sources(home):
    V = Path(home) / "data/artpipe/validation"; out = []
    for d, key in (("chars", "clean_image"), ("objects", "image"), ("scenes", "image"), ("pixel", "image"), ("pixelchars", "image")):
        m = json.loads((V / d / "manifest.json").read_text())
        for c in m["cases"]:
            out.append({"id": f"{d}:{c['id']}", "set": d, "style": c["style"], "path": str(V / d / c[key]), "known_bad": [dict(b, image=str(V / d / b["image"])) for b in c.get("known_bad", []) if b.get("applicable", True)]})
    return out


def load_rgb(path):
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (200, 200, 200, 255)); bg.alpha_composite(im); im = bg
    im = im.convert("RGB")
    if max(im.size) > MAXSIDE:
        s = MAXSIDE / max(im.size); im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    return np.asarray(im)


# ---------------------------------------------------------------- harmless variants and planted defects

def clean_variants(rgb):
    import cv2
    im = Image.fromarray(rgb); h, w = rgb.shape[:2]; out = {}
    def enc(fmt, **kw):
        b = io.BytesIO(); im.save(b, fmt, **kw); return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
    for q in (60, 75, 85, 90, 95, 98):
        out[f"jpeg{q}"] = enc("JPEG", quality=q)
    out["webp80"] = enc("WEBP", quality=80)
    for d in (1, 2, 3, 5):
        out[f"shift{d}"] = cv2.warpAffine(rgb, np.float32([[1, 0, d], [0, 1, d]]), (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    for d in (0.5, 1.5):
        M = np.float32([[1, 0, d], [0, 1, d]]); out[f"subpix{d}"] = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    for sc in (0.5, 0.75, 0.9, 0.97, 1.03, 1.1, 1.25):
        out[f"rescale{int(sc * 100)}"] = np.asarray(im.resize((max(8, int(w * sc)), max(8, int(h * sc))), Image.LANCZOS).resize((w, h), Image.LANCZOS))
    out["upscale2x"] = np.asarray(im.resize((w * 2, h * 2), Image.BICUBIC))
    out["upscale2x_nn"] = np.asarray(im.resize((w * 2, h * 2), Image.NEAREST))
    rng = np.random.default_rng(5); a = rgb.astype(np.float32)
    for s in (2, 4, 8):
        out[f"noise{s}"] = np.clip(a + rng.normal(0, s, a.shape), 0, 255).astype(np.uint8)
    for f in (0.97, 1.03):
        out[f"bright{int(f * 100)}"] = np.clip(a * f, 0, 255).astype(np.uint8)
    for f in (0.96, 1.04):
        out[f"contrast{int(f * 100)}"] = np.clip((a - a.mean()) * f + a.mean(), 0, 255).astype(np.uint8)
    for g in (0.95, 1.05):
        out[f"gamma{int(g * 100)}"] = (255 * (a / 255) ** g).astype(np.uint8)
    for s in (0.5, 0.8):
        out[f"blur{s}"] = cv2.GaussianBlur(rgb, (0, 0), s)
    out["sharpen"] = np.clip(a + 0.6 * (a - cv2.GaussianBlur(a, (0, 0), 1.0)), 0, 255).astype(np.uint8)
    lab = oklab(rgb)
    for name, f in (("sat_up", 1.05), ("sat_down", 0.95)):
        l2 = lab.copy(); l2[..., 1:] *= f; out[name] = from_oklab(l2)
    import reviewer_unaligned_r8 as U
    out["hue2"] = from_oklab(U.rot_ab(lab, 2.0))
    return out


def blob(shape, centre, radius, soft=2.0):
    h, w = shape; yy, xx = np.mgrid[:h, :w]; d = np.sqrt((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2)
    return np.clip((radius - d) / soft, 0, 1).astype(np.float32)


def planted(rgb, key):
    """Six generic local defects at two sizes, placed at random (seeded by the source id); returns {name: (kind, size, image)}."""
    import cv2, reviewer_unaligned_r8 as U
    rng = np.random.default_rng(zlib.crc32(key.encode())); h, w = rgb.shape[:2]; m = min(h, w); out = {}
    lab = oklab(rgb)
    # prefer centres on structure (gradient) so defects land on content, not flat background
    g = cv2.GaussianBlur(np.abs(cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1)), (0, 0), 6)
    flat = g.reshape(-1) + 1e-6; flat = flat ** 2; p = flat / flat.sum()
    for size, frac in (("small", 0.045), ("large", 0.09)):
        k = rng.choice(len(p), p=p); cy, cx = divmod(int(k), w); r = frac * m; B = blob((h, w), (cy, cx), r)
        bm = (B > 0.5).astype(np.uint8)
        l2 = lab.copy(); l2[..., 1:] = (1 - B[..., None]) * lab[..., 1:] + B[..., None] * U.rot_ab(lab, 100)[..., 1:]
        out[f"recolour_{size}"] = ("recolour", size, from_oklab(l2))
        out[f"remove_{size}"] = ("remove", size, cv2.inpaint(rgb, bm * 255, 5, cv2.INPAINT_TELEA))
        bl = cv2.GaussianBlur(rgb, (0, 0), max(1.5, 0.02 * m)); out[f"blur_{size}"] = ("blur", size, np.clip(rgb * (1 - B[..., None]) + bl * B[..., None], 0, 255).astype(np.uint8))
        n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), max(1.0, 0.012 * m)); n = n / (n.std() + 1e-6)
        l3 = lab.copy(); l3[..., 0] += B * 0.14 * n; l3[..., 1] += B * 0.07 * n; out[f"mottle_{size}"] = ("mottle", size, from_oklab(l3))
        dy, dx = int(0.6 * r * rng.choice([-1, 1])), int(0.6 * r * rng.choice([-1, 1])); hole = cv2.inpaint(rgb, bm * 255, 5, cv2.INPAINT_TELEA)
        mv = np.roll(rgb, (dy, dx), (0, 1)); bmv = np.roll(B, (dy, dx), (0, 1)); out[f"shift_{size}"] = ("shift", size, np.clip(hole * (1 - bmv[..., None]) + mv * bmv[..., None], 0, 255).astype(np.uint8))
        y0 = int(rng.uniform(0.15, 0.6) * h); bh = int((0.10 if size == "small" else 0.18) * h); f = 1.10 if size == "small" else 1.20
        band = cv2.resize(rgb[y0:y0 + bh], (w, int(bh * f)), interpolation=cv2.INTER_LANCZOS4); big = np.concatenate([rgb[:y0], band, rgb[y0 + bh:]], 0)
        out[f"stretch_{size}"] = ("stretch", size, np.asarray(Image.fromarray(big).resize((w, h), Image.LANCZOS)))
    return out


# ---------------------------------------------------------------- features

from aligned_review import features, tile_pool, agg  # noqa: E402  (the shipped measures)


def work(src):
    ref = load_rgb(src["path"]); rows = []
    base = {"set": src["set"], "style": src["style"], "src": src["id"]}
    for name, img in clean_variants(ref).items():
        rows.append({**base, "id": f"{src['id']}:{name}", "label": "clean", "kind": "clean", "size": "", **features(ref, img)})
    for name, (kind, size, img) in planted(ref, src["id"]).items():
        rows.append({**base, "id": f"{src['id']}:{name}", "label": "bad", "kind": kind, "size": size, **features(ref, img)})
    for b in src["known_bad"]:
        rows.append({**base, "id": f"{src['id']}:{b['id']}", "label": "bad", "kind": b["gate"], "size": b["severity"], **features(ref, load_rgb(b["image"]))})
    return rows


def cmd_features(a):
    from multiprocessing import Pool
    srcs = load_sources(a.home)
    with Pool(a.procs) as p:
        rows = []
        for i, r in enumerate(p.imap_unordered(work, srcs)):
            rows += r; print(i + 1, len(srcs), len(rows), flush=True)
    Path(a.out).write_text(json.dumps(rows))


# ---------------------------------------------------------------- held-out report

def cmd_report(a):
    import warnings; warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = json.loads(Path(a.rows).read_text())
    skip = {"set", "style", "src", "id", "label", "kind", "size"}; feats = sorted(k for k in rows[0] if k not in skip)
    X = np.array([[r[k] for k in feats] for r in rows], float); X = np.nan_to_num(X)
    X = np.sign(X) * np.log1p(np.abs(X) * 20)   # heavy-tailed differences: compress
    lab = np.array([r["label"] == "bad" for r in rows]); srcs = sorted({r["src"] for r in rows}); fold = {s: zlib.crc32(s.encode()) % 4 for s in srcs}
    fo = np.array([fold[r["src"]] for r in rows]); score = np.zeros(len(rows)); flag = np.zeros(len(rows), bool)
    def fit_score(Xa, ya, Xb):
        if a.model == "hgb":
            from sklearn.ensemble import HistGradientBoostingClassifier
            m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=250, class_weight="balanced", random_state=0).fit(Xa, ya)
            p = np.clip(m.predict_proba(Xb)[:, 1], 1e-6, 1 - 1e-6); return np.log(p) - np.log(1 - p)
        sc = StandardScaler().fit(Xa); m = LogisticRegression(C=a.C, max_iter=5000, class_weight="balanced").fit(sc.transform(Xa), ya); return m.decision_function(sc.transform(Xb))
    for k in range(4):
        fit, test = fo != k, fo == k
        s = fit_score(X[fit], lab[fit], X)
        # threshold from out-of-fold scores of the fit folds (inner 3-fold by source), not from scores the model was trained on
        oof = np.full(len(rows), np.nan); inner = [j for j in range(4) if j != k]
        for j in inner:
            tr = fit & (fo != j); va = fit & (fo == j); oof[va] = fit_score(X[tr], lab[tr], X[va])
        th = np.full(len(rows), np.quantile(oof[fit & ~lab], 1 - a.ff))
        score[test] = (s - th)[test]; flag[test] = (s > th)[test]
    def line(name, sel):
        b, c = sel & lab, sel & ~lab
        return f"{name:22s} caught {flag[b].mean() if b.sum() else float('nan'):.3f} ({int(flag[b].sum())}/{int(b.sum())})  false-fail {flag[c].mean() if c.sum() else float('nan'):.3f} ({int(flag[c].sum())}/{int(c.sum())})"
    allr = np.ones(len(rows), bool); print(f"{len(rows)} rows, {len(srcs)} sources, {len(feats)} features, threshold = clean quantile {1 - a.ff:.2f} of the fit folds, 4-fold by source")
    print(line("ALL", allr))
    print("-- per subject kind"); [print(line(s, np.array([r["set"] == s for r in rows]))) for s in sorted({r["set"] for r in rows})]
    print("-- per style"); [print(line(s, np.array([r["style"] == s for r in rows]))) for s in sorted({r["style"] for r in rows})]
    print("-- per defect kind (clean = all clean)")
    for k in sorted({r["kind"] for r in rows if r["label"] == "bad"}):
        b = np.array([r["kind"] == k for r in rows]); print(f"{k:22s} caught {flag[b].mean():.3f} ({int(flag[b].sum())}/{int(b.sum())})")
    print("-- per size")
    for k in sorted({r["size"] for r in rows if r["label"] == "bad"}):
        b = np.array([r["size"] == k for r in rows]); print(f"{k:22s} caught {flag[b].mean():.3f} ({int(flag[b].sum())}/{int(b.sum())})")
    print("-- false fails by harmless variant")
    names = sorted({r["id"].split(":")[-1] for r in rows if r["label"] == "clean"})
    bad = [(n, flag[np.array([r["id"].endswith(":" + n) and r["label"] == "clean" for r in rows])].mean()) for n in names]
    print(", ".join(f"{n} {v:.2f}" for n, v in sorted(bad, key=lambda t: -t[1])[:10]))
    Path(a.rows).with_suffix(".scores.json").write_text(json.dumps([{"id": r["id"], "label": r["label"], "kind": r["kind"], "set": r["set"], "style": r["style"], "margin": float(s), "flag": bool(f)} for r, s, f in zip(rows, score, flag)]))


def cmd_export(a):
    """Fit the shippable logistic model on every source; threshold = clean quantile of its 4-fold out-of-fold scores."""
    import warnings; warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = json.loads(Path(a.rows).read_text()); skip = {"set", "style", "src", "id", "label", "kind", "size"}; feats = sorted(k for k in rows[0] if k not in skip)
    X = np.nan_to_num(np.array([[r[k] for k in feats] for r in rows], float)); X = np.sign(X) * np.log1p(np.abs(X) * 20)
    lab = np.array([r["label"] == "bad" for r in rows]); fo = np.array([zlib.crc32(r["src"].encode()) % 4 for r in rows]); oof = np.zeros(len(rows))
    for k in range(4):
        tr, va = fo != k, fo == k; sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=a.C, max_iter=5000, class_weight="balanced").fit(sc.transform(X[tr]), lab[tr]); oof[va] = m.decision_function(sc.transform(X[va]))
    th = float(np.quantile(oof[~lab], 1 - a.ff)); sc = StandardScaler().fit(X); m = LogisticRegression(C=a.C, max_iter=5000, class_weight="balanced").fit(sc.transform(X), lab)
    Path(a.out).write_text(json.dumps({"schema": "artpipe.aligned_review/1", "features": feats, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]),
        "threshold": th, "ff": a.ff, "trained_on": {"sources": len({r["src"] for r in rows}), "plants": int(lab.sum()), "clean": int((~lab).sum())}, "note": "logistic over compressed tile features; threshold = clean quantile of 4-fold out-of-fold scores"}))
    print("exported", a.out, "threshold", round(th, 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features"); f.add_argument("--home", required=True); f.add_argument("--out", required=True); f.add_argument("--procs", type=int, default=12)
    r = sub.add_parser("report"); r.add_argument("--rows", required=True); r.add_argument("--ff", type=float, default=0.07); r.add_argument("--C", type=float, default=0.3); r.add_argument("--model", choices=["logistic", "hgb"], default="logistic")
    e = sub.add_parser("export"); e.add_argument("--rows", required=True); e.add_argument("--out", required=True); e.add_argument("--ff", type=float, default=0.05); e.add_argument("--C", type=float, default=0.3)
    a = ap.parse_args(); {"features": cmd_features, "report": cmd_report, "export": cmd_export}[a.cmd](a)

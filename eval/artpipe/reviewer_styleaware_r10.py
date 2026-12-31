"""Round 10: style-aware aligned review for pixel art and line art, held out by source.

Extra sources: lineart_keys (24), corpus (17) and, derived from every other source, an exact-grid pixel-art version (cell 4-8 px, 16-colour
palette, nearest upscale) and a line-art version (Canny strokes, 2 px, dark on light). Derived sources are marked `derived_*` and carry the
style pixel_art / line_art. Style plants (besides the six generic ones and the characters' own):
  pixel art: cell_recolour (3 / 12 cells to an off-palette colour), grid_slip (a patch moved by a non-multiple of the cell), palette_nudge (one palette colour shifted)
  line art : stroke_gap (strokes erased in a disc), stroke_extra (a stroke segment added), stroke_thicken (strokes dilated in a disc)
Harmless variants are the same ~40 for every style (anti-alias noise, encodes, resamples, shifts, tone): none is dropped for pixel art.
Models: a generic model on all rows (the shipped one's features) and, for the styles pixel_art / line_art, a model on that style's rows with the
style measures added; both cross-fitted 4-fold by source, threshold = clean quantile of out-of-fold scores (target false-fail 5%).
Usage: python -I reviewer_styleaware_r10.py features --home HOME --out ROWS.json --procs N
       python -I reviewer_styleaware_r10.py report --rows ROWS.json [--ff 0.05]
       python -I reviewer_styleaware_r10.py export --rows ROWS.json --out workflows/artpipe/tuning/aligned_review.json
"""
from __future__ import annotations

import argparse, json, sys, zlib
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
import reviewer_aligned_r9 as R9  # noqa: E402
import aligned_review as AR  # noqa: E402


def sources(home):
    V = Path(home) / "data/artpipe/validation"; out = R9.load_sources(home)
    for d in ("lineart_keys", "corpus"):
        for c in json.loads((V / d / "manifest.json").read_text())["cases"]:
            out.append({"id": f"{d}:{c['id']}", "set": d, "style": c["style"], "path": str(V / d / c["image"]), "known_bad": []})
    base = [s for s in out if s["style"] not in ("pixel_art", "line_art") and s["set"] in ("chars", "objects", "scenes", "lineart_keys", "corpus")]
    for s in base:
        out.append({"id": "derived_pixel:" + s["id"], "set": "derived_pixel", "style": "pixel_art", "path": s["path"], "derive": "pixel", "known_bad": []})
        out.append({"id": "derived_line:" + s["id"], "set": "derived_line", "style": "line_art", "path": s["path"], "derive": "line", "known_bad": []})
    return out


def derive(rgb, kind, key):
    import cv2
    rng = np.random.default_rng(zlib.crc32(key.encode())); h, w = rgb.shape[:2]
    if kind == "pixel":
        cell = int(rng.choice([4, 6, 8])); th, tw = max(8, h // cell), max(8, w // cell)
        small = np.asarray(Image.fromarray(rgb).resize((tw, th), Image.BOX).quantize(16, method=Image.MEDIANCUT, dither=Image.NONE).convert("RGB"))
        return np.asarray(Image.fromarray(small).resize((tw * cell, th * cell), Image.NEAREST))
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.2); e = cv2.Canny(g, 40, 110); e = cv2.dilate(e, np.ones((2, 2), np.uint8))
    out = np.full((h, w, 3), 245, np.uint8); out[e > 0] = (25, 25, 30); return cv2.GaussianBlur(out, (0, 0), 0.6)


def style_plants(rgb, key, style):
    import cv2
    import reviewer_unaligned_r8 as U
    rng = np.random.default_rng(zlib.crc32(("style" + key).encode())); h, w = rgb.shape[:2]; m = min(h, w); out = {}
    lab = AR.oklab(rgb)
    if style == "pixel_art":
        s = AR.grid_step(rgb) or 4; th, tw = max(1, h // s), max(1, w // s)
        for size, n in (("small", 3), ("large", 12)):
            o = rgb.copy()
            for _ in range(n):
                cy, cx = int(rng.integers(0, th)), int(rng.integers(0, tw)); c = np.clip(lab[cy * s, cx * s] + rng.choice([-1, 1], 3) * np.array([0.0, 0.10, 0.10]) + np.array([rng.choice([-1, 1]) * 0.08, 0, 0]), [0, -0.4, -0.4], [1, 0.4, 0.4])
                o[cy * s:(cy + 1) * s, cx * s:(cx + 1) * s] = U.from_oklab(c[None, None])[0, 0]
            out[f"cell_recolour_{size}"] = ("cell_recolour", size, o)
            bs = int(max(2 * s, (0.06 if size == "small" else 0.12) * m)); y0, x0 = int(rng.integers(0, max(1, h - bs))), int(rng.integers(0, max(1, w - bs))); dx = max(1, s // 2) if s > 1 else 1
            o = rgb.copy(); patch = rgb[y0:y0 + bs, x0:x0 + bs].copy(); o[y0:y0 + bs, x0:x0 + bs] = np.roll(patch, dx, 1); out[f"grid_slip_{size}"] = ("grid_slip", size, o)
        q = (rgb >> 3).reshape(-1, 3); codes = (q[:, 0].astype(np.int32) << 10) | (q[:, 1].astype(np.int32) << 5) | q[:, 2]; u, cnt = np.unique(codes, return_counts=True)
        top = u[np.argsort(-cnt)[min(1, len(u) - 1)]]; sel = (codes == top).reshape(h, w); l2 = lab.copy(); l2[sel, 0] += 0.06; out["palette_nudge_small"] = ("palette_nudge", "small", U.from_oklab(l2))
    if style == "line_art":
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); t, mk = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU); ink = mk > 0
        if ink.mean() > 0.5:
            ink = ~ink
        ys, xs = np.nonzero(ink); bg = np.median(rgb[~ink], 0).astype(np.uint8) if (~ink).any() else np.array([255, 255, 255], np.uint8); inkc = np.median(rgb[ink], 0).astype(np.uint8) if ink.any() else np.array([0, 0, 0], np.uint8)
        if len(ys):
            for size, fr in (("small", 0.02), ("large", 0.04)):
                k = int(rng.integers(len(ys))); cy, cx = int(ys[k]), int(xs[k]); r = max(3, int(fr * m))
                yy, xx = np.mgrid[:h, :w]; disc = (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
                o = rgb.copy(); o[disc & ink] = bg; out[f"stroke_gap_{size}"] = ("stroke_gap", size, o)
                o = rgb.copy(); ang = rng.uniform(0, np.pi); L = (0.06 if size == "small" else 0.12) * m
                cv2.line(o, (int(cx - L / 2 * np.cos(ang)), int(cy - L / 2 * np.sin(ang))), (int(cx + L / 2 * np.cos(ang)), int(cy + L / 2 * np.sin(ang))), tuple(int(v) for v in inkc), 2, cv2.LINE_AA); out[f"stroke_extra_{size}"] = ("stroke_extra", size, o)
                dil = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; o = rgb.copy(); o[disc & dil] = inkc; out[f"stroke_thicken_{size}"] = ("stroke_thicken", size, o)
    return out


def work(src):
    ref = R9.load_rgb(src["path"])
    if src.get("derive"):
        ref = derive(ref, src["derive"], src["id"])
    rows = []; base = {"set": src["set"], "style": src["style"], "src": src["id"]}
    def feats(c):
        return {**AR.features(ref, c), **AR.pixel_features(ref, c), **AR.line_features(ref, c)}
    for name, img in R9.clean_variants(ref).items():
        rows.append({**base, "id": f"{src['id']}:{name}", "label": "clean", "kind": "clean", "size": "", **feats(img)})
    for name, (kind, size, img) in {**R9.planted(ref, src["id"]), **style_plants(ref, src["id"], src["style"])}.items():
        rows.append({**base, "id": f"{src['id']}:{name}", "label": "bad", "kind": kind, "size": size, **feats(img)})
    for b in src["known_bad"]:
        rows.append({**base, "id": f"{src['id']}:{b['id']}", "label": "bad", "kind": b["gate"], "size": b["severity"], **feats(R9.load_rgb(b["image"]))})
    return rows


def cmd_features(a):
    from multiprocessing import Pool
    srcs = sources(a.home)
    with Pool(a.procs) as p:
        rows = []
        for i, r in enumerate(p.imap_unordered(work, srcs)):
            rows += r; print(i + 1, len(srcs), len(rows), flush=True)
    Path(a.out).write_text(json.dumps(rows))


SKIP = {"set", "style", "src", "id", "label", "kind", "size"}
GENERIC = None


def prep(rows, names):
    X = np.nan_to_num(np.array([[r[k] for k in names] for r in rows], float)); return np.sign(X) * np.log1p(np.abs(X) * 20)


def groups(rows, a):
    """name -> (row mask, feature names): generic over everything; style models on pixel_art and line_art rows."""
    allf = sorted(k for k in rows[0] if k not in SKIP); gen = [k for k in allf if not k.startswith(("px_", "ln_"))]
    st = np.array([r["style"] for r in rows])
    base = np.array([not r["set"].startswith("derived_") for r in rows])   # generic model: the original (non-derived) sets only, so the large derived style sets cannot move its threshold
    return {"generic": (base, gen), "pixel_art": (st == "pixel_art", gen + [k for k in allf if k.startswith("px_")]), "line_art": (st == "line_art", gen + [k for k in allf if k.startswith("ln_")])}


REGION_CLEAN = {"jpeg75", "jpeg85", "jpeg90", "jpeg95", "jpeg98", "webp80", "noise2", "noise4"}   # what a clean edit looks like outside its region: re-encode and faint grain (chosen before the edit-bench run)


def pick_threshold(oof, lab, sel, ff, ff_max, want):
    """Nested threshold choice on inner out-of-fold scores only: the 1-ff clean quantile; if `want` (inner caught target) is given, the lowest-false-fail threshold that
    reaches it, never above ff_max false fails and never below the ff quantile."""
    c = oof[sel & ~lab & ~np.isnan(oof)]; b = oof[sel & lab & ~np.isnan(oof)]; th = np.quantile(c, 1 - ff)
    if want:
        for q in np.linspace(ff, ff_max, 7):
            t = np.quantile(c, 1 - q)
            if (b > t).mean() >= want:
                return t
        return np.quantile(c, 1 - ff_max)
    return th


def crossfit(rows, mask, names, a, ff=None, ff_max=None, want=None):
    import warnings; warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = prep(rows, names); lab = np.array([r["label"] == "bad" for r in rows]); fo = np.array([zlib.crc32(r["src"].encode()) % 4 for r in rows])
    def fs(tr, Xb):
        sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=a.C, max_iter=5000, class_weight="balanced").fit(sc.transform(X[tr]), lab[tr]); return m.decision_function(sc.transform(Xb))
    margin = np.full(len(rows), np.nan)
    for k in range(4):
        fit, test = mask & (fo != k), mask & (fo == k)
        if not test.any():
            continue
        s = fs(fit, X); oof = np.full(len(rows), np.nan)
        for j in [j for j in range(4) if j != k]:
            tr, va = fit & (fo != j), fit & (fo == j)
            if va.any():
                oof[va] = fs(tr, X[va])[: va.sum()] if False else fs(tr, X)[va]
        th = pick_threshold(oof, lab, fit, ff or a.ff, ff_max or a.ff, want); margin[test] = (s - th)[test]
    return margin


def cmd_report(a):
    rows = json.loads(Path(a.rows).read_text()); G = groups(rows, a); lab = np.array([r["label"] == "bad" for r in rows])
    gm = crossfit(rows, G["generic"][0], G["generic"][1], a); margin = gm.copy()
    base = G["generic"][0]
    for s in ("pixel_art", "line_art"):
        sm = crossfit(rows, *G[s], a, ff=a.ff, ff_max=a.ff_style, want=a.want); margin[G[s][0]] = sm[G[s][0]]
    def line(name, m, sel):
        b, c = sel & lab, sel & ~lab; f = m > 0
        return f"{name:24s} caught {f[b].mean() if b.any() else float('nan'):.3f} ({int(f[b].sum())}/{int(b.sum())})  false-fail {f[c].mean() if c.any() else float('nan'):.3f} ({int(f[c].sum())}/{int(c.sum())})"
    sets = np.array([r["set"] for r in rows]); styles = np.array([r["style"] for r in rows]); kinds = np.array([r["kind"] for r in rows]); srcs = np.array([r["src"] for r in rows])
    print(f"{len(rows)} rows, {len({r['src'] for r in rows})} sources; threshold = clean quantile {1 - a.ff:.2f} of inner out-of-fold scores; 4-fold by source")
    for title, m, scope in (("GENERIC model only (trained on non-derived sets; derived sets not scored)", gm, base), ("STYLE-AWARE (pixel_art / line_art use their own models)", margin, np.ones(len(rows), bool))):
        print("\n=== " + title); print(line("ALL", m, scope))
        for s in sorted(set(styles)):
            print(line("style " + s, m, (styles == s) & scope))
        for s in sorted(set(sets)):
            print(line("set " + s, m, (sets == s) & scope))
    print("\n=== STYLE-AWARE, per defect kind within pixel_art and line_art")
    for st in ("pixel_art", "line_art"):
        sel = styles == st; f = margin > 0
        for k in sorted({kk for kk in kinds[sel & lab]}):
            b = sel & (kinds == k); print(f"{st:10s} {k:18s} caught {f[b].mean():.3f} ({int(f[b].sum())}/{int(b.sum())})")
        c = sel & ~lab; names = sorted({r["id"].split(":")[-1] for r in rows if r["label"] == "clean"})
        worst = sorted(((n, f[c & np.array([r["id"].endswith(":" + n) for r in rows])].mean()) for n in names), key=lambda t: -t[1])[:6]
        print(f"{st:10s} worst harmless variants: " + ", ".join(f"{n} {v:.2f}" for n, v in worst))
    print("\n=== source counts per style: " + ", ".join(f"{s} {len(set(srcs[styles == s]))}" for s in sorted(set(styles))))
    Path(a.rows).with_suffix(".r10scores.json").write_text(json.dumps([{"id": r["id"], "style": r["style"], "label": r["label"], "kind": r["kind"], "margin": float(m_)} for r, m_ in zip(rows, margin)]))


def cmd_export(a):
    import warnings; warnings.filterwarnings("ignore")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows = json.loads(Path(a.rows).read_text()); G = groups(rows, a); lab = np.array([r["label"] == "bad" for r in rows]); out = {"schema": "artpipe.aligned_review/2", "ff": a.ff, "models": {}}
    for name, (mask, names) in G.items():
        X = prep(rows, names); fo = np.array([zlib.crc32(r["src"].encode()) % 4 for r in rows]); oof = np.full(len(rows), np.nan)
        for k in range(4):
            tr, va = mask & (fo != k), mask & (fo == k)
            if va.any():
                sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=a.C, max_iter=5000, class_weight="balanced").fit(sc.transform(X[tr]), lab[tr]); oof[va] = m.decision_function(sc.transform(X[va]))
        ff = a.ff_style if name != "generic" else a.ff
        th = float(pick_threshold(oof, lab, mask, a.ff, ff, a.want if name != "generic" else 0)); sc = StandardScaler().fit(X[mask]); m = LogisticRegression(C=a.C, max_iter=5000, class_weight="balanced").fit(sc.transform(X[mask]), lab[mask])
        out["models"][name] = {"features": names, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]), "threshold": th, "threshold_region": float(pick_threshold(oof, lab, mask & np.array([r["id"].split(":")[-1] in REGION_CLEAN for r in rows]), 0.05, 0.05, 0)), "ff": ff,
                               "trained_on": {"sources": len({r["src"] for r, mk in zip(rows, mask) if mk}), "plants": int((mask & lab).sum()), "clean": int((mask & ~lab).sum())}}
    Path(a.out).write_text(json.dumps(out)); print("exported", list(out["models"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features"); f.add_argument("--home", required=True); f.add_argument("--out", required=True); f.add_argument("--procs", type=int, default=14)
    for n in ("report", "export"):
        r = sub.add_parser(n); r.add_argument("--rows", required=True); r.add_argument("--ff", type=float, default=0.05); r.add_argument("--C", type=float, default=0.3); r.add_argument("--want", type=float, default=0.0, help="nested style-model rule: lowest false-fail threshold whose inner out-of-fold caught reaches this, between --ff and --ff-style")
        r.add_argument("--ff-style", type=float, default=0.08) if n == "report" else None
        if n == "export":
            r.add_argument("--out", required=True); r.add_argument("--ff-style", type=float, default=0.08)
    a = ap.parse_args(); {"features": cmd_features, "report": cmd_report, "export": cmd_export}[a.cmd](a)

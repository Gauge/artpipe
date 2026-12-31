"""Aligned review: facts on whether a candidate that is an EDIT of a source image (repaint, edit, recolour, upscale, transform) introduced a local defect.

Generic and CPU-only (numpy, OpenCV): per-tile colour, gradient-energy, local-variance and structure change on two tile grids, plus global
palette and edge change, after resizing the candidate to the source and undoing a small global shift. A logistic model over 48 such measures
(coefficients in workflows/artpipe/tuning/aligned_review.json, fitted by eval/artpipe/reviewer_aligned_r9.py; pixel art and line art have their own style-aware models, reviewer_styleaware_r10.py) gives a margin; margin > 0
means "a local defect is suspected". The result is a fact for the calling AI, not a verdict: it applies only when the candidate is an edit
of the source (same aspect ratio); otherwise it says so and returns nothing. Measured held-out by source on 72 sources (characters,
objects, scenes, pixel art; 9 styles); the per-kind and per-style rates, the bars and the report path are in the model's `held_out`
block and come back with every result. Characters, pixel art and line art are reported with their own rates; a group that misses the bars makes the result advisory.
Not a default reviewer or gate: nothing in the pipeline calls it; adopting it is a project decision (docs/dev/design/TUNING.md).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[2] / "workflows/artpipe/tuning/aligned_review.json"


def oklab(rgb):
    c = rgb.astype(np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
    lms = np.cbrt(c @ M1.T)
    M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
    return lms @ M2.T


def tile_pool(x, g):
    h, w = x.shape[:2]; th, tw = h // g, w // g
    return x[:th * g, :tw * g].reshape(g, th, g, tw, *x.shape[2:]).mean((1, 3))


def agg(v, name):
    v = np.asarray(v).ravel(); s = np.sort(v)[::-1]
    return {f"{name}_max": float(s[0]), f"{name}_top3": float(s[:3].mean()), f"{name}_p90": float(np.percentile(v, 90)), f"{name}_mean": float(v.mean())}


def features(ref, cand):
    """48 measures of how a candidate differs from its source (uint8 RGB arrays)."""
    import cv2
    h, w = ref.shape[:2]
    if cand.shape[:2] != (h, w):
        cand = cv2.resize(cand, (w, h), interpolation=cv2.INTER_AREA if cand.shape[0] > h else cv2.INTER_CUBIC)
    L = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lr, lc = L(ref), L(cand); f = {}
    (sx, sy), resp = cv2.phaseCorrelate(lr, lc); f["shift_px"] = float(math.hypot(sx, sy)) / max(h, w) * 100
    if 0.3 < math.hypot(sx, sy) <= 8:
        M = np.float32([[1, 0, -sx], [0, 1, -sy]]); cand = cv2.warpAffine(cand, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); lc = L(cand)
    A, B = oklab(ref), oklab(cand); dE = np.sqrt(((A - B) ** 2).sum(-1))
    f.update({"dE_mean": float(dE.mean()), "dE_p99": float(np.percentile(dE, 99)), "dE_gt05": float((dE > 0.05).mean()), "dE_gt12": float((dE > 0.12).mean())})
    gr = np.hypot(cv2.Sobel(lr, cv2.CV_32F, 1, 0), cv2.Sobel(lr, cv2.CV_32F, 0, 1)); gc = np.hypot(cv2.Sobel(lc, cv2.CV_32F, 1, 0), cv2.Sobel(lc, cv2.CV_32F, 0, 1))
    k = np.ones((5, 5), np.float32) / 25; vr = cv2.filter2D(lr * lr, -1, k) - cv2.filter2D(lr, -1, k) ** 2; vc = cv2.filter2D(lc * lc, -1, k) - cv2.filter2D(lc, -1, k) ** 2
    cov = cv2.filter2D(lr * lc, -1, k) - cv2.filter2D(lr, -1, k) * cv2.filter2D(lc, -1, k)
    ncc = cov / np.sqrt(np.maximum(vr, 1e-3) * np.maximum(vc, 1e-3)); ncc = np.clip(ncc, -1, 1)
    for g in (12, 24):
        t_dE = tile_pool(dE, g); t_ab = tile_pool(np.sqrt(((A[..., 1:] - B[..., 1:]) ** 2).sum(-1)), g)
        t_g = np.abs(np.log((tile_pool(gc, g) + 2.0) / (tile_pool(gr, g) + 2.0))); t_v = np.abs(np.log((tile_pool(vc, g) + 1.0) / (tile_pool(vr, g) + 1.0)))
        act = tile_pool(gr, g) > 3.0; t_s = np.where(act, 1 - tile_pool(ncc, g), 0.0)
        for name, t in (("dE", t_dE), ("ab", t_ab), ("grad", t_g), ("var", t_v), ("ncc", t_s)):
            f.update(agg(t, f"g{g}_{name}"))
    pr = lambda lab: np.bincount(np.clip((lab.reshape(-1, 3) * [4, 3, 3] + [0, 1.0, 1.0]).astype(int) % 6 * 1, 0, 5)[:, 0] * 36 + np.clip(((lab.reshape(-1, 3)[:, 1] + 0.3) / 0.6 * 6).astype(int), 0, 5) * 6 + np.clip(((lab.reshape(-1, 3)[:, 2] + 0.3) / 0.6 * 6).astype(int), 0, 5), minlength=216).astype(np.float32)
    ha, hb = pr(A), pr(B); f["pal_l1"] = float(np.abs(ha / ha.sum() - hb / hb.sum()).sum())
    # global structure: edge-map correlation and fg-extent change (rough: pixels whose gradient exceeds a threshold)
    ea, eb = (gr > 20), (gc > 20); f["edge_iou"] = 1 - float((ea & eb).sum() / max(1, (ea | eb).sum())); f["edge_area"] = abs(math.log((eb.mean() + 1e-4) / (ea.mean() + 1e-4)))
    return f




# ---------------------------------------------------------------- style-aware measures

def _align(ref, cand, integer=True):
    """Candidate resized to the source's size (nearest when it is an exact multiple) and a small global shift undone (whole pixels by default)."""
    import cv2
    h, w = ref.shape[:2]
    if cand.shape[:2] != (h, w):
        ch, cw = cand.shape[:2]
        exact = ch % h == 0 and cw % w == 0 and ch // h == cw // w
        cand = cv2.resize(cand, (w, h), interpolation=cv2.INTER_NEAREST if exact else cv2.INTER_AREA if ch > h else cv2.INTER_CUBIC)
    g = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32)
    (sx, sy), _ = cv2.phaseCorrelate(g(ref), g(cand))
    if 0.3 < math.hypot(sx, sy) <= 8:
        if integer:
            sx, sy = round(sx), round(sy)
        cand = cv2.warpAffine(cand, np.float32([[1, 0, -sx], [0, 1, -sy]]), (w, h), flags=cv2.INTER_NEAREST if integer else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cand


def grid_step(rgb):
    """Pixel-art cell size of an image (largest step in 2..16 whose cells are >= 80% uniform), 0 when it has no grid."""
    lab = oklab(rgb)[..., 0]; h, w = lab.shape; best = 0
    for s in (2, 3, 4, 5, 6, 8, 10, 12, 16):
        th, tw = h // s, w // s
        if th < 4 or tw < 4:
            continue
        c = lab[:th * s, :tw * s].reshape(th, s, tw, s)
        if float((c.std((1, 3)) < 0.01).mean()) >= 0.8 and float((c.max((1, 3)) - c.min((1, 3)) < 0.02).mean()) >= 0.8:
            best = s
    return best


def pixel_features(ref, cand):
    """Per-cell and exact-palette differences on the source's pixel grid (cells of 4 px when the source has no grid)."""
    import cv2
    cand = _align(ref, cand); s0 = grid_step(ref); s = s0 or 4; h, w = ref.shape[:2]; f = {"px_grid": float(s0 > 0)}
    A, B = oklab(ref), oklab(cand); th, tw = max(1, h // s), max(1, w // s)
    ca = A[:th * s, :tw * s].reshape(th, s, tw, s, 3).mean((1, 3)); cb = B[:th * s, :tw * s].reshape(th, s, tw, s, 3).mean((1, 3)); d = np.sqrt(((ca - cb) ** 2).sum(-1))
    n = d.size; ch = d > 0.06; f["px_cell_frac04"] = float((d > 0.04).mean()); f["px_cell_frac10"] = float((d > 0.10).mean()); f["px_cell_n10"] = float((d > 0.10).sum())
    f["px_cell_top3"] = float(np.sort(d.ravel())[::-1][:3].mean()); f["px_cell_max"] = float(d.max())
    k = cv2.connectedComponentsWithStats(ch.astype(np.uint8), connectivity=8)[2]; f["px_cc_max"] = float(k[1:, 4].max() / n) if len(k) > 1 else 0.0
    nb = cv2.dilate(ch.astype(np.uint8), np.ones((3, 3), np.uint8)) - ch.astype(np.uint8); iso = ch & (cv2.blur(ch.astype(np.float32), (3, 3)) * 9 <= 1.01); f["px_iso_cells"] = float(iso.sum())
    # exact palette: colours with >= 0.2% of the source's pixels; share of candidate pixels far from every one of them
    q = (ref >> 3).reshape(-1, 3); codes = (q[:, 0].astype(np.int32) << 10) | (q[:, 1].astype(np.int32) << 5) | q[:, 2]
    u, cnt = np.unique(codes, return_counts=True); pal = u[cnt >= max(2, 0.002 * len(codes))][:64]
    pal_rgb = np.stack([(pal >> 10) << 3, ((pal >> 5) & 31) << 3, (pal & 31) << 3], 1).astype(np.uint8) + 4; P = oklab(pal_rgb[None])[0]
    idx = np.random.default_rng(0).choice(h * w, min(h * w, 60000), replace=False); Bs = B.reshape(-1, 3)[idx]
    dm = np.sqrt(((Bs[:, None, :] - P[None]) ** 2).sum(-1)).min(1); f["px_off_pal"] = float((dm > 0.04).mean()); f["px_off_mean"] = float(dm.mean())
    qb = (cand >> 3).reshape(-1, 3); cb_ = (qb[:, 0].astype(np.int32) << 10) | (qb[:, 1].astype(np.int32) << 5) | qb[:, 2]; ub, cntb = np.unique(cb_, return_counts=True)
    f["px_pal_ratio"] = abs(math.log((int((cntb >= max(2, 0.002 * len(cb_))).sum()) + 1) / (len(pal) + 1)))
    ur = lambda x: float((x[:th * s, :tw * s, 0].reshape(th, s, tw, s).std((1, 3)) < 0.01).mean())
    f["px_uniform_drop"] = ur(A) - ur(B)
    return f


def line_features(ref, cand):
    """Stroke differences with anti-alias noise ignored: ink masks within 2 px of each other, missing/extra stroke shares, stroke width, ink colour."""
    import cv2
    cand = _align(ref, cand, integer=False); h, w = ref.shape[:2]
    def ink(x):
        g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY); t, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        m = m > 0
        return (~m if m.mean() > 0.5 else m)
    ir, ic = ink(ref), ink(cand); f = {}
    dr = cv2.distanceTransform((~ir).astype(np.uint8), cv2.DIST_L2, 3); dc = cv2.distanceTransform((~ic).astype(np.uint8), cv2.DIST_L2, 3)
    miss = ir & (dc > 2.0); extra = ic & (dr > 2.0); nr, nc = max(1, int(ir.sum())), max(1, int(ic.sum()))
    f.update({"ln_miss": float(miss.sum() / nr), "ln_extra": float(extra.sum() / nc), "ln_ink_ratio": abs(math.log(nc / nr))})
    g = 16; th, tw = h // g, w // g
    tr = ir[:th * g, :tw * g].reshape(g, th, g, tw).sum((1, 3)); tm = miss[:th * g, :tw * g].reshape(g, th, g, tw).sum((1, 3)); te = extra[:th * g, :tw * g].reshape(g, th, g, tw).sum((1, 3))
    tc = ic[:th * g, :tw * g].reshape(g, th, g, tw).sum((1, 3)); mn = max(8, 0.0005 * h * w)
    f["ln_tile_miss"] = float((tm / np.maximum(tr, mn)).max()); f["ln_tile_extra"] = float((te / np.maximum(tc, mn)).max()); f["ln_tile_miss_abs"] = float(tm.max() / nr); f["ln_tile_extra_abs"] = float(te.max() / nc)
    for name, m in (("miss", miss), ("extra", extra)):
        k = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)[2]; f[f"ln_cc_{name}"] = float(k[1:, 4].max() / (nr if name == "miss" else nc)) if len(k) > 1 else 0.0
    bw = lambda m: float(m.sum()) / max(1.0, float((cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0).sum()))
    f["ln_width"] = abs(math.log((bw(ic) + 1e-3) / (bw(ir) + 1e-3)))
    A, B = oklab(ref), oklab(cand)
    f["ln_ink_colour"] = float(np.linalg.norm(A[ir].mean(0) - B[ic].mean(0))) if ir.any() and ic.any() else 0.0
    f["ln_bg_colour"] = float(np.linalg.norm(A[~ir].mean(0) - B[~ic].mean(0))) if (~ir).any() and (~ic).any() else 0.0
    ncomp = lambda m: cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0]
    f["ln_components"] = abs(math.log(ncomp(ic) / ncomp(ir)))
    return f


def load_model(path=None):
    return json.loads(Path(path or MODEL).read_text())


def _x(f, m):
    x = np.array([f[k] for k in m["features"]], float); x = np.sign(x) * np.log1p(np.abs(x) * 20)
    return (x - np.array(m["mean"])) / np.array(m["scale"])


def _review_region(ref, cand, blob, kind, style, region, ring):
    """Region mode: `region` is the edit mask (or the instructed region) as a bool/0-255 array. Preservation is read outside it only: the region, grown by `ring`
    px, is put back from the source in the candidate, so what the edit was meant to change cannot count as a defect. Change inside the region is reported as
    expected (mean Oklab dE and share), not scored. Outside the region a clean edit is unchanged, so the margin is read against `threshold_region`
    (the 5% quantile of out-of-fold scores over re-encodes and faint grain only, the harmless changes a clean edit shows outside its region). A region that covers nearly everything leaves too little outside to read: not applicable."""
    import cv2
    ch, cw = cand.shape[:2]
    m = np.asarray(region); m = (m > 127) if m.dtype == np.uint8 else m.astype(bool)
    m = cv2.resize(m.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    k = m if ring <= 0 else cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1, 2 * ring + 1))) > 0
    if k.mean() > 0.9:
        return {"applies": False, "reason": "the region covers almost the whole picture; nothing outside it to compare"}
    rs = cv2.resize(ref, (cw, ch), interpolation=cv2.INTER_AREA)
    inside = float(np.linalg.norm(oklab(cand)[m] - oklab(rs)[m], axis=-1).mean()) if m.any() else 0.0
    out = review(ref, np.where(k[..., None], rs, cand), blob, kind=kind, style=style, _th="threshold_region")
    out["mode"] = "region"; out["region"] = {"share": round(float(m.mean()), 4), "ring_px": ring, "inside_dE_mean": round(inside, 4), "inside": "change expected, not scored"}
    return out


def bench(model, kind=None, style=None) -> dict:
    """Held-out facts for the groups named: measured rates, whether they meet the bars, and the report they come from.

    An unnamed or unmeasured group falls back to the pooled rate and is advisory."""
    held = model["held_out"]; bars = held["bars"]
    meets = lambda r: r["caught"] >= bars["caught"] and r["false_fail"] <= bars["false_fail"]
    groups = {}
    for table, name in (("kinds", kind), ("styles", style)):
        if name is not None:
            rate = held[table].get(name)
            groups[f"{table[:-1]}:{name}"] = dict(rate, meets_bars=meets(rate)) if rate else {"measured": False, "meets_bars": False}
    out = {"report": held["report"], "bars": bars, "pooled": dict(held["pooled"], meets_bars=meets(held["pooled"])), "groups": groups}
    out["advisory"] = not groups or not all(g["meets_bars"] for g in groups.values())
    return out


def review(ref, cand, model=None, *, kind=None, style=None, region=None, ring=6, _th="threshold") -> dict:
    """Facts about candidate `cand` as an edit of `ref` (uint8 RGB arrays). Returns {"applies": False, "reason": ...} when the pair is not an edit.

    `kind` (characters, objects, scenes, pixel_art) and `style` select the held-out rates reported under `bench`; `advisory` is true when a named
    group does not meet the bars or no group is named. A style with its own model (pixel_art, line_art) is scored by that model (schema 2:
    `models` = generic + per-style; schema 1 is one generic model); the pixel-grid and stroke measures are computed only when the model uses them."""
    blob = model or load_model()
    (h, w), (ch, cw) = ref.shape[:2], cand.shape[:2]
    if abs(math.log((cw / ch) / (w / h))) > 0.02:
        return {"applies": False, "reason": "candidate is not an edit of the source (different aspect ratio); aligned review does not apply"}
    if region is not None:
        return _review_region(ref, cand, blob, kind, style, region, ring)
    models = blob.get("models") or {"generic": blob}
    name = style if style in models else "generic"; m = models[name]
    f = features(ref, cand)
    if any(k.startswith("px_") for k in m["features"]):
        f.update(pixel_features(ref, cand))
    if any(k.startswith("ln_") for k in m["features"]):
        f.update(line_features(ref, cand))
    margin = float(_x(f, m) @ np.array(m["coef"]) + m["intercept"] - m.get(_th, m["threshold"]))
    facts = bench(blob, kind, style)
    return {"applies": True, "model": name, "defect_suspected": margin > 0, "margin": round(margin, 3), "false_fail_target": m.get("ff", blob.get("ff")),
            "advisory": facts["advisory"], "bench": facts,
            "facts": {k: round(float(f[k]), 4) for k in ("dE_mean", "dE_p99", "g12_dE_max", "g24_dE_max", "g24_grad_max", "g24_ncc_max", "pal_l1", "edge_iou", "shift_px")}}

"""Round 7: per-defect measures for planted character defects (pose, proportions, hands, hair, accents) vs the original.

For each (original, candidate) pair it computes cheap local measures: DWPose keypoint shifts and limb-length ratios, silhouette
shape, hand-crop and head-crop Oklab differences and texture ratios, foreground palette shift, tiled maximum colour difference.
Candidates: every planted known-bad of a validation character, plus clean variants (JPEG q90; a 2-px shift; a 0.97 rescale round trip).
NOTE: plants are edits of the original, so they stay pixel-aligned with it; real tuning candidates are new renders (different pose).
Aligned measures (hand/head crops, tiles) therefore overstate what they would do on renders; the pose-agnostic ones (palette, ratios) do not.
Usage: python -I reviewer_tools_r7.py --home HOME --out FILE.json [--chars N]    (ARTPIPE_EXTRA_MODELS points at models/detail)
"""
from __future__ import annotations

import argparse, io, json, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image


def oklab(rgb):
    c = rgb.astype(np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
    lms = np.cbrt(c @ M1.T)
    M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)
    return lms @ M2.T


def figure_mask(rgb):
    import design_views
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    _, mask, _ = design_views.extract_foreground(rgba)
    return np.asarray(mask) > 0


def sil(mask):
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return dict(h=1, w=1, area=1, cx=0, top=0, bot=1)
    return dict(h=ys.max() - ys.min() + 1, w=xs.max() - xs.min() + 1, area=int(mask.sum()), cx=float(xs.mean()), top=int(ys.min()), bot=int(ys.max()))


def box_around(pts, pad, shape):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    h, w = shape[:2]
    x0, x1 = max(0, int(min(xs) - pad)), min(w, int(max(xs) + pad)); y0, y1 = max(0, int(min(ys) - pad)), min(h, int(max(ys) + pad))
    return (x0, y0, x1, y1) if x1 - x0 > 4 and y1 - y0 > 4 else None


def crop_stats(lab_a, lab_b, box, ma=None, mb=None):
    if box is None:
        return {"de": 0.0, "var_ratio": 1.0, "ok": 0}
    x0, y0, x1, y1 = box
    a, b = lab_a[y0:y1, x0:x1], lab_b[y0:y1, x0:x1]
    de = np.sqrt(((a - b) ** 2).sum(-1))
    def tex(x):
        g = x[..., 0]; return float(np.var(g[1:, 1:] - g[:-1, :-1])) + 1e-6
    return {"de": float(de.mean()), "de_p90": float(np.percentile(de, 90)), "var_ratio": math.log(tex(b) / tex(a)), "mean_dl": float(abs(a[..., 0].mean() - b[..., 0].mean())), "ok": 1}


def palette_shift(lab_a, ma, lab_b, mb, bins=6):
    def hist(lab, m):
        v = lab[m]
        if len(v) < 50:
            return np.ones(bins ** 3) / bins ** 3
        q = np.clip(((v - np.array([0, -0.3, -0.3])) / np.array([1.0, 0.6, 0.6]) * bins).astype(int), 0, bins - 1)
        h = np.bincount(q[:, 0] * bins * bins + q[:, 1] * bins + q[:, 2], minlength=bins ** 3).astype(np.float64)
        return h / h.sum()
    ha, hb = hist(lab_a, ma), hist(lab_b, mb)
    return {"pal_l1": float(np.abs(ha - hb).sum()), "pal_max": float(np.abs(ha - hb).max())}


def register(rgb_a, rgb_b):
    """Shift candidate b onto a's canvas so the two silhouettes share their top edge and horizontal centre (edits keep the head fixed)."""
    ma, mb = figure_mask(rgb_a), figure_mask(rgb_b)
    ya, xa = np.nonzero(ma); yb, xb = np.nonzero(mb)
    if not len(ya) or not len(yb):
        return rgb_b
    dy = int(ya.min() - yb.min()); dx = int((xa.min() + xa.max()) / 2 - (xb.min() + xb.max()) / 2)
    h, w = rgb_a.shape[:2]; bg = np.median(np.concatenate([rgb_b[0], rgb_b[-1]]), axis=0).astype(np.uint8)
    out = np.empty((h, w, 3), np.uint8); out[:] = bg
    hb, wb = rgb_b.shape[:2]
    y0, x0 = max(0, dy), max(0, dx); sy0, sx0 = max(0, -dy), max(0, -dx)
    hh, ww = min(h - y0, hb - sy0), min(w - x0, wb - sx0)
    if hh > 0 and ww > 0:
        out[y0:y0 + hh, x0:x0 + ww] = rgb_b[sy0:sy0 + hh, sx0:sx0 + ww]
    return out


def pair_features(det, rgb_a, rgb_b):
    from refpose import BODY
    raw_mask_b = figure_mask(rgb_b)
    if rgb_a.shape != rgb_b.shape:
        rgb_b = register(rgb_a, rgb_b)
    la, lb = oklab(rgb_a), oklab(rgb_b)
    ma, mb = figure_mask(rgb_a), figure_mask(rgb_b)
    sa, sb = sil(ma), sil(raw_mask_b)
    f = {"sil_h": abs(math.log(sb["h"] / sa["h"])), "sil_w": abs(math.log(sb["w"] / sa["w"])), "sil_area": abs(math.log(sb["area"] / sa["area"])),
         "sil_iou": 1 - float((ma & mb).sum() / max(1, (ma | mb).sum()))}
    f.update(palette_shift(la, ma, lb, mb))
    # tiled colour change (aligned): max over 8x8 tiles of mean dE inside the figure
    h, w = ma.shape; de = np.sqrt(((la - lb) ** 2).sum(-1)); tiles = []
    for i in range(8):
        for j in range(8):
            t = np.s_[i * h // 8:(i + 1) * h // 8, j * w // 8:(j + 1) * w // 8]
            if ma[t].mean() > 0.2:
                tiles.append(float(de[t][ma[t]].mean()))
    f["tile_max"] = max(tiles) if tiles else 0.0
    f["tile_p90"] = float(np.percentile(tiles, 90)) if tiles else 0.0
    # pose
    pa, pb = det(rgb_a, fallback_box=(0, 0, w, h)), det(rgb_b, fallback_box=(0, 0, w, h))
    ba, bb = pa["body"], pb["body"]; H = sa["h"]
    names = [n for n in ("l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_shoulder", "r_shoulder", "l_hip", "r_hip") if n in ba and n in bb]
    disp = [math.hypot(ba[n][0] - bb[n][0], ba[n][1] - bb[n][1]) / H for n in names]
    f["kp_max"] = max(disp) if disp else 0.0; f["kp_mean"] = float(np.mean(disp)) if disp else 0.0; f["kp_n"] = len(names)
    def seg(b, p, q):
        return math.hypot(b[p][0] - b[q][0], b[p][1] - b[q][1]) if p in b and q in b else None
    lr = []
    for side in ("l", "r"):
        for p, q in ((f"{side}_hip", f"{side}_knee"), (f"{side}_knee", f"{side}_ankle"), (f"{side}_shoulder", f"{side}_hip"), (f"{side}_shoulder", f"{side}_elbow"), (f"{side}_elbow", f"{side}_wrist")):
            x, y = seg(ba, p, q), seg(bb, p, q)
            if x and y and x > 10:
                lr.append(abs(math.log(y / x)))
    f["seg_ratio_max"] = max(lr) if lr else 0.0
    f["seg_ratio_mean"] = float(np.mean(lr)) if lr else 0.0
    # body proportions that need no alignment: leg / torso, from the candidate alone vs the original
    def ratio(b):
        hips = [b[n][1] for n in ("l_hip", "r_hip") if n in b]; sh = [b[n][1] for n in ("l_shoulder", "r_shoulder") if n in b]; an = [b[n][1] for n in ("l_ankle", "r_ankle") if n in b]
        return ((sum(an) / len(an) - sum(hips) / len(hips)) / max(1e-6, sum(hips) / len(hips) - sum(sh) / len(sh))) if hips and sh and an else None
    ra, rb = ratio(ba), ratio(bb)
    f["leg_torso"] = abs(math.log(rb / ra)) if ra and rb and ra > 0 and rb > 0 else 0.0
    # hands: crops around the original's hand keypoints
    hands = []
    for key in ("l_hand", "r_hand"):
        if pa.get(key):
            hands.append(crop_stats(la, lb, box_around(pa[key], 18, rgb_a.shape)))
        elif ("l_wrist" if key == "l_hand" else "r_wrist") in ba:
            hands.append(crop_stats(la, lb, box_around([ba["l_wrist" if key == "l_hand" else "r_wrist"]], 0.06 * H, rgb_a.shape)))
    hands = [x for x in hands if x["ok"]]
    f["hand_de"] = max((x["de"] for x in hands), default=0.0); f["hand_var"] = max((abs(x["var_ratio"]) for x in hands), default=0.0)
    f["hand_present"] = int(bool(pa.get("l_hand") or pa.get("r_hand"))); f["hand_present_c"] = int(bool(pb.get("l_hand") or pb.get("r_hand")))
    # head / hair: region above the original's chin, within the figure width
    head = None
    if "nose" in ba:
        r = 0.09 * H; cx, cy = ba["nose"]; head = (int(cx - r), int(max(0, cy - 1.6 * r)), int(cx + r), int(cy + 1.0 * r))
    hs = crop_stats(la, lb, head)
    f.update({"head_de": hs["de"], "head_var": abs(hs["var_ratio"]), "head_dl": hs.get("mean_dl", 0.0)})
    # hair mottling: within the head crop, per-pixel colour spread over fixed-size cells (no reference needed)
    if head:
        x0, y0, x1, y1 = head
        def cellvar(lab):
            c = lab[max(0, y0):y1, max(0, x0):x1]
            hh, ww = c.shape[0] // 6 * 6, c.shape[1] // 6 * 6
            c = c[:hh, :ww].reshape(hh // 6, 6, ww // 6, 6, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 36, 3)
            return float(np.sqrt(c.var(1).sum(-1)).mean())
        f["head_cellvar"] = abs(cellvar(lb) - cellvar(la))
    else:
        f["head_cellvar"] = 0.0
    return f


def variants(path_clean, tmp):
    """Clean candidates: the original through encodes, small shifts, rescale round trips, mild noise and brightness (no defect)."""
    im = Image.open(path_clean).convert("RGB"); w, h = im.size; a = np.asarray(im); out = {}
    for q in (75, 90, 95):
        b = io.BytesIO(); im.save(b, "JPEG", quality=q); out[f"clean_jpeg{q}"] = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    for d in (1, 2, 4):
        out[f"clean_shift{d}"] = Image.fromarray(np.roll(a, (d, d), (0, 1)))
    for sc in (0.95, 0.97, 1.03):
        out[f"clean_rescale{int(sc * 100)}"] = im.resize((int(w * sc), int(h * sc)), Image.LANCZOS).resize((w, h), Image.LANCZOS)
    rng = np.random.default_rng(7)
    out["clean_noise"] = Image.fromarray(np.clip(a.astype(np.float32) + rng.normal(0, 3, a.shape), 0, 255).astype(np.uint8))
    out["clean_bright"] = Image.fromarray(np.clip(a.astype(np.float32) * 1.03, 0, 255).astype(np.uint8))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--out", required=True); ap.add_argument("--chars", type=int, default=30); a = ap.parse_args()
    import refpose
    det = refpose.DWPose(threads=8)
    V = Path(a.home) / "data/artpipe/validation/chars"
    cases = json.loads((V / "manifest.json").read_text())["cases"]
    # same order as reviewer_bench_r6.pick_cases so the first 10 are the 110-plant set
    seen, order = set(), []
    for c in cases:
        if c["style"] not in seen:
            seen.add(c["style"]); order.append(c)
    order += [c for c in cases if c not in order]; cases = order[: a.chars]
    out = Path(a.out); rows = json.loads(out.read_text()) if out.is_file() else []
    done = {r["id"] for r in rows}
    for ci, c in enumerate(cases):
        orig = np.asarray(Image.open(V / c["clean_image"]).convert("RGB"))
        t0 = time.time()
        cands = [(f"{c['id']}:{b['id']}", "bad", b["gate"], b["severity"], np.asarray(Image.open(V / b["image"]).convert("RGB"))) for b in c["known_bad"] if b.get("applicable", True)]
        cands += [(f"{c['id']}:{k}", "clean", "clean", "", np.asarray(v)) for k, v in variants(V / c["clean_image"], None).items()]
        for cid, label, gate, sev, arr in cands:
            if cid in done:
                continue
            try:
                f = pair_features(det, orig, arr)
            except Exception as e:
                print("fail", cid, type(e).__name__, str(e)[:80]); continue
            rows.append({"id": cid, "case": c["id"], "case_idx": ci, "style": c["style"], "label": label, "gate": gate, "severity": sev, **f})
        out.write_text(json.dumps(rows)); print(ci, c["id"], len(rows), round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()

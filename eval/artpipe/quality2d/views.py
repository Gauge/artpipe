"""Per-view measures for character turnarounds: height, silhouette, identity and left/right.

Supplementary to `metrics.py`. Works on one sheet with several figures side by side, or on a
list of single-view images. Everything is measured on the raw pixels before any normalisation.

- Figures come from the border-colour foreground mask (`metrics.foreground`). Small detached
  pieces (a hand, a strap) join the figure whose column span they overlap most, or the
  nearest one within half its width.
- Height and silhouette: raw figure heights, the height spread over the median height, the
  ground-line (feet) and top-line spread over the median height, and widths relative to the
  first view. Per-view images must share one canvas size for these to be comparable.
- Identity: DINOv3 ViT-L CLS cosine between every pair of figure crops (on CPU by default).
  Front and back views legitimately differ, so compare methods on the same views, not
  against a fixed threshold.
- Left/right: for briefs that name a one-sided marker colour (`marker`), the colour mask's
  centroid relative to the figure's centre column. The body's left is on image right in a
  front view and on image left in a back view. Side views are not checked, because a yaw-90 view
  (CCW orbit) shows the body's left side and prompts may show either. `lr_flip` is true when a visible
  marker sits on the wrong side in a front or back view.

Run: python eval/artpipe/quality2d/views.py IMAGE [IMAGE...] --views front side back
     [--marker '{"rgb":[220,30,30],"side":"left"}'] [--no-dino]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics  # noqa: E402

FIGURE_MIN_SHARE = 0.01     # a component above this share of the canvas is a figure candidate
MARKER_OKLAB_MAX = 0.10     # Oklab distance that still counts as the marker colour
MARKER_MIN_SHARE = 0.002    # marker pixels needed, as a share of the figure's area
MARKER_CENTRE_DEADBAND = 0.04  # centroid offsets within this share of figure width are "centre"
# Expected sign of the marker's offset from the figure centre (image x) for a left-side marker.
LEFT_SIGN = {"front": 1, "back": -1}


def _oklab(rgb):
    from checks import colour

    return colour.srgb_to_oklab(rgb, scale="byte")


def split(mask, expected=None):
    """Figure boxes (x0, y0, x1, y1) and their masks, left to right."""
    mask = np.asarray(mask, dtype=bool)
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    slices = ndimage.find_objects(labels)
    big = [i for i in range(1, len(sizes)) if sizes[i] >= FIGURE_MIN_SHARE * mask.size]
    if expected and len(big) > expected:  # keep the largest, merge the rest below
        big = sorted(sorted(big, key=lambda i: -sizes[i])[:expected])
    figs = {i: labels == i for i in big}
    for i in range(1, len(sizes)):
        if i in figs or slices[i - 1] is None or not sizes[i]:
            continue
        xs = slices[i - 1][1]
        best, score = None, None
        for j in figs:
            fx = slices[j - 1][1]
            o = min(xs.stop, fx.stop) - max(xs.start, fx.start)  # negative: gap between spans
            if o > -0.5 * (fx.stop - fx.start) and (score is None or o > score):
                best, score = j, o
        if best is not None:
            figs[best] |= labels == i
    out = []
    for m in figs.values():
        ys, xs = np.nonzero(m)
        out.append(((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), m))
    return sorted(out, key=lambda f: f[0][0])


def _marker(rgb, fig_mask, box, marker):
    lab = _oklab(rgb)
    target = _oklab(np.asarray(marker["rgb"], dtype=np.float64))
    hit = fig_mask & (np.linalg.norm(lab - target, axis=-1) < marker.get("tolerance", MARKER_OKLAB_MAX))
    area = int(fig_mask.sum())
    count = int(hit.sum())
    if count < MARKER_MIN_SHARE * max(area, 1):
        return {"visible": False, "share": round(count / max(area, 1), 4)}
    ys, xs = np.nonzero(fig_mask)
    centre = float(np.median(xs))
    width = max(box[2] - box[0], 1)
    offset = (float(np.nonzero(hit)[1].mean()) - centre) / width
    side = 0 if abs(offset) < MARKER_CENTRE_DEADBAND else int(math.copysign(1, offset))
    return {"visible": True, "share": round(count / area, 4), "offset": round(offset, 4), "image_side": side}


def figures(images, views=("front", "side", "back"), marker=None):
    """Geometry and left/right measures plus the figure crops (RGBA) for identity scoring."""
    from PIL import Image
    arrays = [np.asarray(Image.open(p).convert("RGB")) for p in images]
    sheet = len(arrays) == 1 and len(views) > 1
    figs = []  # (rgb, box, mask)
    if sheet:
        mask, _ = metrics.foreground(arrays[0])
        figs = [(arrays[0], box, m) for box, m in split(mask, expected=len(views))]
    else:
        for a in arrays:
            mask, _ = metrics.foreground(a)
            found = split(mask, expected=1)
            if found:
                figs.append((a, found[0][0], found[0][1]))
    out = {"views": list(views), "sheet": sheet, "figure_count": len(figs),
           "count_ok": len(figs) == len(views)}
    if not figs:
        return out, []
    heights = [b[3] - b[1] for _, b, _ in figs]
    widths = [b[2] - b[0] for _, b, _ in figs]
    med = float(np.median(heights))
    out.update({
        "heights_px": heights, "widths_px": widths,
        "height_drift": round((max(heights) - min(heights)) / med, 4),
        "ground_drift": round((max(b[3] for _, b, _ in figs) - min(b[3] for _, b, _ in figs)) / med, 4),
        "top_drift": round((max(b[1] for _, b, _ in figs) - min(b[1] for _, b, _ in figs)) / med, 4),
        "width_ratio": [round(w / max(widths[0], 1), 4) for w in widths],
        "area_ratio": [round(float(m.sum()) / max(float(figs[0][2].sum()), 1), 4) for _, _, m in figs],
    })
    if not sheet and len({a.shape[:2] for a in arrays}) > 1:
        out["note"] = "single-view images differ in size; pixel heights are not comparable"
    if marker and out["count_ok"]:
        side = marker.get("side", "left")
        per, flips, checked = [], 0, 0
        for view, (rgb, box, m) in zip(views, figs):
            rec = {"view": view, **_marker(rgb, m, box, marker)}
            if view in LEFT_SIGN and rec["visible"] and rec["image_side"] != 0:
                want = LEFT_SIGN[view] * (1 if side == "left" else -1)
                rec["ok"] = rec["image_side"] == want
                checked += 1
                flips += not rec["ok"]
            per.append(rec)
        out["marker"] = per
        out["lr_checked"] = checked
        out["lr_flip"] = flips > 0
    crops = [np.dstack([rgb[y0:y1, x0:x1], (m[y0:y1, x0:x1] * 255).astype(np.uint8)])
             for rgb, (x0, y0, x1, y1), m in figs]
    return out, crops


def embed(crops, device="cpu"):
    """L2-normalised DINOv3 ViT-L CLS embeddings for RGBA crops, one model load."""
    sys.path.insert(0, str(HERE.parents[2] / "tools/artpipe"))
    import dircheck
    weights = dircheck.find_dinov3_weights()
    if weights is None:
        raise FileNotFoundError("DINOv3 weights not found (models/clip_vision/dino_v3_vit_l.safetensors)")
    emb, _ = dircheck._compute_dinov3_embeddings(crops, weights, device_pref=device)
    return np.asarray(emb, dtype=np.float64)


def identity(emb, views):
    pairs = {f"{views[i]}-{views[j]}": round(float(emb[i] @ emb[j]), 4)
             for i in range(len(emb)) for j in range(i + 1, len(emb))}
    vals = list(pairs.values())
    return {"dino_pairs": pairs, "dino_mean": round(float(np.mean(vals)), 4), "dino_min": round(min(vals), 4)}


def measure(images, views=("front", "side", "back"), marker=None, dino=True, device="cpu"):
    """Measures for one sheet (one image, several figures) or several single-view images."""
    out, crops = figures(images, views, marker)
    if dino and len(crops) > 1:
        try:
            out.update(identity(embed(crops, device), out["views"][:len(crops)]))
        except Exception as exc:  # weights missing or no torch: report, do not fail the measure
            out["dino_error"] = str(exc)[:200]
    return out


SUMMARY = ("count_ok", "height_drift", "ground_drift", "dino_mean", "dino_min", "lr_flip")


def score_label(home, label, briefs, views=("front", "side", "back"), device="cpu", dest=None):
    """Measure every generated image of a bench label; writes views.jsonl beside scores.jsonl."""
    out_dir = Path(home) / "output/validation/quality2d" / label
    by_id = {b["id"]: b for b in json.loads(Path(briefs).read_text())["briefs"]}
    rows = [json.loads(l) for l in (out_dir / "runs.jsonl").read_text().splitlines() if l.strip()]
    latest = {}
    for r in rows:
        if r.get("image") and r["brief"] in by_id and by_id[r["brief"]]["subject"] in ("turnaround", "repose"):
            latest[(r["brief"], r["seed"])] = r
    results, all_crops, spans = [], [], []
    for (bid, seed), r in sorted(latest.items()):
        brief = by_id[bid]
        if brief["subject"] == "repose":
            # One figure: left/right on the final front view, identity against the source image.
            rec, crops = figures([r["image"]], ("front",), brief.get("marker"))
            source = Path(home) / Path(r["manifest"]).parent / f"s{seed}" / "pass-01.png"
            if source.is_file() and crops:
                _, src = figures([source], ("front",))
                crops = src[:1] + crops[:1]
                rec["source"] = str(source)
            rec["views"] = ["source", "final"]
        else:
            rec, crops = figures([r["image"]], views, brief.get("marker"))
        rec.update(brief=bid, seed=seed, style=brief["style"], subject=brief["subject"], image=r["image"])
        spans.append((len(all_crops), len(crops)))
        all_crops += crops
        results.append(rec)
    if all_crops:
        emb = embed(all_crops, device)
        for rec, (i, n) in zip(results, spans):
            if n > 1:
                rec.update(identity(emb[i:i + n], rec["views"][:n]))
    dest = Path(dest) if dest else out_dir
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / f"{label}.views.jsonl").open("w") as f:
        for rec in results:
            f.write(json.dumps(rec) + "\n")
    return results


def summarise(results):
    def mean(key, pool=None):
        vals = [float(r[key]) for r in (pool or results) if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None
    marked = [r for r in results if "lr_flip" in r]
    return {"n": len(results), "count_ok": mean("count_ok"), "height_drift": mean("height_drift"),
            "ground_drift": mean("ground_drift"), "dino_mean": mean("dino_mean"), "dino_min": mean("dino_min"),
            "lr_checked": len(marked), "lr_flip_rate": mean("lr_flip", marked) if marked else None}


def paired(results, base, key, higher_better=True):
    """Wins, ties and losses against the baseline on the same brief and seed, with a sign test."""
    ref = {(r["brief"], r["seed"]): r for r in base}
    w = t = l = 0
    for r in results:
        b = ref.get((r["brief"], r["seed"]))
        if not b or r.get(key) is None or b.get(key) is None:
            continue
        d = (float(r[key]) - float(b[key])) * (1 if higher_better else -1)
        w, t, l = w + (d > 1e-9), t + (abs(d) <= 1e-9), l + (d < -1e-9)
    n = w + l
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else None
    return {"wins": w, "ties": t, "losses": l, "p": None if p is None else round(p, 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", nargs="*")
    ap.add_argument("--views", nargs="+", default=["front", "side", "back"])
    ap.add_argument("--marker", help='JSON such as {"rgb":[220,30,30],"side":"left"}')
    ap.add_argument("--no-dino", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--label", help="score a bench label instead of images (pass any image path as a placeholder)")
    ap.add_argument("--baseline", help="label to pair against, already scored")
    ap.add_argument("--briefs", default=str(HERE / "briefs.json"))
    ap.add_argument("--home", default=None)
    ap.add_argument("--out", help="folder for LABEL.views.jsonl and LABEL.views.json (default the label folder)")
    a = ap.parse_args(argv)
    if a.label:
        import os
        home = a.home or os.environ.get("ARTPIPE_HOME") or os.environ.get("ARTPIPE_CANONICAL") or str(HERE.parents[2])
        dest = Path(a.out) if a.out else Path(home) / "output/validation/quality2d" / a.label
        res = score_label(home, a.label, a.briefs, a.views, a.device, dest)
        card = {"label": a.label, "summary": summarise(res)}
        if a.baseline:
            base_path = dest / f"{a.baseline}.views.jsonl"
            base = [json.loads(l) for l in base_path.read_text().splitlines() if l.strip()]
            card["baseline"] = {"label": a.baseline, "summary": summarise([b for b in base if (b["brief"], b["seed"]) in
                                                                          {(r["brief"], r["seed"]) for r in res}])}
            card["paired"] = {k: paired(res, base, k, hb) for k, hb in
                              (("dino_mean", True), ("height_drift", False), ("ground_drift", False))}
        (dest / f"{a.label}.views.json").write_text(json.dumps(card, indent=1) + "\n")
        print(json.dumps(card))
        return
    marker = json.loads(a.marker) if a.marker else None
    print(json.dumps(measure(a.images, a.views, marker, not a.no_dino, a.device)))


if __name__ == "__main__":
    main()

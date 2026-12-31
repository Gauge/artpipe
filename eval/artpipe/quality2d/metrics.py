"""Deterministic image measures and scorecard arithmetic for the 2D quality benchmark.

Everything here runs on the CPU with NumPy, SciPy and Pillow only, so the unit tests stay
offline. Model-based scorers live in models.py.
"""

import math

import numpy as np
from scipy import ndimage

# Thresholds are plain facts about the measures, recorded in every scorecard.
LIMITS = {
    "sharpness_min": 20.0,       # Laplacian variance on a 1024 px long edge, grey 0..255
    "seam_ratio_max": 1.5,       # wrap-edge step over the median interior step
    "border_touch_max": 0.01,    # share of an edge covered by the foreground mask
    "fragment_share_min": 0.002,  # mask components smaller than this share of the image are noise
    "background_tolerance": 24.0,  # RGB distance from the border colour that counts as foreground
    "apose_arm_deg": [15.0, 60.0],
    "apose_asymmetry_deg_max": 12.0,
    "check_pass": 0.5,
}


def grey(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    return rgb[..., 0] * .299 + rgb[..., 1] * .587 + rgb[..., 2] * .114


def resize_long(image, edge=1024):
    """Return a float RGB array with the long edge resampled to `edge` pixels."""
    from PIL import Image
    image = image.convert("RGB")
    scale = edge / max(image.size)
    if abs(scale - 1) > 1e-6:
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float64)


def technical(rgb):
    """Sharpness, clipping and blockiness of an RGB array normalised to a 1024 px long edge."""
    g = grey(rgb)
    lap = ndimage.laplace(g)
    gx, gy = ndimage.sobel(g, 1), ndimage.sobel(g, 0)
    # Eight-pixel grid steps relative to off-grid steps reveal block compression artefacts.
    dx = np.abs(np.diff(g, axis=1)).mean(axis=0)
    on, off = dx[7::8], np.delete(dx, np.s_[7::8])
    block = float(on.mean() / max(off.mean(), 1e-6)) if on.size and off.size else 1.0
    return {
        "sharpness": round(float(lap.var()), 2),
        "tenengrad": round(float(np.mean(gx * gx + gy * gy)), 1),
        "highlight_clip": round(float(np.mean(np.all(rgb >= 254, axis=-1))), 4),
        "shadow_clip": round(float(np.mean(np.all(rgb <= 1, axis=-1))), 4),
        "blockiness": round(block, 3),
        "contrast": round(float(g.std()), 2),
    }


def seam(rgb):
    """Wrap-around step over the median interior step, horizontally and vertically (1 is seamless)."""
    out = {}
    for axis, name in ((1, "seam_x"), (0, "seam_y")):
        a = np.asarray(rgb, dtype=np.float64)
        first, last = np.take(a, 0, axis=axis), np.take(a, -1, axis=axis)
        wrap = np.abs(first - last).mean()
        steps = np.abs(np.diff(a, axis=axis)).mean(axis=tuple(i for i in range(a.ndim) if i != axis))
        out[name] = round(float(wrap / max(np.median(steps), 1e-6)), 3)
    out["seam"] = max(out["seam_x"], out["seam_y"])
    return out


def _figure_module():
    from pathlib import Path
    import sys

    tools = str(Path(__file__).resolve().parents[3] / "tools/artpipe")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from checks import figure as fig

    return fig


def border_colour(rgb, width=4):
    fig = _figure_module()
    bg, spread = fig.border_colour(rgb, width=width, method="median", return_spread=True)
    return np.asarray(bg, dtype=np.float64), spread


def foreground(rgb, tolerance=None):
    """Mask of pixels that differ from the flat border backdrop, flood-filled with holes filled."""
    tolerance = LIMITS["background_tolerance"] if tolerance is None else tolerance
    fig = _figure_module()
    _, spread = fig.border_colour(rgb, width=4, method="median", return_spread=True)
    return fig.figure_mask(rgb, fill_holes=True, tolerance=tolerance), spread


def silhouette(mask):
    """Border contact, fragments and left-right mirror agreement of a foreground mask."""
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    area = mask.sum()
    if not area:
        return {"fg_share": 0.0, "components": 0, "largest_share": 0.0, "border_touch": 0.0,
                "border_sides": [], "mirror_iou": 0.0, "bbox_fill": 0.0}
    labels, count = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())[1:]
    significant = int((sizes >= LIMITS["fragment_share_min"] * h * w).sum())
    sides = {"top": mask[0].mean(), "bottom": mask[-1].mean(), "left": mask[:, 0].mean(), "right": mask[:, -1].mean()}
    ys, xs = np.nonzero(mask)
    cx = xs.mean()
    # Mirror about the mask's own centre column so off-centre framing does not count as asymmetry.
    mirrored = np.zeros_like(mask)
    mx = np.round(2 * cx - xs).astype(int)
    keep = (mx >= 0) & (mx < w)
    mirrored[ys[keep], mx[keep]] = True
    iou = (mask & mirrored).sum() / max((mask | mirrored).sum(), 1)
    box = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
    return {
        "fg_share": round(float(area / (h * w)), 4),
        "components": significant,
        "largest_share": round(float(sizes.max() / area), 4),
        "border_touch": round(float(max(sides.values())), 4),
        "border_sides": sorted(k for k, v in sides.items() if v > LIMITS["border_touch_max"]),
        "mirror_iou": round(float(iou), 4),
        "bbox_fill": round(float(area / box), 4),
    }


def figures(mask, min_share=0.01):
    """Count separate figures as mask components above `min_share` of the image."""
    labels, count = ndimage.label(np.asarray(mask, dtype=bool))
    sizes = np.bincount(labels.ravel())[1:]
    return int((sizes >= min_share * labels.size).sum())


def head_boxes(mask, min_share=0.01, frac=0.22):
    """Head regions as the top `frac` of each figure's bounding box, widened by a quarter."""
    labels, _ = ndimage.label(np.asarray(mask, dtype=bool))
    h, w = labels.shape
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None or (labels[sl] == i).sum() < min_share * h * w:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        bw, top = x1 - x0, y0 + max(1, round((y1 - y0) * frac))
        pad = round(bw * .125)
        boxes.append((max(0, x0 - pad), y0, min(w, x1 + pad), top))
    return sorted(boxes)


def _angle_from_down(top, bottom):
    dx, dy = bottom[0] - top[0], bottom[1] - top[1]
    return math.degrees(math.atan2(abs(dx), dy)) if dy > 0 else 180.0 - math.degrees(math.atan2(abs(dx), -dy))


def apose(points):
    """Arm and leg spread from 2D pose landmarks keyed by name, in image coordinates (y down).

    Arm angle is measured between straight down and the shoulder-to-wrist line. An A-pose has
    both arms inside LIMITS["apose_arm_deg"] and a small left-right difference.
    """
    need = ("left_shoulder", "right_shoulder", "left_wrist", "right_wrist")
    if any(points.get(k) is None for k in need):
        return {"pose_found": False}
    arms = [_angle_from_down(points[f"{s}_shoulder"], points[f"{s}_wrist"]) for s in ("left", "right")]
    out = {"pose_found": True, "arm_left_deg": round(arms[0], 1), "arm_right_deg": round(arms[1], 1),
           "arm_asymmetry_deg": round(abs(arms[0] - arms[1]), 1)}
    if all(points.get(k) is not None for k in ("left_hip", "right_hip", "left_ankle", "right_ankle")):
        legs = [_angle_from_down(points[f"{s}_hip"], points[f"{s}_ankle"]) for s in ("left", "right")]
        out["leg_asymmetry_deg"] = round(abs(legs[0] - legs[1]), 1)
    if all(points.get(k) is not None for k in ("left_elbow", "right_elbow")):
        bends = []
        for s in ("left", "right"):
            a, b, c = (np.array(points[f"{s}_{k}"], dtype=float) for k in ("shoulder", "elbow", "wrist"))
            u, v = a - b, c - b
            cos = float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6))
            bends.append(180.0 - math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
        out["elbow_bend_deg"] = round(max(bends), 1)
    low, high = LIMITS["apose_arm_deg"]
    out["apose_ok"] = bool(all(low <= a <= high for a in arms)
                           and out["arm_asymmetry_deg"] <= LIMITS["apose_asymmetry_deg_max"])
    return out


def yes_probability(yes_logit, no_logit):
    """Two-way softmax of the VLM's next-token logits for Yes and No."""
    m = max(yes_logit, no_logit)
    a, b = math.exp(yes_logit - m), math.exp(no_logit - m)
    return a / (a + b)


def failures(row, brief):
    """Failure tags for one scored image. Each tag names a defect type for the worst-N table."""
    tags = []
    for check in row.get("checks", []):
        if check.get("p_yes") is not None and check["p_yes"] < LIMITS["check_pass"]:
            tags.append(f"check:{check['tag']}")
    tech = row.get("technical", {})
    if tech.get("sharpness") is not None and tech["sharpness"] < LIMITS["sharpness_min"]:
        tags.append("blur")
    if brief.get("tileable") and row.get("seam", {}).get("seam", 0) > LIMITS["seam_ratio_max"]:
        tags.append("visible_seam")
    sil = row.get("silhouette")
    if sil and brief.get("plain"):
        if sil["border_touch"] > LIMITS["border_touch_max"]:
            tags.append("cropped_at_edge")
        if brief.get("figure") and not brief.get("size") and sil["components"] > 1:
            tags.append("fragmented_silhouette")
    if brief.get("subject") == "turnaround" and row.get("figure_count") not in (None, 3):
        tags.append("turnaround_count")
    pose = row.get("pose")
    if brief.get("three_d"):
        if not pose or not pose.get("pose_found"):
            tags.append("pose_not_detected")
        elif not pose.get("apose_ok"):
            tags.append("apose_off")
    det = row.get("detect", {})
    if brief.get("hands") and det.get("hands") is not None and det["hands"] < min(brief["hands"], 2):
        tags.append("hands_not_detected")
    if brief.get("faces") and det.get("faces") is not None and det["faces"] < brief["faces"]:
        tags.append("faces_not_detected")
    return tags


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def summarise(rows):
    """Mean measures for a group of scored image rows."""
    def check_rate(r):
        checks = [c for c in r.get("checks", []) if c.get("p_yes") is not None]
        return sum(c["p_yes"] >= LIMITS["check_pass"] for c in checks) / len(checks) if checks else None

    def all_pass(r):
        rate = check_rate(r)
        return None if rate is None else float(rate == 1.0)

    return {
        "images": len(rows),
        "check_pass_rate": _mean([check_rate(r) for r in rows]),
        "all_checks_pass": _mean([all_pass(r) for r in rows]),
        "check_p_yes": _mean([c["p_yes"] for r in rows for c in r.get("checks", []) if c.get("p_yes") is not None]),
        "hps": _mean([r.get("hps") for r in rows]),
        "sharpness": _mean([r.get("technical", {}).get("sharpness") for r in rows]),
        "defect_free": _mean([float(not r.get("failures")) for r in rows]),
        "seconds": _mean([r.get("seconds") for r in rows]),
        "peak_vram_mib": max([r["peak_vram_mib"] for r in rows if r.get("peak_vram_mib")], default=None),
    }


def scorecard(rows, briefs):
    """Group rows overall, by style, by subject and by brief, and rank failure tags."""
    by_id = {b["id"]: b for b in briefs}
    for row in rows:
        row["failures"] = failures(row, by_id[row["brief"]])
    groups = {"overall": summarise(rows)}
    for key in ("style", "subject", "brief"):
        names = sorted({r[key] for r in rows})
        groups[f"by_{key}"] = {n: summarise([r for r in rows if r[key] == n]) for n in names}
    counts = {}
    for row in rows:
        for tag in row["failures"]:
            counts.setdefault(tag, []).append(row)
    worst = [{"failure": tag, "images": len(hit), "share": round(len(hit) / len(rows), 4),
              "examples": [h["image"] for h in sorted(hit, key=lambda r: (r["brief"], r["seed"]))[:4]]}
             for tag, hit in sorted(counts.items(), key=lambda kv: (-len(kv[1]), kv[0]))]
    return {"limits": LIMITS, **groups, "worst_failures": worst}


def compare(base_rows, test_rows):
    """Paired deltas on the same brief and seed: test minus baseline, with win, tie and loss counts."""
    key = lambda r: (r["brief"], r["seed"])
    base = {key(r): r for r in base_rows}
    pairs = [(base[key(r)], r) for r in test_rows if key(r) in base]
    out = {"pairs": len(pairs)}
    measures = {
        "check_pass_rate": lambda r: summarise([r])["check_pass_rate"],
        "hps": lambda r: r.get("hps"),
        "defect_free": lambda r: float(not r.get("failures")),
        "seconds": lambda r: r.get("seconds"),
    }
    for name, get in measures.items():
        values = [(get(a), get(b)) for a, b in pairs if get(a) is not None and get(b) is not None]
        if not values:
            continue
        deltas = [b - a for a, b in values]
        out[name] = {"baseline": _mean([a for a, _ in values]), "test": _mean([b for _, b in values]),
                     "delta": _mean(deltas), "wins": sum(d > 1e-9 for d in deltas),
                     "ties": sum(abs(d) <= 1e-9 for d in deltas), "losses": sum(d < -1e-9 for d in deltas),
                     "sign_test_p": sign_test(sum(d > 1e-9 for d in deltas), sum(d < -1e-9 for d in deltas))}
    return out


def sign_test(wins, losses):
    """Two-sided exact sign test p-value, ignoring ties."""
    n = wins + losses
    if not n:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


def agreement(pairs):
    """Agreement of automated binary verdicts with reviewer verdicts: accuracy, Cohen's kappa, counts."""
    pairs = [(bool(a), bool(h)) for a, h in pairs if a is not None and h is not None]
    n = len(pairs)
    if not n:
        return {"n": 0}
    tp = sum(a and h for a, h in pairs)
    tn = sum((not a) and (not h) for a, h in pairs)
    fp = sum(a and not h for a, h in pairs)
    fn = sum(h and not a for a, h in pairs)
    po = (tp + tn) / n
    pa, ph = (tp + fp) / n, (tp + fn) / n
    pe = pa * ph + (1 - pa) * (1 - ph)
    kappa = (po - pe) / (1 - pe) if pe < 1 else (1.0 if po == 1 else 0.0)
    return {"n": n, "accuracy": round(po, 4), "kappa": round(kappa, 4), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "reviewer_yes_rate": round(ph, 4), "auto_yes_rate": round(pa, 4)}


def spearman(xs, ys):
    """Spearman rank correlation with average ranks for ties."""
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None

    def ranks(values):
        order = sorted(range(len(values)), key=values.__getitem__)
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2
            i = j + 1
        return out

    rx, ry = ranks([p[0] for p in pairs]), ranks([p[1] for p in pairs])
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(cov / var, 4) if var else None

"""Grade generated images against a character brief (`./art brief check BRIEF IMAGE ...`).

Measures one view image against what the brief asks of that view and returns compact results per
role: the figure in frame with feet visible, palette CIEDE2000 per item (SAM 3 masks), items
present or missing, proportions (item-edge ratios, the intake method), face similarity and art
style (DINOv3 against the brief's own crops). Limits and their evidence are in
docs/artpipe/REFERENCES.md; every limit was first shown failing a known-bad copy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

import refbrief
import refbrief_image as ri
import refbrief_steps as rs

# Provisional: every limit was set on one character's known-bad copies (2026-12-17, REFERENCES.md).
LIMITS = {
    "colour_de": 10.0,        # CIEDE2000 of an item's dominant colour against the brief palette
    "item_share": 0.25,       # an item counts as present at this fraction of its share in the brief
    "proportion_ratio": 0.08,  # median relative difference of item-edge split ratios against the brief
    "min_edges": 3,           # fewer comparable item edges: proportions unmeasured (fail)
    "feet_conf": 0.4,         # DWPose ankle confidence
    "foot_height": 0.5,       # ankle-to-sole height at least this fraction of the brief's
    "style_soft_ratio": 2.0,  # per band: shading softness within this factor of the style source
    "pose_arm": 0.045,        # elbow and wrist offsets from the hip centre, fraction of figure height
    "hand_de": 10.0,          # CIEDE2000 of each hand's median colour against the pose source's hand
    "hand_area": 0.5,         # hand pixels (share of the figure) at least this fraction of the source's
    "accent_ratio": 0.4,      # each accent colour of an item at least this fraction of its share in the source
    "accent_min": 0.005,      # accent colours under this share of the item in the source are not checked
    "hair_hue_ratio": 1.5,    # hair hue spread (IQR) at most this factor of the style source's (floor 4 degrees)
    "hair_tone_ratio": 0.75,  # hair tone peak (share in the busiest 9-L window) at least this fraction of the source's
}
HAIR_HEIGHT = 1024            # hair measures run at this figure height
GATES = ("figure", "colours", "items", "accents", "hair", "proportions", "pose", "hands", "style")
# Provisional: limits set on one character's known-bad copies (2026-12-17) with a thin margin or
# moved after one trial's review. They are reported under "advisory_fails" and block only when
# named in `blocking` (`--blocking pose,hands` or `--blocking all`) until checked on varied briefs.
# colours: the 8-style validation set failed 53% of clean cases at the current limit (2026-12-17).
ADVISORY = ("colours", "accents", "hair", "proportions", "pose", "hands")
ARM = ("l_elbow", "r_elbow", "l_wrist", "r_wrist")
HANDS = "_hands"   # SAM 3 element for the hands; not a brief item
# Sources whose views show the whole figure; a face close-up's quarters are not comparable.
FIGURE_ROLES = ("outfit", "accessories", "colours", "proportions", "body_shape", "pose")
BANDS = 4


def _label(doc, ref, view):
    views = doc["references"][ref].get("views") or {}
    if view is None:
        view = next(iter(views), None) if len(views) == 1 else None
    rec = views.get(view) or {}
    return view, rec.get("label") or "unknown", rec


def plan(doc, home: Path, view: str = "front") -> dict:
    """What the brief asks of a VIEW image: palette, items, item rows, face and style crops."""
    targets = doc.get("targets") or {}
    out = {"palette": {}, "items": {}, "rows": {}, "foot": None, "face": None, "style": None, "others": [],
           "pose": None, "hands": None, "accents": {}, "hair": None}
    hair_roles = []
    for item, p in ((doc.get("merged") or {}).get("palette") or {}).items():
        out["palette"][item] = {"lab": p["lab"], "hex": p["hex"], "from": p.get("from")}
    style_refs = set()
    used = set()
    for r in doc["roles"]:
        if r.get("status") == "rejected":
            continue
        rv, label, rec = _label(doc, r["ref"], r.get("view"))
        t = targets.get(r["id"]) or {}
        vals, files = t.get("values") or {}, t.get("files") or {}
        if r["role"] in FIGURE_ROLES and rec.get("file"):   # band comparison needs whole figures
            used.add((r["ref"], rv))
        if r["role"] in ("outfit", "accessories") and label == view:
            phrases = r.get("item_phrases") or {}
            for it in r.get("items") or []:
                if it in (r.get("ignore") or []):
                    continue
                tv = (vals.get("items") or {}).get(it) or {}
                out["items"][it] = {"phrases": list(phrases.get(it) or [it]), "share": tv.get("share"),
                                    "marked": tv.get("region") == "marked box", "role": r["id"]}
        if r["role"] == "proportions" and label == view and vals.get("item_rows"):
            out["rows"] = vals["item_rows"]
            if (vals.get("landmarks") or {}).get("ankle"):
                out["foot"] = round(1 - vals["landmarks"]["ankle"], 4)
        if r["role"] == "pose" and label == view and vals.get("points") and rec.get("file"):
            with Image.open(home / rec["file"]) as im:
                box = ri.bbox(np.asarray(im.convert("RGBA"))[..., 3] >= 128)
            out["pose"] = arm_offsets(vals["points"], box)
            out["hands"] = str(home / rec["file"])
        if r["role"] == "colours" and label == view and rec.get("file"):
            src = _rgba(home / rec["file"])
            for key, f in files.items():
                if key.startswith("mask:") and key[5:] != "hair":
                    with Image.open(home / f) as im:
                        m = np.asarray(im.convert("L")) >= 128
                    if m.shape == src.shape[:2] and m.any():
                        out["accents"][key[5:]] = accent_bins(src[..., :3], m & (src[..., 3] >= 128))
        if r["role"] == "hair" and files.get("mask") and rec.get("file"):
            hair_roles.append((r["ref"], rv, home / rec["file"], home / files["mask"]))
        if r["role"] == "face" and files.get("face"):
            out["face"] = str(home / files["face"])
        if r["role"] in ("art_style", "render_look"):
            style_refs.add((r["ref"], rv))
            crops = {k.split(":", 1)[1]: str(home / v) for k, v in files.items() if k.startswith("style:")}
            if out["style"] is None:
                out["style"] = {"view": str(home / rec["file"]) if rec.get("file") else None, "crops": crops}
    for ref, rv, view_file, mask_file in hair_roles:   # the style source's hair sets the rendering targets
        if (ref, rv) in style_refs and out["hair"] is None:
            src = _rgba(view_file)
            with Image.open(mask_file) as im:
                m = np.asarray(im.convert("L")) >= 128
            fg = src[..., 3] >= 128
            if m.shape == fg.shape and (m & fg).any():
                out["hair"] = {"ref": f"{ref}/{rv}", **hair_stats(src[..., :3], m & fg, fg)}
    for ref, rv in sorted(used - style_refs):   # every other source: its style must not show
        rec = doc["references"][ref]["views"][rv]
        out["others"].append({"ref": f"{ref}/{rv}", "view": str(home / rec["file"])})
    return out


def phrases(p: dict, extra: dict | None = None) -> dict:
    """SAM 3 phrases per element: the brief's phrases, the item name and any extra phrases."""
    els = {}
    for item in p["palette"]:
        els[item] = list(rs.HAIR_PHRASES) if item == "hair" else (["skin"] if item == "skin" else [item])
    for item, rec in p["items"].items():
        els[item] = list(dict.fromkeys(rec["phrases"] + [item]))
    for item, more in (extra or {}).items():
        els[item] = list(dict.fromkeys(els.get(item, []) + list(more)))
    return els


def sam3_masks(jobs: dict, out: Path, predictor=None) -> dict:
    """{key: (image path, {element: [phrases]})} -> {key: {element: bool mask}} in one `segment` batch."""
    import segment

    return segment.segment_phrase_map(
        jobs,
        lambda key: out / str(key) / "sam3",
        engine="sam3",
        threshold=0.5,  # the detection threshold these checks were calibrated with
        predictor=predictor,
        priority=1,
    )


def _rgba(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def figure_mask(rgba, mask_path=None):
    from checks import figure as fig

    return fig.figure_mask(rgba, mask=mask_path, require_flat=True, fill_holes=False, inner_sheet=True)


def check_figure(fg, points, p, limits) -> dict:
    """Whole figure inside the frame; both ankles seen with a foot below them as tall as the brief's.

    DWPose reported feet (0.7) on a figure cut off at the ankles, so the foot is measured as the
    height from the ankles to the lowest figure pixel against the brief's proportions view."""
    touches = ri.cut_off(fg)
    box = ri.bbox(fg)
    conf = lambda i: float(points[i][2]) if i < len(points) else 0.0
    ankles = [conf(15), conf(16)]
    foot = None
    seen = [points[i][1] for i in (15, 16) if conf(i) >= limits["feet_conf"]]
    if seen and box:
        foot = round((box[3] - float(np.mean(seen))) / max(1, box[3] - box[1]), 4)
    want = p.get("foot")
    feet_ok = bool(len(seen) == 2 and foot is not None and (want is None or foot >= limits["foot_height"] * want))
    return {"pass": bool(not touches and feet_ok), "in_frame": not touches, "touches": touches,
            "feet": {"pass": feet_ok, "ankles": [round(v, 3) for v in ankles], "foot_height": foot, "brief": want}}


def arm_offsets(points, box, conf=0.3) -> dict:
    """Elbow and wrist positions from the hip centre as fractions of the figure height."""
    import refpose

    if not points or box is None:
        return {}
    pt = lambda n: points[refpose.BODY[n]]
    hips = [pt(n) for n in ("l_hip", "r_hip") if pt(n)[2] >= conf]
    if not hips:
        return {}
    cx, cy = np.mean([h[0] for h in hips]), np.mean([h[1] for h in hips])
    hgt = max(1, box[3] - box[1])
    return {n: [round((pt(n)[0] - cx) / hgt, 4), round((pt(n)[1] - cy) / hgt, 4)] for n in ARM if pt(n)[2] >= conf}


def check_pose(fg, points, p, limits) -> dict:
    """Arms where the brief's pose source has them (an A-pose drawn with the arms down fails)."""
    if not p.get("pose"):
        return {"pass": None, "note": "brief has no pose points for this view"}
    have = arm_offsets(points, ri.bbox(fg))
    dist = {n: round(float(np.hypot(have[n][0] - p["pose"][n][0], have[n][1] - p["pose"][n][1])), 4)
            for n in ARM if n in have and n in p["pose"]}
    worst = max(dist.values()) if dist else None
    return {"pass": bool(len(dist) == len(ARM) and worst <= limits["pose_arm"]), "worst": worst,
            "limit": limits["pose_arm"], "joints": dist}


def check_hands(rgb, fg, hand_mask, want, limits) -> dict:
    """Hands as the pose source draws them: SAM 3 "hand" pixels of the figure, their median colour
    within hand_de of the source's (bare skin stays skin, a glove stays a glove) and their area,
    as a share of the figure, at least hand_area of the source's (fused or hidden hands shrink)."""
    if not want:
        return {"pass": None, "note": "brief has no pose source view with hands"}
    m = (hand_mask & fg) if hand_mask is not None else None
    if m is None or m.sum() < 20:
        return {"pass": False, "found": False, "limit": limits["hand_de"]}
    got = item_colour(rgb, m, want["lab"][0])
    de = round(float(ri.delta_e(got[0], want["lab"])), 1)
    area = round(float(m.sum() / max(1, fg.sum()) / want["share"]), 2)
    return {"pass": bool(de <= limits["hand_de"] and area >= limits["hand_area"]), "found": True, "de": de,
            "colour": got[1], "want": want["hex"], "area_ratio": area, "limit": limits["hand_de"]}


def hand_target(rgba, fg, hand_mask) -> dict | None:
    m = (hand_mask & fg) if hand_mask is not None else None
    if m is None or m.sum() < 20:
        return None
    lab, hexa = item_colour(rgba[..., :3], m, 100.0)
    return {"lab": lab, "hex": hexa, "share": float(m.sum() / max(1, fg.sum()))}


def item_colour(rgb, mask, target_l, line_l=18.0):
    """Median Lab of an item's pixels, outlines left out on items lighter than them. The dominant
    k-means cluster flipped between the lit and shadow tones of painted hair (shares 0.3 against
    0.28) when a few other pixels changed, so the median is used."""
    lab = ri.srgb_to_lab(np.asarray(rgb)[mask])
    if target_l > line_l + 12:
        keep = lab[:, 0] >= line_l
        lab = lab[keep] if keep.sum() >= 20 else lab
    if len(lab) == 0:
        return None
    med = np.median(lab, 0)
    return [round(float(v), 1) for v in med], ri.hex_of(ri.lab_to_srgb(med))


def check_colours(rgb, fg, masks, p, limits) -> dict:
    de, missing = {}, []
    for item, t in p["palette"].items():
        m = masks.get(item)
        if m is None or not (m & fg).any():
            if not (p["items"].get(item) or {}).get("marked"):   # marked items: reported by check_items
                missing.append(item)
            continue
        m = m & fg
        if item == "skin" and masks.get("hair") is not None:
            m = m & ~masks["hair"]
        got = item_colour(rgb, m, t["lab"][0])
        if got is None:
            missing.append(item)
            continue
        de[item] = {"de": round(float(ri.delta_e(got[0], t["lab"])), 1), "hex": got[1], "want": t["hex"]}
    bad = sorted(k for k, v in de.items() if v["de"] > limits["colour_de"])
    return {"pass": not bad and not missing, "limit": limits["colour_de"], "over": bad, "missing": missing,
            "de": {k: v["de"] for k, v in de.items()}, "hex": {k: v["hex"] for k, v in de.items()}}


def accent_bins(rgb, mask, chroma=20.0, apart=25.0, min_l=30.0) -> dict:
    """{hue bin (30 degrees): share of the item}: the item's chromatic accents (gold print, coloured
    trims), pixels at least `apart` CIEDE76 from the item's median colour, chroma over `chroma`,
    lighter than outlines."""
    lab = ri.srgb_to_lab(rgb[mask])
    if len(lab) < 50:
        return {}
    med = np.median(lab, 0)
    keep = (np.hypot(lab[:, 1], lab[:, 2]) > chroma) & (np.linalg.norm(lab - med, axis=1) > apart) & (lab[:, 0] > min_l)
    hue = (np.degrees(np.arctan2(lab[keep, 2], lab[keep, 1])) % 360) // 30 * 30
    return {int(b): round(float((hue == b).sum() / len(lab)), 4) for b in np.unique(hue)}


def check_accents(rgb, fg, masks, p, limits) -> dict:
    """Each off-palette accent colour the outfit source shows on an item (share at least accent_min) is there,
    within one hue bin, at accent_ratio of its share. The item's SAM 3 mask is grown by 1.5% of the
    figure height (trims at its edge) and hair, skin and backdrop are taken out."""
    import cv2

    if not p.get("accents"):
        return {"pass": None, "note": "brief has no item masks on the outfit view"}
    box = ri.bbox(fg)
    r = max(2, int(round(0.015 * (box[3] - box[1])))) if box else 2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    others = np.zeros_like(fg)
    for o in ("hair", "skin"):
        if masks.get(o) is not None:
            others |= masks[o]
    # Accents in a palette colour (a trim in the hair colour) are the colours and items checks' job;
    # this gate is for off-palette prints. Their hue bins and the neighbours are left out.
    pal = set()
    for t in p["palette"].values():
        a, b = t["lab"][1], t["lab"][2]
        if np.hypot(a, b) > 20:
            h = int(np.degrees(np.arctan2(b, a)) % 360 // 30 * 30)
            pal |= {h, (h - 30) % 360, (h + 30) % 360}
    missing, seen = {}, {}
    for item, src in p["accents"].items():
        want = {b: v for b, v in src.items() if v >= limits["accent_min"] and b not in pal}
        if not want or masks.get(item) is None or not masks[item].any():
            continue
        m = (cv2.dilate(masks[item].astype(np.uint8), k) > 0) & fg & ~others
        have = accent_bins(rgb, m)
        seen[item] = have
        for b, v in want.items():
            got = sum(have.get((b + d) % 360, 0.0) for d in (-30, 0, 30))
            if got < limits["accent_ratio"] * v:
                missing.setdefault(item, {})[b] = [round(got, 4), v]
    return {"pass": not missing, "missing": missing, "found": seen, "limit": limits["accent_ratio"]}


def hair_stats(rgb, hair, fg) -> dict:
    """Hair rendering at a common figure height: hue spread (IQR, degrees) and tone peak.

    Mottled washes spread the hue (grey and off-hue patches) and smear the tones into a flat
    histogram; painted strand clumps and cel shading keep one hue and a few clear tones."""
    from scipy import ndimage as ndi

    box = ri.bbox(fg)
    scale = HAIR_HEIGHT / max(1, box[3] - box[1])
    h, w = hair.shape
    size = (max(8, round(w * scale)), max(8, round(h * scale)))
    rgb = np.asarray(Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize(size, Image.Resampling.LANCZOS))
    m = np.asarray(Image.fromarray(hair.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)) >= 128
    inner = ndi.binary_erosion(m, iterations=4)
    if inner.sum() < 500:
        return {"hue_iqr": None, "tone_peak": None, "px": int(inner.sum())}
    lab = ri.srgb_to_lab(rgb[inner]).astype(np.float64)
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    h0 = np.degrees(np.arctan2(np.median(lab[:, 2]), np.median(lab[:, 1])))
    dh = (hue - h0 + 180) % 360 - 180
    hist, _ = np.histogram(lab[:, 0], bins=100, range=(0, 100))
    peak = np.convolve(hist, np.ones(9), "same").max() / max(1, hist.sum())
    return {"hue_iqr": round(float(np.subtract(*np.percentile(dh, [75, 25]))), 2),
            "tone_peak": round(float(peak), 3), "px": int(inner.sum())}


def check_hair(rgb, fg, hair, p, limits) -> dict:
    """Hair rendering against the style source's hair: hue spread and tone peak."""
    src = p.get("hair")
    if not src or src.get("hue_iqr") is None:
        return {"pass": None, "note": "brief has no hair mask on the style source"}
    if hair is None or not (hair & fg).any():
        return {"pass": False, "note": "no hair found"}
    got = hair_stats(rgb, hair & fg, fg)
    if got["hue_iqr"] is None:
        return {"pass": False, "note": "too little hair to measure", **got}
    hue_max = round(limits["hair_hue_ratio"] * max(src["hue_iqr"], 4.0), 2)
    tone_min = round(limits["hair_tone_ratio"] * src["tone_peak"], 3)
    fails = [k for k, bad in (("hue", got["hue_iqr"] > hue_max), ("tones", got["tone_peak"] < tone_min)) if bad]
    return {"pass": not fails, "fails": fails, **got, "limit": {"hue_iqr": hue_max, "tone_peak": tone_min},
            "source": {"hue_iqr": src["hue_iqr"], "tone_peak": src["tone_peak"]}}


def check_items(fg, masks, p, limits) -> dict:
    """Each item's mask must cover at least item_share of its share in the brief. Items the brief
    found only by a marked box (SAM 3 missed them on the reference) are reported, not gated."""
    total = max(1, int(fg.sum()))
    present, missing, share, unchecked = [], [], {}, {}
    for item, t in p["items"].items():
        m = masks.get(item)
        s = float((m & fg).sum() / total) if m is not None else 0.0
        share[item] = round(s, 4)
        if t["marked"]:
            unchecked[item] = s > 0
            continue
        (present if s >= (t["share"] or 0) * limits["item_share"] and s > 0 else missing).append(item)
    out = {"pass": not missing, "present": present, "missing": missing, "share": share}
    if unchecked:
        out["marked_in_brief"] = unchecked
    return out


def check_proportions(fg, masks, p, limits) -> dict:
    if not p["rows"]:
        return {"pass": None, "note": "brief has no item rows for this view"}
    box = ri.bbox(fg)
    rows = rs.item_rows({k: masks[k] & fg for k in p["rows"] if k in masks}, box)
    res = rs.edge_ratio_difference(rows, p["rows"])
    n = len(res["edges"])
    ok = bool(n >= limits["min_edges"] and res["median"] is not None and res["median"] <= limits["proportion_ratio"])
    worst = sorted(res["edges"].items(), key=lambda kv: -kv[1])[:3]
    return {"pass": ok, "median": res["median"], "limit": limits["proportion_ratio"], "edges": n,
            "worst": {k: v for k, v in worst}}


def bands(rgba, fg, n=BANDS) -> list:
    """The figure cut into n equal-height bands, background set transparent."""
    box = ri.bbox(fg)
    if box is None:
        return []
    x0, y0, x1, y1 = box
    out = []
    for i in range(n):
        a, b = y0 + (y1 - y0) * i // n, y0 + (y1 - y0) * (i + 1) // n
        sub = rgba[a:b, x0:x1].copy()
        sub[..., 3] = np.where(fg[a:b, x0:x1], 255, 0)
        out.append(sub)
    return out


def _crop(rgba, box):
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    h, w = rgba.shape[:2]
    return rgba[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]


def dinov3(crops):
    import dircheck

    weights = dircheck.find_dinov3_weights()
    if weights is None:
        raise FileNotFoundError("DINOv3 weights missing (models/clip_vision/dino_v3_vit_l.safetensors)")
    emb, _ = dircheck._compute_dinov3_embeddings(crops, weights, device_pref="cpu")
    return np.asarray(emb, dtype=np.float64)


def softness(rgba, fg, n=BANDS, height=1024) -> list:
    """Share of smooth-gradient pixels inside each of n figure bands (render look).

    The figure is scaled to `height`, L* blurred (sigma 1.2), outlines (dark strokes thinner than
    9 px) and colour edges (gradient over 4 L*/px, dilated 2 px) removed, then pixels with a gradient of 0.35-4 L*/px count as
    soft shading. Flat or cel fills score near 0; airbrushed or rendered shading 0.3-0.7."""
    import cv2

    box = ri.bbox(fg)
    if box is None:
        return [None] * n
    x0, y0, x1, y1 = box
    s = height / max(1, y1 - y0)
    size = (max(8, int((x1 - x0) * s)), height)
    sub = cv2.resize(np.ascontiguousarray(rgba[y0:y1, x0:x1, :3]), size,
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    m = cv2.resize(fg[y0:y1, x0:x1].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    L = ri.srgb_to_lab(sub)[..., 0].astype(np.float32)
    lb = cv2.GaussianBlur(L, (0, 0), 1.2)
    g = np.hypot(cv2.Sobel(lb, cv2.CV_32F, 1, 0), cv2.Sobel(lb, cv2.CV_32F, 0, 1)) / 8
    edge = cv2.dilate((g > 4).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    dark = (L < 25).astype(np.uint8)   # outlines: dark and thin; dark fills (boots) stay
    line = dark.astype(bool) & ~cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)).astype(bool)
    inner = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~edge & ~line
    soft = (g > 0.35) & (g <= 4)
    out = []
    for i in range(n):
        a, b = height * i // n, height * (i + 1) // n
        sel = inner[a:b]
        out.append(round(float(soft[a:b][sel].mean()), 3) if sel.sum() > 100 else None)
    return out


def check_style(soft, ref_soft, others, limits) -> dict:
    """Every band's softness within a factor of the style source's, and nearer to it (in log
    ratio) than to any other source the brief uses: a band drawn in another source's look fails."""
    f = limits["style_soft_ratio"]
    ratios, nearer = [], []
    for i, (c, s) in enumerate(zip(soft, ref_soft)):
        if c is None or s is None:
            ratios.append(None)
            nearer.append(None)
            continue
        lr = abs(np.log(max(c, 1e-3) / max(s, 1e-3)))
        ratios.append(round(float(np.exp(lr)), 2))
        other = [abs(np.log(max(c, 1e-3) / max(o[i], 1e-3))) for o in others.values() if o[i] is not None]
        nearer.append(bool(not other or lr < min(other)))
    known = [r for r in ratios if r is not None]
    ok = bool(known and max(known) <= f and all(n is not False for n in nearer))
    return {"pass": ok, "soft": soft, "source": ref_soft, "ratio": ratios, "limit": f,
            "nearer_source": nearer, "others": others}


def ref_crops(p) -> dict:
    """The brief's comparison crops: the face role's crop and the bands of every source view."""
    crops = {}
    if p["face"]:
        crops["ref_face"] = _rgba(p["face"])
    style = p["style"] or {}
    sources = ([("style", style["view"])] if style.get("view") else []) + [(o["ref"], o["view"]) for o in p["others"]]
    for name, path in sources:
        a = _rgba(path)
        for i, b in enumerate(bands(a, a[..., 3] >= 128)):
            crops[f"{name}|band{i}"] = b
    return crops


def image_crops(rgba, fg, points) -> dict:
    crops = {f"band{i}": b for i, b in enumerate(bands(rgba, fg))}
    fb = rs.face_box(points)
    if fb:
        crops["face"] = _crop(rgba, fb)
    return crops


def check_looks(emb: dict, key: str, p) -> tuple[dict, list]:
    """DINOv3 similarity of the face crop to the face role's crop and of each band to the style
    source's band. Reported only: on the calibration set another artist's face scored 0.93 and the
    same artist's 0.51, and band similarity passed a half cel-flattened copy (0.88)."""
    def sim(a, b):
        return round(float(emb[a] @ emb[b]), 4) if a in emb and b in emb else None

    face = {"pass": None, "sim": sim(f"{key}|face", "ref_face"), "gating": False}
    if f"{key}|face" not in emb:
        face["note"] = "no face found by pose"
    return face, [sim(f"{key}|band{i}", f"style|band{i}") for i in range(BANDS)]


def check(folder, images, *, out=None, view="front", masks_from=None, mask_paths=None, limits=None,
          extra_phrases=None, predictor=None, pose_fn=None, embed_fn=None, mask_fn=None,
          blocking=()) -> dict:
    """Grade each image against the brief. Returns {"ok", "results": [per image]}.

    blocking: ADVISORY gates that also block (or "all"); the others only report.

    masks_from: precomputed {key: {element: mask}} (tests). mask_paths: figure masks per image.
    embed_fn: crops -> unit vectors (default DINOv3 on the CPU); False skips the similarities."""
    doc = refbrief.load(folder)
    home = refbrief.brief_path(folder).parent
    lim = {**LIMITS, **(limits or {})}
    blocks = blocking_gates(blocking)
    # A blocking gate must also be measurable for a pass.
    required = [n for n in ("figure", "colours", "items", "proportions", "style") if n in blocks]
    p = plan(doc, home, view)
    from owned_paths import report_folder
    out = Path(out) if out else home / "checks"
    finish = report_folder(out, "brief-check", [*images, *(mask_paths or {}).values(), refbrief.brief_path(folder)])
    keys = {f"img{k}": Path(img) for k, img in enumerate(images)}
    els = phrases(p, extra_phrases)
    jobs = {k: (path, {**els, HANDS: ["hand"]} if p["hands"] else els) for k, path in keys.items()}
    if p["hands"]:
        jobs["hands_source"] = (Path(p["hands"]), {HANDS: ["hand"]})
    if masks_from is None:
        masks_from = (mask_fn or (lambda jobs: sam3_masks(jobs, out, predictor)))(jobs)
    want = None
    if p["hands"] and "hands_source" in masks_from:
        src = _rgba(p["hands"])
        want = hand_target(src, src[..., 3] >= 128, masks_from["hands_source"].get(HANDS))
    sources = {}
    if (p["style"] or {}).get("view"):
        a = _rgba(p["style"]["view"])
        ref_soft = softness(a, a[..., 3] >= 128)
        for o in p["others"]:
            b = _rgba(o["view"])
            sources[o["ref"]] = softness(b, b[..., 3] >= 128)
    results, crops = [], ref_crops(p)
    for k, path in keys.items():
        rgba = _rgba(path)
        fg = figure_mask(rgba, (mask_paths or {}).get(str(path)))
        m = masks_from.get(k, {})
        points = rs.pose_on_view(rgba, fg, pose_fn)["points"]
        crops.update({f"{k}|{n}": c for n, c in image_crops(rgba, fg, points).items()})
        r = {"image": str(path), "figure": check_figure(fg, points, p, lim),
             "colours": check_colours(rgba[..., :3], fg, m, p, lim),
             "items": check_items(fg, m, p, lim), "proportions": check_proportions(fg, m, p, lim),
             "accents": check_accents(rgba[..., :3], fg, m, p, lim),
             "hair": check_hair(rgba[..., :3], fg, m.get("hair"), p, lim),
             "pose": check_pose(fg, points, p, lim), "hands": check_hands(rgba[..., :3], fg, m.get(HANDS), want, lim) if p["hands"]
             else {"pass": None, "note": "brief has no pose source view"}}
        r["style"] = (check_style(softness(rgba, fg), ref_soft, sources, lim) if (p["style"] or {}).get("view")
                      else {"pass": None, "note": "brief has no style source view"})
        results.append(r)
    emb, note = None, "similarity skipped"
    if embed_fn is not False:
        try:
            names = [n for n, c in crops.items() if c is not None and c.size]
            emb = dict(zip(names, (embed_fn or dinov3)([crops[n] for n in names])))
        except FileNotFoundError as exc:
            note = str(exc)
    for k, r in zip(keys, results):
        if emb is None:
            r["face"] = {"pass": None, "note": note}
        else:
            r["face"], r["style"]["dino_bands"] = check_looks(emb, k, p)
        failed = [name for name in GATES if r[name].get("pass") is False]
        r["fails"] = [name for name in failed if name in blocks]
        r["advisory_fails"] = [name for name in failed if name not in blocks]
        r["pass"] = not r["fails"] and all(r[n].get("pass") is not None for n in required)
    doc_out = {"ok": True, "brief": str(refbrief.brief_path(folder)), "view": view, "limits": lim,
               "blocking": sorted(blocks), "advisory": sorted(set(GATES) - blocks),
               "phrases": els, "results": results}
    (out / "check.json").write_text(json.dumps(doc_out, indent=1, default=_plain) + "\n")
    finish()
    return doc_out


def blocking_gates(blocking=()) -> set:
    """Gates whose failure fails the image: the established ones plus any named ADVISORY gates."""
    names = [blocking] if isinstance(blocking, str) else list(blocking or ())
    names = [n.strip() for item in names for n in str(item).split(",") if n.strip()]
    if "all" in names:
        return set(GATES)
    unknown = set(names) - set(ADVISORY)
    if unknown:
        raise ValueError(f"Unknown advisory gate {', '.join(sorted(unknown))}; choose from {', '.join(ADVISORY)} or all")
    return (set(GATES) - set(ADVISORY)) | set(names)


def _plain(o):
    return o.item() if hasattr(o, "item") else str(o)


def dispatch(args) -> dict:
    extra = {}
    for item in args.phrase:
        name, _, phrase = item.partition("=")
        if not phrase:
            raise ValueError("--phrase takes ITEM=PHRASE")
        extra.setdefault(name, []).append(phrase)
    if args.brief_action == "recolour":
        return fix_colours(args.dir, args.image, args.out, mask_path=args.mask, extra_phrases=extra)
    masks = dict(m.split("=", 1) for m in args.mask)
    masks = {str(Path(k)): v for k, v in masks.items()}
    limits = {}
    for item in args.limit:
        name, _, value = item.partition("=")
        if name not in LIMITS:
            raise ValueError(f"Unknown limit {name}; limits are {', '.join(LIMITS)}")
        limits[name] = float(value)
    return check(args.dir, args.images, out=args.out, view=args.view, mask_paths=masks, limits=limits,
                 extra_phrases=extra, blocking=args.blocking)


def recolour(rgba, fg, masks, p, limits, items=None, line_l=18.0, feather=2):
    """Local fix: move each palette item whose median colour misses the brief (CIEDE2000 over the
    limit) onto the brief's colour by one Lab shift inside its mask, so its shading is kept.

    Each pixel belongs to the smallest item mask that holds it (a necktie over a shirt). On items
    lighter than outlines, dark outline pixels (L* under line_l) stay as they are; dark items
    move whole. Painting is the edit step's CPU `recolor` with `shift` entries, so a job replays it.
    Returns (rgba, {item: record}, [(recolor entry, 8-bit weight mask)])."""
    import cv2
    from PIL import Image

    import recolour as rc

    rgb = rgba[..., :3]
    lab = ri.srgb_to_lab(rgb).astype(np.float32)
    names = [n for n in p["palette"] if n in masks and (masks[n] & fg).any() and (items is None or n in items)]
    order = sorted(names, key=lambda n: -int((masks[n] & fg).sum()))
    owner = np.full(fg.shape, -1, np.int32)
    for i, n in enumerate(order):   # smaller masks later: they own their pixels
        owner[masks[n] & fg] = i
    if "skin" in masks and "skin" not in names:
        owner[masks["skin"] & ~(masks.get("hair", np.zeros_like(fg)))] = -1
    done, layers = {}, []
    for i, n in enumerate(order):
        target = p["palette"][n]["lab"]
        got = item_colour(rgb, masks[n] & fg, target[0], line_l)   # as check_colours measures it
        if got is None:
            continue
        de = float(ri.delta_e(got[0], target))
        if de <= limits["colour_de"]:
            continue
        d = [round(float(t - g), 2) for t, g in zip(target, got[0])]
        w = (owner == i).astype(np.float32)
        if feather:
            w = cv2.GaussianBlur(w, (0, 0), feather) * fg
        if target[0] > line_l + 12:   # outlines only stand out on lighter items
            w *= np.clip((lab[..., 0] - line_l) / 12.0, 0, 1)
        weight = np.rint(np.clip(w, 0, 1) * 255).astype(np.uint8)
        if not weight.any():
            continue
        layers.append(({"name": n, "mask": f"{_slug(n)}.png", "shift": d}, weight))
        done[n] = {"from": got[1], "to": p["palette"][n]["hex"], "de_before": round(de, 1), "shift_lab": d}
    if not layers:
        return rgba.copy(), done, layers
    source = Image.fromarray(rgba if rgba.shape[-1] == 4 else np.dstack([rgba, np.full(fg.shape, 255, np.uint8)]))
    delta = rc.paint_layers(source, [(e, Image.fromarray(m)) for e, m in layers])
    out = Image.composite(delta, source, delta.getchannel("A"))   # as pixel_edits.finish
    out.putalpha(source.getchannel("A"))
    return np.asarray(out)[..., :rgba.shape[-1]].copy(), done, layers


def _slug(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_") or "item"


def fix_colours(folder, image, out_path, *, mask_path=None, extra_phrases=None, limits=None, predictor=None,
                masks_from=None) -> dict:
    """`./art brief recolour`: segment the image, recolour the items that miss the palette, save."""
    doc = refbrief.load(folder)
    home = refbrief.brief_path(folder).parent
    lim = {**LIMITS, **(limits or {})}
    p = plan(doc, home)
    from owned_paths import empty_folder, new_text, unlinked, unused
    out_path = Path(out_path)
    report = out_path.with_suffix(".json")
    mask_dir = out_path.parent / (out_path.stem + "-recolor")
    for path in (out_path, report, mask_dir):
        unlinked(path)
    if report == out_path or out_path.resolve() == Path(image).resolve():
        raise ValueError("Choose a new recolour picture path")
    if masks_from is None:
        unused(out_path, report, mask_dir, out_path.parent / (out_path.stem + "-masks"))
    rgba = _rgba(image)
    fg = figure_mask(rgba, mask_path)
    if masks_from is None:
        els = {k: v for k, v in phrases(p, extra_phrases).items() if k in p["palette"]}
        masks_from = sam3_masks({"img": (Path(image), els)}, out_path.parent / (out_path.stem + "-masks"), predictor)
    fixed, done, layers = recolour(rgba, fg, masks_from.get("img", {}), p, lim)
    step = {"kind": "edit", "input": str(image),
            "recolor": [{**e, "mask": str(mask_dir / e["mask"])} for e, _ in layers]} if layers else None
    rec = {"ok": True, "image": str(image), "out": str(out_path), "fix": "recolour", "items": done,
           "limit": lim["colour_de"], "step": step}
    targets = [mask_dir / entry["mask"] for entry, weight in layers]
    # An identical, already completed result is a read-only success.
    if (report.is_file() and json.loads(report.read_text()) == rec and out_path.is_file()
            and np.array_equal(_rgba(out_path), fixed)
            and all(path.is_file() and np.array_equal(np.asarray(Image.open(path)), weight)
                    for path, (_, weight) in zip(targets, layers))):
        return rec
    unused(out_path, report, *targets)
    empty_folder(mask_dir)
    Image.fromarray(fixed).save(out_path)
    for path, (_, weight) in zip(targets, layers):
        Image.fromarray(weight).save(path)
    new_text(report, json.dumps(rec, indent=1) + "\n")
    return rec

"""Turn-angle class of a full-body view, measured on the final pixels.

A view straight from the front or the back shows the upper body mirror-symmetric about the
figure's own axis; a three-quarter or side view does not, because one shoulder and arm turn
towards the camera and the other away behind the torso. The measure is the best mirror IoU of
the exposed-skin mask (warm hue, moderate chroma in Lab) in the upper-body band (rows 0.16-0.38
of the figure height from its top), over vertical axes near the band's centre.

An outline-pinned back three-quarter that is really drawn as a back view (both arms beside the
torso, the spine centred, no cheek) keeps the high symmetry of a back view inside its
three-quarter outline, so it fails here although its silhouette is a three-quarter one. Only
interior skin counts: the silhouette itself is not used.

Limits (``LIMITS``): views whose yaw is within 22.5 degrees of 0 or 180 need ``torso_sym`` of at
least ``frontal_min``; three-quarter views (more than 22.5 degrees from 0, 90, 180 and 270) need at
most ``oblique_max``. Side views are not judged by symmetry.
Characters that show no skin in the band are not measurable (``torso_sym`` None).

Symmetry cannot tell a side view from a back three-quarter (both are asymmetric). With ``--face``
the mean DWPose confidence of the 68 face landmarks on a head crop (``face``) separates them:
views facing away (yaw 112.5-247.5) need at most ``face_max_away``, views from the side round
to the front (yaw 270-90) at least ``face_min_toward``. Between those ranges it is not judged.

Neither measure separates a straight back from a back three-quarter when hair covers the back:
nine side-to-135 turns that blind reviewers read as 170-180 scored 0.31-0.48 and passed. With
accepted neighbour views (``--anchor YAW=PATH``: the accepted back and the profile on the same
side) ``neighbour_lean`` compares DINOv3 figure and head embeddings: a back three-quarter should
sit between its neighbours, a straight back leans toward the back. ``lean`` is the similarity to
the back minus that to the profile, over one minus the neighbours' own similarity, averaged over
figure and head crops (0 = midway, 1 = like the back). Calibrated on 62 blind-reviewed ball-gown
views (yaw read by reviewers): reads 135-145 and 215-225 gave -0.10 to +0.08; straight backs read
170-195 gave +0.15 to +0.49; views read 250-255 gave -0.43 to -0.46. Limits ``LEAN``. Front
three-quarters are reported but not judged (accepted 315s read 320-325 leaned +0.13 to +0.34).

python eval/artpipe/refset/turnangle.py VIEW.png:YAW [VIEW_MASK.png] [...] [--face]
    [--anchor 180=BACK.png --anchor 90=SIDE.png ...] [--json OUT]

The one implementation (eval/artpipe/refset/turnangle.py re-exports it). Top-level imports stay
stdlib-only so CLI startup and ./art check need no numeric packages.
"""

from __future__ import annotations

import argparse
import json
import sys

# Provisional: set on 91 blind-reviewed views of one ball-gown design with bare shoulders (2026-12-17).
# torso_sym needs bare upper-body skin; covered torsos are unmeasured (min_skin_share).
LIMITS = {
    "frontal_min": 0.55,
    "oblique_max": 0.50,
    "min_skin_share": 0.001,
    "face_max_away": 0.6,
    "face_min_toward": 0.6,
}
BAND = (0.16, 0.38)
LEAN = {"toward_back_max": 0.12, "toward_side_min": -0.40}


def _dwpose():
    import refpose

    return refpose.DWPose()


def rgb2lab(rgb):
    from checks import colour

    return colour.srgb_to_lab(rgb, scale="byte")


def foreground(rgb, mask=None):
    from checks import figure as fig

    return fig.figure_mask(rgb, mask=mask, fill_holes=True)


def skin_mask(rgb, fg):
    import numpy as np

    from checks.colour import by_colour

    def skin(band):
        lab = rgb2lab(band)
        chroma = np.hypot(lab[..., 1], lab[..., 2])
        return (
            (lab[..., 0] > 45)
            & (lab[..., 1] > 3)
            & (lab[..., 2] > 3)
            & (chroma > 8)
            & (chroma < 40)
            & (lab[..., 2] < 2.2 * lab[..., 1] + 12)
        )

    return fg & by_colour(skin, rgb)


def mirror_iou(m, x0: float, x1: float) -> tuple[float, float]:
    """Best IoU of m against its mirror image over axes x0..x1 (half-pixel steps)."""
    import numpy as np

    w = m.shape[1]
    axes = np.arange(int(2 * x0), int(2 * x1) + 1)
    rows = m[m.any(axis=1)]
    area = int(np.count_nonzero(rows))
    # Pixels x and x2 - x mirror each other, so each row convolved with itself counts the overlap at every axis x2.
    size = 1 << (2 * w).bit_length()
    spectrum = np.zeros(size // 2 + 1, complex)
    for y in range(0, len(rows), 64):
        spectrum += (np.fft.rfft(rows[y : y + 64], size) ** 2).sum(axis=0)
    counts = np.rint(np.fft.irfft(spectrum, size)).astype(np.int64)
    inter = np.where((axes >= 0) & (axes < size), counts[np.clip(axes, 0, size - 1)], 0)
    iou = inter / np.maximum(1, 2 * area - inter)
    if not iou.size or iou.max() <= 0:
        return 0.0, (x0 + x1) / 2
    best = int(iou.argmax())
    return float(iou[best]), int(axes[best]) / 2


def face_confidence(rgb, fg, detector=None) -> float:
    """Mean DWPose confidence of the 68 face landmarks on a crop around the detected nose."""
    import numpy as np

    if detector is None:
        detector = _dwpose()
    ys, xs = np.nonzero(fg)
    if len(xs) == 0:
        return 0.0
    box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
    rgb = np.ascontiguousarray(rgb)
    pts, _ = detector.keypoints(rgb, box)
    hx, hy = pts[0]
    s = (box[3] - box[1]) * 0.12
    _, hc = detector.keypoints(rgb, np.array([hx - s, hy - s, hx + s, hy + s * 0.8], np.float32))
    return float(np.mean(hc[23:91]))


def judge_face(yaw: float, face: float) -> dict:
    y = yaw % 360
    if 112.5 <= y <= 247.5:
        ok = face <= LIMITS["face_max_away"]
        return {
            "face": round(face, 3),
            "face_ok": ok,
            "face_why": None if ok else f"face landmarks found ({face:.2f}): drawn nearer a side view than yaw {yaw:g}",
        }
    if y <= 90 or y >= 270:
        ok = face >= LIMITS["face_min_toward"]
        return {
            "face": round(face, 3),
            "face_ok": ok,
            "face_why": None if ok else f"face not found ({face:.2f}): turned further away than yaw {yaw:g}",
        }
    return {"face": round(face, 3), "face_ok": None}


def measure(rgb, yaw: float, mask=None, face_detector=None, face=False) -> dict:
    fg = foreground(rgb, mask)
    out = symmetry(rgb, fg, yaw)
    if face:
        out |= judge_face(yaw, face_confidence(rgb, fg, face_detector))
        if out.get("face_ok") is False:
            out["ok"] = False
            out["why"] = "; ".join(w for w in (out.get("why"), out["face_why"]) if w)
    return out


def symmetry(rgb, fg, yaw: float) -> dict:
    import numpy as np

    ys = np.nonzero(fg.any(1))[0]
    if len(ys) == 0:
        return {"yaw": yaw, "skin_px": 0, "ok": None, "why": "empty foreground"}
    top, bot = int(ys.min()), int(ys.max())
    h = max(1, bot - top)
    skin = skin_mask(rgb, fg)
    band = np.zeros_like(skin)
    band[top + int(BAND[0] * h) : top + int(BAND[1] * h)] = True
    m = skin & band
    out = {"yaw": yaw, "skin_px": int(m.sum())}
    is_side = min(abs((yaw % 360) - a) for a in (90, 270)) < 22.5
    if m.sum() < LIMITS["min_skin_share"] * h * h:
        if is_side:
            return out | {"class": "side", "ok": None}
        return out | {"ok": None, "why": "too little skin in the upper-body band to measure"}
    xc = float(np.median(np.nonzero(m)[1]))
    span = 0.12 * h
    sym, axis = mirror_iou(m, xc - span, xc + span)
    out |= {"torso_sym": round(sym, 3), "axis_x": axis}
    d = min(abs((yaw % 360) - a) for a in (0, 180, 360))
    if d <= 22.5:
        out |= {"class": "frontal", "limit": LIMITS["frontal_min"], "ok": sym >= LIMITS["frontal_min"]}
        if not out["ok"]:
            out["why"] = f"upper body asymmetric ({sym:.2f}): turned away from a straight front or back"
    elif min(abs((yaw % 360) - a) for a in (90, 270)) < 22.5:
        out |= {"class": "side", "ok": None}
    else:
        out |= {"class": "oblique", "limit": LIMITS["oblique_max"], "ok": sym <= LIMITS["oblique_max"]}
        if not out["ok"]:
            out["why"] = f"upper body mirror-symmetric ({sym:.2f}): drawn nearer a straight front or back than yaw {yaw:g}"
    return out


def neighbour_lean(cand, anchors: dict, yaw: float, limits: dict | None = None) -> dict | None:
    """Where a back three-quarter sits between its accepted neighbours."""
    import numpy as np

    y = yaw % 360
    if not (90 < y < 270) or y == 180:
        return None
    side = 90 if y < 180 else 270
    if 180 not in anchors or side not in anchors:
        return None
    parts = []
    for k in range(2):
        b, s_ = np.asarray(anchors[180][k], float), np.asarray(anchors[side][k], float)
        c = np.asarray(cand[k], float)
        span = max(1e-6, 1.0 - float(b @ s_))
        parts.append((float(c @ b) - float(c @ s_)) / span)
    lean = float(np.mean(parts))
    lim = {**LEAN, **(limits or {})}
    lo, hi = lim["toward_side_min"], lim["toward_back_max"]
    ok = lo <= lean <= hi
    why = None if ok else (
        f"leans toward the straight back ({lean:.2f} > {hi}): drawn nearer 180 than yaw {yaw:g}"
        if lean > hi
        else f"leans toward the profile ({lean:.2f} < {lo}): drawn nearer {side} than yaw {yaw:g}"
    )
    return {
        "lean": round(lean, 3),
        "figure": round(parts[0], 3),
        "head": round(parts[1], 3),
        "neighbours": [side, 180],
        "limit": [lo, hi],
        "ok": ok,
        "why": why,
    }


def _crops(path):
    import numpy as np
    from PIL import Image
    import design_views

    rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)
    cleaned, mask, _ = design_views.extract_foreground(rgba)
    figure = design_views._subject_crop_rgba(cleaned, mask)
    head = design_views._head_crop_rgba(cleaned, mask)
    return figure, head


def embed_views(paths, device: str = "cpu") -> list:
    """(figure, head) DINOv3 embeddings for each image path, one model load."""
    import numpy as np
    import dircheck

    weights = dircheck.find_dinov3_weights()
    if weights is None:
        raise FileNotFoundError("DINOv3 weights not found (models/clip_vision/dino_v3_vit_l.safetensors)")
    crops = [_crops(p) for p in paths]
    emb, _ = dircheck._compute_dinov3_embeddings([c[0] for c in crops] + [c[1] for c in crops], weights, device_pref=device)
    emb = np.asarray(emb, dtype=np.float64)
    n = len(crops)
    return [(emb[i], emb[n + i]) for i in range(n)]


def main(argv=None):
    from startup_env import disable_reporting
    disable_reporting()

    import numpy as np
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("views", nargs="+", help="VIEW.png:YAW, each optionally followed by its mask PNG")
    ap.add_argument("--face", action="store_true", help="also judge face-landmark visibility (DWPose)")
    ap.add_argument("--anchor", action="append", default=[], help="YAW=PATH of an accepted neighbour view")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    det = _dwpose() if a.face else None
    res, i = {}, 0
    while i < len(a.views):
        spec = a.views[i]
        mask = None
        if i + 1 < len(a.views) and ":" not in a.views[i + 1].rsplit("/", 1)[-1]:
            mask = np.asarray(Image.open(a.views[i + 1]).convert("L"))
            i += 1
        path, yaw = spec.rsplit(":", 1)
        rgb = np.asarray(Image.open(path).convert("RGB"))
        res[path] = measure(rgb, float(yaw), mask, det, a.face)
        res[path]["_yaw"] = float(yaw)
        i += 1
    if a.anchor:
        anchors = dict(x.split("=", 1) for x in a.anchor)
        views = list(res)
        emb = embed_views(views + list(anchors.values()))
        anc = {float(y) % 360: emb[len(views) + k] for k, y in enumerate(anchors)}
        for k, path in enumerate(views):
            lean = neighbour_lean(emb[k], anc, res[path]["_yaw"])
            if lean is not None:
                res[path]["lean"] = lean
                if not lean["ok"]:
                    res[path]["ok"] = False
                    res[path]["why"] = "; ".join(w for w in (res[path].get("why"), lean["why"]) if w)
    for r in res.values():
        r.pop("_yaw", None)
    print(json.dumps(res, indent=1))
    if a.json:
        open(a.json, "w").write(json.dumps(res, indent=1) + "\n")
    return 0 if all(r.get("ok") is not False for r in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

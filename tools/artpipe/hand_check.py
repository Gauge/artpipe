"""Measured final-pixel hand anatomy check with dual commercially licensed CPU detectors.

Primary detector: MediaPipe Hands Task API (Apache-2.0, CPU) with 25% border padding,
horizontal mirror-flip stability cross-check, and high-resolution fingertip separation.
Second detector: Unsliced medial-axis skeleton digit & interior ghost-sliver detector
(scikit-image / SciPy / OpenCV, BSD-3-Clause / Apache-2.0, CPU) directly on the final pixels.

Top-level imports stay strictly within the Python standard library so planning and CLI
startup never load heavy numeric dependencies.
"""

import argparse
import json
import math
import os
from pathlib import Path

FINGER_CHAINS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "little": (17, 18, 19, 20),
}
FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
TARGET_RATIOS = {"thumb": 0.90, "index": 0.90, "ring": 0.92, "little": 0.72}

# Default hand-anatomy thresholds (calibrated against blind-reviewed close-up and full-body cases, 2026-12-17).
DEFAULTS = {
    "finger_count": 5,
    "min_confidence": 0.55,
    "min_joints_on_hand": 19,
    "min_tips_on_hand": 5,
    "min_finger_sep": 0.145,
    "min_thumb_sep": 0.22,
    "min_ratios": {"thumb": 0.55, "index": 0.65, "ring": 0.68, "little": 0.52},
    "mid_over_palm": (0.65, 1.38),
    "max_flip_error": 0.24,
    "max_outline": 0.10,          # advisory unless outline_blocks=True (outline-free painted styles)
    "outline_blocks": False,      # a drawn hand outline suits cel styles: reported unless this is set
    "outline_ignore_hue": None,   # (lo, hi) degrees of saturated pixels (dark hair behind a hand) to leave out
    "ghost_area_frac": 0.003,
    "min_ghost_px": 16,
    "max_wrist_kink": None,
    "min_hand_span_px": 60.0,
    "min_palm_px": 18.0,
    "isolated_border_spread_max": 0.08,
    "min_knuckle_width_ratio": 0.44,
    "allow_cannot_judge": True,
}

_MP_SINGLETON = None


def model_dirs():
    """Search order for mediapipe/hand_landmarker.task (Apache-2.0)."""
    import paths

    extra = [Path(p) for p in os.environ.get("ARTPIPE_EXTRA_MODELS", "").split(os.pathsep) if p]
    candidates = [
        *extra,
        paths.runtime_home / "models",
        paths.code_root / "models",
    ]
    out = []
    seen = set()
    for d in candidates:
        if d:
            p = Path(d)
            if p not in seen:
                seen.add(p)
                out.append(p)
    return out


def find_hand_landmarker_model():
    rel = Path("mediapipe") / "hand_landmarker.task"
    for d in model_dirs():
        if (d / rel).is_file():
            return d / rel
    raise FileNotFoundError(
        f"{rel} not found under {[str(d) for d in model_dirs()]}. ./art install --component hand_landmarker fetches it"
    )


def border_bg(rgb):
    import numpy as np

    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0).astype(float)
    return np.median(edge, axis=0)


def border_spread(rgb):
    """95th-percentile Oklab spread around the crop border (<= 0.08 indicates a flat isolated backdrop)."""
    import numpy as np

    b = np.concatenate(
        [rgb[:3].reshape(-1, 3), rgb[-3:].reshape(-1, 3), rgb[:, :3].reshape(-1, 3), rgb[:, -3:].reshape(-1, 3)],
        axis=0,
    ).astype(np.float32) / 255.0
    lin = np.where(b > 0.04045, ((b + 0.055) / 1.055) ** 2.4, b / 12.92)
    l_ = np.cbrt(0.4122214708 * lin[:, 0] + 0.5363325363 * lin[:, 1] + 0.0514459929 * lin[:, 2])
    m_ = np.cbrt(0.2119034982 * lin[:, 0] + 0.6806995451 * lin[:, 1] + 0.1073969566 * lin[:, 2])
    s_ = np.cbrt(0.0883024619 * lin[:, 0] + 0.2817188376 * lin[:, 1] + 0.6299787005 * lin[:, 2])
    ok = np.column_stack([
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ])
    return float(np.percentile(np.linalg.norm(ok - np.median(ok, axis=0), axis=1), 95))


def skin_mask(rgb):
    """Warm skin hue gate across pale anime to deep skin tones, excluding cool hair and dark outlines."""
    import numpy as np

    a = rgb.astype(float) / 255.0
    mx, mn = a.max(2), a.min(2)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    return (r >= g) & (g >= b - 0.03) & (r - b > 0.025) & (sat > 0.022) & (sat < 0.62) & (mx > 0.35)


def seeded_hand_component(rgb, pts):
    """Keypoint-seeded Lab skin segmentation + dark lineart crease splitting for illustrated crops.

    Isolates the hand from dark sleeves/gloves and non-flat crop borders (hair, skirt, background)
    without relying on border_bg. Returns (comp_dict_or_None, gloved_bool).
    """
    import cv2
    import numpy as np
    from scipy import ndimage as ndi

    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lum = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    samples = []
    for k in range(21):
        x = int(np.clip(round(float(pts[k, 0])), 0, w - 1))
        y = int(np.clip(round(float(pts[k, 1])), 0, h - 1))
        patch = lab[max(0, y - 1) : min(h, y + 2), max(0, x - 1) : min(w, x + 2)].reshape(-1, 3)
        samples.append(np.median(patch, axis=0))
    samples = np.asarray(samples, np.float32)
    palm_l = float(np.median(samples[[0, 1, 5, 9, 13, 17], 0]))
    tip_l = float(np.median(samples[[4, 8, 12, 16, 20], 0]))
    gloved = ((tip_l - palm_l) > 25.0 and palm_l < 110.0) or (tip_l < 85.0 and palm_l < 85.0)

    bright = samples[samples[:, 0] >= np.percentile(samples[:, 0], 45)]
    skin_med = np.median(bright, axis=0)
    d_skin = np.linalg.norm(lab - skin_med, axis=2)

    plen = max(8.0, float(np.linalg.norm(pts[9] - pts[0])))
    hull_m = np.zeros((h, w), dtype=np.uint8)
    hull_pts = np.clip(np.round(pts).astype(np.int32), [0, 0], [w - 1, h - 1])
    cv2.fillConvexPoly(hull_m, cv2.convexHull(hull_pts), 255)
    rad = max(5, int(round(plen * 0.65)))
    roi = cv2.dilate(hull_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad, rad))) > 0

    sk = roi & (d_skin <= 26.0)
    blur_lum = cv2.GaussianBlur(lum, (0, 0), sigmaX=1.8)
    dark_crease = (blur_lum - lum) > 9.0
    sk_clean = sk & ~dark_crease

    lab_sk, n_sk = ndi.label(sk_clean)
    if n_sk == 0:
        return None, gloved
    keep_labels = set()
    for k in range(21):
        x = int(np.clip(round(float(pts[k, 0])), 0, w - 1))
        y = int(np.clip(round(float(pts[k, 1])), 0, h - 1))
        sub = lab_sk[max(0, y - 2) : min(h, y + 3), max(0, x - 2) : min(w, x + 3)]
        for v in np.unique(sub):
            if v > 0:
                keep_labels.add(int(v))
    if not keep_labels:
        return None, gloved
    hand_sk = ndi.binary_fill_holes(np.isin(lab_sk, list(keep_labels)))
    dist = ndi.distance_transform_edt(hand_sk)
    inner = np.ones_like(hand_sk)
    py, px_c = np.unravel_index(int(np.argmax(dist)), dist.shape)
    palm_r = max(2.0, float(dist[py, px_c]))
    bg = border_bg(rgb)
    dev = np.abs(rgb.astype(float) - bg).max(axis=2)
    return {
        "mask": hand_sk,
        "dist": dist,
        "inner": inner,
        "bg": bg,
        "dev": dev,
        "palm_xy": (float(px_c), float(py)),
        "palm_r": palm_r,
    }, gloved


def hand_component(rgb):
    """Extract the primary hand foreground mask, distance map, palm centre and radius."""
    import numpy as np
    from scipy import ndimage as ndi

    if hasattr(rgb, "convert"):
        rgb = np.asarray(rgb.convert("RGB"))
    else:
        rgb = np.asarray(rgb)[..., :3]
    h, w = rgb.shape[:2]
    bg = border_bg(rgb)
    dev = np.abs(rgb.astype(float) - bg).max(axis=2)
    sk_raw = skin_mask(rgb) & (dev > 10)
    if int(sk_raw.sum()) < 64:
        # Fallback for non-warm synthetic/clay silhouettes on a plain backdrop.
        sk_raw = dev > 14

    lab_sk, n_sk = ndi.label(sk_raw)
    if n_sk == 0:
        return None

    cy, cx = h * 0.5, w * 0.5
    scale_norm = max(h, w) / 160.0

    def comp_score(li):
        ys, xs = np.nonzero(lab_sk == li)
        return int(len(xs)) - 4.0 * math.hypot(float(xs.mean()) - cx, float(ys.mean()) - cy) * scale_norm

    best_l = max(range(1, n_sk + 1), key=comp_score)
    hand_sk = ndi.binary_fill_holes(lab_sk == best_l)
    dist = ndi.distance_transform_edt(hand_sk)
    inner = np.zeros_like(hand_sk)
    bp = max(2, int(round(0.08 * min(h, w))))
    if h > 2 * bp and w > 2 * bp:
        inner[bp:h - bp, bp:w - bp] = True
    else:
        inner[:] = True
    masked = dist * inner
    py, px_c = np.unravel_index(int(np.argmax(masked if masked.max() > 0 else dist)), dist.shape)
    palm_r = max(1.0, float(dist[py, px_c]))
    return {
        "mask": hand_sk,
        "dist": dist,
        "inner": inner,
        "bg": bg,
        "dev": dev,
        "palm_xy": (float(px_c), float(py)),
        "palm_r": palm_r,
    }


class MediaPipeDetector:
    """CPU MediaPipe Hands detector (Apache-2.0) with border padding and mirror-flip pass."""

    def __init__(self, model_path=None, min_confidence=0.2):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        asset = Path(model_path) if model_path else find_hand_landmarker_model()
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(asset)),
                num_hands=2,
                min_hand_detection_confidence=min_confidence,
                min_hand_presence_confidence=min_confidence,
            )
        )

    def detect_padded(self, rgb, pad_frac=0.25, size_px=512):
        import numpy as np
        from PIL import Image

        h, w = rgb.shape[:2]
        bg = tuple(int(round(v)) for v in border_bg(rgb))
        pw, ph = int(round(w * pad_frac)), int(round(h * pad_frac))
        tw, th = w + 2 * pw, h + 2 * ph
        canvas = Image.new("RGB", (tw, th), bg)
        canvas.paste(Image.fromarray(rgb), (pw, ph))
        if max(tw, th) > size_px:
            sc = float(size_px) / max(tw, th)
            work = canvas.resize((max(1, round(tw * sc)), max(1, round(th * sc))), Image.Resampling.LANCZOS)
        else:
            work = canvas
        arr = np.ascontiguousarray(np.asarray(work))
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=arr)
        res = self._landmarker.detect(mp_img)
        out = []
        for lms, hd in zip(res.hand_landmarks, res.handedness):
            pts = [[float(lm.x * tw - pw), float(lm.y * th - ph)] for lm in lms]
            out.append({
                "keypoints": pts,
                "confidence": float(hd[0].score),
                "handedness": str(hd[0].category_name),
            })
        return out

    def detect(self, rgb):
        import numpy as np

        h, w = rgb.shape[:2]
        orig = self.detect_padded(rgb, 0.25, 512)
        flip_raw = self.detect_padded(np.ascontiguousarray(rgb[:, ::-1]), 0.25, 512)
        flip = [
            {
                "keypoints": [[float(w - pt[0]), float(pt[1])] for pt in item["keypoints"]],
                "confidence": item["confidence"],
                "handedness": item.get("handedness", ""),
            }
            for item in flip_raw
        ]
        hires = (
            self.detect_padded(rgb, 0.05, min(1024, max(512, max(h, w))))
            if max(h, w) >= 512
            else []
        )
        return {"orig": orig, "flip": flip, "hires": hires}


def default_detector():
    global _MP_SINGLETON
    if _MP_SINGLETON is None:
        _MP_SINGLETON = MediaPipeDetector()
    return _MP_SINGLETON


def _run_primary(rgb, detector):
    import numpy as np

    det = default_detector() if detector is None else detector
    fn = det.detect if hasattr(det, "detect") else det
    raw = fn(rgb)
    if isinstance(raw, dict) and "orig" in raw:
        return {
            "orig": raw.get("orig", []),
            "flip": raw.get("flip", []),
            "hires": raw.get("hires", []),
        }
    orig = list(raw or [])
    h, w = rgb.shape[:2]
    flip_raw = list(fn(np.ascontiguousarray(rgb[:, ::-1])) or [])
    flip = [
        {
            "keypoints": [[float(w - pt[0]), float(pt[1])] for pt in item["keypoints"]],
            "confidence": float(item.get("confidence", 1.0)),
            "handedness": str(item.get("handedness", "")),
        }
        for item in flip_raw
    ]
    return {"orig": orig, "flip": flip, "hires": []}


def medial_axis_detector(rgb, *, comp=None, wrist_xy=None, forward_dir=None, tip_points=None, limits=None):
    """Second commercially licensed detector: unsliced medial-axis digits + ghost slivers + outline."""
    import cv2
    import numpy as np
    from scipy import ndimage as ndi
    from scipy.optimize import linear_sum_assignment
    from skimage.morphology import skeletonize

    cfg = {**DEFAULTS, **(limits or {})}
    if comp is None:
        comp = hand_component(rgb)
    if comp is None:
        return {
            "digit_count": 0,
            "digit_tips": [],
            "extra_stubs": 0,
            "sliver_spurs": 0,
            "ghost_sliver_px": 0,
            "ghost_limit": cfg["min_ghost_px"],
            "hand_outline": 0.0,
        }

    h, w = rgb.shape[:2]
    hand_sk = comp["mask"]
    dist = comp["dist"]
    inner = comp["inner"]
    bg = comp["bg"]
    dev = comp["dev"]
    palm_r = comp["palm_r"]

    if wrist_xy is None:
        wrist_xy = np.array([w * 0.5, h * 0.15], dtype=float)
    else:
        wrist_xy = np.asarray(wrist_xy, dtype=float)
    if forward_dir is None:
        f_dir = np.array(comp["palm_xy"], dtype=float) - wrist_xy
    else:
        f_dir = np.asarray(forward_dir, dtype=float)
    norm_f = float(np.linalg.norm(f_dir))
    f_dir = f_dir / norm_f if norm_f > 1e-6 else np.array([0.0, 1.0], dtype=float)

    scale = min(1.0, 256.0 / max(h, w))
    sh, sw = max(32, round(h * scale)), max(32, round(w * scale))
    sm = cv2.resize(hand_sk.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_LINEAR) > 127
    sm = ndi.binary_fill_holes(sm)
    l_sm, n_sm = ndi.label(sm)
    if n_sm > 0:
        counts = ndi.sum(sm, l_sm, range(1, n_sm + 1))
        sm = l_sm == (int(np.argmax(counts)) + 1)
    sm_dist = ndi.distance_transform_edt(sm)
    sm_r = max(2.0, palm_r * scale)
    skel = skeletonize(sm)
    neigh = ndi.convolve(skel.astype(int), np.ones((3, 3), int), mode="constant", cval=0) - skel.astype(int)

    ey_s, ex_s = np.nonzero(skel & (neigh == 1))
    bmargin = 4
    digit_branches = []
    sliver_spurs = []
    max_steps = int(round(4.5 * sm_r))
    for ey, ex in zip(ey_s, ex_s):
        if ex <= bmargin or ex >= sw - 1 - bmargin or ey <= bmargin or ey >= sh - 1 - bmargin:
            continue
        pt_orig = np.array([ex / scale, ey / scale], dtype=float)
        pw_val = float((pt_orig[0] - wrist_xy[0]) * f_dir[0] + (pt_orig[1] - wrist_xy[1]) * f_dir[1])
        if pw_val < 0.05 * palm_r:
            continue
        cy_i, cx_i = int(ey), int(ex)
        visited = {(cy_i, cx_i)}
        radii = [float(sm_dist[cy_i, cx_i])]
        for _ in range(max_steps):
            if neigh[cy_i, cx_i] >= 3 or sm_dist[cy_i, cx_i] >= 0.72 * sm_r:
                break
            nxt = None
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (dy or dx) and 0 <= cy_i + dy < sh and 0 <= cx_i + dx < sw:
                        if skel[cy_i + dy, cx_i + dx] and (cy_i + dy, cx_i + dx) not in visited:
                            nxt = (cy_i + dy, cx_i + dx)
                            break
                if nxt:
                    break
            if not nxt:
                break
            cy_i, cx_i = nxt
            visited.add(nxt)
            radii.append(float(sm_dist[cy_i, cx_i]))
        b_len = len(visited) / sm_r
        b_rad = float(np.percentile(radii, 75)) / sm_r if radii else 0.0
        if b_len >= 0.24 and 0.11 <= b_rad <= 0.58:
            digit_branches.append(pt_orig)
        elif b_len >= 0.20 and b_rad < 0.11:
            sliver_spurs.append(pt_orig)

    medial_digits = len(digit_branches)
    extra_stubs = 0
    if digit_branches and tip_points is not None and len(tip_points) > 0:
        b_pts = np.asarray(digit_branches, dtype=float)
        m_pts = np.asarray(tip_points, dtype=float)
        dmat = np.linalg.norm(b_pts[:, None, :] - m_pts[None, :, :], axis=2) / palm_r
        if medial_digits > len(m_pts):
            row_ind, col_ind = linear_sum_assignment(dmat)
            matched = set(int(r) for r in row_ind)
            unmatched_far = sum(1 for idx in range(medial_digits) if idx not in matched and float(dmat[idx].min()) > 0.50)
            matched_far = sum(1 for r_i, c_i in zip(row_ind, col_ind) if float(dmat[r_i, c_i]) > 1.20)
            extra_stubs = max(medial_digits - len(m_pts), unmatched_far + matched_far)
        else:
            row_ind, col_ind = linear_sum_assignment(dmat)
            extra_stubs = sum(1 for r_i, c_i in zip(row_ind, col_ind) if float(dmat[r_i, c_i]) > 1.20)

    # Interior ghost finger slivers: faint or detached skin-family components near the hand.
    deep_palm = dist >= 0.5 * palm_r
    palm_rgb = np.median(rgb[deep_palm], axis=0) if deep_palm.any() else np.array([235.0, 200.0, 185.0])
    v_pb = palm_rgb - bg
    d_palm_col = np.linalg.norm(rgb.astype(float) - palm_rgb, axis=2)

    hand_aa = ndi.binary_dilation(hand_sk, iterations=max(2, int(round(0.03 * palm_r))))
    near_hand = ndi.binary_dilation(hand_sk, iterations=max(4, int(round(0.60 * palm_r))))
    residual = (dev > 6) & ~hand_aa
    l_res, n_res = ndi.label(residual)
    border_ring = np.zeros((h, w), dtype=bool)
    border_ring[:3, :] = border_ring[-3:, :] = border_ring[:, :3] = border_ring[:, -3:] = True
    border_labels = set(int(x) for x in np.unique(l_res[border_ring]))
    ghost_px = 0
    col_gate = 1.25 * max(20.0, float(np.linalg.norm(v_pb)))
    for li in range(1, n_res + 1):
        if li in border_labels:
            continue
        comp_m = l_res == li
        if (comp_m & near_hand).any() and float(d_palm_col[comp_m].mean()) < col_gate:
            ghost_px += int(comp_m.sum())
    ghost_limit = max(int(cfg["min_ghost_px"]), int(round(float(cfg["ghost_area_frac"]) * palm_r * palm_r)))

    # Dark drawn outline check around the hand skin boundary.
    ring_out = ndi.binary_dilation(hand_sk, iterations=3) & ~hand_sk & inner
    a_f = rgb.astype(float)
    if cfg.get("outline_ignore_hue") is not None:
        import refset_poseagree

        ring_out &= ~refset_poseagree.hair(rgb, tuple(cfg["outline_ignore_hue"]))
    lum = a_f @ np.array([0.299, 0.587, 0.114])
    outline_share = float((lum[ring_out] < 150.0).mean()) if ring_out.any() else 0.0

    # Forearm-to-wrist silhouette kink (second-difference along forearm axis, normalized by palm_r).
    perp = np.array([-f_dir[1], f_dir[0]], dtype=float)
    ys_m, xs_m = np.nonzero(hand_sk)
    keep_int = (xs_m > 4) & (xs_m < w - 5) & (ys_m > 4) & (ys_m < h - 5)
    wrist_kink = 0.0
    if int(keep_int.sum()) >= 40:
        pts_m = np.column_stack([xs_m[keep_int].astype(float), ys_m[keep_int].astype(float)])
        s_coord = (pts_m - wrist_xy) @ f_dir
        u_coord = (pts_m - wrist_xy) @ perp
        step_w = max(3.0, 0.10 * palm_r)
        u_lo, u_hi = [], []
        for b in np.arange(-1.4 * palm_r, 0.25 * palm_r, step_w):
            sel = (s_coord >= b) & (s_coord < b + step_w)
            if int(sel.sum()) >= max(6, int(0.08 * palm_r)):
                u_lo.append(float(np.percentile(u_coord[sel], 2)))
                u_hi.append(float(np.percentile(u_coord[sel], 98)))
        if len(u_lo) >= 4:
            wrist_kink = max(
                float(np.max(np.abs(np.diff(u_lo, 2)))),
                float(np.max(np.abs(np.diff(u_hi, 2)))),
            ) / palm_r

    return {
        "digit_count": medial_digits,
        "digit_tips": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in digit_branches],
        "extra_stubs": int(extra_stubs),
        "sliver_spurs": len(sliver_spurs),
        "ghost_sliver_px": int(ghost_px),
        "ghost_limit": int(ghost_limit),
        "hand_outline": round(outline_share, 4),
        "wrist_kink": round(float(wrist_kink), 4),
    }


def _cannot_judge_result(reason: str, cfg: dict, *, sec: dict | None = None, conf: float = 0.0, flip_err: float = 1.0, pts=None) -> dict:
    return {
        "ok": None,
        "verdict": "cannot_judge",
        "cannot_judge": True,
        "cannot_judge_reason": reason,
        "rank_score": 0.0,
        "failed": [],
        "advisory": [],
        "finger_count": 0,
        "second_finger_count": int(sec["digit_count"]) if sec else 0,
        "confidence": round(float(conf), 3),
        "flip_error": round(float(flip_err), 3),
        "finger_ratios": {fn: 0.0 for fn in FINGER_NAMES},
        "mid_over_palm": 0.0,
        "tip_separations": {},
        "ghost_sliver_px": int(sec["ghost_sliver_px"]) if sec else 0,
        "ghost_limit": int(sec["ghost_limit"]) if sec else int(cfg["min_ghost_px"]),
        "hand_outline": round(float(sec["hand_outline"]), 3) if sec else 0.0,
        "keypoints": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts] if pts is not None else [],
    }


def measure(rgb, *, wrist_dir=None, limits=None, detector=None, second_detector=None):
    """Measure hand anatomy on final RGB pixels with primary + second cross-check detectors.

    Returns `ok: True` ("accept"), `ok: False` ("reject"), or `ok: None` ("cannot_judge") when
    native pixel resolution (<60 px hand span), glove/sleeve coverage, foreshortened/curled pose,
    or stylized flat lineart prevents reliable 5-digit counting without >20% false rejections.
    """
    import numpy as np
    from scipy import ndimage as ndi

    if hasattr(rgb, "convert"):
        rgb = np.asarray(rgb.convert("RGB"))
    else:
        rgb = np.asarray(rgb)[..., :3]
    cfg = {**DEFAULTS, **(limits or {})}
    min_ratios = {**DEFAULTS["min_ratios"], **(cfg.get("min_ratios") or {})}
    allow_cj = bool(cfg.get("allow_cannot_judge", True))
    h, w = rgb.shape[:2]
    bspread = border_spread(rgb)
    isolated = bspread <= float(cfg.get("isolated_border_spread_max", 0.08))

    det_out = _run_primary(rgb, detector)
    mp_orig = det_out["orig"]
    mp_flip = det_out["flip"]
    mp_hi = det_out["hires"]

    comp = hand_component(rgb) if isolated else None

    if not mp_orig:
        if isolated and comp is not None:
            sec = (second_detector or medial_axis_detector)(rgb, comp=comp, limits=cfg)
            if not allow_cj or (comp["palm_r"] >= 18.0 and max(h, w) >= 120 and 1 <= int(sec["digit_count"]) != int(cfg["finger_count"])):
                return {
                    "ok": False,
                    "verdict": "reject",
                    "cannot_judge": False,
                    "rank_score": 0.0,
                    "failed": ["primary_no_hand"],
                    "finger_count": 0,
                    "second_finger_count": int(sec["digit_count"]),
                    "confidence": 0.0,
                    "flip_error": 1.0,
                    "finger_ratios": {fn: 0.0 for fn in FINGER_NAMES},
                    "mid_over_palm": 0.0,
                    "tip_separations": {},
                    "ghost_sliver_px": int(sec["ghost_sliver_px"]),
                    "ghost_limit": int(sec["ghost_limit"]),
                    "hand_outline": float(sec["hand_outline"]),
                    "keypoints": [],
                }
        if allow_cj:
            return _cannot_judge_result("detector_no_hand_on_style", cfg)
        return {
            "ok": False,
            "verdict": "reject",
            "cannot_judge": False,
            "rank_score": 0.0,
            "failed": ["primary_no_hand"],
            "finger_count": 0,
            "second_finger_count": 0,
            "confidence": 0.0,
            "flip_error": 1.0,
            "finger_ratios": {fn: 0.0 for fn in FINGER_NAMES},
            "mid_over_palm": 0.0,
            "tip_separations": {},
            "ghost_sliver_px": 0,
            "ghost_limit": int(cfg["min_ghost_px"]),
            "hand_outline": 0.0,
            "keypoints": [],
        }

    hc_ref = np.array([w * 0.5, h * 0.5], dtype=float)
    if comp is not None:
        ys_h, xs_h = np.nonzero(comp["mask"])
        if len(xs_h):
            hc_ref = np.array([float(xs_h.mean()), float(ys_h.mean())], dtype=float)

    best_h = min(mp_orig, key=lambda item: float(np.linalg.norm(np.asarray(item["keypoints"], float)[9] - hc_ref)))
    pts = np.asarray(best_h["keypoints"], dtype=float)
    mp_conf = float(best_h.get("confidence", 1.0))
    span_px = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    plen = max(1e-6, float(np.linalg.norm(pts[9] - pts[0])))

    flip_err = 1.0
    if mp_flip:
        best_fh = min(mp_flip, key=lambda item: float(np.linalg.norm(np.asarray(item["keypoints"], float)[9] - hc_ref)))
        fpts = np.asarray(best_fh["keypoints"], dtype=float)
        flip_err = float(np.linalg.norm(pts - fpts, axis=1).mean() / plen)

    if allow_cj and (span_px < float(cfg.get("min_hand_span_px", 60.0)) or plen < float(cfg.get("min_palm_px", 18.0))):
        return _cannot_judge_result(f"hand_too_small({span_px:.1f}px)", cfg, conf=mp_conf, flip_err=flip_err, pts=pts)

    if allow_cj and not isolated and mp_conf < float(cfg["min_confidence"]):
        return _cannot_judge_result(f"low_detector_confidence({mp_conf:.2f})", cfg, conf=mp_conf, flip_err=flip_err, pts=pts)

    gloved = False
    if not isolated or comp is None:
        comp, gloved = seeded_hand_component(rgb, pts)

    if comp is None or (allow_cj and gloved):
        if allow_cj:
            return _cannot_judge_result("gloved_or_covered_hand", cfg, conf=mp_conf, flip_err=flip_err, pts=pts)
        return {
            "ok": False,
            "verdict": "reject",
            "cannot_judge": False,
            "rank_score": 0.0,
            "failed": ["no_hand_skin"],
            "finger_count": 0,
            "second_finger_count": 0,
            "confidence": round(mp_conf, 3),
            "flip_error": round(flip_err, 3),
            "finger_ratios": {fn: 0.0 for fn in FINGER_NAMES},
            "mid_over_palm": 0.0,
            "tip_separations": {},
            "ghost_sliver_px": 0,
            "ghost_limit": int(cfg["min_ghost_px"]),
            "hand_outline": 0.0,
            "keypoints": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts],
        }

    hand_sk = comp["mask"]
    if allow_cj and not isolated:
        import cv2

        er_sk = ndi.binary_erosion(hand_sk, iterations=1)
        use_sk = er_sk if int(er_sk.sum()) >= 24 else hand_sk
        if int(use_sk.sum()) >= 24:
            l_vals = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0][use_sk].astype(np.float32) * (100.0 / 255.0)
            l_iqr = float(np.subtract(*np.percentile(l_vals, [75, 25])))
            if l_iqr < 1.6:
                return _cannot_judge_result(
                    f"flat_unshaded_hand_style(l_iqr={l_iqr:.2f})", cfg, conf=mp_conf, flip_err=flip_err, pts=pts
                )
    hc = hc_ref

    if wrist_dir is not None:
        f_dir = np.asarray(wrist_dir, dtype=float)
    else:
        f_dir = pts[9] - pts[0]
    norm_f = float(np.linalg.norm(f_dir))
    f_dir = f_dir / norm_f if norm_f > 1e-6 else np.array([0.0, 1.0], dtype=float)

    sk_pad = ndi.binary_dilation(hand_sk, iterations=max(2, round(min(h, w) * 0.018)))
    joints_on = sum(
        bool(sk_pad[int(np.clip(round(pts[k, 1]), 0, h - 1)), int(np.clip(round(pts[k, 0]), 0, w - 1))])
        for k in range(21)
    )
    raw_lens = {}
    tip_on = {}
    chain_on = {}
    for fn, ch in FINGER_CHAINS.items():
        tx, ty = int(np.clip(round(pts[ch[-1], 0]), 0, w - 1)), int(np.clip(round(pts[ch[-1], 1]), 0, h - 1))
        mx_i, my_i = int(np.clip(round(pts[ch[-2], 0]), 0, w - 1)), int(np.clip(round(pts[ch[-2], 1]), 0, h - 1))
        tip_on[fn] = bool(sk_pad[ty, tx] or sk_pad[my_i, mx_i])
        raw_lens[fn] = sum(float(np.linalg.norm(pts[ch[i + 1]] - pts[ch[i]])) for i in range(3))
        hits = []
        for p_a, p_b in ((pts[ch[1]], pts[ch[2]]), (pts[ch[2]], pts[ch[3]])):
            for t in (0.35, 0.70, 1.0):
                xx = int(np.clip(round(p_a[0] * (1.0 - t) + p_b[0] * t), 0, w - 1))
                yy = int(np.clip(round(p_a[1] * (1.0 - t) + p_b[1] * t), 0, h - 1))
                hits.append(bool(sk_pad[yy, xx]))
        chain_on[fn] = (sum(hits) / len(hits)) >= 0.5

    mid_l = max(1e-6, raw_lens["middle"])
    ratios = {fn: round(v / mid_l, 3) for fn, v in raw_lens.items()}
    mid_over_palm = mid_l / plen
    knuckle_w = float(np.linalg.norm(pts[5] - pts[17]) / plen)

    if allow_cj and not isolated and (knuckle_w < float(cfg.get("min_knuckle_width_ratio", 0.44)) or mid_over_palm < 0.62):
        return _cannot_judge_result(
            f"curled_or_foreshortened(kw={knuckle_w:.2f},mp={mid_over_palm:.2f})",
            cfg,
            conf=mp_conf,
            flip_err=flip_err,
            pts=pts,
        )

    pts_sep, plen_sep = pts, plen
    if mp_hi:
        best_hi = min(mp_hi, key=lambda item: float(np.linalg.norm(np.asarray(item["keypoints"], float)[9] - hc)))
        if float(best_hi.get("confidence", 0.0)) >= 0.5:
            pts_sep = np.asarray(best_hi["keypoints"], dtype=float)
            plen_sep = max(1e-6, float(np.linalg.norm(pts_sep[9] - pts_sep[0])))

    tip_seps = {}
    collapsed_pairs = []
    for i in range(4):
        f1, f2 = FINGER_NAMES[i], FINGER_NAMES[i + 1]
        d_pad = float(np.linalg.norm(pts[FINGER_CHAINS[f1][-1]] - pts[FINGER_CHAINS[f2][-1]]) / plen)
        d_hi = float(np.linalg.norm(pts_sep[FINGER_CHAINS[f1][-1]] - pts_sep[FINGER_CHAINS[f2][-1]]) / plen_sep)
        d_sep = max(d_pad, d_hi)
        tip_seps[f"{f1}-{f2}"] = round(d_sep, 3)
        limit_sep = (float(cfg["min_thumb_sep"]) if i == 0 else float(cfg["min_finger_sep"])) * (1.0 if isolated else 0.86)
        if d_sep < limit_sep:
            collapsed_pairs.append(f"{f1}-{f2}")

    if allow_cj and not isolated and collapsed_pairs and sum(chain_on.values()) < 5 and flip_err <= 0.12:
        return _cannot_judge_result(
            f"curled_tucked_fingers({','.join(collapsed_pairs)})",
            cfg,
            conf=mp_conf,
            flip_err=flip_err,
            pts=pts,
        )

    stunted = [fn for fn, lo in min_ratios.items() if ratios.get(fn, 0.0) < float(lo)]
    active_tips = sum(tip_on.values()) if isolated else sum(chain_on.values())
    kp_finger_count = max(
        0,
        active_tips - len(collapsed_pairs) - len([f for f in stunted if tip_on[f]]),
    )

    tip_pts = [pts[FINGER_CHAINS[fn][-1]] for fn in FINGER_NAMES]
    sec = (second_detector or medial_axis_detector)(
        rgb, comp=comp, wrist_xy=pts[0], forward_dir=f_dir, tip_points=tip_pts, limits=cfg
    )
    medial_digits = int(sec["digit_count"])
    extra_stubs = int(sec.get("extra_stubs", 0))
    ghost_px = int(sec.get("ghost_sliver_px", 0)) if isolated else 0
    ghost_limit = int(sec.get("ghost_limit", cfg["min_ghost_px"]))
    sliver_spurs = int(sec.get("sliver_spurs", 0)) if isolated else 0
    outline_share = float(sec.get("hand_outline", 0.0))
    wrist_kink = float(sec.get("wrist_kink", 0.0))

    want_fingers = int(cfg["finger_count"])
    lo_mp, hi_mp = cfg["mid_over_palm"]
    failed, advisory = [], []
    if mp_conf < float(cfg["min_confidence"]):
        failed.append(f"low_confidence({mp_conf:.2f})")
    if isolated and (joints_on < int(cfg["min_joints_on_hand"]) or sum(tip_on.values()) < int(cfg["min_tips_on_hand"])):
        failed.append(f"keypoints_off_hand({joints_on}/21,tips={sum(tip_on.values())}/5)")
    elif not isolated and sum(chain_on.values()) < want_fingers:
        missing_f = [fn for fn, ok_f in chain_on.items() if not ok_f]
        failed.append(f"missing_finger_skin({','.join(missing_f)})")
    if kp_finger_count != want_fingers:
        failed.append(f"kp_finger_count({kp_finger_count})")
    if stunted:
        failed.append(f"finger_length_ratio({','.join(stunted)})")
    if not (float(lo_mp) <= mid_over_palm <= float(hi_mp)):
        failed.append(f"mid_over_palm({mid_over_palm:.2f})")
    if flip_err > float(cfg["max_flip_error"]):
        failed.append(f"detector_flip_disagree({flip_err:.2f})")
    if isolated:
        if (detector is not None or max(h, w) >= 220) and medial_digits < want_fingers:
            failed.append(f"medial_axis_digits({medial_digits}<{want_fingers})")
        if medial_digits > want_fingers or extra_stubs > 0:
            failed.append(f"extra_stub_digits(digits={medial_digits},stubs={extra_stubs})")
        if ghost_px >= ghost_limit or sliver_spurs > 0:
            failed.append(f"ghost_sliver(px={ghost_px}/{ghost_limit},spurs={sliver_spurs})")
    if cfg.get("max_outline") is not None and outline_share > float(cfg["max_outline"]):
        (failed if cfg.get("outline_blocks") else advisory).append(f"hand_outline({outline_share:.3f})")
    if cfg.get("max_wrist_kink") is not None and wrist_kink > float(cfg["max_wrist_kink"]):
        failed.append(f"wrist_kink({wrist_kink:.3f})")

    min_sep4 = min(tip_seps["index-middle"], tip_seps["middle-ring"], tip_seps["ring-little"])
    ratio_pen = sum(abs(ratios[fn] - target) for fn, target in TARGET_RATIOS.items())
    rank_score = round(
        (10.0 if not failed else max(0.0, 5.0 - 1.5 * len(failed)))
        + 1.5 * mp_conf
        - 2.0 * min(1.0, flip_err)
        + 1.5 * min(0.45, min_sep4)
        - 0.8 * ratio_pen
        - (2.0 * outline_share if cfg.get("max_outline") is not None else 0.0)
        - min(2.0, ghost_px / max(1.0, float(ghost_limit))),
        3,
    )

    return {
        "ok": len(failed) == 0,
        "verdict": "accept" if not failed else "reject",
        "cannot_judge": False,
        "rank_score": rank_score,
        "failed": failed,
        "advisory": advisory,
        "finger_count": int(kp_finger_count),
        "second_finger_count": medial_digits,
        "extra_stubs": extra_stubs,
        "joints_on_hand": int(joints_on),
        "hand_span_px": round(span_px, 1),
        "isolated_backdrop": isolated,
        "confidence": round(mp_conf, 3),
        "flip_error": round(flip_err, 3),
        "finger_ratios": ratios,
        "mid_over_palm": round(mid_over_palm, 3),
        "tip_separations": tip_seps,
        "min_finger_sep": round(min_sep4, 3),
        "ghost_sliver_px": ghost_px,
        "ghost_limit": ghost_limit,
        "hand_outline": round(outline_share, 3),
        "wrist_kink": round(wrist_kink, 3),
        "keypoints": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts],
    }


def _arm_joints(pose, side, image_size):
    """Extract (elbow_xy, wrist_xy, figure_height) from a posekit dict or COCO-18 list."""
    if side not in ("l", "r"):
        raise ValueError("side must be 'l' or 'r'")
    w, h = image_size
    if isinstance(pose, dict) and "pixels" in pose:
        px = pose["pixels"]
        ek = f"{side}_elb" if f"{side}_elb" in px else f"{side}_elbow"
        wk = f"{side}_wri" if f"{side}_wri" in px else f"{side}_wrist"
        fig_h = float(pose.get("figure_height") or h * 0.86)
        return list(px[ek][:2]), list(px[wk][:2]), fig_h
    pts = pose.get("keypoints") if isinstance(pose, dict) else pose
    if isinstance(pts, list) and len(pts) >= 18:
        ei, wi = (6, 7) if side == "l" else (3, 4)
        e, wr = pts[ei], pts[wi]
        norm = all(0.0 <= float(v) <= 1.5 for p in (e, wr) for v in p[:2])
        ex, ey = (float(e[0]) * w, float(e[1]) * h) if norm else (float(e[0]), float(e[1]))
        wx, wy = (float(wr[0]) * w, float(wr[1]) * h) if norm else (float(wr[0]), float(wr[1]))
        fig_h = float(pose.get("figure_height", h * 0.86)) if isinstance(pose, dict) else h * 0.86
        return [ex, ey], [wx, wy], fig_h
    raise ValueError("pose must be a posekit skeleton dict or 18-point COCO keypoints")


def crop_from_pose(rgb, pose, side, *, box_frac=0.153, advance_frac=0.045):
    """Crop one hand square from a full-body RGB image using elbow/wrist keypoints."""
    import numpy as np
    from PIL import Image

    if hasattr(rgb, "convert"):
        rgb = np.asarray(rgb.convert("RGB"))
    else:
        rgb = np.asarray(rgb)[..., :3]
    h, w = rgb.shape[:2]
    el, wr, fig_h = _arm_joints(pose, side, (w, h))
    el_a, wr_a = np.asarray(el, dtype=float), np.asarray(wr, dtype=float)
    d = wr_a - el_a
    dn = float(np.linalg.norm(d))
    d = d / dn if dn > 1e-6 else np.array([0.0, 1.0], dtype=float)
    centre = wr_a + d * (advance_frac * fig_h)
    side_px = max(64, int(round(box_frac * fig_h)))
    x0 = int(round(float(centre[0]) - side_px / 2.0))
    y0 = int(round(float(centre[1]) - side_px / 2.0))
    pil = Image.fromarray(rgb)
    bg = tuple(int(round(x)) for x in border_bg(rgb))
    out = Image.new("RGB", (side_px, side_px), bg)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + side_px), min(h, y0 + side_px)
    if sx1 > sx0 and sy1 > sy0:
        out.paste(pil.crop((sx0, sy0, sx1, sy1)), (sx0 - x0, sy0 - y0))
    return np.asarray(out), d.tolist(), [x0, y0, x0 + side_px, y0 + side_px]


def measure_pose_hands(rgb, pose, *, sides=("l", "r"), limits=None, detector=None, second_detector=None):
    """Measure both hands on a full-body posed image."""
    per_side = {}
    failed = {}
    cannot_judge_sides = {}
    for side in sides:
        crop, d, box = crop_from_pose(rgb, pose, side)
        res = measure(crop, wrist_dir=d, limits=limits, detector=detector, second_detector=second_detector)
        res["crop_box"] = box
        per_side[side] = res
        if res["ok"] is False:
            failed[side] = res["failed"]
        elif res["ok"] is None:
            cannot_judge_sides[side] = res.get("cannot_judge_reason", "cannot_judge")
    if failed:
        ok = False
    elif any(per_side[s]["ok"] is True for s in sides):
        ok = True
    else:
        ok = None
    mean_rank = round(sum(per_side[s]["rank_score"] for s in sides) / max(1, len(sides)), 3)
    out = {"ok": ok, "rank_score": mean_rank, "hands": per_side, "failed": failed}
    if cannot_judge_sides:
        out["cannot_judge"] = cannot_judge_sides
    return out


def main(argv=None):
    from PIL import Image

    ap = argparse.ArgumentParser(description="Measure hand anatomy on final pixels with dual CPU detectors.")
    ap.add_argument("image", help="Input hand close-up or full-body PNG/WebP/JPEG")
    ap.add_argument("--pose", help="Optional pose JSON for full-body images")
    ap.add_argument("--side", choices=("l", "r", "both"), default="both", help="Hand side when --pose is set")
    ap.add_argument("--out", help="Optional JSON output path")
    args = ap.parse_args(argv)
    from owned_paths import new_text, unused
    if args.out:
        unused(args.out)

    with Image.open(args.image) as im:
        rgb = im.convert("RGB")
    if args.pose:
        pose = json.loads(Path(args.pose).read_text(encoding="utf-8-sig"))
        sides = ("l", "r") if args.side == "both" else (args.side,)
        result = measure_pose_hands(rgb, pose, sides=sides)
    else:
        result = measure(rgb)
    text = json.dumps(result, indent=2)
    if args.out:
        new_text(args.out, text + "\n")
    print(text)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()
    raise SystemExit(main())

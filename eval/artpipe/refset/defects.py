"""Known-bad copies of a known-good image, one injected defect each, for reviewer calibration and controls.

Each builder takes the flattened RGB image (and the approved front where it needs one), changes only
the pixels its defect names, and returns (copy, record). The record holds what was changed and a
measured size of the change, so a copy whose defect could not be placed is skipped, never mislabelled.

  colour          one garment or hair colour cluster (4-30% of the figure) hue-rotated by 120 degrees
  finger_removed  one finger of the larger detected hand (DWPose) painted out from its root to the tip
  finger_added    one finger of that hand copied, rotated 28 degrees about its root and pasted beside it
  seam            a band across the torso shifted sideways by 5% of the figure width and brightened
  accessory       the largest small distinct-colour part of the head (0.03-1.5% of the figure) painted out
  front_on_back   the approved front's torso band scaled to the figure and pasted onto a back view
  stretch         the figure widened by 10% about its centre

  python eval/artpipe/refset/defects.py IMAGE --defect colour --out COPY.png [--front FRONT.png] [--seed 1]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image

DEFECTS = ("colour", "finger_removed", "finger_added", "seam", "accessory", "front_on_back", "stretch")
FINGERS = {"index": (5, 8), "middle": (9, 12), "ring": (13, 16)}


def load(path) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGBA")
        flat = Image.new("RGBA", im.size, (255, 255, 255, 255))
        flat.alpha_composite(im)
        return flat.convert("RGB")


def figure(rgb: np.ndarray) -> dict:
    """Backdrop colour from the border, foreground mask and box via shared checks.figure."""
    import sys

    tools = str(Path(__file__).resolve().parents[3] / "tools/artpipe")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from checks import figure as fig

    bg = np.asarray(fig.border_colour(rgb, width=1, method="median"), dtype=float)
    fg = fig.figure_mask(rgb, fill_holes=False)
    box = fig.figure_box(fg)
    if box is None or int(fg.sum()) < 64:
        raise ValueError("no figure found against the backdrop")
    return {"bg": bg, "fg": fg, "box": box}


def _hsv_rotate(rgb: np.ndarray, mask: np.ndarray, degrees: float) -> np.ndarray:
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL).astype(np.int32)
    hsv[..., 0][mask] = (hsv[..., 0][mask] + int(round(degrees / 360 * 256))) % 256
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB_FULL)


def _clusters(rgb: np.ndarray, mask: np.ndarray, k: int, seed: int):
    import cv2
    px = rgb[mask].astype(np.float32)
    lab = cv2.cvtColor(px[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(seed)
    _, lbl, centres = cv2.kmeans(lab, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    out = np.full(mask.shape, -1, np.int32)
    out[mask] = lbl.ravel()
    return out, centres


def colour(rgb, *, seed=1, **_):
    fig = figure(rgb)
    labels, centres = _clusters(rgb, fig["fg"], 7, seed)
    area = fig["fg"].sum()
    chroma = np.hypot(centres[:, 1] - 128, centres[:, 2] - 128)
    best = None
    for c in np.argsort(-chroma):
        share = float((labels == c).sum() / area)
        if 0.04 <= share <= 0.30 and chroma[c] >= 12:
            best = int(c)
            break
    if best is None:
        return None, {"skipped": "no coloured part covering 4-30% of the figure"}
    mask = labels == best
    out = _hsv_rotate(rgb, mask, 120)
    return out, {"share": round(float(mask.sum() / area), 3), "hue_shift": 120,
                 "changed_px": int((np.abs(out.astype(int) - rgb).sum(-1) > 30).sum())}


def _hand(rgb, detector=None):
    import refpose
    fig = figure(rgb)
    det = (detector or refpose.DWPose())(rgb, fallback_box=fig["box"])
    best = None
    for side in ("l_hand", "r_hand"):
        pts = det.get(side)
        if not pts:
            continue
        pts = np.asarray(pts, float)
        span = float(np.ptp(pts[:, 0]) + np.ptp(pts[:, 1]))
        if best is None or span > best[0]:
            best = (span, side, pts)
    return best, fig


def _finger_mask(shape, pts, finger, width):
    import cv2
    a, b = FINGERS[finger]
    mask = np.zeros(shape[:2], np.uint8)
    line = np.round(pts[a:b + 1]).astype(np.int32)
    tip = pts[b] + (pts[b] - pts[b - 1]) * 0.35     # past the detected tip, so the nail goes too
    line = np.vstack([line, np.round(tip).astype(np.int32)])
    cv2.polylines(mask, [line.reshape(-1, 1, 2)], False, 255, max(3, int(width)))
    return mask > 0


def finger_removed(rgb, *, detector=None, **_):
    import cv2
    found, fig = _hand(rgb, detector)
    if found is None:
        return None, {"skipped": "no hand detected"}
    _, side, pts = found
    seg = float(np.linalg.norm(pts[8] - pts[5]))
    if seg < 8:
        return None, {"skipped": f"hand too small ({seg:.1f} px finger)"}
    mask = _finger_mask(rgb.shape, pts, "index", seg * 0.42) & fig["fg"]
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out = cv2.inpaint(np.ascontiguousarray(rgb), mask.astype(np.uint8) * 255, max(3, int(seg * 0.3)), cv2.INPAINT_TELEA)
    return out, {"hand": side, "finger": "index", "finger_px": round(seg, 1), "changed_px": int(mask.sum())}


def finger_added(rgb, *, detector=None, **_):
    import cv2
    found, fig = _hand(rgb, detector)
    if found is None:
        return None, {"skipped": "no hand detected"}
    _, side, pts = found
    seg = float(np.linalg.norm(pts[8] - pts[5]))
    if seg < 8:
        return None, {"skipped": f"hand too small ({seg:.1f} px finger)"}
    mask = (_finger_mask(rgb.shape, pts, "index", seg * 0.38) & fig["fg"]).astype(np.uint8)
    root = (float(pts[5][0]), float(pts[5][1]))
    # rotate away from the middle finger, so the copy sits outside the hand
    u, v = pts[8] - pts[5], pts[12] - pts[9]
    side_sign = 1.0 if u[0] * v[1] - u[1] * v[0] < 0 else -1.0
    rot = cv2.getRotationMatrix2D(root, 28 * side_sign, 1.0)
    h, w = mask.shape
    moved = cv2.warpAffine(rgb, rot, (w, h), flags=cv2.INTER_LINEAR)
    moved_mask = cv2.warpAffine(mask, rot, (w, h), flags=cv2.INTER_NEAREST) > 0
    new = moved_mask & ~(mask > 0)
    out = rgb.copy()
    out[new] = moved[new]
    return out, {"hand": side, "finger": "index copy", "rotation": 28 * side_sign, "finger_px": round(seg, 1),
                 "changed_px": int(new.sum())}


def seam(rgb, *, seed=1, **_):
    fig = figure(rgb)
    x0, y0, x1, y1 = fig["box"]
    fh, fw = y1 - y0, x1 - x0
    rng = np.random.default_rng(seed)
    top = int(y0 + fh * rng.uniform(0.30, 0.45))
    band = max(6, int(fh * 0.10))
    shift = max(3, int(fw * 0.05))
    out = rgb.copy()
    rows = slice(top, min(rgb.shape[0], top + band))
    piece = np.roll(rgb[rows].astype(np.int16), shift, axis=1) + 22
    keep = fig["fg"][rows] | np.roll(fig["fg"][rows], shift, axis=1)
    out[rows][keep] = np.clip(piece, 0, 255).astype(np.uint8)[keep]
    return out, {"band_y": [top, top + band], "shift_px": shift, "brighten": 22,
                 "changed_px": int(keep.sum())}


def accessory(rgb, *, seed=1, **_):
    import cv2
    fig = figure(rgb)
    x0, y0, x1, y1 = fig["box"]
    fh = y1 - y0
    head = np.zeros_like(fig["fg"])
    head[y0:int(y0 + fh * 0.28), x0:x1] = True
    region = fig["fg"] & head
    if region.sum() < 200:
        return None, {"skipped": "head region too small"}
    labels, centres = _clusters(rgb, region, 6, seed)
    area = float(fig["fg"].sum())
    big = np.bincount(labels[region], minlength=6).argmax()
    best = None
    for c in range(len(centres)):
        if c == big:
            continue
        dist = float(np.linalg.norm(centres[c] - centres[big]))
        n, comp, stats, _ = cv2.connectedComponentsWithStats((labels == c).astype(np.uint8), 8)
        for i in range(1, n):
            share = stats[i, cv2.CC_STAT_AREA] / area
            if 0.0003 <= share <= 0.015 and dist >= 25:
                score = share * dist
                if best is None or score > best[0]:
                    best = (score, comp == i, share, dist)
    if best is None:
        return None, {"skipped": "no small distinct-colour part on the head"}
    _, mask, share, dist = best
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    out = cv2.inpaint(np.ascontiguousarray(rgb), mask * 255, 7, cv2.INPAINT_TELEA)
    return out, {"share": round(float(share), 4), "colour_distance": round(dist, 1), "changed_px": int(mask.sum())}


def front_on_back(rgb, *, front=None, **_):
    if front is None:
        return None, {"skipped": "front_on_back needs the approved front"}
    fig, ff = figure(rgb), figure(front)
    x0, y0, x1, y1 = fig["box"]
    a0, b0, a1, b1 = ff["box"]
    scale = (y1 - y0) / max(1, b1 - b0)
    small = np.asarray(Image.fromarray(front).resize((round(front.shape[1] * scale), round(front.shape[0] * scale)),
                                                     Image.Resampling.LANCZOS))
    small_fg = np.asarray(Image.fromarray(ff["fg"]).resize((small.shape[1], small.shape[0]), Image.Resampling.NEAREST))
    fcx = ((a0 + a1) / 2) * scale
    cx = (x0 + x1) / 2
    dx, dy = int(round(cx - fcx)), int(round(y0 - b0 * scale))
    fh = y1 - y0
    out = rgb.copy()
    band = (int(y0 + fh * 0.28), int(y0 + fh * 0.52))
    half = int((x1 - x0) * 0.22)
    changed = 0
    for y in range(*band):
        sy = y - dy
        if not 0 <= sy < small.shape[0]:
            continue
        for x in range(int(cx) - half, int(cx) + half):
            sx = x - dx
            if 0 <= sx < small.shape[1] and 0 <= x < rgb.shape[1] and small_fg[sy, sx] and fig["fg"][y, x]:
                out[y, x] = small[sy, sx]
                changed += 1
    if changed < 100:
        return None, {"skipped": "front and back torsos do not overlap"}
    return out, {"band": [round((band[0] - y0) / fh, 2), round((band[1] - y0) / fh, 2)], "changed_px": changed}


def stretch(rgb, *, factor=1.10, **_):
    fig = figure(rgb)
    x0, y0, x1, y1 = fig["box"]
    piece = Image.fromarray(rgb[y0:y1, x0:x1])
    nw = round((x1 - x0) * factor)
    piece = np.asarray(piece.resize((nw, y1 - y0), Image.Resampling.LANCZOS))
    out = np.empty_like(rgb)
    out[:] = np.round(fig["bg"]).astype(np.uint8)
    cx = (x0 + x1) // 2
    left = max(0, cx - nw // 2)
    right = min(rgb.shape[1], left + nw)
    out[y0:y1, left:right] = piece[:, :right - left]
    return out, {"factor": factor, "axis": "width", "width_px": [x1 - x0, right - left]}


BUILDERS = {"colour": colour, "finger_removed": finger_removed, "finger_added": finger_added, "seam": seam,
            "accessory": accessory, "front_on_back": front_on_back, "stretch": stretch}


def make(image, defect: str, out, *, front=None, seed: int = 1, detector=None) -> dict:
    """Write one known-bad copy; returns the record ({"skipped": why} when the defect cannot be placed)."""
    if defect not in BUILDERS:
        raise ValueError(f"defect must be one of {', '.join(DEFECTS)}")
    rgb = np.asarray(load(image))
    fr = np.asarray(load(front)) if front is not None else None
    copy, rec = BUILDERS[defect](rgb, front=fr, seed=seed, detector=detector)
    rec = {"defect": defect, "source": str(image), **rec}
    if copy is not None:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(copy).save(out)
        rec["file"] = str(out)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("--defect", required=True, choices=DEFECTS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--front")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    rec = make(a.image, a.defect, a.out, front=a.front, seed=a.seed)
    print(json.dumps(rec))
    return 0 if "file" in rec else 1


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/artpipe"))
    raise SystemExit(main())

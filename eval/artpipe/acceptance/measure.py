#!/usr/bin/env python3
"""Numbers for judging an acceptance run's images (Pillow + NumPy; no model).

    python measure.py size IMG...                   size, aspect, fit to common desktop ratios, colour spread
    python measure.py alpha IMG                     transparency: alpha range, background removed, edge halo, clipped edges
    python measure.py variants BASE IMG... [--mask MASK.png]
                                                    pixel change of each variant vs BASE outside the mask
                                                    (mask: white = dress / allowed to change; without it the
                                                    changed area itself is reported with its bounding box)
    python measure.py palette IMG [--mask MASK.png] dominant colours of the masked region (or whole image)
All output is JSON on stdout.
"""
import json
import sys

import numpy as np
from PIL import Image

DESKTOP = {"16:9": 16 / 9, "16:10": 16 / 10, "21:9": 21 / 9, "4:3": 4 / 3, "32:9": 32 / 9}


def load(path, mode="RGBA"):
    with Image.open(path) as im:
        return np.asarray(im.convert(mode))


def _mask(path, shape):
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((shape[1], shape[0]))) > 127


def size_info(path):
    with Image.open(path) as im:
        w, h = im.size
    a = w / h
    near = min(DESKTOP, key=lambda k: abs(DESKTOP[k] - a))
    return {"file": path, "width": w, "height": h, "aspect": round(a, 3), "nearest_desktop_ratio": near,
            "ratio_error_pct": round(abs(DESKTOP[near] - a) / DESKTOP[near] * 100, 2),
            "megapixels": round(w * h / 1e6, 2), "landscape": w > h,
            "fits_1080p": w >= 1920 and h >= 1080, "fits_4k": w >= 3840 and h >= 2160}


def alpha_info(path):
    with Image.open(path) as im:
        mode, info = im.mode, dict(im.info)
        rgba = np.asarray(im.convert("RGBA"))
    a = rgba[..., 3].astype(float) / 255
    h, w = a.shape
    has_alpha = mode in ("RGBA", "LA") or "transparency" in info
    opaque, clear, partial = (a > 0.98).mean(), (a < 0.02).mean(), ((a >= 0.02) & (a <= 0.98)).mean()
    fg = a > 0.5
    ys, xs = np.where(fg)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if fg.any() else None
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    clipped = {"top": bool(a[0].max() > 0.5), "bottom": bool(a[-1].max() > 0.5),
               "left": bool(a[:, 0].max() > 0.5), "right": bool(a[:, -1].max() > 0.5)}
    # halo: bright/uniform fringe pixels in the semi-transparent ring, compared with the subject interior
    ring = (a > 0.02) & (a < 0.98)
    rgb = rgba[..., :3].astype(float)
    halo = None
    if ring.sum() > 50 and (a > 0.98).sum() > 50:
        halo = {"ring_mean_rgb": [round(float(v), 1) for v in rgb[ring].mean(0)],
                "interior_mean_rgb": [round(float(v), 1) for v in rgb[a > 0.98].mean(0)]}
    # components: whole figure kept means one dominant component plus small bits
    comps = _components(fg)
    return {"file": path, "mode": mode, "size": [w, h], "has_alpha_channel": bool(has_alpha),
            "opaque_pct": round(opaque * 100, 2), "clear_pct": round(clear * 100, 2), "partial_pct": round(partial * 100, 2),
            "subject_bbox": bbox, "subject_area_pct": round(float(fg.mean()) * 100, 2),
            "border_alpha_max": round(float(border.max()), 3), "subject_touches_edge": clipped,
            "components_over_0.5pct": comps, "edge_colour": halo,
            "background_removed": bool(has_alpha and clear > 0.05 and opaque < 0.95)}


def _components(fg, min_frac=0.005):
    """Sizes (percent of image) of connected foreground blobs above min_frac; 4-connectivity, no SciPy."""
    h, w = fg.shape
    seen = np.zeros_like(fg, bool)
    out = []
    for y0, x0 in zip(*np.where(fg)):
        if seen[y0, x0]:
            continue
        stack, n = [(y0, x0)], 0
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            n += 1
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and fg[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        if n / (h * w) >= min_frac:
            out.append(round(100 * n / (h * w), 2))
    return sorted(out, reverse=True)


def variants_info(base, others, mask=None, thr=12):
    b = load(base, "RGB").astype(int)
    m = None
    if mask:
        m = _mask(mask, b.shape)
    rows = []
    for o in others:
        v = load(o, "RGB").astype(int)
        if v.shape != b.shape:
            rows.append({"file": o, "error": f"size {v.shape[1]}x{v.shape[0]} differs from base {b.shape[1]}x{b.shape[0]}"})
            continue
        d = np.abs(v - b).max(axis=2)
        ch = d > thr
        row = {"file": o, "changed_pct_of_image": round(float(ch.mean()) * 100, 2), "mean_abs_change": round(float(d.mean()), 2)}
        if ch.any():
            ys, xs = np.where(ch)
            row["changed_bbox"] = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        if m is not None:
            out = ~m
            row["mask_area_pct"] = round(float(m.mean()) * 100, 2)
            row["changed_pct_outside_mask"] = round(float(ch[out].mean()) * 100, 3) if out.any() else None
            row["mean_abs_change_outside_mask"] = round(float(d[out].mean()), 3) if out.any() else None
            row["changed_pct_inside_mask"] = round(float(ch[m].mean()) * 100, 2) if m.any() else None
        rows.append(row)
    return rows


def palette_info(path, mask=None, k=5):
    rgb = load(path, "RGB")
    px = rgb.reshape(-1, 3)
    if mask:
        mm = _mask(mask, rgb.shape)
        px = rgb[mm]
    q = (px // 32) * 32 + 16
    keys, counts = np.unique(q, axis=0, return_counts=True)
    order = np.argsort(-counts)[:k]
    return [{"rgb": [int(c) for c in keys[i]], "share_pct": round(100 * counts[i] / len(q), 1)} for i in order]


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    cmd, rest = argv[1], argv[2:]
    mask = None
    if "--mask" in rest:
        i = rest.index("--mask")
        mask = rest[i + 1]
        rest = rest[:i] + rest[i + 2:]
    if cmd == "size":
        res = [size_info(p) for p in rest]
    elif cmd == "alpha":
        res = alpha_info(rest[0])
    elif cmd == "variants":
        res = variants_info(rest[0], rest[1:], mask)
    elif cmd == "palette":
        res = palette_info(rest[0], mask)
    else:
        print(__doc__)
        return 2
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

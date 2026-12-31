"""Measure element_transform's warp change (old: cv2 straight alpha, pixel-centre coordinates; new:
transform.warp, premultiplied, continuous coordinates) on corpus cutouts.

    python eval/artpipe/blocks/transform/element_warp.py [--out output/blocks/transform/element_warp.json]

Each cutout's alpha is the element mask over its source image (as element_transform lifts it). For each
move (mirror, box resize, scale + rotate, whole-pixel offset):
- placement_px: largest distance between the warped element's solid alpha bounds (alpha >= 128) and the
  mask's solid bounds mapped by the move's matrix in continuous coordinates (box edges are pixel edges);
- leak_levels: largest RGB change on visible output pixels (alpha >= 8) when the colour hidden under the
  mask's alpha 0 changes from black to white: the old surroundings bleeding into the moved edge
  (leak_visible_levels weights it by the pixel's alpha, as it shows after compositing).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))

import element_transform  # noqa: E402
import harness  # noqa: E402
import transform as T  # noqa: E402


def old_warp(layer, m, size):
    import cv2
    return cv2.warpAffine(layer, m, size, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0, 0))


def new_warp(layer, m, size):
    return T.warp(T.Raster(layer, "RGBA"), [*m.tolist(), [0, 0, 1]], size, filter="lanczos4", fill="transparent")[0].px


def solid_box(a):
    ys, xs = np.nonzero(a >= 128)
    return None if not len(xs) else np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def mapped_box(m, box):
    x0, y0, x1, y1 = box
    pts = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], float) @ np.vstack([m, [0, 0, 1]]).T
    return np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])


def moves(bb, w, h):
    x0, y0, x1, y1 = bb
    cw, ch = x1 - x0, y1 - y0
    return {
        "mirror": {"mirror": True},
        "box_resize": {"box": [x0 + cw // 7, y0 + ch // 9, x0 + cw // 7 + round(cw * 0.73), y0 + ch // 9 + round(ch * 0.73)]},
        "scale_up": {"scale": 1.31},
        "rotate_scale": {"scale": 0.8, "rotate": 13},
        "offset": {"offset": [11, -7]},
    }


def measure(image, alpha):
    h, w = alpha.shape
    bb = solid_box(alpha)
    out = {}
    for name, item in moves([int(v) for v in bb], w, h).items():
        m = element_transform._matrix(item, tuple(int(v) for v in bb))
        row = {}
        for label, fn in (("old", old_warp), ("new", new_warp)):
            outs = []
            for hidden in (0, 255):
                layer = image.copy()
                layer[..., 3] = alpha
                layer[alpha == 0, :3] = hidden
                outs.append(fn(np.ascontiguousarray(layer), m, (w, h)))
            got = solid_box(outs[0][..., 3])
            want = np.clip(mapped_box(m, bb), 0, [w, h, w, h])
            if name == "rotate_scale":  # a rotated box's corners are not on the content; keep the leak only
                place = None
            else:
                place = None if got is None else float(np.abs(got - np.round(want)).max())
            vis = (outs[0][..., 3] >= 8) & (outs[1][..., 3] >= 8)
            d = np.abs(outs[0][..., :3].astype(int) - outs[1][..., :3].astype(int)).max(-1)
            leak = float(d[vis].max()) if vis.any() else 0.0
            seen = float((d * outs[0][..., 3] / 255.0)[vis].max()) if vis.any() else 0.0
            row[label] = {"placement_px": place, "leak_levels": leak, "leak_visible_levels": round(seen, 2)}
        out[name] = row
    return out


def main():
    import argparse
    import glob
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "output/blocks/transform/element_warp.json"))
    ap.add_argument("--limit", type=int, default=24)
    a = ap.parse_args()
    v = harness.validation_root()
    cases = []
    for folder in ("chars", "objects"):
        for cut in sorted(glob.glob(str(v / folder / "cases/*/cutout.png"))):
            img = Path(cut).with_name("image.png")
            img = img if img.exists() else Path(cut).with_name("clean.png")
            if img.exists():
                cases.append((folder + "/" + Path(cut).parent.name, img, cut))
    cases = cases[:: max(1, len(cases) // a.limit)][:a.limit]
    rows = {}
    for cid, img, cut in cases:
        src = T.load(img)
        cr = T.load(cut)
        if src.size != cr.size or cr.mode != "RGBA" or src.bits != 8:
            continue
        rgba = T._needs_alpha(src).px if src.mode != "RGBA" else src.px
        s = 512 / max(src.size)  # element moves are local edits; measure at a working size
        if s < 1:
            size = (round(src.size[0] * s), round(src.size[1] * s))
            rgba = T.resize(T.Raster(rgba, "RGBA"), size, filter="box")[0].px
            alpha = T.resize(T.Raster(cr.px[..., 3:].copy(), "L"), size, filter="box")[0].px[..., 0]
        else:
            alpha = cr.px[..., 3]
        rows[cid] = measure(rgba.copy(), alpha.copy())
    summary = {}
    for name in ("mirror", "box_resize", "scale_up", "rotate_scale", "offset"):
        for label in ("old", "new"):
            vals = [r[name][label] for r in rows.values()]
            pl = [x["placement_px"] for x in vals if x["placement_px"] is not None]
            summary[f"{name}:{label}"] = {"placement_px_max": max(pl) if pl else None,
                                          "placement_px_mean": round(float(np.mean(pl)), 3) if pl else None,
                                          "leak_levels_max": max(x["leak_levels"] for x in vals),
                                          "leak_levels_mean": round(float(np.mean([x["leak_levels"] for x in vals])), 2),
                                          "leak_visible_max": max(x["leak_visible_levels"] for x in vals)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"cases": len(rows), "summary": summary, "rows": rows}, indent=1))
    print(json.dumps({"cases": len(rows), "summary": summary}, indent=1))


if __name__ == "__main__":
    main()

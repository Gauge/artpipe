"""Round 13 phase B: deterministic variants of each set image (the flaw is kept by construction; checked per variant).

Variants (files under OUT/ID/, listed in OUT/variants.json with the region of the original each one shows):
  zoom_fK     crop around flaw K (box padded by 35% of its size, at least 25% of the short side), long side 1024
  tile_N      the N-th rectangle of the top 30% of 8x8 tiles ranked by mean(percentile(subject), percentile(edges))
              (the abstraction study's label-free ordering; subject = BiRefNet-lite alpha), native pixels, at most 3
  small       the whole image at 512 px long side (scale)
  mirror      left-right flip (findings are un-mirrored)
  contrast    autocontrast (0.5% clip) and contrast x1.6
  sharp       autocontrast, contrast x1.3 and an unsharp mask (default extra view in votes)
  grey        greyscale
  edges       Canny edges, dark lines on white (structure only)
Per variant and flaw, `keeps` says whether the flaw region is in view (crops: at least 60% of the region inside), and
`flaw_px` the region's short side in pixels as sent; a flaw under 10 px is marked `small` (it may vanish at that scale).

Usage: python -I vision_r13_variants.py --set set.json --out DIR --birefnet model.safetensors [--threads 8]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

HERE = Path(__file__).resolve().parent
GRID = 8
SIDE = 1024


def pct_rank(a: np.ndarray) -> np.ndarray:
    flat = a.ravel(); order = np.argsort(flat, kind="stable")
    r = np.empty(flat.size, np.float32); r[order] = np.arange(flat.size, dtype=np.float32) / max(1, flat.size - 1)
    return r.reshape(a.shape)


def edge_density(grey: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(grey.astype(np.float32))
    mag = np.hypot(gx, gy)
    k = 9; pad = np.pad(mag, k // 2, mode="edge")
    c = np.cumsum(np.cumsum(pad, 0), 1); c = np.pad(c, ((1, 0), (1, 0)))
    h, w = mag.shape
    return (c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]) / (k * k)


def top_rects(subject: np.ndarray, grey: np.ndarray, budget: float = 0.3) -> list[list[float]]:
    """rectangles (0-1) of connected top tiles of mean(rank(subject), rank(edges))."""
    h, w = grey.shape
    centre = np.exp(-(((np.mgrid[0:h, 0:w][1] - w / 2) / (0.35 * w)) ** 2 + ((np.mgrid[0:h, 0:w][0] - h / 2) / (0.35 * h)) ** 2) / 2)
    prio = (pct_rank(subject + 1e-6 * centre) + pct_rank(edge_density(grey) + 1e-6 * centre)) / 2
    ys = np.linspace(0, h, GRID + 1).astype(int); xs = np.linspace(0, w, GRID + 1).astype(int)
    t = np.array([[prio[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean() for j in range(GRID)] for i in range(GRID)])
    k = int(np.ceil(budget * GRID * GRID - 1e-9))
    sel = np.zeros((GRID, GRID), bool)
    for idx in np.argsort(-t.ravel(), kind="stable")[:k]:
        sel[divmod(int(idx), GRID)] = True
    seen = np.zeros_like(sel); rects = []
    for i, j in zip(*np.nonzero(sel)):
        if seen[i, j]:
            continue
        stack = [(i, j)]; seen[i, j] = True; b = [i, j, i, j]
        while stack:
            y, x = stack.pop(); b = [min(b[0], y), min(b[1], x), max(b[2], y), max(b[3], x)]
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < GRID and 0 <= xx < GRID and sel[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True; stack.append((yy, xx))
        area = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
        rects.append((area, [b[1] / GRID, b[0] / GRID, (b[3] + 1) / GRID, (b[2] + 1) / GRID]))
    rects.sort(key=lambda r: -r[0])
    out = []
    for _, r in rects:          # split a rectangle larger than half the image into its halves along the long side
        if (r[2] - r[0]) * (r[3] - r[1]) > 0.5:
            if r[3] - r[1] >= r[2] - r[0]:
                m = (r[1] + r[3]) / 2; out += [[r[0], r[1], r[2], m], [r[0], m, r[2], r[3]]]
            else:
                m = (r[0] + r[2]) / 2; out += [[r[0], r[1], m, r[3]], [m, r[1], r[2], r[3]]]
        else:
            out.append(r)
    return out[:3]


def flaw_crop(region, w: int, h: int, pad: float = 0.35, min_frac: float = 0.25) -> list[float]:
    x0, y0, x1, y1 = region
    bw, bh = (x1 - x0), (y1 - y0)
    side_min = min_frac * min(w, h)
    cw = max(bw * w * (1 + 2 * pad), side_min) / w; ch = max(bh * h * (1 + 2 * pad), side_min) / h
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cw, ch = min(cw, 1.0), min(ch, 1.0)
    nx0 = min(max(0.0, cx - cw / 2), 1 - cw); ny0 = min(max(0.0, cy - ch / 2), 1 - ch)
    return [round(nx0, 4), round(ny0, 4), round(nx0 + cw, 4), round(ny0 + ch, 4)]


def inside(region, crop) -> float:
    x0, y0, x1, y1 = max(region[0], crop[0]), max(region[1], crop[1]), min(region[2], crop[2]), min(region[3], crop[3])
    a = max(0.0, x1 - x0) * max(0.0, y1 - y0); ar = (region[2] - region[0]) * (region[3] - region[1])
    return a / ar if ar > 0 else 0.0


def sent_px(region, crop, saved: tuple[int, int], side: int) -> float:
    """short side of the flaw region in pixels as the model receives it: the saved view (`saved` = its size, showing `crop`
    of the original) is only ever shrunk to fit `side` (vision_r13.data_url uses thumbnail)."""
    s = min(1.0, side / max(saved))
    fx = (region[2] - region[0]) / max(1e-6, crop[2] - crop[0]); fy = (region[3] - region[1]) / max(1e-6, crop[3] - crop[1])
    return min(min(fx, 1.0) * saved[0], min(fy, 1.0) * saved[1]) * s


def edges_view(img: Image.Image) -> Image.Image:
    g = ImageOps.grayscale(img)
    e = g.filter(ImageFilter.FIND_EDGES)
    e = ImageOps.autocontrast(e, cutoff=1)
    return ImageOps.invert(e.point(lambda v: 255 if v > 40 else int(v * 255 / 40 * 0.5)))


def make(entry: dict, out: Path, subject: np.ndarray | None) -> list[dict]:
    img = Image.open(entry["path"]).convert("RGB")
    w, h = img.size
    d = out / entry["id"]; d.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(name, im, region, mirror=False, side=SIDE, kind="deterministic"):
        p = d / f"{name}.png"
        if not p.exists():
            im.save(p)
        keeps = []
        for f in entry["flaws"]:
            fr = inside(f["region"], region)
            px = sent_px(f["region"], region, im.size, side)
            keeps.append({"in_view": round(float(fr), 2), "flaw_px": round(float(px), 1), "keeps": bool(fr >= 0.6 and px >= 10), "small": bool(px < 10)})
        rows.append({"item": entry["id"], "variant": name, "kind": kind, "path": str(p), "region": region, "mirror": mirror, "side": side, "flaws": keeps})

    for k, f in enumerate(entry["flaws"]):
        c = flaw_crop(f["region"], w, h)
        crop = img.crop((int(c[0] * w), int(c[1] * h), int(c[2] * w), int(c[3] * h)))
        s = SIDE / max(crop.size)
        add(f"zoom_f{k}", crop.resize((max(1, round(crop.size[0] * s)), max(1, round(crop.size[1] * s))), Image.LANCZOS), c)
    if subject is not None:
        grey = np.asarray(ImageOps.grayscale(img.resize((384 * w // max(w, h), 384 * h // max(w, h)))), np.float32) / 255
        sub = np.asarray(Image.fromarray((subject * 255).astype(np.uint8)).resize(grey.shape[::-1]), np.float32) / 255
        for n, r in enumerate(top_rects(sub, grey)):
            crop = img.crop((int(r[0] * w), int(r[1] * h), int(r[2] * w), int(r[3] * h)))
            add(f"tile_{n + 1}", crop, r, side=SIDE)
    small = img.copy(); small.thumbnail((512, 512), Image.LANCZOS)
    add("small", small, [0, 0, 1, 1], side=512)
    add("mirror", ImageOps.mirror(img), [0, 0, 1, 1], mirror=True)
    add("contrast", ImageEnhance.Contrast(ImageOps.autocontrast(img, cutoff=0.5)).enhance(1.6), [0, 0, 1, 1])
    add("sharp", sharp_view(img), [0, 0, 1, 1])
    add("grey", ImageOps.grayscale(img).convert("RGB"), [0, 0, 1, 1])
    add("edges", edges_view(img).convert("RGB"), [0, 0, 1, 1])
    return rows


def sharp_view(img: Image.Image) -> Image.Image:
    """default extra view: autocontrast (0.5% clip), contrast x1.3, then unsharp mask at the send scale."""
    im = ImageEnhance.Contrast(ImageOps.autocontrast(img, cutoff=0.5)).enhance(1.3)
    radius = max(1.0, 1.5 * max(img.size) / SIDE)
    return im.filter(ImageFilter.UnsharpMask(radius=radius, percent=120, threshold=2))


def subjects(paths: list[str], weights: str, threads: int) -> dict:
    import torch
    torch.set_num_threads(threads)
    sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
    from cutout_models import load_predictor
    pred, _ = load_predictor("birefnet", Path(weights), device="cpu")
    out = {}
    for p in paths:
        out[p] = pred(np.asarray(Image.open(p).convert("RGB")))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--birefnet"); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    rows = json.loads(Path(a.set).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cache = out / "subject_cache"; cache.mkdir(exist_ok=True)
    need = [e["path"] for e in rows if not (cache / f"{e['id']}.npy").exists()]
    if need and a.birefnet:
        got = subjects(need, a.birefnet, a.threads)
        for e in rows:
            if e["path"] in got:
                m = got[e["path"]]; s = 384 / max(m.shape)
                small = Image.fromarray((m * 255).astype(np.uint8)).resize((max(1, round(m.shape[1] * s)), max(1, round(m.shape[0] * s))))
                np.save(cache / f"{e['id']}.npy", np.asarray(small, np.float32) / 255)
    allv = []
    for e in rows:
        f = cache / f"{e['id']}.npy"
        allv += make(e, out, np.load(f) if f.exists() else None)
    (out / "variants.json").write_text(json.dumps(allv, indent=1))
    kept = [k["keeps"] for v in allv for k in v["flaws"]]
    print(json.dumps({"images": len(rows), "variants": len(allv), "flaw_views": len(kept), "flaw_kept": sum(kept)}))


if __name__ == "__main__":
    main()

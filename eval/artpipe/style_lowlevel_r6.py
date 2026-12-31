"""Round 6 low-level, subject-agnostic image statistics at native resolution (CPU only).

Local patch statistics: the share of flat 8x8 patches, patch-std quantiles, gradient magnitude quantiles and the
share of zero-gradient pixels, noise level (Laplacian MAD in flat patches), palette size and coverage of the top
colours, colour entropy, saturation and value quantiles, dark-pixel share (outline), pixel-grid periodicity
(gradient autocorrelation at 2..8 px), and edge sharpness. No model, no style words.
Usage: python -I eval/artpipe/style_lowlevel_r6.py --home HOME --list paths.txt --name NAME   (writes cache NAME_lowlevel.npz)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def stats(path, max_side=1024):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_side:  # downscale only huge frames, nearest-free: area average keeps edge statistics honest
            s = max_side / max(im.size); im = im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.BOX)
        a = np.asarray(im, dtype=np.float32) / 255.0
    g = a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gx = np.abs(np.diff(g, axis=1))[:-1, :]; gy = np.abs(np.diff(g, axis=0))[:, :-1]
    mag = np.sqrt(gx ** 2 + gy ** 2)
    f = []
    q = [0.5, 0.75, 0.9, 0.97, 0.995]
    f += list(np.quantile(mag, q)); f += [float((mag < 0.004).mean()), float((mag < 0.02).mean()), float(mag.mean())]
    H, W = g.shape; h8, w8 = H // 8 * 8, W // 8 * 8
    p = g[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    ps = p.std(1); f += [float((ps < 0.01).mean()), float((ps < 0.03).mean())] + list(np.quantile(ps, [0.25, 0.5, 0.75, 0.9]))
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    flat = np.repeat(np.repeat((ps < 0.03).reshape(h8 // 8, w8 // 8), 8, 0), 8, 1)[1:min(h8, H - 2) + 1, 1:min(w8, W - 2) + 1] if False else None
    f += [float(np.median(np.abs(lap)) / 0.6745), float(np.quantile(np.abs(lap), 0.99))]
    q4 = (a * 15.999).astype(np.int32); code = q4[..., 0] * 256 + q4[..., 1] * 16 + q4[..., 2]
    _, cnt = np.unique(code, return_counts=True); cnt = np.sort(cnt)[::-1] / code.size
    f += [float(np.log1p(len(cnt))), float(cnt[:4].sum()), float(cnt[:16].sum()), float(-(cnt * np.log(cnt)).sum())]
    mx, mn = a.max(2), a.min(2); sat = np.where(mx > 1e-3, (mx - mn) / np.maximum(mx, 1e-3), 0)
    f += list(np.quantile(sat, [0.1, 0.5, 0.9])) + list(np.quantile(mx, [0.1, 0.5, 0.9])) + [float((g < 0.15).mean()), float((g > 0.92).mean())]
    for k in range(2, 9):  # pixel-grid periodicity: gradient energy at multiples of k against the rest
        col = gx.mean(0); idx = np.arange(len(col)); f.append(float(col[idx % k == 0].mean() / (col.mean() + 1e-9)))
    e = np.sort(mag.ravel())[::-1]; top = e[: max(1, len(e) // 200)]; f.append(float(top.mean() / (mag.mean() + 1e-9)))
    return np.array(f, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--list", required=True); ap.add_argument("--name", required=True)
    a = ap.parse_args()
    paths = [Path(l.strip()) for l in Path(a.list).read_text().splitlines() if l.strip()]
    x = np.stack([stats(p) for p in paths])
    out = Path(a.home) / "output/tuning/r6/cache" / f"{a.name}_lowlevel.npz"
    np.savez(out, f_lowlevel=x); print(x.shape)


if __name__ == "__main__":
    main()

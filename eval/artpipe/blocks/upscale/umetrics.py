"""Measures for the upscale block bench. Pure numpy and cv2; every function reads uint8 RGBA arrays.

Notation: `lr` is the input (h, w, 4), `out` the output (H, W, 4), `s` the scale (out = lr * s, whole numbers in the
bench), `ref` the premultiplied Lanczos upscale of `lr` (a deterministic reference for structure, never a target
for detail). Deciding measures compare the output with its own input (consistency), with that reference
(sharpness, overshoot, seams) or with the output's own statistics (flat regions, pixel cells). Similarity to
the pre-downscale original is reported as advisory facts only: a learned upscaler may legitimately differ.
"""
from __future__ import annotations

import cv2
import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], np.float32)


# ---------------------------------------------------------------- references

def premult(rgba):
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return np.concatenate([rgba[..., :3].astype(np.float32) * a, rgba[..., 3:4].astype(np.float32)], -1)


def unpremult(pm):
    a = np.clip(pm[..., 3:4], 0, 255)
    rgb = np.where(a > 0, pm[..., :3] * 255.0 / np.maximum(a, 1e-6), 0.0)
    return np.clip(np.rint(np.concatenate([rgb, a], -1)), 0, 255).astype(np.uint8)


def resize_rgba(rgba, size, interp=cv2.INTER_LANCZOS4):
    """Premultiplied resize of uint8 RGBA to size (W, H)."""
    return unpremult(cv2.resize(premult(rgba), size, interpolation=interp))


def area_down(rgba, s):
    """Premultiplied area downscale by whole factor s (rgba shape divisible by s)."""
    h, w = rgba.shape[:2]
    return unpremult(cv2.resize(premult(rgba), (w // s, h // s), interpolation=cv2.INTER_AREA))


def lanczos_ref(lr, s):
    """The deterministic Lanczos upscale, by the block's own CPU engine."""
    from PIL import Image
    import upscale
    h, w = lr.shape[:2]
    return np.asarray(upscale.resample(Image.fromarray(lr, "RGBA"), (w * s, h * s), "lanczos"))


GREY = (128, 128, 128)


def flat(rgba):
    """RGBA -> float RGB composited over mid grey: colour measures never read colour hidden under alpha."""
    return composite(rgba, GREY)


def luma(rgba):
    return flat(rgba) @ LUMA


def composite(rgba, bg):
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return rgba[..., :3].astype(np.float32) * a + np.asarray(bg, np.float32) * (1 - a)


# ---------------------------------------------------------------- deciding measures

def size_error(out, expect_hw):
    """Largest side error in pixels (0 when the output has exactly the asked size)."""
    return int(max(abs(out.shape[0] - expect_hw[0]), abs(out.shape[1] - expect_hw[1])))


def sharpness_ratio(out, ref):
    """Mean Sobel gradient energy of the output luma over that of the Lanczos reference (>= 1: at least as sharp)."""
    def energy(rgba):
        y = flat(rgba) @ LUMA
        gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.sqrt(gx * gx + gy * gy).mean())
    e_ref, e_out = energy(ref), energy(out)
    return 1.0 if e_ref < 0.05 else e_out / e_ref


def overshoot_share(out, lr, s, band=12.0):
    """Share of output pixels more than `band` levels outside the min..max of their 3x3 source neighbourhood
    (per colour channel). Ringing and halos from sharpening sit just outside the local range; plain edges never do."""
    k = np.ones((3, 3), np.uint8)
    src = np.clip(np.rint(flat(lr)), 0, 255).astype(np.uint8)
    hi = np.repeat(np.repeat(cv2.dilate(src, k), s, 0), s, 1).astype(np.float32)
    lo = np.repeat(np.repeat(cv2.erode(src, k), s, 0), s, 1).astype(np.float32)
    o = flat(out)
    over = np.maximum(np.maximum(o - hi, lo - o), 0).max(-1)
    return float((over > band).mean())


SEAM_NEAR, SEAM_FAR = 4, 20  # output pixels: plateau windows start 4 px from the line and end 20 px away


def tile_seam(out, ref, lines):
    """Largest step of the output-minus-reference colour across a known tile boundary, in levels, over the same
    step half a tile away (the baseline for that content). `lines` is ([x, ...], [y, ...]) in output pixels:
    where tiled passes meet. None when the output was not tiled.

    d = mean colour of (out - ref) over opaque pixels. A seam shifts d by a constant along the whole boundary:
    the step across a line is the median over every row of (mean d from 4 to 20 px right of the line) minus
    (the same on the left). Sharpening or invented detail changes d too, but its sign varies along the line, so
    the median cancels it; a seam does not cancel. Rows are measured the same way."""
    vx, vy = lines
    if not vx and not vy:
        return None
    d = (flat(out) - flat(ref)).mean(-1)
    v = (np.minimum(out[..., 3], ref[..., 3]) > 250).astype(np.float64)
    best = 0.0
    for dd, vv, xs, ys in ((d, v, sorted(vx), sorted(vy)), (d.T, v.T, sorted(vy), sorted(vx))):
        cuts = [0] + [y for y in ys if 0 < y < dd.shape[0]] + [dd.shape[0]]
        for i, x in enumerate(xs):
            nxt = xs[i + 1] if i + 1 < len(xs) else dd.shape[1]
            prev = xs[i - 1] if i else 0
            pitch = max(nxt - x, x - prev, 2 * SEAM_FAR + 2)
            for r0, r1 in zip(cuts[:-1], cuts[1:]):  # a seam runs along one tile, so each tile row counts alone
                there = _line_step(dd[r0:r1], vv[r0:r1], x)
                base = [_line_step(dd[r0:r1], vv[r0:r1], int(x + k * pitch / 2)) for k in (1, -1)]
                base = [abs(b) for b in base if b is not None]
                if there is not None:
                    best = max(best, abs(there) - (min(base) if base else 0.0))
    return best


def _line_step(d, v, x, near=SEAM_NEAR, far=SEAM_FAR):
    h, w = d.shape
    if x - far < 0 or x + far > w or h < 8:
        return None

    def mean(lo, hi):
        n = v[:, lo:hi].sum(1)
        m = (d[:, lo:hi] * v[:, lo:hi]).sum(1) / np.maximum(n, 1)
        return np.where(n >= 0.5 * (hi - lo), m, np.nan)

    step = mean(x + near, x + far) - mean(x - far, x - near)
    if np.isfinite(step).mean() < 0.3:
        return None
    return float(np.nanmedian(step))


def seam_lines(tiles, W, H):
    """Seam positions (x list, y list) from a tiled run's tiles.json: the middle of each overlap."""
    def mid(starts, ends, limit):
        out = []
        for a in sorted({s for s in starts if s > 0}):
            c = min((e for e in ends if e > a), default=a)
            if c < limit:
                out.append((a + c) // 2)
        return out
    boxes = [t["target"] for t in tiles]
    return (mid([b[0] for b in boxes], [b[2] for b in boxes], W), mid([b[1] for b in boxes], [b[3] for b in boxes], H))


def _blur_rgb(rgb, sigma):
    return cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), sigma)


def colour_shift(out, lr, s):
    """Largest per-channel difference of mean colour between the output shrunk back to the input size and the
    input, in levels, weighted by alpha. A faithful upscale keeps the image's overall colour."""
    down = area_down(out, s)
    w = lr[..., 3].astype(np.float32) / 255.0
    if w.sum() < 1:
        return 0.0
    a = (down[..., :3].astype(np.float32) * w[..., None]).sum((0, 1)) / w.sum()
    b = (lr[..., :3].astype(np.float32) * w[..., None]).sum((0, 1)) / w.sum()
    return float(np.abs(a - b).max())


def content_drift(out, lr, s, block=16):
    """Largest local disagreement, in levels, between the output shrunk back to the input size and the input:
    mean absolute error over `block` x `block` source-pixel windows after a 1 px blur, alpha weighted.
    Moved, replaced or invented content raises one window far above the rest; sharper edges do not."""
    down = area_down(out, s)
    a = _blur_rgb(flat(down), 1.0)
    b = _blur_rgb(flat(lr), 1.0)
    err = np.abs(a - b).mean(-1)
    kern = min(block, err.shape[0], err.shape[1])
    box = cv2.boxFilter(err, -1, (kern, kern), normalize=True, borderType=cv2.BORDER_REPLICATE)
    return float(box.max())


def flat_mask(lr, std_max=2.0):
    """Source pixels whose 3x3 neighbourhood varies by at most `std_max` levels, eroded once, and opaque."""
    f = flat(lr)
    mean = cv2.blur(f, (3, 3))
    var = cv2.blur(f * f, (3, 3)) - mean * mean
    ok = (np.sqrt(np.maximum(var, 0)).max(-1) <= std_max) & (lr[..., 3] > 250)
    return cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def flat_noise(out, lr, s, min_share=0.02):
    """Texture the output draws on regions that are flat in the input: 95th percentile of the local RMS of the
    high-pass residual (luma minus its 2 px blur, 5x5 window), over the flat area. None when under `min_share`
    of the image is flat."""
    m = flat_mask(lr)
    if m.mean() < min_share:
        return None
    big = np.repeat(np.repeat(m, s, 0), s, 1)
    big = cv2.erode(big.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if big.sum() < 500:
        return None
    y = flat(out) @ LUMA
    r = y - cv2.GaussianBlur(y, (0, 0), 2.0)
    rms = np.sqrt(np.maximum(cv2.blur(r * r, (5, 5)), 0))
    return float(np.percentile(rms[big], 95))


def blockiness(out, ref, s):
    """Share of s x s source cells that the output fills with one colour although the reference varies inside
    them (more than 3 levels). Nearest-neighbour and mosaic output of continuous-tone images fills them whole."""
    H, W = out.shape[:2]
    h, w = H // s, W // s
    def spread(a):
        a = np.rint(flat(a)).astype(np.int16)
        c = a[: h * s, : w * s].reshape(h, s, w, s, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, s * s, 3)
        return (c.max(2) - c.min(2)).max(-1)
    vary = spread(ref) > 3
    if vary.sum() < 20:
        return None
    return float((spread(out)[vary] == 0).mean())


def alpha_error(out, ref_alpha):
    """Mean absolute alpha error against the resampled source alpha, in levels."""
    return float(np.abs(out[..., 3].astype(np.float32) - ref_alpha.astype(np.float32)).mean())


def alpha_shift(out, ref_alpha):
    """Centroid shift of the alpha mass in output pixels (larger of x and y)."""
    def centre(a):
        a = a.astype(np.float64)
        t = a.sum()
        if t <= 0:
            return np.zeros(2)
        yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
        return np.array([(a * xx).sum() / t, (a * yy).sum() / t])
    return float(np.abs(centre(out[..., 3]) - centre(ref_alpha)).max())


def _lab(rgb):
    """float RGB 0..255 (H, W, 3) -> float32 CIELAB with L in 0..100."""
    u8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2Lab).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32) - np.array([0, 128, 128], np.float32)


def hidden_leak(out_a, out_b, bgs=((255, 255, 255), (0, 0, 0), (200, 40, 200))):
    """Colour that hidden pixels leak into the result: the same cutout was upscaled twice, once with the colour
    under alpha 0 set to black and once to the old backdrop. Both outputs are composited on three backdrops and
    compared; the 99.9th percentile of CIEDE76 over visible pixels (worst backdrop) is the leak. An engine that
    ignores hidden colour (premultiplied resampling, or colour grown in from the edge) gives exactly 0."""
    if out_a.shape != out_b.shape:
        return 99.0
    vis = (out_a[..., 3] > 0) | (out_b[..., 3] > 0)
    if not vis.any():
        return 0.0
    worst = 0.0
    for bg in bgs:
        de = np.sqrt(((_lab(composite(out_a, bg)) - _lab(composite(out_b, bg))) ** 2).sum(-1))
        worst = max(worst, float(np.percentile(de[vis], 99.9)))
    return worst


def cell_stats(out, lr, s):
    """Pixel-art cells: share of output pixels whose colour is not in the input's colour set, and share of s x s
    cells holding more than one colour (smeared edges)."""
    h, w = lr.shape[:2]
    vis = out[..., 3] > 0
    keyed = lambda a: (a[..., 0].astype(np.int64) << 16) | (a[..., 1].astype(np.int64) << 8) | a[..., 2].astype(np.int64)
    pal = np.unique(keyed(lr)[lr[..., 3] > 0])
    new = ~np.isin(keyed(out), pal) & vis
    new_share = float(new.sum() / max(1, vis.sum()))
    k = keyed(out) | (out[..., 3].astype(np.int64) << 24)
    cells = k.reshape(h, s, w, s).transpose(0, 2, 1, 3).reshape(h, w, s * s)
    multi = (cells.max(-1) != cells.min(-1)).mean()
    return new_share, float(multi)


# ---------------------------------------------------------------- advisory facts

def halo_excess(out, truth, k=7, tol=12.0, edge=32.0):
    """Share of pixels near edges that lie outside the original's own local range: more than `tol` levels above
    the maximum or below the minimum of the original's k x k neighbourhood (per colour channel, over mid grey).
    The share is over the edge zone (where that range is at least `edge` levels, dilated by the window), so the
    amount of flat area or empty cutout does not dilute it. A halo the original does not have lies outside the
    range; detail the original has lies inside it. Reads the known answer, so it applies only where one exists."""
    ker = np.ones((k, k), np.uint8)
    t = np.clip(np.rint(flat(truth)), 0, 255).astype(np.uint8)
    hi = cv2.dilate(t, ker).astype(np.float32)
    lo = cv2.erode(t, ker).astype(np.float32)
    zone = cv2.dilate(((hi - lo).max(-1) >= edge).astype(np.uint8), ker).astype(bool)
    if not zone.any():
        return 0.0
    o = flat(out)
    over = np.maximum(np.maximum(o - hi, lo - o) - tol, 0).max(-1) > 0
    return float((over & zone).sum() / zone.sum())


FIDELITY_DB, FIDELITY_VGG = 1.0, 0.08  # one unit of fidelity_loss: 1 dB of PSNR lost, or 0.08 more VGG feature distance


def fidelity(out, truth, base, vgg):
    """Known-answer fidelity of `out` against the Lanczos output `base` (both measured against `truth`).
    `vgg(a_rgb, ref_rgb)` is the perceptual distance. Returns the facts and the deciding loss:
    max(PSNR lost / 1 dB, distance gained / 0.08), floored at 0. Lanczos itself scores 0; better than Lanczos scores 0."""
    p_out, p_base = psnr(out, truth), psnr(base, truth)
    tf, of, bf = (np.clip(np.rint(flat(a)), 0, 255).astype(np.uint8) for a in (truth, out, base))
    d_out, d_base = vgg(of, tf), vgg(bf, tf)
    loss = max((p_base - p_out) / FIDELITY_DB, (d_out - d_base) / FIDELITY_VGG, 0.0)
    return {"psnr_gain": p_out - p_base, "vgg_ratio": d_out / max(d_base, 1e-9), "vgg_truth": d_out, "loss": loss}


def psnr(out, truth):
    a = out[..., :3].astype(np.float64)
    b = truth[..., :3].astype(np.float64)
    w = (truth[..., 3] > 0)
    mse = ((a - b) ** 2).mean(-1)[w].mean() if w.any() else 0.0
    return 99.0 if mse <= 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim(out, truth):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(luma(out), luma(truth), data_range=255.0))


def wrap_step(out, ref):
    """Periodic tiles: the output's step across its wrap edge minus the reference's, in levels (mean over both axes)."""
    def wrap(a):
        f = a[..., :3].astype(np.float32)
        return 0.5 * (np.abs(f[:, 0] - f[:, -1]).mean() + np.abs(f[0] - f[-1]).mean())
    return float(wrap(out) - wrap(ref))

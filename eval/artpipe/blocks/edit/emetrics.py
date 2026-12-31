"""Measures for the edit block bench. Pure numpy and cv2; every function reads uint8 RGBA arrays.

`inp` is the input, `out` the edited output (same size when the engine keeps size), `reg` the region dict from
`ecases.regions` (bool masks at the input size). Deciding measures compare the output with its own input outside the
region the instruction names (preservation), and read the named region for the instruction itself. Similarity to the
deterministic ideal edit is advisory: a generative engine may legitimately differ from it.
"""
from __future__ import annotations

import cv2
import numpy as np

import ecases

GREY = (128, 128, 128)
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
MIN_PIXELS = 400       # a region measure needs at least this many pixels
CHANGED_LEVELS = 32    # a pixel counts as changed when any channel moves by more than this


_CACHE: dict = {}


def _memo(name, arr, fn):
    """One derived array per (name, input array): scoring one output reads each derivation several times."""
    key = (name, id(arr))
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is arr:
        return hit[1]
    if len(_CACHE) > 64:
        _CACHE.clear()
    val = fn(arr)
    _CACHE[key] = (arr, val)
    return val


def _composite(rgba: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    return rgba[..., :3].astype(np.float32) * a + np.asarray(GREY, np.float32) * (1 - a)


def composite(rgba: np.ndarray) -> np.ndarray:
    """RGBA -> float RGB over mid grey: colour hidden under alpha 0 is never read."""
    return _memo("c", rgba, _composite)


def lab(rgba: np.ndarray) -> np.ndarray:
    return _memo("lab", rgba, lambda x: cv2.cvtColor(np.clip(composite(x) / 255.0, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab))


def luma(rgba: np.ndarray) -> np.ndarray:
    return _memo("y", rgba, lambda x: (composite(x) @ LUMA).astype(np.float32))


# ---------------------------------------------------------------- deciding: file facts

def size_error(inp: np.ndarray, out: np.ndarray) -> int:
    return int(max(abs(out.shape[0] - inp.shape[0]), abs(out.shape[1] - inp.shape[1])))


def alpha_error(inp: np.ndarray, out: np.ndarray) -> float:
    """Mean absolute alpha difference over the image, in levels (an opaque input must stay opaque)."""
    return float(np.abs(out[..., 3].astype(np.float32) - inp[..., 3].astype(np.float32)).mean())


# ---------------------------------------------------------------- deciding: preservation outside the region

def changed_share(inp, out, region) -> float | None:
    """Share of `region` covered by changed areas: pixels where any channel moved by > CHANGED_LEVELS, after an
    opening that drops lines thinner than 5 px (a re-drawn edge is a line-weight matter, not a changed area)."""
    if region.sum() < MIN_PIXELS:
        return None
    d = np.abs(composite(inp) - composite(out)).max(-1)
    changed = cv2.morphologyEx((d > CHANGED_LEVELS).astype(np.uint8), cv2.MORPH_OPEN, ecases._disc(2)).astype(bool)
    return float(changed[region].mean())


def mean_de(inp, out, region) -> float | None:
    """Mean CIE76 colour difference over `region`."""
    if region.sum() < MIN_PIXELS:
        return None
    d = np.sqrt(((lab(inp) - lab(out)) ** 2).sum(-1))
    return float(d[region].mean())


def structure_loss(inp, out, region) -> float | None:
    """1 - mean SSIM of the luma over `region`: geometry, detail and line placement."""
    if region.sum() < MIN_PIXELS:
        return None
    a, b = luma(inp), luma(out)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(x):
        return cv2.GaussianBlur(x, (0, 0), 1.5)
    mu_a, mu_b = blur(a), blur(b)
    saa, sbb, sab = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    ssim = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    inner = ecases.erode(region, 3)
    if inner.sum() < MIN_PIXELS:
        inner = region
    return float(1.0 - ssim[inner].mean())


def palette_drift(inp, out, region) -> float | None:
    """Largest per-channel Wasserstein distance between the Lab values of `region` before and after (Lab units).

    A distribution distance, so a small shift of pixels costs little and a global tone, saturation or palette
    change costs its size."""
    if region.sum() < MIN_PIXELS:
        return None
    worst = 0.0
    for ch, lo, hi in ((0, 0.0, 100.0), (1, -128.0, 127.0), (2, -128.0, 127.0)):
        a = np.sort(lab(inp)[..., ch][region])
        b = np.sort(lab(out)[..., ch][region])
        worst = max(worst, float(np.abs(a - b).mean()))
    return worst


def edge_energy_dev(inp, out, region) -> float | None:
    """|log2| of the output's strong-edge gradient over the input's, over `region`: sharpness (blur, halos).

    The 95th percentile of the Sobel magnitude, so grain and faint texture do not move it."""
    inner = ecases.erode(region, 3)
    if inner.sum() < MIN_PIXELS:
        return None

    def energy(x):
        y = luma(x)
        g = np.hypot(cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3))
        return float(np.percentile(g[inner], 95))
    e_in, e_out = energy(inp), energy(out)
    if e_in < 20.0:
        return None
    return float(abs(np.log2(max(e_out, 1e-3) / e_in)))


def line_weight_dev(inp, out, region) -> float | None:
    """|log2| of the output's thin dark-line pixel count over the input's, over `region`: lines drawn thicker or thinner.

    A pixel is line ink when a 7 px black top-hat (closing minus image) is above 25 levels: dark features narrower
    than 7 px."""
    inner = ecases.erode(region, 3)
    if inner.sum() < MIN_PIXELS:
        return None
    k = ecases._disc(3)

    def ink(x):
        y = luma(x)
        return float(((cv2.morphologyEx(y, cv2.MORPH_BLACKHAT, k)) > 25)[inner].sum())
    n_in, n_out = ink(inp), ink(out)
    if n_in < 300:
        return None
    return float(abs(np.log2(max(n_out, 1.0) / n_in)))


def _highpass(y):
    return y - cv2.GaussianBlur(y, (0, 0), 1.0)


def flat_noise(inp, out, region) -> float | None:
    """Noise energy added where the input is flat (levels): grain, speckle, banding."""
    y_in, y_out = luma(inp), luma(out)
    mean = cv2.blur(y_in, (5, 5))
    var = cv2.blur(y_in * y_in, (5, 5)) - mean * mean
    flat = (var < 4.0) & ecases.erode(region, 3)
    if flat.sum() < MIN_PIXELS:
        return None
    n_in = float(_highpass(y_in)[flat].std())
    n_out = float(_highpass(y_out)[flat].std())
    return float(np.sqrt(max(0.0, n_out ** 2 - n_in ** 2)))


def blockiness(inp, out, region) -> float | None:
    """Excess step across an 8-pixel grid in the output, over the input's (levels): block artefacts."""
    if region.sum() < MIN_PIXELS:
        return None

    def grid_excess(x):
        y = luma(x)
        dx = np.abs(np.diff(y, axis=1))[:, :-1]
        dy = np.abs(np.diff(y, axis=0))[:-1, :]
        mx = region[:, :-2] & region[:, 1:-1]
        my = region[:-2, :] & region[1:-1, :]
        cols = (np.arange(dx.shape[1]) % 8) == 7
        rows = (np.arange(dy.shape[0]) % 8) == 7
        sel = []
        for d, m, edge, axis in ((dx, mx, cols, 1), (dy, my, rows, 0)):
            e = edge[None, :] if axis == 1 else edge[:, None]
            on = d[m & e]
            off = d[m & ~e]
            if len(on) and len(off):
                sel.append(on.mean() - off.mean())
        return float(np.mean(sel)) if sel else 0.0
    return float(grid_excess(out) - grid_excess(inp))


# ---------------------------------------------------------------- deciding: the instruction

def hue_hit(out, region, name, min_sat=ecases.HIT_SAT, min_val=ecases.HIT_VAL) -> float | None:
    """Share of `region` pixels whose output colour is the named hue (within HIT_HALF degrees, visibly chromatic)."""
    if region.sum() < 100:
        return None
    h, s, v = ecases.hsv(np.clip(composite(out), 0, 255).astype(np.uint8))
    hit = (ecases.hue_dist(h, ecases.HUE_CENTRE[name]) <= ecases.HIT_HALF) & (s >= min_sat) & (v >= min_val)
    return float(hit[region].mean())


def flat_std(out, region) -> float | None:
    """Mean per-channel standard deviation over the region: a flat solid colour has none."""
    if region.sum() < 100:
        return None
    px = composite(out)[region]
    return float(px.std(0).mean())


# ---------------------------------------------------------------- advisory facts

def psnr(a, b) -> float:
    mse = float(((composite(a) - composite(b)) ** 2).mean())
    return 99.0 if mse < 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim_luma(a, b) -> float:
    return 1.0 - structure_loss(a, b, np.ones(a.shape[:2], bool))

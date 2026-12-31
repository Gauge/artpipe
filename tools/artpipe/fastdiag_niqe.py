"""NIQE against published pristine statistics, using two patch scales."""
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def _parameters():
    import numpy as np
    from scipy.special import gamma

    path = Path(__file__).resolve().parents[2] / "workflows/artpipe/tuning/fastdiag_niqe.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    alpha = np.arange(0.2, 10.001, 0.001)
    inverse = 1 / alpha
    r = gamma(2 * inverse) ** 2 / (gamma(inverse) * gamma(3 * inverse))
    scales = np.sqrt(gamma(inverse) / gamma(3 * inverse))
    return (np.asarray(d["mu_pris_param"]).ravel(), np.asarray(d["cov_pris_param"]),
            np.asarray(d["gaussian_window"]), alpha, r, scales)


def _features(samples, alpha, r, scales):
    import numpy as np

    squares = samples ** 2
    left = samples < 0
    right = samples > 0
    low = np.sqrt(np.sum(squares * left, axis=1) / np.maximum(1, left.sum(axis=1)))
    high = np.sqrt(np.sum(squares * right, axis=1) / np.maximum(1, right.sum(axis=1)))
    skew = low / np.maximum(high, 1e-9)
    skew2, skew3 = skew ** 2, skew ** 3
    ratio = np.mean(np.abs(samples), axis=1) ** 2 / np.maximum(1e-9, squares.mean(axis=1))
    target = ratio * (skew3 + 1) * (skew + 1) / (skew2 + 1) ** 2
    best = np.argmin(np.abs(target[:, None] - r[None]), axis=1)
    return alpha[best], low * scales[best], high * scales[best]


def niqe(grey):
    import cv2
    import numpy as np
    from scipy.special import gamma

    h, w = grey.shape
    f = min(1.0, 512 / max(w, h))
    sw, sh = round(w * f), round(h * f)
    if min(sw, sh) < 96 or (sw // 96) * (sh // 96) < 2:
        return None
    view = cv2.resize(grey.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    cols, rows = sw // 96, sh // 96
    view = np.rint(view[:rows * 96, :cols * 96])
    mu_pristine, cov_pristine, window, alpha, r, scales = _parameters()
    features = []
    for side in (96, 48):
        mean = cv2.filter2D(view, -1, window, borderType=cv2.BORDER_REPLICATE)
        second = cv2.filter2D(view * view, -1, window, borderType=cv2.BORDER_REPLICATE)
        mscn = (view - mean) / (np.sqrt(np.maximum(0, second - mean ** 2)) + 1)
        patches = mscn.reshape(rows, side, cols, side).transpose(0, 2, 1, 3).reshape(-1, side, side)
        k, lo, hi = _features(patches.reshape(-1, side * side), alpha, r, scales)
        scale_features = [k, (lo + hi) / 2]
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            pair = patches * np.roll(patches, (dy, dx), axis=(1, 2))
            k, lo, hi = _features(pair.reshape(-1, side * side), alpha, r, scales)
            shift = (hi - lo) * gamma(2 / k) / gamma(1 / k)
            scale_features += [k, shift, lo, hi]
        features.extend(scale_features)
        if side == 96:
            view = cv2.resize(view, (cols * 48, rows * 48), interpolation=cv2.INTER_CUBIC)
    samples = np.stack(features, axis=1)
    difference = samples.mean(0) - mu_pristine
    shared_covariance = (np.cov(samples, rowvar=False) + cov_pristine) / 2
    return float(np.sqrt(max(0, difference @ np.linalg.pinv(shared_covariance, hermitian=True) @ difference)))

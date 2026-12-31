"""Shared helpers for the round-6 style/consistency measures: feature loading, transforms, pair and set rules."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe")); sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_encoders as se  # noqa: E402


def unit(x):
    return se._unit(x)


def load(home):
    """-> exemplar rows, held-out rows, dict name -> (186, d) features (exemplars first)."""
    home = Path(home)
    rows, _ = se._images(home / "data/artpipe/civitai/style_exemplars/manifest.json")
    h_rows, h_paths = se._held_out(home, ["objects", "scenes", "chars"], {r["style"] for r in rows})
    feats = {}
    for f in sorted((home / "output/tuning/style_encoder_cache").glob("*_186.npz")):
        with np.load(f) as z:
            feats.update({k[2:]: z[k] for k in z.files if k.startswith("f_")})
    return rows, h_rows, feats


def fit_center(x_fit):
    return x_fit.mean(0)


def fit_whiten(x_fit, k=64, eps=1e-3):
    """PCA whitening on unlabelled features (top k components, shrunk)."""
    mu = x_fit.mean(0)
    xc = x_fit - mu
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    k = min(k, len(s))
    w = vt[:k].T / (s[:k] / np.sqrt(len(x_fit)) + eps * s[0] / np.sqrt(len(x_fit)))
    return mu, w


def apply_whiten(x, mu, w):
    return (x - mu) @ w


def pair_stats(x, styles, subjects, ff=0.10, thr=None):
    """Pairwise rule: threshold rejecting `ff` of same-style pairs. Returns dict with all-pair and cross-subject catch."""
    x = unit(x)
    sim = x @ x.T
    iu = np.triu_indices(len(x), 1)
    s = sim[iu]
    st, sb = np.array(styles), np.array(subjects)
    same = st[iu[0]] == st[iu[1]]
    ds = sb[iu[0]] != sb[iu[1]]

    def rule(ms, md):
        a, b = s[ms], s[md]
        t = float(np.quantile(a, ff)) if thr is None else thr
        return {"thr": round(t, 4), "false_fail": round(float(np.mean(a < t)), 3), "catch": round(float(np.mean(b < t)), 3)}

    return {"all": rule(same, ~same), "cross_subject": rule(same & ds, ~same & ds)}


def weakest(x):
    x = unit(x); sim = x @ x.T; n = len(x)
    return float(((sim.sum(1) - 1.0) / (n - 1)).min())

"""Closed rim displacement, in the caller's length units."""

import numpy as np


def perimeter(points):
    """Turns along a polygonal loop. Do not repeat the first sample."""
    ds = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if len(ds) < 3 or not np.isfinite(ds).all() or ds.sum() == 0:
        raise ValueError("Expected a nonzero closed perimeter")
    return np.r_[0.0, ds[:-1].cumsum()] / ds.sum()


def basis(turns, waves=5):
    """Constant, then cosine and sine coefficients at 1 through waves."""
    if waves not in (4, 5, 6):
        raise ValueError("Use four to six harmonics")
    angle = np.asarray(turns, float).reshape(-1, 1) * (
        2 * np.pi * np.arange(1, waves + 1)
    )
    return np.column_stack((np.ones(len(angle)), np.cos(angle), np.sin(angle)))


def fit(turns, displacement, weight=None, *, waves=5):
    """Robust periodic fit. Pass raw offsets and nonnegative confidence weights.

    Returns coefficients for basis(query_turns,waves) @ coefficients. Enforce
    physical bounds at evaluation, in the opening's own coordinate system.
    """
    a = basis(turns, waves)
    b = np.asarray(displacement, float)
    w = np.ones(len(a)) if weight is None else np.asarray(weight, float)
    if b.shape != w.shape or b.shape != (len(a),) or np.any(w < 0):
        raise ValueError("Give one displacement and confidence per station")
    ok = np.isfinite(a).all(1) & np.isfinite(b) & np.isfinite(w) & (w > 0)
    if ok.sum() < 4:
        raise ValueError("Need visible rim samples at four or more stations")
    a, b, w = a[ok], b[ok], w[ok]
    w = w / w.sum()
    curvature = np.tile((np.arange(1, waves + 1) / waves) ** 4, 2)
    penalty = np.diag(np.r_[1.0e-9, 0.04 * curvature])
    def solve(trust):
        return np.linalg.solve((a.T * trust) @ a + penalty, (a.T * trust) @ b)

    c = solve(w)
    for _ in range(5):
        r = abs(a @ c - b)
        scale = max(2.5 * np.median(r), np.ptp(b) * 0.001, np.finfo(float).eps)
        c = solve(w / np.maximum(1, r / scale))
    return c

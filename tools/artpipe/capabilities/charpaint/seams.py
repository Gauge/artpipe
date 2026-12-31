"""Match light where neighbouring drawings cover the same cloth."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def field(points, values, radius):
    """Smooth in model space, across UV islands. One channel in memory at a time."""
    radius = max(radius, np.ptp(points, axis=0).max() / 96)
    coords = (points - points.min(0)).T / radius + 1
    shape = tuple(np.ceil(coords.max(1)).astype(int) + 2)
    bins = np.ravel_multi_index(np.rint(coords).astype(int), shape)
    for value in values:
        grid = np.bincount(bins, weights=value, minlength=np.prod(shape))
        grid = gaussian_filter(grid.reshape(shape).astype("f"), 1, mode="constant")
        yield map_coordinates(grid, coords, order=1)


def match(points, tones, target, protected):
    """Correct low frequencies only. Retain one print when details disagree."""
    if len(tones) != 4 or not len(points):
        return
    height = np.ptp(points[:, 1])
    if height < 1:
        return
    body = points[:, 1] < points[:, 1].max() - height * 0.28
    best = np.full(len(points), -1, np.int8)
    for i, (idx, won, *_) in enumerate(tones):
        best[idx[won]] = i
    light = target.copy()
    for i, (idx, won, facing, _, rgb) in enumerate(tones):
        # Only shared, unguarded cloth. Avoid borrowing detail from a hidden
        # or tangential view, including a hand resting in front of a pocket.
        overlap = (~won) & (best[idx] >= 0) & body[idx] & ~protected[idx]
        overlap &= facing > 0.32
        ix = idx[overlap]
        if len(ix) < 32:
            continue
        shift = rgb[overlap] - light[ix]
        diff = np.linalg.norm(shift, axis=1)
        valid = np.clip((90 - diff) / 40, 0, 1)
        # The weight of the local majority camera changes slowly, even when
        # a few triangles have a quite different normal.
        local = best == i
        count, votes = field(points, [best >= 0, local], height * 0.009)
        share = votes[ix] / np.maximum(count[ix], 1e-5)
        w = np.clip((facing[overlap] - 0.32) / 0.3, 0, 1)
        quiet = np.clip((40 - diff) / 28, 0, 1)
        band = quiet * share + (1 - quiet) * np.clip((share - 0.48) / 0.2, 0, 1)
        # Robust local colour offsets. Keep a hard mark from only one view.
        scale = height * 0.035
        mass, *offset = field(points[ix], [valid, *(shift.T * valid)], scale)
        bias = np.clip(np.stack(offset, 1) / np.maximum(mass[:, None], 1e-5), -22, 22)
        delta = bias * 0.5 + band[:, None] * (shift - bias)
        target[ix] += (w * valid)[:, None] * delta


def feather(points, normals, base, result, weight, tones, line):
    """Feather small islands on the surface, including guarded fallback texels."""
    from scipy.spatial import cKDTree

    if len(tones) != 4 or len(points) < 256:
        return
    height = np.ptp(points[:, 1])
    ids = np.flatnonzero(points[:, 1] < points[:, 1].max() - height * 0.28)
    if len(ids) < 512 or height < 1:
        return
    owner = np.full(len(points), -1, np.int8)
    for i, (idx, won, *_) in enumerate(tones):
        owner[idx[won]] = i
    samples = np.random.default_rng(0).choice(
        ids, max(len(ids) // 24, 64), replace=False
    )
    tree = cKDTree(points[samples])
    saved = result.copy()
    for start in range(0, len(ids), 8192):
        ix = ids[start : start + 8192]
        dist, ii = tree.query(points[ix], k=24, eps=0.2)
        near = samples[ii]
        patch = saved[near] - saved[ix, None]
        light = patch.mean(2)
        chroma = np.sum((patch - light[..., None]) ** 2, axis=2)
        similarity = np.sum((base[ix, None] - base[near]) ** 2, axis=2)
        facing = np.einsum("ijk,ik->ij", normals[near], normals[ix])
        w = np.exp(-((dist / (height * 0.021)) ** 2) - similarity / 2700 - chroma / 410)
        w *= np.clip((facing - 0.2) / 0.6, 0, 1) * ~line[near]
        w *= np.clip((95 - abs(light)) / 38, 0, 1)
        w *= 0.10 + weight[near] ** 2 * (owner[near] >= 0)
        w /= np.maximum(w.sum(1, keepdims=True), 0.05)
        same = (w * (owner[near] == owner[ix, None])).sum(1)
        mix = np.clip((1 - same) * 3, 0, 1) * ~line[ix]
        # Keep woven detail where the other view has no support.
        mix *= np.clip(1.6 - weight[ix], 0, 1)
        result[ix] += mix[:, None] * np.einsum("ij,ijk->ik", w, patch)

"""Light and lining of an isolated, upright garment."""

import numpy as np

from .projection import SIZE, camera


def layers(points, normals, views):
    """Locate the inner wall by looking through it from the opposite camera."""
    # Point away from the local centre of a sleeve or trouser leg, not
    # away from the torso. Empty pixels between them separate the spans.
    centre = np.zeros((SIZE, SIZE), "f")
    for y, row in enumerate(views[0][0] > -1e4):
        spans = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        for lo, hi in spans:
            centre[y, lo:hi] = (lo + hi - SIZE) / 2
    x, y = np.clip((points[:, :2] * [1, -1] + SIZE / 2).astype(int), 0, SIZE - 1).T
    offset = points[:, [0, 2]].copy()
    offset[:, 0] -= centre[y, x]
    radius = np.linalg.norm(offset, axis=1)
    radial = np.sum(offset * normals[:, [0, 2]], axis=1)
    inward = np.clip((-radial / np.maximum(radius, 1) + 0.08) / 0.43, 0, 1)
    span = np.ptp(points, axis=0).max()
    wall = np.zeros(len(points), "f")
    for angle, (depth, _) in views.items():
        basis = camera(angle)
        facing = normals @ basis[:, 2]
        idx = np.flatnonzero((inward > 0) & (facing < -0.35))
        x, y, z = (points[idx] @ basis).T
        col, row = [np.clip((v + SIZE / 2).astype(int), 0, SIZE - 1) for v in (x, y)]
        thickness = (depth[row, col] - z) * -facing[idx]
        wall[idx] = np.maximum(
            wall[idx],
            (thickness > 1)
            * np.clip((0.09 * span - thickness) / max(0.05 * span, 1), 0, 1),
        )
    alpha = wall * inward
    # At the armpit the arm can cover the back panel from one direction.
    # Also allow a test against the central axis for the hidden torso.
    trunk = (np.abs(points[:, 0]) < 0.43 * np.max(np.abs(points[:, 0]))) & (
        np.abs(normals[:, 2]) > 0.4
    )
    dot = points[:, 0] * normals[:, 0] + points[:, 2] * normals[:, 2]
    inward_trunk = np.clip(-dot / np.maximum(0.04 * span, 1), 0, 1)
    alpha[trunk] = np.maximum(alpha[trunk], inward_trunk[trunk])
    # A few concave folds on a solid are not a lining.
    if np.mean(wall * inward > 0.7) < 0.065 or len(points) < 256:
        alpha.fill(0)
    else:
        # Interior folds may not project onto the outside at a cardinal
        # angle. Propagate only between similarly oriented neighbours.
        from scipy.spatial import cKDTree

        scale = max(1, span * 0.04)
        space = np.c_[points / scale, normals * 1.5]
        sample = np.arange(0, len(points), 5)
        tree = cKDTree(space[sample])
        for batch in np.array_split(
            np.flatnonzero((alpha < 1) & (radial < 0.15 * radius)),
            len(points) // 16000 + 1,
        ):
            d, i = tree.query(space[batch], k=32, distance_upper_bound=2.0)
            w = np.exp(-d * d)
            vote = (w * alpha[sample[np.minimum(i, len(sample) - 1)]]).sum(1)
            alpha[batch] = np.maximum(
                alpha[batch], np.clip(vote / np.maximum(w.sum(1), 0.001) * 2, 0, 1)
            )
    return alpha


def balance(tones, drawn, lining):
    """Use the front's luminance distribution for each shared material.

    Work on broad bands of chroma. Separate greys (steel) from dyed cloth
    without assigning each highlight and engraving a palette colour.
    """
    if len(tones) != 4:
        return
    reference = {}
    for i, (idx, won, facing, low, rgb) in enumerate(tones):
        if not len(idx):
            continue
        rgb = rgb.astype("f")
        # Broad weights avoid abrupt changes of gain at class boundaries.
        chroma = rgb - rgb.mean(1, keepdims=True)
        colour = np.linalg.norm(chroma, axis=1)
        neutral = np.clip((28 - colour) / 20, 0, 1)
        reliable = (facing > 0.55) & (lining[idx] < 0.2)
        delta = np.zeros(len(idx), "f")
        gain = np.ones(len(idx), "f")
        for key, w in enumerate((neutral, 1 - neutral)):
            sample = reliable & (w > 0.7)
            if sample.sum() < 128:
                continue
            lo, mid, hi = np.percentile(low[sample], [15, 50, 85])
            spread = max(hi - lo, 16)
            if not i:
                reference[key] = mid, spread, np.median(chroma[sample], axis=0)
            elif key in reference:
                centre, scale, pigment = reference[key]
                if np.linalg.norm(np.median(chroma[sample], axis=0) - pigment) > 20:
                    continue
                change = np.clip(scale / spread, 0.7, 1.4) - 1
                gain += w * change
                delta += w * (np.clip(centre - mid, -40, 40) + change * (low - mid))
        # The light baked into a polished neutral material can reverse at
        # every camera. Compress its large highlights, retaining fine lines.
        if 0 in reference:
            centre = reference[0][0]
            if centre > 100:
                delta += neutral * 0.58 * np.clip(centre - low - delta, -65, 65)
        rgb += (delta + (gain - 1) * (rgb.mean(1) - low))[:, None]
        rgb = np.clip(rgb, 0, 255)
        tones[i] = idx, won, facing, low + delta, rgb
        drawn[idx[won]] = rgb[won]


def fill(result, alpha, drawn, weight, protected, points=None, normals=None):
    """One inside colour. The rolled edge fades back to visible cloth."""
    inside = alpha > 0.75
    if not inside.any():
        return
    donor = inside & ~protected & (weight > 0.5)
    if donor.sum() < 32:
        # No camera looks inside a tube. Use the inferred inside palette.
        tone = np.median(result[inside], axis=0)
    else:
        tone = np.median(drawn[donor], axis=0)
    if points is not None and donor.sum() >= 32:
        # Do not mistake shadow leaking over a depth jump for outer cloth.
        from scipy.spatial import cKDTree

        rgb_dist = np.linalg.norm(result - tone, axis=1)
        bad = (alpha < 0.2) & protected & (rgb_dist < 58)
        good = (alpha < 0.1) & ~protected & (weight > 0.55) & (rgb_dist > 70)
        if bad.any() and good.sum() > 32:
            scale = max(np.ptp(points, axis=0).max() * 0.02, 1)
            space = np.c_[points / scale, normals * 2]
            tree = cKDTree(space[good])
            d, i = tree.query(space[bad], k=5)
            mix = np.clip(2.5 - d[:, 0], 0, 1)
            result[bad] += mix[:, None] * (
                np.median(result[good][i], axis=1) - result[bad]
            )
    result += alpha[:, None] * (tone - result)


def join(tones, result, protected):
    """Feather across the projected overlap, fading detail only at the seam."""
    mass = np.zeros(len(result), "f")
    peak = np.zeros_like(mass)
    colour = np.zeros_like(result)
    primary = np.zeros_like(result)
    light = np.zeros_like(mass)
    own = np.zeros_like(mass)
    for idx, won, facing, low, rgb in tones:
        own[idx[won]] = low[won]
        primary[idx[won]] = rgb[won]
        w = np.clip((facing - 0.27) / 0.55, 0, 1) ** 2
        mass[idx] += w
        light[idx] += w * low
        peak[idx] = np.maximum(peak[idx], w)
        colour[idx] += w[:, None] * rgb
    band = np.clip((mass - peak) / np.maximum(mass, 0.01) * 2, 0, 1)
    target = colour / np.maximum(mass[:, None], 0.01)
    band[protected] = 0
    seen = (peak > 0.22) & ~protected
    result[seen] = primary[seen]
    shift = light / np.maximum(mass, 0.01) - own
    # Keep the dominant engraving. Do not superimpose two sharp lines.
    quiet = np.clip(1 - np.abs(primary.mean(1) - own) / 26, 0, 1)
    target = (
        primary + shift[:, None] + quiet[:, None] * (target - primary - shift[:, None])
    )
    result += band[:, None] * (target - result)

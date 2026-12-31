"""Fill blind surfaces from observations on their own solid."""

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from capabilities.retexture import mesh
from .palette import clusters
from .projection import Surface


class Reference:
    """Index the reference in the target camera, retaining surface orientation."""

    def __init__(self, path, frame):
        model = mesh.load(path)
        samples = []
        colours = []
        for part in model.parts:
            image, factor = mesh.picture(model, part.material)
            if image is None or part.uv is None:
                raise ValueError(
                    f"{part.name}: the reference needs textured UVs on every piece."
                )
            surface = Surface(part, frame=frame)
            # Sample UV texel centres on both sides
            # of seams, bounding the density of each surface.
            mask, p, n = surface.texels(
                (min(image.shape[0], 1024), min(image.shape[1], 1024))
            )
            step = max(1, (len(p) + 249999) // 250000)
            samples.append(np.c_[p[::step], mesh.unit(n[::step]) * 8])
            thumb = cv.resize(
                image[:, :, :3], mask.shape[::-1], interpolation=cv.INTER_AREA
            )
            rgb = mesh.to_srgb(mesh.to_linear(thumb[mask][::step] / 255) * factor) * 255
            colours.append(rgb)
        self.tree = cKDTree(np.vstack(samples))
        self.colours = np.vstack(colours)

    def match(self, p, n):
        # A close point on the other side of a thin garment is not a match.
        rows = np.full(len(p), -1, int)
        for start in range(0, len(p), 32000):
            sl = slice(start, start + 32000)
            normal = mesh.unit(n[sl])
            dist, ix = self.tree.query(
                np.c_[p[sl], normal * 8], eps=0.1, distance_upper_bound=13
            )
            valid = dist < 13
            ids = ix[valid]
            dot = np.sum(normal[valid] * self.tree.data[ids, 3:], axis=1)
            rows[sl][valid] = np.where(dot > 4, ids, -1)
        return rows


def regions(guide, valid, rgb, weight):
    """Learn a separate drawing palette for each piece. Never copy reference RGB."""
    observed = valid & (weight > 0.55)
    if observed.sum() < 24:
        return np.zeros(len(rgb), bool)
    cv.setRNGSeed(190)
    swatches = clusters(guide[observed], 32)
    index = cKDTree(swatches)
    distance, label = index.query(guide)
    hidden = valid & (weight == 0) & (distance < 46)
    for i in range(len(swatches)):
        group = label == i
        known = rgb[observed & group]
        if len(known) < 8:
            hidden[group] = False
        else:
            rgb[group & hidden] = np.median(known, axis=0)
    return hidden


def fill(p, n, rgb, weight, keep, reference, base, fixed):
    seen = weight > 0
    source = keep & (weight > 0.4)
    if not source.any() or seen.all():
        return 0
    guided = np.zeros(len(p), bool)
    if reference is not None:
        rows = reference.match(p, n)
        guided = regions(
            reference.colours[rows], rows >= 0, rgb, np.where(seen & ~keep, -1, weight)
        )
    elif base is not None:
        guided = regions(
            base, np.ones(len(p), bool), rgb, np.where(seen & ~keep, -1, weight)
        )
    # The closest seen patch supplies the seam. Settle into the inferred
    # material or explicit lining colour further under the outer layer.
    ids = np.flatnonzero(source)
    ids = ids[:: max(1, len(ids) // 80000)]
    tree = cKDTree(np.c_[p[ids], n[ids] * 6])
    hidden = np.flatnonzero(~seen)
    if fixed:
        # Deep lining already has its final colour. Avoid a long search for
        # twelve neighbours when even the closest one cannot contribute.
        distance, _ = cKDTree(p[ids]).query(p[hidden], distance_upper_bound=9)
        hidden = hidden[distance < 9]
    for start in range(0, len(hidden), 16000):
        ix = hidden[start : start + 16000]
        dist, near = tree.query(
            np.c_[p[ix], n[ix] * 6], k=list(range(1, min(12, len(ids)) + 1)), eps=0.15
        )
        local = np.median(rgb[ids[near]], axis=1)
        blend = np.clip(dist[:, 0] / 9, 0, 1)
        if not fixed:
            blend[~guided[ix]] = 0
        rgb[ix] += (local - rgb[ix]) * (1 - blend[:, None])
    return int(guided.sum())

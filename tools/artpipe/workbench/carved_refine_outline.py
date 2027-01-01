"""Restore local contour support jointly visible in opposed orthographic masks."""

import itertools

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from capabilities.retexture import raster
from workbench import carved_refine_geometry as geometry


def paired_masks(view, opposite):
    cam = view.camera
    y, x = np.indices(view.mask.shape, dtype="f4")
    other, _ = opposite.camera.project(
        cam.rays(np.stack((x + 0.5, y + 0.5), axis=-1))[0]
    )
    col, row = (other - 0.5).astype("f4").transpose(2, 0, 1)
    peer = cv2.remap(
        opposite.mask,
        col,
        row,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=127,
    )
    # Both masks must support an expansion. At an existing contour, a
    # retraction needs both to show background, so unknown acts as a bound.
    return (view.mask == 255) & (peer == 255), (view.mask != 0) | (peer != 0)


def supports(points, triangles, view, opposite, step):
    cam = view.camera
    pixels, z = cam.project(points)
    faces, bary, _, _ = raster.fill(pixels[triangles], cam.size, z[triangles])
    inner, outer = paired_masks(view, opposite)
    targets = []
    for transpose, axis in ((False, cam.right), (True, -cam.up)):
        expected, possible, ids = (
            (inner.T, outer.T, faces.T) if transpose else (inner, outer, faces)
        )
        hits = ids >= 0
        valid = expected.any(1) & hits.any(1)
        for sign in (-1, 1):

            def edge(values):
                return (
                    values.argmax(1)
                    if sign < 0
                    else values.shape[1] - 1 - values[:, ::-1].argmax(1)
                )

            shared, limit, actual = [edge(a) for a in (expected, possible, hits)]
            enlarge = np.maximum(sign * (shared - actual), 0)
            retract = np.minimum(sign * (limit - actual), 0)
            required = enlarge + retract
            reference = np.where(required >= 0, shared, limit)
            inside = valid & (reference > 2) & (reference < expected.shape[1] - 3)
            needed = np.where(inside, required / cam.scale, 0.0)
            smooth = ndimage.gaussian_filter1d(
                ndimage.median_filter(needed, size=5), 1.8
            )
            rows = np.flatnonzero(
                inside & (abs(smooth) > 0.13 * step) & (np.arange(len(actual)) % 3 == 1)
            )
            if not len(rows):
                continue
            a, b = (actual[rows], rows) if transpose else (rows, actual[rows])
            corners = triangles[faces[a, b]]
            points_on_edge = (points[corners] * bary[a, b, :, None]).sum(1)
            motion = np.sign(smooth[rows]) * np.minimum(
                abs(smooth[rows]) + 0.055 * step, 1.8 * step
            )
            targets.append(
                (
                    points_on_edge,
                    np.broadcast_to(sign * axis, points_on_edge.shape),
                    motion,
                )
            )
    return targets


def silhouette_loss(points, triangles, views):
    loss = []
    for view in views:
        cam = view.camera
        factor = min(1.0, 640 / max(cam.size))
        size = tuple(np.rint(np.array(cam.size) * factor).astype(int))
        mask = cv2.resize(view.mask, size, interpolation=cv2.INTER_NEAREST)
        xy, _ = cam.project(points)
        seen = raster.silhouette((xy * factor)[triangles], size)
        ref = mask == 255
        known = mask != 127
        loss.append(((ref ^ seen) & known).sum() / max(1, ((ref | seen) & known).sum()))
    return np.asarray(loss)


def restore(points, triangles, views, step, fixed, check=None):
    """Use exterior support only. These edits do not establish ray depth."""
    whole = [v for v in views if v.mask is not None and not v.camera.distance]
    samples = []
    pairs = []
    for first, second in itertools.combinations(whole, 2):
        if first.camera.back @ second.camera.back > -0.99999:
            continue
        new = supports(points, triangles, first, second, step) + supports(
            points, triangles, second, first, step
        )
        if new:
            samples.extend(new)
            pairs.append(
                {
                    "views": [first.name, second.name],
                    "samples": sum(len(a) for a, _, _ in new),
                }
            )
    if not samples:
        return points, {
            "status": "not checked",
            "reason": "no jointly supported outer contour gaps",
        }
    at, normal, wanted = map(np.concatenate, zip(*samples))
    dist, ids = cKDTree(at).query(points, k=min(len(at), 24))
    reach = 7 * step
    use = (dist[:, 0] < reach) & ~fixed
    d = dist[use]
    if not use.any():
        return points, {
            "status": "not checked",
            "opposed_pairs": pairs,
            "reason": "supported regions are pinned",
        }
    which = ids[use]
    w = np.exp(-0.5 * (d / (3.3 * step)) ** 2) * np.maximum(1 - (d / reach) ** 2, 0)
    axis = normal[which]
    gram = np.einsum("nk,nki,nkj->nij", w, axis, axis)
    rhs = np.einsum("nk,nk,nki->ni", w, wanted[which], axis)
    displacement = np.zeros_like(points)
    displacement[use] = np.linalg.solve(gram + 0.3 * np.eye(3), rhs[:, :, None])[
        :, :, 0
    ]
    norms = np.linalg.norm(displacement, axis=1)
    displacement *= np.minimum(1.0, 1.9 * step / np.maximum(norms, 1e-9))[:, None]
    active = np.flatnonzero(use)
    # A required support can grow to the photographed boundary, but must not
    # cross a different calibrated outline to get there.
    caps = [
        np.maximum(v.measure(points[active]) + 0.10 * step, 0.54 * step) for v in views
    ]
    scales = np.ones(len(active))
    for _ in range(8):
        target = points[active] + scales[:, None] * displacement[active]
        outside = np.logical_or.reduce(
            [v.measure(target) > cap for v, cap in zip(views, caps)]
        )
        if not outside.any():
            break
        scales[outside] *= 0.5
    displacement[active] *= scales[:, None]
    before = silhouette_loss(points, triangles, views)
    trials = []
    for fraction in (1.0, 0.7, 0.4):
        target, _ = geometry.safe_motion(
            points, points + fraction * displacement, triangles
        )
        after = silhouette_loss(target, triangles, views)
        increase = float((after - before).max())
        passed = (
            geometry.valid_motion(points, target, triangles)
            and increase <= 0.0025
            and after.max() <= before.max() + 0.0004
            and (check is None or check(points, target, triangles))
        )
        trials.append(
            {
                "fraction": fraction,
                "passes_guards": bool(passed),
                "mean_outline_pct": 100 * float(after.mean()),
                "largest_increase_pp": 100 * increase,
            }
        )
        if passed and after.mean() < before.mean():
            return target, {
                "status": "applied",
                "opposed_pairs": pairs,
                "fraction": fraction,
                "mean_outline_before_pct": 100 * float(before.mean()),
                "mean_outline_after_pct": 100 * float(after.mean()),
            }
    return points, {
        "status": "not checked",
        "opposed_pairs": pairs,
        "mean_outline_before_pct": 100 * float(before.mean()),
        "trials": trials,
        "reason": "no proposal improved the outlines within the guards",
    }

"""Transfer the drawn course of a band once along its seated rails."""

import cv2 as cv
import numpy as np
from scipy import ndimage as nd
from band_pixels import projection, ribbon, unit


def interpolate(samples, visible, closed):
    """Continue each grain line between the nearest visible ends."""
    count = samples.shape[1]
    out = samples.copy()
    for y, row in enumerate(visible):
        good = np.flatnonzero(row)
        if not len(good):
            continue
        for channel in range(3):
            out[y, :, channel] = np.interp(
                np.arange(count),
                good,
                samples[y, good, channel],
                period=count if closed else None,
            )
    if not visible.all(axis=1).all():
        rows = visible.any(axis=1)
        if rows.any() and not rows.all():
            out = out[
                nd.distance_transform_edt(
                    ~rows, return_distances=False, return_indices=True
                )[0]
            ]
    return out


def transfer(edges, camera, images, masks, closed, covers, donor):
    width = np.median(np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1))
    edge, normal, h, step = ribbon(edges.mean(1), width, edges, closed)
    center = edge.mean(1)
    # Fix winding from the outside, not from the order of the two edges.
    outward = center * [1, 0, 1]
    if np.median((normal * outward).sum(1)) < 0:
        normal = -normal
    tones = []
    shots = []
    scores = []
    for a, mask in masks.items():
        if not mask.any():
            continue
        uv, eye = projection(edge, camera, a)
        facing = (normal * unit(eye - center)).sum(1)
        across = uv[:, 1] - uv[:, 0]
        extent = np.linalg.norm(across, axis=1)
        vis = mask & ~covers.get(a, np.zeros_like(mask))
        vis = cv.erode(vis.astype("uint8"), np.ones((3, 3), np.uint8)) > 0
        # Search either side of the projected centre and keep one continuous
        # run; a hole in another layer is never sampled as part of this strap.
        xy = uv.mean(1) + np.linspace(-0.85, 0.85, 85)[:, None, None] * across
        seen = cv.remap(vis.astype("uint8"), xy.astype("f"), None, cv.INTER_NEAREST) > 0
        pix = np.arange(len(xy))[:, None]
        mid = np.argmin(np.where(seen, abs(pix - 42), 100), 0)
        lo = np.where(~seen & (pix < mid), pix + 1, 0).max(0)
        hi = np.where(~seen & (pix > mid), pix - 1, 84).min(0)
        span = (hi - lo) * extent / 49
        ok = (
            (facing > 0.2)
            & (extent > 3)
            & (span > 0.38 * extent)
            & (abs(mid - 42) < 17)
        )
        mid = np.clip((lo + hi) / 2, 31, 53)
        half = np.minimum((hi - lo) / 2, 24) - 49 / np.maximum(1, extent)
        profile = (mid + np.linspace(-1, 1, h)[:, None] * half - 42) / 49
        src = (uv.mean(1) + profile[:, :, None] * across).astype("f")
        valid = cv.remap(vis.astype("uint8"), src, None, cv.INTER_NEAREST) > 0
        scores.append(valid * ok * np.minimum(span, extent) * facing.clip(0, 1))
        shots.append(cv.remap(images[a], src, None, cv.INTER_LINEAR))
        inner = shots[-1][h // 5 : -h // 5][scores[-1][h // 5 : -h // 5] > 0]
        if len(inner):
            light = inner.mean(1)
            dark, high = np.percentile(light, [36, 96])
            lit = inner[(light >= dark) & (light <= high)]
            if len(lit):
                tones.extend([np.median(lit, axis=0)] * (2 if int(a) == 0 else 1))
    if not scores or not np.max(scores):
        if donor is None:
            raise ValueError("No observed material and no donor")
        return cv.resize(donor, (len(center), h))
    scores = np.array(scores)
    mode = "wrap" if closed else "nearest"
    winner = scores.mean(1).argmax(0)
    blend = nd.gaussian_filter1d(
        (np.arange(len(scores))[:, None] == winner).astype(float),
        max(1, 0.006 / step),
        axis=1,
        mode=mode,
    )
    weights = scores * (blend[:, None, :] + 0.001)
    total = weights.sum(0)
    field = np.einsum("mij,mijk->ijk", weights, np.array(shots)) / np.maximum(
        total[..., None], 1e-8
    )
    pixels = interpolate(field, total > 0, closed)
    # Dampen cast shadows and bright overlaps relative to the same leather.
    if donor is not None:
        target = (
            np.mean(tones, axis=0) if tones else np.median(donor.reshape(-1, 3), axis=0)
        )
        pixels += target - np.median(pixels[h // 5 : -h // 5].reshape(-1, 3), axis=0)
        luma = pixels.mean((0, 2))
        correction = np.clip(luma, target.mean() * 0.77, target.mean() * 1.53) - luma
        pixels += nd.gaussian_filter1d(correction, max(1, 0.005 / step), mode=mode)[
            None, :, None
        ]
    rim = np.interp(
        np.linspace(0, 1, h),
        [0, 0.045, 0.10, 0.17, 0.5, 0.85, 0.94, 1],
        [0.48, 1.24, 1.4, 1.02, 1.055, 0.96, 0.66, 0.40],
    )
    upper = edge[:, 0, 1].mean() >= edge[:, 1, 1].mean()
    pixels *= (rim if upper else rim[::-1])[:, None, None]
    light = np.exp(-(((np.linspace(0, 1, h) - (0.09 if upper else 0.91)) / 0.043) ** 2))
    pixels += light[:, None, None] * 20
    return np.clip(
        nd.gaussian_filter1d(pixels, max(0.6, 0.001 / step), axis=1, mode=mode), 0, 255
    ).astype("uint8")


def bury(rail, cam, mark):
    """Carry a hidden shoulder run underneath the panel up to its fastener."""
    from band_surface import project

    if not mark.any():
        return
    mid = rail.mean(1)
    xy = project(mid, cam, "0")[0]
    dist = nd.distance_transform_edt(~mark)
    hit = nd.map_coordinates(dist, xy[:, ::-1].T, order=1, mode="nearest")
    ids = np.flatnonzero((hit < 3) & (mid[:, 2] > 0))
    if len(ids):
        apex = mid[:, 1].argmax()
        index = np.arange(len(mid))
        run = (index - apex) % len(mid)
        end = int(np.min(run[ids]))
        fade = np.clip((end + 5 - run) / 6, 0, 1) * np.clip(mid[:, 2] / 0.08, 0, 1)
        rail[:, :, 2] -= 0.036 * fade[:, None]


def knot(part, image, cam, material):
    """Pinch a rolled return at the keeper and retain its drawn folded face."""
    from PIL import Image
    from band_surface import project

    mesh, uv, _, _ = part
    axis = unit(mesh.vertices[1] - mesh.vertices[0])
    center = mesh.vertices.mean(0)
    radial = mesh.vertices - center
    across = unit(
        np.linalg.svd(radial - (radial @ axis)[:, None] * axis, full_matrices=False)[2][
            0
        ]
    )
    normal = unit(np.cross(axis, across))
    if normal[2] < 0:
        normal = -normal
    along = uv[:, 0] - 0.5
    cross = radial @ across
    mesh.vertices += np.outer(0.25 * cross, axis)
    mesh.vertices += np.outer(
        0.006 * np.maximum(0, 1 - 4 * along**2) * ((radial @ normal) > 0), normal
    )
    points = np.linspace(-0.5, 0.5, 64)
    a, b = np.meshgrid(points, points)
    coords = (
        center
        + a[..., None] * axis * np.ptp(radial @ axis)
        + b[..., None] * across * np.ptp(cross)
    )
    src = project(coords.reshape(-1, 3), cam, "0")[0].reshape(64, 64, 2)
    patch = cv.remap(image, src.astype("f"), None, cv.INTER_LINEAR)
    patch = np.clip(patch, material * 0.56, 255)
    patch = np.clip(
        patch * (0.74 + 0.68 * np.exp(-(((a + 0.08) / 0.28) ** 2)))[..., None], 0, 255
    ).astype("uint8")
    uv[:, 1] = np.clip(0.5 - cross / np.ptp(cross), 0, 1)
    return mesh, uv, Image.fromarray(patch), False


def lay_tie(mesh, cloth):
    """Settle the inner face on the garment and sink the return under its seam."""
    section = mesh.vertices.reshape(-1, 28, 3)
    middle = section[:, :14].mean(1)
    origins = middle.copy()
    origins[:, 2] = cloth.bounds[1, 2] + 0.01
    hit, ids, _ = cloth.ray.intersects_location(
        origins, np.tile([0.0, 0.0, -1.0], (len(origins), 1)), multiple_hits=False
    )
    if len(ids) < 2:
        return
    order = np.argsort(ids)
    surface = np.interp(np.arange(len(origins)), ids[order], hit[order, 2])
    offset = nd.gaussian_filter1d(surface - middle[:, 2], 1.25)
    distance = np.r_[
        0.0, np.cumsum(np.linalg.norm(np.diff(middle[::-1], axis=0), axis=1))
    ][::-1]
    tuck = np.clip(1 - distance / 0.018, 0, 1)
    section[:, :, 2] += (offset + 0.0012 - 0.009 * tuck * tuck)[:, None]

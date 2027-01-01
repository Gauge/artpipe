"""Reciprocal orthographic patch matching in calibrated sheet coordinates."""

import cv2
import numpy as np
from PIL import Image

from capabilities.retexture import raster
from depth_map import eight_bit


def at(image, pixels, *, nearest=False):
    x, y = (np.asarray(pixels, dtype="f4") - 0.5).transpose(2, 0, 1)
    return cv2.remap(image, x, y, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)


def look(field, box, pixels, fill=np.nan):
    x, y = np.floor(pixels).astype(int).T - np.array(box[:2])[:, None]
    inside = (x >= 0) & (y >= 0) & (x < field.shape[1]) & (y < field.shape[0])
    out = np.full(len(x), fill, dtype=np.result_type(field.dtype, type(fill)))
    out[inside] = field[y[inside], x[inside]]
    return out


def depth_image(points, faces, view):
    xy, z = view.camera.project(points)
    return raster.fill(xy[faces], view.camera.size, z[faces])[3]


def on_ray(camera, pixels, depth):
    start, directions = camera.rays(pixels)
    return start + directions * np.asarray(depth)[..., None]


def photograph(view):
    with Image.open(view.path) as source:
        rgba = np.asarray(eight_bit(source).convert("RGBA")).copy()
    if view.mask is not None:
        rgba[..., 3] = np.where(view.mask == 255, rgba[..., 3], 0)
    return rgba


def channels(image):
    rgb = np.log(np.maximum(image[..., :3].astype("f4") / 255, 0.025))
    return [rgb.mean(-1), rgb[..., 0] - rgb[..., 1], rgb[..., 1] - rgb[..., 2]]


def correlation(a, b, window):
    def mean(q):
        return cv2.blur(q, (window, window))

    ma, mb = mean(a), mean(b)
    va, vb = np.maximum(mean(a * a) - ma * ma, 0), np.maximum(mean(b * b) - mb * mb, 0)
    return np.clip((mean(a * b) - ma * mb) / np.sqrt(np.maximum(va * vb, 1e-8)), -1, 1)


def sweep(source, target, source_depth, box, search, step, window):
    """Compare registered local colour variation at candidate depths in mm."""
    if (
        not 5 <= window <= 95
        or window % 2 == 0
        or not 0.05 <= step <= 3
        or len(search) != 2
        or not np.isfinite(search).all()
        or not step * 3 <= search[1] - search[0] <= step * 120
    ):
        raise ValueError("stereo sweep needs an odd window and a bounded depth search")
    l, t, r, b = box
    if (r - l) * (b - t) > 1_500_000:
        raise ValueError("crop the stereo patch to at most 1.5 million pixels")
    y, x = np.mgrid[t:b, l:r]
    pixels = np.stack((x + 0.5, y + 0.5), axis=-1)
    ref = photograph(source)[t:b, l:r]
    destination = photograph(target)
    dep = source_depth[t:b, l:r]
    known = np.isfinite(dep) & (ref[..., 3] > 248)
    start = on_ray(source.camera, pixels, np.where(known, dep, 0))
    base = channels(ref)
    offsets = np.arange(search[0], search[1] + step * 0.1, step, dtype="f4")
    scores = []
    for offset in offsets:
        projected, _ = target.camera.project(start - offset * source.camera.back)
        photo = at(destination, projected)
        visible = (
            cv2.erode(
                (photo[..., 3] > 248).astype("u1"), np.ones((window, window), "u1")
            )
            > 0
        )
        terms = [correlation(a, b, window) for a, b in zip(base, channels(photo))]
        score = (
            0.45 * terms[0] + 0.33 * terms[1] + 0.22 * terms[2] - 0.0007 * abs(offset)
        )
        scores.append(np.where(known & visible, score, -2))
    stack = np.stack(scores)
    choice = stack.argmax(0)
    delta = offsets[choice]
    score = np.take_along_axis(stack, choice[None], axis=0)[0]
    competitor = np.full(score.shape, -2.0, dtype="f4")
    for offset, response in zip(offsets, stack):
        competitor = np.maximum(
            competitor, np.where(abs(delta - offset) > max(1.3, 2 * step), response, -2)
        )
    gap = score - competitor
    coherent = abs(delta - cv2.medianBlur(delta, 5)) < max(1.15, 2 * step)
    good = known & coherent & (choice > 0) & (choice + 1 < len(offsets))
    return {"box": box, "delta": delta, "score": score, "gap": gap, "good": good}


def image_box(camera, box):
    w, h = camera.size
    box = [0, 0, w, h] if box is None else box
    if (
        len(box) != 4
        or any(type(x) is not int for x in box)
        or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)
    ):
        raise ValueError(
            "patch box must be [left, top, right, bottom] inside its photograph"
        )
    return box


def triangulate(cameras, pixels):
    """Batch line intersections for independent orthographic cameras."""
    axes = np.array([cam.back for cam in cameras])
    projectors = np.eye(3) - axes[:, :, None] * axes[:, None, :]
    origins = np.stack([cam.rays(px)[0] for cam, px in zip(cameras, pixels)])
    return np.linalg.solve(
        projectors.sum(0), np.einsum("cij,cnj->in", projectors, origins)
    ).T


def measure(points, faces, views, patch):
    first, second, *checks = views
    if any(v.camera.distance for v in views):
        return [], "relief matching requires orthographic cameras"
    if any(
        abs(first.camera.back @ v.camera.back) >= np.cos(np.radians(12))
        for v in views[1:]
    ):
        return [], "camera rays lack parallax"
    window = int(patch.get("window_px", 17))
    stride = int(patch.get("stride_px", 7))
    search = list(patch.get("search_mm", (-5, 17)))
    reverse_search = list(patch.get("reverse_search_mm", search))
    step = float(patch.get("step_mm", 0.35))
    if stride < 2:
        raise ValueError("sample stride must be at least two pixels")
    box = image_box(first.camera, patch.get("box_px"))
    reverse_box = image_box(second.camera, patch.get("reverse_box_px"))
    a, b = [depth_image(points, faces, v) for v in (first, second)]
    f = sweep(first, second, a, box, search, step, window)
    r = sweep(
        second,
        first,
        b,
        reverse_box,
        reverse_search,
        float(patch.get("reverse_step_mm", step)),
        int(patch.get("reverse_window_px", window)),
    )
    y, x = np.indices(f["delta"].shape)
    good = (
        f["good"]
        & (f["score"] > 0.59)
        & (f["gap"] > 0.075)
        & (x % stride == 0)
        & (y % stride == 0)
    )
    if "polygon_px" in patch:
        polygon = np.asarray(patch["polygon_px"], float)
        if (
            polygon.ndim != 2
            or polygon.shape[0] < 3
            or polygon.shape[1] != 2
            or not np.isfinite(polygon).all()
        ):
            raise ValueError(
                "patch polygon needs at least three image coordinate pairs"
            )
        mask = np.zeros(good.shape, "u1")
        cv2.fillPoly(mask, [np.rint(polygon - box[:2]).astype("i4")], 1)
        good &= mask != 0
    y, x = np.where(good)
    pixels = np.column_stack((x + box[0] + 0.5, y + box[1] + 0.5))
    base = a[y + box[1], x + box[0]]
    delta = f["delta"][y, x]
    point = on_ray(first.camera, pixels, base + delta)
    other, _ = second.camera.project(point)
    delayed = look(r["delta"], reverse_box, other)
    verified = (look(r["good"], reverse_box, other, False) > 0) & (
        look(r["score"], reverse_box, other, 0) > 0.55
    )
    verified &= (look(r["gap"], reverse_box, other, 0) > 0.06) & np.isfinite(delayed)
    b_depth = look(b, [0, 0, *second.camera.size], other)
    verified &= np.isfinite(b_depth)
    ids = np.flatnonzero(verified)
    reciprocal = on_ray(second.camera, other[ids], b_depth[ids] + delayed[ids])
    landing, _ = first.camera.project(reciprocal)
    # A whole-view pixel can span several pixels in the close-up. Apply
    # the reciprocal check at the coarser sampling scale of the pair.
    pixel_tolerance = max(2.5, 1.4 * first.camera.scale / second.camera.scale)
    ids = ids[
        (np.linalg.norm(landing - pixels[ids], axis=1) < pixel_tolerance)
        & (abs((reciprocal - point[ids]) @ first.camera.back) < 1.3)
    ]
    for check in checks:
        s = sweep(first, check, a, box, search, step, window)
        valid = s["good"][y[ids], x[ids]] & (s["score"][y[ids], x[ids]] > 0.60)
        valid &= (s["gap"][y[ids], x[ids]] > 0.07) & (
            abs(s["delta"][y[ids], x[ids]] - delta[ids]) < 0.8
        )
        ids = ids[valid]
        delta[ids] = (delta[ids] + s["delta"][y[ids], x[ids]]) / 2
    if not len(ids):
        return [], "no reciprocal depth matches passed"
    p = on_ray(first.camera, pixels[ids], base[ids] + delta[ids])
    observations = [pixels[ids], *[v.camera.project(p)[0] for v in views[1:]]]
    xyz = triangulate([v.camera for v in views], observations)
    return [
        {
            "point_mm": point.tolist(),
            "pixels": {v.name: p[j].tolist() for v, p in zip(views, observations)},
        }
        for j, point in enumerate(xyz)
    ], None

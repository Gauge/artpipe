"""Recommend calibrated views which discriminate plausible surface alternatives."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from capabilities.retexture import raster
from workbench.sight import Sight, to_glb


PROBE_SIZE = 150
POLE_PITCH = 80
SURFACES = {-1: "underside", 1: "upper surface"}


def camera(yaw, pitch, points, size):
    ortho = Sight(
        yaw, pitch, 0, 1.0, [0, 0, 0], [size / 2, size / 2], size=(size, size)
    )
    flat = points @ np.stack((ortho.right, -ortho.up)).T
    lo, hi = flat.min(0), flat.max(0)
    scale = size * 0.83 / np.ptp(flat, axis=0).max()
    return Sight(
        yaw,
        pitch,
        0,
        scale,
        [0, 0, 0],
        [size / 2, size / 2] - (hi + lo) / 2 * scale,
        size=(size, size),
    )


def probe(cam):
    scale = min(1.0, PROBE_SIZE / max(cam.size))
    size = tuple(np.maximum(1, np.rint(np.array(cam.size) * scale)).astype(int))
    return Sight(cam.yaw, cam.pitch, cam.roll, scale * cam.scale, cam.at,
                 scale * cam.pixel, cam.distance, size)


def visible(cam, points, faces, samples, depth_image=None):
    if depth_image is None:
        flat, z = cam.project(points)
        depth_image = raster.fill(flat[faces], cam.size, z[faces])[3]
    xy, depth = cam.project(samples)
    inside = ((xy >= 0) & (xy < cam.size)).all(1)
    x, y = np.clip(xy.astype(int), 0, np.array(cam.size) - 1).T
    tolerance = 2.2 / cam.scale
    if cam.distance:
        tolerance *= -depth / cam.distance
    return inside & (abs(depth_image[y, x] - depth) < tolerance)


def registered_visibility(view, cam, points, faces, samples):
    shown = visible(cam, points, faces, samples)
    if view.mask is not None and shown.any():
        ids = np.flatnonzero(shown)
        xy, _ = view.camera.project(samples[ids])
        x, y = np.clip(xy.astype(int), 0, np.array(view.camera.size) - 1).T
        shown[ids] = view.mask[y, x] == 255
    return shown


def polar_relief(points, faces, center, normal, cameras, step):
    """Find interior depth variation that only a near-vertical camera sees."""
    missing = {}
    for side in SURFACES:
        poles = [(view, cam) for view, cam in cameras
                 if view.mask is not None and side * cam.pitch >= POLE_PITCH]
        if not poles:
            continue
        # Use the fitted surface to detect cavities and raised relief inside the outline.
        # Resampling in a canonical orthographic view keeps this test in millimetres.
        cam = camera(poles[0][1].yaw, side * 90, points, PROBE_SIZE)
        flat, z = cam.project(points)
        ids, _, _, depth = raster.fill(flat[faces], cam.size, z[faces])
        hit = ids >= 0
        if not hit.any():
            continue
        nearest = ndimage.distance_transform_edt(~hit, return_distances=False, return_indices=True)
        depth = ndimage.gaussian_filter(depth[tuple(nearest)], 0.8)
        interior = ndimage.distance_transform_edt(hit)
        relief = np.zeros_like(depth)
        for width in (13, 29):
            low = ndimage.grey_opening(depth, size=(width, width))
            high = ndimage.grey_closing(depth, size=(width, width))
            relief = np.maximum(relief, np.where(interior > width / 3,
                                                 np.maximum(depth - low, high - depth), 0))
        # Convert covered pixels to face weights. The interior and depth thresholds
        # keep a flat face and its silhouette from manufacturing a relief request.
        use = hit & (relief > 0.16 * step)
        if use.sum() < max(12, 0.004 * hit.sum()):
            continue
        feature = np.zeros(len(faces))
        # Attribute projected pixel area, so a denser triangulation does not make
        # the same visible patch look smaller at the probe resolution.
        pixel_area = 1.0 / cam.scale**2
        np.add.at(feature, ids[use], pixel_area * np.minimum(relief[use] / step, 1.0))
        ids = np.flatnonzero(feature)
        shown = np.logical_or.reduce([registered_visibility(view, source, points, faces, center[ids])
                                      for view, source in poles])
        feature[ids[~shown]] = 0.
        ids = ids[shown]
        for view, source in cameras:
            if 12 <= side * source.pitch < POLE_PITCH:
                facing = normal[ids] @ source.back > 0.28
                covered = facing & registered_visibility(view, source, points, faces, center[ids])
                feature[ids[covered]] = 0.0
                ids = ids[~covered]
                if not len(ids):
                    break
        missing[side] = feature
    return missing


def rank(points, faces, alternate, other_faces, views, marks, count=2):
    center = points[faces].mean(1)
    v = points[faces]
    normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = np.linalg.norm(normal, axis=1) / 2
    normal /= np.maximum(2 * area[:, None], 1e-12)
    step = max(float(np.ptp(points, axis=0).max()) * 0.017, 1.0)
    proven = np.array(
        [p.xyz for p in marks.values() if p.kind in ("triangulated", "cast shadow")]
    ).reshape(-1, 3)
    witness_dist = (
        cKDTree(proven).query(center)[0]
        if len(proven)
        else np.full(len(center), 10 * step)
    )
    difference = cKDTree(alternate).query(center)[0]
    # Geometric evidence has a small neighbourhood. Between witnesses, use both expected
    # colour transfer overlap and whether a silhouette can distinguish the alternative.
    unknown = np.clip((witness_dist - 0.65 * step) / (3 * step), 0.0, 1.0)
    distance_uncertainty = np.clip(difference / (2 * step), 0.08, 1.0)
    backs = np.array([v.camera.back for v in views if v.mask is not None])
    if not len(backs):
        raise ValueError("need existing whole cameras to select a useful new direction")
    bins = []
    axes = [
        (float(y), float(p))
        for p in (-64, -44, -28, -15, 18, 34, 54, 66)
        for y in (np.arange(16) * 22.5 + 7.5)
    ]
    cameras = [(v, probe(v.camera)) for v in views if v.camera.size is not None]
    relief = polar_relief(points, faces, center, normal, cameras, step)
    priority = {side: unknown * feature for side, feature in relief.items()}
    # Preserve small diagnostic patches even if they fall below the global area cut.
    keep = np.unique(np.concatenate((
        np.argsort(-(unknown * area * distance_uncertainty))[:20000],
        *[np.flatnonzero(weights > 0) for weights in priority.values()],
    )))
    cover = center[keep]
    w = unknown[keep] * area[keep] * distance_uncertainty[keep]
    existing = np.maximum(0, normal[keep] @ backs.T).max(1)

    for side in priority:
        priority[side] = priority[side][keep]
    envelope = np.concatenate((points, alternate))
    for yaw, pitch in axes:
        cam = camera(yaw, pitch, envelope, PROBE_SIZE)
        angular = np.arccos(np.clip(backs @ cam.back, -1, 1)).min()
        if angular < np.radians(17):
            continue
        flat, z = cam.project(points)
        mask = raster.silhouette(flat[faces], cam.size)
        mid, _ = cam.project(alternate)
        other = raster.silhouette(mid[other_faces], cam.size)
        variation = (mask ^ other).sum() / max(1, (mask | other).sum())
        see = raster.fill(flat[faces], cam.size, z[faces])[3]
        facing = np.maximum(0, normal[keep] @ cam.back)
        seen = visible(cam, points, faces, cover, see)
        support = facing * seen * np.sqrt(existing)
        side = 1 if pitch > 0 else -1
        # Oblique and front-facing enough to show the shape rather than graze its lip.
        gap = seen & (facing > 0.28)
        relief_quality = gap * facing * np.cos(np.radians(pitch))
        gap_gain = float(priority[side] @ relief_quality) if side in priority else 0.0
        disparity = float((w * support).sum() / max(1e-12, w.sum()))
        value = (0.60 * disparity + 2.7 * variation) * min(
            1.0, angular / np.radians(42)
        )
        bins.append(
            {
                "value": float(value),
                "yaw": yaw,
                "pitch": pitch,
                "variation": float(variation),
                "coverage": support,
                "disparity": disparity,
                "back": cam.back,
                "side": side,
                "relief_visible": gap,
                "relief_quality": relief_quality,
                "relief_gain": gap_gain,
            }
        )
    results = []
    covered = np.zeros(len(keep))
    minimum_patch = 0.0015 * area.sum()
    while bins and len(results) < count:
        def value(row):
            support = w * row["coverage"]
            novelty = (support * (1 - covered)).sum() / max(1e-9, support.sum())
            gain = row["relief_gain"]
            return (gain >= minimum_patch, gain if gain >= minimum_patch else 0.,
                    row["value"] * (0.34 + 0.66 * novelty))

        best = max(bins, key=value)
        side = best["side"]
        targeted = best["relief_gain"] >= minimum_patch
        best["target_weight"] = (priority[side] * best["relief_quality"]
                                 if targeted else w * best["coverage"])
        best["targeted"] = targeted
        results.append(best)
        covered = np.maximum(covered, best["coverage"])
        bins = [b for b in bins if b["back"] @ best["back"] < np.cos(np.radians(35))]
        if side in priority:
            priority[side] = np.where(best["relief_visible"], 0., priority[side])
            for row in bins:
                if row["side"] == side:
                    row["relief_gain"] = float(priority[side] @ row["relief_quality"])
    answers = []
    occupied = {name for view in views for name in (view.name, view.path.stem)}
    for row in results:
        prefix = "raised" if row["pitch"] > 0 else "lowered"
        index = 0
        while True:
            suffix = chr(ord("A") + index) if index < 26 else str(index + 1)
            name = f"{prefix}_{suffix}"
            if name not in occupied:
                break
            index += 1
        occupied.add(name)
        cam = camera(row["yaw"], row["pitch"], envelope, 640)
        weight = row["target_weight"]
        target = (cover * weight[:, None]).sum(0) / max(1e-9, weight.sum())
        target_normal = float(weight @ normal[keep, 2]) / max(1e-9, weight.sum())
        surface = "wall and silhouette"
        if row["targeted"] or abs(target_normal) >= 0.35:
            side = row["side"] if row["targeted"] else (1 if target_normal > 0 else -1)
            surface = SURFACES[side]
        reason = ("Adds oblique coverage of relief seen straight on from this side."
                  if row["targeted"] else
                  "Shows uncertain surface and differences between plausible outlines.")
        answers.append(
            {
                "name": name,
                "image": f"{name}.png",
                "size": cam.size[0],
                **cam.told(),
                "target_surface": surface,
                "reason": reason,
                "check_area_glb_m": to_glb(target).tolist(),
                "alternative_silhouette_difference_pct": 100 * row["variation"],
                "visible_uncertain_weight": row["disparity"],
            }
        )
    return answers

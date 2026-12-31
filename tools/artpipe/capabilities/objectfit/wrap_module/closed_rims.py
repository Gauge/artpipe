"""Trace cardinal rim arcs on the volume and connect their hidden ends."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import CubicHermiteSpline, make_smoothing_spline
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill
from garment_cut import marked_patch
from .cardinal_cut import DrawingOutline
from .cardinal_cut import _direction, _project_distance
from .grown_edges import _seeds
from .plate_panels import camera_rays
from .rim_sampling import resample_rims
from .garment_shell import opening_loops


@dataclass(frozen=True)
class RimAxis:
    origin: tuple
    axis: tuple
    radius: float | None = None


def _outline_mask(points, shape):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint((points - 0.5) * 32).astype(np.int32)], 1, shift=5)
    return mask.astype(bool)


def smooth_outline(outline, *, limit=1.0):
    """Fit continuous splines to subpixel samples between persistent corners."""
    points = outline.points
    step = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    station = np.r_[0.0, np.cumsum(step[:-1])]
    total = step.sum()
    circ = np.r_[station - total, station, station + total]
    xyz = np.tile(points, (3, 1))
    previous = np.column_stack([np.interp(station - 6.0, circ, u) for u in xyz.T])
    following = np.column_stack([np.interp(station + 6.0, circ, u) for u in xyz.T])
    a, b = points - previous, following - points
    angle = np.arccos(
        np.clip(
            np.einsum("ij,ij->i", a, b)
            / np.maximum(1.0e-8, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)),
            -1.0,
            1.0,
        )
    )
    corners = []
    for i in np.argsort(-angle):
        if angle[i] < np.deg2rad(40):
            break
        distance = abs((station[corners] - station[i] + total / 2) % total - total / 2)
        if (distance > 13.0).all():
            corners.append(i)
    if not corners:
        corners = [0]
    corners.sort()
    result = points.copy()
    baseline = gaussian_filter1d(points, 2.0, axis=0, mode="wrap")
    for a, b in zip(corners, [*corners[1:], corners[0] + len(points)]):
        ids = np.arange(a, b + 1) % len(points)
        values = points[ids]
        s = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(baseline[ids], axis=0), axis=1))
        ]
        if len(ids) < 5 or np.any(np.diff(s) < 1.0e-8):
            continue
        weights = np.ones(len(ids))
        weights[[0, -1]] = 80.0
        low, high = 0.0, 1.0
        while high < 1024.0:
            candidate = np.column_stack(
                [make_smoothing_spline(s, v, w=weights, lam=high)(s) for v in values.T]
            )
            if np.linalg.norm(candidate - values, axis=1).max() > limit:
                break
            high *= 4.0
        best = values
        for _ in range(12):
            target = (low + high) / 2
            fitted = np.column_stack(
                [
                    make_smoothing_spline(s, v, w=weights, lam=target)(s)
                    for v in values.T
                ]
            )
            if np.linalg.norm(fitted - values, axis=1).max() <= limit:
                low, best = target, fitted
            else:
                high = target
        best[[0, -1]] = values[[0, -1]]
        result[ids[:-1]] = best[:-1]
    return DrawingOutline(
        result,
        outline.seen,
        outline.mirrored,
        _outline_mask(result, outline.mask.shape),
    ), corners


def _raster_support(mesh, camera, view, mask):
    xy, inv = project(mesh.vertices, camera, view)
    ids, _, _, _ = fill(xy[mesh.faces], mask.shape[::-1], -inv[mesh.faces])
    return ids >= 0


def cover_shoulders(mesh, camera, outlines, *, allowance=0.005, goal=0.995):
    """Raise the continuous support where the marked upper silhouette is high."""
    leading = {key: outlines[key].mask for key in ("000", "180")}
    start = {}
    for key, mask in leading.items():
        raster = _raster_support(mesh, camera, camera["views"][key], mask)
        start[key] = float(raster[mask].mean())
    for _ in range(5):
        votes = []
        for key, mask in leading.items():
            view = camera["views"][key]
            raster = _raster_support(mesh, camera, view, mask)
            top = np.argmax(mask, axis=0)
            surface = np.argmax(raster, axis=0)
            span = mask.any(axis=0) & raster.any(axis=0)
            upper_deficit = np.where(span, np.maximum(0.0, surface - top), 0.0)
            # Only raise stations which lack volume. Extend the same
            # correction over adjacent columns to avoid introducing ribs.
            needs = (upper_deficit > 0.5).astype(float)
            if not needs.any():
                continue
            pixel_per_m = view["focal_pixels"] / camera["distance_m"]
            delta = (
                gaussian_filter1d(upper_deficit + needs * allowance * pixel_per_m, 3.0)
                / pixel_per_m
            )
            influence = gaussian_filter1d(needs, 3.0)
            delta /= np.maximum(0.52, influence)
            xy, _ = project(mesh.vertices, camera, view)
            columns = np.arange(len(top)) + 0.5
            high = np.interp(xy[:, 0], columns, surface)
            dy = np.maximum(0.0, xy[:, 1] - high) / pixel_per_m
            local = np.clip(1 - dy / 0.105, 0.0, 1.0)
            votes.append(
                local
                * local
                * (3.0 - 2.0 * local)
                * np.interp(xy[:, 0], columns, delta, left=0.0, right=0.0)
            )
        if not votes:
            break
        rise = np.maximum.reduce(votes)
        if rise.max() < 0.00035:
            break
        points = mesh.vertices.copy()
        points[:, 1] += 0.85 * rise
        mesh.vertices = points
    completed = {}
    for key, mask in leading.items():
        raster = _raster_support(mesh, camera, camera["views"][key], mask)
        completed[key] = float(raster[mask].mean())
    return {
        "before": start,
        "after": completed,
        "pass": min(completed.values()) >= goal,
    }


def _surface_arc(mesh, camera, view, pixels, cosine=0.35):
    eye, rays = camera_rays(pixels, camera, view)
    points, ids, faces = [], [], []
    for q in range(0, len(pixels), 128):
        block = rays[q : q + 128]
        position, index, face = mesh.ray.intersects_location(
            np.broadcast_to(eye, block.shape), block, multiple_hits=False
        )
        if len(position):
            points.extend(position)
            ids.extend(index + q)
            faces.extend(face)
    index = np.asarray(ids, dtype=int)
    if not len(index):
        return np.empty((0, 3)), index
    points = np.asarray(points)
    normal = mesh.face_normals[np.asarray(faces)]
    faces_camera = np.einsum("ij,ij->i", normal, -rays[index]) > cosine
    return points[faces_camera], index[faces_camera]


def _chart(points, origin, axis):
    ref = np.eye(3)[np.argmin(abs(axis))]
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    relative = points - origin
    theta = np.arctan2(relative @ v, relative @ u) % (2 * np.pi)
    return theta, relative @ axis


def _path(theta, stations, resolution=180, fallback=0.0):
    """Keep measured arcs and use derivative-continuous joins in hidden sectors."""
    cells = (
        np.floor(theta / (2 * np.pi) * resolution).astype(int).clip(0, resolution - 1)
    )
    bins = np.unique(cells)
    if len(bins) < 5:
        return (
            np.linspace(0, 2 * np.pi, resolution, endpoint=False),
            np.full(resolution, fallback),
            [],
        )
    t = (bins + 0.5) * (2 * np.pi / resolution)
    values = np.array([np.median(stations[cells == i]) for i in bins])
    # Smooth a sampled arc without filtering through a gap.
    bridge = np.diff(np.r_[bins, bins[0] + resolution]) > 3
    starts = np.flatnonzero(np.roll(bridge, 1))
    if not len(starts):
        starts = np.array([0])
    derivative = np.zeros(len(bins))
    for start in starts:
        stop = start
        while not bridge[stop % len(bins)] and stop < start + len(bins) - 1:
            stop += 1
        ids = np.arange(start, stop + 1) % len(bins)
        if len(ids) < 2:
            continue
        stations_on_arc = np.unwrap(t[ids])
        values[ids] = gaussian_filter1d(values[ids], 1.25, mode="nearest")
        derivative[ids] = np.clip(
            np.gradient(values[ids], stations_on_arc), -0.12, 0.12
        )
    for j in np.flatnonzero(bridge):
        k = (j + 1) % len(t)
        span = (t[k] - t[j]) % (2 * np.pi)
        cap = max(0.025, abs(values[k] - values[j])) / max(0.04, span)
        derivative[[j, k]] = np.clip(derivative[[j, k]], -cap, cap)
    goals = np.linspace(0, 2 * np.pi, resolution, endpoint=False)
    spline = CubicHermiteSpline(
        np.r_[t[-1] - 2 * np.pi, t, t[0] + 2 * np.pi],
        np.r_[values[-1], values, values[0]],
        np.r_[derivative[-1], derivative, derivative[0]],
    )
    return (
        goals,
        spline(goals),
        [(float(t[j]), float(t[(j + 1) % len(t)])) for j in np.flatnonzero(bridge)],
    )


def cut_closed_rims(mesh, camera, outlines, openings, *, side_edges=None):
    """Use only front-facing arcs and complete each opening on its surface chart."""
    planes = [(x, np.asarray(x.axis) / np.linalg.norm(x.axis)) for x in openings]
    seeds = _seeds(mesh, planes)
    arcs = [[] for _ in openings]
    view_hits = {}
    for key in ("000", "180"):
        points, indices = _surface_arc(
            mesh, camera, camera["views"][key], outlines[key].points
        )
        if not len(points):
            continue
        distances = np.column_stack(
            [
                seed.query(points)[0]
                if seed is not None
                else np.linalg.norm(points - unit.origin, axis=1)
                for seed, (unit, _) in zip(seeds, planes)
            ]
        )
        identity = distances.argmin(axis=1)
        view_hits[key] = [int(np.sum(identity == i)) for i in range(len(planes))]
        for i in range(len(planes)):
            mask = identity == i
            if mask.any():
                arcs[i].append(points[mask])
    side_points = []
    for key, mask in (side_edges or {}).items():
        if key in ("090", "270") and mask.any():
            side_points.extend(
                _surface_arc(
                    mesh, camera, camera["views"][key], np.argwhere(mask)[:, ::-1] + 0.5
                )[0]
            )
    side_points = np.asarray(side_points).reshape(-1, 3)
    fields = []
    gaps = []
    for i, (opening, axis) in enumerate(planes):
        theta, height = _chart(mesh.vertices, opening.origin, axis)
        points = np.vstack(arcs[i]) if arcs[i] else np.empty((0, 3))
        t, s = _chart(points, opening.origin, axis)
        goal, curve, hidden = _path(t, s)
        if len(side_points):
            p, h = _chart(side_points, opening.origin, axis)
            for head, tail in hidden:
                span = (tail - head) % (2 * np.pi)
                t0 = (goal - head) % (2 * np.pi) / span
                centre = (head + span / 2) % (2 * np.pi)
                distance = abs((p - centre + np.pi) % (2 * np.pi) - np.pi)
                base = np.interp(centre, goal, curve, period=2 * np.pi)
                if distance.min() > 0.24:
                    continue
                choice = (distance < 0.24) & (abs(h - base) < 0.06)
                if choice.any():
                    delta = np.clip(np.median(h[choice]) - base, -0.012, 0.012)
                    blend = np.clip(t0, 0, 1)
                    curve += delta * (16 * blend**2 * (1 - blend) ** 2)
        field = np.interp(theta, goal, curve, period=2 * np.pi) - height
        # The lateral cone confines a shoulder opening to its socket.
        if opening.radius is not None:
            radial = np.linalg.norm(
                mesh.vertices - opening.origin - height[:, None] * axis, axis=1
            )
            keep_socket = radial - opening.radius
            field = np.maximum(field, keep_socket)
        fields.append(field)
        gaps.append(hidden)
    leading = []
    strengths = []
    for key in ("000", "180"):
        view = camera["views"][key]
        signed, _, _ = _project_distance(mesh, camera, view, outlines[key])
        leading.append(signed)
        strengths.append(np.sqrt(_direction(mesh, camera, view)))
    measures = np.stack(strengths)
    winner = np.argmax(measures, axis=0)
    visible = measures.max(axis=0)
    # Above the visibility cutoff the signed normal section of the traced
    # rim controls the cut. Edge-on vertices use the closed surface lines.
    follow = np.clip((visible - 0.35) / 0.35, 0.0, 1.0)
    follow = follow * follow * (3.0 - 2.0 * follow)
    face_value = np.stack(leading)[winner, np.arange(len(winner))]

    measured = np.asarray(fields)
    side_value = measured.min(axis=0)
    fused = measured + (follow * (face_value - side_value))[None, :]
    other = np.stack(
        [np.min(np.delete(measured, i, axis=0), axis=0) for i in range(len(measured))]
    )
    edges = mesh.edges_unique
    v0, v1 = edges.T
    graph = csr_matrix(
        (np.ones(2 * len(edges)), (np.r_[v0, v1], np.r_[v1, v0])),
        shape=(len(mesh.vertices),) * 2,
    )

    count = np.asarray(graph.sum(axis=1)).ravel()
    neighbour = graph.multiply(1 / np.maximum(1.0, count)[:, None]).tocsr()
    free = 0.56 * (1.0 - follow)
    for _ in range(12):
        fused += free * ((neighbour @ fused.T).T - fused)

    def closed_fields(width):
        limited = np.maximum(
            fused, 0.5 * (measured - other + width * (1.0 - 0.65 * follow))
        )
        for i, (opening, axis) in enumerate(planes):
            vertices = np.flatnonzero(limited[i] < 0)
            if not len(vertices):
                continue
            count, component = connected_components(
                graph[vertices][:, vertices], directed=False
            )
            if count <= 1:
                continue
            radius = mesh.vertices[vertices] - opening.origin
            along = radius @ axis
            cross = np.linalg.norm(radius - along[:, None] * axis, axis=1)
            # The disk containing the outward axis is the opening.
            pick = np.argmin(cross + 0.10 * np.maximum(0.0, -along))
            remove = vertices[component != component[pick]]
            limited[i, remove] = abs(limited[i, remove])
        return limited.min(axis=0)

    vertices, faces, rim = marked_patch(
        mesh.vertices, mesh.faces, closed_fields(0.006), largest=False
    )
    if len(opening_loops(rim)) != len(openings):
        vertices, faces, rim = marked_patch(
            mesh.vertices, mesh.faces, closed_fields(0.012), largest=False
        )
    vertices, faces, rim = resample_rims(vertices, faces, rim)
    surface_edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    left, right = surface_edges.T
    patch_graph = csr_matrix(
        (np.ones(len(left)), (left, right)), shape=(len(vertices),) * 2
    )
    components = connected_components(patch_graph, directed=False, return_labels=False)
    return (
        vertices,
        faces,
        rim,
        {
            "view_arcs": view_hits,
            "assumed_gaps": gaps,
            "rim_count": len(opening_loops(rim)),
            "components": components,
        },
    )

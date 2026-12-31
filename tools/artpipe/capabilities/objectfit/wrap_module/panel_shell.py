"""Construct a shell from two drawn panels and their shared boundary strips."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BPoly, RBFInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import Delaunay, cKDTree
import trimesh

from capabilities.garmentextract.projection import project
from .plate_panels import camera_rays, inside_outline, polygon_triangles
from .garment_shell import opening_loops
from garment_cut import _boundary

_CLEARANCE = 0.00415


@dataclass
class Panel:
    points: np.ndarray
    triangles: np.ndarray
    edges: dict
    tangent: dict
    bend: dict
    perimeter: int
    landmarks: dict


def _stations(points):
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return lengths / lengths[-1]


def _sample(points, stations):
    return np.column_stack(
        [np.interp(stations, _stations(points), v) for v in points.T]
    )


def _corner_signal(points, span=None):
    after = np.roll(points, -1, axis=0)
    length = np.linalg.norm(after - points, axis=1)
    s = np.r_[0.0, np.cumsum(length[:-1])]
    step = 0.024 * np.ptp(points[:, 1]) if span is None else span / 2
    a, b = [
        np.column_stack([np.interp(s + d, s, v, period=length.sum()) for v in points.T])
        for d in (-step, step)
    ]
    u, v = points - a, b - points
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return u, v


def drawn_corners(points, pixels_per_m):
    """Find turns over 45 degrees in a 10 mm window in the drawing."""
    a, b = _corner_signal(points, 0.010 * pixels_per_m)
    turning = (a * b).sum(axis=1)
    chosen = []
    for i in np.argsort(turning):
        if turning[i] >= np.cos(np.pi / 4):
            break
        if all(
            np.linalg.norm(points[i] - points[j]) > 0.004 * pixels_per_m for j in chosen
        ):
            chosen.append(int(i))
    return chosen


def back_panel_evidence(footprint, *, seen=None, occluded=None):
    """Require a rear mark or a nearer layer covering the expected rear footprint."""
    footprint = np.asarray(footprint, dtype=bool)
    if seen is not None and np.any(footprint & seen):
        return "measured"
    if (
        occluded is not None
        and footprint.any()
        and (footprint & occluded).sum() >= 0.5 * footprint.sum()
    ):
        return "occluded"
    return "open"


def reflected_rear(points, camera, *, neck_lift=0.0):
    """Carry a known front outline into a rear view with a hidden panel."""
    front, rear = (camera["views"][key] for key in ("000", "180"))
    relative = points[:, 0] - front["axis_column"]
    scale = rear["focal_pixels"] / front["focal_pixels"]
    bottom = points[:, 1].max()
    result = np.c_[
        rear["axis_column"] - scale * relative, bottom + scale * (points[:, 1] - bottom)
    ]
    height = np.ptp(result[:, 1])
    top = (result[:, 1] - result[:, 1].min()) < 0.40 * height
    taper = np.clip(1.0 - abs(relative) / (0.33 * np.ptp(relative)), 0.0, 1.0)
    result[top, 1] -= neck_lift * height * taper[top] ** 2
    return result


def measure_edges(points, centre):
    """Find join endpoints on the silhouette, using relative height and tangent."""
    x, y = points.T
    y = (y - y.min()) / np.ptp(y)
    u, v = _corner_signal(points)
    turn = abs(u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1])
    coast = {}
    neck = (abs(x - centre) < 0.09 * np.ptp(x)) & (y < 0.46)
    has_shoulders = neck.any() and y[neck].min() > 0.055
    for sign in (-1, 1):
        reach = (x - centre) * sign
        top = reach[(y < 0.29) & (reach > 0)]
        middle = reach[(y > 0.34) & (y < 0.55) & (reach > 0)]
        if len(top) and len(middle) and top.max() - middle.min() > 0.035 * np.ptp(x):
            has_shoulders = True

    def best(mask, score):
        if not mask.any():
            raise ValueError("An outline landmark is outside its measured span")
        return int(np.argmax(np.where(mask, score, -np.inf)))

    for side, sign in (("left", -1), ("right", 1)):
        reach = (x - centre) * sign
        reach /= reach.max()
        if has_shoulders:
            upper_width = reach[y < 0.30].max()
            inner = best(
                (reach > 0.18 * upper_width)
                & (reach < 0.86 * upper_width)
                & (y < 0.28),
                -y + 0.015 * turn,
            )
            outer = best(
                (reach > reach[inner] + 0.025 * upper_width) & (y < 0.29),
                reach - 0.65 * y + 0.05 * turn,
            )
            if outer != inner:
                coast[("shoulder", side)] = (inner, outer)

        lower = best((reach > 0.65) & (y > 0.72), y + 0.06 * turn + 0.02 * reach)
        if has_shoulders:
            # The side starts after the concave arm curve turns towards vertical.
            start = best(
                (reach > 0.58) & (y > 0.40) & (y < 0.73),
                reach + 0.10 * turn - 0.08 * abs(y - 0.57),
            )
        else:
            upper_width = reach[y < 0.40].max()
            start = best(
                (reach > 0.60 * upper_width) & (y < 0.40),
                -y + 0.14 * reach + 0.08 * turn,
            )
        coast[("side", side)] = (start, lower)
    return coast


def _chain(points, first, last):
    n = len(points)
    forward = (last - first) % n
    step = 1 if forward < n / 2 else -1
    length = forward if step > 0 else n - forward
    return (first + step * np.arange(length + 1)) % n


def _boundary_samples(outline, endpoints, pairs, spacing):
    """Place matching samples on each sewn edge and keep all named ends."""
    segments = {}
    for key, t in pairs.items():
        a, b = endpoints[key]
        chain = _chain(outline, a, b)
        patch = _sample(outline[chain], t)
        if chain[1] == (chain[0] + 1) % len(outline):
            segments[a] = (b, patch)
        else:
            segments[b] = (a, patch[::-1])
    keys = sorted(
        {0, *[i for pair in endpoints.values() for i in pair]}
        - {
            i
            for start, (stop, _) in segments.items()
            for i in (
                (start + np.arange(1, (stop - start) % len(outline))) % len(outline)
            )
        }
    )
    lookup = {}
    border = []
    for i, j in zip(keys, keys[1:] + keys[:1]):
        path = outline[(i + np.arange((j - i) % len(outline) + 1)) % len(outline)]
        if i in segments:
            stop, patch = segments[i]
            if stop != j:
                raise ValueError("The outline has overlapping join intervals")
        else:
            length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            patch = _sample(
                path, np.linspace(0, 1, max(2, int(np.ceil(length / spacing)) + 1))
            )
        lookup[i] = (len(border), len(patch) - 1)
        border.extend(patch[:-1])
    rims = {}
    landmarks = {}
    for key, (a, b) in endpoints.items():
        if key not in pairs:
            landmarks[key] = [lookup[a][0], lookup[b][0]]
            continue
        first, last = _chain(outline, a, b)[[0, -1]]
        reverse = first not in segments or segments[first][0] != last
        start, count = lookup[last if reverse else first]
        ids = (start + np.arange(count + 1)) % len(border)
        rims[key] = ids[::-1] if reverse else ids
        landmarks[key] = [int(rims[key][0]), int(rims[key][-1])]
    return np.asarray(border), rims, landmarks


def _panel_chart(border, spacing):
    edges = np.sort(
        np.c_[np.arange(len(border)), np.roll(np.arange(len(border)), -1)], axis=1
    )
    x, y = (
        np.arange(a, b, spacing) for a, b in zip(border.min(axis=0), border.max(axis=0))
    )
    grid = np.stack(np.meshgrid(x, y), axis=-1)
    grid[1::2, :, 0] += spacing / 2
    grid = grid.reshape(-1, 2)
    grid = grid[inside_outline(grid, border)]
    nearest = cKDTree(border).query(grid)[0]
    expected = set(map(tuple, edges))
    for distance in (0.65, 1.0, 1.6):
        chart = np.vstack([border, grid[nearest > spacing * distance]])
        facets = Delaunay(chart).simplices
        facets = facets[inside_outline(chart[facets].mean(axis=1), border)]
        segments, counts = np.unique(
            np.sort(trimesh.geometry.faces_to_edges(facets), axis=1),
            axis=0,
            return_counts=True,
        )
        if set(map(tuple, segments[counts == 1])) == expected:
            return chart, facets
    # Partition the polygon into triangles when a concave notch prevents a
    # planar Delaunay triangulation from retaining the marked boundary.
    ears = polygon_triangles(border)
    chart = list(border)
    sampled = {tuple(pair): pair for pair in edges}
    result = []
    for ear in ears:
        triangle = border[ear]
        basis = (triangle[1:] - triangle[0]).T
        coordinates = (grid - triangle[0]) @ np.linalg.inv(basis).T
        inside = grid[
            (coordinates > 1e-5).all(axis=1) & (coordinates.sum(axis=1) < 1 - 1e-5)
        ]
        boundary = []
        for a, b in zip(ear, np.roll(ear, -1)):
            pair = min(a, b), max(a, b)
            if pair not in sampled:
                length = np.linalg.norm(border[a] - border[b])
                t = np.linspace(0.0, 1.0, int(np.ceil(length / spacing)) + 1)[1:-1]
                nodes = (1 - t[:, None]) * border[pair[0]] + t[:, None] * border[
                    pair[1]
                ]
                inserted = np.arange(len(chart), len(chart) + len(nodes))
                sampled[pair] = np.r_[pair[0], inserted, pair[1]]
                chart.extend(nodes)
            boundary.extend(sampled[pair][1:-1])
        ids = np.r_[
            ear, boundary, np.arange(len(chart), len(chart) + len(inside))
        ].astype(int)
        chart.extend(inside)
        if len(ids) == 3:
            result.append(ids[None])
        else:
            points = np.asarray([chart[i] for i in ids])
            facets = Delaunay(points).simplices
            a, b, c = points[facets].transpose(1, 0, 2)
            u, v = b - a, c - a
            area = abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
            result.append(ids[facets[area > 1.0e-8]])
    return np.asarray(chart), np.vstack(result)


def _ray_depth(volume, eye, rays):
    origin = np.broadcast_to(eye, rays.shape)
    scale = np.einsum("ij,ij->i", rays, rays)
    depth = np.full(len(rays), np.nan)
    cosine = np.zeros(len(rays))
    for first in range(0, len(rays), 96):
        batch = slice(first, first + 96)
        points, index, face = volume.ray.intersects_location(
            origin[batch], rays[batch], multiple_hits=False
        )
        if not len(index):
            continue
        index += first
        depth[index] = (
            np.einsum("ij,ij->i", points - origin[index], rays[index]) / scale[index]
        )
        cosine[index] = np.einsum(
            "ij,ij->i", -volume.face_normals[face], rays[index]
        ) / np.sqrt(scale[index])
    return depth, cosine


def _smooth_depth(xy, depth, cosine, spacing):
    good = np.flatnonzero(cosine > 0.35)
    if len(good) < 6:
        raise ValueError(
            "The volume has too little camera-facing support for the panel"
        )
    # Thin the reliable samples uniformly over the chart. The interpolant
    # continues the depth smoothly across tangent edges and missing rays.
    cells = np.floor(xy[good] / (3 * spacing)).astype(int)
    order = np.argsort(-cosine[good])
    _, representative = np.unique(cells[order], axis=0, return_index=True)
    seed = good[order[representative]]
    interpolant = RBFInterpolator(
        xy[seed] / spacing, depth[seed], smoothing=2.0, degree=1
    )
    return interpolant


def _clearance(body, points):
    return np.concatenate(
        [
            -trimesh.proximity.signed_distance(body, points[i : i + 768])
            for i in range(0, len(points), 768)
        ]
    )


def _make_panel(volume, body, camera, view, border, edges, landmarks, spacing):
    xy, facets = _panel_chart(border, spacing)
    eye, rays = camera_rays(xy, camera, view)
    depth, cosine = _ray_depth(volume, eye, rays)
    interpolant = _smooth_depth(xy, depth, cosine, spacing)
    baseline = interpolant(xy / spacing)
    weight = np.clip((cosine - 0.35) / 0.28, 0.0, 1.0)
    weight = weight**2 * (3.0 - 2.0 * weight)
    # Fit the full rim with the same continuous depth chart. Unblended ray
    # readings can jump between facets even when the image outline is fair.
    distance = cKDTree(border).query(xy)[0]
    pixels_per_m = view["focal_pixels"] / camera["distance_m"]
    blend = np.clip(distance / (0.025 * pixels_per_m), 0.0, 1.0)
    weight *= blend**2 * (3.0 - 2.0 * blend)
    depth = baseline + weight * np.where(np.isfinite(depth), depth - baseline, 0.0)
    if body is not None:
        skin, _ = _ray_depth(body, eye, rays)
        depth = np.minimum(
            depth,
            np.where(
                np.isfinite(skin),
                skin - _CLEARANCE / np.linalg.norm(rays, axis=1),
                np.inf,
            ),
        )
    points = eye + depth[:, None] * rays
    if body is not None:
        for _ in range(2):
            clearance = _clearance(body, points)
            close = clearance < _CLEARANCE
            if not close.any():
                break
            _, _, face = trimesh.proximity.closest_point(body, points[close])
            alignment = np.einsum("ij,ij->i", body.face_normals[face], -rays[close])
            correction = np.minimum(
                0.018, (_CLEARANCE - clearance[close]) / np.maximum(0.28, alignment)
            )
            depth[close] -= correction
            points[close] = eye + depth[close, None] * rays[close]
    tangent, bend = {}, {}
    for key, ids in edges.items():
        line = xy[ids]
        along = np.gradient(line, axis=0)
        normal = np.column_stack([along[:, 1], -along[:, 0]])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        offset = 0.005 * pixels_per_m
        sign = np.where(inside_outline(line + normal * offset, border), -1.0, 1.0)
        inside = line - (sign * offset)[:, None] * normal
        samples = []
        for q in (inside, 2 * inside - line):
            _, inside_rays = camera_rays(q, camera, view)
            difference = interpolant(q / spacing) - interpolant(line / spacing)
            samples.append(eye + inside_rays * (depth[ids] + difference)[:, None])
        initial = points[ids] - samples[0]
        step = np.maximum(np.linalg.norm(initial, axis=1, keepdims=True), 0.002)
        direction = gaussian_filter1d(initial / step, 1.4, axis=0, mode="nearest")
        if key[0] == "side":
            # Limit the outward lateral component at a turning silhouette.
            away = rays[ids] / np.linalg.norm(rays[ids], axis=1, keepdims=True)
            direction = 0.18 * direction + 0.82 * away
        tangent[key] = direction / np.maximum(
            np.linalg.norm(direction, axis=1, keepdims=True), 1e-8
        )
        acceleration = (points[ids] - 2 * samples[0] + samples[1]) / step**2
        acceleration -= (acceleration * tangent[key]).sum(axis=1)[:, None] * tangent[
            key
        ]
        bend[key] = gaussian_filter1d(np.clip(acceleration, -12.0, 12.0), 2.0, axis=0)
    # The chart orientation is in image coordinates, which have downwards y.
    normals = np.cross(
        points[facets[:, 1]] - points[facets[:, 0]],
        points[facets[:, 2]] - points[facets[:, 0]],
    )
    if (normals @ (eye - points.mean(axis=0))).sum() < 0.0:
        facets = facets[:, ::-1]
    return Panel(points, facets, edges, tangent, bend, len(border), landmarks)


def _rim_tangent(panel, key):
    """Continue the free rim through both ends of a sewn edge."""
    indices = panel.edges[key]
    positions = panel.points[indices]
    tangent = panel.tangent[key].copy()
    step = 1 if (indices[1] - indices[0]) % panel.perimeter == 1 else -1
    progress = np.r_[0.0, np.linalg.norm(np.diff(positions, axis=0), axis=1).cumsum()]
    for index, direction, distance in (
        (indices[0], -step, progress),
        (indices[-1], step, progress[-1] - progress),
    ):
        candidates = (index + direction * np.arange(1, 5)) % panel.perimeter
        delta = panel.points[index] - panel.points[candidates]
        reach = np.linalg.norm(delta, axis=1)
        vector = delta[np.argmin(abs(reach - 0.008))]
        vector /= max(1e-8, np.linalg.norm(vector))
        influence = np.clip(1.0 - distance / 0.025, 0.0, 1.0)
        tangent += (
            (vector - tangent) * 0.65 * (influence**2 * (3 - 2 * influence))[:, None]
        )
    return tangent / np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)


def _strip(front, back, front_tangent, back_tangent, samples, bulge):
    delta = back - front
    length = np.linalg.norm(delta, axis=1, keepdims=True)
    t = np.linspace(0.0, 1.0, samples)[None, :, None]
    a = front + front_tangent * length * 0.36
    b = back + back_tangent * length * 0.36
    points = (
        (1 - t) ** 3 * front[:, None]
        + 3 * (1 - t) ** 2 * t * a[:, None]
        + 3 * (1 - t) * t * t * b[:, None]
        + t**3 * back[:, None]
    )
    return points + (16 * t**2 * (1 - t) ** 2) * bulge[:, None]


def _sewn_strip(front, back, start, end, start_bend, end_bend, count, bulge):
    chord = back - front
    span = np.maximum(np.linalg.norm(chord, axis=1, keepdims=True), 0.001)
    along = chord / span

    def follow(vector):
        forward = (vector * along).sum(axis=1, keepdims=True)
        cross = vector - forward * along
        return span * (np.clip(forward, 0.48, 1.0) * along + 0.68 * cross)

    def transverse(curvature):
        cross = curvature - (curvature * along).sum(axis=1, keepdims=True) * along
        return 0.5 * cross * span**2

    curve = BPoly.from_derivatives(
        [0.0, 1.0],
        [
            [front, follow(start), transverse(start_bend)],
            [back, follow(-end), transverse(end_bend)],
        ],
    )
    t = np.linspace(0.0, 1.0, count)[:, None, None]
    result = curve(t[:, 0, 0]) + 64 * t**3 * (1 - t) ** 3 * bulge
    return np.swapaxes(result, 0, 1)


def _silhouette_limits(points, camera, outlines, kind, side):
    """Keep the turning strip inside the leading silhouette where it is seen."""
    coordinate = 1 if kind == "shoulder" else 0
    opposite = 1 - coordinate
    interior = points[:, 1:-1].reshape(-1, 3).copy()
    movement = np.zeros_like(interior)
    movement[:, coordinate] = 0.001
    proposals = []
    for key in ("000", "180"):
        view = camera["views"][key]
        border = outlines[key].points
        extent = np.arange(
            np.floor(border[:, opposite].min()), np.ceil(border[:, opposite].max()) + 1
        )
        starts, stops = border, np.roll(border, -1, axis=0)
        a, b = starts[:, opposite], stops[:, opposite]
        slices = (extent[:, None] - a) / np.where(abs(b - a) > 1e-8, b - a, np.inf)
        valid = (slices > 0.0) & (slices <= 1.0)
        across = starts[:, coordinate] + slices * (
            stops[:, coordinate] - starts[:, coordinate]
        )
        maximum = kind == "side" and ((side > 0) == (key == "000"))
        limit = (
            np.max(np.where(valid, across, -np.inf), axis=1)
            if maximum
            else np.min(np.where(valid, across, np.inf), axis=1)
        )
        finite = np.isfinite(limit)
        xy, _ = project(interior, camera, view)
        shifted, _ = project(interior + movement, camera, view)
        edge = np.interp(xy[:, opposite], extent[finite], limit[finite])
        rate = (shifted[:, coordinate] - xy[:, coordinate]) * 1000
        change = (edge - xy[:, coordinate]) / rate
        advance = 1 if kind == "shoulder" else side
        proposals.append(np.minimum(0.0, change * advance) * advance)
    change = np.take_along_axis(
        np.asarray(proposals),
        np.argmax(np.abs(proposals), axis=0, keepdims=True),
        axis=0,
    )[0]
    change = gaussian_filter1d(
        np.clip(change, -0.010, 0.010).reshape(points.shape[0], -1),
        2.0,
        axis=0,
        mode="nearest",
    )
    t = np.linspace(0.0, 1.0, points.shape[1])[1:-1]
    # Relax the middle without replacing the position or tangent inherited
    # at the sewn ends. Conflicting projections are left measurable.
    points[:, 1:-1, coordinate] += change * (16 * t**2 * (1 - t) ** 2)
    return points


def _join_bulge(volume, body, camera, guide, front, back, a, b, kind, side):
    middle = _strip(front, back, a, b, 3, np.zeros_like(front))[:, 1]
    # Read the accepted volume across the strip, away from the skin.
    axis = (
        np.array([0.0, 1.0, 0.0]) if kind == "shoulder" else np.array([side, 0.0, 0.0])
    )
    distance = 0.40
    depth, _ = _ray_depth(
        volume, middle + axis * distance, np.broadcast_to(-axis, middle.shape)
    )
    lift = np.where(np.isfinite(depth), distance - depth, 0.0)
    if body is not None:
        # Start at the central trunk, so a separate arm across the line
        # cannot set the side-strip depth.
        centre = middle.copy()
        if kind == "side":
            centre[:, 0] = 0.5 * sum(volume.bounds[:, 0])
        else:
            centre[:, 1] -= 0.10
        depth, _ = _ray_depth(body, centre, np.broadcast_to(axis, centre.shape))
        required = np.where(
            np.isfinite(depth), (centre - middle) @ axis + depth + _CLEARANCE, -np.inf
        )
        lift = np.maximum(lift, required)
    lift = gaussian_filter1d(lift, 2.0, mode="nearest")
    if kind == "side":
        # Preserve the leading silhouette. A clearance conflict remains a
        # measurable conflict instead of moving the edge into the arms.
        lift = np.clip(lift, -0.017, 0.002)
    else:
        lift = np.clip(lift, -0.010, 0.028)
    correction = lift[:, None] * axis
    if guide is not None:
        view, edge = guide
        xy, _ = project(middle + correction, camera, view)
        # The profile hem guides the lower strip end. Taper over its last third.
        targets = edge[abs(edge[:, 0] - xy[-1, 0]) < 5.0]
        if len(targets):
            shift = np.clip(
                (xy[-1, 1] - np.quantile(targets[:, 1], 0.85))
                * camera["distance_m"]
                / view["focal_pixels"],
                -0.012,
                0.012,
            )
            correction[:, 1] += (
                shift * np.maximum(0.0, np.linspace(-2.0, 1.0, len(lift))) ** 2
            )
    return correction


def _strip_clearance(strip, body):
    width, steps = strip.shape[:2]
    t = np.linspace(0.0, 1.0, steps)[None, :]
    weight = 16.0 * t**2 * (1.0 - t) ** 2
    for _ in range(5):
        points = strip.reshape(-1, 3)
        clearance = _clearance(body, points).reshape(width, steps)
        change = np.clip(_CLEARANCE - clearance, 0.0, 0.014)
        if not change.any():
            break
        bad = np.argwhere(change > 0.00005)
        if not len(bad):
            break
        correction = np.zeros_like(strip)
        _, _, face = trimesh.proximity.closest_point(body, strip[tuple(bad.T)])
        directions = body.face_normals[face]
        for (row, col), normal, pivot in zip(bad, directions, strip[tuple(bad.T)]):
            distance = np.linalg.norm(strip - pivot, axis=2)
            fraction = np.clip(1.0 - distance / 0.060, 0.0, 1.0)
            influence = fraction**2 * (3.0 - 2.0 * fraction)
            amount = (
                change[row, col]
                * influence
                * np.minimum(1.0, weight / max(weight[0, col], 0.05))
            )
            larger = amount > np.linalg.norm(correction, axis=2)
            correction[larger] = amount[larger, None] * normal
        strip += correction
    return strip


def build_panel_shell(
    volume, camera, outlines, *, body=None, profiles=None, spacing=0.0035, joins=None
):
    """Build a sewn outer mesh. All dimensions are metres except image coordinates.

    Profiles supply side hem evidence as pixel curves keyed by angle. Joins can
    restrict the measured edge pairs when separate pieces meet only at some ends.
    """
    front = np.asarray(outlines["000"].points)
    if "180" not in outlines:
        view = camera["views"]["000"]
        pixel_scale = view["focal_pixels"] / camera["distance_m"]
        corners = {
            f"corner_{i}": (index, index)
            for i, index in enumerate(drawn_corners(front, pixel_scale))
        }
        panel = _make_panel(
            volume,
            body,
            camera,
            view,
            *_boundary_samples(front, corners, {}, spacing * pixel_scale),
            spacing * pixel_scale,
        )
        mesh = trimesh.Trimesh(panel.points, panel.triangles, process=False)
        rim = _boundary(mesh.faces)
        return (
            mesh,
            rim,
            {
                "joins": [],
                "rim_count": len(opening_loops(rim)),
                "landmarks": [panel.landmarks],
                "panel_vertices": [len(mesh.vertices)],
            },
        )
    rear = np.asarray(outlines["180"].points)
    front_view, rear_view = (camera["views"][key] for key in ("000", "180"))
    left, right = (
        measure_edges(outline, view["axis_column"])
        for outline, view in ((front, front_view), (rear, rear_view))
    )
    right = {
        (kind, "right" if side == "left" else "left"): edge
        for (kind, side), edge in right.items()
    }
    paired = sorted(left.keys() & right.keys())
    if joins is not None:
        paired = [key for key in paired if key[0] in joins]
    if not paired:
        raise ValueError("The drawings have no matching join edges")
    f_step, b_step = (
        spacing * v["focal_pixels"] / camera["distance_m"]
        for v in (front_view, rear_view)
    )
    stations = {}
    for key in paired:
        f, b = front[_chain(front, *left[key])], rear[_chain(rear, *right[key])]
        length = max(
            np.linalg.norm(np.diff(f, axis=0), axis=1).sum() / f_step,
            np.linalg.norm(np.diff(b, axis=0), axis=1).sum() / b_step,
        )
        stations[key] = np.linspace(0.0, 1.0, int(np.ceil(length)) + 1)
    for outline, edge, step in ((front, left, f_step), (rear, right, b_step)):
        occupied = {j for key in paired for j in _chain(outline, *edge[key])[1:-1]}
        for j in drawn_corners(outline, step / spacing):
            if j not in occupied:
                edge[("corner", str(j))] = (j, j)
    f = _make_panel(
        volume,
        body,
        camera,
        front_view,
        *_boundary_samples(front, left, stations, f_step),
        f_step,
    )
    b = _make_panel(
        volume,
        body,
        camera,
        rear_view,
        *_boundary_samples(rear, right, stations, b_step),
        b_step,
    )
    points = [f.points, b.points]
    faces = [f.triangles, b.triangles + len(f.points)]
    total = len(f.points) + len(b.points)
    panels = [len(f.points), len(b.points)]
    for kind, side in paired:
        key = kind, side
        a_ids, b_ids = f.edges[key], b.edges[key]
        a, d = f.points[a_ids], b.points[b_ids]
        u, v = _rim_tangent(f, key), _rim_tangent(b, key)
        sign = -1 if side == "left" else 1
        angle = "270" if sign < 0 else "090"
        guide = None
        if kind == "side" and profiles and angle in profiles:
            guide = camera["views"][angle], np.asarray(profiles[angle])
        correction = _join_bulge(volume, body, camera, guide, a, d, u, v, kind, sign)
        count = max(8, int(np.ceil(np.linalg.norm(d - a, axis=1).max() / spacing)) + 1)
        if kind == "side":
            # Fair the top of the strip towards the opening. Its loose edge
            # must continue into the arm opening instead of forming a horn.
            correction[: max(1, len(a) // 4), 0] -= (
                sign * 0.007 * (1.0 - np.linspace(0.0, 1.0, max(1, len(a) // 4))) ** 2
            )
        strip = _sewn_strip(a, d, u, v, f.bend[key], b.bend[key], count, correction)
        strip = _silhouette_limits(strip, camera, outlines, kind, sign)
        if body is not None:
            strip = _strip_clearance(strip, body)
        interior = strip[:, 1:-1].reshape(-1, 3)
        indices = np.column_stack(
            [
                a_ids,
                total + np.arange(len(interior)).reshape(len(a), -1),
                b_ids + len(f.points),
            ]
        )
        a0, a1 = indices[:-1, :-1].ravel(), indices[:-1, 1:].ravel()
        b0, b1 = indices[1:, :-1].ravel(), indices[1:, 1:].ravel()
        faces.append(np.r_[np.c_[a0, a1, b0], np.c_[b0, a1, b1]])
        points.append(interior)
        total += len(interior)
    mesh = trimesh.Trimesh(np.vstack(points), np.vstack(faces), process=False)
    trimesh.repair.fix_winding(mesh)
    rim = _boundary(mesh.faces)
    loops = opening_loops(rim)
    if len(mesh.split(only_watertight=False)) != 1 or len(loops) != len(paired):
        raise ValueError(
            "The paired edges do not form one shell with the expected rim count"
        )
    return (
        mesh,
        rim,
        {
            "joins": paired,
            "rim_count": len(loops),
            "landmarks": [f.landmarks, b.landmarks],
            "panel_vertices": panels,
        },
    )

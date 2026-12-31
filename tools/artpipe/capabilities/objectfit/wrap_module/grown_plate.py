"""Grow a rigid torso shell from sectional body and drawing evidence."""

import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, label, map_coordinates

from capabilities.garmentextract.projection import project
from garment_cut import cut_surface
from ..skin_shell import verify_shell
from .band_surface import section_surface
from .plate_panels import camera_rays


def drawn_sections(mask, camera, view, center, axis, levels):
    """Convert both drawn extremes to metric courses on the section's center plane."""
    rows = np.flatnonzero(mask.any(axis=1))
    pixels = mask[rows]
    limits = np.stack((pixels.argmax(axis=1), mask.shape[1] - pixels[:, ::-1].argmax(axis=1) - 1))
    span = limits[1] - limits[0]
    # At the neck and the hem only one side of the rim can be visible.
    # Those short rows describe the cut, not a narrowing of the shell.
    complete = span >= .70 * np.quantile(span, .85)
    rows, limits = rows[complete], limits[:, complete]
    result = []
    for columns in limits:
        eye, rays = camera_rays(np.c_[columns + .5, rows + .5], camera, view)
        across = 2 - axis
        points = eye + rays * ((center[across] - eye[across]) / rays[:, across])[:, None]
        order = points[:, 1].argsort()
        result.append(np.interp(levels, points[order, 1], points[order, axis]))
    return np.sort(result, axis=0)


def _rings(body, camera, outlines, center, levels, angles, offset):
    """Fair a body envelope and resolve the four projected section widths."""
    heights = np.broadcast_to(levels, (len(angles), len(levels)))
    sampled, _ = section_surface(body, center, angles, heights)
    center_xz = center[[0, 2]]
    depth = np.linalg.norm(sampled[:, :, [0, 2]] - center_xz, axis=2)
    depth = gaussian_filter(depth, (3.0, 3.5), mode=("wrap", "nearest"))
    directions = np.c_[np.sin(angles), np.cos(angles)]
    measured = []
    for axis, a, b in ((0, "000", "180"), (2, "090", "270")):
        first = drawn_sections(outlines[a], camera, camera["views"][a], center, axis, levels)
        second = drawn_sections(outlines[b], camera, camera["views"][b], center, axis, levels)
        measured.append(gaussian_filter1d((first + second) / 2, 2.7, axis=1))
    bounds = np.stack(measured, axis=-1)
    half = np.maximum(.012, (bounds[1] - bounds[0]) / 2)
    middle = (bounds[1] + bounds[0]) / 2
    # A smooth convex cross section at each height. Fairing along the axis
    # preserves the drawn chest bulge without copying folds and muscles.
    powers = np.sign(directions) * np.abs(directions)**.87
    drawn = middle + powers[:, None] * half
    relative = drawn - center_xz
    azimuth = np.arctan2(relative[:, :, 0], relative[:, :, 1]) % (2 * np.pi)
    by_angle = azimuth * len(angles) / (2 * np.pi)
    by_height = np.broadcast_to(np.arange(len(levels)), heights.shape)
    envelope = map_coordinates(depth, [by_angle, by_height], order=1, mode="grid-wrap")
    radius = np.linalg.norm(relative, axis=2)
    radial = relative / np.maximum(radius[:, :, None], 1e-9)
    extra = np.maximum(0, envelope + offset - radius)
    fair = drawn + radial * gaussian_filter(extra, (2, 3), mode=("wrap", "nearest"))[..., None]
    points = np.stack((fair[:, :, 0], heights, fair[:, :, 1]), axis=-1)
    return points, radial


def _clear_support(points, radial, body, marked, offset):
    """Fair bends out over the support while keeping the openings unfilled."""
    selected = marked > -.012
    shape = points.shape[:2]
    radial = np.stack((radial[:, :, 0], np.zeros(shape), radial[:, :, 1]), axis=-1)
    for _ in range(4):
        gap, normal = support_gap(body, points[selected])
        incidence = np.einsum("ij,ij->i", radial[selected], normal)
        usable = incidence > .4
        needed = np.maximum(0., offset + .001 - gap)
        if not (needed[usable] > .0005).any():
            break
        delta = np.zeros(shape)
        delta[selected] = np.where(usable, np.minimum(.028, needed / np.maximum(.4, incidence)), 0.)
        fair = gaussian_filter(delta, (2.2, 2.0), mode=("wrap", "nearest"))
        points += radial * fair[..., None]
    return points


def support_gap(body, points):
    """Measure against the actual support triangles, including long faces."""
    signed, normals = [], []
    for start in range(0, len(points), 512):
        sample = points[start:start + 512]
        contact, distance, triangles = trimesh.proximity.closest_point(body, sample)
        normal = body.face_normals[triangles]
        signed.append(distance * np.sign(np.einsum("ij,ij->i", sample - contact, normal)))
        normals.append(normal)
    return np.concatenate(signed), np.vstack(normals)


def _cut_field(points, angles, camera, masks, traces):
    value = np.zeros(points.shape[:2])
    total = np.zeros_like(value)
    for angle, mask in masks.items():
        view = camera["views"][angle]
        xy, inverse_depth = project(points.reshape(-1, 3), camera, view)
        signed = gaussian_filter(distance_transform_edt(mask) - distance_transform_edt(~mask), 1.6)
        sample = map_coordinates(signed, [xy[:, 1] - .5, xy[:, 0] - .5], order=1,
                                 mode="constant", cval=-100)
        sample /= view["focal_pixels"] * inverse_depth
        facing = np.maximum(0, np.cos(angles - np.deg2rad(view["turn"])))
        weight = facing[:, None]**6
        value += weight * sample.reshape(value.shape)
        total += weight
    field = value / np.maximum(total, 1e-12)
    trace_move = np.zeros_like(field)
    trace_weight = np.zeros_like(field)
    for angle, (xy, inside) in traces.items():
        view = camera["views"][angle]
        projected, depth = project(points.reshape(-1, 3), camera, view)
        col, row = projected.T
        x, y = np.asarray(xy).T
        boundary = np.interp(row, y, x)
        signed = inside * (col - boundary) / (view["focal_pixels"] * depth)
        local = np.clip(np.minimum(row - y[0], y[-1] - row) / 10., 0, 1)
        facing = np.maximum(0, np.cos(angles - np.deg2rad(view["turn"])))[:, None]
        # A traced camera sees only the near opening. Loose extrapolation of a
        # partial line would cut the shoulder itself or the opposite armhole.
        fade = np.clip((facing - .50) / .40, 0, 1) * local.reshape(field.shape)
        observed = signed.reshape(field.shape)
        trace_move += fade * np.clip(observed - field, -.055, .030)
        trace_weight += fade
    field += trace_move / np.maximum(1., trace_weight)
    return gaussian_filter(field, (1.75, 1.2), mode=("wrap", "nearest"))


def _fair_hem(mark, levels):
    """Trace one lower crossing per section and fair it as a closed curve."""
    occupied = mark > 0
    valid = occupied.any(axis=1)
    if not valid.any():
        return mark
    ring = np.arange(len(mark))
    first = np.maximum(1, occupied.argmax(axis=1))
    a, b = mark[ring, first - 1], mark[ring, first]
    lower = levels[first - 1] + (levels[first] - levels[first - 1]) * np.clip(
        -a / np.maximum(1e-12, b - a), 0, 1)
    lower = np.interp(ring, ring[valid], lower[valid], period=len(ring))
    lower = gaussian_filter1d(lower, 3.5, mode="wrap")
    distance = levels - lower[:, None]
    joined = np.clip(distance / .027, 0, 1)
    return np.where(distance <= .027, distance * (1 - joined) + mark * joined, mark)


def _torso_openings(mark, angles):
    """Keep the open neck and hem and the main opening for each arm."""
    count = len(mark)
    frames, _ = label(np.tile(mark <= 0, (3, 1)))
    groups = frames[count:2 * count]
    open_ends = np.unique(frames[:, [0, -1]])
    total = np.bincount(groups.ravel(), minlength=frames.max() + 1)
    keep = open_ends.tolist()
    for side in (-1, 1):
        section = np.sin(angles) * side > 1e-8
        area = np.bincount(groups[section].ravel(), minlength=len(total))
        area[(area * 2 <= total)] = 0
        area[open_ends] = 0
        if area.max(initial=0):
            keep.append(int(area.argmax()))
    discard = (mark < 0) & ~np.isin(groups, keep)
    return np.where(discard, -mark, mark)


def grow_torso_plate(body, camera, outlines, cut_masks, center, height_range, *,
                     traces=None, thickness=.0045, clearance=.003, columns=160, pitch=.003):
    """Build a plate with raised outer shell and a rolled, inward wall.

    Supply a torso support mesh and calibrated outer and cut masks separately.
    Cut masks can include completed edges behind occluders. The support must
    exclude limbs, which penetrate the open armholes by design.
    An optional trace is an ascending row sequence of xy pixels and its
    inside horizontal direction (+1 toward image right or -1 toward left).
    """
    start, end = height_range
    if end <= start or columns < 12 or pitch <= 0 or clearance < 0:
        raise ValueError("Supply positive section spacing, extent and nonnegative clearance")
    if not all(key in outlines and outlines[key].any() for key in ("000", "090", "180", "270")):
        raise ValueError("The torso needs four nonempty calibrated outlines")
    if not cut_masks or not all(mask.any() for mask in cut_masks.values()):
        raise ValueError("Supply at least one nonempty cut mask")
    levels = np.linspace(start, end, int(np.ceil((end - start) / pitch)) + 1)
    angles = np.linspace(0, 2 * np.pi, columns, endpoint=False)
    center = np.asarray(center)
    points, radial = _rings(body, camera, outlines, center, levels, angles, thickness + clearance)
    traces = traces or {}
    for points_on_edge, inside in traces.values():
        trace = np.asarray(points_on_edge)
        if (trace.ndim != 2 or trace.shape[1] != 2 or len(trace) < 2 or inside not in (-1, 1)
                or not np.all(np.isfinite(trace)) or not np.all(np.diff(trace[:, 1]) > 0)):
            raise ValueError("A partial edge needs ascending row coordinates and an inside direction")
    initial = _cut_field(points, angles, camera, cut_masks, traces)
    points = _clear_support(points, radial, body, initial, thickness + clearance)
    mark = _fair_hem(_cut_field(points, angles, camera, cut_masks, traces), levels)
    mark = _torso_openings(mark, angles)
    station = np.arange(len(levels) * columns).reshape(columns, len(levels))
    first, upper = station[:, :-1].ravel(), station[:, 1:].ravel()
    next_ring = np.roll(station, -1, axis=0)
    right, diagonal = next_ring[:, :-1].ravel(), next_ring[:, 1:].ravel()
    triangles = np.vstack((np.c_[first, right, diagonal], np.c_[first, diagonal, upper]))
    shell = cut_surface(points.reshape(-1, 3), triangles, mark.ravel(), thickness=thickness)
    verify_shell(trimesh.Trimesh(shell.closed_vertices, shell.closed_triangles, process=False))
    return shell


def torso_uv(points, faces, center):
    """Give the outside its own unrolled cylindrical chart with a rear seam."""
    delta = points - center
    angle = (np.arctan2(delta[:, 0], delta[:, 2]) + np.pi) / (2 * np.pi)
    height = 1 - (points[:, 1] - points[:, 1].min()) / np.ptp(points[:, 1])
    u = angle[faces]
    wraps = np.ptp(u, axis=1) > .5
    u = np.where(wraps[:, None] & (u < .5), u + 1, u)
    return np.stack((.006 + .940 * u, .012 + .963 * height[faces]), axis=-1)

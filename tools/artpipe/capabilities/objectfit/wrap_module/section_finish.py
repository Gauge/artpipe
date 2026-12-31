"""Continuous section adjustments for an exposed junction and a hanging front."""

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter
from scipy.spatial import cKDTree
from .smooth_sections import ramp, height, view, bounds
from capabilities.garmentextract.projection import project


def waist_course(upper, lower, rear_mark, camera, angle, depth):
    """Seat both cloth layers at one observed waist with a single tuck order."""
    span = rear_mark.sum(1)
    # A transverse band spans the trunk, unlike its narrower return marks.
    rows = np.flatnonzero(span >= span.max() * 0.72)
    if len(rows) == 0 or not span.max():
        raise ValueError("Supply the visible transverse band mask and rerun the fit.")
    runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
    run = max(runs, key=lambda ids: span[ids].sum())
    station = np.average(run, weights=span[run])
    seam = height(camera, angle, station, depth)
    edge = height(camera, angle, run[0], depth)
    lo = lower.vertices.copy()
    hi = upper.vertices.copy()
    old = lo[:, 1].max()
    # Six millimetres of overlap keeps the return behind the band even at oblique views.
    lo[:, 1] += (seam + 0.006 - old) * ramp(
        1 - (old - lo[:, 1]) / max(0.12, 2 * abs(seam - old))
    )
    # Carry the top ring out to the inner support at each angle. Fade
    # through the seat, leaving the free leg sections unchanged.
    loops = upper.section(plane_origin=[0, seam, 0], plane_normal=[0, 1, 0])
    if loops is None or not loops.discrete:
        raise ValueError(
            "The band misses its support. Check the transverse mark and rerun."
        )
    ring = max(loops.discrete, key=lambda path: np.ptp(path[:, 0]))
    center = np.median(lo[lo[:, 1] > seam - 0.025][:, [0, 2]], axis=0)

    def polar(points):
        v = points[:, [0, 2]] - center
        return np.arctan2(v[:, 0], v[:, 1]), np.linalg.norm(v, axis=1)

    theta, r = polar(ring)
    keep = r < np.quantile(r, 0.75) * 1.36
    count = 120
    bins = np.rint(theta * count / (2 * np.pi)).astype(int) % count
    support = np.zeros(count)
    np.maximum.at(support, bins[keep], r[keep])
    good = np.flatnonzero(support)
    support = np.interp(np.arange(count), good, support[good], period=count)
    support = gaussian_filter1d(support, 3, mode="wrap")
    for points, offset, blend in (
        (lo, 0.001, ramp((lo[:, 1] - seam + 0.115) / 0.115)),
        (hi, -0.009, ramp((edge + 0.040 - hi[:, 1]) / 0.05)),
    ):
        a, r = polar(points)
        limit = np.interp(
            a * count / (2 * np.pi), np.arange(count), support, period=count
        )
        move = (limit + offset - r) * blend * ramp((limit * 1.45 - r) / 0.05)
        if points is hi:
            move = np.minimum(0, move)
        points[:, 0] += move * np.sin(a)
        points[:, 2] += move * np.cos(a)
    return hi, lo, float(seam)


def grid_faces(n, m):
    i = np.arange(n * m).reshape(n, m)[:-1, :-1].ravel()
    return np.vstack(
        [np.column_stack([i, i + 1, i + m]), np.column_stack([i + 1, i + m + 1, i + m])]
    )


def open_front(supports, masks, camera, seam, clearance=0.004):
    """Loft a single front sheet between its measured continuous side edges."""
    mask = masks["000"]
    mid = round(view(camera, "000")["axis_column"])
    rows = np.flatnonzero(mask[:, mid])
    # Start below separate shoulder courses. These own their own meshes.
    if not len(rows):
        raise ValueError(
            "No continuous front mark crosses the axis. Check the front label and rerun."
        )
    run = max(np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1), key=len)
    top, bottom = run[[0, -1]]
    # The mean camera depth of the support sets the initial projection.
    support = np.vstack([m.vertices for m in supports])
    depth = np.median(support[support[:, 2] > 0, 2])
    upper = height(camera, "000", top, depth)
    lower = height(camera, "000", bottom, depth)
    y = np.linspace(lower, upper, 145)
    left, right = bounds(mask)
    scale = camera["distance_m"] / view(camera, "000")["focal_pixels"]
    width = gaussian_filter1d((right[run] - left[run]) * scale * 0.5, 0.015 / scale)
    if not lower < seam < upper:
        raise ValueError(
            "The transverse join is outside the front drawing. Register the masks and rerun."
        )
    r = np.interp(
        y, height(camera, "000", run, np.median(support[:, 2]))[::-1], width[::-1]
    )
    fronts = []
    sides = []
    for a in ("090", "270"):
        lo, hi = bounds(masks[a])
        good = np.flatnonzero((hi - lo) > 0.06 / scale)
        if not len(good):
            raise ValueError(
                f"No complete section in {a}. Check the profile label and rerun."
            )
        v = view(camera, a)
        c = v["axis_column"]
        sign = -np.sign(np.sin(np.deg2rad(v["turn"])))
        z = np.sort(
            (np.column_stack([lo[good], hi[good]]) - c)
            * sign
            * camera["distance_m"]
            / v["focal_pixels"],
            axis=1,
        )
        for values, results in zip(z.T, (sides, fronts)):
            results.append(np.interp(y, height(camera, a, good)[::-1], values[::-1]))
    front = gaussian_filter1d(np.mean(fronts, 0), 4)
    back = gaussian_filter1d(np.mean(sides, 0), 4)
    u = np.linspace(-np.pi / 2, np.pi / 2, 113)
    x = r[:, None] * np.sin(u)
    h = np.broadcast_to(y[:, None], x.shape).copy()
    z = back[:, None] + (front - back)[:, None] * np.cos(u)
    # In a strip of fixed physical width, envelope the closest support
    # in the viewing direction. The sheet remains open at the sides.
    wall = support
    from scipy.interpolate import RegularGridInterpolator

    step = 0.004
    gx = np.arange(-r.max() - 0.02, r.max() + 0.024, step)
    gy = np.arange(lower - 0.02, upper + 0.024, step)
    field = np.full((len(gy), len(gx)), -np.inf)
    j = np.rint((wall[:, 0] - gx[0]) / step).astype(int)
    i = np.rint((wall[:, 1] - gy[0]) / step).astype(int)
    ok = (j >= 0) & (i >= 0) & (j < len(gx)) & (i < len(gy))
    np.maximum.at(field, (i[ok], j[ok]), wall[ok, 2])
    field = maximum_filter(field, size=5)
    limit = RegularGridInterpolator(
        (gy, gx),
        np.maximum(field, back.min()),
        bounds_error=False,
        fill_value=back.min(),
    )((h, x))
    z = np.maximum(z, limit + clearance)
    for _ in range(5):
        z = np.maximum(gaussian_filter(z, (2, 3)), limit + clearance)
    v = np.stack((x, h, z), axis=-1).reshape(-1, 3)
    mesh = trimesh.Trimesh(v, grid_faces(*x.shape), process=False)
    return mesh


def distal_course(mesh, camera, mask, angle):
    """Recover the visible width and break of each far side of a paired section."""
    v = view(camera, angle)
    coords = mesh.vertices.copy()
    q, inv = project(coords, camera, v)
    scale = camera["distance_m"] / v["focal_pixels"]
    ids = np.unique(mesh.edges_unique[np.bincount(mesh.edges_unique_inverse) == 1])
    for side in (-1, 1):
        belongs = (q[:, 0] - v["axis_column"]) * side > 0
        ring = ids[belongs[ids] & (coords[ids, 1] < mesh.centroid[1])]
        side_mask = mask & ((np.arange(mask.shape[1]) - v["axis_column"]) * side > 0)
        contour = bounds(side_mask.T)[1]
        columns = np.flatnonzero(contour >= contour.max() - 0.06 / scale)
        if not len(columns) or not len(ring):
            continue
        mid = np.mean(coords[ring], axis=0)
        u = q[ring, 0]
        ratio = (np.ptp(columns) + 1) / np.ptp(u)
        low = ramp(1 - (coords[:, 1] - mid[1]) / 0.16) * belongs
        rear = ramp(0.5 + (mid[2] - coords[:, 2]) / 0.14)
        # Both sides share one opening, with a continuous transition
        # between front and rear observations at each lateral extremum.
        coords[:, 0] += (coords[:, 0] - mid[0]) * (ratio - 1) * low * rear
        xy, _ = project(coords, camera, v)
        target = np.interp(
            xy[:, 0], columns, gaussian_filter1d(contour[columns].astype(float), 4)
        )
        y = height(camera, angle, target, -coords[:, 2])
        coords[:, 1] += (y - mid[1]) * low * rear
    return coords


def round_thread(path, radius, segments=12):
    from scipy.interpolate import CubicSpline

    p = np.asarray(path)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    curve = CubicSpline(s, p, axis=0)
    t = np.linspace(0, s[-1], max(16, int(s[-1] / radius * 2)))
    tangent = curve(t, 1)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.cross(tangent, [0, 0, 1.0])
    normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=1, keepdims=True))
    phi = np.arange(segments) * 2 * np.pi / segments
    points = curve(t)[:, None] + radius * (
        np.cos(phi)[:, None] * normal[:, None]
        + np.sin(phi)[:, None] * np.cross(tangent, normal)[:, None]
    )
    indices = np.arange(len(t) * segments).reshape(-1, segments)
    faces = np.column_stack((indices, indices[:, 0])).ravel()[
        grid_faces(len(t), segments + 1)
    ]
    return trimesh.Trimesh(points.reshape(-1, 3), faces, process=False)


def tie_on(panel, station, diameter):
    """Independent cord and knot on a front sheet, to scale with the observed cord."""
    tree = cKDTree(panel.vertices[:, :2])

    def place(xy, h):
        d, i = tree.query(xy, k=6)
        z = np.average(panel.vertices[i, 2], axis=1, weights=1 / (d + 0.001))
        return np.column_stack((xy, z + h))

    x, y = station
    row = panel.vertices[abs(panel.vertices[:, 1] - y) < 0.008, 0]
    run = np.linspace(row.min(), row.max(), 90)
    parts = [
        round_thread(
            place(np.column_stack((run, np.full_like(run, y))), diameter * 0.6),
            diameter * 0.5,
        )
    ]
    for sign in (-1, 1):
        xy = np.array(
            [
                [0, 0],
                [sign * 2, -1],
                [sign * 3, -3],
                [sign * 2, -4],
                [sign, -2],
                [0, 0],
                [sign * 0.6, -3],
                [sign * 0.8, -7],
            ]
        )
        parts.append(
            round_thread(
                place(station + xy * diameter, diameter * 1.4), diameter * 0.43
            )
        )
    knot = trimesh.creation.icosphere(subdivisions=2, radius=diameter)
    knot.apply_translation(place(np.array([station]), diameter * 1.5)[0])
    return trimesh.util.concatenate(parts + [knot])

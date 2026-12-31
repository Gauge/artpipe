"""Place the existing cloth topology on smoothly varying measured sections."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.sparse import csr_matrix, diags

from capabilities.garmentextract.projection import project


def ramp(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def relax(mesh):
    i, j = mesh.edges_unique.T
    a = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(mesh.vertices),) * 2)
    a = a + a.T
    return diags(1 / np.maximum(1, a.sum(1).A1)) @ a


def view(camera, a):
    return camera["views"].get(a) or camera["views"][str(int(a))]


def height(camera, a, r, toward=0.0):
    v = view(camera, a)
    t = np.deg2rad(v.get("tilt_down_degrees", 0))
    slope = (v.get("middle_row", camera.get("middle_row")) - r) / v["focal_pixels"]
    return camera["height_m"] + (camera["distance_m"] - toward) * (
        slope * np.cos(t) - np.sin(t)
    ) / (np.cos(t) + slope * np.sin(t))


def bounds(mask):
    y, x = np.nonzero(mask)
    lo = np.full(len(mask), mask.shape[1])
    hi = np.full(len(mask), -1)
    np.minimum.at(lo, y, x)
    np.maximum.at(hi, y, x)
    return lo, hi


def span(camera, a, mask, ys, side, near, split):
    v = view(camera, a)
    c = v["axis_column"]
    sign = (
        np.sign(np.cos(np.deg2rad(v["turn"])))
        if a in ("000", "180")
        else -np.sign(np.sin(np.deg2rad(v["turn"])))
    )
    if split:
        mask = mask & ((np.arange(mask.shape[1]) - c) * sign * side >= 0)
    lo, hi = bounds(mask)
    sample = np.column_stack([np.zeros_like(ys), ys, np.zeros_like(ys)])
    sample[:, 2 if a in ("000", "180") else 0] = near
    xy, inv = project(sample, camera, v)
    valid = (hi - lo) > 0.8 * np.quantile((hi - lo)[hi > lo], 0.1)
    # The curved opening can reduce the last visible span to a single dot.
    # Continue the last complete section to the rim.
    widths = hi - lo
    valid &= widths >= 0.72 * maximum_filter1d(
        widths, max(3, round(0.09 * v["focal_pixels"] / camera["distance_m"]))
    )
    valid &= np.arange(len(valid)) > np.nonzero(mask)[0].min() + 0.05 * np.ptp(
        np.nonzero(mask)[0]
    )
    rows = np.flatnonzero(valid)
    x = np.stack([np.interp(xy[:, 1], rows, f[valid]) for f in (lo, hi)], 1)
    return np.sort(
        (x - xy[:, 0, None]) / (inv[:, None] * v["focal_pixels"] * sign), axis=1
    )


def section(camera, masks, ys, side, axis):
    fb = [
        span(camera, a, masks[a], ys, side, axis[:, 2], side != 0)
        for a in ("000", "180")
    ]
    lr = [
        span(camera, a, masks[a], ys, side, axis[:, 0], False) for a in ("090", "270")
    ]
    # Front owns inconsistent marks. An opposite view still contributes
    # where it agrees within the measured outline tolerance.
    width = fb[0] + np.clip(fb[1] - fb[0], -0.008, 0.008) * 0.5
    depth = np.mean(lr, axis=0)
    edges = gaussian_filter1d(
        np.stack([width, depth], axis=1), 0.030 / np.mean(np.diff(ys)), axis=0
    )
    return edges.mean(2), np.maximum(0.01, (edges[:, :, 1] - edges[:, :, 0]) * 0.5)


def support_limit(center, radii, ys, samples):
    # Grow a whole section instead of following individual support vertices.
    if not len(samples):
        return radii
    step = np.mean(np.diff(ys))
    station = np.rint((samples[:, 1] - ys[0]) / step).astype(int)
    valid = (station >= 0) & (station < len(ys))
    i = station[valid]
    offset = samples[valid][:, [0, 2]] - center[i]
    norm = np.linalg.norm(offset / np.maximum(0.001, radii[i] - 0.004), axis=1)
    factor = np.ones(len(ys))
    np.maximum.at(factor, i, norm)
    growth = gaussian_filter1d(
        maximum_filter1d(factor, max(1, round(0.08 / step))), 0.018 / step
    )
    return radii + np.minimum(0.008, radii * (growth[:, None] - 1))


def at(ys, values, y):
    return np.column_stack([np.interp(y, ys, col) for col in values.T])


def divided(mesh, masks, camera, joints, body, limb_labels, shoes=None):
    """Single upper opening and paired distal openings, in calibrated metres."""
    src = mesh.vertices.copy()
    smooth = relax(mesh)
    for _ in range(18):
        src = 0.4 * src + 0.6 * (smooth @ src)
    front = masks["000"]
    col = view(camera, "000")["axis_column"]
    mid = round(col)
    rows = np.nonzero(front)[0]
    opening = np.flatnonzero(front[:, mid - 2 : mid + 3].any(1))
    split = height(camera, "000", opening[-1])
    top = height(camera, "000", rows.min())
    bottom = height(camera, "000", rows.max())
    # The fork is the lowest midline point, even when the rear wall
    # of the upper opening approaches the bone axis.
    crossing = mesh.edges_unique[
        src[mesh.edges_unique[:, 0], 0] * src[mesh.edges_unique[:, 1], 0] <= 0
    ]
    if not len(crossing):
        raise ValueError(
            "No shared fork crosses the centre plane. Check the paired mesh and rerun."
        )
    old_split = src[crossing, 1].mean(1).min()
    y = np.interp(
        src[:, 1], [src[:, 1].min(), old_split, src[:, 1].max()], [bottom, split, top]
    )
    rim = np.unique(mesh.edges_unique[np.bincount(mesh.edges_unique_inverse) == 1])
    high = rim[src[rim, 1] > old_split]
    ankle = rim[src[rim, 1] < old_split]
    gap = np.zeros(len(src))
    for _ in range(120):
        gap[ankle] = bottom - y[ankle]
        gap[high] = top - y[high]
        gap = smooth @ gap
    gap[high] = top - y[high]
    gap[ankle] = bottom - y[ankle]
    y += gap
    ys = np.linspace(bottom, top, max(32, int((top - bottom) / 0.005)))
    origin = np.zeros((len(ys), 3))
    center, radii = section(camera, masks, ys, 0, origin)
    trunk = body[
        (body[:, 1] > split)
        & (body[:, 1] <= top + 0.004)
        & np.isin(limb_labels, [0, 3, 4])
    ]
    # Each half section has its own support. A deep belly must never
    # grow the rear radius, or vice versa.
    step = ys[1] - ys[0]
    reach = max(1, round(0.06 / step))
    lower = center - radii
    upper = center + radii
    hold = ys >= top - 0.075
    lower[hold] = lower[~hold][-1]
    upper[hold] = upper[~hold][-1]
    center = (upper + lower) * 0.5
    station = np.rint((trunk[:, 1] - bottom) / step).astype(int).clip(0, len(ys) - 1)
    width = upper[:, 0] - lower[:, 0]
    dx = (
        2 * (trunk[:, 0] - (upper[station, 0] + lower[station, 0]) / 2) / width[station]
    )
    profile = np.sqrt(np.maximum(0.10, 1 - dx**2))
    for sign, limit in ((1, upper), (-1, lower)):
        # Fit front and back to their own envelope at this height.
        depth = sign * (trunk[:, 2] - center[station, 1])
        addition = np.maximum(
            0,
            (depth + 0.004) / profile - sign * (limit[station, 1] - center[station, 1]),
        )
        extra = np.zeros(len(ys))
        np.maximum.at(extra, station, addition)
        limit[:, 1] += sign * np.minimum(
            0.008, gaussian_filter1d(maximum_filter1d(extra, reach), reach / 3)
        )
        limit[hold, 1] = sign * np.max(sign * limit[hold, 1])
        limit[:] = gaussian_filter1d(limit, 0.023 / step, axis=0, mode="nearest")
    center = (lower + upper) * 0.5
    radii = (upper - lower) * 0.5
    radial = src[:, [0, 2]] - at(ys, center, y)

    def ellipse(delta, r):
        return delta / np.maximum(
            1e-7, np.linalg.norm(delta / r, axis=1, keepdims=True)
        )

    trunk = at(ys, center, y) + ellipse(radial, at(ys, radii, y))
    out = src.copy()
    out[:, 1] = y
    from scipy.sparse.csgraph import dijkstra

    edge = mesh.edges_unique[np.bincount(mesh.edges_unique_inverse) == 1]
    rim = np.unique(edge)
    graph = csr_matrix(
        (mesh.edges_unique_length, mesh.edges_unique.T), shape=(len(src), len(src))
    )
    dist = []
    for sign in (1, -1):
        seeds = rim[(src[rim, 0] * sign > 0) & (src[rim, 1] < old_split)]
        dist.append(dijkstra(graph, directed=False, indices=seeds, min_only=True))
    # At the fork the two facing walls can both cross the sagittal plane.
    # A shared coordinate is not a shared vertex.
    left = np.where(src[:, 1] < old_split, dist[0] < dist[1], src[:, 0] > 0)
    # Unroll each opening as a single periodic chart. The old wrap can
    # double back across the foot. Use distance along cloth at its lip.
    distance = np.minimum(*dist)
    fraction = ramp(1 - (y - bottom) / 0.26)
    y += fraction * (bottom + 0.72 * distance - (y))
    out[:, 1] = y
    legs = []
    for sign, bone in [(1, "left"), (-1, "right")]:
        leg = np.array([joints[bone + k] for k in ("Foot", "LowerLeg", "UpperLeg")])
        axis = at(leg[:, 1], leg, ys)
        leg_center, r = section(camera, masks, ys, sign, axis)
        selected = (
            (body[:, 0] * sign > 0)
            & (body[:, 1] < split - 0.04)
            & np.isin(limb_labels, [3, 4])
        )
        samples = body[selected]
        samples = samples[samples[:, 1] > leg[0, 1] + 0.055]
        r = support_limit(leg_center, r, ys, samples)
        # Only complete rings can set the width at a curved opening.
        # Project the last full section down to the arched boundary.
        if shoes is not None:
            end = np.searchsorted(ys, bottom + 0.125)
            for field in (leg_center, r):
                field[:end] = field[end]
                field[:] = gaussian_filter1d(
                    field, 0.030 / step, axis=0, mode="nearest"
                )
        ids = left if sign > 0 else ~left
        legs.append((ids, leg_center, r))
        h = y[ids]
        delta = src[ids][:, [0, 2]] - at(ys, axis[:, [0, 2]], h)
        lip_ids = np.flatnonzero(ids)
        selected_edges = edge[ids[edge].all(1) & (src[edge, 1] < old_split).all(1)]
        links = {}
        for a, b in selected_edges:
            links.setdefault(a, []).append(b)
            links.setdefault(b, []).append(a)
        if not links or any(len(pair) != 2 for pair in links.values()):
            raise ValueError(
                "The distal section has no continuous rim. Check the opening labels and rerun."
            )
        loop = list(selected_edges[0])
        while loop[-1] != loop[0]:
            x0, x1 = links[loop[-1]]
            loop.append(x1 if x0 == loop[-2] else x0)
        if len(loop) - 1 != len(links):
            raise ValueError(
                "A distal chart has multiple rims. Check the limb labels and rerun."
            )
        ring = np.searchsorted(lip_ids, loop[:-1])
        phase = np.unwrap(np.arctan2(delta[ring, 0], delta[ring, 1]))
        uniform = (
            np.sign(phase[-1] - phase[0]) * np.arange(len(ring)) * 2 * np.pi / len(ring)
        )
        phase = uniform + np.median(phase - uniform)
        direction = delta / np.maximum(
            1.0e-8, np.linalg.norm(delta, axis=1, keepdims=True)
        )
        band = h < bottom + 0.24
        lap = smooth.tocsr()[lip_ids[band]][:, lip_ids]
        for _ in range(220):
            direction[ring] = np.column_stack((np.sin(phase), np.cos(phase)))
            direction[band] = lap @ direction
        direction[ring] = np.column_stack((np.sin(phase), np.cos(phase)))
        delta = direction
        local = at(ys, leg_center, h) + ellipse(delta, at(ys, r, h))
        # Merge the two round sections continuously across the fork.
        mix = ramp((h - split + 0.020) / 0.12)
        if shoes is not None:
            from scipy.spatial import cKDTree

            # Let the front of the open tube break over the vamp. The
            # outsole ahead of that crossing is not under the cloth.
            foot = shoes[shoes[:, 0] * sign > 0]
            tree = cKDTree(foot[:, [0, 2]])
            low = h < bottom + 0.20
            theta = np.arctan2(delta[low, 0], delta[low, 1])
            angle = np.arange(144) * np.pi / 72
            rays = np.column_stack((np.sin(angle), np.cos(angle)))
            xz = leg_center[0] + ellipse(rays, r[0])
            near = tree.query(xz, k=16)[1]
            stop = foot[near, 1].max(1) + 0.004
            bottom_curve = np.maximum(0.0, stop - bottom)
            # Fit a periodic hem curve, with the front evidence governing
            # the break. Each profile supplies the lateral turn of the edge.
            from scipy.ndimage import median_filter

            needed = []
            lip = np.column_stack((xz[:, 0], np.full(len(xz), bottom), xz[:, 1]))
            for a in ("000", "180", "090", "270"):
                v = view(camera, a)
                xy, inv = project(lip, camera, v)
                contour = bounds(masks[a].T)[1]
                good = np.flatnonzero(
                    contour
                    >= np.nonzero(masks[a])[0].max()
                    - 0.09 * v["focal_pixels"] / camera["distance_m"]
                )
                u = np.interp(xy[:, 0], good, median_filter(contour[good], 5))
                yaw = np.deg2rad(v["turn"])
                near = xz[:, 0] * np.sin(yaw) + xz[:, 1] * np.cos(yaw)
                needed.append(height(camera, a, u, near) - bottom)
            # The return behind the shoe has its own outline. Blend
            # across the two profile tangencies without a corner.
            level = np.maximum(needed[0], np.minimum(needed[2], needed[3]) - 0.016)
            level = np.maximum(level - 0.005, bottom_curve)
            levels = gaussian_filter1d(level, 3, mode="wrap")
            bottom_curve = np.interp(theta, angle, levels, period=2 * np.pi)
            moved = h.copy()
            moved[low] += bottom_curve * ramp(1 - (h[low] - bottom) / 0.20)
            out[ids, 1] = moved
        outer = trunk[ids]
        local[:, 0] = sign * np.maximum(0.002, sign * local[:, 0])
        # A single section at the saddle has two sides meeting at x=0.
        # Pin the midline, fading to full angular span outside the fork.
        join = ramp(abs(src[ids, 0]) / 0.065)
        blend = ramp((h - split + 0.075) / 0.10)
        local[:, 0] *= 1 - blend * (1 - join)
        outer[:, 0] *= join + (1 - join) * ramp((h - split - 0.04) / 0.10)
        fade = (1 - ramp((h - split - 0.025) / 0.12)) * (
            1 - ramp(abs(radial[ids, 1]) / 0.065)
        )
        outer[:, 1] += fade * (local[:, 1] - outer[:, 1])
        out[ids, 0] = local[:, 0] * (1 - mix) + outer[:, 0] * mix
        out[ids, 2] = local[:, 1] * (1 - mix) + outer[:, 1] * mix

    level = out[ankle].copy()
    for _ in range(85):
        out[ankle] = level
        out += 0.55 * (smooth @ out - out)
    # Hold the whole rim in one plane while fairing its junction.
    for _ in range(50):
        out[ankle] = level
        out[high, 1] = top
        out[:, 1] += 0.65 * (smooth @ out[:, 1] - out[:, 1])
    out[high, 1] = top
    for ids, c, r in legs:
        h = out[ids, 1]
        mid = at(ys, c, h)
        delta = out[ids][:, [0, 2]] - mid
        shift = (ellipse(delta, at(ys, r, h)) - delta) * ramp((split - h) / 0.10)[
            :, None
        ]
        out[ids, 0] += shift[:, 0]
        out[ids, 2] += shift[:, 1]
    pos = out[:, [0, 2]]
    mid = at(ys, center, out[:, 1])
    on_volume = mid + ellipse(pos - mid, at(ys, radii, out[:, 1]))
    out[:, [0, 2]] += (on_volume - pos) * ramp((out[:, 1] - split - 0.075) / 0.10)[
        :, None
    ]
    return out


def sleeve_sections(masks, camera, start, end, elbow, body):
    # Use an orthonormal frame around the covered bone chain.
    axis = end - start
    length = np.linalg.norm(axis)
    axis = axis / length
    across = np.array([-axis[1], axis[0], 0.0])
    across /= np.linalg.norm(across)
    frame = np.array([across, np.cross(axis, across)])
    stations = np.linspace(0, length, 100)
    offset = elbow - start
    bend = offset @ axis
    centers = np.interp(stations, [0, bend, length], [0, 1, 0])[:, None] * (
        offset @ frame.T
    )
    centers = gaussian_filter1d(centers, 0.04 / stations[1], axis=0)
    line = start + stations[:, None] * axis + centers @ frame
    spread = np.linspace(-length * 0.4, length * 0.4, 201)
    dimensions = []
    for direction, angles in zip(frame, (("000", "180"), ("090", "270"))):
        grid = line[:, None] + spread[None, :, None] * direction
        extents = []
        for a in angles:
            xy, _ = project(grid.reshape(-1, 3), camera, view(camera, a))
            x, y = np.rint(xy).astype(int).T
            mask = masks[a]
            seen = mask[y.clip(0, len(mask) - 1), x.clip(0, mask.shape[1] - 1)].reshape(
                grid.shape[:2]
            )
            extent = np.minimum(
                np.max(np.where(seen, spread, 0), 1),
                np.max(np.where(seen, -spread, 0), 1),
            )
            # A joined silhouette can hide the inboard side. The
            # outboard distance is still measured without the trunk.
            if a in ("000", "180"):
                outer = np.max(np.where(seen, spread * np.sign(start[0]), 0), 1)
                extent = np.where(outer < 0.31 * length, outer, extent)
            extents.append(extent)
        radius = np.mean(extents, 0)
        valid = (radius > length * 0.10) & (radius < 0.35 * length)
        fallback = dimensions[0] if dimensions else np.full(len(stations), length * 0.2)
        dimensions.append(
            np.interp(stations, stations[valid], radius[valid])
            if valid.any()
            else fallback
        )
    radii = np.column_stack(dimensions)
    radii[:, 1] = np.clip(radii[:, 1], radii[:, 0] * 0.85, radii[:, 0] * 1.15)
    radii = gaussian_filter1d(radii, 0.030 / stations[1], axis=0)
    offset = body - start
    sample = np.column_stack((offset @ frame[0], offset @ axis, offset @ frame[1]))
    # On the profile the far outline of the exposed sleeve sets
    # the posterior limit. Keep the elbow side even at the bend.
    limits = [
        span(camera, a, masks[a], line[:, 1], 0, line[:, 0], False)[:, 0]
        for a in ("090", "270")
    ]
    back = np.mean(limits, axis=0)
    depth = np.maximum(0.0, line[:, 2] - back - radii[:, 1])
    move = gaussian_filter1d(np.minimum(depth, 0.6 * radii[:, 1]), 0.04 / stations[1])
    centers[:, 1] -= 0.5 * move
    radii[:, 1] += 0.5 * move
    # Samples within the proximal joint are supported by the central tube.
    outside = sample[:, 1] > 0.18 * length
    radii = support_limit(centers, radii, stations, sample[outside])
    radii = gaussian_filter1d(radii, 0.03 / stations[1], axis=0)
    return axis, frame, stations, radii, centers


def envelope(ys, center, radii, samples, y, radial):
    """Smooth the positive radial clearance deficit over 60 mm of cloth."""
    from scipy.ndimage import maximum_filter, gaussian_filter, map_coordinates

    scale = np.median(radii)
    count = max(24, round(2 * np.pi * scale / 0.005))
    step = ys[1] - ys[0]
    offset = samples[:, [0, 2]] - at(ys, center, samples[:, 1])
    length = np.linalg.norm(offset, axis=1)

    def coords(h, d):
        angle = np.arctan2(d[:, 1], d[:, 0])
        return np.vstack(((h - ys[0]) / step, (angle * count / (2 * np.pi)) % count))

    uv = coords(samples[:, 1], offset)
    i, j = np.rint(uv).astype(int)
    unit = offset / np.maximum(length[:, None], 1.0e-8)
    radius = 1 / np.maximum(
        1.0e-6, np.linalg.norm(unit / at(ys, radii, samples[:, 1]), axis=1)
    )
    field = np.zeros((len(ys), count))
    np.maximum.at(field, (i.clip(0, len(ys) - 1), j % count), length + 0.004 - radius)
    widths = np.array([0.080 / step, 0.080 * count / (scale * 2 * np.pi)])
    modes = ("nearest", "wrap")
    field = maximum_filter(field, size=np.ceil(widths).astype(int), mode=modes)
    field = gaussian_filter(field, widths / 3, mode=modes)
    return np.minimum(
        0.008, map_coordinates(field, coords(y, radial), mode="grid-wrap", order=1)
    )


def upper_shell(mesh, masks, camera, joints, body, limb_labels):
    smooth = relax(mesh)
    src = mesh.vertices.copy()
    for _ in range(50):
        src += 0.6 * (smooth @ src - src)
    arms = [(joints[s + "UpperArm"], joints[s + "Hand"]) for s in ("left", "right")]
    shoulder = np.mean([p[0][1] for p in arms])
    side = np.mean([abs(p[0][0]) for p in arms])
    ys = np.linspace(src[:, 1].min(), src[:, 1].max(), 128)
    center, radii = section(camera, masks, ys, 0, np.zeros((len(ys), 3)))
    # Isolate the central run when the paired tubes are separated.
    fronts = []
    for a in ("000", "180"):
        v = view(camera, a)
        m = masks[a]
        xy, inv = project(
            np.column_stack((np.zeros(len(ys)), ys, center[:, 1])), camera, v
        )
        c = round(v["axis_column"])
        rows = m[xy[:, 1].round().astype(int).clip(0, len(m) - 1)]
        widths = (np.argmin(rows[:, c:], 1) + np.argmin(rows[:, c::-1], 1)) / (
            2 * inv * v["focal_pixels"]
        )
        complete = (widths > side * 1.12) & (widths < side * 1.48) & (ys < shoulder)
        if complete.any():
            fronts.append(np.interp(ys, ys[complete], widths[complete]))
    if fronts:
        radii[:, 0] = np.mean(fronts, axis=0)
    center[:, 0] = 0
    first = np.searchsorted(
        ys, height(camera, "000", np.where(masks["000"])[0].max()) + 0.055
    )
    if first < len(ys):
        center[:first] = center[first]
        radii[:first] = radii[first]
    # Limit the axial extent to the last complete trunk cross-section.
    head = ramp((ys - shoulder) / (ys[-1] - shoulder))
    radii[:, 0] = radii[:, 0] * (1 - head) + side * 0.48 * head
    radii[:, 1] = np.minimum(radii[:, 1], radii[:, 0] * 1.1)
    step = ys[1] - ys[0]
    samples = body[(limb_labels == 0) & (body[:, 1] < ys[-1])]
    for j in range(2):
        lo = center[:, j] - radii[:, j]
        hi = center[:, j] + radii[:, j]
        valid = samples[:, 1] > ys[0]
        idx = np.rint((samples[valid, 1] - ys[0]) / step).astype(int)
        np.minimum.at(lo, idx, samples[valid, 2 * j] - 0.004)
        np.maximum.at(hi, idx, samples[valid, 2 * j] + 0.004)
        center[:, j] = gaussian_filter1d(0.5 * (lo + hi), 0.03 / step)
        radii[:, j] = gaussian_filter1d(0.5 * (hi - lo), 0.03 / step)
    h = src[:, 1]
    mid = at(ys, center, h)
    radial = src[:, [0, 2]] - mid
    norm = np.maximum(0.1, np.linalg.norm(radial / at(ys, radii, h), axis=1))
    out = src.copy()
    base = radial / norm[:, None]
    extra = envelope(ys, center, radii, samples[samples[:, 1] >= ys[0]], h, radial)
    out[:, [0, 2]] = (
        mid
        + base
        + extra[:, None]
        * base
        / np.maximum(0.001, np.linalg.norm(base, axis=1, keepdims=True))
    )
    for i, (start, end) in enumerate(arms):
        axis, frame, stations, sizes, centers = sleeve_sections(
            masks,
            camera,
            start,
            end,
            joints[("left", "right")[i] + "LowerArm"],
            body[limb_labels == i + 1],
        )
        off = src - start
        s = off @ axis
        line = at(stations, centers, s)
        delta = off @ frame.T - line
        d = np.maximum(0.1, np.linalg.norm(delta / at(stations, sizes, s), axis=1))
        local = (
            start
            + np.maximum(s, 0)[:, None] * axis
            + (line + delta / d[:, None]) @ frame
        )
        # Blend by proximity to the two volume boundaries.
        margin = (norm - 1) * side - (d - 1) * sizes[:, 0].mean()
        blend = ramp(0.5 + margin / 0.105) * ramp((s + 0.09) / 0.18)
        # Past the side wall only the limb owns the chart.
        blend = np.maximum(
            blend, ramp((abs(src[:, 0]) - side) / 0.10) * (src[:, 0] * start[0] > 0)
        )
        out += (local - out) * blend[:, None]
    for _ in range(160):
        out += 0.6 * (smooth @ out - out)
    return out


def volume(mesh, masks, camera, joints, body, limb_labels, shoes=None):
    from scipy.sparse.csgraph import connected_components

    edge = mesh.edges_unique[np.bincount(mesh.edges_unique_inverse) == 1]
    _, ids = np.unique(edge, return_inverse=True)
    i, j = ids.reshape(-1, 2).T
    if not len(i) or np.any(np.bincount(ids.ravel()) != 2):
        raise ValueError(
            "Supply a single exterior with closed, disjoint boundary loops and rerun."
        )
    n = len(i)
    graph = csr_matrix((np.ones(n), (i, j)), shape=(n, n))
    openings = connected_components(graph, directed=False, return_labels=False)
    if openings == 4:
        return upper_shell(mesh, masks, camera, joints, body, limb_labels)
    if openings == 3:
        return divided(mesh, masks, camera, joints, body, limb_labels, shoes)
    raise ValueError(
        f"Found {openings} openings. Check the paired limb boundaries before fitting."
    )

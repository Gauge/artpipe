"""Fair open side edges, planar turned bands and folded leaves on a cloth shell."""

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from .smooth_sections import ramp
from .section_finish import grid_faces


def fair_sides(grid, seam, half_span, side_depth, supports, clearance=0.009):
    """Keep the front fixed and fair the returns toward two profile marks."""
    out = grid.copy()
    y = out[:, 0, 1]
    t = np.clip((seam - y) / (seam - y.min()), 0, 1)
    u = np.linspace(-1, 1, out.shape[1])
    transition = ramp((seam + 0.048 - y) / 0.048)
    # A short quadratic return to the horizontal hem keeps the corner square.
    depth = np.interp(t, [0, 1], side_depth)
    span = np.interp(t, [0, 1], half_span)
    wall = np.vstack([s.vertices for s in supports])
    for sign in (-1, 1):
        side = u * sign > 0
        theta = np.abs(u[side]) * np.pi / 2
        s = np.sin(theta)
        c = np.cos(theta)
        weight = transition[:, None] * ramp((s - 0.43) / 0.5)
        # Each section follows the same quarter ellipse at its free edge.
        x = span[:, None] * s
        z = depth[:, None] + (grid[:, grid.shape[1] // 2, 2] - depth)[:, None] * c
        # A side that must clear the support moves laterally, never along
        # the profile. Straighten the last portion at the fullest station.
        near = wall[
            (sign * wall[:, 0] > 0)
            & (abs(wall[:, 0]) < max(half_span))
            & (wall[:, 1] <= seam + 0.125)
            & (wall[:, 1] >= y.min() - 0.01)
        ]
        tree = cKDTree(near[:, 1:])
        if len(near):
            centers = np.stack([np.broadcast_to(y[:, None], z.shape), z], axis=-1)
            distances, idx = tree.query(
                centers, k=list(range(1, min(16, len(near)) + 1))
            )
            floor = np.max(
                np.where(distances < 0.016, sign * near[idx, 0] + clearance, 0), axis=-1
            )
            x = np.maximum(x, floor)
        out[:, side, 0] = grid[:, side, 0] * (1 - weight) + sign * x * weight
        out[:, side, 2] = grid[:, side, 2] * (1 - weight) + z * weight
        if len(near):
            # Check the actual transition between chart and return too.
            final = out[:, side]
            dd, ii = tree.query(
                final[:, :, 1:], k=list(range(1, min(16, len(near)) + 1))
            )
            xx = np.max(
                np.where(dd < 0.012, sign * near[ii, 0] + clearance, 0), axis=-1
            )
            use = (weight > 0) & (s > 0.80)
            final[:, :, 0] = sign * np.where(
                use, np.maximum(sign * final[:, :, 0], xx), sign * final[:, :, 0]
            )
            out[:, side] = final
    return out


def turned_ring(mesh, rim, axis, width, thickness=0.0025):
    """Fair one full loop in a tilted plane and fold its lip back onto the sleeve."""
    p = mesh.vertices[rim]
    center = p.mean(0)
    _, _, v = np.linalg.svd(p - center, full_matrices=False)
    normal = v[-1] * np.sign(v[-1] @ axis)

    uv = (p - center) @ v[:2].T
    phase = np.unwrap(np.arctan2(uv[:, 1], uv[:, 0]))
    theta = np.linspace(
        phase[0],
        phase[0] + np.sign(phase[-1] - phase[0]) * 2 * np.pi,
        len(rim),
        endpoint=False,
    )
    rays = np.column_stack([np.cos(theta), np.sin(theta)]) @ v[:2]
    lengths = np.linalg.norm(uv, axis=1)
    radii = gaussian_filter1d(lengths, len(rim) / 10, mode="wrap") * 0.94
    radial = rays * radii[:, None]
    # Refit the sleeve itself at the fold so the strip cannot hover.
    from .smooth_sections import relax

    original = mesh.vertices.copy()
    target = center + radial
    delta = np.zeros_like(original)
    change = target - original[rim]
    matrix = relax(mesh)
    for _ in range(95):
        delta[rim] = change
        delta = matrix @ delta
    mesh.vertices = original + delta
    mesh.vertices[rim] = target
    # Continue the same ring along the inner face of the fold. Pull the
    # nearby wall into it, preserving the unturned surface farther up.
    d = mesh.vertices - center
    h = d @ normal
    flat = d - h[:, None] * normal
    length = np.linalg.norm(flat, axis=1)
    direction = flat / np.maximum(1.0e-9, length[:, None])
    donor = cKDTree(rays).query(direction)[1]
    target_length = radii[donor]
    fade = ramp((h + 2 * width) / width) * ramp(
        1.0 - abs(length - target_length) / (2 * width)
    )
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    graph = csr_matrix(
        (mesh.edges_unique_length, mesh.edges_unique.T), shape=(len(original),) * 2
    )
    distance = dijkstra(graph, directed=False, indices=rim, min_only=True)
    local = distance < 3 * width
    fade *= ramp(3 - distance / width)
    mesh.vertices[local] += (
        direction[local] * ((target_length - length) * fade)[local, None]
    )
    # Keep all the adjoining sleeve on the proximal side of the lip.
    mesh.vertices[local] -= normal * np.maximum(0.0, h[local, None] + thickness)
    # Closed cross-section, including the return on the inner surface.
    section = [
        (0.0, -thickness),
        (0.0, thickness),
        (-thickness, thickness * 2),
        (-width + thickness, thickness * 2),
        (-width, thickness),
        (-width, -thickness),
        (-width + thickness, -thickness * 1.5),
        (-thickness, -thickness * 1.5),
        (-0.004, -width * 0.80),
        (0.0, -width * 0.80),
    ]
    loops = np.stack([target + normal * h + rays * d for h, d in section])
    ids = np.arange(loops.size // 3).reshape(loops.shape[:2])
    ids = np.pad(ids, ((0, 1), (0, 1)), mode="wrap")
    tri = ids.ravel()[grid_faces(*ids.shape)]
    m = trimesh.Trimesh(loops.reshape(-1, 3), tri, process=False)
    m.fix_normals()
    return m


def folded_leaf(grid, thickness=0.003):
    """Close a curved, ordered patch around its entire boundary."""
    faces = grid_faces(*grid.shape[:2])
    shell = trimesh.Trimesh(grid.reshape(-1, 3), faces, process=False)
    n = len(shell.vertices)
    edge = shell.edges[
        np.bincount(shell.edges_unique_inverse)[shell.edges_unique_inverse] == 1
    ]
    tri = np.vstack(
        [
            faces,
            faces[:, ::-1] + n,
            edge[:, [1, 0, 0]] + [0, 0, n],
            edge[:, [1, 0, 1]] + [0, n, n],
        ]
    )
    points = np.vstack(
        [shell.vertices, shell.vertices - shell.vertex_normals * thickness]
    )
    m = trimesh.Trimesh(points, tri, process=False)
    m.fix_normals()
    return m


def soft_break(points, loop, support, clearance=0.008):
    """Lift the complete hem over the support without copying its tread or lacing."""
    if len(loop) < 3 or not len(support):
        raise ValueError(
            "Supply a full hem loop and a fitted support before measuring the break."
        )
    lip = points[loop]
    # The maximum near a plan position, smoothed along the closed contour.
    gap, ids = cKDTree(support[:, [0, 2]]).query(
        lip[:, [0, 2]], k=list(range(1, min(36, len(support)) + 1))
    )
    stop = np.where(gap < clearance * 2, support[ids, 1] + clearance, -np.inf).max(1)
    sigma = max(
        1.0, 0.024 / np.mean(np.linalg.norm(lip - np.roll(lip, 1, axis=0), axis=1))
    )
    h = gaussian_filter1d(lip[:, 1], sigma, mode="wrap")
    needed = np.maximum(stop - h, 0)
    from scipy.ndimage import maximum_filter1d

    h += gaussian_filter1d(
        maximum_filter1d(needed, max(3, int(3 * sigma)), mode="wrap"),
        sigma,
        mode="wrap",
    )
    d, i = cKDTree(lip).query(points, k=3)
    weights = 1 / (d + 0.0001)
    weights /= weights.sum(axis=1, keepdims=True)
    blend = ramp(1 - d[:, 0] / 0.13)
    points[:, 1] += blend * np.sum(weights * (h - lip[:, 1])[i], axis=1)
    points[loop, 1] = h


def level_rim(mesh, loop, support, height, clearance=0.008, transition=0.12):
    """Re-loft whole sections out to the support, keeping the opening planar."""
    p = mesh.vertices
    rim = p[loop]
    if len(loop) < 3 or transition <= 0:
        raise ValueError("Supply a closed boundary and a positive blend length.")
    # Use geodesic height so folds in the old rim cannot survive the new cut.
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse import csr_matrix

    e = mesh.edges_unique
    graph = csr_matrix((mesh.edges_unique_length, e.T), shape=(len(p), len(p)))
    dist = dijkstra(
        graph, directed=False, indices=loop, min_only=True, limit=2 * transition
    )
    ix = np.flatnonzero(dist < 2 * transition)
    center = rim[:, [0, 2]].mean(0)

    def polar(v):
        d = v[:, [0, 2]] - center
        return np.arctan2(d[:, 1], d[:, 0]), np.linalg.norm(d, axis=1)

    a, r = polar(rim)

    # A low-order periodic envelope ignores individual points of the support.
    def basis(x):
        return np.column_stack(
            [np.ones_like(x), np.sin(x), np.cos(x), np.sin(2 * x), np.cos(2 * x)]
        )

    coeff = np.linalg.lstsq(basis(a), r, rcond=None)[0]
    ar, rad = polar(p[ix])
    dest = basis(ar) @ coeff
    h = support[
        (support[:, 1] >= height - clearance) & (support[:, 1] < height + transition)
    ]
    if len(h):
        t, s = polar(h)
        use = s < r.max() * 1.65
        nodes = np.arange(180) * np.pi / 90
        bound = basis(nodes) @ coeff
        np.maximum.at(
            bound, np.rint(t[use] * 90 / np.pi).astype(int) % 180, s[use] + clearance
        )
        from scipy.ndimage import maximum_filter1d

        bound = gaussian_filter1d(
            maximum_filter1d(bound, 11, mode="wrap"), 3, mode="wrap"
        )
        dest = np.interp(ar, nodes, bound, period=2 * np.pi)
    # A distorted chart can have interior rows below the new opening.
    # Include these rows in the loft even if their graph path is long.
    rise = np.maximum(0, p[ix, 1] - height)
    w = ramp(1 - np.minimum(dist[ix], rise) / transition) * ramp(
        2 - dist[ix] / transition
    )
    loft = dist[ix] * transition / (transition + dist[ix])
    p[ix, 1] += w * (height + loft - p[ix, 1])
    p[np.ix_(ix, [0, 2])] += (
        w[:, None] * (dest - rad)[:, None] * np.column_stack([np.cos(ar), np.sin(ar)])
    )


def ease_join(grid, start, end):
    """Bridge two measured courses with matching slopes on both sides."""
    from scipy.interpolate import PchipInterpolator

    y = grid[:, 0, 1]
    inside = (y > start) & (y < end)
    if start >= end or y.min() > start or y.max() < end or np.any(np.diff(y) <= 0):
        raise ValueError("Supply ordered sections spanning both join heights.")
    out = grid.copy()
    out[inside] = PchipInterpolator(y[~inside], grid[~inside], axis=0)(y[inside])
    return out


def return_path(grid, heights, anchors, offset):
    """Carry a round course across the full section and into the two fasteners."""
    width = grid.shape[1]
    if len(heights) != width or np.shape(anchors) != (2, 3):
        raise ValueError("Supply a height per column and two 3D fastening points.")
    ids = np.argmin(abs(grid[:, :, 1] - np.asarray(heights)), axis=0)
    path = grid[ids, np.arange(width)].copy()
    path[:, 1] = heights
    angle = np.linspace(-np.pi / 2, np.pi / 2, width)
    path[:, 0] += offset * np.sin(angle)
    path[:, 2] += offset * np.cos(angle)
    return np.vstack([anchors[0], path, anchors[1]])

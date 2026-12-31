"""Finish marked cloth rims, add concealed overlap, and remove grid terraces."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
import trimesh

from garment_cut import cut_surface


def unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-12)


def edge_loops(rim):
    following = dict(rim)
    while following:
        first = next(iter(following))
        loop = [first]
        vertex = following.pop(first)
        while vertex != first:
            loop.append(vertex)
            vertex = following.pop(vertex)
        yield np.asarray(loop)


def graph(faces, count, values=None):
    edges = np.unique(np.sort(np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1), axis=0)
    a, b = edges.T
    weights = np.ones(len(a)) if values is None else values(a, b)
    adj = csr_matrix((np.tile(weights, 2), (np.r_[a, b], np.r_[b, a])), shape=(count, count))
    scale = np.asarray(adj.sum(axis=1)).ravel()
    return adj.multiply(1 / np.maximum(scale, 1e-12)[:, None]).tocsr()


def deterrace(mesh, protected, limit=.0015):
    """Bilateral normal filtering followed by a bounded normal-only fit."""
    vertices = np.asarray(mesh.vertices).copy()
    original_normal = mesh.vertex_normals
    adj = graph(mesh.faces, len(vertices), lambda a, b: np.exp(
        -np.square((1 - np.sum(original_normal[a] * original_normal[b], axis=1)) / .13)
        -np.sum(np.square(vertices[a] - vertices[b]), axis=1) / .012**2) + 1e-12)
    normal = original_normal
    for _ in range(3):
        normal = unit(.25 * normal + .75 * (adj @ normal))
    current = vertices.copy()
    for _ in range(4):
        delta = adj @ current - current
        rise = np.einsum("ij,ij->i", delta, normal)
        current += normal * np.clip(rise, -.00065, .00065)[:, None] * .75
        change = current - vertices
        change /= np.maximum(1., np.linalg.norm(change, axis=1, keepdims=True) / max(limit, 1e-10))
        change[protected] = 0
        current = vertices + change
    return current


def smooth_curve(coordinates, radius):
    """Periodic low-pass curve sampled at the original ordered boundary points."""
    lengths = np.linalg.norm(np.roll(coordinates, -1, axis=0) - coordinates, axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    if arc[-1] < 1e-7:
        return coordinates.copy()
    size = max(128, len(arc))
    grid = np.arange(size) * arc[-1] / size
    closed = np.vstack((coordinates, coordinates[0]))
    uniform = np.column_stack([np.interp(grid, arc, col) for col in closed.T])
    smooth = gaussian_filter1d(uniform, max(1., radius * size / arc[-1]), axis=0, mode="wrap")
    closed_grid = np.r_[grid, arc[-1]]
    return np.column_stack([np.interp(arc[:-1], closed_grid, col) for col in np.vstack((smooth, smooth[0])).T])


def pair_rings(inner, outer):
    after = np.roll(np.arange(len(inner)), -1)
    return np.vstack((np.c_[inner[after], inner, outer], np.c_[inner[after], outer, outer[after]]))


def finish(result, seams=(), *, fill_mm=0., thickness=.005, terrace_mm=1.5, repair=()):
    """Regularize the outer boundary before adding a lining to the finished patch."""
    raw = np.asarray(result.outer_vertices)
    triangles = np.asarray(result.outer_triangles)
    boundary = np.unique(result.rim)
    mesh = trimesh.Trimesh(raw, triangles, process=False)
    vertices = deterrace(mesh, np.isin(np.arange(len(raw)), boundary), terrace_mm * .001)
    max_adjust = float(np.linalg.norm(vertices - raw, axis=1).max() * 1000)
    points = [vertices]
    faces = [triangles]
    loops = list(edge_loops(result.rim))
    centers = np.array([vertices[ring].mean(0) for ring in loops])
    chosen = {}
    for seam in seams:
        if not len(loops):
            raise ValueError("The selected piece has no rim for the requested seam")
        distances = np.linalg.norm(centers - seam["center"], axis=1)
        for used in chosen:
            distances[used] = np.inf
        index = int(distances.argmin())
        if distances[index] > seam.get("search_mm", 85) * .001:
            raise ValueError("No cut rim is close enough to the requested seam center")
        chosen[index] = seam
    moved = []
    cap_count = 0
    for index, ring in enumerate(loops):
        original = raw[ring]
        center = original.mean(0)
        diameter = np.max(np.ptp(original, axis=0))
        seam = chosen.get(index)
        axis = np.zeros(3)
        contour = smooth_curve(original, .006 if seam is None else seam.get("curve_mm", 11) * .001)
        if seam is not None:
            center = np.asarray(seam["center"])
            axis = unit(np.asarray(seam["outward"], dtype=float))
            dev = contour - center
            contour -= (dev @ axis)[:, None] * axis * seam.get("flatten", .78)
        # Spread a gently bounded rim correction to the first two edge rings.
        shift = contour - original
        allowed = .018 if seam is not None else .004
        shift /= np.maximum(1, np.linalg.norm(shift, axis=1, keepdims=True) / allowed)
        vertices[ring] = original + shift
        moved.append((ring, shift))
        is_repair = any(np.linalg.norm(np.asarray(item["center"]) - center) < item.get("radius_mm", 45) * .001
                        and diameter < item.get("max_span_mm", 180) * .001 for item in repair)
        cap = seam is None and (diameter < fill_mm * .001 or is_repair)
        extend = 0 if seam is None else seam.get("overlap_mm", 0) * .001
        if not cap and extend <= 0:
            continue
        indices = ring
        origin = vertices[ring]
        center = origin.mean(0)
        for fraction in (.33, .66, 1.):
            if cap:
                scale = max(.16, 1 - fraction)
                segment = center + (origin - center) * scale
            else:
                shrink = seam.get("inset", .10) * (fraction * fraction * (3 - 2 * fraction))
                segment = center + (origin - center) * (1 - shrink) + fraction * extend * axis
            start = sum(len(item) for item in points)
            new = np.arange(len(ring)) + start
            points.append(segment)
            faces.append(pair_rings(indices, new))
            indices = new
        if cap:
            finish_at = sum(len(item) for item in points)
            points.append(center[None, :])
            faces.append(np.c_[np.roll(indices, -1), indices, np.full(len(indices), finish_at)])
            cap_count += 1
    if moved:
        # No seam displacement at a pocket or fold far from the border.
        adj = graph(triangles, len(vertices))
        delta = np.zeros_like(raw)
        for ring, shift in moved:
            delta[ring] = shift
        spread = adj @ delta
        inner = np.ones(len(raw), bool)
        inner[boundary] = False
        vertices[inner] += spread[inner] * .42
    outside = np.vstack(points)
    repair_faces = np.vstack(faces)
    closed = cut_surface(outside, repair_faces, np.ones(len(outside)), thickness=thickness, smooth_steps=0)
    result_mesh = trimesh.Trimesh(closed.closed_vertices, closed.closed_triangles, process=False)
    stats = {"sealed_loops": cap_count, "fitted_seams": len(chosen), "terrace_mm": round(max_adjust, 3),
             "closed": bool(result_mesh.is_watertight), "winding": bool(result_mesh.is_winding_consistent)}
    if not stats["closed"] or not stats["winding"]:
        raise ValueError("The finished piece did not close with consistent winding")
    return result_mesh, stats


def paint(mesh, reference):
    """Sample the already approved paint from the nearest surface on the same figure."""
    appearance = reference.visual
    if hasattr(appearance, "to_color"):
        appearance = appearance.to_color()
    if not appearance.defined:
        return mesh
    distances, near = cKDTree(reference.vertices).query(mesh.vertices, k=min(4, len(reference.vertices)))
    weights = 1 / np.maximum(distances, .001) ** 2
    colors = (appearance.vertex_colors[near] * weights[:, :, None]).sum(axis=1) / weights.sum(1)[:, None]
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=np.rint(colors).astype(np.uint8))
    return mesh

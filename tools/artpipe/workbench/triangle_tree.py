"""Triangle bounds and signed-distance queries for closed, consistently wound meshes."""

import os
import sys

import numpy as np
from scipy.spatial import cKDTree

from paths import package_path, runtime_home, runtime_path

numba_lib = package_path(runtime_home, "altvisual") / "lib"
if numba_lib.is_dir() and str(numba_lib) not in sys.path:
    sys.path.append(str(numba_lib))
os.environ.setdefault("NUMBA_CACHE_DIR", str(runtime_path("data/artpipe/cache/numba")))

try:
    from numba import njit
except ImportError:

    def njit(**kwargs):
        return lambda function: function


# These margins are for floating point geometry in millimetres, separate from
# the public contact tolerance used to decide whether a fit is acceptable.
ROUNDING_MM = 2e-7
RAY_DIRECTIONS = np.array(
    [
        [1.0, 0.382753, 0.231807],
        [-0.297085, 1.0, 0.523251],
        [0.438289, -0.259543, 1.0],
        [0.612841, 1.0, -0.392807],
    ]
)
RAY_INVERSES = 1.0 / RAY_DIRECTIONS


def annular_bounds(triangles):
    """Minimum and maximum distance of each triangle to the local Z axis."""
    points = triangles[:, :, :2]
    following = np.roll(points, -1, axis=1)
    edges = following - points
    squared = np.sum(edges * edges, axis=2)
    along = np.clip(-np.sum(points * edges, axis=2) / np.maximum(squared, 1e-30), 0., 1.)
    closest = points + along[:, :, None] * edges
    inner = np.min(np.sum(closest * closest, axis=2), axis=1)
    # When the axis pierces the projected triangle, its distance is zero.
    # Taking zero for an ambiguous or degenerate projection is conservative.
    side = points[:, :, 0] * following[:, :, 1] - points[:, :, 1] * following[:, :, 0]
    scale = np.maximum(np.sum(points * points, axis=2).max(axis=1), 1.)
    fuzz = 16. * np.finfo(float).eps * scale
    inner[(side.min(axis=1) >= -fuzz) | (side.max(axis=1) <= fuzz)] = 0.
    outer = np.max(np.sum(points * points, axis=2), axis=1)
    return np.sqrt(np.column_stack((inner, outer)))


class TriangleTree:
    def __init__(self, mesh, tolerance, *, axial=False):
        triangles = np.ascontiguousarray(mesh.triangles)
        index = cKDTree(triangles.mean(axis=1), leafsize=6)
        self.triangles = triangles[index.indices]
        boxes, links, rings = [], [], []
        lows, highs = self.triangles.min(axis=1), self.triangles.max(axis=1)
        triangle_rings = annular_bounds(self.triangles) if axial else np.empty((0, 2))

        def visit(node):
            head = len(boxes)
            boxes.append(None)
            if axial:
                rings.append(None)
            if node.split_dim < 0:
                low = lows[node.start_idx : node.end_idx].min(axis=0)
                high = highs[node.start_idx : node.end_idx].max(axis=0)
                links.append((-1, -1, node.start_idx, node.end_idx))
                if axial:
                    band = triangle_rings[node.start_idx : node.end_idx]
                    rings[head] = (band[:, 0].min(), band[:, 1].max())
            else:
                links.append(None)
                left, right = visit(node.lesser), visit(node.greater)
                links[head] = (left, right, -1, -1)
                low = np.minimum(boxes[left][0], boxes[right][0])
                high = np.maximum(boxes[left][1], boxes[right][1])
                if axial:
                    rings[head] = (min(rings[left][0], rings[right][0]),
                                   max(rings[left][1], rings[right][1]))
            boxes[head] = (low, high)
            return head

        visit(index.tree)
        self.boxes = np.asarray(boxes)
        self.links = np.asarray(links)
        self.annulus = np.asarray(rings).reshape(-1, 2), triangle_rings
        from trimesh.graph import connected_component_labels

        component = connected_component_labels(mesh.edges, len(mesh.vertices))
        vertices = np.unique(component, return_index=True)[1]
        self.witnesses = np.ascontiguousarray(mesh.vertices[vertices])
        self.data = (self.triangles, self.boxes, self.links)
        # Same-facing coincident skins can share volume even when neither
        # boundary is deep inside the other part. Include inward witnesses
        # from large faces of each connected boundary.
        group = component[mesh.faces[:, 0]]
        area = mesh.area_faces
        probes = []
        for label in np.unique(group):
            face_ids = np.flatnonzero(group == label)
            selected = face_ids[np.argsort(-area[face_ids], kind="stable")[:6]]
            centre = mesh.triangles_center[selected]
            direction = mesh.face_normals[selected]
            for scale in (1.25, 2.5):
                for point in centre - direction * (scale * tolerance):
                    if inside(point, self.data) == 1:
                        probes.append(point)
        self.interior = np.asarray(probes, dtype=float).reshape(-1, 3)


@njit(cache=True)
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True, inline="always")
def segment_distance_squared(px, py, pz, ax, ay, az, bx, by, bz):
    x, y, z = px - ax, py - ay, pz - az
    dx, dy, dz = bx - ax, by - ay, bz - az
    length = dx * dx + dy * dy + dz * dz
    t = min(1.0, max(0.0, (x * dx + y * dy + z * dz) / length)) if length > 0.0 else 0.0
    x, y, z = x - t * dx, y - t * dy, z - t * dz
    return x * x + y * y + z * z


@njit(cache=True)
def triangle_distance(p, triangle):
    ax, ay, az = triangle[0]
    bx, by, bz = triangle[1]
    cx, cy, cz = triangle[2]
    px, py, pz = p
    ex, ey, ez = bx - ax, by - ay, bz - az
    fx, fy, fz = cx - ax, cy - ay, cz - az
    ox, oy, oz = px - ax, py - ay, pz - az
    ee, ff, ef = (
        ex * ex + ey * ey + ez * ez,
        fx * fx + fy * fy + fz * fz,
        ex * fx + ey * fy + ez * fz,
    )
    area_squared = ee * ff - ef * ef
    if area_squared > 0.0:
        u, v = ox * ex + oy * ey + oz * ez, ox * fx + oy * fy + oz * fz
        x, y = (ff * u - ef * v) / area_squared, (ee * v - ef * u) / area_squared
        if x >= 0.0 and y >= 0.0 and x + y <= 1.0:
            nx, ny, nz = (
                ox - x * ex - y * fx,
                oy - x * ey - y * fy,
                oz - x * ez - y * fz,
            )
            distance = nx * nx + ny * ny + nz * nz
            # The segment from a strictly interior closest point goes along
            # the face normal. Its sign is unambiguous on a closed solid.
            normal_side = 0
            if min(x, y, 1.0 - x - y) > 2e-9:
                inner = (
                    ox * (ey * fz - ez * fy)
                    + oy * (ez * fx - ex * fz)
                    + oz * (ex * fy - ey * fx)
                    < 0.0
                )
                normal_side = 1 if inner else -1
            return distance, normal_side
    return min(
        segment_distance_squared(px, py, pz, ax, ay, az, bx, by, bz),
        segment_distance_squared(px, py, pz, bx, by, bz, cx, cy, cz),
        segment_distance_squared(px, py, pz, cx, cy, cz, ax, ay, az),
    ), 0


@njit(cache=True)
def triangle_distance_squared(p, triangle):
    return triangle_distance(p, triangle)[0]


@njit(cache=True, inline="always")
def box_distance_squared(p, box):
    x = max(box[0, 0] - p[0], p[0] - box[1, 0], 0.0)
    y = max(box[0, 1] - p[1], p[1] - box[1, 1], 0.0)
    z = max(box[0, 2] - p[2], p[2] - box[1, 2], 0.0)
    return x * x + y * y + z * z


@njit(cache=True)
def nearest(p, tree, stack, lower_bounds):
    triangles, boxes, links = tree
    stack[0] = 0
    lower_bounds[0] = box_distance_squared(p, boxes[0])
    size, closest, face, side = 1, np.inf, -1, 0
    while size:
        size -= 1
        node = stack[size]
        if lower_bounds[size] >= closest:
            continue
        a, b, start, end = links[node]
        if a < 0:
            for i in range(start, end):
                distance, normal_side = triangle_distance(p, triangles[i])
                if distance < closest:
                    closest, face, side = distance, i, normal_side
        else:
            left, right = box_distance_squared(p, boxes[a]), box_distance_squared(p, boxes[b])
            if left < right:
                a, b, left, right = b, a, right, left
            # Keep the old near-first order, including ties. The incumbent
            # distance only decreases, so a rejected child cannot later win.
            if left < closest:
                stack[size], lower_bounds[size] = a, left
                size += 1
            if right < closest:
                stack[size], lower_bounds[size] = b, right
                size += 1
    return closest, face, side


@njit(cache=True)
def nearest_squared(p, tree):
    return nearest(p, tree, np.empty(64, dtype=np.int64), np.empty(64))[0]


@njit(cache=True)
def ray_box(p, inverse, box):
    lo, hi = 0.0, np.inf
    for k in range(3):
        a, b = (box[0, k] - p[k]) * inverse[k], (box[1, k] - p[k]) * inverse[k]
        lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
        if hi < lo:
            return False
    return hi >= lo


@njit(cache=True)
def ray_triangle(p, ray, triangle):
    a, b, c = triangle
    ex, ey, ez = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    fx, fy, fz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    hx = ray[1] * fz - ray[2] * fy
    hy = ray[2] * fx - ray[0] * fz
    hz = ray[0] * fy - ray[1] * fx
    determinant = ex * hx + ey * hy + ez * hz
    if abs(determinant) <= 1e-14:
        return 0
    sx, sy, sz = p[0] - a[0], p[1] - a[1], p[2] - a[2]
    u = (sx * hx + sy * hy + sz * hz) / determinant
    eps = 2e-10
    if u < -eps or u > 1 + eps:
        return 0
    qx, qy, qz = sy * ez - sz * ey, sz * ex - sx * ez, sx * ey - sy * ex
    v = (ray[0] * qx + ray[1] * qy + ray[2] * qz) / determinant
    if v < -eps or u + v > 1 + eps or (fx * qx + fy * qy + fz * qz) / determinant <= 0.0:
        return 0
    # A ray crossing a shared edge must not count both faces.
    return -1 if min(u, v, 1 - u - v) <= eps else 1


@njit(cache=True, nogil=True)
def inside(p, tree):
    """Return 0 outside, 1 inside, or -1 when all rays hit shared edges."""
    return inside_with_stack(p, tree, np.empty(64, dtype=np.int64))


@njit(cache=True)
def inside_with_stack(p, tree, stack):
    triangles, boxes, links = tree
    if box_distance_squared(p, boxes[0]) > 0.0:
        return 0
    for direction in range(len(RAY_DIRECTIONS)):
        ray, inverse = RAY_DIRECTIONS[direction], RAY_INVERSES[direction]
        stack[0] = 0
        size, count = 1, 0
        ambiguous = False
        while size and not ambiguous:
            size -= 1
            node = stack[size]
            if not ray_box(p, inverse, boxes[node]):
                continue
            a, b, start, end = links[node]
            if a < 0:
                for i in range(start, end):
                    hit = ray_triangle(p, ray, triangles[i])
                    if hit < 0:
                        ambiguous = True
                        break
                    count += hit
            else:
                stack[size], stack[size + 1] = a, b
                size += 2
        if not ambiguous:
            return count % 2
    return -1


@njit(cache=True)
def signed_depth(p, tree, squared, normal_side, stack, allowed=0.0):
    distance = np.sqrt(squared)
    # If either sign has the same outcome, avoid a parity query. A point on
    # the boundary is contact and is never an inside witness.
    if distance <= ROUNDING_MM or distance <= allowed:
        return distance
    if normal_side < 0:
        return -distance
    # A locally inward-facing nearest triangle is a candidate, not proof of
    # penetration. Thin or nearly coincident surfaces can give a misleading
    # local side, so confirm positive witnesses against the closed boundary.
    sign = inside_with_stack(p, tree, stack)
    if sign < 0:
        return np.nan
    return distance if sign else -distance


@njit(cache=True)
def turn_point(p, matrix):
    return np.array(
        [
            dot(matrix[0, :3], p) + matrix[0, 3],
            dot(matrix[1, :3], p) + matrix[1, 3],
            dot(matrix[2, :3], p) + matrix[2, 3],
        ]
    )


@njit(cache=True, nogil=True)
def probe_depth(host, points, matrix, limit):
    stack = np.empty(64, dtype=np.int64)
    lower_bounds = np.empty(64)
    for sample in points:
        point = turn_point(sample, matrix)
        if box_distance_squared(point, host[1][0]) > 0.0:
            continue
        distance, _, side = nearest(point, host, stack, lower_bounds)
        depth = signed_depth(point, host, distance, side, stack)
        if not np.isfinite(depth) or depth > limit + ROUNDING_MM:
            return depth, point
    return 0.0, np.zeros(3)


@njit(cache=True, inline="always")
def separated_bounds(box, matrix, magnitude, low, high, margin):
    """Test the transformed box without allocating bounds at every tree visit."""
    x = (box[0, 0] + box[1, 0]) * .5
    y = (box[0, 1] + box[1, 1]) * .5
    z = (box[0, 2] + box[1, 2]) * .5
    rx = (box[1, 0] - box[0, 0]) * .5
    ry = (box[1, 1] - box[0, 1]) * .5
    rz = (box[1, 2] - box[0, 2]) * .5
    for k in range(3):
        centre = matrix[k, 0] * x + matrix[k, 1] * y + matrix[k, 2] * z + matrix[k, 3]
        radius = magnitude[k, 0] * rx + magnitude[k, 1] * ry + magnitude[k, 2] * rz
        if centre + radius + margin[k] < low[k] or centre - radius - margin[k] > high[k]:
            return True
    return False


@njit(cache=True, inline="always")
def transform_triangle(triangle, matrix, output):
    for vertex in range(3):
        x, y, z = triangle[vertex]
        for k in range(3):
            output[vertex, k] = matrix[k, 0] * x + matrix[k, 1] * y + matrix[k, 2] * z + matrix[k, 3]


@njit(cache=True, inline="always")
def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@njit(cache=True, inline="always")
def edge(triangle, a, b):
    return (
        triangle[b, 0] - triangle[a, 0],
        triangle[b, 1] - triangle[a, 1],
        triangle[b, 2] - triangle[a, 2],
    )


@njit(cache=True, inline="always")
def box_width(box):
    return max(box[1, 0] - box[0, 0], box[1, 1] - box[0, 1], box[1, 2] - box[0, 2])


@njit(cache=True, inline="always")
def gap_on_axis(a, b, normal, gap, lift, radial, tangent, half_angle):
    length_squared = dot(normal, normal)
    if length_squared <= 1e-28:
        return False
    a0, a1, a2 = dot(a[0], normal), dot(a[1], normal), dot(a[2], normal)
    b0, b1, b2 = dot(b[0], normal), dot(b[1], normal), dot(b[2], normal)
    low_a, high_a = min(a0, a1, a2), max(a0, a1, a2)
    separation = max(low_a - max(b0, b1, b2), min(b0, b1, b2) - high_a)
    if separation <= 0.0:
        return False
    if separation * separation > gap * gap * length_squared:
        return True
    # At midpoint, the angular tangent and axial lift can cancel on a
    # thread flank. Bound their *combined* first-order displacement along
    # this axis, plus rigorous sine and cosine remainder bounds.
    lift_move = dot(normal, lift)
    if half_angle == 0.0:
        return separation > abs(lift_move) + ROUNDING_MM * np.sqrt(length_squared)
    low_b, high_b = np.inf, -np.inf
    for vertex in range(3):
        r = dot(normal, radial[vertex])
        t = dot(normal, tangent[vertex])
        excursion = (
            abs(lift_move + half_angle * t)
            + abs(r) * half_angle**2 / 2.0
            + abs(t) * abs(half_angle) ** 3 / 6.0
        )
        projection = dot(b[vertex], normal)
        low_b, high_b = (
            min(low_b, projection - excursion),
            max(high_b, projection + excursion),
        )
    return max(low_a - high_b, low_b - high_a) > ROUNDING_MM * np.sqrt(length_squared)


@njit(cache=True)
def triangle_gap(a, b, edges_b, nb, gap, pad, lift, radial, tangent, half_angle):
    """A separating projection across the interval certifies these faces."""
    for k in range(3):
        extent = pad[k]
        if (
            min(a[0, k], a[1, k], a[2, k]) - max(b[0, k], b[1, k], b[2, k]) > extent
            or min(b[0, k], b[1, k], b[2, k]) - max(a[0, k], a[1, k], a[2, k]) > extent
        ):
            return True
    edges_a = edge(a, 0, 1), edge(a, 1, 2), edge(a, 2, 0)
    na = cross(edges_a[0], edge(a, 0, 2))
    if gap_on_axis(a, b, na, gap, lift, radial, tangent, half_angle) or gap_on_axis(
        a, b, nb, gap, lift, radial, tangent, half_angle
    ):
        return True
    # Face normals and edge pairs cover skew triangles. In-plane edge
    # normals also cull parallel and coplanar faces separated sideways.
    for i in range(3):
        ea, eb = edges_a[i], edges_b[i]
        if gap_on_axis(
            a, b, cross(na, ea), gap, lift, radial, tangent, half_angle
        ) or gap_on_axis(a, b, cross(nb, eb), gap, lift, radial, tangent, half_angle):
            return True
        for j in range(3):
            if gap_on_axis(
                a,
                b,
                cross(ea, edges_b[j]),
                gap,
                lift,
                radial,
                tangent,
                half_angle,
            ):
                return True
    return False


@njit(cache=True, nogil=True)
def may_cross(
    host, source, matrix, travel, lift, angular_travel, axis, origin, half_angle, precise,
    host_annulus, source_annulus,
):
    """Tree over triangle bounds. Expand by the motion allowed from this pose."""
    fixed_triangles, fixed, fixed_links = host
    moving_triangles, moving, moving_links = source
    fixed_rings, fixed_faces = host_annulus
    moving_rings, moving_faces = source_annulus
    axial = len(fixed_rings) > 0 and len(moving_rings) > 0
    stack = np.empty((128, 2), dtype=np.int64)
    stack[0, 0], stack[0, 1] = 0, 0
    size = 1
    # Rotation moves perpendicular to its axis. In the screw's axial
    # frame the third coordinate has only the small amount of actual lift.
    pad = (
        np.abs(lift)
        + angular_travel * np.sqrt(np.maximum(0.0, 1.0 - axis * axis))
        + ROUNDING_MM
    )
    magnitude = np.abs(matrix[:3, :3])
    triangle = np.empty((3, 3))
    radial, tangent = np.empty((3, 3)), np.empty((3, 3))
    while size:
        size -= 1
        a, b = stack[size]
        if axial and disjoint_annuli(fixed_rings[a], moving_rings[b]):
            continue
        if separated_bounds(moving[b], matrix, magnitude, fixed[a, 0], fixed[a, 1], pad):
            continue
        al, ar, a_start, a_end = fixed_links[a]
        bl, br, b_start, b_end = moving_links[b]
        if al < 0 and bl < 0:
            if not precise:
                return True
            for j in range(b_start, b_end):
                transform_triangle(moving_triangles[j], matrix, triangle)
                edges = edge(triangle, 0, 1), edge(triangle, 1, 2), edge(triangle, 2, 0)
                normal = cross(edges[0], edge(triangle, 0, 2))
                if half_angle != 0.0:
                    for k in range(3):
                        delta = triangle[k] - origin
                        radial[k] = delta - axis * dot(delta, axis)
                        tangent[k, 0], tangent[k, 1], tangent[k, 2] = cross(axis, radial[k])
                for i in range(a_start, a_end):
                    if axial and disjoint_annuli(fixed_faces[i], moving_faces[j]):
                        continue
                    if not triangle_gap(
                        fixed_triangles[i],
                        triangle,
                        edges,
                        normal,
                        travel,
                        pad,
                        lift,
                        radial,
                        tangent,
                        half_angle,
                    ):
                        return True
            continue
        if bl < 0 or (
            al >= 0
            and box_width(fixed[a]) >= box_width(moving[b])
        ):
            stack[size, 0], stack[size, 1] = al, b
            stack[size + 1, 0], stack[size + 1, 1] = ar, b
        else:
            stack[size, 0], stack[size, 1] = a, bl
            stack[size + 1, 0], stack[size + 1, 1] = a, br
        size += 2
    return False


@njit(cache=True, inline="always")
def disjoint_annuli(a, b):
    # Turning and translation along Z leave both radial intervals invariant.
    margin = ROUNDING_MM + 32. * np.finfo(np.float64).eps * max(a[1], b[1])
    return a[1] + margin < b[0] or b[1] + margin < a[0]


@njit(cache=True, inline="always")
def point_gap_squared(a, b):
    x, y, z = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return x * x + y * y + z * z


@njit(cache=True)
def maximum_on_triangle(host, triangle, limit, stack, depths, host_stack, lower_bounds):
    """Find a penetration witness or bound the whole triangular patch."""
    # Splitting the longest edge halves area at each level. Parts at a
    # numerical threshold can be indistinguishable even in double precision.
    depth_limit = len(stack) - 1
    stack[0] = triangle
    depths[0] = 0
    size = 1
    centre = np.empty(3)
    while size:
        size -= 1
        a, b, c = stack[size].copy()
        level = depths[size]
        for k in range(3):
            centre[k] = (a[k] + b[k] + c[k]) / 3.0
        radius = np.sqrt(max(
            point_gap_squared(a, centre), point_gap_squared(b, centre), point_gap_squared(c, centre)
        ))
        distance, face, side = nearest(centre, host, host_stack, lower_bounds)
        depth = signed_depth(centre, host, distance, side, host_stack, limit - radius)
        if not np.isfinite(depth) or level >= depth_limit:
            return np.nan, centre
        if depth > limit + ROUNDING_MM:
            return depth, centre
        if depth + radius <= limit + ROUNDING_MM:
            continue
        # Distance to a single closed triangle is convex. If all three
        # corners stay near that face, the entire patch is shallow.
        target = host[0][face]
        if (
            max(
                triangle_distance_squared(a, target),
                triangle_distance_squared(b, target),
                triangle_distance_squared(c, target),
            )
            <= (limit + ROUNDING_MM) ** 2
        ):
            continue
        ab, bc, ca = point_gap_squared(b, a), point_gap_squared(c, b), point_gap_squared(a, c)
        longest = max(ab, bc, ca)
        if longest == bc:
            a, b, c = b, c, a
        elif longest == ca:
            a, b, c = c, a, b
        middle = (a + b) * 0.5
        stack[size, 0], stack[size, 1], stack[size, 2] = a, middle, c
        stack[size + 1, 0], stack[size + 1, 1], stack[size + 1, 2] = middle, b, c
        depths[size], depths[size + 1] = level + 1, level + 1
        size += 2
    return 0.0, np.zeros(3)


@njit(cache=True, nogil=True)
def surface_depth(host, source, matrix, limit, witness_only=False):
    """Look for depth above limit, or prove that all surface patches stay within it."""
    _, fixed, _ = host
    triangles, moving, links = source
    inner_low = fixed[0, 0] + limit + ROUNDING_MM
    inner_high = fixed[0, 1] - limit - ROUNDING_MM
    margin = np.zeros(3)
    magnitude = np.abs(matrix[:3, :3])
    triangle = np.empty((3, 3))
    # Longest-edge subdivisions reuse one scratch buffer for the whole
    # surface traversal. Only entries pushed for this triangle are read.
    patches = np.empty((97, 3, 3))
    depths = np.empty(97, dtype=np.int64)
    stack = np.empty(64, dtype=np.int64)
    host_stack = np.empty(64, dtype=np.int64)
    lower_bounds = np.empty(64)
    stack[0] = 0
    size = 1
    while size:
        size -= 1
        node = stack[size]
        if separated_bounds(moving[node], matrix, magnitude, inner_low, inner_high, margin):
            continue
        a, b, start, end = links[node]
        if a >= 0:
            stack[size], stack[size + 1] = a, b
            size += 2
            continue
        for i in range(start, end):
            transform_triangle(triangles[i], matrix, triangle)
            if any_triangle_outside(triangle, inner_low, inner_high):
                continue
            if witness_only:
                point = (triangle[0] + triangle[1] + triangle[2]) / 3.0
                squared, _, side = nearest(point, host, host_stack, lower_bounds)
                depth = signed_depth(point, host, squared, side, host_stack)
            else:
                depth, point = maximum_on_triangle(
                    host, triangle, limit, patches, depths, host_stack, lower_bounds
                )
            if not np.isfinite(depth) or depth > limit + ROUNDING_MM:
                return depth, point
    return 0.0, np.zeros(3)


@njit(cache=True)
def any_triangle_outside(triangle, low, high):
    for i in range(3):
        if max(triangle[0, i], triangle[1, i], triangle[2, i]) < low[i]:
            return True
        if min(triangle[0, i], triangle[1, i], triangle[2, i]) > high[i]:
            return True
    return False

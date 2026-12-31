"""Topology cleanup of the shared, unpainted station loft."""

import numpy as np
import trimesh as tm
import cv2


def close_poles(mesh):
    """Replace each flat fan with one shared meridian. Detect fans by valence."""
    vertices = mesh.vertices.copy()
    faces = mesh.faces.copy()
    index = np.arange(len(vertices))
    fans = np.flatnonzero(mesh.vertex_degree > 32)
    if len(fans) != 2:
        raise ValueError("Expected two polar fans on a closed course.")
    for fan in fans:
        ring = np.array(sorted(mesh.vertex_neighbors[fan]))
        if len(ring) % 2:
            raise ValueError("Supply even closed sections to weld the meridian.")
        left = ring[: len(ring) // 2 + 1]
        right = ring[-np.arange(len(left))]
        vertices[left] = (vertices[left] + vertices[right]) * 0.5
        index[right] = left
        faces = faces[~np.any(faces == fan, axis=1)]
    result = tm.Trimesh(vertices, index[faces], process=False)
    result.remove_unreferenced_vertices()
    if not result.is_volume:
        raise ValueError("Pole weld did not form a closed sole.")
    # Fair normals across the shared meridian only, retaining tread steps.
    normals = result.vertex_normals.copy()
    ring = result.vertex_neighbors
    seam = np.flatnonzero(
        np.isin(
            result.vertices[:, 2],
            [result.vertices[:, 2].min(), result.vertices[:, 2].max()],
        )
    )
    for i in seam:
        normals[i] = normals[ring[i]].mean(0)
    result.vertex_normals = normals / np.maximum(
        1.0e-9, np.linalg.norm(normals, axis=1, keepdims=True)
    )
    return result


def finish(parts):
    """Lower the rear lip into the line of the two adjacent collar arcs."""
    if "sole" not in parts:
        return {}
    upper = parts["upper"]
    if "edge" in parts:
        rim = parts["edge"].vertices.reshape(-1, 16, 3).mean(1)
        width = np.ptp(rim[:, 0])
        reach = np.ptp(rim[:, 2])
        shoulder = rim[:, 2].min() + reach * 0.28
        excess = max(0, rim[:, 1].max() - np.median(rim[:, 1]))
        for m in (upper, parts["edge"]):
            v = m.vertices.copy()
            back = np.clip((shoulder - v[:, 2]) / (reach * 0.28), 0, 1)
            top = np.clip(
                (v[:, 1] - rim[:, 1].min() + width * 0.25) / (width * 0.25), 0, 1
            )
            v[:, 1] -= excess * back**2 * (3 - 2 * back) * top**2 * (3 - 2 * top)
            m.vertices = v
    parts["sole"] = close_poles(parts["sole"])
    points = upper.vertices
    rect = cv2.minAreaRect(points[:, [0, 2]].astype("f"))
    theta = np.radians(rect[2] if rect[1][0] < rect[1][1] else rect[2] + 90)
    forward = np.array([-np.sin(theta), 0, np.cos(theta)])
    if forward[2] < 0:
        forward = -forward
    lateral = np.cross([0, 1, 0], forward)
    # Use local roof to footbed height rather than axis-aligned bounds on
    # a pitched shoe. Ignore the open cavity and the pinched poles.
    z = points @ forward
    bins = np.digitize(z, np.linspace(z.min(), z.max(), 61))
    lengths = []
    for i in range(2, 60):
        band = points[bins == i]
        if len(band):
            lengths.append(np.ptp(band[:, 1]))
    outside = np.array([np.ptp(z), np.ptp(points @ lateral), max(lengths)])
    return dict(
        forward=forward.tolist(),
        outside_upper_mm=outside.tolist(),
        inner_envelope_mm=(outside - [9, 9, 4.5]).tolist(),
        wall_allowance_mm=4.5,
    )


def fair_shaft(parts):
    """Smooth axial ripples on a regular two-wall loft, pinning both ends."""
    from scipy.ndimage import gaussian_filter1d

    mesh = parts["upper"]
    samples = len(parts["edge"].vertices) // 16
    if len(mesh.vertices) % (2 * samples):
        raise ValueError("Expected paired shaft walls")
    v = mesh.vertices.copy().reshape(2, -1, samples, 3)
    t = np.linspace(0, 1, v.shape[1])
    weight = np.clip(np.minimum((t - 0.38) / 0.14, (1 - t) / 0.12), 0, 1)
    smooth = gaussian_filter1d(v, v.shape[1] * 0.055, axis=1)
    v += weight[None, :, None, None] * (smooth - v)
    mesh.vertices = v.reshape(-1, 3)

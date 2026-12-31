"""Keep a marked triangle surface and give its open edges a cloth lining."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class CutSurface:
    outer_vertices: np.ndarray
    outer_triangles: np.ndarray
    closed_vertices: np.ndarray
    closed_triangles: np.ndarray
    rim: np.ndarray


def _clip(vertices, triangles, mark):
    points = list(vertices)
    crossings = {}
    faces = []
    inside = mark > 0
    for triangle in triangles[np.any(inside[triangles], axis=1)]:
        polygon = []
        for a, b in zip(triangle, np.roll(triangle, -1)):
            if inside[a]:
                polygon.append(a)
            if inside[a] != inside[b]:
                edge = min(a, b), max(a, b)
                if edge not in crossings:
                    fraction = mark[a] / (mark[a] - mark[b])
                    crossings[edge] = len(points)
                    points.append(vertices[a] + fraction * (vertices[b] - vertices[a]))
                polygon.append(crossings[edge])
        faces.extend((polygon[0], polygon[j], polygon[j + 1]) for j in range(1, len(polygon) - 1))
    return np.asarray(points), np.asarray(faces, dtype=np.intp).reshape(-1, 3)


def _compact(vertices, triangles):
    used, ids = np.unique(triangles, return_inverse=True)
    return vertices[used], ids.reshape(triangles.shape)


def _directed_edges(faces):
    return np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))


def _largest(vertices, triangles):
    edges = _directed_edges(triangles)
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(vertices), len(vertices)))
    _, group = connected_components(graph.tocsr(), directed=False)
    xyz = vertices[:, :3][triangles]
    area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1)
    labels = group[triangles[:, 0]]
    return _compact(vertices, triangles[labels == np.argmax(np.bincount(labels, weights=area))])


def _unit(v):
    return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def _normal(vertices, faces):
    xyz = vertices[faces]
    field = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    normals = np.zeros_like(vertices)
    np.add.at(normals, faces.ravel(), np.repeat(field, 3, axis=0))
    return _unit(normals)


def _boundary(faces):
    edges = _directed_edges(faces)
    _, labels, hits = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.max(hits) > 2:
        raise ValueError("Cannot line a cut with a non-manifold edge")
    rim = edges[hits[labels] == 1]
    if not np.array_equal(np.sort(rim[:, 0]), np.sort(rim[:, 1])) or len(np.unique(rim[:, 0])) != len(rim):
        raise ValueError("Each marked rim must form a simple loop")
    return rim


def _round_rim(vertices, faces, rim, thickness, smooth_steps):
    first, following = rim.T
    previous = np.empty(len(vertices), dtype=np.intp)
    previous[following] = first
    original = vertices[first].copy()
    for _ in range(smooth_steps):
        delta = (vertices[previous[first]] + vertices[following]) / 2 - vertices[first]
        move = vertices[first] + delta * .42 - original
        bound = np.maximum(1., np.linalg.norm(move, axis=1, keepdims=True) / (thickness * .6))
        vertices[first] = original + move / bound
    norm = _normal(vertices, faces)
    offset = vertices - thickness * norm
    if len(first) == 0:
        n = len(vertices)
        return np.vstack((vertices, offset)), np.vstack((faces, faces[:, ::-1] + n))
    tangent = _unit(_unit(vertices[following] - vertices[first])
                    + _unit(vertices[first] - vertices[previous[first]]))
    out = _unit(np.cross(tangent, norm[first]))
    radius = thickness / 2
    size = len(vertices)
    middle = radius * (out - norm[first])
    quarter = radius * (out / np.sqrt(2) - norm[first] * (1 - 1 / np.sqrt(2)))
    three_quarter = radius * (out / np.sqrt(2) - norm[first] * (1 + 1 / np.sqrt(2)))
    rings = [first, *(np.arange(len(first)) + size * 2 + j * len(first) for j in range(3)), first + size]
    rim_index = np.empty(size, dtype=np.intp)
    rim_index[first] = np.arange(len(first))
    closed = [faces, faces[:, ::-1] + size]
    for upper, lower in zip(rings, rings[1:]):
        nxt = rim_index[following]
        closed.append(np.column_stack((upper[nxt], upper, lower)))
        closed.append(np.column_stack((upper[nxt], lower, lower[nxt])))
    positions = np.vstack((vertices, offset, *(vertices[first] + p for p in (quarter, middle, three_quarter))))
    return positions, np.vstack(closed)


def marked_patch(values, triangles, mark, *, largest=True):
    """Clip vertex rows at zero, interpolating all columns at shared edge crossings."""
    mark = np.where(mark == 0, -1e-9 * max(1., np.max(np.abs(mark))), mark)
    points, faces = _clip(values, triangles, mark)
    if not len(faces):
        raise ValueError("The mark does not keep any surface")
    patch, facets = _compact(points, faces)
    if largest:
        patch, facets = _largest(patch, facets)
    return patch, facets, _boundary(facets)


def cut_surface(vertices, triangles, signed_mark, *, thickness=.005, smooth_steps=3, largest=True):
    """Clip at the zero mark and close the selected patch, without moving the exterior away from the rim.

    Input faces must have consistent outward winding and positions use metres.
    Positive marks are kept. Return exterior and closed meshes plus the directed
    exterior rim edges. Away from the rim the exterior is the source surface.
    """
    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles, dtype=np.intp)
    mark = np.asarray(signed_mark, dtype=float)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or triangles.ndim != 2 or triangles.shape[1] != 3
            or mark.shape != (len(vertices),) or not np.all(np.isfinite(mark))
            or not np.isfinite(thickness) or thickness <= 0 or smooth_steps < 0):
        raise ValueError("Expected metre positions, triangle indices, finite marks and positive thickness")
    # Give exact zeros a tiny outside value to avoid shared crossings landing
    # exactly on multiple copies of the same source vertex.
    outer, facets, rim = marked_patch(vertices, triangles, mark, largest=largest)
    return line_surface(outer, facets, rim, thickness=thickness, smooth_steps=smooth_steps)


def line_surface(outer, facets, rim, *, thickness, smooth_steps=3):
    """Rebuild the lining and bead around an already cut exterior."""
    outer = np.array(outer, dtype=float, copy=True)
    closed, solid = _round_rim(outer, facets, rim, thickness, smooth_steps)
    return CutSurface(outer, facets, closed, solid, rim)

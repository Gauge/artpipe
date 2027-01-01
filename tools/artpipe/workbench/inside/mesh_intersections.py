"""Classify contacts between indexed triangle faces in millimetres."""

import numpy as np


TOUCH, CROSSING, OVERLAP = 1, 2, 3
FLOAT_ERROR = 32 * np.finfo(float).eps


def section_interval(triangle, side, tangent, plane_epsilon):
    projected = triangle @ tangent
    on = projected[np.abs(side) <= plane_epsilon].tolist()
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = side[i], side[j]
        if min(a, b) < -plane_epsilon and max(a, b) > plane_epsilon:
            on.append(projected[i] - a * (projected[j] - projected[i]) / (b - a))
    return (min(on), max(on)) if on else None


def contact(a, b, n_a, n_b, shared, mm):
    tangent = np.cross(n_a, n_b)
    length = np.linalg.norm(tangent)
    if shared == 2 and length > 1e-10:
        return 0  # Each plane contains their common edge.
    relative_a, relative_b = a - b[0], b - a[0]
    side_a, side_b = relative_a @ n_b, relative_b @ n_a
    # Classify the given triangle planes, to avoid treating nearly parallel
    # faces that only share a vertex as coplanar.
    plane_epsilon = FLOAT_ERROR * max(np.abs(relative_a).max(), np.abs(relative_b).max())
    if any(min(side) > plane_epsilon or max(side) < -plane_epsilon for side in (side_a, side_b)):
        return 0
    if length > 1e-10:
        tangent /= length
        origin = a[0]
        i = section_interval(a - origin, side_a, tangent, plane_epsilon)
        j = section_interval(b - origin, side_b, tangent, plane_epsilon)
        if not i or not j:
            return 0
        overlap = min(i[1], j[1]) - max(i[0], j[0])
        if overlap > mm:
            return CROSSING if all(min(side) < -mm and max(side) > mm for side in (side_a, side_b)) else OVERLAP
        return TOUCH if overlap >= -mm and not shared else 0
    if max(np.abs(side_a).max(), np.abs(side_b).max()) > plane_epsilon:
        return 0

    # In the common plane the edge normals are the separating axes.
    boundary = False
    a, b = a - a[0], relative_b
    for triangle in (a, b):
        for start, end in zip(triangle, np.roll(triangle, -1, axis=0)):
            axis = np.cross(n_a, end - start)
            p, q = a @ axis, b @ axis
            overlap = min(p.max(), q.max()) - max(p.min(), q.min())
            margin = mm * np.linalg.norm(axis)
            if overlap < -margin:
                return 0
            boundary |= overlap <= margin
    if boundary:
        return TOUCH if not shared else 0
    return OVERLAP


def intersections(triangles, faces, mm, *, touches=False):
    """Yield crossing or overlapping pairs, optionally including point and edge contacts."""
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.where(lengths > 0, lengths, 1)[:, None]
    axis = np.argmax(high.max(axis=0) - low.min(axis=0))
    order = np.argsort(low[:, axis], kind="stable")
    stop = np.searchsorted(low[order, axis], high[order, axis] + mm, side="right")
    for place, i in enumerate(order):
        nearby = order[place + 1:stop[place]]
        overlapping = np.all((low[nearby] <= high[i] + mm) & (high[nearby] >= low[i] - mm), axis=1)
        nearby = nearby[overlapping & (lengths[nearby] > 0)]
        if lengths[i] == 0 or not len(nearby):
            continue
        shared = (faces[nearby, :, None] == faces[i, None, :]).any(axis=2).sum(axis=1)
        for j, vertices in zip(nearby, shared):
            if vertices == 3:
                continue
            kind = contact(triangles[i], triangles[j], normals[i], normals[j], vertices, mm)
            if kind > TOUCH or (touches and kind == TOUCH):
                yield min(i, j), max(i, j), kind

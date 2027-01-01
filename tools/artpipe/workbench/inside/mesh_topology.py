"""Oriented edge and vertex-fan checks for indexed polygon shells."""

import numpy as np


def closed_edges(faces, count):
    """Return the closed shell's edges and the two incident faces per edge."""
    if faces.ndim != 2 or not len(faces) or faces.shape[1] < 3:
        raise ValueError("expected faces with at least three vertices")
    if (faces < 0).any() or (faces >= count).any() or (np.diff(np.sort(faces, axis=1), axis=1) == 0).any():
        raise ValueError("invalid or collapsed face")
    width = faces.shape[1]
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), -1).reshape(-1, 2)
    order = np.lexsort((edges.max(1), edges.min(1)))
    if len(order) % 2 or not (edges[order[::2]] == edges[order[1::2], ::-1]).all():
        raise ValueError("open, non-manifold or inconsistently oriented edges")
    unique, incidence = np.unique(np.sort(edges[order[::2]], axis=1), axis=0, return_counts=True)
    if (incidence != 1).any():
        raise ValueError("more than two faces at an edge")

    # Following the paired edge from each outgoing corner visits its vertex fan.
    other = np.empty(len(edges), np.intp)
    other[order] = order.reshape(-1, 2)[:, ::-1].ravel()
    cycle = (other // width) * width + (other + 1) % width
    valence = np.bincount(faces.ravel(), minlength=count)
    if (valence < 3).any():
        raise ValueError("isolated or degenerate vertex")
    start = visited = np.arange(len(edges))
    corner_valence = valence[faces.ravel()]
    for i in range(1, int(valence.max())):
        visited = cycle[visited]
        if ((visited == start) & (i < corner_valence)).any():
            raise ValueError("more than one fan at a vertex")
    return unique, order.reshape(-1, 2) // width

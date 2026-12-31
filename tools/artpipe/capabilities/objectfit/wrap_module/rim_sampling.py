"""Resample boundary loops before adding thickness."""

import numpy as np

from garment_cut import _boundary
from .garment_shell import opening_loops


def _split_boundary(points, triangles, targets, next_ids):
    """Insert missing stations by splitting their adjacent face edges."""
    if not targets:
        return points, triangles
    triangles = list(map(list, triangles))
    owners = {}
    for i, triangle in enumerate(triangles):
        for j in range(3):
            pair = tuple(sorted((triangle[j], triangle[(j + 1) % 3])))
            if pair in targets:
                owners[pair] = i
    for edge, inserts in targets.items():
        if edge not in owners:
            continue
        face_index = owners[edge]
        face = triangles[face_index]
        j = next(
            (
                k
                for k in range(3)
                if tuple(sorted((face[k], face[(k + 1) % 3]))) == edge
            ),
            None,
        )
        if j is None:
            continue
        a, b, tip = face[j], face[(j + 1) % 3], face[(j + 2) % 3]
        first, extra = inserts
        chain = [a, *(extra if first == a else extra[::-1]), b]
        replacement = [[u, v, tip] for u, v in zip(chain[:-1], chain[1:])]
        triangles[face_index] = replacement[0]
        start = len(triangles)
        triangles.extend(replacement[1:])
        for k, patch in zip([face_index, *range(start, len(triangles))], replacement):
            for j in range(3):
                pair = tuple(sorted((patch[j], patch[(j + 1) % 3])))
                if pair in owners:
                    owners[pair] = k
    return np.vstack((points, next_ids)), np.asarray(triangles)


def resample_rims(vertices, triangles, rim, pitch=0.004, *, fixed=None):
    """Redistribute boundary indices to equal arc stations, preserving faces."""
    points = vertices.copy()
    parent = np.arange(len(points))
    chains = []
    for loop in opening_loops(rim):
        if fixed is not None and fixed[loop].all():
            continue
        xyz = points[loop].copy()
        length = np.linalg.norm(np.roll(xyz, -1, axis=0) - xyz, axis=1)
        stations = np.r_[0.0, np.cumsum(length)]
        if stations[-1] <= 3 * pitch:
            continue
        count = max(4, round(stations[-1] / pitch))
        step = stations[-1] / count
        desired = step * np.arange(count)
        fitted = np.column_stack(
            [np.interp(desired, stations, np.r_[values, values[0]]) for values in xyz.T]
        )
        bin_ids = np.rint(stations[:-1] / step).astype(int) % count
        ring = np.full(count, -1, dtype=int)
        for key in np.unique(bin_ids):
            take = np.flatnonzero(bin_ids == key)
            delta = abs(
                (stations[take] - desired[key] + stations[-1] / 2) % stations[-1]
                - stations[-1] / 2
            )
            keep = loop[take[delta.argmin()]]
            ring[key] = keep
            parent[loop[take]] = keep
            points[keep] = fitted[key]
        chains.append((ring, fitted))
    faces = parent[triangles]
    keep_face = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 2] != faces[:, 0])
    )
    faces = faces[keep_face]
    split, insert = {}, []
    for ring, fitted in chains:
        kept = np.flatnonzero(ring >= 0)
        for a, b in zip(kept, np.roll(kept, -1)):
            if b < a:
                b += len(ring)
            missing = np.arange(a + 1, b) % len(ring)
            if len(missing):
                first, last = ring[a], ring[b % len(ring)]
                additions = np.arange(
                    len(vertices) + len(insert),
                    len(vertices) + len(insert) + len(missing),
                )
                insert.extend(fitted[missing])
                split[tuple(sorted((first, last)))] = (first, additions)
    points, faces = _split_boundary(points, faces, split, insert)
    used, mapped = np.unique(faces, return_inverse=True)
    faces = mapped.reshape(faces.shape)
    try:
        new_rim = _boundary(faces)
        if len(opening_loops(new_rim)) != len(opening_loops(rim)):
            return vertices, triangles, rim
    except ValueError:
        return vertices, triangles, rim
    return points[used], faces, new_rim

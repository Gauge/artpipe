"""Measurements on reimported STL triangles in millimetres, inside Blender."""
from collections import defaultdict

import numpy as np


def boundaries(faces):
    """Label edge-connected shells and count simple cycles of unpaired edges."""
    parent = list(range(len(faces)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = {}
    for i, tri in enumerate(faces):
        for a, b in zip(tri, (tri[1], tri[2], tri[0])):
            edge = min(a, b), max(a, b)
            if edge in edges:
                first, count = edges[edge]
                parent[root(i)] = root(first)
                edges[edge] = first, count + 1
            else:
                edges[edge] = i, 1
    labels = {}
    shells = [labels.setdefault(root(i), len(labels)) for i in range(len(faces))]
    border = defaultdict(list)
    for (a, b), (_, count) in edges.items():
        if count == 1:
            border[a].append(b)
            border[b].append(a)
    seen = set()
    loops = branches = 0
    for start in border:
        if start in seen:
            continue
        stack, loop = [start], True
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                loop &= len(border[i]) == 2
                stack.extend(border[i])
        if loop:
            loops += 1
        else:
            branches += 1
    return shells, dict(shells=len(labels), holes=loops, branched_boundaries=branches,
                        open_edges=sum(len(v) for v in border.values()) // 2,
                        nonmanifold_edges=sum(n > 2 for _, n in edges.values()))


def inspect(points, triangles):
    from mathutils.bvhtree import BVHTree

    faces = triangles.tolist()
    shells, result = boundaries(faces)
    tree = BVHTree.FromPolygons(points.tolist(), faces, all_triangles=True)
    pairs = set()
    if result["shells"] > 1:
        for i, j in tree.overlap(tree):
            if shells[i] != shells[j]:
                pairs.add(tuple(sorted((shells[i], shells[j]))))

    # The first exit through an opposing face approximates the local thickness.
    # Sample in deterministic face order and avoid counting the starting plane.
    size = np.ptp(points, axis=0)
    epsilon = float(max(size.max(), np.abs(points).max()) * 1e-6)
    sample = np.linspace(0, len(faces)-1, min(len(faces), 50000), dtype=int)
    a, b, c = points[triangles[sample]].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    lengths = np.linalg.norm(normals, axis=1)
    hits, wall, location = 0, None, None
    for i, center, normal, length in zip(sample, (a+b+c)/3, normals, lengths):
        if not length:
            continue
        inward = -normal / length
        _, other, index, distance = tree.ray_cast(center + epsilon*inward, inward)
        if index is not None and index != i and np.dot(other, inward) > 0:
            hits += 1
            if wall is None or distance + epsilon < wall:
                wall = distance + epsilon
                location = center.tolist()
    return dict(result, triangles=len(faces), size_mm=size.tolist(),
                intersecting_shell_pairs=len(pairs), shell_pair_examples=sorted(pairs)[:16],
                minimum_wall_mm=wall, wall_location_mm=location, wall_samples=len(sample),
                wall_hits=hits, ray_offset_mm=epsilon,
                limitations=["Holes count simple boundary loops. A closed tunnel has none.",
                             "Shell pairs require surface contact. Containment and self-intersections are excluded.",
                             "Inward face-centre rays estimate wall thickness. Thin features can be missed.",
                             "Open, intersecting or inconsistently wound surfaces can give misleading distances."])

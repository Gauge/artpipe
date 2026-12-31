"""Keep the original outside of one hollow clay body. The output has no UVs or rig.

Run with python tools/dev/exterior.py surface.glb solid.glb. Inspect the seams
before binding. A gap in a garment and a leak can look alike to the air flood.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "artpipe"))
from capabilities.charbase.overlay import outermost


def outside(mesh, seen):
    """Cut between outer and inner faces where the join is shortest.

    Paying per edge length for a cut and per face area for disagreeing with
    the flood retains recesses and avoids cutting around isolated samples.
    """
    n = len(seen)
    a, b = mesh.face_adjacency.T
    edges = mesh.vertices[mesh.face_adjacency_edges]
    height = mesh.extents[1]
    cost = np.maximum(1, np.rint(np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1)
                                 * 18000 / height)).astype(int)
    weight = np.maximum(1, np.rint(3 * (mesh.area_faces / mesh.area_faces.mean()).clip(.15, 5))).astype(int)
    src, sink = n, n + 1
    faces = np.arange(n)
    graph = coo_matrix((np.r_[cost, cost, weight],
                        (np.r_[a, b, np.where(seen, src, faces)],
                         np.r_[b, a, np.where(seen, faces, sink)])), shape=(n + 2, n + 2)).tocsr()
    residual = graph - maximum_flow(graph, src, sink).flow
    residual.eliminate_zeros()
    return breadth_first_order(residual, src, return_predecessors=False)[1:]


def solid(mesh):
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError("Supply one closed, consistently wound clay body.")
    seen, ratio = outermost(mesh.vertices, mesh.faces, at_faces=True)
    if ratio >= .6:
        return mesh.copy()
    keep = outside(mesh, seen)
    if not len(keep):
        raise ValueError("Could not identify an exterior.")
    skin = mesh.submesh([keep], append=True, repair=False)
    skin = max(skin.split(only_watertight=False, repair=False), key=lambda piece: piece.area)
    boundary = skin.edges[trimesh.grouping.group_rows(skin.edges_sorted, require_count=1)]
    points, faces = skin.vertices.tolist(), skin.faces.tolist()
    if len(boundary):
        if len(np.unique(boundary)) != len(boundary):
            raise ValueError("Seams cross. Inspect the original body.")
        for loop in trimesh.graph.connected_components(boundary, min_len=3):
            ring = skin.vertices[loop]
            if np.ptp(ring, axis=0).max() > .06 * mesh.extents[1]:
                raise ValueError("Opening too wide to cap safely.")
            center = len(points)
            points.append(ring.mean(axis=0))
            faces.extend([b, a, center] for a, b in boundary if a in loop)
    result = trimesh.Trimesh(points, faces, process=False)
    if not result.is_volume or result.volume <= mesh.volume or result.area < .35 * mesh.area:
        raise ValueError("Could not close the outside safely.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    original = trimesh.load(args.source, force="mesh")
    body = solid(original)
    with args.out.open("xb") as dest:
        dest.write(body.export(file_type="glb"))
    print(f"Volume {original.volume:.6f} to {body.volume:.6f}, {len(body.faces)} triangles")

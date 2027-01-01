"""Optional libigl/CGAL worker. Read and write indexed triangle arrays only."""

import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "TBB_NUM_THREADS", "IGL_NUM_THREADS"):
    os.environ[variable] = "1"

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np


def winding_boundary(igl, cgal, points, faces):
    """Label both sides of each arrangement facet by positive winding."""
    vertices, triangles, _, parents, _ = cgal.remesh_self_intersections(
        points, faces, stitch_all=True, slow_and_more_precise_rounding=True,
        cutoff=max(1000, len(faces)),
    )
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    lengths = np.linalg.norm(normals, axis=1)
    shortest = np.minimum.reduce([np.linalg.norm(a-b, axis=1), np.linalg.norm(b-c, axis=1),
                                   np.linalg.norm(c-a, axis=1)])
    scale = float(np.ptp(points, axis=0).max())
    precision = max(scale * 5e-12, 1e-11)
    active = (lengths > 0) & (shortest > precision)
    triangles, parents = triangles[active], parents[active]
    centres = ((a+b+c)/3)[active]
    normals = normals[active] / lengths[active, None]
    if not len(triangles):
        raise ValueError("intersection arrangement has no classifiable facets")
    bvh = igl.FastWindingNumberBVH()
    bvh.init(points, faces, 3)

    def sides(factor):
        epsilon = np.maximum(precision * 4, np.minimum(scale * 1e-7, shortest[active] * factor))
        probes = np.concatenate([centres + epsilon[:, None]*normals, centres - epsilon[:, None]*normals])
        raw = bvh.winding_number(probes, 5.0)
        unsure = ~np.isfinite(raw) | (np.abs(raw - np.rint(raw)) > 0.025)
        if unsure.any() and unsure.sum() <= 2048:
            raw[unsure] = igl.winding_number(points, faces, probes[unsure])
        if not np.isfinite(raw).all() or (np.abs(raw - np.rint(raw)) > 0.025).any():
            raise ValueError("inside/outside winding is ambiguous at the refined surface")
        return np.rint(raw).reshape(2, -1)

    before, after = sides(1e-3), sides(2e-4)
    if not np.array_equal(before, after) or not np.all(before[1] - before[0] == 1):
        raise ValueError("inside/outside labels disagree across the refined surface")
    above, below = before > 0
    keep = above != below
    boundary = triangles[keep].copy()
    boundary[above[keep]] = boundary[above[keep]][:, ::-1]
    return vertices, boundary, parents[keep]


def main():
    mode, source, out = sys.argv[1:]
    try:
        import igl
        from igl.copyleft import cgal
    except ImportError as error:
        raise ValueError("install libigl with its CGAL bindings in the opt-in Python") from error
    with np.load(source, allow_pickle=False) as arrays:
        points, faces = arrays["vertices"], arrays["faces"]
    if mode in ("audit", "first"):
        pairs = cgal.remesh_self_intersections(
            points, faces, detect_only=True, first_only=mode == "first",
        )[2]
        np.savez(out, crossings=pairs)
        return
    if mode == "union":
        vertices, triangles, parents = cgal.mesh_boolean(points, faces, type_str="union")
    elif mode == "boundary":
        vertices, triangles, parents = winding_boundary(igl, cgal, points, faces)
    else:
        raise ValueError("unknown crossing-repair operation")
    np.savez(out, vertices=vertices, faces=triangles, parents=parents)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))

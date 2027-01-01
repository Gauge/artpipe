"""Find edges and tips that run out much thinner than the wall they belong to: a cut that grazes a wall leaves a sliver or a needle.

    python thin_check.py MODEL.glb [--sharp PART ...] [--share 0.3]

At many places on every part the way straight through to the other side is measured and compared with the usual way through close by.
Named are places under `--share` of it whose two sides close at less than 27 degrees over a visible width: the part, how thin, how
wide and long, and where. An even thin sheet, a square edge and a bevel are no slivers. `--sharp` names parts that are meant to have
an edge, such as a blade (* and ? work); they are listed and do not fail. A sliver is mended in the build: cut it off short, or
give the wall its thickness there. Exit 1 means that one was found.
"""
import argparse
import fnmatch
import json
import os
from pathlib import Path
import sys

for limit in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(limit, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from scipy.spatial import cKDTree

from workbench.fit_check import _together
from workbench.triangle_tree import TriangleTree, njit, ray_box

PLACES = 40000                              # measured on one part
ANGLE = np.cos(np.radians(27))


@njit(cache=True)
def through(points, ways, tree, skip):
    """For each point the nearest triangle that its way leaves the body through, and how far that is."""
    triangles, boxes, links = tree
    far, which = np.full(len(points), np.inf), np.full(len(points), -1)
    stack = np.empty(128, dtype=np.int64)
    for i in range(len(points)):
        p, d = points[i], ways[i]
        inverse = 1 / np.where(np.abs(d) < 1e-12, 1e-12, d)
        stack[0], size = 0, 1
        while size:
            size -= 1
            node = stack[size]
            box = boxes[node]
            near = 0.
            for k in range(3):
                near = max(near, min((box[0, k] - p[k]) * inverse[k], (box[1, k] - p[k]) * inverse[k]))
            if near > far[i] or not ray_box(p, inverse, box):
                continue
            a, b, start, end = links[node]
            if a >= 0:
                stack[size], stack[size + 1] = a, b
                size += 2
                continue
            for j in range(start, end):
                t = triangles[j]
                ux, uy, uz, vx, vy, vz = t[1, 0] - t[0, 0], t[1, 1] - t[0, 1], t[1, 2] - t[0, 2], t[2, 0] - t[0, 0], t[2, 1] - t[0, 1], t[2, 2] - t[0, 2]
                hx, hy, hz = d[1] * vz - d[2] * vy, d[2] * vx - d[0] * vz, d[0] * vy - d[1] * vx
                det = ux * hx + uy * hy + uz * hz
                if det > -1e-14 and det < 1e-14:
                    continue
                sx, sy, sz = p[0] - t[0, 0], p[1] - t[0, 1], p[2] - t[0, 2]
                x = (sx * hx + sy * hy + sz * hz) / det
                qx, qy, qz = sy * uz - sz * uy, sz * ux - sx * uz, sx * uy - sy * ux
                y, along = (d[0] * qx + d[1] * qy + d[2] * qz) / det, (vx * qx + vy * qy + vz * qz) / det
                if x >= -1e-9 and y >= -1e-9 and x + y <= 1 + 1e-9 and along > skip and along < far[i]:
                    far[i], which[i] = along, j
    return far, which


def places(tri, count, rng):
    """Points spread over a surface with at least one on every triangle, the way out there, and the area each stands for."""
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    many = np.ceil(area / area.sum() * count).astype(int)
    face = np.repeat(np.arange(len(tri)), many)
    u, v = rng.random((2, len(face)))
    flip = u + v > 1
    u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
    lone = many[face] == 1
    u, v = np.where(lone, 1 / 3, u), np.where(lone, 1 / 3, v)
    return tri[face, 0] + u[:, None] * (tri[face, 1] - tri[face, 0]) + v[:, None] * (tri[face, 2] - tri[face, 0]), cross[face] / area[face, None], area[face] / 2 / many[face]


def slivers(tri, *, share=.3, seen=1.):
    """Places of one closed part that run out thin, widest first. `seen` is the smallest length in mm that a viewer notices."""
    import trimesh
    cross = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    tri = tri[cross > 1e-9]
    size, rng = np.linalg.norm(np.ptp(tri.reshape(-1, 3), axis=0)), np.random.default_rng(1)
    points, out, area = places(tri, PLACES, rng)
    tree = TriangleTree(trimesh.Trimesh(*_welded(tri), process=False), 1e-3)
    wide, hit = through(points - out * 1e-6 * size, -out, tree.data, 2e-6 * size)
    ok = hit >= 0
    points, out, wide, hit, area = points[ok], out[ok], wide[ok], hit[ok], area[ok]
    other = tree.triangles[hit]
    other = np.cross(other[:, 1] - other[:, 0], other[:, 2] - other[:, 0])
    closing = -(other * out).sum(1) / np.maximum(np.linalg.norm(other, axis=1), 1e-12)
    # The wall of a place is the usual way through within a few walls of it, by surface and not by how finely it is divided.
    even = rng.choice(len(points), 8000, p=area / area.sum())
    usual = np.median(wide[even])
    about = max(3 * usual, .06 * size)
    even = even[:int(np.clip(24 * area.sum() / (np.pi * (.8 * about) ** 2), 300, 8000))]      # so that two dozen of them reach that far
    some = np.flatnonzero((wide < share * np.percentile(wide[even], 90)) & (closing > ANGLE))
    if not len(some):
        return [], usual
    near = cKDTree(points[even]).query(points[some], k=24, distance_upper_bound=about)[1]
    wall = np.nanmedian(np.append(wide[even], np.nan)[np.minimum(near, len(even))], axis=1)
    thin = wide[some] < share * wall
    some, wall = some[thin], wall[thin]
    if not len(some):
        return [], usual
    found, piece = [], _together(points[some], .8 * float(np.median(wall)))
    for k in range(piece.max() + 1):
        mine = some[piece == k]
        spread = np.sort(np.linalg.svd(points[mine] - points[mine].mean(0), compute_uv=False))[::-1] if len(mine) > 3 else np.zeros(3)
        about = float(np.median(wall[piece == k]))
        long = float(np.linalg.norm(np.ptp(points[mine], axis=0)))
        # Both sides of a sliver carry places: its surface is twice its width times its length.
        across = area[mine].sum() / 2 / max(long, 1e-9)
        if len(mine) < 6 or long < seen or across < .5 * about or spread[0] == 0:
            continue
        thinnest = points[mine[wide[mine].argmin()]]
        found.append({"thin_mm": round(float(np.percentile(wide[mine], 10)), 2), "wall_mm": round(about, 2), "wide_mm": round(float(across), 1), "long_mm": round(long, 1),
                      "at_mm": thinnest.round(1).tolist()})
    return sorted(found, key=lambda r: -r["wide_mm"] * r["long_mm"]), usual


def _welded(tri):
    points, index = np.unique(tri.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    return points, index.reshape(-1, 3)


def check(model, sharp=(), share=.3):
    from workbench.sides import Scene
    scene = Scene(model)
    tri = scene.points[scene.faces].astype(float)
    longest, rows, meant = np.ptp(scene.points, axis=0).max(), [], []
    for i, name in enumerate(scene.names):
        found, usual = slivers(tri[scene.owner == i], share=share, seen=.006 * longest)
        for f in found:
            said = f"{name} runs out to {f['thin_mm']} mm where its wall is {f['wall_mm']} mm, over {f['wide_mm']} x {f['long_mm']} mm at {f['at_mm']}"
            (meant if any(fnmatch.fnmatch(name, p) for p in sharp) else rows).append({"part": name, **f, "say": said})
    return {"status": "fail" if rows else "pass", "slivers": rows, "meant": meant, "parts": len(scene.names)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--sharp", nargs="*", default=[])
    parser.add_argument("--share", type=float, default=.3)
    args = parser.parse_args(argv)
    try:
        result = check(args.model, args.sharp, args.share)
    except (OSError, ValueError, KeyError) as error:
        result = {"status": "not checked", "why": str(error)}
    print(json.dumps(result))
    return {"pass": 0, "fail": 1, "not checked": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())

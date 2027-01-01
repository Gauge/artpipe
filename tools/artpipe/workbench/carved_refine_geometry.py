"""Bending-energy fairing constrained by the current apparent contours."""

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import LinearOperator, cg, splu
from scipy.spatial import cKDTree

from capabilities.retexture import mesh as vectors, raster
from workbench import carved_mesh as mesh


def read_quad_obj(file):
    points, faces = [], []
    with file.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                points.append([float(v) for v in line.split()[1:]])
            elif line.startswith("f "):
                faces.append([int(v.split("/")[0]) - 1 for v in line.split()[1:]])
    xyz, quads = np.asarray(points, float), np.asarray(faces, int)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("seed OBJ needs finite workbench coordinates")
    if (
        quads.ndim != 2
        or quads.shape[1] != 4
        or quads.min() < 0
        or quads.max() >= len(xyz)
    ):
        raise ValueError("seed OBJ needs indexed quads")
    mesh.edge_topology(quads, len(xyz))
    return xyz, quads


def face_normals(points, triangles):
    a, b, c = points[triangles].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def vertex_normals(points, triangles):
    face = face_normals(points, triangles)
    normal = np.zeros_like(points)
    np.add.at(normal, triangles.ravel(), np.repeat(face, 3, axis=0))
    return vectors.unit(normal)


def valid_motion(before, after, triangles, *, minimum_alignment=.035):
    a, b = [face_normals(points, triangles) for points in (before, after)]
    area = (a * a).sum(1)
    valid = area > 0
    return bool(np.isfinite(b).all() and
                ((a[valid] * b[valid]).sum(1) > minimum_alignment * area[valid]).all())


def safe_motion(seed, proposal, triangles, *, minimum_alignment=.035):
    """Back off local motion that would turn or nearly collapse a starting triangle."""
    normal = face_normals(seed, triangles)
    area = (normal * normal).sum(1)
    valid = area > 0
    threshold = minimum_alignment * area
    delta = proposal - seed
    factor = np.ones(len(seed))
    factor[triangles[~valid].ravel()] = 0.
    for _ in range(24):
        at = seed + factor[:, None] * delta
        bad = valid & ((normal * face_normals(at, triangles)).sum(1) <= threshold)
        if not bad.any():
            return at, int((factor < 1).sum())
        factor[triangles[bad].ravel()] *= 0.55
    # At large folds, a uniformly reduced move might be the only valid update.
    for fraction in (0.25, 0.125, 0.0625, 0.03125):
        delta[triangles[~valid].ravel()] = 0.
        at = seed + fraction * delta
        if valid_motion(seed, at, triangles, minimum_alignment=minimum_alignment):
            return at, len(seed)
    return seed.copy(), len(seed)


def metric(p, tri):
    """Return lumped area and the symmetric mass-weighted bending matrix."""
    xyz = p[tri]
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    area = np.linalg.norm(cross, axis=1)
    mass = np.bincount(
        tri.ravel(), weights=np.repeat(area / 6, 3), minlength=len(p)
    ).clip(1e-3)
    start, end, weight = [], [], []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        a, b = xyz[:, j] - xyz[:, i], xyz[:, k] - xyz[:, i]
        cot = np.einsum("ij,ij->i", a, b) / area.clip(1e-8)
        start += [tri[:, j], tri[:, k]]
        end += [tri[:, k], tri[:, j]]
        weight += [cot / 2, cot / 2]
    raw = sparse.csr_matrix(
        (np.concatenate(weight), (np.concatenate(start), np.concatenate(end))),
        shape=(len(p), len(p)),
    )
    raw.data = np.clip(raw.data, 0.0, 3.0)
    raw.eliminate_zeros()
    lap = sparse.diags(np.asarray(raw.sum(1)).ravel()) - raw
    bend = lap @ sparse.diags(1 / mass) @ lap
    return mass, bend


def projection(view, p):
    sx, sy = view.camera.project(p)[0].T
    sx, sy = sx - 0.5, sy - 0.5
    loc = [sy, sx]
    f = ndimage.map_coordinates(
        view.distance, loc, order=1, mode="constant", cval=-1000, prefilter=False
    )
    dg = (
        np.array(
            [
                ndimage.map_coordinates(
                    view.distance,
                    [sy, sx + 0.8],
                    order=1,
                    mode="nearest",
                    prefilter=False,
                )
                - ndimage.map_coordinates(
                    view.distance,
                    [sy, sx - 0.8],
                    order=1,
                    mode="nearest",
                    prefilter=False,
                ),
                ndimage.map_coordinates(
                    view.distance,
                    [sy + 0.8, sx],
                    order=1,
                    mode="nearest",
                    prefilter=False,
                )
                - ndimage.map_coordinates(
                    view.distance,
                    [sy - 0.8, sx],
                    order=1,
                    mode="nearest",
                    prefilter=False,
                ),
            ]
        ).T
        / 1.6
    )
    axis = dg @ np.stack([view.camera.right, -view.camera.up])
    unit = np.linalg.norm(axis, axis=1)
    return f / view.camera.scale, axis / np.maximum(unit[:, None], 0.05), unit > 0.22


def contour(view, p, tri, step):
    cam = view.camera
    px, z = cam.project(p)
    q = min(1.0, 360 / max(cam.size))
    size = tuple(np.ceil(np.array(cam.size) * q).astype(int))
    f, weights, _, depth = raster.fill((px * q)[tri], size, z[tri])
    hit = (f >= 0).astype("u1")
    cycles, _ = cv2.findContours(hit, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    strand = [c[::2, 0] for c in cycles if len(c) > 12]
    if not strand:
        return np.empty(0, int)
    xy = np.concatenate(strand)
    row, col = xy[:, 1], xy[:, 0]
    ids = tri[f[row, col], weights[row, col].argmax(1)]
    ids = np.unique(ids)
    return ids


def contours(views, p, tri, step):
    """Use only the currently visible outline curve to pick support constraints."""
    for v in views:
        if v.camera.distance:
            continue
        i = contour(v, p, tri, step)
        if not len(i):
            continue
        before, direction, sane = projection(v, p[i])
        # Samples on internal contours without matching reference cannot force a tether.
        keep = sane & (np.abs(before) < max(4 * step, 2 / v.camera.scale))
        yield (
            i[keep],
            direction[keep],
            np.sum(p[i[keep]] * direction[keep], axis=1) - before[keep],
        )


def aligned_witnesses(points, tri, views, marks, span):
    by_view = {}
    for mark in marks.values():
        if mark.kind != "triangulated":
            continue
        first = next(iter(mark.record["pixels"]))
        by_view.setdefault(first, []).append(mark)
    norm = vertex_normals(points, tri)
    indexes, axes, targets = [], [], []
    for name, items in by_view.items():
        if name not in views:
            continue
        v = views[name]
        cam = v.camera
        xy, z = cam.project(points)
        scale = min(1.0, 420 / max(cam.size))
        size = tuple(np.ceil(np.array(cam.size) * scale).astype(int))
        ids, bary, _, _ = raster.fill(xy[tri] * scale, size, z[tri])
        coords = np.array([m.record["pixels"][name] for m in items]) * scale
        x, y = coords.astype(int).T
        face = ids[y, x]
        valid = face >= 0
        if not valid.any():
            continue
        face = face[valid]
        weighted = bary[y[valid], x[valid]]
        xyz = np.array([m.xyz for m in items])[valid]
        d = tri[face, weighted.argmax(1)]
        near = np.sum(points[tri[face]] * weighted[..., None], axis=1)
        axis = norm[d]
        depth = np.einsum("ij,ij->i", xyz - near, axis)
        direction = axis @ cam.back
        keep = (abs(depth) < span * 0.048) & (direction > 0.19)
        indexes.extend(d[keep])
        axes.extend(axis[keep])
        targets.extend(np.einsum("ij,ij->i", points[d[keep]], axis[keep]) + depth[keep])
    if not indexes:
        return np.empty(0, int), np.empty((0, 3)), np.empty(0)
    i, n, b = np.array(indexes), np.stack(axes), np.array(targets)
    residual = b - (points[i] * n).sum(1)
    near = cKDTree(points[i]).query_ball_point(points[i], span * 0.033)
    valid = np.ones(len(i), bool)
    for k, j in enumerate(near):
        j = np.asarray(j)
        j = j[n[j] @ n[k] > 0.68]
        if len(j) < 4:
            continue
        central = np.median(residual[j])
        delta = np.median(abs(residual[j] - central))
        valid[k] = abs(residual[k] - central) < max(span * 0.006, 2.8 * delta)
    return i[valid], n[valid], b[valid]


def fair(points, quads, views, marks, contacts):
    """Penalize bending and exterior projection while allowing depth along an outline ray."""
    tri = mesh.triangulate(points, quads)
    step = float(
        np.median(np.linalg.norm(points[quads[:, 0]] - points[quads[:, 1]], axis=1))
    )
    mass, bend = metric(points, tri)
    length = np.ptp(points, axis=0).max()
    fair_mm = length * 0.047
    regular = mass / fair_mm**4
    core = (bend + sparse.diags(regular)).tocsr()
    seed = regular[:, None] * points
    n = len(points)
    tree = cKDTree(points)
    cache = list(contours(views, points, tri, step))
    nearest = np.array([m.xyz for m in marks.values() if m.kind != "assumed"]).reshape(
        -1, 3
    )
    error, which = tree.query(nearest)
    usable = error < 3.2 * step
    nearest, which = nearest[usable], which[usable]
    at = points.copy()
    stats = []
    for repeat in range(2):
        mats = np.zeros((n, 3, 3))
        val = seed.copy()

        def planes(i, a, b, w):
            aa = np.einsum("ni,nj->nij", a, a)
            np.add.at(mats, i, w * aa)
            np.add.at(val, i, w * a * b[:, None])

        for i, norm, target in (*cache, *contours(views, at, tri, step)):
            planes(i, norm, target, 10.0)
        # Every silhouette limits exterior volume. Its interior pixels provide no attraction term.
        for v in views:
            if v.camera.distance:
                continue
            d, axis, sane = projection(v, at)
            bad = np.flatnonzero((d > -0.18 * step) & sane)
            if len(bad):
                target = (at[bad] * axis[bad]).sum(1) - d[bad] + 0.15 / v.camera.scale
                planes(bad, axis[bad], target, 8.0 * (repeat + 1))
        for c in contacts:
            if not c.trim:
                continue
            use = np.flatnonzero(c.near(points, step * 0.7))
            if len(use):
                norm = np.repeat(c.axes[2][None], len(use), axis=0)
                planes(use, norm, np.full(len(use), c.at @ c.axes[2]), 20.0)
        if len(which):
            for axis in np.eye(3):
                planes(
                    which,
                    np.repeat(axis[None], len(which), axis=0),
                    nearest @ axis,
                    3.0,
                )
        avg = np.trace(mats, axis1=1, axis2=2) / 3.0
        factor = splu((core + sparse.diags(avg)).tocsc())

        def fun(x):
            q = x.reshape(-1, 3)
            return (core @ q + np.einsum("nij,nj->ni", mats, q)).ravel()

        H = LinearOperator((n * 3, n * 3), matvec=fun)
        P = LinearOperator(
            H.shape, matvec=lambda x: factor.solve(x.reshape(-1, 3)).ravel()
        )
        x, state = cg(H, val.ravel(), x0=at.ravel(), M=P, rtol=2e-5, maxiter=140)
        delta = x.reshape(-1, 3) - points
        candidate = (
            points
            + delta
            * np.minimum(
                1.0, (0.16 * length) / np.maximum(np.linalg.norm(delta, axis=1), 1e-7)
            )[:, None]
        )
        at, curtailed = safe_motion(points, candidate, tri)
        stats.append(
            {
                "cg_status": int(state),
                "curtailed_vertices": curtailed,
                "p95_displacement_mm": float(
                    np.percentile(np.linalg.norm(at - points, axis=1), 95)
                ),
            }
        )
    return at, stats


def reposition(points, quads, views, marks, contacts, strength=1.3):
    """Move between views to the new parallax depths before reselecting contour support."""
    triangles = mesh.triangulate(points, quads)
    normal = vertex_normals(points, triangles)
    span = float(np.ptp(points, axis=0).max())
    i, axis, target = aligned_witnesses(points, triangles, views, marks, span)
    if len(i) < 12:
        return points.copy(), {"patch_constraints": len(i)}
    travel = target - (points[i] * axis).sum(1)
    tree = cKDTree(points[i])
    proposed = points.copy()
    width = max(2.0, span * 0.028)
    reach = span * 0.085
    keep = np.ones(len(points))
    for contact in contacts:
        if contact.trim:
            keep = np.minimum(
                keep,
                np.clip(abs(contact.measure(points)) / max(0.6, span * 0.007), 0, 1),
            )
    for start in range(0, len(points), 25000):
        patch = slice(start, start + 25000)
        distance, near = tree.query(points[patch], k=min(18, len(i)))
        normal_agreement = (axis[near] * normal[patch, None]).sum(2)
        support = np.maximum(0.0, (normal_agreement - 0.43) / 0.57)
        weight = np.exp(-0.5 * (distance / width) ** 2) * support**2
        weight *= np.clip(1 - (distance / reach) ** 4, 0.0, 1.0)
        total = weight.sum(1)
        mean = (weight * travel[near]).sum(1) / np.maximum(0.025, total)
        shift = (
            np.clip(mean, -span * 0.039, span * 0.026) * np.tanh(total * 2.5) * strength
        )
        proposed[patch] += normal[patch] * (shift * keep[patch])[:, None]
    result, limited = safe_motion(points, proposed, triangles)
    return result, {
        "patch_constraints": len(i),
        "curtailed_vertices": limited,
        "p95_displacement_mm": float(
            np.percentile(np.linalg.norm(result - points, axis=1), 95)
        ),
    }

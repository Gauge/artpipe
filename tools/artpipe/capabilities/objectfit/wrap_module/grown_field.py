"""Shared silhouette correspondences and bounded smooth free-surface fit in mm."""

import cv2
import numpy as np
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.sparse.linalg import spsolve
from capabilities.retexture.raster import fill
from capabilities.garmentextract.projection import project
from .grown_edges import seen_corners


def samples(xy, faces, inverse, size):
    """Grown panel depth raster, cropped before sampling silhouette rays."""
    lo = np.maximum(0, np.floor(xy.min(0) - 2).astype(int))
    hi = np.minimum(size, np.ceil(xy.max(0) + 2).astype(int))
    if np.any(hi <= lo):
        raise ValueError("Projection is outside the sheet. Check the camera.")
    ids, bary, _, _ = fill((xy - lo)[faces], tuple(hi - lo), -inverse[faces])
    contours = cv2.findContours(
        (ids >= 0).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    arc = max(contours, key=cv2.contourArea)[:, 0]
    x, y = arc.T
    return arc + lo + 0.5, faces[ids[y, x]], bary[y, x]


def chart(v, along, height_intervals=10):
    """Cubic B-splines on a periodic perimeter or length and height grid."""
    x, y, z = v.T
    a = (z - z.min()) / np.ptp(z) * 30 if along else np.arctan2(x, z) * 30 / (2 * np.pi)
    b = (y - y.min()) / np.ptp(y) * height_intervals
    height_count = height_intervals + 1
    n = 31 if along else 30

    def basis(t, count, wrap):
        u = t - np.floor(t)
        for i, q in enumerate(
            [
                (1 - u) ** 3,
                4 - 6 * u * u + 3 * u**3,
                1 + 3 * u + 3 * u * u - 3 * u**3,
                u**3,
            ]
        ):
            idx = np.floor(t).astype(int) + i - 1
            yield idx % count if wrap else idx.clip(0, count - 1), q / 6

    indices = []
    values = []
    for i, q in basis(a, n, not along):
        for j, r in basis(b, height_count, False):
            indices.append(height_count * i + j)
            values.append(q * r)
    mat = sp.csr_matrix(
        (
            np.stack(values, 1).ravel(),
            np.stack(indices, 1).ravel(),
            np.arange(len(v) + 1) * 16,
        ),
        shape=(len(v), height_count * n),
    )

    if not along:
        # Every angle at the pole represents the same material point.
        # Collapse angular variation continuously over the inner radius.
        radius = np.hypot(x, z) / (0.38 * min(np.ptp(x), np.ptp(z)))
        blend = np.minimum(1, radius) ** 2 * (3 - 2 * np.minimum(1, radius))
        vertical = mat @ sp.vstack([sp.eye(height_count)] * n)
        common = vertical @ sp.hstack([sp.eye(height_count) / n] * n)
        mat = (
            mat.multiply(blend[:, None]) + common.multiply(1 - blend[:, None])
        ).tocsr()
        mat.eliminate_zeros()

    def diff(m, periodic):
        eye = sp.eye(m, format="csr")
        d = eye[np.roll(np.arange(m), 1)] - eye
        return d if periodic else d[1:]

    h = sp.kron(diff(n, not along), sp.eye(height_count))
    k = sp.kron(sp.eye(n), diff(height_count, False))
    penalty = sp.vstack(
        [0.09 * sp.eye(height_count * n), 0.46 * h, 0.52 * k, 2.8 * h.T @ h, 2.8 * k.T @ k],
        format="csr",
    )
    return mat, penalty if along else 1.8 * penalty


def transform(yaw, mirror):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[mirror * c, 0, -mirror * s], [0, 1, 0], [s, 0, c]])


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s], [-s, c]])


def observe(v, faces, obs, local):
    view, cam = obs["view"], obs["camera"]
    world = v @ obs["axes"] + obs["pos"]
    xy, inv = project(world * 0.001, cam, view)
    rot = rotation(local[2])
    pivot = obs["pivot"]
    xy = (xy - pivot) @ rot + pivot + local[:2]
    if "aperture" in obs:
        # A support occludes the far lip when looking through an opening.
        # Keep the near wall to the centre plane of that opening. Only
        # crop within its projected horizontal span and below its crown.
        ring = obs["aperture"]
        mid = np.median(inv[ring])
        inside = (xy[:, 0] >= xy[ring, 0].min()) & (xy[:, 0] <= xy[ring, 0].max())
        hidden = inside & (inv < mid) & (xy[:, 1] >= xy[ring, 1].min())
        faces = faces[~hidden[faces].all(axis=1)]
    arc, f, b = samples(xy, faces, inv, obs["edges"].seen.shape[::-1])
    target = obs["target"]
    dist, ix = cKDTree(arc).query(target)
    mm = 1000 / (view["focal_pixels"] * np.einsum("ij,ij->i", inv[f[ix]], b[ix]))
    return arc, ix, f[ix], b[ix], dist * mm, mm


def fit(mesh, observations, along=False, steps=9, *, rim_matches=None, finish_pose=True):
    """Alternate visible ray hits and one coupled pose/shape solve.

    The same cubic vector field moves all nested surfaces, including edge
    beads and sole. Its bending penalty is independent of tessellation.
    """
    if steps < 1 or not observations:
        raise ValueError("Provide registered views and at least one fit step.")
    v = mesh.vertices.copy()
    basis, reg = chart(v, along, min(o.get("height_intervals", 10) for o in observations))
    n = basis.shape[1]
    if not along and len({o["side"] for o in observations}) == 1:
        # A constant offset duplicates the rigid translation and makes
        # the lever arm for a turn arbitrarily long. Anchor its mean.
        reg = sp.vstack([reg, sp.csr_matrix(np.ones((1, n)) * 10 / n)])
    fields = np.zeros((3, n))
    local = np.array([o.get("initial_pose", [*o.get("initial_shift", [0., 0.]), 0.])
                      for o in observations], dtype=float)
    for p, o in zip(local, observations):
        p[:2] *= min(1., o["limit"] / max(1e-6, np.linalg.norm(p[:2])))
    registered = all(o.get("registered", False) for o in observations)
    sides = sorted({o["side"] for o in observations})
    turns = np.zeros(len(sides))
    for o in observations:
        e = o["edges"]
        o["start"] = o["axes"].copy()
        o["target"] = o.get("silhouette_targets", np.argwhere(e.own)[:, ::-1] + 0.5)
        if len(o["target"]) < 5 and "silhouette_targets" not in o:
            raise ValueError("Too few own edges. Check layer order and segmentation.")
        o["pivot"] = project(o["pos"][None] * 0.001, o["camera"], o["view"])[0][0]
        corners = seen_corners(e)
        o["trust"] = (
            1 + 0.5 * (cKDTree(corners).query(o["target"])[0] < 2)
            if len(corners)
            else np.ones(len(o["target"]))
        ) * o.get("silhouette_confidence", 1.)

    def eval_view(vertices, j):
        o = observations[j]
        arc, idx, f, b, errors, mm = observe(vertices, mesh.faces, o, local[j])
        o["arc"] = arc
        o["p95"] = float(np.percentile(errors, 95)) if len(errors) else None
        o["pose"] = local[j].copy()
        tangent = gaussian_filter1d(arc, 1.65, order=1, mode="wrap", axis=0)[idx]
        normal = tangent[:, ::-1] * [1, -1]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-6)
        target, trust = o["target"], o["trust"]
        if rim_matches is not None:
            rim_target, rim_faces, rim_bary, rim_normal, rim_mm, rim_error, rim_trust = rim_matches(
                vertices, o, local[j]
            )
            o["rim_p95"] = float(np.percentile(rim_error, 95)) if len(rim_error) else None
            target, f, b, normal, mm, errors, trust = (
                np.concatenate((a, other)) for a, other in zip(
                    (target, f, b, normal, mm, errors, trust),
                    (rim_target, rim_faces, rim_bary, rim_normal, rim_mm, rim_error, rim_trust),
                )
            )
        hit = np.sum(vertices[f] * b[:, :, None], axis=1)
        view, cam = o["view"], o["camera"]
        pos = hit @ o["axes"] + o["pos"]
        pixels = project(pos * 0.001, cam, view)[0]
        rot = rotation(local[j, 2])
        deriv = [
            (project((pos + axis) * 0.001, cam, view)[0] - pixels) @ rot
            for axis in o["axes"]
        ]
        lever = (pixels - o["pivot"]) @ rot
        proj = lever + o["pivot"] + local[j, :2]
        deriv.extend([np.array([1, 0]), np.array([0, 1]), lever[:, ::-1] * [-1, 1]])
        jac = np.column_stack([np.sum(normal * d, axis=1) for d in deriv]) * mm[:, None]
        speed = (pos - o["pos"]) @ np.array(
            [[0.0, 0.0, -1], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        )
        drift = (
            (project((pos + speed * 0.001) * 0.001, cam, view)[0] - pixels)
            @ rot
            * 1000.0
        )
        turn = np.zeros((len(hit), len(sides)))
        turn[:, sides.index(o["side"])] = np.sum(normal * drift, axis=1) * mm
        residual = np.sum(normal * (target - proj), axis=1) * mm
        hits = (
            sp.csr_matrix(
                (b.ravel(), f.ravel(), np.arange(len(f) + 1) * 3),
                shape=(len(f), len(v)),
            )
            @ basis
        )
        rows = sp.hstack(
            [hits.multiply(col[:, None]) for col in jac[:, :3].T]
            + [
                sp.csr_matrix(
                    (
                        jac[:, 3:].ravel(),
                        np.tile(np.arange(3) + 3 * j, len(f)),
                        np.arange(len(f) + 1) * 3,
                    ),
                    shape=(len(f), local.size),
                ),
                sp.csr_matrix(turn),
            ],
            format="csr",
        )
        weights = np.sqrt(
            trust
            * np.minimum(1, 18 / np.maximum(errors, 1))
        )
        weights *= np.sqrt(1 + min(iteration / 5, 1) * np.clip((errors - 4) / 2, 0, 6))
        return rows.multiply(weights[:, None]), weights * residual

    # Keep a common base position. Per-card shifts cannot propagate to the rig.
    penalty = sp.block_diag(
        [reg] * 3
        + [
            sp.diags(
                np.tile(
                    [1.0, 1.0, 350.0] if registered else [0.38, 0.38, 64], len(local)
                )
            ),
            (2000 if registered else (40 if along or len(sides) > 1 else 220))
            * sp.eye(len(sides)),
        ],
        format="csr",
    )
    prior = penalty.T @ penalty
    roll_bounds = np.deg2rad([o.get("roll_degrees", 8.) for o in observations])
    verts = v
    best = np.inf
    saved = None
    for iteration in range(steps + 1):
        verts = v + basis @ fields.T
        rows, res = zip(*(eval_view(verts, j) for j in range(len(local))))
        errors = [o["p95"] for o in observations if o["p95"] is not None]
        score = max(errors) + .2 * np.mean(errors) if errors else 0.
        if saved is None or score < best:
            best = score
            saved = (
                verts.copy(),
                local.copy(),
                [
                    (
                        o["pos"].copy(),
                        o["axes"].copy(),
                        o["pivot"].copy(),
                        o["arc"],
                        o["p95"],
                        o["pose"],
                    )
                    for o in observations
                ],
            )
        if iteration == steps:
            if not along:
                verts, local, replay = saved
                for o, old in zip(observations, replay):
                    o["pos"], o["axes"], o["pivot"], o["arc"], o["p95"], o["pose"] = old
            break
        a = sp.vstack(rows, format="csr")
        state = np.r_[fields.ravel(), local.ravel(), turns]
        lhs = a.T @ a + prior
        rhs = a.T @ np.concatenate(res) - prior @ state
        change = spsolve(lhs, rhs)
        rolls = 3 * n + np.arange(2, local.size, 3)
        for _ in range(3):
            trial = state[rolls] + change[rolls]
            bounded = np.clip(trial, -roll_bounds, roll_bounds)
            active = abs(trial - bounded) > 1.0e-6
            if not active.any():
                break
            rows = rolls[active]
            lhs = lhs + sp.csr_matrix(
                (np.full(len(rows), 1.0e8), (rows, rows)), shape=lhs.shape
            )
            rhs[rows] += 1.0e8 * (bounded[active] - state[rows])
            change = spsolve(lhs, rhs)
        state += (0.4 if registered else 0.74) * change
        fields = state[: 3 * n].reshape(3, n)
        local = state[3 * n : 3 * n + local.size].reshape(-1, 3)
        turns = state[-len(sides) :].copy()
        for o in observations:
            k = sides.index(o["side"])
            if along:
                start = np.arctan2(o["start"][2, 0], o["start"][2, 2])
                lo, hi = sorted([0.0, np.radians(35) * o["side"]])
                turns[k] = np.clip(turns[k] + start, lo, hi) - start
            o["axes"] = o["start"] @ transform(turns[k], 1)
        if iteration < steps - 1 and all(o.get("recenter", True) for o in observations):
            for side in set(o["side"] for o in observations):
                group = [j for j, o in enumerate(observations) if o["side"] == side]

                def jac(o):
                    v = o["pos"][None] * 0.001
                    xy = project(v, o["camera"], o["view"])[0]
                    return (
                        project(v + 0.001 * np.eye(3), o["camera"], o["view"])[0] - xy
                    ).T

                axes = np.vstack([jac(observations[j]) for j in group])
                weights = np.array(
                    [
                        1 if observations[j]["angle"] in (0, 90, 270) else 0
                        for j in group
                    ]
                ).repeat(2)
                delta = np.linalg.lstsq(
                    axes * weights[:, None],
                    local[group, :2].ravel() * weights,
                    rcond=0.01,
                )[0]
                # Keep the front/profile origin as close as possible while
                # intersecting the permitted image-shift discs of all views.
                for _ in range(5):
                    for j, proj in zip(group, axes.reshape(-1, 2, 3)):
                        diff = local[j, :2] - proj @ delta
                        excess = 1 - observations[j]["limit"] / max(
                            1.0e-6, np.linalg.norm(diff)
                        )
                        if excess > 0:
                            delta += np.linalg.pinv(proj) @ (excess * diff)
                for j in group:
                    o = observations[j]
                    o["pos"] += delta
                    center = project(o["pos"][None] * 0.001, o["camera"], o["view"])[0][
                        0
                    ]
                    local[j, :2] -= center - o["pivot"]
                    o["pivot"] = center
        for p, o, bound in zip(local, observations, roll_bounds):
            p[:2] *= min(1, o["limit"] / max(1e-6, np.linalg.norm(p[:2])))
            p[2] = np.clip(p[2], -bound, bound)
    if not finish_pose:
        return verts - v
    # Finish the registration on the measured contour, with shape frozen.
    # Keep only improvements verified by re-rasterizing the whole view.
    from scipy.optimize import minimize

    for j, o in enumerate(observations):
        if not len(o["target"]):
            continue
        base = local[j].copy()
        arc = o["arc"]
        tree = cKDTree(arc)
        pivot = o["pivot"]

        def score(q):
            delta = q[:2]
            trial = (
                (o["target"] - pivot - base[:2] - delta) @ rotation(-q[2] / 100)
                + pivot
                + base[:2]
            )
            errors = tree.query(trial)[0]
            excess = max(0, np.linalg.norm(base[:2] + delta) - o["limit"])
            return np.percentile(errors, 95) + 0.12 * errors.mean() + 5 * excess

        bound = roll_bounds[j] * 100
        bounds = [
            (-8.0, 8.0),
            (-8.0, 8.0),
            (-bound - 100 * base[2], bound - 100 * base[2]),
        ]
        result = minimize(
            score, np.zeros(3), method="Powell", bounds=bounds, options={"maxiter": 8}
        )
        shift = base + result.x / [1, 1, 100]
        shift[:2] *= min(1, o["limit"] / max(1e-6, np.linalg.norm(shift[:2])))
        new, _, _, _, err, _ = observe(verts, mesh.faces, o, shift)
        if np.percentile(err, 95) < o["p95"]:
            o.update(arc=new, p95=float(np.percentile(err, 95)), pose=shift)
    return verts - v

"""Isolated CPU Newton Style3D cloth solver worker for `clothbake` (Apache-2.0, CPU-only)."""
import json
import math
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
import newton  # noqa: E402
from newton.solvers import style3d  # noqa: E402


def _interpolate_center(points, t):
    f = (len(points) - 1) * t
    a = np.asarray(points[math.floor(f)], dtype=float)
    b = np.asarray(points[math.ceil(f)], dtype=float)
    return a + (b - a) * (f % 1)


def solve(payload):
    cache_dir = payload.get("warp_cache")
    wp.config.quiet = True
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        wp.config.kernel_cache_dir = str(cache_dir)
    wp.init()
    wp.set_device("cpu")

    rest = np.asarray(payload["rest"], dtype=float)
    faces = np.asarray(payload["faces"], dtype=np.int32)
    step = payload["step"]
    pins = [int(p) for p in step["pins"]]
    proxies = step.get("proxies") or []
    accel = tuple(float(v) for v in step["acceleration"])
    fps = int(step["fps"])
    n_frames = int(step["frames"])
    sub = max(6, int(step.get("substeps", 4)))
    iters = max(20, int(step.get("iterations", 20)))
    damping = float(step.get("damping", 0.01))
    memory = float(step.get("memory", 0.0))
    stiffness = float(payload.get("stiffness", 2.0e6))
    density = float(payload.get("density", 0.2))

    edges = np.unique(np.sort(np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1), axis=0)
    lengths = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)
    p95_edge = float(np.percentile(lengths, 95))
    med_edge = float(np.median(lengths))
    face_pad = min(0.12, p95_edge / math.sqrt(3.0))

    # Build isometric per-triangle 2D panel coordinates so arbitrarily oriented 3D garments
    # (skirts, capes, coats, folded meshes) keep exact rest edge lengths and non-degenerate areas.
    p0, p1, p2 = rest[faces[:, 0]], rest[faces[:, 1]], rest[faces[:, 2]]
    e1 = p1 - p0
    l1 = np.linalg.norm(e1, axis=1)
    u_axis = e1 / np.maximum(l1[:, None], 1e-12)
    e2 = p2 - p0
    x2 = np.sum(e2 * u_axis, axis=1)
    y2 = np.linalg.norm(e2 - x2[:, None] * u_axis, axis=1)
    panel_verts = []
    for i in range(len(faces)):
        panel_verts.append(wp.vec2(0.0, 0.0))
        panel_verts.append(wp.vec2(float(l1[i]), 0.0))
        panel_verts.append(wp.vec2(float(x2[i]), float(y2[i])))
    panel_indices = list(range(3 * len(faces)))

    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=accel)
    newton.solvers.SolverStyle3D.register_custom_attributes(builder)
    style3d.add_cloth_mesh(
        builder,
        pos=wp.vec3(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0, 0.0, 0.0),
        vertices=[wp.vec3(*v.tolist()) for v in rest],
        indices=faces.reshape(-1).astype(int).tolist(),
        panel_verts=panel_verts,
        panel_indices=panel_indices,
        density=density,
        tri_aniso_ke=wp.vec3(stiffness, stiffness, stiffness * 0.25),
        edge_aniso_ke=wp.vec3(1.0e-4, 1.0e-4, 1.0e-4),
        particle_radius=max(0.004, 0.25 * med_edge),
    )

    free = np.ones(len(rest), dtype=bool)
    for p in pins:
        builder.particle_mass[p] = 0.0
        builder.particle_flags[p] = 0
        free[p] = False

    proxy_bodies = []
    for sp in proxies:
        r_eff = math.sqrt(float(sp["radius"]) ** 2 + face_pad ** 2)
        c0 = _interpolate_center(sp["centers"], 0.0)
        bid = builder.add_body(
            xform=wp.transform(wp.vec3(*c0.tolist()), wp.quat_identity()),
            mass=0.0,
        )
        builder.add_shape_sphere(bid, radius=r_eff)
        proxy_bodies.append((bid, sp))

    # Optional static body mesh collider (e.g., garment draped over a character torso).
    body_mesh = payload.get("body_mesh")
    if body_mesh is not None:
        b_verts = np.asarray(body_mesh["vertices"], dtype=np.float32)
        b_tris = np.asarray(body_mesh["triangles"], dtype=np.int32).reshape(-1)
        mesh_obj = newton.Mesh(b_verts, b_tris)
        bid = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), mass=0.0)
        builder.add_shape_mesh(bid, mesh=mesh_obj)

    model = builder.finalize(device="cpu")
    model.soft_contact_ke = max(1.0e5, stiffness * 0.5)
    model.soft_contact_kd = 1.0e2
    model.soft_contact_mu = 0.3

    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    solver = newton.solvers.SolverStyle3D(
        model,
        config=newton.solvers.SolverStyle3D.Config(iterations=iters),
    )

    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    dt = 1.0 / float(fps * sub)
    total = (n_frames - 1) * sub
    frames = [rest.copy()]
    prev_centers = [_interpolate_center(sp["centers"], 0.0) for _, sp in proxy_bodies]

    for k in range(1, total + 1):
        t = k / float(total)
        if proxy_bodies:
            bq = state_0.body_q.numpy()
            bqd = state_0.body_qd.numpy()
            for idx, (bid, sp) in enumerate(proxy_bodies):
                c = _interpolate_center(sp["centers"], t)
                vel = (c - prev_centers[idx]) / dt
                prev_centers[idx] = c
                bq[bid, :3] = c
                bq[bid, 3:] = [0.0, 0.0, 0.0, 1.0]
                bqd[bid, :3] = vel
                bqd[bid, 3:] = [0.0, 0.0, 0.0]
            state_0.body_q = wp.array(bq, dtype=wp.transform, device="cpu")
            state_0.body_qd = wp.array(bqd, dtype=wp.spatial_vector, device="cpu")

        if damping > 0.0 or memory > 0.0:
            q_np = state_0.particle_q.numpy()
            qd_np = state_0.particle_qd.numpy()
            if damping > 0.0:
                qd_np[free] *= (1.0 - damping)
            if memory > 0.0:
                q_np[free] += (rest[free] - q_np[free]) * memory
            state_0.particle_q = wp.array(q_np, dtype=wp.vec3, device="cpu")
            state_0.particle_qd = wp.array(qd_np, dtype=wp.vec3, device="cpu")

        collision_pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, dt)
        state_0, state_1 = state_1, state_0

        # Exact pin enforcement + face-clearance safety projection against moving spheres.
        q_cur = state_0.particle_q.numpy().astype(float)
        if not np.isfinite(q_cur).all():
            raise RuntimeError("Newton cloth solver produced non-finite vertex positions")
        q_cur[pins] = rest[pins]
        if proxies:
            pushed = False
            for sp in proxies:
                c = _interpolate_center(sp["centers"], t)
                r_eff = math.sqrt(float(sp["radius"]) ** 2 + face_pad ** 2)
                d = q_cur - c
                dist = np.linalg.norm(d, axis=1)
                hit = free & (dist < r_eff)
                if hit.any():
                    pushed = True
                    d_hit = d[hit]
                    len_hit = dist[hit]
                    zero = len_hit == 0
                    d_hit[zero] = [0.0, 0.0, 1.0]
                    len_hit[zero] = 1.0
                    q_cur[hit] = c + r_eff * d_hit / len_hit[:, None]
            if pushed:
                state_0.particle_q = wp.array(q_cur.astype(np.float32), dtype=wp.vec3, device="cpu")

        if k % sub == 0:
            frames.append(q_cur.copy())

    frames_arr = np.stack(frames)
    span = np.linalg.norm(frames_arr[:, edges[:, 1]] - frames_arr[:, edges[:, 0]], axis=2)
    return {
        "frames": frames_arr.tolist(),
        "stretch": float((span / lengths).max() - 1.0),
        "loop_jump": float(np.linalg.norm(frames_arr[-1] - rest, axis=1).max()),
    }


def main():
    in_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    result = solve(payload)
    out_path.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()

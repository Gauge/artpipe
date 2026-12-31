"""Execute secmotion: bake 2D two-bone IK, foot locks, spring chains and settling into reusable clips."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCHEMA = "artpipe.secmotion.v1"


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _sample_channel(keys: list[dict], frame: float, n: int, channel: str, default: float, loop: bool, ease: str) -> float:
    pts = sorted(((float(k["frame"]), float(k[channel])) for k in keys if channel in k), key=lambda p: p[0])
    if not pts:
        return float(default)
    if len(pts) == 1:
        return pts[0][1]
    if loop:
        pts = [(pts[-1][0] - n, pts[-1][1]), *pts, (pts[0][0] + n, pts[0][1])]
    if frame <= pts[0][0]:
        return pts[0][1]
    for (a, av), (b, bv) in zip(pts, pts[1:]):
        if frame == b:
            return bv
        if frame < b:
            if ease == "hold":
                return av
            f = (frame - a) / max(1e-9, b - a)
            if ease == "smooth":
                f = f * f * (3.0 - 2.0 * f)
            return av + (bv - av) * f
    return pts[-1][1]


def _second_order_filter(series: list[float], fps: float, freq: float, zeta: float, response: float, loop: bool, warmup: int, substeps: int) -> list[float]:
    """Second-order damped harmonic overshoot/settling dynamics."""
    n = len(series)
    dt = 1.0 / (fps * substeps)
    w = 2.0 * math.pi * freq
    k1 = zeta / (math.pi * freq)
    k2 = 1.0 / (w * w)
    k3 = response * zeta / (2.0 * math.pi * freq)
    # Clamp k2 for guaranteed semi-implicit stability.
    k2_stable = max(k2, dt * dt / 2.0 + dt * k1 / 2.0, dt * k1)

    y = series[0]
    yd = 0.0
    prev_x = series[0]
    total_cycles = (warmup + 1) if loop else 1
    out = [0.0] * n
    for cycle in range(total_cycles):
        for i in range(n):
            x_a = series[i]
            x_b = series[(i + 1) % n] if loop else series[min(n - 1, i + 1)]
            if cycle == total_cycles - 1:
                out[i] = y
            for s in range(substeps):
                frac = (s + 1) / substeps
                x = x_a + (x_b - x_a) * frac
                xd = (x - prev_x) / dt
                prev_x = x
                y = y + dt * yd
                yd = yd + dt * (x + k3 * xd - y - k1 * yd) / k2_stable
    return out


def _fk_frame(bones: list[dict], local_pose: dict[str, dict]) -> dict[str, dict]:
    by_name = {b["name"]: b for b in bones}
    world = {}

    def solve(name: str, stack=()):
        if name in world:
            return world[name]
        if name in stack:
            raise ValueError(f"cycle in bone hierarchy at {name}")
        b = by_name[name]
        loc = local_pose[name]
        parent = b.get("parent")
        if parent:
            pw = solve(parent, (*stack, name))
            pa = pw["world_angle_rad"]
            ca, sa = math.cos(pa), math.sin(pa)
            lx = b.get("at", [0.0, 0.0])[0] + loc["x"]
            ly = b.get("at", [0.0, 0.0])[1] + loc["y"]
            wx = pw["x"] + ca * lx - sa * ly
            wy = pw["y"] + sa * lx + ca * ly
            wa = pa + math.radians(loc["angle"])
        else:
            wx = b.get("at", [0.0, 0.0])[0] + loc["x"]
            wy = b.get("at", [0.0, 0.0])[1] + loc["y"]
            wa = math.radians(loc["angle"])
        length = float(b.get("length", 20.0))
        tx = wx + math.cos(wa) * length
        ty = wy + math.sin(wa) * length
        world[name] = {
            "x": wx, "y": wy,
            "tip_x": tx, "tip_y": ty,
            "world_angle_rad": wa,
            "world_angle_deg": math.degrees(wa),
            "length": length,
        }
        return world[name]

    for b in bones:
        solve(b["name"])
    return world


def _solve_two_bone_ik(rx: float, ry: float, l1: float, l2: float, tx: float, ty: float, bend: int, softness: float) -> tuple[float, float]:
    """Return world angles (theta1_rad, theta2_local_rad) for an analytic 2D two-bone chain."""
    dx, dy = tx - rx, ty - ry
    dist = math.hypot(dx, dy)
    base_angle = math.atan2(dy, dx)
    min_r = abs(l1 - l2) + 1e-4
    max_r = (l1 + l2) * (1.0 - max(1e-4, min(0.2, softness * 0.1)))
    d = max(min_r, min(max_r, dist))
    cos_a = max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / max(1e-9, 2.0 * l1 * d)))
    cos_b = max(-1.0, min(1.0, (l1 * l1 + l2 * l2 - d * d) / max(1e-9, 2.0 * l1 * l2)))
    a = math.acos(cos_a)
    b = math.acos(cos_b)
    theta1_world = base_angle - bend * a
    theta2_local = bend * (math.pi - b)
    return theta1_world, theta2_local


def _lock_mask(n: int, ranges: list[list[int]], loop: bool) -> list[bool]:
    locked = [False] * n
    for a, b in ranges:
        if loop and b < a:
            for i in range(a, n):
                locked[i] = True
            for i in range(0, min(b + 1, n)):
                locked[i] = True
        else:
            for i in range(max(0, a), min(n, b + 1)):
                locked[i] = True
    return locked


def _apply_foot_locks(
    targets: list[tuple[float, float]],
    locks: list[dict],
    n: int,
    loop: bool,
) -> tuple[list[tuple[float, float]], list[bool]]:
    out = list(targets)
    locked_any = [False] * n
    for fl in locks:
        gy = float(fl["ground_y"])
        blend = int(fl.get("blend_frames", 2))
        pin_x_opt = fl.get("pin_x")
        for r in fl["lock_frames"]:
            a, b = r[0] % n if loop else min(n - 1, r[0]), r[1] % n if loop else min(n - 1, r[1])
            indices = []
            if loop and b < a:
                indices = list(range(a, n)) + list(range(0, b + 1))
            else:
                indices = list(range(a, b + 1))
            if not indices:
                continue
            pin_x = float(pin_x_opt) if pin_x_opt is not None else out[indices[0]][0]
            for idx in indices:
                out[idx] = (pin_x, gy)
                locked_any[idx] = True
            # Smoothly blend unlocked neighbors approaching/leaving the lock.
            if blend > 0:
                first_i, last_i = indices[0], indices[-1]
                for step_k in range(1, blend + 1):
                    w = 0.5 * (1.0 + math.cos(math.pi * step_k / (blend + 1)))
                    pre = (first_i - step_k) % n if loop else first_i - step_k
                    if 0 <= pre < n and not locked_any[pre]:
                        ox, oy = out[pre]
                        out[pre] = (ox + (pin_x - ox) * w, oy + (gy - oy) * w)
                    post = (last_i + step_k) % n if loop else last_i + step_k
                    if 0 <= post < n and not locked_any[post]:
                        ox, oy = out[post]
                        out[post] = (ox + (pin_x - ox) * w, oy + (gy - oy) * w)
    return out, locked_any


def _simulate_spring_chain(
    spec: dict,
    world_frames: list[dict[str, dict]],
    fps: float,
    loop: bool,
    warmup: int,
    substeps: int,
) -> list[list[dict]]:
    """Simulate a hierarchical 2D damped angular spring chain attached to a parent bone."""
    n = len(world_frames)
    links = int(spec["links"])
    link_len = float(spec["link_length"])
    parent = spec["parent"]
    ax, ay = spec.get("attach", [0.0, 0.0])
    rest_deg = float(spec.get("rest_angle", 90.0))
    stiffness = float(spec.get("stiffness", 160.0))
    damping = float(spec.get("damping", 12.0))
    gravity = float(spec.get("gravity", 220.0))
    wx_wind, wy_wind = spec.get("wind", [0.0, 0.0])
    inertia = float(spec.get("inertia", 1.0))
    max_ang = math.radians(float(spec.get("max_angle_deg", 85.0)))

    # Precompute parent attachment world trajectory (x, y, parent_angle).
    anchors = []
    for wf in world_frames:
        pw = wf[parent]
        pa = pw["world_angle_rad"]
        ca, sa = math.cos(pa), math.sin(pa)
        anchors.append((pw["x"] + ca * ax - sa * ay, pw["y"] + sa * ax + ca * ay, pa))

    dt = 1.0 / (fps * substeps)
    rest_rad = math.radians(rest_deg)
    thetas = [anchors[0][2] + rest_rad] * links
    omegas = [0.0] * links
    prev_pos, prev_vel = anchors[0][:2], (0.0, 0.0)

    total_cycles = (warmup + 1) if loop else 1
    recorded = [None] * n

    for cycle in range(total_cycles):
        for i in range(n):
            a0 = anchors[i]
            a1 = anchors[(i + 1) % n] if loop else anchors[min(n - 1, i + 1)]
            if cycle == total_cycles - 1:
                cx, cy = a0[0], a0[1]
                chain_pose = []
                for k in range(links):
                    tx = cx + math.cos(thetas[k]) * link_len
                    ty = cy + math.sin(thetas[k]) * link_len
                    parent_a = a0[2] if k == 0 else thetas[k - 1]
                    chain_pose.append({
                        "name": f"{spec['name']}_{k:02d}",
                        "x": round(cx, 4),
                        "y": round(cy, 4),
                        "tip_x": round(tx, 4),
                        "tip_y": round(ty, 4),
                        "world_angle_deg": round(math.degrees(thetas[k]), 4),
                        "local_angle_deg": round(math.degrees(_wrap_rad(thetas[k] - parent_a)), 4),
                    })
                    cx, cy = tx, ty
                recorded[i] = chain_pose

            for s in range(substeps):
                frac = (s + 1) / substeps
                px = a0[0] + (a1[0] - a0[0]) * frac
                py = a0[1] + (a1[1] - a0[1]) * frac
                pa = a0[2] + _wrap_rad(a1[2] - a0[2]) * frac
                # In the frame of the attachment every link feels the same inertia. Handing each link the acceleration of
                # the one before it instead makes the shake grow along the chain, and its end never comes to rest.
                vx, vy = (px - prev_pos[0]) / dt, (py - prev_pos[1]) / dt
                acc_x, acc_y = (vx - prev_vel[0]) / dt, (vy - prev_vel[1]) / dt
                prev_pos, prev_vel = (px, py), (vx, vy)
                for k in range(links):
                    # Tangential unit vector (-sin(theta), cos(theta)) for angular torque.
                    th = thetas[k]
                    tx_u, ty_u = -math.sin(th), math.cos(th)
                    fx = wx_wind - inertia * acc_x
                    fy = gravity + wy_wind - inertia * acc_y
                    # Cap extreme accelerations to stay well-behaved on abrupt jumps.
                    ext_torque = max(-400.0, min(400.0, (fx * tx_u + fy * ty_u) / max(4.0, link_len)))
                    ref_angle = (pa + rest_rad) if k == 0 else thetas[k - 1]
                    diff = _wrap_rad(ref_angle - th)
                    alpha = stiffness * diff - damping * omegas[k] + ext_torque
                    omegas[k] = max(-40.0, min(40.0, omegas[k] + alpha * dt))
                    thetas[k] = thetas[k] + omegas[k] * dt
                    rel = _wrap_rad(thetas[k] - ref_angle)
                    if rel > max_ang:
                        thetas[k] = ref_angle + max_ang
                        if omegas[k] > 0:
                            omegas[k] *= -0.15
                    elif rel < -max_ang:
                        thetas[k] = ref_angle - max_ang
                        if omegas[k] < 0:
                            omegas[k] *= -0.15
    return recorded


def _draw_frame(
    size: tuple[int, int],
    world: dict[str, dict],
    springs_frame: dict[str, list[dict]],
    ik_frame: dict[str, dict],
    ground_ys: list[float],
) -> Image.Image:
    w, h = size
    im = Image.new("RGBA", (w, h), (22, 26, 34, 255))
    draw = ImageDraw.Draw(im)
    # Draw subtle grid & ground lines.
    for gx in range(0, w, 32):
        draw.line((gx, 0, gx, h), fill=(32, 38, 48, 255), width=1)
    for gy in range(0, h, 32):
        draw.line((0, gy, w, gy), fill=(32, 38, 48, 255), width=1)
    for gy in sorted(set(ground_ys)):
        draw.line((0, int(round(gy)), w, int(round(gy))), fill=(84, 156, 108, 255), width=2)

    # Draw spring chains first (amber/cyan).
    for _, chain in springs_frame.items():
        for idx, lk in enumerate(chain):
            col = (245, 178 - min(80, idx * 18), 66, 255)
            draw.line((lk["x"], lk["y"], lk["tip_x"], lk["tip_y"]), fill=col, width=3)
            r = 2
            draw.ellipse((lk["tip_x"] - r, lk["tip_y"] - r, lk["tip_x"] + r, lk["tip_y"] + r), fill=(255, 224, 140, 255))

    # Draw skeleton bones.
    for bname, bw in world.items():
        draw.line((bw["x"], bw["y"], bw["tip_x"], bw["tip_y"]), fill=(110, 200, 245, 255), width=4)
        draw.ellipse((bw["x"] - 4, bw["y"] - 4, bw["x"] + 4, bw["y"] + 4), fill=(235, 242, 250, 255))
        draw.ellipse((bw["tip_x"] - 3, bw["tip_y"] - 3, bw["tip_x"] + 3, bw["tip_y"] + 3), fill=(160, 220, 255, 255))

    # Draw IK targets and foot lock indicators.
    for _, ik in ik_frame.items():
        tx, ty = ik["target"]
        col = (80, 235, 130, 255) if ik["locked"] else (245, 95, 115, 255)
        draw.line((tx - 5, ty, tx + 5, ty), fill=col, width=2)
        draw.line((tx, ty - 5, tx, ty + 5), fill=col, width=2)
        if ik["locked"]:
            draw.rectangle((tx - 6, ty - 6, tx + 6, ty + 6), outline=col, width=1)
    return im


def run(step, dest, resolve, render):
    dest = Path(dest)
    cfg = {}
    if "input" in step:
        cfg = json.loads(Path(resolve(step["input"])).read_text(encoding="utf-8-sig"))
    # Merge inline overrides over optional input rig file.
    for key in ("name", "count", "fps", "loop", "warmup_cycles", "substeps", "canvas_size",
                "bones", "ik_chains", "foot_locks", "springs", "settling"):
        if key in step and step[key] is not None:
            cfg[key] = step[key]

    bones = cfg.get("bones") or []
    if not bones:
        raise ValueError("secmotion requires a nonempty bones list")
    ik_chains = cfg.get("ik_chains") or []
    foot_locks = cfg.get("foot_locks") or []
    springs = cfg.get("springs") or []
    settling = cfg.get("settling") or []

    n = int(cfg.get("count", 24))
    fps = float(cfg.get("fps", 24.0))
    loop = bool(cfg.get("loop", True))
    warmup = int(cfg.get("warmup_cycles", 3))
    substeps = int(cfg.get("substeps", 4))
    canvas_size = tuple(int(v) for v in cfg.get("canvas_size", [256, 256]))

    # 1. Evaluate base FK keyframes for all bones across all frames.
    local_poses = []
    for i in range(n):
        frame_pose = {}
        for b in bones:
            keys = b.get("keys") or []
            ease = b.get("ease", "smooth")
            frame_pose[b["name"]] = {
                "x": _sample_channel(keys, i, n, "x", 0.0, loop, ease),
                "y": _sample_channel(keys, i, n, "y", 0.0, loop, ease),
                "angle": _sample_channel(keys, i, n, "angle", float(b.get("angle", 0.0)), loop, ease),
            }
        local_poses.append(frame_pose)

    # 2. Apply second-order settling filters to specified bone channels.
    max_overshoot = 0.0
    for st in settling:
        bname = st["bone"]
        ch = st.get("channel", "angle")
        raw = [local_poses[i][bname][ch] for i in range(n)]
        filtered = _second_order_filter(
            raw, fps,
            float(st.get("frequency", 3.0)),
            float(st.get("damping_ratio", 0.45)),
            float(st.get("response", 1.0)),
            loop, warmup, substeps,
        )
        raw_lo, raw_hi = min(raw), max(raw)
        for i in range(n):
            val = filtered[i]
            if val > raw_hi:
                max_overshoot = max(max_overshoot, val - raw_hi)
            elif val < raw_lo:
                max_overshoot = max(max_overshoot, raw_lo - val)
            local_poses[i][bname][ch] = val

    # 3. Precompute IK targets + foot lock pinning per IK chain.
    by_name = {b["name"]: b for b in bones}
    locks_by_chain = {}
    for fl in foot_locks:
        locks_by_chain.setdefault(fl["chain"], []).append(fl)

    ik_targets = {}
    ik_locked = {}
    for ch in ik_chains:
        tkeys = ch["target_keys"]
        ease = ch.get("ease", "smooth")
        raw_t = [
            (
                _sample_channel(tkeys, i, n, "x", 0.0, loop, ease),
                _sample_channel(tkeys, i, n, "y", 0.0, loop, ease),
            )
            for i in range(n)
        ]
        pinned_t, locked_flags = _apply_foot_locks(raw_t, locks_by_chain.get(ch["name"], []), n, loop)
        ik_targets[ch["name"]] = pinned_t
        ik_locked[ch["name"]] = locked_flags

    # 4. Solve two-bone IK and compute final world bone poses per frame.
    world_frames = []
    ik_records = []
    max_ik_err = 0.0
    for i in range(n):
        loc = local_poses[i]
        wf = _fk_frame(bones, loc)
        frame_ik = {}
        for ch in ik_chains:
            cname = ch["name"]
            u_name, l_name = ch["upper"], ch["lower"]
            u_bone, l_bone = by_name[u_name], by_name[l_name]
            tx, ty = ik_targets[cname][i]
            root_w = wf[u_name]
            parent_a = wf[u_bone["parent"]]["world_angle_rad"] if u_bone.get("parent") else 0.0
            th1_w, th2_l = _solve_two_bone_ik(
                root_w["x"], root_w["y"],
                float(u_bone.get("length", 20.0)), float(l_bone.get("length", 20.0)),
                tx, ty,
                int(ch.get("bend", 1)), float(ch.get("softness", 0.02)),
            )
            th1_l = _wrap_rad(th1_w - parent_a)
            weight = float(ch.get("weight", 1.0))
            fk1 = math.radians(loc[u_name]["angle"])
            fk2 = math.radians(loc[l_name]["angle"])
            loc[u_name]["angle"] = math.degrees(fk1 + _wrap_rad(th1_l - fk1) * weight)
            loc[l_name]["angle"] = math.degrees(fk2 + _wrap_rad(th2_l - fk2) * weight)
            wf = _fk_frame(bones, loc)
            eff = wf[l_name]
            err = math.hypot(eff["tip_x"] - tx, eff["tip_y"] - ty)
            max_ik_err = max(max_ik_err, err)
            frame_ik[cname] = {
                "target": [round(tx, 4), round(ty, 4)],
                "effector": [round(eff["tip_x"], 4), round(eff["tip_y"], 4)],
                "error_px": round(err, 4),
                "locked": bool(ik_locked[cname][i]),
            }
        world_frames.append(wf)
        ik_records.append(frame_ik)

    # Measure foot skate: max effector movement between consecutive locked frames.
    max_skate = 0.0
    for ch in ik_chains:
        cname = ch["name"]
        for i in range(n):
            nxt = (i + 1) % n if loop else i + 1
            if nxt >= n:
                continue
            if ik_records[i][cname]["locked"] and ik_records[nxt][cname]["locked"]:
                # Only compare adjacent frames within the same lock interval.
                if nxt == i + 1 or (loop and i == n - 1 and nxt == 0):
                    e0 = ik_records[i][cname]["effector"]
                    e1 = ik_records[nxt][cname]["effector"]
                    max_skate = max(max_skate, math.hypot(e1[0] - e0[0], e1[1] - e0[1]))

    # 5. Simulate damped spring chains.
    spring_trajs = {
        sp["name"]: _simulate_spring_chain(sp, world_frames, fps, loop, warmup, substeps)
        for sp in springs
    }

    # Measure loop seam discontinuity (frame 0 vs extrapolated frame n when loop=True).
    max_seam = 0.0
    if loop and n >= 3:
        for b in bones:
            bn = b["name"]
            p_prev = world_frames[-1][bn]
            p_prev2 = world_frames[-2][bn]
            p_zero = world_frames[0][bn]
            # Compare wrap step against typical interior step to flag pops.
            wrap_step = math.hypot(p_zero["tip_x"] - p_prev["tip_x"], p_zero["tip_y"] - p_prev["tip_y"])
            prev_step = math.hypot(p_prev["tip_x"] - p_prev2["tip_x"], p_prev["tip_y"] - p_prev2["tip_y"])
            max_seam = max(max_seam, abs(wrap_step - prev_step))
        for sp_name, traj in spring_trajs.items():
            for k in range(len(traj[0])):
                p0, p1, p2 = traj[0][k], traj[-1][k], traj[-2][k]
                wrap_step = math.hypot(p0["tip_x"] - p1["tip_x"], p0["tip_y"] - p1["tip_y"])
                prev_step = math.hypot(p1["tip_x"] - p2["tip_x"], p1["tip_y"] - p2["tip_y"])
                max_seam = max(max_seam, abs(wrap_step - prev_step))

    # 6. Build reusable Artpipe `animate`-compatible parts keyframe definitions.
    animate_parts = []
    for b in bones:
        bn = b["name"]
        part = {
            "name": bn,
            "at": list(b.get("at", [0.0, 0.0])),
            "ease": "linear",
            "keys": [
                {
                    "frame": i,
                    "x": round(local_poses[i][bn]["x"], 4),
                    "y": round(local_poses[i][bn]["y"], 4),
                    "angle": round(local_poses[i][bn]["angle"], 4),
                }
                for i in range(n)
            ],
        }
        if b.get("parent"):
            part["parent"] = b["parent"]
        animate_parts.append(part)
    for sp in springs:
        sp_name = sp["name"]
        traj = spring_trajs[sp_name]
        for k in range(int(sp["links"])):
            animate_parts.append({
                "name": f"{sp_name}_{k:02d}",
                "parent": sp["parent"] if k == 0 else f"{sp_name}_{k - 1:02d}",
                "at": list(sp.get("attach", [0.0, 0.0])) if k == 0 else [float(sp["link_length"]), 0.0],
                "ease": "linear",
                "keys": [{"frame": i, "angle": traj[i][k]["local_angle_deg"]} for i in range(n)],
            })

    # 7. Render animated WebP and diagnostic contact strip preview.png.
    ground_ys = [float(fl["ground_y"]) for fl in foot_locks]
    rendered_frames = [
        _draw_frame(
            canvas_size,
            world_frames[i],
            {sn: traj[i] for sn, traj in spring_trajs.items()},
            ik_records[i],
            ground_ys,
        )
        for i in range(n)
    ]
    durations = [round((i + 1) * 1000.0 / fps) - round(i * 1000.0 / fps) for i in range(n)]
    rendered_frames[0].save(
        dest / "preview.webp",
        save_all=True,
        append_images=rendered_frames[1:],
        duration=durations,
        loop=0 if loop else 1,
        lossless=True,
        method=2,
    )
    sample_count = min(n, 8)
    sample_ids = sorted({round(k * (n - 1) / max(1, sample_count - 1)) for k in range(sample_count)})
    cols = min(len(sample_ids), 4)
    rows = math.ceil(len(sample_ids) / cols)
    sw, sh = canvas_size
    strip = Image.new("RGBA", (cols * sw, rows * sh), (16, 18, 24, 255))
    for idx, fi in enumerate(sample_ids):
        strip.paste(rendered_frames[fi], ((idx % cols) * sw, (idx // cols) * sh))
    strip.save(dest / "preview.png")

    clip_frames = []
    for i in range(n):
        clip_frames.append({
            "frame": i,
            "duration_ms": durations[i],
            "bones": {
                bn: {
                    "x": round(bw["x"], 4),
                    "y": round(bw["y"], 4),
                    "tip_x": round(bw["tip_x"], 4),
                    "tip_y": round(bw["tip_y"], 4),
                    "world_angle_deg": round(bw["world_angle_deg"], 4),
                    "local_angle_deg": round(local_poses[i][bn]["angle"], 4),
                }
                for bn, bw in world_frames[i].items()
            },
            "ik": ik_records[i],
            "springs": {sn: traj[i] for sn, traj in spring_trajs.items()},
        })

    record = {
        "schema": SCHEMA,
        "name": str(cfg.get("name", "clip")),
        "count": n,
        "fps": fps,
        "loop": loop,
        "duration_ms": sum(durations),
        "canvas_size": list(canvas_size),
        "metrics": {
            "max_ik_error_px": round(max_ik_err, 4),
            "max_foot_skate_px": round(max_skate, 4),
            "max_loop_seam_px": round(max_seam, 4),
            "max_settling_overshoot": round(max_overshoot, 4),
            "spring_link_count": sum(int(s["links"]) for s in springs),
        },
        "frames": clip_frames,
        "animate_parts": animate_parts,
    }
    out = dest / "clip.json"
    _write_json(out, record)
    return out


def measure(step, path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    finite = True
    try:
        json.dumps(doc, allow_nan=False)
    except ValueError:
        finite = False
    metrics = doc.get("metrics", {})
    out = {"finite_poses": finite and len(doc.get("frames", [])) > 0}
    if "max_foot_skate_px" in step:
        out["foot_skate"] = float(metrics.get("max_foot_skate_px", float("inf")))
    if "max_loop_seam_px" in step:
        out["loop_seam"] = float(metrics.get("max_loop_seam_px", float("inf")))
    return out

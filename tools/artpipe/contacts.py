"""Offline two-link contact fitting on baked glTF samples (+Y up, metres)."""
import glb_animation
import glbcheck
import shapes


STRAIGHT = .2       # a knee this share of the thigh off the line from hip to ankle is bent on purpose


def validate(step):
    windows = step.get("contacts", [])
    shapes.check(windows, shapes.CONTACTS, "contacts")
    spans = {}
    for w in windows:
        first, last, blend = w["start"], w["end"], w.get("blend", 0)
        if not 0 <= first <= last or blend < 0:
            raise ValueError("Expected inclusive contact frames 0 <= start <= end and blend >= 0")
        spans.setdefault(w["joint"], []).append((first - blend, last + blend))
    for ranges in spans.values():
        ranges.sort()
        if any(b >= c for (_, b), (c, _) in zip(ranges, ranges[1:])):
            raise ValueError("Overlapping contacts or blend frames for the same joint")


def samples(doc, data, action, times, order):
    """Read baked TRS including channels Blender reduced to a few keys."""
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp

    def read(i):
        return glbcheck._read_accessor_array(i, doc["accessors"], doc["bufferViews"], [data])

    local = {}
    errors = []
    for i in order:
        matrix = glbcheck._node_local_matrix(doc["nodes"][i], i, errors)
        if errors:
            raise ValueError(errors[0])
        local[i] = np.tile(matrix, (len(times), 1, 1))
    values = {}
    for channel in action["channels"]:
        target = channel["target"]
        i, path = target["node"], target["path"]
        if i not in local or path == "weights":
            continue
        track = action["samplers"][channel["sampler"]]
        mode = track.get("interpolation", "LINEAR")
        if mode not in ("LINEAR", "STEP"):
            raise ValueError("Contacts require linear baked TRS")
        t, keys = read(track["input"]), read(track["output"])
        if mode == "STEP":
            result = keys[np.maximum(0, np.searchsorted(t, times.astype(t.dtype), side="right") - 1)]
        elif len(t) == 1:
            result = np.tile(keys, (len(times), 1))
        elif path == "rotation":
            result = Slerp(t, Rotation.from_quat(keys))(times.clip(t[0], t[-1])).as_quat()
        else:
            result = np.column_stack([np.interp(times, t, axis) for axis in keys.T])
        values[i, path] = result
    for i, m in local.items():
        basis = m[:, :3, :3]
        scale = np.linalg.norm(basis, axis=1)
        if np.any(scale <= 0) or np.any(np.linalg.det(basis) <= 0):
            raise ValueError("Contacts require positive joint scales")
        basis /= scale[:, None, :]
        if (i, "rotation") in values:
            basis[:] = Rotation.from_quat(values[i, "rotation"]).as_matrix()
        scale = values.get((i, "scale"), scale)
        if (np.any(scale <= 0) or not np.allclose(scale, scale[:, :1], rtol=1e-4)    # an exported rig is out by some 1e-5
                or not np.allclose(basis.transpose(0, 2, 1) @ basis, np.eye(3), atol=1e-4)):
            raise ValueError("Apply non-uniform scales or shear before fitting contacts")
        basis *= scale[:, None, :]
        if (i, "translation") in values:
            m[:, :3, 3] = values[i, "translation"]
    return local


def toes(doc, names, parent, root, end):
    """Where the toes point, in the frame of a foot whose leg hangs from the root, or None."""
    import numpy as np

    if parent.get(parent.get(parent.get(end))) != root:
        return None
    ways = [np.array(doc["nodes"][i].get("translation", (0, 0, 0)), float)
            for i in doc["nodes"][end].get("children", []) if i in names]
    longest = max(ways, key=np.linalg.norm, default=None)
    return longest if longest is not None and np.linalg.norm(longest) > 1e-6 else None


def fit(local, parent, order, root, constraints, travel, ahead=None):
    """`ahead` maps a joint to the direction, in its own frame, in which an almost straight limb bends further."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from glb_animation import swing

    def world_space():
        world = {}
        for i in order:
            world[i] = world[parent[i]] @ local[i] if i in parent else local[i].copy()
        return world

    def rotation(matrix):
        basis = matrix[:3, :3]
        return basis / np.linalg.norm(basis[:, 0])

    def direction(v, fallback):
        length = np.linalg.norm(v)
        return v / length if length > 1e-9 else fallback

    def metrics(world, chain, window, target):
        a, b = window["start"], window["end"]
        path = world[chain[-1]][a:b+1, :3, 3]
        # Include both transitions, even for single-sample holds.
        margin = window.get("blend", 0) + 2
        peak = angle = 0.
        for i in chain:
            m = world[i][max(0, a-margin):b+margin+1]
            peak = max(peak, np.linalg.norm(np.diff(m[:, :3, 3], n=2, axis=0), axis=1).max(initial=0))
            r = Rotation.from_matrix(m[:, :3, :3] / np.linalg.norm(m[:, :3, 0], axis=1)[:, None, None])
            if len(m) > 1:
                angle = max(angle, np.degrees((r[1:] * r[:-1].inv()).magnitude()).max())
        return dict(max_error_m=float(np.linalg.norm(path-target, axis=1).max()),
                    max_slip_m=float(np.linalg.norm(np.diff(path[:, [0, 2]], axis=0), axis=1).max(initial=0)),
                    peak_second_difference_m=float(peak), peak_rotation_step_deg=float(angle))

    original = world_space()
    count = len(local[root])
    active = [[] for _ in range(count)]
    reports = []
    for chain, w in constraints:
        first, last, fade = w["start"], w["end"], w.get("blend", 0)
        if last >= count:
            raise ValueError(f"Contact end exceeds last sample {count - 1}")
        end = original[chain[-1]][first]
        target = np.array(w.get("target", end[:3, 3]), dtype=float)
        reports.append(dict(w, target=target.tolist(), before=metrics(original, chain, w, target)))
        pole = None
        for t in range(max(0, first-fade), min(count, last+fade+1)):
            u_time = 1 - max(first-t, t-last, 0) / (fade+1)
            strength = u_time**2 * (3 - 2*u_time)
            a, b, c = [original[i][t, :3, 3] for i in chain]
            u, v = np.linalg.norm(b-a), np.linalg.norm(c-b)
            if min(u, v) < 1e-7:
                raise ValueError("Contacts need two nonzero parent segments")
            goal = c + strength * (target-c)
            # Keep a consistent bend plane near full extension.
            axis = direction(c-a, (b-a)/u)
            radial = b-a - axis * ((b-a) @ axis)
            toward = original[chain[-1]][t, :3, :3] @ ahead[chain[-1]] if (ahead or {}).get(chain[-1]) is not None else None
            if pole is None or np.linalg.norm(radial) > .01 * u:
                pole = direction(radial, np.eye(3)[np.argmin(abs(axis))])
            active[t].append((chain, goal, u, v, pole, strength, rotation(end), np.linalg.norm(radial), toward))

    offsets = np.zeros((count, 3))
    for t, holds in enumerate(active):
        if not holds:
            continue
        # Project the common root into the reach shells of all active limbs.
        # Average simultaneous corrections so conflicting windows share residuals.
        offset = offsets[t]
        for _ in range(32):
            delta = np.zeros(3)
            for (i, _, _), goal, u, v, *_ in holds:
                vector = goal - original[i][t, :3, 3] - offset
                if travel:
                    d = np.linalg.norm(vector)
                    delta += direction(vector, np.array([0., 1., 0.])) * (d - np.clip(d, abs(u-v), u+v))
                else:
                    # Intersect the reach shell with the vertical line through
                    # the chain base. A radial projection stalls near tangency.
                    horizontal2 = vector[0]**2 + vector[2]**2
                    low = np.sqrt(max(0., (u-v)**2 - horizontal2))
                    high = np.sqrt(max(0., (u+v)**2 - horizontal2))
                    y = vector[1]
                    delta[1] += y - np.copysign(np.clip(abs(y), low, high), y)
            if np.linalg.norm(delta) < 1e-8:
                break
            offset += delta / len(holds)
        parent_basis = original[parent[root]][t, :3, :3] if root in parent else np.eye(3)
        local[root][t, :3, 3] += np.linalg.solve(parent_basis, offset)
        for chain, goal, u, v, pole, strength, orientation, bent, toward in holds:
            i, j, k = chain
            a, b, c = [original[n][t, :3, 3] + offset for n in chain]
            axis = direction(goal-a, (b-a)/u)
            d = np.clip(np.linalg.norm(goal-a), max(1e-9, abs(u-v)), u+v)
            x = (d*d + u*u - v*v) / (2*d)
            normal = direction(pole - axis * (pole @ axis), None)
            if normal is None:
                normal = direction(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]), None)
            reach = np.sqrt(max(0., u*u-x*x))
            if toward is not None and bent < min(reach, STRAIGHT * u):
                # A knee a little to the side of a straight leg says nothing about the way it bends: go on ahead.
                side = direction(toward - axis * (toward @ axis), normal)
                normal = direction(bent * normal + (reach - bent) * (1 - bent / (STRAIGHT * u)) * side, side)
            mid = a + x*axis + reach * normal
            start, middle, tip = [rotation(original[n][t]) for n in chain]
            lock = Rotation.from_matrix(orientation @ tip.T).as_rotvec() * strength
            desired = [swing(b-a, mid-a) @ start, swing(c-b, a+d*axis-mid) @ middle,
                       Rotation.from_rotvec(lock).as_matrix() @ tip]
            previous = rotation(original[parent[i]][t])
            for n, basis in zip(chain, desired):
                local[n][t, :3, :3] = previous.T @ basis * np.linalg.norm(local[n][t, :3, 0])
                previous = basis

    # At full reach a smooth target path can still snap the knee or
    # elbow. Smooth only the requested transition frames on the rotation
    # manifold. Keep every held pose and every unselected sample exact.
    for chain, w in constraints:
        fade = w.get("blend", 0)
        if not fade:
            continue
        frames = np.r_[max(1, w["start"]-fade):w["start"],
                       w["end"]+1:min(count-1, w["end"]+fade+1)]
        if len(frames):
            for i in chain:
                m = local[i][:, :3, :3]
                scale = np.linalg.norm(m[:, :, 0], axis=1)[:, None, None]
                for _ in range(2):
                    r = Rotation.from_matrix(m / scale)
                    current = r[frames]
                    left = (current.inv() * r[frames-1]).as_rotvec()
                    right = (current.inv() * r[frames+1]).as_rotvec()
                    step = Rotation.from_rotvec(.25 * (left + right))
                    m[frames] = (current * step).as_matrix() * scale[frames]
    final = world_space()
    for row, (chain, w) in zip(reports, constraints):
        row["after"] = metrics(final, chain, w, row["target"])
    report = dict(windows=reports, root_offsets_m=offsets.tolist(),
                  root_displacement_m=(final[root][-1, :3, 3]-final[root][0, :3, 3]).tolist())
    return report, final


def repair(path, step, name, root_name, count, roles=None):
    """Replace affected channels only. Retain other clips, meshes, skins and materials."""
    doc = glb_animation.skin(path)
    buffer = glb_animation.binary_buffer(path, doc)
    action, = [a for a in doc["animations"] if a.get("name") == name]
    result = fit_action(doc, buffer, action, step, root_name, count, roles)
    buffer.write(path, doc)
    return result


def fit_action(doc, buffer, action, step, root_name, count, roles=None):
    import numpy as np
    from scipy.spatial.transform import Rotation

    names = glb_animation.joints(doc)
    root = names.get(root_name)
    parent = {c: i for i, n in enumerate(doc["nodes"]) for c in n.get("children", [])}
    constraints, affected = [], set()
    if root is None:
        raise ValueError(f"Missing or ambiguous contact root {root_name}")
    order = []

    def visit(i):
        if i in order:
            return
        if i in parent:
            visit(parent[i])
        order.append(i)

    for w in step["contacts"]:
        end = names.get(w["joint"])
        mid = parent.get(end)
        start = parent.get(mid)
        chain = (start, mid, end)
        if None in chain or not set(chain) <= set(names.values()) or root in chain:
            raise ValueError(f"Expected a unique joint with two parents below the root: {w['joint']}")
        visit(end)
        p = start
        while p in parent and p != root:
            p = parent[p]
        if p != root:
            raise ValueError(f"Contact chain must descend from {root_name}")
        if any(set(chain) & set(other) and chain != other for other, _ in constraints):
            raise ValueError("Contact chains cannot share joints")
        constraints.append((chain, w))
        affected.update(chain)
    for i in (roles or {}).values():
        visit(i)
    times = np.arange(count) / step["fps"]
    local = samples(doc, buffer.data, action, times, order)
    ahead = {chain[-1]: toes(doc, set(names.values()), parent, root, chain[-1]) for chain, _ in constraints}
    report, final = fit(local, parent, order, root, constraints, step.get("root_motion", True), ahead=ahead)
    tracks = {(root, "translation"): local[root][:, :3, 3]}
    for i in sorted(affected):
        m = local[i][:, :3, :3]
        q = Rotation.from_matrix(m / np.linalg.norm(m[:, :, 0], axis=1)[:, None, None]).as_quat()
        signs = np.where((q[:-1]*q[1:]).sum(axis=1) < 0, -1, 1)
        q[1:] *= signs.cumprod()[:, None]
        tracks[i, "rotation"] = q
    remaining = [ch for ch in action["channels"]
                 if (ch["target"]["node"], ch["target"]["path"]) not in tracks]
    used = sorted({ch["sampler"] for ch in remaining})
    remap = {old: new for new, old in enumerate(used)}
    action["samplers"] = [action["samplers"][i] for i in used]
    action["channels"] = [dict(ch, sampler=remap[ch["sampler"]]) for ch in remaining]
    glb_animation.append_tracks(buffer, doc, action, step["fps"], tracks)
    positions = [{r: final[i][t, :3, 3] for r, i in roles.items()} for t in range(count)] if roles else None
    return report, positions

"""Transfer limb directions in world space without changing target bone lengths."""
import biped
import glbcheck
from glb_animation import joints, swing
from .plan import LIMBS, ROLES


def bind(doc, mapping):
    """Joint per role: the caller's mapping first, then equal names, then the shape of the skeleton."""
    names = joints(doc)
    roles = {r: names.get(mapping.get(r, r)) for r in ROLES}
    open_roles = {r for r, i in roles.items() if i is None and r not in mapping}
    if open_roles:
        guessed = biped.gltf_roles(doc, rest_matrices(doc))
        used = {i for i in roles.values() if i is not None}
        for role in sorted(open_roles):
            if guessed.get(role) not in used:
                roles[role] = guessed.get(role)
    missing = sorted(r for r, i in roles.items() if i is None)
    if missing:
        raise ValueError(f"Map missing or ambiguous rig joints: {missing}")
    return roles


def rest_matrices(doc):
    errors = []
    world = {}
    children = {c for node in doc["nodes"] for c in node.get("children", [])}
    stack = [(i, None) for i in range(len(doc["nodes"])) if i not in children]
    while stack:
        i, up = stack.pop()
        local = glbcheck._node_local_matrix(doc["nodes"][i], i, errors)
        if errors:
            raise ValueError(errors[0])
        world[i] = local if up is None else world[up] @ local
        stack.extend((c, i) for c in doc["nodes"][i].get("children", []))
    return world


def solve(doc, roles, poses, still=()):
    """Joint rotations per pose. Roles in `still` keep their rest pose."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    errors = []
    local = [glbcheck._node_local_matrix(n, i, errors) for i, n in enumerate(doc["nodes"])]
    if errors:
        raise ValueError(errors[0])
    parents = {child: i for i, node in enumerate(doc["nodes"]) for child in node.get("children", [])}
    order = []

    def visit(i, path):
        if i in path:
            raise ValueError("Cyclic skeleton")
        if i in order:
            return
        if i in parents:
            visit(parents[i], path | {i})
        order.append(i)

    for i in sorted(roles.values()):
        visit(i, set())

    def parent(i, world):
        return world[parents[i]] if i in parents else np.eye(4)

    rest = {}
    for i in order:
        rest[i] = parent(i, rest) @ local[i]
        basis = rest[i][:3, :3]
        if np.linalg.det(basis) <= 0 or not np.allclose(
                basis.T @ basis / (basis[:, 0] @ basis[:, 0]), np.eye(3), atol=1e-4):
            raise ValueError("Apply negative or non-uniform joint scales before retargeting")

    targets = {}
    for role, (child, a, b) in LIMBS.items():
        if role in still:
            continue
        index, end = roles[role], roles[child]
        ancestor = parents.get(end)
        while ancestor is not None and ancestor != index:
            ancestor = parents.get(ancestor)
        if ancestor != index:
            raise ValueError(f"{child} must descend from {role}")
        axis = (np.linalg.inv(rest[index]) @ rest[end])[:3, 3]
        if role == "hips":
            # The film gives the line from the hips' middle to the shoulders' middle. The spine joint may lie anywhere.
            low, high = (np.mean([rest[roles[part + side]][:3, 3] for side in (".l", ".r")], axis=0) for part in ("upperleg", "upperarm"))
            axis = np.linalg.solve(rest[index][:3, :3], high - low)
        targets[index] = axis, a, b
    tracks = {i: [] for i in targets}
    positions = []
    for pose in poses:
        points = np.vstack([pose, (pose[23]+pose[24])/2, (pose[11]+pose[12])/2])
        world = {}
        for i in order:
            p = parent(i, world)
            current = p @ local[i]
            if i in targets:
                axis, a, b = targets[i]
                delta = swing(current[:3, :3] @ axis, points[b] - points[a])
                current[:3, :3] = delta @ current[:3, :3]
                relative = np.linalg.solve(p[:3, :3], current[:3, :3])
                relative /= np.linalg.norm(relative[:, 0])
                q = Rotation.from_matrix(relative).as_quat()
                if tracks[i] and tracks[i][-1] @ q < 0:
                    q *= -1
                tracks[i].append(q)
            world[i] = current
        positions.append({r: world[i][:3, 3] for r, i in roles.items()})
    return tracks, positions


def diagnose(step, positions):
    """Flag displacement near the lowest ankle and second differences on the output rig.

    The fourth-difference residual is reported as extra information only. It ignores smooth
    acceleration, so it must not replace the second-difference gate behind the warnings."""
    import numpy as np

    paths = {r: np.array([p[r] for p in positions]) for r in sorted(positions[0])}
    warnings, skate, jitter, residual = [], [], [], []
    ankles = [paths["foot.l"], paths["foot.r"]]
    floor = min(p[:, 1].min() for p in ankles)
    for role, pts in paths.items():
        if role.startswith("foot."):
            low = pts[:, 1] <= floor + 0.05
            for i, distance in enumerate(np.linalg.norm(np.diff(pts[:, [0, 2]], axis=0), axis=1)):
                if low[i] and low[i+1]:
                    skate.append(float(distance))
                    if distance > step["skate_m"]:
                        warnings.append(dict(kind="foot_skate", joint=role, frame=i+1, metres=float(distance)))
        for i, distance in enumerate(np.linalg.norm(np.diff(pts, n=2, axis=0), axis=1)):
            jitter.append(float(distance))
            if distance > step["jitter_m"]:
                warnings.append(dict(kind="jitter", joint=role, frame=i+1, metres=float(distance)))
        if len(pts) >= 5:
            residual.extend(float(d) for d in np.linalg.norm(np.diff(pts, n=4, axis=0), axis=1) / 6)
    return dict(warnings=warnings, max_skate_m=max(skate, default=None),
                max_jitter_m=max(jitter, default=None),
                max_high_frequency_m=max(residual, default=None),
                contact_pairs=len(skate), floor_m=float(floor))

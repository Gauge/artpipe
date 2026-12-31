"""Bake VRMC_springBone-style Verlet tails in glTF world space."""
import numpy as np
from scipy.spatial.transform import Rotation

import contacts
import glb_animation as animation
from .edit import clip, joint, read


def resolve(doc, name):
    # A terminal tip or collider may be an unweighted node.
    matches = [i for i, n in enumerate(doc["nodes"]) if n.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous spring node {name}")
    return matches[0]


def parameters(payload, name, chain, indices, spheres):
    gravity = np.asarray(chain.get("gravity", [0, 0, 0]))
    power = float(np.linalg.norm(gravity))
    settings = dict(hitRadius=chain.get("radius", 0), stiffness=chain.get("stiffness", 1),
                    gravityPower=power, gravityDir=(gravity/power).tolist() if power else [0, -1, 0],
                    dragForce=chain.get("drag", .4))
    spring = dict(name=name, joints=[dict(node=i, **settings) for i in indices])
    if spheres:
        colliders = payload.setdefault("colliders", [])
        groups = payload.setdefault("colliderGroups", [])
        group = dict(name=name, colliders=[])
        for i, center, radius in spheres:
            group["colliders"].append(len(colliders))
            colliders.append(dict(node=i, shape=dict(sphere=dict(offset=center, radius=radius))))
        spring["colliderGroups"] = [len(groups)]
        groups.append(group)
    payload["springs"].append(spring)
    return settings


def unit(v, fallback):
    length = np.linalg.norm(v)
    return v / length if length > 1e-9 else fallback


def bake(doc, buf, layer, fps, payload):
    driver = clip(doc, layer["driver"])
    end = max(read(doc, buf, s["input"])[-1] for s in driver["samplers"])
    duration = float(end) + layer.get("settle", 0)
    times = np.linspace(0, duration, max(1, round(duration*fps))+1)
    dt = times[1]
    if dt <= 0:
        raise ValueError("Expected a driver with positive duration")
    parent = {c: i for i, n in enumerate(doc["nodes"]) for c in n.get("children", [])}
    order = []

    def visit(i):
        if i in order:
            return
        if i in parent:
            visit(parent[i])
        order.append(i)

    chains = []
    moving = set()
    for idx, chain in enumerate(layer["springs"], 1):
        indices = [joint(doc, name) for name in chain["joints"][:-1]] + [resolve(doc, chain["joints"][-1])]
        if any(parent.get(b) != a for a, b in zip(indices, indices[1:])):
            raise ValueError("Spring joints must be in direct parent-child order")
        visit(indices[-1])
        moving.update(indices)
        spheres = [(resolve(doc, s["joint"]), s.get("offset", [0, 0, 0]), s["radius"])
                   for s in chain.get("spheres", [])]
        for i, _, _ in spheres:
            visit(i)
        name = f"{layer['name']}.{idx}"
        settings = parameters(payload, name, chain, indices, spheres)
        chains.append((indices, spheres, settings))

    local = contacts.samples(doc, buf.data, driver, times, order)
    rest = contacts.samples(doc, buf.data, {"channels": []}, times[:1], order)
    world = {}
    for i in order:
        if i in moving and not np.allclose(local[i], rest[i], atol=1e-5):
            raise ValueError("Spring joints must be at rest in the driver")
        world[i] = world[parent[i]] @ local[i] if i in parent else local[i]

    tracks, report = {}, []
    for indices, spheres, settings in chains:
        for start in [parent.get(indices[0]), *(i for i, _, _ in spheres)]:
            while start is not None:
                if start in moving:
                    raise ValueError("Spring anchors and colliders must be independent of simulated joints")
                start = parent.get(start)
        external = np.asarray(settings["gravityDir"]) * settings["gravityPower"]
        centers = [(world[i][:, :3] @ np.r_[offset, 1.], r + settings["hitRadius"])
                   for i, offset, r in spheres]
        base = world[parent[indices[0]]] if indices[0] in parent else np.tile(np.eye(4), (len(times), 1, 1))
        for a, b in zip(indices, indices[1:]):
            current = base @ local[a]
            tip = local[b][0, :3, 3]
            previous = tail = world[b][0, :3, 3].copy()
            quats, angles, depths = [], [], []
            for frame, transform in enumerate(current):
                origin = transform[:3, 3]
                axis = transform[:3, :3] @ tip
                length = np.linalg.norm(axis)
                if length < 1e-7:
                    raise ValueError("Spring links need nonzero length")
                forward = axis / length
                inertia = (tail - previous) * (1 - settings["dragForce"])
                free = tail + inertia + dt * (forward * settings["stiffness"] + external)
                previous, tail = tail, origin + length * unit(free - origin, forward)
                for center, radius in centers:
                    offset = tail - center[frame]
                    if np.linalg.norm(offset) < radius:
                        projected = center[frame] + radius * unit(offset, forward)
                        tail = origin + length * unit(projected - origin, forward)
                depths.extend(radius - np.linalg.norm(tail - center[frame]) for center, radius in centers)
                turn = animation.swing(axis, tail-origin)
                transform[:3, :3] = turn @ transform[:3, :3]
                relative = np.linalg.solve(base[frame, :3, :3], transform[:3, :3])
                q = Rotation.from_matrix(relative / np.linalg.norm(relative[:, 0])).as_quat()
                if quats and quats[-1] @ q < 0:
                    q *= -1
                quats.append(q)
                angles.append(float(np.degrees(Rotation.from_matrix(turn).magnitude())))
            tracks[a, "rotation"] = quats
            report.append(dict(joint=doc["nodes"][a]["name"], peak_deg=max(angles), final_deg=angles[-1],
                               peak_penetration_m=float(max([0., *depths]))))
            base = current
    return times, tracks, report

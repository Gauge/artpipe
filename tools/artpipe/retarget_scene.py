"""Resample one motion onto a different armature in headless Blender."""
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glbcheck
import rigging
import retarget_skin
from biped import canonical, infer_biped, is_cloth


# Arms that hang. All angles are for an ordinary walk, in radians, or in degrees from the body.
SWING = math.radians(24)        # furthest swing to either side of the middle
ELBOW, SWING_ELBOW = math.radians(16), math.radians(8)
NEAR, FAR = 5, 35
THUMB = 1.3                     # a hand reaches this much further to the side of the thumb


def mapping(source, target, job):
    src, dst = source.pose.bones, target.pose.bones
    pairs = dict(job.get("bone_map", {}))
    for a, b in pairs.items():
        if a not in src or b not in dst:
            raise ValueError(f"Unknown source or target bone in {a!r} -> {b!r}")
    if job["auto_map"]:
        # Manual entries have priority even over exact matches.
        guessed = infer_biped(target) if all(re.fullmatch(r"bone_\d+", b.name) for b in dst if not is_cloth(b)) else {}
        for exact in (True, False):
            for bone in dst:
                if bone.name in pairs.values():
                    continue
                key = guessed.get(bone.name, canonical(bone.name))
                matches = [a.name for a in src if a.name not in pairs and
                           (a.name == bone.name if exact else canonical(a.name) == key)]
                if len(matches) == 1:
                    pairs[matches[0]] = bone.name
    if not pairs:
        raise ValueError("No matching bones. Provide bone_map from source names to target names")
    return pairs


def import_motion(job, dest):
    path = job["motion"]
    ext = Path(path).suffix.lower()
    before = set(bpy.context.scene.objects)
    actions = set(bpy.data.actions)
    if ext == ".bvh":
        bpy.ops.import_anim.bvh(filepath=path, update_scene_fps=True, frame_start=1)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path, use_anim=True, use_image_search=False)
    else:
        bpy.ops.import_scene.gltf(filepath=str(dest / "motion.glb"))
    imported = set(bpy.context.scene.objects) - before
    rigs = [o for o in imported if o.type == "ARMATURE"]
    if len(rigs) != 1:
        raise ValueError("Motion must have exactly one skeleton")
    source = rigs[0]
    anim = source.animation_data
    if ext == ".fbx" and job.get("clip"):
        matches = [a for a in set(bpy.data.actions) - actions
                   if job["clip"] in (a.name, a.name.split("|")[-1])]
        if len(matches) != 1:
            raise ValueError("Expected one matching FBX action")
        anim = source.animation_data_create()
        anim.action = matches[0]
        if hasattr(anim, "action_slot") and anim.action.slots:
            anim.action_slot = anim.action.slots[0]
    if not anim or not anim.action:
        raise ValueError("Motion has no active armature action")
    return source, imported


def direction_names(pairs):
    """Use a mapped target limb when the source joint has no recognizable role."""
    limb = re.compile(r"(upperarm|lowerarm|hand|upperleg|lowerleg|foot)[lr]")
    names = {canonical(a): a for a in pairs}
    for a, b in pairs.items():
        role = canonical(b)
        if role not in names and limb.fullmatch(role) and not limb.fullmatch(canonical(a)):
            names[role] = a
    return names


def directions(rig, names, rest=False, end_sites=False):
    """Use joint positions, not bone roll or the arbitrary leaf tails invented by the glTF importer."""
    bones = rig.pose.bones

    def head(b):
        return rig.matrix_world @ (b.bone.head_local if rest else b.head)

    out = {}
    for side in "lr":
        for start, stop in (("upperarm", "lowerarm"), ("lowerarm", "hand"),
                            ("upperleg", "lowerleg"), ("lowerleg", "foot"), ("hand", None)):
            key = start + side
            if key not in names:
                continue
            bone = bones[names[key]]
            if stop:
                if stop + side not in names:
                    continue
                tip = head(bones[names[stop + side]])
            # A lone child can be a prop socket rather than a knuckle.
            elif len(children := [head(b) for b in bone.children if not is_cloth(b)]) >= 2:
                tip = sum(children, Vector()) / len(children)
            elif end_sites and not bone.children:
                tip = rig.matrix_world @ (bone.bone.tail_local if rest else bone.tail)
            else:
                continue
            direction = tip - head(bone)
            if direction.length > 1e-9:
                out[key] = direction.normalized()
        if not rest and "hand" + side in out:
            # Compare the first segment of each mapped finger to its own palm.
            roles = {name: role for role, name in names.items()}
            for joint in bones[names["hand" + side]].children:
                if joint.name not in roles or len(joint.children) != 1 or joint.children[0].name not in roles:
                    continue
                segment = head(joint.children[0]) - head(joint)
                if segment.length > 1e-9:
                    out[f"finger:{roles[joint.name]}:{side}"] = segment.normalized()
    return out


def limb_warnings(source, result, job, hanging=()):
    """Check sustained errors and missing excursions, allowing deliberate changes to the clip."""
    messages = []
    for key in sorted(source[0].keys() & result[0].keys()):
        if ("leg" in key and job.get("stride", 1) != 1) or ("leg" not in key and key[-1] in hanging):
            continue
        if not all(key in frame for track in (source, result) for frame in track):
            continue

        def excursion(track):
            return max(math.degrees(track[0][key].angle(frame[key])) for frame in track)

        side = "Left" if key[-1] == "l" else "Right"
        if key.startswith("finger:"):
            palm = "hand" + key[-1]
            if job["reference_pose"] == "rest":
                excess = np.median([math.degrees(b[key].angle(b[palm]) - a[key].angle(a[palm]))
                                    for a, b in zip(source, result)])
                if excess > 45:
                    messages.append(f"{side} finger {key.split(':')[1]} bends {excess:.0f} degrees more against "
                                    "the palm than in the clip (median). Check the hand and finger map.")
            continue
        part = {"upperarm": "upper arm", "lowerarm": "forearm", "hand": "hand",
                "upperleg": "thigh", "lowerleg": "shin"}[key[:-1]]
        label = f"{side} {part}"
        error = np.median([math.degrees(a[key].angle(b[key])) for a, b in zip(source, result)])
        if excursion(source) >= 30 and excursion(result) < 5:
            messages.append(f"{label} stays still despite motion in the clip. Check the bone map.")
        elif job["reference_pose"] == "rest" and error > 45:
            messages.append(f"{label} points {error:.0f} degrees away from the clip (median). Check the bone map and rest pose.")
    return messages


def samples(source, target, pairs, job, observed=None):
    scene = bpy.context.scene
    action = source.animation_data.action
    first, last = action.frame_range
    rate = scene.render.fps / scene.render.fps_base
    duration = (last - first) / rate
    start, end = job.get("trim", [0, duration])
    if end > duration + 1e-5 or start >= end:
        raise ValueError(f"Trim exceeds action duration {duration:.6f}s")
    steps = max(1, round((end - start) * job["fps"]))

    def frame(seconds):
        t = first + seconds * rate
        scene.frame_set(math.floor(t), subframe=t - math.floor(t))

    frame(start)
    dst, src = target.pose.bones, source.pose.bones
    # The nearest mapped ancestor carries the inherited rotation, including
    # motion of intermediate source joints that have no target equivalent.
    parents = {b: next((p.name for p in dst[b].parent_recursive if p.name in pairs.values()), None)
               for b in pairs.values()}
    rest = {b: target.matrix_world @ dst[b].bone.matrix_local for b in pairs.values()}
    # An arms-down target can retain its shape while borrowing motion from
    # a T-pose source by treating the first trimmed sample as its rest pose.
    reference = {a: src[a].matrix if job["reference_pose"] == "first" else src[a].bone.matrix_local
                 for a in pairs}
    inverse = {a: (source.matrix_world @ m).to_quaternion().inverted() for a, m in reference.items()}
    names = direction_names(pairs)
    end_sites = Path(job.get("motion", "")).suffix.lower() == ".bvh"
    if job["reference_pose"] == "rest" and job.get("arms", "clip") == "clip":
        # Swing the target bind directions into the clip's before applying its world
        # rotations. A leaf hand without knuckles follows its forearm's correction.
        src_rest = directions(source, names, True, end_sites)
        dst_rest = directions(target, {role: pairs[a] for role, a in names.items()}, True)
        swings = {}
        for role, a in names.items():
            if role[:-1] not in ("upperarm", "lowerarm", "hand"):
                continue
            if role.startswith("hand") and (role not in src_rest or role not in dst_rest):
                role = "lowerarm" + role[-1]
            if role in src_rest and role in dst_rest:
                swings[pairs[a]] = dst_rest[role].rotation_difference(src_rest[role])
        # A mapped descendant has its own world delta, which otherwise cancels
        # the palm correction when converted to local space. Keep its own curl.
        for side in "lr":
            hand = pairs.get(names.get("hand" + side))
            if hand not in swings:
                continue
            children = dst[hand].children
            for joint in children:
                # A lone attachment such as a weapon socket is not a finger.
                if len(children) == 1 and not re.search("finger|thumb|index|middle|ring|pinky|little", joint.name, re.I):
                    continue
                for child in (joint, *joint.children_recursive):
                    swings.setdefault(child.name, swings[hand])
        for a, b in pairs.items():
            if b in swings:
                inverse[a] = inverse[a] @ swings[b]
    root = min(pairs, key=lambda a: len(dst[pairs[a]].parent_recursive))
    # A stationary master root often has all its translation keyed on the pelvis.
    anchor = next((a for a in pairs if canonical(a) == "hips"), root)
    origin = source.matrix_world @ src[anchor].head
    if "rest_height" in job:  # a clip may start low, for example lying or sitting
        origin.z = job["rest_height"]
    poses = []
    for i in range(steps + 1):
        frame(start + (end - start) * i / steps)
        if observed is not None:
            observed.append(directions(source, names, end_sites=end_sites))
        delta = {b: (source.matrix_world @ src[a].matrix).to_quaternion() @ inverse[a]
                 for a, b in pairs.items()}
        rotations = {}
        for b, parent in parents.items():
            basis = rest[b].to_quaternion()
            local = delta[parent].inverted() @ delta[b] if parent else delta[b]
            rotations[b] = basis.inverted() @ local @ basis
        motion = (source.matrix_world @ src[anchor].head - origin) * job["scale"]
        if not job["root_motion"]:
            motion.x = motion.y = 0
        poses.append((rotations, motion))
    if job["loop"]:
        start_q, last_q = poses[0][0], poses[-1][0]
        correction = {b: start_q[b] @ last_q[b].inverted() for b in start_q}
        drift = poses[-1][1].z
        for i, (rotations, motion) in enumerate(poses):
            for b, q in rotations.items():
                rotations[b] = Quaternion().slerp(correction[b], i / steps) @ q
            motion.z -= drift * i / steps
    return pairs[root], rest[pairs[root]].to_3x3().inverted(), poses


def stride(pairs, poses, share):
    """Make a gait smaller or larger. Legs swing `share` of their way from rest, trunk and arms around their middle."""
    if share == 1:
        return
    soft = min(1, .3 + .7 * share)
    for source, bone in pairs.items():
        role = canonical(source)
        legs = role[:-1] in ("upperleg", "lowerleg", "foot", "toes")
        track = [p[0][bone] for p in poses]
        middle = Quaternion()
        if not legs:
            for q in track:
                q.make_compatible(track[0])
            middle = Quaternion([sum(v) for v in zip(*track)]).normalized()
        for rotations, _ in poses:
            turn = middle.inverted() @ rotations[bone]
            if turn.w < 0:
                turn.negate()
            rotations[bone] = middle @ Quaternion().slerp(turn, share if legs else soft)
    for _, motion in poses:
        motion.x, motion.y = motion.x * share, motion.y * share


def limbs(rig, names):
    """Direction of both arm bones on each side at rest, {side: (upper, lower)}, from joint to joint."""
    def head(name):
        return rig.matrix_world @ rig.pose.bones[name].bone.head_local

    out = {}
    for side in "lr":
        if all(names.get(role + side) for role in ("upperarm", "lowerarm", "hand")):
            a, b, c = (head(names[role + side]) for role in ("upperarm", "lowerarm", "hand"))
            if min((b - a).length, (c - b).length) > 1e-9:
                out[side] = (b - a).normalized(), (c - b).normalized()
    return out


def facing(source, pairs):
    """Where the figure of the clip looks at rest."""
    names = {canonical(a): a for a in pairs}
    if not {"upperlegl", "upperlegr"} <= names.keys():
        return Vector((0, -1, 0))
    left, right = (source.matrix_world @ source.pose.bones[names[n]].bone.head_local for n in ("upperlegl", "upperlegr"))
    across = left - right
    across.z = 0
    return across.normalized().cross(Vector((0, 0, 1)))


def surface(target, arms):
    """Points on the resting skin: {bone of an arm: points}, and those of the rest of the body."""
    held, body = {name: [] for name in arms}, []
    owner = {b.name: next((p.name for p in (b, *b.parent_recursive) if p.name in arms), None) for b in target.pose.bones}
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not any(m.type == "ARMATURE" and m.object == target for m in obj.modifiers):
            continue
        groups = {g.index: g.name for g in obj.vertex_groups}
        place = [obj.matrix_world @ v.co for v in obj.data.vertices]
        part = []
        for v in obj.data.vertices:
            weight = max(v.groups, key=lambda g: g.weight, default=None)
            part.append(owner.get(groups[weight.group]) if weight else None)
        obj.data.calc_loop_triangles()
        for tri in obj.data.loop_triangles:
            a, b, c = (place[i] for i in tri.vertices)
            size = max((b - a).length, (c - b).length, (a - c).length)
            owners = {part[i] for i in tri.vertices}
            n = min(12, max(2, math.ceil(size / (.012 * target_height(target)))))
            points = [a + (b - a) * (i / n) + (c - a) * (j / n) for i in range(n + 1) for j in range(n + 1 - i)]
            if owners == {None}:
                body += points
            elif len(owners) == 1:
                held[owners.pop()] += points
    return {k: np.array(v).reshape(-1, 3) for k, v in held.items()}, np.array(body).reshape(-1, 3)


def target_height(target):
    ends = [(target.matrix_world @ p).z for b in target.data.bones for p in (b.head_local, b.tail_local)]
    return max(max(ends) - min(ends), 1e-9)


def hang(target, pairs, poses, source_arms, facing):
    """Let the arms hang beside the body and swing in the rhythm of the clip, whatever pose the figure rests in.

    A clip turns each bone from its rest pose, so arms that rest straight out keep part of that. Here only the swing
    forwards and backwards comes from the clip. Returns how far the arms stand off, {side: degrees}, {} where the body
    leaves no room, or None without the joints for it."""
    names = {canonical(a): b for a, b in pairs.items()}
    arms = limbs(target, names)
    if not poses or not arms or not {"upperlegl", "upperlegr"} <= names.keys():
        return None
    dst = target.pose.bones
    rest = {b: (target.matrix_world @ dst[b].bone.matrix_local).to_quaternion() for b in pairs.values()}
    chain = {b: [p.name for p in reversed(dst[b].parent_recursive) if p.name in rest] + [b] for b in rest}
    mapped = {b: (chain[b][-2] if len(chain[b]) > 1 else None) for b in rest}

    def world(rotations):
        """How far each bone is turned from rest, seen from the scene."""
        out = {}
        for b in sorted(rest, key=lambda k: len(chain[k])):
            local = rest[b] @ rotations[b] @ rest[b].inverted()
            out[b] = out[mapped[b]] @ local if mapped[b] else local
        return out

    def place(name):
        return target.matrix_world @ dst[name].bone.head_local
    up = Vector((0, 0, 1))
    across = place(names["upperlegl"]) - place(names["upperlegr"])
    across.z = 0
    across.normalize()
    front = across.cross(up)
    root = names.get("hips") or chain[names["upperlegl"]][0]
    turns = [world(rotations) for rotations, _ in poses]
    heading = [Quaternion(up, t[root].to_euler("ZYX").z) for t in turns]
    joints = {name for side in arms for name in (names[r + side] for r in ("upperarm", "lowerarm", "hand"))}
    held, body = surface(target, joints)
    gap, report, plans = .008 * target_height(target), {}, []
    for side, (upper, lower) in arms.items():
        out = across if side == "l" else -across
        a, b, c = (names[r + side] for r in ("upperarm", "lowerarm", "hand"))
        swing = [math.asin(max(-1, min(1, (h.inverted() @ t[a] @ source_arms[side][0]).dot(facing)))) for h, t in zip(heading, turns)]
        middle = (max(swing) + min(swing)) / 2
        swing = [max(-SWING, min(SWING, s - middle)) for s in swing]
        widest = max(max(swing), 1e-6)

        straight, roll = loose_hand(held[c], place(c), (place(c) - place(b)).length, lower)
        # At rest the arm hangs without swing in `level`. There the thumb is to point forwards.
        level = Quaternion(across, -ELBOW) @ upper.rotation_difference(-up) @ lower.rotation_difference(upper)
        twist = 0
        if roll:
            thumb, along = level @ roll, level @ lower
            ahead = front - along * front.dot(along)
            twist = math.atan2(along.dot(thumb.cross(ahead)), thumb.dot(ahead))

        def pose(off, s):
            """Turns of the upper arm, the lower arm and the hand from rest, with the arm `off` from the body."""
            down = out * math.sin(off) - up * math.cos(off)
            arm = (down * math.cos(s) + front * math.sin(s)).normalized()
            first = upper.rotation_difference(arm)
            bend = ELBOW + SWING_ELBOW * max(-1, s / widest) * min(1, widest / SWING)
            second = Quaternion(across, -bend) @ first @ lower.rotation_difference(upper)
            return first, second @ Quaternion(lower, twist / 2), second @ Quaternion(lower, twist) @ straight

        def clear(off):
            """Whether arm and hand stay out of the body at both ends of the swing and between."""
            shoulder, elbow, wrist = place(a), place(b), place(c)
            for s in (min(swing), 0, max(swing)):
                first, second, third = pose(off, s)
                bent = shoulder + first @ (elbow - shoulder)
                end = bent + second @ (wrist - elbow)
                points = [(held[name] - pivot) @ np.array(turn.to_matrix()).T + to for name, turn, pivot, to in (
                    (a, first, shoulder, shoulder), (b, second, elbow, bent), (c, third, wrist, end)) if len(held[name])]
                points = np.concatenate(points or [np.empty((0, 3))])
                points = points[points[:, 2] < shoulder.z - .5 * (elbow - shoulder).length]
                if inside(points, body, np.array(out), np.array(front), gap):
                    return False
            return True
        off = next((d for d in range(NEAR, FAR + 1) if clear(math.radians(d))), None)
        if off is None:         # a stout body, or something in the hand
            return {}
        plans.append((side, off, (a, b, c), [pose(math.radians(off), s) for s in swing]))
    for side, off, (a, b, c), path in plans:
        for (rotations, _), turn, h, step in zip(poses, turns, heading, path):
            first, second, third = (h @ q for q in step)
            for name, q, parent in ((a, first, turn[mapped[a]] if mapped[a] else Quaternion()), (b, second, first), (c, third, second)):
                rotations[name] = rest[name].inverted() @ parent.inverted() @ q @ rest[name]
        report[side] = off
    return report


def arms_as_in_clip(target, pairs, poses, clip):
    """Take the arms, hands and fingers of `clip`, the same poses with arms="clip", and nothing else."""
    names = {canonical(a): b for a, b in pairs.items()}
    arms = {names[role + side] for role in ("upperarm", "lowerarm", "hand") for side in "lr" if role + side in names}
    for name in pairs.values():
        bone = target.pose.bones[name]
        if name in arms or any(p.name in arms for p in bone.parent_recursive):
            for (rotations, _), (wanted, _) in zip(poses, clip):
                rotations[name] = wanted[name]


def loose_hand(points, wrist, forearm, lower):
    """How a hand at rest turns to go on along the forearm, and where its thumb then points, or None if that is unclear."""
    if len(points) < 8:
        return Quaternion(), None
    from_wrist = points - np.array(wrist)
    if np.percentile(np.linalg.norm(from_wrist, axis=1), 98) > 1.4 * forearm:       # it holds something
        return Quaternion(), None
    straight = Vector(from_wrist.mean(0)).normalized().rotation_difference(lower)
    p, d = from_wrist @ np.array(straight.to_matrix()).T, np.array(lower)
    flat = p - np.outer(p @ d, d)
    flat -= np.median(flat, axis=0)
    values, vectors = np.linalg.eigh(flat.T @ flat)
    wide = flat @ vectors[:, 2]
    low, high = -np.percentile(wide, 1), np.percentile(wide, 99)
    if values[2] < 1.5 * values[1] or max(low, high) < THUMB * min(low, high):
        return straight, None
    return straight, Vector(vectors[:, 2] * (1 if high > low else -1))


def inside(points, body, out, front, gap):
    """Whether points of an arm lie further in than the body beside them reaches out."""
    if not len(points) or not len(body):
        return False
    cell = gap * 2
    near = body[(body[:, 2] > points[:, 2].min() - cell) & (body[:, 2] < points[:, 2].max() + cell)]
    if not len(near):
        return False
    grid = {}
    keys = np.floor(np.column_stack([near[:, 2], near @ front]) / cell).astype(int)
    for key, x in zip(map(tuple, keys), near @ out):
        grid[key] = max(grid.get(key, -np.inf), x)
    keys = np.floor(np.column_stack([points[:, 2], points @ front]) / cell).astype(int)
    reach = np.array([grid.get(tuple(k), -np.inf) for k in keys])
    return float((points @ out < reach + gap).mean()) > .01


def below_knee(target, names):
    """Skin that a bone of `names` holds most: its places at rest, the bones that move it and their shares."""
    index = {b.name: i for i, b in enumerate(target.data.bones)}
    places, shares = [], []
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH" or not any(m.type == "ARMATURE" and m.object == target for m in obj.modifiers):
            continue
        groups = {g.index: g.name for g in obj.vertex_groups}
        for v in obj.data.vertices:
            held = [(groups[g.group], g.weight) for g in v.groups if groups[g.group] in index and g.weight > 0]
            if held and max(held, key=lambda h: h[1])[0] in names:
                row = np.zeros(len(index))
                for name, weight in held:
                    row[index[name]] += weight
                places.append((*(target.matrix_world.inverted() @ obj.matrix_world @ v.co), 1))
                shares.append(row / row.sum())
    if not places:
        return None
    shares = np.array(shares)
    used = np.flatnonzero(shares.any(0))
    return np.array(places), [target.data.bones[i].name for i in used], shares[:, used]


def grounded(target, pairs, root, to_local, poses):
    """Move the body up or down so that the lower foot stands on the ground in every frame, as in the rest pose."""
    roles = {b: canonical(a)[:-1] for a, b in pairs.items()}
    ends = [target.pose.bones[b] for b, role in roles.items() if role in ("foot", "toes")]
    if not ends:
        return
    skin = below_knee(target, {b for b, role in roles.items() if role in ("lowerleg", "foot", "toes")})

    def lowest():
        bpy.context.view_layer.update()
        if skin is None:
            return min((target.matrix_world @ p).z for b in ends for p in (b.head, b.tail))
        places, bones, shares = skin
        rows = [(target.matrix_world @ target.pose.bones[b].matrix @ target.data.bones[b].matrix_local.inverted())[2] for b in bones]
        return float(np.einsum("ij,ij->i", places, shares @ np.array(rows)).min())
    floor = lowest()
    for rotations, motion in poses:
        for name, q in rotations.items():
            target.pose.bones[name].rotation_mode = "QUATERNION"
            target.pose.bones[name].rotation_quaternion = q
        motion.z = 0
        target.pose.bones[root].location = to_local @ motion
        motion.z = floor - lowest()


def bake(target, root, to_local, poses, fps):
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = fps, 1.
    scene.frame_start, scene.frame_end = 0, len(poses) - 1
    previous = {}
    for i, (rotations, motion) in enumerate(poses):
        for name, q in rotations.items():
            pb = target.pose.bones[name]
            if name in previous:
                q.make_compatible(previous[name])
            previous[name] = q
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=i)
        pb = target.pose.bones[root]
        pb.location = to_local @ motion
        pb.keyframe_insert("location", frame=i)
    scene.frame_set(0)


def import_target(source, temp):
    doc, blob, _ = glbcheck._parse_glb_container(source)
    # Bone names are optional and Blender can rename duplicates. Carry node
    # indices through the importer on a scratch copy only.
    nodes = [dict(node, extras={"artpipe_node": i}) for i, node in enumerate(doc["nodes"])]
    path = temp / "target.glb"
    scratch = dict(doc, nodes=nodes)
    scratch.pop("animations", None)
    rigging.write_glb(path, scratch, blob)
    bpy.ops.import_scene.gltf(filepath=str(path))
    return doc, blob


def export_action(target, name, doc, blob, temp, output):
    # Blender skins the mesh into bind pose on import. Rounding in the
    # per-vertex skin matrices separates coincident copies at attribute seams.
    # Bake just the armature and append its tracks to the original GLB.
    bpy.ops.object.select_all(action="DESELECT")
    target.select_set(True)
    bpy.context.view_layer.objects.active = target
    path = temp / "action.glb"
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                              export_animation_mode="ACTIVE_ACTIONS", export_frame_range=True,
                              export_nla_strips_merged_animation_name=name, export_force_sampling=True)
    baked, data, _ = glbcheck._parse_glb_container(path)
    action, = baked["animations"]
    for channel in action["channels"]:
        track = channel["target"]
        bone = baked["nodes"][track["node"]]["name"]
        track["node"] = target.data.bones[bone]["artpipe_node"]
        # Animated glTF nodes require TRS. Keep their rest pose as well.
        node = doc["nodes"][track["node"]]
        if "matrix" in node:
            values = node.pop("matrix")
            matrix = Matrix([values[i:i+4] for i in range(0, 16, 4)]).transposed()
            t, q, s = matrix.decompose()
            node.update(translation=list(t), rotation=[q.x, q.y, q.z, q.w], scale=list(s))

    if blob is None:
        # A GLB can store its original buffers entirely in data URIs.
        doc["buffers"].insert(0, {})
        for view in doc["bufferViews"]:
            view["buffer"] += 1
        blob = b""
    blob, seams = retarget_skin.stitch(doc, blob)
    for sampler in action["samplers"]:
        for key in ("input", "output"):
            sampler[key] += len(doc["accessors"])
    for accessor in baked["accessors"]:
        accessor["bufferView"] += len(doc["bufferViews"])
    for view in baked["bufferViews"]:
        view["byteOffset"] = len(blob) + view.get("byteOffset", 0)
    doc["accessors"].extend(baked["accessors"])
    doc["bufferViews"].extend(baked["bufferViews"])
    doc["buffers"][0]["byteLength"] = len(blob) + len(data)
    existing = {clip.get("name") for clip in doc.get("animations", [])}
    action["name"] = name
    suffix = 2
    while action["name"] in existing:
        action["name"] = f"{name}.{suffix}"
        suffix += 1
    doc.setdefault("animations", []).append(action)
    rigging.write_glb(output, doc, blob + data)
    return seams


def main(dest):
    with TemporaryDirectory(dir=dest) as temp:
        retarget(dest, Path(temp))


def retarget(dest, temp):
    job = json.loads((dest / "retarget.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = job["fps"]
    doc, blob = import_target(Path(job["input"]), temp)
    targets = list(scene.objects)
    rigs = [o for o in targets if o.type == "ARMATURE"]
    if len(rigs) != 1:
        raise ValueError("Expected one target armature")
    target = rigs[0]
    for obj in targets:
        obj.animation_data_clear()
    for pb in target.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    source, imported = import_motion(job, dest)
    pairs = mapping(source, target, job)
    observed = []
    root, to_local, poses = samples(source, target, pairs, job, observed)
    arms = limbs(source, {canonical(a): a for a in pairs}) if job.get("arms") == "hang" else {}
    if job.get("stride", 1) != 1:
        stride(pairs, poses, job["stride"])
        grounded(target, pairs, root, to_local, poses)
    stand = hang(target, pairs, poses, arms, facing(source, pairs)) if arms else None
    if job.get("arms") == "hang" and not stand:
        clip = samples(source, target, pairs, {**job, "arms": "clip"})[2]
        stride(pairs, clip, job.get("stride", 1))
        arms_as_in_clip(target, pairs, poses, clip)
    report = {"map": pairs, "unmapped": [b.name for b in target.pose.bones if b.name not in pairs.values()],
              "root": root, "displacement": list(poses[-1][1]), "frames": len(poses),
              "fps": job["fps"], "source_action": source.animation_data.action.name}
    if job.get("arms") == "hang":
        report["arms"] = {"hang": bool(stand), "degrees_from_body": stand or {}}
        if not stand:
            report["arms"].update(instead="clip", reason=(
                "arm or thigh joints are missing" if stand is None else
                f"no angle from {NEAR} to {FAR} degrees is free of the body"))
    for obj in imported:
        bpy.data.objects.remove(obj, do_unlink=True)
    bake(target, root, to_local, poses, job["fps"])
    names = {role: pairs[a] for role, a in direction_names(pairs).items()}
    actual = []
    for i in range(len(poses)):
        scene.frame_set(i)
        actual.append(directions(target, names))
    scene.frame_set(0)
    report["warnings"] = limb_warnings(observed, actual, job, stand or ())
    if "instead" in report.get("arms", {}):
        report["warnings"].insert(0, f"The arms do not hang beside the body: {report['arms']['reason']}. They keep the "
                                  "pose of the clip instead, which can be far out to the side. Review the clip from the front.")
    name = job.get("clip", "Motion")
    target.animation_data.action.name = name
    report["reconciled_seams"] = export_action(target, name, doc, blob, temp, dest / "animated.glb")
    report["clip"] = doc["animations"][-1]["name"]
    (dest / "mapping.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))

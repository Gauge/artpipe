"""Check named removal paths, receiving cavities and fastener bores in an exported model.

A removal has `move_mm`, `screw`, or `moves`: a list of these one after the other, such as a lift and then a pull to the side."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import cache
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation
import trimesh

from workbench.triangle_tree import (ROUNDING_MM, TriangleTree, inside, may_cross,
                                     nearest_squared, probe_depth, surface_depth, turn_point)
from workbench.posed import Model
from workbench.sight import from_glb, to_glb


def vector(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("use three finite coordinates in workbench millimetres")
    return result


def bore_clearance(host, start, end, radius, tolerance):
    """Check the entire declared cylinder with bounded signed-distance queries."""
    a, b = vector(start), vector(end)
    lateral = b - a
    length = np.linalg.norm(lateral)
    if not length or not np.isfinite(radius) or radius < 0:
        raise ValueError("a bore needs distinct ends and a nonnegative clearance radius")
    lateral /= length
    normal = np.eye(3)[np.argmin(abs(lateral))]
    right = np.cross(lateral, normal)
    right /= np.linalg.norm(right)
    up = np.cross(lateral, right)
    frame = np.array([right, up, lateral])
    reach = radius * np.hypot(right, up)
    lo, hi = host.boxes[0]
    if np.any(np.minimum(a, b) - reach > hi) or np.any(np.maximum(a, b) + reach < lo):
        raise ValueError("bore is outside the carrier's bounds")

    return volume_clearance(host, a, frame, radius, tolerance, length=length)


def cavity_clearance(host, centre, radius, tolerance):
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("a cavity needs a positive finite radius")
    lo, hi = host.boxes[0]
    if np.linalg.norm(centre - np.clip(centre, lo, hi)) > radius:
        raise ValueError("cavity is outside the carrier's bounds")
    return volume_clearance(host, centre, np.eye(3), radius, tolerance)


def volume_clearance(host, origin, frame, radius, tolerance, *, length=None):
    """Return a solid witness, or bound clearance over a sphere or cylinder."""
    radial = slice(None) if length is None else slice(2)
    low, high = np.full(3, -radius), np.full(3, radius)
    if length is not None:
        low[2], high[2] = 0., length
    pending = [(low, high)]
    feature = "cavity" if length is None else "bore"
    unresolved = False
    for _ in range(50000):
        if not pending:
            if unresolved:
                raise ValueError(f"{feature} clearance is within numerical resolution of the tolerance")
            return None
        low, high = pending.pop()
        closest = np.clip(0., low[radial], high[radial])
        if closest @ closest > radius ** 2:
            continue
        middle = (low + high) / 2
        point = middle.copy()
        if point[radial] @ point[radial] > radius ** 2:
            point[radial] = closest
        place = origin + point @ frame
        distance = np.sqrt(nearest_squared(place, host.data))
        sign = inside(place, host.data)
        if sign == 1 and distance > tolerance:
            return place
        # Signed distance is 1-Lipschitz, so this witness bounds every point
        # in the cell. For an ambiguous sign use the pessimistic bound.
        room = np.linalg.norm(np.maximum(point - low, high - point))
        if length is None:
            room = min(room, radius + np.linalg.norm(point))
        if (distance if sign == 0 else -distance) + tolerance >= room:
            continue
        axis = int(np.argmax(high - low))
        if high[axis] - low[axis] <= ROUNDING_MM:
            unresolved = True
            continue
        split_high, split_low = high.copy(), low.copy()
        split_high[axis] = split_low[axis] = middle[axis]
        pending.extend(((low, split_high), (split_low, high)))
    raise ValueError(f"{feature} clearance exceeded the subdivision budget")


def principal_axes(points):
    centred = points - points.mean(0)
    return np.linalg.eigh(centred.T @ centred)[1].T


def translation_span(shift, moving, obstacle, axes, tolerance):
    """Return the interval where the swept boxes permit penetration."""
    m, o = moving @ axes.T, obstacle @ axes.T
    # A surface point cannot penetrate past the opposite extreme of any
    # containing slab. Mere contact within tolerance needs no exact query.
    a = o.min(0) - m.max(0) + tolerance
    b = o.max(0) - m.min(0) - tolerance
    speed = axes @ shift
    active = abs(speed) > 1e-12
    if (a > b).any():
        return None
    if ((a[~active] > 0) | (b[~active] < 0)).any():
        return None
    if not active.any():
        return 0., 1.
    ends = np.stack((a[active], b[active])) / speed[active]
    lo = max(0., float(ends.min(0).max()))
    hi = min(1., float(ends.max(0).min()))
    return (lo, hi) if lo <= hi else None


def face_axes(part):
    """Return likely support-plane normals from the part's largest flat surfaces."""
    points, faces = part
    a, b, c = points[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    use = area > 1e-9
    normals = cross[use] / area[use, None]
    if not len(normals):
        return normals
    # Combine both signs and group nearly coplanar faces for ranking only.
    axis = np.argmax(abs(normals), axis=1)
    normals *= np.sign(normals[np.arange(len(normals)), axis])[:, None]
    _, best, group = np.unique(np.round(normals, 3), axis=0, return_index=True, return_inverse=True)
    group = group.reshape(-1)
    order = np.argsort(-np.bincount(group, weights=area[use]), kind="stable")
    return normals[best[order[:24]]]


def bad_edges(name, body, most=3):
    """Which edges keep a part from being a closed body, and where to look for them."""
    edges, count = np.unique(np.sort(body.edges, axis=1), axis=0, return_counts=True)
    told = []
    for what, bad in (("with one face only (a gap or a missing face)", count == 1), ("shared by more than two faces (doubled or inner faces)", count > 2)):
        if not bad.any():
            continue
        rows = edges[bad]
        label = connected_components(coo_matrix((np.ones(len(rows)), rows.T), shape=(len(body.vertices),) * 2), directed=False)[1][rows[:, 0]]
        groups, first, size = np.unique(label, return_index=True, return_counts=True)
        order = np.argsort(-size, kind="stable")[:most]
        at = [body.vertices[rows[first[k]]].mean(0).round(1).tolist() for k in order]
        told.append(f"{len(rows)} edges {what} in {len(groups)} places, the largest at mm {', '.join(map(str, at))}")
    return f"{name} is open or non-manifold: " + "; ".join(told or ["its faces do not enclose a body"])


class Removal:
    """A straight pull or a right-hand rotation with a signed axial pitch."""

    @staticmethod
    def legs(row):
        """One removal in one or several moves, each from where the one before it ended."""
        if "moves" not in row:
            return [Removal(row)]
        if "move_mm" in row or "screw" in row or not isinstance(row["moves"], (list, tuple)) or not row["moves"]:
            raise ValueError("`moves` is a list of moves, each with move_mm or screw, and stands alone")
        return [Removal(move) for move in row["moves"]]

    def __init__(self, row):
        self.axis = None
        if "screw" in row:
            if "move_mm" in row:
                raise ValueError("use either a straight move or a screw")
            screw = row["screw"]
            axis = vector(screw["axis"])
            length = np.linalg.norm(axis)
            turns, pitch = float(screw["turns"]), float(screw["pitch_mm"])
            if not length or not np.isfinite([turns, pitch]).all() or not turns:
                raise ValueError("a rotation needs an axis, nonzero finite turns and finite pitch (zero for a hinge)")
            self.axis = axis / length
            self.at = vector(screw["at_mm"])
            self.angle = 2 * np.pi * turns
            self.shift = self.axis * (pitch * turns)
        else:
            self.shift = vector(row["move_mm"])
        if (self.axis is None and not self.shift.any()) or not np.isfinite(self.shift).all():
            raise ValueError("a removal needs a nonzero finite travel")

    def transform(self, t):
        transform = np.eye(4)
        transform[:3, 3] = self.shift * t
        if self.axis is not None:
            rotation = transform[:3, :3] = Rotation.from_rotvec(self.axis * (self.angle * t)).as_matrix()
            transform[:3, 3] += self.at - rotation @ self.at
        return transform

    def axial_frame(self):
        """A rigid frame in which the screw axis is Z and its centre is zero."""
        lateral = np.eye(3)[np.argmin(abs(self.axis))]
        lateral = np.cross(lateral, self.axis)
        lateral /= np.linalg.norm(lateral)
        rotation = np.stack((lateral, np.cross(self.axis, lateral), self.axis))
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = -rotation @ self.at
        turns = self.angle / (2*np.pi)
        pitch = self.shift @ self.axis / turns
        local = Removal({"screw": {"axis": [0,0,1], "at_mm": [0,0,0], "turns": turns, "pitch_mm": pitch}})
        return transform, local

    def extent(self, points):
        """Swept bounds and the maximum distance travelled around the screw axis."""
        if self.axis is None:
            return points.min(0) + np.minimum(self.shift, 0), points.max(0) + np.maximum(self.shift, 0), 0.
        delta = points - self.at
        along = delta @ self.axis
        radial = np.linalg.norm(delta - along[:, None] * self.axis, axis=1).max()
        ends = self.at + np.array([along.min(), along.max()])[:, None] * self.axis
        width = radial * np.sqrt(np.maximum(0, 1 - self.axis ** 2))
        return (ends.min(0) - width + np.minimum(self.shift, 0),
                ends.max(0) + width + np.maximum(self.shift, 0),
                radial * abs(self.angle))


def inverse_rigid(transform):
    inverse = np.eye(4)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def outside_components(host, source, transform):
    # With no boundary crossings, a connected boundary is wholly inside or
    # wholly outside. Test every disconnected boundary, including nested ones.
    return all(inside(turn_point(witness, transform), host.data) == 0
               for witness in source.witnesses)


def triangle_path(fixed, moving, path, span, angular_travel, tolerance, threads=1):
    """Certify a covering of the whole path, or return an actual collision pose.

    At the sampled midpoint, any triangle can move by at most half the
    interval's arc length. Expanding the broad-phase boxes covers that
    motion. Signed distance to a closed surface is 1-Lipschitz, also under
    rigid motion of that surface, so the same reserve covers both directions.
    """
    pending = deque([span])
    samples = 0
    unresolved = None
    axis = np.zeros(3) if path.axis is None else path.axis
    origin = np.zeros(3) if path.axis is None else path.at
    angle = 0. if path.axis is None else path.angle
    # The axial and angular velocities are perpendicular at every pose.
    travel = np.hypot(np.linalg.norm(path.shift), angular_travel)
    for endpoint in dict.fromkeys(span):
        transform = path.transform(endpoint)
        inverse = inverse_rigid(transform)
        samples += 1
        for host, source, motion in ((fixed, moving, transform), (moving, fixed, inverse)):
            depth, point = probe_depth(host.data, source.interior, motion, tolerance)
            if not np.isfinite(depth) or depth <= tolerance + ROUNDING_MM:
                depth, point = surface_depth(host.data, source.data, motion, tolerance, witness_only=True)
            if depth > tolerance + ROUNDING_MM:
                at = point if host is fixed else turn_point(point, transform)
                return depth, at, endpoint, samples, None

    def assess(interval):
        lo, hi = interval
        mid = (lo + hi) / 2.
        half_span = (hi - lo) / 2.
        reserve = half_span * travel
        transform = path.transform(mid)
        inverse = inverse_rigid(transform)
        if not may_cross(fixed.data, moving.data, transform, reserve + ROUNDING_MM,
                         half_span * path.shift, half_span * angular_travel,
                         axis, origin, half_span * angle,
                         reserve <= 5 * tolerance, fixed.annulus, moving.annulus):
            if (outside_components(fixed, moving, transform) and
                    outside_components(moving, fixed, inverse)):
                return "clear", mid, None, None
        limit = tolerance - reserve
        if reserve <= tolerance * .55:
            uncertain = False
            for host, source, motion in ((fixed, moving, transform), (moving, fixed, inverse)):
                for query, geometry in ((probe_depth, source.interior), (surface_depth, source.data)):
                    depth, point = query(host.data, geometry, motion, limit)
                    if not np.isfinite(depth):
                        uncertain = True
                    elif depth > tolerance + ROUNDING_MM:
                        at = point if host is fixed else turn_point(point, transform)
                        return "hit", mid, depth, at
                    elif depth > limit + ROUNDING_MM:
                        uncertain = True
            if not uncertain:
                return "clear", mid, None, None
        if reserve < ROUNDING_MM or mid in (lo, hi):
            return "unresolved", mid, None, None
        return "split", mid, None, None

    context = ThreadPoolExecutor(max_workers=threads) if threads > 1 else nullcontext()
    with context as pool:
        while pending:
            # Retain breadth-first order so a shallow crossing near one end
            # cannot delay testing for a definite collision elsewhere.
            batch = [pending.popleft() for _ in range(min(threads, len(pending)))]
            results = pool.map(assess, batch) if pool is not None else map(assess, batch)
            for (lo, hi), (state, mid, depth, at) in zip(batch, results):
                samples += 1
                if state == "hit":
                    return depth, at, mid, samples, None
                if state == "split":
                    pending.extend(((lo, mid), (mid, hi)))
                elif state == "unresolved":
                    unresolved = mid
    if unresolved is not None:
        return None, None, unresolved, samples, "triangle contact could not be resolved at floating-point precision"
    return 0., None, 0., samples, None


def stl_parts(path):
    """Read named, indexed STL bodies in their original millimetre coordinates."""
    root = path.resolve().parent
    spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.get("units") != "mm" or not isinstance(spec.get("stl"), dict) or not spec["stl"]:
        raise ValueError("the STL manifest must specify millimetres and named STL files")
    parts = {}
    for name, leaf in spec["stl"].items():
        if not name.strip() or not isinstance(leaf, str):
            raise ValueError("each STL needs a body name and a path")
        file = (root / leaf).resolve()
        if not file.is_relative_to(root) or file.suffix.lower() != ".stl":
            raise ValueError(f"{name}: the STL must be inside the manifest directory")
        mesh = trimesh.load_mesh(file, file_type="stl", process=False)
        vertices = np.asarray(mesh.vertices)
        if vertices.size == 0 or not np.isfinite(vertices).all():
            raise ValueError(f"{name}: expected a finite STL mesh")
        points, index = np.unique(vertices, axis=0, return_inverse=True)
        parts[name] = (points, index.reshape(-1)[mesh.faces])
    return parts


def write_pose(path, output, transforms):
    from workbench.part_edit_scene import EditScene

    scene = EditScene(path)
    originals = {index: scene.world(index) for index in scene.active()}
    posed = originals.copy()
    moving = set()
    basis = 1000 * to_glb(np.eye(3)).T
    for name, transform in transforms.items():
        index = scene.find(name)
        moving.add(index)
        world = np.eye(4)
        world[:3, :3] = basis @ transform[:3, :3] @ basis.T
        world[:3, 3] = to_glb(transform[:3, 3])
        posed[index] = world @ originals[index]
    for index, world in posed.items():
        parent = scene.parent(index)
        if index not in moving and parent not in moving:
            continue
        node = scene.nodes[index]
        for field in ("translation", "rotation", "scale"):
            node.pop(field, None)
        local = world if parent is None else np.linalg.solve(posed[parent], world)
        node["matrix"] = local.T.ravel().tolist()
    scene.write(output)


def check(path, plan, *, tolerance=.3, threads=1, progress=False, scene_only=False, pose=None):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("the tolerance must be positive")
    if not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    source = Path(path)
    stl = source.suffix.lower() == ".json"
    if pose is not None and (stl or len(plan.get("remove", ())) != 1):
        raise ValueError("exporting a pose needs a GLB and exactly one moving group")
    if stl:
        parts = stl_parts(source)
    else:
        model = Model(source, plan.get("parts", ()), scene_only=scene_only)
        parts = {n: (from_glb(p), f) for n, (p, f) in model.parts.items() if len(f)}
    if not parts:
        raise ValueError("the model has no named mesh")
    trees, meshes = {}, {}
    bounds = {name: (p.min(0), p.max(0)) for name, (p, _) in parts.items()}
    axes_by_name, face_axes_by_name = {}, {}

    def axes(name):
        if name not in axes_by_name:
            axes_by_name[name] = principal_axes(parts[name][0])
        return axes_by_name[name]

    def supports(name):
        if name not in face_axes_by_name:
            face_axes_by_name[name] = face_axes(parts[name])
        return face_axes_by_name[name]

    def end_clear(fixed, moving, path):
        end_pose = path.transform(1.)
        rotation = end_pose[:3, :3]
        directions = np.vstack((np.eye(3), axes(fixed), supports(fixed),
                                axes(moving) @ rotation.T, supports(moving) @ rotation.T))
        end = (parts[moving][0] @ rotation.T + end_pose[:3, 3]) @ directions.T
        stay = parts[fixed][0] @ directions.T
        return bool(((end.max(0) <= stay.min(0)) | (end.min(0) >= stay.max(0))).any())

    def mesh(name):
        if name not in meshes:
            p, f = parts[name]
            body = trimesh.Trimesh(vertices=p, faces=f, process=not stl)
            body.remove_unreferenced_vertices()
            if body.volume < 0:
                body.invert()
            meshes[name] = body
        return meshes[name]

    def tree(name):
        if name not in trees:
            trees[name] = TriangleTree(mesh(name), tolerance)
        return trees[name]

    def put(name, part):
        parts[name], bounds[name] = part, (part[0].min(0), part[0].max(0))
        for known in (trees, meshes, axes_by_name, face_axes_by_name):
            known.pop(name, None)

    @cache                      # asked for first where the part belongs, and a move does not change the answer
    def surface_problem(name):
        body = mesh(name)
        if not body.is_watertight:
            return bad_edges(name, body)
        if not body.is_winding_consistent:
            return f"{name} has inconsistent triangle winding"
        if body.volume <= 0:
            return f"{name} has no positive enclosed volume"
        return None

    issues, untested, checked, triangle_checks = [], [], [], []
    transforms = {}
    required = set(plan.get("parts", ()))
    left = set(parts)
    permanent = [set(joint) for joint in plan.get("permanent", ())]
    for name in sorted(required - left):
        issues.append({"part": name, "what": "required part is missing or fused"})
    for joint in permanent:
        if len(joint) < 2:
            raise ValueError("declare at least two names for a permanent joint")
        if missing := sorted(joint - left):
            issues.append({"parts": sorted(joint), "missing": missing, "what": "declared joint cannot be assessed"})
    for index, row in enumerate(plan.get("remove", ()), 1):
        names = set(row["parts"] if "parts" in row else [row["part"]])
        legs = Removal.legs(row)
        if not names:
            raise ValueError("a removal needs at least one part")
        if missing := sorted(names - left):
            issues.append({"step": index, "parts": missing, "what": "removal part is missing or already removed"})
            continue
        for joint in permanent:
            if joint & names and joint - names:
                issues.append({"step": index, "parts": sorted(joint), "what": "removal separates a declared permanent joint"})
        if progress:
            print(f"Removal {index}: {', '.join(sorted(names))}", file=sys.stderr, flush=True)
        rest = {name: parts[name] for name in names}
        for leg, path in enumerate(legs):
            step_of = {"move": leg + 1} if len(legs) > 1 else {}
            if leg:                     # the parts lie where the move before left them
                for name in names:
                    p, f = parts[name]
                    previous = legs[leg - 1].transform(1.)
                    put(name, (p @ previous[:3, :3].T + previous[:3, 3], f))
            axial_trees = {}
            frame = world = None
            local_path = path
            if path.axis is not None:
                frame, local_path = path.axial_frame()
                world = inverse_rigid(frame)

            def path_tree(name):
                if frame is None:
                    return tree(name)
                if name not in axial_trees:
                    body = mesh(name).copy()
                    body.apply_transform(frame)
                    axial_trees[name] = TriangleTree(body, tolerance, axial=True)
                return axial_trees[name]

            checked.append({"step": index, **step_of, "parts": sorted(names),
                            "motion": ("screw" if path.shift.any() else "hinge") if path.axis is not None else "translation"})
            shift_length = np.linalg.norm(path.shift)
            final = leg == len(legs) - 1
            trapped = "path ends inside the other part's projected bounds"
            for moving in sorted(names):
                if problem := surface_problem(moving):
                    untested.append({"step": index, **step_of, "parts": [moving], "why": problem})
                    continue
                bp = parts[moving][0]
                low, high, angular_travel = path.extent(bp)
                for fixed in sorted(left - names):
                    a_min, a_max = bounds[fixed]
                    if ((high <= a_min) | (low >= a_max)).any():
                        continue
                    ap = parts[fixed][0]
                    if path.axis is None:
                        directions = np.vstack((np.eye(3), path.shift / shift_length, axes(moving), axes(fixed)))
                        span = translation_span(path.shift, bp, ap, directions, tolerance)
                        # A long oblique joint may overlap in every box axis while
                        # its contact face separates both complete solids.
                        if span is not None:
                            span = translation_span(path.shift, bp, ap,
                                                    np.vstack((directions, supports(moving), supports(fixed))), tolerance)
                    else:
                        # Rotation does not alter a vertex's projection onto the
                        # screw axis. Axial slabs can prove separation or shorten the search.
                        span = translation_span(path.shift, bp, ap, path.axis[None, :], tolerance)
                    if span is None:
                        if final and not end_clear(fixed, moving, path):
                            untested.append({"step": index, **step_of, "parts": [moving, fixed],
                                             "why": trapped, "along_pct": 100.})
                        continue
                    problem = surface_problem(fixed)
                    if problem:
                        untested.append({"step": index, **step_of, "parts": [moving, fixed], "why": problem})
                        continue
                    if progress:
                        print(f"  Checking {moving} against {fixed}", file=sys.stderr, flush=True)
                    try:
                        maximum, at, position, samples, why = triangle_path(
                            path_tree(fixed), path_tree(moving), local_path,
                            span, angular_travel, tolerance, threads)
                        if at is not None and world is not None:
                            at = turn_point(at, world)
                    except (MemoryError, ValueError) as error:
                        untested.append({"step": index, **step_of, "parts": [moving, fixed],
                                         "why": str(error) or "triangle-tree query exhausted memory"})
                        continue
                    if not why and final and maximum <= tolerance and not end_clear(fixed, moving, path):
                        why, position = trapped, 1.
                    status = "not checked" if why else ("fail" if maximum > tolerance else "pass")
                    triangle_checks.append({"step": index, **step_of, "parts": [moving, fixed], "status": status,
                                            "samples": samples})
                    if why:
                        untested.append({"step": index, **step_of, "parts": [moving, fixed], "why": why,
                                         "along_pct": round(100 * position, 1)})
                    elif maximum > tolerance:
                        issues.append({"step": index, **step_of, "parts": [moving, fixed], "what": "collision",
                                       "at_mm": np.round(at, 2).tolist(), "along_pct": round(100 * position, 1),
                                       "depth_mm": round(maximum, 4)})
        if len(legs) > 1:
            for name, part in rest.items():
                put(name, part)
        if pose is not None:
            transform = np.eye(4)
            for leg in legs:
                transform = leg.transform(1.) @ transform
            transforms.update(dict.fromkeys(names, transform))
        left -= names
    for kind, rows in (("cavity", plan.get("cavities", ())), ("bore", plan.get("bores", ()))):
        for row in rows:
            name = row["part"]
            label = row["name"]
            if name not in parts:
                issues.append({"part": name, "feature": label, "what": f"{kind} carrier is missing"})
                continue
            problem = surface_problem(name)
            if problem:
                untested.append({"part": name, "feature": label, "why": problem})
                continue
            radius = float(row["radius_mm"])
            host = tree(name)
            try:
                if kind == "bore":
                    blocked = bore_clearance(host, row["from_mm"], row["to_mm"], radius, tolerance)
                else:
                    blocked = cavity_clearance(host, vector(row["at_mm"]), radius, tolerance)
            except (ImportError, MemoryError, ValueError) as error:
                untested.append({"part": name, "feature": label,
                                 "why": str(error) or "triangle-tree query exhausted memory"})
                continue
            if blocked is not None:
                what = "blocked or missing fastener bore" if kind == "bore" else "solid where a hollow is needed"
                issues.append({"part": name, "feature": label, "at_mm": np.round(blocked, 2).tolist(), "what": what})
            else:
                checked.append({"part": name, "feature": label, "kind": kind})
    stayed = set(plan.get("leave", ()))
    if missing := sorted(stayed - left):
        issues.append({"parts": missing, "what": "declared base parts are missing or removed"})
    for name in sorted(stayed & left):
        if (problem := surface_problem(name)) and not any(row["why"] == problem for row in untested):
            untested.append({"part": name, "why": problem})
    if unlisted := sorted(left - stayed):
        untested.append({"parts": unlisted, "why": "neither removed nor declared to stay"})
    status = "fail" if issues else ("not checked" if untested or not checked else "pass")
    if pose is not None and status == "pass":
        write_pose(source, pose, transforms)
    return {"status": status,
            **({"pose": str(pose)} if pose is not None and status == "pass" else {}),
            "tolerance_mm": tolerance, "issues": issues, "not_checked": untested,
            "checked": checked, "triangle_checks": triangle_checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="GLB or a JSON manifest of named STL files in millimetres")
    parser.add_argument("plan")
    parser.add_argument("--tolerance-mm", type=float, default=.3)
    parser.add_argument("--threads", type=int, default=1, help="parallel motion intervals")
    parser.add_argument("--progress", action="store_true", help="print active removal steps and part pairs to stderr")
    parser.add_argument("--pose", type=Path, help="export the checked cleared position as a GLB")
    args = parser.parse_args()
    try:
        result = check(args.model, json.loads(Path(args.plan).read_text()), tolerance=args.tolerance_mm,
                       threads=args.threads, progress=args.progress, pose=args.pose)
    except (OSError, ValueError, KeyError) as error:
        result = {"status": "not checked", "why": str(error)}
    print(json.dumps(result))
    return {"pass": 0, "fail": 1, "not checked": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())

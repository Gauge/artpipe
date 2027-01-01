"""Solid repair, keyed planar joints and drained wall offsets."""

from dataclasses import dataclass, field
from itertools import combinations
import json
from pathlib import Path
import tempfile

import manifold3d as mf
import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from paths import publish_new
from workbench.printprep_geometry import (
    EPS, VOLUME_EPS, bound_distance, canonical, check_solid, closed_components, creases, from_solid,
    intersections, ray_features, shell_meshes, significant, to_solid, topology, union,
)
from workbench.triangle_tree import TriangleTree, inside, nearest, nearest_squared, signed_depth


@dataclass
class Job:
    pieces: dict
    reference: mf.Manifold
    settings: dict
    history: dict
    regions: dict
    fills: list = field(default_factory=list)
    joints: list = field(default_factory=list)
    hollows: dict = field(default_factory=dict)

    def save(self, path):
        meshes = [self.reference, *self.pieces.values(), *self.fills]
        meta = {"format": 1, "units": "millimeter", "names": list(self.pieces),
                "settings": self.settings, "history": self.history, "regions": self.regions,
                "joints": self.joints, "hollows": self.hollows, "fills": len(self.fills)}
        arrays = {}
        for i, mesh in enumerate(meshes):
            raw = mesh.to_mesh64()
            arrays[f"v{i}"], arrays[f"f{i}"] = raw.vert_properties[:, :3], raw.tri_verts
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".printprep-", delete=False)
        pending = Path(tmp.name)
        try:
            with tmp:
                np.savez_compressed(tmp, meta=json.dumps(meta, allow_nan=False), **arrays)
            try:
                publish_new(pending, path)
            except FileExistsError as error:
                raise ValueError(f"bundle already exists at {path}; choose a new output") from error
        finally:
            pending.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            meta = json.loads(str(saved["meta"]))
            if meta.get("format") != 1 or meta.get("units") != "millimeter":
                raise ValueError("expected a millimetre print-preparation bundle")
            names = meta["names"]
            if not names or len(set(names)) != len(names):
                raise ValueError("bundle needs uniquely named pieces")
            meshes = []
            for i in range(1 + len(names) + meta["fills"]):
                raw = mf.Mesh64(saved[f"v{i}"], saved[f"f{i}"])
                meshes.append(check_solid(mf.Manifold(raw), f"bundle mesh {i}"))
        return cls(dict(zip(names, meshes[1:])), meshes[0], meta["settings"], meta["history"],
                   meta["regions"], meshes[1 + len(names):], meta["joints"], meta["hollows"])


def repaired_parts(meshes, *, patch_mm, distance_mm, repair_mm=None, crossing_python=None):
    """Do local topology edits, then convert each closed surface to an exact operand."""
    parts, changes = {}, {}
    for name, original in meshes.items():
        mesh = original.copy()
        initial = topology(mesh)
        if (initial["degenerate_faces"] and not initial["duplicate_faces"] and mesh.is_volume
                and initial["edge_connected_shells"] == 1):
            # A closed input may contain a collinear connector triangle. Let
            # the manifold constructor tidy the fan before deleting a face
            # and mistakenly opening its boundary.
            normalized = from_solid(to_solid(mesh, name))
            if (normalized.is_volume and
                    all(bound_distance(a, b, distance_mm)["passed"]
                        for a, b in [(mesh, normalized), (normalized, mesh)])):
                mesh = normalized
        mesh.update_faces((mesh.area_faces > 1e-15) & mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        if not len(mesh.faces):
            raise ValueError(f"{name} has no usable triangles")
        if not mesh.is_watertight:
            boundary = topology(mesh)
            if boundary["nonmanifold_edges"]:
                raise ValueError(f"{name} has nonmanifold edges; repair them in the source")
            spans = boundary["boundary_diameters_mm"]
            if (not patch_mm or not spans or len(spans) != boundary["simple_boundary_loops"]
                    or any(span is None or span > patch_mm for span in spans)):
                raise ValueError(f"{name} has {boundary['open_edges']} open edges; repair in the source "
                                 "or allow bounded triangle/quad caps with --patch-holes-mm")
            if not trimesh.repair.fill_holes(mesh) or not mesh.is_watertight:
                raise ValueError(f"{name} has open edges that cannot be capped safely")
        if not mesh.is_winding_consistent:
            trimesh.repair.fix_winding(mesh)
        shells = {}
        for i, shell in enumerate(shell_meshes(mesh)):
            if not shell.is_watertight or not shell.is_winding_consistent or abs(shell.volume) <= VOLUME_EPS:
                raise ValueError(f"{name} shell {i + 1} is open, non-orientable, or has zero volume")
            shells[str(i + 1)] = shell
        if not shells:
            raise ValueError(f"{name} has no closed shells")
        faults = {row["parts"][0]: row for row in intersections(shells)
                  if row["parts"][0] == row["parts"][1] and (row["crossings"] or row["surface_overlaps"])}
        positive, negative = [], []
        crossed, repairs = [], []
        for index, shell in shells.items():
            outward = shell.volume > 0
            if not outward:
                shell.invert()
            if index in faults:
                crossed.append((index, shell, outward))
                continue
            solid = to_solid(shell, f"{name} shell {index}")
            converted = from_solid(solid)
            # Constructors normally keep every exterior point, but can remove degenerate slivers.
            for a, b in [(shell, converted), (converted, shell)]:
                if not bound_distance(a, b, distance_mm)["passed"]:
                    raise ValueError(f"{name} shell {index} changes shape beyond {distance_mm:g} mm")
            (positive if outward else negative).append(solid)
        if len(positive) > 1:
            positive = [check_solid(union(positive), f"{name} exact shell union")]
        for index, shell, outward in crossed:
            from workbench.printprep_repair import repair_crossed_shell

            solid, record = repair_crossed_shell(shell, f"{name} shell {index}", repair_mm or distance_mm, crossing_python)
            repairs.append({"shell": int(index), **faults[index], **record})
            (positive if outward else negative).append(solid)
        reversed_shells = 0
        for cavity in negative:
            candidates = sorted(range(len(positive)), key=lambda i: positive[i].volume())
            for i in candidates:
                # Preserve intentionally inward nested boundaries, rather than infilling a void.
                if not significant(cavity - positive[i]):
                    positive[i] = check_solid(positive[i] - cavity, name)
                    break
            else:
                positive.append(cavity)
                reversed_shells += 1
        parts[name] = check_solid(union(positive), name)
        changes[name] = {"open_edges_before": initial["open_edges"],
                         "winding_conflicts_before": initial["winding_conflicts"],
                         "degenerates_removed": initial["degenerate_faces"],
                         "duplicate_faces": initial["duplicate_faces"],
                         "cap_spans_mm": initial["boundary_diameters_mm"] if initial["open_edges"] else [],
                         "outward_reversals": reversed_shells,
                         "input_shells": len(shells), "crossing_repairs": repairs}
    return parts, changes


def solidify(meshes, scale, settings, *, groups, patch_mm, distance_mm, name, repair_mm=None, crossing_python=None):
    if patch_mm > distance_mm:
        raise ValueError("the allowed cap span must fit inside the assembly distance limit")
    automatic = groups is None
    if automatic:
        groups = {next(iter(meshes)) if len(meshes) == 1 else name: list(meshes)}
    listed = [part for members in groups.values() for part in members]
    if not groups or any(not members for members in groups.values()) or sorted(listed) != sorted(meshes):
        raise ValueError("group map must use each input part exactly once in a nonempty group")
    solids, changes = repaired_parts(meshes, patch_mm=patch_mm, distance_mm=distance_mm, repair_mm=repair_mm,
                                     crossing_python=crossing_python)
    reference = check_solid(union(solids.values()), "assembled source")
    pieces, membership, contributors = {}, {}, {}
    for group, members in groups.items():
        stock = check_solid(union(solids[part] for part in members), group)
        bodies, _ = closed_components(stock, group)
        bodies.sort(key=lambda body: (-body.volume(), body.bounding_box()))
        membership[group] = []
        for i, body in enumerate(bodies, 1):
            sources = members if len(bodies) == 1 else [
                part for part in members if significant(body ^ solids[part])
            ]
            key = group if len(bodies) == 1 else f"{group}--{i:02d}"
            if automatic and len(bodies) > 1 and len(sources) == 1:
                key = sources[0] if sources[0] not in pieces else f"{sources[0]}--{i:02d}"
            if key in pieces:
                raise ValueError(f"piece name is ambiguous: {key}")
            membership[group].append(key)
            contributors[key] = sources
            pieces[key] = body
    for (a, first), (b, second) in combinations(pieces.items(), 2):
        if significant(first ^ second):
            raise ValueError(f"groups intersect in the assembly: {a}, {b}; union them or cut a joint")
    return Job(pieces, reference, settings,
               {"normalization": scale, "repairs": changes, "groups": membership,
                "source_groups": groups, "source_parts_by_piece": contributors, "assembly_limit_mm": distance_mm,
                "crossing_repair_limit_mm": repair_mm or distance_mm},
               {name: mesh.bounds.tolist() for name, mesh in meshes.items()})


def axes(normal):
    n = np.asarray(normal, dtype=float)
    if n.shape != (3,) or not np.isfinite(n).all() or np.linalg.norm(n) < EPS:
        raise ValueError("cut normal must be a nonzero finite vector")
    n /= np.linalg.norm(n)
    u = np.cross(np.eye(3)[np.argmin(np.abs(n))], n)
    u /= np.linalg.norm(u)
    return np.column_stack((u, np.cross(n, u), n))


def prism(section, start, stop, basis, centre):
    if stop - start <= EPS:
        raise ValueError("prism needs positive length")
    return section.extrude(stop - start).transform(
        np.column_stack((basis, centre + basis[:, 2] * start)),
    )


def profile(radius):
    # A scalene keyed contour with an unequal cutaway and no rotational symmetry.
    polygon = np.array([[-1.0, -0.58], [0.94, -0.58], [0.82, 0.45],
                        [-0.30, 0.92], [-0.73, 0.31]]) * radius
    return mf.CrossSection([polygon])


def keyed_angle(peg, socket, radius):
    """Bound which rotations can enter even if the peg is translated sideways.

    The allowed translation set is the intersection of the socket's inward
    half planes shifted by directional support of the rotated peg.
    """
    plug, hole = peg.to_polygons()[0], socket.to_polygons()[0]
    normal = np.roll(hole, -1, axis=0) - hole
    normal = normal[:, [1, 0]] * [1, -1]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    support = (normal * hole).sum(axis=1)
    first, second = np.triu_indices(len(normal), 1)
    planes = np.stack((normal[first], normal[second]), axis=1)
    use = np.abs(np.linalg.det(planes)) > 1e-10
    first, second, inverse = first[use], second[use], np.linalg.inv(planes[use])
    angles = np.arange(-180, 180)
    rads = np.radians(angles)
    rotations = np.stack((np.cos(rads), -np.sin(rads), np.sin(rads), np.cos(rads)), axis=1).reshape(-1, 2, 2)
    rotated = plug @ rotations.transpose(0, 2, 1)
    # At half-degree spacing the support can move no farther than this inflation.
    pad = np.linalg.norm(plug, axis=1).max() * np.radians(0.5) + EPS
    slack = support - (rotated @ normal.T).max(axis=1) + pad
    candidates = np.einsum("kij,akj->aki", inverse, slack[:, np.stack((first, second), axis=1)])
    viable = np.all(candidates @ normal.T <= slack[:, None, :] + EPS, axis=2).any(axis=1)
    allowed = np.abs(angles[viable])
    if not len(allowed) or allowed.max() >= 30:
        raise ValueError("play is too large for this key width; an alternate yaw may fit")
    return float(allowed.max() + 0.5)


def box_corner_projections(bounds, basis):
    bounds = np.asarray(bounds)
    i = np.array([[a, b, c] for a in range(2) for b in range(2) for c in range(2)])
    return bounds[i, np.arange(3)] @ basis


def cut_candidates(solid, regions, mode, joint, normal, offset):
    if mode == "plane":
        yield axes(normal), offset, "specified plane", None
        return
    lo, hi = np.reshape(solid.bounding_box(), (2, 3))
    seams = []
    names = list(regions)
    for a, b in ([tuple(joint)] if joint else combinations(names, 2)):
        bounds_a, bounds_b = np.asarray(regions[a]), np.asarray(regions[b])
        overlap = np.minimum(bounds_a[1], bounds_b[1]) - np.maximum(bounds_a[0], bounds_b[0])
        separation = bounds_b.mean(0) - bounds_a.mean(0)
        for i in np.argsort(-abs(separation)):
            lateral = np.arange(3) != i
            if np.min(overlap[lateral]) <= 0 or overlap[i] < -EPS:
                continue
            width = min(bounds_a[1, i] - bounds_a[0, i], bounds_b[1, i] - bounds_b[0, i])
            if width <= EPS or overlap[i] / width > 0.65:
                continue
            bounds = sorted((bounds_a, bounds_b), key=lambda row: row[:, i].mean())
            at = (bounds[0][1, i] + bounds[1][0, i]) / 2
            if lo[i] < at < hi[i]:
                seams.append((overlap[i]/width, i, at, [a, b]))
    for _, i, at, parts in sorted(seams)[:24]:
        yield axes(np.eye(3)[i]), float(at), "named joint", parts
    if joint:
        return
    # Prefer lower/rear cuts and lower section area: a geometric proxy for a concealed seam.
    fallback = []
    fractions = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    for i in (2, 1, 0):
        basis = axes(np.eye(3)[i])
        local = solid.transform(np.column_stack((basis.T, np.zeros(3))))
        for fraction in fractions:
            at = float(lo[i] + fraction * (hi[i] - lo[i]))
            section = local.slice(at)
            if not section.is_empty():
                bias = 1 + 0.45 * (fraction if i == 2 else 1 - fraction if i == 1 else 1)
                fallback.append((section.area() * bias, i, at, basis))
    for _, _, at, basis in sorted(fallback, key=lambda row: row[:3]):
        yield basis, at, "small section with underside/rear preference", None


def anchor_sites(section, radius):
    inner = section.offset(-radius, mf.JoinType.Round, circular_segments=24)
    if inner.is_empty():
        return
    lo_x, lo_y, hi_x, hi_y = inner.bounds()
    mid = np.array([(lo_x + hi_x) / 2, (lo_y + hi_y) / 2])
    yield mid
    for contour in inner.to_polygons():
        yield contour.mean(axis=0)
    # Rings as well as filled disks can take a peg, so try the full cross section.
    lattice = np.stack(np.meshgrid(np.linspace(lo_x, hi_x, 13), np.linspace(lo_y, hi_y, 13)), -1).reshape(-1, 2)
    for index in np.argsort(np.linalg.norm(lattice - mid, axis=1), kind="stable"):
        yield lattice[index]


def joint_geometry(record):
    basis, centre = np.asarray(record["basis"]), np.asarray(record["centre_mm"])
    radius, depth, play = (record[key] for key in ("radius_mm", "depth_mm", "play_mm"))
    root = record["root_mm"]
    keep = record["keep_mm"]
    peg = profile(radius)
    socket = peg.offset(play, mf.JoinType.Miter, 4.0)
    cap = peg.offset(play + keep, mf.JoinType.Miter, 4.0)
    pin = prism(peg, -root, depth, basis, centre)
    opening = prism(socket, -root, depth + play, basis, centre)
    reserve = prism(cap, -root - keep, depth + play + keep, basis, centre)
    return pin, opening, reserve


def try_joint(solid, basis, at, radius, depth, play, keep, anchor):
    normal = basis[:, 2]
    receiver, donor = solid.split_by_plane(tuple(normal), at)
    if receiver.is_empty() or donor.is_empty() or any(len(closed_components(s, "cut")[0]) != 1
                                                      for s in (receiver, donor)):
        raise ValueError("cut does not leave one connected body on each side")
    local = solid.transform(np.column_stack((basis.T, np.zeros(3))))
    section = local.slice(at)
    root = min(depth / 2, radius)
    peg = profile(radius)
    socket = peg.offset(play, mf.JoinType.Miter, 4.0)
    angle = keyed_angle(peg, socket, radius)
    sites = [np.asarray(anchor) @ basis[:, :2]] if anchor is not None else anchor_sites(section, radius)
    for site in sites:
        centre = basis @ np.r_[site, at]
        row = {"basis": basis.tolist(), "centre_mm": centre.tolist(), "radius_mm": radius,
               "depth_mm": depth, "play_mm": play, "keep_mm": keep, "root_mm": root,
               "possible_yaw_within_degrees": angle, "section_mm2": section.area()}
        pin, opening, reserve = joint_geometry(row)
        # If a keep-out envelope is inside the uncut part, the pin is anchored and
        # there is stock outside and past the socket. The socket overhangs the
        # cut plane, so the full exposed peg sweep is contained in its extrusion.
        if significant(reserve - solid):
            continue
        lower, upper = (check_solid(donor + pin, "peg side"),
                        check_solid(receiver - opening, "socket side"))
        if significant(lower ^ upper):
            continue
        removed = (opening ^ receiver) - pin
        return lower, upper, row, removed
    raise ValueError("no seam location contains the key, socket and minimum wall envelope")


def split(job, *, piece, mode, joint, normal, offset, radius, depth, play, anchor):
    piece = choose_piece(job, piece)
    if piece in job.hollows or any(piece in row["pieces"] for row in job.joints):
        raise ValueError("split an unkeyed solid piece before hollowing")
    if joint and (joint[0] == joint[1] or any(name not in job.regions for name in joint)):
        raise ValueError("name two distinct source parts for the requested joint")
    solid = job.pieces[piece]
    regions = job.regions
    for group, keys in job.history["groups"].items():
        if piece in keys:
            regions = {name: regions[name] for name in job.history["source_groups"][group]}
            break
    if joint and any(name not in regions for name in joint):
        raise ValueError("both source joint names must belong to this piece")
    for name in (f"{piece}--peg", f"{piece}--socket"):
        if name in job.pieces:
            raise ValueError(f"split would duplicate piece name {name}")
    keep = job.settings["min_wall_mm"]
    rejected = []
    for basis, at, reason, parts in cut_candidates(solid, regions, mode, joint, normal, offset):
        try:
            lower, upper, row, removed = try_joint(solid, basis, at, radius, depth, play, keep, anchor)
            for name, other in job.pieces.items():
                if name == piece:
                    continue
                if significant(other ^ (lower + upper)):
                    raise ValueError(f"joint intersects {name} in the assembled pose")
                if not independent_insertion(other, upper, row):
                    raise ValueError(f"cannot certify straight insertion past {name}")
        except ValueError as error:
            rejected.append(str(error))
            continue
        del job.pieces[piece]
        sides = [f"{piece}--peg", f"{piece}--socket"]
        job.pieces.update(zip(sides, (lower, upper)))
        row.update({"pieces": sides, "source_piece": piece, "offset_mm": at, "selection": reason,
                    "source_joint": parts, "rejected_candidates": len(rejected)})
        if significant(removed):
            job.fills.append(removed)
        job.joints.append(row)
        return job
    reasons = "; ".join(dict.fromkeys(rejected))
    raise ValueError("no checked keyed cut fits" + (f": {reasons}" if reasons else "; no candidate joint plane"))


def independent_insertion(other, receiver, row):
    """Conservatively rule out other pieces in the moving socket side's pulled-out envelope."""
    basis = np.asarray(row["basis"])
    moving = box_corner_projections(np.asarray(receiver.bounding_box()).reshape(2, 3), basis)
    fixed = box_corner_projections(np.asarray(other.bounding_box()).reshape(2, 3), basis)
    lo, hi = moving.min(0), moving.max(0)
    hi[2] += row["depth_mm"] + row["play_mm"]
    return bool(np.any(hi <= fixed.min(0) + EPS) or np.any(lo >= fixed.max(0) - EPS))


def choose_piece(job, piece):
    if piece is None:
        if len(job.pieces) != 1:
            raise ValueError("choose --piece from: " + ", ".join(job.pieces))
        return next(iter(job.pieces))
    if piece not in job.pieces:
        raise ValueError(f"unknown piece {piece}; choose from: " + ", ".join(job.pieces))
    return piece


def offset_cavity(solid, wall, step):
    outer = from_solid(solid)
    tree = TriangleTree(outer, EPS)
    lo, hi = outer.bounds
    if np.prod(np.ceil((hi - lo) / step) + 2) > 3_000_000:
        raise ValueError("offset exceeds the grid budget; use a larger --grid-mm or hollow smaller pieces")

    def signed(x, y, z):
        point = np.array([x, y, z])
        stack = np.empty(64, dtype=np.int64)
        squared, _, side = nearest(point, tree.data, stack, np.empty(64))
        distance = signed_depth(point, tree.data, squared, side, stack)
        return distance if np.isfinite(distance) else -np.sqrt(squared)

    # Maintain a margin so the polygonized surface can pass the full wall-distance check.
    cavity = mf.Manifold.level_set(signed, tuple(lo - step) + tuple(hi + step), step,
                                   level=wall + step / 2)
    if cavity.is_empty():
        raise ValueError("no cavity fits the requested wall and grid")
    return check_solid(cavity, "hollow cavity"), outer


def drain_tool(start, end, diameter):
    direction = end - start
    height = float(np.linalg.norm(direction))
    if height <= EPS:
        raise ValueError("drain endpoints must differ")
    basis = axes(direction)
    return mf.Manifold.cylinder(height, diameter / 2, circular_segments=48).transform(
        np.column_stack((basis, start)),
    )


def automatic_drains(outer, cavity, diameter):
    """Propose separated holes from below, over the widest cavity footprint."""
    inner = from_solid(cavity)
    lo, hi = inner.bounds
    x, y = np.meshgrid(np.linspace(lo[0], hi[0], 9)[1:-1], np.linspace(lo[1], hi[1], 9)[1:-1])
    origin = np.c_[x.ravel(), y.ravel(), np.full(x.size, outer.bounds[0, 2] - diameter)]
    directions = np.tile([0., 0., 1.], (len(origin), 1))
    hits, ids, _ = RayMeshIntersector(inner).intersects_location(origin, directions, multiple_hits=False)
    order = np.argsort(hits[:, 2], kind="stable")
    for i in order:
        yield {"from_mm": origin[ids[i]].tolist(),
               "to_mm": (hits[i] + [0, 0, diameter]).tolist(), "diameter_mm": diameter}


def hollow(job, *, piece, wall, step, drains, diameter):
    piece = choose_piece(job, piece)
    if piece in job.hollows:
        raise ValueError(f"{piece} is already hollowed")
    if job.settings["technology"] != "resin":
        raise ValueError("drained hollowing requires resin settings")
    if wall < job.settings["min_wall_mm"]:
        raise ValueError("hollow wall must meet the printer minimum")
    stock = job.pieces[piece]
    _, sealed = closed_components(stock, piece)
    if sealed:
        raise ValueError("the piece already contains a sealed void; open it in the source first")
    if step > wall / 2:
        raise ValueError("--grid-mm must be at most half --wall-mm")
    cavity, outer = offset_cavity(stock, wall, step)
    reserves = [joint_geometry(row)[2] for row in job.joints if piece in row["pieces"]]
    for reserve in reserves:
        cavity -= reserve
    cavity = canonical(cavity, "protected cavity")
    pockets, _ = closed_components(cavity, "protected cavity")
    pockets.sort(key=lambda body: body.volume(), reverse=True)
    cavity = pockets[0]
    kept_pockets = [pocket.volume() for pocket in pockets[1:]]
    wall_check = bound_distance(from_solid(cavity), outer, wall, lower=True)
    if not wall_check["passed"] or significant(cavity - stock):
        raise ValueError("offset cannot certify the requested wall to the original outer surface")

    used, tools = [], []
    candidates = drains if drains is not None else automatic_drains(outer, cavity, diameter)
    outside = TriangleTree(outer, EPS).data
    outer_ray = RayMeshIntersector(outer)
    inner_mesh = from_solid(cavity)
    inside_cavity = TriangleTree(inner_mesh, EPS).data
    minimum_drill = job.settings["min_drain_mm"]
    for row in candidates:
        start, end = [np.asarray(row[key], dtype=float) for key in ("from_mm", "to_mm")]
        width = float(row["diameter_mm"])
        if (start.shape != (3,) or end.shape != (3,) or not np.isfinite(np.r_[start, end, width]).all()
                or width * np.cos(np.pi/48) < minimum_drill):
            raise ValueError("each drain needs finite endpoints and a finished diameter at least min_drain_mm")
        tool = drain_tool(start, end, width)
        if (inside(start, outside) != 0 or inside(end, inside_cavity) != 1
                or any(significant(tool ^ reserved) for reserved in reserves)
                or any(tool.min_gap(other, wall) < job.settings["min_wall_mm"] - EPS for other in tools)):
            if drains is None:
                continue
            raise ValueError("drain must run from outside into the cavity and avoid other drains and joints")
        # The end discs must clear each side, and the wall tunnel must cross stock once.
        radius = width/2
        direction = end - start
        distance = np.linalg.norm(direction)
        direction /= distance
        hits, _, _ = outer_ray.intersects_location(start[None], direction[None], multiple_hits=True)
        entrances = hits[((hits - start) @ direction >= -EPS) & ((hits - start) @ direction <= distance + EPS)]
        if (nearest_squared(start, outside) < radius**2 or nearest_squared(end, inside_cavity) < radius**2
                or len(entrances) != 1 or len((stock ^ tool).decompose()) != 1 or not significant(tool ^ cavity)):
            if drains is None:
                continue
            raise ValueError("drain does not have a full bore from outside to cavity through one wall")
        used.append({**row, "entry_mm": entrances[0].tolist()})
        tools.append(tool)
        if drains is None and len(used) == 2:
            break
    if len(used) < 2:
        raise ValueError("two disjoint drain and vent bores must connect the cavity to the exterior")
    excavated = union([cavity, *tools])
    solid = canonical(stock - excavated, piece)
    # A sub-grid neck can collapse during boolean serialization. Keep any
    # resulting isolated pocket solid instead of publishing trapped resin.
    sealed_pockets = [part for part in solid.decompose() if part.volume() < -VOLUME_EPS]
    for pocket in sealed_pockets:
        skin = from_solid(pocket)
        skin.invert()
        plug = to_solid(skin, "sealed cavity plug")
        kept_pockets.append(plug.volume())
        excavated -= plug
    if sealed_pockets:
        solid = canonical(stock - excavated, piece)
    bodies, sealed = closed_components(solid, piece)
    if len(bodies) != 1 or sealed:
        raise ValueError("hollowing divided the piece or left a sealed cavity")
    removed = check_solid(stock ^ excavated, "designed hollow and bores")
    job.fills.append(removed)
    job.pieces[piece] = solid
    job.hollows[piece] = {"wall_mm": wall, "grid_mm": step, "minimum_distance_check": wall_check,
                          "drains": used, "material_removed_mm3": removed.volume(),
                          "isolated_offset_pockets_kept_solid_mm3": kept_pockets}
    return job


def verify(job):
    solids = list(job.pieces.values())
    limit = job.history["assembly_limit_mm"]
    per_piece = {}
    for name, solid in job.pieces.items():
        pieces, voids = closed_components(solid, name)
        mesh = from_solid(solid)
        if len(pieces) != 1 or not mesh.is_volume or solid.volume() <= VOLUME_EPS:
            raise ValueError(f"{name} is not a single closed, positive-volume body")
        if voids and job.settings["technology"] == "resin":
            raise ValueError(f"{name} has sealed cavities; open them before resin export")
        features = ray_features(mesh, job.settings["min_wall_mm"], job.settings["min_detail_mm"])
        features["close_creases"] = creases(mesh, job.settings["min_detail_mm"])
        per_piece[name] = {"closed": True, "volume_mm3": solid.volume(), "triangles": len(mesh.faces),
                           "sealed_cavities": voids, **features}
    for (a, first), (b, second) in combinations(job.pieces.items(), 2):
        lo, hi = np.reshape(first.bounding_box(), (2, 3))
        b_lo, b_hi = np.reshape(second.bounding_box(), (2, 3))
        if np.all(hi > b_lo) and np.all(b_hi > lo) and significant(first ^ second):
            raise ValueError(f"{a} and {b} intersect once assembled")
    if job.history.get("fit"):
        from workbench.printprep_fit import verify_subassemblies

        verify_subassemblies(job)
    joints = []
    for row in job.joints:
        lower, upper = (job.pieces[key] for key in row["pieces"])
        pin, opening, _ = joint_geometry(row)
        # The forward portion sweeps only through the constant section and then
        # clears the receiver. All remaining peg-side stock stays below the plane.
        basis, centre = np.asarray(row["basis"]), np.asarray(row["centre_mm"])
        normal = basis[:, 2]
        offset = float(centre @ normal)
        exposed = pin.trim_by_plane(tuple(normal), offset)
        beyond_peg = lower.trim_by_plane(tuple(normal), offset) - exposed
        below_socket = upper.trim_by_plane(tuple(-normal), -offset)
        if (significant(pin - lower) or significant(exposed - opening) or significant(opening ^ upper)
                or ("cut_id" not in row and (
                    significant(beyond_peg) or significant(below_socket)
                    or any(not independent_insertion(other, upper, row)
                           for name, other in job.pieces.items() if name not in row["pieces"])))):
            raise ValueError(f"{row['source_piece']} key no longer has a clear straight path")
        joints.append({**row, "straight_insertion_clear": True,
                       "socket_pull_direction": basis[:, 2].tolist(),
                       "separation_travel_mm": row["depth_mm"] + row["play_mm"]})
    reference = from_solid(job.reference)
    drains = [row for hollowed in job.hollows.values() for row in hollowed["drains"]]
    bore_plugs = [job.reference ^ drain_tool(np.asarray(row["from_mm"]), np.asarray(row["to_mm"]),
                                            row["diameter_mm"]) for row in drains]
    printed = union(solids)
    visible = bound_distance(reference, from_solid(union([printed, *bore_plugs])), limit)
    rebuilt_solid = check_solid(union([*solids, *job.fills]), "assembled and restored")
    # Restoring a touching boolean cutter can emit floating zero-volume
    # internal skins. They are absent from the material on both sides.
    surfaces = [from_solid(s) for s in rebuilt_solid.decompose() if abs(s.volume()) > VOLUME_EPS]
    rebuilt = trimesh.util.concatenate(surfaces)
    outward = bound_distance(reference, rebuilt, limit)
    inward = bound_distance(rebuilt, reference, limit)
    if not outward["passed"] or not inward["passed"] or not visible["passed"]:
        failed = next(row for row in (outward, inward, visible) if not row["passed"])
        raise ValueError(f"could not certify assembly within {limit:g} mm outside engineered edits "
                         f"at {failed['at_mm']}")
    return {"pieces": per_piece, "assembly": {"source_to_reconstructed_exterior": outward,
            "reconstructed_exterior_to_source": inward,
            "source_to_printed_surface_with_drain_bores_excluded": visible,
            "intentional_edits_restored_for_distance_check": len(job.fills),
            "volume_restored_mm3": sum(s.volume() for s in job.fills)},
            "joints": joints, "hollows": job.hollows, "preparation": job.history}

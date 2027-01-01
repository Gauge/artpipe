"""Edit the named parts of a static GLB using workbench millimetres (Z up)."""

import argparse
from copy import deepcopy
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

from workbench.part_edit_scene import EditScene, Batch, frame, points_mm, unit
from workbench.part_edit_solid import (
    Body,
    Swatch,
    clone_box,
    form,
    material_shells,
    shell_faces,
    validate_solid,
    welded,
    whole,
)


def document(path):
    if path is None:
        return {}, Path.cwd()
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("the edit specification must be a JSON object")
    return data, path.resolve().parent


def connected(count, pairs):
    rows = np.asarray(pairs, dtype=int).reshape(-1, 2)
    graph = coo_matrix(
        (np.ones(len(rows)), (rows[:, 0], rows[:, 1])), shape=(count, count)
    )
    return connected_components(graph, directed=False)[1]


def connections(faces):
    """Welded edges, grouped with their original triangle and count."""
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    triangles = np.repeat(np.arange(len(faces)), 3)
    unique, inverse, counts = np.unique(
        edges, axis=0, return_inverse=True, return_counts=True
    )
    order = triangles[np.argsort(inverse.reshape(-1), kind="stable")]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    pairs = np.stack(
        (order[starts[counts == 2]], order[starts[counts == 2] + 1]), axis=1
    )
    return unique, counts, pairs


def subbatches(batches, rows):
    picked, start = [], 0
    for batch in batches:
        stop = start + len(batch.points)
        selected = rows[(rows >= start) & (rows < stop)] - start
        if len(selected):
            picked.append(batch.take(selected))
        start = stop
    return picked


def describe(name, batches):
    triangles = np.concatenate([b.points for b in batches])
    solid = whole(triangles)
    return {
        "part": name,
        "triangles": int(len(triangles)),
        "closed": bool(solid.is_volume),
        "bounds_mm": np.round(solid.bounds, 5).tolist(),
        "volume_mm3": round(float(solid.volume), 7),
    }


def loose_parts(batches):
    triangles = np.concatenate([b.points for b in batches])
    _, faces = welded(triangles)
    _, counts, pairs = connections(faces)
    if np.any(counts > 2):
        raise ValueError(
            "loose-piece split found a shared non-manifold edge; choose a closed cut instead"
        )
    labels = connected(len(faces), pairs)
    pieces = [
        subbatches(batches, np.flatnonzero(labels == i)) for i in np.unique(labels)
    ]
    return sorted(
        pieces,
        key=lambda rows: tuple(
            np.concatenate([b.points for b in rows]).min(axis=(0, 1))
        ),
    )


def propose(batches, by, angle, plane_tolerance):
    if not np.isfinite([angle, plane_tolerance]).all() or not (
        0 < angle < 180 and plane_tolerance >= 0
    ):
        raise ValueError(
            "give a crease angle between 0 and 180 and a nonnegative planar tolerance"
        )
    triangles = np.concatenate([b.points for b in batches])
    points, faces = welded(triangles)
    edges, counts, pairs = connections(faces)
    if by == "material":
        material = np.concatenate(
            [
                np.full(len(b.points), -1 if b.material is None else b.material)
                for b in batches
            ]
        )
        candidate = material[pairs[:, 0]] != material[pairs[:, 1]]
    else:
        norms = unit(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            )
        )
        candidate = (norms[pairs[:, 0]] * norms[pairs[:, 1]]).sum(axis=1) < np.cos(
            np.deg2rad(angle)
        )
    seams = edges[counts == 2][candidate]
    notes = []
    if np.any(counts != 2):
        notes.append(
            "the input has boundary or non-manifold edges; repair its shell before making solid cuts"
        )
    if not len(seams):
        return [], notes + ["no matching shared edges"]
    ids, local, degree = np.unique(seams, return_inverse=True, return_counts=True)
    labels = connected(len(ids), local.reshape(-1, 2))
    output = []
    for i in np.unique(labels):
        nodes = labels == i
        v = points[ids[nodes]]
        item = {
            "id": len(output) + 1,
            "vertices": int(len(v)),
            "closed": bool(np.all(degree[nodes] == 2)),
            "at": np.round(v.mean(axis=0), 6).tolist(),
        }
        if not item["closed"] or len(v) < 3:
            item["reason"] = "boundary is open or branches"
        else:
            normal = np.linalg.svd(v - v.mean(axis=0), full_matrices=False)[2][-1]
            normal *= np.sign(normal[np.argmax(abs(normal))])
            deviation = float(abs((v - v.mean(axis=0)) @ normal).max())
            item["planar_error_mm"] = round(deviation, 6)
            if deviation > plane_tolerance:
                item["reason"] = "seam is nonplanar; choose a closed cutter"
            else:
                item["normal"] = normal.tolist()
        output.append(item)
    return output, notes


def cutter_from_asset(scene, folder):
    def load(row):
        path = (folder / row["path"]).resolve()
        other = EditScene(path)
        node = other.find(row.get("part"))
        return np.concatenate([b.points for b in other.geometry(node)])

    return load


def patch(scene, name, stock, folder):
    index = scene.find(name)
    batches = scene.geometry(index)
    clones = [row for row in stock if "clone_offset" in row.get("appearance", {})]
    if any(row["mode"] != "reveal" for row in clones):
        raise ValueError("clone_offset belongs to a reveal")
    pixels = sum(clone_box(scene, batches, row) for row in clones)
    stock = [row for row in stock if row not in clones]
    if not stock:
        inspected = describe(name, batches)
        if not inspected["closed"]:
            raise ValueError(
                f"revealed host {name!r} is open; supply an explicit repair"
            )
        scene.set_mesh(index, batches)
        return inspected | {
            "volume_change_mm3": 0,
            "continued_triangles": 0,
            "continued_texels": pixels,
            "notes": ["cloned from adjacent material in the original UVs"],
        }
    body = Body(name, batches)
    original_volume = body.solid.volume()
    loader = cutter_from_asset(scene, folder)
    reveals = []
    for row in stock:
        mode = row["mode"]
        if mode == "reveal":
            reveals.append(form(row["shape"], loader))
        elif mode == "cut":
            body.solid = validate_solid(
                body.solid - form(row["shape"], loader), f"cut in {name}"
            )
        elif mode == "fill":
            plug = form(row["shape"], loader)
            body.solid = validate_solid(body.solid + plug, f"healed {name}")
        else:
            raise ValueError("edit mode must be cut, fill or reveal")
    pieces = [(body.solid, False, set())]
    for region in reveals:
        revised = []
        for whole_piece, repaint, hidden in pieces:
            if repaint:
                revised.append((whole_piece, repaint, hidden))
                continue
            crop, rest = whole_piece.split(region)
            if crop.is_empty():
                revised.append((whole_piece, False, hidden))
            elif rest.is_empty():
                revised.append((whole_piece, True, hidden))
            else:
                mask = hidden | {region.original_id()}
                revised.extend(((rest, False, mask), (crop, True, mask)))
        pieces = revised
    appearances = [row["appearance"] for row in stock if "appearance" in row]
    appearance = appearances[0] if appearances else {}
    if any(row != appearance for row in appearances):
        raise ValueError(
            f"give one common donor texture frame for {name!r} in this edit"
        )
    swatch = Swatch(
        scene,
        batches,
        appearance.get("donor"),
        appearance.get("grain"),
        appearance.get("normal"),
        project_uv=appearance.get("project_uv", False),
    )
    output, new = body.output(pieces, swatch)
    scene.set_mesh(index, output)
    row = describe(name, output)
    row.update(
        volume_change_mm3=round(body.solid.volume() - original_volume, 7),
        continued_triangles=new,
        continued_texels=pixels,
        notes=swatch.notes,
    )
    if reveals and new == 0:
        row["notes"].append("the chosen reveal does not reach a surviving surface")
    return row


def edits(scene, rows, folder):
    groups = {}
    for row in rows:
        groups.setdefault(row["part"], []).append(row)
    return [patch(scene, name, stock, folder) for name, stock in groups.items()]


def placement(args, scene, settings):
    joints = scene.doc.get("extras", {}).get("part_edit_joints", {}) | settings.get(
        "joints", {}
    )
    if args.joint and args.joint not in joints:
        raise ValueError(f"unknown joint {args.joint!r}; available: {list(joints)}")
    joint = joints.get(args.joint, {})
    source = joint.get("source", {}) | settings.get("source", {})
    position = args.at if args.at is not None else joint.get("at")
    direction = args.axis if args.axis is not None else joint.get("axis")
    if (position is None) != (direction is None):
        raise ValueError("give both the joint position and its outward direction")
    scale = args.scale if args.scale is not None else joint.get("scale", 1.0)
    if args.scale is None and "diameter_mm" in joint and "diameter_mm" in source:
        a, b = float(joint["diameter_mm"]), float(source["diameter_mm"])
        if not np.isfinite([a, b]).all() or min(a, b) <= 0:
            raise ValueError("joint and donor diameters must be finite and positive")
        scale = a / b
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("part scale must be positive")
    if position is None:
        if scale != 1.0:
            raise ValueError(
                "a scaled part needs an explicit destination and donor frame"
            )
        return np.eye(3), np.zeros(3), np.zeros(3), scale, joint, None
    turn = (
        frame(direction, joint.get("up"))
        @ frame(source.get("axis", [0, 0, 1]), source.get("up")).T
    )
    return (
        turn,
        points_mm(position, "joint position"),
        points_mm(source.get("at", [0, 0, 0]), "donor origin"),
        scale,
        joint,
        direction,
    )


def mating(name, body, at, axis, spec):
    if spec.get("kind") != "pin" or not body or at is None or axis is None:
        raise ValueError(
            "pin mating needs a receiver body and a named or explicit joint frame"
        )
    radius, depth, engagement, clearance = (
        float(spec[key]) for key in ("radius", "depth", "engagement", "clearance")
    )
    if (
        not np.isfinite([radius, depth, engagement, clearance]).all()
        or min(radius, depth, engagement, clearance) <= 0
    ):
        raise ValueError(
            "pin radius, depth, engagement and radial clearance must be positive"
        )
    axis = unit(points_mm(axis, "pin axis"))
    stock = {
        "kind": "cylinder",
        "at": (at + axis * ((engagement - depth) / 2)).tolist(),
        "axis": axis.tolist(),
        "length": depth + engagement,
        "radius": radius,
    }
    socket = stock | {
        "radius": radius + clearance,
        "length": depth + engagement + 2 * clearance,
    }
    return [
        {"part": name, "mode": "fill", "shape": stock},
        {"part": body, "mode": "cut", "shape": socket},
    ]


def insert(args, scene, spec, folder):
    donor = EditScene(args.donor)
    donor_index = donor.find(args.donor_part)
    turn, at, source, scale, joint, axis = placement(args, scene, spec)
    if args.command == "replace":
        index = scene.find(args.part)
        name = args.part
        if args.parent is not None:
            raise ValueError("a replacement preserves the existing parent")
    else:
        name = args.part or donor.nodes[donor_index].get("name")
        parent = args.parent or joint.get("parent")
        index = scene.add_node(
            name, None if parent is None else scene.find(parent, mesh=False)
        )
    result = []
    for surface in donor.geometry(donor_index):
        geometry = ((surface.points - source) * scale) @ turn.T + at
        attrs = dict(surface.attrs)
        if "NORMAL" in attrs:
            attrs["NORMAL"] = attrs["NORMAL"] @ turn.T
        if "TANGENT" in attrs:
            tangent = attrs["TANGENT"]
            attrs["TANGENT"] = np.concatenate(
                (tangent[..., :3] @ turn.T, tangent[..., 3:]), axis=-1
            )
        result.append(
            Batch(geometry, attrs, scene.import_material(donor, surface.material))
        )
    solid = describe(name, result)
    if not solid["closed"]:
        raise ValueError(f"donor part {name!r} must be a closed solid")
    fit = None
    if args.command == "replace":
        old = np.asarray(describe(name, scene.geometry(index))["bounds_mm"])
        donor_bounds = np.asarray(solid["bounds_mm"])
        if args.fit_bounds:
            if args.joint or args.at is not None or args.axis is not None or args.scale is not None:
                raise ValueError("fit_bounds uses the two world bounds without a joint frame or scale")
            donor_span, target_span = np.diff(donor_bounds, axis=0)[0], np.diff(old, axis=0)[0]
            if np.any(donor_span <= 0) or np.any(target_span <= 0):
                raise ValueError("fitting bounds needs three positive dimensions on both parts")
            ratio = target_span / donor_span
            for batch in result:
                batch.points = (batch.points - donor_bounds[0]) * ratio + old[0]
                if "NORMAL" in batch.attrs:
                    batch.attrs["NORMAL"] = unit(batch.attrs["NORMAL"] / ratio)
                if "TANGENT" in batch.attrs:
                    tangent = batch.attrs["TANGENT"]
                    batch.attrs["TANGENT"] = np.concatenate((unit(tangent[..., :3] * ratio), tangent[..., 3:]), axis=-1)
            solid = describe(name, result)
        delta = float(np.max(np.abs(np.asarray(solid["bounds_mm"]) - old)))
        fit = {"status": "pass" if delta <= .3 else "not checked", "check": "original bounds",
               "max_difference_mm": delta, "tolerance_mm": .3}
        if delta > .3:
            fit["why"] = "The replacement differs from the original part bounds. Its mating geometry has not been checked."
    scene.set_mesh(index, result)
    operations = list(spec.get("edits", []))
    match = joint.get("mate", spec.get("mate"))
    if match:
        operations = (
            mating(name, match.get("body", joint.get("parent")), at, axis, match)
            + operations
        )
    touched = edits(scene, operations, folder)
    if match:
        receiver = match.get("body", joint.get("parent"))
        if not any(
            row["part"] == receiver and row["volume_change_mm3"] < 0 for row in touched
        ):
            raise ValueError("the socket cutter did not meet the receiver")
        shape = whole(
            np.concatenate([batch.points for batch in scene.geometry(scene.find(name))])
        )
        if shape.body_count != 1:
            raise ValueError(
                "the plug does not join the donor; increase engagement or check the joint frame"
            )
    return {
        "part": describe(name, scene.geometry(index)),
        "scale": scale,
        "edited": touched,
        "joint": args.joint,
        **({"fit": fit} if fit else {}),
        "notes": ["Bounds alone do not establish mating or clearance."] if fit else [],
    }


def refinish(args, scene, spec):
    material = spec.get("material")
    fields = {"baseColorFactor", "metallicFactor", "roughnessFactor"}
    region = spec.get("region")
    if not isinstance(material, dict) or not material or not material.keys() <= fields:
        raise ValueError("spec material accepts baseColorFactor, metallicFactor and roughnessFactor")
    if region is None and material.keys() != fields:
        raise ValueError("spec needs material with baseColorFactor, metallicFactor and roughnessFactor")
    base = material.get("baseColorFactor", [1, 1, 1, 1])
    factors = [material[key] for key in ("metallicFactor", "roughnessFactor") if key in material]
    if not isinstance(base, list) or len(base) != 4 or any(
        type(value) not in (float, int) or not 0 <= value <= 1
        for value in [*base, *factors]
    ):
        raise ValueError("give four linear base-colour values and metallic and roughness values, all in 0..1")
    index = scene.find(args.part)
    node = scene.nodes[index]
    meshes = scene.doc["meshes"]
    mesh = deepcopy(meshes[node["mesh"]])
    if region is None:
        new_material = scene.add_material({"name": args.part + " finish", "pbrMetallicRoughness": material})
        for primitive in mesh["primitives"]:
            primitive["material"] = new_material
        details = {"mesh_buffers_unchanged": True}
    else:
        details = refinish_region(scene, index, mesh, region, material, args.part)
    node["mesh"] = len(meshes)
    meshes.append(mesh)
    return {"part": args.part, "material": material, **details}


def refinish_region(scene, index, mesh, region, factors, part):
    if not isinstance(region, dict) or set(region) != {"box_mm"}:
        raise ValueError("give region.box_mm with lower and upper corners in world millimetres")
    box = np.asarray(region["box_mm"], dtype=float)
    if box.shape != (2, 3) or not np.isfinite(box).all() or np.any(box[1] <= box[0]):
        raise ValueError("region.box_mm needs two finite corners and three positive dimensions")
    changed, untouched, primitives, edited_materials = 0, 0, [], {}
    for primitive, surface in zip(mesh["primitives"], scene.geometry(index, shading=False), strict=True):
        inside = ((surface.points >= box[0]) & (surface.points <= box[1])).all(axis=(1, 2))
        count = int(inside.sum())
        changed += count
        untouched += len(inside) - count
        if not count:
            primitives.append(primitive)
            continue
        original = primitive.get("material")
        if original not in edited_materials:
            material = {} if original is None else deepcopy(scene.doc["materials"][original])
            material["name"] = (material.get("name") or part) + " region finish"
            material.setdefault("pbrMetallicRoughness", {}).update(factors)
            edited_materials[original] = scene.add_material(material)
        edited = {**primitive, "material": edited_materials[original]}
        if not inside.all():
            indices = (scene.read(primitive["indices"]) if "indices" in primitive
                       else np.arange(3 * len(inside))).reshape(-1, 3)
            primitive["indices"] = scene.accessor(indices[~inside].ravel(), indices=True)
            edited["indices"] = scene.accessor(indices[inside].ravel(), indices=True)
            primitives.append(primitive)
        primitives.append(edited)
    if not changed:
        raise ValueError("region.box_mm contains no complete triangles")
    mesh["primitives"] = primitives
    return {"region": region, "changed_triangles": changed, "unchanged_triangles": untouched,
            "geometry_accessors_retained": True}


def remove(args, scene, spec, folder):
    selected = {scene.find(name) for name in args.part}
    survivors = []
    for index in scene.active():
        if index in selected or "mesh" not in scene.nodes[index]:
            continue
        parent = scene.parent(index)
        while parent is not None:
            if parent in selected:
                survivors.append(scene.nodes[index].get("name", f"node {index}"))
                break
            parent = scene.parent(parent)
    for index in sorted(selected):
        scene.remove_mesh(index)
    touched = edits(scene, spec.get("edits", []), folder)
    for name in spec.get("hosts", []):
        host = whole(
            np.concatenate([b.points for b in scene.geometry(scene.find(name))])
        )
        if not host.is_volume:
            raise ValueError(
                f"revealed host {name!r} is open; supply an explicit repair"
            )
    notes = (
        []
        if touched or spec.get("hosts")
        else [
            "no exposed host was specified; surviving surfaces were preserved as modeled"
        ]
    )
    if survivors:
        notes.append("check support for surviving child parts: " + ", ".join(survivors))
    return {"removed": args.part, "edited": touched, "notes": notes}


def cut_parts(scene, name, batches, cuts, spec, folder):
    body = Body(name, batches)
    pieces = [body.solid]
    voids = []
    for shell in body.solid.decompose():
        if shell.volume() < 0:
            centre = np.reshape(shell.bounding_box(), (2, 3)).mean(axis=0)
            voids.append((centre.tolist(), shell_faces(shell)))
    voids.sort(key=lambda void: void[0])
    load = cutter_from_asset(scene, folder)
    for cut_number, row in enumerate(cuts, 1):
        children = []
        stock, plane_args = None, None
        if "plane" in row:
            plane = row["plane"]
            axis = points_mm(plane["normal"], "cut normal")
            if np.linalg.norm(axis) < 1e-12:
                raise ValueError("cut plane normal is zero")
            axis = unit(axis)
            origin = points_mm(plane["at"], "cut origin")
            plane_args = (tuple(axis), float(axis @ origin))
        else:
            stock = form(row["shape"], load)
        made = False
        for piece in pieces:
            split = (
                piece.split_by_plane(*plane_args)
                if plane_args is not None
                else piece.split(stock)
            )
            kept = [validate_solid(p, "cut half") for p in split if not p.is_empty()]
            children.extend(kept)
            made |= len(kept) > 1
        if voids:
            sealed = {
                shell_faces(shell)
                for child in children
                for shell in child.decompose()
                if shell.volume() < 0
            }
            for number, (centre, faces) in enumerate(voids, 1):
                if faces not in sealed:
                    raise ValueError(
                        f"{name}: cut {cut_number} opens or crosses sealed void {number} at "
                        f"{np.round(centre, 4).tolist()} mm"
                    )
        if not made:
            raise ValueError("a requested cut does not divide the selected solid")
        pieces = children
    appearance = spec.get("appearance", {})
    normal = appearance.get("normal")
    if normal is None and len(cuts) == 1 and "plane" in cuts[0]:
        normal = cuts[0]["plane"]["normal"]
    renderer = Swatch(
        scene,
        batches,
        appearance.get("donor"),
        appearance.get("grain"),
        normal,
        repeat=False,
    )
    output = []
    for piece in pieces:
        for component in material_shells(piece.decompose(), name):
            result, _ = body.output([(shell, False, set()) for shell in component], renderer)
            output.append(result)
    return output, renderer.notes


class MissingCut(ValueError):
    """The split order supplied neither a plane nor a cutter."""


def split(args, scene, spec, folder):
    index = scene.find(args.part)
    name = scene.nodes[index].get("name") or f"mesh_{index}"
    scene.nodes[index]["name"] = name
    batches = scene.geometry(index)
    notes = []
    if args.by == "loose":
        parts = loose_parts(batches)
    else:
        cuts = list(spec.get("cuts", []))
        if args.by in ("material", "sharp"):
            proposals, notes = propose(batches, args.by, args.angle, args.planar_mm)
            chosen = spec.get("seams", args.seam)
            if not chosen:
                raise ValueError(
                    "choose one or more seam IDs from suggest using --seam or the specification"
                )
            for number in chosen:
                row = next((p for p in proposals if p["id"] == number), None)
                if row is None or "normal" not in row:
                    raise ValueError(
                        f"seam {number} does not specify a closed planar cut"
                    )
                cuts.append({"plane": {"at": row["at"], "normal": row["normal"]}})
            notes.append("selected seam planes cut the entire selected mesh")
        if not cuts:
            raise MissingCut("The specification has no cuts.")
        parts, extra = cut_parts(scene, name, batches, cuts, spec, folder)
        notes.extend(extra)
    names = spec.get("names", [f"{name}_{i + 1}" for i in range(len(parts))])
    if len(names) != len(parts) or len(set(names)) != len(names):
        raise ValueError(f"give a unique name for each of the {len(parts)} pieces")
    if len(parts) < 2:
        raise ValueError("the selection contains only one piece; choose a cut")
    scene.nodes[index].pop("mesh")
    output = []
    for child, geometry in zip(names, parts):
        found = describe(child, geometry)
        if not found["closed"]:
            raise ValueError(f"{child} has no closed positive-volume shell")
        child_index = scene.add_node(child, index)
        scene.set_mesh(child_index, geometry)
        output.append(found)
    return {"source": name, "parts": output, "notes": notes}


def arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="See Edit a finished model in docs/artpipe/3D-FROM-PICTURE.md.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("remove", "add", "replace", "material", "split", "suggest"):
        sub = commands.add_parser(name)
        sub.add_argument("source", type=Path)
        if name in ("add", "replace"):
            sub.add_argument("donor", type=Path)
        if name != "suggest":
            sub.add_argument("output", type=Path)
            sub.add_argument("--force", action="store_true")
            sub.add_argument(
                "--spec",
                type=Path,
                help="JSON with hosts, edits, joints, cuts, or piece names for this operation",
            )
            sub.add_argument(
                "--apart",
                type=Path,
                help="check the output against this disassembly plan",
            )
            sub.add_argument(
                "--threads", type=int, default=1, help="CPU threads for --apart"
            )
        sub.add_argument(
            "--part",
            action="append" if name == "remove" else "store",
            required=name in ("remove", "replace", "material"),
        )
        if name in ("split", "suggest"):
            sub.add_argument(
                "--by",
                choices=("material", "sharp")
                if name == "suggest"
                else ("loose", "material", "sharp", "cut"),
                required=True,
            )
            sub.add_argument("--angle", type=float, default=48.0)
            sub.add_argument("--planar-mm", type=float, default=0.10)
        if name == "split":
            sub.add_argument("--seam", type=int, action="append")
        if name in ("add", "replace"):
            sub.add_argument("--donor-part")
            sub.add_argument("--parent")
            sub.add_argument("--joint")
            sub.add_argument("--at", type=float, nargs=3)
            sub.add_argument("--axis", type=float, nargs=3)
            sub.add_argument("--scale", type=float)
        if name == "replace":
            sub.add_argument("--fit-bounds", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    try:
        args = arguments(argv)
        scene = EditScene(args.source)
        if args.command == "suggest":
            found, notes = propose(
                scene.geometry(scene.find(args.part)),
                args.by,
                args.angle,
                args.planar_mm,
            )
            print(json.dumps({"status": "proposed", "seams": found, "notes": notes}))
            return 0
        spec, folder = document(args.spec)
        plan = document(args.apart)[0] if args.apart else None
        if args.threads < 1:
            raise ValueError("threads must be positive")
        if args.command == "remove":
            info = remove(args, scene, spec, folder)
        elif args.command == "material":
            info = refinish(args, scene, spec)
        elif args.command == "split":
            info = split(args, scene, spec, folder)
        else:
            info = insert(args, scene, spec, folder)
        inputs = [path for path in (args.spec, args.apart) if path is not None]
        if args.command in ("add", "replace"):
            inputs.append(args.donor)
        for row in spec.get("edits", []) + spec.get("cuts", []):
            stock = row.get("shape", {})
            if stock.get("kind") == "mesh":
                inputs.append(folder / stock["path"])
        scene.write(args.output, force=args.force, inputs=inputs)
        result = {"status": "ok", "output": str(args.output.resolve()), **info}
        if plan is not None:
            from workbench.apart_check import check

            try:
                result["apart"] = check(args.output, plan, threads=args.threads)
            except (OSError, ValueError, RuntimeError, KeyError, ImportError) as error:
                result["apart"] = {"status": "not checked", "why": str(error)}
            if result["apart"]["status"] != "pass":
                result["status"] = "review"
        print(json.dumps(result, allow_nan=False))
        return 0 if result["status"] == "ok" else 2
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        ImportError,
    ) as error:
        result = {"status": "not edited", "why": str(error)}
        if isinstance(error, MissingCut):
            result["next"] = "Set cuts[0].plane with at (a point in mm) and normal, or supply a closed cutter in cuts[0].shape."
        print(json.dumps(result))
        return 2


if __name__ == "__main__":
    sys.exit(main())

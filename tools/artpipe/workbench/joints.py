"""Join, restore, or separate static GLB parts at an established joint."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from scipy.spatial.transform import Rotation

from paths import publish_new  # noqa: E402
from workbench.part_edit_scene import EditScene, frame, points_mm  # noqa: E402
from workbench import verify_edit  # noqa: E402
from workbench.posed import placed  # noqa: E402
from workbench.sight import to_glb  # noqa: E402

EXPORT_POSITION_MM = .0002


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mesh_scene(path):
    scene = EditScene(path)
    if len(scene.doc["scenes"]) != 1:
        raise ValueError("export exactly one active scene for a joint operation")
    nodes = verify_edit.active_meshes(scene)
    if not nodes:
        raise ValueError("there are no named mesh nodes")
    return scene, nodes


def glb_path(parent, value):
    if not isinstance(value, str) or not value.strip() or Path(value).suffix.lower() != ".glb":
        raise ValueError("source needs a GLB path")
    return (parent / value).resolve()


def verification(stage, before, after, parts, regions=(), name="verify", *, position_tolerance_mm=0.):
    order = stage / f"{name}.json"
    write_json(order, {
        "version": 1, "before": str(before), "after": str(after), "parts": parts, "regions": list(regions),
        "position_tolerance_mm": position_tolerance_mm,
    })
    result = verify_edit.check(order)
    write_json(stage / f"{name}-result.json", result)
    return result


def rename_groups(nodes):
    return [{"id": f"part:{name}", "before": [name], "after": [name]} for name in nodes]


def tagged_primitives(scene, selected, indices):
    """Give each original part its own material slots so DCC exports retain ownership."""
    marked, owners, copies = [], {}, {}
    used = {m.get("name") for m in scene.doc["materials"]}
    sequence = 0
    for part, index in zip(selected, indices):
        primitives = scene.doc["meshes"][scene.nodes[index]["mesh"]]["primitives"]
        for primitive in primitives:
            prim = deepcopy(primitive)
            original = prim.get("material")
            key = (part, original)
            if key not in copies:
                while True:
                    sequence += 1
                    tag = f"AP_JOIN_{sequence:06}"
                    if tag not in used:
                        break
                row = deepcopy(scene.doc["materials"][original]) if original is not None else {}
                row["name"] = tag
                copies[key] = scene.add_material(row)
                owners[tag] = part
            prim["material"] = copies[key]
            marked.append((index, prim))
    return marked, owners


def join(doc, parent, stage):
    verify_edit.fields(doc, ("version", "operation", "source", "parts", "name", "out"))
    source = glb_path(parent, doc["source"])
    selected = verify_edit.names(doc["parts"])
    name, = verify_edit.names([doc["name"]])
    # Work from the same byte snapshot retained for exact restoration.
    archive = stage / "original.glb"
    shutil.copyfile(source, archive)
    scene, nodes = mesh_scene(archive)
    if not selected or set(selected) - nodes.keys():
        raise ValueError("join needs one or more existing named parts")
    joined = scene.add_node(name)
    indices = [nodes[part] for part in selected]
    transforms = [scene.world(index) for index in indices]
    same_frame = all(np.array_equal(matrix, transforms[0]) for matrix in transforms[1:])
    marked, owners = tagged_primitives(scene, selected, indices)
    if same_frame:
        scene.nodes[joined].update(mesh=len(scene.doc["meshes"]), matrix=transforms[0].T.ravel().tolist())
        scene.doc["meshes"].append({"name": name, "primitives": [prim for _, prim in marked]})
    else:
        for _, primitive in marked:
            if any(k not in {"POSITION", "NORMAL", "TANGENT"} and not k.startswith(("TEXCOORD_", "COLOR_"))
                   for k in primitive["attributes"]):
                raise ValueError("apply transforms in the source before joining custom mesh attributes")
        batches = [batch for index in indices for batch in scene.geometry(index)]
        for batch, (_, prim) in zip(batches, marked, strict=True):
            batch.material = prim["material"]
            batch.points = batch.points.round(verify_edit.DECIMALS)
        low = np.min([batch.points.min(axis=(0, 1)) for batch in batches], axis=0)
        high = np.max([batch.points.max(axis=(0, 1)) for batch in batches], axis=0)
        origin = ((low + high) / 2).round(verify_edit.DECIMALS)
        # Keep millimetres local to the joined group to avoid unnecessarily
        # coarse float32 positions far from the world origin.
        scene.nodes[joined].update(translation=to_glb(origin).tolist(), scale=[.001] * 3)
        scene.set_mesh(joined, batches)
    for index in indices:
        scene.remove_mesh(index)
    scene.write(stage / "joined.glb")
    del scene
    parts = [{"id": "export", "before": selected, "after": [name]}]
    parts += rename_groups(node for node in nodes if node not in selected)
    proof = verification(stage, archive.name, "joined.glb", parts,
                         position_tolerance_mm=0. if same_frame else EXPORT_POSITION_MM)
    if proof["status"] != "pass":
        return {"status": proof["status"], "why": "the joined export did not verify", "verification": proof}
    write_json(stage / "bundle.json", {
        "version": 1,
        "original_sha256": fingerprint(archive),
        "joined_sha256": fingerprint(stage / "joined.glb"),
        "joined_node": name,
        "members": selected,
        "material_owners": owners,
    })
    return {"status": "pass", "joined_node": name, "members": selected,
            "remaining": [node for node in nodes if node not in selected],
            "verification": "verify-result.json"}


def read_bundle(bundle):
    record = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    verify_edit.fields(record, ("version", "original_sha256", "joined_sha256", "joined_node", "members"),
                       ("material_owners",))
    if type(record["version"]) is not int or record["version"] != 1:
        raise ValueError("unknown join bundle version")
    return record


def restore(doc, parent, stage):
    verify_edit.fields(doc, ("version", "operation", "bundle", "out"))
    bundle = (parent / doc["bundle"]).resolve()
    record = read_bundle(bundle)
    before = stage / "restored.glb"
    shutil.copyfile(bundle / "original.glb", before)
    if (fingerprint(before) != record["original_sha256"]
            or fingerprint(bundle / "joined.glb") != record["joined_sha256"]):
        return {"status": "fail", "why": "joined export or original archive differs from its recorded fingerprint"}
    return {"status": "pass", "model": "restored.glb", "original_sha256": record["original_sha256"]}


def recover(doc, parent, stage):
    verify_edit.fields(doc, ("version", "operation", "source", "bundle", "out"))
    source = glb_path(parent, doc["source"])
    bundle = (parent / doc["bundle"]).resolve()
    record = read_bundle(bundle)
    members = verify_edit.names(record["members"])
    owners = record.get("material_owners")
    if not isinstance(owners, dict) or set(owners.values()) != set(members):
        raise ValueError("this bundle has no complete material ownership record")
    scene, nodes = mesh_scene(source)
    named = {part: [] for part in members}
    used_tags = {}
    tagged_nodes = {}
    for name, index in nodes.items():
        primitives = scene.doc["meshes"][scene.nodes[index]["mesh"]]["primitives"]
        tags = [scene.doc["materials"][p["material"]].get("name") if "material" in p else None
                for p in primitives]
        if not any(tag in owners for tag in tags):
            continue
        if any(tag not in owners for tag in tags):
            raise ValueError(f"{name}: the edited joined mesh has triangles without a recorded owner")
        tagged_nodes[name] = index
        world = scene.world(index)
        for tag, prim in zip(tags, primitives, strict=True):
            if used_tags.setdefault(tag, prim["material"]) != prim["material"]:
                raise ValueError(f"{tag}: more than one material uses this ownership name")
            named[owners[tag]].append((world, deepcopy(prim)))
    if missing := owners.keys() - used_tags.keys():
        raise ValueError(f"missing or renamed ownership materials: {', '.join(sorted(missing))}")
    for index in tagged_nodes.values():
        scene.remove_mesh(index)
    for name, rows in named.items():
        matrix = rows[0][0]
        if not all(np.array_equal(world, matrix) for world, _ in rows):
            raise ValueError(f"{name}: edited fragments use different object frames")
        index = scene.add_node(name)
        scene.nodes[index].update(mesh=len(scene.doc["meshes"]), matrix=matrix.T.ravel().tolist())
        scene.doc["meshes"].append({"name": name, "primitives": [prim for _, prim in rows]})
    scene.write(stage / "recovered.glb")
    del scene
    parts = [{"id": "edited", "before": list(tagged_nodes), "after": members}]
    parts += rename_groups(name for name in nodes if name not in tagged_nodes)
    proof = verification(stage, os.path.relpath(source, stage), "recovered.glb", parts)
    if proof["status"] != "pass":
        return {"status": proof["status"], "why": "the recovered scene did not verify against the edited export",
                "verification": proof}
    return {"status": "pass", "model": "recovered.glb", "members": members,
            "verification": "verify-result.json"}


def supplied_frame(row):
    verify_edit.fields(row, ("axis", "at_mm"))
    axis = points_mm(row["axis"], "joint axis")
    size = np.linalg.norm(axis)
    if not np.isfinite(size) or size == 0:
        raise ValueError("joint axis must be finite and nonzero")
    return {"axis": (axis / size).tolist(), "at_mm": points_mm(row["at_mm"], "joint point").tolist()}


def circle(points, tolerance):
    if len(points) < 6:
        raise ValueError("each witness ring needs at least six distinct vertices")
    mean = points.mean(axis=0)
    centred = points - mean
    _, singular, axes = np.linalg.svd(centred, full_matrices=False)
    if singular[1] <= tolerance or np.abs(centred @ axes[2]).max() > tolerance:
        raise ValueError("a witness boundary must be a planar ring")
    xy = centred @ axes[:2].T
    x, y, _ = np.linalg.lstsq(np.column_stack((2 * xy, np.ones(len(xy)))),
                             np.sum(xy**2, axis=1), rcond=None)[0]
    delta = xy - [x, y]
    radii = np.linalg.norm(delta, axis=1)
    radius = float(radii.mean())
    angles = np.sort(np.arctan2(delta[:, 1], delta[:, 0]))
    if (radius <= 4 * tolerance or np.abs(radii - radius).max() > tolerance
            or np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max() > np.pi / 2):
        raise ValueError("a witness boundary must cover a complete circular ring")
    return mean + np.array([x, y]) @ axes[:2], radius, axes[2]


def band(scene, nodes, span, tolerance, *, bore):
    import trimesh

    verify_edit.fields(span, ("node", "first", "count"))
    name, = verify_edit.names([span["node"]])
    first, count = span["first"], span["count"]
    if name not in nodes or type(first) is not int or type(count) is not int or first < 0 or count < 1:
        raise ValueError("a band needs a valid named mesh and triangle range")
    triangles = np.concatenate([batch.points for batch in scene.geometry(nodes[name])])
    if first + count > len(triangles):
        raise ValueError(f"{name}: witness range exceeds the triangle count")
    points = triangles[first:first + count]
    if not np.isfinite(points).all():
        raise ValueError(f"{name}: witness triangles must be finite")
    vertices, ids = np.unique(points.reshape(-1, 3).round(verify_edit.DECIMALS), axis=0, return_inverse=True)
    mesh = trimesh.Trimesh(vertices=vertices, faces=ids.reshape(-1, 3), process=False)
    counts = np.bincount(mesh.edges_unique_inverse)
    if (counts > 2).any() or not mesh.is_winding_consistent or (mesh.area_faces <= 1e-12).any():
        raise ValueError(f"{name}: witness is not one consistently wound side band")
    boundary = mesh.edges_unique[counts == 1]
    degree = np.bincount(boundary.ravel(), minlength=len(vertices))
    loops = trimesh.graph.connected_components(boundary, min_len=2)
    components = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)))
    if len(components) != 1 or len(loops) != 2 or not np.all(degree[degree > 0] == 2):
        raise ValueError(f"{name}: witness needs exactly two closed boundary rings")
    centres, radii, normals = map(np.asarray, zip(*(circle(vertices[loop], tolerance) for loop in loops)))
    delta = centres[1] - centres[0]
    height = np.linalg.norm(delta)
    if height <= 4 * tolerance or np.ptp(radii) > tolerance:
        raise ValueError(f"{name}: witness rings do not define a straight cylinder")
    axis = delta / height
    offsets = vertices - centres[0]
    along = offsets @ axis
    radial_distances = np.linalg.norm(offsets - along[:, None] * axis, axis=1)
    if (np.any(np.abs(radial_distances - radii.mean()) > tolerance)
            or along.min() < -tolerance or along.max() > height + tolerance):
        raise ValueError(f"{name}: witness side vertices leave the fitted cylinder radius or axial span")
    if np.any(np.linalg.norm(np.cross(normals, axis), axis=1) > np.sin(np.deg2rad(1))):
        raise ValueError(f"{name}: witness ring normals do not align with the axis")
    basis = frame(axis)[:, :2]
    edges = set(map(tuple, map(sorted, boundary.tolist())))
    for loop, centre in zip(loops, centres):
        xy = (vertices[loop] - centre) @ basis
        ordered = loop[np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))]
        if any(tuple(sorted((a, b))) not in edges for a, b in zip(ordered, np.roll(ordered, -1))):
            raise ValueError(f"{name}: witness edges do not trace a circular boundary in order")
    middle = mesh.triangles_center - centres[0]
    radial = middle - (middle @ axis)[:, None] * axis
    radial_length = np.linalg.norm(radial, axis=1)
    facing = (radial * mesh.face_normals).sum(axis=1)
    if np.any(np.abs(mesh.face_normals @ axis) > np.sin(np.deg2rad(1))) or np.any(
        facing * (-1 if bore else 1) <= .9 * radial_length
    ):
        raise ValueError(f"{name}: expected {'inward bore' if bore else 'outward pin'} side faces")
    axis *= np.sign(axis[np.argmax(np.abs(axis))])
    return axis, centres, radii


def proven_frame(witness, scene, nodes, moving):
    verify_edit.fields(witness, ("pin", "bore", "tolerance_mm", "max_radial_play_mm"))
    tolerance, max_play = (witness[k] for k in ("tolerance_mm", "max_radial_play_mm"))
    if any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in (tolerance, max_play)):
        raise ValueError("witness tolerance and maximum radial play need positive finite millimetres")
    if not isinstance(witness["pin"], dict) or not isinstance(witness["bore"], dict):
        raise ValueError("provide a pin and a bore range")
    if (witness["pin"]["node"] in moving) == (witness["bore"]["node"] in moving):
        raise ValueError("pin and bore must belong to opposite groups")
    axis, pin, pin_radius = band(scene, nodes, witness["pin"], tolerance, bore=False)
    bore_axis, bore, bore_radius = band(scene, nodes, witness["bore"], tolerance, bore=True)
    delta = bore - pin[0]
    lateral = np.linalg.norm(delta - (delta @ axis)[:, None] * axis, axis=1)
    if np.linalg.norm(np.cross(axis, bore_axis)) > np.sin(np.deg2rad(1)) or lateral.max() > tolerance:
        raise ValueError("pin and bore do not establish a common axis within tolerance")
    a, b = np.sort((pin - pin[0]) @ axis), np.sort(delta @ axis)
    start, end = max(a[0], b[0]), min(a[1], b[1])
    play = [float(bore_radius.min() - pin_radius.max()), float(bore_radius.max() - pin_radius.min())]
    if end - start <= tolerance or play[0] < -tolerance or play[1] > max_play:
        raise ValueError("pin and bore need axial engagement and radial play within the declared limit")
    return {"axis": axis.tolist(), "at_mm": (pin[0] + (start + end) / 2 * axis).tolist(),
            "source": "mesh bands", "engagement_mm": float(end - start), "radial_play_mm": play,
            "axis_offset_mm": float(lateral.max())}


def ancestors(scene, index):
    while (index := scene.parent(index)) is not None:
        yield index


def install_pivot(scene, nodes, moving, name, established):
    active = scene.doc["scenes"][scene.doc.get("scene", 0)]
    members = {nodes[part] for part in moving}
    tops = {i for i in members if not (members & set(ancestors(scene, i)))}
    for part, i in nodes.items():
        if i not in members and members & set(ancestors(scene, i)):
            raise ValueError(f"fixed part {part!r} is below a moving mesh in the source tree")
    pivot = scene.add_node(name)
    axes = (1000 * to_glb(frame(established["axis"]).T)).T
    scene.nodes[pivot].update(rotation=Rotation.from_matrix(axes).as_quat().tolist(),
                              translation=to_glb(established["at_mm"]).tolist(), children=[])
    inverse = np.linalg.inv(placed(scene.nodes[pivot]))
    for index in sorted(tops):
        world = scene.world(index)
        local = inverse @ world
        linear = local[:3, :3]
        length = np.linalg.norm(linear, axis=0)
        if (length == 0).any() or not np.allclose((linear / length).T @ (linear / length), np.eye(3), atol=1e-9):
            raise ValueError("the moving hierarchy would need a sheared or singular local transform")
        parent = scene.parent(index)
        siblings = active["nodes"] if parent is None else scene.nodes[parent]["children"]
        siblings.remove(index)
        node = scene.nodes[index]
        for key in ("translation", "rotation", "scale"):
            node.pop(key, None)
        node["matrix"] = local.T.ravel().tolist()
        scene.nodes[pivot]["children"].append(index)


def separated_group(stage, assembly, target, keep):
    scene, nodes = mesh_scene(stage / assembly)
    parts, removed = [], []
    for part, index in nodes.items():
        parts.append({"id": f"part:{part}", "before": [part], "after": [part] if part in keep else []})
        if part not in keep:
            count = sum(len(batch.points) for batch in scene.geometry(index))
            removed.append({"id": f"excluded:{part}", "part": f"part:{part}", "allow": ["shape", "colour"],
                            "before_triangles": [{"node": part, "first": 0, "count": count}]})
            scene.remove_mesh(index)
    scene.write(stage / f"{target}.glb")
    return verification(stage, assembly, f"{target}.glb", parts, removed, f"verify-{target}")


def separate(doc, parent, stage):
    verify_edit.fields(doc, ("version", "operation", "source", "moving", "joint", "out"))
    joint = doc["joint"]
    verify_edit.fields(joint, ("name",), ("axis", "at_mm", "witness", "proposal"))
    name, = verify_edit.names([joint["name"]])
    source = glb_path(parent, doc["source"])
    scene, nodes = mesh_scene(source)
    moving = set(verify_edit.names(doc["moving"]))
    fixed = nodes.keys() - moving
    if not moving or not fixed or moving - nodes.keys():
        raise ValueError("separation needs existing names and both a moving and a fixed group")
    proposal = supplied_frame(joint["proposal"]) if "proposal" in joint else None
    if "axis" in joint or "at_mm" in joint:
        if "witness" in joint:
            raise ValueError("provide a given frame or a mesh witness as the source of the axis")
        established = supplied_frame({k: joint[k] for k in ("axis", "at_mm") if k in joint})
        established["source"] = "given"
    elif "witness" in joint:
        try:
            established = proven_frame(joint["witness"], scene, nodes, moving)
        except (KeyError, ValueError) as error:
            return {"status": "not checked", "why": str(error), **({"proposal": proposal} if proposal else {})}
    else:
        return {"status": "not checked", "why": "provide a given frame or supported mesh bands",
                **({"proposal": proposal} if proposal else {})}

    install_pivot(scene, nodes, moving, name, established)
    assembly = "assembly.glb"
    scene.write(stage / assembly)
    del scene
    proof = verification(stage, os.path.relpath(source, stage), assembly, rename_groups(nodes),
                         position_tolerance_mm=EXPORT_POSITION_MM)
    if proof["status"] != "pass":
        return {"status": proof["status"], "why": "the assembled rest pose did not verify", "verification": proof}
    for target, keep in (("moving", moving), ("fixed", fixed)):
        proof = separated_group(stage, assembly, target, keep)
        if proof["status"] != "pass":
            return {"status": proof["status"], "why": f"the {target} export did not verify", "verification": proof}
    joint_record = {**established, "pivot": name, "moving": sorted(moving), "fixed": sorted(fixed)}
    write_json(stage / "joint.json", joint_record)
    return {"status": "pass", "joint": joint_record, "assembly": assembly,
            "moving": "moving.glb", "fixed": "fixed.glb", "verification": "verify-result.json"}


def run(order_path):
    order = Path(order_path).resolve()
    doc = json.loads(order.read_text(encoding="utf-8"), object_pairs_hook=verify_edit.unique_object)
    if not isinstance(doc, dict) or type(doc.get("version")) is not int or doc["version"] != 1:
        raise ValueError("version must be 1")
    operation = {"join": join, "restore": restore, "recover": recover, "separate": separate}.get(doc.get("operation"))
    if operation is None:
        raise ValueError("operation must be join, restore, recover or separate")
    if not isinstance(doc.get("out"), str) or not doc["out"].strip():
        raise ValueError("provide a new output folder")
    out = order.parent / doc["out"]
    if os.path.lexists(out):
        raise FileExistsError(f"output folder already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".joints-", dir=out.parent) as scratch:
        stage = Path(scratch)
        result = operation(doc, order.parent, stage)
        if result["status"] == "pass":
            result["out"] = str(out.resolve())
            write_json(stage / "result.json", result)
            out.mkdir()
            # A restore can only see a complete bundle after its manifest is published.
            for file in sorted(stage.iterdir(), key=lambda file: file.name == "bundle.json"):
                publish_new(file, out / file.name)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", type=Path)
    args = parser.parse_args(argv)
    try:
        answer = run(args.order)
    except (OSError, ValueError, KeyError, IndexError, TypeError, np.linalg.LinAlgError) as error:
        answer = {"status": "not checked", "why": str(error)}
    print(json.dumps(answer, allow_nan=False))
    return verify_edit.EXIT[answer["status"]]


if __name__ == "__main__":
    sys.exit(main())

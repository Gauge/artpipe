"""Extract named scene assets, reassemble them and report exposed surfaces."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

import glbcheck  # noqa: E402
from capabilities.scene3d.run import Scene  # noqa: E402
from paths import publish_new  # noqa: E402
from spatial import write_json  # noqa: E402
from workbench import verify_edit  # noqa: E402
from workbench.part_edit_scene import EditScene  # noqa: E402

BACKGROUND = "background"


class Unresolved(ValueError):
    def __init__(self, why, proposals):
        super().__init__(why)
        self.proposals = proposals


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=verify_edit.unique_object)


def model(path):
    if Path(path).suffix.lower() != ".glb":
        raise ValueError("supply a self-contained GLB")
    scene = EditScene(path)
    if len(scene.doc["scenes"]) != 1:
        raise ValueError("supply one active scene")
    nodes = verify_edit.active_meshes(scene)
    if not nodes:
        raise ValueError("the scene has no named meshes")
    active = [scene.nodes[index] for index in scene.active()]
    if any("camera" in node for node in active):
        raise ValueError("the scene has an authored camera; supply registered cameras separately")
    if scene.doc["scenes"][0].get("extensions") or any(
        "KHR_lights_punctual" in node.get("extensions", {}) for node in active
    ):
        raise ValueError("the scene has authored lighting or scene extensions outside the mesh round-trip check")
    if scene.doc.get("extensions") or any(node.get("extensions") for node in active):
        raise ValueError("the scene has document or node extensions outside the mesh round-trip check")
    return scene, nodes


def primitives(scene, node):
    return scene.doc["meshes"][scene.nodes[node]["mesh"]]["primitives"]


def face_indices(scene, primitive):
    if primitive.get("mode", 4) != 4 or primitive.get("targets") or primitive.get("extensions"):
        raise ValueError("use dense, plain triangle primitives")
    count = scene.doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
    if "indices" in primitive:
        indices = scene.read(primitive["indices"])
    else:
        indices = np.arange(count)
    if (indices.dtype.kind not in "iu" or indices.ndim != 1 or len(indices) % 3
            or (len(indices) and (indices.min() < 0 or indices.max() >= count))):
        raise ValueError("invalid triangle indices")
    return indices.reshape(-1, 3)


def ancestry(scene, index):
    while index is not None:
        yield index
        index = scene.parent(index)


def object_frame(scene, index):
    world = scene.world(index)
    if np.allclose(np.linalg.norm(world[:3, :3], axis=0), 1, rtol=0, atol=1e-9):
        return world
    # Keep import unit and axis conversions on the mesh in a standalone asset.
    frame = np.eye(4)
    frame[:3, 3] = world[:3, 3]
    return frame


def named_objects(scene, nodes, names):
    active = scene.active()
    ancestors = {name: set(ancestry(scene, index)) for name, index in nodes.items()}
    owners, groups = {}, []
    for label in names:
        matches = [i for i in active if scene.nodes[i].get("name") == label]
        selected = [n for n, parents in ancestors.items() if len(matches) == 1 and matches[0] in parents]
        if not selected or any(n in owners for n in selected):
            raise Unresolved(f"{label!r} has no unambiguous object node. Provide disjoint node names or confirmed face marks.",
                             {"meshes": list(nodes), "named_nodes": sorted({
                                 n for i in active if isinstance(n := scene.nodes[i].get("name"), str) and n})})
        owners.update(dict.fromkeys(selected, label))
        groups.append({"id": label, "matrix": object_frame(scene, matches[0]), "meshes": {
            n: (nodes[n], None) for n in selected}})
    background = {n: (i, None) for n, i in nodes.items() if n not in owners}
    return [*groups, {"id": BACKGROUND, "matrix": np.eye(4), "meshes": background}]


def marked_objects(scene, nodes, names, marks):
    if len(nodes) != 1:
        raise ValueError("face marks are supported for a single welded mesh")
    if not isinstance(marks, list):
        raise ValueError("marks must be a list")
    (source, node), = nodes.items()
    order = [*names, BACKGROUND]
    total = sum(len(face_indices(scene, primitive)) for primitive in primitives(scene, node))
    owner = np.full(total, -1, dtype=np.int32)
    for row in marks:
        verify_edit.fields(row, ("object", "triangles"))
        if row["object"] not in order or not isinstance(row["triangles"], list) or not row["triangles"]:
            raise ValueError("mark an object or background with a nonempty triangle selection")
        tag = order.index(row["object"])
        for span in row["triangles"]:
            verify_edit.fields(span, ("node", "first", "count"))
            first, count = span["first"], span["count"]
            if (span["node"] != source or type(first) is not int or type(count) is not int
                    or first < 0 or count < 1 or first + count > total):
                raise ValueError("triangle mark is outside the welded mesh")
            selected = owner[first:first + count]
            if (selected >= 0).any():
                raise Unresolved("face marks overlap. Confirm one owner for every marked triangle.",
                                 {"node": source, "first": first, "count": count})
            selected[:] = tag
    missing = [name for i, name in enumerate(names) if not (owner == i).any()]
    unknown = np.flatnonzero(owner < 0)
    if len(unknown) or missing:
        raise Unresolved("ownership is incomplete. Confirm the missing objects and label remaining triangles, including background.",
                         {"node": source, "unknown_triangles": len(unknown),
                          "first_unknown_triangle": int(unknown[0]) if len(unknown) else None,
                          "missing_objects": missing, "triangle_count": total})
    matrix = object_frame(scene, node)
    return [{"id": name, "matrix": matrix, "meshes": {name: (node, owner == i)} if (owner == i).any() else {}}
            for i, name in enumerate(order)]


def subset_accessor(scene, index, selected):
    original = scene.doc["accessors"][index]
    if "sparse" in original:
        raise ValueError("expand sparse attributes before marking triangles")
    values = glbcheck._read_accessor_array(index, scene.doc["accessors"], scene.buffer.views,
                                           [scene.buffer.data])
    if values is None:
        raise ValueError("a marked primitive has no dense vertex attributes")
    subset = np.ascontiguousarray(values[selected])
    del values
    row = {k: v for k, v in original.items() if k not in ("bufferView", "byteOffset", "min", "max")}
    row.update(bufferView=scene.buffer.append(subset.tobytes(), 34962), count=len(subset))
    for key, function in (("min", np.min), ("max", np.max)):
        if key in original:
            row[key] = function(subset, axis=0).tolist()
    scene.doc["accessors"].append(row)
    return len(scene.doc["accessors"]) - 1


def marked_primitives(scene, node, mask):
    rows, first = [], 0
    for primitive in primitives(scene, node):
        faces = face_indices(scene, primitive)
        chosen = mask[first:first + len(faces)]
        first += len(faces)
        if not chosen.any():
            continue
        row = deepcopy(primitive)
        if not chosen.all():
            vertices, indices = np.unique(faces[chosen], return_inverse=True)
            row["attributes"] = {name: subset_accessor(scene, index, vertices)
                                 for name, index in primitive["attributes"].items()}
            row["indices"] = scene.accessor(indices.reshape(-1), indices=True)
        rows.append(row)
    return rows


def extract(source, group, output):
    scene, _ = model(source)
    inverse = np.linalg.inv(group["matrix"])
    roots = []
    for name, (index, selection) in group["meshes"].items():
        local = inverse @ scene.world(index)
        check_placement(local, name)
        node = scene.nodes[index]
        asset_node = {"name": name, "mesh": node["mesh"], "matrix": local.T.ravel().tolist()}
        if "extras" in node:
            asset_node["extras"] = node["extras"]
        if selection is not None:
            asset_node["mesh"] = len(scene.doc["meshes"])
            scene.doc["meshes"].append({"name": name, "primitives": marked_primitives(scene, index, selection)})
        roots.append(asset_node)
    scene.doc["nodes"] = roots
    scene.doc["scenes"] = [{"nodes": list(range(len(roots)))}]
    scene.doc["scene"] = 0
    scene.write(output)


def check_placement(matrix, label):
    if not np.isfinite(matrix).all() or not np.array_equal(matrix[3], [0, 0, 0, 1]):
        raise ValueError(f"{label}: invalid placement")
    linear = matrix[:3, :3]
    scale = np.linalg.norm(linear, axis=0)
    if (scale == 0).any() or not np.allclose((linear / scale).T @ (linear / scale), np.eye(3), atol=1e-9):
        raise ValueError(f"{label}: placement needs a sheared or singular transform; apply transforms before export")


def assemble(recipe, folder, output):
    verify_edit.fields(recipe, ("version", "assets", "cameras"))
    if type(recipe["version"]) is not int or recipe["version"] != 1:
        raise ValueError("scene recipe version must be 1")
    result = Scene()
    seen = set()
    for row in recipe["assets"]:
        verify_edit.fields(row, ("id", "file", "nodes", "matrix", "reveal"))
        scene, nodes = model(folder / row["file"])
        matrix = np.asarray(row["matrix"], dtype=float).reshape(4, 4).T
        if set(verify_edit.names(row["nodes"])) != nodes.keys() or seen & nodes.keys():
            raise ValueError(f"{row['id']}: unexpected or repeated asset nodes")
        check_placement(matrix, row["id"])
        seen.update(nodes)
        by = result.load(scene.doc, scene.buffer.data)
        result.add(scene.doc, by, f"placement:{row['id']}", matrix)
    if not seen:
        raise ValueError("there are no assets in the recipe")
    result.buffer.write(output, result.doc)


def short_name(index, name):
    label = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-")[:48]
    return f"{index:02d}-{label or 'object'}"


def cameras(value, folder):
    if isinstance(value, str):
        value = read_json(folder / value)["views"]
    if not isinstance(value, list) or not value:
        raise ValueError("provide one or more registered cameras")
    verify_edit.names([row["name"] for row in value])
    return value


def peel(order, src_dir, stage):
    from workbench.scene_peel_visibility import visibility

    verify_edit.fields(order, ("version", "source", "cameras", "out"), ("objects", "marks"))
    if "objects" in order:
        names = verify_edit.names(order["objects"])
    else:
        marks = order.get("marks")
        if not isinstance(marks, list):
            raise ValueError("give object names or confirmed face marks")
        labels = []
        for row in marks:
            verify_edit.fields(row, ("object", "triangles"))
            labels.append(row["object"])
        names = verify_edit.names(list(dict.fromkeys(label for label in labels if label != BACKGROUND)))
    if not names or BACKGROUND in names:
        raise ValueError("name one or more objects and reserve background for the scene")
    source = (src_dir / order["source"]).resolve()
    scene, nodes = model(source)
    views = cameras(order["cameras"], src_dir)
    groups = (marked_objects(scene, nodes, names, order["marks"]) if "marks" in order
              else named_objects(scene, nodes, names))
    rows = []
    for i, group in enumerate(groups):
        stem = short_name(i, group["id"])
        if group["meshes"]:
            file = f"{stem}.glb"
            extract(source, group, stage / file)
            rows.append({"id": group["id"], "file": file, "nodes": list(group["meshes"]),
                         "matrix": group["matrix"].T.ravel().tolist(),
                         "reveal": None if group["id"] == BACKGROUND else f"reveal-{stem}.json"})
    recipe = {"version": 1, "assets": rows, "cameras": views}
    write_json(stage / "recipe.json", recipe)
    assemble(recipe, stage, stage / "rebuilt.glb")
    if "marks" in order:
        parts = [{"id": "source", "before": list(nodes), "after": [n for row in rows for n in row["nodes"]]}]
    else:
        parts = [{"id": name, "before": [name], "after": [name]} for name in nodes]
    write_json(stage / "verify.json", {
        "version": 1, "before": os.path.relpath(source, stage), "after": "rebuilt.glb", "parts": parts, "regions": [],
    })
    verified = verify_edit.check(stage / "verify.json")
    write_json(stage / "verify-result.json", verified)
    if verified["status"] != "pass":
        return {"status": verified["status"], "why": "the rebuilt scene did not verify", "verification": verified}
    checked = visibility(scene, groups, rows, views, stage)
    return {"status": checked["status"], "recipe": "recipe.json", "rebuilt": "rebuilt.glb",
            "background": next((row["file"] for row in rows if row["id"] == BACKGROUND), None),
            "verification": "verify-result.json", "cameras": checked["cameras"], "reveals": checked["reveals"]}


def run(path):
    order_path = Path(path).resolve()
    order = read_json(order_path)
    if not isinstance(order, dict) or type(order.get("version")) is not int or order["version"] != 1:
        raise ValueError("scene order version must be 1")
    destination = order_path.parent / order["out"]
    if os.path.lexists(destination):
        raise FileExistsError(f"choose a new output path: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".scene-peel-", dir=destination.parent) as folder:
        stage = Path(folder)
        if "recipe" in order:
            verify_edit.fields(order, ("version", "recipe", "out"))
            recipe = order_path.parent / order["recipe"]
            file = stage / "rebuilt.glb"
            if destination.suffix.lower() != ".glb":
                raise ValueError("reassembly output needs a .glb filename")
            assemble(read_json(recipe), recipe.parent, file)
            publish_new(file, destination)
            return {"status": "pass", "rebuilt": str(destination.resolve())}
        result = peel(order, order_path.parent, stage)
        if "recipe" in result:
            result["out"] = str(destination.resolve())
            write_json(stage / "result.json", result)
            destination.mkdir()
            for file in sorted(stage.iterdir(), key=lambda path: path.name == "result.json"):
                publish_new(file, destination / file.name)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", type=Path)
    args = parser.parse_args(argv)
    try:
        result = run(args.order)
    except Unresolved as error:
        result = {"status": "not checked", "why": str(error), "proposals": error.proposals}
    except (OSError, ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as error:
        result = {"status": "not checked", "why": str(error)}
    print(json.dumps(result, allow_nan=False))
    return verify_edit.EXIT[result["status"]]


if __name__ == "__main__":
    sys.exit(main())

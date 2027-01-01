"""Write the triangles of a static GLB under other node names, with every stored number unchanged."""
import numpy as np

import glbcheck
from workbench.part_edit_scene import EditScene

LOCAL = ("matrix", "translation", "rotation", "scale")


def raw(scene, index):
    """An accessor as stored, (count, width), and the keys that say how to read it."""
    row = scene.doc["accessors"][index]
    if "sparse" in row:
        raise ValueError("sparse mesh attributes must be expanded first")
    data = glbcheck._read_accessor_array(index, scene.doc["accessors"], scene.buffer.views, [scene.buffer.data])
    data = np.asarray(data).reshape(row["count"], -1)
    return data, {k: row[k] for k in ("componentType", "type", "normalized") if k in row}


def add(scene, data, form, *, bounds=False, indices=False):
    data = np.ascontiguousarray(data)
    width = data.shape[1] * data.itemsize
    pad = -width % 4                                  # rows of a vertex attribute start on four bytes
    body = np.pad(data.view(np.uint8).reshape(len(data), width), ((0, 0), (0, pad))).tobytes() if pad and not indices else data.tobytes()
    view = scene.buffer.append(body, 34963 if indices else 34962)
    if pad and not indices:
        scene.buffer.views[view]["byteStride"] = width + pad
    row = {"bufferView": view, "count": len(data), **form}
    if bounds:
        row.update(min=data.min(0).tolist(), max=data.max(0).tolist())
    scene.doc["accessors"].append(row)
    return len(scene.doc["accessors"]) - 1


def some_triangles(scene, prim, chosen):
    """A copy of one primitive with the chosen triangles in their old order and only the corners they use."""
    att = prim["attributes"]
    count = scene.doc["accessors"][att["POSITION"]]["count"]
    faces = (raw(scene, prim["indices"])[0].astype(np.int64) if "indices" in prim else np.arange(count)).reshape(-1, 3)[chosen]
    used, faces = np.unique(faces, return_inverse=True)
    out = {k: v for k, v in prim.items() if k not in ("attributes", "indices")}
    out["attributes"] = {}
    for key, index in att.items():
        data, form = raw(scene, index)
        out["attributes"][key] = add(scene, data[used], form, bounds=key == "POSITION")
    out["indices"] = add(scene, faces.reshape(-1, 1).astype("<u4"), {"componentType": 5125, "type": "SCALAR"}, indices=True)
    return out


def regroup(whole, label, names):
    """Give each triangle to the part `names[label]`. Returns (scene to write, {part: [node names]}, {part: source rows}).
    `source rows` are triangle numbers of `whole` in the order in which the part now stores them."""
    scene = EditScene(whole.path)
    taken = {scene.nodes[i].get("name") for i in scene.active()} - set(whole.names.values())
    clash = taken & set(names)
    if clash:
        raise ValueError(f"the model already has other nodes named {sorted(clash)}; choose other part names")
    plan = {}                                       # (part, place in the tree) -> primitives, triangle numbers
    for node, prim, first, batch in whole.batches:
        own = label[first:first + len(batch.points)]
        source = scene.doc["meshes"][scene.nodes[node]["mesh"]]["primitives"][prim]
        place = (scene.parent(node), *(str(scene.nodes[node].get(k)) for k in LOCAL))
        for k in np.unique(own):
            chosen = np.flatnonzero(own == k)
            row = plan.setdefault((names[k], place), (node, [], []))
            row[1].append(some_triangles(scene, source, chosen))
            row[2].append(chosen + first)
    for node in dict.fromkeys(n for n, *_ in whole.batches):
        scene.nodes[node]["name"] = f"\0{node}"     # free the old names
    places = {}
    for (name, place), row in plan.items():
        places.setdefault(name, []).append(row)
    nodes, rows = {}, {}
    for name in names:
        for number, (node, prims, chosen) in enumerate(places.get(name, ()), 1):
            leaf = name if len(places[name]) == 1 else f"{name}.{number}"
            new = scene.add_node(leaf, scene.parent(node))
            scene.nodes[new].update({k: scene.nodes[node][k] for k in LOCAL if k in scene.nodes[node]})
            scene.nodes[new]["mesh"] = len(scene.doc["meshes"])
            scene.doc["meshes"].append({"name": leaf, "primitives": prims})
            nodes.setdefault(name, []).append(leaf)
            rows.setdefault(name, []).extend(chosen)
    for node, name in whole.names.items():
        if node in set(whole.node.tolist()):
            scene.remove_mesh(node)
            scene.nodes[node]["name"] = name if name not in names else f"{name}_frame"
    return scene, nodes, {k: np.concatenate(v) for k, v in rows.items()}

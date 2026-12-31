"""Join GLB files into one glTF scene by moving indices. Mesh, rig and clip data stay byte for byte."""
import copy
import math

import glbcheck
import spatial


def shift(value, by):
    """Add offsets to every index field of a glTF fragment."""
    if isinstance(value, list):
        for item in value:
            shift(item, by)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key == "bufferView":
                value[key] = item + by["bufferViews"]
            elif key.lower().endswith("texture") and isinstance(item, dict) and "index" in item:
                item["index"] += by["textures"]
                shift({k: v for k, v in item.items() if k != "index"}, by)
            elif key != "extras":
                shift(item, by)


def triangles(doc, blob):
    """World triangles at rest. A skinned mesh ignores its own node: its joints place it, often with a scale of their own."""
    import numpy as np

    def values(index):
        row = doc["accessors"][index]
        if row["type"] == "MAT4":  # sixteen floats in a line
            row = {**row, "type": "SCALAR", "count": row["count"] * 16}
        found = glbcheck._read_accessor_array(0, [row], doc["bufferViews"], [blob])
        if found is None:
            raise ValueError("scene3d reads uncompressed models. Pack the finished scene instead")
        return found

    def shares(row):
        """Weights as fractions, also when stored as whole numbers."""
        kind = doc["accessors"][row]["componentType"]
        return values(row) / {5121: 255, 5123: 65535}.get(kind, 1)

    stack, worlds, order = [(i, np.eye(4)) for i in doc["scenes"][doc.get("scene", 0)].get("nodes", [])], {}, []
    while stack:
        i, up = stack.pop()
        node = doc["nodes"][i]
        worlds[i] = up @ glbcheck._node_local_matrix(node, i, [])
        order.append(i)
        stack.extend((c, worlds[i]) for c in node.get("children", []))
    for i in order:
        node = doc["nodes"][i]
        if "mesh" not in node:
            continue
        bones = None
        if "skin" in node:
            skin = doc["skins"][node["skin"]]
            bones = np.array([worlds[j] for j in skin["joints"]])
            if "inverseBindMatrices" in skin:
                bones = bones @ np.reshape(values(skin["inverseBindMatrices"]), (-1, 4, 4)).transpose(0, 2, 1)
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            streams = prim["attributes"]
            points = np.asarray(values(streams["POSITION"]), float)
            index = values(prim["indices"]) if "indices" in prim else np.arange(len(points))
            faces = glbcheck._triangle_indices(prim.get("mode", 4), index)
            if bones is not None and "JOINTS_0" in streams:
                whole = np.column_stack((points, np.ones(len(points))))
                sets = [k for k in range(8) if f"JOINTS_{k}" in streams and f"WEIGHTS_{k}" in streams]
                joints = np.hstack([values(streams[f"JOINTS_{k}"]) for k in sets]).astype(int)
                weights = np.hstack([shares(streams[f"WEIGHTS_{k}"]) for k in sets])
                weights = weights / np.maximum(weights.sum(1, keepdims=True), 1e-9)
                points = sum(weights[:, k, None] * np.einsum("nij,nj->ni", bones[joints[:, k], :3], whole)
                             for k in range(joints.shape[1]))
            else:
                points = points @ worlds[i][:3, :3].T + worlds[i][:3, 3]
            yield points[faces]


def top(faces, x, z):
    """Height of the highest surface above a point, or None beside the model."""
    import numpy as np

    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    det = (b[:, 2]-c[:, 2])*(a[:, 0]-c[:, 0]) + (c[:, 0]-b[:, 0])*(a[:, 2]-c[:, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        u = ((b[:, 2]-c[:, 2])*(x-c[:, 0]) + (c[:, 0]-b[:, 0])*(z-c[:, 2])) / det
        v = ((c[:, 2]-a[:, 2])*(x-c[:, 0]) + (a[:, 0]-c[:, 0])*(z-c[:, 2])) / det
    hit = (np.abs(det) > 1e-15) & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
    if not hit.any():
        return None
    y = u*a[:, 1] + v*b[:, 1] + (1-u-v)*c[:, 1]
    return float(y[hit].max())


class Scene:
    LISTS = ("accessors", "images", "samplers", "textures", "materials", "meshes", "cameras")

    def __init__(self):
        self.buffer = spatial.GLBuffer()
        self.doc = {"asset": {"version": "2.0", "generator": "Artpipe"}, "scene": 0, "scenes": [{"nodes": []}],
                    "nodes": []}

    def load(self, doc, blob):
        """Add the shared data of one model and give its index offsets."""
        by = {k: len(self.doc.get(k, [])) for k in self.LISTS}
        by["bufferViews"] = len(self.buffer.views)
        self.buffer.data.extend(bytes(-len(self.buffer.data) % 4))
        start = len(self.buffer.data)
        self.buffer.data.extend(blob or b"")
        for view in doc.get("bufferViews", []):
            self.buffer.views.append({**view, "byteOffset": view.get("byteOffset", 0) + start})
        for key in self.LISTS:
            rows = copy.deepcopy(doc.get(key, []))
            shift(rows, by)
            for row in rows:
                if key == "textures":
                    for name, step in (("source", "images"), ("sampler", "samplers")):
                        if name in row:
                            row[name] += by[step]
                    for ext in row.get("extensions", {}).values():
                        if "source" in ext:
                            ext["source"] += by["images"]
                if key == "meshes":
                    for prim in row["primitives"]:
                        for group in (prim["attributes"], *prim.get("targets", [])):
                            for name in group:
                                group[name] += by["accessors"]
                        if "indices" in prim:
                            prim["indices"] += by["accessors"]
                        if "material" in prim:
                            prim["material"] += by["materials"]
            if rows:
                self.doc.setdefault(key, []).extend(rows)
        for key in ("extensionsUsed", "extensionsRequired"):
            merged = sorted({*self.doc.get(key, []), *doc.get(key, [])} - {"KHR_lights_punctual"})
            if merged:
                self.doc[key] = merged
        return by

    def add(self, doc, by, name, matrix):
        first = len(self.doc["nodes"]) + 1
        self.doc["scenes"][0]["nodes"].append(first - 1)
        roots = doc["scenes"][doc.get("scene", 0)].get("nodes", [])
        self.doc["nodes"].append({"name": name, "children": [r + first for r in roots],
                                  "matrix": matrix.T.ravel().tolist()})
        skins = len(self.doc.get("skins", []))
        for node in copy.deepcopy(doc["nodes"]):
            node.get("extensions", {}).pop("KHR_lights_punctual", None)
            if not node.get("extensions", True):
                node.pop("extensions")
            if "children" in node:
                node["children"] = [c + first for c in node["children"]]
            if "mesh" in node:
                node["mesh"] += by["meshes"]
            if "camera" in node:
                node["camera"] += by["cameras"]
            if "skin" in node:
                node["skin"] += skins
            self.doc["nodes"].append(node)
        for skin in copy.deepcopy(doc.get("skins", [])):
            skin["joints"] = [j + first for j in skin["joints"]]
            if "skeleton" in skin:
                skin["skeleton"] += first
            if "inverseBindMatrices" in skin:
                skin["inverseBindMatrices"] += by["accessors"]
            self.doc.setdefault("skins", []).append(skin)
        for i, clip in enumerate(copy.deepcopy(doc.get("animations", []))):
            clip["name"] = f"{name}: {clip.get('name', i)}"
            for sampler in clip["samplers"]:
                sampler["input"] += by["accessors"]
                sampler["output"] += by["accessors"]
            for channel in clip["channels"]:
                if "node" in channel["target"]:
                    channel["target"]["node"] += first
            self.doc.setdefault("animations", []).append(clip)


def floor(scene, side, colour):
    import numpy as np

    h = side / 2
    points = np.array([[-h, 0, -h], [-h, 0, h], [h, 0, h], [h, 0, -h]], "<f4")
    rgb = np.array([int(colour[i:i+2], 16) / 255 for i in (1, 3, 5)])
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    buffer = spatial.GLBuffer()

    def accessor(values, kind, component, **more):
        return dict(bufferView=buffer.append(values.tobytes()), componentType=component, count=len(values),
                    type=kind, **more)

    doc = {"scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}], "materials": [{"name": "Ground", "pbrMetallicRoughness": {
        "baseColorFactor": [*linear.tolist(), 1], "metallicFactor": 0, "roughnessFactor": .9}}],
        "accessors": [accessor(points, "VEC3", 5126, min=points.min(0).tolist(), max=points.max(0).tolist()),
                      accessor(np.tile(np.array([[0, 1, 0]], "<f4"), (4, 1)), "VEC3", 5126),
                      accessor(np.array([[0, 0], [0, 1], [1, 1], [1, 0]], "<f4"), "VEC2", 5126),
                      accessor(np.array([0, 1, 2, 0, 2, 3], "<u2"), "SCALAR", 5123)],
        "meshes": [{"name": "Ground", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                                                      "indices": 3, "material": 0}]}]}
    doc["bufferViews"] = buffer.views
    scene.add(doc, scene.load(doc, bytes(buffer.data)), "Ground", np.eye(4))


def row(boxes, gap):
    """Side by side along x, centred, standing on height zero."""
    space = max(b[1][0] - b[0][0] for b in boxes) * gap
    x, places = 0.0, []
    for i, (low, high) in enumerate(boxes):
        places.append({"model": i, "at": [x + (high[0] - low[0]) / 2, 0]})
        x += high[0] - low[0] + space
    for item in places:
        item["at"][0] -= (x - space) / 2
    return places


def run(step, dest, resolve, render):
    import numpy as np

    loaded, scene = [], Scene()
    for ref in step["models"]:
        path = resolve(ref)
        doc, blob, _ = glbcheck._parse_glb_container(path)
        if any(k.startswith("VRM") for k in doc.get("extensions", {})):
            raise ValueError(f"{path.name} is a VRM avatar. Use its GLB from before the VRM export")
        if odd := {"EXT_mesh_gpu_instancing", "KHR_materials_variants"} & set(doc.get("extensionsUsed", [])):
            raise ValueError(f"{path.name} uses {', '.join(sorted(odd))}. Run meshimport on it first")
        faces = np.concatenate(list(triangles(doc, blob)) or [np.empty((0, 3, 3))])
        if not len(faces):
            raise ValueError(f"{path.name} has no faces")
        loaded.append((doc, scene.load(doc, blob), faces, (faces.min((0, 1)), faces.max((0, 1)))))
    report, standing = [], {}
    for i, item in enumerate(step["place"] or row([m[3] for m in loaded], step["gap"])):
        doc, by, faces, (low, high) = loaded[item["model"]]
        size = item.get("scale", 1.0)
        if "height" in item:
            if high[1] - low[1] <= 0:
                raise ValueError(f"place[{i}] is flat. Use scale")
            size = item["height"] / (high[1] - low[1])
        angle = math.radians(item.get("turn", 0))
        turn = np.array([[math.cos(angle), 0, math.sin(angle)], [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]])
        at = item.get("at", [0, 0])
        x, z = at[0], at[-1]
        y = at[1] if len(at) == 3 else 0.0
        if "on" in item:
            y = top(standing[item["on"]], x, z)
            if y is None:
                raise ValueError(f"place[{i}] is beside {item['on']}. Its box is "
                                 f"{next(r['box_m'] for r in report if r['name'] == item['on'])}")
        # The foot point is the middle of the underside.
        foot = np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])
        matrix = np.eye(4)
        matrix[:3, :3] = turn * size
        matrix[:3, 3] = np.array([x, y, z]) - matrix[:3, :3] @ foot
        name = item.get("name", f"object_{i}")
        scene.add(doc, by, name, matrix)
        world = faces @ matrix[:3, :3].T + matrix[:3, 3]
        standing[name] = world
        report.append({"name": name, "model": item["model"], "at_m": [x, y, z], "turn": item.get("turn", 0),
                       "scale": size, "box_m": [world.min((0, 1)).tolist(), world.max((0, 1)).tolist()]})
    if step.get("ground"):
        floor(scene, step["ground"], step["ground_color"])
    out = dest / "scene.glb"
    scene.buffer.write(out, scene.doc)
    info, errors = glbcheck._inspect(out, allow_open=True, check_quality=False)
    if errors:
        raise ValueError("; ".join(errors))
    touching = [[a["name"], b["name"]] for i, a in enumerate(report) for b in report[i+1:]
                if all(min(a["box_m"][1][k], b["box_m"][1][k]) - max(a["box_m"][0][k], b["box_m"][0][k]) > 1e-4
                       for k in range(3))]
    spatial.write_json(dest / "scene.json", {"objects": report, "overlapping_boxes": touching,
                                             "triangles": info["geometry"]["triangles"],
                                             "clips": [c["name"] for c in scene.doc.get("animations", [])]})
    return out

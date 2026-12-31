"""Create position targets on the registered GLB before Blender binds it."""
from pathlib import Path
import glbcheck
import glb_animation


def prepare(source, targets, path):
    import numpy as np

    doc, data, _ = glbcheck._parse_glb_container(source)
    buffer = glb_animation.binary_buffer(source, doc)
    report = []

    def geometry(model, blob):
        if len(model.get("buffers", [])) != 1 or "uri" in model["buffers"][0]:
            raise ValueError("Use a single binary GLB buffer for registered morphs")

        def read(index):
            if "sparse" in model["accessors"][index]:
                raise ValueError("Use dense registered positions and indices")
            return glbcheck._read_accessor_array(index, model["accessors"], model["bufferViews"], [blob])

        parents = {c: i for i, node in enumerate(model["nodes"]) for c in node.get("children", [])}
        meshes = {}
        errors = []
        for i, node in enumerate(model["nodes"]):
            if "mesh" not in node:
                continue
            if node["mesh"] in meshes:
                raise ValueError("Make registered mesh instances unique")
            matrix = glbcheck._node_local_matrix(node, i, errors)
            while i in parents:
                i = parents[i]
                matrix = glbcheck._node_local_matrix(model["nodes"][i], i, errors) @ matrix
            meshes[node["mesh"]] = matrix
        if errors or len(meshes) != len(model["meshes"]):
            raise ValueError("Expected one node per registered mesh")
        for i, mesh in enumerate(model["meshes"]):
            for j, prim in enumerate(mesh["primitives"]):
                if prim.get("mode", 4) != 4:
                    raise ValueError("Registered targets require triangles")
                points = read(prim["attributes"]["POSITION"])
                if points.dtype.kind != "f":
                    raise ValueError("Registered targets require float positions")
                faces = read(prim["indices"]) if "indices" in prim else np.arange(len(points))
                yield (i, j), points, faces, meshes[i]

    base = list(geometry(doc, data))
    for mesh in doc["meshes"]:
        mesh.setdefault("extras", {})["targetNames"] = [t["name"] for t in targets]
        mesh["weights"] = [0.] * len(targets)

    for target in targets:
        other, blob, _ = glbcheck._parse_glb_container(Path(target["input"]))
        full = list(geometry(other, blob))
        if len(base) != len(full):
            raise ValueError("Registered meshes must have the same primitives")
        neutral, expression = [], []
        peak = 0.
        for (key, points, indices, world), (other_key, end, faces, frame) in zip(base, full):
            if key != other_key or points.shape != end.shape or not np.array_equal(indices, faces):
                raise ValueError("Registered targets must preserve vertex order and triangle indices")
            if not np.allclose(world, frame, rtol=1e-6, atol=1e-7):
                raise ValueError("Registered targets must share the same node transforms")
            delta = (end - points).astype("<f4")
            if not np.isfinite(delta).all():
                raise ValueError("Invalid morph displacement")
            view = buffer.append(delta.tobytes(), 34962)
            accessor = dict(bufferView=view, type="VEC3", componentType=5126, count=len(points),
                            min=delta.min(axis=0).tolist(), max=delta.max(axis=0).tolist())
            i, j = key
            prim = doc["meshes"][i]["primitives"][j]
            prim.setdefault("targets", []).append({"POSITION": len(doc["accessors"])})
            doc["accessors"].append(accessor)
            basis = world[:3, :3].T
            neutral.append(points @ basis + world[:3, 3])
            expression.append(end @ basis + world[:3, 3])
            peak = max(peak, float(np.linalg.norm((points+delta-end) @ basis, axis=1).max()))
        pairs = []
        start, finish = np.vstack(neutral), np.vstack(expression)
        for a, b in target.get("pairs", []):
            if max(a, b) >= len(start):
                raise ValueError("Morph pair index exceeds registered vertex count")
            pairs.append(dict(indices=[a, b], neutral_m=float(np.linalg.norm(start[a]-start[b])),
                              full_m=float(np.linalg.norm(finish[a]-finish[b]))))
        report.append(dict(name=target["name"], max_landmark_error_m=peak, pairs=pairs,
                           max_displacement_m=float(np.linalg.norm(start-finish, axis=1).max())))
    buffer.write(path, doc)
    return report

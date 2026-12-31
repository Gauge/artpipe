"""Targeted edits on embedded glTF buffers, without importing a scene."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import glb_animation as animation
import glbcheck


def clip(doc, name):
    found = [a for a in doc.get("animations", []) if a.get("name") == name]
    if len(found) != 1:
        raise ValueError(f"Missing or ambiguous clip {name}")
    return found[0]


def joint(doc, name):
    idx = animation.joints(doc).get(name)
    if idx is None:
        raise ValueError(f"Missing or ambiguous joint {name}")
    return idx


def read(doc, buf, idx):
    if "sparse" in doc["accessors"][idx]:
        raise ValueError("Expand sparse animation or skin data first")
    values = glbcheck._read_accessor_array(idx, doc["accessors"], doc["bufferViews"], [buf.data])
    if values is None:
        raise ValueError("Expected dense embedded data")
    return values.copy()


def retime(doc, buf, row):
    action = clip(doc, row["clip"])
    joints = {joint(doc, name) for name in row["joints"]}
    source, dest = np.asarray(row["keys"], dtype="<f4").T
    if np.any(np.diff(source) <= 0) or np.any(np.diff(dest) <= 0):
        raise ValueError("Retime knots collapse on the float32 clock")
    changed = set()
    for ch in action["channels"]:
        idx, path = ch["target"]["node"], ch["target"]["path"]
        if idx not in joints or path == "weights":
            continue
        sampler = action["samplers"][ch["sampler"]]
        mode = sampler.get("interpolation", "LINEAR")
        if mode not in ("STEP", "LINEAR"):
            raise ValueError("Retime needs LINEAR or STEP joint tracks")
        t = read(doc, buf, sampler["input"])
        knots = source[(source > t[0]) & (source < t[-1])]
        # Preserve the path exactly when a rate change bisects a segment.
        times = np.union1d(t, knots) if mode == "LINEAR" else t
        new = np.interp(times, source, dest).astype("<f4")
        outside = (times < source[0]) | (times > source[-1])
        new[outside] = times[outside]
        if np.any(np.diff(new) <= 0):
            raise ValueError("Retime collapsed adjacent samples")
        changed.add(idx)
        if np.array_equal(new, t):
            continue
        updated = dict(sampler, input=animation.accessor(buf, doc, new, "SCALAR", bounds=True))
        if len(times) != len(t):
            values = read(doc, buf, sampler["output"])
            if path == "rotation":
                output = Slerp(t, Rotation.from_quat(values))(times).as_quat()
            else:
                output = np.column_stack([np.interp(times, t, v) for v in values.T])
            updated["output"] = animation.accessor(buf, doc, output, "VEC4" if path == "rotation" else "VEC3")
        # Samplers can be shared even by channels on different joints.
        if sum(other["sampler"] == ch["sampler"] for other in action["channels"]) > 1:
            ch["sampler"] = len(action["samplers"])
            action["samplers"].append(updated)
        else:
            action["samplers"][ch["sampler"]] = updated
    if changed != joints:
        raise ValueError("Each retimed joint needs a TRS channel in the selected clip")


def attach(doc, buf, rows):
    """Bind indexed shells only. Preserve other influences, including secondary sets."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from retarget_skin import seam_groups

    groups = {}
    for row in rows:
        nodes = [n for n in doc["nodes"] if n.get("name") == row["node"] and "mesh" in n]
        if len(nodes) != 1 or "skin" not in nodes[0]:
            raise ValueError(f"Expected one skinned mesh node {row['node']}")
        node, = nodes
        if sum(n.get("mesh") == node["mesh"] for n in doc["nodes"]) != 1:
            raise ValueError("Attachments require a non-instanced mesh")
        groups.setdefault((node["mesh"], node["skin"], row["primitive"]), []).append(row)

    report = []
    for (mesh, skin, primitive), edits in groups.items():
        prims = doc["meshes"][mesh]["primitives"]
        if primitive >= len(prims) or prims[primitive].get("mode", 4) != 4:
            raise ValueError("Expected a triangle primitive")
        p = prims[primitive]
        attrs = p["attributes"]
        if not {"JOINTS_0", "WEIGHTS_0"} <= attrs.keys():
            raise ValueError("The selected primitive needs skin weights")
        pts = read(doc, buf, attrs["POSITION"])
        indices = read(doc, buf, p["indices"]) if "indices" in p else np.arange(len(pts))
        faces = indices.reshape(-1, 3)
        a = list(indices)
        b = list(np.roll(faces, 1, axis=1).ravel())
        for copies in seam_groups(pts, faces):
            a.extend(copies[1:])
            b.extend([copies[0]] * (len(copies)-1))
        graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(pts), len(pts)))
        _, labels = connected_components(graph, directed=False)
        selected = np.full(len(pts), -1)
        for row in edits:
            if max(row["vertices"]) >= len(pts):
                raise ValueError("Attachment vertex outside primitive")
            mask = np.isin(labels, labels[row["vertices"]])
            if np.any(selected[mask] != -1):
                raise ValueError("Attachment selections overlap")
            selected[mask] = doc["skins"][skin]["joints"].index(joint(doc, row["joint"]))
            report.append(dict(row, count=int(mask.sum())))
        mask = selected >= 0
        for key, idx in list(attrs.items()):
            if not key.startswith(("JOINTS_", "WEIGHTS_")):
                continue
            values = read(doc, buf, idx)
            values[mask] = 0
            spec = dict(doc["accessors"][idx])
            if key == "JOINTS_0":
                if selected.max() > np.iinfo(values.dtype).max:
                    values = values.astype("<u2")
                    spec["componentType"] = 5123
                values[mask, 0] = selected[mask]
            elif key == "WEIGHTS_0":
                values[mask, 0] = 1 if values.dtype.kind == "f" else np.iinfo(values.dtype).max
            for bound in ("min", "max"):
                spec.pop(bound, None)
            spec.update(bufferView=buf.append(values.tobytes(), 34962), byteOffset=0)
            attrs[key] = len(doc["accessors"])
            doc["accessors"].append(spec)
    return report

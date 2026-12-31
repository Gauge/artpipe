"""Append glTF joint tracks without re-exporting geometry or materials."""
import struct

import spatial


def self_contained(source):
    doc = spatial.glb_info(source)
    if (len(doc.get("buffers", [])) != 1 or
            any("uri" in item for k in ("images", "buffers") for item in doc.get(k, []))):
        raise ValueError("Expected a self-contained GLB")
    return doc


def skin(source):
    doc = self_contained(source)
    if not doc.get("skins"):
        raise ValueError("Expected a self-contained skinned GLB")
    return doc


def joints(doc):
    indices = {i for s in doc["skins"] for i in s["joints"]}
    names = {}
    for i in sorted(indices):
        name = doc["nodes"][i].get("name")
        if name:
            names[name] = i if name not in names else None
    return names


def animate(source, doc, target, actions):
    """actions yields (name, fps, {node index: absolute local xyzw samples})."""
    buffer = binary_buffer(source, doc)
    for name, fps, tracks in actions:
        if any(a.get("name") == name for a in doc.get("animations", [])):
            raise ValueError(f"Animation already exists: {name}")
        action = dict(name=name, channels=[], samplers=[])
        append_tracks(buffer, doc, action, fps, {(i, "rotation"): q for i, q in tracks.items()})
        doc.setdefault("animations", []).append(action)
    buffer.write(target, doc)


def binary_buffer(source, doc):
    buffer = spatial.GLBuffer()
    buffer.views = doc["bufferViews"]
    with source.open("rb") as f:
        f.seek(12)
        length, = struct.unpack("<I", f.read(4))
        f.seek(20 + length)
        size, tag = struct.unpack("<I4s", f.read(8))
        buffer.data.extend(f.read(size))
        if tag != b"BIN\0" or size != len(buffer.data) or size < doc["buffers"][0]["byteLength"]:
            raise ValueError("Invalid binary buffer")

    return buffer


def add_clip(doc, name, replace=False, **fields):
    """Replace at the original index, so unrelated clip selectors stay valid."""
    clips = doc.setdefault("animations", [])
    matches = [i for i, clip in enumerate(clips) if clip.get("name") == name]
    if matches and (not replace or len(matches) != 1):
        raise ValueError(f"Existing or ambiguous animation: {name}")
    action = dict(name=name, channels=[], samplers=[], **fields)
    if matches:
        clips[matches[0]] = action
    else:
        clips.append(action)
    return action


def morph_tracks(doc, curves):
    """Expand only the meshes with matching targets. glTF stores all weights together."""
    import numpy as np

    pending = list(doc["scenes"][doc.get("scene", 0)]["nodes"])
    missing = set(curves)
    tracks = {}
    while pending:
        idx = pending.pop()
        node = doc["nodes"][idx]
        pending.extend(node.get("children", []))
        if "mesh" not in node:
            continue
        mesh = doc["meshes"][node["mesh"]]
        names = mesh.get("extras", {}).get("targetNames", [])
        if not set(names).intersection(curves):
            continue
        if (len(set(names)) != len(names)
                or any(len(p.get("targets", [])) != len(names) for p in mesh["primitives"])):
            raise ValueError("Expected one unique name per morph target")
        defaults = node.get("weights", mesh.get("weights", [0]*len(names)))
        values = np.tile(np.asarray(defaults, dtype=float), (len(next(iter(curves.values()))), 1))
        for i, name in enumerate(names):
            if name in curves:
                values[:, i] = curves[name]
                missing.discard(name)
        tracks[idx, "weights"] = values
    if missing:
        raise ValueError(f"Missing GLB targets {sorted(missing)}")
    return tracks


def accessor(buffer, doc, values, kind, bounds=False):
    import numpy as np

    array = np.asarray(values, dtype="<f4")
    if not np.isfinite(array).all():
        raise ValueError("Non-finite motion sample")
    fields = dict(min=[float(array.min())], max=[float(array.max())]) if bounds else {}
    doc["accessors"].append(dict(bufferView=buffer.append(array.tobytes()), type=kind,
                                 componentType=5126, count=len(values), **fields))
    return len(doc["accessors"]) - 1


def append_tracks(buffer, doc, action, fps, tracks, times=None):
    import numpy as np

    if times is None:
        times = np.arange(len(next(iter(tracks.values()))), dtype="<f4") / fps
    times = np.asarray(times, dtype="<f4")
    if times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Expected strictly increasing nonnegative sample times after float32 export")
    clock = accessor(buffer, doc, times, "SCALAR", bounds=True)
    for (node, path), values in tracks.items():
        if len(values) != len(times) or (path != "weights" and "matrix" in doc["nodes"][node]):
            raise ValueError("Expected synchronized samples on TRS joints")
        action["channels"].append(dict(sampler=len(action["samplers"]), target=dict(node=node, path=path)))
        if path == "weights":
            output = accessor(buffer, doc, np.ravel(values), "SCALAR")
        else:
            output = accessor(buffer, doc, values, "VEC4" if path == "rotation" else "VEC3")
        action["samplers"].append(dict(input=clock, output=output))


def swing(source, target):
    import numpy as np
    from scipy.spatial.transform import Rotation

    if min(np.linalg.norm(source), np.linalg.norm(target)) < 1e-7:
        raise ValueError("Cannot align a zero-length limb")
    a = source / np.linalg.norm(source)
    b = target / np.linalg.norm(target)
    axis = np.cross(a, b)
    if np.linalg.norm(axis) < 1e-7:
        if a @ b >= 0:
            return np.eye(3)
        axis = np.cross(a, np.eye(3)[np.argmin(abs(a))])
    angle = np.arccos(np.clip(a @ b, -1, 1))
    return Rotation.from_rotvec(axis * angle / np.linalg.norm(axis)).as_matrix()


def posed(step, doc):
    from scipy.spatial.transform import Rotation

    names = joints(doc)
    for clip in step["clips"]:
        if not isinstance(clip, dict) or "keys" not in clip:
            continue
        poses = [step["poses"][name] for name in clip["keys"]]
        tracks = {}
        for name in sorted(set().union(*poses) or set(list(names)[:1])):
            index = names.get(name)
            if index is None:
                raise ValueError(f"Missing or ambiguous joint: {name}")
            rest = Rotation.from_quat(doc["nodes"][index].get("rotation", [0, 0, 0, 1]))
            delta = Rotation.from_euler("xyz", [p.get(name, [0, 0, 0]) for p in poses], degrees=True)
            tracks[index] = (rest * delta).as_quat()
        if not tracks:
            raise ValueError("Expected a named joint")
        yield clip["name"], clip.get("fps", step.get("fps", 12)), tracks

"""Read a GLB as named solid parts and follow them through its movement. Positions are glTF metres with Y up."""
import json
from pathlib import Path
import struct

import numpy as np

CODES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def spun(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(a, b, share):
    similarity = float(a @ b)
    if similarity < 0:
        b, similarity = -b, -similarity
    if similarity > 1 - 1e-8:
        return a + (b - a) * share
    angle = np.arccos(similarity)
    return (np.sin((1 - share) * angle) * a + np.sin(share * angle) * b) / np.sin(angle)


def placed(node):
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    out = np.eye(4)
    out[:3, :3] = spun(node.get("rotation", (0, 0, 0, 1))) * np.array(node.get("scale", (1, 1, 1)), float)
    out[:3, 3] = node.get("translation", (0, 0, 0))
    return out


def scene_nodes(doc):
    """Return the active scene's node indices in their original table order."""
    nodes = doc.get("nodes", [])
    scenes = doc.get("scenes")
    if not scenes:
        return list(range(len(nodes)))
    pending = list(scenes[doc.get("scene", 0)].get("nodes", []))
    reachable = set()
    while pending:
        index = pending.pop()
        if index not in reachable:
            reachable.add(index)
            pending.extend(nodes[index].get("children", []))
    return sorted(reachable)


def scene_clips(doc, active):
    """Clips and their channels that drive a reachable node."""
    for clip in doc.get("animations", []):
        channels = [row for row in clip["channels"] if row["target"].get("node") in active]
        if channels:
            yield clip, channels


class Model:
    """`parts` maps a name to (vertices at rest, triangles). `names` are the parts wanted: a mesh below a node of
    such a name belongs to it, any other mesh counts under the name of its own node."""

    def __init__(self, path, names=(), *, scene_only=False):
        data = Path(path).read_bytes()
        if data[:4] != b"glTF" or len(data) < 28:
            raise ValueError(f"{path} is not a GLB file")
        size, = struct.unpack_from("<I", data, 12)
        self.doc, self.data = json.loads(data[20:20 + size]), data[28 + size:]
        extra = {"KHR_draco_mesh_compression", "EXT_meshopt_compression"} & set(self.doc.get("extensionsRequired", []))
        if extra:
            raise ValueError(f"{path} is packed ({', '.join(sorted(extra))}). Hand in the plain GLB")
        self.nodes = self.doc.get("nodes", [])
        reachable = set(scene_nodes(self.doc))
        self.active = reachable if scene_only else set(range(len(self.nodes)))
        self.above = {child: i for i, node in enumerate(self.nodes) if i in self.active
                      for child in node.get("children", [])}
        self.rest = self.world({})
        self.pieces = []            # (part, node, vertices as stored, joints, weights)
        groups, wanted = {}, set(names)
        for i, node in enumerate(self.nodes):
            if i not in reachable or "mesh" not in node:
                continue
            name, up = node.get("name", f"node{i}"), i
            while up is not None:
                if self.nodes[up].get("name") in wanted:
                    name = self.nodes[up]["name"]
                    break
                up = self.above.get(up)
            for prim in self.doc["meshes"][node["mesh"]]["primitives"]:
                if prim.get("mode", 4) != 4:
                    continue
                points = self.read(prim["attributes"]["POSITION"]).astype(float)
                faces = self.read(prim["indices"]).reshape(-1, 3).astype(int) if "indices" in prim else np.arange(len(points)).reshape(-1, 3)
                skin = None
                if "skin" in node and "JOINTS_0" in prim["attributes"]:
                    weights = self.read(prim["attributes"]["WEIGHTS_0"]).astype(float)
                    skin = self.doc["skins"][node["skin"]], self.read(prim["attributes"]["JOINTS_0"]).astype(int), weights / np.maximum(weights.sum(1, keepdims=True), 1e-9)
                if skin is None and np.linalg.det(self.rest[i][:3, :3]) < 0:
                    faces = faces[:, [0, 2, 1]]
                self.pieces.append((name, i, points, skin))
                groups.setdefault(name, []).append((faces, len(self.pieces) - 1))
        start, self.slices, faces = {}, {}, {}
        for name, rows in groups.items():
            total, tris = 0, []
            for f, piece in rows:
                tris.append(f + total)
                self.slices.setdefault(name, []).append(piece)
                total += len(self.pieces[piece][2])
            faces[name] = np.concatenate(tris)
        self.faces = faces
        at = self.vertices(self.rest)
        self.parts = {name: (at[name], faces[name]) for name in faces}
        self.clips = [clip.get("name", str(i)) for i, clip in enumerate(self.doc.get("animations", []))]

    def read(self, index):
        row = self.doc["accessors"][index]
        if "sparse" in row:
            raise ValueError(f"sparse accessor {index} is unsupported; export the GLB with dense accessors")
        kind, wide = np.dtype(CODES[row["componentType"]]), WIDTH[row["type"]]
        out = np.zeros((row["count"], wide), kind)
        if "bufferView" in row:
            view = self.doc["bufferViews"][row["bufferView"]]
            start, step = view.get("byteOffset", 0) + row.get("byteOffset", 0), view.get("byteStride") or kind.itemsize * wide
            raw = np.frombuffer(self.data, "u1", (row["count"] - 1) * step + kind.itemsize * wide, start)
            grid = np.lib.stride_tricks.as_strided(raw, (row["count"], kind.itemsize * wide), (step, 1))
            out = np.ascontiguousarray(grid).view(kind).reshape(row["count"], wide)
        if row.get("normalized"):
            out = out.astype(float) / np.iinfo(kind).max
        return out

    def world(self, changed):
        out = {}

        def at(i):
            if i not in out:
                own = placed({**self.nodes[i], **changed.get(i, {})})
                out[i] = own if i not in self.above else at(self.above[i]) @ own
            return out[i]
        for i in sorted(self.active):
            at(i)
        return out

    def vertices(self, world):
        got = []
        for _, node, points, skin in self.pieces:
            if skin is None:
                got.append(points @ world[node][:3, :3].T + world[node][:3, 3])
                continue
            info, joints, weights = skin
            back = self.read(info["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1) if "inverseBindMatrices" in info else np.tile(np.eye(4), (len(info["joints"]), 1, 1))
            bones = np.array([world[j] @ b for j, b in zip(info["joints"], back)])
            whole = np.einsum("nk,nkij->nij", weights, bones[joints])
            got.append(np.einsum("nij,nj->ni", whole[:, :3, :3], points) + whole[:, :3, 3])
        return {name: np.concatenate([got[p] for p in pieces]) for name, pieces in self.slices.items()}

    def moments(self, count, clip=0, *, include_keys=False):
        """World matrices at even times, optionally including every key and STEP left limit."""
        clip = self.doc["animations"][clip]
        tracks = [(c["target"].get("node"), c["target"]["path"], self.read(s["input"]).reshape(-1).astype(float), self.read(s["output"]).astype(float), s.get("interpolation", "LINEAR"))
                  for c in clip["channels"] for s in [clip["samplers"][c["sampler"]]] if c["target"]["path"] in ("translation", "rotation", "scale")]
        end = max(t[2][-1] for t in tracks)
        samples = np.linspace(0, end, count)
        if include_keys:
            keys = np.unique(np.concatenate([times for _, _, times, _, _ in tracks]))
            # GLB times are float32. Keep the exact authored sample when a
            # regular sample rounds to that time.
            regular = samples[~np.isin(samples.astype(np.float32), keys)]
            before_steps = [np.nextafter(times[1:], -np.inf)
                            for _, _, times, _, way in tracks if way == "STEP"]
            samples = np.unique(np.concatenate([keys, regular, *before_steps]))
        for now in samples:
            changed = {}
            for node, path, times, values, way in tracks:
                key = max(int(np.searchsorted(times, now, "right")) - 1, 0)
                if way == "STEP":
                    changed.setdefault(node, {})[path] = values[key]
                    continue
                i = min(key, max(0, len(times) - 2))
                j = min(i + 1, len(times) - 1)
                span = times[j] - times[i]
                u = float(np.clip((now - times[i]) / span, 0, 1)) if span else 0.
                if way == "CUBICSPLINE":
                    a, b = values[3 * i + 1], values[3 * j + 1]
                    outgoing, incoming = values[3 * i + 2], values[3 * j]
                    value = ((1 - u) ** 2 * ((1 + 2 * u) * a + u * span * outgoing)
                             + u ** 2 * ((3 - 2 * u) * b + (u - 1) * span * incoming))
                else:
                    a, b = values[i], values[j]
                    if path == "rotation":
                        value = slerp(a, b, u)
                    else:
                        value = a + (b - a) * u
                changed.setdefault(node, {})[path] = value
            yield self.world(changed)

    def poses(self, count, table=None):
        """[{part: (matrix from rest, largest leftover)}]. The leftover tells how far a part bends instead of moving stiffly.

        `table` is a motion.json: a list of poses, each {part: [{"turn": degrees, "axis": [x,y,z], "at": [x,y,z]} or {"move": [x,y,z]}, ...]}."""
        if table is not None:
            return [{name: (steps(pose.get(name, [])), 0.) for name in self.parts} for pose in evenly(table, count)]
        if not self.clips:
            return []
        out = []
        for world in self.moments(count, include_keys=True):
            now, row = self.vertices(world), {}
            for name, (rest, _) in self.parts.items():
                row[name] = stiff(rest, now[name])
            out.append(row)
        return out


def evenly(rows, count):
    """All rows when there are enough, never a pose made up between two."""
    return rows if len(rows) >= count else [rows[i] for i in np.linspace(0, len(rows) - 1, count).round().astype(int)] if rows else []


def steps(rows):
    out = np.eye(4)
    for row in rows:
        now = np.eye(4)
        if "turn" in row:
            half, axis = np.radians(row["turn"]) / 2, np.asarray(row["axis"], float) / np.linalg.norm(row["axis"])
            now[:3, :3] = spun([*(np.sin(half) * axis), np.cos(half)])
            now[:3, 3] = np.asarray(row["at"], float) - now[:3, :3] @ np.asarray(row["at"], float)
        else:
            now[:3, 3] = row["move"]
        out = now @ out
    return out


def stiff(a, b):
    """The stiff movement that takes the points a closest to b, and the largest distance left."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    flip = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T)) or 1])
    out = np.eye(4)
    out[:3, :3] = vt.T @ flip @ u.T
    out[:3, 3] = cb - out[:3, :3] @ ca
    return out, float(np.linalg.norm(a @ out[:3, :3].T + out[:3, 3] - b, axis=1).max())

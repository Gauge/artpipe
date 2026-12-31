"""rig.glb: skin and pieces, skeleton with VRM bone names, correcting shapes, face shapes, one clip that shows every pose.
The rule that drives the correcting shapes stands in extras.correctives of the skin mesh; the clip has their weights baked."""

import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .skeleton import ground
from .skin import complete, shares, GROUPS

ONE = {
    "Root": "root",
    "pelvis": "hips",
    "spine_01": "spine",
    "spine_02": "chest",
    "spine_03": "upperChest",
    "neck_01": "neck",
    "head": "head",
    "jaw": "jaw",
    "eye_l": "leftEye",
    "eye_r": "rightEye",
}
TWO = {
    "clavicle": "Shoulder",
    "upperarm": "UpperArm",
    "lowerarm": "LowerArm",
    "hand": "Hand",
    "thigh": "UpperLeg",
    "calf": "LowerLeg",
    "foot": "Foot",
    "ball": "Toes",
    "upperarm_twist_01": "UpperArmTwist",
    "lowerarm_twist_01": "LowerArmTwist",
    "thigh_twist_01": "UpperLegTwist",
    "thumb_01": "ThumbMetacarpal",
    "thumb_02": "ThumbProximal",
    "thumb_03": "ThumbDistal",
    **{
        f"{a}_{n}": b + c
        for a, b in (
            ("index", "Index"),
            ("middle", "Middle"),
            ("ring", "Ring"),
            ("pinky", "Little"),
        )
        for n, c in (("01", "Proximal"), ("02", "Intermediate"), ("03", "Distal"))
    },
}


def vrm(name):
    return ONE.get(name) or {"l": "left", "r": "right"}[name[-1]] + TWO[name[:-2]]


class Glb:
    def __init__(self):
        self.doc = {
            "asset": {"version": "2.0", "generator": "artpipe charrig"},
            "buffers": [],
            "bufferViews": [],
            "accessors": [],
        }
        self.blob = bytearray()
        self.charts = {}

    def view(self, a, target=None):
        while len(self.blob) % 4:
            self.blob += b"\0"
        v = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": a.nbytes}
        self.blob += a.tobytes()
        if target:
            v["target"] = target
        self.doc["bufferViews"].append(v)
        return len(self.doc["bufferViews"]) - 1

    def texture(self, look):
        """A painted picture; two pieces with the same one share it."""
        if look.image not in self.charts:
            d, row = self.doc, {}
            if look.sampler:
                d.setdefault("samplers", []).append(look.sampler)
                row["sampler"] = len(d["samplers"]) - 1
            view = self.view(np.frombuffer(look.image, np.uint8))
            d.setdefault("images", []).append(
                {"bufferView": view, "mimeType": look.mime}
            )
            row["source"] = len(d["images"]) - 1
            d.setdefault("textures", []).append(row)
            self.charts[look.image] = len(d["textures"]) - 1
        return self.charts[look.image]

    def add(self, a, kind, target=None, bounds=False):
        a = np.ascontiguousarray(a)
        c = {"f": 5126, "u": {1: 5121, 2: 5123, 4: 5125}.get(a.itemsize)}[a.dtype.kind]
        r = {
            "bufferView": self.view(a, target),
            "componentType": c,
            "count": len(a),
            "type": kind,
        }
        if bounds:
            q = a.reshape(len(a), -1)
            r["min"] = q.min(0).tolist()
            r["max"] = q.max(0).tolist()
        self.doc["accessors"].append(r)
        return len(self.doc["accessors"]) - 1

    def sparse(self, n, rows, v):
        o = np.argsort(rows)
        rows = rows[o].astype(np.uint32)
        v = v[o].astype(np.float32)
        low = np.minimum(v.min(0), 0) if len(v) else np.zeros(3)
        high = np.maximum(v.max(0), 0) if len(v) else np.zeros(3)
        r = {
            "componentType": 5126,
            "count": n,
            "type": "VEC3",
            "min": low.tolist(),
            "max": high.tolist(),
        }
        if len(rows):
            r["sparse"] = {
                "count": len(rows),
                "indices": {"bufferView": self.view(rows), "componentType": 5125},
                "values": {"bufferView": self.view(v)},
            }
        else:
            r["bufferView"] = self.view(np.zeros((n, 3), np.float32))
        self.doc["accessors"].append(r)
        return len(self.doc["accessors"]) - 1

    def save(self, path):
        while len(self.blob) % 4:
            self.blob += b"\0"
        self.doc["buffers"] = [{"byteLength": len(self.blob)}]
        j = json.dumps(self.doc, separators=(",", ":")).encode()
        j += b" " * (-len(j) % 4)
        Path(path).write_bytes(
            struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(self.blob))
            + struct.pack("<II", len(j), 0x4E4F534A)
            + j
            + struct.pack("<II", len(self.blob), 0x4E4942)
            + bytes(self.blob)
        )


def between_poses(b, a, c, t):
    out = {}
    for n in set(a) | set(c):
        r = Rotation.from_matrix([a.get(n, np.eye(3)), c.get(n, np.eye(3))])
        out[n] = Slerp([0, 1], r)(t).as_matrix()
    return out


def track(b, stops, fps=24, hold=0.35, go=0.45):
    """Every pose reached from rest and left to rest: (time, joints, face shares, height of the root). A stop is (pose, face shares)
    or a function of 0..1 with its seconds for a movement of its own."""
    out = []
    T = 0.0
    rest = ({}, {})
    at = {}

    def put(q, f):
        nonlocal T
        out.append((T, q, f, ground(b, q)))
        T += 1 / fps

    for name, q, f, long in stops:
        at[name] = T + go + hold / 2
        first = q(0.0) if callable(q) else q
        for A, B, d in (
            (rest, (first, f), go),
            ((first, f), None, long or hold),
            ((first, f), rest, go),
        ):
            n = max(int(round(d * fps)), 1)
            for k in range(n):
                t = k / n
                if B is None:
                    put(q(t) if callable(q) else q, f)
                    continue
                t = t * t * (3 - 2 * t)
                put(
                    between_poses(b, A[0], B[0], t),
                    {
                        s: A[1].get(s, 0) * (1 - t) + B[1].get(s, 0) * t
                        for s in set(A[1]) | set(B[1])
                    },
                )
    put({}, {})
    return out, at


def write(
    path,
    b,
    fixes,
    faces,
    piece,
    pieces,
    frames,
    uv=None,
    uv_faces=None,
    rename=True,
    light=None,
    looks=None,
):
    g = Glb()
    d = g.doc
    n = len(b.names)
    nodes = [
        {
            "name": vrm(m) if rename else m,
            "translation": (
                b.heads[j] - (b.heads[b.parents[j]] if b.parents[j] >= 0 else 0)
            ).tolist(),
        }
        for j, m in enumerate(b.names)
    ]
    for j, p in enumerate(b.parents):
        if p >= 0:
            nodes[p].setdefault("children", []).append(j)
    bind = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    bind[:, 3, :3] = -b.heads
    d["skins"] = [
        {
            "joints": list(range(n)),
            "skeleton": 0,
            "inverseBindMatrices": g.add(bind, "MAT4"),
        }
    ]
    W = b.weights
    J = np.argsort(-W, 1)[:, :4]
    w = np.take_along_axis(W, J, 1)
    w /= w.sum(1, keepdims=True)
    J = np.where(w > 0, J, 0)
    t = b.tris
    f = np.cross(
        b.points[t[:, 1]] - b.points[t[:, 0]], b.points[t[:, 2]] - b.points[t[:, 0]]
    )
    N = np.zeros_like(b.points)
    for k in range(3):
        np.add.at(N, t[:, k], f)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    d["meshes"] = []
    tops = []
    S = {
        **{k: (v[0], v[1]) for k, v in (fixes[0] if fixes else {}).items()},
        **(faces or {}),
    }
    order = {}
    d["materials"] = []
    for k, name in enumerate(pieces):
        q = np.flatnonzero((piece[b.faces] == k).all(1))
        corner = b.faces[q]
        if not len(q):
            continue
        if uv is not None:
            keys, inv = np.unique(
                np.c_[corner.ravel(), uv_faces[q].ravel()], axis=0, return_inverse=True
            )
            src, corner_uv = keys[:, 0], uv[keys[:, 1]]
            inv = inv.reshape(-1, 4)
        else:
            corner_uv = None
            src, inv = np.unique(corner, return_inverse=True)
            inv = inv.reshape(-1, 4)
        tri = np.concatenate([inv[:, [0, 1, 2]], inv[:, [0, 2, 3]]]).astype(np.uint32)
        tri = tri[
            (tri[:, 0] != tri[:, 1])
            & (tri[:, 1] != tri[:, 2])
            & (tri[:, 0] != tri[:, 2])
        ]
        at = {
            "POSITION": g.add(b.points[src].astype(np.float32), "VEC3", 34962, True),
            "NORMAL": g.add(N[src].astype(np.float32), "VEC3", 34962),
            "JOINTS_0": g.add(J[src].astype(np.uint8), "VEC4", 34962),
            "WEIGHTS_0": g.add(w[src].astype(np.float32), "VEC4", 34962),
        }
        if light is not None and light[src].min() < 1:
            shade = np.repeat(light[src, None], 4, 1)
            shade[:, 3] = 1
            at["COLOR_0"] = g.add(shade.astype(np.float32), "VEC4", 34962)
        if corner_uv is not None:
            at["TEXCOORD_0"] = g.add(corner_uv.astype(np.float32), "VEC2", 34962)
        have = []
        T = []
        for s, (i, v) in S.items():
            full = np.zeros((len(b.points), 3))
            full[i] = v
            row = full[src]
            r = np.flatnonzero(np.abs(row).max(1) > 1e-6)
            if len(r) or (name == "skin" and s in (faces or {})):
                have.append(s)
                T.append({"POSITION": g.sparse(len(src), r, row[r])})
        two = name in ("teeth_up", "teeth_low", "tongue")
        c = {
            "skin": (0.62, 0.62, 0.62),
            "eye_l": (0.9, 0.9, 0.9),
            "eye_r": (0.9, 0.9, 0.9),
            "teeth_up": (0.88, 0.86, 0.8),
            "teeth_low": (0.88, 0.86, 0.8),
            "tongue": (0.6, 0.25, 0.25),
        }.get(name, (0.6, 0.6, 0.6))
        d["materials"].append(
            {
                "name": name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [*c, 1],
                    "metallicFactor": 0,
                    "roughnessFactor": 0.85,
                },
                "doubleSided": two,
            }
        )
        if look := (looks or {}).get(name):
            d["materials"][-1]["pbrMetallicRoughness"] |= {
                "baseColorFactor": look.factor,
                "roughnessFactor": look.roughness,
                "baseColorTexture": {"index": g.texture(look)},
            }
        prim = {
            "attributes": at,
            "indices": g.add(tri.ravel(), "SCALAR", 34963),
            "material": len(d["materials"]) - 1,
        }
        m = {"name": name, "primitives": [prim]}
        if T:
            prim["targets"] = T
            m["weights"] = [0.0] * len(T)
            m["extras"] = {"targetNames": have}
        if name == "skin" and fixes:
            m["extras"]["correctives"] = {
                "rule": "state of a group = direction of its last bone in the group's parent frame (line) or rotation vector of its joints together (turn); share = distances to the keys times inverse of the keys' distance matrix, cut to 0..1, sum at most 1; key 0 is rest. A shape under together has the product of the shares of its two shapes divided by full, at most 1",
                "groups": {
                    G: {
                        "joints": [
                            vrm(x + (G[-2:] if G[-2:] in ("_l", "_r") else ""))
                            for x in GROUPS[G[:-2] if G[-2:] in ("_l", "_r") else G][2]
                        ],
                        "read": GROUPS[G[:-2] if G[-2:] in ("_l", "_r") else G][1],
                        "keys": np.vstack([K[0], K[1]]).round(5).tolist(),
                        "shapes": [
                            next(
                                (
                                    s
                                    for s, v in fixes[0].items()
                                    if v[2] == G and v[3] == i
                                ),
                                None,
                            )
                            for i in range(len(K[1]))
                        ],
                    }
                    for G, K in fixes[1].items()
                },
                "together": {
                    s: {"shapes": list(v[3][:2]), "full": round(v[3][2], 5)}
                    for s, v in fixes[0].items()
                    if v[2] == "together"
                },
            }
        d["meshes"].append(m)
        order[len(nodes)] = have
        tops.append(len(nodes))
        nodes.append({"name": name, "mesh": len(d["meshes"]) - 1, "skin": 0})
    d["nodes"] = nodes
    d["scenes"] = [{"nodes": [0] + tops}]
    d["scene"] = 0
    if frames:
        roots = np.array([[0, f[3], 0] for f in frames])
        time = g.add(np.array([f[0] for f in frames], np.float32), "SCALAR", None, True)
        Q = [complete(b, f[1]) for f in frames]
        ch, sa = [], []

        def put(node, path, a, kind):
            sa.append(
                {
                    "input": time,
                    "output": g.add(a.astype(np.float32), kind),
                    "interpolation": "LINEAR",
                }
            )
            ch.append({"sampler": len(sa) - 1, "target": {"node": node, "path": path}})

        for j, m in enumerate(b.names):
            if any(m in q for q in Q):
                r = Rotation.from_matrix([q.get(m, np.eye(3)) for q in Q]).as_quat()
                s = np.sign((r[1:] * r[:-1]).sum(1))
                s[s == 0] = 1
                r[1:] *= np.cumprod(s)[:, None]
                put(j, "rotation", r, "VEC4")
        put(0, "translation", b.heads[0] + roots, "VEC3")
        share = []
        for q, f in zip(Q, frames):
            row = dict(f[2])
            if fixes:
                row.update(shares(b, fixes, q))
            share.append(row)
        for node, have in order.items():
            if have:
                put(
                    node,
                    "weights",
                    np.array([[r.get(s, 0.0) for s in have] for r in share]).ravel(),
                    "SCALAR",
                )
        d["animations"] = [{"name": "check", "channels": ch, "samplers": sa}]
    g.save(path)
    return len(S)
